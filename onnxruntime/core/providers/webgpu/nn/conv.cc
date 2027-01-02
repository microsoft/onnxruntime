// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "core/providers/webgpu/nn/conv.h"

#include "core/common/safeint.h"
#include "core/providers/webgpu/nn/conv2d_mm.h"
#include "core/providers/webgpu/nn/conv2d_spatial_tiled.h"
#include "core/providers/webgpu/nn/conv3d_naive.h"
#include "core/providers/webgpu/nn/im2col_matmul.h"
#include "core/providers/webgpu/nn/subgroup_matrix_conv.h"
#include "core/providers/webgpu/shader_helper.h"
#include "core/providers/webgpu/webgpu_supported_types.h"
#include "core/providers/webgpu/tensor/transpose.h"
#include "core/providers/webgpu/nn/grouped_conv.h"
#include "core/providers/webgpu/webgpu_utils.h"

namespace onnxruntime {
namespace webgpu {

Status TransposeKernel(ComputeContext& context, const Tensor* kernel, const TensorShape& kernel_shape, Tensor* transposed_kernel, const InlinedVector<size_t>& perm) {
  // Transpose weights
  auto rank = kernel_shape.NumDimensions();
  TensorShapeVector transposed_kernel_shape_vector(rank);
  for (size_t i = 0; i < rank; ++i) {
    transposed_kernel_shape_vector[i] = kernel_shape[perm[i]];
  }
  TensorShape transposed_kernel_shape(transposed_kernel_shape_vector);
  *transposed_kernel = context.CreateGPUTensor(kernel->DataType(), transposed_kernel_shape);
  const Tensor reshaped_kernel(kernel->DataType(), kernel_shape, const_cast<void*>(kernel->DataRaw()), kernel->Location());
  return Transpose::DoTranspose(context, perm, reshaped_kernel, *transposed_kernel);
}

Status ComputeConvGeometry(const ConvAttributes& conv_attrs, const TensorShape& input_shape,
                           const TensorShape& kernel_shape, bool is_channels_last,
                           std::vector<uint32_t>& pads, std::vector<uint32_t>& strides,
                           std::vector<uint32_t>& dilations, TensorShape& output_shape) {
  ConvAttributes::ConvPadVector local_pads(conv_attrs.pads.begin(), conv_attrs.pads.end());
  TensorShapeVector local_dilations(conv_attrs.dilations.begin(), conv_attrs.dilations.end());
  TensorShapeVector local_strides(conv_attrs.strides.begin(), conv_attrs.strides.end());
  TensorShapeVector kernel_spacial_shape_vector;
  ORT_RETURN_IF_ERROR(conv_attrs.ComputeKernelShape(kernel_shape, kernel_spacial_shape_vector, false));
  if (local_pads.empty()) {
    local_pads.resize(kernel_spacial_shape_vector.size() * 2, 0);
  }
  if (local_dilations.empty()) {
    local_dilations.resize(kernel_spacial_shape_vector.size(), 1);
  }
  if (local_strides.empty()) {
    local_strides.resize(kernel_spacial_shape_vector.size(), 1);
  }
  TensorShapeVector input_shape_vector = input_shape.AsShapeVector();
  auto batch = input_shape[0];
  TensorShapeVector output_shape_vector = {batch};
  TensorShape input_spacial_shape = is_channels_last
                                        ? TensorShape(TensorShapeVector(std::next(input_shape_vector.begin()), std::prev(input_shape_vector.end())))
                                        : input_shape.Slice(2);
  ORT_RETURN_IF_ERROR(conv_attrs.InferPadsAndOutputShape(input_spacial_shape, kernel_spacial_shape_vector,
                                                         local_strides, local_dilations, local_pads,
                                                         output_shape_vector));
  auto output_channels = kernel_shape[0];
  if (is_channels_last) {
    output_shape_vector.push_back(output_channels);
  } else {
    output_shape_vector.insert(output_shape_vector.begin() + 1, output_channels);
  }
  output_shape = TensorShape(output_shape_vector);

  auto transform_dim = [](int64_t dim) { return static_cast<int32_t>(dim); };
  pads.clear();
  strides.clear();
  dilations.clear();
  std::transform(local_pads.begin(), local_pads.end(), std::back_inserter(pads), transform_dim);
  std::transform(local_strides.begin(), local_strides.end(), std::back_inserter(strides), transform_dim);
  std::transform(local_dilations.begin(), local_dilations.end(), std::back_inserter(dilations), transform_dim);
  return Status::OK();
}

namespace {

// A Conv3D whose kernel covers a single unpadded, unstrided element in H and W never mixes spatial columns,
// so it is equivalent to a Conv2D with a [kernel_depth, 1] kernel over [depth, height * width].
// Depends only on the attributes and the OIDHW kernel shape so that prepacking and execution agree.
bool CanLowerConv3DToConv2D(const ConvAttributes& conv_attrs, const TensorShape& kernel_shape) {
  if (kernel_shape.NumDimensions() != 5 || conv_attrs.group != 1 || kernel_shape[3] != 1 || kernel_shape[4] != 1) {
    return false;
  }
  const auto& strides = conv_attrs.strides;
  if (!strides.empty() && (strides.size() != 3 || strides[1] != 1 || strides[2] != 1)) {
    return false;
  }
  // Automatic padding of a unit kernel with unit stride is always zero.
  const auto& pads = conv_attrs.pads;
  return conv_attrs.auto_pad != AutoPadType::NOTSET || pads.empty() ||
         (pads.size() == 6 && pads[1] == 0 && pads[2] == 0 && pads[4] == 0 && pads[5] == 0);
}

}  // namespace

template <bool is_channels_last, bool is_fused>
typename Conv<is_channels_last, is_fused>::ConvOptImpl*
Conv<is_channels_last, is_fused>::ConvOptImplCache::GetOrCreate(
    const Conv<is_channels_last, is_fused>& parent, const ComputeContextBase& context) {
  std::call_once(init_flag_, [&]() {
    impl_ = CreateSubgroupMatrixConvImpl(parent, context);
  });
  return impl_.get();
}

template <bool is_channels_last, bool is_fused>
Status Conv<is_channels_last, is_fused>::ComputeInternal(ComputeContext& context) const {
  const auto* residual = context.NodeInputExists(3) ? context.Input<Tensor>(3) : nullptr;
  const bool has_residual = residual != nullptr;
  // Preferred fast path on devices with a vendor subgroup-matrix tiling policy;
  // declines (handled=false) when the kernel/attrs don't qualify.
  if (!has_residual) {
    if (ConvOptImpl* opt_impl = opt_impl_cache_.GetOrCreate(*this, context); opt_impl != nullptr) {
      bool handled = false;
      ORT_RETURN_IF_ERROR(opt_impl->Compute(context, handled));
      if (handled) {
        return Status::OK();
      }
    }
  }

  const auto* input = context.Input<Tensor>(0);
  const Tensor* kernel = prepacked_kernel_ ? prepacked_kernel_.get() : context.Input<Tensor>(1);
  const auto* bias = context.Input<Tensor>(2);
  const bool has_bias = bias != nullptr;
  TensorShape input_shape = input->Shape();
  ORT_ENFORCE(kernel != nullptr, "Conv kernel tensor is required.");
  // Prepacked kernels are stored permuted; recover the logical OIHW (OIDHW for Conv3D) shape.
  TensorShape kernel_shape = kernel->Shape();
  switch (kernel_layout_) {
    case KernelLayout::OIHW:
      break;
    case KernelLayout::HWIO:
      kernel_shape = kernel_shape.NumDimensions() == 5
                         ? TensorShape({kernel_shape[4], kernel_shape[3],
                                        kernel_shape[0], kernel_shape[1], kernel_shape[2]})
                         : TensorShape({kernel_shape[3], kernel_shape[2], kernel_shape[0], kernel_shape[1]});
      break;
    case KernelLayout::OHWI:
      kernel_shape = TensorShape(TensorShapeVector{kernel_shape[0], kernel_shape[3], kernel_shape[1], kernel_shape[2]});
      break;
  }
  if (kernel_shape.NumDimensions() != input_shape.NumDimensions()) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT, "Conv input and kernel must have the same rank. Input: ",
                           input_shape.ToString(), ", kernel: ", kernel_shape.ToString());
  }
  std::vector<uint32_t> pads;
  std::vector<uint32_t> strides;
  std::vector<uint32_t> dilations;
  TensorShape output_shape;
  ORT_RETURN_IF_ERROR(ComputeConvGeometry(conv_attrs_, input_shape, kernel_shape, is_channels_last,
                                          pads, strides, dilations, output_shape));
  auto* output = context.Output(0, output_shape);
  if (has_residual) {
    const auto& residual_shape = residual->Shape();
    const size_t rank = output_shape.NumDimensions();
    const size_t channel_dim = is_channels_last ? (rank - 1) : 1;
    if (residual_shape.NumDimensions() != rank) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                             "FusedConv residual input shape must have the same rank as the convolution output.");
    }
    for (size_t i = 0; i < rank; ++i) {
      if (residual_shape[i] != output_shape[i] && residual_shape[i] != 1) {
        return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                               "FusedConv residual input shape is not broadcast-compatible with the convolution output.");
      }
    }
    if (residual_shape[channel_dim] != output_shape[channel_dim]) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, NOT_IMPLEMENTED,
                             "FusedConv residual channel broadcasting is not supported.");
    }
  }
  auto batch = input_shape[0];
  auto output_channels = kernel_shape[0];
  TensorShapeVector output_shape_vector = output_shape.AsShapeVector();
  auto rank = input_shape.NumDimensions();
  const bool broadcast_residual = has_residual && residual->Shape() != output_shape;
  if (has_residual && rank != 4) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, NOT_IMPLEMENTED,
                           "FusedConv residual add is only supported for 2D convolution.");
  }
  const InlinedVector<size_t> perm = {2, 3, 1, 0};
  if (rank > 5) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT, "Only Conv1d, Conv2d, and Conv3d are supported.");
  } else if (rank == 5 && CanLowerConv3DToConv2D(conv_attrs_, kernel_shape)) {
    const auto lower_shape = [](const TensorShape& shape) {
      return is_channels_last ? TensorShape({shape[0], shape[1], SafeMul<int64_t>(shape[2], shape[3]), shape[4]})
                              : TensorShape({shape[0], shape[1], shape[2], SafeMul<int64_t>(shape[3], shape[4])});
    };
    input_shape = lower_shape(input_shape);
    output_shape_vector = lower_shape(output_shape).AsShapeVector();
    kernel_shape = TensorShape({kernel_shape[0], kernel_shape[1], kernel_shape[2], 1});
    pads = {pads[0], 0, pads[3], 0};
    strides = {strides[0], 1};
    dilations = {dilations[0], 1};
  } else if (rank == 5) {
    // Conv3D - use naive per-element shader (matching JS implementation)
    if (conv_attrs_.group != 1) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                             "Conv3D does not support grouped convolution (group=", conv_attrs_.group, ").");
    }
    const auto output_size = static_cast<uint32_t>(output_shape.Size());
    const auto kernel_depth = static_cast<uint32_t>(kernel_shape[2]);
    const auto kernel_height = static_cast<uint32_t>(kernel_shape[3]);
    const auto kernel_width = static_cast<uint32_t>(kernel_shape[4]);
    // pads: head padding values for each spatial dim (front, top, left)
    std::vector<uint32_t> pads_3d{pads[0], pads[1], pads[2]};
    // Extract spatial dims and channels for explicit uniforms
    const auto x_depth = static_cast<uint32_t>(input_shape[is_channels_last ? 1 : 2]);
    const auto x_height = static_cast<uint32_t>(input_shape[is_channels_last ? 2 : 3]);
    const auto x_width = static_cast<uint32_t>(input_shape[is_channels_last ? 3 : 4]);
    const auto x_channels = static_cast<uint32_t>(input_shape[is_channels_last ? 4 : 1]);
    Conv3DNaiveProgram program(activation_, has_bias, is_channels_last);
    program.CacheHint(activation_.CacheKey(), std::to_string(is_channels_last))
        .AddInput({input, ProgramTensorMetadataDependency::TypeAndRank, input_shape, 1})
        .AddInput({kernel, ProgramTensorMetadataDependency::TypeAndRank, kernel_shape, 1})
        .AddOutput({output, ProgramTensorMetadataDependency::TypeAndRank, output_shape, 1})
        .AddUniformVariables({{output_size},
                              {std::vector<uint32_t>{kernel_depth, kernel_height, kernel_width}},
                              {pads_3d},
                              {strides},
                              {dilations},
                              {std::vector<uint32_t>{x_depth, x_height, x_width}},
                              {x_channels}})
        .SetDispatchGroupSize((output_size + WORKGROUP_SIZE - 1) / WORKGROUP_SIZE);
    // Activation uniforms must remain last because definitions and values are matched by index.
    AppendActivationUniformsData(activation_, program);
    if (has_bias) {
      program.AddInput({bias, ProgramTensorMetadataDependency::TypeAndRank, bias->Shape(), 1});
    }
    return context.RunProgram(program);
  } else if (rank == 4) {
    // Conv2D
  } else if (rank == 3) {
    // Conv1D
    TensorShapeVector kernel_shape_vector = kernel_shape.AsShapeVector();
    TensorShapeVector input_shape_vector = input_shape.AsShapeVector();
    input_shape_vector.insert(input_shape_vector.begin() + (is_channels_last ? 1 : 2), 1, 1);
    output_shape_vector.insert(output_shape_vector.begin() + (is_channels_last ? 1 : 2), 1, 1);
    kernel_shape_vector.insert(kernel_shape_vector.begin() + 2, 1);
    input_shape = TensorShape(input_shape_vector);
    kernel_shape = TensorShape(kernel_shape_vector);
    pads.insert(pads.begin(), 0);
    pads.insert(pads.begin() + 2, 0);
    strides.insert(strides.begin(), 1);
    dilations.insert(dilations.begin(), 1);
  } else {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT, "Input and kernel tensors must have at least 3 dimensions");
  }
  std::vector<const Tensor*> inputs(has_bias ? 3 : 2);
  inputs[0] = input;
  inputs[1] = kernel;
  if (has_bias) {
    inputs[2] = bias;
  }
  std::vector<TensorShape> modified_input_output_shapes = {input_shape, kernel_shape};
  if (has_bias) {
    modified_input_output_shapes.push_back(bias->Shape());
  }
  modified_input_output_shapes.push_back(TensorShape(output_shape_vector));

  const auto input_height = input_shape[is_channels_last ? 1 : 2];
  const auto input_width = input_shape[is_channels_last ? 2 : 3];
  const auto input_channels = input_shape[is_channels_last ? 3 : 1];
  const auto kernel_height = kernel_shape[2];
  const auto kernel_width = kernel_shape[3];
  const auto output_height = output_shape_vector[is_channels_last ? 1 : 2];
  const auto output_width = output_shape_vector[is_channels_last ? 2 : 3];

  // pads[0] and pads[1] already contain the correct head (beginning) padding values
  // computed by InferPadsAndOutputShape() which handles auto_pad correctly.
  // For SAME_UPPER: head gets less padding (pad_needed / 2)
  // For SAME_LOWER: head gets more padding ((pad_needed + 1) / 2)
  std::vector<uint32_t> updated_pads{pads[0], pads[1]};

  if (!has_residual && CanApplyIm2ColMatMulProgram(context,
                                                   is_channels_last,
                                                   activation_,
                                                   kernel_shape,
                                                   onnxruntime::narrow<uint32_t>(conv_attrs_.group),
                                                   kernel->DataType())) {
    // A prepacked kernel must be OHWI here. If it were packed for another consumer, the
    // argument below would be null and ApplyIm2ColMatMulProgram would fall back to
    // transposing input 1 -- which PrePackInternal already had ORT release.
    ORT_ENFORCE(!prepacked_kernel_ || kernel_layout_ == KernelLayout::OHWI,
                "Im2ColMatMul path reached with a kernel prepacked for a different layout.");
    return ApplyIm2ColMatMulProgram(context,
                                    is_channels_last,
                                    activation_,
                                    dilations,
                                    pads,
                                    strides,
                                    kernel_layout_ == KernelLayout::OHWI ? kernel : nullptr,
                                    output);
  }

  // The OHWI layout is only understood by the im2col path above. Reaching here with it
  // would mean PrePackInternal and ComputeInternal disagree on whether the im2col path
  // applies, and the branches below -- which expect either OIHW or HWIO -- would
  // silently misread the layout.
  ORT_ENFORCE(kernel_layout_ != KernelLayout::OHWI,
              "Kernel was prepacked as OHWI but the Im2ColMatMul path was not taken.");

  // Every remaining consumer wants HWIO, so the kernel has to be transposed unless
  // PrePackInternal already produced that layout.
  const bool kernel_needs_transpose = kernel_layout_ != KernelLayout::HWIO;

  if (conv_attrs_.group > 1) {
    if (has_residual) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, NOT_IMPLEMENTED,
                             "FusedConv residual add is not supported for grouped convolution.");
    }
    Tensor transposed_kernel;
    if (is_channels_last) {
      const Tensor* grouped_kernel = kernel;
      if (kernel_needs_transpose) {
        ORT_RETURN_IF_ERROR(TransposeKernel(context, kernel, kernel_shape, &transposed_kernel, perm));
        grouped_kernel = &transposed_kernel;
      }
      inputs[1] = grouped_kernel;
      modified_input_output_shapes[1] = grouped_kernel->Shape();
    }
    auto output_channels_per_group = output_channels / conv_attrs_.group;
    // A depthwise NHWC conv - one output channel per group, and as many groups as input channels -
    // has a 1:1 channel correspondence, so it can be vectorized across channels even though each
    // group is only one channel wide. The general grouped path's `>= 4` test leaves it scalar,
    // reading every kernel tap one channel at a time.
    const bool is_depthwise_vec = is_channels_last && output_channels_per_group == 1 &&
                                  conv_attrs_.group == input_channels && GetMaxComponents(output_channels) > 1;
    // General grouped-convolution vectors must not cross an output-group boundary.
    auto components = static_cast<int>(is_channels_last && (output_channels_per_group >= 4 || is_depthwise_vec)
                                           ? GetMaxComponents(is_depthwise_vec ? output_channels : output_channels_per_group)
                                           : 1);
    auto output_size = output_shape.Size() / components;
    GroupedConvProgram program(activation_, has_bias, is_channels_last, is_depthwise_vec);
    auto reduced_kernel_shape = ReduceShapeByComponents(modified_input_output_shapes[1], components);
    auto reduced_output_shape = ReduceShapeByComponents(modified_input_output_shapes[has_bias ? 3 : 2], components);
    // Only the depthwise form reads x in whole channel vectors; the general path still needs scalar
    // channel indexing because its input channels do not line up with output vectors.
    auto x_components = is_depthwise_vec ? components : 1;
    auto reduced_x_shape = is_depthwise_vec ? ReduceShapeByComponents(modified_input_output_shapes[0], components)
                                            : modified_input_output_shapes[0];
    program.CacheHint(activation_.CacheKey(), std::to_string(components), std::to_string(is_channels_last),
                      std::to_string(is_depthwise_vec))
        .AddInput({inputs[0], ProgramTensorMetadataDependency::TypeAndRank, reduced_x_shape, x_components})
        .AddInput({inputs[1], ProgramTensorMetadataDependency::TypeAndRank, reduced_kernel_shape, components})
        .AddOutput({output, ProgramTensorMetadataDependency::TypeAndRank, reduced_output_shape, components})
        .AddUniformVariables({{static_cast<uint32_t>(output_size)}, {dilations}, {strides}, {updated_pads}, {static_cast<uint32_t>(output_channels_per_group)}, {static_cast<uint32_t>(components)}})
        .SetDispatchGroupSize((output_size + WORKGROUP_SIZE - 1) / WORKGROUP_SIZE);
    // Activation uniforms must remain last because definitions and values are matched by index.
    AppendActivationUniformsData(activation_, program);
    if (has_bias) {
      auto reduced_bias_shape = ReduceShapeByComponents(modified_input_output_shapes[2], components);
      program.AddInput({inputs[2], ProgramTensorMetadataDependency::TypeAndRank, reduced_bias_shape, components});
    }
    return context.RunProgram(program);
  }

  // A dilated kernel of the same size skips input elements, so it is not a full dot product.
  const auto same_size = is_channels_last && input_height == kernel_height && input_width == kernel_width &&
                         output_height == 1 && output_width == 1 && pads[0] == 0 && pads[1] == 0 &&
                         dilations[0] == 1 && dilations[1] == 1;
  // Tail-only padding leaves the head pads at zero but grows the output, which a MatMul cannot produce.
  const auto is_pointwise = kernel_height == 1 && kernel_width == 1 && pads[0] == 0 && pads[1] == 0 &&
                            strides[0] == 1 && strides[1] == 1 &&
                            output_height == input_height && output_width == input_width;
  if (!has_residual && (same_size || is_pointwise)) {
    Tensor transposed_kernel;
    TensorShape matmul_a_shape;
    TensorShape matmul_b_shape;
    std::vector<const Tensor*> matmul_inputs;
    if (is_channels_last) {
      // Transpose weights
      const Tensor* matmul_kernel = kernel;
      if (kernel_needs_transpose) {
        ORT_RETURN_IF_ERROR(TransposeKernel(context, kernel, kernel_shape, &transposed_kernel, perm));
        matmul_kernel = &transposed_kernel;
      }
      inputs[1] = matmul_kernel;
      if (same_size) {
        const auto shared_dim = input_height * input_width * input_channels;
        matmul_a_shape = TensorShape({1, batch, shared_dim});
        matmul_b_shape = TensorShape({shared_dim, output_channels});
      } else {
        matmul_a_shape = TensorShape({batch, input_height * input_width, input_channels});
        matmul_b_shape = TensorShape({input_channels, output_channels});
      }
      matmul_inputs.push_back(input);
      matmul_inputs.push_back(matmul_kernel);
    } else {
      matmul_a_shape = TensorShape({1, output_channels, input_channels});
      matmul_b_shape = TensorShape({batch, input_channels, input_height * input_width});
      matmul_inputs.push_back(kernel);
      matmul_inputs.push_back(input);
    }
    const bool matmul_b_is_constant =
        is_channels_last && prepacked_kernel_ != nullptr && matmul_inputs[1] == prepacked_kernel_.get();
    Tensor matmul_a = CreateTensorView(*matmul_inputs[0], matmul_a_shape);
    Tensor matmul_b = CreateTensorView(*matmul_inputs[1], matmul_b_shape);
    matmul_inputs[0] = &matmul_a;
    matmul_inputs[1] = &matmul_b;
    if (has_bias) {
      matmul_inputs.push_back(bias);
    }
    return matmul_compute_dispatcher_.Compute(context, activation_, matmul_inputs, output, is_channels_last,
                                              matmul_b_is_constant);
  }
  // Transpose weights when necessary
  Tensor transposed_kernel;
  const Tensor* conv_kernel = kernel;
  if (kernel_needs_transpose) {
    ORT_RETURN_IF_ERROR(TransposeKernel(context, kernel, kernel_shape, &transposed_kernel, perm));
    conv_kernel = &transposed_kernel;
  }
  inputs[1] = conv_kernel;
  // A prepacked Conv3D kernel is rank 5, so derive the HWIO shape from the logical one.
  modified_input_output_shapes[1] =
      TensorShape({kernel_shape[2], kernel_shape[3], kernel_shape[1], kernel_shape[0]});
  const auto& limits = context.DeviceLimits();

  // Spatial-tiled 3x3 path: reuse the input halo across all 9 taps in workgroup memory.
  const bool is_float16 = input->DataType() == DataTypeImpl::GetType<MLFloat16>();
  if (CanApplyConv2dSpatialTiled(is_channels_last, conv_attrs_.group, input->DataType(),
                                 kernel_height, kernel_width, strides, dilations,
                                 input_channels, output_channels) &&
      (!is_float16 || context.HasFeature(wgpu::FeatureName::ShaderF16))) {
    const auto input_channels_u32 = static_cast<uint32_t>(input_channels);
    const auto output_channels_u32 = static_cast<uint32_t>(output_channels);
    const uint64_t storage_buffers =
        GetStorageBufferSegmentCount(input->SizeInBytes(), limits.maxStorageBufferBindingSize) +
        GetStorageBufferSegmentCount(conv_kernel->SizeInBytes(), limits.maxStorageBufferBindingSize) +
        (has_bias ? GetStorageBufferSegmentCount(bias->SizeInBytes(), limits.maxStorageBufferBindingSize) : 0) +
        (has_residual ? GetStorageBufferSegmentCount(residual->SizeInBytes(), limits.maxStorageBufferBindingSize) : 0) +
        GetStorageBufferSegmentCount(output->SizeInBytes(), limits.maxStorageBufferBindingSize);
    const auto& adapter_info = context.AdapterInfo();
    const uint32_t subgroup_min_size =
        context.HasFeature(wgpu::FeatureName::Subgroups) ? adapter_info.subgroupMinSize : 0u;
    const uint32_t pixel_block_width =
        Conv2dSpatialTiledPixelBlockWidth(subgroup_min_size, adapter_info.architecture);
    Conv2dSpatialTiledConfig spatial_config;
    ORT_RETURN_IF_NOT(GetConv2dSpatialTiledConfig(output_channels_u32, spatial_config, false, pixel_block_width),
                      "Spatial tiled eligibility and configuration disagree.");
    const auto fits_geometry = [&](bool narrow, uint32_t pbw, bool wide_tile) {
      return Conv2dSpatialTiledFitsGeometry(batch, input_height, input_width, input_channels_u32,
                                            output_height, output_width, output_channels_u32,
                                            updated_pads[0], updated_pads[1], narrow, pbw, wide_tile);
    };
    const auto fits_device_limits = [&](const Conv2dSpatialTiledConfig& config) {
      return Conv2dSpatialTiledFitsDeviceLimits(config,
                                                limits.maxComputeWorkgroupSizeX,
                                                limits.maxComputeWorkgroupSizeY,
                                                limits.maxComputeInvocationsPerWorkgroup,
                                                limits.maxComputeWorkgroupStorageSize);
    };
    if (storage_buffers <= limits.maxStorageBuffersPerShaderStage &&
        fits_geometry(/*narrow=*/false, pixel_block_width, /*wide_tile=*/false) &&
        fits_device_limits(spatial_config)) {
      // Geometry validation guarantees these dimensions fit in uint32_t and the dispatch
      // product fits in uint32_t.
      const auto out_h = static_cast<uint32_t>(output_height);
      const auto out_w = static_cast<uint32_t>(output_width);
      const auto count_workgroups = [&](const Conv2dSpatialTiledConfig& config) -> uint64_t {
        const uint64_t dx = (out_w + config.tile_width - 1) / config.tile_width;
        const uint64_t dy = (out_h + config.tile_height - 1) / config.tile_height;
        const uint64_t oc_tiles =
            (output_channels_u32 + config.output_channels_tile - 1) / config.output_channels_tile;
        return static_cast<uint64_t>(batch) * dx * dy * oc_tiles;
      };
      // Scalar-output tiles keep enough threads per workgroup with a 32-wide row on the
      // 4-wide path; other adapters keep the 16-wide row.
      if (Conv2dSpatialTiledPrefersWideScalarTile(spatial_config, pixel_block_width)) {
        Conv2dSpatialTiledConfig scalar_wide_config;
        if (GetConv2dSpatialTiledConfig(output_channels_u32, scalar_wide_config, false, pixel_block_width,
                                        /*wide_tile=*/true) &&
            fits_geometry(/*narrow=*/false, pixel_block_width, /*wide_tile=*/true) &&
            fits_device_limits(scalar_wide_config)) {
          spatial_config = scalar_wide_config;
        }
      }
      const uint64_t base_workgroups = count_workgroups(spatial_config);
      if (pixel_block_width == 2 && Conv2dSpatialTiledPrefersWeightPrefetch(base_workgroups)) {
        Conv2dSpatialTiledConfig narrow_config;
        if (GetConv2dSpatialTiledConfig(output_channels_u32, narrow_config, true, pixel_block_width,
                                        spatial_config.wide_tile) &&
            fits_geometry(/*narrow=*/true, pixel_block_width, spatial_config.wide_tile) &&
            fits_device_limits(narrow_config) &&
            Conv2dSpatialTiledPrefersNarrowOutputTile(base_workgroups, count_workgroups(narrow_config))) {
          spatial_config = narrow_config;
        }
      }
      const uint32_t dispatch_x = (out_w + spatial_config.tile_width - 1) / spatial_config.tile_width;
      const uint32_t dispatch_y = (out_h + spatial_config.tile_height - 1) / spatial_config.tile_height;
      const uint32_t oc_tiles =
          (output_channels_u32 + spatial_config.output_channels_tile - 1) / spatial_config.output_channels_tile;
      const uint32_t dispatch_z = static_cast<uint32_t>(batch) * oc_tiles;
      const uint32_t cin_vec = input_channels_u32 / 4;
      const uint32_t output_components = spatial_config.output_components;
      const uint32_t cout_vec = output_components == 4 ? output_channels_u32 / 4 : output_channels_u32;
      auto reduced_input_shape = ReduceShapeByComponents(modified_input_output_shapes[0], 4);
      auto reduced_weight_shape = ReduceShapeByComponents(modified_input_output_shapes[1], output_components);
      auto reduced_output_shape =
          ReduceShapeByComponents(modified_input_output_shapes[has_bias ? 3 : 2], output_components);
      // With the 2-wide block, prefetch-eligible tiles (output_vectors_tile <= 8) use
      // thread_count = 32 * output_vectors_tile and two prefetched weight slots that were
      // benchmarked register-spill neutral. A 4-wide block halves thread_count (three weight
      // slots), so prefetch stays 2-wide only.
      const bool prefetch_weights =
          pixel_block_width == 2 &&
          spatial_config.output_vectors_tile <= 8 &&
          Conv2dSpatialTiledPrefersWeightPrefetch(
              static_cast<uint64_t>(dispatch_x) * dispatch_y * dispatch_z);
      Conv2dSpatialTiledProgram program(activation_, has_bias, output_components, has_residual,
                                        broadcast_residual, prefetch_weights, spatial_config.pixel_block_width,
                                        spatial_config.wide_tile);
      program.CacheHint(activation_.CacheKey(), std::to_string(has_bias), std::to_string(has_residual),
                        std::to_string(broadcast_residual), std::to_string(prefetch_weights),
                        std::to_string(spatial_config.pixel_block_width),
                        std::to_string(spatial_config.wide_tile))
          .AddInput({input, ProgramTensorMetadataDependency::Type, reduced_input_shape, 4})
          .AddInput({conv_kernel, ProgramTensorMetadataDependency::Type, reduced_weight_shape,
                     static_cast<int>(output_components)});
      if (has_bias) {
        auto reduced_bias_shape = ReduceShapeByComponents(modified_input_output_shapes[2], output_components);
        program.AddInput({bias, ProgramTensorMetadataDependency::Type, reduced_bias_shape,
                          static_cast<int>(output_components)});
      }
      if (has_residual) {
        auto reduced_residual_shape = ReduceShapeByComponents(residual->Shape(), output_components);
        program.AddInput({residual,
                          broadcast_residual ? ProgramTensorMetadataDependency::TypeAndRank
                                             : ProgramTensorMetadataDependency::Type,
                          reduced_residual_shape, static_cast<int>(output_components)});
      }
      program.AddOutput({output, ProgramTensorMetadataDependency::Type, reduced_output_shape,
                         static_cast<int>(output_components)})
          .AddUniformVariables({{static_cast<uint32_t>(input_height)},
                                {static_cast<uint32_t>(input_width)},
                                {out_h},
                                {out_w},
                                {updated_pads},
                                {cin_vec},
                                {cout_vec},
                                {oc_tiles},
                                {dispatch_x},
                                {dispatch_y},
                                {dispatch_z}})
          .SetWorkgroupSize(spatial_config.pixel_threads, spatial_config.output_vectors_tile, 1)
          .SetDispatchGroupSize(dispatch_x, dispatch_y, dispatch_z);
      AppendActivationUniformsData(activation_, program);
      return context.RunProgram(program);
    }
  }

  const uint32_t dim_a_outer = narrow<uint32_t>(is_channels_last ? output_height * output_width : output_channels);
  const uint32_t dim_b_outer = narrow<uint32_t>(is_channels_last ? output_channels : output_height * output_width);
  const uint32_t dim_inner = narrow<uint32_t>(kernel_height * kernel_width * input_channels);
  // The wide tile uses at most 2048 vec4s of workgroup storage.
  const uint32_t wide_tile_storage = input->DataType() == DataTypeImpl::GetType<MLFloat16>() ? 16384u : 32768u;
  const bool allow_wide_tile =
      limits.maxComputeWorkgroupSizeX >= 16 && limits.maxComputeWorkgroupSizeY >= 16 &&
      limits.maxComputeWorkgroupSizeZ >= 1 &&
      limits.maxComputeInvocationsPerWorkgroup >= 256 &&
      limits.maxComputeWorkgroupStorageSize >= wide_tile_storage;
  // Specialize up to a fixed number of distinct channels-last shapes per kernel; this bounds
  // the program cache contribution from dynamic input sizes while keeping repeated shapes fast.
  // NCHW does not bake shapes into the shader, so it must not consume the budget.
  const Conv2dMMShapeCache::ShapeKey shape_key = {{
      static_cast<uint32_t>(input_shape[is_channels_last ? 1 : 2]),
      static_cast<uint32_t>(input_shape[is_channels_last ? 2 : 3]),
      static_cast<uint32_t>(is_channels_last ? input_shape[3] : input_shape[1]),
      static_cast<uint32_t>(kernel_shape[0]),
      static_cast<uint32_t>(kernel_shape[1]),
      static_cast<uint32_t>(kernel_shape[2]),
      static_cast<uint32_t>(kernel_shape[3]),
      static_cast<uint32_t>(output_shape_vector[is_channels_last ? 1 : 2]),
      static_cast<uint32_t>(output_shape_vector[is_channels_last ? 2 : 3]),
      static_cast<uint32_t>(is_channels_last ? output_shape_vector[3] : output_shape_vector[1]),
      pads.size() > 0 ? pads[0] : 0,
      pads.size() > 1 ? pads[1] : 0,
      strides.size() > 0 ? strides[0] : 1,
      strides.size() > 1 ? strides[1] : 1,
      dilations.size() > 0 ? dilations[0] : 1,
      dilations.size() > 1 ? dilations[1] : 1,
  }};
  const bool allow_wide_workgroup_y =
      limits.maxComputeWorkgroupSizeY >= 16 && limits.maxComputeInvocationsPerWorkgroup >= 128 &&
      limits.maxComputeWorkgroupStorageSize >= 16384u;
  const bool specialize = is_channels_last && conv2d_mm_shape_cache_.ShouldSpecialize(shape_key);
  Conv2dMMProgram conv2d_mm_program = CreateConv2dMMProgram(activation_, inputs, pads, strides, dilations, output, dim_a_outer, dim_b_outer, dim_inner, is_channels_last, modified_input_output_shapes, allow_wide_tile, allow_wide_workgroup_y, specialize, residual);
  return context.RunProgram(conv2d_mm_program);
}

template <bool is_channels_last, bool is_fused>
Status Conv<is_channels_last, is_fused>::PrePackInternal(ComputeContextBase& context,
                                                         const Tensor& tensor,
                                                         int input_idx,
                                                         AllocatorPtr alloc,
                                                         /*out*/ bool& is_packed) {
  is_packed = false;

  // Only prepack kernel weights (input_idx == 1)
  if (input_idx != 1) {
    return Status::OK();
  }

  const auto& kernel_shape = tensor.Shape();
  const auto& dims = kernel_shape.GetDims();

  // Conv kernels must be 4D [O, I, H, W], or 5D [O, I, D, 1, 1] when Conv3D is lowered to Conv2D.
  // The latter puts D in the H position everywhere below, and its W (dims[3]) is 1.
  const bool is_lowered_conv3d = CanLowerConv3DToConv2D(conv_attrs_, kernel_shape);
  if (dims.size() != 4 && !is_lowered_conv3d) {
    return Status::OK();
  }

  // Im2ColMatMul path: transpose OIHW -> OHWI once here instead of on every inference.
  // Subgroup-matrix Conv (tried first in ComputeInternal) shares this same prepack.
  //
  // Placed before the auto_pad check below on purpose:
  //   - Safe: CanApplyIm2ColMatMulProgram() only looks at the adapter, dtype, layout,
  //     fusion, group and kernel H/W -- never at pads -- and ComputeInternal tests it
  //     before every pads-dependent branch. So a true here means the im2col path is
  //     taken at runtime no matter what the padding turns out to be.
  //   - Necessary: otherwise every auto_pad != NOTSET model would bail out below and
  //     keep paying for the transpose on every inference.
  //
  // This call and the one in ComputeInternal must stay in agreement: only im2col and
  // subgroup-matrix Conv can read OHWI, so a decision made here that ComputeInternal
  // later reverses would corrupt the weights. If CanApplyIm2ColMatMulProgram() ever
  // gains a condition not known at prepack time (pads, strides, input shape), this
  // shortcut must go away. ComputeInternal ORT_ENFORCEs the invariant.
  // Im2ColMatMul does not consume the optional residual input. Keep residual-bearing
  // weights on the general HWIO path so ComputeInternal can reach the residual paths.
  if (!context.NodeInputExists(3) &&
      CanApplyIm2ColMatMulProgram(context, is_channels_last, activation_,
                                  kernel_shape, onnxruntime::narrow<uint32_t>(conv_attrs_.group),
                                  tensor.DataType())) {
    ORT_RETURN_IF_ERROR(PrePackIm2ColMatMulWeight(context, tensor, alloc, prepacked_kernel_));
    kernel_layout_ = KernelLayout::OHWI;
    is_packed = true;  // set this flag to true so that ORT will release the initializer tensor
    return Status::OK();
  }

  // Grouped convolution (group > 1):
  //   - Only transposes when is_channels_last
  //   - channels_first: no transpose
  if (conv_attrs_.group > 1) {
    if constexpr (!is_channels_last) {
      // channels_first grouped conv doesn't transpose
      return Status::OK();
    }
    // is_channels_last grouped conv transposes - proceed to transpose below
  }

  // When auto_pad is not NOTSET (i.e., SAME_UPPER, SAME_LOWER, or VALID),
  // the actual padding values are computed at runtime based on input dimensions.
  // We can't predict the execution path without knowing the runtime padding,
  // so skip prepacking to avoid incorrect behavior.
  if (conv_attrs_.auto_pad != AutoPadType::NOTSET) {
    return Status::OK();
  }

  // Analyze execution paths in ComputeInternal to determine if kernel transpose is needed:
  //
  // 0. Subgroup-matrix Conv path: no dedicated branch -- reads whatever layout falls
  //    out below (OIHW, OHWI from Im2ColMatMul, or HWIO from the general transpose).
  // 1. Im2ColMatMul path: handled above (prepacked as OHWI)
  // 2. Grouped conv (group > 1): handled above (skip if !is_channels_last)
  // 3. MatMul optimization (same_size || is_1x1_conv):
  //    - is_channels_last: transposes
  //    - !is_channels_last: does NOT transpose (uses kernel directly)
  // 4. General conv (fallback): ALWAYS transposes
  //
  // The ONLY path that doesn't transpose is: is_1x1_conv && !is_channels_last
  // (same_size requires is_channels_last, so it's always false for channels_first)

  // Get pads and strides (mirroring ComputeInternal logic)
  std::vector<int64_t> pads(conv_attrs_.pads.begin(), conv_attrs_.pads.end());
  std::vector<int64_t> strides(conv_attrs_.strides.begin(), conv_attrs_.strides.end());

  // Default pads and strides if not specified (for 4D/Conv2D: 4 pads, 2 strides)
  if (pads.empty()) {
    pads.resize(4, 0);
  }
  if (strides.empty()) {
    strides.resize(2, 1);
  }

  const int64_t kernel_height = dims[2];
  const int64_t kernel_width = dims[3];

  const bool is_1x1_conv =
      (kernel_height == 1 && kernel_width == 1 && pads[0] == 0 && pads[1] == 0 &&
       strides[0] == 1 && strides[1] == 1);

  if constexpr (!is_channels_last) {
    if (is_1x1_conv) {
      // MatMul optimization for channels_first 1x1 conv does NOT transpose
      return Status::OK();
    }
  }
  // All other paths transpose - proceed to transpose below

  // Perform the transpose using same logic as TransposeKernel
  // For 4D: perm = {2, 3, 1, 0} transforms [O, I, H, W] -> [H, W, I, O]
  // For 5D: perm = {2, 3, 4, 1, 0} transforms [O, I, D, 1, 1] -> [D, 1, 1, I, O]
  const auto perm = is_lowered_conv3d ? InlinedVector<size_t>{2, 3, 4, 1, 0} : InlinedVector<size_t>{2, 3, 1, 0};
  auto rank = kernel_shape.NumDimensions();

  TensorShapeVector transposed_kernel_shape_vector(rank);
  for (size_t i = 0; i < rank; ++i) {
    transposed_kernel_shape_vector[i] = kernel_shape[perm[i]];
  }
  TensorShape transposed_kernel_shape(transposed_kernel_shape_vector);

  // Create the transposed kernel tensor using the prepack allocator.
  // This allocator creates GPU buffers without mapping, suitable for GPU-based operations.
  prepacked_kernel_ = std::make_unique<Tensor>(tensor.DataType(), transposed_kernel_shape, alloc);

  // Perform GPU-based transpose directly from the input GPU tensor
  ORT_RETURN_IF_ERROR(Transpose::DoTranspose(context, perm, tensor, *prepacked_kernel_));

  kernel_layout_ = KernelLayout::HWIO;
  is_packed = true;  // set this flag to true so that ORT will release the initializer tensor

  return Status::OK();
}

// Explicit template instantiation for FusedConv
template class Conv<false, false>;
template class Conv<false, true>;
template class Conv<true, false>;
template class Conv<true, true>;

#define WEBGPU_ONNX_CONV_OPERATOR_KERNEL(VERSION_FROM)                                \
  ONNX_OPERATOR_KERNEL_EX(                                                            \
      Conv,                                                                           \
      kMSInternalNHWCDomain,                                                          \
      VERSION_FROM,                                                                   \
      kWebGpuExecutionProvider,                                                       \
      (*KernelDefBuilder::Create()).TypeConstraint("T", WebGpuSupportedFloatTypes()), \
      Conv<true, true>);                                                              \
                                                                                      \
  ONNX_OPERATOR_KERNEL_EX(                                                            \
      Conv,                                                                           \
      kOnnxDomain,                                                                    \
      VERSION_FROM,                                                                   \
      kWebGpuExecutionProvider,                                                       \
      (*KernelDefBuilder::Create()).TypeConstraint("T", WebGpuSupportedFloatTypes()), \
      Conv<false, false>);

#define WEBGPU_ONNX_CONV_OPERATOR_VERSIONED_KERNEL(VERSION_FROM, VERSION_TO)          \
  ONNX_OPERATOR_VERSIONED_KERNEL_EX(                                                  \
      Conv,                                                                           \
      kOnnxDomain,                                                                    \
      VERSION_FROM, VERSION_TO,                                                       \
      kWebGpuExecutionProvider,                                                       \
      (*KernelDefBuilder::Create()).TypeConstraint("T", WebGpuSupportedFloatTypes()), \
      Conv<false, false>);                                                            \
                                                                                      \
  ONNX_OPERATOR_VERSIONED_KERNEL_EX(                                                  \
      Conv,                                                                           \
      kMSInternalNHWCDomain,                                                          \
      VERSION_FROM, VERSION_TO,                                                       \
      kWebGpuExecutionProvider,                                                       \
      (*KernelDefBuilder::Create()).TypeConstraint("T", WebGpuSupportedFloatTypes()), \
      Conv<true, true>);

WEBGPU_ONNX_CONV_OPERATOR_VERSIONED_KERNEL(1, 10)
WEBGPU_ONNX_CONV_OPERATOR_VERSIONED_KERNEL(11, 21)
WEBGPU_ONNX_CONV_OPERATOR_KERNEL(22)

}  // namespace webgpu
}  // namespace onnxruntime
