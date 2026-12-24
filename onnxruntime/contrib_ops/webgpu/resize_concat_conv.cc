// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <algorithm>
#include <cstdint>
#include <limits>
#include <vector>

#include "contrib_ops/webgpu/resize_concat_helper.h"
#include "contrib_ops/webgpu/webgpu_contrib_kernels.h"
#include "core/common/narrow.h"
#include "core/framework/op_kernel.h"
#include "core/providers/webgpu/nn/conv.h"
#include "core/providers/webgpu/nn/conv2d_spatial_tiled.h"
#include "core/providers/webgpu/nn/fuse_utils.h"
#include "core/providers/webgpu/webgpu_kernel.h"
#include "core/providers/webgpu/webgpu_supported_types.h"
#include "core/providers/webgpu/tensor/transpose.h"
#include "core/providers/webgpu/webgpu_utils.h"

namespace onnxruntime {
namespace contrib {
namespace webgpu {
namespace {

using onnxruntime::webgpu::ComputeContext;
using onnxruntime::webgpu::Conv;
using onnxruntime::webgpu::Conv2dSpatialTiledConfig;
using onnxruntime::webgpu::Conv2dSpatialTiledFitsDeviceLimits;
using onnxruntime::webgpu::Conv2dSpatialTiledFitsGeometry;
using onnxruntime::webgpu::Conv2dSpatialTiledProgram;
using onnxruntime::webgpu::ResizeConcatConvProgram;
using onnxruntime::webgpu::GetConv2dSpatialTiledConfig;
using onnxruntime::webgpu::KernelLayout;
using onnxruntime::webgpu::CanApplyConv2dSpatialTiled;
using onnxruntime::webgpu::ComputeConvGeometry;
using onnxruntime::webgpu::AppendActivationUniformsData;
using onnxruntime::webgpu::ReduceShapeByComponents;

}  // namespace

class ResizeConcatConv final : public Conv<true, true> {
 public:
  explicit ResizeConcatConv(const OpKernelInfo& info) : Conv<true, true>(info) {
    resize_shift_h_ = info.GetAttrOrDefault<int64_t>("resize_shift_h", 0);
    resize_shift_w_ = info.GetAttrOrDefault<int64_t>("resize_shift_w", 0);
  }

  Status PrePackInternal(onnxruntime::webgpu::ComputeContextBase& context,
                         const Tensor& tensor,
                         int input_idx,
                         AllocatorPtr alloc,
                         bool& is_packed) override {
    is_packed = false;
    if (input_idx != 1) {
      return Status::OK();
    }
    const auto dims = tensor.Shape().GetDims();
    if (dims.size() != 4) {
      return Status::OK();
    }
    TensorShape transposed_shape({dims[2], dims[3], dims[1], dims[0]});
    prepacked_kernel_ = std::make_unique<Tensor>(tensor.DataType(), transposed_shape, alloc);
    const InlinedVector<size_t> perm{2, 3, 1, 0};
    ORT_RETURN_IF_ERROR(onnxruntime::webgpu::Transpose::DoTranspose(context, perm, tensor, *prepacked_kernel_));
    kernel_layout_ = KernelLayout::HWIO;
    is_packed = true;
    return Status::OK();
  }

  Status ComputeInternal(ComputeContext& context) const override {
    const auto* low = context.Input<Tensor>(0);
    const Tensor* kernel = prepacked_kernel_ ? prepacked_kernel_.get() : context.Input<Tensor>(1);
    const auto* bias = context.Input<Tensor>(2);
    const auto* skip = context.Input<Tensor>(3);
    if (low == nullptr || kernel == nullptr || skip == nullptr) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                             "ResizeConcatConv requires X_resize, W and X_skip.");
    }
    if (low->DataType() != DataTypeImpl::GetType<float>() || skip->DataType() != low->DataType() ||
        kernel->DataType() != low->DataType()) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                             "ResizeConcatConv only supports float32 inputs of the same type.");
    }
    if (kernel_layout_ == KernelLayout::OHWI) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, NOT_IMPLEMENTED,
                             "ResizeConcatConv does not support OHWI weights.");
    }
    const auto low_shape = low->Shape().GetDims();
    const auto skip_shape = skip->Shape().GetDims();
    const auto kernel_dims = kernel->Shape().GetDims();
    if (low_shape.size() != 4 || skip_shape.size() != 4 || kernel_dims.size() != 4 ||
        low_shape[0] < 0 || low_shape[1] < 0 || low_shape[2] < 0 || low_shape[3] <= 0 ||
        skip_shape[0] != low_shape[0] || skip_shape[1] < 0 || skip_shape[2] < 0 || skip_shape[3] <= 0) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT, "ResizeConcatConv received invalid input shapes.");
    }
    if (resize_shift_h_ < 0 || resize_shift_h_ > 30 || resize_shift_w_ < 0 || resize_shift_w_ > 30) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT, "ResizeConcatConv resize shifts are out of range.");
    }
    const auto maps_with_shift = [](int64_t low_extent, int64_t shift, int64_t skip_extent) {
      return low_extent >= 0 &&
             low_extent <= (std::numeric_limits<int64_t>::max() >> shift) &&
             (low_extent << shift) == skip_extent;
    };
    if (!maps_with_shift(low_shape[1], resize_shift_h_, skip_shape[1]) ||
        !maps_with_shift(low_shape[2], resize_shift_w_, skip_shape[2])) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                             "ResizeConcatConv low-resolution shape does not map to the skip spatial shape.");
    }
    if (low_shape[3] % 4 != 0 || skip_shape[3] % 4 != 0) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                             "ResizeConcatConv low and skip channel counts must be multiples of 4.");
    }
    int64_t input_channels = 0;
    int64_t output_channels = 0;
    if (kernel_layout_ == KernelLayout::HWIO) {
      if (kernel_dims[0] != 3 || kernel_dims[1] != 3 || kernel_dims[2] <= 0 || kernel_dims[3] <= 0) {
        return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT, "ResizeConcatConv received invalid weight shape.");
      }
      input_channels = kernel_dims[2];
      output_channels = kernel_dims[3];
    } else {
      if (kernel_dims[0] <= 0 || kernel_dims[1] <= 0 || kernel_dims[2] != 3 || kernel_dims[3] != 3) {
        return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT, "ResizeConcatConv received invalid weight shape.");
      }
      output_channels = kernel_dims[0];
      input_channels = kernel_dims[1];
    }
    if (low_shape[3] + skip_shape[3] != input_channels) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                             "ResizeConcatConv weight input channels do not match low + skip channels.");
    }
    const int64_t batch = skip_shape[0];
    const int64_t input_height = skip_shape[1];
    const int64_t input_width = skip_shape[2];
    if (batch == 0 || input_height == 0 || input_width == 0) {
      TensorShape output_shape({batch, input_height, input_width, output_channels});
      auto* output = context.Output(0, output_shape);
      return output->Shape().Size() == 0
                 ? Status::OK()
                 : ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                                   "ResizeConcatConv expected an empty output for zero-sized inputs.");
    }

    TensorShape conv_input_shape({batch, input_height, input_width, input_channels});
    TensorShape logical_kernel_shape({output_channels, input_channels, 3, 3});
    std::vector<uint32_t> pads;
    std::vector<uint32_t> strides;
    std::vector<uint32_t> dilations;
    TensorShape output_shape;
    ORT_RETURN_IF_ERROR(ComputeConvGeometry(conv_attrs_, conv_input_shape, logical_kernel_shape, true, pads, strides,
                                            dilations, output_shape));
    const auto output_shape_vector = output_shape.AsShapeVector();
    if (output_shape_vector.size() != 4 || output_shape_vector[1] != input_height ||
        output_shape_vector[2] != input_width || output_shape_vector[3] != output_channels) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, NOT_IMPLEMENTED,
                             "ResizeConcatConv requires a 3x3 stride-1 pad-1 convolution.");
    }
    const bool has_bias = bias != nullptr;
    auto* output = context.Output(0, output_shape);
    Tensor transposed_kernel;
    if (kernel_layout_ == KernelLayout::OIHW) {
      const TensorShape logical_weight_shape({output_channels, input_channels, 3, 3});
      const InlinedVector<size_t> perm{2, 3, 1, 0};
      ORT_RETURN_IF_ERROR(onnxruntime::webgpu::TransposeKernel(
          context, kernel, logical_weight_shape, &transposed_kernel, perm));
      kernel = &transposed_kernel;
    }
    const uint32_t input_channels_u32 = onnxruntime::narrow<uint32_t>(input_channels);
    const uint32_t output_channels_u32 = onnxruntime::narrow<uint32_t>(output_channels);
    if (!CanApplyConv2dSpatialTiled(true, conv_attrs_.group, low->DataType(), 3, 3, strides, dilations,
                                    input_channels, output_channels)) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, NOT_IMPLEMENTED,
                             "ResizeConcatConv requires spatial-tiled convolution eligibility.");
    }
    Conv2dSpatialTiledConfig spatial_config;
    ORT_RETURN_IF_NOT(GetConv2dSpatialTiledConfig(output_channels_u32, spatial_config),
                      "Spatial tiled eligibility and configuration disagree.");
    const uint32_t out_h = onnxruntime::narrow<uint32_t>(output_shape_vector[1]);
    const uint32_t out_w = onnxruntime::narrow<uint32_t>(output_shape_vector[2]);
    if (!Conv2dSpatialTiledFitsGeometry(batch, input_height, input_width, input_channels_u32, out_h, out_w,
                                        output_channels_u32, pads[0], pads[1])) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, NOT_IMPLEMENTED,
                             "ResizeConcatConv geometry does not fit the spatial-tiled kernel.");
    }
    const uint32_t dispatch_x = (out_w + spatial_config.tile_width - 1) / spatial_config.tile_width;
    const uint32_t dispatch_y = (out_h + spatial_config.tile_height - 1) / spatial_config.tile_height;
    const uint32_t oc_tiles =
        (output_channels_u32 + spatial_config.output_channels_tile - 1) / spatial_config.output_channels_tile;
    const uint32_t dispatch_z = onnxruntime::narrow<uint32_t>(batch) * oc_tiles;
    const uint32_t cin_vec = input_channels_u32 / 4;
    const uint32_t output_components = spatial_config.output_components;
    const uint32_t cout_vec = output_components == 4 ? output_channels_u32 / 4 : output_channels_u32;
    const InlinedVector<uint32_t> pads_pair{pads[0], pads[1]};
    const auto& limits = context.DeviceLimits();
    if (!Conv2dSpatialTiledFitsDeviceLimits(spatial_config, limits.maxComputeWorkgroupSizeX,
                                            limits.maxComputeWorkgroupSizeY,
                                            limits.maxComputeInvocationsPerWorkgroup,
                                            limits.maxComputeWorkgroupStorageSize)) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, NOT_IMPLEMENTED,
                             "ResizeConcatConv exceeds device limits.");
    }
    const uint64_t weight_buffers =
        onnxruntime::webgpu::GetStorageBufferSegmentCount(kernel->SizeInBytes(), limits.maxStorageBufferBindingSize);
    const uint64_t bias_buffers =
        has_bias ? onnxruntime::webgpu::GetStorageBufferSegmentCount(bias->SizeInBytes(),
                                                                     limits.maxStorageBufferBindingSize)
                 : 0;
    const uint64_t output_buffers =
        onnxruntime::webgpu::GetStorageBufferSegmentCount(output->SizeInBytes(), limits.maxStorageBufferBindingSize);
    const uint64_t storage_buffers =
        onnxruntime::webgpu::GetStorageBufferSegmentCount(low->SizeInBytes(), limits.maxStorageBufferBindingSize) +
        weight_buffers + bias_buffers +
        onnxruntime::webgpu::GetStorageBufferSegmentCount(skip->SizeInBytes(), limits.maxStorageBufferBindingSize) +
        output_buffers;
    if (storage_buffers > limits.maxStorageBuffersPerShaderStage) {
      Tensor concat = context.CreateGPUTensor(low->DataType(), conv_input_shape);
      InlinedVector<float> roi{0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f, 1.0f};
      InlinedVector<float> scales{1.0f,
                                  static_cast<float>(1LL << resize_shift_h_),
                                  static_cast<float>(1LL << resize_shift_w_),
                                  1.0f};
      InlinedVector<const Tensor*> concat_inputs;
      concat_inputs.push_back(skip);
      ORT_RETURN_IF_ERROR(onnxruntime::webgpu::RunResizeConcatProgram(
          context, *low, concat_inputs, 0,
          onnxruntime::ResizeCoordinateTransformationMode::ASYMMETRIC,
          onnxruntime::ResizeNearestMode::FLOOR, false, 0.0f, roi, scales, concat));
      const uint64_t fallback_buffers =
          onnxruntime::webgpu::GetStorageBufferSegmentCount(concat.SizeInBytes(),
                                                            limits.maxStorageBufferBindingSize) +
          weight_buffers + bias_buffers + output_buffers;
      if (fallback_buffers > limits.maxStorageBuffersPerShaderStage) {
        return ORT_MAKE_STATUS(ONNXRUNTIME, NOT_IMPLEMENTED,
                               "ResizeConcatConv fallback exceeds device limits.");
      }
      Conv2dSpatialTiledProgram fallback_program(activation_, has_bias, output_components);
      auto reduced_concat_shape = ReduceShapeByComponents(concat.Shape(), 4);
      auto reduced_fallback_weight_shape = ReduceShapeByComponents(kernel->Shape(), output_components);
      auto reduced_fallback_output_shape = ReduceShapeByComponents(output_shape, output_components);
      fallback_program.CacheHint(activation_.CacheKey())
          .AddInput({&concat, onnxruntime::webgpu::ProgramTensorMetadataDependency::Type,
                     reduced_concat_shape, 4})
          .AddInput({kernel, onnxruntime::webgpu::ProgramTensorMetadataDependency::Type,
                     reduced_fallback_weight_shape, static_cast<int>(output_components)});
      if (has_bias) {
        auto reduced_bias_shape = ReduceShapeByComponents(bias->Shape(), output_components);
        fallback_program.AddInput({bias, onnxruntime::webgpu::ProgramTensorMetadataDependency::Type,
                                   reduced_bias_shape, static_cast<int>(output_components)});
      }
      fallback_program
          .AddOutput({output, onnxruntime::webgpu::ProgramTensorMetadataDependency::Type,
                      reduced_fallback_output_shape, static_cast<int>(output_components)})
          .AddUniformVariables({{onnxruntime::narrow<uint32_t>(input_height)},
                                {onnxruntime::narrow<uint32_t>(input_width)},
                                {out_h},
                                {out_w},
                                {pads_pair},
                                {cin_vec},
                                {cout_vec},
                                {oc_tiles},
                                {dispatch_x},
                                {dispatch_y},
                                {dispatch_z}})
          .SetWorkgroupSize(spatial_config.pixel_threads, spatial_config.output_vectors_tile, 1)
          .SetDispatchGroupSize(dispatch_x, dispatch_y, dispatch_z);
      AppendActivationUniformsData(activation_, fallback_program);
      return context.RunProgram(fallback_program);
    }
    auto reduced_low_shape = ReduceShapeByComponents(low->Shape(), 4);
    auto reduced_skip_shape = ReduceShapeByComponents(skip->Shape(), 4);
    auto reduced_weight_shape = ReduceShapeByComponents(kernel->Shape(), output_components);
    auto reduced_output_shape = ReduceShapeByComponents(output_shape, output_components);
    ResizeConcatConvProgram program(activation_, has_bias, output_components);
    program.CacheHint(activation_.CacheKey())
        .AddInput({low, onnxruntime::webgpu::ProgramTensorMetadataDependency::Type, reduced_low_shape, 4})
        .AddInput({kernel, onnxruntime::webgpu::ProgramTensorMetadataDependency::Type, reduced_weight_shape,
                   static_cast<int>(output_components)});
    if (has_bias) {
      auto reduced_bias_shape = ReduceShapeByComponents(bias->Shape(), output_components);
      program.AddInput({bias, onnxruntime::webgpu::ProgramTensorMetadataDependency::Type, reduced_bias_shape,
                        static_cast<int>(output_components)});
    }
    program.AddInput({skip, onnxruntime::webgpu::ProgramTensorMetadataDependency::Type, reduced_skip_shape, 4})
        .AddOutput({output, onnxruntime::webgpu::ProgramTensorMetadataDependency::Type, reduced_output_shape,
                    static_cast<int>(output_components)})
        .AddUniformVariables({{onnxruntime::narrow<uint32_t>(input_height)},
                              {onnxruntime::narrow<uint32_t>(input_width)},
                              {out_h},
                              {out_w},
                              {pads_pair},
                              {cin_vec},
                              {cout_vec},
                              {oc_tiles},
                              {dispatch_x},
                              {dispatch_y},
                              {dispatch_z},
                              {onnxruntime::narrow<uint32_t>(low_shape[1])},
                              {onnxruntime::narrow<uint32_t>(low_shape[2])},
                              {onnxruntime::narrow<uint32_t>(low_shape[3] / 4)},
                              {onnxruntime::narrow<uint32_t>(skip_shape[3] / 4)},
                              {onnxruntime::narrow<uint32_t>(resize_shift_h_)},
                              {onnxruntime::narrow<uint32_t>(resize_shift_w_)}})
        .SetWorkgroupSize(spatial_config.pixel_threads, spatial_config.output_vectors_tile, 1)
        .SetDispatchGroupSize(dispatch_x, dispatch_y, dispatch_z);
    AppendActivationUniformsData(activation_, program);
    return context.RunProgram(program);
  }

 private:
  int64_t resize_shift_h_ = 0;
  int64_t resize_shift_w_ = 0;
};

ONNX_OPERATOR_KERNEL_EX(
    ResizeConcatConv,
    kMSDomain,
    1,
    kWebGpuExecutionProvider,
    (*KernelDefBuilder::Create())
        .TypeConstraint("T", DataTypeImpl::GetTensorType<float>()),
    ResizeConcatConv);

}  // namespace webgpu
}  // namespace contrib
}  // namespace onnxruntime
