
// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "core/providers/webgpu/shader_helper.h"
#include "core/providers/webgpu/string_macros.h"
#include "core/providers/webgpu/webgpu_supported_types.h"
#include "core/providers/webgpu/nn/pool.h"
#include "core/providers/webgpu/nn/global_average_pool.h"
#include "core/providers/webgpu/webgpu_utils.h"

#include <vector>

namespace onnxruntime {
namespace webgpu {

namespace {

std::vector<uint32_t> NarrowToU32(const TensorShapeVector& shape) {
  std::vector<uint32_t> result;
  result.reserve(shape.size());
  for (auto dim : shape) {
    result.push_back(static_cast<uint32_t>(dim));
  }
  return result;
}

}  // namespace

#define POOLING_KERNEL(op_name, domain, is_nhwc, pool_type, since_version)                                \
  ONNX_OPERATOR_KERNEL_EX(op_name, domain, since_version, kWebGpuExecutionProvider,                       \
                          (*KernelDefBuilder::Create()).TypeConstraint("T", WebGpuSupportedFloatTypes()), \
                          Pool<pool_type, is_nhwc>);

#define POOLING_KERNEL_VERSIONED(op_name, domain, is_nhwc, pool_type, since_version, end_version)                   \
  ONNX_OPERATOR_VERSIONED_KERNEL_EX(op_name, domain, since_version, end_version, kWebGpuExecutionProvider,          \
                                    (*KernelDefBuilder::Create()).TypeConstraint("T", WebGpuSupportedFloatTypes()), \
                                    Pool<pool_type, is_nhwc>);

#define POOLING_KERNEL_WITH_INDICES(op_name, domain, is_nhwc, pool_type, since_version)     \
  ONNX_OPERATOR_KERNEL_EX(op_name, domain, since_version, kWebGpuExecutionProvider,         \
                          (*KernelDefBuilder::Create())                                     \
                              .TypeConstraint("T", WebGpuSupportedFloatTypes())             \
                              .TypeConstraint("I", DataTypeImpl::GetTensorType<int64_t>()), \
                          Pool<pool_type, is_nhwc>);

#define POOLING_KERNEL_VERSIONED_WITH_INDICES(op_name, domain, is_nhwc, pool_type, since_version, end_version) \
  ONNX_OPERATOR_VERSIONED_KERNEL_EX(op_name, domain, since_version, end_version, kWebGpuExecutionProvider,     \
                                    (*KernelDefBuilder::Create())                                              \
                                        .TypeConstraint("T", WebGpuSupportedFloatTypes())                      \
                                        .TypeConstraint("I", DataTypeImpl::GetTensorType<int64_t>()),          \
                                    Pool<pool_type, is_nhwc>);

POOLING_KERNEL_VERSIONED(AveragePool, kOnnxDomain, false, AveragePool, 7, 9)
POOLING_KERNEL_VERSIONED(AveragePool, kMSInternalNHWCDomain, true, AveragePool, 7, 9)
POOLING_KERNEL_VERSIONED(AveragePool, kOnnxDomain, false, AveragePool, 10, 10)
POOLING_KERNEL_VERSIONED(AveragePool, kMSInternalNHWCDomain, true, AveragePool, 10, 10)
POOLING_KERNEL_VERSIONED(AveragePool, kOnnxDomain, false, AveragePool, 11, 18)
POOLING_KERNEL_VERSIONED(AveragePool, kMSInternalNHWCDomain, true, AveragePool, 11, 18)
POOLING_KERNEL_VERSIONED(AveragePool, kOnnxDomain, false, AveragePool, 19, 21)
POOLING_KERNEL_VERSIONED(AveragePool, kMSInternalNHWCDomain, true, AveragePool, 19, 21)
POOLING_KERNEL(AveragePool, kOnnxDomain, false, AveragePool, 22)
POOLING_KERNEL(AveragePool, kMSInternalNHWCDomain, true, AveragePool, 22)
POOLING_KERNEL(GlobalAveragePool, kOnnxDomain, false, AveragePool, 1)
POOLING_KERNEL(GlobalAveragePool, kMSInternalNHWCDomain, true, AveragePool, 1)

POOLING_KERNEL_VERSIONED(MaxPool, kOnnxDomain, false, MaxPool<1>, 1, 7)
POOLING_KERNEL_VERSIONED(MaxPool, kMSInternalNHWCDomain, true, MaxPool<1>, 1, 7)
POOLING_KERNEL_VERSIONED_WITH_INDICES(MaxPool, kOnnxDomain, false, MaxPool<8>, 8, 9)
POOLING_KERNEL_VERSIONED_WITH_INDICES(MaxPool, kMSInternalNHWCDomain, true, MaxPool<8>, 8, 9)
POOLING_KERNEL_VERSIONED_WITH_INDICES(MaxPool, kOnnxDomain, false, MaxPool<8>, 10, 10)
POOLING_KERNEL_VERSIONED_WITH_INDICES(MaxPool, kMSInternalNHWCDomain, true, MaxPool<8>, 10, 10)
POOLING_KERNEL_VERSIONED_WITH_INDICES(MaxPool, kOnnxDomain, false, MaxPool<8>, 11, 11)
POOLING_KERNEL_VERSIONED_WITH_INDICES(MaxPool, kMSInternalNHWCDomain, true, MaxPool<8>, 11, 11)
POOLING_KERNEL_WITH_INDICES(MaxPool, kOnnxDomain, false, MaxPool<8>, 12)
POOLING_KERNEL_WITH_INDICES(MaxPool, kMSInternalNHWCDomain, true, MaxPool<8>, 12)
POOLING_KERNEL(GlobalMaxPool, kOnnxDomain, false, MaxPool<1>, 1)
POOLING_KERNEL(GlobalMaxPool, kMSInternalNHWCDomain, true, MaxPool<1>, 1)

// The internal NHWC domain defines LpPool 11 and 18 (which also serves opset 22) and GlobalLpPool 2.
// Earlier LpPool versions are left to the CPU EP as the layout transformer has no NHWC schema for them.
POOLING_KERNEL_VERSIONED(LpPool, kOnnxDomain, false, LpPool, 11, 17)
POOLING_KERNEL_VERSIONED(LpPool, kMSInternalNHWCDomain, true, LpPool, 11, 17)
POOLING_KERNEL_VERSIONED(LpPool, kOnnxDomain, false, LpPool, 18, 21)
POOLING_KERNEL(LpPool, kMSInternalNHWCDomain, true, LpPool, 18)
POOLING_KERNEL(LpPool, kOnnxDomain, false, LpPool, 22)
POOLING_KERNEL_VERSIONED(GlobalLpPool, kOnnxDomain, false, LpPool, 2, 21)
POOLING_KERNEL(GlobalLpPool, kOnnxDomain, false, LpPool, 22)
POOLING_KERNEL(GlobalLpPool, kMSInternalNHWCDomain, true, LpPool, 2)

Status PoolProgram::GenerateShaderCode(ShaderHelper& shader) const {
  // The value type carries the component count: for NHWC the channel is innermost and pooling
  // never crosses it, so a thread can carry four channels through the same window arithmetic.
  const auto& input = shader.AddInput("input", ShaderUsage::UseUniform | ShaderUsage::UseValueTypeAlias);
  const auto& output = shader.AddOutput("output", ShaderUsage::UseUniform);

  const bool is_max_pool = pool_type_ == onnxruntime::PoolType::kMaxPool;
  const bool is_lp_pool = pool_type_ == onnxruntime::PoolType::kLpPool;
  const bool is_average_pool = pool_type_ == onnxruntime::PoolType::kAveragePool;

  // Declare and initialize the variables needed.
  std::string var_decl_code;
  // Process each element in the pooling window.
  std::string sampling_code;
  // Accumulate the AveragePool divisor (`count`) for the current window.
  std::string counting_code;
  // Calculate the output value for each pooling window.
  std::string downsampling_code;
  // The value written to the output, computed from `value`.
  std::string result_expr = "value";

  constexpr const size_t kStringInitialSize = 128;
  if (is_max_pool) {
    SS(var_decl_ss, kStringInitialSize);
    var_decl_ss << "  var value = input_value_t(" << (is_float16_ ? "-65504.0h" : "-3.4028234663852886e+38f") << ");\n";
    var_decl_code = SS_GET(var_decl_ss);

    sampling_code = "      value = max(value, x_val);\n";
    if (use_parallel_reduction_) {
      downsampling_code = "  sum_or_max_shared[local_idx] = value;\n";
    }
  } else if (is_lp_pool) {
    // sum(|x|^p) is accumulated in f32 so that float16 inputs don't overflow; padding contributes 0.
    const int components = input.NumComponents();
    const std::string f32_value_type = components == 1 ? "f32" : MakeString("vec", components, "<f32>");
    var_decl_code = "  var value = " + f32_value_type + "(0);\n";
    if (lp_p_ == 1) {
      sampling_code = "      value += abs(" + f32_value_type + "(x_val));\n";
      result_expr = "input_value_t(value)";
    } else if (lp_p_ == 2) {
      sampling_code = "      let x_f32 = " + f32_value_type + "(x_val);\n      value += x_f32 * x_f32;\n";
      result_expr = "input_value_t(sqrt(value))";
    } else {
      const std::string p = MakeStringWithClassicLocale(lp_p_, ".0");
      sampling_code = "      value += pow(abs(" + f32_value_type + "(x_val)), " + f32_value_type + "(" + p + "));\n";
      result_expr = "input_value_t(pow(value, " + f32_value_type + "(1.0 / " + p + ")))";
    }
    if (use_parallel_reduction_) {
      downsampling_code = "  sum_or_max_shared[local_idx] = value;\n";
    }
  } else {
    SS(var_decl_ss, kStringInitialSize);
    var_decl_ss << "  var value = input_value_t(0);\n";
    // count (the averaging divisor) is accumulated in the kernel loop for both modes. A fixed
    // kernel_size divisor would be wrong under count_include_pad + ceil_mode: ceil_mode can extend
    // the last window past the padded region, and those overflow cells must not be counted.
    var_decl_ss << "  var count = u32(0);\n";
    var_decl_code = SS_GET(var_decl_ss);

    // Only real (non-pad) input cells contribute to the sum.
    sampling_code = "      value += x_val;\n";

    // Divisor: with count_include_pad, count every cell inside the padded region (excluding only the
    // ceil_mode overflow cells, flagged by is_outside_padded_region); otherwise count real input
    // cells only. is_pad / is_outside_padded_region are computed in the kernel loop below.
    counting_code = count_include_pad_
                        ? "    if (!is_outside_padded_region) {\n      count++;\n    }\n"
                        : "    if (!is_pad) {\n      count++;\n    }\n";

    SS(downsampling_ss, kStringInitialSize);
    if (use_parallel_reduction_) {
      downsampling_ss << "  sum_or_max_shared[local_idx] = value;\n"
                      << "  count_shared[local_idx] = count;\n";
    } else {
      // Guard against an all-padding window (count == 0): leave value at 0 instead of dividing by zero.
      downsampling_ss << "  if (count > 0u) {\n"
                      << "    value /= input_value_t(" << (is_float16_ ? "f16" : "f32") << "(count));\n"
                      << "  }\n";
    }
    downsampling_code = SS_GET(downsampling_ss);
  }

  const auto kernel_rank = kernel_shape_.size();
  const auto pads_rank = kernel_shape_.size() * 2;
  // The dimension index for H or D1
  const auto data_dim_begin = is_nhwc_ ? 1 : 2;
  // The dimension index after W or Dn
  auto data_dim_end = input.Rank();
  data_dim_end = is_nhwc_ ? data_dim_end - 1 : data_dim_end;

  // For AveragePool with count_include_pad, detect window cells that fall beyond the padded region
  // (input + end padding). ceil_mode can round the output size up and push the last window past that
  // boundary; such cells must be excluded from the divisor. x_indices are u32 and underflow for the
  // begin-pad cells (which ARE inside the padded region), so use signed arithmetic; only the end side
  // can overflow, since the smallest window position is -pad_begin.
  std::string outside_flag_decl;
  std::string overflow_check_code;
  if (is_average_pool && count_include_pad_) {
    outside_flag_decl = "    var is_outside_padded_region = false;\n";
    SS(overflow_ss, kStringInitialSize);
    overflow_ss
        << "      let signed_pos = i32(y_indices[j]) * i32(" << GetElementAt("uniforms.strides", "d_idx", kernel_rank) << ")"
        << " + i32(k_indices[d_idx]) - i32(" << GetElementAt("uniforms.pads", "d_idx", pads_rank) << ");\n"
        << "      if (signed_pos >= i32(j_dim_len) + i32("
        << GetElementAt("uniforms.pads", "d_idx + " + std::to_string(kernel_rank), pads_rank) << ")) {\n"
        << "        is_outside_padded_region = true;\n"
        << "      }\n";
    overflow_check_code = SS_GET(overflow_ss);
  }

  // When no per-dimension overflow check runs (MaxPool, or AveragePool without count_include_pad), a
  // window cell that falls outside the input is pure padding and later dimensions cannot change that
  // verdict -- so break out of the dimension loop early. With the overflow check present (AveragePool
  // + count_include_pad) every dimension must be visited, so this stays empty (no early break).
  std::string pad_break_code = overflow_check_code.empty() ? "        break;\n" : "";

  std::string sum_or_max_shared;
  if (use_parallel_reduction_) {
    shader.AdditionalImplementation()
        << "var<workgroup> sum_or_max_shared : array<" << (is_float16_ && !is_lp_pool ? "f16" : "f32") << ",workgroup_size_x >;\n"
        << (is_average_pool ? "var<workgroup> count_shared : array<u32, workgroup_size_x>;\n" : "");

    SS(shared_ss, 512);
    std::string sum_or_max_shared_op;
    std::string count_shared_op;
    if (is_max_pool) {
      sum_or_max_shared_op = "sum_or_max_shared[local_idx] = max(sum_or_max_shared[local_idx], sum_or_max_shared[local_idx + reduce_size]);\n";
    } else {
      sum_or_max_shared_op = "sum_or_max_shared[local_idx] += sum_or_max_shared[local_idx + reduce_size];\n";
    }
    if (is_average_pool) {
      count_shared_op = "count_shared[local_idx] += count_shared[local_idx + reduce_size];\n";
    }

    shared_ss << "  workgroupBarrier();\n"
              << "  var reduce_size : u32 = workgroup_size_x;\n"
              << "  for (var curr_size = reduce_size >> 1;  curr_size > 0; curr_size = reduce_size >> 1) {\n"
              << "    reduce_size = curr_size + (reduce_size & 1);\n"
              << "    if (local_idx < curr_size) {\n"
              << "      " << sum_or_max_shared_op
              << "      " << count_shared_op
              << "    }\n"
              << "    workgroupBarrier();\n"
              << "  }\n";
    sum_or_max_shared = SS_GET(shared_ss);
  }
  std::string kernel_loop_decl_code = use_parallel_reduction_ ? "  for (var i: u32 = local_idx; i < uniforms.kernel_size; i += workgroup_size_x) {\n" : "  for (var i: u32 = 0; i < uniforms.kernel_size; i++) {\n";

  SS(output_ss, kStringInitialSize);
  if (use_parallel_reduction_) {
    output_ss << "  if (local_idx == 0) {\n"
              << "    value = sum_or_max_shared[0];\n";
    if (is_average_pool) {
      // Guard against an all-padding window (count == 0): leave value at 0 instead of dividing by zero.
      output_ss << "    if (count_shared[0] > 0u) {\n"
                << "      value /= " << (is_float16_ ? "f16" : "f32") << "(count_shared[0]);\n"
                << "    }\n";
    }
    output_ss << "    " << output.SetByOffset("workgroup_idx", result_expr) << ";\n"
              << "  }\n";
  } else {
    output_ss << "  " << output.SetByOffset("global_idx", result_expr) << ";\n";
  }
  std::string output_code = SS_GET(output_ss);

  auto& body = shader.MainFunctionBody();
  body << (use_parallel_reduction_ ? "" : shader.GuardAgainstOutOfBoundsWorkgroupSizes("uniforms.output_size"))
       << "  let y_indices = " << output.OffsetToIndices((use_parallel_reduction_ ? "workgroup_idx" : "global_idx")) << ";\n"
       << "  var x_indices = y_indices;\n"
       << "  var k_indices: array<u32, " << kernel_rank << ">;\n"
       << var_decl_code
       << kernel_loop_decl_code
       << "    var offset = i;\n"
       // ---- Compute offset to indices in pooling window.
       << "    for (var j = 0; j < " << kernel_rank << "; j++) {\n"
       << "      k_indices[j] = offset / " << GetElementAt("uniforms.kernel_strides", "j", kernel_rank) << ";\n"
       << "      offset = offset % " << GetElementAt("uniforms.kernel_strides", "j", kernel_rank) << ";\n"
       << "    }\n"
       // ---- Apply dilations in pooling window.
       << "    for (var j = 0; j < " << kernel_rank << "; j++) {\n"
       << "      k_indices[j] *= " << GetElementAt("uniforms.dilations", "j", kernel_rank) << ";\n"
       << "    }\n"
       << "    var is_pad = false;\n"
       << outside_flag_decl
       // ---- Compute x_indices in each data dimension
       << "    for (var j = " << data_dim_begin << "; j < " << data_dim_end << "; j++) {\n"
       << "      let d_idx = j - " << data_dim_begin << ";\n"
       << "      x_indices[j] = y_indices[j] * " << GetElementAt("uniforms.strides", "d_idx", kernel_rank) << ";\n"
       << "      x_indices[j] += k_indices[d_idx];\n"
       << "      x_indices[j] -= " << GetElementAt("uniforms.pads", "d_idx", pads_rank) << ";\n"
       << "      let j_dim_len = " << input.IndicesGet("uniforms.input_shape", "j") << ";\n"
       // ------ Check if x_indices[j] is out of bounds to handle padding. Once a cell is known to be
       //        padding, later dimensions can't change that, so break early -- EXCEPT under
       //        AveragePool + count_include_pad, where the overflow check below must run for every
       //        spatial dimension (pad_break_code is empty in that case).
       << "      if (x_indices[j] < 0 || x_indices[j] >= j_dim_len) {\n"
       << "        is_pad = true;\n"
       << pad_break_code
       << "      }\n"
       << overflow_check_code
       << "    }\n"
       << "    if (!is_pad) {\n"
       << "      let x_val = " << input.GetByIndices("x_indices") << ";\n"
       << sampling_code
       << "    }\n"
       << counting_code
       << "  }\n"
       << downsampling_code
       << sum_or_max_shared
       << output_code;

  return Status::OK();
}

// Threads a parallel-reduction workgroup uses to co-operate on one output element's kernel window.
constexpr uint32_t kParallelReductionWorkgroupSize = 128;

// Below this many workgroups a dispatch leaves compute units idle. WebGPU reports no compute-unit
// count, so this is a fixed value chosen to sit under discrete GPUs and over integrated ones.
constexpr uint32_t kMinDispatchGroupsToFillDevice = 64;

template <typename PoolType, bool is_nhwc>
Status Pool<PoolType, is_nhwc>::ComputeInternal(ComputeContext& context) const {
  // TODO: support 'column major' storage_order.
  ORT_RETURN_IF_NOT(pool_attrs_.storage_order == 0, "Using column major storage_order is not supported yet.");

  // TODO: support 'Indices' output.
  ORT_RETURN_IF_NOT(context.OutputCount() == 1, "The Indices output is not supported yet.");

  const auto* X = context.Input<Tensor>(0);
  const TensorShape& x_shape = X->Shape();
  const auto input_shape = x_shape.AsShapeVector();
  ORT_RETURN_IF_NOT(input_shape.size() >= 3, "Input dimension cannot be less than 3.");

  auto kernel_shape = pool_attrs_.kernel_shape;
  auto strides = pool_attrs_.strides;
  auto pads = pool_attrs_.pads;
  auto dilations = pool_attrs_.dilations;
  // Global pooling is equivalent to having the kernel size equal to the spatial dimension of input tensor.
  if (pool_attrs_.global_pooling) {
    if (!is_nhwc) {
      kernel_shape.assign(input_shape.begin() + 2, input_shape.end());
    } else {
      kernel_shape.assign(input_shape.begin() + 1, input_shape.end() - 1);
    }
    // No padding.
    pads.assign(2 * kernel_shape.size(), 0);
    // Stride of 1.
    strides.assign(kernel_shape.size(), 1);
    // Dilation of 1.
    dilations.assign(kernel_shape.size(), 1);
  }

  // Calculate the output shape
  const auto out_channel = x_shape[is_nhwc ? input_shape.size() - 1 : 1];
  const auto output_shape = pool_attrs_.SetOutputSize(x_shape, out_channel, &pads, is_nhwc);
  Tensor* Y = context.Output(0, output_shape);
  if (Y->Shape().Size() == 0) {
    return Status::OK();
  }

  if constexpr (is_nhwc && PoolType::type == onnxruntime::PoolType::kAveragePool) {
    if (pool_attrs_.global_pooling &&
        X->Shape().Size() / Y->Shape().Size() >= kParallelReductionWorkgroupSize) {
      // Keep the generic serial path when output parallelism is sufficient.
      const uint64_t packed_output_size = static_cast<uint64_t>(Y->Shape().Size()) / GetMaxComponents(out_channel);
      const uint32_t group_size = WORKGROUP_SIZE;
      const uint64_t serial_dispatch_groups = (packed_output_size + group_size - 1) / group_size;
      if (serial_dispatch_groups < kMinDispatchGroupsToFillDevice) {
        return ComputeGlobalAveragePoolNhwc(context, *X, *Y);
      }
    }
  }

  std::vector<uint32_t> kernel_strides(kernel_shape.size());
  ORT_ENFORCE(!kernel_shape.empty(), "kernel_shape must have at least one element.");
  // Calculate the kernel element strides for each dimension in reverse order. For example:
  //   kernel_shape = [3, 2], kernel_strides = [2, 1]
  //   kernel_shape = [2, 3, 2], kernel_strides = [6, 2, 1]
  for (size_t i = kernel_shape.size(); i > 0; --i) {
    if (i == kernel_shape.size()) {
      kernel_strides[i - 1] = 1;
    } else {
      kernel_strides[i - 1] = kernel_strides[i] * gsl::narrow_cast<uint32_t>(kernel_shape[i]);
    }
  }

  constexpr onnxruntime::PoolType pool_type = PoolType::type;
  bool is_float16 = X->GetElementType() == ONNX_NAMESPACE::TensorProto_DataType_FLOAT16;
  bool count_include_pad = pool_type == onnxruntime::PoolType::kAveragePool && pool_attrs_.count_include_pad;

  // Number of elements
  uint32_t output_size = gsl::narrow_cast<uint32_t>(Y->Shape().Size());
  uint32_t kernel_size = gsl::narrow_cast<uint32_t>(TensorShape{kernel_shape}.Size());

  const auto pads_u32 = NarrowToU32(pads);
  const auto strides_u32 = NarrowToU32(strides);
  const auto dilations_u32 = NarrowToU32(dilations);

  // NHWC keeps the channel innermost and pooling never mixes channels, so one thread can carry
  // four of them through the same window loop. The window arithmetic, which is what this kernel
  // spends its time on, is then paid once per four elements instead of once per element.
  int components = is_nhwc ? GetMaxComponents(out_channel) : 1;

  const uint32_t serial_dispatch_groups =
      static_cast<uint32_t>((output_size / components + WORKGROUP_SIZE - 1) / WORKGROUP_SIZE);
  // The serial path gives each output element one thread that loops the whole window, so its
  // parallelism is output_size alone. The parallel path spends a workgroup per output element and
  // reduces the window across its threads. Select on whether the serial path fills the device, not
  // on output size: a small output with a large window holds plenty of work either way.
  const bool use_parallel_reduction =
      serial_dispatch_groups < kMinDispatchGroupsToFillDevice && kernel_size >= kParallelReductionWorkgroupSize;
  if (use_parallel_reduction) {
    // That path reduces one window across a workgroup, which the per-channel vectorization has
    // nothing to fold into; leave it scalar.
    components = 1;
  }
  output_size /= components;

  PoolProgram program{pool_type, lp_p_, is_nhwc, kernel_shape, is_float16, count_include_pad, use_parallel_reduction};

  program
      .CacheHint(kernel_shape.size(), static_cast<int>(pool_type), lp_p_, is_nhwc, is_float16, count_include_pad,
                 use_parallel_reduction)
      .AddInputs({{X, ProgramTensorMetadataDependency::TypeAndRank, components}})
      .AddOutputs({{Y, ProgramTensorMetadataDependency::None, components}})
      .AddUniformVariables({output_size, kernel_size,
                            gsl::span<const uint32_t>(kernel_strides.data(), kernel_strides.size()),
                            gsl::span<const uint32_t>(pads_u32.data(), pads_u32.size()),
                            gsl::span<const uint32_t>(strides_u32.data(), strides_u32.size()),
                            gsl::span<const uint32_t>(dilations_u32.data(), dilations_u32.size())});

  if (use_parallel_reduction) {
    program.SetWorkgroupSize(kParallelReductionWorkgroupSize)
        .SetDispatchGroupSize(output_size);
  } else {
    program.SetDispatchGroupSize(serial_dispatch_groups);
  }

  return context.RunProgram(program);
}

}  // namespace webgpu
}  // namespace onnxruntime
