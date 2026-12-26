// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <string>

#include "core/common/inlined_containers.h"
#include "core/providers/common.h"
#include "core/providers/webgpu/math/softmax.h"
#include "core/providers/webgpu/tensor/transpose.h"
#include "core/providers/cpu/tensor/utils.h"
#include "core/providers/webgpu/shader_variable.h"
#include "core/providers/webgpu/shader_helper.h"
#include "core/providers/webgpu/webgpu_supported_types.h"
#include "core/providers/webgpu/webgpu_utils.h"
namespace onnxruntime {
namespace webgpu {

ONNX_OPERATOR_VERSIONED_KERNEL_EX(
    Softmax,
    kOnnxDomain,
    1, 10,
    kWebGpuExecutionProvider,
    (*KernelDefBuilder::Create())
        .TypeConstraint("T", WebGpuSupportedNumberTypes()),
    Softmax);

ONNX_OPERATOR_VERSIONED_KERNEL_EX(
    Softmax,
    kOnnxDomain,
    11, 12,
    kWebGpuExecutionProvider,
    (*KernelDefBuilder::Create())
        .TypeConstraint("T", WebGpuSupportedNumberTypes()),
    Softmax);

ONNX_OPERATOR_KERNEL_EX(
    Softmax,
    kOnnxDomain,
    13,
    kWebGpuExecutionProvider,
    (*KernelDefBuilder::Create())
        .TypeConstraint("T", WebGpuSupportedNumberTypes()),
    Softmax);

ONNX_OPERATOR_VERSIONED_KERNEL_EX(
    LogSoftmax, kOnnxDomain, 1, 10, kWebGpuExecutionProvider,
    (*KernelDefBuilder::Create()).TypeConstraint("T", WebGpuSupportedFloatTypes()), Softmax);

ONNX_OPERATOR_VERSIONED_KERNEL_EX(
    LogSoftmax, kOnnxDomain, 11, 12, kWebGpuExecutionProvider,
    (*KernelDefBuilder::Create()).TypeConstraint("T", WebGpuSupportedFloatTypes()), Softmax);

ONNX_OPERATOR_KERNEL_EX(
    LogSoftmax, kOnnxDomain, 13, kWebGpuExecutionProvider,
    (*KernelDefBuilder::Create()).TypeConstraint("T", WebGpuSupportedFloatTypes()), Softmax);

Status LogSoftmaxProgram::GenerateShaderCode(ShaderHelper& shader) const {
  const auto& input = shader.AddInput("x", ShaderUsage::UseElementTypeAlias);
  const auto& output = shader.AddOutput("result", ShaderUsage::UseElementTypeAlias);
  shader.AdditionalImplementation()
      << "var<workgroup> maxima: array<f32, " << workgroup_size_ << ">;\n"
      << "var<workgroup> pivots: array<u32, " << workgroup_size_ << ">;\n"
      << "var<workgroup> tails: array<f32, " << workgroup_size_ << ">;\n"
      << "var<workgroup> invalid: array<u32, " << workgroup_size_ << ">;\n"
      // WGSL has no log1p. The atanh series avoids forming a rounded 1 + tail.
      << "fn logNormalizer(tail: f32) -> f32 {\n"
      << "  if (tail < 1.0) {\n"
      << "    let z = tail / (2.0 + tail);\n"
      << "    let z2 = z * z;\n"
      << "    return 2.0 * z * (1.0 + z2 * (1.0/3.0 + z2 * (1.0/5.0 + z2 * "
         "(1.0/7.0 + z2 * (1.0/9.0 + z2 * (1.0/11.0 + z2/13.0))))));\n"
      << "  }\n"
      << "  return log(1.0 + tail);\n"
      << "}\n";
  shader.MainFunctionBody()
      << "if (workgroup_idx >= uniforms.rows) { return; }\n"
      << "let lane = local_idx;\n"
      << "let base = workgroup_idx * uniforms.cols;\n"
      << "var maximum = -3.4028234663852886e+38f;\n"
      << "var pivot = uniforms.cols;\n"
      << "var invalid_row = 0u;\n"
      << "for (var col = lane; col < uniforms.cols; col += " << workgroup_size_ << "u) {\n"
      << "  let value = f32(" << input.GetByOffset("base + col") << ");\n"
      << "  let bits = bitcast<u32>(value);\n"
      << "  if ((bits & 0x7fffffffu) > 0x7f800000u || bits == 0x7f800000u) { invalid_row = 1u; }\n"
      << "  if (value > maximum || (value == maximum && col < pivot)) {\n"
      << "    maximum = value;\n"
      << "    pivot = col;\n"
      << "  }\n"
      << "}\n"
      << "maxima[lane] = maximum;\n"
      << "pivots[lane] = pivot;\n"
      << "invalid[lane] = invalid_row;\n"
      << "workgroupBarrier();\n"
      << "for (var stride = " << workgroup_size_ / 2 << "u; stride > 0u; stride >>= 1u) {\n"
      << "  if (lane < stride) {\n"
      << "    let rhs = lane + stride;\n"
      << "    invalid[lane] |= invalid[rhs];\n"
      << "    if (maxima[rhs] > maxima[lane] || "
         "(maxima[rhs] == maxima[lane] && pivots[rhs] < pivots[lane])) {\n"
      << "      maxima[lane] = maxima[rhs];\n"
      << "      pivots[lane] = pivots[rhs];\n"
      << "    }\n"
      << "  }\n"
      << "  workgroupBarrier();\n"
      << "}\n"
      << "maximum = maxima[0];\n"
      << "pivot = pivots[0];\n"
      << "var tail = 0.0f;\n"
      << "for (var col = lane; col < uniforms.cols; col += " << workgroup_size_ << "u) {\n"
      << "  if (col != pivot) {\n"
      << "    tail += exp(f32(" << input.GetByOffset("base + col") << ") - maximum);\n"
      << "  }\n"
      << "}\n"
      << "tails[lane] = tail;\n"
      << "workgroupBarrier();\n"
      << "for (var stride = " << workgroup_size_ / 2 << "u; stride > 0u; stride >>= 1u) {\n"
      << "  if (lane < stride) { tails[lane] += tails[lane + stride]; }\n"
      << "  workgroupBarrier();\n"
      << "}\n"
      << "let normalizer = logNormalizer(tails[0]);\n"
      // WGSL rejects non-finite constant expressions, so bitcast a runtime let.
      << "let nan_bits = 0x7fc00000u;\n"
      // The runtime-zero bit operation prevents fast-math from reassociating the subtractions.
      << "let opaque_zero = uniforms.cols >> 31u;\n"
      << "for (var col = lane; col < uniforms.cols; col += " << workgroup_size_ << "u) {\n"
      << "  let shifted = bitcast<f32>(bitcast<u32>(f32(" << input.GetByOffset("base + col")
      << ") - maximum) | opaque_zero);\n"
      << "  let value = result_element_t(select(shifted - normalizer, bitcast<f32>(nan_bits), "
         "invalid[0] != 0u || pivot == uniforms.cols));\n"
      << output.SetByOffset("base + col", "value") << "\n"
      << "}\n";
  return Status::OK();
}

static std::string MaxVector(const std::string& name, int components) {
  switch (components) {
    case 1:
      return name;
    case 2:
      return "max(" + name + ".x, " + name + ".y)";
    case 3:
      return "max(max(" + name + ".x, " + name + ".y), " + name + ".z)";
    case 4:
      return "max(max(" + name + ".x, " + name + ".y), max(" + name + ".z, " + name + ".w))";
    default:
      ORT_THROW("Unsupported number of components: ", components);
  }
}

// Online Softmax implementation as described in https://arxiv.org/abs/1805.02867
Status SoftmaxProgram::GenerateShaderCode(ShaderHelper& shader) const {
  // Add input and output variables
  const auto& input = shader.AddInput("x", ShaderUsage::UseUniform | ShaderUsage::UseIndicesTypeAlias |
                                               ShaderUsage::UseValueTypeAlias | ShaderUsage::UseElementTypeAlias);
  const auto& output = shader.AddOutput("result", ShaderUsage::UseUniform | ShaderUsage::UseIndicesTypeAlias);
  int components = input.NumComponents();

  const std::string thread_max_scalar_decl = is_fp32_
                                                 ? "var thread_max = x_element_t(-3.4028234663852886e+38f);\n"
                                                 : "var thread_max = x_element_t(-65504.0h);\n";

  // Define shared memory for row max and row sum
  shader.AdditionalImplementation()
      << "var<workgroup> row_max_shared : x_value_t;\n"
      << "var<workgroup> row_sum_shared : x_value_t;\n"
      << "var<workgroup> thread_max_scalar_shared : array<x_element_t, " << wg_ << ">;\n"
      << "var<workgroup> thread_sum_scalar_shared : array<x_element_t, " << wg_ << ">;\n";

  // Tensors over maxStorageBufferBindingSize are bound as several segments, which the by-offset
  // accessors handle, so the buffers must not be indexed directly.
  shader.AdditionalImplementation()
      << "fn getValue(row: i32, col: i32, row_stride: i32) -> x_value_t {\n"
      << "  let index = u32(row) * u32(row_stride) + u32(col);\n"
      << "  return " << input.GetByOffset("index") << ";\n"
      << "}\n"
      << "fn setValue(row: i32, col: i32, row_stride: i32, value: x_value_t) {\n"
      << "  let index = u32(row) * u32(row_stride) + u32(col);\n"
      << "  " << output.SetByOffset("index", "value") << "\n"
      << "}\n";

  // Each workgroup handles one row. Large dispatches are reshaped into several dimensions, which can add
  // workgroups past the last row, so the whole workgroup leaves before any access or barrier.
  shader.MainFunctionBody()
      << "  if (workgroup_idx >= uniforms.rows) {\n"
      << "    return;\n"
      << "  }\n"
      << "  let gindex = i32(global_idx);\n"
      << "  let lindex = i32(local_idx);\n"
      << "  const wg = " << wg_ << ";\n"
      << "  let row = gindex / wg;\n"
      << "  let cols = uniforms.packedCols;\n"
      << "  let row_stride : i32 = uniforms.packedCols;\n"

      // Online accumulation: track scalar running max and scalar running sum.
      << thread_max_scalar_decl
      << "  var thread_sum = x_element_t(0.0);\n"
      << "  for (var col = lindex; col < cols; col += wg) {\n"
      << "    let value = getValue(row, col, row_stride);\n"
      << "    let value_max = x_element_t(" << MaxVector("value", components) << ");\n"
      << "    let new_max = max(thread_max, value_max);\n"
      << "    let shifted_exp = exp(value - x_value_t(new_max));\n"
      << "    thread_sum = thread_sum * exp(thread_max - new_max) + x_element_t(" << SumVector("shifted_exp", components) << ");\n"
      << "    thread_max = new_max;\n"
      << "  }\n"
      << "  thread_max_scalar_shared[lindex] = thread_max;\n"
      << "  thread_sum_scalar_shared[lindex] = thread_sum;\n"
      << "  workgroupBarrier();\n"

      // Merge per-thread online states.
      << "  for (var curr_size = wg >> 1; curr_size > 0; curr_size = curr_size >> 1) {\n"
      << "    if (lindex < curr_size) {\n"
      << "      let rhs_max = thread_max_scalar_shared[lindex + curr_size];\n"
      << "      let rhs_sum = thread_sum_scalar_shared[lindex + curr_size];\n"
      << "      let lhs_max = thread_max_scalar_shared[lindex];\n"
      << "      let lhs_sum = thread_sum_scalar_shared[lindex];\n"
      << "      let merged_max = max(lhs_max, rhs_max);\n"
      << "      thread_sum_scalar_shared[lindex] = lhs_sum * exp(lhs_max - merged_max) + rhs_sum * exp(rhs_max - merged_max);\n"
      << "      thread_max_scalar_shared[lindex] = merged_max;\n"
      << "    }\n"
      << "    workgroupBarrier();\n"
      << "  }\n"
      << "  if (lindex == 0) {\n"
      << "    row_max_shared = x_value_t(thread_max_scalar_shared[0]);\n"
      << "    row_sum_shared = x_value_t(thread_sum_scalar_shared[0]);\n"
      << "  }\n"
      << "  workgroupBarrier();\n"

      // Calculate the final value for each element in the row
      << "  for (var col = lindex; col < cols; col += wg) {\n"
      << "    var value = exp(getValue(row, col, row_stride) - row_max_shared) / row_sum_shared;\n"
      << "    // max operation protects against NaN since all values should be >=0\n"
      << "    value = max(value, x_value_t(0.0));\n"
      << "    setValue(row, col, row_stride, value);\n"
      << "  }\n";

  return Status::OK();
}

Status Softmax::ComputeInternal(ComputeContext& context) const {
  const auto* input_tensor = context.Input(0);
  const TensorShape& input_shape = input_tensor->Shape();
  size_t input_rank = input_shape.NumDimensions();
  auto* output_tensor = context.Output(0, input_shape);
  // normalize axis
  size_t axis = static_cast<size_t>(HandleNegativeAxis(axis_, input_rank));
  if (input_shape.Size() == 0) {
    return Status::OK();
  }
  ORT_RETURN_IF(log_softmax_ && input_shape.Size() > INT32_MAX,
                "WebGPU LogSoftmax supports at most ", INT32_MAX, " elements, but received ",
                input_shape.Size(), ". Split the input into smaller batches.");
  // The `axis` attribute of the opset lower than version 13 describes the axis of the inputs when coerced to 2D,
  // the 0th axis most likely describes the batch_size, so transpose is not required on old opset versions.
  bool is_transpose_required = axis < input_rank - 1 && opset_ >= 13;

  TensorShape transposed_input_shape;
  Tensor transposed_input_tensor;
  Tensor intermediate_output;
  InlinedVector<size_t> perm(input_rank);

  if (is_transpose_required) {
    std::iota(std::begin(perm), std::end(perm), 0);
    perm[axis] = input_rank - 1;
    perm[input_rank - 1] = axis;

    TensorShapeVector transposed_input_dims;
    for (auto e : perm) {
      transposed_input_dims.push_back(input_shape[e]);
    }

    transposed_input_shape = TensorShape(transposed_input_dims);
    transposed_input_tensor = context.CreateGPUTensor(input_tensor->DataType(), transposed_input_shape);
    ORT_RETURN_IF_ERROR(Transpose::DoTranspose(context, perm, *input_tensor, transposed_input_tensor));
    intermediate_output = context.CreateGPUTensor(output_tensor->DataType(), transposed_input_shape);
  }

  // The `axis` attribute of the opset lower than version 13 separates input tensor's dimensions into two parts,
  // one part is treated as batch size, and the other part is performed by Softmax.
  const int64_t cols = is_transpose_required ? transposed_input_shape[input_rank - 1] : (opset_ >= 13 ? input_shape[input_rank - 1] : input_shape.SizeFromDimension(axis));
  const int64_t rows = input_shape.Size() / cols;
  const int64_t components = GetMaxComponents(cols);
  const auto packed_cols = cols / components;
  uint32_t workgroup_size = rows == 1 ? 256 : 64;
  // check input tensor element type is float
  const bool is_fp32 = input_tensor->GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;

  if (log_softmax_) {
    LogSoftmaxProgram program{workgroup_size};
    program
        .AddInputs({{is_transpose_required ? &transposed_input_tensor : input_tensor,
                     ProgramTensorMetadataDependency::TypeAndRank}})
        .AddOutputs({{is_transpose_required ? &intermediate_output : output_tensor,
                      ProgramTensorMetadataDependency::TypeAndRank}})
        .SetWorkgroupSize(workgroup_size)
        .SetDispatchGroupSize(static_cast<uint32_t>(rows))
        .AddUniformVariables({{static_cast<uint32_t>(cols)}, {static_cast<uint32_t>(rows)}});
    ORT_RETURN_IF_ERROR(context.RunProgram(program));
    if (is_transpose_required) {
      ORT_RETURN_IF_ERROR(Transpose::DoTranspose(context, perm, intermediate_output, *output_tensor));
    }
    return Status::OK();
  }

  SoftmaxProgram program{workgroup_size, is_fp32};
  if (is_transpose_required) {
    program
        .AddInputs({{&transposed_input_tensor, ProgramTensorMetadataDependency::TypeAndRank, static_cast<int>(components)}})
        .AddOutputs({{&intermediate_output, ProgramTensorMetadataDependency::TypeAndRank, static_cast<int>(components)}});
  } else {
    program
        .AddInputs({{input_tensor, ProgramTensorMetadataDependency::TypeAndRank, static_cast<int>(components)}})
        .AddOutputs({{output_tensor, ProgramTensorMetadataDependency::TypeAndRank, static_cast<int>(components)}});
  }

  program
      .CacheHint(std::to_string(components), std::to_string(workgroup_size))
      .SetWorkgroupSize(workgroup_size)
      .SetDispatchGroupSize(static_cast<uint32_t>(rows))
      .AddUniformVariables({{static_cast<int32_t>(packed_cols)}, {static_cast<uint32_t>(rows)}});

  ORT_RETURN_IF_ERROR(context.RunProgram(program));

  // If transpose was required, transpose the result back
  if (is_transpose_required) {
    ORT_RETURN_IF_ERROR(Transpose::DoTranspose(context, perm, intermediate_output, *output_tensor));
  }

  return Status::OK();
}
}  // namespace webgpu
}  // namespace onnxruntime
