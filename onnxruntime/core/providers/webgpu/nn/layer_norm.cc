
// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "core/providers/webgpu/shader_helper.h"
#include "core/providers/webgpu/webgpu_supported_types.h"
#include "core/providers/webgpu/webgpu_utils.h"
#include "core/providers/webgpu/nn/layer_norm.h"

namespace onnxruntime {
namespace webgpu {

static size_t NormalizeAxis(int64_t axis, size_t tensor_rank) {
  int64_t rank = static_cast<int64_t>(tensor_rank);
  if (axis < -rank && axis >= rank) {
    ORT_THROW("invalid axis: ", axis);
  }
  return onnxruntime::narrow<size_t>(axis < 0 ? axis + rank : axis);
}

// Get a dummy override shape to bypass the program's check of shape and components for inputs and outputs. It's okay,
// as 'LayerNormProgram' doesn't actually use the override shape.
static TensorShape GetOverrideShape(const TensorShape& shape, int components) {
  TensorShape override_shape{shape.Size() / components};
  return override_shape;
}

Status LayerNormProgram::GenerateShaderCode(ShaderHelper& shader) const {
  const auto& x = shader.AddInput("x", ShaderUsage::UseUniform | ShaderUsage::UseValueTypeAlias | ShaderUsage::UseElementTypeAlias);
  const auto& scale = shader.AddInput("scale", ShaderUsage::UseUniform);
  const auto* bias = has_bias_ ? &shader.AddInput("bias", ShaderUsage::UseUniform) : nullptr;
  const auto& y = shader.AddOutput("y", ShaderUsage::UseUniform | ShaderUsage::UseValueTypeAlias);
  const auto* mean_output = has_mean_output_ ? &shader.AddOutput("mean_output", ShaderUsage::None) : nullptr;
  const auto* inv_std_dev_output = has_inv_std_dev_output_ ? &shader.AddOutput("inv_std_dev_output", ShaderUsage::None) : nullptr;

  // Keep LayerNormalization's mean in f32: narrowing before subtraction amplifies rounding error.
  // Preserve same-type SimplifiedLayerNormalization rounding to match fused RMSNorm kernels.
  const bool normalize_in_f32 = !simplified_ || Inputs()[0].var_type != Outputs()[0].var_type;
  const int components = x.NumComponents();
  shader.AdditionalImplementation()
      << "alias norm_element_t = " << (normalize_in_f32 || fp32_normalization_ ? "f32" : "x_element_t") << ";\n"
      << "alias norm_value_t = "
      << (components == 4 ? "vec4<norm_element_t>" : (components == 2 ? "vec2<norm_element_t>" : "norm_element_t"))
      << ";\n";

  const std::string simpl2 = simplified_ ? "" : "- norm_element_t(shift) - norm_element_t(mean) ";

  const auto output_expression = [&](const std::string& input, const std::string& scale_offset) {
    const std::string normalized =
        "(norm_value_t(" + input + ") " + simpl2 + ") * norm_element_t(inv_std_dev)";
    if (fp32_normalization_) {
      return "y_value_t(" + normalized + " * norm_value_t(" + scale.GetByOffset(scale_offset) + ")" +
             (has_bias_ ? " + norm_value_t(" + bias->GetByOffset(scale_offset) + ")" : "") + ")";
    }
    return "y_value_t(" + normalized + ") * " + scale.GetByOffset(scale_offset) +
           (has_bias_ ? " + " + bias->GetByOffset(scale_offset) : "");
  };

  if (!simplified_) {
    // Use shifted sums only when every subtraction is exact; otherwise retain an unshifted compensated mean.
    // Integer mantissa subtraction keeps shader fast-math from reassociating away the rounding correction.
    shader.AdditionalImplementation()
        << "alias f32_val_t = " << (components == 4 ? "vec4<f32>" : (components == 2 ? "vec2<f32>" : "f32")) << ";\n"
        << "fn compensated_add(acc: vec2<f32>, value: f32) -> vec2<f32> {\n"
        << "  let sum = acc.x + value;\n"
        << "  let larger = select(value, acc.x, abs(acc.x) >= abs(value));\n"
        << "  let smaller = select(acc.x, value, abs(acc.x) >= abs(value));\n"
        << "  if (sum == larger) { return vec2<f32>(sum, acc.y + smaller); }\n"
        << "  var error = 0.0;\n"
        // Opposite-sign operands within a factor of two subtract exactly (Sterbenz's lemma).
        // Otherwise larger and sum differ by at most one exponent bit; 25 mantissa magnitude bits fit in i32.
        << "  if ((larger < 0.0) == (smaller < 0.0) || abs(smaller) < 0.5 * abs(larger)) {\n"
        << "    let a = frexp(larger);\n"
        << "    let b = frexp(sum);\n"
        << "    let exponent = min(a.exp, b.exp);\n"
        << "    let a_mantissa = i32(ldexp(a.fract, a.exp - exponent + 24));\n"
        << "    let b_mantissa = i32(ldexp(b.fract, b.exp - exponent + 24));\n"
        << "    error = ldexp(f32(a_mantissa - b_mantissa) * 0x1p-24, exponent) + smaller;\n"
        << "  }\n"
        << "  return vec2<f32>(sum, acc.y + error);\n"
        << "}\n"
        << "var<workgroup> sum_shared: array<vec2<f32>, workgroup_size_x>;\n"
        << "var<workgroup> shifted_sum_shared: array<vec2<f32>, workgroup_size_x>;\n"
        << "var<workgroup> shiftable_shared: array<u32, workgroup_size_x>;\n"
        << "var<workgroup> variance_shared: array<f32, workgroup_size_x>;\n";
    shader.MainFunctionBody()
        << "let row = " << (split_norm_dim_ ? "0u" : "workgroup_idx") << ";\n"
        // Dispatch normalization can add workgroups past the last row. The row is uniform, so returning is safe.
        << "if (row >= uniforms.norm_count) { return; }\n"
        << "let row_offset = row * uniforms.norm_size_vectorized;\n"
        << "let first = f32(" << x.GetByOffset("row_offset") << (components == 1 ? "" : ".x") << ");\n"
        << "var acc = vec2<f32>(0);\n"
        << "var shifted_acc = vec2<f32>(0);\n"
        << "var can_shift = true;\n"
        << "for (var i = local_idx; i < uniforms.norm_size_vectorized; i += workgroup_size_x) {\n"
        << "  let value = f32_val_t(" << x.GetByOffset("row_offset + i") << ");\n";
    for (int c = 0; c < components; ++c) {
      const std::string value = components == 1 ? "value" : "value[" + std::to_string(c) + "]";
      shader.MainFunctionBody()
          << "  acc = compensated_add(acc, " << value << ");\n"
          // Sterbenz's lemma: same-sign values within a factor of two subtract exactly.
          // Compare halves rather than doubling to avoid overflowing large finite inputs.
          << "  can_shift = can_shift && ((" << value << " < 0.0) == (first < 0.0)) &&\n"
          << "              abs(" << value << ") >= 0.5 * abs(first) && 0.5 * abs(" << value << ") <= abs(first);\n"
          << "  if (can_shift) { shifted_acc = compensated_add(shifted_acc, " << value << " - first); }\n";
    }
    shader.MainFunctionBody()
        << "}\n"
        << "sum_shared[local_idx] = acc;\n"
        << "shifted_sum_shared[local_idx] = shifted_acc;\n"
        << "shiftable_shared[local_idx] = u32(can_shift);\n"
        << "workgroupBarrier();\n"
        << "var reduce_size = workgroup_size_x;\n"
        << "for (var curr_size = reduce_size >> 1; curr_size > 0; curr_size = reduce_size >> 1) {\n"
        << "  reduce_size = curr_size + (reduce_size & 1);\n"
        << "  if (local_idx < curr_size) {\n"
        << "    let other = sum_shared[local_idx + reduce_size];\n"
        << "    sum_shared[local_idx] = compensated_add(compensated_add(sum_shared[local_idx], other.x), other.y);\n"
        << "    let shifted_other = shifted_sum_shared[local_idx + reduce_size];\n"
        << "    shifted_sum_shared[local_idx] = compensated_add(compensated_add(shifted_sum_shared[local_idx],\n"
        << "                                                               shifted_other.x), shifted_other.y);\n"
        << "    shiftable_shared[local_idx] &= shiftable_shared[local_idx + reduce_size];\n"
        << "  }\n"
        << "  workgroupBarrier();\n"
        << "}\n"
        << "let use_shift = shiftable_shared[0] != 0;\n"
        << "let shift = select(0.0, first, use_shift);\n"
        << "let total = select(sum_shared[0], shifted_sum_shared[0], use_shift);\n"
        // Keep the correction through division instead of rounding the sum back to one float first.
        << "let mean_parts = compensated_add(vec2<f32>(total.x / f32(uniforms.norm_size), 0),\n"
        << "                                 total.y / f32(uniforms.norm_size));\n"
        << "let mean = mean_parts.x + mean_parts.y;\n"
        << "var squares = f32_val_t(0);\n"
        << "for (var i = local_idx; i < uniforms.norm_size_vectorized; i += workgroup_size_x) {\n"
        << "  let deviation = f32_val_t(" << x.GetByOffset("row_offset + i") << ") - shift - mean;\n"
        << "  squares += deviation * deviation;\n"
        << "}\n"
        << "variance_shared[local_idx] = " << SumVector("squares", components) << ";\n"
        << "workgroupBarrier();\n"
        << "reduce_size = workgroup_size_x;\n"
        << "for (var curr_size = reduce_size >> 1; curr_size > 0; curr_size = reduce_size >> 1) {\n"
        << "  reduce_size = curr_size + (reduce_size & 1);\n"
        << "  if (local_idx < curr_size) {\n"
        << "    variance_shared[local_idx] += variance_shared[local_idx + reduce_size];\n"
        << "  }\n"
        << "  workgroupBarrier();\n"
        << "}\n"
        << "let inv_std_dev = inverseSqrt(variance_shared[0] / f32(uniforms.norm_size) + uniforms.epsilon);\n";
    if (split_norm_dim_) {
      shader.MainFunctionBody()
          << "let i = global_idx;\n"
          << "let output_value = " << output_expression(x.GetByOffset("i"), "i") << ";\n"
          << y.SetByOffset("i", "output_value") << "\n";
    } else {
      shader.MainFunctionBody()
          << "for (var i = local_idx; i < uniforms.norm_size_vectorized; i += workgroup_size_x) {\n"
          << "  let output_value = " << output_expression(x.GetByOffset("row_offset + i"), "i") << ";\n"
          << "  " << y.SetByOffset("row_offset + i", "output_value") << "\n"
          << "}\n";
    }
    if (has_mean_output_ || has_inv_std_dev_output_) {
      shader.MainFunctionBody() << "if (local_idx == 0" << (split_norm_dim_ ? " && workgroup_idx == 0" : "") << ") {\n";
      if (has_mean_output_) {
        shader.MainFunctionBody() << "  " << mean_output->SetByOffset("row", "mean + shift") << "\n";
      }
      if (has_inv_std_dev_output_) {
        shader.MainFunctionBody() << "  " << inv_std_dev_output->SetByOffset("row", "inv_std_dev") << "\n";
      }
      shader.MainFunctionBody() << "}\n";
    }
    return Status::OK();
  }

  if (split_norm_dim_) {
    shader.AdditionalImplementation()
        << "var<workgroup> sum_squared_shared : array<f32, workgroup_size_x>;\n";

    shader.MainFunctionBody()
        << "  var sum_squared_vec4 = vec4<f32>(0);\n"
        << "  var cur_input = x_value_t(0);\n"
        << "  for (var i: u32 = 0; i < uniforms.norm_size / (workgroup_size_x * 4); i++) {\n"
        << "    let input_offset = i * workgroup_size_x + local_idx;\n"
        << "    let input_value = " << x.GetByOffset("input_offset") << ";\n"
        << "    if (i == workgroup_idx) {\n"
        << "      cur_input = input_value;\n"
        << "    }\n"
        << "    let f32_value = vec4<f32>(input_value);\n"
        << "    sum_squared_vec4 += f32_value * f32_value;\n"
        << "  }\n"
        << "  sum_squared_shared[local_idx] = " << SumVector("sum_squared_vec4", 4) << ";\n"
        << "  workgroupBarrier();\n"
        << "  var reduce_size : u32 = workgroup_size_x;\n"
        << "  for (var curr_size = reduce_size >> 1;  curr_size > 0; curr_size = reduce_size >> 1) {\n"
        << "    reduce_size = curr_size + (reduce_size & 1);\n"
        << "    if (local_idx < curr_size) {\n"
        << "      sum_squared_shared[local_idx] += sum_squared_shared[local_idx + reduce_size];\n"
        << "    }\n"
        << "    workgroupBarrier();\n"
        << "  }\n"
        << "  let inv_std_dev = inverseSqrt(sum_squared_shared[0] / f32(uniforms.norm_size) + uniforms.epsilon);\n"
        << "  let offset = workgroup_idx * workgroup_size_x + local_idx;\n"
        << "  let output_value = " << output_expression("cur_input", "offset") << ";\n"
        << "  " << y.SetByOffset("offset", "output_value") << "\n";

    if (has_inv_std_dev_output_) {
      shader.MainFunctionBody() << "  if (local_idx == 0 && workgroup_idx == 0) {\n"
                                << "    " << inv_std_dev_output->SetByOffset("global_idx / uniforms.norm_size", "inv_std_dev") << "\n"
                                << "  }\n";
    }
  } else {
    // kThreadsPerRow threads normalize one row, so a workgroup covers workgroup_size_x / kThreadsPerRow rows.
    // Each thread strides through the row so that neighboring threads read neighboring vectors.
    // Rows past norm_count, from the last workgroup or dispatch normalization, skip memory accesses but not barriers.
    shader.AdditionalImplementation()
        << "alias f32_val_t = " << (components == 4 ? "vec4<f32>" : (components == 2 ? "vec2<f32>" : "f32")) << ";\n"
        << "const kThreadsPerRow : u32 = " << threads_per_row_ << "u;\n"
        << "var<workgroup> sum_squared_shared : array<f32, workgroup_size_x>;\n";

    shader.MainFunctionBody()
        << "let thread_in_row = local_idx % kThreadsPerRow;\n"
        << "let row = workgroup_idx * (workgroup_size_x / kThreadsPerRow) + local_idx / kThreadsPerRow;\n"
        << "let row_valid = row < uniforms.norm_count;\n"
        << "let row_offset = row * uniforms.norm_size_vectorized;\n"
        << "var sum_squared = f32_val_t(0);\n"
        << "if (row_valid) {\n"
        << "  for (var i = thread_in_row; i < uniforms.norm_size_vectorized; i += kThreadsPerRow) {\n"
        << "    let f32_value = f32_val_t(" << x.GetByOffset("row_offset + i") << ");\n"
        << "    sum_squared += f32_value * f32_value;\n"
        << "  }\n"
        << "}\n"
        << "sum_squared_shared[local_idx] = " << SumVector("sum_squared", components) << ";\n"
        << "workgroupBarrier();\n"
        << "for (var reduce_size = kThreadsPerRow >> 1; reduce_size > 0; reduce_size >>= 1) {\n"
        << "  if (thread_in_row < reduce_size) {\n"
        << "    sum_squared_shared[local_idx] += sum_squared_shared[local_idx + reduce_size];\n"
        << "  }\n"
        << "  workgroupBarrier();\n"
        << "}\n"
        << "let row_first_thread = local_idx - thread_in_row;\n"
        << "let inv_std_dev = inverseSqrt(sum_squared_shared[row_first_thread] / f32(uniforms.norm_size) + "
           "uniforms.epsilon);\n"
        << "if (row_valid) {\n"
        << "  for (var i = thread_in_row; i < uniforms.norm_size_vectorized; i += kThreadsPerRow) {\n"
        << "    let output_value = " << output_expression(x.GetByOffset("row_offset + i"), "i") << ";\n"
        << "    " << y.SetByOffset("row_offset + i", "output_value") << "\n"
        << "  }\n";

    if (has_inv_std_dev_output_) {
      shader.MainFunctionBody() << "  if (thread_in_row == 0) {\n"
                                << "    " << inv_std_dev_output->SetByOffset("row", "inv_std_dev") << "\n"
                                << "  }\n";
    }
    shader.MainFunctionBody() << "}\n";
  }

  return Status::OK();
}

template <bool simplified>
Status LayerNorm<simplified>::ComputeInternal(onnxruntime::webgpu::ComputeContext& context) const {
  const auto* x = context.Input(0);
  const auto* scale = context.Input(1);
  const auto* bias = context.Input(2);

  const auto x_shape = x->Shape();

  const size_t axis = NormalizeAxis(axis_, x_shape.NumDimensions());
  const uint32_t norm_count = onnxruntime::narrow<uint32_t>(x_shape.SizeToDimension(axis));
  const int64_t norm_size = x_shape.SizeFromDimension(axis);

  const auto scale_size = scale->Shape().Size();
  const auto bias_size = (bias) ? bias->Shape().Size() : 0;
  if (scale_size != norm_size || (bias && bias_size != norm_size)) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                           "Size of X.shape()[axis:] == ", norm_size,
                           ". Size of scale and bias (if provided) must match this. Got scale size of ",
                           scale_size, " and bias size of ", bias_size);
  }

  TensorShapeVector mean_dim;
  for (size_t i = 0; i < x_shape.NumDimensions(); ++i) {
    if (i < axis) {
      mean_dim.push_back(x_shape[i]);
    } else {
      mean_dim.push_back(1);
    }
  }
  TensorShape mean_shape(mean_dim);

  // SimplifiedLayerNormalization has no mean output; its second output is the inverse standard deviation.
  auto* y = context.Output(0, x_shape);
  auto* mean = simplified ? nullptr : context.Output(1, mean_shape);
  auto* inv_std_dev = context.Output(simplified ? 1 : 2, mean_shape);

  return RunLayerNormProgram(context, x, scale, bias, epsilon_, norm_count, norm_size,
                             simplified, y, mean, inv_std_dev);
}

// Short rows get fewer threads so that one workgroup normalizes several rows. Aim for about four vectors per
// thread, as a power of two no larger than the workgroup.
static uint32_t GetThreadsPerRow(uint32_t norm_size_vectorized) {
  uint32_t threads = 1;
  while (threads < LayerNormProgram::kMultiRowWorkgroupSize && threads * 4 < norm_size_vectorized) {
    threads *= 2;
  }
  return threads;
}

Status RunLayerNormProgram(ComputeContext& context,
                           const Tensor* x,
                           const Tensor* scale,
                           const Tensor* bias,
                           float epsilon,
                           uint32_t norm_count,
                           int64_t norm_size,
                           bool simplified,
                           Tensor* y,
                           Tensor* mean,
                           Tensor* inv_std_dev,
                           bool fp32_normalization) {
  if (x->Shape().Size() == 0) {
    return Status::OK();
  }
  const int components = GetMaxComponents(norm_size);
  const uint32_t norm_size_vectorized = onnxruntime::narrow<uint32_t>((norm_size + components - 1) / components);

  // Check if we should use split norm dimension optimization
  const bool split_norm_dim = norm_size % 512 == 0 && norm_count == 1;

  // Only the simplified, non-split shader shares workgroups between rows.
  const uint32_t threads_per_row =
      simplified && !split_norm_dim ? GetThreadsPerRow(norm_size_vectorized) : uint32_t{WORKGROUP_SIZE};
  LayerNormProgram program{bias != nullptr, simplified, mean != nullptr, inv_std_dev != nullptr,
                           split_norm_dim, fp32_normalization, threads_per_row};

  // Output count alone cannot distinguish mean-only from inverse-standard-deviation-only.
  program.CacheHint(components, simplified, split_norm_dim, fp32_normalization, mean != nullptr, threads_per_row)
      .AddInputs({{x, ProgramTensorMetadataDependency::Type, GetOverrideShape(x->Shape(), components), components}})
      .AddInputs(
          {{scale, ProgramTensorMetadataDependency::Type, GetOverrideShape(scale->Shape(), components), components}})
      .AddOutputs({{y, ProgramTensorMetadataDependency::Type, GetOverrideShape(y->Shape(), components), components}})
      .AddUniformVariables({
          {static_cast<uint32_t>(components)},
      })
      .AddUniformVariables({
          {static_cast<uint32_t>(norm_count)},
      })
      .AddUniformVariables({
          {static_cast<uint32_t>(norm_size)},
      })
      .AddUniformVariables({
          {static_cast<uint32_t>(norm_size_vectorized)},
      })
      .AddUniformVariables({
          {static_cast<float>(epsilon)},
      });

  if (split_norm_dim) {
    const uint32_t workgroup_size_x = 128;
    const uint32_t dispatch_size_x = onnxruntime::narrow<uint32_t>(norm_size / (workgroup_size_x * components));
    program.SetDispatchGroupSize(dispatch_size_x, 1, 1)
        .SetWorkgroupSize(workgroup_size_x);
  } else if (simplified) {
    // The shader derives its rows per workgroup from this workgroup size.
    constexpr uint32_t workgroup_size = LayerNormProgram::kMultiRowWorkgroupSize;
    program.SetDispatchGroupSize(CeilDiv(norm_count, workgroup_size / threads_per_row))
        .SetWorkgroupSize(workgroup_size);
  } else {
    program.SetDispatchGroupSize(norm_count);
  }

  if (bias != nullptr) {
    program.AddInput(
        {bias, ProgramTensorMetadataDependency::Type, GetOverrideShape(bias->Shape(), components), components});
  }

  if (mean != nullptr) {
    program.AddOutputs({{mean, ProgramTensorMetadataDependency::None}});
  }
  if (inv_std_dev != nullptr) {
    program.AddOutputs({{inv_std_dev, ProgramTensorMetadataDependency::None}});
  }

  return context.RunProgram(program);
}

ONNX_OPERATOR_KERNEL_EX(LayerNormalization, kOnnxDomain, 17, kWebGpuExecutionProvider,
                        (*KernelDefBuilder::Create()).TypeConstraint("T", WebGpuSupportedFloatTypes()),
                        LayerNorm<false>);

ONNX_OPERATOR_KERNEL_EX(SimplifiedLayerNormalization, kOnnxDomain, 1, kWebGpuExecutionProvider,
                        (*KernelDefBuilder::Create())
                            .TypeConstraint("T", WebGpuSupportedFloatTypes())
                            .TypeConstraint("U", WebGpuSupportedFloatTypes()),
                        LayerNorm<true>);

}  // namespace webgpu
}  // namespace onnxruntime
