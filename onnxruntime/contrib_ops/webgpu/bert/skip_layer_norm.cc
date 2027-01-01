// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <algorithm>
#include <bit>

#include "core/providers/webgpu/nn/layer_norm.h"
#include "core/providers/webgpu/shader_helper.h"
#include "core/providers/webgpu/string_macros.h"
#include "core/providers/webgpu/webgpu_utils.h"
#include "core/providers/webgpu/webgpu_supported_types.h"
#include "contrib_ops/webgpu/webgpu_contrib_kernels.h"
#include "contrib_ops/webgpu/bert/skip_layer_norm.h"

namespace onnxruntime {
namespace contrib {
namespace webgpu {

Status SkipLayerNormProgram::GenerateShaderCode(ShaderHelper& shader) const {
  // Access every tensor through GetByOffset/SetByOffset: a tensor larger than maxStorageBufferBindingSize is bound
  // as several segments, and indexing the storage array directly only reaches the first one.
  // A reused buffer must be bound only once, as read_write. Each lane reads its own
  // input and skip elements before overwriting them.
  const auto x_usage = ShaderUsage::UseUniform | ShaderUsage::UseValueTypeAlias | ShaderUsage::UseElementTypeAlias;
  const auto& x = reuse_input_ ? shader.AddOutput("x", x_usage) : shader.AddInput("x", x_usage);
  const auto& skip = reuse_skip_ ? shader.AddOutput("skip", ShaderUsage::UseUniform)
                                 : shader.AddInput("skip", ShaderUsage::UseUniform);
  const auto& gamma = shader.AddInput("gamma", ShaderUsage::UseUniform);
  const auto* beta = hasBeta_ ? &shader.AddInput("beta", ShaderUsage::UseUniform) : nullptr;
  const auto* bias = hasBias_ ? &shader.AddInput("bias", ShaderUsage::UseUniform) : nullptr;
  const auto& output = reuse_skip_ ? skip : shader.AddOutput("output", ShaderUsage::UseUniform);
  const auto* input_skip_bias_sum = reuse_input_ ? &x : nullptr;
  if (has_input_skip_bias_sum_ && !reuse_input_) {
    input_skip_bias_sum = &shader.AddOutput("input_skip_bias_sum", ShaderUsage::UseUniform);
  }

  std::string simpl1 = (simplified_) ? "" : "- mean * mean ";
  std::string simpl2 = (simplified_) ? "" : "- x_element_t(mean) ";
  if (split_hidden_dim_) {
    shader.AdditionalImplementation()
        << "var<workgroup> sum_shared : array<f32, workgroup_size_x>;\n"
        << "var<workgroup> sum_squared_shared : array<f32, workgroup_size_x>;\n";

    SS(input_skip_bias_sum_ss, 512);
    if (has_input_skip_bias_sum_) {
      input_skip_bias_sum_ss
          << "  let workgroup_half_idx = uniforms.hidden_size / (workgroup_size_x * 4);\n"
          << "  if (workgroup_idx >= workgroup_half_idx) {\n"
          << "    offset = (workgroup_idx - workgroup_half_idx) * workgroup_size_x + local_idx;\n"
          << "    let skip_offset = offset % (uniforms.skip_size / 4);\n"
          << "    let skip_value = " << skip.GetByOffset("skip_offset") << ";\n"
          << "    let input_value = " << x.GetByOffset("offset") << ";\n"
          << "    let value = input_value + skip_value" << (hasBias_ ? " + " + bias->GetByOffset("offset") : "") << ";\n"
          << "    " << input_skip_bias_sum->SetByOffset("offset", "value") << "\n"
          << "    return;\n"
          << "  }\n";
    }

    shader.MainFunctionBody()
        << "  var offset: u32 = 0;\n"
        << (has_input_skip_bias_sum_ ? SS_GET(input_skip_bias_sum_ss) : "")
        << "  var sum_vec4 = vec4<f32>(0);\n"
        << "  var sum_squared_vec4 = vec4<f32>(0);\n"
        << "  var cur_input_skip_bias_sum = x_value_t(0);\n"
        << "  for (var i: u32 = 0; i < uniforms.hidden_size / (workgroup_size_x * 4); i++) {\n"
        << "    let input_offset = i * workgroup_size_x + local_idx;\n"
        << "    let skip_input_offset = input_offset % (uniforms.skip_size / 4);\n"
        << "    let skip_value = " << skip.GetByOffset("skip_input_offset") << ";\n"
        << "    let input_value = " << x.GetByOffset("input_offset") << ";\n"
        << "    let value = input_value + skip_value" << (hasBias_ ? " + " + bias->GetByOffset("input_offset") : "") << ";\n"
        << "    if (i == workgroup_idx) {\n"
        << "      cur_input_skip_bias_sum = value;\n"
        << "    }\n"
        << "    let f32_value = vec4<f32>(value);\n"
        << "    sum_vec4 += f32_value;\n"
        << "    sum_squared_vec4 += f32_value * f32_value;\n"
        << "  }\n"
        << "  var sum = " << SumVector("sum_vec4", 4) << ";\n"
        << "  var sum_squared = " << SumVector("sum_squared_vec4", 4) << ";\n"
        << "  sum_shared[local_idx] = sum;\n"
        << "  sum_squared_shared[local_idx] = sum_squared;\n"
        << "  workgroupBarrier();\n"
        << "  var reduce_size : u32 = workgroup_size_x;\n"
        << "  for (var curr_size = reduce_size >> 1;  curr_size > 0; curr_size = reduce_size >> 1) {\n"
        << "    reduce_size = curr_size + (reduce_size & 1);\n"
        << "    if (local_idx < curr_size) {\n"
        << "      sum_shared[local_idx] += sum_shared[local_idx + reduce_size];\n"
        << "      sum_squared_shared[local_idx] += sum_squared_shared[local_idx + reduce_size];\n"
        << "    }\n"
        << "    workgroupBarrier();\n"
        << "  }\n"
        << "  let mean = sum_shared[0] / f32(uniforms.hidden_size);\n"
        << "  let inv_std_dev = inverseSqrt(sum_squared_shared[0] / f32(uniforms.hidden_size) " << simpl1 << "+ uniforms.epsilon);\n"
        << "  offset = workgroup_idx * workgroup_size_x + local_idx;\n"
        << "  let output_value = (cur_input_skip_bias_sum " << simpl2 << ") * x_element_t(inv_std_dev) * " << gamma.GetByOffset("offset")
        << (hasBeta_ ? " + " + beta->GetByOffset("offset") : "") << ";\n"
        << "  " << output.SetByOffset("offset", "output_value") << "\n";
  } else if (simplified_) {
    // Each lane rereads its own rounded sums. Use the residual output when present to avoid
    // writing the same values to both outputs before normalization.
    const auto& sums = input_skip_bias_sum ? *input_skip_bias_sum : output;
    const int components = x.NumComponents();
    // In-place skip access is one-to-one. Only a separate skip can broadcast.
    const char* skip_offset = reuse_skip_ ? "offset + i" : "(offset + i) % (uniforms.skip_size / uniforms.components)";

    // Each workgroup row reduces independently. Inactive rows in the last workgroup or a
    // normalized dispatch must participate in barriers without accessing storage.
    shader.AdditionalImplementation()
        << "alias f32_val_t = " << (components == 4 ? "vec4<f32>" : (components == 2 ? "vec2<f32>" : "f32")) << ";\n"
        << "var<workgroup> squares : array<f32, workgroup_size_x * workgroup_size_y>;\n";
    shader.MainFunctionBody()
        << "let lane = local_idx % workgroup_size_x;\n"
        << "let row = workgroup_idx * workgroup_size_y + local_idx / workgroup_size_x;\n"
        << "let width = uniforms.hidden_size / uniforms.components;\n"
        << "let offset = row * width;\n"
        << "var sum_squared = f32_val_t(0);\n"
        << "if (row < uniforms.norm_count) {\n"
        << "  for (var i = lane; i < width; i += workgroup_size_x) {\n"
        << "    let skip_offset = " << skip_offset << ";\n"
        << "    let value = " << x.GetByOffset("offset + i") << " + " << skip.GetByOffset("skip_offset")
        << (hasBias_ ? " + " + bias->GetByOffset("i") : "") << ";\n"
        << "    " << sums.SetByOffset("offset + i", "value") << "\n"
        << "    let v = f32_val_t(value);\n"
        << "    sum_squared += v * v;\n"
        << "  }\n"
        << "}\n"
        << "squares[local_idx] = " << SumVector("sum_squared", components) << ";\n"
        << "workgroupBarrier();\n"
        << "for (var step = workgroup_size_x >> 1; step > 0; step >>= 1) {\n"
        << "  if (lane < step) { squares[local_idx] += squares[local_idx + step]; }\n"
        << "  workgroupBarrier();\n"
        << "}\n"
        << "if (row < uniforms.norm_count) {\n"
        << "  let inv_rms = inverseSqrt(squares[local_idx - lane] / f32(uniforms.hidden_size) + uniforms.epsilon);\n"
        << "  for (var i = lane; i < width; i += workgroup_size_x) {\n"
        << "    let result = " << sums.GetByOffset("offset + i") << " * x_element_t(inv_rms) * "
        << gamma.GetByOffset("i") << ";\n"
        << "    " << output.SetByOffset("offset + i", "result") << "\n"
        << "  }\n"
        << "}\n";
  } else {
    int components = x.NumComponents();
    std::string bias_value = (hasBias_) ? " + " + bias->GetByOffset("offset1d + i") : "";
    std::string beta_value = (hasBeta_) ? " + " + beta->GetByOffset("offset1d + i") : "";
    std::string set_input_skip_bias_sum = (has_input_skip_bias_sum_) ? " " + input_skip_bias_sum->SetByOffset("offset + i", "value") + "\n" : "";

    shader.AdditionalImplementation()
        << "alias f32_val_t = " << (components == 4 ? "vec4<f32>" : (components == 2 ? "vec2<f32>" : "f32")) << ";\n"
        << "var<workgroup> sum_shared : array<f32_val_t, workgroup_size_x>;\n"
        << "var<workgroup> sum_squared_shared : array<f32_val_t, workgroup_size_x>;\n";

    shader.MainFunctionBody()
        << "let ix = local_idx;\n"
        << "let iy = global_idx / workgroup_size_x;\n"
        << "let hidden_size_vectorized: u32 = uniforms.hidden_size / uniforms.components;\n"
        << "var stride = hidden_size_vectorized / workgroup_size_x;\n"
        << "let offset = ix * stride + iy * hidden_size_vectorized;\n"
        << "let offset1d = stride * ix;\n"
        << "if (ix == workgroup_size_x - 1) {\n"
        << " stride = hidden_size_vectorized - stride * ix;\n"
        << "}\n"
        << "for (var i: u32 = 0; i < stride; i++) {\n"
        << " let skip_offset = (offset + i) % (uniforms.skip_size / uniforms.components);\n"
        << " let skip_value = " << skip.GetByOffset("skip_offset") << ";\n"
        << " let input_value = " << x.GetByOffset("offset + i") << ";\n"
        << " let value = input_value + skip_value" << bias_value << ";\n"
        << " " << output.SetByOffset("offset + i", "value") << "\n"
        << set_input_skip_bias_sum
        << " let f32_value = f32_val_t(value);\n"
        << " sum_shared[ix] += f32_value;\n"
        << " sum_squared_shared[ix] += f32_value * f32_value;\n"
        << "}\n"
        << "workgroupBarrier();\n"
        << "var reduce_size : u32 = workgroup_size_x;\n"
        << "for (var curr_size = reduce_size >> 1;  curr_size > 0; curr_size = reduce_size >> 1) {\n"
        << " reduce_size = curr_size + (reduce_size & 1);\n"
        << " if (ix < curr_size) {\n"
        << "  sum_shared[ix] += sum_shared[ix + reduce_size];\n"
        << "  sum_squared_shared[ix] += sum_squared_shared[ix + reduce_size];\n"
        << " }\n"
        << " workgroupBarrier();\n"
        << "}\n"
        << "let sum = sum_shared[0];\n"
        << "let square_sum = sum_squared_shared[0];\n"
        << "let mean = " << SumVector("sum", components) << " / f32(uniforms.hidden_size);\n"
        << "let inv_std_dev = inverseSqrt(" << SumVector("square_sum", components) << " / f32(uniforms.hidden_size) " << simpl1 << "+ uniforms.epsilon);\n"
        << "for (var i: u32 = 0; i < stride; i++) {\n"
        << " let output_value = (" << output.GetByOffset("offset + i") << " " << simpl2 << ") * x_element_t(inv_std_dev) * "
        << gamma.GetByOffset("offset1d + i") << beta_value << ";\n"
        << " " << output.SetByOffset("offset + i", "output_value") << "\n"
        << "};\n";
  }

  return Status::OK();
}

template <bool simplified>
Status SkipLayerNorm<simplified>::ComputeInternal(onnxruntime::webgpu::ComputeContext& context) const {
  const Tensor* x = context.Input(0);
  const Tensor* skip = context.Input(1);
  const Tensor* gamma = context.Input(2);
  // optional
  const Tensor* beta = simplified ? nullptr : context.Input(3);
  const Tensor* bias = context.Input(simplified ? 3 : 4);

  const auto x_shape = x->Shape();

  auto* output = context.Output(0, x_shape);
  auto* input_skip_bias_sum = context.Output(3, x_shape);

  return RunSkipLayerNormProgram(context, x, skip, gamma, beta, bias, epsilon_, simplified,
                                 output, input_skip_bias_sum);
}

Status RunSkipLayerNormProgram(ComputeContext& context,
                               const Tensor* x,
                               const Tensor* skip,
                               const Tensor* gamma,
                               const Tensor* beta,
                               const Tensor* bias,
                               float epsilon,
                               bool simplified,
                               Tensor* output,
                               Tensor* input_skip_bias_sum) {
  const auto& x_shape = x->Shape();
  if (x_shape.Size() == 0) {
    return Status::OK();
  }

  const uint32_t hidden_size = onnxruntime::narrow<uint32_t>(x_shape[x_shape.NumDimensions() - 1]);
  const int components = GetMaxComponents(hidden_size);
  const bool has_input_skip_bias_sum = input_skip_bias_sum != nullptr;
  const uint32_t norm_count = onnxruntime::narrow<uint32_t>(x_shape.SizeToDimension(x_shape.NumDimensions() - 1));
  const bool reuse_input = has_input_skip_bias_sum && x->DataRaw() == input_skip_bias_sum->DataRaw();
  const bool reuse_skip = skip->DataRaw() == output->DataRaw();
  ORT_RETURN_IF((reuse_input || reuse_skip) && x->DataRaw() == skip->DataRaw(),
                "SkipLayerNorm cannot write in place when input and skip share a WebGPU buffer.");
  // I/O binding can alias different views of one buffer. Other rows still need the broadcast values.
  ORT_RETURN_IF(reuse_skip && skip->Shape().Size() != output->Shape().Size(),
                "SkipLayerNorm cannot overwrite a broadcast skip buffer. Bind a separate output.");

  // The single-row split rereads the entire row in each workgroup. In-place writes
  // would race those reads, so use the row-local reduction when either input is reused.
  const bool split_hidden_dim = hidden_size % 512 == 0 && norm_count == 1 && !reuse_input && !reuse_skip;

  const uint32_t skip_size = onnxruntime::narrow<uint32_t>(skip->Shape().Size());

  SkipLayerNormProgram program{
      beta != nullptr, bias != nullptr, has_input_skip_bias_sum, simplified, split_hidden_dim, reuse_input, reuse_skip};
  // Match GenerateShaderCode's output order: reused x, normalized output (possibly skip), then a separate sum.
  if (reuse_input) {
    program.AddOutput({input_skip_bias_sum, ProgramTensorMetadataDependency::Type, components});
  } else {
    program.AddInput({x, ProgramTensorMetadataDependency::Type, components});
  }
  if (!reuse_skip) {
    program.AddInput({skip, ProgramTensorMetadataDependency::Type, components});
  }
  program
      .CacheHint(simplified, beta != nullptr, bias != nullptr, has_input_skip_bias_sum,
                 split_hidden_dim, reuse_input, reuse_skip)
      .AddInputs({{gamma, ProgramTensorMetadataDependency::Type, components}})
      .AddOutput({output, ProgramTensorMetadataDependency::None, components})
      .AddUniformVariables({
          {static_cast<uint32_t>(components)},
          {hidden_size},
          {epsilon},
          {skip_size},
          {norm_count},
      });

  if (split_hidden_dim) {
    const uint32_t workgroup_size_x = 128;
    const uint32_t dispatch_size_x = (has_input_skip_bias_sum ? 2 : 1) * hidden_size / (workgroup_size_x * components);
    program.SetDispatchGroupSize(dispatch_size_x, 1, 1)
        .SetWorkgroupSize(workgroup_size_x);
  } else if (simplified) {
    // A short row fits in one pass with one vector per lane. Wider rows amortize the reduction
    // over several vectors per lane, as in standalone RMSNorm.
    const uint32_t width = hidden_size / components;
    const uint32_t preferred_threads =
        width <= WORKGROUP_SIZE ? std::bit_ceil(width) : LayerNormProgram::GetThreadsPerRow(width);
    // Compatibility devices can limit each dimension and the total independently.
    // The tree reduction requires a power-of-two lane count, but rows are independent.
    const auto& limits = context.DeviceLimits();
    const uint32_t budget = std::min(LayerNormProgram::kMultiRowWorkgroupSize, limits.maxComputeInvocationsPerWorkgroup);
    const uint32_t threads = std::bit_floor(std::min({preferred_threads, limits.maxComputeWorkgroupSizeX, budget}));
    const uint32_t rows = std::min(budget / threads, limits.maxComputeWorkgroupSizeY);
    program.SetDispatchGroupSize(CeilDiv(norm_count, rows)).SetWorkgroupSize(threads, rows);
  } else {
    program.SetDispatchGroupSize(norm_count);
  }

  if (beta != nullptr) {
    program.AddInput({beta, ProgramTensorMetadataDependency::Type, components});
  }
  if (bias != nullptr) {
    program.AddInput({bias, ProgramTensorMetadataDependency::Type, components});
  }
  if (has_input_skip_bias_sum && !reuse_input) {
    program.AddOutput({input_skip_bias_sum, ProgramTensorMetadataDependency::None, components});
  }
  return context.RunProgram(program);
}

ONNX_OPERATOR_KERNEL_EX(
    SkipLayerNormalization,
    kMSDomain,
    1,
    kWebGpuExecutionProvider,
    (*KernelDefBuilder::Create()).TypeConstraint("T", WebGpuSupportedFloatTypes()),
    SkipLayerNorm<false>);

ONNX_OPERATOR_KERNEL_EX(
    SkipSimplifiedLayerNormalization,
    kMSDomain,
    1,
    kWebGpuExecutionProvider,
    (*KernelDefBuilder::Create())
        .TypeConstraint("T", WebGpuSupportedFloatTypes())
        .MayInplace(0, 3)
        .MayInplace(1, 0),
    SkipLayerNorm<true>);

}  // namespace webgpu
}  // namespace contrib
}  // namespace onnxruntime
