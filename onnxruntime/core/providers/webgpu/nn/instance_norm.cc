// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "core/providers/webgpu/nn/instance_norm.h"
#include "core/providers/cpu/nn/instance_norm_helper.h"
#include "core/providers/webgpu/tensor/transpose.h"
#include "core/common/inlined_containers.h"
#include "core/providers/cpu/tensor/utils.h"
#include "core/providers/webgpu/shader_helper.h"
#include "core/providers/webgpu/webgpu_supported_types.h"
#include "core/providers/webgpu/webgpu_utils.h"
namespace onnxruntime {
namespace webgpu {

Status ComputeChannelScaleShiftProgram::GenerateShaderCode(ShaderHelper& shader) const {
  const auto& input = shader.AddInput("x", ShaderUsage::None);
  const auto& scale = shader.AddInput("scale", ShaderUsage::None);
  const auto& bias = shader.AddInput("bias", ShaderUsage::None);
  const ShaderVariableHelper& output = shader.AddOutput("output", ShaderUsage::UseValueTypeAlias | ShaderUsage::UseElementTypeAlias);

  shader.AdditionalImplementation() << "alias f32_val_t = " << (components_ == 4 ? "vec4<f32>" : (components_ == 2 ? "vec2<f32>" : "f32")) << ";\n"
                                    << "var<workgroup> workgroup_shared_sum : array<f32_val_t, " << workgroup_size_ << ">;\n"
                                    << "var<workgroup> workgroup_shared_squared_sum : array<f32_val_t, " << workgroup_size_ << ">;\n"
                                    << "const workgroup_size = " << workgroup_size_ << "u;\n";

  shader.MainFunctionBody() << "  if (workgroup_idx >= uniforms.total_workgroups) {\n"
                            << "    return;\n"
                            << "  }\n"
                            << "  let channel = workgroup_idx % uniforms.channels;\n"
                            << "  let height = uniforms.spatial_vec;\n"
                            << "  let row_offset = workgroup_idx * height;\n"
                            << "  var sum = f32_val_t(0);\n"
                            << "  var squared_sum = f32_val_t(0);\n"
                            << "  for (var h = local_idx; h < height; h += workgroup_size) {\n"
                            << "    let value = f32_val_t(" << input.GetByOffset("row_offset + h") << ");\n"
                            << "    sum += value;\n"
                            << "    squared_sum += value * value;\n"
                            << "  }\n"
                            << "  workgroup_shared_sum[local_idx] = sum;\n"
                            << "  workgroup_shared_squared_sum[local_idx] = squared_sum;\n"
                            << "  workgroupBarrier();\n"
                            << "  for (var currSize = workgroup_size >> 1u; currSize > 0u; currSize = currSize >> 1u) {\n"
                            << "    if (local_idx < currSize) {\n"
                            << "      workgroup_shared_sum[local_idx] = workgroup_shared_sum[local_idx] + workgroup_shared_sum[local_idx + currSize];\n"
                            << "      workgroup_shared_squared_sum[local_idx] = workgroup_shared_squared_sum[local_idx] + workgroup_shared_squared_sum[local_idx + currSize];\n"
                            << "    }\n"
                            << "    workgroupBarrier();\n"
                            << "  }\n"
                            << "  if (local_idx == 0u) {\n"
                            << "    let sum_final = " << SumVector("workgroup_shared_sum[0]", components_) << " / f32(height * " << components_ << "u);\n"
                            << "    let squared_sum_final = " << SumVector("workgroup_shared_squared_sum[0]", components_) << " / f32(height * " << components_ << "u);\n"
                            << "    let inv_std_dev = inverseSqrt(max(squared_sum_final - sum_final * sum_final, 0.0) + uniforms.epsilon);\n"
                            << "    let channel_scale = inv_std_dev * f32(" << scale.GetByOffset("channel") << ");\n"
                            << "    let channel_bias = f32(" << bias.GetByOffset("channel") << ");\n"
                            << "    let neg_mean_scaled = -sum_final * channel_scale;\n"
                            << "    " << output.SetByOffset("workgroup_idx", "output_value_t(output_element_t(channel_scale), output_element_t(channel_bias), output_element_t(0.0), output_element_t(neg_mean_scaled))") << ";\n"
                            << "  }\n";
  return Status::OK();
}

namespace {
constexpr const char* kChanMergeFn = R"(
fn chan_merge(a : vec4<f32>, b : vec4<f32>) -> vec4<f32> {
  let n_a = a.z;
  let n_b = b.z;
  if (n_a == 0.0) { return b; }
  if (n_b == 0.0) { return a; }
  let n = n_a + n_b;
  let w_a = n_a / n;
  let w_b = n_b / n;
  let delta = b.x - a.x;
  let mean = a.x + delta * w_b;
  let variance = w_a * a.y + w_b * b.y + (w_a * delta) * (w_b * delta);
  return vec4<f32>(mean, variance, n, 0.0);
}
)";
}  // namespace

Status ComputeChannelPartialSumProgram::GenerateShaderCode(ShaderHelper& shader) const {
  const auto& input = shader.AddInput("x", ShaderUsage::UseUniform);
  const auto& partial = shader.AddOutput("partial", ShaderUsage::UseUniform | ShaderUsage::UseValueTypeAlias);

  shader.AdditionalImplementation() << "alias f32_val_t = " << (components_ == 4 ? "vec4<f32>" : (components_ == 2 ? "vec2<f32>" : "f32")) << ";\n"
                                    << "var<workgroup> workgroup_shared : array<vec4<f32>, " << workgroup_size_ << ">;\n"
                                    << "var<workgroup> workgroup_shifted : array<vec4<f32>, " << workgroup_size_ << ">;\n"
                                    << "var<workgroup> workgroup_shiftable : array<u32, " << workgroup_size_ << ">;\n"
                                    << "const workgroup_size = " << workgroup_size_ << "u;\n"
                                    << kChanMergeFn;

  const std::string first_expr =
      components_ == 1
          ? "f32(" + input.GetByOffset("unit_idx * uniforms.spatial_vec") + ")"
          : "f32_val_t(" + input.GetByOffset("unit_idx * uniforms.spatial_vec") + ").x";

  shader.MainFunctionBody() << "  if (workgroup_idx >= uniforms.total_workgroups) {\n"
                            << "    return;\n"
                            << "  }\n"
                            << "  let unit_idx = workgroup_idx / uniforms.parts_per_unit;\n"
                            << "  let part_idx = workgroup_idx % uniforms.parts_per_unit;\n"
                            << "  let base_chunk = uniforms.spatial_vec / uniforms.parts_per_unit;\n"
                            << "  let remainder = uniforms.spatial_vec % uniforms.parts_per_unit;\n"
                            << "  let start = part_idx * base_chunk + min(part_idx, remainder);\n"
                            << "  let chunk_len = base_chunk + select(0u, 1u, part_idx < remainder);\n"
                            << "  let row_offset = unit_idx * uniforms.spatial_vec + start;\n"
                            << "  let first = " << first_expr << ";\n"
                            << "  let first_finite = (bitcast<u32>(first) & 0x7fffffffu) < 0x7f800000u;\n"
                            << "  let abs_first = abs(first);\n"
                            << "  let half_abs_first = 0.5 * abs_first;\n"
                            << "  let first_neg = first < 0.0;\n"
                            << "  var can_shift = first_finite;\n"
                            << "  var mean = f32_val_t(0);\n"
                            << "  var variance = f32_val_t(0);\n"
                            << "  var s_mean = f32_val_t(0);\n"
                            << "  var s_variance = f32_val_t(0);\n"
                            << "  var vec_count = 0.0;\n"
                            << "  for (var h = local_idx; h < chunk_len; h += workgroup_size) {\n"
                            << "    let value = f32_val_t(" << input.GetByOffset("row_offset + h") << ");\n"
                            << "    let prev_count = vec_count;\n"
                            << "    vec_count += 1.0;\n"
                            << "    let inv_c = 1.0 / vec_count;\n"
                            << "    let delta = value - mean;\n"
                            << "    mean += delta * inv_c;\n"
                            << "    variance = variance * (prev_count * inv_c) + (delta * inv_c) * (value - mean);\n"
                            << "    if (can_shift) {\n"
                            << "      let abs_v = abs(value);\n";
  if (components_ == 4) {
    shader.MainFunctionBody() << "      can_shift = all((value < f32_val_t(0.0)) == vec4<bool>(first_neg)) &&\n"
                              << "                  all(abs_v >= f32_val_t(half_abs_first)) &&\n"
                              << "                  all(0.5 * abs_v <= f32_val_t(abs_first));\n";
  } else if (components_ == 2) {
    shader.MainFunctionBody() << "      can_shift = all((value < f32_val_t(0.0)) == vec2<bool>(first_neg)) &&\n"
                              << "                  all(abs_v >= f32_val_t(half_abs_first)) &&\n"
                              << "                  all(0.5 * abs_v <= f32_val_t(abs_first));\n";
  } else {
    shader.MainFunctionBody() << "      can_shift = ((value < 0.0) == first_neg) &&\n"
                              << "                  (abs_v >= half_abs_first) &&\n"
                              << "                  (0.5 * abs_v <= abs_first);\n";
  }
  shader.MainFunctionBody() << "      if (can_shift) {\n"
                            << "        let s_val = value - f32_val_t(first);\n"
                            << "        let s_delta = s_val - s_mean;\n"
                            << "        s_mean += s_delta * inv_c;\n"
                            << "        s_variance = s_variance * (prev_count * inv_c) + (s_delta * inv_c) * (s_val - s_mean);\n"
                            << "      }\n"
                            << "    }\n"
                            << "  }\n";
  if (components_ == 4) {
    shader.MainFunctionBody() << "  let u01 = chan_merge(vec4<f32>(mean.x, variance.x, vec_count, 0.0), vec4<f32>(mean.y, variance.y, vec_count, 0.0));\n"
                              << "  let u23 = chan_merge(vec4<f32>(mean.z, variance.z, vec_count, 0.0), vec4<f32>(mean.w, variance.w, vec_count, 0.0));\n"
                              << "  workgroup_shared[local_idx] = chan_merge(u01, u23);\n"
                              << "  let s01 = chan_merge(vec4<f32>(s_mean.x, s_variance.x, vec_count, 0.0), vec4<f32>(s_mean.y, s_variance.y, vec_count, 0.0));\n"
                              << "  let s23 = chan_merge(vec4<f32>(s_mean.z, s_variance.z, vec_count, 0.0), vec4<f32>(s_mean.w, s_variance.w, vec_count, 0.0));\n"
                              << "  workgroup_shifted[local_idx] = chan_merge(s01, s23);\n";
  } else if (components_ == 2) {
    shader.MainFunctionBody() << "  workgroup_shared[local_idx] = chan_merge(vec4<f32>(mean.x, variance.x, vec_count, 0.0), vec4<f32>(mean.y, variance.y, vec_count, 0.0));\n"
                              << "  workgroup_shifted[local_idx] = chan_merge(vec4<f32>(s_mean.x, s_variance.x, vec_count, 0.0), vec4<f32>(s_mean.y, s_variance.y, vec_count, 0.0));\n";
  } else {
    shader.MainFunctionBody() << "  workgroup_shared[local_idx] = vec4<f32>(mean, variance, vec_count, 0.0);\n"
                              << "  workgroup_shifted[local_idx] = vec4<f32>(s_mean, s_variance, vec_count, 0.0);\n";
  }
  shader.MainFunctionBody() << "  workgroup_shiftable[local_idx] = u32(can_shift);\n"
                            << "  workgroupBarrier();\n"
                            << "  for (var currSize = workgroup_size >> 1u; currSize > 0u; currSize = currSize >> 1u) {\n"
                            << "    if (local_idx < currSize) {\n"
                            << "      workgroup_shared[local_idx] = chan_merge(workgroup_shared[local_idx], workgroup_shared[local_idx + currSize]);\n"
                            << "      workgroup_shifted[local_idx] = chan_merge(workgroup_shifted[local_idx], workgroup_shifted[local_idx + currSize]);\n"
                            << "      workgroup_shiftable[local_idx] = workgroup_shiftable[local_idx] & workgroup_shiftable[local_idx + currSize];\n"
                            << "    }\n"
                            << "    workgroupBarrier();\n"
                            << "  }\n"
                            << "  if (local_idx == 0u) {\n"
                            << "    let total = workgroup_shared[0];\n"
                            << "    let shifted_total = workgroup_shifted[0];\n"
                            << "    let shiftable = select(0.0, 1.0, workgroup_shiftable[0] != 0u);\n"
                            << "    " << partial.SetByOffset("2u * workgroup_idx", "partial_value_t(total.x, total.y, total.z, shiftable)") << ";\n"
                            << "    " << partial.SetByOffset("2u * workgroup_idx + 1u", "partial_value_t(shifted_total.x, shifted_total.y, shifted_total.z, first)") << ";\n"
                            << "  }\n";
  return Status::OK();
}

Status ComputeChannelScaleShiftFromPartialProgram::GenerateShaderCode(ShaderHelper& shader) const {
  const auto& partial = shader.AddInput("partial", ShaderUsage::UseUniform);
  const auto& scale = shader.AddInput("scale", ShaderUsage::UseUniform);
  const auto& bias = shader.AddInput("bias", ShaderUsage::UseUniform);
  const auto& output = shader.AddOutput("output", ShaderUsage::UseUniform | ShaderUsage::UseValueTypeAlias | ShaderUsage::UseElementTypeAlias);

  shader.AdditionalImplementation() << "var<workgroup> workgroup_shared : array<vec4<f32>, " << workgroup_size_ << ">;\n"
                                    << "var<workgroup> workgroup_shifted : array<vec4<f32>, " << workgroup_size_ << ">;\n"
                                    << "var<workgroup> workgroup_shiftable : array<u32, " << workgroup_size_ << ">;\n"
                                    << "const workgroup_size = " << workgroup_size_ << "u;\n"
                                    << kChanMergeFn;

  shader.MainFunctionBody() << "  if (workgroup_idx >= uniforms.total_workgroups) {\n"
                            << "    return;\n"
                            << "  }\n"
                            << "  let unit_idx = workgroup_idx;\n"
                            << "  let channel = unit_idx % uniforms.channels;\n"
                            << "  let base = unit_idx * uniforms.parts_per_unit;\n"
                            << "  var acc = vec4<f32>(0.0, 0.0, 0.0, 0.0);\n"
                            << "  var shifted_acc = vec4<f32>(0.0, 0.0, 0.0, 0.0);\n"
                            << "  var can_shift = true;\n"
                            << "  for (var p = local_idx; p < uniforms.parts_per_unit; p += workgroup_size) {\n"
                            << "    let p0 = " << partial.GetByOffset("2u * (base + p)") << ";\n"
                            << "    let p1 = " << partial.GetByOffset("2u * (base + p) + 1u") << ";\n"
                            << "    acc = chan_merge(acc, vec4<f32>(p0.x, p0.y, p0.z, 0.0));\n"
                            << "    can_shift = can_shift && (p0.w != 0.0);\n"
                            << "    if (can_shift) {\n"
                            << "      shifted_acc = chan_merge(shifted_acc, vec4<f32>(p1.x, p1.y, p1.z, 0.0));\n"
                            << "    }\n"
                            << "  }\n"
                            << "  workgroup_shared[local_idx] = acc;\n"
                            << "  workgroup_shifted[local_idx] = shifted_acc;\n"
                            << "  workgroup_shiftable[local_idx] = u32(can_shift);\n"
                            << "  workgroupBarrier();\n"
                            << "  for (var currSize = workgroup_size >> 1u; currSize > 0u; currSize = currSize >> 1u) {\n"
                            << "    if (local_idx < currSize) {\n"
                            << "      workgroup_shared[local_idx] = chan_merge(workgroup_shared[local_idx], workgroup_shared[local_idx + currSize]);\n"
                            << "      workgroup_shifted[local_idx] = chan_merge(workgroup_shifted[local_idx], workgroup_shifted[local_idx + currSize]);\n"
                            << "      workgroup_shiftable[local_idx] = workgroup_shiftable[local_idx] & workgroup_shiftable[local_idx + currSize];\n"
                            << "    }\n"
                            << "    workgroupBarrier();\n"
                            << "  }\n"
                            << "  if (local_idx == 0u) {\n"
                            << "    let use_shift = workgroup_shiftable[0] != 0u;\n"
                            << "    let first = (" << partial.GetByOffset("2u * base + 1u") << ").w;\n"
                            << "    let reference = select(0.0, first, use_shift);\n"
                            << "    let total = select(workgroup_shared[0], workgroup_shifted[0], use_shift);\n"
                            << "    let mean_delta = total.x;\n"
                            << "    let inv_std_dev = inverseSqrt(max(total.y, 0.0) + uniforms.epsilon);\n"
                            << "    let channel_scale = inv_std_dev * f32(" << scale.GetByOffset("channel") << ");\n"
                            << "    let channel_bias = f32(" << bias.GetByOffset("channel") << ");\n"
                            << "    let neg_mean_scaled = -mean_delta * channel_scale;\n"
                            << "    " << output.SetByOffset("unit_idx", "output_value_t(output_element_t(channel_scale), output_element_t(channel_bias), output_element_t(reference), output_element_t(neg_mean_scaled))") << ";\n"
                            << "  }\n";
  return Status::OK();
}

// This function expects channels first. The spacial dimensions are expected to be in the last dimensions.
Status ComputeChannelScaleAndShift(ComputeContext& context, const Tensor* input, const Tensor* scale, const Tensor* bias, float epsilon, Tensor* output) {
  const auto& input_shape = input->Shape();
  const auto batch_size = input_shape[0];
  const auto channels = input_shape[1];
  const auto spatial_size = input->Shape().SizeFromDimension(2);
  const auto components = GetMaxComponents(spatial_size);
  const auto spatial_vec = spatial_size / components;
  const auto units_of_work = batch_size * channels;
  TensorShapeVector reduce_input_shape_vector = {batch_size, channels, spatial_vec};
  // Each channel stores vec4<f32>(channel_scale, channel_bias, reference, -mean_delta * channel_scale)
  // so the output pass evaluates fma(x - reference, channel_scale, -mean_delta * channel_scale) + channel_bias.
  // Keeping reference and the scaled mean delta separate prevents shader fast-math from reassociating
  // (x - reference) - mean_delta into x - (reference + mean_delta) and losing precision on large-mean inputs.
  TensorShapeVector output_shape_vector = {batch_size, channels, 4};
  TensorShapeVector reduced_output_shape_vector = {batch_size, channels, 1};
  TensorShape reduced_input_shape(reduce_input_shape_vector);
  TensorShape output_shape(output_shape_vector);
  TensorShape reduced_output_shape(reduced_output_shape_vector);
  // The per-channel statistics are kept in f32: with small variance (e.g. float16 subnormal
  // inputs and epsilon = 0) the scale can exceed the float16 range.
  *output = context.CreateGPUTensor(DataTypeImpl::GetType<float>(), output_shape);

  // Split large spatial reductions across multiple workgroups when batch * channels alone cannot
  // saturate the GPU (e.g. single-channel audio/waveform or GroupNorm-style flattened tensors).
  constexpr int64_t kTargetWorkgroups = 256;
  constexpr int64_t kMinElemsPerPart = 1024;
  constexpr int64_t kMaxPartsPerUnit = 256;
  int64_t parts_per_unit = 1;
  if (units_of_work > 0 && units_of_work < kTargetWorkgroups && spatial_vec >= 2 * kMinElemsPerPart) {
    const int64_t desired_parts = (kTargetWorkgroups + units_of_work - 1) / units_of_work;
    const int64_t max_parts_by_work = spatial_vec / kMinElemsPerPart;
    parts_per_unit = std::min({desired_parts, max_parts_by_work, kMaxPartsPerUnit});
  }

  if (parts_per_unit > 1) {
    constexpr int kStage1WorkgroupSize = 256;
    const int stage2_workgroup_size = parts_per_unit <= 64 ? static_cast<int>(WORKGROUP_SIZE) : 256;

    // Each partition stores two vec4<f32>s:
    //   slot 0: (unshifted_mean, unshifted_var, count, can_shift_flag)
    //   slot 1: (shifted_mean, shifted_var, count, reference)
    TensorShape partial_shape({units_of_work, parts_per_unit * 2, 4});
    TensorShape reduced_partial_shape({units_of_work, parts_per_unit * 2, 1});
    Tensor partial = context.CreateGPUTensor(DataTypeImpl::GetType<float>(), partial_shape);

    const uint32_t stage1_workgroups = static_cast<uint32_t>(units_of_work * parts_per_unit);
    ComputeChannelPartialSumProgram stage1(components, kStage1WorkgroupSize);
    stage1.CacheHint(components, kStage1WorkgroupSize)
        .AddInput({input, ProgramTensorMetadataDependency::TypeAndRank, reduced_input_shape, components})
        .AddOutput({&partial, ProgramTensorMetadataDependency::TypeAndRank, reduced_partial_shape, 4})
        .SetDispatchGroupSize(stage1_workgroups)
        .SetWorkgroupSize(kStage1WorkgroupSize)
        .AddUniformVariables({{static_cast<uint32_t>(spatial_vec)},
                              {static_cast<uint32_t>(parts_per_unit)},
                              {stage1_workgroups}});
    ORT_RETURN_IF_ERROR(context.RunProgram(stage1));

    const uint32_t stage2_workgroups = static_cast<uint32_t>(units_of_work);
    ComputeChannelScaleShiftFromPartialProgram stage2(stage2_workgroup_size);
    stage2.CacheHint(stage2_workgroup_size)
        .AddInputs({{&partial, ProgramTensorMetadataDependency::TypeAndRank, reduced_partial_shape, 4},
                    {scale, ProgramTensorMetadataDependency::TypeAndRank},
                    {bias, ProgramTensorMetadataDependency::TypeAndRank}})
        .AddOutput({output, ProgramTensorMetadataDependency::TypeAndRank, reduced_output_shape, 4})
        .SetDispatchGroupSize(stage2_workgroups)
        .SetWorkgroupSize(stage2_workgroup_size)
        .AddUniformVariables({{static_cast<uint32_t>(channels)},
                              {static_cast<uint32_t>(parts_per_unit)},
                              {stage2_workgroups},
                              {epsilon}});
    return context.RunProgram(stage2);
  }

  const int workgroup_size = spatial_vec >= 128 ? 256 : static_cast<int>(WORKGROUP_SIZE);
  const uint32_t total_workgroups = static_cast<uint32_t>(units_of_work);
  ComputeChannelScaleShiftProgram program = ComputeChannelScaleShiftProgram(components, workgroup_size);
  program.CacheHint(components, workgroup_size)
      .AddInputs({{input, ProgramTensorMetadataDependency::TypeAndRank, reduced_input_shape, components},
                  {scale, ProgramTensorMetadataDependency::TypeAndRank},
                  {bias, ProgramTensorMetadataDependency::TypeAndRank}})
      .AddOutputs({{output, ProgramTensorMetadataDependency::TypeAndRank, reduced_output_shape, 4}})
      .SetDispatchGroupSize(total_workgroups)
      .SetWorkgroupSize(workgroup_size)
      .AddUniformVariables({{static_cast<uint32_t>(channels)},
                            {static_cast<uint32_t>(spatial_vec)},
                            {total_workgroups},
                            {epsilon}});
  return context.RunProgram(program);
}

Status InstanceNormProgram::GenerateShaderCode(ShaderHelper& shader) const {
  const auto& input = shader.AddInput("input", ShaderUsage::UseUniform | ShaderUsage::UseIndicesTypeAlias | ShaderUsage::UseValueTypeAlias);
  const auto& channel_scale_shift = shader.AddInput("channel_scale_shift", ShaderUsage::UseUniform | ShaderUsage::UseIndicesTypeAlias);
  const auto& output = shader.AddOutput("output", ShaderUsage::UseUniform | ShaderUsage::UseIndicesTypeAlias | ShaderUsage::UseValueTypeAlias);
  const std::string f32_value_type = MakeScalarOrVectorType(input.NumComponents(), "f32");
  shader.MainFunctionBody() << shader.GuardAgainstOutOfBoundsWorkgroupSizes("uniforms.output_size")
                            << "let outputIndices = " << output.OffsetToIndices("global_idx") << ";\n"
                            << "let batch = outputIndices[0];\n"
                            << "let channel = outputIndices[1];\n"
                            << "let channel_scale_shift_indices = channel_scale_shift_indices_t(batch, channel, 0);\n"
                            << "let channel_scale_shift = " << channel_scale_shift.GetByIndices("channel_scale_shift_indices") << ";\n"
                            << "let input_value = " << f32_value_type << "(" << input.GetByOffset("global_idx") << ");\n"
                            << "let shifted = input_value - " << f32_value_type << "(channel_scale_shift.z);\n"
                            << "let output_value = output_value_t(fma(shifted, " << f32_value_type << "(channel_scale_shift.x), " << f32_value_type << "(channel_scale_shift.w)) + " << f32_value_type << "(channel_scale_shift.y));\n"
                            << output.SetByOffset("global_idx", "output_value") << ";\n";
  return Status::OK();
}

Status InstanceNormProgramNHWC::GenerateShaderCode(ShaderHelper& shader) const {
  const auto& input = shader.AddInput("input", ShaderUsage::UseUniform | ShaderUsage::UseIndicesTypeAlias | ShaderUsage::UseValueTypeAlias | ShaderUsage::UseElementTypeAlias);
  const auto& channel_scale_shift = shader.AddInput("channel_scale_shift", ShaderUsage::UseUniform | ShaderUsage::UseIndicesTypeAlias);
  const auto& output = shader.AddOutput("output", ShaderUsage::UseUniform | ShaderUsage::UseIndicesTypeAlias | ShaderUsage::UseValueTypeAlias);
  const std::string f32_value_type = MakeScalarOrVectorType(components_, "f32");
  shader.MainFunctionBody() << shader.GuardAgainstOutOfBoundsWorkgroupSizes("uniforms.output_size")
                            << "let current_image_number = global_idx / (uniforms.C * uniforms.H);\n"
                            << "let current_channel_number = global_idx % uniforms.C;\n"
                            << "let scale_offset = (current_image_number * uniforms.C + current_channel_number);\n"
                            << "var scale : " << f32_value_type << ";\n"
                            << "var bias : " << f32_value_type << ";\n"
                            << "var ref_val : " << f32_value_type << ";\n"
                            << "var neg_mean_scaled : " << f32_value_type << ";\n"
                            << "let input_value = " << f32_value_type << "(" << input.GetByOffset("global_idx") << ");\n";
  if (components_ > 1) {
    shader.MainFunctionBody() << "for (var i : u32 = 0; i < uniforms.components; i = i + 1) {\n"
                              << "  let stats = " << channel_scale_shift.GetByOffset("uniforms.components * scale_offset + i") << ";\n"
                              << "  scale[i] = stats.x;\n"
                              << "  bias[i] = stats.y;\n"
                              << "  ref_val[i] = stats.z;\n"
                              << "  neg_mean_scaled[i] = stats.w;\n"
                              << "}\n";
  } else {
    shader.MainFunctionBody() << "let stats = " << channel_scale_shift.GetByOffset("scale_offset") << ";\n"
                              << "scale = stats.x;\n"
                              << "bias = stats.y;\n"
                              << "ref_val = stats.z;\n"
                              << "neg_mean_scaled = stats.w;\n";
  }
  shader.MainFunctionBody() << "let output_value = output_value_t(fma(input_value - ref_val, scale, neg_mean_scaled) + bias);\n";
  shader.MainFunctionBody() << output.SetByOffset("global_idx", "output_value") << ";\n";

  return Status::OK();
}

template <>
Status InstanceNorm<true>::ComputeInternal(ComputeContext& context) const {
  const auto* input = context.Input<Tensor>(0);
  const auto* scale = context.Input<Tensor>(1);
  const auto* bias = context.Input<Tensor>(2);
  ORT_RETURN_IF_ERROR(InstanceNormHelper::ValidateInputs(input, scale, bias, true));
  TensorShape input_shape = input->Shape();
  if (input_shape.Size() == 0) {
    ORT_IGNORE_RETURN_VALUE(context.Output(0, input_shape));
    return Status::OK();
  }
  TensorShapeVector input_shape_vector = input->Shape().AsShapeVector();
  const auto rank = input_shape_vector.size();
  const auto batch_size = input_shape_vector[0];
  const auto channels = input_shape_vector[rank - 1];
  const auto spatial_size = input->Shape().SizeFromDimension(1) / channels;
  Tensor input_transpose;
  // Transpose input to NCHW format
  TensorShapeVector input_transpose_shape_vector(rank);
  input_transpose_shape_vector[0] = input_shape_vector[0];
  input_transpose_shape_vector[1] = input_shape_vector[rank - 1];
  InlinedVector<size_t> permute(rank);
  permute[0] = static_cast<size_t>(0);
  permute[1] = rank - 1;
  for (size_t i = 0; i < rank - 2; ++i) {
    input_transpose_shape_vector[i + 2] = input_shape_vector[i + 1];
    permute[i + 2] = i + 1;
  }
  auto input_transpose_size = static_cast<uint32_t>(input_shape.Size());
  TensorShape input_transpose_shape(input_transpose_shape_vector);
  input_transpose = context.CreateGPUTensor(input->DataType(), input_transpose_shape);
  TransposeProgram transpose_program{permute, false};
  transpose_program
      .CacheHint(absl::StrJoin(permute, "-"))
      .AddInput({input, ProgramTensorMetadataDependency::TypeAndRank, input_shape, 1})
      .AddOutput({&input_transpose, ProgramTensorMetadataDependency::TypeAndRank})
      .AddUniformVariable({input_transpose_size})
      .SetDispatchGroupSize((input_transpose_size + WORKGROUP_SIZE - 1) / WORKGROUP_SIZE);
  ORT_RETURN_IF_ERROR(context.RunProgram(transpose_program));

  Tensor channel_scale_shift;
  ORT_RETURN_IF_ERROR(ComputeChannelScaleAndShift(context, &input_transpose, scale, bias, epsilon_, &channel_scale_shift));
  TensorShape output_shape(input_shape_vector);
  Tensor* output = context.Output(0, output_shape);
  const auto components = GetMaxComponents(channels);
  auto output_size = (output_shape.Size() + components - 1) / components;
  InstanceNormProgramNHWC program(components);
  TensorShapeVector channel_scale_shift_shape_vector = {batch_size, channels, 1};
  TensorShape reduced_channel_scale_shift_shape(channel_scale_shift_shape_vector);
  program.CacheHint(components)
      .AddInputs({{input, ProgramTensorMetadataDependency::TypeAndRank, components},
                  {&channel_scale_shift, ProgramTensorMetadataDependency::TypeAndRank, reduced_channel_scale_shift_shape, 4}})
      .AddOutput({output, ProgramTensorMetadataDependency::TypeAndRank, components})
      .SetDispatchGroupSize((output_size + WORKGROUP_SIZE - 1) / WORKGROUP_SIZE)
      .AddUniformVariables({static_cast<uint32_t>(output_size), static_cast<uint32_t>(components), static_cast<uint32_t>(channels / components), static_cast<uint32_t>(spatial_size)});
  return context.RunProgram(program);
}

template <>
Status InstanceNorm<false>::ComputeInternal(ComputeContext& context) const {
  const auto* input = context.Input<Tensor>(0);
  const auto* scale = context.Input<Tensor>(1);
  const auto* bias = context.Input<Tensor>(2);
  ORT_RETURN_IF_ERROR(InstanceNormHelper::ValidateInputs(input, scale, bias, false));
  TensorShape input_shape = input->Shape();
  if (input_shape.Size() == 0) {
    ORT_IGNORE_RETURN_VALUE(context.Output(0, input_shape));
    return Status::OK();
  }
  TensorShapeVector input_shape_vector = input->Shape().AsShapeVector();
  const auto batch_size = input_shape_vector[0];
  const auto channels = input_shape_vector[1];
  const auto spatial_size = input->Shape().SizeFromDimension(2);
  Tensor channel_scale_shift;
  ORT_RETURN_IF_ERROR(ComputeChannelScaleAndShift(context, input, scale, bias, epsilon_, &channel_scale_shift));
  TensorShape output_shape(input_shape_vector);
  Tensor* output = context.Output(0, output_shape);
  const auto components = GetMaxComponents(spatial_size);
  TensorShapeVector modified_input_shape_vector = {batch_size, channels, spatial_size / components};
  TensorShape modified_input_shape(modified_input_shape_vector);
  TensorShape modified_output_shape(modified_input_shape_vector);
  auto output_size = modified_output_shape.Size();
  TensorShapeVector channel_scale_shift_shape_vector = {batch_size, channels, 1};
  TensorShape reduced_channel_scale_shift_shape(channel_scale_shift_shape_vector);
  InstanceNormProgram program;
  program
      .AddInputs({{input, ProgramTensorMetadataDependency::TypeAndRank, modified_input_shape, components},
                  {&channel_scale_shift, ProgramTensorMetadataDependency::TypeAndRank, reduced_channel_scale_shift_shape, 4}})
      .AddOutput({output, ProgramTensorMetadataDependency::TypeAndRank, modified_output_shape, components})
      .SetDispatchGroupSize((output_size + WORKGROUP_SIZE - 1) / WORKGROUP_SIZE)
      .AddUniformVariables({static_cast<uint32_t>(output_size)});
  return context.RunProgram(program);
}

#define WEBGPU_INSTANCE_NORM_VERSIONED_KERNEL(start, end, domain, is_nhwc) \
  ONNX_OPERATOR_VERSIONED_KERNEL_EX(                                       \
      InstanceNormalization,                                               \
      domain,                                                              \
      start,                                                               \
      end,                                                                 \
      kWebGpuExecutionProvider,                                            \
      (*KernelDefBuilder::Create())                                        \
          .TypeConstraint("T", WebGpuSupportedFloatTypes()),               \
      InstanceNorm<is_nhwc>);

#define WEBGPU_INSTANCE_NORM_KERNEL(version, domain, is_nhwc) \
  ONNX_OPERATOR_KERNEL_EX(                                    \
      InstanceNormalization,                                  \
      domain,                                                 \
      version,                                                \
      kWebGpuExecutionProvider,                               \
      (*KernelDefBuilder::Create())                           \
          .TypeConstraint("T", WebGpuSupportedFloatTypes()),  \
      InstanceNorm<is_nhwc>);

WEBGPU_INSTANCE_NORM_VERSIONED_KERNEL(1, 5, kOnnxDomain, false)
WEBGPU_INSTANCE_NORM_VERSIONED_KERNEL(6, 21, kOnnxDomain, false)
WEBGPU_INSTANCE_NORM_KERNEL(22, kOnnxDomain, false)

WEBGPU_INSTANCE_NORM_VERSIONED_KERNEL(1, 5, kMSInternalNHWCDomain, true)
WEBGPU_INSTANCE_NORM_VERSIONED_KERNEL(6, 21, kMSInternalNHWCDomain, true)
WEBGPU_INSTANCE_NORM_KERNEL(22, kMSInternalNHWCDomain, true)

}  // namespace webgpu
}  // namespace onnxruntime
