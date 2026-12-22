// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "core/providers/webgpu/shader_helper.h"
#include "core/providers/webgpu/webgpu_supported_types.h"
#include "contrib_ops/webgpu/webgpu_contrib_kernels.h"
#include "contrib_ops/webgpu/bert/rotary_embedding.h"

namespace onnxruntime {
namespace contrib {
namespace webgpu {

ONNX_OPERATOR_KERNEL_EX(
    RotaryEmbedding,
    kMSDomain,
    1,
    kWebGpuExecutionProvider,
    (*KernelDefBuilder::Create())
        .TypeConstraint("T", WebGpuSupportedFloatTypes())
        .TypeConstraint("M", DataTypeImpl::GetTensorType<int64_t>()),
    RotaryEmbedding);

Status FusedQKRotaryEmbeddingProgram::GenerateShaderCode(ShaderHelper& shader) const {
  // Inputs. q_input/k_input use the element-type alias when has_qk_norm_ is true so we can
  // mix in the f32-computed inverse-RMS scale at element-type precision.
  const ShaderUsage qk_input_usage = has_qk_norm_
                                         ? (ShaderUsage::UseUniform | ShaderUsage::UseElementTypeAlias)
                                         : ShaderUsage::UseUniform;
  const auto& q_input = shader.AddInput("q_input", qk_input_usage);
  const auto& k_input = shader.AddInput("k_input", qk_input_usage);
  const auto& seqlens = shader.AddInput("seqlens", ShaderUsage::UseUniform);
  const auto& cos_cache = shader.AddInput("cos_cache", ShaderUsage::UseUniform);
  const auto& sin_cache = shader.AddInput("sin_cache", ShaderUsage::UseUniform);

  // Optional per-head RMS norm weights (1D tensors of length head_size). When present,
  // one workgroup per head reduces the per-head sum of squares in shared memory and
  // applies RMS normalization ahead of the rotary rotation:
  //     x_norm[c] = x[c] * inverseSqrt(mean(x[..]^2) + epsilon) * weight[c]
  const ShaderVariableHelper* q_norm_weight = has_qk_norm_ ? &shader.AddInput("q_norm_weight", ShaderUsage::None) : nullptr;
  const ShaderVariableHelper* k_norm_weight = has_qk_norm_ ? &shader.AddInput("k_norm_weight", ShaderUsage::None) : nullptr;

  // Outputs
  const auto& q_output = shader.AddOutput("q_output", ShaderUsage::UseUniform);
  const auto& k_output = shader.AddOutput("k_output", ShaderUsage::UseUniform);

  const auto interleaved_str = interleaved_ ? "true" : "false";

  if (has_qk_norm_) {
    const uint32_t wg_size = WorkgroupSizeX();
    ORT_RETURN_IF_NOT(wg_size > 0 && (wg_size & (wg_size - 1)) == 0,
                      "FusedQKRotaryEmbedding with QK norm requires a power-of-two workgroup size.");
    shader.AdditionalImplementation()
        << "var<workgroup> q_sumsq_shared: array<f32, workgroup_size_x>;\n"
        << "var<workgroup> k_sumsq_shared: array<f32, workgroup_size_x>;\n";
    auto& body = shader.MainFunctionBody();
    body
        << "  let num_q_heads = uniforms.q_global_shape[2];\n"
        << "  let num_k_heads = uniforms.k_global_shape[2];\n"
        << "  let seq_len = uniforms.q_global_shape[1];\n"
        << "  let total_heads = uniforms.q_global_shape[0] * seq_len * num_q_heads;\n"
        << "  if (workgroup_idx >= total_heads) { return; }\n"
        << "  let head_idx = workgroup_idx % num_q_heads;\n"
        << "  let bs_idx = workgroup_idx / num_q_heads;\n"
        << "  let sequence_idx = bs_idx % seq_len;\n"
        << "  let batch_idx = bs_idx / seq_len;\n"
        << "  let needs_k = head_idx < num_k_heads;\n"
        << "  let q_head_base = batch_idx * uniforms.q_input_output_stride[0]\n"
        << "                  + sequence_idx * uniforms.q_input_output_stride[1]\n"
        << "                  + head_idx * uniforms.q_input_output_stride[2];\n"
        << "  let k_head_base = batch_idx * uniforms.k_input_output_stride[0]\n"
        << "                  + sequence_idx * uniforms.k_input_output_stride[1]\n"
        << "                  + head_idx * uniforms.k_input_output_stride[2];\n"
        << "  var q_part: f32 = 0.0;\n"
        << "  var k_part: f32 = 0.0;\n"
        << "  for (var c = local_idx; c < uniforms.head_size; c += workgroup_size_x) {\n"
        << "    let qv = f32(" << q_input.GetByOffset("q_head_base + c") << ");\n"
        << "    q_part += qv * qv;\n"
        << "    if (needs_k) {\n"
        << "      let kv = f32(" << k_input.GetByOffset("k_head_base + c") << ");\n"
        << "      k_part += kv * kv;\n"
        << "    }\n"
        << "  }\n"
        << "  q_sumsq_shared[local_idx] = q_part;\n"
        << "  k_sumsq_shared[local_idx] = k_part;\n"
        << "  workgroupBarrier();\n"
        << "  for (var stride = workgroup_size_x >> 1u; stride > 0u; stride >>= 1u) {\n"
        << "    if (local_idx < stride) {\n"
        << "      q_sumsq_shared[local_idx] += q_sumsq_shared[local_idx + stride];\n"
        << "      k_sumsq_shared[local_idx] += k_sumsq_shared[local_idx + stride];\n"
        << "    }\n"
        << "    workgroupBarrier();\n"
        << "  }\n"
        << "  let q_inv_rms = q_input_element_t(inverseSqrt(q_sumsq_shared[0] / f32(uniforms.head_size) + uniforms.q_norm_epsilon));\n"
        << "  let k_inv_rms = k_input_element_t(inverseSqrt(k_sumsq_shared[0] / f32(uniforms.head_size) + uniforms.k_norm_epsilon));\n"
        << "  let half_rotary_dim = uniforms.cos_cache_shape[1];\n"
        << "  let work_per_head = uniforms.q_global_shape[3];\n"
        << "  let seqlen_i = " << seqlens.GetByOffset("batch_idx") << ";\n"
        << "  let total_seqlen = u32(seqlen_i) + 1u;\n"
        << "  let past_seqlen = select(total_seqlen - seq_len, 0u, total_seqlen <= seq_len);\n"
        << "  let position_id = past_seqlen + sequence_idx;\n"
        << "  let max_position = uniforms.cos_cache_shape[0];\n"
        << "  for (var w = local_idx; w < work_per_head; w += workgroup_size_x) {\n"
        << "    if (w < half_rotary_dim) {\n"
        << "      let c_i = " << (interleaved_ ? "(2u * w)" : "w") << ";\n"
        << "      let c_j = " << (interleaved_ ? "(2u * w + 1u)" : "(w + half_rotary_dim)") << ";\n"
        << "      let qi = q_head_base + c_i;\n"
        << "      let qj = q_head_base + c_j;\n"
        << "      let q_at_qi = " << q_input.GetByOffset("qi") << " * q_inv_rms * " << q_norm_weight->GetByOffset("c_i") << ";\n"
        << "      let q_at_qj = " << q_input.GetByOffset("qj") << " * q_inv_rms * " << q_norm_weight->GetByOffset("c_j") << ";\n"
        << "      if (position_id >= max_position) {\n"
        << "        " << q_output.SetByOffset("qi", "q_at_qi") << "\n"
        << "        " << q_output.SetByOffset("qj", "q_at_qj") << "\n"
        << "        if (needs_k) {\n"
        << "          let ki = k_head_base + c_i;\n"
        << "          let kj = k_head_base + c_j;\n"
        << "          let k_at_ki = " << k_input.GetByOffset("ki") << " * k_inv_rms * " << k_norm_weight->GetByOffset("c_i") << ";\n"
        << "          let k_at_kj = " << k_input.GetByOffset("kj") << " * k_inv_rms * " << k_norm_weight->GetByOffset("c_j") << ";\n"
        << "          " << k_output.SetByOffset("ki", "k_at_ki") << "\n"
        << "          " << k_output.SetByOffset("kj", "k_at_kj") << "\n"
        << "        }\n"
        << "      } else {\n"
        << "        let cos_v = " << cos_cache.GetByIndices("vec2<u32>(position_id, w)") << ";\n"
        << "        let sin_v = " << sin_cache.GetByIndices("vec2<u32>(position_id, w)") << ";\n"
        << "        " << q_output.SetByOffset("qi", "q_at_qi * cos_v - q_at_qj * sin_v") << "\n"
        << "        " << q_output.SetByOffset("qj", "q_at_qi * sin_v + q_at_qj * cos_v") << "\n"
        << "        if (needs_k) {\n"
        << "          let ki = k_head_base + c_i;\n"
        << "          let kj = k_head_base + c_j;\n"
        << "          let k_at_ki = " << k_input.GetByOffset("ki") << " * k_inv_rms * " << k_norm_weight->GetByOffset("c_i") << ";\n"
        << "          let k_at_kj = " << k_input.GetByOffset("kj") << " * k_inv_rms * " << k_norm_weight->GetByOffset("c_j") << ";\n"
        << "          " << k_output.SetByOffset("ki", "k_at_ki * cos_v - k_at_kj * sin_v") << "\n"
        << "          " << k_output.SetByOffset("kj", "k_at_ki * sin_v + k_at_kj * cos_v") << "\n"
        << "        }\n"
        << "      }\n"
        << "    } else {\n"
        << "      let c_k = w + half_rotary_dim;\n"
        << "      let qk = q_head_base + c_k;\n"
        << "      " << q_output.SetByOffset("qk", q_input.GetByOffset("qk") + " * q_inv_rms * " + q_norm_weight->GetByOffset("c_k")) << "\n"
        << "      if (needs_k) {\n"
        << "        let kk = k_head_base + c_k;\n"
        << "        " << k_output.SetByOffset("kk", k_input.GetByOffset("kk") + " * k_inv_rms * " + k_norm_weight->GetByOffset("c_k")) << "\n"
        << "      }\n"
        << "    }\n"
        << "  }\n";
    return Status::OK();
  }

  auto& body = shader.MainFunctionBody();
  body
      << "  if (global_idx >= uniforms.q_domain_size) { return; }\n"
      << "  let half_rotary_dim = uniforms.cos_cache_shape[1];\n"
      << "  let bsnh = global_idx / uniforms.q_global_stride % uniforms.q_global_shape;\n"
      << "  let needs_k = bsnh[2] < uniforms.k_global_shape[2];\n"
      << "  if (bsnh[3] < half_rotary_dim) {\n"
      << "    let batch_idx = bsnh[0];\n"
      << "    let sequence_idx = bsnh[1];\n"
      << "    let seqlen_i = " << seqlens.GetByOffset("batch_idx") << ";\n"
      << "    let seqlen = u32(seqlen_i);\n"
      << "    let total_seqlen = seqlen + 1u;\n"
      << "    // Right-padded batches with prompt shorter than q_global_shape[1] would underflow u32; clamp to 0.\n"
      << "    let past_seqlen = select(total_seqlen - uniforms.q_global_shape[1], 0u, total_seqlen <= uniforms.q_global_shape[1]);\n"
      << "    let position_id = past_seqlen + sequence_idx;\n"
      << "    let qi = dot(bsnh, uniforms.q_input_output_stride) + select(0u, bsnh[3], " << interleaved_str << ");\n"
      << "    let qj = qi + select(half_rotary_dim, 1u, " << interleaved_str << ");\n"
      << "    let q_at_qi = " << q_input.GetByOffset("qi") << ";\n"
      << "    let q_at_qj = " << q_input.GetByOffset("qj") << ";\n"
      << "    let max_position = uniforms.cos_cache_shape[0];\n"
      << "    if (position_id >= max_position) {\n"
      // Bounds check: position_id must be within cos/sin cache range.
      // On OOB, pass through input unchanged.
      << "      " << q_output.SetByOffset("qi", "q_at_qi") << "\n"
      << "      " << q_output.SetByOffset("qj", "q_at_qj") << "\n"
      << "      if (needs_k) {\n"
      << "        let ki = dot(bsnh, uniforms.k_input_output_stride) + select(0u, bsnh[3], " << interleaved_str << ");\n"
      << "        let kj = ki + select(half_rotary_dim, 1u, " << interleaved_str << ");\n"
      << "        let k_at_ki = " << k_input.GetByOffset("ki") << ";\n"
      << "        let k_at_kj = " << k_input.GetByOffset("kj") << ";\n"
      << "        " << k_output.SetByOffset("ki", "k_at_ki") << "\n"
      << "        " << k_output.SetByOffset("kj", "k_at_kj") << "\n"
      << "      }\n"
      << "    } else {\n"
      << "      let cos_v = " << cos_cache.GetByIndices("vec2<u32>(position_id, bsnh[3])") << ";\n"
      << "      let sin_v = " << sin_cache.GetByIndices("vec2<u32>(position_id, bsnh[3])") << ";\n"
      << "      let q_re = q_at_qi * cos_v - q_at_qj * sin_v;\n"
      << "      " << q_output.SetByOffset("qi", "q_re") << "\n"
      << "      let q_im = q_at_qi * sin_v + q_at_qj * cos_v;\n"
      << "      " << q_output.SetByOffset("qj", "q_im") << "\n"
      << "      if (needs_k) {\n"
      << "        let ki = dot(bsnh, uniforms.k_input_output_stride) + select(0u, bsnh[3], " << interleaved_str << ");\n"
      << "        let kj = ki + select(half_rotary_dim, 1u, " << interleaved_str << ");\n"
      << "        let k_at_ki = " << k_input.GetByOffset("ki") << ";\n"
      << "        let k_at_kj = " << k_input.GetByOffset("kj") << ";\n"
      << "        let k_re = k_at_ki * cos_v - k_at_kj * sin_v;\n"
      << "        " << k_output.SetByOffset("ki", "k_re") << "\n"
      << "        let k_im = k_at_ki * sin_v + k_at_kj * cos_v;\n"
      << "        " << k_output.SetByOffset("kj", "k_im") << "\n"
      << "      }\n"
      << "    }\n"
      << "  } else {\n"
      << "    let qk = dot(bsnh, uniforms.q_input_output_stride) + half_rotary_dim;\n"
      << "    let q_at_qk = " << q_input.GetByOffset("qk") << ";\n"
      << "    " << q_output.SetByOffset("qk", "q_at_qk") << "\n"
      << "    if (needs_k) {\n"
      << "      let kk = dot(bsnh, uniforms.k_input_output_stride) + half_rotary_dim;\n"
      << "      let k_at_kk = " << k_input.GetByOffset("kk") << ";\n"
      << "      " << k_output.SetByOffset("kk", "k_at_kk") << "\n"
      << "    }\n"
      << "  }\n";
  return Status::OK();
}

RotaryEmbedding::RotaryEmbedding(const OpKernelInfo& info) : WebGpuKernel(info) {
  scale_ = info.GetAttrOrDefault<float>("scale", 1.0);
  rotary_embedding_dim_ = static_cast<int>(info.GetAttrOrDefault<int64_t>("rotary_embedding_dim", 0));
  num_heads_ = static_cast<int>(info.GetAttrOrDefault<int64_t>("num_heads", 0));
  interleaved_ = (info.GetAttrOrDefault<int64_t>("interleaved", 0) == 1);
  is_packed_batching_ = (info.GetAttrOrDefault<int64_t>("is_packed_batching", 0) == 1);
}

Status RunRotaryEmbedding(onnxruntime::webgpu::ComputeContext& context,
                          const Tensor* input,
                          const Tensor* position_ids_or_seqlens,
                          const Tensor* cos_cache,
                          const Tensor* sin_cache,
                          Tensor* output,
                          int batch_size,
                          int sequence_length,
                          int hidden_size,
                          int head_size,
                          float scale,
                          bool rotary_interleaved,
                          bool use_seqlens_for_position,
                          const std::vector<uint32_t>& input_output_strides) {
  const auto half_rotary_embedding_dim = onnxruntime::narrow<uint32_t>(cos_cache->Shape()[1]);
  const auto num_heads = hidden_size / head_size;

  // Rotary embeddings are calculated in a pair-wise fashion. Use the shape
  // [batch, sequence, heads, half_rotary_dim_complement] to unfold the global index in shader.
  const TensorShape global_shape({static_cast<int64_t>(batch_size),
                                  static_cast<int64_t>(sequence_length),
                                  static_cast<int64_t>(num_heads),
                                  static_cast<int64_t>(head_size - half_rotary_embedding_dim)});
  const auto rank = global_shape.NumDimensions();
  std::vector<uint32_t> global_dims(rank);
  std::vector<uint32_t> global_strides(rank);
  for (size_t j = 0; j < rank; ++j) {
    global_dims[j] = onnxruntime::narrow<uint32_t>(global_shape[j]);
    global_strides[j] = onnxruntime::narrow<uint32_t>(global_shape.SizeFromDimension(j + 1));
  }
  const auto output_size = onnxruntime::narrow<uint32_t>(global_shape.Size());

  RotaryEmbeddingProgram program(rotary_interleaved, use_seqlens_for_position);
  program
      .CacheHint(rotary_interleaved, use_seqlens_for_position)
      .AddInputs({{input, ProgramTensorMetadataDependency::TypeAndRank},
                  {position_ids_or_seqlens, ProgramTensorMetadataDependency::TypeAndRank},
                  {cos_cache, ProgramTensorMetadataDependency::Rank},
                  {sin_cache, ProgramTensorMetadataDependency::Rank}})
      .AddOutput({output, ProgramTensorMetadataDependency::None})
      .SetDispatchGroupSize((output_size + WORKGROUP_SIZE - 1) / WORKGROUP_SIZE)
      .AddUniformVariables({{scale},
                            {gsl::make_span(global_dims)},
                            {gsl::make_span(global_strides)},
                            {gsl::make_span(input_output_strides)}});
  if (!use_seqlens_for_position) {
    program.AddIndices(TensorShape{1, 1});
  }
  return context.RunProgram(program);
}

Status RotaryEmbedding::ComputeInternal(onnxruntime::webgpu::ComputeContext& context) const {
  const auto* input = context.Input<Tensor>(0);
  const auto input_shape = input->Shape();
  const auto* position_ids = context.Input<Tensor>(1);
  const auto* cos_cache = context.Input<Tensor>(2);
  const auto* sin_cache = context.Input<Tensor>(3);
  auto* output = context.Output(0, input_shape);

  const auto batch_size = onnxruntime::narrow<uint32_t>(input->Shape()[0]);
  const auto batch_stride = onnxruntime::narrow<uint32_t>(input_shape.SizeFromDimension(1));
  const auto sequence_length = onnxruntime::narrow<uint32_t>(input_shape[input_shape.NumDimensions() - 2]);
  const auto hidden_size = batch_stride / sequence_length;
  const auto half_rotary_embedding_dim = onnxruntime::narrow<uint32_t>(cos_cache->Shape()[1]);
  const auto head_size = rotary_embedding_dim_ == 0 ? half_rotary_embedding_dim * 2 : hidden_size / num_heads_;

  // position_ids bounds validation is handled by shader-side defense-in-depth checks
  // (OOB position_ids → pass-through input unchanged). Host-side value scanning is not possible
  // because WebGPU program inputs must be GPU buffers (InputMemoryType(OrtMemTypeCPUInput) is
  // incompatible with AddInputs).

  const auto input_output_strides =
      input_shape.NumDimensions() == 3
          ? std::vector<uint32_t>({batch_stride, hidden_size, head_size, 1})
          : (input_shape.NumDimensions() == 4
                 ? std::vector<uint32_t>({batch_stride, head_size, sequence_length * head_size, 1})
                 : std::vector<uint32_t>({}));

  return RunRotaryEmbedding(context, input, position_ids, cos_cache, sin_cache, output,
                            static_cast<int>(batch_size), static_cast<int>(sequence_length),
                            static_cast<int>(hidden_size), static_cast<int>(head_size),
                            scale_, interleaved_, /*use_seqlens_for_position=*/false, input_output_strides);
}

}  // namespace webgpu
}  // namespace contrib
}  // namespace onnxruntime
