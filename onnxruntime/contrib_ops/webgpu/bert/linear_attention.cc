// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <algorithm>
#include <limits>

#include "contrib_ops/webgpu/bert/linear_attention.h"

#include "core/providers/webgpu/shader_helper.h"
#include "core/providers/webgpu/webgpu_supported_types.h"
#include "contrib_ops/webgpu/webgpu_contrib_kernels.h"

using namespace onnxruntime::webgpu;

namespace onnxruntime {
namespace contrib {
namespace webgpu {

LinearAttentionUpdateRule ParseUpdateRule(const std::string& rule_str) {
  if (rule_str == "linear") {
    return LinearAttentionUpdateRule::Linear;
  } else if (rule_str == "gated") {
    return LinearAttentionUpdateRule::Gated;
  } else if (rule_str == "delta") {
    return LinearAttentionUpdateRule::Delta;
  } else if (rule_str == "gated_delta") {
    return LinearAttentionUpdateRule::GatedDelta;
  }
  return LinearAttentionUpdateRule::Invalid;
}

// =============================================================================
// LinearAttention Shader Implementation
// =============================================================================
//
// Design overview:
// - Each workgroup handles one (batch, head, dv_tile) combination
// - Workgroup size = head_dim_k (dk): one thread per state row
// - Each thread maintains TILE_V columns of its state row in private memory
// - Tokens are processed sequentially; matrix ops are parallelized across threads
// - Reductions across dk (for S^T @ k and S^T @ q) use shared memory
//

Status LinearAttentionPrepareProgram::GenerateShaderCode(ShaderHelper& shader) const {
  const auto& query = shader.AddInput("query", ShaderUsage::UseUniform);
  const auto& key = shader.AddInput("key", ShaderUsage::UseUniform);
  const auto& decay = shader.AddInput("decay", ShaderUsage::UseUniform);
  const auto& prepared = shader.AddOutput("prepared", ShaderUsage::UseUniform);
  return WGSL_TEMPLATE_APPLY(shader, "bert/linear_attention_prepare.wgsl.template",
                             WGSL_TEMPLATE_PARAMETER(head_dim_k, head_dim_k_),
                             WGSL_TEMPLATE_PARAMETER(use_subgroup_id, UseSubgroupId()),
                             WGSL_TEMPLATE_PARAMETER(use_subgroups, use_subgroups_),
                             WGSL_TEMPLATE_VARIABLE(decay, decay),
                             WGSL_TEMPLATE_VARIABLE(key, key),
                             WGSL_TEMPLATE_VARIABLE(prepared, prepared),
                             WGSL_TEMPLATE_VARIABLE(query, query));
}

Status LinearAttentionProgram::GenerateShaderCode(ShaderHelper& shader) const {
  const bool use_vec4 = (components_ == 4);

  // Map update rule to integer for template conditionals
  int update_rule_int = 0;
  switch (update_rule_) {
    case LinearAttentionUpdateRule::Linear:
      update_rule_int = 0;
      break;
    case LinearAttentionUpdateRule::Gated:
      update_rule_int = 1;
      break;
    case LinearAttentionUpdateRule::Delta:
      update_rule_int = 2;
      break;
    case LinearAttentionUpdateRule::GatedDelta:
      update_rule_int = 3;
      break;
    case LinearAttentionUpdateRule::Invalid:
      return Status(common::ONNXRUNTIME, common::INVALID_ARGUMENT, "Invalid update rule");
  }

  const auto& query = shader.AddInput("query", ShaderUsage::UseUniform);
  const auto& key = shader.AddInput("key", ShaderUsage::UseUniform);
  const auto& value = shader.AddInput("value", ShaderUsage::UseUniform);
  const ShaderVariableHelper* initial_state = nullptr;
  if (has_initial_state_ && !initial_state_in_present_state_) {
    initial_state = &shader.AddInput("initial_state", ShaderUsage::UseUniform);
  }
  const ShaderVariableHelper* decay = nullptr;
  if (has_decay_) {
    decay = &shader.AddInput("decay", ShaderUsage::UseUniform);
  }
  const ShaderVariableHelper* beta = nullptr;
  if (has_beta_) {
    beta = &shader.AddInput("beta", ShaderUsage::UseUniform);
  }

  const auto& output = shader.AddOutput("output", ShaderUsage::UseUniform | ShaderUsage::UseValueTypeAlias | ShaderUsage::UseElementTypeAlias);
  const auto& present_state = shader.AddOutput("present_state", ShaderUsage::UseUniform);

  if (use_prefill_shader_) {
    const auto apply_prefill = [&](bool subgroups) {
      return WGSL_TEMPLATE_APPLY(shader, "bert/linear_attention_prefill.wgsl.template",
                                 WGSL_TEMPLATE_PARAMETER(beta_broadcast, beta_broadcast_),
                                 WGSL_TEMPLATE_PARAMETER(has_initial_state, has_initial_state_),
                                 WGSL_TEMPLATE_PARAMETER(initial_state_in_present_state, initial_state_in_present_state_),
                                 WGSL_TEMPLATE_PARAMETER(subgroups, subgroups),
                                 WGSL_TEMPLATE_OPTIONAL_VARIABLE(beta, beta),
                                 WGSL_TEMPLATE_OPTIONAL_VARIABLE(decay, decay),
                                 WGSL_TEMPLATE_OPTIONAL_VARIABLE(initial_state, initial_state),
                                 WGSL_TEMPLATE_VARIABLE(key, key),
                                 WGSL_TEMPLATE_VARIABLE(output, output),
                                 WGSL_TEMPLATE_VARIABLE(present_state, present_state),
                                 WGSL_TEMPLATE_VARIABLE(query, query),
                                 WGSL_TEMPLATE_VARIABLE(value, value));
    };
    ORT_RETURN_IF_ERROR(apply_prefill(false));
    if (subgroup_min_size_ > 0) {
      ORT_RETURN_IF_ERROR(apply_prefill(true));
    }
  }

  return WGSL_TEMPLATE_APPLY(shader, "bert/linear_attention.wgsl.template",
                             WGSL_TEMPLATE_PARAMETER(beta_broadcast, beta_broadcast_),
                             WGSL_TEMPLATE_PARAMETER(decay_broadcast_dk, decay_broadcast_dk_),
                             WGSL_TEMPLATE_PARAMETER(has_initial_state, has_initial_state_),
                             WGSL_TEMPLATE_PARAMETER(initial_state_in_present_state, initial_state_in_present_state_),
                             WGSL_TEMPLATE_PARAMETER(subgroup_min_size, subgroup_min_size_),
                             WGSL_TEMPLATE_PARAMETER(tile_v, tile_v_),
                             WGSL_TEMPLATE_PARAMETER(update_rule, update_rule_int),
                             WGSL_TEMPLATE_PARAMETER(use_prefill_shader, use_prefill_shader_),
                             WGSL_TEMPLATE_PARAMETER(use_subgroup_id, UseSubgroupId()),
                             WGSL_TEMPLATE_PARAMETER(use_vec4, use_vec4),
                             WGSL_TEMPLATE_OPTIONAL_VARIABLE(beta, beta),
                             WGSL_TEMPLATE_OPTIONAL_VARIABLE(decay, decay),
                             WGSL_TEMPLATE_OPTIONAL_VARIABLE(initial_state, initial_state),
                             WGSL_TEMPLATE_VARIABLE(key, key),
                             WGSL_TEMPLATE_VARIABLE(output, output),
                             WGSL_TEMPLATE_VARIABLE(present_state, present_state),
                             WGSL_TEMPLATE_VARIABLE(query, query),
                             WGSL_TEMPLATE_VARIABLE(value, value));
}

// =============================================================================
// LinearAttention Kernel Registration and Computation
// =============================================================================

ONNX_OPERATOR_KERNEL_EX(
    LinearAttention,
    kMSDomain,
    1,
    kWebGpuExecutionProvider,
    (*KernelDefBuilder::Create())
        .TypeConstraint("T", WebGpuSupportedFloatTypes()),
    LinearAttention);

LinearAttention::LinearAttention(const OpKernelInfo& info)
    : WebGpuKernel(info) {
  std::string update_rule_str = info.GetAttr<std::string>("update_rule");
  update_rule_ = ParseUpdateRule(update_rule_str);
  scale_ = info.GetAttrOrDefault<float>("scale", 0.0f);
  q_num_heads_ = onnxruntime::narrow<int>(info.GetAttr<int64_t>("q_num_heads"));
  kv_num_heads_ = onnxruntime::narrow<int>(info.GetAttr<int64_t>("kv_num_heads"));
  ORT_ENFORCE(q_num_heads_ > 0, "q_num_heads must be positive");
  ORT_ENFORCE(kv_num_heads_ > 0, "kv_num_heads must be positive");
  ORT_ENFORCE(info.GetAttrOrDefault<int64_t>("state_window", 0) == 0,
              "WebGPU LinearAttention does not support state_window > 0 (CUDA EP only)");
}

/*
  3D packed inputs:
      query:         (B, T, H_q * d_k)   — packed query
      key:           (B, T, H_kv * d_k)  — packed key
      value:         (B, T, H_kv * d_v)  — packed value
      past_state:    (B, H_kv, d_k, d_v) — recurrent state (4D)
      decay:         (B, T, H_kv * d_k) or (B, T, H_kv) — decay gate (3D)
      beta:          (B, T, H_kv) or (B, T, 1)           — update rate (3D)

  Outputs:
      output:        (B, T, H_q * d_v)   — packed attention output
      present_state: (B, H_kv, d_k, d_v) — updated recurrent state (4D)
*/
Status LinearAttention::ComputeInternal(ComputeContext& context) const {
  const Tensor* query = context.Input(0);
  const Tensor* key = context.Input(1);
  const Tensor* value = context.Input(2);
  const Tensor* past_state = context.Input(3);  // optional
  const Tensor* decay = context.Input(4);       // optional
  const Tensor* beta = context.Input(5);        // optional

  // Validate 3D packed inputs
  const auto& q_shape = query->Shape();
  ORT_RETURN_IF(q_shape.NumDimensions() != 3, "query must be 3D (B, T, H_q*d_k)");
  const auto& k_shape = key->Shape();
  ORT_RETURN_IF(k_shape.NumDimensions() != 3, "key must be 3D (B, T, H_k*d_k)");
  const auto& v_shape = value->Shape();
  ORT_RETURN_IF(v_shape.NumDimensions() != 3, "value must be 3D (B, T, H_v*d_v)");

  const int64_t batch_size = q_shape[0];
  const int64_t seq_length = q_shape[1];
  ORT_RETURN_IF(k_shape[0] != batch_size || k_shape[1] != seq_length,
                "key batch/sequence dimensions must match query");
  ORT_RETURN_IF(v_shape[0] != batch_size || v_shape[1] != seq_length,
                "value batch/sequence dimensions must match query");

  const int64_t q_packed_dim = q_shape[2];
  ORT_RETURN_IF(q_packed_dim <= 0, "query packed dim must be positive");
  ORT_RETURN_IF(q_packed_dim % q_num_heads_ != 0,
                "query packed dim must be divisible by q_num_heads");
  const int64_t head_dim_k = q_packed_dim / q_num_heads_;
  const int64_t k_packed_dim = k_shape[2];
  ORT_RETURN_IF(k_packed_dim <= 0, "key packed dim must be positive");
  ORT_RETURN_IF(k_packed_dim % head_dim_k != 0,
                "key packed dim must be divisible by query head dimension");
  const int64_t n_k_heads = k_packed_dim / head_dim_k;
  const int64_t v_packed_dim = v_shape[2];
  ORT_RETURN_IF(v_packed_dim <= 0, "value packed dim must be positive");
  ORT_RETURN_IF(v_packed_dim % kv_num_heads_ != 0,
                "value packed dim must be divisible by kv_num_heads");
  const int64_t head_dim_v = v_packed_dim / kv_num_heads_;

  // ==== GQA head mapping ====
  // Standard GQA: q_num_heads >= kv_num_heads, multiple Q heads per KV group.
  // Inverse GQA: q_num_heads < kv_num_heads (e.g., Qwen3.5 9B: n_q=16, n_kv=32).
  // Also n_k_heads may differ from both (K has its own head count).
  int64_t heads_per_group;  // Q heads per KV group (0 if inverse GQA)
  if (q_num_heads_ >= kv_num_heads_) {
    ORT_RETURN_IF_NOT(q_num_heads_ % kv_num_heads_ == 0,
                      "q_num_heads must be divisible by kv_num_heads");
    heads_per_group = q_num_heads_ / kv_num_heads_;
  } else {
    ORT_RETURN_IF_NOT(kv_num_heads_ % q_num_heads_ == 0,
                      "kv_num_heads must be divisible by q_num_heads (inverse GQA)");
    heads_per_group = 0;  // signals inverse GQA
  }

  // K-to-KV head mapping: when n_k < kv_num_heads, multiple KV heads share one K head
  ORT_RETURN_IF_NOT(kv_num_heads_ % n_k_heads == 0,
                    "kv_num_heads must be divisible by n_k_heads");
  int64_t kv_per_k_head = kv_num_heads_ / n_k_heads;

  // Validate update rule has required inputs
  bool needs_decay = (update_rule_ == LinearAttentionUpdateRule::Gated ||
                      update_rule_ == LinearAttentionUpdateRule::GatedDelta);
  bool needs_beta = (update_rule_ == LinearAttentionUpdateRule::Delta ||
                     update_rule_ == LinearAttentionUpdateRule::GatedDelta);
  ORT_RETURN_IF(needs_decay && decay == nullptr, "decay input required for gated/gated_delta update rules");
  ORT_RETURN_IF(needs_beta && beta == nullptr, "beta input required for delta/gated_delta update rules");
  bool has_decay = false;
  bool decay_broadcast_dk = false;
  if (needs_decay) {
    const auto& decay_shape = decay->Shape();
    ORT_RETURN_IF_NOT(decay_shape.NumDimensions() == 3 && decay_shape[0] == batch_size && decay_shape[1] == seq_length,
                      "decay must have shape (B, T, H_kv) or (B, T, H_kv * d_k) with the same B and T as query");
    ORT_RETURN_IF_NOT(decay_shape[2] == kv_num_heads_ || decay_shape[2] == kv_num_heads_ * head_dim_k,
                      "decay last dim must be H_kv or H_kv * d_k");
    has_decay = true;
    decay_broadcast_dk = decay_shape[2] == kv_num_heads_;
  }
  bool beta_broadcast = false;
  if (needs_beta) {
    const auto& beta_shape = beta->Shape();
    ORT_RETURN_IF_NOT(beta_shape.NumDimensions() == 3 && beta_shape[0] == batch_size && beta_shape[1] == seq_length,
                      "beta must have shape (B, T, H_kv) or (B, T, 1) with the same B and T as query");
    ORT_RETURN_IF_NOT(beta_shape[2] == kv_num_heads_ || beta_shape[2] == 1, "beta last dim must be H_kv or 1");
    beta_broadcast = beta_shape[2] != kv_num_heads_;
  }

  // Compute scale: 0.0 means derive from d_k
  float scale = scale_;
  if (scale == 0.0f) {
    scale = 1.0f / std::sqrt(static_cast<float>(head_dim_k));
  }

  // Allocate outputs — output is 3D packed, state is 4D
  // Output head count = max(q, kv), matching schema inference and the CPU/CUDA kernels:
  // standard GQA (q >= kv) emits one output per Q head, inverse GQA (q < kv) one per KV head.
  const int64_t out_num_heads = std::max(q_num_heads_, kv_num_heads_);
  TensorShapeVector output_shape({batch_size, seq_length, out_num_heads * head_dim_v});
  Tensor* output = context.Output(0, output_shape);

  TensorShapeVector state_shape({batch_size, kv_num_heads_, head_dim_k, head_dim_v});
  Tensor* present_state = context.Output(1, state_shape);

  constexpr uint32_t kMaxSupportedWorkgroupSize = 256;
  ORT_RETURN_IF_NOT(head_dim_k <= static_cast<int64_t>(kMaxSupportedWorkgroupSize),
                    "LinearAttention WebGPU kernel requires head_dim_k <= ",
                    kMaxSupportedWorkgroupSize,
                    ", got ",
                    head_dim_k);
  uint32_t workgroup_size = 1;
  while (workgroup_size < static_cast<uint32_t>(head_dim_k)) {
    workgroup_size *= 2;
  }
  // Cap at GPU limits
  workgroup_size = std::min(workgroup_size, kMaxSupportedWorkgroupSize);

  // Vectorization: when head_dim_v is divisible by 4, use vec4 to pack 4 dv values
  // per element. This replaces scalar TILE_V loops with native vec4 SIMD operations,
  // reduces shared memory access overhead, and enables coalesced memory reads/writes.
  // TODO: support components == 2 (vec2) for head_dim_v divisible by 2 but not 4.
  const int components = (head_dim_v % 4 == 0) ? 4 : 1;
  int tile_v = (components == 4) ? 1 : std::min(4, onnxruntime::narrow<int>(head_dim_v));

  // subgroup_min_size > 0 enables subgroup-based reduction; 0 falls back to barrier-tree.
  const auto& adapter = context.AdapterInfo();
  const int subgroup_min_size = context.HasFeature(wgpu::FeatureName::Subgroups)
                                    ? static_cast<int>(adapter.subgroupMinSize)
                                    : 0;
  const bool fixed_subgroup_32 = subgroup_min_size == 32 && adapter.subgroupMaxSize == 32;
  const bool request_subgroup_32 = subgroup_min_size > 0 && adapter.subgroupMinSize <= 32 &&
                                   adapter.subgroupMaxSize >= 32 &&
                                   context.HasFeature(wgpu::FeatureName::SubgroupSizeControl);

  // The small tile improved throughput on RTX 5080, Radeon RX 9070 XT, and the
  // Intel iGPU with 8-32 lane subgroups. Arc adapters with a 16-lane minimum
  // (such as Arc 140V) retain the larger generic tile.
  const bool prefer_subgroup_prefill = (adapter.adapterType == wgpu::AdapterType::DiscreteGPU &&
                                        subgroup_min_size == 32) ||
                                       (subgroup_min_size == 8 && adapter.subgroupMaxSize == 32);
  const bool can_use_subgroup_prefill = prefer_subgroup_prefill && (fixed_subgroup_32 || request_subgroup_32);
  // The shared-memory path improved 128x128 prefill on Adreno X1-85 (64-128 lanes).
  const bool prefer_shared_prefill = subgroup_min_size == 64 && adapter.subgroupMaxSize == 128 &&
                                     head_dim_k == 128 && head_dim_v == 128;
  // Derive B*T*H_kv from the validated V shape. Keep the temporary in one
  // storage binding so preparation cannot add a binding to the recurrence.
  const uint64_t prepare_items = static_cast<uint64_t>(v_shape.Size() / head_dim_v);
  const auto& limits = context.DeviceLimits();
  constexpr uint64_t kPreparedBytesPerItem = 2 * sizeof(float);
  const uint64_t max_prepare_items = std::min<uint64_t>(
      std::numeric_limits<uint32_t>::max(),
      std::min(limits.maxBufferSize, limits.maxStorageBufferBindingSize) / kPreparedBytesPerItem);
  // The 512-wide RTX 5080 probe regressed even with a larger prepared tile.
  constexpr int64_t kMaxPreparedValueWidth = 256;
  const bool use_prefill_shader = (can_use_subgroup_prefill || prefer_shared_prefill) &&
                                  update_rule_ == LinearAttentionUpdateRule::GatedDelta &&
                                  prepare_items > 0 && prepare_items <= max_prepare_items &&
                                  head_dim_k % 32 == 0 && head_dim_v % 4 == 0 && head_dim_v <= kMaxPreparedValueWidth &&
                                  seq_length >= 16 && q_num_heads_ <= kv_num_heads_ && decay_broadcast_dk;
  const bool prefill_subgroups = use_prefill_shader && can_use_subgroup_prefill;
  const bool prefill_subgroup_id = prefill_subgroups &&
                                   context.HasWGSLLanguageFeature(wgpu::WGSLLanguageFeatureName::SubgroupId);
  if (use_prefill_shader) {
    workgroup_size = static_cast<uint32_t>(head_dim_k);
  }
  // A larger generic tile improves reuse for long sequences.
  if (!use_prefill_shader && subgroup_min_size > 0 && seq_length >= 16 && head_dim_v / components >= tile_v * 4) {
    tile_v *= 4;
  }
  // Clamp to workgroup_size since the shader assigns one thread per tile_v
  // column (threads with dk_idx >= TILE_V are idle for output/state writes).
  tile_v = std::min(tile_v, static_cast<int>(workgroup_size));
  // The prepared prefill shader's subgroup alternating-bank indexing assumes TILE_V == 1.
  ORT_ENFORCE(!use_prefill_shader || tile_v == 1, "Prepared LinearAttention prefill requires tile_v == 1");

  const int head_dim_v_vectorized = onnxruntime::narrow<int>(head_dim_v) / components;
  const int num_dv_tiles = (head_dim_v_vectorized + tile_v - 1) / tile_v;
  const uint32_t num_workgroups = onnxruntime::narrow<uint32_t>(batch_size * kv_num_heads_ * num_dv_tiles);

  bool has_initial_state = past_state != nullptr;
  bool initial_state_in_present_state = has_initial_state && past_state->DataRaw() == present_state->DataRaw();
  bool has_beta = needs_beta;

  Tensor prepared;
  if (use_prefill_shader) {
    const auto prepare_workgroups = static_cast<uint32_t>(prepare_items);
    prepared = context.CreateGPUTensor(DataTypeImpl::GetType<float>(),
                                       TensorShape({batch_size, seq_length, kv_num_heads_ * 2}));
    constexpr int prepare_components = 4;
    LinearAttentionPrepareProgram prepare{static_cast<uint32_t>(head_dim_k), prefill_subgroups};
    prepare.AddInputs({{query, ProgramTensorMetadataDependency::TypeAndRank, prepare_components},
                       {key, ProgramTensorMetadataDependency::TypeAndRank, prepare_components},
                       {decay, ProgramTensorMetadataDependency::TypeAndRank}})
        .AddOutput({&prepared, ProgramTensorMetadataDependency::TypeAndRank, 2})
        .CacheHint(head_dim_k, prefill_subgroups)
        .SetWorkgroupSize(32)
        .SetUseSubgroupId(prefill_subgroup_id)
        .SetDispatchGroupSize(prepare_workgroups)
        .AddUniformVariables({{prepare_workgroups},
                              {static_cast<uint32_t>(kv_num_heads_)},
                              {static_cast<uint32_t>(q_num_heads_)},
                              {static_cast<uint32_t>(n_k_heads)},
                              {static_cast<uint32_t>(kv_per_k_head)}});
    if (prefill_subgroups && !fixed_subgroup_32) {
      prepare.SetSubgroupSize(32);
    }
    ORT_RETURN_IF_ERROR(context.RunProgram(prepare));
  }

  const int program_subgroup_min_size = use_prefill_shader ? (prefill_subgroups ? 32 : 0) : subgroup_min_size;
  LinearAttentionProgram program{update_rule_, has_initial_state, initial_state_in_present_state,
                                 has_decay, has_beta, decay_broadcast_dk, beta_broadcast, tile_v, components,
                                 program_subgroup_min_size, use_prefill_shader};

  if (prefill_subgroups && !fixed_subgroup_32) {
    program.SetSubgroupSize(32);
  }
  program.AddInputs({{query, ProgramTensorMetadataDependency::TypeAndRank},
                     {key, ProgramTensorMetadataDependency::TypeAndRank},
                     {value, ProgramTensorMetadataDependency::TypeAndRank, components}});
  if (has_initial_state && !initial_state_in_present_state) {
    program.AddInput({past_state, ProgramTensorMetadataDependency::TypeAndRank, components});
  }
  if (use_prefill_shader) {
    program.AddInput({&prepared, ProgramTensorMetadataDependency::TypeAndRank, 2});
  } else if (has_decay) {
    program.AddInput({decay, ProgramTensorMetadataDependency::TypeAndRank});
  }
  if (has_beta) {
    program.AddInput({beta, ProgramTensorMetadataDependency::TypeAndRank});
  }

  program.AddOutputs({{output, ProgramTensorMetadataDependency::TypeAndRank, components},
                      {present_state, ProgramTensorMetadataDependency::TypeAndRank, components}});

  program.SetUseSubgroupId(prefill_subgroup_id)
      .SetDispatchGroupSize(num_workgroups)
      .SetWorkgroupSize(workgroup_size)
      .CacheHint(std::to_string(static_cast<int>(update_rule_)),
                 has_initial_state, initial_state_in_present_state, has_decay, has_beta,
                 decay_broadcast_dk, beta_broadcast, tile_v, components, program_subgroup_min_size, use_prefill_shader)
      .AddUniformVariables({{static_cast<uint32_t>(batch_size)},
                            {static_cast<uint32_t>(kv_num_heads_)},
                            {static_cast<uint32_t>(seq_length)},
                            {static_cast<uint32_t>(head_dim_k)},
                            {static_cast<uint32_t>(head_dim_v_vectorized)},
                            {scale},
                            {static_cast<uint32_t>(num_dv_tiles)},
                            {static_cast<uint32_t>(heads_per_group)},
                            {static_cast<uint32_t>(kv_per_k_head)},
                            {static_cast<uint32_t>(q_num_heads_)},
                            {static_cast<uint32_t>(n_k_heads)}});

  return context.RunProgram(program);
}

}  // namespace webgpu
}  // namespace contrib
}  // namespace onnxruntime
