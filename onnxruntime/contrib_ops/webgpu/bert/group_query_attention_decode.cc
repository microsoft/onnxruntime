// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "contrib_ops/webgpu/bert/flash_attention.h"

#include <algorithm>
#include <cmath>
#include <limits>

#include "core/common/narrow.h"
#include "core/providers/webgpu/webgpu_utils.h"

namespace onnxruntime::contrib::webgpu {
namespace {

// The shader maps its 8x8 workgroup onto exactly one token tile.
static_assert(kAttentionDecodeTile == 64);

class GqaDecodeProgram final : public Program<GqaDecodeProgram> {
 public:
  GqaDecodeProgram(uint32_t head_vec, uint32_t bits, bool direct, bool bias, bool sink, bool softcap,
                   bool device_length, bool bounded_fp16, bool swizzle_heads)
      : Program{"GroupQueryAttentionDecode"}, head_vec_{head_vec}, bits_{bits}, direct_{direct}, bias_{bias}, sink_{sink}, softcap_{softcap}, device_length_{device_length}, bounded_fp16_{bounded_fp16}, swizzle_heads_{swizzle_heads} {}

  WEBGPU_PROGRAM_DEFINE_UNIFORM_VARIABLES({"capacity", ProgramUniformVariableDataType::Uint32},
                                          {"length_limit", ProgramUniformVariableDataType::Uint32},
                                          {"batch_heads", ProgramUniformVariableDataType::Uint32},
                                          {"num_heads", ProgramUniformVariableDataType::Uint32},
                                          {"n_reps", ProgramUniformVariableDataType::Uint32},
                                          {"tile_stride", ProgramUniformVariableDataType::Uint32},
                                          {"window", ProgramUniformVariableDataType::Uint32},
                                          {"alpha", ProgramUniformVariableDataType::Float32},
                                          {"softcap", ProgramUniformVariableDataType::Float32},
                                          {"bias_batches", ProgramUniformVariableDataType::Uint32},
                                          {"bias_heads", ProgramUniformVariableDataType::Uint32},
                                          {"bias_stride", ProgramUniformVariableDataType::Uint32});

  Status GenerateShaderCode(ShaderHelper& shader) const override {
    const auto& q = shader.AddInput("q", ShaderUsage::UseValueTypeAlias | ShaderUsage::UseElementTypeAlias);
    const auto& key = shader.AddInput("key", ShaderUsage::None);
    const auto& value = shader.AddInput("value", ShaderUsage::None);
    const auto& seqlens = shader.AddInput("seqlens", ShaderUsage::None);
    const auto* total = device_length_ ? &shader.AddInput("total", ShaderUsage::None) : nullptr;
    const auto* bias = bias_ ? &shader.AddInput("bias", ShaderUsage::None) : nullptr;
    const auto* sink = sink_ ? &shader.AddInput("sink", ShaderUsage::None) : nullptr;
    const auto& output = shader.AddOutput("output", ShaderUsage::UseValueTypeAlias);
    return WGSL_TEMPLATE_APPLY(shader, "bert/group_query_attention_decode.wgsl.template",
                               WGSL_TEMPLATE_PARAMETER(bit_width, bits_),
                               WGSL_TEMPLATE_PARAMETER(bounded_fp16, bounded_fp16_),
                               WGSL_TEMPLATE_PARAMETER(device_length, device_length_),
                               WGSL_TEMPLATE_PARAMETER(direct_output, direct_),
                               WGSL_TEMPLATE_PARAMETER(has_bias, bias_),
                               WGSL_TEMPLATE_PARAMETER(has_sink, sink_),
                               WGSL_TEMPLATE_PARAMETER(has_softcap, softcap_),
                               WGSL_TEMPLATE_PARAMETER(head_vec, head_vec_),
                               WGSL_TEMPLATE_PARAMETER(swizzle_heads, swizzle_heads_),
                               WGSL_TEMPLATE_PARAMETER(tile_size, kAttentionDecodeTile),
                               WGSL_TEMPLATE_OPTIONAL_VARIABLE(bias, bias),
                               WGSL_TEMPLATE_VARIABLE(key, key),
                               WGSL_TEMPLATE_VARIABLE(output, output),
                               WGSL_TEMPLATE_VARIABLE(q, q),
                               WGSL_TEMPLATE_VARIABLE(seqlens, seqlens),
                               WGSL_TEMPLATE_OPTIONAL_VARIABLE(sink, sink),
                               WGSL_TEMPLATE_OPTIONAL_VARIABLE(total, total),
                               WGSL_TEMPLATE_VARIABLE(value, value));
  }

 private:
  uint32_t head_vec_, bits_;
  bool direct_, bias_, sink_, softcap_, device_length_, bounded_fp16_, swizzle_heads_;
};

class GqaDecodeMergeProgram final : public Program<GqaDecodeMergeProgram> {
 public:
  GqaDecodeMergeProgram(uint32_t head_vec, bool sink, bool indirect, bool hadamard)
      : Program{"GroupQueryAttentionDecodeMerge"}, head_vec_{head_vec}, sink_{sink}, indirect_{indirect}, hadamard_{hadamard} {}

  WEBGPU_PROGRAM_DEFINE_UNIFORM_VARIABLES({"length_limit", ProgramUniformVariableDataType::Uint32},
                                          {"batch_heads", ProgramUniformVariableDataType::Uint32},
                                          {"num_heads", ProgramUniformVariableDataType::Uint32},
                                          {"tile_stride", ProgramUniformVariableDataType::Uint32},
                                          {"window", ProgramUniformVariableDataType::Uint32});

  Status GenerateShaderCode(ShaderHelper& shader) const override {
    const auto& partial = shader.AddInput("partial", ShaderUsage::None);
    const auto& seqlens = shader.AddInput("seqlens", ShaderUsage::None);
    const auto* total = indirect_ ? &shader.AddInput("total", ShaderUsage::None) : nullptr;
    const auto* sink = sink_ ? &shader.AddInput("sink", ShaderUsage::None) : nullptr;
    const auto& output = shader.AddOutput("output", ShaderUsage::UseValueTypeAlias);
    return WGSL_TEMPLATE_APPLY(shader, "bert/group_query_attention_merge.wgsl.template",
                               WGSL_TEMPLATE_PARAMETER(hadamard, hadamard_),
                               WGSL_TEMPLATE_PARAMETER(has_sink, sink_),
                               WGSL_TEMPLATE_PARAMETER(head_vec, head_vec_),
                               WGSL_TEMPLATE_PARAMETER(indirect, indirect_),
                               WGSL_TEMPLATE_PARAMETER(tile_size, kAttentionDecodeTile),
                               WGSL_TEMPLATE_VARIABLE(output, output),
                               WGSL_TEMPLATE_VARIABLE(partial, partial),
                               WGSL_TEMPLATE_VARIABLE(seqlens, seqlens),
                               WGSL_TEMPLATE_OPTIONAL_VARIABLE(sink, sink),
                               WGSL_TEMPLATE_OPTIONAL_VARIABLE(total, total));
  }

 private:
  uint32_t head_vec_;
  bool sink_, indirect_, hadamard_;
};

}  // namespace

bool GroupQueryAttentionDecodeFitsBufferLimit(uint64_t batch_size, uint64_t num_heads, uint64_t head_size,
                                              uint64_t capacity, uint64_t total_sequence_length,
                                              int local_window_size, bool device_length, uint64_t max_buffer_size) {
  if (batch_size == 0 || num_heads == 0 || head_size == 0 || head_size > 256 || head_size % 4 != 0) {
    return false;
  }
  if (batch_size > std::numeric_limits<uint32_t>::max() / num_heads) {
    return false;
  }
  const uint64_t max_length = device_length ? capacity : std::min(capacity, total_sequence_length);
  const uint64_t window = local_window_size > 0 ? static_cast<uint64_t>(local_window_size) : 0u;
  const bool direct = max_length <= kAttentionDecodeTile || (window != 0 && window <= kAttentionDecodeTile);
  if (direct) {
    return true;
  }
  const uint64_t batch_heads = batch_size * num_heads;
  const uint64_t tiles = (max_length + kAttentionDecodeTile - 1u) / kAttentionDecodeTile;
  const uint64_t bytes_per_tile = (head_size / 4u + 1u) * 4u * sizeof(float);
  const uint64_t max_bh_tiles = max_buffer_size / bytes_per_tile;
  return tiles > 0 &&
         batch_heads <= max_bh_tiles / tiles &&
         batch_heads <= std::numeric_limits<uint32_t>::max() / tiles;
}

bool GroupQueryAttentionDecodeFitsBindingBudget(uint64_t q_bytes, uint64_t key_bytes, uint64_t value_bytes,
                                                uint64_t seqlens_bytes, uint64_t total_bytes, uint64_t bias_bytes,
                                                uint64_t sink_bytes, uint64_t output_bytes, uint64_t partial_bytes,
                                                bool direct, bool device_length, bool has_bias, bool has_sink,
                                                uint64_t max_binding_size, uint32_t max_storage_buffers) {
  if (max_binding_size == 0 || max_storage_buffers == 0) {
    return false;
  }
  auto segs = [max_binding_size](uint64_t bytes) -> uint64_t {
    return GetStorageBufferSegmentCount(bytes, max_binding_size);
  };
  const uint64_t decode_bindings = segs(q_bytes) + segs(key_bytes) + segs(value_bytes) + segs(seqlens_bytes) +
                                   (device_length ? segs(total_bytes) : 0u) +
                                   (has_bias ? segs(bias_bytes) : 0u) +
                                   (direct && has_sink ? segs(sink_bytes) : 0u) +
                                   segs(direct ? output_bytes : partial_bytes);
  if (decode_bindings > max_storage_buffers) {
    return false;
  }
  if (!direct) {
    const uint64_t merge_bindings = segs(partial_bytes) + segs(seqlens_bytes) +
                                    (device_length ? segs(total_bytes) : 0u) +
                                    (has_sink ? segs(sink_bytes) : 0u) +
                                    segs(output_bytes);
    if (merge_bindings > max_storage_buffers) {
      return false;
    }
  }
  return true;
}

bool CanApplyGroupQueryAttentionDecode(const WebgpuAttentionParameters& p,
                                       const onnxruntime::webgpu::ComputeContext& context,
                                       bool use_paged_kv_cache, uint32_t capacity, const Tensor* q,
                                       const Tensor* key, const Tensor* value, const Tensor* bias,
                                       const Tensor* seqlens_k, const Tensor* seqlens_q, const Tensor* sink,
                                       const Tensor* total, const Tensor* indirect_buffer, const Tensor* output,
                                       int local_window_size) {
  if (use_paged_kv_cache || !p.is_gqa_ || p.sequence_length_ != 1 || p.head_size_ <= 0 || p.head_size_ > 256 ||
      p.head_size_ % 4 != 0 || q == nullptr || key == nullptr || value == nullptr || output == nullptr ||
      seqlens_k == nullptr || seqlens_q != nullptr || p.batch_size_ <= 0 || p.num_heads_ <= 0 ||
      p.total_sequence_length_ < 0) {
    return false;
  }
  const bool device_length = indirect_buffer != nullptr;
  if (device_length && total == nullptr) {
    return false;
  }
  const uint32_t bits = context.KvCacheQuantizationBits();
  const uint32_t head_vec = static_cast<uint32_t>(p.head_size_ / 4);
  if (bits == 4u && (head_vec & (head_vec - 1u)) != 0u) {
    return false;
  }
  const uint64_t max_length =
      device_length ? static_cast<uint64_t>(capacity)
                    : std::min<uint64_t>(capacity, static_cast<uint64_t>(p.total_sequence_length_));
  const uint64_t window = local_window_size > 0 ? static_cast<uint64_t>(local_window_size) : 0u;
  const bool direct = max_length <= kAttentionDecodeTile || (window != 0 && window <= kAttentionDecodeTile);
  // On NVIDIA D3D12, FlashAttentionDecodeQKV's 128-thread tile_size_k_vec=32 layout matches D=128
  // with higher occupancy and FP16 partials until longer contexts (c >= 8192) make sibling-head KV
  // reuse dominate. Keep direct single-tile, Q4 (folded Hadamard), and Vulkan on GqaDecodeProgram.
  const auto& adapter_info = context.AdapterInfo();
  const bool is_nvidia_d3d12 = adapter_info.vendor == std::string_view{"nvidia"} &&
                               adapter_info.backendType == wgpu::BackendType::D3D12;
  const auto& limits = context.DeviceLimits();
  // Captured legacy decode needs eight storage bindings before bias or variable-query inputs.
  if (is_nvidia_d3d12 && !direct && bits != 4u && p.head_size_ == 128 && max_length < 8192u &&
      (!device_length || limits.maxStorageBuffersPerShaderStage >= 8u)) {
    return false;
  }
  if (!GroupQueryAttentionDecodeFitsBufferLimit(
          static_cast<uint64_t>(p.batch_size_), static_cast<uint64_t>(p.num_heads_),
          static_cast<uint64_t>(p.head_size_), capacity, static_cast<uint64_t>(p.total_sequence_length_),
          local_window_size, device_length, limits.maxBufferSize)) {
    return false;
  }
  const uint64_t batch_heads = static_cast<uint64_t>(p.batch_size_) * static_cast<uint64_t>(p.num_heads_);
  const uint64_t tiles = direct ? 1u : (max_length + kAttentionDecodeTile - 1u) / kAttentionDecodeTile;
  const uint64_t partial_bytes = direct ? 0u : batch_heads * tiles * (static_cast<uint64_t>(head_vec) + 1u) * 4u * sizeof(float);
  return GroupQueryAttentionDecodeFitsBindingBudget(
      q->SizeInBytes(), key->SizeInBytes(), value->SizeInBytes(), seqlens_k->SizeInBytes(),
      total != nullptr ? total->SizeInBytes() : 0u, bias != nullptr ? bias->SizeInBytes() : 0u,
      sink != nullptr ? sink->SizeInBytes() : 0u, output->SizeInBytes(), partial_bytes, direct,
      device_length, bias != nullptr, sink != nullptr, limits.maxStorageBufferBindingSize,
      limits.maxStorageBuffersPerShaderStage);
}

Status ApplyGroupQueryAttentionDecode(onnxruntime::webgpu::ComputeContext& context, const WebgpuAttentionParameters& p,
                                      const Tensor* q, const Tensor* key, const Tensor* value, const Tensor* bias,
                                      const Tensor* seqlens, const Tensor* sink, const Tensor* total,
                                      Tensor* indirect_buffer, Tensor* output, int local_window_size) {
  const uint32_t capacity = narrow<uint32_t>(key->Shape()[2]);
  // Captured graphs must allow the live length to grow without changing the scratch layout.
  const bool device_length = indirect_buffer != nullptr;
  const uint32_t max_length = device_length ? capacity : std::min(capacity, narrow<uint32_t>(p.total_sequence_length_));
  const uint32_t window = static_cast<uint32_t>(std::max(0, local_window_size));
  const bool direct = max_length <= kAttentionDecodeTile || (window != 0 && window <= kAttentionDecodeTile);
  const uint32_t tiles = direct ? 1u : CeilDiv(max_length, kAttentionDecodeTile);
  const uint32_t num_heads = narrow<uint32_t>(p.num_heads_);
  const uint32_t batch_heads = narrow<uint32_t>(static_cast<int64_t>(p.batch_size_) * p.num_heads_);
  ORT_ENFORCE(p.head_size_ > 0 && p.head_size_ % 4 == 0,
              "GroupQueryAttentionDecode requires positive head_size divisible by 4, got ", p.head_size_);
  const uint32_t head_vec = narrow<uint32_t>(p.head_size_ / 4);
  const uint32_t bits = context.KvCacheQuantizationBits();
  ORT_ENFORCE(head_vec >= 1u && head_vec <= kAttentionDecodeTile,
              "GroupQueryAttentionDecode requires head_vec in [1, ", kAttentionDecodeTile, "], got ", head_vec);
  ORT_ENFORCE(bits != 4 || (head_vec & (head_vec - 1u)) == 0u,
              "GroupQueryAttentionDecode Q4 requires power-of-two head_vec, got ", head_vec);
  const bool has_sink = sink != nullptr;
  const bool has_bias = bias != nullptr;
  const bool has_softcap = p.softcap_ > 0;
  const float alpha = p.scale_ == 0 ? 1.0f / std::sqrt(static_cast<float>(p.head_size_)) : p.scale_;
  // With the default or unit scale, even a full FP16 head dotted with unpacked Q8 codes fits in FP32.
  const bool bounded_fp16 = q->IsDataType<MLFloat16>() && (p.scale_ == 0.0f || p.scale_ == 1.0f);
  // Keep contiguous KV streaming for batched decode; sibling-head grouping favors single requests.
  const bool swizzle_heads = !direct && p.batch_size_ == 1 && p.n_reps > 1;
  Tensor partial;
  if (!direct) {
    // Each tile carries (maximum, denominator) and a locally normalized FP32 value vector.
    partial = context.CreateGPUTensor(DataTypeImpl::GetType<float>(), TensorShape{batch_heads, tiles, head_vec + 1u, 4});
  }
  const auto& limits = context.DeviceLimits();
  // A capacity-sized grid can still read live lengths when the indirect buffer would exceed the binding budget.
  const bool indirect = !direct && device_length && limits.maxStorageBuffersPerShaderStage > 1u &&
                        GroupQueryAttentionDecodeFitsBindingBudget(
                            q->SizeInBytes(), key->SizeInBytes(), value->SizeInBytes(), seqlens->SizeInBytes(),
                            total->SizeInBytes(), has_bias ? bias->SizeInBytes() : 0u,
                            has_sink ? sink->SizeInBytes() : 0u, output->SizeInBytes(), partial.SizeInBytes(),
                            direct, device_length, has_bias, has_sink, limits.maxStorageBufferBindingSize,
                            limits.maxStorageBuffersPerShaderStage - 1u);
  if (indirect && p.kv_sequence_length_ == 0) {
    // Shared KV skips the cache copy that normally writes the dispatch grid.
    ORT_RETURN_IF_ERROR(PrepareFlashAttentionIndirectDispatch(
        context, *total, *indirect_buffer, capacity, num_heads, narrow<uint32_t>(p.batch_size_), /*num_q_tiles=*/1u));
  }

  constexpr auto type = ProgramTensorMetadataDependency::Type;
  GqaDecodeProgram decode(head_vec, bits, direct, has_bias, direct && has_sink, has_softcap, device_length,
                          bounded_fp16, swizzle_heads);
  const int components = bits == 0 ? 4 : 1;
  decode.AddInputs({{q, type, 4}, {key, type, components}, {value, type, components}, {seqlens, type}});
  if (device_length) {
    decode.AddInput({total, type});
  }
  if (has_bias) {
    decode.AddInput({bias, type});
  }
  if (direct && has_sink) {
    decode.AddInput({sink, type});
  }
  if (indirect) {
    decode.SetIndirectDispatchTensor(indirect_buffer);
  } else {
    decode.SetDispatchGroupSize(narrow<uint32_t>(static_cast<uint64_t>(batch_heads) * tiles));
  }
  decode.AddOutput({direct ? output : &partial, type, 4});
  decode.SetWorkgroupSize(kAttentionDecodeTile)
      .CacheHint(head_vec, bits, direct, has_bias, direct && has_sink, has_softcap, device_length, bounded_fp16, swizzle_heads)
      .AddUniformVariables({capacity, max_length, batch_heads, num_heads, narrow<uint32_t>(p.n_reps), tiles, window, alpha,
                            p.softcap_, has_bias ? narrow<uint32_t>(bias->Shape()[0]) : 1u,
                            has_bias ? narrow<uint32_t>(bias->Shape()[1]) : 1u,
                            has_bias ? narrow<uint32_t>(bias->Shape()[3]) : 0u});
  ORT_RETURN_IF_ERROR(context.RunProgram(decode));
  if (direct) {
    return Status::OK();
  }

  GqaDecodeMergeProgram merge(head_vec, has_sink, device_length, bits == 4);
  merge.AddInputs({{&partial, type, 4}, {seqlens, type}});
  if (device_length) {
    merge.AddInput({total, type});
  }
  if (has_sink) {
    merge.AddInput({sink, type});
  }
  merge.AddOutput({output, type, 4});
  merge.SetWorkgroupSize(kAttentionDecodeTile)
      .SetDispatchGroupSize(batch_heads)
      .CacheHint(head_vec, has_sink, indirect, bits == 4)
      .AddUniformVariables({max_length, batch_heads, num_heads, tiles, window});
  return context.RunProgram(merge);
}

}  // namespace onnxruntime::contrib::webgpu
