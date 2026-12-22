// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <optional>

#include "contrib_ops/webgpu/bert/attention_common.h"
#include "core/providers/webgpu/compute_context.h"
#include "core/providers/webgpu/math/subgroup_matrix_config.h"
#include "core/providers/webgpu/program.h"
#include "core/providers/webgpu/shader_helper.h"
#include "core/providers/webgpu/webgpu_kernel.h"

namespace onnxruntime {
namespace contrib {
namespace webgpu {

using namespace onnxruntime::webgpu;

// Token tile shared by the split decode shaders and the cache writers that size their indirect grid.
inline constexpr uint32_t kAttentionDecodeTile = 64;

class SplitPackedQKVWithRotaryEmbeddingAndCopyKVProgram final : public Program<SplitPackedQKVWithRotaryEmbeddingAndCopyKVProgram> {
 public:
  SplitPackedQKVWithRotaryEmbeddingAndCopyKVProgram(bool interleaved, bool prepare_indirect_dispatch, uint32_t multi_rotary_cache_concat_offset)
      : Program{"SplitPackedQKVWithRotaryEmbeddingAndCopyKV"},
        interleaved_(interleaved),
        prepare_indirect_dispatch_(prepare_indirect_dispatch),
        multi_rotary_cache_concat_offset_(multi_rotary_cache_concat_offset) {}

  Status GenerateShaderCode(ShaderHelper& sh) const override;

  WEBGPU_PROGRAM_DEFINE_UNIFORM_VARIABLES(
      {"sequence_length", ProgramUniformVariableDataType::Uint32},
      {"hidden_size", ProgramUniformVariableDataType::Uint32},
      {"kv_hidden_size", ProgramUniformVariableDataType::Uint32},
      {"num_heads", ProgramUniformVariableDataType::Uint32},
      {"kv_num_heads", ProgramUniformVariableDataType::Uint32},
      {"head_size", ProgramUniformVariableDataType::Uint32},
      {"half_rotary_dim", ProgramUniformVariableDataType::Uint32},
      {"present_sequence_length", ProgramUniformVariableDataType::Uint32},
      {"tile_size", ProgramUniformVariableDataType::Uint32},
      {"dispatch_size", ProgramUniformVariableDataType::Uint32},
      {"batch_size", ProgramUniformVariableDataType::Uint32},
      {"num_q_tiles", ProgramUniformVariableDataType::Uint32},
      {"total_sequence_length", ProgramUniformVariableDataType::Uint32});

 private:
  const bool interleaved_;
  const bool prepare_indirect_dispatch_;
  const uint32_t multi_rotary_cache_concat_offset_;
};

class CopyKVCacheProgram final : public Program<CopyKVCacheProgram> {
 public:
  CopyKVCacheProgram(const std::string& kernel_name, bool has_past, bool kv_BNSH, bool past_present_share_buffer,
                     bool prepare_indirect_dispatch = false, bool use_seqlen_k = false)
      : Program{kernel_name}, has_past_(has_past), kv_BNSH_(kv_BNSH), past_present_share_buffer_(past_present_share_buffer), prepare_indirect_dispatch_(prepare_indirect_dispatch), use_seqlen_k_(use_seqlen_k) {
  }

  Status GenerateShaderCode(ShaderHelper& sh) const override;

  WEBGPU_PROGRAM_DEFINE_UNIFORM_VARIABLES({"copy_size", ProgramUniformVariableDataType::Uint32},
                                          {"total_sequence_length", ProgramUniformVariableDataType::Uint32},
                                          {"kv_sequence_length", ProgramUniformVariableDataType::Uint32},
                                          {"present_sequence_length", ProgramUniformVariableDataType::Uint32},
                                          {"tile_size", ProgramUniformVariableDataType::Uint32},
                                          {"num_heads", ProgramUniformVariableDataType::Uint32},
                                          {"batch_size", ProgramUniformVariableDataType::Uint32},
                                          {"num_q_tiles", ProgramUniformVariableDataType::Uint32});

 private:
  bool has_past_;
  bool kv_BNSH_;
  bool past_present_share_buffer_;
  bool prepare_indirect_dispatch_;
  bool use_seqlen_k_;
};

class PrepareIndirectDispatchProgram final : public Program<PrepareIndirectDispatchProgram> {
 public:
  PrepareIndirectDispatchProgram()
      : Program{"PrepareIndirectDispatch"} {}

  Status GenerateShaderCode(ShaderHelper& sh) const override;

  WEBGPU_PROGRAM_DEFINE_UNIFORM_VARIABLES(
      {"tile_size", ProgramUniformVariableDataType::Uint32},
      {"num_heads", ProgramUniformVariableDataType::Uint32},
      {"num_q_tiles", ProgramUniformVariableDataType::Uint32},
      {"batch_size", ProgramUniformVariableDataType::Uint32},
      {"present_sequence_length", ProgramUniformVariableDataType::Uint32});
};

class FlashAttentionProgram final : public Program<FlashAttentionProgram> {
 public:
  FlashAttentionProgram(const std::string& kernel_name,
                        bool has_attention_bias,
                        bool is_qualcomm,
                        bool is_fp16,
                        int qkv_head_size,
                        int qkv_num_heads,
                        bool is_unidirectional,
                        bool is_nvidia,
                        bool is_apple,
                        bool can_shuffle,
                        bool q_BNSH,
                        bool use_seqlen_k = false,
                        bool has_head_sink = false,
                        bool has_local_window = false,
                        uint32_t kv_cache_quantization_bits = 0,
                        int compressed_head_size_u32 = 0,
                        bool use_seqlens_q = false,
                        bool has_softcap = false);

  Status GenerateShaderCode(ShaderHelper& sh) const override;

  int max_k_step() const { return max_k_step_; }

  WEBGPU_PROGRAM_DEFINE_UNIFORM_VARIABLES({"new_sequence_length", ProgramUniformVariableDataType::Uint32},
                                          {"total_sequence_length", ProgramUniformVariableDataType::Uint32},
                                          {"present_sequence_length", ProgramUniformVariableDataType::Uint32},
                                          {"batch_size", ProgramUniformVariableDataType::Uint32},
                                          {"n_reps", ProgramUniformVariableDataType::Uint32},
                                          {"alpha", ProgramUniformVariableDataType::Float32},
                                          {"num_seq_tile", ProgramUniformVariableDataType::Uint32},
                                          {"attn_bias_dim0", ProgramUniformVariableDataType::Uint32},
                                          {"attn_bias_dim1", ProgramUniformVariableDataType::Uint32},
                                          {"attn_bias_dim3", ProgramUniformVariableDataType::Uint32},
                                          {"local_window_size", ProgramUniformVariableDataType::Uint32},
                                          {"softcap", ProgramUniformVariableDataType::Float32});

 private:
  bool has_attention_bias_;
  bool is_qualcomm_;
  bool is_fp16_;
  int qkv_head_size_;
  int qkv_num_heads_;
  bool is_unidirectional_;
  bool is_nvidia_;
  bool use_shm_path_;
  bool q_BNSH_;
  bool use_seqlen_k_;
  bool has_head_sink_;
  bool has_local_window_;
  bool has_softcap_;
  int max_k_step_;
  bool kv_cache_quantization_;
  uint32_t kv_cache_quantization_bits_;
  int compressed_head_size_u32_;
  // Per-batch new-Q-length path (LEFT-aligned Q). When set, the shader reads
  // seqlens_q[b] and computes past_sequence_length_b = total_kv_b - q_len_b.
  // When unset (default), callers keep the uniform-q_len clamp path unchanged.
  bool use_seqlens_q_;
};

// Dedicated single-kernel prefill program for PagedAttention. It mirrors the
// dense FlashAttentionProgram workgroup algorithm but reads K/V tiles through
// block_table instead of materializing dense K/V scratch tensors.
class FlashAttentionPagedPrefillProgram final : public Program<FlashAttentionPagedPrefillProgram> {
 public:
  FlashAttentionPagedPrefillProgram(bool is_fp16,
                                    int qkv_head_size,
                                    int qkv_num_heads,
                                    bool is_unidirectional,
                                    bool q_varlen,
                                    uint32_t threads_per_row,
                                    bool split_k,
                                    bool output_f32,
                                    bool short_v_loop)
      : Program{"FlashAttentionPagedPrefill"},
        qkv_head_size_(qkv_head_size),
        qkv_num_heads_(qkv_num_heads),
        is_unidirectional_(is_unidirectional),
        q_varlen_(q_varlen),
        threads_per_row_(threads_per_row),
        split_k_(split_k),
        output_f32_(output_f32),
        short_v_loop_(short_v_loop) {
    // The shader is shared-memory only (no subgroup intrinsics). max_k_step
    // falls out of the workgroup shm budget: k_tile + v_tile = 2 *
    // element_size * head_size * max_k_step bytes.
    max_k_step_ = MaxKStep(is_fp16, qkv_head_size);
  }

  static int MaxKStep(bool is_fp16, int qkv_head_size) {
    const int element_size = is_fp16 ? 2 : 4;
    constexpr int kMinWorkgroupStorageBudgetBytes = 16384;
    const int max_k_from_shm = kMinWorkgroupStorageBudgetBytes / (2 * element_size * qkv_head_size);
    return max_k_from_shm >= 32 ? 32 : 16;
  }

  // Workgroup storage in bytes when lanes share Q rows: the K and V tiles and one QK score per lane and key.
  static uint32_t SharedRowStorage(bool is_fp16, int qkv_head_size, uint32_t lanes) {
    const uint32_t max_k_step = static_cast<uint32_t>(MaxKStep(is_fp16, qkv_head_size));
    return max_k_step * (2u * static_cast<uint32_t>(qkv_head_size) * (is_fp16 ? 2u : 4u) + lanes * 4u);
  }

  Status GenerateShaderCode(ShaderHelper& sh) const override;

  int max_k_step() const { return max_k_step_; }

  WEBGPU_PROGRAM_DEFINE_UNIFORM_VARIABLES({"new_sequence_length", ProgramUniformVariableDataType::Uint32},
                                          {"total_sequence_length", ProgramUniformVariableDataType::Uint32},
                                          {"batch_size", ProgramUniformVariableDataType::Uint32},
                                          {"n_reps", ProgramUniformVariableDataType::Uint32},
                                          {"alpha", ProgramUniformVariableDataType::Float32},
                                          {"num_seq_tile", ProgramUniformVariableDataType::Uint32},
                                          {"block_size", ProgramUniformVariableDataType::Uint32},
                                          {"kv_num_heads", ProgramUniformVariableDataType::Uint32},
                                          {"num_kv_splits", ProgramUniformVariableDataType::Uint32},
                                          {"kv_chunk_size", ProgramUniformVariableDataType::Uint32});

 private:
  int qkv_head_size_;
  int qkv_num_heads_;
  bool is_unidirectional_;
  int max_k_step_;
  bool q_varlen_;
  uint32_t threads_per_row_;
  bool split_k_;
  bool output_f32_;
  bool short_v_loop_;
};

bool FlashAttentionPrefillFitsDeviceLimits(const SubgroupMatrixConfig& config, const wgpu::Limits& limits);

std::optional<SubgroupMatrixConfig> SelectPagedPrefillSubgroupMatrixConfig(
    const onnxruntime::webgpu::ComputeContext& context, const Tensor& query, const Tensor& key_cache, const Tensor& value_cache,
    int batch_size, uint32_t query_length, int head_size, uint32_t block_size);

Status ApplyFlashAttentionPagedPrefill(onnxruntime::webgpu::ComputeContext& context,
                                       const Tensor* q,
                                       const Tensor* key_cache,
                                       const Tensor* value_cache,
                                       const Tensor* block_table,
                                       Tensor* output,
                                       const Tensor* seqlen_k,
                                       const Tensor* seqlens_q,
                                       const WebgpuAttentionParameters& parameters,
                                       uint32_t block_size,
                                       uint32_t max_num_blocks_per_seq,
                                       const Tensor* cumulative_seqlens_q,
                                       int local_window_size);

class FlashAttentionPagedPrefillSubgroupMatrixProgram final
    : public Program<FlashAttentionPagedPrefillSubgroupMatrixProgram> {
 public:
  FlashAttentionPagedPrefillSubgroupMatrixProgram(int head_size, int num_heads, bool causal,
                                                  const SubgroupMatrixConfig& matrix_config, bool has_local_window)
      : Program{matrix_config.N == 16 ? "FlashAttentionPagedPrefillSubgroupMatrixTiled"
                                      : "FlashAttentionPagedPrefillSubgroupMatrix"},
        head_size_(head_size),
        num_heads_(num_heads),
        causal_(causal),
        matrix_m_(matrix_config.M),
        matrix_subgroup_size_(matrix_config.subgroupSize),
        matrix_n16_(matrix_config.N == 16),
        matrix_f16_(matrix_config.componentType == wgpu::SubgroupMatrixComponentType::F16),
        has_local_window_(has_local_window) {}

  Status GenerateShaderCode(ShaderHelper& shader) const override;

  WEBGPU_PROGRAM_DEFINE_UNIFORM_VARIABLES({"new_sequence_length", ProgramUniformVariableDataType::Uint32},
                                          {"n_reps", ProgramUniformVariableDataType::Uint32},
                                          {"alpha", ProgramUniformVariableDataType::Float32},
                                          {"num_seq_tile", ProgramUniformVariableDataType::Uint32},
                                          {"block_size", ProgramUniformVariableDataType::Uint32},
                                          {"kv_num_heads", ProgramUniformVariableDataType::Uint32},
                                          {"local_window_size", ProgramUniformVariableDataType::Uint32});

 private:
  int head_size_;
  int num_heads_;
  bool causal_;
  uint32_t matrix_m_;
  uint32_t matrix_subgroup_size_;
  bool matrix_n16_;
  bool matrix_f16_;
  bool has_local_window_;
};

class FlashAttentionPrefillSubgroupMatrixProgram final
    : public Program<FlashAttentionPrefillSubgroupMatrixProgram> {
 public:
  FlashAttentionPrefillSubgroupMatrixProgram(int head_size, int num_heads, bool causal,
                                             bool q_bnsh, bool use_seqlen_k, bool use_seqlens_q,
                                             const SubgroupMatrixConfig& matrix_config, bool has_local_window)
      : Program{matrix_config.N == 16 ? "FlashAttentionPrefillSubgroupMatrixTiled"
                                      : "FlashAttentionPrefillSubgroupMatrix"},
        head_size_(head_size),
        num_heads_(num_heads),
        causal_(causal),
        q_bnsh_(q_bnsh),
        use_seqlen_k_(use_seqlen_k),
        use_seqlens_q_(use_seqlens_q),
        matrix_m_(matrix_config.M),
        matrix_subgroup_size_(matrix_config.subgroupSize),
        matrix_n16_(matrix_config.N == 16),
        matrix_f16_(matrix_config.componentType == wgpu::SubgroupMatrixComponentType::F16),
        has_local_window_(has_local_window) {}

  Status GenerateShaderCode(ShaderHelper& shader) const override;

  WEBGPU_PROGRAM_DEFINE_UNIFORM_VARIABLES({"new_sequence_length", ProgramUniformVariableDataType::Uint32},
                                          {"n_reps", ProgramUniformVariableDataType::Uint32},
                                          {"alpha", ProgramUniformVariableDataType::Float32},
                                          {"num_seq_tile", ProgramUniformVariableDataType::Uint32},
                                          {"present_sequence_length", ProgramUniformVariableDataType::Uint32},
                                          {"total_sequence_length", ProgramUniformVariableDataType::Uint32},
                                          {"local_window_size", ProgramUniformVariableDataType::Uint32});

 private:
  int head_size_;
  int num_heads_;
  bool causal_;
  bool q_bnsh_;
  bool use_seqlen_k_;
  bool use_seqlens_q_;
  uint32_t matrix_m_;
  uint32_t matrix_subgroup_size_;
  bool matrix_n16_;
  bool matrix_f16_;
  bool has_local_window_;
};

class FlashAttentionPrefillProgram final : public Program<FlashAttentionPrefillProgram> {
 public:
  FlashAttentionPrefillProgram(const std::string& kernel_name,
                               bool has_attention_bias,
                               bool is_unidirectional,
                               int qkv_head_size,
                               int qkv_num_heads,
                               bool use_seqlen_k,
                               uint32_t kv_step,
                               uint32_t shuffle_chunk,
                               bool has_local_window,
                               bool use_seqlens_q,
                               bool q_BNSH,
                               bool has_head_sink,
                               bool has_softcap = false)
      : Program{kernel_name},
        has_attention_bias_(has_attention_bias),
        is_unidirectional_(is_unidirectional),
        qkv_head_size_(qkv_head_size),
        qkv_num_heads_(qkv_num_heads),
        use_seqlen_k_(use_seqlen_k),
        kv_step_(kv_step),
        shuffle_chunk_(shuffle_chunk),
        has_local_window_(has_local_window),
        use_seqlens_q_(use_seqlens_q),
        q_BNSH_(q_BNSH),
        has_head_sink_(has_head_sink),
        has_softcap_(has_softcap) {}

  Status GenerateShaderCode(ShaderHelper& sh) const override;

  WEBGPU_PROGRAM_DEFINE_UNIFORM_VARIABLES({"new_sequence_length", ProgramUniformVariableDataType::Uint32},
                                          {"total_sequence_length", ProgramUniformVariableDataType::Uint32},
                                          {"present_sequence_length", ProgramUniformVariableDataType::Uint32},
                                          {"batch_size", ProgramUniformVariableDataType::Uint32},
                                          {"n_reps", ProgramUniformVariableDataType::Uint32},
                                          {"alpha", ProgramUniformVariableDataType::Float32},
                                          {"num_seq_tile", ProgramUniformVariableDataType::Uint32},
                                          {"attn_bias_dim0", ProgramUniformVariableDataType::Uint32},
                                          {"attn_bias_dim1", ProgramUniformVariableDataType::Uint32},
                                          {"attn_bias_dim3", ProgramUniformVariableDataType::Uint32},
                                          {"local_window_size", ProgramUniformVariableDataType::Uint32},
                                          {"softcap", ProgramUniformVariableDataType::Float32});

 private:
  bool has_attention_bias_;
  bool is_unidirectional_;
  int qkv_head_size_;
  int qkv_num_heads_;
  bool use_seqlen_k_;
  uint32_t kv_step_;
  uint32_t shuffle_chunk_;
  bool has_local_window_;
  bool use_seqlens_q_;
  bool q_BNSH_;
  bool has_head_sink_;
  bool has_softcap_;
};

bool CanApplyFlashAttentionPrefill(bool is_intel,
                                   bool kv_cache_quantization_enabled);

Status ApplyFlashAttentionPrefill(onnxruntime::webgpu::ComputeContext& context,
                                  const Tensor* Q,
                                  const Tensor* present_key,
                                  const Tensor* present_value,
                                  const Tensor* attention_bias,
                                  const Tensor* seqlen_k,
                                  Tensor* attn_output,
                                  const WebgpuAttentionParameters& parameters,
                                  bool has_attention_bias,
                                  bool use_seqlen_k,
                                  bool has_local_window,
                                  int local_window_size,
                                  uint32_t present_sequence_length,
                                  uint32_t subgroup_min_size,
                                  float alpha,
                                  uint32_t attn_bias_dim0,
                                  uint32_t attn_bias_dim1,
                                  uint32_t attn_bias_dim3,
                                  bool use_seqlens_q,
                                  const Tensor* seqlens_q,
                                  bool q_BNSH,
                                  bool has_head_sink,
                                  const Tensor* head_sink);

class FlashAttentionDecodeQKVProgram final : public Program<FlashAttentionDecodeQKVProgram> {
 public:
  FlashAttentionDecodeQKVProgram(const std::string& kernel_name,
                                 bool has_attention_bias, uint32_t tile_size, int head_size_vec,
                                 bool use_indirect_dispatch, bool q_BNSH = false,
                                 bool is_unidirectional = false,
                                 uint32_t m_tile = 1,
                                 bool use_seqlen_k = false,
                                 uint32_t kv_cache_quantization_bits = 0,
                                 int compressed_head_size_u32 = 0,
                                 bool use_seqlens_q = false,
                                 bool has_softcap = false)
      : Program{kernel_name}, has_attention_bias_(has_attention_bias), tile_size_(tile_size), head_size_vec_(head_size_vec), use_indirect_dispatch_(use_indirect_dispatch), q_BNSH_(q_BNSH), is_unidirectional_(is_unidirectional), m_tile_(m_tile), use_seqlen_k_(use_seqlen_k), kv_cache_quantization_(kv_cache_quantization_bits != 0), kv_cache_quantization_bits_(kv_cache_quantization_bits), compressed_head_size_u32_(compressed_head_size_u32), use_seqlens_q_(use_seqlens_q), has_softcap_(has_softcap) {
  }

  Status GenerateShaderCode(ShaderHelper& sh) const override;

  WEBGPU_PROGRAM_DEFINE_UNIFORM_VARIABLES({"head_size_vec", ProgramUniformVariableDataType::Uint32},
                                          {"total_sequence_length", ProgramUniformVariableDataType::Uint32},
                                          {"alpha", ProgramUniformVariableDataType::Float32},
                                          {"present_sequence_length", ProgramUniformVariableDataType::Uint32},
                                          {"n_reps", ProgramUniformVariableDataType::Uint32},
                                          {"num_present_sequence_length_tile", ProgramUniformVariableDataType::Uint32},
                                          {"num_heads", ProgramUniformVariableDataType::Uint32},
                                          {"batch_size", ProgramUniformVariableDataType::Uint32},
                                          {"attn_bias_dim0", ProgramUniformVariableDataType::Uint32},
                                          {"attn_bias_dim1", ProgramUniformVariableDataType::Uint32},
                                          {"attn_bias_dim3", ProgramUniformVariableDataType::Uint32},
                                          {"new_sequence_length", ProgramUniformVariableDataType::Uint32},
                                          {"local_window_size", ProgramUniformVariableDataType::Uint32},
                                          {"softcap", ProgramUniformVariableDataType::Float32});

 private:
  bool has_attention_bias_;
  uint32_t tile_size_;
  int head_size_vec_;
  bool use_indirect_dispatch_;
  bool q_BNSH_;
  bool is_unidirectional_;
  uint32_t m_tile_;
  bool use_seqlen_k_;
  bool kv_cache_quantization_;
  uint32_t kv_cache_quantization_bits_;
  int compressed_head_size_u32_;
  // See FlashAttentionProgram::use_seqlens_q_ for semantics.
  bool use_seqlens_q_;
  bool has_softcap_;
};

class FlashAttentionDecodeVxReduceProgram final : public Program<FlashAttentionDecodeVxReduceProgram> {
 public:
  FlashAttentionDecodeVxReduceProgram(const std::string& kernel_name, uint32_t tile_size, uint32_t seq_tile_size, bool has_head_sink = false, uint32_t m_tile = 1, bool use_seqlen_k = false)
      : Program{kernel_name}, tile_size_(tile_size), seq_tile_size_(seq_tile_size), has_head_sink_(has_head_sink), m_tile_(m_tile), use_seqlen_k_(use_seqlen_k) {
  }

  Status GenerateShaderCode(ShaderHelper& sh) const override;

  WEBGPU_PROGRAM_DEFINE_UNIFORM_VARIABLES({"head_size_vec", ProgramUniformVariableDataType::Uint32},
                                          {"num_total_seq_length_tile", ProgramUniformVariableDataType::Uint32},
                                          {"num_present_sequence_length_tile", ProgramUniformVariableDataType::Uint32},
                                          {"present_sequence_length", ProgramUniformVariableDataType::Uint32},
                                          {"num_head_size_tile", ProgramUniformVariableDataType::Uint32},
                                          {"batch_heads", ProgramUniformVariableDataType::Uint32},
                                          {"new_sequence_length", ProgramUniformVariableDataType::Uint32},
                                          {"num_heads", ProgramUniformVariableDataType::Uint32});

 private:
  uint32_t tile_size_;
  uint32_t seq_tile_size_;
  bool has_head_sink_;
  uint32_t m_tile_;
  bool use_seqlen_k_;
};

// Phase 2 scaffold: keep baseline decode programs untouched by adding paged variants.
class FlashAttentionPagedDecodeQKVProgram final : public Program<FlashAttentionPagedDecodeQKVProgram> {
 public:
  FlashAttentionPagedDecodeQKVProgram(const std::string& kernel_name,
                                      bool has_attention_bias, uint32_t tile_size, int head_size_vec,
                                      bool use_indirect_dispatch, bool q_BNSH = false,
                                      bool is_unidirectional = false,
                                      uint32_t m_tile = 1,
                                      bool use_seqlen_k = false,
                                      uint32_t kv_cache_quantization_bits = 0,
                                      int compressed_head_size_u32 = 0,
                                      bool use_seqlens_q = false)
      : Program{kernel_name}, has_attention_bias_(has_attention_bias), tile_size_(tile_size), head_size_vec_(head_size_vec), use_indirect_dispatch_(use_indirect_dispatch), q_BNSH_(q_BNSH), is_unidirectional_(is_unidirectional), m_tile_(m_tile), use_seqlen_k_(use_seqlen_k), kv_cache_quantization_(kv_cache_quantization_bits != 0), kv_cache_quantization_bits_(kv_cache_quantization_bits), compressed_head_size_u32_(compressed_head_size_u32), use_seqlens_q_(use_seqlens_q) {
  }

  Status GenerateShaderCode(ShaderHelper& sh) const override;

  WEBGPU_PROGRAM_DEFINE_UNIFORM_VARIABLES({"head_size_vec", ProgramUniformVariableDataType::Uint32},
                                          {"total_sequence_length", ProgramUniformVariableDataType::Uint32},
                                          {"alpha", ProgramUniformVariableDataType::Float32},
                                          {"present_sequence_length", ProgramUniformVariableDataType::Uint32},
                                          {"n_reps", ProgramUniformVariableDataType::Uint32},
                                          {"num_present_sequence_length_tile", ProgramUniformVariableDataType::Uint32},
                                          {"num_heads", ProgramUniformVariableDataType::Uint32},
                                          {"batch_size", ProgramUniformVariableDataType::Uint32},
                                          {"attn_bias_dim0", ProgramUniformVariableDataType::Uint32},
                                          {"attn_bias_dim1", ProgramUniformVariableDataType::Uint32},
                                          {"attn_bias_dim3", ProgramUniformVariableDataType::Uint32},
                                          {"new_sequence_length", ProgramUniformVariableDataType::Uint32},
                                          {"block_size", ProgramUniformVariableDataType::Uint32},
                                          {"max_num_blocks_per_seq", ProgramUniformVariableDataType::Uint32},
                                          {"kv_num_heads", ProgramUniformVariableDataType::Uint32});

 private:
  bool has_attention_bias_;
  uint32_t tile_size_;
  int head_size_vec_;
  bool use_indirect_dispatch_;
  bool q_BNSH_;
  bool is_unidirectional_;
  uint32_t m_tile_;
  bool use_seqlen_k_;
  bool kv_cache_quantization_;
  uint32_t kv_cache_quantization_bits_;
  int compressed_head_size_u32_;
  bool use_seqlens_q_;
};

class FlashAttentionPagedDecodeVxReduceProgram final : public Program<FlashAttentionPagedDecodeVxReduceProgram> {
 public:
  FlashAttentionPagedDecodeVxReduceProgram(const std::string& kernel_name, uint32_t tile_size, bool has_head_sink, uint32_t m_tile, bool use_seqlen_k)
      : Program{kernel_name}, tile_size_(tile_size), has_head_sink_(has_head_sink), m_tile_(m_tile), use_seqlen_k_(use_seqlen_k) {
  }

  Status GenerateShaderCode(ShaderHelper& sh) const override;

  WEBGPU_PROGRAM_DEFINE_UNIFORM_VARIABLES({"head_size_vec", ProgramUniformVariableDataType::Uint32},
                                          {"num_total_seq_length_tile", ProgramUniformVariableDataType::Uint32},
                                          {"num_present_sequence_length_tile", ProgramUniformVariableDataType::Uint32},
                                          {"num_head_size_tile", ProgramUniformVariableDataType::Uint32},
                                          {"batch_heads", ProgramUniformVariableDataType::Uint32},
                                          {"new_sequence_length", ProgramUniformVariableDataType::Uint32},
                                          {"num_heads", ProgramUniformVariableDataType::Uint32},
                                          {"seq_tile_size", ProgramUniformVariableDataType::Uint32});

 private:
  uint32_t tile_size_;
  bool has_head_sink_;
  uint32_t m_tile_;
  bool use_seqlen_k_;
};

class PrepareDenseDecodeMatrixDispatchProgram final : public Program<PrepareDenseDecodeMatrixDispatchProgram> {
 public:
  PrepareDenseDecodeMatrixDispatchProgram() : Program{"PrepareDenseDecodeMatrixDispatch"} {}

  Status GenerateShaderCode(ShaderHelper& sh) const override;

  WEBGPU_PROGRAM_DEFINE_UNIFORM_VARIABLES({"cache_capacity", ProgramUniformVariableDataType::Uint32},
                                          {"kv_num_heads", ProgramUniformVariableDataType::Uint32},
                                          {"chunk", ProgramUniformVariableDataType::Uint32},
                                          {"local_window_size", ProgramUniformVariableDataType::Uint32});
};

// Decode on 8x8x8 subgroup matrices with f32 accumulation. One workgroup serves every query token and query
// head of one KV head over one key split, so each K/V tile is read once.
class FlashAttentionDecodeMatrixProgram final : public Program<FlashAttentionDecodeMatrixProgram> {
 public:
  FlashAttentionDecodeMatrixProgram(int head_size, int num_heads, int n_reps, int q_tokens, bool causal,
                                    bool is_fp16, bool use_seqlen_k, bool use_seqlens_q, bool local_window,
                                    bool paged,
                                    bool indirect_split)
      : Program{paged ? "FlashAttentionPagedDecodeMatrix" : "FlashAttentionDenseDecodeMatrix"},
        head_size_(head_size),
        num_heads_(num_heads),
        n_reps_(n_reps),
        q_tokens_(q_tokens),
        causal_(causal),
        is_fp16_(is_fp16),
        use_seqlen_k_(use_seqlen_k),
        use_seqlens_q_(use_seqlens_q),
        local_window_(local_window),
        paged_(paged),
        indirect_split_(indirect_split) {}

  Status GenerateShaderCode(ShaderHelper& sh) const override;

  WEBGPU_PROGRAM_DEFINE_UNIFORM_VARIABLES({"total_sequence_length", ProgramUniformVariableDataType::Uint32},
                                          {"new_sequence_length", ProgramUniformVariableDataType::Uint32},
                                          {"alpha", ProgramUniformVariableDataType::Float32},
                                          {"block_size", ProgramUniformVariableDataType::Uint32},
                                          {"cache_capacity", ProgramUniformVariableDataType::Uint32},
                                          {"chunk", ProgramUniformVariableDataType::Uint32},
                                          {"num_splits", ProgramUniformVariableDataType::Uint32},
                                          {"local_window_size", ProgramUniformVariableDataType::Uint32});

 private:
  int head_size_;
  int num_heads_;
  int n_reps_;
  int q_tokens_;
  bool causal_;
  bool is_fp16_;
  bool use_seqlen_k_;
  bool use_seqlens_q_;
  bool local_window_;
  bool paged_;
  bool indirect_split_;
};

// Combines the splits of FlashAttentionDecodeMatrixProgram in f32, in an order fixed by the split index.
class FlashAttentionDecodeMatrixReduceProgram final
    : public Program<FlashAttentionDecodeMatrixReduceProgram> {
 public:
  FlashAttentionDecodeMatrixReduceProgram(int head_size, int num_heads, bool paged, bool indirect_split)
      : Program{paged ? "FlashAttentionPagedDecodeMatrixReduce" : "FlashAttentionDenseDecodeMatrixReduce"},
        head_size_(head_size),
        num_heads_(num_heads),
        indirect_split_(indirect_split) {}

  Status GenerateShaderCode(ShaderHelper& sh) const override;

  WEBGPU_PROGRAM_DEFINE_UNIFORM_VARIABLES({"num_splits", ProgramUniformVariableDataType::Uint32},
                                          {"new_sequence_length", ProgramUniformVariableDataType::Uint32});

 private:
  int head_size_;
  int num_heads_;
  bool indirect_split_;
};

bool GroupQueryAttentionDecodeFitsBufferLimit(uint64_t batch_size, uint64_t num_heads, uint64_t head_size,
                                              uint64_t capacity, uint64_t total_sequence_length,
                                              int local_window_size, bool device_length, uint64_t max_buffer_size);

bool GroupQueryAttentionDecodeFitsBindingBudget(uint64_t q_bytes, uint64_t key_bytes, uint64_t value_bytes,
                                                uint64_t seqlens_bytes, uint64_t total_bytes, uint64_t bias_bytes,
                                                uint64_t sink_bytes, uint64_t output_bytes, uint64_t partial_bytes,
                                                bool direct, bool device_length, bool has_bias, bool has_sink,
                                                uint64_t max_binding_size, uint32_t max_storage_buffers);

Status PrepareFlashAttentionIndirectDispatch(onnxruntime::webgpu::ComputeContext& context,
                                             const Tensor& total_sequence_length, Tensor& indirect_buffer,
                                             uint32_t capacity, uint32_t num_heads, uint32_t batch_size,
                                             uint32_t num_q_tiles);

bool CanApplyGroupQueryAttentionDecode(const WebgpuAttentionParameters& p,
                                       const onnxruntime::webgpu::ComputeContext& context,
                                       bool use_paged_kv_cache, uint32_t capacity, const Tensor* q,
                                       const Tensor* key, const Tensor* value, const Tensor* bias,
                                       const Tensor* seqlens_k, const Tensor* seqlens_q, const Tensor* sink,
                                       const Tensor* total, const Tensor* indirect_buffer, const Tensor* output,
                                       int local_window_size);

Status ApplyGroupQueryAttentionDecode(onnxruntime::webgpu::ComputeContext& context,
                                      const WebgpuAttentionParameters& p,
                                      const Tensor* q, const Tensor* key, const Tensor* value, const Tensor* bias,
                                      const Tensor* seqlens, const Tensor* sink, const Tensor* total,
                                      Tensor* indirect_buffer, Tensor* output, int local_window_size);

// seqlens_q (optional): int32[batch_size] of per-batch new-Q lengths. Enables
// LEFT-aligned variable-q_len callers (e.g. PagedAttention). Uniform-q_len
// callers pass nullptr and keep the pre-existing clamped path.
Status ApplyFlashAttention(const Tensor* Q, const Tensor* K, const Tensor* V, const Tensor* attention_bias,
                           Tensor* output, const Tensor* past_key, Tensor* present_key, const Tensor* past_value, Tensor* present_value,
                           const WebgpuAttentionParameters& parameters, onnxruntime::webgpu::ComputeContext& context, const Tensor* seqlen_k = nullptr,
                           const Tensor* cos_cache = nullptr, const Tensor* sin_cache = nullptr, const Tensor* head_sink = nullptr,
                           const Tensor* total_seqlen = nullptr, const Tensor* seqlens_q = nullptr,
                           const Tensor* block_table = nullptr, uint32_t block_size = 0, uint32_t max_num_blocks_per_seq = 0,
                           const Tensor* cumulative_seqlens_q = nullptr, int local_window_size = -1);

// Adapter/config gate for the fused paged-prefill shader
// (FlashAttentionPagedPrefillProgram). Callers that decide up front whether Q
// arrives in packed varlen layout or padded BSNH — namely PagedAttention —
// must ask this before choosing the Q view, or the two decisions can drift and
// the shader will see a Q buffer it does not know how to index.
//
// Predicates checked (all must hold):
//   * is_fp16 — only fp16 variant is compiled today
//   * max_seqlen_q >= 32 — below that ApplyFlashAttention routes to
//     split-reduce decode instead
//   * head_size satisfies the shared-memory budget for max_k_step >= 16
//     (fp16: head_size <= 256).
//   * block_size >= max_k_step — the shader issues one block_table lookup per
//     K/V tile and reads linearly, so a tile must fit entirely inside one
//     paged block. paged_attention_helper only enforces block_size >= 16
//     (power-of-two); configs with block_size < max_k_step (e.g. block_size 16
//     and fp16 head_size <= 128 → max_k_step 32) would splice into a
//     physically-adjacent block that is not the next entry in block_table.
//
// The shader uses only shared-memory algorithms (no subgroup intrinsics), so
// it runs correctly on every WebGPU adapter — no adapter-class gate.
bool CanApplyFlashAttentionPagedPrefill(onnxruntime::webgpu::ComputeContext& context,
                                        bool is_fp16,
                                        int max_seqlen_q,
                                        int head_size,
                                        int block_size);

bool CanApplyFlashAttention(const WebgpuAttentionParameters& parameters, onnxruntime::webgpu::ComputeContext& context);

bool FlashAttentionDecodeMatrixFitsDeviceLimits(uint32_t valid_rows, const wgpu::Limits& limits);

// Shape and adapter gate of FlashAttentionPagedDecodeMatrixProgram. PagedAttention also uses it to decide
// whether a call with a local window can skip the K/V gather.
bool CanApplyPagedDecodeMatrixShape(onnxruntime::webgpu::ComputeContext& context, const Tensor* Q,
                                    const Tensor* key_cache, const Tensor* value_cache, const Tensor* block_table,
                                    int batch_size, int num_heads, int kv_num_heads, int head_size, int q_tokens,
                                    uint32_t total_length, uint32_t block_size, int local_window_size);

// Split packed QKV with Q/K rotary embedding and copy KV cache fusion
Status RunSplitPackedQKVWithRotaryEmbeddingAndCopyKV(onnxruntime::webgpu::ComputeContext& context,
                                                     const WebgpuAttentionParameters& params,
                                                     const Tensor* packedQKV,
                                                     const Tensor* seqlen_k,
                                                     const Tensor* cos_cache,
                                                     const Tensor* sin_cache,
                                                     Tensor* query,
                                                     Tensor* present_key,
                                                     Tensor* present_value,
                                                     Tensor* indirect_buffer,
                                                     uint32_t tile_size, uint32_t num_q_tiles,
                                                     const Tensor* total_seqlen = nullptr);
}  // namespace webgpu
}  // namespace contrib
}  // namespace onnxruntime
