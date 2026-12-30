// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <cstdint>
#include <functional>

#include <cuda_runtime.h>

#include "contrib_ops/cpu/bert/dynamic_sparse_attention_parameters.h"
#include "core/common/status.h"

namespace onnxruntime {
namespace contrib {
namespace cuda {

enum DynamicSparseAttentionValidationError : int32_t {
  kDynamicSparseAttentionValidationOk = 0,
  kDynamicSparseAttentionInvalidCount = 1,
  kDynamicSparseAttentionInvalidPadding = 2,
  kDynamicSparseAttentionNegativeIndex = 3,
  kDynamicSparseAttentionIndexOutOfBounds = 4,
  kDynamicSparseAttentionDuplicateIndex = 5,
  kDynamicSparseAttentionNonCausalIndex = 6,
  kDynamicSparseAttentionInvalidSequenceLength = 7,
  kDynamicSparseAttentionInvalidPosition = 8,
  kDynamicSparseAttentionInvalidCommittedLength = 9,
  kDynamicSparseAttentionInvalidCacheScale = 10,
  kDynamicSparseAttentionInvalidCptcLength = 11,
};

inline constexpr int kDsaKvHotPageTokens = 4;
inline constexpr int kDsaKvHotCtlInts = 16;

// Fixed-address device residency map and hot block slots for a streamed QSA layer whose authoritative K/V lives in
// device-mapped host memory. All pointers stay constant across runs so decode steps capture cleanly in CUDA graphs.
struct DsaKvHotCacheMap {
  void* hot_key = nullptr;        // [1, kv_num_heads, hot_capacity, head_size]
  void* hot_value = nullptr;      // [1, kv_num_heads, hot_capacity, head_size]
  int32_t* page_table = nullptr;  // [n_blocks] logical 4-token block -> physical slot in [0, n_slots), or -1
  int32_t* slot_block = nullptr;  // [n_slots] physical slot -> logical block, or -1
  int32_t* slot_stamp = nullptr;  // [n_slots] resolve epoch that last touched this slot
  int32_t* slot_ref = nullptr;    // [n_slots] CLOCK second-chance reference bit
  int32_t* miss_block = nullptr;  // [n_slots] scratch for missed logical blocks
  int32_t* miss_slot = nullptr;   // [n_slots] scratch for assigned physical slots
  int32_t* ctl = nullptr;         // [kDsaKvHotCtlInts] device control & 64-bit telemetry words
  int32_t n_blocks = 0;           // (cache_capacity + 3) / 4
  int32_t n_slots = 0;            // hot_capacity / 4
  int32_t hot_capacity = 0;       // n_slots * 4
};

// Shared single-layer VRAM staging buffers used by eager prefill chunks when K/V lives in mapped host memory.
struct DsaKvPrefillStage {
  void* stage_key = nullptr;         // [1, kv_num_heads, cache_capacity, head_size]
  void* stage_value = nullptr;       // [1, kv_num_heads, cache_capacity, head_size]
  uint32_t* block_bitmap = nullptr;  // [(n_blocks + 31) / 32] selected prefix blocks
  int32_t* stage_list = nullptr;     // [n_blocks + 1]: [0] = count, [1..count] = block indices
  int32_t n_blocks = 0;
};

struct DsaKvHotCacheCounters {
  uint64_t h2d_miss_blocks = 0;
  uint64_t block_lookups = 0;
  uint64_t decode_calls = 0;
  uint64_t prefill_staged_blocks = 0;
  bool overflow = false;
};

enum class DsaDynamicKvMode : int32_t {
  kNone = 0,
  kK8V4 = 1,      // rotated FP8 E4M3 K (per-(token,kv_head) FP16 scale) + rotated NVFP4 G16 V (FP8 scales)
  kNvfp4G16 = 2,  // rotated NVFP4 G16 K + rotated NVFP4 G16 V (FP8 scales)
  kK4V4Cptc = 3,  // SealKV: RHT + BF16 sink/ring + 16-token INT4 BMS + L=10 b=4 CPTC K & V
  kK4V2Cptc = 4,  // SealKV: RHT + BF16 sink/ring + 16-token INT4 BMS + L=10 b=4 CPTC K & b=2 CPTC V
  kK2V2Cptc = 5,  // SealKV: RHT + BF16 sink/ring + 16-token INT4 BMS + L=10 b=2 CPTC K & V
};

inline constexpr bool IsDsaCptcMode(DsaDynamicKvMode m) noexcept {
  return m == DsaDynamicKvMode::kK4V4Cptc || m == DsaDynamicKvMode::kK4V2Cptc || m == DsaDynamicKvMode::kK2V2Cptc;
}

inline constexpr int kDsaCptcSinkTokens = 128;
inline constexpr int kDsaCptcRingTokens = 256;
inline constexpr int kDsaCptcBlockSize = 16;
inline constexpr int kDsaCptcSealMargin = 224;  // W - 2*B; seals 16+ tokens before ring wrap

// Fixed-address device buffers for SealKV's protected BF16 prefix sink and recent ring window.
// All pointers stay constant across CUDA graph capture and replay.
struct DsaCptcDenseCache {
  void* sink_key = nullptr;             // [batch, kv_num_heads, kDsaCptcSinkTokens, head_size] (__nv_bfloat16)
  void* sink_value = nullptr;           // [batch, kv_num_heads, kDsaCptcSinkTokens, head_size] (__nv_bfloat16)
  void* ring_key = nullptr;             // [batch, kv_num_heads, kDsaCptcRingTokens, head_size] (__nv_bfloat16)
  void* ring_value = nullptr;           // [batch, kv_num_heads, kDsaCptcRingTokens, head_size] (__nv_bfloat16)
  int32_t* sealed_end = nullptr;        // [batch] highest sealed position (multiple of 16, >= kDsaCptcSinkTokens)
  int32_t* committed_length = nullptr;  // [batch] total length of the last accepted step, or -1 when uninitialized
};

// Validates each CPTC row on the device against `committed_length` and `sealed_end` without a host round trip.
// Writes seqlens_k for accepted rows and -1 for rejected ones into `effective_seqlens_k` (every CPTC kernel skips a
// row whose length is invalid), records kDynamicSparseAttentionInvalidCptcLength in `error_flag` when it is not null,
// and clears the BF16 sink and ring of accepted rows that restart at position zero. With `require_all_rows_valid`,
// one rejected row rejects every row.
Status LaunchDsaCptcPreflight(cudaStream_t stream, const DsaCptcDenseCache& dense, const int32_t* seqlens_k,
                              int32_t* effective_seqlens_k, int32_t* error_flag, int batch_size,
                              int sequence_length, int kv_num_heads, int head_size, int capacity,
                              bool require_all_rows_valid);

// Advances `committed_length` for accepted rows and fills the outputs of rejected rows with NaN. With `active_rows`
// (a captured batch-1 verify window), the committed length ends after the rows the step processed.
template <typename T>
Status LaunchDsaCptcCommit(cudaStream_t stream, const DsaCptcDenseCache& dense, const int32_t* effective_seqlens_k,
                           T* output, int batch_size, int64_t output_elements_per_batch, const int64_t* active_rows,
                           int sequence_length);

// Copies a device validation error word to the host (synchronizing `stream`) and converts it to a Status.
Status ReadDynamicSparseAttentionValidationStatus(cudaStream_t stream, const int32_t* error_flag);

Status ResetDsaKvHotCacheMap(cudaStream_t stream, const DsaKvHotCacheMap& map);
DsaKvHotCacheCounters ReadDsaKvHotCacheCounters(const DsaKvHotCacheMap& map);

template <typename T>
struct DynamicSparseAttentionData {
  const T* query = nullptr;
  const T* key = nullptr;
  const T* value = nullptr;
  const T* past_key = nullptr;
  const T* past_value = nullptr;
  const T* auxiliary_key = nullptr;
  const T* auxiliary_value = nullptr;
  const int32_t* selected_indices = nullptr;
  const int32_t* selected_counts = nullptr;
  const int32_t* seqlens_k = nullptr;
  const T* cos_cache = nullptr;
  const T* sin_cache = nullptr;
  const int64_t* position_ids = nullptr;
  const T* q_norm_weight = nullptr;
  const T* k_norm_weight = nullptr;
  const T* head_sink = nullptr;
  const T* output_gate = nullptr;
  T* prepared_query = nullptr;
  T* present_key = nullptr;
  T* present_value = nullptr;
  T* output = nullptr;
  float* attention_workspace = nullptr;
  bool quantized_cache = false;
  bool fp16_cache = false;
  bool query_fp16 = false;
  bool key_fp16 = false;
  bool value_fp16 = false;
  bool rotary_fp32 = false;
  bool norm_fp32 = false;
  bool prefill_kernel = true;
  bool prefill_int8_tc = false;
  bool decode_int8_tc = false;
  int decode_int8_tc_tiles_per_split = 0;
  const float* key_scale = nullptr;
  const float* value_scale = nullptr;
  DsaDynamicKvMode dynamic_kv_mode = DsaDynamicKvMode::kNone;
  void* key_side = nullptr;
  void* value_side = nullptr;
  const DsaCptcDenseCache* cptc_dense_cache = nullptr;
  // Device scalar with the number of leading query rows a batch-1 speculative verify window needs (the count the
  // MoE offload computes); a value in [1, rows) lets the decode path skip the later rows, whose outputs are zero.
  // Null otherwise.
  const int64_t* active_rows = nullptr;
  // [batch_size + 1] or null: the first row of every request, for decode steps whose requests have different numbers of rows.
  const int32_t* row_offsets = nullptr;
  const DsaKvHotCacheMap* hot_cache = nullptr;
  const DsaKvPrefillStage* prefill_stage = nullptr;
  bool use_hot_cache_decode = false;
};

size_t GetDynamicSparseAttentionValidationWorkspaceSize(
    const DynamicSparseAttentionParameters& parameters,
    size_t max_shared_memory_per_block);

size_t GetDynamicSparseAttentionWorkspaceSize(
    const DynamicSparseAttentionParameters& parameters,
    size_t element_size,
    size_t max_shared_memory_per_block,
    bool quantized_cache = false,
    bool fp16_cache = false,
    bool hot_cache_decode = false,
    DsaDynamicKvMode dynamic_kv_mode = DsaDynamicKvMode::kNone,
    bool bf16_activations = false,
    bool has_head_sink = false);

// Whether the dynamic-KV tensor-core attention kernel can serve these parameters; it has no attention sink. Its launch
// also needs an SM80+ device and aligned caches. Workspace sizing and dispatch share this check.
bool DynamicKvTensorCoreEligible(const DynamicSparseAttentionParameters& parameters, bool bf16_activations,
                                 bool has_head_sink);

Status ValidateDynamicSparseAttentionOnDevice(
    cudaStream_t stream,
    const int32_t* selected_indices,
    const int32_t* selected_counts,
    const int32_t* seqlens_k,
    const int64_t* position_ids,
    const DynamicSparseAttentionParameters& parameters,
    int32_t* error_flag,
    uint32_t* validation_bitmap,
    size_t max_shared_memory_per_block,
    bool copy_result_to_host,
    const float* key_scale = nullptr,
    const float* value_scale = nullptr,
    const int32_t* committed_length = nullptr,
    int committed_length_stride = 0,
    const int64_t* active_rows = nullptr,
    const int32_t* row_offsets = nullptr);

template <typename T>
Status LaunchDynamicSparseAttention(
    cudaStream_t stream,
    const DynamicSparseAttentionParameters& parameters,
    const DynamicSparseAttentionData<T>& data,
    bool initialize_key_cache,
    bool initialize_value_cache,
    const cudaDeviceProp& device_prop,
    const std::function<void*(size_t)>& allocate_union_workspace);

}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
