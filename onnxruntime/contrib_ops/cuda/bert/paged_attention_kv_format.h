// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
//
// Format-aware and host-tiered PagedAttention CUDA kernels (Design §3.5 & §4.8).
// Supports independent K/V codecs (including bf16/fp16, int8_g64, fp8_token_head,
// nvfp4_g16, k8v4, per-(token, head) int8/int4) and tiered device+mapped-host pools.

#pragma once

#include <cuda_runtime.h>
#include <array>
#include <cstdint>
#include "core/common/status.h"
#include "core/framework/allocator.h"
#include "core/framework/kv_cache_format.h"
#include "contrib_ops/cpu/bert/attention_common.h"
#include "contrib_ops/cuda/bert/kv_tiered_addressing.cuh"

namespace onnxruntime {
namespace contrib {
namespace cuda {

// Shared with the core capability table (kv_cache_format.h), so the kernels and caps cannot drift.
using KvSideCodec = kv_cache::KvSideCodecKind;

inline constexpr bool IsCptcSideCodec(KvSideCodec c) noexcept {
  return c == KvSideCodec::kCptc4L10Bms16Fp16 || c == KvSideCodec::kCptc2L10Bms16Fp16;
}

// Physical-block-tagged BF16 recent-token window (sink + ring) for PagedAttention CPTC.
// Entries are keyed by a single atomic 64-bit tag packing the physical and logical sub-block bases
// plus a 16-bit valid_mask. Packed snapshots detect changes to the packed rows, not their ownership.
struct PagedCptcRecentCache {
  uint64_t* sink_tags = nullptr;        // [sink_slots] = packed (slot_base, pos_base) or UINT64_MAX
  uint32_t* sink_valid_mask = nullptr;  // [sink_slots] = bitmask over 16 slots
  void* sink_k = nullptr;               // [sink_slots, 16, kv_num_heads, head_size] BF16
  void* sink_v = nullptr;               // [sink_slots, 16, kv_num_heads, head_size] BF16
  uint8_t* sink_packed = nullptr;

  uint64_t* ring_tags = nullptr;        // [ring_slots]
  uint32_t* ring_valid_mask = nullptr;  // [ring_slots]
  void* ring_k = nullptr;               // [ring_slots, 16, kv_num_heads, head_size] BF16
  void* ring_v = nullptr;               // [ring_slots, 16, kv_num_heads, head_size] BF16
  uint8_t* ring_packed = nullptr;

  int32_t sink_slots = 0;  // power of 2
  int32_t ring_slots = 0;  // power of 2
  int32_t sink_tokens = 128;
  bool read_window = false;  // true when decode reads BF16 hits from sink/ring
};

struct PagedCptcWindowState {
  std::array<IAllocatorUniquePtr<void>, 10> buffers;
  PagedCptcRecentCache cache{};
  std::array<const void*, 4> binding{};
  int64_t generation = 0;
  size_t payload_bytes = 0;
  size_t packed_bytes = 0;
  int block_size = 0;
  cudaEvent_t ready = nullptr;
  bool recorded = false;
  bool usable = true;

  Status Prepare(const AllocatorPtr& allocator, const std::array<const void*, 4>& pool,
                 int64_t pool_generation, int batch_size, int kv_num_heads, int head_size, int page_size, size_t packed_sub_block_bytes,
                 uint64_t budget, cudaStream_t stream);
  Status Record(cudaStream_t stream);
  ~PagedCptcWindowState();
};

struct KvFormatSideRuntime {
  KvSideCodec codec = KvSideCodec::kFp16;
  bool rotate_hadamard = false;
  bool rotate_rht = false;
  bool static_per_channel = false;
  int32_t data_extent = 0;  // last dim of cache tensor (e.g. D, D/2, or D/4)
  int32_t side_extent = 0;  // last dim of side plane (0 if no per-row side plane)
  size_t data_elem_bytes = 2;
  size_t side_elem_bytes = 0;
  int32_t side_elem_type = 0;  // ONNX element type of the side plane (0 if no per-row side plane)
};

struct KvFormatPagedAttentionParams {
  int32_t batch_size = 0;
  int32_t token_count = 0;
  int32_t num_heads = 0;
  int32_t kv_num_heads = 0;
  int32_t head_size = 0;
  int32_t block_size = 0;
  int32_t num_device_blocks = 0;
  int32_t num_host_blocks = 0;
  int32_t max_num_blocks_per_seq = 0;
  int32_t max_kv_len = 0;
  int32_t local_window_size = -1;
  int32_t sm_count = 1;
  size_t max_optin_smem = 49152;
  float scale = 0.0f;
  float softcap = 0.0f;
  bool is_causal = true;
  bool sink_per_token = false;
  const float* relative_query = nullptr;  // prepared [T, H, 16]
  const float* relative_bias = nullptr;   // [16, 1024]
  int32_t key_stride = 0;
  int32_t value_stride = 0;
  KvFormatSideRuntime k_rt;
  KvFormatSideRuntime v_rt;
  PagedCptcRecentCache cptc_window;
  uint64_t* cptc_staged_tags = nullptr;
  uint32_t* cptc_staged_masks = nullptr;
  int32_t* cptc_rollback = nullptr;
  const void* cptc_current_key = nullptr;  // Contiguous, RHT-rotated input chunk
  const void* cptc_current_value = nullptr;
};

Status ResolveKvSideRuntime(const kv_cache::KvFormat& fmt,
                            int32_t storage_elem_type,
                            KVQuantizationType legacy_quant,
                            int32_t head_size,
                            KvFormatSideRuntime& out);

Status LaunchSanitizeTieredBlockTable(const int32_t* block_table,
                                      int32_t* sanitized_block_table,
                                      size_t element_count,
                                      int32_t total_blocks,
                                      cudaStream_t stream);

// Device bytes needed to stage `stage_blocks` pages of every host-tiered tensor in `pools` (16-byte aligned slabs).
inline size_t KvStageBytes(const KvTieredSet& pools, int32_t stage_blocks) {
  auto slab = [stage_blocks](const KvTieredPools& t) -> size_t {
    if (t.host == nullptr || t.block_stride == 0 || stage_blocks <= 0) return 0;
    return (static_cast<size_t>(stage_blocks) * t.block_stride + 15U) & ~size_t{15U};
  };
  return slab(pools.k) + slab(pools.v) + slab(pools.k_side) + slab(pools.v_side);
}

// Copies the distinct live host pages of `block_table` (up to stage_blocks of them) into `stage_base`, which must hold
// KvStageBytes(host_pools, stage_blocks) bytes, and writes the matching tier-aware table into rewritten_block_table.
// Pages that do not fit are read directly from the host pools, so the result never depends on the stage size.
// host_id_list needs stage_blocks ints, host_slot_map host_blocks ints, and ctl 2 ints.
Status LaunchKvStageGather(const int32_t* block_table,
                           const int32_t* cumulative_seqlens_kv,
                           int32_t* rewritten_block_table,
                           int32_t* host_id_list,
                           int32_t* host_slot_map,
                           int32_t* ctl,
                           const KvTieredSet& host_pools,
                           uint8_t* stage_base,
                           int32_t stage_blocks,
                           int32_t batch_size,
                           int32_t max_num_blocks_per_seq,
                           int32_t block_size,
                           int32_t dev_blocks,
                           int32_t host_blocks,
                           KvTieredSet& out_staged_pools,
                           cudaStream_t stream);

Status LaunchKvFormatAppend(bool is_bf16,
                            const void* key,
                            const void* value,
                            void* key_cache_dev,
                            void* value_cache_dev,
                            void* k_side_dev,
                            void* v_side_dev,
                            const float* k_static_scale,
                            const float* v_static_scale,
                            const int32_t* block_table,
                            const int32_t* past_seqlens,
                            const int32_t* cumulative_seqlens_q,
                            const int32_t* sequence_validity,
                            const int32_t* slot_mapping,
                            const KvFormatPagedAttentionParams& params,
                            int32_t* err_flag,
                            cudaStream_t stream);

Status LaunchPagedCptcValidateSnapshots(const KvTieredSet& pools, const KvFormatPagedAttentionParams& params,
                                        cudaStream_t stream);

Status LaunchPagedCptcSaveSnapshots(const KvTieredSet& pools, const KvFormatPagedAttentionParams& params,
                                    cudaStream_t stream);

Status LaunchKvFormatRotateHeads(bool is_bf16, const void* src, void* dst,
                                 int64_t total_heads, int32_t head_dim, cudaStream_t stream);

// FP16 activation paths use FP32 on the rotated side of the transform.
Status LaunchKvFormatRhtHeads(bool is_bf16, const void* src, void* dst,
                              int64_t total_heads, int32_t head_dim, bool inverse, cudaStream_t stream,
                              int heads_per_token = 0, int src_stride = 0);

Status LaunchKvFormatOutputGate(bool is_bf16, void* output, const void* gate,
                                int64_t elements, cudaStream_t stream);

// If *err_flag != 0, overwrites output with NaN and copies the code to host_err_flag (mapped, may be null).
Status LaunchKvPoisonOutputIfFlagged(bool is_bf16, void* output, int64_t elements, const int32_t* err_flag,
                                     int32_t* host_err_flag, cudaStream_t stream);

// For FP16 CPTC, rotated query/current K/V and output are FP32, but the optional sink remains FP16.
Status LaunchKvFormatPagedDecode(bool is_bf16,
                                 const void* query,
                                 const KvTieredSet& pools,
                                 const float* k_static_scale,
                                 const float* v_static_scale,
                                 const void* head_sink,
                                 const int32_t* block_table,
                                 const int32_t* cumulative_seqlens_q,
                                 const int32_t* cumulative_seqlens_kv,
                                 const int32_t* sequence_validity,
                                 const KvFormatPagedAttentionParams& params,
                                 int32_t num_splits,
                                 float* partial_out,
                                 float* partial_max,
                                 float* partial_sum,
                                 void* output,
                                 cudaStream_t stream);

}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
