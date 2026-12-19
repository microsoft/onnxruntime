// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
//
// Format-aware and host-tiered PagedAttention CUDA kernels (Design §3.5 & §4.8).
// Supports independent K/V codecs (including bf16/fp16, int8_g64, fp8_token_head,
// nvfp4_g16, k8v4, per-(token, head) int8/int4) and tiered device+mapped-host pools.

#pragma once

#include <cuda_runtime.h>
#include <cstdint>
#include "core/common/status.h"
#include "core/framework/kv_cache_format.h"
#include "contrib_ops/cpu/bert/attention_common.h"
#include "contrib_ops/cuda/bert/kv_tiered_addressing.cuh"

namespace onnxruntime {
namespace contrib {
namespace cuda {

// Shared with the core capability table (kv_cache_format.h), so the kernels and caps cannot drift.
using KvSideCodec = kv_cache::KvSideCodecKind;

struct KvFormatSideRuntime {
  KvSideCodec codec = KvSideCodec::kFp16;
  bool rotate_hadamard = false;
  bool static_per_channel = false;
  int32_t data_extent = 0;  // last dim of cache tensor (e.g. D or D/2)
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
  float scale = 0.0f;
  float softcap = 0.0f;
  bool is_causal = true;
  bool sink_per_token = false;
  // K/V stored Hadamard-rotated: the decode kernel rotates Q and the merge kernel inverse-rotates the output in FP32,
  // since an FP16 row can overflow once one rotated channel carries the energy of the whole head.
  bool rotate_query = false;
  bool rotate_output = false;
  const float* relative_query = nullptr;  // prepared [T, H, 16]
  const float* relative_bias = nullptr;   // [16, 1024]
  int32_t key_stride = 0;
  int32_t value_stride = 0;
  KvFormatSideRuntime k_rt;
  KvFormatSideRuntime v_rt;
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
// host_id_list needs stage_blocks ints, hash_table 2 * hash_capacity ints (KvStageHashCapacity of the live host-page
// bound), and ctl 2 ints.
Status LaunchKvStageGather(const int32_t* block_table,
                           const int32_t* cumulative_seqlens_kv,
                           int32_t* rewritten_block_table,
                           int32_t* host_id_list,
                           int32_t* hash_table,
                           int32_t hash_capacity,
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

Status LaunchKvFormatRotateHeads(bool is_bf16, const void* src, void* dst,
                                 int64_t total_heads, int32_t head_dim, cudaStream_t stream);

Status LaunchKvFormatOutputGate(bool is_bf16, void* output, const void* gate,
                                int64_t elements, cudaStream_t stream);

// If *err_flag != 0, overwrites output with NaN and copies the code to host_err_flag (mapped, may be null).
Status LaunchKvPoisonOutputIfFlagged(bool is_bf16, void* output, int64_t elements, const int32_t* err_flag,
                                     int32_t* host_err_flag, cudaStream_t stream);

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
