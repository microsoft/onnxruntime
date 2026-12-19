// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
//
// Tiered block-table addressing, tier-aware sanitization, and device-side capturable staging
// gather for host-offloaded paged KV caches (Design §4.8.1–4.8.2).

#pragma once

#include <cuda_runtime.h>
#include <cstdint>

namespace onnxruntime {
namespace contrib {
namespace cuda {

// One pool pair (device VRAM + device-mapped pinned host RAM) for ONE tensor (K data, V data,
// K side, or V side). Each tensor carries its own block_stride so asymmetric K/V formats
// (e.g. FP8 K + NVFP4 V) resolve cleanly from a single shared tiered block_table.
struct KvTieredPools {
  const uint8_t* dev = nullptr;
  const uint8_t* host = nullptr;  // nullptr => non-tiered fast path
  int32_t dev_blocks = 0;
  size_t block_stride = 0;  // bytes per physical block of THIS tensor
  // Optional device staging tier between the device and host pools: ids in [dev_blocks, dev_blocks + stage_blocks)
  // address staged copies, and higher ids address host block (id - dev_blocks - stage_blocks) directly.
  const uint8_t* stage = nullptr;
  int32_t stage_blocks = 0;
};

struct KvTieredSet {
  KvTieredPools k;
  KvTieredPools v;
  KvTieredPools k_side;
  KvTieredPools v_side;
};

// Size of the staging plan's page-dedup table: a power of two at least twice the live host-page bound.
inline int32_t KvStageHashCapacity(int64_t live_page_bound) {
  int64_t capacity = 32;
  while (capacity < 2 * live_page_bound && capacity < (int64_t{1} << 30)) {
    capacity <<= 1;
  }
  return static_cast<int32_t>(capacity);
}

#ifdef __CUDACC__

__device__ __forceinline__ const uint8_t* ResolveBlock(const KvTieredPools& p, int32_t entry) {
  if (p.host == nullptr || entry < p.dev_blocks) {
    return p.dev + static_cast<size_t>(entry) * p.block_stride;
  }
  const int32_t tier_entry = entry - p.dev_blocks;
  return tier_entry < p.stage_blocks
             ? (p.stage + static_cast<size_t>(tier_entry) * p.block_stride)
             : (p.host + static_cast<size_t>(tier_entry - p.stage_blocks) * p.block_stride);
}

// Tier-aware block-table sanitizer: accepts [-1, dev_blocks + host_blocks) for read paths.
__global__ void SanitizeTieredBlockTableKernel(const int32_t* __restrict__ block_table,
                                               int32_t* __restrict__ sanitized_block_table,
                                               size_t element_count,
                                               int32_t total_blocks) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < element_count) {
    const int32_t id = block_table[idx];
    sanitized_block_table[idx] = (id >= -1 && id < total_blocks) ? id : -1;
  }
}

// Phase 1 of device-side capturable staging gather (single CTA). Preserves device ids (< dev_blocks) and -1, and
// gives every DISTINCT live host page one stage slot, so sequences sharing a prefix share its slot. Pages are
// deduplicated through an open-addressing table sized from the live-page bound (see KvStageHashCapacity), so planning
// cost and scratch scale with the active context rather than with the host pool. Pages beyond max_stage_blocks, or
// pages that find no table entry, are not staged and are rewritten to dev_blocks + max_stage_blocks + host_id, which
// ResolveBlock reads directly from the host pool.
// hash_table holds 2 * hash_capacity ints (host ids, then stage slots). host_id_list[slot] = host id staged in `slot`.
// ctl[0] = staged pages; ctl[1] = distinct live host pages that were assigned a table entry.
constexpr int kKvStagePlanThreads = 256;

// Full 32-bit avalanche (murmur3 fmix32) before masking: a plain multiplicative hash keeps host ids that differ by a
// multiple of the power-of-two capacity (e.g. per-sequence page regions) on the same start slot.
__device__ __forceinline__ uint32_t KvStageHashSlot(int32_t host_id, int32_t hash_capacity) {
  uint32_t h = static_cast<uint32_t>(host_id);
  h ^= h >> 16;
  h *= 0x85ebca6bu;
  h ^= h >> 13;
  h *= 0xc2b2ae35u;
  h ^= h >> 16;
  return h & static_cast<uint32_t>(hash_capacity - 1);
}

__global__ void KvStageBuildPlanKernel(const int32_t* __restrict__ block_table,
                                       const int32_t* __restrict__ cumulative_seqlens_kv,
                                       int32_t* __restrict__ rewritten_block_table,
                                       int32_t* __restrict__ host_id_list,
                                       int32_t* __restrict__ hash_table,
                                       int32_t* __restrict__ ctl,
                                       int32_t hash_capacity,
                                       int32_t batch_size,
                                       int32_t max_num_blocks_per_seq,
                                       int32_t block_size,
                                       int32_t dev_blocks,
                                       int32_t host_blocks,
                                       int32_t max_stage_blocks) {
  __shared__ int32_t distinct_pages;
  int32_t* keys = hash_table;
  int32_t* slots = hash_table + hash_capacity;
  for (int32_t h = threadIdx.x; h < hash_capacity; h += kKvStagePlanThreads) {
    keys[h] = -1;
  }
  if (threadIdx.x == 0) distinct_pages = 0;
  __syncthreads();

  // Insert each distinct live host page once; its inserter assigns the next stage slot. Device ids, -1, and
  // out-of-range host ids are final already.
  const int64_t total = static_cast<int64_t>(batch_size) * max_num_blocks_per_seq;
  for (int64_t idx = threadIdx.x; idx < total; idx += kKvStagePlanThreads) {
    const int32_t b = static_cast<int32_t>(idx / max_num_blocks_per_seq);
    const int32_t j = static_cast<int32_t>(idx % max_num_blocks_per_seq);
    const int32_t kv_len = cumulative_seqlens_kv[b + 1] - cumulative_seqlens_kv[b];
    const int32_t live_blocks = min(max_num_blocks_per_seq, (kv_len + block_size - 1) / block_size);
    const int32_t id = block_table[idx];
    if (j >= live_blocks || id < dev_blocks) {
      rewritten_block_table[idx] = id;
      continue;
    }
    const int32_t host_id = id - dev_blocks;
    if (host_id >= host_blocks) {
      rewritten_block_table[idx] = -1;
      continue;
    }
    uint32_t pos = KvStageHashSlot(host_id, hash_capacity);
    for (int32_t probe = 0; probe < hash_capacity; ++probe) {
      const int32_t prev = atomicCAS(&keys[pos], -1, host_id);
      if (prev == -1) {
        const int32_t slot = atomicAdd(&distinct_pages, 1);
        slots[pos] = slot < max_stage_blocks ? slot : -1;
        if (slot < max_stage_blocks) host_id_list[slot] = host_id;
        break;
      }
      if (prev == host_id) break;
      pos = (pos + 1) & static_cast<uint32_t>(hash_capacity - 1);
    }
  }
  __syncthreads();

  for (int64_t idx = threadIdx.x; idx < total; idx += kKvStagePlanThreads) {
    const int32_t b = static_cast<int32_t>(idx / max_num_blocks_per_seq);
    const int32_t j = static_cast<int32_t>(idx % max_num_blocks_per_seq);
    const int32_t kv_len = cumulative_seqlens_kv[b + 1] - cumulative_seqlens_kv[b];
    const int32_t live_blocks = min(max_num_blocks_per_seq, (kv_len + block_size - 1) / block_size);
    const int32_t id = block_table[idx];
    if (j < live_blocks && id >= dev_blocks && id - dev_blocks < host_blocks) {
      const int32_t host_id = id - dev_blocks;
      int32_t slot = -1;
      uint32_t pos = KvStageHashSlot(host_id, hash_capacity);
      for (int32_t probe = 0; probe < hash_capacity; ++probe) {
        const int32_t key = keys[pos];
        if (key == host_id) {
          slot = slots[pos];
          break;
        }
        if (key == -1) break;
        pos = (pos + 1) & static_cast<uint32_t>(hash_capacity - 1);
      }
      rewritten_block_table[idx] = slot >= 0 ? dev_blocks + slot : dev_blocks + max_stage_blocks + host_id;
    }
  }
  if (threadIdx.x == 0) {
    ctl[0] = min(distinct_pages, max_stage_blocks);
    ctl[1] = distinct_pages;
  }
}

// Phase 2 of device-side capturable staging gather: copies each staged host block of ONE tensor from
// mapped pinned host memory into the fixed device stage buffer (16-byte vectors when aligned).
__global__ void KvStageCopyBlocksKernel(const int32_t* __restrict__ host_id_list,
                                        const int32_t* __restrict__ ctl,
                                        const uint8_t* __restrict__ host_ptr,
                                        uint8_t* __restrict__ stage_ptr,
                                        size_t block_stride_bytes,
                                        int32_t max_stage_blocks) {
  const int32_t staged = min(ctl[0], max_stage_blocks);
  if (host_ptr == nullptr || stage_ptr == nullptr || block_stride_bytes == 0 || staged <= 0) {
    return;
  }
  const bool aligned16 = (block_stride_bytes % 16) == 0 &&
                         (reinterpret_cast<uintptr_t>(host_ptr) % 16) == 0 &&
                         (reinterpret_cast<uintptr_t>(stage_ptr) % 16) == 0;
  for (int32_t s = static_cast<int32_t>(blockIdx.x); s < staged; s += static_cast<int32_t>(gridDim.x)) {
    const int32_t host_id = host_id_list[s];
    const uint8_t* src = host_ptr + static_cast<size_t>(host_id) * block_stride_bytes;
    uint8_t* dst = stage_ptr + static_cast<size_t>(s) * block_stride_bytes;
    const size_t vec_count = aligned16 ? block_stride_bytes / 16 : 0;
    const auto* src16 = reinterpret_cast<const uint4*>(src);
    auto* dst16 = reinterpret_cast<uint4*>(dst);
    for (size_t i = threadIdx.x; i < vec_count; i += blockDim.x) {
      dst16[i] = src16[i];
    }
    for (size_t i = vec_count * 16 + threadIdx.x; i < block_stride_bytes; i += blockDim.x) {
      dst[i] = src[i];
    }
  }
}

#endif  // __CUDACC__

}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
