// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// CUDA headers, then cub, before ORT headers (cub/config.cuh trips C4193 otherwise).
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include "core/providers/cuda/cu_inc/cub.cuh"

#include "contrib_ops/cuda/bert/paged_attention_kv_format.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <cfloat>
#include <cmath>

#include "core/common/float8.h"
#include "core/providers/cuda/cuda_common.h"
#include "contrib_ops/cuda/bert/kv_cache_codecs.cuh"
#include "contrib_ops/cuda/bert/kv_tiered_addressing.cuh"

namespace onnxruntime {
namespace contrib {
namespace cuda {

using namespace onnxruntime::cuda;
using namespace onnxruntime::kv_cache;

namespace {

constexpr int kInt4MinVal = -8;
constexpr int kInt4MaxVal = 7;

__device__ __forceinline__ int KvFindBatch(int token_id, const int32_t* cu_q, int batch_size) {
  if (token_id < 0 || token_id >= cu_q[batch_size]) return -1;
  int lo = 0, hi = batch_size - 1;
  while (lo < hi) {
    int mid = lo + (hi - lo) / 2;
    if (token_id < cu_q[mid + 1]) {
      hi = mid;
    } else {
      lo = mid + 1;
    }
  }
  return lo;
}

__device__ __forceinline__ int64_t KvResolveWriteSlot(int token_id,
                                                      const int32_t* slot_mapping,
                                                      const int32_t* block_table,
                                                      const int32_t* past_seqlens,
                                                      const int32_t* cu_q,
                                                      const int32_t* seq_valid,
                                                      int batch_size,
                                                      int max_blocks_per_seq,
                                                      int block_size) {
  const int b = KvFindBatch(token_id, cu_q, batch_size);
  if (b < 0 || (seq_valid != nullptr && seq_valid[b] == 0)) return -1;
  if (slot_mapping != nullptr) {
    return slot_mapping[token_id];
  }
  const int pos = past_seqlens[b] + (token_id - cu_q[b]);
  const int bidx = pos / block_size;
  if (bidx < 0 || bidx >= max_blocks_per_seq) return -1;
  const int bid = block_table[b * max_blocks_per_seq + bidx];
  if (bid < 0) return -1;
  return static_cast<int64_t>(bid) * block_size + (pos % block_size);
}

// Warp-level encode & write for one (token, kv_head) row on ONE side (K or V).
// Works for power-of-2 HeadDim in {32, 64, 128, 256} (supports Hadamard rotation).
template <typename T, int HeadDim>
__global__ void KvFormatAppendSideWarpKernel(const T* __restrict__ src,
                                             void* __restrict__ cache_dev,
                                             void* __restrict__ side_dev,
                                             const float* __restrict__ static_scale,
                                             const int32_t* __restrict__ block_table,
                                             const int32_t* __restrict__ past_seqlens,
                                             const int32_t* __restrict__ cu_q,
                                             const int32_t* __restrict__ seq_valid,
                                             const int32_t* __restrict__ slot_mapping,
                                             int batch_size,
                                             int token_count,
                                             int kv_num_heads,
                                             int block_size,
                                             int64_t dev_num_slots,
                                             int max_blocks_per_seq,
                                             int src_stride,
                                             KvFormatSideRuntime rt,
                                             int32_t* __restrict__ err_flag) {
  constexpr int R = HeadDim / 32;
  const int warp_global = static_cast<int>(blockIdx.x) * (blockDim.x / 32) + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  const int total_units = token_count * kv_num_heads;
  if (warp_global >= total_units) return;

  const int token = warp_global / kv_num_heads;
  const int kv_head = warp_global % kv_num_heads;

  int64_t slot = 0;
  if (lane == 0) {
    slot = KvResolveWriteSlot(token, slot_mapping, block_table, past_seqlens, cu_q, seq_valid,
                              batch_size, max_blocks_per_seq, block_size);
  }
  slot = __shfl_sync(0xffffffffu, slot, 0);
  if (slot < 0) return;
  if (slot >= dev_num_slots) {
    // New tokens must land in device blocks; a host destination is an invariant violation.
    if (lane == 0 && err_flag != nullptr) atomicExch(err_flag, 1);
    return;
  }

  const T* row_src = src + static_cast<int64_t>(token) * src_stride + static_cast<int64_t>(kv_head) * HeadDim;
  float vals[R];
#pragma unroll
  for (int r = 0; r < R; ++r) {
    vals[r] = static_cast<float>(row_src[lane + 32 * r]);
  }
  if (rt.rotate_hadamard) {
    KvNormalizedHadamardWarp<HeadDim>(vals, lane);
  }

  const int64_t row_index = slot * kv_num_heads + kv_head;
  const int64_t data_base = row_index * rt.data_extent;
  const int64_t side_base = row_index * rt.side_extent;

  switch (rt.codec) {
    case KvSideCodec::kFp16: {
      // BF16/FP32 inputs can exceed the FP16 range (e.g. bf16k_fp16v without V normalization). Saturate so the
      // cache never holds inf, matching the relative-attention FP16-cache path.
      constexpr float kFp16Max = 65504.0f;
      auto* dst = reinterpret_cast<__half*>(cache_dev) + data_base;
#pragma unroll
      for (int r = 0; r < R; ++r) {
        dst[lane + 32 * r] = __float2half_rn(fminf(fmaxf(vals[r], -kFp16Max), kFp16Max));
      }
      break;
    }
    case KvSideCodec::kBf16: {
      auto* dst = reinterpret_cast<__nv_bfloat16*>(cache_dev) + data_base;
#pragma unroll
      for (int r = 0; r < R; ++r) {
        dst[lane + 32 * r] = __float2bfloat16(vals[r]);
      }
      break;
    }
    case KvSideCodec::kInt8G64Fp16:
      KvEncodeInt8G64RowWarp<HeadDim>(vals, lane, reinterpret_cast<int8_t*>(cache_dev) + data_base,
                                      reinterpret_cast<__half*>(side_dev) + side_base);
      break;
    case KvSideCodec::kFp8PerTokenHeadFp16:
      KvEncodeFp8RowWarp<HeadDim>(vals, lane, reinterpret_cast<uint8_t*>(cache_dev) + data_base,
                                  reinterpret_cast<__half*>(side_dev) + side_base);
      break;
    case KvSideCodec::kNvfp4G16Fp8: {
      // Stage the rotated row in shared memory (one row per warp) so contiguous 16-element groups pack cleanly.
      extern __shared__ float smem_all[];
      KvEncodeNvfp4G16RowWarp<HeadDim>(vals, lane, smem_all + (threadIdx.x >> 5) * HeadDim,
                                       reinterpret_cast<uint8_t*>(cache_dev) + data_base,
                                       reinterpret_cast<uint8_t*>(side_dev) + side_base);
      break;
    }
    case KvSideCodec::kInt8PerTokenHeadFp32:
      KvEncodeInt8PerTokenHeadRowWarp<HeadDim>(vals, lane, reinterpret_cast<int8_t*>(cache_dev) + data_base,
                                               reinterpret_cast<float*>(side_dev) + side_base);
      break;
    case KvSideCodec::kInt4PerTokenHeadFp32: {
      extern __shared__ float smem_all[];
      float* row_s = smem_all + (threadIdx.x >> 5) * HeadDim;
      float local_max = 0.0f;
#pragma unroll
      for (int r = 0; r < R; ++r) {
        row_s[lane + 32 * r] = vals[r];
        local_max = fmaxf(local_max, fabsf(vals[r]));
      }
      const float amax = KvWarpMax(local_max);
      const float s = amax > 0.0f ? (amax / 7.0f) : 0.0f;
      const float inv = s > 0.0f ? (1.0f / s) : 0.0f;
      __syncwarp();
      auto* dst = reinterpret_cast<uint8_t*>(cache_dev) + data_base;
      auto* s_dst = reinterpret_cast<float*>(side_dev) + side_base;
      for (int p = lane; p < HeadDim / 2; p += 32) {
        const int q0 = inv == 0.0f ? 0 : __float2int_rn(fmaxf(kInt4MinVal, fminf(kInt4MaxVal, row_s[2 * p] * inv)));
        const int q1 = inv == 0.0f ? 0 : __float2int_rn(fmaxf(kInt4MinVal, fminf(kInt4MaxVal, row_s[2 * p + 1] * inv)));
        dst[p] = static_cast<uint8_t>((q0 - kInt4MinVal) | ((q1 - kInt4MinVal) << 4));
      }
      if (lane == 0) s_dst[0] = s;
      break;
    }
    case KvSideCodec::kInt8StaticFp32: {
      auto* dst = reinterpret_cast<int8_t*>(cache_dev) + data_base;
#pragma unroll
      for (int r = 0; r < R; ++r) {
        const int d = lane + 32 * r;
        const float s = static_scale == nullptr ? 1.0f : (rt.static_per_channel ? static_scale[kv_head * HeadDim + d] : static_scale[0]);
        const float scaled = s == 0.0f ? 0.0f : (vals[r] / s);
        dst[d] = static_cast<int8_t>(__float2int_rn(fmaxf(-128.0f, fminf(127.0f, scaled))));
      }
      break;
    }
    case KvSideCodec::kFp8StaticFp32: {
      auto* dst = reinterpret_cast<uint8_t*>(cache_dev) + data_base;
#pragma unroll
      for (int r = 0; r < R; ++r) {
        const int d = lane + 32 * r;
        const float s = static_scale == nullptr ? 1.0f : (rt.static_per_channel ? static_scale[kv_head * HeadDim + d] : static_scale[0]);
        const float scaled = s == 0.0f ? 0.0f : (vals[r] / s);
        dst[d] = KvEncodeFp8E4M3(scaled);
      }
      break;
    }
    case KvSideCodec::kInt4StaticFp32: {
      extern __shared__ float smem_all[];
      float* row_s = smem_all + (threadIdx.x >> 5) * HeadDim;
#pragma unroll
      for (int r = 0; r < R; ++r) row_s[lane + 32 * r] = vals[r];
      __syncwarp();
      auto* dst = reinterpret_cast<uint8_t*>(cache_dev) + data_base;
      for (int p = lane; p < HeadDim / 2; p += 32) {
        const float s0 = static_scale == nullptr ? 1.0f : (rt.static_per_channel ? static_scale[kv_head * HeadDim + 2 * p] : static_scale[0]);
        const float s1 = static_scale == nullptr ? 1.0f : (rt.static_per_channel ? static_scale[kv_head * HeadDim + 2 * p + 1] : static_scale[0]);
        const int q0 = s0 == 0.0f ? 0 : __float2int_rn(fmaxf(kInt4MinVal, fminf(kInt4MaxVal, row_s[2 * p] / s0)));
        const int q1 = s1 == 0.0f ? 0 : __float2int_rn(fmaxf(kInt4MinVal, fminf(kInt4MaxVal, row_s[2 * p + 1] / s1)));
        dst[p] = static_cast<uint8_t>((q0 - kInt4MinVal) | ((q1 - kInt4MinVal) << 4));
      }
      break;
    }
    case KvSideCodec::kCptc4L10Bms16Fp16:
    case KvSideCodec::kCptc2L10Bms16Fp16:
    case KvSideCodec::kUnsupported:
      break;
  }
}

// ---- PagedAttention SealKV CPTC (k4v4_cptc, k4v2_cptc, k2v2_cptc) Helpers & Kernels ----

constexpr uint32_t kCptcValidRows = 0xFFFFu;
constexpr uint32_t kCptcSnapshotDirty = 1u << 16;
constexpr int32_t kCptcUnsupportedRollback = 2;

__device__ __forceinline__ uint32_t PagedWarpReduceMinU32(uint32_t v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  return __reduce_min_sync(0xffffffffu, v);
#else
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v = min(v, __shfl_xor_sync(0xffffffffu, v, off));
  return v;
#endif
}

// The physical and logical sub-block bases each fit in a nonnegative int32.
__device__ __forceinline__ uint64_t PagedCptcPackTag(int block_id, int sub_blk, int block_size, int base_pos) {
  const uint32_t slot_base = static_cast<uint32_t>(block_id) * block_size + 16 * sub_blk;
  return (static_cast<uint64_t>(slot_base) << 32) | static_cast<uint32_t>(base_pos);
}

__device__ __forceinline__ int PagedCptcPoolSlot(const PagedCptcRecentCache& w, bool is_sink,
                                                 int block_id, int sub_blk) {
  uint32_t h = static_cast<uint32_t>(block_id) ^ (static_cast<uint32_t>(sub_blk) * 0x9E3779B1u);
  h ^= h >> 16;
  h *= 0x85EBCA6Bu;
  h ^= h >> 13;
  h *= 0xC2B2AE35u;
  h ^= h >> 16;
  const uint32_t mask = static_cast<uint32_t>((is_sink ? w.sink_slots : w.ring_slots) - 1);
  return static_cast<int>(h & mask);
}

__device__ __forceinline__ uint16_t PagedCptcMeanBits(const uint8_t* side0, int64_t row_stride, int head_size) {
  if (head_size >= 64) {
    return *reinterpret_cast<const uint16_t*>(side0 + 2 + (head_size >> 5));
  }
  return static_cast<uint16_t>(side0[3]) | (static_cast<uint16_t>(side0[row_stride + 3]) << 8);
}

template <bool kSave>
__global__ void PagedCptcSnapshotKernel(KvTieredSet pools, KvFormatPagedAttentionParams p) {
  const bool is_sink = blockIdx.x < static_cast<unsigned>(p.cptc_window.sink_slots);
  const int idx = is_sink ? blockIdx.x : blockIdx.x - p.cptc_window.sink_slots;
  auto* tags = is_sink ? p.cptc_window.sink_tags : p.cptc_window.ring_tags;
  auto* masks = is_sink ? p.cptc_window.sink_valid_mask : p.cptc_window.ring_valid_mask;
  const uint64_t tag = tags[idx];
  if (tag == UINT64_MAX) return;
  const uint32_t mask = masks[idx];
  if (!(mask & kCptcValidRows) || (kSave && !(mask & kCptcSnapshotDirty))) return;
  const int slot_base = static_cast<int>(tag >> 32);
  const int page = slot_base / p.block_size;
  const int sub_block = (slot_base % p.block_size) >> 4;
  if (page >= p.num_device_blocks || (!kSave && (mask & kCptcSnapshotDirty))) {
    if (threadIdx.x == 0) tags[idx] = UINT64_MAX;
    return;
  }

  const int sub_rows = 16 * p.kv_num_heads;
  const size_t extents[] = {static_cast<size_t>(p.k_rt.data_extent), static_cast<size_t>(p.v_rt.data_extent),
                            static_cast<size_t>(p.k_rt.side_extent), static_cast<size_t>(p.v_rt.side_extent)};
  const KvTieredPools planes[] = {pools.k, pools.v, pools.k_side, pools.v_side};
  const size_t snapshot_bytes = sub_rows * (extents[0] + extents[1] + extents[2] + extents[3]);
  uint8_t* snapshot = (is_sink ? p.cptc_window.sink_packed : p.cptc_window.ring_packed) + idx * snapshot_bytes;
  bool equal = true;
#pragma unroll
  for (int plane = 0; plane < 4; ++plane) {
    const size_t extent = extents[plane];
    const size_t bytes = sub_rows * extent;
    const uint8_t* packed = planes[plane].dev + page * planes[plane].block_stride + sub_block * bytes;
    const size_t mean_end = 2 + (p.head_size >> 5);
    for (int row = threadIdx.x >> 5; row < sub_rows; row += blockDim.x >> 5) {
      const int token = row / p.kv_num_heads;
      const bool valid_row = (mask & (1u << token)) != 0;
      bool used_mean = valid_row;
      if (plane >= 2 && !valid_row) {
        const uint8_t* side0 = packed + (row - token * p.kv_num_heads) * extent;
        used_mean = (PagedCptcMeanBits(side0, p.kv_num_heads * extent, p.head_size) & 0x7FFFu) != 0;
      }
      for (size_t field = threadIdx.x & 31; field < extent; field += 32) {
        bool used = valid_row;
        if (plane >= 2 && field >= 2) {
          // A live mean can use fields beyond the valid rows, but never uses the seal marker.
          used = field < mean_end    ? used_mean
                 : p.head_size == 32 ? token <= 1
                                     : token == 0 && field < mean_end + 2;
        }
        const size_t i = row * extent + field;
        if constexpr (kSave) {
          snapshot[i] = used ? packed[i] : 0;
        } else {
          equal &= !used || snapshot[i] == packed[i];
        }
      }
    }
    snapshot += bytes;
  }
  if constexpr (kSave) {
    __syncthreads();
    if (threadIdx.x == 0) masks[idx] = mask & kCptcValidRows;
  } else {
    const bool match = __syncthreads_and(equal);
    if (!match && threadIdx.x == 0) tags[idx] = UINT64_MAX;
  }
}

__global__ void PagedCptcValidateRollbackKernel(const uint8_t* k_side_dev, const uint8_t* v_side_dev,
                                                const int32_t* block_table,
                                                const int32_t* past_seqlens, const int32_t* cu_q,
                                                const int32_t* seq_valid, KvFormatPagedAttentionParams p,
                                                int32_t* err_flag) {
  const int b = blockIdx.x * blockDim.x + threadIdx.x;
  if (b >= p.batch_size || (seq_valid && !seq_valid[b]) || cu_q[b] == cu_q[b + 1]) return;
  const int past = past_seqlens[b];
  const int retained = past & 15;
  if (past <= 0 || !retained || past / p.block_size >= p.max_num_blocks_per_seq) return;
  const int page = block_table[static_cast<int64_t>(b) * p.max_num_blocks_per_seq + past / p.block_size];
  // The destination of the append must be device resident.
  if (page < 0 || page >= p.num_device_blocks) return;
  const int sub_block = (past % p.block_size) >> 4;
  const int sub_base = past - retained;
  const bool is_sink = sub_base < p.cptc_window.sink_tokens;
  const int slots = is_sink ? p.cptc_window.sink_slots : p.cptc_window.ring_slots;
  if (slots > 0) {
    const int idx = PagedCptcPoolSlot(p.cptc_window, is_sink, page, sub_block);
    const auto* tags = is_sink ? p.cptc_window.sink_tags : p.cptc_window.ring_tags;
    const auto* masks = is_sink ? p.cptc_window.sink_valid_mask : p.cptc_window.ring_valid_mask;
    const uint32_t keep = (1u << retained) - 1u;
    if (tags[idx] == PagedCptcPackTag(page, sub_block, p.block_size, sub_base) && (masks[idx] & keep) == keep) return;
  }

  // A nonzero mean could only have been written with all 16 rows present. Without the retained BF16 rows,
  // there is no way to undo its dependence on the suffix. Zero-mean per-token fallback rows are safe.
  const int64_t k_stride = static_cast<int64_t>(p.kv_num_heads) * p.k_rt.side_extent;
  const int64_t v_stride = static_cast<int64_t>(p.kv_num_heads) * p.v_rt.side_extent;
  const int64_t slot_start = static_cast<int64_t>(page) * p.block_size + 16 * sub_block;
  const auto* k_side = k_side_dev + slot_start * k_stride;
  const auto* v_side = v_side_dev + slot_start * v_stride;
  for (int h = 0; h < p.kv_num_heads; ++h) {
    if ((PagedCptcMeanBits(k_side + h * p.k_rt.side_extent, k_stride, p.head_size) & 0x7FFFu) ||
        (PagedCptcMeanBits(v_side + h * p.v_rt.side_extent, v_stride, p.head_size) & 0x7FFFu)) {
      atomicExch(err_flag, kCptcUnsupportedRollback);
      atomicExch(p.cptc_rollback, 1);
      return;
    }
  }
}

// Strided paged BMS side-plane layout for a 16-token sub-block (base_slot = slot_in_block & ~15):
//   row(t) = side_block + ((base_slot + t) * kv_num_heads + kv_head) * side_extent
//   row(t)[0..1]                 = __half a_t (per-token residual scale)
//   row(t)[2 .. 2 + D/32 - 1]    = bytes [t*(D/32) .. (t+1)*(D/32)-1] of packed INT4 offset-binary mean u
//   m_h (__half mean scale):
//     D >= 64: row(0)[2 + D/32 .. 3 + D/32]
//     D == 32: low byte at row(0)[3], high byte at row(1)[3]
__device__ __forceinline__ float PagedCptcReadBmsDim(const uint8_t* data_block,
                                                     const uint8_t* side_block,
                                                     int slot_in_block,
                                                     int kv_head,
                                                     int kv_num_heads,
                                                     int head_size,
                                                     int channel,
                                                     const KvFormatSideRuntime& rt) {
  const int64_t row_in_block = static_cast<int64_t>(slot_in_block) * kv_num_heads + kv_head;
  const uint8_t* code_row = data_block + row_in_block * rt.data_extent;
  uint32_t w = 0u;
  if (rt.codec == KvSideCodec::kCptc4L10Bms16Fp16) {
    const int d0 = channel;
    const int d1 = (channel + 1) & (head_size - 1);
    const int d2 = (channel + 2) & (head_size - 1);
    const uint32_t n0 = (code_row[d0 >> 1] >> ((d0 & 1) * 4)) & 0xFu;
    const uint32_t n1 = (code_row[d1 >> 1] >> ((d1 & 1) * 4)) & 0xFu;
    const uint32_t n2 = (code_row[d2 >> 1] >> ((d2 & 1) * 4)) & 0x3u;
    w = n0 | (n1 << 4) | (n2 << 8);
  } else {
    const int d0 = channel;
    const int d1 = (channel + 1) & (head_size - 1);
    const int d2 = (channel + 2) & (head_size - 1);
    const int d3 = (channel + 3) & (head_size - 1);
    const int d4 = (channel + 4) & (head_size - 1);
    const uint32_t s0 = (code_row[d0 >> 2] >> ((d0 & 3) * 2)) & 0x3u;
    const uint32_t s1 = (code_row[d1 >> 2] >> ((d1 & 3) * 2)) & 0x3u;
    const uint32_t s2 = (code_row[d2 >> 2] >> ((d2 & 3) * 2)) & 0x3u;
    const uint32_t s3 = (code_row[d3 >> 2] >> ((d3 & 3) * 2)) & 0x3u;
    const uint32_t s4 = (code_row[d4 >> 2] >> ((d4 & 3) * 2)) & 0x3u;
    w = s0 | (s1 << 2) | (s2 << 4) | (s3 << 6) | (s4 << 8);
  }

  const uint8_t* my_side = side_block + row_in_block * rt.side_extent;
  const float a = __half2float(*reinterpret_cast<const __half*>(my_side));

  const int base_slot = slot_in_block & ~15;
  const int64_t sub_row0 = static_cast<int64_t>(base_slot) * kv_num_heads + kv_head;
  const int64_t row_stride = static_cast<int64_t>(kv_num_heads) * rt.side_extent;
  const uint8_t* side0 = side_block + sub_row0 * rt.side_extent;
  const int u_bytes_per_slot = head_size >> 5;  // D / 32 in {1, 2, 4, 8}
  const float m = __half2float(__ushort_as_half(PagedCptcMeanBits(side0, row_stride, head_size)));
  const int u_byte_idx = channel >> 1;
  const int u_slot = u_byte_idx / u_bytes_per_slot;
  const int u_in_slot = u_byte_idx - u_slot * u_bytes_per_slot;
  const uint8_t u_byte = side0[static_cast<int64_t>(u_slot) * row_stride + 2 + u_in_slot];
  const int u = (u_byte >> ((channel & 1) * 4)) & 0xF;
  return fmaf(a, KvSealKvCptcL10Value(w), m * static_cast<float>(u - 8));
}

__device__ __forceinline__ bool PagedCptcTryReadWindow(const PagedCptcRecentCache& w,
                                                       bool is_val,
                                                       int block_id,
                                                       int slot_in_block,
                                                       int block_size,
                                                       int pos,
                                                       int kv_head,
                                                       int kv_num_heads,
                                                       int head_size,
                                                       int channel,
                                                       float& out_val) {
  if (!w.read_window) return false;
  const bool is_sink = pos < w.sink_tokens;
  const int pool_slots = is_sink ? w.sink_slots : w.ring_slots;
  if (pool_slots <= 0) return false;
  const int sub_blk = slot_in_block >> 4;
  const int slot_in_sub = slot_in_block & 15;
  const int idx = PagedCptcPoolSlot(w, is_sink, block_id, sub_blk);
  const uint64_t* tags = is_sink ? w.sink_tags : w.ring_tags;
  const uint32_t* masks = is_sink ? w.sink_valid_mask : w.ring_valid_mask;
  if (tags[idx] != PagedCptcPackTag(block_id, sub_blk, block_size, pos & ~15) ||
      ((masks[idx] & (1u << slot_in_sub)) == 0u)) {
    return false;
  }
  const __nv_bfloat16* buf = reinterpret_cast<const __nv_bfloat16*>(
      is_sink ? (is_val ? w.sink_v : w.sink_k) : (is_val ? w.ring_v : w.ring_k));
  const int64_t off = (((static_cast<int64_t>(idx) * 16 + slot_in_sub) * kv_num_heads) + kv_head) * head_size + channel;
  out_val = __bfloat162float(buf[off]);
  return true;
}

// Warp-level L=10 tail-biting Viterbi encoder for ONE normalized FP16 row (HeadDim in {32, 64, 128, 256}).
// Used both by single-token partial-block fallback and by 16-token BMS block sealing.
template <int HeadDim, int kBits>
__device__ __forceinline__ void PagedCptcViterbiEncodeRowWarp(const __half* w_norm,
                                                              __half* w_cost,
                                                              uint8_t* w_bp,
                                                              uint8_t* w_pack,
                                                              int lane) {
  const __half h_zero = __ushort_as_half(0u);
  const __half h_inf = __ushort_as_half(0x7C00u);
  if constexpr (kBits == 4) {
    __half2 cb_h2[16];
#pragma unroll
    for (int p = 0; p < 16; ++p) {
      cb_h2[p] = __floats2half2_rn(KvSealKvCptcL10Value(static_cast<uint32_t>((lane << 4) | p)),
                                   KvSealKvCptcL10Value(static_cast<uint32_t>(((lane + 32) << 4) | p)));
    }
    const int quad_base = (lane & 3) * 16;
    auto step4 = [&](__half x_h, uint8_t* bp_row) {
      const uint4 v0 = *reinterpret_cast<const uint4*>(w_cost + quad_base);
      const uint4 v1 = *reinterpret_cast<const uint4*>(w_cost + quad_base + 8);
      const uint32_t A[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
      const __half2 x_h2 = __half2half2(x_h);
      uint32_t best0 = 0xFFFFFFFFu;
      uint32_t best1 = 0xFFFFFFFFu;
#pragma unroll
      for (int p = 0; p < 16; ++p) {
        const __half2 a_pair = *reinterpret_cast<const __half2*>(&A[p >> 1]);
        const __half2 prev_h2 = (p & 1) ? __high2half2(a_pair) : __low2half2(a_pair);
        const __half2 d = __hsub2(x_h2, cb_h2[p]);
        const __half2 tot = __hfma2(d, d, prev_h2);
        const uint32_t bits = *reinterpret_cast<const uint32_t*>(&tot);
        best0 = min(best0, ((bits & 0xFFFFu) << 4) | static_cast<uint32_t>(p));
        best1 = min(best1, ((bits >> 16) << 4) | static_cast<uint32_t>(p));
      }
      if (bp_row != nullptr) {
        bp_row[lane] = static_cast<uint8_t>(((best1 & 0xFu) << 4) | (best0 & 0xFu));
      }
      __syncwarp();
      w_cost[lane] = __ushort_as_half(static_cast<uint16_t>(best0 >> 4));
      w_cost[lane + 32] = __ushort_as_half(static_cast<uint16_t>(best1 >> 4));
      __syncwarp();
    };
    constexpr int kWarm = 8;
    w_cost[lane] = h_zero;
    w_cost[lane + 32] = h_zero;
    __syncwarp();
    for (int d = HeadDim - kWarm; d < HeadDim; ++d) step4(w_norm[d], nullptr);
    for (int d = 0; d < kWarm; ++d) step4(w_norm[d], w_bp + d * 32);
    const uint32_t k0 = (static_cast<uint32_t>(__half_as_ushort(w_cost[lane])) << 6) | static_cast<uint32_t>(lane);
    const uint32_t k1 =
        (static_cast<uint32_t>(__half_as_ushort(w_cost[lane + 32])) << 6) | static_cast<uint32_t>(lane + 32);
    const int best_s = static_cast<int>(PagedWarpReduceMinU32(min(k0, k1)) & 63u);
    int s_star = 0;
    if (lane == 0) {
      int s = best_s;
      for (int d = kWarm - 1; d >= 0; --d) {
        const uint8_t pb = w_bp[d * 32 + (s & 31)];
        const int p = (s >= 32) ? (pb >> 4) : (pb & 0xF);
        s = ((s & 3) << 4) | p;
      }
      s_star = s;
    }
    s_star = __shfl_sync(0xffffffffu, s_star, 0);
    w_cost[lane] = (lane == s_star) ? h_zero : h_inf;
    w_cost[lane + 32] = ((lane + 32) == s_star) ? h_zero : h_inf;
    __syncwarp();
    for (int d = 0; d < HeadDim; ++d) step4(w_norm[d], w_bp + d * 32);
    if (lane == 0) {
      int s = s_star;
      for (int b = (HeadDim / 2) - 1; b >= 0; --b) {
        const uint8_t pb1 = w_bp[(2 * b + 1) * 32 + (s & 31)];
        const int p1 = (s >= 32) ? (pb1 >> 4) : (pb1 & 0xF);
        s = ((s & 3) << 4) | p1;
        const uint8_t pb0 = w_bp[(2 * b) * 32 + (s & 31)];
        const int p0 = (s >= 32) ? (pb0 >> 4) : (pb0 & 0xF);
        s = ((s & 3) << 4) | p0;
        w_pack[b] = static_cast<uint8_t>((p0 & 0xF) | ((p1 & 0xF) << 4));
      }
    }
    __syncwarp();
  } else {
    const int k0 = 2 * lane;
    const int k1 = k0 + 1;
    __half2 cb_lo[2][4];
    __half2 cb_hi[2][4];
#pragma unroll
    for (int m = 0; m < 2; ++m) {
      const int k = k0 + m;
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        cb_lo[m][p] = __floats2half2_rn(KvSealKvCptcL10Value(static_cast<uint32_t>((k << 2) | p)),
                                        KvSealKvCptcL10Value(static_cast<uint32_t>(((k + 64) << 2) | p)));
        cb_hi[m][p] = __floats2half2_rn(KvSealKvCptcL10Value(static_cast<uint32_t>(((k + 128) << 2) | p)),
                                        KvSealKvCptcL10Value(static_cast<uint32_t>(((k + 192) << 2) | p)));
      }
    }
    auto step2 = [&](__half x_h, uint8_t* bp_row) {
      const uint4 av4 = *reinterpret_cast<const uint4*>(w_cost + 4 * k0);
      const uint2 av[2] = {make_uint2(av4.x, av4.y), make_uint2(av4.z, av4.w)};
      const __half2 x_h2 = __half2half2(x_h);
      uint32_t oa[2], ob[2], oc[2], od[2];
      uint8_t bp_pair[2];
#pragma unroll
      for (int m = 0; m < 2; ++m) {
        uint32_t ba = 0xFFFFFFFFu, bb = 0xFFFFFFFFu, bc = 0xFFFFFFFFu, bd = 0xFFFFFFFFu;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
          const uint32_t pu = (p < 2) ? av[m].x : av[m].y;
          const __half2 ph2 = *reinterpret_cast<const __half2*>(&pu);
          const __half2 prev_h2 = (p & 1) ? __high2half2(ph2) : __low2half2(ph2);
          const __half2 d0 = __hsub2(x_h2, cb_lo[m][p]);
          const __half2 t0 = __hfma2(d0, d0, prev_h2);
          const __half2 d1 = __hsub2(x_h2, cb_hi[m][p]);
          const __half2 t1 = __hfma2(d1, d1, prev_h2);
          const uint32_t u0 = *reinterpret_cast<const uint32_t*>(&t0);
          const uint32_t u1 = *reinterpret_cast<const uint32_t*>(&t1);
          ba = min(ba, ((u0 & 0xFFFFu) << 2) | static_cast<uint32_t>(p));
          bb = min(bb, ((u0 >> 16) << 2) | static_cast<uint32_t>(p));
          bc = min(bc, ((u1 & 0xFFFFu) << 2) | static_cast<uint32_t>(p));
          bd = min(bd, ((u1 >> 16) << 2) | static_cast<uint32_t>(p));
        }
        oa[m] = ba >> 2;
        ob[m] = bb >> 2;
        oc[m] = bc >> 2;
        od[m] = bd >> 2;
        bp_pair[m] = static_cast<uint8_t>((ba & 3u) | ((bb & 3u) << 2) | ((bc & 3u) << 4) | ((bd & 3u) << 6));
      }
      if (bp_row != nullptr) {
        *reinterpret_cast<uint16_t*>(bp_row + k0) =
            static_cast<uint16_t>(static_cast<uint32_t>(bp_pair[0]) | (static_cast<uint32_t>(bp_pair[1]) << 8));
      }
      __syncwarp();
      *reinterpret_cast<uint32_t*>(w_cost + k0) = oa[0] | (oa[1] << 16);
      *reinterpret_cast<uint32_t*>(w_cost + k0 + 64) = ob[0] | (ob[1] << 16);
      *reinterpret_cast<uint32_t*>(w_cost + k0 + 128) = oc[0] | (oc[1] << 16);
      *reinterpret_cast<uint32_t*>(w_cost + k0 + 192) = od[0] | (od[1] << 16);
      __syncwarp();
    };
    constexpr int kWarm = 16;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      w_cost[k0 + 64 * q] = h_zero;
      w_cost[k1 + 64 * q] = h_zero;
    }
    __syncwarp();
    for (int d = HeadDim - kWarm; d < HeadDim; ++d) step2(w_norm[d], nullptr);
    for (int d = 0; d < kWarm; ++d) step2(w_norm[d], w_bp + d * 64);
    uint32_t local_best = 0xFFFFFFFFu;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int sa = k0 + 64 * q;
      const int sb = k1 + 64 * q;
      local_best = min(local_best, (static_cast<uint32_t>(__half_as_ushort(w_cost[sa])) << 8) | static_cast<uint32_t>(sa));
      local_best = min(local_best, (static_cast<uint32_t>(__half_as_ushort(w_cost[sb])) << 8) | static_cast<uint32_t>(sb));
    }
    const int best_s = static_cast<int>(PagedWarpReduceMinU32(local_best) & 255u);
    int s_star = 0;
    if (lane == 0) {
      int s = best_s;
      for (int d = kWarm - 1; d >= 0; --d) {
        const int p = (w_bp[d * 64 + (s & 63)] >> ((s >> 6) * 2)) & 3;
        s = ((s & 63) << 2) | p;
      }
      s_star = s;
    }
    s_star = __shfl_sync(0xffffffffu, s_star, 0);
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int sa = k0 + 64 * q;
      const int sb = k1 + 64 * q;
      w_cost[sa] = (sa == s_star) ? h_zero : h_inf;
      w_cost[sb] = (sb == s_star) ? h_zero : h_inf;
    }
    __syncwarp();
    for (int d = 0; d < HeadDim; ++d) step2(w_norm[d], w_bp + d * 64);
    if (lane == 0) {
      int s = s_star;
      for (int b = (HeadDim / 4) - 1; b >= 0; --b) {
        const int p3 = (w_bp[(4 * b + 3) * 64 + (s & 63)] >> ((s >> 6) * 2)) & 3;
        s = ((s & 63) << 2) | p3;
        const int p2 = (w_bp[(4 * b + 2) * 64 + (s & 63)] >> ((s >> 6) * 2)) & 3;
        s = ((s & 63) << 2) | p2;
        const int p1 = (w_bp[(4 * b + 1) * 64 + (s & 63)] >> ((s >> 6) * 2)) & 3;
        s = ((s & 63) << 2) | p1;
        const int p0 = (w_bp[(4 * b + 0) * 64 + (s & 63)] >> ((s >> 6) * 2)) & 3;
        s = ((s & 63) << 2) | p0;
        w_pack[b] = static_cast<uint8_t>(p0 | (p1 << 2) | (p2 << 4) | (p3 << 6));
      }
    }
    __syncwarp();
  }
}

template <bool kCommit>
__global__ void PagedCptcCopyWindowTagsKernel(PagedCptcRecentCache source, PagedCptcRecentCache destination,
                                              const int32_t* rollback) {
  const int slot = blockIdx.x * blockDim.x + threadIdx.x;
  if (slot >= source.sink_slots + source.ring_slots || (kCommit && *rollback != 0)) return;
  const bool sink = slot < source.sink_slots;
  const int index = sink ? slot : slot - source.sink_slots;
  const uint64_t tag = (sink ? source.sink_tags : source.ring_tags)[index];
  (sink ? destination.sink_tags : destination.ring_tags)[index] = tag;
  (sink ? destination.sink_valid_mask : destination.ring_valid_mask)[index] =
      tag == UINT64_MAX ? 0u : (sink ? source.sink_valid_mask : source.ring_valid_mask)[index];
}

// Pass 1 (once per K+V append): reset tagged window entries for any touched sub-block starting at slot 0
// (either in Sink pos < sink_tokens, or in the last 256 tokens of the sequence for Ring, or any partial sub-block).
__global__ void PagedCptcPrepareWindowTagsKernel(const int32_t* __restrict__ block_table,
                                                 const int32_t* __restrict__ past_seqlens,
                                                 const int32_t* __restrict__ cu_q,
                                                 const int32_t* __restrict__ seq_valid,
                                                 const int32_t* __restrict__ slot_mapping,
                                                 int batch_size,
                                                 int token_count,
                                                 int block_size,
                                                 int dev_num_slots,
                                                 int max_blocks_per_seq,
                                                 PagedCptcRecentCache win,
                                                 int32_t* __restrict__ err_flag) {
  const int token = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (token >= token_count) return;
  const int b = KvFindBatch(token, cu_q, batch_size);
  if (b < 0 || (seq_valid != nullptr && seq_valid[b] == 0)) return;
  const int past_len = past_seqlens[b];
  const int pos = past_len + (token - cu_q[b]);
  const bool is_sub_start = (pos & 15) == 0;
  const bool is_mid_resume = (token == cu_q[b]) && ((past_len & 15) != 0);
  if (!is_sub_start && !is_mid_resume) return;

  const int slot = KvResolveWriteSlot(token, slot_mapping, block_table, past_seqlens, cu_q, seq_valid,
                                      batch_size, max_blocks_per_seq, block_size);
  if (slot < 0) return;
  if (slot >= dev_num_slots) {
    if (err_flag != nullptr) atomicExch(err_flag, 1);
    return;
  }
  const int block_id = slot / block_size;
  const int sub_blk = (slot % block_size) >> 4;
  const int sub_base = pos & ~15;
  const int new_len = past_len + (cu_q[b + 1] - cu_q[b]);
  const bool in_sink = sub_base < win.sink_tokens;
  const uint64_t full_tag = PagedCptcPackTag(block_id, sub_blk, block_size, sub_base);

  if (!is_sub_start) {
    // Mid-sub-block append (or speculative rollback into an existing sub-block): trim any valid bits >= (past_len & 15).
    const int pool_slots = in_sink ? win.sink_slots : win.ring_slots;
    if (pool_slots <= 0) return;
    const int idx = PagedCptcPoolSlot(win, in_sink, block_id, sub_blk);
    const uint64_t* tags = in_sink ? win.sink_tags : win.ring_tags;
    uint32_t* masks = in_sink ? win.sink_valid_mask : win.ring_valid_mask;
    if (tags[idx] == full_tag) {
      atomicAnd(&masks[idx], (1u << (past_len & 15)) - 1u);
    }
    return;
  }

  const bool in_tail_ring = sub_base >= (new_len - 256);
  const bool is_partial = (sub_base + 15) >= new_len;
  if (!in_sink && !in_tail_ring && !is_partial) {
    // Interior rewritten physical block: invalidate any stale ring entry belonging to this (block_id, sub_blk).
    if (win.ring_slots > 0) {
      const int idx = PagedCptcPoolSlot(win, false, block_id, sub_blk);
      const uint64_t old = win.ring_tags[idx];
      if (old != UINT64_MAX && (old >> 32) == (full_tag >> 32)) {
        atomicCAS(reinterpret_cast<unsigned long long*>(&win.ring_tags[idx]),
                  static_cast<unsigned long long>(old),
                  static_cast<unsigned long long>(UINT64_MAX));
      }
    }
    return;
  }

  const int pool_slots = in_sink ? win.sink_slots : win.ring_slots;
  if (pool_slots <= 0) return;
  const int idx = PagedCptcPoolSlot(win, in_sink, block_id, sub_blk);
  uint64_t* tags = in_sink ? win.sink_tags : win.ring_tags;
  uint32_t* masks = in_sink ? win.sink_valid_mask : win.ring_valid_mask;
  atomicExch(reinterpret_cast<unsigned long long*>(&tags[idx]), static_cast<unsigned long long>(full_tag));
  atomicExch(&masks[idx], 0u);
}

template <int HeadDim, int kBits>
constexpr size_t PagedCptcPerWarpBytes() {
  constexpr int kCostElems = kBits == 4 ? 64 : 256;
  constexpr int kBpCols = kBits == 4 ? 32 : 64;
  constexpr int kPackBytes = (HeadDim * kBits) / 8;
  constexpr size_t raw = HeadDim * sizeof(__half) + kCostElems * sizeof(__half) +
                         HeadDim * kBpCols * sizeof(uint8_t) + kPackBytes * sizeof(uint8_t);
  return (raw + 15U) & ~size_t{15U};
}

template <int HeadDim, int kBits, int kWarps>
constexpr size_t PagedCptcPartialSmemBytes() {
  return static_cast<size_t>(kWarps) * PagedCptcPerWarpBytes<HeadDim, kBits>();
}

// Pass 2 (per side): handles boundary/partial tokens (those NOT inside a complete 16-token sub-block contained
// entirely in `src`). Stores rotated BF16 into tagged Sink/Ring entry and writes per-token fallback CPTC (mu=0)
// for partial tail sub-blocks so the paged cache is always self-contained.
template <typename T, int HeadDim, int kBits, int kWarps>
__global__ void PagedCptcAppendBoundaryKernel(const T* __restrict__ src,
                                              void* __restrict__ cache_dev,
                                              void* __restrict__ side_dev,
                                              const int32_t* __restrict__ block_table,
                                              const int32_t* __restrict__ past_seqlens,
                                              const int32_t* __restrict__ cu_q,
                                              const int32_t* __restrict__ seq_valid,
                                              const int32_t* __restrict__ slot_mapping,
                                              int batch_size,
                                              int token_count,
                                              int kv_num_heads,
                                              int block_size,
                                              int dev_num_slots,
                                              int max_blocks_per_seq,
                                              int src_stride,
                                              int side_extent,
                                              bool is_val,
                                              bool update_mask,
                                              PagedCptcRecentCache win,
                                              const int32_t* rollback,
                                              int32_t* __restrict__ err_flag) {
  if (rollback && *rollback) return;
  constexpr int R = HeadDim / 32;
  constexpr int kDataExt = (HeadDim * kBits) / 8;
  constexpr int kCostElems = kBits == 4 ? 64 : 256;
  constexpr int kBpCols = kBits == 4 ? 32 : 64;
  const int warp_in_cta = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int warp_global = static_cast<int>(blockIdx.x) * kWarps + warp_in_cta;
  if (warp_global >= token_count * kv_num_heads) return;

  const int token = warp_global / kv_num_heads;
  const int kv_head = warp_global - token * kv_num_heads;
  const int b = KvFindBatch(token, cu_q, batch_size);
  if (b < 0 || (seq_valid != nullptr && seq_valid[b] == 0)) return;
  const int past_len = past_seqlens[b];
  const int q_len = cu_q[b + 1] - cu_q[b];
  const int new_len = past_len + q_len;
  const int pos = past_len + (token - cu_q[b]);
  const int sub_base = pos & ~15;

  // Interior full 16-token sub-blocks contained in `src` are handled directly by PagedCptcSealSubBlocksKernel.
  if (sub_base >= past_len && (sub_base + 15) < new_len) return;

  int slot = 0;
  if (lane == 0) {
    slot = KvResolveWriteSlot(token, slot_mapping, block_table, past_seqlens, cu_q, seq_valid,
                              batch_size, max_blocks_per_seq, block_size);
  }
  slot = __shfl_sync(0xffffffffu, slot, 0);
  if (slot < 0) return;
  if (slot >= dev_num_slots) {
    if (lane == 0 && err_flag != nullptr) atomicExch(err_flag, 1);
    return;
  }

  const T* row_src = src + static_cast<int64_t>(token) * src_stride + static_cast<int64_t>(kv_head) * HeadDim;
  float vals[R];
#pragma unroll
  for (int r = 0; r < R; ++r) vals[r] = static_cast<float>(row_src[lane + 32 * r]);
  KvRhtForwardWarp<HeadDim>(vals, lane);

  const int block_id = slot / block_size;
  const int slot_in_block = slot - block_id * block_size;
  const int sub_blk = slot_in_block >> 4;
  const int slot_in_sub = slot_in_block & 15;
  const bool is_sink = pos < win.sink_tokens;
  const int pool_slots = is_sink ? win.sink_slots : win.ring_slots;
  const uint64_t full_tag = PagedCptcPackTag(block_id, sub_blk, block_size, sub_base);
  if (pool_slots > 0) {
    const int idx = PagedCptcPoolSlot(win, is_sink, block_id, sub_blk);
    const uint64_t* tags = is_sink ? win.sink_tags : win.ring_tags;
    if (tags[idx] == full_tag) {
      __nv_bfloat16* wbuf = reinterpret_cast<__nv_bfloat16*>(
          is_sink ? (is_val ? win.sink_v : win.sink_k) : (is_val ? win.ring_v : win.ring_k));
      __nv_bfloat16* dst_w = wbuf + ((((static_cast<int64_t>(idx) * 16 + slot_in_sub) * kv_num_heads) + kv_head) * HeadDim);
#pragma unroll
      for (int r = 0; r < R; ++r) dst_w[lane + 32 * r] = __float2bfloat16(vals[r]);
      if (kv_head == 0 && lane == 0) {
        uint32_t* masks = is_sink ? win.sink_valid_mask : win.ring_valid_mask;
        atomicOr(&masks[idx], (update_mask ? 1u << slot_in_sub : 0u) | kCptcSnapshotDirty);
      }
    }
  }

  // Always write a valid per-token CPTC row for boundary tokens so the paged cache remains self-contained
  // even if the window entry is evicted or resized before Pass 3 seals the completed 16-token sub-block.
  {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    constexpr size_t kPerWarp = PagedCptcPerWarpBytes<HeadDim, kBits>();
    unsigned char* ws = smem_raw + warp_in_cta * kPerWarp;
    __half* w_norm = reinterpret_cast<__half*>(ws);
    __half* w_cost = w_norm + HeadDim;
    uint8_t* w_bp = reinterpret_cast<uint8_t*>(w_cost + kCostElems);
    uint8_t* w_pack = w_bp + HeadDim * kBpCols;

    const int64_t row_index = static_cast<int64_t>(slot) * kv_num_heads + kv_head;
    const int base_global_slot = block_id * block_size + (sub_blk * 16);
    const int64_t row_stride = static_cast<int64_t>(kv_num_heads) * side_extent;
    uint8_t* side0 =
        reinterpret_cast<uint8_t*>(side_dev) + (static_cast<int64_t>(base_global_slot) * kv_num_heads + kv_head) * side_extent;
    const int u_bytes_per_slot = HeadDim >> 5;

    // Only a sub-block that began before this append can have a live mean.
    float existing_m = 0.0f;
    if (sub_base < past_len) {
      existing_m = __half2float(__ushort_as_half(PagedCptcMeanBits(side0, row_stride, HeadDim)));
      if (existing_m != 0.0f) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
          const int ch = lane + 32 * r;
          const int u_byte_idx = ch >> 1;
          const int u_slot = u_byte_idx / u_bytes_per_slot;
          const int u_in_slot = u_byte_idx - u_slot * u_bytes_per_slot;
          const uint8_t u_byte = side0[static_cast<int64_t>(u_slot) * row_stride + 2 + u_in_slot];
          const int u_val = (u_byte >> ((ch & 1) * 4)) & 0xF;
          vals[r] -= existing_m * static_cast<float>(u_val - 8);
        }
      }
    }

    const auto [a_h, inv_a] = KvCptcResidualScale(vals);
#pragma unroll
    for (int r = 0; r < R; ++r) w_norm[lane + 32 * r] = KvCptcNormalizeResidual(vals[r], inv_a);
    __syncwarp();
    PagedCptcViterbiEncodeRowWarp<HeadDim, kBits>(w_norm, w_cost, w_bp, w_pack, lane);

    uint8_t* dst_row = reinterpret_cast<uint8_t*>(cache_dev) + row_index * kDataExt;
    for (int i = lane; i < kDataExt; i += 32) dst_row[i] = w_pack[i];

    uint8_t* side_row = reinterpret_cast<uint8_t*>(side_dev) + row_index * side_extent;
    if (lane == 0) {
      *reinterpret_cast<__half*>(side_row) = a_h;
      if (existing_m == 0.0f) {
        for (int u = 0; u < u_bytes_per_slot; ++u) side_row[2 + u] = 0x88u;  // zero offset-binary mean
        if (slot_in_sub == 0) {
          if constexpr (HeadDim >= 64) {
            *reinterpret_cast<__half*>(side_row + 2 + u_bytes_per_slot) = __ushort_as_half(0u);
          } else {
            // HeadDim == 32 splits m_h across slot 0 byte 3 (low) and slot 1 byte 3 (high); zero both.
            side_row[3] = 0u;
            side_row[row_stride + 3] = 0u;
          }
        }
      }
    }
    __syncwarp();
  }
}

template <int HeadDim, int kBits, int kWarps>
constexpr size_t PagedCptcSealSmemBytes() {
  return static_cast<size_t>(16) * HeadDim * sizeof(__nv_bfloat16) +  // sBlock (16-byte aligned)
         static_cast<size_t>(HeadDim) * sizeof(float) +               // sMuHat (16-byte aligned)
         static_cast<size_t>(kWarps) * PagedCptcPerWarpBytes<HeadDim, kBits>();
}

// Pass 3 (per side): seals every 16-token sub-block whose slot 15 (`(pos & 15) == 15`) is written in this call!
// - Full sub-blocks inside `src`: reads directly from `src` (collision-free for any prefill length!) and populates
//   tagged Sink/Ring if in Sink or last 256 tokens.
// - Boundary sub-blocks started in an earlier call: reads all 16 rotated BF16 rows from the tagged Sink/Ring entry.
// - An incomplete sub-block truncated by rollback: writes zero-mean packed rows from the live window.
template <typename T, int HeadDim, int kBits, int kWarps>
__global__ void __launch_bounds__(32 * kWarps, 1) PagedCptcSealSubBlocksKernel(
    const T* __restrict__ src,
    void* __restrict__ cache_dev,
    void* __restrict__ side_dev,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ past_seqlens,
    const int32_t* __restrict__ cu_q,
    const int32_t* __restrict__ seq_valid,
    const int32_t* __restrict__ slot_mapping,
    int batch_size,
    int token_count,
    int kv_num_heads,
    int block_size,
    int dev_num_slots,
    int max_blocks_per_seq,
    int src_stride,
    int side_extent,
    bool is_val,
    bool update_mask,
    PagedCptcRecentCache win,
    const int32_t* rollback,
    int32_t* __restrict__ err_flag) {
  if (rollback && *rollback) return;
  constexpr int kThreads = 32 * kWarps;
  constexpr int R = HeadDim / 32;
  constexpr int kDataExt = (HeadDim * kBits) / 8;
  constexpr int kCostElems = kBits == 4 ? 64 : 256;
  constexpr int kBpCols = kBits == 4 ? 32 : 64;

  const int kv_head = static_cast<int>(blockIdx.y);
  // Row b starts at cu_q[b] / 16 + b, reserving room for one partial sub-block per row.
  const auto row_start = [=](int b) { return static_cast<int64_t>(cu_q[b]) / 16 + b; };
  const int64_t block = blockIdx.x;
  int b = 0, hi = batch_size;
  while (b + 1 < hi) {
    const int mid = b + (hi - b) / 2;
    if (row_start(mid) <= block) {
      b = mid;
    } else {
      hi = mid;
    }
  }
  if (seq_valid != nullptr && seq_valid[b] == 0) return;
  const int past_len = past_seqlens[b];
  const int q_len = cu_q[b + 1] - cu_q[b];
  const int64_t row_block = block - row_start(b);
  const int64_t full_end = row_block * 16 + 15 - (past_len & 15);
  const bool repair_partial = row_block == 0 && (past_len & 15) != 0 && q_len <= full_end;
  const int64_t q_offset = repair_partial ? static_cast<int64_t>(q_len) - 1 : full_end;
  if (q_offset < 0 || q_offset >= q_len || cu_q[b] + q_offset >= token_count) return;
  const int token_end = cu_q[b] + static_cast<int>(q_offset);
  const int new_len = past_len + q_len;
  const int pos_end = past_len + static_cast<int>(q_offset);

  const int pos_base = pos_end & ~15;
  const int rows = pos_end - pos_base + 1;
  const int slot_end = KvResolveWriteSlot(token_end, slot_mapping, block_table, past_seqlens, cu_q, seq_valid,
                                          batch_size, max_blocks_per_seq, block_size);
  if (slot_end < 0) return;
  if (slot_end >= dev_num_slots) {
    if (threadIdx.x == 0 && err_flag != nullptr) atomicExch(err_flag, 1);
    return;
  }
  const int block_id = slot_end / block_size;
  const int slot_in_block_end = slot_end - block_id * block_size;
  const int sub_blk = slot_in_block_end >> 4;
  const int base_slot_in_block = sub_blk * 16;
  const int base_global_slot = block_id * block_size + base_slot_in_block;
  const int64_t row_stride = static_cast<int64_t>(kv_num_heads) * side_extent;
  uint8_t* side0 =
      reinterpret_cast<uint8_t*>(side_dev) + (static_cast<int64_t>(base_global_slot) * kv_num_heads + kv_head) * side_extent;
  if (repair_partial && !(PagedCptcMeanBits(side0, row_stride, HeadDim) & 0x7FFFu)) return;

  const bool from_src = pos_base >= past_len;
  const bool is_sink = pos_base < win.sink_tokens;
  const bool populate_win = from_src && (is_sink || pos_base >= (new_len - 256));
  const int pool_slots = is_sink ? win.sink_slots : win.ring_slots;

  extern __shared__ __align__(16) unsigned char smem_raw[];
  __nv_bfloat16* sBlock = reinterpret_cast<__nv_bfloat16*>(smem_raw);
  float* sMuHat = reinterpret_cast<float*>(sBlock + 16 * HeadDim);
  unsigned char* warp_ws_base = reinterpret_cast<unsigned char*>(sMuHat + HeadDim);

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const uint64_t full_tag = PagedCptcPackTag(block_id, sub_blk, block_size, pos_base);
  if (from_src) {
    const int tok_base = token_end - 15;
    int idx = (populate_win && pool_slots > 0) ? PagedCptcPoolSlot(win, is_sink, block_id, sub_blk) : -1;
    if (idx >= 0) {
      const uint64_t* tags = is_sink ? win.sink_tags : win.ring_tags;
      if (tags[idx] != full_tag) idx = -1;
    }
    __nv_bfloat16* wbuf =
        (idx >= 0) ? reinterpret_cast<__nv_bfloat16*>(
                         is_sink ? (is_val ? win.sink_v : win.sink_k) : (is_val ? win.ring_v : win.ring_k))
                   : nullptr;
    for (int t = warp; t < 16; t += kWarps) {
      const T* row_src =
          src + static_cast<int64_t>(tok_base + t) * src_stride + static_cast<int64_t>(kv_head) * HeadDim;
      float vals[R];
#pragma unroll
      for (int r = 0; r < R; ++r) vals[r] = static_cast<float>(row_src[lane + 32 * r]);
      KvRhtForwardWarp<HeadDim>(vals, lane);
      __nv_bfloat16* dst_s = sBlock + t * HeadDim;
      __nv_bfloat16* dst_w =
          wbuf ? (wbuf + ((((static_cast<int64_t>(idx) * 16 + t) * kv_num_heads) + kv_head) * HeadDim)) : nullptr;
#pragma unroll
      for (int r = 0; r < R; ++r) {
        const __nv_bfloat16 bf = __float2bfloat16(vals[r]);
        const int d = lane + 32 * r;
        dst_s[d] = bf;
        if (dst_w != nullptr) dst_w[d] = bf;
      }
    }
    if (idx >= 0 && kv_head == 0 && tid == 0) {
      uint32_t* masks = is_sink ? win.sink_valid_mask : win.ring_valid_mask;
      masks[idx] = (update_mask ? kCptcValidRows : 0u) | kCptcSnapshotDirty;
    }
  } else {
    if (pool_slots <= 0) return;
    const int idx = PagedCptcPoolSlot(win, is_sink, block_id, sub_blk);
    const uint64_t* tags = is_sink ? win.sink_tags : win.ring_tags;
    const uint32_t* masks = is_sink ? win.sink_valid_mask : win.ring_valid_mask;
    const uint32_t needed = (1u << rows) - 1u;
    if (tags[idx] != full_tag || (masks[idx] & needed) != needed) {
      if (repair_partial && tid == 0 && err_flag != nullptr) atomicExch(err_flag, kCptcUnsupportedRollback);
      return;
    }
    const __nv_bfloat16* wbuf = reinterpret_cast<const __nv_bfloat16*>(
        is_sink ? (is_val ? win.sink_v : win.sink_k) : (is_val ? win.ring_v : win.ring_k));
    for (int i = tid; i < rows * HeadDim; i += kThreads) {
      const int t = i / HeadDim;
      const int d = i - t * HeadDim;
      sBlock[i] = wbuf[((((static_cast<int64_t>(idx) * 16 + t) * kv_num_heads) + kv_head) * HeadDim) + d];
    }
  }
  __syncthreads();

  // A partial repair drops the old mean so the packed prefix does not depend on discarded rows.
  float local_max = 0.0f;
  for (int d = tid; d < HeadDim; d += kThreads) {
    float mu = 0.0f;
    if (!repair_partial) {
      const float s0 = __bfloat162float(sBlock[0 * HeadDim + d]) + __bfloat162float(sBlock[1 * HeadDim + d]);
      const float s1 = __bfloat162float(sBlock[2 * HeadDim + d]) + __bfloat162float(sBlock[3 * HeadDim + d]);
      const float s2 = __bfloat162float(sBlock[4 * HeadDim + d]) + __bfloat162float(sBlock[5 * HeadDim + d]);
      const float s3 = __bfloat162float(sBlock[6 * HeadDim + d]) + __bfloat162float(sBlock[7 * HeadDim + d]);
      const float s4 = __bfloat162float(sBlock[8 * HeadDim + d]) + __bfloat162float(sBlock[9 * HeadDim + d]);
      const float s5 = __bfloat162float(sBlock[10 * HeadDim + d]) + __bfloat162float(sBlock[11 * HeadDim + d]);
      const float s6 = __bfloat162float(sBlock[12 * HeadDim + d]) + __bfloat162float(sBlock[13 * HeadDim + d]);
      const float s7 = __bfloat162float(sBlock[14 * HeadDim + d]) + __bfloat162float(sBlock[15 * HeadDim + d]);
      mu = (((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7))) * (1.0f / 16.0f);
    }
    sMuHat[d] = mu;
    local_max = fmaxf(local_max, fabsf(mu));
  }
  local_max = KvWarpMax(local_max);
  __shared__ float sWarpMax[kWarps];
  if (lane == 0) sWarpMax[warp] = local_max;
  __syncthreads();
  float max_abs = fmaxf(sWarpMax[0], sWarpMax[1]);
  if constexpr (kWarps == 4) max_abs = fmaxf(max_abs, fmaxf(sWarpMax[2], sWarpMax[3]));
  const __half m_h = KvCptcFp16Scale(max_abs / 7.0f);
  const float m_rep = __half2float(m_h);
  const float inv_m = m_rep > 0.0f ? (1.0f / m_rep) : 0.0f;

  constexpr int kUBytesPerSlot = HeadDim >> 5;
  for (int b_idx = tid; b_idx < HeadDim / 2; b_idx += kThreads) {
    const float mu0 = sMuHat[2 * b_idx];
    const float mu1 = sMuHat[2 * b_idx + 1];
    const int u0 = KvCptcQuantizeMean(mu0, inv_m);
    const int u1 = KvCptcQuantizeMean(mu1, inv_m);
    const int u_slot = b_idx / kUBytesPerSlot;
    const int u_in_slot = b_idx - u_slot * kUBytesPerSlot;
    side0[static_cast<int64_t>(u_slot) * row_stride + 2 + u_in_slot] =
        static_cast<uint8_t>((u0 & 0xFu) | ((u1 & 0xFu) << 4));
    sMuHat[2 * b_idx] = m_rep * static_cast<float>(u0 - 8);
    sMuHat[2 * b_idx + 1] = m_rep * static_cast<float>(u1 - 8);
  }
  if (tid == 0) {
    if constexpr (HeadDim >= 64) {
      *reinterpret_cast<__half*>(side0 + 2 + kUBytesPerSlot) = m_h;
      *reinterpret_cast<uint16_t*>(side0 + row_stride + 2 + kUBytesPerSlot) = repair_partial ? 0u : 1u;
    } else {
      const uint16_t mbits = __half_as_ushort(m_h);
      side0[3] = static_cast<uint8_t>(mbits & 0xFFu);
      side0[row_stride + 3] = static_cast<uint8_t>(mbits >> 8);
      side0[2 * row_stride + 3] = repair_partial ? 0u : 1u;
      side0[3 * row_stride + 3] = 0u;
    }
  }
  __syncthreads();

  constexpr size_t kPerWarp = PagedCptcPerWarpBytes<HeadDim, kBits>();
  unsigned char* ws = warp_ws_base + warp * kPerWarp;
  __half* w_norm = reinterpret_cast<__half*>(ws);
  __half* w_cost = w_norm + HeadDim;
  uint8_t* w_bp = reinterpret_cast<uint8_t*>(w_cost + kCostElems);
  uint8_t* w_pack = w_bp + HeadDim * kBpCols;

  for (int t = warp; t < rows; t += kWarps) {
    const __nv_bfloat16* row_bf = sBlock + t * HeadDim;
    float e[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
      const int d = lane + 32 * r;
      e[r] = __bfloat162float(row_bf[d]) - sMuHat[d];
    }
    const auto [a_h, inv_a] = KvCptcResidualScale(e);
    if (lane == 0) *reinterpret_cast<__half*>(side0 + static_cast<int64_t>(t) * row_stride) = a_h;
#pragma unroll
    for (int r = 0; r < R; ++r) w_norm[lane + 32 * r] = KvCptcNormalizeResidual(e[r], inv_a);
    __syncwarp();
    PagedCptcViterbiEncodeRowWarp<HeadDim, kBits>(w_norm, w_cost, w_bp, w_pack, lane);

    const int64_t row_index = static_cast<int64_t>(base_global_slot + t) * kv_num_heads + kv_head;
    uint8_t* dst_row = reinterpret_cast<uint8_t*>(cache_dev) + row_index * kDataExt;
    for (int i = lane; i < kDataExt; i += 32) dst_row[i] = w_pack[i];
    __syncwarp();
  }
}

// Generic per-element dequantize helper reading from a resolved physical block pointer + side pointer.
__device__ __forceinline__ float KvReadDecodedChannel(const uint8_t* data_block,
                                                      const uint8_t* side_block,
                                                      const float* static_scale,
                                                      int slot_in_block,
                                                      int kv_head,
                                                      int kv_num_heads,
                                                      int head_size,
                                                      int channel,
                                                      const KvFormatSideRuntime& rt) {
  const int64_t row_in_block = static_cast<int64_t>(slot_in_block) * kv_num_heads + kv_head;
  const int64_t data_off = row_in_block * rt.data_extent;
  const int64_t side_off = row_in_block * rt.side_extent;

  switch (rt.codec) {
    case KvSideCodec::kFp16:
      return __half2float(reinterpret_cast<const __half*>(data_block)[data_off + channel]);
    case KvSideCodec::kBf16:
      return __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(data_block)[data_off + channel]);
    case KvSideCodec::kInt8G64Fp16: {
      const int8_t q = reinterpret_cast<const int8_t*>(data_block)[data_off + channel];
      const float s = __half2float(reinterpret_cast<const __half*>(side_block)[side_off + (channel >> 6)]);
      return static_cast<float>(q) * s;
    }
    case KvSideCodec::kFp8PerTokenHeadFp16: {
      const uint8_t bits = data_block[data_off + channel];
      const float s = __half2float(reinterpret_cast<const __half*>(side_block)[side_off]);
      return KvDecodeFp8E4M3(bits) * s;
    }
    case KvSideCodec::kNvfp4G16Fp8: {
      const uint8_t packed = data_block[data_off + (channel >> 1)];
      const uint8_t nib = (channel & 1) ? (packed >> 4) : (packed & 0x0fu);
      const float s = KvDecodeFp8E4M3(side_block[side_off + (channel >> 4)]);
      return KvDecodeFp4E2M1(nib) * s;
    }
    case KvSideCodec::kInt8PerTokenHeadFp32: {
      const int8_t q = reinterpret_cast<const int8_t*>(data_block)[data_off + channel];
      const float s = reinterpret_cast<const float*>(side_block)[side_off];
      return static_cast<float>(q) * s;
    }
    case KvSideCodec::kInt4PerTokenHeadFp32: {
      const uint8_t packed = data_block[data_off + (channel >> 1)];
      const int nib = (channel & 1) ? (packed >> 4) : (packed & 0x0fu);
      const float s = reinterpret_cast<const float*>(side_block)[side_off];
      return static_cast<float>(nib + kInt4MinVal) * s;
    }
    case KvSideCodec::kInt8StaticFp32: {
      const int8_t q = reinterpret_cast<const int8_t*>(data_block)[data_off + channel];
      const float s = static_scale == nullptr ? 1.0f : (rt.static_per_channel ? static_scale[kv_head * head_size + channel] : static_scale[0]);
      return static_cast<float>(q) * s;
    }
    case KvSideCodec::kFp8StaticFp32: {
      const uint8_t bits = data_block[data_off + channel];
      const float s = static_scale == nullptr ? 1.0f : (rt.static_per_channel ? static_scale[kv_head * head_size + channel] : static_scale[0]);
      return KvDecodeFp8E4M3(bits) * s;
    }
    case KvSideCodec::kInt4StaticFp32: {
      const uint8_t packed = data_block[data_off + (channel >> 1)];
      const int nib = (channel & 1) ? (packed >> 4) : (packed & 0x0fu);
      const float s = static_scale == nullptr ? 1.0f : (rt.static_per_channel ? static_scale[kv_head * head_size + channel] : static_scale[0]);
      return static_cast<float>(nib + kInt4MinVal) * s;
    }
    case KvSideCodec::kCptc4L10Bms16Fp16:
    case KvSideCodec::kCptc2L10Bms16Fp16:
      return PagedCptcReadBmsDim(data_block, side_block, slot_in_block, kv_head, kv_num_heads, head_size, channel, rt);
    case KvSideCodec::kUnsupported:
      break;
  }
  return 0.0f;
}

// General split-KV flash-decoding kernel supporting independent K/V codecs AND tiered pools.
// One CTA (128 threads = 4 warps) owns one (head_id, token_id, split_id).
// Each warp holds up to 8 channels per lane (supports head_size <= 256).
template <typename T>
__global__ void KvFormatPagedDecodeSplitKernel(const T* __restrict__ query,
                                               KvTieredSet pools,
                                               const float* __restrict__ k_static_scale,
                                               const float* __restrict__ v_static_scale,
                                               const int32_t* __restrict__ block_table,
                                               const int32_t* __restrict__ cu_q,
                                               const int32_t* __restrict__ cu_kv,
                                               const int32_t* __restrict__ seq_valid,
                                               KvFormatPagedAttentionParams params,
                                               int32_t num_splits,
                                               float* __restrict__ partial_out,
                                               float* __restrict__ partial_max,
                                               float* __restrict__ partial_sum) {
  constexpr int kThreads = 128;
  constexpr int kWarps = kThreads / 32;

  const int token_id = blockIdx.x;
  const int head_id = blockIdx.y;
  const int split_id = blockIdx.z;
  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;

  const int batch_id = KvFindBatch(token_id, cu_q, params.batch_size);
  const int64_t partial_idx = (static_cast<int64_t>(split_id) * params.token_count + token_id) * params.num_heads + head_id;
  if (batch_id < 0 || (seq_valid != nullptr && seq_valid[batch_id] == 0)) {
    if (tid == 0) {
      partial_max[partial_idx] = -FLT_MAX;
      partial_sum[partial_idx] = 0.0f;
    }
    return;
  }

  const int q_index = token_id - cu_q[batch_id];
  const int q_len = cu_q[batch_id + 1] - cu_q[batch_id];
  const int seq_kv_len = cu_kv[batch_id + 1] - cu_kv[batch_id];
  const int past_len = seq_kv_len - q_len;
  const int query_end = past_len + q_index + 1;
  const int kv_len = params.is_causal ? query_end : seq_kv_len;

  const int tokens_per_split = (kv_len + num_splits - 1) / num_splits;
  int kv_begin = split_id * tokens_per_split;
  const int kv_end = min(kv_len, kv_begin + tokens_per_split);
  if (params.local_window_size > 0) {
    kv_begin = max(kv_begin, query_end - params.local_window_size);
  }
  if (kv_begin >= kv_end) {
    if (tid == 0) {
      partial_max[partial_idx] = -FLT_MAX;
      partial_sum[partial_idx] = 0.0f;
    }
    return;
  }

  const int head_size = params.head_size;
  const int kv_head = head_id / (params.num_heads / params.kv_num_heads);
  const T* q_ptr = query + (static_cast<int64_t>(token_id) * params.num_heads + head_id) * head_size;

  // Dynamic shared memory: warp_m[4], warp_l[4], warp_o[4 * head_size]
  extern __shared__ float smem[];
  float* warp_m = smem;
  float* warp_l = warp_m + kWarps;
  float* warp_o = warp_l + kWarps;

  float q_reg[8];
  float v_acc[8];
#pragma unroll
  for (int r = 0; r < 8; ++r) {
    const int c = lane + 32 * r;
    q_reg[r] = (c < head_size) ? static_cast<float>(q_ptr[c]) : 0.0f;
    v_acc[r] = 0.0f;
  }

  const float softcap = params.softcap;
  const float scale = params.scale;
  const float softcap_scale = softcap > 0.0f ? (scale / softcap) : 0.0f;

  float m_w = -FLT_MAX;
  float l_w = 0.0f;

  for (int pos = kv_begin + warp_id; pos < kv_end; pos += kWarps) {
    const int bidx = pos / params.block_size;
    if (bidx >= params.max_num_blocks_per_seq) continue;
    const int block_id = block_table[batch_id * params.max_num_blocks_per_seq + bidx];
    if (block_id < 0) continue;
    const int slot_in_block = pos % params.block_size;

    const uint8_t* k_blk = ResolveBlock(pools.k, block_id);
    const uint8_t* ks_blk = pools.k_side.dev != nullptr ? ResolveBlock(pools.k_side, block_id) : nullptr;
    const uint8_t* v_blk = ResolveBlock(pools.v, block_id);
    const uint8_t* vs_blk = pools.v_side.dev != nullptr ? ResolveBlock(pools.v_side, block_id) : nullptr;
    const bool current = params.cptc_current_key != nullptr && pos >= past_len;
    const int64_t current_offset =
        ((static_cast<int64_t>(cu_q[batch_id]) + pos - past_len) * params.kv_num_heads + kv_head) * head_size;

    float dot = 0.0f;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      const int c = lane + 32 * r;
      if (c < head_size) {
        float kv = 0.0f;
        if (current) {
          kv = static_cast<float>(static_cast<const T*>(params.cptc_current_key)[current_offset + c]);
        } else if (!IsCptcSideCodec(params.k_rt.codec) ||
                   !PagedCptcTryReadWindow(params.cptc_window, /*is_val=*/false, block_id, slot_in_block,
                                           params.block_size, pos, kv_head,
                                           params.kv_num_heads, head_size, c, kv)) {
          kv = KvReadDecodedChannel(k_blk, ks_blk, k_static_scale, slot_in_block, kv_head,
                                    params.kv_num_heads, head_size, c, params.k_rt);
        }
        dot = fmaf(q_reg[r], kv, dot);
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      dot += __shfl_xor_sync(0xffffffffu, dot, off);
    }

    float logit = softcap > 0.0f ? softcap * tanhf(dot * softcap_scale) : dot * scale;
    if (params.relative_query != nullptr) {
      const int distance = query_end - 1 - pos;
      float relative = 0.0f;
      if (lane < 16 && distance >= 0 && distance < 1024) {
        relative = params.relative_query[(static_cast<int64_t>(token_id) * params.num_heads + head_id) * 16 + lane] *
                   params.relative_bias[lane * 1024 + distance];
      }
      for (int off = 16; off > 0; off >>= 1) relative += __shfl_xor_sync(0xffffffffu, relative, off);
      logit += relative;
    }
    const float m_new = fmaxf(m_w, logit);
    const float alpha = (m_w == -FLT_MAX) ? 0.0f : __expf(m_w - m_new);
    const float p = __expf(logit - m_new);
    l_w = l_w * alpha + p;
    m_w = m_new;

#pragma unroll
    for (int r = 0; r < 8; ++r) {
      const int c = lane + 32 * r;
      if (c < head_size) {
        float vv = 0.0f;
        if (current) {
          vv = static_cast<float>(static_cast<const T*>(params.cptc_current_value)[current_offset + c]);
        } else if (!IsCptcSideCodec(params.v_rt.codec) ||
                   !PagedCptcTryReadWindow(params.cptc_window, /*is_val=*/true, block_id, slot_in_block,
                                           params.block_size, pos, kv_head,
                                           params.kv_num_heads, head_size, c, vv)) {
          vv = KvReadDecodedChannel(v_blk, vs_blk, v_static_scale, slot_in_block, kv_head,
                                    params.kv_num_heads, head_size, c, params.v_rt);
        }
        v_acc[r] = fmaf(v_acc[r], alpha, p * vv);
      }
    }
  }

  if (lane == 0) {
    warp_m[warp_id] = m_w;
    warp_l[warp_id] = l_w;
  }
#pragma unroll
  for (int r = 0; r < 8; ++r) {
    const int c = lane + 32 * r;
    if (c < head_size) {
      warp_o[warp_id * head_size + c] = v_acc[r];
    }
  }
  __syncthreads();

  float m_all = -FLT_MAX;
#pragma unroll
  for (int w = 0; w < kWarps; ++w) {
    if (warp_l[w] > 0.0f) m_all = fmaxf(m_all, warp_m[w]);
  }
  float l_all = 0.0f;
  float w_scales[kWarps];
#pragma unroll
  for (int w = 0; w < kWarps; ++w) {
    w_scales[w] = (warp_l[w] > 0.0f) ? __expf(warp_m[w] - m_all) : 0.0f;
    l_all += warp_l[w] * w_scales[w];
  }

  float* p_out = partial_out + partial_idx * head_size;
  for (int c = tid; c < head_size; c += kThreads) {
    float acc = 0.0f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      acc += warp_o[w * head_size + c] * w_scales[w];
    }
    p_out[c] = acc;
  }
  if (tid == 0) {
    partial_max[partial_idx] = m_all;
    partial_sum[partial_idx] = l_all;
  }
}

template <typename T, typename SinkT>
__global__ void KvFormatPagedDecodeMergeKernel(const float* __restrict__ partial_out,
                                               const float* __restrict__ partial_max,
                                               const float* __restrict__ partial_sum,
                                               const SinkT* __restrict__ head_sink,
                                               T* __restrict__ output,
                                               int token_count,
                                               int num_heads,
                                               int head_size,
                                               int num_splits,
                                               bool sink_per_token) {
  const int token_id = blockIdx.x;
  const int head_id = blockIdx.y;
  const int tid = threadIdx.x;
  const int64_t th_stride = static_cast<int64_t>(token_count) * num_heads;
  const int64_t base_head = static_cast<int64_t>(token_id) * num_heads + head_id;

  float m = -FLT_MAX;
  for (int s = 0; s < num_splits; ++s) {
    const int64_t idx = static_cast<int64_t>(s) * th_stride + base_head;
    if (partial_sum[idx] > 0.0f) {
      m = fmaxf(m, partial_max[idx]);
    }
  }
  float l = 0.0f;
  for (int s = 0; s < num_splits; ++s) {
    const int64_t idx = static_cast<int64_t>(s) * th_stride + base_head;
    const float ps = partial_sum[idx];
    if (ps > 0.0f) {
      l += ps * __expf(partial_max[idx] - m);
    }
  }
  if (head_sink != nullptr && l > 0.0f) {
    const float sink = static_cast<float>(head_sink[sink_per_token ? base_head : head_id]);
    const float m_new = fmaxf(m, sink);
    const float l_new = l * __expf(m - m_new) + __expf(sink - m_new);
    // Rescale partial contributions by exp(m - m_new) via storing effective inv_l below.
    const float inv_l = (l_new > 0.0f) ? (1.0f / l_new) : 0.0f;
    T* out_row = output + base_head * head_size;
    for (int c = tid; c < head_size; c += blockDim.x) {
      float acc = 0.0f;
      for (int s = 0; s < num_splits; ++s) {
        const int64_t idx = static_cast<int64_t>(s) * th_stride + base_head;
        if (partial_sum[idx] > 0.0f) {
          acc += partial_out[idx * head_size + c] * __expf(partial_max[idx] - m_new);
        }
      }
      out_row[c] = static_cast<T>(acc * inv_l);
    }
    return;
  }

  const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
  T* out_row = output + base_head * head_size;
  for (int c = tid; c < head_size; c += blockDim.x) {
    float acc = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
      const int64_t idx = static_cast<int64_t>(s) * th_stride + base_head;
      if (partial_sum[idx] > 0.0f) {
        acc += partial_out[idx * head_size + c] * __expf(partial_max[idx] - m);
      }
    }
    out_row[c] = static_cast<T>(acc * inv_l);
  }
}

}  // namespace

Status ResolveKvSideRuntime(const KvFormat& fmt,
                            int32_t storage_elem_type,
                            KVQuantizationType legacy_quant,
                            int32_t head_size,
                            KvFormatSideRuntime& out) {
  out = KvFormatSideRuntime{};
  KvFormat effective = fmt;
  if (fmt.IsAuto()) {
    // No format attribute: derive the format from the cache element type and the legacy quant attribute.
    effective = KvFormat{};
    switch (storage_elem_type) {
      case kDataTypeFloat16:
        effective.element = KvLogicalType::kFloat16;
        break;
      case kDataTypeBFloat16:
        effective.element = KvLogicalType::kBFloat16;
        break;
      case kDataTypeInt8:
      case kDataTypeFloat8E4M3FN:
      case kDataTypeUint8:
        effective.encoding = KvEncoding::kScalarLinear;
        effective.element = storage_elem_type == kDataTypeInt8           ? KvLogicalType::kInt8
                            : storage_elem_type == kDataTypeFloat8E4M3FN ? KvLogicalType::kFloat8E4M3FN
                                                                         : KvLogicalType::kInt4;
        effective.scale.type = kDataTypeFloat;
        effective.scale.granularity = static_cast<KvQuantGranularity>(static_cast<int>(legacy_quant));
        break;
      default:
        return ORT_MAKE_STATUS(ONNXRUNTIME, NOT_IMPLEMENTED,
                               "PagedAttention (CUDA): unsupported KV cache element type ", storage_elem_type);
    }
  }

  const KvSideCodecInfo info = ClassifyKvSideCodec(effective, storage_elem_type);
  if (info.kind == KvSideCodec::kUnsupported) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, NOT_IMPLEMENTED, "PagedAttention (CUDA): KV cache format '",
                           KvFormatToString(effective), "' is not implemented: ", info.reason);
  }
  // A node can carry format attributes that never went through the transformer's capability check, so the kernels'
  // group and rotation geometry is enforced here too (e.g. int8_g64 at head_dim 32 would encode nothing).
  {
    std::string geometry_reason;
    if (!CheckKvSideCodecGeometry(info, head_size, geometry_reason)) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT, "PagedAttention (CUDA): KV cache format '",
                             KvFormatToString(effective), "': ", geometry_reason);
    }
  }
  const auto layout = effective.Layout(head_size, storage_elem_type);
  if (layout.data_type != storage_elem_type) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT, "PagedAttention (CUDA): KV cache format '",
                           KvFormatToString(effective), "' stores element type ", layout.data_type,
                           " but the cache tensor has element type ", storage_elem_type);
  }
  out.codec = info.kind;
  out.rotate_hadamard = info.rotate_hadamard;
  out.rotate_rht = info.rotate_rht;
  out.static_per_channel = info.static_per_channel;
  out.data_extent = static_cast<int32_t>(layout.data_extent);
  out.side_extent = static_cast<int32_t>(layout.side_extent);
  out.data_elem_bytes = KvTensorDataTypeSize(layout.data_type);
  out.side_elem_bytes = layout.HasSidePlane() ? KvTensorDataTypeSize(layout.side_type) : 0;
  out.side_elem_type = layout.HasSidePlane() ? layout.side_type : 0;
  return Status::OK();
}

Status LaunchSanitizeTieredBlockTable(const int32_t* block_table,
                                      int32_t* sanitized_block_table,
                                      size_t element_count,
                                      int32_t total_blocks,
                                      cudaStream_t stream) {
  if (element_count == 0) return Status::OK();
  constexpr int kThreads = 256;
  const int blocks = static_cast<int>((element_count + kThreads - 1) / kThreads);
  SanitizeTieredBlockTableKernel<<<blocks, kThreads, 0, stream>>>(
      block_table, sanitized_block_table, element_count, total_blocks);
  return CUDA_CALL(cudaGetLastError());
}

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
                           cudaStream_t stream) {
  ORT_RETURN_IF(stage_blocks <= 0 || host_blocks <= 0 || stage_base == nullptr,
                "LaunchKvStageGather requires a non-empty stage and host pool.");
  KvStageBuildPlanKernel<<<1, kKvStagePlanThreads, 0, stream>>>(
      block_table, cumulative_seqlens_kv, rewritten_block_table, host_id_list, host_slot_map, ctl,
      batch_size, max_num_blocks_per_seq, block_size, dev_blocks, host_blocks, stage_blocks);
  CUDA_RETURN_IF_ERROR(cudaGetLastError());

  // Partition stage_base into per-tensor slabs laid out exactly as KvStageBytes() sizes them.
  out_staged_pools = host_pools;
  const int copy_grid = std::min(stage_blocks, 256);
  constexpr int kCopyThreads = 256;
  size_t off = 0;
  for (KvTieredPools* t : {&out_staged_pools.k, &out_staged_pools.v, &out_staged_pools.k_side,
                           &out_staged_pools.v_side}) {
    if (t->host == nullptr || t->block_stride == 0) continue;
    uint8_t* slab = stage_base + off;
    off += (static_cast<size_t>(stage_blocks) * t->block_stride + 15U) & ~size_t{15U};
    KvStageCopyBlocksKernel<<<copy_grid, kCopyThreads, 0, stream>>>(
        host_id_list, ctl, t->host, slab, t->block_stride, stage_blocks);
    t->stage = slab;
    t->stage_blocks = stage_blocks;
  }
  return CUDA_CALL(cudaGetLastError());
}

template <typename T>
Status LaunchKvFormatAppendOneSide(const T* src,
                                   void* cache_dev,
                                   void* side_dev,
                                   const float* static_scale,
                                   const int32_t* block_table,
                                   const int32_t* past_seqlens,
                                   const int32_t* cu_q,
                                   const int32_t* seq_valid,
                                   const int32_t* slot_mapping,
                                   int src_stride,
                                   const KvFormatSideRuntime& rt,
                                   const KvFormatPagedAttentionParams& p,
                                   int32_t* err_flag,
                                   cudaStream_t stream) {
  if (src == nullptr || cache_dev == nullptr || p.token_count <= 0) return Status::OK();
  constexpr int kWarpsPerBlock = 8;
  constexpr int kThreads = kWarpsPerBlock * 32;
  const int total_units = p.token_count * p.kv_num_heads;
  const int blocks = (total_units - 1) / kWarpsPerBlock + 1;
  const int64_t dev_num_slots = static_cast<int64_t>(p.num_device_blocks) * p.block_size;
  const size_t smem_bytes =
      (rt.codec == KvSideCodec::kNvfp4G16Fp8 || rt.codec == KvSideCodec::kInt4PerTokenHeadFp32 ||
       rt.codec == KvSideCodec::kInt4StaticFp32)
          ? static_cast<size_t>(kWarpsPerBlock) * static_cast<size_t>(p.head_size) * sizeof(float)
          : 0U;

  auto launch = [&](auto head_dim_tag) {
    constexpr int HD = decltype(head_dim_tag)::value;
    KvFormatAppendSideWarpKernel<T, HD><<<blocks, kThreads, smem_bytes, stream>>>(
        src, cache_dev, side_dev, static_scale, block_table, past_seqlens, cu_q, seq_valid, slot_mapping,
        p.batch_size, p.token_count, p.kv_num_heads, p.block_size, dev_num_slots,
        p.max_num_blocks_per_seq, src_stride, rt, err_flag);
  };
  switch (p.head_size) {
    case 32:
      launch(std::integral_constant<int, 32>{});
      break;
    case 64:
      launch(std::integral_constant<int, 64>{});
      break;
    case 128:
      launch(std::integral_constant<int, 128>{});
      break;
    case 256:
      launch(std::integral_constant<int, 256>{});
      break;
    default:
      return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                             "KvFormatAppend currently requires head_size in {32, 64, 128, 256}, got ", p.head_size);
  }
  return CUDA_CALL(cudaGetLastError());
}

template <typename T>
Status LaunchPagedCptcAppendBoundaryOneSide(const T* src,
                                            void* cache_dev,
                                            void* side_dev,
                                            const int32_t* block_table,
                                            const int32_t* past_seqlens,
                                            const int32_t* cu_q,
                                            const int32_t* seq_valid,
                                            const int32_t* slot_mapping,
                                            int src_stride,
                                            const KvFormatSideRuntime& rt,
                                            const KvFormatPagedAttentionParams& p,
                                            bool is_val,
                                            bool update_mask,
                                            int32_t* err_flag,
                                            cudaStream_t stream) {
  if (src == nullptr || cache_dev == nullptr || p.token_count <= 0) return Status::OK();
  const int dev_num_slots = p.num_device_blocks * p.block_size;
  const int total_units = p.token_count * p.kv_num_heads;
  auto dispatch = [&](auto hd_tag, auto bits_tag) -> Status {
    constexpr int HD = decltype(hd_tag)::value;
    constexpr int kBits = decltype(bits_tag)::value;
    constexpr int kPartWarps = (kBits == 2 && HD == 256) ? 1 : 2;
    constexpr size_t kPartSmem = PagedCptcPartialSmemBytes<HD, kBits, kPartWarps>();
    const int part_blocks = (total_units + kPartWarps - 1) / kPartWarps;
    auto part_kernel = PagedCptcAppendBoundaryKernel<T, HD, kBits, kPartWarps>;
    if (kPartSmem > 49152U) {
      CUDA_RETURN_IF_ERROR(cudaFuncSetAttribute(
          part_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kPartSmem)));
    }
    part_kernel<<<part_blocks, kPartWarps * 32, kPartSmem, stream>>>(
        src, cache_dev, side_dev, block_table, past_seqlens, cu_q, seq_valid, slot_mapping,
        p.batch_size, p.token_count, p.kv_num_heads, p.block_size, dev_num_slots, p.max_num_blocks_per_seq,
        src_stride, rt.side_extent, is_val, update_mask, p.cptc_window, p.cptc_rollback, err_flag);
    return CUDA_CALL(cudaGetLastError());
  };
  auto dispatch_hd = [&](auto bits_tag) -> Status {
    switch (p.head_size) {
      case 32:
        return dispatch(std::integral_constant<int, 32>{}, bits_tag);
      case 64:
        return dispatch(std::integral_constant<int, 64>{}, bits_tag);
      case 128:
        return dispatch(std::integral_constant<int, 128>{}, bits_tag);
      case 256:
        return dispatch(std::integral_constant<int, 256>{}, bits_tag);
      default:
        return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                               "PagedAttention CPTC requires head_size in {32, 64, 128, 256}, got ", p.head_size);
    }
  };
  return (rt.codec == KvSideCodec::kCptc2L10Bms16Fp16) ? dispatch_hd(std::integral_constant<int, 2>{})
                                                       : dispatch_hd(std::integral_constant<int, 4>{});
}

template <typename T>
Status LaunchPagedCptcSealOneSide(const T* src,
                                  void* cache_dev,
                                  void* side_dev,
                                  const int32_t* block_table,
                                  const int32_t* past_seqlens,
                                  const int32_t* cu_q,
                                  const int32_t* seq_valid,
                                  const int32_t* slot_mapping,
                                  int src_stride,
                                  const KvFormatSideRuntime& rt,
                                  const KvFormatPagedAttentionParams& p,
                                  bool is_val,
                                  bool update_mask,
                                  int32_t* err_flag,
                                  cudaStream_t stream) {
  if (src == nullptr || cache_dev == nullptr || p.token_count <= 0) return Status::OK();
  const int dev_num_slots = p.num_device_blocks * p.block_size;
  const dim3 seal_grid(static_cast<unsigned int>(p.token_count / 16) + static_cast<unsigned int>(p.batch_size),
                       static_cast<unsigned int>(p.kv_num_heads));
  auto dispatch = [&](auto hd_tag, auto bits_tag) -> Status {
    constexpr int HD = decltype(hd_tag)::value;
    constexpr int kBits = decltype(bits_tag)::value;
    constexpr size_t kSealSmem4 = PagedCptcSealSmemBytes<HD, kBits, 4>();
    constexpr size_t kSealSmem2 = PagedCptcSealSmemBytes<HD, kBits, 2>();
    if (kSealSmem4 <= p.max_optin_smem) {
      auto seal_k = PagedCptcSealSubBlocksKernel<T, HD, kBits, 4>;
      CUDA_RETURN_IF_ERROR(cudaFuncSetAttribute(
          seal_k, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kSealSmem4)));
      seal_k<<<seal_grid, 128, kSealSmem4, stream>>>(
          src, cache_dev, side_dev, block_table, past_seqlens, cu_q, seq_valid, slot_mapping,
          p.batch_size, p.token_count, p.kv_num_heads, p.block_size, dev_num_slots, p.max_num_blocks_per_seq,
          src_stride, rt.side_extent, is_val, update_mask, p.cptc_window, p.cptc_rollback, err_flag);
    } else {
      auto seal_k = PagedCptcSealSubBlocksKernel<T, HD, kBits, 2>;
      CUDA_RETURN_IF_ERROR(cudaFuncSetAttribute(
          seal_k, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kSealSmem2)));
      seal_k<<<seal_grid, 64, kSealSmem2, stream>>>(
          src, cache_dev, side_dev, block_table, past_seqlens, cu_q, seq_valid, slot_mapping,
          p.batch_size, p.token_count, p.kv_num_heads, p.block_size, dev_num_slots, p.max_num_blocks_per_seq,
          src_stride, rt.side_extent, is_val, update_mask, p.cptc_window, p.cptc_rollback, err_flag);
    }
    return CUDA_CALL(cudaGetLastError());
  };
  auto dispatch_hd = [&](auto bits_tag) -> Status {
    switch (p.head_size) {
      case 32:
        return dispatch(std::integral_constant<int, 32>{}, bits_tag);
      case 64:
        return dispatch(std::integral_constant<int, 64>{}, bits_tag);
      case 128:
        return dispatch(std::integral_constant<int, 128>{}, bits_tag);
      case 256:
        return dispatch(std::integral_constant<int, 256>{}, bits_tag);
      default:
        return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                               "PagedAttention CPTC requires head_size in {32, 64, 128, 256}, got ", p.head_size);
    }
  };
  return (rt.codec == KvSideCodec::kCptc2L10Bms16Fp16) ? dispatch_hd(std::integral_constant<int, 2>{})
                                                       : dispatch_hd(std::integral_constant<int, 4>{});
}

template <typename T>
Status LaunchPagedCptcAppendPair(const T* key,
                                 const T* value,
                                 void* key_cache_dev,
                                 void* value_cache_dev,
                                 void* k_side_dev,
                                 void* v_side_dev,
                                 const int32_t* block_table,
                                 const int32_t* past_seqlens,
                                 const int32_t* cumulative_seqlens_q,
                                 const int32_t* sequence_validity,
                                 const int32_t* slot_mapping,
                                 const KvFormatPagedAttentionParams& params,
                                 int32_t* err_flag,
                                 cudaStream_t stream) {
  if (params.token_count <= 0) return Status::OK();
  const int slots = params.cptc_window.sink_slots + params.cptc_window.ring_slots;
  constexpr int kMetadataThreads = 128;
  const int metadata_blocks = slots == 0 ? 0 : (slots - 1) / kMetadataThreads + 1;
  auto pending = params;
  if (slots != 0) {
    ORT_RETURN_IF_NOT(params.cptc_rollback && params.cptc_staged_tags && params.cptc_staged_masks,
                      "PagedAttention: missing rollback preflight buffers for the CPTC window.");
    pending.cptc_window.sink_tags = params.cptc_staged_tags;
    pending.cptc_window.ring_tags = params.cptc_staged_tags + params.cptc_window.sink_slots;
    pending.cptc_window.sink_valid_mask = params.cptc_staged_masks;
    pending.cptc_window.ring_valid_mask = params.cptc_staged_masks + params.cptc_window.sink_slots;
    PagedCptcCopyWindowTagsKernel<false><<<metadata_blocks, kMetadataThreads, 0, stream>>>(
        params.cptc_window, pending.cptc_window, params.cptc_rollback);
    CUDA_RETURN_IF_ERROR(cudaGetLastError());

    const int dev_num_slots = params.num_device_blocks * params.block_size;
    constexpr int kThreads = 256;
    const int blocks = (params.token_count + kThreads - 1) / kThreads;
    PagedCptcPrepareWindowTagsKernel<<<blocks, kThreads, 0, stream>>>(
        block_table, past_seqlens, cumulative_seqlens_q, sequence_validity, slot_mapping,
        params.batch_size, params.token_count, params.block_size, dev_num_slots,
        params.max_num_blocks_per_seq, pending.cptc_window, err_flag);
    CUDA_RETURN_IF_ERROR(cudaGetLastError());
  }
  if (params.cptc_rollback != nullptr) {
    // Validate the prospective tags (including cross-row evictions) before committing them.
    constexpr int kThreads = 128;
    const int blocks = (params.batch_size - 1) / kThreads + 1;
    PagedCptcValidateRollbackKernel<<<blocks, kThreads, 0, stream>>>(
        static_cast<const uint8_t*>(k_side_dev), static_cast<const uint8_t*>(v_side_dev),
        block_table, past_seqlens, cumulative_seqlens_q, sequence_validity, pending, err_flag);
    CUDA_RETURN_IF_ERROR(cudaGetLastError());
  }
  if (slots != 0) {
    PagedCptcCopyWindowTagsKernel<true><<<metadata_blocks, kMetadataThreads, 0, stream>>>(
        pending.cptc_window, params.cptc_window, params.cptc_rollback);
    CUDA_RETURN_IF_ERROR(cudaGetLastError());
  }
  const bool has_v = (value_cache_dev != nullptr && value != nullptr);
  // Pass 2: append boundary/partial tokens for K then V (V sets valid_mask so Pass 3 sees both sides complete).
  ORT_RETURN_IF_ERROR(LaunchPagedCptcAppendBoundaryOneSide<T>(
      key, key_cache_dev, k_side_dev, block_table, past_seqlens, cumulative_seqlens_q, sequence_validity,
      slot_mapping, params.key_stride, params.k_rt, params, /*is_val=*/false, /*update_mask=*/!has_v, err_flag, stream));
  if (has_v) {
    ORT_RETURN_IF_ERROR(LaunchPagedCptcAppendBoundaryOneSide<T>(
        value, value_cache_dev, v_side_dev, block_table, past_seqlens, cumulative_seqlens_q, sequence_validity,
        slot_mapping, params.value_stride, params.v_rt, params, /*is_val=*/true, /*update_mask=*/true, err_flag, stream));
  }
  // Pass 3: seal all completed 16-token BMS sub-blocks for K then V.
  ORT_RETURN_IF_ERROR(LaunchPagedCptcSealOneSide<T>(
      key, key_cache_dev, k_side_dev, block_table, past_seqlens, cumulative_seqlens_q, sequence_validity,
      slot_mapping, params.key_stride, params.k_rt, params, /*is_val=*/false, /*update_mask=*/!has_v, err_flag, stream));
  if (has_v) {
    ORT_RETURN_IF_ERROR(LaunchPagedCptcSealOneSide<T>(
        value, value_cache_dev, v_side_dev, block_table, past_seqlens, cumulative_seqlens_q, sequence_validity,
        slot_mapping, params.value_stride, params.v_rt, params, /*is_val=*/true, /*update_mask=*/true, err_flag, stream));
  }
  return Status::OK();
}

Status LaunchPagedCptcValidateSnapshots(const KvTieredSet& pools, const KvFormatPagedAttentionParams& params,
                                        cudaStream_t stream) {
  const int slots = params.cptc_window.sink_slots + params.cptc_window.ring_slots;
  if (slots == 0) return Status::OK();
  PagedCptcSnapshotKernel<false><<<slots, 128, 0, stream>>>(pools, params);
  return CUDA_CALL(cudaGetLastError());
}

Status LaunchPagedCptcSaveSnapshots(const KvTieredSet& pools, const KvFormatPagedAttentionParams& params,
                                    cudaStream_t stream) {
  const int slots = params.cptc_window.sink_slots + params.cptc_window.ring_slots;
  if (slots == 0) return Status::OK();
  PagedCptcSnapshotKernel<true><<<slots, 128, 0, stream>>>(pools, params);
  return CUDA_CALL(cudaGetLastError());
}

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
                            cudaStream_t stream) {
  if (IsCptcSideCodec(params.k_rt.codec) && IsCptcSideCodec(params.v_rt.codec)) {
    if (is_bf16) {
      return LaunchPagedCptcAppendPair<__nv_bfloat16>(
          static_cast<const __nv_bfloat16*>(key), static_cast<const __nv_bfloat16*>(value),
          key_cache_dev, value_cache_dev, k_side_dev, v_side_dev, block_table, past_seqlens,
          cumulative_seqlens_q, sequence_validity, slot_mapping, params, err_flag, stream);
    }
    return LaunchPagedCptcAppendPair<half>(
        static_cast<const half*>(key), static_cast<const half*>(value),
        key_cache_dev, value_cache_dev, k_side_dev, v_side_dev, block_table, past_seqlens,
        cumulative_seqlens_q, sequence_validity, slot_mapping, params, err_flag, stream);
  }
  if (is_bf16) {
    ORT_RETURN_IF_ERROR(LaunchKvFormatAppendOneSide<__nv_bfloat16>(
        static_cast<const __nv_bfloat16*>(key), key_cache_dev, k_side_dev, k_static_scale, block_table,
        past_seqlens, cumulative_seqlens_q, sequence_validity, slot_mapping, params.key_stride,
        params.k_rt, params, err_flag, stream));
    if (value_cache_dev != nullptr && value != nullptr) {
      ORT_RETURN_IF_ERROR(LaunchKvFormatAppendOneSide<__nv_bfloat16>(
          static_cast<const __nv_bfloat16*>(value), value_cache_dev, v_side_dev, v_static_scale, block_table,
          past_seqlens, cumulative_seqlens_q, sequence_validity, slot_mapping, params.value_stride,
          params.v_rt, params, err_flag, stream));
    }
    return Status::OK();
  }
  ORT_RETURN_IF_ERROR(LaunchKvFormatAppendOneSide<half>(
      static_cast<const half*>(key), key_cache_dev, k_side_dev, k_static_scale, block_table,
      past_seqlens, cumulative_seqlens_q, sequence_validity, slot_mapping, params.key_stride,
      params.k_rt, params, err_flag, stream));
  if (value_cache_dev != nullptr && value != nullptr) {
    ORT_RETURN_IF_ERROR(LaunchKvFormatAppendOneSide<half>(
        static_cast<const half*>(value), value_cache_dev, v_side_dev, v_static_scale, block_table,
        past_seqlens, cumulative_seqlens_q, sequence_validity, slot_mapping, params.value_stride,
        params.v_rt, params, err_flag, stream));
  }
  return Status::OK();
}

template <typename T>
__global__ void KvPoisonOutputKernel(T* __restrict__ out, int64_t n, const int32_t* __restrict__ err_flag,
                                     int32_t* __restrict__ host_err_flag) {
  const int32_t code = *err_flag;
  if (code == 0) return;
  if (blockIdx.x == 0 && threadIdx.x == 0 && host_err_flag != nullptr) {
    *reinterpret_cast<volatile int32_t*>(host_err_flag) = code;
  }
  const T nan_v = static_cast<T>(NAN);
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    out[i] = nan_v;
  }
}

Status LaunchKvPoisonOutputIfFlagged(bool is_bf16, void* output, int64_t elements, const int32_t* err_flag,
                                     int32_t* host_err_flag, cudaStream_t stream) {
  if (elements <= 0 || err_flag == nullptr) return Status::OK();
  constexpr int kThreads = 256;
  const int blocks = static_cast<int>(std::min<int64_t>((elements + kThreads - 1) / kThreads, 1024));
  if (is_bf16) {
    KvPoisonOutputKernel<__nv_bfloat16><<<blocks, kThreads, 0, stream>>>(
        static_cast<__nv_bfloat16*>(output), elements, err_flag, host_err_flag);
  } else {
    KvPoisonOutputKernel<half><<<blocks, kThreads, 0, stream>>>(
        static_cast<half*>(output), elements, err_flag, host_err_flag);
  }
  return CUDA_CALL(cudaGetLastError());
}

Status LaunchKvFormatRotateHeads(bool is_bf16, const void* src, void* dst,
                                 int64_t total_heads, int32_t head_dim, cudaStream_t stream) {
  if (is_bf16) {
    return CUDA_CALL(LaunchKvRotateHeads<__nv_bfloat16>(
        static_cast<const __nv_bfloat16*>(src), static_cast<__nv_bfloat16*>(dst), total_heads, head_dim, stream));
  }
  return CUDA_CALL(LaunchKvRotateHeads<half>(
      static_cast<const half*>(src), static_cast<half*>(dst), total_heads, head_dim, stream));
}

Status LaunchKvFormatRhtHeads(bool is_bf16, const void* src, void* dst,
                              int64_t total_heads, int32_t head_dim, bool inverse, cudaStream_t stream,
                              int heads_per_token, int src_stride) {
  if (is_bf16) {
    return CUDA_CALL(LaunchKvRhtHeads<__nv_bfloat16>(
        static_cast<const __nv_bfloat16*>(src), static_cast<__nv_bfloat16*>(dst), total_heads, head_dim, inverse, stream,
        heads_per_token, src_stride));
  }
  if (inverse) {
    return CUDA_CALL(LaunchKvRhtHeads(
        static_cast<const float*>(src), static_cast<half*>(dst), total_heads, head_dim, inverse, stream));
  }
  return CUDA_CALL(LaunchKvRhtHeads(
      static_cast<const half*>(src), static_cast<float*>(dst), total_heads, head_dim, inverse, stream,
      heads_per_token, src_stride));
}

PagedCptcWindowState::~PagedCptcWindowState() {
  if (ready != nullptr) {
    if (recorded) {
      static_cast<void>(CUDA_CALL(cudaEventSynchronize(ready)));
    }
    static_cast<void>(CUDA_CALL(cudaEventDestroy(ready)));
  }
}

Status PagedCptcWindowState::Prepare(const AllocatorPtr& allocator, const std::array<const void*, 4>& pool,
                                     int64_t pool_generation, int batch_size, int kv_num_heads, int head_size, int page_size,
                                     size_t packed_sub_block_bytes, uint64_t budget,
                                     cudaStream_t stream) {
  ORT_RETURN_IF_NOT(usable, "PagedAttention: SealKV CPTC window completion event failed.");

  const size_t payload = SafeInt<size_t>(16) * kv_num_heads * head_size * sizeof(__nv_bfloat16);
  const size_t slot_bytes = SafeInt<size_t>(2) * payload + packed_sub_block_bytes + sizeof(uint64_t) + sizeof(uint32_t);
  const uint64_t slots_per_pool = (budget / 2) / slot_bytes;
  const bool same_geometry = payload == payload_bytes && packed_sub_block_bytes == packed_bytes && page_size == block_size;
  auto slots_for = [slots_per_pool](int64_t requested, int allocated) {
    if (slots_per_pool == 0) return 0;
    int slots = 1;
    while (slots < requested && slots <= INT_MAX / 4 && static_cast<uint64_t>(slots) * 2 <= slots_per_pool) {
      slots *= 2;
    }
    return std::max(slots, allocated);
  };
  const int sink_slots = slots_for(std::max<int64_t>(64, 16LL * batch_size), same_geometry ? cache.sink_slots : 0);
  const int ring_slots = slots_for(std::max<int64_t>(64, 32LL * batch_size), same_geometry ? cache.ring_slots : 0);
  const bool reallocate = !same_geometry || sink_slots != cache.sink_slots || ring_slots != cache.ring_slots;
  if (ready == nullptr) {
    CUDA_RETURN_IF_ERROR(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
  } else if (recorded) {
    if (reallocate) {
      CUDA_RETURN_IF_ERROR(cudaEventSynchronize(ready));
    } else {
      CUDA_RETURN_IF_ERROR(cudaStreamWaitEvent(stream, ready, 0));
    }
  }

  if (reallocate) {
    cache = {};
    for (auto& buffer : buffers) buffer.reset();
    binding = {};
    payload_bytes = payload;
    packed_bytes = packed_sub_block_bytes;
    block_size = page_size;
    if (sink_slots == 0) return Status::OK();
    auto allocate_pool = [&](int base, int slots, uint64_t*& tags, uint32_t*& masks, void*& key, void*& value,
                             uint8_t*& packed) {
      buffers[base] = IAllocator::MakeUniquePtr<void>(allocator, static_cast<size_t>(slots) * sizeof(uint64_t));
      buffers[base + 1] = IAllocator::MakeUniquePtr<void>(allocator, static_cast<size_t>(slots) * sizeof(uint32_t));
      buffers[base + 2] = IAllocator::MakeUniquePtr<void>(allocator, SafeInt<size_t>(slots) * payload);
      buffers[base + 3] = IAllocator::MakeUniquePtr<void>(allocator, SafeInt<size_t>(slots) * payload);
      buffers[base + 4] = IAllocator::MakeUniquePtr<void>(allocator, SafeInt<size_t>(slots) * packed_bytes);
      tags = static_cast<uint64_t*>(buffers[base].get());
      masks = static_cast<uint32_t*>(buffers[base + 1].get());
      key = buffers[base + 2].get();
      value = buffers[base + 3].get();
      packed = static_cast<uint8_t*>(buffers[base + 4].get());
    };
    allocate_pool(0, sink_slots, cache.sink_tags, cache.sink_valid_mask, cache.sink_k, cache.sink_v, cache.sink_packed);
    allocate_pool(5, ring_slots, cache.ring_tags, cache.ring_valid_mask, cache.ring_k, cache.ring_v, cache.ring_packed);
    cache.sink_slots = sink_slots;
    cache.ring_slots = ring_slots;
    cache.read_window = true;
  }
  if (cache.read_window && (pool != binding || pool_generation != generation)) {
    const auto invalidate = [&]() -> Status {
      CUDA_RETURN_IF_ERROR(cudaMemsetAsync(cache.sink_tags, 0xFF, static_cast<size_t>(cache.sink_slots) * sizeof(uint64_t), stream));
      CUDA_RETURN_IF_ERROR(cudaMemsetAsync(cache.ring_tags, 0xFF, static_cast<size_t>(cache.ring_slots) * sizeof(uint64_t), stream));
      return Status::OK();
    }();
    if (!invalidate.IsOK()) {
      static_cast<void>(CUDA_CALL(cudaStreamSynchronize(stream)));
      usable = false;
      return invalidate;
    }
    binding = pool;
    generation = pool_generation;
  }
  return Status::OK();
}

Status PagedCptcWindowState::Record(cudaStream_t stream) {
  if (ready == nullptr) return Status::OK();
  const auto error = cudaEventRecord(ready, stream);
  usable = error == cudaSuccess;
  if (usable) {
    recorded = true;
  } else {
    static_cast<void>(CUDA_CALL(cudaStreamSynchronize(stream)));
  }
  return CUDA_CALL(error);
}

template <typename T>
__global__ void KvFormatOutputGateKernel(T* output, const T* gate, int64_t elements) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < elements) {
    output[i] = static_cast<T>(static_cast<float>(output[i]) /
                               (1.0f + expf(-static_cast<float>(gate[i]))));
  }
}

Status LaunchKvFormatOutputGate(bool is_bf16, void* output, const void* gate,
                                int64_t elements, cudaStream_t stream) {
  if (elements == 0) return Status::OK();
  const int blocks = static_cast<int>((elements + 255) / 256);
  if (is_bf16) {
    KvFormatOutputGateKernel<<<blocks, 256, 0, stream>>>(
        static_cast<__nv_bfloat16*>(output), static_cast<const __nv_bfloat16*>(gate), elements);
  } else {
    KvFormatOutputGateKernel<<<blocks, 256, 0, stream>>>(
        static_cast<half*>(output), static_cast<const half*>(gate), elements);
  }
  return CUDA_CALL(cudaGetLastError());
}

template <typename T, typename SinkT = T>
Status LaunchKvFormatPagedDecodeTyped(const T* query,
                                      const KvTieredSet& pools,
                                      const float* k_static_scale,
                                      const float* v_static_scale,
                                      const SinkT* head_sink,
                                      const int32_t* block_table,
                                      const int32_t* cumulative_seqlens_q,
                                      const int32_t* cumulative_seqlens_kv,
                                      const int32_t* sequence_validity,
                                      const KvFormatPagedAttentionParams& params,
                                      int32_t num_splits,
                                      float* partial_out,
                                      float* partial_max,
                                      float* partial_sum,
                                      T* output,
                                      cudaStream_t stream) {
  ORT_RETURN_IF(params.head_size > 256,
                "KvFormatPagedDecode supports head_size <= 256, got ", params.head_size);
  // Tokens go on grid x (up to 2^31 - 1); grid y/z are capped at 65535, which a long prefill can exceed.
  const dim3 split_grid(params.token_count, params.num_heads, num_splits);
  const size_t smem_bytes = (4 * 2 + 4 * static_cast<size_t>(params.head_size)) * sizeof(float);
  KvFormatPagedDecodeSplitKernel<T><<<split_grid, 128, smem_bytes, stream>>>(
      query, pools, k_static_scale, v_static_scale, block_table, cumulative_seqlens_q,
      cumulative_seqlens_kv, sequence_validity, params, num_splits,
      partial_out, partial_max, partial_sum);
  CUDA_RETURN_IF_ERROR(cudaGetLastError());

  const dim3 merge_grid(params.token_count, params.num_heads);
  const int merge_threads = std::min(256, ((params.head_size + 31) / 32) * 32);
  KvFormatPagedDecodeMergeKernel<T, SinkT><<<merge_grid, merge_threads, 0, stream>>>(
      partial_out, partial_max, partial_sum, head_sink, output,
      params.token_count, params.num_heads, params.head_size, num_splits, params.sink_per_token);
  return CUDA_CALL(cudaGetLastError());
}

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
                                 cudaStream_t stream) {
  if (is_bf16) {
    return LaunchKvFormatPagedDecodeTyped<__nv_bfloat16>(
        static_cast<const __nv_bfloat16*>(query), pools, k_static_scale, v_static_scale,
        static_cast<const __nv_bfloat16*>(head_sink), block_table, cumulative_seqlens_q,
        cumulative_seqlens_kv, sequence_validity, params, num_splits,
        partial_out, partial_max, partial_sum, static_cast<__nv_bfloat16*>(output), stream);
  }
  if (IsCptcSideCodec(params.k_rt.codec)) {
    return LaunchKvFormatPagedDecodeTyped<float, half>(
        static_cast<const float*>(query), pools, k_static_scale, v_static_scale,
        static_cast<const half*>(head_sink), block_table, cumulative_seqlens_q,
        cumulative_seqlens_kv, sequence_validity, params, num_splits,
        partial_out, partial_max, partial_sum, static_cast<float*>(output), stream);
  }
  return LaunchKvFormatPagedDecodeTyped<half>(
      static_cast<const half*>(query), pools, k_static_scale, v_static_scale,
      static_cast<const half*>(head_sink), block_table, cumulative_seqlens_q,
      cumulative_seqlens_kv, sequence_validity, params, num_splits,
      partial_out, partial_max, partial_sum, static_cast<half*>(output), stream);
}

}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
