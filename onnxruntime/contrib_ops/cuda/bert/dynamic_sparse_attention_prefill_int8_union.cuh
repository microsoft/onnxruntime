// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
//
// Multi-query block-union INT8 tensor-core prefill kernel for DynamicSparseAttention (selected_only, main INT8 KV
// cache, head_size = 256, GQA group = 8, BF16 output).
//
// Eight adjacent queries within a batch share one 256-thread CTA per KV head (1 warp per query). A lightweight bitmap
// pass (DynamicSparseAttentionBuildUnionKernel) builds the ascending union of 4-token KV blocks selected by those 8
// queries together with a per-cell 8-bit query membership mask. DynamicSparseAttentionInt8TcUnionKernel then walks
// that union once per KV head, staging K and V directly as INT8 via cp.async (35.6 KB dynamic SMEM -> 2 CTAs/SM on
// 99 KB SM 12.0), converting K/V to FP16 in registers, and executing transposed m16n8k16 MMAs:
//   * QK = K (16 keys x 256) * Q'^T (256 x 8 heads) -> 100% MMA lane utilization (zero M-padding)
//   * PV = V^T (16 channels x 16 keys) * P (16 keys x 8 heads) -> 100% MMA utilization, (even, odd) channel pairs land
//     in the same lane for shuffle-free coalesced bf16x2 stores.
// Any tile whose union exceeds kUnionCap blocks or contains duplicate indices within a query marks count =
// kUnionFallback (-1) and is handled transparently by the existing 1-query DynamicSparseAttentionInt8TcKernel.

#pragma once

#include "contrib_ops/cuda/bert/dynamic_sparse_attention_prefill_int8.cuh"

namespace onnxruntime {
namespace contrib {
namespace cuda {
namespace dsa_prefill {

constexpr int kUnionQ = 8;
constexpr int kUnionHeads = 8;
constexpr int kUnionThreads = 256;
constexpr int kUnionTile = 64;    // union keys per stage (16 x 4-token blocks)
constexpr int kUnionWin = 32768;  // 4-token blocks per bitmap window (131,072 KV tokens/pass)
constexpr int kUnionWords = kUnionWin / 32;
constexpr int kUnionCap = 2048;        // max 4-token blocks per 8-query union (8,192 union keys)
constexpr int kUnionMaxDepth = 32768;  // above 32K context, 8-query unions widen past 1-query crossover -> fallback
constexpr int kUnionFallback = -1;

struct alignas(8) UnionBlock {
  int32_t id;
  uint32_t membership;  // bit (8 * (cell & 3) + warp_q)
};

struct alignas(16) UnionTile {
  int32_t count;
  uint32_t live;
  UnionBlock blocks[kUnionCap];
};

inline size_t GetInt8UnionWorkspaceBytes(int batch_size, int sequence_length) {
  const size_t tiles_per_batch = static_cast<size_t>((sequence_length + kUnionQ - 1) / kUnionQ);
  return static_cast<size_t>(batch_size) * tiles_per_batch * sizeof(UnionTile);
}

constexpr int kUnionQStride = kHeadDim + 8;  // 264 fp16 elements per (query, head) row
constexpr size_t kUnionQBytes = static_cast<size_t>(kUnionQ) * kUnionHeads * kUnionQStride * sizeof(__half);
constexpr size_t kUnionKVBytes = 2 * static_cast<size_t>(kInt8TileBytes);  // sK8[64 x 272] + sV8[64 x 272] = 34,816 B
constexpr size_t kUnionMetaBytes =
    2 * (kUnionTile * sizeof(int32_t) + (kUnionTile / 4) * sizeof(uint32_t));  // double-buffered sRows + sMask = 640 B
constexpr size_t kUnionMainBytes = kUnionKVBytes > kUnionQBytes ? kUnionKVBytes : kUnionQBytes;
constexpr size_t kUnionSharedBytes = kUnionMainBytes + kUnionMetaBytes;  // 35,456 B

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
// bytes (0, 2) -> even_h2, bytes (1, 3) -> odd_h2 (two fp16 each).
__device__ __forceinline__ void Int8x4ToHalf2EvenOdd(uint32_t w, uint32_t& even_h2, uint32_t& odd_h2) {
  const uint32_t x = w ^ 0x80808080u;
  uint32_t a;
  uint32_t b;
  asm("prmt.b32 %0, %1, %2, 0x5240;\n" : "=r"(a) : "r"(x), "r"(0x64646464u));
  asm("prmt.b32 %0, %1, %2, 0x5341;\n" : "=r"(b) : "r"(x), "r"(0x64646464u));
  even_h2 = Half2MinusBias(a);
  odd_h2 = Half2MinusBias(b);
}

// Single-warp FP32 fallback for one query row (all 8 GQA heads) matching AttendRowFp32<false>.
__device__ __noinline__ void AttendRowFp32SingleWarp(
    const __nv_bfloat16* __restrict__ query,
    const int8_t* __restrict__ key,
    const int8_t* __restrict__ value,
    const float* __restrict__ key_scale,
    const float* __restrict__ value_scale,
    const int32_t* __restrict__ row_indices,
    int count,
    int total,
    int query_position,
    float scale,
    __nv_bfloat16* __restrict__ output,
    int lane,
    bool query_fp16,
    const int32_t* __restrict__ page_table,
    int main_capacity,
    const int8_t* __restrict__ fallback_key,
    const int8_t* __restrict__ fallback_value,
    const __nv_bfloat16* __restrict__ output_gate,
    InlineQPrepParams q_prep,
    int rotary_pos) {
  float ks[8];
  float vs[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    ks[j] = key_scale[lane + j * 32];
    vs[j] = value_scale[lane + j * 32];
  }
  const __half* query_h = reinterpret_cast<const __half*>(query);
  for (int h = 0; h < kUnionHeads; ++h) {
    float q[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int64_t q_idx = static_cast<int64_t>(h) * kHeadDim + lane + j * 32;
      q[j] = query_fp16 ? __half2float(query_h[q_idx]) : __bfloat162float(query[q_idx]);
    }
    if (q_prep.q_norm_weight != nullptr) {
      float sq = 0.0f;
#pragma unroll
      for (int j = 0; j < 8; ++j) sq += q[j] * q[j];
#pragma unroll
      for (int delta = 16; delta > 0; delta >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, delta);
      const float inv_rms = rsqrtf(sq * (1.0f / static_cast<float>(kHeadDim)) + q_prep.qk_norm_epsilon);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int d = lane + j * 32;
        const float w = q_prep.norm_fp32
                            ? reinterpret_cast<const float*>(q_prep.q_norm_weight)[d]
                            : __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(q_prep.q_norm_weight)[d]);
        q[j] = q[j] * inv_rms * w;
      }
    }
    if (q_prep.rotary_dim > 0 && rotary_pos >= 0 && rotary_pos < q_prep.rotary_max_position) {
      const int half_rot = q_prep.rotary_dim >> 1;
      const int half_j = half_rot >> 5;
      const int64_t cache_row = static_cast<int64_t>(rotary_pos) * half_rot;
      for (int j = 0; j < half_j; ++j) {
        const int64_t cache_idx = cache_row + j * 32 + lane;
        const float c = q_prep.rotary_fp32
                            ? reinterpret_cast<const float*>(q_prep.cos_cache)[cache_idx]
                            : __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(q_prep.cos_cache)[cache_idx]);
        const float s = q_prep.rotary_fp32
                            ? reinterpret_cast<const float*>(q_prep.sin_cache)[cache_idx]
                            : __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(q_prep.sin_cache)[cache_idx]);
        const float a = q[j];
        const float b = q[j + half_j];
        q[j] = a * c - b * s;
        q[j + half_j] = b * c + a * s;
      }
    }
    float numerator[8] = {};
    float maximum = -FLT_MAX;
    float denominator = 0.0f;
    for (int i = 0; i < count; ++i) {
      const int index = row_indices[i];
      if (index < 0 || index >= total || index > query_position || (main_capacity > 0 && index >= main_capacity)) {
        continue;
      }
      int phys_index = index;
      const int8_t* k_src = key;
      const int8_t* v_src = value;
      if (page_table != nullptr) {
        const int sl = page_table[index >> 2];
        if (sl >= 0) {
          phys_index = (sl << 2) | (index & 3);
        } else if (fallback_key != nullptr && fallback_value != nullptr) {
          k_src = fallback_key;
          v_src = fallback_value;
        } else {
          continue;
        }
      }
      const int64_t offset = static_cast<int64_t>(phys_index) * kHeadDim + lane;
      float dot = 0.0f;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        dot += q[j] * (static_cast<float>(k_src[offset + j * 32]) * ks[j]);
      }
#pragma unroll
      for (int delta = 16; delta > 0; delta /= 2) {
        dot += __shfl_xor_sync(0xffffffffu, dot, delta);
      }
      const float score = dot * scale;
      const float next_max = fmaxf(maximum, score);
      const float correction = expf(maximum - next_max);
      const float diff = score - next_max;
      const bool shift_exp = diff < -80.0f;
      const float probability = expf(shift_exp ? diff + 80.0f * 0.693147180559945309f : diff);
      const float prob_unscale = shift_exp ? 0x1p-80f : 1.0f;
      denominator = denominator * correction + (shift_exp ? 0.0f : probability);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float pv = probability * static_cast<float>(v_src[offset + j * 32]);
        numerator[j] = numerator[j] * correction + pv * (vs[j] * prob_unscale);
      }
      maximum = next_max;
    }
    const float inverse = denominator == 0.0f ? 0.0f : 1.0f / denominator;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int d = lane + j * 32;
      const int64_t out_off = static_cast<int64_t>(h) * kHeadDim + d;
      float v = numerator[j] * inverse;
      if (output_gate != nullptr) {
        v *= SigmoidGate(__bfloat162float(output_gate[out_off]));
      }
      output[out_off] = __float2bfloat16_rn(v);
    }
  }
}
#endif

// Builds the 4-token block union for each 8-query tile within a batch.
// grid = (batch_size * ceil(sequence_length / 8), 1, 1), block = 256.
__global__ void __launch_bounds__(kUnionThreads) DynamicSparseAttentionBuildUnionKernel(
    const int32_t* __restrict__ selected_indices,
    const int32_t* __restrict__ selected_counts,
    const int32_t* __restrict__ seqlens_k,
    int sequence_length,
    int capacity,
    int max_selected,
    int tiles_per_batch,
    UnionTile* __restrict__ tiles) {
  __shared__ uint32_t bits[kUnionWords];
  __shared__ int32_t pre[kUnionWords];
  __shared__ int32_t wsum[8];
  __shared__ int32_t wmax[8];
  __shared__ int32_t has_dup;

  const int t = threadIdx.x;
  const int lane = t & 31;
  const int w = t >> 5;
  const int tile_id = blockIdx.x;
  const int batch = tile_id / tiles_per_batch;
  const int s0 = (tile_id - batch * tiles_per_batch) * kUnionQ;
  const int s = s0 + w;
  const int row = batch * sequence_length + s;

  const int64_t total_length = static_cast<int64_t>(seqlens_k[batch]) + 1;
  const bool valid_length = total_length >= sequence_length && total_length <= capacity;
  const int total = valid_length ? static_cast<int>(total_length) : 0;
  const int query_position = valid_length ? (total - sequence_length + s) : -1;
  const int max_valid = min(min(total, capacity), query_position + 1);
  const bool q_live = (s < sequence_length) && valid_length;
  const int n = q_live ? max(0, min(selected_counts[row], max_selected)) : 0;
  const int32_t* my = selected_indices + static_cast<int64_t>(row) * max_selected;
  UnionTile& tile = tiles[tile_id];

  // Skip wide deep-context unions (> kUnionMaxDepth) where 1-query attention is faster; otherwise bound hi directly.
  const int last_s = min(sequence_length, s0 + kUnionQ) - 1;
  const int tile_max_tok = valid_length ? min(min(total, capacity), total - sequence_length + last_s + 1) : 0;
  if (tile_max_tok > kUnionMaxDepth) {
    if (t == 0) {
      tile.count = kUnionFallback;
      tile.live = 0u;
    }
    return;
  }
  int hi = (tile_max_tok - 1) >> 2;
  if (hi >= kUnionWin) {
    int my_hi = -1;
    for (int i = lane; i < n; i += 32) {
      const int idx = __ldg(my + i);
      if (idx >= 0 && idx < max_valid) {
        my_hi = max(my_hi, idx >> 2);
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      my_hi = max(my_hi, __shfl_xor_sync(0xffffffffu, my_hi, off));
    }
    if (lane == 0) {
      wmax[w] = my_hi;
    }
    __syncthreads();
    hi = -1;
#pragma unroll
    for (int i = 0; i < 8; ++i) hi = max(hi, wmax[i]);
  }
  if (t == 0) {
    has_dup = 0;
  }
  __syncthreads();

  int base = 0;
  for (int b0 = 0; b0 <= hi; b0 += kUnionWin) {
    const int nw = min(kUnionWords, ((hi - b0) >> 5) + 1);
    for (int i = t; i < nw; i += kUnionThreads) bits[i] = 0u;
    __syncthreads();

    for (int i = lane; i < n; i += 32) {
      const int idx = __ldg(my + i);
      if (idx >= 0 && idx < max_valid) {
        const int b = (idx >> 2) - b0;
        if (b >= 0 && b < kUnionWin) {
          atomicOr(&bits[b >> 5], 1u << (b & 31));
        }
      }
    }
    __syncthreads();

    // Exclusive scan of popcounts across nw <= 1024 words (4 words/thread).
    int c[4];
    int sum = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int i = t * 4 + j;
      c[j] = i < nw ? __popc(bits[i]) : 0;
      sum += c[j];
    }
    int inc = sum;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int v = __shfl_up_sync(0xffffffffu, inc, o);
      if (lane >= o) inc += v;
    }
    if (lane == 31) wsum[w] = inc;
    __syncthreads();

    int wb = 0;
    int total_new = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      wb += i < w ? wsum[i] : 0;
      total_new += wsum[i];
    }
    if (base + total_new > kUnionCap) {
      if (t == 0) {
        tile.count = kUnionFallback;
        tile.live = 0u;
      }
      return;
    }

    int run = base + wb + inc - sum;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int i = t * 4 + j;
      if (i < nw) {
        pre[i] = run;
        uint32_t m = bits[i];
        int r = run;
        while (m) {
          const int bit = __ffs(m) - 1;
          m &= m - 1;
          tile.blocks[r] = UnionBlock{b0 + i * 32 + bit, 0u};
          ++r;
        }
      }
      run += c[j];
    }
    __syncthreads();

    for (int i = lane; i < n; i += 32) {
      const int idx = __ldg(my + i);
      if (idx >= 0 && idx < max_valid) {
        const int b = (idx >> 2) - b0;
        if (b >= 0 && b < kUnionWin) {
          const int r = pre[b >> 5] + __popc(bits[b >> 5] & ((1u << (b & 31)) - 1u));
          const uint32_t bit = 1u << (8 * (idx & 3) + w);
          const uint32_t old = atomicOr(&tile.blocks[r].membership, bit);
          if ((old & bit) != 0u) {
            atomicExch(&has_dup, 1);
          }
        }
      }
    }
    __syncthreads();
    if (has_dup != 0) {
      if (t == 0) {
        tile.count = kUnionFallback;
        tile.live = 0u;
      }
      return;
    }
    base += total_new;
  }

  if (t == 0) {
    uint32_t live = 0u;
    for (int i = 0; i < kUnionQ; ++i) {
      if (s0 + i < sequence_length) live |= (1u << i);
    }
    tile.count = base;
    tile.live = live;
  }
}

// 8-query union INT8 tensor-core prefill kernel (GQA group == 8, head_size == 256).
// grid = (batch_size * tiles_per_batch, kv_num_heads), block = 256, dynamic smem = kUnionSharedBytes (35,456 B).
// Use 1 CTA/SM launch bounds so acc_o[16][4] + qf[16][2] + score[4][4] + pf[4][2] stay in registers without spilling.
__global__ void __launch_bounds__(kUnionThreads, 1) DynamicSparseAttentionInt8TcUnionKernel(
    const __nv_bfloat16* __restrict__ query,
    const int8_t* __restrict__ key,
    const int8_t* __restrict__ value,
    const int32_t* __restrict__ selected_indices,
    const int32_t* __restrict__ selected_counts,
    const int32_t* __restrict__ seqlens_k,
    __nv_bfloat16* __restrict__ output,
    const UnionTile* __restrict__ tiles,
    int tiles_per_batch,
    int sequence_length,
    int num_heads,
    int kv_num_heads,
    int capacity,
    int max_selected,
    float scale,
    const float* __restrict__ key_scale,
    const float* __restrict__ value_scale,
    bool query_fp16,
    const int32_t* __restrict__ page_table,
    int kv_stride_capacity,
    const int8_t* __restrict__ fallback_key,
    const int8_t* __restrict__ fallback_value,
    const __nv_bfloat16* __restrict__ output_gate,
    InlineQPrepParams q_prep) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  // Schedule deeper tiles first to minimize tail waves.
  const int tile_id = static_cast<int>(gridDim.x) - 1 - static_cast<int>(blockIdx.x);
  const int kv_head = static_cast<int>(blockIdx.y);
  const UnionTile& tile = tiles[tile_id];
  const int block_count = tile.count;
  if (block_count == kUnionFallback) {
    return;
  }

  extern __shared__ __align__(16) unsigned char smem_raw[];
  unsigned char* sK8 = smem_raw;
  unsigned char* sV8 = smem_raw + kInt8TileBytes;
  __half* sQ = reinterpret_cast<__half*>(smem_raw);
  int32_t* sRows = reinterpret_cast<int32_t*>(smem_raw + kUnionMainBytes);
  uint32_t* sMask = reinterpret_cast<uint32_t*>(sRows + 2 * kUnionTile);

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int gid = lane >> 2;  // 0..7
  const int lid = lane & 3;   // 0..3

  const int batch = tile_id / tiles_per_batch;
  const int s0 = (tile_id - batch * tiles_per_batch) * kUnionQ;
  const int s = s0 + warp;
  const bool q_live = s < sequence_length;
  const int row = batch * sequence_length + s;

  const int64_t total_length = static_cast<int64_t>(seqlens_k[batch]) + 1;
  const bool valid_length = total_length >= sequence_length && total_length <= capacity;
  const int total = valid_length ? static_cast<int>(total_length) : 0;
  const int query_position = valid_length ? (total - sequence_length + s) : -1;
  const int stride_cap = kv_stride_capacity > 0 ? kv_stride_capacity : capacity;
  const int64_t kv_head_offset = (static_cast<int64_t>(batch) * kv_num_heads + kv_head) * stride_cap * kHeadDim;
  const int8_t* key_base = key + kv_head_offset;
  const int8_t* value_base = value + kv_head_offset;
  const int64_t fb_kv_head_offset = (static_cast<int64_t>(batch) * kv_num_heads + kv_head) * capacity * kHeadDim;
  const int8_t* fb_key_base = fallback_key != nullptr ? fallback_key + fb_kv_head_offset : nullptr;
  const int8_t* fb_val_base = fallback_value != nullptr ? fallback_value + fb_kv_head_offset : nullptr;

  const int rotary_pos = (q_live && q_prep.rotary_dim > 0)
                             ? (q_prep.position_ids != nullptr ? static_cast<int>(q_prep.position_ids[row])
                                                               : query_position)
                             : -1;
  const __nv_bfloat16* query_group =
      q_live ? (query + (static_cast<int64_t>(row) * num_heads + kv_head * kUnionHeads) * kHeadDim) : nullptr;

  // Stage Q' = Q * key_scale (with optional inline Q RMSNorm + RoPE) into sQ[64][kUnionQStride].
  bool needs_fp32 = false;
  bool large_value_scale = false;
  {
    const float4 k0 = *reinterpret_cast<const float4*>(key_scale + kv_head * kHeadDim + lane * 8);
    const float4 k1 = *reinterpret_cast<const float4*>(key_scale + kv_head * kHeadDim + lane * 8 + 4);
    float qn[8];
    float cs[8];
    float sn[8];
    const bool do_inline_norm = q_live && q_prep.q_norm_weight != nullptr;
    const bool do_inline_rotary =
        q_live && q_prep.rotary_dim > 0 && rotary_pos >= 0 && rotary_pos < q_prep.rotary_max_position;
    const int half_lanes = do_inline_rotary ? ((q_prep.rotary_dim >> 1) >> 3) : 0;
    if (do_inline_norm) {
      if (q_prep.norm_fp32) {
        const float4 w0 = *reinterpret_cast<const float4*>(
            reinterpret_cast<const float*>(q_prep.q_norm_weight) + lane * 8);
        const float4 w1 = *reinterpret_cast<const float4*>(
            reinterpret_cast<const float*>(q_prep.q_norm_weight) + lane * 8 + 4);
        qn[0] = w0.x;
        qn[1] = w0.y;
        qn[2] = w0.z;
        qn[3] = w0.w;
        qn[4] = w1.x;
        qn[5] = w1.y;
        qn[6] = w1.z;
        qn[7] = w1.w;
      } else {
        const uint4 w = *reinterpret_cast<const uint4*>(
            reinterpret_cast<const __nv_bfloat16*>(q_prep.q_norm_weight) + lane * 8);
        const float2 w01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.x));
        const float2 w23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.y));
        const float2 w45 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.z));
        const float2 w67 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.w));
        qn[0] = w01.x;
        qn[1] = w01.y;
        qn[2] = w23.x;
        qn[3] = w23.y;
        qn[4] = w45.x;
        qn[5] = w45.y;
        qn[6] = w67.x;
        qn[7] = w67.y;
      }
    }
    if (do_inline_rotary && lane < 2 * half_lanes) {
      const int half_rot = q_prep.rotary_dim >> 1;
      const int cache_col = (lane < half_lanes ? lane : lane - half_lanes) * 8;
      const int64_t cache_off = static_cast<int64_t>(rotary_pos) * half_rot + cache_col;
      if (q_prep.rotary_fp32) {
        const float4 c0 = *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(q_prep.cos_cache) + cache_off);
        const float4 c1 = *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(q_prep.cos_cache) + cache_off + 4);
        const float4 s0v = *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(q_prep.sin_cache) + cache_off);
        const float4 s1v = *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(q_prep.sin_cache) + cache_off + 4);
        cs[0] = c0.x;
        cs[1] = c0.y;
        cs[2] = c0.z;
        cs[3] = c0.w;
        cs[4] = c1.x;
        cs[5] = c1.y;
        cs[6] = c1.z;
        cs[7] = c1.w;
        sn[0] = s0v.x;
        sn[1] = s0v.y;
        sn[2] = s0v.z;
        sn[3] = s0v.w;
        sn[4] = s1v.x;
        sn[5] = s1v.y;
        sn[6] = s1v.z;
        sn[7] = s1v.w;
      } else {
        const uint4 cu = *reinterpret_cast<const uint4*>(
            reinterpret_cast<const __nv_bfloat16*>(q_prep.cos_cache) + cache_off);
        const uint4 su = *reinterpret_cast<const uint4*>(
            reinterpret_cast<const __nv_bfloat16*>(q_prep.sin_cache) + cache_off);
        const float2 c01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&cu.x));
        const float2 c23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&cu.y));
        const float2 c45 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&cu.z));
        const float2 c67 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&cu.w));
        const float2 s01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&su.x));
        const float2 s23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&su.y));
        const float2 s45 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&su.z));
        const float2 s67 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&su.w));
        cs[0] = c01.x;
        cs[1] = c01.y;
        cs[2] = c23.x;
        cs[3] = c23.y;
        cs[4] = c45.x;
        cs[5] = c45.y;
        cs[6] = c67.x;
        cs[7] = c67.y;
        sn[0] = s01.x;
        sn[1] = s01.y;
        sn[2] = s23.x;
        sn[3] = s23.y;
        sn[4] = s45.x;
        sn[5] = s45.y;
        sn[6] = s67.x;
        sn[7] = s67.y;
      }
    }
    if (tid < kHeadDim / 4) {
      const float4 v = *reinterpret_cast<const float4*>(value_scale + kv_head * kHeadDim + tid * 4);
      needs_fp32 = !(fabsf(v.x) <= FLT_MAX) || !(fabsf(v.y) <= FLT_MAX) || !(fabsf(v.z) <= FLT_MAX) ||
                   !(fabsf(v.w) <= FLT_MAX);
      large_value_scale = fabsf(v.x) > kInt8TcMaxValueScale || fabsf(v.y) > kInt8TcMaxValueScale ||
                          fabsf(v.z) > kInt8TcMaxValueScale || fabsf(v.w) > kInt8TcMaxValueScale;
    }

    const float error_scale = scale * 128.0f;
#pragma unroll
    for (int h = 0; h < kUnionHeads; ++h) {
      uint4 packed = make_uint4(0, 0, 0, 0);
      if (q_live) {
        float rounding_error = 0.0f;
        auto to_half2 = [&needs_fp32, &rounding_error](float x, float y) {
          needs_fp32 |= !(fabsf(x) <= 65504.0f) || !(fabsf(y) <= 65504.0f);
          const __half2 hh = __floats2half2_rn(x, y);
          const float2 rd = __half22float2(hh);
          rounding_error += fabsf(x - rd.x) + fabsf(y - rd.y);
          return hh;
        };
        const uint4 q = *reinterpret_cast<const uint4*>(query_group + static_cast<int64_t>(h) * kHeadDim + lane * 8);
        const float2 q01 = query_fp16 ? __half22float2(*reinterpret_cast<const __half2*>(&q.x))
                                      : __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q.x));
        const float2 q23 = query_fp16 ? __half22float2(*reinterpret_cast<const __half2*>(&q.y))
                                      : __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q.y));
        const float2 q45 = query_fp16 ? __half22float2(*reinterpret_cast<const __half2*>(&q.z))
                                      : __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q.z));
        const float2 q67 = query_fp16 ? __half22float2(*reinterpret_cast<const __half2*>(&q.w))
                                      : __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q.w));
        float qv[8] = {q01.x, q01.y, q23.x, q23.y, q45.x, q45.y, q67.x, q67.y};
        if (do_inline_norm) {
          float sq = 0.0f;
#pragma unroll
          for (int m = 0; m < 8; ++m) sq += qv[m] * qv[m];
#pragma unroll
          for (int offset = 16; offset > 0; offset >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, offset);
          const float inv_rms = rsqrtf(sq * (1.0f / static_cast<float>(kHeadDim)) + q_prep.qk_norm_epsilon);
#pragma unroll
          for (int m = 0; m < 8; ++m) qv[m] = qv[m] * inv_rms * qn[m];
        }
        if (do_inline_rotary) {
          const float sgn = lane < half_lanes ? -1.0f : 1.0f;
#pragma unroll
          for (int m = 0; m < 8; ++m) {
            const float partner = __shfl_xor_sync(0xffffffffu, qv[m], half_lanes);
            if (lane < 2 * half_lanes) {
              qv[m] = qv[m] * cs[m] + sgn * partner * sn[m];
            }
          }
        }
        const __half2 h01 = to_half2(qv[0] * k0.x, qv[1] * k0.y);
        const __half2 h23 = to_half2(qv[2] * k0.z, qv[3] * k0.w);
        const __half2 h45 = to_half2(qv[4] * k1.x, qv[5] * k1.y);
        const __half2 h67 = to_half2(qv[6] * k1.z, qv[7] * k1.w);
        packed.x = *reinterpret_cast<const uint32_t*>(&h01);
        packed.y = *reinterpret_cast<const uint32_t*>(&h23);
        packed.z = *reinterpret_cast<const uint32_t*>(&h45);
        packed.w = *reinterpret_cast<const uint32_t*>(&h67);
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
          rounding_error += __shfl_xor_sync(0xffffffffu, rounding_error, offset);
        }
        needs_fp32 |= !(rounding_error * error_scale <= kInt8TcQueryErrorBudget);
      }
      *reinterpret_cast<uint4*>(sQ + (warp * kUnionHeads + h) * kUnionQStride + lane * 8) = packed;
    }
  }

  if (__syncthreads_or(needs_fp32)) {
    if (q_live) {
      const int count = valid_length ? max(0, min(selected_counts[row], max_selected)) : 0;
      const int64_t group_off = (static_cast<int64_t>(row) * num_heads + kv_head * kUnionHeads) * kHeadDim;
      AttendRowFp32SingleWarp(
          query_group, key_base, value_base, key_scale + kv_head * kHeadDim, value_scale + kv_head * kHeadDim,
          selected_indices + static_cast<int64_t>(row) * max_selected, count, total, query_position, scale,
          output + group_off, lane, query_fp16, page_table, capacity, fb_key_base, fb_val_base,
          output_gate != nullptr ? output_gate + group_off : nullptr, q_prep, rotary_pos);
    }
    return;
  }

  // Load B fragments of Q'^T with the channel permutation matching Int8x4ToHalf2Adjacent:
  // lane (gid = head 0..7, lid = 0..3) loads channels 16*j + 4*lid + {0,1} and {2,3}.
  uint32_t qf[16][2];
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    const uint2 v = *reinterpret_cast<const uint2*>(sQ + (warp * kUnionHeads + gid) * kUnionQStride + 16 * j + 4 * lid);
    qf[j][0] = v.x;
    qf[j][1] = v.y;
  }
  const bool check_tail_depth = __syncthreads_or(large_value_scale);

  auto resolve_cell = [&](int raw) -> int {
    if (page_table == nullptr) return raw;
    const int sl = page_table[raw >> 2];
    if (sl >= 0) return (sl << 2) | (raw & 3);
    return (fb_key_base != nullptr && fb_val_base != nullptr) ? (-2 - raw) : -1;
  };

  struct AheadStage {
    uint32_t mask;
    int32_t rows[4];
  };
  auto fetch_stage = [&](int start_key) {
    AheadStage a{0u, {-1, -1, -1, -1}};
    if (tid < kUnionTile / 4) {
      const int e = (start_key >> 2) + tid;
      if (e < block_count) {
        const UnionBlock b = tile.blocks[e];
        a.mask = b.membership;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          if ((a.mask >> (8 * r)) & 0xffu) {
            a.rows[r] = resolve_cell(b.id * 4 + r);
          }
        }
      }
    }
    return a;
  };
  auto publish_stage = [&](int buf, const AheadStage& a) {
    if (tid < kUnionTile / 4) {
      sMask[buf * (kUnionTile / 4) + tid] = a.mask;
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        sRows[buf * kUnionTile + tid * 4 + r] = a.rows[r];
      }
    }
  };

  const uint32_t k_smem_base = static_cast<uint32_t>(__cvta_generic_to_shared(sK8));
  const uint32_t v_smem_base = static_cast<uint32_t>(__cvta_generic_to_shared(sV8));
  const int load_chunk = tid & 15;

  auto issue_k_stage = [&](int buf) {
#pragma unroll
    for (int i = 0; i < kUnionTile / 16; ++i) {
      const int cand = i * 16 + (tid >> 4);
      const int idx = sRows[buf * kUnionTile + cand];
      const bool is_fb = idx <= -2;
      const bool valid = idx >= 0 || is_fb;
      const int phys = is_fb ? (-2 - idx) : (idx >= 0 ? idx : 0);
      const int8_t* src = is_fb ? fb_key_base : key_base;
      CpAsync16Zfill(k_smem_base + static_cast<uint32_t>(cand * kInt8RowStride + load_chunk * 16),
                     src + static_cast<int64_t>(phys) * kHeadDim + load_chunk * 16, valid);
    }
  };
  auto issue_v_stage = [&](int buf) {
#pragma unroll
    for (int i = 0; i < kUnionTile / 16; ++i) {
      const int cand = i * 16 + (tid >> 4);
      const int idx = sRows[buf * kUnionTile + cand];
      const bool is_fb = idx <= -2;
      const bool valid = idx >= 0 || is_fb;
      const int phys = is_fb ? (-2 - idx) : (idx >= 0 ? idx : 0);
      const int8_t* src = is_fb ? fb_val_base : value_base;
      CpAsync16Zfill(v_smem_base + static_cast<uint32_t>(cand * kInt8RowStride + load_chunk * 16),
                     src + static_cast<int64_t>(phys) * kHeadDim + load_chunk * 16, valid);
    }
  };

  const int end = block_count * 4;
  AheadStage ahead{};
  int cur_buf = 0;
  if (end > 0) {
    publish_stage(0, fetch_stage(0));
    __syncthreads();
    issue_k_stage(0);
    CpAsyncCommit();
    ahead = fetch_stage(kUnionTile);
  }

  float acc_o[16][4];
#pragma unroll
  for (int n = 0; n < 16; ++n) {
    acc_o[n][0] = acc_o[n][1] = acc_o[n][2] = acc_o[n][3] = 0.0f;
  }
  float run_max[2] = {-FLT_MAX, -FLT_MAX};
  float run_sum[2] = {0.0f, 0.0f};
  float lowest_depth = 0.0f;
  constexpr float kLog2e = 1.44269504088896341f;

  const uint32_t kv_lane_row_off =
      static_cast<uint32_t>(((lane & 7) + ((lane >> 3) & 1) * 8) * kInt8RowStride + (lane >> 4) * 16);
  const int p_src = (lid << 3) | (gid >> 1);
  const uint32_t p_sel = (gid & 1) ? 0x7632u : 0x5410u;

  for (int start = 0; start < end; start += kUnionTile) {
    CpAsyncWait<0>();  // sK8 is ready
    __syncthreads();
    issue_v_stage(cur_buf);
    CpAsyncCommit();

    const int next_buf = cur_buf ^ 1;
    if (start + kUnionTile < end) {
      publish_stage(next_buf, ahead);
    }

    const uint32_t* cur_mask = sMask + cur_buf * (kUnionTile / 4);
    const bool mine = q_live && __any_sync(0xffffffffu, lane < (kUnionTile / 4) && (cur_mask[lane] & (0x01010101u << warp)));

    float score[4][4];
    uint32_t pf[4][2];
    float alpha[2] = {1.0f, 1.0f};
    if (mine) {
#pragma unroll
      for (int m = 0; m < 4; ++m) {
        score[m][0] = score[m][1] = score[m][2] = score[m][3] = 0.0f;
        const uint32_t k_addr = k_smem_base + static_cast<uint32_t>(m * 16 * kInt8RowStride) + kv_lane_row_off;
#pragma unroll
        for (int jj = 0; jj < 8; ++jj) {
          uint32_t r[4];
          LdmatrixX4Addr(r, k_addr + jj * 32);
          uint32_t a[4];
          Int8x4ToHalf2Adjacent(r[0], a[0], a[2]);
          Int8x4ToHalf2Adjacent(r[1], a[1], a[3]);
          MmaF16(score[m], a, qf[2 * jj][0], qf[2 * jj][1]);
          Int8x4ToHalf2Adjacent(r[2], a[0], a[2]);
          Int8x4ToHalf2Adjacent(r[3], a[1], a[3]);
          MmaF16(score[m], a, qf[2 * jj + 1][0], qf[2 * jj + 1][1]);
        }
      }

      float stage_max[2] = {-FLT_MAX, -FLT_MAX};
      uint32_t valid_bits = 0u;
#pragma unroll
      for (int m = 0; m < 4; ++m) {
        const int r0 = m * 16 + gid;
        const int r1 = r0 + 8;
        const bool v0 = (cur_mask[r0 >> 2] & (1u << (8 * (r0 & 3) + warp))) != 0u &&
                        sRows[cur_buf * kUnionTile + r0] != -1;
        const bool v1 = (cur_mask[r1 >> 2] & (1u << (8 * (r1 & 3) + warp))) != 0u &&
                        sRows[cur_buf * kUnionTile + r1] != -1;
        if (v0) valid_bits |= (1u << (2 * m));
        if (v1) valid_bits |= (1u << (2 * m + 1));
        score[m][0] = v0 ? (score[m][0] * scale) : -FLT_MAX;
        score[m][1] = v0 ? (score[m][1] * scale) : -FLT_MAX;
        score[m][2] = v1 ? (score[m][2] * scale) : -FLT_MAX;
        score[m][3] = v1 ? (score[m][3] * scale) : -FLT_MAX;
        stage_max[0] = fmaxf(stage_max[0], fmaxf(score[m][0], score[m][2]));
        stage_max[1] = fmaxf(stage_max[1], fmaxf(score[m][1], score[m][3]));
      }
#pragma unroll
      for (int h = 0; h < 2; ++h) {
#pragma unroll
        for (int o = 4; o <= 16; o <<= 1) {
          stage_max[h] = fmaxf(stage_max[h], __shfl_xor_sync(0xffffffffu, stage_max[h], o));
        }
        const float new_max = fmaxf(run_max[h], stage_max[h]);
        alpha[h] = FastExp2((run_max[h] - new_max) * kLog2e);
        if (check_tail_depth && run_max[h] > -FLT_MAX) {
          lowest_depth = fminf(lowest_depth, run_max[h] - new_max);
        }
        run_max[h] = new_max;
      }

      float ts[2] = {0.0f, 0.0f};
#pragma unroll
      for (int m = 0; m < 4; ++m) {
        const bool v0 = (valid_bits & (1u << (2 * m))) != 0u;
        const bool v1 = (valid_bits & (1u << (2 * m + 1))) != 0u;
        const float d0 = score[m][0] - run_max[0];
        const float d1 = score[m][1] - run_max[1];
        const float d2 = score[m][2] - run_max[0];
        const float d3 = score[m][3] - run_max[1];
        const float p0 = v0 ? FastExp2(d0 * kLog2e) : 0.0f;
        const float p1 = v0 ? FastExp2(d1 * kLog2e) : 0.0f;
        const float p2 = v1 ? FastExp2(d2 * kLog2e) : 0.0f;
        const float p3 = v1 ? FastExp2(d3 * kLog2e) : 0.0f;
        ts[0] += p0 + p2;
        ts[1] += p1 + p3;
        if (check_tail_depth) {
          lowest_depth = fminf(lowest_depth, fminf(fminf(v0 ? d0 : 0.0f, v0 ? d1 : 0.0f),
                                                   fminf(v1 ? d2 : 0.0f, v1 ? d3 : 0.0f)));
        }
        const __half2 h01 = __floats2half2_rn(p0 * kInt8ProbScale, p1 * kInt8ProbScale);
        const __half2 h23 = __floats2half2_rn(p2 * kInt8ProbScale, p3 * kInt8ProbScale);
        const uint32_t pk0 = *reinterpret_cast<const uint32_t*>(&h01);
        const uint32_t pk1 = *reinterpret_cast<const uint32_t*>(&h23);
        pf[m][0] = __byte_perm(__shfl_sync(0xffffffffu, pk0, p_src), __shfl_sync(0xffffffffu, pk0, p_src + 4), p_sel);
        pf[m][1] = __byte_perm(__shfl_sync(0xffffffffu, pk1, p_src), __shfl_sync(0xffffffffu, pk1, p_src + 4), p_sel);
      }
      run_sum[0] = run_sum[0] * alpha[0] + ts[0];
      run_sum[1] = run_sum[1] * alpha[1] + ts[1];
    }

    CpAsyncWait<0>();  // sV8 is ready; all warps finished reading sK8; next_buf's sRows/sMask are written
    __syncthreads();
    if (start + kUnionTile < end) {
      issue_k_stage(next_buf);
      CpAsyncCommit();
      ahead = fetch_stage(start + 2 * kUnionTile);
    }
    cur_buf = next_buf;

    if (!mine) continue;

    if (__any_sync(0xffffffffu, alpha[0] != 1.0f || alpha[1] != 1.0f)) {
#pragma unroll
      for (int n = 0; n < 16; ++n) {
        acc_o[n][0] *= alpha[0];
        acc_o[n][1] *= alpha[1];
        acc_o[n][2] *= alpha[0];
        acc_o[n][3] *= alpha[1];
      }
    }

#pragma unroll
    for (int nn = 0; nn < 8; ++nn) {
#pragma unroll
      for (int m = 0; m < 4; ++m) {
        uint32_t r[4];
        const uint32_t v_addr =
            v_smem_base + static_cast<uint32_t>(m * 16 * kInt8RowStride + nn * 32) + kv_lane_row_off;
        LdmatrixX4TransAddr(r, v_addr);
        uint32_t ae[4];
        uint32_t ao[4];
        Int8x4ToHalf2EvenOdd(r[0], ae[0], ao[0]);
        Int8x4ToHalf2EvenOdd(r[1], ae[2], ao[2]);
        Int8x4ToHalf2EvenOdd(r[2], ae[1], ao[1]);
        Int8x4ToHalf2EvenOdd(r[3], ae[3], ao[3]);
        MmaF16(acc_o[2 * nn], ae, pf[m][0], pf[m][1]);
        MmaF16(acc_o[2 * nn + 1], ao, pf[m][0], pf[m][1]);
      }
    }
  }
  CpAsyncWait<0>();

  if (check_tail_depth && __syncthreads_or(lowest_depth < -kInt8TcTailDepth)) {
    if (q_live) {
      const int count = valid_length ? max(0, min(selected_counts[row], max_selected)) : 0;
      const int64_t group_off = (static_cast<int64_t>(row) * num_heads + kv_head * kUnionHeads) * kHeadDim;
      AttendRowFp32SingleWarp(
          query_group, key_base, value_base, key_scale + kv_head * kHeadDim, value_scale + kv_head * kHeadDim,
          selected_indices + static_cast<int64_t>(row) * max_selected, count, total, query_position, scale,
          output + group_off, lane, query_fp16, page_table, capacity, fb_key_base, fb_val_base,
          output_gate != nullptr ? output_gate + group_off : nullptr, q_prep, rotary_pos);
    }
    return;
  }

  if (!q_live) return;

  float inv[2];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    float l = run_sum[h];
#pragma unroll
    for (int o = 4; o <= 16; o <<= 1) {
      l += __shfl_xor_sync(0xffffffffu, l, o);
    }
    inv[h] = l > 0.0f ? (kInt8ProbInverseScale / l) : 0.0f;
  }

  const float* kv_vs = value_scale + kv_head * kHeadDim;
  const int64_t row_head0 = (static_cast<int64_t>(row) * num_heads + kv_head * kUnionHeads + 2 * lid) * kHeadDim;
  const int64_t row_head1 = row_head0 + kHeadDim;

#pragma unroll
  for (int nn = 0; nn < 8; ++nn) {
    const int d0 = nn * 32 + 2 * gid;
    const int d1 = d0 + 16;
    const float2 vs0 = *reinterpret_cast<const float2*>(kv_vs + d0);
    const float2 vs1 = *reinterpret_cast<const float2*>(kv_vs + d1);

    float o0e = acc_o[2 * nn][0] * inv[0] * vs0.x;
    float o0o = acc_o[2 * nn + 1][0] * inv[0] * vs0.y;
    float o1e = acc_o[2 * nn][1] * inv[1] * vs0.x;
    float o1o = acc_o[2 * nn + 1][1] * inv[1] * vs0.y;
    float o2e = acc_o[2 * nn][2] * inv[0] * vs1.x;
    float o2o = acc_o[2 * nn + 1][2] * inv[0] * vs1.y;
    float o3e = acc_o[2 * nn][3] * inv[1] * vs1.x;
    float o3o = acc_o[2 * nn + 1][3] * inv[1] * vs1.y;

    if (output_gate != nullptr) {
      const float2 g0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(output_gate + row_head0 + d0));
      const float2 g1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(output_gate + row_head1 + d0));
      const float2 g2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(output_gate + row_head0 + d1));
      const float2 g3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(output_gate + row_head1 + d1));
      o0e *= SigmoidGate(g0.x);
      o0o *= SigmoidGate(g0.y);
      o1e *= SigmoidGate(g1.x);
      o1o *= SigmoidGate(g1.y);
      o2e *= SigmoidGate(g2.x);
      o2o *= SigmoidGate(g2.y);
      o3e *= SigmoidGate(g3.x);
      o3o *= SigmoidGate(g3.y);
    }

    *reinterpret_cast<__nv_bfloat162*>(output + row_head0 + d0) = __floats2bfloat162_rn(o0e, o0o);
    *reinterpret_cast<__nv_bfloat162*>(output + row_head1 + d0) = __floats2bfloat162_rn(o1e, o1o);
    *reinterpret_cast<__nv_bfloat162*>(output + row_head0 + d1) = __floats2bfloat162_rn(o2e, o2o);
    *reinterpret_cast<__nv_bfloat162*>(output + row_head1 + d1) = __floats2bfloat162_rn(o3e, o3o);
  }
#else
  (void)query;
  (void)key;
  (void)value;
  (void)selected_indices;
  (void)selected_counts;
  (void)seqlens_k;
  (void)output;
  (void)tiles;
  (void)tiles_per_batch;
  (void)sequence_length;
  (void)num_heads;
  (void)kv_num_heads;
  (void)capacity;
  (void)max_selected;
  (void)scale;
  (void)key_scale;
  (void)value_scale;
  (void)query_fp16;
  (void)page_table;
  (void)kv_stride_capacity;
  (void)fallback_key;
  (void)fallback_value;
  (void)output_gate;
  (void)q_prep;
#endif
}

}  // namespace dsa_prefill
}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
