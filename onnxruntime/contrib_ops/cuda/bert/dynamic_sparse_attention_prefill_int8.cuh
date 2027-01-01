// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
//
// INT8-cache variant of the tensor-core prefill kernel of DynamicSparseAttention (selected_only, main KV source,
// bfloat16 or float16 query, bfloat16 output, head_size 256). One CTA handles one (query row, KV head); the heads of
// the GQA group form the M dimension of an m16n8k16 MMA (padded to 16).
//
// The same body also serves decode (kSplitK = true): the grid gets a third dimension, each CTA consumes a contiguous
// range of the row's 64-candidate tiles and writes an un-normalized partial result (running maximum in the natural
// logarithm domain, running sum, value-scaled accumulator) in the layout of the grouped decode kernel, which the
// existing merge kernel combines. This replaces the CUDA-core grouped decode kernel, whose per-candidate dot product,
// warp reduction and exponentials made it issue-bound, with the tensor-core pipeline below.
//
// The scales of the INT8 cache are per (kv head, channel) constants, so they leave the tile loop:
//   * the key scale is folded into the query once per CTA: Q' = Q * key_scale (rounded once to fp16), S = Q' K_int8.
//     Rounding Q' moves the logit of any candidate by at most scale * 128 * sum_d |Q'_d - fp16(Q'_d)| (|K| <= 128).
//     The CTA evaluates this bound for every query head and evaluates its heads in fp32 instead (AttendRowFp32) when
//     it exceeds kInt8TcQueryErrorBudget, so that a query whose large terms cancel cannot amplify the rounding; the
//     same happens when Q' does not fit fp16 or is not finite. The bound includes the flush of products below 2^-25,
//     and the dispatcher selects this kernel only for scale <= kInt8TcMaxScale, which keeps the bound far below the
//     budget for ordinary data;
//   * the value scale is applied to the output once per CTA: O = (P V_int8) * value_scale. A probability below 2^-29
//     (more than kInt8TcTailDepth nats below the running maximum) leaves the normal range of the fp16 probability tile
//     and loses precision (below 2^-40 it flushes to zero), which a large value scale could amplify. A CTA with a
//     channel |value_scale| > kInt8TcMaxValueScale therefore tracks how far below the running maximum its valid
//     candidates are and, only if one of them is deeper than kInt8TcTailDepth, discards the tile loop and evaluates
//     its heads in fp32 as well. A value scale at or below kInt8TcMaxValueScale never takes this path. Above it, a CTA
//     takes it when one of its heads has a candidate kInt8TcTailDepth nats below its running maximum, about 7 standard
//     deviations of Gaussian logits over 2048 candidates: a fraction of the CTAs when the standard deviation is about
//     3 nats, practically none for 1 nat. The documentation lists measurements. A new running maximum that is more
//     than kInt8TcTailDepth nats above the previous one counts the same way. Only a much larger jump (about 87 nats,
//     where the rescale factor drops below 2^-126) makes ex2.approx.ftz flush the rescale of the accumulator to zero
//     and erase the earlier tiles' contribution, but the existing kInt8TcTailDepth threshold is reused as a
//     conservative trigger for the fp32 fallback, so that the rescale never has to be tracked at finer granularity.
// The gathered int8 rows stay int8 in shared memory (cp.async, double buffered, one tile ahead). A fragment read with
// ldmatrix is converted to fp16 exactly in registers (1024 + (byte ^ 0x80) - 1152, "magic number" conversion) and
// consumed by fp16 MMAs with fp32 accumulation, so the per-tile dequantization pass, its shared memory round trip and
// its barriers of the BF16-dequantizing kernel disappear. The scores stay in registers; the only cross-warp exchanges
// per tile are the row maxima and the fp16 probability tile, which holds kInt8ProbScale * p so that the tail of the
// softmax stays out of the fp16 subnormal range.
//
// Scores and the running maximum are kept in the natural logarithm domain and only the difference to the new maximum
// is scaled by log2(e) for ex2: the difference of two nearby large logits is then exact, which the product with log2(e)
// would round away. Decode (kSplitK) splits the probability tile into an fp16 high part and an fp16 residual (about
// 22 significant bits together), because the signed sum of large value codes can cancel to a value far below the 2^-11
// rounding of a single fp16 probability; both parts multiply the same converted V fragments. The prefill variant keeps
// the single fp16 tile (as does the BF16-dequantizing kernel, whose bfloat16 tile is coarser still).
//
// The channel (reduction) dimension of S = Q' K^T is permuted so that one 4-byte ldmatrix element of a K row supplies
// both B registers of an MMA k step: slot 2t+e <-> channel 16j + 4t + e and slot 2t+8+e <-> channel 16j + 4t + 2 + e,
// with the same permutation applied to the A fragments of Q'. Likewise ldmatrix.trans on the V tile delivers channels
// 2n and 2n + 1 of two consecutive candidates, i.e. the B registers of two n tiles whose columns are the even / odd
// channels.

#pragma once

#include "core/providers/cuda/cu_inc/programmatic_launch.cuh"
#include "contrib_ops/cuda/bert/dynamic_sparse_attention_prefill.cuh"

#include <cuda_fp16.h>

namespace onnxruntime {
namespace contrib {
namespace cuda {
namespace dsa_prefill {

constexpr int kInt8RowStride = kHeadDim + 16;  // bytes; 272 = 17 x 16 keeps ldmatrix conflict free
constexpr int kInt8TileBytes = kTile * kInt8RowStride;
constexpr int kInt8QStride = kHeadDim + 8;  // fp16 elements of the staged query rows
constexpr int kInt8PStride = kTile + 8;     // fp16 elements
constexpr int kIdxStages = 3;

// The fp16 probability tile holds kInt8ProbScale * p for p in [0, 1]. Without the factor a candidate whose probability
// is below 2^-25 rounds to zero although a large value scale can make its contribution matter; with it the flush point
// drops to 2^-40 and the tile stays below the fp16 maximum. The PV accumulator carries the factor until the epilogue
// removes it; the softmax denominator is accumulated in fp32 without it. A probability below 2^-29 is a subnormal
// fp16 value of the tile (kInt8TcTailDepth nats below the running maximum). When some channel has
// |value_scale| > kInt8TcMaxValueScale (so that |p * V * value_scale| for p <= 2^-40 can exceed 2^-17) and a valid
// candidate is that deep, or a running maximum rises by that much, the CTA takes AttendRowFp32 instead.
constexpr float kInt8ProbScale = 32768.0f;  // 2^15
constexpr float kInt8ProbInverseScale = 1.0f / kInt8ProbScale;
constexpr float kInt8TcMaxValueScale = 65536.0f;  // 2^16
constexpr float kInt8TcTailDepth = 20.0f;         // nats; 2^-29 is 20.1

// Largest softmax scale served by the kernel below (the op validates it as finite and non-negative). The error
// bound on Q * key_scale rounded to fp16 grows linearly with it, so a larger scale would send ordinary data to the
// fp32 fallback; the dispatcher uses the BF16-dequantizing prefill (the generic kernels for float16 queries, which it
// would round) / CUDA-core decode kernels for it instead.
constexpr float kInt8TcMaxScale = 1.0f;

// Largest bound on the change of a logit caused by rounding Q * key_scale to fp16 that the tensor-core path accepts:
// scale * 128 * sum_d |Q'_d - fp16(Q'_d)| of the query head (see the top). For a normal-range Q' the bound is at most
// 2^-4 * scale * sum_d |Q'_d|, an eighth of what rounding the cache to INT8 can move the same logit, so ordinary
// queries stay far below the budget, while a query whose large terms cancel to a small logit (the INT8 error of an
// exactly representable cache is zero there) exceeds it by orders of magnitude and is evaluated in fp32. The bound is
// about 0.015 for unit-RMS queries scaled by the q-norm weights and the key scales of the Qwen3.8-Flash-Next DSA
// layers (docs/contrib_ops/cuda/dynamic_sparse_attention.md lists how it grows with the query magnitude).
constexpr float kInt8TcQueryErrorBudget = 0.125f;

// sK8[2] + sV8[2] (sQ aliases sK8[0] before the tile loop) + candidate indices + row maxima / sums + probabilities.
constexpr size_t kInt8PBytes = kMaxGroup * kInt8PStride * sizeof(__half);
constexpr size_t kInt8SharedBytes = 4 * static_cast<size_t>(kInt8TileBytes) + kIdxStages * kTile * sizeof(int32_t) +
                                    kMaxGroup * 4 * sizeof(float) + kInt8PBytes;
// The split-K (decode) variant adds the tile of fp16 probability residuals.
constexpr size_t kInt8SplitKSharedBytes = kInt8SharedBytes + kInt8PBytes;
// Two-buffer variant (sK8[1] + sV8[1]) for GPUs with 100 KB shared memory per SM (SM 8.6 / 8.9 / 12.0 / 12.1) so two
// CTAs can reside per SM concurrently while overlapping V[tile] copy with Q*K^T and K[tile+1] copy with P*V.
constexpr size_t kInt8TwoBufferSharedBytes = 2 * static_cast<size_t>(kInt8TileBytes) +
                                             kIdxStages * kTile * sizeof(int32_t) + kMaxGroup * 4 * sizeof(float) +
                                             kInt8PBytes;
constexpr size_t kInt8SplitKTwoBufferSharedBytes = kInt8TwoBufferSharedBytes + kInt8PBytes;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void CpAsync16Zfill(uint32_t smem_dst, const void* gmem_src, bool valid) {
  const int src_size = valid ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(smem_dst), "l"(gmem_src), "r"(src_size));
}

__device__ __forceinline__ void LdmatrixX4Addr(uint32_t (&r)[4], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr));
}

__device__ __forceinline__ void LdmatrixX4TransAddr(uint32_t (&r)[4], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr));
}

__device__ __forceinline__ void MmaF16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ float FastExp2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
  return y;
}

// Two bytes b0, b1 (offset binary u = b ^ 0x80 in [0, 255]) placed in the mantissa of fp16 1024: 1024 + u; subtracting
// 1152 gives the signed value exactly.
__device__ __forceinline__ uint32_t Half2MinusBias(uint32_t x) {
  uint32_t r;
  asm("sub.rn.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(x), "r"(0x64806480u));
  return r;
}

// bytes (0, 1) -> lo, bytes (2, 3) -> hi (two fp16 each).
__device__ __forceinline__ void Int8x4ToHalf2Adjacent(uint32_t w, uint32_t& lo, uint32_t& hi) {
  const uint32_t x = w ^ 0x80808080u;
  uint32_t a;
  uint32_t b;
  asm("prmt.b32 %0, %1, %2, 0x5140;\n" : "=r"(a) : "r"(x), "r"(0x64646464u));
  asm("prmt.b32 %0, %1, %2, 0x5342;\n" : "=r"(b) : "r"(x), "r"(0x64646464u));
  lo = Half2MinusBias(a);
  hi = Half2MinusBias(b);
}

// bytes (0, 2) -> even, bytes (1, 3) -> odd (two fp16 each).
__device__ __forceinline__ void Int8x4ToHalf2Strided(uint32_t w, uint32_t& even, uint32_t& odd) {
  const uint32_t x = w ^ 0x80808080u;
  uint32_t a;
  uint32_t b;
  asm("prmt.b32 %0, %1, %2, 0x5240;\n" : "=r"(a) : "r"(x), "r"(0x64646464u));
  asm("prmt.b32 %0, %1, %2, 0x5341;\n" : "=r"(b) : "r"(x), "r"(0x64646464u));
  even = Half2MinusBias(a);
  odd = Half2MinusBias(b);
}

// FP32 evaluation of the query heads of one (row, KV head), one warp per head and eight channels per lane, for CTAs
// the tensor-core path cannot serve accurately: Q * key_scale leaves the FP16 range or its rounding error bound exceeds
// kInt8TcQueryErrorBudget (clipping or rounding would break the cancellation between large terms), or a value_scale
// above kInt8TcMaxValueScale meets a probability below the normal range of the FP16 probability tile (the tile flushes
// below 2^-40 and a large value scale can amplify that). `query` and `output` point at the first head of
// the group; `key_scale` and `value_scale` at the KV head. The candidates [begin, end) of `row_indices` are consumed:
// all of them for prefill, the range of the CTA for a decode split. With kSplitK the un-normalized partial (running
// maximum in the natural logarithm domain, running sum, value-scaled accumulator) of block
// partial_block + head * split_count goes to partial_*, as the main path does; otherwise the normalized result goes to
// output. Every candidate is read from global memory once per head and handled serially, so this path is one to two
// orders of magnitude slower than the tensor-core one.
template <bool kSplitK>
__device__ __noinline__ void AttendRowFp32(const __nv_bfloat16* __restrict__ query, const int8_t* __restrict__ key,
                                           const int8_t* __restrict__ value, const float* __restrict__ key_scale,
                                           const float* __restrict__ value_scale,
                                           const int32_t* __restrict__ row_indices, int begin, int end, int total,
                                           int query_position, float scale, int group,
                                           __nv_bfloat16* __restrict__ output, float* __restrict__ partial_max,
                                           float* __restrict__ partial_sum, float* __restrict__ partial_output,
                                           int partial_block, int split_count, int warp, int lane,
                                           bool query_fp16 = false,
                                           const int32_t* __restrict__ page_table = nullptr,
                                           int main_capacity = 0,
                                           const int8_t* __restrict__ fallback_key = nullptr,
                                           const int8_t* __restrict__ fallback_value = nullptr,
                                           const __nv_bfloat16* __restrict__ output_gate = nullptr,
                                           InlineQPrepParams q_prep = {},
                                           int rotary_pos = -1) {
  float ks[8];
  float vs[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    ks[j] = key_scale[lane + j * 32];
    vs[j] = value_scale[lane + j * 32];
  }
  const __half* query_h = reinterpret_cast<const __half*>(query);
  for (int h = warp; h < group; h += kThreads / 32) {
    float q[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int64_t q_idx = static_cast<int64_t>(h) * kHeadDim + lane + j * 32;
      q[j] = query_fp16 ? __half2float(query_h[q_idx]) : __bfloat162float(query[q_idx]);
    }
    if constexpr (!kSplitK) {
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
        const int half_j = half_rot >> 5;  // rotary_dim in {64, 128, 256} -> half_j in {1, 2, 4}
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
    }
    float numerator[8] = {};
    float maximum = -FLT_MAX;
    float denominator = 0.0f;
    for (int i = begin; i < end; ++i) {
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
      // Shift by 2^80 before expf when diff < -80 so tiny probabilities that value_scale brings back into range
      // do not underflow fp32 before multiplying by vs[j].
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
    if constexpr (kSplitK) {
      const int block = partial_block + h * split_count;
      if (lane == 0) {
        partial_max[block] = maximum;
        partial_sum[block] = denominator;
      }
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int d = lane + j * 32;
        partial_output[static_cast<int64_t>(block) * kHeadDim + d] = numerator[j];
      }
    } else {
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
}
#endif

// grid = (batch * sequence_length, kv_num_heads) or, with kSplitK, (batch * sequence_length, kv_num_heads,
// split_count); block = kThreads, dynamic smem = kInt8SharedBytes (kInt8SplitKSharedBytes with kSplitK).
// query: [rows, num_heads, 256] (already normalized / rotated); key, value: int8 [batch, kv_heads, capacity, 256];
// key_scale, value_scale: float [kv_heads, 256]. The normalized result goes to output; with kSplitK the partials
// go to partial_max / partial_sum [rows * num_heads * split_count] and partial_output [.., 256] instead, indexed
// (row * num_heads + head) * split_count + split (output is unused; partial_output must be 16-byte aligned).
template <bool kSplitK, bool kTwoBufferSmem = false>
__global__ void __launch_bounds__(kThreads, 3) DynamicSparseAttentionInt8TcKernel(
    const __nv_bfloat16* __restrict__ query,
    const int8_t* __restrict__ key,
    const int8_t* __restrict__ value,
    const int32_t* __restrict__ selected_indices,
    const int32_t* __restrict__ selected_counts,
    const int32_t* __restrict__ seqlens_k,
    __nv_bfloat16* __restrict__ output,
    float* __restrict__ partial_max,
    float* __restrict__ partial_sum,
    float* __restrict__ partial_output,
    int split_count,
    int sequence_length,
    int num_heads,
    int kv_num_heads,
    int capacity,
    int max_selected,
    float scale,
    const float* __restrict__ key_scale,
    const float* __restrict__ value_scale,
    bool query_fp16 = false,
    const int32_t* __restrict__ page_table = nullptr,
    int kv_stride_capacity = 0,
    const int8_t* __restrict__ fallback_key = nullptr,
    const int8_t* __restrict__ fallback_value = nullptr,
    const __nv_bfloat16* __restrict__ output_gate = nullptr,
    InlineQPrepParams q_prep = {},
    const int64_t* __restrict__ active_rows = nullptr,
    const int32_t* __restrict__ union_tile_counts = nullptr,
    int union_tile_stride_ints = 0,
    int union_tiles_per_batch = 0,
    const int32_t* __restrict__ row_offsets = nullptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  // The merge of the splits is launched behind this kernel and waits for it.
  if constexpr (kSplitK) onnxruntime::cuda::GridLaunchDependents();
  extern __shared__ __align__(16) unsigned char smem_raw[];
  constexpr int kKVStages = kTwoBufferSmem ? 1 : 2;
  unsigned char* sK8 = smem_raw;
  unsigned char* sV8 = smem_raw + kKVStages * kInt8TileBytes;
  int32_t* sIdx = reinterpret_cast<int32_t*>(smem_raw + 2 * kKVStages * kInt8TileBytes);
  float* sM = reinterpret_cast<float*>(sIdx + kIdxStages * kTile);
  __half* sP = reinterpret_cast<__half*>(sM + kMaxGroup * 4);
  // The staged query uses a tile buffer that is still empty: with kSplitK the first keys may already be on their way to
  // the first one, and the second one holds the values of tile 0 (two buffers) or the keys of tile 1, which come later.
  __half* sQ = reinterpret_cast<__half*>(smem_raw + (kSplitK ? kInt8TileBytes : 0));
  // kSplitK only: fp16 residual of the probability tile, right behind sP (see kInt8SplitKSharedBytes).
  [[maybe_unused]] __half* sPResidual = sP + kMaxGroup * kInt8PStride;

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int r0 = lane >> 2;  // MMA row of the C / A fragments (and row + 8)
  const int t = lane & 3;
  const int row = blockIdx.x;
  if constexpr (kSplitK) {
    if (row >= ActiveRows(active_rows, static_cast<int>(gridDim.x))) {
      // Publish empty partials without reading inactive inputs.
      const int group = num_heads / kv_num_heads;
      if (tid < group) {
        const int partial_block =
            (row * num_heads + static_cast<int>(blockIdx.y) * group + tid) * split_count + static_cast<int>(blockIdx.z);
        partial_max[partial_block] = -FLT_MAX;
        partial_sum[partial_block] = 0.0f;
      }
      return;
    }
  }
  const int kv_head = blockIdx.y;
  int batch = row / sequence_length;
  int s = row - batch * sequence_length;
  if constexpr (kSplitK) {
    if (row_offsets != nullptr) LocateRow(row_offsets, static_cast<int>(gridDim.x) / sequence_length, row, batch, s, sequence_length);
  }
  if constexpr (!kSplitK) {
    if (union_tile_counts != nullptr) {
      const int tile_idx = batch * union_tiles_per_batch + (s >> 3);
      if (union_tile_counts[static_cast<size_t>(tile_idx) * union_tile_stride_ints] != -1) {
        return;
      }
    }
  }
  const int group = num_heads / kv_num_heads;

  const int64_t total_length = static_cast<int64_t>(seqlens_k[batch]) + 1;
  const bool valid_length = total_length >= sequence_length && total_length <= capacity;
  const int query_position = valid_length ? static_cast<int>(total_length) - sequence_length + s : -1;
  const int total = valid_length ? static_cast<int>(total_length) : 0;
  const int count = valid_length ? max(0, min(selected_counts[row], max_selected)) : 0;
  const int32_t* row_indices = selected_indices + static_cast<int64_t>(row) * max_selected;
  const int stride_cap = kv_stride_capacity > 0 ? kv_stride_capacity : capacity;
  const int64_t kv_head_offset = (static_cast<int64_t>(batch) * kv_num_heads + kv_head) * stride_cap * kHeadDim;
  const int8_t* key_base = key + kv_head_offset;
  const int8_t* value_base = value + kv_head_offset;
  const int64_t fallback_kv_head_offset = (static_cast<int64_t>(batch) * kv_num_heads + kv_head) * capacity * kHeadDim;
  const int8_t* fallback_key_base = fallback_key != nullptr ? fallback_key + fallback_kv_head_offset : nullptr;
  const int8_t* fallback_value_base = fallback_value != nullptr ? fallback_value + fallback_kv_head_offset : nullptr;

  // The 64-candidate tiles this CTA consumes: all of the row's for prefill, a contiguous range for a decode split.
  // A split without tiles only publishes an empty partial (maximum -FLT_MAX, sum 0), which the merge skips.
  int tile_begin = 0;
  int tiles = (count + kTile - 1) / kTile;
  if constexpr (kSplitK) {
    const int split = static_cast<int>(blockIdx.z);
    const int tiles_per_split = (tiles + split_count - 1) / split_count;
    const int first = min(tiles, split * tiles_per_split);
    tiles = min(tiles, first + tiles_per_split) - first;
    tile_begin = first;
    if (tiles == 0) {
      if (tid < group) {
        const int partial_block = (row * num_heads + kv_head * group + tid) * split_count + split;
        partial_max[partial_block] = -FLT_MAX;
        partial_sum[partial_block] = 0.0f;
      }
      return;
    }
  }

  // Encodings in sIdx: >= 0 physical hot-cache row; -1 invalid/masked; <= -2 overflow fallback row (-2 - raw).
  auto resolve_index = [&](int raw) -> int {
    if (raw < 0 || raw >= total || raw > query_position || raw >= capacity) return -1;
    if (page_table == nullptr) return raw;
    const int sl = page_table[raw >> 2];
    if (sl >= 0) return (sl << 2) | (raw & 3);
    return (fallback_key_base != nullptr && fallback_value_base != nullptr) ? (-2 - raw) : -1;
  };

  // The first tiles' indices, one tile per two warps.
  const int first_candidate = tile_begin * kTile;
  const auto load_first_indices = [&]() {
    if ((tid >> 6) < tiles) {
      const int tile = tid >> 6;
      const int candidate = first_candidate + tile * kTile + (tid & 63);
      sIdx[tile * kTile + (tid & 63)] = candidate < count ? resolve_index(row_indices[candidate]) : -1;
    }
    __syncthreads();
  };

  const uint32_t k_smem_base = static_cast<uint32_t>(__cvta_generic_to_shared(sK8));
  const uint32_t v_smem_base = static_cast<uint32_t>(__cvta_generic_to_shared(sV8));
  const uint32_t p_smem_base = static_cast<uint32_t>(__cvta_generic_to_shared(sP));
  [[maybe_unused]] const uint32_t p_residual_smem_base = p_smem_base + static_cast<uint32_t>(kInt8PBytes);
  const int load_chunk = tid & 15;

  // 16 B per lane: 16 lanes per candidate row, 8 rows per pass, 8 passes per tile (K and V).
  auto issue_k_tile = [&](int stage, int idx_buf) {
#pragma unroll
    for (int i = 0; i < kTile / 8; ++i) {
      const int cand = i * 8 + (tid >> 4);
      const int index = sIdx[idx_buf * kTile + cand];
      const bool is_fb = index <= -2;
      const bool valid = index >= 0 || is_fb;
      const int row_idx = is_fb ? (-2 - index) : (index >= 0 ? index : 0);
      const int8_t* k_src = is_fb ? fallback_key_base : key_base;
      const int64_t source = static_cast<int64_t>(row_idx) * kHeadDim + load_chunk * 16;
      const uint32_t offset = static_cast<uint32_t>(stage * kInt8TileBytes + cand * kInt8RowStride + load_chunk * 16);
      CpAsync16Zfill(k_smem_base + offset, k_src + source, valid);
    }
  };
  auto issue_v_tile = [&](int stage, int idx_buf) {
#pragma unroll
    for (int i = 0; i < kTile / 8; ++i) {
      const int cand = i * 8 + (tid >> 4);
      const int index = sIdx[idx_buf * kTile + cand];
      const bool is_fb = index <= -2;
      const bool valid = index >= 0 || is_fb;
      const int row_idx = is_fb ? (-2 - index) : (index >= 0 ? index : 0);
      const int8_t* v_src = is_fb ? fallback_value_base : value_base;
      const int64_t source = static_cast<int64_t>(row_idx) * kHeadDim + load_chunk * 16;
      const uint32_t offset = static_cast<uint32_t>(stage * kInt8TileBytes + cand * kInt8RowStride + load_chunk * 16);
      CpAsync16Zfill(v_smem_base + offset, v_src + source, valid);
    }
  };
  auto issue_tile = [&](int stage, int idx_buf) {
#pragma unroll
    for (int i = 0; i < kTile / 8; ++i) {
      const int cand = i * 8 + (tid >> 4);
      const int index = sIdx[idx_buf * kTile + cand];
      const bool is_fb = index <= -2;
      const bool valid = index >= 0 || is_fb;
      const int row_idx = is_fb ? (-2 - index) : (index >= 0 ? index : 0);
      const int8_t* k_src = is_fb ? fallback_key_base : key_base;
      const int8_t* v_src = is_fb ? fallback_value_base : value_base;
      const int64_t source = static_cast<int64_t>(row_idx) * kHeadDim + load_chunk * 16;
      const uint32_t offset = static_cast<uint32_t>(stage * kInt8TileBytes + cand * kInt8RowStride + load_chunk * 16);
      CpAsync16Zfill(k_smem_base + offset, k_src + source, valid);
      CpAsync16Zfill(v_smem_base + offset, v_src + source, valid);
    }
  };

  const auto request_first_tile = [&]() {
    if constexpr (kTwoBufferSmem) {
      issue_k_tile(0, 0);
    } else {
      issue_tile(0, 0);
    }
    CpAsyncCommit();
  };
  bool first_tile_requested = false;
  if constexpr (kSplitK) {
    // This kernel may start while the ones that prepare the query and append the rows of this step to the cache still
    // run. The selection and the older rows are complete, so everything up to the first tile can be on its way when
    // they end, unless that tile has a row of this step.
    load_first_indices();
    const bool reads_new_row = page_table != nullptr || (tid < kTile && sIdx[tid] >= total - sequence_length);
    first_tile_requested = !__syncthreads_or(reads_new_row);
    if (first_tile_requested) request_first_tile();
    onnxruntime::cuda::GridWait();
  }

  // Q' = Q * key_scale as fp16; the padding rows are zero so their (ignored) scores stay finite. The whole CTA is
  // evaluated in fp32 by AttendRowFp32 instead when Q' of a head does not fit fp16 (including inf / NaN), when the bound
  // scale * 128 * sum_d |Q'_d - fp16(Q'_d)| on the rounding error of a logit exceeds kInt8TcQueryErrorBudget for a
  // head, or when a value_scale is not finite. A finite value_scale above kInt8TcMaxValueScale only arms the check of
  // the probability depth after the tile loop.
  const __nv_bfloat16* query_group = query + (static_cast<int64_t>(row) * num_heads + kv_head * group) * kHeadDim;
  const int rotary_pos = (!kSplitK && q_prep.rotary_dim > 0)
                             ? (q_prep.position_ids != nullptr ? static_cast<int>(q_prep.position_ids[row])
                                                               : query_position)
                             : -1;
  bool needs_fp32 = false;
  bool large_value_scale = false;
  {
    const int chunk = tid & 31;
    const float4 k0 = *reinterpret_cast<const float4*>(key_scale + kv_head * kHeadDim + chunk * 8);
    const float4 k1 = *reinterpret_cast<const float4*>(key_scale + kv_head * kHeadDim + chunk * 8 + 4);
    float qn[8];
    float cs[8];
    float sn[8];
    const bool do_inline_norm = !kSplitK && q_prep.q_norm_weight != nullptr;
    const bool do_inline_rotary =
        !kSplitK && q_prep.rotary_dim > 0 && rotary_pos >= 0 && rotary_pos < q_prep.rotary_max_position;
    const int half_lanes = do_inline_rotary ? ((q_prep.rotary_dim >> 1) >> 3) : 0;
    if (do_inline_norm) {
      if (q_prep.norm_fp32) {
        const float4 w0 = *reinterpret_cast<const float4*>(
            reinterpret_cast<const float*>(q_prep.q_norm_weight) + chunk * 8);
        const float4 w1 = *reinterpret_cast<const float4*>(
            reinterpret_cast<const float*>(q_prep.q_norm_weight) + chunk * 8 + 4);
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
            reinterpret_cast<const __nv_bfloat16*>(q_prep.q_norm_weight) + chunk * 8);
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
    if (do_inline_rotary && chunk < 2 * half_lanes) {
      const int half_rot = q_prep.rotary_dim >> 1;
      const int cache_col = (chunk < half_lanes ? chunk : chunk - half_lanes) * 8;
      const int64_t cache_off = static_cast<int64_t>(rotary_pos) * half_rot + cache_col;
      if (q_prep.rotary_fp32) {
        const float4 c0 = *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(q_prep.cos_cache) + cache_off);
        const float4 c1 = *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(q_prep.cos_cache) + cache_off + 4);
        const float4 s0 = *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(q_prep.sin_cache) + cache_off);
        const float4 s1 = *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(q_prep.sin_cache) + cache_off + 4);
        cs[0] = c0.x;
        cs[1] = c0.y;
        cs[2] = c0.z;
        cs[3] = c0.w;
        cs[4] = c1.x;
        cs[5] = c1.y;
        cs[6] = c1.z;
        cs[7] = c1.w;
        sn[0] = s0.x;
        sn[1] = s0.y;
        sn[2] = s0.z;
        sn[3] = s0.w;
        sn[4] = s1.x;
        sn[5] = s1.y;
        sn[6] = s1.z;
        sn[7] = s1.w;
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
    // Sum of |Q' - fp16(Q')| over the eight channels of this lane (NaN when Q' is not finite or leaves fp16).
    float rounding_error = 0.0f;
    auto to_half2 = [&needs_fp32, &rounding_error](float x, float y) {
      needs_fp32 |= !(fabsf(x) <= 65504.0f) || !(fabsf(y) <= 65504.0f);
      const __half2 h = __floats2half2_rn(x, y);
      const float2 rounded = __half22float2(h);
      rounding_error += fabsf(x - rounded.x) + fabsf(y - rounded.y);
      return h;
    };
    const float error_scale = scale * 128.0f;
#pragma unroll
    for (int i = 0; i < kMaxGroup / 4; ++i) {
      const int r = (tid >> 5) + 4 * i;
      uint4 packed = make_uint4(0, 0, 0, 0);
      if (r < group) {
        rounding_error = 0.0f;
        const uint4 q = *reinterpret_cast<const uint4*>(query_group + static_cast<int64_t>(r) * kHeadDim + chunk * 8);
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
          const float sgn = chunk < half_lanes ? -1.0f : 1.0f;
#pragma unroll
          for (int m = 0; m < 8; ++m) {
            const float partner = __shfl_xor_sync(0xffffffffu, qv[m], half_lanes);
            if (chunk < 2 * half_lanes) {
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
        // The warp covers all 256 channels of row r (r < group is uniform across it): a butterfly sum gives the
        // bound on the logit error of head r in every lane.
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
          rounding_error += __shfl_xor_sync(0xffffffffu, rounding_error, offset);
        }
        needs_fp32 |= !(rounding_error * error_scale <= kInt8TcQueryErrorBudget);
      }
      *reinterpret_cast<uint4*>(sQ + r * kInt8QStride + chunk * 8) = packed;
    }
  }
  // The condition is uniform across the CTA, and the copies of the first tile have landed.
  auto attend_fp32 = [&]() {
    const float* kv_key_scale = key_scale + kv_head * kHeadDim;
    const float* kv_value_scale = value_scale + kv_head * kHeadDim;
    if constexpr (kSplitK) {
      const int partial_block = (row * num_heads + kv_head * group) * split_count + static_cast<int>(blockIdx.z);
      AttendRowFp32<true>(query_group, key_base, value_base, kv_key_scale, kv_value_scale, row_indices,
                          tile_begin * kTile, min(count, (tile_begin + tiles) * kTile), total, query_position, scale,
                          group, nullptr, partial_max, partial_sum, partial_output, partial_block, split_count, warp,
                          lane, query_fp16, page_table, capacity, fallback_key_base, fallback_value_base);
    } else {
      const int64_t group_off = (static_cast<int64_t>(row) * num_heads + kv_head * group) * kHeadDim;
      AttendRowFp32<false>(query_group, key_base, value_base, kv_key_scale, kv_value_scale, row_indices, 0, count,
                           total, query_position, scale, group,
                           output + group_off, nullptr,
                           nullptr, nullptr, 0, 1, warp, lane, query_fp16, page_table, capacity,
                           fallback_key_base, fallback_value_base,
                           output_gate != nullptr ? output_gate + group_off : nullptr, q_prep, rotary_pos);
    }
  };
  if (__syncthreads_or(needs_fp32)) {
    CpAsyncWait<0>();
    __syncthreads();
    attend_fp32();
    return;
  }

  // A fragments of Q' with the channel permutation described at the top: a0 / a2 hold channels 16j + 4t + {0, 1} /
  // {2, 3} of row r0, a1 / a3 the same of row r0 + 8.
  uint32_t qf[16][4];
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    const uint2 lo = *reinterpret_cast<const uint2*>(sQ + r0 * kInt8QStride + 16 * j + 4 * t);
    const uint2 hi = *reinterpret_cast<const uint2*>(sQ + (r0 + 8) * kInt8QStride + 16 * j + 4 * t);
    qf[j][0] = lo.x;
    qf[j][1] = hi.x;
    qf[j][2] = lo.y;
    qf[j][3] = hi.y;
  }
  // sQ aliases a tile buffer: this barrier also tells the CTA whether the probability depth has to be checked (see
  // below).
  const bool check_tail_depth = __syncthreads_or(large_value_scale);

  if constexpr (!kSplitK) load_first_indices();
  if (tiles > 0 && !first_tile_requested) request_first_tile();

  float acc_o[8][4];
#pragma unroll
  for (int n = 0; n < 8; ++n) {
    acc_o[n][0] = acc_o[n][1] = acc_o[n][2] = acc_o[n][3] = 0.0f;
  }
  // Softmax state of rows r0 / r0 + 8: the running maximum (natural logarithm domain) is identical in all threads of
  // the row, the running sum only covers this thread's columns (merged across threads and warps after the loop).
  float run_max0 = -FLT_MAX;
  float run_max1 = -FLT_MAX;
  float run_sum0 = 0.0f;
  float run_sum1 = 0.0f;
  // Most negative (score - running maximum) of a valid candidate seen by this thread; only tracked when a value scale
  // is large.
  float lowest_depth = 0.0f;
  constexpr float kLog2e = 1.44269504088896341f;

  // Shared memory byte addresses that do not change from tile to tile.
  const uint32_t k_lane_offset =
      static_cast<uint32_t>((warp * 16 + ((lane >> 3) & 1) * 8 + (lane & 7)) * kInt8RowStride + (lane >> 4) * 16);
  const uint32_t v_lane_offset =
      static_cast<uint32_t>((((lane >> 3) & 1) * 8 + (lane & 7)) * kInt8RowStride + (warp * 4 + (lane >> 4)) * 16);
  const uint32_t p_lane_offset = static_cast<uint32_t>(((lane & 15) * kInt8PStride + (lane >> 4) * 8) * sizeof(__half));

  int idx_cur = 0;                 // tile % 3
  int idx_next = 1 % kIdxStages;   // (tile + 1) % 3
  int idx_next2 = 2 % kIdxStages;  // (tile + 2) % 3
  for (int tile = 0; tile < tiles; ++tile) {
    CpAsyncWait<0>();  // K (and V in 4-buffer mode) of this tile have landed
    __syncthreads();   // (1) everyone's copies are visible; the previous tile's smem consumers are done

    const int stage = kTwoBufferSmem ? 0 : (tile & 1);
    if constexpr (kTwoBufferSmem) {
      issue_v_tile(0, idx_cur);
      CpAsyncCommit();
    } else {
      if (tile + 1 < tiles) {
        issue_tile(stage ^ 1, idx_next);
      }
      CpAsyncCommit();
    }
    // Raw indices of tile + 2: loaded now, resolved and stored at the end of the iteration (hides the load latency).
    int raw_next2 = -1;
    const bool stage_next2 = (tile + 2 < tiles) && tid < kTile;
    if (stage_next2) {
      const int candidate = first_candidate + (tile + 2) * kTile + tid;
      raw_next2 = candidate < count ? row_indices[candidate] : -1;
    }

    // S = Q' K^T for this warp's 16 candidates (two n tiles of 8).
    float acc_s[2][4];
#pragma unroll
    for (int n = 0; n < 2; ++n) {
      acc_s[n][0] = acc_s[n][1] = acc_s[n][2] = acc_s[n][3] = 0.0f;
    }
    {
      const uint32_t k_addr = k_smem_base + stage * kInt8TileBytes + k_lane_offset;
#pragma unroll
      for (int jj = 0; jj < 8; ++jj) {
        uint32_t r[4];
        LdmatrixX4Addr(r, k_addr + jj * 32);
        uint32_t b0;
        uint32_t b1;
        Int8x4ToHalf2Adjacent(r[0], b0, b1);
        MmaF16(acc_s[0], qf[2 * jj], b0, b1);
        Int8x4ToHalf2Adjacent(r[1], b0, b1);
        MmaF16(acc_s[1], qf[2 * jj], b0, b1);
        Int8x4ToHalf2Adjacent(r[2], b0, b1);
        MmaF16(acc_s[0], qf[2 * jj + 1], b0, b1);
        Int8x4ToHalf2Adjacent(r[3], b0, b1);
        MmaF16(acc_s[1], qf[2 * jj + 1], b0, b1);
      }
    }

    // Scores in the natural logarithm domain; invalid candidates are masked.
    const int cbase = warp * 16 + 2 * t;
    const int2 ia = *reinterpret_cast<const int2*>(sIdx + idx_cur * kTile + cbase);
    const int2 ib = *reinterpret_cast<const int2*>(sIdx + idx_cur * kTile + cbase + 8);
    const bool va0 = ia.x != -1;
    const bool va1 = ia.y != -1;
    const bool vb0 = ib.x != -1;
    const bool vb1 = ib.y != -1;
    const float s00 = va0 ? acc_s[0][0] * scale : -FLT_MAX;
    const float s01 = va1 ? acc_s[0][1] * scale : -FLT_MAX;
    const float s02 = vb0 ? acc_s[1][0] * scale : -FLT_MAX;
    const float s03 = vb1 ? acc_s[1][1] * scale : -FLT_MAX;
    const float s10 = va0 ? acc_s[0][2] * scale : -FLT_MAX;
    const float s11 = va1 ? acc_s[0][3] * scale : -FLT_MAX;
    const float s12 = vb0 ? acc_s[1][2] * scale : -FLT_MAX;
    const float s13 = vb1 ? acc_s[1][3] * scale : -FLT_MAX;
    float m0 = fmaxf(fmaxf(s00, s01), fmaxf(s02, s03));
    float m1 = fmaxf(fmaxf(s10, s11), fmaxf(s12, s13));
    m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 1));
    m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 1));
    m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 2));
    m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 2));
    if (t == 0) {
      sM[r0 * 4 + warp] = m0;
      sM[(r0 + 8) * 4 + warp] = m1;
    }
    __syncthreads();  // (2) the four warps' row maxima are visible

    const float4 mx0 = *reinterpret_cast<const float4*>(sM + r0 * 4);
    const float4 mx1 = *reinterpret_cast<const float4*>(sM + (r0 + 8) * 4);
    const float new_max0 = fmaxf(run_max0, fmaxf(fmaxf(mx0.x, mx0.y), fmaxf(mx0.z, mx0.w)));
    const float new_max1 = fmaxf(run_max1, fmaxf(fmaxf(mx1.x, mx1.y), fmaxf(mx1.z, mx1.w)));
    // The differences to the new maximum are formed in the natural logarithm domain, where nearby large logits are
    // still distinct, and only then scaled by log2(e) for ex2.
    const float alpha0 = FastExp2((run_max0 - new_max0) * kLog2e);
    const float alpha1 = FastExp2((run_max1 - new_max1) * kLog2e);
    const float d00 = s00 - new_max0;
    const float d01 = s01 - new_max0;
    const float d02 = s02 - new_max0;
    const float d03 = s03 - new_max0;
    const float d10 = s10 - new_max1;
    const float d11 = s11 - new_max1;
    const float d12 = s12 - new_max1;
    const float d13 = s13 - new_max1;
    const float p00 = va0 ? FastExp2(d00 * kLog2e) : 0.0f;
    const float p01 = va1 ? FastExp2(d01 * kLog2e) : 0.0f;
    const float p02 = vb0 ? FastExp2(d02 * kLog2e) : 0.0f;
    const float p03 = vb1 ? FastExp2(d03 * kLog2e) : 0.0f;
    const float p10 = va0 ? FastExp2(d10 * kLog2e) : 0.0f;
    const float p11 = va1 ? FastExp2(d11 * kLog2e) : 0.0f;
    const float p12 = vb0 ? FastExp2(d12 * kLog2e) : 0.0f;
    const float p13 = vb1 ? FastExp2(d13 * kLog2e) : 0.0f;
    run_sum0 = run_sum0 * alpha0 + ((p00 + p01) + (p02 + p03));
    run_sum1 = run_sum1 * alpha1 + ((p10 + p11) + (p12 + p13));
    if (check_tail_depth) {
      const float low0 = fminf(fminf(va0 ? d00 : 0.0f, va1 ? d01 : 0.0f), fminf(vb0 ? d02 : 0.0f, vb1 ? d03 : 0.0f));
      const float low1 = fminf(fminf(va0 ? d10 : 0.0f, va1 ? d11 : 0.0f), fminf(vb0 ? d12 : 0.0f, vb1 ? d13 : 0.0f));
      // A new maximum also pushes the candidates accumulated so far that many nats down. A very large jump (about 87
      // nats or more) makes ex2.approx.ftz flush alpha to zero (below 2^-126), erasing the accumulator that a large
      // value scale can amplify. The rescale therefore counts as a depth too, and the shared kInt8TcTailDepth threshold
      // triggers the fp32 fallback long before the flush can happen (an empty accumulator, run_max == -FLT_MAX, has
      // nothing to lose).
      const float rescale0 = run_max0 > -FLT_MAX ? run_max0 - new_max0 : 0.0f;
      const float rescale1 = run_max1 > -FLT_MAX ? run_max1 - new_max1 : 0.0f;
      lowest_depth = fminf(lowest_depth, fminf(fminf(low0, low1), fminf(rescale0, rescale1)));
    }
    run_max0 = new_max0;
    run_max1 = new_max1;
    {
      const float x00 = p00 * kInt8ProbScale;
      const float x01 = p01 * kInt8ProbScale;
      const float x02 = p02 * kInt8ProbScale;
      const float x03 = p03 * kInt8ProbScale;
      const float x10 = p10 * kInt8ProbScale;
      const float x11 = p11 * kInt8ProbScale;
      const float x12 = p12 * kInt8ProbScale;
      const float x13 = p13 * kInt8ProbScale;
      const __half2 h00 = __floats2half2_rn(x00, x01);
      const __half2 h01 = __floats2half2_rn(x02, x03);
      const __half2 h10 = __floats2half2_rn(x10, x11);
      const __half2 h11 = __floats2half2_rn(x12, x13);
      *reinterpret_cast<__half2*>(sP + r0 * kInt8PStride + cbase) = h00;
      *reinterpret_cast<__half2*>(sP + r0 * kInt8PStride + cbase + 8) = h01;
      *reinterpret_cast<__half2*>(sP + (r0 + 8) * kInt8PStride + cbase) = h10;
      *reinterpret_cast<__half2*>(sP + (r0 + 8) * kInt8PStride + cbase + 8) = h11;
      if constexpr (kSplitK) {
        // What the fp16 tile lost: P = P_hi + P_residual keeps about 22 significant bits.
        const float2 f00 = __half22float2(h00);
        const float2 f01 = __half22float2(h01);
        const float2 f10 = __half22float2(h10);
        const float2 f11 = __half22float2(h11);
        *reinterpret_cast<__half2*>(sPResidual + r0 * kInt8PStride + cbase) =
            __floats2half2_rn(x00 - f00.x, x01 - f00.y);
        *reinterpret_cast<__half2*>(sPResidual + r0 * kInt8PStride + cbase + 8) =
            __floats2half2_rn(x02 - f01.x, x03 - f01.y);
        *reinterpret_cast<__half2*>(sPResidual + (r0 + 8) * kInt8PStride + cbase) =
            __floats2half2_rn(x10 - f10.x, x11 - f10.y);
        *reinterpret_cast<__half2*>(sPResidual + (r0 + 8) * kInt8PStride + cbase + 8) =
            __floats2half2_rn(x12 - f11.x, x13 - f11.y);
      }
    }
    if constexpr (kTwoBufferSmem) {
      CpAsyncWait<0>();  // V of this tile has landed in sV8[0]
    }
    __syncthreads();  // (3) the probability tile (and its residual, plus V in 2-buffer mode) is visible
    if constexpr (kTwoBufferSmem) {
      if (tile + 1 < tiles) {
        issue_k_tile(0, idx_next);
      }
      CpAsyncCommit();
    }

    // The maximum rarely changes after the first tiles: skip the accumulator rescale when the whole warp is unchanged.
    if (__any_sync(0xffffffffu, alpha0 != 1.0f || alpha1 != 1.0f)) {
#pragma unroll
      for (int n = 0; n < 8; ++n) {
        acc_o[n][0] *= alpha0;
        acc_o[n][1] *= alpha0;
        acc_o[n][2] *= alpha1;
        acc_o[n][3] *= alpha1;
      }
    }

    // O += P V for this warp's 64 output channels (four 16-channel chunks, each an even and an odd n tile). With kSplitK
    // the residual tile multiplies the same converted V fragments.
    {
      const uint32_t v_addr = v_smem_base + stage * kInt8TileBytes + v_lane_offset;
#pragma unroll
      for (int kk = 0; kk < kTile / 16; ++kk) {
        uint32_t a[4];
        LdmatrixX4Addr(a, p_smem_base + p_lane_offset + kk * 32);
        uint32_t a_residual[4] = {0, 0, 0, 0};
        if constexpr (kSplitK) {
          LdmatrixX4Addr(a_residual, p_residual_smem_base + p_lane_offset + kk * 32);
        }
#pragma unroll
        for (int cp = 0; cp < 2; ++cp) {
          uint32_t r[4];
          LdmatrixX4TransAddr(r, v_addr + kk * 16 * kInt8RowStride + cp * 32);
          uint32_t e0;
          uint32_t o0;
          uint32_t e1;
          uint32_t o1;
          // r[0] / r[1]: candidates 0-7 / 8-15 of the k step, chunk 2cp; r[2] / r[3]: the same for chunk 2cp + 1.
          Int8x4ToHalf2Strided(r[0], e0, o0);
          Int8x4ToHalf2Strided(r[1], e1, o1);
          MmaF16(acc_o[4 * cp], a, e0, e1);
          MmaF16(acc_o[4 * cp + 1], a, o0, o1);
          if constexpr (kSplitK) {
            MmaF16(acc_o[4 * cp], a_residual, e0, e1);
            MmaF16(acc_o[4 * cp + 1], a_residual, o0, o1);
          }
          Int8x4ToHalf2Strided(r[2], e0, o0);
          Int8x4ToHalf2Strided(r[3], e1, o1);
          MmaF16(acc_o[4 * cp + 2], a, e0, e1);
          MmaF16(acc_o[4 * cp + 3], a, o0, o1);
          if constexpr (kSplitK) {
            MmaF16(acc_o[4 * cp + 2], a_residual, e0, e1);
            MmaF16(acc_o[4 * cp + 3], a_residual, o0, o1);
          }
        }
      }
    }

    if (stage_next2) {
      sIdx[idx_next2 * kTile + tid] = resolve_index(raw_next2);
    }
    idx_cur = idx_next;
    idx_next = idx_next2;
    idx_next2 = idx_next2 + 1 == kIdxStages ? 0 : idx_next2 + 1;
  }

  // A large value scale amplifies probabilities that the fp16 tile represents with a large relative error or not at
  // all (below 2^-29). The condition is uniform across the CTA and no cp.async copy is in flight here; the tile loop
  // wrote nothing to global memory, so the fp32 path simply starts over from the inputs.
  if (check_tail_depth && __syncthreads_or(lowest_depth < -kInt8TcTailDepth)) {
    attend_fp32();
    return;
  }

  // Merge the per-thread running sums: across the four threads of a row, then across the four warps.
  float l0 = run_sum0;
  float l1 = run_sum1;
  l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
  l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
  __syncthreads();
  if (t == 0) {
    sM[r0 * 4 + warp] = l0;
    sM[(r0 + 8) * 4 + warp] = l1;
  }
  __syncthreads();
  const float4 ls0 = *reinterpret_cast<const float4*>(sM + r0 * 4);
  const float4 ls1 = *reinterpret_cast<const float4*>(sM + (r0 + 8) * 4);
  const float sum0 = (ls0.x + ls0.y) + (ls0.z + ls0.w);
  const float sum1 = (ls1.x + ls1.y) + (ls1.z + ls1.w);
  // acc_o carries kInt8ProbScale, which the normalization removes.
  const float inv0 = sum0 == 0.0f ? 0.0f : kInt8ProbInverseScale / sum0;
  const float inv1 = sum1 == 0.0f ? 0.0f : kInt8ProbInverseScale / sum1;

  if constexpr (kSplitK) {
    // Un-normalized partial of this split in the natural logarithm domain, as the merge kernel expects. Thread t owns
    // channels 64 * warp + 16 * chunk + 4t + {0, 1, 2, 3} (see below), i.e. one float4 per chunk and row.
    const int split = static_cast<int>(blockIdx.z);
    const int partial_block0 = (row * num_heads + kv_head * group + r0) * split_count + split;
    const int partial_block1 = partial_block0 + 8 * split_count;
    if (warp == 0 && t == 0) {
      if (r0 < group) {
        partial_max[partial_block0] = run_max0;
        partial_sum[partial_block0] = sum0;
      }
      if (r0 + 8 < group) {
        partial_max[partial_block1] = run_max1;
        partial_sum[partial_block1] = sum1;
      }
    }
#pragma unroll
    for (int chunk = 0; chunk < 4; ++chunk) {
      const int dim = warp * 64 + chunk * 16 + t * 4;
      // acc_o carries kInt8ProbScale (the partial_sum above does not). Removing it before the multiplication by the
      // value scale keeps a tiny scale (or the product) from underflowing in the factor.
      const float4 vs = *reinterpret_cast<const float4*>(value_scale + kv_head * kHeadDim + dim);
      if (r0 < group) {
        *reinterpret_cast<float4*>(partial_output + static_cast<int64_t>(partial_block0) * kHeadDim + dim) =
            make_float4((acc_o[2 * chunk][0] * kInt8ProbInverseScale) * vs.x,
                        (acc_o[2 * chunk + 1][0] * kInt8ProbInverseScale) * vs.y,
                        (acc_o[2 * chunk][1] * kInt8ProbInverseScale) * vs.z,
                        (acc_o[2 * chunk + 1][1] * kInt8ProbInverseScale) * vs.w);
      }
      if (r0 + 8 < group) {
        *reinterpret_cast<float4*>(partial_output + static_cast<int64_t>(partial_block1) * kHeadDim + dim) =
            make_float4((acc_o[2 * chunk][2] * kInt8ProbInverseScale) * vs.x,
                        (acc_o[2 * chunk + 1][2] * kInt8ProbInverseScale) * vs.y,
                        (acc_o[2 * chunk][3] * kInt8ProbInverseScale) * vs.z,
                        (acc_o[2 * chunk + 1][3] * kInt8ProbInverseScale) * vs.w);
      }
    }
  } else {
    // Thread t owns channels 64 * warp + 16 * chunk + 4t + {0, 1, 2, 3}
    // = (even tile c0, odd tile c0, even tile c1, odd tile c1).
#pragma unroll
    for (int chunk = 0; chunk < 4; ++chunk) {
      const int dim = warp * 64 + chunk * 16 + t * 4;
      const float4 vs = *reinterpret_cast<const float4*>(value_scale + kv_head * kHeadDim + dim);
      if (r0 < group) {
        const int64_t out_off = (static_cast<int64_t>(row) * num_heads + kv_head * group + r0) * kHeadDim + dim;
        float v0 = acc_o[2 * chunk][0] * inv0 * vs.x;
        float v1 = acc_o[2 * chunk + 1][0] * inv0 * vs.y;
        float v2 = acc_o[2 * chunk][1] * inv0 * vs.z;
        float v3 = acc_o[2 * chunk + 1][1] * inv0 * vs.w;
        if (output_gate != nullptr) {
          const uint2 g = *reinterpret_cast<const uint2*>(output_gate + out_off);
          const float2 g01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&g.x));
          const float2 g23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&g.y));
          v0 *= SigmoidGate(g01.x);
          v1 *= SigmoidGate(g01.y);
          v2 *= SigmoidGate(g23.x);
          v3 *= SigmoidGate(g23.y);
        }
        const __nv_bfloat162 lo = __floats2bfloat162_rn(v0, v1);
        const __nv_bfloat162 hi = __floats2bfloat162_rn(v2, v3);
        uint2 packed;
        packed.x = *reinterpret_cast<const uint32_t*>(&lo);
        packed.y = *reinterpret_cast<const uint32_t*>(&hi);
        *reinterpret_cast<uint2*>(output + out_off) = packed;
      }
      if (r0 + 8 < group) {
        const int64_t out_off = (static_cast<int64_t>(row) * num_heads + kv_head * group + r0 + 8) * kHeadDim + dim;
        float v0 = acc_o[2 * chunk][2] * inv1 * vs.x;
        float v1 = acc_o[2 * chunk + 1][2] * inv1 * vs.y;
        float v2 = acc_o[2 * chunk][3] * inv1 * vs.z;
        float v3 = acc_o[2 * chunk + 1][3] * inv1 * vs.w;
        if (output_gate != nullptr) {
          const uint2 g = *reinterpret_cast<const uint2*>(output_gate + out_off);
          const float2 g01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&g.x));
          const float2 g23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&g.y));
          v0 *= SigmoidGate(g01.x);
          v1 *= SigmoidGate(g01.y);
          v2 *= SigmoidGate(g23.x);
          v3 *= SigmoidGate(g23.y);
        }
        const __nv_bfloat162 lo = __floats2bfloat162_rn(v0, v1);
        const __nv_bfloat162 hi = __floats2bfloat162_rn(v2, v3);
        uint2 packed;
        packed.x = *reinterpret_cast<const uint32_t*>(&lo);
        packed.y = *reinterpret_cast<const uint32_t*>(&hi);
        *reinterpret_cast<uint2*>(output + out_off) = packed;
      }
    }
  }
#else
  (void)output_gate;
  (void)q_prep;
  (void)query;
  (void)key;
  (void)value;
  (void)selected_indices;
  (void)selected_counts;
  (void)seqlens_k;
  (void)output;
  (void)partial_max;
  (void)partial_sum;
  (void)partial_output;
  (void)split_count;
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
  (void)row_offsets;
#endif
}

}  // namespace dsa_prefill
}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
