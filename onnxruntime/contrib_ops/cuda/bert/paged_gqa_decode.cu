// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "contrib_ops/cuda/bert/paged_gqa_decode.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <cfloat>
#include <cstdint>

#include "core/providers/cuda/cu_inc/pdl.cuh"
#include "core/providers/cuda/cuda_common.h"
#include "core/providers/cuda/cuda_per_device_flag.h"

namespace onnxruntime {
namespace contrib {
namespace cuda {

namespace {

constexpr int kHead = 128;
constexpr int kRows = 16;  // query heads of one KV head: the MMA M dimension
constexpr int kWarps = 4;
constexpr int kThreads = kWarps * 32;
constexpr int kWarpKeys = 32;        // keys of one warp tile
constexpr int kVStride = kHead + 8;  // FP16 elements per shared V row (16-byte rows stay ldmatrix conflict free)
constexpr int kMaxSplits = 64;
constexpr float kLog2E = 1.4426950408889634f;
constexpr int kCodeSumBits = 14;  // |sum of a key's codes| <= 2^14: kHead dimensions of at most 2^7

// Four INT8 values -> two FP16 pairs, exact: the biased byte b + 128 becomes the half 1024 + (b + 128), from which
// 1152 is subtracted.
__device__ __forceinline__ void Int8x4ToHalf2x2(uint32_t v, uint32_t& lo, uint32_t& hi) {
  const uint32_t u = v ^ 0x80808080u;
  uint32_t h01 = __byte_perm(u, 0x64646464u, 0x7150);
  uint32_t h23 = __byte_perm(u, 0x64646464u, 0x7352);
  const half2 bias = __halves2half2(__ushort_as_half(0x6480), __ushort_as_half(0x6480));
  const half2 r01 = __hsub2(*reinterpret_cast<half2*>(&h01), bias);
  const half2 r23 = __hsub2(*reinterpret_cast<half2*>(&h23), bias);
  lo = *reinterpret_cast<const uint32_t*>(&r01);
  hi = *reinterpret_cast<const uint32_t*>(&r23);
}

// Four INT4 codes q + 8, one per byte of u -> two FP16 pairs of q, exact like Int8x4ToHalf2x2 (1032 = 1024 + 8).
__device__ __forceinline__ void Int4x4ToHalf2x2(uint32_t u, uint32_t& lo, uint32_t& hi) {
  uint32_t h01 = __byte_perm(u, 0x64646464u, 0x7150);
  uint32_t h23 = __byte_perm(u, 0x64646464u, 0x7352);
  const half2 bias = __halves2half2(__ushort_as_half(0x6408), __ushort_as_half(0x6408));
  const half2 r01 = __hsub2(*reinterpret_cast<half2*>(&h01), bias);
  const half2 r23 = __hsub2(*reinterpret_cast<half2*>(&h23), bias);
  lo = *reinterpret_cast<const uint32_t*>(&r01);
  hi = *reinterpret_cast<const uint32_t*>(&r23);
}

// The 8 packed INT4 channels of one 32-bit word (channel 2j in the low nibble of byte j) -> FP16 pairs of channels
// (0, 1), (2, 3), (4, 5), (6, 7).
__device__ __forceinline__ void Int4x8ToHalf2x4(uint32_t w, uint32_t& c01, uint32_t& c23, uint32_t& c45,
                                                uint32_t& c67) {
  const uint32_t even = w & 0x0F0F0F0Fu;        // channels 0, 2, 4, 6
  const uint32_t odd = (w >> 4) & 0x0F0F0F0Fu;  // channels 1, 3, 5, 7
  Int4x4ToHalf2x2(__byte_perm(even, odd, 0x5140), c01, c23);
  Int4x4ToHalf2x2(__byte_perm(even, odd, 0x7362), c45, c67);
}

__device__ __forceinline__ uint32_t Word(const uint4& v, int i) {
  return i == 0 ? v.x : (i == 1 ? v.y : (i == 2 ? v.z : v.w));
}

__device__ __forceinline__ uint32_t SubBf16x2(uint32_t a, uint32_t b) {
  const __nv_bfloat162 r =
      __hsub2(*reinterpret_cast<const __nv_bfloat162*>(&a), *reinterpret_cast<const __nv_bfloat162*>(&b));
  return *reinterpret_cast<const uint32_t*>(&r);
}

__device__ __forceinline__ uint32_t MulBf16x2(uint32_t a, uint32_t b) {
  const __nv_bfloat162 r =
      __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&a), *reinterpret_cast<const __nv_bfloat162*>(&b));
  return *reinterpret_cast<const uint32_t*>(&r);
}

// The MMAs sum Q times the raw K codes in FP32, and only then does the scalar scale apply. A small scale can make a
// finite score of a sum beyond FP32's range: Q = 2^126 times code 8 at a K scale of 2^-125 is 16. So the part of the
// scale that is a power of two (at most one) multiplies Q first, leaving kCodeSumBits of it to the sum: no partial sum
// can then overflow unless the scaled one would. Powers of two keep every bit, except of Q values so small that they
// change a score by less than 2^-90.
struct ScoreScale {
  uint32_t query;  // a BF16 pair
  float sum;
};

__device__ __forceinline__ ScoreScale SplitScoreScale(float scale, float mult) {
  int scale_exp = 0;
  int mult_exp = 0;
  const float mantissa = frexpf(scale, &scale_exp) * frexpf(mult, &mult_exp) * kLog2E;
  const int exponent = scale_exp + mult_exp;
  const int query_exp = max(min(exponent - kCodeSumBits, 0), -126);
  ScoreScale r;
  r.query = static_cast<uint32_t>(query_exp + 127) * 0x00800080u;
  r.sum = ldexpf(mantissa, exponent - query_exp);
  return r;
}

// Four INT8 values -> two BF16 pairs, exact. With the byte b in the low half of 0x43xx, whose BF16 value is
// 128 + (b & 0x7F) once the sign bit is cleared, b = (128 + (b & 0x7F)) - (128 + (b & 0x80)).
__device__ __forceinline__ void Int8x4ToBf16x2x2(uint32_t v, uint32_t& lo, uint32_t& hi) {
  const uint32_t h01 = __byte_perm(v, 0x43434343u, 0x7150);
  const uint32_t h23 = __byte_perm(v, 0x43434343u, 0x7352);
  lo = SubBf16x2(h01 & 0xFF7FFF7Fu, h01 & 0xFF80FF80u);
  hi = SubBf16x2(h23 & 0xFF7FFF7Fu, h23 & 0xFF80FF80u);
}

// Four INT4 codes q + 8, one per byte of u -> two BF16 pairs of q, exact: 0x4300 + code is 128 + code, less 136.
__device__ __forceinline__ void Int4x4ToBf16x2x2(uint32_t u, uint32_t& lo, uint32_t& hi) {
  lo = SubBf16x2(__byte_perm(u, 0x43434343u, 0x7150), 0x43084308u);
  hi = SubBf16x2(__byte_perm(u, 0x43434343u, 0x7352), 0x43084308u);
}

__device__ __forceinline__ uint32_t FloatsToHalf2(float a, float b) {
  const half2 h = __floats2half2_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ void MmaF16(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                       uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
      "{%0, %1, %2, %3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}

__device__ __forceinline__ void MmaBf16(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                        uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
      "{%0, %1, %2, %3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}

__device__ __forceinline__ void LdMatrixX4Trans(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
                                                const half* smem) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(addr));
#endif
}

__device__ __forceinline__ float Exp2(float x) {
#if defined(__CUDA_ARCH__)
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
  return y;
#else
  return exp2f(x);
#endif
}

struct RequestRange {
  int token;  // query / output row
  int warp_tile_begin;
  int warp_tile_end;
  int lo;
  int hi;
  int batch_index;
  int step_begin;      // cache position of the step's first token (past_seqlens)
  uint32_t step_mask;  // bit j: the token may attend to the step's token j (all ones unless a tree)
};

// Query token q belongs to the request whose cumulative range contains it; token w of a request of q_len tokens sees
// the cache before the step and tokens 0..w of the step (causal), bounded below by the sliding window. A tree token
// sees only its ancestors among tokens 0..w, and its window ends at its logical position past + depth.
// The loads bypass L1, since they may run before griddepcontrol.wait.
__device__ __forceinline__ RequestRange GetRange(const PagedGqaDecodeParams& p, int q) {
  int lo_b = 0, hi_b = p.batch;
  while (lo_b < hi_b) {
    const int mid = (lo_b + hi_b) >> 1;
    if (q < __ldcg(p.cumulative_seqlens_q + mid + 1)) {
      hi_b = mid;
    } else {
      lo_b = mid + 1;
    }
  }
  const int b = lo_b;
  RequestRange r;
  r.token = q;
  const int seq_begin = __ldcg(p.cumulative_seqlens_q + b);
  const int local = q - seq_begin;
  r.step_begin = __ldcg(p.past_seqlens + b);
  r.step_mask = ~0u;
  r.hi = r.step_begin + local + 1;
  int window_end = r.hi;  // one past the token's logical position
  if (p.tree_parent_ids != nullptr) {
    // Every lane loads one parent of the request's first 32 tokens, and the ancestor walk then shuffles instead of
    // chaining global loads. The whole warp calls this with the same q, so cur is warp-uniform. Ancestors have smaller
    // indices (tree_parent_ids[t] < t), so hi stays past + local + 1.
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int q_len = __ldcg(p.cumulative_seqlens_q + b + 1) - seq_begin;
    const int my_parent = lane < q_len ? __ldcg(p.tree_parent_ids + seq_begin + lane) : -1;
    if (__shfl_sync(0xffffffffu, my_parent, 0) != -2 && local < 32) {
      uint32_t mask = 0u;
      int depth = -1;
      for (int cur = local, step = 0; step < 32 && cur >= 0; ++step) {
        // A sliding window keeps the token and its nearest local_window - 1 ancestors. The slot range [lo, hi) alone
        // cannot tell: an ancestor is stored at its row's slot, which can lie past its depth.
        if (p.local_window <= 0 || step < p.local_window) {
          mask |= 1u << cur;
        }
        ++depth;
        const int parent = __shfl_sync(0xffffffffu, my_parent, cur);
        cur = (parent >= 0 && parent < cur) ? parent : -1;
      }
      r.step_mask = mask;
      window_end = r.step_begin + depth + 1;
    }
  }
  r.lo = p.local_window > 0 ? max(0, window_end - p.local_window) : 0;
  r.warp_tile_begin = r.lo / kWarpKeys;
  r.warp_tile_end = (r.hi + kWarpKeys - 1) / kWarpKeys;
  r.batch_index = b;
  return r;
}

// Warp tiles of one split: a multiple of the CTA's four warps.
__device__ __forceinline__ void SplitRange(const RequestRange& r, int splits, int split, int& begin, int& end) {
  const int total = r.warp_tile_end - r.warp_tile_begin;
  int per = (total + splits - 1) / splits;
  per = max(kWarps, (per + kWarps - 1) / kWarps * kWarps);
  begin = r.warp_tile_begin + split * per;
  end = min(r.warp_tile_end, begin + per);
}

// Splits of a request range that hold at least one warp tile (SplitRange's begin < end): the CTAs that write a partial.
__device__ __forceinline__ int NonEmptySplits(const RequestRange& r, int splits) {
  const int total = r.warp_tile_end - r.warp_tile_begin;
  int per = (total + splits - 1) / splits;
  per = max(kWarps, (per + kWarps - 1) / kWarps * kWarps);
  return min(splits, (total + per - 1) / per);
}

// out = T(T(T(o) * vs) * T(sigmoid(gate))), the rounding of the separate V-scale + gate epilogue.
__device__ __forceinline__ __nv_bfloat16 Epilogue(float o, float vs, bool has_v_scale, const __nv_bfloat16* gate) {
  float x = __bfloat162float(__float2bfloat16_rn(o));
  if (has_v_scale) {
    x = __bfloat162float(__float2bfloat16_rn(x * vs));
  }
  if (gate != nullptr) {
    const float s = __bfloat162float(__float2bfloat16_rn(1.0f / (1.0f + __expf(-__bfloat162float(*gate)))));
    x *= s;
  }
  return __float2bfloat16_rn(x);
}

// Merges the non-empty splits of query token q, KV head hk, row r (r < group), dimensions [d0, d0 + kDims), and writes
// the output with the epilogue. Every element is summed over the splits in split order. The non-empty splits are the
// first NonEmptySplits ones, so the loops need no per-split test, and loads are issued in rounds of several splits: the
// merge is a short chain of L2 round trips rather than one or two per split.
template <int kDims>
__device__ __forceinline__ void MergeSplits(const PagedGqaDecodeParams& p, const RequestRange& range, int q, int hk,
                                            int r, int d0, int group) {
  constexpr int kMaxRound = 8;  // split maxima loaded per round
  constexpr int kAccRound = 4;  // splits' partials loaded per round
  const int nz = NonEmptySplits(range, p.num_splits);
  const int64_t base = (static_cast<int64_t>(q) * p.kv_heads + hk) * p.num_splits;
  const int head = hk * group + r;
  // The epilogue's inputs do not depend on the partials: load them first.
  float vs[kDims];
  float gate[kDims];
  const __nv_bfloat16* gate_row =
      p.gate != nullptr ? p.gate + static_cast<int64_t>(q) * p.gate_stride + head * kHead + d0 : nullptr;
#pragma unroll
  for (int j = 0; j < kDims; ++j) {
    vs[j] = p.v_scale != nullptr ? p.v_scale[hk * kHead + d0 + j] : 1.0f;
    gate[j] = gate_row != nullptr ? __bfloat162float(gate_row[j]) : 0.0f;
  }
  float m = -INFINITY;
  for (int s0 = 0; s0 < nz; s0 += kMaxRound) {
    float ms[kMaxRound];
#pragma unroll
    for (int j = 0; j < kMaxRound; ++j) {
      ms[j] = s0 + j < nz ? __ldcg(p.partial_ml + ((base + s0 + j) * kRows + r) * 2) : -INFINITY;
    }
#pragma unroll
    for (int j = 0; j < kMaxRound; ++j) m = fmaxf(m, ms[j]);
  }
  float acc[kDims];
#pragma unroll
  for (int j = 0; j < kDims; ++j) acc[j] = 0.0f;
  float l = 0.0f;
  for (int s0 = 0; s0 < nz; s0 += kAccRound) {
    float2 ml[kAccRound];
    float4 x[kAccRound][kDims / 4];
#pragma unroll
    for (int j = 0; j < kAccRound; ++j) {
      if (s0 + j < nz) {
        const int64_t part = (base + s0 + j) * kRows + r;
        ml[j] = __ldcg(reinterpret_cast<const float2*>(p.partial_ml) + part);
        const float4* src = reinterpret_cast<const float4*>(p.partial_o + part * kHead + d0);
#pragma unroll
        for (int i = 0; i < kDims / 4; ++i) x[j][i] = __ldcg(src + i);
      }
    }
#pragma unroll
    for (int j = 0; j < kAccRound; ++j) {
      if (s0 + j < nz) {
        const float f = ml[j].x == -INFINITY ? 0.0f : Exp2(ml[j].x - m);
        l += f * ml[j].y;
#pragma unroll
        for (int i = 0; i < kDims / 4; ++i) {
          acc[4 * i] += f * x[j][i].x;
          acc[4 * i + 1] += f * x[j][i].y;
          acc[4 * i + 2] += f * x[j][i].z;
          acc[4 * i + 3] += f * x[j][i].w;
        }
      }
    }
  }
  const float inv = l > 0.0f ? 1.0f / l : 0.0f;
  const int64_t out_off = (static_cast<int64_t>(q) * p.num_heads + head) * kHead + d0;
#pragma unroll
  for (int j = 0; j < kDims; ++j) {
    float o = __bfloat162float(__float2bfloat16_rn(acc[j] * inv));
    if (p.v_scale != nullptr) {
      o = __bfloat162float(__float2bfloat16_rn(o * vs[j]));
    }
    if (gate_row != nullptr) {
      o *= __bfloat162float(__float2bfloat16_rn(1.0f / (1.0f + __expf(-gate[j]))));
    }
    p.output[out_off + j] = __float2bfloat16_rn(o);
  }
}

template <bool kInt4>
__global__ void __launch_bounds__(kThreads, 2) PagedGqaDecodeKernel(const PagedGqaDecodeParams p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int kRowBytes = kInt4 ? kHead / 2 : kHead;  // cache bytes of one (slot, kv head) row
  const int split = static_cast<int>(blockIdx.x);
  const int hk = static_cast<int>(blockIdx.y);
  const int q = static_cast<int>(blockIdx.z);
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int group = p.num_heads / p.kv_heads;

  __shared__ __align__(16) unsigned char smem_raw[kWarps * kWarpKeys * kVStride * sizeof(half)];
  half* const v_smem = reinterpret_cast<half*>(smem_raw) + warp * kWarpKeys * kVStride;

  // With metadata_ready, the range lookup overlaps the producer of Q and the cache. Every block still waits before it
  // exits: blocks of empty splits that exited before the wait corrupted the decode (H200).
  if (!p.metadata_ready) onnxruntime::cuda::PdlWait();
  const RequestRange range = GetRange(p, q);
  const int b = range.batch_index;
  int tile_begin, tile_end;
  SplitRange(range, p.num_splits, split, tile_begin, tile_end);
  if (p.metadata_ready) onnxruntime::cuda::PdlWait();
  if (tile_begin >= tile_end && p.num_splits > 1) {
    return;  // the combine kernel skips empty splits
  }
  const ScoreScale score_scale = SplitScoreScale(p.scale, p.qk_scale_mult != nullptr ? *p.qk_scale_mult : 1.0f);

  // Q in the permuted dimension order: lane (g, t) owns head dimensions [32 t, 32 t + 32) of rows g and g + 8, and
  // k-step kt maps the MMA k indices {2t, 2t+1, 2t+8, 2t+9} to dimensions 32 t + 4 kt + {0, 1, 2, 3}. K uses the same
  // order, so each lane reads its 32 key dimensions with two 16-byte loads (one for INT4). The scores multiply BF16 by
  // BF16: Q keeps its bits over BF16's whole range, apart from the exponent that SplitScoreScale moves (FP16 would flush
  // or overflow part of it, which a large K scale makes visible), and every INT8 / INT4 code is exact in BF16 too.
  uint32_t qf[8][4];
  {
    const int64_t row_base = static_cast<int64_t>(range.token) * p.num_heads + static_cast<int64_t>(hk) * group;
    const bool valid0 = g < group;
    const bool valid1 = g + 8 < group;
    const uint4* q0 = reinterpret_cast<const uint4*>(p.query + (row_base + g) * kHead + 32 * t);
    const uint4* q1 = reinterpret_cast<const uint4*>(p.query + (row_base + g + 8) * kHead + 32 * t);
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      // Chunk c holds 8 dims = k-steps 2c and 2c + 1 (4 dims each). Not __ldg: Q's producer may still be running before
      // PdlWait(), and ptxas may hoist read-only loads above it.
      const uint4 a = valid0 ? q0[c] : make_uint4(0u, 0u, 0u, 0u);
      const uint4 bb = valid1 ? q1[c] : make_uint4(0u, 0u, 0u, 0u);
      qf[2 * c][0] = MulBf16x2(a.x, score_scale.query);
      qf[2 * c][2] = MulBf16x2(a.y, score_scale.query);
      qf[2 * c + 1][0] = MulBf16x2(a.z, score_scale.query);
      qf[2 * c + 1][2] = MulBf16x2(a.w, score_scale.query);
      qf[2 * c][1] = MulBf16x2(bb.x, score_scale.query);
      qf[2 * c][3] = MulBf16x2(bb.y, score_scale.query);
      qf[2 * c + 1][1] = MulBf16x2(bb.z, score_scale.query);
      qf[2 * c + 1][3] = MulBf16x2(bb.w, score_scale.query);
    }
  }

  float m0 = -INFINITY, m1 = -INFINITY;  // running max (log2 domain) of rows g and g + 8
  float l0 = 0.0f, l1 = 0.0f;
  float o[16][4];
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.0f;
  }

  const int* table = p.block_table + static_cast<int64_t>(b) * p.max_blocks_per_seq;
  const int64_t head_stride = static_cast<int64_t>(p.kv_heads) * kRowBytes;  // bytes between consecutive cache slots
  const uint8_t* const key_cache = static_cast<const uint8_t*>(p.key_cache);
  const uint8_t* const value_cache = static_cast<const uint8_t*>(p.value_cache);
  for (int tile = tile_begin + warp; tile < tile_end; tile += kWarps) {
    const int key0 = tile * kWarpKeys;
    const int page = key0 / p.block_size;
    const int blk = page < p.max_blocks_per_seq ? table[page] : -1;
    const bool page_ok = blk >= 0 && blk < p.num_blocks;
    const int64_t slot = static_cast<int64_t>(blk) * p.block_size + (key0 - page * p.block_size);
    const int64_t base = page_ok ? (slot * p.kv_heads + hk) * kRowBytes : 0;
    // K: keys g + 8 nt, this lane's 32 dimensions (32 bytes, or 16 for INT4).
    constexpr int kKLoads = kInt4 ? 1 : 2;
    uint4 kr[4][kKLoads];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const uint4* src = reinterpret_cast<const uint4*>(key_cache + base + (g + 8 * nt) * head_stride +
                                                        (kRowBytes / 4) * t);
#pragma unroll
      for (int i = 0; i < kKLoads; ++i) kr[nt][i] = page_ok ? __ldg(src + i) : make_uint4(0u, 0u, 0u, 0u);
    }
    // V: 16-byte chunks c = lane + 32 i of the tile (32 keys x kRowBytes), converted to FP16 in this warp's shared
    // buffer.
    constexpr int kVLoads = kInt4 ? 4 : 8;
    constexpr int kChunksPerRow = kRowBytes / 16;
    uint4 vr[kVLoads];
#pragma unroll
    for (int i = 0; i < kVLoads; ++i) {
      const int c = lane + 32 * i;
      const uint4* src = reinterpret_cast<const uint4*>(value_cache + base + (c / kChunksPerRow) * head_stride +
                                                        (c % kChunksPerRow) * 16);
      vr[i] = page_ok ? __ldg(src) : make_uint4(0u, 0u, 0u, 0u);
    }

    float s[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.0f;
#pragma unroll
      for (int kt = 0; kt < 8; ++kt) {
        uint32_t b0, b1;
        if constexpr (kInt4) {
          // Dimensions 4 kt .. 4 kt + 3 of the lane's 32 are nibbles 4 (kt & 1) .. +3 of word kt / 2.
          const uint32_t word = Word(kr[nt][0], kt >> 1);
          const uint32_t even = word & 0x0F0F0F0Fu;
          const uint32_t odd = (word >> 4) & 0x0F0F0F0Fu;
          Int4x4ToBf16x2x2(__byte_perm(even, odd, (kt & 1) ? 0x7362 : 0x5140), b0, b1);
        } else {
          Int8x4ToBf16x2x2(Word(kr[nt][kt >> 2], kt & 3), b0, b1);
        }
        MmaBf16(s[nt], qf[kt][0], qf[kt][1], qf[kt][2], qf[kt][3], b0, b1);
      }
    }

    __syncwarp();
#pragma unroll
    for (int i = 0; i < kVLoads; ++i) {
      const int c = lane + 32 * i;
      if constexpr (kInt4) {
        // 32 channels: 4 words of 8 nibbles -> 4 x 8 FP16 values.
        uint4 h[4];
        Int4x8ToHalf2x4(vr[i].x, h[0].x, h[0].y, h[0].z, h[0].w);
        Int4x8ToHalf2x4(vr[i].y, h[1].x, h[1].y, h[1].z, h[1].w);
        Int4x8ToHalf2x4(vr[i].z, h[2].x, h[2].y, h[2].z, h[2].w);
        Int4x8ToHalf2x4(vr[i].w, h[3].x, h[3].y, h[3].z, h[3].w);
        uint4* dst = reinterpret_cast<uint4*>(v_smem + (c / kChunksPerRow) * kVStride + (c % kChunksPerRow) * 32);
#pragma unroll
        for (int j = 0; j < 4; ++j) dst[j] = h[j];
      } else {
        uint4 lo4, hi4;
        Int8x4ToHalf2x2(vr[i].x, lo4.x, lo4.y);
        Int8x4ToHalf2x2(vr[i].y, lo4.z, lo4.w);
        Int8x4ToHalf2x2(vr[i].z, hi4.x, hi4.y);
        Int8x4ToHalf2x2(vr[i].w, hi4.z, hi4.w);
        uint4* dst = reinterpret_cast<uint4*>(v_smem + (c / kChunksPerRow) * kVStride + (c % kChunksPerRow) * 16);
        dst[0] = lo4;
        dst[1] = hi4;
      }
    }

    // Online softmax over the tile's keys (key0 + 8 nt + 2 t + {0, 1}) for rows g and g + 8.
    float tile_max0 = -INFINITY, tile_max1 = -INFINITY;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        const int pos = key0 + 8 * nt + 2 * t + c;
        const int rel = pos - range.step_begin;  // < 32 for every key of the step (hi <= past + 32)
        const bool ok = page_ok && pos >= range.lo && pos < range.hi &&
                        (rel < 0 || ((range.step_mask >> rel) & 1u) != 0);
        s[nt][c] = ok ? s[nt][c] * score_scale.sum : -INFINITY;
        s[nt][2 + c] = ok ? s[nt][2 + c] * score_scale.sum : -INFINITY;
        tile_max0 = fmaxf(tile_max0, s[nt][c]);
        tile_max1 = fmaxf(tile_max1, s[nt][2 + c]);
      }
    }
#pragma unroll
    for (int off = 1; off < 4; off <<= 1) {
      tile_max0 = fmaxf(tile_max0, __shfl_xor_sync(0xffffffffu, tile_max0, off));
      tile_max1 = fmaxf(tile_max1, __shfl_xor_sync(0xffffffffu, tile_max1, off));
    }
    const float new_m0 = fmaxf(m0, tile_max0);
    const float new_m1 = fmaxf(m1, tile_max1);
    const float safe0 = new_m0 == -INFINITY ? 0.0f : new_m0;
    const float safe1 = new_m1 == -INFINITY ? 0.0f : new_m1;
    const float alpha0 = m0 == -INFINITY ? 0.0f : Exp2(m0 - safe0);
    const float alpha1 = m1 == -INFINITY ? 0.0f : Exp2(m1 - safe1);
    m0 = new_m0;
    m1 = new_m1;
    float sum0 = 0.0f, sum1 = 0.0f;
    uint32_t pf[2][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const float p00 = Exp2(s[nt][0] - safe0), p01 = Exp2(s[nt][1] - safe0);
      const float p10 = Exp2(s[nt][2] - safe1), p11 = Exp2(s[nt][3] - safe1);
      sum0 += p00 + p01;
      sum1 += p10 + p11;
      // P's A fragment of k-step nt / 2: n-tile 2 ks holds keys 2t, 2t+1 and n-tile 2 ks + 1 keys 2t+8, 2t+9.
      pf[nt >> 1][(nt & 1) * 2 + 0] = FloatsToHalf2(p00, p01);
      pf[nt >> 1][(nt & 1) * 2 + 1] = FloatsToHalf2(p10, p11);
    }
#pragma unroll
    for (int off = 1; off < 4; off <<= 1) {
      sum0 += __shfl_xor_sync(0xffffffffu, sum0, off);
      sum1 += __shfl_xor_sync(0xffffffffu, sum1, off);
    }
    l0 = l0 * alpha0 + sum0;
    l1 = l1 * alpha1 + sum1;
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
      o[dt][0] *= alpha0;
      o[dt][1] *= alpha0;
      o[dt][2] *= alpha1;
      o[dt][3] *= alpha1;
    }

    __syncwarp();
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const half* row = v_smem + (ks * 16 + (lane & 15)) * kVStride;
#pragma unroll
      for (int dp = 0; dp < 8; ++dp) {
        uint32_t v0, v1, v2, v3;
        LdMatrixX4Trans(v0, v1, v2, v3, row + (dp * 2 + (lane >> 4)) * 8);
        MmaF16(o[dp * 2 + 0], pf[ks][0], pf[ks][1], pf[ks][2], pf[ks][3], v0, v1);
        MmaF16(o[dp * 2 + 1], pf[ks][0], pf[ks][1], pf[ks][2], pf[ks][3], v2, v3);
      }
    }
    __syncwarp();
  }

  onnxruntime::cuda::PdlLaunchDependents();

  // Merge the four warps: [warp][row][dim] accumulators and [warp][row] (max, sum) in the V buffers.
  __syncthreads();
  float* const o_smem = reinterpret_cast<float*>(smem_raw);
  __shared__ float ml_smem[kWarps][kRows][2];
#pragma unroll
  for (int dt = 0; dt < 16; ++dt) {
    const int d = dt * 8 + 2 * t;
    *reinterpret_cast<float2*>(o_smem + (warp * kRows + g) * kHead + d) = make_float2(o[dt][0], o[dt][1]);
    *reinterpret_cast<float2*>(o_smem + (warp * kRows + g + 8) * kHead + d) = make_float2(o[dt][2], o[dt][3]);
  }
  if (t == 0) {
    ml_smem[warp][g][0] = m0;
    ml_smem[warp][g][1] = l0;
    ml_smem[warp][g + 8][0] = m1;
    ml_smem[warp][g + 8][1] = l1;
  }
  __syncthreads();

  // 128 threads x 16 outputs: row r = tid / 8, dims [16 (tid % 8), +16).
  const int r = static_cast<int>(threadIdx.x) >> 3;
  const int d0 = (static_cast<int>(threadIdx.x) & 7) * 16;
  float m = -INFINITY;
#pragma unroll
  for (int w = 0; w < kWarps; ++w) m = fmaxf(m, ml_smem[w][r][0]);
  float f[kWarps];
  float l = 0.0f;
#pragma unroll
  for (int w = 0; w < kWarps; ++w) {
    f[w] = ml_smem[w][r][0] == -INFINITY ? 0.0f : Exp2(ml_smem[w][r][0] - m);
    l += f[w] * ml_smem[w][r][1];
  }
  float acc[16];
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    float v = 0.0f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) v += f[w] * o_smem[(w * kRows + r) * kHead + d0 + j];
    acc[j] = v;
  }

  if (p.num_splits == 1) {
    if (r >= group) {
      return;
    }
    const float inv = l > 0.0f ? 1.0f / l : 0.0f;
    const int head = hk * group + r;
    const int64_t out_off = (static_cast<int64_t>(range.token) * p.num_heads + head) * kHead + d0;
    const __nv_bfloat16* gate_row =
        p.gate != nullptr ? p.gate + static_cast<int64_t>(range.token) * p.gate_stride + head * kHead + d0 : nullptr;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      const float vs = p.v_scale != nullptr ? p.v_scale[hk * kHead + d0 + j] : 1.0f;
      p.output[out_off + j] = Epilogue(acc[j] * inv, vs, p.v_scale != nullptr, gate_row != nullptr ? gate_row + j : nullptr);
    }
    return;
  }
  const int64_t part = ((static_cast<int64_t>(q) * p.kv_heads + hk) * p.num_splits + split) * kRows + r;
  float4* dst = reinterpret_cast<float4*>(p.partial_o + part * kHead + d0);
#pragma unroll
  for (int j = 0; j < 4; ++j) dst[j] = make_float4(acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3]);
  if ((threadIdx.x & 7) == 0) {
    p.partial_ml[part * 2] = m;
    p.partial_ml[part * 2 + 1] = l;
  }
#endif
}

// Grid (kv heads, query tokens), 256 threads: row r = tid / 16 and dims [8 (tid % 16), +8) of one KV head's 16 rows.
__global__ void __launch_bounds__(256) PagedGqaDecodeCombineKernel(const PagedGqaDecodeParams p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const int hk = static_cast<int>(blockIdx.x);
  const int q = static_cast<int>(blockIdx.y);
  const int r = static_cast<int>(threadIdx.x) >> 4;
  const int d0 = (static_cast<int>(threadIdx.x) & 15) * 8;
  const int group = p.num_heads / p.kv_heads;
  // The split kernel waits for its predecessor before it lets this kernel launch, so the metadata are complete.
  const RequestRange range = GetRange(p, q);
  onnxruntime::cuda::PdlWait();
  // The successor (the o_proj projection) reads our output only after its own wait; letting it launch now overlaps
  // its launch and first weight prefetch with this merge.
  onnxruntime::cuda::PdlLaunchDependents();
  if (r >= group) {
    return;
  }
  MergeSplits<8>(p, range, q, hk, r, d0, group);
#endif
}

}  // namespace

bool PagedGqaDecodeSupported(int num_heads, int kv_heads, int head_size, int block_size) {
  if (kv_heads <= 0 || num_heads % kv_heads != 0) return false;
  const int group = num_heads / kv_heads;
  return head_size == kHead && (group == 8 || group == 16) && block_size >= kWarpKeys && block_size % kWarpKeys == 0;
}

int PagedGqaDecodeSplits(int tokens, int kv_heads, int max_kv_len, int local_window, int sm_count) {
  // About two CTAs per SM: more splits cost more in partials and the merge than they gain (H200, Muse Glimmer decode
  // after a 32K prompt: 64 splits 149.8, 128 splits 147.0, 256 splits 143.7 tok/s).
  const int bound = local_window > 0 ? std::min(max_kv_len, local_window + kWarpKeys) : max_kv_len;
  const int cta_tiles = std::max(1, (bound + kWarps * kWarpKeys - 1) / (kWarps * kWarpKeys));
  const int ctas = std::max(1, tokens * kv_heads);
  const int by_device = std::max(1, (2 * sm_count) / ctas);
  return std::clamp(std::min(cta_tiles, by_device), 1, kMaxSplits);
}

size_t PagedGqaDecodePartialOutBytes(int tokens, int kv_heads, int splits) {
  return splits <= 1 ? 0 : static_cast<size_t>(tokens) * kv_heads * splits * kRows * kHead * sizeof(float);
}

size_t PagedGqaDecodePartialMlBytes(int tokens, int kv_heads, int splits) {
  return splits <= 1 ? 0 : static_cast<size_t>(tokens) * kv_heads * splits * kRows * 2 * sizeof(float);
}

Status LaunchPagedGqaDecode(const PagedGqaDecodeParams& params, cudaStream_t stream) {
  ORT_RETURN_IF_NOT(PagedGqaDecodeSupported(params.num_heads, params.kv_heads, kHead, params.block_size),
                    "PagedGqaDecode: unsupported shape");
  ORT_RETURN_IF_NOT(params.num_splits >= 1 && params.num_splits <= kMaxSplits, "PagedGqaDecode: bad split count");
  ORT_RETURN_IF_NOT(params.num_splits == 1 || (params.partial_o != nullptr && params.partial_ml != nullptr),
                    "PagedGqaDecode: split partials were not allocated");
  ORT_RETURN_IF_NOT(PagedGqaDecodeAligned(params.query) && PagedGqaDecodeAligned(params.key_cache) &&
                        PagedGqaDecodeAligned(params.value_cache),
                    "PagedGqaDecode: the query and the KV cache must be 16-byte aligned");
  if (params.tokens == 0) {
    return Status::OK();
  }
  const dim3 grid(params.num_splits, params.kv_heads, params.tokens);
  if (params.int4) {
    static onnxruntime::cuda::CudaPerDeviceFlag int4_image;
    CUDA_RETURN_IF_ERROR(onnxruntime::cuda::LaunchKernelPdl(int4_image, PagedGqaDecodeKernel<true>, grid,
                                                            dim3(kThreads), 0, stream, params));
  } else {
    static onnxruntime::cuda::CudaPerDeviceFlag int8_image;
    CUDA_RETURN_IF_ERROR(onnxruntime::cuda::LaunchKernelPdl(int8_image, PagedGqaDecodeKernel<false>, grid,
                                                            dim3(kThreads), 0, stream, params));
  }
  if (params.num_splits > 1) {
    static onnxruntime::cuda::CudaPerDeviceFlag combine_image;
    CUDA_RETURN_IF_ERROR(onnxruntime::cuda::LaunchKernelPdl(combine_image, PagedGqaDecodeCombineKernel,
                                                            dim3(params.kv_heads, params.tokens), dim3(256), 0, stream,
                                                            params));
  }
  return Status::OK();
}

}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
