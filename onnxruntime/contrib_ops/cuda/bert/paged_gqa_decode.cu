// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "contrib_ops/cuda/bert/paged_gqa_decode.h"
#include "contrib_ops/cuda/bert/paged_gqa_decode.cuh"

#include <cuda_fp16.h>

#include <algorithm>
#include <cfloat>
#include <cstdint>

#include "contrib_ops/cuda/math/nvfp4_terms.h"
#include "core/providers/cuda/cu_inc/pdl.cuh"
#include "core/providers/cuda/cuda_common.h"
#include "core/providers/cuda/cuda_per_device_flag.h"

namespace onnxruntime {
namespace contrib {
namespace cuda {

namespace {

using namespace paged_gqa;

constexpr int kWarps = 4;
constexpr int kThreads = kWarps * 32;
constexpr int kWarpKeys = 32;        // keys of one warp tile
constexpr int kVStride = kHead + 8;  // FP16 elements per shared V row (16-byte rows stay ldmatrix conflict free)
constexpr int kMaxSplits = 64;

// Warp tiles of one split: a multiple of the CTA's four warps.
__device__ __forceinline__ void SplitRange(const RequestRange& r, int splits, int split, int& begin, int& end) {
  const int first = r.lo / kWarpKeys;
  const int last = (r.hi + kWarpKeys - 1) / kWarpKeys;
  int per = (last - first + splits - 1) / splits;
  per = max(kWarps, (per + kWarps - 1) / kWarps * kWarps);
  begin = first + split * per;
  end = min(last, begin + per);
}

// Splits of a request range that hold at least one warp tile (SplitRange's begin < end): the CTAs that write a partial.
__device__ __forceinline__ int NonEmptySplits(const RequestRange& r, int splits) {
  const int total = (r.hi + kWarpKeys - 1) / kWarpKeys - r.lo / kWarpKeys;
  int per = (total + splits - 1) / splits;
  per = max(kWarps, (per + kWarps - 1) / kWarps * kWarps);
  return min(splits, (total + per - 1) / per);
}

// Merges the splits [0, nz) of query token q, KV head hk, row r (r < group), dimensions [d0, d0 + kDims), and writes
// the output with the epilogue. Every element is summed over the splits in split order. Every split below nz wrote its
// partial, so the loops need no per-split test, and loads are issued in rounds of several splits: the merge is a short
// chain of L2 round trips rather than one or two per split. `result` returns what was written.
template <int kDims>
__device__ __forceinline__ void MergeSplits(const PagedGqaDecodeParams& p, int nz, int q, int hk, int r, int d0,
                                            int group, float (&result)[kDims]) {
  // Splits whose partials are in flight at once: one round trip to L2 merges a window layer or an 8K-key global one.
  constexpr int kRound = 16;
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
  float m = -INFINITY;  // the maximum acc and l are relative to
  float l = 0.0f;
  float acc[kDims];
#pragma unroll
  for (int j = 0; j < kDims; ++j) acc[j] = 0.0f;
  for (int s0 = 0; s0 < nz; s0 += kRound) {
    float2 ml[kRound];
    float4 x[kRound][kDims / 4];
#pragma unroll
    for (int j = 0; j < kRound; ++j) {
      ml[j] = make_float2(-INFINITY, 0.0f);
      if (s0 + j < nz) {
        const int64_t part = (base + s0 + j) * kRows + r;
        ml[j] = __ldcg(reinterpret_cast<const float2*>(p.partial_ml) + part);
        const float4* src = reinterpret_cast<const float4*>(p.partial_o + part * kHead + d0);
#pragma unroll
        for (int i = 0; i < kDims / 4; ++i) x[j][i] = __ldcg(src + i);
      }
    }
    float round_max = m;
#pragma unroll
    for (int j = 0; j < kRound; ++j) round_max = fmaxf(round_max, ml[j].x);
    if (s0 > 0 && m != round_max) {
      const float f = m == -INFINITY ? 0.0f : Exp2(m - round_max);
      l *= f;
#pragma unroll
      for (int j = 0; j < kDims; ++j) acc[j] *= f;
    }
    m = round_max;
#pragma unroll
    for (int j = 0; j < kRound; ++j) {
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
    const __nv_bfloat16 rounded = __float2bfloat16_rn(o);
    p.output[out_off + j] = rounded;
    result[j] = __bfloat162float(rounded);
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

// Grid (kv heads, query tokens, group / 8), 256 threads: row r = 8 z + tid / 32 and dims [4 (tid % 32), +4) of a KV head.
template <int Terms>
__global__ void __launch_bounds__(256) PagedGqaDecodeCombineKernel(const PagedGqaDecodeParams p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const int hk = static_cast<int>(blockIdx.x);
  const int q = static_cast<int>(blockIdx.y);
  const int r = static_cast<int>(blockIdx.z) * 8 + (static_cast<int>(threadIdx.x) >> 5);
  const int d0 = (static_cast<int>(threadIdx.x) & 31) * 4;
  const int group = p.num_heads / p.kv_heads;
  // The split kernel waits for its predecessor before it lets this kernel launch, so the metadata are complete. The
  // mma.sync kernel's empty splits write no partial; every block of the wgmma kernel writes one.
  const int nz = p.wgmma ? p.num_splits : NonEmptySplits(GetRange(p, q), p.num_splits);
  onnxruntime::cuda::PdlWait();
  // The successor (the o_proj projection) reads our output only after its own wait; letting it launch now overlaps
  // its launch and first weight prefetch with this merge.
  onnxruntime::cuda::PdlLaunchDependents();
  float mine[4];
  MergeSplits<4>(p, nz, q, hk, r, d0, group, mine);
  if constexpr (Terms > 0) {
    // Two lanes hold the eight values that are encoded together.
    const bool even = (threadIdx.x & 1) == 0;
    float values[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float other = __shfl_xor_sync(0xffffffffu, mine[j], 1);
      values[j] = even ? mine[j] : other;
      values[4 + j] = even ? other : mine[j];
    }
    nvfp4_terms::Encode<Terms, 2>(values, *p.encoding_scale, p.encoded_output, q, ((hk * group + r) * kHead + d0) / 8,
                                  nvfp4_terms::TileRows(p.tokens), even);
    const int block = (blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x;
    nvfp4_terms::ZeroPadding<Terms>(p.encoded_output, p.tokens, p.num_heads * kHead, block * blockDim.x + threadIdx.x,
                                    gridDim.x * gridDim.y * gridDim.z * blockDim.x);
  }
#endif
}

}  // namespace

bool PagedGqaWgmmaBuilt() {
#if defined(COMPILE_HOPPER_TMA_GEMMS)  // defined when the 90a-only sources are built
  return true;
#else
  return false;
#endif
}

bool PagedGqaDecodeSupported(int num_heads, int kv_heads, int head_size, int block_size) {
  if (kv_heads <= 0 || num_heads % kv_heads != 0) return false;
  const int group = num_heads / kv_heads;
  return head_size == kHead && (group == 8 || group == 16) && block_size >= kWarpKeys && block_size % kWarpKeys == 0;
}

PagedGqaDecodePlan PlanPagedGqaDecode(int tokens, int num_heads, int kv_heads, int block_size, int max_kv_len,
                                      int local_window, bool int4, int device_sm, int sm_count, int wgmma_min_kv_len) {
#if defined(COMPILE_HOPPER_TMA_GEMMS)  // defined when the 90a-only sources are built
  if (device_sm == 90 && !int4 && local_window <= 0 && tokens > 1 && num_heads == kRows * kv_heads &&
      block_size % kPagedGqaVerifyTileKeys == 0 && wgmma_min_kv_len >= 0 && max_kv_len >= wgmma_min_kv_len) {
    // One block per SM, or two once every split has at least eight tiles (H200, Muse Glimmer; us with the merge, against
    // the mma.sync kernel): 16 tokens 23.0 (29.7) at 8K keys, 42.4 (76.7) at 32K and 95.0 (210.8) at 100K; 8 tokens
    // 19.7 (22.5), 33.0 (46.5) and 60.3 (114.8). The kernels tie at 4K keys.
    const int blocks = kv_heads * ((tokens + kPagedGqaVerifyBlockTokens - 1) / kPagedGqaVerifyBlockTokens);
    const int tiles = std::max(1, max_kv_len / kPagedGqaVerifyTileKeys);
    const int one_per_sm = std::max(1, sm_count / blocks);
    const int splits = tiles >= 8 * one_per_sm ? std::max(1, 2 * sm_count / blocks) : one_per_sm;
    return {std::clamp(std::min(splits, tiles), 2, kMaxSplits), true};
  }
#else
  static_cast<void>(num_heads);
  static_cast<void>(block_size);
  static_cast<void>(int4);
  static_cast<void>(device_sm);
  static_cast<void>(wgmma_min_kv_len);
#endif
  // About two CTAs per SM: more splits cost more in partials and the merge than they gain (H200, Muse Glimmer decode
  // after a 32K prompt: 64 splits 149.8, 128 splits 147.0, 256 splits 143.7 tok/s).
  const int bound = local_window > 0 ? std::min(max_kv_len, local_window + kWarpKeys) : max_kv_len;
  const int cta_tiles = std::max(1, (bound + kWarps * kWarpKeys - 1) / (kWarps * kWarpKeys));
  const int ctas = std::max(1, tokens * kv_heads);
  const int by_device = std::max(1, (2 * sm_count) / ctas);
  return {std::clamp(std::min(cta_tiles, by_device), 1, kMaxSplits), false};
}

size_t PagedGqaDecodePartialOutBytes(int tokens, int kv_heads, int splits) {
  return splits <= 1 ? 0 : static_cast<size_t>(tokens) * kv_heads * splits * kRows * kHead * sizeof(float);
}

size_t PagedGqaDecodePartialMlBytes(int tokens, int kv_heads, int splits) {
  return splits <= 1 ? 0 : static_cast<size_t>(tokens) * kv_heads * splits * kRows * 2 * sizeof(float);
}

bool PagedGqaDecodeCanEncode(const PagedGqaDecodePlan& plan, int tokens, int num_heads, int terms, int device_sm) {
  static onnxruntime::cuda::CudaPerDeviceFlag runs;
  return device_sm / 10 == 12 && plan.num_splits > 1 && nvfp4_terms::Bytes(tokens, num_heads * kHead, terms) != 0 &&
         runs.Get([](int /*device*/) {
           return onnxruntime::cuda::KernelImagesAtLeast(120, PagedGqaDecodeCombineKernel<3>);
         });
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
  if (params.wgmma) {
#if defined(COMPILE_HOPPER_TMA_GEMMS)
    ORT_RETURN_IF_NOT(params.num_splits > 1, "PagedGqaDecode: the wgmma kernel writes partials only");
    ORT_RETURN_IF_ERROR(LaunchPagedGqaVerifySm90(params, stream));
#else
    return ORT_MAKE_STATUS(ONNXRUNTIME, NOT_IMPLEMENTED, "PagedGqaDecode: built without the SM 9.0 kernels");
#endif
  } else if (params.int4) {
    static onnxruntime::cuda::CudaPerDeviceFlag int4_image;
    CUDA_RETURN_IF_ERROR(onnxruntime::cuda::LaunchKernelPdl(int4_image, PagedGqaDecodeKernel<true>, grid,
                                                            dim3(kThreads), 0, stream, params));
  } else {
    static onnxruntime::cuda::CudaPerDeviceFlag int8_image;
    CUDA_RETURN_IF_ERROR(onnxruntime::cuda::LaunchKernelPdl(int8_image, PagedGqaDecodeKernel<false>, grid,
                                                            dim3(kThreads), 0, stream, params));
  }
  if (params.num_splits > 1) {
    static onnxruntime::cuda::CudaPerDeviceFlag combine_images[3];
    const int variant = params.encoded_output == nullptr ? 0 : params.encoding_terms - 1;
    ORT_RETURN_IF_NOT(variant >= 0 && variant <= 2, "PagedGqaDecode: the output is encoded in 2 or 3 terms");
    const auto combine = variant == 0   ? PagedGqaDecodeCombineKernel<0>
                         : variant == 1 ? PagedGqaDecodeCombineKernel<2>
                                        : PagedGqaDecodeCombineKernel<3>;
    CUDA_RETURN_IF_ERROR(onnxruntime::cuda::LaunchKernelPdl(combine_images[variant], combine,
                                                            dim3(params.kv_heads, params.tokens,
                                                                 params.num_heads / params.kv_heads / 8),
                                                            dim3(256), 0, stream, params));
  }
  return Status::OK();
}

}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
