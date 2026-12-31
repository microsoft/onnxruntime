// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// Tensor-core (mma.sync.m16n8k16, BF16 inputs, FP32 accumulation) dense GEMV for BF16 activations and INT8
// symmetric group-wise weights in the SM80-interleaved layout of fpA_intB_gemv (ColumnMajorInterleaved, 64-wide K
// tiles, two real columns per interleaved row), for 1..8 activation rows.
//
// The scalar kernel in dispatcher.h is instruction-issue bound on the decode projections (ncu on the Qwen3.8 INT8
// in_proj, H200: ~11 thread instructions and an FMA pipe at 62% for ~30% of the DRAM bandwidth), because every weight
// is converted, scaled, repacked and multiplied once per activation row. Here the weights are the mma A operand and the
// (up to 8) activation rows the B operand, so each weight is dequantized once and reused across rows in the MMA.
//
// Mapping (per warp and 64-wide K tile; mma m16n8k16, so four mma per tile per 16 columns):
//   * A rows 0..15 are the 16 real columns of a column tile. Lane (g, t) owns columns g (row g) and g + 8 (row g + 8).
//   * Lane (g, t) loads, with one LDG.128 per column, the 16 consecutive K of the weight layout's chunk t of the tile.
//     Word w of that chunk converts to bf16x2 pairs holding logical K {2w, 2w + 1} and {2w + 8, 2w + 9}, which are the
//     k-slot pairs 2t.. and 2t + 8.. of mma number w. The contraction order inside an mma is free as long as A and B
//     agree, so the matching activation pairs are the words w and w + 4 of the 32 bytes the lane loads from row g
//     (B column g) at the same K.
//   * Warps split the K tiles (tile i of warp w is w + i * KWarps) and the partial sums are reduced through shared
//     memory in a fixed order.
//
// Dequantization. The stored byte is q = value + 128. Placed alone in a bf16 lane, the bits 0x00qq are exactly
// q * 2^-133 (bf16 subnormals continue linearly into the first normal binade, so this holds for all 0 <= q <= 255).
// One fma.rn.bf16x2 with 2^126 and -1 turns them into the exact (q - 128) / 128. For |scale| < 2^121, multiply
// the scale by 128 once per group scale, exactly even for subnormals, then multiply by the centered codes.
// Otherwise retain the original scale and multiply the centered codes by 128 first to avoid pre-scaling overflow.
// Both orders round (q - 128) * scale to bf16 once, with no post-accumulation unscaling.

#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "contrib_ops/cuda/llm/fpA_intB_gemv/overlap_launch.cuh"
#include "core/providers/cuda/cu_inc/programmatic_launch.cuh"

namespace onnxruntime::llm::kernels::fpA_intB_gemv {
namespace dense_tc {

constexpr int kMaxRows = 8;      // mma N
constexpr int kTileK = 64;       // K consumed per warp step
constexpr int kMmaColumns = 16;  // real columns per mma A tile

#if defined(__CUDACC__)

__device__ __forceinline__ uint4 LoadWeights(const void* ptr) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr));
  return v;
}

__device__ __forceinline__ uint4 LoadActivations(const void* ptr) {
  uint4 v;
  asm volatile("ld.global.v4.u32 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr));
  return v;
}

__device__ __forceinline__ uint32_t LoadScale(const void* ptr) {
  unsigned short v;
  asm volatile("ld.global.nc.u16 %0, [%1];\n" : "=h"(v) : "l"(ptr));
  return v;
}

__device__ __forceinline__ uint32_t Bf16x2Fma(uint32_t a, uint32_t b, uint32_t c) {
  uint32_t d;
  asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(c));
  return d;
}

__device__ __forceinline__ uint32_t Bf16x2Mul(uint32_t a, uint32_t b) {
  uint32_t d;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm("mul.rn.bf16x2 %0, %1, %2;\n" : "=r"(d) : "r"(a), "r"(b));
#else
  asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(0x80008000u));
#endif
  return d;
}

__device__ __forceinline__ void MmaBf16(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                        uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
      "{%0, %1, %2, %3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}

// bf16x2 {2^126, 2^126}, {-1, -1} and {128, 128}.
constexpr uint32_t kCodeScale = 0x7E807E80u;
constexpr uint32_t kMinusOne = 0xBF80BF80u;
constexpr uint32_t kScale128 = 0x43004300u;

struct DequantScale {
  uint32_t value;
  bool unscaled;
};

__device__ __forceinline__ DequantScale PrepareDequantScale(uint32_t scale) {
  const bool unscaled = (scale & 0x7FFFu) >= 0x7C00u;  // |scale| >= 2^121 or non-finite.
  const uint32_t pair = __byte_perm(scale, scale, 0x1010);
  return {unscaled ? pair : Bf16x2Mul(pair, kScale128), unscaled};
}

__device__ __forceinline__ uint32_t Dequant(uint32_t bytes, const DequantScale& scale) {
  const uint32_t centered = Bf16x2Fma(bytes, kCodeScale, kMinusOne);
  return Bf16x2Mul(scale.unscaled ? Bf16x2Mul(centered, kScale128) : centered, scale.value);
}

template <int ColTiles>
struct Stage {
  uint4 w[ColTiles][2];  // weights of column g and g + 8 of every column tile
  uint4 a[2];            // activation K 0..7 and 8..15 of the lane's chunk
  uint32_t s[ColTiles][2];
};

// Block: KWarps warps; ColTiles * 16 columns; every warp walks the K tiles w, w + KWarps, ... with Depth tiles of loads
// in flight.
template <int KWarps, int ColTiles, int GroupSize, int Depth, int MinBlocks>
__global__ void __launch_bounds__(KWarps * 32, MinBlocks)
    Int8TcGemvKernel(const __nv_bfloat16* __restrict__ act, const uint8_t* __restrict__ weight,
                     const __nv_bfloat16* __restrict__ scales, __nv_bfloat16* __restrict__ out, int m, int n, int k,
                     int prefetch) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
#if (__CUDA_ARCH__ >= 900)
  // Lets a programmatic-dependent-launch successor start and prefetch its constants while this kernel runs; it reads
  // our output only after griddepcontrol.wait. No-op for plain launches.
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
  static_assert(GroupSize == 32 || GroupSize == 64 || GroupSize == 128, "unsupported group size");

  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int col0 = blockIdx.x * (ColTiles * kMmaColumns);
  const int num_tiles = k / kTileK;
  const int iters = (num_tiles - warp + KWarps - 1) / KWarps;

  // An interleaved row holds the two real columns of a pair (k bytes each); inside a 64-wide K tile the two columns are
  // consecutive 64-byte segments, and a segment is four 16-byte chunks.
  const int64_t row_bytes = 2 * static_cast<int64_t>(k);
  const uint8_t* w_base =
      weight + ((col0 >> 1) + (g >> 1)) * row_bytes + (g & 1) * 64 + t * 16 + warp * 128;
  const __nv_bfloat16* s_base = scales + col0 + g;
  const bool act_valid = g < m;
  const __nv_bfloat16* ap = act + static_cast<int64_t>(g) * k + warp * kTileK + t * 16;

  Stage<ColTiles> st[Depth];

  // Weights and scales are constants; activations are produced by the preceding kernel.
  auto load_constants = [&](Stage<ColTiles>& s, int i) {
    const int tile = warp + i * KWarps;
    const uint8_t* w_tile = w_base + static_cast<int64_t>(i) * (KWarps * 128);
#pragma unroll
    for (int ct = 0; ct < ColTiles; ++ct) {
      const uint8_t* w_ct = w_tile + static_cast<int64_t>(ct * 8) * row_bytes;
      s.w[ct][0] = LoadWeights(w_ct);
      s.w[ct][1] = LoadWeights(w_ct + 4 * row_bytes);
    }
    const int64_t group_row = static_cast<int64_t>((tile * kTileK + t * 16) / GroupSize) * n;
    const __nv_bfloat16* s_row = s_base + group_row;
#pragma unroll
    for (int ct = 0; ct < ColTiles; ++ct) {
      s.s[ct][0] = LoadScale(s_row + ct * kMmaColumns);
      s.s[ct][1] = LoadScale(s_row + ct * kMmaColumns + 8);
    }
  };
  auto load_activations = [&](Stage<ColTiles>& s, int i) {
    if (act_valid) {
      s.a[0] = LoadActivations(ap + static_cast<int64_t>(i) * (KWarps * kTileK));
      s.a[1] = LoadActivations(ap + static_cast<int64_t>(i) * (KWarps * kTileK) + 8);
    } else {
      s.a[0] = make_uint4(0, 0, 0, 0);
      s.a[1] = make_uint4(0, 0, 0, 0);
    }
  };
  auto load = [&](Stage<ColTiles>& s, int i) {
    load_constants(s, i);
    load_activations(s, i);
  };

  float acc[2][ColTiles][4];
#pragma unroll
  for (int j = 0; j < 2; ++j) {
#pragma unroll
    for (int ct = 0; ct < ColTiles; ++ct) {
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        acc[j][ct][c] = 0.f;
      }
    }
  }

  auto consume = [&](const Stage<ColTiles>& s) {
    const uint32_t b0[4] = {s.a[0].x, s.a[0].y, s.a[0].z, s.a[0].w};
    const uint32_t b1[4] = {s.a[1].x, s.a[1].y, s.a[1].z, s.a[1].w};
#pragma unroll
    for (int ct = 0; ct < ColTiles; ++ct) {
      const DequantScale sc[2] = {PrepareDequantScale(s.s[ct][0]), PrepareDequantScale(s.s[ct][1])};
      const uint32_t wl[4] = {s.w[ct][0].x, s.w[ct][0].y, s.w[ct][0].z, s.w[ct][0].w};
      const uint32_t wh[4] = {s.w[ct][1].x, s.w[ct][1].y, s.w[ct][1].z, s.w[ct][1].w};
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        // Bytes {0, 2} of a word are logical K {2w, 2w + 1}; bytes {1, 3} are {2w + 8, 2w + 9}.
        const uint32_t a0 = Dequant(__byte_perm(wl[w], 0u, 0x4240), sc[0]);
        const uint32_t a2 = Dequant(__byte_perm(wl[w], 0u, 0x4341), sc[0]);
        const uint32_t a1 = Dequant(__byte_perm(wh[w], 0u, 0x4240), sc[1]);
        const uint32_t a3 = Dequant(__byte_perm(wh[w], 0u, 0x4341), sc[1]);
        MmaBf16(acc[w & 1][ct], a0, a1, a2, a3, b0[w], b1[w]);
      }
    }
  };

  // Under programmatic dependent launch the first stages' weights stream in while the producer of the activations
  // finishes (the launcher uses PDL only for constant weights); griddepcontrol.wait is a no-op for a plain launch.
#pragma unroll
  for (int s = 0; s < Depth; ++s) {
    if (s < iters) {
      load_constants(st[s], s);
    }
  }
  // The weights of the next `distance` steps are requested for the L2 cache, which keeps more of them in flight than
  // the registers can hold. Requesting all of them at once would delay the loads of the kernels that still run. A line
  // holds one K tile of a column pair.
  const int distance = min(prefetch, iters);
  const auto prefetch_weights = [&](int i) {
    if (t == 0 && (g & 1) == 0 && i < iters) {
#pragma unroll
      for (int ct = 0; ct < ColTiles; ++ct) {
        const uint8_t* w_ct =
            w_base + static_cast<int64_t>(i) * (KWarps * 128) + static_cast<int64_t>(ct * 8) * row_bytes;
        onnxruntime::cuda::PrefetchL2(w_ct);
        onnxruntime::cuda::PrefetchL2(w_ct + 4 * row_bytes);
      }
    }
  };
  for (int i = Depth; i < Depth + distance; ++i) prefetch_weights(i);
#if (__CUDA_ARCH__ >= 900)
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
#pragma unroll
  for (int s = 0; s < Depth; ++s) {
    if (s < iters) {
      load_activations(st[s], s);
    }
  }
  for (int base = 0; base < iters; base += Depth) {
#pragma unroll
    for (int s = 0; s < Depth; ++s) {
      const int i = base + s;
      if (i < iters) {
        consume(st[s]);
        if (i + Depth < iters) {
          load(st[s], i + Depth);
          if (distance > 0) prefetch_weights(i + Depth + distance);
        }
      }
    }
  }

  __shared__ float4 reduce[KWarps * ColTiles * 32];
#pragma unroll
  for (int ct = 0; ct < ColTiles; ++ct) {
    reduce[(warp * ColTiles + ct) * 32 + lane] = make_float4(acc[0][ct][0] + acc[1][ct][0], acc[0][ct][1] + acc[1][ct][1],
                                                             acc[0][ct][2] + acc[1][ct][2], acc[0][ct][3] + acc[1][ct][3]);
  }
  __syncthreads();
  if (threadIdx.x < ColTiles * 32) {
    const int ct = threadIdx.x >> 5;
    const int ln = threadIdx.x & 31;
    float4 sum = reduce[ct * 32 + ln];
#pragma unroll
    for (int w = 1; w < KWarps; ++w) {
      const float4 v = reduce[(w * ColTiles + ct) * 32 + ln];
      sum.x += v.x;
      sum.y += v.y;
      sum.z += v.z;
      sum.w += v.w;
    }
    // D[row][col]: c0, c1 = (row g, rows' tokens 2t, 2t + 1), c2, c3 = (row g + 8, tokens 2t, 2t + 1).
    const int col_lo = col0 + ct * kMmaColumns + (ln >> 2);
    const int tok = 2 * (ln & 3);
    if (tok < m) {
      out[static_cast<int64_t>(tok) * n + col_lo] = __float2bfloat16_rn(sum.x);
      out[static_cast<int64_t>(tok) * n + col_lo + 8] = __float2bfloat16_rn(sum.z);
    }
    if (tok + 1 < m) {
      out[static_cast<int64_t>(tok + 1) * n + col_lo] = __float2bfloat16_rn(sum.y);
      out[static_cast<int64_t>(tok + 1) * n + col_lo + 8] = __float2bfloat16_rn(sum.w);
    }
  }
#endif
}

struct LaunchConfig {
  int k_warps;  // 0 if nothing was launched
  int depth;
  int blocks_per_sm;  // blocks per SM that the launch bound guarantees
  bool overlap;       // whether the kernel may overlap the previous one
};

// How a launch may overlap the previous kernel of the stream. The kernel loads weights and scales before it waits for that
// one, so these must be constants (Params::CanLoadWeightsEarly).
enum class Overlap {
  kNever,
  kIfAvailable,
  kRequired,  // nothing is launched if the kernel cannot overlap the previous one
};

template <int KWarps, int ColTiles, int GroupSize, int Depth, int MinBlocks = 1>
inline LaunchConfig LaunchInt8TcGemv(const __nv_bfloat16* act, const uint8_t* weight, const __nv_bfloat16* scales,
                                     __nv_bfloat16* out, int m, int n, int k, cudaStream_t stream, Overlap overlap,
                                     int prefetch) {
  auto* const kernel = &Int8TcGemvKernel<KWarps, ColTiles, GroupSize, Depth, MinBlocks>;
  if (!onnxruntime::cuda::KernelImagesAtLeast(80, kernel)) {
    return {};
  }
  const dim3 grid(n / (ColTiles * kMmaColumns));
  const dim3 block(KWarps * 32);
  bool overlaps =
      overlap != Overlap::kNever && CanOverlap<Int8TcGemvKernel<KWarps, ColTiles, GroupSize, Depth, MinBlocks>>();
  if (overlaps) {
    onnxruntime::cuda::PreferSharedMemory<Int8TcGemvKernel<KWarps, ColTiles, GroupSize, Depth, MinBlocks>>();
    overlaps = TryLaunchOverlapping(kernel, grid, block, stream, act, weight, scales, out, m, n, k, prefetch);
  }
  if (!overlaps) {
    if (overlap == Overlap::kRequired) {
      return {};
    }
    kernel<<<grid, block, 0, stream>>>(act, weight, scales, out, m, n, k, /*prefetch=*/0);
    if (cudaGetLastError() != cudaSuccess) {
      return {};
    }
  }
  return {KWarps, Depth, MinBlocks, overlaps};
}

// Picks the launch configuration from the grid size (n / 16 blocks). The kernel is DRAM-latency bound at decode batch
// sizes: a second, partly filled wave costs a full block latency, and too few warps per SM leave the memory system
// idle. So the configuration with the fewest blocks per SM that still holds the whole grid in one wave is used (more
// warps and deeper loads per SM the smaller the grid):
//   blocks <= SMs, 2048 < K <= 4096: 8 warps, depth 8, 1 block/SM: a block requests all of its weights at once;
//   blocks <= 2 * SMs: 8 warps, depth 4, 2 blocks/SM;  <= 3 * SMs: 8 warps, depth 2, 3 blocks/SM;
//   <= 4 * SMs: 8 warps, depth 2, 4 blocks/SM;  <= 7 * SMs: 4 warps, 1 col tile, depth 2, 7 blocks/SM (avoids
//   fractional-wave SM imbalance when N/32 sits near ~2.2-3.5 blocks/SM, e.g. Qwen4 GDN qkvz on 170-SM GPUs).
// Beyond that, a 4-warp kernel covering two column tiles per block (5 blocks/SM) is used when N is a multiple of 32 and
// the single-column-tile grid would launch at least 32 blocks per SM (e.g. LM head). Remaining grids use the
// single-column-tile 4-warp kernel at 8 blocks/SM. MinBlocks sets the occupancy target for the launch bounds.
// H200 (132 SMs), K = 2560 .. 6144, M = 8: the picks stay within about 5% of the best of the candidate
// configurations; the legacy scalar kernel is 1.3 - 2.0x slower.
template <int GroupSize>
inline LaunchConfig LaunchInt8TcGemvAuto(const __nv_bfloat16* act, const uint8_t* weight, const __nv_bfloat16* scales,
                                         __nv_bfloat16* out, int m, int n, int k, int sm_count, cudaStream_t stream,
                                         Overlap overlap, int prefetch) {
  const int64_t blocks = n / kMmaColumns;
  if (blocks <= sm_count && k > 32 * kTileK && k <= 64 * kTileK) {
    if (!LaunchInt8TcGemv<8, 1, GroupSize, 8, 1>(act, weight, scales, out, m, n, k, programmatic, prefetch, stream))
      return {0, 0, 0};
    return {8, 8, 1};
  }
  if (blocks <= 2 * sm_count) {
    return LaunchInt8TcGemv<8, 1, GroupSize, 4, 2>(act, weight, scales, out, m, n, k, stream, overlap, prefetch);
  }
  if (blocks <= 3 * sm_count) {
    return LaunchInt8TcGemv<8, 1, GroupSize, 2, 3>(act, weight, scales, out, m, n, k, stream, overlap, prefetch);
  }
  if (blocks <= 4 * sm_count) {
    return LaunchInt8TcGemv<8, 1, GroupSize, 2, 4>(act, weight, scales, out, m, n, k, stream, overlap, prefetch);
  }
  if (blocks <= 7 * sm_count) {
    return LaunchInt8TcGemv<4, 1, GroupSize, 2, 7>(act, weight, scales, out, m, n, k, stream, overlap, prefetch);
  }
  if ((n % (2 * kMmaColumns)) == 0 && blocks >= 32 * sm_count) {
    return LaunchInt8TcGemv<4, 2, GroupSize, 2, 5>(act, weight, scales, out, m, n, k, stream, overlap, prefetch);
  }
  return LaunchInt8TcGemv<4, 1, GroupSize, 2, 8>(act, weight, scales, out, m, n, k, stream, overlap, prefetch);
}

#endif  // defined(__CUDACC__)

}  // namespace dense_tc
}  // namespace onnxruntime::llm::kernels::fpA_intB_gemv
