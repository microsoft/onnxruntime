// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// Tensor-core GEMV for FP16 / BF16 activations x symmetric group-32 INT4 weights in the SM80-interleaved layout
// (dispatcher_bf16_int4.cu and dispatcher_fp16_int4.cu instantiate it). Weights are dequantized like the CUTLASS
// fpA_intB dequantizer of the activation type: (code - 8) * scale, rounded to the activation type.
#pragma once

#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <type_traits>

#include "contrib_ops/cuda/llm/fpA_intB_gemv/fpA_intB_gemv.h"
#include "contrib_ops/cuda/llm/fpA_intB_gemv/int8_tc_gemv.cuh"
#include "contrib_ops/cuda/llm/moe_gemm/moe_gemv_tc.cuh"
#include "contrib_ops/cuda/math/swiglu_activation.cuh"
#include "core/providers/cuda/cu_inc/pdl.cuh"
#include "core/providers/cuda/cuda_per_device_flag.h"

namespace onnxruntime::llm::kernels::fpA_intB_gemv::int4_tc {

#if defined(__CUDACC__)

// Nibbles (Shift/4) and (Shift/4 + 4) of `w` become half2 {(c_lo - 8) * s, (c_hi - 8) * s}.
template <int Shift>
__device__ __forceinline__ uint32_t DequantPairFp16(uint32_t w, uint32_t scale2) {
  uint32_t v;
  const uint32_t x = (Shift == 0) ? w : (w >> Shift);
  // (x & 0x000F000F) | 0x64006400 == half2 {1024 + c_lo, 1024 + c_hi}
  asm("lop3.b32 %0, %1, %2, %3, %4;\n"
      : "=r"(v)
      : "r"(x), "n"(0x000F000F), "n"(0x64006400), "n"((0xf0 & 0xcc) | 0xaa));
  uint32_t r;
  // {-1032, -1032} in fp16: exact (c - 8).
  asm("add.rn.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(v), "r"(0xE408E408u));
  uint32_t d;
  asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(d) : "r"(r), "r"(scale2));
  return d;
}

// DequantPairOneFma for FP16: the nibble goes to mantissa bits 6..9 of 16 + c.
template <int Shift>
__device__ __forceinline__ uint32_t DequantPairOneFmaFp16(uint32_t w, uint32_t scale2, uint32_t offset2) {
  const uint32_t x = (Shift < 6) ? (w << (6 - Shift)) : (w >> (Shift - 6));
  uint32_t v;
  asm("lop3.b32 %0, %1, %2, %3, %4;\n"
      : "=r"(v)
      : "r"(x), "n"(0x03C003C0), "n"(0x4C004C00), "n"((0xf0 & 0xcc) | 0xaa));
  uint32_t d;
  asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(d) : "r"(v), "r"(scale2), "r"(offset2));
  return d;
}

__device__ __forceinline__ void MmaFp16(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                        uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
      "{%0, %1, %2, %3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}

// The same values as moe_tc::DequantPair<Shift> with one FMA instead of an FMA and a multiply: the nibble goes to mantissa
// bits 3..6 of 16 + c, and fma(16 + c, s, -24 s) rounds the exact (c - 8) * s once. `offset2` = {-24 s, -24 s} must be exact
// (OneFmaOffsetIsExact, Params::short_scales).
template <int Shift>
__device__ __forceinline__ uint32_t DequantPairOneFma(uint32_t w, uint32_t scale2, uint32_t offset2) {
  const uint32_t x = (Shift == 0) ? (w << 3) : (w >> (Shift - 3));
  uint32_t v;
  asm("lop3.b32 %0, %1, %2, %3, %4;\n"
      : "=r"(v)
      : "r"(x), "n"(0x00780078), "n"(0x41804180), "n"((0xf0 & 0xcc) | 0xaa));
  uint32_t d;
  asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(d) : "r"(v), "r"(scale2), "r"(offset2));
  return d;
}

// Dequantization, MMA and output rounding of one activation type.
template <typename T>
struct Ops;

template <>
struct Ops<__nv_bfloat16> {
  template <int Shift>
  static __device__ __forceinline__ uint32_t Dequant(uint32_t w, uint32_t scale2) {
    return moe_tc::DequantPair<Shift>(w, scale2);
  }
  static __device__ __forceinline__ void Mma(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                             uint32_t b0, uint32_t b1) {
    moe_tc::MmaBf16(d, a0, a1, a2, a3, b0, b1);
  }
  template <int Shift>
  static __device__ __forceinline__ uint32_t DequantOneFma(uint32_t w, uint32_t scale2, uint32_t offset2) {
    return DequantPairOneFma<Shift>(w, scale2, offset2);
  }
  static __device__ __forceinline__ uint32_t OneFmaOffset(uint32_t scale2) {
    return moe_tc::Bf16x2Mul(scale2, 0xC1C0C1C0u);  // -24
  }
  static __device__ __forceinline__ __nv_bfloat16 Out(float v) { return __float2bfloat16_rn(v); }
  static __device__ __forceinline__ float Round(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }
};

template <>
struct Ops<half> {
  template <int Shift>
  static __device__ __forceinline__ uint32_t Dequant(uint32_t w, uint32_t scale2) {
    return DequantPairFp16<Shift>(w, scale2);
  }
  static __device__ __forceinline__ void Mma(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                             uint32_t b0, uint32_t b1) {
    MmaFp16(d, a0, a1, a2, a3, b0, b1);
  }
  template <int Shift>
  static __device__ __forceinline__ uint32_t DequantOneFma(uint32_t w, uint32_t scale2, uint32_t offset2) {
    return DequantPairOneFmaFp16<Shift>(w, scale2, offset2);
  }
  static __device__ __forceinline__ uint32_t OneFmaOffset(uint32_t scale2) {
    uint32_t d;
    asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(d) : "r"(scale2), "r"(0xCE00CE00u));  // -24
    return d;
  }
  static __device__ __forceinline__ half Out(float v) { return __float2half_rn(v); }
  static __device__ __forceinline__ float Round(float v) { return __half2float(__float2half_rn(v)); }
};

// Whether -24 s is finite and exact in T: 3 s fits the significand, and 24 s does not overflow (FP16 scales above 2729 do).
__device__ __forceinline__ bool OneFmaOffsetIsExact(half s) {
  const float offset = 24.0f * __half2float(s);
  return __finitef(offset) && Ops<half>::Round(offset) == offset;
}
__device__ __forceinline__ bool OneFmaOffsetIsExact(__nv_bfloat16 s) {
  const float offset = 24.0f * __bfloat162float(s);
  return __finitef(offset) && Ops<__nv_bfloat16>::Round(offset) == offset;
}

// One MMA per eight-row tile over nibble Chunk of weight words 2 Pair and 2 Pair + 1 of the even (lo) and odd (hi) column:
// K offsets 32 t + 8 Chunk + 4 Pair + {0, 2} (+ 1) of the lane's 32-wide group. Its B fragment is the aligned register
// pair (2 Pair, 2 Pair + 1) of activation chunk Chunk, exactly as one 16-byte load returns it. Pairing words of two
// different chunks instead costs register moves to assemble every B fragment (13% of the instructions at 16 rows).
template <typename T, int Chunk, int Pair, int RowTiles, bool OneFma>
__device__ __forceinline__ void ChunkPairMma(float (&acc)[RowTiles][4], uint4 lo, uint4 hi, uint32_t scale_lo,
                                             uint32_t scale_hi, uint32_t offset_lo, uint32_t offset_hi,
                                             const uint4 (&x)[RowTiles][4]) {
  const auto dequant = [](uint32_t word, uint32_t scale2, uint32_t offset2) {
    if constexpr (OneFma) {
      return Ops<T>::template DequantOneFma<4 * Chunk>(word, scale2, offset2);
    } else {
      return Ops<T>::template Dequant<4 * Chunk>(word, scale2);
    }
  };
  const uint32_t a0 = dequant(moe_tc::Comp<2 * Pair>(lo), scale_lo, offset_lo);
  const uint32_t a1 = dequant(moe_tc::Comp<2 * Pair>(hi), scale_hi, offset_hi);
  const uint32_t a2 = dequant(moe_tc::Comp<2 * Pair + 1>(lo), scale_lo, offset_lo);
  const uint32_t a3 = dequant(moe_tc::Comp<2 * Pair + 1>(hi), scale_hi, offset_hi);
#pragma unroll
  for (int row_tile = 0; row_tile < RowTiles; ++row_tile) {
    Ops<T>::Mma(acc[row_tile], a0, a1, a2, a3, moe_tc::Comp<2 * Pair>(x[row_tile][Chunk]),
                moe_tc::Comp<2 * Pair + 1>(x[row_tile][Chunk]));
  }
}

// The even (lo) and odd (hi) column's 128-value K step against every eight-row tile. scale_lo / scale_hi hold the columns'
// scales twice.
template <typename T, int RowTiles, bool OneFma = false>
__device__ __forceinline__ void StepMma(float (&acc)[RowTiles][4], uint4 lo, uint4 hi, uint32_t scale_lo,
                                        uint32_t scale_hi, const uint4 (&x)[RowTiles][4]) {
  uint32_t offset_lo = 0;
  uint32_t offset_hi = 0;
  if constexpr (OneFma) {
    offset_lo = Ops<T>::OneFmaOffset(scale_lo);
    offset_hi = Ops<T>::OneFmaOffset(scale_hi);
  }
  ChunkPairMma<T, 0, 0, RowTiles, OneFma>(acc, lo, hi, scale_lo, scale_hi, offset_lo, offset_hi, x);
  ChunkPairMma<T, 0, 1, RowTiles, OneFma>(acc, lo, hi, scale_lo, scale_hi, offset_lo, offset_hi, x);
  ChunkPairMma<T, 1, 0, RowTiles, OneFma>(acc, lo, hi, scale_lo, scale_hi, offset_lo, offset_hi, x);
  ChunkPairMma<T, 1, 1, RowTiles, OneFma>(acc, lo, hi, scale_lo, scale_hi, offset_lo, offset_hi, x);
  ChunkPairMma<T, 2, 0, RowTiles, OneFma>(acc, lo, hi, scale_lo, scale_hi, offset_lo, offset_hi, x);
  ChunkPairMma<T, 2, 1, RowTiles, OneFma>(acc, lo, hi, scale_lo, scale_hi, offset_lo, offset_hi, x);
  ChunkPairMma<T, 3, 0, RowTiles, OneFma>(acc, lo, hi, scale_lo, scale_hi, offset_lo, offset_hi, x);
  ChunkPairMma<T, 3, 1, RowTiles, OneFma>(acc, lo, hi, scale_lo, scale_hi, offset_lo, offset_hi, x);
}

// moe_tc::LoadWeightsStreaming, but volatile: ptxas then keeps the weight loads in program order, which gives the main loop
// a better schedule.
__device__ __forceinline__ uint4 LoadWeights(const void* ptr) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr));
  return v;
}

// The short GEMM's lane mapping and dequantization, with Depth 128-wide K steps of weight and scale loads in flight
// per warp (the activations are L2 resident and are loaded just before use, so they cost no pipeline registers),
// ColTiles 16-column tiles per block sharing those activations, and a programmatic-dependent-launch prologue. The
// short GEMM keeps one step in flight, which leaves the DRAM-latency-bound 2..16-row projections at a third to half
// of the H200 bandwidth. Splits > 1 splits K across a thread block cluster (LaunchTcGemvSplit).
template <int ColTiles>
struct Stage {
  uint4 lo[ColTiles];  // column g of every column tile
  uint4 hi[ColTiles];  // column g + 8
  uint32_t sl[ColTiles];
  uint32_t sh[ColTiles];
};

template <typename T, int KWarps, int RowTiles, int ColTiles, int Depth, int MinBlocks, int Splits = 1, bool OneFma = false>
__global__ void __launch_bounds__(KWarps * 32, MinBlocks) Int4TcGemvKernel(
    const T* __restrict__ a, const uint8_t* __restrict__ w, const T* __restrict__ scales, T* __restrict__ out, int m,
    int n, int k, bool swiglu) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#if __CUDA_ARCH__ >= 900
  // The successor reads our output only after its own griddepcontrol.wait.
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int column = blockIdx.x * (16 * ColTiles) + g;
  const int all_steps = k / 128;
  const int split = Splits > 1 ? static_cast<int>(blockIdx.y) : 0;
  const int step_begin = split * all_steps / Splits;
  const int steps = (split + 1) * all_steps / Splits - step_begin;
  const int iters = warp < steps ? (steps - warp + KWarps - 1) / KWarps : 0;
  const int64_t row_bytes = 2LL * k;
  // Column tile c starts 16 columns (four interleaved rows) after tile c - 1.
  const uint8_t* w_base = w + (column / 4) * row_bytes + (column % 4) * 32 + (t >> 1) * 128 + (t & 1) * 16 +
                          256LL * (step_begin + warp);
  const T* s_base = scales + (4LL * (step_begin + warp) + t) * n + column;
  const T* a_base[RowTiles];
#pragma unroll
  for (int row_tile = 0; row_tile < RowTiles; ++row_tile) {
    a_base[row_tile] =
        a + static_cast<int64_t>(min(m - 1, 8 * row_tile + g)) * k + 128 * (step_begin + warp) + 32 * t;
  }

  Stage<ColTiles> st[Depth];
  const auto load_weights = [&](Stage<ColTiles>& s, int i) {
    const uint8_t* ptr = w_base + static_cast<int64_t>(i) * (KWarps * 256);
    const T* sp = s_base + static_cast<int64_t>(i) * (KWarps * 4) * n;
#pragma unroll
    for (int c = 0; c < ColTiles; ++c) {
      s.lo[c] = LoadWeights(ptr + 4 * c * row_bytes);
      s.hi[c] = LoadWeights(ptr + (4 * c + 2) * row_bytes);
      s.sl[c] = dense_tc::LoadScale(sp + 16 * c);
      s.sh[c] = dense_tc::LoadScale(sp + 16 * c + 8);
    }
  };
  float acc[ColTiles][RowTiles][4]{};
  const auto consume = [&](const Stage<ColTiles>& s, int i) {
    uint4 x[RowTiles][4];
#pragma unroll
    for (int row_tile = 0; row_tile < RowTiles; ++row_tile) {
      const T* ptr = a_base[row_tile] + static_cast<int64_t>(i) * (KWarps * 128);
#pragma unroll
      for (int j = 0; j < 4; ++j) x[row_tile][j] = dense_tc::LoadActivations(ptr + 8 * j);
    }
#pragma unroll
    for (int c = 0; c < ColTiles; ++c) {
      const uint32_t sl = __byte_perm(s.sl[c], 0, 0x1010);
      const uint32_t sh = __byte_perm(s.sh[c], 0, 0x1010);
      StepMma<T, RowTiles, OneFma>(acc[c], s.lo[c], s.hi[c], sl, sh, x);
    }
  };

  // The first stages' weights and scales stream in while the producer of the activations finishes. The launcher only
  // uses programmatic dependent launch when they are constants (Params::constant_weights).
#pragma unroll
  for (int s = 0; s < Depth; ++s) {
    if (s < iters) load_weights(st[s], s);
  }
#if __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
  // Every step of the main loop reloads its stage, so the loop body has no branch and ptxas can start those loads while
  // it still accumulates the step. A bound check per step costs 9% at 16 rows. The last Depth steps only consume.
  int i = 0;
  for (; i + 2 * Depth - 1 < iters; i += Depth) {
#pragma unroll
    for (int s = 0; s < Depth; ++s) {
      consume(st[s], i + s);
      load_weights(st[s], i + s + Depth);
    }
  }
#pragma unroll
  for (int s = 0; s < 2 * Depth - 1; ++s) {
    if (i + s < iters) {
      consume(st[s % Depth], i + s);
      if (s < Depth - 1 && i + s + Depth < iters) load_weights(st[s], i + s + Depth);
    }
  }

  // The sums of the warps, in rounds of as many tiles as fit into 48 KB, which is all that a block has on most devices.
  constexpr int kTiles = ColTiles * RowTiles;
  constexpr int kRound = Splits > 1 || kTiles <= 96 / KWarps ? kTiles : 64 / KWarps;
  __shared__ float4 partial[kRound][KWarps][32];
#pragma unroll
  for (int first = 0; first < kTiles; first += kRound) {
    if (first > 0) __syncthreads();
#pragma unroll
    for (int i = first; i < first + kRound && i < kTiles; ++i) {
      const float* v = acc[i / RowTiles][i % RowTiles];
      partial[i - first][warp][lane] = make_float4(v[0], v[1], v[2], v[3]);
    }
    __syncthreads();
    const auto block_sum = [&](int slot) {
      float4 sum = partial[slot][0][lane];
#pragma unroll
      for (int j = 1; j < KWarps; ++j) {
        const float4 p = partial[slot][j][lane];
        sum.x += p.x;
        sum.y += p.y;
        sum.z += p.z;
        sum.w += p.w;
      }
      return sum;
    };
#if __CUDA_ARCH__ >= 900
    if constexpr (Splits > 1) {
      // Every rank publishes its block sums. Rank 0 reads them after the first cluster barrier; the other ranks wait at
      // the second one, so their shared memory stays alive until rank 0 is done with it.
      for (int i = warp; i < kRound; i += KWarps) partial[i][0][lane] = block_sum(i);
      cooperative_groups::this_cluster().sync();
      if (cooperative_groups::this_cluster().block_rank() != 0) {
        cooperative_groups::this_cluster().sync();
        return;
      }
    }
#endif
    for (int i = warp; i < kRound && first + i < kTiles; i += KWarps) {
      const int tile = first + i;
      float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
      if constexpr (Splits > 1) {
#if __CUDA_ARCH__ >= 900
        sum = partial[i][0][lane];
#pragma unroll
        for (int r = 1; r < Splits; ++r) {
          const float4 p = *cooperative_groups::this_cluster().map_shared_rank(&partial[i][0][lane], r);
          sum.x += p.x;
          sum.y += p.y;
          sum.z += p.z;
          sum.w += p.w;
        }
#endif
      } else {
        sum = block_sum(i);
      }
      const int col = column + 16 * (tile / RowTiles);
      const int row = (tile % RowTiles) * 8 + 2 * t;
      if (swiglu) {
        // Blocks of 4 gate and 4 up columns: lane g < 4 holds gate columns g and g + 8 of this 16-column tile, and lane
        // g + 4 (16 lanes up) the matching up columns. Output columns 4 j + i are half-width rows of n / 2.
        const float up_x = __shfl_xor_sync(0xffffffffu, sum.x, 16);
        const float up_y = __shfl_xor_sync(0xffffffffu, sum.y, 16);
        const float up_z = __shfl_xor_sync(0xffffffffu, sum.z, 16);
        const float up_w = __shfl_xor_sync(0xffffffffu, sum.w, 16);
        if (g < 4) {
          const int half_n = n / 2;
          const int ocol = (col - g) / 2 + g;
          const auto act = [](float gate, float up) {
            return Ops<T>::Out(onnxruntime::contrib::cuda::SwiGluActivation<T>(Ops<T>::Round(gate), Ops<T>::Round(up),
                                                                               0.f, 1.f, 0.f));
          };
          if (row < m) {
            out[static_cast<int64_t>(row) * half_n + ocol] = act(sum.x, up_x);
            out[static_cast<int64_t>(row) * half_n + ocol + 4] = act(sum.z, up_z);
          }
          if (row + 1 < m) {
            out[static_cast<int64_t>(row + 1) * half_n + ocol] = act(sum.y, up_y);
            out[static_cast<int64_t>(row + 1) * half_n + ocol + 4] = act(sum.w, up_w);
          }
        }
        continue;
      }
      if (row < m) {
        out[static_cast<int64_t>(row) * n + col] = Ops<T>::Out(sum.x);
        out[static_cast<int64_t>(row) * n + col + 8] = Ops<T>::Out(sum.z);
      }
      if (row + 1 < m) {
        out[static_cast<int64_t>(row + 1) * n + col] = Ops<T>::Out(sum.y);
        out[static_cast<int64_t>(row + 1) * n + col + 8] = Ops<T>::Out(sum.w);
      }
    }
  }
#if __CUDA_ARCH__ >= 900
  if constexpr (Splits > 1) cooperative_groups::this_cluster().sync();
#endif
#endif
}

template <typename T, int KWarps, int RowTiles, int ColTiles, int Depth, int MinBlocks, bool OneFma = false>
bool LaunchTcGemv(const Params& p, cudaStream_t stream) {
  if constexpr (!OneFma) {
    if (p.short_scales) return LaunchTcGemv<T, KWarps, RowTiles, ColTiles, Depth, MinBlocks, true>(p, stream);
  }
  if (p.n % (16 * ColTiles)) return false;
  auto* const kernel = &Int4TcGemvKernel<T, KWarps, RowTiles, ColTiles, Depth, MinBlocks, 1, OneFma>;
  // The kernel has a body only for sm_80+. Reject an older image (for example compute_75 PTX JIT-compiled on a newer
  // device) so the caller falls back instead of returning success without writing the output.
  static onnxruntime::cuda::CudaPerDeviceFlag sm80_image;
  if (!sm80_image.Get([kernel](int /*device*/) { return onnxruntime::cuda::KernelImagesAtLeast(80, kernel); })) {
    return false;
  }
  const dim3 grid(p.n / (16 * ColTiles));
  const dim3 block(KWarps * 32);
  const auto* a = static_cast<const T*>(p.act);
  const auto* w = static_cast<const uint8_t*>(p.weight);
  const auto* scales = static_cast<const T*>(p.scales);
  auto* out = static_cast<T*>(p.out);
  if (!p.constant_weights) {
    // The kernel loads weights and scales before griddepcontrol.wait, so a runtime weight must not overlap its
    // producer: launch in plain stream order.
    kernel<<<grid, block, 0, stream>>>(a, w, scales, out, p.m, p.n, p.k, p.swiglu);
    return cudaGetLastError() == cudaSuccess;
  }
  static onnxruntime::cuda::CudaPerDeviceFlag image_flag;
  return onnxruntime::cuda::LaunchKernelPdl(image_flag, kernel, grid, block, 0, stream, a, w, scales, out, p.m, p.n,
                                            p.k, p.swiglu) == cudaSuccess;
}

// Split-K over clusters of Splits blocks along grid y (SM90): block rank r covers K steps
// [r * steps / Splits, (r + 1) * steps / Splits) of its column tiles, and rank 0 adds the other ranks' block sums from
// distributed shared memory in rank order (deterministic). False without launching when the device or the kernel
// image cannot run it.
template <typename T, int KWarps, int RowTiles, int ColTiles, int Depth, int MinBlocks, int Splits, bool OneFma = false>
bool LaunchTcGemvSplit(const Params& p, cudaStream_t stream) {
  static_assert(Splits > 1);
  if constexpr (!OneFma) {
    if (p.short_scales) {
      return LaunchTcGemvSplit<T, KWarps, RowTiles, ColTiles, Depth, MinBlocks, Splits, true>(p, stream);
    }
  }
  auto* kernel = Int4TcGemvKernel<T, KWarps, RowTiles, ColTiles, Depth, MinBlocks, Splits, OneFma>;
  static onnxruntime::cuda::CudaPerDeviceFlag image_flag;
  if (p.n % (16 * ColTiles) || p.device_sm < 90 ||
      !image_flag.Get([kernel](int device) { return onnxruntime::cuda::DeviceRunsSm90Kernels(device, kernel); })) {
    return false;
  }
  cudaLaunchConfig_t config = {};
  config.gridDim = dim3(p.n / (16 * ColTiles), Splits);
  config.blockDim = dim3(KWarps * 32);
  config.stream = stream;
  cudaLaunchAttribute attr[2];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = 1;
  attr[0].val.clusterDim.y = Splits;
  attr[0].val.clusterDim.z = 1;
  attr[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[1].val.programmaticStreamSerializationAllowed = 1;
  config.attrs = attr;
  // The kernel loads weights and scales before griddepcontrol.wait, so a runtime weight launches without PDL.
  config.numAttrs = onnxruntime::cuda::DensePdlEnabled() && p.constant_weights ? 2 : 1;
  if (cudaLaunchKernelEx(&config, kernel, static_cast<const T*>(p.act), static_cast<const uint8_t*>(p.weight),
                         static_cast<const T*>(p.scales), static_cast<T*>(p.out), p.m, p.n, p.k,
                         p.swiglu) != cudaSuccess) {
    static_cast<void>(cudaGetLastError());
    return false;
  }
  return true;
}

// Tile configurations by shape and row count (H200, cold weights streamed from DRAM, 36 configurations per shape, one-FMA
// dequantization; us per Muse Glimmer projection at 8 / 16 rows). ColTiles = 4 shares every activation load among 64
// columns, which matters most at 16 rows, where a step reads as many activation as weight bytes.
template <typename T, int RowTiles>
bool LaunchTcGemvRows(const Params& p, cudaStream_t stream) {
  // RTX 4090, 8 rows, cold weights: eight K-split warps with one step in flight are the fastest or within 1% of it for
  // every N from 512 to 248320 and reach 0.8 to 0.96 TB/s (N = 12288: 14.8 us, against 20.0 us of the scalar kernel).
  if constexpr (RowTiles == 1) {
    if (p.device_sm == 89) return LaunchTcGemv<T, 8, 1, 1, 1, 2>(p, stream);
  }
  const bool wide_tiles = (p.n % 64) == 0;
  // Two-way split-K over clusters of two blocks (SM90). A deep K (down, K = 19968) fills one block slot per SM better in
  // halves (23.6 / 28.5 us, against 24.4 / 30.4 us unsplit); q/k/v/gate (N = 8704) would leave four of 136 blocks to a
  // second wave (13.6 / 16.9 us, against 15.1 / 17.6 us).
  // A deeper and narrow one (eight feature layers of a drafter, 53248 to 2048) leaves half of the SMs idle in two parts: in
  // four parts it takes 33.5 / 38.1 us instead of 35.4 / 50.3 us.
  if (p.k >= 32768 && p.n <= 4096 && wide_tiles && LaunchTcGemvSplit<T, 8, RowTiles, 4, 1, 1, 4>(p, stream)) return true;
  if (p.k >= 16384 && wide_tiles) {
    if constexpr (RowTiles == 1) {
      if (LaunchTcGemvSplit<T, 8, RowTiles, 4, 1, 2, 2>(p, stream)) return true;
    } else {
      if (LaunchTcGemvSplit<T, 4, RowTiles, 4, 1, 2, 2>(p, stream)) return true;
    }
  }
  if (p.k > 4096 && p.k < 16384) {
    if (p.n >= 8192 && p.n < 16384 && wide_tiles && LaunchTcGemvSplit<T, 4, RowTiles, 4, 1, 3, 2>(p, stream)) return true;
    // A narrow N (a K/V or convolution-kernel projection, N = 1664 / 2048): sixteen K-split warps, since even one block per
    // SM leaves SMs idle (5.6 / 6.7 us at N = 2048).
    if (p.n <= 4096 && (p.n % 32) == 0) return LaunchTcGemv<T, 16, RowTiles, 2, 1, 1>(p, stream);
  }
  // LM head: two K-split warps and six blocks per SM (189 / 211 us, FP16).
  if (p.n >= 65536 && wide_tiles) return LaunchTcGemv<T, 2, RowTiles, 4, 1, 6>(p, stream);
  if constexpr (RowTiles == 1) {
    // Gate/up (N = 39936, 40.9 us); o (K = 4096, 6.5 us) and a drafter's q/k/v (N = 6144, 9.1 us).
    if (p.n >= 32768 && (p.n % 32) == 0) return LaunchTcGemv<T, 4, RowTiles, 2, 1, 5>(p, stream);
    if ((p.n % 32) == 0) return LaunchTcGemv<T, 8, RowTiles, 2, 1, 2>(p, stream);
  } else {
    // Gate/up (50.7 us); o (8.0 us) and a drafter's q/k/v (11.5 us).
    if (p.n >= 32768 && wide_tiles) return LaunchTcGemv<T, 4, RowTiles, 4, 1, 3>(p, stream);
    if (wide_tiles) return LaunchTcGemv<T, 8, RowTiles, 4, 1, 1>(p, stream);
    if ((p.n % 32) == 0) return LaunchTcGemv<T, 8, RowTiles, 2, 1, 2>(p, stream);
  }
  return LaunchTcGemv<T, 8, RowTiles, 1, 4, 2>(p, stream);
}

// The shapes and parameters the kernel implements, for any row count.
inline bool SupportedInt4TcGemv(const Params& p, KernelType type) {
  return p.type == type && p.device_sm >= 80 && p.m >= 1 && p.n >= 16 && p.n % 16 == 0 && p.k >= 128 &&
         p.k % 128 == 0 && p.groupsize == 32 && !p.zeros && !p.bias && !p.act_scale && !p.apply_alpha_in_advance &&
         p.alpha == 1.f && (reinterpret_cast<uintptr_t>(p.act) | reinterpret_cast<uintptr_t>(p.weight)) % 16 == 0;
}

// 1..16 rows; false without launching when the shape or the parameters are unsupported.
template <typename T>
bool LaunchInt4TcGemv(const Params& p, KernelType type, cudaStream_t stream) {
  if (!SupportedInt4TcGemv(p, type) || p.m > 16) return false;
  return p.m <= 8 ? LaunchTcGemvRows<T, 1>(p, stream) : LaunchTcGemvRows<T, 2>(p, stream);
}

// 17..32 rows on SM 9.0, with three or four row tiles: large draft trees, and the q/k/v of a drafter that projects the context
// rows of the last step together with its draft block. H200, us at 24 / 32 rows; the four projections of a Muse Glimmer layer
// take 131 / 158 us together, against about 220 / 235 us with the profiled CUTLASS tactics. A small K leaves the columns too
// little work per activation and stays with CUTLASS. False without launching when the shape or the parameters are unsupported.
template <typename T>
bool LaunchInt4TcGemvWide(const Params& p, KernelType type, cudaStream_t stream) {
  if (!SupportedInt4TcGemv(p, type) || p.device_sm != 90 || p.m <= 16 || p.m > 32 || p.n % 64 || p.k < 2048) return false;
  const bool three_tiles = p.m <= 24;
  // The feature projection of a drafter, 53248 to 2048, in four parts: 54.7 / 61.3, unsplit 84.5 / 103.5.
  if (p.k >= 32768 && p.n <= 4096 &&
      (three_tiles ? LaunchTcGemvSplit<T, 4, 3, 4, 1, 1, 4>(p, stream) : LaunchTcGemvSplit<T, 4, 4, 4, 1, 1, 4>(p, stream))) {
    return true;
  }
  // LM head of a drafter, N = 147456, K = 2048, FP16: 64.2 at 24 rows. At 32 rows it takes 106 and a CUTLASS GEMM 103.
  if (p.n >= 65536) return three_tiles && LaunchTcGemv<T, 2, 3, 4, 1, 6>(p, stream);
  // Gate/up, N = 39936: 65.9 / 78.7.
  if (p.n >= 32768) {
    return three_tiles ? LaunchTcGemv<T, 4, 3, 4, 1, 3>(p, stream) : LaunchTcGemv<T, 8, 4, 4, 1, 1>(p, stream);
  }
  if (p.k > 4096 && p.k < 16384) {
    // Down of a narrow drafter, N = 2048, K = 6144: 7.6 / 9.0, with the time of an ORT run.
    if (p.n <= 4096 && (three_tiles ? LaunchTcGemvSplit<T, 8, 3, 2, 1, 1, 2>(p, stream) : LaunchTcGemvSplit<T, 8, 4, 2, 1, 1, 2>(p, stream))) return true;
    // Q/K/V/gate, N = 8704: 20.1 / 27.1.
    if (p.n > 8192) {
      if (three_tiles && LaunchTcGemvSplit<T, 4, 3, 4, 1, 3, 2>(p, stream)) return true;
      return three_tiles ? LaunchTcGemv<T, 4, 3, 4, 1, 2>(p, stream) : LaunchTcGemv<T, 4, 4, 4, 1, 2>(p, stream);
    }
    // A drafter's q/k/v, N = 6144, K = 6656: 13.8 / 17.7.
    if (!three_tiles && LaunchTcGemvSplit<T, 4, 4, 4, 1, 2, 2>(p, stream)) return true;
  }
  if (p.k <= 4096) {
    // The projections of a narrow drafter (K = 2048, with the time of an ORT run): q/k/v, N = 4096, 5.3 / 6.1; gate/up,
    // N = 12288, 10.6 / 12.8. O, N = 2048, K = 4096, 6.9 / 8.2. CUTLASS takes 13 to 22 for them.
    if (p.n <= 4096) return three_tiles ? LaunchTcGemv<T, 8, 3, 2, 1, 1>(p, stream) : LaunchTcGemv<T, 8, 4, 2, 1, 1>(p, stream);
    if (p.k <= 2048) return three_tiles ? LaunchTcGemv<T, 4, 3, 4, 1, 2>(p, stream) : LaunchTcGemv<T, 4, 4, 4, 1, 2>(p, stream);
    if (!three_tiles && p.n > 8192) return false;  // not measured against CUTLASS
  }
  // Down, K = 19968: 35.2 / 40.8. O, K = 4096: 9.9 / 11.0.
  return three_tiles ? LaunchTcGemv<T, 8, 3, 4, 1, 1>(p, stream) : LaunchTcGemv<T, 8, 4, 4, 1, 1>(p, stream);
}

#endif  // defined(__CUDACC__)

}  // namespace onnxruntime::llm::kernels::fpA_intB_gemv::int4_tc
