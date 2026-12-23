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
// bits 3..6 of 16 + c, and fma(16 + c, s, -24 s) rounds the exact (c - 8) * s once. `offset2` = {-24 s, -24 s} must be exact,
// that is 3 s must fit BF16's 8 significant bits (Params::short_scales).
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
  static __device__ __forceinline__ half Out(float v) { return __float2half_rn(v); }
  static __device__ __forceinline__ float Round(float v) { return __half2float(__float2half_rn(v)); }
};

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
      return DequantPairOneFma<4 * Chunk>(word, scale2, offset2);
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
    offset_lo = moe_tc::Bf16x2Mul(scale_lo, 0xC1C0C1C0u);  // -24
    offset_hi = moe_tc::Bf16x2Mul(scale_hi, 0xC1C0C1C0u);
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

// The short GEMM's lane mapping and dequantization, with Depth 128-wide K steps of weight and scale loads in flight
// per warp (the activations are L2 resident and are loaded just before use, so they cost no pipeline registers,
// unless ActInStage loads each step's activations with its weights, Depth steps ahead),
// ColTiles 16-column tiles per block sharing those activations, and a programmatic-dependent-launch prologue. The
// short GEMM keeps one step in flight, which leaves the DRAM-latency-bound 2..16-row projections at a third to half
// of the H200 bandwidth. Splits > 1 splits K across a thread block cluster (LaunchTcGemvSplit).
template <int ColTiles, int RowTiles, bool ActInStage>
struct Stage {
  uint4 lo[ColTiles];  // column g of every column tile
  uint4 hi[ColTiles];  // column g + 8
  uint32_t sl[ColTiles];
  uint32_t sh[ColTiles];
  uint4 x[ActInStage ? RowTiles : 1][ActInStage ? 4 : 1];  // the step's activations when ActInStage
};

template <typename T, int KWarps, int RowTiles, int ColTiles, int Depth, int MinBlocks, bool ActInStage = false,
          int Splits = 1, bool OneFma = false>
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

  using StageT = Stage<ColTiles, RowTiles, ActInStage>;
  StageT st[Depth];
  auto load_activations = [&](uint4(&x)[RowTiles][4], int i) {
#pragma unroll
    for (int row_tile = 0; row_tile < RowTiles; ++row_tile) {
      const T* ptr = a_base[row_tile] + static_cast<int64_t>(i) * (KWarps * 128);
#pragma unroll
      for (int j = 0; j < 4; ++j) x[row_tile][j] = dense_tc::LoadActivations(ptr + 8 * j);
    }
  };
  auto load_weights = [&](StageT& s, int i) {
    const uint8_t* ptr = w_base + static_cast<int64_t>(i) * (KWarps * 256);
    const T* sp = s_base + static_cast<int64_t>(i) * (KWarps * 4) * n;
#pragma unroll
    for (int c = 0; c < ColTiles; ++c) {
      s.lo[c] = moe_tc::LoadWeightsStreaming(ptr + 4 * c * row_bytes);
      s.hi[c] = moe_tc::LoadWeightsStreaming(ptr + (4 * c + 2) * row_bytes);
      s.sl[c] = dense_tc::LoadScale(sp + 16 * c);
      s.sh[c] = dense_tc::LoadScale(sp + 16 * c + 8);
    }
  };
  auto load = [&](StageT& s, int i) {
    load_weights(s, i);
    if constexpr (ActInStage) load_activations(s.x, i);
  };
  float acc[ColTiles][RowTiles][4]{};
  auto consume = [&](const StageT& s, int i) {
    uint4 x_now[RowTiles][4];
    if constexpr (!ActInStage) load_activations(x_now, i);
    const auto& x = [&]() -> const uint4(&)[RowTiles][4] {
      if constexpr (ActInStage) {
        return s.x;
      } else {
        return x_now;
      }
    }();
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
  if constexpr (ActInStage) {
#pragma unroll
    for (int s = 0; s < Depth; ++s) {
      if (s < iters) load_activations(st[s].x, s);
    }
  }
  for (int base = 0; base < iters; base += Depth) {
#pragma unroll
    for (int s = 0; s < Depth; ++s) {
      const int i = base + s;
      if (i < iters) {
        consume(st[s], i);
        if (i + Depth < iters) load(st[s], i + Depth);
      }
    }
  }

  __shared__ float4 partial[ColTiles * RowTiles][KWarps][32];
#pragma unroll
  for (int c = 0; c < ColTiles; ++c) {
#pragma unroll
    for (int row_tile = 0; row_tile < RowTiles; ++row_tile) {
      const float* v = acc[c][row_tile];
      partial[c * RowTiles + row_tile][warp][lane] = make_float4(v[0], v[1], v[2], v[3]);
    }
  }
  __syncthreads();
  const auto block_sum = [&](int tile) {
    float4 sum = partial[tile][0][lane];
#pragma unroll
    for (int i = 1; i < KWarps; ++i) {
      const float4 p = partial[tile][i][lane];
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
    for (int tile = warp; tile < ColTiles * RowTiles; tile += KWarps) partial[tile][0][lane] = block_sum(tile);
    cooperative_groups::this_cluster().sync();
    if (cooperative_groups::this_cluster().block_rank() != 0) {
      cooperative_groups::this_cluster().sync();
      return;
    }
  }
#endif
  for (int tile = warp; tile < ColTiles * RowTiles; tile += KWarps) {
    float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
    if constexpr (Splits > 1) {
#if __CUDA_ARCH__ >= 900
      sum = partial[tile][0][lane];
#pragma unroll
      for (int r = 1; r < Splits; ++r) {
        const float4 p = *cooperative_groups::this_cluster().map_shared_rank(&partial[tile][0][lane], r);
        sum.x += p.x;
        sum.y += p.y;
        sum.z += p.z;
        sum.w += p.w;
      }
#endif
    } else {
      sum = block_sum(tile);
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
#if __CUDA_ARCH__ >= 900
  if constexpr (Splits > 1) cooperative_groups::this_cluster().sync();
#endif
#endif
}

template <typename T, int KWarps, int RowTiles, int ColTiles, int Depth, int MinBlocks, bool ActInStage = false,
          bool OneFma = false>
bool LaunchTcGemv(const Params& p, cudaStream_t stream) {
  if constexpr (std::is_same_v<T, __nv_bfloat16> && !OneFma) {
    if (p.short_scales) return LaunchTcGemv<T, KWarps, RowTiles, ColTiles, Depth, MinBlocks, ActInStage, true>(p, stream);
  }
  if (p.n % (16 * ColTiles)) return false;
  auto* const kernel = &Int4TcGemvKernel<T, KWarps, RowTiles, ColTiles, Depth, MinBlocks, ActInStage, 1, OneFma>;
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
template <typename T, int KWarps, int RowTiles, int ColTiles, int Depth, int MinBlocks, bool ActInStage, int Splits,
          bool OneFma = false>
bool LaunchTcGemvSplit(const Params& p, cudaStream_t stream) {
  static_assert(Splits > 1);
  if constexpr (std::is_same_v<T, __nv_bfloat16> && !OneFma) {
    if (p.short_scales) {
      return LaunchTcGemvSplit<T, KWarps, RowTiles, ColTiles, Depth, MinBlocks, ActInStage, Splits, true>(p, stream);
    }
  }
  auto* kernel = Int4TcGemvKernel<T, KWarps, RowTiles, ColTiles, Depth, MinBlocks, ActInStage, Splits, OneFma>;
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

// Tile configurations by shape and row count (H200, cold weights streamed from DRAM, 33 configurations per shape; us per
// Muse Glimmer projection at 8 / 16 rows).
template <typename T, int RowTiles>
bool LaunchTcGemvRows(const Params& p, cudaStream_t stream) {
  // A deep K (down, K = 19968) on SM90: two-way split-K over clusters of two blocks with four 16-column tiles each.
  // Sharing every activation load across twice the columns halves the L2 activation reads per weight byte, and the
  // grid stays at 208 blocks of 8 warps, two per SM, in one wave (26.7 / 32.0 us, against 28.7 / 35.4 us for the best
  // unsplit configuration). At 9..16 rows the step's activations are loaded with its weights. Both configurations
  // split K the same way and add the partial sums in the same order, so a row's result does not depend on the row
  // count.
  if (p.k >= 16384 && (p.n % 64) == 0) {
    if constexpr (RowTiles == 1) {
      if (LaunchTcGemvSplit<T, 8, RowTiles, 4, 1, 2, false, 2>(p, stream)) return true;
    } else {
      if (LaunchTcGemvSplit<T, 8, RowTiles, 4, 1, 2, true, 2>(p, stream)) return true;
    }
  }
  // A narrow N (a K/V or convolution-kernel projection, N = 1664 / 2048): sixteen K-split warps, since even one block
  // per SM leaves SMs idle (6.2 / 7.8 us at N = 2048, against 6.8 / 8.7 us).
  if (p.k > 4096 && p.k < 16384 && p.n <= 4096 && (p.n % 32) == 0) {
    return LaunchTcGemv<T, 16, RowTiles, 2, 1, 1>(p, stream);
  }
  if constexpr (RowTiles == 1) {
    // 2..8 rows. LM head: four K-split warps over 64 columns (199 us); gate/up (N = 39936): 32 columns, two steps in
    // flight and four blocks per SM (46.4 us), or eight warps over 64 columns with one-FMA dequantization (45.3 us);
    // q/k/v/gate (K = 6656): eight warps and three blocks per SM (14.0 us).
    if (p.n >= 65536 && (p.n % 64) == 0) return LaunchTcGemv<T, 4, RowTiles, 4, 1, 3>(p, stream);
    if (p.short_scales && p.n >= 32768 && (p.n % 64) == 0) return LaunchTcGemv<T, 8, RowTiles, 4, 1, 1>(p, stream);
    if (p.n >= 32768 && (p.n % 32) == 0) return LaunchTcGemv<T, 4, RowTiles, 2, 2, 4>(p, stream);
    if (p.k > 4096 && p.k < 16384 && (p.n % 32) == 0) return LaunchTcGemv<T, 8, RowTiles, 2, 1, 3>(p, stream);
  }
  if constexpr (RowTiles == 2) {
    // 9..16 rows (a 16-token speculative verify step) read twice the activations per weight byte, so more columns share
    // them. LM head and gate/up: four K-split warps over 64 columns (239 and 55.2 us). q/k/v/gate (N = 8704): the same
    // tiles with K split two ways over a cluster (18.4 us, against 20.9 us unsplit). Without the cluster split, a deep
    // K (down) takes eight K-split warps with the step's activations loaded with its weights.
    if (p.n >= 32768 && (p.n % 64) == 0) return LaunchTcGemv<T, 4, RowTiles, 4, 1, 2>(p, stream);
    if (p.k >= 16384 && (p.n % 32) == 0) return LaunchTcGemv<T, 8, RowTiles, 2, 1, 2, true>(p, stream);
    if (p.k > 4096 && p.n >= 8192 && p.n < 16384) {
      if ((p.n % 64) == 0 && LaunchTcGemvSplit<T, 4, RowTiles, 4, 1, 3, false, 2>(p, stream)) return true;
      if ((p.n % 32) == 0) return LaunchTcGemv<T, 4, RowTiles, 2, 3, 3>(p, stream);
    }
    // o (K = 4096) and a drafter's q/k/v (N = 6144): 9.5 and 14.0 us.
    if ((p.n % 32) == 0) return LaunchTcGemv<T, 8, RowTiles, 2, 1, 2>(p, stream);
  }
  // Default (o and an unsplit down at 2..8 rows): 8 warps, two column tiles, two steps in flight.
  if ((p.n % 32) == 0) return LaunchTcGemv<T, 8, RowTiles, 2, 2, 2>(p, stream);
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

// 17..32 rows of a narrow, mid-K projection: a speculative drafter projects its query block together with the context rows
// of the last step (q/k/v, N = 6144, K = 6656). H200, us at 20 / 24 / 32 rows: 16.1 / 16.7 / 18.6, against about 30 for
// the profiled CUTLASS tactic; wider projections are not faster than CUTLASS above 16 rows. False without launching when
// the shape or the parameters are unsupported.
template <typename T>
bool LaunchInt4TcGemvWide(const Params& p, KernelType type, cudaStream_t stream) {
  if (!SupportedInt4TcGemv(p, type) || p.device_sm != 90 || p.m <= 16 || p.m > 32 || p.n > 8192 || p.n % 64 ||
      p.k <= 4096 || p.k >= 16384 || p.swiglu) {
    return false;
  }
  return p.m <= 24 ? LaunchTcGemv<T, 8, 3, 2, 2, 2>(p, stream) : LaunchTcGemv<T, 8, 4, 4, 1, 1>(p, stream);
}

#endif  // defined(__CUDACC__)

}  // namespace onnxruntime::llm::kernels::fpA_intB_gemv::int4_tc
