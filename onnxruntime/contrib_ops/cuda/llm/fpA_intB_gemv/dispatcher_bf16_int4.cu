/*
 * Copyright (c) 2020-2023, NVIDIA CORPORATION.  All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#if USE_FPA_INTB_GEMM
#include "contrib_ops/cuda/llm/fpA_intB_gemv/dispatcher.h"
#include "contrib_ops/cuda/llm/moe_gemm/moe_gemv_tc.cuh"
#include "core/providers/cuda/cuda_per_device_flag.h"

namespace onnxruntime::llm {
namespace kernels {
namespace fpA_intB_gemv {

INSTANTIATE_WEIGHT_ONLY_CUDA_DISPATCHERS(
    KernelType::BF16Int4Groupwise, BF16DetailsA, Int4DetailsW, ColumnMajorInterleaved, true, 64);
INSTANTIATE_DEQUANTIZE_INTERLEAVED(BF16DetailsA, Int4DetailsW, ColumnMajorInterleaved, true, 64)

namespace {

template <int Word, int RowTiles>
__device__ __forceinline__ void ShortGemmMma(
    float (&acc)[RowTiles][4], uint4 lo, uint4 hi, uint32_t scale_lo, uint32_t scale_hi,
    const uint4 (&x)[RowTiles][4]) {
  const uint32_t w0 = moe_tc::Comp<Word>(lo);
  const uint32_t w1 = moe_tc::Comp<Word>(hi);
  const uint32_t a0 = moe_tc::DequantPair<0>(w0, scale_lo);
  const uint32_t a1 = moe_tc::DequantPair<0>(w1, scale_hi);
  const uint32_t a2 = moe_tc::DequantPair<4>(w0, scale_lo);
  const uint32_t a3 = moe_tc::DequantPair<4>(w1, scale_hi);
  const uint32_t a4 = moe_tc::DequantPair<8>(w0, scale_lo);
  const uint32_t a5 = moe_tc::DequantPair<8>(w1, scale_hi);
  const uint32_t a6 = moe_tc::DequantPair<12>(w0, scale_lo);
  const uint32_t a7 = moe_tc::DequantPair<12>(w1, scale_hi);
#pragma unroll
  for (int row_tile = 0; row_tile < RowTiles; ++row_tile) {
    moe_tc::MmaBf16(acc[row_tile], a0, a1, a2, a3,
                    moe_tc::Comp<Word>(x[row_tile][0]), moe_tc::Comp<Word>(x[row_tile][1]));
    moe_tc::MmaBf16(acc[row_tile], a4, a5, a6, a7,
                    moe_tc::Comp<Word>(x[row_tile][2]), moe_tc::Comp<Word>(x[row_tile][3]));
  }
}

template <int KWarps, int RowTiles>
__global__ __launch_bounds__(KWarps * 32) void Bf16Int4ShortGemmKernel(
    const __nv_bfloat16* __restrict__ a, const uint8_t* __restrict__ w,
    const __nv_bfloat16* __restrict__ scales, __nv_bfloat16* __restrict__ out, int m, int n, int k) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int column = blockIdx.x * 16 + g;
  const int64_t row_bytes = 2LL * k;
  const uint8_t* w_base = w + (column / 4) * row_bytes + (column % 4) * 32 + (t >> 1) * 128 + (t & 1) * 16;
  float acc[RowTiles][4]{};
  // One 128-wide K step per warp. Both eight-row tiles reuse the same loaded and
  // dequantized values; the normal group-32 BF16 weight rounding is unchanged.
  for (int step = warp; step < k / 128; step += KWarps) {
    const uint8_t* ptr = w_base + 256LL * step;
    const uint4 lo = moe_tc::LoadWeightsStreaming(ptr);
    const uint4 hi = moe_tc::LoadWeightsStreaming(ptr + 2 * row_bytes);
    const __nv_bfloat16* s = scales + (4LL * step + t) * n + column;
    const uint32_t sl = __byte_perm(dense_tc::LoadScale(s), 0, 0x1010);
    const uint32_t sh = __byte_perm(dense_tc::LoadScale(s + 8), 0, 0x1010);
    uint4 x[RowTiles][4];
#pragma unroll
    for (int row_tile = 0; row_tile < RowTiles; ++row_tile) {
      const int row = min(m - 1, 8 * row_tile + g);
      const auto* input = reinterpret_cast<const uint4*>(a + static_cast<int64_t>(row) * k + 128 * step + 32 * t);
#pragma unroll
      for (int j = 0; j < 4; ++j) x[row_tile][j] = __ldg(input + j);
    }
    ShortGemmMma<0>(acc, lo, hi, sl, sh, x);
    ShortGemmMma<1>(acc, lo, hi, sl, sh, x);
    ShortGemmMma<2>(acc, lo, hi, sl, sh, x);
    ShortGemmMma<3>(acc, lo, hi, sl, sh, x);
  }
  __shared__ float4 partial[RowTiles][KWarps][32];
#pragma unroll
  for (int row_tile = 0; row_tile < RowTiles; ++row_tile) {
    const float* v = acc[row_tile];
    partial[row_tile][warp][lane] = make_float4(v[0], v[1], v[2], v[3]);
  }
  __syncthreads();
  if (warp < RowTiles) {
    float4 sum = partial[warp][0][lane];
#pragma unroll
    for (int i = 1; i < KWarps; ++i) {
      const float4 p = partial[warp][i][lane];
      sum.x += p.x;
      sum.y += p.y;
      sum.z += p.z;
      sum.w += p.w;
    }
    const int row = warp * 8 + 2 * t;
    if (row < m) {
      out[static_cast<int64_t>(row) * n + column] = __float2bfloat16_rn(sum.x);
      out[static_cast<int64_t>(row) * n + column + 8] = __float2bfloat16_rn(sum.z);
    }
    if (row + 1 < m) {
      out[static_cast<int64_t>(row + 1) * n + column] = __float2bfloat16_rn(sum.y);
      out[static_cast<int64_t>(row + 1) * n + column + 8] = __float2bfloat16_rn(sum.w);
    }
  }
#endif
}

template <int KWarps, int RowTiles>
bool LaunchShortGemm(const Params& p, cudaStream_t stream) {
  static onnxruntime::cuda::CudaPerDeviceFlag sm80_image;
  if (!sm80_image.Get([](int /*device*/) {
        return onnxruntime::cuda::KernelImagesAtLeast(80, Bf16Int4ShortGemmKernel<KWarps, RowTiles>);
      })) {
    return false;
  }
  Bf16Int4ShortGemmKernel<KWarps, RowTiles><<<p.n / 16, KWarps * 32, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(p.act), static_cast<const uint8_t*>(p.weight),
      static_cast<const __nv_bfloat16*>(p.scales), static_cast<__nv_bfloat16*>(p.out), p.m, p.n, p.k);
  return true;
}

// The short GEMM's lane mapping and dequantization, with Depth 128-wide K steps of weight and scale loads in flight
// per warp (the activations are L2 resident and are loaded just before use, so they cost no pipeline registers),
// ColTiles 16-column tiles per block sharing those activations, and a programmatic-dependent-launch prologue. The
// short GEMM keeps one step in flight, which leaves the DRAM-latency-bound 2..16-row projections at a third to half
// of the H200 bandwidth.
template <int ColTiles>
struct Int4TcStage {
  uint4 lo[ColTiles];  // column g of every column tile
  uint4 hi[ColTiles];  // column g + 8
  uint32_t sl[ColTiles];
  uint32_t sh[ColTiles];
};

template <int KWarps, int RowTiles, int ColTiles, int Depth, int MinBlocks>
__global__ void __launch_bounds__(KWarps * 32, MinBlocks) Bf16Int4TcGemvKernel(
    const __nv_bfloat16* __restrict__ a, const uint8_t* __restrict__ w,
    const __nv_bfloat16* __restrict__ scales, __nv_bfloat16* __restrict__ out, int m, int n, int k, bool swiglu) {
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
  const int steps = k / 128;
  const int iters = warp < steps ? (steps - warp + KWarps - 1) / KWarps : 0;
  const int64_t row_bytes = 2LL * k;
  // Column tile c starts 16 columns (four interleaved rows) after tile c - 1.
  const uint8_t* w_base =
      w + (column / 4) * row_bytes + (column % 4) * 32 + (t >> 1) * 128 + (t & 1) * 16 + 256LL * warp;
  const __nv_bfloat16* s_base = scales + (4LL * warp + t) * n + column;
  const __nv_bfloat16* a_base[RowTiles];
#pragma unroll
  for (int row_tile = 0; row_tile < RowTiles; ++row_tile) {
    a_base[row_tile] = a + static_cast<int64_t>(min(m - 1, 8 * row_tile + g)) * k + 128 * warp + 32 * t;
  }

  Int4TcStage<ColTiles> st[Depth];
  auto load = [&](Int4TcStage<ColTiles>& s, int i) {
    const uint8_t* ptr = w_base + static_cast<int64_t>(i) * (KWarps * 256);
    const __nv_bfloat16* sp = s_base + static_cast<int64_t>(i) * (KWarps * 4) * n;
#pragma unroll
    for (int c = 0; c < ColTiles; ++c) {
      s.lo[c] = moe_tc::LoadWeightsStreaming(ptr + 4 * c * row_bytes);
      s.hi[c] = moe_tc::LoadWeightsStreaming(ptr + (4 * c + 2) * row_bytes);
      s.sl[c] = dense_tc::LoadScale(sp + 16 * c);
      s.sh[c] = dense_tc::LoadScale(sp + 16 * c + 8);
    }
  };
  float acc[ColTiles][RowTiles][4]{};
  auto consume = [&](const Int4TcStage<ColTiles>& s, int i) {
    uint4 x[RowTiles][4];
#pragma unroll
    for (int row_tile = 0; row_tile < RowTiles; ++row_tile) {
      const __nv_bfloat16* ptr = a_base[row_tile] + static_cast<int64_t>(i) * (KWarps * 128);
#pragma unroll
      for (int j = 0; j < 4; ++j) x[row_tile][j] = dense_tc::LoadActivations(ptr + 8 * j);
    }
#pragma unroll
    for (int c = 0; c < ColTiles; ++c) {
      const uint32_t sl = __byte_perm(s.sl[c], 0, 0x1010);
      const uint32_t sh = __byte_perm(s.sh[c], 0, 0x1010);
      ShortGemmMma<0>(acc[c], s.lo[c], s.hi[c], sl, sh, x);
      ShortGemmMma<1>(acc[c], s.lo[c], s.hi[c], sl, sh, x);
      ShortGemmMma<2>(acc[c], s.lo[c], s.hi[c], sl, sh, x);
      ShortGemmMma<3>(acc[c], s.lo[c], s.hi[c], sl, sh, x);
    }
  };

  // Weights and scales are constants, so the first stages stream in while the producer of the activations finishes.
#pragma unroll
  for (int s = 0; s < Depth; ++s) {
    if (s < iters) load(st[s], s);
  }
#if __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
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
  for (int tile = warp; tile < ColTiles * RowTiles; tile += KWarps) {
    float4 sum = partial[tile][0][lane];
#pragma unroll
    for (int i = 1; i < KWarps; ++i) {
      const float4 p = partial[tile][i][lane];
      sum.x += p.x;
      sum.y += p.y;
      sum.z += p.z;
      sum.w += p.w;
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
          return __float2bfloat16_rn(onnxruntime::contrib::cuda::SwiGluActivation<__nv_bfloat16>(
              __bfloat162float(__float2bfloat16_rn(gate)), __bfloat162float(__float2bfloat16_rn(up)), 0.f, 1.f, 0.f));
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
      out[static_cast<int64_t>(row) * n + col] = __float2bfloat16_rn(sum.x);
      out[static_cast<int64_t>(row) * n + col + 8] = __float2bfloat16_rn(sum.z);
    }
    if (row + 1 < m) {
      out[static_cast<int64_t>(row + 1) * n + col] = __float2bfloat16_rn(sum.y);
      out[static_cast<int64_t>(row + 1) * n + col + 8] = __float2bfloat16_rn(sum.w);
    }
  }
#endif
}

template <int KWarps, int RowTiles, int ColTiles, int Depth, int MinBlocks>
bool LaunchTcGemv(const Params& p, cudaStream_t stream) {
  if (p.n % (16 * ColTiles)) return false;
  static onnxruntime::cuda::CudaPerDeviceFlag image_flag;
  return onnxruntime::cuda::LaunchKernelPdl(
             image_flag, Bf16Int4TcGemvKernel<KWarps, RowTiles, ColTiles, Depth, MinBlocks>,
             dim3(p.n / (16 * ColTiles)), dim3(KWarps * 32), 0, stream, static_cast<const __nv_bfloat16*>(p.act),
             static_cast<const uint8_t*>(p.weight), static_cast<const __nv_bfloat16*>(p.scales),
             static_cast<__nv_bfloat16*>(p.out), p.m, p.n, p.k, p.swiglu) == cudaSuccess;
}

template <int RowTiles>
bool LaunchTcGemvRows(const Params& p, cudaStream_t stream) {
  // H200, Muse Glimmer projections (K = 4096 .. 19968, N = 6656 .. 39936), M = 2 .. 16: 8 warps, two column tiles and
  // two steps in flight were within a few percent of the best of 14 configurations on every shape, and 1.3 - 1.8x
  // faster than the scalar kernel or the profiled CUTLASS tactic at M = 8.
  if constexpr (RowTiles == 2) {
    // 9..16 rows (a 16-token speculative verify step) read twice the activations per weight byte, so the best shape
    // depends on N and K (H200, 24 configurations on the Muse Glimmer projections at M = 16): a wide N (gate/up,
    // N = 39936) prefers four K-split warps over 64 columns with three blocks per SM (61 vs. 73 us), a deep K (down,
    // K = 19968) sixteen K-split warps (42.6 vs. 43.9 us), and a mid K with a narrow N (q/k/v/gate) four warps and
    // four blocks per SM (24.5 vs. 25.8 us). o (K = 4096) keeps the default.
    if (p.n >= 32768 && (p.n % 64) == 0) return LaunchTcGemv<4, RowTiles, 4, 1, 3>(p, stream);
    if (p.k >= 16384 && (p.n % 32) == 0) return LaunchTcGemv<16, RowTiles, 2, 2, 1>(p, stream);
    if (p.k > 4096 && p.n < 16384 && (p.n % 32) == 0) return LaunchTcGemv<4, RowTiles, 2, 2, 4>(p, stream);
  }
  if ((p.n % 32) == 0) return LaunchTcGemv<8, RowTiles, 2, 2, 2>(p, stream);
  return LaunchTcGemv<8, RowTiles, 1, 4, 2>(p, stream);
}

}  // namespace

bool LaunchBf16Int4TcGemv(const Params& p, cudaStream_t stream) {
  if (p.type != KernelType::BF16Int4Groupwise || p.device_sm < 80 || p.m < 1 || p.m > 16 || p.n < 16 || p.n % 16 ||
      p.k < 128 || p.k % 128 || p.groupsize != 32 || p.zeros || p.bias || p.act_scale || p.apply_alpha_in_advance ||
      p.alpha != 1.f || (reinterpret_cast<uintptr_t>(p.act) | reinterpret_cast<uintptr_t>(p.weight)) % 16 != 0) {
    return false;
  }
  return p.m <= 8 ? LaunchTcGemvRows<1>(p, stream) : LaunchTcGemvRows<2>(p, stream);
}

bool LaunchBf16Int4ShortGemm(const Params& p, cudaStream_t stream, int max_m) {
  if (p.type != KernelType::BF16Int4Groupwise || p.device_sm < 80 || p.m < 1 || p.m > max_m || p.m > 32 ||
      p.n < 16 || p.n % 16 || p.k < 128 || p.k % 128 || p.groupsize != 32 || p.zeros || p.bias ||
      p.act_scale || p.apply_alpha_in_advance || p.alpha != 1.f ||
      (reinterpret_cast<uintptr_t>(p.act) | reinterpret_cast<uintptr_t>(p.weight)) % 16 != 0) {
    return false;
  }
  if (p.n / 16 <= 3 * p.device_sm_count) {
    if (p.m <= 8) return LaunchShortGemm<8, 1>(p, stream);
    if (p.m <= 16) return LaunchShortGemm<8, 2>(p, stream);
    return LaunchShortGemm<8, 4>(p, stream);
  }
  if (p.m <= 8) return LaunchShortGemm<4, 1>(p, stream);
  if (p.m <= 16) return LaunchShortGemm<4, 2>(p, stream);
  return LaunchShortGemm<4, 4>(p, stream);
}

// KTile=128 for Ada w4a8
// INSTANTIATE_WEIGHT_ONLY_CUDA_DISPATCHERS(
//     KernelType::BF16Int4Groupwise, BF16DetailsA, Int4DetailsW, ColumnMajorInterleaved, true, 128);

}  // namespace fpA_intB_gemv
}  // namespace kernels
}  // namespace onnxruntime::llm
#endif
