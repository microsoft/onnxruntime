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
#include "contrib_ops/cuda/llm/fpA_intB_gemv/cluster_tc_gemv.cuh"
#include "contrib_ops/cuda/llm/fpA_intB_gemv/dispatcher.h"
#include "contrib_ops/cuda/llm/fpA_intB_gemv/int4_tc_gemv.cuh"
#include "contrib_ops/cuda/llm/fpA_intB_gemv/overlap_launch.cuh"
#include "contrib_ops/cuda/llm/moe_gemm/moe_gemv_tc.cuh"
#include "core/providers/cuda/cu_inc/pdl.cuh"
#include "core/providers/cuda/cu_inc/programmatic_launch.cuh"
#include "core/providers/cuda/cuda_per_device_flag.h"

namespace onnxruntime::llm {
namespace kernels {
namespace fpA_intB_gemv {

INSTANTIATE_WEIGHT_ONLY_CUDA_DISPATCHERS(
    KernelType::BF16Int4Groupwise, BF16DetailsA, Int4DetailsW, ColumnMajorInterleaved, true, 64);
INSTANTIATE_DEQUANTIZE_INTERLEAVED(BF16DetailsA, Int4DetailsW, ColumnMajorInterleaved, true, 64)

namespace {

// The weights of columns g (lo) and g + 8 (hi) in one K step.
struct StepWeights {
  uint4 lo, hi;
  uint32_t scale_lo, scale_hi;
};

// One 128-wide K step per warp. All eight-row tiles reuse the same loaded and
// dequantized values; the normal group-32 BF16 weight rounding is unchanged.
//
// Depth 1 loads the weights and the activations of a step together. It is for plain launches. Depth 2 has the weights of
// two more steps in flight and loads the first ones before PdlWait(), so they must be constant when it overlaps the
// previous kernel. It can also release its successor at the start. The outputs have the same bits.
//
// The registers leave room for MinBlocks blocks per SM; 0 is the choice of the compiler.
template <int KWarps, int RowTiles, int Depth, int MinBlocks>
__global__ __launch_bounds__(KWarps * 32, MinBlocks) void Bf16Int4ShortGemmKernel(
    const __nv_bfloat16* __restrict__ a, const uint8_t* __restrict__ w,
    const __nv_bfloat16* __restrict__ scales, __nv_bfloat16* __restrict__ out, int m, int n, int k,
    int prefetch, bool release_successor) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  if (Depth > 1 && release_successor) onnxruntime::cuda::PdlLaunchDependents();
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int column = blockIdx.x * 16 + g;
  const int64_t row_bytes = 2LL * k;
  const uint8_t* w_base = w + (column / 4) * row_bytes + (column % 4) * 32 + (t >> 1) * 128 + (t & 1) * 16;
  float acc[RowTiles][4]{};
  const int steps = k / 128;
  const auto load_weights = [&](StepWeights& s, int step) {
    const uint8_t* ptr = w_base + 256LL * step;
    s.lo = moe_tc::LoadWeightsStreaming(ptr);
    s.hi = moe_tc::LoadWeightsStreaming(ptr + 2 * row_bytes);
    const __nv_bfloat16* scale = scales + (4LL * step + t) * n + column;
    s.scale_lo = dense_tc::LoadScale(scale);
    s.scale_hi = dense_tc::LoadScale(scale + 8);
  };
  const auto load_activations = [&](uint4(&x)[RowTiles][4], int step) {
#pragma unroll
    for (int row_tile = 0; row_tile < RowTiles; ++row_tile) {
      const int row = min(m - 1, 8 * row_tile + g);
      const auto* input = reinterpret_cast<const uint4*>(a + static_cast<int64_t>(row) * k + 128 * step + 32 * t);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        // ptxas may hoist read-only loads (__ldg) above PdlWait(), where the producer of the activations may still run.
        x[row_tile][j] = Depth == 1 ? __ldg(input + j) : dense_tc::LoadActivations(input + j);
      }
    }
  };
  const auto multiply = [&](const StepWeights& s, const uint4(&x)[RowTiles][4]) {
    int4_tc::StepMma<__nv_bfloat16>(acc, s.lo, s.hi, __byte_perm(s.scale_lo, 0, 0x1010),
                                    __byte_perm(s.scale_hi, 0, 0x1010), x);
  };
  if constexpr (Depth == 1) {
    for (int step = warp; step < steps; step += KWarps) {
      StepWeights s;
      uint4 x[RowTiles][4];
      load_weights(s, step);
      load_activations(x, step);
      multiply(s, x);
    }
  } else {
    StepWeights stage[Depth];
#pragma unroll
    for (int slot = 0; slot < Depth; ++slot) {
      if (warp + slot * KWarps < steps) load_weights(stage[slot], warp + slot * KWarps);
    }
    // Requests the weights of the first steps after those for the L2 cache. A line holds one half of a K step for four
    // columns.
    if ((t & 1) == 0 && (g & 3) == 0) {
      const int distance = min(prefetch, steps);
      for (int step = warp + Depth * KWarps; step < min(steps, warp + (Depth + distance) * KWarps); step += KWarps) {
        onnxruntime::cuda::PrefetchL2(w_base + 256LL * step);
        onnxruntime::cuda::PrefetchL2(w_base + 256LL * step + 2 * row_bytes);
      }
    }
    onnxruntime::cuda::PdlWait();
    for (int base = warp; base < steps; base += Depth * KWarps) {
#pragma unroll
      for (int slot = 0; slot < Depth; ++slot) {
        const int step = base + slot * KWarps;
        if (step < steps) {
          uint4 x[RowTiles][4];
          load_activations(x, step);
          const StepWeights current = stage[slot];
          if (step + Depth * KWarps < steps) load_weights(stage[slot], step + Depth * KWarps);
          multiply(current, x);
        }
      }
    }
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

// A plain launch of depth 1.
template <int KWarps, int RowTiles>
bool LaunchShortGemm(Params& p, cudaStream_t stream) {
  static onnxruntime::cuda::CudaPerDeviceFlag sm80_image;
  if (!sm80_image.Get([](int /*device*/) {
        return onnxruntime::cuda::KernelImagesAtLeast(80, Bf16Int4ShortGemmKernel<KWarps, RowTiles, 1, 0>);
      })) {
    return false;
  }
  p.overlapped = false;
  Bf16Int4ShortGemmKernel<KWarps, RowTiles, 1, 0><<<p.n / 16, KWarps * 32, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(p.act), static_cast<const uint8_t*>(p.weight),
      static_cast<const __nv_bfloat16*>(p.scales), static_cast<__nv_bfloat16*>(p.out), p.m, p.n, p.k, /*prefetch=*/0,
      /*release_successor=*/false);
  return true;
}

// Launches depth 2 so that it overlaps the previous kernel. False without launching if it cannot overlap that one, or if
// its blocks do not fit on the device at once, because a second wave takes longer than the overlap saves.
template <int RowTiles>
bool LaunchOverlappingShortGemm(Params& p, cudaStream_t stream) {
  constexpr int kWarps = 8;
  constexpr int kBlocksPerSm = RowTiles == 1 ? 3 : 2;  // without spills on every architecture
  const int blocks = p.n / 16;
  if (blocks > kBlocksPerSm * p.device_sm_count || !p.CanLoadWeightsEarly() ||
      !CanOverlap<Bf16Int4ShortGemmKernel<kWarps, RowTiles, 2, kBlocksPerSm>>()) {
    return false;
  }
  // A successor that starts early fills the room that this grid leaves on the SMs, which spreads its blocks unevenly. If
  // it is a short GEMM too, that costs more than the early start saves, unless this grid needs all blocks of an SM anyway.
  const bool release_successor = blocks > (kBlocksPerSm - 1) * p.device_sm_count;
  p.overlapped = TryLaunchOverlapping(
      Bf16Int4ShortGemmKernel<kWarps, RowTiles, 2, kBlocksPerSm>, dim3(blocks), dim3(kWarps * 32), stream,
      static_cast<const __nv_bfloat16*>(p.act), static_cast<const uint8_t*>(p.weight),
      static_cast<const __nv_bfloat16*>(p.scales), static_cast<__nv_bfloat16*>(p.out), p.m, p.n, p.k, p.prefetch_steps,
      release_successor);
  return p.overlapped;
}

// Sets *found when the one-FMA dequantization is not exact for a scale.
template <typename T>
__global__ void LongScaleKernel(const T* __restrict__ scales, int64_t count, int* found) {
  bool is_long = false;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    is_long = is_long || !int4_tc::OneFmaOffsetIsExact(scales[i]);
  }
  if (is_long) atomicOr(found, 1);
}

}  // namespace

cudaError_t Int4ScalesAreShort(const void* scales, KernelType type, int64_t count, int* scratch, cudaStream_t stream,
                               bool& result) {
  result = false;
  if (type != KernelType::BF16Int4Groupwise && type != KernelType::FP16Int4Groupwise) return cudaErrorInvalidValue;
  int host = 1;
  cudaError_t err = cudaMemsetAsync(scratch, 0, sizeof(int), stream);
  if (err == cudaSuccess) {
    if (type == KernelType::BF16Int4Groupwise) {
      LongScaleKernel<__nv_bfloat16><<<1024, 256, 0, stream>>>(static_cast<const __nv_bfloat16*>(scales), count, scratch);
    } else {
      LongScaleKernel<half><<<1024, 256, 0, stream>>>(static_cast<const half*>(scales), count, scratch);
    }
    err = cudaGetLastError();
  }
  if (err == cudaSuccess) err = cudaMemcpyAsync(&host, scratch, sizeof(int), cudaMemcpyDeviceToHost, stream);
  const cudaError_t sync = cudaStreamSynchronize(stream);
  if (err == cudaSuccess) err = sync;
  result = err == cudaSuccess && host == 0;
  return err;
}

bool LaunchBf16Int4TcGemv(Params& p, cudaStream_t stream) {
  return int4_tc::LaunchInt4TcGemv<__nv_bfloat16>(p, KernelType::BF16Int4Groupwise, stream);
}

bool LaunchBf16Int4TcGemvWide(Params& p, cudaStream_t stream) {
  return int4_tc::LaunchInt4TcGemvWide<__nv_bfloat16>(p, KernelType::BF16Int4Groupwise, stream);
}

bool LaunchBf16ClusterGemv(const Params& p, cudaStream_t stream) {
  if (!cluster_tc::LaunchClusterTcGemv(p, stream)) return false;
  if (p.debug) {
    std::printf("[fpA_intB_debug] GEMV launch: cluster M=%d\n", p.m);
    std::fflush(stdout);
  }
  return true;
}

bool LaunchBf16Int4ShortGemm(Params& p, cudaStream_t stream, int max_m) {
  if (p.type != KernelType::BF16Int4Groupwise || p.device_sm < 80 || p.m < 1 || p.m > max_m || p.m > 32 ||
      p.n < 16 || p.n % 16 || p.k < 128 || p.k % 128 || p.groupsize != 32 || p.zeros || p.bias ||
      p.act_scale || p.apply_alpha_in_advance || p.alpha != 1.f ||
      (reinterpret_cast<uintptr_t>(p.act) | reinterpret_cast<uintptr_t>(p.weight)) % 16 != 0) {
    return false;
  }
  if (LaunchBf16ClusterGemv(p, stream)) return true;
  // Depth 2 is faster only while it overlaps the previous kernel, and not in all cases above 16 rows.
  if (p.m <= 8 && LaunchOverlappingShortGemm<1>(p, stream)) return true;
  if (p.m > 8 && p.m <= 16 && LaunchOverlappingShortGemm<2>(p, stream)) return true;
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
