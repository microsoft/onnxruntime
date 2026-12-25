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
#include "contrib_ops/cuda/llm/moe_gemm/moe_gemv_tc.cuh"
#include "core/providers/cuda/cu_inc/programmatic_launch.cuh"
#include "core/providers/cuda/cuda_per_device_flag.h"

namespace onnxruntime::llm {
namespace kernels {
namespace fpA_intB_gemv {

INSTANTIATE_WEIGHT_ONLY_CUDA_DISPATCHERS(
    KernelType::BF16Int4Groupwise, BF16DetailsA, Int4DetailsW, ColumnMajorInterleaved, true, 64);
INSTANTIATE_DEQUANTIZE_INTERLEAVED(BF16DetailsA, Int4DetailsW, ColumnMajorInterleaved, true, 64)

namespace {

template <int KWarps, int RowTiles>
__global__ __launch_bounds__(KWarps * 32) void Bf16Int4ShortGemmKernel(
    const __nv_bfloat16* __restrict__ a, const uint8_t* __restrict__ w,
    const __nv_bfloat16* __restrict__ scales, __nv_bfloat16* __restrict__ out, int m, int n, int k,
    int prefetch) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  onnxruntime::cuda::GridLaunchDependents();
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
  // Weights are loaded kDepth steps ahead, the first ones before GridWait(): they are constant when this kernel is
  // launched with programmatic dependent launch.
  constexpr int kDepth = 2;
  const int steps = k / 128;
  uint4 lo[kDepth], hi[kDepth];
  uint32_t scale_lo[kDepth], scale_hi[kDepth];
  const auto load_weights = [&](int slot, int step) {
    const uint8_t* ptr = w_base + 256LL * step;
    lo[slot] = moe_tc::LoadWeightsStreaming(ptr);
    hi[slot] = moe_tc::LoadWeightsStreaming(ptr + 2 * row_bytes);
    const __nv_bfloat16* s = scales + (4LL * step + t) * n + column;
    scale_lo[slot] = dense_tc::LoadScale(s);
    scale_hi[slot] = dense_tc::LoadScale(s + 8);
  };
#pragma unroll
  for (int slot = 0; slot < kDepth; ++slot) {
    if (warp + slot * KWarps < steps) load_weights(slot, warp + slot * KWarps);
  }
  // Requests the weights of the first steps after those for the L2 cache. A line holds one half of a K step for four
  // columns.
  if ((t & 1) == 0 && (g & 3) == 0) {
    for (int step = warp + kDepth * KWarps; step < min(steps, warp + (kDepth + prefetch) * KWarps); step += KWarps) {
      onnxruntime::cuda::PrefetchL2(w_base + 256LL * step);
      onnxruntime::cuda::PrefetchL2(w_base + 256LL * step + 2 * row_bytes);
    }
  }
  onnxruntime::cuda::GridWait();
  for (int base = warp; base < steps; base += kDepth * KWarps) {
#pragma unroll
    for (int slot = 0; slot < kDepth; ++slot) {
      const int step = base + slot * KWarps;
      if (step < steps) {
        uint4 x[RowTiles][4];
#pragma unroll
        for (int row_tile = 0; row_tile < RowTiles; ++row_tile) {
          const int row = min(m - 1, 8 * row_tile + g);
          const auto* input = reinterpret_cast<const uint4*>(a + static_cast<int64_t>(row) * k + 128 * step + 32 * t);
#pragma unroll
          for (int j = 0; j < 4; ++j) x[row_tile][j] = __ldg(input + j);
        }
        const uint4 current_lo = lo[slot];
        const uint4 current_hi = hi[slot];
        const uint32_t sl = __byte_perm(scale_lo[slot], 0, 0x1010);
        const uint32_t sh = __byte_perm(scale_hi[slot], 0, 0x1010);
        if (step + kDepth * KWarps < steps) load_weights(slot, step + kDepth * KWarps);
        int4_tc::StepMma<__nv_bfloat16>(acc, current_lo, current_hi, sl, sh, x);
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

template <int KWarps, int RowTiles>
bool LaunchShortGemm(const Params& p, cudaStream_t stream) {
  static onnxruntime::cuda::CudaPerDeviceFlag sm80_image;
  if (!sm80_image.Get([](int /*device*/) {
        return onnxruntime::cuda::KernelImagesAtLeast(80, Bf16Int4ShortGemmKernel<KWarps, RowTiles>);
      })) {
    return false;
  }
  static onnxruntime::cuda::CudaPerDeviceFlag sm90_image;
  const bool programmatic = p.programmatic_launch && p.constant_weights && sm90_image.Get([](int device) {
    return onnxruntime::cuda::DeviceRunsSm90Kernels(device, Bf16Int4ShortGemmKernel<KWarps, RowTiles>);
  });
  ORT_ENFORCE(onnxruntime::cuda::LaunchKernel(
                  Bf16Int4ShortGemmKernel<KWarps, RowTiles>, dim3(p.n / 16), dim3(KWarps * 32), stream, programmatic,
                  static_cast<const __nv_bfloat16*>(p.act), static_cast<const uint8_t*>(p.weight),
                  static_cast<const __nv_bfloat16*>(p.scales), static_cast<__nv_bfloat16*>(p.out), p.m, p.n, p.k,
                  programmatic ? p.prefetch_steps : 0) == cudaSuccess,
              "BF16 x INT4 short GEMM launch failed");
  return true;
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

bool LaunchBf16Int4TcGemv(const Params& p, cudaStream_t stream) {
  return int4_tc::LaunchInt4TcGemv<__nv_bfloat16>(p, KernelType::BF16Int4Groupwise, stream);
}

bool LaunchBf16Int4TcGemvWide(const Params& p, cudaStream_t stream) {
  return int4_tc::LaunchInt4TcGemvWide<__nv_bfloat16>(p, KernelType::BF16Int4Groupwise, stream);
}

bool LaunchBf16ClusterGemv(const Params& p, cudaStream_t stream) {
  return cluster_tc::LaunchClusterTcGemv(p, stream);
}

bool LaunchBf16Int4ShortGemm(const Params& p, cudaStream_t stream, int max_m) {
  if (p.type != KernelType::BF16Int4Groupwise || p.device_sm < 80 || p.m < 1 || p.m > max_m || p.m > 32 ||
      p.n < 16 || p.n % 16 || p.k < 128 || p.k % 128 || p.groupsize != 32 || p.zeros || p.bias ||
      p.act_scale || p.apply_alpha_in_advance || p.alpha != 1.f ||
      (reinterpret_cast<uintptr_t>(p.act) | reinterpret_cast<uintptr_t>(p.weight)) % 16 != 0) {
    return false;
  }
  if (LaunchBf16ClusterGemv(p, stream)) return true;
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
