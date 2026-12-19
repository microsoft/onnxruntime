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
    KernelType::FP16Int4Groupwise, FP16DetailsA, Int4DetailsW, ColumnMajorInterleaved, true, 64);
INSTANTIATE_DEQUANTIZE_INTERLEAVED(FP16DetailsA, Int4DetailsW, ColumnMajorInterleaved, true, 64)

namespace {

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

__device__ __forceinline__ void MmaFp16Short(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                             uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
      "{%0, %1, %2, %3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}

template <int Word, int RowTiles>
__device__ __forceinline__ void ShortGemmMmaFp16(
    float (&acc)[RowTiles][4], uint4 lo, uint4 hi, uint32_t scale_lo, uint32_t scale_hi,
    const uint4 (&x)[RowTiles][4]) {
  const uint32_t w0 = moe_tc::Comp<Word>(lo);
  const uint32_t w1 = moe_tc::Comp<Word>(hi);
  const uint32_t a0 = DequantPairFp16<0>(w0, scale_lo);
  const uint32_t a1 = DequantPairFp16<0>(w1, scale_hi);
  const uint32_t a2 = DequantPairFp16<4>(w0, scale_lo);
  const uint32_t a3 = DequantPairFp16<4>(w1, scale_hi);
  const uint32_t a4 = DequantPairFp16<8>(w0, scale_lo);
  const uint32_t a5 = DequantPairFp16<8>(w1, scale_hi);
  const uint32_t a6 = DequantPairFp16<12>(w0, scale_lo);
  const uint32_t a7 = DequantPairFp16<12>(w1, scale_hi);
#pragma unroll
  for (int row_tile = 0; row_tile < RowTiles; ++row_tile) {
    MmaFp16Short(acc[row_tile], a0, a1, a2, a3,
                 moe_tc::Comp<Word>(x[row_tile][0]), moe_tc::Comp<Word>(x[row_tile][1]));
    MmaFp16Short(acc[row_tile], a4, a5, a6, a7,
                 moe_tc::Comp<Word>(x[row_tile][2]), moe_tc::Comp<Word>(x[row_tile][3]));
  }
}

template <int KWarps, int RowTiles>
__global__ __launch_bounds__(KWarps * 32) void Fp16Int4ShortGemmKernel(
    const half* __restrict__ a, const uint8_t* __restrict__ w,
    const half* __restrict__ scales, half* __restrict__ out, int m, int n, int k) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int column = blockIdx.x * 16 + g;
  const int64_t row_bytes = 2LL * k;
  const uint8_t* w_base = w + (column / 4) * row_bytes + (column % 4) * 32 + (t >> 1) * 128 + (t & 1) * 16;
  float acc[RowTiles][4]{};
  for (int step = warp; step < k / 128; step += KWarps) {
    const uint8_t* ptr = w_base + 256LL * step;
    const uint4 lo = moe_tc::LoadWeightsStreaming(ptr);
    const uint4 hi = moe_tc::LoadWeightsStreaming(ptr + 2 * row_bytes);
    const half* s = scales + (4LL * step + t) * n + column;
    const uint32_t sl = __byte_perm(static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(s)), 0, 0x1010);
    const uint32_t sh = __byte_perm(static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(s + 8)), 0, 0x1010);
    uint4 x[RowTiles][4];
#pragma unroll
    for (int row_tile = 0; row_tile < RowTiles; ++row_tile) {
      const int row = min(m - 1, 8 * row_tile + g);
      const auto* input = reinterpret_cast<const uint4*>(a + static_cast<int64_t>(row) * k + 128 * step + 32 * t);
#pragma unroll
      for (int j = 0; j < 4; ++j) x[row_tile][j] = __ldg(input + j);
    }
    ShortGemmMmaFp16<0>(acc, lo, hi, sl, sh, x);
    ShortGemmMmaFp16<1>(acc, lo, hi, sl, sh, x);
    ShortGemmMmaFp16<2>(acc, lo, hi, sl, sh, x);
    ShortGemmMmaFp16<3>(acc, lo, hi, sl, sh, x);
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
      out[static_cast<int64_t>(row) * n + column] = __float2half_rn(sum.x);
      out[static_cast<int64_t>(row) * n + column + 8] = __float2half_rn(sum.z);
    }
    if (row + 1 < m) {
      out[static_cast<int64_t>(row + 1) * n + column] = __float2half_rn(sum.y);
      out[static_cast<int64_t>(row + 1) * n + column + 8] = __float2half_rn(sum.w);
    }
  }
#endif
}

template <int KWarps, int RowTiles>
bool LaunchFp16ShortGemm(const Params& p, cudaStream_t stream) {
  static onnxruntime::cuda::CudaPerDeviceFlag sm80_image;
  if (!sm80_image.Get([](int /*device*/) {
        return onnxruntime::cuda::KernelImagesAtLeast(80, Fp16Int4ShortGemmKernel<KWarps, RowTiles>);
      })) {
    return false;
  }
  Fp16Int4ShortGemmKernel<KWarps, RowTiles><<<p.n / 16, KWarps * 32, 0, stream>>>(
      static_cast<const half*>(p.act), static_cast<const uint8_t*>(p.weight),
      static_cast<const half*>(p.scales), static_cast<half*>(p.out), p.m, p.n, p.k);
  return true;
}

}  // namespace

bool LaunchFp16Int4ShortGemm(const Params& p, cudaStream_t stream, int max_m) {
  if (p.type != KernelType::FP16Int4Groupwise || p.device_sm < 80 || p.m < 1 || p.m > max_m || p.m > 32 ||
      p.n < 16 || p.n % 16 || p.k < 128 || p.k % 128 || p.groupsize != 32 || p.zeros || p.bias ||
      p.act_scale || p.apply_alpha_in_advance || p.alpha != 1.f ||
      (reinterpret_cast<uintptr_t>(p.act) | reinterpret_cast<uintptr_t>(p.weight)) % 16 != 0) {
    return false;
  }
  if (p.n / 16 <= 3 * p.device_sm_count) {
    if (p.m <= 8) return LaunchFp16ShortGemm<8, 1>(p, stream);
    if (p.m <= 16) return LaunchFp16ShortGemm<8, 2>(p, stream);
    return LaunchFp16ShortGemm<8, 4>(p, stream);
  }
  if (p.m <= 8) return LaunchFp16ShortGemm<4, 1>(p, stream);
  if (p.m <= 16) return LaunchFp16ShortGemm<4, 2>(p, stream);
  return LaunchFp16ShortGemm<4, 4>(p, stream);
}

// KTile=128 for Ada w4a8
// INSTANTIATE_WEIGHT_ONLY_CUDA_DISPATCHERS(
//     KernelType::FP16Int4Groupwise, FP16DetailsA, Int4DetailsW, ColumnMajorInterleaved, true, 128);

}  // namespace fpA_intB_gemv
}  // namespace kernels
}  // namespace onnxruntime::llm
#endif
