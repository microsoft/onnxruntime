// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// FP8 E4M3 operands of the opt-in MatMulNBits FP8 prefill route (large M, INT4 weights): activation rows and
// dequantized weight columns are divided by power-of-two scales, so the scaling is exact and each value is rounded
// once, to E4M3 (round to nearest even, saturating), and the cuBLASLt GEMM multiplies its FP32 sums by the row and
// column scales.
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace onnxruntime::llm::kernels::fpA_intB_gemv {
namespace fp8 {

constexpr int kQuantizeThreads = 256;
constexpr int kColumnScaleThreads = 256;

#if defined(__CUDACC__)

// The smallest power of two s with amax * 2^shift / s <= 448 (the largest finite E4M3 value), or 1 for a zero or
// non-finite amax. Works on the exponents, because amax * 2^shift may exceed FP32's range.
__device__ __forceinline__ float PowerOfTwoScale(float amax, int shift = 0) {
  if (!(amax > 0.f) || !isfinite(amax)) {
    return 1.f;
  }
  int e = 0;
  const float f = frexpf(amax, &e);  // amax = f * 2^e with f in [0.5, 1), and 448 = 0.875 * 2^9
  return ldexpf(1.f, max(e + shift - 9 + (f > 0.875f ? 1 : 0), -126));
}

// Four values times `inv` as E4M3 bytes, in order.
__device__ __forceinline__ uint32_t PackE4M3x4(float x0, float x1, float x2, float x3, float inv) {
  const __nv_fp8x2_storage_t lo = __nv_cvt_float2_to_fp8x2(make_float2(x0 * inv, x1 * inv), __NV_SATFINITE, __NV_E4M3);
  const __nv_fp8x2_storage_t hi = __nv_cvt_float2_to_fp8x2(make_float2(x2 * inv, x3 * inv), __NV_SATFINITE, __NV_E4M3);
  return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

// One block per row: the row's largest |value| sets a_scales[row] (PowerOfTwoScale), then a8 receives value / scale.
// k % 8 == 0; `a` rows 16-byte and `a8` rows 8-byte aligned.
template <typename T>
__global__ void __launch_bounds__(kQuantizeThreads)
    QuantizeRowsToFp8Kernel(const T* __restrict__ a, uint8_t* __restrict__ a8, float* __restrict__ a_scales, int k) {
  const int row = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int vec_k = k >> 3;
  const uint4* a_row = reinterpret_cast<const uint4*>(a + static_cast<int64_t>(row) * k);
  float local_max = 0.f;
  for (int v = tid; v < vec_k; v += kQuantizeThreads) {
    const uint4 raw = a_row[v];
    const T* x = reinterpret_cast<const T*>(&raw);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      local_max = fmaxf(local_max, fabsf(static_cast<float>(x[i])));
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, off));
  }
  __shared__ float warp_max[kQuantizeThreads / 32];
  if ((tid & 31) == 0) {
    warp_max[tid >> 5] = local_max;
  }
  __syncthreads();
  float row_max = warp_max[0];
#pragma unroll
  for (int i = 1; i < kQuantizeThreads / 32; ++i) {
    row_max = fmaxf(row_max, warp_max[i]);
  }
  const float scale = PowerOfTwoScale(row_max);
  const float inv = 1.f / scale;
  if (tid == 0) {
    a_scales[row] = scale;
  }
  uint2* out = reinterpret_cast<uint2*>(a8 + static_cast<int64_t>(row) * k);
  for (int v = tid; v < vec_k; v += kQuantizeThreads) {
    const uint4 raw = a_row[v];
    const T* x = reinterpret_cast<const T*>(&raw);
    out[v] = make_uint2(PackE4M3x4(static_cast<float>(x[0]), static_cast<float>(x[1]), static_cast<float>(x[2]),
                                   static_cast<float>(x[3]), inv),
                        PackE4M3x4(static_cast<float>(x[4]), static_cast<float>(x[5]), static_cast<float>(x[6]),
                                   static_cast<float>(x[7]), inv));
  }
}

// Scale of each weight column of a slice for symmetric INT4 weights (q - 8) * s: |q - 8| <= 8, so no dequantized
// weight of a column exceeds 8 * max_g |s_g|. That bound may be beyond the activation type's range although the weights
// are not. `scales` is [groups][scale_stride] from the slice's first column.
template <typename T>
__global__ void __launch_bounds__(kColumnScaleThreads)
    Int4ColumnScalesToFp8Kernel(const T* __restrict__ scales, int scale_stride, int n_cols, int groups,
                                float* __restrict__ col_scales, float* __restrict__ col_inv_scales) {
  const int col = static_cast<int>(blockIdx.x) * kColumnScaleThreads + static_cast<int>(threadIdx.x);
  if (col >= n_cols) {
    return;
  }
  float max_scale = 0.f;
  for (int g = 0; g < groups; ++g) {
    max_scale = fmaxf(max_scale, fabsf(static_cast<float>(scales[static_cast<int64_t>(g) * scale_stride + col])));
  }
  const float s = PowerOfTwoScale(max_scale, /*shift*/ 3);
  col_scales[col] = s;
  col_inv_scales[col] = 1.f / s;
}

#endif  // defined(__CUDACC__)

}  // namespace fp8
}  // namespace onnxruntime::llm::kernels::fpA_intB_gemv
