// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include "core/providers/cuda/cu_inc/common.cuh"
#include "core/providers/cuda/cu_inc/cuda_type_helper.cuh"
#include "contrib_ops/cuda/quantization/matmul_8bits_batched.cuh"

namespace onnxruntime {
namespace contrib {
namespace cuda {
namespace {

constexpr int kKPerIteration8b = 256;  // 32 lanes x 8 elements

template <class T>
struct Activation8b;

template <>
struct Activation8b<float> {
  static __device__ __forceinline__ void Load(const float* p, float (&v)[8]) {
    const float4 lo = *reinterpret_cast<const float4*>(p);
    const float4 hi = *reinterpret_cast<const float4*>(p + 4);
    v[0] = lo.x;
    v[1] = lo.y;
    v[2] = lo.z;
    v[3] = lo.w;
    v[4] = hi.x;
    v[5] = hi.y;
    v[6] = hi.z;
    v[7] = hi.w;
  }
  static __device__ __forceinline__ float ToFloat(float v) { return v; }
  static __device__ __forceinline__ float FromFloat(float v) { return v; }
};

template <>
struct Activation8b<half> {
  static __device__ __forceinline__ void Load(const half* p, float (&v)[8]) {
    const uint4 raw = *reinterpret_cast<const uint4*>(p);
    const half2* h2 = reinterpret_cast<const half2*>(&raw);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 f = __half22float2(h2[i]);
      v[2 * i] = f.x;
      v[2 * i + 1] = f.y;
    }
  }
  static __device__ __forceinline__ float ToFloat(half v) { return __half2float(v); }
  static __device__ __forceinline__ half FromFloat(float v) { return __float2half_rn(v); }
};

template <>
struct Activation8b<nv_bfloat16> {
  static __device__ __forceinline__ void Load(const nv_bfloat16* p, float (&v)[8]) {
    const uint4 raw = *reinterpret_cast<const uint4*>(p);
    const nv_bfloat16* b = reinterpret_cast<const nv_bfloat16*>(&raw);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      v[i] = __bfloat162float(b[i]);
    }
  }
  static __device__ __forceinline__ float ToFloat(nv_bfloat16 v) { return __bfloat162float(v); }
  static __device__ __forceinline__ nv_bfloat16 FromFloat(float v) { return __float2bfloat16_rn(v); }
};

// Small-M GEMV over row-major [N, K] INT8 weights with one scale (and optional zero point) per block of K.
// Each warp owns kCols output columns of kRows activation rows, so one pass over K streams every weight byte once
// and reuses each lane's 8 activations per row across the warp's columns. A weight byte q becomes the exact
// float q - zp through the 2^23 + q bit pattern (one byte permute and one subtract), and the block scale is
// applied once per 8-element partial dot product.
template <class T, int block_size, bool has_zero_point, int kRows, int kCols, int kWarps, int kUnroll>
__global__ void __launch_bounds__(kWarps * 32) MatMulFloat8bKernelSmallM(
    T* __restrict__ output,
    const T* __restrict__ a_data,
    const uint8_t* __restrict__ b_data_quant,
    const T* __restrict__ scales_data,
    const uint8_t* __restrict__ zero_points,
    int m,
    int n,
    int k,
    int blocks_per_K) {
  constexpr int kValues = kRows * kCols;
  static_assert(kValues == 8 || kValues == 16 || kValues == 32, "the transpose reduction needs 8, 16 or 32 values");
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int col0 = (static_cast<int>(blockIdx.x) * kWarps + warp) * kCols;
  const int row0 = static_cast<int>(blockIdx.y) * kRows;
  const int valid = m - row0;
  if (col0 >= n) return;

  float acc[kValues];
#pragma unroll
  for (int i = 0; i < kValues; ++i) acc[i] = 0.0f;

  const int lane_k = lane * 8;
#pragma unroll kUnroll
  for (int k0 = 0; k0 < k; k0 += kKPerIteration8b) {
    const int kk = k0 + lane_k;
    if (kk < k) {
      uint64_t w[kCols];
      float scale[kCols];
      float bias[kCols];
#pragma unroll
      for (int c = 0; c < kCols; ++c) {
        const size_t col = static_cast<size_t>(col0 + c);
        const size_t meta = col * blocks_per_K + kk / block_size;
        w[c] = __ldg(reinterpret_cast<const unsigned long long*>(b_data_quant + col * k + kk));
        scale[c] = Activation8b<T>::ToFloat(scales_data[meta]);
        bias[c] = 8388608.0f + static_cast<float>(has_zero_point ? zero_points[meta] : uint8_t{128});
      }
      float av[kRows][8];
#pragma unroll
      for (int r = 0; r < kRows; ++r) {
        if (r < valid) {
          Activation8b<T>::Load(a_data + static_cast<size_t>(row0 + r) * k + kk, av[r]);
        } else {
#pragma unroll
          for (int j = 0; j < 8; ++j) av[r][j] = 0.0f;
        }
      }
#pragma unroll
      for (int c = 0; c < kCols; ++c) {
        const uint32_t lo = static_cast<uint32_t>(w[c]);
        const uint32_t hi = static_cast<uint32_t>(w[c] >> 32);
        float dq[8];
        dq[0] = __uint_as_float(__byte_perm(lo, 0x4B000000u, 0x7540)) - bias[c];
        dq[1] = __uint_as_float(__byte_perm(lo, 0x4B000000u, 0x7541)) - bias[c];
        dq[2] = __uint_as_float(__byte_perm(lo, 0x4B000000u, 0x7542)) - bias[c];
        dq[3] = __uint_as_float(__byte_perm(lo, 0x4B000000u, 0x7543)) - bias[c];
        dq[4] = __uint_as_float(__byte_perm(hi, 0x4B000000u, 0x7540)) - bias[c];
        dq[5] = __uint_as_float(__byte_perm(hi, 0x4B000000u, 0x7541)) - bias[c];
        dq[6] = __uint_as_float(__byte_perm(hi, 0x4B000000u, 0x7542)) - bias[c];
        dq[7] = __uint_as_float(__byte_perm(hi, 0x4B000000u, 0x7543)) - bias[c];
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
          float dot = 0.0f;
#pragma unroll
          for (int j = 0; j < 8; ++j) dot = fmaf(av[r][j], dq[j], dot);
          acc[r * kCols + c] = fmaf(dot, scale[c], acc[r * kCols + c]);
        }
      }
    }
  }

  // Transpose reduction: each halving step trades half of the remaining partials with the partner lane, so after
  // log2(kValues) steps lane l holds a partial of value l >> (5 - log2(kValues)); the remaining steps finish it.
  int count = kValues;
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    if (count > 1) {
      const int half_count = count >> 1;
      const bool upper = (lane & offset) != 0;
#pragma unroll
      for (int i = 0; i < kValues / 2; ++i) {
        if (i < half_count) {
          const float send = upper ? acc[i] : acc[i + half_count];
          const float keep = upper ? acc[i + half_count] : acc[i];
          acc[i] = keep + __shfl_xor_sync(0xffffffffu, send, offset);
        }
      }
      count = half_count;
    } else {
      acc[0] += __shfl_xor_sync(0xffffffffu, acc[0], offset);
    }
  }
  constexpr int kShift = kValues == 32 ? 0 : kValues == 16 ? 1 : 2;
  if ((lane & ((1 << kShift) - 1)) == 0) {
    const int value = lane >> kShift;
    const int r = value / kCols;
    const int c = value % kCols;
    if (r < valid) {
      output[static_cast<size_t>(row0 + r) * n + col0 + c] = Activation8b<T>::FromFloat(acc[0]);
    }
  }
}

template <class T, int kRows, int kCols, int kWarps, int kUnroll>
bool LaunchMatMul8bSmallM(T* output, const T* a_data, const uint8_t* b_data_quant, const T* scales_data,
                          const uint8_t* zero_points, int m, int n, int k, int block_size, cudaStream_t stream) {
  if (n % kCols != 0) return false;
  const int blocks_per_K = k / block_size;
  const dim3 grid((n / kCols + kWarps - 1) / kWarps, (m + kRows - 1) / kRows);
  const dim3 threads(kWarps * 32);
#define ORT_MATMUL_8B_SMALL_M(bs)                                                                                  \
  if (zero_points != nullptr) {                                                                                    \
    MatMulFloat8bKernelSmallM<T, bs, true, kRows, kCols, kWarps, kUnroll><<<grid, threads, 0, stream>>>(           \
        output, a_data, b_data_quant, scales_data, zero_points, m, n, k, blocks_per_K);                            \
  } else {                                                                                                         \
    MatMulFloat8bKernelSmallM<T, bs, false, kRows, kCols, kWarps, kUnroll><<<grid, threads, 0, stream>>>(          \
        output, a_data, b_data_quant, scales_data, nullptr, m, n, k, blocks_per_K);                                \
  }
  switch (block_size) {
    case 16:
      ORT_MATMUL_8B_SMALL_M(16)
      break;
    case 32:
      ORT_MATMUL_8B_SMALL_M(32)
      break;
    case 64:
      ORT_MATMUL_8B_SMALL_M(64)
      break;
    case 128:
      ORT_MATMUL_8B_SMALL_M(128)
      break;
    case 256:
      ORT_MATMUL_8B_SMALL_M(256)
      break;
    default:
      return false;
  }
#undef ORT_MATMUL_8B_SMALL_M
  return true;
}

}  // namespace

template <class T>
bool TryMatMul8BitsBatched(
    T* output,
    const T* a_data,
    const uint8_t* b_data_quant,
    const T* scales_data,
    const uint8_t* zero_points,
    int m,
    int n,
    int k,
    int block_size,
    cudaStream_t stream) {
  if (m < 1 || n < 1 || k % 8 != 0 || block_size < 8 || k % block_size != 0 ||
      reinterpret_cast<uintptr_t>(a_data) % 16 != 0 || reinterpret_cast<uintptr_t>(b_data_quant) % 8 != 0) {
    return false;
  }
  // Tiles tuned on H200 for a 262144 x 3072 head; larger M repeats 8-row tiles over the same weight stream.
  if (m == 1) {
    return LaunchMatMul8bSmallM<T, 1, 8, 8, 4>(output, a_data, b_data_quant, scales_data, zero_points, m, n, k,
                                               block_size, stream);
  }
  if (m == 2) {
    return LaunchMatMul8bSmallM<T, 2, 16, 4, 2>(output, a_data, b_data_quant, scales_data, zero_points, m, n, k,
                                                block_size, stream) ||
           LaunchMatMul8bSmallM<T, 2, 8, 4, 2>(output, a_data, b_data_quant, scales_data, zero_points, m, n, k,
                                               block_size, stream);
  }
  if (m <= 4) {
    return LaunchMatMul8bSmallM<T, 4, 8, 4, 1>(output, a_data, b_data_quant, scales_data, zero_points, m, n, k,
                                               block_size, stream);
  }
  return LaunchMatMul8bSmallM<T, 8, 4, 4, 1>(output, a_data, b_data_quant, scales_data, zero_points, m, n, k,
                                             block_size, stream);
}

}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime