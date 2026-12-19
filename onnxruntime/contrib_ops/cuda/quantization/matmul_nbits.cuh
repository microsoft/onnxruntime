// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once
#include "core/providers/cuda/shared_inc/cuda_utils.h"

namespace onnxruntime {
namespace contrib {
namespace cuda {

constexpr bool IsSupportedSingleRowGemvShape(bool has_zero_points, int m, int n, int k, int block_size) {
  if (has_zero_points || m != 1 || (block_size != 32 && block_size != 64)) {
    return false;
  }
  return (n == 32 && k == 2880) ||
         (n == 248320 && k == 2560 && block_size == 32);
}

inline constexpr int kMatMul8BitsDefaultMaxRows = 5;
inline constexpr int kMatMul8BitsSm121Fp16MaxRows = 8;
inline constexpr int kMatMul8BitsFp32MaxRows = 32;

constexpr bool IsMatMul8BitsSmallM(
    int m,
    int n,
    int k,
    int block_size,
    int device_sm,
    bool is_fp16) {
  if (m >= 1 && m <= kMatMul8BitsDefaultMaxRows) {
    return true;
  }

  return m > kMatMul8BitsDefaultMaxRows &&
         m <= kMatMul8BitsSm121Fp16MaxRows &&
         device_sm == 121 &&
         is_fp16 &&
         n == 200064 &&
         k == 3584 &&
         block_size == 64;
}

template <class T>
bool TryMatMulUnaligned4Bits(
    T* output, const T* a_data, const uint8_t* b_data_quant, const T* scales_data,
    int m, int n, int k, size_t shared_mem_per_block, cudaStream_t stream);

template <class T>
bool TryMatMul2Bits(
    T* output,
    const T* a_data,
    const uint8_t* b_data_quant,
    const T* scales_data,
    const uint8_t* zero_points,
    int m,
    int n,
    int k,
    int block_size,
    int device_sm,
    size_t shared_mem_per_block,
    cudaStream_t stream);

template <class T>
bool TryMatMul4Bits(
    T* output,
    const T* a_data,
    const uint8_t* b_data_quant,
    const T* scales_data,
    const uint8_t* zero_points,
    const T* bias_data,
    int m,
    int n,
    int k,
    int block_size,
    size_t shared_mem_per_block,
    cudaStream_t stream);

template <class T>
bool TryMatMul8Bits(
    T* output,
    const T* a_data,
    const uint8_t* b_data_quant,
    const T* scales_data,
    const uint8_t* zero_points,
    int m,
    int n,
    int k,
    int block_size,
    int device_sm,
    size_t shared_mem_per_block,
    cudaStream_t stream);

template <class T>
bool TryMatMulNBits(
    int bits,
    T* output,
    const T* a_data,
    const uint8_t* b_data_quant,
    const T* scales_data,
    const uint8_t* zero_points,
    const T* bias_data,
    int m,
    int n,
    int k,
    int block_size,
    size_t shared_mem_per_block,
    cudaStream_t stream,
    int device_sm) {
  if (bits == 8) {
    if (bias_data != nullptr) {
      return false;
    }
    return TryMatMul8Bits<T>(output, a_data, b_data_quant, scales_data, zero_points,
                             m, n, k, block_size, device_sm, shared_mem_per_block, stream);
  }

  if (bits == 4) {
    return TryMatMul4Bits<T>(output, a_data, b_data_quant, scales_data, zero_points, bias_data,
                             m, n, k, block_size, shared_mem_per_block, stream);
  }

  if (bits == 2) {
    if (bias_data != nullptr) {
      return false;
    }
    return TryMatMul2Bits<T>(output, a_data, b_data_quant, scales_data, zero_points,
                             m, n, k, block_size, device_sm, shared_mem_per_block, stream);
  }

  return false;
}

// Adds a per-column bias of shape [n] to the output of shape [m, n] (row-major).
// Used as a fallback when the fused bias GEMV specialization does not apply.
template <class T>
void LaunchMatMulNBitsBiasAdd(
    T* output,
    const T* bias_data,
    int m,
    int n,
    cudaStream_t stream);

}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
