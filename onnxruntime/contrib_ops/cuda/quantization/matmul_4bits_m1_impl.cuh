// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdio>
#include <type_traits>

#include "core/providers/cuda/cu_inc/common.cuh"
#include "contrib_ops/cuda/quantization/matmul_4bits_m1_kernel.cuh"
#include "contrib_ops/cuda/quantization/matmul_4bits_m1.cuh"
// Include after common.cuh defines SHARED_PROVIDER.
#include "core/platform/env_var_utils.h"

namespace onnxruntime {
namespace contrib {
namespace cuda {

// Opt-in receipts let operator tests verify launches across the provider boundary.
inline void LogMatMul4BitsM1Dispatch(int n, int k, int block_size, bool has_zero_point, int unroll) {
  static const bool enabled =
      ParseEnvironmentVariableWithDefault<bool>("ORT_MATMUL4BITS_M1_LOG_DISPATCH", false);
  if (enabled && cudaPeekAtLastError() == cudaSuccess) {
    std::fprintf(stderr, "[MatMul4BitsM1] K=%d N=%d block_size=%d has_zp=%d unroll=%d\n",
                 k, n, block_size, has_zero_point ? 1 : 0, unroll);
  }
}

template <class T>
bool TryMatMul4BitsM1(
    T* output,
    const T* a_data,
    const uint8_t* b_data_quant,
    const T* scales_data,
    const uint8_t* zero_points,
    int n,
    int k,
    int block_size,
    size_t shared_mem_per_block,
    cudaStream_t stream) {
  if (n % kColsPerThreadBlock != 0 || k % kElementsPerThreadPerIteration != 0) {
    return false;
  }

  const int blocks_per_K = (k + block_size - 1) / block_size;
  const size_t shared_mem_size =
      sizeof(T) * blocks_per_K * kColsPerThreadBlock +
      static_cast<size_t>(zero_points != nullptr ? (blocks_per_K + 1) / 2 * kColsPerThreadBlock * 2 : 0);
  if (shared_mem_size > shared_mem_per_block) {
    return false;
  }

  dim3 blocks((n + kColsPerThreadBlock - 1) / kColsPerThreadBlock, 1);
  dim3 threads(onnxruntime::cuda::GPU_WARP_SIZE_HOST, kColsPerThreadBlock);
  if constexpr (std::is_same_v<T, half>) {
    // Modes 0 = staged, 1 = direct with unroll 16, 2 = shape heuristic.
    // Cache the mode to keep launches consistent with captured graphs.
    static const int experiment = [] {
      const auto value = GetEnvironmentVar("ORT_MATMUL4BITS_M1_EXPERIMENT");
      const auto mode = ParseMatMul4BitsM1Experiment(value);
      if (!mode.has_value()) {
        LOGS_DEFAULT(WARNING) << "Invalid ORT_MATMUL4BITS_M1_EXPERIMENT value \"" << value
                              << "\". Expected 0, 1 or 2. Using mode 0.";
      }
      return mode.value_or(0);
    }();
    const int direct_unroll = SelectMatMul4BitsM1DirectUnroll(experiment, n, k, block_size, zero_points != nullptr);
    if (direct_unroll == 4) {
      MatMulFloat4BitsKernelM1<T, 32, false, false, true, 4><<<blocks, threads, 0, stream>>>(
          output, a_data, b_data_quant, scales_data, nullptr, 1, n, k, blocks_per_K);
      LogMatMul4BitsM1Dispatch(n, k, block_size, zero_points != nullptr, 4);
      return true;
    }
    if (direct_unroll == 16) {
      MatMulFloat4BitsKernelM1<T, 32, false, false, true, 16><<<blocks, threads, 0, stream>>>(
          output, a_data, b_data_quant, scales_data, nullptr, 1, n, k, blocks_per_K);
      LogMatMul4BitsM1Dispatch(n, k, block_size, zero_points != nullptr, 16);
      return true;
    }
  }

#define MATMUL_FLOAT4B_M1_DISPATCH(bs)                                                    \
  if (zero_points != nullptr) {                                                           \
    MatMulFloat4BitsKernelM1<T, bs, true><<<blocks, threads, shared_mem_size, stream>>>(  \
        output, a_data, b_data_quant, scales_data, zero_points, 1, n, k, blocks_per_K);   \
  } else {                                                                                \
    MatMulFloat4BitsKernelM1<T, bs, false><<<blocks, threads, shared_mem_size, stream>>>( \
        output, a_data, b_data_quant, scales_data, nullptr, 1, n, k, blocks_per_K);       \
  }

  if (block_size == 16) {
    MATMUL_FLOAT4B_M1_DISPATCH(16)
  } else if (block_size == 32) {
    MATMUL_FLOAT4B_M1_DISPATCH(32)
  } else if (block_size == 64) {
    MATMUL_FLOAT4B_M1_DISPATCH(64)
  } else if (block_size == 128) {
    MATMUL_FLOAT4B_M1_DISPATCH(128)
  } else {
    ORT_THROW("block size ", block_size, " is not supported");
  }
#undef MATMUL_FLOAT4B_M1_DISPATCH
  LogMatMul4BitsM1Dispatch(n, k, block_size, zero_points != nullptr, 0);
  return true;
}

}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
