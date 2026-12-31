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
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include "core/providers/cuda/cuda_common.h"
#include "contrib_ops/cuda/llm/fpA_intB_gemv/fpA_intB_gemv.h"
#include "contrib_ops/cuda/llm/fpA_intB_gemv/details.h"
#include "contrib_ops/cuda/llm/fpA_intB_gemv/fp8_prefill.cuh"
#include "contrib_ops/cuda/llm/fpA_intB_gemv/int8_dequant.cuh"
#include "contrib_ops/cuda/llm/fpA_intB_gemv/overlap_launch.cuh"
#include "core/providers/cuda/cu_inc/pdl.cuh"

namespace onnxruntime::llm {
namespace kernels {
namespace fpA_intB_gemv {

namespace {

// Launched to find out whether the driver accepts the attribute of programmatic dependent launch. It has a parameter because
// cudaLaunchKernelEx puts the arguments into an array, and MSVC rejects an empty one.
__global__ void OverlapProbeKernel(int /*unused*/) {}

}  // namespace

bool OverlapAvailable() {
  static onnxruntime::cuda::CudaPerDeviceFlag available;
  return available.Get([](int device) {
    if (!onnxruntime::cuda::DensePdlEnabled() ||
        !onnxruntime::cuda::DeviceRunsSm90Kernels(device, OverlapProbeKernel)) {
      return false;
    }
    cudaStream_t stream = nullptr;
    if (cudaStreamCreate(&stream) != cudaSuccess) {
      static_cast<void>(cudaGetLastError());
      return false;
    }
    const bool accepted = TryLaunchOverlapping(OverlapProbeKernel, dim3(1), dim3(1), stream, 0);
    static_cast<void>(cudaStreamDestroy(stream));
    return accepted;
  });
}

void kernel_launcher(int kernel_arch, Params& params, cudaStream_t s) {
  params.overlapped = false;

#define EXEC(KType, A, B, Layout, ConverterInterleave)                                                       \
  if (params.type == KType) {                                                                                \
    select_gs<kernel_type_traits<KType>::isGroupwise, KernelDetails<A, B, Layout, ConverterInterleave, 64>>( \
        params, s);                                                                                          \
    return;                                                                                                  \
  }

// This is not used since there is no alpha for MatMulNBits currently.
#define EXEC_W4A8(KType, A, B, Layout, ConverterInterleave)                                                   \
  if (params.type == KType && params.apply_alpha_in_advance) {                                                \
    select_gs<kernel_type_traits<KType>::isGroupwise, KernelDetails<A, B, Layout, ConverterInterleave, 128>>( \
        params, s);                                                                                           \
    return;                                                                                                   \
  }

  ORT_ENFORCE(kernel_arch >= 75, "Unsupported CUDA kernel architecture: ", kernel_arch);
#if USE_COMPACT_FPA_INTB_GEMM
  ORT_ENFORCE(kernel_arch < 90 || kernel_arch >= 100,
              "The compact fpA_intB GEMV does not support the SM90 weight layout");
  ORT_ENFORCE(params.type == KernelType::FP16Int8Groupwise || params.type == KernelType::FP16Int4Groupwise ||
                  params.type == KernelType::FP16Int2Groupwise ||
                  params.type == KernelType::BF16Int8Groupwise || params.type == KernelType::BF16Int4Groupwise ||
                  params.type == KernelType::BF16Int2Groupwise,
              "The compact fpA_intB GEMV supports only FP16/BF16 groupwise kernels");
  EXEC(KernelType::FP16Int8Groupwise, FP16DetailsA, Int8DetailsW, ColumnMajorInterleaved, true);
  EXEC(KernelType::FP16Int4Groupwise, FP16DetailsA, Int4DetailsW, ColumnMajorInterleaved, true);
  EXEC(KernelType::FP16Int2Groupwise, FP16DetailsA, Int2DetailsW, ColumnMajorInterleaved, true);
  EXEC(KernelType::BF16Int8Groupwise, BF16DetailsA, Int8DetailsW, ColumnMajorInterleaved, true);
  EXEC(KernelType::BF16Int4Groupwise, BF16DetailsA, Int4DetailsW, ColumnMajorInterleaved, true);
  EXEC(KernelType::BF16Int2Groupwise, BF16DetailsA, Int2DetailsW, ColumnMajorInterleaved, true);
#else
  if (kernel_arch < 80) {
    EXEC(KernelType::FP16Int8Groupwise, FP16DetailsA, Int8DetailsW, ColumnMajorInterleaved, true);
    EXEC(KernelType::FP16Int4Groupwise, FP16DetailsA, Int4DetailsW, ColumnMajorInterleaved, true);
    EXEC(KernelType::FP16Int2Groupwise, FP16DetailsA, Int2DetailsW, ColumnMajorInterleaved, true);
#ifndef EXCLUDE_SM_90
  } else if (kernel_arch >= 90 && kernel_arch < 100) {
    // Dispatchers for W4A8 groupwise
    // EXEC_W4A8(KernelType::FP16Int4Groupwise, FP16DetailsA, Int4DetailsW, ColumnMajorInterleavedForHopper, true);
    // EXEC_W4A8(KernelType::BF16Int4Groupwise, BF16DetailsA, Int4DetailsW, ColumnMajorInterleavedForHopper, true);

    EXEC(KernelType::FP16Int8Groupwise, FP16DetailsA, Int8DetailsW, ColumnMajorInterleavedForHopper, true);
    EXEC(KernelType::FP16Int4Groupwise, FP16DetailsA, Int4DetailsW, ColumnMajorInterleavedForHopper, true);

    EXEC(KernelType::BF16Int8Groupwise, BF16DetailsA, Int8DetailsW, ColumnMajorInterleavedForHopper, true);
    EXEC(KernelType::BF16Int4Groupwise, BF16DetailsA, Int4DetailsW, ColumnMajorInterleavedForHopper, true);
#endif
  } else {
    // if (arch >= 89)
    // {
    //     EXEC_W4A8(KernelType::FP16Int4Groupwise, FP16DetailsA, Int4DetailsW, ColumnMajorInterleaved, true);
    //     EXEC_W4A8(KernelType::BF16Int4Groupwise, BF16DetailsA, Int4DetailsW, ColumnMajorInterleaved, true);
    // }
    EXEC(KernelType::FP16Int8Groupwise, FP16DetailsA, Int8DetailsW, ColumnMajorInterleaved, true);
    EXEC(KernelType::FP16Int4Groupwise, FP16DetailsA, Int4DetailsW, ColumnMajorInterleaved, true);
    EXEC(KernelType::FP16Int2Groupwise, FP16DetailsA, Int2DetailsW, ColumnMajorInterleaved, true);

    EXEC(KernelType::BF16Int8Groupwise, BF16DetailsA, Int8DetailsW, ColumnMajorInterleaved, true);
    EXEC(KernelType::BF16Int4Groupwise, BF16DetailsA, Int4DetailsW, ColumnMajorInterleaved, true);
    EXEC(KernelType::BF16Int2Groupwise, BF16DetailsA, Int2DetailsW, ColumnMajorInterleaved, true);
  }
#endif
#undef EXEC_W4A8
#undef EXEC
  ORT_THROW("No fpA_intB GEMV kernel for this (kernel_arch, KernelType) combination");
}

bool is_supported(int device_arch, int kernel_arch, KernelType kernel_type) {
  if (device_arch < 75 || kernel_arch < 75) {
    return false;
  }

  const bool is_fp16 = kernel_type == KernelType::FP16Int8Groupwise ||
                       kernel_type == KernelType::FP16Int4Groupwise ||
                       kernel_type == KernelType::FP16Int2Groupwise;
  const bool is_bf16 = kernel_type == KernelType::BF16Int8Groupwise ||
                       kernel_type == KernelType::BF16Int4Groupwise ||
                       kernel_type == KernelType::BF16Int2Groupwise;
#if USE_COMPACT_FPA_INTB_GEMM
  const bool is_sm90_layout = kernel_arch >= 90 && kernel_arch < 100;
  if (!is_fp16 && !is_bf16) {
    return false;
  }
  if ((device_arch < 80 || kernel_arch < 80) && is_bf16) {
    return false;
  }
  return !is_sm90_layout;
#else
  if (!is_fp16 && !is_bf16) {
    return false;
  }
  if ((device_arch < 80 || kernel_arch < 80) && is_bf16) {
    return false;
  }
  if (kernel_arch >= 90 && kernel_arch < 100) {
    // No 2-bit instantiation exists for the native Hopper (ColumnMajorInterleavedForHopper) layout.
    if (kernel_type == KernelType::FP16Int2Groupwise || kernel_type == KernelType::BF16Int2Groupwise) {
      return false;
    }
    if (device_arch < 90 || device_arch >= 100) {
      return false;
    }
#ifdef EXCLUDE_SM_90
    return false;
#endif
  }
  return true;
#endif
}

bool dequantize_int8_interleaved(KernelType type, const void* weight, const void* scales, void* out, int n, int k,
                                 int group_size, cudaStream_t stream) {
  const bool is_bf16 = type == KernelType::BF16Int8Groupwise;
  if (!is_bf16 && type != KernelType::FP16Int8Groupwise) {
    return false;
  }
  const bool group_ok = group_size >= dequant::kChunkK && (group_size & (group_size - 1)) == 0 && k % group_size == 0;
  const auto aligned = [](const void* p, uintptr_t a) { return reinterpret_cast<uintptr_t>(p) % a == 0; };
  if (n <= 0 || n % 16 != 0 || k <= 0 || k % 64 != 0 || !group_ok || !aligned(weight, 16) || !aligned(out, 16) ||
      !aligned(scales, 4) || static_cast<int64_t>(n / 2) * (k / dequant::kChunkK) >= (int64_t{1} << 31) - dequant::kThreads) {
    return false;
  }

  int chunk_group_shift = 0;
  while ((dequant::kChunkK << chunk_group_shift) < group_size) {
    ++chunk_group_shift;
  }
  const int total = (n / 2) * (k / dequant::kChunkK);
  const int blocks = (total + dequant::kThreads - 1) / dequant::kThreads;
  if (is_bf16) {
    dequant::DequantizeInt8InterleavedKernel<__nv_bfloat16><<<blocks, dequant::kThreads, 0, stream>>>(
        static_cast<const uint8_t*>(weight), static_cast<const __nv_bfloat16*>(scales),
        static_cast<__nv_bfloat16*>(out), n, k, chunk_group_shift);
  } else {
    dequant::DequantizeInt8InterleavedKernel<half><<<blocks, dequant::kThreads, 0, stream>>>(
        static_cast<const uint8_t*>(weight), static_cast<const half*>(scales), static_cast<half*>(out), n, k,
        chunk_group_shift);
  }
  return true;
}

template <typename Details>
bool launch_dequantize_interleaved(const void* weight, const void* scales, void* out, int n_cols, int k,
                                   int group_size, int scale_stride, cudaStream_t s,
                                   const float* col_inv_scale);  // dispatcher.h

bool dequantize_int4_interleaved(KernelType type, const void* weight, const void* scales, void* out, int n_cols,
                                 int k, int group_size, int scale_stride, cudaStream_t stream) {
  const auto aligned = [](const void* p, uintptr_t a) { return reinterpret_cast<uintptr_t>(p) % a == 0; };
  if (!aligned(weight, 16) || !aligned(out, 16) || !aligned(scales, 2) || scale_stride < n_cols) {
    return false;
  }
  if (type == KernelType::BF16Int4Groupwise) {
    return launch_dequantize_interleaved<KernelDetails<BF16DetailsA, Int4DetailsW, ColumnMajorInterleaved, true, 64>>(
        weight, scales, out, n_cols, k, group_size, scale_stride, stream, nullptr);
  }
  if (type == KernelType::FP16Int4Groupwise) {
    return launch_dequantize_interleaved<KernelDetails<FP16DetailsA, Int4DetailsW, ColumnMajorInterleaved, true, 64>>(
        weight, scales, out, n_cols, k, group_size, scale_stride, stream, nullptr);
  }
  return false;
}

bool int4_column_scales_to_fp8(KernelType type, const void* scales, float* col_scales, float* col_inv_scales,
                               int n_cols, int k, int group_size, int scale_stride, cudaStream_t stream) {
  const bool is_bf16 = type == KernelType::BF16Int4Groupwise;
  if ((!is_bf16 && type != KernelType::FP16Int4Groupwise) || reinterpret_cast<uintptr_t>(scales) % 2 != 0 ||
      scale_stride < n_cols || n_cols <= 0 || group_size <= 0 || k % group_size != 0) {
    return false;
  }
  const int column_blocks = (n_cols + fp8::kColumnScaleThreads - 1) / fp8::kColumnScaleThreads;
  if (is_bf16) {
    fp8::Int4ColumnScalesToFp8Kernel<__nv_bfloat16><<<column_blocks, fp8::kColumnScaleThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(scales), scale_stride, n_cols, k / group_size, col_scales, col_inv_scales);
  } else {
    fp8::Int4ColumnScalesToFp8Kernel<half><<<column_blocks, fp8::kColumnScaleThreads, 0, stream>>>(
        static_cast<const half*>(scales), scale_stride, n_cols, k / group_size, col_scales, col_inv_scales);
  }
  return cudaGetLastError() == cudaSuccess;
}

bool dequantize_int4_interleaved_to_fp8(KernelType type, const void* weight, const void* scales, uint8_t* out,
                                        float* col_scales, float* col_inv_scales, int n_cols, int k, int group_size,
                                        int scale_stride, cudaStream_t stream) {
  const auto aligned = [](const void* p, uintptr_t a) { return reinterpret_cast<uintptr_t>(p) % a == 0; };
  if (!aligned(weight, 16) || !aligned(out, 16) ||
      !int4_column_scales_to_fp8(type, scales, col_scales, col_inv_scales, n_cols, k, group_size, scale_stride,
                                 stream)) {
    return false;
  }
  if (type == KernelType::BF16Int4Groupwise) {
    return launch_dequantize_interleaved<KernelDetails<BF16DetailsA, Int4DetailsW, ColumnMajorInterleaved, true, 64>>(
        weight, scales, out, n_cols, k, group_size, scale_stride, stream, col_inv_scales);
  }
  return launch_dequantize_interleaved<KernelDetails<FP16DetailsA, Int4DetailsW, ColumnMajorInterleaved, true, 64>>(
      weight, scales, out, n_cols, k, group_size, scale_stride, stream, col_inv_scales);
}

bool quantize_rows_to_fp8(KernelType type, const void* a, uint8_t* a8, float* a_scales, int m, int k,
                          cudaStream_t stream) {
  const bool is_bf16 = type == KernelType::BF16Int4Groupwise || type == KernelType::BF16Int8Groupwise;
  const bool is_fp16 = type == KernelType::FP16Int4Groupwise || type == KernelType::FP16Int8Groupwise;
  const auto aligned = [](const void* p, uintptr_t al) { return reinterpret_cast<uintptr_t>(p) % al == 0; };
  if ((!is_bf16 && !is_fp16) || m <= 0 || k <= 0 || k % 8 != 0 || !aligned(a, 16) || !aligned(a8, 8)) {
    return false;
  }
  if (is_bf16) {
    fp8::QuantizeRowsToFp8Kernel<__nv_bfloat16><<<m, fp8::kQuantizeThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(a), a8, a_scales, k);
  } else {
    fp8::QuantizeRowsToFp8Kernel<half><<<m, fp8::kQuantizeThreads, 0, stream>>>(static_cast<const half*>(a), a8,
                                                                                a_scales, k);
  }
  return cudaGetLastError() == cudaSuccess;
}

int dequantize_int4_slice_columns() {
  return 4 * KernelDetails<BF16DetailsA, Int4DetailsW, ColumnMajorInterleaved, true, 64>::kInterleave;
}

namespace {

bool IsBf16W8A8(KernelType type) {
  return type == KernelType::BF16Int8Groupwise || type == KernelType::BF16Int4Groupwise;
}

bool IsInt4W8A8(KernelType type) {
  return type == KernelType::BF16Int4Groupwise || type == KernelType::FP16Int4Groupwise;
}

bool SupportsW8A8(KernelType type) {
  return IsBf16W8A8(type) || type == KernelType::FP16Int8Groupwise || type == KernelType::FP16Int4Groupwise;
}

}  // namespace

bool dequantize_int8_interleaved_to_row_int8(KernelType type, const void* weight, const void* scales,
                                             int8_t* w_i8, float* w_scales, int n, int k, int group_size,
                                             cudaStream_t stream) {
  if (!SupportsW8A8(type)) {
    return false;
  }
  const bool group_ok = group_size >= dequant::kChunkK && (group_size & (group_size - 1)) == 0 && k % group_size == 0;
  const auto aligned = [](const void* p, uintptr_t a) { return reinterpret_cast<uintptr_t>(p) % a == 0; };
  if (n <= 0 || n % 16 != 0 || k <= 0 || k % 64 != 0 || !group_ok || !aligned(weight, 16) || !aligned(w_i8, 16) ||
      !aligned(scales, 4) || !aligned(w_scales, 16)) {
    return false;
  }
  int chunk_group_shift = 0;
  while ((dequant::kChunkK << chunk_group_shift) < group_size) {
    ++chunk_group_shift;
  }
  const auto* w = static_cast<const uint8_t*>(weight);
  const dim3 blocks(n / 2);
  if (IsBf16W8A8(type)) {
    const auto kernel = IsInt4W8A8(type) ? dequant::DequantizeInt8InterleavedToRowInt8Kernel<__nv_bfloat16, 4>
                                         : dequant::DequantizeInt8InterleavedToRowInt8Kernel<__nv_bfloat16, 8>;
    kernel<<<blocks, 128, 0, stream>>>(w, static_cast<const __nv_bfloat16*>(scales), w_i8, w_scales, n, k,
                                       chunk_group_shift);
  } else {
    const auto kernel = IsInt4W8A8(type) ? dequant::DequantizeInt8InterleavedToRowInt8Kernel<half, 4>
                                         : dequant::DequantizeInt8InterleavedToRowInt8Kernel<half, 8>;
    kernel<<<blocks, 128, 0, stream>>>(w, static_cast<const half*>(scales), w_i8, w_scales, n, k, chunk_group_shift);
  }
  return true;
}

bool quantize_rows_to_int8(KernelType type, const void* a, int8_t* a_i8, float* a_scales, int m, int k,
                           cudaStream_t stream) {
  if (!SupportsW8A8(type)) {
    return false;
  }
  const bool is_bf16 = IsBf16W8A8(type);
  const auto aligned = [](const void* p, uintptr_t al) { return reinterpret_cast<uintptr_t>(p) % al == 0; };
  if (m <= 0 || k <= 0 || k % 8 != 0 || !aligned(a, 16) || !aligned(a_i8, 8)) {
    return false;
  }
  if (is_bf16) {
    dequant::QuantizeRowsToInt8Kernel<__nv_bfloat16><<<m, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(a), a_i8, a_scales, m, k);
  } else {
    dequant::QuantizeRowsToInt8Kernel<half><<<m, 256, 0, stream>>>(
        static_cast<const half*>(a), a_i8, a_scales, m, k);
  }
  return true;
}

bool dequantize_int32_gemm_output(KernelType type, const int32_t* c_i32, const float* a_scales,
                                  const float* w_scales, const void* a, const void* weight, const void* scales,
                                  void* out, int m, int n, int k, int group_size, cudaStream_t stream) {
  if (!SupportsW8A8(type)) {
    return false;
  }
  if (m <= 0 || n <= 0 || n % 4 != 0 || reinterpret_cast<uintptr_t>(out) % 8 != 0) {
    return false;
  }
  const int64_t total = static_cast<int64_t>(m) * (n / 4);
  const int blocks = static_cast<int>((total + 255) / 256);
  if (IsBf16W8A8(type)) {
    const auto kernel = IsInt4W8A8(type) ? dequant::DequantizeInt32GemmOutputKernel<__nv_bfloat16, 4>
                                         : dequant::DequantizeInt32GemmOutputKernel<__nv_bfloat16, 8>;
    kernel<<<blocks, 256, 0, stream>>>(
        c_i32, a_scales, w_scales, static_cast<const __nv_bfloat16*>(a), static_cast<const uint8_t*>(weight),
        static_cast<const __nv_bfloat16*>(scales), static_cast<__nv_bfloat16*>(out), m, n, k, group_size);
  } else {
    const auto kernel = IsInt4W8A8(type) ? dequant::DequantizeInt32GemmOutputKernel<half, 4>
                                         : dequant::DequantizeInt32GemmOutputKernel<half, 8>;
    kernel<<<blocks, 256, 0, stream>>>(
        c_i32, a_scales, w_scales, static_cast<const half*>(a), static_cast<const uint8_t*>(weight),
        static_cast<const half*>(scales), static_cast<half*>(out), m, n, k, group_size);
  }
  return true;
}

}  // namespace fpA_intB_gemv
}  // namespace kernels
}  // namespace onnxruntime::llm
#endif
