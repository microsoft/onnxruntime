// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "contrib_ops/cuda/quantization/gather_packed.h"

#include <algorithm>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include "contrib_ops/cuda/quantization/gguf_quant_cuda.cuh"
#ifdef USE_TRELLIS
#include "contrib_ops/cuda/quantization/trellis/exl3_codebook.cuh"
#endif
#include "core/framework/allocator.h"
#include "core/providers/cuda/cuda_common.h"

namespace onnxruntime {
namespace contrib {
namespace cuda {

namespace {

#ifdef USE_TRELLIS
// Zero-scratch fused native EXL3 GatherPacked kernel: supports cols_kind == 1 (128-point normalized
// Sylvester Hadamard, K % 128 == 0) and cols_kind == 0 (unrotated, any K % 16 == 0).
template <typename CudaT, typename Tind, bool kHad128>
__global__ __launch_bounds__(256) void GatherPackedExl3Kernel(
    const uint8_t* __restrict__ codes,
    const Tind* __restrict__ indices,
    const float* __restrict__ pre,
    const float* __restrict__ post,
    CudaT* __restrict__ output,
    int64_t num_rows,
    int64_t vocab_size,
    int k,
    int rate_code) {
  const int64_t r_idx = static_cast<int64_t>(blockIdx.x);
  if (r_idx >= num_rows) return;
  const int64_t raw_id = static_cast<int64_t>(indices[r_idx]);
  const int64_t tok = (raw_id >= 0 && raw_id < vocab_size) ? raw_id : 0;
  const int64_t nt = vocab_size / 16;
  const int nw = rate_code >= 9 ? 8 * (rate_code - 7) + 4 : 8 * rate_code;
  const int64_t tile_row = tok / 16;
  const int in_row = static_cast<int>(tok % 16);
  const float post_val = post != nullptr ? __ldg(post + tok) : 1.0f;
  CudaT* dst_row = output + r_idx * static_cast<int64_t>(k);

  if constexpr (kHad128) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int num_blocks_128 = k / 128;
    for (int blk = warp; blk < num_blocks_128; blk += 8) {
      float v[4];
      const int k0 = blk * 128;
#pragma unroll
      for (int m = 0; m < 4; ++m) {
        const int col = k0 + lane + 32 * m;
        const int tile_i = col >> 4;
        const int c = col & 15;
        const int p = 8 * (4 * (in_row & 7) + ((c & 7) >> 1)) + 4 * (in_row >> 3) + 2 * (c >> 3) + (c & 1);
        const int64_t tile_idx = static_cast<int64_t>(tile_i) * nt + tile_row;
        v[m] = trellis::DecodeMul1Scalar(codes + tile_idx * nw * sizeof(uint32_t), rate_code, p);
      }
      trellis::Hadamard128Warp(v, lane);
#pragma unroll
      for (int m = 0; m < 4; ++m) {
        const int col = k0 + lane + 32 * m;
        float val = v[m] * trellis::kInvSqrt128;
        if (pre != nullptr) val *= __ldg(pre + col);
        val *= post_val;
        dst_row[col] = gguf_cuda::FloatToCudaType<CudaT>(val);
      }
    }
  } else {
    for (int col = static_cast<int>(threadIdx.x); col < k; col += static_cast<int>(blockDim.x)) {
      const int tile_i = col >> 4;
      const int c = col & 15;
      const int p = 8 * (4 * (in_row & 7) + ((c & 7) >> 1)) + 4 * (in_row >> 3) + 2 * (c >> 3) + (c & 1);
      const int64_t tile_idx = static_cast<int64_t>(tile_i) * nt + tile_row;
      float val = trellis::DecodeMul1Scalar(codes + tile_idx * nw * sizeof(uint32_t), rate_code, p);
      if (pre != nullptr) val *= __ldg(pre + col);
      val *= post_val;
      dst_row[col] = gguf_cuda::FloatToCudaType<CudaT>(val);
    }
  }
}

template <typename CudaT>
Status DispatchGatherPackedExl3(
    cudaStream_t stream,
    const GatherPackedTrellisParams& p,
    CudaT* output) {
  if (p.num_rows == 0) return Status::OK();
  const int k = static_cast<int>(p.k);
  const dim3 grid(static_cast<unsigned int>(p.num_rows));
  const dim3 block(256);

  if (p.indices_are_int64) {
    const auto* idx = static_cast<const int64_t*>(p.indices);
    if (p.had_in) {
      GatherPackedExl3Kernel<CudaT, int64_t, true><<<grid, block, 0, stream>>>(
          p.data, idx, p.pre, p.post, output, p.num_rows, p.vocab_size, k, p.rate_code);
    } else {
      GatherPackedExl3Kernel<CudaT, int64_t, false><<<grid, block, 0, stream>>>(
          p.data, idx, p.pre, p.post, output, p.num_rows, p.vocab_size, k, p.rate_code);
    }
  } else {
    const auto* idx = static_cast<const int32_t*>(p.indices);
    if (p.had_in) {
      GatherPackedExl3Kernel<CudaT, int32_t, true><<<grid, block, 0, stream>>>(
          p.data, idx, p.pre, p.post, output, p.num_rows, p.vocab_size, k, p.rate_code);
    } else {
      GatherPackedExl3Kernel<CudaT, int32_t, false><<<grid, block, 0, stream>>>(
          p.data, idx, p.pre, p.post, output, p.num_rows, p.vocab_size, k, p.rate_code);
    }
  }
  return CUDA_CALL(cudaGetLastError());
}
#endif  // USE_TRELLIS

template <typename CudaT, typename Tind>
__global__ __launch_bounds__(256) void GatherPackedKernel(
    const uint8_t* __restrict__ data,
    const Tind* __restrict__ indices,
    CudaT* __restrict__ output,
    int64_t num_rows,
    int64_t vocab_size,
    int k,
    int64_t row_bytes,
    int ggml_type) {
  const int64_t r = static_cast<int64_t>(blockIdx.x);
  if (r >= num_rows) return;
  const int64_t raw_id = static_cast<int64_t>(indices[r]);
  const int64_t tok = (raw_id >= 0 && raw_id < vocab_size) ? raw_id : 0;
  const uint8_t* row_ptr = data + tok * row_bytes;
  CudaT* dst_row = output + r * static_cast<int64_t>(k);

  // Unquantized rows can end partway through a sub-block.
  if ((k % 32) != 0) {
    for (int col = threadIdx.x; col < k; col += blockDim.x) {
      float value;
      if (ggml_type == gguf_quant::kGgmlTypeF32) {
        value = __uint_as_float(gguf_cuda::ReadU32Dev(row_ptr + static_cast<int64_t>(col) * 4));
      } else {
        const uint16_t bits = gguf_cuda::ReadU16Dev(row_ptr + static_cast<int64_t>(col) * 2);
        value = ggml_type == gguf_quant::kGgmlTypeF16 ? gguf_cuda::Fp16ToFloatDev(bits)
                                                      : gguf_cuda::Bf16ToFloatDev(bits);
      }
      dst_row[col] = gguf_cuda::FloatToCudaType<CudaT>(value);
    }
    return;
  }

  const int total_quarters = k / 8;
  for (int q_idx = threadIdx.x; q_idx < total_quarters; q_idx += blockDim.x) {
    float vals[8];
    gguf_cuda::DecodeGgufSubBlock8(row_ptr, ggml_type, q_idx >> 2, q_idx & 3, vals);
    CudaT* dst8 = dst_row + q_idx * 8;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      dst8[j] = gguf_cuda::FloatToCudaType<CudaT>(vals[j]);
    }
  }
}

template <typename CudaT>
Status DispatchGatherPackedByIndex(
    cudaStream_t stream,
    const uint8_t* data,
    const void* indices,
    bool indices_are_int64,
    CudaT* output,
    int64_t num_rows,
    int64_t vocab_size,
    int64_t k,
    int64_t row_bytes,
    int ggml_type) {
  ORT_RETURN_IF_NOT(k > 0 && k <= kGatherPackedMaxK, "GatherPacked requires K in 1..", kGatherPackedMaxK);
  ORT_RETURN_IF_NOT(num_rows >= 0 && num_rows <= kGatherPackedMaxRows,
                    "GatherPacked index count exceeds the CUDA grid limit");
  if (num_rows == 0) return Status::OK();
  ORT_RETURN_IF_NOT(vocab_size > 0 && row_bytes > 0, "GatherPacked requires nonempty packed rows");
  const dim3 grid(static_cast<unsigned int>(num_rows));
  const dim3 block(256);
  if (indices_are_int64) {
    GatherPackedKernel<CudaT, int64_t><<<grid, block, 0, stream>>>(
        data, static_cast<const int64_t*>(indices), output, num_rows, vocab_size, static_cast<int>(k), row_bytes,
        ggml_type);
  } else {
    GatherPackedKernel<CudaT, int32_t><<<grid, block, 0, stream>>>(
        data, static_cast<const int32_t*>(indices), output, num_rows, vocab_size, static_cast<int>(k), row_bytes,
        ggml_type);
  }
  return CUDA_CALL(cudaGetLastError());
}

}  // namespace

#ifdef USE_TRELLIS
Status LaunchGatherPackedTrellisCuda(
    cudaStream_t stream,
    const GatherPackedTrellisParams& params,
    void* output,
    int output_dtype) {
  if (output_dtype == 16) {
    return DispatchGatherPackedExl3<__nv_bfloat16>(stream, params, static_cast<__nv_bfloat16*>(output));
  } else if (output_dtype == 10) {
    return DispatchGatherPackedExl3<half>(stream, params, static_cast<half*>(output));
  } else if (output_dtype == 1) {
    return DispatchGatherPackedExl3<float>(stream, params, static_cast<float*>(output));
  }
  return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT, "Unsupported GatherPacked output_dtype=", output_dtype);
}
#endif  // USE_TRELLIS

Status LaunchGatherPackedCuda(
    cudaStream_t stream,
    const uint8_t* data,
    const void* indices,
    bool indices_are_int64,
    void* output,
    int output_dtype,
    int64_t num_rows,
    int64_t vocab_size,
    int64_t k,
    int64_t row_bytes,
    int ggml_type) {
  if (output_dtype == 16) {
    return DispatchGatherPackedByIndex<__nv_bfloat16>(
        stream, data, indices, indices_are_int64, static_cast<__nv_bfloat16*>(output), num_rows, vocab_size, k,
        row_bytes, ggml_type);
  } else if (output_dtype == 10) {
    return DispatchGatherPackedByIndex<half>(
        stream, data, indices, indices_are_int64, static_cast<half*>(output), num_rows, vocab_size, k, row_bytes,
        ggml_type);
  } else if (output_dtype == 1) {
    return DispatchGatherPackedByIndex<float>(
        stream, data, indices, indices_are_int64, static_cast<float*>(output), num_rows, vocab_size, k, row_bytes,
        ggml_type);
  }
  return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT, "Unsupported GatherPacked output_dtype=", output_dtype);
}

}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
