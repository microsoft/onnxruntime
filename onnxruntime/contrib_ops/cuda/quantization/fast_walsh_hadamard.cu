// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "contrib_ops/cuda/quantization/fast_walsh_hadamard.h"

#include <algorithm>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include "contrib_ops/cuda/quantization/gguf_quant_cuda.cuh"
#include "core/providers/cuda/cuda_common.h"
#include "core/providers/cuda/cuda_per_device_flag.h"

namespace onnxruntime {
namespace contrib {
namespace cuda {

namespace {

// Fast single-barrier 128-thread (4-warp) CTA kernel for block_size == 1024.
// Phase 1: each warp transforms its 256 elements in registers (h = 1..16 via shuffles, h = 32..128 in registers)
//          and stores into padded shared memory [32][33] without bank conflicts.
// Phase 2: after one __syncthreads(), each thread transforms two 4-tuples across the 4 warps (h = 256, 512),
//          applies inv_sqrt (and optional post_scale), and writes coalesced outputs.
template <typename CudaT, bool kUsePdl = false>
__global__ __launch_bounds__(128) void FastWalshHadamard1024Kernel(
    const CudaT* __restrict__ x,
    const float* __restrict__ pre_scale,
    const float* __restrict__ post_scale,
    CudaT* __restrict__ y,
    int64_t total_blocks,
    int64_t blocks_per_row,
    int64_t k,
    float inv_sqrt) {
  __shared__ float smem[32][33];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;  // 0..3
  const int lane = tid & 31;  // 0..31
  const bool use_u32 = (total_blocks <= 0x7fffffffLL);
  const uint32_t bpr_u32 = static_cast<uint32_t>(blocks_per_row);

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  if constexpr (kUsePdl) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
  }
#endif

  for (int64_t b_idx = static_cast<int64_t>(blockIdx.x);
       b_idx < total_blocks;
       b_idx += static_cast<int64_t>(gridDim.x)) {
    int64_t row;
    int64_t col_base;
    if (use_u32) {
      const uint32_t b_u32 = static_cast<uint32_t>(b_idx);
      const uint32_t r_u32 = b_u32 / bpr_u32;
      row = static_cast<int64_t>(r_u32);
      col_base = static_cast<int64_t>(b_u32 - r_u32 * bpr_u32) * 1024;
    } else {
      row = b_idx / blocks_per_row;
      col_base = (b_idx % blocks_per_row) * 1024;
    }
    const CudaT* xr = x + row * k + col_base;
    CudaT* yr = y + row * k + col_base;

    float v[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int idx = warp * 256 + e * 32 + lane;
      float val = gguf_cuda::CudaTypeToFloat<CudaT>(xr[idx]);
      if (pre_scale != nullptr) {
        val *= __ldg(pre_scale + col_base + idx);
      }
      v[e] = val;
    }

#pragma unroll
    for (int h = 1; h < 32; h <<= 1) {
      const bool hi = (lane & h) != 0;
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const float other = __shfl_xor_sync(0xffffffffu, v[e], h);
        v[e] = hi ? (other - v[e]) : (v[e] + other);
      }
    }

    // h = 32
#pragma unroll
    for (int base = 0; base < 8; base += 2) {
      const float a = v[base];
      const float b = v[base + 1];
      v[base] = a + b;
      v[base + 1] = a - b;
    }
    // h = 64
#pragma unroll
    for (int base = 0; base < 8; base += 4) {
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const float a = v[base + j];
        const float b = v[base + j + 2];
        v[base + j] = a + b;
        v[base + j + 2] = a - b;
      }
    }
    // h = 128
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float a = v[j];
      const float b = v[j + 4];
      v[j] = a + b;
      v[j + 4] = a - b;
    }

#pragma unroll
    for (int e = 0; e < 8; ++e) {
      smem[warp * 8 + e][lane] = v[e];
    }
    __syncthreads();

    if (b_idx + static_cast<int64_t>(gridDim.x) >= total_blocks) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
      if constexpr (kUsePdl) {
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
      }
#endif
    }

    // h = 256 and h = 512 across row stride 8 and 16.
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
      const int r_sub = warp + pass * 4;
      const float a0 = smem[r_sub][lane];
      const float a1 = smem[r_sub + 8][lane];
      const float a2 = smem[r_sub + 16][lane];
      const float a3 = smem[r_sub + 24][lane];

      const float t0 = a0 + a1;
      const float t1 = a0 - a1;
      const float t2 = a2 + a3;
      const float t3 = a2 - a3;

      const float u[4] = {t0 + t2, t1 + t3, t0 - t2, t1 - t3};
#pragma unroll
      for (int m = 0; m < 4; ++m) {
        const int out_idx = (r_sub + m * 8) * 32 + lane;
        float out_val = u[m] * inv_sqrt;
        if (post_scale != nullptr) {
          out_val *= __ldg(post_scale + col_base + out_idx);
        }
        yr[out_idx] = gguf_cuda::FloatToCudaType<CudaT>(out_val);
      }
    }

    if (b_idx + static_cast<int64_t>(gridDim.x) < total_blocks) {
      __syncthreads();
    }
  }
}

// General shared-memory CTA kernel for any power-of-two block_size in [1, 4096].
template <typename CudaT>
__global__ __launch_bounds__(256) void FastWalshHadamardGeneralKernel(
    const CudaT* __restrict__ x,
    const float* __restrict__ pre_scale,
    const float* __restrict__ post_scale,
    CudaT* __restrict__ y,
    int64_t total_blocks,
    int64_t blocks_per_row,
    int64_t k,
    int block_size,
    float inv_sqrt) {
  extern __shared__ float s[];
  const int tid = static_cast<int>(threadIdx.x);
  const int half_block = block_size >> 1;

  for (int64_t b_idx = static_cast<int64_t>(blockIdx.x);
       b_idx < total_blocks;
       b_idx += static_cast<int64_t>(gridDim.x)) {
    const int64_t row = b_idx / blocks_per_row;
    const int64_t col_base = (b_idx % blocks_per_row) * static_cast<int64_t>(block_size);
    const CudaT* xr = x + row * k + col_base;
    CudaT* yr = y + row * k + col_base;

    for (int i = tid; i < block_size; i += 256) {
      float val = gguf_cuda::CudaTypeToFloat<CudaT>(xr[i]);
      if (pre_scale != nullptr) {
        val *= __ldg(pre_scale + col_base + i);
      }
      s[i] = val;
    }
    __syncthreads();

    for (int h = 1; h < block_size; h <<= 1) {
      const int sh = __ffs(h) - 1;
      for (int idx = tid; idx < half_block; idx += 256) {
        const int lo = ((idx >> sh) << (sh + 1)) | (idx & (h - 1));
        const int hi = lo + h;
        const float a = s[lo];
        const float b = s[hi];
        s[lo] = a + b;
        s[hi] = a - b;
      }
      __syncthreads();
    }

    for (int i = tid; i < block_size; i += 256) {
      float val = s[i] * inv_sqrt;
      if (post_scale != nullptr) {
        val *= __ldg(post_scale + col_base + i);
      }
      yr[i] = gguf_cuda::FloatToCudaType<CudaT>(val);
    }

    if (b_idx + static_cast<int64_t>(gridDim.x) < total_blocks) {
      __syncthreads();
    }
  }
}

template <typename CudaT>
Status DispatchFastWalshHadamardCuda(
    cudaStream_t stream,
    const CudaT* x,
    const float* pre_scale,
    const float* post_scale,
    CudaT* y,
    int64_t rows,
    int64_t k,
    int block_size,
    float inv_sqrt) {
  if (rows == 0) return Status::OK();
  const int64_t blocks_per_row = k / static_cast<int64_t>(block_size);
  const int64_t total_blocks = rows * blocks_per_row;
  if (total_blocks == 0) return Status::OK();

  constexpr int64_t kMaxGridX = 1048576;
  const dim3 grid(static_cast<unsigned int>(std::min<int64_t>(total_blocks, kMaxGridX)));

  if (block_size == 1024) {
    static onnxruntime::cuda::CudaPerDeviceFlag sm90_pdl_flag;
    const bool use_pdl = sm90_pdl_flag.Get([](int dev) {
      return onnxruntime::cuda::DeviceRunsSm90Kernels(
          dev, FastWalshHadamard1024Kernel<CudaT, true>);
    });
    bool launched_pdl = false;
    if (use_pdl) {
      cudaLaunchConfig_t cfg{};
      cfg.gridDim = grid;
      cfg.blockDim = dim3(128);
      cfg.dynamicSmemBytes = 0;
      cfg.stream = stream;
      cudaLaunchAttribute attr[1];
      attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
      attr[0].val.programmaticStreamSerializationAllowed = 1;
      cfg.attrs = attr;
      cfg.numAttrs = 1;
      if (cudaLaunchKernelEx(&cfg, FastWalshHadamard1024Kernel<CudaT, true>,
                             x, pre_scale, post_scale, y, total_blocks, blocks_per_row, k, inv_sqrt) == cudaSuccess) {
        launched_pdl = true;
      } else {
        static_cast<void>(cudaGetLastError());
      }
    }
    if (!launched_pdl) {
      FastWalshHadamard1024Kernel<CudaT, false><<<grid, 128, 0, stream>>>(
          x, pre_scale, post_scale, y, total_blocks, blocks_per_row, k, inv_sqrt);
    }
  } else {
    const size_t smem_bytes = static_cast<size_t>(block_size) * sizeof(float);
    FastWalshHadamardGeneralKernel<CudaT><<<grid, 256, smem_bytes, stream>>>(
        x, pre_scale, post_scale, y, total_blocks, blocks_per_row, k, block_size, inv_sqrt);
  }
  return CUDA_CALL(cudaGetLastError());
}

}  // namespace

Status LaunchFastWalshHadamardCuda(
    cudaStream_t stream,
    const void* x,
    const float* pre_scale,
    const float* post_scale,
    void* y,
    int elem_dtype,
    int64_t rows,
    int64_t k,
    int block_size,
    float inv_sqrt) {
  if (elem_dtype == 16) {
    return DispatchFastWalshHadamardCuda<__nv_bfloat16>(
        stream, static_cast<const __nv_bfloat16*>(x), pre_scale, post_scale,
        static_cast<__nv_bfloat16*>(y), rows, k, block_size, inv_sqrt);
  } else if (elem_dtype == 10) {
    return DispatchFastWalshHadamardCuda<half>(
        stream, static_cast<const half*>(x), pre_scale, post_scale,
        static_cast<half*>(y), rows, k, block_size, inv_sqrt);
  } else if (elem_dtype == 1) {
    return DispatchFastWalshHadamardCuda<float>(
        stream, static_cast<const float*>(x), pre_scale, post_scale,
        static_cast<float*>(y), rows, k, block_size, inv_sqrt);
  }
  return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT, "Unsupported FastWalshHadamard elem_dtype=", elem_dtype);
}

}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
