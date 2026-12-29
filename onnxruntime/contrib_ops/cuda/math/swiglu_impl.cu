// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "contrib_ops/cuda/math/swiglu_impl.h"

#include "contrib_ops/cuda/math/swiglu_activation.cuh"
#include "core/providers/cuda/cu_inc/common.cuh"
#include "core/providers/cuda/cu_inc/pdl.cuh"

using namespace onnxruntime::cuda;

#include <cstdint>
#include <limits>

namespace onnxruntime {
namespace contrib {
namespace cuda {

namespace {

constexpr int kThreads = 256;
constexpr int64_t kMaxGridBlocks = 1048576;

// The gated activation of a feed-forward or MoE expert block. The graph spells this as two
// casts, two clips, a sigmoid, two multiplies and a cast back -- eight passes over the same
// buffer. Matches MoE/QMoE's alpha/beta formula and positive-limit clamping rule.
// With `Fused`, gate and up are the two halves of one `[.., 2 * cols]` row, so the source
// index skips the half that the other operand owns.
// With `round_activation`, G * Sigmoid(alpha * G) is narrowed to T before the multiply by (L + beta),
// exactly as a QuickGelu node followed by a Mul in T would, so SwiGluFusion does not change results.
template <typename CudaT, bool Fused>
__global__ void SwiGLUKernel(int64_t count, int64_t cols, float limit, float alpha, float beta,
                             bool round_activation, const CudaT* __restrict__ gate,
                             const CudaT* __restrict__ up, CudaT* __restrict__ output) {
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
       i += stride) {
    const int64_t src = Fused ? i + (i / cols) * cols : i;
    const float g = static_cast<float>(gate[src]);
    const float l = static_cast<float>(up[src]);
    output[i] = static_cast<CudaT>(SwiGluActivation<CudaT>(g, l, limit, alpha, beta, round_activation));
  }
}

template <typename CudaT, bool Fused>
__global__ void SwiGLUVec128Kernel(int64_t vec_count, int64_t vec_cols, float limit, float alpha, float beta,
                                   bool round_activation, const CudaT* __restrict__ gate,
                                   const CudaT* __restrict__ up, CudaT* __restrict__ output) {
  constexpr int kVec = static_cast<int>(sizeof(uint4) / sizeof(CudaT));
  struct alignas(16) VecPack {
    CudaT elem[kVec];
  };

  const auto* gate_vec = reinterpret_cast<const VecPack*>(gate);
  const auto* up_vec = reinterpret_cast<const VecPack*>(up);
  auto* out_vec = reinterpret_cast<VecPack*>(output);
  onnxruntime::cuda::PdlWait();
  onnxruntime::cuda::PdlLaunchDependents();

  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < vec_count;
       idx += stride) {
    int64_t src_idx = idx;
    if constexpr (Fused) {
      if (vec_count <= static_cast<int64_t>(0x7fffffff)) {
        const uint32_t u_idx = static_cast<uint32_t>(idx);
        const uint32_t u_cols = static_cast<uint32_t>(vec_cols);
        src_idx = static_cast<int64_t>(u_idx + (u_idx / u_cols) * u_cols);
      } else {
        src_idx = idx + (idx / vec_cols) * vec_cols;
      }
    }
    const VecPack g_pack = gate_vec[src_idx];
    const VecPack l_pack = up_vec[src_idx];
    VecPack o_pack;
#pragma unroll
    for (int j = 0; j < kVec; ++j) {
      const float g = static_cast<float>(g_pack.elem[j]);
      const float l = static_cast<float>(l_pack.elem[j]);
      o_pack.elem[j] = static_cast<CudaT>(SwiGluActivation<CudaT>(g, l, limit, alpha, beta, round_activation));
    }
    out_vec[idx] = o_pack;
  }
}

// One row per grid (y, z), and two blocks of 4 gate and 4 up values per thread, whose loads are issued before the math:
// large row counts are bound by memory. With `Vec`, a block is a 16-byte load and an 8-byte store of 16-bit values.
constexpr int kBlock4PerThread = 2;

template <typename CudaT, bool Vec>
__global__ void SwiGLUBlock4Kernel(int64_t rows, int blocks_per_row, const CudaT* __restrict__ input,
                                   int64_t input_stride, CudaT* __restrict__ output, int64_t output_stride) {
  struct alignas(16) In {
    CudaT v[8];
  };
  struct alignas(8) Out {
    CudaT v[4];
  };
  const int64_t row = static_cast<int64_t>(blockIdx.z) * gridDim.y + blockIdx.y;
  if (row >= rows) return;
  const CudaT* row_in = input + row * input_stride;
  CudaT* row_out = output + row * output_stride;
  const int first = static_cast<int>(blockIdx.x * blockDim.x) * kBlock4PerThread + threadIdx.x;
  In in[kBlock4PerThread];
#pragma unroll
  for (int i = 0; i < kBlock4PerThread; ++i) {
    const int block = first + i * blockDim.x;
    if (block >= blocks_per_row) continue;
    const CudaT* src = row_in + static_cast<int64_t>(block) * 8;
    if constexpr (Vec) {
      in[i] = *reinterpret_cast<const In*>(src);
    } else {
#pragma unroll
      for (int j = 0; j < 8; ++j) in[i].v[j] = src[j];
    }
  }
#pragma unroll
  for (int i = 0; i < kBlock4PerThread; ++i) {
    const int block = first + i * blockDim.x;
    if (block >= blocks_per_row) continue;
    CudaT* dst = row_out + static_cast<int64_t>(block) * 4;
    Out out;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      out.v[j] = static_cast<CudaT>(SwiGluActivation<CudaT>(static_cast<float>(in[i].v[j]),
                                                            static_cast<float>(in[i].v[4 + j]), 0.0f, 1.0f, 0.0f));
    }
    if constexpr (Vec) {
      *reinterpret_cast<Out*>(dst) = out;
    } else {
#pragma unroll
      for (int j = 0; j < 4; ++j) dst[j] = out.v[j];
    }
  }
}

}  // namespace

template <typename T>
Status LaunchSwiGLUBlock4(cudaStream_t stream, int64_t rows, int64_t cols, const T* input, int64_t input_stride,
                          T* output, int64_t output_stride) {
  typedef typename ToCudaType<T>::MappedType CudaT;
  ORT_RETURN_IF(cols % 8 != 0, "SwiGLU blocks of 4 need a multiple of 8 columns, got ", cols);
  if (rows == 0 || cols == 0) return Status::OK();
  ORT_RETURN_IF(cols > std::numeric_limits<int>::max(), "SwiGLU: too many columns: ", cols);
  const int blocks_per_row = static_cast<int>(cols / 8);
  auto* in = reinterpret_cast<const CudaT*>(input);
  auto* out = reinterpret_cast<CudaT*>(output);
  const bool vec = sizeof(CudaT) == 2 && reinterpret_cast<uintptr_t>(in) % 16 == 0 && input_stride % 8 == 0 &&
                   reinterpret_cast<uintptr_t>(out) % 8 == 0 && output_stride % 4 == 0;
  constexpr int kBlocksPerCta = kThreads * kBlock4PerThread;
  constexpr int64_t kMaxGridY = 65535;
  const int64_t grid_y = rows < kMaxGridY ? rows : kMaxGridY;
  const int64_t grid_z = (rows + grid_y - 1) / grid_y;
  ORT_RETURN_IF(grid_z > kMaxGridY, "SwiGLU: too many rows: ", rows);
  const dim3 grid((blocks_per_row + kBlocksPerCta - 1) / kBlocksPerCta, static_cast<unsigned>(grid_y),
                  static_cast<unsigned>(grid_z));
  if (vec) {
    SwiGLUBlock4Kernel<CudaT, true><<<grid, kThreads, 0, stream>>>(rows, blocks_per_row, in, input_stride, out,
                                                                   output_stride);
  } else {
    SwiGLUBlock4Kernel<CudaT, false><<<grid, kThreads, 0, stream>>>(rows, blocks_per_row, in, input_stride, out,
                                                                    output_stride);
  }
  CUDA_RETURN_IF_ERROR(cudaGetLastError());
  return Status::OK();
}

template <typename T>
Status LaunchSwiGLU(cudaStream_t stream, int64_t count, int64_t cols, float limit,
                    float alpha, float beta, bool round_activation,
                    const T* gate, const T* up, T* output) {
  typedef typename ToCudaType<T>::MappedType CudaT;
  constexpr int64_t kVec = static_cast<int64_t>(sizeof(uint4) / sizeof(CudaT));
  auto* g = reinterpret_cast<const CudaT*>(gate);
  auto* u = reinterpret_cast<const CudaT*>(up);
  auto* o = reinterpret_cast<CudaT*>(output);

  const bool aligned16 =
      ((reinterpret_cast<uintptr_t>(g) | reinterpret_cast<uintptr_t>(u) | reinterpret_cast<uintptr_t>(o)) &
       (alignof(uint4) - 1)) == 0;
  const bool can_vec = aligned16 && (cols > 0 ? (cols % kVec == 0) : (count % kVec == 0));

  if (can_vec) {
    const int64_t vec_count = count / kVec;
    const int64_t want = (vec_count + kThreads - 1) / kThreads;
    const int blocks = static_cast<int>(want < kMaxGridBlocks ? (want > 0 ? want : 1) : kMaxGridBlocks);
    static onnxruntime::cuda::CudaPerDeviceFlag image_flag;
    if (cols > 0) {
      CUDA_RETURN_IF_ERROR(onnxruntime::cuda::LaunchKernelPdl(
          image_flag, SwiGLUVec128Kernel<CudaT, true>, dim3(blocks), dim3(kThreads), 0, stream, vec_count,
          cols / kVec, limit, alpha, beta, round_activation, g, u, o));
    } else {
      CUDA_RETURN_IF_ERROR(onnxruntime::cuda::LaunchKernelPdl(
          image_flag, SwiGLUVec128Kernel<CudaT, false>, dim3(blocks), dim3(kThreads), 0, stream, vec_count,
          int64_t{0}, limit, alpha, beta, round_activation, g, u, o));
    }
  } else {
    const int64_t want = (count + kThreads - 1) / kThreads;
    const int blocks = static_cast<int>(want < kMaxGridBlocks ? (want > 0 ? want : 1) : kMaxGridBlocks);
    if (cols > 0) {
      SwiGLUKernel<CudaT, true><<<blocks, kThreads, 0, stream>>>(count, cols, limit, alpha, beta,
                                                                 round_activation, g, u, o);
    } else {
      SwiGLUKernel<CudaT, false><<<blocks, kThreads, 0, stream>>>(count, 0, limit, alpha, beta,
                                                                  round_activation, g, u, o);
    }
  }
  CUDA_RETURN_IF_ERROR(cudaGetLastError());
  return Status::OK();
}

#define INSTANTIATE(T)                                                                       \
  template Status LaunchSwiGLU<T>(cudaStream_t, int64_t, int64_t, float, float, float, bool, \
                                  const T*, const T*, T*)

INSTANTIATE(float);
INSTANTIATE(MLFloat16);
INSTANTIATE(BFloat16);

#undef INSTANTIATE

template Status LaunchSwiGLUBlock4<MLFloat16>(cudaStream_t, int64_t, int64_t, const MLFloat16*, int64_t, MLFloat16*,
                                              int64_t);
template Status LaunchSwiGLUBlock4<BFloat16>(cudaStream_t, int64_t, int64_t, const BFloat16*, int64_t, BFloat16*,
                                             int64_t);

}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
