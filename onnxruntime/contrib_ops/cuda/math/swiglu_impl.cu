// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "contrib_ops/cuda/math/swiglu_impl.h"

#include "contrib_ops/cuda/math/swiglu_activation.cuh"
#include "core/providers/cuda/cu_inc/common.cuh"
#include "core/providers/cuda/cu_inc/pdl.cuh"

using namespace onnxruntime::cuda;

#include <cstdint>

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

}  // namespace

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

}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
