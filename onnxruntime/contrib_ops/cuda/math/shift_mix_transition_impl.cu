// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// The elementwise halves of ShiftMixTransition, one block per row. Every intermediate value is rounded to T as the
// separate Mul, Add and SkipSimplifiedLayerNormalization kernels round it.

#include "contrib_ops/cuda/math/shift_mix_transition_impl.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include "core/providers/cuda/cu_inc/programmatic_launch.cuh"
#include "core/providers/cuda/cuda_common.h"

namespace onnxruntime {
namespace contrib {
namespace cuda {
namespace shift_mix {

namespace {

template <typename T>
struct Vec {
  T v[kVector];
};

// kAligned: p is on a 16-byte boundary. A tensor bound at an element offset is read and written value by value.
template <bool kAligned, typename T>
__device__ __forceinline__ Vec<T> Load(const T* p) {
  Vec<T> r;
  if constexpr (kAligned) {
    *reinterpret_cast<uint4*>(&r) = *reinterpret_cast<const uint4*>(p);
  } else {
#pragma unroll
    for (int e = 0; e < kVector; ++e) r.v[e] = p[e];
  }
  return r;
}

template <bool kAligned, typename T>
__device__ __forceinline__ void Store(T* p, const Vec<T>& r) {
  if constexpr (kAligned) {
    *reinterpret_cast<uint4*>(p) = *reinterpret_cast<const uint4*>(&r);
  } else {
#pragma unroll
    for (int e = 0; e < kVector; ++e) p[e] = r.v[e];
  }
}

template <typename T>
__device__ __forceinline__ Vec<T> Zero() {
  Vec<T> r;
  *reinterpret_cast<uint4*>(&r) = make_uint4(0u, 0u, 0u, 0u);
  return r;
}

template <typename T>
__device__ __forceinline__ float F(T v) {
  return static_cast<float>(v);
}

// round(round(x * c0) + round(shifted * c1))
template <typename T>
__device__ __forceinline__ T Mix(T x, T c0, T shifted, T c1) {
  return static_cast<T>(F(static_cast<T>(F(x) * F(c0))) + F(static_cast<T>(F(shifted) * F(c1))));
}

// MaxVectors: vectors of a row per thread.
template <typename T, bool kAligned, int MaxVectors>
__global__ void __launch_bounds__(kThreads)
    FinishNormKernel(const T* __restrict__ block_output, const T* __restrict__ finish_mix,
                     const T* __restrict__ residual, const T* __restrict__ norm_weight, T* __restrict__ normed,
                     T* __restrict__ residual_out, int hidden, int block_length, float epsilon) {
  onnxruntime::cuda::GridLaunchDependents();
  const int row = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int vectors = hidden / kVector;
  Vec<T> weight[MaxVectors];
#pragma unroll
  for (int i = 0; i < MaxVectors; ++i) {
    const int q = tid + i * kThreads;
    weight[i] = q < vectors ? Load<kAligned>(norm_weight + q * kVector) : Zero<T>();
  }
  onnxruntime::cuda::GridWait();

  const int64_t base = static_cast<int64_t>(row) * hidden;
  const float inverse_width = 1.0f / static_cast<float>(hidden);
  Vec<T> sum[MaxVectors];
  float square = 0.0f;
#pragma unroll
  for (int i = 0; i < MaxVectors; ++i) {
    const int q = tid + i * kThreads;
    if (q >= vectors) continue;
    const int column = q * kVector;
    sum[i] = Load<kAligned>(residual + base + column);
    if (block_output != nullptr) {
      const Vec<T> x = Load<kAligned>(block_output + base + column);
      const Vec<T> shifted = row % block_length != 0 ? Load<kAligned>(block_output + base - hidden + column) : Zero<T>();
      const Vec<T> c0 = Load<kAligned>(finish_mix + 2 * base + column);
      const Vec<T> c1 = Load<kAligned>(finish_mix + 2 * base + hidden + column);
#pragma unroll
      for (int e = 0; e < kVector; ++e) {
        sum[i].v[e] = static_cast<T>(F(sum[i].v[e]) + F(Mix(x.v[e], c0.v[e], shifted.v[e], c1.v[e])));
      }
    }
#pragma unroll
    for (int e = 0; e < kVector; ++e) square += (inverse_width * F(sum[i].v[e])) * F(sum[i].v[e]);
    if (residual_out != nullptr) Store<kAligned>(residual_out + base + column, sum[i]);
  }
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) square += __shfl_xor_sync(0xffffffffu, square, offset);
  __shared__ float partial[kThreads / 32];
  if ((tid & 31) == 0) partial[tid >> 5] = square;
  __syncthreads();
  float mean = 0.0f;
#pragma unroll
  for (int w = 0; w < kThreads / 32; ++w) mean += partial[w];
  const float inverse_rms = rsqrtf(mean + epsilon);
#pragma unroll
  for (int i = 0; i < MaxVectors; ++i) {
    const int q = tid + i * kThreads;
    if (q >= vectors) continue;
    Vec<T> n;
#pragma unroll
    for (int e = 0; e < kVector; ++e) n.v[e] = static_cast<T>(F(weight[i].v[e]) * (F(sum[i].v[e]) * inverse_rms));
    Store<kAligned>(normed + base + q * kVector, n);
  }
}

template <typename T, bool kAligned, int MaxVectors>
__global__ void __launch_bounds__(kThreads)
    PrepareKernel(const T* __restrict__ normed, const T* __restrict__ projection, const T* __restrict__ base_mix,
                  T* __restrict__ output, T* __restrict__ finish_mix_out, int hidden, int groups, int block_length) {
  onnxruntime::cuda::GridLaunchDependents();
  const int row = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int vectors = hidden / kVector;
  const int group_width = hidden / groups;  // a multiple of kVector
  Vec<T> mix[MaxVectors][4];
#pragma unroll
  for (int i = 0; i < MaxVectors; ++i) {
    const int q = tid + i * kThreads;
#pragma unroll
    for (int tap = 0; tap < 4; ++tap) {
      mix[i][tap] = q < vectors ? Load<kAligned>(base_mix + static_cast<int64_t>(tap) * hidden + q * kVector) : Zero<T>();
    }
  }
  onnxruntime::cuda::GridWait();

  const int64_t base = static_cast<int64_t>(row) * hidden;
#pragma unroll
  for (int i = 0; i < MaxVectors; ++i) {
    const int q = tid + i * kThreads;
    if (q >= vectors) continue;
    const int column = q * kVector;
    const Vec<T> x = Load<kAligned>(normed + base + column);
    const Vec<T> shifted = row % block_length != 0 ? Load<kAligned>(normed + base - hidden + column) : Zero<T>();
#pragma unroll
    for (int tap = 0; tap < 4; ++tap) {
      const float c = F(projection[static_cast<int64_t>(row) * 4 * groups + tap * groups + column / group_width]);
#pragma unroll
      for (int e = 0; e < kVector; ++e) mix[i][tap].v[e] = static_cast<T>(F(mix[i][tap].v[e]) + c);
    }
    Vec<T> y;
#pragma unroll
    for (int e = 0; e < kVector; ++e) y.v[e] = Mix(x.v[e], mix[i][0].v[e], shifted.v[e], mix[i][1].v[e]);
    Store<kAligned>(output + base + column, y);
    if (finish_mix_out != nullptr) {
      Store<kAligned>(finish_mix_out + 2 * base + column, mix[i][2]);
      Store<kAligned>(finish_mix_out + 2 * base + hidden + column, mix[i][3]);
    }
  }
}

template <auto kKernel>
bool Programmatic(bool requested) {
  if (!requested) return false;
  cudaFuncAttributes attributes{};
  if (cudaFuncGetAttributes(&attributes, kKernel) != cudaSuccess) {
    static_cast<void>(cudaGetLastError());
    return false;
  }
  return attributes.ptxVersion >= 90 && attributes.binaryVersion >= 90;
}

// One block per row.
template <auto kKernel, typename... Args>
Status LaunchRows(cudaStream_t stream, int rows, bool programmatic, Args... args) {
  onnxruntime::cuda::PreferSharedMemory<kKernel>();
  CUDA_RETURN_IF_ERROR(onnxruntime::cuda::LaunchKernel(kKernel, dim3(rows), dim3(kThreads), stream,
                                                       Programmatic<kKernel>(programmatic), args...));
  return Status::OK();
}

template <auto kKernel>
struct Kernel {
  static constexpr auto value = kKernel;
};

template <typename... T>
bool Aligned(const T*... pointers) {
  return ((reinterpret_cast<uintptr_t>(pointers) | ...) & 15u) == 0;
}

}  // namespace

template <typename T>
Status LaunchFinishNorm(cudaStream_t stream, const T* block_output, const T* finish_mix, const T* residual,
                        const T* norm_weight, T* normed, T* residual_out, int rows, int hidden, int block_length,
                        float epsilon, bool programmatic) {
  const auto launch = [&](auto kernel) {
    return LaunchRows<decltype(kernel)::value>(stream, rows, programmatic, block_output, finish_mix, residual,
                                               norm_weight, normed, residual_out, hidden, block_length, epsilon);
  };
  const bool narrow = hidden <= kThreads * kVector * (kMaxVectors / 2);
  if (Aligned(block_output, finish_mix, residual, norm_weight, normed, residual_out)) {
    return narrow ? launch(Kernel<FinishNormKernel<T, true, kMaxVectors / 2>>{})
                  : launch(Kernel<FinishNormKernel<T, true, kMaxVectors>>{});
  }
  return narrow ? launch(Kernel<FinishNormKernel<T, false, kMaxVectors / 2>>{})
                : launch(Kernel<FinishNormKernel<T, false, kMaxVectors>>{});
}

template <typename T>
Status LaunchPrepare(cudaStream_t stream, const T* normed, const T* projection, const T* base_mix, T* output,
                     T* finish_mix_out, int rows, int hidden, int groups, int block_length, bool programmatic) {
  const auto launch = [&](auto kernel) {
    return LaunchRows<decltype(kernel)::value>(stream, rows, programmatic, normed, projection, base_mix, output,
                                               finish_mix_out, hidden, groups, block_length);
  };
  const bool narrow = hidden <= kThreads * kVector * (kMaxVectors / 2);
  if (Aligned(normed, base_mix, output, finish_mix_out)) {
    return narrow ? launch(Kernel<PrepareKernel<T, true, kMaxVectors / 2>>{})
                  : launch(Kernel<PrepareKernel<T, true, kMaxVectors>>{});
  }
  return narrow ? launch(Kernel<PrepareKernel<T, false, kMaxVectors / 2>>{})
                : launch(Kernel<PrepareKernel<T, false, kMaxVectors>>{});
}

#define INSTANTIATE(T)                                                                                             \
  template Status LaunchFinishNorm<T>(cudaStream_t, const T*, const T*, const T*, const T*, T*, T*, int, int, int, \
                                      float, bool);                                                                \
  template Status LaunchPrepare<T>(cudaStream_t, const T*, const T*, const T*, T*, T*, int, int, int, int, bool);
INSTANTIATE(half)
INSTANTIATE(__nv_bfloat16)
#undef INSTANTIATE

}  // namespace shift_mix
}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime