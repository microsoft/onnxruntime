// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// The elementwise halves of ShiftMixTransition, one block per row. Every intermediate value is rounded to T as the
// separate Mul, Add and SkipSimplifiedLayerNormalization kernels round it.

#include "contrib_ops/cuda/math/shift_mix_transition_impl.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cfloat>
#include <type_traits>

#include "core/providers/cuda/cu_inc/programmatic_launch.cuh"
#include "core/providers/cuda/cuda_common.h"

namespace onnxruntime {
namespace contrib {
namespace cuda {
namespace shift_mix {

namespace {

__device__ __forceinline__ unsigned int ToBits(half v) { return __half_as_ushort(v); }
__device__ __forceinline__ unsigned int ToBits(__nv_bfloat16 v) { return __bfloat16_as_ushort(v); }

template <typename T>
__device__ __forceinline__ T FromBits(unsigned int bits) {
  if constexpr (std::is_same_v<T, half>) {
    return __ushort_as_half(static_cast<unsigned short>(bits));
  } else {
    return __ushort_as_bfloat16(static_cast<unsigned short>(bits));
  }
}

// kVector values as they are in memory: aligned for one 16-byte access, and packed, which saves registers.
template <typename T>
struct Vec {
  uint4 words;

  __device__ __forceinline__ T Get(int e) const {
    const unsigned int word = e < 4 ? (e < 2 ? words.x : words.y) : (e < 6 ? words.z : words.w);
    return FromBits<T>(word >> (16 * (e % 2)));
  }
  __device__ __forceinline__ void Set(int e, T value) {
    unsigned int& word = e < 4 ? (e < 2 ? words.x : words.y) : (e < 6 ? words.z : words.w);
    const int shift = 16 * (e % 2);
    word = (word & ~(0xffffu << shift)) | (ToBits(value) << shift);
  }
};

// kAligned: p is on a 16-byte boundary. A tensor bound at an element offset is read and written value by value.
template <bool kAligned, typename T>
__device__ __forceinline__ Vec<T> Load(const T* p) {
  Vec<T> r{};
  if constexpr (kAligned) {
    r.words = *reinterpret_cast<const uint4*>(p);
  } else {
#pragma unroll
    for (int e = 0; e < kVector; ++e) r.Set(e, p[e]);
  }
  return r;
}

template <bool kAligned, typename T>
__device__ __forceinline__ void Store(T* p, const Vec<T>& r) {
  if constexpr (kAligned) {
    *reinterpret_cast<uint4*>(p) = r.words;
  } else {
#pragma unroll
    for (int e = 0; e < kVector; ++e) p[e] = r.Get(e);
  }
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

// The sum of v over the threads of the block, with the same bits in every thread. One call per type: a second one would
// overwrite `partial` while other warps still read it.
template <typename Real>
__device__ __forceinline__ Real SumOverBlock(Real v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) v += __shfl_xor_sync(0xffffffffu, v, offset);
  __shared__ Real partial[kThreads / 32];
  if ((threadIdx.x & 31) == 0) partial[threadIdx.x >> 5] = v;
  __syncthreads();
  Real sum{};
#pragma unroll
  for (int w = 0; w < kThreads / 32; ++w) sum += partial[w];
  return sum;
}

template <typename T, bool kAligned>
__global__ void __launch_bounds__(kThreads)
    FinishNormKernel(const T* __restrict__ block_output, const T* __restrict__ finish_mix,
                     const T* __restrict__ residual, const T* __restrict__ norm_weight, T* __restrict__ normed,
                     T* __restrict__ residual_out, int hidden, int block_length, float epsilon) {
  onnxruntime::cuda::GridLaunchDependents();
  const int row = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int vectors = hidden / kVector;
  Vec<T> weight[kMaxVectors];
#pragma unroll
  for (int i = 0; i < kMaxVectors; ++i) {
    const int q = tid + i * kThreads;
    if (q < vectors) weight[i] = Load<kAligned>(norm_weight + q * kVector);
  }
  onnxruntime::cuda::GridWait();

  const int64_t base = static_cast<int64_t>(row) * hidden;
  const float inverse_width = 1.0f / static_cast<float>(hidden);
  Vec<T> sum[kMaxVectors];
  float square = 0.0f;
#pragma unroll
  for (int i = 0; i < kMaxVectors; ++i) {
    const int q = tid + i * kThreads;
    if (q >= vectors) continue;
    const int column = q * kVector;
    sum[i] = Load<kAligned>(residual + base + column);
    if (block_output != nullptr) {
      const Vec<T> x = Load<kAligned>(block_output + base + column);
      const Vec<T> shifted = row % block_length != 0 ? Load<kAligned>(block_output + base - hidden + column) : Vec<T>{};
      const Vec<T> c0 = Load<kAligned>(finish_mix + 2 * base + column);
      const Vec<T> c1 = Load<kAligned>(finish_mix + 2 * base + hidden + column);
#pragma unroll
      for (int e = 0; e < kVector; ++e) {
        sum[i].Set(e, static_cast<T>(F(sum[i].Get(e)) + F(Mix(x.Get(e), c0.Get(e), shifted.Get(e), c1.Get(e)))));
      }
    }
#pragma unroll
    for (int e = 0; e < kVector; ++e) square += (inverse_width * F(sum[i].Get(e))) * F(sum[i].Get(e));
    if (residual_out != nullptr) Store<kAligned>(residual_out + base + column, sum[i]);
  }
  const float mean = SumOverBlock(square) + epsilon;
  const auto store = [&](auto inverse_rms) {
#pragma unroll
    for (int i = 0; i < kMaxVectors; ++i) {
      const int q = tid + i * kThreads;
      if (q >= vectors) continue;
      Vec<T> n{};
#pragma unroll
      for (int e = 0; e < kVector; ++e) {
        n.Set(e, static_cast<T>(static_cast<float>(F(weight[i].Get(e)) * (F(sum[i].Get(e)) * inverse_rms))));
      }
      Store<kAligned>(normed + base + q * kVector, n);
    }
  };
  if constexpr (std::is_same_v<T, __nv_bfloat16>) {
    // bf16 has the exponent range of float, so the squares of a row can overflow or, if epsilon is tiny, underflow.
    // Double holds them all. From 2^-114 on, what underflows is less than the rounding error of float. Every thread has
    // the same mean, so the whole block takes this branch.
    if (!(mean >= 0x1p-114f && mean <= FLT_MAX)) {
      double wide = 0.0;
#pragma unroll
      for (int i = 0; i < kMaxVectors; ++i) {
        if (tid + i * kThreads >= vectors) continue;
#pragma unroll
        for (int e = 0; e < kVector; ++e) {
          const double x = F(sum[i].Get(e));
          wide += x * x;
        }
      }
      store(rsqrt(SumOverBlock(wide) * inverse_width + epsilon));
      return;
    }
  }
  store(rsqrtf(mean));
}

template <typename T, bool kAligned>
__global__ void __launch_bounds__(kThreads)
    PrepareKernel(const T* __restrict__ normed, const T* __restrict__ projection, const T* __restrict__ base_mix,
                  T* __restrict__ output, T* __restrict__ finish_mix_out, int hidden, int groups, int block_length) {
  onnxruntime::cuda::GridLaunchDependents();
  const int row = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int vectors = hidden / kVector;
  const int group_width = hidden / groups;  // a multiple of kVector
  Vec<T> mix[kMaxVectors][4];
#pragma unroll
  for (int i = 0; i < kMaxVectors; ++i) {
    const int q = tid + i * kThreads;
#pragma unroll
    for (int tap = 0; tap < 4; ++tap) {
      if (q < vectors) mix[i][tap] = Load<kAligned>(base_mix + static_cast<int64_t>(tap) * hidden + q * kVector);
    }
  }
  onnxruntime::cuda::GridWait();

  const int64_t base = static_cast<int64_t>(row) * hidden;
#pragma unroll
  for (int i = 0; i < kMaxVectors; ++i) {
    const int q = tid + i * kThreads;
    if (q >= vectors) continue;
    const int column = q * kVector;
    const Vec<T> x = Load<kAligned>(normed + base + column);
    const Vec<T> shifted = row % block_length != 0 ? Load<kAligned>(normed + base - hidden + column) : Vec<T>{};
#pragma unroll
    for (int tap = 0; tap < 4; ++tap) {
      const float c = F(projection[static_cast<int64_t>(row) * 4 * groups + tap * groups + column / group_width]);
#pragma unroll
      for (int e = 0; e < kVector; ++e) mix[i][tap].Set(e, static_cast<T>(F(mix[i][tap].Get(e)) + c));
    }
    Vec<T> y{};
#pragma unroll
    for (int e = 0; e < kVector; ++e) {
      y.Set(e, Mix(x.Get(e), mix[i][0].Get(e), shifted.Get(e), mix[i][1].Get(e)));
    }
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

template <typename... T>
bool Aligned(const T*... pointers) {
  return ((reinterpret_cast<uintptr_t>(pointers) | ...) & 15u) == 0;
}

}  // namespace

template <typename T>
Status LaunchFinishNorm(cudaStream_t stream, const T* block_output, const T* finish_mix, const T* residual,
                        const T* norm_weight, T* normed, T* residual_out, int rows, int hidden, int block_length,
                        float epsilon, bool programmatic) {
  if (Aligned(block_output, finish_mix, residual, norm_weight, normed, residual_out)) {
    return LaunchRows<FinishNormKernel<T, true>>(stream, rows, programmatic, block_output, finish_mix, residual,
                                                 norm_weight, normed, residual_out, hidden, block_length, epsilon);
  }
  return LaunchRows<FinishNormKernel<T, false>>(stream, rows, programmatic, block_output, finish_mix, residual,
                                                norm_weight, normed, residual_out, hidden, block_length, epsilon);
}

template <typename T>
Status LaunchPrepare(cudaStream_t stream, const T* normed, const T* projection, const T* base_mix, T* output,
                     T* finish_mix_out, int rows, int hidden, int groups, int block_length, bool programmatic) {
  if (Aligned(normed, base_mix, output, finish_mix_out)) {
    return LaunchRows<PrepareKernel<T, true>>(stream, rows, programmatic, normed, projection, base_mix, output,
                                              finish_mix_out, hidden, groups, block_length);
  }
  return LaunchRows<PrepareKernel<T, false>>(stream, rows, programmatic, normed, projection, base_mix, output,
                                             finish_mix_out, hidden, groups, block_length);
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