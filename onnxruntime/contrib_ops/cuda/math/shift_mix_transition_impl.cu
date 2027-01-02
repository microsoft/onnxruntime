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

// A load that is issued where it is written. The compiler sinks ordinary loads of read-only memory to their first use, also past
// GridWait, and then they wait for one another.
template <bool kAligned, typename T>
__device__ __forceinline__ Vec<T> LoadNow(const T* p) {
  if constexpr (kAligned) {
    Vec<T> r;
    asm volatile("ld.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r.words.x), "=r"(r.words.y), "=r"(r.words.z), "=r"(r.words.w)
                 : "l"(p));
    return r;
  } else {
    return Load<false>(p);
  }
}

__device__ __forceinline__ float LoadNow(const float* p) {
  float v;
  asm volatile("ld.global.f32 %0, [%1];" : "=f"(v) : "l"(p));
  return v;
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
    if (q < vectors) weight[i] = Load<kAligned>(norm_weight + q * kVector);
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
    for (int i = 0; i < MaxVectors; ++i) {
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
      for (int i = 0; i < MaxVectors; ++i) {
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
      if (q < vectors) mix[i][tap] = Load<kAligned>(base_mix + static_cast<int64_t>(tap) * hidden + q * kVector);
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

// The running residual and the inverse RMS of its rows, one block per row: FinishNormKernel without the normalized row.
template <typename T, bool kAligned>
__global__ void __launch_bounds__(kThreads)
    FinishKernel(const T* __restrict__ block_output, const T* __restrict__ finish_mix, const T* __restrict__ residual,
                 T* __restrict__ residual_out, float* __restrict__ inverse_rms, int hidden, int block_length,
                 float epsilon) {
  static_assert(kMaxFusedHidden <= kThreads * kVector, "FinishKernel handles one vector per thread");
  onnxruntime::cuda::GridLaunchDependents();
  onnxruntime::cuda::GridWait();
  const int row = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int column = tid * kVector;
  const int64_t base = static_cast<int64_t>(row) * hidden;
  const float inverse_width = 1.0f / static_cast<float>(hidden);
  Vec<T> sum{};
  float square = 0.0f;
  if (column < hidden) {
    sum = Load<kAligned>(residual + base + column);
    if (block_output != nullptr) {
      const Vec<T> x = Load<kAligned>(block_output + base + column);
      const Vec<T> shifted = row % block_length != 0 ? Load<kAligned>(block_output + base - hidden + column) : Vec<T>{};
      const Vec<T> c0 = Load<kAligned>(finish_mix + 2 * base + column);
      const Vec<T> c1 = Load<kAligned>(finish_mix + 2 * base + hidden + column);
#pragma unroll
      for (int e = 0; e < kVector; ++e) {
        sum.Set(e, static_cast<T>(F(sum.Get(e)) + F(Mix(x.Get(e), c0.Get(e), shifted.Get(e), c1.Get(e)))));
      }
    }
    Store<kAligned>(residual_out + base + column, sum);
#pragma unroll
    for (int e = 0; e < kVector; ++e) square += (inverse_width * F(sum.Get(e))) * F(sum.Get(e));
  }
  const float mean = SumOverBlock(square) + epsilon;
  if constexpr (std::is_same_v<T, __nv_bfloat16>) {
    if (!(mean >= 0x1p-114f && mean <= FLT_MAX)) {
      double wide = 0.0;
      if (column < hidden) {
#pragma unroll
        for (int e = 0; e < kVector; ++e) {
          const double x = F(sum.Get(e));
          wide += x * x;
        }
      }
      const double wide_mean = SumOverBlock(wide) * inverse_width + epsilon;
      if (tid == 0) inverse_rms[row] = static_cast<float>(rsqrt(wide_mean));
      return;
    }
  }
  if (tid == 0) inverse_rms[row] = rsqrtf(mean);
}

constexpr int kWarpRows = 4;                                 // warps 2 i and 2 i + 1 multiply rows 4 i to 4 i + 3
constexpr int kFusedSteps = kMaxFusedHidden / kVector / 64;  // vectors of a row per thread: two warps share it

// Norm, projection and mix of one group of columns; see LaunchFused.
template <typename T, bool kAligned>
__global__ void __launch_bounds__(kThreads)
    NormMixKernel(const T* __restrict__ residual, const float* __restrict__ inverse_rms, const T* __restrict__ norm_weight,
                  const T* __restrict__ packed_mix, const T* __restrict__ base_mix, T* __restrict__ output,
                  T* __restrict__ finish_mix_out, int rows, int hidden, int groups, int block_length) {
  onnxruntime::cuda::GridLaunchDependents();
  const int group = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int vectors = hidden / kVector;
  const int width = hidden / groups;
  const int own_vectors = width / kVector;
  static_assert(kMaxFusedRows == kThreads / 64 * kWarpRows, "two warps for every kWarpRows rows");
  static_assert(kMaxFusedRows * kMaxFusedWidth / kVector <= kThreads, "one thread per vector of the group's columns");

  // The constants arrive while the previous kernels still run. No load of this kernel sits behind a branch (indices are clamped,
  // and what a clamped one brings in is multiplied by zero or not stored), so all of a phase are in flight together.
  const int slot = ((warp & 1) << 5) + lane;
  Vec<T> norm[kFusedSteps];
  Vec<T> weight[kFusedSteps][4];
  int column[kFusedSteps];
#pragma unroll
  for (int i = 0; i < kFusedSteps; ++i) {
    const int q = slot + 64 * i;
    column[i] = min(q, vectors - 1) * kVector;
    norm[i] = LoadNow<kAligned>(norm_weight + column[i]);
#pragma unroll
    for (int tap = 0; tap < 4; ++tap) {
      weight[i][tap] = LoadNow<kAligned>(packed_mix + static_cast<int64_t>(4 * group + tap) * hidden + column[i]);
    }
  }
  // This thread's vector of the group's own columns, for the last phase.
  const int own_row = tid / own_vectors;
  const bool active = own_row < rows;
  const int row = min(own_row, rows - 1);
  const int own_column = group * width + tid % own_vectors * kVector;
  const bool has_previous = row % block_length != 0;
  const int previous_row = has_previous ? row - 1 : row;
  const Vec<T> own_norm = LoadNow<kAligned>(norm_weight + own_column);
  Vec<T> mix[4];
#pragma unroll
  for (int tap = 0; tap < 4; ++tap) mix[tap] = LoadNow<kAligned>(base_mix + static_cast<int64_t>(tap) * hidden + own_column);
  onnxruntime::cuda::GridWait();

  Vec<T> x[kWarpRows][kFusedSteps];
#pragma unroll
  for (int r = 0; r < kWarpRows; ++r) {
    const int64_t base = static_cast<int64_t>(min((warp >> 1) * kWarpRows + r, rows - 1)) * hidden;
#pragma unroll
    for (int i = 0; i < kFusedSteps; ++i) x[r][i] = LoadNow<kAligned>(residual + base + column[i]);
  }
  const Vec<T> own = LoadNow<kAligned>(residual + static_cast<int64_t>(row) * hidden + own_column);
  const Vec<T> previous = LoadNow<kAligned>(residual + static_cast<int64_t>(previous_row) * hidden + own_column);
  const float scale = LoadNow(inverse_rms + row);
  const float previous_scale = LoadNow(inverse_rms + previous_row) * (has_previous ? 1.0f : 0.0f);
  float row_scale[kWarpRows];
#pragma unroll
  for (int r = 0; r < kWarpRows; ++r) {
    const int projection_row = min((warp >> 1) * kWarpRows + r, rows - 1);
    row_scale[r] = LoadNow(inverse_rms + projection_row);
  }

  float sum[kWarpRows][4]{};
#pragma unroll
  for (int i = 0; i < kFusedSteps; ++i) {
    const float valid = slot + 64 * i < vectors ? 1.0f : 0.0f;
#pragma unroll
    for (int e = 0; e < kVector; ++e) {
      const float n = F(norm[i].Get(e)) * valid;
#pragma unroll
      for (int tap = 0; tap < 4; ++tap) {
#pragma unroll
        for (int r = 0; r < kWarpRows; ++r) {
          const T normalized = static_cast<T>(n * (F(x[r][i].Get(e)) * row_scale[r]));
          sum[r][tap] += F(normalized) * F(weight[i][tap].Get(e));
        }
      }
    }
  }
  // Sums over the lanes: two halvings leave every lane with one row, then its eight lanes add up.
  const bool upper = (lane & 16) != 0;
  const bool odd = (lane & 8) != 0;
  float half_sum[2][4];
#pragma unroll
  for (int r = 0; r < 2; ++r) {
#pragma unroll
    for (int tap = 0; tap < 4; ++tap) {
      const float keep = upper ? sum[r + 2][tap] : sum[r][tap];
      const float give = upper ? sum[r][tap] : sum[r + 2][tap];
      half_sum[r][tap] = keep + __shfl_xor_sync(0xffffffffu, give, 16);
    }
  }
  float row_sum[4];
#pragma unroll
  for (int tap = 0; tap < 4; ++tap) {
    const float keep = odd ? half_sum[1][tap] : half_sum[0][tap];
    const float give = odd ? half_sum[0][tap] : half_sum[1][tap];
    row_sum[tap] = keep + __shfl_xor_sync(0xffffffffu, give, 8);
#pragma unroll
    for (int offset = 4; offset > 0; offset >>= 1) row_sum[tap] += __shfl_xor_sync(0xffffffffu, row_sum[tap], offset);
  }
  __shared__ float projection[2][kMaxFusedRows][4];
  if ((lane & 7) == 0) {
    const int r = (warp >> 1) * kWarpRows + (upper ? 2 : 0) + (odd ? 1 : 0);
#pragma unroll
    for (int tap = 0; tap < 4; ++tap) projection[warp & 1][r][tap] = row_sum[tap];
  }
  __syncthreads();
  if (!active) return;

#pragma unroll
  for (int tap = 0; tap < 4; ++tap) {
    const float c = F(static_cast<T>(projection[0][own_row][tap] + projection[1][own_row][tap]));
#pragma unroll
    for (int e = 0; e < kVector; ++e) mix[tap].Set(e, static_cast<T>(F(mix[tap].Get(e)) + c));
  }
  Vec<T> y{};
#pragma unroll
  for (int e = 0; e < kVector; ++e) {
    const T normed = static_cast<T>(F(own_norm.Get(e)) * (F(own.Get(e)) * scale));
    const T shifted = static_cast<T>(F(own_norm.Get(e)) * (F(previous.Get(e)) * previous_scale));
    y.Set(e, Mix(normed, mix[0].Get(e), shifted, mix[1].Get(e)));
  }
  const int64_t at = static_cast<int64_t>(row) * hidden + own_column;
  Store<kAligned>(output + at, y);
  if (finish_mix_out != nullptr) {
    const int64_t finish = at + static_cast<int64_t>(row) * hidden;
    Store<kAligned>(finish_mix_out + finish, mix[2]);
    Store<kAligned>(finish_mix_out + finish + hidden, mix[3]);
  }
}

// [hidden, 4 * groups] to [groups, 4, hidden].
template <typename T>
__global__ void PackMixKernel(const T* __restrict__ mix_weight, T* __restrict__ packed_mix, int hidden, int groups) {
  const int target = static_cast<int>(blockIdx.x);  // 4 * group + tap
  for (int k = static_cast<int>(threadIdx.x); k < hidden; k += static_cast<int>(blockDim.x)) {
    packed_mix[static_cast<int64_t>(target) * hidden + k] =
        mix_weight[static_cast<int64_t>(k) * 4 * groups + (target & 3) * groups + (target >> 2)];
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

template <typename T>
Status LaunchPackMix(cudaStream_t stream, const T* mix_weight, T* packed_mix, int hidden, int groups) {
  PackMixKernel<T><<<dim3(4 * groups), dim3(kThreads), 0, stream>>>(mix_weight, packed_mix, hidden, groups);
  return CUDA_CALL(cudaGetLastError());
}

template <typename T, bool kAligned>
Status LaunchFusedKernels(cudaStream_t stream, const T* block_output, const T* finish_mix, const T* residual,
                          const T* norm_weight, const T* packed_mix, const T* base_mix, T* output, T* residual_out,
                          T* finish_mix_out, float* inverse_rms, int rows, int hidden, int groups, int block_length,
                          float epsilon, bool programmatic) {
  ORT_RETURN_IF_ERROR((LaunchRows<FinishKernel<T, kAligned>>(stream, rows, programmatic, block_output, finish_mix, residual,
                                                             residual_out, inverse_rms, hidden, block_length, epsilon)));
  constexpr auto kernel = NormMixKernel<T, kAligned>;
  onnxruntime::cuda::PreferSharedMemory<kernel>();
  CUDA_RETURN_IF_ERROR(onnxruntime::cuda::LaunchKernel(
      kernel, dim3(groups), dim3(kThreads), stream, Programmatic<kernel>(programmatic),
      residual_out, inverse_rms, norm_weight, packed_mix, base_mix, output, finish_mix_out, rows, hidden, groups,
      block_length));
  return Status::OK();
}

template <typename T>
Status LaunchFused(cudaStream_t stream, const T* block_output, const T* finish_mix, const T* residual, const T* norm_weight,
                   const T* packed_mix, const T* base_mix, T* output, T* residual_out, T* finish_mix_out, float* inverse_rms,
                   int rows, int hidden, int groups, int block_length, float epsilon, bool programmatic) {
  const auto launch = Aligned(block_output, finish_mix, residual, norm_weight, packed_mix, base_mix, output, residual_out,
                              finish_mix_out)
                          ? LaunchFusedKernels<T, true>
                          : LaunchFusedKernels<T, false>;
  return launch(stream, block_output, finish_mix, residual, norm_weight, packed_mix, base_mix, output, residual_out,
                finish_mix_out, inverse_rms, rows, hidden, groups, block_length, epsilon, programmatic);
}

#define INSTANTIATE(T)                                                                                             \
  template Status LaunchFinishNorm<T>(cudaStream_t, const T*, const T*, const T*, const T*, T*, T*, int, int, int, \
                                      float, bool);                                                                \
  template Status LaunchPrepare<T>(cudaStream_t, const T*, const T*, const T*, T*, T*, int, int, int, int, bool);  \
  template Status LaunchPackMix<T>(cudaStream_t, const T*, T*, int, int);                                          \
  template Status LaunchFused<T>(cudaStream_t, const T*, const T*, const T*, const T*, const T*, const T*, T*, T*, \
                                 T*, float*, int, int, int, int, float, bool);
INSTANTIATE(half)
INSTANTIATE(__nv_bfloat16)
#undef INSTANTIATE

}  // namespace shift_mix
}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime