// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <type_traits>

#include "core/providers/cuda/cu_inc/common.cuh"
#include "core/providers/cuda/nn/group_norm_impl.h"
#include "core/providers/cuda/shared_inc/fast_divmod.h"

namespace onnxruntime {
namespace cuda {

namespace {

// Converts a stored element to the arithmetic type U (float or double).
template <typename U, typename T>
__device__ __forceinline__ U LoadAs(const T v) {
  if constexpr (std::is_same_v<T, half>) {
    return static_cast<U>(__half2float(v));
  } else if constexpr (std::is_same_v<T, BFloat16>) {
    return static_cast<U>(v.ToFloat());
  } else {
    return static_cast<U>(v);
  }
}

// Converts an arithmetic value to the stored type T (round to nearest even for the 16-bit types).
template <typename T, typename U>
__device__ __forceinline__ T StoreAs(const U v) {
  if constexpr (std::is_same_v<T, half>) {
    return __float2half(static_cast<float>(v));
  } else if constexpr (std::is_same_v<T, BFloat16>) {
    return BFloat16(static_cast<float>(v));
  } else {
    return static_cast<T>(v);
  }
}

template <typename U>
__device__ __forceinline__ U WarpReduceSum(U v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_down_sync(0xffffffffu, v, offset);
  }
  return v;
}

// Sum across a block of kBlockSize threads. Every thread receives the same total. Safe to call repeatedly with the
// same shared buffer (kBlockSize / 32 entries).
template <typename U, int kBlockSize>
__device__ __forceinline__ U BlockReduceSum(U v, U* partial_sums) {
  constexpr int kNumWarps = kBlockSize / 32;
  v = WarpReduceSum<U>(v);
  if ((threadIdx.x & 31) == 0) {
    partial_sums[threadIdx.x >> 5] = v;
  }
  __syncthreads();
  U total = U(0);
#pragma unroll
  for (int w = 0; w < kNumWarps; ++w) {
    total += partial_sums[w];
  }
  __syncthreads();
  return total;
}

// One block per (n, group). X is (N, C, S) with S = spatial_size, so a group is the contiguous range of
// group_size = channels_per_group * S elements starting at (n * C + group * channels_per_group) * S.
//
// Pass 1 uses a compensated (Kahan) per-thread sum and combines the per-thread sums in double. A plain float sum
// over a large group loses precision for large offsets and leading outliers, while double accumulation per element
// is slow on GPUs with low FP64 throughput. Pass 2 sums squared deviations from that mean in U (float or double).
template <typename T, typename U, int kBlockSize>
__global__ void GroupNormKernel(
    const T* __restrict__ x,
    const T* __restrict__ scale,
    const T* __restrict__ bias,
    T* __restrict__ y,
    const int num_channels,
    const int num_groups,
    const int group_size,
    const int spatial_size,
    const fast_divmod fdm_spatial,
    const U epsilon) {
  __shared__ double double_partial_sums[kBlockSize / 32];
  __shared__ U partial_sums[kBlockSize / 32];

  const int n = blockIdx.x / num_groups;
  const int group = blockIdx.x - n * num_groups;
  const int channels_per_group = group_size / spatial_size;
  const int first_channel = group * channels_per_group;
  const int64_t offset = (static_cast<int64_t>(n) * num_channels + first_channel) * spatial_size;

  const T* x_group = x + offset;
  T* y_group = y + offset;

  U sum = U(0);
  U comp = U(0);  // Kahan compensation
  for (int i = threadIdx.x; i < group_size; i += kBlockSize) {
    const U v = LoadAs<U>(x_group[i]) - comp;
    const U t = sum + v;
    comp = (t - sum) - v;
    sum = t;
  }
  const U mean = static_cast<U>(BlockReduceSum<double, kBlockSize>(static_cast<double>(sum) - static_cast<double>(comp),
                                                                   double_partial_sums) /
                                static_cast<double>(group_size));

  U sum_sq = U(0);
  for (int i = threadIdx.x; i < group_size; i += kBlockSize) {
    const U d = LoadAs<U>(x_group[i]) - mean;
    sum_sq += d * d;
  }
  const U variance = BlockReduceSum<U, kBlockSize>(sum_sq, partial_sums) / static_cast<U>(group_size);
  const U inv_std = U(1) / _Sqrt(variance + epsilon);

  for (int i = threadIdx.x; i < group_size; i += kBlockSize) {
    const int channel = first_channel + fdm_spatial.div(i);
    y_group[i] = StoreAs<T>((LoadAs<U>(x_group[i]) - mean) * inv_std * LoadAs<U>(scale[channel]) +
                            LoadAs<U>(bias[channel]));
  }
}

}  // namespace

template <typename T, typename U>
void GroupNormImpl(
    cudaStream_t stream,
    const T* x,
    const T* scale,
    const T* bias,
    T* y,
    int num_blocks,
    int num_channels,
    int num_groups,
    int spatial_size,
    int group_size,
    float epsilon) {
  const fast_divmod fdm_spatial(spatial_size);
  const U eps = static_cast<U>(epsilon);
  // Small groups do not need a large block; every block size is a multiple of the warp size.
  if (group_size <= 1024) {
    GroupNormKernel<T, U, 128><<<num_blocks, 128, 0, stream>>>(
        x, scale, bias, y, num_channels, num_groups, group_size, spatial_size, fdm_spatial, eps);
  } else {
    GroupNormKernel<T, U, 512><<<num_blocks, 512, 0, stream>>>(
        x, scale, bias, y, num_channels, num_groups, group_size, spatial_size, fdm_spatial, eps);
  }
}

#define SPECIALIZED_IMPL(T, U)                                                                            \
  template void GroupNormImpl<T, U>(cudaStream_t stream, const T* x, const T* scale, const T* bias, T* y, \
                                    int num_blocks, int num_channels, int num_groups, int spatial_size,   \
                                    int group_size, float epsilon);

SPECIALIZED_IMPL(float, float)
SPECIALIZED_IMPL(float, double)
SPECIALIZED_IMPL(double, double)
SPECIALIZED_IMPL(half, float)
SPECIALIZED_IMPL(half, double)
SPECIALIZED_IMPL(BFloat16, float)
SPECIALIZED_IMPL(BFloat16, double)

}  // namespace cuda
}  // namespace onnxruntime
