// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <cstdint>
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

// Sum across a block of kBlockSize threads. Only thread 0 receives the total. The buffer holds kBlockSize doubles.
// One warp does all the additions: V can be double, and FP64 runs at 1/32 or 1/64 of the FP32 rate on many GPUs.
template <typename V, int kBlockSize>
__device__ __forceinline__ V BlockReduceSum(V v, double* shared_buffer) {
  V* values = reinterpret_cast<V*>(shared_buffer);
  values[threadIdx.x] = v;
  __syncthreads();
  if (threadIdx.x < 32) {
#pragma unroll
    for (int w = 1; w < kBlockSize / 32; ++w) {
      v += values[w * 32 + threadIdx.x];
    }
    v = WarpReduceSum<V>(v);
  }
  return v;
}

// Sends a value from thread 0 to the whole block.
template <typename V>
__device__ __forceinline__ V BlockBroadcast(const V v, double* shared_buffer) {
  V* value = reinterpret_cast<V*>(shared_buffer);
  __syncthreads();
  if (threadIdx.x == 0) {
    *value = v;
  }
  __syncthreads();
  const V result = *value;
  __syncthreads();
  return result;
}

// The 16-bit types are loaded and stored 16 bytes at a time in the large blocks. Wider loads do not help the 32 and
// 64-bit types or the small groups.
template <typename T, int kBlockSize>
constexpr int kVectorWidth = sizeof(T) == 2 && kBlockSize >= 512 ? 8 : 1;

// Number of leading elements before the first 16-byte boundary.
template <typename T>
__device__ __forceinline__ int UnalignedHead(const T* p, const int count) {
  const int head = static_cast<int>((16 - reinterpret_cast<uintptr_t>(p) % 16) % 16 / sizeof(T));
  return min(head, count);
}

// Calls fn(value) for the elements of p[0, count) that belong to this thread.
template <typename T, int kBlockSize, typename F>
__device__ __forceinline__ void ForEachElement(const T* p, const int count, F fn) {
  constexpr int kWidth = kVectorWidth<T, kBlockSize>;
  if constexpr (kWidth == 1) {
    for (int i = threadIdx.x; i < count; i += kBlockSize) {
      fn(p[i]);
    }
  } else {
    const int head = UnalignedHead(p, count);
    const int num_vectors = (count - head) / kWidth;
    const uint4* vectors = reinterpret_cast<const uint4*>(p + head);
    for (int i = threadIdx.x; i < num_vectors; i += kBlockSize) {
      const uint4 v = vectors[i];
#pragma unroll
      for (int k = 0; k < kWidth; ++k) {
        fn(reinterpret_cast<const T*>(&v)[k]);
      }
    }
    // The head and the tail are shorter than a vector, so one element per thread covers them.
    const int thread = threadIdx.x;
    if (thread < head) {
      fn(p[thread]);
    }
    const int tail = head + num_vectors * kWidth + thread;
    if (tail < count) {
      fn(p[tail]);
    }
  }
}

template <typename U>
struct Statistics {
  double mean;  // valid on every thread
  U sum_sq;     // sum of squared deviations from the mean, valid on thread 0
};

// Pass 1 uses a compensated (Kahan) per-thread sum and combines the per-thread sums in double. A plain float sum
// over a large group loses precision for large offsets and leading outliers, while double accumulation per element
// is slow on GPUs with low FP64 throughput. Pass 2 sums squared deviations from that mean in U (float or double).
template <typename T, typename U, int kBlockSize>
__device__ __forceinline__ Statistics<U> ComputeStatistics(const T* x, const int count, double* shared_buffer) {
  U sum = U(0);
  U comp = U(0);  // Kahan compensation
  ForEachElement<T, kBlockSize>(x, count, [&](const T value) {
    const U v = LoadAs<U>(value) - comp;
    const U t = sum + v;
    comp = (t - sum) - v;
    sum = t;
  });
  double mean = BlockReduceSum<double, kBlockSize>(static_cast<double>(sum) - static_cast<double>(comp), shared_buffer);
  if (threadIdx.x == 0) {
    mean /= static_cast<double>(count);
  }
  mean = BlockBroadcast(mean, shared_buffer);

  const U center = static_cast<U>(mean);
  U sum_sq = U(0);
  ForEachElement<T, kBlockSize>(x, count, [&](const T value) {
    const U d = LoadAs<U>(value) - center;
    sum_sq += d * d;
  });
  return {mean, BlockReduceSum<U, kBlockSize>(sum_sq, shared_buffer)};
}

// Normalizes elements [begin, begin + count) of a group. x, y, scale and bias point to the start of the group.
template <typename T, typename U, int kBlockSize>
__device__ __forceinline__ void Normalize(const T* x, const T* scale, const T* bias, T* y, const int begin,
                                          const int count, const int spatial_size, const fast_divmod& fdm_spatial,
                                          const U mean, const U inv_std) {
  constexpr int kWidth = kVectorWidth<T, kBlockSize>;
  const auto normalize = [&](const T value, const int channel) {
    return StoreAs<T>((LoadAs<U>(value) - mean) * inv_std * LoadAs<U>(scale[channel]) + LoadAs<U>(bias[channel]));
  };
  x += begin;
  y += begin;
  if constexpr (kWidth > 1) {
    const int head = UnalignedHead(x, count);
    if (UnalignedHead(y, count) == head) {
      const int num_vectors = (count - head) / kWidth;
      const uint4* x_vectors = reinterpret_cast<const uint4*>(x + head);
      uint4* y_vectors = reinterpret_cast<uint4*>(y + head);
      for (int i = threadIdx.x; i < num_vectors; i += kBlockSize) {
        const uint4 v = x_vectors[i];
        uint4 result;
        const int first = begin + head + i * kWidth;
        int channel = fdm_spatial.div(first);
        int channel_end = (channel + 1) * spatial_size - first;  // a vector can span several channels
#pragma unroll
        for (int k = 0; k < kWidth; ++k) {
          if (k >= channel_end) {
            ++channel;
            channel_end += spatial_size;
          }
          reinterpret_cast<T*>(&result)[k] = normalize(reinterpret_cast<const T*>(&v)[k], channel);
        }
        y_vectors[i] = result;
      }
      const int thread = threadIdx.x;
      if (thread < head) {
        y[thread] = normalize(x[thread], fdm_spatial.div(begin + thread));
      }
      const int tail = head + num_vectors * kWidth + thread;
      if (tail < count) {
        y[tail] = normalize(x[tail], fdm_spatial.div(begin + tail));
      }
      return;
    }
  }
  for (int i = threadIdx.x; i < count; i += kBlockSize) {
    y[i] = normalize(x[i], fdm_spatial.div(begin + i));
  }
}

// One block per (n, group). X is (N, C, S) with S = spatial_size, so a group is the contiguous range of
// group_size = channels_per_group * S elements starting at (n * num_groups + group) * group_size.
template <typename T, typename U, int kBlockSize>
__global__ void GroupNormKernel(
    const T* __restrict__ x,
    const T* __restrict__ scale,
    const T* __restrict__ bias,
    T* __restrict__ y,
    const int num_groups,
    const int group_size,
    const int spatial_size,
    const fast_divmod fdm_spatial,
    const U epsilon) {
  __shared__ double shared_buffer[kBlockSize];

  const int64_t offset = static_cast<int64_t>(blockIdx.x) * group_size;
  const int first_channel = (blockIdx.x % num_groups) * (group_size / spatial_size);

  const Statistics<U> stats = ComputeStatistics<T, U, kBlockSize>(x + offset, group_size, shared_buffer);
  U inv_std = U(0);
  if (threadIdx.x == 0) {
    inv_std = U(1) / _Sqrt(stats.sum_sq / static_cast<U>(group_size) + epsilon);
  }
  inv_std = BlockBroadcast(inv_std, shared_buffer);

  Normalize<T, U, kBlockSize>(x + offset, scale + first_channel, bias + first_channel, y + offset, 0, group_size,
                              spatial_size, fdm_spatial, static_cast<U>(stats.mean), inv_std);
}

// The two kernels below handle a group with several blocks, one per chunk of chunk_size elements.
// The first one writes the mean (x) and the sum of squared deviations from that mean (y) of each chunk.
template <typename T, typename U, int kBlockSize>
__global__ void ChunkStatisticsKernel(
    const T* __restrict__ x,
    double2* __restrict__ chunk_stats,
    const int group_size,
    const int chunk_size,
    const int chunks_per_group) {
  __shared__ double shared_buffer[kBlockSize];

  const int block = blockIdx.x / chunks_per_group;
  const int begin = (blockIdx.x - block * chunks_per_group) * chunk_size;
  const Statistics<U> stats = ComputeStatistics<T, U, kBlockSize>(
      x + static_cast<int64_t>(block) * group_size + begin, min(chunk_size, group_size - begin), shared_buffer);
  if (threadIdx.x == 0) {
    chunk_stats[blockIdx.x] = make_double2(stats.mean, static_cast<double>(stats.sum_sq));
  }
}

// Combines the chunk statistics of the group in double and normalizes one chunk. The combination is repeated by every
// block of the group. It reads at most kMaxChunksPerGroup entries, which is cheaper than another kernel launch.
template <typename T, typename U, int kBlockSize>
__global__ void ChunkNormalizeKernel(
    const T* __restrict__ x,
    const T* __restrict__ scale,
    const T* __restrict__ bias,
    T* __restrict__ y,
    const double2* __restrict__ chunk_stats,
    const int num_groups,
    const int group_size,
    const int spatial_size,
    const int chunk_size,
    const int chunks_per_group,
    const fast_divmod fdm_spatial,
    const U epsilon) {
  __shared__ double shared_buffer[1];

  // Reverse order: the chunks that the first kernel read last are the ones that can still be in the L2 cache.
  const int index = gridDim.x - 1 - blockIdx.x;
  const int block = index / chunks_per_group;
  const int begin = (index - block * chunks_per_group) * chunk_size;

  U mean = U(0);
  U inv_std = U(0);
  if (threadIdx.x < 32) {
    const double2* stats = chunk_stats + static_cast<int64_t>(block) * chunks_per_group;
    double sum = 0.0;
    for (int i = threadIdx.x; i < chunks_per_group; i += 32) {
      sum += stats[i].x * static_cast<double>(min(chunk_size, group_size - i * chunk_size));
    }
    const double group_mean = __shfl_sync(0xffffffffu, WarpReduceSum(sum), 0) / static_cast<double>(group_size);
    double sum_sq = 0.0;
    for (int i = threadIdx.x; i < chunks_per_group; i += 32) {
      const double d = stats[i].x - group_mean;
      sum_sq += stats[i].y + d * d * static_cast<double>(min(chunk_size, group_size - i * chunk_size));
    }
    mean = static_cast<U>(group_mean);
    inv_std = U(1) / _Sqrt(static_cast<U>(WarpReduceSum(sum_sq) / static_cast<double>(group_size)) + epsilon);
  }
  mean = BlockBroadcast(mean, shared_buffer);
  inv_std = BlockBroadcast(inv_std, shared_buffer);

  const int64_t offset = static_cast<int64_t>(block) * group_size;
  const int first_channel = (block % num_groups) * (group_size / spatial_size);
  Normalize<T, U, kBlockSize>(x + offset, scale + first_channel, bias + first_channel, y + offset, begin,
                              min(chunk_size, group_size - begin), spatial_size, fdm_spatial, mean, inv_std);
}

}  // namespace

template <typename T, typename U>
void GroupNormImpl(
    cudaStream_t stream,
    const T* x,
    const T* scale,
    const T* bias,
    T* y,
    double2* chunk_stats,
    int num_blocks,
    int num_groups,
    int spatial_size,
    int group_size,
    int chunk_size,
    float epsilon) {
  const fast_divmod fdm_spatial(spatial_size);
  const U eps = static_cast<U>(epsilon);
  if (chunk_size < group_size) {
    const int chunks_per_group = GroupNormChunksPerGroup(group_size, chunk_size);
    const int num_chunks = num_blocks * chunks_per_group;  // fits: X has more than 8K elements per chunk
    ChunkStatisticsKernel<T, U, 512><<<num_chunks, 512, 0, stream>>>(
        x, chunk_stats, group_size, chunk_size, chunks_per_group);
    ChunkNormalizeKernel<T, U, 512><<<num_chunks, 512, 0, stream>>>(
        x, scale, bias, y, chunk_stats, num_groups, group_size, spatial_size, chunk_size, chunks_per_group,
        fdm_spatial, eps);
  } else if (group_size <= 1024) {
    // Small groups do not need a large block; every block size is a multiple of the warp size.
    GroupNormKernel<T, U, 128><<<num_blocks, 128, 0, stream>>>(
        x, scale, bias, y, num_groups, group_size, spatial_size, fdm_spatial, eps);
  } else {
    GroupNormKernel<T, U, 512><<<num_blocks, 512, 0, stream>>>(
        x, scale, bias, y, num_groups, group_size, spatial_size, fdm_spatial, eps);
  }
}

#define SPECIALIZED_IMPL(T, U)                                                                              \
  template void GroupNormImpl<T, U>(cudaStream_t stream, const T* x, const T* scale, const T* bias, T* y,   \
                                    double2* chunk_stats, int num_blocks, int num_groups, int spatial_size, \
                                    int group_size, int chunk_size, float epsilon);

SPECIALIZED_IMPL(float, float)
SPECIALIZED_IMPL(float, double)
SPECIALIZED_IMPL(double, double)
SPECIALIZED_IMPL(half, float)
SPECIALIZED_IMPL(half, double)
SPECIALIZED_IMPL(BFloat16, float)
SPECIALIZED_IMPL(BFloat16, double)

}  // namespace cuda
}  // namespace onnxruntime
