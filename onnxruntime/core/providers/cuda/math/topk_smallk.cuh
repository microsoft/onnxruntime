// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// Streaming small-K top-K for a long contiguous last axis.
//
// RadixTopK gives one CUDA block to each row and makes ~7 passes over it, so an LLM-sized
// selection (K = 16 over a 248320-wide vocabulary, 8 rows) runs 8 blocks on a 132-SM device and
// measures 1.36 ms on H200. This path instead makes ONE pass with a grid-wide split.
//
// Elements are compared as 64-bit composite keys `(order_key << 32) | ~index`. The composite makes
// the comparison total: equal values are broken towards the lower index, which is the tie order
// RadixTopK's BIGGER/SMALLER produce. The K-th largest of a block's per-thread maxima bounds the
// block's K-th element from below, so a second look at the block's elements collects only a few
// more than K candidates in shared memory, which each warp sorts and the block merges once.
// Blocks merge through a small candidate buffer that a second single-warp kernel reduces.
//
// HybridTopK is preferred when supported, but this path also covers its gaps: smallest-element
// selection (largest == 0), dimensions beyond HybridTopK's 256-partition limit (> 851968), and
// grids that HybridTopK rejects because its cooperative reduction cannot satisfy residency.
//
// Restricted to float/half/bfloat16 on the last axis with K <= 32; everything else falls back.

#pragma once

#include <cstdint>
#include <limits>
#include <type_traits>

#include "core/providers/cuda/cu_inc/common.cuh"
#include "topk_impl.h"

namespace onnxruntime {
namespace cuda {
namespace smallk_topk {

constexpr int64_t kMaxK = 32;
constexpr int64_t kMinDimension = 4096;
constexpr int64_t kElementsPerBlock = 16384;
constexpr int kThreads = 256;
constexpr int kMaxBlocksPerRow = 64;

template <typename T>
struct Supported : std::false_type {};
template <>
struct Supported<float> : std::true_type {};
template <>
struct Supported<__half> : std::true_type {};
template <>
struct Supported<BFloat16> : std::true_type {};
template <>
struct Supported<__nv_bfloat16> : std::true_type {};

// Monotone float -> uint32 map: ordering the bit patterns as unsigned integers reproduces the
// float ordering (negatives are inverted, positives get their sign bit set).
__device__ __forceinline__ uint32_t OrderKey(float v) {
  const uint32_t u = v == 0.0f ? 0u : __float_as_uint(v);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ __forceinline__ float ToFloat(float v) { return v; }
__device__ __forceinline__ float ToFloat(__half v) { return __half2float(v); }
__device__ __forceinline__ float ToFloat(BFloat16 v) { return static_cast<float>(v); }
__device__ __forceinline__ float ToFloat(__nv_bfloat16 v) { return __bfloat162float(v); }

template <typename T>
__device__ __forceinline__ uint64_t Composite(T value, int64_t index, int64_t largest) {
  const uint32_t key = OrderKey(ToFloat(value));
  const uint32_t ordered = (1 == largest) ? key : ~key;
  return (static_cast<uint64_t>(ordered) << 32) | static_cast<uint32_t>(~static_cast<uint32_t>(index));
}

// Sorts one value per lane into descending order across the warp.
__device__ __forceinline__ uint64_t WarpSortDescending(uint64_t v) {
  const int lane = static_cast<int>(threadIdx.x) & 31;
#pragma unroll
  for (int k = 2; k <= 32; k <<= 1) {
#pragma unroll
    for (int j = k >> 1; j > 0; j >>= 1) {
      const uint64_t p = __shfl_xor_sync(0xffffffffu, v, j);
      const bool desc_half = (lane & k) == 0;
      const bool keep_larger = ((lane & j) == 0) == desc_half;
      v = keep_larger ? (v > p ? v : p) : (v < p ? v : p);
    }
  }
  return v;
}

// Keeps the 32 largest of two descending warp-sorted sequences (bitonic merge).
__device__ __forceinline__ uint64_t WarpMergeDescending(uint64_t a, uint64_t b) {
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const uint64_t br = __shfl_xor_sync(0xffffffffu, b, 31);
  uint64_t m = a > br ? a : br;
#pragma unroll
  for (int j = 16; j > 0; j >>= 1) {
    const uint64_t p = __shfl_xor_sync(0xffffffffu, m, j);
    m = ((lane & j) == 0) ? (m > p ? m : p) : (m < p ? m : p);
  }
  return m;
}

template <typename T>
__global__ void __launch_bounds__(kThreads, 2) PartialTopK(const T* __restrict__ X, uint64_t* __restrict__ candidates,
                                                           int64_t dimension, int64_t K, int64_t largest,
                                                           int blocks_per_row) {
  constexpr int kWarps = kThreads / 32;
  constexpr int kMaxHits = 4 * kThreads;
  __shared__ uint64_t warp_best[kThreads];
  __shared__ uint64_t hits[kMaxHits];
  __shared__ uint64_t block_threshold;
  __shared__ int hit_count;

  const int row = static_cast<int>(blockIdx.y);
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const T* row_x = X + static_cast<size_t>(row) * dimension;

  // Threads read 16-byte vectors.
  constexpr int kVec = 16 / sizeof(T);
  const int64_t vectors = (dimension + kVec - 1) / kVec;
  const int64_t stride = static_cast<int64_t>(blocks_per_row) * kThreads;
  // Rows start 16-byte aligned only when the dimension is a multiple of the vector size.
  const bool aligned = (reinterpret_cast<uintptr_t>(row_x) & 15) == 0;
  struct Vec {
    T v[kVec];
  };
  const auto load = [&](int64_t vec, Vec& x) {
    const int64_t first = vec * kVec;
    if (first >= dimension) return;
    if (aligned && first + kVec <= dimension) {
      const uint4 raw = *reinterpret_cast<const uint4*>(row_x + first);
      x = *reinterpret_cast<const Vec*>(&raw);
    } else {
#pragma unroll
      for (int j = 0; j < kVec; ++j) {
        if (first + j < dimension) x.v[j] = row_x[first + j];
      }
    }
  };
  // The thread's first vectors stay in registers, which holds a whole block of kElementsPerBlock 16-bit elements. Their
  // loads overlap, and so does each later one with the scan of its predecessor.
  constexpr int kHeld = kElementsPerBlock / kThreads / kVec <= 8 ? kElementsPerBlock / kThreads / kVec : 8;
  Vec held[kHeld];
  const int64_t vec = static_cast<int64_t>(blockIdx.x) * kThreads + threadIdx.x;
#pragma unroll
  for (int h = 0; h < kHeld; ++h) load(vec + h * stride, held[h]);
  const auto composite = [&](const Vec& x, int64_t at, int j) -> uint64_t {
    const int64_t index = at * kVec + j;
    return index < dimension ? Composite<T>(x.v[j], index, largest) : 0;
  };
  // Merges the warps' descending lists into warp 0's; the other warps' results are partial. A warp publishes its list
  // only in the round that merges it, so no round writes a slot that the previous one may still be reading.
  const auto merge_block = [&](uint64_t m) {
#pragma unroll
    for (int step = 1; step < kWarps; step <<= 1) {
      const int position = warp & (2 * step - 1);
      if (position == step) warp_best[warp * 32 + lane] = m;
      __syncthreads();
      if (position == 0) m = WarpMergeDescending(m, warp_best[(warp + step) * 32 + lane]);
    }
    return m;
  };

  // Calls visit(vector, vector index) for every vector of the thread. The later ones are read again on every call.
  const auto for_each_vector = [&](const auto& visit) {
#pragma unroll
    for (int h = 0; h < kHeld; ++h) visit(held[h], vec + h * stride);
    int64_t at = vec + kHeld * stride;
    if (at < vectors) {
      Vec next;
      load(at, next);
      for (; at < vectors; at += stride) {
        const Vec cur = next;
        load(at + stride, next);
        visit(cur, at);
      }
    }
  };

  // The maxima cover all elements: a bound from the held ones alone would let most of a rising row through.
  uint64_t lane_max = 0;
  for_each_vector([&](const Vec& x, int64_t at) {
#pragma unroll
    for (int j = 0; j < kVec; ++j) {
      const uint64_t v = composite(x, at, j);
      lane_max = v > lane_max ? v : lane_max;
    }
  });
  uint64_t best = merge_block(WarpSortDescending(lane_max));
  // For K = 1 that is the block's maximum already.
  bool again = K > 1;
  while (again) {
    // `best` holds the K largest of distinct elements of the block (zeros past their number).
    if (threadIdx.x == 0) hit_count = 0;
    if (threadIdx.x == static_cast<unsigned>(K - 1)) block_threshold = best > 0 ? best - 1 : 0;
    __syncthreads();
    const uint64_t threshold = block_threshold;
    for_each_vector([&](const Vec& x, int64_t at) {
#pragma unroll
      for (int j = 0; j < kVec; ++j) {
        const uint64_t v = composite(x, at, j);
        if (v > threshold) {
          const int slot = atomicAdd(&hit_count, 1);
          if (slot < kMaxHits) hits[slot] = v;
        }
      }
    });
    __syncthreads();
    // Every element above the threshold was collected, or enough of them to raise it: the K-th largest of more than K
    // distinct elements above the threshold is above their smallest.
    again = hit_count > kMaxHits;
    const int count = again ? kMaxHits : hit_count;
    best = 0;
    for (int base = 0; base < count; base += kThreads) {
      const int slot = base + static_cast<int>(threadIdx.x);
      const uint64_t sorted = WarpSortDescending(slot < count ? hits[slot] : 0);
      best = base == 0 ? sorted : WarpMergeDescending(best, sorted);
    }
    best = merge_block(best);
    __syncthreads();
  }

  if (threadIdx.x < K) {
    candidates[(static_cast<size_t>(row) * blocks_per_row + blockIdx.x) * K + lane] = best;
  }
}

template <typename T>
__global__ void FinalTopK(const T* __restrict__ X, T* __restrict__ V, int64_t* __restrict__ I,
                          const uint64_t* __restrict__ candidates, int64_t dimension, int64_t K,
                          int total_candidates) {
  const int row = static_cast<int>(blockIdx.x);
  const int lane = static_cast<int>(threadIdx.x);
  const uint64_t* row_cand = candidates + static_cast<size_t>(row) * total_candidates;

  // Every block of the partial pass wrote its K candidates in descending order, so a list only needs a merge (6
  // shuffles). Short lists are taken 32 candidates at a time, which adds a sort (15 shuffles) but saves most merges.
  uint64_t m = 0;
  if (K > 8) {
    for (int base = 0; base < total_candidates; base += static_cast<int>(K)) {
      m = WarpMergeDescending(m, lane < K ? row_cand[base + lane] : 0);
    }
  } else {
    for (int base = 0; base < total_candidates; base += 32) {
      const uint64_t v = base + lane < total_candidates ? row_cand[base + lane] : 0;
      m = WarpMergeDescending(m, WarpSortDescending(v));
    }
  }
  if (lane < K) {
    const int64_t index = static_cast<int64_t>(~static_cast<uint32_t>(m & 0xffffffffu));
    V[static_cast<size_t>(row) * K + lane] = X[static_cast<size_t>(row) * dimension + index];
    I[static_cast<size_t>(row) * K + lane] = index;
  }
}

inline bool IsSupported(const CudaKernel* kernel, int32_t axis, size_t size,
                        int64_t rows, int64_t dimension, int64_t k) {
  // The partial pass maps rows onto grid.y, which is far more constrained than grid.x.
  return axis == static_cast<int32_t>(size) - 1 &&
         k >= 1 && k <= kMaxK &&
         dimension > kMinDimension && dimension <= static_cast<int64_t>(std::numeric_limits<int32_t>::max()) &&
         rows >= 1 && rows <= static_cast<int64_t>(kernel->GetDeviceProp().maxGridSize[1]);
}

template <typename T>
Status Run(const CudaKernel* kernel,
           cudaStream_t stream,
           void* alloc_stream,
           const T* input,
           T* output_v,
           int64_t* output_i,
           int64_t rows,
           int64_t dimension,
           int64_t k,
           int64_t largest) {
  int blocks_per_row = static_cast<int>((dimension + kElementsPerBlock - 1) / kElementsPerBlock);
  blocks_per_row = blocks_per_row < 1 ? 1 : blocks_per_row;
  blocks_per_row = blocks_per_row > kMaxBlocksPerRow ? kMaxBlocksPerRow : blocks_per_row;
  const int total_candidates = blocks_per_row * static_cast<int>(k);
  auto candidates = kernel->GetScratchBuffer<uint64_t>(
      SafeInt<size_t>(rows) * total_candidates, alloc_stream);

  const dim3 partial_grid{static_cast<unsigned>(blocks_per_row), static_cast<unsigned>(rows)};
  PartialTopK<T><<<partial_grid, kThreads, 0, stream>>>(
      input, candidates.get(), dimension, k, largest, blocks_per_row);
  FinalTopK<T><<<static_cast<unsigned>(rows), 32, 0, stream>>>(
      input, output_v, output_i, candidates.get(), dimension, k, total_candidates);
  return CUDA_CALL(cudaGetLastError());
}

}  // namespace smallk_topk
}  // namespace cuda
}  // namespace onnxruntime
