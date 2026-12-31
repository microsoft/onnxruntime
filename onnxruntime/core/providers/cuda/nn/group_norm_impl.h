// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <cuda_runtime.h>

namespace onnxruntime {
namespace cuda {

// Number of elements per thread block for a group of group_size elements, num_blocks = N * num_groups.
// Returns group_size when one block should process the whole group. That leaves most of the GPU idle when there are few
// groups. Splitting a group costs a second kernel launch and reads X from memory again when one block would have found
// it in the L2 cache, so with many groups it only pays when the groups that run at the same time do not fit in there.
inline int GroupNormChunkSize(int num_blocks, int group_size) {
  constexpr int kMinChunkSize = 16 * 1024;
  constexpr int kMaxChunksPerGroup = 128;
  constexpr int kFewBlocks = 32;
  const int min_split_size = num_blocks <= kFewBlocks ? 64 * 1024 : 128 * 1024;
  if (group_size < min_split_size) {
    return group_size;
  }
  const int chunk_size = (group_size - 1) / kMaxChunksPerGroup + 1;
  return chunk_size > kMinChunkSize ? chunk_size : kMinChunkSize;
}

inline int GroupNormChunksPerGroup(int group_size, int chunk_size) {
  return (group_size - 1) / chunk_size + 1;
}

// Launches one thread block per (n, group), or one per chunk of a group if chunk_size < group_size.
//   T: CUDA element type of X, Y, scale and bias (float, double, half, BFloat16).
//   U: compute type: float, or double (T is double, or stash_type is DOUBLE).
// X and Y have shape (N, C, spatial_size) once the trailing dimensions are flattened.
// num_blocks = N * num_groups, group_size = (C / num_groups) * spatial_size and must fit in an int.
// chunk_size = GroupNormChunkSize(num_blocks, group_size).
// chunk_stats: scratch for num_blocks * GroupNormChunksPerGroup(group_size, chunk_size) entries, unused (can be null)
// if chunk_size == group_size.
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
    float epsilon);

}  // namespace cuda
}  // namespace onnxruntime
