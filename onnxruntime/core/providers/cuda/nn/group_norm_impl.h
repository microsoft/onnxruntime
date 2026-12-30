// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <cuda_runtime.h>

namespace onnxruntime {
namespace cuda {

// Launches one thread block per (n, group), num_blocks = N * num_groups.
//   T: CUDA element type of X, Y, scale and bias (float, double, half, BFloat16).
//   U: compute type: float, or double (T is double, or stash_type is DOUBLE).
// X and Y have shape (N, C, spatial_size) once the trailing dimensions are flattened.
// group_size = (C / num_groups) * spatial_size and must fit in an int.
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
    float epsilon);

}  // namespace cuda
}  // namespace onnxruntime
