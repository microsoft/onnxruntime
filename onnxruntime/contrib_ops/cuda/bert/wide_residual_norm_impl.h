// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <cuda_runtime.h>

#include "core/common/status.h"

namespace onnxruntime {
namespace contrib {
namespace cuda {

// update_dtype: 0 = none, 1 = float, 2 = half, 3 = bfloat16.
template <typename T>
Status LaunchWideResidualNorm(cudaStream_t stream, const float* streams, const float* read_weights,
                              const T* norm_weights, const void* update, const void* update1, int update_dtype,
                              const float* retain,
                              const float* write, float* streams_out, T* output0, T* output1, int rows,
                              int num_streams, int hidden, int num_reads, float epsilon);

template <typename T>
Status LaunchSquaredRelu(cudaStream_t stream, const T* input, T* output, int64_t count, float clamp);

template <typename T>
Status LaunchGatedGroupRMSNorm(cudaStream_t stream, const T* input, const T* gate, const T* scale, T* output,
                               int64_t rows, int width, int group_size, float epsilon);

}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
