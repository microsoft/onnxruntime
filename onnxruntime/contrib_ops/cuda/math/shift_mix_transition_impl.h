// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <cuda_runtime.h>

#include "core/common/status.h"

namespace onnxruntime {
namespace contrib {
namespace cuda {
namespace shift_mix {

// Elements a thread handles at once and the largest width the kernels serve (kMaxVectors vectors per thread).
constexpr int kVector = 8;
constexpr int kThreads = 256;
constexpr int kMaxVectors = 4;  // per thread; rows of up to half of them run on kernels with fewer registers
constexpr int kMaxHidden = kThreads * kVector * kMaxVectors;

// y = finish(block_output), r = residual + y, normed = norm(r): see the operator ShiftMixTransition. block_output and
// finish_mix are null together. With `programmatic` norm_weight must be constant.
template <typename T>
Status LaunchFinishNorm(cudaStream_t stream, const T* block_output, const T* finish_mix, const T* residual,
                        const T* norm_weight, T* normed, T* residual_out, int rows, int hidden, int block_length,
                        float epsilon, bool programmatic);

// output = prepare(normed) with the coefficients projection + base_mix, and finish_mix_out (may be null).
// projection: [rows, 4 * groups]; base_mix: [4, groups, hidden / groups], constant with `programmatic`.
template <typename T>
Status LaunchPrepare(cudaStream_t stream, const T* normed, const T* projection, const T* base_mix, T* output,
                     T* finish_mix_out, int rows, int hidden, int groups, int block_length, bool programmatic);

}  // namespace shift_mix
}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime