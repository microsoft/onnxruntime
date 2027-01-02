// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <cuda_runtime.h>

#include "core/common/status.h"

namespace onnxruntime {
namespace contrib {
namespace cuda {
namespace shift_mix {

// Elements a thread handles at once and the largest width the kernels serve (up to 8192 channels, kMaxVectors vectors
// per thread; rows up to half of that width run on kernels with fewer registers).
constexpr int kVector = 8;
constexpr int kThreads = 256;
constexpr int kMaxVectors = 4;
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

// The whole transition in two kernels, for up to kMaxFusedRows rows, widths up to kMaxFusedHidden and groups of at most
// kMaxFusedWidth columns. Wider rows (up to kMaxHidden = 8192) fall back to the three-kernel path. packed_mix is the
// projection as [groups, 4, hidden] (LaunchPackMix); inverse_rms is a scratch buffer with one value per row. A group's
// columns need only the four values per row that its own part of the projection gives, so one thread block per group
// computes these from the whole rows and finishes the columns with them, instead of a kernel each for the norm, the
// product and the mix.
constexpr int kMaxFusedRows = 16;
constexpr int kMaxFusedHidden = 2048;
constexpr int kMaxFusedWidth = 64;

inline bool SupportsFused(int64_t hidden, int64_t groups) {
  return groups > 0 && hidden <= kMaxFusedHidden && hidden % groups == 0 && hidden / groups <= kMaxFusedWidth &&
         (hidden / groups) % kVector == 0;
}

template <typename T>
Status LaunchPackMix(cudaStream_t stream, const T* mix_weight, T* packed_mix, int hidden, int groups);

template <typename T>
Status LaunchFused(cudaStream_t stream, const T* block_output, const T* finish_mix, const T* residual, const T* norm_weight,
                   const T* packed_mix, const T* base_mix, T* output, T* residual_out, T* finish_mix_out, float* inverse_rms,
                   int rows, int hidden, int groups, int block_length, float epsilon, bool programmatic);

}  // namespace shift_mix
}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime