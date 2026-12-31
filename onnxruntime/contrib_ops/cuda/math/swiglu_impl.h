// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include "core/providers/cuda/cuda_common.h"

namespace onnxruntime {
namespace contrib {
namespace cuda {

// `cols` is the width of one half when gate and up are the two halves of a single
// `[.., 2 * cols]` row; pass 0 when they are separate, densely packed tensors.
// `round_activation` narrows gate * Sigmoid(alpha * gate) to T before it is multiplied by the up half.
template <typename T>
Status LaunchSwiGLU(cudaStream_t stream, int64_t count, int64_t cols, float limit,
                    float alpha, float beta, bool round_activation,
                    const T* gate, const T* up, T* output);

// The default SwiGLU (SiLU(gate) * up) of rows whose columns alternate blocks of 4 gate and 4 up values
// ([g0..g3, u0..u3, g4..g7, u4..u7, ...]), the layout of a MatMulNBits with activation="swiglu". Reads `rows` rows of
// `cols` values (a multiple of 8) `input_stride` apart and writes rows of cols / 2 values `output_stride` apart.
template <typename T>
Status LaunchSwiGLUBlock4(cudaStream_t stream, int64_t rows, int64_t cols, const T* input, int64_t input_stride,
                          T* output, int64_t output_stride);

}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
