// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <cuda_runtime.h>

#include "core/common/status.h"

namespace onnxruntime::contrib::cuda {

// For each of `rows` rows of `hidden` elements:
//   r = residual                                          (update == nullptr)
//   r = T(residual + T(rms(update, post_epsilon) * post_scale))   (otherwise)
//   output = T(rms(r, epsilon) * scale);  residual_out = r (when residual_out != nullptr)
// rms(x, e) = x / sqrt(mean(x^2) + e), computed in float. scale and post_scale are float.
// allow_pdl: scale and post_scale are constants, so the kernel may start (and read them) before the producer of
// residual / update finishes (programmatic dependent launch).
template <typename T>
Status LaunchSandwichNorm(cudaStream_t stream, const T* residual, const T* update, const float* scale,
                          const float* post_scale, T* output, T* residual_out, int64_t rows, int hidden,
                          float epsilon, float post_epsilon, bool allow_pdl);

}  // namespace onnxruntime::contrib::cuda
