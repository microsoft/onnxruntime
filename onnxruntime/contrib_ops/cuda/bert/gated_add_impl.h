// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <cuda_runtime_api.h>

#include "core/common/status.h"

namespace onnxruntime {
namespace contrib {
namespace cuda {

template <typename T>
Status LaunchGatedAddKernel(cudaStream_t stream,
                            T* output,
                            const T* x,
                            const T* y,
                            const T* gate,
                            int64_t count,
                            int64_t hidden_size);

// use_pdl: programmatic dependent launch; only the constant `weight` is read before the predecessor finishes. It needs
// a constant `weight` and falls back to a plain launch on devices or kernel images without griddepcontrol.
Status LaunchProjectedSigmoidGateMul(cudaStream_t stream,
                                     const uint16_t* attention,
                                     const uint16_t* activation,
                                     const uint16_t* weight,
                                     const uint16_t* residual,
                                     uint16_t* output,
                                     int64_t rows,
                                     int64_t input_width,
                                     int64_t output_width,
                                     bool use_pdl = false);

}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime