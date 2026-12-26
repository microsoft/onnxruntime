// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <cstddef>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "contrib_ops/cuda/bert/hyper_connection_low_rank_mix_impl.h"

namespace onnxruntime::contrib::cuda {

// Lazy pre-norm prefill path of HyperConnectionLowRankMix for SM 9.0: the branch-wise RMS norm and the pre-mix run
// inside the down and up GEMMs, so neither the normalized streams nor the up projection are written to device memory.
// Needs BF16, four branches of 2048, rank 256 and hc8 down and up weights.

// From this many rows the path is faster than the cuBLAS path (H200).
constexpr int64_t kHyperConnectionLazyNormMinRows = 1024;

bool CanUseHyperConnectionLazyNorm(const cudaDeviceProp& device_prop, const HyperConnectionLowRankMixConfig& config);

size_t HyperConnectionLazyNormScratchBytes(const HyperConnectionLowRankMixConfig& config);

// tensors.streams_out must be set when the prologue inputs are. All tensors and the scratch must be 16-byte aligned.
cudaError_t LaunchHyperConnectionLazyNorm(const cudaDeviceProp& device_prop, cudaStream_t stream,
                                          const HyperConnectionLowRankMixConfig& config,
                                          const HyperConnectionLowRankMixTensors<__nv_bfloat16>& tensors,
                                          uint8_t* scratch);

}  // namespace onnxruntime::contrib::cuda
