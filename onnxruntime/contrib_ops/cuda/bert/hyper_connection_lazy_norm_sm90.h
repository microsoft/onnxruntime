// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <algorithm>
#include <cmath>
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

// The down kernel multiplies the raw streams by norm_scale * down_weight and norm_scale * inject_weight and scales the
// products by inv_rms only afterwards, so unlike the norm-first path it needs these numbers in range. The arguments
// are max|norm_scale| and the largest sum of the squares of a column of a branch of inject_weight; infinity or NaN
// fails.
//
// Overflow: the raw products are finite when max|norm_scale| * (the largest 2-norm of a column of a branch of the down
// or inject weights) <= 2^62. A finite float32 sum of squares bounds the 2-norm of a branch's stream by 2^64, so by
// Cauchy-Schwarz no product or partial sum reaches 2^127, and no folded weight 2^63. (If the sum of squares overflows,
// the products are not used.) Finite FP16 group scales bound an hc8 down weight by 127 * 65504 < 2^23; the inject
// weights are measured.
//
// Underflow: BF16 has no bits below 2^-133, so folding loses at most 2^-134 of a weight, whatever its size, and float32
// rounds a raw product to a multiple of 2^-149. The magnitudes of a normalized branch add up to at most 2048, and
// inv_rms is at most 2^74.5 because the smallest epsilon is 2^-149 (without one it could be infinite). For any weights
// and streams, the normalized products of the four branches therefore lose less than
// 4 * 2048 * (2^-134 + 2 * 2^-149 * 2^74.5) < 2^-60; the 2 stands for the two halves of an inject weight. Only a tiny
// gate_div or a huge silu_alpha can make that visible. With the limits below, the input of a gate changes by less than
// 2^-20, and so the gate by a relative error of less than 2^-20: inject / gate_div changes by less than 2^-60 * 2^40,
// and up by less than 2^-60 * 2^8 * 1.1 (the largest slope of z * sigmoid(z)) * 2^31 (256 hc8 up weights below 2^23).
inline bool HyperConnectionLazyNormInRange(const HyperConnectionLowRankMixConfig& config, double norm_scale_amax,
                                           double inject_column_squares) {
  constexpr double kHc8DownColumnSquares = 0x1p57;  // 2048 rows below 2^23
  return norm_scale_amax * norm_scale_amax * std::max(inject_column_squares, kHc8DownColumnSquares) <= 0x1p124 &&
         config.epsilon > 0.0f && std::fabs(config.gate_div) >= 0x1p-40f && std::fabs(config.silu_alpha) <= 0x1p8f;
}

// Whether the path supports this problem and its kernels can run on the current device, which device_prop describes. An
// SM 9.0 device is not enough: the image of the kernels may lack SM 9.0 code or fail to load.
bool CanUseHyperConnectionLazyNorm(const cudaDeviceProp& device_prop, const HyperConnectionLowRankMixConfig& config);

size_t HyperConnectionLazyNormScratchBytes(const HyperConnectionLowRankMixConfig& config);

// Requires that HyperConnectionLazyNormInRange and, on this device, CanUseHyperConnectionLazyNorm returned true; the
// latter also prepares the kernels. tensors.streams_out must be set when the prologue inputs are. All tensors and the
// scratch must be 16-byte aligned.
cudaError_t LaunchHyperConnectionLazyNorm(const cudaDeviceProp& device_prop, cudaStream_t stream,
                                          const HyperConnectionLowRankMixConfig& config,
                                          const HyperConnectionLowRankMixTensors<__nv_bfloat16>& tensors,
                                          uint8_t* scratch);

}  // namespace onnxruntime::contrib::cuda
