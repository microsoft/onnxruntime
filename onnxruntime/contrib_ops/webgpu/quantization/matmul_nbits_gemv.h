// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <cstdint>

#include "core/providers/webgpu/compute_context.h"

namespace onnxruntime::contrib::webgpu {

// Small-M (GEMV-shaped) int4 block-32 MatMulNBits for f32 or f16 activations.
// Covers decode-step projections of up to 3 flattened rows (batches flatten
// in; M = 4 stays on WideTile, and single-scale weights are excluded at the
// call site) at any N and K. Dispatched AFTER the SmallMSimt, subgroup-matrix
// and DP4A paths so shapes they claim keep their tuned kernels;
// ApplyMatMulNBits calls it just before the generic tile kernel to catch the
// small-M shapes those paths leave behind.
bool CanApplyMatMulNBitsGEMV(const Tensor* a, uint32_t N, uint32_t K,
                             uint32_t block_size, int64_t nbits,
                             bool has_weight_idx_indirect, uint32_t override_M,
                             const onnxruntime::webgpu::ComputeContext& context);

Status ApplyMatMulNBitsGEMV(const Tensor* a, const Tensor* b, const Tensor* scales,
                            const Tensor* zero_points, const Tensor* bias,
                            uint32_t N, uint32_t K, uint32_t weight_index,
                            onnxruntime::webgpu::ComputeContext& context, Tensor* y);

}  // namespace onnxruntime::contrib::webgpu
