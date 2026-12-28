// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <optional>

#include "core/providers/webgpu/compute_context.h"
#include "core/providers/webgpu/math/subgroup_matrix_config.h"

namespace onnxruntime {
namespace contrib {
namespace webgpu {

using namespace onnxruntime::webgpu;

// MatMulNBits with int8 subgroup matrices for weights with one scale per column: a single block of at least K
// elements per column, such as K padded up to a power of two for CPU EP compatibility. A is quantized to int8 per row
// and the products are accumulated in int32. The kernel reads a single weight of shape b_shape, so it supports
// neither stacked weights nor QLoRA.
bool CanApplySubgroupMatrixInt8MatMulNBits(onnxruntime::webgpu::ComputeContext& context,
                                           uint64_t accuracy_level,
                                           uint32_t block_size,
                                           uint32_t batch_count,
                                           uint32_t M,
                                           uint32_t N,
                                           uint32_t K,
                                           uint32_t nbits,
                                           bool is_fp16,
                                           const TensorShape& b_shape,
                                           std::optional<SubgroupMatrixConfig>& config);

// config must come from CanApplySubgroupMatrixInt8MatMulNBits.
Status ApplySubgroupMatrixInt8MatMulNBits(const Tensor* a, const Tensor* b, const Tensor* scales,
                                          const Tensor* zero_points, const Tensor* bias,
                                          uint32_t M,
                                          uint32_t N,
                                          uint32_t K,
                                          uint32_t block_size,
                                          uint32_t nbits,
                                          uint32_t zero_blocks_per_col,
                                          const SubgroupMatrixConfig& config,
                                          onnxruntime::webgpu::ComputeContext& context,
                                          Tensor* y);

}  // namespace webgpu
}  // namespace contrib
}  // namespace onnxruntime
