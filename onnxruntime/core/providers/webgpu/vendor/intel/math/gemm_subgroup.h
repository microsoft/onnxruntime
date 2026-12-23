// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include "core/providers/webgpu/shader_helper.h"
#include "core/providers/webgpu/vendor/intel/math/gemm_subgroup_utils.h"

namespace onnxruntime {
namespace webgpu {
namespace intel {

const uint32_t kSubgroupLogicalWorkGroupSizeX = 32;
const uint32_t kSubgroupLogicalWorkGroupSizeY = 8;
const uint32_t kSubgroupLogicalWorkGroupSizeZ = 1;

// `packed_can_split_k` is whether the packed Gemm can run Split-K for this data type. Where it cannot, Split-K is not
// a fallback and the subgroup kernel stays the choice.
bool CanApplySubgroup(ComputeContext& context, int64_t M, int64_t N, int64_t K, bool transA = false,
                      bool transB = false, bool packed_can_split_k = true);

int64_t ElementsPerThreadY(ComputeContext& context, uint32_t M);

// Named scalar accumulators instead of an array avoid a codegen regression measured on Xe2-LPG for non-vec4 FP32
// products with eight rows per invocation. Shared by Gemm and MatMul so that they select the same shader.
bool UseSeparateAccumulators(std::string_view architecture, bool use_subgroup16_kernel, bool is_float, bool is_vec4,
                             bool a_vec4, int64_t elements_per_thread_y);

Status MakeMatMulSubgroupSource(ShaderHelper& shader,
                                const InlinedVector<int64_t>& elements_per_thread,
                                const ShaderIndicesHelper* batch_dims,
                                bool is_vec4,
                                bool a_vec4,
                                bool b_is_fp16,
                                bool use_f32_accumulation,
                                bool transpose_a = false,
                                bool transpose_b = false,
                                float alpha = 1.0f,
                                bool need_handle_matmul = true,
                                bool use_separate_accumulators = false);

}  // namespace intel
}  // namespace webgpu
}  // namespace onnxruntime
