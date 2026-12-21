// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <cstdint>
#include <optional>

#include "core/providers/webgpu/webgpu_kernel.h"
#include "core/providers/webgpu/shader_helper.h"
#include "core/providers/webgpu/program.h"
#include "core/providers/webgpu/nn/fuse_utils.h"

namespace onnxruntime {
namespace webgpu {
namespace intel {

// TODO: Move this common subgroup implementation out of vendor/intel. Keep only
// Intel-specific automatic-selection thresholds and tuning under the vendor directory.
class MatMulSubgroupProgram final : public Program<MatMulSubgroupProgram> {
 public:
  MatMulSubgroupProgram(const Activation& activation,
                        bool bias,
                        bool is_vec4,
                        bool a_vec4,
                        bool b_is_fp16,
                        bool use_f32_accumulation,
                        bool is_channels_last,
                        bool use_subgroup16_kernel,
                        bool use_separate_accumulators,
                        const gsl::span<int64_t>& elements_per_thread)
      : Program{"MatMulSubgroup"},
        activation_(activation),
        has_bias_{bias},
        is_vec4_{is_vec4},
        a_vec4_{a_vec4},
        b_is_fp16_{b_is_fp16},
        use_f32_accumulation_{use_f32_accumulation},
        is_channels_last_{is_channels_last},
        use_subgroup16_kernel_{use_subgroup16_kernel},
        use_separate_accumulators_{use_separate_accumulators},
        elements_per_thread_(elements_per_thread.begin(), elements_per_thread.end()) {}

  Status GenerateShaderCode(ShaderHelper& sh) const override;
  WEBGPU_PROGRAM_DEFINE_UNIFORM_VARIABLES({"dim_a_outer", ProgramUniformVariableDataType::Uint32},
                                          {"dim_b_outer", ProgramUniformVariableDataType::Uint32},
                                          {"dim_inner", ProgramUniformVariableDataType::Uint32},
                                          {"logical_dispatch_x", ProgramUniformVariableDataType::Uint32},
                                          {"logical_dispatch_y", ProgramUniformVariableDataType::Uint32},
                                          {"logical_dispatch_z", ProgramUniformVariableDataType::Uint32},
                                          WEBGPU_PROGRAM_ACTIVATION_UNIFORM_VARIABLES);

 private:
  const Activation activation_;
  const bool has_bias_;
  const bool is_vec4_;
  const bool a_vec4_;
  const bool b_is_fp16_;
  const bool use_f32_accumulation_;
  const bool is_channels_last_;
  const bool use_subgroup16_kernel_;
  const bool use_separate_accumulators_;
  const InlinedVector<int64_t> elements_per_thread_;
};

std::optional<uint32_t> SelectMatMulSubgroupSize(const ComputeContext& context);

Status ApplyMatMulSubgroup(ComputeContext& context,
                           const Activation& activation,
                           const std::vector<const Tensor*>& inputs,
                           Tensor* output,
                           bool is_channels_last,
                           uint32_t subgroup_size);

}  // namespace intel
}  // namespace webgpu
}  // namespace onnxruntime
