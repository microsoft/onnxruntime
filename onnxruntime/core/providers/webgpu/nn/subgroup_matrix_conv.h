// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <cstdint>
#include <memory>
#include <string_view>
#include <vector>

#include <gsl/span>

#include "core/framework/tensor.h"
#include "core/framework/tensor_shape.h"
#include "core/providers/webgpu/compute_context.h"
#include "core/providers/webgpu/math/subgroup_matrix_config.h"
#include "core/providers/webgpu/math/subgroup_matrix_tiling.h"
#include "core/providers/webgpu/nn/conv.h"
#include "core/providers/webgpu/nn/fuse_utils.h"
#include "core/providers/webgpu/program.h"
#include "core/providers/webgpu/shader_helper.h"

namespace onnxruntime {
namespace webgpu {

// Implicit-GEMM channels-last Conv via subgroupMatrixMultiplyAccumulate.
// sg_mat_count_m/n: subgroup matrices per subgroup along M/N. split_k:
// subgroups cooperatively reducing K. tile_k > 0 selects the staged mode: a
// sg_grid_m x sg_grid_n grid of subgroups shares tile_k deep A and B slices
// through workgroup memory.
class SubgroupMatrixConvProgram final : public Program<SubgroupMatrixConvProgram> {
 public:
  SubgroupMatrixConvProgram(bool has_bias, SubgroupMatrixConfig config,
                            uint32_t sg_mat_count_m, uint32_t sg_mat_count_n, uint32_t split_k,
                            uint32_t vec_size, bool b_is_hwio, uint32_t sg_grid_m, uint32_t sg_grid_n,
                            uint32_t tile_k, const Activation& activation)
      : Program{"SubgroupMatrixConv"},
        has_bias_(has_bias),
        config_(config),
        sg_mat_count_m_(sg_mat_count_m),
        sg_mat_count_n_(sg_mat_count_n),
        split_k_(split_k),
        vec_size_(vec_size),
        b_is_hwio_(b_is_hwio),
        sg_grid_m_(sg_grid_m),
        sg_grid_n_(sg_grid_n),
        tile_k_(tile_k),
        activation_(activation) {}

  Status GenerateShaderCode(ShaderHelper& sh) const override;

  WEBGPU_PROGRAM_DEFINE_UNIFORM_VARIABLES({"M", ProgramUniformVariableDataType::Uint32},
                                          {"N", ProgramUniformVariableDataType::Uint32},
                                          {"N_b", ProgramUniformVariableDataType::Uint32},
                                          {"K", ProgramUniformVariableDataType::Uint32},
                                          {"num_n_tile", ProgramUniformVariableDataType::Uint32},
                                          {"batch", ProgramUniformVariableDataType::Uint32},
                                          {"input_h", ProgramUniformVariableDataType::Uint32},
                                          {"input_w", ProgramUniformVariableDataType::Uint32},
                                          {"cin", ProgramUniformVariableDataType::Uint32},
                                          {"kernel_h", ProgramUniformVariableDataType::Uint32},
                                          {"kernel_w", ProgramUniformVariableDataType::Uint32},
                                          {"output_w", ProgramUniformVariableDataType::Uint32},
                                          {"dilations", ProgramUniformVariableDataType::Uint32},
                                          {"pads", ProgramUniformVariableDataType::Uint32},
                                          {"strides", ProgramUniformVariableDataType::Uint32},
                                          // Activation uniforms must remain last because definitions and values
                                          // are matched by index (see AppendActivationUniformsData).
                                          WEBGPU_PROGRAM_ACTIVATION_UNIFORM_VARIABLES);

 private:
  const bool has_bias_;
  const SubgroupMatrixConfig config_;
  const uint32_t sg_mat_count_m_;
  const uint32_t sg_mat_count_n_;
  const uint32_t split_k_;
  const uint32_t vec_size_;
  // Whether input_b is HWIO rather than OHWI.
  const bool b_is_hwio_;
  const uint32_t sg_grid_m_;
  const uint32_t sg_grid_n_;
  const uint32_t tile_k_;
  const Activation activation_;
};

// Whether the staged shader (tile_k > 0) can run `tiling` within `limits`: the
// template's fixed 8x16x16 / 32-lane shape, and its workgroup size and shared
// memory (scratch sized for an HWIO or OHWI weight slice) within the device limits.
// Compute() falls back to the direct tiling when this is false. Exposed for tests.
bool IsConvStagedTilingSupported(const wgpu::Limits& limits, const SubgroupMatrixTiling& tiling, bool b_is_hwio);

// Adapter capability facts used by subgroup-matrix Conv eligibility. `vendor` is
// diagnostic only: any adapter reporting an 8x16x16 or 16x16x16 F16 config with a
// usable subgroup size qualifies, mirroring the MatMul/Gemm subgroup-matrix paths.
struct SubgroupMatrixConvCapabilities {
  std::string_view vendor;
  uint32_t subgroup_min_size = 0;
  uint32_t subgroup_max_size = 0;
  bool has_subgroup_matrix_feature = false;
  bool has_subgroup_size_control = false;
  gsl::span<const wgpu::SubgroupMatrixConfig> configs;
};

bool HasSubgroupMatrixConvSupport(const SubgroupMatrixConvCapabilities& capabilities);

// Eligibility: fp16, channels-last, group == 1, a 4D non-1x1 kernel, a device
// reporting an 8x16x16 or 16x16x16 F16 subgroup-matrix config, and K = kernel_h *
// kernel_w * Cin a multiple of 16, N = Cout >= 16. Callers fall back to the default
// conv paths when this returns false.
bool CanApplySubgroupMatrixConv(ComputeContextBase& context,
                                bool is_channels_last,
                                const TensorShape& kernel_shape,
                                uint32_t group,
                                MLDataType data_type);

// Capability-gated generic direct-mode tiling for vendors without a tuned policy:
// tile_m = config.M, largest tile_n in {16,32,64} fitting Cout (capped to the
// aligned N), and the largest split-K in {1,2,4,8} with >=2 K blocks per split and
// workgroup storage and invocation limits within `limits`. Returns false when K==0,
// K % config.K != 0, Cout < config.N, or even split_k=1 does not fit the device
// limits.
bool SelectGenericSubgroupMatrixConvTiling(const wgpu::Limits& limits,
                                           const SubgroupMatrixConfig& config,
                                           uint32_t N, uint32_t K,
                                           SubgroupMatrixTiling& tiling);

// Nullptr when the device reports no supported subgroup-matrix config; callers
// fall back to the normal Conv paths. Intel uses its tuned tiling policy; other
// vendors exposing an 8x16x16 or 16x16x16 F16 config use a generic heuristic tiling.
template <bool is_channels_last, bool is_fused>
std::unique_ptr<typename Conv<is_channels_last, is_fused>::ConvOptImpl> CreateSubgroupMatrixConvImpl(
    const Conv<is_channels_last, is_fused>& parent,
    const ComputeContextBase& context);

}  // namespace webgpu
}  // namespace onnxruntime
