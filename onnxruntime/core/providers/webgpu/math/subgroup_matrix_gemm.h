// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <memory>

#include "core/providers/webgpu/math/gemm.h"
#include "core/providers/webgpu/math/subgroup_matrix_config.h"
#include "core/providers/webgpu/program.h"
#include "core/providers/webgpu/shader_helper.h"

namespace onnxruntime {
namespace webgpu {

// Creates a GemmOptImpl that runs the subgroup-matrix kernel on devices whose
// vendor policy supports it. The per-problem output tiling comes from a
// vendor-specific selector chosen internally from the device context (the same
// selector used by the subgroup-matrix MatMul). Returns nullptr when no vendor
// policy applies, so the caller falls back to the default Gemm path.
std::unique_ptr<Gemm::GemmOptImpl> CreateSubgroupMatrixGemmImpl(
    const Gemm& parent, const ComputeContextBase& context);

// Computes Y = alpha * op(A) @ op(B) + beta * C using subgroupMatrixMultiplyAccumulate.
// config selects the device-supported subgroup-matrix configuration; sg_mat_count_m/n select how
// many subgroup matrices the tile spans along M/N; split_k is the number of subgroups that
// cooperatively reduce the K dimension. trans_a / trans_b select the A / B load
// majorness; has_c enables the beta * C epilogue (C broadcast to [M, N] via the
// c_stride_m / c_stride_n uniforms). When tile_k > 0 the workgroup is a
// sg_grid_m x sg_grid_n grid of subgroups that stage tile_k deep slices of A and
// B in shared memory (vec4 global loads) and split_k must be 1; otherwise every
// subgroup loads its operands directly from global memory.
class SubgroupMatrixGemmProgram final : public Program<SubgroupMatrixGemmProgram> {
 public:
  SubgroupMatrixGemmProgram(bool has_c, bool trans_a, bool trans_b, SubgroupMatrixConfig config,
                            uint32_t sg_mat_count_m, uint32_t sg_mat_count_n, uint32_t split_k,
                            uint32_t sg_grid_m = 1, uint32_t sg_grid_n = 1, uint32_t tile_k = 0)
      : Program{"SubgroupMatrixGemm"},
        has_c_(has_c),
        trans_a_(trans_a),
        trans_b_(trans_b),
        config_(config),
        sg_mat_count_m_(sg_mat_count_m),
        sg_mat_count_n_(sg_mat_count_n),
        split_k_(split_k),
        sg_grid_m_(sg_grid_m),
        sg_grid_n_(sg_grid_n),
        tile_k_(tile_k) {}
  Status GenerateShaderCode(ShaderHelper& sh) const override;
  WEBGPU_PROGRAM_DEFINE_UNIFORM_VARIABLES({"M", ProgramUniformVariableDataType::Uint32},
                                          {"N", ProgramUniformVariableDataType::Uint32},
                                          {"K", ProgramUniformVariableDataType::Uint32},
                                          {"alpha", ProgramUniformVariableDataType::Float32},
                                          {"beta", ProgramUniformVariableDataType::Float32},
                                          {"c_stride_m", ProgramUniformVariableDataType::Uint32},
                                          {"c_stride_n", ProgramUniformVariableDataType::Uint32});

 private:
  const bool has_c_;
  const bool trans_a_;
  const bool trans_b_;
  const SubgroupMatrixConfig config_;
  const uint32_t sg_mat_count_m_;
  const uint32_t sg_mat_count_n_;
  const uint32_t split_k_;
  const uint32_t sg_grid_m_;
  const uint32_t sg_grid_n_;
  const uint32_t tile_k_;
};

}  // namespace webgpu
}  // namespace onnxruntime
