// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "contrib_ops/webgpu/quantization/subgroup_matrix_matmul_nbits.h"

#include <algorithm>
#include "contrib_ops/webgpu/quantization/matmul_nbits_common.h"
#include "contrib_ops/webgpu/quantization/matmul_nbits_qlora.h"
#include "core/providers/webgpu/math/subgroup_matrix_config.h"
#include "core/providers/webgpu/webgpu_utils.h"

namespace onnxruntime {
namespace contrib {
namespace webgpu {

using onnxruntime::webgpu::SelectSubgroupMatrixConfig;
using onnxruntime::webgpu::SubgroupMatrixConfig;

// This program optimizes the layout of input matrix A(MxK) for SubgroupMatrixLoad, so that all elements of each
// subgroup matrix(mxk) are arranged continuously in memory.
// Take "M = 4, K = 4, m = 2, k = 2" as an example, the input matrix A is arranged in row-major order as follows:
// d00, d01, | d02, d03,
// d10, d11, | d12, d13,
// ---------------------
// d20, d21, | d22, d23,
// d30, d31, | d32, d33,
//
// The prepack program rearranges the input matrix A to be in the following order:
// d00, d01,
// d10, d11,
// ---------
// d02, d03,
// d12, d13,
// ---------
// d20, d21,
// d30, d31,
// ---------
// d22, d23,
// d32, d33,
class PrepackProgram final : public Program<PrepackProgram> {
 public:
  PrepackProgram(uint32_t m, uint32_t k) : Program{"SubgroupMatrixMatMulLayout"},
                                           m_(m),
                                           k_(k) {}
  Status GenerateShaderCode(ShaderHelper& sh) const override;
  WEBGPU_PROGRAM_DEFINE_UNIFORM_VARIABLES(
      {"M", ProgramUniformVariableDataType::Uint32},
      {"K", ProgramUniformVariableDataType::Uint32});

 private:
  uint32_t m_;
  uint32_t k_;
};

Status PrepackProgram::GenerateShaderCode(ShaderHelper& shader) const {
  const auto& input_a = shader.AddInput("input_a", ShaderUsage::UseUniform);
  const auto& output_a = shader.AddOutput("output_a", ShaderUsage::UseUniform);
  return WGSL_TEMPLATE_APPLY(shader, "quantization/subgroup_matrix_matmul_nbits_prepack.wgsl.template",
                             WGSL_TEMPLATE_PARAMETER(sg_mat_k, k_),
                             WGSL_TEMPLATE_PARAMETER(sg_mat_m, m_),
                             WGSL_TEMPLATE_VARIABLE(input_a, input_a),
                             WGSL_TEMPLATE_VARIABLE(output_a, output_a));
}

Status GenerateShaderCode16x16x16(ShaderHelper& shader,
                                  const ShaderVariableHelper& a,
                                  const ShaderVariableHelper& b,
                                  const ShaderVariableHelper& scales_b,
                                  const ShaderVariableHelper& output,
                                  const ShaderVariableHelper* zero_points,
                                  const ShaderVariableHelper* bias,
                                  const ShaderVariableHelper* weight_index_indirect,
                                  uint32_t nbits, const SubgroupMatrixConfig& config, uint32_t tile_size_m,
                                  uint32_t tile_size_n, uint32_t tile_size_k, bool has_zero_points, bool has_bias,
                                  bool has_weight_idx, bool has_weight_idx_indirect, bool has_qlora_up,
                                  const ShaderVariableHelper* lora_t) {
  // Use the configurable tiled shader for the 16x16x16 configs.
  return WGSL_TEMPLATE_APPLY(shader, "quantization/subgroup_matrix_matmul_nbits_16x16x16_128.wgsl.template",
                             WGSL_TEMPLATE_PARAMETER(has_bias, has_bias),
                             WGSL_TEMPLATE_PARAMETER(has_qlora_up, has_qlora_up),
                             WGSL_TEMPLATE_PARAMETER(has_weight_idx, has_weight_idx),
                             WGSL_TEMPLATE_PARAMETER(has_weight_idx_indirect, has_weight_idx_indirect),
                             WGSL_TEMPLATE_PARAMETER(has_zero_points, has_zero_points),
                             WGSL_TEMPLATE_PARAMETER(n_bits, nbits),
                             WGSL_TEMPLATE_PARAMETER(output_type_i32, false),
                             WGSL_TEMPLATE_PARAMETER(reuse_qlora_weights,
                                                     config.subgroupSize == 32 && tile_size_m == 256 && tile_size_n == 64),
                             WGSL_TEMPLATE_PARAMETER(sg_mat_k, config.K),
                             WGSL_TEMPLATE_PARAMETER(sg_mat_m, config.M),
                             WGSL_TEMPLATE_PARAMETER(sg_mat_n, config.N),
                             WGSL_TEMPLATE_PARAMETER(tile_size_k, tile_size_k),
                             WGSL_TEMPLATE_PARAMETER(tile_size_m, tile_size_m),
                             WGSL_TEMPLATE_PARAMETER(tile_size_n, tile_size_n),
                             WGSL_TEMPLATE_OPTIONAL_VARIABLE(bias, bias),
                             WGSL_TEMPLATE_VARIABLE(input_a, a),
                             WGSL_TEMPLATE_VARIABLE(input_b, b),
                             WGSL_TEMPLATE_OPTIONAL_VARIABLE(lora_t, lora_t),
                             WGSL_TEMPLATE_VARIABLE(output, output),
                             WGSL_TEMPLATE_VARIABLE(scales_b, scales_b),
                             WGSL_TEMPLATE_OPTIONAL_VARIABLE(weight_index_indirect, weight_index_indirect),
                             WGSL_TEMPLATE_OPTIONAL_VARIABLE(zero_points, zero_points));
}

Status GenerateShaderCode8x16x16(ShaderHelper& shader,
                                 const ShaderVariableHelper& a,
                                 const ShaderVariableHelper& b,
                                 const ShaderVariableHelper& scales_b,
                                 const ShaderVariableHelper& output,
                                 const ShaderVariableHelper* zero_points,
                                 const ShaderVariableHelper* bias,
                                 const ShaderVariableHelper* weight_index_indirect,
                                 const ShaderVariableHelper* tail_output,
                                 uint32_t nbits, const SubgroupMatrixConfig& config, bool has_zero_points, bool has_bias,
                                 bool has_weight_idx, bool has_weight_idx_indirect, bool has_qlora_up,
                                 uint32_t tile_m, uint32_t tile_n, uint32_t tile_k, bool has_tail_buffer,
                                 const ShaderVariableHelper* lora_t) {
  return WGSL_TEMPLATE_APPLY(shader, "quantization/subgroup_matrix_matmul_nbits_8x16x16.wgsl.template",
                             WGSL_TEMPLATE_PARAMETER(acc_f32, config.resultComponentType == wgpu::SubgroupMatrixComponentType::F32),
                             WGSL_TEMPLATE_PARAMETER(has_bias, has_bias),
                             WGSL_TEMPLATE_PARAMETER(has_qlora_up, has_qlora_up),
                             WGSL_TEMPLATE_PARAMETER(has_tail_buffer, has_tail_buffer),
                             WGSL_TEMPLATE_PARAMETER(has_weight_idx, has_weight_idx),
                             WGSL_TEMPLATE_PARAMETER(has_weight_idx_indirect, has_weight_idx_indirect),
                             WGSL_TEMPLATE_PARAMETER(has_zero_points, has_zero_points),
                             WGSL_TEMPLATE_PARAMETER(n_bits, nbits),
                             WGSL_TEMPLATE_PARAMETER(output_type_i32, false),
                             WGSL_TEMPLATE_PARAMETER(sg_mat_k, config.K),
                             WGSL_TEMPLATE_PARAMETER(sg_mat_m, config.M),
                             WGSL_TEMPLATE_PARAMETER(sg_mat_n, config.N),
                             WGSL_TEMPLATE_PARAMETER(tile_k, tile_k),
                             WGSL_TEMPLATE_PARAMETER(tile_m, tile_m),
                             WGSL_TEMPLATE_PARAMETER(tile_n, tile_n),
                             WGSL_TEMPLATE_OPTIONAL_VARIABLE(bias, bias),
                             WGSL_TEMPLATE_VARIABLE(input_a, a),
                             WGSL_TEMPLATE_VARIABLE(input_b, b),
                             WGSL_TEMPLATE_OPTIONAL_VARIABLE(lora_t, lora_t),
                             WGSL_TEMPLATE_VARIABLE(output, output),
                             WGSL_TEMPLATE_VARIABLE(scales_b, scales_b),
                             WGSL_TEMPLATE_OPTIONAL_VARIABLE(tail_output, tail_output),
                             WGSL_TEMPLATE_OPTIONAL_VARIABLE(weight_index_indirect, weight_index_indirect),
                             WGSL_TEMPLATE_OPTIONAL_VARIABLE(zero_points, zero_points));
}

Status GenerateShaderCode8x8x8(ShaderHelper& shader, const ShaderVariableHelper& a, const ShaderVariableHelper& b,
                               const ShaderVariableHelper& scales_b,
                               const ShaderVariableHelper& output, const ShaderVariableHelper* zero_points,
                               const ShaderVariableHelper* bias,
                               const ShaderVariableHelper* weight_index_indirect,
                               uint32_t nbits, bool has_zero_points, bool has_bias,
                               bool has_weight_idx, bool has_weight_idx_indirect, bool has_qlora_up,
                               bool split_k, const ShaderVariableHelper* lora_t) {
  return WGSL_TEMPLATE_APPLY(shader, "quantization/subgroup_matrix_matmul_nbits_8x8x8.wgsl.template",
                             WGSL_TEMPLATE_PARAMETER(down_projection_count, 1),
                             WGSL_TEMPLATE_PARAMETER(has_bias, has_bias),
                             WGSL_TEMPLATE_PARAMETER(has_qlora_up, has_qlora_up),
                             WGSL_TEMPLATE_PARAMETER(has_weight_idx, has_weight_idx),
                             WGSL_TEMPLATE_PARAMETER(has_weight_idx_indirect, has_weight_idx_indirect),
                             WGSL_TEMPLATE_PARAMETER(has_zero_points, has_zero_points),
                             WGSL_TEMPLATE_PARAMETER(n_bits, nbits),
                             WGSL_TEMPLATE_PARAMETER(output_type_i32, false),
                             WGSL_TEMPLATE_PARAMETER(split_k, split_k),
                             WGSL_TEMPLATE_VARIABLE(a, a),
                             WGSL_TEMPLATE_VARIABLE(b, b),
                             WGSL_TEMPLATE_OPTIONAL_VARIABLE(b1, nullptr),
                             WGSL_TEMPLATE_OPTIONAL_VARIABLE(b2, nullptr),
                             WGSL_TEMPLATE_OPTIONAL_VARIABLE(bias, bias),
                             WGSL_TEMPLATE_OPTIONAL_VARIABLE(lora_t, lora_t),
                             WGSL_TEMPLATE_VARIABLE(output, output),
                             WGSL_TEMPLATE_OPTIONAL_VARIABLE(output1, nullptr),
                             WGSL_TEMPLATE_OPTIONAL_VARIABLE(output2, nullptr),
                             WGSL_TEMPLATE_VARIABLE(scales_b, scales_b),
                             WGSL_TEMPLATE_OPTIONAL_VARIABLE(scales_b1, nullptr),
                             WGSL_TEMPLATE_OPTIONAL_VARIABLE(scales_b2, nullptr),
                             WGSL_TEMPLATE_OPTIONAL_VARIABLE(weight_index_indirect, weight_index_indirect),
                             WGSL_TEMPLATE_OPTIONAL_VARIABLE(zero_points, zero_points));
}

Status SubgroupMatrixMatMulNBitsProgram::GenerateShaderCode(ShaderHelper& shader) const {
  const auto& a = shader.AddInput("input_a", ShaderUsage::UseUniform | ShaderUsage::UseIndicesTypeAlias |
                                                 ShaderUsage::UseValueTypeAlias | ShaderUsage::UseElementTypeAlias);
  const auto& b = shader.AddInput("input_b", ShaderUsage::UseUniform);
  const auto& scales_b = shader.AddInput("scales_b", ShaderUsage::UseUniform);
  const ShaderVariableHelper* zero_points = nullptr;
  if (has_zero_points_) {
    zero_points = &shader.AddInput("zero_points", ShaderUsage::UseUniform);
  }
  const ShaderVariableHelper* bias = nullptr;
  if (has_bias_) {
    bias = &shader.AddInput("bias", ShaderUsage::UseUniform);
  }
  const ShaderVariableHelper* weight_index_indirect = nullptr;
  if (has_weight_idx_indirect_) {
    weight_index_indirect = &shader.AddInput("weight_index_indirect", ShaderUsage::UseUniform);
  }
  const ShaderVariableHelper* lora_t = nullptr;
  if (has_qlora_up_) {
    lora_t = &shader.AddInput("lora_t", ShaderUsage::UseElementTypeAlias);
    const auto& lora_b = shader.AddInput("lora_b", ShaderUsage::UseElementTypeAlias);
    const auto& lora_b_scales = shader.AddInput("lora_b_scales");
    ORT_RETURN_IF_ERROR(GenerateQLoRAUp(shader, *lora_t, lora_b, lora_b_scales, false));
  }
  const auto& output = shader.AddOutput("output", ShaderUsage::UseUniform | ShaderUsage::UseElementTypeAlias);
  const ShaderVariableHelper* tail_output = nullptr;
  if (has_tail_buffer_) {
    tail_output = &shader.AddOutput("tail_output", ShaderUsage::None);
  }

  if (config_.Is(8, 8, 8)) {
    ORT_ENFORCE(config_.resultComponentType == wgpu::SubgroupMatrixComponentType::F32);
    return GenerateShaderCode8x8x8(shader, a, b, scales_b, output, zero_points, bias, weight_index_indirect, nbits_,
                                   has_zero_points_, has_bias_,
                                   has_weight_idx_, has_weight_idx_indirect_, has_qlora_up_, split_k_, lora_t);
  } else if (config_.Is(8, 16, 16)) {
    return GenerateShaderCode8x16x16(shader, a, b, scales_b, output, zero_points, bias, weight_index_indirect,
                                     tail_output, nbits_, config_, has_zero_points_, has_bias_,
                                     has_weight_idx_, has_weight_idx_indirect_, has_qlora_up_, tile_m_, tile_n_,
                                     tile_k_, has_tail_buffer_, lora_t);
  } else if (config_.Is(16, 16, 16)) {
    return GenerateShaderCode16x16x16(shader, a, b, scales_b, output, zero_points, bias, weight_index_indirect, nbits_,
                                      config_, tile_m_, tile_n_, tile_k_,
                                      has_zero_points_, has_bias_, has_weight_idx_,
                                      has_weight_idx_indirect_, has_qlora_up_, lora_t);
  } else {
    return Status(onnxruntime::common::ONNXRUNTIME, onnxruntime::common::NOT_IMPLEMENTED,
                  "Unsupported subgroup matrix config dimensions.");
  }
}

// Crops the valid rows out of the padded tail-tile buffer written by the
// SubgroupMatrixMatMulNBitsProgram's no-bias edge-tile fast path (see
// `has_tail_buffer` in subgroup_matrix_matmul_nbits_8x16x16.wgsl.template) and
// copies them into the real output tensor at the tail tile's row offset.
class SubgroupMatrixMatMulNBitsTailCopyProgram final : public Program<SubgroupMatrixMatMulNBitsTailCopyProgram> {
 public:
  SubgroupMatrixMatMulNBitsTailCopyProgram() : Program{"SubgroupMatrixMatMulNBitsTailCopy"} {}
  Status GenerateShaderCode(ShaderHelper& shader) const override {
    const auto& tail_input = shader.AddInput("tail_input", ShaderUsage::UseValueTypeAlias);
    const auto& output = shader.AddOutput("output", ShaderUsage::UseValueTypeAlias);
    return WGSL_TEMPLATE_APPLY(shader, "quantization/subgroup_matrix_matmul_nbits_tail_copy.wgsl.template",
                               WGSL_TEMPLATE_VARIABLE(output, output),
                               WGSL_TEMPLATE_VARIABLE(tail_input, tail_input));
  }
  WEBGPU_PROGRAM_DEFINE_UNIFORM_VARIABLES(
      {"output_size", ProgramUniformVariableDataType::Uint32},
      {"output_offset", ProgramUniformVariableDataType::Uint32});
};

class SubgroupMatrixMatMulNBitsSplitKReduceProgram final
    : public Program<SubgroupMatrixMatMulNBitsSplitKReduceProgram> {
 public:
  SubgroupMatrixMatMulNBitsSplitKReduceProgram() : Program{"SubgroupMatrixMatMulNBitsSplitKReduce"} {}
  Status GenerateShaderCode(ShaderHelper& shader) const override {
    const auto& partials = shader.AddInput("partials", ShaderUsage::UseUniform);
    const auto& output = shader.AddOutput("output", ShaderUsage::UseUniform | ShaderUsage::UseElementTypeAlias);
    return WGSL_TEMPLATE_APPLY(shader, "quantization/subgroup_matrix_matmul_nbits_split_k_reduce.wgsl.template",
                               WGSL_TEMPLATE_VARIABLE(output, output),
                               WGSL_TEMPLATE_VARIABLE(partials, partials));
  }
  WEBGPU_PROGRAM_DEFINE_UNIFORM_VARIABLES({"size", ProgramUniformVariableDataType::Uint32});
};

class SubgroupMatrixQLoRADown16x16Program final : public Program<SubgroupMatrixQLoRADown16x16Program> {
 public:
  SubgroupMatrixQLoRADown16x16Program() : Program{"SubgroupMatrixQLoRADown16x16"} {}
  Status GenerateShaderCode(ShaderHelper& shader) const override {
    const auto& input_a = shader.AddInput("input_a", ShaderUsage::None);
    const auto& weights = shader.AddInput("weights", ShaderUsage::None);
    const auto& scales = shader.AddInput("scales", ShaderUsage::None);
    const auto& partials = shader.AddOutput("partials", ShaderUsage::None);
    return WGSL_TEMPLATE_APPLY(shader, "quantization/subgroup_matrix_qlora_down_16x16x16.wgsl.template",
                               WGSL_TEMPLATE_VARIABLE(input_a, input_a),
                               WGSL_TEMPLATE_VARIABLE(partials, partials),
                               WGSL_TEMPLATE_VARIABLE(scales, scales),
                               WGSL_TEMPLATE_VARIABLE(weights, weights));
  }
  WEBGPU_PROGRAM_DEFINE_UNIFORM_VARIABLES(
      {"M", ProgramUniformVariableDataType::Uint32},
      {"K", ProgramUniformVariableDataType::Uint32},
      {"split_size", ProgramUniformVariableDataType::Uint32});
};

class SubgroupMatrixMatMulNBitsBatchedDownProgram final
    : public Program<SubgroupMatrixMatMulNBitsBatchedDownProgram> {
 public:
  explicit SubgroupMatrixMatMulNBitsBatchedDownProgram(uint32_t count)
      : Program{"SubgroupMatrixMatMulNBitsBatchedDown"}, count_{count} {}
  Status GenerateShaderCode(ShaderHelper& shader) const override {
    const auto& a = shader.AddInput("input_a", ShaderUsage::UseUniform | ShaderUsage::UseElementTypeAlias);
    const auto& b = shader.AddInput("input_b", ShaderUsage::UseUniform);
    const auto& scales_b = shader.AddInput("scales_b", ShaderUsage::UseUniform);
    const auto& b1 = shader.AddInput("input_b1", ShaderUsage::UseUniform);
    const auto& scales_b1 = shader.AddInput("scales_b1", ShaderUsage::UseUniform);
    const auto& b2 = count_ == 3 ? shader.AddInput("input_b2", ShaderUsage::UseUniform) : b1;
    const auto& scales_b2 = count_ == 3 ? shader.AddInput("scales_b2", ShaderUsage::UseUniform) : scales_b1;
    const auto& output = shader.AddOutput("output", ShaderUsage::UseUniform | ShaderUsage::UseElementTypeAlias);
    const auto& output1 = shader.AddOutput("output1", ShaderUsage::UseUniform);
    const auto& output2 = count_ == 3 ? shader.AddOutput("output2", ShaderUsage::UseUniform) : output1;
    return WGSL_TEMPLATE_APPLY(shader, "quantization/subgroup_matrix_matmul_nbits_8x8x8.wgsl.template",
                               WGSL_TEMPLATE_PARAMETER(down_projection_count, count_),
                               WGSL_TEMPLATE_PARAMETER(has_bias, false),
                               WGSL_TEMPLATE_PARAMETER(has_qlora_up, false),
                               WGSL_TEMPLATE_PARAMETER(has_weight_idx, false),
                               WGSL_TEMPLATE_PARAMETER(has_weight_idx_indirect, false),
                               WGSL_TEMPLATE_PARAMETER(has_zero_points, false),
                               WGSL_TEMPLATE_PARAMETER(n_bits, 8),
                               WGSL_TEMPLATE_PARAMETER(output_type_i32, false),
                               WGSL_TEMPLATE_PARAMETER(split_k, false),
                               WGSL_TEMPLATE_VARIABLE(a, a),
                               WGSL_TEMPLATE_VARIABLE(b, b),
                               WGSL_TEMPLATE_VARIABLE(b1, b1),
                               WGSL_TEMPLATE_VARIABLE(b2, b2),
                               WGSL_TEMPLATE_OPTIONAL_VARIABLE(bias, nullptr),
                               WGSL_TEMPLATE_OPTIONAL_VARIABLE(lora_t, nullptr),
                               WGSL_TEMPLATE_VARIABLE(output, output),
                               WGSL_TEMPLATE_VARIABLE(output1, output1),
                               WGSL_TEMPLATE_VARIABLE(output2, output2),
                               WGSL_TEMPLATE_VARIABLE(scales_b, scales_b),
                               WGSL_TEMPLATE_VARIABLE(scales_b1, scales_b1),
                               WGSL_TEMPLATE_VARIABLE(scales_b2, scales_b2),
                               WGSL_TEMPLATE_OPTIONAL_VARIABLE(weight_index_indirect, nullptr),
                               WGSL_TEMPLATE_OPTIONAL_VARIABLE(zero_points, nullptr));
  }
  WEBGPU_PROGRAM_DEFINE_UNIFORM_VARIABLES(
      {"M", ProgramUniformVariableDataType::Uint32},
      {"N", ProgramUniformVariableDataType::Uint32},
      {"K", ProgramUniformVariableDataType::Uint32},
      {"zero_blocks_per_col", ProgramUniformVariableDataType::Uint32},
      {"num_N_tile", ProgramUniformVariableDataType::Uint32},
      {"num_M_tile", ProgramUniformVariableDataType::Uint32},
      {"weight_idx", ProgramUniformVariableDataType::Uint32});

 private:
  uint32_t count_;
};

namespace {

struct MatMulNBitsTiling {
  uint32_t m;
  uint32_t n;
  uint32_t k;
  uint32_t workgroup_size;
};

MatMulNBitsTiling SelectMatMulNBitsTiling(const SubgroupMatrixConfig& config,
                                          uint32_t M, uint32_t N, uint32_t K, bool has_bias) {
  if (config.Is(8, 16, 16)) {
    if (!has_bias) {
      if (M >= 2048 && N % 256 == 0) {
        return {128, 256, 32, 512};
      }
      if (M >= 256 && N % 128 == 0) {
        return {128, 128, 32, 512};
      }
    }
    return {64, 64, 32, 256};
  }
  if (config.Is(16, 16, 16)) {
    if (config.subgroupSize == 64) {
      uint32_t tile_m;
      uint32_t tile_n;
      uint32_t tile_k;
      // A wave64 subgroup computes a 64x64 micro-tile. Small M distributes waves along N;
      // tall tiles share each dequantized B tile across row waves.
      if (M <= 64) {
        tile_m = 64;
        // Avoid a fully padded second column wave when N is exactly 64.
        tile_n = N == 64 ? 64 : 128;
        tile_k = 64;
      } else {
        // Use four waves when that does not add M padding over a two-wave tile and M is large
        // enough to amortize the larger workgroup.
        const uint32_t row_tiles_128 = M / 128 + static_cast<uint32_t>(M % 128 != 0);
        const bool use_four_waves = M > 384 && row_tiles_128 % 2 == 0;
        tile_m = use_four_waves ? 256 : 128;
        tile_n = 64;

        // Larger K blocks reduce barriers. Four-wave tiles retain enough occupancy for BK=128;
        // larger two-wave grids use BK=64, while small two-wave grids favor BK=32.
        tile_k = M < 256 ? 32 : (use_four_waves || M <= 384 ? 128 : 64);
      }
      // The K loop and cooperative-matrix loads do not mask a partial BK tile. K is guaranteed
      // to be divisible by 32, so step down until BK divides it exactly.
      if (K % tile_k != 0) {
        tile_k = tile_k == 128 && K % 64 == 0 ? 64 : 32;
      }
      return {tile_m, tile_n, tile_k, (tile_m / 64) * (tile_n / 64) * config.subgroupSize};
    }
    // Wave32: four subgroups in a 2x2 grid.
    return {128, 128, 32, 4 * config.subgroupSize};
  }
  return {32, 64, 32, 128};
}

}  // namespace

Status PrepackMatMulNBitsInput(const Tensor* a, uint32_t M, uint32_t K, uint32_t padded_M,
                               const SubgroupMatrixConfig& config, onnxruntime::webgpu::ComputeContext& context,
                               Tensor& packed) {
  PrepackProgram program{config.M, config.K};
  program.SetWorkgroupSize(config.subgroupSize);
  if (context.HasFeature(wgpu::FeatureName::SubgroupSizeControl)) {
    program.SetSubgroupSize(config.subgroupSize);
  }
  ORT_ENFORCE(K % config.K == 0 && padded_M % config.M == 0);
  program.SetDispatchGroupSize(padded_M / config.M, K / config.K, 1);
  packed = context.CreateGPUTensor(a->DataType(), TensorShape{padded_M, K});
  program.AddInputs({{a, ProgramTensorMetadataDependency::TypeAndRank, 1}})
      .AddOutputs({{&packed, ProgramTensorMetadataDependency::Rank, packed.Shape(), 1}})
      .AddUniformVariables({{M}, {K}})
      .CacheHint(config.M, config.K);
  return context.RunProgram(program);
}

Status ApplySubgroupMatrixMatMulNBits(const Tensor* a, const Tensor* b, const Tensor* scales,
                                      const Tensor* zero_points, const Tensor* bias,
                                      uint32_t M,
                                      uint32_t N,
                                      uint32_t K,
                                      uint32_t nbits,
                                      uint32_t zero_blocks_per_col,
                                      const SubgroupMatrixConfig& config,
                                      onnxruntime::webgpu::ComputeContext& context,
                                      Tensor* y,
                                      const uint32_t weight_index,
                                      const Tensor* weight_index_indirect,
                                      const Tensor* prepacked_a,
                                      const Tensor* lora_t,
                                      const Tensor* lora_b,
                                      const Tensor* lora_b_scales,
                                      uint32_t narrow_tile_m,
                                      bool split_k) {
  const bool has_zero_points = zero_points != nullptr;
  const bool has_bias = bias != nullptr;
  const bool has_weight_idx_indirect = weight_index_indirect != nullptr;
  const bool has_weight_idx = weight_index > 0 || has_weight_idx_indirect;
  const bool has_qlora_up = lora_t != nullptr;
  ORT_RETURN_IF_NOT((lora_b != nullptr) == has_qlora_up && (lora_b_scales != nullptr) == has_qlora_up,
                    "QLoRA up inputs must be provided together.");

  auto [tile_m, tile_n, tile_size_k, workgroup_size] = SelectMatMulNBitsTiling(config, M, N, K, has_bias);
  constexpr uint32_t kQLoRA64x64SharedBytes = (64u * 64u + 2u * 64u * 32u) * sizeof(MLFloat16);
  if (has_qlora_up && !has_bias && config.Is(8, 16, 16) && tile_m == 64 && tile_n == 64 &&
      M >= 128 && K % 64 == 0 &&
      context.AdapterInfo().backendType == wgpu::BackendType::D3D12 &&
      context.AdapterInfo().architecture == std::string_view{"xe-2lpg"} &&
      context.DeviceLimits().maxComputeWorkgroupStorageSize >= kQLoRA64x64SharedBytes) {
    // Dequantize two adjacent blocks per barrier on the 64x64 adapter-up tile.
    tile_size_k = 64;
  }
  constexpr uint32_t kQLoRA256x64SharedBytes =
      (4096u + 256u * 32u + 4u * 16u * 16u + 64u * (32u + 8u)) * sizeof(MLFloat16);
  if (has_qlora_up && config.Is(16, 16, 16) && config.subgroupSize == 32 &&
      context.AdapterInfo().backendType == wgpu::BackendType::D3D12 &&
      M >= 128 && M % 128 == 0 &&
      context.DeviceLimits().maxComputeWorkgroupStorageSize >= kQLoRA256x64SharedBytes) {
    // Four row waves share the dequantized base weights instead of splitting across columns.
    tile_m = 256;
    tile_n = 64;
  }
  if (has_qlora_up && config.Is(16, 16, 16) && tile_m == 256) {
    // The fused rank-32 tile needs another 16 KiB of shared memory. Cap BK so the
    // wave64 base and up projections together stay within 32 KiB.
    tile_size_k = std::min(tile_size_k, 64u);
  }
  if (narrow_tile_m != 0) {
    ORT_ENFORCE((config.Is(8, 16, 16) || config.Is(8, 8, 8)) && nbits == 8 && N == 32 &&
                narrow_tile_m % config.M == 0 && !has_bias && !has_qlora_up);
    ORT_ENFORCE(!config.Is(8, 8, 8) || narrow_tile_m == 32);
    tile_m = narrow_tile_m;
    tile_n = config.Is(8, 8, 8) ? 64 : 32;
    workgroup_size = tile_m / config.M * config.subgroupSize;
  }
  // The narrow Apple down projection otherwise launches too few workgroups for the long K dimension.
  if (split_k) {
    ORT_ENFORCE(config.Is(8, 8, 8) && narrow_tile_m == 32 && nbits == 8 && N == 32 &&
                K % kQLoRASubgroupSplitKAlignment == 0 && a->IsDataType<MLFloat16>() && y->IsDataType<MLFloat16>() &&
                !has_zero_points && !has_bias && !has_weight_idx && !has_qlora_up && !config.needsPrepack);
  }
  if (config.Is(8, 16, 16) && config.resultComponentType == wgpu::SubgroupMatrixComponentType::F32) {
    ORT_ENFORCE(narrow_tile_m != 0, "FP32 subgroup accumulation is implemented for the narrow QLoRA down tile.");
  }
  ORT_ENFORCE(workgroup_size <= context.DeviceLimits().maxComputeWorkgroupSizeX &&
                  workgroup_size <= context.DeviceLimits().maxComputeInvocationsPerWorkgroup,
              "Subgroup matrix MatMulNBits workgroup size exceeds device limits: ", workgroup_size);

  // If applicable, layout optimization of input matrix A(MxK) can be used for SubgroupMatrixLoad.
  Tensor a_prepack;
  if (prepacked_a != nullptr) {
    ORT_ENFORCE(config.needsPrepack && prepacked_a->DataType() == a->DataType() &&
                prepacked_a->Shape().NumDimensions() == 2 && prepacked_a->Shape()[1] == K &&
                prepacked_a->Shape()[0] >= CeilDiv(M, tile_m) * tile_m);
    a = prepacked_a;
  } else if (config.needsPrepack) {
    ORT_RETURN_IF_ERROR(PrepackMatMulNBitsInput(a, M, K, CeilDiv(M, tile_m) * tile_m,
                                                config, context, a_prepack));
    a = &a_prepack;
  }

  constexpr uint32_t kU32Components = 4;
  TensorShape y_shape{1, M, N};
  Tensor partials;
  Tensor* matmul_output = y;
  TensorShape matmul_output_shape = y_shape;
  if (split_k) {
    matmul_output_shape = TensorShape{kQLoRASubgroupSplitKCount, M, N};
    partials = context.CreateGPUTensor(DataTypeImpl::GetType<float>(), matmul_output_shape);
    matmul_output = &partials;
  }
  // For the no-bias 8x16x16 path, a trailing partial M-tile is written via the same
  // branch-free fast path as an in-bounds tile, but into a small [tile_m, N]
  // padded buffer instead of `y` (which is too short by this point); the crop-copy
  // dispatch below moves the valid rows into `y`. This keeps the no-bias write-out
  // free of any bounds-checked workgroup-scratch store.
  const bool has_tail_buffer = !has_bias && config.Is(8, 16, 16) &&
                               config.resultComponentType != wgpu::SubgroupMatrixComponentType::F32 &&
                               (M % tile_m != 0);
  SubgroupMatrixMatMulNBitsProgram matmul_program{nbits, config, tile_m, tile_n, tile_size_k,
                                                  has_zero_points, has_bias, has_weight_idx,
                                                  has_weight_idx_indirect, has_qlora_up, has_tail_buffer, split_k};
  matmul_program.SetWorkgroupSize(workgroup_size);

  // Pin kernels running on variable-size adapters to the subgroup size they were written for.
  if (context.HasFeature(wgpu::FeatureName::SubgroupSizeControl)) {
    matmul_program.SetSubgroupSize(config.subgroupSize);
  }

  uint32_t num_N_tile = CeilDiv(N, tile_n);
  uint32_t num_M_tile = CeilDiv(M, tile_m);
  matmul_program.SetDispatchGroupSize(num_N_tile, num_M_tile, split_k ? kQLoRASubgroupSplitKCount : 1);

  const int input_b_components = static_cast<int>(nbits == 4 ? kU32Components : 2 * kU32Components);
  matmul_program.AddInputs({{a, ProgramTensorMetadataDependency::TypeAndRank, 1},
                            {b, ProgramTensorMetadataDependency::TypeAndRank, input_b_components},
                            {scales, ProgramTensorMetadataDependency::TypeAndRank, 1}})
      .AddUniformVariables({{M}, {N}, {K}, {zero_blocks_per_col}, {num_N_tile}, {num_M_tile}, {weight_index}})
      .AddOutput({matmul_output, ProgramTensorMetadataDependency::TypeAndRank, matmul_output_shape, 1})
      .CacheHint(nbits,
                 static_cast<uint32_t>(config.componentType),
                 static_cast<uint32_t>(config.resultComponentType),
                 config.M, config.N, config.K, config.subgroupSize,
                 tile_m, tile_n, tile_size_k, has_zero_points, has_bias, has_weight_idx,
                 has_weight_idx_indirect, has_qlora_up, has_tail_buffer, split_k);
  if (has_zero_points) {
    matmul_program.AddInput({zero_points, ProgramTensorMetadataDependency::None, {(zero_points->Shape().Size() + 3) / 4}, 4});
  }
  if (bias) {
    matmul_program.AddInput({bias, ProgramTensorMetadataDependency::None});
  }
  if (has_weight_idx_indirect) {
    matmul_program.AddInput({weight_index_indirect, ProgramTensorMetadataDependency::None});
  }
  if (has_qlora_up) {
    matmul_program.AddInput({lora_t, ProgramTensorMetadataDependency::Type, 4});
    matmul_program.AddInput({lora_b, ProgramTensorMetadataDependency::Type, 16});
    matmul_program.AddInput({lora_b_scales, ProgramTensorMetadataDependency::Type});
  }

  Tensor tail_buffer;
  if (has_tail_buffer) {
    tail_buffer = context.CreateGPUTensor(y->DataType(), TensorShape{tile_m, N});
    matmul_program.AddOutput({&tail_buffer, ProgramTensorMetadataDependency::None});
  }
  ORT_RETURN_IF_ERROR(context.RunProgram(matmul_program));

  if (split_k) {
    const uint32_t size = M * N;
    constexpr uint32_t kWorkgroupSize = 128;
    SubgroupMatrixMatMulNBitsSplitKReduceProgram reduce_program;
    reduce_program.SetWorkgroupSize(kWorkgroupSize);
    reduce_program.SetDispatchGroupSize(CeilDiv(size, kWorkgroupSize));
    reduce_program.AddInput({&partials, ProgramTensorMetadataDependency::Type, ProgramInput::Flatten})
        .AddOutput({y, ProgramTensorMetadataDependency::Type, ProgramOutput::Flatten})
        .AddUniformVariables({{size}});
    ORT_RETURN_IF_ERROR(context.RunProgram(reduce_program));
  }

  if (has_tail_buffer) {
    // Only the rows below `tail_rows` in `tail_buffer` were ever written by the
    // main kernel (the tail tile is always the last M-tile, so its row offset is
    // fixed); crop-copy just those into the real output.
    constexpr uint32_t kTailCopyComponents = 4;
    ORT_ENFORCE(N % kTailCopyComponents == 0, "N must be a multiple of ", kTailCopyComponents);
    const uint32_t tail_rows = M - (num_M_tile - 1) * tile_m;
    const uint32_t row_offset = (num_M_tile - 1) * tile_m;
    const uint32_t n_vec4 = N / kTailCopyComponents;
    const uint32_t output_size = tail_rows * n_vec4;
    const uint32_t output_offset = row_offset * n_vec4;
    constexpr uint32_t kCopyWorkgroupSize = 256;
    SubgroupMatrixMatMulNBitsTailCopyProgram copy_program;
    copy_program.SetWorkgroupSize(kCopyWorkgroupSize);
    copy_program.SetDispatchGroupSize(CeilDiv(output_size, kCopyWorkgroupSize));

    copy_program.AddInput({&tail_buffer, ProgramTensorMetadataDependency::Type, kTailCopyComponents})
        .AddOutput({y, ProgramTensorMetadataDependency::Type, kTailCopyComponents})
        .AddUniformVariables({{output_size}, {output_offset}});
    ORT_RETURN_IF_ERROR(context.RunProgram(copy_program));
  }

  return Status::OK();
}

Status ApplyBatchedSubgroupMatrixQLoRADown(
    const Tensor* a,
    const Tensor* weights0, const Tensor* scales0, Tensor* output0,
    const Tensor* weights1, const Tensor* scales1, Tensor* output1,
    const Tensor* weights2, const Tensor* scales2, Tensor* output2,
    uint32_t M, uint32_t N, uint32_t K, const SubgroupMatrixConfig& config,
    onnxruntime::webgpu::ComputeContext& context) {
  const uint32_t count = weights2 == nullptr ? 2 : 3;
  ORT_RETURN_IF_NOT(N != 0 && N % 32 == 0 && K != 0 && K % 32 == 0 &&
                        config.Is(8, 8, 8) && !config.needsPrepack &&
                        (a->IsDataType<MLFloat16>() || a->IsDataType<float>()) &&
                        config.componentType == (a->IsDataType<MLFloat16>()
                                                     ? wgpu::SubgroupMatrixComponentType::F16
                                                     : wgpu::SubgroupMatrixComponentType::F32) &&
                        a->Shape().Size() == static_cast<int64_t>(M) * K &&
                        context.DeviceLimits().maxStorageBuffersPerShaderStage >= (count == 3 ? 10u : 7u),
                    "Invalid batched subgroup matrix QLoRA down configuration.");
  const TensorShape weight_shape{N, K / 32, 32};
  const TensorShape scale_shape{N, K / 32};
  const Tensor* weights[] = {weights0, weights1, weights2};
  const Tensor* scales[] = {scales0, scales1, scales2};
  const Tensor* outputs[] = {output0, output1, output2};
  for (uint32_t i = 0; i < count; ++i) {
    ORT_RETURN_IF_NOT(weights[i]->Shape() == weight_shape && scales[i]->Shape() == scale_shape &&
                          outputs[i]->DataType() == a->DataType() &&
                          outputs[i]->Shape().Size() == static_cast<int64_t>(M) * N,
                      "Invalid batched subgroup matrix QLoRA down tensors.");
  }

  if (M == 0) {
    return Status::OK();
  }

  constexpr uint32_t kWorkgroupSize = 128;
  constexpr uint32_t kTileM = 32;
  constexpr uint32_t kTileN = 64;
  SubgroupMatrixMatMulNBitsBatchedDownProgram program{count};
  program.SetWorkgroupSize(kWorkgroupSize);
  if (context.HasFeature(wgpu::FeatureName::SubgroupSizeControl)) {
    program.SetSubgroupSize(config.subgroupSize);
  }
  const uint32_t num_n_tiles = CeilDiv(N, kTileN);
  const uint32_t num_m_tiles = CeilDiv(M, kTileM);
  program.SetDispatchGroupSize(num_n_tiles, num_m_tiles, count);
  program.AddInputs({{a, ProgramTensorMetadataDependency::Type, 1},
                     {weights0, ProgramTensorMetadataDependency::Type, 8},
                     {scales0, ProgramTensorMetadataDependency::Type, 1},
                     {weights1, ProgramTensorMetadataDependency::Type, 8},
                     {scales1, ProgramTensorMetadataDependency::Type, 1}});
  if (count == 3) {
    program.AddInputs({{weights2, ProgramTensorMetadataDependency::Type, 8},
                       {scales2, ProgramTensorMetadataDependency::Type, 1}});
  }
  program.AddOutputs({{output0, ProgramTensorMetadataDependency::Type, ProgramOutput::Flatten, 1},
                      {output1, ProgramTensorMetadataDependency::Type, ProgramOutput::Flatten, 1}});
  if (count == 3) {
    program.AddOutput({output2, ProgramTensorMetadataDependency::Type, ProgramOutput::Flatten, 1});
  }
  program.AddUniformVariables({{M}, {N}, {K}, {K / 32}, {num_n_tiles}, {num_m_tiles}, {0u}})
      .CacheHint(config.subgroupSize, count);
  return context.RunProgram(program);
}

Status ApplySubgroupMatrixMatMulNBitsQLoRA(
    const Tensor* x, const Tensor* w, const Tensor* scales,
    const Tensor* lora_a, const Tensor* lora_a_scales,
    const Tensor* lora_b, const Tensor* lora_b_scales,
    uint32_t M, uint32_t N, uint32_t K, const SubgroupMatrixConfig& config,
    const SubgroupMatrixConfig& down_config,
    onnxruntime::webgpu::ComputeContext& context, Tensor* t, Tensor* y) {
  if (config.Is(16, 16, 16)) {
    constexpr uint32_t kWorkgroupSize = 128;
    constexpr uint32_t kRank = 32;
    constexpr uint32_t kSplits = 8;
    ORT_ENFORCE(config.subgroupSize == 32 && down_config.Is(16, 16, 16) &&
                down_config.subgroupSize == 32 && M % 32 == 0 && K % (64 * kSplits) == 0 &&
                down_config.componentType == wgpu::SubgroupMatrixComponentType::F16 &&
                down_config.resultComponentType == wgpu::SubgroupMatrixComponentType::F32);
    auto partials = context.CreateGPUTensor(DataTypeImpl::GetType<float>(), TensorShape{kSplits, M, kRank});
    SubgroupMatrixQLoRADown16x16Program down;
    down.SetWorkgroupSize(kWorkgroupSize).SetDispatchGroupSize(1, M / 32, kSplits);
    if (context.HasFeature(wgpu::FeatureName::SubgroupSizeControl)) {
      down.SetSubgroupSize(down_config.subgroupSize);
    }
    down.AddInputs({{x, ProgramTensorMetadataDependency::Type, ProgramInput::Flatten},
                    {lora_a, ProgramTensorMetadataDependency::Type, ProgramInput::Flatten, 4},
                    {lora_a_scales, ProgramTensorMetadataDependency::Type, ProgramInput::Flatten}})
        .AddOutput({&partials, ProgramTensorMetadataDependency::Type, ProgramOutput::Flatten})
        .AddUniformVariables({M, K, K / kSplits});
    ORT_RETURN_IF_ERROR(context.RunProgram(down));

    SubgroupMatrixMatMulNBitsSplitKReduceProgram reduce;
    const uint32_t size = M * kRank;
    reduce.SetWorkgroupSize(kWorkgroupSize).SetDispatchGroupSize(CeilDiv(size, kWorkgroupSize));
    reduce.AddInput({&partials, ProgramTensorMetadataDependency::Type, ProgramInput::Flatten})
        .AddOutput({t, ProgramTensorMetadataDependency::Type, ProgramOutput::Flatten})
        .AddUniformVariables({size});
    ORT_RETURN_IF_ERROR(context.RunProgram(reduce));

    return ApplySubgroupMatrixMatMulNBits(
        x, w, scales, nullptr, nullptr, M, N, K, 4, CeilDiv(K / 32, 2u) * 2u, config, context, y,
        0, nullptr, nullptr, t, lora_b, lora_b_scales);
  }
  ORT_ENFORCE(config.Is(8, 16, 16) && config.needsPrepack);
  ORT_ENFORCE(down_config.Is(8, 16, 16) && down_config.needsPrepack &&
              down_config.componentType == config.componentType &&
              down_config.resultComponentType == wgpu::SubgroupMatrixComponentType::F32 &&
              down_config.subgroupSize == config.subgroupSize);
  constexpr uint32_t kDownTileM = 32;
  const auto base_tiling = SelectMatMulNBitsTiling(config, M, N, K, false);
  const auto padded_M = std::max(CeilDiv(M, base_tiling.m) * base_tiling.m,
                                 CeilDiv(M, kDownTileM) * kDownTileM);
  // The layout depends on the subgroup matrix dimensions, not the workgroup tile.
  // Both projections can read one packed X, padded for the larger workgroup tile.
  Tensor packed_x;
  ORT_RETURN_IF_ERROR(PrepackMatMulNBitsInput(x, M, K, padded_M, config, context, packed_x));
  ORT_RETURN_IF_ERROR(ApplySubgroupMatrixMatMulNBits(
      x, lora_a, lora_a_scales, nullptr, nullptr, M, 32, K, 8, K / 32, down_config, context, t,
      0, nullptr, &packed_x, nullptr, nullptr, nullptr, kDownTileM));
  return ApplySubgroupMatrixMatMulNBits(
      x, w, scales, nullptr, nullptr, M, N, K, 4, CeilDiv(K / 32, 2u) * 2u, config, context, y,
      0, nullptr, &packed_x, t, lora_b, lora_b_scales);
}

bool CanApplySubgroupMatrixMatMulNBits(onnxruntime::webgpu::ComputeContext& context,
                                       uint32_t block_size,
                                       uint32_t batch_count,
                                       uint32_t N,
                                       uint32_t K,
                                       uint32_t nbits,
                                       bool is_fp16,
                                       std::optional<SubgroupMatrixConfig>& config,
                                       uint32_t M,
                                       bool has_weight_idx_indirect) {
  config.reset();

  // Subgroup matrix kernels only support 4-bit/8-bit quantization with block_size 32.
  if (!((nbits == 4 || nbits == 8) && block_size == 32)) {
    return false;
  }

  if (M < kMinMForTileOptimization) {
    return false;
  }

  if (K % 32 != 0 || N % 64 != 0) {
    return false;
  }

  // TODO: Support batch.
  if (batch_count != 1) {
    return false;
  }

  // TODO: Support weight_idx_indirect.
  if (has_weight_idx_indirect) {
    return false;
  }

  constexpr auto kF16 = wgpu::SubgroupMatrixComponentType::F16;
  constexpr auto kF32 = wgpu::SubgroupMatrixComponentType::F32;
  constexpr SubgroupMatrixConfig kF16ToF32{kF16, kF32, 8, 8, 8, 32, false};
  if (!is_fp16) {
    config = SelectSubgroupMatrixConfig(context, {{kF32, kF32, 8, 8, 8, 32, false}});
  } else if (context.EnableMatmulFp32Accumulation()) {
    // The other tiles accumulate the base projection in FP16.
    config = SelectSubgroupMatrixConfig(context, {kF16ToF32});
  } else if (context.AdapterInfo().vendor == std::string_view{"amd"} &&
             context.AdapterInfo().backendType == wgpu::BackendType::D3D12) {
    // The AMD D3D12 wave64 kernel is faster for most measured prefill shapes. Tile
    // selection inside the kernel remains workload-dependent on M and K.
    config = SelectSubgroupMatrixConfig(
        context, {{kF16, kF16, 16, 16, 16, 64, true},
                  {kF16, kF16, 16, 16, 16, 32, true},
                  {kF16, kF16, 8, 16, 16, 32, true},
                  kF16ToF32});
  } else {
    // Preserve the established preference for other adapters.
    config = SelectSubgroupMatrixConfig(
        context, {{kF16, kF16, 16, 16, 16, 32, true},
                  {kF16, kF16, 8, 16, 16, 32, true},
                  kF16ToF32});
  }
  if (!config.has_value()) {
    return false;
  }

  // The 8x16x16 and 16x16x16 subgroup-matrix kernels access input A (or prepacked A), output, and any
  // padded tail buffer via subgroupMatrixLoad/Store, which require single-segment bindings. Check
  // maxStorageBufferBindingSize here so oversized tensors fall back to segmented-capable kernels
  // instead of failing at codegen time. (The 8x8x8 template stages via workgroup memory using
  // getByOffset/setByOffset and already supports segmented bindings.)
  if (!config->Is(8, 8, 8) && M != std::numeric_limits<uint32_t>::max()) {
    const uint64_t max_binding_size = context.DeviceLimits().maxStorageBufferBindingSize;
    const uint64_t element_size = is_fp16 ? sizeof(MLFloat16) : sizeof(float);
    // Check the worst-case row-tile padding (no-bias selects tiles at least as large as with-bias).
    const auto tiling = SelectMatMulNBitsTiling(*config, M, N, K, /*has_bias=*/false);
    const uint64_t a_rows = config->needsPrepack ? CeilDiv(uint64_t{M}, uint64_t{tiling.m}) * tiling.m : uint64_t{M};
    const uint64_t a_bytes = a_rows * K * element_size;
    const uint64_t y_bytes = uint64_t{M} * N * element_size;
    const uint64_t tail_bytes = (config->Is(8, 16, 16) && M % tiling.m != 0)
                                    ? uint64_t{tiling.m} * N * element_size
                                    : 0;
    if (a_bytes > max_binding_size || y_bytes > max_binding_size || tail_bytes > max_binding_size) {
      config.reset();
      return false;
    }
  }
  return true;
}
}  // namespace webgpu
}  // namespace contrib
}  // namespace onnxruntime
