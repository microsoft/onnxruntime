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
  shader.AddInput("input_a", ShaderUsage::UseUniform);
  shader.AddOutput("output_a", ShaderUsage::UseUniform);
  return WGSL_TEMPLATE_APPLY(shader, "quantization/subgroup_matrix_matmul_nbits_prepack.wgsl.template",
                             WGSL_TEMPLATE_PARAMETER(sg_mat_k, k_),
                             WGSL_TEMPLATE_PARAMETER(sg_mat_m, m_));
}

// Quantizes input matrix A(MxK) to int8 with one scale per row and writes it in the PrepackProgram
// layout, four int8 values per u32. With a single scale per row, the int8 kernel can accumulate
// integer products over the whole of K. With has_row_sums, it also writes the sum of each int8 row.
class QuantizePrepackProgram final : public Program<QuantizePrepackProgram> {
 public:
  QuantizePrepackProgram(uint32_t m, uint32_t k, bool has_row_sums) : Program{"SubgroupMatrixMatMulQuantizeLayout"},
                                                                      m_(m),
                                                                      k_(k),
                                                                      has_row_sums_(has_row_sums) {}
  Status GenerateShaderCode(ShaderHelper& sh) const override;
  WEBGPU_PROGRAM_DEFINE_UNIFORM_VARIABLES(
      {"M", ProgramUniformVariableDataType::Uint32},
      {"K", ProgramUniformVariableDataType::Uint32});

 private:
  uint32_t m_;
  uint32_t k_;
  bool has_row_sums_;
};

Status QuantizePrepackProgram::GenerateShaderCode(ShaderHelper& shader) const {
  const auto& a = shader.AddInput("input_a", ShaderUsage::UseUniform);
  const auto& output_a = shader.AddOutput("output_a", ShaderUsage::UseUniform);
  const auto& scales_a = shader.AddOutput("scales_a", ShaderUsage::UseUniform);
  const ShaderVariableHelper* row_sums_a = nullptr;
  if (has_row_sums_) {
    row_sums_a = &shader.AddOutput("row_sums_a", ShaderUsage::UseUniform);
  }
  return WGSL_TEMPLATE_APPLY(shader, "quantization/subgroup_matrix_matmul_nbits_quantize_prepack.wgsl.template",
                             WGSL_TEMPLATE_PARAMETER(has_row_sums, has_row_sums_),
                             WGSL_TEMPLATE_PARAMETER(sg_mat_k, k_),
                             WGSL_TEMPLATE_PARAMETER(sg_mat_m, m_),
                             WGSL_TEMPLATE_VARIABLE(input_a, a),
                             WGSL_TEMPLATE_VARIABLE(output_a, output_a),
                             WGSL_TEMPLATE_OPTIONAL_VARIABLE(row_sums_a, row_sums_a),
                             WGSL_TEMPLATE_VARIABLE(scales_a, scales_a));
}

Status GenerateShaderCode16x16x16(ShaderHelper& shader,
                                  const ShaderVariableHelper& b,
                                  const ShaderVariableHelper& scales_b,
                                  const ShaderVariableHelper& output,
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
                             WGSL_TEMPLATE_PARAMETER(sg_mat_k, config.K),
                             WGSL_TEMPLATE_PARAMETER(sg_mat_m, config.M),
                             WGSL_TEMPLATE_PARAMETER(sg_mat_n, config.N),
                             WGSL_TEMPLATE_PARAMETER(tile_size_k, tile_size_k),
                             WGSL_TEMPLATE_PARAMETER(tile_size_m, tile_size_m),
                             WGSL_TEMPLATE_PARAMETER(tile_size_n, tile_size_n),
                             WGSL_TEMPLATE_VARIABLE(input_b, b),
                             WGSL_TEMPLATE_OPTIONAL_VARIABLE(lora_t, lora_t),
                             WGSL_TEMPLATE_VARIABLE(output, output),
                             WGSL_TEMPLATE_VARIABLE(scales_b, scales_b));
}

Status GenerateShaderCode8x16x16(ShaderHelper& shader,
                                 const ShaderVariableHelper& b,
                                 const ShaderVariableHelper& scales_b,
                                 const ShaderVariableHelper& output,
                                 uint32_t nbits, const SubgroupMatrixConfig& config, bool has_zero_points, bool has_bias,
                                 bool has_weight_idx, bool has_weight_idx_indirect, bool has_qlora_up,
                                 uint32_t tile_m, uint32_t tile_n, bool has_tail_buffer,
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
                             WGSL_TEMPLATE_PARAMETER(tile_m, tile_m),
                             WGSL_TEMPLATE_PARAMETER(tile_n, tile_n),
                             WGSL_TEMPLATE_VARIABLE(input_b, b),
                             WGSL_TEMPLATE_OPTIONAL_VARIABLE(lora_t, lora_t),
                             WGSL_TEMPLATE_VARIABLE(output, output),
                             WGSL_TEMPLATE_VARIABLE(scales_b, scales_b));
}

// Subgroups per workgroup of the int8 8x16x32 kernel. Each subgroup computes tile_m / (sg_mat_m * 8) row blocks.
constexpr uint32_t kInt8Subgroups = 8;

// The int8 kernel applies 8-bit zero points at write-out with the row sums of the int8 A.
constexpr bool Int8UsesARowSums(uint32_t nbits, bool has_zero_points) { return nbits == 8 && has_zero_points; }

Status GenerateShaderCode8x16x32(ShaderHelper& shader,
                                 const ShaderVariableHelper& b,
                                 const ShaderVariableHelper& scales_b,
                                 const ShaderVariableHelper& output,
                                 uint32_t nbits, const SubgroupMatrixConfig& config, bool has_zero_points,
                                 bool has_bias, uint32_t tile_m, uint32_t tile_n, uint32_t tile_k) {
  return WGSL_TEMPLATE_APPLY(shader, "quantization/subgroup_matrix_matmul_nbits_8x16x32.wgsl.template",
                             WGSL_TEMPLATE_PARAMETER(has_a_row_sums, Int8UsesARowSums(nbits, has_zero_points)),
                             WGSL_TEMPLATE_PARAMETER(has_bias, has_bias),
                             WGSL_TEMPLATE_PARAMETER(has_zero_points, has_zero_points),
                             WGSL_TEMPLATE_PARAMETER(n_bits, nbits),
                             WGSL_TEMPLATE_PARAMETER(output_type_i32, true),
                             WGSL_TEMPLATE_PARAMETER(sg_mat_k, config.K),
                             WGSL_TEMPLATE_PARAMETER(sg_mat_m, config.M),
                             WGSL_TEMPLATE_PARAMETER(sg_mat_n, config.N),
                             WGSL_TEMPLATE_PARAMETER(subgroup_m_blocks, tile_m / (config.M * kInt8Subgroups)),
                             WGSL_TEMPLATE_PARAMETER(tile_k, tile_k),
                             WGSL_TEMPLATE_PARAMETER(tile_m, tile_m),
                             WGSL_TEMPLATE_PARAMETER(tile_n, tile_n),
                             WGSL_TEMPLATE_VARIABLE(input_b, b),
                             WGSL_TEMPLATE_VARIABLE(output, output),
                             WGSL_TEMPLATE_VARIABLE(scales_b, scales_b));
}

Status GenerateShaderCode8x8x8(ShaderHelper& shader, const ShaderVariableHelper& a, const ShaderVariableHelper& b,
                               const ShaderVariableHelper& scales_b,
                               const ShaderVariableHelper& output, uint32_t nbits, bool has_zero_points, bool has_bias,
                               bool has_weight_idx, bool has_weight_idx_indirect, bool has_qlora_up,
                               const ShaderVariableHelper* lora_t) {
  return WGSL_TEMPLATE_APPLY(shader, "quantization/subgroup_matrix_matmul_nbits_8x8x8.wgsl.template",
                             WGSL_TEMPLATE_PARAMETER(has_bias, has_bias),
                             WGSL_TEMPLATE_PARAMETER(has_qlora_up, has_qlora_up),
                             WGSL_TEMPLATE_PARAMETER(has_weight_idx, has_weight_idx),
                             WGSL_TEMPLATE_PARAMETER(has_weight_idx_indirect, has_weight_idx_indirect),
                             WGSL_TEMPLATE_PARAMETER(has_zero_points, has_zero_points),
                             WGSL_TEMPLATE_PARAMETER(n_bits, nbits),
                             WGSL_TEMPLATE_PARAMETER(output_type_i32, false),
                             WGSL_TEMPLATE_VARIABLE(a, a),
                             WGSL_TEMPLATE_VARIABLE(b, b),
                             WGSL_TEMPLATE_OPTIONAL_VARIABLE(lora_t, lora_t),
                             WGSL_TEMPLATE_VARIABLE(output, output),
                             WGSL_TEMPLATE_VARIABLE(scales_b, scales_b));
}

Status SubgroupMatrixMatMulNBitsProgram::GenerateShaderCode(ShaderHelper& shader) const {
  const auto& a = shader.AddInput("input_a", ShaderUsage::UseUniform | ShaderUsage::UseIndicesTypeAlias | ShaderUsage::UseValueTypeAlias);
  const auto& b = shader.AddInput("input_b", ShaderUsage::UseUniform);
  const auto& scales_b = shader.AddInput("scales_b", ShaderUsage::UseUniform);
  if (has_zero_points_) {
    shader.AddInput("zero_points", ShaderUsage::UseUniform);
  }
  if (has_bias_) {
    shader.AddInput("bias", ShaderUsage::UseUniform);
  }
  if (has_weight_idx_indirect_) {
    shader.AddInput("weight_index_indirect", ShaderUsage::UseUniform);
  }
  const ShaderVariableHelper* lora_t = nullptr;
  if (has_qlora_up_) {
    lora_t = &shader.AddInput("lora_t", ShaderUsage::UseElementTypeAlias);
    const auto& lora_b = shader.AddInput("lora_b", ShaderUsage::UseElementTypeAlias);
    const auto& lora_b_scales = shader.AddInput("lora_b_scales");
    ORT_RETURN_IF_ERROR(GenerateQLoRAUp(shader, *lora_t, lora_b, lora_b_scales, false));
  }
  if (config_.componentType == wgpu::SubgroupMatrixComponentType::I8) {
    shader.AddInput("scales_a", ShaderUsage::UseUniform);
    if (Int8UsesARowSums(nbits_, has_zero_points_)) {
      shader.AddInput("row_sums_a", ShaderUsage::UseUniform);
    }
  }
  const auto& output = shader.AddOutput("output", ShaderUsage::UseUniform | ShaderUsage::UseElementTypeAlias);
  if (has_tail_buffer_) {
    shader.AddOutput("tail_output", ShaderUsage::None);
  }

  if (config_.Is(8, 8, 8)) {
    return GenerateShaderCode8x8x8(shader, a, b, scales_b, output, nbits_, has_zero_points_, has_bias_,
                                   has_weight_idx_, has_weight_idx_indirect_, has_qlora_up_, lora_t);
  } else if (config_.Is(8, 16, 16)) {
    return GenerateShaderCode8x16x16(shader, b, scales_b, output, nbits_, config_, has_zero_points_, has_bias_,
                                     has_weight_idx_, has_weight_idx_indirect_, has_qlora_up_, tile_m_, tile_n_,
                                     has_tail_buffer_, lora_t);
  } else if (config_.Is(8, 16, 32)) {
    return GenerateShaderCode8x16x32(shader, b, scales_b, output, nbits_, config_, has_zero_points_, has_bias_,
                                     tile_m_, tile_n_, tile_k_);
  } else if (config_.Is(16, 16, 16)) {
    return GenerateShaderCode16x16x16(shader, b, scales_b, output, nbits_, config_, tile_m_,
                                      tile_n_, tile_k_,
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

namespace {

struct MatMulNBitsTiling {
  uint32_t m;
  uint32_t n;
  uint32_t k;
  uint32_t workgroup_size;
};

// Workgroup tile of the int8 8x16x32 kernel. For M > kInt8SmallMaxM each subgroup computes two 8-row blocks
// (a 128x64 tile), so every B subgroup matrix loaded from workgroup memory feeds two multiply-accumulates.
// Smaller M uses one block (64x64), where a second block would be padding. Staging 64 K-elements of B per barrier
// pair halves the per-step overhead of a 32-element step. Workgroup memory (one K step of B plus one
// [tile_m, 16] int32 result column, at most 12 KB) is within the 16 KB every WebGPU device provides.
constexpr uint32_t kInt8SmallMaxM = 64;
constexpr uint32_t kInt8TileN = 64;
constexpr uint32_t kInt8TileK = 64;
// The int32 sums are bounded by 127 * 255 * K (8-bit weights with a zero point), which fits up to this K.
constexpr uint32_t kInt8MaxK = 65536;
// On Intel, workgroups sharing an N-tile appear to run together, so the int8 A of a dispatch is re-read for every
// N-tile. Large M is split into dispatches over even ranges of M-tiles whose A stays within this size, so the
// re-reads hit the cache. Each dispatch has a fixed cost that grows with K, so a range may hold up to
// kInt8MinSegmentMTiles M-tiles even if its A is larger. Both depend on the cache size, which WebGPU does not expose.
constexpr uint64_t kInt8MaxSegmentABytes = 12'000'000;
constexpr uint64_t kInt8MinSegmentMTiles = 16;

MatMulNBitsTiling SelectMatMulNBitsTiling(const SubgroupMatrixConfig& config,
                                          uint32_t M, uint32_t N, uint32_t K, bool has_bias) {
  if (config.Is(8, 16, 32)) {
    // The K loop does not mask a partial K step. K is a multiple of 32.
    const uint32_t tile_k = K % kInt8TileK == 0 ? kInt8TileK : 32;
    const uint32_t row_blocks = M > kInt8SmallMaxM ? 2 : 1;
    return {kInt8Subgroups * config.M * row_blocks, kInt8TileN, tile_k, kInt8Subgroups * config.subgroupSize};
  }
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

namespace {

// Whether the storage bindings of the int8 kernel fit the device, assuming zero points and bias. A tensor larger
// than maxStorageBufferBindingSize takes several bindings, which only B and Y support: subgroupMatrixLoad and direct
// indexing address only the first binding of the other tensors, of which the packed A and the scales are the
// largest. The quantize program needs at most seven bindings: A is at most four times the packed A.
bool Int8BindingsFit(const onnxruntime::webgpu::ComputeContext& context, const SubgroupMatrixConfig& config,
                     uint32_t M, uint32_t N, uint32_t K, uint32_t block_size, uint32_t nbits, bool is_fp16) {
  const auto& limits = context.DeviceLimits();
  const uint64_t max_binding_size = limits.maxStorageBufferBindingSize;
  const uint64_t element_size = is_fp16 ? 2 : 4;
  const uint64_t tile_m = SelectMatMulNBitsTiling(config, M, N, K, false).m;
  const uint64_t packed_a_size = CeilDiv(uint64_t{M}, tile_m) * tile_m * K;
  const uint64_t scales_size = uint64_t{N} * element_size;
  const uint64_t b_size = uint64_t{N} * block_size * nbits / 8;
  const uint64_t y_size = uint64_t{M} * N * element_size;
  // A, the scales, zero points and bias, and the row scales and row sums of A take one binding each.
  const uint64_t bindings = 6 + CeilDiv(b_size, max_binding_size) + CeilDiv(y_size, max_binding_size);
  return packed_a_size <= max_binding_size && scales_size <= max_binding_size &&
         bindings <= limits.maxStorageBuffersPerShaderStage;
}

// row_sums is written only if it is not null.
Status QuantizePrepackMatMulNBitsInput(const Tensor* a, uint32_t M, uint32_t K, uint32_t padded_M,
                                       const SubgroupMatrixConfig& config,
                                       onnxruntime::webgpu::ComputeContext& context,
                                       Tensor& packed, Tensor& scales, Tensor* row_sums) {
  constexpr uint32_t kInt8PerWord = 4;
  constexpr int kAComponents = 4;  // The shader reads A as vec4.
  constexpr uint32_t kWorkgroupSize = 32;
  ORT_ENFORCE(K % config.K == 0 && padded_M % config.M == 0);
  const bool has_row_sums = row_sums != nullptr;
  QuantizePrepackProgram program{config.M, config.K, has_row_sums};
  program.SetWorkgroupSize(kWorkgroupSize);
  // One workgroup per row.
  program.SetDispatchGroupSize(M);
  packed = context.CreateGPUTensor(DataTypeImpl::GetType<uint32_t>(), TensorShape{padded_M, K / kInt8PerWord});
  scales = context.CreateGPUTensor(DataTypeImpl::GetType<float>(), TensorShape{M});
  program.AddInputs({{a, ProgramTensorMetadataDependency::TypeAndRank, kAComponents}})
      .AddOutputs({{&packed, ProgramTensorMetadataDependency::Rank, packed.Shape(), 1},
                   {&scales, ProgramTensorMetadataDependency::Rank, 1}})
      .AddUniformVariables({{M}, {K}})
      .CacheHint(config.M, config.K, has_row_sums);
  if (has_row_sums) {
    *row_sums = context.CreateGPUTensor(DataTypeImpl::GetType<int32_t>(), TensorShape{M});
    program.AddOutput({row_sums, ProgramTensorMetadataDependency::Rank, 1});
  }
  return context.RunProgram(program);
}

}  // namespace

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
                                      uint32_t narrow_tile_m) {
  const bool has_zero_points = zero_points != nullptr;
  const bool has_bias = bias != nullptr;
  const bool has_weight_idx_indirect = weight_index_indirect != nullptr;
  const bool has_weight_idx = weight_index > 0 || has_weight_idx_indirect;
  const bool has_qlora_up = lora_t != nullptr;
  ORT_RETURN_IF_NOT((lora_b != nullptr) == has_qlora_up && (lora_b_scales != nullptr) == has_qlora_up,
                    "QLoRA up inputs must be provided together.");
  const bool is_int8 = config.componentType == wgpu::SubgroupMatrixComponentType::I8;
  ORT_ENFORCE(!is_int8 || (config.Is(8, 16, 32) && !has_weight_idx && !has_qlora_up &&
                           prepacked_a == nullptr && narrow_tile_m == 0),
              "Unsupported int8 subgroup matrix MatMulNBits.");
  // K-elements per B row. The int8 kernel reads a single [N, 1, blob_size] weight whose block may be padded
  // beyond K.
  uint32_t b_row_k = K;
  if (is_int8) {
    const auto& b_shape = b->Shape();
    ORT_RETURN_IF_NOT(b_shape.NumDimensions() == 3 && b_shape[0] == N && b_shape[1] == 1,
                      "Unexpected B shape for the int8 subgroup matrix MatMulNBits: ", b_shape);
    b_row_k = static_cast<uint32_t>(b_shape[2] * 8 / nbits);
    ORT_RETURN_IF_NOT(b_row_k >= K && b_row_k % 32 == 0,
                      "Unexpected B block size for the int8 subgroup matrix MatMulNBits: ", b_row_k);
  }
  const bool has_a_row_sums = is_int8 && Int8UsesARowSums(nbits, has_zero_points);

  auto [tile_m, tile_n, tile_size_k, workgroup_size] = SelectMatMulNBitsTiling(config, M, N, K, has_bias);
  if (has_qlora_up && config.Is(16, 16, 16) && tile_m == 256) {
    // The fused rank-32 tile needs another 16 KiB of shared memory. Cap BK so the
    // wave64 base and up projections together stay within 32 KiB.
    tile_size_k = std::min(tile_size_k, 64u);
  }
  if (narrow_tile_m != 0) {
    ORT_ENFORCE(config.Is(8, 16, 16) && nbits == 8 && N == 32 &&
                narrow_tile_m % config.M == 0 && !has_bias && !has_qlora_up);
    tile_m = narrow_tile_m;
    tile_n = 32;
    workgroup_size = tile_m / config.M * config.subgroupSize;
  }
  if (config.Is(8, 16, 16) && config.resultComponentType == wgpu::SubgroupMatrixComponentType::F32) {
    ORT_ENFORCE(narrow_tile_m != 0, "FP32 subgroup accumulation is implemented for the narrow QLoRA down tile.");
  }
  ORT_ENFORCE(workgroup_size <= context.DeviceLimits().maxComputeWorkgroupSizeX &&
                  workgroup_size <= context.DeviceLimits().maxComputeInvocationsPerWorkgroup,
              "Subgroup matrix MatMulNBits workgroup size exceeds device limits: ", workgroup_size);

  // If applicable, layout optimization of input matrix A(MxK) can be used for SubgroupMatrixLoad.
  Tensor a_prepack;
  Tensor a_scales;
  Tensor a_row_sums;
  if (prepacked_a != nullptr) {
    ORT_ENFORCE(config.needsPrepack && prepacked_a->DataType() == a->DataType() &&
                prepacked_a->Shape().NumDimensions() == 2 && prepacked_a->Shape()[1] == K &&
                prepacked_a->Shape()[0] >= CeilDiv(M, tile_m) * tile_m);
    a = prepacked_a;
  } else if (is_int8) {
    ORT_RETURN_IF_ERROR(QuantizePrepackMatMulNBitsInput(a, M, K, CeilDiv(M, tile_m) * tile_m,
                                                        config, context, a_prepack, a_scales,
                                                        has_a_row_sums ? &a_row_sums : nullptr));
    a = &a_prepack;
  } else if (config.needsPrepack) {
    ORT_RETURN_IF_ERROR(PrepackMatMulNBitsInput(a, M, K, CeilDiv(M, tile_m) * tile_m,
                                                config, context, a_prepack));
    a = &a_prepack;
  }

  constexpr uint32_t kU32Components = 4;
  TensorShape y_shape{1, M, N};
  // For the no-bias 8x16x16 path, a trailing partial M-tile is written via the same
  // branch-free fast path as an in-bounds tile, but into a small [tile_m, N]
  // padded buffer instead of `y` (which is too short by this point); the crop-copy
  // dispatch below moves the valid rows into `y`. This keeps the no-bias write-out
  // free of any bounds-checked workgroup-scratch store.
  const bool has_tail_buffer = !has_bias && config.Is(8, 16, 16) &&
                               config.resultComponentType != wgpu::SubgroupMatrixComponentType::F32 &&
                               (M % tile_m != 0);
  const uint32_t num_N_tile = CeilDiv(N, tile_n);
  const uint32_t num_M_tile = CeilDiv(M, tile_m);
  Tensor tail_buffer;
  if (has_tail_buffer) {
    tail_buffer = context.CreateGPUTensor(y->DataType(), TensorShape{tile_m, N});
  }
  // On Intel, the int8 kernel splits large M into even ranges of M-tiles (see kInt8MaxSegmentABytes).
  uint32_t num_segments = 1;
  if (is_int8 && context.AdapterInfo().vendor == std::string_view{"intel"}) {
    const uint64_t max_segment_m_tiles =
        std::max(kInt8MinSegmentMTiles, kInt8MaxSegmentABytes / (uint64_t{tile_m} * K));
    num_segments = static_cast<uint32_t>(CeilDiv(uint64_t{num_M_tile}, max_segment_m_tiles));
  }
  const uint32_t m_tiles_per_segment = CeilDiv(num_M_tile, num_segments);
  auto run_matmul = [&](uint32_t m_tile_offset, uint32_t segment_m_tiles) -> Status {
    SubgroupMatrixMatMulNBitsProgram matmul_program{nbits, config, tile_m, tile_n, tile_size_k,
                                                    has_zero_points, has_bias, has_weight_idx,
                                                    has_weight_idx_indirect, has_qlora_up, has_tail_buffer};
    matmul_program.SetWorkgroupSize(workgroup_size);
    // The int8 kernel indexes its subgroups with subgroup_id.
    matmul_program.SetUseSubgroupId(is_int8);

    // Pin kernels running on variable-size adapters to the subgroup size they were written for.
    if (context.HasFeature(wgpu::FeatureName::SubgroupSizeControl)) {
      matmul_program.SetSubgroupSize(config.subgroupSize);
    }

    // The dispatch covers segment_m_tiles M-tiles from m_tile_offset; the num_M_tile uniform holds this count.
    matmul_program.SetDispatchGroupSize(num_N_tile, segment_m_tiles, 1);

    const int input_b_components = static_cast<int>(nbits == 4 ? kU32Components : 2 * kU32Components);
    matmul_program.AddInputs({{a, ProgramTensorMetadataDependency::TypeAndRank, 1},
                              {b, ProgramTensorMetadataDependency::TypeAndRank, input_b_components},
                              {scales, ProgramTensorMetadataDependency::TypeAndRank, 1}})
        .AddUniformVariables({{M}, {N}, {K}, {zero_blocks_per_col}, {num_N_tile}, {segment_m_tiles}, {weight_index}, {m_tile_offset}, {b_row_k}})
        .AddOutput({y, ProgramTensorMetadataDependency::TypeAndRank, y_shape, 1})
        .CacheHint(nbits,
                   static_cast<uint32_t>(config.componentType),
                   static_cast<uint32_t>(config.resultComponentType),
                   config.M, config.N, config.K, config.subgroupSize,
                   tile_m, tile_n, tile_size_k, has_zero_points, has_bias, has_weight_idx,
                   has_weight_idx_indirect, has_qlora_up, has_tail_buffer);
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
    if (is_int8) {
      matmul_program.AddInput({&a_scales, ProgramTensorMetadataDependency::None});
    }
    if (has_a_row_sums) {
      matmul_program.AddInput({&a_row_sums, ProgramTensorMetadataDependency::None});
    }

    if (has_tail_buffer) {
      matmul_program.AddOutput({&tail_buffer, ProgramTensorMetadataDependency::None});
    }
    return context.RunProgram(matmul_program);
  };
  for (uint32_t m_tile_offset = 0; m_tile_offset < num_M_tile; m_tile_offset += m_tiles_per_segment) {
    ORT_RETURN_IF_ERROR(run_matmul(m_tile_offset, std::min(m_tiles_per_segment, num_M_tile - m_tile_offset)));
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

Status ApplySubgroupMatrixMatMulNBitsQLoRA(
    const Tensor* x, const Tensor* w, const Tensor* scales,
    const Tensor* lora_a, const Tensor* lora_a_scales,
    const Tensor* lora_b, const Tensor* lora_b_scales,
    uint32_t M, uint32_t N, uint32_t K, const SubgroupMatrixConfig& config,
    const SubgroupMatrixConfig& down_config,
    onnxruntime::webgpu::ComputeContext& context, Tensor* t, Tensor* y) {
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
                                       uint64_t accuracy_level,
                                       uint32_t block_size,
                                       uint32_t batch_count,
                                       uint32_t N,
                                       uint32_t K,
                                       uint32_t nbits,
                                       bool is_fp16,
                                       std::optional<SubgroupMatrixConfig>& config,
                                       uint32_t M,
                                       bool has_weight_idx_indirect,
                                       bool allow_int8_per_channel) {
  config.reset();

  // Subgroup matrix kernels only support 4-bit/8-bit quantization, with block_size 32 or, for the int8
  // kernel, one block per column of at least K elements, such as K padded up to a power of two for CPU EP
  // compatibility; the padding is never read. block_size < 2 * K excludes block_size == K * N (one scale
  // for the whole matrix).
  const bool int8_per_channel = allow_int8_per_channel && block_size != 32 && block_size >= K &&
                                block_size < 2 * K && block_size % 32 == 0;
  if (!((nbits == 4 || nbits == 8) && (block_size == 32 || int8_per_channel))) {
    return false;
  }

  if (M < kMinMForTileOptimization) {
    return false;
  }

  // The int8 kernel bounds-checks its write-out, so it does not constrain N.
  if (K % 32 != 0 || (!int8_per_channel && N % 64 != 0)) {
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

  if (int8_per_channel) {
    // The kernel quantizes A to int8, which matches accuracy level 4 only, and indexes its subgroups with
    // subgroup_id.
    if (accuracy_level != 4 || K > kInt8MaxK || !context.HasFeature(wgpu::FeatureName::Subgroups) ||
        !context.HasWGSLLanguageFeature(wgpu::WGSLLanguageFeatureName::SubgroupId)) {
      return false;
    }
    constexpr auto kI8 = wgpu::SubgroupMatrixComponentType::I8;
    constexpr auto kI32 = wgpu::SubgroupMatrixComponentType::I32;
    config = SelectSubgroupMatrixConfig(context, {{kI8, kI32, 8, 16, 32, 32, true}});
    if (config.has_value() && !Int8BindingsFit(context, *config, M, N, K, block_size, nbits, is_fp16)) {
      config.reset();
    }
    return config.has_value();
  }

  // The FP16 configurations below accumulate the base projection in FP16. The separately
  // selected FP32-accumulating QLoRA down tile does not support a general base projection.
  // Fall back when FP32 accumulation is requested instead of ignoring the option.
  if (is_fp16 && context.EnableMatmulFp32Accumulation()) {
    return false;
  }

  // On Apple, this kernel is only validated for accuracy level 4. Higher accuracy requires
  // a slower f32-compute variant.
  if (context.AdapterInfo().vendor == std::string_view{"apple"} && accuracy_level != 4) {
    return false;
  }

  constexpr auto kF16 = wgpu::SubgroupMatrixComponentType::F16;
  constexpr auto kF32 = wgpu::SubgroupMatrixComponentType::F32;
  if (!is_fp16) {
    config = SelectSubgroupMatrixConfig(context, {{kF32, kF32, 8, 8, 8, 32, false}});
  } else if (context.AdapterInfo().vendor == std::string_view{"amd"} &&
             context.AdapterInfo().backendType == wgpu::BackendType::D3D12) {
    // The AMD D3D12 wave64 kernel is faster for most measured prefill shapes. Tile
    // selection inside the kernel remains workload-dependent on M and K.
    config = SelectSubgroupMatrixConfig(
        context, {{kF16, kF16, 16, 16, 16, 64, true},
                  {kF16, kF16, 16, 16, 16, 32, true},
                  {kF16, kF16, 8, 16, 16, 32, true},
                  {kF16, kF16, 8, 8, 8, 32, false}});
  } else {
    // Preserve the established preference for other adapters.
    config = SelectSubgroupMatrixConfig(
        context, {{kF16, kF16, 16, 16, 16, 32, true},
                  {kF16, kF16, 8, 16, 16, 32, true},
                  {kF16, kF16, 8, 8, 8, 32, false}});
  }
  return config.has_value();
}
}  // namespace webgpu
}  // namespace contrib
}  // namespace onnxruntime
