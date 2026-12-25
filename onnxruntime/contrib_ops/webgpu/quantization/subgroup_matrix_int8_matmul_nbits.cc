// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "contrib_ops/webgpu/quantization/subgroup_matrix_int8_matmul_nbits.h"

#include <algorithm>
#include <string_view>

#include "contrib_ops/webgpu/quantization/matmul_nbits_common.h"
#include "core/providers/webgpu/program.h"
#include "core/providers/webgpu/shader_helper.h"
#include "core/providers/webgpu/webgpu_utils.h"

namespace onnxruntime {
namespace contrib {
namespace webgpu {

namespace {

// Subgroups per workgroup. Each subgroup computes tile_m / (sg_mat_m * kInt8Subgroups) row blocks.
constexpr uint32_t kInt8Subgroups = 8;

// Workgroup tile. For M > kInt8SmallMaxM each subgroup computes two 8-row blocks (a 128x64 tile), so every B
// subgroup matrix loaded from workgroup memory feeds two multiply-accumulates. Smaller M uses one block (64x64),
// where a second block would be padding. Staging 64 K-elements of B per barrier pair halves the per-step overhead of
// a 32-element step. Workgroup memory (one K step of B plus one [tile_m, 16] int32 result column, at most 12 KB) is
// within the 16 KB every WebGPU device provides.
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

// 8-bit zero points are applied at write-out with the row sums of the int8 A.
constexpr bool Int8UsesARowSums(uint32_t nbits, bool has_zero_points) { return nbits == 8 && has_zero_points; }

struct Int8Tiling {
  uint32_t m;
  uint32_t n;
  uint32_t k;
  uint32_t workgroup_size;
};

Int8Tiling SelectInt8Tiling(const SubgroupMatrixConfig& config, uint32_t M, uint32_t K) {
  // The K loop does not mask a partial K step. K is a multiple of 32.
  const uint32_t tile_k = K % kInt8TileK == 0 ? kInt8TileK : 32;
  const uint32_t row_blocks = M > kInt8SmallMaxM ? 2 : 1;
  return {kInt8Subgroups * config.M * row_blocks, kInt8TileN, tile_k, kInt8Subgroups * config.subgroupSize};
}

// Whether the workgroup size and the storage bindings fit the device, assuming zero points and bias. A tensor larger
// than maxStorageBufferBindingSize takes several bindings, which B, the scales and Y support: subgroupMatrixLoad and
// direct indexing address only the first binding of the other tensors, of which the packed A and the bias are the
// largest. The scales have the size of the bias, so they take one binding. The quantize program needs at most seven
// bindings: A is at most four times the packed A.
bool Int8FitsDeviceLimits(const onnxruntime::webgpu::ComputeContext& context, const SubgroupMatrixConfig& config,
                          uint32_t M, uint32_t N, uint32_t K, uint32_t block_size, uint32_t nbits, bool is_fp16) {
  const auto& limits = context.DeviceLimits();
  const Int8Tiling tiling = SelectInt8Tiling(config, M, K);
  if (tiling.workgroup_size > limits.maxComputeInvocationsPerWorkgroup ||
      tiling.workgroup_size > limits.maxComputeWorkgroupSizeX) {
    return false;
  }
  const uint64_t max_binding_size = limits.maxStorageBufferBindingSize;
  const uint64_t element_size = is_fp16 ? 2 : 4;
  const uint64_t tile_m = tiling.m;
  const uint64_t packed_a_size = CeilDiv(uint64_t{M}, tile_m) * tile_m * K;
  const uint64_t scales_size = uint64_t{N} * element_size;
  const uint64_t b_size = uint64_t{N} * block_size * nbits / 8;
  const uint64_t y_size = uint64_t{M} * N * element_size;
  // A, the scales, zero points and bias, and the row scales and row sums of A take one binding each.
  const uint64_t bindings = 6 + CeilDiv(b_size, max_binding_size) + CeilDiv(y_size, max_binding_size);
  return packed_a_size <= max_binding_size && scales_size <= max_binding_size &&
         bindings <= limits.maxStorageBuffersPerShaderStage;
}

// Quantizes input matrix A(MxK) to int8 with one scale per row and writes it in the layout of PrepackProgram
// (subgroup_matrix_matmul_nbits.cc), four int8 values per u32. With a single scale per row, the matmul can accumulate
// integer products over the whole of K. With has_row_sums, it also writes the sum of each int8 row.
class SubgroupMatrixInt8PrepackProgram final : public Program<SubgroupMatrixInt8PrepackProgram> {
 public:
  SubgroupMatrixInt8PrepackProgram(uint32_t m, uint32_t k, bool has_row_sums)
      : Program{"SubgroupMatrixMatMulQuantizeLayout"}, m_(m), k_(k), has_row_sums_(has_row_sums) {}
  Status GenerateShaderCode(ShaderHelper& shader) const override;
  WEBGPU_PROGRAM_DEFINE_UNIFORM_VARIABLES(
      {"M", ProgramUniformVariableDataType::Uint32},
      {"K", ProgramUniformVariableDataType::Uint32});

 private:
  uint32_t m_;
  uint32_t k_;
  bool has_row_sums_;
};

Status SubgroupMatrixInt8PrepackProgram::GenerateShaderCode(ShaderHelper& shader) const {
  const auto& a = shader.AddInput("input_a", ShaderUsage::UseUniform);
  const auto& output_a = shader.AddOutput("output_a", ShaderUsage::UseUniform);
  const auto& scales_a = shader.AddOutput("scales_a", ShaderUsage::UseUniform);
  const ShaderVariableHelper* row_sums_a = nullptr;
  if (has_row_sums_) {
    row_sums_a = &shader.AddOutput("row_sums_a", ShaderUsage::UseUniform);
  }
  return WGSL_TEMPLATE_APPLY(shader, "quantization/subgroup_matrix_int8_matmul_nbits_prepack.wgsl.template",
                             WGSL_TEMPLATE_PARAMETER(has_row_sums, has_row_sums_),
                             WGSL_TEMPLATE_PARAMETER(sg_mat_k, k_),
                             WGSL_TEMPLATE_PARAMETER(sg_mat_m, m_),
                             WGSL_TEMPLATE_VARIABLE(input_a, a),
                             WGSL_TEMPLATE_VARIABLE(output_a, output_a),
                             WGSL_TEMPLATE_OPTIONAL_VARIABLE(row_sums_a, row_sums_a),
                             WGSL_TEMPLATE_VARIABLE(scales_a, scales_a));
}

// Multiplies the int8 A of SubgroupMatrixInt8PrepackProgram by 4-bit or 8-bit B with int8 subgroup matrices.
class SubgroupMatrixInt8MatMulNBitsProgram final : public Program<SubgroupMatrixInt8MatMulNBitsProgram> {
 public:
  SubgroupMatrixInt8MatMulNBitsProgram(uint32_t nbits, const SubgroupMatrixConfig& config, uint32_t tile_m,
                                       uint32_t tile_n, uint32_t tile_k, bool has_zero_points, bool has_bias)
      : Program{"SubgroupMatrixMatMulNBitsInt8"},
        nbits_(nbits),
        config_(config),
        tile_m_(tile_m),
        tile_n_(tile_n),
        tile_k_(tile_k),
        has_zero_points_(has_zero_points),
        has_bias_(has_bias) {}
  Status GenerateShaderCode(ShaderHelper& shader) const override;
  WEBGPU_PROGRAM_DEFINE_UNIFORM_VARIABLES(
      {"M", ProgramUniformVariableDataType::Uint32},
      {"N", ProgramUniformVariableDataType::Uint32},
      {"K", ProgramUniformVariableDataType::Uint32},
      {"zero_blocks_per_col", ProgramUniformVariableDataType::Uint32},
      {"num_N_tile", ProgramUniformVariableDataType::Uint32},
      {"num_M_tile", ProgramUniformVariableDataType::Uint32},
      {"m_tile_offset", ProgramUniformVariableDataType::Uint32},
      {"b_row_k", ProgramUniformVariableDataType::Uint32});

 private:
  uint32_t nbits_;
  SubgroupMatrixConfig config_;
  uint32_t tile_m_;
  uint32_t tile_n_;
  uint32_t tile_k_;
  bool has_zero_points_;
  bool has_bias_;
};

Status SubgroupMatrixInt8MatMulNBitsProgram::GenerateShaderCode(ShaderHelper& shader) const {
  const auto& a = shader.AddInput("input_a", ShaderUsage::UseUniform);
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
  const auto& scales_a = shader.AddInput("scales_a", ShaderUsage::UseUniform);
  const bool has_a_row_sums = Int8UsesARowSums(nbits_, has_zero_points_);
  const ShaderVariableHelper* row_sums_a = nullptr;
  if (has_a_row_sums) {
    row_sums_a = &shader.AddInput("row_sums_a", ShaderUsage::UseUniform);
  }
  const auto& output = shader.AddOutput("output", ShaderUsage::UseUniform | ShaderUsage::UseElementTypeAlias);

  return WGSL_TEMPLATE_APPLY(shader, "quantization/subgroup_matrix_int8_matmul_nbits.wgsl.template",
                             WGSL_TEMPLATE_PARAMETER(has_a_row_sums, has_a_row_sums),
                             WGSL_TEMPLATE_PARAMETER(has_bias, has_bias_),
                             WGSL_TEMPLATE_PARAMETER(has_zero_points, has_zero_points_),
                             WGSL_TEMPLATE_PARAMETER(n_bits, nbits_),
                             WGSL_TEMPLATE_PARAMETER(output_type_i32, true),
                             WGSL_TEMPLATE_PARAMETER(sg_mat_k, config_.K),
                             WGSL_TEMPLATE_PARAMETER(sg_mat_m, config_.M),
                             WGSL_TEMPLATE_PARAMETER(sg_mat_n, config_.N),
                             WGSL_TEMPLATE_PARAMETER(subgroup_m_blocks, tile_m_ / (config_.M * kInt8Subgroups)),
                             WGSL_TEMPLATE_PARAMETER(tile_k, tile_k_),
                             WGSL_TEMPLATE_PARAMETER(tile_m, tile_m_),
                             WGSL_TEMPLATE_PARAMETER(tile_n, tile_n_),
                             WGSL_TEMPLATE_OPTIONAL_VARIABLE(bias, bias),
                             WGSL_TEMPLATE_VARIABLE(input_a, a),
                             WGSL_TEMPLATE_VARIABLE(input_b, b),
                             WGSL_TEMPLATE_VARIABLE(output, output),
                             WGSL_TEMPLATE_OPTIONAL_VARIABLE(row_sums_a, row_sums_a),
                             WGSL_TEMPLATE_VARIABLE(scales_a, scales_a),
                             WGSL_TEMPLATE_VARIABLE(scales_b, scales_b),
                             WGSL_TEMPLATE_OPTIONAL_VARIABLE(zero_points, zero_points));
}

// row_sums is written only if it is not null.
Status QuantizePrepackInt8Input(const Tensor* a, uint32_t M, uint32_t K, uint32_t padded_M,
                                const SubgroupMatrixConfig& config, onnxruntime::webgpu::ComputeContext& context,
                                Tensor& packed, Tensor& scales, Tensor* row_sums) {
  constexpr uint32_t kInt8PerWord = 4;
  constexpr int kAComponents = 4;  // The shader reads A as vec4.
  constexpr uint32_t kWorkgroupSize = 32;
  ORT_ENFORCE(K % config.K == 0 && padded_M % config.M == 0);
  const bool has_row_sums = row_sums != nullptr;
  SubgroupMatrixInt8PrepackProgram program{config.M, config.K, has_row_sums};
  program.SetWorkgroupSize(kWorkgroupSize);
  // One workgroup per row.
  program.SetDispatchGroupSize(M);
  packed = context.CreateGPUTensor(DataTypeImpl::GetType<uint32_t>(), TensorShape{padded_M, K / kInt8PerWord});
  scales = context.CreateGPUTensor(DataTypeImpl::GetType<float>(), TensorShape{M});
  program.AddInputs({{a, ProgramTensorMetadataDependency::Type, kAComponents}})
      .AddOutputs({{&packed, ProgramTensorMetadataDependency::None, 1},
                   {&scales, ProgramTensorMetadataDependency::None, 1}})
      .AddUniformVariables({{M}, {K}})
      .CacheHint(config.M, config.K, has_row_sums);
  if (has_row_sums) {
    *row_sums = context.CreateGPUTensor(DataTypeImpl::GetType<int32_t>(), TensorShape{M});
    program.AddOutput({row_sums, ProgramTensorMetadataDependency::None, 1});
  }
  return context.RunProgram(program);
}

}  // namespace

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
                                          Tensor* y) {
  ORT_ENFORCE(config.componentType == wgpu::SubgroupMatrixComponentType::I8 && config.Is(8, 16, 32) &&
                  block_size >= K && block_size % 32 == 0 &&
                  b->Shape() == TensorShape({N, 1, block_size * nbits / 8}),
              "Unsupported int8 subgroup matrix MatMulNBits.");
  const bool has_zero_points = zero_points != nullptr;
  const bool has_bias = bias != nullptr;
  const bool has_a_row_sums = Int8UsesARowSums(nbits, has_zero_points);
  const auto [tile_m, tile_n, tile_k, workgroup_size] = SelectInt8Tiling(config, M, K);
  const uint32_t num_N_tile = CeilDiv(N, tile_n);
  const uint32_t num_M_tile = CeilDiv(M, tile_m);

  Tensor a_packed;
  Tensor a_scales;
  Tensor a_row_sums;
  ORT_RETURN_IF_ERROR(QuantizePrepackInt8Input(a, M, K, num_M_tile * tile_m, config, context, a_packed, a_scales,
                                               has_a_row_sums ? &a_row_sums : nullptr));

  // On Intel, large M is split into even ranges of M-tiles when several N-tiles re-read A (see kInt8MaxSegmentABytes).
  uint32_t num_segments = 1;
  if (context.AdapterInfo().vendor == std::string_view{"intel"} && num_N_tile > 1) {
    const uint64_t max_segment_m_tiles =
        std::max(kInt8MinSegmentMTiles, kInt8MaxSegmentABytes / (uint64_t{tile_m} * K));
    num_segments = static_cast<uint32_t>(CeilDiv(uint64_t{num_M_tile}, max_segment_m_tiles));
  }
  const uint32_t m_tiles_per_segment = CeilDiv(num_M_tile, num_segments);

  constexpr uint32_t kU32Components = 4;
  const int input_b_components = static_cast<int>(nbits == 4 ? kU32Components : 2 * kU32Components);
  for (uint32_t m_tile_offset = 0; m_tile_offset < num_M_tile; m_tile_offset += m_tiles_per_segment) {
    const uint32_t segment_m_tiles = std::min(m_tiles_per_segment, num_M_tile - m_tile_offset);
    SubgroupMatrixInt8MatMulNBitsProgram program{nbits, config, tile_m, tile_n, tile_k, has_zero_points, has_bias};
    program.SetWorkgroupSize(workgroup_size);
    // The kernel indexes its subgroups with subgroup_id.
    program.SetUseSubgroupId(true);
    if (context.HasFeature(wgpu::FeatureName::SubgroupSizeControl)) {
      program.SetSubgroupSize(config.subgroupSize);
    }
    // The dispatch covers segment_m_tiles M-tiles from m_tile_offset; the num_M_tile uniform holds this count.
    program.SetDispatchGroupSize(num_N_tile, segment_m_tiles, 1);
    program.AddInputs({{&a_packed, ProgramTensorMetadataDependency::None, 1},
                       {b, ProgramTensorMetadataDependency::Type, input_b_components},
                       {scales, ProgramTensorMetadataDependency::Type, 1}})
        .AddUniformVariables({{M}, {N}, {K}, {zero_blocks_per_col}, {num_N_tile}, {segment_m_tiles}, {m_tile_offset}, {block_size}})
        .AddOutput({y, ProgramTensorMetadataDependency::Type, 1})
        .CacheHint(nbits, tile_m, tile_k, has_zero_points, has_bias);
    if (has_zero_points) {
      program.AddInput(
          {zero_points, ProgramTensorMetadataDependency::None, {(zero_points->Shape().Size() + 3) / 4}, 4});
    }
    if (has_bias) {
      program.AddInput({bias, ProgramTensorMetadataDependency::None});
    }
    program.AddInput({&a_scales, ProgramTensorMetadataDependency::None});
    if (has_a_row_sums) {
      program.AddInput({&a_row_sums, ProgramTensorMetadataDependency::None});
    }
    ORT_RETURN_IF_ERROR(context.RunProgram(program));
  }
  return Status::OK();
}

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
                                           std::optional<SubgroupMatrixConfig>& config) {
  config.reset();

  // One block per column, padded beyond K by less than K, which excludes block_size == K * N (one scale for the
  // whole matrix); the padding is never read. block_size 32 is left to the block-wise kernels.
  if (!((nbits == 4 || nbits == 8) && block_size != 32 && block_size >= K && block_size - K < K &&
        block_size % 32 == 0)) {
    return false;
  }

  // The kernel bounds-checks its write-out, so it does not constrain N.
  if (M < kMinMForTileOptimization || K % 32 != 0 || K > kInt8MaxK || batch_count != 1) {
    return false;
  }

  // Weight index 0 does not rule out stacked weights (QMoE passes them for its first expert), so B must have the
  // shape of one weight.
  if (b_shape != TensorShape({N, 1, block_size * nbits / 8})) {
    return false;
  }

  // A quantized to int8 matches accuracy level 4 only. The kernel indexes its subgroups with subgroup_id.
  if (accuracy_level != 4 || !context.HasFeature(wgpu::FeatureName::Subgroups) ||
      !context.HasWGSLLanguageFeature(wgpu::WGSLLanguageFeatureName::SubgroupId)) {
    return false;
  }

  constexpr auto kI8 = wgpu::SubgroupMatrixComponentType::I8;
  constexpr auto kI32 = wgpu::SubgroupMatrixComponentType::I32;
  config = SelectSubgroupMatrixConfig(context, {{kI8, kI32, 8, 16, 32, 32, true}});
  if (config.has_value() && !Int8FitsDeviceLimits(context, *config, M, N, K, block_size, nbits, is_fp16)) {
    config.reset();
  }
  return config.has_value();
}

}  // namespace webgpu
}  // namespace contrib
}  // namespace onnxruntime
