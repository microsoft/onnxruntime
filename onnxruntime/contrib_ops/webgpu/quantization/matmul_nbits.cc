// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <string>
#include <string_view>

#include "contrib_ops/cpu/quantization/matmul_nbits_helper.h"
#include "contrib_ops/webgpu/quantization/matmul_nbits.h"
#include "contrib_ops/webgpu/quantization/matmul_nbits_qlora.h"
#include "contrib_ops/webgpu/quantization/matmul_nbits_common.h"
#include "contrib_ops/webgpu/quantization/subgroup_matrix_int8_matmul_nbits.h"
#include "contrib_ops/webgpu/quantization/subgroup_matrix_matmul_nbits.h"
#include "contrib_ops/webgpu/quantization/dp4a_matmul_nbits.h"
#include "contrib_ops/webgpu/webgpu_contrib_kernels.h"
#include "core/providers/cpu/math/matmul_helper.h"
#include "core/providers/webgpu/math/matmul.h"
#include "core/providers/webgpu/shader_helper.h"
#include "core/providers/webgpu/webgpu_supported_types.h"
#include "core/providers/webgpu/webgpu_utils.h"

namespace onnxruntime {
namespace contrib {
namespace webgpu {

ONNX_OPERATOR_KERNEL_EX(MatMulNBits, kMSDomain, 1, kWebGpuExecutionProvider,
                        (*KernelDefBuilder::Create())
                            .TypeConstraint("T1", WebGpuSupportedFloatTypes())
                            .TypeConstraint("T2", DataTypeImpl::GetTensorType<uint8_t>())
                            .TypeConstraint("T3", DataTypeImpl::GetTensorType<uint8_t>())
                            .TypeConstraint("T4", DataTypeImpl::GetTensorType<int32_t>()),
                        MatMulNBits);

Status MatMulNBitsWideTileProgram::GenerateShaderCode(ShaderHelper& shader) const {
  const ShaderVariableHelper* bias = nullptr;
  const ShaderVariableHelper* weight_index_indirect = nullptr;
  const ShaderVariableHelper* zero_points = nullptr;
  const auto& a = shader.AddInput("input_a", ShaderUsage::UseValueTypeAlias | ShaderUsage::UseElementTypeAlias);
  const auto& b = shader.AddInput("input_b", ShaderUsage::UseValueTypeAlias | ShaderUsage::UseElementTypeAlias);
  const auto& scales = shader.AddInput("scales", ShaderUsage::UseValueTypeAlias | ShaderUsage::UseElementTypeAlias);
  if (has_zero_points_) {
    zero_points = &shader.AddInput("zero_points", ShaderUsage::UseValueTypeAlias | ShaderUsage::UseElementTypeAlias);
  }
  if (has_bias_) {
    bias = &shader.AddInput("bias", ShaderUsage::UseUniform);
  }
  if (has_weight_idx_indirect_) {
    weight_index_indirect = &shader.AddInput("weight_index_indirect", ShaderUsage::UseUniform);
  }
  if (has_qlora_up_) {
    const auto& lora_t = shader.AddInput("lora_t", ShaderUsage::UseElementTypeAlias);
    const auto& lora_b = shader.AddInput("lora_b", ShaderUsage::UseElementTypeAlias);
    const auto& lora_b_scales = shader.AddInput("lora_b_scales");
    ORT_RETURN_IF_ERROR(GenerateQLoRAUp(shader, lora_t, lora_b, lora_b_scales, acc_f32_));
  }
  const auto& output = shader.AddOutput("output", ShaderUsage::UseValueTypeAlias | ShaderUsage::UseElementTypeAlias);

  const uint32_t workgroup_size = WorkgroupSizeX() * WorkgroupSizeY() * WorkgroupSizeZ();
  ORT_ENFORCE(tile_n_ == workgroup_size, "tile_n must be workgroup_size.");
  ORT_ENFORCE(tile_m_ % (workgroup_size / 8) == 0, "tile_m must be a multiple of workgroup_size / 8.");
  ORT_ENFORCE(nbits_ == 2 || nbits_ == 4 || nbits_ == 8, "Only 2/4/8 bits are supported for webgpu matmulnbits.");

  return WGSL_TEMPLATE_APPLY(
      shader, "quantization/matmul_nbits_wide_tile.wgsl.template", WGSL_TEMPLATE_PARAMETER(acc_f32, acc_f32_),
      WGSL_TEMPLATE_PARAMETER(has_bias, has_bias_), WGSL_TEMPLATE_PARAMETER(has_qlora_up, has_qlora_up_),
      WGSL_TEMPLATE_PARAMETER(has_weight_idx, has_weight_idx_),
      WGSL_TEMPLATE_PARAMETER(has_weight_idx_indirect, has_weight_idx_indirect_),
      WGSL_TEMPLATE_PARAMETER(has_zero_points, has_zero_points_), WGSL_TEMPLATE_PARAMETER(nbits, nbits_),
      WGSL_TEMPLATE_PARAMETER(subgroup_min_size, subgroup_min_size_), WGSL_TEMPLATE_PARAMETER(tile_m, tile_m_),
      WGSL_TEMPLATE_PARAMETER(tile_n, tile_n_), WGSL_TEMPLATE_VARIABLE(a, a), WGSL_TEMPLATE_VARIABLE(b, b),
      WGSL_TEMPLATE_OPTIONAL_VARIABLE(bias, bias),
      WGSL_TEMPLATE_VARIABLE(output, output), WGSL_TEMPLATE_VARIABLE(scales, scales),
      WGSL_TEMPLATE_OPTIONAL_VARIABLE(weight_index_indirect, weight_index_indirect),
      WGSL_TEMPLATE_OPTIONAL_VARIABLE(zero_points, zero_points));
}

// Uses the same K-parallel reduction strategy as DP4AMatMulNBitsKParallelProgram.
Status MatMulNBitsProgram::GenerateShaderCode(ShaderHelper& shader) const {
  const ShaderVariableHelper* bias = nullptr;
  const ShaderVariableHelper* weight_index_indirect = nullptr;
  const ShaderVariableHelper* zero_points = nullptr;
  const auto& a = shader.AddInput("input_a", ShaderUsage::UseValueTypeAlias);
  const auto& b = shader.AddInput("input_b");
  const auto& scales_b = shader.AddInput("scales_b");
  if (has_zero_points_) {
    zero_points = &shader.AddInput("zero_points", ShaderUsage::UseUniform);
  }
  if (has_bias_) {
    bias = &shader.AddInput("bias", ShaderUsage::UseUniform);
  }
  if (has_weight_idx_indirect_) {
    weight_index_indirect = &shader.AddInput("weight_index_indirect", ShaderUsage::UseUniform);
  }
  if (has_qlora_up_) {
    const auto& lora_t = shader.AddInput("lora_t", ShaderUsage::UseElementTypeAlias);
    const auto& lora_b = shader.AddInput("lora_b", ShaderUsage::UseElementTypeAlias);
    const auto& lora_b_scales = shader.AddInput("lora_b_scales");
    ORT_RETURN_IF_ERROR(GenerateQLoRAUp(shader, lora_t, lora_b, lora_b_scales, acc_f32_));
  }
  const auto& output = shader.AddOutput("output", ShaderUsage::UseElementTypeAlias);
  if (has_qlora_down_) {
    const auto& lora_at = shader.AddInput("lora_at");
    const auto& lora_a_scales = shader.AddInput("lora_a_scales");
    const auto& lora_down = shader.AddOutput("lora_down", ShaderUsage::UseElementTypeAlias);
    ORT_RETURN_IF_ERROR(GenerateQLoRADown(shader, a, lora_at, lora_a_scales, lora_down,
                                          qlora_down_subgroups_));
  }

  const uint32_t components_a = a.NumComponents();
  const uint32_t components_b = b.NumComponents() / 4;  // b is stored as uint32 which includes 4 uint8.
  const uint32_t tile_size_k_vec = tile_size_k_vec_;
  const uint32_t elements_in_value_b = components_b * (32 / nbits_);
  const uint32_t tile_size_k = tile_size_k_vec * elements_in_value_b;
  const uint32_t a_length_per_tile = tile_size_k / components_a;
  uint32_t sub_tile_count = WorkgroupSizeX() / tile_size_k_vec;

  return WGSL_TEMPLATE_APPLY(
      shader, "quantization/matmul_nbits.wgsl.template", WGSL_TEMPLATE_PARAMETER(a_length_per_tile, a_length_per_tile),
      WGSL_TEMPLATE_PARAMETER(acc_f32, acc_f32_), WGSL_TEMPLATE_PARAMETER(broadcast_a_row, broadcast_a_row_),
      WGSL_TEMPLATE_PARAMETER(component_a, components_a), WGSL_TEMPLATE_PARAMETER(component_b, components_b),
      WGSL_TEMPLATE_PARAMETER(elements_in_value_b, elements_in_value_b), WGSL_TEMPLATE_PARAMETER(has_bias, has_bias_),
      WGSL_TEMPLATE_PARAMETER(has_qlora_up, has_qlora_up_), WGSL_TEMPLATE_PARAMETER(has_weight_idx, has_weight_idx_),
      WGSL_TEMPLATE_PARAMETER(has_weight_idx_indirect, has_weight_idx_indirect_),
      WGSL_TEMPLATE_PARAMETER(has_zero_points, has_zero_points_), WGSL_TEMPLATE_PARAMETER(n_bits, nbits_),
      WGSL_TEMPLATE_PARAMETER(output_type_i32, false),
      WGSL_TEMPLATE_PARAMETER(single_scale_weights, single_scale_weights_),
      WGSL_TEMPLATE_PARAMETER(sub_tile_count, sub_tile_count), WGSL_TEMPLATE_PARAMETER(tile_size, tile_size_),
      WGSL_TEMPLATE_PARAMETER(tile_size_k, tile_size_k), WGSL_TEMPLATE_PARAMETER(tile_size_k_vec, tile_size_k_vec),
      WGSL_TEMPLATE_VARIABLE(a, a), WGSL_TEMPLATE_VARIABLE(b, b),
      WGSL_TEMPLATE_OPTIONAL_VARIABLE(bias, bias),
      WGSL_TEMPLATE_VARIABLE(output, output),
      WGSL_TEMPLATE_VARIABLE(scales_b, scales_b),
      WGSL_TEMPLATE_OPTIONAL_VARIABLE(weight_index_indirect, weight_index_indirect),
      WGSL_TEMPLATE_OPTIONAL_VARIABLE(zero_points, zero_points));
}

Status MatMulNBitsSmallMProgram::GenerateShaderCode(ShaderHelper& shader) const {
  const ShaderVariableHelper* bias = nullptr;
  const ShaderVariableHelper* zero_points = nullptr;
  const auto& a = shader.AddInput("input_a", ShaderUsage::UseValueTypeAlias);
  const auto& b = shader.AddInput("input_b");
  const auto& scales_b = shader.AddInput("scales_b");
  if (has_zero_points_) {
    zero_points = &shader.AddInput("zero_points", ShaderUsage::UseUniform);
  }
  if (has_bias_) {
    bias = &shader.AddInput("bias", ShaderUsage::UseUniform);
  }
  const auto& output = shader.AddOutput("output", ShaderUsage::UseElementTypeAlias);
  ORT_RETURN_IF_NOT(WorkgroupSizeX() % lane_cols_ == 0, "workgroup size must be a multiple of lane_cols");
  return WGSL_TEMPLATE_APPLY(
      shader, "quantization/matmul_nbits_small_m.wgsl.template", WGSL_TEMPLATE_PARAMETER(acc_f32, acc_f32_),
      WGSL_TEMPLATE_PARAMETER(cols_per_lane, cols_per_lane_), WGSL_TEMPLATE_PARAMETER(fast_dequant, fast_dequant_),
      WGSL_TEMPLATE_PARAMETER(has_bias, has_bias_), WGSL_TEMPLATE_PARAMETER(has_weight_idx, has_weight_idx_),
      WGSL_TEMPLATE_PARAMETER(has_zero_points, has_zero_points_), WGSL_TEMPLATE_PARAMETER(lane_cols, lane_cols_),
      WGSL_TEMPLATE_PARAMETER(n_bits, 4), WGSL_TEMPLATE_PARAMETER(output_type_i32, false),
      WGSL_TEMPLATE_PARAMETER(tile_m, tile_m_), WGSL_TEMPLATE_VARIABLE(a, a), WGSL_TEMPLATE_VARIABLE(b, b),
      WGSL_TEMPLATE_OPTIONAL_VARIABLE(bias, bias),
      WGSL_TEMPLATE_VARIABLE(output, output), WGSL_TEMPLATE_VARIABLE(scales_b, scales_b),
      WGSL_TEMPLATE_OPTIONAL_VARIABLE(zero_points, zero_points));
}

bool CanApplyWideTileMatMulNBits(uint32_t M,
                                 uint32_t K,
                                 uint32_t block_size,
                                 int64_t nbits,
                                 bool has_weight_idx_indirect,
                                 uint32_t components_a,
                                 uint32_t components_b) {
  if (has_weight_idx_indirect || block_size != 32 || (nbits != 2 && nbits != 4 && nbits != 8) ||
      M < kMinMForTileOptimization) {
    return false;
  }

  if (components_a == 0) {
    components_a = GetMaxComponents(K);
  }
  if (components_b == 0) {
    const uint32_t blob_size = (block_size / 8) * static_cast<uint32_t>(nbits);
    const uint32_t blob_size_in_words = blob_size / 4;
    components_b = GetMaxComponents(blob_size_in_words);
  }

  return components_a == 4 && components_b == (nbits == 2 ? 2u : 4u);
}

namespace {

// Shape of the small M program. Up to M = 4 a lane computes one column and 256 lanes split K 32 ways for 8
// columns. From M = 5 the multiply adds dominate so a lane computes two columns that share every load of A with
// 128 lanes in 8 groups of 2 columns and K split 16 ways. Two columns need more registers with FP32 accumulation so
// Apple then keeps one column and so do FP16 inputs on every GPU but NVIDIA. Measured on an M5 Max and an RTX 5080
// and an Arc B580.
struct SmallMConfig {
  uint32_t workgroup_size;
  uint32_t lane_cols;
  uint32_t cols_per_lane;
};

SmallMConfig GetSmallMConfig(uint32_t M, bool one_column) {
  return M <= 4 || one_column ? SmallMConfig{256, 8, 1} : SmallMConfig{128, 8, 2};
}

bool CanApplySmallMMatMulNBitsFormat(uint32_t M, uint32_t dispatch_M, uint32_t K, uint32_t block_size, int64_t nbits,
                                     bool has_weight_idx_indirect, bool has_qlora, bool single_scale_weights) {
  return M >= 2 && M == dispatch_M && nbits == 4 && block_size == 32 && K % 32 == 0 &&
         !has_weight_idx_indirect && !has_qlora && !single_scale_weights;
}

bool CanApplySmallMMatMulNBits(uint32_t M, uint32_t dispatch_M, uint32_t K, uint32_t block_size, int64_t nbits,
                               bool has_weight_idx_indirect, bool has_qlora, bool single_scale_weights) {
  return M <= kSmallMMaxM &&
         CanApplySmallMMatMulNBitsFormat(M, dispatch_M, K, block_size, nbits, has_weight_idx_indirect, has_qlora,
                                         single_scale_weights);
}

// When WideTile would otherwise be selected (no SubgroupMatrix/DP4A), prefer M-tiled SmallM
// for intermediate M (up to 3/4 of WideTile's M tile: <=24 for FP16, <=12 for FP32) where
// WideTile wastes work on empty rows, or for narrow N (up to 2 WideTile M tiles) where
// WideTile's 128-column tile launches too few workgroups to occupy the GPU.
bool ShouldPreferTiledSmallMOverWideTile(uint32_t batch_count, uint32_t M, uint32_t dispatch_M, uint32_t N,
                                         uint32_t K, uint32_t block_size, int64_t nbits, bool is_f16,
                                         bool has_weight_idx_indirect, bool has_qlora, bool single_scale_weights) {
  if (M <= kSmallMMaxM ||
      !CanApplySmallMMatMulNBitsFormat(M, dispatch_M, K, block_size, nbits, has_weight_idx_indirect, has_qlora,
                                       single_scale_weights)) {
    return false;
  }
  const uint32_t wide_tile_m = is_f16 ? 32u : 16u;
  const uint32_t max_tiled_m = (wide_tile_m * 3u) / 4u;
  if (M <= max_tiled_m) {
    return true;
  }
  const uint32_t max_narrow_m = wide_tile_m * 2u;
  if (M > max_narrow_m || batch_count >= 32u) {
    return false;
  }
  const uint64_t wide_workgroups =
      static_cast<uint64_t>(CeilDiv(N, 128u)) * CeilDiv(M, wide_tile_m) * batch_count;
  return wide_workgroups < 32u;
}

Status ApplySmallMMatMulNBits(const Tensor* a, const Tensor* b, const Tensor* scales, const Tensor* zero_points,
                              const Tensor* bias, uint32_t batch_count, uint32_t M, uint32_t N, uint32_t K,
                              uint32_t zero_blocks_per_col, onnxruntime::webgpu::ComputeContext& context, Tensor* y,
                              uint32_t weight_index, bool acc_f32) {
  const bool has_zero_points = zero_points != nullptr;
  const bool has_bias = bias != nullptr;
  const bool has_weight_idx = weight_index > 0;
  const bool fast_dequant = a->DataType() == DataTypeImpl::GetType<MLFloat16>();
  const auto vendor = std::string_view{context.AdapterInfo().vendor};
  const bool one_column = acc_f32 && (vendor == "apple" || (fast_dequant && vendor != "nvidia"));
  const uint32_t num_M_tile = CeilDiv(M, kSmallMMaxM);
  const uint32_t tile_m = CeilDiv(M, num_M_tile);
  const SmallMConfig c = GetSmallMConfig(tile_m, one_column);
  const uint32_t n_blocks = K / 32;
  const uint32_t num_N_tile = CeilDiv(N, c.lane_cols * c.cols_per_lane);

  MatMulNBitsSmallMProgram program{tile_m, c.lane_cols, c.cols_per_lane, fast_dequant,
                                   has_zero_points, has_bias, has_weight_idx, acc_f32};
  program.SetWorkgroupSize(c.workgroup_size);
  program.SetDispatchGroupSize(num_N_tile, num_M_tile, batch_count);
  program.AddInputs({{a, ProgramTensorMetadataDependency::Type, 4},
                     {b, ProgramTensorMetadataDependency::Type, 16},
                     {scales, ProgramTensorMetadataDependency::Type}});
  if (has_zero_points) {
    program.AddInput({zero_points, ProgramTensorMetadataDependency::None, {(zero_points->Shape().Size() + 3) / 4}, 4});
  }
  if (has_bias) {
    program.AddInput({bias, ProgramTensorMetadataDependency::None});
  }
  program.AddOutput({y, ProgramTensorMetadataDependency::Type});
  program.AddUniformVariables({{M},
                               {N},
                               {K / 4},
                               {n_blocks},
                               {zero_blocks_per_col},
                               {num_N_tile},
                               {num_M_tile},
                               {batch_count},
                               {weight_index}});
  program.CacheHint(tile_m, c.lane_cols, c.cols_per_lane, fast_dequant, has_zero_points, has_bias,
                    has_weight_idx, acc_f32);
  return context.RunProgram(program);
}

Status ApplyWideTileMatMulNBits(const Tensor* a, const Tensor* b, const Tensor* scales,
                                const Tensor* zero_points, const Tensor* bias,
                                uint32_t batch_count, uint32_t dispatch_M, uint32_t N, uint32_t K,
                                uint32_t block_size, uint32_t zero_blocks_per_col, uint32_t nbits,
                                onnxruntime::webgpu::ComputeContext& context, Tensor* y,
                                uint32_t weight_index, const Tensor* weight_index_indirect,
                                const Tensor* lora_t, const Tensor* lora_b, const Tensor* lora_b_scales) {
  const bool has_zero_points = zero_points != nullptr;
  const bool has_bias = bias != nullptr;
  const bool has_weight_idx_indirect = weight_index_indirect != nullptr;
  const bool has_weight_idx = weight_index > 0 || has_weight_idx_indirect;
  const bool has_qlora_up = lora_t != nullptr;
  const bool acc_f32 = context.EnableMatmulFp32Accumulation();
  const uint32_t block_size_per_col = block_size == K * N ? K : block_size;
  const uint32_t n_blocks_per_col = CeilDiv(K, block_size_per_col);
  const uint32_t blob_size = (block_size_per_col / 8) * nbits;
  const uint32_t components_a = GetMaxComponents(K);
  const uint32_t components_b = GetMaxComponents(blob_size / 4);

  constexpr uint32_t workgroup_size = 128;
  constexpr uint32_t tile_n = workgroup_size;
  const bool is_f16 = a->DataType() == DataTypeImpl::GetType<MLFloat16>();
  const uint32_t tile_m = is_f16 ? 2 * workgroup_size / 8 : workgroup_size / 8;
  const uint32_t num_N_tile = CeilDiv(N, tile_n);
  const uint32_t num_M_tile = CeilDiv(dispatch_M, tile_m);

  const bool is_nvidia = context.AdapterInfo().vendor == std::string_view{"nvidia"};

  // The template shuffles tile_m lanes in bands of subgroup_min_size when that's a
  // width it supports; otherwise (including when Subgroups isn't supported) it falls
  // back to a direct reduction.
  // NOTE: NVIDIA GPUs prefer direct reduction.
  const uint32_t subgroup_min_size = (context.HasFeature(wgpu::FeatureName::Subgroups) && !is_nvidia)
                                         ? context.AdapterInfo().subgroupMinSize
                                         : 0u;

  MatMulNBitsWideTileProgram program{has_zero_points, has_bias, has_weight_idx, has_weight_idx_indirect,
                                     tile_m, tile_n, nbits, subgroup_min_size, acc_f32, has_qlora_up};
  program.SetWorkgroupSize(workgroup_size);
  program.SetDispatchGroupSize(num_N_tile, num_M_tile, batch_count);

  constexpr uint32_t kU32Components = 4;
  const uint32_t components_b_with_u32 = components_b * kU32Components;
  const uint32_t K_of_b = n_blocks_per_col * blob_size / components_b_with_u32;
  const uint32_t K_of_a = K / components_a;

  program.AddInput({a,
                    ProgramTensorMetadataDependency::TypeAndRank,
                    onnxruntime::narrow<int>(components_a)});
  program.AddInput({b,
                    ProgramTensorMetadataDependency::TypeAndRank,
                    onnxruntime::narrow<int>(components_b_with_u32)});
  program.AddInput({scales, ProgramTensorMetadataDependency::TypeAndRank});
  if (has_zero_points) {
    program.AddInput({zero_points,
                      ProgramTensorMetadataDependency::TypeAndRank,
                      {CeilDiv(zero_points->Shape().Size(), static_cast<int64_t>(4))},
                      4});
  }
  if (has_bias) {
    program.AddInput({bias, ProgramTensorMetadataDependency::None});
  }
  if (has_weight_idx_indirect) {
    program.AddInput({weight_index_indirect, ProgramTensorMetadataDependency::None});
  }
  program.AddOutput({y, ProgramTensorMetadataDependency::TypeAndRank, 1});
  program.AddUniformVariables({{batch_count},
                               {dispatch_M},
                               {N},
                               {K_of_a},
                               {K_of_b},
                               {n_blocks_per_col},
                               {zero_blocks_per_col},
                               {num_N_tile},
                               {num_M_tile},
                               {weight_index}});
  program.CacheHint(nbits, has_zero_points, has_bias, has_weight_idx, has_weight_idx_indirect, subgroup_min_size,
                    acc_f32, has_qlora_up);

  if (has_qlora_up) {
    program.AddInput({lora_t, ProgramTensorMetadataDependency::Type, 4});
    program.AddInput({lora_b, ProgramTensorMetadataDependency::Type, 16});
    program.AddInput({lora_b_scales, ProgramTensorMetadataDependency::Type});
  }

  return context.RunProgram(program);
}

}  // namespace

Status MatMulNBits::ComputeInternal(onnxruntime::webgpu::ComputeContext& context) const {
  const Tensor* a = context.Input(0);
  const Tensor* b = context.Input(1);
  const Tensor* scales = context.Input(2);
  const Tensor* zero_points = context.Input(3);
  const Tensor* g_idx = context.Input(4);
  const Tensor* bias = context.Input(5);

  const bool empty_weights = b->Shape().Size() == 0;
  if (empty_weights) {
    ORT_RETURN_IF_ERROR(matmul_nbits_helper::CheckEmptyInputs(*b, bias, N_, K_, block_size_, bits_,
                                                              Info().GetAttrOrDefault<int64_t>("weight_prepacked", 0)));
  } else {
    ORT_ENFORCE(g_idx == nullptr, "group_idx as input is not supported yet.");
    if (zero_points != nullptr) {
      ORT_ENFORCE(zero_points->DataType() == DataTypeImpl::GetType<uint8_t>(),
                  "Currently, only uint8 is supported for zero points, but got ", zero_points->DataType());
    }
  }

  MatMulComputeHelper helper;
  TensorShape b_shape({N_, K_});
  ORT_RETURN_IF_ERROR(helper.Compute(a->Shape(), b_shape, false, true));
  auto output_shape = helper.OutputShape();
  Tensor* y = context.Output(0, output_shape);
  const uint32_t data_size = onnxruntime::narrow<uint32_t>(y->Shape().Size());
  if (data_size == 0) {
    return Status::OK();
  }

  return ApplyMatMulNBits(a, b, scales, zero_points, bias, K_, N_, block_size_, accuracy_level_, bits_, context, y, 0);
}

/**
 * @brief Applies a quantized matrix multiplication using N-bit precision.
 *
 * This function computes the matrix multiplication of the quantized tensor inputs with multiple
 * optional optimizations tailored to the GPU backend. Depending on the provided parameters and GPU
 * capabilities, it selects one of several optimized kernels (such as subgroup matrix multiplication,
 * DP4A, wide tile programs, or the default matmul program) to perform the computation.
 * It can be called by the MatMulNBits operator or directly for custom scenarios like QMoe.
 *
 * @param a              Pointer to the left-hand side (activation) tensor.
 * @param b              Pointer to the quantized weight tensor.
 *                       b has the shape (N, k_blocks, blob_size) or (weight_batch, N, k_blocks, blob_size)
 * @param scales         Pointer to the tensor containing scaling factors for quantization.
 *                       scales has the shape (N) or (weight_batch, N)
 * @param zero_points    Pointer to the zero-point tensor for quantization; must be of type uint8 if provided.
 *                       weight_index > 0 is only supported when zero_points is nullptr.
 * @param bias           Pointer to the bias tensor; optional.
 * @param K_op           The K dimension of the operation (number of columns in 'a' and rows in 'b' before
 * quantization).
 * @param N_op           The N dimension of the operation (number of columns in 'b').
 * @param block_size_op  The block size used for quantization partitioning.
 * @param accuracy_level Accuracy level influencing the choice of optimized kernel.
 * @param nbits          Number of bits used for quantization.
 * @param weight_index   Index of the weight matrix in case of stacked weights; defaults to 0.
 * @param context        Compute context for WebGPU, providing device-specific information and execution facilities.
 * @param y              Pointer to the output tensor that will hold the result.
 *
 * @return Status indicating whether the operation was successful or if an error occurred.
 *
 * @note Special optimizations are considered:
 *       - Subgroup matrix multiplication for GPUs with supported configs.
 *       - DP4A-based multiplication on FP32-only GPUs for specific dimensions and conditions.
 *       - A wide tile program is used when block size, component count, and other criteria are met.
 *       - Otherwise, a default matmul program is used.
 */
Status ApplyMatMulNBits(const Tensor* a, const Tensor* b, const Tensor* scales, const Tensor* zero_points,
                        const Tensor* bias, int64_t K_op, int64_t N_op, int64_t block_size_op, int64_t accuracy_level,
                        int64_t nbits, onnxruntime::webgpu::ComputeContext& context, Tensor* y,
                        const uint32_t weight_index, const Tensor* weight_index_indirect, uint32_t override_M,
                        DP4AQuantizedInput* quantized_input,
                        const Tensor* lora_t, const Tensor* lora_b, const Tensor* lora_a_transposed,
                        Tensor* lora_a_output, const Tensor* lora_b_scales, const Tensor* lora_a_scales,
                        bool active_qlora_base) {
  TensorShape b_shape({N_op, K_op});
  MatMulComputeHelper helper;
  ORT_RETURN_IF_ERROR(helper.Compute(a->Shape(), b_shape, false, true));

  if (b->Shape().Size() == 0) {
    ORT_RETURN_IF_ERROR(matmul_nbits_helper::CheckEmptyInputs(*b, bias, N_op, K_op, block_size_op, nbits, 0));
    if (y->Shape().Size() == 0) return Status::OK();
    // Shared by standalone MatMulNBits and fused QKV/MLP fallbacks. Record a
    // fill dispatch so capture replay overwrites the output without reading A
    // or unused quantization parameters. The fill uses [batch, row, column].
    auto program = CreateMatMulFillBiasOrZeroBeforeSplitKProgram(
        bias, y, false, 1.0f, 1, TensorShape({1, y->Shape().Size() / N_op, N_op}));
    return context.RunProgram(program);
  }

  const bool has_qlora_up = lora_t != nullptr;
  const bool has_qlora_down = lora_a_transposed != nullptr;
  const bool has_bias = bias != nullptr;
  const bool has_weight_idx_indirect = weight_index_indirect != nullptr;
  const bool has_weight_idx = weight_index > 0 || has_weight_idx_indirect;
  const bool has_zero_points = zero_points != nullptr;
  if (has_zero_points) {
    ORT_ENFORCE(zero_points->DataType() == DataTypeImpl::GetType<uint8_t>(),
                "Currently, only uint8 is supported for zero points, but got ", zero_points->DataType());
  }

  const uint32_t batch_count = onnxruntime::narrow<uint32_t>(helper.OutputOffsets().size());
  const uint32_t M = onnxruntime::narrow<uint32_t>(helper.M());
  const uint32_t dispatch_M = (override_M > 0) ? override_M : M;
  const bool broadcast_a = dispatch_M > M;
  const uint32_t N = onnxruntime::narrow<uint32_t>(helper.N());
  const uint32_t K = onnxruntime::narrow<uint32_t>(helper.K());
  const uint32_t block_size = onnxruntime::narrow<uint32_t>(block_size_op);
  ORT_RETURN_IF_NOT(!has_qlora_down ||
                        (lora_a_output != nullptr && lora_a_scales != nullptr && !has_qlora_up &&
                         M > 0 && dispatch_M == M &&
                         a->Shape().Size() == static_cast<int64_t>(batch_count) * M * K &&
                         lora_a_output->Shape().Size() == static_cast<int64_t>(batch_count) * M * 32 &&
                         nbits == 4 && block_size == 32),
                    "Unsupported joint QLoRA projection.");

  // Special case matrix used by bitnets where there is a single scale for the entire
  const bool single_scale_weights = (block_size == K * N);
  const uint32_t block_size_per_col = single_scale_weights ? K : block_size;
  const uint32_t n_blocks_per_col = (K + block_size_per_col - 1) / block_size_per_col;
  const uint32_t blob_size = (block_size_per_col / 8) * static_cast<uint32_t>(nbits);
  const uint32_t blob_size_in_words = blob_size / 4;
  const uint32_t components_a = GetMaxComponents(K);
  const uint32_t components_b = GetMaxComponents(blob_size_in_words);
  // zero_points has shape[N * CeilDiv(n_blocks_per_col * bits, 8)].
  // The shader uses a flat linear index to address individual n-bit zero point values.
  // Since each column's zero points are byte-aligned in the packed buffer, we must round
  // n_blocks_per_col up to the next multiple of (8/nbits) — the number of zero point
  // values per byte — so that the linear stride correctly skips byte-boundary padding.
  const uint32_t zp_elements_per_byte = 8 / static_cast<uint32_t>(nbits);
  uint32_t zero_blocks_per_col =
      (n_blocks_per_col + zp_elements_per_byte - 1) / zp_elements_per_byte * zp_elements_per_byte;

  // Stacked QMoE expert weights hold the scales of several matrices.
  const bool single_weight_matrix =
      !has_weight_idx && scales->Shape().Size() == static_cast<int64_t>(N) * n_blocks_per_col;

  // Experimental dawn support for int8 subgroup matrix matmul with per-channel weights. For N <= 32 and K >= 2048
  // (where DP4A splits K), the int8 kernel runs too few workgroups and is slower than DP4A up to M = 128.
  std::optional<SubgroupMatrixConfig> int8_subgroup_matrix_config;
  const bool narrow_n_prefers_dp4a =
      N <= 32 && K >= 2048 && M <= 128 &&
      CanApplyDP4AMatrixMatMulNBits(context, accuracy_level, block_size, N, K, static_cast<uint32_t>(nbits),
                                    components_a, M, has_weight_idx_indirect, y, single_weight_matrix);
  if (!has_qlora_down && !has_qlora_up && !has_weight_idx && !narrow_n_prefers_dp4a &&
      CanApplySubgroupMatrixInt8MatMulNBits(context, accuracy_level, block_size, batch_count, M, N, K,
                                            static_cast<uint32_t>(nbits),
                                            y->DataType() == DataTypeImpl::GetType<MLFloat16>(), b->Shape(),
                                            int8_subgroup_matrix_config)) {
    return ApplySubgroupMatrixInt8MatMulNBits(a, b, scales, zero_points, bias, M, N, K, block_size,
                                              static_cast<uint32_t>(nbits), zero_blocks_per_col,
                                              *int8_subgroup_matrix_config, context, y);
  }

  // apple|intel - Experimental dawn support for subgroup matrix matmul.
  std::optional<SubgroupMatrixConfig> subgroup_matrix_config;
  const bool use_subgroup_matrix =
      !has_qlora_down &&
      CanApplySubgroupMatrixMatMulNBits(context, block_size, batch_count, N, K,
                                        static_cast<uint32_t>(nbits),
                                        y->DataType() == DataTypeImpl::GetType<MLFloat16>(),
                                        subgroup_matrix_config, M, has_weight_idx_indirect);

  // Two to eight rows take one pass over the weights for all rows in place of the subgroup matrix or DP4A or generic
  // programs. It was faster than DP4A on the NVIDIA and Intel GPUs measured and keeps A in floating point. It sums
  // in f32 where it replaces DP4A or an f32 subgroup matrix program so that it is not less accurate than them. FP32
  // inputs with two or three rows stay on DP4A on NVIDIA since two rows were slower than DP4A with D3D12.
  const bool replaces_dp4a =
      !use_subgroup_matrix &&
      CanApplyDP4AMatrixMatMulNBits(context, accuracy_level, block_size, N, K, static_cast<uint32_t>(nbits),
                                    components_a, M, has_weight_idx_indirect, y, single_weight_matrix);
  const bool is_fp32 = y->IsDataType<float>();
  const bool keep_dp4a = replaces_dp4a && is_fp32 && M < kMinMForTileOptimization &&
                         context.AdapterInfo().vendor == std::string_view{"nvidia"};
  if (!keep_dp4a &&
      CanApplySmallMMatMulNBits(M, dispatch_M, K, block_size, nbits, has_weight_idx_indirect,
                                has_qlora_down || has_qlora_up, single_scale_weights)) {
    const bool acc_f32 =
        is_fp32 || context.EnableMatmulFp32Accumulation() || replaces_dp4a ||
        (use_subgroup_matrix &&
         subgroup_matrix_config->resultComponentType == wgpu::SubgroupMatrixComponentType::F32);
    return ApplySmallMMatMulNBits(a, b, scales, zero_points, bias, batch_count, M, N, K, zero_blocks_per_col, context,
                                  y, weight_index, acc_f32);
  }

  if (use_subgroup_matrix) {
    return ApplySubgroupMatrixMatMulNBits(a, b, scales, zero_points, bias, M, N, K, static_cast<uint32_t>(nbits),
                                          zero_blocks_per_col, *subgroup_matrix_config, context, y, weight_index,
                                          weight_index_indirect, nullptr, lora_t, lora_b, lora_b_scales);
  }

  // On Intel, input quantization plus the DP4A dispatch is slower for small standalone FP16 decode projections.
  const bool prefer_float_decode = !active_qlora_base && !has_qlora_up && M == 1 && dispatch_M == 1 &&
                                   K <= 4096 && nbits == 4 && block_size == 32 && y->IsDataType<MLFloat16>() &&
                                   context.AdapterInfo().vendor == std::string_view{"intel"};
  // On FP32 only GPUs and Qualcomm GPUs, integer math is faster than FP32 therefore always use DP4A independent of
  // length of M. DP4A Q2 path now supports custom zero points via a 1024-entry LUT (4 zero-point sections × 256 byte
  // values).
  if (!has_qlora_down && !prefer_float_decode &&
      CanApplyDP4AMatrixMatMulNBits(context, accuracy_level, block_size, N, K, static_cast<uint32_t>(nbits),
                                    components_a, M, has_weight_idx_indirect, y, single_weight_matrix)) {
    return ApplyDP4AMatrixMatMulNBits(a, b, scales, zero_points, bias, batch_count, M, dispatch_M, N, K, block_size,
                                      zero_blocks_per_col, kMinMForTileOptimization, static_cast<uint32_t>(nbits),
                                      context, y, weight_index, weight_index_indirect, quantized_input, lora_t, lora_b,
                                      nullptr, nullptr, lora_b_scales);
  }

  // This program is optimized for FP32/FP16 Block32 prefill.
  if (!has_qlora_down && CanApplyWideTileMatMulNBits(M, K, block_size, nbits, has_weight_idx_indirect,
                                                     components_a, components_b)) {
    const bool is_f16 = a->DataType() == DataTypeImpl::GetType<MLFloat16>();
    if (ShouldPreferTiledSmallMOverWideTile(batch_count, M, dispatch_M, N, K, block_size, nbits, is_f16,
                                            has_weight_idx_indirect, has_qlora_down || has_qlora_up,
                                            single_scale_weights)) {
      const bool acc_f32 = is_fp32 || context.EnableMatmulFp32Accumulation();
      return ApplySmallMMatMulNBits(a, b, scales, zero_points, bias, batch_count, M, N, K, zero_blocks_per_col,
                                    context, y, weight_index, acc_f32);
    }
    return ApplyWideTileMatMulNBits(a, b, scales, zero_points, bias, batch_count, dispatch_M, N, K,
                                    block_size, zero_blocks_per_col, static_cast<uint32_t>(nbits),
                                    context, y, weight_index, weight_index_indirect, lora_t, lora_b, lora_b_scales);
  }

  const bool acc_f32 = context.EnableMatmulFp32Accumulation();

  // Use tile_size_k_vec=32 by default for better K-dimension parallelism.
  // Intel devices use 16 as they have different subgroup/cache characteristics.
  const uint32_t tile_size_k_vec = (context.AdapterInfo().vendor == std::string_view{"intel"}) ? 16u : 32u;

  constexpr uint32_t workgroup_size = 128;
  constexpr uint32_t tile_size = 8;
  constexpr uint32_t kU32Components = 4;
  uint32_t components_b_with_u32 = components_b * kU32Components;
  uint32_t K_of_b = (n_blocks_per_col * blob_size) / components_b_with_u32;
  // The decode reduction assigns two ranks to each 32-lane subgroup. Devices
  // with a variable subgroup range must explicitly request that width.
  const auto& adapter = context.AdapterInfo();
  const bool fixed_subgroup_32 = adapter.subgroupMinSize == 32 && adapter.subgroupMaxSize == 32;
  const bool request_subgroup_32 = has_qlora_down && !fixed_subgroup_32 &&
                                   context.HasFeature(wgpu::FeatureName::SubgroupSizeControl) &&
                                   adapter.subgroupMinSize <= 32 && adapter.subgroupMaxSize >= 32;
  const bool qlora_down_subgroups = has_qlora_down && context.HasFeature(wgpu::FeatureName::Subgroups) &&
                                    context.HasWGSLLanguageFeature(wgpu::WGSLLanguageFeatureName::SubgroupId) &&
                                    (fixed_subgroup_32 || request_subgroup_32);
  MatMulNBitsProgram program{tile_size,
                             static_cast<uint32_t>(nbits),
                             has_zero_points,
                             has_bias,
                             has_weight_idx,
                             has_weight_idx_indirect,
                             single_scale_weights,
                             tile_size_k_vec,
                             broadcast_a,
                             acc_f32,
                             has_qlora_up,
                             has_qlora_down,
                             qlora_down_subgroups};
  program.SetUseSubgroupId(qlora_down_subgroups);
  program.SetWorkgroupSize(workgroup_size);
  if (qlora_down_subgroups && request_subgroup_32) {
    program.SetSubgroupSize(32);
  }
  uint32_t num_N_tile = (N + tile_size - 1) / tile_size;
  if (has_qlora_down) {
    // Keep base groups contiguous, followed by four down groups per input row.
    program.SetDispatchGroupSize(batch_count * M * (num_N_tile + 4));
  } else {
    program.SetDispatchGroupSize(num_N_tile, dispatch_M, batch_count);
  }
  program
      .AddInputs({{a, ProgramTensorMetadataDependency::TypeAndRank, static_cast<int>(components_a)},
                  {b, ProgramTensorMetadataDependency::TypeAndRank, static_cast<int>(components_b_with_u32)},
                  {scales, ProgramTensorMetadataDependency::TypeAndRank}})
      .AddOutput({y, ProgramTensorMetadataDependency::TypeAndRank})
      .AddUniformVariables({{M},
                            {N},
                            {K},
                            {K / components_a},
                            {K_of_b},
                            {block_size},
                            {n_blocks_per_col},
                            {zero_blocks_per_col},
                            {num_N_tile},
                            {batch_count},
                            {weight_index},
                            {dispatch_M}})
      .CacheHint(nbits, has_zero_points, single_scale_weights, has_bias, has_weight_idx, has_weight_idx_indirect,
                 tile_size_k_vec, broadcast_a, acc_f32, has_qlora_up, has_qlora_down, qlora_down_subgroups);
  if (has_zero_points) {
    program.AddInput({zero_points, ProgramTensorMetadataDependency::None, {(zero_points->Shape().Size() + 3) / 4}, 4});
  }
  if (has_bias) {
    program.AddInput({bias, ProgramTensorMetadataDependency::None});
  }
  if (has_weight_idx_indirect) {
    program.AddInput({weight_index_indirect, ProgramTensorMetadataDependency::None});
  }
  if (has_qlora_up) {
    program.AddInput({lora_t, ProgramTensorMetadataDependency::Type, 4});
    program.AddInput({lora_b, ProgramTensorMetadataDependency::Type, 16});
    program.AddInput({lora_b_scales, ProgramTensorMetadataDependency::Type});
  }
  if (has_qlora_down) {
    ORT_RETURN_IF_NOT(components_a == 4, "Joint QLoRA projection requires vec4 X.");
    program.AddInput({lora_a_transposed, ProgramTensorMetadataDependency::Type, 16});
    program.AddInput({lora_a_scales, ProgramTensorMetadataDependency::Type});
    program.AddOutput({lora_a_output, ProgramTensorMetadataDependency::Type});
  }
  return context.RunProgram(program);
}

}  // namespace webgpu
}  // namespace contrib
}  // namespace onnxruntime
