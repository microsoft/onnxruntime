// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "contrib_ops/webgpu/quantization/dp4a_matmul_nbits.h"
#include "contrib_ops/webgpu/quantization/matmul_nbits_common.h"
#include "contrib_ops/webgpu/quantization/matmul_nbits_qlora.h"
#include "core/providers/webgpu/shader_helper.h"
#include "core/providers/webgpu/tensor/transpose.h"
#include "core/providers/webgpu/webgpu_utils.h"

namespace onnxruntime {
namespace contrib {
namespace webgpu {

// Each K-parallel iteration covers 32 lanes * 32 elements = 1024 K values.
// For narrow N, conservatively require two iterations to amortize reduction
// overhead; shorter K benefits more from the tiled kernel's reuse across M.
// Indirect expert weights can differ by row, so they also require the row-wise kernel.
bool UseDP4AKParallel(uint32_t M, uint32_t N, uint32_t K, uint32_t min_M_for_tile_optimization,
                      bool has_weight_idx_indirect) {
  return M < min_M_for_tile_optimization || (N <= 32 && K >= 2048) || has_weight_idx_indirect;
}

namespace {

// One quantization block per column, K wide or padded beyond K by less than K (which also
// excludes block_size == K * N). Qualcomm's subtile layout has no per-channel variant.
bool UseDP4APerChannel(onnxruntime::webgpu::ComputeContext& context, uint32_t M, uint32_t N, uint32_t K,
                       uint32_t block_size, uint32_t nbits, uint32_t min_M_for_tile_optimization,
                       bool has_weight_idx_indirect) {
  return (nbits == 4 || nbits == 8) && block_size >= K && block_size - K < K &&
         context.AdapterInfo().vendor != std::string_view{"qualcomm"} &&
         !UseDP4AKParallel(M, N, K, min_M_for_tile_optimization, has_weight_idx_indirect);
}

}  // namespace

Status DP4AMatMulQuantizeProgram::GenerateShaderCode(ShaderHelper& shader) const {
  const auto& a = shader.AddInput("input_a", ShaderUsage::UseUniform | ShaderUsage::UseIndicesTypeAlias |
                                                 ShaderUsage::UseValueTypeAlias | ShaderUsage::UseElementTypeAlias);
  const auto& output = shader.AddOutput("output", ShaderUsage::UseUniform);
  const auto* scales = combined_output_ ? nullptr : &shader.AddOutput("scales", ShaderUsage::UseUniform);
  return WGSL_TEMPLATE_APPLY(shader, "quantization/dp4a_quantize.wgsl.template",
                             WGSL_TEMPLATE_PARAMETER(combined_output, combined_output_),
                             WGSL_TEMPLATE_PARAMETER(fp32_scales, fp32_scales_),
                             WGSL_TEMPLATE_VARIABLE(a, a), WGSL_TEMPLATE_VARIABLE(output, output),
                             WGSL_TEMPLATE_OPTIONAL_VARIABLE(scales, scales));
}

Status ApplyDP4AQuantizeCombined(const Tensor* a, uint32_t batch_count, uint32_t K,
                                 onnxruntime::webgpu::ComputeContext& context, Tensor* output) {
  ORT_RETURN_IF_NOT(K % 128 == 0 && output->Shape().Size() ==
                                        static_cast<int64_t>(batch_count) * (K / 4 + K / 128),
                    "Invalid fused DP4A quantization shape.");
  const uint32_t packed_words = narrow<uint32_t>(static_cast<uint64_t>(batch_count) * (K / 4));
  DP4AMatMulQuantizeProgram program{false, true};
  program.SetWorkgroupSize(64);
  program.SetDispatchGroupSize(CeilDiv(packed_words, 64u));
  program.AddInput({a, ProgramTensorMetadataDependency::TypeAndRank, 4})
      .AddOutput({output, ProgramTensorMetadataDependency::Rank, 1})
      .AddUniformVariable({packed_words})
      .CacheHint(false, true);
  return context.RunProgram(program);
}

bool FitsDP4AFusedDecodeBindings(const wgpu::Limits& limits, const TensorShape& packed_a_shape,
                                 std::initializer_list<const Tensor*> tensors) {
  const uint64_t max_binding_size = limits.maxStorageBufferBindingSize;
  uint64_t segments = GetStorageBufferSegmentCount(packed_a_shape.Size() * sizeof(uint32_t), max_binding_size);
  for (const Tensor* tensor : tensors) {
    if (tensor != nullptr) {
      segments += GetStorageBufferSegmentCount(tensor->SizeInBytes(), max_binding_size);
    }
  }
  return segments <= limits.maxStorageBuffersPerShaderStage;
}

Status DP4AFusedDecodeProgram::GenerateShaderCode(ShaderHelper& shader) const {
  const auto& packed_a = shader.AddInput("packed_a", ShaderUsage::None);
  const auto& b0 = shader.AddInput("b0", ShaderUsage::None);
  const auto& scales0 = shader.AddInput("scales0", ShaderUsage::None);
  const auto& b1 = shader.AddInput("b1", ShaderUsage::None);
  const auto& scales1 = shader.AddInput("scales1", ShaderUsage::None);
  const auto* b2 = is_mlp_ ? nullptr : &shader.AddInput("b2", ShaderUsage::None);
  const auto* scales2 = is_mlp_ ? nullptr : &shader.AddInput("scales2", ShaderUsage::None);
  const auto* bias0 = has_bias0_ ? &shader.AddInput("bias0", ShaderUsage::None) : nullptr;
  const auto* bias1 = has_bias1_ ? &shader.AddInput("bias1", ShaderUsage::None) : nullptr;
  const auto& out0 = shader.AddOutput("out0", ShaderUsage::UseElementTypeAlias);
  const auto* out1 = is_mlp_ ? nullptr : &shader.AddOutput("out1", ShaderUsage::None);
  const auto* out2 = is_mlp_ ? nullptr : &shader.AddOutput("out2", ShaderUsage::None);
  return WGSL_TEMPLATE_APPLY(shader, "quantization/dp4a_fused_decode.wgsl.template",
                             WGSL_TEMPLATE_PARAMETER(has_bias0, has_bias0_),
                             WGSL_TEMPLATE_PARAMETER(has_bias1, has_bias1_),
                             WGSL_TEMPLATE_PARAMETER(is_mlp, is_mlp_),
                             WGSL_TEMPLATE_PARAMETER(n_bits, nbits_),
                             WGSL_TEMPLATE_PARAMETER(packed_a_words, packed_a_words_),
                             WGSL_TEMPLATE_PARAMETER(tiled_k, tiled_k_),
                             WGSL_TEMPLATE_VARIABLE(b0, b0), WGSL_TEMPLATE_VARIABLE(b1, b1),
                             WGSL_TEMPLATE_OPTIONAL_VARIABLE(b2, b2),
                             WGSL_TEMPLATE_OPTIONAL_VARIABLE(bias0, bias0),
                             WGSL_TEMPLATE_OPTIONAL_VARIABLE(bias1, bias1),
                             WGSL_TEMPLATE_VARIABLE(out0, out0),
                             WGSL_TEMPLATE_OPTIONAL_VARIABLE(out1, out1),
                             WGSL_TEMPLATE_OPTIONAL_VARIABLE(out2, out2),
                             WGSL_TEMPLATE_VARIABLE(packed_a, packed_a),
                             WGSL_TEMPLATE_VARIABLE(scales0, scales0),
                             WGSL_TEMPLATE_VARIABLE(scales1, scales1),
                             WGSL_TEMPLATE_OPTIONAL_VARIABLE(scales2, scales2));
}

Status EnsureDP4AQuantizedInput(const Tensor* a, uint32_t batch_count, uint32_t M, uint32_t K,
                                onnxruntime::webgpu::ComputeContext& context, DP4AQuantizedInput& input) {
  if (input.values) return Status::OK();
  constexpr uint32_t kVec4Components = 4;
  constexpr uint32_t kU32Components = 4;
  constexpr uint32_t kBlockSizeA = 128;
  // The K-parallel decode kernel can consume FP32 scales even for FP16 activations.
  const bool fp32_scales = input.fp32_scales || (M < kMinMForTileOptimization && a->IsDataType<MLFloat16>());
  const auto scale_type = fp32_scales ? DataTypeImpl::GetType<float>() : a->DataType();
  DP4AMatMulQuantizeProgram quantize_program{fp32_scales};
  quantize_program.SetWorkgroupSize(64);
  // Divide K first to keep the packed element count in range.
  const uint32_t a_quant_size = batch_count * M * (K / kU32Components);
  quantize_program.SetDispatchGroupSize(CeilDiv(a_quant_size, 64u));
  TensorShape a_quant_shape{batch_count, M, K / kU32Components};
  Tensor a_quant = context.CreateGPUTensor(DataTypeImpl::GetType<uint32_t>(), a_quant_shape);
  TensorShapeVector a_scales_dims({batch_count, 1, M, K / kBlockSizeA});
  Tensor a_scale = context.CreateGPUTensor(scale_type, a_scales_dims);
  quantize_program.AddInputs({{a, ProgramTensorMetadataDependency::TypeAndRank, static_cast<int>(kVec4Components)}})
      .AddOutputs({{&a_quant, ProgramTensorMetadataDependency::Rank, a_quant.Shape(), 1},
                   {&a_scale, ProgramTensorMetadataDependency::TypeAndRank, 1}})
      .AddUniformVariable({a_quant_size})
      .CacheHint(fp32_scales, false);
  ORT_RETURN_IF_ERROR(context.RunProgram(quantize_program));
  input.values.emplace(std::move(a_quant));
  input.scales.emplace(std::move(a_scale));
  return Status::OK();
}

Status DP4AMatMulNBitsProgram::GenerateShaderCode(ShaderHelper& shader) const {
  const ShaderVariableHelper* bias = nullptr;
  const ShaderVariableHelper* weight_index_indirect = nullptr;
  const ShaderVariableHelper* zero_points = nullptr;
  const auto& a = shader.AddInput(
      "input_a", ShaderUsage::UseUniform | ShaderUsage::UseIndicesTypeAlias | ShaderUsage::UseValueTypeAlias);
  const auto& scales_a = shader.AddInput("scales_a", ShaderUsage::UseUniform | ShaderUsage::UseElementTypeAlias);
  const auto& b = shader.AddInput("input_b", ShaderUsage::UseUniform);
  const auto& scales_b = shader.AddInput("scales_b", ShaderUsage::UseUniform);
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
    const auto& lora_t = shader.AddInput("lora_t", ShaderUsage::None);
    const auto& lora_b = shader.AddInput("lora_b");
    const auto& lora_b_scales = shader.AddInput("lora_b_scales");
    ORT_RETURN_IF_ERROR(GenerateQLoRAUp(shader, lora_t, lora_b, lora_b_scales, acc_f32_, true,
                                        !is_qualcomm_ && !per_vec4_qlora_up_, per_vec4_qlora_up_,
                                        shared_a_qlora_up_));
  }
  const auto& output = shader.AddOutput("output", ShaderUsage::UseUniform | ShaderUsage::UseElementTypeAlias);
  return WGSL_TEMPLATE_APPLY(
      shader, "quantization/dp4a_matmul.wgsl.template", WGSL_TEMPLATE_PARAMETER(acc_f32, acc_f32_),
      WGSL_TEMPLATE_PARAMETER(adreno_direct, adreno_direct_),
      WGSL_TEMPLATE_PARAMETER(block_size, block_size_), WGSL_TEMPLATE_PARAMETER(has_bias, has_bias_),
      WGSL_TEMPLATE_PARAMETER(has_qlora_up, has_qlora_up_), WGSL_TEMPLATE_PARAMETER(has_weight_idx, has_weight_idx_),
      WGSL_TEMPLATE_PARAMETER(has_weight_idx_indirect, has_weight_idx_indirect_),
      WGSL_TEMPLATE_PARAMETER(has_zero_points, has_zero_points_), WGSL_TEMPLATE_PARAMETER(is_qualcomm, is_qualcomm_),
      WGSL_TEMPLATE_PARAMETER(n_bits, nbits_), WGSL_TEMPLATE_PARAMETER(output_type_i32, true),
      WGSL_TEMPLATE_PARAMETER(per_channel, per_channel_),
      WGSL_TEMPLATE_PARAMETER(per_vec4_qlora_up, per_vec4_qlora_up_),
      WGSL_TEMPLATE_PARAMETER(qc_wave128, SubgroupSize() == 128),
      WGSL_TEMPLATE_PARAMETER(shared_a_qlora_up, shared_a_qlora_up_),
      WGSL_TEMPLATE_VARIABLE(a, a), WGSL_TEMPLATE_VARIABLE(b, b),
      WGSL_TEMPLATE_OPTIONAL_VARIABLE(bias, bias),
      WGSL_TEMPLATE_VARIABLE(output, output),
      WGSL_TEMPLATE_VARIABLE(scales_a, scales_a), WGSL_TEMPLATE_VARIABLE(scales_b, scales_b),
      WGSL_TEMPLATE_OPTIONAL_VARIABLE(weight_index_indirect, weight_index_indirect),
      WGSL_TEMPLATE_OPTIONAL_VARIABLE(zero_points, zero_points));
}

// scale_A components = 1, b components = 4, output components = 1
Status DP4AMatMulNBitsKParallelProgram::GenerateShaderCode(ShaderHelper& shader) const {
  const ShaderVariableHelper* bias = nullptr;
  const ShaderVariableHelper* weight_index_indirect = nullptr;
  const ShaderVariableHelper* zero_points = nullptr;
  const auto& a = shader.AddInput("input_a", ShaderUsage::UseUniform);
  const auto& scales_a = shader.AddInput("scales_a", ShaderUsage::UseUniform | ShaderUsage::UseElementTypeAlias);
  const auto& b = shader.AddInput("input_b", ShaderUsage::UseUniform);
  const auto& scales_b = shader.AddInput("scales_b", ShaderUsage::UseUniform);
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
    const auto& lora_t = shader.AddInput("lora_t");
    const auto& lora_b = shader.AddInput("lora_b");
    const auto& lora_b_scales = shader.AddInput("lora_b_scales");
    ORT_RETURN_IF_ERROR(GenerateQLoRAUp(shader, lora_t, lora_b, lora_b_scales, acc_f32_));
  }
  const auto& output = shader.AddOutput("output", ShaderUsage::UseUniform | ShaderUsage::UseElementTypeAlias);

  ORT_ENFORCE(WorkgroupSizeX() % tile_size_k_vec_ == 0 && tile_size_k_vec_ % 4 == 0,
              "tile_size_k_vec_ must evenly divide workgroup size X and be divisible by 4");
  const uint32_t sub_tile_count = WorkgroupSizeX() / tile_size_k_vec_;
  ORT_ENFORCE(tile_size_ % sub_tile_count == 0, "tile_size_ must be divisible by sub_tile_count");

  const ShaderVariableHelper* lora_a = nullptr;
  const ShaderVariableHelper* lora_a_scales = nullptr;
  const ShaderVariableHelper* lora_down = nullptr;
  if (has_qlora_down_) {
    lora_a = &shader.AddInput("lora_a");
    lora_a_scales = &shader.AddInput("lora_a_scales");
    lora_down = &shader.AddOutput("lora_down");
  }

  return WGSL_TEMPLATE_APPLY(
      shader, "quantization/dp4a_matmul_k_parallel.wgsl.template", WGSL_TEMPLATE_PARAMETER(acc_f32, acc_f32_),
      WGSL_TEMPLATE_PARAMETER(broadcast_a_row, broadcast_a_row_), WGSL_TEMPLATE_PARAMETER(has_bias, has_bias_),
      WGSL_TEMPLATE_PARAMETER(has_qlora_down, has_qlora_down_), WGSL_TEMPLATE_PARAMETER(has_qlora_up, has_qlora_up_),
      WGSL_TEMPLATE_PARAMETER(has_weight_idx, has_weight_idx_),
      WGSL_TEMPLATE_PARAMETER(has_weight_idx_indirect, has_weight_idx_indirect_),
      WGSL_TEMPLATE_PARAMETER(has_zero_points, has_zero_points_), WGSL_TEMPLATE_PARAMETER(n_bits, nbits_),
      WGSL_TEMPLATE_PARAMETER(output_type_i32, true),
      WGSL_TEMPLATE_PARAMETER(single_scale_weights, single_scale_weights_),
      WGSL_TEMPLATE_PARAMETER(sub_tile_count, sub_tile_count), WGSL_TEMPLATE_PARAMETER(tile_size, tile_size_),
      WGSL_TEMPLATE_PARAMETER(tile_size_k_vec, tile_size_k_vec_), WGSL_TEMPLATE_VARIABLE(a, a),
      WGSL_TEMPLATE_VARIABLE(b, b),
      WGSL_TEMPLATE_OPTIONAL_VARIABLE(bias, bias),
      WGSL_TEMPLATE_OPTIONAL_VARIABLE(lora_a, lora_a),
      WGSL_TEMPLATE_OPTIONAL_VARIABLE(lora_a_scales, lora_a_scales),
      WGSL_TEMPLATE_OPTIONAL_VARIABLE(lora_down, lora_down),
      WGSL_TEMPLATE_VARIABLE(output, output), WGSL_TEMPLATE_VARIABLE(scales_a, scales_a),
      WGSL_TEMPLATE_VARIABLE(scales_b, scales_b),
      WGSL_TEMPLATE_OPTIONAL_VARIABLE(weight_index_indirect, weight_index_indirect),
      WGSL_TEMPLATE_OPTIONAL_VARIABLE(zero_points, zero_points));
}

Status ApplyDP4AMatrixMatMulNBits(const Tensor* a, const Tensor* b, const Tensor* scales, const Tensor* zero_points,
                                  const Tensor* bias, uint32_t batch_count, uint32_t M, uint32_t dispatch_M, uint32_t N,
                                  uint32_t K, uint32_t block_size, uint32_t zero_blocks_per_col,
                                  uint32_t min_M_for_tile_optimization, uint32_t nbits,
                                  onnxruntime::webgpu::ComputeContext& context, Tensor* y, const uint32_t weight_index,
                                  const Tensor* weight_index_indirect, DP4AQuantizedInput* quantized_input,
                                  const Tensor* lora_t, const Tensor* lora_b,
                                  const Tensor* lora_at, Tensor* lora_down, const Tensor* lora_b_scales,
                                  const Tensor* lora_a_scales) {
  const bool has_qlora_down = lora_at != nullptr;
  ORT_RETURN_IF_NOT(!has_qlora_down || (lora_a_scales && lora_down && nbits == 4 &&
                                        block_size == 32 && M > 0 &&
                                        dispatch_M == M && lora_down->Shape().Size() == static_cast<int64_t>(batch_count) * M * 32 &&
                                        !weight_index && !weight_index_indirect && !zero_points && !bias && !lora_t),
                    "Unsupported joint DP4A QLoRA small-M projection.");
  constexpr uint32_t kVec4Components = 4;
  constexpr uint32_t kVec2Components = 2;
  constexpr uint32_t kU32Components = 4;

  const bool has_qlora_up = lora_t != nullptr;
  const bool has_zero_points = zero_points != nullptr;
  const bool has_bias = bias != nullptr;
  const bool has_weight_idx_indirect = weight_index_indirect != nullptr;
  const bool has_weight_idx = weight_index != 0 || has_weight_idx_indirect;
  // A single weight matrix has N scales; stacked QMoE experts keep the blockwise kernel.
  const bool per_channel = !has_weight_idx && scales->Shape().Size() == static_cast<int64_t>(N) &&
                           UseDP4APerChannel(context, M, N, K, block_size, nbits, min_M_for_tile_optimization,
                                             has_weight_idx_indirect);
  ORT_RETURN_IF(block_size == 0 || (K % block_size != 0 && !per_channel),
                "DP4A MatMulNBits supports blocks that do not divide K only on the per-channel path.");

  DP4AQuantizedInput local_input;
  auto& input = quantized_input ? *quantized_input : local_input;
  ORT_RETURN_IF_ERROR(EnsureDP4AQuantizedInput(a, batch_count, M, K, context, input));
  const auto& a_quant = *input.values;
  const auto& a_scale = *input.scales;

  const bool single_scale_weights = (block_size == K * N);
  const bool small_n = N <= 32;
  // Long narrow INT8 downs benefit from tiling on Intel. The same route slows
  // the measured NVIDIA host, so keep the generic K-parallel fallback there.
  const bool tiled_narrow_int8 = !has_weight_idx_indirect && input.fp32_scales && small_n && nbits == 8 && M >= kMinMForLongPrefill &&
                                 context.AdapterInfo().vendor == std::string_view{"intel"};
  if (has_qlora_down || (!tiled_narrow_int8 &&
                         UseDP4AKParallel(M, N, K, min_M_for_tile_optimization, has_weight_idx_indirect))) {
    const uint32_t tile_size_k_vec = 32;
    // Keep more workgroups available when there are only a few input rows.
    const bool split_narrow_int8_tile = input.fp32_scales && nbits == 8 && N == 32 && M >= 128 && M < kMinMForLongPrefill &&
                                        y->IsDataType<MLFloat16>() &&
                                        context.AdapterInfo().backendType == wgpu::BackendType::D3D12 &&
                                        context.AdapterInfo().architecture == std::string_view{"xe-2lpg"};
    const uint32_t tile_size_n = small_n && M >= min_M_for_tile_optimization
                                     ? (split_narrow_int8_tile ? 8u : N)
                                     : 4;

    const uint32_t b_components = (nbits == 2 ? kVec2Components : kVec4Components);
    const bool broadcast_a = dispatch_M > M;
    // The narrow projection changes the K reduction order. Keep partial sums
    // and the final reduction in FP32, then cast once when storing the output.
    const bool acc_f32 = small_n || has_qlora_down || context.EnableMatmulFp32Accumulation();
    DP4AMatMulNBitsKParallelProgram mul_program{
        tile_size_k_vec, tile_size_n, nbits, has_zero_points, has_bias, has_weight_idx,
        has_weight_idx_indirect, single_scale_weights, broadcast_a, acc_f32, has_qlora_up, has_qlora_down};
    uint32_t num_N_tile = (N + tile_size_n - 1) / tile_size_n;
    mul_program.SetWorkgroupSize(128);
    mul_program.SetDispatchGroupSize(batch_count * dispatch_M * num_N_tile +
                                     (has_qlora_down ? batch_count * M * 8 : 0));
    mul_program
        .AddInputs({{&a_quant, ProgramTensorMetadataDependency::TypeAndRank, static_cast<int>(kVec4Components)},
                    {&a_scale, ProgramTensorMetadataDependency::TypeAndRank, 1},
                    {b, ProgramTensorMetadataDependency::TypeAndRank, static_cast<int>(b_components * kU32Components)},
                    {scales, ProgramTensorMetadataDependency::TypeAndRank, 1}})
        .AddUniformVariables({batch_count, M, N, K, K / 16, K / 32, block_size, num_N_tile, zero_blocks_per_col,
                              weight_index, dispatch_M})
        .AddOutput({y, ProgramTensorMetadataDependency::TypeAndRank, 1})
        .CacheHint(nbits, tile_size_k_vec, tile_size_n, has_zero_points, single_scale_weights, has_bias, has_weight_idx,
                   has_weight_idx_indirect, broadcast_a, acc_f32, has_qlora_up, has_qlora_down);
    if (has_zero_points) {
      mul_program.AddInput(
          {zero_points, ProgramTensorMetadataDependency::None, {(zero_points->Shape().Size() + 3) / 4}, 4});
    }
    if (has_bias) {
      mul_program.AddInput({bias, ProgramTensorMetadataDependency::None});
    }
    if (has_weight_idx_indirect) {
      mul_program.AddInput({weight_index_indirect, ProgramTensorMetadataDependency::None});
    }
    if (has_qlora_up) {
      mul_program.AddInput({lora_t, ProgramTensorMetadataDependency::Type, 4});
      mul_program.AddInput({lora_b, ProgramTensorMetadataDependency::Type, 16});
      mul_program.AddInput({lora_b_scales, ProgramTensorMetadataDependency::Type});
    }
    if (has_qlora_down) {
      mul_program.AddInput({lora_at, ProgramTensorMetadataDependency::Type, 16});
      mul_program.AddInput({lora_a_scales, ProgramTensorMetadataDependency::Type});
      mul_program.AddOutput({lora_down, ProgramTensorMetadataDependency::Type});
    }
    return context.RunProgram(mul_program);
  }

  // Two 128-lane subgroups cover a 128x32 tile, with one activation row per lane.
  const bool qc_wave128 = context.AdapterInfo().vendor == std::string_view{"qualcomm"} &&
                          context.HasFeature(wgpu::FeatureName::SubgroupSizeControl) &&
                          context.AdapterInfo().subgroupMinSize <= 128 &&
                          context.AdapterInfo().subgroupMaxSize >= 128 &&
                          nbits == 4 && block_size == 32 && M >= 128;
  const uint32_t tile_m = qc_wave128 ? 128 : 64;
  const uint32_t tile_n = qc_wave128 ? 32 : 64;
  // Amortize the activation transpose over large FP16 projections. Bias, indexed
  // weights and the fused QLoRA up projection use the existing shared-memory tile.
  const bool adreno_direct = qc_wave128 && context.AdapterInfo().backendType == wgpu::BackendType::D3D12 &&
                             M >= 256 && N >= 1024 && K >= 2048 && y->IsDataType<MLFloat16>() &&
                             !has_bias && !has_weight_idx && !has_qlora_up;
  TensorShape reshaped_y_shape{batch_count, M, N / kVec4Components};
  uint32_t num_M_tile = (M + tile_m - 1) / tile_m;
  uint32_t num_N_tile = (N + tile_n - 1) / tile_n;
  bool is_qualcomm = context.AdapterInfo().vendor == std::string_view{"qualcomm"};
  const bool acc_f32 = context.EnableMatmulFp32Accumulation();
  // Keep the four-column LoRA reduction for the 128-lane Qualcomm tile and 64-lane devices.
  const bool per_vec4_qlora_up = has_qlora_up && (qc_wave128 || context.AdapterInfo().subgroupMaxSize == 64);
  const bool shared_a_qlora_up = has_qlora_up && !per_vec4_qlora_up && nbits == 4 && M % 64 == 0 &&
                                 y->IsDataType<MLFloat16>() &&
                                 context.AdapterInfo().backendType == wgpu::BackendType::D3D12 &&
                                 context.AdapterInfo().architecture == std::string_view{"xe-2lpg"};
  DP4AMatMulNBitsProgram mul_program{
      block_size, nbits, has_zero_points,
      has_bias, has_weight_idx, has_weight_idx_indirect, is_qualcomm, acc_f32, per_channel, has_qlora_up,
      per_vec4_qlora_up, shared_a_qlora_up, adreno_direct};
  mul_program.SetWorkgroupSize(256);
  if (qc_wave128) {
    mul_program.SetSubgroupSize(128);
  }
  const Tensor* packed_a = &a_quant;
  Tensor transposed_a;
  if (adreno_direct) {
    // Transpose 16-byte vectors so adjacent lanes load adjacent activation rows.
    const Tensor a_view(a_quant.DataType(), TensorShape{batch_count, M, K / 16, 4},
                        const_cast<void*>(a_quant.DataRaw()), a_quant.Location());
    transposed_a = context.CreateGPUTensor(a_quant.DataType(), TensorShape{batch_count, K / 16, M, 4});
    constexpr size_t permutation[] = {0, 2, 1, 3};
    ORT_RETURN_IF_ERROR(onnxruntime::webgpu::Transpose::DoTranspose(context, permutation, a_view, transposed_a));
    packed_a = &transposed_a;
  }
  mul_program.SetDispatchGroupSize(batch_count * num_M_tile * num_N_tile);
  mul_program
      .AddInputs({{packed_a, ProgramTensorMetadataDependency::TypeAndRank, static_cast<int>(kVec4Components)},
                  {&a_scale, ProgramTensorMetadataDependency::TypeAndRank, 1},
                  {b, ProgramTensorMetadataDependency::TypeAndRank, static_cast<int>((nbits / 2) * kU32Components)},
                  {scales, ProgramTensorMetadataDependency::TypeAndRank, 1}})
      .AddUniformVariables({{static_cast<uint32_t>(batch_count)},
                            {static_cast<uint32_t>(M)},
                            {static_cast<uint32_t>(N)},
                            {static_cast<uint32_t>(K)},
                            {static_cast<uint32_t>(K / 8)},
                            {static_cast<uint32_t>(K / 16)},
                            {num_M_tile},
                            {num_N_tile},
                            {zero_blocks_per_col},
                            {weight_index},
                            {(per_channel ? block_size : K) / 16}})
      .AddOutput({y, ProgramTensorMetadataDependency::TypeAndRank, reshaped_y_shape, static_cast<int>(kVec4Components)})
      // The per-channel shader does not depend on block_size.
      .CacheHint(per_channel ? std::string{"PerChannel"} : "Block" + std::to_string(block_size), nbits,
                 has_zero_points, is_qualcomm, has_bias, has_weight_idx, has_weight_idx_indirect, acc_f32,
                 has_qlora_up, per_vec4_qlora_up, shared_a_qlora_up, adreno_direct);
  if (has_zero_points) {
    mul_program.AddInput(
        {zero_points, ProgramTensorMetadataDependency::None, {(zero_points->Shape().Size() + 3) / 4}, 4});
  }
  if (has_bias) {
    mul_program.AddInput({bias, ProgramTensorMetadataDependency::None});
  }
  if (has_weight_idx_indirect) {
    mul_program.AddInput({weight_index_indirect, ProgramTensorMetadataDependency::None});
  }
  if (has_qlora_up) {
    mul_program.AddInput({lora_t, ProgramTensorMetadataDependency::Type, 4});
    mul_program.AddInput({lora_b, ProgramTensorMetadataDependency::Type, 16});
    mul_program.AddInput({lora_b_scales, ProgramTensorMetadataDependency::Type});
  }
  return context.RunProgram(mul_program);
}

bool CanApplyDP4AMatrixMatMulNBits(onnxruntime::webgpu::ComputeContext& context, uint64_t accuracy_level,
                                   uint32_t block_size, uint32_t N, uint32_t K, uint32_t nbits,
                                   uint32_t components_k, uint32_t M, bool has_weight_idx_indirect, const Tensor* y,
                                   bool single_weight_matrix) {
  // macOS - Avoid using dp4a on Metal, as it does not appear to have native dp4a support.
  // https://github.com/gpuweb/gpuweb/issues/2677#issuecomment-1713292226
  // Use 'vendor' to check for metal; 'backend' is always WEBGPU when running under wasm.
  // DP4A requires quantization blocks to divide K evenly, except a single block per
  // column padded beyond K, which only the per-channel path reads.
  bool use_dp4a = block_size != 0 &&
                  (K % block_size == 0 ||
                   (single_weight_matrix && UseDP4APerChannel(context, M, N, K, block_size, nbits,
                                                              kMinMForTileOptimization, has_weight_idx_indirect))) &&
                  context.HasFeature(wgpu::FeatureName::Subgroups) &&
                  context.AdapterInfo().vendor != std::string_view{"apple"};
  if (!(accuracy_level == 4 && block_size % 32 == 0 && components_k == 4 && K % 128 == 0 && N % 16 == 0 && use_dp4a)) {
    return false;
  }

  // Dispatch precondition: DP4A is used either when M is large enough (and the
  // weight is contiguous), or unconditionally on FP32-only GPUs and Qualcomm
  // GPUs where integer math beats FP32.
  const bool m_large_enough = (M >= kMinMForTileOptimization && !has_weight_idx_indirect);
  const bool fp32_output = (y != nullptr && y->DataType() == DataTypeImpl::GetType<float>());
  const bool qualcomm_vendor = context.AdapterInfo().vendor == std::string_view{"qualcomm"};
  // NVIDIA FP16 spends more on preparation than it saves at small M.
  const bool fp16_decode = y != nullptr && y->IsDataType<MLFloat16>() &&
                           !has_weight_idx_indirect && M > 0 && M < kMinMForTileOptimization &&
                           context.AdapterInfo().vendor != std::string_view{"nvidia"};
  return m_large_enough || fp32_output || qualcomm_vendor || fp16_decode;
}

}  // namespace webgpu
}  // namespace contrib
}  // namespace onnxruntime
