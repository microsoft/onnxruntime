// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "contrib_ops/webgpu/quantization/matmul_nbits_qkv.h"

#include <optional>

#include "contrib_ops/webgpu/quantization/dp4a_matmul_nbits.h"
#include "contrib_ops/webgpu/quantization/matmul_nbits.h"
#include "contrib_ops/webgpu/quantization/matmul_nbits_qlora.h"
#include "contrib_ops/webgpu/quantization/matmul_nbits_common.h"
#include "contrib_ops/webgpu/quantization/subgroup_matrix_matmul_nbits.h"
#include "contrib_ops/webgpu/bert/skip_layer_norm.h"
#include "contrib_ops/webgpu/webgpu_contrib_kernels.h"
#include "core/providers/cpu/math/matmul_helper.h"
#include "core/providers/webgpu/nn/layer_norm.h"
#include "core/providers/webgpu/shader_helper.h"
#include "core/providers/webgpu/webgpu_supported_types.h"
#include "core/providers/webgpu/webgpu_utils.h"

namespace onnxruntime {
namespace contrib {
namespace webgpu {

namespace {

class MatMulNBitsQkvDecodeProgram final
    : public Program<MatMulNBitsQkvDecodeProgram> {
 public:
  MatMulNBitsQkvDecodeProgram(uint32_t tile_size,
                              bool single_scale_weights,
                              uint32_t tile_size_k_vec,
                              uint32_t k_unroll_tiles,
                              bool has_norm,
                              bool has_skip_input,
                              bool has_skip_output,
                              bool acc_f32)
      : Program{"MatMulNBitsQkvDecode"},
        tile_size_(tile_size),
        single_scale_weights_(single_scale_weights),
        tile_size_k_vec_(tile_size_k_vec),
        k_unroll_tiles_(k_unroll_tiles),
        has_norm_(has_norm),
        has_skip_input_(has_skip_input),
        has_skip_output_(has_skip_output),
        acc_f32_(acc_f32) {
    // The no-norm variant runs against an already-normalized input tensor and therefore
    // never owns the residual skip path nor the residual passthrough output.
    ORT_ENFORCE(has_norm_ || (!has_skip_input_ && !has_skip_output_),
                "MatMulNBitsQkvDecodeProgram: skip input/output require has_norm=true.");
  }

  Status GenerateShaderCode(ShaderHelper& shader) const override {
    const auto& a = shader.AddInput("input_a", ShaderUsage::UseValueTypeAlias | ShaderUsage::UseElementTypeAlias);
    const auto* skip = has_skip_input_ ? &shader.AddInput("skip", ShaderUsage::UseValueTypeAlias | ShaderUsage::UseElementTypeAlias) : nullptr;
    const auto* norm_scale = has_norm_ ? &shader.AddInput("norm_scale", ShaderUsage::UseValueTypeAlias) : nullptr;
    const auto& q_b = shader.AddInput("q_b", ShaderUsage::UseValueTypeAlias);
    const auto& q_scales_b = shader.AddInput("q_scales_b");
    const auto& k_b = shader.AddInput("k_b");
    const auto& k_scales_b = shader.AddInput("k_scales_b");
    const auto& v_b = shader.AddInput("v_b");
    const auto& v_scales_b = shader.AddInput("v_scales_b");
    const auto& q_output = shader.AddOutput("q_output",
                                            ShaderUsage::UseValueTypeAlias |
                                                ShaderUsage::UseElementTypeAlias);
    const auto& k_output = shader.AddOutput("k_output",
                                            ShaderUsage::UseValueTypeAlias |
                                                ShaderUsage::UseElementTypeAlias);
    const auto& v_output = shader.AddOutput("v_output",
                                            ShaderUsage::UseValueTypeAlias |
                                                ShaderUsage::UseElementTypeAlias);
    const auto* input_skip_bias_sum = has_skip_output_ ? &shader.AddOutput("input_skip_bias_sum", ShaderUsage::UseValueTypeAlias | ShaderUsage::UseElementTypeAlias) : nullptr;
    const uint32_t components_a = a.NumComponents();
    const uint32_t components_b = q_b.NumComponents() / 4;
    const uint32_t tile_size_k_vec = tile_size_k_vec_;
    const uint32_t elements_in_value_b = components_b * 8u;
    const uint32_t tile_size_k = tile_size_k_vec * elements_in_value_b;
    const uint32_t a_length_per_tile = tile_size_k / components_a;
    const uint32_t sub_tile_count = WorkgroupSizeX() / tile_size_k_vec;

    return WGSL_TEMPLATE_APPLY(shader, "quantization/matmul_nbits_qkv.wgsl.template",
                               WGSL_TEMPLATE_PARAMETER(a_length_per_tile, a_length_per_tile),
                               WGSL_TEMPLATE_PARAMETER(acc_f32, acc_f32_),
                               WGSL_TEMPLATE_PARAMETER(component_a, components_a),
                               WGSL_TEMPLATE_PARAMETER(component_b, components_b),
                               WGSL_TEMPLATE_PARAMETER(elements_in_value_b, elements_in_value_b),
                               WGSL_TEMPLATE_PARAMETER(has_norm, has_norm_),
                               WGSL_TEMPLATE_PARAMETER(has_skip_input, has_skip_input_),
                               WGSL_TEMPLATE_PARAMETER(has_skip_output, has_skip_output_),
                               WGSL_TEMPLATE_PARAMETER(k_unroll_tiles, k_unroll_tiles_),
                               WGSL_TEMPLATE_PARAMETER(single_scale_weights, single_scale_weights_),
                               WGSL_TEMPLATE_PARAMETER(sub_tile_count, sub_tile_count),
                               WGSL_TEMPLATE_PARAMETER(tile_size, tile_size_),
                               WGSL_TEMPLATE_PARAMETER(tile_size_k, tile_size_k),
                               WGSL_TEMPLATE_PARAMETER(tile_size_k_vec, tile_size_k_vec),
                               WGSL_TEMPLATE_VARIABLE(a, a),
                               WGSL_TEMPLATE_OPTIONAL_VARIABLE(input_skip_bias_sum, input_skip_bias_sum),
                               WGSL_TEMPLATE_VARIABLE(k_b, k_b),
                               WGSL_TEMPLATE_VARIABLE(k_output, k_output),
                               WGSL_TEMPLATE_VARIABLE(k_scales_b, k_scales_b),
                               WGSL_TEMPLATE_OPTIONAL_VARIABLE(norm_scale, norm_scale),
                               WGSL_TEMPLATE_VARIABLE(q_b, q_b),
                               WGSL_TEMPLATE_VARIABLE(q_output, q_output),
                               WGSL_TEMPLATE_VARIABLE(q_scales_b, q_scales_b),
                               WGSL_TEMPLATE_OPTIONAL_VARIABLE(skip, skip),
                               WGSL_TEMPLATE_VARIABLE(v_b, v_b),
                               WGSL_TEMPLATE_VARIABLE(v_output, v_output),
                               WGSL_TEMPLATE_VARIABLE(v_scales_b, v_scales_b));
  }

  WEBGPU_PROGRAM_DEFINE_UNIFORM_VARIABLES(
      {"Nq", ProgramUniformVariableDataType::Uint32},
      {"Nkv", ProgramUniformVariableDataType::Uint32},
      {"K", ProgramUniformVariableDataType::Uint32},
      {"K_of_a", ProgramUniformVariableDataType::Uint32},
      {"K_of_b", ProgramUniformVariableDataType::Uint32},
      {"block_size", ProgramUniformVariableDataType::Uint32},
      {"blocks_per_col", ProgramUniformVariableDataType::Uint32},
      {"num_N_tile", ProgramUniformVariableDataType::Uint32},
      {"batch_count", ProgramUniformVariableDataType::Uint32},
      {"skip_size", ProgramUniformVariableDataType::Uint32},
      {"epsilon", ProgramUniformVariableDataType::Float32});

 private:
  uint32_t tile_size_;
  bool single_scale_weights_;
  uint32_t tile_size_k_vec_;
  uint32_t k_unroll_tiles_;
  bool has_norm_;
  bool has_skip_input_;
  bool has_skip_output_;
  bool acc_f32_;
};

}  // namespace

ONNX_OPERATOR_KERNEL_EX(
    MatMulNBitsQkv,
    kMSDomain,
    1,
    kWebGpuExecutionProvider,
    (*KernelDefBuilder::Create())
        .TypeConstraint("T1", WebGpuSupportedFloatTypes())
        .TypeConstraint("T2", DataTypeImpl::GetTensorType<uint8_t>()),
    MatMulNBitsQkv);

Status MatMulNBitsQkv::ComputeInternal(onnxruntime::webgpu::ComputeContext& context) const {
  const Tensor* a = context.Input(0);
  const Tensor* skip = context.Input(1);
  const Tensor* norm_scale = context.Input(2);
  const Tensor* q_b = context.Input(3);
  const Tensor* q_scales = context.Input(4);
  const Tensor* q_bias = context.Input(5);
  const Tensor* k_b = context.Input(6);
  const Tensor* k_scales = context.Input(7);
  const Tensor* k_bias = context.Input(8);
  const Tensor* v_b = context.Input(9);
  const Tensor* v_scales = context.Input(10);
  const Tensor* v_bias = context.Input(11);

  ORT_RETURN_IF(q_bias != nullptr || k_bias != nullptr || v_bias != nullptr,
                "MatMulNBitsQkv does not support q_bias/k_bias/v_bias inputs yet.");

  ORT_ENFORCE(bits_ == 4, "MatMulNBitsQkv currently supports 4-bit weights only.");
  ORT_ENFORCE(block_size_ == 32, "MatMulNBitsQkv currently supports block_size=32 only.");

  TensorShape q_b_shape({Nq_, K_});
  MatMulComputeHelper helper;
  ORT_RETURN_IF_ERROR(helper.Compute(a->Shape(), q_b_shape, false, true));

  const uint32_t batch_count = onnxruntime::narrow<uint32_t>(helper.OutputOffsets().size());
  const uint32_t M = onnxruntime::narrow<uint32_t>(helper.M());
  const uint32_t K = onnxruntime::narrow<uint32_t>(helper.K());
  const uint32_t Nq = onnxruntime::narrow<uint32_t>(Nq_);
  const uint32_t Nkv = onnxruntime::narrow<uint32_t>(Nkv_);

  auto q_shape = helper.OutputShape();
  TensorShapeVector kv_dims(q_shape.GetDims().begin(), q_shape.GetDims().end());
  kv_dims.back() = Nkv_;
  TensorShape kv_shape(kv_dims);
  Tensor* q_output = context.Output(0, q_shape);
  Tensor* k_output = context.Output(1, kv_shape);
  Tensor* v_output = context.Output(2, kv_shape);
  Tensor* input_skip_bias_sum = (skip != nullptr && context.OutputCount() > 3)
                                    ? context.Output(3, a->Shape())
                                    : nullptr;
  if (q_output->Shape().Size() == 0) {
    return Status::OK();
  }

  ORT_ENFORCE(norm_scale->Shape().Size() == K_, "norm_scale must have shape [K].");

  const uint32_t block_size = onnxruntime::narrow<uint32_t>(block_size_);
  std::optional<SubgroupMatrixConfig> subgroup_matrix_config;
  const bool would_use_subgroup_unfused =
      CanApplySubgroupMatrixMatMulNBits(context,
                                        accuracy_level_,
                                        block_size,
                                        batch_count,
                                        Nq,
                                        K,
                                        static_cast<uint32_t>(bits_),
                                        q_output->DataType() == DataTypeImpl::GetType<MLFloat16>(),
                                        subgroup_matrix_config,
                                        M);
  const bool dp4a_supported =
      !would_use_subgroup_unfused &&
      CanApplyDP4AMatrixMatMulNBits(context, accuracy_level_, block_size, Nq, K, GetMaxComponents(K), M, q_output);

  // The fused MatMulNBitsQkv shader binds every Q/K/V weight + scales tensor and the
  // norm/skip tensors as storage buffers. Devices with a tight maxStorageBuffersPerShaderStage
  // (notably macOS Metal at 10) cannot bind that many. For those devices we run the layer
  // norm separately into a scratch tensor and then dispatch a no-norm variant of the fused
  // QKV decode program (which omits the norm_scale, skip, and skip-output bindings, dropping
  // the storage-buffer count from up to 13 down to 10).
  //
  // Storage-buffer count: input_a + (skip?) + norm_scale + 3 * (weight + scales)
  //                       + q/k/v outputs + (skip output?)
  const uint32_t required_storage_buffers =
      1u                                             // input_a
      + (skip != nullptr ? 1u : 0u)                  // skip
      + 1u                                           // norm_scale
      + 6u                                           // q/k/v weights + scales
      + 3u                                           // q/k/v outputs
      + (input_skip_bias_sum != nullptr ? 1u : 0u);  // skip output
  const bool exceeds_storage_buffer_limit =
      required_storage_buffers > context.DeviceLimits().maxStorageBuffersPerShaderStage;

  // The decode shader reads every projection's packed weights. The fallback
  // handles empty projections individually and keeps nonempty projections active.
  const bool has_empty_weights = q_b->Shape().Size() == 0 || k_b->Shape().Size() == 0 || v_b->Shape().Size() == 0;
  // M=2-3 favor the K-parallel unfused kernel on Intel TGL; M=4 uses the tiled unfused kernel.
  const bool use_fused_dp4a = (M == 1 || M == kMinMForTileOptimization) &&
                              !has_empty_weights && dp4a_supported && Nkv % 16 == 0 &&
                              context.DeviceLimits().maxStorageBuffersPerShaderStage >= 10;
  const bool would_use_dp4a_unfused = dp4a_supported && !use_fused_dp4a;
  const bool would_use_wide_tile_unfused =
      !would_use_subgroup_unfused && !dp4a_supported && CanApplyWideTileMatMulNBits(M, K, block_size, bits_);
  if (use_fused_dp4a) {
    Tensor normalized_a = context.CreateGPUTensor(a->DataType(), a->Shape());
    if (skip != nullptr) {
      ORT_RETURN_IF_ERROR(RunSkipLayerNormProgram(context, a, skip, norm_scale,
                                                  nullptr, nullptr, epsilon_, true,
                                                  &normalized_a, input_skip_bias_sum));
    } else {
      const auto& shape = a->Shape();
      const int64_t norm_size = shape[shape.NumDimensions() - 1];
      const uint32_t norm_count = narrow<uint32_t>(shape.Size() / norm_size);
      ORT_RETURN_IF_ERROR(onnxruntime::webgpu::RunLayerNormProgram(
          context, a, norm_scale, nullptr, epsilon_, norm_count, norm_size,
          true, &normalized_a, nullptr, nullptr));
    }
    const uint32_t row_count = batch_count * M;
    Tensor packed_a = context.CreateGPUTensor(DataTypeImpl::GetType<uint32_t>(),
                                              TensorShape({row_count, K / 4 + K / 128}));
    ORT_RETURN_IF_ERROR(ApplyDP4AQuantizeCombined(&normalized_a, row_count, K, context, &packed_a));
    const uint32_t num_tiles = CeilDiv(std::max(Nq, Nkv), 4u);
    DP4AFusedDecodeProgram program{false, K};
    program.SetWorkgroupSize(128);
    program.SetDispatchGroupSize(row_count * num_tiles);
    program.AddInputs({{&packed_a, ProgramTensorMetadataDependency::None, 1},
                       {q_b, ProgramTensorMetadataDependency::TypeAndRank, 16},
                       {q_scales, ProgramTensorMetadataDependency::TypeAndRank, 1},
                       {k_b, ProgramTensorMetadataDependency::TypeAndRank, 16},
                       {k_scales, ProgramTensorMetadataDependency::TypeAndRank, 1},
                       {v_b, ProgramTensorMetadataDependency::TypeAndRank, 16},
                       {v_scales, ProgramTensorMetadataDependency::TypeAndRank, 1}})
        .AddOutputs({{q_output, ProgramTensorMetadataDependency::TypeAndRank, 1},
                     {k_output, ProgramTensorMetadataDependency::TypeAndRank, 1},
                     {v_output, ProgramTensorMetadataDependency::TypeAndRank, 1}})
        .AddUniformVariables({Nq, Nkv, K, batch_count, num_tiles, M, 32u, K / 32u})
        .CacheHint(DP4AFusedActivationTileWords(K), K > kDP4AFusedActivationTileK);
    return context.RunProgram(program);
  }
  if (has_empty_weights || would_use_subgroup_unfused || would_use_dp4a_unfused || would_use_wide_tile_unfused ||
      M != 1) {
    Tensor normalized_a = context.CreateGPUTensor(a->DataType(), a->Shape());

    if (skip != nullptr) {
      ORT_RETURN_IF_ERROR(RunSkipLayerNormProgram(context, a, skip, norm_scale,
                                                  /*beta=*/nullptr, /*bias=*/nullptr,
                                                  epsilon_, /*simplified=*/true,
                                                  &normalized_a, input_skip_bias_sum));
    } else {
      const auto& a_shape = a->Shape();
      const int64_t norm_size = a_shape[a_shape.NumDimensions() - 1];
      const uint32_t norm_count = onnxruntime::narrow<uint32_t>(a_shape.Size() / norm_size);
      ORT_RETURN_IF_ERROR(onnxruntime::webgpu::RunLayerNormProgram(
          context, a, norm_scale, /*bias=*/nullptr, epsilon_, norm_count, norm_size,
          /*simplified=*/true, &normalized_a, /*mean=*/nullptr, /*inv_std_dev=*/nullptr));
    }

    ORT_RETURN_IF_ERROR(ApplyMatMulNBits(&normalized_a, q_b, q_scales, nullptr, nullptr,
                                         K_, Nq_, block_size_, accuracy_level_, bits_, context, q_output));
    ORT_RETURN_IF_ERROR(ApplyMatMulNBits(&normalized_a, k_b, k_scales, nullptr, nullptr,
                                         K_, Nkv_, block_size_, accuracy_level_, bits_, context, k_output));
    ORT_RETURN_IF_ERROR(ApplyMatMulNBits(&normalized_a, v_b, v_scales, nullptr, nullptr,
                                         K_, Nkv_, block_size_, accuracy_level_, bits_, context, v_output));
    return Status::OK();
  }

  // For the partial-fuse path, run [Skip]SimplifiedLayerNormalization into a scratch tensor
  // first, then point the decode program at the normalized tensor with the norm/skip bindings
  // turned off. The user-visible residual passthrough (input_skip_bias_sum) is produced by the
  // skip-norm op directly, so the decode program never needs to write it itself.
  std::optional<Tensor> normalized_a_storage;
  const Tensor* decode_a = a;
  if (exceeds_storage_buffer_limit) {
    normalized_a_storage.emplace(context.CreateGPUTensor(a->DataType(), a->Shape()));
    if (skip != nullptr) {
      ORT_RETURN_IF_ERROR(RunSkipLayerNormProgram(context, a, skip, norm_scale,
                                                  /*beta=*/nullptr, /*bias=*/nullptr,
                                                  epsilon_, /*simplified=*/true,
                                                  &*normalized_a_storage,
                                                  input_skip_bias_sum));
    } else {
      const auto& a_shape = a->Shape();
      const int64_t norm_size = a_shape[a_shape.NumDimensions() - 1];
      const uint32_t norm_count = onnxruntime::narrow<uint32_t>(a_shape.Size() / norm_size);
      ORT_RETURN_IF_ERROR(onnxruntime::webgpu::RunLayerNormProgram(
          context, a, norm_scale, /*bias=*/nullptr, epsilon_, norm_count, norm_size,
          /*simplified=*/true, &*normalized_a_storage, /*mean=*/nullptr,
          /*inv_std_dev=*/nullptr));
    }
    decode_a = &*normalized_a_storage;
  }

  const uint32_t components_a = GetMaxComponents(K);
  const uint32_t block_size_per_col = block_size;
  const uint32_t n_blocks_per_col = (K + block_size_per_col - 1) / block_size_per_col;
  const uint32_t blob_size = (block_size_per_col / 8) * static_cast<uint32_t>(bits_);
  const uint32_t blob_size_in_words = blob_size / 4;
  const uint32_t components_b = GetMaxComponents(blob_size_in_words);
  constexpr uint32_t kU32Components = 4;
  const uint32_t components_b_with_u32 = components_b * kU32Components;
  const uint32_t K_of_b = (n_blocks_per_col * blob_size) / components_b_with_u32;
  const bool single_scale_weights =
      q_scales->Shape().Size() == 1 && k_scales->Shape().Size() == 1 && v_scales->Shape().Size() == 1;

  uint32_t workgroup_size = 128;
  uint32_t tile_size = 8;
  uint32_t tile_size_k_vec = (context.AdapterInfo().vendor == std::string_view{"intel"}) ? 16u : 32u;

  const uint32_t elements_in_value_b = components_b * (32u / onnxruntime::narrow<uint32_t>(bits_));
  const uint32_t tile_size_k = tile_size_k_vec * elements_in_value_b;
  const uint32_t k_tile_iterations = K / tile_size_k;

  // Decode-program-level skip bindings: only used by the fully-fused path. The partial-fuse
  // path has already merged the residual upstream and exposed the residual passthrough output
  // through the layer-norm op, so the decode program runs with skip_input/skip_output disabled.
  const bool decode_has_norm = !exceeds_storage_buffer_limit;
  const bool decode_has_skip_input = !exceeds_storage_buffer_limit && skip != nullptr;
  const bool decode_has_skip_output = !exceeds_storage_buffer_limit && input_skip_bias_sum != nullptr;
  Tensor* decode_input_skip_bias_sum = decode_has_skip_output ? input_skip_bias_sum : nullptr;

  uint32_t k_unroll_tiles = 1;
  if ((K % tile_size_k) == 0) {
    if (k_tile_iterations >= 8 && std::max(Nq, Nkv) <= 2048 &&
        context.AdapterInfo().vendor != std::string_view{"intel"}) {
      k_unroll_tiles = 4;
    } else if (k_tile_iterations >= 4) {
      k_unroll_tiles = 2;
    }
  }

  const uint32_t num_N_tile = CeilDiv(std::max(Nq, Nkv), tile_size);
  const bool acc_f32 = context.EnableMatmulFp32Accumulation();
  MatMulNBitsQkvDecodeProgram program{tile_size,
                                      single_scale_weights,
                                      tile_size_k_vec,
                                      k_unroll_tiles,
                                      decode_has_norm,
                                      decode_has_skip_input,
                                      decode_has_skip_output,
                                      acc_f32};
  program.SetWorkgroupSize(workgroup_size);
  program.SetDispatchGroupSize(num_N_tile, 1, batch_count);
  program
      .AddInput({decode_a, ProgramTensorMetadataDependency::TypeAndRank, static_cast<int>(components_a)});
  if (decode_has_skip_input) {
    program.AddInput({skip, ProgramTensorMetadataDependency::TypeAndRank, static_cast<int>(components_a)});
  }
  if (decode_has_norm) {
    program.AddInput({norm_scale, ProgramTensorMetadataDependency::TypeAndRank, static_cast<int>(components_a)});
  }
  program
      .AddInputs({{q_b, ProgramTensorMetadataDependency::TypeAndRank, static_cast<int>(components_b_with_u32)},
                  {q_scales, ProgramTensorMetadataDependency::TypeAndRank},
                  {k_b, ProgramTensorMetadataDependency::TypeAndRank, static_cast<int>(components_b_with_u32)},
                  {k_scales, ProgramTensorMetadataDependency::TypeAndRank},
                  {v_b, ProgramTensorMetadataDependency::TypeAndRank, static_cast<int>(components_b_with_u32)},
                  {v_scales, ProgramTensorMetadataDependency::TypeAndRank}})
      .AddOutputs({{q_output, ProgramTensorMetadataDependency::TypeAndRank},
                   {k_output, ProgramTensorMetadataDependency::TypeAndRank},
                   {v_output, ProgramTensorMetadataDependency::TypeAndRank}})
      .AddUniformVariables({{Nq},
                            {Nkv},
                            {K},
                            {K / components_a},
                            {K_of_b},
                            {block_size},
                            {n_blocks_per_col},
                            {num_N_tile},
                            {batch_count},
                            {decode_has_skip_input ? onnxruntime::narrow<uint32_t>(skip->Shape().Size()) : 0u},
                            {epsilon_}})
      .CacheHint(Nq,
                 Nkv,
                 K,
                 tile_size,
                 tile_size_k_vec,
                 k_unroll_tiles,
                 single_scale_weights,
                 decode_has_norm,
                 decode_has_skip_input,
                 decode_has_skip_output,
                 acc_f32,
                 "decode_qkv_sln");
  if (decode_has_skip_output) {
    program.AddOutput({decode_input_skip_bias_sum,
                       ProgramTensorMetadataDependency::TypeAndRank,
                       static_cast<int>(components_a)});
  }

  return context.RunProgram(program);
}

// Reuse the base QKV decode shader when all three up-adapter tensors are empty.
class MatMulNBitsQLoRAQkv final : public MatMulNBitsQkv {
 public:
  explicit MatMulNBitsQLoRAQkv(const OpKernelInfo& info) : MatMulNBitsQkv(info) {
    ORT_ENFORCE(block_size_ == 32 && K_ > 0 && K_ % 32 == 0 && Nq_ > 0 && Nkv_ > 0 &&
                    info.GetAttr<int64_t>("lora_bits") == 8 &&
                    info.GetAttr<int64_t>("lora_block_size") == 32,
                "WebGPU MatMulNBitsQLoRAQkv requires 4-bit block-32 base and 8-bit block-32 adapters.");
  }

  Status ComputeInternal(onnxruntime::webgpu::ComputeContext& context) const override {
    ORT_RETURN_IF(context.Input<Tensor>(5) != nullptr || context.Input<Tensor>(8) != nullptr ||
                      context.Input<Tensor>(11) != nullptr,
                  "MatMulNBitsQLoRAQkv does not support projection biases.");
    ORT_RETURN_IF_ERROR(ValidateQLoRAPackedAdapters(context.Input<Tensor>(12), context.Input<Tensor>(14), K_, Nq_));
    ORT_RETURN_IF_ERROR(ValidateQLoRAPackedAdapters(context.Input<Tensor>(16), context.Input<Tensor>(18), K_, Nkv_));
    ORT_RETURN_IF_ERROR(ValidateQLoRAPackedAdapters(context.Input<Tensor>(20), context.Input<Tensor>(22), K_, Nkv_));
    if (context.Input<Tensor>(14)->Shape().Size() == 0 &&
        context.Input<Tensor>(18)->Shape().Size() == 0 &&
        context.Input<Tensor>(22)->Shape().Size() == 0) {
      ORT_RETURN_IF_ERROR(ValidateQLoRABaseWeights(context.Input<Tensor>(3), context.Input<Tensor>(4), K_, Nq_));
      ORT_RETURN_IF_ERROR(ValidateQLoRABaseWeights(context.Input<Tensor>(6), context.Input<Tensor>(7), K_, Nkv_));
      ORT_RETURN_IF_ERROR(ValidateQLoRABaseWeights(context.Input<Tensor>(9), context.Input<Tensor>(10), K_, Nkv_));
      return MatMulNBitsQkv::ComputeInternal(context);
    }

    const Tensor* a = context.Input<Tensor>(0);
    const Tensor* skip = context.Input<Tensor>(1);
    const Tensor* norm_scale = context.Input<Tensor>(2);
    ORT_RETURN_IF_NOT(norm_scale != nullptr, "MatMulNBitsQLoRAQkv requires norm_scale.");
    ORT_RETURN_IF_NOT(norm_scale->Shape().Size() == K_,
                      "MatMulNBitsQLoRAQkv requires norm_scale to contain K elements.");
    MatMulComputeHelper helper;
    ORT_RETURN_IF_ERROR(helper.Compute(a->Shape(), TensorShape({Nq_, K_}), false, true));
    auto q_shape = helper.OutputShape();
    auto kv_dims = q_shape.AsShapeVector();
    kv_dims.back() = Nkv_;
    TensorShape kv_shape(kv_dims);
    Tensor* q = context.Output(0, q_shape);
    Tensor* k = context.Output(1, kv_shape);
    Tensor* v = context.Output(2, kv_shape);
    Tensor* skip_sum = skip != nullptr && context.OutputCount() > 3 ? context.Output(3, a->Shape()) : nullptr;
    if (q->Shape().Size() == 0) return Status::OK();

    Tensor normalized = context.CreateGPUTensor(a->DataType(), a->Shape());
    if (skip != nullptr) {
      ORT_RETURN_IF_ERROR(RunSkipLayerNormProgram(context, a, skip, norm_scale,
                                                  nullptr, nullptr, epsilon_, true, &normalized, skip_sum));
    } else {
      const auto& shape = a->Shape();
      const int64_t norm_size = shape[shape.NumDimensions() - 1];
      const uint32_t norm_count = narrow<uint32_t>(shape.Size() / norm_size);
      ORT_RETURN_IF_ERROR(onnxruntime::webgpu::RunLayerNormProgram(
          context, a, norm_scale, nullptr, epsilon_, norm_count, norm_size,
          true, &normalized, nullptr, nullptr));
    }

    Tensor* outputs[] = {q, k, v};
    const int64_t sizes[] = {Nq_, Nkv_, Nkv_};
    const int base_slots[] = {3, 6, 9};
    const int adapter_slots[] = {12, 16, 20};
    DP4AQuantizedInput shared_quantized_x;
    std::optional<Tensor> packed_subgroup_input;
    const uint32_t m = narrow<uint32_t>(normalized.Shape()[normalized.Shape().NumDimensions() - 2]);
    const uint32_t subgroup_rows = narrow<uint32_t>(normalized.Shape().Size() / K_);
    // The subgroup matrix triple down shader fits within ten storage bindings.
    // Keep decode-sized M on the default path; the batched subgroup path is slower there.
    if (IsShortPrefillM(m) && subgroup_rows > 0 && K_ % 32 == 0 && accuracy_level_ == 4 &&
        context.DeviceLimits().maxStorageBuffersPerShaderStage >= 10 &&
        context.Input<Tensor>(14)->Shape().Size() != 0 &&
        context.Input<Tensor>(18)->Shape().Size() != 0 &&
        context.Input<Tensor>(22)->Shape().Size() != 0 &&
        context.Input<Tensor>(12)->Shape()[0] == 32 &&
        context.Input<Tensor>(16)->Shape()[0] == 32 &&
        context.Input<Tensor>(20)->Shape()[0] == 32) {
      const auto component_type = normalized.IsDataType<MLFloat16>()
                                      ? wgpu::SubgroupMatrixComponentType::F16
                                      : wgpu::SubgroupMatrixComponentType::F32;
      const auto down_config = SelectSubgroupMatrixConfig(
          context, {{component_type, wgpu::SubgroupMatrixComponentType::F32, 8, 8, 8, 32, false}});
      if (down_config.has_value()) {
        auto t_shape = normalized.Shape().AsShapeVector();
        t_shape.back() = 32;
        Tensor t_q = context.CreateGPUTensor(a->DataType(), TensorShape(t_shape));
        Tensor t_k = context.CreateGPUTensor(a->DataType(), TensorShape(t_shape));
        Tensor t_v = context.CreateGPUTensor(a->DataType(), TensorShape(t_shape));
        ORT_RETURN_IF_ERROR(ApplyBatchedSubgroupMatrixQLoRADown(
            &normalized,
            context.Input<Tensor>(12), context.Input<Tensor>(13), &t_q,
            context.Input<Tensor>(16), context.Input<Tensor>(17), &t_k,
            context.Input<Tensor>(20), context.Input<Tensor>(21), &t_v,
            subgroup_rows, 32, narrow<uint32_t>(K_), *down_config, context));
        ORT_RETURN_IF_ERROR(ApplyMatMulNBitsQLoRAUpWithT(
            &normalized, context.Input<Tensor>(3), context.Input<Tensor>(4),
            context.Input<Tensor>(14), context.Input<Tensor>(15), &t_q,
            K_, Nq_, accuracy_level_, context, q, shared_quantized_x, &packed_subgroup_input));
        ORT_RETURN_IF_ERROR(ApplyMatMulNBitsQLoRAUpWithT(
            &normalized, context.Input<Tensor>(6), context.Input<Tensor>(7),
            context.Input<Tensor>(18), context.Input<Tensor>(19), &t_k,
            K_, Nkv_, accuracy_level_, context, k, shared_quantized_x, &packed_subgroup_input));
        return ApplyMatMulNBitsQLoRAUpWithT(
            &normalized, context.Input<Tensor>(9), context.Input<Tensor>(10),
            context.Input<Tensor>(22), context.Input<Tensor>(23), &t_v,
            K_, Nkv_, accuracy_level_, context, v, shared_quantized_x, &packed_subgroup_input);
      }
    }
    const bool can_batch_down = ShouldBatchQLoRADownForPrefill(context, normalized, m) &&
                                K_ % 32 == 0 && accuracy_level_ == 4 &&
                                Nq_ % 16 == 0 && Nkv_ % 16 == 0 &&
                                context.Input<Tensor>(14)->Shape().Size() != 0 &&
                                context.Input<Tensor>(18)->Shape().Size() != 0 &&
                                context.Input<Tensor>(22)->Shape().Size() != 0 &&
                                context.Input<Tensor>(12)->Shape()[0] == 32 &&
                                context.Input<Tensor>(16)->Shape()[0] == 32 &&
                                context.Input<Tensor>(20)->Shape()[0] == 32;
    const bool can_batch_dp4a_down =
        can_batch_down && CanApplyDP4AMatrixMatMulNBits(context, accuracy_level_, 32, 32, narrow<uint32_t>(K_),
                                                        GetMaxComponents(narrow<uint32_t>(K_)), m, q);
    // The triple down program binds two shared inputs, six adapter inputs, and three outputs.
    if (can_batch_dp4a_down && context.DeviceLimits().maxStorageBuffersPerShaderStage >= 11) {
      const uint32_t rows = narrow<uint32_t>(normalized.Shape().Size() / K_);
      ORT_RETURN_IF_ERROR(EnsureDP4AQuantizedInput(&normalized, rows / m, m, narrow<uint32_t>(K_),
                                                   context, shared_quantized_x));
      auto t_shape = normalized.Shape().AsShapeVector();
      t_shape.back() = 32;
      Tensor t_q = context.CreateGPUTensor(a->DataType(), TensorShape(t_shape));
      Tensor t_k = context.CreateGPUTensor(a->DataType(), TensorShape(t_shape));
      Tensor t_v = context.CreateGPUTensor(a->DataType(), TensorShape(t_shape));
      ORT_RETURN_IF_ERROR(ApplyTripleQLoRADown(
          context, shared_quantized_x,
          context.Input<Tensor>(12), context.Input<Tensor>(13), &t_q,
          context.Input<Tensor>(16), context.Input<Tensor>(17), &t_k,
          context.Input<Tensor>(20), context.Input<Tensor>(21), &t_v,
          rows, narrow<uint32_t>(K_)));
      ORT_RETURN_IF_ERROR(ApplyMatMulNBitsQLoRAUpWithT(
          &normalized, context.Input<Tensor>(3), context.Input<Tensor>(4),
          context.Input<Tensor>(14), context.Input<Tensor>(15), &t_q,
          K_, Nq_, accuracy_level_, context, q, shared_quantized_x, &packed_subgroup_input));
      ORT_RETURN_IF_ERROR(ApplyMatMulNBitsQLoRAUpWithT(
          &normalized, context.Input<Tensor>(6), context.Input<Tensor>(7),
          context.Input<Tensor>(18), context.Input<Tensor>(19), &t_k,
          K_, Nkv_, accuracy_level_, context, k, shared_quantized_x, &packed_subgroup_input));
      return ApplyMatMulNBitsQLoRAUpWithT(
          &normalized, context.Input<Tensor>(9), context.Input<Tensor>(10),
          context.Input<Tensor>(22), context.Input<Tensor>(23), &t_v,
          K_, Nkv_, accuracy_level_, context, v, shared_quantized_x, &packed_subgroup_input);
    }
    if (can_batch_down) {
      const auto component_type = normalized.IsDataType<MLFloat16>()
                                      ? wgpu::SubgroupMatrixComponentType::F16
                                      : wgpu::SubgroupMatrixComponentType::F32;
      const auto down_config = SelectSubgroupMatrixConfig(
          context, {{component_type, wgpu::SubgroupMatrixComponentType::F32, 8, 8, 8, 32, false}});
      if (down_config.has_value()) {
        auto t_shape = normalized.Shape().AsShapeVector();
        t_shape.back() = 32;
        Tensor t_q = context.CreateGPUTensor(a->DataType(), TensorShape(t_shape));
        Tensor t_k = context.CreateGPUTensor(a->DataType(), TensorShape(t_shape));
        ORT_RETURN_IF_ERROR(ApplyBatchedSubgroupMatrixQLoRADown(
            &normalized,
            context.Input<Tensor>(12), context.Input<Tensor>(13), &t_q,
            context.Input<Tensor>(16), context.Input<Tensor>(17), &t_k,
            nullptr, nullptr, nullptr,
            subgroup_rows, 32, narrow<uint32_t>(K_), *down_config, context));
        ORT_RETURN_IF_ERROR(ApplyMatMulNBitsQLoRAUpWithT(
            &normalized, context.Input<Tensor>(3), context.Input<Tensor>(4),
            context.Input<Tensor>(14), context.Input<Tensor>(15), &t_q,
            K_, Nq_, accuracy_level_, context, q, shared_quantized_x, &packed_subgroup_input));
        ORT_RETURN_IF_ERROR(ApplyMatMulNBitsQLoRAUpWithT(
            &normalized, context.Input<Tensor>(6), context.Input<Tensor>(7),
            context.Input<Tensor>(18), context.Input<Tensor>(19), &t_k,
            K_, Nkv_, accuracy_level_, context, k, shared_quantized_x, &packed_subgroup_input));
        return ApplyMatMulNBitsQLoRA(
            &normalized, context.Input<Tensor>(9), context.Input<Tensor>(10),
            context.Input<Tensor>(20), context.Input<Tensor>(21),
            context.Input<Tensor>(22), context.Input<Tensor>(23),
            K_, Nkv_, accuracy_level_, context, v, &shared_quantized_x);
      }
    }
    // Two down projections need eight storage buffers; run V separately on smaller devices.
    if (can_batch_dp4a_down) {
      const uint32_t rows = narrow<uint32_t>(normalized.Shape().Size() / K_);
      ORT_RETURN_IF_ERROR(EnsureDP4AQuantizedInput(&normalized, rows / m, m, narrow<uint32_t>(K_),
                                                   context, shared_quantized_x));
      auto t_shape = normalized.Shape().AsShapeVector();
      t_shape.back() = 32;
      Tensor t_q = context.CreateGPUTensor(a->DataType(), TensorShape(t_shape));
      Tensor t_k = context.CreateGPUTensor(a->DataType(), TensorShape(t_shape));
      ORT_RETURN_IF_ERROR(ApplyBatchedQLoRADown(
          context, shared_quantized_x,
          context.Input<Tensor>(12), context.Input<Tensor>(13), &t_q,
          context.Input<Tensor>(16), context.Input<Tensor>(17), &t_k,
          rows, narrow<uint32_t>(K_)));
      ORT_RETURN_IF_ERROR(ApplyMatMulNBitsQLoRAUpWithT(
          &normalized, context.Input<Tensor>(3), context.Input<Tensor>(4),
          context.Input<Tensor>(14), context.Input<Tensor>(15), &t_q,
          K_, Nq_, accuracy_level_, context, q, shared_quantized_x, &packed_subgroup_input));
      ORT_RETURN_IF_ERROR(ApplyMatMulNBitsQLoRAUpWithT(
          &normalized, context.Input<Tensor>(6), context.Input<Tensor>(7),
          context.Input<Tensor>(18), context.Input<Tensor>(19), &t_k,
          K_, Nkv_, accuracy_level_, context, k, shared_quantized_x, &packed_subgroup_input));
      return ApplyMatMulNBitsQLoRA(
          &normalized, context.Input<Tensor>(9), context.Input<Tensor>(10),
          context.Input<Tensor>(20), context.Input<Tensor>(21),
          context.Input<Tensor>(22), context.Input<Tensor>(23),
          K_, Nkv_, accuracy_level_, context, v, &shared_quantized_x);
    }
    for (int i = 0; i < 3; ++i) {
      const int base = base_slots[i];
      const int adapter = adapter_slots[i];
      ORT_RETURN_IF_ERROR(ApplyMatMulNBitsQLoRA(
          &normalized, context.Input<Tensor>(base), context.Input<Tensor>(base + 1),
          context.Input<Tensor>(adapter), context.Input<Tensor>(adapter + 1),
          context.Input<Tensor>(adapter + 2), context.Input<Tensor>(adapter + 3),
          K_, sizes[i], accuracy_level_, context, outputs[i], &shared_quantized_x));
    }
    return Status::OK();
  }
};

ONNX_OPERATOR_KERNEL_EX(
    MatMulNBitsQLoRAQkv, kMSDomain, 1, kWebGpuExecutionProvider,
    (*KernelDefBuilder::Create())
        .TypeConstraint("T1", WebGpuSupportedFloatTypes())
        .TypeConstraint("T2", DataTypeImpl::GetTensorType<uint8_t>()),
    MatMulNBitsQLoRAQkv);

}  // namespace webgpu
}  // namespace contrib
}  // namespace onnxruntime
