// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "contrib_ops/webgpu/quantization/matmul_nbits_mlp.h"

#include <optional>

#include "contrib_ops/webgpu/quantization/matmul_nbits.h"
#include "contrib_ops/webgpu/quantization/matmul_nbits_qlora.h"
#include "contrib_ops/webgpu/quantization/matmul_nbits_common.h"
#include "contrib_ops/webgpu/quantization/subgroup_matrix_matmul_nbits.h"
#include "contrib_ops/webgpu/quantization/dp4a_matmul_nbits.h"
#include "contrib_ops/webgpu/bert/skip_layer_norm.h"
#include "contrib_ops/webgpu/webgpu_contrib_kernels.h"
#include "core/common/make_string.h"
#include "core/providers/cpu/math/matmul_helper.h"
#include "core/providers/webgpu/nn/layer_norm.h"
#include "core/providers/webgpu/shader_helper.h"
#include "core/providers/webgpu/webgpu_supported_types.h"
#include "core/providers/webgpu/webgpu_utils.h"

namespace onnxruntime {
namespace contrib {
namespace webgpu {

Status ParseMlpActivation(std::string_view name, MlpActivationKind* out) {
  if (name == "silu") {
    *out = MlpActivationKind::Silu;
    return Status::OK();
  }
  return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                         "MatMulNBitsMlp: activation '", name, "' is not supported.");
}

namespace {

constexpr uint32_t kFusedDecodeFastPathBits = 4u;
constexpr uint32_t kFusedDecodeFastPathBlockSize = 32u;

// Emits the WGSL expression that applies the gate activation. The result must use
// the variable names produced by the inline kernel (`gate_value`) and the shader
// template (`gate_output_value`), so callers pass the gate operand variable name.
// Adding a new activation here is the kernel-side counterpart to extending the
// MlpActivationKind enum.
std::string EmitGateActivationExpr(MlpActivationKind kind, std::string_view gate_var) {
  switch (kind) {
    case MlpActivationKind::Silu:
      // SiLU(x) = x * sigmoid(x)
      // MakeString avoids a GCC 14 -Warray-bounds false positive from std::string concatenation here.
      return MakeString(gate_var, " * (one / (one + exp(-", gate_var, ")))");
  }
  ORT_THROW("MatMulNBitsMlp: unhandled MlpActivationKind ", static_cast<uint32_t>(kind));
}

class MatMulNBitsMlpDecodeProgram final : public Program<MatMulNBitsMlpDecodeProgram> {
 public:
  MatMulNBitsMlpDecodeProgram(uint32_t tile_size,
                              bool has_gate_bias,
                              bool has_up_bias,
                              bool has_norm_input,
                              bool has_skip_input,
                              bool has_skip_output,
                              bool single_scale_weights,
                              uint32_t tile_size_k_vec,
                              uint32_t k_unroll_tiles,
                              MlpActivationKind activation_kind,
                              bool acc_f32)
      : Program{"MatMulNBitsMlpDecode"},
        tile_size_(tile_size),
        has_gate_bias_(has_gate_bias),
        has_up_bias_(has_up_bias),
        has_norm_input_(has_norm_input),
        has_skip_input_(has_skip_input),
        has_skip_output_(has_skip_output),
        single_scale_weights_(single_scale_weights),
        tile_size_k_vec_(tile_size_k_vec),
        k_unroll_tiles_(k_unroll_tiles),
        activation_kind_(activation_kind),
        acc_f32_(acc_f32) {}

  Status GenerateShaderCode(ShaderHelper& shader) const override {
    const ShaderVariableHelper* gate_bias = nullptr;
    const ShaderVariableHelper* up_bias = nullptr;
    const auto& a = shader.AddInput("input_a", ShaderUsage::UseValueTypeAlias | ShaderUsage::UseElementTypeAlias);
    const auto* skip = has_skip_input_ ? &shader.AddInput("skip", ShaderUsage::UseValueTypeAlias | ShaderUsage::UseElementTypeAlias) : nullptr;
    const auto* norm_scale = has_norm_input_ ? &shader.AddInput("norm_scale", ShaderUsage::UseValueTypeAlias) : nullptr;
    const auto& gate_b = shader.AddInput("gate_b");
    const auto& gate_scales_b = shader.AddInput("gate_scales_b");
    const auto& up_b = shader.AddInput("up_b");
    const auto& up_scales_b = shader.AddInput("up_scales_b");
    if (has_gate_bias_) {
      gate_bias = &shader.AddInput("gate_bias", ShaderUsage::UseUniform);
    }
    if (has_up_bias_) {
      up_bias = &shader.AddInput("up_bias", ShaderUsage::UseUniform);
    }
    const auto& output = shader.AddOutput("output",
                                          ShaderUsage::UseElementTypeAlias);
    const auto* input_skip_bias_sum = has_skip_output_
                                          ? &shader.AddOutput("input_skip_bias_sum",
                                                              ShaderUsage::UseValueTypeAlias |
                                                                  ShaderUsage::UseElementTypeAlias)
                                          : nullptr;
    const uint32_t components_a = a.NumComponents();
    const uint32_t components_b = gate_b.NumComponents() / 4;
    const uint32_t tile_size_k_vec = tile_size_k_vec_;
    const uint32_t elements_in_value_b = components_b * 8u;
    const uint32_t tile_size_k = tile_size_k_vec * elements_in_value_b;
    const uint32_t a_length_per_tile = tile_size_k / components_a;
    const uint32_t sub_tile_count = WorkgroupSizeX() / tile_size_k_vec;

    // Template parameters are identical across the (has_skip_input, has_norm_input,
    // has_skip_output) combinations; only the AddInput/AddOutput wiring upstream changes.
    // The template's own #if directives select the appropriate code paths.
    return WGSL_TEMPLATE_APPLY(shader, "quantization/matmul_nbits_mlp.wgsl.template",
                               WGSL_TEMPLATE_PARAMETER(a_length_per_tile, a_length_per_tile),
                               WGSL_TEMPLATE_PARAMETER(acc_f32, acc_f32_),
                               WGSL_TEMPLATE_PARAMETER(activation_kind, static_cast<uint32_t>(activation_kind_)),
                               WGSL_TEMPLATE_PARAMETER(component_a, components_a),
                               WGSL_TEMPLATE_PARAMETER(component_b, components_b),
                               WGSL_TEMPLATE_PARAMETER(elements_in_value_b, elements_in_value_b),
                               WGSL_TEMPLATE_PARAMETER(has_gate_bias, has_gate_bias_),
                               WGSL_TEMPLATE_PARAMETER(has_norm_input, has_norm_input_),
                               WGSL_TEMPLATE_PARAMETER(has_skip_input, has_skip_input_),
                               WGSL_TEMPLATE_PARAMETER(has_skip_output, has_skip_output_),
                               WGSL_TEMPLATE_PARAMETER(has_up_bias, has_up_bias_),
                               WGSL_TEMPLATE_PARAMETER(k_unroll_tiles, k_unroll_tiles_),
                               WGSL_TEMPLATE_PARAMETER(single_scale_weights, single_scale_weights_),
                               WGSL_TEMPLATE_PARAMETER(sub_tile_count, sub_tile_count),
                               WGSL_TEMPLATE_PARAMETER(tile_size, tile_size_),
                               WGSL_TEMPLATE_PARAMETER(tile_size_k, tile_size_k),
                               WGSL_TEMPLATE_PARAMETER(tile_size_k_vec, tile_size_k_vec),
                               WGSL_TEMPLATE_VARIABLE(a, a),
                               WGSL_TEMPLATE_VARIABLE(gate_b, gate_b),
                               WGSL_TEMPLATE_OPTIONAL_VARIABLE(gate_bias, gate_bias),
                               WGSL_TEMPLATE_VARIABLE(gate_scales_b, gate_scales_b),
                               WGSL_TEMPLATE_OPTIONAL_VARIABLE(input_skip_bias_sum, input_skip_bias_sum),
                               WGSL_TEMPLATE_OPTIONAL_VARIABLE(norm_scale, norm_scale),
                               WGSL_TEMPLATE_VARIABLE(output, output),
                               WGSL_TEMPLATE_OPTIONAL_VARIABLE(skip, skip),
                               WGSL_TEMPLATE_VARIABLE(up_b, up_b),
                               WGSL_TEMPLATE_OPTIONAL_VARIABLE(up_bias, up_bias),
                               WGSL_TEMPLATE_VARIABLE(up_scales_b, up_scales_b));
  }

  WEBGPU_PROGRAM_DEFINE_UNIFORM_VARIABLES(
      {"N", ProgramUniformVariableDataType::Uint32},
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
  bool has_gate_bias_;
  bool has_up_bias_;
  bool has_norm_input_;
  bool has_skip_input_;
  bool has_skip_output_;
  bool single_scale_weights_;
  uint32_t tile_size_k_vec_;
  uint32_t k_unroll_tiles_;
  MlpActivationKind activation_kind_;
  bool acc_f32_;
};

class MatMulNBitsMlpProgram final : public Program<MatMulNBitsMlpProgram> {
 public:
  explicit MatMulNBitsMlpProgram(MlpActivationKind activation_kind)
      : Program{"MatMulNBitsMlp"}, activation_kind_(activation_kind) {
    CacheHint(static_cast<uint32_t>(activation_kind_));
  }

  Status GenerateShaderCode(ShaderHelper& shader) const override {
    const auto& gate = shader.AddInput("gate", ShaderUsage::UseUniform | ShaderUsage::UseValueTypeAlias | ShaderUsage::UseElementTypeAlias);
    const auto& up = shader.AddInput("up", ShaderUsage::UseUniform | ShaderUsage::UseValueTypeAlias | ShaderUsage::UseElementTypeAlias);
    const auto& output = shader.AddOutput("output", ShaderUsage::UseUniform | ShaderUsage::UseValueTypeAlias);

    shader.MainFunctionBody() << shader.GuardAgainstOutOfBoundsWorkgroupSizes("uniforms.vec_size")
                              << "let gate_value = " << gate.GetByOffset("global_idx") << ";\n"
                              << "let up_value = " << up.GetByOffset("global_idx") << ";\n"
                              << "let one = output_value_t(1.0);\n"
                              << "let activated_value = " << EmitGateActivationExpr(activation_kind_, "gate_value") << ";\n"
                              << output.SetByOffset("global_idx", "activated_value * up_value");

    return Status::OK();
  }

  WEBGPU_PROGRAM_DEFINE_UNIFORM_VARIABLES({"vec_size", ProgramUniformVariableDataType::Uint32});

 private:
  MlpActivationKind activation_kind_;
};

Status ApplyUnfusedMlp(const Tensor* a,
                       const Tensor* gate_b,
                       const Tensor* gate_scales,
                       const Tensor* gate_bias,
                       const Tensor* up_b,
                       const Tensor* up_scales,
                       const Tensor* up_bias,
                       int64_t K,
                       int64_t N,
                       int64_t block_size,
                       int64_t accuracy_level,
                       int64_t bits,
                       MlpActivationKind activation_kind,
                       onnxruntime::webgpu::ComputeContext& context,
                       Tensor* y) {
  MatMulComputeHelper helper;
  TensorShape b_shape({N, K});
  ORT_RETURN_IF_ERROR(helper.Compute(a->Shape(), b_shape, false, true));
  const auto output_shape = helper.OutputShape();

  Tensor gate_output = context.CreateGPUTensor(a->DataType(), output_shape);
  Tensor up_output = context.CreateGPUTensor(a->DataType(), output_shape);

  ORT_RETURN_IF_ERROR(ApplyMatMulNBits(a, gate_b, gate_scales, nullptr, gate_bias, K, N, block_size, accuracy_level, bits, context, &gate_output));
  ORT_RETURN_IF_ERROR(ApplyMatMulNBits(a, up_b, up_scales, nullptr, up_bias, K, N, block_size, accuracy_level, bits, context, &up_output));

  const uint32_t data_size = onnxruntime::narrow<uint32_t>(y->Shape().Size());
  const uint32_t vec_size = (data_size + 3u) / 4u;
  MatMulNBitsMlpProgram program{activation_kind};
  program
      .AddInputs({{&gate_output, ProgramTensorMetadataDependency::Type, ProgramInput::Flatten, 4},
                  {&up_output, ProgramTensorMetadataDependency::Type, ProgramInput::Flatten, 4}})
      .AddOutput({y, ProgramTensorMetadataDependency::Type, {vec_size}, 4})
      .SetDispatchGroupSize((vec_size + WORKGROUP_SIZE - 1) / WORKGROUP_SIZE)
      .AddUniformVariables({vec_size});

  return context.RunProgram(program);
}

}  // namespace

ONNX_OPERATOR_KERNEL_EX(
    MatMulNBitsMlp,
    kMSDomain,
    1,
    kWebGpuExecutionProvider,
    (*KernelDefBuilder::Create())
        .TypeConstraint("T1", WebGpuSupportedFloatTypes())
        .TypeConstraint("T2", DataTypeImpl::GetTensorType<uint8_t>()),
    MatMulNBitsMlp);

Status MatMulNBitsMlp::ComputeInternal(onnxruntime::webgpu::ComputeContext& context) const {
  const Tensor* a = context.Input<Tensor>(0);
  const Tensor* skip = context.Input<Tensor>(1);
  const Tensor* norm_scale = context.Input<Tensor>(2);
  const Tensor* gate_b = context.Input<Tensor>(3);
  const Tensor* gate_scales = context.Input<Tensor>(4);
  const Tensor* gate_bias = context.Input<Tensor>(5);
  const Tensor* up_b = context.Input<Tensor>(6);
  const Tensor* up_scales = context.Input<Tensor>(7);
  const Tensor* up_bias = context.InputCount() > 8 ? context.Input<Tensor>(8) : nullptr;

  ORT_ENFORCE(skip == nullptr || norm_scale != nullptr,
              "MatMulNBitsMlp requires norm_scale when skip is present.");

  MatMulComputeHelper helper;
  TensorShape b_shape({N_, K_});
  ORT_RETURN_IF_ERROR(helper.Compute(a->Shape(), b_shape, false, true));
  const auto output_shape = helper.OutputShape();
  const uint32_t batch_count = onnxruntime::narrow<uint32_t>(helper.OutputOffsets().size());
  const uint32_t M = onnxruntime::narrow<uint32_t>(helper.M());
  const uint32_t N = onnxruntime::narrow<uint32_t>(helper.N());
  const uint32_t K = onnxruntime::narrow<uint32_t>(helper.K());
  const uint32_t block_size = onnxruntime::narrow<uint32_t>(block_size_);
  const uint32_t components_a = GetMaxComponents(K);
  const bool single_scale_weights = (block_size == K * N);
  const uint32_t block_size_per_col = single_scale_weights ? K : block_size;
  const uint32_t n_blocks_per_col = (K + block_size_per_col - 1) / block_size_per_col;
  const uint32_t blob_size = (block_size_per_col / 8) * onnxruntime::narrow<uint32_t>(bits_);
  const uint32_t blob_size_in_words = blob_size / 4;
  const uint32_t components_b = GetMaxComponents(blob_size_in_words);
  constexpr uint32_t kU32Components = 4;
  const uint32_t components_b_with_u32 = components_b * kU32Components;
  const uint32_t K_of_b = (n_blocks_per_col * blob_size) / components_b_with_u32;

  Tensor* y = context.Output(0, output_shape);
  Tensor* input_skip_bias_sum = (skip != nullptr && context.OutputCount() > 1)
                                    ? context.Output(1, a->Shape())
                                    : nullptr;
  const uint32_t data_size = onnxruntime::narrow<uint32_t>(y->Shape().Size());
  if (data_size == 0) {
    return Status::OK();
  }

  if (norm_scale != nullptr) {
    ORT_ENFORCE(norm_scale->Shape().Size() == K_, "norm_scale must have shape [K].");
  }

  const bool has_skip_input = skip != nullptr;
  const bool has_skip_output = input_skip_bias_sum != nullptr;

  // The fallback fills empty projections with zero/bias before applying the
  // activation and product; an empty gate with bias need not yield zero.
  const bool is_decode_fast_path_candidate =
      M == 1 &&
      gate_b->Shape().Size() != 0 && up_b->Shape().Size() != 0 &&
      bits_ == kFusedDecodeFastPathBits &&
      block_size == kFusedDecodeFastPathBlockSize;
  const bool has_norm_input = norm_scale != nullptr;

  std::optional<SubgroupMatrixConfig> subgroup_matrix_config;
  const bool would_use_subgroup_unfused =
      CanApplySubgroupMatrixMatMulNBits(context,
                                        block_size,
                                        batch_count,
                                        N,
                                        K,
                                        static_cast<uint32_t>(bits_),
                                        y->DataType() == DataTypeImpl::GetType<MLFloat16>(),
                                        subgroup_matrix_config,
                                        M);
  const bool dp4a_supported =
      CanApplyDP4AMatrixMatMulNBits(context, accuracy_level_, block_size, N, K, static_cast<uint32_t>(bits_),
                                    components_a, M, /*has_weight_idx_indirect=*/false, y);
  const bool would_use_wide_tile_unfused =
      CanApplyWideTileMatMulNBits(M,
                                  K,
                                  block_size,
                                  bits_,
                                  /*has_weight_idx_indirect=*/false,
                                  components_a,
                                  components_b);

  // The row-parallel fused kernel wins for small M; tiled DP4A is faster for larger M.
  // Empty projections use the fallback's zero/bias semantics.
  const bool standalone_keeps_dp4a =
      bits_ != 4 || block_size != 32 || M == 1 ||
      (M < kMinMForTileOptimization && y->IsDataType<float>() &&
       context.AdapterInfo().vendor == std::string_view{"nvidia"});
  const uint32_t row_count = batch_count * M;
  const TensorShape packed_a_shape({row_count, K / 4 + K / 128});
  const bool use_fused_dp4a = M <= kMinMForTileOptimization &&
                              activation_kind_ == MlpActivationKind::Silu &&
                              gate_b->Shape().Size() != 0 && up_b->Shape().Size() != 0 &&
                              block_size != 0 && K % block_size == 0 && dp4a_supported && standalone_keeps_dp4a &&
                              !would_use_subgroup_unfused &&
                              FitsDP4AFusedDecodeBindings(context.DeviceLimits(), packed_a_shape,
                                                          {gate_b, gate_scales, up_b, up_scales, gate_bias, up_bias, y});
  const bool would_use_dp4a_unfused = dp4a_supported && !use_fused_dp4a;
  if (use_fused_dp4a) {
    std::optional<Tensor> normalized;
    const Tensor* projection_input = a;
    if (has_norm_input) {
      normalized.emplace(context.CreateGPUTensor(a->DataType(), a->Shape()));
      if (skip != nullptr) {
        ORT_RETURN_IF_ERROR(RunSkipLayerNormProgram(context, a, skip, norm_scale,
                                                    nullptr, nullptr, epsilon_, true,
                                                    &*normalized, input_skip_bias_sum));
      } else {
        const auto& shape = a->Shape();
        const int64_t norm_size = shape[shape.NumDimensions() - 1];
        const uint32_t norm_count = narrow<uint32_t>(shape.Size() / norm_size);
        ORT_RETURN_IF_ERROR(onnxruntime::webgpu::RunLayerNormProgram(
            context, a, norm_scale, nullptr, epsilon_, norm_count, norm_size,
            true, &*normalized, nullptr, nullptr));
      }
      projection_input = &*normalized;
    }
    Tensor packed_a = context.CreateGPUTensor(DataTypeImpl::GetType<uint32_t>(), packed_a_shape);
    ORT_RETURN_IF_ERROR(ApplyDP4AQuantizeCombined(projection_input, row_count, K, context, &packed_a));
    const uint32_t num_tiles = CeilDiv(N, 4u);
    DP4AFusedDecodeProgram program{true, K, gate_bias != nullptr, up_bias != nullptr, static_cast<uint32_t>(bits_)};
    program.SetWorkgroupSize(128);
    program.SetDispatchGroupSize(row_count * num_tiles);
    const int weight_components = bits_ == 2 ? 8 : 16;
    program.AddInputs({{&packed_a, ProgramTensorMetadataDependency::None, 1},
                       {gate_b, ProgramTensorMetadataDependency::Type, weight_components},
                       {gate_scales, ProgramTensorMetadataDependency::Type, 1},
                       {up_b, ProgramTensorMetadataDependency::Type, weight_components},
                       {up_scales, ProgramTensorMetadataDependency::Type, 1}});
    if (gate_bias) program.AddInput({gate_bias, ProgramTensorMetadataDependency::Type, 1});
    if (up_bias) program.AddInput({up_bias, ProgramTensorMetadataDependency::Type, 1});
    program.AddOutput({y, ProgramTensorMetadataDependency::Type, 1})
        .AddUniformVariables({N, N, K, batch_count, num_tiles, M, block_size, n_blocks_per_col})
        .CacheHint(gate_bias != nullptr, up_bias != nullptr, bits_,
                   DP4AFusedActivationTileWords(K), K > kDP4AFusedActivationTileK);
    return context.RunProgram(program);
  }

  const bool can_use_decode_fast_path =
      is_decode_fast_path_candidate &&
      !would_use_subgroup_unfused &&
      !would_use_dp4a_unfused &&
      !would_use_wide_tile_unfused;

  if (can_use_decode_fast_path) {
    ORT_ENFORCE(bits_ == kFusedDecodeFastPathBits,
                "MatMulNBitsMlpDecodeProgram is specialized for 4-bit weights only.");
    ORT_ENFORCE(block_size == kFusedDecodeFastPathBlockSize,
                "MatMulNBitsMlpDecodeProgram is specialized for block_size=32 only.");

    const bool has_gate_bias = gate_bias != nullptr;
    const bool has_up_bias = up_bias != nullptr;

    // The fully-fused MLP decode shader binds every weight/scale/bias plus the norm/skip
    // tensors as storage buffers. Devices with a tight maxStorageBuffersPerShaderStage
    // (notably macOS Metal at 10) cannot bind that many. For those devices we run the layer
    // norm separately into a scratch tensor and then dispatch a no-norm variant of the
    // decode program (which omits the norm_scale, skip, and skip-output bindings, dropping
    // the storage-buffer count from up to 11 down to 8).
    //
    // Storage-buffer count: input_a + (skip?) + (norm_scale?) + 2 * (weight + scales)
    //                       + output + (skip output?) + (gate_bias?) + (up_bias?)
    const uint32_t required_storage_buffers =
        1u                             // input_a
        + (has_skip_input ? 1u : 0u)   // skip
        + (has_norm_input ? 1u : 0u)   // norm_scale
        + 4u                           // gate/up weights + scales
        + 1u                           // output
        + (has_skip_output ? 1u : 0u)  // skip output
        + (has_gate_bias ? 1u : 0u)    // gate bias
        + (has_up_bias ? 1u : 0u);     // up bias
    const bool exceeds_storage_buffer_limit =
        required_storage_buffers > context.DeviceLimits().maxStorageBuffersPerShaderStage;

    // Optionally pre-normalize a into a scratch tensor and drop the norm/skip bindings
    // from the decode program. The user-visible residual passthrough (input_skip_bias_sum)
    // is produced by the skip-norm op directly in this path.
    std::optional<Tensor> normalized_a_storage;
    const Tensor* decode_a = a;
    if (exceeds_storage_buffer_limit && has_norm_input) {
      normalized_a_storage.emplace(context.CreateGPUTensor(a->DataType(), a->Shape()));
      if (has_skip_input) {
        ORT_RETURN_IF_ERROR(RunSkipLayerNormProgram(context, a, skip, norm_scale,
                                                    /*beta=*/nullptr,
                                                    /*bias=*/nullptr,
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

    // Decode-program-level norm/skip bindings: only used when the device has spare
    // storage-buffer slots. Otherwise they are wired to the pre-normalized input above.
    const bool decode_has_norm_input = has_norm_input && !exceeds_storage_buffer_limit;
    const bool decode_has_skip_input = has_skip_input && !exceeds_storage_buffer_limit;
    const bool decode_has_skip_output = has_skip_output && !exceeds_storage_buffer_limit;

    uint32_t workgroup_size = 128;
    uint32_t tile_size = 8;
    uint32_t tile_size_k_vec =
        (context.AdapterInfo().vendor == std::string_view{"intel"}) ? 16u : 32u;

    const uint32_t elements_in_value_b = components_b * (32u / onnxruntime::narrow<uint32_t>(bits_));
    const uint32_t tile_size_k = tile_size_k_vec * elements_in_value_b;
    const uint32_t k_tile_iterations = K / tile_size_k;

    uint32_t k_unroll_tiles = 1;
    if ((K % tile_size_k) == 0) {
      if (k_tile_iterations >= 8 && N <= 2048 && context.AdapterInfo().vendor != std::string_view{"intel"}) {
        k_unroll_tiles = 4;
      } else if (k_tile_iterations >= 4) {
        k_unroll_tiles = 2;
      }
    }

    const uint32_t num_N_tile = CeilDiv(N, tile_size);
    const bool acc_f32 = context.EnableMatmulFp32Accumulation();

    MatMulNBitsMlpDecodeProgram program{tile_size,
                                        has_gate_bias,
                                        has_up_bias,
                                        decode_has_norm_input,
                                        decode_has_skip_input,
                                        decode_has_skip_output,
                                        single_scale_weights,
                                        tile_size_k_vec,
                                        k_unroll_tiles,
                                        activation_kind_,
                                        acc_f32};
    program.SetWorkgroupSize(workgroup_size);
    program.SetDispatchGroupSize(num_N_tile, 1, batch_count);
    program.AddInput({decode_a, ProgramTensorMetadataDependency::TypeAndRank, static_cast<int>(components_a)});
    if (decode_has_skip_input) {
      program.AddInput({skip, ProgramTensorMetadataDependency::TypeAndRank, static_cast<int>(components_a)});
    }
    if (decode_has_norm_input) {
      program.AddInput({norm_scale, ProgramTensorMetadataDependency::TypeAndRank, static_cast<int>(components_a)});
    }
    program
        .AddInputs({{gate_b, ProgramTensorMetadataDependency::TypeAndRank, static_cast<int>(components_b_with_u32)},
                    {gate_scales, ProgramTensorMetadataDependency::TypeAndRank},
                    {up_b, ProgramTensorMetadataDependency::TypeAndRank, static_cast<int>(components_b_with_u32)},
                    {up_scales, ProgramTensorMetadataDependency::TypeAndRank}})
        .AddOutput({y, ProgramTensorMetadataDependency::TypeAndRank})
        .AddUniformVariables({{N},
                              {K},
                              {K / components_a},
                              {K_of_b},
                              {block_size},
                              {n_blocks_per_col},
                              {num_N_tile},
                              {batch_count},
                              {decode_has_skip_input ? onnxruntime::narrow<uint32_t>(skip->Shape().Size()) : 0u},
                              {epsilon_}})
        .CacheHint(single_scale_weights,
                   has_gate_bias,
                   has_up_bias,
                   decode_has_norm_input,
                   decode_has_skip_input,
                   decode_has_skip_output,
                   tile_size_k_vec,
                   k_unroll_tiles,
                   static_cast<uint32_t>(activation_kind_),
                   acc_f32,
                   "decode_4bit");
    if (decode_has_skip_output) {
      program.AddOutput({input_skip_bias_sum,
                         ProgramTensorMetadataDependency::TypeAndRank,
                         static_cast<int>(components_a)});
    }
    if (has_gate_bias) {
      program.AddInput({gate_bias, ProgramTensorMetadataDependency::None});
    }
    if (has_up_bias) {
      program.AddInput({up_bias, ProgramTensorMetadataDependency::None});
    }

    return context.RunProgram(program);
  }

  if (skip != nullptr) {
    Tensor normalized_a = context.CreateGPUTensor(a->DataType(), a->Shape());
    ORT_RETURN_IF_ERROR(RunSkipLayerNormProgram(context, a, skip, norm_scale,
                                                /*beta=*/nullptr, /*bias=*/nullptr,
                                                epsilon_, /*simplified=*/true,
                                                &normalized_a, input_skip_bias_sum));
    return ApplyUnfusedMlp(&normalized_a,
                           gate_b,
                           gate_scales,
                           gate_bias,
                           up_b,
                           up_scales,
                           up_bias,
                           K_,
                           N_,
                           block_size_,
                           accuracy_level_,
                           bits_,
                           activation_kind_,
                           context,
                           y);
  }

  if (norm_scale != nullptr) {
    Tensor normalized_a = context.CreateGPUTensor(a->DataType(), a->Shape());
    const auto& a_shape = a->Shape();
    const int64_t norm_size = a_shape[a_shape.NumDimensions() - 1];
    const uint32_t norm_count = onnxruntime::narrow<uint32_t>(a_shape.Size() / norm_size);
    ORT_RETURN_IF_ERROR(onnxruntime::webgpu::RunLayerNormProgram(
        context, a, norm_scale, /*bias=*/nullptr, epsilon_, norm_count, norm_size,
        /*simplified=*/true, &normalized_a, /*mean=*/nullptr, /*inv_std_dev=*/nullptr));
    return ApplyUnfusedMlp(&normalized_a,
                           gate_b,
                           gate_scales,
                           gate_bias,
                           up_b,
                           up_scales,
                           up_bias,
                           K_,
                           N_,
                           block_size_,
                           accuracy_level_,
                           bits_,
                           activation_kind_,
                           context,
                           y);
  }

  return ApplyUnfusedMlp(a,
                         gate_b,
                         gate_scales,
                         gate_bias,
                         up_b,
                         up_scales,
                         up_bias,
                         K_,
                         N_,
                         block_size_,
                         accuracy_level_,
                         bits_,
                         activation_kind_,
                         context,
                         y);
}

// The first nine inputs have the MatMulNBitsMlp layout. Empty adapter B tensors
// can therefore reuse its decode shader, including fused normalization.
class MatMulNBitsQLoRAMlp final : public MatMulNBitsMlp {
 public:
  explicit MatMulNBitsQLoRAMlp(const OpKernelInfo& info) : MatMulNBitsMlp(info) {
    ORT_ENFORCE(bits_ == 4 && block_size_ == 32 && K_ > 0 && K_ % 32 == 0 && N_ > 0 &&
                    info.GetAttr<int64_t>("lora_bits") == 8 &&
                    info.GetAttr<int64_t>("lora_block_size") == 32,
                "WebGPU MatMulNBitsQLoRAMlp requires 4-bit block-32 base and 8-bit block-32 adapters.");
  }

  Status ComputeInternal(onnxruntime::webgpu::ComputeContext& context) const override {
    ORT_RETURN_IF(context.Input<Tensor>(5) != nullptr || context.Input<Tensor>(8) != nullptr,
                  "MatMulNBitsQLoRAMlp does not support projection biases.");
    const Tensor* gate_lora_b = context.Input<Tensor>(11);
    const Tensor* up_lora_b = context.Input<Tensor>(15);
    ORT_RETURN_IF_ERROR(ValidateQLoRAPackedAdapters(context.Input<Tensor>(9), gate_lora_b, K_, N_));
    ORT_RETURN_IF_ERROR(ValidateQLoRAPackedAdapters(context.Input<Tensor>(13), up_lora_b, K_, N_));
    if (gate_lora_b->Shape().Size() == 0 && up_lora_b->Shape().Size() == 0) {
      ORT_RETURN_IF_ERROR(ValidateQLoRABaseWeights(context.Input<Tensor>(3), context.Input<Tensor>(4), K_, N_));
      ORT_RETURN_IF_ERROR(ValidateQLoRABaseWeights(context.Input<Tensor>(6), context.Input<Tensor>(7), K_, N_));
      return MatMulNBitsMlp::ComputeInternal(context);
    }

    const Tensor* a = context.Input<Tensor>(0);
    ORT_RETURN_IF_NOT(a->Shape().NumDimensions() >= 2, "WebGPU MatMulNBitsQLoRAMlp requires A rank at least two.");
    const Tensor* skip = context.Input<Tensor>(1);
    const Tensor* norm_scale = context.Input<Tensor>(2);
    ORT_RETURN_IF(skip != nullptr && norm_scale == nullptr,
                  "MatMulNBitsQLoRAMlp requires norm_scale when skip is present.");
    ORT_RETURN_IF(norm_scale != nullptr && norm_scale->Shape().Size() != K_,
                  "MatMulNBitsQLoRAMlp requires norm_scale to contain K elements.");

    MatMulComputeHelper helper;
    ORT_RETURN_IF_ERROR(helper.Compute(a->Shape(), TensorShape({N_, K_}), false, true));
    Tensor* y = context.Output(0, helper.OutputShape());
    Tensor* skip_sum = skip != nullptr && context.OutputCount() > 1 ? context.Output(1, a->Shape()) : nullptr;
    if (y->Shape().Size() == 0) return Status::OK();

    std::optional<Tensor> normalized;
    const Tensor* projection_input = a;
    if (norm_scale != nullptr) {
      normalized.emplace(context.CreateGPUTensor(a->DataType(), a->Shape()));
      if (skip != nullptr) {
        ORT_RETURN_IF_ERROR(RunSkipLayerNormProgram(context, a, skip, norm_scale,
                                                    nullptr, nullptr, epsilon_, true, &*normalized, skip_sum));
      } else {
        const auto& shape = a->Shape();
        const int64_t norm_size = shape[shape.NumDimensions() - 1];
        const uint32_t norm_count = narrow<uint32_t>(shape.Size() / norm_size);
        ORT_RETURN_IF_ERROR(onnxruntime::webgpu::RunLayerNormProgram(
            context, a, norm_scale, nullptr, epsilon_, norm_count, norm_size,
            true, &*normalized, nullptr, nullptr));
      }
      projection_input = &*normalized;
    }

    Tensor gate = context.CreateGPUTensor(a->DataType(), helper.OutputShape());
    Tensor up = context.CreateGPUTensor(a->DataType(), helper.OutputShape());
    std::optional<Tensor> packed_subgroup_input;
    const auto m = narrow<uint32_t>(helper.M());
    DP4AQuantizedInput shared_quantized_x{m > 1};
    bool down_projections_applied = false;
    // Keep decode-sized M on the default path; the batched subgroup path is slower there.
    const bool packed_mlp_scales_match =
        !IsQLoRARawInt8Adapters(context.Input<Tensor>(9), gate_lora_b) &&
        context.Input<Tensor>(10)->DataType() == a->DataType() &&
        context.Input<Tensor>(12)->DataType() == a->DataType() &&
        context.Input<Tensor>(14)->DataType() == a->DataType() &&
        context.Input<Tensor>(16)->DataType() == a->DataType();
    if (packed_mlp_scales_match && ShouldBatchQLoRADownForPrefill(context, *projection_input, m) &&
        K_ % 32 == 0 && accuracy_level_ == 4 &&
        N_ % 16 == 0 &&
        gate_lora_b->Shape().Size() != 0 && up_lora_b->Shape().Size() != 0 &&
        context.Input<Tensor>(9)->Shape()[0] == 32 && context.Input<Tensor>(13)->Shape()[0] == 32) {
      const uint32_t rows = narrow<uint32_t>(projection_input->Shape().Size() / K_);
      auto t_shape = projection_input->Shape().AsShapeVector();
      t_shape.back() = 32;
      Tensor t_gate = context.CreateGPUTensor(a->DataType(), TensorShape(t_shape));
      Tensor t_up = context.CreateGPUTensor(a->DataType(), TensorShape(t_shape));
      const auto component_type = projection_input->IsDataType<MLFloat16>()
                                      ? wgpu::SubgroupMatrixComponentType::F16
                                      : wgpu::SubgroupMatrixComponentType::F32;
      const auto down_config = SelectSubgroupMatrixConfig(
          context, {{component_type, wgpu::SubgroupMatrixComponentType::F32, 8, 8, 8, 32, false}});
      // The batched shader needs seven storage buffers; WebGPU guarantees eight.
      if (down_config.has_value()) {
        ORT_RETURN_IF_ERROR(ValidateQLoRABaseWeights(context.Input<Tensor>(3), context.Input<Tensor>(4), K_, N_));
        ORT_RETURN_IF_ERROR(ValidateQLoRABaseWeights(context.Input<Tensor>(6), context.Input<Tensor>(7), K_, N_));
        const TensorShape up_scale_shape{N_, 1};
        ORT_RETURN_IF_NOT(context.Input<Tensor>(12)->Shape() == up_scale_shape &&
                              context.Input<Tensor>(16)->Shape() == up_scale_shape,
                          "Invalid adapter scales shape.");
        ORT_RETURN_IF_ERROR(ApplyBatchedSubgroupMatrixQLoRADown(
            projection_input,
            context.Input<Tensor>(9), context.Input<Tensor>(10), &t_gate,
            context.Input<Tensor>(13), context.Input<Tensor>(14), &t_up,
            nullptr, nullptr, nullptr,
            rows, 32, narrow<uint32_t>(K_), *down_config, context));
        ORT_RETURN_IF_ERROR(ApplyMatMulNBits(
            projection_input, context.Input<Tensor>(3), context.Input<Tensor>(4), nullptr, nullptr,
            K_, N_, 32, accuracy_level_, 4, context, &gate, 0, nullptr, 0, nullptr,
            &t_gate, gate_lora_b, nullptr, nullptr, context.Input<Tensor>(12)));
        ORT_RETURN_IF_ERROR(ApplyMatMulNBits(
            projection_input, context.Input<Tensor>(6), context.Input<Tensor>(7), nullptr, nullptr,
            K_, N_, 32, accuracy_level_, 4, context, &up, 0, nullptr, 0, nullptr,
            &t_up, up_lora_b, nullptr, nullptr, context.Input<Tensor>(16)));
        down_projections_applied = true;
      } else if (CanApplyDP4AMatrixMatMulNBits(context, accuracy_level_, 32, 32, narrow<uint32_t>(K_),
                                               8, GetMaxComponents(narrow<uint32_t>(K_)), m, false, &t_gate)) {
        ORT_RETURN_IF_ERROR(EnsureDP4AQuantizedInput(projection_input, rows / m, m, narrow<uint32_t>(K_),
                                                     context, shared_quantized_x));
        ORT_RETURN_IF_ERROR(ApplyBatchedQLoRADown(
            context, shared_quantized_x,
            context.Input<Tensor>(9), context.Input<Tensor>(10), &t_gate,
            context.Input<Tensor>(13), context.Input<Tensor>(14), &t_up,
            rows, narrow<uint32_t>(K_)));
        ORT_RETURN_IF_ERROR(ApplyMatMulNBitsQLoRAUpWithT(
            projection_input, context.Input<Tensor>(3), context.Input<Tensor>(4),
            gate_lora_b, context.Input<Tensor>(12), &t_gate,
            K_, N_, accuracy_level_, context, &gate, shared_quantized_x, &packed_subgroup_input));
        ORT_RETURN_IF_ERROR(ApplyMatMulNBitsQLoRAUpWithT(
            projection_input, context.Input<Tensor>(6), context.Input<Tensor>(7),
            up_lora_b, context.Input<Tensor>(16), &t_up,
            K_, N_, accuracy_level_, context, &up, shared_quantized_x, &packed_subgroup_input));
        down_projections_applied = true;
      }
    }
    if (!down_projections_applied) {
      ORT_RETURN_IF_ERROR(ApplyMatMulNBitsQLoRA(projection_input, context.Input<Tensor>(3), context.Input<Tensor>(4),
                                                context.Input<Tensor>(9), context.Input<Tensor>(10),
                                                gate_lora_b, context.Input<Tensor>(12),
                                                K_, N_, accuracy_level_, context, &gate, &shared_quantized_x));
      ORT_RETURN_IF_ERROR(ApplyMatMulNBitsQLoRA(projection_input, context.Input<Tensor>(6), context.Input<Tensor>(7),
                                                context.Input<Tensor>(13), context.Input<Tensor>(14),
                                                up_lora_b, context.Input<Tensor>(16),
                                                K_, N_, accuracy_level_, context, &up, &shared_quantized_x));
    }

    const uint32_t vec_size = (narrow<uint32_t>(y->Shape().Size()) + 3u) / 4u;
    MatMulNBitsMlpProgram program{activation_kind_};
    program.AddInputs({{&gate, ProgramTensorMetadataDependency::Type, ProgramInput::Flatten, 4},
                       {&up, ProgramTensorMetadataDependency::Type, ProgramInput::Flatten, 4}})
        .AddOutput({y, ProgramTensorMetadataDependency::Type, {vec_size}, 4})
        .SetDispatchGroupSize((vec_size + WORKGROUP_SIZE - 1) / WORKGROUP_SIZE)
        .AddUniformVariables({vec_size});
    return context.RunProgram(program);
  }
};

ONNX_OPERATOR_KERNEL_EX(
    MatMulNBitsQLoRAMlp, kMSDomain, 1, kWebGpuExecutionProvider,
    (*KernelDefBuilder::Create())
        .TypeConstraint("T1", WebGpuSupportedFloatTypes())
        .TypeConstraint("T2", DataTypeImpl::GetTensorType<uint8_t>())
        .TypeConstraint("TA", {DataTypeImpl::GetTensorType<uint8_t>(), DataTypeImpl::GetTensorType<int8_t>()})
        .TypeConstraint("TS", WebGpuSupportedFloatTypes()),
    MatMulNBitsQLoRAMlp);

}  // namespace webgpu
}  // namespace contrib
}  // namespace onnxruntime
