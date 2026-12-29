// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "contrib_ops/webgpu/quantization/matmul_nbits_qlora.h"
#include "contrib_ops/webgpu/quantization/dp4a_matmul_nbits.h"
#include "contrib_ops/webgpu/quantization/matmul_nbits.h"
#include "contrib_ops/webgpu/quantization/matmul_nbits_common.h"
#include "contrib_ops/webgpu/quantization/subgroup_matrix_matmul_nbits.h"
#include "contrib_ops/webgpu/webgpu_contrib_kernels.h"
#include "core/common/safeint.h"
#include "core/providers/cpu/math/matmul_helper.h"
#include "core/providers/webgpu/shader_helper.h"
#include "core/providers/webgpu/vendor/intel/intel_device_info.h"
#include "core/providers/webgpu/webgpu_supported_types.h"

namespace onnxruntime::contrib::webgpu {

bool ShouldBatchQLoRADownForPrefill(onnxruntime::webgpu::ComputeContext& context, const Tensor& x, uint32_t m) {
  if (IsShortPrefillM(m)) {
    return true;
  }
  // On D3D12 wave32, batching also helps long prefill on Intel Xe2/Xe3 LP and
  // on adapters using the 16x16x16 subgroup matrix path.
  if (m <= kMinMForTileOptimization || !x.IsDataType<MLFloat16>() ||
      context.EnableMatmulFp32Accumulation() || context.AdapterInfo().subgroupMaxSize != 32 ||
      context.AdapterInfo().backendType != wgpu::BackendType::D3D12) {
    return false;
  }
  if (onnxruntime::webgpu::intel::HwSubgroups(context.AdapterInfo().architecture) != 0) {
    return true;
  }
  constexpr auto kF16 = wgpu::SubgroupMatrixComponentType::F16;
  return SelectSubgroupMatrixConfig(context, {{kF16, kF16, 16, 16, 16, 32, true}}).has_value();
}

Status GenerateQLoRADown(ShaderHelper& shader, const ShaderVariableHelper& x,
                         const ShaderVariableHelper& lora_at, const ShaderVariableHelper& lora_a_scales,
                         const ShaderVariableHelper& lora_down, bool use_subgroups) {
  return WGSL_TEMPLATE_APPLY(shader, "quantization/matmul_nbits_qlora_down.wgsl.template",
                             WGSL_TEMPLATE_PARAMETER(use_subgroups, use_subgroups),
                             WGSL_TEMPLATE_VARIABLE(lora_a_scales, lora_a_scales),
                             WGSL_TEMPLATE_VARIABLE(lora_at, lora_at),
                             WGSL_TEMPLATE_VARIABLE(lora_down, lora_down),
                             WGSL_TEMPLATE_VARIABLE(x, x));
}

Status GenerateQLoRAUp(ShaderHelper& shader, const ShaderVariableHelper& lora_t,
                       const ShaderVariableHelper& lora_b, const ShaderVariableHelper& lora_b_scales,
                       bool acc_f32, bool vector_output, bool shared_b_up, bool per_vec4_output, bool shared_a_up) {
  return WGSL_TEMPLATE_APPLY(shader, "quantization/matmul_nbits_qlora_up.wgsl.template",
                             WGSL_TEMPLATE_PARAMETER(acc_f32, acc_f32),
                             WGSL_TEMPLATE_PARAMETER(per_vec4_output, per_vec4_output),
                             WGSL_TEMPLATE_PARAMETER(shared_a_up, shared_a_up),
                             WGSL_TEMPLATE_PARAMETER(shared_b_up, shared_b_up),
                             WGSL_TEMPLATE_PARAMETER(vector_output, vector_output),
                             WGSL_TEMPLATE_VARIABLE(lora_b, lora_b),
                             WGSL_TEMPLATE_VARIABLE(lora_b_scales, lora_b_scales),
                             WGSL_TEMPLATE_VARIABLE(lora_t, lora_t));
}

namespace {

class QLoRABatchedDownProgram final : public Program<QLoRABatchedDownProgram> {
 public:
  QLoRABatchedDownProgram(bool tiled_rows, bool triple)
      : Program{triple ? (tiled_rows ? "QLoRATripleDownRows4" : "QLoRATripleDown")
                       : (tiled_rows ? "QLoRABatchedDownRows4" : "QLoRABatchedDown")},
        tiled_rows_(tiled_rows),
        triple_(triple) {}
  ORT_DISALLOW_COPY_ASSIGNMENT_AND_MOVE(QLoRABatchedDownProgram);
  WEBGPU_PROGRAM_DEFINE_UNIFORM_VARIABLES({"rows", ProgramUniformVariableDataType::Uint32},
                                          {"K32", ProgramUniformVariableDataType::Uint32},
                                          {"K16", ProgramUniformVariableDataType::Uint32},
                                          {"K128", ProgramUniformVariableDataType::Uint32});

  Status GenerateShaderCode(ShaderHelper& shader) const override {
    const auto& a = shader.AddInput("a");
    const auto& scales_a = shader.AddInput("scales_a");
    const auto& weights0 = shader.AddInput("weights0");
    const auto& scales0 = shader.AddInput("scales0");
    const auto& weights1 = shader.AddInput("weights1");
    const auto& scales1 = shader.AddInput("scales1");
    const auto* weights2 = triple_ ? &shader.AddInput("weights2") : nullptr;
    const auto* scales2 = triple_ ? &shader.AddInput("scales2") : nullptr;
    const auto& output = shader.AddOutput("output", ShaderUsage::UseElementTypeAlias);
    const auto& output1 = shader.AddOutput("output1");
    const auto* output2 = triple_ ? &shader.AddOutput("output2") : nullptr;
    return WGSL_TEMPLATE_APPLY(shader, "quantization/matmul_nbits_qlora_batched_down.wgsl.template",
                               WGSL_TEMPLATE_PARAMETER(tiled_rows, tiled_rows_),
                               WGSL_TEMPLATE_PARAMETER(triple, triple_),
                               WGSL_TEMPLATE_VARIABLE(a, a), WGSL_TEMPLATE_VARIABLE(output, output),
                               WGSL_TEMPLATE_VARIABLE(output1, output1),
                               WGSL_TEMPLATE_OPTIONAL_VARIABLE(output2, output2),
                               WGSL_TEMPLATE_VARIABLE(scales0, scales0),
                               WGSL_TEMPLATE_VARIABLE(scales1, scales1),
                               WGSL_TEMPLATE_OPTIONAL_VARIABLE(scales2, scales2),
                               WGSL_TEMPLATE_VARIABLE(scales_a, scales_a),
                               WGSL_TEMPLATE_VARIABLE(weights0, weights0),
                               WGSL_TEMPLATE_VARIABLE(weights1, weights1),
                               WGSL_TEMPLATE_OPTIONAL_VARIABLE(weights2, weights2));
  }

 private:
  bool tiled_rows_;
  bool triple_;
};

// Compute the rank-32 up projection and add it to the base result.
class QLoRAOutputProgram final : public Program<QLoRAOutputProgram> {
 public:
  explicit QLoRAOutputProgram(bool acc_f32, bool tiled)
      : Program{tiled ? "QLoRAOutputTiled" : "QLoRAOutputVec4"}, acc_f32_(acc_f32), tiled_(tiled) {}
  ORT_DISALLOW_COPY_ASSIGNMENT_AND_MOVE(QLoRAOutputProgram);
  WEBGPU_PROGRAM_DEFINE_UNIFORM_VARIABLES({"size", ProgramUniformVariableDataType::Uint32},
                                          {"N", ProgramUniformVariableDataType::Uint32},
                                          {"M", ProgramUniformVariableDataType::Uint32});
  Status GenerateShaderCode(ShaderHelper& shader) const override {
    const auto* base = tiled_ ? nullptr : &shader.AddInput("base");
    const auto& lora_t = shader.AddInput("lora_t", ShaderUsage::None);
    const auto& lora_b = shader.AddInput("lora_b");
    const auto& lora_b_scales = shader.AddInput("lora_b_scales");
    const auto& output = shader.AddOutput("output", ShaderUsage::UseElementTypeAlias);
    ORT_RETURN_IF_ERROR(GenerateQLoRAUp(shader, lora_t, lora_b, lora_b_scales, acc_f32_, tiled_, tiled_, tiled_));
    if (tiled_) {
      // Reuse a 32-column block of dequantized up weights across 16 rows.
      // Each lane stores one vec4. All lanes participate in staging, including tile tails.
      shader.MainFunctionBody()
          << "let col_tiles = (uniforms.N + 31u) / 32u;\n"
          << "let col_start = workgroup_idx % col_tiles * 32u;\n"
          << "let weight_col = local_idx / 4u;\n"
          << "let rank4 = local_idx % 4u * 2u;\n"
          << "let weight_col_global = col_start + weight_col;\n"
          << "if (weight_col_global < uniforms.N) {\n"
          << "  qlora_b_tile[qlora_b_tile_offset(weight_col, rank4)] = qlora_weight(weight_col_global, rank4);\n"
          << "  qlora_b_tile[qlora_b_tile_offset(weight_col, rank4 + 1u)] = qlora_weight(weight_col_global, rank4 + 1u);\n"
          << "}\n"
          << "workgroupBarrier();\n"
          << "let row = workgroup_idx / col_tiles * 16u + local_idx / 8u;\n"
          << "let col = col_start + local_idx % 8u * 4u;\n"
          << "if (col < uniforms.N && row < uniforms.size) {\n"
          << "  let offset = row * (uniforms.N / 4u) + col / 4u;\n"
          << output.SetByOffset("offset", MakeString(output.GetByOffset("offset"), " + qlora_delta4(row, col)"))
          << "\n}\n";
      return Status::OK();
    }
    const auto value = MakeString(base->GetByOffset("global_idx"),
                                  " + qlora_delta(global_idx / uniforms.N, global_idx % uniforms.N)");
    shader.MainFunctionBody()
        << "if (global_idx >= uniforms.size) { return; }\n"
        << output.SetByOffset("global_idx", value)
        << "\n";
    return Status::OK();
  }

 private:
  bool acc_f32_;
  bool tiled_;
};

bool UseTiledQLoRAOutput(onnxruntime::webgpu::ComputeContext& context, uint32_t rows, uint32_t columns) {
  // Keep the 128-lane Adreno DP4A base projection free of the up epilogue.
  // Its lanes already accumulate 16 base columns each.
  return rows >= 128 && columns % 16 == 0 && context.AdapterInfo().vendor == std::string_view{"qualcomm"} &&
         context.HasFeature(wgpu::FeatureName::SubgroupSizeControl) &&
         context.AdapterInfo().subgroupMinSize <= 128 && context.AdapterInfo().subgroupMaxSize >= 128;
}

struct QLoRABaseDispatch {
  std::optional<SubgroupMatrixConfig> subgroup_matrix;
  bool dp4a;
  bool separate_up;
};

QLoRABaseDispatch GetQLoRABaseDispatch(onnxruntime::webgpu::ComputeContext& context, const Tensor* y,
                                       uint32_t batch_count, uint32_t m, uint32_t n, uint32_t k,
                                       int64_t accuracy_level) {
  QLoRABaseDispatch base{};
  const bool is_f16 = y->IsDataType<MLFloat16>();
  if (m > kSmallMMaxM) {
    CanApplySubgroupMatrixMatMulNBits(context, 32, batch_count, n, k, 4, is_f16, base.subgroup_matrix, m, false);
  }
  base.dp4a = CanApplyDP4AMatrixMatMulNBits(context, accuracy_level, 32, n, k, 4, GetMaxComponents(k), m, false, y);
  // Fusing the up projection into WideTile would change the base projection's reduction order.
  const bool single_scale_weights = k == 32 && n == 1;
  const bool prefer_tiled_small_m = !base.dp4a && !single_scale_weights &&
                                    CanApplyWideTileMatMulNBits(m, k, 32, 4) &&
                                    ShouldPreferTiledSmallMOverWideTile(batch_count, m, n, is_f16);
  // Keep the narrow K-parallel kernel's FP32 adapter reduction for FP16 inputs.
  const bool split_tiled_dp4a = base.dp4a && UseTiledQLoRAOutput(context, m, n) &&
                                !UseDP4AKParallel(m, n, k, kMinMForTileOptimization, false);
  base.separate_up = !base.subgroup_matrix && (prefer_tiled_small_m || split_tiled_dp4a);
  return base;
}

Status ApplySeparateQLoRAUp(const Tensor* x, const Tensor* w, const Tensor* s, const Tensor* bq, const Tensor* bs,
                            const Tensor* t, int64_t k, int64_t n, int64_t accuracy_level,
                            onnxruntime::webgpu::ComputeContext& context, Tensor* y, DP4AQuantizedInput* quantized_x) {
  const auto columns = narrow<uint32_t>(n);
  const auto rows = narrow<uint32_t>(y->Shape().Size() / n);
  const bool tiled = UseTiledQLoRAOutput(context, rows, columns);
  Tensor base_storage;
  Tensor* base = y;
  if (!tiled) {
    base_storage = context.CreateGPUTensor(y->DataType(), y->Shape());
    base = &base_storage;
  }
  ORT_RETURN_IF_ERROR(ApplyMatMulNBits(x, w, s, nullptr, nullptr, k, n, 32, accuracy_level, 4, context, base, 0,
                                       nullptr, 0, quantized_x, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                       /*active_qlora_base=*/true));
  return ApplyQLoRAOutput(context, base, t, bq, bs, y);
}

}  // namespace

Status ApplyMultiQLoRADown(onnxruntime::webgpu::ComputeContext& context,
                           DP4AQuantizedInput& quantized_x,
                           const Tensor* weights0, const Tensor* scales0, Tensor* output0,
                           const Tensor* weights1, const Tensor* scales1, Tensor* output1,
                           const Tensor* weights2, const Tensor* scales2, Tensor* output2,
                           uint32_t rows, uint32_t k) {
  ORT_RETURN_IF_NOT(quantized_x.values && quantized_x.scales,
                    "Batched QLoRA down requires quantized activation and scales.");
  ORT_RETURN_IF_NOT(k != 0 && k % 128 == 0, "Batched QLoRA down requires complete DP4A blocks.");
  const bool triple = weights2 != nullptr;
  ORT_RETURN_IF_NOT(!triple || (scales2 != nullptr && output2 != nullptr),
                    "Invalid triple QLoRA down inputs.");
  const TensorShape weight_shape({32, k / 32u, 32});
  const TensorShape scale_shape({32, k / 32u});
  ORT_RETURN_IF_NOT(weights0->Shape() == weight_shape && weights1->Shape() == weight_shape &&
                        scales0->Shape() == scale_shape && scales1->Shape() == scale_shape &&
                        output0->Shape().Size() == static_cast<int64_t>(rows) * 32 &&
                        output1->Shape().Size() == static_cast<int64_t>(rows) * 32 &&
                        (!triple || (weights2->Shape() == weight_shape && scales2->Shape() == scale_shape &&
                                     output2->Shape().Size() == static_cast<int64_t>(rows) * 32)),
                    "Invalid batched QLoRA down shapes.");
  const bool tiled_rows = rows >= 128 && k >= 2048;
  QLoRABatchedDownProgram program(tiled_rows, triple);
  program.SetWorkgroupSize(128);
  program.SetDispatchGroupSize(CeilDiv(rows, tiled_rows ? 4u : 1u) * (triple ? 3u : 2u));
  program.AddInputs({{&*quantized_x.values, ProgramTensorMetadataDependency::Type, 4},
                     {&*quantized_x.scales, ProgramTensorMetadataDependency::Type},
                     {weights0, ProgramTensorMetadataDependency::Type, 16},
                     {scales0, ProgramTensorMetadataDependency::Type},
                     {weights1, ProgramTensorMetadataDependency::Type, 16},
                     {scales1, ProgramTensorMetadataDependency::Type}});
  if (triple) {
    program.AddInputs({{weights2, ProgramTensorMetadataDependency::Type, 16},
                       {scales2, ProgramTensorMetadataDependency::Type}});
  }
  program.AddOutputs({{output0, ProgramTensorMetadataDependency::Type},
                      {output1, ProgramTensorMetadataDependency::Type}});
  if (triple) {
    program.AddOutput({output2, ProgramTensorMetadataDependency::Type});
  }
  program.AddUniformVariables({rows, k / 32u, k / 16u, k / 128u});
  return context.RunProgram(program);
}

Status ApplyBatchedQLoRADown(onnxruntime::webgpu::ComputeContext& context,
                             DP4AQuantizedInput& quantized_x,
                             const Tensor* weights0, const Tensor* scales0, Tensor* output0,
                             const Tensor* weights1, const Tensor* scales1, Tensor* output1,
                             uint32_t rows, uint32_t k) {
  return ApplyMultiQLoRADown(context, quantized_x, weights0, scales0, output0,
                             weights1, scales1, output1, nullptr, nullptr, nullptr, rows, k);
}

Status ApplyQLoRAOutput(onnxruntime::webgpu::ComputeContext& context, const Tensor* base, const Tensor* t,
                        const Tensor* b, const Tensor* scales, Tensor* y) {
  const auto size = narrow<uint32_t>(y->Shape().Size());
  const auto columns = narrow<uint32_t>(b->Shape()[0]);
  const auto rows = size / columns;
  const bool tiled = base == y;
  const int components = tiled ? 4 : 1;
  QLoRAOutputProgram program(context.EnableMatmulFp32Accumulation(), tiled);
  if (!tiled) {
    program.AddInput({base, ProgramTensorMetadataDependency::Type, ProgramInput::Flatten});
  }
  program
      .AddInputs({{t, ProgramTensorMetadataDependency::Type, 4},
                  {b, ProgramTensorMetadataDependency::Type, 16},
                  {scales, ProgramTensorMetadataDependency::Type}})
      .AddOutput({y, ProgramTensorMetadataDependency::Type, ProgramOutput::Flatten, components})
      .AddUniformVariables(
          {{tiled ? rows : size}, {columns}, {narrow<uint32_t>(y->Shape()[y->Shape().NumDimensions() - 2])}})
      .SetWorkgroupSize(tiled ? 128 : 64)
      .SetDispatchGroupSize(tiled ? CeilDiv(rows, 16u) * CeilDiv(columns, 32u) : CeilDiv(size, 64u))
      .CacheHint(context.EnableMatmulFp32Accumulation());
  return context.RunProgram(program);
}

Status ValidateQLoRABaseWeights(const Tensor* w, const Tensor* scales, int64_t k, int64_t n) {
  ORT_RETURN_IF_NOT(w != nullptr && scales != nullptr &&
                        w->Shape() == TensorShape({n, k / 32, 16}) &&
                        scales->Shape().Size() == SafeInt<int64_t>(n) * (k / 32),
                    "Invalid base weight/scales shape.");
  return Status::OK();
}

Status ValidateQLoRAPackedAdapters(const Tensor* aq, const Tensor* bq, int64_t k, int64_t n) {
  ORT_RETURN_IF_NOT(aq != nullptr && bq != nullptr &&
                        aq->Shape().NumDimensions() == 3 && bq->Shape().NumDimensions() == 3,
                    "Invalid quantized LoRA input ranks.");
  const auto rank_a = aq->Shape()[0];
  const auto blocks_b = bq->Shape()[1];
  ORT_RETURN_IF_NOT((rank_a == 0 || rank_a == 32) && (blocks_b == 0 || blocks_b == 1),
                    "WebGPU MatMulNBitsQLoRA supports only adapter rank 32 (or empty adapters).");
  ORT_RETURN_IF_NOT(aq->Shape()[1] == k / 32 && aq->Shape()[2] == 32 &&
                        bq->Shape()[0] == n && bq->Shape()[2] == 32,
                    "Invalid packed adapter dimensions.");
  return Status::OK();
}

class MatMulNBitsQLoRA final : public WebGpuKernel {
 public:
  ORT_DISALLOW_COPY_ASSIGNMENT_AND_MOVE(MatMulNBitsQLoRA);
  explicit MatMulNBitsQLoRA(const OpKernelInfo& info)
      : WebGpuKernel(info),
        k_(info.GetAttr<int64_t>("K")),
        n_(info.GetAttr<int64_t>("N")),
        accuracy_level_(info.GetAttrOrDefault<int64_t>("accuracy_level", 0)) {
    ORT_ENFORCE(info.GetAttr<int64_t>("bits") == 4 &&
                    info.GetAttr<int64_t>("block_size") == 32 && info.GetAttr<int64_t>("lora_bits") == 8 &&
                    info.GetAttr<int64_t>("lora_block_size") == 32,
                "WebGPU MatMulNBitsQLoRA supports only bits=4, block_size=32, lora_bits=8, and lora_block_size=32.");
    ORT_ENFORCE(k_ > 0 && k_ % 32 == 0 && n_ > 0,
                "WebGPU MatMulNBitsQLoRA requires positive K divisible by 32 and positive N.");
  }

  Status ComputeInternal(onnxruntime::webgpu::ComputeContext& context) const override {
    const auto* x = context.Input(0);
    const auto* w = context.Input(1);
    const auto* s = context.Input(2);
    const auto* aq = context.Input(3);
    const auto* as = context.Input(4);
    const auto* bq = context.Input(5);
    const auto* bs = context.Input(6);
    MatMulComputeHelper helper;
    ORT_RETURN_IF_ERROR(helper.Compute(x->Shape(), TensorShape({n_, k_}), false, true));
    auto* y = context.Output(0, helper.OutputShape());
    return ComputeProjection(x, w, s, aq, as, bq, bs, k_, n_, accuracy_level_, helper, context, y, nullptr);
  }

  static Status ComputeProjection(const Tensor* x, const Tensor* w, const Tensor* s,
                                  const Tensor* aq, const Tensor* as, const Tensor* bq, const Tensor* bs,
                                  int64_t k, int64_t n, int64_t accuracy_level,
                                  const MatMulComputeHelper& helper,
                                  onnxruntime::webgpu::ComputeContext& context, Tensor* y,
                                  DP4AQuantizedInput* shared_quantized_x) {
    ORT_RETURN_IF_NOT(x->Shape().NumDimensions() >= 2, "WebGPU MatMulNBitsQLoRA requires X rank at least two.");
    ORT_RETURN_IF_ERROR(ValidateQLoRABaseWeights(w, s, k, n));
    ORT_RETURN_IF_ERROR(ValidateQLoRAPackedAdapters(aq, bq, k, n));
    // TODO: Support arbitrary adapter ranks with a rank uniform, per-block up scales,
    // and vector-tail handling while preserving rank-32 performance.
    const auto rank_a = aq->Shape()[0];
    const auto blocks_b = bq->Shape()[1];
    if (y->Shape().Size() == 0) return Status::OK();
    if (blocks_b == 0) {
      auto* quantized_x = shared_quantized_x && !shared_quantized_x->fp32_scales ? shared_quantized_x : nullptr;
      return ApplyMatMulNBits(x, w, s, nullptr, nullptr, k, n, 32, accuracy_level, 4, context, y,
                              0, nullptr, 0, quantized_x);
    }
    DP4AQuantizedInput local_quantized_input{helper.M() > 1 && rank_a != 0};
    DP4AQuantizedInput* quantized_x = shared_quantized_x ? shared_quantized_x : &local_quantized_input;
    ORT_RETURN_IF_NOT((rank_a == 0 || as->Shape() == TensorShape({32, k / 32})) &&
                          bs->Shape() == TensorShape({n, 1}),
                      "Invalid adapter scales shape.");
    // With logical dequantized weights, Y = X * W + T * B_up, where T = X * A_down.
    // T keeps X's leading dimensions and replaces K with the adapter rank (32).
    auto t_shape = x->Shape().AsShapeVector();
    t_shape.back() = 32;
    auto t = context.CreateGPUTensor(x->DataType(), TensorShape(t_shape));
    const auto m = narrow<uint32_t>(helper.M());
    const auto batch_count = narrow<uint32_t>(helper.OutputOffsets().size());
    const auto n_u32 = narrow<uint32_t>(n);
    const auto k_u32 = narrow<uint32_t>(k);
    const auto dispatch = GetQLoRABaseDispatch(context, y, batch_count, m, n_u32, k_u32, accuracy_level);
    const bool fuse_up = m > kSmallMMaxM && !dispatch.separate_up;
    if (rank_a != 0 && dispatch.subgroup_matrix) {
      const auto& base = *dispatch.subgroup_matrix;
      const bool use_wave32_down = base.Is(16, 16, 16) && base.subgroupSize == 32 &&
                                   context.AdapterInfo().backendType == wgpu::BackendType::D3D12 &&
                                   m % 32 == 0 && k_u32 % 512 == 0 &&
                                   m / 32 <= context.DeviceLimits().maxComputeWorkgroupsPerDimension &&
                                   uint64_t{8} * m * 32 * sizeof(float) <=
                                       context.DeviceLimits().maxStorageBufferBindingSize;
      if (base.Is(8, 16, 16) || use_wave32_down) {
        const auto down_config = SelectSubgroupMatrixConfig(
            context, {{wgpu::SubgroupMatrixComponentType::F16, wgpu::SubgroupMatrixComponentType::F32,
                       base.M, base.N, base.K, 32, !use_wave32_down}});
        if (down_config.has_value()) {
          return ApplySubgroupMatrixMatMulNBitsQLoRA(
              x, w, s, aq, as, bq, bs, m, n_u32, k_u32, base, *down_config, context, &t, y);
        }
      }
    }
    const bool joint_down_shape = rank_a != 0 && m > 0 && m <= kSmallMMaxM &&
                                  k >= 2048 && k <= 8192;
    const bool joint_dp4a_down = joint_down_shape && dispatch.dp4a;
    if (joint_dp4a_down) {
      auto base = context.CreateGPUTensor(y->DataType(), y->Shape());
      ORT_RETURN_IF_ERROR(ApplyDP4AMatrixMatMulNBits(
          x, w, s, nullptr, nullptr, batch_count, m, m, n_u32,
          k_u32, 32, k_u32 / 32, kMinMForTileOptimization, 4, context, &base, 0, nullptr,
          quantized_x, nullptr, nullptr, aq, &t, nullptr, as));
      return ApplyQLoRAOutput(context, &base, &t, bq, bs, y);
    }
    // Append four down workgroups per input row to the generic base dispatch.
    // GenerateQLoRADown supplies their shader body; DP4A has its own.
    if (joint_down_shape && !dispatch.dp4a) {
      auto base = context.CreateGPUTensor(y->DataType(), y->Shape());
      ORT_RETURN_IF_ERROR(ApplyMatMulNBits(x, w, s, nullptr, nullptr, k, n, 32, accuracy_level, 4, context, &base, 0,
                                           nullptr, 0, nullptr, nullptr, nullptr, aq, &t, nullptr, as));
      return ApplyQLoRAOutput(context, &base, &t, bq, bs, y);
    }
    // Prefill can reuse quantized X between the down and base projections.
    const auto down_accuracy = m > kSmallMMaxM ? accuracy_level : 0;
    // Empty down weights fill T with zeros. The active up projection must still
    // run: its dequantized weights may overflow, and 0 * Inf must not be skipped.
    const bool narrow_down = IsShortPrefillM(m) && batch_count == 1 && k >= 2048 && k <= 8192 && k % 32 == 0 && rank_a == 32;
    const auto component_type = x->IsDataType<MLFloat16>()
                                    ? wgpu::SubgroupMatrixComponentType::F16
                                    : wgpu::SubgroupMatrixComponentType::F32;
    const auto down_config = narrow_down ? SelectSubgroupMatrixConfig(
                                               context, {{component_type, wgpu::SubgroupMatrixComponentType::F32,
                                                          8, 8, 8, 32, false}})
                                         : std::nullopt;
    if (down_config.has_value()) {
      ORT_RETURN_IF_ERROR(ApplySubgroupMatrixMatMulNBits(
          x, aq, as, nullptr, nullptr, m, 32, k_u32, 8, k_u32 / 32,
          *down_config, context, &t, 0, nullptr, nullptr, nullptr, nullptr, nullptr, 32,
          x->IsDataType<MLFloat16>() && k >= 3072 && k % kQLoRASubgroupSplitKAlignment == 0));
    } else {
      ORT_RETURN_IF_ERROR(ApplyMatMulNBits(x, aq, as, nullptr, nullptr, k, 32, 32, down_accuracy, 8, context, &t, 0,
                                           nullptr, 0, quantized_x));
    }
    if (fuse_up) {
      return ApplyMatMulNBits(x, w, s, nullptr, nullptr, k, n, 32, accuracy_level, 4, context, y, 0, nullptr, 0,
                              quantized_x, &t, bq, nullptr, nullptr, bs);
    }
    return ApplySeparateQLoRAUp(x, w, s, bq, bs, &t, k, n, accuracy_level, context, y, quantized_x);
  }

 private:
  int64_t k_;
  int64_t n_;
  int64_t accuracy_level_;
};

Status ApplyMatMulNBitsQLoRA(const Tensor* x, const Tensor* w, const Tensor* s,
                             const Tensor* aq, const Tensor* as, const Tensor* bq, const Tensor* bs,
                             int64_t k, int64_t n, int64_t accuracy_level,
                             onnxruntime::webgpu::ComputeContext& context, Tensor* y,
                             DP4AQuantizedInput* shared_quantized_x) {
  MatMulComputeHelper helper;
  ORT_RETURN_IF_ERROR(helper.Compute(x->Shape(), TensorShape({n, k}), false, true));
  return MatMulNBitsQLoRA::ComputeProjection(x, w, s, aq, as, bq, bs, k, n, accuracy_level,
                                             helper, context, y, shared_quantized_x);
}

Status ApplyMatMulNBitsQLoRAUpWithT(const Tensor* x, const Tensor* w, const Tensor* s,
                                    const Tensor* bq, const Tensor* bs, const Tensor* t,
                                    int64_t k, int64_t n, int64_t accuracy_level,
                                    onnxruntime::webgpu::ComputeContext& context, Tensor* y,
                                    DP4AQuantizedInput& quantized_x,
                                    std::optional<Tensor>* packed_subgroup_input) {
  ORT_RETURN_IF_ERROR(ValidateQLoRABaseWeights(w, s, k, n));
  ORT_RETURN_IF_NOT(bs->Shape() == TensorShape({n, 1}), "Invalid adapter scales shape.");
  const auto& shape = x->Shape();
  const auto m = narrow<uint32_t>(shape[shape.NumDimensions() - 2]);
  if (packed_subgroup_input && w->Shape().Size() != 0 && m >= 128 && n % 128 == 0 &&
      shape.Size() == static_cast<int64_t>(m) * k &&
      context.AdapterInfo().backendType == wgpu::BackendType::D3D12 &&
      context.AdapterInfo().architecture == std::string_view{"xe-2lpg"}) {
    const auto ku = narrow<uint32_t>(k);
    const auto nu = narrow<uint32_t>(n);
    std::optional<SubgroupMatrixConfig> config;
    if (CanApplySubgroupMatrixMatMulNBits(context, 32, 1, nu, ku, 4,
                                          x->IsDataType<MLFloat16>(), config, m) &&
        config->Is(8, 16, 16) && config->needsPrepack) {
      // QKV and gate/up share the same packed activation for this invocation.
      if (!packed_subgroup_input->has_value()) {
        ORT_RETURN_IF_ERROR(PrepackMatMulNBitsInput(
            x, m, ku, ((m + 127) / 128) * 128, *config, context, packed_subgroup_input->emplace()));
      }
      return ApplySubgroupMatrixMatMulNBits(
          x, w, s, nullptr, nullptr, m, nu, ku, 4, ((ku / 32 + 1u) / 2u) * 2u, *config, context, y,
          0, nullptr, &packed_subgroup_input->value(), t, bq, bs);
    }
  }
  // A 2-D base weight flattens all leading X dimensions into M in MatMulComputeHelper.
  const auto rows = narrow<uint32_t>(shape.SizeToDimension(shape.NumDimensions() - 1));
  const auto dispatch = GetQLoRABaseDispatch(context, y, 1, rows, narrow<uint32_t>(n), narrow<uint32_t>(k),
                                             accuracy_level);
  if (dispatch.separate_up) {
    return ApplySeparateQLoRAUp(x, w, s, bq, bs, t, k, n, accuracy_level, context, y, &quantized_x);
  }
  return ApplyMatMulNBits(x, w, s, nullptr, nullptr, k, n, 32, accuracy_level, 4, context, y,
                          0, nullptr, 0, &quantized_x, t, bq, nullptr, nullptr, bs);
}

ONNX_OPERATOR_KERNEL_EX(MatMulNBitsQLoRA, kMSDomain, 1, kWebGpuExecutionProvider,
                        (*KernelDefBuilder::Create())
                            .TypeConstraint("T", WebGpuSupportedFloatTypes())
                            .TypeConstraint("TQ", DataTypeImpl::GetTensorType<uint8_t>()),
                        MatMulNBitsQLoRA);

}  // namespace onnxruntime::contrib::webgpu
