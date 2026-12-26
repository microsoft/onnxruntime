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
#include "core/providers/webgpu/webgpu_utils.h"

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

// Single-row execution stores the base projection separately. This shader computes
// the rank-32 up projection and adds it to that base output in one dispatch.
class QLoRAOutputProgram final : public Program<QLoRAOutputProgram> {
 public:
  explicit QLoRAOutputProgram(bool acc_f32) : Program{"QLoRAOutputVec4"}, acc_f32_(acc_f32) {}
  ORT_DISALLOW_COPY_ASSIGNMENT_AND_MOVE(QLoRAOutputProgram);
  WEBGPU_PROGRAM_DEFINE_UNIFORM_VARIABLES({"size", ProgramUniformVariableDataType::Uint32},
                                          {"N", ProgramUniformVariableDataType::Uint32},
                                          {"M", ProgramUniformVariableDataType::Uint32});
  Status GenerateShaderCode(ShaderHelper& shader) const override {
    const auto& base = shader.AddInput("base");
    const auto& lora_t = shader.AddInput("lora_t", ShaderUsage::None);
    const auto& lora_b = shader.AddInput("lora_b");
    const auto& lora_b_scales = shader.AddInput("lora_b_scales");
    const auto& output = shader.AddOutput("output", ShaderUsage::UseElementTypeAlias);
    ORT_RETURN_IF_ERROR(GenerateQLoRAUp(shader, lora_t, lora_b, lora_b_scales, acc_f32_));
    const auto value = MakeString(base.GetByOffset("global_idx"),
                                  " + qlora_delta(global_idx / uniforms.N, global_idx % uniforms.N)");
    shader.MainFunctionBody()
        << "if (global_idx >= uniforms.size) { return; }\n"
        << output.SetByOffset("global_idx", value)
        << "\n";
    return Status::OK();
  }

 private:
  bool acc_f32_;
};

// Raw signed INT8 adapter down projection:
// T[m, r] = sum_k X[m, k] * f_act(f32(A_int8[k, r]) * f32(A_scale[k/32, r])).
// Matches DequantizeLinear(axis=0, block_size=32) -> Cast -> MatMul for any positive rank R.
// When R % 4 == 0, uses coalesced vec4 loads over R (4 output columns per workgroup along K with
// subgroup/shared reduction) so global memory accesses to A_int8 [K, R] and A_scale [K/32, R]
// are fully coalesced across threads.
class RawInt8QLoRADownProgram final : public Program<RawInt8QLoRADownProgram> {
 public:
  RawInt8QLoRADownProgram(bool acc_f32, bool vec4_rank)
      : Program{"RawInt8QLoRADown"}, acc_f32_(acc_f32), vec4_rank_(vec4_rank) {}
  ORT_DISALLOW_COPY_ASSIGNMENT_AND_MOVE(RawInt8QLoRADownProgram);

  WEBGPU_PROGRAM_DEFINE_UNIFORM_VARIABLES({"M", ProgramUniformVariableDataType::Uint32},
                                          {"K", ProgramUniformVariableDataType::Uint32},
                                          {"R", ProgramUniformVariableDataType::Uint32});

  Status GenerateShaderCode(ShaderHelper& shader) const override {
    const auto& x = shader.AddInput("x", ShaderUsage::UseElementTypeAlias);
    const auto& lora_a = shader.AddInput("lora_a");
    const auto& lora_a_scales = shader.AddInput("lora_a_scales");
    const auto& output = shader.AddOutput("output", ShaderUsage::UseElementTypeAlias);

    shader.AdditionalImplementation()
        << "alias qlora_acc_t = " << (acc_f32_ ? "f32" : "output_element_t") << ";\n";

    if (vec4_rank_) {
      // One 128-thread workgroup per (row, 4-rank-column group) reduces along K/4 so
      // decode (M=1, R=32) launches 8 workgroups with coalesced vec4 loads.
      shader.AdditionalImplementation()
          << "var<workgroup> partials: array<vec4<qlora_acc_t>, 128>;\n";
      shader.MainFunctionBody()
          << "let r4_count = uniforms.R / 4u;\n"
          << "let total_wg = uniforms.M * r4_count;\n"
          << "if (workgroup_idx >= total_wg) { return; }\n"
          << "let row = workgroup_idx / r4_count;\n"
          << "let r4 = workgroup_idx % r4_count;\n"
          << "let row_base4 = row * (uniforms.K / 4u);\n"
          << "var acc = vec4<qlora_acc_t>(0);\n"
          << "let k4_total = uniforms.K / 4u;\n"
          << "for (var k4 = local_idx; k4 < k4_total; k4 += 128u) {\n"
          << "  let xv = " << x.GetByOffset("row_base4 + k4") << ";\n"
          << "  let kb = k4 >> 3u;\n"
          << "  let scale = vec4<f32>(" << lora_a_scales.GetByOffset("kb * r4_count + r4") << ");\n"
          << "  let k0 = k4 * 4u;\n"
          << "  let q0 = vec4<f32>(unpack4xI8(" << lora_a.GetByOffset("k0 * r4_count + r4") << "));\n"
          << "  let q1 = vec4<f32>(unpack4xI8(" << lora_a.GetByOffset("(k0 + 1u) * r4_count + r4") << "));\n"
          << "  let q2 = vec4<f32>(unpack4xI8(" << lora_a.GetByOffset("(k0 + 2u) * r4_count + r4") << "));\n"
          << "  let q3 = vec4<f32>(unpack4xI8(" << lora_a.GetByOffset("(k0 + 3u) * r4_count + r4") << "));\n"
          << "  acc += qlora_acc_t(xv.x) * vec4<qlora_acc_t>(vec4<output_element_t>(q0 * scale));\n"
          << "  acc += qlora_acc_t(xv.y) * vec4<qlora_acc_t>(vec4<output_element_t>(q1 * scale));\n"
          << "  acc += qlora_acc_t(xv.z) * vec4<qlora_acc_t>(vec4<output_element_t>(q2 * scale));\n"
          << "  acc += qlora_acc_t(xv.w) * vec4<qlora_acc_t>(vec4<output_element_t>(q3 * scale));\n"
          << "}\n"
          << "partials[local_idx] = acc;\n"
          << "workgroupBarrier();\n"
          << "for (var stride = 64u; stride > 0u; stride >>= 1u) {\n"
          << "  if (local_idx < stride) {\n"
          << "    partials[local_idx] += partials[local_idx + stride];\n"
          << "  }\n"
          << "  workgroupBarrier();\n"
          << "}\n"
          << "if (local_idx == 0u) {\n"
          << "  " << output.SetByOffset("workgroup_idx", "vec4<output_element_t>(partials[0])") << "\n"
          << "}\n";
      return Status::OK();
    }

    shader.AdditionalImplementation()
        << "var<workgroup> partials: array<qlora_acc_t, 64>;\n";
    shader.MainFunctionBody()
        << "let total = uniforms.M * uniforms.R;\n"
        << "if (workgroup_idx >= total) { return; }\n"
        << "let row = workgroup_idx / uniforms.R;\n"
        << "let col = workgroup_idx % uniforms.R;\n"
        << "let row_base = row * uniforms.K;\n"
        << "var acc = qlora_acc_t(0);\n"
        << "for (var k = local_idx; k < uniforms.K; k += 64u) {\n"
        << "  let elem_idx = k * uniforms.R + col;\n"
        << "  let packed = " << lora_a.GetByOffset("elem_idx / 4u") << ";\n"
        << "  let q = unpack4xI8(packed)[elem_idx % 4u];\n"
        << "  let scale = f32(" << lora_a_scales.GetByOffset("(k / 32u) * uniforms.R + col") << ");\n"
        << "  let w = output_element_t(f32(q) * scale);\n"
        << "  let xv = " << x.GetByOffset("row_base + k") << ";\n"
        << "  acc += qlora_acc_t(xv) * qlora_acc_t(w);\n"
        << "}\n"
        << "partials[local_idx] = acc;\n"
        << "workgroupBarrier();\n"
        << "for (var stride = 32u; stride > 0u; stride >>= 1u) {\n"
        << "  if (local_idx < stride) { partials[local_idx] += partials[local_idx + stride]; }\n"
        << "  workgroupBarrier();\n"
        << "}\n"
        << "if (local_idx == 0u) {\n"
        << "  " << output.SetByOffset("workgroup_idx", "output_element_t(partials[0])") << "\n"
        << "}\n";
    return Status::OK();
  }

 private:
  bool acc_f32_;
  bool vec4_rank_;
};

// Raw signed INT8 adapter up projection + residual add:
// Y[m, n] = base[m, n] + sum_r T[m, r] * f_act(f32(B_int8[r, n]) * f32(B_scale[r/32, n])).
// Handles empty down projection (rank_a == 0) via zero_t=true so 0 * Inf/NaN from B is preserved.
// When N % 4 == 0, each thread computes 4 contiguous output columns using coalesced vec4 loads
// of base, B_int8 (1 u32 = 4 signed int8 columns), and B_scale (vec4).
class RawInt8QLoRAUpAddProgram final : public Program<RawInt8QLoRAUpAddProgram> {
 public:
  RawInt8QLoRAUpAddProgram(bool acc_f32, bool zero_t, bool vec4_n)
      : Program{"RawInt8QLoRAUpAdd"}, acc_f32_(acc_f32), zero_t_(zero_t), vec4_n_(vec4_n) {}
  ORT_DISALLOW_COPY_ASSIGNMENT_AND_MOVE(RawInt8QLoRAUpAddProgram);

  WEBGPU_PROGRAM_DEFINE_UNIFORM_VARIABLES({"size", ProgramUniformVariableDataType::Uint32},
                                          {"N", ProgramUniformVariableDataType::Uint32},
                                          {"R", ProgramUniformVariableDataType::Uint32});

  Status GenerateShaderCode(ShaderHelper& shader) const override {
    const auto& base = shader.AddInput("base");
    const ShaderVariableHelper* lora_t = zero_t_ ? nullptr : &shader.AddInput("lora_t");
    const auto& lora_b = shader.AddInput("lora_b");
    const auto& lora_b_scales = shader.AddInput("lora_b_scales");
    const auto& output = shader.AddOutput("output", ShaderUsage::UseElementTypeAlias);

    shader.AdditionalImplementation()
        << "alias qlora_acc_t = " << (acc_f32_ ? "f32" : "output_element_t") << ";\n";

    if (vec4_n_) {
      shader.MainFunctionBody()
          << "if (global_idx >= uniforms.size) { return; }\n"
          << "let n4 = uniforms.N / 4u;\n"
          << "let row = global_idx / n4;\n"
          << "let col4 = global_idx % n4;\n"
          << "var delta = vec4<qlora_acc_t>(0);\n"
          << "let r_blocks = (uniforms.R + 31u) / 32u;\n"
          << "for (var rb = 0u; rb < r_blocks; rb++) {\n"
          << "  let scale = vec4<f32>(" << lora_b_scales.GetByOffset("rb * n4 + col4") << ");\n"
          << "  let r_end = min(uniforms.R, (rb + 1u) * 32u);\n"
          << "  for (var r = rb * 32u; r < r_end; r++) {\n"
          << "    let q = vec4<f32>(unpack4xI8(" << lora_b.GetByOffset("r * n4 + col4") << "));\n"
          << "    let w = vec4<output_element_t>(q * scale);\n"
          << "    let tv = " << (zero_t_ ? "output_element_t(0)" : lora_t->GetByOffset("row * uniforms.R + r")) << ";\n"
          << "    delta += qlora_acc_t(tv) * vec4<qlora_acc_t>(w);\n"
          << "  }\n"
          << "}\n"
          << output.SetByOffset("global_idx", base.GetByOffset("global_idx") + " + vec4<output_element_t>(delta)") << "\n";
      return Status::OK();
    }

    shader.MainFunctionBody()
        << "if (global_idx >= uniforms.size) { return; }\n"
        << "let row = global_idx / uniforms.N;\n"
        << "let col = global_idx % uniforms.N;\n"
        << "var delta = qlora_acc_t(0);\n"
        << "for (var r = 0u; r < uniforms.R; r++) {\n"
        << "  let elem_idx = r * uniforms.N + col;\n"
        << "  let packed = " << lora_b.GetByOffset("elem_idx / 4u") << ";\n"
        << "  let q = unpack4xI8(packed)[elem_idx % 4u];\n"
        << "  let scale = f32(" << lora_b_scales.GetByOffset("(r / 32u) * uniforms.N + col") << ");\n"
        << "  let w = output_element_t(f32(q) * scale);\n"
        << "  let tv = " << (zero_t_ ? "output_element_t(0)" : lora_t->GetByOffset("row * uniforms.R + r")) << ";\n"
        << "  delta += qlora_acc_t(tv) * qlora_acc_t(w);\n"
        << "}\n"
        << output.SetByOffset("global_idx", base.GetByOffset("global_idx") + " + output_element_t(delta)") << "\n";
    return Status::OK();
  }

 private:
  bool acc_f32_;
  bool zero_t_;
  bool vec4_n_;
};

Status ApplyRawInt8QLoRA(const Tensor* x, const Tensor* w, const Tensor* s,
                         const Tensor* aq, const Tensor* as, const Tensor* bq, const Tensor* bs,
                         int64_t k, int64_t n, int64_t accuracy_level,
                         onnxruntime::webgpu::ComputeContext& context, Tensor* y) {
  const int64_t rank_a = aq->Shape()[1];
  const int64_t rank_b = bq->Shape()[0];
  if (y->Shape().Size() == 0) return Status::OK();
  ORT_RETURN_IF_NOT(rank_a == 0 || rank_b == 0 || rank_a == rank_b,
                    "Mismatched raw int8 LoRA A and B ranks.");
  if (rank_b == 0) {
    return ApplyMatMulNBits(x, w, s, nullptr, nullptr, k, n, 32, accuracy_level, 4, context, y);
  }
  const int64_t r_blocks = (rank_b + 31) / 32;
  ORT_RETURN_IF_NOT((rank_a == 0 || (as != nullptr && as->Shape() == TensorShape({k / 32, rank_a}))) &&
                        bs != nullptr && bs->Shape() == TensorShape({r_blocks, n}),
                    "Invalid raw int8 adapter scales shape.");

  auto base = context.CreateGPUTensor(y->DataType(), y->Shape());
  ORT_RETURN_IF_ERROR(ApplyMatMulNBits(x, w, s, nullptr, nullptr, k, n, 32, accuracy_level, 4, context, &base));

  const bool acc_f32 = context.EnableMatmulFp32Accumulation();
  const uint32_t total_rows = SafeInt<uint32_t>(x->Shape().Size() / k);
  const uint32_t k_u32 = SafeInt<uint32_t>(k);
  const uint32_t n_u32 = SafeInt<uint32_t>(n);
  const uint32_t rank_u32 = SafeInt<uint32_t>(rank_b);
  std::optional<Tensor> t_storage;
  if (rank_a != 0) {
    auto t_shape = x->Shape().AsShapeVector();
    t_shape.back() = rank_b;
    t_storage.emplace(context.CreateGPUTensor(x->DataType(), TensorShape(t_shape)));

    const bool vec4_rank = (rank_b % 4 == 0);
    RawInt8QLoRADownProgram down_program(acc_f32, vec4_rank);
    if (vec4_rank) {
      const uint32_t r4_count = rank_u32 / 4u;
      const uint32_t dispatch_wg = SafeInt<uint32_t>(total_rows) * r4_count;
      down_program
          .AddInputs({{x, ProgramTensorMetadataDependency::Type, ProgramInput::Flatten, 4},
                      {aq, ProgramTensorMetadataDependency::Type, ProgramInput::Flatten, 4},
                      {as, ProgramTensorMetadataDependency::Type, ProgramInput::Flatten, 4}})
          .AddOutput({&*t_storage, ProgramTensorMetadataDependency::Type, ProgramOutput::Flatten, 4})
          .AddUniformVariables({{total_rows}, {k_u32}, {rank_u32}})
          .SetWorkgroupSize(128)
          .SetDispatchGroupSize(dispatch_wg)
          .CacheHint(acc_f32, vec4_rank);
    } else {
      const uint32_t dispatch_wg = SafeInt<uint32_t>(total_rows) * rank_u32;
      down_program
          .AddInputs({{x, ProgramTensorMetadataDependency::Type, ProgramInput::Flatten},
                      {aq, ProgramTensorMetadataDependency::Type, ProgramInput::Flatten, 4},
                      {as, ProgramTensorMetadataDependency::Type, ProgramInput::Flatten}})
          .AddOutput({&*t_storage, ProgramTensorMetadataDependency::Type, ProgramOutput::Flatten})
          .AddUniformVariables({{total_rows}, {k_u32}, {rank_u32}})
          .SetWorkgroupSize(64)
          .SetDispatchGroupSize(dispatch_wg)
          .CacheHint(acc_f32, vec4_rank);
    }
    ORT_RETURN_IF_ERROR(context.RunProgram(down_program));
  }

  const bool vec4_n = (n % 4 == 0);
  const uint32_t out_size = SafeInt<uint32_t>(y->Shape().Size());
  const uint32_t work_items = vec4_n ? (out_size / 4u) : out_size;
  RawInt8QLoRAUpAddProgram up_program(acc_f32, rank_a == 0, vec4_n);
  up_program.AddInput({&base, ProgramTensorMetadataDependency::Type, ProgramInput::Flatten, vec4_n ? 4 : 1});
  if (rank_a != 0) {
    up_program.AddInput({&*t_storage, ProgramTensorMetadataDependency::Type, ProgramInput::Flatten});
  }
  up_program
      .AddInputs({{bq, ProgramTensorMetadataDependency::Type, ProgramInput::Flatten, 4},
                  {bs, ProgramTensorMetadataDependency::Type, ProgramInput::Flatten, vec4_n ? 4 : 1}})
      .AddOutput({y, ProgramTensorMetadataDependency::Type, ProgramOutput::Flatten, vec4_n ? 4 : 1})
      .AddUniformVariables({{work_items}, {n_u32}, {rank_u32}})
      .SetWorkgroupSize(64)
      .SetDispatchGroupSize(CeilDiv(work_items, 64u))
      .CacheHint(acc_f32, rank_a == 0, vec4_n);
  return context.RunProgram(up_program);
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
  QLoRAOutputProgram program(context.EnableMatmulFp32Accumulation());
  program
      .AddInputs({{base, ProgramTensorMetadataDependency::Type, ProgramInput::Flatten},
                  {t, ProgramTensorMetadataDependency::Type, 4},
                  {b, ProgramTensorMetadataDependency::Type, 16},
                  {scales, ProgramTensorMetadataDependency::Type}})
      .AddOutput({y, ProgramTensorMetadataDependency::Type, ProgramOutput::Flatten})
      .AddUniformVariables(
          {{size}, {narrow<uint32_t>(b->Shape()[0])}, {narrow<uint32_t>(y->Shape()[y->Shape().NumDimensions() - 2])}})
      .SetWorkgroupSize(64)
      .SetDispatchGroupSize(CeilDiv(size, 64u))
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

bool IsQLoRARawInt8Adapters(const Tensor* aq, const Tensor* bq) {
  return aq != nullptr && bq != nullptr && aq->IsDataType<int8_t>() && bq->IsDataType<int8_t>();
}

Status ValidateQLoRAPackedAdapters(const Tensor* aq, const Tensor* bq, int64_t k, int64_t n) {
  ORT_RETURN_IF_NOT(aq != nullptr && bq != nullptr, "Missing quantized LoRA weight inputs.");
  if (aq->IsDataType<int8_t>() || bq->IsDataType<int8_t>()) {
    ORT_RETURN_IF_NOT(aq->IsDataType<int8_t>() && bq->IsDataType<int8_t>(),
                      "Raw int8 LoRA requires both lora_A and lora_B to be int8.");
    ORT_RETURN_IF_NOT(aq->Shape().NumDimensions() == 2 && bq->Shape().NumDimensions() == 2,
                      "Invalid raw int8 LoRA input ranks.");
    ORT_RETURN_IF_NOT(aq->Shape()[0] == k && bq->Shape()[1] == n && aq->Shape()[1] >= 0 && bq->Shape()[0] >= 0,
                      "Invalid raw int8 adapter dimensions.");
    return Status::OK();
  }
  ORT_RETURN_IF_NOT(aq->Shape().NumDimensions() == 3 && bq->Shape().NumDimensions() == 3,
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
    if (IsQLoRARawInt8Adapters(aq, bq)) {
      return ApplyRawInt8QLoRA(x, w, s, aq, as, bq, bs, k, n, accuracy_level, context, y);
    }
    ORT_RETURN_IF_NOT(as != nullptr && bs != nullptr &&
                          as->DataType() == x->DataType() && bs->DataType() == x->DataType(),
                      "WebGPU packed uint8 MatMulNBitsQLoRA requires adapter scales to match X data type.");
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
    // Count the flattened rows so small batches also use the small-M reductions.
    const bool fuse_up = m > kSmallMMaxM;
    // The joint down shader must preserve the base projection's DP4A selection.
    const bool base_dp4a = CanApplyDP4AMatrixMatMulNBits(context, accuracy_level, 32, n_u32, k_u32, 4, GetMaxComponents(k_u32), m, false, y);
    std::optional<SubgroupMatrixConfig> base_subgroup_matrix_config;
    if (rank_a != 0 && fuse_up &&
        CanApplySubgroupMatrixMatMulNBits(context, 32, batch_count, n_u32, k_u32, 4,
                                          x->IsDataType<MLFloat16>(), base_subgroup_matrix_config, m, false)) {
      const auto& base = *base_subgroup_matrix_config;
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
    const bool joint_down_shape = rank_a != 0 && m > 0 && !fuse_up &&
                                  k >= 2048 && k <= 8192;
    const bool joint_dp4a_down = joint_down_shape && base_dp4a;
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
    if (joint_down_shape && !base_dp4a) {
      auto base = context.CreateGPUTensor(y->DataType(), y->Shape());
      ORT_RETURN_IF_ERROR(ApplyMatMulNBits(x, w, s, nullptr, nullptr, k, n, 32, accuracy_level, 4, context, &base, 0,
                                           nullptr, 0, nullptr, nullptr, nullptr, aq, &t, nullptr, as));
      return ApplyQLoRAOutput(context, &base, &t, bq, bs, y);
    }
    // Prefill can reuse quantized X between the down and base projections.
    const auto down_accuracy = fuse_up ? accuracy_level : 0;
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
    auto base = context.CreateGPUTensor(y->DataType(), y->Shape());
    ORT_RETURN_IF_ERROR(ApplyMatMulNBits(x, w, s, nullptr, nullptr, k, n, 32, accuracy_level, 4, context, &base, 0,
                                         nullptr, 0, quantized_x, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                         /*active_qlora_base=*/true));
    return ApplyQLoRAOutput(context, &base, &t, bq, bs, y);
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
  return ApplyMatMulNBits(x, w, s, nullptr, nullptr, k, n, 32, accuracy_level, 4, context, y,
                          0, nullptr, 0, &quantized_x, t, bq, nullptr, nullptr, bs);
}

ONNX_OPERATOR_KERNEL_EX(MatMulNBitsQLoRA, kMSDomain, 1, kWebGpuExecutionProvider,
                        (*KernelDefBuilder::Create())
                            .TypeConstraint("T", WebGpuSupportedFloatTypes())
                            .TypeConstraint("TQ", DataTypeImpl::GetTensorType<uint8_t>())
                            .TypeConstraint("TA", {DataTypeImpl::GetTensorType<uint8_t>(),
                                                   DataTypeImpl::GetTensorType<int8_t>()})
                            .TypeConstraint("TS", WebGpuSupportedFloatTypes()),
                        MatMulNBitsQLoRA);

}  // namespace onnxruntime::contrib::webgpu
