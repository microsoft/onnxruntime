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
#include "core/providers/webgpu/webgpu_supported_types.h"
#include "core/providers/webgpu/webgpu_utils.h"

namespace onnxruntime::contrib::webgpu {

Status GenerateQLoRADown(ShaderHelper& shader, const ShaderVariableHelper& x,
                         const ShaderVariableHelper& lora_at, const ShaderVariableHelper& lora_a_scales,
                         const ShaderVariableHelper& lora_down, bool acc_f32,
                         bool use_subgroups) {
  return WGSL_TEMPLATE_APPLY(shader, "quantization/matmul_nbits_qlora_down.wgsl.template",
                             WGSL_TEMPLATE_PARAMETER(acc_f32, acc_f32),
                             WGSL_TEMPLATE_PARAMETER(use_subgroups, use_subgroups),
                             WGSL_TEMPLATE_VARIABLE(lora_a_scales, lora_a_scales),
                             WGSL_TEMPLATE_VARIABLE(lora_at, lora_at),
                             WGSL_TEMPLATE_VARIABLE(lora_down, lora_down),
                             WGSL_TEMPLATE_VARIABLE(x, x));
}

Status GenerateQLoRAUp(ShaderHelper& shader, const ShaderVariableHelper& lora_t,
                       const ShaderVariableHelper& lora_b, const ShaderVariableHelper& lora_b_scales,
                       bool acc_f32, bool vector_output) {
  return WGSL_TEMPLATE_APPLY(shader, "quantization/matmul_nbits_qlora_up.wgsl.template",
                             WGSL_TEMPLATE_PARAMETER(acc_f32, acc_f32),
                             WGSL_TEMPLATE_PARAMETER(vector_output, vector_output),
                             WGSL_TEMPLATE_VARIABLE(lora_b, lora_b),
                             WGSL_TEMPLATE_VARIABLE(lora_b_scales, lora_b_scales),
                             WGSL_TEMPLATE_VARIABLE(lora_t, lora_t));
}

namespace {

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
    return ComputeProjection(x, w, s, aq, as, bq, bs, k_, n_, accuracy_level_, helper, context, y);
  }

  static Status ComputeProjection(const Tensor* x, const Tensor* w, const Tensor* s,
                                  const Tensor* aq, const Tensor* as, const Tensor* bq, const Tensor* bs,
                                  int64_t k, int64_t n, int64_t accuracy_level,
                                  const MatMulComputeHelper& helper,
                                  onnxruntime::webgpu::ComputeContext& context, Tensor* y) {
    ORT_RETURN_IF_NOT(x->Shape().NumDimensions() >= 2, "WebGPU MatMulNBitsQLoRA requires X rank at least two.");
    ORT_RETURN_IF_ERROR(ValidateQLoRABaseWeights(w, s, k, n));
    ORT_RETURN_IF_ERROR(ValidateQLoRAPackedAdapters(aq, bq, k, n));
    if (IsQLoRARawInt8Adapters(aq, bq)) {
      return ApplyRawInt8QLoRA(x, w, s, aq, as, bq, bs, k, n, accuracy_level, context, y);
    }
    // TODO: Support arbitrary adapter ranks with a rank uniform, per-block up scales,
    // and vector-tail handling while preserving rank-32 performance.
    const auto rank_a = aq->Shape()[0];
    const auto blocks_b = bq->Shape()[1];
    if (y->Shape().Size() == 0) return Status::OK();
    if (blocks_b == 0) {
      return ApplyMatMulNBits(x, w, s, nullptr, nullptr, k, n, 32, accuracy_level, 4, context, y);
    }
    ORT_RETURN_IF_NOT((rank_a == 0 || as->Shape() == TensorShape({32, k / 32})) &&
                          bs->Shape() == TensorShape({n, 1}),
                      "Invalid adapter scales shape.");
    // With logical dequantized weights, Y = X * W + T * B_up, where T = X * A_down.
    // T keeps X's leading dimensions and replaces K with the adapter rank (32).
    auto t_shape = x->Shape().AsShapeVector();
    t_shape.back() = 32;
    auto t = context.CreateGPUTensor(x->DataType(), TensorShape(t_shape));
    const auto m = narrow<uint32_t>(x->Shape()[x->Shape().NumDimensions() - 2]);
    // Prefill fuses T * B_up into the base shader's output stage. Single-row
    // decode uses ApplyQLoRAOutput after computing the base projection and T.
    const bool fuse_up = m > 1;
    // FP32 may select DP4A even for M=1. The joint floating-point down
    // shader must not replace that base projection's activation quantization.
    const bool base_dp4a = CanApplyDP4AMatrixMatMulNBits(context, accuracy_level, 32, narrow<uint32_t>(n),
                                                         narrow<uint32_t>(k), /*nbits=*/4, 4, m, false, y);
    std::optional<SubgroupMatrixConfig> base_subgroup_matrix_config;
    const auto subgroup_m = narrow<uint32_t>(helper.M());
    const bool base_subgroup_matrix =
        fuse_up && CanApplySubgroupMatrixMatMulNBits(
                       context, 32, narrow<uint32_t>(helper.OutputOffsets().size()),
                       narrow<uint32_t>(n), narrow<uint32_t>(k), 4, x->IsDataType<MLFloat16>(),
                       base_subgroup_matrix_config, subgroup_m, false);
    if (rank_a != 0 && base_subgroup_matrix && base_subgroup_matrix_config->Is(8, 16, 16)) {
      const auto down_config = SelectSubgroupMatrixConfig(
          context, {{wgpu::SubgroupMatrixComponentType::F16, wgpu::SubgroupMatrixComponentType::F32,
                     8, 16, 16, 32, true}});
      if (down_config.has_value()) {
        return ApplySubgroupMatrixMatMulNBitsQLoRA(
            x, w, s, aq, as, bq, bs, subgroup_m, narrow<uint32_t>(n), narrow<uint32_t>(k),
            *base_subgroup_matrix_config, *down_config, context, &t, y);
      }
    }
    if (rank_a != 0 && !fuse_up && m == 1 && x->IsDataType<float>() && base_dp4a && k >= 2048 && k <= 8192) {
      auto base = context.CreateGPUTensor(y->DataType(), y->Shape());
      ORT_RETURN_IF_ERROR(ApplyDP4AMatrixMatMulNBits(
          x, w, s, nullptr, nullptr, narrow<uint32_t>(x->Shape().Size() / k), 1, 1, narrow<uint32_t>(n),
          narrow<uint32_t>(k), 32, narrow<uint32_t>(k / 32), kMinMForTileOptimization, 4, context, &base, 0, nullptr,
          nullptr, nullptr, nullptr, aq, &t, nullptr, as));
      return ApplyQLoRAOutput(context, &base, &t, bq, bs, y);
    }
    // For one input vector, append four rank-reduction workgroups to the generic
    // base dispatch. GenerateQLoRADown supplies their shader body; DP4A has its own.
    const bool joint_down = rank_a != 0 && !fuse_up && x->Shape().Size() == k && k >= 2048 && k <= 8192 && !base_dp4a;
    if (joint_down) {
      auto base = context.CreateGPUTensor(y->DataType(), y->Shape());
      ORT_RETURN_IF_ERROR(ApplyMatMulNBits(x, w, s, nullptr, nullptr, k, n, 32, accuracy_level, 4, context, &base, 0,
                                           nullptr, 0, nullptr, nullptr, nullptr, aq, &t, nullptr, as));
      return ApplyQLoRAOutput(context, &base, &t, bq, bs, y);
    }
    // FP32 small-M prefill can use the existing DP4A down kernel and share
    // quantized X with the base projection when accuracy_level permits it.
    const auto down_accuracy =
        fuse_up &&
                (m >= kMinMForTileOptimization || (x->IsDataType<float>() && base_dp4a))
            ? accuracy_level
            : 0;
    DP4AQuantizedInput quantized_x;
    // Empty down weights fill T with zeros. The active up projection must still
    // run: its dequantized weights may overflow, and 0 * Inf must not be skipped.
    ORT_RETURN_IF_ERROR(ApplyMatMulNBits(x, aq, as, nullptr, nullptr, k, 32, 32, down_accuracy, 8, context, &t, 0,
                                         nullptr, 0, &quantized_x));
    if (fuse_up) {
      return ApplyMatMulNBits(x, w, s, nullptr, nullptr, k, n, 32, accuracy_level, 4, context, y, 0, nullptr, 0,
                              &quantized_x, &t, bq, nullptr, nullptr, bs);
    }
    auto base = context.CreateGPUTensor(y->DataType(), y->Shape());
    ORT_RETURN_IF_ERROR(ApplyMatMulNBits(x, w, s, nullptr, nullptr, k, n, 32, accuracy_level, 4, context, &base, 0,
                                         nullptr, 0, &quantized_x));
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
                             onnxruntime::webgpu::ComputeContext& context, Tensor* y) {
  MatMulComputeHelper helper;
  ORT_RETURN_IF_ERROR(helper.Compute(x->Shape(), TensorShape({n, k}), false, true));
  return MatMulNBitsQLoRA::ComputeProjection(x, w, s, aq, as, bq, bs, k, n, accuracy_level, helper, context, y);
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
