// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "core/providers/webgpu/math/matmul.h"
#include "core/providers/webgpu/math/matmul_small.h"

#include <limits>
#include "core/platform/env.h"

#include "core/common/inlined_containers.h"
#include "core/providers/cpu/tensor/utils.h"
#include "core/providers/webgpu/shader_helper.h"
#include "core/providers/webgpu/webgpu_supported_types.h"
#include "core/providers/webgpu/nn/fuse_utils.h"
#include "core/providers/webgpu/data_transfer.h"
#include "core/providers/webgpu/tensor/cast.h"
#include "core/providers/webgpu/vendor/intel/math/matmul_execution_planner.h"
#include "core/providers/webgpu/vendor/intel/math/matmul.h"
#include "core/providers/webgpu/webgpu_utils.h"
#include "core/providers/webgpu/wgsl_templates/wgsl_gen.h"

namespace onnxruntime {
namespace webgpu {

std::unique_ptr<SubgroupMatrixMatMulImpl> CreateSubgroupMatrixMatMulImpl(const ComputeContextBase& context);

void MatMulComputeDispatcher::Initialize(const ComputeContextBase& context) {
  std::call_once(init_flag_, [&]() {
    subgroup_matrix_impl_ = CreateSubgroupMatrixMatMulImpl(context);
    if (context.AdapterInfo().vendor == std::string_view{"intel"}) {
      planner_ = std::make_unique<intel::IntelMatMulExecutionPlanner>(
          context.GetSplitKConfig());
    } else {
      planner_ = std::make_unique<MatMulExecutionPlanner>(context.GetSplitKConfig());
    }
  });
}

ONNX_OPERATOR_VERSIONED_KERNEL_EX(
    MatMul,
    kOnnxDomain,
    1, 12,
    kWebGpuExecutionProvider,
    (*KernelDefBuilder::Create())
        .TypeConstraint("T", WebGpuSupportedFloatTypes()),
    MatMul);

ONNX_OPERATOR_KERNEL_EX(
    MatMul,
    kOnnxDomain,
    13,
    kWebGpuExecutionProvider,
    (*KernelDefBuilder::Create())
        .TypeConstraint("T", WebGpuSupportedFloatTypes()),
    MatMul);

Status MatMulGemvProgram::GenerateShaderCode(ShaderHelper& shader) const {
  const auto& a = shader.AddInput("a", ShaderUsage::None);
  const auto& b = shader.AddInput("b", ShaderUsage::None);
  const auto& output = shader.AddOutput("output", ShaderUsage::UseValueTypeAlias);
  const auto* bias = has_bias_ ? &shader.AddInput("bias", ShaderUsage::None) : nullptr;
  shader.AdditionalImplementation()
      << GetActivationDeclaration(activation_, "vec4<f32>", "f32")
      << "fn gemv_write(offset: u32, n_vec: u32, acc: vec4<f32>) {\n"
      << "  var value = acc;\n";
  if (bias != nullptr) {
    shader.AdditionalImplementation() << "  value += vec4<f32>(" << bias->GetByOffset("n_vec") << ");\n";
  }
  shader.AdditionalImplementation()
      << GetActivationSnippet(activation_, "vec4<f32>", "f32")
      << output.SetByOffset("offset", "output_value_t(value)") << "}\n";
  return WGSL_TEMPLATE_APPLY(shader, "math/matmul_gemv.wgsl.template",
                             WGSL_TEMPLATE_VARIABLE(a, a),
                             WGSL_TEMPLATE_VARIABLE(b, b));
}

namespace {

class MatMulZeroKProgram final : public Program<MatMulZeroKProgram> {
 public:
  MatMulZeroKProgram(const Activation& activation, bool has_bias,
                     bool is_channels_last, bool bias_is_scalar)
      : Program{"MatMulZeroK"},
        activation_(activation),
        has_bias_(has_bias),
        is_channels_last_(is_channels_last),
        bias_is_scalar_(bias_is_scalar) {}

  Status GenerateShaderCode(ShaderHelper& shader) const override {
    const auto& output = shader.AddOutput(
        "output", ShaderUsage::UseValueTypeAlias | ShaderUsage::UseElementTypeAlias);
    shader.AdditionalImplementation()
        << GetActivationDeclaration(activation_, "output_value_t", "output_element_t");
    const ShaderVariableHelper* bias_var = nullptr;
    if (has_bias_) {
      bias_var = &shader.AddInput("bias", ShaderUsage::UseValueTypeAlias);
    }
    shader.MainFunctionBody()
        << shader.GuardAgainstOutOfBoundsWorkgroupSizes("uniforms.output_size")
        << "var value = output_value_t(0);\n";
    if (has_bias_) {
      const char* index = bias_is_scalar_ ? "0" : is_channels_last_ ? "global_idx % uniforms.N"
                                                                    : "(global_idx / uniforms.N) % uniforms.M";
      shader.MainFunctionBody() << "value = output_value_t(" << bias_var->GetByOffset(index) << ");\n";
    }
    shader.MainFunctionBody()
        << GetActivationSnippet(activation_, "output_value_t", "output_element_t")
        << output.SetByOffset("global_idx", "value");
    return Status::OK();
  }

  WEBGPU_PROGRAM_DEFINE_UNIFORM_VARIABLES(
      {"output_size", ProgramUniformVariableDataType::Uint32},
      {"M", ProgramUniformVariableDataType::Uint32},
      {"N", ProgramUniformVariableDataType::Uint32},
      WEBGPU_PROGRAM_ACTIVATION_UNIFORM_VARIABLES);

 private:
  const Activation activation_;
  const bool has_bias_;
  const bool is_channels_last_;
  const bool bias_is_scalar_;
};

}  // namespace

static std::string CalcResult(const ShaderVariableHelper& a, const ShaderVariableHelper& b, int64_t components, int64_t a_components, int64_t output_number) {
  std::ostringstream oss;
  oss << "var a_data: a_value_t;\n";
  for (int i = 0; i < a_components; ++i) {
    oss << "let b_data" << i << " = " << b.GetByOffset(MakeStringWithClassicLocale("(b_offset + (k + ", i, ") * uniforms.N + col) / ", components)) << ";\n";
  }
  for (int i = 0; i < output_number; ++i) {
    oss << "a_data = " << a.GetByOffset(MakeStringWithClassicLocale("(a_offset + (row + ", i, ") * uniforms.K + k) / ", a_components)) << ";\n";

    for (int j = 0; j < a_components; j++) {
      oss << "values[" << i << "] = fma(b_value_t(a_data" << (a_components == 1 ? "" : "[" + std::to_string(j) + "]") << "), b_data" << j << ", values[" << i << "]);\n";
    }
  }
  return oss.str();
}

Status MatMulNaiveProgram::GenerateShaderCode(ShaderHelper& shader) const {
  const ShaderVariableHelper* a = nullptr;
  const ShaderVariableHelper* b = nullptr;
  const ShaderVariableHelper* bias_var = nullptr;
  int a_components = 1;
  if (!is_zero_k_) {
    a = &shader.AddInput("a", ShaderUsage::UseUniform | ShaderUsage::UseIndicesTypeAlias |
                                  ShaderUsage::UseValueTypeAlias | ShaderUsage::UseElementTypeAlias);
    b = &shader.AddInput("b", ShaderUsage::UseUniform | ShaderUsage::UseIndicesTypeAlias |
                                  ShaderUsage::UseValueTypeAlias | ShaderUsage::UseElementTypeAlias);
    a_components = a->NumComponents();
  }
  const int components = NumberOfComponents(Outputs()[0].var_type);  // components of N

  std::string process_bias;
  if (has_bias_) {
    bias_var = &shader.AddInput("bias", ShaderUsage::UseUniform);
    process_bias = is_channels_last_
                       ? "value += output_value_t(" + bias_var->GetByOffset("col / " + std::to_string(components)) + ");"
                       : "value += output_value_t(" + bias_var->GetByOffset("row + i") + ");";
  }

  std::string apply_activation = GetActivationSnippet(activation_, "output_value_t", "output_element_t");
  const auto& output = shader.AddOutput("output", ShaderUsage::UseUniform |
                                                      ShaderUsage::UseIndicesTypeAlias | ShaderUsage::UseValueTypeAlias | ShaderUsage::UseElementTypeAlias);
  shader.AdditionalImplementation() << GetActivationDeclaration(activation_, "output_value_t", "output_element_t");

  shader.MainFunctionBody() << shader.GuardAgainstOutOfBoundsWorkgroupSizes("uniforms.output_size")
                            << "let col = (global_idx % (uniforms.N / " << components << ")) * " << components << ";\n"
                            << "var index1 = global_idx / (uniforms.N / " << components << ");\n"
                            << "let stride1 = uniforms.M / " << output_number_ << ";\n"
                            << "let row = (index1 % stride1) * " << output_number_ << ";\n"
                            << "let batch = index1 / stride1;\n"
                            << "var values: array<output_value_t, " << output_number_ << ">;\n";
  if (!is_zero_k_) {
    const auto& batch_dims = shader.AddIndices("batch_dims");
    if (output_rank_ != 2) {
      shader.MainFunctionBody() << "let batch_indices = " << batch_dims.OffsetToIndices("batch") << ";\n";
    }
    shader.MainFunctionBody() << "var a_indices: a_indices_t;\n"
                              << ConvertOutputBatchIndicesToInputBatchIndices("a", *a, a->Rank() - 2, batch_dims.Rank(), "batch_indices")
                              << a->IndicesSet("a_indices", a->Rank() - 2, 0) << "\n"
                              << a->IndicesSet("a_indices", a->Rank() - 1, 0) << "\n"
                              << "let a_offset = " << a->IndicesToOffset("a_indices") << "*" << a_components << ";\n"
                              << "var b_indices: b_indices_t;\n"
                              << ConvertOutputBatchIndicesToInputBatchIndices("b", *b, b->Rank() - 2, batch_dims.Rank(), "batch_indices")
                              << b->IndicesSet("b_indices", b->Rank() - 2, 0) << "\n"
                              << b->IndicesSet("b_indices", b->Rank() - 1, 0) << "\n"
                              << "let b_offset = " << b->IndicesToOffset("b_indices") << " * " << components << ";\n"
                              << "for (var k: u32 = 0u; k < uniforms.K; k = k + " << a_components << ") {\n"
                              << CalcResult(*a, *b, components, a_components, output_number_) << "\n"
                              << "}\n";
  }
  shader.MainFunctionBody() << "for (var i = 0u; i < " << output_number_ << "u; i++) {\n"
                            << "  var value = values[i];\n"
                            << process_bias << "\n"
                            << apply_activation << "\n"
                            << "  let cur_indices = output_indices_t(batch, row + i, col/ " << components << ");\n"
                            << "  let offset = " << output.IndicesToOffset("cur_indices") << ";\n"
                            << output.SetByOffset("offset", "value")
                            << "}\n";

  return Status::OK();
}

Status MatMul::ComputeInternal(ComputeContext& context) const {
  // calculate output shape
  MatMulComputeHelper helper;
  const auto* a = context.Input(0);
  const auto* b = context.Input(1);

  ORT_RETURN_IF_ERROR(helper.Compute(a->Shape(), b->Shape()));
  auto* output_tensor = context.Output(0, helper.OutputShape());
  if (output_tensor->Shape().Size() == 0) {
    // If the output tensor is empty, we can return early.
    return Status::OK();
  }
  const bool has_bias = context.InputCount() > 2;
  std::vector<const Tensor*> inputs(has_bias ? 3 : 2);
  inputs[0] = a;
  inputs[1] = b;
  if (has_bias) {
    const auto* bias = context.Input(2);
    inputs[2] = bias;
  }

  // ComputeMatMul operates on matrices or batched matrices. Promote ONNX MatMul's
  // rank-1 operands to matrix views while keeping the logical output shape above.
  Tensor promoted_a;
  Tensor promoted_b;
  if (a->Shape().NumDimensions() == 1) {
    promoted_a = CreateTensorView(*a, TensorShape({1, a->Shape()[0]}));
    inputs[0] = &promoted_a;
  }
  if (b->Shape().NumDimensions() == 1) {
    promoted_b = CreateTensorView(*b, TensorShape({b->Shape()[0], 1}));
    inputs[1] = &promoted_b;
  }

  return compute_dispatcher_.Compute(context, Activation(), inputs, output_tensor,
                                     /*is_channels_last=*/true, b_is_constant_);
}

static Status ApplyMatMulNaive(ComputeContext& context,
                               const Activation& activation,
                               const std::vector<const Tensor*>& inputs,
                               Tensor* output_tensor,
                               bool is_channels_last,
                               const MatMulComputeHelper& helper) {
  const auto* a = inputs[0];
  const auto* b = inputs[1];
  const bool has_bias = inputs.size() > 2;
  const uint32_t m = narrow<uint32_t>(helper.M());
  const uint32_t n = narrow<uint32_t>(helper.N());
  const uint32_t k = narrow<uint32_t>(helper.K());
  const bool is_zero_k = k == 0;
  const int components = GetMaxComponents(n);
  const int a_components = is_zero_k ? 1 : GetMaxComponents(k);
  const int64_t output_number = GetMaxComponents(m);
  const TensorShape& logical_output_shape = helper.OutputShape();
  const size_t output_rank = logical_output_shape.NumDimensions();
  const TensorShape outer_dims =
      output_rank > 2 ? logical_output_shape.Slice(0, output_rank - 2) : TensorShape({});
  const int64_t output_rows = a->Shape()[a->Shape().NumDimensions() - 2];
  const TensorShape output_program_shape{
      outer_dims.Size(), output_rows, n / components};
  const uint32_t output_size =
      narrow<uint32_t>(logical_output_shape.Size() / components / output_number);

  MatMulNaiveProgram program{activation, output_rank, output_number, has_bias,
                             is_channels_last, is_zero_k};
  program
      .CacheHint(activation.CacheKey(), std::to_string(components),
                 std::to_string(a_components), std::to_string(output_number),
                 std::to_string(is_channels_last), std::to_string(is_zero_k));
  if (!is_zero_k) {
    program
        .AddInputs({{a, ProgramTensorMetadataDependency::TypeAndRank, a_components},
                    {b, ProgramTensorMetadataDependency::TypeAndRank, components}})
        .AddIndices(outer_dims);
  }
  if (has_bias) {
    const int bias_components = is_channels_last ? components : 1;
    program.AddInput({inputs[2], ProgramTensorMetadataDependency::Rank, bias_components});
  }
  program
      .AddOutputs({{output_tensor, ProgramTensorMetadataDependency::None,
                    output_program_shape, components}})
      .SetDispatchGroupSize(CeilDiv(output_size, 64u))
      .AddUniformVariables({{output_size}, {m}, {n}, {k}});
  AppendActivationUniformsData(activation, program);
  return context.RunProgram(program);
}

static Status ApplyMatMulGemv(ComputeContext& context,
                              const Activation& activation,
                              const std::vector<const Tensor*>& inputs,
                              Tensor* output_tensor,
                              const MatMulComputeHelper& helper) {
  const auto* a = inputs[0];
  const auto* b = inputs[1];
  const uint32_t m = narrow<uint32_t>(a->Shape().SizeToDimension(a->Shape().NumDimensions() - 1));
  const uint32_t n = narrow<uint32_t>(helper.N());
  const uint32_t k = narrow<uint32_t>(helper.K());
  const uint32_t n_vec_count = n / 4;
  const bool has_bias = inputs.size() > 2;
  const uint32_t workgroup_y = k <= 128 ? MatMulGemvProgram::kSmallKWorkgroupSizeY : MatMulGemvProgram::kWorkgroupSizeY;

  MatMulGemvProgram program{activation, has_bias};
  program.CacheHint(activation.CacheKey(), has_bias)
      .AddInputs({{a, ProgramTensorMetadataDependency::Type, ProgramInput::Flatten},
                  {b, ProgramTensorMetadataDependency::Type, ProgramInput::Flatten, 4}})
      .AddOutput({output_tensor, ProgramTensorMetadataDependency::Type, ProgramOutput::Flatten, 4})
      .AddUniformVariables({{k}, {n}, {m}})
      .SetWorkgroupSize(MatMulGemvProgram::kWorkgroupSizeX, workgroup_y)
      .SetDispatchGroupSize(CeilDiv(n_vec_count, MatMulGemvProgram::kWorkgroupSizeX) * m);
  if (has_bias) {
    program.AddInput({inputs[2], ProgramTensorMetadataDependency::Type, ProgramInput::Flatten, 4});
  }
  AppendActivationUniformsData(activation, program);
  return context.RunProgram(program);
}

namespace {

class MatMulSmallKNProgram final : public Program<MatMulSmallKNProgram> {
 public:
  MatMulSmallKNProgram(const Activation& activation, bool has_bias, uint32_t constant_k, uint32_t constant_n,
                       bool full_rows, bool guard_workgroups, bool use_f32_accumulation)
      : Program{"MatMulSmallKN"},
        activation_(activation),
        has_bias_(has_bias),
        constant_k_(constant_k),
        constant_n_(constant_n),
        full_rows_(full_rows),
        guard_workgroups_(guard_workgroups),
        use_f32_accumulation_(use_f32_accumulation) {}

  Status GenerateShaderCode(ShaderHelper& shader) const override {
    const auto& a = shader.AddInput("a", ShaderUsage::None);
    const auto& b = shader.AddInput("b", ShaderUsage::None);
    const auto* bias = has_bias_ ? &shader.AddInput("bias", ShaderUsage::None) : nullptr;
    const auto& output = shader.AddOutput("output", ShaderUsage::UseValueTypeAlias | ShaderUsage::UseElementTypeAlias);
    const bool has_activation = activation_.activation_kind_ != ActivationKind::None;
    if (has_activation) {
      const char* value_type = use_f32_accumulation_ ? "vec4<f32>" : "output_value_t";
      const char* element_type = use_f32_accumulation_ ? "f32" : "output_element_t";
      shader.AdditionalImplementation()
          << GetActivationDeclaration(activation_, value_type, element_type)
          << "fn small_kn_activate(value_in: " << value_type << ") -> " << value_type << " {\n"
          << "  var value = value_in;\n"
          << GetActivationSnippet(activation_, value_type, element_type)
          << "\n  return value;\n}\n";
    }
    return WGSL_TEMPLATE_APPLY(shader, "math/matmul_small_kn.wgsl.template",
                               WGSL_TEMPLATE_PARAMETER(constant_n_vec, constant_n_ / 4),
                               WGSL_TEMPLATE_PARAMETER(full_rows, full_rows_),
                               WGSL_TEMPLATE_PARAMETER(guard_workgroups, guard_workgroups_),
                               WGSL_TEMPLATE_PARAMETER(has_activation, has_activation),
                               WGSL_TEMPLATE_PARAMETER(has_bias, has_bias_),
                               WGSL_TEMPLATE_PARAMETER(unroll_groups, constant_k_ / 4),
                               WGSL_TEMPLATE_PARAMETER(use_f32_accumulation, use_f32_accumulation_),
                               WGSL_TEMPLATE_VARIABLE(a, a),
                               WGSL_TEMPLATE_VARIABLE(b, b),
                               WGSL_TEMPLATE_OPTIONAL_VARIABLE(bias, bias),
                               WGSL_TEMPLATE_VARIABLE(output, output));
  }

  WEBGPU_PROGRAM_DEFINE_UNIFORM_VARIABLES({"M", ProgramUniformVariableDataType::Uint32},
                                          {"K", ProgramUniformVariableDataType::Uint32},
                                          {"N", ProgramUniformVariableDataType::Uint32},
                                          {"workgroup_count", ProgramUniformVariableDataType::Uint32},
                                          WEBGPU_PROGRAM_ACTIVATION_UNIFORM_VARIABLES);

 private:
  const Activation activation_;
  const bool has_bias_;
  const uint32_t constant_k_;
  const uint32_t constant_n_;
  const bool full_rows_;
  const bool guard_workgroups_;
  const bool use_f32_accumulation_;
};

}  // namespace

static Status ApplyMatMulSmallKN(ComputeContext& context,
                                 const Activation& activation, const std::vector<const Tensor*>& inputs,
                                 Tensor* output, uint32_t m, uint32_t k, uint32_t n,
                                 bool use_f32_accumulation) {
  const auto columns = n / 4;
  const uint32_t column_tile = std::min(columns, 8u);
  constexpr uint32_t workgroup_size = 32;
  const uint32_t rows_per_group = workgroup_size / column_tile;
  const bool full_rows = m % rows_per_group == 0;
  const bool has_bias = inputs.size() > 2;
  // Each logical workgroup covers at least one output vec4, so the checked
  // flat output size also bounds this product.
  const uint32_t workgroup_count = CeilDiv(m, rows_per_group) * CeilDiv(columns, column_tile);
  const bool guard_workgroups = workgroup_count > context.DeviceLimits().maxComputeWorkgroupsPerDimension;
  // Specializing the small channels enables loop unrolling and constant-divisor indexing.
  // Use uniforms for larger shapes to bound code size and share their shader variants.
  const uint32_t constant_k = k <= 128 ? k : 0u;
  const uint32_t constant_n = n <= 128 ? n : 0u;
  MatMulSmallKNProgram program{activation, has_bias, constant_k, constant_n, full_rows, guard_workgroups,
                               use_f32_accumulation};
  program.CacheHint(activation.CacheKey(), has_bias, constant_k, constant_n, full_rows, guard_workgroups, use_f32_accumulation)
      .AddInputs({{inputs[0], ProgramTensorMetadataDependency::Type, ProgramInput::Flatten, 4},
                  {inputs[1], ProgramTensorMetadataDependency::Type, ProgramInput::Flatten, 4}})
      .AddOutput({output, ProgramTensorMetadataDependency::Type, ProgramOutput::Flatten, 4})
      .AddUniformVariables({{m}, {k}, {n}, guard_workgroups ? ProgramUniformVariableValue{workgroup_count} : ProgramUniformVariableValue{}})
      .SetWorkgroupSize(workgroup_size)
      .SetDispatchGroupSize(workgroup_count);
  if (has_bias) {
    program.AddInput({inputs[2], ProgramTensorMetadataDependency::Type, ProgramInput::Flatten, 4});
  }
  AppendActivationUniformsData(activation, program);
  return context.RunProgram(program);
}

static Status ApplyMatMulPacked(ComputeContext& context,
                                const Activation& activation,
                                const std::vector<const Tensor*>& inputs,
                                Tensor* output_tensor,
                                bool is_channels_last,
                                const MatMulComputeHelper& helper,
                                const MatMulPackedConfiguration& configuration,
                                bool use_split_k) {
  const auto* a = inputs[0];
  const auto* b = inputs[1];
  const bool has_bias = inputs.size() > 2;
  const bool requires_fp32_accumulation =
      context.EnableMatmulFp32Accumulation() && a->IsDataType<MLFloat16>();
  TensorShape a_shape = a->Shape();
  TensorShape b_shape = b->Shape();
  TensorShape output_shape = helper.OutputShape();
  const int64_t batch_a =
      a_shape.NumDimensions() > 2 ? a_shape.SizeToDimension(a_shape.NumDimensions() - 2) : 1;
  const int64_t batch_b =
      b_shape.NumDimensions() > 2 ? b_shape.SizeToDimension(b_shape.NumDimensions() - 2) : 1;

  if (batch_a != 1 && batch_b == 1) {
    const int64_t batch_and_m = a_shape.SizeToDimension(a_shape.NumDimensions() - 1);
    a_shape = TensorShape({batch_and_m, helper.K()});
    b_shape = TensorShape({helper.K(), helper.N()});
    output_shape = TensorShape({batch_and_m, helper.N()});
  }

  const TensorShape outer_dims_a = a_shape.NumDimensions() > 2
                                       ? a_shape.Slice(0, a_shape.NumDimensions() - 2)
                                       : TensorShape({});
  const TensorShape outer_dims_b = b_shape.NumDimensions() > 2
                                       ? b_shape.Slice(0, b_shape.NumDimensions() - 2)
                                       : TensorShape({});
  const TensorShape outer_dims = output_shape.NumDimensions() > 2
                                     ? output_shape.Slice(0, output_shape.NumDimensions() - 2)
                                     : TensorShape({});
  const int64_t batch_size = outer_dims.Size();
  const uint32_t dim_a_outer = narrow<uint32_t>(a_shape[a_shape.NumDimensions() - 2]);
  const uint32_t dim_inner = narrow<uint32_t>(a_shape[a_shape.NumDimensions() - 1]);
  const uint32_t dim_b_outer = narrow<uint32_t>(b_shape[b_shape.NumDimensions() - 1]);
  const bool is_vec4 = dim_inner % 4 == 0 && dim_b_outer % 4 == 0;

  ORT_RETURN_IF_NOT(IsMatMulPackedConfigurationValid(configuration, is_vec4, use_split_k),
                    "MatMul packed configuration is invalid for ",
                    use_split_k ? "Split-K." : "the packed algorithm.");
  InlinedVector<int64_t> elements_per_thread{
      configuration.elements_per_thread[0],
      configuration.elements_per_thread[1],
      configuration.elements_per_thread[2]};
  const auto dispatch_x_value = TryGetMatMulPackedDispatchGroupCount(
      dim_b_outer, configuration.workgroup_size[0], configuration.elements_per_thread[0]);
  const auto dispatch_y_value = TryGetMatMulPackedDispatchGroupCount(
      dim_a_outer, configuration.workgroup_size[1], configuration.elements_per_thread[1]);
  const auto dispatch_z_value = TryGetMatMulPackedDispatchGroupCount(
      batch_size, configuration.workgroup_size[2], configuration.elements_per_thread[2]);
  ORT_RETURN_IF_NOT(dispatch_x_value.has_value() &&
                        dispatch_y_value.has_value() &&
                        dispatch_z_value.has_value(),
                    "MatMul packed dispatch dimensions exceed uint32 limits.");
  const uint32_t dispatch_x = *dispatch_x_value;
  const uint32_t dispatch_y = *dispatch_y_value;
  uint32_t dispatch_z = *dispatch_z_value;

  const int components = is_vec4 ? 4 : 1;
  const TensorShape a_shape_temp =
      CreateMatMulIntermediateShape(outer_dims_a, dim_a_outer, dim_inner, components);
  const TensorShape b_shape_temp =
      CreateMatMulIntermediateShape(outer_dims_b, dim_inner, dim_b_outer, components);
  const TensorShape output_shape_temp{batch_size, dim_a_outer, dim_b_outer / components};
  Tensor split_k_output;
  ProgramOutput output(output_tensor, ProgramTensorMetadataDependency::TypeAndRank,
                       output_shape_temp, components);
  const Tensor* bias = has_bias ? inputs[2] : nullptr;
  bool use_bias_in_matmul = has_bias;
  uint32_t split_dim_inner = 1;
  uint32_t splits_per_batch = 1;

  if (use_split_k) {
    ORT_RETURN_IF(context.KernelContext().GetUseDeterministicCompute(),
                  "MatMul algorithm packed_split_k does not support deterministic compute.");
    ORT_RETURN_IF_NOT(configuration.split_dim_inner > 1,
                      "MatMul algorithm packed_split_k is not configured for this adapter.");
    ORT_RETURN_IF_NOT(is_vec4,
                      "MatMul algorithm packed_split_k requires vec4 packing.");
    ORT_RETURN_IF_NOT(activation.activation_kind_ == ActivationKind::None,
                      "MatMul algorithm packed_split_k does not support a fused activation.");
    ORT_RETURN_IF_NOT(!has_bias || is_channels_last,
                      "MatMul algorithm packed_split_k requires channels-last bias layout.");

    Tensor* reduction_output = output_tensor;
    if (requires_fp32_accumulation) {
      split_k_output = context.CreateGPUTensor(DataTypeImpl::GetType<float>(), output_tensor->Shape());
      reduction_output = &split_k_output;
      output = ProgramOutput(reduction_output, ProgramTensorMetadataDependency::TypeAndRank,
                             output_shape_temp, components);
    }

    const auto fill_bias_program = CreateMatMulFillBiasOrZeroBeforeSplitKProgram(
        bias, reduction_output, /*is_gemm=*/false, /*beta=*/1.0f,
        /*output_components=*/4, output_shape_temp, narrow<uint32_t>(batch_size));
    ORT_RETURN_IF_ERROR(context.RunProgram(fill_bias_program));
    use_bias_in_matmul = false;
    split_dim_inner = configuration.split_dim_inner;
    const auto splits_per_batch_value = TryGetMatMulPackedDispatchGroupCount(
        dim_inner, split_dim_inner, 1);
    ORT_RETURN_IF_NOT(splits_per_batch_value.has_value(),
                      "MatMul packed Split-K count exceeds uint32 limits.");
    splits_per_batch = *splits_per_batch_value;
    const uint64_t dispatch_z_u64 =
        static_cast<uint64_t>(batch_size) * static_cast<uint64_t>(splits_per_batch);
    ORT_RETURN_IF_NOT(dispatch_z_u64 <= static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()),
                      "MatMul algorithm packed_split_k dispatch_z exceeds uint32_t range: ", dispatch_z_u64);
    dispatch_z = narrow<uint32_t>(dispatch_z_u64);
    output.is_atomic = true;
  }

  MatMulProgram program{activation, use_bias_in_matmul, is_vec4, elements_per_thread,
                        is_channels_last, split_dim_inner, configuration.tile_inner,
                        requires_fp32_accumulation};
  program
      .CacheHint(activation.CacheKey(), absl::StrJoin(elements_per_thread, "-"),
                 absl::StrJoin(configuration.workgroup_size, "-"),
                 std::to_string(is_vec4), components, is_channels_last,
                 split_dim_inner, configuration.tile_inner, requires_fp32_accumulation)
      .AddInputs({{a, ProgramTensorMetadataDependency::TypeAndRank, a_shape_temp, components},
                  {b, ProgramTensorMetadataDependency::TypeAndRank, b_shape_temp, components}})
      .AddUniformVariables({{dim_a_outer}, {dim_b_outer}, {dim_inner}, {dispatch_x}, {dispatch_y}, {dispatch_z}, {splits_per_batch}})
      .AddIndices(outer_dims)
      .SetDispatchGroupSize(dispatch_x, dispatch_y, dispatch_z)
      .SetWorkgroupSize(configuration.workgroup_size[0],
                        configuration.workgroup_size[1],
                        configuration.workgroup_size[2])
      .AddOutput(std::move(output));
  AppendActivationUniformsData(activation, program);

  if (use_bias_in_matmul) {
    const int bias_components = is_channels_last ? components : 1;
    const TensorShape reduced_bias_shape = ReduceShapeByComponents(bias->Shape(), bias_components);
    program.AddInput({bias, ProgramTensorMetadataDependency::Rank, reduced_bias_shape, bias_components});
  }

  ORT_RETURN_IF_ERROR(context.RunProgram(program));
  if (use_split_k && requires_fp32_accumulation) {
    const uint32_t output_size = narrow<uint32_t>(output_tensor->Shape().Size());
    const uint32_t vec_size = output_size / 4;
    CastProgram cast_program{ONNX_NAMESPACE::TensorProto_DataType_FLOAT16,
                             false, true, false, false};
    cast_program
        .AddInput({&split_k_output, ProgramTensorMetadataDependency::Type, {vec_size}, 4})
        .AddOutput({output_tensor, ProgramTensorMetadataDependency::None, {vec_size}, 4})
        .SetDispatchGroupSize(CeilDiv(vec_size, static_cast<uint32_t>(WORKGROUP_SIZE)))
        .AddUniformVariables({{vec_size}, {output_size}})
        .CacheHint(std::to_string(ONNX_NAMESPACE::TensorProto_DataType_FLOAT16));
    return context.RunProgram(cast_program);
  }
  return Status::OK();
}

Status MatMulComputeDispatcher::Compute(ComputeContext& context,
                                        const Activation& activation,
                                        const std::vector<const Tensor*>& inputs,
                                        Tensor* output_tensor,
                                        bool is_channels_last,
                                        bool b_is_constant) {
  const auto* a = inputs[0];
  const auto* b = inputs[1];
  const bool has_bias = inputs.size() > 2;
  const TensorShape& logical_a_shape = a->Shape();
  const TensorShape& logical_b_shape = b->Shape();
  ORT_RETURN_IF_NOT(logical_a_shape.NumDimensions() >= 2 && logical_b_shape.NumDimensions() >= 2,
                    "ComputeMatMul expects matrix or batched-matrix inputs.");

  MatMulComputeHelper helper;
  ORT_RETURN_IF_ERROR(helper.Compute(logical_a_shape, logical_b_shape));

  if (helper.OutputShape().Size() == 0) {
    return Status::OK();
  }
  if (helper.K() == 0) {
    if (const auto forced_algorithm = context.ForcedMatMulAlgorithm()) {
      ORT_RETURN_IF_NOT(*forced_algorithm == MatMulAlgorithm::Naive,
                        "MatMul algorithm ", MatMulAlgorithmName(*forced_algorithm),
                        " does not support these inputs or this device.");
    }
    // Empty inputs have null GPU buffers and must not be bound to a MatMul shader.
    const Tensor* bias = has_bias ? inputs[2] : nullptr;
    const bool bias_is_scalar = bias && bias->Shape().Size() == 1;
    if (bias) {
      const int64_t expected_bias_size = is_channels_last ? helper.N() : helper.M();
      ORT_RETURN_IF_NOT(bias_is_scalar || bias->Shape().Size() == expected_bias_size,
                        "Zero-K MatMul bias must be scalar or match the output channel dimension.");
    }
    const uint32_t output_size = narrow<uint32_t>(helper.OutputShape().Size());
    MatMulZeroKProgram program{activation, bias != nullptr, is_channels_last, bias_is_scalar};
    program.CacheHint(activation.CacheKey(), bias != nullptr, is_channels_last, bias_is_scalar)
        .AddOutput({output_tensor, ProgramTensorMetadataDependency::TypeAndRank, 1})
        .AddUniformVariables(
            {{output_size}, {narrow<uint32_t>(helper.M())}, {narrow<uint32_t>(helper.N())}})
        .SetDispatchGroupSize(CeilDiv(output_size, static_cast<uint32_t>(WORKGROUP_SIZE)));
    AppendActivationUniformsData(activation, program);
    if (bias) {
      program.AddInput({bias, ProgramTensorMetadataDependency::TypeAndRank, 1});
    }
    return context.RunProgram(program);
  }

  Initialize(context);
  const bool requires_fp32_accumulation =
      context.EnableMatmulFp32Accumulation() && a->IsDataType<MLFloat16>();
  const auto small_split = Env::Default().GetEnvironmentVar("ORT_WEBGPU_SMALL_MATMUL_SPLIT");
  const bool small_batch_one = logical_a_shape.SizeToDimension(logical_a_shape.NumDimensions() - 2) == 1 &&
                               logical_b_shape.SizeToDimension(logical_b_shape.NumDimensions() - 2) == 1;
  if ((small_split == "2" || small_split == "4" || small_split == "8") && small_batch_one && is_channels_last &&
      helper.M() >= 64 && helper.K() % 4 == 0 && helper.N() % 4 == 0 &&
      helper.K() <= 128 && helper.N() <= 128 &&
      context.HasFeature(wgpu::FeatureName::Subgroups) &&
      context.HasWGSLLanguageFeature(wgpu::WGSLLanguageFeatureName::SubgroupId)) {
    const uint32_t lanes = static_cast<uint32_t>(std::stoi(small_split));
    const uint32_t m = narrow<uint32_t>(helper.M()), n = narrow<uint32_t>(helper.N()), k = narrow<uint32_t>(helper.K());
    const auto workgroup_setting = Env::Default().GetEnvironmentVar("ORT_WEBGPU_SMALL_MATMUL_WG_SIZE");
    const uint32_t workgroup = workgroup_setting == "64" ? 64u : workgroup_setting == "256" ? 256u
                                                                                            : 128u;
    MatMulSmallSplitProgram program{activation, has_bias, requires_fp32_accumulation, lanes};
    const auto rows_setting = Env::Default().GetEnvironmentVar("ORT_WEBGPU_SMALL_MATMUL_ROWS");
    const auto minimum_m_setting = Env::Default().GetEnvironmentVar("ORT_WEBGPU_SMALL_MATMUL_ROWS_MIN_M");
    const uint32_t minimum_m = minimum_m_setting.empty() ? 0u : narrow<uint32_t>(std::stoul(minimum_m_setting));
    const uint32_t rows = m >= minimum_m ? (rows_setting == "2" ? 2u : rows_setting == "4" ? 4u
                                                                   : rows_setting == "8"   ? 8u
                                                                                           : 1u)
                                         : 1u;
    program.SetRows(rows);
    const auto subgroup_setting = Env::Default().GetEnvironmentVar("ORT_WEBGPU_SMALL_MATMUL_SG_SIZE");
    if (!subgroup_setting.empty() && subgroup_setting != "0") {
      const uint32_t size = narrow<uint32_t>(std::stoul(subgroup_setting));
      ORT_RETURN_IF_NOT(context.HasFeature(wgpu::FeatureName::SubgroupSizeControl) &&
                            size >= context.AdapterInfo().subgroupMinSize && size <= context.AdapterInfo().subgroupMaxSize,
                        "Unsupported requested small MatMul subgroup size: ", size);
      program.SetSubgroupSize(size);
    }
    program.CacheHint(activation.CacheKey(), has_bias, requires_fp32_accumulation, lanes, rows)
        .AddInputs({{a, ProgramTensorMetadataDependency::Type, 4}, {b, ProgramTensorMetadataDependency::Type, 4}})
        .AddOutput({output_tensor, ProgramTensorMetadataDependency::Type, 4})
        .SetUseSubgroupId(true)
        .SetWorkgroupSize(workgroup)
        .SetDispatchGroupSize(CeilDiv(CeilDiv(m, rows) * (n / 4u) * lanes, workgroup))
        .AddUniformVariables({m, n, k});
    if (has_bias) program.AddInput({inputs[2], ProgramTensorMetadataDependency::Type, 4});
    AppendActivationUniformsData(activation, program);
    return context.RunProgram(program);
  }
  SubgroupMatrixMatMulImpl* subgroup_impl = subgroup_matrix_impl_.get();
  const bool can_use_subgroup_matrix =
      !requires_fp32_accumulation && subgroup_impl != nullptr &&
      subgroup_impl->CanApply(context, inputs, is_channels_last, b_is_constant);
  const std::optional<uint32_t> subgroup_size = intel::SelectMatMulSubgroupSize(context);
  const bool has_subgroup_capability = subgroup_size.has_value();
  const int64_t batch_a =
      logical_a_shape.NumDimensions() > 2
          ? logical_a_shape.SizeToDimension(logical_a_shape.NumDimensions() - 2)
          : 1;
  const int64_t batch_b =
      logical_b_shape.NumDimensions() > 2
          ? logical_b_shape.SizeToDimension(logical_b_shape.NumDimensions() - 2)
          : 1;
  const TensorShape& logical_output_shape = helper.OutputShape();
  const uint64_t batch_size = logical_output_shape.NumDimensions() > 2
                                  ? narrow<uint64_t>(logical_output_shape.SizeToDimension(
                                        logical_output_shape.NumDimensions() - 2))
                                  : 1;
  const bool folds_batch_into_m = batch_a != 1 && batch_b == 1;
  const int64_t packed_m = folds_batch_into_m
                               ? logical_a_shape.SizeToDimension(logical_a_shape.NumDimensions() - 1)
                               : helper.M();
  const uint64_t packed_batch_size = folds_batch_into_m ? 1 : batch_size;
  const bool supports_channel_bias =
      !has_bias || (is_channels_last && inputs[2] != nullptr && inputs[2]->DataType() == output_tensor->DataType() &&
                    inputs[2]->Shape().Size() == helper.N());
  const bool can_run_gemv =
      packed_batch_size == 1 && packed_m >= 1 && packed_m <= 8 &&
      helper.N() > 0 && helper.N() % 4 == 0 && helper.K() > 0 &&
      supports_channel_bias &&
      a->IsDataType<MLFloat16>() && b->IsDataType<MLFloat16>() &&
      output_tensor->IsDataType<MLFloat16>();

  MatMulAlgorithmSelectionParams selection_params{};
  selection_params.m = helper.M();
  selection_params.n = helper.N();
  selection_params.k = helper.K();
  selection_params.packed_m = packed_m;
  selection_params.batch_size = batch_size;
  selection_params.packed_batch_size = packed_batch_size;
  selection_params.adapter_architecture = context.AdapterInfo().architecture;
  selection_params.a_data_type = a->GetElementType();
  selection_params.b_data_type = b->GetElementType();
  selection_params.use_f32_accumulation = requires_fp32_accumulation;
  selection_params.can_use_subgroup_matrix = can_use_subgroup_matrix;
  selection_params.can_run_gemv = can_run_gemv;
  selection_params.has_subgroup_capability = has_subgroup_capability;
  selection_params.subgroup_size = subgroup_size.value_or(0);
  selection_params.is_vec4 = helper.K() % 4 == 0 && helper.N() % 4 == 0;
  // The shader addresses flat vec4 tensors and workgroups with uint32 indices.
  constexpr auto max_index = std::numeric_limits<uint32_t>::max();
  selection_params.can_run_small_kn =
      is_channels_last && packed_batch_size == 1 && selection_params.is_vec4 && supports_channel_bias &&
      packed_m <= max_index && helper.K() <= max_index && helper.N() <= max_index &&
      a->Shape().Size() / 4 <= max_index && b->Shape().Size() / 4 <= max_index &&
      output_tensor->Shape().Size() / 4 <= max_index &&
      (a->IsDataType<MLFloat16>() || a->IsDataType<float>()) &&
      a->DataType() == b->DataType() && a->DataType() == output_tensor->DataType();
  selection_params.deterministic_compute = context.KernelContext().GetUseDeterministicCompute();
  selection_params.has_fused_activation = activation.activation_kind_ != ActivationKind::None;
  selection_params.has_bias = has_bias;
  selection_params.is_channels_last = is_channels_last;

  MatMulExecutionPlan plan{MatMulAlgorithm::Naive, MatMulNaiveConfiguration{}};
  ORT_RETURN_IF_ERROR(planner_->CreateExecutionPlan(
      selection_params, context.ForcedMatMulAlgorithm(), plan));
  const MatMulAlgorithm algorithm = plan.algorithm;
  const auto* packed_configuration = std::get_if<MatMulPackedConfiguration>(&plan.configuration);
  const auto* subgroup_configuration = std::get_if<MatMulSubgroupConfiguration>(&plan.configuration);

  switch (algorithm) {
    case MatMulAlgorithm::SubgroupMatrix:
      ORT_RETURN_IF_NOT(subgroup_impl != nullptr,
                        "MatMul algorithm subgroup_matrix is unavailable.");
      return subgroup_impl->Compute(
          context, inputs, output_tensor, activation, is_channels_last, b_is_constant);
    case MatMulAlgorithm::Gemv:
      return ApplyMatMulGemv(context, activation, inputs, output_tensor, helper);
    case MatMulAlgorithm::Naive:
      return ApplyMatMulNaive(
          context, activation, inputs, output_tensor, is_channels_last, helper);
    case MatMulAlgorithm::Subgroup:
      return intel::ApplyMatMulSubgroup(
          context, activation, inputs, output_tensor, is_channels_last,
          subgroup_configuration->subgroup_size);
    case MatMulAlgorithm::SmallKN:
      return ApplyMatMulSmallKN(context, activation, inputs, output_tensor, narrow<uint32_t>(packed_m),
                                narrow<uint32_t>(helper.K()), narrow<uint32_t>(helper.N()), requires_fp32_accumulation);
    case MatMulAlgorithm::Packed:
      return ApplyMatMulPacked(
          context, activation, inputs, output_tensor, is_channels_last, helper,
          *packed_configuration,
          /*use_split_k=*/false);
    case MatMulAlgorithm::PackedSplitK:
      return ApplyMatMulPacked(
          context, activation, inputs, output_tensor, is_channels_last, helper,
          *packed_configuration,
          /*use_split_k=*/true);
  }

  return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL, "Unknown MatMul algorithm.");
}

MatMulFillBiasOrZeroBeforeSplitKProgram CreateMatMulFillBiasOrZeroBeforeSplitKProgram(
    const Tensor* bias,
    Tensor* output,
    bool is_gemm,
    float beta,
    uint32_t output_components,
    const TensorShape& output_shape,
    uint32_t batch_size) {
  const bool has_bias = bias != nullptr;
  const bool bias_is_scalar = has_bias ? bias->Shape().Size() == 1 : false;

  MatMulFillBiasOrZeroBeforeSplitKProgram program(is_gemm, has_bias, output_components, bias_is_scalar);

  const uint32_t dim_a_outer = narrow<uint32_t>(output_shape[output_shape.NumDimensions() - 2]);
  const uint32_t dim_b_outer = narrow<uint32_t>(output_shape[output_shape.NumDimensions() - 1]);

  // Fill one value per invocation across all batches.
  const uint64_t total_outputs = static_cast<uint64_t>(batch_size) *
                                 static_cast<uint64_t>(dim_a_outer) *
                                 static_cast<uint64_t>(dim_b_outer);
  const uint64_t dispatch_x_u64 = CeilDiv(total_outputs, static_cast<uint64_t>(WORKGROUP_SIZE));
  ORT_ENFORCE(dispatch_x_u64 <= static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()),
              "dispatch_x exceeds uint32_t range: ", dispatch_x_u64);
  const uint32_t dispatch_x = narrow<uint32_t>(dispatch_x_u64);

  const uint32_t dim_b_outer_components = narrow<uint32_t>(dim_b_outer * output_components);
  program.CacheHint(is_gemm, has_bias, output_components, bias_is_scalar)
      .AddOutput({output, ProgramTensorMetadataDependency::TypeAndRank, output_shape, static_cast<int32_t>(output_components)})
      .AddUniformVariables({{dim_a_outer}, {dim_b_outer_components}, {beta}, {batch_size}})
      .SetDispatchGroupSize(dispatch_x);

  if (has_bias) {
    const TensorShape reduced_bias_shape = ReduceShapeByComponents(bias->Shape(), output_components);
    program.AddInput({bias, ProgramTensorMetadataDependency::TypeAndRank, reduced_bias_shape, static_cast<int32_t>(output_components)});
  }

  return program;
}

}  // namespace webgpu
}  // namespace onnxruntime
