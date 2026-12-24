// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "core/providers/webgpu/reduction/reduction_ops.h"
#include <limits>
#include <memory>
#include <sstream>
#include "core/framework/data_transfer_manager.h"
#include "core/providers/webgpu/data_transfer.h"
#include "core/providers/webgpu/shader_helper.h"
#include "core/providers/webgpu/webgpu_supported_types.h"
#include "core/providers/webgpu/tensor/transpose.h"

namespace onnxruntime {
namespace webgpu {

#define REGISTER_REDUCE_VERSIONED_KERNEL(ReduceOp, begin, end)                         \
  ONNX_OPERATOR_VERSIONED_KERNEL_EX(                                                   \
      ReduceOp,                                                                        \
      kOnnxDomain,                                                                     \
      begin, end,                                                                      \
      kWebGpuExecutionProvider,                                                        \
      (*KernelDefBuilder::Create()).TypeConstraint("T", WebGpuSupportedNumberTypes()), \
      ReduceOp);

#define REGISTER_REDUCE_VERSIONED_KERNEL_WITH_AXIS_IN_INPUT(ReduceOp, begin, end)                                             \
  ONNX_OPERATOR_VERSIONED_KERNEL_EX(                                                                                          \
      ReduceOp,                                                                                                               \
      kOnnxDomain,                                                                                                            \
      begin, end,                                                                                                             \
      kWebGpuExecutionProvider,                                                                                               \
      (*KernelDefBuilder::Create()).TypeConstraint("T", WebGpuSupportedNumberTypes()).InputMemoryType(OrtMemTypeCPUInput, 1), \
      ReduceOp);

#define REGISTER_REDUCE_KERNEL(ReduceOp, version)                                                                             \
  ONNX_OPERATOR_KERNEL_EX(                                                                                                    \
      ReduceOp,                                                                                                               \
      kOnnxDomain,                                                                                                            \
      version,                                                                                                                \
      kWebGpuExecutionProvider,                                                                                               \
      (*KernelDefBuilder::Create()).TypeConstraint("T", WebGpuSupportedNumberTypes()).InputMemoryType(OrtMemTypeCPUInput, 1), \
      ReduceOp);

REGISTER_REDUCE_VERSIONED_KERNEL(ReduceMean, 1, 10);
REGISTER_REDUCE_VERSIONED_KERNEL(ReduceMean, 11, 12);
REGISTER_REDUCE_VERSIONED_KERNEL(ReduceMean, 13, 17);
REGISTER_REDUCE_KERNEL(ReduceMean, 18);

REGISTER_REDUCE_VERSIONED_KERNEL(ReduceMax, 1, 10);
REGISTER_REDUCE_VERSIONED_KERNEL(ReduceMax, 11, 11);
REGISTER_REDUCE_VERSIONED_KERNEL(ReduceMax, 12, 12);
REGISTER_REDUCE_VERSIONED_KERNEL(ReduceMax, 13, 17);
REGISTER_REDUCE_VERSIONED_KERNEL_WITH_AXIS_IN_INPUT(ReduceMax, 18, 19);
REGISTER_REDUCE_KERNEL(ReduceMax, 20);

REGISTER_REDUCE_VERSIONED_KERNEL(ReduceMin, 1, 10);
REGISTER_REDUCE_VERSIONED_KERNEL(ReduceMin, 11, 11);
REGISTER_REDUCE_VERSIONED_KERNEL(ReduceMin, 12, 12);
REGISTER_REDUCE_VERSIONED_KERNEL(ReduceMin, 13, 17);
REGISTER_REDUCE_VERSIONED_KERNEL_WITH_AXIS_IN_INPUT(ReduceMin, 18, 19);
REGISTER_REDUCE_KERNEL(ReduceMin, 20);

// ReduceSum: versions 1-12 use axes as attribute; version 13+ uses axes as a CPU input tensor.
// Factory functions allow conditional int64 support on the T type constraint.
// NOTE: int64 reduction in the WebGPU shader uses i32 (low 32 bits only); values outside
// the int32 range will produce incorrect results — same limitation as Range.
KernelCreateInfo CreateReduceSumVersionedKernelInfo(int start_version, int end_version, bool enable_int64) {
  const auto& type_constraints = GetOpTypeConstraints(enable_int64, false);
  KernelCreatePtrFn kernel_create_fn = [](FuncManager&, const OpKernelInfo& info, std::unique_ptr<OpKernel>& out) -> Status {
    out = std::make_unique<ReduceSum>(info);
    return Status::OK();
  };
  return {KernelDefBuilder()
              .SetName("ReduceSum")
              .SetDomain(kOnnxDomain)
              .SinceVersion(start_version, end_version)
              .Provider(kWebGpuExecutionProvider)
              .TypeConstraint("T", type_constraints)
              .Build(),
          kernel_create_fn};
}

KernelCreateInfo CreateReduceSumKernelInfo(int since_version, bool enable_int64) {
  const auto& type_constraints = GetOpTypeConstraints(enable_int64, false);
  KernelCreatePtrFn kernel_create_fn = [](FuncManager&, const OpKernelInfo& info, std::unique_ptr<OpKernel>& out) -> Status {
    out = std::make_unique<ReduceSum>(info);
    return Status::OK();
  };
  return {KernelDefBuilder()
              .SetName("ReduceSum")
              .SetDomain(kOnnxDomain)
              .SinceVersion(since_version)
              .Provider(kWebGpuExecutionProvider)
              .TypeConstraint("T", type_constraints)
              .InputMemoryType(OrtMemTypeCPUInput, 1)
              .Build(),
          kernel_create_fn};
}

REGISTER_REDUCE_VERSIONED_KERNEL(ReduceProd, 1, 10);
REGISTER_REDUCE_VERSIONED_KERNEL(ReduceProd, 11, 12);
REGISTER_REDUCE_VERSIONED_KERNEL(ReduceProd, 13, 17);
REGISTER_REDUCE_KERNEL(ReduceProd, 18);

REGISTER_REDUCE_VERSIONED_KERNEL(ReduceL1, 1, 10);
REGISTER_REDUCE_VERSIONED_KERNEL(ReduceL1, 11, 12);
REGISTER_REDUCE_VERSIONED_KERNEL(ReduceL1, 13, 17);
REGISTER_REDUCE_KERNEL(ReduceL1, 18);

REGISTER_REDUCE_VERSIONED_KERNEL(ReduceL2, 1, 10);
REGISTER_REDUCE_VERSIONED_KERNEL(ReduceL2, 11, 12);
REGISTER_REDUCE_VERSIONED_KERNEL(ReduceL2, 13, 17);
REGISTER_REDUCE_KERNEL(ReduceL2, 18);

REGISTER_REDUCE_VERSIONED_KERNEL(ReduceLogSum, 1, 10);
REGISTER_REDUCE_VERSIONED_KERNEL(ReduceLogSum, 11, 12);
REGISTER_REDUCE_VERSIONED_KERNEL(ReduceLogSum, 13, 17);
REGISTER_REDUCE_KERNEL(ReduceLogSum, 18);

REGISTER_REDUCE_VERSIONED_KERNEL(ReduceSumSquare, 1, 10);
REGISTER_REDUCE_VERSIONED_KERNEL(ReduceSumSquare, 11, 12);
REGISTER_REDUCE_VERSIONED_KERNEL(ReduceSumSquare, 13, 17);
REGISTER_REDUCE_KERNEL(ReduceSumSquare, 18);

REGISTER_REDUCE_VERSIONED_KERNEL(ReduceLogSumExp, 1, 10);
REGISTER_REDUCE_VERSIONED_KERNEL(ReduceLogSumExp, 11, 12);
REGISTER_REDUCE_VERSIONED_KERNEL(ReduceLogSumExp, 13, 17);
REGISTER_REDUCE_KERNEL(ReduceLogSumExp, 18);

REGISTER_REDUCE_VERSIONED_KERNEL(ArgMax, 1, 10);
REGISTER_REDUCE_VERSIONED_KERNEL(ArgMax, 11, 12);
REGISTER_REDUCE_KERNEL(ArgMax, 13);

REGISTER_REDUCE_VERSIONED_KERNEL(ArgMin, 1, 10);
REGISTER_REDUCE_VERSIONED_KERNEL(ArgMin, 11, 12);
REGISTER_REDUCE_KERNEL(ArgMin, 13);

std::unordered_map<std::string, ReduceOpType> reduce_op_types = {
    {"ReduceMax", ReduceOpType::Max},
    {"ReduceMin", ReduceOpType::Min},
    {"ReduceMean", ReduceOpType::Mean},
    {"ReduceSum", ReduceOpType::Sum},
    {"ReduceProd", ReduceOpType::Prod},
    {"ReduceSumSquare", ReduceOpType::SumSquare},
    {"ReduceLogSumExp", ReduceOpType::LogSumExp},
    {"ReduceL1", ReduceOpType::L1},
    {"ReduceL2", ReduceOpType::L2},
    {"ReduceLogSum", ReduceOpType::LogSum},
    {"ArgMax", ReduceOpType::ArgMax},
    {"ArgMin", ReduceOpType::ArgMin},
    {"ArgMax_select_last_index", ReduceOpType::ArgMax_select_last_index},
    {"ArgMin_select_last_index", ReduceOpType::ArgMin_select_last_index},
};

std::unordered_map<ReduceOpType, std::string> reduce_op_code_map = {
    {ReduceOpType::Max, "select(bestValue, candidate, candidate > bestValue)"},
    {ReduceOpType::Min, "select(bestValue, candidate, candidate < bestValue)"},
    {ReduceOpType::Mean, "bestValue + candidate"},
    {ReduceOpType::Sum, "bestValue + candidate"},
    {ReduceOpType::Prod, "bestValue * candidate"},
    {ReduceOpType::SumSquare, "bestValue + candidate * candidate"},
    {ReduceOpType::L1, "bestValue + abs(candidate)"},
    {ReduceOpType::L2, "bestValue + candidate * candidate"},
    {ReduceOpType::LogSum, "bestValue + candidate"},
};

std::unordered_map<ReduceOpType, std::string> reduce_op_shared_code_map = {
    {ReduceOpType::Max, "select(bestValue, candidate, candidate > bestValue)"},
    {ReduceOpType::Min, "select(bestValue, candidate, candidate < bestValue)"},
    {ReduceOpType::Mean, "bestValue + candidate"},
    {ReduceOpType::Sum, "bestValue + candidate"},
    {ReduceOpType::Prod, "bestValue * candidate"},
    {ReduceOpType::SumSquare, "bestValue + candidate"},
    {ReduceOpType::L1, "bestValue + candidate"},
    {ReduceOpType::L2, "bestValue + candidate"},
    {ReduceOpType::LogSum, "bestValue + candidate"},
};

std::unordered_map<ReduceOpType, std::string> reduce_op_init_values_map = {
    {ReduceOpType::Mean, "0"},
    {ReduceOpType::Sum, "0"},
    {ReduceOpType::Prod, "1"},
    {ReduceOpType::SumSquare, "0"},
    {ReduceOpType::L1, "0"},
    {ReduceOpType::L2, "0"},
    {ReduceOpType::LogSum, "0"},
};

std::unordered_map<ReduceOpType, std::string> reduce_op_output_values_map = {
    {ReduceOpType::Max, "bestValue"},
    {ReduceOpType::Min, "bestValue"},
    {ReduceOpType::Mean, "bestValue / acc_t(uniforms.reduceSize)"},
    {ReduceOpType::Sum, "bestValue"},
    {ReduceOpType::Prod, "bestValue"},
    {ReduceOpType::SumSquare, "bestValue"},
    {ReduceOpType::L1, "bestValue"},
    {ReduceOpType::L2, "sqrt(f32(bestValue))"},
    {ReduceOpType::LogSum, "log(f32(bestValue))"},
};

// LogSumExp is computed as max + log(sum(exp(x - max))) so exp() cannot overflow. As in the CPU
// kernel, an infinite max is returned as-is and -inf elements are skipped (exp(-inf) is 0), which
// avoids inf - inf = NaN. Inf literals are invalid in WGSL const-expressions, so the empty-input
// result (-inf) comes from a runtime log(0).
constexpr const char kLogSumExpNaiveHeader[] =
    "var lse_max = f32(0);\n"
    "var lse_sum = f32(0);\n"
    "var lse_any = false;\n";
constexpr const char kLogSumExpNaiveBody[] =
    "let lse_x = f32(current_element);\n"
    "if (!lse_any || lse_x > lse_max) {\n"
    "  if (lse_any && lse_sum != 0.0) { lse_sum *= exp(lse_max - lse_x); }\n"
    "  lse_max = lse_x;\n"
    "  lse_any = true;\n"
    "}\n"
    "if (bitcast<u32>(lse_x) != 0xff800000u) { lse_sum += exp(lse_x - lse_max); }\n";
constexpr const char kLogSumExpNaiveFooter[] =
    "let lse_max_is_inf = (bitcast<u32>(lse_max) & 0x7fffffffu) == 0x7f800000u;\n"
    "let output_value = output_value_t(select(lse_max + log(lse_sum), lse_max, lse_max_is_inf));\n";

std::unordered_map<ReduceOpType, ReduceOpSpecificCode> reduce_op_naive_code_map = {
    {ReduceOpType::Max, {"var max_element = first_element;", "max_element = max(max_element, current_element);", "let output_value = output_value_t(max_element);"}},
    {ReduceOpType::Min, {"var min_element = first_element;", "min_element = min(min_element, current_element);", "let output_value = output_value_t(min_element);"}},
    {ReduceOpType::Mean, {"var sum = f32(0);", "sum += f32(current_element);", "let output_value = output_value_t(sum / f32(uniforms.reduce_size));"}},
    {ReduceOpType::Sum, {"var sum = f32(0);", "sum += f32(current_element);", "let output_value = output_value_t(sum);"}},
    {ReduceOpType::Prod, {"var prod = f32(1);", "prod *= f32(current_element);", "let output_value = output_value_t(prod);"}},
    {ReduceOpType::SumSquare, {"var sum_square = f32(0);", "sum_square += f32(current_element) * f32(current_element);", "let output_value = output_value_t(sum_square);"}},
    {ReduceOpType::LogSumExp, {kLogSumExpNaiveHeader, kLogSumExpNaiveBody, kLogSumExpNaiveFooter}},
    {ReduceOpType::L1, {"var l1 = f32(0);", "l1 += abs(f32(current_element));", "let output_value = output_value_t(l1);"}},
    {ReduceOpType::L2, {"var l2 = f32(0);", "l2 += f32(current_element) * f32(current_element);", "let output_value = output_value_t(sqrt(l2));"}},
    {ReduceOpType::LogSum, {"var sum = f32(0);", "sum += f32(current_element);", "let output_value = output_value_t(log(sum));"}},
    {ReduceOpType::ArgMax, {"var best_element = first_element; var best_index = u32(0);", "if (current_element > best_element) { best_element = current_element; best_index = last_index; };", "let output_value = output_value_t(best_index);"}},
    {ReduceOpType::ArgMin, {"var best_element = first_element;; var best_index = u32(0);", "if (current_element < best_element) { best_element = current_element; best_index = last_index; };", "let output_value = output_value_t(best_index);"}},
    {ReduceOpType::ArgMax_select_last_index, {"var best_element = first_element; var best_index = u32(0);", "if (current_element >= best_element) { best_element = current_element; best_index = last_index; };", "let output_value = output_value_t(best_index);"}},
    {ReduceOpType::ArgMin_select_last_index, {"var best_element = first_element;; var best_index = u32(0);", "if (current_element <= best_element) { best_element = current_element; best_index = last_index; };", "let output_value = output_value_t(best_index);"}},
};

ReduceOpType StringToReduceOp(std::string name) {
  ORT_ENFORCE(reduce_op_types.contains(name), "Unsupported reduction op type: ", name);
  return reduce_op_types[name];
}

Status ReduceNaiveProgram::GenerateShaderCode(ShaderHelper& shader) const {
  const auto& code = reduce_op_naive_code_map.at(reduce_op_type_);
  const auto& output = shader.AddOutput("output", ShaderUsage::UseUniform | ShaderUsage::UseIndicesTypeAlias | ShaderUsage::UseValueTypeAlias);
  if (is_input_empty_) {
    shader.MainFunctionBody() << shader.GuardAgainstOutOfBoundsWorkgroupSizes("uniforms.output_size")
                              << code.loop_header_
                              << code.loop_footer_
                              << output.SetByOffset("global_idx", "output_value");
    return Status::OK();
  }
  const auto& input = shader.AddInput("input", ShaderUsage::UseUniform | ShaderUsage::UseIndicesTypeAlias | ShaderUsage::UseValueTypeAlias);
  const bool is_arg_max = reduce_op_type_ == ReduceOpType::ArgMax ||
                          reduce_op_type_ == ReduceOpType::ArgMax_select_last_index;
  const bool is_arg_min = reduce_op_type_ == ReduceOpType::ArgMin ||
                          reduce_op_type_ == ReduceOpType::ArgMin_select_last_index;
  const bool is_arg_reduce = is_arg_max || is_arg_min;
  const auto input_var_type = Inputs()[0].var_type;
  const bool is_float_arg_reduce =
      is_arg_reduce &&
      (input_var_type == ProgramVariableDataType::Float32 || input_var_type == ProgramVariableDataType::Float16);
  bool reduce_on_all_axes = no_op_with_empty_axes_ == false && axes_.empty();
  std::string loop_header;
  std::string loop_body;
  if (is_float_arg_reduce) {
    // Use explicit IEEE NaN bit checks in f32 so fast-math shader backends (e.g. D3D12/FXC)
    // do not turn (x >= NaN) into true when select_last_index is enabled.
    const bool select_last_index = reduce_op_type_ == ReduceOpType::ArgMax_select_last_index ||
                                   reduce_op_type_ == ReduceOpType::ArgMin_select_last_index;
    shader.AdditionalImplementation()
        << "fn is_nan(value: f32) -> bool {\n"
        << "  return (bitcast<u32>(value) & 0x7fffffffu) > 0x7f800000u;\n"
        << "}\n";
    loop_header = "let first_element = f32(" + input.GetByIndices("input_indices") +
                  ");\nvar best_element = first_element; var best_index = u32(0);\n";
    loop_body = "let current_element = f32(" + input.GetByIndices("input_indices") +
                ");\nif (!is_nan(current_element) && !is_nan(best_element) && current_element " +
                (is_arg_max ? (select_last_index ? ">=" : ">") : (select_last_index ? "<=" : "<")) +
                " best_element) { best_element = current_element; best_index = last_index; }\n";
  } else {
    loop_header = code.loop_header_.find("first_element") == std::string::npos
                      ? code.loop_header_
                      : "let first_element = " + input.GetByIndices("input_indices") + ";\n" + code.loop_header_ + "\n";
    loop_body = "let current_element: input_value_t = " + input.GetByIndices("input_indices") + ";\n" + code.loop_body_;
  }
  std::string loop_footer = code.loop_footer_;
  const auto input_rank = input.Rank();
  for (int i = 0, l = 0; i < input_rank; ++i) {
    if (reduce_on_all_axes || std::find(axes_.begin(), axes_.end(), i) != axes_.end()) {
      if (keepdims_) {
        l++;
      }
      std::stringstream ss;
      std::string index = "i" + std::to_string(i);
      ss << "for (var " << index << " : u32 = 0; " << index << " < " << input.IndicesGet("uniforms.input_shape", i) << "; " << index << "++) {\n";
      if (loop_body.find("last_index") != std::string::npos) {
        ss << "let last_index = " + index + ";\n";
      }
      ss << input.IndicesSet("input_indices", i, index) << ";\n";
      ss << loop_body << "\n";
      ss << "}\n";
      loop_body = ss.str();
    } else {
      std::stringstream ss;
      std::string index = "i" + std::to_string(i);
      ss << "let " << index << " = " << output.IndicesGet("output_indices", l) << ";\n";
      ss << input.IndicesSet("input_indices", i, index) << ";\n";
      ss << loop_header << "\n";
      loop_header = ss.str();
      l++;
    }
  }
  std::stringstream input_indices_init_value;
  for (int i = 0; i < input_rank - 1; ++i) {
    input_indices_init_value << "0, ";
  }
  input_indices_init_value << "0";
  shader.MainFunctionBody() << shader.GuardAgainstOutOfBoundsWorkgroupSizes("uniforms.output_size")
                            << "let output_indices: output_indices_t = " << output.OffsetToIndices("global_idx") << ";\n"
                            << "var input_indices: input_indices_t = input_indices_t(" << input_indices_init_value.str() << ");\n"
                            << loop_header << loop_body << loop_footer;
  shader.MainFunctionBody() << output.SetByOffset("global_idx", "output_value");
  return Status::OK();
}

namespace {

constexpr uint32_t kArgMaxWorkgroupSize = 128;
constexpr uint32_t kArgMaxTileSize = 2048;

class ArgMaxSingleRowProgram final : public Program<ArgMaxSingleRowProgram> {
 public:
  explicit ArgMaxSingleRowProgram(bool final_pass)
      : Program(final_pass ? "ArgMaxSingleRowFinal" : "ArgMaxSingleRowPartial"), final_pass_(final_pass) {}

  WEBGPU_PROGRAM_DEFINE_UNIFORM_VARIABLES({"count", ProgramUniformVariableDataType::Uint32});

  Status GenerateShaderCode(ShaderHelper& shader) const override {
    const auto& scores = shader.AddInput("scores", ShaderUsage::UseValueTypeAlias);
    const auto* partial = final_pass_ ? &shader.AddInput("partial", ShaderUsage::UseValueTypeAlias) : nullptr;
    const auto& output = shader.AddOutput("output", ShaderUsage::UseValueTypeAlias);
    const bool is_f16 = Inputs()[0].var_type == ProgramVariableDataType::Float16;

    shader.AdditionalImplementation() << "var<workgroup> winners: array<vec2<u32>, " << kArgMaxWorkgroupSize << ">;\n"
                                      << R"(
fn better(candidate: vec2<u32>, best: vec2<u32>) -> bool {
  return candidate.x > best.x || (candidate.x == best.x && candidate.y < best.y);
}

fn score_key(bits: u32, index: u32) -> u32 {
  let magnitude = bits & 0x7fffffffu;
  if (magnitude > 0x7f800000u) {
    return select(0u, 0xffffffffu, index == 0u);
  }
  if (magnitude == 0u) {
    return 0x80000000u;
  }
  return bits ^ select(0x80000000u, 0xffffffffu, bits > 0x7fffffffu);
}
)";

    auto& body = shader.MainFunctionBody();
    if (final_pass_) {
      body << "let begin = 0u; let end = uniforms.count;\n";
    } else {
      body << "let tile_count = (uniforms.count - 1u) / " << kArgMaxTileSize << "u + 1u;\n"
           << "if (workgroup_idx >= tile_count) { return; }\n"
           << "let begin = workgroup_idx * " << kArgMaxTileSize << "u;\n"
           << "let end = begin + min(uniforms.count - begin, " << kArgMaxTileSize << "u);\n";
    }
    const auto write_winner = final_pass_ ? output.SetByOffset("0u", "vec2<u32>(winners[0].y, 0u)", true)
                                          : output.SetByOffset("workgroup_idx", "winners[0].y");
    const std::string score_expr = is_f16 ? ("f32(" + scores.GetByOffset("index") + ")") : scores.GetByOffset("index");
    body << "var best = vec2<u32>(0u, 0xffffffffu);\n"
         << "for (var offset = begin + local_idx; offset < end; offset += " << kArgMaxWorkgroupSize << "u) {\n"
         << "  let index = " << (partial ? partial->GetByOffset("offset") : "offset") << ";\n"
         << "  let key = score_key(bitcast<u32>(" << score_expr << "), index);\n"
         << "  let candidate = vec2<u32>(key, index);\n"
         << "  if (better(candidate, best)) { best = candidate; }\n"
         << "}\n"
         << "winners[local_idx] = best;\n"
         << "workgroupBarrier();\n"
         << "for (var stride = " << kArgMaxWorkgroupSize / 2 << "u; stride > 0u; stride >>= 1u) {\n"
         << "  if (local_idx < stride) {\n"
         << "    let candidate = winners[local_idx + stride];\n"
         << "    if (better(candidate, winners[local_idx])) { winners[local_idx] = candidate; }\n"
         << "  }\n"
         << "  workgroupBarrier();\n"
         << "}\n"
         << "if (local_idx == 0u) {\n"
         << "  " << write_winner << "\n"
         << "}\n";
    return Status::OK();
  }

 private:
  const bool final_pass_;
};

// Two-pass tiled ArgMax over a single wide FP32 or FP16 row (up to uint32_t::max() - kArgMaxTileSize elements).
// Pass 1 reduces each 2048-element tile to one winning index; Pass 2 strides across all tile winners in one
// workgroup, so two passes cover any supported length while preserving earliest-index tie-breaking and NaN rules.
Status ArgMaxSingleRow(ComputeContext& context, const Tensor& input, const TensorShape& output_shape) {
  const auto count = static_cast<uint32_t>(input.Shape().Size());
  const auto tiles = (count - 1) / kArgMaxTileSize + 1;
  auto partial = context.CreateGPUTensor(DataTypeImpl::GetType<uint32_t>(), TensorShape({tiles}));

  ArgMaxSingleRowProgram reduce_tiles(false);
  reduce_tiles.AddInput({&input, ProgramTensorMetadataDependency::Type})
      .AddOutput({&partial, ProgramTensorMetadataDependency::Type})
      .SetDispatchGroupSize(tiles)
      .SetWorkgroupSize(kArgMaxWorkgroupSize)
      .AddUniformVariables({{count}});
  ORT_RETURN_IF_ERROR(context.RunProgram(reduce_tiles));

  ArgMaxSingleRowProgram reduce_final(true);
  reduce_final.AddInputs({{&input, ProgramTensorMetadataDependency::Type},
                          {&partial, ProgramTensorMetadataDependency::Type}})
      .AddOutput({context.Output(0, output_shape), ProgramTensorMetadataDependency::Type})
      .SetDispatchGroupSize(1)
      .SetWorkgroupSize(kArgMaxWorkgroupSize)
      .AddUniformVariables({{tiles}});
  return context.RunProgram(reduce_final);
}

}  // namespace

Status ReduceSharedProgram::GenerateShaderCode(ShaderHelper& shader) const {
  const bool is_arg_max = reduce_op_type_ == ReduceOpType::ArgMax ||
                          reduce_op_type_ == ReduceOpType::ArgMax_select_last_index;
  const bool is_arg_min = reduce_op_type_ == ReduceOpType::ArgMin ||
                          reduce_op_type_ == ReduceOpType::ArgMin_select_last_index;
  const bool is_arg_reduce = is_arg_max || is_arg_min;
  const bool select_last_index = reduce_op_type_ == ReduceOpType::ArgMax_select_last_index ||
                                 reduce_op_type_ == ReduceOpType::ArgMin_select_last_index;
  const auto usage = ShaderUsage::UseUniform | ShaderUsage::UseIndicesTypeAlias |
                     ShaderUsage::UseValueTypeAlias | ShaderUsage::UseElementTypeAlias;
  const auto& input = shader.AddInput("_A", usage);
  const auto& output = shader.AddOutput("output", usage);
  const bool is_log_sum_exp = reduce_op_type_ == ReduceOpType::LogSumExp;
  const auto input_var_type = Inputs()[0].var_type;
  const bool is_float_arg_reduce =
      is_arg_reduce &&
      (input_var_type == ProgramVariableDataType::Float32 || input_var_type == ProgramVariableDataType::Float16);
  // Arg reductions compare input values (promoted to f32 for f16 to use IEEE NaN bit checks)
  // while producing indices in output_value_t.
  // Non-arg f16 reductions accumulate in f32 so sums, sums of squares and products don't overflow f16's range.
  const bool accumulate_in_f32 =
      is_arg_reduce ? (input_var_type == ProgramVariableDataType::Float16)
                    : (is_log_sum_exp || Outputs()[0].var_type == ProgramVariableDataType::Float16);
  const char* acc_type = accumulate_in_f32 ? "f32" : (is_arg_reduce ? "_A_value_t" : "output_value_t");
  shader.AdditionalImplementation()
      << "alias acc_t = " << acc_type << ";\n"
      << "var<workgroup> aBestValues : array<acc_t, " << workgroup_size_ << ">;\n\n"
      << "fn DIV_CEIL(a : u32, b : u32) -> u32 {\n"
      << "  return ((a - 1u) / b + 1u);\n"
      << "}\n";
  if (is_arg_reduce) {
    shader.AdditionalImplementation()
        << "var<workgroup> aBestIndices : array<u32, " << workgroup_size_ << ">;\n";
    if (is_float_arg_reduce) {
      // Use explicit IEEE bit checks rather than relying solely on floating-point NaN
      // comparisons, which fast-math shader backends may optimize away.
      shader.AdditionalImplementation()
          << "fn is_nan(value: f32) -> bool {\n"
          << "  return (bitcast<u32>(value) & 0x7fffffffu) > 0x7f800000u;\n"
          << "}\n"
          << "fn prefer(candidate: acc_t, index: u32, best: acc_t, best_index: u32) -> bool {\n"
          << "  return !is_nan(candidate) && !is_nan(best) &&\n"
          << "      (candidate " << (is_arg_max ? ">" : "<") << " best ||\n"
          << "       (candidate == best && index " << (select_last_index ? ">" : "<") << " best_index));\n"
          << "}\n";
    } else {
      shader.AdditionalImplementation()
          << "fn prefer(candidate: acc_t, index: u32, best: acc_t, best_index: u32) -> bool {\n"
          << "  return candidate " << (is_arg_max ? ">" : "<") << " best ||\n"
          << "      (candidate == best && index " << (select_last_index ? ">" : "<") << " best_index);\n"
          << "}\n";
    }
  }

  // Tree-reduces each invocation's bestValue across the workgroup. Afterwards aBestValues[0] holds
  // the result and is visible to every invocation.
  const auto reduce_across_workgroup = [&](std::string_view combine) {
    shader.MainFunctionBody() << "aBestValues[local_idx] = bestValue;\n"
                              << "workgroupBarrier();\n"
                              << "{\n"
                              << "  var reduceSize = min(length, " << workgroup_size_ << ");\n"
                              << "  for (var currentSize = reduceSize / 2; reduceSize > 1; currentSize = reduceSize / 2) {\n"
                              << "    let interval = DIV_CEIL(reduceSize, 2u);\n"
                              << "    if (local_idx < currentSize) {\n"
                              << "      let candidate = aBestValues[local_idx + interval];\n"
                              << "      bestValue = " << combine << ";\n"
                              << "      aBestValues[local_idx] = bestValue;\n"
                              << "    }\n"
                              << "    reduceSize = interval;\n"
                              << "    workgroupBarrier();\n"
                              << "  }\n"
                              << "}\n";
  };

  shader.MainFunctionBody() << "if (workgroup_idx >= uniforms.totalWorkgroups) {\n"
                            << "  return;\n"
                            << "}\n";

  if (stage_ == ReduceSharedStage::Partial) {
    shader.MainFunctionBody() << "let outputIndex = workgroup_idx;\n"
                              << "let unitIdx = workgroup_idx / uniforms.partsPerUnit;\n"
                              << "let partIdx = workgroup_idx % uniforms.partsPerUnit;\n"
                              << "let baseChunk = uniforms.reduceSize / uniforms.partsPerUnit;\n"
                              << "let remainder = uniforms.reduceSize % uniforms.partsPerUnit;\n"
                              << "let start = partIdx * baseChunk + min(partIdx, remainder);\n"
                              << "let length = baseChunk + select(0u, 1u, partIdx < remainder);\n"
                              << "let offset = unitIdx * uniforms.reduceSize + start;\n";
  } else if (stage_ == ReduceSharedStage::Final) {
    shader.MainFunctionBody() << "let outputIndex = workgroup_idx;\n"
                              << "let length = uniforms.partsPerUnit;\n"
                              << "let offset = outputIndex * uniforms.partsPerUnit;\n";
  } else {
    shader.MainFunctionBody() << "let outputIndex = workgroup_idx;\n"
                              << "let offset = outputIndex * uniforms.reduceSize;\n"
                              << "let length = uniforms.reduceSize;\n";
  }

  if (is_arg_reduce) {
    // Seed every lane from the first element: a leading NaN stays the incumbent,
    // while later NaNs are ignored. Explicit indices preserve ties across lanes.
    shader.MainFunctionBody() << "var bestIndex = 0u;\n"
                              << "var bestValue = acc_t(" << input.GetByOffset("offset") << ");\n"
                              << "for (var k = local_idx; k < length; k += " << workgroup_size_ << ") {\n"
                              << "  let candidate = acc_t(" << input.GetByOffset("offset + k") << ");\n"
                              << "  let candidateIndex = k;\n"
                              << "  if (prefer(candidate, candidateIndex, bestValue, bestIndex)) {\n"
                              << "    bestValue = candidate;\n"
                              << "    bestIndex = candidateIndex;\n"
                              << "  }\n"
                              << "}\n"
                              << "aBestValues[local_idx] = bestValue;\n"
                              << "aBestIndices[local_idx] = bestIndex;\n"
                              << "workgroupBarrier();\n"
                              << "for (var interval = " << workgroup_size_ / 2
                              << "u; interval > 0u; interval >>= 1u) {\n"
                              << "  if (local_idx < interval) {\n"
                              << "    let candidate = aBestValues[local_idx + interval];\n"
                              << "    let candidateIndex = aBestIndices[local_idx + interval];\n"
                              << "    if (prefer(candidate, candidateIndex, bestValue, bestIndex)) {\n"
                              << "      bestValue = candidate;\n"
                              << "      bestIndex = candidateIndex;\n"
                              << "      aBestValues[local_idx] = bestValue;\n"
                              << "      aBestIndices[local_idx] = bestIndex;\n"
                              << "    }\n"
                              << "  }\n"
                              << "  workgroupBarrier();\n"
                              << "}\n"
                              << "if (local_idx == 0) {\n"
                              << "  let outputValue = output_value_t(bestIndex);\n"
                              << "  " << output.SetByOffset("outputIndex", "outputValue") << ";\n"
                              << "}\n";
    return Status::OK();
  }

  if (is_log_sum_exp) {
    // max + log(sum(exp(x - max))) so exp() cannot overflow. Matches the CPU kernel: an infinite max
    // is returned as-is, and -inf elements are skipped to avoid inf - inf = NaN.
    constexpr std::string_view kMaxCombine = "select(bestValue, candidate, candidate > bestValue)";
    shader.MainFunctionBody() << "var bestValue = acc_t(" << input.GetByOffset("offset") << ");\n"
                              << "for (var k = local_idx; k < length; k += " << workgroup_size_ << ") {\n"
                              << "  let candidate = acc_t(" << input.GetByOffset("offset + k") << ");\n"
                              << "  bestValue = " << kMaxCombine << ";\n"
                              << "}\n";
    reduce_across_workgroup(kMaxCombine);
    shader.MainFunctionBody() << "let rowMax = aBestValues[0];\n"
                              << "workgroupBarrier();\n"
                              << "bestValue = acc_t(0);\n"
                              << "for (var k = local_idx; k < length; k += " << workgroup_size_ << ") {\n"
                              << "  let x = acc_t(" << input.GetByOffset("offset + k") << ");\n"
                              << "  if (bitcast<u32>(x) != 0xff800000u) {\n"
                              << "    bestValue += exp(x - rowMax);\n"
                              << "  }\n"
                              << "}\n";
    reduce_across_workgroup("bestValue + candidate");
    shader.MainFunctionBody() << "if (local_idx == 0) {\n"
                              << "  let rowMaxIsInf = (bitcast<u32>(rowMax) & 0x7fffffffu) == 0x7f800000u;\n"
                              << "  let outputValue = output_value_t(select(rowMax + log(bestValue), rowMax, rowMaxIsInf));\n"
                              << "  " << output.SetByOffset("outputIndex", "outputValue") << ";\n"
                              << "}\n";
    return Status::OK();
  }

  const std::string init_expr = (reduce_op_type_ == ReduceOpType::Max || reduce_op_type_ == ReduceOpType::Min)
                                    ? input.GetByOffset("offset")
                                    : reduce_op_init_values_map[reduce_op_type_];
  const std::string& loop_combine = (stage_ == ReduceSharedStage::Final)
                                        ? reduce_op_shared_code_map[reduce_op_type_]
                                        : reduce_op_code_map[reduce_op_type_];
  const std::string output_expr = (stage_ == ReduceSharedStage::Partial)
                                      ? std::string("bestValue")
                                      : reduce_op_output_values_map[reduce_op_type_];

  shader.MainFunctionBody() << "var bestValue = acc_t(" << init_expr << ");\n"
                            << "for (var k = local_idx; k < length; k += " << workgroup_size_ << ") {\n"
                            << "  let candidate = acc_t(" << input.GetByOffset("offset + k") << ");\n"
                            << "  bestValue = " << loop_combine << ";\n"
                            << "}\n";
  reduce_across_workgroup(reduce_op_shared_code_map[reduce_op_type_]);
  shader.MainFunctionBody() << "if (local_idx == 0) {\n"
                            << "  let outputValue = output_value_t(" << output_expr << ");\n"
                            << "  " << output.SetByOffset("outputIndex", "outputValue") << ";\n"
                            << "}\n";
  return Status::OK();
}

template <bool allow_multi_axes>
Status ReduceKernel<allow_multi_axes>::ComputeInternal(ComputeContext& context) const {
  const auto* input_tensor = context.Input(0);
  ORT_RETURN_IF_ERROR(CheckInput(input_tensor));
  InlinedVector<uint32_t> input_axes;
  bool add_suffix = name_ == "ArgMax" || name_ == "ArgMin";
  ReduceOpType reduce_op_type = StringToReduceOp(name_ + std::string((select_last_index_ != 0 && add_suffix) ? "_select_last_index" : ""));
  auto rank = input_tensor->Shape().NumDimensions();
  auto transform_axis = [rank](int64_t axis) {
    if (axis < 0) {
      axis += rank;
    }
    if (axis < 0 || static_cast<size_t>(axis) >= rank) {
      ORT_THROW("Axes values must be in the range [-rank, rank-1]. Got: ", axis);
    }
    return static_cast<uint32_t>(axis);
  };
  // Check if axes input is provided and copy the axes values to input_axes
  if (context.InputCount() > 1) {
    ORT_ENFORCE(axes_.empty(), "Axes attribute may not be specified when axes input is also provided.");
    const Tensor* axes_tensor = context.Input<Tensor>(1);
    if (nullptr != axes_tensor) {
      auto size = static_cast<size_t>(axes_tensor->Shape()[0]);
      const auto* data = axes_tensor->Data<int64_t>();
      input_axes.reserve(size);
      std::transform(data, data + size, std::back_inserter(input_axes), transform_axis);
    }
  } else {
    input_axes.reserve(axes_.size());
    std::transform(axes_.begin(), axes_.end(), std::back_inserter(input_axes), transform_axis);
  }
  if (input_axes.empty()) {
    if (noop_with_empty_axes_ || rank == 0) {
      // If axes is empty and noop_with_empty_axes_ is true, it is a no-op according to the spec
      // If input tensor is a scalar and it's not a ReduceLogSum or ReduceSumSquare, return the input tensor as is.
      if (rank == 0 && (name_ == "ReduceLogSum" || name_ == "ReduceSumSquare" || name_ == "ReduceL1" || name_ == "ReduceL2")) {
        // For ReduceLogSum with scalar input, output = log(input)
        // For ReduceSumSquare with scalar input, output = input * input
        auto output = context.Output(0, input_tensor->Shape());
        // We need to run the operation even for scalar inputs for these ops
        constexpr uint32_t output_size = 1;
        constexpr uint32_t reduce_size = 1;
        ReduceNaiveProgram program(name_, reduce_op_type, keepdims_, noop_with_empty_axes_, input_axes, false);
        program.AddInput({input_tensor, ProgramTensorMetadataDependency::TypeAndRank})
            .AddOutput({output, ProgramTensorMetadataDependency::TypeAndRank})
            .SetDispatchGroupSize(1)
            .AddUniformVariables({{output_size}, {static_cast<uint32_t>(noop_with_empty_axes_ ? 1 : 0)}, {reduce_size}});
        return context.RunProgram(program);
      } else {
        // For other ops, or when axes is empty with noop_with_empty_axes_ true, just copy the input
        auto output = context.Output(0, input_tensor->Shape());
        if (output->DataRaw() != input_tensor->DataRaw()) {
          ORT_RETURN_IF_ERROR(Info().GetDataTransferManager().CopyTensor(*input_tensor, *output));
        }
        return Status::OK();
      }
    } else {
      // If axes is empty and noop_with_empty_axes_ is false, it is a reduction over all axes
      input_axes.resize(rank);
      std::iota(input_axes.begin(), input_axes.end(), 0);
    }
  }
  // reduce_axes element is either 1 or 0 depending on whether the axis is reduced or not
  std::vector<uint32_t> reduce_axes;
  reduce_axes.resize(rank, 0);
  for (auto axis : input_axes) {
    reduce_axes[axis] = 1;
  }
  size_t output_size = 1;
  size_t reduce_size = 1;
  // Compute output shape
  TensorShapeVector output_shape_vector;
  bool is_input_empty = false;
  for (size_t i = 0; i < input_tensor->Shape().NumDimensions(); ++i) {
    is_input_empty |= input_tensor->Shape()[i] == 0;
    if (reduce_axes[i] == 1) {
      if (keepdims_) {
        output_shape_vector.push_back(1);
      }
      reduce_size *= input_tensor->Shape()[i];
    } else {
      output_shape_vector.push_back(input_tensor->Shape()[i]);
      output_size *= input_tensor->Shape()[i];
    }
  }
  TensorShape output_shape(output_shape_vector);
  if (output_size == 0) {
    ORT_IGNORE_RETURN_VALUE(context.Output(0, output_shape));
    return Status::OK();
  }

  if (reduce_op_type == ReduceOpType::ArgMax && output_size == 1 && reduce_size >= 2 * kArgMaxTileSize &&
      reduce_size <= std::numeric_limits<uint32_t>::max() - kArgMaxTileSize &&
      (input_tensor->IsDataType<float>() || input_tensor->IsDataType<MLFloat16>())) {
    return ArgMaxSingleRow(context, *input_tensor, output_shape);
  }

  // Prefer the naive Reduce path when the shared path would pay extra overhead (transposing non-innermost reduce axes).
  constexpr size_t kReduceNaiveMaxReduceSize = 128;
  constexpr size_t kReduceNaiveMinOutputSize = 20000;
  bool are_axes_innermost = true;
  size_t axes_rank = input_axes.size();
  for (size_t i = 0; i < input_axes.size() && are_axes_innermost; ++i) {
    if (input_axes[axes_rank - 1 - i] != rank - 1 - i) {
      are_axes_innermost = false;
      break;
    }
  }
  // Short rows can already expose enough parallelism across outputs; avoid the
  // per-row workgroup and barrier overhead until the reduction is long enough.
  // When output_size is already large, require a longer row before switching to
  // per-row workgroups so barrier overhead does not outweigh coalescing gains.
  constexpr size_t kArgMinMaxMinReduceSize = 256;
  constexpr size_t kArgMinMaxLargeOutputMinReduceSize = 512;
  constexpr size_t kArgMinMaxLargeOutputSize = 1024;
  const bool is_arg_reduce = add_suffix;
  const size_t arg_min_reduce_size =
      output_size >= kArgMinMaxLargeOutputSize ? kArgMinMaxLargeOutputMinReduceSize : kArgMinMaxMinReduceSize;
  const bool can_use_shared_arg_reduce =
      is_arg_reduce && are_axes_innermost && !is_input_empty && reduce_size >= arg_min_reduce_size;
  bool use_naive_reduction = (is_arg_reduce && !can_use_shared_arg_reduce) ||
                             (reduce_size < 32 && output_size > 1024) ||
                             (!are_axes_innermost && reduce_size <= kReduceNaiveMaxReduceSize &&
                              output_size > kReduceNaiveMinOutputSize) ||
                             is_input_empty || input_tensor->Shape().NumDimensions() == 0;

  if (use_naive_reduction) {
    ReduceNaiveProgram program(name_, reduce_op_type, keepdims_, noop_with_empty_axes_, input_axes, is_input_empty);
    if (!is_input_empty) {
      program.AddInput({input_tensor, ProgramTensorMetadataDependency::TypeAndRank});
    }

    // TODO: the ReduceKernel class is designed to use `keepdims_`, `noop_with_empty_axes_` and input axes as uniform variables,
    //       but the current implementation does not work without them in cache key.
    //       This is a temporary workaround to make it work. We should fix this in the future.
    program.CacheHint(keepdims_,
                      noop_with_empty_axes_,
                      select_last_index_,
                      absl::StrJoin(input_axes, ","))
        .AddOutput({context.Output(0, output_shape), ProgramTensorMetadataDependency::TypeAndRank})
        .SetDispatchGroupSize((output_size + WORKGROUP_SIZE - 1) / WORKGROUP_SIZE)
        .AddUniformVariables({{static_cast<uint32_t>(output_size)},
                              {static_cast<uint32_t>(noop_with_empty_axes_ ? 1 : 0)},
                              {static_cast<uint32_t>(reduce_size)}});

    return context.RunProgram(program);
  } else {
    Tensor input_transpose;
    if (!are_axes_innermost) {
      InlinedVector<size_t> perm;
      for (size_t i = 0; i < rank; ++i) {
        if (reduce_axes[i] == 0) {
          perm.push_back(static_cast<size_t>(i));
        }
      }
      for (size_t i = 0; i < rank; ++i) {
        if (reduce_axes[i] == 1) {
          perm.push_back(static_cast<size_t>(i));
        }
      }
      // If the axes are not innermost, we need to reorder the input tensor to make them innermost
      TensorShapeVector input_shape_vector = input_tensor->Shape().AsShapeVector();
      TensorShapeVector input_transpose_shape_vector(input_shape_vector.size());
      for (size_t i = 0; i < input_shape_vector.size(); ++i) {
        input_transpose_shape_vector[i] = input_shape_vector[perm[i]];
      }
      TensorShape input_transpose_shape(input_transpose_shape_vector);
      input_transpose = context.CreateGPUTensor(input_tensor->DataType(), input_transpose_shape);
      TransposeProgram transpose_program(perm, false);
      transpose_program.CacheHint(absl::StrJoin(perm, "-"))
          .AddInput({input_tensor, ProgramTensorMetadataDependency::TypeAndRank})
          .AddOutput({&input_transpose, ProgramTensorMetadataDependency::TypeAndRank})
          .SetDispatchGroupSize((input_tensor->Shape().Size() + WORKGROUP_SIZE - 1) / WORKGROUP_SIZE)
          .AddUniformVariable({static_cast<uint32_t>(input_transpose_shape.Size())});
      ORT_RETURN_IF_ERROR(context.RunProgram(transpose_program));
      input_tensor = &input_transpose;
    }
    // Split large reductions across multiple workgroups when output_size alone cannot saturate
    // the GPU. Restrict to associative or non-negative reductions (Max, Min, L1, L2, SumSquare)
    // where contiguous partitioning cannot introduce signed cancellation or spurious intermediate
    // overflow compared to the strided single-stage reduction.
    constexpr size_t kTargetWorkgroups = 256;
    constexpr size_t kMinElemsPerPart = 1024;
    constexpr size_t kMaxPartsPerUnit = 256;
    const bool supports_two_stage =
        reduce_op_type == ReduceOpType::Max ||
        reduce_op_type == ReduceOpType::Min ||
        reduce_op_type == ReduceOpType::L1 ||
        reduce_op_type == ReduceOpType::L2 ||
        reduce_op_type == ReduceOpType::SumSquare;
    size_t parts_per_unit = 1;
    if (supports_two_stage &&
        output_size > 0 && output_size < kTargetWorkgroups &&
        reduce_size >= 2 * kMinElemsPerPart) {
      const size_t desired_parts = (kTargetWorkgroups + output_size - 1) / output_size;
      const size_t max_parts_by_work = reduce_size / kMinElemsPerPart;
      parts_per_unit = std::min({desired_parts, max_parts_by_work, kMaxPartsPerUnit});
    }

    if (parts_per_unit > 1) {
      constexpr uint32_t kStage1WorkgroupSize = 256;
      const uint32_t stage2_workgroup_size = parts_per_unit <= 64 ? static_cast<uint32_t>(WORKGROUP_SIZE) : 256u;
      // Keep intermediate partials in f32 when reducing f16 inputs so partial sums cannot overflow f16.
      const MLDataType partial_dtype =
          input_tensor->IsDataType<MLFloat16>() ? DataTypeImpl::GetType<float>() : input_tensor->DataType();
      TensorShape partial_shape({static_cast<int64_t>(output_size), static_cast<int64_t>(parts_per_unit)});
      Tensor partial_tensor = context.CreateGPUTensor(partial_dtype, partial_shape);

      const uint32_t stage1_workgroups = static_cast<uint32_t>(output_size * parts_per_unit);
      ReduceSharedProgram stage1(name_ + "Partial", reduce_op_type, kStage1WorkgroupSize,
                                 ReduceSharedStage::Partial);
      stage1.CacheHint(kStage1WorkgroupSize, static_cast<int>(ReduceSharedStage::Partial))
          .AddInput({input_tensor, ProgramTensorMetadataDependency::TypeAndRank})
          .AddOutput({&partial_tensor, ProgramTensorMetadataDependency::TypeAndRank})
          .SetDispatchGroupSize(stage1_workgroups)
          .SetWorkgroupSize(kStage1WorkgroupSize)
          .AddUniformVariables({{static_cast<uint32_t>(reduce_size)},
                                {static_cast<uint32_t>(parts_per_unit)},
                                {stage1_workgroups}});
      ORT_RETURN_IF_ERROR(context.RunProgram(stage1));

      const uint32_t stage2_workgroups = static_cast<uint32_t>(output_size);
      ReduceSharedProgram stage2(name_ + "Final", reduce_op_type, stage2_workgroup_size,
                                 ReduceSharedStage::Final);
      stage2.CacheHint(stage2_workgroup_size, static_cast<int>(ReduceSharedStage::Final))
          .AddInput({&partial_tensor, ProgramTensorMetadataDependency::TypeAndRank})
          .AddOutput({context.Output(0, output_shape), ProgramTensorMetadataDependency::TypeAndRank})
          .SetDispatchGroupSize(stage2_workgroups)
          .SetWorkgroupSize(stage2_workgroup_size)
          .AddUniformVariables({{static_cast<uint32_t>(reduce_size)},
                                {static_cast<uint32_t>(parts_per_unit)},
                                {stage2_workgroups}});
      return context.RunProgram(stage2);
    }

    const auto& limits = context.DeviceLimits();
    const bool supports_256_workgroup =
        limits.maxComputeWorkgroupSizeX >= 256u && limits.maxComputeInvocationsPerWorkgroup >= 256u;
    const uint32_t workgroup_size =
        (output_size == 1 && supports_256_workgroup) ? 256u : static_cast<uint32_t>(WORKGROUP_SIZE);
    const uint32_t total_workgroups = static_cast<uint32_t>(output_size);
    ReduceSharedProgram program(name_, reduce_op_type, workgroup_size, ReduceSharedStage::Single);
    program.CacheHint(select_last_index_, workgroup_size, static_cast<int>(ReduceSharedStage::Single))
        .AddInput({input_tensor, ProgramTensorMetadataDependency::TypeAndRank})
        .AddOutput({context.Output(0, output_shape), ProgramTensorMetadataDependency::TypeAndRank})
        .SetDispatchGroupSize(total_workgroups)
        .SetWorkgroupSize(workgroup_size)
        .AddUniformVariables({{static_cast<uint32_t>(reduce_size)},
                              {1u},
                              {total_workgroups}});
    return context.RunProgram(program);
  }
}

}  // namespace webgpu
}  // namespace onnxruntime
