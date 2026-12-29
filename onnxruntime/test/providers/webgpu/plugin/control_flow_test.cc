// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#if defined(ORT_UNIT_TEST_HAS_WEBGPU_PLUGIN_EP)

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

#include "gtest/gtest.h"

#include "core/graph/constants.h"
#include "core/graph/onnx_protobuf.h"
#include "core/session/onnxruntime_cxx_api.h"
#include "core/session/onnxruntime_ep_device_ep_metadata_keys.h"

extern std::unique_ptr<Ort::Env> ort_env;

namespace onnxruntime {
namespace test {
namespace {

constexpr int64_t kNumElements = 6;

void SetFloatVectorType(ONNX_NAMESPACE::ValueInfoProto& value_info, const std::string& name, bool static_shape) {
  value_info.set_name(name);
  auto* tensor_type = value_info.mutable_type()->mutable_tensor_type();
  tensor_type->set_elem_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT);
  auto* dim = tensor_type->mutable_shape()->add_dim();
  if (static_shape) {
    dim->set_dim_value(kNumElements);
  } else {
    dim->set_dim_param("N");
  }
}

enum class BranchKind {
  // The branch reads the graph input.
  kGraphInput,
  // The branch reads a value computed on WebGPU.
  kWebGpuValue,
  // An If on CPU inside the branch reads a value computed on WebGPU.
  kNestedIf,
  // As kNestedIf, but the first branch output is computed from that value on WebGPU.
  kWebGpuNodeAndNestedIf,
};

void SetNegNode(ONNX_NAMESPACE::NodeProto& node, const std::string& name, const std::string& input,
                const std::string& output) {
  node.set_name(name);
  node.set_op_type("Neg");
  node.add_input(input);
  node.add_output(output);
}

// Sets node to y1, y2 = If(cond) and calls add_branch_nodes(branch, prefix) to fill each branch. A branch has to
// produce <prefix>_out1 and <prefix>_out2.
template <typename AddBranchNodes>
void SetIfNode(ONNX_NAMESPACE::NodeProto& node, const std::string& name, const std::string& output1,
               const std::string& output2, bool static_shape, AddBranchNodes add_branch_nodes) {
  node.set_name(name);
  node.set_op_type("If");
  node.add_input("cond");
  node.add_output(output1);
  node.add_output(output2);
  for (const char* branch_name : {"then_branch", "else_branch"}) {
    auto* attribute = node.add_attribute();
    attribute->set_name(branch_name);
    attribute->set_type(ONNX_NAMESPACE::AttributeProto_AttributeType_GRAPH);
    auto& branch = *attribute->mutable_g();
    const std::string prefix = name + "_" + branch_name;
    branch.set_name(prefix);
    add_branch_nodes(branch, prefix);
    SetFloatVectorType(*branch.add_output(), prefix + "_out1", static_shape);
    SetFloatVectorType(*branch.add_output(), prefix + "_out2", static_shape);
  }
}

// y1, y2 = If(cond), where each branch computes Neg(v) twice, on CPU unless noted in BranchKind.
// The names of the nodes that have to run on CPU are added to cpu_node_names, one per line.
std::string CreateIfWithCpuBranchesModel(BranchKind kind, bool static_shape, std::string& cpu_node_names) {
  ONNX_NAMESPACE::ModelProto model;
  model.set_ir_version(8);
  auto* opset = model.add_opset_import();
  opset->set_domain(kOnnxDomain);
  opset->set_version(17);

  auto& graph = *model.mutable_graph();
  graph.set_name("if_with_cpu_branches");
  auto* cond = graph.add_input();
  cond->set_name("cond");
  auto* cond_type = cond->mutable_type()->mutable_tensor_type();
  cond_type->set_elem_type(ONNX_NAMESPACE::TensorProto_DataType_BOOL);
  cond_type->mutable_shape();
  SetFloatVectorType(*graph.add_input(), "x", static_shape);
  SetFloatVectorType(*graph.add_output(), "y1", static_shape);
  SetFloatVectorType(*graph.add_output(), "y2", static_shape);

  const std::string branch_input = kind == BranchKind::kGraphInput ? "x" : "x_neg";
  if (kind != BranchKind::kGraphInput) {
    SetNegNode(*graph.add_node(), "webgpu_neg", "x", branch_input);
  }

  const auto add_cpu_neg_nodes = [&](ONNX_NAMESPACE::GraphProto& branch, const std::string& prefix) {
    for (const char* suffix : {"1", "2"}) {
      const std::string name = prefix + "_neg" + suffix;
      SetNegNode(*branch.add_node(), name, branch_input, prefix + "_out" + suffix);
      cpu_node_names += name + "\n";
    }
  };
  const auto add_cpu_if_node = [&](ONNX_NAMESPACE::GraphProto& branch, const std::string& prefix) {
    const std::string name = prefix + "_if";
    SetIfNode(*branch.add_node(), name, prefix + "_out1", prefix + "_out2", static_shape, add_cpu_neg_nodes);
    cpu_node_names += name + "\n";
  };
  const auto add_webgpu_neg_and_cpu_if_nodes = [&](ONNX_NAMESPACE::GraphProto& branch, const std::string& prefix) {
    SetNegNode(*branch.add_node(), prefix + "_webgpu_neg", branch_input, prefix + "_out1");
    const std::string name = prefix + "_if";
    SetIfNode(*branch.add_node(), name, prefix + "_unused", prefix + "_out2", static_shape, add_cpu_neg_nodes);
    cpu_node_names += name + "\n";
  };
  if (kind == BranchKind::kNestedIf) {
    SetIfNode(*graph.add_node(), "if", "y1", "y2", static_shape, add_cpu_if_node);
  } else if (kind == BranchKind::kWebGpuNodeAndNestedIf) {
    SetIfNode(*graph.add_node(), "if", "y1", "y2", static_shape, add_webgpu_neg_and_cpu_if_nodes);
  } else {
    SetIfNode(*graph.add_node(), "if", "y1", "y2", static_shape, add_cpu_neg_nodes);
  }

  std::string serialized;
  EXPECT_TRUE(model.SerializeToString(&serialized));
  return serialized;
}

std::vector<Ort::ConstEpDevice> GetWebGpuDevice() {
  for (const auto& device : ort_env->GetEpDevices()) {
    if (std::string{device.EpName()} != kWebGpuExecutionProvider) {
      continue;
    }
    const auto metadata = device.Device().Metadata().GetKeyValuePairs();
    const auto is_virtual = metadata.find(kOrtHardwareDevice_MetadataKey_IsVirtual);
    if (is_virtual == metadata.end() || is_virtual->second != "1") {
      return {device};
    }
  }
  return {};
}

}  // namespace

// The If node runs on WebGPU and the nodes in its branches run on CPU (microsoft/onnxruntime#34460).
// The branch input must be read after it is computed on WebGPU, and the branch output must be written after WebGPU
// clears the If output. Run several times so that a reused If output buffer is cleared before it is written.
// The parameters are (branch kind, static shape).
class WebGpuPluginControlFlowTest : public ::testing::TestWithParam<std::tuple<BranchKind, bool>> {};

TEST_P(WebGpuPluginControlFlowTest, IfWithCpuBranchNodes) {
  const auto [kind, static_shape] = GetParam();
  const auto devices = GetWebGpuDevice();
  ASSERT_FALSE(devices.empty()) << "No WebGPU EP device found after plugin registration";

  std::string cpu_node_names;
  const std::string model = CreateIfWithCpuBranchesModel(kind, static_shape, cpu_node_names);
  Ort::SessionOptions session_options;
  const std::unordered_map<std::string, std::string> provider_options{{"forceCpuNodeNames", cpu_node_names}};
  session_options.AppendExecutionProvider_V2(*ort_env, devices, provider_options);
  Ort::Session session(*ort_env, model.data(), model.size(), session_options);

  const auto cpu_memory_info = Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeCPU);
  const std::array<int64_t, 1> shape{kNumElements};
  const std::array<const char*, 2> input_names{"cond", "x"};
  const std::array<const char*, 2> output_names{"y1", "y2"};
  for (int run = 0; run < 4; ++run) {
    const bool condition = run % 2 == 0;
    SCOPED_TRACE(::testing::Message() << "run " << run << (condition ? ", then branch" : ", else branch"));
    std::array<bool, 1> cond_data{condition};
    std::array<float, kNumElements> x_data{-7.f, -1.f, 0.5f, 2.f, 4.f, 19.f + 3.f * run};
    std::array<Ort::Value, 2> inputs{
        Ort::Value::CreateTensor<bool>(cpu_memory_info, cond_data.data(), cond_data.size(), nullptr, 0),
        Ort::Value::CreateTensor<float>(cpu_memory_info, x_data.data(), x_data.size(), shape.data(), shape.size())};

    auto outputs = session.Run(Ort::RunOptions{nullptr}, input_names.data(), inputs.data(), inputs.size(),
                               output_names.data(), output_names.size());
    ASSERT_EQ(outputs.size(), output_names.size());
    for (size_t output = 0; output < outputs.size(); ++output) {
      SCOPED_TRACE(output_names[output]);
      ASSERT_EQ(outputs[output].GetTensorTypeAndShapeInfo().GetElementCount(), x_data.size());
      const float* y = outputs[output].GetTensorData<float>();
      for (size_t i = 0; i < x_data.size(); ++i) {
        EXPECT_EQ(y[i], kind == BranchKind::kGraphInput ? -x_data[i] : x_data[i]) << "at index " << i;
      }
    }
  }
}

INSTANTIATE_TEST_SUITE_P(WebGpuPluginControlFlowTests, WebGpuPluginControlFlowTest,
                         ::testing::Combine(::testing::Values(BranchKind::kGraphInput, BranchKind::kWebGpuValue,
                                                              BranchKind::kNestedIf,
                                                              BranchKind::kWebGpuNodeAndNestedIf),
                                            ::testing::Bool()),
                         [](const ::testing::TestParamInfo<std::tuple<BranchKind, bool>>& info) {
                           const auto kind = std::get<0>(info.param);
                           const std::string name = kind == BranchKind::kGraphInput    ? "GraphInput"
                                                    : kind == BranchKind::kWebGpuValue ? "WebGpuValue"
                                                    : kind == BranchKind::kNestedIf    ? "NestedIf"
                                                                                       : "WebGpuNodeAndNestedIf";
                           return name + (std::get<1>(info.param) ? "StaticShape" : "SymbolicShape");
                         });

}  // namespace test
}  // namespace onnxruntime

#endif  // defined(ORT_UNIT_TEST_HAS_WEBGPU_PLUGIN_EP)
