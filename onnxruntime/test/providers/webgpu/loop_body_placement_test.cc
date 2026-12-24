// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <functional>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "core/framework/tensor.h"
#include "core/graph/constants.h"
#include "core/graph/graph.h"
#include "core/graph/onnx_protobuf.h"
#include "core/session/inference_session.h"

#include "test/test_environment.h"
#include "test/unittest_util/framework_test_utils.h"
#include "test/util/include/asserts.h"
#include "test/util/include/default_providers.h"
#include "test/util/include/inference_session_wrapper.h"

// Building a graph and assigning its nodes to EPs needs a full build.
#if !defined(ORT_MINIMAL_BUILD)

namespace onnxruntime {
namespace test {
namespace {

constexpr int64_t kSteps = 3;
constexpr int64_t kWidth = 2;

void AddValueInfo(ONNX_NAMESPACE::ValueInfoProto& info, const std::string& name, int32_t elem_type,
                  const std::vector<int64_t>& dims) {
  info.set_name(name);
  auto* tensor_type = info.mutable_type()->mutable_tensor_type();
  tensor_type->set_elem_type(elem_type);
  auto* shape = tensor_type->mutable_shape();  // A scalar has a shape without dimensions.
  for (int64_t dim : dims) {
    shape->add_dim()->set_dim_value(dim);
  }
}

ONNX_NAMESPACE::NodeProto& AddNode(ONNX_NAMESPACE::GraphProto& graph, const std::string& op_type,
                                   const std::vector<std::string>& inputs, const std::vector<std::string>& outputs) {
  auto& node = *graph.add_node();
  node.set_name(op_type + "_" + outputs[0]);
  node.set_op_type(op_type);
  for (const auto& input : inputs) {
    node.add_input(input);
  }
  for (const auto& output : outputs) {
    node.add_output(output);
  }
  return node;
}

void AddIntAttribute(ONNX_NAMESPACE::NodeProto& node, const std::string& name, int64_t value) {
  auto* attribute = node.add_attribute();
  attribute->set_name(name);
  attribute->set_type(ONNX_NAMESPACE::AttributeProto_AttributeType_INT);
  attribute->set_i(value);
}

void AddGraphAttribute(ONNX_NAMESPACE::NodeProto& node, const std::string& name,
                       const ONNX_NAMESPACE::GraphProto& graph) {
  auto* attribute = node.add_attribute();
  attribute->set_name(name);
  attribute->set_type(ONNX_NAMESPACE::AttributeProto_AttributeType_GRAPH);
  *attribute->mutable_g() = graph;
}

void AddInitializer(ONNX_NAMESPACE::GraphProto& graph, const std::string& name, int32_t elem_type,
                    const std::vector<int64_t>& dims, const std::string& raw_data) {
  auto* tensor = graph.add_initializer();
  tensor->set_name(name);
  tensor->set_data_type(elem_type);
  for (int64_t dim : dims) {
    tensor->add_dims(dim);
  }
  tensor->set_raw_data(raw_data);
}

ONNX_NAMESPACE::ModelProto MakeModel(int64_t opset = 13) {
  ONNX_NAMESPACE::ModelProto model;
  model.set_ir_version(ONNX_NAMESPACE::IR_VERSION);
  auto* onnx_opset = model.add_opset_import();
  onnx_opset->set_domain("");
  onnx_opset->set_version(opset);
  auto* ms_opset = model.add_opset_import();
  ms_opset->set_domain(kMSDomain);
  ms_opset->set_version(1);
  model.mutable_graph()->set_name("main");
  return model;
}

std::string Serialize(const ONNX_NAMESPACE::ModelProto& model) {
  std::string bytes;
  EXPECT_TRUE(model.SerializeToString(&bytes));
  return bytes;
}

// A model that runs a Scan over the rows of `X * X`, summing them in its state `s` (`s = s + x`) and emitting
// `y = s * s` per row, or `y = sqrt(s)` with `sqrt_output`. The Mul in front gives the Scan an input produced on the
// GPU.
std::string BuildScanModel(int32_t elem_type, bool sqrt_output = false) {
  auto model = MakeModel();

  ONNX_NAMESPACE::GraphProto body;
  body.set_name("body");
  AddValueInfo(*body.add_input(), "s", elem_type, {kWidth});
  AddValueInfo(*body.add_input(), "x", elem_type, {kWidth});
  AddNode(body, "Add", {"s", "x"}, {"s_next"});
  if (sqrt_output) {
    AddNode(body, "Sqrt", {"s_next"}, {"y"});
  } else {
    AddNode(body, "Mul", {"s_next", "s_next"}, {"y"});
  }
  AddValueInfo(*body.add_output(), "s_next", elem_type, {kWidth});
  AddValueInfo(*body.add_output(), "y", elem_type, {kWidth});

  auto& graph = *model.mutable_graph();
  AddValueInfo(*graph.add_input(), "X", elem_type, {kSteps, kWidth});
  AddValueInfo(*graph.add_input(), "S0", elem_type, {kWidth});
  AddNode(graph, "Mul", {"X", "X"}, {"X2"});
  auto& scan = AddNode(graph, "Scan", {"S0", "X2"}, {"S", "Y"});
  AddIntAttribute(scan, "num_scan_inputs", 1);
  AddGraphAttribute(scan, "body", body);
  AddValueInfo(*graph.add_output(), "S", elem_type, {kWidth});
  AddValueInfo(*graph.add_output(), "Y", elem_type, {kSteps, kWidth});

  return Serialize(model);
}

// A model that runs a Loop for kSteps iterations with the state `s`. Each iteration runs an If whose branches compute
// `s = s * x` or `s = s + x` with an operand `x` from the outer scope. With `sqrt_in_branch`, the else branch computes
// `s = sqrt(s)` instead. The Mul in front of the Loop produces `x` on the GPU.
std::string BuildLoopWithIfModel(int32_t elem_type, bool sqrt_in_branch = false) {
  auto model = MakeModel();

  ONNX_NAMESPACE::GraphProto then_branch;
  then_branch.set_name("then_branch");
  AddNode(then_branch, "Mul", {"s", "X2"}, {"s_then"});
  AddValueInfo(*then_branch.add_output(), "s_then", elem_type, {kWidth});

  ONNX_NAMESPACE::GraphProto else_branch;
  else_branch.set_name("else_branch");
  if (sqrt_in_branch) {
    AddNode(else_branch, "Sqrt", {"s"}, {"s_else"});
  } else {
    AddNode(else_branch, "Add", {"s", "X2"}, {"s_else"});
  }
  AddValueInfo(*else_branch.add_output(), "s_else", elem_type, {kWidth});

  ONNX_NAMESPACE::GraphProto body;
  body.set_name("body");
  AddValueInfo(*body.add_input(), "i", ONNX_NAMESPACE::TensorProto_DataType_INT64, {});
  AddValueInfo(*body.add_input(), "cond_in", ONNX_NAMESPACE::TensorProto_DataType_BOOL, {});
  AddValueInfo(*body.add_input(), "s", elem_type, {kWidth});
  AddNode(body, "Identity", {"cond_in"}, {"cond_out"});
  auto& if_node = AddNode(body, "If", {"multiply"}, {"s_next"});
  AddGraphAttribute(if_node, "then_branch", then_branch);
  AddGraphAttribute(if_node, "else_branch", else_branch);
  AddValueInfo(*body.add_output(), "cond_out", ONNX_NAMESPACE::TensorProto_DataType_BOOL, {});
  AddValueInfo(*body.add_output(), "s_next", elem_type, {kWidth});

  auto& graph = *model.mutable_graph();
  AddValueInfo(*graph.add_input(), "X", elem_type, {kWidth});
  AddValueInfo(*graph.add_input(), "S0", elem_type, {kWidth});
  AddValueInfo(*graph.add_input(), "multiply", ONNX_NAMESPACE::TensorProto_DataType_BOOL, {});
  const int64_t steps = kSteps;
  AddInitializer(graph, "steps", ONNX_NAMESPACE::TensorProto_DataType_INT64, {},
                 std::string(reinterpret_cast<const char*>(&steps), sizeof(steps)));
  AddNode(graph, "Mul", {"X", "X"}, {"X2"});
  auto& loop = AddNode(graph, "Loop", {"steps", "", "S0"}, {"S"});
  AddGraphAttribute(loop, "body", body);
  AddValueInfo(*graph.add_output(), "S", elem_type, {kWidth});
  return Serialize(model);
}

// A model that runs a Scan over X, whose body computes `y` from the slice `x` with the nodes that `build_body` adds.
// `y` has the element type of `x` unless `y_elem_type` is set.
std::string BuildScanModel(int32_t elem_type, const std::vector<int64_t>& x_dims, const std::vector<int64_t>& y_dims,
                           int64_t opset, const std::function<void(ONNX_NAMESPACE::GraphProto&)>& build_body,
                           std::optional<int32_t> y_elem_type = std::nullopt) {
  auto model = MakeModel(opset);

  ONNX_NAMESPACE::GraphProto body;
  body.set_name("body");
  AddValueInfo(*body.add_input(), "x", elem_type, x_dims);
  build_body(body);
  AddValueInfo(*body.add_output(), "y", y_elem_type.value_or(elem_type), y_dims);

  auto with_steps = [](std::vector<int64_t> dims) {
    dims.insert(dims.begin(), kSteps);
    return dims;
  };
  auto& graph = *model.mutable_graph();
  AddValueInfo(*graph.add_input(), "X", elem_type, with_steps(x_dims));
  auto& scan = AddNode(graph, "Scan", {"X"}, {"Y"});
  AddIntAttribute(scan, "num_scan_inputs", 1);
  AddGraphAttribute(scan, "body", body);
  AddValueInfo(*graph.add_output(), "Y", y_elem_type.value_or(elem_type), with_steps(y_dims));
  return Serialize(model);
}

// Adds the op type and EP of each node in `graph` and its nested subgraphs to `placement`.
void CollectPlacement(const Graph& graph, std::vector<std::pair<std::string, std::string>>& placement) {
  for (const auto& node : graph.Nodes()) {
    placement.emplace_back(node.OpType(), node.GetExecutionProviderType());
    for (const auto& subgraph : node.GetSubgraphs()) {
      CollectPlacement(*subgraph, placement);
    }
  }
}

// Loads `model_bytes` with the WebGPU EP and returns the op type and EP of each node in the body of its Loop or Scan,
// including the nodes of nested subgraphs.
std::vector<std::pair<std::string, std::string>> LoadAndGetBodyPlacement(InferenceSessionWrapper& session,
                                                                         const std::string& model_bytes) {
  std::vector<std::pair<std::string, std::string>> placement;
  EXPECT_STATUS_OK(session.RegisterExecutionProvider(DefaultWebGpuExecutionProvider()));
  EXPECT_STATUS_OK(session.Load(model_bytes.data(), static_cast<int>(model_bytes.size())));
  EXPECT_STATUS_OK(session.Initialize());
  for (const auto& node : session.GetGraph().Nodes()) {
    if (node.OpType() != "Loop" && node.OpType() != "Scan") {
      continue;
    }
    EXPECT_EQ(node.GetExecutionProviderType(), kCpuExecutionProvider);
    for (const auto& body : node.GetSubgraphs()) {
      CollectPlacement(*body, placement);
    }
  }
  return placement;
}

// Checks that a Scan body with a single node of type `op_type` is placed on the WebGPU EP.
void ExpectScanBodyOnWebGpu(const std::string& op_type, const std::string& model_bytes) {
  if (DefaultWebGpuExecutionProvider() == nullptr) {
    GTEST_SKIP() << "WebGPU execution provider is not available.";
  }

  SessionOptions so;
  InferenceSessionWrapper session{so, GetEnvironment()};
  const auto placement = LoadAndGetBodyPlacement(session, model_bytes);
  ASSERT_EQ(placement.size(), 1u);
  EXPECT_EQ(placement[0].first, op_type);
  EXPECT_EQ(placement[0].second, kWebGpuExecutionProvider);
}

}  // namespace

// The CPU EP runs Scan, and runs its body once per step. A body on the GPU would copy its state and slice to the GPU
// and its outputs back at every step, so the WebGPU EP leaves the body to the CPU EP.
TEST(WebGpuLoopBodyPlacementTest, ScanBodyRunsOnCpu) {
  if (DefaultWebGpuExecutionProvider() == nullptr) {
    GTEST_SKIP() << "WebGPU execution provider is not available.";
  }

  SessionOptions so;
  InferenceSessionWrapper session{so, GetEnvironment()};
  const auto placement = LoadAndGetBodyPlacement(session, BuildScanModel(ONNX_NAMESPACE::TensorProto_DataType_FLOAT));
  ASSERT_EQ(placement.size(), 2u);
  for (const auto& [op_type, ep] : placement) {
    EXPECT_EQ(ep, kCpuExecutionProvider) << op_type;
  }

  // The Mul in front of the Scan stays on the GPU.
  for (const auto& node : session.GetGraph().Nodes()) {
    if (node.OpType() == "Mul") {
      EXPECT_EQ(node.GetExecutionProviderType(), kWebGpuExecutionProvider);
    }
  }

  auto allocator = TestCPUExecutionProvider()->CreatePreferredAllocators()[0];
  OrtValue x;
  OrtValue s0;
  CreateMLValue<float>(allocator, {kSteps, kWidth}, {1.f, 2.f, 3.f, 4.f, 5.f, 6.f}, &x);
  CreateMLValue<float>(allocator, {kWidth}, {0.f, 1.f}, &s0);
  std::vector<OrtValue> fetches;
  const std::vector<std::string> output_names{"S", "Y"};
  ASSERT_STATUS_OK(session.Run(RunOptions{}, NameMLValMap{{"X", x}, {"S0", s0}}, output_names, &fetches));

  // Rows of X * X: [1, 4], [9, 16], [25, 36]. States: [1, 5], [10, 21], [35, 57].
  const std::vector<float> expected_s{35.f, 57.f};
  const std::vector<float> expected_y{1.f, 25.f, 100.f, 441.f, 1225.f, 3249.f};
  const auto s = fetches[0].Get<Tensor>().DataAsSpan<float>();
  const auto y = fetches[1].Get<Tensor>().DataAsSpan<float>();
  EXPECT_EQ(std::vector<float>(s.begin(), s.end()), expected_s);
  EXPECT_EQ(std::vector<float>(y.begin(), y.end()), expected_y);
}

// The CPU EP has no float16 Sqrt kernel, so this body stays on the WebGPU EP: placement does not depend on what the
// CPU EP might be able to run after inserting casts.
TEST(WebGpuLoopBodyPlacementTest, ScanBodyWithoutCpuKernelsStaysOnWebGpu) {
  if (DefaultWebGpuExecutionProvider() == nullptr) {
    GTEST_SKIP() << "WebGPU execution provider is not available.";
  }

  SessionOptions so;
  InferenceSessionWrapper session{so, GetEnvironment()};
  const auto placement =
      LoadAndGetBodyPlacement(session, BuildScanModel(ONNX_NAMESPACE::TensorProto_DataType_FLOAT16, true));
  ASSERT_EQ(placement.size(), 2u);
  for (const auto& [op_type, ep] : placement) {
    EXPECT_EQ(ep, kWebGpuExecutionProvider) << op_type;
  }
}

// The CPU EP runs Loop too. Its body is left to the CPU EP together with the branches of an If inside it, which the
// WebGPU EP is asked about separately.
TEST(WebGpuLoopBodyPlacementTest, LoopBodyWithNestedIfRunsOnCpu) {
  if (DefaultWebGpuExecutionProvider() == nullptr) {
    GTEST_SKIP() << "WebGPU execution provider is not available.";
  }

  SessionOptions so;
  InferenceSessionWrapper session{so, GetEnvironment()};
  const auto placement =
      LoadAndGetBodyPlacement(session, BuildLoopWithIfModel(ONNX_NAMESPACE::TensorProto_DataType_FLOAT));
  size_t num_branch_nodes = 0;
  for (const auto& [op_type, ep] : placement) {
    EXPECT_EQ(ep, kCpuExecutionProvider) << op_type;
    num_branch_nodes += op_type == "Mul" || op_type == "Add";
  }
  EXPECT_EQ(num_branch_nodes, 2u);

  auto allocator = TestCPUExecutionProvider()->CreatePreferredAllocators()[0];
  OrtValue x;
  OrtValue s0;
  CreateMLValue<float>(allocator, {kWidth}, {1.f, 2.f}, &x);
  CreateMLValue<float>(allocator, {kWidth}, {3.f, 5.f}, &s0);
  for (bool multiply : {true, false}) {
    OrtValue cond;
    CreateMLValue<bool>(allocator, {}, {multiply}, &cond);
    std::vector<OrtValue> fetches;
    const std::vector<std::string> output_names{"S"};
    ASSERT_STATUS_OK(session.Run(RunOptions{}, NameMLValMap{{"X", x}, {"S0", s0}, {"multiply", cond}}, output_names,
                                 &fetches));
    // X * X is [1, 4]. Three steps give S0 * [1, 64] or S0 + [3, 12].
    const std::vector<float> expected = multiply ? std::vector<float>{3.f, 320.f} : std::vector<float>{6.f, 17.f};
    const auto s = fetches[0].Get<Tensor>().DataAsSpan<float>();
    EXPECT_EQ(std::vector<float>(s.begin(), s.end()), expected);
  }
}

// One node in a branch of the nested If that the CPU EP has no kernel for keeps the whole body on the WebGPU EP.
TEST(WebGpuLoopBodyPlacementTest, LoopBodyWithoutCpuKernelInNestedIfStaysOnWebGpu) {
  if (DefaultWebGpuExecutionProvider() == nullptr) {
    GTEST_SKIP() << "WebGPU execution provider is not available.";
  }

  SessionOptions so;
  InferenceSessionWrapper session{so, GetEnvironment()};
  const auto placement =
      LoadAndGetBodyPlacement(session, BuildLoopWithIfModel(ONNX_NAMESPACE::TensorProto_DataType_FLOAT16, true));
  size_t num_branch_nodes = 0;
  for (const auto& [op_type, ep] : placement) {
    if (op_type == "Mul" || op_type == "Sqrt") {
      EXPECT_EQ(ep, kWebGpuExecutionProvider) << op_type;
      ++num_branch_nodes;
    }
  }
  EXPECT_EQ(num_branch_nodes, 2u);
}

// A MatMul can be faster on the GPU even with the copies, so its body stays on the WebGPU EP although the CPU EP has a
// kernel for it.
TEST(WebGpuLoopBodyPlacementTest, ScanBodyWithMatMulStaysOnWebGpu) {
  ExpectScanBodyOnWebGpu("MatMul", BuildScanModel(ONNX_NAMESPACE::TensorProto_DataType_FLOAT, {4, 4}, {4, 4}, 13,
                                                  [](ONNX_NAMESPACE::GraphProto& body) {
                                                    AddNode(body, "MatMul", {"x", "x"}, {"y"});
                                                  }));
}

// The CPU EP's ScatterElements kernel matches this node, but fails when it runs.
TEST(WebGpuLoopBodyPlacementTest, ScanBodyWithScatterElementsStaysOnWebGpu) {
  ExpectScanBodyOnWebGpu(
      "ScatterElements",
      BuildScanModel(ONNX_NAMESPACE::TensorProto_DataType_FLOAT16, {kWidth}, {kWidth}, 18,
                     [](ONNX_NAMESPACE::GraphProto& body) {
                       const std::vector<int64_t> indices{1, 0};
                       AddInitializer(body, "indices", ONNX_NAMESPACE::TensorProto_DataType_INT64, {kWidth},
                                      std::string(reinterpret_cast<const char*>(indices.data()),
                                                  indices.size() * sizeof(int64_t)));
                       auto& scatter = AddNode(body, "ScatterElements", {"x", "indices", "x"}, {"y"});
                       auto* reduction = scatter.add_attribute();
                       reduction->set_name("reduction");
                       reduction->set_type(ONNX_NAMESPACE::AttributeProto_AttributeType_STRING);
                       reduction->set_s("add");
                     }));
}

// The CPU EP's Cast kernel matches this node, but rejects saturate=0 for this target type when it is created.
TEST(WebGpuLoopBodyPlacementTest, ScanBodyWithUnsaturatedCastStaysOnWebGpu) {
  constexpr auto kInt32 = ONNX_NAMESPACE::TensorProto_DataType_INT32;
  ExpectScanBodyOnWebGpu("Cast", BuildScanModel(
                                     ONNX_NAMESPACE::TensorProto_DataType_FLOAT, {kWidth}, {kWidth}, 19,
                                     [](ONNX_NAMESPACE::GraphProto& body) {
                                       auto& cast = AddNode(body, "Cast", {"x"}, {"y"});
                                       AddIntAttribute(cast, "to", kInt32);
                                       AddIntAttribute(cast, "saturate", 0);
                                     },
                                     kInt32));
}

#if !defined(DISABLE_CONTRIB_OPS)
// The CPU EP's MatMulNBits kernel matches this node, but rejects 2-bit weights in blocks of 512 when it is created.
TEST(WebGpuLoopBodyPlacementTest, ScanBodyWithContribOpStaysOnWebGpu) {
  constexpr int64_t kK = 512, kN = 4, kBlobSize = kK * 2 / 8;
  constexpr auto kFloat = ONNX_NAMESPACE::TensorProto_DataType_FLOAT;
  ExpectScanBodyOnWebGpu(
      "MatMulNBits",
      BuildScanModel(kFloat, {1, kK}, {1, kN}, 13, [](ONNX_NAMESPACE::GraphProto& body) {
        auto& matmul = AddNode(body, "MatMulNBits", {"x", "B", "scales"}, {"y"});
        matmul.set_domain(kMSDomain);
        AddIntAttribute(matmul, "K", kK);
        AddIntAttribute(matmul, "N", kN);
        AddIntAttribute(matmul, "bits", 2);
        AddIntAttribute(matmul, "block_size", kK);
        AddInitializer(body, "B", ONNX_NAMESPACE::TensorProto_DataType_UINT8, {kN, 1, kBlobSize},
                       std::string(static_cast<size_t>(kN * kBlobSize), '\x55'));
        AddInitializer(body, "scales", kFloat, {kN, 1},
                       std::string(static_cast<size_t>(kN) * sizeof(float), '\0'));
      }));
}
#endif  // !defined(DISABLE_CONTRIB_OPS)

}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD)
