// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "core/framework/fallback_cpu_capability.h"

#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "gtest/gtest.h"

#include "core/framework/op_kernel.h"
#include "core/graph/model.h"
#include "test/test_environment.h"
#include "test/util/include/asserts.h"

namespace onnxruntime {
namespace test {
namespace {

constexpr const char* kTestEpType = "TestFallbackEp";

class TestKernelLookup : public IExecutionProvider::IKernelLookup {
 public:
  void Add(const std::string& op_type, std::unique_ptr<KernelDef> kernel_def) {
    kernels_.emplace(op_type, KernelCreateInfo(std::move(kernel_def), nullptr));
  }

  const KernelCreateInfo* LookUpKernel(const Node& node) const override {
    auto it = kernels_.find(node.OpType());
    return it != kernels_.end() ? &it->second : nullptr;
  }

 private:
  std::unordered_map<std::string, KernelCreateInfo> kernels_;
};

// data --> Shape --> shape (CPU output) --> Reshape --> reshaped
//   \                                          ^
//    \_________________________________________/
//
// Reshape consumes a CPU tensor produced by Shape, which makes it a fallback candidate,
// and it also consumes `data` directly. Whether it is preferred on CPU therefore depends
// solely on the element type of `data`.
struct ShapeSubgraph {
  std::shared_ptr<Model> model;
  NodeIndex reshape_node{};
};

void BuildShapeSubgraph(int32_t elem_type, ShapeSubgraph& subgraph) {
  const std::unordered_map<std::string, int> domain_to_version{{kOnnxDomain, 23}};
  auto model = std::make_shared<Model>("fallback_cpu_capability_test", false, ModelMetaData(), PathString(),
                                       IOnnxRuntimeOpSchemaRegistryList(), domain_to_version,
                                       std::vector<ONNX_NAMESPACE::FunctionProto>(),
                                       DefaultLoggingManager().DefaultLogger());
  Graph& graph = model->MainGraph();

  ONNX_NAMESPACE::TypeProto data_type;
  data_type.mutable_tensor_type()->set_elem_type(elem_type);
  data_type.mutable_tensor_type()->mutable_shape()->add_dim()->set_dim_value(4);

  auto& data = graph.GetOrCreateNodeArg("data", &data_type);
  auto& shape = graph.GetOrCreateNodeArg("shape", nullptr);
  auto& reshaped = graph.GetOrCreateNodeArg("reshaped", nullptr);

  graph.AddNode("shape_node", "Shape", "", {&data}, {&shape});
  auto& reshape_node = graph.AddNode("reshape_node", "Reshape", "", {&data, &shape}, {&reshaped});
  ASSERT_STATUS_OK(graph.Resolve());

  subgraph.reshape_node = reshape_node.Index();
  subgraph.model = std::move(model);
}

std::unordered_set<NodeIndex> GetCpuPreferredNodesFor(const ShapeSubgraph& subgraph) {
  const GraphViewer graph_viewer(subgraph.model->MainGraph());

  TestKernelLookup kernel_lookup;
  kernel_lookup.Add("Shape", KernelDefBuilder()
                                 .SetName("Shape")
                                 .Provider(kTestEpType)
                                 .SinceVersion(1)
                                 .OutputMemoryType(OrtMemTypeCPUOutput, 0)
                                 .Build());
  kernel_lookup.Add("Reshape",
                    KernelDefBuilder().SetName("Reshape").Provider(kTestEpType).SinceVersion(1).Build());

  const auto& tentative_nodes = graph_viewer.GetNodesInTopologicalOrder();

  return GetCpuPreferredNodes(graph_viewer, kernel_lookup, tentative_nodes,
                              DefaultLoggingManager().DefaultLogger());
}

}  // namespace

TEST(FallbackCpuCapabilityTest, FullPrecisionInputIsPreferredOnCpu) {
  ShapeSubgraph subgraph;
  ASSERT_NO_FATAL_FAILURE(BuildShapeSubgraph(ONNX_NAMESPACE::TensorProto_DataType_FLOAT, subgraph));

  EXPECT_EQ(GetCpuPreferredNodesFor(subgraph).count(subgraph.reshape_node), 1u);
}

TEST(FallbackCpuCapabilityTest, ReducedPrecisionInputIsNotPreferredOnCpu) {
  constexpr int32_t kReducedPrecisionElemTypes[] = {
      ONNX_NAMESPACE::TensorProto_DataType_FLOAT16,
      ONNX_NAMESPACE::TensorProto_DataType_BFLOAT16,
      ONNX_NAMESPACE::TensorProto_DataType_FLOAT8E4M3FN,
      ONNX_NAMESPACE::TensorProto_DataType_FLOAT8E4M3FNUZ,
      ONNX_NAMESPACE::TensorProto_DataType_FLOAT8E5M2,
      ONNX_NAMESPACE::TensorProto_DataType_FLOAT8E5M2FNUZ,
      ONNX_NAMESPACE::TensorProto_DataType_FLOAT4E2M1,
  };

  for (const int32_t elem_type : kReducedPrecisionElemTypes) {
    SCOPED_TRACE("elem_type=" + std::to_string(elem_type));

    ShapeSubgraph subgraph;
    ASSERT_NO_FATAL_FAILURE(BuildShapeSubgraph(elem_type, subgraph));

    EXPECT_EQ(GetCpuPreferredNodesFor(subgraph).count(subgraph.reshape_node), 0u);
  }
}

TEST(FallbackCpuCapabilityTest, CpuInputIntegerChainFromCpuFallbackAndGraphInputStaysOnCpu) {
  const std::unordered_map<std::string, int> domain_to_version{{kOnnxDomain, 23}};
  auto build_chain = [&](bool cast_in_tentative, bool tag_consumer_pass2) {
    auto model = std::make_shared<Model>("cpu_input_chain_test", false, ModelMetaData(), PathString(),
                                         IOnnxRuntimeOpSchemaRegistryList(), domain_to_version,
                                         std::vector<ONNX_NAMESPACE::FunctionProto>(),
                                         DefaultLoggingManager().DefaultLogger());
    Graph& graph = model->MainGraph();

    ONNX_NAMESPACE::TypeProto mask_type;
    mask_type.mutable_tensor_type()->set_elem_type(ONNX_NAMESPACE::TensorProto_DataType_INT64);
    mask_type.mutable_tensor_type()->mutable_shape()->add_dim()->set_dim_value(1);
    mask_type.mutable_tensor_type()->mutable_shape()->add_dim()->set_dim_value(16);

    ONNX_NAMESPACE::TypeProto i32_1d_type;
    i32_1d_type.mutable_tensor_type()->set_elem_type(ONNX_NAMESPACE::TensorProto_DataType_INT32);
    i32_1d_type.mutable_tensor_type()->mutable_shape()->add_dim()->set_dim_value(1);

    ONNX_NAMESPACE::TypeProto f32_type;
    f32_type.mutable_tensor_type()->set_elem_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT);
    f32_type.mutable_tensor_type()->mutable_shape()->add_dim()->set_dim_value(4);

    auto& mask = graph.GetOrCreateNodeArg("attention_mask", &mask_type);
    auto& data = graph.GetOrCreateNodeArg("data", &f32_type);
    auto& cast_out = graph.GetOrCreateNodeArg("cast_out", nullptr);
    auto& sum_out = graph.GetOrCreateNodeArg("sum_out", nullptr);
    auto& max_out = graph.GetOrCreateNodeArg("max_out", &i32_1d_type);
    auto& final_out = graph.GetOrCreateNodeArg("final_out", nullptr);

    ONNX_NAMESPACE::TensorProto axes_proto;
    axes_proto.set_name("axes");
    axes_proto.set_data_type(ONNX_NAMESPACE::TensorProto_DataType_INT64);
    axes_proto.add_dims(1);
    axes_proto.add_int64_data(1);
    graph.AddInitializedTensor(axes_proto);
    auto& axes = graph.GetOrCreateNodeArg("axes", nullptr);

    ONNX_NAMESPACE::TensorProto starts_proto;
    starts_proto.set_name("starts");
    starts_proto.set_data_type(ONNX_NAMESPACE::TensorProto_DataType_INT32);
    starts_proto.add_dims(1);
    starts_proto.add_int32_data(0);
    graph.AddInitializedTensor(starts_proto);
    auto& starts = graph.GetOrCreateNodeArg("starts", nullptr);

    auto& cast_node = graph.AddNode("cast_node", "Cast", "", {&mask}, {&cast_out});
    cast_node.AddAttribute("to", static_cast<int64_t>(ONNX_NAMESPACE::TensorProto_DataType_INT32));
    auto& sum_node = graph.AddNode("sum_node", "ReduceSum", "", {&cast_out, &axes}, {&sum_out});
    sum_node.AddAttribute("keepdims", static_cast<int64_t>(0));
    auto& max_node = graph.AddNode("max_node", "ReduceMax", "", {&sum_out}, {&max_out});
    max_node.AddAttribute("keepdims", static_cast<int64_t>(1));
    auto& consumer_node = graph.AddNode("consumer_node", "Slice", "", {&data, &starts, &max_out}, {&final_out});
    ASSERT_STATUS_OK(graph.Resolve());

    if (tag_consumer_pass2) {
      consumer_node.SetExecutionProviderType(kTestEpType);
    }

    TestKernelLookup kernel_lookup;
    if (cast_in_tentative) {
      kernel_lookup.Add("Cast", KernelDefBuilder().SetName("Cast").Provider(kTestEpType).SinceVersion(1).Build());
    }
    kernel_lookup.Add("ReduceSum",
                      KernelDefBuilder().SetName("ReduceSum").Provider(kTestEpType).SinceVersion(1).Build());
    kernel_lookup.Add("ReduceMax",
                      KernelDefBuilder().SetName("ReduceMax").Provider(kTestEpType).SinceVersion(1).Build());
    kernel_lookup.Add("Slice", KernelDefBuilder()
                                   .SetName("Slice")
                                   .Provider(kTestEpType)
                                   .SinceVersion(1)
                                   .InputMemoryType(OrtMemTypeCPUInput, 1)
                                   .InputMemoryType(OrtMemTypeCPUInput, 2)
                                   .Build());

    std::vector<NodeIndex> tentative;
    if (cast_in_tentative) {
      tentative.push_back(cast_node.Index());
    }
    tentative.push_back(sum_node.Index());
    tentative.push_back(max_node.Index());
    if (!tag_consumer_pass2) {
      tentative.push_back(consumer_node.Index());
    }

    const GraphViewer viewer(graph);
    auto cpu_nodes = GetCpuPreferredNodes(viewer, kernel_lookup, tentative, DefaultLoggingManager().DefaultLogger());
    EXPECT_EQ(cpu_nodes.count(sum_node.Index()), 1u);
    EXPECT_EQ(cpu_nodes.count(max_node.Index()), 1u);
    EXPECT_EQ(cpu_nodes.count(consumer_node.Index()), 0u);
    EXPECT_EQ(cpu_nodes.count(cast_node.Index()), cast_in_tentative ? 1u : 0u);
  };

  // Case 1: Cast falls back to CPU (e.g. WebGPU enableInt64=0), both Pass-1 and Pass-2.
  ASSERT_NO_FATAL_FAILURE(build_chain(/*cast_in_tentative=*/false, /*tag_consumer_pass2=*/false));
  ASSERT_NO_FATAL_FAILURE(build_chain(/*cast_in_tentative=*/false, /*tag_consumer_pass2=*/true));
  // Case 2: Cast is GPU-capable (e.g. WebGPU enableInt64=1 / CUDA), both Pass-1 and Pass-2.
  ASSERT_NO_FATAL_FAILURE(build_chain(/*cast_in_tentative=*/true, /*tag_consumer_pass2=*/false));
  ASSERT_NO_FATAL_FAILURE(build_chain(/*cast_in_tentative=*/true, /*tag_consumer_pass2=*/true));
}

TEST(FallbackCpuCapabilityTest, CpuInputBackwardWalkDoesNotPullFloatBranchToCpu) {
  const std::unordered_map<std::string, int> domain_to_version{{kOnnxDomain, 23}};
  auto model = std::make_shared<Model>("float_branch_guard_test", false, ModelMetaData(), PathString(),
                                       IOnnxRuntimeOpSchemaRegistryList(), domain_to_version,
                                       std::vector<ONNX_NAMESPACE::FunctionProto>(),
                                       DefaultLoggingManager().DefaultLogger());
  Graph& graph = model->MainGraph();

  ONNX_NAMESPACE::TypeProto f32_type;
  f32_type.mutable_tensor_type()->set_elem_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT);
  f32_type.mutable_tensor_type()->mutable_shape()->add_dim()->set_dim_value(1024);

  auto& img = graph.GetOrCreateNodeArg("img", &f32_type);
  auto& cpu_f32 = graph.GetOrCreateNodeArg("cpu_f32", &f32_type);
  auto& relu_out = graph.GetOrCreateNodeArg("relu_out", &f32_type);
  auto& shape_out = graph.GetOrCreateNodeArg("shape_out", nullptr);
  auto& reshaped = graph.GetOrCreateNodeArg("reshaped", &f32_type);

  // cpu_preproc is not in tentative_nodes (falls back to CPU) and outputs a large FP32 tensor
  // consumed by both Relu (heavy GPU branch) and Shape -> Reshape (CPUInput).
  graph.AddNode("cpu_preproc", "Identity", "", {&img}, {&cpu_f32});
  auto& relu_node = graph.AddNode("relu_node", "Relu", "", {&cpu_f32}, {&relu_out});
  auto& shape_node = graph.AddNode("shape_node", "Shape", "", {&cpu_f32}, {&shape_out});
  auto& reshape_node = graph.AddNode("reshape_node", "Reshape", "", {&relu_out, &shape_out}, {&reshaped});
  ASSERT_STATUS_OK(graph.Resolve());

  TestKernelLookup kernel_lookup;
  kernel_lookup.Add("Relu", KernelDefBuilder().SetName("Relu").Provider(kTestEpType).SinceVersion(1).Build());
  kernel_lookup.Add("Shape", KernelDefBuilder()
                                 .SetName("Shape")
                                 .Provider(kTestEpType)
                                 .SinceVersion(1)
                                 .OutputMemoryType(OrtMemTypeCPUOutput, 0)
                                 .Build());
  kernel_lookup.Add("Reshape", KernelDefBuilder()
                                   .SetName("Reshape")
                                   .Provider(kTestEpType)
                                   .SinceVersion(1)
                                   .InputMemoryType(OrtMemTypeCPUInput, 1)
                                   .Build());

  const std::vector<NodeIndex> tentative{relu_node.Index(), shape_node.Index(), reshape_node.Index()};
  const GraphViewer viewer(graph);
  auto cpu_nodes = GetCpuPreferredNodes(viewer, kernel_lookup, tentative, DefaultLoggingManager().DefaultLogger());

  // The FP32 Relu branch must stay on GPU and never be pulled to CPU via Shape's CPUInput consumer.
  EXPECT_EQ(cpu_nodes.count(relu_node.Index()), 0u);
  EXPECT_EQ(cpu_nodes.count(reshape_node.Index()), 0u);
}

}  // namespace test
}  // namespace onnxruntime
