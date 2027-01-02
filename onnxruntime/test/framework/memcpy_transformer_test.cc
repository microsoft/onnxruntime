// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <iterator>
#include <memory>

#include "core/framework/execution_providers.h"
#include "core/framework/kernel_registry.h"
#include "core/optimizer/transformer_memcpy.h"
#include "core/graph/model.h"
#include "default_providers.h"
#include "gtest/gtest.h"
#include "test/unittest_util/framework_test_utils.h"
#include "test/test_environment.h"
#include "asserts.h"

using namespace ONNX_NAMESPACE;
namespace onnxruntime {
namespace test {

typedef std::vector<onnxruntime::NodeArg*> ArgMap;

void ExpectSame(const onnxruntime::Node& source, const onnxruntime::Node& target, int argnum) {
  // Check that target's argnum-th input comes from the source node (without copy):
  auto* source_output = source.OutputDefs()[0];
  auto* target_input = target.InputDefs()[argnum];
  EXPECT_EQ(source_output, target_input);
}

void ExpectCopy(const onnxruntime::Node& source, const std::string& copy_op, const onnxruntime::Node& target,
                int argnum) {
  // Check that source's output is consumed by a copy_op;
  for (auto it = source.OutputNodesBegin(); it != source.OutputNodesEnd(); ++it) {
    auto& copy_node = *it;
    if (copy_node.OpType() == copy_op) {
      // Check that target's argnum-th input comes from the copy node:
      auto* copy_output = copy_node.OutputDefs()[0];
      auto* target_input = target.InputDefs()[argnum];
      EXPECT_EQ(copy_output, target_input);
      return;
    }
  }
  EXPECT_TRUE(false) << "Copy node expected but not found";
}

void ExpectCopy(const onnxruntime::NodeArg& source_arg, const std::string copy_op,
                const onnxruntime::Node& target, int argnum) {
  auto* target_input = target.InputDefs()[argnum];
  for (auto it = target.InputNodesBegin(); it != target.InputNodesEnd(); ++it) {
    auto& copy_node = *it;
    // Check if target's argnum-th input comes from this node:
    auto* copy_output = copy_node.OutputDefs()[0];
    if (copy_output == target_input) {
      EXPECT_EQ(copy_node.OpType(), copy_op);
      auto* copy_input = copy_node.InputDefs()[0];
      EXPECT_EQ(copy_input, &source_arg);
      return;
    }
  }
  EXPECT_TRUE(false) << "Copy node expected but not found";
}

void ExpectCopy(const onnxruntime::Node& source, const std::string copy_op,
                const onnxruntime::NodeArg& target_arg) {
  // Check that source's output is consumed by a copy_op;
  for (auto it = source.OutputNodesBegin(); it != source.OutputNodesEnd(); ++it) {
    auto& copy_node = *it;
    if (copy_node.OpType() == copy_op) {
      auto* copy_output = copy_node.OutputDefs()[0];
      EXPECT_EQ(copy_output, &target_arg);
      return;
    }
  }
  EXPECT_TRUE(false) << "Copy node expected but not found";
}

namespace {

class MemcpyTestExecutionProvider : public IExecutionProvider {
 public:
  MemcpyTestExecutionProvider()
      : IExecutionProvider("MemcpyTestExecutionProvider",
                           OrtDevice(OrtDevice::GPU, OrtDevice::MemType::DEFAULT, OrtDevice::VendorIds::NONE, 0)) {}
};

// Registers a Ceil kernel for the test GPU provider.
// Copy insertion needs kernel metadata, but does not execute the kernel.
void RegisterTestCeilKernel(KernelRegistryManager& registry_manager, const std::string& provider_type,
                            int since_version) {
  auto kernel_registry = std::make_shared<KernelRegistry>();
  auto kernel_def = KernelDefBuilder()
                        .SetName("Ceil")
                        .SetDomain(kOnnxDomain)
                        .SinceVersion(since_version)
                        .Provider(provider_type)
                        .TypeConstraint("T", DataTypeImpl::GetTensorType<float>())
                        .Build();
  ASSERT_STATUS_OK(kernel_registry->Register(KernelCreateInfo(std::move(kernel_def), nullptr)));
  registry_manager.RegisterKernelRegistry(kernel_registry);
}

}  // namespace

TEST(TransformerTest, MemcpyTransformerRejectsInvalidProviderAssignment) {
  const auto& logger = DefaultLoggingManager().DefaultLogger();
  for (const auto& assignment : {std::string{}, std::string{"MissingExecutionProvider"}}) {
    SCOPED_TRACE(assignment);
    Model model("invalid_provider_assignment", false, logger);
    auto& graph = model.MainGraph();
    TypeProto tensor_type;
    tensor_type.mutable_tensor_type()->set_elem_type(TensorProto_DataType_FLOAT);
    tensor_type.mutable_tensor_type()->mutable_shape()->add_dim()->set_dim_value(4);
    auto& input = graph.GetOrCreateNodeArg("input", &tensor_type);
    auto& intermediate = graph.GetOrCreateNodeArg("intermediate", &tensor_type);
    auto& output = graph.GetOrCreateNodeArg("output", &tensor_type);
    auto& valid_node = graph.AddNode("valid_ceil", "Ceil", "", ArgMap{&input}, ArgMap{&intermediate});
    valid_node.SetExecutionProviderType("MemcpyTestExecutionProvider");
    auto& node = graph.AddNode("unsupported_ceil", "Ceil", "", ArgMap{&intermediate}, ArgMap{&output});
    node.SetExecutionProviderType(assignment);
    ASSERT_STATUS_OK(graph.Resolve());

    MemcpyTestExecutionProvider gpu_provider;
    auto cpu_provider = DefaultCpuExecutionProvider();
    InlinedVector<gsl::not_null<const IExecutionProvider*>> providers;
    providers.emplace_back(&gpu_provider);
    providers.emplace_back(cpu_provider.get());
    KernelRegistryManager registry_manager;
    MemcpyTransformer transformer(std::move(providers), registry_manager);
    bool modified = false;
    const auto status = transformer.Apply(graph, modified, logger);
    EXPECT_EQ(status.Code(), assignment.empty() ? common::StatusCode::NOT_IMPLEMENTED
                                                : common::StatusCode::INVALID_ARGUMENT);
    EXPECT_NE(status.ErrorMessage().find("unsupported_ceil"), std::string::npos);
    EXPECT_FALSE(modified);
    EXPECT_EQ(graph.NumberOfNodes(), 2);
    EXPECT_EQ(valid_node.GetExecutionProviderType(), "MemcpyTestExecutionProvider");
    EXPECT_EQ(valid_node.OutputDefs()[0], &intermediate);
    EXPECT_EQ(node.InputDefs()[0], &intermediate);
    EXPECT_EQ(node.GetExecutionProviderType(), assignment);
  }
}

TEST(TransformerTest, MemcpyTransformerPreservesAssignedCpuNode) {
  const auto& logger = DefaultLoggingManager().DefaultLogger();
  Model model("valid_provider_assignment", false, logger);
  auto& graph = model.MainGraph();
  TypeProto tensor_type;
  tensor_type.mutable_tensor_type()->set_elem_type(TensorProto_DataType_FLOAT);
  tensor_type.mutable_tensor_type()->mutable_shape()->add_dim()->set_dim_value(4);
  auto& input = graph.GetOrCreateNodeArg("input", &tensor_type);
  auto& output = graph.GetOrCreateNodeArg("output", &tensor_type);
  auto& node = graph.AddNode("cpu_ceil", "Ceil", "", ArgMap{&input}, ArgMap{&output});
  node.SetExecutionProviderType(kCpuExecutionProvider);
  ASSERT_STATUS_OK(graph.Resolve());

  MemcpyTestExecutionProvider gpu_provider;
  auto cpu_provider = DefaultCpuExecutionProvider();
  InlinedVector<gsl::not_null<const IExecutionProvider*>> providers;
  providers.emplace_back(&gpu_provider);
  providers.emplace_back(cpu_provider.get());
  KernelRegistryManager registry_manager;
  MemcpyTransformer transformer(std::move(providers), registry_manager);
  bool modified = false;
  ASSERT_STATUS_OK(transformer.Apply(graph, modified, logger));
  EXPECT_FALSE(modified);
  EXPECT_EQ(graph.NumberOfNodes(), 1);
  EXPECT_EQ(node.GetExecutionProviderType(), kCpuExecutionProvider);
}

TEST(TransformerTest, MemcpyTransformerReportsInsertedCopies) {
  const auto& logger = DefaultLoggingManager().DefaultLogger();
  Model model("provider_copy_insertion", false, logger);
  auto& graph = model.MainGraph();
  TypeProto tensor_type;
  tensor_type.mutable_tensor_type()->set_elem_type(TensorProto_DataType_FLOAT);
  tensor_type.mutable_tensor_type()->mutable_shape()->add_dim()->set_dim_value(4);
  auto& input = graph.GetOrCreateNodeArg("input", &tensor_type);
  auto& intermediate = graph.GetOrCreateNodeArg("intermediate", &tensor_type);
  auto& gpu_output = graph.GetOrCreateNodeArg("gpu_output", &tensor_type);
  auto& output = graph.GetOrCreateNodeArg("output", &tensor_type);
  auto& cpu_node = graph.AddNode("cpu_ceil", "Ceil", "", ArgMap{&input}, ArgMap{&intermediate});
  cpu_node.SetExecutionProviderType(kCpuExecutionProvider);
  auto& gpu_node = graph.AddNode("gpu_ceil", "Ceil", "", ArgMap{&intermediate}, ArgMap{&gpu_output});
  MemcpyTestExecutionProvider gpu_provider;
  gpu_node.SetExecutionProviderType(gpu_provider.Type());
  auto& cpu_output_node = graph.AddNode("cpu_output_ceil", "Ceil", "", ArgMap{&gpu_output}, ArgMap{&output});
  cpu_output_node.SetExecutionProviderType(kCpuExecutionProvider);
  ASSERT_STATUS_OK(graph.Resolve());

  auto cpu_provider = DefaultCpuExecutionProvider();
  InlinedVector<gsl::not_null<const IExecutionProvider*>> providers;
  providers.emplace_back(&gpu_provider);
  providers.emplace_back(cpu_provider.get());
  KernelRegistryManager registry_manager;
  RegisterTestCeilKernel(registry_manager, gpu_provider.Type(), gpu_node.SinceVersion());
  MemcpyTransformer transformer(std::move(providers), registry_manager);
  bool modified = false;
  ASSERT_STATUS_OK(transformer.Apply(graph, modified, logger));
  EXPECT_TRUE(modified);
  EXPECT_EQ(graph.NumberOfNodes(), 5);
  ExpectCopy(cpu_node, "MemcpyFromHost", gpu_node, 0);
  ExpectCopy(gpu_node, "MemcpyToHost", cpu_output_node, 0);
  EXPECT_EQ(cpu_node.GetExecutionProviderType(), kCpuExecutionProvider);
  EXPECT_EQ(cpu_output_node.GetExecutionProviderType(), kCpuExecutionProvider);
  EXPECT_EQ(gpu_node.GetExecutionProviderType(), gpu_provider.Type());
}

TEST(TransformerTest, MemcpyTransformerInitializerConsumedOnMultipleDevices) {
  // An initializer is consumed by a CPU node and a GPU node, either in the main graph or in the branches of an If node.
  // A constant initializer is duplicated. One that is also a graph input can be overridden at runtime, so the GPU node
  // must get a copy of the value that the CPU node uses.
  const auto& logger = DefaultLoggingManager().DefaultLogger();
  TypeProto tensor_type;
  tensor_type.mutable_tensor_type()->set_elem_type(TensorProto_DataType_FLOAT);
  tensor_type.mutable_tensor_type()->mutable_shape()->add_dim()->set_dim_value(1);
  TypeProto bool_type;
  bool_type.mutable_tensor_type()->set_elem_type(TensorProto_DataType_BOOL);
  bool_type.mutable_tensor_type()->mutable_shape();

  TensorProto value;
  value.set_name("value");
  value.set_data_type(TensorProto_DataType_FLOAT);
  value.add_dims(1);
  value.add_float_data(1.f);

  MemcpyTestExecutionProvider gpu_provider;
  auto add_nodes = [&](Graph& graph) {
    auto& value_arg = graph.GetOrCreateNodeArg("value", &tensor_type);
    graph.AddNode("cpu_ceil", "Ceil", "", ArgMap{&value_arg},
                  ArgMap{&graph.GetOrCreateNodeArg("cpu_output", &tensor_type)});
    graph.AddNode("gpu_ceil", "Ceil", "", ArgMap{&value_arg},
                  ArgMap{&graph.GetOrCreateNodeArg("gpu_output", &tensor_type)});
  };

  for (const bool in_subgraph : {false, true}) {
    for (const bool overridable : {false, true}) {
      SCOPED_TRACE(::testing::Message() << "in_subgraph=" << in_subgraph << " overridable=" << overridable);
      Model model("shared_initializer", false, logger);
      auto& main_graph = model.MainGraph();
      main_graph.AddInitializedTensor(value);
      std::vector<const NodeArg*> inputs;
      if (overridable) {
        inputs.push_back(&main_graph.GetOrCreateNodeArg("value", &tensor_type));
      }

      Graph* graph = &main_graph;
      if (in_subgraph) {
        Model branch_model("branch", false, logger);
        auto& branch = branch_model.MainGraph();
        branch.AddOuterScopeNodeArg("value");
        add_nodes(branch);
        ASSERT_STATUS_OK(branch.Resolve());

        auto& condition = main_graph.GetOrCreateNodeArg("condition", &bool_type);
        inputs.push_back(&condition);
        auto& if_node = main_graph.AddNode("if", "If", "", ArgMap{&condition},
                                           ArgMap{&main_graph.GetOrCreateNodeArg("if_cpu_output", &tensor_type),
                                                  &main_graph.GetOrCreateNodeArg("if_gpu_output", &tensor_type)});
        if_node.AddAttribute("then_branch", branch.ToGraphProto());
        if_node.AddAttribute("else_branch", branch.ToGraphProto());
        if_node.SetExecutionProviderType(kCpuExecutionProvider);
        for (auto& node : if_node.GetMutableGraphAttribute("else_branch")->Nodes()) {
          node.SetExecutionProviderType(kCpuExecutionProvider);
        }
        graph = if_node.GetMutableGraphAttribute("then_branch");
      } else {
        add_nodes(main_graph);
      }
      main_graph.SetInputs(inputs);

      Node* cpu_node = nullptr;
      Node* gpu_node = nullptr;
      for (auto& node : graph->Nodes()) {
        const bool is_gpu_node = node.Name() == "gpu_ceil";
        node.SetExecutionProviderType(is_gpu_node ? gpu_provider.Type() : kCpuExecutionProvider);
        (is_gpu_node ? gpu_node : cpu_node) = &node;
      }
      ASSERT_STATUS_OK(main_graph.Resolve());

      auto cpu_provider = DefaultCpuExecutionProvider();
      InlinedVector<gsl::not_null<const IExecutionProvider*>> providers;
      providers.emplace_back(&gpu_provider);
      providers.emplace_back(cpu_provider.get());
      KernelRegistryManager registry_manager;
      RegisterTestCeilKernel(registry_manager, gpu_provider.Type(), gpu_node->SinceVersion());
      MemcpyTransformer transformer(std::move(providers), registry_manager);
      bool modified = false;
      ASSERT_STATUS_OK(transformer.Apply(main_graph, modified, logger));
      EXPECT_TRUE(modified);

      EXPECT_EQ(cpu_node->InputDefs()[0]->Name(), "value");
      const auto& gpu_input = gpu_node->InputDefs()[0]->Name();
      EXPECT_NE(gpu_input, "value");
      if (overridable) {
        EXPECT_FALSE(graph->IsInitializedTensor(gpu_input));
        ExpectCopy(*cpu_node->InputDefs()[0], "MemcpyFromHost", *gpu_node, 0);
      } else {
        EXPECT_TRUE(graph->IsInitializedTensor(gpu_input));
      }
    }
  }
}

TEST(TransformerTest, MemcpyTransformerInitializerInGraphInputsIrVersion3) {
  // Before IR version 4 every initializer is also a graph input, but it can't be overridden.
  // It is duplicated like any other constant initializer and doesn't need a copy node.
  const auto& logger = DefaultLoggingManager().DefaultLogger();
  TypeProto tensor_type;
  tensor_type.mutable_tensor_type()->set_elem_type(TensorProto_DataType_FLOAT);
  tensor_type.mutable_tensor_type()->mutable_shape()->add_dim()->set_dim_value(1);

  ModelProto model_proto;
  model_proto.set_ir_version(3);
  auto* opset = model_proto.add_opset_import();
  opset->set_domain(kOnnxDomain);
  opset->set_version(13);
  auto& graph_proto = *model_proto.mutable_graph();
  graph_proto.set_name("ir_version_3");
  auto* input = graph_proto.add_input();
  input->set_name("value");
  *input->mutable_type() = tensor_type;
  auto* value = graph_proto.add_initializer();
  value->set_name("value");
  value->set_data_type(TensorProto_DataType_FLOAT);
  value->add_dims(1);
  value->add_float_data(1.f);
  for (const std::string name : {"cpu", "gpu"}) {
    auto* node = graph_proto.add_node();
    node->set_name(name);
    node->set_op_type("Ceil");
    node->add_input("value");
    node->add_output(name + "_output");
    auto* output = graph_proto.add_output();
    output->set_name(name + "_output");
    *output->mutable_type() = tensor_type;
  }

  std::shared_ptr<Model> model;
  ASSERT_STATUS_OK(Model::Load(std::move(model_proto), model, nullptr, logger));
  auto& graph = model->MainGraph();
  MemcpyTestExecutionProvider gpu_provider;
  Node* gpu_node = nullptr;
  for (auto& node : graph.Nodes()) {
    if (node.Name() == "gpu") {
      node.SetExecutionProviderType(gpu_provider.Type());
      gpu_node = &node;
    } else {
      node.SetExecutionProviderType(kCpuExecutionProvider);
    }
  }
  ASSERT_NE(gpu_node, nullptr);

  auto cpu_provider = DefaultCpuExecutionProvider();
  InlinedVector<gsl::not_null<const IExecutionProvider*>> providers;
  providers.emplace_back(&gpu_provider);
  providers.emplace_back(cpu_provider.get());
  KernelRegistryManager registry_manager;
  RegisterTestCeilKernel(registry_manager, gpu_provider.Type(), gpu_node->SinceVersion());
  MemcpyTransformer transformer(std::move(providers), registry_manager);
  bool modified = false;
  ASSERT_STATUS_OK(transformer.Apply(graph, modified, logger));
  EXPECT_TRUE(modified);

  const auto& gpu_input = gpu_node->InputDefs()[0]->Name();
  EXPECT_NE(gpu_input, "value");
  EXPECT_TRUE(graph.IsInitializedTensor(gpu_input));
  EXPECT_EQ(graph.NumberOfNodes(), 2);
}

#if defined(USE_CUDA) || defined(USE_DML)

static InlinedVector<gsl::not_null<const IExecutionProvider*>> GetNotNullProviderPtrs(
    const ExecutionProviders& providers) {
  InlinedVector<gsl::not_null<const IExecutionProvider*>> not_null_provider_ptrs{};
  for (auto& provider_ptr : providers) {
    not_null_provider_ptrs.emplace_back(provider_ptr.get());
  }
  return not_null_provider_ptrs;
}

#endif

#ifdef USE_DML
TEST(TransformerTest, MemcpyTransformerTestWithDmlProvider) {
  auto dml_provider = DefaultDmlExecutionProvider();
  if (!dml_provider) {
    GTEST_SKIP() << "DirectML execution provider is unavailable.";
  }

  const auto& logger = DefaultLoggingManager().DefaultLogger();
  Model model("dml_copy_insertion", false, logger);
  auto& graph = model.MainGraph();
  TypeProto tensor_type;
  auto& tensor = *tensor_type.mutable_tensor_type();
  tensor.set_elem_type(TensorProto_DataType_FLOAT);
  tensor.mutable_shape()->add_dim()->set_dim_value(2);
  tensor.mutable_shape()->add_dim()->set_dim_value(2);
  auto& input = graph.GetOrCreateNodeArg("input", &tensor_type);
  auto& weights = graph.GetOrCreateNodeArg("weights", &tensor_type);
  auto& intermediate = graph.GetOrCreateNodeArg("intermediate", &tensor_type);
  auto& dml_output = graph.GetOrCreateNodeArg("dml_output", &tensor_type);
  auto& output = graph.GetOrCreateNodeArg("output", &tensor_type);
  auto& cpu_node = graph.AddNode("cpu_matmul", "MatMul", "", ArgMap{&input, &weights}, ArgMap{&intermediate});
  cpu_node.SetExecutionProviderType(kCpuExecutionProvider);
  auto& dml_node = graph.AddNode("dml_matmul", "MatMul", "", ArgMap{&intermediate, &weights}, ArgMap{&dml_output});
  dml_node.SetExecutionProviderType(dml_provider->Type());
  auto& cpu_output_node = graph.AddNode("cpu_clip", "Clip", "", ArgMap{&dml_output}, ArgMap{&output});
  cpu_output_node.SetExecutionProviderType(kCpuExecutionProvider);
  ASSERT_STATUS_OK(graph.Resolve());

  ExecutionProviders providers;
  ASSERT_STATUS_OK(providers.Add(kDmlExecutionProvider, std::move(dml_provider)));
  ASSERT_STATUS_OK(providers.Add(kCpuExecutionProvider, DefaultCpuExecutionProvider()));
  KernelRegistryManager registry_manager;
  ASSERT_STATUS_OK(registry_manager.RegisterKernels(providers));
  MemcpyTransformer transformer(GetNotNullProviderPtrs(providers), registry_manager);
  bool modified = false;
  ASSERT_STATUS_OK(transformer.Apply(graph, modified, logger));
  EXPECT_TRUE(modified);
  ExpectCopy(cpu_node, "MemcpyFromHost", dml_node, 0);
  ExpectCopy(dml_node, "MemcpyToHost", cpu_output_node, 0);
}
#endif

#ifdef USE_CUDA

TEST(TransformerTest, MemcpyTransformerTest) {
  std::unordered_map<std::string, int> domain_to_version;
  domain_to_version[kOnnxDomain] = 7;
  auto model = std::make_shared<onnxruntime::Model>("test", false, ModelMetaData(), PathString(),
                                                    IOnnxRuntimeOpSchemaRegistryList(),
                                                    domain_to_version, std::vector<ONNX_NAMESPACE::FunctionProto>(),
                                                    DefaultLoggingManager().DefaultLogger());
  onnxruntime::Graph& graph = model->MainGraph();

  TypeProto tensor_float_type;
  tensor_float_type.mutable_tensor_type()->set_elem_type(TensorProto_DataType_FLOAT);
  onnxruntime::NodeArg i1_def("I1", &tensor_float_type),
      i2_def("I2", &tensor_float_type),
      i3_def("I3", &tensor_float_type),
      o1_def("O1", &tensor_float_type),
      o2_def("O2", &tensor_float_type),
      o3_def("O3", &tensor_float_type),
      o4_def("O4", &tensor_float_type);

  auto& node1 = graph.AddNode("node1", "MatMul", "cpu operator1", ArgMap{&i1_def, &i2_def}, ArgMap{&o1_def});
  node1.SetExecutionProviderType(onnxruntime::kCpuExecutionProvider);
  auto& node2 = graph.AddNode("node2", "MatMul", "gpu operator1", ArgMap{&o1_def, &i3_def}, ArgMap{&o2_def});
  node2.SetExecutionProviderType(onnxruntime::kCudaExecutionProvider);
  auto& node3 = graph.AddNode("node3", "Clip", "cpu operator2", ArgMap{&o2_def}, ArgMap{&o3_def});
  node3.SetExecutionProviderType(onnxruntime::kCpuExecutionProvider);
  auto& node4 = graph.AddNode("node4", "MatMul", "gpu operator2", ArgMap{&o2_def, &o2_def}, ArgMap{&o4_def});
  node4.SetExecutionProviderType(onnxruntime::kCudaExecutionProvider);

  auto status = graph.Resolve();
  ASSERT_TRUE(status.IsOK()) << status.ErrorMessage();

  KernelRegistryManager kernel_registry_manager;
  ExecutionProviders execution_providers;
  ASSERT_STATUS_OK(execution_providers.Add(onnxruntime::kCudaExecutionProvider, DefaultCudaExecutionProvider()));
  ASSERT_STATUS_OK(execution_providers.Add(onnxruntime::kCpuExecutionProvider,
                                           std::make_unique<CPUExecutionProvider>(CPUExecutionProviderInfo())));
  KernelRegistryManager test_registry_manager;
  ASSERT_STATUS_OK(test_registry_manager.RegisterKernels(execution_providers));

  InlinedVector<gsl::not_null<const IExecutionProvider*>> providers;
  for (auto& provider_ptr : execution_providers) {
    providers.push_back(provider_ptr.get());
  }
  MemcpyTransformer transformer(GetNotNullProviderPtrs(execution_providers), test_registry_manager);

  bool modified = false;
  status = transformer.Apply(graph, modified, DefaultLoggingManager().DefaultLogger());
  EXPECT_TRUE(status.IsOK()) << status.ErrorMessage();
  EXPECT_TRUE(modified);

  // Expect: copy of O1 from cpu to gpu
  ExpectCopy(node1, "MemcpyFromHost", node2, 0);

  // Expect: copy O2 from gpu to cpu
  ExpectCopy(node2, "MemcpyToHost", node3, 0);
  ExpectSame(node2, node4, 0);
  ExpectSame(node2, node4, 1);
}

TEST(TransformerTest, MemcpyTransformerTestCudaFirst) {
  std::unordered_map<std::string, int> domain_to_version;
  domain_to_version[kOnnxDomain] = 7;
  auto model = std::make_shared<onnxruntime::Model>("test", false, ModelMetaData(), PathString(),
                                                    IOnnxRuntimeOpSchemaRegistryList(),
                                                    domain_to_version, std::vector<ONNX_NAMESPACE::FunctionProto>(),
                                                    DefaultLoggingManager().DefaultLogger());
  onnxruntime::Graph& graph = model->MainGraph();

  TypeProto tensor_float_type;
  tensor_float_type.mutable_tensor_type()->set_elem_type(TensorProto_DataType_FLOAT);
  onnxruntime::NodeArg i1_def("I1", &tensor_float_type),
      i2_def("I2", &tensor_float_type),
      i3_def("I3", &tensor_float_type),
      o1_def("O1", &tensor_float_type),
      o2_def("O2", &tensor_float_type),
      o3_def("O3", &tensor_float_type),
      o4_def("O4", &tensor_float_type);

  auto& node1 = graph.AddNode("node1", "MatMul", "gpu operator1", ArgMap{&i1_def, &i2_def}, ArgMap{&o1_def});
  node1.SetExecutionProviderType(onnxruntime::kCudaExecutionProvider);
  auto& node2 = graph.AddNode("node2", "MatMul", "cpu operator1", ArgMap{&o1_def, &i3_def}, ArgMap{&o2_def});
  node2.SetExecutionProviderType(onnxruntime::kCpuExecutionProvider);
  auto& node3 = graph.AddNode("node3", "Abs", "gpu operator2", ArgMap{&o2_def}, ArgMap{&o3_def});
  node3.SetExecutionProviderType(onnxruntime::kCudaExecutionProvider);
  auto& node4 = graph.AddNode("node4", "MatMul", "cpu operator2", ArgMap{&o2_def, &o2_def}, ArgMap{&o4_def});
  node4.SetExecutionProviderType(onnxruntime::kCpuExecutionProvider);

  auto status = graph.Resolve();
  ASSERT_TRUE(status.IsOK()) << status.ErrorMessage();

  KernelRegistryManager kernel_registry_manager;
  ExecutionProviders execution_providers;
  ASSERT_STATUS_OK(execution_providers.Add(onnxruntime::kCudaExecutionProvider, DefaultCudaExecutionProvider()));
  ASSERT_STATUS_OK(execution_providers.Add(onnxruntime::kCpuExecutionProvider,
                                           std::make_unique<CPUExecutionProvider>(CPUExecutionProviderInfo())));
  KernelRegistryManager test_registry_manager;
  ASSERT_STATUS_OK(test_registry_manager.RegisterKernels(execution_providers));

  MemcpyTransformer transformer(GetNotNullProviderPtrs(execution_providers), test_registry_manager);

  bool modified = false;
  status = transformer.Apply(graph, modified, DefaultLoggingManager().DefaultLogger());
  EXPECT_TRUE(status.IsOK()) << status.ErrorMessage();
  EXPECT_TRUE(modified);

  // Expect: copy of O1 from gpu to cpu
  ExpectCopy(node1, "MemcpyToHost", node2, 0);

  // Expect: copy O2 from cpu to gpu
  ExpectCopy(node2, "MemcpyFromHost", node3, 0);
  ExpectSame(node2, node4, 0);
  ExpectSame(node2, node4, 1);
}
TEST(TransformerTest, TestInitializerDuplicationInSubgraph) {
  // In this test, we are going to create a subgraph consuming an implicit input
  // which is an initializer in the outer scope, and this implicit input to the subgraph
  // is consumed by nodes on multiple devices.

  // Since, the outer scope initializer is consumed on different devices in the subgraph,
  // a copy of the initializer is made in the subgraph to be provided to the provider  (CUDA) node.
  // No explicit copy nodes are inserted in this scenario and hence we do not check for copy nodes.
  // Instead, we do check if the transformer modified the graph while processing the parent initializer
  // in the subgraph.
  TensorProto value_tensor;
  value_tensor.add_dims(1);
  value_tensor.add_float_data(1.f);
  value_tensor.set_data_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT);

  TypeProto tensor_float_type;
  tensor_float_type.mutable_tensor_type()->set_elem_type(TensorProto_DataType_FLOAT);

  TypeProto tensor_bool_type;
  tensor_bool_type.mutable_tensor_type()->set_elem_type(TensorProto_DataType_BOOL);

  onnxruntime::NodeArg i1_def("I1", &tensor_bool_type),
      o1_def("O1", &tensor_float_type),
      o2_def("O2", &tensor_float_type);

  // main graph
  // this will only contain one 'If' node
  std::unordered_map<std::string, int> domain_to_version;
  domain_to_version[kOnnxDomain] = 7;
  auto model = std::make_shared<onnxruntime::Model>("test",
                                                    false,
                                                    ModelMetaData(),
                                                    PathString(),
                                                    IOnnxRuntimeOpSchemaRegistryList(),
                                                    domain_to_version, std::vector<ONNX_NAMESPACE::FunctionProto>(),
                                                    DefaultLoggingManager().DefaultLogger());
  onnxruntime::Graph& graph = model->MainGraph();

  TensorProto parent_constant(value_tensor);
  parent_constant.set_name("parent_constant");
  graph.AddInitializedTensor(parent_constant);

  // subgraph
  // this will contain 2 'Add' nodes - one on CPU and one of GPU
  // one of the inputs to the 'Add' nodes is an implicit input to the subgraph
  // which is an initializer in the main graph
  std::unordered_map<std::string, int> subgraph_domain_to_version;
  subgraph_domain_to_version[kOnnxDomain] = 7;
  auto sub_model = std::make_shared<onnxruntime::Model>("test_subgraph",
                                                        false,
                                                        ModelMetaData(),
                                                        PathString(),
                                                        IOnnxRuntimeOpSchemaRegistryList(),
                                                        subgraph_domain_to_version, std::vector<ONNX_NAMESPACE::FunctionProto>(),
                                                        DefaultLoggingManager().DefaultLogger());
  onnxruntime::Graph& subgraph = sub_model->MainGraph();

  TensorProto local_constant(value_tensor);
  local_constant.set_name("local_constant");
  subgraph.AddInitializedTensor(local_constant);

  subgraph.AddOuterScopeNodeArg("parent_constant");
  subgraph.AddNode("node1", "Add", "operator1",
                   ArgMap{&subgraph.GetOrCreateNodeArg("local_constant", &tensor_float_type),
                          &graph.GetOrCreateNodeArg("parent_constant", &tensor_float_type)},
                   ArgMap{&o1_def});

  subgraph.AddNode("node2", "Add", "operator2",
                   ArgMap{&subgraph.GetOrCreateNodeArg("local_constant", &tensor_float_type),
                          &graph.GetOrCreateNodeArg("parent_constant", &tensor_float_type)},
                   ArgMap{&o2_def});

  ASSERT_STATUS_OK(subgraph.Resolve());

  // main graph continued
  // create the 'If' node
  auto& if_node = graph.AddNode("node3", "If", "cpu operator2", ArgMap{&i1_def}, ArgMap{&o1_def, &o2_def});
  if_node.AddAttribute("then_branch", subgraph.ToGraphProto());
  if_node.AddAttribute("else_branch", subgraph.ToGraphProto());

  if_node.SetExecutionProviderType(onnxruntime::kCpuExecutionProvider);

  onnxruntime::Graph* subgraph_1 = if_node.GetMutableGraphAttribute("then_branch");
  for (auto& node : subgraph_1->Nodes()) {
    if (node.Name() == "node2") {
      // only this node is on GPU
      node.SetExecutionProviderType(onnxruntime::kCudaExecutionProvider);
    } else {
      node.SetExecutionProviderType(onnxruntime::kCpuExecutionProvider);
    }
  }

  onnxruntime::Graph* subgraph_2 = if_node.GetMutableGraphAttribute("else_branch");
  for (auto& node : subgraph_2->Nodes()) {
    node.SetExecutionProviderType(onnxruntime::kCpuExecutionProvider);
  }

  ASSERT_STATUS_OK(graph.Resolve());

  KernelRegistryManager kernel_registry_manager;
  ExecutionProviders execution_providers;
  ASSERT_STATUS_OK(execution_providers.Add(onnxruntime::kCudaExecutionProvider, DefaultCudaExecutionProvider()));
  ASSERT_STATUS_OK(execution_providers.Add(onnxruntime::kCpuExecutionProvider,
                                           std::make_unique<CPUExecutionProvider>(CPUExecutionProviderInfo())));
  KernelRegistryManager test_registry_manager;
  ASSERT_STATUS_OK(test_registry_manager.RegisterKernels(execution_providers));

  MemcpyTransformer transformer(GetNotNullProviderPtrs(execution_providers), test_registry_manager);

  bool modified = false;
  ASSERT_STATUS_OK(transformer.Apply(graph, modified, DefaultLoggingManager().DefaultLogger()));
  EXPECT_TRUE(modified);
}

TEST(TransformerTest, MemcpyTransformerTestGraphInputConsumedOnMultipleDevices) {
  // In this test, a graph input is consumed by 2 nodes partitioned to different devices.
  // We expect a copy node to get inserted to the provider (CUDA) node while consuming
  // the graph input.
  std::unordered_map<std::string, int> domain_to_version;
  domain_to_version[kOnnxDomain] = 7;
  auto model = std::make_shared<onnxruntime::Model>("test", false, ModelMetaData(), PathString(),
                                                    IOnnxRuntimeOpSchemaRegistryList(),
                                                    domain_to_version, std::vector<ONNX_NAMESPACE::FunctionProto>(),
                                                    DefaultLoggingManager().DefaultLogger());
  onnxruntime::Graph& graph = model->MainGraph();

  TypeProto tensor_float_type;
  tensor_float_type.mutable_tensor_type()->set_elem_type(TensorProto_DataType_FLOAT);
  onnxruntime::NodeArg i1_def("I1", &tensor_float_type),
      o1_def("O1", &tensor_float_type),
      o2_def("O2", &tensor_float_type);

  // I1 is a graph input that is consumed by 2 MatMul nodes on different devices
  auto& node1 = graph.AddNode("node1", "MatMul", "cpu operator1", ArgMap{&i1_def, &i1_def}, ArgMap{&o1_def});
  node1.SetExecutionProviderType(onnxruntime::kCpuExecutionProvider);
  auto& node2 = graph.AddNode("node2", "MatMul", "gpu operator1", ArgMap{&i1_def, &i1_def}, ArgMap{&o2_def});
  node2.SetExecutionProviderType(onnxruntime::kCudaExecutionProvider);

  auto status = graph.Resolve();
  ASSERT_TRUE(status.IsOK()) << status.ErrorMessage();

  KernelRegistryManager kernel_registry_manager;
  ExecutionProviders execution_providers;
  ASSERT_STATUS_OK(execution_providers.Add(onnxruntime::kCudaExecutionProvider, DefaultCudaExecutionProvider()));
  ASSERT_STATUS_OK(execution_providers.Add(onnxruntime::kCpuExecutionProvider,
                                           std::make_unique<CPUExecutionProvider>(CPUExecutionProviderInfo())));
  KernelRegistryManager test_registry_manager;
  ASSERT_STATUS_OK(test_registry_manager.RegisterKernels(execution_providers));

  MemcpyTransformer transformer(GetNotNullProviderPtrs(execution_providers), test_registry_manager);

  bool modified = false;
  status = transformer.Apply(graph, modified, DefaultLoggingManager().DefaultLogger());
  EXPECT_TRUE(status.IsOK()) << status.ErrorMessage();
  EXPECT_TRUE(modified);

  auto op_count_map = CountOpsInGraph(graph);
  ASSERT_TRUE(op_count_map["MemcpyFromHost"] == 1);
}

TEST(TransformerTest, MemcpyTransformerTestImplicitInputConsumedOnMultipleDevices) {
  // In this test, an implicit input (consumed by If subgraphs)
  // is consumed by 2 nodes partitioned to different devices.
  // We expect a copy node to get inserted to the provider (CUDA) node while consuming
  // the implicit input.
  std::unordered_map<std::string, int> domain_to_version;
  domain_to_version[kOnnxDomain] = 7;
  auto model = std::make_shared<onnxruntime::Model>("test", false, ModelMetaData(), PathString(),
                                                    IOnnxRuntimeOpSchemaRegistryList(),
                                                    domain_to_version, std::vector<ONNX_NAMESPACE::FunctionProto>(),
                                                    DefaultLoggingManager().DefaultLogger());
  onnxruntime::Graph& graph = model->MainGraph();

  std::unordered_map<std::string, int> subgraph_domain_to_version;
  subgraph_domain_to_version[kOnnxDomain] = 7;
  auto sub_model = std::make_shared<onnxruntime::Model>("test_subgraph",
                                                        false,
                                                        ModelMetaData(),
                                                        PathString(),
                                                        IOnnxRuntimeOpSchemaRegistryList(),
                                                        subgraph_domain_to_version, std::vector<ONNX_NAMESPACE::FunctionProto>(),
                                                        DefaultLoggingManager().DefaultLogger());
  onnxruntime::Graph& subgraph = sub_model->MainGraph();

  TypeProto tensor_float_type;
  tensor_float_type.mutable_tensor_type()->set_elem_type(TensorProto_DataType_FLOAT);

  TypeProto tensor_bool_type;
  tensor_bool_type.mutable_tensor_type()->set_elem_type(TensorProto_DataType_BOOL);

  onnxruntime::NodeArg i1_def("I1", &tensor_bool_type),
      i2_def("I2", &tensor_float_type),
      o1_def("O1", &tensor_float_type),
      o2_def("O2", &tensor_float_type);

  // I1 is a subgraph input that is consumed by 2 MatMul nodes on different devices
  auto& implicit_input_arg = graph.GetOrCreateNodeArg("I2", &tensor_float_type);
  subgraph.AddNode("node1", "MatMul", "cpu operator1", ArgMap{&implicit_input_arg, &implicit_input_arg}, ArgMap{&o1_def});
  subgraph.AddNode("node2", "MatMul", "gpu operator1", ArgMap{&implicit_input_arg, &implicit_input_arg}, ArgMap{&o2_def});

  subgraph.AddOuterScopeNodeArg("I2");

  auto status = subgraph.Resolve();
  ASSERT_TRUE(status.IsOK()) << status.ErrorMessage();

  // Main graph continued
  TensorProto init;
  init.add_dims(1);
  init.add_int32_data(1);
  init.set_data_type(ONNX_NAMESPACE::TensorProto_DataType_BOOL);
  init.set_name("I1");
  graph.AddInitializedTensor(init);

  auto& if_node = graph.AddNode("node3", "If", "gpu operator", ArgMap{&i1_def}, ArgMap{&o1_def, &o2_def});

  if_node.AddAttribute("then_branch", subgraph.ToGraphProto());
  if_node.AddAttribute("else_branch", subgraph.ToGraphProto());

  if_node.SetExecutionProviderType(onnxruntime::kCpuExecutionProvider);

  graph.SetInputs({&i1_def, &i2_def});

  onnxruntime::Graph* subgraph_1 = if_node.GetMutableGraphAttribute("then_branch");
  for (auto& node : subgraph_1->Nodes()) {
    if (node.Name() == "node2") {
      // only this node is on GPU
      node.SetExecutionProviderType(onnxruntime::kCudaExecutionProvider);
    } else {
      node.SetExecutionProviderType(onnxruntime::kCpuExecutionProvider);
    }
  }

  onnxruntime::Graph* subgraph_2 = if_node.GetMutableGraphAttribute("else_branch");
  for (auto& node : subgraph_2->Nodes()) {
    if (node.Name() == "node2") {
      // only this node is on GPU
      node.SetExecutionProviderType(onnxruntime::kCudaExecutionProvider);
    } else {
      node.SetExecutionProviderType(onnxruntime::kCpuExecutionProvider);
    }
  }

  status = graph.Resolve();
  ASSERT_TRUE(status.IsOK()) << status.ErrorMessage();

  KernelRegistryManager kernel_registry_manager;
  ExecutionProviders execution_providers;
  ASSERT_STATUS_OK(execution_providers.Add(onnxruntime::kCudaExecutionProvider, DefaultCudaExecutionProvider()));
  ASSERT_STATUS_OK(execution_providers.Add(onnxruntime::kCpuExecutionProvider,
                                           std::make_unique<CPUExecutionProvider>(CPUExecutionProviderInfo())));
  KernelRegistryManager test_registry_manager;
  ASSERT_STATUS_OK(test_registry_manager.RegisterKernels(execution_providers));

  MemcpyTransformer transformer(GetNotNullProviderPtrs(execution_providers), test_registry_manager);

  bool modified = false;
  status = transformer.Apply(graph, modified, DefaultLoggingManager().DefaultLogger());
  EXPECT_TRUE(status.IsOK()) << status.ErrorMessage();
  EXPECT_TRUE(modified);

  // We expect to see copy nodes inserted in each of the subgraphs
  // because an implicit input is consumed both by provider (CUDA) and
  // non-provider (CPU) nodes.
  auto op_count_map = CountOpsInGraph(*subgraph_1);
  ASSERT_TRUE(op_count_map["MemcpyFromHost"] == 1);

  op_count_map = CountOpsInGraph(*subgraph_2);
  ASSERT_TRUE(op_count_map["MemcpyFromHost"] == 1);
}

#endif

}  // namespace test
}  // namespace onnxruntime
