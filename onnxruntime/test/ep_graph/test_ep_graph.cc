// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <array>
#include <filesystem>
#include <fstream>
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <gsl/gsl>
#include <iterator>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <vector>
#include <fstream>

#include "core/common/common.h"
#include "core/common/inlined_containers.h"
#include "core/framework/tensorprotoutils.h"
#include "core/framework/tensor_type_and_shape.h"
#include "core/framework/onnxruntime_typeinfo.h"
#include "core/session/onnxruntime_cxx_api.h"
#include "core/graph/ep_api_types.h"
#include "core/graph/model_editor_api_types.h"
#include "core/optimizer/constant_folding.h"
#include "core/providers/cpu/cpu_execution_provider.h"
#include "core/graph/graph_proto_serializer.h"

#define ORT_EP_UTILS_ORT_GRAPH_TO_PROTO_IMPL
#include "core/providers/utils/ort_graph_to_proto.h"

#include "test/ep_graph/test_ep_graph_utils.h"
#include "test/util/include/api_asserts.h"
#include "test/util/include/asserts.h"
#include "test/util/include/temp_dir.h"
#include "test/util/include/test_environment.h"

// defined in unittest_main/test_main.cc
extern std::unique_ptr<Ort::Env> ort_env;

namespace onnxruntime {
namespace test {

// forward-declaration for utility that uses public C APIs to check that an OrtGraph is equivalent
// to a graph represented by the internal ORT GraphViewer class.
static void CheckGraphCApi(const GraphViewer& graph_viewer, const OrtGraph& api_graph);
static void CheckGetSubGraph(const OrtGraph& api_graph);
static void CheckGetSubGraphForSpecificModel(const OrtGraph& api_graph);
static void CheckGraphWithDFSTraversal(const GraphViewer& graph_viewer);

//
//  Tests
//

// Checks that an OrtGraph is initialized correctly and tests basic usage of the C API
// by traversing the OrtGraph and checking validity of nodes and value infos.
TEST(EpGraphTest, BasicCApiUse) {
  auto test_graph = TestGraph::Load(ORT_TSTR("testdata/mnist.onnx"));
  ASSERT_NE(test_graph, nullptr) << "Failed to load test model";

  CheckGraphCApi(test_graph->GetGraphViewer(), test_graph->GetOrtGraph());
}

// Use public C APIs to check that the OrtGraph for a model with subgraphs is correct.
// Traverse OrtGraph with Scan nodes, which tests handling of subgraphs, implicit inputs, and variadic I/O.
TEST(EpGraphTest, CheckModelWithSubgraphs) {
  auto test_graph = TestGraph::Load(ORT_TSTR("testdata/scan_1.onnx"));
  ASSERT_NE(test_graph, nullptr) << "Failed to load test model";

  CheckGraphCApi(test_graph->GetGraphViewer(), test_graph->GetOrtGraph());
}

// Use public C APIs to check that the OrtGraph from a subset of nodes from another OrtGraph is correct.
TEST(EpGraphTest, CheckModelWithGetGraphFromSubsetOfNodes) {
  auto test_graph = TestGraph::Load(ORT_TSTR("testdata/topk_and_multiple_graph_outputs.onnx"));
  ASSERT_NE(test_graph, nullptr) << "Failed to load test model";

  CheckGetSubGraphForSpecificModel(test_graph->GetOrtGraph());
}

// Use public C APIs to check that the OrtGraph for a model with subgraphs is correct.
// Subgraph inside the control flow op first, then the op itself. Simialr to EP's GetCapability() bottom-up approach.
TEST(EpGraphTest, CheckModelWithSubgraphsWithDFSTraversal) {
  auto test_graph = TestGraph::Load(ORT_TSTR("testdata/scan_1.onnx"));
  ASSERT_NE(test_graph, nullptr) << "Failed to load test model";

  CheckGraphWithDFSTraversal(test_graph->GetGraphViewer());
}

// Use public C APIs to check that the OrtGraph for bart_tiny.onnx is correct.
// This model is used in an example topological sort implementation.
TEST(EpGraphTest, CheckModelBartTiny) {
  auto test_graph = TestGraph::Load(ORT_TSTR("testdata/bart_tiny.onnx"));
  ASSERT_NE(test_graph, nullptr) << "Failed to load test model";

  CheckGraphCApi(test_graph->GetGraphViewer(), test_graph->GetOrtGraph());
}

TEST(EpGraphTest, Check3LayerNestedSubgraph) {
  // The main graph contains a 'If' node: 'graph_0__if_0'
  // Inside the then-branch of 'graph_0__if_0', there is a nested 'If' node: 'graph_0__if_0__else__if_0'
  // This 3-layer nested graph consumes the same initializer in different subgraphs.
  auto test_graph = TestGraph::Load(ORT_TSTR("testdata/three_layer_nested_subgraph.onnx"));
  ASSERT_NE(test_graph, nullptr) << "Failed to load test model";

  CheckGraphCApi(test_graph->GetGraphViewer(), test_graph->GetOrtGraph());
}

TEST(EpGraphTest, Check3LayerNestedSubgraphV2) {
  // The overall structure of this model is similar to the one used in "Check3LayerNestedSubgraph" test.
  // The model consists of a graph with subgraphs nested across three levels.
  // In this scenario, a third-layer subgraph consumes an input from the first-layer graph (not an initializer).
  auto test_graph = TestGraph::Load(ORT_TSTR("testdata/three_layer_nested_subgraph_v2.onnx"));
  ASSERT_NE(test_graph, nullptr) << "Failed to load test model";

  CheckGraphCApi(test_graph->GetGraphViewer(), test_graph->GetOrtGraph());
}

TEST(EpGraphTest, GetAttributeByName) {
  // Load model with a single Conv that has no explicit attributes set.
  auto test_graph = TestGraph::Load(ORT_TSTR("testdata/conv_default_attrs.onnx"));
  ASSERT_NE(test_graph, nullptr) << "Failed to load test model";

  //
  // Pre-check
  //

  // Original Conv has no explicit attributes but Graph::Resolve() fills in default values for
  // 'auto_pad' and 'group'. The other optional attributes (i.e. dilations, kernel_shape, pads, strides) do not
  // have statically computable default values, so will not be filled in by Graph::Resolve().
  const OrtGraph& ort_graph = test_graph->GetOrtGraph();
  Ort::ConstGraph graph{&ort_graph};

  auto nodes = graph.GetNodes();
  ASSERT_EQ(nodes.size(), 1);

  auto conv_node = nodes[0];
  auto op_type = conv_node.GetOperatorType();
  ASSERT_EQ(op_type, "Conv");

  auto attrs = conv_node.GetAttributes();
  ASSERT_EQ(attrs.size(), 2);

  for (const auto& attr : attrs) {
    auto attr_name = attr.GetName();
    ASSERT_TRUE(attr_name == "auto_pad" || attr_name == "group");  // Only 'auto_pad' and 'group' have been set
  }

  //
  // Test 1: Get optional attribute that is not set (e.g., dilations). Should not get an error.
  //
  {
    Ort::ConstOpAttr attr;
    auto status = conv_node.GetAttributeByName("dilations", attr);
    ASSERT_EQ(attr, nullptr);
  }

  //
  // Test 2: Get attribute that does not exist in operator schema. Should get a ORT_NOT_FOUND error.
  //
  {
    Ort::ConstOpAttr attr;
    Ort::Status status = conv_node.GetAttributeByName("_does_not_exist_", attr);
    ASSERT_FALSE(status.IsOK());
    ASSERT_EQ(status.GetErrorCode(), ORT_NOT_FOUND);
    ASSERT_EQ(attr, nullptr);
  }

  //
  // Test 3: Get attribute that is known to be set.
  //
  {
    Ort::ConstOpAttr attr;
    ASSERT_ORTSTATUS_OK(conv_node.GetAttributeByName("auto_pad", attr));
    ASSERT_NE(attr, nullptr);

    OrtOpAttrType type = attr.GetType();
    ASSERT_EQ(ORT_OP_ATTR_STRING, type);
    std::string auto_pad_val;
    ASSERT_ORTSTATUS_OK(attr.GetValue<std::string>(auto_pad_val));
    ASSERT_EQ(auto_pad_val, "NOTSET");
  }
}

// Check correctness of an OrtGraph that has external initializers.
TEST(EpGraphTest, CheckModelExternalInitializers) {
  auto test_graph = TestGraph::Load(ORT_TSTR("testdata/conv_qdq_external_ini.onnx"));
  ASSERT_NE(test_graph, nullptr) << "Failed to load test model";

  CheckGraphCApi(test_graph->GetGraphViewer(), test_graph->GetOrtGraph());
}

// Test OrtApi::ValueInfo_GetSourceModelLocation() for a model with internal and external initializers.
TEST(EpGraphTest, GetSourceModelLocation) {
  auto test_graph = TestGraph::Load(ORT_TSTR("testdata/conv_qdq_external_ini.onnx"));
  ASSERT_NE(test_graph, nullptr) << "Failed to load test model";

  Ort::ConstGraph ort_graph{&test_graph->GetOrtGraph()};
  size_t num_internal = 0;
  size_t num_external = 0;
  for (Ort::ConstValueInfo initializer : ort_graph.GetInitializers()) {
    SCOPED_TRACE(initializer.GetName());
    Ort::ExternalInitializerInfo external_info{nullptr};
    ASSERT_CXX_ORTSTATUS_OK(initializer.GetExternalInitializerInfo(external_info));

    const OrtInitializerSourceModelLocation location = initializer.GetSourceModelLocation();
    EXPECT_EQ(location, external_info != nullptr ? OrtInitializerSourceModelLocation_EXTERNAL
                                                 : OrtInitializerSourceModelLocation_INTERNAL);
    ++(location == OrtInitializerSourceModelLocation_EXTERNAL ? num_external : num_internal);

    // The data is still read from the file, so the declared location is the same as the current one.
    Ort::ExternalInitializerInfo declared_info{nullptr};
    ASSERT_CXX_ORTSTATUS_OK(initializer.GetSourceModelExternalDataInfo(declared_info));
    ASSERT_EQ(declared_info != nullptr, external_info != nullptr);
    if (external_info != nullptr) {
      EXPECT_EQ(std::basic_string<ORTCHAR_T>(declared_info.GetFilePath()),
                std::basic_string<ORTCHAR_T>(external_info.GetFilePath()));
      EXPECT_EQ(declared_info.GetFileOffset(), external_info.GetFileOffset());
      EXPECT_EQ(declared_info.GetByteSize(), external_info.GetByteSize());
    }
  }
  EXPECT_GT(num_internal, 0u);
  EXPECT_GT(num_external, 0u);

  // Values that are not initializers.
  for (Ort::ConstValueInfo input : ort_graph.GetInputs()) {
    SCOPED_TRACE(input.GetName());
    EXPECT_EQ(input.GetSourceModelLocation(), OrtInitializerSourceModelLocation_NONE);
  }
}

namespace {
// Model used to test the provenance of initializers (where the source model stored their data):
//   inline_w: float[64] stored inside the model.
//   ext_w, ext_w2: float[64] stored in kProvenanceDataFile at offsets 0 and 256.
//   const_c: float[64] 'Constant' node.
//   folded_src = Mul(inline_w, inline_w), which constant folding replaces with an initializer.
//   a5 = X + inline_w + ext_w + ext_w2 + const_c + folded_src
//   Y = If(cond) { then: ext_w + ext_w2, where 'ext_w' is a then-branch initializer that shadows the outer one }
//                { else: ext_w + inline_w, both from the outer scope }
constexpr const ORTCHAR_T* kProvenanceDataFile = ORT_TSTR("ep_graph_provenance_weights.bin");
constexpr int64_t kProvenanceNumElements = 64;  // 256 bytes, larger than utils::kSmallTensorExternalDataThreshold.
constexpr size_t kProvenanceTensorBytes = kProvenanceNumElements * sizeof(float);

// Contents of kProvenanceDataFile: the data of ext_w, followed by the data of ext_w2.
std::vector<float> ProvenanceFileData() {
  std::vector<float> data(2 * kProvenanceNumElements);
  for (size_t i = 0; i < data.size(); ++i) {
    data[i] = static_cast<float>(i);
  }
  return data;
}

void WriteProvenanceDataFile() {
  const std::vector<float> data = ProvenanceFileData();
  std::ofstream file{std::basic_string<ORTCHAR_T>{kProvenanceDataFile}, std::ios::binary};
  ASSERT_TRUE(file.is_open());
  file.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size() * sizeof(float)));
}

void SetFloatTensorType(ONNX_NAMESPACE::ValueInfoProto& value_info, const std::string& name) {
  value_info.set_name(name);
  auto* tensor_type = value_info.mutable_type()->mutable_tensor_type();
  tensor_type->set_elem_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT);
  tensor_type->mutable_shape()->add_dim()->set_dim_value(kProvenanceNumElements);
}

ONNX_NAMESPACE::TensorProto MakeInlineFloatTensor(const std::string& name, float value) {
  ONNX_NAMESPACE::TensorProto tensor;
  tensor.set_name(name);
  tensor.set_data_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT);
  tensor.add_dims(kProvenanceNumElements);
  for (int64_t i = 0; i < kProvenanceNumElements; ++i) {
    tensor.add_float_data(value);
  }
  return tensor;
}

ONNX_NAMESPACE::TensorProto MakeExternalFloatTensor(const std::string& name, size_t offset) {
  ONNX_NAMESPACE::TensorProto tensor;
  tensor.set_name(name);
  tensor.set_data_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT);
  tensor.add_dims(kProvenanceNumElements);
  tensor.set_data_location(ONNX_NAMESPACE::TensorProto_DataLocation_EXTERNAL);
  for (const auto& [key, value] : {std::pair<std::string, std::string>{"location", ToUTF8String(kProvenanceDataFile)},
                                   {"offset", std::to_string(offset)},
                                   {"length", std::to_string(kProvenanceTensorBytes)}}) {
    auto* entry = tensor.add_external_data();
    entry->set_key(key);
    entry->set_value(value);
  }
  return tensor;
}

void AddNode(ONNX_NAMESPACE::GraphProto& graph, const char* op_type, std::initializer_list<const char*> inputs,
             const char* output) {
  auto* node = graph.add_node();
  node->set_op_type(op_type);
  node->set_name(output);
  for (const char* input : inputs) {
    node->add_input(input);
  }
  node->add_output(output);
}

ONNX_NAMESPACE::ModelProto MakeProvenanceModelProto() {
  ONNX_NAMESPACE::ModelProto model_proto;
  model_proto.set_ir_version(ONNX_NAMESPACE::Version::IR_VERSION);
  auto* opset = model_proto.add_opset_import();
  opset->set_domain("");
  opset->set_version(13);

  auto& graph = *model_proto.mutable_graph();
  graph.set_name("main_graph");
  SetFloatTensorType(*graph.add_input(), "X");
  auto& cond = *graph.add_input();
  cond.set_name("cond");
  cond.mutable_type()->mutable_tensor_type()->set_elem_type(ONNX_NAMESPACE::TensorProto_DataType_BOOL);
  cond.mutable_type()->mutable_tensor_type()->mutable_shape();

  *graph.add_initializer() = MakeInlineFloatTensor("inline_w", 2.0f);
  *graph.add_initializer() = MakeExternalFloatTensor("ext_w", 0);
  *graph.add_initializer() = MakeExternalFloatTensor("ext_w2", kProvenanceTensorBytes);

  auto* constant = graph.add_node();
  constant->set_op_type("Constant");
  constant->set_name("const_c");
  constant->add_output("const_c");
  auto* value = constant->add_attribute();
  value->set_name("value");
  value->set_type(ONNX_NAMESPACE::AttributeProto_AttributeType_TENSOR);
  *value->mutable_t() = MakeInlineFloatTensor("const_c", 3.0f);

  AddNode(graph, "Mul", {"inline_w", "inline_w"}, "folded_src");
  AddNode(graph, "Add", {"X", "inline_w"}, "a1");
  AddNode(graph, "Add", {"a1", "ext_w"}, "a2");
  AddNode(graph, "Add", {"a2", "ext_w2"}, "a3");
  AddNode(graph, "Add", {"a3", "const_c"}, "a4");
  AddNode(graph, "Add", {"a4", "folded_src"}, "a5");

  ONNX_NAMESPACE::GraphProto then_branch;
  then_branch.set_name("then_branch");
  *then_branch.add_initializer() = MakeInlineFloatTensor("ext_w", 4.0f);  // Shadows the outer 'ext_w'.
  AddNode(then_branch, "Add", {"ext_w", "ext_w2"}, "then_out");
  SetFloatTensorType(*then_branch.add_output(), "then_out");

  ONNX_NAMESPACE::GraphProto else_branch;
  else_branch.set_name("else_branch");
  AddNode(else_branch, "Add", {"ext_w", "inline_w"}, "else_out");
  SetFloatTensorType(*else_branch.add_output(), "else_out");

  AddNode(graph, "If", {"cond"}, "Y");
  auto& if_node = *graph.mutable_node(graph.node_size() - 1);
  for (auto& [attr_name, branch] : {std::pair<const char*, ONNX_NAMESPACE::GraphProto*>{"then_branch", &then_branch},
                                    {"else_branch", &else_branch}}) {
    auto* attr = if_node.add_attribute();
    attr->set_name(attr_name);
    attr->set_type(ONNX_NAMESPACE::AttributeProto_AttributeType_GRAPH);
    *attr->mutable_g() = *branch;
  }

  SetFloatTensorType(*graph.add_output(), "a5");
  SetFloatTensorType(*graph.add_output(), "Y");
  return model_proto;
}

void LoadProvenanceModel(std::shared_ptr<Model>& model) {
  ASSERT_NO_FATAL_FAILURE(WriteProvenanceDataFile());
  ASSERT_STATUS_OK(Model::Load(MakeProvenanceModelProto(), model, nullptr, DefaultLoggingManager().DefaultLogger()));
}

// An external data location: file path, file offset, byte size.
using DataLocation = std::tuple<std::basic_string<ORTCHAR_T>, int64_t, size_t>;

struct Provenance {
  OrtInitializerSourceModelLocation location = OrtInitializerSourceModelLocation_NONE;
  std::optional<DataLocation> declared;  // ValueInfo_GetSourceModelExternalDataInfo
  std::optional<DataLocation> current;   // ValueInfo_GetExternalInitializerInfo
};

std::optional<DataLocation> ToDataLocation(const Ort::ExternalInitializerInfo& info) {
  if (info == nullptr) {
    return std::nullopt;
  }
  return DataLocation{info.GetFilePath(), info.GetFileOffset(), info.GetByteSize()};
}

Provenance GetProvenance(Ort::ConstValueInfo value_info) {
  Provenance result;
  result.location = value_info.GetSourceModelLocation();

  Ort::ExternalInitializerInfo declared{nullptr};
  Ort::ThrowOnError(value_info.GetSourceModelExternalDataInfo(declared));
  result.declared = ToDataLocation(declared);

  Ort::ExternalInitializerInfo current{nullptr};
  Ort::ThrowOnError(value_info.GetExternalInitializerInfo(current));
  result.current = ToDataLocation(current);
  return result;
}

// Finds a value of `graph` by name: an initializer, or an input of one of its nodes (e.g., an outer scope value).
std::optional<Ort::ConstValueInfo> FindValue(Ort::ConstGraph graph, const std::string& name) {
  for (Ort::ConstValueInfo initializer : graph.GetInitializers()) {
    if (initializer.GetName() == name) {
      return initializer;
    }
  }
  for (Ort::ConstNode node : graph.GetNodes()) {
    for (Ort::ConstValueInfo input : node.GetInputs()) {
      if (input != nullptr && input.GetName() == name) {
        return input;
      }
    }
  }
  return std::nullopt;
}

// Checks the provenance of the value named `name` in `graph`.
void ExpectProvenance(Ort::ConstGraph graph, const std::string& name, OrtInitializerSourceModelLocation location,
                      const std::optional<DataLocation>& declared, const std::optional<DataLocation>& current) {
  SCOPED_TRACE(name);
  std::optional<Ort::ConstValueInfo> value_info = FindValue(graph, name);
  ASSERT_TRUE(value_info.has_value());
  const Provenance provenance = GetProvenance(*value_info);
  EXPECT_EQ(provenance.location, location);
  EXPECT_EQ(provenance.declared, declared);
  EXPECT_EQ(provenance.current, current);
}

const DataLocation kExtWLocation{kProvenanceDataFile, 0, kProvenanceTensorBytes};
const DataLocation kExtW2Location{kProvenanceDataFile, static_cast<int64_t>(kProvenanceTensorBytes),
                                  kProvenanceTensorBytes};
}  // namespace

// Initializers stored inside the model, in an external data file, and created from a 'Constant' node.
TEST(EpGraphTest, SourceModelProvenance_ModelInitializers) {
  std::shared_ptr<Model> model;
  ASSERT_NO_FATAL_FAILURE(LoadProvenanceModel(model));
  auto cleanup = gsl::finally([]() { std::filesystem::remove(kProvenanceDataFile); });

  TestGraph test_graph(model);
  Ort::ConstGraph graph{&test_graph.GetOrtGraph()};

  // The data is read from the file, so the declared location is the current one.
  ExpectProvenance(graph, "ext_w", OrtInitializerSourceModelLocation_EXTERNAL, kExtWLocation, kExtWLocation);
  ExpectProvenance(graph, "ext_w2", OrtInitializerSourceModelLocation_EXTERNAL, kExtW2Location, kExtW2Location);
  ExpectProvenance(graph, "inline_w", OrtInitializerSourceModelLocation_INTERNAL, std::nullopt, std::nullopt);
  // The model stores 'Constant' node data in node attributes, not in initializers.
  ExpectProvenance(graph, "const_c", OrtInitializerSourceModelLocation_NONE, std::nullopt, std::nullopt);
  // Not an initializer.
  ExpectProvenance(graph, "X", OrtInitializerSourceModelLocation_NONE, std::nullopt, std::nullopt);
}

// AddExternalInitializersFromFilesInMemory provides the model's external data files, so the initializers are still
// external and keep their declared location, both when ORT aliases the application's buffer and when it copies it.
TEST(EpGraphTest, SourceModelProvenance_ExternalDataFilesInMemory) {
  for (bool use_buffers_directly : {true, false}) {
    SCOPED_TRACE(use_buffers_directly ? "aliased buffer" : "copied buffer");
    std::shared_ptr<Model> model;
    ASSERT_NO_FATAL_FAILURE(LoadProvenanceModel(model));
    auto cleanup = gsl::finally([]() { std::filesystem::remove(kProvenanceDataFile); });

    std::vector<float> file_data = ProvenanceFileData();
    const InlinedHashMap<PathString, std::pair<char*, size_t>> files = {
        {kProvenanceDataFile, {reinterpret_cast<char*>(file_data.data()), file_data.size() * sizeof(float)}}};
    ASSERT_STATUS_OK(model->MainGraph().InjectExternalInitializersFromFilesInMemory(files, use_buffers_directly));

    TestGraph test_graph(model);
    Ort::ConstGraph graph{&test_graph.GetOrtGraph()};

    // The data is in memory, so ValueInfo_GetExternalInitializerInfo() returns NULL.
    ExpectProvenance(graph, "ext_w", OrtInitializerSourceModelLocation_EXTERNAL, kExtWLocation, std::nullopt);
    ExpectProvenance(graph, "ext_w2", OrtInitializerSourceModelLocation_EXTERNAL, kExtW2Location, std::nullopt);
    ExpectProvenance(graph, "inline_w", OrtInitializerSourceModelLocation_INTERNAL, std::nullopt, std::nullopt);

    // Check that the test covers both ways of providing the data.
    std::optional<Ort::ConstValueInfo> ext_w = FindValue(graph, "ext_w");
    ASSERT_TRUE(ext_w.has_value());
    Ort::ConstValue ext_w_value{nullptr};
    ASSERT_CXX_ORTSTATUS_OK(ext_w->GetInitializer(ext_w_value));
    EXPECT_EQ(ext_w_value.GetTensorRawData() == file_data.data(), use_buffers_directly);
  }
}

// AddExternalInitializers provides data that is not guaranteed to match the model's, so the initializer is not from
// the source model anymore. It only replaces external initializers.
TEST(EpGraphTest, SourceModelProvenance_AddExternalInitializers) {
  std::shared_ptr<Model> model;
  ASSERT_NO_FATAL_FAILURE(LoadProvenanceModel(model));
  auto cleanup = gsl::finally([]() { std::filesystem::remove(kProvenanceDataFile); });
  Graph& main_graph = model->MainGraph();

  std::vector<float> data(kProvenanceNumElements, 5.0f);
  OrtValue ort_value;
  Tensor::InitOrtValue(DataTypeImpl::GetType<float>(), TensorShape{kProvenanceNumElements}, data.data(),
                       OrtMemoryInfo(onnxruntime::CPU, OrtAllocatorType::OrtDeviceAllocator), ort_value);
  ASSERT_STATUS_OK(main_graph.InjectExternalInitializedTensors({{"ext_w", ort_value}}));

  // ORT rejects replacing an initializer stored inside the model.
  Status status = main_graph.InjectExternalInitializedTensors({{"inline_w", ort_value}});
  ASSERT_FALSE(status.IsOK());
  EXPECT_THAT(status.ErrorMessage(), ::testing::HasSubstr("non-external initializer"));

  TestGraph test_graph(model);
  Ort::ConstGraph graph{&test_graph.GetOrtGraph()};

  ExpectProvenance(graph, "ext_w", OrtInitializerSourceModelLocation_NONE, std::nullopt, std::nullopt);
  ExpectProvenance(graph, "ext_w2", OrtInitializerSourceModelLocation_EXTERNAL, kExtW2Location, kExtW2Location);
  ExpectProvenance(graph, "inline_w", OrtInitializerSourceModelLocation_INTERNAL, std::nullopt, std::nullopt);
}

// Initializers that ORT creates (constant folding) or rewrites under the same name (as the layout transformation
// does) are not in the source model.
TEST(EpGraphTest, SourceModelProvenance_InitializersCreatedByOrt) {
  std::shared_ptr<Model> model;
  ASSERT_NO_FATAL_FAILURE(LoadProvenanceModel(model));
  auto cleanup = gsl::finally([]() { std::filesystem::remove(kProvenanceDataFile); });
  Graph& main_graph = model->MainGraph();
  const logging::Logger& logger = DefaultLoggingManager().DefaultLogger();

  // Constant folding replaces Mul(inline_w, inline_w) with the initializer 'folded_src'.
  auto cpu_ep = std::make_unique<CPUExecutionProvider>(CPUExecutionProviderInfo());
  const ConfigOptions config_options;
  ConstantFolding constant_folding(*cpu_ep, /*skip_dequantize_linear*/ false, config_options);
  bool modified = false;
  ASSERT_STATUS_OK(constant_folding.Apply(main_graph, modified, logger));
  ASSERT_TRUE(modified);
  ASSERT_NE(main_graph.GetConstantInitializer("folded_src", /*check_outer_scope*/ false), nullptr);

  // Remove 'ext_w2' and add it again with the same data.
  const ONNX_NAMESPACE::TensorProto* ext_w2 = nullptr;
  ASSERT_TRUE(main_graph.GetInitializedTensor("ext_w2", ext_w2));
  ASSERT_NE(ext_w2, nullptr);
  const ONNX_NAMESPACE::TensorProto ext_w2_copy = *ext_w2;
  main_graph.RemoveInitializedTensor("ext_w2");
  main_graph.AddInitializedTensor(ext_w2_copy);
  ASSERT_STATUS_OK(main_graph.Resolve());

  TestGraph test_graph(model);
  Ort::ConstGraph graph{&test_graph.GetOrtGraph()};

  ExpectProvenance(graph, "folded_src", OrtInitializerSourceModelLocation_NONE, std::nullopt, std::nullopt);
  // The data is still in the file, but the source model is no longer known to provide it.
  ExpectProvenance(graph, "ext_w2", OrtInitializerSourceModelLocation_NONE, std::nullopt, kExtW2Location);
  ExpectProvenance(graph, "ext_w", OrtInitializerSourceModelLocation_EXTERNAL, kExtWLocation, kExtWLocation);
}

// Outer scope initializers used in a subgraph have the provenance they have in the parent graph, and a subgraph
// initializer shadows an outer one with the same name.
TEST(EpGraphTest, SourceModelProvenance_Subgraphs) {
  std::shared_ptr<Model> model;
  ASSERT_NO_FATAL_FAILURE(LoadProvenanceModel(model));
  auto cleanup = gsl::finally([]() { std::filesystem::remove(kProvenanceDataFile); });

  TestGraph test_graph(model);
  Ort::ConstGraph graph{&test_graph.GetOrtGraph()};

  std::optional<Ort::ConstGraph> then_branch;
  std::optional<Ort::ConstGraph> else_branch;
  for (Ort::ConstNode node : graph.GetNodes()) {
    if (node.GetOperatorType() != "If") {
      continue;
    }
    for (const Ort::AttrNameSubgraph& subgraph : node.GetSubgraphs()) {
      (subgraph.attr_name == "then_branch" ? then_branch : else_branch) = subgraph.sub_graph;
    }
  }
  ASSERT_TRUE(then_branch.has_value());
  ASSERT_TRUE(else_branch.has_value());

  // The then-branch initializer 'ext_w' shadows the outer external one. ValueInfo_GetExternalInitializerInfo() is not
  // checked: it falls back to the outer 'ext_w' because the local one has no external data (existing behavior of
  // Graph::GetExternalInitializerInfo()).
  {
    std::optional<Ort::ConstValueInfo> shadowing_ext_w = FindValue(*then_branch, "ext_w");
    ASSERT_TRUE(shadowing_ext_w.has_value());
    const Provenance provenance = GetProvenance(*shadowing_ext_w);
    EXPECT_EQ(provenance.location, OrtInitializerSourceModelLocation_INTERNAL);
    EXPECT_EQ(provenance.declared, std::nullopt);
  }
  ExpectProvenance(*then_branch, "ext_w2", OrtInitializerSourceModelLocation_EXTERNAL, kExtW2Location,
                   kExtW2Location);
  ExpectProvenance(*else_branch, "ext_w", OrtInitializerSourceModelLocation_EXTERNAL, kExtWLocation, kExtWLocation);
  ExpectProvenance(*else_branch, "inline_w", OrtInitializerSourceModelLocation_INTERNAL, std::nullopt,
                   std::nullopt);
}

// A model created with the OrtModelEditorApi has no source model file. The initializers whose data the application
// adds as external data are external, without a declared file. The internal ones are not from the source model, since
// there is nothing to resolve them from.
TEST(EpGraphTest, SourceModelProvenance_ModelEditorApiModel) {
  const logging::Logger& logger = DefaultLoggingManager().DefaultLogger();
  ModelEditorGraph editor_graph;
  const TensorShape shape{kProvenanceNumElements};
  auto make_value_info = [&](const char* name) {
    auto value_info = std::make_unique<ModelEditorValueInfo>();
    value_info->name = name;
    value_info->type_info = std::make_unique<OrtTypeInfo>(
        ONNX_TYPE_TENSOR,
        OrtTensorTypeAndShapeInfo::GetTensorShapeAndTypeHelper(ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &shape, nullptr));
    return std::unique_ptr<ModelEditorValueInfo, OrtValueInfoDeleter>(value_info.release());
  };
  editor_graph.inputs.push_back(make_value_info("X"));
  editor_graph.outputs.push_back(make_value_info("Y"));

  std::vector<float> external_data(kProvenanceNumElements, 1.0f);
  auto make_ort_value = [&](bool is_external) {
    auto ort_value = std::make_unique<OrtValue>();
    if (is_external) {
      Tensor::InitOrtValue(DataTypeImpl::GetType<float>(), shape, external_data.data(),
                           OrtMemoryInfo(onnxruntime::CPU, OrtAllocatorType::OrtDeviceAllocator), *ort_value);
    } else {
      Tensor::InitOrtValue(DataTypeImpl::GetType<float>(), shape, CPUAllocator::DefaultInstance(), *ort_value);
    }
    return std::unique_ptr<OrtValue, OrtValueDeleter>(ort_value.release());
  };
  editor_graph.initializers.emplace("internal", make_ort_value(false));
  editor_graph.external_initializers.emplace("external", make_ort_value(true));

  // Y = (X + internal) + external
  for (const auto& [inputs, output] : {std::pair<std::array<const char*, 2>, const char*>{{"X", "internal"}, "sum"},
                                       {{"sum", "external"}, "Y"}}) {
    auto node = std::make_unique<ModelEditorNode>();
    node->operator_name = "Add";
    node->node_name = output;
    node->input_names = {inputs[0], inputs[1]};
    node->output_names = {output};
    editor_graph.nodes.push_back(std::unique_ptr<ModelEditorNode, OrtNodeDeleter>(node.release()));
  }

  const std::unordered_map<std::string, int> domain_to_version{{kOnnxDomain, 13}};
  Model model("model_editor_provenance", false, ModelMetaData(), PathString(), IOnnxRuntimeOpSchemaRegistryList(),
              domain_to_version, {}, logger);
  std::unique_ptr<Graph> loaded_graph;
  ASSERT_STATUS_OK(Graph::LoadFromModelEditorApiModel(editor_graph, model, domain_to_version,
                                                      model.MainGraph().GetSchemaRegistry(), false, logger,
                                                      loaded_graph));

  GraphViewer graph_viewer(*loaded_graph);
  std::unique_ptr<EpGraph> ep_graph;
  ASSERT_STATUS_OK(EpGraph::Create(graph_viewer, ep_graph));
  Ort::ConstGraph graph{ep_graph.get()};

  ExpectProvenance(graph, "internal", OrtInitializerSourceModelLocation_NONE, std::nullopt, std::nullopt);
  ExpectProvenance(graph, "external", OrtInitializerSourceModelLocation_EXTERNAL, std::nullopt, std::nullopt);
}

static void RunConvQDQExtIni(const ORTCHAR_T* model_path, std::vector<float>& output_data) {
  auto memory_info = Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeCPU);
  Ort::SessionOptions sess_options;
  Ort::Session session(*ort_env, model_path, sess_options);

  std::vector<int64_t> input_shape = {1, 3, 24, 24};
  std::vector<float> input_data(3 * 24 * 24, 0.5f);
  std::vector<Ort::Value> ort_inputs;
  std::vector<const char*> ort_input_names;

  // Add 'input'
  ort_inputs.emplace_back(Ort::Value::CreateTensor<float>(
      memory_info, input_data.data(), input_data.size(), input_shape.data(), input_shape.size()));
  ort_input_names.push_back("input");

  // Run session and get outputs
  std::array<const char*, 1> output_names{"output"};
  std::vector<Ort::Value> ort_outputs = session.Run(Ort::RunOptions{nullptr}, ort_input_names.data(), ort_inputs.data(),
                                                    ort_inputs.size(), output_names.data(), output_names.size());

  // Check output type and number of elements.
  Ort::Value& ort_output = ort_outputs[0];
  auto output_type_shape = ort_output.GetTensorTypeAndShapeInfo();
  size_t num_output_elems = output_type_shape.GetElementCount();

  ASSERT_EQ(output_type_shape.GetElementType(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
  ASSERT_EQ(num_output_elems, 32 * 26 * 26);

  // Return output data.
  const float* output_values = ort_output.GetTensorData<float>();
  output_data.assign(output_values, output_values + num_output_elems);
}

TEST(EpGraphTest, ByteOrderConversionPreservesByteSizedAndPackedTypes) {
  const ONNXTensorElementDataType element_types[] = {
      ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8,
      ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT4,
      ONNX_TENSOR_ELEMENT_DATA_TYPE_INT4,
      ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT4E2M1,
      ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT2,
      ONNX_TENSOR_ELEMENT_DATA_TYPE_INT2,
      ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E8M0,
  };

  for (auto element_type : element_types) {
    SCOPED_TRACE(element_type);
    size_t element_size = 0;
    ASSERT_CXX_ORTSTATUS_OK(OrtEpUtils::GetTensorElementSize(element_type, element_size));
    ASSERT_EQ(element_size, 1u);

    std::array<uint8_t, 4> data{0x01, 0x23, 0x89, 0xef};
    const auto original_data = data;
    OrtEpUtils::SwapByteOrderInplace(data.data(), data.size(), element_size);
    EXPECT_EQ(data, original_data);
  }
}

TEST(EpGraphTest, ByteOrderConversionRejectsUnsupportedTypes) {
  for (auto element_type : {ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED, ONNX_TENSOR_ELEMENT_DATA_TYPE_STRING}) {
    SCOPED_TRACE(element_type);
    size_t element_size = 0;
    Ort::Status status = OrtEpUtils::GetTensorElementSize(element_type, element_size);
    ASSERT_FALSE(status.IsOK());
    EXPECT_EQ(status.GetErrorCode(), ORT_FAIL);
    EXPECT_EQ(element_size, 0u);
  }
}

TEST(EpGraphTest, SerializeToProto_PreservesTensorElementTypes) {
  const int element_types[] = {
      ONNX_NAMESPACE::TensorProto_DataType_UINT8,
#if !defined(DISABLE_FLOAT4_TYPES)
      ONNX_NAMESPACE::TensorProto_DataType_FLOAT4E2M1,
#endif
#if !defined(DISABLE_FLOAT8_TYPES)
      ONNX_NAMESPACE::TensorProto_DataType_FLOAT8E8M0,
#endif
      ONNX_NAMESPACE::TensorProto_DataType_UINT2,
      ONNX_NAMESPACE::TensorProto_DataType_INT2,
  };

  for (int element_type : element_types) {
    SCOPED_TRACE(element_type);
    auto model = std::make_shared<Model>("element_types", false, DefaultLoggingManager().DefaultLogger());
    auto& graph = model->MainGraph();
    ONNX_NAMESPACE::TypeProto type;
    type.mutable_tensor_type()->set_elem_type(element_type);
    type.mutable_tensor_type()->mutable_shape()->add_dim()->set_dim_value(1);
    auto& input = graph.GetOrCreateNodeArg("input", &type);
    auto& weight = graph.GetOrCreateNodeArg("weight", &type);

    ONNX_NAMESPACE::TensorProto initializer;
    initializer.set_name("weight");
    initializer.set_data_type(element_type);
    initializer.add_dims(1);
    initializer.set_raw_data(std::string(1, '\x01'));
    graph.AddInitializedTensor(initializer);
    graph.SetInputs({&input});
    graph.SetOutputs({&input, &weight});
    ASSERT_STATUS_OK(graph.Resolve());

    TestGraph test_graph(model);
    ONNX_NAMESPACE::GraphProto graph_proto;
    ASSERT_CXX_ORTSTATUS_OK(OrtEpUtils::OrtGraphToProto(test_graph.GetOrtGraph(), graph_proto));
    ASSERT_EQ(graph_proto.input_size(), 1);
    EXPECT_EQ(graph_proto.input(0).type().tensor_type().elem_type(), element_type);
    ASSERT_EQ(graph_proto.output_size(), 2);
    for (const auto& output : graph_proto.output()) {
      EXPECT_EQ(output.type().tensor_type().elem_type(), element_type);
    }
    ASSERT_EQ(graph_proto.initializer_size(), 1);
    EXPECT_EQ(graph_proto.initializer(0).data_type(), element_type);
    EXPECT_EQ(graph_proto.initializer(0).raw_data(), initializer.raw_data());
  }
}

// Test serializing an OrtGraph with external initializers to GraphProto.
// Checks that the outputs of the serialized and original models are identical.
TEST(EpGraphTest, SerializeToProto_InputModelHasExternalIni) {
  const ORTCHAR_T* original_model_path = ORT_TSTR("testdata/conv_qdq_external_ini.onnx");
  const ORTCHAR_T* serialized_model_path = ORT_TSTR("conv_qdq_ext_ini_serialized.onnx");
  std::filesystem::remove(serialized_model_path);

  {
    auto test_graph = TestGraph::Load(original_model_path);
    ASSERT_NE(test_graph, nullptr) << "Failed to load test model";

    // Serialize OrtGraph to GraphProto. Save initializers to external file.
    std::string ext_ini_file_path = "conv_qdq_ext_ini_serialized.bin";
    std::filesystem::remove(ext_ini_file_path);
    std::ofstream ext_ini_ofs(ext_ini_file_path, std::ios::binary);
    auto handle_initializer_data = [&ext_ini_ofs, &ext_ini_file_path](const OrtValueInfo* value_info,
                                                                      const void* data, size_t bytes,
                                                                      bool& is_external, std::string& location,
                                                                      int64_t& offset) -> Ort::Status {
      if (bytes <= 127) {
        is_external = false;  // Keep small initializers stored inside the TensorProto.
        return Ort::Status{nullptr};
      }

      // For BE system, Before writing to file, we need to do data coversion.
      if constexpr (endian::native != endian::little) {
        auto data_buf = std::make_unique<char[]>(bytes);
        std::memcpy(data_buf.get(), data, bytes);
        OrtEpUtils::ConvertExternalData(value_info, data_buf.get(), bytes);
        offset = ext_ini_ofs.tellp();
        ext_ini_ofs.write(static_cast<const char*>(data_buf.get()), bytes);
      } else {
        offset = ext_ini_ofs.tellp();
        ext_ini_ofs.write(static_cast<const char*>(data), bytes);
      }

      location = ext_ini_file_path;
      ext_ini_ofs.flush();
      is_external = true;  // True if is external initializer.

      return Ort::Status{nullptr};
    };

    ONNX_NAMESPACE::ModelProto model_proto;
    ASSERT_CXX_ORTSTATUS_OK(OrtEpUtils::OrtGraphToProto(test_graph->GetOrtGraph(), model_proto,
                                                        handle_initializer_data));

    std::ofstream ofs(serialized_model_path, std::ios::binary);
    model_proto.SerializeToOstream(&ofs);
    ofs.flush();

    ASSERT_TRUE(std::filesystem::exists(serialized_model_path));
    ASSERT_TRUE(std::filesystem::exists(ext_ini_file_path));
  }

  // Compare output of the original and serialized models. Should be identical.
  std::vector<float> output_original;
  std::vector<float> output_serialized;

  RunConvQDQExtIni(original_model_path, output_original);
  RunConvQDQExtIni(serialized_model_path, output_serialized);

  EXPECT_EQ(output_serialized, output_original);
}

static void RunMNISTModel(const ORTCHAR_T* model_path, std::vector<float>& output_data) {
  auto memory_info = Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeCPU);
  Ort::SessionOptions sess_options;
  Ort::Session session(*ort_env, model_path, sess_options);

  std::vector<int64_t> input_shape = {1, 1, 28, 28};
  std::vector<float> input_data(28 * 28, 0.5f);
  std::vector<Ort::Value> ort_inputs;
  std::vector<const char*> ort_input_names;

  // Add 'Input3'
  ort_inputs.emplace_back(Ort::Value::CreateTensor<float>(
      memory_info, input_data.data(), input_data.size(), input_shape.data(), input_shape.size()));
  ort_input_names.push_back("Input3");

  // Run session and get outputs
  std::array<const char*, 1> output_names{"Plus214_Output_0"};
  std::vector<Ort::Value> ort_outputs = session.Run(Ort::RunOptions{nullptr}, ort_input_names.data(), ort_inputs.data(),
                                                    ort_inputs.size(), output_names.data(), output_names.size());

  // Check output type and number of elements.
  Ort::Value& ort_output = ort_outputs[0];
  auto output_type_shape = ort_output.GetTensorTypeAndShapeInfo();
  size_t num_output_elems = output_type_shape.GetElementCount();

  ASSERT_EQ(output_type_shape.GetElementType(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
  ASSERT_EQ(num_output_elems, 10);

  // Return output data.
  const float* output_values = ort_output.GetTensorData<float>();
  output_data.assign(output_values, output_values + num_output_elems);
}

static void RunConstantOfShapeModel(const ORTCHAR_T* model_path, std::vector<float>& output_data) {
  auto memory_info = Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeCPU);
  Ort::SessionOptions sess_options;
  Ort::Session session(*ort_env, model_path, sess_options);

  std::vector<int64_t> input_shape = {3};
  std::vector<int64_t> input_data = {2, 3, 4};
  std::vector<Ort::Value> ort_inputs;
  std::vector<const char*> ort_input_names;

  // Add 'x'
  ort_inputs.emplace_back(Ort::Value::CreateTensor<int64_t>(
      memory_info, input_data.data(), input_data.size(), input_shape.data(), input_shape.size()));
  ort_input_names.push_back("x");

  // Run session and get outputs
  std::array<const char*, 1> output_names{"y"};
  std::vector<Ort::Value> ort_outputs = session.Run(Ort::RunOptions{nullptr}, ort_input_names.data(), ort_inputs.data(),
                                                    ort_inputs.size(), output_names.data(), output_names.size());

  // Check output type and number of elements.
  Ort::Value& ort_output = ort_outputs[0];
  auto output_type_shape = ort_output.GetTensorTypeAndShapeInfo();
  size_t num_output_elems = output_type_shape.GetElementCount();

  ASSERT_EQ(output_type_shape.GetElementType(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
  ASSERT_EQ(num_output_elems, 24);

  // Return output data.
  const float* output_values = ort_output.GetTensorData<float>();
  output_data.assign(output_values, output_values + num_output_elems);
}

// Test serializing an OrtGraph (MNIST) to GraphProto. Saves initializers to external file.
// Checks that the outputs of the serialized and original models are identical.
TEST(EpGraphTest, SerializeToProto_Mnist) {
  const ORTCHAR_T* original_model_path = ORT_TSTR("testdata/mnist.onnx");
  const ORTCHAR_T* serialized_model_path = ORT_TSTR("mnist_serialized.onnx");
  std::filesystem::remove(serialized_model_path);

  {
    auto test_graph = TestGraph::Load(original_model_path);
    ASSERT_NE(test_graph, nullptr) << "Failed to load test model";

    // Serialize OrtGraph to GraphProto. Save initializers to external file.
    std::string ext_ini_file_path = "mnist_serialized.bin";
    std::filesystem::remove(ext_ini_file_path);
    std::ofstream ext_ini_ofs(ext_ini_file_path, std::ios::binary);
    auto handle_initializer_data = [&ext_ini_ofs, &ext_ini_file_path](const OrtValueInfo* value_info,
                                                                      const void* data, size_t bytes,
                                                                      bool& is_external, std::string& location,
                                                                      int64_t& offset) -> Ort::Status {
      // OrtValueInfo* could be used to query initializer's name, type, shape,
      // node consumers, etc.
      (void)value_info;
      if (bytes <= 127) {
        is_external = false;  // Keep small initializers stored inside the TensorProto.
        return Ort::Status{nullptr};
      }

      // For BE system, Before writing to file, we need to do data coversion.
      if constexpr (endian::native != endian::little) {
        auto data_buf = std::make_unique<char[]>(bytes);
        std::memcpy(data_buf.get(), data, bytes);
        OrtEpUtils::ConvertExternalData(value_info, data_buf.get(), bytes);
        offset = ext_ini_ofs.tellp();
        ext_ini_ofs.write(static_cast<const char*>(data_buf.get()), bytes);
      } else {
        offset = ext_ini_ofs.tellp();
        ext_ini_ofs.write(static_cast<const char*>(data), bytes);
      }

      location = ext_ini_file_path;
      ext_ini_ofs.flush();
      is_external = true;  // True if is external initializer.

      return Ort::Status{nullptr};
    };

    ONNX_NAMESPACE::ModelProto model_proto;
    ASSERT_CXX_ORTSTATUS_OK(OrtEpUtils::OrtGraphToProto(test_graph->GetOrtGraph(), model_proto,
                                                        handle_initializer_data));

    std::ofstream ofs(serialized_model_path, std::ios::binary);
    model_proto.SerializeToOstream(&ofs);
    ofs.flush();

    ASSERT_TRUE(std::filesystem::exists(serialized_model_path));
    ASSERT_TRUE(std::filesystem::exists(ext_ini_file_path));
  }

  // Compare output of the original and serialized models. Should be identical.
  std::vector<float> output_original;
  std::vector<float> output_serialized;

  RunMNISTModel(original_model_path, output_original);
  RunMNISTModel(serialized_model_path, output_serialized);

  EXPECT_EQ(output_serialized, output_original);
}

// Test serializing an OrtGraph (MNIST) to GraphProto. Initializers are configured as "external" but point to
// existing data in memory (not standard ONNX).
TEST(EpGraphTest, SerializeToProto_ExternalInitializersInMemory) {
  const ORTCHAR_T* original_model_path = ORT_TSTR("testdata/mnist.onnx");
  auto test_graph = TestGraph::Load(original_model_path);
  ASSERT_NE(test_graph, nullptr) << "Failed to load test model";

  const OrtGraph& ort_graph = test_graph->GetOrtGraph();

  auto handle_initializer_data = [](const OrtValueInfo* value_info,
                                    const void* data, size_t bytes,
                                    bool& is_external, std::string& location,
                                    int64_t& offset) -> Ort::Status {
    (void)value_info;
    (void)bytes;

    offset = reinterpret_cast<int64_t>(data);
    location = "_MEM_ADDR_";
    is_external = true;  // True if is external initializer.

    return Ort::Status{nullptr};
  };

  ONNX_NAMESPACE::GraphProto graph_proto;
  ASSERT_CXX_ORTSTATUS_OK(OrtEpUtils::OrtGraphToProto(ort_graph, graph_proto, handle_initializer_data));

  // Verify that TensorProto objects within GraphProto point to memory owned by OrtValues in the OrtGraph.
  const OrtApi& ort_api = Ort::GetApi();

  size_t api_num_initializers = 0;
  ASSERT_ORTSTATUS_OK(ort_api.Graph_GetNumInitializers(&ort_graph, &api_num_initializers));

  std::vector<const OrtValueInfo*> api_initializers(api_num_initializers);
  ASSERT_ORTSTATUS_OK(ort_api.Graph_GetInitializers(&ort_graph, api_initializers.data(), api_initializers.size()));

  const auto& tensor_protos = graph_proto.initializer();
  ASSERT_EQ(tensor_protos.size(), api_num_initializers);

  std::unordered_map<std::string, const ONNX_NAMESPACE::TensorProto*> tensor_proto_map;
  for (const auto& tensor_proto : tensor_protos) {
    tensor_proto_map.emplace(tensor_proto.name(), &tensor_proto);
  }

  for (size_t i = 0; i < api_num_initializers; ++i) {
    std::string value_name;
    Ort::ConstValue ort_value;

    Ort::ConstValueInfo vi(api_initializers[i]);
    value_name = vi.GetName();
    ASSERT_ORTSTATUS_OK(vi.GetInitializer(ort_value));
    const void* ort_value_data = ort_value.GetTensorRawData();

    auto iter = tensor_proto_map.find(value_name);
    ASSERT_NE(iter, tensor_proto_map.end());
    const ONNX_NAMESPACE::TensorProto* tensor_proto = iter->second;
    ONNX_NAMESPACE::TensorProto_DataLocation data_location = tensor_proto->data_location();
    ASSERT_EQ(data_location, ONNX_NAMESPACE::TensorProto_DataLocation_EXTERNAL);

    const auto& ext_data_entries = tensor_proto->external_data();
    const ONNX_NAMESPACE::StringStringEntryProto& location_entry = ext_data_entries[0];
    const ONNX_NAMESPACE::StringStringEntryProto& offset_entry = ext_data_entries[1];

    ASSERT_EQ(location_entry.key(), "location");
    ASSERT_EQ(location_entry.value(), "_MEM_ADDR_");
    ASSERT_EQ(offset_entry.key(), "offset");

    long long offset_int = std::stoll(offset_entry.value());
    ASSERT_EQ(offset_int, reinterpret_cast<long long>(ort_value_data));
  }
}

// Test serializing an OrtGraph (MNIST) to GraphProto. Saves initializers to external file.
// Checks that the outputs of the serialized and original models are identical.
TEST(EpGraphTest, SerializeToProto_ConstantOfShape) {
  const ORTCHAR_T* original_model_path = ORT_TSTR("testdata/ort_minimal_test_models/tensor_attribute.onnx");
  const ORTCHAR_T* serialized_model_path = ORT_TSTR("constant_of_shape.onnx");
  std::filesystem::remove(serialized_model_path);

  {
    auto test_graph = TestGraph::Load(original_model_path);
    ASSERT_NE(test_graph, nullptr) << "Failed to load test model";

    // Serialize OrtGraph to GraphProto. Save initializers to external file.
    std::string ext_ini_file_path = "constant_of_shape_serialized.bin";
    std::filesystem::remove(ext_ini_file_path);
    std::ofstream ext_ini_ofs(ext_ini_file_path, std::ios::binary);
    auto handle_initializer_data = [&ext_ini_ofs, &ext_ini_file_path](const OrtValueInfo* value_info,
                                                                      const void* data, size_t bytes,
                                                                      bool& is_external, std::string& location,
                                                                      int64_t& offset) -> Ort::Status {
      // OrtValueInfo* could be used to query initializer's name, type, shape,
      // node consumers, etc.
      static_cast<void>(value_info);

      if (bytes <= 127) {
        is_external = false;  // Keep small initializers stored inside the TensorProto.
        return Ort::Status{nullptr};
      }

      offset = ext_ini_ofs.tellp();
      location = ext_ini_file_path;
      ext_ini_ofs.write(static_cast<const char*>(data), bytes);
      ext_ini_ofs.flush();
      is_external = true;  // True if is external initializer.

      return Ort::Status{nullptr};
    };

    ONNX_NAMESPACE::ModelProto model_proto;
    ASSERT_CXX_ORTSTATUS_OK(OrtEpUtils::OrtGraphToProto(test_graph->GetOrtGraph(), model_proto,
                                                        handle_initializer_data));

    std::ofstream ofs(serialized_model_path, std::ios::binary);
    model_proto.SerializeToOstream(&ofs);
    ofs.flush();

    ASSERT_TRUE(std::filesystem::exists(serialized_model_path));
    ASSERT_TRUE(std::filesystem::exists(ext_ini_file_path));
  }

  // Compare output of the original and serialized models. Should be identical.
  std::vector<float> output_original;
  std::vector<float> output_serialized;

  RunConstantOfShapeModel(original_model_path, output_original);
  RunConstantOfShapeModel(serialized_model_path, output_serialized);

  EXPECT_EQ(output_serialized, output_original);
}

TEST(EpGraphTest, SerializeToProto_ConstantOfShapeFloat16) {
  const Ort::Float16_t value{-1.5f};
  const std::string raw_value("\x00\xbe", 2);  // -1.5 in little-endian FLOAT16 format.

  for (bool use_raw_data : {false, true}) {
    SCOPED_TRACE(use_raw_data);
    ONNX_NAMESPACE::ModelProto source_proto;
    source_proto.set_ir_version(9);
    auto* opset = source_proto.add_opset_import();
    opset->set_domain("");
    opset->set_version(17);
    auto* graph = source_proto.mutable_graph();
    graph->set_name("constant_of_shape_float16");

    auto* shape = graph->add_initializer();
    shape->set_name("shape");
    shape->set_data_type(ONNX_NAMESPACE::TensorProto_DataType_INT64);
    shape->add_dims(2);
    shape->add_int64_data(2);
    shape->add_int64_data(4);

    auto* output = graph->add_output();
    output->set_name("output");
    auto* output_type = output->mutable_type()->mutable_tensor_type();
    output_type->set_elem_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT16);
    output_type->mutable_shape()->add_dim()->set_dim_value(2);
    output_type->mutable_shape()->add_dim()->set_dim_value(4);

    auto* node = graph->add_node();
    node->set_op_type("ConstantOfShape");
    node->add_input("shape");
    node->add_output("output");
    auto* attr = node->add_attribute();
    attr->set_name("value");
    attr->set_type(ONNX_NAMESPACE::AttributeProto_AttributeType_TENSOR);
    auto* tensor = attr->mutable_t();
    tensor->set_data_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT16);
    tensor->add_dims(1);
    if (use_raw_data) {
      tensor->set_raw_data(raw_value);
    } else {
      tensor->add_int32_data(value.val);
    }

    // Resolve without optimizing so ConstantOfShape remains a node with a tensor attribute.
    auto model = std::make_shared<Model>(source_proto, nullptr, DefaultLoggingManager().DefaultLogger());
    ASSERT_STATUS_OK(model->MainGraph().Resolve());
    TestGraph test_graph(model);
    ONNX_NAMESPACE::ModelProto serialized_proto;
    ASSERT_CXX_ORTSTATUS_OK(OrtEpUtils::OrtGraphToProto(test_graph.GetOrtGraph(), serialized_proto));

    ASSERT_EQ(serialized_proto.graph().node_size(), 1);
    const auto& serialized_node = serialized_proto.graph().node(0);
    ASSERT_EQ(serialized_node.op_type(), "ConstantOfShape");
    ASSERT_EQ(serialized_node.attribute_size(), 1);
    const auto& serialized_attr = serialized_node.attribute(0);
    EXPECT_EQ(serialized_attr.name(), "value");
    ASSERT_EQ(serialized_attr.type(), ONNX_NAMESPACE::AttributeProto_AttributeType_TENSOR);
    ASSERT_TRUE(serialized_attr.has_t());
    const auto& serialized_tensor = serialized_attr.t();
    EXPECT_EQ(serialized_tensor.data_type(), ONNX_NAMESPACE::TensorProto_DataType_FLOAT16);
    ASSERT_EQ(serialized_tensor.dims_size(), 1);
    EXPECT_EQ(serialized_tensor.dims(0), 1);
    EXPECT_EQ(serialized_tensor.raw_data(), raw_value);

    const auto bytes = serialized_proto.SerializeAsString();
    Ort::SessionOptions options;
    options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_DISABLE_ALL);
    Ort::Session session(*ort_env, bytes.data(), bytes.size(), options);
    const char* output_names[] = {"output"};
    auto outputs = session.Run(Ort::RunOptions{nullptr}, nullptr, nullptr, 0, output_names, 1);
    ASSERT_EQ(outputs.size(), 1u);
    const auto type_shape = outputs[0].GetTensorTypeAndShapeInfo();
    EXPECT_EQ(type_shape.GetElementType(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16);
    EXPECT_EQ(type_shape.GetShape(), (std::vector<int64_t>{2, 4}));
    ASSERT_EQ(type_shape.GetElementCount(), 8u);
    const auto* output_data = outputs[0].GetTensorData<Ort::Float16_t>();
    for (size_t i = 0; i < type_shape.GetElementCount(); ++i) {
      EXPECT_EQ(output_data[i].val, value.val);
    }
  }
}

static void Run3LayerModel(const ORTCHAR_T* model_path, bool input_cond, std::vector<float>& output_data) {
  auto memory_info = Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeCPU);
  Ort::SessionOptions sess_options;
  Ort::Session session(*ort_env, model_path, sess_options);

  std::vector<int64_t> input_shape = {1};
  std::vector<Ort::Value> ort_inputs;
  std::vector<const char*> ort_input_names;

  // Add 'if_cond_input'
  ort_inputs.emplace_back(Ort::Value::CreateTensor<bool>(
      memory_info, &input_cond, 1, input_shape.data(), input_shape.size()));
  ort_input_names.push_back("if_cond_input");

  // Run session and get outputs
  std::array<const char*, 1> output_names{"if_cond_output"};
  std::vector<Ort::Value> ort_outputs = session.Run(Ort::RunOptions{nullptr}, ort_input_names.data(), ort_inputs.data(),
                                                    ort_inputs.size(), output_names.data(), output_names.size());

  // Check output type and number of elements.
  Ort::Value& ort_output = ort_outputs[0];
  auto output_type_shape = ort_output.GetTensorTypeAndShapeInfo();
  size_t num_output_elems = output_type_shape.GetElementCount();

  ASSERT_EQ(output_type_shape.GetElementType(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
  ASSERT_EQ(num_output_elems, 1);

  // Return output data.
  const float* output_values = ort_output.GetTensorData<float>();
  output_data.assign(output_values, output_values + num_output_elems);
}

// Test serializing an OrtGraph to GraphProto. The model has 3 layers of nested subgraphs.
// Checks that the outputs of the serialized and original models are identical.
TEST(EpGraphTest, SerializeToProto_3LayerSubgraphs) {
  const ORTCHAR_T* original_model_path = ORT_TSTR("testdata/three_layer_nested_subgraph.onnx");
  const ORTCHAR_T* serialized_model_path = ORT_TSTR("three_layer_nested_subgraph_serialized.onnx");
  std::filesystem::remove(serialized_model_path);

  {
    auto test_graph = TestGraph::Load(original_model_path);
    ASSERT_NE(test_graph, nullptr) << "Failed to load test model";

    // Serialize OrtGraph to ModelProto (all initializers stored within TensorProtos).
    ONNX_NAMESPACE::ModelProto model_proto;
    ASSERT_CXX_ORTSTATUS_OK(OrtEpUtils::OrtGraphToProto(test_graph->GetOrtGraph(), model_proto));

    std::ofstream ofs(serialized_model_path, std::ios::binary);
    model_proto.SerializeToOstream(&ofs);
    ofs.flush();

    ASSERT_TRUE(std::filesystem::exists(serialized_model_path));
  }

  // Compare output of the original and serialized models. Should be identical.
  std::vector<float> output_original;
  std::vector<float> output_serialized;

  {
    Run3LayerModel(original_model_path, true, output_original);
    Run3LayerModel(serialized_model_path, true, output_serialized);
    EXPECT_EQ(output_serialized, output_original);
  }

  {
    Run3LayerModel(original_model_path, false, output_original);
    Run3LayerModel(serialized_model_path, false, output_serialized);
    EXPECT_EQ(output_serialized, output_original);
  }
}

static ONNX_NAMESPACE::ModelProto MakeNestedInitializerModel() {
  using namespace ONNX_NAMESPACE;
  const auto set_value_info = [](ValueInfoProto& value_info, const std::string& name, int32_t element_type) {
    value_info.set_name(name);
    auto* tensor_type = value_info.mutable_type()->mutable_tensor_type();
    tensor_type->set_elem_type(element_type);
    auto* shape = tensor_type->mutable_shape();
    if (element_type == TensorProto_DataType_FLOAT) {
      shape->add_dim()->set_dim_value(1);
    }
  };

  const auto make_leaf = [&set_value_info](const std::string& name, float weight) {
    GraphProto graph;
    graph.set_name(name);
    auto* initializer = graph.add_initializer();
    initializer->set_name("local_weight");
    initializer->set_data_type(TensorProto_DataType_FLOAT);
    initializer->add_dims(1);
    initializer->add_float_data(weight);
    set_value_info(*graph.add_output(), name + "_output", TensorProto_DataType_FLOAT);

    auto* add_captured = graph.add_node();
    add_captured->set_op_type("Add");
    add_captured->add_input("x");
    add_captured->add_input("captured_weight");
    add_captured->add_output(name + "_sum");
    auto* add_local = graph.add_node();
    add_local->set_op_type("Add");
    add_local->add_input(name + "_sum");
    add_local->add_input("local_weight");
    add_local->add_output(name + "_output");
    return graph;
  };

  const auto make_if = [&set_value_info](const std::string& name, const char* condition,
                                         GraphProto then_graph, GraphProto else_graph) {
    GraphProto graph;
    graph.set_name(name);
    set_value_info(*graph.add_output(), name + "_output", TensorProto_DataType_FLOAT);
    auto* if_node = graph.add_node();
    if_node->set_op_type("If");
    if_node->add_input(condition);
    if_node->add_output(name + "_output");
    auto* then_attribute = if_node->add_attribute();
    then_attribute->set_name("then_branch");
    then_attribute->set_type(AttributeProto_AttributeType_GRAPH);
    *then_attribute->mutable_g() = std::move(then_graph);
    auto* else_attribute = if_node->add_attribute();
    else_attribute->set_name("else_branch");
    else_attribute->set_type(AttributeProto_AttributeType_GRAPH);
    *else_attribute->mutable_g() = std::move(else_graph);
    return graph;
  };

  ModelProto model_proto;
  model_proto.set_ir_version(ONNX_NAMESPACE::Version::IR_VERSION);
  auto* opset = model_proto.add_opset_import();
  opset->set_domain(kOnnxDomain);
  opset->set_version(13);
  auto& graph = *model_proto.mutable_graph();
  graph = make_if("root", "cond",
                  make_if("outer_then", "inner_cond", make_leaf("inner_then", 1.0f), make_leaf("inner_else", 2.0f)),
                  make_leaf("outer_else", 3.0f));
  set_value_info(*graph.add_input(), "cond", TensorProto_DataType_BOOL);
  set_value_info(*graph.add_input(), "inner_cond", TensorProto_DataType_BOOL);
  set_value_info(*graph.add_input(), "x", TensorProto_DataType_FLOAT);
  auto* captured_weight = graph.add_initializer();
  captured_weight->set_name("captured_weight");
  captured_weight->set_data_type(TensorProto_DataType_FLOAT);
  captured_weight->add_dims(1);
  captured_weight->add_float_data(10.0f);
  return model_proto;
}

static void CollectScopedInitializers(
    const ONNX_NAMESPACE::GraphProto& graph,
    InlinedHashMap<std::string, const ONNX_NAMESPACE::TensorProto*>& initializers) {
  for (const auto& initializer : graph.initializer()) {
    ASSERT_TRUE(initializers.emplace(graph.name() + "/" + initializer.name(), &initializer).second);
  }
  for (const auto& node : graph.node()) {
    for (const auto& attribute : node.attribute()) {
      if (attribute.has_g()) {
        CollectScopedInitializers(attribute.g(), initializers);
      }
    }
  }
}

static void CheckNestedInitializerModelOutputs(Ort::Session& session) {
  const auto memory_info = Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeCPU);
  const std::array<int64_t, 1> shape{1};
  const std::array<const char*, 3> input_names{"cond", "inner_cond", "x"};
  const std::array<const char*, 1> output_names{"root_output"};
  float x = 5.0f;
  for (bool cond : {true, false}) {
    for (bool inner_cond : {true, false}) {
      SCOPED_TRACE(MakeString("cond=", cond, ", inner_cond=", inner_cond));
      std::array<Ort::Value, 3> inputs{
          Ort::Value::CreateTensor<bool>(memory_info, &cond, 1, nullptr, 0),
          Ort::Value::CreateTensor<bool>(memory_info, &inner_cond, 1, nullptr, 0),
          Ort::Value::CreateTensor<float>(memory_info, &x, 1, shape.data(), shape.size())};
      auto outputs = session.Run(Ort::RunOptions{nullptr}, input_names.data(), inputs.data(), inputs.size(),
                                 output_names.data(), output_names.size());
      ASSERT_EQ(outputs.size(), 1u);
      ASSERT_EQ(outputs[0].GetTensorTypeAndShapeInfo().GetElementType(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
      ASSERT_EQ(outputs[0].GetTensorTypeAndShapeInfo().GetElementCount(), 1u);
      EXPECT_FLOAT_EQ(outputs[0].GetTensorData<float>()[0], cond ? (inner_cond ? 16.0f : 17.0f) : 18.0f);
    }
  }
}

TEST(EpGraphTest, SerializeToProto_NestedInitializerCallback) {
  const auto original_proto = MakeNestedInitializerModel();
  std::shared_ptr<Model> model;
  ASSERT_STATUS_OK(Model::Load(original_proto, model, nullptr, DefaultLoggingManager().DefaultLogger()));
  TestGraph test_graph{model};
  const TemporaryDirectory temp_dir{ORT_TSTR("ep_graph_nested_initializers")};
  const auto model_path = std::filesystem::path(temp_dir.Path()) / ORT_TSTR("model.onnx");
  const auto data_path = std::filesystem::path(temp_dir.Path()) / ORT_TSTR("weights.bin");
  Ort::SessionOptions session_options;
  session_options.SetGraphOptimizationLevel(ORT_DISABLE_ALL);
  session_options.SetIntraOpNumThreads(1);

  for (bool serialize_model : {false, true}) {
    SCOPED_TRACE(serialize_model ? "ModelProto" : "GraphProto");
    auto inline_model = serialize_model ? ONNX_NAMESPACE::ModelProto{} : original_proto;
    inline_model.clear_graph();
    if (serialize_model) {
      ASSERT_CXX_ORTSTATUS_OK(OrtEpUtils::OrtGraphToProto(test_graph.GetOrtGraph(), inline_model,
                                                          OrtEpUtils::HandleInitializerDataFunc{}));
    } else {
      ASSERT_CXX_ORTSTATUS_OK(OrtEpUtils::OrtGraphToProto(test_graph.GetOrtGraph(), *inline_model.mutable_graph()));
    }
    InlinedHashMap<std::string, const ONNX_NAMESPACE::TensorProto*> inline_initializers;
    CollectScopedInitializers(inline_model.graph(), inline_initializers);
    for (const char* name : {"root/captured_weight", "inner_then/local_weight",
                             "inner_else/local_weight", "outer_else/local_weight"}) {
      ASSERT_EQ(inline_initializers.count(name), 1u) << name;
    }
    for (const auto& [name, initializer] : inline_initializers) {
      SCOPED_TRACE(name);
      EXPECT_EQ(initializer->data_location(), ONNX_NAMESPACE::TensorProto_DataLocation_DEFAULT);
      EXPECT_EQ(initializer->external_data_size(), 0);
      EXPECT_EQ(initializer->raw_data().size(), sizeof(float));
    }
    const auto inline_bytes = inline_model.SerializeAsString();
    Ort::Session inline_session(*ort_env, inline_bytes.data(), inline_bytes.size(), session_options);
    CheckNestedInitializerModelOutputs(inline_session);

    std::ofstream external_data(data_path, std::ios::binary | std::ios::trunc);
    ASSERT_TRUE(external_data.is_open());
    size_t callback_calls = 0;
    // Capture the offset by value: copying this callback for a subgraph must not restart its state.
    auto handle_initializer = [&external_data, &callback_calls, next_offset = int64_t{0}](
                                  const OrtValueInfo* value_info, const void* data, size_t bytes,
                                  bool& is_external, std::string& location, int64_t& offset) mutable -> Ort::Status {
      if (bytes != sizeof(float)) {
        return Ort::Status{"Unexpected initializer size", ORT_FAIL};
      }
      std::array<char, sizeof(float)> data_buffer;
      std::memcpy(data_buffer.data(), data, bytes);
      if constexpr (endian::native != endian::little) {
        Ort::Status status = OrtEpUtils::ConvertExternalData(value_info, data_buffer.data(), bytes);
        if (!status.IsOK()) {
          return status;
        }
      }
      external_data.write(data_buffer.data(), data_buffer.size());
      if (!external_data.good()) {
        return Ort::Status{"Failed to write initializer", ORT_FAIL};
      }
      ++callback_calls;
      is_external = true;
      location = "weights.bin";
      offset = next_offset;
      next_offset += static_cast<int64_t>(bytes);
      return Ort::Status{nullptr};
    };
    auto external_model = serialize_model ? ONNX_NAMESPACE::ModelProto{} : original_proto;
    external_model.clear_graph();
    if (serialize_model) {
      ASSERT_CXX_ORTSTATUS_OK(OrtEpUtils::OrtGraphToProto(test_graph.GetOrtGraph(), external_model, handle_initializer));
    } else {
      ASSERT_CXX_ORTSTATUS_OK(OrtEpUtils::OrtGraphToProto(test_graph.GetOrtGraph(), *external_model.mutable_graph(),
                                                          handle_initializer));
    }
    external_data.close();
    ASSERT_TRUE(external_data.good());
    std::ifstream input_data(data_path, std::ios::binary);
    const std::string stored_data{std::istreambuf_iterator<char>{input_data}, std::istreambuf_iterator<char>{}};
    ASSERT_EQ(callback_calls, inline_initializers.size());
    ASSERT_EQ(stored_data.size(), inline_initializers.size() * sizeof(float));

    InlinedHashMap<std::string, const ONNX_NAMESPACE::TensorProto*> external_initializers;
    CollectScopedInitializers(external_model.graph(), external_initializers);
    ASSERT_EQ(external_initializers.size(), inline_initializers.size());
    InlinedHashSet<int64_t> offsets;
    for (const auto& [name, initializer] : external_initializers) {
      SCOPED_TRACE(name);
      const auto inline_it = inline_initializers.find(name);
      ASSERT_NE(inline_it, inline_initializers.end());
      EXPECT_EQ(initializer->data_location(), ONNX_NAMESPACE::TensorProto_DataLocation_EXTERNAL);
      EXPECT_TRUE(initializer->raw_data().empty());
      ASSERT_EQ(initializer->external_data_size(), 3);
      EXPECT_EQ(initializer->external_data(0).key(), "location");
      EXPECT_EQ(initializer->external_data(0).value(), "weights.bin");
      EXPECT_EQ(initializer->external_data(1).key(), "offset");
      EXPECT_EQ(initializer->external_data(2).key(), "length");
      EXPECT_EQ(initializer->external_data(2).value(), std::to_string(sizeof(float)));
      const int64_t offset = std::stoll(initializer->external_data(1).value());
      ASSERT_GE(offset, 0);
      ASSERT_LE(static_cast<uint64_t>(offset) + sizeof(float), stored_data.size());
      EXPECT_TRUE(offsets.insert(offset).second);
      EXPECT_EQ(stored_data.substr(static_cast<size_t>(offset), sizeof(float)), inline_it->second->raw_data());
    }
    for (size_t i = 0; i < inline_initializers.size(); ++i) {
      EXPECT_EQ(offsets.count(static_cast<int64_t>(i * sizeof(float))), 1u);
    }

    std::ofstream model_file(model_path, std::ios::binary | std::ios::trunc);
    ASSERT_TRUE(external_model.SerializeToOstream(&model_file));
    model_file.close();
    ASSERT_TRUE(model_file.good());
    Ort::Session external_session(*ort_env, model_path.c_str(), session_options);
    CheckNestedInitializerModelOutputs(external_session);
  }
}

TEST(EpGraphTest, SerializeToProto_NestedInitializerCallbackError) {
  std::shared_ptr<Model> model;
  ASSERT_STATUS_OK(Model::Load(MakeNestedInitializerModel(), model, nullptr,
                               DefaultLoggingManager().DefaultLogger()));
  TestGraph test_graph{model};
  for (bool serialize_model : {false, true}) {
    SCOPED_TRACE(serialize_model ? "ModelProto" : "GraphProto");
    size_t error_calls = 0;
    size_t callbacks_after_error = 0;
    auto handle_initializer = [&error_calls, &callbacks_after_error](
                                  const OrtValueInfo* value_info, const void* data, size_t bytes,
                                  bool& is_external, std::string&, int64_t&) -> Ort::Status {
      if (error_calls > 0) {
        ++callbacks_after_error;
      }
      is_external = false;
      if (Ort::ConstValueInfo{value_info}.GetName() == "local_weight" && bytes == sizeof(float) &&
          *static_cast<const float*>(data) == 2.0f) {
        ++error_calls;
        return Ort::Status{"nested initializer failure", ORT_INVALID_ARGUMENT};
      }
      return Ort::Status{nullptr};
    };
    ONNX_NAMESPACE::ModelProto model_proto;
    Ort::Status status = serialize_model
                             ? OrtEpUtils::OrtGraphToProto(test_graph.GetOrtGraph(), model_proto, handle_initializer)
                             : OrtEpUtils::OrtGraphToProto(test_graph.GetOrtGraph(), *model_proto.mutable_graph(),
                                                           handle_initializer);
    ASSERT_FALSE(status.IsOK());
    EXPECT_EQ(status.GetErrorCode(), ORT_INVALID_ARGUMENT);
    EXPECT_EQ(status.GetErrorMessage(), "nested initializer failure");
    EXPECT_EQ(error_calls, 1u);
    EXPECT_EQ(callbacks_after_error, 0u);
  }
}

//
// Utils for traversing an OrtGraph and checking against GraphViewer.
//

// Checks that the OrtTypeInfo obtained from the public C API matches another OrtTypeInfo
// obtained from the internal ORT graph IR.
static void CheckTypeInfo(const OrtTypeInfo* ort_api_type_info, const OrtTypeInfo* ort_type_info) {
  ASSERT_NE(ort_api_type_info, nullptr);
  ASSERT_NE(ort_type_info, nullptr);

  Ort::ConstTypeInfo api_type_info{ort_api_type_info};
  Ort::ConstTypeInfo type_info{ort_type_info};

  ASSERT_EQ(api_type_info.GetONNXType(), type_info.GetONNXType());

  if (api_type_info.GetONNXType() == ONNX_TYPE_TENSOR) {
    // Only validating Tensors (not checking Map, Sequence, etc.) values because these C APIs for getting
    // type/shape information existed long before the new ORT graph IR APIs and are tested elsewhere.
    auto api_type_shape = api_type_info.GetTensorTypeAndShapeInfo();
    auto type_info_shape = type_info.GetTensorTypeAndShapeInfo();
    ASSERT_NE(api_type_shape, nullptr);

    ONNXTensorElementDataType api_elem_type = api_type_shape.GetElementType();
    ASSERT_EQ(api_elem_type, type_info_shape.GetElementType());

    ASSERT_EQ(api_type_shape.HasShape(), type_info_shape.HasShape());
    if (api_type_shape.HasShape()) {
      const size_t api_num_dims = api_type_shape.GetDimensionsCount();
      ASSERT_EQ(api_num_dims, type_info_shape.GetDimensionsCount());

      auto api_dims = api_type_shape.GetShape();
      ASSERT_EQ(api_dims, type_info_shape.GetShape());

      const std::vector<const char*> api_dim_syms = api_type_shape.GetSymbolicDimensions();
      const std::vector<const char*> dim_syms = type_info_shape.GetSymbolicDimensions();
      ASSERT_EQ(api_dim_syms.size(), dim_syms.size());
      for (size_t dim_idx = 0; dim_idx < api_num_dims; dim_idx++) {
        ASSERT_EQ(std::string(api_dim_syms[dim_idx]), dim_syms[dim_idx]);
      }
    }
  }
}

// Checks that the given OrtNode matches the onnxruntime::Node.
static void CheckNode(const Node* node, const OrtNode* api_node) {
  const OrtApi& ort_api = Ort::GetApi();

  size_t api_node_id = 0;
  const char* api_node_name = nullptr;
  const char* api_op_type = nullptr;
  const char* api_domain = nullptr;

  ASSERT_ORTSTATUS_OK(ort_api.Node_GetId(api_node, &api_node_id));
  ASSERT_ORTSTATUS_OK(ort_api.Node_GetName(api_node, &api_node_name));
  ASSERT_ORTSTATUS_OK(ort_api.Node_GetOperatorType(api_node, &api_op_type));
  ASSERT_ORTSTATUS_OK(ort_api.Node_GetDomain(api_node, &api_domain));

  ASSERT_EQ(api_node_id, node->Index());
  ASSERT_EQ(std::string(api_node_name), node->Name());
  ASSERT_EQ(std::string(api_op_type), node->OpType());
  ASSERT_EQ(std::string(api_domain), node->Domain());
}

// Checks that the producer of a OrtValueInfo obtained from the public C API is valid.
static void CheckValueInfoProducer(const GraphViewer& graph_viewer, const OrtValueInfo* value_info,
                                   const NodeArg* node_arg) {
  const OrtApi& ort_api = Ort::GetApi();

  if (!node_arg->Exists()) {
    return;
  }

  const OrtNode* api_producer_node = nullptr;
  size_t api_producer_output_index = 0;
  ASSERT_ORTSTATUS_OK(ort_api.ValueInfo_GetValueProducer(value_info, &api_producer_node, &api_producer_output_index));

  const Node* producer_node = graph_viewer.GetProducerNode(node_arg->Name());
  if (producer_node == nullptr) {
    ASSERT_EQ(api_producer_node, nullptr);
  } else {
    bool within_graph_viewer = graph_viewer.GetNode(producer_node->Index()) != nullptr;
    if (!within_graph_viewer) {
      ASSERT_EQ(api_producer_node, nullptr);  // Producer is outside the graph viewer, so C API should return null
    } else {
      CheckNode(producer_node, api_producer_node);

      size_t output_index = 0;
      ASSERT_STATUS_OK(GetOutputIndex(*producer_node, node_arg->Name(), output_index));
      ASSERT_EQ(api_producer_output_index, output_index);
    }
  }
}

// Checks that consumers of a OrtValueInfo obtained from the public C API are valid by comparing to the original graph.
static void CheckValueInfoConsumers(const GraphViewer& graph_viewer, const OrtValueInfo* value_info,
                                    const NodeArg* node_arg) {
  const OrtApi& ort_api = Ort::GetApi();

  if (!node_arg->Exists()) {
    return;
  }

  std::vector<NodeArgConsumer> node_arg_consumers;
  ASSERT_STATUS_OK(GetNodeArgConsumers(graph_viewer, *node_arg, node_arg_consumers));

  size_t api_num_consumers = 0;
  ASSERT_ORTSTATUS_OK(ort_api.ValueInfo_GetValueNumConsumers(value_info, &api_num_consumers));
  ASSERT_EQ(api_num_consumers, node_arg_consumers.size());

  std::vector<const OrtNode*> api_node_consumers(api_num_consumers, nullptr);
  std::vector<int64_t> api_input_indices(api_num_consumers, 0);
  ASSERT_ORTSTATUS_OK(ort_api.ValueInfo_GetValueConsumers(value_info, api_node_consumers.data(),
                                                          api_input_indices.data(), api_num_consumers));

  for (size_t i = 0; i < api_num_consumers; i++) {
    CheckNode(node_arg_consumers[i].node, api_node_consumers[i]);
    ASSERT_EQ(api_input_indices[i], static_cast<int64_t>(node_arg_consumers[i].input_index));
  }
}

static void CheckInitializerValueInfo(const OrtValueInfo* api_value_info,
                                      const ONNX_NAMESPACE::TensorProto* tensor_proto,
                                      const GraphViewer& graph_viewer) {
  Ort::ConstValueInfo vi(api_value_info);
  std::string api_initializer_name = vi.GetName();

  // Check external initializer info (if any).
  Ort::ExternalInitializerInfo api_ext_info{nullptr};
  auto external_status = vi.GetExternalInitializerInfo(api_ext_info);

  std::unique_ptr<ExternalDataInfo> ext_info = nullptr;
  bool has_ext_info = graph_viewer.GetGraph().GetExternalInitializerInfo(api_initializer_name, ext_info, true);

  if (has_ext_info) {
    ASSERT_NE(api_ext_info, nullptr);
    const std::basic_string<ORTCHAR_T> api_ext_file_path = api_ext_info.GetFilePath();
    int64_t api_ext_file_offset = api_ext_info.GetFileOffset();
    size_t api_ext_byte_size = api_ext_info.GetByteSize();

    ASSERT_EQ(PathString(api_ext_file_path), ext_info->GetRelPath());
    ASSERT_EQ(api_ext_file_offset, static_cast<int64_t>(ext_info->GetOffset()));
    ASSERT_EQ(api_ext_byte_size, ext_info->GetLength());
  } else {
    ASSERT_EQ(api_ext_info, nullptr);
    ASSERT_FALSE(utils::HasExternalDataInFile(*tensor_proto));
  }

  Ort::ConstValue api_initializer_value;
  ASSERT_ORTSTATUS_OK(vi.GetInitializer(api_initializer_value));
  ASSERT_NE(api_initializer_value, nullptr);

  // Check initializer type.
  const ONNX_NAMESPACE::TypeProto type_proto = utils::TypeProtoFromTensorProto(*tensor_proto);
  auto type_info = OrtTypeInfo::FromTypeProto(type_proto);

  Ort::ConstTypeInfo api_type_info = vi.TypeInfo();
  CheckTypeInfo(api_type_info, type_info.get());
}

static void CheckInitializerValueInfosCApi(gsl::span<Ort::ConstValueInfo> initializer_value_infos,
                                           const InitializedTensorSet& initializer_tensor_protos,
                                           const GraphViewer& graph_viewer) {
  for (size_t i = 0; i < initializer_value_infos.size(); i++) {
    Ort::ConstValueInfo vi(initializer_value_infos[i]);
    std::string api_initializer_name = vi.GetName();

    auto tensor_proto_iter = initializer_tensor_protos.find(api_initializer_name);
    ASSERT_NE(tensor_proto_iter, initializer_tensor_protos.end());

    const ONNX_NAMESPACE::TensorProto* tensor_proto = tensor_proto_iter->second;
    ASSERT_NE(tensor_proto, nullptr);
    CheckInitializerValueInfo(vi, tensor_proto, graph_viewer);
  }
}

// Checks that the OrtValueInfos obtained from the public C API are "equivalent" to the NodeArgs
// in the original graph.
static void CheckValueInfosCApi(const GraphViewer& graph_viewer, gsl::span<Ort::ConstValueInfo> value_infos,
                                gsl::span<const NodeArg* const> node_args) {
  ASSERT_EQ(value_infos.size(), node_args.size());
  const auto& graph_viewer_inputs = graph_viewer.GetInputsIncludingInitializers();
  const auto& graph_viewer_outputs = graph_viewer.GetOutputs();

  for (size_t i = 0; i < value_infos.size(); i++) {
    const NodeArg* node_arg = node_args[i];
    Ort::ConstValueInfo vi(value_infos[i]);

    if (node_arg->Exists()) {
      const auto& value_name = node_arg->Name();
      std::string api_name = vi.GetName();
      ASSERT_EQ(std::string(api_name), value_name);

      bool is_graph_input = std::any_of(graph_viewer_inputs.begin(), graph_viewer_inputs.end(),
                                        [&node_arg](const NodeArg* graph_input) {
                                          return node_arg->Name() == graph_input->Name();
                                        });

      bool is_graph_output = std::any_of(graph_viewer_outputs.begin(), graph_viewer_outputs.end(),
                                         [&node_arg](const NodeArg* graph_output) {
                                           return node_arg->Name() == graph_output->Name();
                                         });
      bool is_const_initializer = false;
      OrtValue initializer_value;
      const ONNX_NAMESPACE::TensorProto* initializer = graph_viewer.GetGraph().GetInitializer(value_name,
                                                                                              initializer_value,
                                                                                              is_const_initializer,
                                                                                              /*check_outer_scope*/ true);
      bool can_override_initializer = graph_viewer.CanOverrideInitializer();

      bool api_is_req_graph_input = vi.IsRequiredGraphInput();
      bool api_is_opt_graph_input = vi.IsOptionalGraphInput();
      ASSERT_EQ(api_is_req_graph_input, is_graph_input && (initializer == nullptr));
      ASSERT_EQ(api_is_opt_graph_input, can_override_initializer && (initializer != nullptr) && !is_const_initializer);

      bool api_is_graph_output = vi.IsGraphOutput();
      ASSERT_EQ(api_is_graph_output, is_graph_output);

      bool is_outer_scope = graph_viewer.GetGraph().IsOuterScopeValue(node_arg->Name());
      bool api_is_outer_scope = vi.IsFromOuterScope();
      ASSERT_EQ(api_is_outer_scope, is_outer_scope);

      bool api_is_const_initializer = vi.IsConstantInitializer();
      ASSERT_EQ(api_is_const_initializer, is_const_initializer);

      if (is_const_initializer || api_is_opt_graph_input) {
        CheckInitializerValueInfo(vi, initializer, graph_viewer);
      } else {
        auto node_arg_type_info = OrtTypeInfo::FromTypeProto(*node_arg->TypeAsProto());
        Ort::ConstTypeInfo api_type_info = vi.TypeInfo();
        CheckTypeInfo(api_type_info, node_arg_type_info.get());
      }

      CheckValueInfoProducer(graph_viewer, vi, node_arg);
      CheckValueInfoConsumers(graph_viewer, vi, node_arg);
    } else {
      ASSERT_EQ(vi, nullptr);  // A missing optional input has a null OrtValueInfo.
    }
  }
}

// Checks the Graph_GetGraphView C API
static void CheckGetSubGraph(const OrtGraph& api_graph) {
  Ort::ConstGraph ort_graph{&api_graph};
  // Get all the nodes
  std::vector<Ort::ConstNode> nodes = ort_graph.GetNodes();

  // Select a half of nodes to create a OrtGraph
  size_t num_selected_nodes = std::max((nodes.size() >> 1), (size_t)1);
  std::vector<Ort::ConstNode> selected_nodes(num_selected_nodes);

  for (size_t i = 0; i < num_selected_nodes; i++) {
    selected_nodes[i] = nodes[i];
  }

  Ort::Graph sub_graph = ort_graph.GetGraphView(selected_nodes);

  // Convert OrtGraph/GraphViewer to ModelProto and dump it to disk.
  // If the GraphViewer associated with the OrtGraph somehow is incorrect, GraphViewerToProto() will throw.
  const GraphViewer& sub_graph_viewer = EpGraph::ToInternal(sub_graph)->GetGraphViewer();
  std::unique_ptr<Model> model = std::make_unique<Model>(sub_graph_viewer.Name(), true, sub_graph_viewer.GetGraph().GetLogger());
  auto model_proto = std::make_unique<ONNX_NAMESPACE::ModelProto>(model->ToProto());
  GraphViewerToProto(sub_graph_viewer, *model_proto->mutable_graph(), true, true, static_cast<ExecutionOrder>(1));
  model_proto->set_ir_version(ONNX_NAMESPACE::Version::IR_VERSION);

  auto graph_name = ort_graph.GetName();
  std::string name = graph_name;
  name += "_half.onnx";

  // Dump the graph for debugging
  // std::fstream dump(name, std::ios::out | std::ios::trunc | std::ios::binary);
  // model_proto->SerializeToOstream(&dump);
}

static void CheckSubGraphTopoSort(const OrtGraph& api_graph) {
  /*
   * topk_and_multiple_graph_outputs.onnx:
   *
   * "input" ---> TopK ---
   *                     |---> "scores"
   *                     |--- Less ---> "Less_output_0"
   *                     |--- Div ---> "Div_output_0"
   *                     |--- Mod ---> "labels"
   */

  Ort::ConstGraph ort_graph{&api_graph};
  auto nodes = ort_graph.GetNodes();

  // Select three nodes from four nodes to create a OrtGraph
  size_t num_selected_nodes = 3;
  std::vector<Ort::ConstNode> selected_nodes(num_selected_nodes);

  // The subgraph contains Less, Div and Mod ops.
  selected_nodes[0] = nodes[1];
  selected_nodes[1] = nodes[2];
  selected_nodes[2] = nodes[3];

  Ort::Graph sub_graph = ort_graph.GetGraphView(selected_nodes);

  // When doing Kahns's Topo sort, it will try to get the producer node outside of the subgraph,
  // i.e. auto producer_info = input.GetProducerNode().
  // Here is to check that Topo sort's implementation will return nullptr for the outside node and won't hit assert.
  std::vector<Ort::ConstNode> nodes_with_priority;
  Ort::Status status(KahnsTopologicalSort(
      *sub_graph,
      [&](const OrtNode* node) {
        size_t node_id = 0;
        Ort::Status status(Ort::GetApi().Node_GetId(node, &node_id));
        ORT_ENFORCE(status.IsOK());

        nodes_with_priority.push_back(Ort::ConstNode(node));
      },
      PriorityNodeCompare()));
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
}

// Checks the Graph_GetGraphView C API
static void CheckGetSubGraphForSpecificModel(const OrtGraph& api_graph) {
  /*
   * topk_and_multiple_graph_outputs.onnx:
   *
   * "input" ---> TopK ---
   *                     |---> "scores"
   *                     |--- Less ---> "Less_output_0"
   *                     |--- Div ---> "Div_output_0"
   *                     |--- Mod ---> "labels"
   */

  Ort::ConstGraph ort_graph{&api_graph};

  // The node order returning from Graph_GetNumNodes() is using ORT's default topological sort.
  // For this model, the node order in onnx GraphProto is not the same as the node order in "nodes",
  // So here we sort OrtGraph with a custom Kahn's topological sorting algorithm.
  // i.e.
  // onnx GraphProto:     TopK, Less, Div, Mod
  // Graph_GetNumNodes(): TopK, Mode, Div, Less
  // priority-based sort: TopK, Less, Div, Mod
  std::vector<Ort::ConstNode> nodes;
  Ort::Status status(KahnsTopologicalSort(
      api_graph,
      [&](const OrtNode* node) {
        size_t node_id = 0;
        Ort::Status status(Ort::GetApi().Node_GetId(node, &node_id));
        ORT_ENFORCE(status.IsOK());

        nodes.push_back(Ort::ConstNode(node));
      },
      PriorityNodeCompare()));
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();

  // Select three nodes from four nodes to create a OrtGraph
  size_t num_selected_nodes = 3;
  std::vector<Ort::ConstNode> selected_nodes(num_selected_nodes);

  for (size_t i = 0; i < num_selected_nodes; i++) {
    selected_nodes[i] = nodes[i];
  }

  /*
   * After calling Graph_GetGraphView(), the graph should be:
   *
   * "input" ---> TopK ---
   *                     |---> "scores"
   *                     |---> "topk_indices"  (Note: This output will be consumbed by node not in this subgraph)
   *                     |--- Less---> "Less_output_0"
   *                     |--- Div ---> "Div_output_0"
   */
  Ort::Graph sub_graph = ort_graph.GetGraphView(selected_nodes);
  const GraphViewer& sub_graph_viewer = EpGraph::ToInternal(sub_graph)->GetGraphViewer();

  ASSERT_EQ(sub_graph.GetNodes().size(), 3);

  ASSERT_EQ(sub_graph_viewer.GetInputs().size(), 1);
  const auto* input = sub_graph_viewer.GetInputs()[0];
  ASSERT_TRUE(input->Name() == "input");

  ASSERT_EQ(sub_graph_viewer.GetOutputs().size(), 4);
  const auto* output_1 = sub_graph_viewer.GetOutputs()[0];
  ASSERT_TRUE(output_1->Name() == "scores");
  const auto* output_2 = sub_graph_viewer.GetOutputs()[1];
  ASSERT_TRUE(output_2->Name() == "topk_indices");
  const auto* output_3 = sub_graph_viewer.GetOutputs()[2];
  ASSERT_TRUE(output_3->Name() == "Less_output_0");
  const auto* output_4 = sub_graph_viewer.GetOutputs()[3];
  ASSERT_TRUE(output_4->Name() == "Div_17_output_0");

  // Convert OrtGraph/GraphViewer to ModelProto and dump it to disk.
  // If the GraphViewer associated with the OrtGraph somehow is incorrect, GraphViewerToProto() will throw.
  std::unique_ptr<Model> model = std::make_unique<Model>(sub_graph_viewer.Name(), true, sub_graph_viewer.GetGraph().GetLogger());
  auto model_proto = std::make_unique<ONNX_NAMESPACE::ModelProto>(model->ToProto());
  GraphViewerToProto(sub_graph_viewer, *model_proto->mutable_graph(), true, true, static_cast<ExecutionOrder>(1));
  model_proto->set_ir_version(ONNX_NAMESPACE::Version::IR_VERSION);

  // Test the case where the subgraph equals to srouce graph
  num_selected_nodes = 4;
  selected_nodes.resize(num_selected_nodes);

  for (size_t i = 0; i < num_selected_nodes; i++) {
    selected_nodes[i] = nodes[i];
  }

  sub_graph = ort_graph.GetGraphView(selected_nodes);
  const GraphViewer& new_sub_graph_viewer = EpGraph::ToInternal(sub_graph)->GetGraphViewer();

  ASSERT_EQ(sub_graph.GetNodes().size(), 4);

  ASSERT_EQ(new_sub_graph_viewer.GetInputs().size(), 1);
  input = new_sub_graph_viewer.GetInputs()[0];
  ASSERT_TRUE(input->Name() == "input");

  ASSERT_EQ(new_sub_graph_viewer.GetOutputs().size(), 4);
  output_1 = new_sub_graph_viewer.GetOutputs()[0];
  ASSERT_TRUE(output_1->Name() == "scores");
  output_2 = new_sub_graph_viewer.GetOutputs()[1];
  ASSERT_TRUE(output_2->Name() == "Less_output_0");
  output_3 = new_sub_graph_viewer.GetOutputs()[2];
  ASSERT_TRUE(output_3->Name() == "Div_17_output_0");
  output_4 = new_sub_graph_viewer.GetOutputs()[3];
  ASSERT_TRUE(output_4->Name() == "labels");

  // Convert OrtGraph/GraphViewer to ModelProto and dump it to disk.
  // If the GraphViewer associated with the OrtGraph somehow is incorrect, GraphViewerToProto() will throw.
  model = std::make_unique<Model>(new_sub_graph_viewer.Name(), true, new_sub_graph_viewer.GetGraph().GetLogger());
  model_proto = std::make_unique<ONNX_NAMESPACE::ModelProto>(model->ToProto());
  GraphViewerToProto(new_sub_graph_viewer, *model_proto->mutable_graph(), true, true, static_cast<ExecutionOrder>(1));
  model_proto->set_ir_version(ONNX_NAMESPACE::Version::IR_VERSION);

  // Dump the graph for debugging
  // auto graph_name = ort_graph.GetName();
  // std::string name = graph_name;
  // name += "_half.onnx";
  // std::fstream dump(name, std::ios::out | std::ios::trunc | std::ios::binary);
  // model_proto->SerializeToOstream(&dump);

  CheckSubGraphTopoSort(api_graph);
}

static void CheckGraphWithDFSTraversal(const GraphViewer& graph_viewer) {
  std::vector<NodeIndex> node_indices = graph_viewer.GetNodesInTopologicalOrder(ExecutionOrder::DEFAULT);
  for (const auto& node_idx : node_indices) {
    const Node* node = graph_viewer.GetNode(node_indices[node_idx]);

    // Check node subgraphs
    std::unordered_map<std::string, gsl::not_null<const Graph*>> node_subgraphs_map =
        node->GetAttributeNameToSubgraphMap();

    if (!node_subgraphs_map.empty()) {
      for (const auto& name_subgraph : node_subgraphs_map) {
        auto subgraph_viewer = std::make_unique<GraphViewer>(*name_subgraph.second);
        CheckGraphWithDFSTraversal(*subgraph_viewer);
      }
    }
  }

  std::unique_ptr<EpGraph> ep_graph = nullptr;
  ORT_ENFORCE(EpGraph::Create(graph_viewer, ep_graph, true).IsOK());

  if (graph_viewer.ParentNode()) {
    const OrtNode* parent_node = nullptr;
    ORT_ENFORCE(ep_graph->GetParentNode(parent_node).IsOK());
    ASSERT_NE(parent_node, nullptr);
  }
}

// Checks that the contents of the original GraphViewer matches the contents of the OrtGraph.
// Uses the public C APIs to traverse the OrtGraph.
static void CheckGraphCApi(const GraphViewer& graph_viewer, const OrtGraph& api_graph) {
  auto ort_cxx_graph = Ort::ConstGraph(&api_graph);
  // Check the path to model.
  const std::filesystem::path& model_path = graph_viewer.ModelPath();
  const auto api_model_path = ort_cxx_graph.GetModelPath();
  ASSERT_EQ(PathString(api_model_path), PathString(model_path.c_str()));
  // Check the model metadata
  Ort::AllocatorWithDefaultOptions default_allocator;
  auto ort_cxx_model_metadat = ort_cxx_graph.GetModelMetadata();
  auto& model = graph_viewer.GetGraph().GetModel();
  ASSERT_EQ(std::strcmp(ort_cxx_model_metadat.GetProducerNameAllocated(default_allocator).get(), model.ProducerName().c_str()), 0);
  ASSERT_EQ(std::strcmp(ort_cxx_model_metadat.GetGraphNameAllocated(default_allocator).get(), model.MainGraph().Name().c_str()), 0);
  ASSERT_EQ(std::strcmp(ort_cxx_model_metadat.GetDomainAllocated(default_allocator).get(), model.Domain().c_str()), 0);
  ASSERT_EQ(std::strcmp(ort_cxx_model_metadat.GetDescriptionAllocated(default_allocator).get(), model.DocString().c_str()), 0);
  ASSERT_EQ(std::strcmp(ort_cxx_model_metadat.GetGraphDescriptionAllocated(default_allocator).get(), model.GraphDocString().c_str()), 0);
  ASSERT_EQ(ort_cxx_model_metadat.GetVersion(), model.ModelVersion());
  auto model_meta_data = model.MetaData();
  for (auto& [k, v] : model_meta_data) {
    ASSERT_EQ(std::strcmp(ort_cxx_model_metadat.LookupCustomMetadataMapAllocated(k.c_str(), default_allocator).get(), v.c_str()), 0)
        << " key=" << k << "; value=" << v;
  }
  // Check graph inputs.
  const auto& graph_input_node_args = graph_viewer.GetInputsIncludingInitializers();

  std::vector<Ort::ConstValueInfo> api_graph_inputs = ort_cxx_graph.GetInputs();
  ASSERT_EQ(api_graph_inputs.size(), graph_input_node_args.size());

  CheckValueInfosCApi(graph_viewer, api_graph_inputs, graph_input_node_args);

  // Check graph outputs.
  const auto& graph_output_node_args = graph_viewer.GetOutputs();

  std::vector<Ort::ConstValueInfo> api_graph_outputs = ort_cxx_graph.GetOutputs();
  ASSERT_EQ(api_graph_outputs.size(), graph_output_node_args.size());

  CheckValueInfosCApi(graph_viewer, api_graph_outputs, graph_output_node_args);

  // Check graph initializers
  const auto& graph_initializers = graph_viewer.GetAllInitializedTensors();

  std::vector<Ort::ConstValueInfo> api_initializers = ort_cxx_graph.GetInitializers();
  ASSERT_EQ(api_initializers.size(), graph_initializers.size());
  CheckInitializerValueInfosCApi(api_initializers, graph_initializers, graph_viewer);

  // Check if it has a parent node.
  const Node* parent_node = graph_viewer.ParentNode();
  const bool has_parent_node = parent_node != nullptr;
  Ort::ConstNode api_parent_node = ort_cxx_graph.GetParentNode();
  const bool api_has_parent_node = api_parent_node != nullptr;
  ASSERT_EQ(api_has_parent_node, has_parent_node);

  if (has_parent_node) {
    CheckNode(parent_node, api_parent_node);
  }

  // Check all nodes.
  std::vector<Ort::ConstNode> api_nodes = ort_cxx_graph.GetNodes();
  ASSERT_EQ(api_nodes.size(), graph_viewer.NumberOfNodes());

  std::vector<NodeIndex> node_indices = graph_viewer.GetNodesInTopologicalOrder(ExecutionOrder::DEFAULT);
  for (size_t node_idx = 0; node_idx < api_nodes.size(); node_idx++) {
    // Check basic node properties.
    const Node* node = graph_viewer.GetNode(node_indices[node_idx]);
    Ort::ConstNode api_node = api_nodes[node_idx];
    CheckNode(node, api_node);

    const int api_since_version = api_node.GetSinceVersion();
    ASSERT_EQ(api_since_version, node->SinceVersion());

    // Check node inputs
    const auto input_node_args = node->InputDefs();

    std::vector<Ort::ConstValueInfo> api_node_inputs = api_node.GetInputs();
    ASSERT_EQ(api_node_inputs.size(), input_node_args.size());
    CheckValueInfosCApi(graph_viewer, api_node_inputs, input_node_args);

    // Check node outputs
    const auto output_node_args = node->OutputDefs();
    std::vector<Ort::ConstValueInfo> api_node_outputs = api_node.GetOutputs();
    ASSERT_EQ(api_node_outputs.size(), output_node_args.size());
    CheckValueInfosCApi(graph_viewer, api_node_outputs, output_node_args);

    // Check node attributes
    const auto& node_attrs = node->GetAttributes();

    if (!node_attrs.empty()) {
      std::vector<Ort::ConstOpAttr> api_node_attributes = api_node.GetAttributes();

      size_t attr_idx = 0;
      for (const auto& node_attr : node_attrs) {
        auto api_node_attr = api_node_attributes[attr_idx];
        ASSERT_NE(api_node_attr, nullptr);

        auto status = api_node.GetAttributeByName(node_attr.first, api_node_attr);
        ASSERT_TRUE(status.IsOK());
        ASSERT_NE(api_node_attr, nullptr);

        auto api_node_attr_name = api_node_attr.GetName();
        ASSERT_EQ(api_node_attr_name, node_attr.first);

        // XXX: Investigate why not
        // It's possible that the type is defined in ONNX::AttributeProto_AttributeType but not in OrtOpAttrType, since the two are not in a 1:1 mapping.
        // In such cases, OpAttr_GetType will return a non-null status, and we simply skip the check here.
        // TODO: Once we add support for ORT_OP_ATTR_TENSOR, we should be able to just fail if OpAttr_GetType
        // returns an error.
        OrtOpAttrType api_node_attr_type = api_node_attr.GetType();

        ONNX_NAMESPACE::AttributeProto_AttributeType node_attr_type = node_attr.second.type();
        switch (node_attr_type) {
          case ONNX_NAMESPACE::AttributeProto_AttributeType::AttributeProto_AttributeType_UNDEFINED: {
            ASSERT_EQ(api_node_attr_type, OrtOpAttrType::ORT_OP_ATTR_UNDEFINED);
            break;
          }
          case ONNX_NAMESPACE::AttributeProto_AttributeType::AttributeProto_AttributeType_INT: {
            ASSERT_EQ(api_node_attr_type, OrtOpAttrType::ORT_OP_ATTR_INT);
            break;
          }
          case ONNX_NAMESPACE::AttributeProto_AttributeType::AttributeProto_AttributeType_INTS: {
            ASSERT_EQ(api_node_attr_type, OrtOpAttrType::ORT_OP_ATTR_INTS);
            break;
          }
          case ONNX_NAMESPACE::AttributeProto_AttributeType::AttributeProto_AttributeType_FLOAT: {
            ASSERT_EQ(api_node_attr_type, OrtOpAttrType::ORT_OP_ATTR_FLOAT);
            break;
          }
          case ONNX_NAMESPACE::AttributeProto_AttributeType::AttributeProto_AttributeType_FLOATS: {
            ASSERT_EQ(api_node_attr_type, OrtOpAttrType::ORT_OP_ATTR_FLOATS);
            break;
          }
          case ONNX_NAMESPACE::AttributeProto_AttributeType::AttributeProto_AttributeType_STRING: {
            ASSERT_EQ(api_node_attr_type, OrtOpAttrType::ORT_OP_ATTR_STRING);
            break;
          }
          case ONNX_NAMESPACE::AttributeProto_AttributeType::AttributeProto_AttributeType_STRINGS: {
            ASSERT_EQ(api_node_attr_type, OrtOpAttrType::ORT_OP_ATTR_STRINGS);
            break;
          }
          case ONNX_NAMESPACE::AttributeProto_AttributeType::AttributeProto_AttributeType_GRAPH: {
            ASSERT_EQ(api_node_attr_type, OrtOpAttrType::ORT_OP_ATTR_GRAPH);
            break;
          }
          case ONNX_NAMESPACE::AttributeProto_AttributeType::AttributeProto_AttributeType_TENSOR: {
            ASSERT_EQ(api_node_attr_type, OrtOpAttrType::ORT_OP_ATTR_TENSOR);
            break;
          }
          default:
            // The unsupported type should be skipped by 'continue' above. It's unexpected so we force test to fail.
            FAIL() << "The attribute type is not in AttributeProto_AttributeType and this case shouldn't be hit.";
        }
        attr_idx++;
      }
    }

    // Check node subgraphs
    std::unordered_map<std::string, gsl::not_null<const Graph*>> node_subgraphs_map =
        node->GetAttributeNameToSubgraphMap();

    if (!node_subgraphs_map.empty()) {
      // Check node's implicit inputs to its subgraph nodes.
      const auto implicit_input_node_args = node->ImplicitInputDefs();

      std::vector<Ort::ConstValueInfo> api_node_implicit_inputs = api_node.GetImplicitInputs();
      ASSERT_EQ(api_node_implicit_inputs.size(), implicit_input_node_args.size());
      CheckValueInfosCApi(graph_viewer, api_node_implicit_inputs, implicit_input_node_args);

      // Recursively check subgraphs.
      std::vector<Ort::AttrNameSubgraph> api_node_subgraphs = api_node.GetSubgraphs();
      ASSERT_EQ(api_node_subgraphs.size(), node_subgraphs_map.size());

      for (const auto& name_subgraph : api_node_subgraphs) {
        auto hit = node_subgraphs_map.find(name_subgraph.attr_name);
        ASSERT_NE(node_subgraphs_map.end(), hit);
        auto subgraph_viewer = std::make_unique<GraphViewer>(*hit->second);
        CheckGraphCApi(*subgraph_viewer, *name_subgraph.sub_graph);
      }
    }
  }

  // Check creating an OrtGraph from a subset of nodes in an OrtGraph
  CheckGetSubGraph(api_graph);
}

}  // namespace test
}  // namespace onnxruntime
