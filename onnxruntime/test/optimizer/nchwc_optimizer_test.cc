// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "core/graph/model.h"
#include "core/graph/onnx_protobuf.h"
#include "core/mlas/inc/mlas.h"
#include "core/optimizer/nchwc_transformer.h"
#include "core/session/environment.h"
#include "core/session/inference_session.h"
#include "core/framework/tensorprotoutils.h"
#include "test/compare_ortvalue.h"
#include "test/test_environment.h"
#include "test/unittest_util/framework_test_utils.h"
#include "test/util/include/asserts.h"
#include "test/util/include/inference_session_wrapper.h"
#include <array>
#include <cmath>
#include <limits>

#include "gtest/gtest.h"

namespace onnxruntime {
namespace test {

struct NchwcTestHelper {
  NchwcTestHelper(Graph& graph) : graph_(graph), fill_value_(0), per_sample_tolerance_(0.0) {
  }

  template <typename T>
  NodeArg* MakeInput(const std::vector<int64_t>& shape, const ONNX_NAMESPACE::TypeProto& type_proto) {
    OrtValue input_value;
    CreateMLValue<T>(TestCPUExecutionProvider()->CreatePreferredAllocators()[0], shape,
                     FillRandomData<T>(shape), &input_value);
    std::string name = graph_.GenerateNodeArgName("input");
    feeds_.insert(std::make_pair(name, input_value));

    return &graph_.GetOrCreateNodeArg(name, &type_proto);
  }

  template <typename T>
  NodeArg* MakeInput(const std::vector<int64_t>& shape) {
    ONNX_NAMESPACE::TypeProto type_proto;
    type_proto.mutable_tensor_type()->set_elem_type(utils::ToTensorProtoElementType<T>());

    for (auto& dim : shape) {
      type_proto.mutable_tensor_type()->mutable_shape()->add_dim()->set_dim_value(dim);
    }

    return MakeInput<T>(shape, type_proto);
  }

  NodeArg* MakeOutput() {
    std::string name = graph_.GenerateNodeArgName("output");
    output_names_.push_back(name);
    return &graph_.GetOrCreateNodeArg(name, nullptr);
  }

  NodeArg* MakeIntermediate() {
    std::string name = graph_.GenerateNodeArgName("node");
    return &graph_.GetOrCreateNodeArg(name, nullptr);
  }

  template <typename T>
  NodeArg* MakeInitializer(const std::vector<int64_t>& shape, const std::vector<T>& data) {
    std::string name = graph_.GenerateNodeArgName("constant");
    ONNX_NAMESPACE::TensorProto tensor_proto;
    tensor_proto.set_name(name);
    tensor_proto.set_data_type(utils::ToTensorProtoElementType<T>());
    utils::SetRawDataInTensorProto(tensor_proto, data.data(), data.size() * sizeof(T));

    for (auto& dim : shape) {
      tensor_proto.add_dims(dim);
    }

    graph_.AddInitializedTensor(tensor_proto);

    return &graph_.GetOrCreateNodeArg(name, nullptr);
  }

  NodeArg* MakeInitializer(const std::vector<int64_t>& shape) {
    return MakeInitializer<float>(shape, FillRandomData<float>(shape));
  }

  template <typename T>
  NodeArg* Make1DInitializer(const std::vector<T>& data) {
    return MakeInitializer({static_cast<int64_t>(data.size())}, data);
  }

  Node& AddNode(const std::string& op_type,
                const std::vector<NodeArg*>& input_args,
                const std::vector<NodeArg*>& output_args,
                const std::string& domain = kOnnxDomain) {
    return graph_.AddNode(graph_.GenerateNodeName("node"),
                          op_type,
                          "description",
                          input_args,
                          output_args,
                          nullptr,
                          domain);
  }

  Node& AddConvNode(NodeArg* input_arg, NodeArg* output_arg, const std::vector<int64_t>& weights_shape, bool no_bias = false) {
    auto* weights_arg = MakeInitializer(weights_shape);
    std::vector<NodeArg*> input_args{input_arg, weights_arg};
    if (!no_bias) {
      auto* biases_arg = MakeInitializer({weights_shape[0]});
      input_args.push_back(biases_arg);
    }
    return AddNode("Conv", input_args, {output_arg});
  }

  Node& AddClipNode(NodeArg* input_arg, NodeArg* output_arg, float min, float max) {
    int opset_version = graph_.DomainToVersionMap().find(kOnnxDomain)->second;
    std::vector<NodeArg*> input_args{input_arg};
    if (opset_version >= 11) {
      input_args.push_back(Make1DInitializer<float>({min}));
      input_args.push_back(Make1DInitializer<float>({max}));
    }
    auto& node = AddNode("Clip", input_args, {output_arg});
    if (opset_version < 11) {
      node.AddAttribute("min", min);
      node.AddAttribute("max", max);
    }
    return node;
  }

  Node& AddTransposeNode(NodeArg* input_arg, NodeArg* output_arg, const std::vector<int64_t>& perm) {
    auto& node = AddNode("Transpose", {input_arg}, {output_arg});
    node.AddAttribute("perm", perm);
    return node;
  }

  Node& AddTransposeToNchwNode(NodeArg* input_arg, NodeArg* output_arg) {
    return AddTransposeNode(input_arg, output_arg, {0, 3, 1, 2});
  }

  Node& AddTransposeToNhwcNode(NodeArg* input_arg, NodeArg* output_arg) {
    return AddTransposeNode(input_arg, output_arg, {0, 2, 3, 1});
  }

  Node& AddTransposeToCnhwNode(NodeArg* input_arg, NodeArg* output_arg) {
    return AddTransposeNode(input_arg, output_arg, {1, 0, 2, 3});
  }

  template <typename T>
  std::vector<T> FillRandomData(size_t count) {
    constexpr int min_fill_value = -23;
    constexpr int max_fill_value = 23;

    std::vector<T> random_data;
    random_data.resize(count);
    for (size_t n = 0; n < count; n++) {
      random_data[n] = static_cast<T>(fill_value_);
      fill_value_++;
      if (fill_value_ == max_fill_value) {
        fill_value_ = min_fill_value;
      }
    }
    return random_data;
  }

  template <typename T>
  std::vector<T> FillRandomData(const std::vector<int64_t>& shape) {
    int64_t num_elements = std::accumulate(shape.begin(), shape.end(), int64_t(1), std::multiplies<int64_t>{});
    return FillRandomData<T>(static_cast<size_t>(num_elements));
  }

  Graph& graph_;
  NameMLValMap feeds_;
  std::vector<std::string> output_names_;
  int fill_value_;
  double per_sample_tolerance_;
};

void NchwcOptimizerTester(const std::function<void(NchwcTestHelper& helper)>& build_test_case,
                          const std::function<void(InferenceSessionWrapper& session)>& check_nchwc_graph,
                          int opset_version = 13,
                          const std::function<void(const Graph& graph)>& check_pre_optimization_graph = nullptr) {
  // Ignore the test if NCHWc is not supported by the platform.
  if (MlasNchwcGetBlockSize() <= 1) {
    return;
  }

  // Build the model for this test.
  std::unordered_map<std::string, int> domain_to_version;
  domain_to_version[kOnnxDomain] = opset_version;
  domain_to_version[kMSDomain] = 1;
  Model model("nchwc", false, ModelMetaData(), PathString(), IOnnxRuntimeOpSchemaRegistryList(),
              domain_to_version, {}, DefaultLoggingManager().DefaultLogger());
  NchwcTestHelper helper(model.MainGraph());
  build_test_case(helper);
  ASSERT_STATUS_OK(model.MainGraph().Resolve());

  if (check_pre_optimization_graph) {
    check_pre_optimization_graph(model.MainGraph());
  }

  // Serialize the model to a string.
  std::string model_data;
  model.ToProto().SerializeToString(&model_data);

  auto run_model = [&](TransformerLevel level, std::vector<OrtValue>& fetches) {
    SessionOptions session_options;
    session_options.graph_optimization_level = level;
    session_options.session_logid = "NchwcOptimizerTests";
    InferenceSessionWrapper session{session_options, GetEnvironment()};
    ASSERT_STATUS_OK(session.Load(model_data.data(), static_cast<int>(model_data.size())));
    ASSERT_STATUS_OK(session.FilterEnabledOptimizers({"NhwcTransformer"}));
    ASSERT_STATUS_OK(session.Initialize());

    RunOptions run_options;
    ASSERT_STATUS_OK(session.Run(run_options, helper.feeds_, helper.output_names_, &fetches));

    if (level == TransformerLevel::Level3) {
      check_nchwc_graph(session);
    }
  };

  std::vector<OrtValue> level2_fetches;
  run_model(TransformerLevel::Level2, level2_fetches);

  std::vector<OrtValue> level3_fetches;
  run_model(TransformerLevel::Level3, level3_fetches);

  size_t num_outputs = level2_fetches.size();
  ASSERT_EQ(num_outputs, level3_fetches.size());

  for (size_t i = 0; i < num_outputs; i++) {
    double relative_per_sample_tolerance = 0.0;
    std::pair<COMPARE_RESULT, std::string> ret =
        CompareOrtValue(level3_fetches[i],
                        level2_fetches[i],
                        helper.per_sample_tolerance_,
                        relative_per_sample_tolerance,
                        false);
    EXPECT_EQ(ret.first, COMPARE_RESULT::SUCCESS) << ret.second;
  }
}

#ifndef DISABLE_CONTRIB_OPS

TEST(NchwcOptimizerTests, UpsampleRejectsOutputDimensionOverflow) {
  const auto channels = static_cast<int64_t>(MlasNchwcGetBlockSize());
  if (channels <= 1) {
    GTEST_SKIP() << "NCHWc is not supported on this platform.";
  }

  constexpr auto error = "NCHWc Upsample output dimension overflows int64";
  for (int axis : {2, 3}) {
    for (bool dynamic : {false, true}) {
      SCOPED_TRACE(::testing::Message() << "axis=" << axis << ", dynamic=" << dynamic);
      const std::unordered_map<std::string, int> domain_to_version{{kOnnxDomain, 18}, {kMSNchwcDomain, 1}};
      Model model("nchwc_upsample_overflow", false, {}, {}, {}, domain_to_version, {},
                  DefaultLoggingManager().DefaultLogger(), ModelOptions(true, true));
      Graph& graph = model.MainGraph();
      NchwcTestHelper helper(graph);

      // An empty batch tests shape validation without performing any upsampling.
      const std::vector<int64_t> shape{0, channels, 2, 2};
      ONNX_NAMESPACE::TypeProto type;
      auto& tensor_type = *type.mutable_tensor_type();
      tensor_type.set_elem_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT);
      for (int64_t dim : shape) {
        tensor_type.mutable_shape()->add_dim()->set_dim_value(dim);
      }
      if (dynamic) {
        tensor_type.mutable_shape()->mutable_dim(axis)->set_dim_param("spatial");
      }

      auto* input = helper.MakeInput<float>(shape, type);
      Node& upsample = helper.AddNode("Upsample", {input}, {helper.MakeOutput()}, kMSNchwcDomain);
      std::vector<int64_t> scales{1, 1, 1, 1};
      scales[axis] = std::numeric_limits<int64_t>::max();
      upsample.AddAttribute("scales", scales);

      if (!dynamic) {
        EXPECT_STATUS_NOT_OK_AND_HAS_SUBSTR(graph.Resolve(), error);
        continue;
      }

      ASSERT_STATUS_OK(graph.Resolve());
      SessionOptions options;
      options.graph_optimization_level = TransformerLevel::Default;
      InferenceSessionWrapper session{options, GetEnvironment()};
      const auto data = model.ToProto().SerializeAsString();
      ASSERT_STATUS_OK(session.Load(data.data(), static_cast<int>(data.size())));
      ASSERT_STATUS_OK(session.Initialize());
      std::vector<OrtValue> fetches;
      EXPECT_STATUS_NOT_OK_AND_HAS_SUBSTR(session.Run(RunOptions{}, helper.feeds_, helper.output_names_, &fetches), error);
    }
  }
}

TEST(NchwcOptimizerTests, ConvWithZeroOutputChannelsIsNotTransformed) {
  for (bool no_bias : {false, true}) {
    SCOPED_TRACE(no_bias ? "without bias" : "with bias");
    auto build_test_case = [&](NchwcTestHelper& helper) {
      auto* input_arg = helper.MakeInput<float>({1, 8, 5, 5});
      helper.AddConvNode(input_arg, helper.MakeOutput(), {0, 8, 1, 1}, no_bias);
    };

    auto check_nchwc_graph = [](InferenceSessionWrapper& session) {
      auto op_to_count = CountOpsInGraph(session.GetGraph());
      EXPECT_EQ(op_to_count["Conv"], 1);
      EXPECT_EQ(op_to_count["com.microsoft.nchwc.Conv"], 0);
      EXPECT_EQ(op_to_count["com.microsoft.nchwc.ReorderInput"], 0);
      EXPECT_EQ(op_to_count["com.microsoft.nchwc.ReorderOutput"], 0);
    };

    NchwcOptimizerTester(build_test_case, check_nchwc_graph, 18);
  }
}

TEST(NchwcOptimizerTests, ConvWithZeroInputChannelsIsNotTransformed) {
  if (MlasNchwcGetBlockSize() <= 1) {
    GTEST_SKIP() << "NCHWc is not supported on this platform.";
  }

  for (bool no_bias : {false, true}) {
    SCOPED_TRACE(no_bias ? "without bias" : "with bias");
    std::unordered_map<std::string, int> domain_to_version{
        {kOnnxDomain, 18}, {kMSDomain, 1}, {kMSNchwcDomain, 1}};
    Model model("nchwc_zero_input_channels", false, ModelMetaData(), PathString(), IOnnxRuntimeOpSchemaRegistryList(),
                domain_to_version, {}, DefaultLoggingManager().DefaultLogger());
    Graph& graph = model.MainGraph();
    NchwcTestHelper helper(graph);

    auto* input_arg = helper.MakeInput<float>({1, 0, 5, 5});
    auto* weights_arg = helper.MakeInitializer<float>({8, 0, 1, 1}, {});
    std::vector<NodeArg*> input_args{input_arg, weights_arg};
    if (!no_bias) {
      input_args.push_back(helper.Make1DInitializer<float>({1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f, 8.f}));
    }
    Node& conv = helper.AddNode("Conv", input_args, {helper.MakeOutput()});
    ASSERT_STATUS_OK(graph.Resolve());
    conv.SetExecutionProviderType(kCpuExecutionProvider);

    NchwcTransformer transformer;
    bool modified = false;
    ASSERT_STATUS_OK(transformer.Apply(graph, modified, DefaultLoggingManager().DefaultLogger()));
    EXPECT_FALSE(modified);

    auto op_to_count = CountOpsInGraph(graph);
    EXPECT_EQ(op_to_count["Conv"], 1);
    EXPECT_EQ(op_to_count["com.microsoft.nchwc.Conv"], 0);
    EXPECT_EQ(op_to_count["com.microsoft.nchwc.ReorderInput"], 0);
    EXPECT_EQ(op_to_count["com.microsoft.nchwc.ReorderOutput"], 0);
  }
}

TEST(NchwcOptimizerTests, BinaryInputsWithUnexpectedRankAreNotTransformed) {
  if (MlasNchwcGetBlockSize() <= 1) {
    return;
  }

  const auto run_case = [](bool mutate_first_operand) {
    SCOPED_TRACE(mutate_first_operand ? "unexpected rank on first operand" : "unexpected rank on later operand");
    std::unordered_map<std::string, int> domain_to_version{
        {kOnnxDomain, 14}, {kMSDomain, 1}, {kMSNchwcDomain, 1}};
    Model model("nchwc_rank_mismatch", false, ModelMetaData(), PathString(), IOnnxRuntimeOpSchemaRegistryList(),
                domain_to_version, {}, DefaultLoggingManager().DefaultLogger());
    NchwcTestHelper helper(model.MainGraph());

    auto* first_input = helper.MakeInput<float>({1, 3, 3, 3});
    auto* first_conv = helper.MakeIntermediate();
    helper.AddConvNode(first_input, first_conv, {3, 3, 1, 1});

    auto* later_input = helper.MakeInput<float>({1, 3, 3, 3});
    auto* later_conv = helper.MakeIntermediate();
    helper.AddConvNode(later_input, later_conv, {3, 3, 1, 1});

    Node& add_node = helper.AddNode("Add", {first_conv, later_conv}, {helper.MakeOutput()});
    const NodeIndex add_node_index = add_node.Index();
    const std::array<std::string, 2> original_add_inputs{
        add_node.InputDefs()[0]->Name(), add_node.InputDefs()[1]->Name()};

    ASSERT_STATUS_OK(model.MainGraph().Resolve());

    ONNX_NAMESPACE::TensorShapeProto unexpected_rank_shape;
    for (const int64_t dim : {1, 3, 3}) {
      unexpected_rank_shape.add_dim()->set_dim_value(dim);
    }
    (mutate_first_operand ? first_conv : later_conv)->SetShape(unexpected_rank_shape);

    for (auto& node : model.MainGraph().Nodes()) {
      node.SetExecutionProviderType(kCpuExecutionProvider);
    }

    NchwcTransformer transformer;
    bool modified = false;
    ASSERT_STATUS_OK(transformer.Apply(model.MainGraph(), modified, DefaultLoggingManager().DefaultLogger()));
    ASSERT_TRUE(modified);

    const Node* untransformed_add = model.MainGraph().GetNode(add_node_index);
    ASSERT_NE(untransformed_add, nullptr);
    EXPECT_EQ(untransformed_add->OpType(), "Add");
    ASSERT_EQ(untransformed_add->InputDefs().size(), 2u);
    EXPECT_EQ(untransformed_add->InputDefs()[0]->Name(), original_add_inputs[0]);
    EXPECT_EQ(untransformed_add->InputDefs()[1]->Name(), original_add_inputs[1]);
  };

  run_case(true);
  run_case(false);
}

TEST(NchwcOptimizerTests, ConvNchw) {
  auto test_case = [&](const std::string& activation_op_type) {
    auto build_test_case = [&](NchwcTestHelper& helper) {
      auto* input_arg = helper.MakeInput<float>({16, 3, 112, 112});
      auto* output_arg = helper.MakeOutput();

      auto* conv_output_arg = output_arg;
      if (!activation_op_type.empty()) {
        conv_output_arg = helper.MakeIntermediate();
        if (activation_op_type == "Clip") {
          helper.AddClipNode(conv_output_arg, output_arg, 0.f, 6.f);
        } else {
          helper.AddNode(activation_op_type, {conv_output_arg}, {output_arg});
        }
      }

      auto& conv_node = helper.AddConvNode(input_arg, conv_output_arg, {130, 3, 3, 3});
      conv_node.AddAttribute("pads", std::vector<int64_t>{1, 1, 1, 1});
      conv_node.AddAttribute("strides", std::vector<int64_t>{2, 2});
    };

    auto check_nchwc_graph = [&](InferenceSessionWrapper& session) {
      auto op_to_count = CountOpsInGraph(session.GetGraph());
      EXPECT_EQ(op_to_count["com.microsoft.nchwc.Conv"], 1);
      EXPECT_EQ(op_to_count["com.microsoft.nchwc.ReorderInput"], 0);
      EXPECT_EQ(op_to_count["com.microsoft.nchwc.ReorderOutput"], 1);
      if (!activation_op_type.empty()) {
        EXPECT_EQ(op_to_count[activation_op_type], 0);
      }
    };

    NchwcOptimizerTester(build_test_case, check_nchwc_graph);
  };

  std::vector<std::string> activation_op_types{"", "Relu", "LeakyRelu", "Clip"};
  for (auto& activation_op_type : activation_op_types) {
    test_case(activation_op_type);
  }
}

TEST(NchwcOptimizerTests, ConvNchwc) {
  auto test_case = [&](const std::string& activation_op_type) {
    auto build_test_case = [&](NchwcTestHelper& helper) {
      auto* input_arg = helper.MakeInput<float>({16, 64, 28, 28});
      auto* output_arg = helper.MakeOutput();

      auto* conv_output_arg = output_arg;
      if (!activation_op_type.empty()) {
        conv_output_arg = helper.MakeIntermediate();
        if (activation_op_type == "Clip") {
          helper.AddClipNode(conv_output_arg, output_arg, -6.f, 6.f);
        } else {
          helper.AddNode(activation_op_type, {conv_output_arg}, {output_arg});
        }
      }

      helper.AddConvNode(input_arg, conv_output_arg, {127, 64, 3, 3});
    };

    auto check_nchwc_graph = [&](InferenceSessionWrapper& session) {
      auto op_to_count = CountOpsInGraph(session.GetGraph());
      EXPECT_EQ(op_to_count["com.microsoft.nchwc.Conv"], 1);
      EXPECT_EQ(op_to_count["com.microsoft.nchwc.ReorderInput"], 1);
      EXPECT_EQ(op_to_count["com.microsoft.nchwc.ReorderOutput"], 1);
      if (!activation_op_type.empty()) {
        EXPECT_EQ(op_to_count[activation_op_type], 0);
      }
    };

    NchwcOptimizerTester(build_test_case, check_nchwc_graph);
  };

  std::vector<std::string> activation_op_types{"", "Relu", "LeakyRelu", "Clip"};
  for (auto& activation_op_type : activation_op_types) {
    test_case(activation_op_type);
  }
}

// ONNX decomposes HardSwish(x) into Mul(x, HardSigmoid(x)). Verify that the
// NchwcTransformer reconstructs and fuses this diamond into the preceding NCHWc
// convolution as a HardSwish activation, removing the HardSigmoid and Mul.
TEST(NchwcOptimizerTests, ConvNchwcHardSwishFusion) {
  auto build_test_case = [&](NchwcTestHelper& helper) {
    auto* input_arg = helper.MakeInput<float>({16, 64, 28, 28});
    auto* conv_output_arg = helper.MakeIntermediate();
    auto* hardsigmoid_output_arg = helper.MakeIntermediate();
    auto* hardswish_output_arg = helper.MakeIntermediate();
    auto* output_arg = helper.MakeOutput();

    helper.AddConvNode(input_arg, conv_output_arg, {128, 64, 3, 3});

    // HardSigmoid with the HardSwish gate params (alpha=1/6, beta=1/2).
    auto& hardsigmoid_node = helper.AddNode("HardSigmoid", {conv_output_arg}, {hardsigmoid_output_arg});
    hardsigmoid_node.AddAttribute("alpha", 1.0f / 6.0f);
    hardsigmoid_node.AddAttribute("beta", 0.5f);

    // Mul(conv_output, HardSigmoid(conv_output)) == HardSwish(conv_output).
    helper.AddNode("Mul", {conv_output_arg, hardsigmoid_output_arg}, {hardswish_output_arg});

    // Trailing conv so the Mul output is a normal intermediate (as in real
    // MobileNetV3 blocks) rather than a graph output.
    helper.AddConvNode(hardswish_output_arg, output_arg, {64, 128, 1, 1});
  };

  auto check_nchwc_graph = [&](InferenceSessionWrapper& session) {
    auto op_to_count = CountOpsInGraph(session.GetGraph());
    EXPECT_EQ(op_to_count["com.microsoft.nchwc.Conv"], 2);
    // The HardSigmoid and Mul must be fused away into the conv activation.
    EXPECT_EQ(op_to_count["HardSigmoid"], 0);
    EXPECT_EQ(op_to_count["Mul"], 0);
  };

  NchwcOptimizerTester(build_test_case, check_nchwc_graph);
}

// A HardSigmoid that does NOT use the HardSwish gate params, or is not part of a
// Mul(x, HardSigmoid(x)) diamond, must be fused as a plain HardSigmoid activation
// (not misidentified as HardSwish).
TEST(NchwcOptimizerTests, ConvNchwcHardSigmoidNotHardSwish) {
  // Sub-case 1: plain HardSigmoid with default params, no Mul diamond.
  // TryFuseNchwcHardSwish rejects it at the output-edge-count check (1 consumer,
  // not the required HardSigmoid + Mul pair), so the standard HardSigmoid
  // activation-fusion path fires instead.
  {
    auto build_test_case = [&](NchwcTestHelper& helper) {
      auto* input_arg = helper.MakeInput<float>({16, 64, 28, 28});
      auto* conv_output_arg = helper.MakeIntermediate();
      auto* output_arg = helper.MakeOutput();

      helper.AddConvNode(input_arg, conv_output_arg, {128, 64, 3, 3});
      helper.AddNode("HardSigmoid", {conv_output_arg}, {output_arg});
    };

    auto check_nchwc_graph = [&](InferenceSessionWrapper& session) {
      auto op_to_count = CountOpsInGraph(session.GetGraph());
      EXPECT_EQ(op_to_count["com.microsoft.nchwc.Conv"], 1);
      EXPECT_EQ(op_to_count["HardSigmoid"], 0);  // fused as HardSigmoid activation
    };

    NchwcOptimizerTester(build_test_case, check_nchwc_graph);
  }

  // Keep the ragged filter sets test as well.
  {
    // The NCHWc convolution algorithm splits the output channel blocks into filter
    // sets that are processed one kernel invocation at a time, and those sets are
    // also the unit of work handed to each thread. When the block count is not a
    // multiple of the filter set size the sets are unevenly sized, so the per-set
    // filter count and the offset of each set into the output, filter and bias
    // buffers all have to be derived rather than assumed. Get either wrong and
    // channels are written to the wrong place.
    //
    // The channel counts below leave a remainder for both the 8 and 16 wide NCHWc
    // block sizes, so the ragged path is exercised whichever one the platform
    // selects: at block size 16 the block counts are 3, 5, 6 and 7, and at block
    // size 8 they are 6, 10, 12 and 14.
    auto test_case = [&](int64_t output_channels, int64_t kernel_size) {
      auto build_test_case = [&](NchwcTestHelper& helper) {
        auto* input_arg = helper.MakeInput<float>({1, 64, 28, 28});
        auto* output_arg = helper.MakeOutput();

        helper.AddConvNode(input_arg, output_arg, {output_channels, 64, kernel_size, kernel_size});
      };

      auto check_nchwc_graph = [&](InferenceSessionWrapper& session) {
        auto op_to_count = CountOpsInGraph(session.GetGraph());
        EXPECT_EQ(op_to_count["com.microsoft.nchwc.Conv"], 1);
      };

      NchwcOptimizerTester(build_test_case, check_nchwc_graph);
    };

    // Ragged (non-multiple) channel counts.
    test_case(103, 3);
    test_case(173, 3);

    // Both the general and the pointwise algorithms share this filter set logic.
    for (int64_t output_channels : {48, 80, 96, 112}) {
      test_case(output_channels, 3);
      test_case(output_channels, 1);
    }
  }

  // Sub-case 2: Mul(x, HardSigmoid(x)) diamond but with mismatched alpha (0.2,
  // not 1/6). TryFuseNchwcHardSwish must reject it at the alpha/beta guard so
  // the HardSigmoid is NOT rewritten as a HardSwish activation.
  {
    auto build_test_case = [&](NchwcTestHelper& helper) {
      auto* input_arg = helper.MakeInput<float>({16, 64, 28, 28});
      auto* conv_output_arg = helper.MakeIntermediate();
      auto* hardsigmoid_output_arg = helper.MakeIntermediate();
      auto* output_arg = helper.MakeOutput();

      helper.AddConvNode(input_arg, conv_output_arg, {128, 64, 3, 3});

      // alpha=0.2 (ONNX default) is NOT the HardSwish gate value (1/6).
      auto& hardsigmoid_node = helper.AddNode("HardSigmoid", {conv_output_arg}, {hardsigmoid_output_arg});
      hardsigmoid_node.AddAttribute("alpha", 0.2f);
      hardsigmoid_node.AddAttribute("beta", 0.5f);

      helper.AddNode("Mul", {conv_output_arg, hardsigmoid_output_arg}, {output_arg});
    };

    auto check_nchwc_graph = [&](InferenceSessionWrapper& session) {
      auto op_to_count = CountOpsInGraph(session.GetGraph());
      // The conv has two original consumers (HardSigmoid + Mul), so the standard
      // single-consumer activation-fusion path is also blocked. Neither HardSwish
      // nor HardSigmoid fusion should fire; both nodes must remain.
      EXPECT_EQ(op_to_count["HardSigmoid"], 1);
      EXPECT_EQ(op_to_count["Mul"], 1);
    };

    NchwcOptimizerTester(build_test_case, check_nchwc_graph);
  }
}

TEST(NchwcOptimizerTests, ConvNchwcGrouped) {
  auto test_case = [&](const std::string& activation_op_type) {
    auto build_test_case = [&](NchwcTestHelper& helper) {
      auto* input_arg = helper.MakeInput<float>({16, 48, 28, 28});
      auto* output_arg = helper.MakeOutput();

      auto* conv_output_arg = output_arg;
      if (!activation_op_type.empty()) {
        conv_output_arg = helper.MakeIntermediate();
        helper.AddNode(activation_op_type, {conv_output_arg}, {output_arg});
      }

      auto& conv_node = helper.AddConvNode(input_arg, conv_output_arg, {192, 16, 3, 3});
      conv_node.AddAttribute("group", static_cast<int64_t>(3));
    };

    auto check_nchwc_graph = [&](InferenceSessionWrapper& session) {
      auto op_to_count = CountOpsInGraph(session.GetGraph());
      EXPECT_EQ(op_to_count["com.microsoft.nchwc.Conv"], 1);
      EXPECT_EQ(op_to_count["com.microsoft.nchwc.ReorderInput"], 1);
      EXPECT_EQ(op_to_count["com.microsoft.nchwc.ReorderOutput"], 1);
      if (!activation_op_type.empty()) {
        EXPECT_EQ(op_to_count[activation_op_type], 0);
      }
    };

    NchwcOptimizerTester(build_test_case, check_nchwc_graph);
  };

  std::vector<std::string> activation_op_types{"", "Relu", "LeakyRelu"};
  for (auto& activation_op_type : activation_op_types) {
    test_case(activation_op_type);
  }
}

TEST(NchwcOptimizerTests, ConvDepthwise) {
  auto test_case = [&](const std::string& activation_op_type) {
    auto build_test_case = [&](NchwcTestHelper& helper) {
      auto* input_arg = helper.MakeInput<float>({16, 96, 28, 28});
      auto* output_arg = helper.MakeOutput();

      auto* conv_output_arg = output_arg;
      if (!activation_op_type.empty()) {
        conv_output_arg = helper.MakeIntermediate();
        helper.AddNode(activation_op_type, {conv_output_arg}, {output_arg});
      }

      auto& conv_node = helper.AddConvNode(input_arg, conv_output_arg, {96, 1, 3, 3});
      conv_node.AddAttribute("group", static_cast<int64_t>(96));
    };

    auto check_nchwc_graph = [&](InferenceSessionWrapper& session) {
      auto op_to_count = CountOpsInGraph(session.GetGraph());
      EXPECT_EQ(op_to_count["com.microsoft.nchwc.Conv"], 1);
      EXPECT_EQ(op_to_count["com.microsoft.nchwc.ReorderInput"], 1);
      EXPECT_EQ(op_to_count["com.microsoft.nchwc.ReorderOutput"], 1);
      if (!activation_op_type.empty()) {
        EXPECT_EQ(op_to_count[activation_op_type], 0);
      }
    };

    NchwcOptimizerTester(build_test_case, check_nchwc_graph);
  };

  std::vector<std::string> activation_op_types{"", "Relu", "LeakyRelu"};
  for (auto& activation_op_type : activation_op_types) {
    test_case(activation_op_type);
  }
}

TEST(NchwcOptimizerTests, ConvPointwise) {
  auto test_case = [&](const std::string& activation_op_type) {
    auto build_test_case = [&](NchwcTestHelper& helper) {
      auto* input_arg = helper.MakeInput<float>({16, 64, 28, 42});
      auto* output_arg = helper.MakeOutput();

      auto* conv_output_arg = output_arg;
      if (!activation_op_type.empty()) {
        conv_output_arg = helper.MakeIntermediate();
        helper.AddNode(activation_op_type, {conv_output_arg}, {output_arg});
      }

      helper.AddConvNode(input_arg, conv_output_arg, {128, 64, 1, 1});
    };

    auto check_nchwc_graph = [&](InferenceSessionWrapper& session) {
      auto op_to_count = CountOpsInGraph(session.GetGraph());
      EXPECT_EQ(op_to_count["com.microsoft.nchwc.Conv"], 1);
      EXPECT_EQ(op_to_count["com.microsoft.nchwc.ReorderInput"], 1);
      EXPECT_EQ(op_to_count["com.microsoft.nchwc.ReorderOutput"], 1);
      if (!activation_op_type.empty()) {
        EXPECT_EQ(op_to_count[activation_op_type], 0);
      }
    };

    NchwcOptimizerTester(build_test_case, check_nchwc_graph);
  };

  std::vector<std::string> activation_op_types{"", "Relu", "LeakyRelu"};
  for (auto& activation_op_type : activation_op_types) {
    test_case(activation_op_type);
  }
}

TEST(NchwcOptimizerTests, ConvMaxPool) {
  auto build_test_case = [&](NchwcTestHelper& helper) {
    auto* input_arg = helper.MakeInput<float>({1, 48, 34, 34});
    auto* conv_output_arg = helper.MakeIntermediate();
    auto* output_arg = helper.MakeOutput();

    helper.AddConvNode(input_arg, conv_output_arg, {160, 48, 5, 5});

    auto& pool_node = helper.AddNode("MaxPool", {conv_output_arg}, {output_arg});
    pool_node.AddAttribute("pads", std::vector<int64_t>{1, 1, 1, 1});
    pool_node.AddAttribute("kernel_shape", std::vector<int64_t>{5, 5});
  };

  auto check_nchwc_graph = [&](InferenceSessionWrapper& session) {
    auto op_to_count = CountOpsInGraph(session.GetGraph());
    EXPECT_EQ(op_to_count["com.microsoft.nchwc.Conv"], 1);
    EXPECT_EQ(op_to_count["com.microsoft.nchwc.MaxPool"], 1);
    EXPECT_EQ(op_to_count["com.microsoft.nchwc.ReorderInput"], 1);
    EXPECT_EQ(op_to_count["com.microsoft.nchwc.ReorderOutput"], 1);
  };

  NchwcOptimizerTester(build_test_case, check_nchwc_graph);
}

TEST(NchwcOptimizerTests, ConvMaxPoolDilations) {
  auto build_test_case = [&](NchwcTestHelper& helper) {
    auto* input_arg = helper.MakeInput<float>({1, 48, 66, 77});
    auto* conv_output_arg = helper.MakeIntermediate();
    auto* output_arg = helper.MakeOutput();

    helper.AddConvNode(input_arg, conv_output_arg, {160, 48, 5, 5});

    auto& pool_node = helper.AddNode("MaxPool", {conv_output_arg}, {output_arg});
    pool_node.AddAttribute("kernel_shape", std::vector<int64_t>{3, 3});
    pool_node.AddAttribute("dilations", std::vector<int64_t>{2, 2});
  };

  auto check_nchwc_graph = [&](InferenceSessionWrapper& session) {
    auto op_to_count = CountOpsInGraph(session.GetGraph());
    EXPECT_EQ(op_to_count["com.microsoft.nchwc.Conv"], 1);
    EXPECT_EQ(op_to_count["com.microsoft.nchwc.MaxPool"], 1);
    EXPECT_EQ(op_to_count["com.microsoft.nchwc.ReorderInput"], 1);
    EXPECT_EQ(op_to_count["com.microsoft.nchwc.ReorderOutput"], 1);
  };

  NchwcOptimizerTester(build_test_case, check_nchwc_graph);
}

TEST(NchwcOptimizerTests, ConvAveragePool) {
  auto test_case = [&](bool count_include_pad) {
    auto build_test_case = [&](NchwcTestHelper& helper) {
      auto* input_arg = helper.MakeInput<float>({1, 48, 34, 34});
      auto* conv_output_arg = helper.MakeIntermediate();
      auto* output_arg = helper.MakeOutput();

      helper.AddConvNode(input_arg, conv_output_arg, {128, 48, 5, 5});

      auto& pool_node = helper.AddNode("AveragePool", {conv_output_arg}, {output_arg});
      pool_node.AddAttribute("auto_pad", "SAME_UPPER");
      pool_node.AddAttribute("kernel_shape", std::vector<int64_t>{4, 4});
      if (count_include_pad) {
        pool_node.AddAttribute("count_include_pad", static_cast<int64_t>(1));
      }
    };

    auto check_nchwc_graph = [&](InferenceSessionWrapper& session) {
      auto op_to_count = CountOpsInGraph(session.GetGraph());
      EXPECT_EQ(op_to_count["com.microsoft.nchwc.Conv"], 1);
      EXPECT_EQ(op_to_count["com.microsoft.nchwc.AveragePool"], 1);
      EXPECT_EQ(op_to_count["com.microsoft.nchwc.ReorderInput"], 1);
      EXPECT_EQ(op_to_count["com.microsoft.nchwc.ReorderOutput"], 1);
    };

    NchwcOptimizerTester(build_test_case, check_nchwc_graph);
  };

  test_case(false);
  test_case(true);
}

// PR #29629 (M1): AveragePool with ceil_mode==1 && count_include_pad==1 must NOT be converted to
// NchwcAveragePool. NchwcAveragePool routes to MlasAveragePoolingIncludePad, which divides by the
// full kernel size and cannot drop the ceil_mode phantom tail cells — reintroducing the wrong
// average that the default float CPU kernel was fixed for. The transformer bails out for this
// combo, leaving the node as the ONNX AveragePool on the fixed CPU path. The Level2-vs-Level3
// output comparison inside NchwcOptimizerTester additionally guards correctness: if the node were
// (incorrectly) converted, the buggy NCHWc divisor would diverge from the fixed unconverted kernel
// and fail the comparison.
TEST(NchwcOptimizerTests, ConvAveragePoolCeilCountIncludePadNotConverted) {
  auto build_test_case = [&](NchwcTestHelper& helper) {
    auto* input_arg = helper.MakeInput<float>({1, 48, 34, 34});
    auto* conv_output_arg = helper.MakeIntermediate();
    auto* output_arg = helper.MakeOutput();

    helper.AddConvNode(input_arg, conv_output_arg, {128, 48, 5, 5});

    // kernel 4 / stride 4 over the 30x30 conv output: ceil_mode adds a trailing window that
    // overruns the input, so the buggy full-kernel divisor and the fixed clamped divisor differ.
    auto& pool_node = helper.AddNode("AveragePool", {conv_output_arg}, {output_arg});
    pool_node.AddAttribute("kernel_shape", std::vector<int64_t>{4, 4});
    pool_node.AddAttribute("strides", std::vector<int64_t>{4, 4});
    pool_node.AddAttribute("ceil_mode", static_cast<int64_t>(1));
    pool_node.AddAttribute("count_include_pad", static_cast<int64_t>(1));
  };

  auto check_nchwc_graph = [&](InferenceSessionWrapper& session) {
    auto op_to_count = CountOpsInGraph(session.GetGraph());
    // Conv still converts; the AveragePool stays on the fixed ONNX CPU path (not NCHWc).
    EXPECT_EQ(op_to_count["com.microsoft.nchwc.Conv"], 1);
    EXPECT_EQ(op_to_count["com.microsoft.nchwc.AveragePool"], 0);
    EXPECT_EQ(op_to_count["AveragePool"], 1);
  };

  NchwcOptimizerTester(build_test_case, check_nchwc_graph);
}

TEST(NchwcOptimizerTests, ConvGlobalPool) {
  auto test_case = [&](const std::string& op_type) {
    auto build_test_case = [&](NchwcTestHelper& helper) {
      auto* input_arg = helper.MakeInput<float>({1, 96, 54, 54});
      auto* conv_output_arg = helper.MakeIntermediate();
      auto* output_arg = helper.MakeOutput();

      auto& conv_node = helper.AddConvNode(input_arg, conv_output_arg, {160, 96, 3, 3});
      conv_node.AddAttribute("dilations", std::vector<int64_t>{2, 2});

      helper.AddNode(op_type, {conv_output_arg}, {output_arg});
    };

    auto check_nchwc_graph = [&](InferenceSessionWrapper& session) {
      auto op_to_count = CountOpsInGraph(session.GetGraph());
      EXPECT_EQ(op_to_count["com.microsoft.nchwc.Conv"], 1);
      EXPECT_EQ(op_to_count["com.microsoft.nchwc." + op_type], 1);
      EXPECT_EQ(op_to_count["com.microsoft.nchwc.ReorderInput"], 1);
      EXPECT_EQ(op_to_count["com.microsoft.nchwc.ReorderOutput"], 1);
    };

    NchwcOptimizerTester(build_test_case, check_nchwc_graph);
  };

  std::vector<std::string> op_types{"GlobalMaxPool", "GlobalAveragePool"};
  for (auto& op_type : op_types) {
    test_case(op_type);
  }
}

TEST(NchwcOptimizerTests, ConvAddFusion) {
  auto test_case = [&](const std::string& op_type, int opset_version, bool do_relu) {
    auto build_test_case = [&](NchwcTestHelper& helper) {
      auto* input_arg = helper.MakeInput<float>({1, 32, 28, 28});
      auto* conv1_output_arg = helper.MakeIntermediate();
      auto* conv2_output_arg = helper.MakeIntermediate();
      auto* output_arg = helper.MakeOutput();

      helper.AddConvNode(input_arg, conv1_output_arg, {32, 32, 3, 3});
      helper.AddConvNode(input_arg, conv2_output_arg, {32, 32, 3, 3});

      if (do_relu) {
        auto* add_output_arg = helper.MakeIntermediate();
        helper.AddNode(op_type, {conv1_output_arg, conv2_output_arg}, {add_output_arg});
        helper.AddNode("Relu", {add_output_arg}, {output_arg});
      } else {
        helper.AddNode(op_type, {conv1_output_arg, conv2_output_arg}, {output_arg});
      }
    };

    auto check_nchwc_graph = [&](InferenceSessionWrapper& session) {
      auto op_to_count = CountOpsInGraph(session.GetGraph());
      EXPECT_EQ(op_to_count["com.microsoft.nchwc.Conv"], 2);
      EXPECT_EQ(op_to_count["com.microsoft.nchwc.ReorderInput"], 1);
      EXPECT_EQ(op_to_count["com.microsoft.nchwc.ReorderOutput"], 1);
      EXPECT_EQ(op_to_count[op_type], 0);
      EXPECT_EQ(op_to_count["Relu"], 0);
    };

    NchwcOptimizerTester(build_test_case, check_nchwc_graph, opset_version);
  };

  // Verify that Add or Sum can be fused into a preceding NCHWc Conv node,
  // with an optional Relu node following.
  std::vector<std::string> op_types{"Add", "Sum"};
  static const int opset_versions[] = {7, 10, 11, 12, 14, 22};
  for (auto& op_type : op_types) {
    for (auto opset_version : opset_versions) {
      test_case(op_type, opset_version, false);
      test_case(op_type, opset_version, true);
    }
  }
}

TEST(NchwcOptimizerTests, ConvNoBiasAddFusion) {
  auto build_test_case = [&](NchwcTestHelper& helper) {
    auto* input_arg = helper.MakeInput<float>({1, 32, 28, 28});
    auto* conv1_output_arg = helper.MakeIntermediate();
    auto* conv2_output_arg = helper.MakeIntermediate();
    auto* output_arg = helper.MakeOutput();

    helper.AddConvNode(input_arg, conv1_output_arg, {32, 32, 3, 3}, true);
    helper.AddConvNode(input_arg, conv2_output_arg, {32, 32, 3, 3}, true);
    helper.AddNode("Add", {conv1_output_arg, conv2_output_arg}, {output_arg});
  };

  auto check_nchwc_graph = [&](InferenceSessionWrapper& session) {
    auto op_to_count = CountOpsInGraph(session.GetGraph());
    EXPECT_EQ(op_to_count["com.microsoft.nchwc.Conv"], 2);
    EXPECT_EQ(op_to_count["com.microsoft.nchwc.ReorderInput"], 1);
    EXPECT_EQ(op_to_count["com.microsoft.nchwc.ReorderOutput"], 1);
    EXPECT_EQ(op_to_count["Add"], 0);
  };

  // Verify that the optimizer can do the Conv/Add fusion when the Conv nodes
  // are missing the optional bias tensor.
  NchwcOptimizerTester(build_test_case, check_nchwc_graph);
}

TEST(NchwcOptimizerTests, FusedConvAddFusion) {
  auto test_case = [&](bool do_relu1, bool do_relu2, int add_count) {
    auto build_test_case = [&](NchwcTestHelper& helper) {
      auto* input_arg = helper.MakeInput<float>({1, 32, 28, 28});
      auto* add1_input_arg = helper.MakeIntermediate();
      auto* add2_input_arg = helper.MakeIntermediate();
      auto* output_arg = helper.MakeOutput();

      helper.AddConvNode(input_arg, add1_input_arg, {32, 32, 3, 3});
      if (do_relu1) {
        auto* relu_output_arg = helper.MakeIntermediate();
        helper.AddNode("Relu", {add1_input_arg}, {relu_output_arg});
        add1_input_arg = relu_output_arg;
      }

      helper.AddConvNode(input_arg, add2_input_arg, {32, 32, 3, 3});
      if (do_relu2) {
        auto* relu_output_arg = helper.MakeIntermediate();
        helper.AddNode("Relu", {add2_input_arg}, {relu_output_arg});
        add2_input_arg = relu_output_arg;
      }

      helper.AddNode("Add", {add1_input_arg, add2_input_arg}, {output_arg});
    };

    auto check_nchwc_graph = [&](InferenceSessionWrapper& session) {
      auto op_to_count = CountOpsInGraph(session.GetGraph());
      EXPECT_EQ(op_to_count["com.microsoft.nchwc.Conv"], 2);
      EXPECT_EQ(op_to_count["com.microsoft.nchwc.ReorderInput"], 1);
      EXPECT_EQ(op_to_count["com.microsoft.nchwc.ReorderOutput"], 1);
      EXPECT_EQ(op_to_count["Add"], add_count);
      EXPECT_EQ(op_to_count["Relu"], 0);
    };

    NchwcOptimizerTester(build_test_case, check_nchwc_graph);
  };

  // More variations of Conv/Add fusion: one or more of the inputs to the Add
  // may already have a fused activation and cannot take the place of the Add
  // node, but can be an input to another Conv node that doesn't have a fused
  // activation.
  test_case(false, false, 0);
  test_case(false, true, 0);
  test_case(true, false, 0);
  test_case(true, true, 1);
}

TEST(NchwcOptimizerTests, PreExistingFusedConvWithNchwcSumInput) {
  auto build_test_case = [&](NchwcTestHelper& helper) {
    auto* input_arg = helper.MakeInput<float>({1, 32, 28, 28});
    auto* sum_arg = helper.MakeIntermediate();
    auto* output_arg = helper.MakeOutput();

    auto& sum_node = helper.AddConvNode(input_arg, sum_arg, {32, 32, 3, 3});
    sum_node.AddAttribute("pads", std::vector<int64_t>{1, 1, 1, 1});

    auto* weights_arg = helper.MakeInitializer({32, 32, 3, 3});
    auto* bias_arg = helper.MakeInitializer({32});
    auto& fused_conv_node =
        helper.AddNode("FusedConv", {input_arg, weights_arg, bias_arg, sum_arg}, {output_arg}, kMSDomain);
    fused_conv_node.AddAttribute("activation", "Relu");
    fused_conv_node.AddAttribute("pads", std::vector<int64_t>{1, 1, 1, 1});
    fused_conv_node.AddAttribute("strides", std::vector<int64_t>{1, 1});
    fused_conv_node.AddAttribute("kernel_shape", std::vector<int64_t>{3, 3});
  };

  auto check_nchwc_graph = [&](InferenceSessionWrapper& session) {
    auto op_to_count = CountOpsInGraph(session.GetGraph());
    EXPECT_EQ(op_to_count["com.microsoft.nchwc.Conv"], 2);
    EXPECT_EQ(op_to_count["com.microsoft.nchwc.ReorderInput"], 1);
    EXPECT_EQ(op_to_count["com.microsoft.nchwc.ReorderOutput"], 1);
    EXPECT_EQ(op_to_count["com.microsoft.FusedConv"], 0);
  };

  NchwcOptimizerTester(build_test_case, check_nchwc_graph);
}

TEST(NchwcOptimizerTests, PreExistingFusedConvWithNchwSumInput) {
  const int64_t channels = static_cast<int64_t>(MlasNchwcGetBlockSize());

  for (bool with_relu : {false, true}) {
    auto build_test_case = [&](NchwcTestHelper& helper) {
      auto* input_arg = helper.MakeInput<float>({1, channels, 5, 5});
      auto* weights_arg = helper.MakeInitializer({channels, channels, 1, 1});
      auto* bias_arg = helper.MakeInitializer({channels});
      auto* sum_arg = helper.MakeInput<float>({1, channels, 5, 5});
      auto* output_arg = helper.MakeOutput();

      auto& fused_conv_node =
          helper.AddNode("FusedConv", {input_arg, weights_arg, bias_arg, sum_arg}, {output_arg}, kMSDomain);
      if (with_relu) {
        fused_conv_node.AddAttribute("activation", "Relu");
      }
    };

    auto check_nchwc_graph = [&](InferenceSessionWrapper& session) {
      auto op_to_count = CountOpsInGraph(session.GetGraph());
      EXPECT_EQ(op_to_count["com.microsoft.nchwc.Conv"], 0);
      EXPECT_EQ(op_to_count["com.microsoft.nchwc.ReorderInput"], 0);
      EXPECT_EQ(op_to_count["com.microsoft.nchwc.ReorderOutput"], 0);
      EXPECT_EQ(op_to_count["com.microsoft.FusedConv"], 1);
    };

    NchwcOptimizerTester(build_test_case, check_nchwc_graph);
  }
}

TEST(NchwcOptimizerTests, ConvBinary) {
  auto test_case = [&](const std::string& op_type) {
    auto build_test_case = [&](NchwcTestHelper& helper) {
      auto* input_arg = helper.MakeInput<float>({1, 32, 23, 23});
      auto* conv1_output_arg = helper.MakeIntermediate();
      auto* conv2_output_arg = helper.MakeIntermediate();
      auto* relu1_output_arg = helper.MakeIntermediate();
      auto* relu2_output_arg = helper.MakeIntermediate();
      auto* output_arg = helper.MakeOutput();

      helper.AddConvNode(input_arg, conv1_output_arg, {32, 32, 3, 3});
      helper.AddNode("Relu", {conv1_output_arg}, {relu1_output_arg});
      helper.AddConvNode(input_arg, conv2_output_arg, {32, 32, 3, 3});
      helper.AddNode("Relu", {conv2_output_arg}, {relu2_output_arg});

      helper.AddNode(op_type, {relu1_output_arg, relu2_output_arg}, {output_arg});
    };

    auto check_nchwc_graph = [&](InferenceSessionWrapper& session) {
      auto op_to_count = CountOpsInGraph(session.GetGraph());
      EXPECT_EQ(op_to_count["com.microsoft.nchwc.Conv"], 2);
      EXPECT_EQ(op_to_count["com.microsoft.nchwc.ReorderInput"], 1);
      EXPECT_EQ(op_to_count["com.microsoft.nchwc.ReorderOutput"], 1);
      EXPECT_EQ(op_to_count[op_type], 1);
      EXPECT_EQ(op_to_count["Relu"], 0);
    };

    NchwcOptimizerTester(build_test_case, check_nchwc_graph);
  };

  // Verify that the optimizer keeps the inputs to the binary operator as NCHWc
  // and only reorders the output of the binary operator.
  std::vector<std::string> op_types{"Add", "Sum", "Mul"};
  for (auto& op_type : op_types) {
    test_case(op_type);
  }
}

TEST(NchwcOptimizerTests, ConvBinaryBroadcast) {
  auto test_case = [&](const std::string& op_type) {
    auto build_test_case = [&](NchwcTestHelper& helper) {
      auto* input_arg = helper.MakeInput<float>({1, 32, 25, 21});
      auto* conv_output_arg = helper.MakeIntermediate();
      auto* pool_output_arg = helper.MakeIntermediate();
      auto* output_arg = helper.MakeOutput();

      helper.AddConvNode(input_arg, conv_output_arg, {32, 32, 3, 3});
      helper.AddNode("GlobalAveragePool", {input_arg}, {pool_output_arg});
      helper.AddNode(op_type, {conv_output_arg, pool_output_arg}, {output_arg});
    };

    auto check_nchwc_graph = [&](InferenceSessionWrapper& session) {
      auto op_to_count = CountOpsInGraph(session.GetGraph());
      EXPECT_EQ(op_to_count["com.microsoft.nchwc.Conv"], 1);
      EXPECT_EQ(op_to_count["com.microsoft.nchwc.GlobalAveragePool"], 1);
      EXPECT_EQ(op_to_count["com.microsoft.nchwc.ReorderInput"], 1);
      EXPECT_EQ(op_to_count["com.microsoft.nchwc.ReorderOutput"], 1);
      EXPECT_EQ(op_to_count["Reshape"], 3);
      EXPECT_EQ(op_to_count[op_type], 1);
    };

    NchwcOptimizerTester(build_test_case, check_nchwc_graph);
  };

  // Verify that the optimizer keeps the inputs to the binary operator as NCHWc
  // and only reorders the output of the binary operator.
  std::vector<std::string> op_types{"Add", "Sum"};
  for (auto& op_type : op_types) {
    test_case(op_type);
  }
}

TEST(NchwcOptimizerTests, ConvBinaryZeroBatch) {
  auto test_case = [&](const std::string& op_type) {
    auto build_test_case = [&](NchwcTestHelper& helper) {
      auto* input_arg = helper.MakeInput<float>({0, 32, 23, 23});
      auto* conv1_output_arg = helper.MakeIntermediate();
      auto* conv2_output_arg = helper.MakeIntermediate();
      auto* output_arg = helper.MakeOutput();

      helper.AddConvNode(input_arg, conv1_output_arg, {32, 32, 3, 3});
      helper.AddConvNode(input_arg, conv2_output_arg, {32, 32, 3, 3});
      helper.AddNode(op_type, {conv1_output_arg, conv2_output_arg}, {output_arg});
    };

    auto check_nchwc_graph = [&](InferenceSessionWrapper& session) {
      auto op_to_count = CountOpsInGraph(session.GetGraph());
      EXPECT_EQ(op_to_count["com.microsoft.nchwc.Conv"], 2);
      EXPECT_EQ(op_to_count["Reshape"], 3);
      EXPECT_EQ(op_to_count[op_type], 1);
    };

    NchwcOptimizerTester(build_test_case, check_nchwc_graph);
  };

  // A zero dimension is not treated as a proven match, so the inputs of the binary
  // operator are reshaped. The reshape must not infer the channel count from an
  // empty tensor.
  std::vector<std::string> op_types{"Add", "Sum"};
  for (auto& op_type : op_types) {
    test_case(op_type);
  }
}

TEST(NchwcOptimizerTests, ConvBinarySymbolicBatchZeroAtRuntime) {
  auto build_test_case = [&](NchwcTestHelper& helper) {
    auto make_input = [&](const std::string& batch_param) {
      ONNX_NAMESPACE::TypeProto type_proto;
      type_proto.mutable_tensor_type()->set_elem_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT);
      type_proto.mutable_tensor_type()->mutable_shape()->add_dim()->set_dim_param(batch_param);
      for (int64_t dim : {32, 23, 23}) {
        type_proto.mutable_tensor_type()->mutable_shape()->add_dim()->set_dim_value(dim);
      }
      return helper.MakeInput<float>({0, 32, 23, 23}, type_proto);
    };

    auto* input1_arg = make_input("batch1");
    auto* input2_arg = make_input("batch2");
    auto* conv1_output_arg = helper.MakeIntermediate();
    auto* conv2_output_arg = helper.MakeIntermediate();
    auto* output_arg = helper.MakeOutput();

    helper.AddConvNode(input1_arg, conv1_output_arg, {32, 32, 3, 3});
    helper.AddConvNode(input2_arg, conv2_output_arg, {32, 32, 3, 3});
    helper.AddNode("Add", {conv1_output_arg, conv2_output_arg}, {output_arg});
  };

  auto check_nchwc_graph = [&](InferenceSessionWrapper& session) {
    auto op_to_count = CountOpsInGraph(session.GetGraph());
    EXPECT_EQ(op_to_count["com.microsoft.nchwc.Conv"], 2);
    EXPECT_EQ(op_to_count["Reshape"], 3);
    EXPECT_EQ(op_to_count["Add"], 1);
  };

  // The batch dimensions are different symbols, so the inputs of the Add are
  // reshaped, and both batches are zero when the model is run.
  NchwcOptimizerTester(build_test_case, check_nchwc_graph);
}

TEST(NchwcOptimizerTests, ConvMulChannelScale) {
  const int64_t input_channels = static_cast<int64_t>(MlasNchwcGetBlockSize()) * 2;

  auto test_case = [&](int64_t output_channels, bool use_explicit_batch_dim, bool scale_first) {
    auto build_test_case = [&](NchwcTestHelper& helper) {
      auto* input_arg = helper.MakeInput<float>({1, input_channels, 25, 21});
      auto* conv_output_arg = helper.MakeIntermediate();
      auto* quickgelu_output_arg = helper.MakeIntermediate();
      auto* output_arg = helper.MakeOutput();

      helper.AddConvNode(input_arg, conv_output_arg, {output_channels, input_channels, 3, 3});
      helper.AddNode("QuickGelu", {conv_output_arg}, {quickgelu_output_arg}, kMSDomain);
      const std::vector<int64_t> scale_shape = use_explicit_batch_dim
                                                   ? std::vector<int64_t>{1, output_channels, 1, 1}
                                                   : std::vector<int64_t>{output_channels, 1, 1};
      auto* scale_arg = helper.MakeInitializer<float>(scale_shape, helper.FillRandomData<float>(scale_shape));
      if (scale_first) {
        helper.AddNode("Mul", {scale_arg, quickgelu_output_arg}, {output_arg});
      } else {
        helper.AddNode("Mul", {quickgelu_output_arg, scale_arg}, {output_arg});
      }
    };

    auto check_pre_optimization_graph = [&](const Graph& graph) {
      auto op_to_count = CountOpsInGraph(graph);
      EXPECT_EQ(op_to_count["Conv"], 1);
      EXPECT_EQ(op_to_count["com.microsoft.QuickGelu"], 1);
      EXPECT_EQ(op_to_count["Mul"], 1);
      EXPECT_EQ(op_to_count["com.microsoft.nchwc.Conv"], 0);
      EXPECT_EQ(op_to_count["com.microsoft.nchwc.ReorderInput"], 0);
      EXPECT_EQ(op_to_count["com.microsoft.nchwc.ReorderOutput"], 0);
    };

    auto check_nchwc_graph = [&](InferenceSessionWrapper& session) {
      auto op_to_count = CountOpsInGraph(session.GetGraph());
      EXPECT_EQ(op_to_count["com.microsoft.nchwc.Conv"], 2);
      EXPECT_EQ(op_to_count["com.microsoft.QuickGelu"], 1);
      EXPECT_EQ(op_to_count["com.microsoft.nchwc.ReorderInput"], 1);
      EXPECT_EQ(op_to_count["com.microsoft.nchwc.ReorderOutput"], 1);
      EXPECT_EQ(op_to_count["Mul"], 0);
    };

    NchwcOptimizerTester(build_test_case, check_nchwc_graph, 13, check_pre_optimization_graph);
  };

  // Keep Conv input channels aligned so the initial NCHWc transform still
  // applies, and vary only the logical output channel count to cover both the
  // aligned path and the padded scale path in the Mul rewrite.
  for (int64_t output_channels : {input_channels, input_channels + 1}) {
    test_case(output_channels, false, false);
    test_case(output_channels, false, true);
    test_case(output_channels, true, false);
    test_case(output_channels, true, true);
  }
}

TEST(NchwcOptimizerTests, ConvConcat) {
  auto test_case = [&](int axis, int channel_count, int reorder_output_count) {
    auto build_test_case = [&](NchwcTestHelper& helper) {
      auto* input_arg = helper.MakeInput<float>({1, 48, 17, 34});
      auto* conv1_output_arg = helper.MakeIntermediate();
      auto* conv2_output_arg = helper.MakeIntermediate();
      auto* conv3_output_arg = helper.MakeIntermediate();
      auto* output_arg = helper.MakeOutput();

      helper.AddConvNode(input_arg, conv1_output_arg, {64, 48, 5, 5});
      helper.AddConvNode(input_arg, conv2_output_arg, {channel_count, 48, 5, 5});
      helper.AddConvNode(input_arg, conv3_output_arg, {64, 48, 5, 5});

      auto& concat_node = helper.AddNode("Concat", {conv1_output_arg, conv2_output_arg, conv3_output_arg}, {output_arg});
      concat_node.AddAttribute("axis", static_cast<int64_t>(axis));
    };

    auto check_nchwc_graph = [&](InferenceSessionWrapper& session) {
      auto op_to_count = CountOpsInGraph(session.GetGraph());
      EXPECT_EQ(op_to_count["com.microsoft.nchwc.Conv"], 3);
      EXPECT_EQ(op_to_count["com.microsoft.nchwc.ReorderInput"], 1);
      EXPECT_EQ(op_to_count["com.microsoft.nchwc.ReorderOutput"], reorder_output_count);
    };

    NchwcOptimizerTester(build_test_case, check_nchwc_graph);
  };

  // Concat along channel axis with aligned channel counts (stays in NCHWc format).
  test_case(1, 96, 1);

  // Concat along channel axis with unaligned channel counts (reorders back to NCHW).
  test_case(1, 98, 3);

  // Concat along non-channel axis (reorders back to NCHW).
  test_case(0, 64, 3);
}

TEST(NchwcOptimizerTests, ConvReuseWeightsOIHWBiBo) {
  auto build_test_case = [&](NchwcTestHelper& helper) {
    auto* input_arg = helper.MakeInput<float>({1, 64, 7, 7});
    auto* output1_arg = helper.MakeOutput();
    auto* output2_arg = helper.MakeOutput();
    auto* output3_arg = helper.MakeOutput();

    std::vector<int64_t> weights_shape{60, 64, 3, 3};
    auto* weights_arg = helper.MakeInitializer(weights_shape);
    auto* biases_arg = helper.MakeInitializer({weights_shape[0]});

    helper.AddNode("Conv", {input_arg, weights_arg, biases_arg}, {output1_arg});
    helper.AddNode("Conv", {input_arg, weights_arg, biases_arg}, {output2_arg});
    helper.AddNode("Conv", {input_arg, weights_arg, biases_arg}, {output3_arg});
  };

  auto check_nchwc_graph = [&](InferenceSessionWrapper& session) {
    auto op_to_count = CountOpsInGraph(session.GetGraph());
    EXPECT_EQ(op_to_count["com.microsoft.nchwc.Conv"], 3);
    EXPECT_EQ(op_to_count["com.microsoft.nchwc.ReorderInput"], 1);
    EXPECT_EQ(op_to_count["com.microsoft.nchwc.ReorderOutput"], 3);

    // Verify that the weights and biases were converted once and reused.
    std::unordered_set<const NodeArg*> weight_args;
    std::unordered_set<const NodeArg*> bias_args;
    const auto& graph = session.GetGraph();
    for (auto& node : graph.Nodes()) {
      if (node.Domain() == kMSNchwcDomain && node.OpType() == "Conv") {
        EXPECT_EQ(node.InputDefs().size(), 3u);
        weight_args.emplace(node.InputDefs()[1]);
        bias_args.emplace(node.InputDefs()[2]);
      }
    }
    EXPECT_EQ(weight_args.size(), 1u);
    EXPECT_EQ(bias_args.size(), 1u);
  };

  // Verify that a single weight tensor is reordered once.
  NchwcOptimizerTester(build_test_case, check_nchwc_graph);
}

TEST(NchwcOptimizerTests, ConvReuseWeightsOIHWBo) {
  auto build_test_case = [&](NchwcTestHelper& helper) {
    auto* input1_arg = helper.MakeInput<float>({1, 64, 7, 7});
    auto* input2_arg = helper.MakeInput<float>({1, 64, 7, 7});
    auto* input3_arg = helper.MakeInput<float>({1, 1, 7, 7});
    auto* input4_arg = helper.MakeInput<float>({1, 1, 7, 7});
    auto* output1_arg = helper.MakeOutput();
    auto* output2_arg = helper.MakeOutput();
    auto* output3_arg = helper.MakeOutput();
    auto* output4_arg = helper.MakeOutput();

    std::vector<int64_t> weights_shape{64, 1, 3, 3};
    auto* weights_arg = helper.MakeInitializer(weights_shape);
    auto* biases_arg = helper.MakeInitializer({weights_shape[0]});

    auto& conv1_node = helper.AddNode("Conv", {input1_arg, weights_arg, biases_arg}, {output1_arg});
    conv1_node.AddAttribute("group", static_cast<int64_t>(64));

    auto& conv2_node = helper.AddNode("Conv", {input2_arg, weights_arg, biases_arg}, {output2_arg});
    conv2_node.AddAttribute("group", static_cast<int64_t>(64));

    helper.AddNode("Conv", {input3_arg, weights_arg, biases_arg}, {output3_arg});
    helper.AddNode("Conv", {input4_arg, weights_arg, biases_arg}, {output4_arg});
  };

  auto check_nchwc_graph = [&](InferenceSessionWrapper& session) {
    auto op_to_count = CountOpsInGraph(session.GetGraph());
    EXPECT_EQ(op_to_count["com.microsoft.nchwc.Conv"], 4);
    EXPECT_EQ(op_to_count["com.microsoft.nchwc.ReorderInput"], 2);
    EXPECT_EQ(op_to_count["com.microsoft.nchwc.ReorderOutput"], 4);

    // Verify that the weights and biases were converted once and reused.
    std::unordered_set<const NodeArg*> weight_args;
    std::unordered_set<const NodeArg*> bias_args;
    const auto& graph = session.GetGraph();
    for (auto& node : graph.Nodes()) {
      if (node.Domain() == kMSNchwcDomain && node.OpType() == "Conv") {
        EXPECT_EQ(node.InputDefs().size(), 3u);
        weight_args.emplace(node.InputDefs()[1]);
        bias_args.emplace(node.InputDefs()[2]);
      }
    }
    EXPECT_EQ(weight_args.size(), 1u);
    EXPECT_EQ(bias_args.size(), 1u);
  };

  // Verify that a single weight tensor is reordered once.
  NchwcOptimizerTester(build_test_case, check_nchwc_graph);
}

TEST(NchwcOptimizerTests, ShapeInferencing) {
  auto build_test_case = [&](NchwcTestHelper& helper) {
    ONNX_NAMESPACE::TypeProto type_proto;
    type_proto.mutable_tensor_type()->set_elem_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT);
    type_proto.mutable_tensor_type()->mutable_shape()->add_dim()->set_dim_value(1);
    type_proto.mutable_tensor_type()->mutable_shape()->add_dim()->set_dim_value(3);
    type_proto.mutable_tensor_type()->mutable_shape()->add_dim()->set_dim_param("input_height");
    type_proto.mutable_tensor_type()->mutable_shape()->add_dim()->set_dim_param("input_width");

    auto* input_arg = helper.MakeInput<float>({1, 3, 50, 100}, type_proto);
    auto* output_arg = helper.MakeOutput();

    // With these padding and kernel arguments, the shape along each spatial
    // dimension is unchanged.
    auto* conv1_output_arg = helper.MakeIntermediate();
    auto& conv1_node = helper.AddConvNode(input_arg, conv1_output_arg, {48, 3, 3, 3});
    conv1_node.AddAttribute("pads", std::vector<int64_t>{1, 1, 1, 1});

    auto* pool2a_output_arg = helper.MakeIntermediate();
    auto& pool2a_node = helper.AddNode("MaxPool", {conv1_output_arg}, {pool2a_output_arg});
    pool2a_node.AddAttribute("kernel_shape", std::vector<int64_t>{3, 3});
    pool2a_node.AddAttribute("pads", std::vector<int64_t>{1, 1, 1, 1});

    auto* pool2b_output_arg = helper.MakeIntermediate();
    auto& pool2b_node = helper.AddNode("MaxPool", {conv1_output_arg}, {pool2b_output_arg});
    pool2b_node.AddAttribute("kernel_shape", std::vector<int64_t>{3, 3});
    pool2b_node.AddAttribute("auto_pad", "SAME_LOWER");

    auto* conv3a_output_arg = helper.MakeIntermediate();
    auto& conv3a_node = helper.AddConvNode(pool2a_output_arg, conv3a_output_arg, {64, 48, 3, 3});
    conv3a_node.AddAttribute("pads", std::vector<int64_t>{1, 1, 1, 1});

    auto* conv3b_output_arg = helper.MakeIntermediate();
    auto& conv3b_node = helper.AddConvNode(pool2b_output_arg, conv3b_output_arg, {64, 48, 3, 3});
    conv3b_node.AddAttribute("auto_pad", "SAME_UPPER");

    helper.AddNode("Add", {conv3a_output_arg, conv3b_output_arg}, {output_arg});
  };

  auto check_nchwc_graph = [&](InferenceSessionWrapper& session) {
    auto op_to_count = CountOpsInGraph(session.GetGraph());
    EXPECT_EQ(op_to_count["com.microsoft.nchwc.Conv"], 3);
    EXPECT_EQ(op_to_count["com.microsoft.nchwc.MaxPool"], 2);
    EXPECT_EQ(op_to_count["com.microsoft.nchwc.ReorderInput"], 0);
    EXPECT_EQ(op_to_count["com.microsoft.nchwc.ReorderOutput"], 1);
    EXPECT_EQ(op_to_count["Add"], 0);
  };

  // The NCHWc optimizer does a limited amount of symbolic shape inferencing to
  // handle models such as YoloV3 which can have variable height/width. Without
  // shape inferencing, the transformer would be unable to detect that the inputs
  // to the Add node have identical shapes and thus is eligble for Conv/Add
  // fusion.
  NchwcOptimizerTester(build_test_case, check_nchwc_graph);
}

TEST(NchwcOptimizerTests, ShapeInferencing2) {
  auto build_test_case = [&](NchwcTestHelper& helper) {
    ONNX_NAMESPACE::TypeProto type_proto;
    type_proto.mutable_tensor_type()->set_elem_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT);
    type_proto.mutable_tensor_type()->mutable_shape()->add_dim()->set_dim_value(1);
    type_proto.mutable_tensor_type()->mutable_shape()->add_dim()->set_dim_value(1);
    type_proto.mutable_tensor_type()->mutable_shape()->add_dim()->set_dim_param("input_height");
    type_proto.mutable_tensor_type()->mutable_shape()->add_dim()->set_dim_param("input_width");

    auto* input_arg = helper.MakeInput<float>({1, 1, 49, 98}, type_proto);
    auto* output_arg = helper.MakeOutput();

    auto* conv1_output_arg = helper.MakeIntermediate();
    helper.AddConvNode(input_arg, conv1_output_arg, {16, 1, 1, 1});

    auto* conv2a1_output_arg = helper.MakeIntermediate();
    auto& conv2a1_node = helper.AddConvNode(conv1_output_arg, conv2a1_output_arg, {16, 16, 2, 2});
    conv2a1_node.AddAttribute("pads", std::vector<int64_t>{1, 1, 0, 0});
    conv2a1_node.AddAttribute("strides", std::vector<int64_t>{2, 2});

    auto* conv2a_output_arg = helper.MakeIntermediate();
    auto& conv2a2_node = helper.AddConvNode(conv2a1_output_arg, conv2a_output_arg, {16, 16, 2, 2});
    conv2a2_node.AddAttribute("auto_pad", "SAME_UPPER");

    auto* conv2b_output_arg = helper.MakeIntermediate();
    auto& conv2b_node = helper.AddConvNode(conv1_output_arg, conv2b_output_arg, {16, 16, 1, 1});
    conv2b_node.AddAttribute("strides", std::vector<int64_t>{2, 2});

    helper.AddNode("Add", {conv2a_output_arg, conv2b_output_arg}, {output_arg});
  };

  auto check_nchwc_graph = [&](InferenceSessionWrapper& session) {
    auto op_to_count = CountOpsInGraph(session.GetGraph());
    EXPECT_EQ(op_to_count["com.microsoft.nchwc.Conv"], 4);
    EXPECT_EQ(op_to_count["com.microsoft.nchwc.ReorderInput"], 0);
    EXPECT_EQ(op_to_count["com.microsoft.nchwc.ReorderOutput"], 1);
    EXPECT_EQ(op_to_count["Add"], 0);
  };

  // Verify that convolutions using strides of 2 and variable height/width are
  // recognized as eligible for Conv/Add fusion. This pattern occurs in models
  // such as Faster-RCNN.
  NchwcOptimizerTester(build_test_case, check_nchwc_graph);
}

TEST(NchwcOptimizerTests, MixedOutputUsage) {
  auto build_test_case = [&](NchwcTestHelper& helper) {
    auto* input_arg = helper.MakeInput<float>({6, 5, 11, 11});
    auto* output_arg = helper.MakeOutput();

    auto* conv1_output_arg = helper.MakeIntermediate();
    helper.AddConvNode(input_arg, conv1_output_arg, {96, 5, 2, 2});

    // Use conv1_output_arg as NCHWc.
    auto* conv2_output_arg = helper.MakeIntermediate();
    auto& conv2_node = helper.AddConvNode(conv1_output_arg, conv2_output_arg, {96, 96, 3, 3});
    conv2_node.AddAttribute("auto_pad", "SAME_LOWER");

    // Use conv1_output_arg as NCHW.
    auto* neg_output_arg = helper.MakeIntermediate();
    helper.AddNode("Neg", {conv1_output_arg}, {neg_output_arg});

    helper.AddNode("Add", {conv2_output_arg, neg_output_arg}, {output_arg});
  };

  auto check_nchwc_graph = [&](InferenceSessionWrapper& session) {
    auto op_to_count = CountOpsInGraph(session.GetGraph());
    EXPECT_EQ(op_to_count["com.microsoft.nchwc.Conv"], 2);
    EXPECT_EQ(op_to_count["com.microsoft.nchwc.ReorderInput"], 0);
    EXPECT_EQ(op_to_count["com.microsoft.nchwc.ReorderOutput"], 2);
  };

  // Verify that mixed NCHWc/NCHW usages of NCHWc nodes.
  NchwcOptimizerTester(build_test_case, check_nchwc_graph);
}

TEST(NchwcOptimizerTests, TensorAlignment) {
  auto build_test_case = [&](NchwcTestHelper& helper) {
    // Input channel count must currently be a multiple of 4.
    auto* input1_arg = helper.MakeInput<float>({1, 62, 28, 42});
    auto* output1_arg = helper.MakeOutput();
    helper.AddConvNode(input1_arg, output1_arg, {128, 62, 1, 1});

    // Grouped input channel count must be a multiple of the NCHWc block size.
    auto* input2_arg = helper.MakeInput<float>({1, 48, 28, 42});
    auto* output2_arg = helper.MakeOutput();
    auto& conv2_node = helper.AddConvNode(input2_arg, output2_arg, {128, 12, 3, 3});
    conv2_node.AddAttribute("group", static_cast<int64_t>(4));

    // Grouped output channel count must be a multiple of the NCHWc block size.
    auto* input3_arg = helper.MakeInput<float>({1, 64, 28, 42});
    auto* output3_arg = helper.MakeOutput();
    auto& conv3_node = helper.AddConvNode(input3_arg, output3_arg, {48, 16, 3, 3});
    conv3_node.AddAttribute("group", static_cast<int64_t>(4));

    // Channel count must currently be a multiple of the NCHWc block size.
    auto* input4_arg = helper.MakeInput<float>({1, 60, 12, 12});
    auto* output4_arg = helper.MakeOutput();
    auto& pool_node = helper.AddNode("MaxPool", {input4_arg}, {output4_arg});
    pool_node.AddAttribute("kernel_shape", std::vector<int64_t>{2, 2});
  };

  auto check_nchwc_graph = [&](InferenceSessionWrapper& session) {
    auto op_to_count = CountOpsInGraph(session.GetGraph());
    EXPECT_EQ(op_to_count["Conv"], 3);
    EXPECT_EQ(op_to_count["MaxPool"], 1);
    EXPECT_EQ(op_to_count["com.microsoft.nchwc.Conv"], 0);
    EXPECT_EQ(op_to_count["com.microsoft.nchwc.MaxPool"], 0);
    EXPECT_EQ(op_to_count["com.microsoft.nchwc.ReorderInput"], 0);
    EXPECT_EQ(op_to_count["com.microsoft.nchwc.ReorderOutput"], 0);
  };

  // Verify that convolutions with unaligned inputs are not transformed.
  NchwcOptimizerTester(build_test_case, check_nchwc_graph);
}

TEST(NchwcOptimizerTests, IntermediatesAsGraphOutputs) {
  auto build_test_case = [&](NchwcTestHelper& helper) {
    auto* input_arg = helper.MakeInput<float>({1, 48, 34, 34});
    auto* conv_output_arg = helper.MakeOutput();
    auto* output_arg = helper.MakeOutput();

    helper.AddConvNode(input_arg, conv_output_arg, {112, 48, 4, 4});

    auto& pool_node = helper.AddNode("MaxPool", {conv_output_arg}, {output_arg});
    pool_node.AddAttribute("pads", std::vector<int64_t>{1, 1, 3, 3});
    pool_node.AddAttribute("kernel_shape", std::vector<int64_t>{4, 4});

    // conv_output_arg is not marked as an output by default because the node
    // argument is used as an input to another node, so the graph outputs must
    // be set explicitly.
    helper.graph_.SetOutputs({output_arg, conv_output_arg});
  };

  auto check_nchwc_graph = [&](InferenceSessionWrapper& session) {
    auto op_to_count = CountOpsInGraph(session.GetGraph());
    EXPECT_EQ(op_to_count["com.microsoft.nchwc.Conv"], 1);
    EXPECT_EQ(op_to_count["com.microsoft.nchwc.MaxPool"], 1);
    EXPECT_EQ(op_to_count["com.microsoft.nchwc.ReorderInput"], 1);
    EXPECT_EQ(op_to_count["com.microsoft.nchwc.ReorderOutput"], 2);
  };

  // Verify that intermediates used inside the graph but that are also graph
  // outputs result in the expected number of ReorderOutput nodes.
  NchwcOptimizerTester(build_test_case, check_nchwc_graph);
}

TEST(NchwcOptimizerTests, BatchNormalization) {
  auto test_case = [&](bool training_outputs) {
    auto build_test_case = [&](NchwcTestHelper& helper) {
      auto* input_arg = helper.MakeInput<float>({1, 1, 23, 21});
      auto* conv1_output_arg = helper.MakeIntermediate();
      auto* conv2_output_arg = helper.MakeIntermediate();
      auto* output_arg = helper.MakeOutput();

      // Using a channel count not aligned to the block size to verify handling
      // of unaligned data.
      helper.AddConvNode(input_arg, conv1_output_arg, {34, 1, 3, 3});
      helper.AddConvNode(input_arg, conv2_output_arg, {34, 1, 3, 3});

      auto* add_output_arg = helper.MakeIntermediate();
      helper.AddNode("Add", {conv1_output_arg, conv2_output_arg}, {add_output_arg});

      std::vector<float> bn_scale(34);
      std::vector<float> bn_bias(34);
      std::vector<float> bn_mean(34);
      std::vector<float> bn_var(34);

      for (int i = 0; i < 34; i++) {
        bn_scale[i] = static_cast<float>((i % 5) + 1) * 0.01f;
        bn_bias[i] = static_cast<float>(i - 17) * 0.25f;
        bn_mean[i] = static_cast<float>(i % 7) * 0.001f;
        bn_var[i] = static_cast<float>((i % 9) + 1) * 0.001f;
      }

      auto* bn_scale_arg = helper.Make1DInitializer(bn_scale);
      auto* bn_bias_arg = helper.Make1DInitializer(bn_bias);
      auto* bn_mean_arg = helper.Make1DInitializer(bn_mean);
      auto* bn_var_arg = helper.Make1DInitializer(bn_var);

      auto* bn_output_arg = helper.MakeIntermediate();
      std::vector<NodeArg*> bn_output_args{bn_output_arg};
      if (training_outputs) {
        bn_output_args.push_back(helper.MakeIntermediate());
        bn_output_args.push_back(helper.MakeIntermediate());
        bn_output_args.push_back(helper.MakeIntermediate());
        bn_output_args.push_back(helper.MakeIntermediate());
      }
      helper.AddNode("BatchNormalization", {add_output_arg, bn_scale_arg, bn_bias_arg, bn_mean_arg, bn_var_arg}, bn_output_args);
      helper.AddNode("Relu", {bn_output_arg}, {output_arg});

      // Override the sample tolerance for this test. By default, the NCHWc
      // tests generate bit identical results when run with and without
      // optimizations, but the BatchNormalization transform does introduce
      // small bit differences.
      helper.per_sample_tolerance_ = .00025;
    };

    auto check_nchwc_graph = [&](InferenceSessionWrapper& session) {
      auto op_to_count = CountOpsInGraph(session.GetGraph());
      if (training_outputs) {
        EXPECT_EQ(op_to_count["com.microsoft.nchwc.Conv"], 2);
        EXPECT_EQ(op_to_count["BatchNormalization"], 1);
        EXPECT_EQ(op_to_count["Relu"], 1);
      } else {
        EXPECT_EQ(op_to_count["com.microsoft.nchwc.Conv"], 3);
        EXPECT_EQ(op_to_count["BatchNormalization"], 0);
        EXPECT_EQ(op_to_count["Relu"], 0);
      }
      EXPECT_EQ(op_to_count["com.microsoft.nchwc.ReorderInput"], 0);
      EXPECT_EQ(op_to_count["com.microsoft.nchwc.ReorderOutput"], 1);
    };

    NchwcOptimizerTester(build_test_case, check_nchwc_graph);
  };

  // Verify that a batch normalization node can be converted to a convolution
  // if the input tensor is already in NCHWc format. However, this transform
  // should be skipped if the batch normalization node has the optional training
  // outputs supplied.
  test_case(false);
#if defined(ENABLE_TRAINING_CORE)
  test_case(true);
#endif
}

TEST(NchwcOptimizerTests, ConvReorderInputNhwc) {
  auto test_case = [&](int64_t channels) {
    auto build_test_case = [&](NchwcTestHelper& helper) {
      auto* input_arg = helper.MakeInput<float>({5, 27, 29, channels});
      auto* transpose_output_arg = helper.MakeIntermediate();
      auto* output_arg = helper.MakeOutput();

      helper.AddTransposeToNchwNode(input_arg, transpose_output_arg);
      helper.AddConvNode(transpose_output_arg, output_arg, {34, channels, 1, 1});
    };

    auto check_nchwc_graph = [&](InferenceSessionWrapper& session) {
      auto op_to_count = CountOpsInGraph(session.GetGraph());
      EXPECT_EQ(op_to_count["com.microsoft.nchwc.Conv"], 1);
      EXPECT_EQ(op_to_count["com.microsoft.nchwc.ReorderInput"], 1);
      EXPECT_EQ(op_to_count["com.microsoft.nchwc.ReorderOutput"], 1);
      EXPECT_EQ(op_to_count["Transpose"], 0);
    };

    // Verify that a NHWC->NCHW transpose is fused into ReorderInput.
    NchwcOptimizerTester(build_test_case, check_nchwc_graph);
  };

  for (int64_t channels = 16; channels <= 32; channels += 4) {
    test_case(channels);
  }
}

TEST(NchwcOptimizerTests, ConvReorderOutputNhwc) {
  auto build_test_case = [&](NchwcTestHelper& helper) {
    auto* input_arg = helper.MakeInput<float>({1, 64, 28, 32});
    auto* conv_output_arg = helper.MakeIntermediate();
    auto* nhwc_output_arg = helper.MakeOutput();

    helper.AddConvNode(input_arg, conv_output_arg, {130, 64, 1, 1});
    helper.AddTransposeToNhwcNode(conv_output_arg, nhwc_output_arg);
  };

  auto check_nchwc_graph = [&](InferenceSessionWrapper& session) {
    auto op_to_count = CountOpsInGraph(session.GetGraph());
    EXPECT_EQ(op_to_count["com.microsoft.nchwc.Conv"], 1);
    EXPECT_EQ(op_to_count["com.microsoft.nchwc.ReorderInput"], 1);
    EXPECT_EQ(op_to_count["com.microsoft.nchwc.ReorderOutput"], 1);
    EXPECT_EQ(op_to_count["Transpose"], 0);
  };

  // Verify that a NHWC transpose is fused into ReorderOutput.
  NchwcOptimizerTester(build_test_case, check_nchwc_graph);
}

TEST(NchwcOptimizerTests, ConvReorderOutputBoth) {
  auto build_test_case = [&](NchwcTestHelper& helper) {
    auto* input_arg = helper.MakeInput<float>({5, 64, 33, 37});
    auto* conv_output_arg = helper.MakeIntermediate();
    auto* nchw_output_arg = helper.MakeOutput();
    auto* nhwc_output_arg = helper.MakeOutput();

    helper.AddConvNode(input_arg, conv_output_arg, {7, 64, 1, 1});
    helper.AddTransposeToNhwcNode(conv_output_arg, nhwc_output_arg);
    helper.AddNode("Neg", {conv_output_arg}, {nchw_output_arg});
  };

  auto check_nchwc_graph = [&](InferenceSessionWrapper& session) {
    auto op_to_count = CountOpsInGraph(session.GetGraph());
    EXPECT_EQ(op_to_count["com.microsoft.nchwc.Conv"], 1);
    EXPECT_EQ(op_to_count["com.microsoft.nchwc.ReorderInput"], 1);
    EXPECT_EQ(op_to_count["com.microsoft.nchwc.ReorderOutput"], 2);
    EXPECT_EQ(op_to_count["Transpose"], 0);
  };

  // Verify that if an output argument is used as both NCHW and NHWC, then
  // two ReorderOutput nodes are inserted.
  NchwcOptimizerTester(build_test_case, check_nchwc_graph);
}

TEST(NchwcOptimizerTests, ConvReorderOutputCnhw) {
  auto build_test_case = [&](NchwcTestHelper& helper) {
    auto* input_arg = helper.MakeInput<float>({1, 64, 28, 32});
    auto* conv_output_arg = helper.MakeIntermediate();
    auto* nhwc_output_arg = helper.MakeOutput();

    helper.AddConvNode(input_arg, conv_output_arg, {130, 64, 1, 1});
    helper.AddTransposeToCnhwNode(conv_output_arg, nhwc_output_arg);
  };

  auto check_nchwc_graph = [&](InferenceSessionWrapper& session) {
    auto op_to_count = CountOpsInGraph(session.GetGraph());
    EXPECT_EQ(op_to_count["com.microsoft.nchwc.Conv"], 1);
    EXPECT_EQ(op_to_count["com.microsoft.nchwc.ReorderInput"], 1);
    EXPECT_EQ(op_to_count["com.microsoft.nchwc.ReorderOutput"], 1);
    EXPECT_EQ(op_to_count["Transpose"], 1);
  };

  // Verify that a CNHW transpose is not fused into ReorderOutput.
  NchwcOptimizerTester(build_test_case, check_nchwc_graph);
}

TEST(NchwcOptimizerTests, UpsampleNearest) {
  auto test_case = [&](int opset_version, float scale_h, float scale_w, bool use_sizes_arg) {
    auto build_test_case = [&](NchwcTestHelper& helper) {
      auto* input_arg = helper.MakeInput<float>({3, 16, 27, 15});
      auto* conv_output_arg = helper.MakeIntermediate();
      auto* output_arg = helper.MakeOutput();

      helper.AddConvNode(input_arg, conv_output_arg, {42, 16, 1, 1});

      std::string op_name = opset_version >= 10 ? "Resize" : "Upsample";
      std::vector<NodeArg*> input_args;
      input_args.push_back(conv_output_arg);
      if (opset_version >= 11) {
        input_args.push_back(helper.Make1DInitializer<float>({0.f, 0.f, 0.f, 0.f, 1.f, 1.f, 1.f, 1.f}));
      }
      if (use_sizes_arg) {
        std::vector<int64_t> sizes_shape(4);
        sizes_shape[0] = 3;
        sizes_shape[1] = 42;
        constexpr int64_t shape2 = 27;
        constexpr int64_t shape3 = 15;
        // The result is 64-bit. Use double for calculation to get better precision.
        sizes_shape[2] = static_cast<int64_t>(static_cast<double>(scale_h) * shape2);
        sizes_shape[3] = static_cast<int64_t>(static_cast<double>(scale_w) * shape3);
        input_args.push_back(helper.Make1DInitializer<float>({}));
        input_args.push_back(helper.Make1DInitializer<int64_t>(sizes_shape));
      } else {
        input_args.push_back(helper.Make1DInitializer<float>({1.f, 1.f, scale_h, scale_w}));
      }
      Node& resize_node = helper.AddNode(op_name, input_args, {output_arg});
      if (opset_version >= 11) {
        resize_node.AddAttribute("coordinate_transformation_mode", "asymmetric");
        resize_node.AddAttribute("nearest_mode", "floor");
      } else if (opset_version == 10) {
        // Explicitly set the mode to nearest as an extra test.
        resize_node.AddAttribute("mode", "nearest");
      }
    };

    auto check_nchwc_graph = [&](InferenceSessionWrapper& session) {
      auto op_to_count = CountOpsInGraph(session.GetGraph());
      EXPECT_EQ(op_to_count["com.microsoft.nchwc.Conv"], 1);
      EXPECT_EQ(op_to_count["com.microsoft.nchwc.ReorderInput"], 1);
      EXPECT_EQ(op_to_count["com.microsoft.nchwc.ReorderOutput"], 1);
      if (scale_h == std::round(scale_h) && scale_w == std::round(scale_w)) {
        EXPECT_EQ(op_to_count["com.microsoft.nchwc.Upsample"], 1);
        EXPECT_EQ(op_to_count["Resize"] + op_to_count["Upsample"], 0);
      } else {
        EXPECT_EQ(op_to_count["com.microsoft.nchwc.Upsample"], 0);
        EXPECT_EQ(op_to_count["Resize"] + op_to_count["Upsample"], 1);
      }
    };

    NchwcOptimizerTester(build_test_case, check_nchwc_graph, opset_version);
  };

  // Verify that upsample nodes can be converted to the NCHWc format for
  // various versions of the operator.
  static const int opset_versions[] = {9, 10, 11, 13, 18, 19};
  for (auto opset_version : opset_versions) {
    test_case(opset_version, 1.f, 1.f, false);
    test_case(opset_version, 2.f, 2.f, false);
    test_case(opset_version, 3.f, 5.f, false);
    if (opset_version >= 11) {
      test_case(opset_version, 2.f, 2.f, true);
      test_case(opset_version, 5.f, 3.f, true);
    }
  }
  // Verify that non-integral scales are not converted to the NCHWc format.
  test_case(13, 2.2f, 2.8f, false);
  test_case(13, 2.2f, 2.8f, true);
}

TEST(NchwcOptimizerTests, UpsampleLinear) {
  auto test_case = [&](int opset_version, float scale_h, float scale_w, const std::string& transformation_mode) {
    auto build_test_case = [&](NchwcTestHelper& helper) {
      auto* input_arg = helper.MakeInput<float>({3, 16, 21, 25});
      auto* conv_output_arg = helper.MakeIntermediate();
      auto* output_arg = helper.MakeOutput();

      helper.AddConvNode(input_arg, conv_output_arg, {28, 16, 1, 1});

      std::string op_name = opset_version >= 10 ? "Resize" : "Upsample";
      std::vector<NodeArg*> input_args;
      input_args.push_back(conv_output_arg);
      if (opset_version >= 11) {
        input_args.push_back(helper.Make1DInitializer<float>({0.f, 0.f, 0.f, 0.f, 1.f, 1.f, 1.f, 1.f}));
      }
      input_args.push_back(helper.Make1DInitializer<float>({1.f, 1.f, scale_h, scale_w}));
      Node& resize_node = helper.AddNode(op_name, input_args, {output_arg});
      resize_node.AddAttribute("mode", "linear");
      if (opset_version >= 11) {
        resize_node.AddAttribute("coordinate_transformation_mode", transformation_mode);
      }

      helper.per_sample_tolerance_ = .001f;
    };

    auto check_nchwc_graph = [&](InferenceSessionWrapper& session) {
      auto op_to_count = CountOpsInGraph(session.GetGraph());
      EXPECT_EQ(op_to_count["com.microsoft.nchwc.Conv"], 1);
      EXPECT_EQ(op_to_count["com.microsoft.nchwc.ReorderInput"], 1);
      EXPECT_EQ(op_to_count["com.microsoft.nchwc.ReorderOutput"], 1);
      EXPECT_EQ(op_to_count["com.microsoft.nchwc.Upsample"], 1);
      EXPECT_EQ(op_to_count["Resize"] + op_to_count["Upsample"], 0);
    };

    NchwcOptimizerTester(build_test_case, check_nchwc_graph, opset_version);
  };

  // Verify that upsample nodes can be converted to the NCHWc format for
  // various versions of the operator.
  std::vector<std::string> transformation_modes{"asymmetric", "align_corners", "half_pixel"};
  for (auto& transformation_mode : transformation_modes) {
    static const int opset_versions[] = {9, 10, 11, 13, 18, 19};
    for (auto opset_version : opset_versions) {
      // Older versions of the operator do not support transformation modes.
      if (opset_version < 11 && transformation_mode == "asymmetric") {
        continue;
      }
      test_case(opset_version, 1.f, 1.f, transformation_mode);
      test_case(opset_version, 2.f, 2.f, transformation_mode);
      test_case(opset_version, 3.f, 5.f, transformation_mode);
      test_case(opset_version, 9.f, 7.f, transformation_mode);
    }
  }
}

TEST(NchwcOptimizerTests, Activation) {
  auto test_case = [&](const std::string& activation_op_type,
                       const std::string& domain = kOnnxDomain,
                       int opset_version = 13) {
    auto build_test_case = [&](NchwcTestHelper& helper) {
      auto* input_arg = helper.MakeInput<float>({1, 48, 11, 15});
      auto* conv1_output_arg = helper.MakeIntermediate();
      auto* activation_output_arg = helper.MakeIntermediate();
      auto* mul_output_arg = helper.MakeIntermediate();
      auto* output_arg = helper.MakeOutput();

      helper.AddConvNode(input_arg, conv1_output_arg, {32, 48, 3, 3});
      helper.AddNode(activation_op_type, {conv1_output_arg}, {activation_output_arg}, domain);
      helper.AddNode("Add", {conv1_output_arg, activation_output_arg}, {mul_output_arg});
      helper.AddConvNode(mul_output_arg, output_arg, {16, 32, 1, 1});
    };

    auto check_nchwc_graph = [&](InferenceSessionWrapper& session) {
      auto op_to_count = CountOpsInGraph(session.GetGraph());
      const std::string activation_key = domain.empty() ? activation_op_type : domain + "." + activation_op_type;
      EXPECT_EQ(op_to_count["com.microsoft.nchwc.Conv"], 2);
      EXPECT_EQ(op_to_count["com.microsoft.nchwc.ReorderInput"], 1);
      EXPECT_EQ(op_to_count["com.microsoft.nchwc.ReorderOutput"], 1);
      EXPECT_EQ(op_to_count[activation_key], 1);
      EXPECT_EQ(op_to_count["Add"], 1);
    };

    NchwcOptimizerTester(build_test_case, check_nchwc_graph, opset_version);
  };

  // Verify that the optimizer doesn't add reorders for these activations in
  // this pattern. Relu/Sigmoid/Tanh/HardSigmoid are generally fusable with a
  // preceding convolution, but not here because the Conv output is consumed
  // both by the activation node and directly by the Add node. Gelu/QuickGelu
  // are also expected to remain as separate nodes.
  test_case("Relu");
  test_case("Sigmoid");
  test_case("Tanh");
  test_case("HardSigmoid");
  test_case("Gelu", kOnnxDomain, 20);
  test_case("Gelu", kMSDomain);
  test_case("QuickGelu", kMSDomain);
}

TEST(NchwcOptimizerTests, ActivationSingleConsumerConvFusion) {
  constexpr float kHardSigmoidAlpha = 0.125f;
  constexpr float kHardSigmoidBeta = 0.625f;

  auto test_case = [&](const std::string& activation_op_type) {
    auto build_test_case = [&](NchwcTestHelper& helper) {
      auto* input_arg = helper.MakeInput<float>({1, 48, 11, 15});
      auto* conv1_output_arg = helper.MakeIntermediate();
      auto* activation_output_arg = helper.MakeIntermediate();
      auto* output_arg = helper.MakeOutput();

      helper.AddConvNode(input_arg, conv1_output_arg, {32, 48, 3, 3});
      auto& activation_node = helper.AddNode(activation_op_type, {conv1_output_arg}, {activation_output_arg});
      if (activation_op_type == "HardSigmoid") {
        activation_node.AddAttribute("alpha", kHardSigmoidAlpha);
        activation_node.AddAttribute("beta", kHardSigmoidBeta);
      }
      helper.AddConvNode(activation_output_arg, output_arg, {16, 32, 1, 1});
    };

    auto check_nchwc_graph = [&](InferenceSessionWrapper& session) {
      auto& graph = session.GetGraph();
      auto op_to_count = CountOpsInGraph(graph);

      EXPECT_EQ(op_to_count["com.microsoft.nchwc.Conv"], 2);
      EXPECT_EQ(op_to_count["com.microsoft.nchwc.ReorderInput"], 1);
      EXPECT_EQ(op_to_count["com.microsoft.nchwc.ReorderOutput"], 1);
      EXPECT_EQ(op_to_count[activation_op_type], 0);

      size_t fused_conv_count = 0;
      for (const auto& node : graph.Nodes()) {
        if (node.OpType() != "Conv" || node.Domain() != kMSNchwcDomain) {
          continue;
        }

        const auto& attributes = node.GetAttributes();
        auto activation_it = attributes.find("activation");
        if (activation_it == attributes.end()) {
          continue;
        }

        fused_conv_count++;
        EXPECT_EQ(activation_it->second.s(), activation_op_type);

        auto activation_params_it = attributes.find("activation_params");
        if (activation_op_type == "HardSigmoid") {
          ASSERT_NE(activation_params_it, attributes.end());
          ASSERT_EQ(activation_params_it->second.floats_size(), 2);
          EXPECT_FLOAT_EQ(activation_params_it->second.floats(0), kHardSigmoidAlpha);
          EXPECT_FLOAT_EQ(activation_params_it->second.floats(1), kHardSigmoidBeta);
        } else {
          EXPECT_EQ(activation_params_it, attributes.end());
        }
      }

      EXPECT_EQ(fused_conv_count, 1U);
    };

    NchwcOptimizerTester(build_test_case, check_nchwc_graph);
  };

  for (const auto& activation_op_type : {"Relu", "Sigmoid", "Tanh", "HardSigmoid"}) {
    test_case(activation_op_type);
  }
}

TEST(NchwcOptimizerTests, ActivationSingleConsumerConvNoFusion) {
  auto test_case = [&](const std::string& activation_op_type,
                       const std::string& domain = kOnnxDomain,
                       int opset_version = 13) {
    auto build_test_case = [&](NchwcTestHelper& helper) {
      auto* input_arg = helper.MakeInput<float>({1, 48, 11, 15});
      auto* conv1_output_arg = helper.MakeIntermediate();
      auto* activation_output_arg = helper.MakeIntermediate();
      auto* output_arg = helper.MakeOutput();

      helper.AddConvNode(input_arg, conv1_output_arg, {32, 48, 3, 3});
      helper.AddNode(activation_op_type, {conv1_output_arg}, {activation_output_arg}, domain);
      helper.AddConvNode(activation_output_arg, output_arg, {16, 32, 1, 1});
    };

    auto check_nchwc_graph = [&](InferenceSessionWrapper& session) {
      auto& graph = session.GetGraph();
      auto op_to_count = CountOpsInGraph(graph);
      const std::string activation_key = domain.empty() ? activation_op_type : domain + "." + activation_op_type;

      EXPECT_EQ(op_to_count["com.microsoft.nchwc.Conv"], 2);
      EXPECT_EQ(op_to_count["com.microsoft.nchwc.ReorderInput"], 1);
      EXPECT_EQ(op_to_count["com.microsoft.nchwc.ReorderOutput"], 1);
      EXPECT_EQ(op_to_count[activation_key], 1);

      for (const auto& node : graph.Nodes()) {
        if (node.OpType() == "Conv" && node.Domain() == kMSNchwcDomain) {
          EXPECT_EQ(node.GetAttributes().count("activation"), 0U)
              << activation_op_type << " should not fuse into a single-consumer NCHWc Conv";
        }
      }
    };

    NchwcOptimizerTester(build_test_case, check_nchwc_graph, opset_version);
  };

  // Gelu/QuickGelu must remain separate even with a single-consumer Conv input,
  // because the NCHWc Conv activation fuse guard only allows a fixed subset of
  // activations.
  test_case("Gelu", kOnnxDomain, 20);
  test_case("Gelu", kMSDomain);
  test_case("QuickGelu", kMSDomain);
}

TEST(NchwcOptimizerTests, MaxPoolTypeCheck) {
  auto build_test_case = [&](NchwcTestHelper& helper) {
    auto add_pool_node = [&](NchwcTestHelper& helper, NodeArg* input_arg) {
      auto* output_arg = helper.MakeOutput();
      auto& pool_node = helper.AddNode("MaxPool", {input_arg}, {output_arg});
      pool_node.AddAttribute("pads", std::vector<int64_t>{0, 0, 0, 0});
      pool_node.AddAttribute("kernel_shape", std::vector<int64_t>{3, 3});
    };

    const std::vector<int64_t> input_shape{1, 32, 13, 13};
    add_pool_node(helper, helper.MakeInput<float>(input_shape));
    add_pool_node(helper, helper.MakeInput<uint8_t>(input_shape));
  };

  auto check_nchwc_graph = [&](InferenceSessionWrapper& session) {
    auto op_to_count = CountOpsInGraph(session.GetGraph());
    EXPECT_EQ(op_to_count["MaxPool"], 1);
    EXPECT_EQ(op_to_count["com.microsoft.nchwc.MaxPool"], 1);
    EXPECT_EQ(op_to_count["com.microsoft.nchwc.ReorderInput"], 1);
    EXPECT_EQ(op_to_count["com.microsoft.nchwc.ReorderOutput"], 1);
  };

  // Verify that the optimizer checks the type of the MaxPool node.
  NchwcOptimizerTester(build_test_case, check_nchwc_graph, 12);
}

#endif

}  // namespace test
}  // namespace onnxruntime
