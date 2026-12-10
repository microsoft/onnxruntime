// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#if !defined(DISABLE_CONTRIB_OPS)

#include <string>
#include <vector>

#include "gtest/gtest.h"

#include "core/graph/graph_utils.h"
#include "core/optimizer/conv_activation_fusion.h"
#include "core/optimizer/graph_transformer_mgr.h"
#include "core/optimizer/graph_transformer_utils.h"
#include "core/optimizer/hard_swish_fusion.h"
#include "test/optimizer/webgpu_fusion_test_util.h"
#include "test/test_environment.h"
#include "test/unittest_util/framework_test_utils.h"
#include "test/unittest_util/graph_transform_test_builder.h"
#include "test/util/include/asserts.h"
#include "test/util/include/default_providers.h"

namespace onnxruntime::test {
namespace {

struct PatternOptions {
  bool swap_inputs = false;
  bool scale_last = false;
  bool use_div = false;
  float offset = 3.0f;
  float max = 6.0f;
  float scale = 1.0f / 6.0f;
  int exposed_intermediate = -1;
  bool extra_consumer = false;
  bool different_input = false;
  bool different_provider = false;
  bool with_conv = false;
  bool broadcast_constant = false;
  bool scalar_input = false;
};

template <typename T>
void BuildPattern(ModelTestBuilder& builder, const PatternOptions& options = {}) {
  auto* input = options.scalar_input
                    ? builder.MakeInput<T>({}, {T(1.0f)})
                    : builder.MakeInput<T>({1, 2, 4, 1},
                                           {T(-6.0f), T(-3.001f), T(-2.999f), T(-0.2f),
                                            T(0.0f), T(0.3f), T(2.999f), T(6.0f)});
  if (options.with_conv) {
    auto* conv_output = builder.MakeIntermediate();
    auto* weights = builder.MakeInitializer<T>({1, 1, 1, 1}, {T(1.0f)});
    auto& conv = builder.AddNode("Conv", {input, weights}, {conv_output}, kMSInternalNHWCDomain);
    conv.SetExecutionProviderType(kWebGpuExecutionProvider);
    input = conv_output;
  }
  auto* three = options.broadcast_constant
                    ? builder.MakeInitializer<T>({1, 1, 1, 1}, {T(options.offset)})
                    : builder.MakeScalarInitializer<T>(T(options.offset));
  auto* zero = builder.MakeScalarInitializer<T>(T(0.0f));
  auto* six = builder.MakeScalarInitializer<T>(T(options.max));
  auto* scale = builder.MakeScalarInitializer<T>(T(options.use_div ? 6.0f : options.scale));
  NodeArg* intermediate[3];
  for (int i = 0; i < 3; ++i) {
    intermediate[i] = options.exposed_intermediate == i ? builder.MakeOutput() : builder.MakeIntermediate();
  }
  auto* output = builder.MakeOutput();

  auto add_binary = [&](const char* op, NodeArg* left, NodeArg* right, NodeArg* out, bool swap) -> Node& {
    auto& node = swap ? builder.AddNode(op, {right, left}, {out}) : builder.AddNode(op, {left, right}, {out});
    node.SetExecutionProviderType(kWebGpuExecutionProvider);
    return node;
  };
  add_binary("Add", input, three, intermediate[0], options.swap_inputs);
  auto& clip = builder.AddNode("Clip", {intermediate[0], zero, six}, {intermediate[1]});
  clip.SetExecutionProviderType(options.different_provider ? kCpuExecutionProvider : kWebGpuExecutionProvider);
  if (options.extra_consumer) {
    auto& identity = builder.AddNode("Identity", {intermediate[1]}, {builder.MakeOutput()});
    identity.SetExecutionProviderType(kWebGpuExecutionProvider);
  }
  auto* mul_input = options.different_input ? builder.MakeInput<T>({1, 2, 4, 1}, T(-1.0f), T(1.0f)) : input;
  auto add_scale = [&](NodeArg* value, NodeArg* out) {
    add_binary(options.use_div ? "Div" : "Mul", value, scale, out, options.swap_inputs && !options.use_div);
  };
  if (options.scale_last) {
    add_binary("Mul", intermediate[1], mul_input, intermediate[2], options.swap_inputs);
    add_scale(intermediate[2], output);
  } else {
    add_scale(intermediate[1], intermediate[2]);
    add_binary("Mul", intermediate[2], mul_input, output, options.swap_inputs);
  }
}

std::unique_ptr<GraphTransformer> RegisteredFusion() {
  SessionOptions options;
  auto ep = TestCPUExecutionProvider();
  auto transforms = optimizer_utils::GenerateTransformers(
      TransformerLevel::Level2, options, *ep, DefaultLoggingManager().DefaultLogger());
  for (auto& transform : transforms) {
    if (transform->Name() == "HardSwishFusion") {
      return std::move(transform);
    }
  }
  return nullptr;
}

template <typename T>
void CheckPattern(const PatternOptions& options, bool expect_fusion, int opset = 21) {
  auto transform = RegisteredFusion();
  ASSERT_NE(transform, nullptr);
  EXPECT_EQ(transform->GetCompatibleExecutionProviders(),
            (InlinedHashSet<std::string_view>{kWebGpuExecutionProvider}));
  auto check = [expect_fusion, &options](Graph& graph) -> Status {
    auto counts = CountOpsInGraph(graph);
    ORT_RETURN_IF_NOT(counts["HardSwish"] == (expect_fusion ? 1 : 0), "Unexpected HardSwish count");
    ORT_RETURN_IF_NOT(counts["Clip"] == (expect_fusion ? 0 : 1), "Unexpected Clip count");
    if (expect_fusion && options.with_conv) {
      GraphTransformerManager manager(2);
      ORT_RETURN_IF_ERROR(manager.Register(std::make_unique<ConvActivationFusion>(), TransformerLevel::Level2));
      ORT_RETURN_IF_ERROR(manager.ApplyTransformers(graph, TransformerLevel::Level2,
                                                    DefaultLoggingManager().DefaultLogger()));
      ORT_RETURN_IF_NOT(graph.NumberOfNodes() == 1, "Expected one fused Conv");
      const auto* activation = graph_utils::GetNodeAttribute(*graph.Nodes().begin(), "activation");
      ORT_RETURN_IF_NOT(activation && activation->s() == "HardSwish", "Missing fused Conv activation");
    }
    return Status::OK();
  };
  const auto& logger = DefaultLoggingManager().DefaultLogger();
  Model model("HardSwishFusionTest", false, ModelMetaData(), PathString(), IOnnxRuntimeOpSchemaRegistryList(),
              {{kOnnxDomain, opset}, {kMSDomain, 1}, {kMSInternalNHWCDomain, opset}}, {}, logger);
  Graph& graph = model.MainGraph();
  ModelTestBuilder builder(graph);
  BuildPattern<T>(builder, options);
  builder.SetGraphOutputs();
  ASSERT_STATUS_OK(graph.Resolve());
  bool modified = false;
  ASSERT_STATUS_OK(transform->Apply(graph, modified, logger));
  EXPECT_EQ(modified, expect_fusion);
  ASSERT_STATUS_OK(graph.Resolve());
  ASSERT_STATUS_OK(check(graph));
}

TEST(HardSwishFusionTest, FloatAndHalfVariants) {
  for (bool swap : {false, true}) {
    for (bool scale_last : {false, true}) {
      for (bool use_div : {false, true}) {
        for (int opset : {14, 21, 22}) {
          SCOPED_TRACE(::testing::Message() << swap << "," << scale_last << "," << use_div << "," << opset);
          PatternOptions options;
          options.swap_inputs = swap;
          options.scale_last = scale_last;
          options.use_div = use_div;
          CheckPattern<float>(options, !scale_last, opset);
          CheckPattern<MLFloat16>(options, !scale_last, opset);
        }
      }
    }
  }
}

TEST(HardSwishFusionTest, ConvDiamondFuses) {
  PatternOptions options;
  options.with_conv = true;
  options.broadcast_constant = true;
  CheckPattern<float>(options, true);
  CheckPattern<MLFloat16>(options, true);
}

TEST(HardSwishFusionTest, PreserveBroadcastOutputRank) {
  PatternOptions options;
  options.scalar_input = true;
  CheckPattern<float>(options, true);
  options.broadcast_constant = true;
  CheckPattern<float>(options, false);
}

TEST(HardSwishFusionTest, RejectIncorrectConstants) {
  PatternOptions options;
  options.offset = 2.0f;
  CheckPattern<float>(options, false);
  options = {};
  options.max = 5.0f;
  CheckPattern<float>(options, false);
  options = {};
  options.scale = 0.2f;
  CheckPattern<float>(options, false);
}

TEST(HardSwishFusionTest, PreserveExposedIntermediates) {
  for (int i = 0; i < 3; ++i) {
    PatternOptions options;
    options.exposed_intermediate = i;
    CheckPattern<float>(options, false);
  }
  PatternOptions options;
  options.extra_consumer = true;
  CheckPattern<float>(options, false);
}

TEST(HardSwishFusionTest, RejectDifferentInputOrProvider) {
  PatternOptions options;
  options.different_input = true;
  CheckPattern<float>(options, false);
  options = {};
  options.different_provider = true;
  CheckPattern<float>(options, false);
}

TEST(HardSwishFusionTest, PreserveUnsupportedOpsetAndDtype) {
  CheckPattern<float>({}, false, 13);
  CheckPattern<double>({}, false);
}

#ifdef USE_WEBGPU
template <typename T>
void CheckWebGpuValues() {
  auto factory = [] { return DefaultWebGpuExecutionProvider(); };
  if (!factory()) {
    GTEST_SKIP() << "WebGPU execution provider is not available";
  }
  auto check = [](InferenceSessionWrapper& session) {
    auto counts = CountOpsInGraph(session.GetGraph());
    EXPECT_EQ(counts["HardSwish"], 1);
    EXPECT_EQ(counts["Clip"], 0);
  };
  RunWebGpuFusionTransformerTest([](ModelTestBuilder& builder) { BuildPattern<T>(builder); }, check,
                                 TransformerLevel::Level1, TransformerLevel::Level2, 21,
                                 0.005, 0.005, nullptr, factory);
}

TEST(HardSwishFusionTest, WebGpuFloatValues) {
  CheckWebGpuValues<float>();
}

TEST(HardSwishFusionTest, WebGpuHalfValues) {
  CheckWebGpuValues<MLFloat16>();
}
#endif

}  // namespace
}  // namespace onnxruntime::test

#endif  // !defined(DISABLE_CONTRIB_OPS)
