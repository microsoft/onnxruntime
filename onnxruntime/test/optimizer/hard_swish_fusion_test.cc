// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <cmath>
#include <limits>
#include <string>
#include <type_traits>
#include <vector>

#include "gtest/gtest.h"

#include "core/graph/graph_utils.h"
#include "core/optimizer/conv_activation_fusion.h"
#include "core/optimizer/graph_transformer_mgr.h"
#include "core/optimizer/graph_transformer_utils.h"
#include "core/optimizer/hard_swish_fusion.h"
#include "core/session/onnxruntime_session_options_config_keys.h"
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
  float min = 0.0f;
  float max = 6.0f;
  float scale = 1.0f / 6.0f;
  int exposed_intermediate = -1;
  bool extra_consumer = false;
  bool different_input = false;
  bool different_provider = false;
  bool with_conv = false;
  bool conv_nhwc = false;
  int64_t conv_kernel_size = 1;
  bool broadcast_constant = false;
  bool scalar_input = false;
  bool reciprocal_output = false;
  std::vector<float> values;
};

template <typename T>
void BuildPattern(ModelTestBuilder& builder, const PatternOptions& options = {}) {
  const auto values = options.values.empty()
                          ? std::vector<float>{-6.0f, -3.001f, -2.999f, -0.2f, 0.0f, 0.3f, 2.999f, 6.0f}
                          : options.values;
  std::vector<T> input_values;
  input_values.reserve(values.size());
  for (auto value : values) input_values.emplace_back(value);
  auto* input = options.scalar_input
                    ? builder.MakeInput<T>({}, {T(1.0f)})
                    : builder.MakeInput<T>(options.conv_nhwc
                                               ? std::vector<int64_t>{1, 1, static_cast<int64_t>(input_values.size()), 1}
                                               : std::vector<int64_t>{1, 1, 1, static_cast<int64_t>(input_values.size())},
                                           input_values);
  if (options.with_conv) {
    auto* conv_output = builder.MakeIntermediate();
    const int64_t kernel_size = options.conv_kernel_size;
    std::vector<T> kernel(static_cast<size_t>(kernel_size * kernel_size), T(0.0f));
    kernel[kernel.size() / 2] = T(1.0f);
    auto* weights = builder.MakeInitializer<T>({1, 1, kernel_size, kernel_size}, kernel);
    auto& conv = builder.AddNode("Conv", {input, weights}, {conv_output}, options.conv_nhwc ? kMSInternalNHWCDomain : kOnnxDomain);
    conv.AddAttribute("pads", std::vector<int64_t>(4, kernel_size / 2));
    conv.SetExecutionProviderType(kWebGpuExecutionProvider);
    input = conv_output;
  }
  auto* three = options.broadcast_constant
                    ? builder.MakeInitializer<T>({1, 1, 1, 1}, {T(options.offset)})
                    : builder.MakeScalarInitializer<T>(T(options.offset));
  auto* zero = builder.MakeScalarInitializer<T>(T(options.min));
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
  if (options.reciprocal_output) {
    auto& reciprocal = builder.AddNode("Reciprocal", {output}, {builder.MakeOutput()});
    reciprocal.SetExecutionProviderType(kWebGpuExecutionProvider);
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
#if !defined(DISABLE_CONTRIB_OPS)
      GraphTransformerManager manager(2);
      ORT_RETURN_IF_ERROR(manager.Register(std::make_unique<ConvActivationFusion>(), TransformerLevel::Level2));
      ORT_RETURN_IF_ERROR(manager.ApplyTransformers(graph, TransformerLevel::Level2,
                                                    DefaultLoggingManager().DefaultLogger()));
      ORT_RETURN_IF_NOT(graph.NumberOfNodes() == 1, "Expected one fused Conv");
      const auto* activation = graph_utils::GetNodeAttribute(*graph.Nodes().begin(), "activation");
      ORT_RETURN_IF_NOT(activation && activation->s() == "HardSwish", "Missing fused Conv activation");
#else
      return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL, "Conv activation fusion requires contrib ops");
#endif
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

#if !defined(DISABLE_CONTRIB_OPS)
TEST(HardSwishFusionTest, ConvDiamondFuses) {
  PatternOptions options;
  options.with_conv = true;
  options.conv_nhwc = true;
  options.broadcast_constant = true;
  CheckPattern<float>(options, true);
  CheckPattern<MLFloat16>(options, true);
}
#endif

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

TEST(HardSwishFusionTest, PreserveNegativeZeroClipMinimum) {
  PatternOptions options;
  options.min = -0.0f;
  CheckPattern<float>(options, false);
  CheckPattern<MLFloat16>(options, false);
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
// A single FP16 rounding in HardSwish differs slightly from the unfused half intermediates.
constexpr double kHalfRelativeTolerance = 2.0 / 1024.0;
constexpr double kHalfSubnormalUlp = 0x1p-24;

template <typename T>
void CheckWebGpuValues(const PatternOptions& options = {}, double absolute_tolerance = 0.0,
                       double relative_tolerance = 0.0) {
  SCOPED_TRACE(::testing::Message() << "Conv=" << options.with_conv << ", Div=" << options.use_div);
  auto factory = [] { return DefaultWebGpuExecutionProvider(); };
  if (!factory()) {
    GTEST_SKIP() << "WebGPU execution provider is not available";
  }
  auto check = [&options](InferenceSessionWrapper& session) {
    auto counts = CountOpsInGraph(session.GetGraph());
    EXPECT_EQ(counts["HardSwish"], options.with_conv ? 0 : 1);
    EXPECT_EQ(counts["Clip"], 0);
  };
  RunWebGpuFusionTransformerTest([&options](ModelTestBuilder& builder) { BuildPattern<T>(builder, options); }, check,
                                 TransformerLevel::Level1, TransformerLevel::Level2, 21,
                                 absolute_tolerance, relative_tolerance, nullptr, factory,
                                 [](SessionOptions& session_options) {
                                   ORT_THROW_IF_ERROR(session_options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
                                 });
}

template <typename T>
void CheckWebGpuBoundaries(bool with_conv, bool use_div, float minimum, int64_t conv_kernel_size = 1) {
  const bool negative_minimum = std::signbit(minimum);
  SCOPED_TRACE(::testing::Message() << (std::is_same_v<T, float> ? "float" : "MLFloat16")
                                    << ", Conv=" << with_conv << ", Div=" << use_div
                                    << ", negative minimum=" << negative_minimum << ", kernel size=" << conv_kernel_size);
  auto factory = [] { return DefaultWebGpuExecutionProvider(); };
  if (!factory()) GTEST_SKIP() << "WebGPU execution provider is not available";
  PatternOptions options;
  options.with_conv = with_conv;
  options.conv_kernel_size = conv_kernel_size;
  options.use_div = use_div;
  options.min = minimum;
  options.reciprocal_output = true;
  options.values = {-65504.0f, -6.0f, -3.001953125f, -3.0f, -2.998046875f, -1.0f,
                    -0.0f, 0.0f, 1.0f, 2.094f, 2.244140625f, 2.998046875f, 3.0f, 6.0f, 65504.0f};
  NameMLValMap feeds;
  std::vector<std::string> output_names;
  auto build = [&](ModelTestBuilder& builder) {
    BuildPattern<T>(builder, options);
    feeds = builder.feeds_;
    output_names = builder.output_names_;
  };
  auto check = [&](InferenceSessionWrapper& session) {
    const bool expect_fusion = !negative_minimum;
    auto counts = CountOpsInGraph(session.GetGraph());
    EXPECT_EQ(counts["Clip"], expect_fusion ? 0 : 1);
    EXPECT_EQ(counts["HardSwish"], expect_fusion && !with_conv ? 1 : 0);
    if (expect_fusion && with_conv) {
      bool fused_conv = false;
      for (const auto& node : session.GetGraph().Nodes()) {
        const auto* activation = graph_utils::GetNodeAttribute(node, "activation");
        fused_conv |= activation && activation->s() == "HardSwish";
      }
      EXPECT_TRUE(fused_conv);
    }
    std::vector<OrtValue> actual;
    ASSERT_STATUS_OK(session.Run(RunOptions{}, feeds, output_names, &actual));
    ASSERT_EQ(actual.size(), 2u);
    auto as_float = [](T value) {
      if constexpr (std::is_same_v<T, float>)
        return value;
      else
        return value.ToFloat();
    };
    const auto* values = actual[0].Get<Tensor>().Data<T>();
    const auto* reciprocals = actual[1].Get<Tensor>().Data<T>();
    for (size_t i = 0; i < options.values.size(); ++i) {
      SCOPED_TRACE(i);
      if (options.values[i] <= -3.0f) {
        const float value = as_float(values[i]);
        const float reciprocal = as_float(reciprocals[i]);
        EXPECT_EQ(value, 0.0f);
        EXPECT_TRUE(std::isinf(reciprocal));
        EXPECT_EQ(std::signbit(reciprocal), std::signbit(value));
        // At x = -3, the unfused Clip can choose either sign when +0 ties with its -0 minimum.
        if (!negative_minimum || options.values[i] < -3.0f) {
          EXPECT_EQ(std::signbit(value), !negative_minimum);
        }
      }
    }
  };
  const double relative_tolerance = std::is_same_v<T, float>
                                        ? 2.0 * std::numeric_limits<float>::epsilon()
                                        : kHalfRelativeTolerance;
  RunWebGpuFusionTransformerTest(build, check, TransformerLevel::Level1, TransformerLevel::Level2,
                                 21, 0.0, relative_tolerance, nullptr, factory,
                                 [](SessionOptions& session_options) {
                                   ORT_THROW_IF_ERROR(session_options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
                                 });
}

TEST(HardSwishFusionTest, WebGpuFloatValues) {
  CheckWebGpuValues<float>();
}

TEST(HardSwishFusionTest, WebGpuHalfValues) {
  CheckWebGpuValues<MLFloat16>({}, kHalfSubnormalUlp, kHalfRelativeTolerance);
}

TEST(HardSwishFusionTest, WebGpuBoundaryZerosAndReciprocals) {
  for (bool use_div : {false, true}) {
    for (float minimum : {0.0f, -0.0f}) {
      CheckWebGpuBoundaries<float>(false, use_div, minimum);
      CheckWebGpuBoundaries<MLFloat16>(false, use_div, minimum);
    }
  }
}

#if !defined(DISABLE_CONTRIB_OPS)
TEST(HardSwishFusionTest, WebGpuConvBoundaryZerosAndReciprocals) {
  for (bool use_div : {false, true}) {
    CheckWebGpuBoundaries<float>(true, use_div, 0.0f);
    CheckWebGpuBoundaries<MLFloat16>(true, use_div, 0.0f);
    // A 3x3 kernel takes the non-pointwise path. Cin is 1 (odd), so Im2ColMatMul is declined for this convolution.
    CheckWebGpuBoundaries<MLFloat16>(true, use_div, 0.0f, 3);
  }
}
#endif

TEST(HardSwishFusionTest, WebGpuAllFiniteHalfValues) {
  PatternOptions options;
  for (uint32_t bits = 0; bits <= 0xffff; ++bits) {
    const float value = MLFloat16::FromBits(static_cast<uint16_t>(bits)).ToFloat();
    if (std::isfinite(value)) options.values.push_back(value);
  }
  CheckWebGpuValues<MLFloat16>(options, kHalfSubnormalUlp, kHalfRelativeTolerance);
  options.use_div = true;
  CheckWebGpuValues<MLFloat16>(options, kHalfSubnormalUlp, kHalfRelativeTolerance);
#if !defined(DISABLE_CONTRIB_OPS)
  // Conv epilogues can also differ by up to two half-subnormal ULPs.
  options.with_conv = true;
  options.use_div = false;
  CheckWebGpuValues<MLFloat16>(options, 2 * kHalfSubnormalUlp, kHalfRelativeTolerance);
  options.use_div = true;
  CheckWebGpuValues<MLFloat16>(options, 2 * kHalfSubnormalUlp, kHalfRelativeTolerance);
#endif
}
#endif

}  // namespace
}  // namespace onnxruntime::test
