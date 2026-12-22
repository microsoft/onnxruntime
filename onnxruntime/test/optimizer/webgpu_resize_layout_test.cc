// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <limits>
#include <type_traits>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "core/framework/session_state.h"
#include "core/optimizer/initializer.h"
#include "core/optimizer/layout_transformation/layout_transformation.h"
#include "core/session/onnxruntime_session_options_config_keys.h"
#include "test/test_environment.h"
#include "test/unittest_util/graph_transform_test_builder.h"
#include "test/util/include/asserts.h"
#include "test/util/include/compare_ortvalue.h"
#include "test/util/include/default_providers.h"

#if defined(USE_WEBGPU) && !defined(__wasm__) && !defined(ORT_USE_EP_API_ADAPTERS) && !defined(USE_EXTERNAL_DAWN)
#include "core/providers/webgpu/webgpu_context.h"
#endif

namespace onnxruntime::test {
namespace {

class WebGpuResizeLayoutTestExecutionProvider final : public IExecutionProvider {
 public:
  WebGpuResizeLayoutTestExecutionProvider() : IExecutionProvider(kWebGpuExecutionProvider) {}

  DataLayout GetPreferredLayout() const override { return DataLayout::NHWC; }

  std::optional<bool> ShouldConvertDataLayoutForOp(std::string_view domain, std::string_view op_type,
                                                   DataLayout target_layout) const override {
    if (domain == kOnnxDomain && op_type == "Resize") {
      return target_layout != DataLayout::NHWC;
    }
    return std::nullopt;
  }
};

const Node* ExpectResizeLayout(const Graph& graph, int expected_transposes) {
  int transposes = 0;
  const Node* resize = nullptr;
  for (const auto& node : graph.Nodes()) {
    if (node.OpType() == "Transpose") {
      ++transposes;
    } else if (node.OpType() == "Resize") {
      resize = &node;
    }
  }
  EXPECT_EQ(transposes, expected_transposes);
  EXPECT_NE(resize, nullptr);
  if (resize != nullptr) {
    EXPECT_EQ(resize->GetExecutionProviderType(), kWebGpuExecutionProvider);
  }
  return resize;
}

TEST(WebGpuResizeLayoutTest, OnlyEligibleResizeScalesRemainNhwc) {
  enum Variant {
    kEligible,
    kUnchangedHeight,
    kNearest,
    kNearestUnchangedHeight,
    kAntialias,
    kAxes,
    kDynamicScales,
    kEmptyRoi,
    kNonemptyRoi,
    kSizes,
    kSizesWithScales,
    kNonVectorScales,
    kInfiniteScale,
    kGraphOutput,
    kVariantCount,
  };
  const WebGpuResizeLayoutTestExecutionProvider webgpu_ep;
  const auto cpu_allocator = TestCPUExecutionProvider()->CreatePreferredAllocators()[0];
  for (int variant = 0; variant < kVariantCount; ++variant) {
    SCOPED_TRACE(variant);
    const auto& logger = DefaultLoggingManager().DefaultLogger();
    // Resize-11 shape inference accepts both optional inputs, allowing us to test the optimizer's guard.
    const int opset = variant == kSizesWithScales ? 11 : 18;
    Model model("WebGpuResizeLayout", false, ModelMetaData(), PathString(),
                IOnnxRuntimeOpSchemaRegistryList(), {{kOnnxDomain, opset}}, {}, logger);
    auto& graph = model.MainGraph();
    ModelTestBuilder builder(graph);
    const std::vector<int64_t> input_shape{1, 2, variant == kInfiniteScale ? -1 : 3, 4};
    auto* x = builder.MakeInput<float>(input_shape);
    auto* nchw = builder.MakeIntermediate();
    auto* output = builder.MakeOutput();
    auto* resized = variant == kGraphOutput ? output : builder.MakeIntermediate();
    auto* empty = &graph.GetOrCreateNodeArg("", nullptr);
    auto* roi = empty;
    if (variant == kEmptyRoi || variant == kSizesWithScales) {
      roi = builder.MakeInitializer<float>({0}, {});
    } else if (variant == kNonemptyRoi) {
      roi = builder.MakeInitializer<float>({8}, {0.f, 0.f, 0.f, 0.f, 1.f, 1.f, 1.f, 1.f});
    }
    const auto roi_name = roi->Name();
    std::vector<float> scales{1.f, 1.f, (variant == kUnchangedHeight || variant == kNearestUnchangedHeight) ? 1.f : 2.f, 3.f};
    if (variant == kAxes) {
      scales = {2.f, 3.f};
    } else if (variant == kInfiniteScale) {
      scales[3] = std::numeric_limits<float>::infinity();
    }
    auto* scale = empty;
    if (variant == kDynamicScales) {
      scale = builder.MakeInput<float>({4}, scales);
    } else if (variant != kSizes) {
      const auto shape = variant == kNonVectorScales ? std::vector<int64_t>{2, 2}
                                                     : std::vector<int64_t>{static_cast<int64_t>(scales.size())};
      scale = builder.MakeInitializer<float>(shape, scales);
    }
    std::vector<NodeArg*> resize_inputs{nchw, roi, scale};
    if (variant == kSizes || variant == kSizesWithScales) {
      resize_inputs.push_back(builder.MakeInitializer<int64_t>({4}, {1, 4, 4, 9}));
    }
    auto& first = builder.AddNode("Transpose", {x}, {nchw});
    first.AddAttribute("perm", std::vector<int64_t>{0, 3, 1, 2});
    auto& resize = builder.AddNode("Resize", resize_inputs, {resized});
    resize.AddAttribute("mode", (variant == kNearest || variant == kNearestUnchangedHeight) ? "nearest" : "linear");
    if (variant == kAntialias) resize.AddAttribute("antialias", int64_t{1});
    if (variant == kAxes) resize.AddAttribute("axes", std::vector<int64_t>{2, 3});
    if (variant != kGraphOutput) {
      auto& last = builder.AddNode("Transpose", {resized}, {output});
      last.AddAttribute("perm", std::vector<int64_t>{0, 2, 3, 1});
    }
    for (auto& node : graph.Nodes()) {
      node.SetExecutionProviderType(kWebGpuExecutionProvider);
    }
    builder.SetGraphOutputs();
    ASSERT_STATUS_OK(graph.Resolve());
    bool modified = false;
    ASSERT_STATUS_OK(layout_transformation::TransformLayoutForEP(graph, modified, webgpu_ep, cpu_allocator));
    ASSERT_STATUS_OK(graph.Resolve());
    const bool expect_nhwc = variant == kEligible || variant == kEmptyRoi || variant == kNearest ||
                             variant == kNearestUnchangedHeight;
    const int transposes_before = variant == kGraphOutput ? 1 : 2;
    const int expected_transposes = expect_nhwc ? 0 : transposes_before;
    const auto* optimized_resize = ExpectResizeLayout(graph, expected_transposes);
    ASSERT_NE(optimized_resize, nullptr);
    EXPECT_EQ(optimized_resize->InputDefs()[1]->Name(), roi_name);
    if (expect_nhwc || variant == kGraphOutput) {
      EXPECT_EQ(graph.GetProducerNode(output->Name()), optimized_resize);
      const auto* scales_proto = graph.GetConstantInitializer(optimized_resize->InputDefs()[2]->Name(), false);
      ASSERT_NE(scales_proto, nullptr);
      const Initializer optimized_scales(graph, *scales_proto, graph.ModelPath());
      const auto expected_scales = expect_nhwc
                                       ? std::vector<float>{scales[0], scales[2], scales[3], scales[1]}
                                       : scales;
      EXPECT_THAT(optimized_scales.DataAsSpan<float>(), testing::ElementsAreArray(expected_scales));
    }
  }
}

template <typename T>
class WebGpuResizeLayoutExecutionTest : public testing::Test {};

using ResizeElementTypes = testing::Types<float, MLFloat16>;
TYPED_TEST_SUITE(WebGpuResizeLayoutExecutionTest, ResizeElementTypes);

TYPED_TEST(WebGpuResizeLayoutExecutionTest, RewrittenResizeMatchesNchw) {
  auto nhwc_ep = DefaultWebGpuExecutionProvider(/*is_nhwc*/ true);
  if (!nhwc_ep) {
    GTEST_SKIP() << "WebGPU execution provider is not available.";
  }
#if defined(USE_WEBGPU) && !defined(__wasm__) && !defined(ORT_USE_EP_API_ADAPTERS) && !defined(USE_EXTERNAL_DAWN)
  if constexpr (std::is_same_v<TypeParam, MLFloat16>) {
    const auto& context = webgpu::WebGpuContextFactory::GetContext(nhwc_ep->GetDeviceId());
    if (!context.DeviceHasFeature(wgpu::FeatureName::ShaderF16)) {
      GTEST_SKIP() << "WebGPU adapter does not support shader-f16.";
    }
  }
#endif

  for (const std::string mode : {"linear", "nearest"}) {
    SCOPED_TRACE(mode);
    Model model("WebGpuResizeLayoutExecution", false, ModelMetaData(), PathString(),
                IOnnxRuntimeOpSchemaRegistryList(), {{kOnnxDomain, 18}}, {}, DefaultLoggingManager().DefaultLogger());
    auto& graph = model.MainGraph();
    ModelTestBuilder builder(graph);
    std::vector<TypeParam> input_data;
    for (int i = 0; i < 24; ++i) {
      input_data.emplace_back(static_cast<float>((i * 7) % 23 - 11) * 0.25f);
    }
    auto* input = builder.MakeInput<TypeParam>({1, 2, 3, 4}, input_data);
    auto* nchw = builder.MakeIntermediate();
    auto* resized = builder.MakeIntermediate();
    auto* output = builder.MakeOutput();
    auto* empty = &graph.GetOrCreateNodeArg("", nullptr);
    auto* scales = builder.MakeInitializer<float>({4}, {1.f, 1.f, 2.f, 3.f});
    builder.AddNode("Transpose", {input}, {nchw}).AddAttribute("perm", std::vector<int64_t>{0, 3, 1, 2});
    builder.AddNode("Resize", {nchw, empty, scales}, {resized}).AddAttribute("mode", mode);
    builder.AddNode("Transpose", {resized}, {output}).AddAttribute("perm", std::vector<int64_t>{0, 2, 3, 1});
    builder.SetGraphOutputs();
    ASSERT_STATUS_OK(graph.Resolve());
    const std::string model_bytes = model.ToProto().SerializeAsString();

    SessionOptions session_options;
    ASSERT_STATUS_OK(session_options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
    auto run = [&](std::unique_ptr<IExecutionProvider> ep, int expected_transposes,
                   const std::vector<float>& expected_scales, std::vector<OrtValue>& outputs) {
      ASSERT_NE(ep, nullptr);
      InferenceSessionWrapper session(session_options, GetEnvironment());
      ASSERT_STATUS_OK(session.RegisterExecutionProvider(std::move(ep)));
      ASSERT_STATUS_OK(session.Load(model_bytes.data(), static_cast<int>(model_bytes.size())));
      ASSERT_STATUS_OK(session.Initialize());
      const auto* resize = ExpectResizeLayout(session.GetGraph(), expected_transposes);
      ASSERT_NE(resize, nullptr);
      const auto& state = session.GetSessionState();
      int scales_index = -1;
      ASSERT_STATUS_OK(state.GetOrtValueNameIdxMap().GetIdx(resize->InputDefs()[2]->Name(), scales_index));
      const auto& initializers = state.GetInitializedTensors();
      const auto scales_initializer = initializers.find(scales_index);
      ASSERT_NE(scales_initializer, initializers.end());
      EXPECT_THAT(scales_initializer->second.Get<Tensor>().DataAsSpan<float>(), testing::ElementsAreArray(expected_scales));
      ASSERT_STATUS_OK(session.Run(builder.feeds_, builder.output_names_, &outputs));
      ASSERT_EQ(outputs.size(), 1u);
    };

    std::vector<OrtValue> nchw_outputs;
    ASSERT_NO_FATAL_FAILURE(run(DefaultWebGpuExecutionProvider(/*is_nhwc*/ false), 2, {1.f, 1.f, 2.f, 3.f}, nchw_outputs));
    std::vector<OrtValue> nhwc_outputs;
    ASSERT_NO_FATAL_FAILURE(run(std::move(nhwc_ep), 0, {1.f, 2.f, 3.f, 1.f}, nhwc_outputs));
    constexpr double tolerance = std::is_same_v<TypeParam, MLFloat16> ? 1e-3 : 1e-5;
    const auto [result, message] = CompareOrtValue(nhwc_outputs[0], nchw_outputs[0], tolerance, 0.0, false);
    EXPECT_EQ(result, COMPARE_RESULT::SUCCESS) << message;
    nhwc_ep = DefaultWebGpuExecutionProvider(/*is_nhwc*/ true);
  }
}

}  // namespace
}  // namespace onnxruntime::test
