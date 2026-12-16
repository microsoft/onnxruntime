// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "core/optimizer/initializer.h"
#include "core/optimizer/transpose_optimization/onnx_transpose_optimization.h"
#include "core/optimizer/transpose_optimization/ort_optimizer_utils.h"
#include "core/optimizer/transpose_optimization/ort_transpose_optimization.h"
#include "test/test_environment.h"
#include "test/unittest_util/graph_transform_test_builder.h"
#include "test/util/include/asserts.h"
#include "test/util/include/default_providers.h"

namespace onnxruntime::test {
TEST(WebGpuResizeLayoutTest, OnlyEligibleBilinearScalesRemainNhwc) {
  for (int variant = 0; variant < 7; ++variant) {
    SCOPED_TRACE(variant);
    const auto& logger = DefaultLoggingManager().DefaultLogger();
    Model model("WebGpuResizeLayout", false, ModelMetaData(), PathString(),
                IOnnxRuntimeOpSchemaRegistryList(), {{kOnnxDomain, 18}}, {}, logger);
    auto& graph = model.MainGraph();
    ModelTestBuilder builder(graph);
    auto* x = builder.MakeInput<float>({1, 2, 3, 4}, 0.f, 1.f);
    auto* nchw = builder.MakeIntermediate();
    auto* resized = builder.MakeIntermediate();
    auto* output = builder.MakeOutput();
    auto* roi = variant == 6 ? builder.MakeInitializer<float>({0}, {}) : &graph.GetOrCreateNodeArg("", nullptr);
    const auto roi_name = roi->Name();
    std::vector<float> scales{1.f, 1.f, variant == 1 ? 1.f : 2.f, 3.f};
    if (variant == 4) scales = {2.f, 2.f};
    auto* scale = variant == 5 ? builder.MakeInput<float>({4}, scales)
                               : builder.MakeInitializer<float>({static_cast<int64_t>(scales.size())}, scales);
    auto& first = builder.AddNode("Transpose", {x}, {nchw});
    first.AddAttribute("perm", std::vector<int64_t>{0, 3, 1, 2});
    auto& resize = builder.AddNode("Resize", {nchw, roi, scale}, {resized});
    resize.AddAttribute("mode", variant == 2 ? "nearest" : "linear");
    if (variant == 3) resize.AddAttribute("antialias", int64_t{1});
    if (variant == 4) resize.AddAttribute("axes", std::vector<int64_t>{2, 3});
    auto& last = builder.AddNode("Transpose", {resized}, {output});
    last.AddAttribute("perm", std::vector<int64_t>{0, 2, 3, 1});
    for (auto& node : graph.Nodes()) node.SetExecutionProviderType(kWebGpuExecutionProvider);
    builder.SetGraphOutputs();
    ASSERT_STATUS_OK(graph.Resolve());
    auto api_graph = MakeApiGraph(graph, TestCPUExecutionProvider()->CreatePreferredAllocators()[0], kWebGpuExecutionProvider);
    const auto result = onnx_transpose_optimization::Optimize(
        *api_graph, kWebGpuExecutionProvider, OrtEPCostCheck, OrtExtendedHandlers());
    ASSERT_FALSE(result.error_msg.has_value()) << result.error_msg.value_or("");
    ASSERT_STATUS_OK(graph.Resolve());
    int transposes = 0;
    const Node* optimized_resize = nullptr;
    for (const auto& node : graph.Nodes()) {
      if (node.OpType() == "Transpose") {
        ++transposes;
      } else if (node.OpType() == "Resize") {
        optimized_resize = &node;
      }
    }

    const bool expect_nhwc = variant == 0 || variant == 6;
    EXPECT_EQ(transposes, expect_nhwc ? 0 : 2);
    if (expect_nhwc) {
      ASSERT_NE(optimized_resize, nullptr);
      EXPECT_EQ(optimized_resize->InputDefs()[1]->Name(), roi_name);
      const auto* scales_proto = graph.GetConstantInitializer(optimized_resize->InputDefs()[2]->Name(), false);
      ASSERT_NE(scales_proto, nullptr);
      const Initializer optimized_scales(graph, *scales_proto, graph.ModelPath());
      EXPECT_THAT(optimized_scales.DataAsSpan<float>(), testing::ElementsAre(1.f, 2.f, 3.f, 1.f));
    }
  }
}
}  // namespace onnxruntime::test
