// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#if !defined(ORT_MINIMAL_BUILD) && !defined(DISABLE_CONTRIB_OPS)

#include <string>
#include <vector>

#include "gtest/gtest.h"

#include "core/graph/graph.h"
#include "core/graph/graph_utils.h"
#include "core/optimizer/conv_add_act_fusion.h"
#include "core/optimizer/graph_transformer_mgr.h"
#include "test/test_environment.h"
#include "test/unittest_util/graph_transform_test_builder.h"
#include "test/util/include/asserts.h"

namespace onnxruntime {
namespace test {
namespace {

const Node* FindNode(const Graph& graph, const std::string& domain, const std::string& op_type) {
  for (const auto& node : graph.Nodes()) {
    if (node.Domain() == domain && node.OpType() == op_type) {
      return &node;
    }
  }
  return nullptr;
}

int CountNodes(const Graph& graph, const std::string& domain, const std::string& op_type) {
  int count = 0;
  for (const auto& node : graph.Nodes()) {
    if (node.Domain() == domain && node.OpType() == op_type) {
      ++count;
    }
  }
  return count;
}

void BuildConvAddRelu(ModelTestBuilder& builder, int64_t output_channels,
                      const std::vector<int64_t>& input_shape,
                      const std::vector<int64_t>& residual_shape,
                      const std::string& add_ep, const std::string& relu_ep) {
  auto* input = builder.MakeInput<float>(input_shape, -1.0f, 1.0f);
  auto* weight = builder.MakeInitializer<float>({output_channels, input_shape[3], 3, 3}, -1.0f, 1.0f);
  auto* bias = builder.MakeInitializer<float>({output_channels}, -1.0f, 1.0f);
  auto* residual = builder.MakeInput<float>(residual_shape, -1.0f, 1.0f);
  auto* conv_out = builder.MakeIntermediate();
  auto* add_out = builder.MakeIntermediate();
  auto* output = builder.MakeOutput();
  auto& conv = builder.AddNode("Conv", {input, weight, bias}, {conv_out}, kMSInternalNHWCDomain);
  conv.AddAttribute("group", int64_t{1});
  conv.AddAttribute("kernel_shape", std::vector<int64_t>{3, 3});
  conv.AddAttribute("pads", std::vector<int64_t>{1, 1, 1, 1});
  conv.AddAttribute("strides", std::vector<int64_t>{1, 1});
  conv.AddAttribute("dilations", std::vector<int64_t>{1, 1});
  conv.SetExecutionProviderType(kWebGpuExecutionProvider);
  auto& add = builder.AddNode("Add", {conv_out, residual}, {add_out});
  add.SetExecutionProviderType(add_ep);
  auto& relu = builder.AddNode("Relu", {add_out}, {output});
  relu.SetExecutionProviderType(relu_ep);
}

void RunFusionTest(int64_t output_channels, const std::vector<int64_t>& input_shape,
                   const std::vector<int64_t>& residual_shape, const std::string& add_ep,
                   const std::string& relu_ep, bool expect_fused, bool expect_activation) {
  Model model("WebGpuConvAddActivationFusion", false, ModelMetaData(), PathString(),
              IOnnxRuntimeOpSchemaRegistryList(),
              {{kOnnxDomain, 13}, {kMSDomain, 1}, {kMSInternalNHWCDomain, 13}},
              {}, DefaultLoggingManager().DefaultLogger());
  Graph& graph = model.MainGraph();
  ModelTestBuilder builder(graph);
  BuildConvAddRelu(builder, output_channels, input_shape, residual_shape, add_ep, relu_ep);
  builder.SetGraphOutputs();
  ASSERT_STATUS_OK(graph.Resolve());

  GraphTransformerManager transformer_mgr{5};
  ASSERT_STATUS_OK(transformer_mgr.Register(std::make_unique<ConvAddActivationFusion>(), TransformerLevel::Level3));
  ASSERT_STATUS_OK(transformer_mgr.ApplyTransformers(graph, TransformerLevel::Level3,
                                                     DefaultLoggingManager().DefaultLogger()));

  const Node* conv = FindNode(graph, kMSInternalNHWCDomain, "Conv");
  ASSERT_NE(conv, nullptr);
  if (expect_fused) {
    EXPECT_EQ(CountNodes(graph, kOnnxDomain, "Add"), 0);
    EXPECT_EQ(conv->InputDefs().size(), 4u);
  } else {
    EXPECT_EQ(CountNodes(graph, kOnnxDomain, "Add"), 1);
    EXPECT_EQ(conv->InputDefs().size(), 3u);
  }
  const auto* activation = graph_utils::GetNodeAttribute(*conv, "activation");
  if (expect_activation) {
    ASSERT_NE(activation, nullptr);
    EXPECT_EQ(activation->s(), "Relu");
    EXPECT_EQ(CountNodes(graph, kOnnxDomain, "Relu"), 0);
  } else {
    EXPECT_EQ(activation, nullptr);
    EXPECT_EQ(CountNodes(graph, kOnnxDomain, "Relu"), 1);
  }
}

TEST(WebGpuConvAddActivationFusionTest, FusesSameShapeAndBroadcastResidual) {
  RunFusionTest(32, {1, 9, 11, 8}, {1, 9, 11, 32}, kWebGpuExecutionProvider, kWebGpuExecutionProvider,
                /*expect_fused=*/true, /*expect_activation=*/true);
  RunFusionTest(32, {1, 9, 11, 8}, {1, 1, 1, 32}, kWebGpuExecutionProvider, kWebGpuExecutionProvider,
                /*expect_fused=*/true, /*expect_activation=*/true);
}

TEST(WebGpuConvAddActivationFusionTest, RejectsIneligibleConvAndChannelBroadcast) {
  RunFusionTest(24, {1, 9, 11, 8}, {1, 9, 11, 24}, kWebGpuExecutionProvider, kWebGpuExecutionProvider,
                /*expect_fused=*/false, /*expect_activation=*/false);
  RunFusionTest(32, {1, 9, 11, 8}, {1, 9, 11, 1}, kWebGpuExecutionProvider, kWebGpuExecutionProvider,
                /*expect_fused=*/false, /*expect_activation=*/false);
}

TEST(WebGpuConvAddActivationFusionTest, RejectsConvOutputBroadcast) {
  RunFusionTest(32, {1, 1, 1, 8}, {1, 9, 11, 32}, kWebGpuExecutionProvider, kWebGpuExecutionProvider,
                /*expect_fused=*/false, /*expect_activation=*/false);
}

TEST(WebGpuConvAddActivationFusionTest, RejectsMixedExecutionProviderAdd) {
  RunFusionTest(32, {1, 9, 11, 8}, {1, 9, 11, 32}, kCpuExecutionProvider, kWebGpuExecutionProvider,
                /*expect_fused=*/false, /*expect_activation=*/false);
}

TEST(WebGpuConvAddActivationFusionTest, DoesNotFuseMixedExecutionProviderActivation) {
  RunFusionTest(32, {1, 9, 11, 8}, {1, 9, 11, 32}, kWebGpuExecutionProvider, kCpuExecutionProvider,
                /*expect_fused=*/true, /*expect_activation=*/false);
}

}  // namespace
}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD) && !defined(DISABLE_CONTRIB_OPS)
