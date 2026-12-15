// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#if !defined(DISABLE_CONTRIB_OPS)

#include <algorithm>
#include <memory>

#include "gtest/gtest.h"
#include "core/framework/execution_providers.h"
#include "core/optimizer/graph_transformer_utils.h"
#include "core/optimizer/squeeze_excitation_fusion.h"
#include "core/providers/cpu/cpu_execution_provider.h"
#include "test/test_environment.h"
#include "test/unittest_util/graph_transform_test_builder.h"
#include "test/util/include/asserts.h"

namespace onnxruntime::test {
namespace {
struct SEOptions {
  bool pool_add = false;
  bool expose_add = false;
  bool expose_projection = false;
  bool cross_provider = false;
  bool broadcast_scale = false;
  bool swap_mul = false;
  bool dynamic_weight = false;
  bool output_projection = false;
  bool projection_enabled = false;
  bool large_spatial = false;
  bool expose_scale = false;
  bool strided_projection = false;
  bool dynamic_projection = false;
  int64_t channels = 16;
  int64_t hidden = 8;
};

template <typename T>
void CheckSE(const SEOptions& options, bool expected) {
  const auto& logger = DefaultLoggingManager().DefaultLogger();
  Model model("SEFusionTest", false, ModelMetaData(), PathString(), IOnnxRuntimeOpSchemaRegistryList(),
              {{kOnnxDomain, 18}, {kMSDomain, 1}, {kMSInternalNHWCDomain, 18}}, {}, logger);
  Graph& graph = model.MainGraph();
  ModelTestBuilder builder(graph);
  const std::vector<int64_t> shape{2, options.large_spatial ? 72 : 3, options.large_spatial ? 128 : 7, options.channels};
  auto* x_input = builder.MakeInput<T>(shape, T(-1.0f), T(1.0f));
  auto* x = builder.MakeIntermediate();
  builder.AddNode("Identity", {x_input}, {x}).SetExecutionProviderType(kWebGpuExecutionProvider);
  auto* source = x;
  if (options.pool_add) {
    auto* other_input = builder.MakeInput<T>(shape, T(-1.0f), T(1.0f));
    auto* other = builder.MakeIntermediate();
    builder.AddNode("Identity", {other_input}, {other}).SetExecutionProviderType(kWebGpuExecutionProvider);
    source = options.expose_add ? builder.MakeOutput() : builder.MakeIntermediate();
    builder.AddNode("Add", {x, other}, {source}).SetExecutionProviderType(kWebGpuExecutionProvider);
  }
  auto* pooled = builder.MakeIntermediate();
  auto* projected = options.expose_projection ? builder.MakeOutput() : builder.MakeIntermediate();
  auto* gates = builder.MakeIntermediate();
  auto* output = options.output_projection && !options.expose_scale ? builder.MakeIntermediate() : builder.MakeOutput();
  builder.AddNode("GlobalAveragePool", {source}, {pooled}, kMSInternalNHWCDomain)
      .SetExecutionProviderType(kWebGpuExecutionProvider);
  const std::vector<int64_t> w1_shape{options.hidden, options.channels, 1, 1};
  auto* w1 = options.dynamic_weight ? builder.MakeInput<T>(w1_shape, T(-.1f), T(.1f))
                                    : builder.MakeInitializer<T>(w1_shape, T(-.1f), T(.1f));
  auto* b1 = builder.MakeInitializer<T>({options.hidden}, T(-.1f), T(.1f));
  auto* w2 = builder.MakeInitializer<T>({options.channels, options.hidden, 1, 1}, T(-.1f), T(.1f));
  auto* b2 = builder.MakeInitializer<T>({options.channels}, T(-.1f), T(.1f));
  auto& first = builder.AddNode("Conv", {pooled, w1, b1}, {projected}, kMSInternalNHWCDomain);
  first.AddAttribute("activation", "Relu");
  first.SetExecutionProviderType(kWebGpuExecutionProvider);
  auto& second = builder.AddNode("Conv", {projected, w2, b2}, {gates}, kMSInternalNHWCDomain);
  second.AddAttribute("activation", "Sigmoid");
  second.SetExecutionProviderType(options.cross_provider ? kCpuExecutionProvider : kWebGpuExecutionProvider);
  auto* scaled = x;
  if (options.broadcast_scale) scaled = builder.MakeInput<T>({2, 3, 7, 1}, T(-1.0f), T(1.0f));
  builder.AddNode("Mul", options.swap_mul ? std::vector<NodeArg*>{gates, scaled} : std::vector<NodeArg*>{scaled, gates}, {output})
      .SetExecutionProviderType(kWebGpuExecutionProvider);
  if (options.output_projection) {
    auto* sum = builder.MakeIntermediate();
    builder.AddNode("Add", {output, x}, {sum}).SetExecutionProviderType(kWebGpuExecutionProvider);
    const std::vector<int64_t> w3_shape{8, options.channels, 1, 1};
    auto* w3 = options.dynamic_projection ? builder.MakeInput<T>(w3_shape, T(-.1f), T(.1f))
                                          : builder.MakeInitializer<T>(w3_shape, T(-.1f), T(.1f));
    auto* b3 = builder.MakeInitializer<T>({8}, T(-.1f), T(.1f));
    auto* final_output = builder.MakeOutput();
    auto& conv = builder.AddNode("Conv", {sum, w3, b3}, {final_output}, kMSInternalNHWCDomain);
    conv.SetExecutionProviderType(kWebGpuExecutionProvider);
    if (options.strided_projection) conv.AddAttribute("strides", std::vector<int64_t>{2, 2});
  }
  builder.SetGraphOutputs();
  ASSERT_STATUS_OK(graph.Resolve());
  SqueezeExcitationFusion transform(options.projection_enabled);
  bool modified = false;
  ASSERT_STATUS_OK(transform.Apply(graph, modified, logger));
  EXPECT_EQ(modified, expected);
  int fused_count = 0;
  for (const auto& node : graph.Nodes()) {
    if (node.OpType() != "SqueezeExcitation") continue;
    ++fused_count;
    const bool folded_add = options.pool_add && !options.expose_add;
    const bool output_projected = options.output_projection && options.projection_enabled && options.large_spatial &&
                                  !options.expose_scale && !options.strided_projection && !options.dynamic_projection;
    EXPECT_EQ(node.InputDefs().size(), folded_add ? 11u : output_projected ? 10u
                                                                           : 6u);
    EXPECT_EQ(node.GetInputEdgesCount(), (folded_add ? 3u : 2u) + (output_projected ? 1u : 0u));
    if (output_projected) {
      EXPECT_TRUE(node.InputDefs()[6]->Exists());
      EXPECT_TRUE(node.InputDefs()[9]->Exists());
      EXPECT_FALSE(node.InputDefs()[8]->Exists());
    }
    EXPECT_EQ(node.GetExecutionProviderType(), kWebGpuExecutionProvider);
  }
  EXPECT_EQ(fused_count, expected ? 1 : 0);
  ASSERT_STATUS_OK(graph.Resolve());
}

TEST(SqueezeExcitationFusionTest, SkipsRegistrationWhenWebGpuKernelIsUnavailable) {
  class WebGpuProviderWithoutKernels final : public IExecutionProvider {
   public:
    WebGpuProviderWithoutKernels() : IExecutionProvider(kWebGpuExecutionProvider) {}
  };

  SessionOptions session_options;
  ASSERT_STATUS_OK(session_options.config_options.AddConfigEntry("optimization.enable_webgpu_se_fusion", "1"));
  ExecutionProviders execution_providers;
  ASSERT_STATUS_OK(execution_providers.Add(kWebGpuExecutionProvider, std::make_shared<WebGpuProviderWithoutKernels>()));
  CPUExecutionProvider cpu_ep{CPUExecutionProviderInfo{}};
  const auto& logger = DefaultLoggingManager().DefaultLogger();
  const auto transformers = optimizer_utils::GenerateTransformers(
      TransformerLevel::Level2, session_options, cpu_ep, logger, {}, nullptr, &execution_providers);

  EXPECT_TRUE(std::none_of(transformers.begin(), transformers.end(), [](const auto& transformer) {
    return transformer->Name() == "SqueezeExcitationFusion";
  }));
}

TEST(SqueezeExcitationFusionTest, FloatAndHalf) {
  for (bool add : {false, true}) {
    for (bool swap : {false, true}) {
      SEOptions o;
      o.pool_add = add;
      o.swap_mul = swap;
      CheckSE<float>(o, true);
      CheckSE<MLFloat16>(o, true);
    }
  }
}

TEST(SqueezeExcitationFusionTest, PreserveExposedNodes) {
  SEOptions o;
  o.pool_add = o.expose_add = true;
  CheckSE<float>(o, true);
  o = {};
  o.expose_projection = true;
  CheckSE<float>(o, false);
}

TEST(SqueezeExcitationFusionTest, LargeOutputProjection) {
  for (bool pool_add : {false, true}) {
    SEOptions o;
    o.pool_add = pool_add;
    o.output_projection = o.projection_enabled = o.large_spatial = true;
    CheckSE<float>(o, true);
    CheckSE<MLFloat16>(o, true);
  }
}

TEST(SqueezeExcitationFusionTest, PreserveUnsupportedOutputProjection) {
  for (int rejected = 0; rejected < 5; ++rejected) {
    SEOptions o;
    o.output_projection = true;
    o.projection_enabled = rejected != 0;
    o.large_spatial = rejected != 1;
    o.expose_scale = rejected == 2;
    o.strided_projection = rejected == 3;
    o.dynamic_projection = rejected == 4;
    CheckSE<float>(o, true);
  }
}

TEST(SqueezeExcitationFusionTest, RejectUnsupportedPatterns) {
  SEOptions o;
  o.cross_provider = true;
  CheckSE<float>(o, false);
  o = {};
  o.broadcast_scale = true;
  CheckSE<float>(o, false);
  o = {};
  o.dynamic_weight = true;
  CheckSE<float>(o, false);
  o = {};
  o.channels = 18;
  CheckSE<float>(o, false);
  o = {};
  o.hidden = 129;
  CheckSE<float>(o, false);
}
}  // namespace
}  // namespace onnxruntime::test

#endif  // !defined(DISABLE_CONTRIB_OPS)
