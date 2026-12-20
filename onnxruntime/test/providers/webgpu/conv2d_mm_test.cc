// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <array>
#include <cstdint>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

#include "gtest/gtest.h"

#include "core/graph/model.h"
#include "core/session/onnxruntime_session_options_config_keys.h"
#include "default_providers.h"
#include "test/providers/provider_test_utils.h"
#include "test/unittest_util/framework_test_utils.h"
#include "test/unittest_util/graph_transform_test_builder.h"
#include "test/util/include/asserts.h"
#include "test/util/include/inference_session_wrapper.h"

namespace onnxruntime {
namespace test {
namespace {

template <typename T>
void RunConv2dMMInputChannelsTest(int64_t input_channels, bool weights_are_initializers,
                                  bool use_same_upper = false) {
  auto webgpu_ep = DefaultWebGpuExecutionProvider();
  if (!webgpu_ep) {
    GTEST_SKIP() << "WebGPU execution provider is not available.";
  }

  constexpr int64_t batch = 2;
  constexpr int64_t height = 8;
  constexpr int64_t width = 8;
  constexpr int64_t output_channels = 16;
  constexpr int64_t kernel_size = 3;
  std::vector<float> input(static_cast<size_t>(batch * input_channels * height * width));
  std::vector<float> weights(static_cast<size_t>(output_channels * input_channels * kernel_size * kernel_size));
  std::vector<float> bias(static_cast<size_t>(output_channels));
  std::vector<float> expected(static_cast<size_t>(batch * output_channels * height * width));
  // Distinct channel values expose reads from the wrong input-channel triplet.
  // Binary fractions keep both the inputs and the reference accumulation exact.
  for (size_t i = 0; i < input.size(); ++i) {
    input[i] = static_cast<float>(static_cast<int64_t>(i % 37) - 18) / 8.0f;
  }
  for (size_t i = 0; i < weights.size(); ++i) {
    weights[i] = static_cast<float>(static_cast<int64_t>(i % 11) - 5) / 16.0f;
  }
  for (int64_t c = 0; c < output_channels; ++c) {
    bias[static_cast<size_t>(c)] = static_cast<float>(c - 8) / 8.0f;
  }
  for (int64_t n = 0; n < batch; ++n) {
    for (int64_t oc = 0; oc < output_channels; ++oc) {
      for (int64_t h = 0; h < height; ++h) {
        for (int64_t w = 0; w < width; ++w) {
          float sum = bias[static_cast<size_t>(oc)];
          for (int64_t ic = 0; ic < input_channels; ++ic) {
            for (int64_t kh = 0; kh < kernel_size; ++kh) {
              for (int64_t kw = 0; kw < kernel_size; ++kw) {
                const int64_t ih = h + kh - 1;
                const int64_t iw = w + kw - 1;
                if (ih < 0 || ih >= height || iw < 0 || iw >= width) {
                  continue;
                }
                const size_t input_index = static_cast<size_t>(((n * input_channels + ic) * height + ih) * width + iw);
                const size_t weight_index =
                    static_cast<size_t>(((oc * input_channels + ic) * kernel_size + kh) * kernel_size + kw);
                sum += input[input_index] * weights[weight_index];
              }
            }
          }
          expected[static_cast<size_t>(((n * output_channels + oc) * height + h) * width + w)] = sum;
        }
      }
    }
  }

  OpTester test("Conv", 11);
  test.AddAttribute("kernel_shape", std::vector<int64_t>{kernel_size, kernel_size});
  if (use_same_upper) {
    test.AddAttribute("auto_pad", "SAME_UPPER");
  } else {
    test.AddAttribute("pads", std::vector<int64_t>{1, 1, 1, 1});
  }
  test.AddInput<T>("X", {batch, input_channels, height, width}, std::vector<T>(input.begin(), input.end()));
  test.AddInput<T>("W", {output_channels, input_channels, kernel_size, kernel_size},
                   std::vector<T>(weights.begin(), weights.end()), weights_are_initializers);
  test.AddInput<T>("B", {output_channels}, std::vector<T>(bias.begin(), bias.end()), weights_are_initializers);
  test.AddOutput<T>("Y", {batch, output_channels, height, width}, std::vector<T>(expected.begin(), expected.end()));
  SessionOptions options;
  ASSERT_STATUS_OK(options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
  test.Config(options).ConfigEp(std::move(webgpu_ep)).RunWithConfig();
}

class Conv2dMMInputChannelsTest : public ::testing::TestWithParam<std::tuple<int64_t, bool>> {};

TEST_P(Conv2dMMInputChannelsTest, Float) {
  const auto [input_channels, weights_are_initializers] = GetParam();
  RunConv2dMMInputChannelsTest<float>(input_channels, weights_are_initializers);
}

TEST_P(Conv2dMMInputChannelsTest, Float16) {
  const auto [input_channels, weights_are_initializers] = GetParam();
  RunConv2dMMInputChannelsTest<MLFloat16>(input_channels, weights_are_initializers);
}

// Three channels only reads the first triplet. Larger multiples of three must
// also read subsequent triplets. Include scalar and vec4 dispatch controls.
INSTANTIATE_TEST_SUITE_P(
    Conv_WebGPU, Conv2dMMInputChannelsTest,
    ::testing::Combine(::testing::Values(int64_t{3}, int64_t{6}, int64_t{9}, int64_t{15},
                                         int64_t{5}, int64_t{4}, int64_t{8}, int64_t{12}, int64_t{20}),
                       ::testing::Bool()));

// The direct path accepts runtime weights and auto_pad, not only prepacked HWIO initializers.
TEST(Conv2dDirectAutoPadTest, RuntimeWeightsFloat) {
  RunConv2dMMInputChannelsTest<float>(4, /*weights_are_initializers=*/false, /*use_same_upper=*/true);
}

TEST(Conv2dDirectDynamicShapesTest, RunsMultipleSizesInOneSession) {
  auto webgpu_ep = DefaultWebGpuExecutionProvider(/*is_nhwc*/ true);
  if (!webgpu_ep) {
    GTEST_SKIP() << "WebGPU execution provider is not available.";
  }
  constexpr int64_t input_channels = 4;
  constexpr int64_t output_channels = 2;
  constexpr int64_t kernel_size = 3;
  std::vector<float> weights(static_cast<size_t>(output_channels * input_channels * kernel_size * kernel_size));
  std::vector<float> bias(static_cast<size_t>(output_channels));
  for (size_t i = 0; i < weights.size(); ++i) {
    weights[i] = static_cast<float>(static_cast<int>(i % 13) - 6) / 16.0f;
  }
  for (size_t i = 0; i < bias.size(); ++i) {
    bias[i] = static_cast<float>(static_cast<int>(i) - 1) / 4.0f;
  }

  const auto& logger = DefaultLoggingManager().DefaultLogger();
  Model model("Conv2dDirectDynamicShapes", false, ModelMetaData(), PathString(),
              IOnnxRuntimeOpSchemaRegistryList(), {{kOnnxDomain, 18}}, {}, logger);
  auto& graph = model.MainGraph();
  ModelTestBuilder builder(graph);
  auto* input = builder.MakeInput<float>(std::vector<int64_t>{1, input_channels, -1, -1});
  auto* weights_arg = builder.MakeInitializer<float>(
      {output_channels, input_channels, kernel_size, kernel_size}, weights);
  auto* bias_arg = builder.MakeInitializer<float>({output_channels}, bias);
  auto* output = builder.MakeOutput();
  auto& conv = builder.AddNode("Conv", {input, weights_arg, bias_arg}, {output});
  conv.AddAttribute("kernel_shape", std::vector<int64_t>{kernel_size, kernel_size});
  conv.AddAttribute("pads", std::vector<int64_t>{1, 1, 1, 1});
  builder.SetGraphOutputs();
  ASSERT_STATUS_OK(graph.Resolve());
  const std::string model_bytes = model.ToProto().SerializeAsString();

  SessionOptions options;
  ASSERT_STATUS_OK(options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
  InferenceSessionWrapper session(options, GetEnvironment());
  ASSERT_STATUS_OK(session.RegisterExecutionProvider(std::move(webgpu_ep)));
  ASSERT_STATUS_OK(session.Load(model_bytes.data(), static_cast<int>(model_bytes.size())));
  ASSERT_STATUS_OK(session.Initialize());

  const auto allocator = TestCPUExecutionProvider()->CreatePreferredAllocators()[0];
  for (const int64_t height : {5, 7, 9, 11}) {
    const int64_t width = height + 2;
    SCOPED_TRACE(height);
    std::vector<float> x_data(static_cast<size_t>(input_channels * height * width));
    for (size_t i = 0; i < x_data.size(); ++i) {
      x_data[i] = static_cast<float>(static_cast<int>(i % 29) - 14) / 8.0f;
    }
    std::vector<float> expected(static_cast<size_t>(output_channels * height * width));
    for (int64_t oc = 0; oc < output_channels; ++oc) {
      for (int64_t h = 0; h < height; ++h) {
        for (int64_t w = 0; w < width; ++w) {
          float sum = bias[static_cast<size_t>(oc)];
          for (int64_t ic = 0; ic < input_channels; ++ic) {
            for (int64_t kh = 0; kh < kernel_size; ++kh) {
              for (int64_t kw = 0; kw < kernel_size; ++kw) {
                const int64_t ih = h + kh - 1;
                const int64_t iw = w + kw - 1;
                if (ih < 0 || ih >= height || iw < 0 || iw >= width) continue;
                const size_t x_index = static_cast<size_t>(((ic * height + ih) * width) + iw);
                const size_t w_index = static_cast<size_t>(
                    (((oc * input_channels + ic) * kernel_size + kh) * kernel_size) + kw);
                sum += x_data[x_index] * weights[w_index];
              }
            }
          }
          expected[static_cast<size_t>((oc * height + h) * width + w)] = sum;
        }
      }
    }
    std::vector<int64_t> input_shape{1, input_channels, height, width};
    OrtValue input_value;
    CreateMLValue<float>(allocator, input_shape, x_data, &input_value);
    std::unordered_map<std::string, OrtValue> feeds;
    feeds.emplace(input->Name(), input_value);
    std::vector<OrtValue> outputs;
    ASSERT_STATUS_OK(session.Run(feeds, builder.output_names_, &outputs));
    ASSERT_EQ(outputs.size(), 1u);
    const auto& actual = outputs[0].Get<Tensor>().DataAsSpan<float>();
    ASSERT_EQ(actual.size(), expected.size());
    for (size_t i = 0; i < expected.size(); ++i) {
      EXPECT_NEAR(actual[i], expected[i], 1e-4f) << "at output index " << i;
    }
  }
}

}  // namespace
}  // namespace test
}  // namespace onnxruntime
