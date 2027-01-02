// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <algorithm>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "core/session/onnxruntime_session_options_config_keys.h"
#include "default_providers.h"
#include "test/common/tensor_op_test_utils.h"
#include "test/providers/provider_test_utils.h"

namespace onnxruntime {
namespace test {
namespace {

struct ConvTestAttributes {
  std::vector<int64_t> strides;
  std::vector<int64_t> dilations;
  std::vector<int64_t> pads;
  const char* auto_pad = "NOTSET";
};

// Layout, float16, initializer weights/bias.
class Conv3DWebGpuTest : public testing::TestWithParam<std::tuple<bool, bool, bool>> {
 protected:
  static bool IsNhwc() { return std::get<0>(GetParam()); }
  static bool IsInitializer() { return std::get<2>(GetParam()); }

  // Compares WebGPU with the CPU kernel. Shapes use the ONNX channels-first layout.
  void Run(const TensorShapeVector& input_shape, const TensorShapeVector& weight_shape,
           const TensorShapeVector& output_shape, const ConvTestAttributes& attrs, bool has_bias,
           size_t expected_prepacked_weights) {
    const auto [is_nhwc, is_fp16, initializer] = GetParam();
    auto ep = DefaultWebGpuExecutionProvider(is_nhwc);
    if (!ep) {
      GTEST_SKIP() << "WebGPU execution provider is not available.";
    }

    // All values are exactly representable in float16, so both data types share the reference inputs.
    std::vector<float> x(static_cast<size_t>(TensorShape(input_shape).Size()));
    std::vector<float> w(static_cast<size_t>(TensorShape(weight_shape).Size()));
    std::vector<float> bias(static_cast<size_t>(weight_shape[0]));
    for (size_t i = 0; i < x.size(); ++i) {
      x[i] = static_cast<float>(static_cast<int>(i % 13) - 6) * 0.125f;
    }
    for (size_t i = 0; i < w.size(); ++i) {
      w[i] = static_cast<float>(static_cast<int>(i % 7) - 3) * 0.25f;
    }
    for (size_t i = 0; i < bias.size(); ++i) {
      bias[i] = static_cast<float>(i + 1) * 0.5f;
    }
    auto add_attributes = [&](OpTester& test) {
      if (!attrs.strides.empty()) test.AddAttribute("strides", attrs.strides);
      if (!attrs.dilations.empty()) test.AddAttribute("dilations", attrs.dilations);
      if (!attrs.pads.empty()) test.AddAttribute("pads", attrs.pads);
      if (attrs.pads.empty()) test.AddAttribute("auto_pad", std::string(attrs.auto_pad));
    };

    std::vector<float> expected;
    OpTester cpu_test("Conv", 11);
    add_attributes(cpu_test);
    cpu_test.AddInput<float>("X", input_shape, x);
    cpu_test.AddInput<float>("W", weight_shape, w, initializer);
    if (has_bias) cpu_test.AddInput<float>("B", {weight_shape[0]}, bias, initializer);
    cpu_test.AddOutput<float>("Y", output_shape,
                              std::vector<float>(static_cast<size_t>(TensorShape(output_shape).Size())));
    cpu_test.SetCustomOutputVerifier([&](const std::vector<OrtValue>& fetches, const std::string&) {
      const auto& tensor = fetches[0].Get<Tensor>();
      EXPECT_EQ(tensor.Shape(), TensorShape(output_shape));
      expected.assign(tensor.Data<float>(), tensor.Data<float>() + tensor.Shape().Size());
    });
    ASSERT_NO_FATAL_FAILURE(cpu_test.ConfigEp(DefaultCpuExecutionProvider()).RunWithConfig());
    ASSERT_EQ(expected.size(), static_cast<size_t>(TensorShape(output_shape).Size()));

    OpTester test("Conv", 11);
    add_attributes(test);
    if (is_fp16) {
      test.AddInput<MLFloat16>("X", input_shape, ToFloat16(x));
      test.AddInput<MLFloat16>("W", weight_shape, ToFloat16(w), initializer);
      if (has_bias) test.AddInput<MLFloat16>("B", {weight_shape[0]}, ToFloat16(bias), initializer);
      test.AddOutput<MLFloat16>("Y", output_shape, ToFloat16(expected));
    } else {
      test.AddInput<float>("X", input_shape, x);
      test.AddInput<float>("W", weight_shape, w, initializer);
      if (has_bias) test.AddInput<float>("B", {weight_shape[0]}, bias, initializer);
      test.AddOutput<float>("Y", output_shape, expected);
    }
    SessionOptions options;
    ASSERT_STATUS_OK(options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
    test.SetNumRunCalls(2);
    size_t prepacked_weights = 0;
    ASSERT_NO_FATAL_FAILURE(test.Config(options).ConfigEp(std::move(ep)).RunWithConfig(&prepacked_weights));
    if (testing::Test::IsSkipped()) {
      return;
    }
    EXPECT_EQ(prepacked_weights, expected_prepacked_weights);
  }
};

// Channel counts select the scalar, mixed and vec4 MatMul variants.
TEST_P(Conv3DWebGpuTest, Pointwise) {
  // Channels-first MatMul reads the weight as is.
  const size_t prepacked = IsNhwc() && IsInitializer() ? 1 : 0;
  for (const auto& [input_channels, output_channels] : {std::pair<int64_t, int64_t>{3, 5}, {4, 6}, {16, 32}}) {
    for (bool has_bias : {false, true}) {
      SCOPED_TRACE(testing::Message() << input_channels << "->" << output_channels << " bias=" << has_bias);
      Run({2, input_channels, 3, 4, 5}, {output_channels, input_channels, 1, 1, 1},
          {2, output_channels, 3, 4, 5}, {}, has_bias, prepacked);
    }
  }
}

TEST_P(Conv3DWebGpuTest, PointwiseDepthTailPadding) {
  Run({2, 4, 3, 2, 5}, {8, 4, 1, 1, 1}, {2, 8, 4, 2, 5}, {{}, {}, {0, 0, 0, 1, 0, 0}}, true,
      IsNhwc() && IsInitializer() ? 1 : 0);
}

TEST_P(Conv3DWebGpuTest, DepthOnlyKernel) {
  const size_t prepacked = IsInitializer() ? 1 : 0;
  for (const auto& [input_channels, output_channels] : {std::pair<int64_t, int64_t>{3, 5}, {4, 8}, {16, 64}}) {
    SCOPED_TRACE(testing::Message() << input_channels << "->" << output_channels);
    Run({2, input_channels, 7, 3, 5}, {output_channels, input_channels, 3, 1, 1},
        {2, output_channels, 7, 3, 5}, {{}, {}, {1, 0, 0, 1, 0, 0}}, true, prepacked);
  }
}

TEST_P(Conv3DWebGpuTest, DepthOnlyKernelStrideDilationAndAsymmetricPadding) {
  Run({2, 4, 9, 3, 5}, {8, 4, 3, 1, 1}, {2, 8, 4, 3, 5}, {{2, 1, 1}, {2, 3, 2}, {2, 0, 0, 0, 0, 0}}, true,
      IsInitializer() ? 1 : 0);
}

// The kernel covers the whole depth, but the output still has one value per spatial column.
TEST_P(Conv3DWebGpuTest, DepthOnlyKernelCoversInputDepth) {
  Run({2, 4, 3, 1, 1}, {8, 4, 3, 1, 1}, {2, 8, 1, 1, 1}, {}, true, IsInitializer() ? 1 : 0);
  Run({2, 4, 3, 2, 3}, {8, 4, 3, 1, 1}, {2, 8, 1, 2, 3}, {}, true, IsInitializer() ? 1 : 0);
}

// The kernel matches the input size and the output is 1x1, but dilation skips input elements.
TEST_P(Conv3DWebGpuTest, DilatedKernelMatchesInputSize) {
  const size_t prepacked = IsInitializer() ? 1 : 0;
  Run({2, 4, 3, 1, 1}, {8, 4, 3, 1, 1}, {2, 8, 1, 1, 1}, {{3, 1, 1}, {2, 1, 1}, {0, 0, 0, 2, 0, 0}}, true, prepacked);
  Run({2, 4, 3, 3}, {8, 4, 3, 3}, {2, 8, 1, 1}, {{}, {2, 2}, {0, 0, 2, 2}}, true, prepacked);
}

TEST_P(Conv3DWebGpuTest, DepthOnlyKernelAutoPad) {
  // Prepacking is skipped because automatic padding is resolved at run time.
  for (const char* auto_pad : {"SAME_UPPER", "SAME_LOWER"}) {
    SCOPED_TRACE(auto_pad);
    Run({1, 4, 6, 3, 5}, {8, 4, 2, 1, 1}, {1, 8, 6, 3, 5}, {{}, {}, {}, auto_pad}, true, 0);
  }
}

// Spatial strides, spatial padding and full kernels mix or move columns, so they keep the Conv3D shader.
TEST_P(Conv3DWebGpuTest, KeepsConv3DShader) {
  Run({2, 4, 3, 4, 5}, {8, 4, 1, 1, 1}, {2, 8, 3, 2, 3}, {{1, 2, 2}, {}, {}}, true, 0);
  Run({2, 4, 3, 4, 5}, {8, 4, 1, 1, 1}, {2, 8, 3, 4, 7}, {{}, {}, {0, 0, 1, 0, 0, 1}}, true, 0);
  Run({2, 4, 3, 4, 5}, {8, 4, 1, 1, 1}, {2, 8, 3, 5, 5}, {{}, {}, {0, 0, 0, 0, 1, 0}}, true, 0);
  Run({2, 4, 3, 4, 5}, {8, 4, 3, 3, 3}, {2, 8, 3, 4, 5}, {{}, {}, {1, 1, 1, 1, 1, 1}}, true, 0);
}

TEST_P(Conv3DWebGpuTest, Conv2DPointwiseTailPadding) {
  Run({2, 4, 3, 5}, {8, 4, 1, 1}, {2, 8, 4, 6}, {{}, {}, {0, 0, 1, 1}}, true,
      IsNhwc() && IsInitializer() ? 1 : 0);
}

INSTANTIATE_TEST_SUITE_P(WebGPU, Conv3DWebGpuTest,
                         testing::Combine(testing::Bool(), testing::Bool(), testing::Bool()));

TEST(Conv3DWebGpuRankTest, InputWeightRankMismatch) {
  for (bool initializer : {false, true}) {
    for (const auto& [input_rank, weight_rank] : {std::pair<size_t, size_t>{4, 5}, {5, 4}}) {
      SCOPED_TRACE(testing::Message() << "input=" << input_rank << " weight=" << weight_rank
                                      << " initializer=" << initializer);
      // With NHWC, the inserted layout Transpose can reject the mismatch before Conv runs.
      auto ep = DefaultWebGpuExecutionProvider(/*is_nhwc=*/false);
      if (!ep) {
        GTEST_SKIP() << "WebGPU execution provider is not available.";
      }
      TensorShapeVector input_shape(input_rank, 1);
      TensorShapeVector weight_shape(weight_rank, 1);
      input_shape[1] = weight_shape[1] = 2;

      OpTester test("Conv", 11);
      // Leave ranks unknown to graph inference so the kernel validates them at run time.
      test.AddShapeToTensorData(false);
      test.AddInput<float>("X", input_shape, {1.0f, 2.0f});
      test.AddInput<float>("W", weight_shape, {1.0f, 2.0f}, initializer);
      test.AddOutput<float>("Y", {1}, {0.0f});
      SessionOptions options;
      ASSERT_STATUS_OK(options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
      test.Config(options)
          .Config(OpTester::ExpectResult::kExpectFailure, "must have the same rank")
          .ConfigEp(std::move(ep))
          .RunWithConfig();
    }
  }
}

#ifndef DISABLE_CONTRIB_OPS
TEST(Conv3DWebGpuFusedTest, LoweredKernelsApplyActivation) {
  for (int64_t kernel_depth : {1, 3}) {
    SCOPED_TRACE(kernel_depth);
    auto ep = DefaultWebGpuExecutionProvider();
    if (!ep) {
      GTEST_SKIP() << "WebGPU execution provider is not available.";
    }
    constexpr int64_t kChannels = 4;
    constexpr int64_t kDepth = 3;
    constexpr int64_t kColumns = 6;
    const int64_t output_depth = kDepth - kernel_depth + 1;

    // Layout transformation represents fused NHWC Conv as internal-domain Conv with activation attributes.
    OpTester test("Conv", 11, onnxruntime::kMSInternalNHWCDomain);
    test.AddAttribute("activation", std::string("Clip"));
    test.AddAttribute("activation_params", std::vector<float>{-1.0f, 2.0f});
    std::vector<float> weights;
    std::vector<float> channel_values;
    for (int64_t c = 0; c < kChannels; ++c) {
      const float value = static_cast<float>(c) - 1.5f;
      weights.insert(weights.end(), static_cast<size_t>(kChannels * kernel_depth), value);
      channel_values.push_back(std::clamp(value * static_cast<float>(kChannels * kernel_depth), -1.0f, 2.0f));
    }
    std::vector<float> expected;
    for (int64_t i = 0; i < output_depth * kColumns; ++i) {
      expected.insert(expected.end(), channel_values.begin(), channel_values.end());
    }
    test.AddInput<float>("X", {1, kDepth, 2, 3, kChannels},
                         std::vector<float>(static_cast<size_t>(kDepth * kColumns * kChannels), 1.0f));
    test.AddInput<float>("W", {kChannels, kChannels, kernel_depth, 1, 1}, weights, true);
    test.AddOutput<float>("Y", {1, output_depth, 2, 3, kChannels}, expected);
    test.ConfigEp(std::move(ep)).RunWithConfig();
  }
}
#endif

}  // namespace
}  // namespace test
}  // namespace onnxruntime
