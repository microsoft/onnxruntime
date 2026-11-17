// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <algorithm>
#include <array>
#include <cmath>
#include <string>
#include <type_traits>
#include <vector>

#include "gtest/gtest.h"

#include "core/session/onnxruntime_session_options_config_keys.h"
#include "test/providers/provider_test_utils.h"
#include "test/util/include/default_providers.h"

namespace onnxruntime::test {
namespace {

struct Conv3DTestCase {
  int64_t batch = 2;
  int64_t input_channels = 5;
  int64_t output_channels = 7;
  std::array<int64_t, 3> spatial{3, 4, 5};
  std::vector<int64_t> kernel{1, 1, 1};
  std::vector<int64_t> strides{1, 1, 1};
  std::vector<int64_t> pads{0, 0, 0, 0, 0, 0};
  std::vector<int64_t> dilations{1, 1, 1};
  std::string auto_pad;
  bool use_defaults = false;
};

float Activate(float value, const std::string& activation) {
  if (activation == "Relu") return std::max(value, 0.0f);
  if (activation == "Sigmoid") return 1.0f / (1.0f + std::exp(-value));
  if (activation == "Tanh") return std::tanh(value);
  if (activation == "LeakyRelu") return value >= 0.0f ? value : 0.2f * value;
  if (activation == "Clip") return std::clamp(value, -0.25f, 0.5f);
  if (activation == "HardSigmoid") return std::clamp(0.2f * value + 0.5f, 0.0f, 1.0f);
  if (activation == "QuickGelu") return value / (1.0f + std::exp(-1.4f * value));
  if (activation == "HardSwish") return value * std::clamp(value / 6.0f + 0.5f, 0.0f, 1.0f);
  if (activation == "Elu") return value >= 0.0f ? value : 0.5f * std::expm1(value);
  if (activation == "Gelu") return 0.5f * value * (1.0f + std::erf(value / std::sqrt(2.0f)));
  if (activation == "GeluTanh") {
    return 0.5f * value * (1.0f + std::tanh(0.7978845608f * (value + 0.044715f * value * value * value)));
  }
  if (activation == "Softplus") return std::log1p(std::exp(value));
  if (activation == "ThresholdedRelu") return value > 0.5f ? value : 0.0f;
  if (activation == "Erf") return std::erf(value);
  return value;
}

template <typename T>
void RunConv3DTest(const Conv3DTestCase& c, bool channels_last, bool constant_weights,
                   bool has_bias = true, const std::string& activation = "",
                   bool probe_dispatch = false) {
  SCOPED_TRACE(::testing::Message() << channels_last << ", constant=" << constant_weights
                                    << ", activation=" << activation << ", batch=" << c.batch
                                    << ", Cin=" << c.input_channels << ", Cout=" << c.output_channels
                                    << ", spatial=" << ::testing::PrintToString(c.spatial));
  const bool fused_channels_first = !channels_last && !activation.empty();
#if defined(DISABLE_CONTRIB_OPS)
  if (fused_channels_first) {
    GTEST_SKIP() << "FusedConv requires contrib ops.";
  }
#endif
  ConfigOptions config;
  ASSERT_STATUS_OK(config.AddConfigEntry(webgpu::options::kPreferredLayout, channels_last ? "NHWC" : "NCHW"));
  WebGpuExecutionProviderTestOptions test_options;
  // FP32 cannot use GEMV. Only the MatMul dispatcher rejects this forced algorithm;
  // the old Conv3D shader would ignore it and succeed.
  if (probe_dispatch) {
    test_options.forced_matmul_algorithm = webgpu::MatMulAlgorithm::Gemv;
  }
  auto ep = WebGpuExecutionProviderWithTestOptions(config, test_options);
  if (!ep) {
    GTEST_SKIP() << "WebGPU execution provider is not available.";
  }

  const int64_t spatial_size = c.spatial[0] * c.spatial[1] * c.spatial[2];
  std::array<int64_t, 3> out_spatial;
  for (size_t i = 0; i < 3; ++i) {
    out_spatial[i] =
        (c.spatial[i] + c.pads[i] + c.pads[i + 3] - c.dilations[i] * (c.kernel[i] - 1) - 1) / c.strides[i] + 1;
  }
  const int64_t output_spatial_size = out_spatial[0] * out_spatial[1] * out_spatial[2];
  const int64_t kernel_size = c.kernel[0] * c.kernel[1] * c.kernel[2];
  std::vector<T> input(static_cast<size_t>(c.batch * c.input_channels * spatial_size));
  std::vector<T> weights(static_cast<size_t>(c.output_channels * c.input_channels * kernel_size));
  std::vector<T> bias(static_cast<size_t>(c.output_channels));
  for (size_t i = 0; i < input.size(); ++i) {
    input[i] = T(static_cast<float>(static_cast<int>(i % 37) - 18) / 32.0f);
  }
  for (size_t i = 0; i < weights.size(); ++i) {
    weights[i] = T(static_cast<float>(static_cast<int>(i % 13) - 6) / 32.0f);
  }
  for (size_t i = 0; i < bias.size(); ++i) {
    bias[i] = T(static_cast<float>(static_cast<int>(i % 5) - 2) / 8.0f);
  }
  auto index = [channels_last](int64_t n, int64_t channel, int64_t spatial,
                               int64_t channels, int64_t spatial_count) -> size_t {
    return static_cast<size_t>(channels_last ? (n * spatial_count + spatial) * channels + channel
                                             : (n * channels + channel) * spatial_count + spatial);
  };
  std::vector<T> expected(static_cast<size_t>(c.batch * c.output_channels * output_spatial_size));
  for (int64_t n = 0; n < c.batch; ++n) {
    for (int64_t oc = 0; oc < c.output_channels; ++oc) {
      for (int64_t od = 0; od < out_spatial[0]; ++od) {
        for (int64_t oh = 0; oh < out_spatial[1]; ++oh) {
          for (int64_t ow = 0; ow < out_spatial[2]; ++ow) {
            float sum = has_bias ? static_cast<float>(bias[oc]) : 0.0f;
            for (int64_t ic = 0; ic < c.input_channels; ++ic) {
              for (int64_t kd = 0; kd < c.kernel[0]; ++kd) {
                for (int64_t kh = 0; kh < c.kernel[1]; ++kh) {
                  for (int64_t kw = 0; kw < c.kernel[2]; ++kw) {
                    const int64_t id = od * c.strides[0] - c.pads[0] + kd * c.dilations[0];
                    const int64_t ih = oh * c.strides[1] - c.pads[1] + kh * c.dilations[1];
                    const int64_t iw = ow * c.strides[2] - c.pads[2] + kw * c.dilations[2];
                    if (id < 0 || id >= c.spatial[0] || ih < 0 || ih >= c.spatial[1] ||
                        iw < 0 || iw >= c.spatial[2]) {
                      continue;
                    }
                    const int64_t spatial = (id * c.spatial[1] + ih) * c.spatial[2] + iw;
                    const int64_t weight_index =
                        ((oc * c.input_channels + ic) * c.kernel[0] + kd) * c.kernel[1] * c.kernel[2] +
                        kh * c.kernel[2] + kw;
                    sum += static_cast<float>(input[index(n, ic, spatial, c.input_channels, spatial_size)]) *
                           static_cast<float>(weights[weight_index]);
                  }
                }
              }
            }
            const int64_t spatial = (od * out_spatial[1] + oh) * out_spatial[2] + ow;
            expected[index(n, oc, spatial, c.output_channels, output_spatial_size)] = T(Activate(sum, activation));
          }
        }
      }
    }
  }

  OpTester test(fused_channels_first ? "FusedConv" : "Conv", fused_channels_first ? 1 : 11,
                channels_last ? kMSInternalNHWCDomain : fused_channels_first ? kMSDomain
                                                                             : kOnnxDomain);
  if (!c.use_defaults) {
    test.AddAttribute("kernel_shape", c.kernel);
    test.AddAttribute("strides", c.strides);
    test.AddAttribute("dilations", c.dilations);
    if (c.auto_pad.empty()) {
      test.AddAttribute("pads", c.pads);
    } else {
      test.AddAttribute("auto_pad", c.auto_pad);
    }
  }
  if (!activation.empty()) {
    test.AddAttribute("activation", activation == "GeluTanh" ? std::string{"Gelu"} : activation);
    if (activation == "GeluTanh") test.AddAttribute("activation_params", std::vector<float>{1.0f});
    if (activation == "LeakyRelu") test.AddAttribute("activation_params", std::vector<float>{0.2f});
    if (activation == "Clip") test.AddAttribute("activation_params", std::vector<float>{-0.25f, 0.5f});
    if (activation == "HardSigmoid") test.AddAttribute("activation_params", std::vector<float>{0.2f, 0.5f});
    if (activation == "QuickGelu") test.AddAttribute("activation_params", std::vector<float>{1.4f});
    if (activation == "Elu" || activation == "ThresholdedRelu") {
      test.AddAttribute("activation_params", std::vector<float>{0.5f});
    }
  }
  const std::vector<int64_t> input_shape = channels_last
                                               ? std::vector<int64_t>{c.batch, c.spatial[0], c.spatial[1], c.spatial[2], c.input_channels}
                                               : std::vector<int64_t>{c.batch, c.input_channels, c.spatial[0], c.spatial[1], c.spatial[2]};
  const std::vector<int64_t> output_shape = channels_last
                                                ? std::vector<int64_t>{c.batch, out_spatial[0], out_spatial[1], out_spatial[2], c.output_channels}
                                                : std::vector<int64_t>{c.batch, c.output_channels, out_spatial[0], out_spatial[1], out_spatial[2]};
  test.AddInput<T>("X", input_shape, input);
  test.AddInput<T>("W", {c.output_channels, c.input_channels, c.kernel[0], c.kernel[1], c.kernel[2]},
                   weights, constant_weights);
  if (has_bias) test.AddInput<T>("B", {c.output_channels}, bias);
  test.AddOutput<T>("Y", output_shape, expected);
  test.SetOutputAbsErr("Y", std::is_same_v<T, float> ? 1e-5f : 0.01f);
  test.SetOutputRelErr("Y", std::is_same_v<T, float> ? 1e-5f : 0.01f);
  SessionOptions options;
  ASSERT_STATUS_OK(options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
  test.Config(options).ConfigEp(std::move(ep));
  if (probe_dispatch) {
    test.Config(OpTester::ExpectResult::kExpectFailure, "MatMul algorithm gemv");
  }
  size_t prepacked_weights = 0;
  test.RunWithConfig(&prepacked_weights);
  const bool pointwise = c.kernel == std::vector<int64_t>{1, 1, 1} &&
                         c.strides == std::vector<int64_t>{1, 1, 1} &&
                         c.dilations == std::vector<int64_t>{1, 1, 1} &&
                         std::all_of(c.pads.begin(), c.pads.end(), [](int64_t pad) { return pad == 0; });
  if (!probe_dispatch) {
    EXPECT_EQ(prepacked_weights, channels_last && constant_weights && pointwise ? 1u : 0u);
  }
}

template <typename T>
class WebGpuConv3DTest : public ::testing::Test {};
using Conv3DTypes = ::testing::Types<float, MLFloat16>;
TYPED_TEST_SUITE(WebGpuConv3DTest, Conv3DTypes);

TYPED_TEST(WebGpuConv3DTest, PointwiseLayoutsAndWeights) {
  for (bool channels_last : {false, true}) {
    for (bool constant_weights : {false, true}) {
      for (bool has_bias : {false, true}) {
        for (const Conv3DTestCase& shape : {
                 Conv3DTestCase{1, 3, 5, {2, 3, 5}},
                 Conv3DTestCase{2, 5, 7, {3, 4, 5}},
                 Conv3DTestCase{3, 16, 97, {2, 4, 8}},
                 Conv3DTestCase{2, 8, 12, {1, 1, 1}}}) {
          RunConv3DTest<TypeParam>(shape, channels_last, constant_weights, has_bias);
        }
      }
    }
  }
}

TYPED_TEST(WebGpuConv3DTest, PointwiseAutoPad) {
  for (const char* auto_pad : {"VALID", "SAME_UPPER", "SAME_LOWER"}) {
    Conv3DTestCase c;
    c.auto_pad = auto_pad;
    for (bool channels_last : {false, true}) {
      RunConv3DTest<TypeParam>(c, channels_last, true);
    }
  }
}

TYPED_TEST(WebGpuConv3DTest, PointwiseDefaultAttributes) {
  Conv3DTestCase c;
  c.use_defaults = true;
  for (bool channels_last : {false, true}) {
    RunConv3DTest<TypeParam>(c, channels_last, true);
  }
}

TYPED_TEST(WebGpuConv3DTest, PointwiseFusedActivations) {
  for (const char* activation : {"Relu", "Sigmoid", "Tanh", "LeakyRelu", "Clip", "HardSigmoid",
                                 "QuickGelu", "HardSwish", "Elu", "Gelu", "GeluTanh", "Softplus", "ThresholdedRelu", "Erf"}) {
    for (bool constant_weights : {false, true}) {
      RunConv3DTest<TypeParam>({}, true, constant_weights, true, activation);
    }
  }
}

TYPED_TEST(WebGpuConv3DTest, ChannelsFirstFusedActivations) {
  for (const char* activation : {"Relu", "LeakyRelu"}) {
    for (bool constant_weights : {false, true}) {
      RunConv3DTest<TypeParam>({}, false, constant_weights, true, activation);
    }
  }
}

TYPED_TEST(WebGpuConv3DTest, IneligibleGeometry) {
  for (int geometry = 0; geometry < 5; ++geometry) {
    Conv3DTestCase c;
    switch (geometry) {
      case 0:
        c.strides = {2, 1, 1};
        break;
      case 1:
        c.pads = {0, 0, 0, 0, 0, 1};
        break;
      case 2:
        c.pads = {1, 0, 0, 0, 0, 0};
        break;
      case 3:
        c.dilations = {1, 2, 1};
        break;
      case 4:
        c.kernel = {2, 2, 2};
        break;
    }
    for (bool channels_last : {false, true}) {
      for (bool constant_weights : {false, true}) {
        RunConv3DTest<TypeParam>(c, channels_last, constant_weights);
      }
    }
  }
}

TEST(WebGpuConv3DDispatchTest, PointwiseUsesMatMulDispatcher) {
  for (bool channels_last : {false, true}) {
    for (bool constant_weights : {false, true}) {
      RunConv3DTest<float>({}, channels_last, constant_weights, true, "", true);
    }
  }
}

TEST(WebGpuConv3DDispatchTest, GroupedPointwiseRemainsUnsupported) {
  auto ep = DefaultWebGpuExecutionProvider(false);
  if (!ep) {
    GTEST_SKIP() << "WebGPU execution provider is not available.";
  }
  OpTester test("Conv", 11);
  test.AddAttribute("group", int64_t{2});
  test.AddInput<float>("X", {1, 2, 1, 1, 1}, {1.0f, 2.0f});
  test.AddInput<float>("W", {2, 1, 1, 1, 1}, {1.0f, 1.0f}, true);
  test.AddOutput<float>("Y", {1, 2, 1, 1, 1}, {1.0f, 2.0f});
  SessionOptions options;
  ASSERT_STATUS_OK(options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
  test.Config(options)
      .ConfigEp(std::move(ep))
      .Config(OpTester::ExpectResult::kExpectFailure, "Conv3D does not support grouped convolution")
      .RunWithConfig();
}

}  // namespace
}  // namespace onnxruntime::test
