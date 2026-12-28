// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "core/providers/webgpu/nn/conv_algorithm.h"
#include "core/providers/webgpu/nn/fuse_utils.h"
#include "core/providers/webgpu/webgpu_provider_options.h"
#if !defined(ORT_USE_EP_API_ADAPTERS)
#include "core/providers/webgpu/nn/conv2d_spatial_tiled.h"
#include "core/providers/webgpu/webgpu_context.h"
#include "core/providers/webgpu/webgpu_provider_factory_creator.h"
#endif
#include "core/session/onnxruntime_session_options_config_keys.h"
#include "default_providers.h"
#include "test/providers/provider_test_utils.h"

namespace onnxruntime {
namespace test {
namespace {

using namespace webgpu;

double ApplyTestActivation(ActivationKind kind, double value, float alpha, float beta) {
  switch (kind) {
    case ActivationKind::Relu:
      return std::max(value, 0.0);
    case ActivationKind::Sigmoid:
      return 1.0 / (1.0 + std::exp(-value));
    case ActivationKind::Clip:
      return std::clamp(value, static_cast<double>(alpha), static_cast<double>(beta));
    case ActivationKind::HardSigmoid:
      return std::clamp(alpha * value + beta, 0.0, 1.0);
    case ActivationKind::LeakyRelu:
      return value >= 0.0 ? value : static_cast<double>(alpha) * value;
    case ActivationKind::Tanh:
      return std::tanh(value);
    case ActivationKind::HardSwish:
      return value >= 3.0 ? value : value * std::clamp((value + 3.0) / 6.0, 0.0, 1.0);
    case ActivationKind::Elu:
      return value >= 0.0 ? value : static_cast<double>(alpha) * (std::exp(value) - 1.0);
    case ActivationKind::Gelu:
      return 0.5 * value * (1.0 + std::erf(value * 0.70710678118654752));
    case ActivationKind::GeluTanh:
      return value * (0.5 + 0.5 * std::tanh(value * (0.035677408136300125 * value * value + 0.79788456080286535)));
    case ActivationKind::Softplus:
      return std::max(value, 0.0) + std::log(1.0 + std::exp(-std::abs(value)));
    case ActivationKind::ThresholdedRelu:
      return value > static_cast<double>(alpha) ? value : 0.0;
    case ActivationKind::Erf:
      return std::erf(value);
    case ActivationKind::QuickGelu:
      return value * (1.0 / (1.0 + std::exp(-static_cast<double>(alpha) * value)));
    default:
      return value;
  }
}

ActivationKind ActivationKindFromName(const std::string& activation, const std::vector<float>& params) {
  if (activation == "Relu") return ActivationKind::Relu;
  if (activation == "Sigmoid") return ActivationKind::Sigmoid;
  if (activation == "Clip") return ActivationKind::Clip;
  if (activation == "HardSigmoid") return ActivationKind::HardSigmoid;
  if (activation == "Gelu") {
    return !params.empty() && params[0] != 0.0f ? ActivationKind::GeluTanh : ActivationKind::Gelu;
  }
  if (activation == "FastGelu") return ActivationKind::GeluTanh;
  if (activation == "HardSwish") return ActivationKind::HardSwish;
  if (activation == "LeakyRelu") return ActivationKind::LeakyRelu;
  if (activation == "Tanh") return ActivationKind::Tanh;
  if (activation == "Softplus") return ActivationKind::Softplus;
  if (activation == "Elu") return ActivationKind::Elu;
  if (activation == "ThresholdedRelu") return ActivationKind::ThresholdedRelu;
  if (activation == "Erf") return ActivationKind::Erf;
  if (activation == "QuickGelu") return ActivationKind::QuickGelu;
  return ActivationKind::None;
}

struct ConvDispatchExpectation {
  const char* error = nullptr;
  std::string_view program{};
  std::string_view workgroup{};
};

void RunConvTest(OpTester& test, std::unique_ptr<IExecutionProvider> webgpu_ep,
                 ConvDispatchExpectation expectation) {
  std::vector<std::string> dispatches;
  SessionOptions options;
  ASSERT_STATUS_OK(options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
  if (expectation.error != nullptr) {
    test.Config(OpTester::ExpectResult::kExpectFailure, expectation.error);
  }

  if (!expectation.program.empty()) {
    options.session_log_severity_level = ORT_LOGGING_LEVEL_INFO;
    options.user_logging_param = &dispatches;
    options.user_logging_function = [](void* param, OrtLoggingLevel, const char*, const char*,
                                       const char*, const char* message) {
      if (std::string_view{message}.starts_with("Starting program \"")) {
        static_cast<std::vector<std::string>*>(param)->emplace_back(message);
      }
    };
  }
  test.Config(options).ConfigEp(std::move(webgpu_ep)).RunWithConfig();
  if (!expectation.program.empty()) {
    const std::string prefix = "Starting program \"" + std::string{expectation.program};
    EXPECT_TRUE(std::any_of(dispatches.begin(), dispatches.end(), [&](const std::string& dispatch) {
      return dispatch.starts_with(prefix) && dispatch.find(expectation.workgroup) != std::string::npos;
    })) << "Missing expected dispatch for "
        << expectation.program;
  }
}

template <typename T>
void RunConv2dSpatialTiledEndToEndTest(bool use_auto_pad, const std::string& auto_pad,
                                       bool weight_is_initializer, bool has_bias,
                                       const std::string& activation = "",
                                       const std::vector<float>& activation_params = {},
                                       std::unique_ptr<IExecutionProvider> webgpu_ep = DefaultWebGpuExecutionProvider(),
                                       ConvDispatchExpectation expectation = {}, int64_t cin = 8,
                                       bool has_residual = false, bool broadcast_residual = false, int64_t cout = 32) {
  if (!webgpu_ep) {
    GTEST_SKIP() << "WebGPU execution provider is not available.";
  }
#if !defined(ORT_USE_EP_API_ADAPTERS)
  if constexpr (std::is_same_v<T, MLFloat16>) {
    const auto& context = webgpu::WebGpuContextFactory::GetContext(webgpu_ep->GetDeviceId());
    if (!context.DeviceHasFeature(wgpu::FeatureName::ShaderF16)) {
      GTEST_SKIP() << "WebGPU adapter does not support shader-f16.";
    }
  }
#endif
  constexpr int64_t batch = 1;
  constexpr int64_t in_h = 9;
  constexpr int64_t in_w = 11;
  constexpr int64_t kernel = 3;
  constexpr int64_t stride = 1;
  int64_t pad_h = 1, pad_w = 1, out_h = in_h, out_w = in_w;
  if (use_auto_pad) {
    if (auto_pad == "VALID") {
      pad_h = 0;
      pad_w = 0;
      out_h = in_h - kernel + 1;
      out_w = in_w - kernel + 1;
    } else {
      out_h = in_h;
      out_w = in_w;
      const int64_t total_pad_h = std::max<int64_t>(0, (out_h - 1) * stride + kernel - in_h);
      const int64_t total_pad_w = std::max<int64_t>(0, (out_w - 1) * stride + kernel - in_w);
      pad_h = auto_pad == "SAME_UPPER" ? total_pad_h / 2 : (total_pad_h + 1) / 2;
      pad_w = auto_pad == "SAME_UPPER" ? total_pad_w / 2 : (total_pad_w + 1) / 2;
    }
  }

  std::vector<float> x_f(static_cast<size_t>(batch * in_h * in_w * cin));
  for (size_t i = 0; i < x_f.size(); ++i) {
    x_f[i] = static_cast<float>(static_cast<int>(i % 19) - 9) / 8.0f;
  }
  std::vector<float> w_f(static_cast<size_t>(cout * cin * kernel * kernel));
  for (size_t i = 0; i < w_f.size(); ++i) {
    w_f[i] = static_cast<float>(static_cast<int>(i % 13) - 6) / 16.0f;
  }
  std::vector<float> b_f(has_bias ? static_cast<size_t>(cout) : 0u);
  for (size_t i = 0; i < b_f.size(); ++i) {
    b_f[i] = static_cast<float>(static_cast<int>(i % 7) - 3) * 0.25f;
  }
  const size_t residual_size =
      has_residual ? (broadcast_residual ? static_cast<size_t>(cout)
                                         : static_cast<size_t>(batch * out_h * out_w * cout))
                   : 0u;
  std::vector<float> residual_f(residual_size);
  for (size_t i = 0; i < residual_f.size(); ++i) {
    residual_f[i] = static_cast<float>(static_cast<int>(i % 23) - 11) / 8.0f;
  }
  const float alpha = activation_params.size() > 0 ? activation_params[0] : 0.0f;
  const float beta = activation_params.size() > 1 ? activation_params[1] : 0.0f;
  const ActivationKind activation_kind = ActivationKindFromName(activation, activation_params);

  std::vector<float> expected_f(static_cast<size_t>(batch * out_h * out_w * cout));
  for (int64_t oh = 0; oh < out_h; ++oh) {
    for (int64_t ow = 0; ow < out_w; ++ow) {
      for (int64_t oc = 0; oc < cout; ++oc) {
        double sum = has_bias ? static_cast<double>(b_f[static_cast<size_t>(oc)]) : 0.0;
        for (int64_t ic = 0; ic < cin; ++ic) {
          for (int64_t ky = 0; ky < kernel; ++ky) {
            const int64_t ih = oh * stride - pad_h + ky;
            if (ih < 0 || ih >= in_h) {
              continue;
            }
            for (int64_t kx = 0; kx < kernel; ++kx) {
              const int64_t iw = ow * stride - pad_w + kx;
              if (iw < 0 || iw >= in_w) {
                continue;
              }
              const size_t x_index = ((static_cast<size_t>(ih) * in_w + static_cast<size_t>(iw)) * cin + ic);
              const size_t w_index = ((static_cast<size_t>(oc) * cin + ic) * kernel + ky) * kernel + kx;
              sum += static_cast<double>(x_f[x_index]) * static_cast<double>(w_f[w_index]);
            }
          }
        }
        const size_t y_index = ((static_cast<size_t>(oh) * out_w + static_cast<size_t>(ow)) * cout + oc);
        if (has_residual) {
          sum += static_cast<double>(broadcast_residual ? residual_f[static_cast<size_t>(oc)] : residual_f[y_index]);
        }
        expected_f[y_index] = static_cast<float>(ApplyTestActivation(activation_kind, sum, alpha, beta));
      }
    }
  }

  const auto convert = [](const std::vector<float>& values) {
    std::vector<T> converted(values.size());
    for (size_t i = 0; i < values.size(); ++i) {
      converted[i] = T(values[i]);
    }
    return converted;
  };

  OpTester test("Conv", 11, onnxruntime::kMSInternalNHWCDomain);
  test.AddAttribute("group", static_cast<int64_t>(1));
  test.AddAttribute("kernel_shape", std::vector<int64_t>{kernel, kernel});
  test.AddAttribute("strides", std::vector<int64_t>{stride, stride});
  test.AddAttribute("dilations", std::vector<int64_t>{1, 1});
  if (use_auto_pad) {
    test.AddAttribute("auto_pad", auto_pad);
  } else {
    test.AddAttribute("pads", std::vector<int64_t>{pad_h, pad_w, pad_h, pad_w});
  }
  if (!activation.empty()) {
    test.AddAttribute("activation", activation);
    if (!activation_params.empty()) {
      test.AddAttribute("activation_params", activation_params);
    }
  }
  test.AddInput<T>("X", {batch, in_h, in_w, cin}, convert(x_f));
  test.AddInput<T>("W", {cout, cin, kernel, kernel}, convert(w_f), weight_is_initializer);
  if (has_bias) {
    test.AddInput<T>("B", {cout}, convert(b_f), weight_is_initializer);
  } else if (has_residual) {
    test.AddOptionalInputEdge<T>();
  }
  if (has_residual) {
    const std::vector<int64_t> z_shape = broadcast_residual ? std::vector<int64_t>{1, 1, 1, cout}
                                                            : std::vector<int64_t>{batch, out_h, out_w, cout};
    test.AddInput<T>("Z", z_shape, convert(residual_f));
  }
  test.AddOutput<T>("Y", {batch, out_h, out_w, cout}, convert(expected_f));
  if constexpr (std::is_same_v<T, MLFloat16>) {
    test.SetOutputAbsErr("Y", 0.05f);
    test.SetOutputRelErr("Y", 0.02f);
  } else {
    test.SetOutputAbsErr("Y", 1e-4f);
    test.SetOutputRelErr("Y", 1e-4f);
  }
  RunConvTest(test, std::move(webgpu_ep), expectation);
}

TEST(Conv2dSpatialTiledEndToEndTest, FloatPrepackAndAutoPad) {
  for (bool weight_is_initializer : {true, false}) {
    SCOPED_TRACE(weight_is_initializer);
    RunConv2dSpatialTiledEndToEndTest<float>(/*use_auto_pad=*/false, "", weight_is_initializer,
                                             /*has_bias=*/true);
  }
  RunConv2dSpatialTiledEndToEndTest<float>(/*use_auto_pad=*/true, "VALID", /*weight_is_initializer=*/true,
                                           /*has_bias=*/true);
  RunConv2dSpatialTiledEndToEndTest<float>(/*use_auto_pad=*/true, "SAME_UPPER", /*weight_is_initializer=*/true,
                                           /*has_bias=*/true);
  RunConv2dSpatialTiledEndToEndTest<float>(/*use_auto_pad=*/true, "SAME_LOWER", /*weight_is_initializer=*/true,
                                           /*has_bias=*/false, "Relu");
}

TEST(Conv2dSpatialTiledEndToEndTest, FloatResidualAddAndActivation) {
  RunConv2dSpatialTiledEndToEndTest<float>(/*use_auto_pad=*/false, "", /*weight_is_initializer=*/true,
                                           /*has_bias=*/true, "Relu", {}, DefaultWebGpuExecutionProvider(), {}, /*cin=*/8,
                                           /*has_residual=*/true);
}

TEST(Conv2dSpatialTiledEndToEndTest, FloatResidualBroadcastAddAndActivation) {
  RunConv2dSpatialTiledEndToEndTest<float>(/*use_auto_pad=*/false, "", /*weight_is_initializer=*/true,
                                           /*has_bias=*/true, "Relu", {}, DefaultWebGpuExecutionProvider(), {}, /*cin=*/8,
                                           /*has_residual=*/true,
                                           /*broadcast_residual=*/true);
}

TEST(Conv2dSpatialTiledEndToEndTest, FloatResidualNoBias) {
  RunConv2dSpatialTiledEndToEndTest<float>(/*use_auto_pad=*/false, "", /*weight_is_initializer=*/true,
                                           /*has_bias=*/false, "Relu", {}, DefaultWebGpuExecutionProvider(), {}, /*cin=*/8,
                                           /*has_residual=*/true);
}

void RunConv2dMMResidualFallback(bool has_bias, bool broadcast_residual) {
  auto webgpu_ep = DefaultWebGpuExecutionProvider();
  if (!webgpu_ep) {
    GTEST_SKIP() << "WebGPU execution provider is not available.";
  }
  constexpr int64_t batch = 1;
  constexpr int64_t cin = 8;
  constexpr int64_t cout = 24;  // Not eligible for the spatial-tiled kernel: exercises Conv2dMM fallback.
  constexpr int64_t in_h = 7;
  constexpr int64_t in_w = 9;
  constexpr int64_t kernel = 3;
  constexpr int64_t pad = 1;
  constexpr int64_t out_h = in_h;
  constexpr int64_t out_w = in_w;
  std::vector<float> x_f(static_cast<size_t>(batch * in_h * in_w * cin));
  for (size_t i = 0; i < x_f.size(); ++i) {
    x_f[i] = static_cast<float>(static_cast<int>(i % 17) - 8) / 8.0f;
  }
  std::vector<float> w_f(static_cast<size_t>(cout * cin * kernel * kernel));
  for (size_t i = 0; i < w_f.size(); ++i) {
    w_f[i] = static_cast<float>(static_cast<int>(i % 11) - 5) / 16.0f;
  }
  std::vector<float> b_f(has_bias ? static_cast<size_t>(cout) : 0u);
  for (size_t i = 0; i < b_f.size(); ++i) {
    b_f[i] = static_cast<float>(static_cast<int>(i % 7) - 3) * 0.25f;
  }
  const size_t residual_size = broadcast_residual ? static_cast<size_t>(cout)
                                                  : static_cast<size_t>(batch * out_h * out_w * cout);
  std::vector<float> z_f(residual_size);
  for (size_t i = 0; i < z_f.size(); ++i) {
    z_f[i] = static_cast<float>(static_cast<int>(i % 13) - 6) / 8.0f;
  }
  std::vector<float> y_f(static_cast<size_t>(batch * out_h * out_w * cout));
  size_t y_index = 0;
  for (int64_t n = 0; n < batch; ++n) {
    for (int64_t oh = 0; oh < out_h; ++oh) {
      for (int64_t ow = 0; ow < out_w; ++ow) {
        for (int64_t oc = 0; oc < cout; ++oc, ++y_index) {
          double sum = has_bias ? static_cast<double>(b_f[static_cast<size_t>(oc)]) : 0.0;
          for (int64_t ic = 0; ic < cin; ++ic) {
            for (int64_t ky = 0; ky < kernel; ++ky) {
              const int64_t ih = oh - pad + ky;
              if (ih < 0 || ih >= in_h) {
                continue;
              }
              for (int64_t kx = 0; kx < kernel; ++kx) {
                const int64_t iw = ow - pad + kx;
                if (iw < 0 || iw >= in_w) {
                  continue;
                }
                const size_t x_index = ((static_cast<size_t>(n) * in_h + static_cast<size_t>(ih)) * in_w +
                                        static_cast<size_t>(iw)) *
                                           cin +
                                       static_cast<size_t>(ic);
                const size_t w_index = ((static_cast<size_t>(oc) * cin + static_cast<size_t>(ic)) * kernel +
                                        static_cast<size_t>(ky)) *
                                           kernel +
                                       static_cast<size_t>(kx);
                sum += static_cast<double>(x_f[x_index]) * static_cast<double>(w_f[w_index]);
              }
            }
          }
          sum += static_cast<double>(broadcast_residual ? z_f[static_cast<size_t>(oc)] : z_f[y_index]);
          y_f[y_index] = static_cast<float>(std::max(sum, 0.0));
        }
      }
    }
  }

  OpTester test("Conv", 11, onnxruntime::kMSInternalNHWCDomain);
  test.AddAttribute("group", static_cast<int64_t>(1));
  test.AddAttribute("kernel_shape", std::vector<int64_t>{kernel, kernel});
  test.AddAttribute("strides", std::vector<int64_t>{1, 1});
  test.AddAttribute("dilations", std::vector<int64_t>{1, 1});
  test.AddAttribute("pads", std::vector<int64_t>{pad, pad, pad, pad});
  test.AddAttribute("activation", "Relu");
  test.AddInput<float>("X", {batch, in_h, in_w, cin}, x_f);
  test.AddInput<float>("W", {cout, cin, kernel, kernel}, w_f, /*is_initializer=*/true);
  if (has_bias) {
    test.AddInput<float>("B", {cout}, b_f, /*is_initializer=*/true);
  } else {
    test.AddOptionalInputEdge<float>();
  }
  const std::vector<int64_t> z_shape = broadcast_residual
                                           ? std::vector<int64_t>{1, 1, 1, cout}
                                           : std::vector<int64_t>{batch, out_h, out_w, cout};
  test.AddInput<float>("Z", z_shape, z_f);
  test.AddOutput<float>("Y", {batch, out_h, out_w, cout}, y_f);
  test.SetOutputAbsErr("Y", 1e-4f);
  test.SetOutputRelErr("Y", 1e-4f);
  SessionOptions options;
  ASSERT_STATUS_OK(options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
  test.Config(options).ConfigEp(std::move(webgpu_ep)).RunWithConfig();
}

TEST(Conv2dSpatialTiledEndToEndTest, FloatResidualFallback) {
  RunConv2dMMResidualFallback(/*has_bias=*/true, /*broadcast_residual=*/false);
}

TEST(Conv2dSpatialTiledEndToEndTest, FloatResidualFallbackNoBias) {
  RunConv2dMMResidualFallback(/*has_bias=*/false, /*broadcast_residual=*/false);
}

TEST(Conv2dSpatialTiledEndToEndTest, FloatResidualFallbackBroadcast) {
  RunConv2dMMResidualFallback(/*has_bias=*/true, /*broadcast_residual=*/true);
}

TEST(Conv2dSpatialTiledEndToEndTest, Float16PrepackAndAutoPad) {
  RunConv2dSpatialTiledEndToEndTest<MLFloat16>(/*use_auto_pad=*/false, "", /*weight_is_initializer=*/true,
                                               /*has_bias=*/true);
  RunConv2dSpatialTiledEndToEndTest<MLFloat16>(/*use_auto_pad=*/true, "SAME_UPPER", /*weight_is_initializer=*/true,
                                               /*has_bias=*/true, "Relu");
}

TEST(Conv2dSpatialTiledEndToEndTest, NarrowOutputTileAndWeightPrefetch) {
  RunConv2dSpatialTiledEndToEndTest<float>(/*use_auto_pad=*/false, "", /*weight_is_initializer=*/true,
                                           /*has_bias=*/true, "", {}, DefaultWebGpuExecutionProvider(), {}, /*cin=*/8,
                                           /*has_residual=*/false,
                                           /*broadcast_residual=*/false, /*cout=*/256);
}

TEST(Conv2dSpatialTiledEndToEndTest, FusedActivations) {
  const std::vector<std::pair<std::string, std::vector<float>>> cases = {
      {"Relu", {}},
      {"Clip", {-0.5f, 0.75f}},
      {"Gelu", {}},
      {"QuickGelu", {1.702f}},
      {"QuickGelu", {1.0f}},
  };
  for (const auto& [activation, params] : cases) {
    SCOPED_TRACE(activation);
    RunConv2dSpatialTiledEndToEndTest<float>(/*use_auto_pad=*/false, "", /*weight_is_initializer=*/true,
                                             /*has_bias=*/true, activation, params);
  }
}

std::unique_ptr<IExecutionProvider> WebGpuExecutionProviderWithConvAlgorithm(ConvAlgorithm algorithm,
                                                                             bool channels_last = true) {
  ConfigOptions provider_options;
  const std::string name{ConvAlgorithmName(algorithm)};
  ORT_THROW_IF_ERROR(provider_options.AddConfigEntry(options::kConvAlgorithm, name.c_str()));
  if (!channels_last) {
    ORT_THROW_IF_ERROR(provider_options.AddConfigEntry(options::kPreferredLayout, options::kPreferredLayout_NCHW));
  }
  return WebGpuExecutionProviderWithOptions(provider_options);
}

TEST(WebGpuConvAlgorithmTest, ForceNchwPointwisePaths) {
  for (const auto& [algorithm, program] : {
           std::pair{ConvAlgorithm::MatMul, "MatMul"},
           std::pair{ConvAlgorithm::Conv2dMM, "Conv2dMM"},
       }) {
    for (const bool initializer : {false, true}) {
      SCOPED_TRACE(ConvAlgorithmName(algorithm));
      SCOPED_TRACE(initializer);
      auto ep = WebGpuExecutionProviderWithConvAlgorithm(algorithm, /*channels_last=*/false);
      if (!ep) {
        GTEST_SKIP() << "WebGPU execution provider is not available.";
      }

      OpTester test("Conv", 11);
      test.AddAttribute("pads", std::vector<int64_t>{0, 0, 0, 0});
      test.AddInput<float>("X", {1, 2, 2, 2}, {1, 2, 3, 4, 5, 6, 7, 8});
      test.AddInput<float>("W", {3, 2, 1, 1}, {1, 2, -1, 3, 2, -2}, initializer);
      test.AddOutput<float>("Y", {1, 3, 2, 2}, {11, 14, 17, 20, 14, 16, 18, 20, -8, -8, -8, -8});
      RunConvTest(test, std::move(ep), {.program = program});
    }
  }
}

TEST(WebGpuConvAlgorithmTest, ForceOverlappingFp16Paths) {
#if defined(ORT_USE_EP_API_ADAPTERS)
  GTEST_SKIP() << "The FP16 feature check requires the built-in WebGPU EP.";
#else
  for (const auto& [algorithm, program] : {
           std::pair{ConvAlgorithm::Im2ColMatMul, "Im2ColMatMul"},
           std::pair{ConvAlgorithm::SpatialTiled, "Conv2dSpatialTiled"},
           std::pair{ConvAlgorithm::Conv2dMM, "Conv2dMM"},
       }) {
    for (const bool initializer : {true, false}) {
      SCOPED_TRACE(ConvAlgorithmName(algorithm));
      SCOPED_TRACE(initializer);
      for (const bool use_auto_pad : {false, true}) {
        SCOPED_TRACE(use_auto_pad);
        RunConv2dSpatialTiledEndToEndTest<MLFloat16>(use_auto_pad, "SAME_UPPER", initializer, true, "Relu", {},
                                                     WebGpuExecutionProviderWithConvAlgorithm(algorithm),
                                                     {.program = program});
      }
    }
  }
#endif
}

#if !defined(ORT_USE_EP_API_ADAPTERS)
TEST(WebGpuConvAlgorithmTest, ForceIm2ColWithOddInputChannels) {
  RunConv2dSpatialTiledEndToEndTest<MLFloat16>(true, "SAME_UPPER", true, true, "", {},
                                               WebGpuExecutionProviderWithConvAlgorithm(ConvAlgorithm::Im2ColMatMul),
                                               {.program = "Im2ColMatMul"}, /*cin=*/3);
}
#endif

TEST(WebGpuConvAlgorithmTest, ForcedIm2ColRejectsFp32) {
  RunConv2dSpatialTiledEndToEndTest<float>(false, "", true, true, "", {},
                                           WebGpuExecutionProviderWithConvAlgorithm(ConvAlgorithm::Im2ColMatMul),
                                           {.error = "Forced WebGPU Conv algorithm im2col_matmul is not available"});
}

#if !defined(ORT_USE_EP_API_ADAPTERS)
TEST(WebGpuConvAlgorithmTest, SpatialTiledUsesNarrowTileOnLimitedDevice) {
  uint32_t pixel_block_width;
  {
    auto ep = DefaultWebGpuExecutionProvider();
    if (!ep) {
      GTEST_SKIP() << "WebGPU execution provider is not available.";
    }
    const auto& context = WebGpuContextFactory::GetContext(ep->GetDeviceId());
    const auto& adapter_info = context.AdapterInfo();
    const uint32_t subgroup_min_size =
        context.DeviceHasFeature(wgpu::FeatureName::Subgroups) ? adapter_info.subgroupMinSize : 0u;
    pixel_block_width = Conv2dSpatialTiledPixelBlockWidth(subgroup_min_size, adapter_info.architecture);
  }
  WebGpuExecutionProviderTestOptions test_options;
  test_options.forced_conv_algorithm = ConvAlgorithm::SpatialTiled;
  test_options.max_compute_invocations_per_workgroup = 256 / pixel_block_width;
  RunConv2dSpatialTiledEndToEndTest<float>(true, "SAME_UPPER", true, true, "", {},
                                           WebGpuExecutionProviderWithTestOptions(test_options),
                                           {.program = "Conv2dSpatialTiled", .workgroup = pixel_block_width == 4 ? "8,8,1:" : "16,8,1:"});
}
#endif

}  // namespace
}  // namespace test
}  // namespace onnxruntime
