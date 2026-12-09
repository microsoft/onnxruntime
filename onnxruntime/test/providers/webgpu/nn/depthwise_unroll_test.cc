// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <type_traits>
#include <vector>
#include "gtest/gtest.h"
#include "core/session/onnxruntime_session_options_config_keys.h"
#include "test/providers/provider_test_utils.h"
#include "test/util/include/default_providers.h"
#include "test/util/include/scoped_env_vars.h"

namespace onnxruntime::test {
namespace {
template <typename T>
void CheckDepthwise(int64_t kernel, int64_t stride, int64_t dilation, int64_t channels) {
  auto ep = DefaultWebGpuExecutionProvider(true);
  if (!ep) GTEST_SKIP() << "WebGPU EP is not available";
  ScopedEnvironmentVariables unroll{{{"ORT_WEBGPU_DEPTHWISE_UNROLL", "1"}}};
  constexpr int64_t batch = 2, height = 9, width = 11;
  const int64_t padding = kernel / 2 * dilation;
  const int64_t oh = (height - 1) / stride + 1, ow = (width - 1) / stride + 1;
  const auto value = [](T v) {
    if constexpr (std::is_same_v<T, float>)
      return v;
    else
      return v.ToFloat();
  };
  std::vector<T> input, weights, bias, expected;
  for (int64_t i = 0; i < batch * channels * height * width; ++i) input.emplace_back(static_cast<float>(i % 23 - 11) * .0625f);
  for (int64_t i = 0; i < channels * kernel * kernel; ++i) weights.emplace_back(static_cast<float>(i % 7 - 3) * .125f);
  for (int64_t c = 0; c < channels; ++c) bias.emplace_back(static_cast<float>(c % 5 - 2) * .03125f);
  for (int64_t b = 0; b < batch; ++b) {
    for (int64_t c = 0; c < channels; ++c) {
      for (int64_t y = 0; y < oh; ++y) {
        for (int64_t x = 0; x < ow; ++x) {
          float sum = 0;
          for (int64_t ky = 0; ky < kernel; ++ky) {
            for (int64_t kx = 0; kx < kernel; ++kx) {
              const int64_t iy = y * stride + ky * dilation - padding;
              const int64_t ix = x * stride + kx * dilation - padding;
              if (iy >= 0 && iy < height && ix >= 0 && ix < width) {
                sum += value(input[((b * channels + c) * height + iy) * width + ix]) *
                       value(weights[(c * kernel + ky) * kernel + kx]);
              }
            }
          }
          expected.emplace_back(sum + value(bias[c]));
        }
      }
    }
  }
  OpTester test("Conv", 11);
  test.AddAttribute("group", channels);
  test.AddAttribute("strides", std::vector<int64_t>{stride, stride});
  test.AddAttribute("dilations", std::vector<int64_t>{dilation, dilation});
  test.AddAttribute("pads", std::vector<int64_t>{padding, padding, padding, padding});
  test.AddInput<T>("X", {batch, channels, height, width}, input);
  test.AddInput<T>("W", {channels, 1, kernel, kernel}, weights, true);
  test.AddInput<T>("B", {channels}, bias, true);
  test.AddOutput<T>("Y", {batch, channels, oh, ow}, expected);
  test.SetOutputTolerance(.002f);
  SessionOptions options;
  ASSERT_STATUS_OK(options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
  test.Config(options).ConfigEp(std::move(ep)).RunWithConfig();
}
}  // namespace

TEST(WebGpuDepthwiseUnrollTest, KernelsStridesDilationsAndFallback) {
  for (int64_t kernel : {3, 5}) {
    CheckDepthwise<float>(kernel, 1, 1, 16);
    CheckDepthwise<MLFloat16>(kernel, 2, 1, 24);
    CheckDepthwise<MLFloat16>(kernel, 1, 2, 16);
  }
  CheckDepthwise<float>(7, 1, 1, 16);
  CheckDepthwise<MLFloat16>(3, 1, 1, 6);
}
}  // namespace onnxruntime::test
