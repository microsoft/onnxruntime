// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <vector>
#include "gtest/gtest.h"
#include "core/session/onnxruntime_session_options_config_keys.h"
#include "test/providers/provider_test_utils.h"
#include "test/util/include/default_providers.h"
#include "test/util/include/scoped_env_vars.h"

namespace onnxruntime::test {
namespace {
template <typename T>
void CheckRgb(const std::vector<int64_t>& shape) {
  auto ep = DefaultWebGpuExecutionProvider();
  if (!ep) GTEST_SKIP() << "WebGPU EP is not available";
  const auto n = shape[0], c = shape[1], h = shape[2], w = shape[3];
  std::vector<T> input, expected;
  for (int64_t i = 0; i < n * c * h * w; ++i) input.emplace_back(static_cast<float>(i % 31 - 15) * .125f);
  for (int64_t b = 0; b < n; ++b) {
    for (int64_t y = 0; y < h; ++y) {
      for (int64_t x = 0; x < w; ++x) {
        for (int64_t ch = 0; ch < c; ++ch) expected.push_back(input[((b * c + ch) * h + y) * w + x]);
      }
    }
  }
  OpTester test("Transpose", 13);
  test.AddAttribute("perm", std::vector<int64_t>{0, 2, 3, 1});
  test.AddInput<T>("X", shape, input);
  test.AddOutput<T>("Y", {n, h, w, c}, expected);
  test.SetOutputTolerance(0.f);
  SessionOptions options;
  ASSERT_STATUS_OK(options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
  test.Config(options).ConfigEp(std::move(ep)).RunWithConfig();
}
}  // namespace

TEST(WebGpuRgbTransposeTest, PackedPlanesBatchesAndFallback) {
  for (const char* mode : {"1", "2", "3"}) {
    ScopedEnvironmentVariables setting{{{"ORT_WEBGPU_TRANSPOSE_RGB", mode}}};
    for (const auto& shape : std::vector<std::vector<int64_t>>{
             {1, 3, 2, 2}, {2, 3, 3, 4}, {1, 3, 144, 256}, {1, 3, 5, 7}, {1, 4, 2, 4}, {1, 3, 0, 4}}) {
      CheckRgb<float>(shape);
      CheckRgb<MLFloat16>(shape);
    }
  }
}
}  // namespace onnxruntime::test
