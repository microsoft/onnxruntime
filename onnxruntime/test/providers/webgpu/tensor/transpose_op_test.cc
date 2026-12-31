// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <cstdint>
#include <utility>
#include <vector>

#include "gtest/gtest.h"
#include "core/session/onnxruntime_session_options_config_keys.h"
#include "test/providers/provider_test_utils.h"
#include "test/util/include/default_providers.h"

namespace onnxruntime {
namespace test {

#ifdef USE_WEBGPU
TEST(TransposeOpTest, TransposeOpset24And25_WebGPU) {
  for (int opset : {24, 25}) {
    SCOPED_TRACE(opset);
    auto webgpu_ep = DefaultWebGpuExecutionProvider();
    if (webgpu_ep == nullptr) {
      GTEST_SKIP() << "WebGPU EP is not available.";
    }

    OpTester test("Transpose", opset);
    test.AddInput<int32_t>("data", {2, 3}, {1, 2, 3, 4, 5, 6});
    test.AddOutput<int32_t>("transposed", {3, 2}, {1, 4, 2, 5, 3, 6});
    SessionOptions options;
    ASSERT_STATUS_OK(options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
    test.Config(options).ConfigEp(std::move(webgpu_ep)).RunWithConfig();
  }
}

TEST(TransposeOpTest, ReshapeEquivalentPermutations_WebGPU) {
  auto run_case = [](const TensorShapeVector& input_shape,
                     const std::vector<int64_t>& perm,
                     const TensorShapeVector& output_shape) {
    auto webgpu_ep = DefaultWebGpuExecutionProvider();
    if (webgpu_ep == nullptr) {
      GTEST_SKIP() << "WebGPU EP is not available.";
    }

    const int64_t total = TensorShape(input_shape).Size();
    std::vector<float> data(static_cast<size_t>(total));
    for (int64_t i = 0; i < total; ++i) {
      data[static_cast<size_t>(i)] = static_cast<float>(i) * 0.25f - 3.0f;
    }

    OpTester test("Transpose", 21);
    test.AddAttribute<std::vector<int64_t>>("perm", perm);
    test.AddInput<float>("data", input_shape, data);
    test.AddOutput<float>("transposed", output_shape, data);
    SessionOptions options;
    ASSERT_STATUS_OK(options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
    test.Config(options).ConfigEp(std::move(webgpu_ep)).RunWithConfig();
  };

  // Pure size-1 dimension reorderings (including perm={0, 2, 3, 1} which also matches OIHW2OHWI).
  run_case({1, 4, 5, 1}, {0, 3, 1, 2}, {1, 1, 4, 5});
  run_case({1, 1, 4, 5}, {0, 2, 3, 1}, {1, 4, 5, 1});
  run_case({128, 1, 3, 3}, {0, 2, 3, 1}, {128, 3, 3, 1});
  run_case({3, 1, 2, 1, 4}, {1, 0, 2, 4, 3}, {1, 3, 2, 4, 1});
  run_case({1, 1, 1, 1}, {3, 2, 1, 0}, {1, 1, 1, 1});
  run_case({7}, {0}, {7});
}
#endif  // USE_WEBGPU

}  // namespace test
}  // namespace onnxruntime
