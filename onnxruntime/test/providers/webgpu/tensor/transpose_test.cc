// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <cstdint>
#include <numeric>
#include <utility>
#include <vector>

#include "gtest/gtest.h"
#include "core/framework/tensor_shape.h"
#include "core/session/onnxruntime_session_options_config_keys.h"
#include "test/providers/provider_test_utils.h"
#include "test/util/include/asserts.h"
#include "test/util/include/default_providers.h"

namespace onnxruntime::test {
namespace {

void RunTranspose(const std::vector<int64_t>& shape, const std::vector<int64_t>& perm) {
  std::vector<int64_t> output_shape;
  output_shape.reserve(perm.size());
  for (auto axis : perm) {
    output_shape.push_back(shape[axis]);
  }
  const TensorShape input_shape(shape);
  std::vector<float> input(static_cast<size_t>(input_shape.Size()));
  std::iota(input.begin(), input.end(), 1.0f);
  std::vector<float> expected(input.size());
  for (size_t offset = 0; offset < input.size(); ++offset) {
    size_t dst = 0;
    for (auto axis : perm) {
      const auto dim = static_cast<size_t>(shape[axis]);
      const auto stride = static_cast<size_t>(input_shape.SizeFromDimension(axis + 1));
      dst = dst * dim + (offset / stride) % dim;
    }
    expected[dst] = input[offset];
  }

  OpTester test("Transpose", 13);
  test.AddAttribute("perm", perm);
  test.AddInput<float>("X", shape, input);
  test.AddOutput<float>("Y", output_shape, expected);
  SessionOptions options;
  ASSERT_STATUS_OK(options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
  auto ep = DefaultWebGpuExecutionProvider();
  ASSERT_NE(ep, nullptr);
  test.Config(options).ConfigEp(std::move(ep)).RunWithConfig();
}

class WebGpuTransposeCacheTest : public testing::TestWithParam<bool> {};

TEST_P(WebGpuTransposeCacheTest, AlternatingPermutations) {
  // Hold context 0 across sessions so different permutations compete for the same program cache.
  auto keep_alive = DefaultWebGpuExecutionProvider();
  ASSERT_NE(keep_alive, nullptr);
  const std::vector<int64_t> a{2, 0, 1};
  const std::vector<int64_t> b{1, 2, 0};
  const bool reverse = GetParam();
  for (int repeat = 0; repeat < 2; ++repeat) {
    RunTranspose({2, 3, 4}, reverse ? b : a);
    RunTranspose({2, 3, 4}, reverse ? a : b);
    RunTranspose({2, 3, reverse ? 5 : 4}, {1, 0, 2});
    RunTranspose({2, 3, reverse ? 4 : 5}, {1, 0, 2});
  }
}

INSTANTIATE_TEST_SUITE_P(BothOrders, WebGpuTransposeCacheTest, testing::Bool());

TEST(WebGpuTransposeTest, OtherPaths) {
  RunTranspose({33, 35}, {1, 0});
  RunTranspose({128, 3, 2, 2}, {0, 2, 3, 1});
  RunTranspose({2, 0, 4}, {2, 0, 1});
  RunTranspose({5}, {0});
}

}  // namespace
}  // namespace onnxruntime::test
