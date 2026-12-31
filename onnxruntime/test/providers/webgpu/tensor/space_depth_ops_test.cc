// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "gtest/gtest.h"
#include "core/session/onnxruntime_session_options_config_keys.h"
#include "test/providers/provider_test_utils.h"
#include "test/util/include/default_providers.h"

namespace onnxruntime {
namespace test {

TEST(TensorOpTest, DepthToSpaceTest_WebGPU_DefaultMode1) {
  OpTester test("DepthToSpace", 11);
  constexpr int64_t blocksize = 2;
  test.AddAttribute("blocksize", blocksize);

  constexpr int64_t N = 1, C = 8, H = 1, W = 1;
  std::vector<float> X = {0, 9, 18, 27, 36, 45, 54, 63};

  test.AddInput<float>("input", {N, C, H, W}, X);

  std::vector<float> result = {0, 18, 36, 54, 9, 27, 45, 63};

  test.AddOutput<float>("output", {1, 2, 2, 2}, result);
  test.Run();
}

TEST(TensorOpTest, DepthToSpaceTest_WebGPU_DefaultMode2) {
  OpTester test("DepthToSpace", 11);
  constexpr int64_t blocksize = 2;
  test.AddAttribute("blocksize", blocksize);

  constexpr int64_t N = 2, C = 8, H = 1, W = 2;
  std::vector<float> X = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28,
                          29, 30, 31};

  test.AddInput<float>("input", {N, C, H, W}, X);

  std::vector<float> result = {0, 4, 1, 5, 8, 12, 9, 13, 2, 6, 3, 7, 10, 14, 11, 15, 16, 20, 17, 21, 24, 28, 25, 29, 18, 22, 19, 23, 26,
                               30, 27, 31};

  test.AddOutput<float>("output", {2, 2, 2, 4}, result);
  test.Run();
}

TEST(TensorOpTest, DepthToSpaceTest_WebGPU_DCR1) {
  OpTester test("DepthToSpace", 11);
  constexpr int64_t blocksize = 2;
  test.AddAttribute("blocksize", blocksize);
  test.AddAttribute("mode", "DCR");

  constexpr int64_t N = 1, C = 8, H = 1, W = 1;
  std::vector<float> X = {0, 9, 18, 27, 36, 45, 54, 63};

  test.AddInput<float>("input", {N, C, H, W}, X);

  std::vector<float> result = {0, 18, 36, 54, 9, 27, 45, 63};

  test.AddOutput<float>("output", {1, 2, 2, 2}, result);
  test.Run();
}

TEST(TensorOpTest, DepthToSpaceTest_WebGPU_DCR2) {
  OpTester test("DepthToSpace", 11);
  constexpr int64_t blocksize = 2;
  test.AddAttribute("blocksize", blocksize);
  test.AddAttribute("mode", "DCR");

  constexpr int64_t N = 2, C = 8, H = 1, W = 2;
  std::vector<float> X = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28,
                          29, 30, 31};

  test.AddInput<float>("input", {N, C, H, W}, X);

  std::vector<float> result = {0, 4, 1, 5, 8, 12, 9, 13, 2, 6, 3, 7, 10, 14, 11, 15, 16, 20, 17, 21, 24, 28, 25, 29, 18, 22, 19, 23, 26,
                               30, 27, 31};

  test.AddOutput<float>("output", {2, 2, 2, 4}, result);
  test.Run();
}

TEST(TensorOpTest, DepthToSpaceTest_WebGPU_CRD1) {
  OpTester test("DepthToSpace", 11);
  constexpr int64_t blocksize = 2;
  test.AddAttribute("blocksize", blocksize);
  test.AddAttribute("mode", "CRD");

  constexpr int64_t N = 1, C = 8, H = 1, W = 1;
  std::vector<float> X = {0, 9, 18, 27, 36, 45, 54, 63};

  test.AddInput<float>("input", {N, C, H, W}, X);

  std::vector<float> result = {0, 9, 18, 27, 36, 45, 54, 63};

  test.AddOutput<float>("output", {1, 2, 2, 2}, result);
  test.Run();
}

TEST(TensorOpTest, DepthToSpaceTest_WebGPU_CRD2) {
  OpTester test("DepthToSpace", 11);
  constexpr int64_t blocksize = 2;
  test.AddAttribute("blocksize", blocksize);
  test.AddAttribute("mode", "CRD");

  constexpr int64_t N = 2, C = 8, H = 1, W = 2;
  std::vector<float> X = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28,
                          29, 30, 31};

  test.AddInput<float>("input", {N, C, H, W}, X);

  std::vector<float> result = {0, 2, 1, 3, 4, 6, 5, 7, 8, 10, 9, 11, 12, 14, 13, 15, 16, 18, 17, 19, 20, 22, 21, 23, 24, 26, 25, 27, 28,
                               30, 29, 31};

  test.AddOutput<float>("output", {2, 2, 2, 4}, result);
  test.Run();
}

#ifdef USE_WEBGPU
template <typename T>
static void RunDepthToSpaceIntegerTest(std::string_view mode, int opset) {
  auto webgpu_ep = DefaultWebGpuExecutionProvider();
  if (webgpu_ep == nullptr) {
    GTEST_SKIP() << "WebGPU EP is not available.";
  }

  OpTester test("DepthToSpace", opset);
  test.AddAttribute<int64_t>("blocksize", 2);
  test.AddAttribute<std::string>("mode", std::string(mode));

  // Include values that cannot be represented exactly in float32 to verify lossless integer handling.
  std::vector<T> X;
  if constexpr (std::is_same_v<T, int32_t>) {
    X = {-16777217, 16777217, -16777219, 16777219, 0, 1, -2, 2147483647};
  } else {
    X = {16777217u, 16777219u, 0xFFFFFFF0u, 0xFFFFFFF1u, 0u, 1u, 2u, 0xFFFFFFFFu};
  }

  std::vector<T> expected;
  if (mode == "DCR") {
    expected = {X[0], X[2], X[4], X[6], X[1], X[3], X[5], X[7]};
  } else {
    expected = {X[0], X[1], X[2], X[3], X[4], X[5], X[6], X[7]};
  }

  test.AddInput<T>("input", {1, 8, 1, 1}, X);
  test.AddOutput<T>("output", {1, 2, 2, 2}, expected);

  SessionOptions options;
  ASSERT_STATUS_OK(options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
  test.Config(options).ConfigEp(std::move(webgpu_ep)).RunWithConfig();
}

TEST(TensorOpTest, DepthToSpaceTest_WebGPU_Int32AndUint32) {
  for (int opset : {11, 13, 28}) {
    for (const char* mode : {"DCR", "CRD"}) {
      SCOPED_TRACE(MakeString("opset=", opset, ", mode=", mode));
      RunDepthToSpaceIntegerTest<int32_t>(mode, opset);
      RunDepthToSpaceIntegerTest<uint32_t>(mode, opset);
    }
  }
}
#endif  // USE_WEBGPU

}  // namespace test
}  // namespace onnxruntime
