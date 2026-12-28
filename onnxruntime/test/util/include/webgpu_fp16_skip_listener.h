// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <string_view>

#include "gtest/gtest.h"

namespace onnxruntime::test {

// Shared skip-message prefix emitted by ASSERT_STATUS_OK and BaseTester when
// skipping unsupported WebGPU FP16 execution. WebGpuFp16SkipUnwindListener
// matches this prefix to unwind out of nested helpers back to Test::Run().
inline constexpr std::string_view kWebGpuUnsupportedFp16SkipPrefix =
    "WebGPU device does not support ShaderF16";

#if GTEST_HAS_EXCEPTIONS && !defined(ORT_NO_EXCEPTIONS)
// Unwinds the entire test body when a nested helper (such as BaseTester::RunWithConfig or
// ASSERT_STATUS_OK) emits GTEST_SKIP() for an unsupported WebGPU ShaderF16 device, so callers
// do not continue into post-run assertions on empty outputs.
class WebGpuFp16SkipUnwindListener final : public ::testing::EmptyTestEventListener {
 public:
  void OnTestPartResult(const ::testing::TestPartResult& test_part_result) override {
    if (test_part_result.skipped() &&
        test_part_result.message() != nullptr &&
        std::string_view{test_part_result.message()}.find(kWebGpuUnsupportedFp16SkipPrefix) !=
            std::string_view::npos) {
      throw ::testing::AssertionException(test_part_result);
    }
  }
};
#endif

}  // namespace onnxruntime::test
