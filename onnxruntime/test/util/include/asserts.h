// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <string_view>

#include "core/common/status.h"
#include "gtest/gtest.h"
#include "gmock/gmock.h"
#include "test/util/include/webgpu_fp16_skip_listener.h"

namespace onnxruntime::test {

// Must stay in sync with the ShaderF16 error emitted by
// onnxruntime/core/providers/webgpu/shader_helper.cc.
inline constexpr std::string_view kWebGpuUnsupportedFp16ErrorSubstr =
    "requires f16 but the device does not support it.";

inline bool IsUnsupportedWebGpuFp16Status(const Status& status) {
  return !status.IsOK() &&
         std::string_view{status.ErrorMessage()}.find(kWebGpuUnsupportedFp16ErrorSubstr) !=
             std::string_view::npos;
}

}  // namespace onnxruntime::test

// helpers to run a function and check the status, outputting any error if it fails.
// note: wrapped in do{} while(false) so the _tmp_status variable has limited scope
#define ASSERT_STATUS_OK(function)                                                                \
  do {                                                                                            \
    Status _tmp_status = (function);                                                              \
    if (onnxruntime::test::IsUnsupportedWebGpuFp16Status(_tmp_status)) {                          \
      GTEST_SKIP() << onnxruntime::test::kWebGpuUnsupportedFp16SkipPrefix << ": " << _tmp_status; \
    }                                                                                             \
    ASSERT_TRUE(_tmp_status.IsOK()) << _tmp_status;                                               \
  } while (false)

#define EXPECT_STATUS_OK(function)                  \
  do {                                              \
    Status _tmp_status = (function);                \
    EXPECT_TRUE(_tmp_status.IsOK()) << _tmp_status; \
  } while (false)

#define ASSERT_STATUS_NOT_OK(function) \
  do {                                 \
    Status _tmp_status = (function);   \
    ASSERT_FALSE(_tmp_status.IsOK());  \
  } while (false)

#define EXPECT_STATUS_NOT_OK(function) \
  do {                                 \
    Status _tmp_status = (function);   \
    EXPECT_FALSE(_tmp_status.IsOK());  \
  } while (false)

#define ASSERT_STATUS_NOT_OK_AND_HAS_SUBSTR(function, msg)              \
  do {                                                                  \
    Status _tmp_status = (function);                                    \
    ASSERT_FALSE(_tmp_status.IsOK());                                   \
    ASSERT_THAT(_tmp_status.ErrorMessage(), ::testing::HasSubstr(msg)); \
  } while (false)

#define EXPECT_STATUS_NOT_OK_AND_HAS_SUBSTR(function, msg)              \
  do {                                                                  \
    Status _tmp_status = (function);                                    \
    EXPECT_FALSE(_tmp_status.IsOK());                                   \
    EXPECT_THAT(_tmp_status.ErrorMessage(), ::testing::HasSubstr(msg)); \
  } while (false)
