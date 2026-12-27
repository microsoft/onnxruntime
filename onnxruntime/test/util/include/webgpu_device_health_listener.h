// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include "gtest/gtest.h"

#include "core/common/status.h"

namespace onnxruntime::webgpu {
Status CheckAndResetUnhealthyWebGpuContexts();
}  // namespace onnxruntime::webgpu

namespace onnxruntime::test {

// Detects WebGPU device loss or uncaptured device errors at the end of each test
// (DawnTest / Chromium GPU test-harness pattern) and attributes the failure directly
// to the offending test instead of letting a poisoned preserved device fail the next
// unrelated test. Also evicts any poisoned idle context so subsequent tests start fresh.
class WebGpuDeviceHealthListener final : public ::testing::EmptyTestEventListener {
 public:
  void OnTestEnd(const ::testing::TestInfo& test_info) override {
    const Status health = onnxruntime::webgpu::CheckAndResetUnhealthyWebGpuContexts();
    if (!health.IsOK() && !test_info.result()->Failed()) {
      ADD_FAILURE() << "WebGPU device became unhealthy during test "
                    << test_info.test_suite_name() << "." << test_info.name()
                    << " (cross-test contamination guard): " << health.ErrorMessage();
    }
  }
};

}  // namespace onnxruntime::test
