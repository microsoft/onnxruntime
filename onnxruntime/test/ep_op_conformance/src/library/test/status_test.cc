// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "ort_ep_op_conformance/status.h"

#include <gtest/gtest.h>

namespace ort_ep_op_conformance {
namespace {

TEST(StatusDeathTest, ValueOfErrorResultAborts) {
  const Result<int> result = Status::Error("broken");
  EXPECT_DEATH(static_cast<void>(result.value()), "Result::value\\(\\) called on an error: broken");
}

}  // namespace
}  // namespace ort_ep_op_conformance
