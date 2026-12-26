// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "test/contrib_ops/cuda_kernels/router_gate_up_proj_kernel_test.h"

#include <gtest/gtest.h>

#include <algorithm>

namespace onnxruntime::test {
namespace {

namespace rgt = router_gate_up_proj;

void ExpectSame(const std::vector<uint16_t>& expected, const std::vector<uint16_t>& actual, const char* what) {
  ASSERT_EQ(expected.size(), actual.size()) << what;
  const auto mismatch = std::mismatch(expected.begin(), expected.end(), actual.begin());
  EXPECT_EQ(mismatch.first, expected.end()) << what << " element " << mismatch.first - expected.begin();
}

void CheckTileParity(bool bf16) {
  if (const auto reason = rgt::TileParitySkipReason(bf16); !reason.empty()) {
    GTEST_SKIP() << reason;
  }
  const auto results = rgt::RunTileParity(bf16);
  for (bool packed : {false, true}) {
    SCOPED_TRACE(packed ? "Q8 shared expert" : "dense weights");
    const auto& result = results[packed ? 1 : 0];
    ExpectSame(result.wide.router, result.narrow.router, "router");
    ExpectSame(result.wide.activated, result.narrow.activated, "activated");
  }
}

TEST(RouterGateUpProjKernelTest, Float16TileWidthsAreBitwiseEqual) { CheckTileParity(false); }
TEST(RouterGateUpProjKernelTest, BFloat16TileWidthsAreBitwiseEqual) { CheckTileParity(true); }

TEST(RouterGateUpProjKernelTest, NarrowTileWaitsForActivationProducer) {
  if (const auto reason = rgt::ProgrammaticDependentLaunchSkipReason(); !reason.empty()) {
    GTEST_SKIP() << reason;
  }
  const auto serialized = rgt::RunNarrowTileAfterProducer(false);
  ASSERT_EQ(serialized.front(), rgt::BFloat16Bits(10.0f));
  const auto pdl = rgt::RunNarrowTileAfterProducer(true);
  ExpectSame(serialized, pdl, "output");
}

}  // namespace
}  // namespace onnxruntime::test
