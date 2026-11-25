// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "comparison.h"

#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace onnxruntime::test::ep_op_conformance {
namespace {

TEST(ComparisonTest, EqualAndEmptyOutputs) {
  const float infinity = std::numeric_limits<float>::infinity();
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const std::vector<float> values{1, -2, infinity, -infinity, nan};
  EXPECT_NO_THROW(CompareFloats(values, values.data(), values.size(), {}));
  EXPECT_NO_THROW(CompareFloats({}, nullptr, 0, {}));
}

TEST(ComparisonTest, Tolerances) {
  const float nearby = 1.00005f;
  EXPECT_NO_THROW(CompareFloats({1}, &nearby, 1, {}));
  EXPECT_THROW(CompareFloats({1}, &nearby, 1, (Comparison{0, 0, true})), std::runtime_error);
  const float next = std::nextafter(1.0f, 2.0f);
  const float absolute = std::ldexp(1.0f, -24);
  const float relative = std::nextafter(absolute, 0.0f);
  EXPECT_NO_THROW(CompareFloats({1}, &next, 1, (Comparison{absolute, relative, true})));
  const float negative_small = -std::ldexp(1.0f, -25);
  EXPECT_THROW(CompareFloats({1}, &negative_small, 1, (Comparison{1, 0, true})), std::runtime_error);
}

TEST(ComparisonTest, InfinitiesAndNan) {
  const float infinity = std::numeric_limits<float>::infinity();
  const float negative_infinity = -infinity;
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float maximum = std::numeric_limits<float>::max();
  EXPECT_THROW(CompareFloats({-infinity}, &infinity, 1, {}), std::runtime_error);
  EXPECT_THROW(CompareFloats({infinity}, &negative_infinity, 1, {}), std::runtime_error);
  EXPECT_THROW(CompareFloats({maximum}, &infinity, 1, {}), std::runtime_error);
  EXPECT_THROW(CompareFloats({maximum}, &negative_infinity, 1, {}), std::runtime_error);
  EXPECT_THROW(CompareFloats({-maximum}, &negative_infinity, 1, {}), std::runtime_error);
  EXPECT_THROW(CompareFloats({maximum}, &negative_infinity, 1, (Comparison{maximum, maximum, true})),
               std::runtime_error);
  EXPECT_THROW(CompareFloats({nan}, &nan, 1, (Comparison{0, 0, false})), std::runtime_error);
  EXPECT_THROW(CompareFloats({1}, &nan, 1, {}), std::runtime_error);
  const float negative_maximum = -maximum;
  EXPECT_NO_THROW(CompareFloats({maximum}, &negative_maximum, 1, (Comparison{maximum, maximum, true})));
}

TEST(ComparisonTest, InvalidInputsAndPolicies) {
  const float value = 1;
  const float nan = std::numeric_limits<float>::quiet_NaN();
  EXPECT_THROW(CompareFloats({1}, &value, 2, {}), std::runtime_error);
  EXPECT_THROW(CompareFloats({}, nullptr, 0, (Comparison{-1, 0, true})), std::runtime_error);
  EXPECT_THROW(CompareFloats({}, nullptr, 0, (Comparison{nan, 0, true})), std::runtime_error);
  EXPECT_THROW(CompareFloats({}, nullptr, 0, (Comparison{1e100, 0, true})), std::runtime_error);
  EXPECT_THROW(CompareFloats({}, nullptr, 0, (Comparison{0, 1e100, true})), std::runtime_error);
}

}  // namespace
}  // namespace onnxruntime::test::ep_op_conformance
