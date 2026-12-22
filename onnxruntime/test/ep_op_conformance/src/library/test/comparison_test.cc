// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "library/comparison.h"

#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <vector>

namespace ort_ep_op_conformance {
namespace {

bool Matches(const std::vector<float>& expected, const std::vector<float>& actual, Comparison policy = {}) {
  return CompareValues(expected, actual, policy).IsOK();
}

TEST(ComparisonTest, EqualAndEmptyOutputs) {
  const float infinity = std::numeric_limits<float>::infinity();
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const std::vector<float> values{1, -2, infinity, -infinity, nan};
  EXPECT_TRUE(Matches(values, values));
  EXPECT_TRUE(Matches({}, {}));
}

TEST(ComparisonTest, Tolerances) {
  EXPECT_TRUE(Matches({1}, {1.00005f}));
  EXPECT_FALSE(Matches({1}, {1.00005f}, {0, 0, true}));
  const float next = std::nextafter(1.0f, 2.0f);
  const float absolute = std::ldexp(1.0f, -24);
  const float relative = std::nextafter(absolute, 0.0f);
  EXPECT_TRUE(Matches({1}, {next}, {absolute, relative, true}));
  EXPECT_FALSE(Matches({1}, {-std::ldexp(1.0f, -25)}, {1, 0, true}));
}

TEST(ComparisonTest, InfinitiesAndNan) {
  const float infinity = std::numeric_limits<float>::infinity();
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float maximum = std::numeric_limits<float>::max();
  EXPECT_FALSE(Matches({-infinity}, {infinity}));
  EXPECT_FALSE(Matches({infinity}, {-infinity}));
  EXPECT_FALSE(Matches({maximum}, {infinity}));
  EXPECT_FALSE(Matches({maximum}, {-infinity}));
  EXPECT_FALSE(Matches({-maximum}, {-infinity}));
  EXPECT_FALSE(Matches({maximum}, {-infinity}, {maximum, maximum, true}));
  EXPECT_FALSE(Matches({nan}, {nan}, {0, 0, false}));
  EXPECT_FALSE(Matches({1}, {nan}));
  EXPECT_TRUE(Matches({maximum}, {-maximum}, {maximum, maximum, true}));
}

TEST(ComparisonTest, InvalidInputsAndPolicies) {
  const float nan = std::numeric_limits<float>::quiet_NaN();
  EXPECT_EQ(CompareValues(std::vector<float>{1}, std::vector<float>{1, 1}, {}).Message(),
            "Output element count mismatch");
  EXPECT_TRUE(ValidateComparison({0, 0, true}).IsOK());
  EXPECT_FALSE(ValidateComparison({-1, 0, true}).IsOK());
  EXPECT_FALSE(ValidateComparison({nan, 0, true}).IsOK());
  EXPECT_FALSE(ValidateComparison({1e100, 0, true}).IsOK());
  EXPECT_FALSE(ValidateComparison({0, 1e100, true}).IsOK());
}

TEST(ComparisonTest, ShapeAndElementDiagnostics) {
  const Tensor expected{"Y", {2}, {1, 2}};
  EXPECT_TRUE(Compare(expected, {"Y", {2}, {1, 2}}, {}).IsOK());
  EXPECT_EQ(Compare(expected, {"Y", {1, 2}, {1, 2}}, {}).Message(), "Output dtype or shape mismatch: Y");
  EXPECT_EQ(Compare(expected, {"Y", {2}, {1, 3}}, {}).Message(), "Output mismatch at element 1");
}

}  // namespace
}  // namespace ort_ep_op_conformance
