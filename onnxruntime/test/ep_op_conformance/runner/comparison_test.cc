// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "comparison.h"

#include <functional>
#include <iostream>
#include <limits>

namespace {

void ExpectFailure(const std::function<void()>& action) {
  bool failed = false;
  try {
    action();
  } catch (const std::runtime_error&) {
    failed = true;
  }
  if (!failed) {
    throw std::runtime_error("Expected comparison to fail");
  }
}

}  // namespace

int main() {
  using namespace onnxruntime::test::ep_op_conformance;
  try {
    const float infinity = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const std::vector<float> values{1, -2, infinity, -infinity, nan};
    CompareFloats(values, values.data(), values.size(), {});
    CompareFloats({}, nullptr, 0, {});
    const std::vector<float> nearby{1.00005f};
    CompareFloats({1}, nearby.data(), 1, {});
    ExpectFailure([&] { CompareFloats({1}, nearby.data(), 1, {0, 0, true}); });
    ExpectFailure([&] { CompareFloats({-infinity}, &infinity, 1, {}); });
    ExpectFailure([&] { CompareFloats({nan}, &nan, 1, {0, 0, false}); });
    ExpectFailure([&] { CompareFloats({1}, &nan, 1, {}); });
    ExpectFailure([&] { CompareFloats({1}, values.data(), 2, {}); });
    ExpectFailure([&] { CompareFloats({}, nullptr, 0, {-1, 0, true}); });
    ExpectFailure([&] { CompareFloats({}, nullptr, 0, {nan, 0, true}); });
    const float next = std::nextafter(1.0f, 2.0f);
    const float absolute = std::ldexp(1.0f, -24);
    const float relative = std::nextafter(absolute, 0.0f);
    CompareFloats({1}, &next, 1, {absolute, relative, true});
    const float maximum = std::numeric_limits<float>::max();
    const float negative_infinity = -infinity;
    ExpectFailure([&] { CompareFloats({maximum}, &infinity, 1, {}); });
    ExpectFailure([&] { CompareFloats({maximum}, &negative_infinity, 1, {}); });
    ExpectFailure([&] { CompareFloats({-maximum}, &negative_infinity, 1, {}); });
    ExpectFailure([&] { CompareFloats({infinity}, &negative_infinity, 1, {}); });
    const float negative_small = -std::ldexp(1.0f, -25);
    ExpectFailure([&] { CompareFloats({1}, &negative_small, 1, {1, 0, true}); });
    ExpectFailure([&] { CompareFloats({maximum}, &negative_infinity, 1, {maximum, maximum, true}); });
    const float negative_maximum = -maximum;
    CompareFloats({maximum}, &negative_maximum, 1, {maximum, maximum, true});
    ExpectFailure([&] { CompareFloats({}, nullptr, 0, {1e100, 0, true}); });
    ExpectFailure([&] { CompareFloats({}, nullptr, 0, {0, 1e100, true}); });
    std::cout << "20 comparison checks passed\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
