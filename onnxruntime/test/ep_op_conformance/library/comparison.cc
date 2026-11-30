// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "comparison.h"

#include <cmath>
#include <limits>
#include <string>

namespace onnxruntime::test::ep_op_conformance {

Status ValidateComparison(const Comparison& policy) {
  if (!std::isfinite(policy.absolute) || !std::isfinite(policy.relative) || policy.absolute < 0 ||
      policy.relative < 0) {
    return Status::Error("Comparison tolerances must be finite and nonnegative");
  }
  if (policy.absolute > std::numeric_limits<float>::max() || policy.relative > std::numeric_limits<float>::max()) {
    return Status::Error("Comparison tolerances must fit float32");
  }
  return Status();
}

Status CompareValues(const std::vector<float>& expected, const std::vector<float>& actual, const Comparison& policy) {
  EP_OP_CONFORMANCE_RETURN_IF_ERROR(ValidateComparison(policy));
  if (expected.size() != actual.size()) {
    return Status::Error("Output element count mismatch");
  }
  for (size_t index = 0; index < expected.size(); ++index) {
    const double reference = expected[index];
    const double observed = actual[index];
    bool matches;
    if (std::isnan(reference) || std::isnan(observed)) {
      matches = policy.nan_equal && std::isnan(reference) && std::isnan(observed);
    } else if (std::isinf(reference) || std::isinf(observed)) {
      matches = reference == observed;
    } else {
      // Tolerances are applied in float32, matching OpTester.
      const float relative_tolerance = static_cast<float>(policy.relative) * std::abs(expected[index]);
      const float tolerance = static_cast<float>(policy.absolute) + relative_tolerance;
      matches = std::abs(reference - observed) <= static_cast<double>(tolerance);
    }
    if (!matches) {
      return Status::Error("Output mismatch at element " + std::to_string(index));
    }
  }
  return Status();
}

Status Compare(const Tensor& expected, const Tensor& actual, const Comparison& policy) {
  if (actual.shape != expected.shape) {
    return Status::Error("Output dtype or shape mismatch: " + expected.name);
  }
  return CompareValues(expected.values, actual.values, policy);
}

}  // namespace onnxruntime::test::ep_op_conformance
