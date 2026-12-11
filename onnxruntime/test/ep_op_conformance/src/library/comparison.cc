// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "library/comparison.h"

#include <cmath>
#include <limits>
#include <string>

#include "library/json_util.h"

namespace ort_ep_op_conformance {

Result<Comparison> ReadComparison(const Json& policy) {
  EP_OP_CONFORMANCE_RETURN_IF_ERROR(CheckFields(policy, {"atol", "rtol", "nan_equal"}));
  EP_OP_CONFORMANCE_RETURN_IF_ERROR(RequireFields(policy, {"atol", "rtol", "nan_equal"}));
  const auto& atol = *Field(policy, "atol");
  const auto& rtol = *Field(policy, "rtol");
  const auto& nan_equal = *Field(policy, "nan_equal");
  if (!atol.is_number() || !rtol.is_number() || !nan_equal.is_boolean()) {
    return Status::Error("Invalid comparison policy");
  }
  Comparison result{atol.get<double>(), rtol.get<double>(), nan_equal.get<bool>()};
  EP_OP_CONFORMANCE_RETURN_IF_ERROR(ValidateComparison(result));
  return result;
}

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

Status CompareValues(std::span<const float> expected, std::span<const float> actual, const Comparison& policy) {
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

}  // namespace ort_ep_op_conformance
