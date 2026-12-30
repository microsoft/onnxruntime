// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// Internal to the EP op conformance library: output comparison.

#pragma once

#include <span>

#include "ort_ep_op_conformance/case.h"
#include "ort_ep_op_conformance/status.h"

namespace ort_ep_op_conformance {

// Reads a case.json comparison policy: {"atol": ..., "rtol": ..., "nan_equal": ...}. Case::Create validates it.
Result<Comparison> ReadComparison(const Json& policy);

// Checks that the tolerances are finite, nonnegative, and representable as float32.
Status ValidateComparison(const Comparison& policy);

// Compares values element-wise: |expected - actual| <= atol + rtol * |expected|, with NaN and infinity rules. policy
// must be valid.
Status CompareValues(std::span<const float> expected, std::span<const float> actual, const Comparison& policy);

// Compares an actual output with its expected tensor, including shape.
Status Compare(const Tensor& expected, const Tensor& actual, const Comparison& policy);

}  // namespace ort_ep_op_conformance
