// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <vector>

#include "case.h"

namespace onnxruntime::test::ep_op_conformance {

Status ValidateComparison(const Comparison& policy);

// Compares values element-wise: |expected - actual| <= atol + rtol * |expected|, with NaN and infinity rules.
Status CompareValues(const std::vector<float>& expected, const std::vector<float>& actual, const Comparison& policy);

// Compares an actual output with its expected tensor, including shape.
Status Compare(const Tensor& expected, const Tensor& actual, const Comparison& policy);

}  // namespace onnxruntime::test::ep_op_conformance
