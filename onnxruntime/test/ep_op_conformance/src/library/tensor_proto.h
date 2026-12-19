// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// Internal to the EP op conformance library: conversion of ONNX TensorProto messages to Tensor.

#pragma once

#include <cstdint>
#include <span>

#include "ort_ep_op_conformance/case.h"
#include "ort_ep_op_conformance/status.h"

namespace onnx {
class TensorProto;
}  // namespace onnx

namespace ort_ep_op_conformance {

// Returns the number of elements of a tensor with shape. Fails if a dimension is negative, or if the count overflows
// int64_t, as ORT's own count does, or size_t.
Result<size_t> ElementCount(std::span<const int64_t> shape);

// Reads an inline, dense float32 TensorProto. Named tensors are required except for attribute values.
Result<Tensor> ReadTensor(const onnx::TensorProto& proto, bool require_name = true);

}  // namespace ort_ep_op_conformance
