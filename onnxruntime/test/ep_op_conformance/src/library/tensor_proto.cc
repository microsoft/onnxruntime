// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "library/tensor_proto.h"

#include <bit>
#include <cstdint>
#include <cstring>
#include <limits>

#include "library/onnx_proto.h"

namespace ort_ep_op_conformance {

Result<size_t> ElementCount(std::span<const int64_t> shape) {
  // Every dimension is checked, including those after a zero, because ORT multiplies all of them and fails if a
  // partial product overflows.
  int64_t count = 1;
  for (const auto dimension : shape) {
    if (dimension < 0 || (dimension != 0 && count > std::numeric_limits<int64_t>::max() / dimension)) {
      return Status::Error("Invalid tensor shape");
    }
    count *= dimension;
  }
  if (static_cast<uint64_t>(count) > std::numeric_limits<size_t>::max()) {
    return Status::Error("Tensor too large");
  }
  return static_cast<size_t>(count);
}

Result<Tensor> ReadTensor(const onnx::TensorProto& proto, bool require_name) {
  if (proto.data_type() != onnx::TensorProto::FLOAT || (require_name && proto.name().empty()) ||
      proto.has_segment() || proto.data_location() == onnx::TensorProto::EXTERNAL || proto.external_data_size() ||
      proto.int32_data_size() || proto.int64_data_size() || proto.uint64_data_size() || proto.double_data_size() ||
      proto.string_data_size()) {
    return Status::Error("EP op conformance requires named, inline, dense float32 TensorProto");
  }

  Tensor tensor{proto.name(), {proto.dims().begin(), proto.dims().end()}, {}};
  auto element_count = ElementCount(tensor.shape);
  if (!element_count.IsOK()) {
    return element_count.GetStatus();
  }
  const size_t count = element_count.Value();
  if (count > std::numeric_limits<size_t>::max() / sizeof(float)) {
    return Status::Error("Tensor too large");
  }

  if (proto.has_raw_data()) {
    if (proto.float_data_size() || proto.raw_data().size() != count * sizeof(float)) {
      return Status::Error("Invalid raw tensor data size");
    }
    if constexpr (std::endian::native != std::endian::little) {
      return Status::Error("EP op conformance raw float data requires a little-endian host");
    }
    tensor.values.resize(count);
    if (count) {
      std::memcpy(tensor.values.data(), proto.raw_data().data(), count * sizeof(float));
    }
  } else {
    if (static_cast<size_t>(proto.float_data_size()) != count) {
      return Status::Error("Invalid tensor element count");
    }
    tensor.values.assign(proto.float_data().begin(), proto.float_data().end());
  }
  return tensor;
}

}  // namespace ort_ep_op_conformance
