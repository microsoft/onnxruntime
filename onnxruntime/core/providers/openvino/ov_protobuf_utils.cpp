// Copyright (C) Intel Corporation
// Licensed under the MIT License

#include "ov_protobuf_utils.h"

#include <cstddef>
#include <cstdint>
#include <cstring>

#include "core/common/common.h"
#include "core/common/safeint.h"
#include "core/graph/onnx_protobuf.h"

namespace onnxruntime {
namespace openvino_ep {
float get_float_initializer_data(const void* initializer) {
  const auto* tp = reinterpret_cast<const ONNX_NAMESPACE::TensorProto*>(initializer);
  ORT_ENFORCE((tp->has_data_type() && (tp->data_type() == ONNX_NAMESPACE::TensorProto_DataType_FLOAT)));

  // A FLOAT scalar/tensor may store its value either in the typed float_data
  // field or in raw_data. Indexing float_data(0) when it is empty is undefined
  // behavior, so pick the field that actually holds the data.
  if (tp->float_data_size() > 0) {
    return tp->float_data(0);
  }

  ORT_ENFORCE(tp->has_raw_data() && tp->raw_data().size() >= sizeof(float),
              "FLOAT initializer has neither float_data nor sufficient raw_data to read a value");
  float value;
  std::memcpy(&value, tp->raw_data().data(), sizeof(float));
  return value;
}
void set_float_initializer_data(const void* initializer, float data) {
  auto* tp = (ONNX_NAMESPACE::TensorProto*)(initializer);
  ORT_ENFORCE((tp->has_data_type() && (tp->data_type() == ONNX_NAMESPACE::TensorProto_DataType_FLOAT)));

  // Mirror get_float_initializer_data: write back into whichever storage the
  // initializer actually uses. set_float_data(0, data) on an empty float_data
  // field is an out-of-bounds write.
  if (tp->float_data_size() > 0) {
    tp->set_float_data(0, data);
    return;
  }

  ORT_ENFORCE(tp->has_raw_data() && tp->raw_data().size() >= sizeof(float),
              "FLOAT initializer has neither float_data nor sufficient raw_data to write a value");
  tp->set_raw_data(&data, sizeof(float));
}

void scale_float_initializer_data(const void* initializer, float scale_factor) {
  auto* tp = const_cast<ONNX_NAMESPACE::TensorProto*>(
      reinterpret_cast<const ONNX_NAMESPACE::TensorProto*>(initializer));
  ORT_ENFORCE(tp != nullptr && tp->has_data_type() &&
              tp->data_type() == ONNX_NAMESPACE::TensorProto_DataType_FLOAT);

  if (tp->dims_size() == 0) {
    const float cur_scale = get_float_initializer_data(tp);
    set_float_initializer_data(tp, cur_scale / scale_factor);
    return;
  }

  SafeInt<std::size_t> elem_count = 1;
  for (int i = 0; i < tp->dims_size(); ++i) {
    const int64_t dim = tp->dims(i);
    ORT_ENFORCE(dim >= 0, "FLOAT initializer has negative dimension: ", dim);
    elem_count *= dim;
  }

  const std::size_t count = static_cast<std::size_t>(elem_count);
  if (count == 0) {
    return;
  }

  if (tp->has_raw_data()) {
    const SafeInt<std::size_t> required_bytes = elem_count * sizeof(float);
    ORT_ENFORCE(tp->raw_data().size() >= static_cast<std::size_t>(required_bytes),
                "FLOAT initializer raw_data size (", tp->raw_data().size(),
                ") is smaller than required by dims (", static_cast<std::size_t>(required_bytes), " bytes)");
    std::string* raw = tp->mutable_raw_data();
    for (std::size_t i = 0; i < count; ++i) {
      float value;
      std::memcpy(&value, raw->data() + i * sizeof(float), sizeof(float));
      value /= scale_factor;
      std::memcpy(raw->data() + i * sizeof(float), &value, sizeof(float));
    }
    return;
  }

  ORT_ENFORCE(tp->float_data_size() >= 0 && static_cast<std::size_t>(tp->float_data_size()) >= count,
              "FLOAT initializer float_data size (", tp->float_data_size(),
              ") is smaller than required by dims (", count, ")");
  for (std::size_t i = 0; i < count; ++i) {
    const int idx = static_cast<int>(i);
    tp->set_float_data(idx, tp->float_data(idx) / scale_factor);
  }
}
}  // namespace openvino_ep
}  // namespace onnxruntime
