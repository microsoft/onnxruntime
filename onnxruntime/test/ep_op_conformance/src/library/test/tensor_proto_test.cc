// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "library/tensor_proto.h"

#include <gtest/gtest.h>

#include <cstring>
#include <string>
#include <vector>

#include "library/onnx_proto.h"

namespace ort_ep_op_conformance {
namespace {

onnx::TensorProto FloatTensor(std::vector<float> values) {
  onnx::TensorProto proto;
  proto.set_name("X");
  proto.set_data_type(onnx::TensorProto::FLOAT);
  proto.add_dims(static_cast<int64_t>(values.size()));
  for (const auto value : values) {
    proto.add_float_data(value);
  }
  return proto;
}

std::string RawBytes(const std::vector<float>& values) {
  std::string bytes(values.size() * sizeof(float), '\0');
  std::memcpy(bytes.data(), values.data(), bytes.size());
  return bytes;
}

TEST(TensorProtoTest, ReadsFloatAndRawData) {
  auto tensor = ReadTensor(FloatTensor({1, 2}));
  ASSERT_TRUE(tensor.IsOK()) << tensor.GetStatus().Message();
  EXPECT_EQ(tensor.Value().name, "X");
  EXPECT_EQ(tensor.Value().shape, (std::vector<int64_t>{2}));
  EXPECT_EQ(tensor.Value().values, (std::vector<float>{1, 2}));

  auto raw = FloatTensor({});
  raw.set_dims(0, 2);
  raw.set_raw_data(RawBytes({3, 4}));
  tensor = ReadTensor(raw);
  ASSERT_TRUE(tensor.IsOK()) << tensor.GetStatus().Message();
  EXPECT_EQ(tensor.Value().values, (std::vector<float>{3, 4}));
}

TEST(TensorProtoTest, RejectsInvalidPayloads) {
  const auto error = [](const onnx::TensorProto& proto) { return ReadTensor(proto).GetStatus().Message(); };
  const std::string unsupported = "EP op conformance requires named, inline, dense float32 TensorProto";

  auto proto = FloatTensor({1, 2});
  proto.set_data_type(onnx::TensorProto::INT64);
  EXPECT_EQ(error(proto), unsupported);

  proto = FloatTensor({1, 2});
  proto.add_int32_data(6);
  EXPECT_EQ(error(proto), unsupported);

  proto = FloatTensor({1, 2});
  proto.clear_name();
  EXPECT_EQ(error(proto), unsupported);
  EXPECT_TRUE(ReadTensor(proto, false).IsOK()) << "attribute tensors need no name";

  proto = FloatTensor({1, 2});
  proto.add_float_data(3);
  EXPECT_EQ(error(proto), "Invalid tensor element count");

  proto = FloatTensor({});
  proto.set_dims(0, 2);
  proto.set_raw_data(RawBytes({1}));
  EXPECT_EQ(error(proto), "Invalid raw tensor data size");

  proto.set_raw_data(RawBytes({1, 2}));
  proto.add_float_data(1);
  EXPECT_EQ(error(proto), "Invalid raw tensor data size") << "raw and float data are mutually exclusive";

  proto = FloatTensor({1});
  proto.set_dims(0, -1);
  EXPECT_EQ(error(proto), "Invalid tensor shape");

  // ORT fails on a partial product that overflows int64_t, even when a later dimension is zero.
  proto = FloatTensor({});
  proto.set_dims(0, int64_t{1} << 32);
  proto.add_dims(int64_t{1} << 31);
  proto.add_dims(0);
  EXPECT_EQ(error(proto), "Invalid tensor shape");
}

}  // namespace
}  // namespace ort_ep_op_conformance
