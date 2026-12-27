// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "gtest/gtest.h"
#include "core/framework/endian_utils.h"
#include "core/framework/tensorprotoutils.h"
#include "test/providers/provider_test_utils.h"
#include "test/util/include/file_util.h"
#include "core/platform/path_lib.h"

namespace onnxruntime {
namespace test {

template <typename TInput, typename TOutput>
static void RunTest(const std::vector<int64_t>& dims, const std::vector<TInput>& input,
                    const std::vector<TOutput>& output) {
  OpTester test("LabelEncoder", 1, onnxruntime::kMLDomain);

  static const std::vector<std::string> labels = {"Beer", "Wine", "Tequila"};

  test.AddAttribute("classes_strings", labels);

  test.AddAttribute("default_string", "Water");
  test.AddAttribute<int64_t>("default_int64", 99);

  test.AddInput<TInput>("X", dims, input);
  test.AddOutput<TOutput>("Y", dims, output);

  test.Run();
}

TEST(LabelEncoder, StringToInt) {
  std::vector<int64_t> dims{2, 2, 2};

  std::vector<std::string> input{"Beer", "Burger", "Tequila", "Burrito", "Wine", "Cheese", "Tequila", "Floor"};
  std::vector<int64_t> output{0, 99, 2, 99, 1, 99, 2, 99};

  RunTest(dims, input, output);
}

TEST(LabelEncoder, IntToString) {
  std::vector<int64_t> dims{2, 3};

  std::vector<int64_t> input{0, 10, 2, 3, 1, -1};
  std::vector<std::string> output{"Beer", "Water", "Tequila", "Water", "Wine", "Water"};

  RunTest(dims, input, output);
}

TEST(LabelEncoder, StringToIntOpset2) {
  std::vector<std::int64_t> dims{1, 5};

  std::vector<std::string> input{"AA", "BB", "CC", "DD", "AA"};
  std::vector<std::int64_t> output{9, 1, 5566, 4, 9};

  OpTester test("LabelEncoder", 2, onnxruntime::kMLDomain);

  const std::vector<std::string> keys{"AA", "BB", "DD"};
  const std::vector<std::int64_t> values{9, 1, 4};

  test.AddAttribute("keys_strings", keys);
  test.AddAttribute("values_int64s", values);
  test.AddAttribute("default_int64", (std::int64_t)5566);

  test.AddInput<std::string>("X", dims, input);
  test.AddOutput<std::int64_t>("Y", dims, output);

  test.Run();
}

TEST(LabelEncoder, IntToStringOpset2) {
  std::vector<std::int64_t> dims{1, 5};

  std::vector<std::int64_t> input{9, 1, 5566, 4, 9};
  std::vector<std::string> output{"AA", "BB", "CC", "DD", "AA"};

  OpTester test("LabelEncoder", 2, onnxruntime::kMLDomain);

  const std::vector<std::int64_t> keys{9, 1, 4};
  const std::vector<std::string> values{"AA", "BB", "DD"};

  test.AddAttribute("keys_int64s", keys);
  test.AddAttribute("values_strings", values);
  test.AddAttribute<std::string>("default_string", "CC");

  test.AddInput<std::int64_t>("X", dims, input);
  test.AddOutput<std::string>("Y", dims, output);

  test.Run();
}

TEST(LabelEncoder, FloatToStringOpset2) {
  std::vector<std::int64_t> dims{5, 1};

  std::vector<float> input{9.4f, 1.7f, 3.6f, 1.2f, 2.8f};
  std::vector<std::string> output{"AA", "BB", "DD", "CC", "CC"};

  OpTester test("LabelEncoder", 2, onnxruntime::kMLDomain);

  const std::vector<float> keys{9.4f, 1.7f, 3.6f};
  const std::vector<std::string> values{"AA", "BB", "DD"};

  test.AddAttribute("keys_floats", keys);
  test.AddAttribute("values_strings", values);
  test.AddAttribute<std::string>("default_string", "CC");

  test.AddInput<float>("X", dims, input);
  test.AddOutput<std::string>("Y", dims, output);

  test.Run();
}

TEST(LabelEncoder, StringToFloatOpset2) {
  std::vector<std::int64_t> dims{5, 1};

  std::vector<std::string> input{"AA", "BB", "DD", "CC", "CC"};
  std::vector<float> output{9.4f, 1.7f, 3.6f, 55.66f, 55.66f};

  OpTester test("LabelEncoder", 2, onnxruntime::kMLDomain);

  const std::vector<std::string> keys{"AA", "BB", "DD"};
  const std::vector<float> values{9.4f, 1.7f, 3.6f};

  test.AddAttribute("keys_strings", keys);
  test.AddAttribute("values_floats", values);
  test.AddAttribute("default_float", 55.66f);

  test.AddInput<std::string>("X", dims, input);
  test.AddOutput<float>("Y", dims, output);

  test.Run();
}

TEST(LabelEncoder, FloatToInt64Opset2) {
  std::vector<std::int64_t> dims{5};

  std::vector<float> input{9.4f, 1.7f, 3.6f, 55.66f, 55.66f};
  std::vector<std::int64_t> output{1, 9, 3, -8, -8};

  OpTester test("LabelEncoder", 2, onnxruntime::kMLDomain);

  const std::vector<float> keys{9.4f, 1.7f, 3.6f};
  const std::vector<std::int64_t> values{1, 9, 3};

  test.AddAttribute("keys_floats", keys);
  test.AddAttribute("values_int64s", values);
  test.AddAttribute("default_int64", (std::int64_t)-8);

  test.AddInput<float>("X", dims, input);
  test.AddOutput<std::int64_t>("Y", dims, output);

  test.Run();
}

TEST(LabelEncoder, Int64ToFloatOpset2) {
  std::vector<std::int64_t> dims{5};

  std::vector<std::int64_t> input{3, 1, 9, -8, -8};
  std::vector<float> output{3.6f, 9.4f, 1.7f, 55.66f, 55.66f};

  OpTester test("LabelEncoder", 2, onnxruntime::kMLDomain);

  const std::vector<std::int64_t> keys{1, 9, 3};
  const std::vector<float> values{9.4f, 1.7f, 3.6f};

  test.AddAttribute("keys_int64s", keys);
  test.AddAttribute("values_floats", values);
  test.AddAttribute("default_float", 55.66f);

  test.AddInput<std::int64_t>("X", dims, input);
  test.AddOutput<float>("Y", dims, output);

  test.Run();
}

TEST(LabelEncoder, Int64ToInt64Opset2) {
  std::vector<std::int64_t> dims{5};

  std::vector<std::int64_t> input{3, 5, 9, -8, -8};
  std::vector<std::int64_t> output{0, 1, -1, 2, 2};

  OpTester test("LabelEncoder", 2, onnxruntime::kMLDomain);

  const std::vector<std::int64_t> keys{3, 5, -8};
  const std::vector<std::int64_t> values{0, 1, 2};

  test.AddAttribute("keys_int64s", keys);
  test.AddAttribute("values_int64s", values);
  test.AddAttribute("default_int64", (std::int64_t)-1);

  test.AddInput<std::int64_t>("X", dims, input);
  test.AddOutput<std::int64_t>("Y", dims, output);

  test.Run();
}

TEST(LabelEncoder, StringToStringOpset2) {
  std::vector<std::int64_t> dims{1, 5};

  std::vector<std::string> input{"A", "A", "C", "D", "E"};
  std::vector<std::string> output{"X", "X", "Z", "!", "!"};

  OpTester test("LabelEncoder", 2, onnxruntime::kMLDomain);

  const std::vector<std::string> keys{"A", "B", "C"};
  const std::vector<std::string> values{"X", "Y", "Z"};

  test.AddAttribute("keys_strings", keys);
  test.AddAttribute("values_strings", values);
  test.AddAttribute("default_string", "!");

  test.AddInput<std::string>("X", dims, input);
  test.AddOutput<std::string>("Y", dims, output);

  test.Run();
}

TEST(LabelEncoder, FloatToFloatOpset2) {
  std::vector<std::int64_t> dims{1, 4};

  std::vector<float> input{-1.0f, 0.0f, 3.1427f, 7.25f};
  std::vector<float> output{1.0f, 0.0f, 2.718f, NAN};

  OpTester test("LabelEncoder", 2, onnxruntime::kMLDomain);

  const std::vector<float> keys{-1.0f, 0.0f, 7.25f};
  const std::vector<float> values{1.0f, 0.0f, NAN};

  test.AddAttribute("keys_floats", keys);
  test.AddAttribute("values_floats", values);
  test.AddAttribute("default_float", 2.718f);

  test.AddInput<float>("X", dims, input);
  test.AddOutput<float>("Y", dims, output);

  test.Run();
}

TEST(LabelEncoder, Int64toInt64Opset4) {
  std::vector<std::int64_t> dims{1, 5};

  std::vector<int64_t> input{1, 2, 3, 4, 5};
  std::vector<int64_t> output{12, 13, 14, 15, 42};
  std::vector<int64_t> key_data{1, 2, 3, 4};
  std::vector<int64_t> value_data{12, 13, 14, 15};

  OpTester test("LabelEncoder", 4, onnxruntime::kMLDomain);

  test.AddAttribute("keys_int64s", key_data);
  test.AddAttribute("values_int64s", value_data);

  ONNX_NAMESPACE::TensorProto default_proto;
  default_proto.set_name("default_tensor");
  default_proto.set_data_type(ONNX_NAMESPACE::TensorProto_DataType_INT64);
  default_proto.add_dims(1);
  default_proto.add_int64_data(42);
  test.AddAttribute("default_tensor", default_proto);

  test.AddInput<int64_t>("X", dims, input);
  test.AddOutput<int64_t>("Y", dims, output);
  test.Run();
}

TEST(LabelEncoder, DuplicateKeysUseLastValueOpset4) {
  OpTester test("LabelEncoder", 4, onnxruntime::kMLDomain);
  test.AddAttribute("keys_int64s", std::vector<int64_t>{2, 2});
  test.AddAttribute("values_int64s", std::vector<int64_t>{10, 20});
  test.AddInput<int64_t>("X", {1}, {2});
  test.AddOutput<int64_t>("Y", {1}, {20});
  test.Run(OpTester::ExpectResult::kExpectSuccess, "",
           {kCudaExecutionProvider, kCudaNHWCExecutionProvider});
}

TEST(LabelEncoder, StringtoInt16Opset4) {
  std::vector<std::int64_t> dims{1, 5};

  const std::vector<std::string> input{"a", "b", "d", "c", "g"};
  const std::vector<int16_t> output{0, 1, 42, 2, 42};
  const std::vector<std::string> key_data{"a", "b", "c"};
  const std::vector<int16_t> value_data{0, 1, 2};

  OpTester test("LabelEncoder", 4, onnxruntime::kMLDomain);

  test.AddAttribute("keys_strings", key_data);

  ONNX_NAMESPACE::TensorProto values_proto;
  values_proto.set_name("values_tensor");
  values_proto.set_data_type(ONNX_NAMESPACE::TensorProto_DataType_INT16);
  values_proto.add_dims(value_data.size());
  for (const auto value : value_data) {
    values_proto.add_int32_data(value);
  }

  test.AddAttribute("values_tensor", values_proto);

  ONNX_NAMESPACE::TensorProto default_proto;
  default_proto.set_name("default_tensor");
  default_proto.set_data_type(ONNX_NAMESPACE::TensorProto_DataType_INT16);
  default_proto.add_dims(1);
  default_proto.add_int32_data(42);
  test.AddAttribute("default_tensor", default_proto);

  test.AddInput<std::string>("X", dims, input);
  test.AddOutput<int16_t>("Y", dims, output);
  test.Run();
}

TEST(LabelEncoder, Int64toStringOpset4) {
  std::vector<std::int64_t> dims{1, 5};

  std::vector<int64_t> input{1, 2, 3, 4, 5};
  std::vector<std::string> output{"Hello", "world", "_Unused", "onnxruntime", "!"};
  std::vector<int64_t> key_data{1, 2, 4, 5};
  std::vector<std::string> value_data{"Hello", "world", "onnxruntime", "!"};

  OpTester test("LabelEncoder", 4, onnxruntime::kMLDomain);

  ONNX_NAMESPACE::TensorProto keys_proto;
  keys_proto.set_name("keys_tensor");
  keys_proto.set_data_type(ONNX_NAMESPACE::TensorProto_DataType_INT64);
  keys_proto.add_dims(key_data.size());
  for (const auto key : key_data) {
    keys_proto.add_int64_data(key);
  }
  test.AddAttribute("keys_tensor", keys_proto);

  ONNX_NAMESPACE::TensorProto values_proto;
  values_proto.set_name("values_tensor");
  values_proto.set_data_type(ONNX_NAMESPACE::TensorProto_DataType_STRING);
  values_proto.add_dims(value_data.size());
  for (const auto& value : value_data) {
    values_proto.add_string_data(value);
  }
  test.AddAttribute("values_tensor", values_proto);

  ONNX_NAMESPACE::TensorProto default_proto;
  default_proto.set_name("default_tensor");
  default_proto.set_data_type(ONNX_NAMESPACE::TensorProto_DataType_STRING);
  default_proto.add_dims(1);
  default_proto.add_string_data("_Unused");
  test.AddAttribute("default_tensor", default_proto);

  test.AddInput<int64_t>("X", dims, input);
  test.AddOutput<std::string>("Y", dims, output);

  test.Run();
}

TEST(LabelEncoder, StringToFloatOpset4) {
  std::vector<std::int64_t> dims{1, 5};

  std::vector<std::string> input{"Hello", "world", "Random", "onnxruntime", "!"};
  std::vector<float> output{3.14f, 2.0f, -0.0f, 2.718f, 5.0f};
  std::vector<std::string> key_data{"Hello", "world", "onnxruntime", "!"};
  std::vector<float> value_data{3.14f, 2.0f, 2.718f, 5.0f};

  OpTester test("LabelEncoder", 4, onnxruntime::kMLDomain);

  ONNX_NAMESPACE::TensorProto keys_proto;
  keys_proto.set_name("keys_tensor");
  keys_proto.set_data_type(ONNX_NAMESPACE::TensorProto_DataType_STRING);
  keys_proto.add_dims(key_data.size());
  for (const auto& key : key_data) {
    keys_proto.add_string_data(key);
  }
  test.AddAttribute("keys_tensor", keys_proto);

  ONNX_NAMESPACE::TensorProto values_proto;
  values_proto.set_name("values_tensor");
  values_proto.set_data_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT);
  values_proto.add_dims(value_data.size());
  for (const auto& value : value_data) {
    values_proto.add_float_data(value);
  }
  test.AddAttribute("values_tensor", values_proto);

  ONNX_NAMESPACE::TensorProto default_proto;
  default_proto.set_name("default_tensor");
  default_proto.set_data_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT);
  default_proto.add_dims(1);
  default_proto.add_float_data(-0.0f);
  test.AddAttribute("default_tensor", default_proto);
  test.AddInput<std::string>("X", dims, input);
  test.AddOutput<float>("Y", dims, output);

  test.Run();
}

TEST(LabelEncoder, StringToDoubleOpset4) {
  std::vector<std::int64_t> dims{1, 5};

  std::vector<std::string> input{"Hello", "world", "Random", "onnxruntime", "!"};
  std::vector<double> output{0.1, 1.1231e30, -0.0, 2.718, 5.0};
  std::vector<std::string> key_data{"Hello", "world", "onnxruntime", "!"};
  std::vector<double> value_data{0.1, 1.1231e30, 2.718, 5.0};

  OpTester test("LabelEncoder", 4, onnxruntime::kMLDomain);

  ONNX_NAMESPACE::TensorProto keys_proto;
  keys_proto.set_name("keys_tensor");
  keys_proto.set_data_type(ONNX_NAMESPACE::TensorProto_DataType_STRING);
  keys_proto.add_dims(key_data.size());
  for (const auto& key : key_data) {
    keys_proto.add_string_data(key);
  }
  test.AddAttribute("keys_tensor", keys_proto);

  ONNX_NAMESPACE::TensorProto values_proto;
  values_proto.set_name("values_tensor");
  values_proto.set_data_type(ONNX_NAMESPACE::TensorProto_DataType_DOUBLE);
  values_proto.add_dims(value_data.size());
  for (const auto& value : value_data) {
    values_proto.add_double_data(value);
  }
  test.AddAttribute("values_tensor", values_proto);

  ONNX_NAMESPACE::TensorProto default_proto;
  default_proto.set_name("default_tensor");
  default_proto.set_data_type(ONNX_NAMESPACE::TensorProto_DataType_DOUBLE);
  default_proto.add_dims(1);
  default_proto.add_double_data(-0.0);
  test.AddAttribute("default_tensor", default_proto);
  test.AddInput<std::string>("X", dims, input);
  test.AddOutput<double>("Y", dims, output);

  test.Run();
}

TEST(LabelEncoder, TensorBasedAttributesOpset4) {
  std::vector<std::int64_t> dims{1, 5};

  std::vector<int64_t> input{1, 2, 3, 4, 5};
  std::vector<int64_t> output{12, 13, 14, 15, 42};
  std::vector<int64_t> key_data{1, 2, 3, 4};
  std::vector<int64_t> value_data{12, 13, 14, 15};

  OpTester test("LabelEncoder", 4, onnxruntime::kMLDomain);

  ONNX_NAMESPACE::TensorProto keys_proto;
  keys_proto.set_name("keys_tensor");
  keys_proto.set_data_type(ONNX_NAMESPACE::TensorProto_DataType_INT64);
  keys_proto.add_dims(key_data.size());
  for (const auto key : key_data) {
    keys_proto.add_int64_data(key);
  }
  test.AddAttribute("keys_tensor", keys_proto);

  ONNX_NAMESPACE::TensorProto values_proto;
  values_proto.set_name("values_tensor");
  values_proto.set_data_type(ONNX_NAMESPACE::TensorProto_DataType_INT64);
  values_proto.add_dims(value_data.size());
  for (const auto value : value_data) {
    values_proto.add_int64_data(value);
  }
  test.AddAttribute("values_tensor", values_proto);

  ONNX_NAMESPACE::TensorProto default_proto;
  default_proto.set_name("default_tensor");
  default_proto.set_data_type(ONNX_NAMESPACE::TensorProto_DataType_INT64);
  default_proto.add_dims(1);
  default_proto.add_int64_data(42);
  test.AddAttribute("default_tensor", default_proto);

  test.AddInput<int64_t>("X", dims, input);
  test.AddOutput<int64_t>("Y", dims, output);

  test.Run();
}

TEST(LabelEncoder, Int64ToInt64TensorRawDataOpset4) {
  std::vector<std::int64_t> dims{1, 3};

  std::vector<int64_t> input{1, 2, 9};
  std::vector<int64_t> output{12, 13, 42};
  std::vector<int64_t> key_data{1, 2};
  std::vector<int64_t> value_data{12, 13};

  OpTester test("LabelEncoder", 4, onnxruntime::kMLDomain);

  ONNX_NAMESPACE::TensorProto keys_proto;
  keys_proto.set_name("keys_tensor");
  keys_proto.set_data_type(ONNX_NAMESPACE::TensorProto_DataType_INT64);
  keys_proto.add_dims(key_data.size());
  onnxruntime::utils::SetRawDataInTensorProto(keys_proto, key_data.data(),
                                              key_data.size() * sizeof(int64_t));
  test.AddAttribute("keys_tensor", keys_proto);

  ONNX_NAMESPACE::TensorProto values_proto;
  values_proto.set_name("values_tensor");
  values_proto.set_data_type(ONNX_NAMESPACE::TensorProto_DataType_INT64);
  values_proto.add_dims(value_data.size());
  onnxruntime::utils::SetRawDataInTensorProto(values_proto, value_data.data(),
                                              value_data.size() * sizeof(int64_t));
  test.AddAttribute("values_tensor", values_proto);

  ONNX_NAMESPACE::TensorProto default_proto;
  default_proto.set_name("default_tensor");
  default_proto.set_data_type(ONNX_NAMESPACE::TensorProto_DataType_INT64);
  default_proto.add_dims(1);
  default_proto.add_int64_data(42);
  test.AddAttribute("default_tensor", default_proto);

  test.AddInput<int64_t>("X", dims, input);
  test.AddOutput<int64_t>("Y", dims, output);

  test.Run();
}

TEST(LabelEncoder, DuplicateKeysTensorRawDataLastWinsOpset4) {
  std::vector<std::int64_t> dims{1, 3};

  std::vector<int64_t> input{1, 2, 9};
  std::vector<int64_t> output{99, 20, 42};
  std::vector<int64_t> key_data{1, 2, 1};
  std::vector<int64_t> value_data{10, 20, 99};

  OpTester test("LabelEncoder", 4, onnxruntime::kMLDomain);

  ONNX_NAMESPACE::TensorProto keys_proto;
  keys_proto.set_name("keys_tensor");
  keys_proto.set_data_type(ONNX_NAMESPACE::TensorProto_DataType_INT64);
  keys_proto.add_dims(static_cast<int64_t>(key_data.size()));
  onnxruntime::utils::SetRawDataInTensorProto(keys_proto, key_data.data(),
                                              key_data.size() * sizeof(int64_t));
  test.AddAttribute("keys_tensor", keys_proto);

  ONNX_NAMESPACE::TensorProto values_proto;
  values_proto.set_name("values_tensor");
  values_proto.set_data_type(ONNX_NAMESPACE::TensorProto_DataType_INT64);
  values_proto.add_dims(static_cast<int64_t>(value_data.size()));
  onnxruntime::utils::SetRawDataInTensorProto(values_proto, value_data.data(),
                                              value_data.size() * sizeof(int64_t));
  test.AddAttribute("values_tensor", values_proto);

  ONNX_NAMESPACE::TensorProto default_proto;
  default_proto.set_name("default_tensor");
  default_proto.set_data_type(ONNX_NAMESPACE::TensorProto_DataType_INT64);
  default_proto.add_dims(1);
  default_proto.add_int64_data(42);
  test.AddAttribute("default_tensor", default_proto);

  test.AddInput<int64_t>("X", dims, input);
  test.AddOutput<int64_t>("Y", dims, output);

  test.Run(OpTester::ExpectResult::kExpectSuccess, "",
           {kCudaExecutionProvider, kCudaNHWCExecutionProvider});
}

TEST(LabelEncoder, NaNsMappedTogetherOpset4) {
  std::vector<std::int64_t> dims{1, 6};
  std::vector<float> input{3.14f, std::nanf("1"), 2.718f, std::nanf("2"), 5.f, -1.f};
  std::vector<std::string> output{"a", "ONNX", "b", "ONNX", "c", "onnxruntime"};
  std::vector<float> key_data{3.14f, 2.718f, 5.0f, std::nanf("3")};
  std::vector<std::string> value_data{"a", "b", "c", "ONNX"};

  OpTester test("LabelEncoder", 4, onnxruntime::kMLDomain);

  test.AddAttribute("keys_floats", key_data);
  test.AddAttribute("values_strings", value_data);

  ONNX_NAMESPACE::TensorProto default_proto;
  default_proto.set_name("default_tensor");
  default_proto.set_data_type(ONNX_NAMESPACE::TensorProto_DataType_STRING);
  default_proto.add_dims(1);
  default_proto.add_string_data("onnxruntime");
  test.AddAttribute("default_tensor", default_proto);

  test.AddInput<float>("X", dims, input);
  test.AddOutput<std::string>("Y", dims, output);

  test.Run();
}

TEST(LabelEncoder, DoubleNaNsMappedTogetherOpset4) {
  std::vector<std::int64_t> dims{1, 6};
  std::vector<double> input{3.14, std::nan("1"), 2.718, std::nan("2"), 5.0, -1};
  std::vector<std::string> output{"a", "ONNX", "b", "ONNX", "c", "onnxruntime"};
  std::vector<double> key_data{3.14, 2.718, 5.0, std::nan("3")};
  std::vector<std::string> value_data{"a", "b", "c", "ONNX"};

  OpTester test("LabelEncoder", 4, onnxruntime::kMLDomain);

  ONNX_NAMESPACE::TensorProto keys_proto;
  keys_proto.set_name("keys_tensor");
  keys_proto.set_data_type(ONNX_NAMESPACE::TensorProto_DataType_DOUBLE);
  keys_proto.add_dims(key_data.size());
  for (const auto key : key_data) {
    keys_proto.add_double_data(key);
  }
  test.AddAttribute("keys_tensor", keys_proto);

  test.AddAttribute("values_strings", value_data);

  ONNX_NAMESPACE::TensorProto default_proto;
  default_proto.set_name("default_tensor");
  default_proto.set_data_type(ONNX_NAMESPACE::TensorProto_DataType_STRING);
  default_proto.add_dims(1);
  default_proto.add_string_data("onnxruntime");
  test.AddAttribute("default_tensor", default_proto);

  test.AddInput<double>("X", dims, input);
  test.AddOutput<std::string>("Y", dims, output);

  test.Run();
}

// Tests for numeric-to-numeric NaN key handling.
// These test cases exercise the CUDA binary search NaN handling path when
// the CUDA EP is available. OpTester::Run() runs on all registered EPs.
TEST(LabelEncoder, FloatNaNKeyToInt64Opset4) {
  std::vector<std::int64_t> dims{1, 6};
  std::vector<float> input{3.14f, std::nanf("1"), 2.718f, std::nanf("2"), 5.f, -1.f};
  std::vector<int64_t> output{10, 40, 20, 40, 30, -1};
  std::vector<float> key_data{3.14f, 2.718f, 5.0f, std::nanf("3")};
  std::vector<int64_t> value_data{10, 20, 30, 40};

  OpTester test("LabelEncoder", 4, onnxruntime::kMLDomain);

  test.AddAttribute("keys_floats", key_data);
  test.AddAttribute("values_int64s", value_data);

  ONNX_NAMESPACE::TensorProto default_proto;
  default_proto.set_name("default_tensor");
  default_proto.set_data_type(ONNX_NAMESPACE::TensorProto_DataType_INT64);
  default_proto.add_dims(1);
  default_proto.add_int64_data(-1);
  test.AddAttribute("default_tensor", default_proto);

  test.AddInput<float>("X", dims, input);
  test.AddOutput<int64_t>("Y", dims, output);

  test.Run();
}

TEST(LabelEncoder, FloatNaNKeyToFloatOpset4) {
  std::vector<std::int64_t> dims{1, 5};
  std::vector<float> input{1.0f, std::nanf("1"), 2.0f, std::nanf("2"), 99.0f};
  std::vector<float> output{10.0f, 30.0f, 20.0f, 30.0f, -1.0f};
  std::vector<float> key_data{1.0f, 2.0f, std::nanf("3")};
  std::vector<float> value_data{10.0f, 20.0f, 30.0f};

  OpTester test("LabelEncoder", 4, onnxruntime::kMLDomain);

  test.AddAttribute("keys_floats", key_data);
  test.AddAttribute("values_floats", value_data);

  ONNX_NAMESPACE::TensorProto default_proto;
  default_proto.set_name("default_tensor");
  default_proto.set_data_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT);
  default_proto.add_dims(1);
  default_proto.add_float_data(-1.0f);
  test.AddAttribute("default_tensor", default_proto);

  test.AddInput<float>("X", dims, input);
  test.AddOutput<float>("Y", dims, output);

  test.Run();
}

TEST(LabelEncoder, DoubleNaNKeyToInt64Opset4) {
  std::vector<std::int64_t> dims{1, 5};
  std::vector<double> input{3.14, std::nan("1"), 2.718, std::nan("2"), -1.0};
  std::vector<int64_t> output{10, 30, 20, 30, -1};
  std::vector<double> key_data{3.14, 2.718, std::nan("3")};
  std::vector<int64_t> value_data{10, 20, 30};

  OpTester test("LabelEncoder", 4, onnxruntime::kMLDomain);

  ONNX_NAMESPACE::TensorProto keys_proto;
  keys_proto.set_name("keys_tensor");
  keys_proto.set_data_type(ONNX_NAMESPACE::TensorProto_DataType_DOUBLE);
  keys_proto.add_dims(key_data.size());
  for (const auto key : key_data) {
    keys_proto.add_double_data(key);
  }
  test.AddAttribute("keys_tensor", keys_proto);

  test.AddAttribute("values_int64s", value_data);

  ONNX_NAMESPACE::TensorProto default_proto;
  default_proto.set_name("default_tensor");
  default_proto.set_data_type(ONNX_NAMESPACE::TensorProto_DataType_INT64);
  default_proto.add_dims(1);
  default_proto.add_int64_data(-1);
  test.AddAttribute("default_tensor", default_proto);

  test.AddInput<double>("X", dims, input);
  test.AddOutput<int64_t>("Y", dims, output);

  test.Run();
}

TEST(LabelEncoder, Int64ToDoubleOpset4) {
  std::vector<std::int64_t> dims{1, 5};
  std::vector<int64_t> input{1, 2, 3, 4, 5};
  std::vector<double> output{1.1, 2.2, 3.3, 4.4, -1.0};
  std::vector<int64_t> key_data{1, 2, 3, 4};
  std::vector<double> value_data{1.1, 2.2, 3.3, 4.4};

  OpTester test("LabelEncoder", 4, onnxruntime::kMLDomain);

  test.AddAttribute("keys_int64s", key_data);

  ONNX_NAMESPACE::TensorProto values_proto;
  values_proto.set_name("values_tensor");
  values_proto.set_data_type(ONNX_NAMESPACE::TensorProto_DataType_DOUBLE);
  values_proto.add_dims(value_data.size());
  for (const auto value : value_data) {
    values_proto.add_double_data(value);
  }
  test.AddAttribute("values_tensor", values_proto);

  ONNX_NAMESPACE::TensorProto default_proto;
  default_proto.set_name("default_tensor");
  default_proto.set_data_type(ONNX_NAMESPACE::TensorProto_DataType_DOUBLE);
  default_proto.add_dims(1);
  default_proto.add_double_data(-1.0);
  test.AddAttribute("default_tensor", default_proto);

  test.AddInput<int64_t>("X", dims, input);
  test.AddOutput<double>("Y", dims, output);

  test.Run();
}

TEST(LabelEncoder, DoubleToDoubleOpset4) {
  std::vector<std::int64_t> dims{1, 4};
  std::vector<double> input{1.5, 2.5, 3.5, 99.0};
  std::vector<double> output{10.0, 20.0, 30.0, -1.0};
  std::vector<double> key_data{1.5, 2.5, 3.5};
  std::vector<double> value_data{10.0, 20.0, 30.0};

  OpTester test("LabelEncoder", 4, onnxruntime::kMLDomain);

  ONNX_NAMESPACE::TensorProto keys_proto;
  keys_proto.set_name("keys_tensor");
  keys_proto.set_data_type(ONNX_NAMESPACE::TensorProto_DataType_DOUBLE);
  keys_proto.add_dims(key_data.size());
  for (const auto key : key_data) {
    keys_proto.add_double_data(key);
  }
  test.AddAttribute("keys_tensor", keys_proto);

  ONNX_NAMESPACE::TensorProto values_proto;
  values_proto.set_name("values_tensor");
  values_proto.set_data_type(ONNX_NAMESPACE::TensorProto_DataType_DOUBLE);
  values_proto.add_dims(value_data.size());
  for (const auto value : value_data) {
    values_proto.add_double_data(value);
  }
  test.AddAttribute("values_tensor", values_proto);

  ONNX_NAMESPACE::TensorProto default_proto;
  default_proto.set_name("default_tensor");
  default_proto.set_data_type(ONNX_NAMESPACE::TensorProto_DataType_DOUBLE);
  default_proto.add_dims(1);
  default_proto.add_double_data(-1.0);
  test.AddAttribute("default_tensor", default_proto);

  test.AddInput<double>("X", dims, input);
  test.AddOutput<double>("Y", dims, output);

  test.Run();
}

// Test empty input tensor (zero elements) to exercise the early-return path.
TEST(LabelEncoder, EmptyInputOpset2) {
  std::vector<std::int64_t> dims{0};

  std::vector<float> input{};
  std::vector<int64_t> output{};

  OpTester test("LabelEncoder", 2, onnxruntime::kMLDomain);

  const std::vector<float> keys{1.0f, 2.0f};
  const std::vector<int64_t> values{10, 20};

  test.AddAttribute("keys_floats", keys);
  test.AddAttribute("values_int64s", values);
  test.AddAttribute("default_int64", static_cast<int64_t>(-1));

  test.AddInput<float>("X", dims, input);
  test.AddOutput<int64_t>("Y", dims, output);

  test.Run();
}

TEST(LabelEncoder, EmptyInputOpset4) {
  std::vector<std::int64_t> dims{1, 0};

  std::vector<float> input{};
  std::vector<float> output{};

  OpTester test("LabelEncoder", 4, onnxruntime::kMLDomain);

  test.AddAttribute("keys_floats", std::vector<float>{1.0f, 2.0f});
  test.AddAttribute("values_floats", std::vector<float>{10.0f, 20.0f});

  ONNX_NAMESPACE::TensorProto default_proto;
  default_proto.set_name("default_tensor");
  default_proto.set_data_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT);
  default_proto.add_dims(1);
  default_proto.add_float_data(-1.0f);
  test.AddAttribute("default_tensor", default_proto);

  test.AddInput<float>("X", dims, input);
  test.AddOutput<float>("Y", dims, output);

  test.Run();
}

// External data in tensor attributes: file-based external data is validated and inlined
// during session initialization. In-memory references are rejected by the ONNX checker
// during Graph::Resolve() (it validates that external data locations are regular files).
// In no-exceptions builds, the ONNX checker's fail_check calls abort() so these tests cannot run.
#if !defined(ORT_NO_EXCEPTIONS)

// RAII helper that creates a unique dummy binary file and removes it on destruction.
static std::pair<std::string, ScopedFileDeleter> CreateExternalDataFile(const void* data, size_t num_bytes) {
  PathString filename(ORT_TSTR("ext_data_XXXXXX"));
  FILE* fp = nullptr;
  CreateTestFile(fp, filename);
  ScopedFileDeleter deleter(filename);  // ensure cleanup even if fwrite/fclose throws
  size_t written = fwrite(data, 1, num_bytes, fp);
  ORT_ENFORCE(written == num_bytes, "Failed to write external data file");
  ORT_ENFORCE(fclose(fp) == 0, "Failed to close external data file");
  return {ToUTF8String(filename), std::move(deleter)};
}

// Helper: create a TensorProto that references external data in the given file.
static ONNX_NAMESPACE::TensorProto MakeExternalInt64TensorProto(const std::string& name,
                                                                const std::string& filename,
                                                                int64_t num_elements) {
  ONNX_NAMESPACE::TensorProto proto;
  proto.set_name(name);
  proto.set_data_type(ONNX_NAMESPACE::TensorProto_DataType_INT64);
  proto.add_dims(num_elements);
  proto.set_data_location(ONNX_NAMESPACE::TensorProto_DataLocation_EXTERNAL);
  auto* loc = proto.add_external_data();
  loc->set_key("location");
  loc->set_value(filename);
  auto* offset = proto.add_external_data();
  offset->set_key("offset");
  offset->set_value("0");
  auto* length = proto.add_external_data();
  length->set_key("length");
  length->set_value(std::to_string(num_elements * static_cast<int64_t>(sizeof(int64_t))));
  return proto;
}

// Helper: create a TensorProto with in-memory external data reference (should be rejected).
static ONNX_NAMESPACE::TensorProto MakeInMemoryExternalTensorProto(const std::string& name,
                                                                   int64_t num_elements) {
  ONNX_NAMESPACE::TensorProto proto;
  proto.set_name(name);
  proto.set_data_type(ONNX_NAMESPACE::TensorProto_DataType_INT64);
  proto.add_dims(num_elements);
  proto.set_data_location(ONNX_NAMESPACE::TensorProto_DataLocation_EXTERNAL);
  auto* loc = proto.add_external_data();
  loc->set_key("location");
  loc->set_value(ToUTF8String(onnxruntime::utils::kTensorProtoNativeEndianMemoryAddressTag));
  auto* offset = proto.add_external_data();
  offset->set_key("offset");
  offset->set_value("12345678");
  auto* length = proto.add_external_data();
  length->set_key("length");
  length->set_value(std::to_string(num_elements * static_cast<int64_t>(sizeof(int64_t))));
  return proto;
}

// Valid external data in tensor attributes should be loaded and inlined during session initialization.
TEST(LabelEncoder, ExternalDataInKeysTensorOpset4) {
  std::vector<int64_t> key_data{1, 2};

  // external data has to be little endian, even on big endian systems.
  // byteswap it if needed.
  if constexpr (onnxruntime::endian::native == onnxruntime::endian::big) {
    onnxruntime::utils::SwapByteOrderInplace(sizeof(int64_t), gsl::make_span(reinterpret_cast<std::byte*>(key_data.data()), key_data.size() * sizeof(int64_t)));
  }

  auto [ext_path, ext_deleter] = CreateExternalDataFile(key_data.data(), key_data.size() * sizeof(int64_t));

  OpTester test("LabelEncoder", 4, onnxruntime::kMLDomain);
  test.AddAttribute("keys_tensor", MakeExternalInt64TensorProto("keys_tensor", ext_path, 2));

  ONNX_NAMESPACE::TensorProto values_proto;
  values_proto.set_name("values_tensor");
  values_proto.set_data_type(ONNX_NAMESPACE::TensorProto_DataType_INT64);
  values_proto.add_dims(2);
  values_proto.add_int64_data(10);
  values_proto.add_int64_data(20);
  test.AddAttribute("values_tensor", values_proto);

  ONNX_NAMESPACE::TensorProto default_proto;
  default_proto.set_name("default_tensor");
  default_proto.set_data_type(ONNX_NAMESPACE::TensorProto_DataType_INT64);
  default_proto.add_dims(1);
  default_proto.add_int64_data(42);
  test.AddAttribute("default_tensor", default_proto);

  test.AddInput<int64_t>("X", {1, 3}, {1, 2, 99});
  test.AddOutput<int64_t>("Y", {1, 3}, {10, 20, 42});

  test.Run();
}

// In-memory external data references in node attributes are rejected during initialization.
TEST(LabelEncoder, RejectsInMemoryExternalDataInKeysTensorOpset4) {
  OpTester test("LabelEncoder", 4, onnxruntime::kMLDomain);
  test.AddAttribute("keys_tensor", MakeInMemoryExternalTensorProto("keys_tensor", 2));

  ONNX_NAMESPACE::TensorProto values_proto;
  values_proto.set_name("values_tensor");
  values_proto.set_data_type(ONNX_NAMESPACE::TensorProto_DataType_INT64);
  values_proto.add_dims(2);
  values_proto.add_int64_data(10);
  values_proto.add_int64_data(20);
  test.AddAttribute("values_tensor", values_proto);

  ONNX_NAMESPACE::TensorProto default_proto;
  default_proto.set_name("default_tensor");
  default_proto.set_data_type(ONNX_NAMESPACE::TensorProto_DataType_INT64);
  default_proto.add_dims(1);
  default_proto.add_int64_data(0);
  test.AddAttribute("default_tensor", default_proto);

  test.AddInput<int64_t>("X", {1, 2}, {1, 2});
  test.AddOutput<int64_t>("Y", {1, 2}, {10, 20});

  // Error originates from the ONNX checker (checker::check_node) during Graph::Resolve().
  // There is no way to disable this check.
  test.Run(OpTester::ExpectResult::kExpectFailure, "is not regular file");
}

#endif  // !defined(ORT_NO_EXCEPTIONS)

// Duplicate keys: insert_or_assign() keeps the last occurrence on CPU.
TEST(LabelEncoder, DuplicateKeysLastWinsOpset4) {
  std::vector<std::int64_t> dims{1, 3};

  std::vector<int64_t> input{1, 2, 3};
  // key 1 maps to 99 (last), not 10 (first duplicate)
  std::vector<int64_t> output{99, 20, 42};
  std::vector<int64_t> key_data{1, 2, 1};  // duplicate key 1
  std::vector<int64_t> value_data{10, 20, 99};

  OpTester test("LabelEncoder", 4, onnxruntime::kMLDomain);

  test.AddAttribute("keys_int64s", key_data);
  test.AddAttribute("values_int64s", value_data);

  ONNX_NAMESPACE::TensorProto default_proto;
  default_proto.set_name("default_tensor");
  default_proto.set_data_type(ONNX_NAMESPACE::TensorProto_DataType_INT64);
  default_proto.add_dims(1);
  default_proto.add_int64_data(42);
  test.AddAttribute("default_tensor", default_proto);

  test.AddInput<int64_t>("X", dims, input);
  test.AddOutput<int64_t>("Y", dims, output);

  test.Run(OpTester::ExpectResult::kExpectSuccess, "",
           {kCudaExecutionProvider, kCudaNHWCExecutionProvider});
}

// Singleton 1D default_tensor (dims=[1]) — the ONNX spec requires this shape
TEST(LabelEncoder, SingletonDefaultTensorOpset4) {
  std::vector<std::int64_t> dims{1, 3};

  std::vector<int64_t> input{1, 2, 99};
  std::vector<int64_t> output{10, 20, -7};

  OpTester test("LabelEncoder", 4, onnxruntime::kMLDomain);

  test.AddAttribute("keys_int64s", std::vector<int64_t>{1, 2});
  test.AddAttribute("values_int64s", std::vector<int64_t>{10, 20});

  // 1D singleton default_tensor with dims=[1]
  ONNX_NAMESPACE::TensorProto default_proto;
  default_proto.set_name("default_tensor");
  default_proto.set_data_type(ONNX_NAMESPACE::TensorProto_DataType_INT64);
  default_proto.add_dims(1);
  default_proto.add_int64_data(-7);
  test.AddAttribute("default_tensor", default_proto);

  test.AddInput<int64_t>("X", dims, input);
  test.AddOutput<int64_t>("Y", dims, output);

  test.Run();
}

}  // namespace test
}  // namespace onnxruntime
