// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <limits>

#include "gtest/gtest.h"
#include "core/framework/to_tensor_proto_element_type.h"
#include "core/session/onnxruntime_session_options_config_keys.h"
#include "test/providers/provider_test_utils.h"
#include "test/common/tensor_op_test_utils.h"
#include "test/util/include/asserts.h"
#include "test/util/include/default_providers.h"

#if defined(USE_WEBGPU)
#include "core/providers/webgpu/webgpu_provider_options.h"
#endif

namespace onnxruntime {
namespace test {

namespace {

template <class T>
using ShapeAndData = std::pair<const std::vector<int64_t>, const std::vector<T>>;

using ShapeAndFloatData = ShapeAndData<float>;
using ShapeAndStringData = ShapeAndData<std::string>;
using ExpectResult = OpTester::ExpectResult;

template <typename T>
void RunTest(int64_t axis, const std::vector<int64_t>& split_sizes, const ShapeAndData<T>& input,
             const std::vector<ShapeAndData<T>>& outputs,
             const std::unordered_set<std::string>& excluded_providers,
             bool expect_failure = false, bool split_as_input = false, int64_t num_outputs = -1,
             bool is_initializer = true, const std::string& err_msg = {}, bool skip_split_if_empty = true) {
  int opset_version = num_outputs > -1 ? 18 : split_as_input ? 13
                                                             : 7;

  OpTester test("Split", opset_version, onnxruntime::kOnnxDomain);

  constexpr bool is_bool_data = std::is_same_v<T, bool>;
  [[maybe_unused]] auto bool_vector_to_array = [](const std::vector<bool>& v) -> std::unique_ptr<bool[]> {
    auto a = std::make_unique<bool[]>(v.size());
    std::copy(v.begin(), v.end(), a.get());
    return a;
  };

  test.AddAttribute("axis", axis);
  if (num_outputs != -1) {
    test.AddAttribute("num_outputs", num_outputs);
  }

  if constexpr (is_bool_data) {
    auto input_array = bool_vector_to_array(input.second);
    test.AddInput<T>("input", input.first, input_array.get(), input.second.size());
  } else {
    test.AddInput<T>("input", input.first, input.second);
  }

  if (!split_sizes.empty()) {
    if (split_as_input) {
      test.AddInput<int64_t>("split", {static_cast<int64_t>(split_sizes.size())}, split_sizes, is_initializer);
    } else {
      test.AddAttribute("split", split_sizes);
    }
  } else if (!skip_split_if_empty) {
    test.AddOptionalInputEdge<int64_t>();
  }

  int i = 0;
  for (auto& output : outputs) {
    auto& shape = output.first;
    auto& data = output.second;
    const auto output_name = MakeString("output", i++);

    if constexpr (is_bool_data) {
      auto data_array = bool_vector_to_array(data);
      test.AddOutput<T>(output_name.c_str(), shape, data_array.get(), data.size());
    } else {
      test.AddOutput<T>(output_name.c_str(), shape, data);
    }
  }

  test.Run(expect_failure ? ExpectResult::kExpectFailure : ExpectResult::kExpectSuccess, err_msg, excluded_providers);
}

template <typename>
[[maybe_unused]] constexpr bool dependent_false_v = false;

template <typename T>
constexpr T ValueFromIdx(size_t idx) {
  if constexpr (std::is_same_v<T, std::string>) {
    const char c = gsl::narrow_cast<char>('a' + idx);
    return std::string(1, c);
  } else if constexpr (std::is_same_v<T, bool>) {
    return (idx & 1) == 1;
  } else if constexpr (std::is_integral_v<T> || std::is_floating_point_v<T>) {
    return gsl::narrow_cast<T>(idx);
  } else if constexpr (std::is_same_v<T, MLFloat16> || std::is_same_v<T, BFloat16>) {
    return T{static_cast<float>(idx)};
  } else {
    static_assert(dependent_false_v<T>, "unsupported type");
  }
}

template <typename T>
void SplitTestAxis0EqualSplit() {
  SCOPED_TRACE(onnxruntime::MakeString("data type: ", utils::ToTensorProtoElementType<T>()));

  constexpr int64_t axis = 0;
  std::vector<ShapeAndData<T>> outputs;

  const auto V = ValueFromIdx<T>;

  // input shape and data
  ShapeAndData<T> input = {{4, 2},  // shape
                           {V(1), V(2),
                            V(3), V(4),
                            V(5), V(6),
                            V(7), V(8)}};

  outputs.push_back({{2, 2},
                     {V(1), V(2),
                      V(3), V(4)}});

  outputs.push_back({{2, 2},
                     {V(5), V(6),
                      V(7), V(8)}});

  // BFloat16 added in opset 13
  if constexpr (!std::is_same_v<T, BFloat16>) {
    RunTest<T>(axis, {}, input, outputs,
               // TensorRT parser: Assertion failed: axis != BATCH_DIM
               {kTensorrtExecutionProvider},  // is_tensorrt_supported
               false,                         // expect_failure
               false /*split_as_input*/);
  }

  RunTest<T>(axis, {}, input, outputs,
             // TensorRT parser: Assertion failed: axis != BATCH_DIM
             {kTensorrtExecutionProvider},  // is_tensorrt_supported
             false,                         // expect_failure
             true /*split_as_input*/);
}

}  // namespace

TEST(SplitOperatorTest, Axis0EqualSplit) {
  SplitTestAxis0EqualSplit<float>();
  SplitTestAxis0EqualSplit<double>();
  SplitTestAxis0EqualSplit<MLFloat16>();
  SplitTestAxis0EqualSplit<BFloat16>();
  SplitTestAxis0EqualSplit<int8_t>();
  SplitTestAxis0EqualSplit<int16_t>();
  SplitTestAxis0EqualSplit<int32_t>();
  SplitTestAxis0EqualSplit<int64_t>();
  SplitTestAxis0EqualSplit<uint8_t>();
  SplitTestAxis0EqualSplit<uint16_t>();
  SplitTestAxis0EqualSplit<uint32_t>();
  SplitTestAxis0EqualSplit<uint64_t>();
  SplitTestAxis0EqualSplit<bool>();
  SplitTestAxis0EqualSplit<std::string>();
}

#ifdef USE_CUDA
TEST(SplitOperatorTest, EqualSized33OutputsCuda) {
  constexpr int kOutputCount = 33;
  OpTester test("Split", 13);
  test.AddAttribute("axis", int64_t{0});

  std::vector<float> input;
  std::vector<int64_t> split_sizes(kOutputCount, 1);
  input.reserve(kOutputCount);
  for (int i = 0; i < kOutputCount; ++i) {
    input.push_back(static_cast<float>(i));
  }
  test.AddInput<float>("input", {kOutputCount}, input);
  test.AddInput<int64_t>("split", {kOutputCount}, split_sizes);
  for (int i = 0; i < kOutputCount; ++i) {
    const auto output_name = MakeString("output", i);
    test.AddOutput<float>(output_name.c_str(), {1}, {input[i]});
  }
  test.ConfigEp(DefaultCudaExecutionProvider()).RunWithConfig();
}
#endif

// Splits a {2, axis_dim, inner} input into unequal and empty outputs along the middle axis.
// With enough outputs, the WebGPU kernel spreads them over several programs, each of which must keep its
// group's offset into the input.
static void RunManyUnequalOutputsTest(int64_t inner, std::unique_ptr<IExecutionProvider> provider = nullptr,
                                      int64_t output_count = 40) {
  constexpr int64_t kOuter = 2;
  const std::vector<int64_t> pattern{1, 2, 0, 3};

  std::vector<int64_t> split_sizes;
  std::vector<int64_t> split_starts;
  int64_t axis_dim = 0;
  for (int64_t i = 0; i < output_count; ++i) {
    split_starts.push_back(axis_dim);
    split_sizes.push_back(pattern[i % pattern.size()]);
    axis_dim += split_sizes.back();
  }

  std::vector<float> input(kOuter * axis_dim * inner);
  for (size_t i = 0; i < input.size(); ++i) {
    input[i] = static_cast<float>(i);
  }

  OpTester test("Split", 13);
  test.AddAttribute("axis", int64_t{1});
  test.AddInput<float>("input", {kOuter, axis_dim, inner}, input);
  test.AddInput<int64_t>("split", {output_count}, split_sizes, true);
  for (int64_t i = 0; i < output_count; ++i) {
    std::vector<float> expected;
    for (int64_t o = 0; o < kOuter; ++o) {
      const auto begin = input.begin() + (o * axis_dim + split_starts[i]) * inner;
      expected.insert(expected.end(), begin, begin + split_sizes[i] * inner);
    }
    test.AddOutput<float>(MakeString("output", i).c_str(), {kOuter, split_sizes[i], inner}, expected);
  }
  if (provider) {
    SessionOptions so;
    ASSERT_STATUS_OK(so.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
    test.Config(so).ConfigEp(std::move(provider)).RunWithConfig();
  } else {
    test.Run(OpTester::ExpectResult::kExpectSuccess, "",
             {kTensorrtExecutionProvider, kQnnExecutionProvider, kCoreMLExecutionProvider, kDmlExecutionProvider});
  }
}

TEST(SplitOperatorTest, Axis1ManyUnequalOutputs) {
  RunManyUnequalOutputsTest(3);
}

#if defined(USE_WEBGPU)
// 30 non-empty outputs against a limit of 8 storage buffers per stage: 5 programs of 7 outputs or fewer,
// whatever the adapter's own limit.
TEST(SplitOperatorTest, WebGpuManyOutputsLowBindingLimit) {
  ConfigOptions config_options;
  ASSERT_STATUS_OK(config_options.AddConfigEntry(webgpu::options::kMaxStorageBuffersPerShaderStage, "8"));
  auto provider = WebGpuExecutionProviderWithOptions(config_options);
  if (!provider) {
    GTEST_SKIP() << "WebGPU EP is not available.";
  }
  RunManyUnequalOutputsTest(3, std::move(provider));
}

// A 3840-byte input bound as 4 segments of 1024 bytes takes 4 of the 8 bindings, which leaves room for 4
// outputs per program.
TEST(SplitOperatorTest, WebGpuManyOutputsSegmentedInput) {
  ConfigOptions config_options;
  ASSERT_STATUS_OK(config_options.AddConfigEntry(webgpu::options::kMaxStorageBuffersPerShaderStage, "8"));
  WebGpuExecutionProviderTestOptions test_options{};
  test_options.max_storage_buffer_binding_size = 1024;
  auto provider = WebGpuExecutionProviderWithTestOptions(config_options, test_options);
  if (!provider) {
    GTEST_SKIP() << "Artificial storage limits require the native test factory.";
  }
  // Retain the context across sessions. With 39 logical outputs, 29 are non-empty,
  // so the last group has one binding and segment_sizes is a scalar.
  for (int64_t inner : {8, 7, 8, 7}) {
    SCOPED_TRACE(inner);
    RunManyUnequalOutputsTest(inner, WebGpuExecutionProviderWithTestOptions(config_options, test_options),
                              inner == 8 ? 40 : 39);
  }
}
#endif

TEST(SplitOperatorTest, Axis0UnequalSplitFloat) {
  constexpr int64_t axis = 0;
  std::vector<ShapeAndFloatData> outputs;

  // input shape and data
  ShapeAndFloatData input = {{4, 2},  // shape
                             {1.f, 2.f,
                              3.f, 4.f,
                              5.f, 6.f,
                              7.f, 8.f}};

  std::vector<int64_t> splits{1, 3};

  outputs.push_back({{1, 2}, {1.f, 2.f}});

  outputs.push_back({{3, 2},
                     {3.f, 4.f,
                      5.f, 6.f,
                      7.f, 8.f}});

  // TensorRT parser: Assertion failed: axis != BATCH_DIM
  RunTest<float>(axis, splits, input, outputs, {kTensorrtExecutionProvider});
  // CoreML EP, etc. requires split to be an input. Same applies to below sets of tests.
  RunTest<float>(axis, splits, input, outputs, {kTensorrtExecutionProvider}, false, true);
}

TEST(SplitOperatorTest, Axis0UnequalSplitString) {
  constexpr int64_t axis = 0;
  std::vector<ShapeAndStringData> outputs;

  // input shape and data
  ShapeAndStringData input = {{4, 2},  // shape
                              {"a", "b",
                               "c", "d",
                               "e", "f",
                               "g", "h"}};

  std::vector<int64_t> splits{1, 3};

  outputs.push_back({{1, 2}, {"a", "b"}});

  outputs.push_back({{3, 2},
                     {"c", "d",
                      "e", "f",
                      "g", "h"}});
  // TensorRT parser: Assertion failed: axis != BATCH_DIM
  RunTest<std::string>(axis, splits, input, outputs, {kTensorrtExecutionProvider}, false, true);
  RunTest<std::string>(axis, splits, input, outputs, {kTensorrtExecutionProvider});
}

TEST(SplitOperatorTest, Axis1EqualSplitFloat) {
  constexpr int64_t axis = 1;
  std::vector<ShapeAndFloatData> outputs;

  // input shape and data
  ShapeAndFloatData input = {{2, 4},
                             {1.f, 2.f, 3.f, 4.f,
                              5.f, 6.f, 7.f, 8.f}};

  outputs.push_back({{2, 2},
                     {1.f, 2.f,
                      5.f, 6.f}});

  outputs.push_back({{2, 2},
                     {3.f, 4.f,
                      7.f, 8.f}});
  RunTest<float>(axis, {}, input, outputs, {kTensorrtExecutionProvider}, false, true);
  RunTest<float>(axis, {}, input, outputs, {kTensorrtExecutionProvider});
}

TEST(SplitOperatorTest, Axis1EqualSplitFloat16) {
  constexpr int64_t axis = 1;
  std::vector<ShapeAndData<MLFloat16>> outputs;

  // input shape and data
  ShapeAndData<MLFloat16> input = {{2, 4},
                                   GetTypedArray<MLFloat16>({1.f, 2.f, 3.f, 4.f,
                                                             5.f, 6.f, 7.f, 8.f})};

  outputs.push_back({{2, 2},
                     GetTypedArray<MLFloat16>({1.f, 2.f,
                                               5.f, 6.f})});

  outputs.push_back({{2, 2},
                     GetTypedArray<MLFloat16>({3.f, 4.f,
                                               7.f, 8.f})});
  RunTest<MLFloat16>(axis, {}, input, outputs, {kTensorrtExecutionProvider}, false, true);
  RunTest<MLFloat16>(axis, {}, input, outputs, {kTensorrtExecutionProvider});
}

TEST(SplitOperatorTest, Axis1EqualSplitString) {
  constexpr int64_t axis = 1;
  std::vector<ShapeAndStringData> outputs;

  // input shape and data
  ShapeAndStringData input = {{2, 4},
                              {"a", "b", "c", "d",
                               "e", "f", "g", "h"}};

  outputs.push_back({{2, 2},
                     {"a", "b",
                      "e", "f"}});

  outputs.push_back({{2, 2},
                     {"c", "d",
                      "g", "h"}});

  RunTest<std::string>(axis, {}, input, outputs, {kTensorrtExecutionProvider}, false, true);
  RunTest<std::string>(axis, {}, input, outputs, {kTensorrtExecutionProvider});
}

TEST(SplitOperatorTest, Axis1UnequalSplitFloat) {
  constexpr int64_t axis = 1;
  std::vector<ShapeAndFloatData> outputs;

  // input shape and data
  ShapeAndFloatData input = {{2, 4},
                             {1.f, 2.f, 3.f, 4.f,
                              5.f, 6.f, 7.f, 8.f}};

  std::vector<int64_t> splits{3, 1};

  outputs.push_back({{2, 3},
                     {1.f, 2.f, 3.f,
                      5.f, 6.f, 7.f}});

  outputs.push_back({{2, 1},
                     {4.f,
                      8.f}});

  RunTest<float>(axis, splits, input, outputs, {kTensorrtExecutionProvider}, false, true);
  RunTest<float>(axis, splits, input, outputs, {kTensorrtExecutionProvider});
}

TEST(SplitOperatorTest, Axis1UnequalSplitString) {
  constexpr int64_t axis = 1;
  std::vector<ShapeAndStringData> outputs;

  // input shape and data
  ShapeAndStringData input = {{2, 4},
                              {"a", "b", "c", "d",
                               "e", "f", "g", "h"}};

  std::vector<int64_t> splits{3, 1};

  outputs.push_back({{2, 3},
                     {"a", "b", "c",
                      "e", "f", "g"}});

  outputs.push_back({{2, 1},
                     {"d",
                      "h"}});

  RunTest<std::string>(axis, splits, input, outputs, {kTensorrtExecutionProvider}, false, true);
  RunTest<std::string>(axis, splits, input, outputs, {kTensorrtExecutionProvider});
}

template <typename T>
ShapeAndData<T> CreateInput(std::vector<int64_t> shape) {
  auto size = TensorShape(shape).Size();

  T i = static_cast<T>(0), increment = static_cast<T>(1);
  // generate the elements for the data starting at 1
  std::vector<T> data;
  std::generate_n(std::back_inserter(data), size, [&]() { return i += increment; });

  return ShapeAndData<T>{shape, data};
}

TEST(SplitOperatorTest, Axis2EqualSplit) {
  constexpr int64_t axis = 2;
  std::vector<ShapeAndFloatData> outputs;

  ShapeAndFloatData input = CreateInput<float>({2, 2, 6});

  outputs.push_back({{2, 2, 2},
                     {1.f, 2.f,
                      7.f, 8.f,

                      13.f, 14.f,
                      19.f, 20.f}});

  outputs.push_back({{2, 2, 2},
                     {3.f, 4.f,
                      9.f, 10.f,

                      15.f, 16.f,
                      21.f, 22.f}});

  outputs.push_back({{2, 2, 2},
                     {5.f, 6.f,
                      11.f, 12.f,

                      17.f, 18.f,
                      23.f, 24.f}});

  RunTest<float>(axis, {}, input, outputs, {kTensorrtExecutionProvider}, false, true);
  RunTest<float>(axis, {}, input, outputs, {kTensorrtExecutionProvider});
}

TEST(SplitOperatorTest, Axis2UnequalSplit) {
  constexpr int64_t axis = 2;
  std::vector<ShapeAndFloatData> outputs;

  ShapeAndFloatData input = CreateInput<float>({2, 2, 6});

  std::vector<int64_t> splits{1, 2, 3};

  outputs.push_back({{2, 2, 1},
                     {1.f,
                      7.f,

                      13.f,
                      19.f}});

  outputs.push_back({{2, 2, 2},
                     {2.f, 3.f,
                      8.f, 9.f,

                      14.f, 15.f,
                      20.f, 21.f}});

  outputs.push_back({{2, 2, 3},
                     {4.f, 5.f, 6.f,
                      10.f, 11.f, 12.f,

                      16.f, 17.f, 18.f,
                      22.f, 23.f, 24.f}});

  // Note: temporarily marked qnn ep as excluded when running tests with split_as_input=true.
  // TODO: Need to resolve to see if it's not supported or test case failure.
  RunTest<float>(axis, splits, input, outputs, {kTensorrtExecutionProvider, kQnnExecutionProvider}, false, true);
  RunTest<float>(axis, splits, input, outputs, {kTensorrtExecutionProvider});
}

TEST(SplitOperatorTest, ZeroSizeInput) {
  constexpr int64_t axis = -1;
  std::vector<ShapeAndFloatData> outputs{{{0, 1}, {}}, {{0, 1}, {}}};

  ShapeAndFloatData input = CreateInput<float>({0, 2});

  RunTest<float>(axis, {}, input, outputs, {kTensorrtExecutionProvider, kQnnExecutionProvider, kCoreMLExecutionProvider});
}

#ifdef USE_CUDA
TEST(SplitOperatorTest, CudaDimensionProductExceedsIntMax) {
  OpTester test("Split", 13);
  test.AddAttribute("axis", int64_t{1});
  test.AddInput<float>("input", {0, 46341, 46341}, {});
  test.AddInput<int64_t>("split", {2}, {23170, 23171});
  test.AddOutput<float>("output0", {0, 23170, 46341}, {});
  test.AddOutput<float>("output1", {0, 23171, 46341}, {});

  test.Config(ExpectResult::kExpectFailure, "narrowing_error")
      .ConfigEp(DefaultCudaExecutionProvider())
      .RunWithConfig();
}

TEST(SplitOperatorTest, CudaBeforeDimensionProductExceedsIntMax) {
  OpTester test("Split", 13);
  test.AddAttribute("axis", int64_t{2});
  test.AddInput<float>("input", {46341, 46341, 0}, {});
  test.AddInput<int64_t>("split", {2}, {0, 0});
  test.AddOutput<float>("output0", {46341, 46341, 0}, {});
  test.AddOutput<float>("output1", {46341, 46341, 0}, {});

  test.Config(ExpectResult::kExpectFailure, "narrowing_error")
      .ConfigEp(DefaultCudaExecutionProvider())
      .RunWithConfig();
}

TEST(SplitOperatorTest, CudaAfterDimensionProductExceedsIntMax) {
  OpTester test("Split", 13);
  test.AddAttribute("axis", int64_t{1});
  test.AddInput<float>("input", {1, 0, 46341, 46341}, {});
  test.AddInput<int64_t>("split", {2}, {0, 0});
  test.AddOutput<float>("output0", {1, 0, 46341, 46341}, {});
  test.AddOutput<float>("output1", {1, 0, 46341, 46341}, {});

  test.Config(ExpectResult::kExpectFailure, "narrowing_error")
      .ConfigEp(DefaultCudaExecutionProvider())
      .RunWithConfig();
}
#endif

TEST(SplitOperatorTest, ZeroSizeOutput) {
  constexpr int64_t axis = 1;
  std::vector<ShapeAndFloatData> outputs;

  // Non-zero input that will be split to produce zero-size outputs
  ShapeAndFloatData input = {{2, 3}, {1.f, 2.f, 3.f, 4.f, 5.f, 6.f}};

  // Split sizes: 0, 2, 1 - first output will have zero size
  std::vector<int64_t> splits{0, 2, 1};

  outputs.push_back({{2, 0}, {}});  // Zero-size output
  outputs.push_back({{2, 2}, {1.f, 2.f, 4.f, 5.f}});
  outputs.push_back({{2, 1}, {3.f, 6.f}});

  RunTest<float>(axis, splits, input, outputs, {kTensorrtExecutionProvider, kQnnExecutionProvider, kCoreMLExecutionProvider, kDmlExecutionProvider}, false, true);
}

// test a split of a dimension that has leading and trailing dimensions
TEST(SplitOperatorTest, Axis1SplitMiddleDimensionEqually) {
  constexpr int64_t axis = 1;
  std::vector<ShapeAndFloatData> outputs;

  ShapeAndFloatData input = CreateInput<float>({2, 4, 4});

  outputs.push_back({{2, 2, 4},
                     {1.f, 2.f, 3.f, 4.f,
                      5.f, 6.f, 7.f, 8.f,

                      17.f, 18.f, 19.f, 20.f,
                      21.f, 22.f, 23.f, 24.f}});

  outputs.push_back({{2, 2, 4},
                     {9.f, 10.f, 11.f, 12.f,
                      13.f, 14.f, 15.f, 16.f,

                      25.f, 26.f, 27.f, 28.f,
                      29.f, 30.f, 31.f, 32.f}});

  RunTest<float>(axis, {}, input, outputs, {kTensorrtExecutionProvider}, false, true);
  RunTest<float>(axis, {}, input, outputs, {kTensorrtExecutionProvider});
}

// test a split of a dimension that has leading and trailing dimensions
TEST(SplitOperatorTest, Axis1SplitMiddleDimensionUnequally) {
  constexpr int64_t axis = 1;
  std::vector<ShapeAndFloatData> outputs;

  ShapeAndFloatData input = CreateInput<float>({2, 4, 4});

  std::vector<int64_t> splits{1, 3};

  outputs.push_back({{2, 1, 4},
                     {1.f, 2.f, 3.f, 4.f,

                      17.f, 18.f, 19.f, 20.f}});

  outputs.push_back({{2, 3, 4},
                     {5.f, 6.f, 7.f, 8.f,
                      9.f, 10.f, 11.f, 12.f,
                      13.f, 14.f, 15.f, 16.f,

                      21.f, 22.f, 23.f, 24.f,
                      25.f, 26.f, 27.f, 28.f,
                      29.f, 30.f, 31.f, 32.f}});

  RunTest<float>(axis, splits, input, outputs, {kTensorrtExecutionProvider}, false, true);
  RunTest<float>(axis, splits, input, outputs, {kTensorrtExecutionProvider});
}

TEST(SplitOperatorTest, NegativeAxis) {
  constexpr int64_t axis = -1;  // split last axis equally
  std::vector<ShapeAndFloatData> outputs;

  // input shape and data
  ShapeAndFloatData input = {{2, 4},
                             {1.f, 2.f, 3.f, 4.f,
                              5.f, 6.f, 7.f, 8.f}};

  outputs.push_back({{2, 2},
                     {1.f, 2.f,
                      5.f, 6.f}});

  outputs.push_back({{2, 2},
                     {3.f, 4.f,
                      7.f, 8.f}});

  RunTest<float>(axis, {}, input, outputs, {kTensorrtExecutionProvider}, false, true);
  RunTest<float>(axis, {}, input, outputs, {kTensorrtExecutionProvider});
}

TEST(SplitOperatorTest, InvalidAxis) {
  constexpr int64_t axis = 2;
  std::vector<ShapeAndFloatData> outputs;

  // input shape and data
  ShapeAndFloatData input = {{4, 2},  // shape
                             {1.f, 2.f,
                              3.f, 4.f,
                              5.f, 6.f,
                              7.f, 8.f}};

  outputs.push_back({{1}, {0.f}});

  RunTest<float>(axis, {}, input, outputs, {}, true, true, -1, true, "Invalid value of attribute 'axis'");
  RunTest<float>(axis, {}, input, outputs, {}, true, false, -1, true, "Invalid value of attribute 'axis'");
}

// sum of values in splits is too small
TEST(SplitOperatorTest, SplitAttributeSumTooSmall) {
  constexpr int64_t axis = 0;
  std::vector<ShapeAndFloatData> outputs;

  // input shape and data
  ShapeAndFloatData input = {{4, 2},  // shape
                             {1.f, 2.f,
                              3.f, 4.f,
                              5.f, 6.f,
                              7.f, 8.f}};

  std::vector<int64_t> splits{1, 2};  // should sum to 4

  outputs.push_back({{1, 2}, {1.f, 2.f}});
  outputs.push_back({{2, 2}, {3.f, 4.f, 5.f, 6.f}});

  RunTest<float>(axis, splits, input, outputs, {kTensorrtExecutionProvider}, true, true, -1, true,
                 "[ShapeInferenceError] Mismatch between the sum of 'split'");
  RunTest<float>(axis, splits, input, outputs, {kTensorrtExecutionProvider}, true, false, -1, true,
                 "[ShapeInferenceError] Mismatch between the sum of 'split'");  // TensorRT parser: Assertion failed: axis != BATCH_DIM
}

TEST(SplitOperatorTest, InvalidValueInSplitAttribute) {
  constexpr int64_t axis = -1;
  std::vector<ShapeAndFloatData> outputs;

  // input shape and data
  ShapeAndFloatData input = {{4, 2},  // shape
                             {1.f, 2.f,
                              3.f, 4.f,
                              5.f, 6.f,
                              7.f, 8.f}};

  std::vector<int64_t> splits{1, 0, 3};  // 0 is not valid
  outputs.push_back({{1, 2}, {1.f, 2.f}});
  outputs.push_back({{3, 2}, {3.f, 4.f, 5.f, 6.f, 7.f, 8.f}});

  RunTest<float>(axis, splits, input, outputs, {kTensorrtExecutionProvider}, true, true, -1, true,
                 "[ShapeInferenceError] Mismatch between number of splits");
  RunTest<float>(axis, splits, input, outputs, {kTensorrtExecutionProvider}, true, false, -1, true,
                 "[ShapeInferenceError] Mismatch between number of splits");  // TensorRT parser: Assertion failed: axis != BATCH_DIM
}

// split as input
TEST(SplitOperatorTest, Axis0UnequalSplitInputFloat) {
  constexpr int64_t axis = 0;
  std::vector<ShapeAndFloatData> outputs;

  // input shape and data
  ShapeAndFloatData input = {{4, 2},  // shape
                             {1.f, 2.f,
                              3.f, 4.f,
                              5.f, 6.f,
                              7.f, 8.f}};

  std::vector<int64_t> splits{1, 3};

  outputs.push_back({{1, 2}, {1.f, 2.f}});

  outputs.push_back({{3, 2},
                     {3.f, 4.f,
                      5.f, 6.f,
                      7.f, 8.f}});

  RunTest<float>(axis, splits, input, outputs, {kTensorrtExecutionProvider}, false, true);
}

// split as input
TEST(SplitOperatorTest, Axis0UnequalSplitInputFloat_not_initializer) {
  constexpr int64_t axis = 0;
  std::vector<ShapeAndFloatData> outputs;

  // input shape and data
  ShapeAndFloatData input = {{4, 2},  // shape
                             {1.f, 2.f,
                              3.f, 4.f,
                              5.f, 6.f,
                              7.f, 8.f}};

  std::vector<int64_t> splits{1, 3};

  outputs.push_back({{1, 2}, {1.f, 2.f}});

  outputs.push_back({{3, 2},
                     {3.f, 4.f,
                      5.f, 6.f,
                      7.f, 8.f}});

  RunTest<float>(axis, splits, input, outputs, {kTensorrtExecutionProvider}, false, true, -1, false);
}

/*
Python to replicate processing:

import numpy as np

def SplitAxis0():
    input = np.array([1., 2., 3., 4., 5., 6.]).astype(np.float32)

    # 3 outputs, axis 0
    expected_outputs = np.split(input, 3, 0)
    print("Split into 3, Axis=0")
    print(expected_outputs)

    # 2 outputs, split of 2, 4
    print("Split into 2 sizes 2 and 4, Axis=0")
    # numpy split is slightly different in that the values are indices rather than sizes
    # so a onnxruntime split of sizes 2, 4 for input of size 6 equates to just the index 2 (:2, 3:)
    # see https://docs.scipy.org/doc/numpy/reference/generated/numpy.split.html
    print(np.split(input, [2]))

def SplitAxis1():
    input = np.arange(1.0, 9).reshape(2, 4)

    # 2 outputs, axis 1
    x1, x2 = np.split(input, 2, 1)
    print("Split into 2, Axis=1\nx1={}\nx2={}".format(x1, x2))

    # 2 outputs, split of 3, 1
    x1, x2 = np.split(input, [3], 1)
    print("Split into 2 sizes 3 and 1, Axis=1\nx1={}\nx2={}".format(x1, x2))

def SplitAxis2():
    x = np.arange(1.0, 25.0).reshape((2,2,6))

    # equal split. 3 outputs, axis=2
    x1, x2, x3 = np.split(x, 3, 2)
    print("Equal split. Axis=2\nx1={}\nx2={}\nx3={}".format(x1, x2, x3))

    # split axis 2 into [1, 2, 3] sizes, which is index 1 (:1, 1:3, 3:)
    x1, x2, x3 = np.split(x, [1, 3], 2)
    print("Split into sizes 1, 3, 2. Axis=2\nx1={}\nx2={}\nx3={}".format(x1, x2, x3))

def SplitMiddleDimension():
    print ("SplitMiddleDimension")
    x = np.arange(1.0, 33.0).reshape((2,4,4))

    # equal split. 2 outputs, axis=1
    x1, x2 = np.split(x, 2, 1)
    print("Equal split. Axis=2\nx1={}\nx2={}".format(x1, x2))

    # split axis 2 into [1,3] sizes, which is index 1 (:1, 1:)
    x1, x2 = np.split(x, [1], 1)
    print("Split into sizes 1 and 3. Axis=2\nx1={}\nx2={}".format(x1, x2))

SplitAxis0()
SplitAxis1()
SplitAxis2()
SplitMiddleDimension()

*/

// test split for uint8_t data that has leading and trailing dimensions
TEST(SplitOperatorTest, Uint8Axis1SplitMiddleDimensionUnequally) {
  constexpr int64_t axis = 1;
  std::vector<ShapeAndData<uint8_t>> outputs;

  ShapeAndData<uint8_t> input = CreateInput<uint8_t>({2, 4, 4});

  std::vector<int64_t> splits{1, 3};

  outputs.push_back({{2, 1, 4},
                     {1, 2, 3, 4,

                      17, 18, 19, 20}});

  outputs.push_back({{2, 3, 4},
                     {5, 6, 7, 8,
                      9, 10, 11, 12,
                      13, 14, 15, 16,

                      21, 22, 23, 24,
                      25, 26, 27, 28,
                      29, 30, 31, 32}});

  RunTest<uint8_t>(axis, splits, input, outputs, {kTensorrtExecutionProvider});
}

// test split for uint8_t data on the last axis equally
TEST(SplitOperatorTest, Uint8NegativeAxis) {
  constexpr int64_t axis = -1;
  std::vector<ShapeAndData<uint8_t>> outputs;

  ShapeAndData<uint8_t> input = {{2, 4},
                                 {1, 2, 3, 4,
                                  5, 6, 7, 8}};

  outputs.push_back({{2, 2},
                     {1, 2,
                      5, 6}});

  outputs.push_back({{2, 2},
                     {3, 4,
                      7, 8}});

  RunTest<uint8_t>(axis, {}, input, outputs, {kTensorrtExecutionProvider});
}

TEST(SplitOperatorTest, MissingOptionalInputAdded) {
  constexpr int64_t axis = 1;  // split last axis equally
  std::vector<ShapeAndFloatData> outputs;

  // input shape and data
  ShapeAndFloatData input = {{2, 4},
                             {1.f, 2.f, 3.f, 4.f,
                              5.f, 6.f, 7.f, 8.f}};

  outputs.push_back({{2, 2},
                     {1.f, 2.f,
                      5.f, 6.f}});

  outputs.push_back({{2, 2},
                     {3.f, 4.f,
                      7.f, 8.f}});

  // CoreML EP does not support the case when split_is_input==true but missing providing the split as initializer.
  RunTest<float>(axis, {}, input, outputs, {kTensorrtExecutionProvider, kCoreMLExecutionProvider}, false, true, -1, false, {}, false);
}

TEST(SplitOperatorTest, Split18_NumOutputs_EvenSplit) {
  constexpr int64_t axis = 0;
  std::vector<ShapeAndFloatData> outputs;

  // input shape and data
  ShapeAndFloatData input = {{4, 2},  // shape
                             {1.f, 2.f,
                              3.f, 4.f,
                              5.f, 6.f,
                              7.f, 8.f}};

  outputs.push_back({{2, 2},
                     {1.f, 2.f,
                      3.f, 4.f}});

  outputs.push_back({{2, 2},
                     {5.f, 6.f,
                      7.f, 8.f}});

  int64_t num_outputs = 2;

  RunTest<float>(axis, {}, input, outputs, {kTensorrtExecutionProvider}, false, true, num_outputs, true);
  RunTest<float>(axis, {}, input, outputs, {kTensorrtExecutionProvider}, false, true, num_outputs, false);
  RunTest<float>(axis, {}, input, outputs, {kTensorrtExecutionProvider}, false, true, num_outputs, true, {}, false);
}

TEST(SplitOperatorTest, Split18_NumOutputs_UnevenSplit) {
  constexpr int64_t axis = 0;
  std::vector<ShapeAndFloatData> outputs;

  // input shape and data
  ShapeAndFloatData input = {{5, 2},  // shape
                             {1.f, 2.f,
                              3.f, 4.f,
                              5.f, 6.f,
                              7.f, 8.f,
                              9.f, 10.f}};

  outputs.push_back({{2, 2},
                     {1.f, 2.f,
                      3.f, 4.f}});

  outputs.push_back({{2, 2},
                     {5.f, 6.f,
                      7.f, 8.f}});

  outputs.push_back({{1, 2}, {9.f, 10.f}});

  int64_t num_outputs = 3;

  RunTest<float>(axis, {}, input, outputs, {kTensorrtExecutionProvider, kQnnExecutionProvider}, false, true, num_outputs, true);
  RunTest<float>(axis, {}, input, outputs, {kTensorrtExecutionProvider, kQnnExecutionProvider}, false, true, num_outputs, false);
  RunTest<float>(axis, {}, input, outputs, {kTensorrtExecutionProvider, kQnnExecutionProvider}, false, true,
                 num_outputs, true, {}, false);
}

TEST(SplitOperatorTest, Split18_NumOutputs_ZeroFinalOutput) {
  const ShapeAndFloatData input = {{10}, {1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f, 8.f, 9.f, 10.f}};
  const std::vector<ShapeAndFloatData> outputs = {
      {{2}, {1.f, 2.f}}, {{2}, {3.f, 4.f}}, {{2}, {5.f, 6.f}}, {{2}, {7.f, 8.f}}, {{2}, {9.f, 10.f}}, {{0}, {}}};
  const std::unordered_set<std::string> excluded_providers = {
      kTensorrtExecutionProvider, kQnnExecutionProvider, kCoreMLExecutionProvider, kDmlExecutionProvider};

  RunTest<float>(0, {}, input, outputs, excluded_providers, false, true, 6);
  RunTest<float>(0, {}, input, outputs, excluded_providers, false, true, 6, true, {}, false);

  const ShapeAndFloatData outer_axis_input =
      {{10, 2}, {1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f, 8.f, 9.f, 10.f, 11.f, 12.f, 13.f, 14.f, 15.f, 16.f, 17.f, 18.f, 19.f, 20.f}};
  const std::vector<ShapeAndFloatData> outer_axis_outputs = {
      {{2, 2}, {1.f, 2.f, 3.f, 4.f}}, {{2, 2}, {5.f, 6.f, 7.f, 8.f}}, {{2, 2}, {9.f, 10.f, 11.f, 12.f}}, {{2, 2}, {13.f, 14.f, 15.f, 16.f}}, {{2, 2}, {17.f, 18.f, 19.f, 20.f}}, {{0, 2}, {}}};
  RunTest<float>(0, {}, outer_axis_input, outer_axis_outputs, excluded_providers, false, true, 6);
  RunTest<float>(0, {}, outer_axis_input, outer_axis_outputs, excluded_providers, false, true, 6, true, {}, false);
}

TEST(SplitOperatorTest, Split18_NumOutputs_OneElement) {
  const ShapeAndFloatData input = {{1}, {1.f}};
  const std::vector<ShapeAndFloatData> outputs = {{{1}, {1.f}}, {{0}, {}}};
  const std::unordered_set<std::string> excluded_providers = {
      kTensorrtExecutionProvider, kQnnExecutionProvider, kCoreMLExecutionProvider, kDmlExecutionProvider};

  RunTest<float>(0, {}, input, outputs, excluded_providers, false, true, 2);
  RunTest<float>(0, {}, input, outputs, excluded_providers, false, true, 2, true, {}, false);
}

TEST(SplitOperatorTest, Split18_NumOutputs_ZeroSplitDimension) {
  const ShapeAndFloatData input = {{2, 0}, {}};
  const std::vector<ShapeAndFloatData> outputs = {{{2, 0}, {}}, {{2, 0}, {}}};
  const std::unordered_set<std::string> excluded_providers = {
      kTensorrtExecutionProvider, kQnnExecutionProvider, kCoreMLExecutionProvider, kDmlExecutionProvider};

  RunTest<float>(1, {}, input, outputs, excluded_providers, false, true, 2);
  RunTest<float>(1, {}, input, outputs, excluded_providers, false, true, 2, true, {}, false);
}

TEST(SplitOperatorTest, Split18_NumOutputs_LargeSplitDimension) {
  const ShapeAndFloatData input = {{0, 16777217}, {}};
  const std::vector<ShapeAndFloatData> outputs = {{{0, 8388609}, {}}, {{0, 8388608}, {}}};
  const std::unordered_set<std::string> excluded_providers = {
      kTensorrtExecutionProvider, kQnnExecutionProvider, kCoreMLExecutionProvider, kDmlExecutionProvider};

  RunTest<float>(1, {}, input, outputs, excluded_providers, false, true, 2);
  RunTest<float>(1, {}, input, outputs, excluded_providers, false, true, 2, true, {}, false);
}

TEST(SplitOperatorTest, Split18_InvalidNumOutputs) {
  constexpr int64_t axis = 0;
  std::vector<ShapeAndFloatData> outputs;

  // input shape and data
  ShapeAndFloatData input = {{2, 2},  // shape
                             {1.f, 2.f,
                              3.f, 4.f}};

  outputs.push_back({{2, 2},
                     {1.f, 2.f,
                      3.f, 4.f}});

  int64_t num_outputs = 0;
  const std::unordered_set<std::string> excluded_providers =
      {
          kTensorrtExecutionProvider,
          kQnnExecutionProvider,
          kDmlExecutionProvider,  // Error message differs from expected CPU EP error message.
      };
  RunTest<float>(axis, {}, input, outputs, excluded_providers, true, true, num_outputs, false,
                 "Attribute `num_outputs` value cannot be lower than 1");
  RunTest<float>(axis, {}, input, outputs, excluded_providers, true, true, num_outputs, true,
                 "Attribute `num_outputs` value cannot be lower than 1");

  outputs.clear();
  outputs.push_back({{1, 2},
                     {0.f, 0.f}});
  outputs.push_back({{1, 2},
                     {0.f, 0.f}});

  num_outputs = 3;

  RunTest<float>(axis, {}, input, outputs, excluded_providers, true, true, num_outputs, false,
                 "Number of outputs (2) does not match num_outputs (3)");
  RunTest<float>(axis, {}, input, outputs, excluded_providers, true, true, num_outputs, true,
                 "Number of outputs (2) does not match num_outputs (3)");
}

TEST(SplitOperatorTest, Split18_NumOutputsEvenSplitAxis1) {
  constexpr int64_t axis = 1;
  std::vector<ShapeAndFloatData> outputs;

  // input shape and data
  ShapeAndFloatData input = {{2, 3},  // shape
                             {1.f, 2.f, 3.f,
                              4.f, 5.f, 6.f}};

  outputs.push_back({{2, 1}, {1.f, 4.f}});
  outputs.push_back({{2, 1}, {2.f, 5.f}});
  outputs.push_back({{2, 1}, {3.f, 6.f}});

  int64_t num_outputs = 3;
  RunTest<float>(axis, {}, input, outputs, {kTensorrtExecutionProvider}, false, true, num_outputs, false);
  RunTest<float>(axis, {}, input, outputs, {kTensorrtExecutionProvider}, false, true, num_outputs);
}

TEST(SplitOperatorTest, Split18_NumOutputsUnevenSplitAxis1) {
  constexpr int64_t axis = 1;
  std::vector<ShapeAndFloatData> outputs;

  // input shape and data
  ShapeAndFloatData input = {{2, 3},  // shape
                             {1.f, 2.f, 3.f,
                              4.f, 5.f, 6.f}};

  outputs.push_back({{2, 2},
                     {1.f, 2.f,
                      4.f, 5.f}});
  outputs.push_back({{2, 1}, {3.f, 6.f}});

  int64_t num_outputs = 2;
  RunTest<float>(axis, {}, input, outputs, {kTensorrtExecutionProvider, kQnnExecutionProvider}, false, true, num_outputs);
  RunTest<float>(axis, {}, input, outputs, {kTensorrtExecutionProvider, kQnnExecutionProvider}, false, true, num_outputs, false);
}

TEST(SplitOperatorTest, Split3Inner) {
  constexpr int64_t axis = -1;
  using ShapeAndDataT = ShapeAndData<uint8_t>;
  std::vector<ShapeAndDataT> outputs;
  int64_t num_outputs = -1;  // when provides split_sizes, then num_outputs should not be provided
  const int batch = 16;
  const int data_len = 96;  // should be multiple of 3

  // create input with shape {b, l}, and data from 1 ~ b*l
  auto input = CreateInput<uint8_t>({batch, data_len});  // input is 1.f ~ 48.f

  // slice the input data by start and end in axis of -1
  auto gen_output = [&](int start, int end) {
    std::vector<uint8_t> data0;
    auto input_data = input.second;
    for (int b = 0; b < batch; b++) {
      for (int i = start; i < end; i++) {
        data0.push_back(input_data[b * data_len + i]);
      }
    }
    return ShapeAndDataT{{batch, end - start}, data0};
  };

  auto do_test = [&](std::vector<int>& splits) {
    outputs.clear();
    outputs.push_back(gen_output(0, splits[0]));
    outputs.push_back(gen_output(splits[0], splits[1]));
    outputs.push_back(gen_output(splits[1], data_len));

    RunTest<uint8_t>(axis, {splits[0], splits[1] - splits[0], data_len - splits[1]}, input, outputs, {kTensorrtExecutionProvider, kQnnExecutionProvider}, false, true, num_outputs);
  };

  // split into 3 same size, and aligned to 16
  std::vector<int> splits{data_len / 3, data_len / 3 * 2};
  do_test(splits);

  // test split with data alignment is 8
  splits[0] = splits[0] + 8;
  splits[1] = splits[1] + 8;
  do_test(splits);

  // test split with data alignment is 4
  splits[0] = splits[0] + 4;
  splits[1] = splits[1] + 4;
  do_test(splits);

  // test split with data alignment is 2
  splits[0] = splits[0] + 2;
  splits[1] = splits[1] + 2;
  do_test(splits);

  // test split with data alignment is 1
  splits[0] = splits[0] + 1;
  splits[1] = splits[1] + 1;
  do_test(splits);
}

TEST(SplitOperatorTest, Split4InnerUnequal) {
  constexpr int64_t axis = -1;
  ShapeAndFloatData input = {{2, 10},
                             {0.f, 1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f, 8.f, 9.f,
                              10.f, 11.f, 12.f, 13.f, 14.f, 15.f, 16.f, 17.f, 18.f, 19.f}};
  std::vector<ShapeAndFloatData> outputs = {
      {{2, 4}, {0.f, 1.f, 2.f, 3.f, 10.f, 11.f, 12.f, 13.f}},
      {{2, 1}, {4.f, 14.f}},
      {{2, 2}, {5.f, 6.f, 15.f, 16.f}},
      {{2, 3}, {7.f, 8.f, 9.f, 17.f, 18.f, 19.f}},
  };

  RunTest<float>(axis, {4, 1, 2, 3}, input, outputs,
                 {kTensorrtExecutionProvider, kQnnExecutionProvider}, false, true);
}

TEST(SplitOperatorTest, InvalidValueInSplitInput_NegativeEntry_Axis0) {
  // Force CPU-only execution: the negative-value guard lives in the CPU Split kernel
  // Other EPs (CUDA, TensorRT, etc.) have their own Split implementations
  // that either fail with a different error or hit the framework's negative-shape check
  // downstream.
  OpTester test("Split", 13, onnxruntime::kOnnxDomain);
  test.AddAttribute<int64_t>("axis", 0);
  test.AddInput<float>("input", {6, 2}, {1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f, 8.f, 9.f, 10.f, 11.f, 12.f});
  // Sum equals axis dim (8 + -2 == 6) and count matches num outputs, so existing
  // count/sum guards do not trigger; only the per-value check can catch this case.
  test.AddInput<int64_t>("split", {2}, {8, -2}, /*is_initializer=*/false);
  test.AddOutput<float>("output0", {1, 2}, {0.f, 0.f});
  test.AddOutput<float>("output1", {1, 2}, {0.f, 0.f});

  std::vector<std::unique_ptr<IExecutionProvider>> execution_providers;
  execution_providers.push_back(DefaultCpuExecutionProvider());
  test.Run(OpTester::ExpectResult::kExpectFailure,
           "Invalid value in 'split' input. All values must be >= 0.",
           {}, nullptr, &execution_providers);
}

TEST(SplitOperatorTest, InvalidValueInSplitInput_NegativeEntry_NegativeAxis) {
  // Same reason as above: force CPU-only. Negative entry in the leading position;
  // sum still matches the split-axis dim (-1 + 5 == 4).
  OpTester test("Split", 13, onnxruntime::kOnnxDomain);
  test.AddAttribute<int64_t>("axis", -1);
  test.AddInput<float>("input", {2, 4}, {1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f, 8.f});
  test.AddInput<int64_t>("split", {2}, {-1, 5}, /*is_initializer=*/false);
  test.AddOutput<float>("output0", {2, 1}, {0.f, 0.f});
  test.AddOutput<float>("output1", {2, 1}, {0.f, 0.f});

  std::vector<std::unique_ptr<IExecutionProvider>> execution_providers;
  execution_providers.push_back(DefaultCpuExecutionProvider());
  test.Run(OpTester::ExpectResult::kExpectFailure,
           "Invalid value in 'split' input. All values must be >= 0.",
           {}, nullptr, &execution_providers);
}

TEST(SplitOperatorTest, InvalidValueInSplitInput_Overflow) {
  OpTester test("Split", 13, onnxruntime::kOnnxDomain);
  test.AddAttribute<int64_t>("axis", 0);
  test.AddInput<float>("input", {4, 2}, {1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f, 8.f});
  test.AddInput<int64_t>("split", {3}, {6, std::numeric_limits<int64_t>::max(), std::numeric_limits<int64_t>::max()},
                         /*is_initializer=*/false);
  test.AddOutput<float>("output0", {1, 2}, {0.f, 0.f});
  test.AddOutput<float>("output1", {1, 2}, {0.f, 0.f});
  test.AddOutput<float>("output2", {1, 2}, {0.f, 0.f});

  std::vector<std::unique_ptr<IExecutionProvider>> execution_providers;
  execution_providers.push_back(DefaultCpuExecutionProvider());
  test.Run(OpTester::ExpectResult::kExpectFailure,
           "exceeds the remaining size of the selected axis",
           {}, nullptr, &execution_providers);
}

}  // namespace test
}  // namespace onnxruntime
