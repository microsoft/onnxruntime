// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "gtest/gtest.h"
#include "core/framework/int4.h"
#include "core/session/onnxruntime_session_options_config_keys.h"
#include "test/providers/provider_test_utils.h"
#include "test/util/include/default_providers.h"

namespace onnxruntime {
namespace test {

TEST(Identity, FloatType) {
  OpTester test("Identity", 9, kOnnxDomain);
  std::vector<int64_t> dims{2, 2};
  test.AddInput<float>("X", dims, {1.0f, 2.0f, 3.0f, 4.0f});
  test.AddOutput<float>("Y", dims, {1.0f, 2.0f, 3.0f, 4.0f});
  test.Run();
}

TEST(Identity, StringType) {
  OpTester test("Identity", 10, kOnnxDomain);
  std::vector<int64_t> dims{2, 2};
  test.AddInput<std::string>("X", dims, {"a", "b", "x", "y"});
  test.AddOutput<std::string>("Y", dims, {"a", "b", "x", "y"});
  test.Run(OpTester::ExpectResult::kExpectSuccess, "", {kTensorrtExecutionProvider});  // TensorRT: unsupported data type
}

#if defined(USE_WEBGPU)
// Runs Identity on a WebGPU-only session with CPU-EP fallback disabled. ORT implicitly adds a CPU
// EP for fallback, so without this the node would silently run on CPU (and the test would still
// pass) if the WebGPU kernel did not support the type. The default opsets cover both type
// constraint names ("T" for 13 and "V" for 14+).
template <typename T>
static void RunWebGpuOnlyIdentityTest(const std::vector<int64_t>& dims, std::initializer_list<T> data,
                                      std::initializer_list<int> opsets = {13, 21, 25}) {
  for (int opset : opsets) {
    SCOPED_TRACE(MakeString("opset: ", opset));
    auto provider = DefaultWebGpuExecutionProvider();
    if (provider == nullptr) {
      GTEST_SKIP() << "WebGPU EP is not available";
    }

    OpTester test("Identity", opset, kOnnxDomain);
    test.AddInput<T>("X", dims, data);
    test.AddOutput<T>("Y", dims, data);

    SessionOptions options;
    ASSERT_STATUS_OK(options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
    test.Config(options)
        .ConfigEp(std::move(provider))
        .RunWithConfig();
  }
}

// 6 bytes is not a multiple of the 4-byte copy granularity of WebGPU buffers.
TEST(Identity, Uint8Type_WebGpu) {
  RunWebGpuOnlyIdentityTest<uint8_t>({2, 3}, {0, 1, 10, 127, 128, 255});
}

TEST(Identity, Int8Type_WebGpu) {
  RunWebGpuOnlyIdentityTest<int8_t>({2, 3}, {-128, -1, 0, 1, 64, 127});
}

// QDQFinalCleanupTransformer can replace a DequantizeLinear -> QuantizeLinear pair on a scalar
// constant with an 8-bit Identity assigned to the WebGPU EP.
TEST(Identity, Uint8Scalar_WebGpu) {
  RunWebGpuOnlyIdentityTest<uint8_t>({}, {200});
}

TEST(Identity, Int8Scalar_WebGpu) {
  RunWebGpuOnlyIdentityTest<int8_t>({}, {-100});
}

TEST(Identity, BoolType_WebGpu) {
  RunWebGpuOnlyIdentityTest<bool>({2, 3}, {true, false, true, true, false, false});
}

// The schema allows int4/uint4 from opset 21. Two elements are packed per byte, so 5 elements take
// 3 bytes and leave the high nibble of the last byte unused.
TEST(Identity, Int4Type_WebGpu) {
  RunWebGpuOnlyIdentityTest<Int4x2>({5}, {Int4x2(-8, -1), Int4x2(0, 1), Int4x2(7, 0)}, {21, 25});
}

TEST(Identity, UInt4Type_WebGpu) {
  RunWebGpuOnlyIdentityTest<UInt4x2>({2, 3}, {UInt4x2(0, 1), UInt4x2(8, 14), UInt4x2(15, 7)}, {21, 25});
}
#endif  // defined(USE_WEBGPU)

TEST(Identity, SequenceType) {
  OpTester test("Identity", 14, kOnnxDomain);
  SeqTensors<int64_t> input;
  input.AddTensor({3, 2}, {1, 2, 3, 4, 5, 6});
  input.AddTensor({3, 3}, {1, 2, 3, 4, 5, 6, 7, 8, 9});
  test.AddSeqInput("X", input);
  test.AddSeqOutput("Y", input);
  test.Run();
}

#if !defined(DISABLE_OPTIONAL_TYPE)

TEST(Identity, OptionalTensorType_NonNone) {
  OpTester test("Identity", 16, kOnnxDomain);

  std::initializer_list<float> data = {-1.0856307f, 0.99734545f};
  test.AddOptionalTypeTensorInput<float>("A", {2}, &data);
  test.AddOptionalTypeTensorOutput<float>("Y", {2}, &data);
  test.Run(OpTester::ExpectResult::kExpectSuccess, "", {kTensorrtExecutionProvider});  // TensorRT: opset 16 is not supported yet
}

TEST(Identity, OptionalTensorType_None) {
  OpTester test("Identity", 16, kOnnxDomain);

  test.AddOptionalTypeTensorInput<float>("A", {}, nullptr);                            // None
  test.AddOptionalTypeTensorOutput<float>("Y", {}, nullptr);                           // None
  test.Run(OpTester::ExpectResult::kExpectSuccess, "", {kTensorrtExecutionProvider});  // TensorRT: opset 16 is not supported yet
}

TEST(Identity, OptionalTensorSequenceType_NonNone) {
  OpTester test("Identity", 16, kOnnxDomain);

  SeqTensors<int64_t> input;
  input.AddTensor({3, 2}, {1, 2, 3, 4, 5, 6});
  input.AddTensor({3, 3}, {1, 2, 3, 4, 5, 6, 7, 8, 9});

  test.AddOptionalTypeSeqInput<int64_t>("A", &input);
  test.AddOptionalTypeSeqOutput<int64_t>("Y", &input);
  test.Run(OpTester::ExpectResult::kExpectSuccess, "", {kTensorrtExecutionProvider});  // TensorRT: opset 16 is not supported yet
}

TEST(Identity, OptionalTensorSequenceType_None) {
  OpTester test("Identity", 16, kOnnxDomain);

  test.AddOptionalTypeSeqInput<float>("A", nullptr);                                   // None
  test.AddOptionalTypeSeqOutput<float>("Y", nullptr);                                  // None
  test.Run(OpTester::ExpectResult::kExpectSuccess, "", {kTensorrtExecutionProvider});  // TensorRT: opset 16 is not supported yet
}

#endif

}  // namespace test
}  // namespace onnxruntime
