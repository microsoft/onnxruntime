// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "gtest/gtest.h"
#include "core/session/onnxruntime_session_options_config_keys.h"
#include "test/providers/provider_test_utils.h"
#include "test/unittest_util/conversion.h"
#include "test/util/include/default_providers.h"

namespace onnxruntime {
namespace test {

TEST(Dropout, Opset7) {
  OpTester test("Dropout", 7, kOnnxDomain);
  std::vector<int64_t> dims{2, 2};
  test.AddInput<float>("X", dims, {1.0f, 2.0f, 3.0f, 4.0f});
  test.AddOutput<float>("Y", dims, {1.0f, 2.0f, 3.0f, 4.0f});
  test.Run();
}

TEST(Dropout, Opset10) {
  OpTester test("Dropout", 10, kOnnxDomain);
  std::vector<int64_t> dims{2, 2};
  test.AddInput<float>("X", dims, {1.0f, 2.0f, 3.0f, 5.0f});
  test.AddOutput<float>("Y", dims, {1.0f, 2.0f, 3.0f, 5.0f});
  test.Run();
}

static void RunOnCudaOnly(OpTester& test, std::unique_ptr<IExecutionProvider> cuda_ep) {
  SessionOptions so;
  so.graph_optimization_level = TransformerLevel::Default;
  ASSERT_STATUS_OK(so.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));

  std::vector<std::unique_ptr<IExecutionProvider>> execution_providers;
  execution_providers.push_back(std::move(cuda_ep));
  test.Run(so, OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &execution_providers);
}

TEST(Dropout, Opset22InferenceCuda) {
  auto cuda_ep = DefaultCudaExecutionProvider();
  if (!cuda_ep) {
    GTEST_SKIP() << "CUDA EP not available";
  }

  OpTester test("Dropout", 22, kOnnxDomain);
  std::vector<int64_t> dims{2, 2};
  test.AddInput<float>("X", dims, {1.0f, 2.0f, 3.0f, 4.0f});
  test.AddOutput<float>("Y", dims, {1.0f, 2.0f, 3.0f, 4.0f});

  RunOnCudaOnly(test, std::move(cuda_ep));
}

TEST(Dropout, Opset22InferenceBFloat16Cuda) {
  auto cuda_ep = DefaultCudaExecutionProvider();
  if (!cuda_ep) {
    GTEST_SKIP() << "CUDA EP not available";
  }

  OpTester test("Dropout", 22, kOnnxDomain);
  std::vector<int64_t> dims{2, 2};
  std::vector<BFloat16> x = MakeBFloat16({1.0f, 2.0f, 3.0f, 4.0f});
  test.AddInput<BFloat16>("data", dims, x);
  test.AddOutput<BFloat16>("output", dims, x);
  test.AddOutput<bool>("mask", dims, {true, true, true, true});

  RunOnCudaOnly(test, std::move(cuda_ep));
}

TEST(Dropout, Opset22TrainingBFloat16Cuda) {
  auto cuda_ep = DefaultCudaExecutionProvider();
  if (!cuda_ep) {
    GTEST_SKIP() << "CUDA EP not available";
  }

  constexpr int64_t kSize = 1000;
  constexpr float kInput = 2.0f;
  constexpr float kRatio = 0.5f;
  constexpr float kKeptValue = kInput / (1.0f - kRatio);  // 4.0, exact in bfloat16

  std::vector<int64_t> dims{kSize};
  std::vector<BFloat16> x(kSize, BFloat16(kInput));

  OpTester test("Dropout", 22, kOnnxDomain);
  test.AddAttribute<int64_t>("seed", 42);
  test.AddInput<BFloat16>("data", dims, x);
  test.AddInput<BFloat16>("ratio", {}, MakeBFloat16({kRatio}));
  test.AddInput<bool>("training_mode", {}, {true});


  auto mask_placeholder = std::make_unique<bool[]>(kSize);
  test.AddOutput<BFloat16>("output", dims, x);
  test.AddOutput<bool>("mask", dims, mask_placeholder.get(), kSize);

  test.SetCustomOutputVerifier([&](const std::vector<OrtValue>& fetches, const std::string& /*provider_type*/) {
    ASSERT_EQ(fetches.size(), 2u);
    const BFloat16* y = fetches[0].Get<Tensor>().Data<BFloat16>();
    const bool* mask = fetches[1].Get<Tensor>().Data<bool>();

    int64_t kept = 0;
    for (int64_t i = 0; i < kSize; ++i) {
      if (mask[i]) {
        EXPECT_EQ(y[i].ToFloat(), kKeptValue) << "index " << i;
        ++kept;
      } else {
        EXPECT_EQ(y[i].ToFloat(), 0.0f) << "index " << i;
      }
    }

    EXPECT_GT(kept, 400);
    EXPECT_LT(kept, 600);
  });

  RunOnCudaOnly(test, std::move(cuda_ep));
}

TEST(Dropout, WithOptionalOutputOpset10) {
  OpTester test("Dropout", 10, kOnnxDomain);
  std::vector<int64_t> dims{2, 2};
  test.AddInput<float>("X", dims, {1.0f, 2.0f, 3.0f, 5.0f});
  test.AddOutput<float>("Y", dims, {1.0f, 2.0f, 3.0f, 5.0f});
  test.AddOutput<bool>("mask", dims, {false, false, false, false});
  // The fix in onnx-tensorrt parser for dropout onnx node is not included in TRT 8.6.1 but might be included in later ORT release.
  // Simply skip this for now.
  test.Run(OpTester::ExpectResult::kExpectSuccess, "", {kTensorrtExecutionProvider});
}

TEST(Dropout, WithOptionalOutputOpset7) {
  // TODO: Unskip when fixed #41968513
  if (DefaultDmlExecutionProvider().get() != nullptr) {
    GTEST_SKIP() << "Skipping because of the following error: MLOperatorAuthorImpl.cpp(2092): The parameter is incorrect.";
  }

  // Opset 7 differs with Opset 10 in that the type of the 'mask'
  // output is tied with the type of the input in Opset 7 whereas
  // the type of 'mask' in Opset 10 is 'bool' always
  OpTester test("Dropout", 7, kOnnxDomain);
  std::vector<int64_t> dims{2, 2};
  test.AddInput<float>("X", dims, {1.0f, 2.0f, 3.0f, 5.0f});
  test.AddOutput<float>("Y", dims, {1.0f, 2.0f, 3.0f, 5.0f});
  test.AddOutput<float>("mask", dims, {0.0f, 0.0f, 0.0f, 0.0f});
  // The TensorRT execution provider doesn't seem to support 'Dropout' with non-boolean mask output
  test.Run(OpTester::ExpectResult::kExpectSuccess, "", {kTensorrtExecutionProvider});
}

}  // namespace test
}  // namespace onnxruntime
