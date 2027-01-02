// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#ifndef ORT_MINIMAL_BUILD

#include "core/common/span_utils.h"
#include "core/framework/tensor.h"
#include "core/mlas/inc/mlas_q4.h"
#include "core/mlas/inc/mlas.h"
#include "core/session/inference_session.h"
#include "test/common/tensor_op_test_utils.h"
#include "test/unittest_util/framework_test_utils.h"
#include "test/providers/provider_test_utils.h"
#include "test/unittest_util/graph_transform_test_builder.h"
#include "test/util/include/default_providers.h"
#include "core/util/qmath.h"
#include "contrib_ops/cpu/quantization/dequantize_blockwise_bnb4.h"

#include <chrono>
#include <random>

#include "gtest/gtest.h"
#include "gmock/gmock.h"

namespace onnxruntime {
namespace test {

void QuantizeDequantizeBnb4(std::vector<float>& raw_vals,  // N X K
                            std::vector<uint8_t>& quant_vals,
                            std::vector<float>& absmax,
                            int32_t quant_type,
                            int32_t N,
                            int32_t K,
                            int32_t block_size) {
  OrtThreadPoolParams to;
  auto tp = concurrency::CreateThreadPool(&onnxruntime::Env::Default(), to,
                                          concurrency::ThreadPoolType::INTRA_OP);

  contrib::QuantizeBlockwiseBnb4<float>(
      quant_vals.data(),
      raw_vals.data(),
      absmax.data(),
      block_size,
      quant_type,
      N,
      K,
      tp.get());

  contrib::DequantizeBlockwiseBnb4<float>(
      raw_vals.data(),
      quant_vals.data(),
      absmax.data(),
      block_size,
      quant_type,
      N,
      K,
      tp.get());
}

// Runs the MatMulBnb4 op and compares against the reference result.
// When `execution_providers` is empty the test runs on the default (CPU) EP; otherwise each
// provider in the list is exercised separately (a fresh session per EP).
void RunTest(int64_t quant_type, int64_t M, int64_t N, int64_t K, int64_t block_size, bool use_float16,
             std::vector<std::unique_ptr<IExecutionProvider>>&& execution_providers = {}) {
  RandomValueGenerator random{1234};
  std::vector<float> input0_vals(random.Gaussian<float>(std::vector<int64_t>({M, K}), 0.0f, 0.25f));
  // quantizer expects transposed weights, N X K
  std::vector<float> input1_f_vals(random.Gaussian<float>(std::vector<int64_t>({N, K}), 0.0f, 0.25f));

  int64_t numel = N * K;
  int64_t quantized_numel = (numel + 1) / 2;
  int64_t total_block_count = (numel + block_size - 1) / block_size;
  std::vector<uint8_t> input1_vals(quantized_numel);
  std::vector<float> absmax(total_block_count);

  QuantizeDequantizeBnb4(input1_f_vals,
                         input1_vals,
                         absmax,
                         static_cast<int32_t>(quant_type),
                         static_cast<int32_t>(N),
                         static_cast<int32_t>(K),
                         static_cast<int32_t>(block_size));

  std::vector<float> expected_vals(M * N);
  for (int64_t m = 0; m < M; m++) {
    for (int64_t n = 0; n < N; n++) {
      float sum = 0.0f;
      for (int64_t k = 0; k < K; k++) {
        sum += input0_vals[m * K + k] * input1_f_vals[n * K + k];
      }
      expected_vals[m * N + n] = sum;
    }
  }

  // Builds a fresh OpTester and runs it against the given EP (nullptr => default CPU EP).
  auto build_and_run = [&](std::vector<std::unique_ptr<IExecutionProvider>>* eps) {
    OpTester test("MatMulBnb4", 1, kMSDomain);
    test.AddAttribute<int64_t>("K", K);
    test.AddAttribute<int64_t>("N", N);
    test.AddAttribute<int64_t>("block_size", block_size);
    test.AddAttribute<int64_t>("quant_type", quant_type);
    if (use_float16) {
      test.AddInput<MLFloat16>("A", {M, K}, ToFloat16(input0_vals), false);
      test.AddInput<uint8_t>("B", {quantized_numel}, input1_vals, true);
      test.AddInput<MLFloat16>("absmax", {total_block_count}, ToFloat16(absmax), true);
      test.AddOutput<MLFloat16>("Y", {M, N}, ToFloat16(expected_vals));
      test.SetOutputAbsErr("Y", 0.02f);
    } else {
      test.AddInput<float>("A", {M, K}, input0_vals, false);
      test.AddInput<uint8_t>("B", {quantized_numel}, input1_vals, true);
      test.AddInput<float>("absmax", {total_block_count}, absmax, true);
      test.AddOutput<float>("Y", {M, N}, expected_vals);
      if (eps != nullptr) {
        test.SetOutputAbsErr("Y", 0.02f);
      }
    }

    if (eps != nullptr) {
      test.Run(OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, eps);
    } else {
      test.Run();
    }
  };

  if (execution_providers.empty()) {
    build_and_run(nullptr);
  } else {
    for (auto& ep : execution_providers) {
      std::vector<std::unique_ptr<IExecutionProvider>> single_ep;
      single_ep.push_back(std::move(ep));
      build_and_run(&single_ep);
    }
  }
}

// Collects the compiled GPU execution providers (CUDA and/or WebGPU) so the shared tests below
// exercise each one that is available in the current build.
std::vector<std::unique_ptr<IExecutionProvider>> GetGpuExecutionProviders() {
  std::vector<std::unique_ptr<IExecutionProvider>> execution_providers;
#if defined(USE_CUDA)
  execution_providers.push_back(DefaultCudaExecutionProvider());
#endif
#if defined(USE_WEBGPU)
  execution_providers.push_back(DefaultWebGpuExecutionProvider());
#endif
  return execution_providers;
}

TEST(MatMulBnb4, RejectsUndersizedBQuantTensor) {
  // K=32, N=2 → numel=64, expected b_quant size = (64+1)/2 = 32
  // Provide only 4 bytes (valid for K=4, N=2) but claim K=32, N=2
  OpTester test("MatMulBnb4", 1, kMSDomain);
  test.AddAttribute<int64_t>("K", 32LL);
  test.AddAttribute<int64_t>("N", 2LL);
  test.AddAttribute<int64_t>("block_size", 32LL);
  test.AddAttribute<int64_t>("quant_type", 1LL);  // NF4

  test.AddInput<float>("A", {1, 32}, std::vector<float>(32, 0.0f));
  test.AddInput<uint8_t>("B", {4}, std::vector<uint8_t>(4, 0));  // too small
  test.AddInput<float>("absmax", {2}, std::vector<float>(2, 1.0f));
  test.AddOutput<float>("Y", {1, 2}, std::vector<float>(2, 0.0f));

  std::vector<std::unique_ptr<IExecutionProvider>> execution_providers;
  execution_providers.push_back(DefaultCpuExecutionProvider());
  test.Run(OpTester::ExpectResult::kExpectFailure, "b_quant tensor size", {}, nullptr, &execution_providers);
}

TEST(MatMulBnb4, RejectsUndersizedAbsmaxTensor) {
  // K=32, N=2, block_size=32 → numel=64, expected absmax size = (64+32-1)/32 = 2
  // Provide only 1 absmax element
  int64_t K = 32, N = 2, block_size = 32;
  int64_t numel = K * N;
  int64_t quantized_numel = (numel + 1) / 2;

  OpTester test("MatMulBnb4", 1, kMSDomain);
  test.AddAttribute<int64_t>("K", K);
  test.AddAttribute<int64_t>("N", N);
  test.AddAttribute<int64_t>("block_size", block_size);
  test.AddAttribute<int64_t>("quant_type", 1LL);  // NF4

  test.AddInput<float>("A", {1, K}, std::vector<float>(K, 0.0f));
  test.AddInput<uint8_t>("B", {quantized_numel}, std::vector<uint8_t>(quantized_numel, 0));
  test.AddInput<float>("absmax", {1}, std::vector<float>(1, 1.0f));  // too small
  test.AddOutput<float>("Y", {1, N}, std::vector<float>(N, 0.0f));

  std::vector<std::unique_ptr<IExecutionProvider>> execution_providers;
  execution_providers.push_back(DefaultCpuExecutionProvider());
  test.Run(OpTester::ExpectResult::kExpectFailure, "absmax tensor size", {}, nullptr, &execution_providers);
}

#if defined(USE_CUDA)
TEST(MatMulBnb4, RejectsUndersizedBQuantTensorCuda) {
  OpTester test("MatMulBnb4", 1, kMSDomain);
  test.AddAttribute<int64_t>("K", 32LL);
  test.AddAttribute<int64_t>("N", 2LL);
  test.AddAttribute<int64_t>("block_size", 32LL);
  test.AddAttribute<int64_t>("quant_type", 1LL);  // NF4

  test.AddInput<float>("A", {1, 32}, std::vector<float>(32, 0.0f));
  test.AddInput<uint8_t>("B", {4}, std::vector<uint8_t>(4, 0));  // too small
  test.AddInput<float>("absmax", {2}, std::vector<float>(2, 1.0f));
  test.AddOutput<float>("Y", {1, 2}, std::vector<float>(2, 0.0f));

  std::vector<std::unique_ptr<IExecutionProvider>> execution_providers;
  execution_providers.push_back(DefaultCudaExecutionProvider());
  test.Run(OpTester::ExpectResult::kExpectFailure, "b_quant tensor size", {}, nullptr, &execution_providers);
}

TEST(MatMulBnb4, RejectsUndersizedAbsmaxTensorCuda) {
  int64_t K = 32, N = 2, block_size = 32;
  int64_t numel = K * N;
  int64_t quantized_numel = (numel + 1) / 2;

  OpTester test("MatMulBnb4", 1, kMSDomain);
  test.AddAttribute<int64_t>("K", K);
  test.AddAttribute<int64_t>("N", N);
  test.AddAttribute<int64_t>("block_size", block_size);
  test.AddAttribute<int64_t>("quant_type", 1LL);  // NF4

  test.AddInput<float>("A", {1, K}, std::vector<float>(K, 0.0f));
  test.AddInput<uint8_t>("B", {quantized_numel}, std::vector<uint8_t>(quantized_numel, 0));
  test.AddInput<float>("absmax", {1}, std::vector<float>(1, 1.0f));  // too small
  test.AddOutput<float>("Y", {1, N}, std::vector<float>(N, 0.0f));

  std::vector<std::unique_ptr<IExecutionProvider>> execution_providers;
  execution_providers.push_back(DefaultCudaExecutionProvider());
  test.Run(OpTester::ExpectResult::kExpectFailure, "absmax tensor size", {}, nullptr, &execution_providers);
}

// N * K is not a multiple of the 1024-value dequantization tile, and N is not a multiple of the
// 4 rows per block of the fused GEMV (M == 1), so both kernels have threads past the end of absmax.
TEST(MatMulBnb4, PartialTileCuda) {
  for (auto qt : {0, 1}) {
    for (int64_t M : {1, 2}) {
      for (bool use_float16 : {false, true}) {
        std::vector<std::unique_ptr<IExecutionProvider>> execution_providers;
        execution_providers.push_back(DefaultCudaExecutionProvider());
        RunTest(qt, M, /*N*/ 17, /*K*/ 64, /*block_size*/ 64, use_float16, std::move(execution_providers));

        execution_providers.clear();
        execution_providers.push_back(DefaultCudaExecutionProvider());
        RunTest(qt, M, /*N*/ 5, /*K*/ 256, /*block_size*/ 256, use_float16, std::move(execution_providers));
      }
    }
  }
}
#endif

TEST(MatMulBnb4, DISABLED_Float32) {
  for (auto qt : {0, 1}) {
    for (auto M : {1, 2, 100}) {
      for (auto N : {1, 2, 32, 288}) {
        for (auto K : {16, 32, 64, 128, 256, 1024, 93, 1234}) {
          for (auto block_size : {16, 32, 64, 128}) {
            // Runs on the compiled GPU EPs (CUDA/WebGPU) when available, otherwise the default CPU EP.
            RunTest(qt, M, N, K, block_size, false, GetGpuExecutionProviders());
          }
        }
      }
    }
  }
}

#if defined(USE_CUDA) || defined(USE_WEBGPU)
TEST(MatMulBnb4, Float16) {
  for (auto qt : {0, 1}) {
    for (auto M : {1, 2, 100}) {
      for (auto N : {1, 2, 32, 288}) {
        for (auto K : {16, 32, 64, 128, 256, 1024, 93, 1234}) {
          for (auto block_size : {16, 32, 64, 128}) {
            RunTest(qt, M, N, K, block_size, true, GetGpuExecutionProviders());
          }
        }
      }
    }
  }
}
#endif

}  // namespace test
}  // namespace onnxruntime

#endif  // ORT_MINIMAL_BUILD
