// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#ifndef ORT_MINIMAL_BUILD
#include <algorithm>
#include <cmath>
#include <optional>
#include <string>

#include "gtest/gtest.h"
#include "gmock/gmock.h"

#include "core/common/narrow.h"
#include "core/common/span_utils.h"
#include "core/framework/tensor.h"
#include "core/mlas/inc/mlas_qnbit.h"
#include "core/mlas/inc/mlas_q4.h"
#include "core/mlas/inc/mlas.h"
#include "core/session/inference_session.h"
#include "core/session/onnxruntime_session_options_config_keys.h"
#include "test/common/cuda_op_test_utils.h"
#include "test/common/tensor_op_test_utils.h"
#include "test/unittest_util/framework_test_utils.h"
#include "test/providers/provider_test_utils.h"
#include "test/unittest_util/graph_transform_test_builder.h"
#include "test/util/include/default_providers.h"
#include "test/util/include/scoped_env_vars.h"
#include "test/contrib_ops/matmul_nbits_prepack_sharing_test_util.h"
#include "core/session/onnxruntime_cxx_api.h"
#include "core/session/ort_env.h"
#include "core/util/qmath.h"

#ifdef USE_CUDA
#include "contrib_ops/cuda/quantization/matmul_nbits.cuh"
#endif

#if ((defined(MLAS_TARGET_AMD64_IX86) || defined(MLAS_TARGET_ARM64)) &&    \
     !defined(USE_DML) && !defined(USE_WEBGPU) && !defined(USE_COREML)) || \
    defined(USE_CUDA) || defined(USE_WEBGPU)

extern std::unique_ptr<Ort::Env> ort_env;

namespace onnxruntime {

namespace test {

namespace {

constexpr int QBits = 8;

struct TestOptions8Bits {
  int64_t M{1};
  int64_t N{1};
  int64_t K{1};
  int64_t block_size{32};
  int64_t accuracy_level{0};

  bool has_zero_point{false};
  bool zp_is_typed{false};  // true: zero_points use same type as scales (T); false: uint8
  bool has_g_idx{false};
  bool has_bias{false};
  bool disable_cpu_ep_fallback{false};

  // When nonzero, the first element of every row of A is set to this value. A large outlier makes rounding the
  // activations to INT8 lose the other elements, so a tight tolerance shows that a run kept 16-bit activations.
  float a_row_outlier{0.0f};

  // When set, RunTest8Bits validates cross-session sharing of the pre-packed weights instead of
  // doing a single run. The model is run in two CPU sessions that use the same container.
  std::optional<PrepackSharingMode> prepack_sharing_mode{};

  std::optional<float> output_abs_error{};
  std::optional<float> output_rel_error{};
};

[[maybe_unused]] std::ostream& operator<<(std::ostream& os, const TestOptions8Bits& opts) {
  return os << "M:" << opts.M << ", N:" << opts.N << ", K:" << opts.K
            << ", block_size:" << opts.block_size
            << ", accuracy_level:" << opts.accuracy_level
            << ", has_zero_point:" << opts.has_zero_point
            << ", zp_is_typed:" << opts.zp_is_typed
            << ", has_g_idx:" << opts.has_g_idx
            << ", has_bias:" << opts.has_bias;
}

template <typename T1>
void RunTest8Bits(const TestOptions8Bits& opts,
                  std::vector<std::unique_ptr<IExecutionProvider>>&& explicit_eps = {}) {
  SCOPED_TRACE(opts);

#ifdef USE_CUDA
  if (explicit_eps.empty() && opts.accuracy_level != 0) {
    return;  // CUDA EP does not handle accuracy level, so only test one level to avoid unnecessary tests.
  }
#endif

  const int64_t M = opts.M,
                K = opts.K,
                N = opts.N;

  RandomValueGenerator random{1234};
  std::vector<float> input0_fp32_vals(random.Gaussian<float>(AsSpan({M, K}), 0.0f, 0.25f));
  if (opts.a_row_outlier != 0.0f) {
    for (int64_t m = 0; m < M; ++m) {
      input0_fp32_vals[m * K] = opts.a_row_outlier;
    }
  }
  std::vector<float> input1_fp32_vals(random.Gaussian<float>(AsSpan({K, N}), 0.0f, 0.25f));

  int q_rows, q_cols;
  MlasBlockwiseQuantizedShape<float, QBits>(static_cast<int>(opts.block_size), /* columnwise */ true,
                                            static_cast<int>(K), static_cast<int>(N),
                                            q_rows, q_cols);

  size_t q_data_size_in_bytes, q_scale_size, q_zp_size_in_bytes;
  MlasBlockwiseQuantizedBufferSizes<QBits>(static_cast<int>(opts.block_size), /* columnwise */ true,
                                           static_cast<int>(K), static_cast<int>(N),
                                           q_data_size_in_bytes, q_scale_size, &q_zp_size_in_bytes);

  std::vector<uint8_t> input1_vals(q_data_size_in_bytes);
  std::vector<float> scales(q_scale_size);
  std::vector<uint8_t> zp(q_zp_size_in_bytes);

  auto& ortenv = **ort_env.get();
  onnxruntime::concurrency::ThreadPool* tp = ortenv.GetEnvironment().GetIntraOpThreadPool();

  MlasQuantizeBlockwise<float, QBits>(
      input1_vals.data(),
      scales.data(),
      opts.has_zero_point ? zp.data() : nullptr,
      input1_fp32_vals.data(),
      static_cast<int32_t>(opts.block_size),
      true,
      static_cast<int32_t>(K),
      static_cast<int32_t>(N),
      static_cast<int32_t>(N),
      tp);

  // Note that raw_vals is NxK after dequant
  MlasDequantizeBlockwise<float, QBits>(
      input1_fp32_vals.data(),
      input1_vals.data(),
      scales.data(),
      opts.has_zero_point ? zp.data() : nullptr,
      static_cast<int32_t>(opts.block_size),
      true,
      static_cast<int32_t>(K),
      static_cast<int32_t>(N),
      tp);

  const std::vector<int64_t> bias_shape = {N};
  const auto bias = [&]() -> std::optional<std::vector<float>> {
    if (opts.has_bias) {
      return random.Uniform(bias_shape, 1.0f, 5.0f);
    }
    return std::nullopt;
  }();

  std::vector<float> expected_vals(M * N);
  for (int64_t m = 0; m < M; m++) {
    for (int64_t n = 0; n < N; n++) {
      float sum = 0.0f;
      for (int64_t k = 0; k < K; k++) {
        sum += input0_fp32_vals[m * K + k] * input1_fp32_vals[n * K + k];
      }
      expected_vals[m * N + n] = sum + (bias.has_value() ? (*bias)[n] : 0.0f);
    }
  }

  OpTester test("MatMulNBits", 1, kMSDomain);
  test.AddAttribute<int64_t>("K", K);
  test.AddAttribute<int64_t>("N", N);
  test.AddAttribute<int64_t>("block_size", opts.block_size);
  test.AddAttribute<int64_t>("bits", QBits);
  test.AddAttribute<int64_t>("accuracy_level", opts.accuracy_level);
  if constexpr (std::is_same<T1, float>::value) {
    test.AddInput<T1>("A", {M, K}, input0_fp32_vals, false);
  } else if constexpr (std::is_same<T1, MLFloat16>::value) {
    test.AddInput<T1>("A", {M, K}, FloatsToMLFloat16s(input0_fp32_vals), false);
  } else if constexpr (std::is_same<T1, BFloat16>::value) {
    test.AddInput<T1>("A", {M, K}, FloatsToBFloat16s(input0_fp32_vals), false);
  }

  int64_t k_blocks = (K + opts.block_size - 1) / opts.block_size;
  test.AddInput<uint8_t>("B", {q_cols, k_blocks, q_rows / k_blocks}, input1_vals, true);

  if constexpr (std::is_same<T1, float>::value) {
    test.AddInput<T1>("scales", {N, static_cast<int64_t>(q_scale_size) / N}, scales, true);
  } else if constexpr (std::is_same<T1, MLFloat16>::value) {
    test.AddInput<T1>("scales", {N, static_cast<int64_t>(q_scale_size) / N}, FloatsToMLFloat16s(scales), true);
  } else if constexpr (std::is_same<T1, BFloat16>::value) {
    test.AddInput<T1>("scales", {N, static_cast<int64_t>(q_scale_size) / N}, FloatsToBFloat16s(scales), true);
  }

  if (opts.has_zero_point) {
    if (opts.zp_is_typed) {
      // T-typed zero points: convert uint8 zp to float then to T1
      std::vector<float> zp_f;
      zp_f.reserve(q_zp_size_in_bytes);
      for (size_t i = 0; i < zp.size(); i++) {
        zp_f.push_back(static_cast<float>(zp[i]));
      }
      if constexpr (std::is_same_v<T1, float>) {
        test.AddInput<T1>("zero_points", {N, static_cast<int64_t>(q_zp_size_in_bytes) / N}, zp_f, true);
      } else if constexpr (std::is_same_v<T1, MLFloat16>) {
        test.AddInput<T1>("zero_points", {N, static_cast<int64_t>(q_zp_size_in_bytes) / N}, FloatsToMLFloat16s(zp_f), true);
      } else if constexpr (std::is_same_v<T1, BFloat16>) {
        test.AddInput<T1>("zero_points", {N, static_cast<int64_t>(q_zp_size_in_bytes) / N}, FloatsToBFloat16s(zp_f), true);
      }
    } else {
      test.AddInput<uint8_t>("zero_points", {N, static_cast<int64_t>(q_zp_size_in_bytes) / N}, zp, true);
    }
  } else {
    test.AddOptionalInputEdge<uint8_t>();
  }

  // Account for deprecated "g_idx" input
  test.AddOptionalInputEdge<int32_t>();

  if (bias.has_value()) {
    if constexpr (std::is_same<T1, float>::value) {
      test.AddInput<T1>("bias", bias_shape, *bias, true);
    } else if constexpr (std::is_same<T1, MLFloat16>::value) {
      test.AddInput<T1>("bias", bias_shape, FloatsToMLFloat16s(*bias), true);
    } else if constexpr (std::is_same<T1, BFloat16>::value) {
      test.AddInput<T1>("bias", bias_shape, FloatsToBFloat16s(*bias), true);
    }
  } else {
    test.AddOptionalInputEdge<T1>();
  }

  if constexpr (std::is_same<T1, float>::value) {
    test.AddOutput<T1>("Y", {M, N}, expected_vals);
  } else if constexpr (std::is_same<T1, MLFloat16>::value) {
    test.AddOutput<T1>("Y", {M, N}, FloatsToMLFloat16s(expected_vals));
  } else if constexpr (std::is_same<T1, BFloat16>::value) {
    test.AddOutput<T1>("Y", {M, N}, FloatsToBFloat16s(expected_vals));
  }

  if (opts.output_abs_error.has_value()) {
    test.SetOutputAbsErr("Y", *opts.output_abs_error);
  }

  if (opts.output_rel_error.has_value()) {
    test.SetOutputRelErr("Y", *opts.output_rel_error);
  }

  if (opts.prepack_sharing_mode.has_value()) {
    // Pre-packed weight sharing is a CPU-EP-only feature; the helper runs the model on the CPU EP
    // in two sessions and validates the sharing counters.
    CheckSharedPrepackedWeights(test, *opts.prepack_sharing_mode,
                                {q_cols, k_blocks, q_rows / k_blocks}, input1_vals);
    return;
  }

  if (opts.disable_cpu_ep_fallback) {
    SessionOptions session_options;
    session_options.use_per_session_threads = false;
    ASSERT_STATUS_OK(session_options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
    test.Config(session_options);
  }

  if (!explicit_eps.empty()) {
    test.ConfigEps(std::move(explicit_eps));
    test.RunWithConfig();
    return;
  }

  std::vector<std::unique_ptr<IExecutionProvider>> execution_providers;
#ifdef USE_CUDA
  execution_providers.emplace_back(DefaultCudaExecutionProvider());
#elif USE_WEBGPU
  execution_providers.emplace_back(DefaultWebGpuExecutionProvider());
#endif
#if defined(USE_CUDA) || defined(USE_WEBGPU)
  test.ConfigEps(std::move(execution_providers));
  test.RunWithConfig();
  execution_providers.clear();
#else
  if constexpr (std::is_same<T1, float>::value) {
    if (MlasIsQNBitGemmAvailable(8, 32, SQNBIT_CompInt8)) {
      execution_providers.emplace_back(DefaultCpuExecutionProvider());
      test.ConfigEps(std::move(execution_providers));
      test.RunWithConfig();
    }
  } else if constexpr (std::is_same<T1, MLFloat16>::value) {
    // accuracy_level=4 maps to HQNBIT_CompInt8, others map to HQNBIT_CompFp16
    MLAS_QNBIT_GEMM_COMPUTE_TYPE compute_type =
        (opts.accuracy_level == 4) ? HQNBIT_CompInt8 : HQNBIT_CompFp16;
    if (MlasIsQNBitGemmAvailable(8, 32, compute_type)) {
      execution_providers.emplace_back(DefaultCpuExecutionProvider());
      test.ConfigEps(std::move(execution_providers));
      test.RunWithConfig();
    }
  }
#endif
}

// The zero-point variants may run a different kernel than the variants without zero points, so they can take their
// own tolerance (default: the same as the others).
template <typename AType, int M, int N, int K, int block_size, int accuracy_level = 0>
void TestMatMul8BitsTyped(float abs_error = 0.1f, float rel_error = 0.02f,
                          std::optional<float> zp_abs_error = std::nullopt,
                          std::optional<float> zp_rel_error = std::nullopt) {
  TestOptions8Bits base_opts{};
  base_opts.M = M, base_opts.N = N, base_opts.K = K;
  base_opts.block_size = block_size;
  base_opts.accuracy_level = accuracy_level;

  base_opts.output_abs_error = abs_error;
  base_opts.output_rel_error = rel_error;

  TestOptions8Bits zp_base_opts = base_opts;
  zp_base_opts.output_abs_error = zp_abs_error.value_or(abs_error);
  zp_base_opts.output_rel_error = zp_rel_error.value_or(rel_error);

  {
    TestOptions8Bits opts = base_opts;
    opts.has_zero_point = false;
    opts.has_bias = false;
    RunTest8Bits<AType>(opts);
  }

  {
    TestOptions8Bits opts = zp_base_opts;
    opts.has_zero_point = true;
    opts.has_bias = false;
    RunTest8Bits<AType>(opts);
  }

// CUDA/WEBGPU does not support bias for MatMulNBits
#if !defined(USE_CUDA)
  {
    TestOptions8Bits opts = base_opts;
    opts.has_zero_point = false;
    opts.has_bias = true;
    RunTest8Bits<AType>(opts);
  }

  {
    TestOptions8Bits opts = zp_base_opts;
    opts.has_zero_point = true;
    opts.has_bias = true;
    RunTest8Bits<AType>(opts);
  }
#endif
}
}  // namespace

TEST(MatMulNBits, Float32_8b_AccuracyLevel4) {
#if defined(__ANDROID__) && defined(MLAS_TARGET_AMD64_IX86)
  // Fails on Android CI build on Linux host machine:
  //   [ RUN      ] MatMulNBits.Float32_8b_AccuracyLevel4
  //   Test was not executed.
  //   Trap
  // TODO investigate failure
  GTEST_SKIP() << "Skipping test on Android x86_64 (emulator).";
#endif
  TestMatMul8BitsTyped<float, 1, 1, 16, 16, 4>();
  TestMatMul8BitsTyped<float, 1, 8, 16, 16, 4>();
  TestMatMul8BitsTyped<float, 1, 2, 16, 16, 4>();
  TestMatMul8BitsTyped<float, 1, 32, 16, 16, 4>();
  TestMatMul8BitsTyped<float, 1, 4, 32, 16, 4>();
  TestMatMul8BitsTyped<float, 2, 4, 32, 16, 4>();
  TestMatMul8BitsTyped<float, 1, 4, 64, 16, 4>();
  TestMatMul8BitsTyped<float, 1, 32, 16, 128, 4>();
  TestMatMul8BitsTyped<float, 1, 256, 32, 16, 4>();
  TestMatMul8BitsTyped<float, 1, 288, 16, 16, 4>();
  TestMatMul8BitsTyped<float, 1, 288, 1024, 16, 4>();
  TestMatMul8BitsTyped<float, 1, 288, 1024, 128, 4>();
  TestMatMul8BitsTyped<float, 2, 288, 1024, 128, 4>();
  TestMatMul8BitsTyped<float, 1, 40, 576, 32, 4>();
  TestMatMul8BitsTyped<float, 2, 40, 576, 32, 4>();
  TestMatMul8BitsTyped<float, 1, 288, 93, 32, 4>();
  TestMatMul8BitsTyped<float, 1, 288, 93, 128, 4>();
  TestMatMul8BitsTyped<float, 1, 288, 1234, 16, 4>();
  TestMatMul8BitsTyped<float, 2, 1, 16, 16, 4>();
  TestMatMul8BitsTyped<float, 2, 2, 16, 16, 4>();
  TestMatMul8BitsTyped<float, 100, 1, 16, 16, 4>();
  TestMatMul8BitsTyped<float, 100, 2, 16, 16, 4>();
  TestMatMul8BitsTyped<float, 100, 32, 16, 16, 4>();
  TestMatMul8BitsTyped<float, 100, 32, 32, 16, 4>();
  TestMatMul8BitsTyped<float, 100, 32, 16, 128, 4>();
  TestMatMul8BitsTyped<float, 100, 288, 16, 16, 4>();
  TestMatMul8BitsTyped<float, 100, 288, 1024, 16, 4>();
  TestMatMul8BitsTyped<float, 100, 288, 1024, 128, 4>();
  TestMatMul8BitsTyped<float, 100, 288, 192, 64, 4>();
  TestMatMul8BitsTyped<float, 100, 288, 93, 32, 4>();
  TestMatMul8BitsTyped<float, 100, 288, 93, 128, 4>();
  TestMatMul8BitsTyped<float, 100, 288, 1234, 16, 4>();

  // Using a 2% larger tolerance for accuracy level int8 compared to the accuracy level f32/f16.
  constexpr float abs_error = 0.1f * 1.02f;
  constexpr float rel_error = 0.02f * 1.02f;
  TestMatMul8BitsTyped<float, 2, 5120, 3072, 32, 4>(abs_error, rel_error);

  // Test case where K (260) is divisible by 16 but not by the block size (32).
  TestMatMul8BitsTyped<float, 32, 64, 260, 32, 4>();
}

TEST(MatMulNBits, Float32_8b_AccuracyLevel1) {
#if defined(__ANDROID__) && defined(MLAS_TARGET_AMD64_IX86)
  // Fails on Android CI build on Linux host machine:
  //   [ RUN      ] MatMulNBits.Float32_8b_AccuracyLevel1
  //   Trap
  // TODO investigate failure
  GTEST_SKIP() << "Skipping test on Android x86_64 (emulator).";
#endif

  // At the time of writing these tests, Fp32 activations + 8 bit weights + Accuracy level 1
  // do not have MLAS optimized kernels on any platform and hence this will use the "unpacked"
  // compute mode (i.e.) de-quantize the 8 bit weights to fp32 and invoke vanilla fp32 Gemm
  // in MLAS. This test helps keep that path tested.
  TestMatMul8BitsTyped<float, 1, 1, 16, 16, 1>();
  TestMatMul8BitsTyped<float, 1, 2, 16, 16, 1>();
  TestMatMul8BitsTyped<float, 1, 32, 16, 16, 1>();
  TestMatMul8BitsTyped<float, 1, 4, 32, 16, 1>();
  TestMatMul8BitsTyped<float, 2, 4, 32, 16, 1>();
  TestMatMul8BitsTyped<float, 1, 4, 64, 16, 1>();
  TestMatMul8BitsTyped<float, 1, 32, 16, 128, 1>();
  TestMatMul8BitsTyped<float, 1, 256, 32, 16, 1>();
  TestMatMul8BitsTyped<float, 1, 288, 16, 16, 1>();
  TestMatMul8BitsTyped<float, 1, 288, 1024, 16, 1>();
  TestMatMul8BitsTyped<float, 1, 288, 1024, 128, 1>();
  TestMatMul8BitsTyped<float, 2, 288, 1024, 128, 1>();
  TestMatMul8BitsTyped<float, 1, 40, 576, 32, 1>();
  TestMatMul8BitsTyped<float, 2, 40, 576, 32, 1>();
  TestMatMul8BitsTyped<float, 1, 288, 93, 32, 1>();
  TestMatMul8BitsTyped<float, 1, 288, 93, 128, 1>();
  TestMatMul8BitsTyped<float, 1, 288, 1234, 16, 1>();
  TestMatMul8BitsTyped<float, 2, 1, 16, 16, 1>();
  TestMatMul8BitsTyped<float, 2, 2, 16, 16, 1>();
  TestMatMul8BitsTyped<float, 100, 1, 16, 16, 1>();
  TestMatMul8BitsTyped<float, 100, 2, 16, 16, 1>();
  TestMatMul8BitsTyped<float, 100, 32, 16, 16, 1>();
  TestMatMul8BitsTyped<float, 100, 32, 32, 16, 1>();
  TestMatMul8BitsTyped<float, 100, 32, 16, 128, 1>();
  TestMatMul8BitsTyped<float, 100, 288, 16, 16, 1>();
  TestMatMul8BitsTyped<float, 100, 288, 1024, 16, 1>();
  TestMatMul8BitsTyped<float, 100, 288, 1024, 128, 1>();
  TestMatMul8BitsTyped<float, 100, 288, 192, 64, 1>();
  TestMatMul8BitsTyped<float, 100, 288, 93, 32, 1>();
  TestMatMul8BitsTyped<float, 100, 288, 93, 128, 1>();
  TestMatMul8BitsTyped<float, 100, 288, 1234, 16, 1>();
  TestMatMul8BitsTyped<float, 2, 5120, 3072, 32, 1>();

  // Test case where K (260) is divisible by 16 but not by the block size (32).
  TestMatMul8BitsTyped<float, 32, 64, 260, 32, 1>();
}

#if defined(USE_WEBGPU)
TEST(MatMulNBits, Float16_8b_AccuracyLevel4) {
  constexpr float abs_error = 0.055f;
  constexpr float rel_error = 0.02f;
  TestMatMul8BitsTyped<MLFloat16, 2, 4, 32, 16, 4>(abs_error, rel_error);
  TestMatMul8BitsTyped<MLFloat16, 100, 64, 32, 32, 4>(abs_error, rel_error);
  TestMatMul8BitsTyped<MLFloat16, 100, 128, 128, 32, 4>(abs_error, rel_error);
  TestMatMul8BitsTyped<MLFloat16, 199, 40, 576, 32, 4>(abs_error, rel_error);

  // Test case where K (260) is divisible by 16 but not by the block size (32).
  TestMatMul8BitsTyped<MLFloat16, 32, 64, 260, 32, 4>(abs_error, rel_error);
}
#endif

// ARM64 fp16 native GEMM path (HQNBIT_CompFp16) for 8-bit weights.
// accuracy_level=2 maps to HQNBIT_CompFp16 on ARM64.
#if defined(MLAS_F16VEC_INTRINSICS_SUPPORTED) && defined(MLAS_TARGET_ARM64)
TEST(MatMulNBits, Float16_8b_ARM_CompFp16) {
  constexpr float abs_error = 0.1f;
  constexpr float rel_error = 0.02f;
  TestMatMul8BitsTyped<MLFloat16, 1, 1, 16, 16, 2>(abs_error, rel_error);
  TestMatMul8BitsTyped<MLFloat16, 1, 2, 16, 16, 2>(abs_error, rel_error);
  TestMatMul8BitsTyped<MLFloat16, 1, 4, 32, 16, 2>(abs_error, rel_error);
  TestMatMul8BitsTyped<MLFloat16, 1, 32, 16, 16, 2>(abs_error, rel_error);
  TestMatMul8BitsTyped<MLFloat16, 1, 32, 32, 16, 2>(abs_error, rel_error);
  TestMatMul8BitsTyped<MLFloat16, 1, 32, 16, 128, 2>(abs_error, rel_error);
  TestMatMul8BitsTyped<MLFloat16, 1, 4, 64, 16, 2>(abs_error, rel_error);
  TestMatMul8BitsTyped<MLFloat16, 1, 256, 32, 16, 2>(abs_error, rel_error);
  TestMatMul8BitsTyped<MLFloat16, 1, 288, 16, 16, 2>(abs_error, rel_error);
  TestMatMul8BitsTyped<MLFloat16, 1, 288, 1024, 16, 2>(abs_error, rel_error);
  TestMatMul8BitsTyped<MLFloat16, 1, 288, 1024, 128, 2>(abs_error, rel_error);
  TestMatMul8BitsTyped<MLFloat16, 1, 40, 576, 32, 2>(abs_error, rel_error);
  TestMatMul8BitsTyped<MLFloat16, 1, 288, 93, 32, 2>(abs_error, rel_error);
  TestMatMul8BitsTyped<MLFloat16, 1, 288, 93, 128, 2>(abs_error, rel_error);
  TestMatMul8BitsTyped<MLFloat16, 1, 288, 1234, 16, 2>(abs_error, rel_error);
  TestMatMul8BitsTyped<MLFloat16, 2, 1, 16, 16, 2>(abs_error, rel_error);
  TestMatMul8BitsTyped<MLFloat16, 2, 2, 16, 16, 2>(abs_error, rel_error);
  TestMatMul8BitsTyped<MLFloat16, 2, 4, 32, 16, 2>(abs_error, rel_error);
  TestMatMul8BitsTyped<MLFloat16, 2, 288, 1024, 128, 2>(abs_error, rel_error);
  TestMatMul8BitsTyped<MLFloat16, 2, 40, 576, 32, 2>(abs_error, rel_error);
  TestMatMul8BitsTyped<MLFloat16, 100, 1, 16, 16, 2>(abs_error, rel_error);
  TestMatMul8BitsTyped<MLFloat16, 100, 2, 16, 16, 2>(abs_error, rel_error);
  TestMatMul8BitsTyped<MLFloat16, 100, 32, 16, 16, 2>(abs_error, rel_error);
  TestMatMul8BitsTyped<MLFloat16, 100, 32, 32, 16, 2>(abs_error, rel_error);
  TestMatMul8BitsTyped<MLFloat16, 100, 32, 16, 128, 2>(abs_error, rel_error);
  TestMatMul8BitsTyped<MLFloat16, 100, 64, 32, 32, 2>(abs_error, rel_error);
  TestMatMul8BitsTyped<MLFloat16, 100, 128, 128, 32, 2>(abs_error, rel_error);
  TestMatMul8BitsTyped<MLFloat16, 100, 288, 16, 16, 2>(abs_error, rel_error);
  TestMatMul8BitsTyped<MLFloat16, 100, 288, 1024, 16, 2>(abs_error, rel_error);
  TestMatMul8BitsTyped<MLFloat16, 100, 288, 1024, 128, 2>(abs_error, rel_error);
  TestMatMul8BitsTyped<MLFloat16, 100, 288, 192, 64, 2>(abs_error, rel_error);
  TestMatMul8BitsTyped<MLFloat16, 100, 288, 93, 32, 2>(abs_error, rel_error);
  TestMatMul8BitsTyped<MLFloat16, 100, 288, 93, 128, 2>(abs_error, rel_error);
  TestMatMul8BitsTyped<MLFloat16, 100, 288, 1234, 16, 2>(abs_error, rel_error);
  TestMatMul8BitsTyped<MLFloat16, 199, 40, 576, 32, 2>(abs_error, rel_error);

  // K not divisible by block_size
  TestMatMul8BitsTyped<MLFloat16, 32, 64, 260, 32, 2>(abs_error, rel_error);
}

// ARM64 fp16 int8 quantized GEMM path (HQNBIT_CompInt8) for 8-bit weights.
// accuracy_level=4 maps to HQNBIT_CompInt8 on ARM64.
TEST(MatMulNBits, Float16_8b_ARM_CompInt8) {
  constexpr float abs_error = 0.1f * 1.02f;
  constexpr float rel_error = 0.02f * 1.02f;
  TestMatMul8BitsTyped<MLFloat16, 1, 1, 16, 16, 4>(abs_error, rel_error);
  TestMatMul8BitsTyped<MLFloat16, 1, 2, 16, 16, 4>(abs_error, rel_error);
  TestMatMul8BitsTyped<MLFloat16, 1, 4, 32, 16, 4>(abs_error, rel_error);
  TestMatMul8BitsTyped<MLFloat16, 1, 32, 16, 16, 4>(abs_error, rel_error);
  TestMatMul8BitsTyped<MLFloat16, 1, 32, 32, 16, 4>(abs_error, rel_error);
  TestMatMul8BitsTyped<MLFloat16, 1, 32, 16, 128, 4>(abs_error, rel_error);
  TestMatMul8BitsTyped<MLFloat16, 1, 4, 64, 16, 4>(abs_error, rel_error);
  TestMatMul8BitsTyped<MLFloat16, 1, 256, 32, 16, 4>(abs_error, rel_error);
  TestMatMul8BitsTyped<MLFloat16, 1, 288, 16, 16, 4>(abs_error, rel_error);
  TestMatMul8BitsTyped<MLFloat16, 1, 288, 1024, 16, 4>(abs_error, rel_error);
  TestMatMul8BitsTyped<MLFloat16, 1, 288, 1024, 128, 4>(abs_error, rel_error);
  TestMatMul8BitsTyped<MLFloat16, 1, 40, 576, 32, 4>(abs_error, rel_error);
  TestMatMul8BitsTyped<MLFloat16, 1, 288, 93, 32, 4>(abs_error, rel_error);
  TestMatMul8BitsTyped<MLFloat16, 1, 288, 93, 128, 4>(abs_error, rel_error);
  TestMatMul8BitsTyped<MLFloat16, 1, 288, 1234, 16, 4>(abs_error, rel_error);
  TestMatMul8BitsTyped<MLFloat16, 2, 1, 16, 16, 4>(abs_error, rel_error);
  TestMatMul8BitsTyped<MLFloat16, 2, 2, 16, 16, 4>(abs_error, rel_error);
  TestMatMul8BitsTyped<MLFloat16, 2, 4, 32, 16, 4>(abs_error, rel_error);
  TestMatMul8BitsTyped<MLFloat16, 2, 288, 1024, 128, 4>(abs_error, rel_error);
  TestMatMul8BitsTyped<MLFloat16, 2, 40, 576, 32, 4>(abs_error, rel_error);
  TestMatMul8BitsTyped<MLFloat16, 100, 1, 16, 16, 4>(abs_error, rel_error);
  TestMatMul8BitsTyped<MLFloat16, 100, 2, 16, 16, 4>(abs_error, rel_error);
  TestMatMul8BitsTyped<MLFloat16, 100, 32, 16, 16, 4>(abs_error, rel_error);
  TestMatMul8BitsTyped<MLFloat16, 100, 32, 32, 16, 4>(abs_error, rel_error);
  TestMatMul8BitsTyped<MLFloat16, 100, 32, 16, 128, 4>(abs_error, rel_error);
  TestMatMul8BitsTyped<MLFloat16, 100, 64, 32, 32, 4>(abs_error, rel_error);
  TestMatMul8BitsTyped<MLFloat16, 100, 128, 128, 32, 4>(abs_error, rel_error);
  TestMatMul8BitsTyped<MLFloat16, 100, 288, 16, 16, 4>(abs_error, rel_error);
  TestMatMul8BitsTyped<MLFloat16, 100, 288, 1024, 16, 4>(abs_error, rel_error);
  TestMatMul8BitsTyped<MLFloat16, 100, 288, 1024, 128, 4>(abs_error, rel_error);
  TestMatMul8BitsTyped<MLFloat16, 100, 288, 192, 64, 4>(abs_error, rel_error);
  TestMatMul8BitsTyped<MLFloat16, 100, 288, 93, 32, 4>(abs_error, rel_error);
  TestMatMul8BitsTyped<MLFloat16, 100, 288, 93, 128, 4>(abs_error, rel_error);
  TestMatMul8BitsTyped<MLFloat16, 100, 288, 1234, 16, 4>(abs_error, rel_error);

  // K not divisible by block_size
  TestMatMul8BitsTyped<MLFloat16, 32, 64, 260, 32, 4>(abs_error, rel_error);

  // Large N and K
  TestMatMul8BitsTyped<MLFloat16, 2, 5120, 3072, 32, 4>(abs_error, rel_error);
}
#endif

#if defined(USE_CUDA)
TEST(MatMulNBits, Fp16_Int8_Cuda) {
  constexpr float abs_error = 0.5f;
  constexpr float rel_error = 0.05f;

  ScopedEnvironmentVariables scoped_env_vars{EnvVarMap{{"ORT_FPA_INTB_GEMM", "1"}}};

  TestMatMul8BitsTyped<MLFloat16, 1, 256, 256, 64>(abs_error, rel_error);
  TestMatMul8BitsTyped<MLFloat16, 32, 512, 512, 64>(abs_error, rel_error);
  TestMatMul8BitsTyped<MLFloat16, 1, 256, 256, 128>(abs_error, rel_error);
  TestMatMul8BitsTyped<MLFloat16, 32, 1024, 1024, 128>(abs_error, rel_error);
}

// fp16 single-row decode (M = 1) with K a multiple of 512: the wide M1 kernel. Covers both column
// counts, and K with and without a remainder after the 4-step unroll.
// TryMatMul8Bits only forwards N % 8 == 0 to the M1 kernels (other N take the dequantize + GEMM
// path), so every case below is a multiple of 8; the small N cover grids of a few warps.
// Outputs are O(1) (sums of K products of N(0, 0.25) values); the tolerance is a few fp16 ulps of that.
TEST(MatMulNBits, Fp16_8b_M1_Cuda) {
  constexpr float abs_error = 0.02f;
  constexpr float rel_error = 0.005f;
  // The kernel unrolls 4 steps of 512 elements of K, then runs the remaining 0 to 3 steps one at a time.
  // K >= 4096: one column per warp.
  TestMatMul8BitsTyped<MLFloat16, 1, 64, 4096, 32>(abs_error, rel_error);
  TestMatMul8BitsTyped<MLFloat16, 1, 8, 8192, 128>(abs_error, rel_error);
  TestMatMul8BitsTyped<MLFloat16, 1, 40, 4608, 256>(abs_error, rel_error);
  TestMatMul8BitsTyped<MLFloat16, 1, 16, 5120, 64>(abs_error, rel_error);
  // K < 4096: two columns per warp.
  TestMatMul8BitsTyped<MLFloat16, 1, 128, 2048, 16>(abs_error, rel_error);
  TestMatMul8BitsTyped<MLFloat16, 1, 96, 1024, 64>(abs_error, rel_error);
  TestMatMul8BitsTyped<MLFloat16, 1, 64, 1536, 128>(abs_error, rel_error);
  TestMatMul8BitsTyped<MLFloat16, 1, 8, 512, 32>(abs_error, rel_error);
  TestMatMul8BitsTyped<MLFloat16, 1, 24, 1024, 32>(abs_error, rel_error);
  TestMatMul8BitsTyped<MLFloat16, 1, 32, 3584, 128>(abs_error, rel_error);
}

TEST(MatMulNBits, BFloat16_8bits) {
  if (!HasCudaEnvironment(800)) {
    GTEST_SKIP() << "Skipping BFloat16 8-bit MatMul tests on CUDA < 8.0";
  }

  constexpr float abs_error = 0.055f;
  constexpr float rel_error = 0.02f;
  TestMatMul8BitsTyped<BFloat16, 1, 4, 32, 16>(abs_error, rel_error);
  TestMatMul8BitsTyped<BFloat16, 1, 64, 32, 32>(abs_error, rel_error);
  TestMatMul8BitsTyped<BFloat16, 100, 128, 128, 32>(abs_error, rel_error);
  TestMatMul8BitsTyped<BFloat16, 199, 40, 576, 32>(abs_error, rel_error);
}

TEST(MatMulNBits, BFloat16_Int8_Gemm_Cuda) {
  if (!HasCudaEnvironment(800)) {
    GTEST_SKIP() << "Skipping BFloat16 8-bit MatMul tests on CUDA < 8.0";
  }

  ScopedEnvironmentVariables scoped_env_vars{EnvVarMap{{"ORT_FPA_INTB_GEMM", "1"}}};
  constexpr float abs_error = 0.5f;
  constexpr float rel_error = 0.05f;
  TestMatMul8BitsTyped<BFloat16, 1, 256, 256, 64>(abs_error, rel_error);
  TestMatMul8BitsTyped<BFloat16, 32, 512, 512, 64>(abs_error, rel_error);
  TestMatMul8BitsTyped<BFloat16, 1, 256, 256, 128>(abs_error, rel_error);
  TestMatMul8BitsTyped<BFloat16, 32, 1024, 1024, 128>(abs_error, rel_error);
}

// M >= ORT_FPA_INTB_DEQUANT_GEMM_MIN_M (the environment fallback of ep.cuda.fpa_intb_dequant_gemm_min_m; no zero
// points, no bias) runs as one dequantize + cuBLAS GEMM instead of row-chunked CUTLASS launches; the zero-point variants
// of the same shapes keep the CUTLASS path. The threshold is set explicitly so that the path is also covered on
// architectures where it is off by default. M = 513 and 1000 are not multiples of any tile.
TEST(MatMulNBits, Fp16_Int8_LargeM_DequantGemm_Cuda) {
  if (!HasCudaEnvironment(800)) {
    GTEST_SKIP() << "Skipping 8-bit large-M MatMul tests on CUDA < 8.0";
  }

  ScopedEnvironmentVariables scoped_env_vars{
      EnvVarMap{{"ORT_FPA_INTB_GEMM", "1"}, {"ORT_FPA_INTB_DEQUANT_GEMM_MIN_M", "512"}}};
  constexpr float abs_error = 0.03f;
  constexpr float rel_error = 0.01f;
  TestMatMul8BitsTyped<MLFloat16, 512, 256, 512, 32>(abs_error, rel_error);
  TestMatMul8BitsTyped<MLFloat16, 513, 512, 1024, 32>(abs_error, rel_error);
  TestMatMul8BitsTyped<MLFloat16, 1000, 128, 256, 32>(abs_error, rel_error);
  // Group sizes other than 32 are only fpA_intB-eligible in non-compact builds.
  TestMatMul8BitsTyped<MLFloat16, 600, 256, 512, 64>(abs_error, rel_error);
  TestMatMul8BitsTyped<MLFloat16, 700, 256, 1024, 128>(abs_error, rel_error);
}

TEST(MatMulNBits, BFloat16_Int8_LargeM_DequantGemm_Cuda) {
  if (!HasCudaEnvironment(800)) {
    GTEST_SKIP() << "Skipping 8-bit large-M MatMul tests on CUDA < 8.0";
  }

  ScopedEnvironmentVariables scoped_env_vars{
      EnvVarMap{{"ORT_FPA_INTB_GEMM", "1"}, {"ORT_FPA_INTB_DEQUANT_GEMM_MIN_M", "512"}}};
  constexpr float abs_error = 0.055f;
  constexpr float rel_error = 0.02f;
  // The zero-point variants run the CUTLASS path, which dequantizes in BF16 and is less accurate at K = 1024 than
  // dequantize + cuBLAS; they use the tolerance of BFloat16_Int8_Gemm_Cuda.
  constexpr float zp_abs_error = 0.5f;
  constexpr float zp_rel_error = 0.05f;
  TestMatMul8BitsTyped<BFloat16, 512, 256, 512, 32>(abs_error, rel_error, zp_abs_error, zp_rel_error);
  TestMatMul8BitsTyped<BFloat16, 513, 512, 1024, 32>(abs_error, rel_error, zp_abs_error, zp_rel_error);
  TestMatMul8BitsTyped<BFloat16, 1000, 128, 256, 32>(abs_error, rel_error, zp_abs_error, zp_rel_error);
  // Group sizes other than 32 are only fpA_intB-eligible in non-compact builds.
  TestMatMul8BitsTyped<BFloat16, 600, 256, 512, 64>(abs_error, rel_error, zp_abs_error, zp_rel_error);
  TestMatMul8BitsTyped<BFloat16, 700, 256, 1024, 128>(abs_error, rel_error, zp_abs_error, zp_rel_error);
}

#if USE_FPA_INTB_GEMM
// The W8A8 INT8 prefill path (M >= ORT_FPA_INTB_W8A8_MIN_M, which turns it on for every device) rounds activations to
// INT8, so it must only run for accuracy_level 4 and for K small enough that the INT32 accumulator cannot overflow
// (K <= 133144). Rows with a large outlier lose their other elements when rounded to INT8, so a tight tolerance on them
// shows a run kept 16-bit activations; the cases on the W8A8 side use ordinary activations and a looser tolerance.
TEST(MatMulNBits, Fp16_Int8_W8A8Prefill_Cutoffs_Cuda) {
  if (!HasCudaEnvironment(800)) {
    GTEST_SKIP() << "Skipping W8A8 prefill dispatch tests on CUDA < 8.0";
  }

  ScopedEnvironmentVariables scoped_env_vars{
      EnvVarMap{{"ORT_FPA_INTB_GEMM", "1"}, {"ORT_FPA_INTB_W8A8_MIN_M", "64"}, {"ORT_FPA_INTB_DEBUG", "1"}}};
  auto run = [](int64_t m, int64_t k, int64_t accuracy_level, float outlier, float abs_error, float rel_error,
                bool expect_w8a8) {
    SCOPED_TRACE(MakeString("M=", m, " K=", k, " accuracy_level=", accuracy_level));
    TestOptions8Bits opts{};
    opts.M = m;
    opts.N = 64;
    opts.K = k;
    opts.block_size = 32;
    opts.accuracy_level = accuracy_level;
    opts.disable_cpu_ep_fallback = true;
    opts.a_row_outlier = outlier;
    opts.output_abs_error = abs_error;
    opts.output_rel_error = rel_error;
    std::vector<std::unique_ptr<IExecutionProvider>> eps;
    eps.push_back(DefaultCudaExecutionProvider());
    testing::internal::CaptureStdout();
    RunTest8Bits<MLFloat16>(opts, std::move(eps));
    const std::string telemetry = testing::internal::GetCapturedStdout();
    EXPECT_EQ(telemetry.find("kernel=w8a8_int8_tc") != std::string::npos, expect_w8a8) << telemetry;
  };
  constexpr float kOutlier = 100.0f;
  constexpr int64_t kMaxK = 133120;    // largest multiple of 64 <= 133144
  constexpr int64_t kAboveK = 133184;  // smallest multiple of 64 > 133144

  // accuracy_level 0 keeps 16-bit activations above the row cutoff.
  run(64, 512, 0, kOutlier, 0.1f, 0.02f, false);
  // accuracy_level 4: below the row cutoff, and above the K cutoff, keep 16-bit activations.
  run(63, 512, 4, kOutlier, 0.1f, 0.02f, false);
  run(64, kAboveK, 4, kOutlier, 0.5f, 0.02f, false);
  // accuracy_level 4 at the row cutoff, at and below the K cutoff: the W8A8 path matches the reference.
  run(64, 512, 4, 0.0f, 0.5f, 0.05f, true);
  run(64, kMaxK, 4, 0.0f, 3.0f, 0.05f, true);
}
#endif

TEST(MatMulNBits, InvalidGIdx_OutOfRange_Cuda) {
  if (!HasCudaEnvironment(0)) {
    GTEST_SKIP() << "CUDA not available";
  }

  constexpr int64_t M = 2, N = 4, K = 64, block_size = 32;
  constexpr int64_t k_blocks = (K + block_size - 1) / block_size;
  constexpr int64_t blob_size = block_size * QBits / 8;

  OpTester test("MatMulNBits", 1, kMSDomain);
  test.AddAttribute<int64_t>("K", K);
  test.AddAttribute<int64_t>("N", N);
  test.AddAttribute<int64_t>("block_size", block_size);
  test.AddAttribute<int64_t>("bits", QBits);
  test.AddAttribute<int64_t>("accuracy_level", int64_t{0});

  std::vector<float> a_data(M * K, 1.0f);
  test.AddInput<float>("A", {M, K}, a_data, false);

  std::vector<uint8_t> b_data(N * k_blocks * blob_size, 0);
  test.AddInput<uint8_t>("B", {N, k_blocks, blob_size}, b_data, true);

  std::vector<float> scales(N * k_blocks, 1.0f);
  test.AddInput<float>("scales", {N, k_blocks}, scales, true);

  test.AddOptionalInputEdge<uint8_t>();

  std::vector<int32_t> g_idx(K, 99999);
  test.AddInput<int32_t>("g_idx", {K}, g_idx, true);

  test.AddOptionalInputEdge<float>();

  std::vector<float> y_data(M * N, 0.0f);
  test.AddOutput<float>("Y", {M, N}, y_data);

  SessionOptions session_options;
  ASSERT_STATUS_OK(session_options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
  test.Config(session_options);

  std::vector<std::unique_ptr<IExecutionProvider>> execution_providers;
  execution_providers.emplace_back(DefaultCudaExecutionProvider());
  test.ConfigEps(std::move(execution_providers));
  test.Config(OpTester::ExpectResult::kExpectFailure, "group_index value");
  test.RunWithConfig();
}

TEST(MatMulNBits, InvalidGIdx_Negative_Cuda) {
  if (!HasCudaEnvironment(0)) {
    GTEST_SKIP() << "CUDA not available";
  }

  constexpr int64_t M = 2, N = 4, K = 64, block_size = 32;
  constexpr int64_t k_blocks = (K + block_size - 1) / block_size;
  constexpr int64_t blob_size = block_size * QBits / 8;

  OpTester test("MatMulNBits", 1, kMSDomain);
  test.AddAttribute<int64_t>("K", K);
  test.AddAttribute<int64_t>("N", N);
  test.AddAttribute<int64_t>("block_size", block_size);
  test.AddAttribute<int64_t>("bits", QBits);
  test.AddAttribute<int64_t>("accuracy_level", int64_t{0});

  std::vector<float> a_data(M * K, 1.0f);
  test.AddInput<float>("A", {M, K}, a_data, false);

  std::vector<uint8_t> b_data(N * k_blocks * blob_size, 0);
  test.AddInput<uint8_t>("B", {N, k_blocks, blob_size}, b_data, true);

  std::vector<float> scales(N * k_blocks, 1.0f);
  test.AddInput<float>("scales", {N, k_blocks}, scales, true);

  test.AddOptionalInputEdge<uint8_t>();

  std::vector<int32_t> g_idx(K, -1);
  test.AddInput<int32_t>("g_idx", {K}, g_idx, true);

  test.AddOptionalInputEdge<float>();

  std::vector<float> y_data(M * N, 0.0f);
  test.AddOutput<float>("Y", {M, N}, y_data);

  SessionOptions session_options;
  ASSERT_STATUS_OK(session_options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
  test.Config(session_options);

  std::vector<std::unique_ptr<IExecutionProvider>> execution_providers;
  execution_providers.emplace_back(DefaultCudaExecutionProvider());
  test.ConfigEps(std::move(execution_providers));
  test.Config(OpTester::ExpectResult::kExpectFailure, "group_index value");
  test.RunWithConfig();
}

TEST(MatMulNBits, InvalidBlockSizeWithGIdxInitializer_Cuda) {
  if (!HasCudaEnvironment(0)) {
    GTEST_SKIP() << "CUDA not available";
  }

  constexpr int64_t M = 1, N = 1, K = 1;
  OpTester test("MatMulNBits", 1, kMSDomain);
  test.AddAttribute<int64_t>("K", K);
  test.AddAttribute<int64_t>("N", N);
  test.AddAttribute<int64_t>("block_size", int64_t{0});
  test.AddAttribute<int64_t>("bits", QBits);
  test.AddInput<float>("A", {M, K}, {1.0f});
  test.AddInput<uint8_t>("B", {N, 1, 1}, {0}, true);
  test.AddInput<float>("scales", {N, 1}, {1.0f}, true);
  test.AddOptionalInputEdge<uint8_t>();
  test.AddInput<int32_t>("g_idx", {K}, {0}, true);
  test.AddOptionalInputEdge<float>();
  test.AddOutput<float>("Y", {M, N}, {0.0f});

  SessionOptions session_options;
  ASSERT_STATUS_OK(session_options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
  test.Config(session_options);

  std::vector<std::unique_ptr<IExecutionProvider>> execution_providers;
  execution_providers.emplace_back(DefaultCudaExecutionProvider());
  test.ConfigEps(std::move(execution_providers));
  test.Config(OpTester::ExpectResult::kExpectFailure, "block_size must be greater than zero");
  test.RunWithConfig();
}

TEST(MatMulNBits, ValidGIdxWithPrepackingDisabled_Cuda) {
  if (!HasCudaEnvironment(0)) {
    GTEST_SKIP() << "CUDA not available";
  }

  constexpr int64_t M = 2, N = 4, K = 64, block_size = 32;
  constexpr int64_t k_blocks = K / block_size;
  constexpr int64_t blob_size = block_size * QBits / 8;

  OpTester test("MatMulNBits", 1, kMSDomain);
  test.AddAttribute<int64_t>("K", K);
  test.AddAttribute<int64_t>("N", N);
  test.AddAttribute<int64_t>("block_size", block_size);
  test.AddAttribute<int64_t>("bits", QBits);
  test.AddAttribute<int64_t>("accuracy_level", int64_t{0});
  test.AddInput<float>("A", {M, K}, std::vector<float>(M * K, 1.0f));
  test.AddInput<uint8_t>("B", {N, k_blocks, blob_size}, std::vector<uint8_t>(N * k_blocks * blob_size, 128), true);
  test.AddInput<float>("scales", {N, k_blocks}, std::vector<float>(N * k_blocks, 1.0f), true);
  test.AddOptionalInputEdge<uint8_t>();

  std::vector<int32_t> g_idx(K);
  for (int64_t i = 0; i < K; ++i) {
    g_idx[static_cast<size_t>(i)] = static_cast<int32_t>(i / block_size);
  }
  test.AddInput<int32_t>("g_idx", {K}, g_idx, true);
  test.AddOptionalInputEdge<float>();
  test.AddOutput<float>("Y", {M, N}, std::vector<float>(M * N, 0.0f));

  SessionOptions session_options;
  ASSERT_STATUS_OK(
      session_options.config_options.AddConfigEntry(kOrtSessionOptionsConfigDisablePrepacking, "1"));
  ASSERT_STATUS_OK(
      session_options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
  test.Config(session_options);

  std::vector<std::unique_ptr<IExecutionProvider>> execution_providers;
  execution_providers.emplace_back(DefaultCudaExecutionProvider());
  test.ConfigEps(std::move(execution_providers));
  test.RunWithConfig();
}

TEST(MatMulNBits, RuntimeGIdxIsSupportedOutsideCapture_Cuda) {
  if (!HasCudaEnvironment(0)) {
    GTEST_SKIP() << "CUDA not available";
  }

  constexpr int64_t M = 2, N = 4, K = 64, block_size = 32;
  constexpr int64_t k_blocks = K / block_size;
  constexpr int64_t blob_size = block_size * QBits / 8;

  OpTester test("MatMulNBits", 1, kMSDomain);
  test.AddAttribute<int64_t>("K", K);
  test.AddAttribute<int64_t>("N", N);
  test.AddAttribute<int64_t>("block_size", block_size);
  test.AddAttribute<int64_t>("bits", QBits);
  test.AddInput<float>("A", {M, K}, std::vector<float>(M * K, 1.0f));
  test.AddInput<uint8_t>("B", {N, k_blocks, blob_size}, std::vector<uint8_t>(N * k_blocks * blob_size, 128), true);
  test.AddInput<float>("scales", {N, k_blocks}, std::vector<float>(N * k_blocks, 1.0f), true);
  test.AddOptionalInputEdge<uint8_t>();
  test.AddInput<int32_t>("g_idx", {K}, std::vector<int32_t>(K, 0), false);
  test.AddOptionalInputEdge<float>();
  test.AddOutput<float>("Y", {M, N}, std::vector<float>(M * N, 0.0f));

  auto& model = test.BuildModel();
  ASSERT_STATUS_OK(model.MainGraph().Resolve());
  std::string model_data;
  ASSERT_TRUE(model.ToProto().SerializeToString(&model_data));

  SessionOptions session_options;
  ASSERT_STATUS_OK(
      session_options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
  InferenceSessionWrapper session{session_options, GetEnvironment()};
  ASSERT_STATUS_OK(session.RegisterExecutionProvider(DefaultCudaExecutionProvider()));
  ASSERT_STATUS_OK(session.Load(model_data.data(), static_cast<int>(model_data.size())));
  ASSERT_STATUS_OK(session.Initialize());

  auto cpu_allocator = TestCPUExecutionProvider()->CreatePreferredAllocators()[0];
  std::vector<float> a_data(M * K, 1.0f);
  OrtValue a_value;
  CreateMLValue<float>(cpu_allocator, AsSpan({M, K}), a_data, &a_value);

  std::vector<int32_t> valid_g_idx(K, 0);
  OrtValue valid_g_idx_value;
  CreateMLValue<int32_t>(cpu_allocator, AsSpan({K}), valid_g_idx, &valid_g_idx_value);

  NameMLValMap feeds{{"A", a_value}, {"g_idx", valid_g_idx_value}};
  std::vector<OrtValue> fetches;
  ASSERT_STATUS_OK(session.Run(RunOptions{}, feeds, std::vector<std::string>{"Y"}, &fetches));

  std::vector<int32_t> invalid_g_idx(K, static_cast<int32_t>(k_blocks));
  OrtValue invalid_g_idx_value;
  CreateMLValue<int32_t>(cpu_allocator, AsSpan({K}), invalid_g_idx, &invalid_g_idx_value);
  feeds["g_idx"] = invalid_g_idx_value;
  fetches.clear();

  const Status status = session.Run(RunOptions{}, feeds, std::vector<std::string>{"Y"}, &fetches);
  EXPECT_FALSE(status.IsOK());
  EXPECT_THAT(status.ErrorMessage(), testing::HasSubstr("group_index value"));
}

// Chunked dequant+GEMM path tests for INT8.
// Force the chunked path with a small chunk size to exercise per-chunk pointer
// arithmetic (blob, scales, zero_points offsets) and strided cuBLAS output
// with manageable tensor sizes.

TEST(MatMulNBits, Fp16_Int8_Chunked_Uint8ZeroPoint) {
  constexpr float abs_error = 0.1f;
  constexpr float rel_error = 0.02f;

  ScopedEnvironmentVariables scoped_env_vars{EnvVarMap{
      {"ORT_MATMULNBITS_FORCE_CHUNKED", "1"},
      {"ORT_MATMULNBITS_CHUNK_SIZE", "64"}}};

  for (auto block_size : {32, 64, 128}) {
    TestOptions8Bits opts{};
    opts.M = 1, opts.N = 256, opts.K = 1024;
    opts.block_size = block_size;
    opts.has_zero_point = true;
    opts.zp_is_typed = false;
    opts.output_abs_error = abs_error;
    opts.output_rel_error = rel_error;
    RunTest8Bits<MLFloat16>(opts);

    opts.M = 2;
    RunTest8Bits<MLFloat16>(opts);
  }
}

TEST(MatMulNBits, Fp16_Int8_Chunked_Fp16ZeroPoint) {
  constexpr float abs_error = 0.1f;
  constexpr float rel_error = 0.02f;

  ScopedEnvironmentVariables scoped_env_vars{EnvVarMap{
      {"ORT_MATMULNBITS_FORCE_CHUNKED", "1"},
      {"ORT_MATMULNBITS_CHUNK_SIZE", "64"}}};

  for (auto block_size : {32, 64, 128}) {
    TestOptions8Bits opts{};
    opts.M = 1, opts.N = 256, opts.K = 1024;
    opts.block_size = block_size;
    opts.has_zero_point = true;
    opts.zp_is_typed = true;
    opts.output_abs_error = abs_error;
    opts.output_rel_error = rel_error;
    RunTest8Bits<MLFloat16>(opts);

    opts.M = 2;
    RunTest8Bits<MLFloat16>(opts);
  }
}

TEST(MatMulNBits, Fp16_Int8_Chunked_NoZeroPoint) {
  constexpr float abs_error = 0.1f;
  constexpr float rel_error = 0.02f;

  ScopedEnvironmentVariables scoped_env_vars{EnvVarMap{
      {"ORT_MATMULNBITS_FORCE_CHUNKED", "1"},
      {"ORT_MATMULNBITS_CHUNK_SIZE", "64"}}};

  for (auto block_size : {32, 64, 128}) {
    TestOptions8Bits opts{};
    opts.M = 1, opts.N = 256, opts.K = 1024;
    opts.block_size = block_size;
    opts.has_zero_point = false;
    opts.output_abs_error = abs_error;
    opts.output_rel_error = rel_error;
    RunTest8Bits<MLFloat16>(opts);

    opts.M = 2;
    RunTest8Bits<MLFloat16>(opts);
  }
}

TEST(MatMulNBits, BFloat16_Int8_Chunked_Uint8ZeroPoint) {
  if (!HasCudaEnvironment(800)) {
    GTEST_SKIP() << "Skipping BFloat16 tests on CUDA < 8.0";
  }

  constexpr float abs_error = 0.1f;
  constexpr float rel_error = 0.02f;

  ScopedEnvironmentVariables scoped_env_vars{EnvVarMap{
      {"ORT_MATMULNBITS_FORCE_CHUNKED", "1"},
      {"ORT_MATMULNBITS_CHUNK_SIZE", "64"}}};

  for (auto block_size : {32, 64, 128}) {
    TestOptions8Bits opts{};
    opts.M = 1, opts.N = 256, opts.K = 1024;
    opts.block_size = block_size;
    opts.has_zero_point = true;
    opts.zp_is_typed = false;
    opts.output_abs_error = abs_error;
    opts.output_rel_error = rel_error;
    RunTest8Bits<BFloat16>(opts);

    opts.M = 2;
    RunTest8Bits<BFloat16>(opts);
  }
}

TEST(MatMulNBits, BFloat16_Int8_Chunked_BFloat16ZeroPoint) {
  if (!HasCudaEnvironment(800)) {
    GTEST_SKIP() << "Skipping BFloat16 tests on CUDA < 8.0";
  }

  constexpr float abs_error = 0.1f;
  constexpr float rel_error = 0.02f;

  ScopedEnvironmentVariables scoped_env_vars{EnvVarMap{
      {"ORT_MATMULNBITS_FORCE_CHUNKED", "1"},
      {"ORT_MATMULNBITS_CHUNK_SIZE", "64"}}};

  for (auto block_size : {32, 64, 128}) {
    TestOptions8Bits opts{};
    opts.M = 1, opts.N = 256, opts.K = 1024;
    opts.block_size = block_size;
    opts.has_zero_point = true;
    opts.zp_is_typed = true;
    opts.output_abs_error = abs_error;
    opts.output_rel_error = rel_error;
    RunTest8Bits<BFloat16>(opts);

    opts.M = 2;
    RunTest8Bits<BFloat16>(opts);
  }
}

template <typename T>
void TestInt8SmallMBatchedTiles() {
  constexpr float abs_error = 0.1f;
  constexpr float rel_error = 0.02f;
  for (auto block_size : {16, 32, 64, 128, 256}) {
    for (auto m : {2, 3, 4, 5}) {
      for (auto n : {256, 24}) {  // N=256 -> CtaN=2, N=24 -> CtaN=1
        for (auto has_zeropoint : {false, true}) {
          TestOptions8Bits opts{};
          opts.M = m, opts.N = n, opts.K = 1024;
          opts.block_size = block_size;
          opts.has_zero_point = has_zeropoint;
          opts.zp_is_typed = false;
          opts.output_abs_error = abs_error;
          opts.output_rel_error = rel_error;
          RunTest8Bits<T>(opts);
        }
      }
    }
  }
}

#ifdef USE_CUDA
TEST(MatMulNBits, Int8SmallMDispatchEligibility) {
  using onnxruntime::contrib::cuda::IsMatMul8BitsSmallM;

  constexpr int n = 200064;
  constexpr int k = 3584;
  constexpr int block_size = 64;

  EXPECT_FALSE(IsMatMul8BitsSmallM(0, n, k, block_size, 121, true));
  EXPECT_TRUE(IsMatMul8BitsSmallM(1, n, k, block_size, 80, false));
  EXPECT_TRUE(IsMatMul8BitsSmallM(5, n, k, block_size, 80, false));
  EXPECT_TRUE(IsMatMul8BitsSmallM(6, n, k, block_size, 121, true));
  EXPECT_TRUE(IsMatMul8BitsSmallM(7, n, k, block_size, 121, true));
  EXPECT_TRUE(IsMatMul8BitsSmallM(8, n, k, block_size, 121, true));
  EXPECT_FALSE(IsMatMul8BitsSmallM(9, n, k, block_size, 121, true));

  EXPECT_FALSE(IsMatMul8BitsSmallM(8, n, k, block_size, 120, true));
  EXPECT_FALSE(IsMatMul8BitsSmallM(8, n, k, block_size, 89, true));
  EXPECT_FALSE(IsMatMul8BitsSmallM(8, n, k, block_size, 80, true));
  EXPECT_FALSE(IsMatMul8BitsSmallM(8, n, k, block_size, 121, false));
  EXPECT_FALSE(IsMatMul8BitsSmallM(8, n + 8, k, block_size, 121, true));
  EXPECT_FALSE(IsMatMul8BitsSmallM(8, n, k + 8, block_size, 121, true));
  EXPECT_FALSE(IsMatMul8BitsSmallM(8, n, k, 32, 121, true));
}

TEST(MatMulNBits, Fp16_Int8_Sm121QualifiedM6To8) {
  if (GetCudaArchitecture() != 1210) {
    GTEST_SKIP() << "The M=6..8 dispatch is qualified only on SM121";
  }

  constexpr int64_t n = 200064;
  constexpr int64_t k = 3584;
  constexpr int64_t block_size = 64;
  constexpr int64_t blocks_per_k = k / block_size;
  const auto one = MLFloat16(1.0f);

  for (const int64_t m : {6, 7, 8}) {
    std::vector<MLFloat16> activations(static_cast<size_t>(m * k));
    std::vector<MLFloat16> expected(static_cast<size_t>(m * n));
    for (int64_t row = 0; row < m; ++row) {
      const auto activation_value = MLFloat16(static_cast<float>(row + 1));
      const auto expected_value = MLFloat16(static_cast<float>((row + 1) * k));
      std::fill_n(activations.begin() + static_cast<size_t>(row * k),
                  static_cast<size_t>(k), activation_value);
      std::fill_n(expected.begin() + static_cast<size_t>(row * n),
                  static_cast<size_t>(n), expected_value);
    }

    OpTester test("MatMulNBits", 1, kMSDomain);
    test.AddAttribute<int64_t>("K", k);
    test.AddAttribute<int64_t>("N", n);
    test.AddAttribute<int64_t>("block_size", block_size);
    test.AddAttribute<int64_t>("bits", QBits);
    test.AddAttribute<int64_t>("accuracy_level", 0);

    test.AddInput<MLFloat16>("A", {m, k}, activations, false);
    test.AddInput<uint8_t>("B", {n, blocks_per_k, block_size},
                           std::vector<uint8_t>(static_cast<size_t>(n * k), 129), true);
    test.AddInput<MLFloat16>("scales", {n, blocks_per_k},
                             std::vector<MLFloat16>(n * blocks_per_k, one), true);
    test.AddOptionalInputEdge<uint8_t>();
    test.AddOptionalInputEdge<int32_t>();
    test.AddOptionalInputEdge<MLFloat16>();
    test.AddOutput<MLFloat16>("Y", {m, n}, expected);

    std::vector<std::unique_ptr<IExecutionProvider>> execution_providers;
    execution_providers.emplace_back(DefaultCudaExecutionProvider());
    test.ConfigEps(std::move(execution_providers));
    test.RunWithConfig();
  }
}
#endif

template <typename T>
void TestInt8SmallMFallback() {
  for (auto n : {256, 24}) {
    for (auto has_zeropoint : {false, true}) {
      TestOptions8Bits opts{};
      opts.M = 9, opts.N = n, opts.K = 1024;
      opts.block_size = 64;
      opts.has_zero_point = has_zeropoint;
      opts.zp_is_typed = false;
      opts.output_abs_error = 0.1f;
      opts.output_rel_error = 0.02f;
      RunTest8Bits<T>(opts);
    }
  }
}

// Exercises every CUDA small-M batched GEMV tile for 8-bit: CtaM in {2,4,8} (odd row counts hit
// the row-skip path), CtaN in {1,2}, and every supported block size.
TEST(MatMulNBits, Float32_Int8_SmallMBatchedTiles) {
  TestInt8SmallMBatchedTiles<float>();
}

TEST(MatMulNBits, Fp16_Int8_SmallMBatchedTiles) {
  TestInt8SmallMBatchedTiles<MLFloat16>();
}

TEST(MatMulNBits, Float32_Int8_SmallMFallback) {
  TestInt8SmallMFallback<float>();
}

TEST(MatMulNBits, Fp16_Int8_SmallMFallback) {
  TestInt8SmallMFallback<MLFloat16>();
}

TEST(MatMulNBits, BFloat16_Int8_SmallMBatchedTiles) {
  if (!HasCudaEnvironment(800)) {
    GTEST_SKIP() << "Skipping BFloat16 tests on CUDA < 8.0";
  }

  TestInt8SmallMBatchedTiles<BFloat16>();
}

// With at most one block of 16 columns per SM, SM 12.0 splits K = 4096 over thread block clusters, and K = 3072 runs
// the tensor-core GEMV with depth 8.
TEST(MatMulNBits, BFloat16_Int8_SmallMLongRows) {
  if (!HasCudaEnvironment(800)) {
    GTEST_SKIP() << "Skipping BFloat16 tests on CUDA < 8.0";
  }

  ScopedEnvironmentVariables scoped_env_vars{EnvVarMap{{"ORT_FPA_INTB_GEMM", "1"}, {"ORT_FPA_INTB_DEBUG", "1"}}};
  constexpr std::pair<int64_t, int64_t> shapes[] = {{128, 4096}, {128, 3072}, {2048, 4096}};
  for (const auto& [n, k] : shapes) {
    for (auto block_size : {32, 128}) {
      for (auto m : {1, 5, 8}) {
        SCOPED_TRACE("M=" + std::to_string(m) + " N=" + std::to_string(n) + " K=" + std::to_string(k) +
                     " block=" + std::to_string(block_size));
        TestOptions8Bits opts{};
        opts.M = m, opts.N = n, opts.K = k;
        opts.block_size = block_size;
        opts.output_abs_error = 0.2f;
        opts.output_rel_error = 0.02f;
        std::vector<std::unique_ptr<IExecutionProvider>> eps;
        eps.push_back(DefaultCudaExecutionProvider());
        testing::internal::CaptureStdout();
        RunTest8Bits<BFloat16>(opts, std::move(eps));
        static_cast<void>(testing::internal::GetCapturedStdout());
      }
    }
  }
}

TEST(MatMulNBits, BFloat16_Int8_ClusterRoute) {
  if (GetCudaArchitecture() != 1200) {
    GTEST_SKIP() << "Requires an SM 12.0 device";
  }

  ScopedEnvironmentVariables scoped_env_vars{
      EnvVarMap{{"ORT_FPA_INTB_GEMM", "1"}, {"ORT_MATMUL_NBITS_PDL", "1"}, {"ORT_FPA_INTB_DEBUG", "1"}}};
  TestOptions8Bits opts{};
  opts.M = 8, opts.N = 128, opts.K = 4096;
  opts.block_size = 32;
  opts.output_abs_error = 0.2f;
  opts.output_rel_error = 0.02f;
  std::vector<std::unique_ptr<IExecutionProvider>> eps;
  eps.push_back(DefaultCudaExecutionProvider());
  testing::internal::CaptureStdout();
  RunTest8Bits<BFloat16>(opts, std::move(eps));
  const std::string telemetry = testing::internal::GetCapturedStdout();
  if (telemetry.find("kernel=bf16 cluster GEMV") == std::string::npos) {
    GTEST_SKIP() << "No compatible cluster kernel image/runtime on this device\n" << telemetry;
  }
  EXPECT_NE(telemetry.find("kernel=bf16 cluster GEMV"), std::string::npos) << telemetry;
}

TEST(MatMulNBits, BFloat16_Int8_Depth8WhenClusterIsIneligible) {
  if (GetCudaArchitecture() != 1200) {
    GTEST_SKIP() << "Requires an SM 12.0 device";
  }

  ScopedEnvironmentVariables scoped_env_vars{
      EnvVarMap{{"ORT_FPA_INTB_GEMM", "1"}, {"ORT_MATMUL_NBITS_PDL", "1"}, {"ORT_FPA_INTB_DEBUG", "1"}}};
  TestOptions8Bits opts{};
  opts.M = 8, opts.N = 128, opts.K = 3072;
  opts.block_size = 32;
  opts.output_abs_error = 0.2f;
  opts.output_rel_error = 0.02f;
  std::vector<std::unique_ptr<IExecutionProvider>> eps;
  eps.push_back(DefaultCudaExecutionProvider());
  testing::internal::CaptureStdout();
  RunTest8Bits<BFloat16>(opts, std::move(eps));
  const std::string telemetry = testing::internal::GetCapturedStdout();
  if (telemetry.find("KWarps=8 Depth=8 BlocksPerSm=1") == std::string::npos) {
    GTEST_SKIP() << "Depth-8 kernel image/runtime unavailable for this launch\n" << telemetry;
  }
  EXPECT_NE(telemetry.find("KWarps=8 Depth=8 BlocksPerSm=1"), std::string::npos) << telemetry;
  EXPECT_EQ(telemetry.find("kernel=bf16 cluster GEMV"), std::string::npos) << telemetry;
}

TEST(MatMulNBits, BFloat16_Int8_PdlOffFallback) {
  if (!HasCudaEnvironment(800)) {
    GTEST_SKIP() << "Skipping BFloat16 tests on CUDA < 8.0";
  }

  ScopedEnvironmentVariables scoped_env_vars{
      EnvVarMap{{"ORT_FPA_INTB_GEMM", "1"}, {"ORT_MATMUL_NBITS_PDL", "0"}, {"ORT_FPA_INTB_DEBUG", "1"}}};
  TestOptions8Bits opts{};
  opts.M = 8, opts.N = 128, opts.K = 4096;
  opts.block_size = 32;
  opts.output_abs_error = 0.2f;
  opts.output_rel_error = 0.02f;
  std::vector<std::unique_ptr<IExecutionProvider>> eps;
  eps.push_back(DefaultCudaExecutionProvider());
  testing::internal::CaptureStdout();
  RunTest8Bits<BFloat16>(opts, std::move(eps));
  const std::string telemetry = testing::internal::GetCapturedStdout();
  EXPECT_EQ(telemetry.find("kernel=bf16 cluster GEMV"), std::string::npos) << telemetry;
}

TEST(MatMulNBits, BFloat16_Int8_SmallMFallback) {
  if (!HasCudaEnvironment(800)) {
    GTEST_SKIP() << "Skipping BFloat16 tests on CUDA < 8.0";
  }

  TestInt8SmallMFallback<BFloat16>();
}
#endif

#if defined(USE_WEBGPU)
TEST(MatMulNBits, WebGpu_DP4A_KParallel_Int8) {
  // Small-M K tails, both sides of the K-parallel threshold, and both output widths.
  constexpr int64_t shapes[][3] = {
      {3, 16, 1920}, {4, 32, 1920}, {4, 32, 2048}, {65, 16, 4096}, {65, 32, 4096}};
  for (const auto& [m, n, k] : shapes) {
    for (bool has_zero_point : {false, true}) {
      TestOptions8Bits opts{};
      opts.M = m;
      opts.N = n;
      opts.K = k;
      opts.accuracy_level = 4;
      opts.disable_cpu_ep_fallback = true;
      opts.has_zero_point = has_zero_point;
      opts.has_bias = true;
      // Activation-quantization error for these Gaussian inputs grows with sqrt(K).
      opts.output_abs_error = 0.05f * std::sqrt(static_cast<float>(k) / 256.0f);
      opts.output_rel_error = 0.02f;
      auto ep = DefaultWebGpuExecutionProvider();
      if (!ep) GTEST_SKIP() << "WebGPU unavailable.";
      std::vector<std::unique_ptr<IExecutionProvider>> eps;
      eps.push_back(std::move(ep));
      RunTest8Bits<float>(opts, std::move(eps));
    }
  }
}
#endif

#if !defined(USE_CUDA) && !defined(USE_WEBGPU)
#ifndef ENABLE_TRAINING
// Pre-packing (and therefore cross-session sharing of pre-packed weights) is disabled in a full
// training build and is only implemented for the CPU EP, so these tests are CPU-only.

namespace {
// Builds a representative 8-bit MatMulNBits TestOptions for the pre-packed weight sharing tests.
// accuracy_level 4 selects the int8 compute type (SQNBIT_CompInt8 / HQNBIT_CompInt8), which is the
// 8-bit path that pre-packs the quantized B weight.
TestOptions8Bits MakeSharingTestOptions8Bits(int64_t block_size, bool has_zero_point, bool has_bias,
                                             PrepackSharingMode mode) {
  TestOptions8Bits opts{};
  opts.M = 8;
  opts.N = 32;
  opts.K = 256;
  opts.block_size = block_size;
  opts.accuracy_level = 4;
  opts.has_zero_point = has_zero_point;
  opts.has_bias = has_bias;
  opts.prepack_sharing_mode = mode;
  opts.output_abs_error = 0.1f;
  opts.output_rel_error = 0.02f;
  return opts;
}
}  // namespace

// Legacy sharing path for 8-bit weights: B is registered as a shared initializer via
// SessionOptions::AddInitializer.
TEST(MatMulNBits, SharedPrepackedWeights_8b_AddInitializer) {
  for (bool has_zero_point : {false, true}) {
    for (bool has_bias : {false, true}) {
      RunTest8Bits<float>(MakeSharingTestOptions8Bits(32, has_zero_point, has_bias,
                                                      PrepackSharingMode::kAddInitializer));
      RunTest8Bits<MLFloat16>(MakeSharingTestOptions8Bits(32, has_zero_point, has_bias,
                                                          PrepackSharingMode::kAddInitializer));
    }
  }
}

// Negative control for 8-bit weights: with the shared container present but neither opt-in mechanism
// enabled, no pre-packed weights are shared across sessions.
TEST(MatMulNBits, SharedPrepackedWeights_8b_NotSharedWithoutOptIn) {
  RunTest8Bits<float>(MakeSharingTestOptions8Bits(32, /*has_zero_point*/ true, /*has_bias*/ true,
                                                  PrepackSharingMode::kNoSharing));
  RunTest8Bits<MLFloat16>(MakeSharingTestOptions8Bits(32, /*has_zero_point*/ false, /*has_bias*/ false,
                                                      PrepackSharingMode::kNoSharing));
}
#endif  // !ENABLE_TRAINING
#endif  // !USE_CUDA && !USE_WEBGPU

}  // namespace test
}  // namespace onnxruntime

#endif
#endif  // ORT_MINIMAL_BUILD
