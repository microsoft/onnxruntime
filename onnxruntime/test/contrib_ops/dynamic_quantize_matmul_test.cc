// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "core/common/span_utils.h"
#include "core/framework/tensor.h"
#include "core/session/inference_session.h"
#include "core/session/onnxruntime_session_options_config_keys.h"
#include "test/common/tensor_op_test_utils.h"
#include "test/unittest_util/framework_test_utils.h"
#include "test/providers/provider_test_utils.h"
#include "test/unittest_util/graph_transform_test_builder.h"
#include "test/util/include/default_providers.h"
#include "core/util/qmath.h"
#include "core/mlas/lib/mlasi.h"  // for MLAS_CPUIDINFO

#include <chrono>
#include <random>

#include "gtest/gtest.h"
#include "gmock/gmock.h"

using namespace std;

namespace onnxruntime {
namespace test {

template <typename T>
static void CalculateDynamicQuantizeMatMul(const int64_t M, const int64_t N, const int64_t K,
                                           const std::vector<float>& A_data, const std::vector<T>& B_data,
                                           std::vector<float>& B_scale, std::vector<T>& B_zero_point,
                                           const std::vector<float>& Bias, std::vector<float>& Y_data,
                                           bool per_column, bool has_zp, bool has_bias) {
  // DynamicQuantize Matrix A
  const uint32_t num_elements = static_cast<uint32_t>(M * K);
  std::vector<T> QuantA_data(num_elements);
  std::vector<float> A_scale;
  std::vector<T> A_zero_point;

  // Get max and min
  float min = std::numeric_limits<float>::max();
  float max = std::numeric_limits<float>::lowest();
  float qmax = static_cast<float>(std::numeric_limits<T>::max());
  float qmin = static_cast<float>(std::numeric_limits<T>::lowest());

  for (uint32_t i = 0; i < num_elements; ++i) {
    max = std::max(A_data[i], max);
    min = std::min(A_data[i], min);
  }

  // Adjust the maximum and minimum to include zero
  max = std::max(max, 0.0f);
  min = std::min(min, 0.0f);

  float scale = static_cast<float>(max - min) / (qmax - qmin);
  T zeroPoint = static_cast<T>(std::round(std::clamp(qmin - min / scale, qmin, qmax)));

  A_scale.push_back(scale);
  A_zero_point.push_back(zeroPoint);

  // Matrix Multiplication
  for (uint32_t i = 0; i < num_elements; ++i) {
    QuantA_data[i] = static_cast<T>(std::round((A_data[i] / scale) + zeroPoint));
  }
  if (!per_column) {
    B_zero_point.resize(N, B_zero_point[0]);
    B_scale.resize(N, B_scale[0]);
  }

  for (int64_t m = 0; m < M; m++) {
    for (int64_t n = 0; n < N; n++) {
      float sum = 0.0f;
      for (int64_t k = 0; k < K; k++) {
        float A_dequantized = (static_cast<int>(QuantA_data[m * K + k]) - static_cast<int>(A_zero_point[0])) * A_scale[0];

        float B_dequantized = has_zp ? (static_cast<int>(B_data[k * N + n]) - static_cast<int>(B_zero_point[n])) * B_scale[n] : B_data[k * N + n] * B_scale[n];

        sum += A_dequantized * B_dequantized;
      }
      if (has_bias) {
        sum += Bias[n];
      }
      Y_data[m * N + n] = sum;
    }
  }
}

struct TestDynamicQuantizeMatMulOptions {
  bool is_matrix_b_constant = true;

  bool per_column = false;

  bool is_scale_constant = false;

  bool has_zp = true;
  bool is_zp_constant = false;
  bool is_zp_zero = false;

  bool has_bias = false;
  bool is_bias_constant = false;

  bool empty_input = false;
};

template <typename T>
void TestDynamicQuantizeMatMul(const TestDynamicQuantizeMatMulOptions& opts) {
  static_assert(std::is_same_v<T, uint8_t> || std::is_same_v<T, int8_t>);

  SCOPED_TRACE(MakeString(
      "b data type:", (std::is_same_v<T, uint8_t> ? "uint8" : "int8"),
      ", is_matrix_b_constant:", opts.is_matrix_b_constant,
      ", per_column:", opts.per_column,
      ", is_scale_constant:", opts.is_scale_constant,
      ", has_zp:", opts.has_zp,
      ", is_zp_constant:", opts.is_zp_constant,
      ", is_zp_zero:", opts.is_zp_zero,
      ", has_bias:", opts.has_bias,
      ", is_bias_constant:", opts.is_bias_constant,
      ", empty_input:", opts.empty_input));

  // create rand inputs
  RandomValueGenerator random{1668426375};

  int64_t M = opts.empty_input ? 1 : 4;
  int64_t N = 128;
  int64_t K = 128;
  std::vector<int64_t> A_dims{opts.empty_input ? 0 : M, K};
  std::vector<int64_t> B_dims{K, N};
  std::vector<int64_t> Y_dims{opts.empty_input ? 0 : M, K};
  std::vector<float> A_data = random.Uniform<float>(A_dims, -1.0f, 1.0f);
  std::vector<T> B_data;
  std::vector<T> tmp_B_data = random.Uniform<T>(B_dims,
                                                (std::is_same_v<T, int8_t>) ? std::numeric_limits<int8_t>::lowest() / 2 : std::numeric_limits<uint8_t>::lowest(),
                                                std::numeric_limits<T>::max() / 2);
  std::transform(tmp_B_data.begin(), tmp_B_data.end(), std::back_inserter(B_data), [](int32_t v) -> T {
    return static_cast<T>(v);
  });

  int64_t b_scale_zp_size = opts.per_column ? B_dims.back() : 1;
  std::vector<float> B_scale = random.Uniform<float>(AsSpan({b_scale_zp_size}), -0.1f, 0.1f);
  std::vector<T> B_zero_point(b_scale_zp_size);
  if (!opts.is_zp_zero) {
    std::for_each(B_zero_point.begin(),
                  B_zero_point.end(),
                  [&random](T& zp) {
                    zp = static_cast<T>(random.Uniform<T>(std::array<int64_t, 1>{1},
                                                          std::numeric_limits<T>::min(),
                                                          std::numeric_limits<T>::max())[0]);
                  });
  }

  std::vector<float> Bias = random.Uniform<float>(AsSpan({B_dims.back()}), -0.1f, 0.1f);

  OpTester test("DynamicQuantizeMatMul", 1, onnxruntime::kMSDomain);
  test.AddInput<float>("A", A_dims, A_data);
  test.AddInput<T>("B", B_dims, B_data, opts.is_matrix_b_constant);
  test.AddInput<float>("b_scale", {b_scale_zp_size}, B_scale, opts.is_scale_constant);

  if (opts.has_zp) {
    test.AddInput<T>("b_zero_point", {b_scale_zp_size}, B_zero_point, opts.is_zp_constant);
  } else {
    test.AddOptionalInputEdge<T>();
  }

  if (opts.has_bias) {
    test.AddInput<float>("bias", {B_dims.back()}, Bias, opts.is_bias_constant);
  } else {
    test.AddOptionalInputEdge<float>();
  }

  std::vector<float> Y_data(M * N);
  CalculateDynamicQuantizeMatMul<T>(M, N, K, A_data, B_data, B_scale, B_zero_point, Bias, Y_data,
                                    opts.per_column, opts.has_zp, opts.has_bias);
  test.AddOutput<float>("Y", Y_dims, Y_data);
  test.SetOutputRelErr("Y", 0.02f);
  test.Run(OpTester::ExpectResult::kExpectSuccess, "", {kOpenVINOExecutionProvider});
}

template <typename T>
void TestDynamicQuantizeMatMul(bool is_matrix_b_constant,
                               bool per_column = false,
                               bool has_zp = true,
                               bool has_bias = false,
                               bool empty_input = false) {
  TestDynamicQuantizeMatMulOptions opts{};
  opts.is_matrix_b_constant = is_matrix_b_constant;
  opts.per_column = per_column;
  opts.has_zp = has_zp;
  opts.has_bias = has_bias;
  opts.empty_input = empty_input;

  TestDynamicQuantizeMatMul<T>(opts);
}

template <typename T>
void RunDynamicQuantizeMatMulTest() {
  for (bool is_matrix_b_constant : {false, true}) {
    for (bool per_column : {false, true}) {
      for (bool has_zp : {false, true}) {
        for (bool has_bias : {false, true}) {
          TestDynamicQuantizeMatMul<T>(is_matrix_b_constant,
                                       per_column,
                                       has_zp,
                                       has_bias);
        }
      }
    }
  }
}

TEST(DynamicQuantizeMatMul, Int8) {
  RunDynamicQuantizeMatMulTest<int8_t>();
}

TEST(DynamicQuantizeMatMul, UInt8) {
  RunDynamicQuantizeMatMulTest<uint8_t>();
}

TEST(DynamicQuantizeMatMul, WithConstantBInputs) {
  TestDynamicQuantizeMatMulOptions base_opts{};
  base_opts.is_matrix_b_constant = true;
  base_opts.is_scale_constant = true;
  base_opts.is_zp_constant = true;

  {
    // no zp
    auto opts = base_opts;
    opts.has_zp = false;

    TestDynamicQuantizeMatMul<int8_t>(opts);
    TestDynamicQuantizeMatMul<uint8_t>(opts);
  }

  {
    // zp that is zero (symmetric quantization)
    auto opts = base_opts;
    opts.has_zp = true;
    opts.is_zp_zero = true;

    TestDynamicQuantizeMatMul<int8_t>(opts);
    TestDynamicQuantizeMatMul<uint8_t>(opts);
  }

  {
    // zp that is non-zero
    auto opts = base_opts;
    opts.has_zp = true;
    opts.is_zp_zero = false;

    TestDynamicQuantizeMatMul<int8_t>(opts);
    TestDynamicQuantizeMatMul<uint8_t>(opts);
  }
}

TEST(DynamicQuantizeMatMul, UInt8_test_with_empty_input) {
  std::vector<int64_t> A_dims{0, 2};
  std::vector<int64_t> B_dims{2, 2};
  std::vector<int64_t> Y_dims{0, 2};
  OpTester test("DynamicQuantizeMatMul", 1, onnxruntime::kMSDomain);
  test.AddInput<float>("T1", A_dims, {});
  test.AddInput<uint8_t>("T2", B_dims, {1, 6, 0, 8});
  test.AddInput<float>("b_scale", {1}, {1.0f});
  test.AddInput<uint8_t>("b_zero_point", {1}, {0});
  test.AddOptionalInputEdge<float>();
  test.AddOutput<float>("Y", {0, 2}, {});
  test.Run();
}

#if defined(USE_KLEIDIAI)

static bool HasArmSME() {
  return (MLAS_CPUIDINFO::GetCPUIDInfo().HasArm_SME() || MLAS_CPUIDINFO::GetCPUIDInfo().HasArm_SME2());
}

// Check the M=1 MLAS fallback and M>1 KleidiAI route with constant bias.
TEST(DynamicQuantizeMatMul, KleidiSingleRowUsesDefaultMlas) {
  if (!HasArmSME()) GTEST_SKIP();

  constexpr int64_t K = 128;
  constexpr int64_t N = 128;
  const size_t mlas_pack_size = MlasGemmPackBSize(N, K, false, true, nullptr);
  const size_t kleidi_pack_size = MlasDynamicQgemmPackBSize(N, K, nullptr);
  ASSERT_NE(mlas_pack_size, 0u);
  ASSERT_NE(mlas_pack_size, kleidi_pack_size);

  std::vector<int8_t> b(K * N);
  std::vector<float> bias(N);
  for (int64_t k = 0; k < K; ++k) {
    for (int64_t n = 0; n < N; ++n) {
      b[k * N + n] = (k % 2 == n % 2) ? 1 : -1;
    }
  }
  for (int64_t n = 0; n < N; ++n) {
    bias[n] = n % 2 ? -0.5f : 0.25f;
  }

  for (int64_t M : {1, 2}) {
    std::vector<float> a(M * K);
    std::vector<float> expected(M * N);
    for (int64_t m = 0; m < M; ++m) {
      for (int64_t k = 0; k < K; ++k) {
        a[m * K + k] = k % 2 ? 255.f : 0.f;
      }
      for (int64_t n = 0; n < N; ++n) {
        expected[m * N + n] = (n % 2 ? 16.32f : -16.32f) + bias[n];
      }
    }

    OpTester test("DynamicQuantizeMatMul", 1, kMSDomain);
    test.AddInput<float>("A", {M, K}, a);
    test.AddInput<int8_t>("B", {K, N}, b, true);
    const std::vector<int64_t> scale_shape = M == 1 ? std::vector<int64_t>{1} : std::vector<int64_t>{1, 1};
    test.AddInput<float>("b_scale", scale_shape, {0.001f}, true);
    test.AddOptionalInputEdge<int8_t>();
    test.AddInput<float>("bias", {N}, bias, true);
    test.AddOutput<float>("Y", {M, N}, expected);
    test.SetOutputAbsErr("Y", 0.05f);
    OrtValue shared_b;
    Tensor::InitOrtValue(DataTypeImpl::GetType<int8_t>(), TensorShape({K, N}), b.data(),
                         OrtMemoryInfo(CPU, OrtAllocatorType::OrtDeviceAllocator), shared_b);
    SessionOptions options;
    ASSERT_STATUS_OK(options.AddInitializer("B", &shared_b));
    test.EnableSharingOfPrePackedWeightsAcrossSessions();
    test.Config(options).ConfigEp(DefaultCpuExecutionProvider()).RunWithConfig();

    // KleidiAI packs scales and bias with B, so its buffer size differs from MLAS's.
    EXPECT_EQ(test.GetSinglePrePackedWeightBufferSize(), M == 1 ? mlas_pack_size : kleidi_pack_size);
  }
}

TEST(DynamicQuantizeMatMul, KleidiRejectsExpandingScaleOnVectorOutput) {
  if (!HasArmSME()) GTEST_SKIP();

  OpTester test("DynamicQuantizeMatMul", 1, kMSDomain);
  test.AddInput<float>("A", {2}, {1.f, 1.f});
  test.AddInput<int8_t>("B", {2, 3}, {1, 2, 3, 4, 5, 6}, true);
  test.AddInput<float>("b_scale", {1, 1}, {0.5f}, true);
  test.AddOutput<float>("Y", {3}, {0.f, 0.f, 0.f});
  test.ConfigEp(DefaultCpuExecutionProvider())
      .Config(OpTester::ExpectResult::kExpectFailure, "must not expand the output shape")
      .RunWithConfig();
}

TEST(DynamicQuantizeMatMul, KleidiPreservesPerColumnScaleOnVectorOutput) {
  if (!MlasIsDynamicQGemmAvailable(nullptr)) GTEST_SKIP();

  const size_t kleidi_pack_size = MlasDynamicQgemmPackBSize(3, 2, nullptr);
  ASSERT_NE(kleidi_pack_size, 0u);

  std::vector<int8_t> b{1, 2, 3, 4, 5, 6};
  OrtValue shared_b;
  Tensor::InitOrtValue(DataTypeImpl::GetType<int8_t>(), TensorShape({2, 3}), b.data(),
                       OrtMemoryInfo(CPU, OrtAllocatorType::OrtDeviceAllocator), shared_b);

  for (bool disable_kleidi : {false, true}) {
    SCOPED_TRACE(disable_kleidi);
    SessionOptions options;
    ASSERT_STATUS_OK(options.AddInitializer("B", &shared_b));
    ASSERT_STATUS_OK(options.config_options.AddConfigEntry(kOrtSessionOptionsMlasDisableKleidiAi,
                                                           disable_kleidi ? "1" : "0"));

    OpTester test("DynamicQuantizeMatMul", 1, kMSDomain);
    test.AddInput<float>("A", {2}, {1.f, 1.f});
    test.AddInput<int8_t>("B", {2, 3}, b, true);
    test.AddInput<float>("b_scale", {1, 3}, {0.5f, 0.25f, 0.125f}, true);
    test.AddOutput<float>("Y", {3}, {2.5f, 1.75f, 1.125f});
    test.SetOutputAbsErr("Y", 0.01f);
    test.EnableSharingOfPrePackedWeightsAcrossSessions();
    test.Config(options).ConfigEp(DefaultCpuExecutionProvider()).RunWithConfig();
    if (!disable_kleidi) {
      EXPECT_EQ(test.GetSinglePrePackedWeightBufferSize(), kleidi_pack_size);
    }
  }
}

TEST(DynamicQuantizeMatMul, KleidiFallsBackForVectorWeights) {
  if (!HasArmSME()) GTEST_SKIP();

  OpTester test("DynamicQuantizeMatMul", 1, kMSDomain);
  test.AddInput<float>("A", {2, 2}, {1.f, 1.f, 1.f, 1.f});
  test.AddInput<int8_t>("B", {2}, {2, 3}, true);
  test.AddInput<float>("b_scale", {}, {0.5f}, true);
  test.AddOptionalInputEdge<int8_t>();
  test.AddOptionalInputEdge<float>();
  test.AddOutput<float>("Y", {2}, {2.5f, 2.5f});
  test.Run();
}

// Helper to build a tiny 2x3×4 case we reuse.
struct KleidiDynMatMulData {
  static constexpr int64_t M = 2;
  static constexpr int64_t K = 4;
  static constexpr int64_t N = 3;

  std::vector<float> a = {
      1.f, 2.f, 3.f, 4.f,
      -1.f, -2.f, -3.f, -4.f};
  std::vector<int8_t> b = {
      1, 0, -1,
      2, -1, 0,
      0, 1, 2,
      -2, 0, 1};
  std::vector<float> b_scale = {0.5f, 0.25f, 0.125f};
  std::vector<int8_t> b_zp = {0, 0, 0};

  std::vector<float> Reference(float bias0, float bias1, float bias2) const {
    std::vector<float> out(M * N, 0.f);
    for (int64_t m = 0; m < M; ++m) {
      for (int64_t n = 0; n < N; ++n) {
        float sum = 0.f;
        for (int64_t k = 0; k < K; ++k) {
          const float b_val = (static_cast<int32_t>(b[k * N + n]) - b_zp[n]) * b_scale[n];
          sum += a[m * K + k] * b_val;
        }
        const float bias = (n == 0 ? bias0 : n == 1 ? bias1
                                                    : bias2);
        out[m * N + n] = sum + bias;
      }
    }
    return out;
  }

  std::vector<float> Reference3D(float bias0, float bias1, float bias2, int64_t leading = 1) const {
    auto base = Reference(bias0, bias1, bias2);
    std::vector<float> out;
    out.reserve(leading * M * N);
    for (int64_t i = 0; i < leading; ++i) {
      out.insert(out.end(), base.begin(), base.end());
    }
    return out;
  }
};

// 1. Bias provided as initializer -> Kleidi packs bias and skips runtime add.
TEST(DynamicQuantizeMatMul, KleidiBiasInitializer) {
  if (!HasArmSME()) GTEST_SKIP();
  KleidiDynMatMulData data;
  const std::vector<float> bias = {0.25f, -0.5f, 1.125f};
  auto expected = data.Reference(bias[0], bias[1], bias[2]);

  OpTester test("DynamicQuantizeMatMul", 1, kMSDomain);
  test.AddInput<float>("A", {data.M, data.K}, data.a);
  test.AddInput<int8_t>("B", {data.K, data.N}, data.b, true /*initializer*/);
  test.AddInput<float>("b_scale", {data.N}, data.b_scale, true);
  test.AddInput<int8_t>("b_zero_point", {data.N}, data.b_zp, true /*initializer*/);
  test.AddInput<float>("bias", {data.N}, bias, true /*initializer*/);
  test.AddOutput<float>("Y", {data.M, data.N}, expected);
  test.SetOutputAbsErr("Y", 0.03f);
  test.Run();
}

TEST(DynamicQuantizeMatMul, KleidiSingletonBatchUsesTrailingWeightDimensions) {
  if (!HasArmSME()) GTEST_SKIP();
  KleidiDynMatMulData data;
  const std::vector<int64_t> b_shape{1, data.K, data.N};

  OpTester test("DynamicQuantizeMatMul", 1, kMSDomain);
  test.AddInput<float>("A", {data.M, data.K}, data.a);
  test.AddInput<int8_t>("B", b_shape, data.b, true);
  test.AddInput<float>("b_scale", {1, 1, data.N}, data.b_scale, true);
  test.AddOutput<float>("Y", {1, data.M, data.N}, data.Reference3D(0.f, 0.f, 0.f));
  test.SetOutputAbsErr("Y", 0.03f);

  OrtValue shared_b;
  Tensor::InitOrtValue(DataTypeImpl::GetType<int8_t>(), TensorShape(b_shape), data.b.data(),
                       OrtMemoryInfo(CPU, OrtAllocatorType::OrtDeviceAllocator), shared_b);
  SessionOptions options;
  ASSERT_STATUS_OK(options.AddInitializer("B", &shared_b));
  test.EnableSharingOfPrePackedWeightsAcrossSessions();
  test.Config(options).ConfigEp(DefaultCpuExecutionProvider()).RunWithConfig();
  EXPECT_EQ(test.GetSinglePrePackedWeightBufferSize(), MlasDynamicQgemmPackBSize(data.N, data.K, nullptr));
}

TEST(DynamicQuantizeMatMul, KleidiFallsBackForRowDependentScale) {
  if (!HasArmSME()) {
    GTEST_SKIP();
  }
  KleidiDynMatMulData data;
  auto expected = data.Reference(0.f, 0.f, 0.f);
  auto scales = data.b_scale;
  for (size_t n = 0; n < data.b_scale.size(); ++n) {
    scales.push_back(2.f * data.b_scale[n]);
    expected[data.b_scale.size() + n] *= 2.f;
  }

  OpTester test("DynamicQuantizeMatMul", 1, kMSDomain);
  test.AddInput<float>("A", {data.M, data.K}, data.a);
  test.AddInput<int8_t>("B", {data.K, data.N}, data.b, true);
  test.AddInput<float>("b_scale", {data.M, data.N}, scales, true);
  test.AddOutput<float>("Y", {data.M, data.N}, expected);
  test.SetOutputAbsErr("Y", 0.06f);
  test.ConfigEp(DefaultCpuExecutionProvider()).RunWithConfig();
}

// 2. Bias as runtime tensor -> exercise deferred bias add branch.
TEST(DynamicQuantizeMatMul, KleidiBiasRuntime) {
  if (!HasArmSME()) GTEST_SKIP();
  KleidiDynMatMulData data;
  const std::vector<float> bias = {1.0f, 0.0f, -0.75f};
  auto expected = data.Reference(bias[0], bias[1], bias[2]);

  OpTester test("DynamicQuantizeMatMul", 1, kMSDomain);
  test.AddInput<float>("A", {data.M, data.K}, data.a);
  test.AddInput<int8_t>("B", {data.K, data.N}, data.b, true);
  test.AddInput<float>("b_scale", {data.N}, data.b_scale, true);
  test.AddInput<int8_t>("b_zero_point", {data.N}, data.b_zp, true);
  test.AddInput<float>("bias", {data.N}, bias, false /*runtime*/);
  test.AddOutput<float>("Y", {data.M, data.N}, expected);
  test.SetOutputAbsErr("Y", 0.03f);
  test.Run();
}

// 3. Non-zero zero-points -> Kleidi pack rejected, falls back to generic path.
TEST(DynamicQuantizeMatMul, KleidiRejectsNonZeroZeroPoint) {
  if (!HasArmSME()) GTEST_SKIP();
  KleidiDynMatMulData data;
  data.b_zp = {1, 0, 0};                          // violates symmetry, Kleidi path disabled
  auto expected = data.Reference(0.f, 0.f, 0.f);  // still compare to reference

  OpTester test("DynamicQuantizeMatMul", 1, kMSDomain);
  test.AddInput<float>("A", {data.M, data.K}, data.a);
  test.AddInput<int8_t>("B", {data.K, data.N}, data.b, true);
  test.AddInput<float>("b_scale", {data.N}, data.b_scale, true);
  test.AddInput<int8_t>("b_zero_point", {data.N}, data.b_zp);
  test.AddOptionalInputEdge<float>();  // no bias
  test.AddOutput<float>("Y", {data.M, data.N}, expected);
  test.SetOutputAbsErr("Y", 0.03f);
  test.Run();  // succeeds, but exercises the “fallback” branch
}

// 4. Invalid scales -> Kleidi pack rejected.
TEST(DynamicQuantizeMatMul, KleidiRejectsInvalidScale) {
  if (!HasArmSME()) GTEST_SKIP();
  KleidiDynMatMulData data;
  data.b_scale[1] = 0.f;  // invalid
  auto expected = data.Reference(0.f, 0.f, 0.f);

  OpTester test("DynamicQuantizeMatMul", 1, kMSDomain);
  test.AddInput<float>("A", {data.M, data.K}, data.a);
  test.AddInput<int8_t>("B", {data.K, data.N}, data.b, true);
  test.AddInput<float>("b_scale", {data.N}, data.b_scale, true);
  test.AddInput<int8_t>("b_zero_point", {data.N}, data.b_zp, true);
  test.AddOptionalInputEdge<float>();
  test.AddOutput<float>("Y", {data.M, data.N}, expected);
  test.SetOutputAbsErr("Y", 0.03f);
  test.Run();
}

// 5. Unsupported B-shape (e.g., 3D) -> Kleidi pack rejected.
TEST(DynamicQuantizeMatMul, KleidiRejectsUnsupportedBShape) {
  if (!HasArmSME()) GTEST_SKIP();
  KleidiDynMatMulData data;
  std::vector<int8_t> b_3d;
  b_3d.reserve(2 * data.b.size());
  b_3d.insert(b_3d.end(), data.b.begin(), data.b.end());
  b_3d.insert(b_3d.end(), data.b.begin(), data.b.end());
  std::vector<int64_t> b_shape = {2, data.K, data.N};

  std::vector<float> b_scale_3d;
  b_scale_3d.reserve(2 * data.N);
  b_scale_3d.insert(b_scale_3d.end(), data.b_scale.begin(), data.b_scale.end());
  b_scale_3d.insert(b_scale_3d.end(), data.b_scale.begin(), data.b_scale.end());

  std::vector<int8_t> b_zp_3d;
  b_zp_3d.reserve(2 * data.N);
  b_zp_3d.insert(b_zp_3d.end(), data.b_zp.begin(), data.b_zp.end());
  b_zp_3d.insert(b_zp_3d.end(), data.b_zp.begin(), data.b_zp.end());

  auto expected = data.Reference3D(0.f, 0.f, 0.f, /*leading=*/2);

  OpTester test("DynamicQuantizeMatMul", 1, kMSDomain);
  test.AddInput<float>("A", {data.M, data.K}, data.a);
  test.AddInput<int8_t>("B", b_shape, b_3d, true);
  test.AddInput<float>("b_scale", {2, 1, data.N}, b_scale_3d, true);
  test.AddInput<int8_t>("b_zero_point", {2, 1, data.N}, b_zp_3d, true);

  test.AddOptionalInputEdge<float>();
  test.AddOutput<float>("Y", {2, data.M, data.N}, expected);
  test.SetOutputAbsErr("Y", 0.03f);
  test.Run();
}

// 6. Mismatched bias (runtime tensor) -> must be rejected at compute time.
TEST(DynamicQuantizeMatMul, KleidiBiasRuntimeShapeMismatch) {
  if (!HasArmSME()) GTEST_SKIP();
  KleidiDynMatMulData data;
  // Bias has only 1 element but N=3 — this must be rejected.
  const std::vector<float> bad_bias = {1.0f};

  OpTester test("DynamicQuantizeMatMul", 1, kMSDomain);
  test.AddInput<float>("A", {data.M, data.K}, data.a);
  test.AddInput<int8_t>("B", {data.K, data.N}, data.b, true /*initializer*/);
  test.AddInput<float>("b_scale", {data.N}, data.b_scale, true);
  test.AddInput<int8_t>("b_zero_point", {data.N}, data.b_zp, true);
  test.AddInput<float>("bias", {1}, bad_bias, false /*runtime*/);
  test.AddOutput<float>("Y", {data.M, data.N}, std::vector<float>(data.M * data.N, 0.0f));
  test.ConfigEp(DefaultCpuExecutionProvider())
      .Config(OpTester::ExpectResult::kExpectFailure,
              "bias tensor's element count must equal B's last dimension")
      .RunWithConfig();
}

// 7. Mismatched bias (constant initializer) -> KleidiAI pre-pack rejects -> falls back to ComputeCommon
// -> rejected
TEST(DynamicQuantizeMatMul, KleidiBiasInitializerShapeMismatch) {
  if (!HasArmSME()) GTEST_SKIP();
  KleidiDynMatMulData data;
  // Bias has only 1 element but N=3 — this must be rejected.
  const std::vector<float> bad_bias = {1.0f};

  OpTester test("DynamicQuantizeMatMul", 1, kMSDomain);
  test.AddInput<float>("A", {data.M, data.K}, data.a);
  test.AddInput<int8_t>("B", {data.K, data.N}, data.b, true /*initializer*/);
  test.AddInput<float>("b_scale", {data.N}, data.b_scale, true);
  test.AddInput<int8_t>("b_zero_point", {data.N}, data.b_zp, true);
  test.AddInput<float>("bias", {1}, bad_bias, true /*initializer*/);
  test.AddOutput<float>("Y", {data.M, data.N}, std::vector<float>(data.M * data.N, 0.0f));
  test.ConfigEp(DefaultCpuExecutionProvider())
      .Config(OpTester::ExpectResult::kExpectFailure,
              "bias tensor's element count must equal B's last dimension")
      .RunWithConfig();
}

#endif  // USE_KLEIDIAI

TEST(DynamicQuantizeMatMul, B_PerColumn_ND) {
  auto test_case = [&](const std::vector<int64_t>& input_shape,
                       const std::vector<int64_t>& weights_shape,
                       const std::vector<int64_t>& b_scale_zp_shape) {
    auto build_test_case = [&](ModelTestBuilder& builder) {
      auto* input_arg = builder.MakeInput<float>(input_shape, -1.0f, 1.0f);
      auto* output_arg = builder.MakeOutput();
      auto* weight = builder.MakeInitializer<int8_t>(weights_shape,
                                                     std::numeric_limits<int8_t>::min() / 2,
                                                     std::numeric_limits<int8_t>::max() / 2);

      // add DynamicQuantizeLinear
      auto* dql_output = builder.MakeIntermediate();
      auto* dql_scale = builder.MakeIntermediate();
      auto* dql_zp = builder.MakeIntermediate();
      builder.AddNode("DynamicQuantizeLinear", {input_arg}, {dql_output, dql_scale, dql_zp});

      // add MatMulInteger
      auto* matmul_integer_output = builder.MakeIntermediate();
      auto* B_zp_arg = builder.MakeInput<int8_t>(b_scale_zp_shape,
                                                 std::numeric_limits<int8_t>::min() / 2,
                                                 std::numeric_limits<int8_t>::max() / 2);
      builder.AddNode("MatMulInteger", {dql_output, weight, dql_zp, B_zp_arg}, {matmul_integer_output});

      // add Cast
      auto* cast_output = builder.MakeIntermediate();
      Node& cast_node = builder.AddNode("Cast", {matmul_integer_output}, {cast_output});
      cast_node.AddAttribute("to", (int64_t)1);

      // add Mul1
      auto* B_scale_arg = builder.MakeInput<float>(b_scale_zp_shape, -0.1f, 0.f);
      auto* mul1_output = builder.MakeIntermediate();
      builder.AddNode("Mul", {dql_scale, B_scale_arg}, {mul1_output});

      // add Mul2
      builder.AddNode("Mul", {mul1_output, cast_output}, {output_arg});
    };

    auto check_mp_reshape_graph = [&](InferenceSessionWrapper& session) {
      auto op_to_count = CountOpsInGraph(session.GetGraph());
      EXPECT_EQ(op_to_count["com.microsoft.DynamicQuantizeMatMul"], 1);
    };

    TransformerTester(build_test_case,
                      check_mp_reshape_graph,
                      TransformerLevel::Level1,
                      TransformerLevel::Level2,
                      12 /*opset_version*/,
                      1e-5 /*per_sample_tolerance*/,
                      1e-5 /*relative_per_sample_tolerance*/);
  };

  // Scale Scalar
  test_case({5, 4, 3}, {3, 4}, {1});

  // 2D B per-column
  test_case({5, 4, 3}, {3, 4}, {4});
  test_case({5, 4, 3}, {3, 4}, {1, 4});

  // ND B per-column
  test_case({15, 14, 13}, {15, 13, 27}, {15, 1, 27});
}

// Test that a bias tensor with length mismatched to B's last dimension is rejected.
// This reproduces a heap OOB read when bias is shorter than N.
TEST(DynamicQuantizeMatMul, BiasShapeMismatch) {
  constexpr int64_t M = 2;
  constexpr int64_t K = 4;
  constexpr int64_t N = 8;

  std::vector<float> A_data(M * K, 1.0f);
  std::vector<uint8_t> B_data(K * N, 128);
  std::vector<float> B_scale = {0.5f};
  std::vector<uint8_t> B_zero_point = {128};

  // Bias has only 1 element but N=8 — this must be rejected.
  std::vector<float> bad_bias = {1.0f};

  OpTester test("DynamicQuantizeMatMul", 1, onnxruntime::kMSDomain);
  test.AddInput<float>("A", {M, K}, A_data);
  test.AddInput<uint8_t>("B", {K, N}, B_data);
  test.AddInput<float>("b_scale", {1}, B_scale);
  test.AddInput<uint8_t>("b_zero_point", {1}, B_zero_point);
  test.AddInput<float>("bias", {1}, bad_bias);

  test.AddOutput<float>("Y", {M, N}, std::vector<float>(M * N, 0.0f));

  test.ConfigEp(DefaultCpuExecutionProvider())
      .Config(OpTester::ExpectResult::kExpectFailure,
              "bias tensor's element count must equal B's last dimension")
      .RunWithConfig();
}

}  // namespace test
}  // namespace onnxruntime
