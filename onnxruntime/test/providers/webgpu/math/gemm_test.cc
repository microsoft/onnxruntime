// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <cstdint>
#include <memory>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "gtest/gtest.h"
#include "core/providers/webgpu/webgpu_provider_options.h"
#include "core/session/onnxruntime_session_options_config_keys.h"
#include "test/providers/provider_test_utils.h"
#include "test/util/include/default_providers.h"

namespace onnxruntime {
namespace test {

#ifdef USE_WEBGPU
namespace {

const onnxruntime::RunOptions run_options = []() {
  onnxruntime::RunOptions options{};
  ORT_THROW_IF_ERROR(options.config_options.AddConfigEntry(kOpTesterRunOptionsConfigTestTunableOp, "true"));
  return options;
}();

const constexpr auto run_with_tunable_op = &run_options;

template <typename T>
void RunWebGpuGemmScalarBiasTest() {
  // Cover packed vec4, scalar, and transposed vec4 inputs with scalar output,
  // plus the reported transposed-A shape and Intel-subgroup-eligible shapes.
  for (const auto& dimensions : {std::tuple<int64_t, int64_t, int64_t>{4, 12, 4},
                                 {4, 11, 3},
                                 {4, 12, 3},
                                 {12288, 1, 1},
                                 {64, 36, 512},
                                 {64, 36, 513},
                                 {65, 35, 513}}) {
    const auto [rows, reduction_size, columns] = dimensions;
    const bool transpose_a = rows == 12288;
    const bool transpose_b = rows == 4 && reduction_size == 12 && columns == 3;
    SCOPED_TRACE(::testing::PrintToString(dimensions));
    for (const auto& bias_shape : {std::vector<int64_t>{}, {1}, {1, 1}}) {
      SCOPED_TRACE(::testing::PrintToString(bias_shape));
      for (float beta : {0.5f, 0.0f}) {
        SCOPED_TRACE(beta);
        ConfigOptions provider_options;
        // Keep FP16 on the packed/subgroup paths instead of subgroup-matrix.
        ASSERT_STATUS_OK(provider_options.AddConfigEntry(webgpu::options::kEnableMatmulFp32Accumulation, "1"));
        auto webgpu_ep = WebGpuExecutionProviderWithOptions(provider_options);
        if (!webgpu_ep) {
          GTEST_SKIP() << "WebGPU execution provider is not available";
        }
        SessionOptions options;
        ASSERT_STATUS_OK(options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));

        std::vector<T> a(rows * reduction_size);
        std::vector<T> b(reduction_size * columns);
        std::vector<T> expected(rows * columns);
        for (int64_t row = 0; row < rows; ++row) {
          const float a_value = static_cast<float>(row % 7 + 1) * 0.25f;
          for (int64_t k = 0; k < reduction_size; ++k) {
            a[transpose_a ? k * rows + row : row * reduction_size + k] = T(a_value);
          }
          for (int64_t column = 0; column < columns; ++column) {
            const float b_value = static_cast<float>(column % 5 - 2) * 0.5f;
            expected[row * columns + column] = T(0.5f * a_value * b_value * static_cast<float>(reduction_size) - 2.0f * beta);
          }
        }
        for (int64_t k = 0; k < reduction_size; ++k) {
          for (int64_t column = 0; column < columns; ++column) {
            b[transpose_b ? column * reduction_size + k : k * columns + column] = T(static_cast<float>(column % 5 - 2) * 0.5f);
          }
        }

        OpTester test("Gemm", 13);
        test.AddAttribute("alpha", 0.5f);
        test.AddAttribute("beta", beta);
        test.AddAttribute("transA", static_cast<int64_t>(transpose_a));
        test.AddAttribute("transB", static_cast<int64_t>(transpose_b));
        test.AddInput<T>("A", transpose_a ? std::vector<int64_t>{reduction_size, rows} : std::vector<int64_t>{rows, reduction_size}, a);
        test.AddInput<T>("B", transpose_b ? std::vector<int64_t>{columns, reduction_size} : std::vector<int64_t>{reduction_size, columns}, b, transpose_a);
        test.AddInput<T>("C", bias_shape, {T(-2.0f)}, transpose_a);
        test.AddOutput<T>("Y", {rows, columns}, expected);
        test.Config(options).ConfigEp(std::move(webgpu_ep)).RunWithConfig();
      }
    }
  }
}

template <typename T>
void RunWebGpuGemmPackedVec4TransposeTest() {
  struct Case {
    int64_t rows;
    int64_t reduction_size;
    int64_t columns;
    bool transpose_a;
    bool transpose_b;
  };
  // Chosen so both inputs select the vec4 packed path (shape[1] % 4 == 0) with
  // partial output tiles, for every transpose combination.
  const Case cases[] = {
      {7, 44, 12, false, false},
      {8, 44, 12, true, false},
      {7, 44, 12, false, true},
      {8, 44, 12, true, true},
  };
  for (const auto& c : cases) {
    SCOPED_TRACE(::testing::Message() << c.rows << "x" << c.reduction_size << "x" << c.columns
                                      << " transA=" << c.transpose_a << " transB=" << c.transpose_b);
    ConfigOptions provider_options;
    ASSERT_STATUS_OK(provider_options.AddConfigEntry(webgpu::options::kEnableMatmulFp32Accumulation, "1"));
    auto webgpu_ep = WebGpuExecutionProviderWithOptions(provider_options);
    if (!webgpu_ep) {
      GTEST_SKIP() << "WebGPU execution provider is not available";
    }
    SessionOptions options;
    ASSERT_STATUS_OK(options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));

    std::vector<float> a_logical(static_cast<size_t>(c.rows * c.reduction_size));
    std::vector<float> b_logical(static_cast<size_t>(c.reduction_size * c.columns));
    std::vector<float> bias(static_cast<size_t>(c.columns));
    for (size_t i = 0; i < a_logical.size(); ++i) {
      a_logical[i] = static_cast<float>(static_cast<int>(i % 17) - 8) / 8.0f;
    }
    for (size_t i = 0; i < b_logical.size(); ++i) {
      b_logical[i] = static_cast<float>(static_cast<int>(i % 13) - 6) / 8.0f;
    }
    for (size_t i = 0; i < bias.size(); ++i) {
      bias[i] = static_cast<float>(static_cast<int>(i % 5) - 2) * 0.25f;
    }
    std::vector<T> a(a_logical.size());
    std::vector<T> b(b_logical.size());
    std::vector<T> c_data(bias.size());
    for (int64_t m = 0; m < c.rows; ++m) {
      for (int64_t k = 0; k < c.reduction_size; ++k) {
        const size_t logical = static_cast<size_t>(m * c.reduction_size + k);
        const size_t physical = c.transpose_a ? static_cast<size_t>(k * c.rows + m) : logical;
        a[physical] = T(a_logical[logical]);
      }
    }
    for (int64_t k = 0; k < c.reduction_size; ++k) {
      for (int64_t n = 0; n < c.columns; ++n) {
        const size_t logical = static_cast<size_t>(k * c.columns + n);
        const size_t physical = c.transpose_b ? static_cast<size_t>(n * c.reduction_size + k) : logical;
        b[physical] = T(b_logical[logical]);
      }
    }
    std::vector<T> expected(static_cast<size_t>(c.rows * c.columns));
    for (int64_t m = 0; m < c.rows; ++m) {
      for (int64_t n = 0; n < c.columns; ++n) {
        double sum = 0.0;
        for (int64_t k = 0; k < c.reduction_size; ++k) {
          sum += static_cast<double>(a_logical[static_cast<size_t>(m * c.reduction_size + k)]) *
                 static_cast<double>(b_logical[static_cast<size_t>(k * c.columns + n)]);
        }
        expected[static_cast<size_t>(m * c.columns + n)] =
            T(static_cast<float>(0.5 * sum + 0.25 * static_cast<double>(bias[static_cast<size_t>(n)])));
      }
    }
    for (size_t i = 0; i < bias.size(); ++i) {
      c_data[i] = T(bias[i]);
    }

    OpTester test("Gemm", 13);
    test.AddAttribute("alpha", 0.5f);
    test.AddAttribute("beta", 0.25f);
    test.AddAttribute("transA", static_cast<int64_t>(c.transpose_a));
    test.AddAttribute("transB", static_cast<int64_t>(c.transpose_b));
    test.AddInput<T>("A", c.transpose_a ? std::vector<int64_t>{c.reduction_size, c.rows} : std::vector<int64_t>{c.rows, c.reduction_size},
                     a);
    test.AddInput<T>("B", c.transpose_b ? std::vector<int64_t>{c.columns, c.reduction_size} : std::vector<int64_t>{c.reduction_size, c.columns},
                     b, true);
    test.AddInput<T>("C", {c.columns}, c_data, true);
    test.AddOutput<T>("Y", {c.rows, c.columns}, expected);
    test.SetOutputAbsErr("Y", std::is_same_v<T, MLFloat16> ? 0.05f : 1e-4f);
    test.Config(options).ConfigEp(std::move(webgpu_ep)).RunWithConfig();
  }
}

}  // namespace

#endif

#if defined(USE_WEBGPU)
TEST(GemmOpTest, WebGpuScalarBiasFloat) {
  RunWebGpuGemmScalarBiasTest<float>();
}

TEST(GemmOpTest, WebGpuScalarBiasFloat16) {
  RunWebGpuGemmScalarBiasTest<MLFloat16>();
}

TEST(GemmOpTest, WebGpuPackedVec4TransposeFloat) {
  RunWebGpuGemmPackedVec4TransposeTest<float>();
}

TEST(GemmOpTest, WebGpuPackedVec4TransposeFloat16) {
  RunWebGpuGemmPackedVec4TransposeTest<MLFloat16>();
}

TEST(GemmOpTest, WebGpuPackedFp16LongReduction) {
  for (const auto& dimensions : {std::tuple<int64_t, int64_t, int64_t>{4, 900, 4},
                                 {4, 899, 3},
                                 {4, 900, 3},
                                 {64, 900, 512}}) {
    const auto [rows, reduction_size, columns] = dimensions;
    const bool transpose_b = rows == 4 && reduction_size == 900 && columns == 3;
    SCOPED_TRACE(rows);
    SCOPED_TRACE(reduction_size);
    SCOPED_TRACE(columns);
    ConfigOptions provider_options;
    ASSERT_STATUS_OK(provider_options.AddConfigEntry(webgpu::options::kEnableMatmulFp32Accumulation, "1"));
    auto webgpu_ep = WebGpuExecutionProviderWithOptions(provider_options);
    if (!webgpu_ep) {
      GTEST_SKIP() << "WebGPU execution provider is not available";
    }
    SessionOptions options;
    ASSERT_STATUS_OK(options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
    const MLFloat16 value{0.1f};
    const MLFloat16 expected{0.5f * value.ToFloat() * value.ToFloat() * static_cast<float>(reduction_size) + 0.25f};
    OpTester test("Gemm", 13);
    test.AddAttribute("alpha", 0.5f);
    test.AddAttribute("beta", 0.5f);
    test.AddAttribute("transB", static_cast<int64_t>(transpose_b));
    test.AddInput<MLFloat16>("A", {rows, reduction_size},
                             std::vector<MLFloat16>(rows * reduction_size, value));
    test.AddInput<MLFloat16>("B", transpose_b ? std::vector<int64_t>{columns, reduction_size} : std::vector<int64_t>{reduction_size, columns},
                             std::vector<MLFloat16>(reduction_size * columns, value));
    test.AddInput<MLFloat16>("C", {columns}, std::vector<MLFloat16>(columns, MLFloat16(0.5f)));
    test.AddOutput<MLFloat16>("Y", {rows, columns}, std::vector<MLFloat16>(rows * columns, expected));
    test.SetOutputAbsErr("Y", 0.01f);
    test.Config(options).ConfigEp(std::move(webgpu_ep)).RunWithConfig();
  }
}

TEST(GemmOpTest, WebGpuPackedFp16SplitKCancellation) {
  ConfigOptions provider_options;
  ASSERT_STATUS_OK(provider_options.AddConfigEntry(webgpu::options::kEnableMatmulFp32Accumulation, "1"));
  auto webgpu_ep = WebGpuExecutionProviderWithOptions(provider_options);
  if (!webgpu_ep) {
    GTEST_SKIP() << "WebGPU execution provider is not available";
  }
  constexpr int64_t reduction_size = 1024;
  constexpr int64_t columns = 16;
  std::vector<MLFloat16> weights(reduction_size * columns);
  for (int64_t reduction_index = 0; reduction_index < reduction_size; ++reduction_index) {
    for (int64_t column = 0; column < columns; ++column) {
      weights[reduction_index * columns + column] = MLFloat16(reduction_index < 512 ? 512.0f : -512.0f);
    }
  }
  for (int64_t column = 0; column < columns; ++column) {
    weights[column] = MLFloat16(513.0f);
  }
  SessionOptions options;
  ASSERT_STATUS_OK(options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
  OpTester test("Gemm", 13);
  test.AddInput<MLFloat16>("A", {8, reduction_size}, std::vector<MLFloat16>(8 * reduction_size, MLFloat16(1.0f)));
  test.AddInput<MLFloat16>("B", {reduction_size, columns}, weights, true);
  test.AddOutput<MLFloat16>("Y", {8, columns}, std::vector<MLFloat16>(8 * columns, MLFloat16(1.0f)));
  test.Config(options).ConfigEp(std::move(webgpu_ep)).RunWithConfig();
}

TEST(GemmOpTest, WebGpuIntelEligibleFp16LongReductionCancellation) {
  ConfigOptions provider_options;
  ASSERT_STATUS_OK(provider_options.AddConfigEntry(webgpu::options::kEnableMatmulFp32Accumulation, "1"));
  auto webgpu_ep = WebGpuExecutionProviderWithOptions(provider_options);
  if (!webgpu_ep) {
    GTEST_SKIP() << "WebGPU execution provider is not available";
  }

  constexpr int64_t rows = 64;
  constexpr int64_t reduction_size = 1024;
  constexpr int64_t columns = 512;
  std::vector<MLFloat16> weights(reduction_size * columns);
  for (int64_t reduction_index = 0; reduction_index < reduction_size; ++reduction_index) {
    const float value = reduction_index < reduction_size / 2 ? 512.0f : -512.0f;
    for (int64_t column = 0; column < columns; ++column) {
      weights[reduction_index * columns + column] = MLFloat16(value);
    }
  }
  for (int64_t column = 0; column < columns; ++column) {
    weights[column] = MLFloat16(513.0f);
  }

  SessionOptions options;
  ASSERT_STATUS_OK(options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));

  OpTester test("Gemm", 13);
  test.AddInput<MLFloat16>("A", {rows, reduction_size},
                           std::vector<MLFloat16>(rows * reduction_size, MLFloat16(1.0f)));
  test.AddInput<MLFloat16>("B", {reduction_size, columns}, weights, true);
  test.AddOutput<MLFloat16>("Y", {rows, columns},
                            std::vector<MLFloat16>(rows * columns, MLFloat16(1.0f)));
  test.Config(options).ConfigEp(std::move(webgpu_ep)).RunWithConfig();
}

// Test int32 with M=128, K=128, N=128, transA=True
TEST(GemmOpTest, GemmTransA_int32_128x128x128) {
  OpTester test("Gemm", 13);

  test.AddAttribute("transA", (int64_t)1);  // transposeA = 1
  test.AddAttribute("transB", (int64_t)0);
  test.AddAttribute("alpha", 1.0f);
  test.AddAttribute("beta", 1.0f);

  const int64_t M = 128, K = 128, N = 128;

  // Initialize input matrices with int values
  std::vector<int32_t> A_data(K * M);  // A shape is {K, M} because transposeA=1
  std::vector<int32_t> B_data(K * N);
  std::vector<int32_t> C_data(M * N);

  // Fill A matrix with pattern (will be transposed)
  for (int64_t i = 0; i < K * M; ++i) {
    A_data[i] = static_cast<int32_t>((i % 7) + 1);
  }

  // Fill B matrix with pattern
  for (int64_t i = 0; i < K * N; ++i) {
    B_data[i] = static_cast<int32_t>((i % 5) + 1);
  }

  // Fill C matrix (bias) with small values
  for (int64_t i = 0; i < M * N; ++i) {
    C_data[i] = static_cast<int32_t>((i % 3) + 1);
  }

  // Calculate expected output: Y = alpha * A^T * B + beta * C
  std::vector<int32_t> Y_data(M * N, 0);
  for (int64_t i = 0; i < M; ++i) {
    for (int64_t j = 0; j < N; ++j) {
      int64_t sum = 0;
      for (int64_t k = 0; k < K; ++k) {
        // A is transposed, so A^T[i][k] = A[k][i]
        sum += static_cast<int64_t>(A_data[k * M + i]) * static_cast<int64_t>(B_data[k * N + j]);
      }
      Y_data[i * N + j] = static_cast<int32_t>(sum + C_data[i * N + j]);  // alpha=1.0, beta=1.0
    }
  }

  test.AddInput<int32_t>("A", {K, M}, A_data);  // A shape is {K, M} because transA=True
  test.AddInput<int32_t>("B", {K, N}, B_data);
  test.AddInput<int32_t>("C", {M, N}, C_data);
  test.AddOutput<int32_t>("Y", {M, N}, Y_data);

  test.ConfigExcludeEps({kQnnExecutionProvider, kCpuExecutionProvider, kCoreMLExecutionProvider})
      .Config(run_with_tunable_op)
      .RunWithConfig();
}
#endif  // defined(USE_WEBGPU)

}  // namespace test
}  // namespace onnxruntime
