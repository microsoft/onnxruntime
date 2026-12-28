// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// Numerical checks for the MatMul/Gemm shapes that the Intel subgroup kernels handle: unaligned dimensions,
// batching, alpha, bias and Split-K-shaped products. They run on every WebGPU device; on gen-12hp they exercise the
// subgroup-16 kernel and elsewhere the other MatMul/Gemm paths.

#include <cstdint>
#include <memory>
#include <string>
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

namespace {

// Position-dependent values: multiples of 0.25 in [-0.5, 0.5] for floating point, small integers otherwise. Every
// product and partial sum is exactly representable, so the result does not depend on the summation order.
template <typename T>
T TestValue(uint64_t index, uint32_t salt) {
  uint32_t h = static_cast<uint32_t>(index) * 2654435761u + salt * 40503u;
  h ^= h >> 15;
  h *= 2246822519u;
  h ^= h >> 13;
  if constexpr (std::is_same_v<T, int32_t>) {
    return static_cast<int32_t>(h % 5) - 2;
  } else if constexpr (std::is_same_v<T, uint32_t>) {
    return h % 4;
  } else {
    return T(static_cast<float>(static_cast<int>(h % 5) - 2) * 0.25f);
  }
}

template <typename T>
std::vector<T> MakeData(int64_t count, uint32_t salt) {
  std::vector<T> data(static_cast<size_t>(count));
  for (int64_t i = 0; i < count; ++i) {
    data[static_cast<size_t>(i)] = TestValue<T>(static_cast<uint64_t>(i), salt);
  }
  return data;
}

template <typename T>
double ToDouble(const T& value) {
  return static_cast<double>(static_cast<float>(value));
}

template <>
double ToDouble<int32_t>(const int32_t& value) {
  return static_cast<double>(value);
}

template <>
double ToDouble<uint32_t>(const uint32_t& value) {
  return static_cast<double>(value);
}

template <typename T>
T FromDouble(double value) {
  if constexpr (std::is_same_v<T, int32_t> || std::is_same_v<T, uint32_t>) {
    return static_cast<T>(value);
  } else {
    return T(static_cast<float>(value));
  }
}

// batch x [m, k] times [k, n], with B shared (b_batch == 1) or batched, then `alpha` and an optional bias.
template <typename T>
std::vector<T> Reference(const std::vector<T>& a, const std::vector<T>& b, int64_t batch, int64_t b_batch, int64_t m,
                         int64_t k, int64_t n, float alpha, const std::vector<T>* c, int64_t c_rows) {
  std::vector<T> y(static_cast<size_t>(batch * m * n));
  for (int64_t bi = 0; bi < batch; ++bi) {
    const int64_t bb = b_batch == 1 ? 0 : bi;
    for (int64_t i = 0; i < m; ++i) {
      for (int64_t j = 0; j < n; ++j) {
        double acc = 0;
        for (int64_t kk = 0; kk < k; ++kk) {
          acc += ToDouble(a[static_cast<size_t>((bi * m + i) * k + kk)]) *
                 ToDouble(b[static_cast<size_t>((bb * k + kk) * n + j)]);
        }
        double value = acc * alpha;
        if (c != nullptr) {
          value += ToDouble((*c)[static_cast<size_t>(c_rows == 1 ? j : i * n + j)]);
        }
        y[static_cast<size_t>((bi * m + i) * n + j)] = FromDouble<T>(value);
      }
    }
  }
  return y;
}

std::unique_ptr<IExecutionProvider> MakeEp(bool fp32_accumulation) {
  ConfigOptions provider_options;
  EXPECT_STATUS_OK(provider_options.AddConfigEntry(webgpu::options::kEnableMatmulFp32Accumulation,
                                                   fp32_accumulation ? "1" : "0"));
  return WebGpuExecutionProviderWithOptions(provider_options);
}

struct MatMulCase {
  int64_t batch;
  int64_t b_batch;
  int64_t m;
  int64_t k;
  int64_t n;
};

// c_kind: 0 = no bias, 1 = bias of shape [N], 2 = bias of shape [M, N].
struct GemmCase {
  int64_t m;
  int64_t k;
  int64_t n;
  float alpha;
  int c_kind;
};

template <typename T>
void RunMatMul(const MatMulCase& c, bool fp32_accumulation) {
  SCOPED_TRACE("MatMul batch=" + std::to_string(c.batch) + " b_batch=" + std::to_string(c.b_batch) +
               " M=" + std::to_string(c.m) + " K=" + std::to_string(c.k) + " N=" + std::to_string(c.n) +
               " fp32_accumulation=" + std::to_string(fp32_accumulation));
  auto ep = MakeEp(fp32_accumulation);
  if (!ep) {
    GTEST_SKIP() << "WebGPU execution provider is not available";
  }
  SessionOptions options;
  ASSERT_STATUS_OK(options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
  const auto a = MakeData<T>(c.batch * c.m * c.k, 1);
  const auto b = MakeData<T>(c.b_batch * c.k * c.n, 2);
  OpTester test("MatMul", 13);
  test.AddInput<T>("A", c.batch == 1 ? std::vector<int64_t>{c.m, c.k} : std::vector<int64_t>{c.batch, c.m, c.k}, a);
  test.AddInput<T>("B", c.b_batch == 1 ? std::vector<int64_t>{c.k, c.n} : std::vector<int64_t>{c.b_batch, c.k, c.n},
                   b);
  test.AddOutput<T>("Y", c.batch == 1 ? std::vector<int64_t>{c.m, c.n} : std::vector<int64_t>{c.batch, c.m, c.n},
                    Reference<T>(a, b, c.batch, c.b_batch, c.m, c.k, c.n, 1.0f, nullptr, 0));
  test.SetOutputAbsErr("Y", 1e-3f);
  test.Config(options).ConfigEp(std::move(ep)).RunWithConfig();
}

template <typename T>
void RunGemm(const GemmCase& c, bool fp32_accumulation) {
  SCOPED_TRACE("Gemm M=" + std::to_string(c.m) + " K=" + std::to_string(c.k) + " N=" + std::to_string(c.n) +
               " alpha=" + std::to_string(c.alpha) + " c_kind=" + std::to_string(c.c_kind) +
               " fp32_accumulation=" + std::to_string(fp32_accumulation));
  auto ep = MakeEp(fp32_accumulation);
  if (!ep) {
    GTEST_SKIP() << "WebGPU execution provider is not available";
  }
  SessionOptions options;
  ASSERT_STATUS_OK(options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
  const auto a = MakeData<T>(c.m * c.k, 3);
  const auto b = MakeData<T>(c.k * c.n, 4);
  const int64_t c_rows = c.c_kind == 2 ? c.m : 1;
  std::vector<T> bias;
  if (c.c_kind != 0) {
    bias = MakeData<T>(c_rows * c.n, 5);
  }
  OpTester test("Gemm", 13);
  test.AddAttribute("alpha", c.alpha);
  test.AddAttribute("beta", 1.0f);
  test.AddInput<T>("A", {c.m, c.k}, a);
  test.AddInput<T>("B", {c.k, c.n}, b);
  if (c.c_kind != 0) {
    test.AddInput<T>("C", c.c_kind == 2 ? std::vector<int64_t>{c.m, c.n} : std::vector<int64_t>{c.n}, bias);
  }
  test.AddOutput<T>("Y", {c.m, c.n},
                    Reference<T>(a, b, 1, 1, c.m, c.k, c.n, c.alpha, c.c_kind != 0 ? &bias : nullptr, c_rows));
  test.SetOutputAbsErr("Y", 1e-3f);
  test.Config(options).ConfigEp(std::move(ep)).RunWithConfig();
}

}  // namespace

// Unaligned and batched shapes, with a batched B for the second.
TEST(MatMulSubgroupTest, UnalignedAndBatched) {
  const MatMulCase cases[] = {{3, 1, 64, 100, 512}, {3, 3, 77, 35, 515}};
  for (const auto& c : cases) {
    RunMatMul<float>(c, false);
    RunMatMul<MLFloat16>(c, false);
  }
  RunMatMul<MLFloat16>(cases[1], true);
}

// An unaligned Gemm with alpha and a bias, and a Split-K-shaped one (small output, long K) that the packed Gemm
// handles where it is faster.
TEST(GemmSubgroupTest, AlphaBiasAndSplitKShape) {
  const GemmCase unaligned{77, 35, 515, 0.5f, 1};
  const GemmCase split_k_shaped{64, 1024, 512, 1.0f, 1};
  for (const auto& c : {unaligned, split_k_shaped}) {
    RunGemm<float>(c, false);
    RunGemm<MLFloat16>(c, false);
  }
}

// Split-K is only implemented for floating point data: integer products of a Split-K shape must stay on the subgroup
// kernel when they are large enough for it, and use the plain packed Gemm otherwise.
TEST(GemmSubgroupTest, IntegerSplitKShape) {
  for (const GemmCase& c : {GemmCase{64, 1024, 512, 1.0f, 1}, GemmCase{32, 1024, 128, 1.0f, 1}}) {
    RunGemm<int32_t>(c, false);
    RunGemm<uint32_t>(c, false);
  }
}

}  // namespace test
}  // namespace onnxruntime
