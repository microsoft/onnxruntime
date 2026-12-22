// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <cmath>
#include <memory>
#include <random>
#include <type_traits>
#include <vector>

#include "gtest/gtest.h"
#include "test/common/tensor_op_test_utils.h"
#include "test/providers/provider_test_utils.h"
#include "test/util/include/default_providers.h"

namespace onnxruntime::test {
namespace {

template <typename T>
float RoundTo(float value) {
  if constexpr (std::is_same_v<T, MLFloat16>) {
    return MLFloat16(value).ToFloat();
  } else if constexpr (std::is_same_v<T, BFloat16>) {
    return BFloat16(value).ToFloat();
  } else {
    return value;
  }
}

template <typename T>
std::vector<T> ToTensorType(const std::vector<float>& data) {
  if constexpr (std::is_same_v<T, MLFloat16>) {
    return ToFloat16(data);
  } else if constexpr (std::is_same_v<T, BFloat16>) {
    return ToBFloat16(data);
  } else {
    return data;
  }
}

std::vector<float> RandomValues(size_t count, float low, float high, std::mt19937& gen) {
  std::uniform_real_distribution<float> dist(low, high);
  std::vector<float> values(count);
  for (float& v : values) {
    v = dist(gen);
  }
  return values;
}

struct SandwichNormCase {
  int rows;
  int hidden;
  bool with_update;
  bool with_residual_out;
  bool constant_scales;  // initializer scales take the programmatic-dependent-launch path
};

// The reference of the schema: float arithmetic, rounding to T after the normalized update, after the residual add
// and for Y.
template <typename T>
void RunSandwichNormCase(const SandwichNormCase& c, float tolerance) {
  std::vector<std::unique_ptr<IExecutionProvider>> providers;
  if (auto cuda = DefaultCudaExecutionProvider()) {
    providers.push_back(std::move(cuda));
  }
  if (providers.empty()) {
    GTEST_SKIP() << "SandwichNorm is implemented for CUDA only";
  }

  constexpr float kEpsilon = 1e-5f;
  constexpr float kPostEpsilon = 1e-6f;
  std::mt19937 gen(static_cast<uint32_t>(c.rows * 131 + c.hidden));
  const size_t count = static_cast<size_t>(c.rows) * c.hidden;
  std::vector<float> residual = RandomValues(count, -4.f, 4.f, gen);
  std::vector<float> update = RandomValues(count, -60.f, 60.f, gen);
  for (float& v : residual) v = RoundTo<T>(v);
  for (float& v : update) v = RoundTo<T>(v);
  const std::vector<float> scale = RandomValues(c.hidden, 0.5f, 1.5f, gen);
  const std::vector<float> post_scale = RandomValues(c.hidden, 0.05f, 0.3f, gen);

  std::vector<float> r(count);
  std::vector<float> y(count);
  for (int row = 0; row < c.rows; ++row) {
    const size_t base = static_cast<size_t>(row) * c.hidden;
    if (c.with_update) {
      double sum = 0.0;
      for (int i = 0; i < c.hidden; ++i) sum += static_cast<double>(update[base + i]) * update[base + i];
      const float inv = 1.f / std::sqrt(static_cast<float>(sum / c.hidden) + kPostEpsilon);
      for (int i = 0; i < c.hidden; ++i) {
        r[base + i] = RoundTo<T>(residual[base + i] + RoundTo<T>(update[base + i] * inv * post_scale[i]));
      }
    } else {
      for (int i = 0; i < c.hidden; ++i) r[base + i] = residual[base + i];
    }
    double sum = 0.0;
    for (int i = 0; i < c.hidden; ++i) sum += static_cast<double>(r[base + i]) * r[base + i];
    const float inv = 1.f / std::sqrt(static_cast<float>(sum / c.hidden) + kEpsilon);
    for (int i = 0; i < c.hidden; ++i) y[base + i] = RoundTo<T>(r[base + i] * inv * scale[i]);
  }

  const std::vector<int64_t> dims = {c.rows, c.hidden};
  OpTester test("SandwichNorm", 1, onnxruntime::kMSDomain);
  test.AddAttribute<float>("epsilon", kEpsilon);
  test.AddAttribute<float>("post_epsilon", kPostEpsilon);
  test.AddInput<T>("residual", dims, ToTensorType<T>(residual));
  if (c.with_update) {
    test.AddInput<T>("update", dims, ToTensorType<T>(update));
  } else {
    test.AddOptionalInputEdge<T>();
  }
  test.AddInput<float>("scale", {c.hidden}, scale, c.constant_scales);
  if (c.with_update) {
    test.AddInput<float>("post_scale", {c.hidden}, post_scale, c.constant_scales);
  } else {
    test.AddOptionalInputEdge<float>();
  }
  test.AddOutput<T>("Y", dims, ToTensorType<T>(y));
  if (c.with_residual_out) {
    test.AddOutput<T>("residual_out", dims, ToTensorType<T>(r));
  }
  test.SetOutputTolerance(tolerance, tolerance);
  test.Run(OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &providers);
}

}  // namespace

// Hidden sizes cover the 16-byte vectorized kernel (H a multiple of 16 bytes) and the scalar one, the 256- and
// 1024-thread blocks and one to eight values per thread; Muse Glimmer uses H = 6656. 1024 rows and more take the
// streaming kernel.
TEST(SandwichNormTest, BFloat16) {
  for (const SandwichNormCase& c : {SandwichNormCase{4, 6656, true, true, true},
                                    SandwichNormCase{3, 6656, false, false, true},
                                    SandwichNormCase{2, 6656, true, false, false},
                                    SandwichNormCase{5, 1001, true, true, true},
                                    SandwichNormCase{2, 20000, true, true, true},
                                    SandwichNormCase{1, 64, true, true, false},
                                    SandwichNormCase{1030, 6656, true, true, true},
                                    SandwichNormCase{1024, 6656, false, true, false},
                                    SandwichNormCase{1100, 1001, true, true, true},
                                    SandwichNormCase{1024, 20000, true, false, true}}) {
    SCOPED_TRACE(testing::Message() << "rows=" << c.rows << " hidden=" << c.hidden << " update=" << c.with_update
                                    << " residual_out=" << c.with_residual_out << " constant=" << c.constant_scales);
    RunSandwichNormCase<BFloat16>(c, 1.6e-2f);
  }
}

TEST(SandwichNormTest, Float16) {
  for (const SandwichNormCase& c : {SandwichNormCase{4, 2048, true, true, true},
                                    SandwichNormCase{3, 1001, true, true, false},
                                    SandwichNormCase{2, 512, false, true, true}}) {
    SCOPED_TRACE(testing::Message() << "rows=" << c.rows << " hidden=" << c.hidden << " update=" << c.with_update);
    RunSandwichNormCase<MLFloat16>(c, 2e-3f);
  }
}

TEST(SandwichNormTest, Float) {
  for (const SandwichNormCase& c : {SandwichNormCase{3, 7, true, true, false},
                                    SandwichNormCase{2, 4096, true, true, true},
                                    SandwichNormCase{2, 33, false, false, true}}) {
    SCOPED_TRACE(testing::Message() << "rows=" << c.rows << " hidden=" << c.hidden << " update=" << c.with_update);
    RunSandwichNormCase<float>(c, 1e-5f);
  }
}

TEST(SandwichNormTest, UpdateRequiresPostScale) {
  std::vector<std::unique_ptr<IExecutionProvider>> providers;
  if (auto cuda = DefaultCudaExecutionProvider()) {
    providers.push_back(std::move(cuda));
  }
  if (providers.empty()) {
    GTEST_SKIP() << "SandwichNorm is implemented for CUDA only";
  }
  OpTester test("SandwichNorm", 1, onnxruntime::kMSDomain);
  test.AddInput<float>("residual", {1, 4}, {1.f, 2.f, 3.f, 4.f});
  test.AddInput<float>("update", {1, 4}, {1.f, 1.f, 1.f, 1.f});
  test.AddInput<float>("scale", {4}, {1.f, 1.f, 1.f, 1.f});
  test.AddOptionalInputEdge<float>();
  test.AddOutput<float>("Y", {1, 4}, {0.f, 0.f, 0.f, 0.f});
  test.Run(OpTester::ExpectResult::kExpectFailure, "post_scale is required with update", {}, nullptr, &providers);
}

}  // namespace onnxruntime::test
