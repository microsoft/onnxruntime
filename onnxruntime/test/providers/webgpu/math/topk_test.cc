// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <string>
#include <type_traits>
#include <vector>

#include "gtest/gtest.h"
#if defined(USE_WEBGPU) && !defined(ORT_USE_EP_API_ADAPTERS)
#include "core/providers/webgpu/webgpu_context.h"
#endif
#include "core/session/onnxruntime_session_options_config_keys.h"
#include "test/providers/provider_test_utils.h"
#include "test/util/include/default_providers.h"

namespace onnxruntime {
namespace test {

#ifdef USE_WEBGPU
// WebGPU chunked path (axis length > 2048, k <= 256) and fallbacks. The reference orders by value with NaN
// above all numbers and -0 equal to +0, then by the lower index, like the CPU TopK. Non-NaN values must match bit
// for bit, including the sign of zero.
template <typename T>
static void RunWebGpuTopKCase(const std::vector<int64_t>& dims, int64_t axis, int64_t k, int64_t largest,
                              const std::vector<float>& input_float,
                              const WebGpuExecutionProviderTestOptions* test_options = nullptr) {
  const int64_t rank = static_cast<int64_t>(dims.size());
  const int64_t ax = axis < 0 ? axis + rank : axis;
  int64_t outer = 1;
  int64_t inner = 1;
  for (int64_t d = 0; d < ax; ++d) outer *= dims[d];
  for (int64_t d = ax + 1; d < rank; ++d) inner *= dims[d];
  const int64_t n = dims[ax];

  std::vector<T> input_vals(input_float.size());
  std::vector<float> rounded(input_float.size());
  for (size_t i = 0; i < input_float.size(); ++i) {
    input_vals[i] = T(input_float[i]);
    if constexpr (std::is_same_v<T, MLFloat16>) {
      rounded[i] = input_vals[i].ToFloat();
    } else {
      rounded[i] = input_float[i];
    }
  }

  std::vector<int64_t> out_dims = dims;
  out_dims[ax] = k;
  std::vector<T> expected_vals(outer * k * inner);
  std::vector<int64_t> expected_indices(outer * k * inner);
  std::vector<int64_t> order(n);
  for (int64_t o = 0; o < outer; ++o) {
    for (int64_t in = 0; in < inner; ++in) {
      auto at = [&](int64_t j) { return rounded[(o * n + j) * inner + in]; };
      std::iota(order.begin(), order.end(), 0);
      std::partial_sort(order.begin(), order.begin() + k, order.end(), [&](int64_t a, int64_t b) {
        const float va = at(a);
        const float vb = at(b);
        const bool a_nan = std::isnan(va);
        const bool b_nan = std::isnan(vb);
        if (a_nan || b_nan) {
          return a_nan && b_nan ? a < b : (largest ? a_nan : b_nan);
        }
        if (va != vb) return largest ? va > vb : va < vb;
        return a < b;
      });
      for (int64_t j = 0; j < k; ++j) {
        const int64_t dst = (o * k + j) * inner + in;
        expected_vals[dst] = input_vals[(o * n + order[j]) * inner + in];
        expected_indices[dst] = order[j];
      }
    }
  }

  OpTester test("TopK", 11);
  if (axis != -1) test.AddAttribute("axis", axis);
  if (largest != 1) test.AddAttribute("largest", largest);
  test.AddInput<T>("X", dims, input_vals);
  test.AddInput<int64_t>("K", {1}, {k});
  test.AddOutput<T>("Values", out_dims, expected_vals);
  test.AddOutput<int64_t>("Indices", out_dims, expected_indices);
  test.SetCustomOutputVerifier([expected_vals, expected_indices](const std::vector<OrtValue>& fetches,
                                                                 const std::string& /*provider_type*/) {
    ASSERT_EQ(fetches.size(), 2u);
    const auto* values = fetches[0].Get<Tensor>().Data<T>();
    const auto* indices = fetches[1].Get<Tensor>().Data<int64_t>();
    size_t bad = 0;
    for (size_t i = 0; i < expected_vals.size(); ++i) {
      bool same_value = std::memcmp(&values[i], &expected_vals[i], sizeof(T)) == 0;
      if constexpr (std::is_same_v<T, float>) {
        same_value |= std::isnan(values[i]) && std::isnan(expected_vals[i]);
      } else {
        same_value |= values[i].IsNaN() && expected_vals[i].IsNaN();
      }
      if (!same_value || indices[i] != expected_indices[i]) {
        if (bad++ < 5) {
          ADD_FAILURE() << "output " << i << ": index " << indices[i] << " expected " << expected_indices[i];
        }
      }
    }
    EXPECT_EQ(bad, 0u);
  });
  SessionOptions session_options;
  ASSERT_STATUS_OK(session_options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
  test.Config(session_options)
      .ConfigEp(test_options ? WebGpuExecutionProviderWithTestOptions(*test_options) : DefaultWebGpuExecutionProvider())
      .RunWithConfig();
}

// The data is deterministic, and levels > 0 gives integers in [-levels, levels), so there are many ties.
static std::vector<float> WebGpuTopKData(size_t count, uint32_t seed, int levels) {
  std::vector<float> v(count);
  uint32_t s = seed;
  for (auto& x : v) {
    s = s * 1664525u + 1013904223u;
    const uint32_t r = s >> 8;
    x = levels > 0 ? static_cast<float>(static_cast<int>(r % (2 * levels)) - levels)
                   : static_cast<float>(r) / 16777216.0f * 20.0f - 10.0f;
  }
  return v;
}

TEST(TopKOperator, WebGpuChunkedDraftShape) {
  if (!DefaultWebGpuExecutionProvider()) GTEST_SKIP() << "WebGPU unavailable.";
  RunWebGpuTopKCase<float>({7, 248320}, -1, 16, 1, WebGpuTopKData(7 * 248320, 1, 0));
  RunWebGpuTopKCase<float>({7, 248320}, -1, 1, 1, WebGpuTopKData(7 * 248320, 1, 0));
  RunWebGpuTopKCase<float>({2, 248320}, -1, 16, 1, WebGpuTopKData(2 * 248320, 2, 40));
  // The same maximum in many places, across chunk borders and at the k-th place.
  std::vector<float> rep = WebGpuTopKData(2 * 248320, 3, 50);
  for (size_t i = 100; i < rep.size(); i += 2047) rep[i] = 1000.0f;
  RunWebGpuTopKCase<float>({2, 248320}, -1, 16, 1, rep);
}

// Lower limits spread the dispatch over more dimensions and split the input into storage buffer segments.
TEST(TopKOperator, WebGpuChunkedSegmentsAndLargeDispatch) {
  if (!DefaultWebGpuExecutionProvider()) GTEST_SKIP() << "WebGPU unavailable.";
  WebGpuExecutionProviderTestOptions options;
  options.max_storage_buffer_binding_size = 1 << 20;
  options.max_compute_workgroups_per_dimension = 256;
  for (int64_t k : {1, 16}) {
    RunWebGpuTopKCase<float>({300, 2049}, -1, k, 1, WebGpuTopKData(300 * 2049, 22, 0), &options);
  }
}

TEST(TopKOperator, WebGpuChunkedTies) {
  if (!DefaultWebGpuExecutionProvider()) GTEST_SKIP() << "WebGPU unavailable.";
  RunWebGpuTopKCase<float>({3, 5000}, -1, 17, 1, WebGpuTopKData(3 * 5000, 4, 3));
  RunWebGpuTopKCase<float>({2, 4097}, -1, 1, 0, WebGpuTopKData(2 * 4097, 5, 4));
  RunWebGpuTopKCase<float>({2, 4097}, -1, 1, 1, WebGpuTopKData(2 * 4097, 6, 0));
  RunWebGpuTopKCase<float>({1, 6144}, -1, 16, 0, std::vector<float>(6144, 1.0f));
  RunWebGpuTopKCase<float>({1, 6144}, -1, 16, 1, std::vector<float>(6144, 1.0f));
  RunWebGpuTopKCase<float>({2, 2049}, -1, 256, 0, WebGpuTopKData(2 * 2049, 7, 5));
}

TEST(TopKOperator, WebGpuChunkedManyLevels) {
  if (!DefaultWebGpuExecutionProvider()) GTEST_SKIP() << "WebGPU unavailable.";
  // With 256 candidates per chunk, 248320 elements require four dispatches and 70000 require three.
  RunWebGpuTopKCase<float>({2, 248320}, -1, 256, 1, WebGpuTopKData(2 * 248320, 8, 0));
  RunWebGpuTopKCase<float>({2, 248320}, -1, 256, 0, WebGpuTopKData(2 * 248320, 9, 30));
  RunWebGpuTopKCase<float>({3, 70000}, -1, 200, 1, WebGpuTopKData(3 * 70000, 10, 100));
}

TEST(TopKOperator, WebGpuChunkedSignedZeroAndInfinity) {
  if (!DefaultWebGpuExecutionProvider()) GTEST_SKIP() << "WebGPU unavailable.";
  for (int64_t largest = 0; largest <= 1; ++largest) {
    std::vector<float> z(8192, largest ? -1.0f : 1.0f);
    for (int i = 0; i < 40; ++i) z[i * 101] = i % 2 == 0 ? -0.0f : 0.0f;
    RunWebGpuTopKCase<float>({1, 8192}, -1, 16, largest, z);
  }
  // Fewer than k elements are above the lowest finite value, and the indices must still point into the row.
  const float inf = std::numeric_limits<float>::infinity();
  std::vector<float> v(5000, -inf);
  v[4999] = 1.0f;
  v[2] = std::numeric_limits<float>::lowest();
  RunWebGpuTopKCase<float>({1, 5000}, -1, 5, 1, v);
  std::vector<float> w(5000, inf);
  w[17] = 2.0f;
  RunWebGpuTopKCase<float>({1, 5000}, -1, 5, 0, w);
}

template <typename T>
static void CheckWebGpuTopKNaN() {
  const float nan = std::numeric_limits<float>::quiet_NaN();
  std::vector<float> input(2049);
  std::iota(input.begin(), input.end(), 0.0f);
  input[1] = nan;
  RunWebGpuTopKCase<T>({1, 2049}, -1, 2, 1, input);
  input[2048] = -nan;
  RunWebGpuTopKCase<T>({1, 2049}, -1, 2, 1, input);
  RunWebGpuTopKCase<T>({1, 2049}, -1, 2, 0, input);
  // For smallest-K, real NaNs must beat padding even when their sort keys are identical.
  std::fill(input.begin(), input.end(), nan);
  input.back() = 1.0f;
  RunWebGpuTopKCase<T>({1, 2049}, -1, 17, 0, input);
}

TEST(TopKOperator, WebGpuChunkedNaN) {
  if (!DefaultWebGpuExecutionProvider()) GTEST_SKIP() << "WebGPU unavailable.";
  CheckWebGpuTopKNaN<float>();
}

TEST(TopKOperator, WebGpuChunkedLevelBoundaries) {
  if (!DefaultWebGpuExecutionProvider()) GTEST_SKIP() << "WebGPU unavailable.";
  // With 256 candidates per chunk, 16384 elements take two dispatches and 16385 take three. With 16 candidates,
  // 262144 elements take two and 262145 take three.
  RunWebGpuTopKCase<float>({1, 16384}, -1, 256, 1, WebGpuTopKData(16384, 17, 0));
  RunWebGpuTopKCase<float>({1, 16385}, -1, 256, 1, WebGpuTopKData(16385, 18, 0));
  RunWebGpuTopKCase<float>({1, 262144}, -1, 16, 0, WebGpuTopKData(262144, 19, 25));
  RunWebGpuTopKCase<float>({1, 262145}, -1, 16, 0, WebGpuTopKData(262145, 20, 25));
}

// NaNs of both signs over three dispatches, with largest and smallest.
template <typename T>
static void CheckWebGpuTopKNaNThreeLevels() {
  const float nan = std::numeric_limits<float>::quiet_NaN();
  std::vector<float> input = WebGpuTopKData(2 * 16385, 21, 40);
  for (size_t i = 5; i < input.size(); i += 997) input[i] = (i / 997) % 2 == 0 ? nan : -nan;
  RunWebGpuTopKCase<T>({2, 16385}, -1, 256, 1, input);
  RunWebGpuTopKCase<T>({2, 16385}, -1, 256, 0, input);
}

TEST(TopKOperator, WebGpuChunkedNaNThreeLevels) {
  if (!DefaultWebGpuExecutionProvider()) GTEST_SKIP() << "WebGPU unavailable.";
  CheckWebGpuTopKNaNThreeLevels<float>();
}

TEST(TopKOperator, WebGpuChunkedHalf) {
#if defined(ORT_USE_EP_API_ADAPTERS)
  GTEST_SKIP() << "This test cannot query shader-f16 through the plugin provider.";
#else
  auto provider = DefaultWebGpuExecutionProvider();
  if (!provider) GTEST_SKIP() << "WebGPU unavailable.";
  const auto& context = webgpu::WebGpuContextFactory::GetContext(provider->GetDeviceId());
  if (!context.DeviceHasFeature(wgpu::FeatureName::ShaderF16)) GTEST_SKIP() << "WebGPU shader-f16 unavailable.";
  provider.reset();
  CheckWebGpuTopKNaN<MLFloat16>();
  RunWebGpuTopKCase<MLFloat16>({2, 248320}, -1, 16, 1, WebGpuTopKData(2 * 248320, 11, 0));
  RunWebGpuTopKCase<MLFloat16>({2, 30000}, -1, 64, 0, WebGpuTopKData(2 * 30000, 12, 20));
  CheckWebGpuTopKNaNThreeLevels<MLFloat16>();
  for (int64_t largest = 0; largest <= 1; ++largest) {
    std::vector<float> z(8192, largest ? -1.0f : 1.0f);
    for (int i = 0; i < 40; ++i) z[i * 101] = i % 2 == 0 ? -0.0f : 0.0f;
    RunWebGpuTopKCase<MLFloat16>({1, 8192}, -1, 16, largest, z);
  }
#endif
}

TEST(TopKOperator, WebGpuChunkedAxisAndFallback) {
  if (!DefaultWebGpuExecutionProvider()) GTEST_SKIP() << "WebGPU unavailable.";
  RunWebGpuTopKCase<float>({5000, 3}, 0, 16, 1, WebGpuTopKData(5000 * 3, 13, 10));
  RunWebGpuTopKCase<float>({2, 9000, 2}, 1, 33, 1, WebGpuTopKData(2 * 9000 * 2, 14, 10));
  RunWebGpuTopKCase<float>({0, 5000}, -1, 4, 1, {});
  RunWebGpuTopKCase<float>({1, 5000}, -1, 1, 1, WebGpuTopKData(5000, 16, 10));
  RunWebGpuTopKCase<float>({2, 5000}, -1, 300, 1, WebGpuTopKData(2 * 5000, 15, 10));
}
#endif  // USE_WEBGPU

}  // namespace test
}  // namespace onnxruntime
