// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#if defined(USE_WEBGPU) && !defined(ORT_USE_EP_API_ADAPTERS) && !defined(__wasm__) && !defined(USE_EXTERNAL_DAWN)

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "core/session/onnxruntime_session_options_config_keys.h"
#include "test/common/tensor_op_test_utils.h"
#include "test/providers/provider_test_utils.h"
#include "test/providers/webgpu/webgpu_context_test_helper.h"
#include "test/util/include/default_providers.h"

namespace onnxruntime::test {
namespace {

template <typename T>
void CheckSharedKvMean(std::unique_ptr<IExecutionProvider> ep, int length, int seq = 1) {
  constexpr int kv_heads = 2, reps = 3, heads = kv_heads * reps, dim = 96;
  OpTester test("GroupQueryAttention", 1, kMSDomain);
  test.AddAttribute<int64_t>("num_heads", heads);
  test.AddAttribute<int64_t>("kv_num_heads", kv_heads);
  test.AddInput<T>("query", {1, seq, heads * dim}, std::vector<T>(seq * heads * dim, T(0.0f)));
  test.AddInput<T>("key", {1, 0, kv_heads * dim}, {});
  test.AddInput<T>("value", {1, 0, kv_heads * dim}, {});

  std::vector<T> values(kv_heads * length * dim);
  std::vector<T> expected(seq * heads * dim);
  // The exact sum retains both small terms of [32000, x, -32000, x].
  // Accumulating V in fp16 loses them, even though no input or output overflows.
  ASSERT_EQ(length % 4, 0);
  for (int h = 0; h < kv_heads; ++h) {
    for (int d = 0; d < dim; ++d) {
      const auto x = static_cast<float>(1 + h * 2 + d % 3);
      double sum = 0.0;
      for (int t = 0; t < length; ++t) {
        const float v = t % 2 ? x : (t % 4 ? -32000.0f : 32000.0f);
        values[(h * length + t) * dim + d] = T(v);
        sum += v;
        const int row = t - (length - seq);
        if (row >= 0) {
          for (int r = 0; r < reps; ++r) {
            expected[(row * heads + h * reps + r) * dim + d] = T(static_cast<float>(sum / (t + 1)));
          }
        }
      }
    }
  }
  test.AddInput<T>("past_key", {1, kv_heads, length, dim}, std::vector<T>(values.size(), T(0.0f)));
  test.AddInput<T>("past_value", {1, kv_heads, length, dim}, values);
  test.AddInput<int32_t>("seqlens_k", {1}, {length - 1});
  test.AddInput<int32_t>("total_sequence_length", {1}, {length}, true);
  test.AddOutput<T>("output", {1, seq, heads * dim}, expected);
  test.SetOutputAbsErr("output", 0.001f);
  test.SetOutputRelErr("output", 0.0f);
  SessionOptions options;
  ASSERT_STATUS_OK(options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
  test.Config(options).ConfigEp(std::move(ep)).RunWithConfig();
}

TEST(GroupQueryAttentionTest, WebGPU_WithoutSubgroups_PrefillAndDecode) {
  for (const int seq : {1, 32}) {
    SCOPED_TRACE(seq);
    RunWithExternalCompletionContext([seq](auto& context, auto&, auto&, auto& ep) {
      ASSERT_FALSE(context.DeviceHasFeature(wgpu::FeatureName::Subgroups));
      CheckSharedKvMean<float>(std::move(ep), 60, seq);
    });
  }
}

TEST(GroupQueryAttentionTest, WebGPU_SegmentedQuantizedPrefillAndChunk) {
  constexpr int length = 480, dim = 64, heads = 2, words = 1 + dim / 4;
  for (const int seq : {2, 32}) {
    SCOPED_TRACE(seq);
    ConfigOptions config;
    ASSERT_STATUS_OK(config.AddConfigEntry(webgpu::options::kKvCacheQuantizationBits, "8"));
    WebGpuExecutionProviderTestOptions limits{};
    limits.max_storage_buffer_binding_size = 16 * 1024;
    auto ep = WebGpuExecutionProviderWithTestOptions(config, limits);
    ASSERT_NE(ep, nullptr);
    OpTester test("GroupQueryAttention", 1, kMSDomain);
    test.AddAttribute<int64_t>("num_heads", heads);
    test.AddAttribute<int64_t>("kv_num_heads", 1);
    test.AddInput<float>("query", {1, seq, heads * dim}, std::vector<float>(seq * heads * dim, 0.0f));
    test.AddInput<float>("key", {1, 0, dim}, {});
    test.AddInput<float>("value", {1, 0, dim}, {});
    test.AddInput<float>("past_key", {1, 1, length, words}, std::vector<float>(length * words, 0.0f));
    // Scale = 1, four offset-binary +1s per word. Only the second binding has nonzero values.
    std::vector<float> cache(length * words, 0.0f);
    for (int t = length - seq; t < length; ++t) {
      cache[t * words] = 1.0f;
      std::fill_n(cache.begin() + t * words + 1, words - 1, std::bit_cast<float>(uint32_t{0x81818181}));
    }
    test.AddInput<float>("past_value", {1, 1, length, words}, cache);
    test.AddInput<int32_t>("seqlens_k", {1}, {length - 1});
    test.AddInput<int32_t>("total_sequence_length", {1}, {length}, true);
    std::vector<float> expected(seq * heads * dim);
    for (int i = 0; i < seq; ++i) {
      const auto mean = static_cast<float>(i + 1) / static_cast<float>(length - seq + i + 1);
      std::fill_n(expected.begin() + i * heads * dim, heads * dim, mean);
    }
    test.AddOutput<float>("output", {1, seq, heads * dim}, expected);
    test.SetOutputAbsErr("output", 1e-5f);
    test.SetOutputRelErr("output", 0.0f);
    SessionOptions options;
    ASSERT_STATUS_OK(options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
    test.Config(options).ConfigEp(std::move(ep)).RunWithConfig();
  }
}

TEST(GroupQueryAttentionTest, WebGPU_FP16_HighMagnitude_Scale2_Prefill) {
  auto ep = DefaultWebGpuExecutionProvider();
  ASSERT_NE(ep, nullptr);
  if (!webgpu::WebGpuContextFactory::GetContext(ep->GetDeviceId()).DeviceHasFeature(wgpu::FeatureName::ShaderF16)) {
    GTEST_SKIP() << "Requires shader-f16";
  }
  constexpr int seq = 32, heads = 4, dim = 64;
  constexpr float k_step = 1.0f / 16384.0f;
  std::vector<float> q(seq * heads * dim), k(seq * dim), v(seq * dim), expected(q.size());
  const float odds = std::exp(80000.0f * k_step);
  for (int s = 0; s < seq; ++s) {
    // The odd keys have logit 80000 * k_step. The two large products must cancel
    // in FP32, not overflow to opposite infinities in FP16.
    k[s * dim] = s % 2 ? k_step : 0.0f;
    k[s * dim + 1] = k[s * dim + 2] = 300.0f;
    std::fill_n(v.begin() + s * dim, dim, static_cast<float>(s % 2));
    const int ones = (s + 1) / 2;
    const float mean = (ones * odds) / (s + 1 - ones + ones * odds);
    for (int h = 0; h < heads; ++h) {
      const auto offset = (s * heads + h) * dim;
      q[offset] = 40000.0f;
      q[offset + 1] = 300.0f;
      q[offset + 2] = -300.0f;
      std::fill_n(expected.begin() + offset, dim, mean);
    }
  }
  OpTester test("GroupQueryAttention", 1, kMSDomain);
  test.AddAttribute<int64_t>("num_heads", heads);
  test.AddAttribute<int64_t>("kv_num_heads", 1);
  test.AddAttribute<float>("scale", 2.0f);
  test.AddInput<MLFloat16>("query", {1, seq, heads * dim}, ToFloat16(q));
  test.AddInput<MLFloat16>("key", {1, seq, dim}, ToFloat16(k));
  test.AddInput<MLFloat16>("value", {1, seq, dim}, ToFloat16(v));
  test.AddOptionalInputEdge<MLFloat16>();
  test.AddOptionalInputEdge<MLFloat16>();
  test.AddInput<int32_t>("seqlens_k", {1}, {seq - 1});
  test.AddInput<int32_t>("total_sequence_length", {1}, {seq}, true);
  test.AddOutput<MLFloat16>("output", {1, seq, heads * dim}, ToFloat16(expected));
  test.SetOutputAbsErr("output", 0.003f);
  SessionOptions options;
  ASSERT_STATUS_OK(options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
  test.Config(options).ConfigEp(std::move(ep)).RunWithConfig();
}

}  // namespace
}  // namespace onnxruntime::test

#endif
