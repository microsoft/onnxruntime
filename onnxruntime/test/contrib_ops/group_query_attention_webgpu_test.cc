// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#if defined(USE_WEBGPU) && !defined(ORT_USE_EP_API_ADAPTERS) && !defined(__wasm__) && !defined(USE_EXTERNAL_DAWN)

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "contrib_ops/webgpu/bert/flash_attention.h"
#include "core/framework/tensor.h"
#include "core/providers/webgpu/program_manager.h"
#include "core/providers/webgpu/shader_helper.h"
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

TEST(GroupQueryAttentionTest, WebGPU_Fp16DecodeSegmentedKV) {
  WebGpuExecutionProviderTestOptions options{};
  options.max_storage_buffer_binding_size = 32 * 1024;
  auto ep = WebGpuExecutionProviderWithTestOptions(options);
  ASSERT_NE(ep, nullptr);
  if (!webgpu::WebGpuContextFactory::GetContext(ep->GetDeviceId()).DeviceHasFeature(wgpu::FeatureName::ShaderF16)) {
    GTEST_SKIP() << "Requires shader-f16";
  }
  // Each cache spans two bindings. The last, four-token tile reaches the second binding and the merge.
  CheckSharedKvMean<MLFloat16>(std::move(ep), 132);
}

void CheckFp16Q4HadamardRange(int length) {
  ConfigOptions config;
  ASSERT_STATUS_OK(config.AddConfigEntry(webgpu::options::kKvCacheQuantizationBits, "4"));
  auto ep = WebGpuExecutionProviderWithOptions(config);
  ASSERT_NE(ep, nullptr);
  if (!webgpu::WebGpuContextFactory::GetContext(ep->GetDeviceId()).DeviceHasFeature(wgpu::FeatureName::ShaderF16)) {
    GTEST_SKIP() << "Requires shader-f16";
  }
  constexpr int dim = 128;
  OpTester test("GroupQueryAttention", 1, kMSDomain);
  test.AddAttribute<int64_t>("num_heads", 1);
  test.AddAttribute<int64_t>("kv_num_heads", 1);
  test.AddAttribute<float>("scale", 1.0f);
  // The unnormalized sum (128 * 2048) overflows f16; the orthonormal transform does not.
  test.AddInput<MLFloat16>("query", {1, 1, dim}, std::vector<MLFloat16>(dim, MLFloat16(2048.0f)));
  test.AddInput<MLFloat16>("key", {1, 0, dim}, {});
  test.AddInput<MLFloat16>("value", {1, 0, dim}, {});
  constexpr int words = 1 + dim / 8;
  for (const bool is_key : {true, false}) {
    // In the cache basis Q has only its first coordinate nonzero. Flipping
    // the sign of that coordinate in K reverses which row wins attention.
    std::vector<uint32_t> packed(length * words);
    for (int t = 0; t < length; ++t) {
      packed[t * words] = std::bit_cast<uint32_t>(is_key ? 1.0f / 2048.0f : 1.0f);
      const bool positive = is_key ? t != 0 : t == 0;
      const uint32_t word = positive ? 0xBBBBBBBBu : 0x44444444u;
      std::fill_n(packed.begin() + t * words + 1, words - 1, word);
      if (is_key) {
        packed[t * words + 1] ^= 0xFu;
      }
    }
    std::vector<MLFloat16> cache;
    cache.reserve(2 * packed.size());
    for (uint32_t word : packed) {
      const auto halves = std::bit_cast<std::array<MLFloat16, 2>>(word);
      cache.insert(cache.end(), halves.begin(), halves.end());
    }
    test.AddInput<MLFloat16>(is_key ? "past_key" : "past_value", {1, 1, length, 2 * words}, cache);
  }
  test.AddInput<int32_t>("seqlens_k", {1}, {length - 1});
  test.AddInput<int32_t>("total_sequence_length", {1}, {length}, true);
  std::vector<MLFloat16> impulse(dim, MLFloat16(0.0f));
  const float gain = 0.0829f * std::sqrt(static_cast<float>(dim));
  const float odds = std::exp(2.0f * gain);
  impulse[0] = MLFloat16(gain * (odds - (length - 1)) / (odds + (length - 1)));
  test.AddOutput<MLFloat16>("output", {1, 1, dim}, impulse);
  test.SetOutputAbsErr("output", 0.001f);
  test.SetOutputRelErr("output", 0.0f);
  SessionOptions options;
  ASSERT_STATUS_OK(options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
  test.Config(options).ConfigEp(std::move(ep)).RunWithConfig();
}

TEST(GroupQueryAttentionTest, WebGPU_Fp16Q4DecodeHadamardRange) {
  for (const int length : {2, 130}) {
    SCOPED_TRACE(length);
    CheckFp16Q4HadamardRange(length);
  }
}

TEST(GroupQueryAttentionTest, WebGPU_ScaleBeforeDecodeDot) {
  constexpr int dim = 64;
  for (const int length : {2, 66}) {
    OpTester test("GroupQueryAttention", 1, kMSDomain);
    test.AddAttribute<int64_t>("num_heads", 1);
    test.AddAttribute<int64_t>("kv_num_heads", 1);
    std::vector<float> q(dim), key(length * dim), value(length * dim);
    // Q*K overflows f32, but the default-scaled product is finite.
    q.front() = 2e19f;
    key[(length - 1) * dim] = q.front();
    value.back() = 1.0f;
    test.AddInput<float>("query", {1, 1, dim}, q);
    test.AddInput<float>("key", {1, 0, dim}, {});
    test.AddInput<float>("value", {1, 0, dim}, {});
    test.AddInput<float>("past_key", {1, 1, length, dim}, key);
    test.AddInput<float>("past_value", {1, 1, length, dim}, value);
    test.AddInput<int32_t>("seqlens_k", {1}, {length - 1});
    test.AddInput<int32_t>("total_sequence_length", {1}, {length}, true);
    std::vector<float> expected(dim);
    expected.back() = 1.0f;
    test.AddOutput<float>("output", {1, 1, dim}, expected);
    SessionOptions options;
    ASSERT_STATUS_OK(options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
    test.Config(options).ConfigEp(DefaultWebGpuExecutionProvider()).RunWithConfig();
  }
}

TEST(GroupQueryAttentionTest, WebGPU_Q8DecodeWindowBiasAndSink) {
  constexpr int length = 130, dim = 32, heads = 3, words = 1 + dim / 4;
  for (const int window : {64, 65}) {  // A tail-relative direct tile versus a split/merge.
    SCOPED_TRACE(window);
    ConfigOptions config;
    ASSERT_STATUS_OK(config.AddConfigEntry(webgpu::options::kKvCacheQuantizationBits, "8"));
    OpTester test("GroupQueryAttention", 1, kMSDomain);
    test.AddAttribute<int64_t>("num_heads", heads);
    test.AddAttribute<int64_t>("kv_num_heads", 1);
    test.AddAttribute<int64_t>("local_window_size", window);
    test.AddAttribute<float>("scale", 0.75f);
    test.AddAttribute<float>("softcap", 1.5f);
    std::vector<float> q(heads * dim), key(dim), value(dim, 4.0f);
    for (int h = 0; h < heads; ++h) {
      q[h * dim] = static_cast<float>(h + 1);
    }
    key.front() = 2.0f;
    test.AddInput<float>("query", {1, 1, heads * dim}, q);
    test.AddInput<float>("key", {1, 1, dim}, key);
    test.AddInput<float>("value", {1, 1, dim}, value);
    std::vector<float> k(length), v(length), bias(length);
    std::vector<float> past_k((length - 1) * words), past_v(past_k.size());
    for (int t = 0; t < length - 1; ++t) {
      k[t] = 0.125f * static_cast<float>(1 + t % 5);
      v[t] = 0.5f * static_cast<float>(t % 7 - 3);
      past_k[t * words] = k[t];
      past_v[t * words] = 0.5f;
      std::fill_n(past_k.begin() + t * words + 1, words - 1, std::bit_cast<float>(uint32_t{0x81818181}));
      const auto byte = static_cast<uint32_t>(128 + t % 7 - 3);
      std::fill_n(past_v.begin() + t * words + 1, words - 1, std::bit_cast<float>(byte * 0x01010101u));
      bias[t] = static_cast<float>(t % 3 - 1);
    }
    k.back() = 2.0f;
    v.back() = 4.0f;
    test.AddInput<float>("past_key", {1, 1, length - 1, words}, past_k);
    test.AddInput<float>("past_value", {1, 1, length - 1, words}, past_v);
    test.AddInput<int32_t>("seqlens_k", {1}, {length - 1});
    test.AddInput<int32_t>("total_sequence_length", {1}, {length}, true);
    test.AddOptionalInputEdge<float>();    // cos_cache
    test.AddOptionalInputEdge<float>();    // sin_cache
    test.AddOptionalInputEdge<int64_t>();  // position_ids
    test.AddInput<float>("attention_bias", {1, 1, 1, length}, bias);
    const std::vector<float> sink{1.0f, 3.0f, 5.0f};
    test.AddInput<float>("head_sink", {heads}, sink);
    std::vector<float> expected(heads * dim);
    for (int h = 0; h < heads; ++h) {
      double sum = 0.0, denom = std::exp(static_cast<double>(sink[h]));
      for (int t = length - window; t < length; ++t) {
        const double weight = std::exp(1.5 * std::tanh(0.75 * (h + 1) * k[t] / 1.5) + bias[t]);
        sum += weight * v[t];
        denom += weight;
      }
      std::fill_n(expected.begin() + h * dim, dim, static_cast<float>(sum / denom));
    }
    test.AddOutput<float>("output", {1, 1, heads * dim}, expected);
    test.SetOutputAbsErr("output", 1e-5f);
    SessionOptions options;
    ASSERT_STATUS_OK(options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
    test.Config(options).ConfigEp(WebGpuExecutionProviderWithOptions(config)).RunWithConfig();
  }
}

TEST(GroupQueryAttentionTest, WebGPU_Q8DecodeScaleRange) {
  constexpr int length = 64, dim = 32, words = 1 + dim / 4;
  ConfigOptions config;
  ASSERT_STATUS_OK(config.AddConfigEntry(webgpu::options::kKvCacheQuantizationBits, "8"));
  OpTester test("GroupQueryAttention", 1, kMSDomain);
  test.AddAttribute<int64_t>("num_heads", 2);
  test.AddAttribute<int64_t>("kv_num_heads", 1);
  test.AddAttribute<float>("scale", 1.0f);
  std::vector<float> q(2 * dim), k(length * words), v(k.size());
  // Head 0 takes a mean whose unnormalized V sum would overflow. Head 1 has
  // finite logits +/-4, but multiplying its query by an unscaled code would overflow.
  q[dim] = 0x1p124f;
  for (int t = 0; t < length; ++t) {
    k[t * words] = 0x1p-126f;
    v[t * words] = 0x1p119f;
    std::fill_n(k.begin() + t * words + 1, words - 1, std::bit_cast<float>(t == 0 ? 0x90909090u : 0x70707070u));
    std::fill_n(v.begin() + t * words + 1, words - 1, std::bit_cast<float>(t == 0 ? 0xC0C0C0C0u : 0xA0A0A0A0u));
  }
  test.AddInput<float>("query", {1, 1, 2 * dim}, q);
  test.AddInput<float>("key", {1, 0, dim}, {});
  test.AddInput<float>("value", {1, 0, dim}, {});
  test.AddInput<float>("past_key", {1, 1, length, words}, k);
  test.AddInput<float>("past_value", {1, 1, length, words}, v);
  test.AddInput<int32_t>("seqlens_k", {1}, {length - 1});
  test.AddInput<int32_t>("total_sequence_length", {1}, {length}, true);
  std::vector<float> expected(2 * dim, 0x1p124f * (1.0f + 1.0f / length));
  const double odds = std::exp(8.0);
  std::fill_n(expected.begin() + dim, dim, static_cast<float>(0x1p124 * (1.0 + odds / (odds + length - 1))));
  test.AddOutput<float>("output", {1, 1, 2 * dim}, expected);
  test.SetOutputRelErr("output", 1e-5f);
  SessionOptions options;
  ASSERT_STATUS_OK(options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
  test.Config(options).ConfigEp(WebGpuExecutionProviderWithOptions(config)).RunWithConfig();
}

void CheckSegmentedQuantizedCache(int bits, int seq) {
  constexpr int dim = 64, heads = 2;
  const int length = bits == 4 ? 513 : 479;
  const int words = 1 + dim * bits / 32;
  SCOPED_TRACE(bits);
  SCOPED_TRACE(seq);
  ConfigOptions config;
  ASSERT_STATUS_OK(config.AddConfigEntry(webgpu::options::kKvCacheQuantizationBits, bits == 4 ? "4" : "8"));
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
  // Only the second binding has nonzero values. Q4's low/high half-words have opposite
  // centroids: the inverse Hadamard maps this pattern to channel 4, not channel 0.
  const auto packed = std::bit_cast<float>(bits == 4 ? 0x4444BBBBu : 0x81818181u);
  std::vector<float> cache(length * words, 0.0f);
  for (int t = length - seq; t < length; ++t) {
    cache[t * words] = 1.0f;
    std::fill_n(cache.begin() + t * words + 1, words - 1, packed);
  }
  test.AddInput<float>("past_value", {1, 1, length, words}, cache);
  test.AddInput<int32_t>("seqlens_k", {1}, {length - 1});
  test.AddInput<int32_t>("total_sequence_length", {1}, {length}, true);
  std::vector<float> expected(seq * heads * dim);
  for (int i = 0; i < seq; ++i) {
    const auto mean = static_cast<float>(i + 1) / static_cast<float>(length - seq + i + 1);
    if (bits == 4) {
      for (int h = 0; h < heads; ++h) {
        expected[(i * heads + h) * dim + 4] = mean * 0.0829f * std::sqrt(static_cast<float>(dim));
      }
    } else {
      std::fill_n(expected.begin() + i * heads * dim, heads * dim, mean);
    }
  }
  test.AddOutput<float>("output", {1, seq, heads * dim}, expected);
  test.SetOutputAbsErr("output", 1e-5f);
  test.SetOutputRelErr("output", 0.0f);
  SessionOptions options;
  ASSERT_STATUS_OK(options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
  test.Config(options).ConfigEp(std::move(ep)).RunWithConfig();
}

TEST(GroupQueryAttentionTest, WebGPU_SegmentedQuantizedPrefillAndChunk) {
  CheckSegmentedQuantizedCache(8, 2);
  CheckSegmentedQuantizedCache(8, 32);
  CheckSegmentedQuantizedCache(4, 32);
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
    // The odd keys have logit 80000 * k_step (Q=40000, scale=2 must not overflow FP16 Q loads).
    // Each 4-element dot stays within FP16 (+/-40000), while the sum across vec4s (+80000/-80000)
    // cancels in the FP32 score accumulator.
    k[s * dim] = s % 2 ? k_step : 0.0f;
    k[s * dim + 4] = k[s * dim + 8] = k[s * dim + 12] = k[s * dim + 16] = 200.0f;
    std::fill_n(v.begin() + s * dim, dim, static_cast<float>(s % 2));
    const int ones = (s + 1) / 2;
    const float mean = (ones * odds) / (s + 1 - ones + ones * odds);
    for (int h = 0; h < heads; ++h) {
      const auto offset = (s * heads + h) * dim;
      q[offset] = 40000.0f;
      q[offset + 4] = q[offset + 8] = 200.0f;
      q[offset + 12] = q[offset + 16] = -200.0f;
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

TEST(GroupQueryAttentionTest, WebGPU_FP16_HighMagnitude_Scale2_SplitReduce) {
  auto check_ep = DefaultWebGpuExecutionProvider();
  ASSERT_NE(check_ep, nullptr);
  if (!webgpu::WebGpuContextFactory::GetContext(check_ep->GetDeviceId())
           .DeviceHasFeature(wgpu::FeatureName::ShaderF16)) {
    GTEST_SKIP() << "Requires shader-f16";
  }
  check_ep.reset();

  constexpr int seq = 2, heads = 4, dim = 64;
  constexpr float k_step = 1.0f / 16384.0f;
  const float odds = std::exp(80000.0f * k_step);

  for (const int quant_bits : {0, 8}) {
    SCOPED_TRACE(quant_bits);
    ConfigOptions config;
    if (quant_bits != 0) {
      ASSERT_STATUS_OK(config.AddConfigEntry(webgpu::options::kKvCacheQuantizationBits, "8"));
    }
    auto ep = WebGpuExecutionProviderWithTestOptions(config, {});
    ASSERT_NE(ep, nullptr);

    std::vector<float> q(seq * heads * dim, 0.0f);
    std::vector<float> k(seq * dim, 0.0f);
    std::vector<float> v(seq * dim, 0.0f);
    std::vector<float> expected(q.size(), 0.0f);
    for (int s = 0; s < seq; ++s) {
      k[s * dim] = s % 2 ? k_step : 0.0f;
      if (quant_bits == 0) {
        k[s * dim + 1] = k[s * dim + 2] = 300.0f;
      }
      std::fill_n(v.begin() + s * dim, dim, static_cast<float>(s % 2));
      const int ones = (s + 1) / 2;
      const float mean = (ones * odds) / (s + 1 - ones + ones * odds);
      for (int h = 0; h < heads; ++h) {
        const auto offset = (s * heads + h) * dim;
        q[offset] = 40000.0f;
        if (quant_bits == 0) {
          q[offset + 1] = 300.0f;
          q[offset + 2] = -300.0f;
        }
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
    test.SetOutputAbsErr("output", quant_bits == 0 ? 0.003f : 0.02f);
    SessionOptions options;
    ASSERT_STATUS_OK(options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
    test.Config(options).ConfigEp(std::move(ep)).RunWithConfig();
  }
}

TEST(GroupQueryAttentionTest, WebGPU_NonFlash_SegmentedProbsAndBias) {
  auto check_ep = DefaultWebGpuExecutionProvider();
  ASSERT_NE(check_ep, nullptr);
  const bool has_f16 = webgpu::WebGpuContextFactory::GetContext(check_ep->GetDeviceId())
                           .DeviceHasFeature(wgpu::FeatureName::ShaderF16);
  check_ep.reset();

  // probs and attention_bias have shape [1, 2, 68, 68]: 18496 B in FP16 (> 16 KiB -> 2 segments),
  // 36992 B in FP32 (3 segments).
  constexpr int seq = 68, heads = 2, kv_heads = 2, dim = 16;
  constexpr float scale = 0.25f, softcap = 2.0f;

  auto run_case = [&](bool use_fp16) {
    ConfigOptions config;
    WebGpuExecutionProviderTestOptions limits{};
    limits.max_storage_buffer_binding_size = 16 * 1024;
    auto ep = WebGpuExecutionProviderWithTestOptions(config, limits);
    ASSERT_NE(ep, nullptr);

    std::vector<float> q(seq * heads * dim, 0.0f);
    std::vector<float> k(seq * kv_heads * dim, 0.0f);
    std::vector<float> v(seq * kv_heads * dim, 0.0f);
    std::vector<float> bias(heads * seq * seq, 0.0f);
    for (int s = 0; s < seq; ++s) {
      for (int h = 0; h < heads; ++h) {
        q[(s * heads + h) * dim] = 0.5f + 0.25f * static_cast<float>(h);
        k[(s * kv_heads + h) * dim] = 0.2f * static_cast<float>((s % 5) - 2);
        const float v_val = (1.0f + static_cast<float>(h)) * (0.5f + 0.1f * static_cast<float>(s % 7));
        std::fill_n(v.begin() + (s * kv_heads + h) * dim, dim, v_val);
        for (int t = 0; t < seq; ++t) {
          bias[(h * seq + s) * seq + t] = 0.15f * static_cast<float>((h + 1) * ((s + t) % 5 - 2));
        }
      }
    }

    std::vector<float> expected(q.size(), 0.0f);
    for (int h = 0; h < heads; ++h) {
      for (int s = 0; s < seq; ++s) {
        std::vector<double> scores(s + 1);
        double mx = 0.0;  // smooth_softmax=1 adds an implicit 0.0 logit
        for (int t = 0; t <= s; ++t) {
          const double raw = static_cast<double>(q[(s * heads + h) * dim]) *
                             static_cast<double>(k[(t * kv_heads + h) * dim]) * scale;
          const double capped = static_cast<double>(softcap) * std::tanh(raw / softcap);
          scores[t] = capped + bias[(h * seq + s) * seq + t];
          mx = std::max(mx, scores[t]);
        }
        double denom = std::exp(-mx);
        for (double& sc : scores) {
          sc = std::exp(sc - mx);
          denom += sc;
        }
        double acc = 0.0;
        for (int t = 0; t <= s; ++t) {
          acc += (scores[t] / denom) * v[(t * kv_heads + h) * dim];
        }
        std::fill_n(expected.begin() + (s * heads + h) * dim, dim, static_cast<float>(acc));
      }
    }

    OpTester test("GroupQueryAttention", 1, kMSDomain);
    test.AddAttribute<int64_t>("num_heads", heads);
    test.AddAttribute<int64_t>("kv_num_heads", kv_heads);
    test.AddAttribute<float>("scale", scale);
    test.AddAttribute<float>("softcap", softcap);
    test.AddAttribute<int64_t>("smooth_softmax", 1);
    if (use_fp16) {
      test.AddInput<MLFloat16>("query", {1, seq, heads * dim}, ToFloat16(q));
      test.AddInput<MLFloat16>("key", {1, seq, kv_heads * dim}, ToFloat16(k));
      test.AddInput<MLFloat16>("value", {1, seq, kv_heads * dim}, ToFloat16(v));
      test.AddOptionalInputEdge<MLFloat16>();
      test.AddOptionalInputEdge<MLFloat16>();
      test.AddInput<int32_t>("seqlens_k", {1}, {seq - 1});
      test.AddInput<int32_t>("total_sequence_length", {1}, {seq}, true);
      test.AddOptionalInputEdge<MLFloat16>();
      test.AddOptionalInputEdge<MLFloat16>();
      test.AddOptionalInputEdge<int64_t>();
      test.AddInput<MLFloat16>("attention_bias", {1, heads, seq, seq}, ToFloat16(bias));
      test.AddOutput<MLFloat16>("output", {1, seq, heads * dim}, ToFloat16(expected));
      test.SetOutputAbsErr("output", 1e-2f);
    } else {
      test.AddInput<float>("query", {1, seq, heads * dim}, q);
      test.AddInput<float>("key", {1, seq, kv_heads * dim}, k);
      test.AddInput<float>("value", {1, seq, kv_heads * dim}, v);
      test.AddOptionalInputEdge<float>();
      test.AddOptionalInputEdge<float>();
      test.AddInput<int32_t>("seqlens_k", {1}, {seq - 1});
      test.AddInput<int32_t>("total_sequence_length", {1}, {seq}, true);
      test.AddOptionalInputEdge<float>();
      test.AddOptionalInputEdge<float>();
      test.AddOptionalInputEdge<int64_t>();
      test.AddInput<float>("attention_bias", {1, heads, seq, seq}, bias);
      test.AddOutput<float>("output", {1, seq, heads * dim}, expected);
      test.SetOutputAbsErr("output", 1e-4f);
    }
    SessionOptions options;
    ASSERT_STATUS_OK(options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
    test.Config(options).ConfigEp(std::move(ep)).RunWithConfig();
  };

  {
    SCOPED_TRACE("FP32");
    run_case(false);
  }
  if (has_f16) {
    SCOPED_TRACE("FP16");
    run_case(true);
  }
}

TEST(GroupQueryAttentionTest, WebGPU_SubgroupsWithoutSubgroupUniformity_PrefillAndTemplates) {
  ConfigOptions default_options;
  auto owned_ep = WebGpuProviderFactoryCreator::Create(default_options)->CreateProvider();
  ASSERT_NE(owned_ep, nullptr);

  // Declare before Dawn instances so uncaptured error callbacks during teardown never see a dangling pointer.
  std::atomic<size_t> blocked_uncaptured_errors{0};
  std::atomic<size_t> unblocked_uncaptured_errors{0};

  const auto instance_feature = wgpu::InstanceFeatureName::TimedWaitAny;
  wgpu::InstanceDescriptor unblocked_instance_desc{};
  unblocked_instance_desc.requiredFeatureCount = 1;
  unblocked_instance_desc.requiredFeatures = &instance_feature;
  dawn::native::Instance unblocked_instance{&unblocked_instance_desc};

  wgpu::RequestAdapterOptions adapter_options{};
  adapter_options.backendType = static_cast<wgpu::BackendType>(webgpu::WebGpuContextConfig{}.backend_type);
  auto unblocked_adapters = unblocked_instance.EnumerateAdapters(&adapter_options);
  ASSERT_FALSE(unblocked_adapters.empty());
  if (!wgpu::Adapter(unblocked_adapters.front().Get()).HasFeature(wgpu::FeatureName::Subgroups)) {
    GTEST_SKIP() << "Requires subgroups";
  }

  const char* blocked_features[] = {"subgroup_uniformity"};
  wgpu::DawnWGSLBlocklist blocklist{};
  blocklist.blocklistedFeatureCount = 1;
  blocklist.blocklistedFeatures = blocked_features;
  wgpu::InstanceDescriptor blocked_instance_desc{};
  blocked_instance_desc.nextInChain = &blocklist;
  blocked_instance_desc.requiredFeatureCount = 1;
  blocked_instance_desc.requiredFeatures = &instance_feature;
  dawn::native::Instance blocked_instance{&blocked_instance_desc};
  ASSERT_FALSE(wgpu::Instance(blocked_instance.Get())
                   .HasWGSLLanguageFeature(wgpu::WGSLLanguageFeatureName::SubgroupUniformity));

  auto blocked_adapters = blocked_instance.EnumerateAdapters(&adapter_options);
  ASSERT_FALSE(blocked_adapters.empty());
  ASSERT_TRUE(wgpu::Adapter(blocked_adapters.front().Get()).HasFeature(wgpu::FeatureName::Subgroups));

  std::vector<float> dummy_q(32 * 4 * 64, 0.0f);
  std::vector<float> dummy_kv(2 * 64 * 64, 0.0f);
  std::vector<float> dummy_out(32 * 4 * 64, 0.0f);
  OrtMemoryInfo cpu_mem(CPU, OrtAllocatorType::OrtDeviceAllocator);
  Tensor q_tensor(DataTypeImpl::GetType<float>(), TensorShape{1, 32, 4, 64}, dummy_q.data(), cpu_mem);
  Tensor k_tensor(DataTypeImpl::GetType<float>(), TensorShape{1, 2, 64, 64}, dummy_kv.data(), cpu_mem);
  Tensor v_tensor(DataTypeImpl::GetType<float>(), TensorShape{1, 2, 64, 64}, dummy_kv.data(), cpu_mem);
  Tensor out_tensor(DataTypeImpl::GetType<float>(), TensorShape{1, 32, 4, 64}, dummy_out.data(), cpu_mem);

  auto configure_program = [&](auto& program) {
    program.AddInputs({{&q_tensor, webgpu::ProgramTensorMetadataDependency::TypeAndRank, 4},
                       {&k_tensor, webgpu::ProgramTensorMetadataDependency::TypeAndRank, 4},
                       {&v_tensor, webgpu::ProgramTensorMetadataDependency::TypeAndRank, 4}});
    program.AddOutputs({{&out_tensor, webgpu::ProgramTensorMetadataDependency::TypeAndRank, 4}});
    program.SetDispatchGroupSize(4)
        .SetWorkgroupSize(64)
        .AddUniformVariables({{32u}, {64u}, {64u}, {1u}, {2u}, {0.125f}, {1u}, {1u}, {1u}, {64u}, {0u}, {0.0f}});
  };

  auto check_program_compile = [&](const webgpu::ProgramBase& program,
                                   const std::string& key,
                                   webgpu::WebGpuContext& ctx,
                                   bool expect_shuffle_ops,
                                   bool expect_compile_ok) {
    std::vector<uint32_t> in_segs(program.Inputs().size(), 1u);
    std::vector<uint32_t> out_segs(program.Outputs().size(), 1u);
    webgpu::ShaderHelper sh(program, program.Metadata(), ctx, in_segs, out_segs, 4, 1, 1);
    ASSERT_STATUS_OK(sh.Init());
    ASSERT_STATUS_OK(program.GenerateShaderCode(sh));
    const std::string wgsl_body =
        std::move(sh.AdditionalImplementation()).str() + std::move(sh.MainFunctionBody()).str();
    EXPECT_EQ(wgsl_body.find("subgroupBallot"), std::string::npos);
    if (expect_shuffle_ops) {
      EXPECT_NE(wgsl_body.find("subgroupShuffle"), std::string::npos);
    } else {
      EXPECT_EQ(wgsl_body.find("subgroupShuffle"), std::string::npos);
    }

    webgpu::ProgramManager pm(ctx);
    wgpu::BindGroupLayout bgl;
    std::vector<int> ranks;
    wgpu::Future future{};
    auto cb = std::make_shared<webgpu::PipelineCallbackContext>();
    ctx.Device().PushErrorScope(wgpu::ErrorFilter::Validation);
    ASSERT_STATUS_OK(pm.Build(program, program.Metadata(), in_segs, out_segs, key, 4, 1, 1, bgl, ranks, future, cb));
    ASSERT_EQ(ctx.Instance().WaitAny(future, std::numeric_limits<uint64_t>::max()), wgpu::WaitStatus::Success);
    wgpu::ErrorType validation_error = wgpu::ErrorType::NoError;
    const auto pop_future = ctx.Device().PopErrorScope(
        wgpu::CallbackMode::WaitAnyOnly,
        [&validation_error](wgpu::PopErrorScopeStatus, wgpu::ErrorType type, wgpu::StringView) noexcept {
          validation_error = type;
        });
    ASSERT_EQ(ctx.Instance().WaitAny(pop_future, std::numeric_limits<uint64_t>::max()), wgpu::WaitStatus::Success);
    if (expect_compile_ok) {
      EXPECT_STATUS_OK(cb->status);
      EXPECT_EQ(validation_error, wgpu::ErrorType::NoError);
    } else {
      EXPECT_TRUE(!cb->status.IsOK() || validation_error != wgpu::ErrorType::NoError);
    }
  };

  auto make_external_ep = [](dawn::native::Instance& inst, dawn::native::Adapter& adapter,
                             std::atomic<size_t>& uncaptured_errors, wgpu::Device& out_device) {
    const wgpu::FeatureName device_features[] = {
        wgpu::FeatureName::ImplicitDeviceSynchronization,
        wgpu::FeatureName::Subgroups,
    };
    wgpu::DeviceDescriptor device_desc{};
    device_desc.requiredFeatureCount = 2;
    device_desc.requiredFeatures = device_features;
    device_desc.SetUncapturedErrorCallback(
        [](const wgpu::Device&, wgpu::ErrorType, wgpu::StringView, std::atomic<size_t>* count) noexcept {
          count->fetch_add(1, std::memory_order_relaxed);
        },
        &uncaptured_errors);
    out_device = wgpu::Device::Acquire(adapter.CreateDevice(&device_desc));
    EXPECT_NE(out_device, nullptr);
    ConfigOptions ext_opts;
    EXPECT_STATUS_OK(ext_opts.AddConfigEntry(webgpu::options::kDeviceId, "1"));
    EXPECT_STATUS_OK(ext_opts.AddConfigEntry(webgpu::options::kValidationMode,
                                             webgpu::options::kValidationMode_wgpuOnly));
    EXPECT_STATUS_OK(ext_opts.AddConfigEntry(
        webgpu::options::kWebGpuInstance, std::to_string(reinterpret_cast<uintptr_t>(inst.Get())).c_str()));
    EXPECT_STATUS_OK(ext_opts.AddConfigEntry(
        webgpu::options::kWebGpuDevice, std::to_string(reinterpret_cast<uintptr_t>(out_device.Get())).c_str()));
    return WebGpuProviderFactoryCreator::Create(ext_opts)->CreateProvider();
  };

  // Generic FlashAttentionProgram (non-NVIDIA/non-Apple) and Intel FlashAttentionPrefillProgram.
  contrib::webgpu::FlashAttentionProgram generic_fallback{
      "FlashAttention", false, false, false, 64, 4, true, false, false, false, false};
  configure_program(generic_fallback);
  contrib::webgpu::FlashAttentionProgram generic_shuffle{
      "FlashAttention", false, false, false, 64, 4, true, false, false, true, false};
  configure_program(generic_shuffle);
  contrib::webgpu::FlashAttentionPrefillProgram intel_fallback{
      "FlashAttentionPrefill", false, true, 64, 4, false, 16u, 0u, false, false, false, false};
  configure_program(intel_fallback);
  contrib::webgpu::FlashAttentionPrefillProgram intel_shuffle{
      "FlashAttentionPrefill", false, true, 64, 4, false, 16u, 8u, false, false, false, false};
  configure_program(intel_shuffle);

  {
    wgpu::Device blocked_device;
    auto blocked_ep =
        make_external_ep(blocked_instance, blocked_adapters.front(), blocked_uncaptured_errors, blocked_device);
    ASSERT_NE(blocked_ep, nullptr);
    auto& blocked_ctx = webgpu::WebGpuContextFactory::GetContext(1);
    ASSERT_TRUE(blocked_ctx.DeviceHasFeature(wgpu::FeatureName::Subgroups));
    ASSERT_FALSE(blocked_ctx.Instance().HasWGSLLanguageFeature(wgpu::WGSLLanguageFeatureName::SubgroupUniformity));

    // Direct subgroupShuffle under uniform control flow compiles without subgroup_uniformity.
    check_program_compile(generic_fallback, "generic_fallback_blocked", blocked_ctx, false, true);
    check_program_compile(generic_shuffle, "generic_shuffle_blocked", blocked_ctx, true, true);
    check_program_compile(intel_fallback, "intel_fallback_blocked", blocked_ctx, false, true);
    check_program_compile(intel_shuffle, "intel_shuffle_blocked", blocked_ctx, true, true);

    // End-to-end prefill on a Subgroups-only context without subgroup_uniformity.
    CheckSharedKvMean<float>(std::move(blocked_ep), 60, 32);
    EXPECT_EQ(blocked_uncaptured_errors.load(std::memory_order_relaxed), 0u);
  }

  // Positive control: when subgroup_uniformity is enabled, both shuffle templates also compile cleanly.
  if (wgpu::Instance(unblocked_instance.Get())
          .HasWGSLLanguageFeature(wgpu::WGSLLanguageFeatureName::SubgroupUniformity)) {
    wgpu::Device unblocked_device;
    auto unblocked_ep =
        make_external_ep(unblocked_instance, unblocked_adapters.front(), unblocked_uncaptured_errors, unblocked_device);
    ASSERT_NE(unblocked_ep, nullptr);
    auto& unblocked_ctx = webgpu::WebGpuContextFactory::GetContext(1);
    ASSERT_TRUE(unblocked_ctx.DeviceHasFeature(wgpu::FeatureName::Subgroups));
    ASSERT_TRUE(unblocked_ctx.Instance().HasWGSLLanguageFeature(wgpu::WGSLLanguageFeatureName::SubgroupUniformity));

    check_program_compile(generic_shuffle, "generic_shuffle_unblocked", unblocked_ctx, true, true);
    check_program_compile(intel_shuffle, "intel_shuffle_unblocked", unblocked_ctx, true, true);
    EXPECT_EQ(unblocked_uncaptured_errors.load(std::memory_order_relaxed), 0u);
  }
}

TEST(GroupQueryAttentionTest, WebGPU_Q4DecodePreHadamardScaleRange) {
  constexpr int dim = 128, words = 1 + dim / 8;
  constexpr float scale = 2.0f;
  constexpr float centroid = 0.0829f;
  const float inv_v_norm = 1.0f / (centroid * std::sqrt(static_cast<float>(dim)));

  for (const int length : {2, 130}) {
    SCOPED_TRACE(length);
    ConfigOptions config;
    ASSERT_STATUS_OK(config.AddConfigEntry(webgpu::options::kKvCacheQuantizationBits, "4"));
    OpTester test("GroupQueryAttention", 1, kMSDomain);
    test.AddAttribute<int64_t>("num_heads", 1);
    test.AddAttribute<int64_t>("kv_num_heads", 1);
    test.AddAttribute<float>("scale", scale);

    // Unnormalized WHT of all-2^120 is 128 * 2^120 = 2^127 (finite). Pre-multiplying by scale=2
    // before transform_head would overflow to +Inf and produce NaN.
    test.AddInput<float>("query", {1, 1, dim}, std::vector<float>(dim, 0x1p120f));
    test.AddInput<float>("key", {1, 0, dim}, {});
    test.AddInput<float>("value", {1, 0, dim}, {});

    std::vector<float> past_k(length * words, 0.0f);
    std::vector<float> past_v(length * words, 0.0f);
    for (int t = 0; t < length; ++t) {
      past_k[t * words] = 0x1p-120f;
      const uint32_t k_packed = t == 0 ? 0xBBBBBBBBu : 0x44444444u;
      std::fill_n(past_k.begin() + t * words + 1, words - 1, std::bit_cast<float>(k_packed));
    }
    past_v[0] = inv_v_norm;
    std::fill_n(past_v.begin() + 1, words - 1, std::bit_cast<float>(0xBBBBBBBBu));

    test.AddInput<float>("past_key", {1, 1, length, words}, past_k);
    test.AddInput<float>("past_value", {1, 1, length, words}, past_v);
    test.AddInput<int32_t>("seqlens_k", {1}, {length - 1});
    test.AddInput<int32_t>("total_sequence_length", {1}, {length}, true);

    const double s_pos = static_cast<double>(scale) * std::sqrt(static_cast<double>(dim)) * centroid;
    const double s_neg = -s_pos;
    const double w0 = 1.0 / (1.0 + static_cast<double>(length - 1) * std::exp(s_neg - s_pos));
    std::vector<float> expected(dim, 0.0f);
    expected[0] = static_cast<float>(w0);
    test.AddOutput<float>("output", {1, 1, dim}, expected);
    test.SetOutputAbsErr("output", 1e-4f);
    SessionOptions options;
    ASSERT_STATUS_OK(options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
    test.Config(options).ConfigEp(WebGpuExecutionProviderWithOptions(config)).RunWithConfig();
  }
}

TEST(GroupQueryAttentionTest, WebGPU_GqaDecodePartialBufferLimitGate) {
  constexpr uint64_t k256MiB = 256ull * 1024 * 1024;
  constexpr uint64_t k512MiB = 512ull * 1024 * 1024;
  // B=4, H=128, D=128, L=65536 -> partial = 512 * 1024 * 33 * 16 = 264 MiB > 256 MiB.
  EXPECT_FALSE(contrib::webgpu::GroupQueryAttentionDecodeFitsBufferLimit(
      4, 128, 128, 65536, 65536, -1, false, k256MiB));
  // Direct window <= 64 allocates no partial scratch buffer.
  EXPECT_TRUE(contrib::webgpu::GroupQueryAttentionDecodeFitsBufferLimit(
      4, 128, 128, 65536, 65536, 64, false, k256MiB));
  // Fits when maxBufferSize is 512 MiB.
  EXPECT_TRUE(contrib::webgpu::GroupQueryAttentionDecodeFitsBufferLimit(
      4, 128, 128, 65536, 65536, -1, false, k512MiB));
  // Half total_sequence_length (132 MiB) fits when device_length is false, but not when true (uses capacity=65536).
  EXPECT_TRUE(contrib::webgpu::GroupQueryAttentionDecodeFitsBufferLimit(
      4, 128, 128, 65536, 32768, -1, false, k256MiB));
  EXPECT_FALSE(contrib::webgpu::GroupQueryAttentionDecodeFitsBufferLimit(
      4, 128, 128, 65536, 32768, -1, true, k256MiB));
  // Overflow-safe rejection on huge dimensions.
  EXPECT_FALSE(contrib::webgpu::GroupQueryAttentionDecodeFitsBufferLimit(
      uint64_t{1} << 20, uint64_t{1} << 20, 128, 1024, 1024, -1, false, k512MiB));

  // Storage-buffer binding budget: direct + device_length + bias + sink is 8 bindings pre-segmentation.
  constexpr uint64_t k16KiB = 16ull * 1024;
  EXPECT_TRUE(contrib::webgpu::GroupQueryAttentionDecodeFitsBindingBudget(
      1024, k16KiB, k16KiB, 16, 4, k16KiB, 16, 1024, 0,
      /*direct=*/true, /*device_length=*/true, /*has_bias=*/true, /*has_sink=*/true, k16KiB, 8u));
  // Segmenting key (2 segments) pushes decode to 9 bindings > 8.
  EXPECT_FALSE(contrib::webgpu::GroupQueryAttentionDecodeFitsBindingBudget(
      1024, k16KiB + 4, k16KiB, 16, 4, k16KiB, 16, 1024, 0,
      /*direct=*/true, /*device_length=*/true, /*has_bias=*/true, /*has_sink=*/true, k16KiB, 8u));
  // Higher maxStorageBuffersPerShaderStage accepts the segmented buffers.
  EXPECT_TRUE(contrib::webgpu::GroupQueryAttentionDecodeFitsBindingBudget(
      1024, k16KiB + 4, k16KiB + 4, 16, 4, k16KiB, 16, 1024, 0,
      /*direct=*/true, /*device_length=*/true, /*has_bias=*/true, /*has_sink=*/true, k16KiB, 10u));
  // Split-merge: partial spanning 4 segments + 6 other decode bindings = 10 > 8.
  EXPECT_FALSE(contrib::webgpu::GroupQueryAttentionDecodeFitsBindingBudget(
      1024, k16KiB, k16KiB, 16, 4, k16KiB, 16, 1024, 4 * k16KiB,
      /*direct=*/false, /*device_length=*/true, /*has_bias=*/true, /*has_sink=*/true, k16KiB, 8u));
  // Merge stage alone can also exceed budget if partial segments heavily (5 + 4 = 9 > 8).
  EXPECT_FALSE(contrib::webgpu::GroupQueryAttentionDecodeFitsBindingBudget(
      1024, k16KiB, k16KiB, 16, 4, 0, 16, 1024, 5 * k16KiB,
      /*direct=*/false, /*device_length=*/true, /*has_bias=*/false, /*has_sink=*/true, k16KiB, 8u));
}

TEST(GroupQueryAttentionTest, WebGPU_BatchedDecode_NonZeroQ_DistinctSeqlens) {
  constexpr int batch = 3, heads = 4, kv_heads = 2, reps = heads / kv_heads, dim = 64;
  constexpr float scale = 0.125f;

  struct BatchCase {
    int capacity;
    std::array<int32_t, batch> seqlens;
  };
  const BatchCase cases[] = {
      {64, {7, 31, 63}},     // Direct single-tile mode (<= 64).
      {140, {19, 64, 139}},  // Split/merge mode (> 64) with empty and partial tiles across batches.
  };

  for (const auto& c : cases) {
    SCOPED_TRACE(c.capacity);
    std::vector<float> q(batch * heads * dim);
    std::vector<float> past_k(batch * kv_heads * c.capacity * dim);
    std::vector<float> past_v(batch * kv_heads * c.capacity * dim);
    for (int b = 0; b < batch; ++b) {
      for (int h = 0; h < heads; ++h) {
        for (int d = 0; d < dim; ++d) {
          q[(b * heads + h) * dim + d] = 0.1f * static_cast<float>(((b * 7 + h * 3 + d) % 11) - 5);
        }
      }
      for (int kvh = 0; kvh < kv_heads; ++kvh) {
        for (int t = 0; t < c.capacity; ++t) {
          for (int d = 0; d < dim; ++d) {
            const size_t idx = ((static_cast<size_t>(b * kv_heads + kvh) * c.capacity + t) * dim) + d;
            // Put large sentinel values past each batch's active length to catch out-of-range reads.
            const bool active = t <= c.seqlens[b];
            past_k[idx] = active ? 0.15f * static_cast<float>(((b * 5 + kvh * 13 + t * 3 + d) % 9) - 4) : 1e4f;
            past_v[idx] = active ? 0.25f * static_cast<float>(((b * 11 + kvh * 7 + t * 5 + d) % 13) - 6) : -1e4f;
          }
        }
      }
    }

    std::vector<float> expected(batch * heads * dim, 0.0f);
    for (int b = 0; b < batch; ++b) {
      const int len = c.seqlens[b] + 1;
      for (int h = 0; h < heads; ++h) {
        const int kvh = h / reps;
        std::vector<double> scores(len);
        double mx = -std::numeric_limits<double>::infinity();
        for (int t = 0; t < len; ++t) {
          double dot = 0.0;
          for (int d = 0; d < dim; ++d) {
            dot += static_cast<double>(q[(b * heads + h) * dim + d]) *
                   static_cast<double>(past_k[((b * kv_heads + kvh) * c.capacity + t) * dim + d]);
          }
          scores[t] = dot * scale;
          mx = std::max(mx, scores[t]);
        }
        double denom = 0.0;
        for (double& s : scores) {
          s = std::exp(s - mx);
          denom += s;
        }
        for (int d = 0; d < dim; ++d) {
          double acc = 0.0;
          for (int t = 0; t < len; ++t) {
            acc += (scores[t] / denom) * past_v[((b * kv_heads + kvh) * c.capacity + t) * dim + d];
          }
          expected[(b * heads + h) * dim + d] = static_cast<float>(acc);
        }
      }
    }

    OpTester test("GroupQueryAttention", 1, kMSDomain);
    test.AddAttribute<int64_t>("num_heads", heads);
    test.AddAttribute<int64_t>("kv_num_heads", kv_heads);
    test.AddAttribute<float>("scale", scale);
    test.AddInput<float>("query", {batch, 1, heads * dim}, q);
    test.AddInput<float>("key", {batch, 0, kv_heads * dim}, {});
    test.AddInput<float>("value", {batch, 0, kv_heads * dim}, {});
    test.AddInput<float>("past_key", {batch, kv_heads, c.capacity, dim}, past_k);
    test.AddInput<float>("past_value", {batch, kv_heads, c.capacity, dim}, past_v);
    test.AddInput<int32_t>("seqlens_k", {batch}, std::vector<int32_t>(c.seqlens.begin(), c.seqlens.end()));
    test.AddInput<int32_t>("total_sequence_length", {1}, {c.capacity}, true);
    test.AddOutput<float>("output", {batch, 1, heads * dim}, expected);
    test.SetOutputAbsErr("output", 1e-4f);
    SessionOptions options;
    ASSERT_STATUS_OK(options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
    test.Config(options).ConfigEp(DefaultWebGpuExecutionProvider()).RunWithConfig();
  }
}

TEST(GroupQueryAttentionTest, WebGPU_Fp16Decode_UnboundedScale_NonPow2HeadSize) {
  auto check_ep = DefaultWebGpuExecutionProvider();
  ASSERT_NE(check_ep, nullptr);
  if (!webgpu::WebGpuContextFactory::GetContext(check_ep->GetDeviceId())
           .DeviceHasFeature(wgpu::FeatureName::ShaderF16)) {
    GTEST_SKIP() << "Requires shader-f16";
  }
  check_ep.reset();

  // head_size=96 (head_vec=24, non-power-of-two) and scale=0.5 (bounded_fp16 == false).
  constexpr int heads = 4, kv_heads = 2, reps = heads / kv_heads, dim = 96;
  constexpr int q8_words = 1 + dim / 4;
  constexpr float scale = 0.5f;

  for (const int bits : {0, 8}) {
    for (const int length : {32, 130}) {
      SCOPED_TRACE(bits);
      SCOPED_TRACE(length);
      ConfigOptions config;
      if (bits != 0) {
        ASSERT_STATUS_OK(config.AddConfigEntry(webgpu::options::kKvCacheQuantizationBits, "8"));
      }
      auto ep = WebGpuExecutionProviderWithOptions(config);
      ASSERT_NE(ep, nullptr);

      std::vector<float> q(heads * dim);
      for (int h = 0; h < heads; ++h) {
        for (int d = 0; d < dim; ++d) {
          q[h * dim + d] = MLFloat16(0.125f * static_cast<float>(((h * 5 + d * 3) % 9) - 4)).ToFloat();
        }
      }

      std::vector<float> k_ref(kv_heads * length * dim);
      std::vector<float> v_ref(kv_heads * length * dim);
      std::vector<uint32_t> q8_k, q8_v;
      if (bits == 8) {
        q8_k.resize(static_cast<size_t>(kv_heads) * length * q8_words);
        q8_v.resize(q8_k.size());
      }
      for (int kvh = 0; kvh < kv_heads; ++kvh) {
        for (int t = 0; t < length; ++t) {
          const float ks = 0.0625f * static_cast<float>(1 + (kvh + t) % 4);
          const float vs = 0.125f * static_cast<float>(1 + (kvh * 2 + t) % 3);
          if (bits == 8) {
            const size_t base = (static_cast<size_t>(kvh) * length + t) * q8_words;
            q8_k[base] = std::bit_cast<uint32_t>(ks);
            q8_v[base] = std::bit_cast<uint32_t>(vs);
            for (int w = 0; w < dim / 4; ++w) {
              uint32_t kw = 0, vw = 0;
              for (int j = 0; j < 4; ++j) {
                const int d = w * 4 + j;
                const int kc = ((kvh * 7 + t * 3 + d) % 9) - 4;
                const int vc = ((kvh * 11 + t * 5 + d) % 11) - 5;
                kw |= static_cast<uint32_t>(kc + 128) << (8 * j);
                vw |= static_cast<uint32_t>(vc + 128) << (8 * j);
                k_ref[(kvh * length + t) * dim + d] = static_cast<float>(kc) * ks;
                v_ref[(kvh * length + t) * dim + d] = static_cast<float>(vc) * vs;
              }
              q8_k[base + 1 + w] = kw;
              q8_v[base + 1 + w] = vw;
            }
          } else {
            for (int d = 0; d < dim; ++d) {
              k_ref[(kvh * length + t) * dim + d] =
                  MLFloat16(0.1f * static_cast<float>(((kvh * 7 + t * 3 + d) % 9) - 4)).ToFloat();
              v_ref[(kvh * length + t) * dim + d] =
                  MLFloat16(0.2f * static_cast<float>(((kvh * 11 + t * 5 + d) % 11) - 5)).ToFloat();
            }
          }
        }
      }

      std::vector<float> expected(heads * dim, 0.0f);
      for (int h = 0; h < heads; ++h) {
        const int kvh = h / reps;
        std::vector<double> scores(length);
        double mx = -std::numeric_limits<double>::infinity();
        for (int t = 0; t < length; ++t) {
          double dot = 0.0;
          for (int d = 0; d < dim; ++d) {
            dot += static_cast<double>(q[h * dim + d]) * static_cast<double>(k_ref[(kvh * length + t) * dim + d]);
          }
          scores[t] = dot * scale;
          mx = std::max(mx, scores[t]);
        }
        double denom = 0.0;
        for (double& s : scores) {
          s = std::exp(s - mx);
          denom += s;
        }
        for (int d = 0; d < dim; ++d) {
          double acc = 0.0;
          for (int t = 0; t < length; ++t) {
            acc += (scores[t] / denom) * v_ref[(kvh * length + t) * dim + d];
          }
          expected[h * dim + d] = static_cast<float>(acc);
        }
      }

      OpTester test("GroupQueryAttention", 1, kMSDomain);
      test.AddAttribute<int64_t>("num_heads", heads);
      test.AddAttribute<int64_t>("kv_num_heads", kv_heads);
      test.AddAttribute<float>("scale", scale);
      test.AddInput<MLFloat16>("query", {1, 1, heads * dim}, ToFloat16(q));
      test.AddInput<MLFloat16>("key", {1, 0, kv_heads * dim}, {});
      test.AddInput<MLFloat16>("value", {1, 0, kv_heads * dim}, {});
      if (bits == 8) {
        auto pack_f16 = [](const std::vector<uint32_t>& words) {
          std::vector<MLFloat16> out;
          out.reserve(words.size() * 2);
          for (uint32_t w : words) {
            const auto halves = std::bit_cast<std::array<MLFloat16, 2>>(w);
            out.insert(out.end(), halves.begin(), halves.end());
          }
          return out;
        };
        test.AddInput<MLFloat16>("past_key", {1, kv_heads, length, 2 * q8_words}, pack_f16(q8_k));
        test.AddInput<MLFloat16>("past_value", {1, kv_heads, length, 2 * q8_words}, pack_f16(q8_v));
      } else {
        test.AddInput<MLFloat16>("past_key", {1, kv_heads, length, dim}, ToFloat16(k_ref));
        test.AddInput<MLFloat16>("past_value", {1, kv_heads, length, dim}, ToFloat16(v_ref));
      }
      test.AddInput<int32_t>("seqlens_k", {1}, {length - 1});
      test.AddInput<int32_t>("total_sequence_length", {1}, {length}, true);
      test.AddOutput<MLFloat16>("output", {1, 1, heads * dim}, ToFloat16(expected));
      test.SetOutputAbsErr("output", 5e-3f);
      SessionOptions options;
      ASSERT_STATUS_OK(options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
      test.Config(options).ConfigEp(std::move(ep)).RunWithConfig();
    }
  }
}

TEST(GroupQueryAttentionTest, WebGPU_Q4Decode_SplitMerge_WindowSinkBiasSoftcap) {
  // Split-merge Q4 decode combining local_window_size + head_sink + attention_bias + softcap,
  // exercising pre-window scale/slot guards and deferred inverse Hadamard in GqaDecodeMergeProgram.
  constexpr int heads = 4, kv_heads = 2, reps = heads / kv_heads, dim = 64;
  constexpr int length = 140, window = 80, start = length - window;  // start=60 spans tiles 0, 1, 2
  constexpr int words = 1 + dim / 8;
  constexpr float scale = 0.5f, softcap = 1.5f;
  constexpr std::array<double, 16> kCentroids = {
      -0.2377, -0.1809, -0.1419, -0.1104, -0.0829, -0.0578, -0.0342, -0.0113,
      0.0113, 0.0342, 0.0578, 0.0829, 0.1104, 0.1419, 0.1809, 0.2377};

  auto wht = [](std::vector<double>& x) {
    for (size_t stride = 1; stride < x.size(); stride *= 2) {
      for (size_t i = 0; i < x.size(); i += 2 * stride) {
        for (size_t j = 0; j < stride; ++j) {
          const double a = x[i + j], b = x[i + j + stride];
          x[i + j] = a + b;
          x[i + j + stride] = a - b;
        }
      }
    }
    const double inv_sqrt = 1.0 / std::sqrt(static_cast<double>(x.size()));
    for (double& val : x) val *= inv_sqrt;
  };

  std::vector<float> q(heads * dim);
  for (int h = 0; h < heads; ++h) {
    for (int d = 0; d < dim; ++d) {
      q[h * dim + d] = 0.25f * static_cast<float>(((h * 7 + d * 3) % 9) - 4);
    }
  }

  std::vector<float> past_k(kv_heads * (length - 1) * words, 0.0f);
  std::vector<float> past_v(kv_heads * (length - 1) * words, 0.0f);
  std::vector<float> new_k(kv_heads * dim, 0.0f);
  std::vector<float> new_v(kv_heads * dim, 0.0f);
  std::vector<double> k_rot(kv_heads * length * dim, 0.0);
  std::vector<double> v_rot(kv_heads * length * dim, 0.0);
  for (int kvh = 0; kvh < kv_heads; ++kvh) {
    for (int t = 0; t < length - 1; ++t) {
      const size_t base = (static_cast<size_t>(kvh) * (length - 1) + t) * words;
      // Pre-window slots carry huge sentinel scales to verify they are neither read nor accumulated.
      const float ks = t < start ? 1e20f : 0.5f * static_cast<float>(1 + (kvh + t) % 4);
      const float vs = t < start ? 1e20f : 0.75f * static_cast<float>(1 + (kvh * 3 + t) % 3);
      past_k[base] = ks;
      past_v[base] = vs;
      for (int w = 0; w < dim / 8; ++w) {
        uint32_t kw = 0, vw = 0;
        for (int n = 0; n < 8; ++n) {
          const int d = w * 8 + n;
          const uint32_t ki = static_cast<uint32_t>((kvh * 5 + t * 3 + d) & 0xF);
          const uint32_t vi = static_cast<uint32_t>((kvh * 9 + t * 7 + d * 3) & 0xF);
          kw |= ki << (4 * n);
          vw |= vi << (4 * n);
          k_rot[(kvh * length + t) * dim + d] = static_cast<double>(ks) * kCentroids[ki];
          v_rot[(kvh * length + t) * dim + d] = static_cast<double>(vs) * kCentroids[vi];
        }
        past_k[base + 1 + w] = std::bit_cast<float>(kw);
        past_v[base + 1 + w] = std::bit_cast<float>(vw);
      }
    }
    // Single new token (impulse along coord 0): WHT gives uniform +1/sqrt(64)=0.125 -> centroid index 12 (0.1419).
    const float k_amp = 1.0f + 0.5f * static_cast<float>(kvh);
    const float v_amp = 0.75f + 0.25f * static_cast<float>(kvh);
    new_k[kvh * dim] = k_amp;
    new_v[kvh * dim] = v_amp;
    for (int d = 0; d < dim; ++d) {
      k_rot[(kvh * length + (length - 1)) * dim + d] = static_cast<double>(k_amp) * kCentroids[12];
      v_rot[(kvh * length + (length - 1)) * dim + d] = static_cast<double>(v_amp) * kCentroids[12];
    }
  }

  std::vector<float> bias(heads * length);
  for (int h = 0; h < heads; ++h) {
    for (int t = 0; t < length; ++t) {
      bias[h * length + t] = 0.2f * static_cast<float>(((h * 3 + t) % 7) - 3);
    }
  }
  const std::vector<float> sink = {0.5f, 1.5f, -0.5f, 2.5f};

  std::vector<float> expected(heads * dim, 0.0f);
  for (int h = 0; h < heads; ++h) {
    const int kvh = h / reps;
    std::vector<double> q_rot(dim);
    for (int d = 0; d < dim; ++d) q_rot[d] = q[h * dim + d];
    wht(q_rot);
    for (double& val : q_rot) val *= scale;

    std::vector<double> scores(window);
    double mx = sink[h];
    for (int t = start; t < length; ++t) {
      double dot = 0.0;
      for (int d = 0; d < dim; ++d) {
        dot += q_rot[d] * k_rot[(kvh * length + t) * dim + d];
      }
      const double capped = static_cast<double>(softcap) * std::tanh(dot / softcap);
      scores[t - start] = capped + bias[h * length + t];
      mx = std::max(mx, scores[t - start]);
    }
    double denom = std::exp(static_cast<double>(sink[h]) - mx);
    for (double& s : scores) {
      s = std::exp(s - mx);
      denom += s;
    }
    std::vector<double> acc_rot(dim, 0.0);
    for (int t = start; t < length; ++t) {
      const double prob = scores[t - start] / denom;
      for (int d = 0; d < dim; ++d) {
        acc_rot[d] += prob * v_rot[(kvh * length + t) * dim + d];
      }
    }
    wht(acc_rot);
    for (int d = 0; d < dim; ++d) {
      expected[h * dim + d] = static_cast<float>(acc_rot[d]);
    }
  }

  ConfigOptions config;
  ASSERT_STATUS_OK(config.AddConfigEntry(webgpu::options::kKvCacheQuantizationBits, "4"));
  OpTester test("GroupQueryAttention", 1, kMSDomain);
  test.AddAttribute<int64_t>("num_heads", heads);
  test.AddAttribute<int64_t>("kv_num_heads", kv_heads);
  test.AddAttribute<int64_t>("local_window_size", window);
  test.AddAttribute<float>("scale", scale);
  test.AddAttribute<float>("softcap", softcap);
  test.AddInput<float>("query", {1, 1, heads * dim}, q);
  test.AddInput<float>("key", {1, 1, kv_heads * dim}, new_k);
  test.AddInput<float>("value", {1, 1, kv_heads * dim}, new_v);
  test.AddInput<float>("past_key", {1, kv_heads, length - 1, words}, past_k);
  test.AddInput<float>("past_value", {1, kv_heads, length - 1, words}, past_v);
  test.AddInput<int32_t>("seqlens_k", {1}, {length - 1});
  test.AddInput<int32_t>("total_sequence_length", {1}, {length}, true);
  test.AddOptionalInputEdge<float>();
  test.AddOptionalInputEdge<float>();
  test.AddOptionalInputEdge<int64_t>();
  test.AddInput<float>("attention_bias", {1, heads, 1, length}, bias);
  test.AddInput<float>("head_sink", {heads}, sink);
  test.AddOutput<float>("output", {1, 1, heads * dim}, expected);
  test.SetOutputAbsErr("output", 1e-4f);
  SessionOptions options;
  ASSERT_STATUS_OK(options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
  test.Config(options).ConfigEp(WebGpuExecutionProviderWithOptions(config)).RunWithConfig();
}

TEST(GroupQueryAttentionTest, WebGPU_DirectDecodeSinkPreservesSubnormalProduct) {
  constexpr int dim = 64;
  // Logits [0, -45] with V = [0, 1e38] and sink = 45. Folding sink into direct m before PV
  // computes exp(-90) (~8.2e-40 < FLT_MIN), which flushes to 0 under WGSL FTZ; rescaling after PV
  // keeps both factors normal (~2.86e18 * 2.86e-20 ~= 0.08194) and matches multi-tile merge.
  const double expected_val = (std::exp(-90.0) / (std::exp(-45.0) + std::exp(-90.0) + 1.0)) * 1e38;
  for (const int length : {2, 65}) {
    SCOPED_TRACE(length);
    OpTester test("GroupQueryAttention", 1, kMSDomain);
    test.AddAttribute<int64_t>("num_heads", 1);
    test.AddAttribute<int64_t>("kv_num_heads", 1);
    test.AddAttribute<float>("scale", 1.0f);

    std::vector<float> q(dim, 0.0f);
    q[0] = 1.0f;
    std::vector<float> past_k(length * dim, 0.0f);
    std::vector<float> past_v(length * dim, 0.0f);
    past_k[0] = 0.0f;
    past_k[dim] = -45.0f;
    std::fill_n(past_v.begin() + dim, dim, 1e38f);
    for (int t = 2; t < length; ++t) {
      past_k[t * dim] = -1000.0f;
    }

    test.AddInput<float>("query", {1, 1, dim}, q);
    test.AddInput<float>("key", {1, 0, dim}, {});
    test.AddInput<float>("value", {1, 0, dim}, {});
    test.AddInput<float>("past_key", {1, 1, length, dim}, past_k);
    test.AddInput<float>("past_value", {1, 1, length, dim}, past_v);
    test.AddInput<int32_t>("seqlens_k", {1}, {length - 1});
    test.AddInput<int32_t>("total_sequence_length", {1}, {length}, true);
    test.AddOptionalInputEdge<float>();
    test.AddOptionalInputEdge<float>();
    test.AddOptionalInputEdge<int64_t>();
    test.AddOptionalInputEdge<float>();
    test.AddInput<float>("head_sink", {1}, {45.0f});
    test.AddOutput<float>("output", {1, 1, dim}, std::vector<float>(dim, static_cast<float>(expected_val)));
    test.SetOutputAbsErr("output", 1e-3f);
    SessionOptions options;
    ASSERT_STATUS_OK(options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
    test.Config(options).ConfigEp(DefaultWebGpuExecutionProvider()).RunWithConfig();
  }
}

}  // namespace
}  // namespace onnxruntime::test

#endif
