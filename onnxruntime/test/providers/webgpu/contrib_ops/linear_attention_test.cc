// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#if !defined(ORT_MINIMAL_BUILD) && !defined(DISABLE_CONTRIB_OPS)

#include <cmath>
#include <type_traits>
#include <vector>

#include "gtest/gtest.h"
#include "core/providers/webgpu/webgpu_context.h"
#include "core/providers/webgpu/webgpu_provider_options.h"
#include "core/session/onnxruntime_session_options_config_keys.h"
#include "test/providers/provider_test_utils.h"
#include "test/util/include/default_providers.h"

namespace onnxruntime {
namespace test {
namespace {

template <typename T>
float AsFloat(T value) {
  if constexpr (std::is_same_v<T, MLFloat16>) {
    return value.ToFloat();
  } else {
    return value;
  }
}

template <typename T>
void RunPrefill(int batch, int sequence, int q_heads, int v_heads, int k_heads,
                int dk, int dv, bool with_initial_state, bool beta_broadcast = false,
                std::unique_ptr<IExecutionProvider> ep = DefaultWebGpuExecutionProvider()) {
  SCOPED_TRACE(::testing::Message() << "batch=" << batch << ", sequence=" << sequence
                                    << ", q_heads=" << q_heads << ", v_heads=" << v_heads
                                    << ", k_heads=" << k_heads << ", dk=" << dk << ", dv=" << dv
                                    << ", state=" << with_initial_state);
  if (!ep) {
    GTEST_SKIP() << "WebGPU is unavailable";
  }
  if constexpr (std::is_same_v<T, MLFloat16>) {
    const auto& context = webgpu::WebGpuContextFactory::DefaultContext();
    const bool supported = context.DeviceHasFeature(wgpu::FeatureName::ShaderF16);
    webgpu::WebGpuContextFactory::ReleaseContext(0);
    if (!supported) {
      GTEST_SKIP() << "Requires shader-f16";
    }
  }

  const auto values = [](int count, float amplitude, float bias, float frequency) {
    std::vector<T> result;
    result.reserve(count);
    for (int i = 0; i < count; ++i) {
      result.emplace_back(bias + amplitude * std::sin(static_cast<float>(i + 1) * frequency));
    }
    return result;
  };
  auto q = values(batch * sequence * q_heads * dk, 0.1f, 0.0f, 0.137f);
  auto k = values(batch * sequence * k_heads * dk, 0.1f, 0.0f, 0.173f);
  auto v = values(batch * sequence * v_heads * dv, 0.5f, 0.0f, 0.191f);
  auto initial = values(batch * v_heads * dk * dv, 0.02f, 0.0f, 0.233f);
  auto decay = values(batch * sequence * v_heads, 0.1f, -0.12f, 0.311f);
  const int beta_heads = beta_broadcast ? 1 : v_heads;
  auto beta = values(batch * sequence * beta_heads, 0.4f, 0.5f, 0.373f);
  const float scale = 1.0f / std::sqrt(static_cast<float>(dk));

  // Scalar reference on the actual rounded inputs. Compute q^T*S after the
  // update, independently of the shader's fused pre-update output reduction.
  std::vector<double> state(initial.size(), 0.0);
  if (with_initial_state) {
    for (size_t i = 0; i < initial.size(); ++i) state[i] = AsFloat(initial[i]);
  }
  std::vector<T> output(batch * sequence * v_heads * dv);
  for (int b = 0; b < batch; ++b) {
    for (int h = 0; h < v_heads; ++h) {
      const int qh = h * q_heads / v_heads;
      const int kh = h * k_heads / v_heads;
      for (int t = 0; t < sequence; ++t) {
        const int bt = b * sequence + t;
        const int gate = bt * v_heads + h;
        const double beta_value = AsFloat(beta[beta_broadcast ? bt : gate]);
        const double factor = std::exp(static_cast<double>(AsFloat(decay[gate])));
        for (int col = 0; col < dv; ++col) {
          double retrieved = 0.0;
          for (int row = 0; row < dk; ++row) {
            auto& s = state[((b * v_heads + h) * dk + row) * dv + col];
            s *= factor;
            retrieved += s * AsFloat(k[(bt * k_heads + kh) * dk + row]);
          }
          const double delta = beta_value * (AsFloat(v[gate * dv + col]) - retrieved);
          double projected = 0.0;
          for (int row = 0; row < dk; ++row) {
            auto& s = state[((b * v_heads + h) * dk + row) * dv + col];
            s += AsFloat(k[(bt * k_heads + kh) * dk + row]) * delta;
            projected += s * AsFloat(q[(bt * q_heads + qh) * dk + row]);
          }
          output[gate * dv + col] = T(static_cast<float>(projected * scale));
        }
      }
    }
  }
  std::vector<T> final_state;
  final_state.reserve(state.size());
  for (double value : state) final_state.emplace_back(static_cast<float>(value));

  OpTester test("LinearAttention", 1, kMSDomain);
  test.AddAttribute<std::string>("update_rule", "gated_delta");
  test.AddAttribute<int64_t>("q_num_heads", q_heads);
  test.AddAttribute<int64_t>("kv_num_heads", v_heads);
  test.AddAttribute<float>("scale", scale);
  test.AddInput<T>("query", {batch, sequence, q_heads * dk}, q);
  test.AddInput<T>("key", {batch, sequence, k_heads * dk}, k);
  test.AddInput<T>("value", {batch, sequence, v_heads * dv}, v);
  if (with_initial_state) {
    test.AddInput<T>("past_state", {batch, v_heads, dk, dv}, initial);
  } else {
    test.AddOptionalInputEdge<T>();
  }
  test.AddInput<T>("decay", {batch, sequence, v_heads}, decay);
  test.AddInput<T>("beta", {batch, sequence, beta_heads}, beta);
  test.AddOutput<T>("output", {batch, sequence, v_heads * dv}, output, false, 0.0001f, 0.002f);
  test.AddOutput<T>("present_state", {batch, v_heads, dk, dv}, final_state, false, 0.0001f, 0.002f);
  SessionOptions options;
  ASSERT_STATUS_OK(options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
  std::vector<std::unique_ptr<IExecutionProvider>> providers;
  providers.push_back(std::move(ep));
  test.Run(options, OpTester::ExpectResult::kExpectSuccess, {}, {}, nullptr, &providers);
}

}  // namespace

TEST(WebGpuLinearAttentionTest, PrefillFloat16ThresholdAndParity) {
  RunPrefill<MLFloat16>(2, 15, 2, 2, 2, 128, 128, true);
  RunPrefill<MLFloat16>(2, 16, 2, 2, 2, 128, 128, false);
  RunPrefill<MLFloat16>(2, 17, 2, 2, 2, 128, 128, true);
}

TEST(WebGpuLinearAttentionTest, PrefillFloat16Dimensions) {
  // Cover a single subgroup, partial preparation chunks, and the maximum dimensions.
  RunPrefill<MLFloat16>(1, 17, 1, 2, 1, 32, 4, false);
  RunPrefill<MLFloat16>(2, 17, 1, 2, 1, 96, 12, true);
  RunPrefill<MLFloat16>(1, 16, 1, 2, 1, 160, 132, true);
  RunPrefill<MLFloat16>(1, 17, 1, 2, 1, 256, 256, false);
}

TEST(WebGpuLinearAttentionTest, PrefillFloat32InverseGQA) {
  RunPrefill<float>(1, 16, 2, 4, 1, 128, 128, true);
  RunPrefill<float>(1, 16, 1, 2, 1, 160, 132, true);
}

TEST(WebGpuLinearAttentionTest, BroadcastBetaAcrossPrefillThreshold) {
  RunPrefill<float>(2, 15, 2, 4, 1, 128, 128, true, /*beta_broadcast=*/true);
  RunPrefill<float>(2, 16, 2, 4, 1, 128, 128, true, /*beta_broadcast=*/true);
  RunPrefill<float>(2, 16, 2, 4, 1, 128, 128, true, /*beta_broadcast=*/false);
}

TEST(WebGpuLinearAttentionTest, PrefillFallsBackWhenPreparedBufferNeedsSegmentation) {
  const auto& context = webgpu::WebGpuContextFactory::DefaultContext();
  const auto max_storage_bindings = context.DeviceLimits().maxStorageBuffersPerShaderStage;
  webgpu::WebGpuContextFactory::ReleaseContext(0);
  if (max_storage_bindings < 9) {
    GTEST_SKIP() << "Requires nine storage bindings for the segmented generic kernel";
  }

  WebGpuExecutionProviderTestOptions test_options{};
  test_options.max_storage_buffer_binding_size = 4096;
  ConfigOptions config;
  ASSERT_STATUS_OK(config.AddConfigEntry(webgpu::options::kMaxStorageBuffersPerShaderStage, "9"));
  // V and output each use two bindings. The generic kernel uses nine in
  // total, while splitting the 8 KiB prepared tensor would require ten.
  RunPrefill<MLFloat16>(1, 64, 1, 16, 1, 32, 4, false, /*beta_broadcast=*/false,
                        WebGpuExecutionProviderWithTestOptions(config, test_options));
}

TEST(WebGpuLinearAttentionTest, PrefillFloat16DimensionFallback) {
  // Exercise unaligned key/value dimensions and the upper value-dimension threshold.
  RunPrefill<MLFloat16>(1, 17, 2, 2, 1, 127, 128, true);
  RunPrefill<MLFloat16>(1, 17, 2, 2, 1, 128, 127, true);
  RunPrefill<MLFloat16>(1, 17, 2, 2, 1, 128, 260, true);
}

TEST(WebGpuLinearAttentionTest, InvalidDecayShapeRejected) {
  auto run_invalid_decay = [](const std::vector<int64_t>& decay_shape) {
    auto ep = DefaultWebGpuExecutionProvider();
    if (!ep) {
      GTEST_SKIP() << "WebGPU is unavailable";
    }
    constexpr int64_t batch = 1;
    constexpr int64_t sequence = 16;
    constexpr int64_t heads = 2;
    constexpr int64_t dk = 32;
    constexpr int64_t dv = 4;
    int64_t decay_elements = 1;
    for (int64_t dim : decay_shape) {
      decay_elements *= dim;
    }

    OpTester test("LinearAttention", 1, kMSDomain);
    test.AddAttribute<std::string>("update_rule", "gated_delta");
    test.AddAttribute<int64_t>("q_num_heads", heads);
    test.AddAttribute<int64_t>("kv_num_heads", heads);
    test.AddInput<float>("query", {batch, sequence, heads * dk}, std::vector<float>(batch * sequence * heads * dk, 0.1f));
    test.AddInput<float>("key", {batch, sequence, heads * dk}, std::vector<float>(batch * sequence * heads * dk, 0.1f));
    test.AddInput<float>("value", {batch, sequence, heads * dv}, std::vector<float>(batch * sequence * heads * dv, 0.1f));
    test.AddOptionalInputEdge<float>();
    test.AddInput<float>("decay", decay_shape, std::vector<float>(static_cast<size_t>(decay_elements), -0.1f));
    test.AddInput<float>("beta", {batch, sequence, heads}, std::vector<float>(batch * sequence * heads, 0.5f));
    test.AddOutput<float>("output", {batch, sequence, heads * dv}, std::vector<float>(batch * sequence * heads * dv, 0.0f));
    test.AddOutput<float>("present_state", {batch, heads, dk, dv}, std::vector<float>(batch * heads * dk * dv, 0.0f));

    SessionOptions options;
    ASSERT_STATUS_OK(options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
    std::vector<std::unique_ptr<IExecutionProvider>> providers;
    providers.push_back(std::move(ep));
    test.Run(options, OpTester::ExpectResult::kExpectFailure, "decay", {}, nullptr, &providers);
  };

  run_invalid_decay({16, 2});             // rank 2
  run_invalid_decay({1, 8, 2});           // T mismatch
  run_invalid_decay({1, 16, 3});          // last dim neither H_kv nor H_kv * d_k
}

}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD) && !defined(DISABLE_CONTRIB_OPS)
