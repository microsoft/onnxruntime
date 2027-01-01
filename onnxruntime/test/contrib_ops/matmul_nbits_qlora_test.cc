// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <algorithm>
#include <cmath>
#include <mutex>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>

#include "core/session/onnxruntime_session_options_config_keys.h"
#include "test/providers/provider_test_utils.h"
#include "test/util/include/default_providers.h"

#if defined(USE_WEBGPU) && !defined(DISABLE_CONTRIB_OPS)
#if !defined(ORT_USE_EP_API_ADAPTERS)
#include "contrib_ops/webgpu/quantization/matmul_nbits_common.h"
#include "core/providers/webgpu/math/subgroup_matrix_config.h"
#include "core/providers/webgpu/webgpu_context.h"
#if !defined(__wasm__) && !defined(USE_EXTERNAL_DAWN)
#include "dawn/native/DawnNative.h"
#endif
#endif
#include "core/providers/webgpu/webgpu_provider_options.h"
#endif

namespace onnxruntime::test {
#if defined(USE_WEBGPU) && !defined(DISABLE_CONTRIB_OPS)

template <typename T>
void RunEmptyAndActiveAdapters() {
  // Scalar output, a two-column tail, and a partial wide tile.
  for (const auto& [m, n] : {std::pair<int64_t, int64_t>{1, 1}, {2, 2}, {4, 2}, {5, 2}, {37, 129}}) {
    SCOPED_TRACE(MakeString("M=", m, ", N=", n));
    for (auto ranks : {std::pair{0, 0}, {0, 1}, {32, 0}, {32, 1}}) {
      auto ep = DefaultWebGpuExecutionProvider();
      ASSERT_NE(ep, nullptr);
      OpTester test("MatMulNBitsQLoRA", 1, kMSDomain);
      test.AddAttribute<int64_t>("K", 64);
      test.AddAttribute<int64_t>("N", n);
      test.AddInput<T>("X", {1, m, 64}, std::vector<T>(m * 64, T(0.5f)));
      test.AddInput<uint8_t>("W", {n, 2, 16}, std::vector<uint8_t>(n * 32, 0x99), true);
      test.AddInput<T>("S", {n, 2}, std::vector<T>(n * 2, T(0.03125f)), true);
      test.AddInput<uint8_t>("AQ", {ranks.first, 2, 32}, std::vector<uint8_t>(ranks.first * 64, 129));
      test.AddInput<T>("AS", {32, 2}, std::vector<T>(64, T(0.03125f)));
      test.AddInput<uint8_t>("BQ", {n, ranks.second, 32}, std::vector<uint8_t>(n * ranks.second * 32, 129));
      test.AddInput<T>("BS", {n, 1}, std::vector<T>(n, T(0.0625f)));
      const float expected = ranks.first && ranks.second ? 3.0f : 1.0f;
      test.AddOutput<T>("Y", {1, m, n}, std::vector<T>(m * n, T(expected)));
      std::vector<std::unique_ptr<IExecutionProvider>> eps;
      eps.push_back(std::move(ep));
      test.Run(OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &eps);
    }
  }
}

TEST(MatMulNBitsQLoRA, EmptyAndActiveAdapters) { RunEmptyAndActiveAdapters<MLFloat16>(); }
TEST(MatMulNBitsQLoRA, EmptyAndActiveAdaptersFp32) { RunEmptyAndActiveAdapters<float>(); }

TEST(MatMulNBitsQLoRA, SmallMJointDownFp16) {
  constexpr int64_t k = 2048, n = 16;
  for (const int64_t batch : {1, 2}) {
    for (const int64_t m : {1, 2, 4}) {
      SCOPED_TRACE(MakeString("batch=", batch, ", M=", m));
      OpTester test("MatMulNBitsQLoRA", 1, kMSDomain);
      test.AddAttribute<int64_t>("K", k);
      test.AddAttribute<int64_t>("N", n);
      test.AddAttribute<int64_t>("accuracy_level", 4);
      std::vector<MLFloat16> x(batch * m * k);
      std::vector<MLFloat16> expected(batch * m * n);
      for (int64_t row = 0; row < batch * m; ++row) {
        std::fill_n(x.begin() + row * k, k, MLFloat16(static_cast<float>(row + 1)));
        std::fill_n(expected.begin() + row * n, n, MLFloat16(static_cast<float>(32 * (row + 1))));
      }
      test.AddInput<MLFloat16>("X", {batch, m, k}, x);
      test.AddInput<uint8_t>("W", {n, k / 32, 16}, std::vector<uint8_t>(n * k / 2, 0x99), true);
      test.AddInput<MLFloat16>("S", {n, k / 32}, std::vector<MLFloat16>(n * k / 32, MLFloat16(1.0f / 128)), true);
      test.AddInput<uint8_t>("AQ", {32, k / 32, 32}, std::vector<uint8_t>(32 * k, 129));
      test.AddInput<MLFloat16>("AS", {32, k / 32}, std::vector<MLFloat16>(k, MLFloat16(1.0f / 128)));
      test.AddInput<uint8_t>("BQ", {n, 1, 32}, std::vector<uint8_t>(n * 32, 129));
      test.AddInput<MLFloat16>("BS", {n, 1}, std::vector<MLFloat16>(n, MLFloat16(1.0f / 32)));
      test.AddOutput<MLFloat16>("Y", {batch, m, n}, expected);
      test.SetOutputAbsErr("Y", 0.1f);
      std::vector<std::unique_ptr<IExecutionProvider>> eps;
      eps.push_back(DefaultWebGpuExecutionProvider());
      test.Run(OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &eps);
    }
  }
}

TEST(MatMulNBitsQLoRA, Fp16SmallMDp4a) {
  constexpr int64_t k = 2048;
  for (const int64_t batch : {1, 2}) {
    for (const int64_t m : {1, 2, 3}) {
      for (const int64_t n : {16, 17, 128}) {
        for (const bool active : {false, true}) {
          SCOPED_TRACE(MakeString("batch=", batch, ", M=", m, ", N=", n, ", active=", active));
          OpTester test("MatMulNBitsQLoRA", 1, kMSDomain);
          test.AddAttribute<int64_t>("K", k);
          test.AddAttribute<int64_t>("N", n);
          test.AddAttribute<int64_t>("accuracy_level", 4);
          std::vector<MLFloat16> x(batch * m * k);
          std::vector<MLFloat16> expected(batch * m * n);
          for (int64_t row = 0; row < batch * m; ++row) {
            const float row_scale = static_cast<float>(row + 1) / 8.0f;
            std::fill_n(x.begin() + row * k, k, MLFloat16(row_scale));
            std::fill_n(expected.begin() + row * n, n,
                        MLFloat16((active ? 32.0f : 16.0f) * row_scale));
          }
          test.AddInput<MLFloat16>("X", {batch, m, k}, x);
          test.AddInput<uint8_t>("W", {n, k / 32, 16}, std::vector<uint8_t>(n * k / 2, 0x99), true);
          test.AddInput<MLFloat16>("S", {n, k / 32}, std::vector<MLFloat16>(n * k / 32, MLFloat16(1.0f / 128)), true);
          test.AddInput<uint8_t>("AQ", {active ? 32 : 0, k / 32, 32},
                                 std::vector<uint8_t>(active ? 32 * k : 0, 129));
          test.AddInput<MLFloat16>("AS", {32, k / 32}, std::vector<MLFloat16>(k, MLFloat16(1.0f / 128)));
          test.AddInput<uint8_t>("BQ", {n, active ? 1 : 0, 32},
                                 std::vector<uint8_t>(active ? n * 32 : 0, 129));
          test.AddInput<MLFloat16>("BS", {n, 1}, std::vector<MLFloat16>(n, MLFloat16(1.0f / 32)));
          test.AddOutput<MLFloat16>("Y", {batch, m, n}, expected);
          test.SetOutputAbsErr("Y", 0.5f);
          std::vector<std::unique_ptr<IExecutionProvider>> eps;
          eps.push_back(DefaultWebGpuExecutionProvider());
          test.Run(OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &eps);
        }
      }
    }
  }
}

TEST(MatMulNBitsQLoRA, BatchedSubgroupMatrixDownRowTails) {
#if defined(ORT_USE_EP_API_ADAPTERS)
  GTEST_SKIP() << "Requires direct adapter capability inspection.";
#else
  auto probe = DefaultWebGpuExecutionProvider();
  ASSERT_NE(probe, nullptr);
  const auto& gpu = webgpu::WebGpuContextFactory::GetContext(probe->GetDeviceId());
  const auto& adapter = gpu.AdapterInfo();
  const auto& configs = gpu.SubgroupMatrixConfigs();
  constexpr auto kF16 = wgpu::SubgroupMatrixComponentType::F16;
  constexpr auto kF32 = wgpu::SubgroupMatrixComponentType::F32;
  const auto config = webgpu::detail::SelectSubgroupMatrixConfigFromAdapterConfigs(
      {configs.configs, configs.configCount}, adapter.subgroupMinSize, adapter.subgroupMaxSize,
      gpu.DeviceHasFeature(wgpu::FeatureName::SubgroupSizeControl),
      {{kF16, kF32, 8, 8, 8, 32, false}});
  if (!gpu.DeviceHasFeature(wgpu::FeatureName::ChromiumExperimentalSubgroupMatrix) || !config.has_value()) {
    GTEST_SKIP() << "Requires the FP16 batched subgroup-matrix down configuration.";
  }
  probe.reset();

  constexpr int64_t n = 16;
  for (const auto& [batch, m, k] : {std::tuple<int64_t, int64_t, int64_t>{1, 1, 32},
                                    {1, 4, 32},
                                    {1, 5, 32},
                                    {1, 33, 64},
                                    {1, 127, 96},
                                    {1, 255, 32},
                                    {2, 33, 64},
                                    {1, 33, 2048},
                                    {1, 128, 2048}}) {
    SCOPED_TRACE(MakeString("batch=", batch, ", M=", m, ", K=", k));
    // The two-batch case packs the down-projection scales. Distinct values expose a missing view offset.
    const bool force_packing = batch == 2;
    const float up_scale = force_packing ? 2.0f : 1.0f;
    OpTester test("MatMulNBitsQLoRAMlp", 1, kMSDomain);
    test.AddAttribute<int64_t>("K", k);
    test.AddAttribute<int64_t>("N", n);
    test.AddAttribute<int64_t>("bits", 4);
    test.AddAttribute<int64_t>("block_size", 32);
    test.AddAttribute<int64_t>("lora_bits", 8);
    test.AddAttribute<int64_t>("lora_block_size", 32);
    test.AddAttribute<int64_t>("accuracy_level", 4);
    test.AddAttribute("activation", "silu");
    test.AddInput<MLFloat16>("A", {batch, m, k}, std::vector<MLFloat16>(batch * m * k, MLFloat16(1.0f)));
    test.AddOptionalInputEdge<MLFloat16>();  // skip
    test.AddOptionalInputEdge<MLFloat16>();  // norm_scale
    for (int projection = 0; projection < 2; ++projection) {
      test.AddInput<uint8_t>(MakeString("weight_", projection).c_str(), {n, k / 32, 16},
                             std::vector<uint8_t>(n * k / 2, 0x88), true);
      test.AddInput<MLFloat16>(MakeString("scales_", projection).c_str(), {n, k / 32},
                               std::vector<MLFloat16>(n * k / 32, MLFloat16(1.0f)), true);
      test.AddOptionalInputEdge<MLFloat16>();  // bias
    }
    for (int projection = 0; projection < 2; ++projection) {
      test.AddInput<uint8_t>(MakeString("lora_A_", projection).c_str(), {32, k / 32, 32},
                             std::vector<uint8_t>(32 * k, 129));
      test.AddInput<MLFloat16>(MakeString("lora_A_scales_", projection).c_str(), {32, k / 32},
                               std::vector<MLFloat16>(k, MLFloat16((projection == 0 ? 1.0f : up_scale) / 32.0f)));
      test.AddInput<uint8_t>(MakeString("lora_B_", projection).c_str(), {n, 1, 32},
                             std::vector<uint8_t>(n * 32, 129));
      test.AddInput<MLFloat16>(MakeString("lora_B_scales_", projection).c_str(), {n, 1},
                               std::vector<MLFloat16>(n, MLFloat16(1.0f / 32.0f)));
    }
    const float up = static_cast<float>(k / 32);
    const float expected = up_scale * up * up / (1.0f + std::exp(-up));
    test.AddOutput<MLFloat16>("Y", {batch, m, n}, std::vector<MLFloat16>(batch * m * n, MLFloat16(expected)));
    test.SetOutputAbsErr("Y", 0.1f);

    SessionOptions options;
    options.session_log_severity_level = static_cast<int>(logging::Severity::kINFO);
    ConfigOptions config_options;
    if (force_packing) {
      ASSERT_STATUS_OK(config_options.AddConfigEntry(webgpu::options::kMaxStorageBuffersPerShaderStage, "6"));
    }
    auto ep = force_packing ? WebGpuExecutionProviderWithOptions(config_options) : DefaultWebGpuExecutionProvider();
    ASSERT_NE(ep, nullptr);
    if (force_packing) {
      ASSERT_EQ(webgpu::WebGpuContextFactory::GetContext(ep->GetDeviceId()).DeviceLimits().maxStorageBuffersPerShaderStage, 6u);
    }
    std::vector<std::unique_ptr<IExecutionProvider>> eps;
    eps.push_back(std::move(ep));
    testing::internal::CaptureStderr();
    test.Run(options, OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &eps);
    const auto logs = testing::internal::GetCapturedStderr();
    if (m <= contrib::webgpu::kMinMForTileOptimization) {
      EXPECT_EQ(logs.find("SubgroupMatrixMatMulNBitsBatchedDown"), std::string::npos) << logs;
    } else {
      EXPECT_NE(logs.find("SubgroupMatrixMatMulNBitsBatchedDown"), std::string::npos) << logs;
    }
  }
#endif
}

TEST(MatMulNBitsQLoRA, BatchedDP4ADownSmallPrefill) {
#if defined(ORT_USE_EP_API_ADAPTERS)
  GTEST_SKIP() << "Requires direct adapter capability inspection.";
#else
  auto probe = DefaultWebGpuExecutionProvider();
  ASSERT_NE(probe, nullptr);
  if (!contrib::webgpu::HasDP4ADeviceSupport(probe->GetDeviceId())) {
    GTEST_SKIP() << "Requires DP4A device support.";
  }
  constexpr int64_t n = 16;
  for (const auto& [batch, m, k] : {std::tuple<int64_t, int64_t, int64_t>{1, 5, 2048}, {2, 33, 2048}, {1, 128, 2048}, {1, 255, 3072}, {1, 256, 2048}}) {
    SCOPED_TRACE(MakeString("batch=", batch, ", M=", m, ", K=", k));
    OpTester test("MatMulNBitsQLoRAMlp", 1, kMSDomain);
    test.AddAttribute<int64_t>("K", k);
    test.AddAttribute<int64_t>("N", n);
    test.AddAttribute<int64_t>("bits", 4);
    test.AddAttribute<int64_t>("block_size", 32);
    test.AddAttribute<int64_t>("lora_bits", 8);
    test.AddAttribute<int64_t>("lora_block_size", 32);
    test.AddAttribute<int64_t>("accuracy_level", 4);
    test.AddAttribute("activation", "silu");
    std::vector<MLFloat16> x(batch * m * k), expected(batch * m * n);
    for (int64_t row = 0; row < batch * m; ++row) {
      const float value = 1.0f + static_cast<float>(row % 3) * 0.25f;
      std::fill_n(x.begin() + row * k, k, MLFloat16(value));
      std::fill_n(expected.begin() + row * n, n, MLFloat16(static_cast<float>(k * k) / 1024.0f * value * value));
    }
    test.AddInput<MLFloat16>("A", {batch, m, k}, x);
    test.AddOptionalInputEdge<MLFloat16>();  // skip
    test.AddOptionalInputEdge<MLFloat16>();  // norm_scale
    for (int projection = 0; projection < 2; ++projection) {
      test.AddInput<uint8_t>(MakeString("weight_", projection).c_str(), {n, k / 32, 16},
                             std::vector<uint8_t>(n * k / 2, 0x88), true);
      test.AddInput<MLFloat16>(MakeString("scales_", projection).c_str(), {n, k / 32},
                               std::vector<MLFloat16>(n * k / 32, MLFloat16(1.0f)), true);
      test.AddOptionalInputEdge<MLFloat16>();  // bias
    }
    for (int projection = 0; projection < 2; ++projection) {
      test.AddInput<uint8_t>(MakeString("lora_A_", projection).c_str(), {32, k / 32, 32},
                             std::vector<uint8_t>(32 * k, 129));
      test.AddInput<MLFloat16>(MakeString("lora_A_scales_", projection).c_str(), {32, k / 32},
                               std::vector<MLFloat16>(k, MLFloat16(1.0f / 32.0f)));
      test.AddInput<uint8_t>(MakeString("lora_B_", projection).c_str(), {n, 1, 32},
                             std::vector<uint8_t>(n * 32, 129));
      test.AddInput<MLFloat16>(MakeString("lora_B_scales_", projection).c_str(), {n, 1},
                               std::vector<MLFloat16>(n, MLFloat16(1.0f / 32.0f)));
    }
    test.AddOutput<MLFloat16>("Y", {batch, m, n}, expected);
    test.SetOutputAbsErr("Y", 0.1f);
    std::vector<std::unique_ptr<IExecutionProvider>> eps;
    eps.push_back(DefaultWebGpuExecutionProvider());
    test.Run(OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &eps);
  }
#endif
}

TEST(MatMulNBitsQLoRA, BatchedDP4AQkvDownSmallPrefill) {
#if defined(ORT_USE_EP_API_ADAPTERS)
  GTEST_SKIP() << "Requires direct adapter capability inspection.";
#else
  auto probe = DefaultWebGpuExecutionProvider();
  ASSERT_NE(probe, nullptr);
  if (!contrib::webgpu::HasDP4ADeviceSupport(probe->GetDeviceId())) {
    GTEST_SKIP() << "Requires DP4A device support.";
  }
  constexpr int64_t k = 2048, n = 16;
  std::vector<uint8_t> aq(32 * k);
  for (int64_t col = 0; col < 32 * k; ++col) aq[col] = col % 2 == 0 ? 129 : 127;
  for (const auto& [batch, m] : {std::pair<int64_t, int64_t>{1, 5}, {2, 33}, {1, 128}, {1, 255}, {1, 256}}) {
    SCOPED_TRACE(MakeString("batch=", batch, ", M=", m));
    OpTester test("MatMulNBitsQLoRAQkv", 1, kMSDomain);
    test.AddAttribute<int64_t>("K", k);
    test.AddAttribute<int64_t>("Nq", n);
    test.AddAttribute<int64_t>("Nkv", n);
    test.AddAttribute<int64_t>("bits", 4);
    test.AddAttribute<int64_t>("block_size", 32);
    test.AddAttribute<int64_t>("lora_bits", 8);
    test.AddAttribute<int64_t>("lora_block_size", 32);
    test.AddAttribute<int64_t>("accuracy_level", 4);
    std::vector<MLFloat16> x(batch * m * k), expected(batch * m * n);
    for (int64_t row = 0; row < batch * m; ++row) {
      const float sign = row % 2 == 0 ? 1.0f : -1.0f;
      for (int64_t col = 0; col < k; ++col) x[row * k + col] = MLFloat16(col % 2 == 0 ? sign : -sign);
      std::fill_n(expected.begin() + row * n, n, MLFloat16(64.0f * sign));
    }
    test.AddInput<MLFloat16>("A", {batch, m, k}, x);
    test.AddOptionalInputEdge<MLFloat16>();  // skip
    test.AddInput<MLFloat16>("norm_scale", {k}, std::vector<MLFloat16>(k, MLFloat16(1.0f)));
    for (int projection = 0; projection < 3; ++projection) {
      test.AddInput<uint8_t>(MakeString("weight_", projection).c_str(), {n, k / 32, 16},
                             std::vector<uint8_t>(n * k / 2, 0x88), true);
      test.AddInput<MLFloat16>(MakeString("scales_", projection).c_str(), {n, k / 32},
                               std::vector<MLFloat16>(n * k / 32, MLFloat16(1.0f)), true);
      test.AddOptionalInputEdge<MLFloat16>();  // bias
    }
    for (int projection = 0; projection < 3; ++projection) {
      test.AddInput<uint8_t>(MakeString("lora_A_", projection).c_str(), {32, k / 32, 32}, aq);
      test.AddInput<MLFloat16>(MakeString("lora_A_scales_", projection).c_str(), {32, k / 32},
                               std::vector<MLFloat16>(k, MLFloat16(1.0f / 32.0f)));
      test.AddInput<uint8_t>(MakeString("lora_B_", projection).c_str(), {n, 1, 32},
                             std::vector<uint8_t>(n * 32, 129));
      test.AddInput<MLFloat16>(MakeString("lora_B_scales_", projection).c_str(), {n, 1},
                               std::vector<MLFloat16>(n, MLFloat16(1.0f / 32.0f)));
    }
    for (const char* output : {"Q", "K", "V"}) {
      test.AddOutput<MLFloat16>(output, {batch, m, n}, expected);
      test.SetOutputAbsErr(output, 0.1f);
    }
    std::vector<std::unique_ptr<IExecutionProvider>> eps;
    eps.push_back(DefaultWebGpuExecutionProvider());
    test.Run(OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &eps);
  }
#endif
}

TEST(MatMulNBitsQLoRA, FusedEmptyAdaptersRejectMalformedBaseWeights) {
  for (bool qkv : {false, true}) {
    const int projection_count = qkv ? 3 : 2;
    for (int bad_projection = 0; bad_projection < projection_count; ++bad_projection) {
      for (bool bad_weight : {false, true}) {
        SCOPED_TRACE(MakeString(qkv ? "QKV" : "MLP", ", projection=", bad_projection,
                                ", bad_weight=", bad_weight));
        auto ep = DefaultWebGpuExecutionProvider();
        ASSERT_NE(ep, nullptr);
        OpTester test(qkv ? "MatMulNBitsQLoRAQkv" : "MatMulNBitsQLoRAMlp", 1, kMSDomain);
        test.AddAttribute<int64_t>("K", 32);
        if (qkv) {
          test.AddAttribute<int64_t>("Nq", 8);
          test.AddAttribute<int64_t>("Nkv", 4);
        } else {
          test.AddAttribute<int64_t>("N", 8);
          test.AddAttribute("activation", "silu");
        }
        test.AddAttribute<int64_t>("bits", 4);
        test.AddAttribute<int64_t>("block_size", 32);
        test.AddAttribute<int64_t>("lora_bits", 8);
        test.AddAttribute<int64_t>("lora_block_size", 32);
        test.AddInput<MLFloat16>("A", {1, 32}, std::vector<MLFloat16>(32, MLFloat16(0.5f)));
        test.AddOptionalInputEdge<MLFloat16>();  // skip
        if (qkv) {
          test.AddInput<MLFloat16>("norm_scale", {32}, std::vector<MLFloat16>(32, MLFloat16(1.0f)));
        } else {
          test.AddOptionalInputEdge<MLFloat16>();  // norm_scale
        }
        for (int projection = 0; projection < projection_count; ++projection) {
          const int64_t n = qkv && projection > 0 ? 4 : 8;
          const bool invalid = projection == bad_projection;
          const int64_t weight_n = invalid && bad_weight ? n - 1 : n;
          const int64_t scale_n = invalid && !bad_weight ? n / 2 : n;
          test.AddInput<uint8_t>(MakeString("weight_", projection).c_str(), {weight_n, 1, 16},
                                 std::vector<uint8_t>(weight_n * 16, 0x99), true);
          test.AddInput<MLFloat16>(MakeString("scales_", projection).c_str(), {scale_n, 1},
                                   std::vector<MLFloat16>(scale_n, MLFloat16(0.03125f)), true);
          test.AddOptionalInputEdge<MLFloat16>();  // bias
        }
        for (int projection = 0; projection < projection_count; ++projection) {
          const int64_t n = qkv && projection > 0 ? 4 : 8;
          test.AddInput<uint8_t>(MakeString("lora_A_", projection).c_str(), {32, 1, 32},
                                 std::vector<uint8_t>(1024, 129));
          test.AddInput<MLFloat16>(MakeString("lora_A_scales_", projection).c_str(), {32, 1},
                                   std::vector<MLFloat16>(32, MLFloat16(0.03125f)));
          test.AddInput<uint8_t>(MakeString("lora_B_", projection).c_str(), {n, 0, 32}, {});
          test.AddInput<MLFloat16>(MakeString("lora_B_scales_", projection).c_str(), {n, 1},
                                   std::vector<MLFloat16>(n, MLFloat16(0.0625f)));
        }
        if (qkv) {
          test.AddOutput<MLFloat16>("Q", {1, 8}, std::vector<MLFloat16>(8));
          test.AddOutput<MLFloat16>("K", {1, 4}, std::vector<MLFloat16>(4));
          test.AddOutput<MLFloat16>("V", {1, 4}, std::vector<MLFloat16>(4));
        } else {
          test.AddOutput<MLFloat16>("Y", {1, 8}, std::vector<MLFloat16>(8));
        }
        std::vector<std::unique_ptr<IExecutionProvider>> eps;
        eps.push_back(std::move(ep));
        test.Run(OpTester::ExpectResult::kExpectFailure, "Invalid base weight/scales shape.", {}, nullptr, &eps);
      }
    }
  }
}

TEST(MatMulNBitsQLoRA, FusedActiveAdaptersRejectRankOneInput) {
  constexpr int64_t k = 32, n = 16;
  for (const bool qkv : {false, true}) {
    SCOPED_TRACE(qkv ? "QKV" : "MLP");
    OpTester test(qkv ? "MatMulNBitsQLoRAQkv" : "MatMulNBitsQLoRAMlp", 1, kMSDomain);
    test.AddAttribute<int64_t>("K", k);
    if (qkv) {
      test.AddAttribute<int64_t>("Nq", n);
      test.AddAttribute<int64_t>("Nkv", n);
    } else {
      test.AddAttribute<int64_t>("N", n);
      test.AddAttribute("activation", "silu");
    }
    test.AddAttribute<int64_t>("bits", 4);
    test.AddAttribute<int64_t>("block_size", 32);
    test.AddAttribute<int64_t>("lora_bits", 8);
    test.AddAttribute<int64_t>("lora_block_size", 32);
    test.AddInput<float>("A", {k}, std::vector<float>(k, 1.0f));
    test.AddOptionalInputEdge<float>();
    if (qkv) {
      test.AddInput<float>("norm_scale", {k}, std::vector<float>(k, 1.0f));
    } else {
      test.AddOptionalInputEdge<float>();
    }
    const int projection_count = qkv ? 3 : 2;
    for (int i = 0; i < projection_count; ++i) {
      const auto suffix = std::to_string(i);
      test.AddInput<uint8_t>(("weight_" + suffix).c_str(), {n, 1, 16}, std::vector<uint8_t>(n * 16, 0x99), true);
      test.AddInput<float>(("scales_" + suffix).c_str(), {n, 1}, std::vector<float>(n, 0.03125f), true);
      test.AddOptionalInputEdge<float>();
    }
    for (int i = 0; i < projection_count; ++i) {
      const auto suffix = std::to_string(i);
      test.AddInput<uint8_t>(("lora_A_" + suffix).c_str(), {32, 1, 32}, std::vector<uint8_t>(32 * k, 129));
      test.AddInput<float>(("lora_A_scales_" + suffix).c_str(), {32, 1}, std::vector<float>(32, 0.03125f));
      test.AddInput<uint8_t>(("lora_B_" + suffix).c_str(), {n, 1, 32}, std::vector<uint8_t>(n * 32, 129));
      test.AddInput<float>(("lora_B_scales_" + suffix).c_str(), {n, 1}, std::vector<float>(n, 0.03125f));
    }
    if (qkv) {
      for (const char* output : {"Q", "K", "V"}) {
        test.AddOutput<float>(output, {n}, std::vector<float>(n));
      }
    } else {
      test.AddOutput<float>("Y", {n}, std::vector<float>(n));
    }
    std::vector<std::unique_ptr<IExecutionProvider>> eps;
    eps.push_back(DefaultWebGpuExecutionProvider());
    test.Run(OpTester::ExpectResult::kExpectFailure, "requires A rank at least two", {}, nullptr, &eps);
  }
}

#ifndef ORT_NO_EXCEPTIONS
TEST(MatMulNBitsQLoRA, RejectsUnsupportedWebGpuConfigurations) {
  struct Config {
    int64_t k = 64, n = 128, rank = 32, bits = 4, block_size = 32, lora_bits = 8, lora_block_size = 32;
    const char* error = "WebGPU MatMulNBitsQLoRA supports only bits=4";
  };
  const Config configs[] = {
      {64, 128, 32, 8},
      {64, 128, 32, 4, 64},
      {64, 128, 32, 4, 32, 4},
      {64, 128, 32, 4, 32, 8, 64},
      {64, 128, 7, 4, 32, 8, 32, "WebGPU MatMulNBitsQLoRA supports only adapter rank 32"},
      {64, 128, 64, 4, 32, 8, 32, "WebGPU MatMulNBitsQLoRA supports only adapter rank 32"},
      {63, 128, 32, 4, 32, 8, 32, "WebGPU MatMulNBitsQLoRA requires positive K"},
  };
  for (const Config& c : configs) {
    auto ep = DefaultWebGpuExecutionProvider();
    ASSERT_NE(ep, nullptr);
    OpTester test("MatMulNBitsQLoRA", 1, kMSDomain);
    test.AddAttribute("K", c.k);
    test.AddAttribute("N", c.n);
    test.AddAttribute("bits", c.bits);
    test.AddAttribute("block_size", c.block_size);
    test.AddAttribute("lora_bits", c.lora_bits);
    test.AddAttribute("lora_block_size", c.lora_block_size);
    const auto k_blocks = (c.k + c.block_size - 1) / c.block_size;
    const auto lora_k_blocks = (c.k + c.lora_block_size - 1) / c.lora_block_size;
    const auto r_blocks = (c.rank + c.lora_block_size - 1) / c.lora_block_size;
    const auto blob = c.block_size * c.bits / 8;
    const auto lora_blob = c.lora_block_size * c.lora_bits / 8;
    test.AddInput<float>("X", {1, 1, c.k}, std::vector<float>(c.k, 0.5f));
    test.AddInput<uint8_t>("W", {c.n, k_blocks, blob}, std::vector<uint8_t>(c.n * k_blocks * blob), true);
    test.AddInput<float>("S", {c.n, k_blocks}, std::vector<float>(c.n * k_blocks, 1.0f), true);
    test.AddInput<uint8_t>("AQ", {c.rank, lora_k_blocks, lora_blob},
                           std::vector<uint8_t>(c.rank * lora_k_blocks * lora_blob));
    test.AddInput<float>("AS", {c.rank, lora_k_blocks}, std::vector<float>(c.rank * lora_k_blocks, 1.0f));
    test.AddInput<uint8_t>("BQ", {c.n, r_blocks, lora_blob}, std::vector<uint8_t>(c.n * r_blocks * lora_blob));
    test.AddInput<float>("BS", {c.n, r_blocks}, std::vector<float>(c.n * r_blocks, 1.0f));
    test.AddOutput<float>("Y", {1, 1, c.n}, std::vector<float>(c.n));
    std::vector<std::unique_ptr<IExecutionProvider>> eps;
    eps.push_back(std::move(ep));
    test.Run(OpTester::ExpectResult::kExpectFailure, c.error, {}, nullptr, &eps);
  }
}
#endif  // ORT_NO_EXCEPTIONS

TEST(MatMulNBitsQLoRA, PrefillSubgroupMatrixCancellation) {
#if defined(ORT_USE_EP_API_ADAPTERS)
  GTEST_SKIP() << "Hardware-specific dispatch checks require direct adapter capability inspection.";
#else
  auto ep = DefaultWebGpuExecutionProvider();
  ASSERT_NE(ep, nullptr);
  auto& gpu = webgpu::WebGpuContextFactory::GetContext(ep->GetDeviceId());
  constexpr auto kF16 = wgpu::SubgroupMatrixComponentType::F16;
  const auto& adapter = gpu.AdapterInfo();
  const auto& device_configs = gpu.SubgroupMatrixConfigs();
  const auto config = webgpu::detail::SelectSubgroupMatrixConfigFromAdapterConfigs(
      {device_configs.configs, device_configs.configCount},
      adapter.subgroupMinSize, adapter.subgroupMaxSize,
      gpu.DeviceHasFeature(wgpu::FeatureName::SubgroupSizeControl),
      {{kF16, kF16, 16, 16, 16, 32, true},
       {kF16, kF16, 8, 16, 16, 32, true},
       {kF16, wgpu::SubgroupMatrixComponentType::F32, 8, 8, 8, 32, false}});
  if (!gpu.DeviceHasFeature(wgpu::FeatureName::ChromiumExperimentalSubgroupMatrix) || !config.has_value()) {
    GTEST_SKIP() << "Requires a compatible FP16 subgroup-matrix configuration.";
  }
  // Exercise the partial row tile and the larger D3D12 wave32 prefill tile.
  // The dispatch assertion prevents a fallback from hiding numerical failures.
  constexpr int64_t n = 128;
  for (const auto& [m, k] : {std::pair<int64_t, int64_t>{65, 64}, {128, 2048}, {1024, 2048}}) {
    SCOPED_TRACE(MakeString("M=", m, ", K=", k));
    OpTester test("MatMulNBitsQLoRA", 1, kMSDomain);
    test.AddAttribute<int64_t>("K", k);
    test.AddAttribute<int64_t>("N", n);
    test.AddAttribute<int64_t>("accuracy_level", 4);
    test.AddInput<MLFloat16>("X", {1, m, k}, std::vector<MLFloat16>(m * k, MLFloat16(1.0f)));
    test.AddInput<uint8_t>("W", {n, k / 32, 16}, std::vector<uint8_t>(n * k / 2, 0x99), true);
    test.AddInput<MLFloat16>("S", {n, k / 32},
                             std::vector<MLFloat16>(n * k / 32, MLFloat16(1024.0f / static_cast<float>(k))), true);
    // Base=1024, T[0]=1/16 and T[16]=1. The two matrix K steps contribute
    // +0.5 and -1024. Accumulating directly into the FP16 base loses the 0.5.
    std::vector<uint8_t> aq(32 * k, 128), bq(n * 32, 128);
    std::vector<MLFloat16> as(k, MLFloat16(1.0f));
    for (const int64_t rank : {0, 16}) {
      std::fill_n(aq.begin() + rank * k, 64, uint8_t{129});
      std::fill_n(as.begin() + rank * (k / 32), 2, MLFloat16(rank == 0 ? 1.0f / 1024 : 1.0f / 64));
    }
    for (int64_t col = 0; col < n; ++col) {
      bq[col * 32] = 129;
      bq[col * 32 + 16] = 0;
    }
    test.AddInput<uint8_t>("AQ", {32, k / 32, 32}, aq);
    test.AddInput<MLFloat16>("AS", {32, k / 32}, as);
    test.AddInput<uint8_t>("BQ", {n, 1, 32}, bq);
    test.AddInput<MLFloat16>("BS", {n, 1}, std::vector<MLFloat16>(n, MLFloat16(8.0f)));
    test.AddOutput<MLFloat16>("Y", {1, m, n}, std::vector<MLFloat16>(m * n, MLFloat16(0.5f)));

    SessionOptions session_options;
    session_options.session_log_severity_level = static_cast<int>(logging::Severity::kINFO);
    std::vector<std::unique_ptr<IExecutionProvider>> eps;
    eps.push_back(DefaultWebGpuExecutionProvider());
    testing::internal::CaptureStderr();
    test.Run(session_options, OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &eps);
    const auto logs = testing::internal::GetCapturedStderr();
    EXPECT_NE(logs.find("SubgroupMatrixMatMulNBitsQLoRAUp"), std::string::npos) << logs;
  }
#endif
}

TEST(MatMulNBitsQLoRA, PrefillSubgroupMatrixSplitKCancellation) {
#if defined(ORT_USE_EP_API_ADAPTERS)
  GTEST_SKIP() << "Requires direct adapter capability inspection.";
#else
  auto ep = DefaultWebGpuExecutionProvider();
  ASSERT_NE(ep, nullptr);
  const auto& gpu = webgpu::WebGpuContextFactory::GetContext(ep->GetDeviceId());
  const auto& info = gpu.AdapterInfo();
  const auto& configs = gpu.SubgroupMatrixConfigs();
  constexpr auto kF16 = wgpu::SubgroupMatrixComponentType::F16;
  constexpr auto kF32 = wgpu::SubgroupMatrixComponentType::F32;
  using webgpu::detail::SelectSubgroupMatrixConfigFromAdapterConfigs;
  if (!gpu.DeviceHasFeature(wgpu::FeatureName::ChromiumExperimentalSubgroupMatrix) ||
      !SelectSubgroupMatrixConfigFromAdapterConfigs(
          {configs.configs, configs.configCount}, info.subgroupMinSize, info.subgroupMaxSize,
          gpu.DeviceHasFeature(wgpu::FeatureName::SubgroupSizeControl),
          {{kF16, kF32, 8, 8, 8, 32, false}})) {
    GTEST_SKIP() << "Requires an 8x8x8 FP16-input, FP32-result subgroup matrix.";
  }

  constexpr int64_t m = 33, n = 16, k = 4096;
  constexpr int64_t split_size = k / 8;
  std::vector<MLFloat16> a_scales(k, MLFloat16(0.0f));
  std::vector<uint8_t> aq(32 * k, 128);
  // Rank zero sums to 2048.5 in the first split and -2048 in the second.
  // Storing either partial in FP16 before summing loses the expected 0.5.
  aq[0] = aq[32] = 129;
  aq[split_size] = 127;
  a_scales[0] = a_scales[split_size / 32] = MLFloat16(2048.0f);
  a_scales[1] = MLFloat16(0.5f);
  std::vector<uint8_t> bq(n * 32, 128);
  for (int64_t col = 0; col < n; ++col) {
    bq[col * 32] = 129;
  }

  OpTester test("MatMulNBitsQLoRA", 1, kMSDomain);
  test.AddAttribute<int64_t>("K", k);
  test.AddAttribute<int64_t>("N", n);
  test.AddAttribute<int64_t>("accuracy_level", 4);
  test.AddInput<MLFloat16>("X", {1, m, k}, std::vector<MLFloat16>(m * k, MLFloat16(1.0f)));
  test.AddInput<uint8_t>("W", {n, k / 32, 16}, std::vector<uint8_t>(n * k / 2, 0x88), true);
  test.AddInput<MLFloat16>("S", {n, k / 32}, std::vector<MLFloat16>(n * k / 32, MLFloat16(1.0f)), true);
  test.AddInput<uint8_t>("AQ", {32, k / 32, 32}, aq);
  test.AddInput<MLFloat16>("AS", {32, k / 32}, a_scales);
  test.AddInput<uint8_t>("BQ", {n, 1, 32}, bq);
  test.AddInput<MLFloat16>("BS", {n, 1}, std::vector<MLFloat16>(n, MLFloat16(1.0f)));
  test.AddOutput<MLFloat16>("Y", {1, m, n}, std::vector<MLFloat16>(m * n, MLFloat16(0.5f)));

  SessionOptions session_options;
  session_options.session_log_severity_level = static_cast<int>(logging::Severity::kINFO);
  ASSERT_STATUS_OK(session_options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
  std::vector<std::unique_ptr<IExecutionProvider>> eps;
  eps.push_back(std::move(ep));
  testing::internal::CaptureStderr();
  test.Run(session_options, OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &eps);
  const auto logs = testing::internal::GetCapturedStderr();
  EXPECT_NE(logs.find("SubgroupMatrixMatMulNBitsSplitK"), std::string::npos) << logs;
#endif
}

TEST(MatMulNBitsQLoRA, PrefillSubgroupMatrixKBlocking) {
#if defined(ORT_USE_EP_API_ADAPTERS)
  GTEST_SKIP() << "Hardware-specific dispatch checks require direct adapter capability inspection.";
#else
  ConfigOptions options;
  ASSERT_STATUS_OK(options.AddConfigEntry(webgpu::options::kEnableMatmulFp32Accumulation,
                                          webgpu::options::kEnableMatmulFp32Accumulation_OFF));
  auto initial_ep = WebGpuExecutionProviderWithOptions(options);
  ASSERT_NE(initial_ep, nullptr);
  const auto& gpu = webgpu::WebGpuContextFactory::GetContext(initial_ep->GetDeviceId());
  const auto& adapter = gpu.AdapterInfo();
  const auto& device_configs = gpu.SubgroupMatrixConfigs();
  constexpr auto kF16 = wgpu::SubgroupMatrixComponentType::F16;
  const uint32_t preferred_subgroup_size =
      adapter.vendor == std::string_view{"amd"} && adapter.backendType == wgpu::BackendType::D3D12 ? 64 : 32;
  const auto config = webgpu::detail::SelectSubgroupMatrixConfigFromAdapterConfigs(
      {device_configs.configs, device_configs.configCount},
      adapter.subgroupMinSize, adapter.subgroupMaxSize,
      gpu.DeviceHasFeature(wgpu::FeatureName::SubgroupSizeControl),
      {{kF16, kF16, 16, 16, 16, preferred_subgroup_size, true}, {kF16, kF16, 16, 16, 16, 32, true}});
  if (!gpu.DeviceHasFeature(wgpu::FeatureName::ChromiumExperimentalSubgroupMatrix) || !config.has_value()) {
    GTEST_SKIP() << "Requires a compatible FP16 16x16x16 subgroup-matrix configuration.";
  }
  // AMD D3D12 wave64 selects BM=256, BN=64. K=2080 forces BK=32, whose B tile
  // is smaller than the base staging required by qlora_add; the controls use BK=64.
  constexpr int64_t m = 512, n = 64;
  for (const int64_t k : {2048, 2080, 2112}) {
    SCOPED_TRACE(MakeString("K=", k, ", subgroup_size=", config->subgroupSize));
    std::vector<MLFloat16> x(m * k), expected(m * n);
    std::vector<uint8_t> bq(n * 32);
    for (int64_t col = 0; col < n; ++col) {
      std::fill_n(bq.begin() + col * 32, 32, static_cast<uint8_t>(128 + col % 5 - 2));
    }
    for (int64_t row = 0; row < m; ++row) {
      const float value = static_cast<float>(row % 9 - 4) / 8.0f;
      std::fill_n(x.begin() + row * k, k, MLFloat16(value));
      // Both base and down projections equal X * K / 128. The up projection
      // scales T by (col % 5 - 2), exercising positive, zero and negative deltas.
      for (int64_t col = 0; col < n; ++col) {
        expected[row * n + col] = MLFloat16(value * static_cast<float>(k) / 128.0f *
                                            static_cast<float>(1 + col % 5 - 2));
      }
    }
    OpTester test("MatMulNBitsQLoRA", 1, kMSDomain);
    test.AddAttribute<int64_t>("K", k);
    test.AddAttribute<int64_t>("N", n);
    test.AddAttribute<int64_t>("accuracy_level", 4);
    test.AddInput<MLFloat16>("X", {1, m, k}, x);
    test.AddInput<uint8_t>("W", {n, k / 32, 16}, std::vector<uint8_t>(n * k / 2, 0x99), true);
    test.AddInput<MLFloat16>("S", {n, k / 32}, std::vector<MLFloat16>(n * k / 32, MLFloat16(1.0f / 128)), true);
    test.AddInput<uint8_t>("AQ", {32, k / 32, 32}, std::vector<uint8_t>(32 * k, 129));
    test.AddInput<MLFloat16>("AS", {32, k / 32}, std::vector<MLFloat16>(k, MLFloat16(1.0f / 128)));
    test.AddInput<uint8_t>("BQ", {n, 1, 32}, bq);
    test.AddInput<MLFloat16>("BS", {n, 1}, std::vector<MLFloat16>(n, MLFloat16(1.0f / 32)));
    test.AddOutput<MLFloat16>("Y", {1, m, n}, expected);
    SessionOptions session_options;
    session_options.session_log_severity_level = static_cast<int>(logging::Severity::kINFO);
    ASSERT_STATUS_OK(session_options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
    std::vector<std::unique_ptr<IExecutionProvider>> eps;
    eps.push_back(WebGpuExecutionProviderWithOptions(options));
    testing::internal::CaptureStderr();
    test.Run(session_options, OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &eps);
    const auto logs = testing::internal::GetCapturedStderr();
    EXPECT_NE(logs.find("SubgroupMatrixMatMulNBitsQLoRAUp"), std::string::npos) << logs;
  }
#endif
}

void RunFp32Numerics(const ConfigOptions& provider_options = {}) {
  struct Shape {
    int64_t m, k, n, batch;
  };
  // Small-K decode, joint decode with a K tail, long reductions, and batched
  // generic/wide/DP4A prefill. Odd N covers scalar output tails.
  const Shape shapes[] = {
      {1, 64, 1, 1},
      {1, 2176, 127, 1},
      {1, 8192, 64, 1},
      {2, 2048, 129, 2},
      {37, 2176, 127, 2},
      {37, 2176, 64, 2},
      {65, 2048, 128, 1},  // Includes partial rows in the FP32 subgroup-matrix tile.
  };
  for (const auto& shape : shapes) {
    const auto [m, k, n, batch] = shape;
    SCOPED_TRACE(MakeString("M=", m, ", K=", k, ", N=", n, ", batch=", batch));
    std::vector<float> x(batch * m * k), as(k), bs(n), expected(batch * m * n);
    std::vector<uint8_t> aq(32 * k), bq(n * 32);
    for (int64_t row = 0; row < batch * m; ++row) {
      for (int64_t col = 0; col < k; ++col) {
        // Exactly representable by DP4A quantization, including zero rows.
        const int value = col % 128 == 0 ? 127 : static_cast<int>((row * 19 + col * 11) % 255) - 127;
        x[row * k + col] = row % 7 == 6 ? 0.0f : value / 128.0f;
      }
    }
    for (int64_t r = 0; r < 32; ++r) {
      for (int64_t col = 0; col < k; ++col)
        aq[r * k + col] = static_cast<uint8_t>(96 + (r * 17 + col * 13) % 65);
      for (int64_t block = 0; block < k / 32; ++block)
        as[r * (k / 32) + block] = 0.001234567f * (1 + (r + block) % 4);
    }
    for (int64_t col = 0; col < n; ++col) {
      bs[col] = 0.002345678f * (1 + col % 3);
      for (int64_t r = 0; r < 32; ++r)
        bq[col * 32 + r] = static_cast<uint8_t>(112 + (col * 7 + r * 3) % 33);
    }
    // Independent dense FP64 reference, rounding weights and intermediate T
    // to FP32. Non-half-representable scales detect accidental FP16 arithmetic.
    for (int64_t row = 0; row < batch * m; ++row) {
      double base = 0;
      for (int64_t col = 0; col < k; ++col) base += x[row * k + col] * 0.03125;
      std::vector<float> t(32);
      for (int64_t r = 0; r < 32; ++r) {
        double sum = 0;
        for (int64_t col = 0; col < k; ++col) {
          const float weight = (static_cast<int>(aq[r * k + col]) - 128) * as[r * (k / 32) + col / 32];
          sum += static_cast<double>(x[row * k + col]) * weight;
        }
        t[r] = static_cast<float>(sum);
      }
      for (int64_t col = 0; col < n; ++col) {
        double delta = 0;
        for (int64_t r = 0; r < 32; ++r) {
          const float weight = (static_cast<int>(bq[col * 32 + r]) - 128) * bs[col];
          delta += static_cast<double>(t[r]) * weight;
        }
        expected[row * n + col] = static_cast<float>(base) + static_cast<float>(delta);
      }
    }
    for (int64_t accuracy : {0, 4}) {
      SCOPED_TRACE(accuracy);
      OpTester test("MatMulNBitsQLoRA", 1, kMSDomain);
      test.AddAttribute<int64_t>("K", k);
      test.AddAttribute<int64_t>("N", n);
      test.AddAttribute<int64_t>("accuracy_level", accuracy);
      test.AddInput<float>("X", {batch, m, k}, x);
      test.AddInput<uint8_t>("W", {n, k / 32, 16}, std::vector<uint8_t>(n * k / 2, 0x99), true);
      test.AddInput<float>("S", {n, k / 32}, std::vector<float>(n * k / 32, 0.03125f), true);
      test.AddInput<uint8_t>("AQ", {32, k / 32, 32}, aq);
      test.AddInput<float>("AS", {32, k / 32}, as);
      test.AddInput<uint8_t>("BQ", {n, 1, 32}, bq);
      test.AddInput<float>("BS", {n, 1}, bs);
      test.AddOutput<float>("Y", {batch, m, n}, expected);
      test.SetOutputAbsErr("Y", 0.00001f);
      test.SetOutputRelErr("Y", 0.00001f);
      std::vector<std::unique_ptr<IExecutionProvider>> eps;
      eps.push_back(WebGpuExecutionProviderWithOptions(provider_options));
      test.Run(OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &eps);
    }
  }
}

TEST(MatMulNBitsQLoRA, Fp32Numerics) { RunFp32Numerics(); }

TEST(MatMulNBitsQLoRA, Fp32NumericsWithoutSubgroups) {
#if defined(ORT_USE_EP_API_ADAPTERS) || defined(__wasm__) || defined(USE_EXTERNAL_DAWN)
  GTEST_SKIP() << "Requires native Dawn to create a device without subgroups.";
#else
  // Keep the default context alive to initialize Dawn's proc table.
  auto initial_ep = DefaultWebGpuExecutionProvider();
  ASSERT_NE(initial_ep, nullptr);
  const auto instance_feature = wgpu::InstanceFeatureName::TimedWaitAny;
  wgpu::InstanceDescriptor instance_desc{};
  instance_desc.requiredFeatureCount = 1;
  instance_desc.requiredFeatures = &instance_feature;
  dawn::native::Instance instance{&instance_desc};
  wgpu::RequestAdapterOptions adapter_options{};
  adapter_options.backendType = static_cast<wgpu::BackendType>(webgpu::WebGpuContextConfig{}.backend_type);
  auto adapters = instance.EnumerateAdapters(&adapter_options);
  ASSERT_FALSE(adapters.empty());

  const auto device_feature = wgpu::FeatureName::ImplicitDeviceSynchronization;
  wgpu::DeviceDescriptor device_desc{};
  device_desc.requiredFeatureCount = 1;
  device_desc.requiredFeatures = &device_feature;
  auto device = wgpu::Device::Acquire(adapters.front().CreateDevice(&device_desc));
  ASSERT_NE(device, nullptr);
  ASSERT_FALSE(device.HasFeature(wgpu::FeatureName::Subgroups));

  ConfigOptions options;
  ASSERT_STATUS_OK(options.AddConfigEntry(webgpu::options::kDeviceId, "1"));
  ASSERT_STATUS_OK(options.AddConfigEntry(
      webgpu::options::kWebGpuInstance, std::to_string(reinterpret_cast<uintptr_t>(instance.Get())).c_str()));
  ASSERT_STATUS_OK(options.AddConfigEntry(
      webgpu::options::kWebGpuDevice, std::to_string(reinterpret_cast<uintptr_t>(device.Get())).c_str()));
  auto external_ep = WebGpuExecutionProviderWithOptions(options);
  ASSERT_NE(external_ep, nullptr);
  ASSERT_FALSE(webgpu::WebGpuContextFactory::GetContext(1).DeviceHasFeature(wgpu::FeatureName::Subgroups));
  // Exercise the joint decode workgroup-memory reduction, including K tails,
  // and the prefill fallback against the same dense FP64 reference.
  RunFp32Numerics(options);
#endif
}

void RunFp32DP4AQuantization(int64_t m, bool rank2 = false) {
  SCOPED_TRACE(MakeString("m=", m, " rank2=", rank2));
#if defined(ORT_USE_EP_API_ADAPTERS)
  GTEST_SKIP() << "Hardware-specific specialization checks require direct adapter capability inspection.";
#else
  auto initial_ep = DefaultWebGpuExecutionProvider();
  ASSERT_NE(initial_ep, nullptr);
  if (!contrib::webgpu::HasDP4ADeviceSupport(initial_ep->GetDeviceId())) {
    GTEST_SKIP() << "Requires DP4A device support.";
  }
#endif
  constexpr int64_t k = 2176, n = 64, batch = 3;
  const int64_t rows = batch * m;
  std::vector<float> x(rows * k), quantized_x(rows * k), as(k), expected(rows * n);
  std::vector<uint8_t> aq(32 * k), bq(n * 32, 128);
  for (int64_t row = 0; row < rows; ++row) {
    for (int64_t col = 0; col < k; ++col) {
      const float scale = 1.0f / static_cast<float>(1 << (8 + (row + col / 128) % 3));
      const int value = col % 128 == 0 ? 127 : static_cast<int>((row * 19 + col * 11) % 255) - 127;
      quantized_x[row * k + col] = row == 1 ? 0.0f : value * scale;
      // Stay inside the rounding interval of the known quantization grid.
      const float offset = value == 127 || value == -127 ? 0.0f : 0.2f;
      x[row * k + col] = row == 1 ? 0.0f : (value + offset) * scale;
    }
  }
  for (int64_t r = 0; r < 32; ++r) {
    for (int64_t col = 0; col < k; ++col)
      aq[r * k + col] = static_cast<uint8_t>((r * 17 + col * 13) % 256);
    for (int64_t block = 0; block < k / 32; ++block)
      as[r * (k / 32) + block] = (1 + (r + block) % 4) / 2048.0f;
  }
  for (int64_t col = 0; col < n; ++col) bq[col * 32 + col % 32] = 129;
  // An identity up projection exposes every T value. The reference uses
  // dense FP64 products on the known grid, including a zero row and a K tail.
  for (int64_t row = 0; row < rows; ++row) {
    double base = 0;
    for (int64_t col = 0; col < k; ++col) base += quantized_x[row * k + col] * 0.03125;
    for (int64_t r = 0; r < 32; ++r) {
      double sum = 0;
      for (int64_t col = 0; col < k; ++col)
        sum += static_cast<double>(quantized_x[row * k + col]) *
               (static_cast<int>(aq[r * k + col]) - 128) * as[r * (k / 32) + col / 32];
      expected[row * n + r] = expected[row * n + r + 32] = static_cast<float>(base) + static_cast<float>(sum);
    }
  }
  OpTester test("MatMulNBitsQLoRA", 1, kMSDomain);
  test.AddAttribute<int64_t>("K", k);
  test.AddAttribute<int64_t>("N", n);
  test.AddAttribute<int64_t>("accuracy_level", 4);
  const auto x_dims = rank2 ? std::vector<int64_t>{rows, k} : std::vector<int64_t>{batch, m, k};
  const auto y_dims = rank2 ? std::vector<int64_t>{rows, n} : std::vector<int64_t>{batch, m, n};
  test.AddInput<float>("X", x_dims, x);
  test.AddInput<uint8_t>("W", {n, k / 32, 16}, std::vector<uint8_t>(n * k / 2, 0x99), true);
  test.AddInput<float>("S", {n, k / 32}, std::vector<float>(n * k / 32, 0.03125f), true);
  test.AddInput<uint8_t>("AQ", {32, k / 32, 32}, aq);
  test.AddInput<float>("AS", {32, k / 32}, as);
  test.AddInput<uint8_t>("BQ", {n, 1, 32}, bq);
  test.AddInput<float>("BS", {n, 1}, std::vector<float>(n, 1.0f));
  test.AddOutput<float>("Y", y_dims, expected);
  test.SetOutputAbsErr("Y", 0.00001f);
  test.SetOutputRelErr("Y", 0.00001f);
  std::vector<std::unique_ptr<IExecutionProvider>> eps;
  eps.push_back(DefaultWebGpuExecutionProvider());
  test.Run(OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &eps);
}

TEST(MatMulNBitsQLoRA, DecodeJointDP4AQuantization) { RunFp32DP4AQuantization(1); }

TEST(MatMulNBitsQLoRA, SmallMPrefillDP4AQuantization) {
  RunFp32DP4AQuantization(2);
  RunFp32DP4AQuantization(4);
}

// The tiled DP4A up projection reshapes its other operands to a fixed rank,
// so both X ranks must share one shader for the same cache key.
TEST(MatMulNBitsQLoRA, TiledDP4APrefillRank2And3) {
  RunFp32DP4AQuantization(4);
  RunFp32DP4AQuantization(4, true);
}

TEST(MatMulNBitsQLoRA, NarrowKParallelReduction) {
#if defined(ORT_USE_EP_API_ADAPTERS)
  GTEST_SKIP() << "Hardware-specific specialization checks require direct adapter capability inspection.";
#else
  auto initial_ep = DefaultWebGpuExecutionProvider();
  ASSERT_NE(initial_ep, nullptr);
  if (!contrib::webgpu::HasDP4ADeviceSupport(initial_ep->GetDeviceId())) {
    GTEST_SKIP() << "Requires a device that selects DP4A for the rank-32 down projection.";
  }
#endif
  struct Shape {
    int64_t m;
    int64_t k;
    int64_t batch;
  };
  // Cover both sides of the K-parallel threshold and a batched K/M tail.
  for (const auto shape : {Shape{4, 1920, 1}, Shape{4, 2048, 1}, Shape{37, 2176, 2}}) {
    const auto [m, k, batch] = shape;
    SCOPED_TRACE(MakeString("M=", m, ", K=", k, ", batch=", batch));
    constexpr int64_t n = 64;
    std::vector<MLFloat16> x(batch * m * k);
    std::vector<uint8_t> aq(32 * k);
    std::vector<MLFloat16> as(k);
    std::vector<uint8_t> bq(n * 32, 128);
    std::vector<MLFloat16> bs(n, MLFloat16(1.0f));
    std::vector<MLFloat16> expected(batch * m * n);
    for (int64_t row = 0; row < batch * m; ++row) {
      for (int64_t col = 0; col < k; ++col) {
        // The maximum in every 128-element block is 127 * scale, so DP4A's
        // input quantization preserves these signed integer values exactly.
        const float scale = 1.0f / static_cast<float>(1 << (7 + (row + col / 128) % 4));
        const int value = col % 128 == 0 ? 127 : static_cast<int>((row * 19 + col * 11) % 255) - 127;
        x[row * k + col] = MLFloat16(row % 7 == 0 ? 0.0f : value * scale);
      }
    }
    for (int64_t r = 0; r < 32; ++r) {
      for (int64_t col = 0; col < k; ++col) {
        aq[r * k + col] = static_cast<uint8_t>((r * 17 + col * 13) % 256);
      }
      for (int64_t block = 0; block < k / 32; ++block) {
        as[r * (k / 32) + block] = MLFloat16(1.0f / static_cast<float>(1 << (8 + (r + block) % 4)));
      }
    }
    // A zero base and an identity up projection expose every element of T.
    // Compute the reference as a dense dequantized dot product in double.
    for (int64_t col = 0; col < n; ++col) {
      bq[col * 32 + col % 32] = 129;
    }
    for (int64_t row = 0; row < batch * m; ++row) {
      for (int64_t r = 0; r < 32; ++r) {
        double sum = 0;
        for (int64_t col = 0; col < k; ++col) {
          sum += static_cast<double>(x[row * k + col].ToFloat()) *
                 (static_cast<int>(aq[r * k + col]) - 128) * as[r * (k / 32) + col / 32].ToFloat();
        }
        expected[row * n + r] = expected[row * n + r + 32] = MLFloat16(static_cast<float>(sum));
      }
    }
    OpTester test("MatMulNBitsQLoRA", 1, kMSDomain);
    test.AddAttribute<int64_t>("K", k);
    test.AddAttribute<int64_t>("N", n);
    test.AddAttribute<int64_t>("accuracy_level", 4);
    test.AddInput<MLFloat16>("X", {batch, m, k}, x);
    test.AddInput<uint8_t>("W", {n, k / 32, 16}, std::vector<uint8_t>(n * k / 2, 0x88), true);
    test.AddInput<MLFloat16>("S", {n, k / 32}, std::vector<MLFloat16>(n * k / 32, MLFloat16(1.0f)), true);
    test.AddInput<uint8_t>("AQ", {32, k / 32, 32}, aq);
    test.AddInput<MLFloat16>("AS", {32, k / 32}, as);
    test.AddInput<uint8_t>("BQ", {n, 1, 32}, bq);
    test.AddInput<MLFloat16>("BS", {n, 1}, bs);
    test.AddOutput<MLFloat16>("Y", {batch, m, n}, expected);
    test.SetOutputAbsErr("Y", 0.002f);
    test.SetOutputRelErr("Y", 0.001f);
    ConfigOptions options;
    // Short-K fallbacks do not force FP32 accumulation like the narrow DP4A
    // kernel. Enable it explicitly for this tight dense-reference comparison.
    if (k < 2048) {
      ASSERT_STATUS_OK(options.AddConfigEntry(webgpu::options::kEnableMatmulFp32Accumulation,
                                              webgpu::options::kEnableMatmulFp32Accumulation_ON));
    }
    std::vector<std::unique_ptr<IExecutionProvider>> eps;
    eps.push_back(WebGpuExecutionProviderWithOptions(options));
    test.Run(OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &eps);
  }
}

#if !defined(ORT_USE_EP_API_ADAPTERS)
bool HasAdrenoWave128DP4A(int device_id) {
  const auto& gpu = webgpu::WebGpuContextFactory::GetContext(device_id);
  const auto& adapter = gpu.AdapterInfo();
  return adapter.vendor == std::string_view{"qualcomm"} &&
         gpu.DeviceHasFeature(wgpu::FeatureName::SubgroupSizeControl) &&
         adapter.subgroupMinSize <= 128 && adapter.subgroupMaxSize >= 128 &&
         contrib::webgpu::HasDP4ADeviceSupport(device_id);
}

void RunAdrenoQLoRAWithDispatchCheck(OpTester& test, std::unique_ptr<IExecutionProvider> ep,
                                     std::string_view program) {
  ASSERT_NE(ep, nullptr);
  struct DispatchLog {
    std::mutex mutex;
    std::vector<std::string> programs;
  } log;
  SessionOptions session_options;
  session_options.session_log_severity_level = static_cast<int>(logging::Severity::kINFO);
  session_options.user_logging_param = &log;
  session_options.user_logging_function = [](void* param, OrtLoggingLevel, const char*, const char*, const char*,
                                             const char* message) {
    constexpr std::string_view prefix = "Starting program \"";
    if (message != nullptr && std::string_view{message}.starts_with(prefix)) {
      const auto key = std::string_view{message}.substr(prefix.size());
      auto& log = *static_cast<DispatchLog*>(param);
      std::lock_guard lock(log.mutex);
      log.programs.emplace_back(key.substr(0, key.find_first_of("[:\"")));
    }
  };
  ASSERT_STATUS_OK(session_options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
  std::vector<std::unique_ptr<IExecutionProvider>> eps;
  eps.push_back(std::move(ep));
  test.Run(session_options, OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &eps);
  if (!testing::Test::IsSkipped()) {
    EXPECT_NE(std::find(log.programs.begin(), log.programs.end(), program), log.programs.end())
        << testing::PrintToString(log.programs);
  }
}
#endif

template <typename T, bool segmented = false>
void RunAdrenoTiledPrefillUpProjection(bool enable_fp32_accumulation) {
#if defined(ORT_USE_EP_API_ADAPTERS)
  ORT_UNUSED_PARAMETER(enable_fp32_accumulation);
  GTEST_SKIP() << "Requires direct adapter capability inspection.";
#else
  constexpr uint64_t binding_size = 256 * 1024;
  constexpr uint32_t binding_count = 12;
  ConfigOptions options;
  ASSERT_STATUS_OK(options.AddConfigEntry(webgpu::options::kEnableMatmulFp32Accumulation,
                                          enable_fp32_accumulation
                                              ? webgpu::options::kEnableMatmulFp32Accumulation_ON
                                              : webgpu::options::kEnableMatmulFp32Accumulation_OFF));
  if constexpr (segmented) {
    auto ep = DefaultWebGpuExecutionProvider();
    ASSERT_NE(ep, nullptr);
    if (!HasAdrenoWave128DP4A(ep->GetDeviceId()) ||
        webgpu::WebGpuContextFactory::GetContext(ep->GetDeviceId()).DeviceLimits().maxStorageBuffersPerShaderStage <
            binding_count) {
      GTEST_SKIP() << "Requires Qualcomm wave128 DP4A and at least 12 storage bindings.";
    }
    ASSERT_STATUS_OK(options.AddConfigEntry(webgpu::options::kMaxStorageBuffersPerShaderStage,
                                            std::to_string(binding_count).c_str()));
  }
  auto ep = segmented
                ? WebGpuExecutionProviderWithTestOptions(options, {.max_storage_buffer_binding_size = binding_size})
                : WebGpuExecutionProviderWithOptions(options);
  ASSERT_NE(ep, nullptr);
  if constexpr (segmented) {
    const auto& limits = webgpu::WebGpuContextFactory::GetContext(ep->GetDeviceId()).DeviceLimits();
    ASSERT_EQ(limits.maxStorageBufferBindingSize, binding_size);
    ASSERT_EQ(limits.maxStorageBuffersPerShaderStage, binding_count);
  }
  if (!HasAdrenoWave128DP4A(ep->GetDeviceId())) {
    GTEST_SKIP() << "Requires the Qualcomm wave128 DP4A prefill path.";
  }

  // The segmented FP16 result takes five bindings at 256 KiB per segment.
  // Binding it twice would need 13 bindings including the three adapter inputs.
  constexpr int64_t m = segmented ? 1024 : 129;
  constexpr int64_t n = segmented ? 624 : 48;
  constexpr int64_t k = segmented ? 128 : 2048;
  constexpr int64_t rank = 32, blocks = k / 32;
  std::vector<T> x(m * k, T(0.0f)), base_scales(n * blocks), up_scales(n), expected(m * n);
  std::vector<uint8_t> down_weights(rank * k), up_weights(n * rank);
  constexpr float down_scale = 1.0f / 64.0f;
  for (int64_t row = 0; row < m; ++row) {
    for (int64_t block = 0; block < k / 128; ++block) {
      // One nonzero per quantization block keeps the input on the DP4A grid.
      const int64_t col = block * 128 + (row * 13 + block * 7) % 128;
      const float magnitude = row % 2 == 0 ? 0.25f : 0.125f;
      x[row * k + col] = T((row + block) % 5 == 0 ? -magnitude : magnitude);
    }
  }
  for (int64_t r = 0; r < rank; ++r) {
    for (int64_t col = 0; col < k; ++col) {
      down_weights[r * k + col] = static_cast<uint8_t>(113 + (r * 17 + col * 13) % 31);
    }
  }
  for (int64_t col = 0; col < n; ++col) {
    std::fill_n(base_scales.begin() + col * blocks, blocks, T((1 + col % 7) / 64.0f));
    up_scales[col] = T((1 + col % 4) / 64.0f);
    for (int64_t r = 0; r < rank; ++r) {
      up_weights[col * rank + r] = static_cast<uint8_t>(113 + (col * 17 + r * (7 + col % 5)) % 31);
    }
  }

  // Dense CPU dot products with the storage-type rounding of the split projections.
  for (int64_t row = 0; row < m; ++row) {
    double input_sum = 0.0;
    for (int64_t col = 0; col < k; ++col) {
      input_sum += static_cast<double>(x[row * k + col]);
    }
    T down[rank];
    for (int64_t r = 0; r < rank; ++r) {
      double sum = 0.0;
      for (int64_t col = 0; col < k; ++col) {
        sum += static_cast<double>(x[row * k + col]) *
               (static_cast<int>(down_weights[r * k + col]) - 128) * down_scale;
      }
      down[r] = T(static_cast<float>(sum));
    }
    for (int64_t col = 0; col < n; ++col) {
      const T base = T(static_cast<float>(input_sum * static_cast<float>(base_scales[col * blocks])));
      double sum = 0.0;
      for (int64_t r = 0; r < rank; ++r) {
        const int weight = static_cast<int>(up_weights[col * rank + r]) - 128;
        sum += static_cast<double>(down[r]) * weight * static_cast<float>(up_scales[col]);
      }
      const T delta = T(static_cast<float>(sum));
      expected[row * n + col] = T(static_cast<float>(base) + static_cast<float>(delta));
    }
  }

  OpTester test("MatMulNBitsQLoRA", 1, kMSDomain);
  test.AddAttribute<int64_t>("K", k);
  test.AddAttribute<int64_t>("N", n);
  test.AddAttribute<int64_t>("accuracy_level", 4);
  test.AddInput<T>("X", {m, k}, x);
  test.AddInput<uint8_t>("W", {n, blocks, 16}, std::vector<uint8_t>(n * blocks * 16, 0x99), true);
  test.AddInput<T>("S", {n, blocks}, base_scales, true);
  test.AddInput<uint8_t>("AQ", {rank, blocks, 32}, down_weights);
  test.AddInput<T>("AS", {rank, blocks}, std::vector<T>(rank * blocks, T(down_scale)));
  test.AddInput<uint8_t>("BQ", {n, 1, rank}, up_weights);
  test.AddInput<T>("BS", {n, 1}, up_scales);
  test.AddOutput<T>("Y", {m, n}, expected);
  // The dense reference rounds at storage boundaries. Allow FP16 rounding
  // within the up reduction as well when FP32 accumulation is disabled.
  const float abs_error = std::is_same_v<T, MLFloat16> ? (enable_fp32_accumulation ? 0.0005f : 0.001f) : 0.00001f;
  test.SetOutputAbsErr("Y", abs_error);
  test.SetOutputRelErr("Y", std::is_same_v<T, MLFloat16> ? 0.001f : 0.00001f);
  RunAdrenoQLoRAWithDispatchCheck(test, std::move(ep), "QLoRAOutputTiled");
#endif
}

TEST(MatMulNBitsQLoRA, AdrenoTiledPrefillUpProjectionFp16) {
  RunAdrenoTiledPrefillUpProjection<MLFloat16>(/*enable_fp32_accumulation=*/false);
}

TEST(MatMulNBitsQLoRA, AdrenoTiledPrefillUpProjectionFp16Fp32Accumulation) {
  RunAdrenoTiledPrefillUpProjection<MLFloat16>(/*enable_fp32_accumulation=*/true);
}

TEST(MatMulNBitsQLoRA, AdrenoTiledPrefillUpProjectionFp32) {
  RunAdrenoTiledPrefillUpProjection<float>(/*enable_fp32_accumulation=*/true);
}

TEST(MatMulNBitsQLoRA, AdrenoTiledPrefillUpProjectionSegmented) {
  RunAdrenoTiledPrefillUpProjection<MLFloat16, /*segmented=*/true>(/*enable_fp32_accumulation=*/true);
}

TEST(MatMulNBitsQLoRA, AdrenoNarrowPrefillFp16UpCancellation) {
#if defined(ORT_USE_EP_API_ADAPTERS)
  GTEST_SKIP() << "Requires direct adapter capability inspection.";
#else
  ConfigOptions options;
  ASSERT_STATUS_OK(options.AddConfigEntry(webgpu::options::kEnableMatmulFp32Accumulation,
                                          webgpu::options::kEnableMatmulFp32Accumulation_OFF));
  auto ep = WebGpuExecutionProviderWithOptions(options);
  ASSERT_NE(ep, nullptr);
  if (!HasAdrenoWave128DP4A(ep->GetDeviceId())) {
    GTEST_SKIP() << "Requires the Qualcomm wave128 DP4A prefill path.";
  }

  constexpr int64_t m = 128, n = 16, k = 2048, rank = 32;
  std::vector<uint8_t> bq(n * rank, 1);
  for (int64_t col = 0; col < n; ++col) {
    std::fill_n(bq.begin() + col * rank, rank / 2, uint8_t{255});
  }

  // The dense CPU reference gives a base of 1 and T of 4 for each rank.
  // The two halves of the up projection cancel in FP32, but either overflows FP16.
  constexpr float base = k * 0.125f / 256.0f;
  OpTester test("MatMulNBitsQLoRA", 1, kMSDomain);
  test.AddAttribute<int64_t>("K", k);
  test.AddAttribute<int64_t>("N", n);
  test.AddAttribute<int64_t>("accuracy_level", 4);
  test.AddInput<MLFloat16>("X", {m, k}, std::vector<MLFloat16>(m * k, MLFloat16(0.125f)));
  test.AddInput<uint8_t>("W", {n, k / 32, 16}, std::vector<uint8_t>(n * k / 2, 0x99), true);
  test.AddInput<MLFloat16>("S", {n, k / 32}, std::vector<MLFloat16>(n * k / 32, MLFloat16(1.0f / 256)), true);
  test.AddInput<uint8_t>("AQ", {rank, k / 32, 32}, std::vector<uint8_t>(rank * k, 129));
  test.AddInput<MLFloat16>("AS", {rank, k / 32}, std::vector<MLFloat16>(rank * k / 32, MLFloat16(1.0f / 64)));
  test.AddInput<uint8_t>("BQ", {n, 1, rank}, bq);
  test.AddInput<MLFloat16>("BS", {n, 1}, std::vector<MLFloat16>(n, MLFloat16(256.0f)));
  test.AddOutput<MLFloat16>("Y", {m, n}, std::vector<MLFloat16>(m * n, MLFloat16(base)));

  RunAdrenoQLoRAWithDispatchCheck(test, std::move(ep), "DP4AMatMulNBitsQLoRAUpKParallel");
#endif
}

TEST(MatMulNBitsQLoRA, DecodeSubgroupReduction) {
#if defined(ORT_USE_EP_API_ADAPTERS)
  GTEST_SKIP() << "Hardware-specific specialization checks require direct adapter capability inspection.";
#else
  auto initial_ep = DefaultWebGpuExecutionProvider();
  ASSERT_NE(initial_ep, nullptr);
  auto& gpu = webgpu::WebGpuContextFactory::GetContext(initial_ep->GetDeviceId());
  const auto& adapter = gpu.AdapterInfo();
  const bool subgroup_32 = (adapter.subgroupMinSize == 32 && adapter.subgroupMaxSize == 32) ||
                           (gpu.DeviceHasFeature(wgpu::FeatureName::SubgroupSizeControl) &&
                            adapter.subgroupMinSize <= 32 && adapter.subgroupMaxSize >= 32);
  if (!gpu.DeviceHasFeature(wgpu::FeatureName::Subgroups) || !subgroup_32) {
    GTEST_SKIP() << "The decode specialization requires fixed or selectable 32-lane subgroups.";
  }
#endif
  for (bool acc_f32 : {false, true}) {
    for (const auto& [k, n] : {std::pair<int64_t, int64_t>{2176, 127}, {8192, 64}}) {
      SCOPED_TRACE(MakeString("K=", k, ", N=", n, ", acc_f32=", acc_f32));
      std::vector<MLFloat16> x(k);
      std::vector<uint8_t> aq(32 * k);
      std::vector<MLFloat16> as(k);
      std::vector<uint8_t> bq(n * 32, 128);
      std::vector<MLFloat16> expected(n);
      double base = 0;
      for (int64_t col = 0; col < k; ++col) {
        x[col] = MLFloat16((static_cast<int>(col % 17) - 8) / 64.0f);
        base += x[col].ToFloat() * 0.03125;
      }
      std::vector<MLFloat16> t(32);
      for (int64_t rank = 0; rank < 32; ++rank) {
        for (int64_t block = 0; block < k / 32; ++block) {
          as[rank * (k / 32) + block] = MLFloat16(0.001f * (1 + (rank + block) % 4));
        }
        double sum = 0;
        for (int64_t col = 0; col < k; ++col) {
          const int q = rank == 0 ? 0 : static_cast<int>((rank * 19 + col * 13) % 65) - 32;
          aq[rank * k + col] = static_cast<uint8_t>(q + 128);
          const auto weight = MLFloat16(q * as[rank * (k / 32) + col / 32].ToFloat());
          sum += static_cast<double>(x[col].ToFloat()) * weight.ToFloat();
        }
        t[rank] = MLFloat16(static_cast<float>(sum));
      }
      // Identity rows expose all 32 T values; the nonzero base also exercises
      // ordinary workgroups in the same dispatch and partial output tiles.
      const auto rounded_base = MLFloat16(static_cast<float>(base));
      for (int64_t col = 0; col < n; ++col) {
        bq[col * 32 + col % 32] = 129;
        expected[col] = MLFloat16(rounded_base.ToFloat() + t[col % 32].ToFloat());
      }
      OpTester test("MatMulNBitsQLoRA", 1, kMSDomain);
      test.AddAttribute<int64_t>("K", k);
      test.AddAttribute<int64_t>("N", n);
      test.AddInput<MLFloat16>("X", {1, 1, k}, x);
      test.AddInput<uint8_t>("W", {n, k / 32, 16}, std::vector<uint8_t>(n * k / 2, 0x99), true);
      test.AddInput<MLFloat16>("S", {n, k / 32}, std::vector<MLFloat16>(n * k / 32, MLFloat16(0.03125f)), true);
      test.AddInput<uint8_t>("AQ", {32, k / 32, 32}, aq);
      test.AddInput<MLFloat16>("AS", {32, k / 32}, as);
      test.AddInput<uint8_t>("BQ", {n, 1, 32}, bq);
      test.AddInput<MLFloat16>("BS", {n, 1}, std::vector<MLFloat16>(n, MLFloat16(1.0f)));
      test.AddOutput<MLFloat16>("Y", {1, 1, n}, expected);
      // The long-K half-precision lane accumulation can drift before the
      // FP32 subgroup reduction (up to 0.00238 on RTX 4070 at K=8192).
      // Keep the tighter bound for shorter reductions and FP32 accumulation.
      test.SetOutputAbsErr("Y", !acc_f32 && k == 8192 ? 0.003f : 0.002f);
      test.SetOutputRelErr("Y", 0.001f);
      ConfigOptions options;
      if (acc_f32) {
        ASSERT_STATUS_OK(options.AddConfigEntry(webgpu::options::kEnableMatmulFp32Accumulation,
                                                webgpu::options::kEnableMatmulFp32Accumulation_ON));
      }
      std::vector<std::unique_ptr<IExecutionProvider>> eps;
      eps.push_back(WebGpuExecutionProviderWithOptions(options));
      test.Run(OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &eps);
    }
  }
}

#endif
}  // namespace onnxruntime::test
