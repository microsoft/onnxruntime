// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#if !defined(ORT_MINIMAL_BUILD) && !defined(DISABLE_CONTRIB_OPS)

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "core/common/inlined_containers.h"
#include "core/common/logging/logging.h"
#include "core/common/span_utils.h"
#include "core/providers/webgpu/math/subgroup_matrix_config.h"
#include "core/providers/webgpu/webgpu_context.h"
#include "core/providers/webgpu/webgpu_provider_factory_creator.h"
#include "core/providers/webgpu/program_manager.h"
#include "core/providers/webgpu/webgpu_provider_options.h"
#include "core/session/onnxruntime_session_options_config_keys.h"
#include "test/common/tensor_op_test_utils.h"
#include "test/providers/provider_test_utils.h"
#include "test/providers/webgpu/flash_attention_test_utils.h"
#include "test/util/include/default_providers.h"

namespace onnxruntime {
namespace test {
namespace {

std::string GetCapturedDispatchLogs() {
  auto logs = testing::internal::GetCapturedStderr();
  // Preserve shader records for ORT_UNIT_TEST_MAIN_LOG_LEVEL=0 even when dispatch checks pass.
  if (logging::LoggingManager::DefaultLogger().GetSeverity() == logging::Severity::kVERBOSE) {
    std::cerr << logs;
  }
  return logs;
}

// exact_activations: A is q * 2^-e per row, |q| <= 127. Each 128-value block holds +-127, or only 0 and +-64
// in every third block, so int8 quantization per 128 values is lossless while block scales differ.
// Weights and zero points span their range; scales repeat every 13 columns.
template <typename T = MLFloat16>
void RunMatMulNBitsTileTest(int64_t bits, int64_t M, int64_t N, int64_t K,
                            bool has_zero_points, bool has_bias, int64_t batch_count = 1,
                            int64_t block_size = 32, int64_t accuracy_level = 4, bool exact_activations = false,
                            std::optional<bool> expect_small_m = std::nullopt, bool flat_scales = false) {
  SCOPED_TRACE(testing::Message() << "bits=" << bits << ", M=" << M << ", N=" << N << ", K=" << K
                                  << ", block_size=" << block_size << ", zero_points=" << has_zero_points
                                  << ", bias=" << has_bias);

  auto provider = DefaultWebGpuExecutionProvider();
  ASSERT_NE(provider, nullptr);

  const int64_t blocks = (K + block_size - 1) / block_size;
  const int64_t values_per_byte = 8 / bits;
  const int64_t blob_size = block_size / values_per_byte;
  const int64_t zero_point_bytes = (blocks + values_per_byte - 1) / values_per_byte;
  const int32_t default_zero_point = 1 << (bits - 1);

  RandomValueGenerator random{1234};
  const auto to_tensor_values = [](const auto& values) {
    if constexpr (std::is_same_v<T, MLFloat16>) {
      return FloatsToMLFloat16s(values);
    } else {
      return values;
    }
  };
  const auto to_float = [](T value) {
    if constexpr (std::is_same_v<T, MLFloat16>) {
      return value.ToFloat();
    } else {
      return value;
    }
  };
  std::vector<float> a_values;
  if (exact_activations) {
    const auto q = random.Uniform<int32_t>(AsSpan({batch_count * M, K}), -127, 128);
    a_values.resize(q.size());
    for (int64_t m = 0; m < batch_count * M; ++m) {
      const float step = std::ldexp(1.0f, -6 - static_cast<int>(m % 4));
      for (int64_t k = 0; k < K; ++k) {
        const int64_t block = k / 128;
        const int32_t block_max = (m + block) % 3 == 2 ? 64 : 127;
        int32_t value = q[m * K + k];
        if (k % 128 == 0) {
          value = (m + block) % 2 == 0 ? block_max : -block_max;
        } else if (block_max != 127) {
          value = value > 42 ? block_max : (value < -42 ? -block_max : 0);
        }
        a_values[m * K + k] = static_cast<float>(value) * step;
      }
    }
  } else {
    a_values = random.Gaussian<float>(AsSpan({batch_count * M, K}), 0.0f, 0.25f);
  }
  const auto a = to_tensor_values(a_values);
  const auto weights = random.Uniform<int32_t>(AsSpan({N, K}), 0, (1 << bits) - (exact_activations ? 0 : 1));
  const auto bias = to_tensor_values(random.Uniform<float>(AsSpan({N}), -0.5f, 0.5f));
  InlinedVector<uint8_t> packed_weights(N * blocks * blob_size, 0);
  InlinedVector<uint8_t> packed_zero_points(N * zero_point_bytes, 0);
  InlinedVector<T> scales(N * blocks);
  InlinedVector<float> dequantized_weights(N * K);

  // Construct the quantized inputs locally; the reference uses the unpacked values
  // so packing/layout errors are not shared between the kernel and the reference.
  for (int64_t n = 0; n < N; ++n) {
    for (int64_t block = 0; block < blocks; ++block) {
      const int64_t scale_index = n * blocks + block;
      // Scale divisor keeps dequantized weights small enough for the fp16 tolerance below.
      const float scale_divisor = bits == 2 ? 8.0f : (bits == 4 ? 128.0f : 2048.0f);
      scales[scale_index] = T(exact_activations ? static_cast<float>(1 + scale_index % 13) / (4.0f * scale_divisor)
                                                : static_cast<float>(1 + scale_index % 4) / scale_divisor);
      int32_t zero_point = default_zero_point;
      if (has_zero_points && !exact_activations) {
        zero_point = bits == 2 ? static_cast<int32_t>(scale_index % 4)
                               : default_zero_point + static_cast<int32_t>(scale_index % 5) - 2;
      } else if (has_zero_points) {
        const int32_t levels = 1 << bits;
        zero_point = scale_index % 4 == 1 ? levels - 1 : static_cast<int32_t>(scale_index * 37 % levels);
      }
      packed_zero_points[n * zero_point_bytes + block / values_per_byte] |=
          static_cast<uint8_t>(zero_point << ((block % values_per_byte) * bits));
      for (int64_t k = block * block_size; k < std::min(K, (block + 1) * block_size); ++k) {
        const int64_t index = n * K + k;
        const int64_t packed_index = (n * blocks + block) * blob_size + (k % block_size) / values_per_byte;
        packed_weights[packed_index] |=
            static_cast<uint8_t>(weights[index] << ((k % values_per_byte) * bits));
        dequantized_weights[index] = static_cast<float>(weights[index] - zero_point) * to_float(scales[scale_index]);
      }
    }
    // Nonzero padding must not contribute to the logical K-element dot product.
    for (int64_t k = K; k < blocks * block_size; ++k) {
      packed_weights[n * blocks * blob_size + k / values_per_byte] |=
          static_cast<uint8_t>(((1 << bits) - 1) << ((k % values_per_byte) * bits));
    }
  }

  InlinedVector<T> expected(batch_count * M * N);
  for (int64_t m = 0; m < batch_count * M; ++m) {
    for (int64_t n = 0; n < N; ++n) {
      float sum = 0.0f;
      for (int64_t k = 0; k < K; ++k) {
        sum += to_float(a[m * K + k]) * dequantized_weights[n * K + k];
      }
      expected[m * N + n] = T(sum + (has_bias ? to_float(bias[n]) : 0.0f));
    }
  }

  OpTester test("MatMulNBits", 1, kMSDomain);
  test.AddAttribute<int64_t>("K", K);
  test.AddAttribute<int64_t>("N", N);
  test.AddAttribute<int64_t>("bits", bits);
  test.AddAttribute<int64_t>("block_size", block_size);
  test.AddAttribute<int64_t>("accuracy_level", accuracy_level);
  const TensorShapeVector a_shape = batch_count == 1 ? TensorShapeVector{M, K}
                                                     : TensorShapeVector{batch_count, M, K};
  const TensorShapeVector y_shape = batch_count == 1 ? TensorShapeVector{M, N}
                                                     : TensorShapeVector{batch_count, M, N};
  test.AddInput<T>("A", a_shape, a);
  test.AddInput<uint8_t>("B", {N, blocks, blob_size}, packed_weights.data(), packed_weights.size(), true);
  const TensorShapeVector scales_shape = flat_scales ? TensorShapeVector{N * blocks} : TensorShapeVector{N, blocks};
  test.AddInput<T>("scales", scales_shape, scales.data(), scales.size(), true);
  if (has_zero_points) {
    test.AddInput<uint8_t>("zero_points", {N, zero_point_bytes}, packed_zero_points.data(), packed_zero_points.size(), true);
  } else {
    test.AddOptionalInputEdge<uint8_t>();
  }
  test.AddOptionalInputEdge<int32_t>();  // g_idx
  if (has_bias) {
    test.AddInput<T>("bias", {N}, bias, true);
  }
  test.AddOutput<T>("Y", y_shape, expected.data(), expected.size());
  if constexpr (std::is_same_v<T, float>) {
    // fp32 accumulation order differs from the reference sum; allow a little slack.
    test.SetOutputAbsErr("Y", 0.0001f);
    test.SetOutputRelErr("Y", 0.0001f);
  } else {
    // 2-bit uses larger scales (1/8) with a tighter absolute tolerance than 4/8-bit.
    test.SetOutputAbsErr("Y", bits == 2 ? 0.01f : 0.1f);
    test.SetOutputRelErr("Y", 0.02f);
  }

  SessionOptions options;
  ASSERT_STATUS_OK(options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
  // The profile shows which program ran since every route matches the reference.
  std::optional<FlashAttentionProgramTrace> trace;
  if (expect_small_m.has_value()) {
    trace.emplace(*provider);
  }
  test.Config(options).Config(trace ? trace->Options() : nullptr).ConfigEp(std::move(provider)).RunWithConfig();
  if (testing::Test::IsSkipped()) {
    return;
  }
  if (trace) {
    if (*expect_small_m) {
      trace->Check({"MatMulNBitsSmallM"});
    } else {
      trace->Check({}, "MatMulNBitsSmallM");
    }
  }
}

void RunMatMulNBitsTileTests(int64_t bits) {
  for (bool has_zero_points : {false, true}) {
    for (bool has_bias : {false, true}) {
      // AMD D3D12 wave64: small-M/BK=64, four-wave/BK=128 with an M tail,
      // and two-wave/BK=64. Other adapters validate their selected WebGPU path.
      // N=128 checks valid output from both column subgroups of the wide tile.
      RunMatMulNBitsTileTest(bits, 32, 128, 64, has_zero_points, has_bias);
      RunMatMulNBitsTileTest(bits, 400, 64, 128, has_zero_points, has_bias);
      RunMatMulNBitsTileTest(bits, 640, 64, 128, has_zero_points, has_bias);

      // N=64 needs only one column wave; N=192 retains the wide tile's partial N edge.
      RunMatMulNBitsTileTest(bits, 32, 64, 64, has_zero_points, has_bias);
      RunMatMulNBitsTileTest(bits, 32, 192, 64, has_zero_points, has_bias);

      // Initial BK=128 does not divide K: reduce it to 64 for K=192 and
      // to 32 for K=96 so no iteration reads beyond the prepacked K dimension.
      RunMatMulNBitsTileTest(bits, 400, 64, 192, has_zero_points, has_bias);
      RunMatMulNBitsTileTest(bits, 400, 64, 96, has_zero_points, has_bias);

      // Two-wave BK=128 and wide BK=32, both with partial 16-row prepack blocks.
      RunMatMulNBitsTileTest(bits, 257, 64, 128, has_zero_points, has_bias);
      RunMatMulNBitsTileTest(bits, 33, 128, 32, has_zero_points, has_bias);

      // The single-wave tile must also handle reduced BK with a partial prepack block.
      RunMatMulNBitsTileTest(bits, 33, 64, 32, has_zero_points, has_bias);
    }
  }
}

// block_size == K, or K padded up to the next power of two as the genai per-channel export emits. A has batch 2.
template <typename T = MLFloat16>
void RunPerChannelTileTest(int64_t bits, int64_t M, int64_t N, int64_t K, bool padded, bool has_zero_points,
                           bool has_bias) {
  const int64_t block_size = padded ? static_cast<int64_t>(std::bit_ceil(static_cast<uint64_t>(K))) : K;
  RunMatMulNBitsTileTest<T>(bits, M, N, K, has_zero_points, has_bias, /*batch_count=*/2, block_size,
                            /*accuracy_level=*/4, /*exact_activations=*/true);
}

}  // namespace

TEST(WebGpuMatMulNBitsTest, Float16_2Bits_WideTile_Block32) {
  for (bool has_zero_points : {false, true}) {
    for (bool has_bias : {false, true}) {
      RunMatMulNBitsTileTest(2, 4, 9, 32, has_zero_points, has_bias, 1, 32, 0);
      RunMatMulNBitsTileTest(2, 8, 64, 128, has_zero_points, has_bias, 1, 32, 0);
      RunMatMulNBitsTileTest(2, 33, 130, 160, has_zero_points, has_bias, 2, 32, 0);
      // Nonzero padding in the final K block must not contribute to the dot product.
      RunMatMulNBitsTileTest(2, 33, 130, 132, has_zero_points, has_bias, 2, 32, 0);
    }
  }
}

TEST(WebGpuMatMulNBitsTest, Float32_2Bits_WideTile_Block32) {
  for (bool has_zero_points : {false, true}) {
    RunMatMulNBitsTileTest<float>(2, 8, 65, 160, has_zero_points, false, 1, 32, 0);
    // Seventeen blocks cross a u32 boundary within each zero-point row.
    RunMatMulNBitsTileTest<float>(2, 8, 65, 516, has_zero_points, true, 1, 32, 0);
  }
}

TEST(WebGpuMatMulNBitsTest, Float32_2Bits_Generic_Block32) {
  for (bool has_zero_points : {false, true}) {
    RunMatMulNBitsTileTest<float>(2, 2, 9, 160, has_zero_points, false, 1, 32, 0);
    // K not divisible by four.
    RunMatMulNBitsTileTest<float>(2, 4, 9, 163, has_zero_points, true, 1, 32, 0);
  }
}

TEST(WebGpuMatMulNBitsTest, Float16_2Bits_Generic_Block128) {
  for (bool has_zero_points : {false, true}) {
    for (bool has_bias : {false, true}) {
      RunMatMulNBitsTileTest(2, 1, 9, 384, has_zero_points, has_bias, 2, 128, 0);
      RunMatMulNBitsTileTest(2, 3, 17, 640, has_zero_points, has_bias, 1, 128, 0);
    }
  }
}

constexpr int64_t kAccuracyLevels[] = {0, 1, 2, 3, 4};

static void RunFloat16SubgroupMatrixFp32AccumulationTest(bool has_bias, bool force_fp32,
                                                         gsl::span<const int64_t> accuracy_levels) {
#if defined(ORT_USE_EP_API_ADAPTERS)
  ORT_UNUSED_PARAMETER(has_bias);
  ORT_UNUSED_PARAMETER(force_fp32);
  ORT_UNUSED_PARAMETER(accuracy_levels);
  GTEST_SKIP() << "Hardware-specific dispatch checks require direct adapter capability inspection.";
#else
  ConfigOptions options;
  if (force_fp32) {
    ASSERT_STATUS_OK(options.AddConfigEntry(webgpu::options::kEnableMatmulFp32Accumulation,
                                            webgpu::options::kEnableMatmulFp32Accumulation_ON));
  }
  auto initial_ep = WebGpuExecutionProviderWithOptions(options);
  ASSERT_NE(initial_ep, nullptr);
  const auto& gpu = webgpu::WebGpuContextFactory::GetContext(initial_ep->GetDeviceId());
  const auto& adapter = gpu.AdapterInfo();
  const auto& configs = gpu.SubgroupMatrixConfigs();
  constexpr auto kF16 = wgpu::SubgroupMatrixComponentType::F16;
  constexpr auto kF32 = wgpu::SubgroupMatrixComponentType::F32;
  if (!gpu.DeviceHasFeature(wgpu::FeatureName::ChromiumExperimentalSubgroupMatrix) ||
      !webgpu::detail::SelectSubgroupMatrixConfigFromAdapterConfigs(
          {configs.configs, configs.configCount}, adapter.subgroupMinSize, adapter.subgroupMaxSize,
          gpu.DeviceHasFeature(wgpu::FeatureName::SubgroupSizeControl), {{kF16, kF32, 8, 8, 8, 32, false}})) {
    GTEST_SKIP() << "Requires an 8x8x8 FP16-input, FP32-result subgroup matrix.";
  }

  // The default selector may prefer an FP16-result tile on other adapters.
  if (!force_fp32 &&
      (adapter.vendor != std::string_view{"apple"} ||
       webgpu::detail::SelectSubgroupMatrixConfigFromAdapterConfigs(
           {configs.configs, configs.configCount}, adapter.subgroupMinSize, adapter.subgroupMaxSize,
           gpu.DeviceHasFeature(wgpu::FeatureName::SubgroupSizeControl),
           {{kF16, kF16, 16, 16, 16, 32, true}, {kF16, kF16, 8, 16, 16, 32, true}}))) {
    GTEST_SKIP() << "Requires an Apple adapter that selects 8x8x8 with default options.";
  }

  constexpr int64_t m = 33, n = 64, block_size = 32;
  const int64_t k = has_bias ? 64 : 96;
  std::vector<MLFloat16> a(m * k);
  for (int64_t row = 0; row < m; ++row) {
    auto row_start = a.begin() + row * k;
    if (has_bias) {
      // The dot product is 2048.5. Narrowing it before adding -2048 loses the residual.
      std::fill_n(row_start, block_size, MLFloat16(64.0f));
      std::fill_n(row_start + block_size, block_size, MLFloat16(1.0f / 64));
    } else {
      // The tiles contribute 1024, 0.5, and -1024. FP16 accumulation
      // loses each 0.125 increment in the middle tile.
      std::fill_n(row_start, block_size, MLFloat16(32.0f));
      std::fill_n(row_start + block_size, block_size, MLFloat16(1.0f / 64));
      std::fill_n(row_start + 2 * block_size, block_size, MLFloat16(-32.0f));
    }
  }

  for (const int64_t accuracy_level : accuracy_levels) {
    SCOPED_TRACE(accuracy_level);
    OpTester test("MatMulNBits", 1, kMSDomain);
    test.AddAttribute<int64_t>("K", k);
    test.AddAttribute<int64_t>("N", n);
    test.AddAttribute<int64_t>("bits", 4);
    test.AddAttribute<int64_t>("block_size", block_size);
    test.AddAttribute<int64_t>("accuracy_level", accuracy_level);
    test.AddInput<MLFloat16>("A", {m, k}, a);
    test.AddInput<uint8_t>("B", {n, k / block_size, block_size / 2}, std::vector<uint8_t>(n * k / 2, 0x99), true);
    test.AddInput<MLFloat16>("scales", {n, k / block_size},
                             std::vector<MLFloat16>(n * k / block_size, MLFloat16(1.0f)), true);
    if (has_bias) {
      test.AddOptionalInputEdge<uint8_t>();  // zero_points
      test.AddOptionalInputEdge<int32_t>();  // g_idx
      test.AddInput<MLFloat16>("bias", {n}, std::vector<MLFloat16>(n, MLFloat16(-2048.0f)), true);
    }
    test.AddOutput<MLFloat16>("Y", {m, n}, std::vector<MLFloat16>(m * n, MLFloat16(0.5f)));

    SessionOptions session_options;
    session_options.session_log_severity_level = static_cast<int>(logging::Severity::kINFO);
    ASSERT_STATUS_OK(session_options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
    std::vector<std::unique_ptr<IExecutionProvider> > eps;
    eps.push_back(WebGpuExecutionProviderWithOptions(options));
    testing::internal::CaptureStderr();
    test.Run(session_options, OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &eps);
    const auto logs = GetCapturedDispatchLogs();
    constexpr std::string_view dispatch_prefix = "Starting program \"SubgroupMatrixMatMulNBits[";
    const auto dispatch = logs.find(dispatch_prefix);
    ASSERT_NE(dispatch, std::string::npos) << logs;
    const auto end = logs.find('"', dispatch + dispatch_prefix.size());
    const auto key = std::string_view(logs).substr(dispatch, end - dispatch);
    // The program cache hint records operand/result types, tile dimensions, and subgroup size.
    const std::string expected_hint = std::to_string(static_cast<uint32_t>(kF16)) + "|" +
                                      std::to_string(static_cast<uint32_t>(kF32)) + "|8|8|8|32|";
    EXPECT_NE(key.find(expected_hint), std::string_view::npos) << key;
  }
#endif
}

TEST(WebGpuMatMulNBitsTest, Float16_SubgroupMatrixFp32Accumulation) {
  RunFloat16SubgroupMatrixFp32AccumulationTest(/*has_bias=*/false, /*force_fp32=*/true, kAccuracyLevels);
}

TEST(WebGpuMatMulNBitsTest, Float16_SubgroupMatrixFp32BiasCancellation) {
  RunFloat16SubgroupMatrixFp32AccumulationTest(/*has_bias=*/true, /*force_fp32=*/true, kAccuracyLevels);
}

TEST(WebGpuMatMulNBitsTest, Float16_SubgroupMatrixFp32DefaultDispatch) {
  constexpr int64_t accuracy_levels[] = {1};
  RunFloat16SubgroupMatrixFp32AccumulationTest(/*has_bias=*/false, /*force_fp32=*/false, accuracy_levels);
}

TEST(WebGpuMatMulNBitsTest, Float16_4Bits_SubgroupMatrixTiles) {
  RunMatMulNBitsTileTests(4);
}

TEST(WebGpuMatMulNBitsTest, Float16_8Bits_SubgroupMatrixTiles) {
  RunMatMulNBitsTileTests(8);
}

TEST(WebGpuMatMulNBitsTest, Float16_4Bits_PaddedFinalBlock) {
  // Test padded weight layout: K=384 with block_size=256 spans two blocks
  // (total 512 elements, 128 padding elements per weight row).
  // Verifies correct handling when K is not evenly divisible by block_size.
  RunMatMulNBitsTileTest(4, 32, 64, 384, false, false, 1, 256);
}

// Two to eight rows of 4 bit weights with 32 element blocks take the small M program at any accuracy level.
template <typename T>
void RunMatMulNBitsSmallMTests() {
  for (int64_t m = 2; m <= 8; ++m) {
    RunMatMulNBitsTileTest<T>(4, m, 8, 32, false, false, 1, 32, 0, false, true);
    RunMatMulNBitsTileTest<T>(4, m, 130, 512, true, true, 1, 32, 0, false, true);
    RunMatMulNBitsTileTest<T>(4, m, 130, 512, true, true, 1, 32, 4, false, true);
    RunMatMulNBitsTileTest<T>(4, m, 257, 1024, false, true, 1, 32, 4, false, true);
    // DP4A can take this shape and keeps two and three FP32 rows on NVIDIA.
    if (m >= 4) {
      RunMatMulNBitsTileTest<T>(4, m, 256, 512, true, true, 1, 32, 4, false, true);
    }
  }
}

TEST(WebGpuMatMulNBitsTest, Float16_4Bits_SmallM) {
  RunMatMulNBitsSmallMTests<MLFloat16>();
}

TEST(WebGpuMatMulNBitsTest, Float32_4Bits_SmallM) {
  RunMatMulNBitsSmallMTests<float>();
}

TEST(WebGpuMatMulNBitsTest, SmallMCacheAcrossScaleRanks) {
  // Pin the default context so both scale layouts use the same shader cache even when tests are sharded.
  auto keep_alive = DefaultWebGpuExecutionProvider();
  ASSERT_NE(keep_alive, nullptr);
  for (bool flat_scales : {false, true}) {
    SCOPED_TRACE(testing::Message() << "flat_scales=" << flat_scales);
    RunMatMulNBitsTileTest<float>(4, 8, 16, 256, false, true, 1, 32, 4, false, /*expect_small_m=*/true, flat_scales);
  }
}

// One row, large M past the tiled SmallM thresholds, wide-N prefill, and 8 bit weights keep the other programs.
TEST(WebGpuMatMulNBitsTest, Float16_SmallMNotTaken) {
  RunMatMulNBitsTileTest<MLFloat16>(4, 1, 130, 512, true, true, 1, 32, 0, false, false);
  RunMatMulNBitsTileTest<MLFloat16>(4, 65, 130, 512, true, true, 1, 32, 0, false, false);
  RunMatMulNBitsTileTest<MLFloat16>(4, 32, 4098, 512, true, true, 1, 32, 0, false, false);
  RunMatMulNBitsTileTest<MLFloat16>(8, 4, 130, 512, true, true, 1, 32, 0, false, false);
}

// When WideTile would otherwise run (accuracy_level=0 and non-subgroup-matrix N % 64 != 0), M-tiled SmallM handles
// intermediate M (9..24 for FP16, 9..12 for FP32) and narrow-N shapes with partial M tiles and batching.
TEST(WebGpuMatMulNBitsTest, Float16_4Bits_TiledSmallM) {
  for (int64_t m : {9, 12, 16, 17, 24}) {
    RunMatMulNBitsTileTest<MLFloat16>(4, m, 130, 512, true, true, 1, 32, 0, false, true);
  }
  // Batched input (flattened M = batch * M) and narrow-N prefill (wide_workgroups < 32).
  RunMatMulNBitsTileTest<MLFloat16>(4, 9, 130, 512, true, true, 2, 32, 0, false, true);
  RunMatMulNBitsTileTest<MLFloat16>(4, 32, 258, 512, true, true, 1, 32, 0, false, true);
}

TEST(WebGpuMatMulNBitsTest, Float32_4Bits_TiledSmallM) {
  for (int64_t m : {9, 12}) {
    RunMatMulNBitsTileTest<float>(4, m, 130, 512, true, true, 1, 32, 0, false, true);
  }
  // Narrow-N prefill (12 < M <= 32 with wide_workgroups < 32).
  RunMatMulNBitsTileTest<float>(4, 16, 130, 512, true, true, 1, 32, 0, false, true);
  RunMatMulNBitsTileTest<float>(4, 32, 258, 512, true, true, 1, 32, 0, false, true);
  RunMatMulNBitsTileTest<float>(4, 33, 130, 512, true, true, 1, 32, 0, false, false);
}

TEST(WebGpuMatMulNBitsTest, Float32_SmallMKeepsDP4AOnNvidia) {
#if defined(ORT_USE_EP_API_ADAPTERS)
  GTEST_SKIP() << "Hardware-specific dispatch checks require direct adapter capability inspection.";
#else
  auto provider = DefaultWebGpuExecutionProvider();
  ASSERT_NE(provider, nullptr);
  const auto& context = webgpu::WebGpuContextFactory::GetContext(provider->GetDeviceId());
  if (context.AdapterInfo().vendor != std::string_view{"nvidia"} ||
      !context.DeviceHasFeature(wgpu::FeatureName::Subgroups)) {
    GTEST_SKIP() << "Requires an NVIDIA adapter with subgroups";
  }
  for (int64_t m : {2, 3}) {
    RunMatMulNBitsTileTest<float>(4, m, 256, 512, true, true, 1, 32, 4, /*exact_activations=*/true, false);
  }
#endif
}

// Four rows where an f32 subgroup matrix program or DP4A would run. Every block sums 32 products of 2032 or minus 2032
// which f16 cannot hold exactly past 32768 so the result is exact only if the small M program sums in f32.
TEST(WebGpuMatMulNBitsTest, Float16_SmallMExactWhereReplacing) {
#if defined(ORT_USE_EP_API_ADAPTERS)
  GTEST_SKIP() << "Hardware-specific dispatch checks require direct adapter capability inspection.";
#else
  constexpr int64_t M = 4, K = 4096, block_size = 32, blocks = K / block_size, blob_size = block_size / 2;
  auto provider = DefaultWebGpuExecutionProvider();
  ASSERT_NE(provider, nullptr);
  const auto& context = webgpu::WebGpuContextFactory::GetContext(provider->GetDeviceId());
  if (!context.DeviceHasFeature(wgpu::FeatureName::Subgroups)) {
    GTEST_SKIP() << "WebGPU adapter does not support subgroups";
  }
  // Apple adapters never take DP4A so they need an f32 subgroup matrix program for the small M program to sum in f32.
  // Other adapters use an N that no subgroup matrix program takes so that DP4A would run.
  const auto& adapter = context.AdapterInfo();
  const bool is_apple = adapter.vendor == std::string_view{"apple"};
  const int64_t N = is_apple ? 64 : 80;
  const auto& configs = context.SubgroupMatrixConfigs();
  constexpr auto kF16 = wgpu::SubgroupMatrixComponentType::F16;
  constexpr auto kF32 = wgpu::SubgroupMatrixComponentType::F32;
  const auto select = [&](std::initializer_list<webgpu::SubgroupMatrixConfig> preferences) {
    return webgpu::detail::SelectSubgroupMatrixConfigFromAdapterConfigs(
        {configs.configs, configs.configCount}, adapter.subgroupMinSize, adapter.subgroupMaxSize,
        context.DeviceHasFeature(wgpu::FeatureName::SubgroupSizeControl), preferences);
  };
  if (is_apple && (!context.DeviceHasFeature(wgpu::FeatureName::ChromiumExperimentalSubgroupMatrix) ||
                   !select({{kF16, kF32, 8, 8, 8, 32, false}}) ||
                   select({{kF16, kF16, 16, 16, 16, 32, true}, {kF16, kF16, 8, 16, 16, 32, true}}))) {
    GTEST_SKIP() << "Apple adapter without an f32 subgroup matrix program";
  }

  std::vector<MLFloat16> a(M * K);
  std::vector<MLFloat16> expected(M * N);
  for (int64_t m = 0; m < M; ++m) {
    const float sign = m % 2 == 0 ? 1.0f : -1.0f;
    std::fill_n(a.begin() + m * K, K, MLFloat16(sign * 127.0f));
    std::fill_n(expected.begin() + m * N, N, MLFloat16(sign * 2032.0f));
  }
  // Weights are 1 for the first half of K and minus 1 for the second half except the last one which is 0.
  std::vector<uint8_t> packed_weights(N * blocks * blob_size);
  for (int64_t n = 0; n < N; ++n) {
    for (int64_t k = 0; k < K; ++k) {
      const int32_t weight = k == K - 1 ? 0 : (k < K / 2 ? 1 : -1);
      packed_weights[(n * K + k) / 2] |= static_cast<uint8_t>((8 + weight) << ((k % 2) * 4));
    }
  }
  const std::vector<MLFloat16> scales(N * blocks, MLFloat16(16.0f));

  OpTester test("MatMulNBits", 1, kMSDomain);
  test.AddAttribute<int64_t>("K", K);
  test.AddAttribute<int64_t>("N", N);
  test.AddAttribute<int64_t>("bits", 4);
  test.AddAttribute<int64_t>("block_size", block_size);
  test.AddAttribute<int64_t>("accuracy_level", 4);
  test.AddInput<MLFloat16>("A", {M, K}, a);
  test.AddInput<uint8_t>("B", {N, blocks, blob_size}, packed_weights, true);
  test.AddInput<MLFloat16>("scales", {N, blocks}, scales, true);
  test.AddOutput<MLFloat16>("Y", {M, N}, expected);
  test.SetOutputAbsErr("Y", 0.0f);
  test.SetOutputRelErr("Y", 0.0f);

  SessionOptions options;
  ASSERT_STATUS_OK(options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
  FlashAttentionProgramTrace trace{*provider};
  test.Config(options).Config(trace.Options()).ConfigEp(std::move(provider)).RunWithConfig();
  if (testing::Test::IsSkipped()) {
    return;
  }
  trace.Check({"MatMulNBitsSmallM"});
#endif
}

TEST(WebGpuMatMulNBitsTest, DP4AQualcommWave128Tiles) {
  auto provider = DefaultWebGpuExecutionProvider();
  ASSERT_NE(provider, nullptr);
  const auto& context = webgpu::WebGpuContextFactory::GetContext(provider->GetDeviceId());
  if (context.AdapterInfo().vendor != std::string_view{"qualcomm"} ||
      !context.DeviceHasFeature(wgpu::FeatureName::SubgroupSizeControl) ||
      context.AdapterInfo().subgroupMinSize > 128 || context.AdapterInfo().subgroupMaxSize < 128) {
    GTEST_SKIP() << "Requires Qualcomm 128-lane subgroup size control";
  }
  for (bool has_zero_points : {false, true}) {
    for (bool has_bias : {false, true}) {
      // Exercise both column subgroups and partially filled M and N tiles.
      RunMatMulNBitsTileTest(4, 128, 32, 128, has_zero_points, has_bias);
      RunMatMulNBitsTileTest(4, 129, 48, 256, has_zero_points, has_bias, 2);
      RunMatMulNBitsTileTest(4, 257, 16, 128, has_zero_points, has_bias);
    }
  }
}

TEST(WebGpuMatMulNBitsTest, FP16DecodeDP4APreservesSmallActivationScale) {
  auto provider = DefaultWebGpuExecutionProvider();
  ASSERT_NE(provider, nullptr);
  const auto& context = webgpu::WebGpuContextFactory::GetContext(provider->GetDeviceId());
  const auto vendor = std::string_view{context.AdapterInfo().vendor};
  if (!context.DeviceHasFeature(wgpu::FeatureName::ShaderF16) ||
      !context.DeviceHasFeature(wgpu::FeatureName::Subgroups) || vendor == "apple" || vendor == "nvidia") {
    GTEST_SKIP() << "Requires FP16 DP4A at M=1.";
  }

  constexpr int64_t n = 16, block_size = 32;
  constexpr float activation = 0x1p-20f;
  struct Case {
    const char* op;
    const char* dispatch;
    int64_t k;
    float weight_scale;
  };
  const auto standalone = vendor == "intel"
                              ? Case{"MatMulNBits", "DP4AMatMulNBitsKParallelProgram", 4224, 32.0f}
                              : Case{"MatMulNBits", "DP4AMatMulNBitsKParallelProgram", 128, 1024.0f};
  for (const auto& test_case : {standalone,
                                Case{"MatMulNBitsQLoRA", "DP4AMatMulNBitsQLoRADownKParallel", 2048, 128.0f},
                                Case{"MatMulNBitsMlp", "DP4AFusedMlpDecode", 128, 512.0f}}) {
    SCOPED_TRACE(test_case.op);
    const auto k = test_case.k;
    const auto blocks = k / block_size;
    const auto op = std::string_view{test_case.op};
    OpTester test(test_case.op, 1, kMSDomain);
    test.AddAttribute<int64_t>("K", k);
    test.AddAttribute<int64_t>("N", n);
    test.AddAttribute<int64_t>("block_size", block_size);
    test.AddAttribute<int64_t>("accuracy_level", 4);
    test.AddInput<MLFloat16>("A", {1, 1, k}, InlinedVector<MLFloat16>(k, MLFloat16(activation)));
    if (op == "MatMulNBitsMlp") {
      test.AddAttribute<std::string>("activation", "silu");
      test.AddOptionalInputEdge<MLFloat16>();  // Skip
      test.AddOptionalInputEdge<MLFloat16>();  // Norm scale
    }

    const auto weights = InlinedVector<uint8_t>(n * k / 2, 0x99);
    const auto scales = InlinedVector<MLFloat16>(n * blocks, MLFloat16(test_case.weight_scale));
    test.AddInput<uint8_t>("B", {n, blocks, 16}, weights, true);
    test.AddInput<MLFloat16>("scales", {n, blocks}, scales, true);
    const float base = k * activation * test_case.weight_scale;
    float expected = base;
    if (op == "MatMulNBitsMlp") {
      test.AddOptionalInputEdge<MLFloat16>();  // Gate bias
      test.AddInput<uint8_t>("up_B", {n, blocks, 16}, weights, true);
      test.AddInput<MLFloat16>("up_scales", {n, blocks}, scales, true);
      expected = base * base / (1.0f + std::exp(-base));
    } else if (op == "MatMulNBitsQLoRA") {
      test.AddInput<uint8_t>("AQ", {32, blocks, 32}, InlinedVector<uint8_t>(32 * k, 129));
      test.AddInput<MLFloat16>("AS", {32, blocks}, InlinedVector<MLFloat16>(32 * blocks, MLFloat16(128.0f)));
      test.AddInput<uint8_t>("BQ", {n, 1, 32}, InlinedVector<uint8_t>(n * 32, 129));
      test.AddInput<MLFloat16>("BS", {n, 1}, InlinedVector<MLFloat16>(n, MLFloat16(1.0f / 32)));
      expected += base;
    }
    const InlinedVector<MLFloat16> output(n, MLFloat16(expected));
    test.AddOutput<MLFloat16>("Y", {1, 1, n}, output.data(), output.size());
    test.SetOutputAbsErr("Y", 1e-5f);
    SessionOptions options;
    options.session_log_severity_level = static_cast<int>(logging::Severity::kINFO);
    ASSERT_STATUS_OK(options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
    testing::internal::CaptureStderr();
    test.Config(options).ConfigEp(DefaultWebGpuExecutionProvider()).RunWithConfig();
    const auto logs = GetCapturedDispatchLogs();
    EXPECT_NE(logs.find(test_case.dispatch), std::string::npos) << logs;
  }
}

TEST(WebGpuMatMulNBitsTest, FP16DecodeIntelUsesFloatMatMulAtK4096) {
  auto provider = DefaultWebGpuExecutionProvider();
  ASSERT_NE(provider, nullptr);
  const auto& context = webgpu::WebGpuContextFactory::GetContext(provider->GetDeviceId());
  if (context.AdapterInfo().vendor != std::string_view{"intel"} ||
      !context.DeviceHasFeature(wgpu::FeatureName::ShaderF16) ||
      !context.DeviceHasFeature(wgpu::FeatureName::Subgroups)) {
    GTEST_SKIP() << "Requires an Intel adapter with FP16 and subgroups.";
  }

  constexpr int64_t k = 4096, n = 1024, block_size = 32, blocks = k / block_size;
  OpTester test("MatMulNBits", 1, kMSDomain);
  test.AddAttribute<int64_t>("K", k);
  test.AddAttribute<int64_t>("N", n);
  test.AddAttribute<int64_t>("block_size", block_size);
  test.AddAttribute<int64_t>("accuracy_level", 4);
  test.AddInput<MLFloat16>("A", {1, 1, k}, InlinedVector<MLFloat16>(k, MLFloat16(1.0f)));
  test.AddInput<uint8_t>("B", {n, blocks, 16}, InlinedVector<uint8_t>(n * k / 2, 0x99), true);
  test.AddInput<MLFloat16>("scales", {n, blocks}, InlinedVector<MLFloat16>(n * blocks, MLFloat16(1.0f / k)), true);
  const InlinedVector<MLFloat16> output(n, MLFloat16(1.0f));
  test.AddOutput<MLFloat16>("Y", {1, 1, n}, output.data(), output.size());
  test.SetOutputAbsErr("Y", 0.0f);
  test.SetOutputRelErr("Y", 0.0f);

  SessionOptions options;
  options.session_log_severity_level = static_cast<int>(logging::Severity::kINFO);
  ASSERT_STATUS_OK(options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
  testing::internal::CaptureStderr();
  test.Config(options).ConfigEp(std::move(provider)).RunWithConfig();
  const auto logs = GetCapturedDispatchLogs();
  EXPECT_NE(logs.find("Starting program \"MatMulNBits["), std::string::npos) << logs;
  EXPECT_EQ(logs.find("Starting program \"DP4AMatMulNBits"), std::string::npos) << logs;
}

TEST(WebGpuMatMulNBitsTest, FusedMlpDP4AWeightFormatsAndRows) {
  auto provider = DefaultWebGpuExecutionProvider();
  ASSERT_NE(provider, nullptr);
  const auto& context = webgpu::WebGpuContextFactory::GetContext(provider->GetDeviceId());
  if (!context.DeviceHasFeature(wgpu::FeatureName::Subgroups) ||
      context.AdapterInfo().vendor == std::string_view{"apple"}) {
    GTEST_SKIP() << "Requires the DP4A path";
  }

  struct Case {
    int64_t bits;
    int64_t m;
    int64_t block_size;
    bool single_scale;
    bool bias;
    bool expect_fused;
  };
  constexpr int64_t batch_count = 1;
  constexpr int64_t N = 16;
  constexpr int64_t K = 256;
  for (const Case test_case : {Case{2, 2, 32, false, true, true},
                               Case{2, 1, 96, false, false, false},
                               Case{2, 2, K * N, true, false, false},
                               Case{4, 1, 32, false, true, true},
                               Case{4, 8, 32, false, true, false},
                               Case{8, 4, 64, false, false, true},
                               Case{8, 2, K * N, true, true, false},
                               Case{4, 2, K * N, true, false, false}}) {
    SCOPED_TRACE(testing::Message() << "bits=" << test_case.bits << ", M=" << test_case.m
                                    << ", block_size=" << test_case.block_size);
    const int64_t values_per_byte = 8 / test_case.bits;
    const int64_t block_size_per_col = test_case.single_scale ? K : test_case.block_size;
    const int64_t blocks_per_col = (K + block_size_per_col - 1) / block_size_per_col;
    const int64_t bytes_per_block = block_size_per_col / values_per_byte;
    const int32_t zero_point = 1 << (test_case.bits - 1);
    InlinedVector<float> a(batch_count * test_case.m * K);
    InlinedVector<float> gate_scales(test_case.single_scale ? 1 : N * blocks_per_col);
    InlinedVector<float> up_scales(gate_scales.size());
    InlinedVector<float> gate_bias(N);
    InlinedVector<float> up_bias(N);
    InlinedVector<uint8_t> gate_weights(N * blocks_per_col * bytes_per_block, 0);
    InlinedVector<uint8_t> up_weights(gate_weights.size(), 0);
    InlinedVector<float> expected(batch_count * test_case.m * N);

    for (int64_t row = 0; row < batch_count * test_case.m; ++row) {
      for (int64_t k = 0; k < K; ++k) {
        a[row * K + k] = static_cast<float>((row * 3 + k * 5) % 19 - 9) * 0.055f;
      }
    }
    for (int64_t n = 0; n < N; ++n) {
      gate_bias[n] = static_cast<float>(n % 3 - 1) * 0.1f;
      up_bias[n] = static_cast<float>(n % 5 - 2) * 0.07f;
      for (int64_t block = 0; block < blocks_per_col; ++block) {
        const int64_t scale_index = test_case.single_scale ? 0 : n * blocks_per_col + block;
        gate_scales[scale_index] = test_case.single_scale ? 0.04f : 0.02f * (1 + (n + block) % 3);
        up_scales[scale_index] = test_case.single_scale ? 0.03f : 0.015f * (1 + (n + 2 * block) % 3);
      }
      for (int64_t k = 0; k < K; ++k) {
        const int64_t byte_index = n * blocks_per_col * bytes_per_block +
                                   (k / block_size_per_col) * bytes_per_block +
                                   (k % block_size_per_col) / values_per_byte;
        const int64_t shift = (k % values_per_byte) * test_case.bits;
        const auto gate_value = static_cast<uint8_t>(zero_point + (n * 7 + k * 3) % 3 - 1);
        const auto up_value = static_cast<uint8_t>(zero_point + (n * 3 + k * 5) % 3 - 1);
        gate_weights[byte_index] |= static_cast<uint8_t>(gate_value << shift);
        up_weights[byte_index] |= static_cast<uint8_t>(up_value << shift);
      }
    }
    for (int64_t row = 0; row < batch_count * test_case.m; ++row) {
      for (int64_t n = 0; n < N; ++n) {
        float gate = test_case.bias ? gate_bias[n] : 0.0f;
        float up = test_case.bias ? up_bias[n] : 0.0f;
        for (int64_t k = 0; k < K; ++k) {
          const int64_t byte_index = n * blocks_per_col * bytes_per_block +
                                     (k / block_size_per_col) * bytes_per_block +
                                     (k % block_size_per_col) / values_per_byte;
          const int64_t shift = (k % values_per_byte) * test_case.bits;
          const int32_t gate_value = (gate_weights[byte_index] >> shift) & ((1 << test_case.bits) - 1);
          const int32_t up_value = (up_weights[byte_index] >> shift) & ((1 << test_case.bits) - 1);
          const int64_t scale_index = test_case.single_scale ? 0 : n * blocks_per_col + k / block_size_per_col;
          gate += a[row * K + k] * (gate_value - zero_point) * gate_scales[scale_index];
          up += a[row * K + k] * (up_value - zero_point) * up_scales[scale_index];
        }
        expected[row * N + n] = gate / (1.0f + std::exp(-gate)) * up;
      }
    }

    OpTester test("MatMulNBitsMlp", 1, kMSDomain);
    test.AddAttribute<int64_t>("K", K);
    test.AddAttribute<int64_t>("N", N);
    test.AddAttribute<int64_t>("bits", test_case.bits);
    test.AddAttribute<int64_t>("block_size", test_case.block_size);
    test.AddAttribute<int64_t>("accuracy_level", 4);
    test.AddAttribute<std::string>("activation", "silu");
    test.AddInput<float>("A", {batch_count, test_case.m, K}, a.data(), a.size());
    test.AddOptionalInputEdge<float>();
    test.AddOptionalInputEdge<float>();
    test.AddInput<uint8_t>("gate_B", {N, blocks_per_col, bytes_per_block}, gate_weights.data(), gate_weights.size(), true);
    test.AddInput<float>("gate_scales", {static_cast<int64_t>(gate_scales.size())}, gate_scales.data(), gate_scales.size(), true);
    if (test_case.bias) {
      test.AddInput<float>("gate_bias", {N}, gate_bias, true);
    } else {
      test.AddOptionalInputEdge<float>();
    }
    test.AddInput<uint8_t>("up_B", {N, blocks_per_col, bytes_per_block}, up_weights.data(), up_weights.size(), true);
    test.AddInput<float>("up_scales", {static_cast<int64_t>(up_scales.size())}, up_scales.data(), up_scales.size(), true);
    if (test_case.bias) {
      test.AddInput<float>("up_bias", {N}, up_bias, true);
    }
    test.AddOutput<float>("Y", {batch_count, test_case.m, N}, expected.data(), expected.size());
    test.SetOutputAbsErr("Y", 0.01f);
    test.SetOutputRelErr("Y", 0.02f);
    SessionOptions options;
    options.session_log_severity_level = static_cast<int>(logging::Severity::kINFO);
    ASSERT_STATUS_OK(options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
    testing::internal::CaptureStderr();
    test.Config(options).ConfigEp(DefaultWebGpuExecutionProvider()).RunWithConfig();
    const auto logs = GetCapturedDispatchLogs();
    EXPECT_EQ(logs.find("Starting program \"DP4AFusedMlpDecode") != std::string::npos, test_case.expect_fused) << logs;
  }
}

void RunDP4ADecodeProjection(bool qkv, int64_t K, int64_t N, bool large_activation, bool expect_fused,
                             std::unique_ptr<IExecutionProvider> provider, bool use_rank2 = false) {
  constexpr int64_t block_size = 32;
  const TensorShapeVector input_shape = use_rank2 ? TensorShapeVector{1, K} : TensorShapeVector{1, 1, K};
  const TensorShapeVector output_shape = use_rank2 ? TensorShapeVector{1, N} : TensorShapeVector{1, 1, N};
  const float activation = large_activation ? 0x1p123f : 1.0f;
  const float weight_scale = large_activation ? 0x1p-120f : 1.0f / static_cast<float>(K);
  const InlinedVector<float> a(K, qkv ? 1.0f : activation);
  // Apply large activations after RMS normalization so the sum of squares is finite.
  const InlinedVector<float> norm_scale(K, activation);
  const InlinedVector<uint8_t> weights(N * K / 2, large_activation ? 0xff : 0x98);
  const InlinedVector<float> scales(N * K / block_size, weight_scale);
  const float projection = static_cast<float>(K) * (activation * weight_scale) * (large_activation ? 7.0f : 0.5f);
  const float result = qkv ? projection : projection * projection / (1.0f + std::exp(-projection));
  const InlinedVector<float> expected(N, result);
  const float output_tolerance = std::max(0.001f, result * 0.00002f);

  SessionOptions options;
  options.session_log_severity_level = static_cast<int>(logging::Severity::kINFO);
  ASSERT_STATUS_OK(options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
  testing::internal::CaptureStderr();
  if (qkv) {
    OpTester test("MatMulNBitsQkv", 1, kMSDomain);
    test.AddAttribute<int64_t>("K", K);
    test.AddAttribute<int64_t>("Nq", N);
    test.AddAttribute<int64_t>("Nkv", N);
    test.AddAttribute<int64_t>("bits", 4);
    test.AddAttribute<int64_t>("block_size", block_size);
    test.AddAttribute<int64_t>("accuracy_level", 4);
    test.AddInput<float>("A", input_shape, a.data(), a.size());
    test.AddOptionalInputEdge<float>();
    test.AddInput<float>("norm_scale", {K}, norm_scale.data(), norm_scale.size());
    for (int i = 0; i < 3; ++i) {
      test.AddInput<uint8_t>(i == 0 ? "q_B" : i == 1 ? "k_B"
                                                     : "v_B",
                             {N, K / block_size, block_size / 2}, weights.data(), weights.size(), true);
      test.AddInput<float>(i == 0 ? "q_scales" : i == 1 ? "k_scales"
                                                        : "v_scales",
                           {N, K / block_size}, scales.data(), scales.size(), true);
      test.AddOptionalInputEdge<float>();
    }
    for (const char* name : {"Q", "K", "V"}) {
      test.AddOutput<float>(name, output_shape, expected.data(), expected.size());
      test.SetOutputAbsErr(name, output_tolerance);
    }
    test.Config(options).ConfigEp(std::move(provider)).RunWithConfig();
  } else {
    OpTester test("MatMulNBitsMlp", 1, kMSDomain);
    test.AddAttribute<int64_t>("K", K);
    test.AddAttribute<int64_t>("N", N);
    test.AddAttribute<int64_t>("bits", 4);
    test.AddAttribute<int64_t>("block_size", block_size);
    test.AddAttribute<int64_t>("accuracy_level", 4);
    test.AddAttribute<std::string>("activation", "silu");
    test.AddInput<float>("A", input_shape, a.data(), a.size());
    test.AddOptionalInputEdge<float>();
    test.AddOptionalInputEdge<float>();
    for (int i = 0; i < 2; ++i) {
      test.AddInput<uint8_t>(i == 0 ? "gate_B" : "up_B",
                             {N, K / block_size, block_size / 2}, weights.data(), weights.size(), true);
      test.AddInput<float>(i == 0 ? "gate_scales" : "up_scales",
                           {N, K / block_size}, scales.data(), scales.size(), true);
      if (i == 0) {
        test.AddOptionalInputEdge<float>();
      }
    }
    test.AddOutput<float>("Y", output_shape, expected.data(), expected.size());
    test.SetOutputAbsErr("Y", output_tolerance);
    test.Config(options).ConfigEp(std::move(provider)).RunWithConfig();
  }
  const auto logs = GetCapturedDispatchLogs();
  const auto dispatch = qkv ? "Starting program \"DP4AFusedQkvDecode" : "Starting program \"DP4AFusedMlpDecode";
  EXPECT_EQ(logs.find(dispatch) != std::string::npos, expect_fused) << logs;
}

TEST(WebGpuMatMulNBitsTest, FusedMlpDP4ANormalizedDispatch) {
  WebGpuExecutionProviderTestOptions test_options{};
  test_options.max_compute_workgroups_per_dimension = 5;
  auto provider = WebGpuExecutionProviderWithTestOptions(test_options);
  if (!provider) {
    GTEST_SKIP() << "Artificially small dispatch limits require the native test factory.";
  }
  const auto& context = webgpu::WebGpuContextFactory::GetContext(provider->GetDeviceId());
  if (!context.DeviceHasFeature(wgpu::FeatureName::Subgroups) ||
      context.AdapterInfo().vendor == std::string_view{"apple"}) {
    GTEST_SKIP() << "Requires the fused DP4A path.";
  }

  constexpr uint32_t N = 32;
  constexpr uint32_t logical_workgroups = N / 4;
  uint32_t x = logical_workgroups, y = 1, z = 1;
  ASSERT_STATUS_OK(webgpu::detail::NormalizeDispatchGroupSize(x, y, z, context.DeviceLimits().maxComputeWorkgroupsPerDimension));
  ASSERT_GT(x * y * z, logical_workgroups);

  RunDP4ADecodeProjection(false, 128, N, false, true, std::move(provider));
}

void RunFusedDP4ATest(bool qkv, bool large_activation) {
  auto provider = DefaultWebGpuExecutionProvider();
  ASSERT_NE(provider, nullptr);
  const auto& context = webgpu::WebGpuContextFactory::GetContext(provider->GetDeviceId());
  if (!context.DeviceHasFeature(wgpu::FeatureName::Subgroups) ||
      context.AdapterInfo().vendor == std::string_view{"apple"} ||
      (qkv && context.DeviceLimits().maxStorageBuffersPerShaderStage < 10)) {
    GTEST_SKIP() << "Requires the fused DP4A path";
  }

  if (large_activation) {
    RunDP4ADecodeProjection(qkv, 128, 16, true, true, std::move(provider));
    return;
  }

  // The tiled cases share the shader even with a partial final tile and different tensor ranks.
  for (int64_t K : {128, 256, 1024, 1152, 2048, 2176, 4096}) {
    SCOPED_TRACE(testing::Message() << "K=" << K);
    RunDP4ADecodeProjection(qkv, K, 16, false, true, DefaultWebGpuExecutionProvider(), K == 2176);
  }
}

void RunSegmentedDP4ADecodeTest(bool qkv) {
  WebGpuExecutionProviderTestOptions test_options{};
  test_options.max_storage_buffer_binding_size = 256;
  auto provider = WebGpuExecutionProviderWithTestOptions(test_options);
  if (!provider) {
    GTEST_SKIP() << "Artificially small storage binding limits require the native test factory.";
  }
  const auto& context = webgpu::WebGpuContextFactory::GetContext(provider->GetDeviceId());
  const uint32_t limit = context.DeviceLimits().maxStorageBuffersPerShaderStage;
  if (!context.DeviceHasFeature(wgpu::FeatureName::Subgroups) ||
      context.AdapterInfo().vendor == std::string_view{"apple"} ||
      (qkv && limit < 10) || (!qkv && limit == 12)) {
    GTEST_SKIP() << "Requires a device whose storage limit the test can exceed only for fused DP4A.";
  }

  // At K=128 each group of 16 columns adds four weight segments and one scale segment per projection.
  const int64_t N = 16 * std::max(1u, (limit + 8u) / 10u);
  RunDP4ADecodeProjection(qkv, 128, N, false, false, std::move(provider));
}

TEST(WebGpuMatMulNBitsTest, FusedQkvDP4ACacheAcrossK) { RunFusedDP4ATest(true, false); }
TEST(WebGpuMatMulNBitsTest, FusedMlpDP4ACacheAcrossK) { RunFusedDP4ATest(false, false); }
TEST(WebGpuMatMulNBitsTest, FusedQkvDP4AScaleProductDoesNotOverflow) { RunFusedDP4ATest(true, true); }
TEST(WebGpuMatMulNBitsTest, FusedMlpDP4AScaleProductDoesNotOverflow) { RunFusedDP4ATest(false, true); }
TEST(WebGpuMatMulNBitsTest, FusedQkvDP4AFallsBackForSegmentedBuffers) { RunSegmentedDP4ADecodeTest(true); }
TEST(WebGpuMatMulNBitsTest, FusedMlpDP4AFallsBackForSegmentedBuffers) { RunSegmentedDP4ADecodeTest(false); }

TEST(WebGpuMatMulNBitsTest, DP4AActivationScaleReuse) {
  auto provider = DefaultWebGpuExecutionProvider();
  ASSERT_NE(provider, nullptr);
  const auto& context = webgpu::WebGpuContextFactory::GetContext(provider->GetDeviceId());
  if (!context.DeviceHasFeature(wgpu::FeatureName::Subgroups) ||
      context.AdapterInfo().vendor == std::string_view{"apple"}) {
    GTEST_SKIP() << "Requires the DP4A path";
  }

  constexpr int64_t batch_count = 2;
  constexpr int64_t N = 48;
  constexpr int64_t K = 384;
  constexpr int64_t block_size = 32;
  for (int64_t M : {65, 129}) {
    for (int64_t bits : {4, 8}) {
      SCOPED_TRACE(testing::Message() << "M=" << M << ", bits=" << bits);
      InlinedVector<float> a(batch_count * M * K);
      InlinedVector<float> expected(batch_count * M * N);
      for (int64_t batch = 0; batch < batch_count; ++batch) {
        for (int64_t row = 0; row < M; ++row) {
          for (int64_t k = 0; k < K; ++k) {
            // Powers of two give distinct scales across blocks, rows, and batches.
            a[(batch * M + row) * K + k] = static_cast<float>(1 << ((batch * 3 + row % 3 + (k / 128) * 2) % 7));
          }
          for (int64_t n = 0; n < N; ++n) {
            const int64_t k = (n % (K / block_size)) * block_size + block_size - 1;
            expected[(batch * M + row) * N + n] = a[(batch * M + row) * K + k];
          }
        }
      }

      // Each column selects the last activation of one K tile, including all
      // four tiles sharing a scale and the transitions to the next scale.
      const int64_t values_per_byte = 8 / bits;
      InlinedVector<uint8_t> weights(N * K / values_per_byte, bits == 4 ? 0x88 : 0x80);
      for (int64_t n = 0; n < N; ++n) {
        const int64_t k = (n % (K / block_size)) * block_size + block_size - 1;
        weights[(n * K + k) / values_per_byte] |= static_cast<uint8_t>(1 << ((k % values_per_byte) * bits));
      }
      InlinedVector<float> scales(N * K / block_size, 1.0f);
      OpTester test("MatMulNBits", 1, kMSDomain);
      test.AddAttribute<int64_t>("K", K);
      test.AddAttribute<int64_t>("N", N);
      test.AddAttribute<int64_t>("bits", bits);
      test.AddAttribute<int64_t>("block_size", block_size);
      test.AddAttribute<int64_t>("accuracy_level", 4);
      test.AddInput<float>("A", {batch_count, M, K}, a.data(), a.size());
      test.AddInput<uint8_t>("B", {N, K / block_size, block_size / values_per_byte}, weights.data(), weights.size(), true);
      test.AddInput<float>("scales", {N, K / block_size}, scales.data(), scales.size(), true);
      test.AddOutput<float>("Y", {batch_count, M, N}, expected.data(), expected.size());
      test.SetOutputAbsErr("Y", 0.0001f);
      test.SetOutputRelErr("Y", 0.00001f);
      SessionOptions options;
      ASSERT_STATUS_OK(options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
      test.Config(options).ConfigEp(DefaultWebGpuExecutionProvider()).RunWithConfig();
    }
  }
}

TEST(WebGpuMatMulNBitsTest, DP4AQuantizationLargeSubgroups) {
  auto provider = DefaultWebGpuExecutionProvider();
  ASSERT_NE(provider, nullptr);
  const auto& context = webgpu::WebGpuContextFactory::GetContext(provider->GetDeviceId());
  if (!context.DeviceHasFeature(wgpu::FeatureName::Subgroups) ||
      context.AdapterInfo().subgroupMinSize <= 32) {
    GTEST_SKIP() << "Requires subgroups wider than a 128-value quantization block";
  }

  constexpr int64_t M = 5;
  constexpr int64_t N = 16;
  for (int64_t K : {128, 256}) {
    SCOPED_TRACE(K);
    InlinedVector<MLFloat16> a(M * K, MLFloat16(0.0f));
    InlinedVector<MLFloat16> expected(M * N);
    for (int64_t m = 0; m < M; ++m) {
      for (int64_t block = 0; block < K / 128; ++block) {
        const bool large = (m * (K / 128) + block) % 2 != 0;
        a[m * K + block * 128] = MLFloat16(large ? 64.0f : 0.5f);
        a[m * K + block * 128 + 127] = MLFloat16(large ? 127.0f : 1.0f);
      }
      for (int64_t n = 0; n < N; ++n) {
        expected[m * N + n] = a[m * K];
      }
    }
    // Select the first activation. A reduction across the whole subgroup would
    // mix the small and large blocks and quantize 0.5 to 1 instead of about 0.504.
    InlinedVector<uint8_t> weights(N * K / 2, 0x88);
    for (int64_t n = 0; n < N; ++n) {
      weights[n * K / 2] = 0x89;
    }
    InlinedVector<MLFloat16> scales(N * K / 32, MLFloat16(1.0f));
    OpTester test("MatMulNBits", 1, kMSDomain);
    test.AddAttribute<int64_t>("K", K);
    test.AddAttribute<int64_t>("N", N);
    test.AddAttribute<int64_t>("bits", 4);
    test.AddAttribute<int64_t>("block_size", 32);
    test.AddAttribute<int64_t>("accuracy_level", 4);
    test.AddInput<MLFloat16>("A", {M, K}, a.data(), a.size());
    test.AddInput<uint8_t>("B", {N, K / 32, 16}, weights.data(), weights.size(), true);
    test.AddInput<MLFloat16>("scales", {N, K / 32}, scales.data(), scales.size(), true);
    test.AddOutput<MLFloat16>("Y", {M, N}, expected.data(), expected.size());
    test.SetOutputAbsErr("Y", 0.01f);
    SessionOptions options;
    ASSERT_STATUS_OK(options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
    test.Config(options).ConfigEp(DefaultWebGpuExecutionProvider()).RunWithConfig();
  }
}

// At least four rows select the per-channel DP4A kernel, except on Qualcomm. Partial M and N tiles; FP32 covers
// padded blocks and bias.
TEST(WebGpuMatMulNBitsTest, DP4APerChannel) {
  for (int64_t bits : {4, 8}) {
    for (bool has_zero_points : {false, true}) {
      RunPerChannelTileTest(bits, 65, 80, 384, /*padded=*/false, has_zero_points, /*has_bias=*/false);
    }
  }
}

TEST(WebGpuMatMulNBitsTest, DP4APerChannelFloat32) {
  for (int64_t bits : {4, 8}) {
    for (bool padded : {false, true}) {
      for (bool has_zero_points : {false, true}) {
        RunPerChannelTileTest<float>(bits, 65, 80, 384, padded, has_zero_points, /*has_bias=*/true);
      }
    }
  }
}

// Padded blocks take the generic kernels when the per-channel kernel does not apply: fewer than four rows,
// narrow N with long K, or 2-bit weights.
TEST(WebGpuMatMulNBitsTest, DP4APerChannelFallback) {
  RunPerChannelTileTest<float>(8, 3, 80, 384, /*padded=*/true, /*has_zero_points=*/true, /*has_bias=*/true);
  RunPerChannelTileTest<float>(4, 65, 32, 3072, /*padded=*/true, /*has_zero_points=*/false, /*has_bias=*/true);
  RunPerChannelTileTest<float>(2, 65, 80, 384, /*padded=*/true, /*has_zero_points=*/true, /*has_bias=*/false);
}

// Weights equal to their zero point must give exactly 0, which requires correcting each 128-value block sum
// before f32 accumulation rounds it.
TEST(WebGpuMatMulNBitsTest, DP4APerChannelZeroPointCancellation) {
  constexpr int64_t batch_count = 2, M = 4, N = 64, K = 8192;
  std::vector<float> a(batch_count * M * K);
  for (size_t k = 0; k < a.size(); ++k) {
    a[k] = k % 128 == 0 ? 1.0f / 128.0f : 127.0f / 128.0f;
  }
  OpTester test("MatMulNBits", 1, kMSDomain);
  test.AddAttribute<int64_t>("K", K);
  test.AddAttribute<int64_t>("N", N);
  test.AddAttribute<int64_t>("bits", 8);
  test.AddAttribute<int64_t>("block_size", K);
  test.AddAttribute<int64_t>("accuracy_level", 4);
  test.AddInput<float>("A", {batch_count, M, K}, a);
  test.AddInput<uint8_t>("B", {N, 1, K}, std::vector<uint8_t>(N * K, 255), true);
  test.AddInput<float>("scales", {N, 1}, std::vector<float>(N, 0.125f), true);
  test.AddInput<uint8_t>("zero_points", {N, 1}, std::vector<uint8_t>(N, 255), true);
  test.AddOutput<float>("Y", {batch_count, M, N}, std::vector<float>(batch_count * M * N, 0.0f));
  SessionOptions options;
  ASSERT_STATUS_OK(options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
  test.Config(options).ConfigEp(DefaultWebGpuExecutionProvider()).RunWithConfig();
}

}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD) && !defined(DISABLE_CONTRIB_OPS)
