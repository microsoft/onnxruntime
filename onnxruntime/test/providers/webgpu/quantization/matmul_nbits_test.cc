// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#if !defined(ORT_MINIMAL_BUILD) && !defined(DISABLE_CONTRIB_OPS)

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string_view>
#include <type_traits>
#include <utility>

#include "gtest/gtest.h"

#include "core/common/inlined_containers.h"
#include "core/common/span_utils.h"
#include "core/providers/webgpu/webgpu_context.h"
#include "core/providers/webgpu/program_manager.h"
#include "core/session/onnxruntime_session_options_config_keys.h"
#include "test/common/tensor_op_test_utils.h"
#include "test/providers/provider_test_utils.h"
#include "test/util/include/default_providers.h"

namespace onnxruntime {
namespace test {
namespace {

template <typename T = MLFloat16>
void RunMatMulNBitsTileTest(int64_t bits, int64_t M, int64_t N, int64_t K,
                            bool has_zero_points, bool has_bias, int64_t batch_count = 1,
                            int64_t block_size = 32, int64_t accuracy_level = 4) {
  SCOPED_TRACE(testing::Message() << "bits=" << bits << ", M=" << M << ", N=" << N << ", K=" << K
                                  << ", block_size=" << block_size << ", zero_points=" << has_zero_points
                                  << ", bias=" << has_bias);

  auto provider = DefaultWebGpuExecutionProvider();
  ASSERT_NE(provider, nullptr);
  const auto& context = webgpu::WebGpuContextFactory::GetContext(provider->GetDeviceId());
  if constexpr (std::is_same_v<T, MLFloat16>) {
    if (!context.DeviceHasFeature(wgpu::FeatureName::ShaderF16)) {
      GTEST_SKIP() << "WebGPU adapter does not support shader-f16";
    }
  }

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
  const auto a = to_tensor_values(random.Gaussian<float>(AsSpan({batch_count * M, K}), 0.0f, 0.25f));
  const auto weights = random.Uniform<int32_t>(AsSpan({N, K}), 0, (1 << bits) - 1);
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
      scales[scale_index] = T(static_cast<float>(1 + scale_index % 4) / scale_divisor);
      const int32_t zero_point = has_zero_points
                                     ? (bits == 2 ? static_cast<int32_t>(scale_index % 4)
                                                  : default_zero_point + static_cast<int32_t>(scale_index % 5) - 2)
                                     : default_zero_point;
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
  test.AddInput<T>("scales", {N, blocks}, scales.data(), scales.size(), true);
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
  test.Config(options).ConfigEp(std::move(provider)).RunWithConfig();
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
  };
  constexpr int64_t batch_count = 2;
  constexpr int64_t N = 16;
  constexpr int64_t K = 256;
  for (const Case test_case : {Case{2, 1, 32, false, true},
                               Case{2, 1, 96, false, false},
                               Case{2, 2, K * N, true, false},
                               Case{4, 3, 32, false, true},
                               Case{4, 8, 32, false, true},
                               Case{8, 2, 64, false, false},
                               Case{8, 2, K * N, true, true},
                               Case{4, 2, K * N, true, false}}) {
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
    ASSERT_STATUS_OK(options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
    test.Config(options).ConfigEp(DefaultWebGpuExecutionProvider()).RunWithConfig();
  }
}

TEST(WebGpuMatMulNBitsTest, FusedMlpDP4ANormalizedDispatch) {
  auto provider = DefaultWebGpuExecutionProvider();
  ASSERT_NE(provider, nullptr);
  const auto& context = webgpu::WebGpuContextFactory::GetContext(provider->GetDeviceId());
  if (!context.DeviceHasFeature(wgpu::FeatureName::Subgroups) ||
      context.AdapterInfo().vendor == std::string_view{"apple"}) {
    GTEST_SKIP() << "Requires the DP4A path";
  }

  constexpr int64_t batch_count = 2;
  constexpr int64_t M = 2;
  constexpr int64_t K = 128;
  constexpr int64_t block_size = 32;
  const uint32_t limit = context.DeviceLimits().maxComputeWorkgroupsPerDimension;
  uint32_t N = ((limit / 16u) + 1u) * 16u;
  uint32_t physical_x = N, physical_y = 1, physical_z = 1;
  ASSERT_STATUS_OK(webgpu::detail::NormalizeDispatchGroupSize(physical_x, physical_y, physical_z, limit));
  if (static_cast<uint64_t>(physical_x) * physical_y * physical_z == N) {
    N += 16;
    physical_x = N;
    physical_y = physical_z = 1;
    ASSERT_STATUS_OK(webgpu::detail::NormalizeDispatchGroupSize(physical_x, physical_y, physical_z, limit));
  }
  ASSERT_GT(static_cast<uint64_t>(physical_x) * physical_y * physical_z, N);

  InlinedVector<float> a(batch_count * M * K, 1.0f);
  InlinedVector<uint8_t> weights(N * K / 2, 0x88);
  InlinedVector<float> scales(N * K / block_size, 1.0f);
  InlinedVector<float> gate_bias(N, 1.0f);
  InlinedVector<float> up_bias(N, 2.0f);
  InlinedVector<float> expected(batch_count * M * N, 2.0f / (1.0f + std::exp(-1.0f)));

  OpTester test("MatMulNBitsMlp", 1, kMSDomain);
  test.AddAttribute<int64_t>("K", K);
  test.AddAttribute<int64_t>("N", N);
  test.AddAttribute<int64_t>("bits", 4);
  test.AddAttribute<int64_t>("block_size", block_size);
  test.AddAttribute<int64_t>("accuracy_level", 4);
  test.AddAttribute<std::string>("activation", "silu");
  test.AddInput<float>("A", {batch_count, M, K}, a.data(), a.size());
  test.AddOptionalInputEdge<float>();
  test.AddOptionalInputEdge<float>();
  test.AddInput<uint8_t>("gate_B", {N, K / block_size, block_size / 2}, weights.data(), weights.size(), true);
  test.AddInput<float>("gate_scales", {N, K / block_size}, scales.data(), scales.size(), true);
  test.AddInput<float>("gate_bias", {N}, gate_bias, true);
  test.AddInput<uint8_t>("up_B", {N, K / block_size, block_size / 2}, weights.data(), weights.size(), true);
  test.AddInput<float>("up_scales", {N, K / block_size}, scales.data(), scales.size(), true);
  test.AddInput<float>("up_bias", {N}, up_bias, true);
  test.AddOutput<float>("Y", {batch_count, M, N}, expected.data(), expected.size());
  test.SetOutputAbsErr("Y", 0.001f);
  SessionOptions options;
  ASSERT_STATUS_OK(options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
  test.Config(options).ConfigEp(DefaultWebGpuExecutionProvider()).RunWithConfig();
}

void RunFusedDP4ACacheAcrossK(bool qkv) {
  auto provider = DefaultWebGpuExecutionProvider();
  ASSERT_NE(provider, nullptr);
  const auto& context = webgpu::WebGpuContextFactory::GetContext(provider->GetDeviceId());
  if (!context.DeviceHasFeature(wgpu::FeatureName::Subgroups) ||
      context.AdapterInfo().vendor == std::string_view{"apple"} ||
      (qkv && context.DeviceLimits().maxStorageBuffersPerShaderStage < 10)) {
    GTEST_SKIP() << "Requires the fused DP4A path";
  }

  constexpr int64_t N = 16;
  constexpr int64_t block_size = 32;
  // Reuse the same shader across different K, including a partial final 2048-value tile.
  for (int64_t K : {128, 256, 1024, 1152, 2048, 2176, 4096}) {
    SCOPED_TRACE(testing::Message() << "K=" << K);
    InlinedVector<float> a(K, 1.0f);
    InlinedVector<float> norm_scale(K, 1.0f);
    InlinedVector<uint8_t> weights(N * K / 2, 0x98);
    InlinedVector<float> scales(N * K / block_size, 1.0f / static_cast<float>(K));
    InlinedVector<float> expected(N, qkv ? 0.5f : 0.25f / (1.0f + std::exp(-0.5f)));
    SessionOptions options;
    ASSERT_STATUS_OK(options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));

    if (qkv) {
      OpTester test("MatMulNBitsQkv", 1, kMSDomain);
      test.AddAttribute<int64_t>("K", K);
      test.AddAttribute<int64_t>("Nq", N);
      test.AddAttribute<int64_t>("Nkv", N);
      test.AddAttribute<int64_t>("bits", 4);
      test.AddAttribute<int64_t>("block_size", block_size);
      test.AddAttribute<int64_t>("accuracy_level", 4);
      test.AddInput<float>("A", {1, 1, K}, a.data(), a.size());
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
        test.AddOutput<float>(name, {1, 1, N}, expected.data(), expected.size());
        test.SetOutputAbsErr(name, 0.001f);
      }
      test.Config(options).ConfigEp(DefaultWebGpuExecutionProvider()).RunWithConfig();
    } else {
      OpTester test("MatMulNBitsMlp", 1, kMSDomain);
      test.AddAttribute<int64_t>("K", K);
      test.AddAttribute<int64_t>("N", N);
      test.AddAttribute<int64_t>("bits", 4);
      test.AddAttribute<int64_t>("block_size", block_size);
      test.AddAttribute<int64_t>("accuracy_level", 4);
      test.AddAttribute<std::string>("activation", "silu");
      test.AddInput<float>("A", {1, 1, K}, a.data(), a.size());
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
      test.AddOutput<float>("Y", {1, 1, N}, expected.data(), expected.size());
      test.SetOutputAbsErr("Y", 0.001f);
      test.Config(options).ConfigEp(DefaultWebGpuExecutionProvider()).RunWithConfig();
    }
  }
}

TEST(WebGpuMatMulNBitsTest, FusedQkvDP4ACacheAcrossK) { RunFusedDP4ACacheAcrossK(true); }
TEST(WebGpuMatMulNBitsTest, FusedMlpDP4ACacheAcrossK) { RunFusedDP4ACacheAcrossK(false); }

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
  if (!context.DeviceHasFeature(wgpu::FeatureName::ShaderF16) ||
      !context.DeviceHasFeature(wgpu::FeatureName::Subgroups) ||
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

}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD) && !defined(DISABLE_CONTRIB_OPS)
