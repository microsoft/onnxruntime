// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#if !defined(ORT_MINIMAL_BUILD) && !defined(DISABLE_CONTRIB_OPS)

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "core/common/inlined_containers.h"
#include "core/common/span_utils.h"
#include "core/providers/webgpu/webgpu_context.h"
#include "core/session/onnxruntime_session_options_config_keys.h"
#include "test/common/tensor_op_test_utils.h"
#include "test/providers/provider_test_utils.h"
#include "test/util/include/default_providers.h"

namespace onnxruntime {
namespace test {
namespace {

// exact_activations: A is q * 2^-e per row with |q| <= 127, and every 128-value block holds the
// row's largest magnitude, so int8 quantization per row or per 128 values is lossless and FP32
// outputs get a tight tolerance. The weights and zero points span the whole range.
template <typename T = MLFloat16>
void RunMatMulNBitsTileTest(int64_t bits, int64_t M, int64_t N, int64_t K,
                            bool has_zero_points, bool has_bias, int64_t batch_count = 1,
                            int64_t block_size = 32, int64_t accuracy_level = 4, bool exact_activations = false) {
  constexpr bool is_fp16 = std::is_same_v<T, MLFloat16>;
  SCOPED_TRACE(testing::Message() << "bits=" << bits << ", M=" << M << ", N=" << N << ", K=" << K
                                  << ", block_size=" << block_size << ", zero_points=" << has_zero_points
                                  << ", bias=" << has_bias << ", batch_count=" << batch_count << ", fp16=" << is_fp16
                                  << ", accuracy_level=" << accuracy_level
                                  << ", exact_activations=" << exact_activations);

  auto provider = DefaultWebGpuExecutionProvider();
  ASSERT_NE(provider, nullptr);
  const auto& context = webgpu::WebGpuContextFactory::GetContext(provider->GetDeviceId());
  if (is_fp16 && !context.DeviceHasFeature(wgpu::FeatureName::ShaderF16)) {
    GTEST_SKIP() << "WebGPU adapter does not support shader-f16";
  }

  const int64_t blocks = (K + block_size - 1) / block_size;
  const int64_t values_per_byte = 8 / bits;
  const int64_t blob_size = block_size / values_per_byte;
  const int64_t zero_point_bytes = (blocks + values_per_byte - 1) / values_per_byte;
  const int32_t default_zero_point = 1 << (bits - 1);
  const int32_t max_weight = (1 << bits) - 1;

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
        const int32_t value = k % 128 == 0 ? ((m + k / 128) % 2 == 0 ? 127 : -127) : q[m * K + k];
        a_values[m * K + k] = static_cast<float>(value) * step;
      }
    }
  } else {
    a_values = random.Gaussian<float>(AsSpan({batch_count * M, K}), 0.0f, 0.25f);
  }
  const auto a = to_tensor_values(a_values);
  const auto weights = random.Uniform<int32_t>(AsSpan({N, K}), 0, exact_activations ? max_weight + 1 : max_weight);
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
      int32_t zero_point = default_zero_point;
      if (has_zero_points && !exact_activations) {
        zero_point = bits == 2 ? static_cast<int32_t>(scale_index % 4)
                               : default_zero_point + static_cast<int32_t>(scale_index % 5) - 2;
      } else if (has_zero_points) {
        // Spread over the whole range, including both ends.
        zero_point = scale_index % 4 == 1 ? max_weight : static_cast<int32_t>(scale_index * 37 % (max_weight + 1));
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
          static_cast<uint8_t>(max_weight << ((k % values_per_byte) * bits));
    }
  }

  InlinedVector<T> expected(batch_count * M * N);
  for (int64_t m = 0; m < batch_count * M; ++m) {
    for (int64_t n = 0; n < N; ++n) {
      double sum = 0.0;
      for (int64_t k = 0; k < K; ++k) {
        sum += to_float(a[m * K + k]) * dequantized_weights[n * K + k];
      }
      expected[m * N + n] = T(static_cast<float>(sum) + (has_bias ? to_float(bias[n]) : 0.0f));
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
  if (exact_activations && !is_fp16) {
    // Only f32 rounding remains. Some kernels accumulate FP16 outputs in f16, which needs the default tolerance.
    test.SetOutputAbsErr("Y", 0.001f);
    test.SetOutputRelErr("Y", 0.001f);
  } else if (!is_fp16) {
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

// block_size == K, or K padded up to the next power of two as the genai per-channel export emits.
int64_t PerChannelBlockSize(int64_t K, bool padded) {
  if (!padded) {
    return K;
  }
  int64_t block_size = 1;
  while (block_size < K) {
    block_size *= 2;
  }
  return block_size;
}

// Per-channel weights with quantization-exact activations.
template <typename T = MLFloat16>
void RunPerChannelTileTest(int64_t bits, int64_t M, int64_t N, int64_t K, bool padded, bool has_zero_points,
                           bool has_bias, int64_t batch_count = 1) {
  RunMatMulNBitsTileTest<T>(bits, M, N, K, has_zero_points, has_bias, batch_count, PerChannelBlockSize(K, padded),
                            /*accuracy_level=*/4, /*exact_activations=*/true);
}

// FP32 8-bit per-channel MatMulNBits with explicit A, B, scales and optional zero points.
void RunPerChannelInt8Test(int64_t M, int64_t N, int64_t K, int64_t block_size, gsl::span<const float> a,
                           gsl::span<const uint8_t> weights, gsl::span<const float> scales,
                           gsl::span<const uint8_t> zero_points) {
  SCOPED_TRACE(testing::Message() << "M=" << M << ", N=" << N << ", K=" << K << ", block_size=" << block_size
                                  << ", zero_points=" << !zero_points.empty());
  // Nonzero padding must not contribute to the logical K-element dot product.
  InlinedVector<uint8_t> packed_weights(N * block_size, 0xFF);
  for (int64_t n = 0; n < N; ++n) {
    std::copy_n(weights.begin() + n * K, K, packed_weights.begin() + n * block_size);
  }
  InlinedVector<float> expected(M * N);
  for (int64_t m = 0; m < M; ++m) {
    for (int64_t n = 0; n < N; ++n) {
      const int32_t zero_point = zero_points.empty() ? 128 : zero_points[n];
      double sum = 0.0;
      for (int64_t k = 0; k < K; ++k) {
        sum += static_cast<double>(a[m * K + k]) * (static_cast<int32_t>(weights[n * K + k]) - zero_point) * scales[n];
      }
      expected[m * N + n] = static_cast<float>(sum);
    }
  }

  OpTester test("MatMulNBits", 1, kMSDomain);
  test.AddAttribute<int64_t>("K", K);
  test.AddAttribute<int64_t>("N", N);
  test.AddAttribute<int64_t>("bits", 8);
  test.AddAttribute<int64_t>("block_size", block_size);
  test.AddAttribute<int64_t>("accuracy_level", 4);
  test.AddInput<float>("A", {M, K}, a.data(), a.size());
  test.AddInput<uint8_t>("B", {N, 1, block_size}, packed_weights.data(), packed_weights.size(), true);
  test.AddInput<float>("scales", {N, 1}, scales.data(), scales.size(), true);
  if (!zero_points.empty()) {
    test.AddInput<uint8_t>("zero_points", {N, 1}, zero_points.data(), zero_points.size(), true);
  }
  test.AddOutput<float>("Y", {M, N}, expected.data(), expected.size());
  test.SetOutputAbsErr("Y", 0.001f);
  test.SetOutputRelErr("Y", 0.001f);
  SessionOptions options;
  ASSERT_STATUS_OK(options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
  test.Config(options).ConfigEp(DefaultWebGpuExecutionProvider()).RunWithConfig();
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

// At least four rows select the per-channel DP4A kernel, except on Qualcomm.
TEST(WebGpuMatMulNBitsTest, DP4APerChannel) {
  for (int64_t bits : {4, 8}) {
    for (bool padded : {false, true}) {
      for (bool has_zero_points : {false, true}) {
        // Partial M and N tiles, bias, and 3D activations.
        RunPerChannelTileTest(bits, 65, 80, 384, padded, has_zero_points, /*has_bias=*/false);
        RunPerChannelTileTest(bits, 33, 64, 640, padded, has_zero_points, /*has_bias=*/true, /*batch_count=*/2);
      }
    }
  }
}

TEST(WebGpuMatMulNBitsTest, DP4APerChannelFloat32) {
  for (int64_t bits : {4, 8}) {
    for (bool padded : {false, true}) {
      for (bool has_zero_points : {false, true}) {
        RunPerChannelTileTest<float>(bits, 65, 80, 384, padded, has_zero_points, /*has_bias=*/true);
        // A long K, checked where the tolerance stays tight.
        RunPerChannelTileTest<float>(bits, 130, 144, 3072, padded, has_zero_points, /*has_bias=*/true);
      }
    }
  }
}

// Shapes that skip the per-channel kernel: fewer than four rows (K-parallel DP4A for FP32) or
// narrow N with long K. Padded blocks then take the generic kernels.
TEST(WebGpuMatMulNBitsTest, DP4APerChannelFallback) {
  for (bool padded : {false, true}) {
    for (int64_t M : {1, 3}) {
      RunPerChannelTileTest(8, M, 80, 384, padded, /*has_zero_points=*/true, /*has_bias=*/true);
      RunPerChannelTileTest<float>(8, M, 80, 384, padded, /*has_zero_points=*/true, /*has_bias=*/true);
      RunPerChannelTileTest<float>(4, M, 80, 384, padded, /*has_zero_points=*/false, /*has_bias=*/false);
    }
    RunPerChannelTileTest<float>(4, 65, 32, 3072, padded, /*has_zero_points=*/false, /*has_bias=*/true);
  }
}

// The int32 sum holds 127 * 255 * K up to K = 65536. Rows and columns alternate the sign of the
// largest products; a longer K must take another kernel instead of overflowing.
TEST(WebGpuMatMulNBitsTest, DP4APerChannelLongK) {
  constexpr int64_t M = 4, N = 48;
  for (int64_t K : {65536, 66432}) {
    std::vector<float> a(M * K);
    for (int64_t m = 0; m < M; ++m) {
      std::fill_n(a.begin() + m * K, K, m % 2 == 0 ? 1.0f : -1.0f);
    }
    std::vector<uint8_t> weights(N * K);
    std::vector<uint8_t> zero_points(N);
    for (int64_t n = 0; n < N; ++n) {
      std::fill_n(weights.begin() + n * K, K, static_cast<uint8_t>(n % 2 == 0 ? 255 : 0));
      zero_points[n] = static_cast<uint8_t>(n % 2 == 0 ? 0 : 255);
    }
    const std::vector<float> scales(N, 1.0f / 256.0f);
    for (bool padded : {false, true}) {
      RunPerChannelInt8Test(M, N, K, PerChannelBlockSize(K, padded), a, weights, scales, zero_points);
    }
  }
}

// A scales of 2^100 and B scales of 2^-100, plus an all-zero row. Larger A scales may overflow:
// with Dawn's d3d_disable_ieee_strictness the compiler may multiply the int32 sum by the A scale first.
TEST(WebGpuMatMulNBitsTest, DP4APerChannelExtremeScales) {
  constexpr int64_t M = 4, N = 16, K = 384;
  RandomValueGenerator random{1234};
  const auto q = random.Uniform<int32_t>(AsSpan({M, K}), -127, 128);
  std::vector<float> a(M * K, 0.0f);
  for (int64_t m = 0; m + 1 < M; ++m) {
    for (int64_t k = 0; k < K; ++k) {
      a[m * K + k] = std::ldexp(static_cast<float>(k % 128 == 0 ? 127 : q[m * K + k]), 100);
    }
  }
  const auto w = random.Uniform<int32_t>(AsSpan({N, K}), 0, 256);
  std::vector<uint8_t> weights(w.size());
  std::transform(w.begin(), w.end(), weights.begin(), [](int32_t value) { return static_cast<uint8_t>(value); });
  const std::vector<float> scales(N, std::ldexp(1.0f, -100));
  for (bool padded : {false, true}) {
    RunPerChannelInt8Test(M, N, K, PerChannelBlockSize(K, padded), a, weights, scales, {});
  }
}

}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD) && !defined(DISABLE_CONTRIB_OPS)
