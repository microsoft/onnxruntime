// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#if !defined(ORT_MINIMAL_BUILD) && !defined(DISABLE_CONTRIB_OPS)

#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <mutex>
#include <random>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

#include "gtest/gtest.h"

#include "core/common/inlined_containers.h"
#include "core/common/logging/severity.h"
#include "core/providers/webgpu/math/subgroup_matrix_config.h"
#include "core/providers/webgpu/webgpu_context.h"
#include "core/providers/webgpu/webgpu_provider_options.h"
#include "core/session/onnxruntime_session_options_config_keys.h"
#include "test/providers/provider_test_utils.h"
#include "test/util/include/asserts.h"
#include "test/util/include/default_providers.h"

namespace onnxruntime {
namespace test {
namespace {

void RunFloat16NarrowDP4AAccumulationTest(int64_t bits) {
  ConfigOptions config_options;
  ASSERT_STATUS_OK(config_options.AddConfigEntry(webgpu::options::kEnableMatmulFp32Accumulation,
                                                 webgpu::options::kEnableMatmulFp32Accumulation_OFF));
  auto provider = WebGpuExecutionProviderWithOptions(config_options);
  if (!provider) {
    GTEST_SKIP() << "WebGPU execution provider is unavailable.";
  }
  const auto& context = webgpu::WebGpuContextFactory::GetContext(provider->GetDeviceId());
  if (!context.DeviceHasFeature(wgpu::FeatureName::ShaderF16)) {
    GTEST_SKIP() << "WebGPU adapter does not support shader-f16.";
  }
  // Match DP4A dispatch: Apple adapters deliberately use other MatMulNBits paths.
  if (!context.DeviceHasFeature(wgpu::FeatureName::Subgroups) ||
      context.AdapterInfo().vendor == std::string_view{"apple"}) {
    GTEST_SKIP() << "WebGPU DP4A path is unavailable.";
  }

  // N=32 excludes subgroup-matrix dispatch. M=4 and K=4096 select the narrow
  // K-parallel DP4A path, including its unconditional FP32 accumulation.
  constexpr int64_t M = 4, N = 32, K = 4096, block_size = 32;
  constexpr int64_t blocks = K / block_size;
  const int64_t values_per_byte = 8 / bits;
  const int64_t blob_size = block_size / values_per_byte;
  const int32_t zero_point = 1 << (bits - 1);
  InlinedVector<MLFloat16> a(M * K);
  InlinedVector<uint8_t> packed_weights(N * blocks * blob_size, 0);
  InlinedVector<MLFloat16> scales(N * blocks, MLFloat16(16.0f));
  InlinedVector<MLFloat16> expected(M * N);

  // +/-127 quantizes exactly with activation scale 1. Each 32-element block
  // contributes +/-65024, which fits FP16, but the first two K iterations sum
  // to +/-130048. Later blocks cancel that sum; one omitted negative weight
  // leaves exactly +/-2032. FP16 partial sums overflow before cancellation.
  for (int64_t m = 0; m < M; ++m) {
    const float sign = m % 2 == 0 ? 1.0f : -1.0f;
    for (int64_t k = 0; k < K; ++k) {
      a[m * K + k] = MLFloat16(sign * 127.0f);
    }
    for (int64_t n = 0; n < N; ++n) {
      expected[m * N + n] = MLFloat16(sign * 2032.0f);
    }
  }
  for (int64_t n = 0; n < N; ++n) {
    for (int64_t k = 0; k < K; ++k) {
      const int32_t weight = k == K - 1 ? 0 : (k < K / 2 ? 1 : -1);
      const auto quantized = static_cast<uint8_t>(zero_point + weight);
      packed_weights[(n * K + k) / values_per_byte] |=
          static_cast<uint8_t>(quantized << ((k % values_per_byte) * bits));
    }
  }

  OpTester test("MatMulNBits", 1, kMSDomain);
  test.AddAttribute<int64_t>("K", K);
  test.AddAttribute<int64_t>("N", N);
  test.AddAttribute<int64_t>("bits", bits);
  test.AddAttribute<int64_t>("block_size", block_size);
  test.AddAttribute<int64_t>("accuracy_level", 4);
  test.AddInput<MLFloat16>("A", {M, K}, a.data(), a.size());
  test.AddInput<uint8_t>("B", {N, blocks, blob_size}, packed_weights.data(), packed_weights.size(), true);
  test.AddInput<MLFloat16>("scales", {N, blocks}, scales.data(), scales.size(), true);
  test.AddOutput<MLFloat16>("Y", {M, N}, expected.data(), expected.size());
  test.SetOutputAbsErr("Y", 0.0f);
  test.SetOutputRelErr("Y", 0.0f);

  SessionOptions options;
  options.use_per_session_threads = false;
  ASSERT_STATUS_OK(options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
  test.Config(options).ConfigEp(std::move(provider)).RunWithConfig();
}

// A MatMulNBits case with one quantization block per column. The block is K wide unless block_size is given; a
// wider block is padded with values that would change the result if they were read. Each entry of
// expected_dispatches must appear in the logged dispatch sizes of the int8 kernel, e.g. "(1, 7, 1)". Nonzero storage
// limits lower those of the device, and expect_int8_kernel says whether the int8 kernel must run or must not.
struct PerChannelInt8TestCase {
  int64_t bits;
  int64_t M;
  int64_t N;
  int64_t K;
  int64_t block_size = 0;
  bool has_zero_points = false;
  bool has_bias = false;
  InlinedVector<std::string_view> expected_dispatches = {};
  uint64_t max_storage_buffer_binding_size = 0;
  uint32_t max_storage_buffers_per_shader_stage = 0;
  bool expect_int8_kernel = true;
};

// Runs a PerChannelInt8TestCase. Zero points, if any, include 0 and the largest quantized value.
template <typename T>
void RunPerChannelSubgroupMatrixInt8Test(const PerChannelInt8TestCase& test_case) {
  const int64_t bits = test_case.bits;
  const int64_t M = test_case.M;
  const int64_t N = test_case.N;
  const int64_t K = test_case.K;
  const int64_t block_size = test_case.block_size == 0 ? K : test_case.block_size;
  const bool has_zero_points = test_case.has_zero_points;
  const bool has_bias = test_case.has_bias;

  std::unique_ptr<IExecutionProvider> provider;
  if (test_case.max_storage_buffer_binding_size == 0 && test_case.max_storage_buffers_per_shader_stage == 0) {
    provider = DefaultWebGpuExecutionProvider();
  } else {
    ConfigOptions config_options;
    if (test_case.max_storage_buffers_per_shader_stage != 0) {
      const auto default_provider = DefaultWebGpuExecutionProvider();
      if (!default_provider || webgpu::WebGpuContextFactory::GetContext(default_provider->GetDeviceId())
                                       .DeviceLimits()
                                       .maxStorageBuffersPerShaderStage <
                                   test_case.max_storage_buffers_per_shader_stage) {
        GTEST_SKIP() << "Needs " << test_case.max_storage_buffers_per_shader_stage
                     << " storage buffers per shader stage.";
      }
      ASSERT_STATUS_OK(config_options.AddConfigEntry(
          webgpu::options::kMaxStorageBuffersPerShaderStage,
          std::to_string(test_case.max_storage_buffers_per_shader_stage).c_str()));
    }
    provider = WebGpuExecutionProviderWithTestOptions(
        config_options, {.max_storage_buffer_binding_size = test_case.max_storage_buffer_binding_size});
  }
  if (!provider) {
    GTEST_SKIP() << "WebGPU execution provider is unavailable.";
  }
  const auto& context = webgpu::WebGpuContextFactory::GetContext(provider->GetDeviceId());
  if (std::is_same_v<T, MLFloat16> && !context.DeviceHasFeature(wgpu::FeatureName::ShaderF16)) {
    GTEST_SKIP() << "WebGPU adapter does not support shader-f16.";
  }
  constexpr auto kI8 = wgpu::SubgroupMatrixComponentType::I8;
  constexpr auto kI32 = wgpu::SubgroupMatrixComponentType::I32;
  const auto& adapter = context.AdapterInfo();
  const auto& device_configs = context.SubgroupMatrixConfigs();
  const auto config = webgpu::detail::SelectSubgroupMatrixConfigFromAdapterConfigs(
      {device_configs.configs, device_configs.configCount},
      adapter.subgroupMinSize, adapter.subgroupMaxSize,
      context.DeviceHasFeature(wgpu::FeatureName::SubgroupSizeControl),
      {{kI8, kI32, 8, 16, 32, 32, true}});
  if (!context.DeviceHasFeature(wgpu::FeatureName::ChromiumExperimentalSubgroupMatrix) || !config.has_value() ||
      !context.DeviceHasFeature(wgpu::FeatureName::Subgroups) ||
      !context.Instance().HasWGSLLanguageFeature(wgpu::WGSLLanguageFeatureName::SubgroupId)) {
    GTEST_SKIP() << "Requires the int8 8x16x32 subgroup-matrix configuration and subgroup_id.";
  }

  const int64_t values_per_byte = 8 / bits;
  const int64_t blob_size = block_size / values_per_byte;
  const int64_t quantized_range = int64_t{1} << bits;
  // Random weights and zero points, so that no column or K offset repeats them. The raw output of std::mt19937 is
  // the same on every platform.
  std::mt19937 rng(42);
  // One zero point per column, in the low bits of its own byte. Without zero points, the default applies.
  InlinedVector<uint8_t> zero_points(static_cast<size_t>(N), static_cast<uint8_t>(quantized_range / 2));
  if (has_zero_points) {
    for (int64_t n = 0; n < N; ++n) {
      const int64_t random = static_cast<int64_t>(rng() % quantized_range);
      zero_points[n] = static_cast<uint8_t>(n % 4 == 1 ? quantized_range - 1 : (n % 4 == 3 ? 0 : random));
    }
  }
  InlinedVector<int32_t> a_values(static_cast<size_t>(M * K));
  InlinedVector<int32_t> weights(static_cast<size_t>(N * K));
  InlinedVector<T> a(static_cast<size_t>(M * K));
  InlinedVector<uint8_t> packed_weights(static_cast<size_t>(N * blob_size), 0);
  for (int64_t n = 0; n < N; ++n) {
    for (int64_t byte = K / values_per_byte; byte < blob_size; ++byte) {
      packed_weights[n * blob_size + byte] = 0xA5;
    }
  }
  InlinedVector<T> scales(static_cast<size_t>(N));
  InlinedVector<T> bias(static_cast<size_t>(N));
  InlinedVector<T> expected(static_cast<size_t>(M * N));

  // Integer activations with +/-127 in each row quantize to int8 losslessly, also after scaling row m by
  // 2^-(m % 5). Its activation scale is then 2^-(m % 5), which differs from that of the neighboring rows and of
  // the rows a segment away in the segmented tests. Row 1 is all zeros and has scale 0.
  const auto row_scale = [](int64_t m) { return std::ldexp(1.0f, -static_cast<int>(m % 5)); };
  for (int64_t m = 0; m < M; ++m) {
    for (int64_t k = 0; k < K; ++k) {
      int32_t value = static_cast<int32_t>((m * 7 + k * 13) % 253) - 126;
      if (k == m % K) {
        value = m % 2 == 0 ? 127 : -127;
      }
      if (m == 1) {
        value = 0;
      }
      a_values[m * K + k] = value;
      a[m * K + k] = T(static_cast<float>(value) * row_scale(m));
    }
  }
  for (int64_t n = 0; n < N; ++n) {
    for (int64_t k = 0; k < K; ++k) {
      const auto quantized = static_cast<int32_t>(rng() % quantized_range);
      weights[n * K + k] = quantized - zero_points[n];
      packed_weights[n * blob_size + k / values_per_byte] |=
          static_cast<uint8_t>(quantized << ((k % values_per_byte) * bits));
    }
  }
  // Power-of-two scales keep the expected values exact in FP32.
  for (int64_t n = 0; n < N; ++n) {
    const float scale = 1.0f / static_cast<float>(128 << (n % 3));
    const float bias_value = has_bias ? static_cast<float>(n % 5 - 2) * 0.5f : 0.0f;
    scales[n] = T(scale);
    bias[n] = T(bias_value);
    for (int64_t m = 0; m < M; ++m) {
      int64_t sum = 0;
      for (int64_t k = 0; k < K; ++k) {
        sum += a_values[m * K + k] * weights[n * K + k];
      }
      expected[m * N + n] = T(static_cast<float>(sum) * row_scale(m) * scale + bias_value);
    }
  }

  OpTester test("MatMulNBits", 1, kMSDomain);
  test.AddAttribute<int64_t>("K", K);
  test.AddAttribute<int64_t>("N", N);
  test.AddAttribute<int64_t>("bits", bits);
  test.AddAttribute<int64_t>("block_size", block_size);
  test.AddAttribute<int64_t>("accuracy_level", 4);
  test.AddInput<T>("A", {M, K}, a.data(), a.size());
  test.AddInput<uint8_t>("B", {N, 1, blob_size}, packed_weights.data(), packed_weights.size(), true);
  test.AddInput<T>("scales", {N, 1}, scales.data(), scales.size(), true);
  if (has_zero_points) {
    test.AddInput<uint8_t>("zero_points", {N, 1}, zero_points.data(), zero_points.size(), true);
  } else if (has_bias) {
    test.AddOptionalInputEdge<uint8_t>();  // zero_points
  }
  if (has_bias) {
    test.AddOptionalInputEdge<int32_t>();  // g_idx
    test.AddInput<T>("bias", {N}, bias.data(), bias.size(), true);
  }
  test.AddOutput<T>("Y", {M, N}, expected.data(), expected.size());

  struct DispatchLog {
    std::mutex mutex;
    std::string all_programs;
    std::string int8_programs;
  } dispatch_log;

  SessionOptions options;
  options.use_per_session_threads = false;
  options.session_log_severity_level = static_cast<int>(logging::Severity::kINFO);
  options.user_logging_param = &dispatch_log;
  options.user_logging_function = [](void* param, OrtLoggingLevel, const char*, const char*,
                                     const char*, const char* message) {
    if (message == nullptr) {
      return;
    }
    const std::string_view text{message};
    if (text.find("Starting program \"") != 0) {
      return;
    }
    auto& log = *static_cast<DispatchLog*>(param);
    std::lock_guard lock{log.mutex};
    log.all_programs.append(text);
    log.all_programs.push_back('\n');
    if (text.find("SubgroupMatrixMatMulNBitsInt8") != std::string_view::npos) {
      log.int8_programs.append(text);
      log.int8_programs.push_back('\n');
    }
  };
  ASSERT_STATUS_OK(options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
  // The dispatch assertion prevents a fallback kernel from hiding failures in the int8 kernel.
  test.Config(options).ConfigEp(std::move(provider)).RunWithConfig();
  EXPECT_EQ(dispatch_log.int8_programs.empty(), !test_case.expect_int8_kernel) << dispatch_log.all_programs;
  for (std::string_view dispatch : test_case.expected_dispatches) {
    EXPECT_NE(dispatch_log.int8_programs.find(dispatch), std::string::npos)
        << dispatch << '\n'
        << dispatch_log.int8_programs;
  }
}

// The int8 kernel splits large M into several dispatches only on Intel adapters.
bool IsIntelWebGpuAdapter() {
  auto provider = DefaultWebGpuExecutionProvider();
  if (!provider) {
    return false;
  }
  const auto& context = webgpu::WebGpuContextFactory::GetContext(provider->GetDeviceId());
  return context.AdapterInfo().vendor == std::string_view{"intel"};
}

}  // namespace

TEST(WebGpuMatMulNBitsTest, Float16_Int2_NarrowDP4AAccumulation) {
  RunFloat16NarrowDP4AAccumulationTest(2);
}

TEST(WebGpuMatMulNBitsTest, Float16_Int4_NarrowDP4AAccumulation) {
  RunFloat16NarrowDP4AAccumulationTest(4);
}

TEST(WebGpuMatMulNBitsTest, Float16_Int8_NarrowDP4AAccumulation) {
  RunFloat16NarrowDP4AAccumulationTest(8);
}

// M and N span two workgroup tiles each (128x64 for M > 64), with partial last tiles.
TEST(WebGpuMatMulNBitsTest, Float16_Int8_PerChannelSubgroupMatrixInt8) {
  RunPerChannelSubgroupMatrixInt8Test<MLFloat16>({.bits = 8,
                                                  .M = 200,
                                                  .N = 80,
                                                  .K = 128,
                                                  .expected_dispatches = {"(2, 2, 1)"}});
}

TEST(WebGpuMatMulNBitsTest, Float16_Int4_PerChannelSubgroupMatrixInt8) {
  RunPerChannelSubgroupMatrixInt8Test<MLFloat16>({.bits = 4,
                                                  .M = 200,
                                                  .N = 80,
                                                  .K = 128,
                                                  .expected_dispatches = {"(2, 2, 1)"}});
}

TEST(WebGpuMatMulNBitsTest, Float32_Int8_PerChannelSubgroupMatrixInt8Bias) {
  RunPerChannelSubgroupMatrixInt8Test<float>({.bits = 8,
                                              .M = 200,
                                              .N = 80,
                                              .K = 128,
                                              .has_bias = true,
                                              .expected_dispatches = {"(2, 2, 1)"}});
}

// Targets the 64x64 tile that M <= 64 selects, with a partial M-tile. The 128x64 tile would have the same
// dispatch size, so the tile is not asserted.
TEST(WebGpuMatMulNBitsTest, Float16_Int8_PerChannelSubgroupMatrixInt8SmallM) {
  RunPerChannelSubgroupMatrixInt8Test<MLFloat16>({.bits = 8, .M = 50, .N = 80, .K = 128});
}

// The WebGPU EP accepts a block_size that is not a power of two. K = 96 runs 32-element K steps,
// K = 192 runs 64-element K steps.
TEST(WebGpuMatMulNBitsTest, Float16_Int8_PerChannelSubgroupMatrixInt8NonPowerOfTwoK) {
  RunPerChannelSubgroupMatrixInt8Test<MLFloat16>({.bits = 8, .M = 8, .N = 16, .K = 96, .has_bias = true});
  RunPerChannelSubgroupMatrixInt8Test<MLFloat16>({.bits = 8, .M = 8, .N = 16, .K = 192, .has_bias = true});
}

TEST(WebGpuMatMulNBitsTest, Float16_Int4_PerChannelSubgroupMatrixInt8NonPowerOfTwoK) {
  RunPerChannelSubgroupMatrixInt8Test<MLFloat16>({.bits = 4, .M = 8, .N = 16, .K = 96, .has_bias = true});
  RunPerChannelSubgroupMatrixInt8Test<MLFloat16>({.bits = 4, .M = 8, .N = 16, .K = 192, .has_bias = true});
}

// One block per column padded to the next power of two (K = 96 -> 128, K = 192 -> 256, K = 2560 -> 4096),
// as some exporters emit for CPU EP compatibility.
TEST(WebGpuMatMulNBitsTest, Float16_Int8_PerChannelSubgroupMatrixInt8PaddedBlock) {
  RunPerChannelSubgroupMatrixInt8Test<MLFloat16>({.bits = 8,
                                                  .M = 200,
                                                  .N = 80,
                                                  .K = 96,
                                                  .block_size = 128,
                                                  .has_bias = true,
                                                  .expected_dispatches = {"(2, 2, 1)"}});
  RunPerChannelSubgroupMatrixInt8Test<MLFloat16>({.bits = 8, .M = 8, .N = 16, .K = 192, .block_size = 256});
}

TEST(WebGpuMatMulNBitsTest, Float16_Int4_PerChannelSubgroupMatrixInt8PaddedBlock) {
  RunPerChannelSubgroupMatrixInt8Test<MLFloat16>({.bits = 4,
                                                  .M = 200,
                                                  .N = 80,
                                                  .K = 96,
                                                  .block_size = 128,
                                                  .has_bias = true,
                                                  .expected_dispatches = {"(2, 2, 1)"}});
}

TEST(WebGpuMatMulNBitsTest, Float32_PerChannelSubgroupMatrixInt8PaddedBlockLongK) {
  for (int64_t bits : {8, 4}) {
    RunPerChannelSubgroupMatrixInt8Test<float>({.bits = bits,
                                                .M = 130,
                                                .N = 40,
                                                .K = 2560,
                                                .block_size = 4096,
                                                .expected_dispatches = {"(1, 2, 1)"}});
  }
}

// 4-bit zero points are subtracted while B is staged, 8-bit zero points at write-out with the row sums of A.
// N = 37 ends the zero points in a partial word.
TEST(WebGpuMatMulNBitsTest, Float16_Int8_PerChannelSubgroupMatrixInt8ZeroPoints) {
  RunPerChannelSubgroupMatrixInt8Test<MLFloat16>({.bits = 8,
                                                  .M = 200,
                                                  .N = 80,
                                                  .K = 128,
                                                  .has_zero_points = true,
                                                  .expected_dispatches = {"(2, 2, 1)"}});
  RunPerChannelSubgroupMatrixInt8Test<MLFloat16>({.bits = 8,
                                                  .M = 8,
                                                  .N = 37,
                                                  .K = 192,
                                                  .has_zero_points = true,
                                                  .has_bias = true});
}

TEST(WebGpuMatMulNBitsTest, Float16_Int4_PerChannelSubgroupMatrixInt8ZeroPoints) {
  RunPerChannelSubgroupMatrixInt8Test<MLFloat16>({.bits = 4,
                                                  .M = 200,
                                                  .N = 80,
                                                  .K = 128,
                                                  .has_zero_points = true,
                                                  .expected_dispatches = {"(2, 2, 1)"}});
  RunPerChannelSubgroupMatrixInt8Test<MLFloat16>({.bits = 4,
                                                  .M = 8,
                                                  .N = 37,
                                                  .K = 192,
                                                  .has_zero_points = true,
                                                  .has_bias = true});
}

TEST(WebGpuMatMulNBitsTest, Float32_PerChannelSubgroupMatrixInt8PaddedBlockZeroPoints) {
  for (int64_t bits : {8, 4}) {
    RunPerChannelSubgroupMatrixInt8Test<float>({.bits = bits,
                                                .M = 130,
                                                .N = 40,
                                                .K = 2560,
                                                .block_size = 4096,
                                                .has_zero_points = true,
                                                .has_bias = true,
                                                .expected_dispatches = {"(1, 2, 1)"}});
  }
}

// On Intel, the int8 A of 128 x 4096 bytes per M-tile allows 22 M-tiles per dispatch, so 24 M-tiles run as two
// dispatches of 12. Other adapters run all 24 M-tiles in one dispatch. With zero points, every dispatch reads
// the row sums of A at the rows of its M-tiles.
TEST(WebGpuMatMulNBitsTest, Float32_Int8_PerChannelSubgroupMatrixInt8Segmented) {
  const std::string_view dispatch = IsIntelWebGpuAdapter() ? "(1, 12, 1)" : "(1, 24, 1)";
  for (bool has_zero_points : {false, true}) {
    RunPerChannelSubgroupMatrixInt8Test<float>({.bits = 8,
                                                .M = 2949,
                                                .N = 16,
                                                .K = 4096,
                                                .has_zero_points = has_zero_points,
                                                .expected_dispatches = {dispatch}});
  }
}

// On Intel at K = 8192, the A size alone would allow only 11 M-tiles per dispatch, but segments may span up to 16,
// so 17 M-tiles run as dispatches of 9 and 8. Other adapters run all 17 M-tiles in one dispatch.
TEST(WebGpuMatMulNBitsTest, Float32_Int8_PerChannelSubgroupMatrixInt8SegmentedLongK) {
  const auto dispatches = IsIntelWebGpuAdapter() ? InlinedVector<std::string_view>{"(1, 9, 1)", "(1, 8, 1)"}
                                                 : InlinedVector<std::string_view>{"(1, 17, 1)"};
  RunPerChannelSubgroupMatrixInt8Test<float>({.bits = 8,
                                              .M = 2117,
                                              .N = 16,
                                              .K = 8192,
                                              .expected_dispatches = dispatches});
}

// Tensors larger than maxStorageBufferBindingSize take several storage bindings. subgroupMatrixLoad cannot address
// a packed A split this way, and the device limits the number of bindings, so the kernel falls back below either
// limit.
TEST(WebGpuMatMulNBitsTest, Float32_Int8_PerChannelSubgroupMatrixInt8StorageLimits) {
  // The packed A of M = 8 fills one 64-row tile: 64 x 128 = 8192 bytes. A, B and Y fit either binding size.
  RunPerChannelSubgroupMatrixInt8Test<float>({.bits = 8,
                                              .M = 8,
                                              .N = 16,
                                              .K = 128,
                                              .max_storage_buffer_binding_size = 8192});
  RunPerChannelSubgroupMatrixInt8Test<float>({.bits = 8,
                                              .M = 8,
                                              .N = 16,
                                              .K = 128,
                                              .max_storage_buffer_binding_size = 8192 - 256,
                                              .expect_int8_kernel = false});
  // With 16 KiB bindings, the 32 KiB B takes two, so the kernel needs nine storage buffers.
  for (uint32_t max_storage_buffers : {9, 8}) {
    RunPerChannelSubgroupMatrixInt8Test<float>({.bits = 8,
                                                .M = 8,
                                                .N = 256,
                                                .K = 128,
                                                .has_zero_points = true,
                                                .has_bias = true,
                                                .max_storage_buffer_binding_size = 16384,
                                                .max_storage_buffers_per_shader_stage = max_storage_buffers,
                                                .expect_int8_kernel = max_storage_buffers == 9});
  }
}

}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD) && !defined(DISABLE_CONTRIB_OPS)
