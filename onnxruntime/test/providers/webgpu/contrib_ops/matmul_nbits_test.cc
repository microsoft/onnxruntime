// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#if !defined(ORT_MINIMAL_BUILD) && !defined(DISABLE_CONTRIB_OPS)

#include <algorithm>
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
#include "test/providers/webgpu/flash_attention_test_utils.h"
#include "test/util/include/asserts.h"
#include "test/util/include/default_providers.h"

namespace onnxruntime {
namespace test {
namespace {

// N=32 excludes subgroup-matrix dispatch. At M=9, K >= 2048 selects the
// K-parallel DP4A path and smaller K selects the tiled DP4A path.
constexpr int64_t M = 9, N = 32, block_size = 32;

void RunFloat16DP4ATest(int64_t bits, int64_t K, const InlinedVector<MLFloat16>& a,
                        const InlinedVector<uint8_t>& packed_weights, const InlinedVector<MLFloat16>& scales,
                        const InlinedVector<MLFloat16>& expected, const InlinedVector<uint8_t>& zero_points = {},
                        bool fp32_accumulation = false) {
  ConfigOptions config_options;
  ASSERT_STATUS_OK(config_options.AddConfigEntry(
      webgpu::options::kEnableMatmulFp32Accumulation,
      fp32_accumulation ? webgpu::options::kEnableMatmulFp32Accumulation_ON
                        : webgpu::options::kEnableMatmulFp32Accumulation_OFF));
  auto provider = WebGpuExecutionProviderWithOptions(config_options);
  if (!provider) {
    GTEST_SKIP() << "WebGPU execution provider is unavailable.";
  }
  const auto& context = webgpu::WebGpuContextFactory::GetContext(provider->GetDeviceId());
  // Match DP4A dispatch: Apple adapters deliberately use other MatMulNBits paths.
  if (!context.DeviceHasFeature(wgpu::FeatureName::Subgroups) ||
      context.AdapterInfo().vendor == std::string_view{"apple"}) {
    GTEST_SKIP() << "WebGPU DP4A path is unavailable.";
  }

  const int64_t blocks = K / block_size;
  const int64_t blob_size = block_size * bits / 8;
  OpTester test("MatMulNBits", 1, kMSDomain);
  test.AddAttribute<int64_t>("K", K);
  test.AddAttribute<int64_t>("N", N);
  test.AddAttribute<int64_t>("bits", bits);
  test.AddAttribute<int64_t>("block_size", block_size);
  test.AddAttribute<int64_t>("accuracy_level", 4);
  test.AddInput<MLFloat16>("A", {M, K}, a.data(), a.size());
  test.AddInput<uint8_t>("B", {N, blocks, blob_size}, packed_weights.data(), packed_weights.size(), true);
  test.AddInput<MLFloat16>("scales", {N, blocks}, scales.data(), scales.size(), true);
  if (!zero_points.empty()) {
    test.AddInput<uint8_t>("zero_points", {N, (blocks * bits + 7) / 8}, zero_points.data(), zero_points.size(), true);
  }
  test.AddOutput<MLFloat16>("Y", {M, N}, expected.data(), expected.size());
  test.SetOutputAbsErr("Y", 0.0f);
  test.SetOutputRelErr("Y", 0.0f);

  SessionOptions options;
  options.use_per_session_threads = false;
  ASSERT_STATUS_OK(options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
  FlashAttentionProgramTrace trace{*provider};
  test.Config(options).Config(trace.Options()).ConfigEp(std::move(provider)).RunWithConfig();
  if (testing::Test::IsSkipped()) {
    return;
  }
  if (K >= 2048) {
    trace.Check({"DP4AMatMulNBitsKParallel"});
  } else {
    trace.Check({"DP4AMatMulNBits"}, "DP4AMatMulNBitsKParallel");
  }
}

void RunFloat16NarrowDP4AAccumulationTest(int64_t bits) {
  constexpr int64_t K = 4096;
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
      packed_weights.at((n * K + k) / values_per_byte) |=
          static_cast<uint8_t>(quantized << ((k % values_per_byte) * bits));
    }
  }

  RunFloat16DP4ATest(bits, K, a, packed_weights, scales, expected);
}

void RunFloat16SmallScalesTest(int64_t bits, int64_t K, bool fp32_accumulation) {
  // The scales multiply to 2^-25 or less. Their product rounds to zero in FP16, but each
  // 32-value dot product is 32 * 127 * weight, so its scaled contribution is normal.
  constexpr float scale = 1.0f / 8192.0f;
  const int32_t weight = bits == 2 ? 1 : 2;
  const float weight_scale = 2.0f * scale / weight;
  const InlinedVector<MLFloat16> a(M * K, MLFloat16(127.0f * scale));
  const InlinedVector<MLFloat16> scales(N * (K / block_size), MLFloat16(weight_scale));
  const InlinedVector<MLFloat16> expected(M * N,
                                          MLFloat16(static_cast<float>(K) * 127.0f * weight * scale * weight_scale));
  const auto pack = [bits](int32_t value) { return static_cast<uint8_t>(value * (255 / ((1 << bits) - 1))); };

  for (bool has_zero_points : {false, true}) {
    SCOPED_TRACE(::testing::Message() << "bits=" << bits << ", K=" << K << ", has_zero_points=" << has_zero_points
                                      << ", fp32_accumulation=" << fp32_accumulation);
    // Use a non-default zero point so ignoring the correction changes the result.
    const int32_t zero_point = (1 << (bits - 1)) - (has_zero_points ? 1 : 0);
    const InlinedVector<uint8_t> zero_points(has_zero_points ? N * ((K / block_size * bits + 7) / 8) : 0,
                                             pack(zero_point));
    const InlinedVector<uint8_t> packed_weights(N * K * bits / 8, pack(zero_point + weight));
    RunFloat16DP4ATest(bits, K, a, packed_weights, scales, expected, zero_points, fp32_accumulation);
  }
}

// A MatMulNBits case with one quantization block per column. The block is K wide unless block_size is given; a
// wider block is padded with values that would change the result if they were read. expected_dispatches, if given,
// is the complete sequence of logged dispatch sizes of the int8 kernel, e.g. {"(1, 7, 1)"}. Nonzero limits lower
// those of the device, and expect_int8_kernel says whether the int8 kernel must run or must not.
struct PerChannelInt8TestCase {
  int64_t bits;
  int64_t M;
  int64_t N;
  int64_t K;
  int64_t block_size = 0;
  bool has_zero_points = false;
  bool has_bias = false;
  int64_t accuracy_level = 4;
  InlinedVector<std::string_view> expected_dispatches = {};
  uint64_t max_storage_buffer_binding_size = 0;
  uint32_t max_storage_buffers_per_shader_stage = 0;
  uint32_t max_compute_workgroups_per_dimension = 0;
  bool expect_int8_kernel = true;
};

// Runs a PerChannelInt8TestCase. Zero points, if any, include 0 and the largest quantized value.
template <typename T>
void RunPerChannelSubgroupMatrixInt8Test(const PerChannelInt8TestCase& test_case) {
  const int64_t bits = test_case.bits;
  const int64_t rows = test_case.M;
  const int64_t cols = test_case.N;
  const int64_t K = test_case.K;
  const int64_t block = test_case.block_size == 0 ? K : test_case.block_size;
  const bool has_zero_points = test_case.has_zero_points;
  const bool has_bias = test_case.has_bias;

  std::unique_ptr<IExecutionProvider> provider;
  if (test_case.max_storage_buffer_binding_size == 0 && test_case.max_storage_buffers_per_shader_stage == 0 &&
      test_case.max_compute_workgroups_per_dimension == 0) {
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
        config_options, {.max_storage_buffer_binding_size = test_case.max_storage_buffer_binding_size,
                         .max_compute_workgroups_per_dimension = test_case.max_compute_workgroups_per_dimension});
  }
  if (!provider) {
    GTEST_SKIP() << "WebGPU execution provider is unavailable.";
  }
  const auto& context = webgpu::WebGpuContextFactory::GetContext(provider->GetDeviceId());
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
  const int64_t blob_size = block / values_per_byte;
  const int64_t quantized_range = int64_t{1} << bits;
  // Random weights and zero points, so that no column or K offset repeats them. The raw output of std::mt19937 is
  // the same on every platform.
  std::mt19937 rng(42);
  // One zero point per column, in the low bits of its own byte. Without zero points, the default applies.
  InlinedVector<uint8_t> zero_points(static_cast<size_t>(cols), static_cast<uint8_t>(quantized_range / 2));
  if (has_zero_points) {
    for (int64_t n = 0; n < cols; ++n) {
      const int64_t random = static_cast<int64_t>(rng() % quantized_range);
      zero_points[n] = static_cast<uint8_t>(n % 4 == 1 ? quantized_range - 1 : (n % 4 == 3 ? 0 : random));
    }
  }
  InlinedVector<int32_t> a_values(static_cast<size_t>(rows * K));
  InlinedVector<int32_t> weights(static_cast<size_t>(cols * K));
  InlinedVector<T> a(static_cast<size_t>(rows * K));
  InlinedVector<uint8_t> packed_weights(static_cast<size_t>(cols * blob_size), 0);
  for (int64_t n = 0; n < cols; ++n) {
    for (int64_t byte = K / values_per_byte; byte < blob_size; ++byte) {
      packed_weights[n * blob_size + byte] = 0xA5;
    }
  }
  InlinedVector<T> scales(static_cast<size_t>(cols));
  InlinedVector<T> bias(static_cast<size_t>(cols));
  InlinedVector<T> expected(static_cast<size_t>(rows * cols));

  // Integer activations with +/-127 in each row, and in each 128-value block for DP4A, quantize to int8 losslessly,
  // also after scaling row m by 2^-(m % 5). Its activation scale is then 2^-(m % 5), which differs from that of the
  // neighboring rows and of the rows a segment away in the segmented tests. Row 1 is all zeros and has scale 0.
  const auto row_scale = [](int64_t m) { return std::ldexp(1.0f, -static_cast<int>(m % 5)); };
  const int64_t peak_period = std::min<int64_t>(K, 128);
  for (int64_t m = 0; m < rows; ++m) {
    for (int64_t k = 0; k < K; ++k) {
      int32_t value = static_cast<int32_t>((m * 7 + k * 13) % 253) - 126;
      if (k % peak_period == m % peak_period) {
        value = m % 2 == 0 ? 127 : -127;
      }
      if (m == 1) {
        value = 0;
      }
      a_values[m * K + k] = value;
      a[m * K + k] = T(static_cast<float>(value) * row_scale(m));
    }
  }
  for (int64_t n = 0; n < cols; ++n) {
    for (int64_t k = 0; k < K; ++k) {
      const auto quantized = static_cast<int32_t>(rng() % quantized_range);
      weights[n * K + k] = quantized - zero_points[n];
      packed_weights[n * blob_size + k / values_per_byte] |=
          static_cast<uint8_t>(quantized << ((k % values_per_byte) * bits));
    }
  }
  // Power-of-two scales keep the expected values exact in FP32.
  for (int64_t n = 0; n < cols; ++n) {
    const float scale = 1.0f / static_cast<float>(128 << (n % 3));
    const float bias_value = has_bias ? static_cast<float>(n % 5 - 2) * 0.5f : 0.0f;
    scales[n] = T(scale);
    bias[n] = T(bias_value);
    for (int64_t m = 0; m < rows; ++m) {
      int64_t sum = 0;
      for (int64_t k = 0; k < K; ++k) {
        sum += a_values[m * K + k] * weights[n * K + k];
      }
      expected[m * cols + n] = T(static_cast<float>(sum) * row_scale(m) * scale + bias_value);
    }
  }

  OpTester test("MatMulNBits", 1, kMSDomain);
  test.AddAttribute<int64_t>("K", K);
  test.AddAttribute<int64_t>("N", cols);
  test.AddAttribute<int64_t>("bits", bits);
  test.AddAttribute<int64_t>("block_size", block);
  test.AddAttribute<int64_t>("accuracy_level", test_case.accuracy_level);
  test.AddInput<T>("A", {rows, K}, a.data(), a.size());
  test.AddInput<uint8_t>("B", {cols, 1, blob_size}, packed_weights.data(), packed_weights.size(), true);
  test.AddInput<T>("scales", {cols, 1}, scales.data(), scales.size(), true);
  if (has_zero_points) {
    test.AddInput<uint8_t>("zero_points", {cols, 1}, zero_points.data(), zero_points.size(), true);
  } else if (has_bias) {
    test.AddOptionalInputEdge<uint8_t>();  // zero_points
  }
  if (has_bias) {
    test.AddOptionalInputEdge<int32_t>();  // g_idx
    test.AddInput<T>("bias", {cols}, bias.data(), bias.size(), true);
  }
  test.AddOutput<T>("Y", {rows, cols}, expected.data(), expected.size());

  struct DispatchLog {
    std::mutex mutex;
    std::string all_programs;
    InlinedVector<std::string> int8_dispatches;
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
      log.int8_dispatches.emplace_back(text.substr(text.rfind(" (") + 1));
    }
  };
  ASSERT_STATUS_OK(options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
  // The dispatch assertion prevents a fallback kernel from hiding failures in the int8 kernel.
  test.Config(options).ConfigEp(std::move(provider)).RunWithConfig();
  if (testing::Test::IsSkipped()) {
    return;
  }
  ASSERT_FALSE(dispatch_log.all_programs.empty()) << "No WebGPU dispatch was logged.";
  EXPECT_EQ(dispatch_log.int8_dispatches.empty(), !test_case.expect_int8_kernel) << dispatch_log.all_programs;
  if (!test_case.expected_dispatches.empty()) {
    EXPECT_EQ(dispatch_log.int8_dispatches, InlinedVector<std::string>(test_case.expected_dispatches.begin(),
                                                                       test_case.expected_dispatches.end()))
        << dispatch_log.all_programs;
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

TEST(WebGpuMatMulNBitsTest, Float16_AdrenoDirectDP4ATails) {
  ConfigOptions config;
  ASSERT_STATUS_OK(config.AddConfigEntry(webgpu::options::kEnableMatmulFp32Accumulation, "1"));
  auto provider = WebGpuExecutionProviderWithOptions(config);
  if (!provider) {
    GTEST_SKIP() << "WebGPU execution provider is unavailable.";
  }
  const auto& context = webgpu::WebGpuContextFactory::GetContext(provider->GetDeviceId());
  const auto& adapter = context.AdapterInfo();
  if (adapter.vendor != std::string_view{"qualcomm"} || adapter.backendType != wgpu::BackendType::D3D12 ||
      !context.DeviceHasFeature(wgpu::FeatureName::ShaderF16) ||
      !context.DeviceHasFeature(wgpu::FeatureName::SubgroupSizeControl) ||
      adapter.subgroupMinSize > 128 || adapter.subgroupMaxSize < 128) {
    GTEST_SKIP() << "Requires an FP16 Adreno D3D12 adapter with wave128 support.";
  }

  constexpr int64_t rows = 257, cols = 1040, k = 2048, blocks = k / block_size;
  InlinedVector<MLFloat16> a(rows * k, MLFloat16(0.0f));
  InlinedVector<uint8_t> weights(cols * k / 2);
  InlinedVector<uint8_t> zeros(cols * blocks / 2, 0);
  InlinedVector<MLFloat16> scales(cols * blocks);
  InlinedVector<MLFloat16> expected(rows * cols);
  for (int64_t row = 0; row < rows; ++row) {
    for (int64_t block = 0; block < blocks; ++block) {
      // One exact int8 peak per block exposes row and K layout errors.
      const auto lane = (row + 3 * block) % block_size;
      a[row * k + block * block_size + lane] = MLFloat16(row % 2 == 0 ? 127.0f : -127.0f);
    }
  }
  for (int64_t col = 0; col < cols; ++col) {
    for (int64_t block = 0; block < blocks; ++block) {
      const auto zero = static_cast<uint8_t>(3 + (col + block) % 10);
      zeros[(col * blocks + block) / 2] |= static_cast<uint8_t>(zero << (4 * (block % 2)));
      scales[col * blocks + block] = MLFloat16(std::ldexp(1.0f, -7 - static_cast<int>((col + block) % 3)));
      for (int64_t i = 0; i < block_size; i += 2) {
        const auto lo = static_cast<uint8_t>((col + block + i * 5) % 16);
        const auto hi = static_cast<uint8_t>((lo + 5) % 16);
        weights[(col * k + block * block_size + i) / 2] = static_cast<uint8_t>(lo | (hi << 4));
      }
    }
    for (int64_t row = 0; row < rows; ++row) {
      float sum = 0;
      for (int64_t block = 0; block < blocks; ++block) {
        const auto lane = (row + 3 * block) % block_size;
        const auto byte = weights[(col * k + block * block_size + lane) / 2];
        const int weight = ((byte >> (4 * (lane % 2))) & 15) - static_cast<int>(3 + (col + block) % 10);
        sum += a[row * k + block * block_size + lane].ToFloat() * weight * scales[col * blocks + block].ToFloat();
      }
      expected[row * cols + col] = MLFloat16(sum);
    }
  }

  OpTester test("MatMulNBits", 1, kMSDomain);
  test.AddAttribute<int64_t>("K", k);
  test.AddAttribute<int64_t>("N", cols);
  test.AddAttribute<int64_t>("bits", 4);
  test.AddAttribute<int64_t>("block_size", block_size);
  test.AddAttribute<int64_t>("accuracy_level", 4);
  test.AddInput<MLFloat16>("A", {rows, k}, a.data(), a.size());
  test.AddInput<uint8_t>("B", {cols, blocks, block_size / 2}, weights.data(), weights.size(), true);
  test.AddInput<MLFloat16>("scales", {cols, blocks}, scales.data(), scales.size(), true);
  test.AddInput<uint8_t>("zero_points", {cols, blocks / 2}, zeros.data(), zeros.size(), true);
  test.AddOutput<MLFloat16>("Y", {rows, cols}, expected.data(), expected.size());
  test.SetOutputAbsErr("Y", 0.0f);
  test.SetOutputRelErr("Y", 0.0f);

  SessionOptions options;
  options.use_per_session_threads = false;
  ASSERT_STATUS_OK(options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
  FlashAttentionProgramTrace trace{*provider};
  test.Config(options).Config(trace.Options()).ConfigEp(std::move(provider)).RunWithConfig();
  if (!testing::Test::IsSkipped()) {
    trace.Check({"DP4AMatMulNBitsAdreno"});
  }
}

TEST(WebGpuMatMulNBitsTest, Float16_Int2_NarrowDP4AAccumulation) {
  RunFloat16NarrowDP4AAccumulationTest(2);
}

TEST(WebGpuMatMulNBitsTest, Float16_Int4_NarrowDP4AAccumulation) {
  RunFloat16NarrowDP4AAccumulationTest(4);
}

TEST(WebGpuMatMulNBitsTest, Float16_Int8_NarrowDP4AAccumulation) {
  RunFloat16NarrowDP4AAccumulationTest(8);
}

TEST(WebGpuMatMulNBitsTest, Float16_Int2_TiledDP4ASmallScales) {
  for (bool fp32_accumulation : {false, true}) {
    RunFloat16SmallScalesTest(2, 128, fp32_accumulation);
  }
}

TEST(WebGpuMatMulNBitsTest, Float16_Int4_TiledDP4ASmallScales) {
  for (bool fp32_accumulation : {false, true}) {
    RunFloat16SmallScalesTest(4, 128, fp32_accumulation);
  }
}

TEST(WebGpuMatMulNBitsTest, Float16_Int8_TiledDP4ASmallScales) {
  for (bool fp32_accumulation : {false, true}) {
    RunFloat16SmallScalesTest(8, 128, fp32_accumulation);
  }
}

// The K-parallel kernel forces FP32 accumulation for N <= 32.
TEST(WebGpuMatMulNBitsTest, Float16_Int2_KParallelDP4ASmallScales) {
  RunFloat16SmallScalesTest(2, 2048, /*fp32_accumulation=*/false);
}

TEST(WebGpuMatMulNBitsTest, Float16_Int4_KParallelDP4ASmallScales) {
  RunFloat16SmallScalesTest(4, 2048, /*fp32_accumulation=*/false);
}

TEST(WebGpuMatMulNBitsTest, Float16_Int8_KParallelDP4ASmallScales) {
  RunFloat16SmallScalesTest(8, 2048, /*fp32_accumulation=*/false);
}

// M and N span two workgroup tiles each (128x64 for M > 64), with partial last tiles.
TEST(WebGpuMatMulNBitsTest, Float16_PerChannelSubgroupMatrixInt8) {
  for (int64_t bits : {8, 4}) {
    SCOPED_TRACE("bits = " + std::to_string(bits));
    RunPerChannelSubgroupMatrixInt8Test<MLFloat16>({.bits = bits,
                                                    .M = 200,
                                                    .N = 80,
                                                    .K = 128,
                                                    .expected_dispatches = {"(2, 2, 1)"}});
  }
}

// One block per column padded to the next power of two (K = 96 -> 128 here, K = 2560 -> 4096 below), as some
// exporters emit for CPU EP compatibility. K = 96 runs 32-element K steps.
TEST(WebGpuMatMulNBitsTest, Float16_PerChannelSubgroupMatrixInt8PaddedBlock) {
  for (int64_t bits : {8, 4}) {
    SCOPED_TRACE("bits = " + std::to_string(bits));
    RunPerChannelSubgroupMatrixInt8Test<MLFloat16>({.bits = bits,
                                                    .M = 200,
                                                    .N = 80,
                                                    .K = 96,
                                                    .block_size = 128,
                                                    .has_bias = true,
                                                    .expected_dispatches = {"(2, 2, 1)"}});
  }
}

// 4-bit zero points are subtracted while B is staged, 8-bit zero points at write-out with the row sums of A.
// N = 69 ends the zero points in a partial word. M = 50 selects the 64x64 tile, with rows in seven subgroups, and
// K = 160 is not a power of two and runs 32-element K steps.
TEST(WebGpuMatMulNBitsTest, Float16_PerChannelSubgroupMatrixInt8ZeroPoints) {
  for (int64_t bits : {8, 4}) {
    SCOPED_TRACE("bits = " + std::to_string(bits));
    RunPerChannelSubgroupMatrixInt8Test<MLFloat16>(
        {.bits = bits, .M = 50, .N = 69, .K = 160, .has_zero_points = true, .has_bias = true});
  }
}

TEST(WebGpuMatMulNBitsTest, Float32_PerChannelSubgroupMatrixInt8PaddedBlockZeroPoints) {
  for (int64_t bits : {8, 4}) {
    SCOPED_TRACE("bits = " + std::to_string(bits));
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

// On Intel, the int8 A of 128 x 4096 bytes per M-tile allows 22 M-tiles per dispatch, so 23 M-tiles over two
// N-tiles run as dispatches of 12 and 11. Other adapters run all 23 M-tiles in one dispatch. With zero points, every
// dispatch reads the row sums of A at the rows of its M-tiles.
TEST(WebGpuMatMulNBitsTest, Float32_Int8_PerChannelSubgroupMatrixInt8Segmented) {
  const auto dispatches = IsIntelWebGpuAdapter() ? InlinedVector<std::string_view>{"(2, 12, 1)", "(2, 11, 1)"}
                                                 : InlinedVector<std::string_view>{"(2, 23, 1)"};
  RunPerChannelSubgroupMatrixInt8Test<float>({.bits = 8,
                                              .M = 2817,
                                              .N = 65,
                                              .K = 4096,
                                              .has_zero_points = true,
                                              .expected_dispatches = dispatches});
}

// With at most 16 workgroups per dimension, the 200 prepack workgroups (one per row) become 15 x 15 and the 17 x 2
// matmul workgroups 6 x 6. Both shaders must skip the padding workgroups.
TEST(WebGpuMatMulNBitsTest, Float32_Int8_PerChannelSubgroupMatrixInt8DispatchNormalization) {
  RunPerChannelSubgroupMatrixInt8Test<float>({.bits = 8,
                                              .M = 200,
                                              .N = 1088,
                                              .K = 128,
                                              .expected_dispatches = {"(6, 6, 1)"},
                                              .max_compute_workgroups_per_dimension = 16});
}

// The int32 sums fit only up to K = 65536 (kInt8MaxK). K = 65568 is not a multiple of 128, so it falls back to a
// kernel that does not quantize A and keeps the integer test data exact. N > 32 keeps both off the narrow-N path.
TEST(WebGpuMatMulNBitsTest, Float32_Int8_PerChannelSubgroupMatrixInt8MaxK) {
  RunPerChannelSubgroupMatrixInt8Test<float>({.bits = 8, .M = 8, .N = 48, .K = 65536});
  RunPerChannelSubgroupMatrixInt8Test<float>({.bits = 8, .M = 8, .N = 48, .K = 65568, .expect_int8_kernel = false});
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
  RunPerChannelSubgroupMatrixInt8Test<float>({.bits = 8,
                                              .M = 8,
                                              .N = 256,
                                              .K = 128,
                                              .has_zero_points = true,
                                              .has_bias = true,
                                              .max_storage_buffer_binding_size = 16384,
                                              .max_storage_buffers_per_shader_stage = 8,
                                              .expect_int8_kernel = false});
}

// These cases skip on devices with only eight storage buffers, so they are kept apart from the ones above.
TEST(WebGpuMatMulNBitsTest, Float32_Int8_PerChannelSubgroupMatrixInt8NineStorageBuffers) {
  RunPerChannelSubgroupMatrixInt8Test<float>({.bits = 8,
                                              .M = 8,
                                              .N = 256,
                                              .K = 128,
                                              .has_zero_points = true,
                                              .has_bias = true,
                                              .max_storage_buffer_binding_size = 16384,
                                              .max_storage_buffers_per_shader_stage = 9});
  // With 16 KiB bindings, A (32 KiB) and Y (20 KiB) take two each, while the packed A (8 KiB) and B (10 KiB) take one.
  RunPerChannelSubgroupMatrixInt8Test<float>({.bits = 8,
                                              .M = 64,
                                              .N = 80,
                                              .K = 128,
                                              .max_storage_buffer_binding_size = 16384,
                                              .max_storage_buffers_per_shader_stage = 9});
}

// For N <= 32 and K >= 2048, DP4A takes M <= 128 if it applies. It needs N % 16 == 0, so N = 24 stays on int8.
TEST(WebGpuMatMulNBitsTest, Float32_Int8_PerChannelSubgroupMatrixInt8NarrowN) {
  RunPerChannelSubgroupMatrixInt8Test<float>({.bits = 8, .M = 8, .N = 16, .K = 2048, .expect_int8_kernel = false});
  RunPerChannelSubgroupMatrixInt8Test<float>({.bits = 8, .M = 8, .N = 24, .K = 2048});
}

// Quantizing A to int8 is allowed only at accuracy level 4.
TEST(WebGpuMatMulNBitsTest, Float32_Int8_PerChannelSubgroupMatrixInt8AccuracyLevel1) {
  RunPerChannelSubgroupMatrixInt8Test<float>(
      {.bits = 8, .M = 8, .N = 16, .K = 128, .accuracy_level = 1, .expect_int8_kernel = false});
}

}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD) && !defined(DISABLE_CONTRIB_OPS)
