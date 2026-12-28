// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "gtest/gtest.h"
#include "core/session/onnxruntime_session_options_config_keys.h"
#include "test/providers/provider_test_utils.h"
#include "test/unittest_util/conversion.h"
#include "test/util/include/default_providers.h"

#ifdef USE_WEBGPU
#if !defined(ORT_USE_EP_API_ADAPTERS)
#include "core/providers/webgpu/webgpu_context.h"
#endif
#include "core/providers/webgpu/webgpu_provider_options.h"
#endif

namespace onnxruntime {
namespace test {

#ifdef USE_WEBGPU
TEST(ReductionOpTest, ArgMinMax_WebGpu_Contiguous) {
  ConfigOptions provider_options;
  ASSERT_STATUS_OK(provider_options.AddConfigEntry(webgpu::options::kValidationMode, "full"));
  // Keep one provider alive across all iterations so tie modes share the same shader cache.
  auto cache_anchor = WebGpuExecutionProviderWithOptions(provider_options);
  if (!cache_anchor) {
    GTEST_SKIP() << "WebGPU EP is not available";
  }

  constexpr int64_t rows = 7;
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float infinity = std::numeric_limits<float>::infinity();
  for (const bool is_max : {false, true}) {
    const char* op = is_max ? "ArgMax" : "ArgMin";
    SCOPED_TRACE(op);
    for (const int64_t length : {128, 255, 256, 257, 1025}) {
      SCOPED_TRACE(length);
      const float extreme = is_max ? 5.0f : -5.0f;
      InlinedVector<float> data;
      data.reserve(static_cast<size_t>(rows * length));
      for (int64_t i = 0; i < length; ++i) {
        data.push_back(i == 1 || i == length - 1 ? extreme : 0.0f);
      }
      data.insert(data.end(), length, 7.0f);
      data.push_back(nan);
      data.insert(data.end(), length - 1, extreme);
      for (int64_t i = 0; i < length; ++i) {
        data.push_back(i == 1 ? nan : (i == 2 || i == length - 1 ? extreme : 0.0f));
      }
      data.insert(data.end(), length, is_max ? -infinity : infinity);
      for (int64_t i = 0; i < length; ++i) {
        data.push_back(i % 2 == 0 ? 0.0f : -0.0f);
      }
      data.insert(data.end(), length, nan);

      for (const int64_t select_last : {0, 1}) {
        SCOPED_TRACE(select_last);
        const std::array<int64_t, rows> expected{
            select_last ? length - 1 : 1,
            select_last ? length - 1 : 0,
            0,
            select_last ? length - 1 : 2,
            select_last ? length - 1 : 0,
            select_last ? length - 1 : 0,
            0};
        // Test keepdims=1 once on the naive path (255) and once on the shared path (256).
        const bool test_keepdims = (length == 255 || length == 256) && select_last == 0;
        for (const int64_t keepdims : test_keepdims ? std::vector<int64_t>{0, 1} : std::vector<int64_t>{0}) {
          SCOPED_TRACE(keepdims);
          auto provider = WebGpuExecutionProviderWithOptions(provider_options);
          ASSERT_NE(provider, nullptr);
          SessionOptions session_options;
          ASSERT_STATUS_OK(session_options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
          OpTester test(op, 13);
          test.AddAttribute("axis", keepdims ? int64_t{-1} : int64_t{2});
          test.AddAttribute("keepdims", keepdims);
          test.AddAttribute("select_last_index", select_last);
          test.AddInput<float>("data", {1, rows, length}, data.data(), data.size());
          const TensorShapeVector output_shape = keepdims ? TensorShapeVector{1, rows, 1} : TensorShapeVector{1, rows};
          test.AddOutput<int64_t>("reduced", output_shape, expected.data(), expected.size());
          test.Config(session_options).ConfigEp(std::move(provider)).RunWithConfig();
        }
      }
    }
  }
}

TEST(ReductionOpTest, ArgMinMax_WebGpu_Contiguous_Float16) {
#if defined(ORT_USE_EP_API_ADAPTERS)
  GTEST_SKIP() << "This test cannot query shader-f16 through the plugin provider.";
#else
  ConfigOptions provider_options;
  ASSERT_STATUS_OK(provider_options.AddConfigEntry(webgpu::options::kValidationMode, "full"));
  // Keep one provider alive across all iterations so tie modes share the same shader cache.
  auto cache_anchor = WebGpuExecutionProviderWithOptions(provider_options);
  if (!cache_anchor) {
    GTEST_SKIP() << "WebGPU EP is not available";
  }
  const auto& context = webgpu::WebGpuContextFactory::GetContext(cache_anchor->GetDeviceId());
  if (!context.DeviceHasFeature(wgpu::FeatureName::ShaderF16)) {
    GTEST_SKIP() << "WebGPU shader-f16 is not available";
  }

  constexpr int64_t rows = 6;
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float infinity = std::numeric_limits<float>::infinity();
  for (const bool is_max : {false, true}) {
    const char* op = is_max ? "ArgMax" : "ArgMin";
    SCOPED_TRACE(op);
    for (const int64_t length : {128, 256, 257}) {
      SCOPED_TRACE(length);
      const float extreme = is_max ? 5.0f : -5.0f;
      std::vector<float> data;
      data.reserve(static_cast<size_t>(rows * length));
      for (int64_t i = 0; i < length; ++i) {
        data.push_back(i == 1 || i == length - 1 ? extreme : 0.0f);
      }
      data.insert(data.end(), length, 7.0f);
      data.push_back(nan);
      data.insert(data.end(), length - 1, extreme);
      for (int64_t i = 0; i < length; ++i) {
        data.push_back(i == 1 ? nan : (i == 2 || i == length - 1 ? extreme : 0.0f));
      }
      data.insert(data.end(), length, is_max ? -infinity : infinity);
      for (int64_t i = 0; i < length; ++i) {
        data.push_back(i % 2 == 0 ? 0.0f : -0.0f);
      }

      for (const int64_t select_last : {0, 1}) {
        SCOPED_TRACE(select_last);
        const std::array<int64_t, rows> expected{
            select_last ? length - 1 : 1,
            select_last ? length - 1 : 0,
            0,
            select_last ? length - 1 : 2,
            select_last ? length - 1 : 0,
            select_last ? length - 1 : 0};
        auto provider = WebGpuExecutionProviderWithOptions(provider_options);
        ASSERT_NE(provider, nullptr);
        SessionOptions session_options;
        ASSERT_STATUS_OK(session_options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
        OpTester test(op, 13);
        test.AddAttribute("axis", int64_t{-1});
        test.AddAttribute("keepdims", int64_t{0});
        test.AddAttribute("select_last_index", select_last);
        test.AddInput<MLFloat16>("data", {rows, length}, FloatsToMLFloat16s(data));
        test.AddOutput<int64_t>("reduced", {rows}, expected.data(), expected.size());
        test.Config(session_options).ConfigEp(std::move(provider)).RunWithConfig();
      }
    }
  }
#endif
}

TEST(ReductionOpTest, ArgMinMax_WebGpu_Contiguous_Int32) {
  ConfigOptions provider_options;
  ASSERT_STATUS_OK(provider_options.AddConfigEntry(webgpu::options::kValidationMode, "full"));
  auto cache_anchor = WebGpuExecutionProviderWithOptions(provider_options);
  if (!cache_anchor) {
    GTEST_SKIP() << "WebGPU EP is not available";
  }

  constexpr int64_t rows = 3;
  for (const bool is_max : {false, true}) {
    const char* op = is_max ? "ArgMax" : "ArgMin";
    SCOPED_TRACE(op);
    for (const int64_t length : {128, 256}) {
      SCOPED_TRACE(length);
      const int32_t extreme = is_max ? 100 : -100;
      std::vector<int32_t> data;
      data.reserve(static_cast<size_t>(rows * length));
      for (int64_t i = 0; i < length; ++i) {
        data.push_back(i == 3 || i == length - 2 ? extreme : 0);
      }
      data.insert(data.end(), length, 42);
      for (int64_t i = 0; i < length; ++i) {
        data.push_back(is_max ? static_cast<int32_t>(i) : -static_cast<int32_t>(i));
      }

      for (const int64_t select_last : {0, 1}) {
        SCOPED_TRACE(select_last);
        const std::array<int64_t, rows> expected{
            select_last ? length - 2 : 3,
            select_last ? length - 1 : 0,
            length - 1};
        auto provider = WebGpuExecutionProviderWithOptions(provider_options);
        ASSERT_NE(provider, nullptr);
        SessionOptions session_options;
        ASSERT_STATUS_OK(session_options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
        OpTester test(op, 13);
        test.AddAttribute("axis", int64_t{1});
        test.AddAttribute("keepdims", int64_t{0});
        test.AddAttribute("select_last_index", select_last);
        test.AddInput<int32_t>("data", {rows, length}, data);
        test.AddOutput<int64_t>("reduced", {rows}, expected.data(), expected.size());
        test.Config(session_options).ConfigEp(std::move(provider)).RunWithConfig();
      }
    }
  }
}

TEST(ReductionOpTest, ArgMinMax_WebGpu_Contiguous_Uint32) {
  ConfigOptions provider_options;
  ASSERT_STATUS_OK(provider_options.AddConfigEntry(webgpu::options::kValidationMode, "full"));
  auto cache_anchor = WebGpuExecutionProviderWithOptions(provider_options);
  if (!cache_anchor) {
    GTEST_SKIP() << "WebGPU EP is not available";
  }

  // Values on both sides of INT32_MAX (and differing in the low bits beyond f32 mantissa precision)
  // catch signed-comparison or float32-conversion bugs.
  constexpr uint32_t kBelowInt32Max = 0x7ffffffeu;
  constexpr uint32_t kInt32Max = 0x7fffffffu;
  constexpr uint32_t kAboveInt32Max = 0x80000001u;
  constexpr uint32_t kHighPrecisionBase = 0xffffff00u;
  constexpr uint32_t kHighPrecisionMax = 0xffffff01u;
  constexpr int64_t rows = 3;

  for (const bool is_max : {false, true}) {
    const char* op = is_max ? "ArgMax" : "ArgMin";
    SCOPED_TRACE(op);
    for (const int64_t length : {255, 256}) {
      SCOPED_TRACE(length);
      std::vector<uint32_t> data;
      data.reserve(static_cast<size_t>(rows * length));
      // Row 0: repeated extrema across the INT32_MAX boundary.
      for (int64_t i = 0; i < length; ++i) {
        if (i == 2 || i == length - 2) {
          data.push_back(is_max ? kAboveInt32Max : kBelowInt32Max);
        } else {
          data.push_back(kInt32Max);
        }
      }
      // Row 1: values differing by 1 above 2^24 (would tie if converted to f32).
      for (int64_t i = 0; i < length; ++i) {
        if (i == 5 || i == length - 3) {
          data.push_back(is_max ? kHighPrecisionMax : kHighPrecisionBase);
        } else {
          data.push_back(is_max ? kHighPrecisionBase : kHighPrecisionMax);
        }
      }
      // Row 2: all equal values above INT32_MAX.
      data.insert(data.end(), length, kAboveInt32Max);

      for (const int64_t select_last : {0, 1}) {
        SCOPED_TRACE(select_last);
        const std::array<int64_t, rows> expected{
            select_last ? length - 2 : 2,
            select_last ? length - 3 : 5,
            select_last ? length - 1 : 0};
        auto provider = WebGpuExecutionProviderWithOptions(provider_options);
        ASSERT_NE(provider, nullptr);
        SessionOptions session_options;
        ASSERT_STATUS_OK(session_options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
        OpTester test(op, 13);
        test.AddAttribute("axis", int64_t{-1});
        test.AddAttribute("keepdims", int64_t{0});
        test.AddAttribute("select_last_index", select_last);
        test.AddInput<uint32_t>("data", {rows, length}, data);
        test.AddOutput<int64_t>("reduced", {rows}, expected.data(), expected.size());
        test.Config(session_options).ConfigEp(std::move(provider)).RunWithConfig();
      }
    }
  }
}

TEST(ReductionOpTest, ArgMinMax_WebGpu_DispatchSelection) {
#if defined(ORT_USE_EP_API_ADAPTERS)
  GTEST_SKIP() << "Dispatch log inspection requires the in-tree WebGPU provider.";
#else
  auto cache_anchor = DefaultWebGpuExecutionProvider();
  if (!cache_anchor) {
    GTEST_SKIP() << "WebGPU EP is not available";
  }

  struct Case {
    int64_t rows;
    int64_t length;
    bool expect_shared;
  };
  const std::array<Case, 4> cases{{
      {1023, 256, true},
      {1024, 256, false},
      {1024, 511, false},
      {1024, 512, true},
  }};

  for (const auto& c : cases) {
    SCOPED_TRACE(std::to_string(c.rows) + "x" + std::to_string(c.length));
    std::vector<float> data(static_cast<size_t>(c.rows * c.length), 0.0f);
    std::vector<int64_t> expected(static_cast<size_t>(c.rows), 0);
    for (int64_t r = 0; r < c.rows; ++r) {
      const int64_t target = (r * 17 + 3) % c.length;
      data[static_cast<size_t>(r * c.length + target)] = 10.0f;
      expected[static_cast<size_t>(r)] = target;
    }

    struct DispatchLog {
      std::vector<std::string> lines;
      uint32_t dispatch_x = 0;
    } log;
    SessionOptions session_options;
    ASSERT_STATUS_OK(session_options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
    session_options.session_log_severity_level = ORT_LOGGING_LEVEL_INFO;
    session_options.user_logging_param = &log;
    session_options.user_logging_function = [](void* param, OrtLoggingLevel, const char*, const char*,
                                               const char*, const char* message) {
      auto& out = *static_cast<DispatchLog*>(param);
      const std::string_view text{message};
      if (text.find("Starting program \"ArgMax") == 0) {
        out.lines.emplace_back(text);
        const auto open_paren = text.rfind('(');
        if (open_paren != std::string_view::npos) {
          out.dispatch_x = static_cast<uint32_t>(std::stoul(std::string(text.substr(open_paren + 1))));
        }
      }
    };

    auto provider = DefaultWebGpuExecutionProvider();
    ASSERT_NE(provider, nullptr);
    OpTester test("ArgMax", 13);
    test.AddAttribute("axis", int64_t{-1});
    test.AddAttribute("keepdims", int64_t{0});
    test.AddAttribute("select_last_index", int64_t{0});
    test.AddInput<float>("data", {c.rows, c.length}, data);
    test.AddOutput<int64_t>("reduced", {c.rows}, expected);
    test.Config(session_options).ConfigEp(std::move(provider)).RunWithConfig();

    ASSERT_EQ(log.lines.size(), 1u);
    const uint32_t expected_dispatch_x =
        c.expect_shared ? static_cast<uint32_t>(c.rows) : static_cast<uint32_t>((c.rows + 63) / 64);
    EXPECT_EQ(log.dispatch_x, expected_dispatch_x) << log.lines[0];
  }
#endif
}

TEST(ReductionOpTest, ArgMinMax_WebGpu_SingleRowLowWorkgroupLimit) {
#if defined(ORT_USE_EP_API_ADAPTERS)
  GTEST_SKIP() << "Workgroup limit test options require the native test factory.";
#else
  constexpr int64_t kLength = 1025;
  std::vector<float> data(static_cast<size_t>(kLength), 0.0f);
  data[777] = 5.0f;

  // Independently cap maxComputeWorkgroupSizeX and maxComputeInvocationsPerWorkgroup below 256.
  for (const bool cap_size_x : {true, false}) {
    SCOPED_TRACE(cap_size_x ? "cap_maxComputeWorkgroupSizeX" : "cap_maxComputeInvocationsPerWorkgroup");
    WebGpuExecutionProviderTestOptions test_options{};
    if (cap_size_x) {
      test_options.max_compute_workgroup_size_x = 128;
    } else {
      test_options.max_compute_invocations_per_workgroup = 128;
    }
    auto provider = WebGpuExecutionProviderWithTestOptions(test_options);
    if (!provider) {
      GTEST_SKIP() << "WebGPU EP test options are not available";
    }

    std::vector<std::string> keys;
    SessionOptions session_options;
    ASSERT_STATUS_OK(session_options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
    session_options.session_log_severity_level = ORT_LOGGING_LEVEL_INFO;
    session_options.user_logging_param = &keys;
    session_options.user_logging_function = [](void* param, OrtLoggingLevel, const char*, const char*,
                                               const char*, const char* message) {
      const std::string_view text{message};
      if (text.find("Starting program \"ArgMax") == 0) {
        static_cast<std::vector<std::string>*>(param)->emplace_back(text);
      }
    };

    OpTester test("ArgMax", 13);
    test.AddAttribute("axis", int64_t{-1});
    test.AddAttribute("keepdims", int64_t{0});
    test.AddAttribute("select_last_index", int64_t{0});
    test.AddInput<float>("data", {1, kLength}, data);
    test.AddOutput<int64_t>("reduced", {1}, {777});
    test.Config(session_options).ConfigEp(std::move(provider)).RunWithConfig();

    ASSERT_EQ(keys.size(), 1u);
    // Verify the configured workgroup-size field in both Release (]:64,1,1:) and Debug (]:WorkgroupSize=64,1,1:) keys.
    const bool has_wg64 = keys[0].find("]:64,1,1:") != std::string::npos ||
                          keys[0].find("]:WorkgroupSize=64,1,1:") != std::string::npos;
    EXPECT_TRUE(has_wg64) << keys[0];
  }
#endif
}

TEST(ReductionOpTest, ReduceSum_WebGpu_EnableInt64) {
  OpTester test("ReduceSum", 13);
  test.AddInput<int64_t>("data", {3}, {10, 20, 30});
  test.AddInput<int64_t>("axes", {1}, {0}, true);
  test.AddOutput<int64_t>("reduced", {1}, {60});
  ConfigOptions config_options{};
  ASSERT_STATUS_OK(config_options.AddConfigEntry(webgpu::options::kEnableInt64, "1"));
  auto provider = WebGpuExecutionProviderWithOptions(config_options);
  test.ConfigEp(std::move(provider))
      .RunWithConfig();
}

// Size divisible by 4: catches issues if the shader is ever accidentally vectorized for INT64.
TEST(ReductionOpTest, ReduceSum_WebGpu_EnableInt64_SizeDiv4) {
  OpTester test("ReduceSum", 13);
  test.AddInput<int64_t>("data", {4}, {10, 20, 30, 40});
  test.AddInput<int64_t>("axes", {1}, {0}, true);
  test.AddOutput<int64_t>("reduced", {1}, {100});
  ConfigOptions config_options{};
  ASSERT_STATUS_OK(config_options.AddConfigEntry(webgpu::options::kEnableInt64, "1"));
  auto provider = WebGpuExecutionProviderWithOptions(config_options);
  test.ConfigEp(std::move(provider))
      .RunWithConfig();
}

namespace {
constexpr float kInf = std::numeric_limits<float>::infinity();

// Runs an opset-18 reduction on WebGPU only, with CPU fallback disabled. Which WebGPU program runs
// depends on the shape: reductions with reduce_size < 32 and output_size > 1024 use the naive
// per-output program; small outputs use the workgroup shared-memory program.
template <typename T>
void RunReduceOnWebGpu(const char* op_type, const std::vector<int64_t>& input_shape, const std::vector<T>& input,
                       const std::vector<int64_t>& axes, int64_t keepdims,
                       const std::vector<int64_t>& output_shape, const std::vector<T>& expected,
                       float abs_error = 0.0f) {
  auto webgpu_ep = DefaultWebGpuExecutionProvider();
  if (!webgpu_ep) {
    GTEST_SKIP() << "WebGPU execution provider is not available.";
  }
  SessionOptions options;
  ASSERT_STATUS_OK(options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));

  OpTester test(op_type, 18);
  test.AddAttribute<int64_t>("keepdims", keepdims);
  test.AddInput<T>("data", input_shape, input);
  test.AddInput<int64_t>("axes", {static_cast<int64_t>(axes.size())}, axes, true);
  test.AddOutput<T>("reduced", output_shape, expected);
  if (abs_error > 0.0f) {
    test.SetOutputAbsErr("reduced", abs_error);
  }
  test.Config(options).ConfigEp(std::move(webgpu_ep)).RunWithConfig();
}

// Reference LogSumExp with the CPU kernel's semantics: an infinite max is returned as-is.
float ReferenceLogSumExp(const float* values, size_t count) {
  float max_value = -kInf;
  for (size_t i = 0; i < count; ++i) {
    max_value = std::max(max_value, values[i]);
  }
  if (std::isinf(max_value)) {
    return max_value;
  }
  double sum = 0.0;
  for (size_t i = 0; i < count; ++i) {
    sum += std::exp(static_cast<double>(values[i]) - max_value);
  }
  return static_cast<float>(max_value + std::log(sum));
}

// Builds `num_rows` rows of `row_length` values by cycling through `row_patterns`, then reduces
// the last axis and checks against ReferenceLogSumExp. Float16 values are rounded first.
template <typename T>
void TestLogSumExpRows(const std::vector<std::vector<float>>& row_patterns, int64_t num_rows, float abs_error) {
  const size_t row_length = row_patterns[0].size();
  std::vector<float> input;
  std::vector<float> expected;
  for (int64_t r = 0; r < num_rows; ++r) {
    std::vector<float> row = row_patterns[static_cast<size_t>(r) % row_patterns.size()];
    if constexpr (std::is_same_v<T, MLFloat16>) {
      for (float& v : row) {
        v = MLFloat16(v).ToFloat();
      }
    }
    input.insert(input.end(), row.begin(), row.end());
    expected.push_back(ReferenceLogSumExp(row.data(), row.size()));
  }
  const std::vector<int64_t> input_shape{num_rows, static_cast<int64_t>(row_length)};
  if constexpr (std::is_same_v<T, MLFloat16>) {
    RunReduceOnWebGpu<MLFloat16>("ReduceLogSumExp", input_shape, FloatsToMLFloat16s(input), {1}, 0, {num_rows},
                                 FloatsToMLFloat16s(expected), abs_error);
  } else {
    RunReduceOnWebGpu<float>("ReduceLogSumExp", input_shape, input, {1}, 0, {num_rows}, expected, abs_error);
  }
}

// WebNN conformance reduceL2 float16 input. The sum of squares (~74000) exceeds the f16 range
// even though the result (~272.1) does not.
const std::vector<float> kReduceL2Input{
    4.859375f, 88.25f, 54.5f, 64.75f, 6.85546875f, 91.375f,
    41.875f, 73.625f, 35.3125f, 48.34375f, 82.375f, 77.875f,
    93.3125f, 62.5f, 60.28125f, 13.234375f, 20.53125f, 53.4375f,
    11.3203125f, 64.75f, 43.65625f, 0.83740234375f, 0.68505859375f, 33.5f};
}  // namespace

TEST(ReductionOpTest, ReduceL2_Float16_SharedPath_LargeSumOfSquares_WebGpu) {
  RunReduceOnWebGpu<MLFloat16>("ReduceL2", {2, 3, 4}, FloatsToMLFloat16s(kReduceL2Input), {0, 1, 2}, 0, {},
                               FloatsToMLFloat16s({272.0f}), 0.25f);
  // Non-innermost axes take the transpose + shared-memory path.
  RunReduceOnWebGpu<MLFloat16>("ReduceL2", {2, 2, 2, 3}, FloatsToMLFloat16s(kReduceL2Input), {1, 3}, 1, {2, 1, 2, 1},
                               FloatsToMLFloat16s({138.625f, 166.625f, 149.875f, 67.625f}), 0.125f);
}

TEST(ReductionOpTest, ReduceL2_Float16_NaivePath_LargeSquares_WebGpu) {
  // 300^2 and 400^2 overflow f16, but the norm (500) does not.
  constexpr int64_t kRows = 1040;
  std::vector<float> input;
  for (int64_t i = 0; i < kRows; ++i) {
    input.push_back(300.0f);
    input.push_back(-400.0f);
  }
  RunReduceOnWebGpu<MLFloat16>("ReduceL2", {kRows, 2}, FloatsToMLFloat16s(input), {1}, 0, {kRows},
                               FloatsToMLFloat16s(std::vector<float>(kRows, 500.0f)), 0.25f);
}

TEST(ReductionOpTest, ReduceSum_Float16_SharedPath_IntermediateOverflow_WebGpu) {
  // The workgroup tree reduction pairs elements 0+2 and 1+3, whose f16 partial sums overflow.
  RunReduceOnWebGpu<MLFloat16>("ReduceSum", {4}, FloatsToMLFloat16s({60000.0f, -60000.0f, 60000.0f, -60000.0f}), {0}, 0,
                               {}, FloatsToMLFloat16s({0.0f}));
}

TEST(ReductionOpTest, ReduceMean_Float16_SharedPath_IntermediateOverflow_WebGpu) {
  RunReduceOnWebGpu<MLFloat16>("ReduceMean", {2}, FloatsToMLFloat16s({60000.0f, 60000.0f}), {0}, 0, {},
                               FloatsToMLFloat16s({60000.0f}));
  // With 257-element rows, each invocation's own sum of 4 or 5 elements overflows f16.
  RunReduceOnWebGpu<MLFloat16>("ReduceMean", {2, 257}, FloatsToMLFloat16s(std::vector<float>(514, 60000.0f)), {1}, 0,
                               {2}, FloatsToMLFloat16s({60000.0f, 60000.0f}));
}

TEST(ReductionOpTest, ReduceLogSum_Float16_SharedPath_LargeSum_WebGpu) {
  // WebNN conformance reduce-log-sum-small-values: the sum exceeds f16's range, the log does not.
  RunReduceOnWebGpu<MLFloat16>("ReduceLogSum", {4}, FloatsToMLFloat16s({65504.0f, 65504.0f, 65504.0f, 65504.0f}), {0}, 0,
                               {}, FloatsToMLFloat16s({12.4765625f}), 0.01f);
}

TEST(ReductionOpTest, ReduceLogSumExp_LargeMagnitude_WebGpu) {
  // WebNN conformance reduce_log_sum_exp: exp(100) overflows f32 unless the max is subtracted first.
  RunReduceOnWebGpu<float>("ReduceLogSumExp", {1}, {100.0f}, {0}, 0, {}, {100.0f});
  RunReduceOnWebGpu<float>("ReduceLogSumExp", {1}, {-100.0f}, {0}, 0, {}, {-100.0f});
}

TEST(ReductionOpTest, ReduceLogSumExp_SharedPath_WebGpu) {
  std::vector<float> increasing(64);
  for (size_t i = 0; i < increasing.size(); ++i) {
    increasing[i] = 0.5f * static_cast<float>(i) - 10.0f;
  }
  std::vector<float> neg_inf_and_three(64, -kInf);
  for (size_t i = 0; i < neg_inf_and_three.size(); i += 2) {
    neg_inf_and_three[i] = 3.0f;
  }
  std::vector<float> one_pos_inf(64, 0.0f);
  one_pos_inf[37] = kInf;
  TestLogSumExpRows<float>({std::vector<float>(64, 100.0f),
                            std::vector<float>(64, -100.0f),
                            std::vector<float>(64, -kInf),
                            neg_inf_and_three,
                            one_pos_inf,
                            increasing},
                           6, 1e-4f);
}

TEST(ReductionOpTest, ReduceLogSumExp_SharedPath_LongRows_WebGpu) {
  // 257-element rows make each invocation loop over several elements: 4 or 5 with several rows (64
  // invocations); with one row (256 invocations), index 256 is invocation 0's second element. If
  // the max loop misses the 1000 in a later chunk, exp(1000 - max) overflows. In sum_late every
  // element contributes and index 256 dominates.
  constexpr size_t kRowLength = 257;
  std::vector<float> max_late(kRowLength);
  std::vector<float> sum_late(kRowLength);
  for (size_t i = 0; i < kRowLength; ++i) {
    max_late[i] = 0.25f * static_cast<float>(i % 41) - 5.0f;
    sum_late[i] = -0.125f * static_cast<float>(i % 23);
  }
  std::vector<float> max_mid = max_late;
  max_late[256] = 1000.0f;
  max_mid[130] = 1000.0f;
  sum_late[256] = 3.0f;
  TestLogSumExpRows<float>({max_late, max_mid, sum_late}, 3, 1e-4f);
  TestLogSumExpRows<MLFloat16>({max_late, max_mid, sum_late}, 3, 0.01f);
  for (const auto& row : {max_late, sum_late}) {
    TestLogSumExpRows<float>({row}, 1, 1e-4f);
    TestLogSumExpRows<MLFloat16>({row}, 1, 0.01f);
  }
}

TEST(ReductionOpTest, ReduceLogSumExp_NaivePath_WebGpu) {
  TestLogSumExpRows<float>({{100.0f, 100.0f},
                            {-100.0f, -99.0f},
                            {-kInf, -kInf},
                            {-kInf, 3.0f},
                            {5.0f, -kInf},
                            {kInf, 1.0f},
                            {1.0f, kInf}},
                           1036, 1e-4f);
}

TEST(ReductionOpTest, ReduceLogSumExp_Float16_WebGpu) {
  // WebNN conformance reduce_log_sum_exp float16 4D tensor options.axes.
  const std::vector<float> input{
      0.79736328125f, 5.046875f, 8.5234375f, 1.40625f,
      0.11883544921875f, 0.285888671875f, 1.9326171875f, 3.794921875f,
      2.603515625f, 4.9375f, 4.5703125f, 0.78662109375f,
      0.210205078125f, 9.0625f, 4.1015625f, 4.59765625f,
      0.2548828125f, 1.1591796875f, 6.8046875f, 5.234375f,
      8.9140625f, 9.1640625f, 5.71875f, 0.325439453125f};
  RunReduceOnWebGpu<MLFloat16>("ReduceLogSumExp", {2, 2, 2, 3}, FloatsToMLFloat16s(input), {1, 3}, 0, {2, 2},
                               FloatsToMLFloat16s({8.5703125f, 5.5f, 9.75f, 9.203125f}), 0.01f);
}

TEST(ReductionOpTest, ReduceLogSumExp_EmptyInput_WebGpu) {
  RunReduceOnWebGpu<float>("ReduceLogSumExp", {2, 0}, {}, {1}, 0, {2}, {-kInf, -kInf});
}
#endif

}  // namespace test
}  // namespace onnxruntime
