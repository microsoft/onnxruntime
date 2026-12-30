// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#ifdef USE_WEBGPU

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <gsl/gsl>

#include "gtest/gtest.h"

#include "core/providers/webgpu/webgpu_provider_options.h"
#include "core/session/inference_session.h"
#include "core/session/onnxruntime_session_options_config_keys.h"
#include "test/providers/provider_test_utils.h"
#include "test/util/include/asserts.h"
#include "test/util/include/default_providers.h"
#include "test/util/include/test_environment.h"

namespace onnxruntime::test {
namespace {

using ONNX_NAMESPACE::TensorProto;
using ONNX_NAMESPACE::TensorProto_DataType;

enum class LikeInputType {
  kNone,
  kFloat,
  kFloat16,
  kInt32,
  kInt64,
  kBool,
};

std::unique_ptr<IExecutionProvider> CreateWebGpuProvider(bool enable_int64 = false) {
  ConfigOptions config;
  EXPECT_STATUS_OK(config.AddConfigEntry(webgpu::options::kValidationMode, "full"));
  EXPECT_STATUS_OK(config.AddConfigEntry(webgpu::options::kEnableInt64, enable_int64 ? "1" : "0"));
  EXPECT_STATUS_OK(
      config.AddConfigEntry(webgpu::options::kEnableGraphCapture, webgpu::options::kEnableGraphCapture_OFF));
  return WebGpuExecutionProviderWithOptions(config);
}

class MultiRunOpTester final : public OpTester {
 public:
  using OpTester::OpTester;

  void RunTwiceOnSameWebGpuSession(std::unique_ptr<IExecutionProvider> provider,
                                   std::vector<float>& first_output,
                                   std::vector<float>& second_output) {
    SetTestFunctionCalled();
    Model& model = BuildModel();
    ASSERT_STATUS_OK(model.MainGraph().Resolve());

    std::string serialized_model;
    ASSERT_TRUE(model.ToProto().SerializeToString(&serialized_model));

    SessionOptions session_options;
    session_options.graph_optimization_level = TransformerLevel::Default;
    ASSERT_STATUS_OK(session_options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));

    InferenceSession session{session_options, GetEnvironment()};
    ASSERT_STATUS_OK(session.RegisterExecutionProvider(std::move(provider)));

    std::istringstream model_stream(serialized_model);
    ASSERT_STATUS_OK(session.Load(model_stream));
    ASSERT_STATUS_OK(session.Initialize());

    std::unordered_map<std::string, OrtValue> feeds;
    std::vector<std::string> output_names;
    FillFeedsAndOutputNames(feeds, output_names);

    RunOptions run_options;
    std::vector<OrtValue> fetches_1;
    ASSERT_STATUS_OK(session.Run(run_options, feeds, output_names, &fetches_1));
    ASSERT_EQ(fetches_1.size(), 1u);
    const auto span_1 = fetches_1[0].Get<Tensor>().DataAsSpan<float>();
    first_output.assign(span_1.begin(), span_1.end());

    std::vector<OrtValue> fetches_2;
    ASSERT_STATUS_OK(session.Run(run_options, feeds, output_names, &fetches_2));
    ASSERT_EQ(fetches_2.size(), 1u);
    const auto span_2 = fetches_2[0].Get<Tensor>().DataAsSpan<float>();
    second_output.assign(span_2.begin(), span_2.end());
  }
};

void RunOnWebGpu(OpTester& test, std::unique_ptr<IExecutionProvider> provider) {
  SessionOptions session_options;
  session_options.graph_optimization_level = TransformerLevel::Default;
  ASSERT_STATUS_OK(session_options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
  test.Config(session_options).ConfigEp(std::move(provider)).RunWithConfig();
}

void RunOnWebGpuExpectFailure(OpTester& test,
                              std::unique_ptr<IExecutionProvider> provider,
                              const std::string& expected_error) {
  SessionOptions session_options;
  session_options.graph_optimization_level = TransformerLevel::Default;
  ASSERT_STATUS_OK(session_options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
  test.Config(session_options)
      .Config(OpTester::ExpectResult::kExpectFailure, expected_error)
      .ConfigEp(std::move(provider))
      .RunWithConfig();
}

void AddLikeInput(OpTester& test, LikeInputType input_type, const std::vector<int64_t>& dims) {
  const size_t size = static_cast<size_t>(TensorShape(dims).Size());
  switch (input_type) {
    case LikeInputType::kFloat:
      test.AddInput<float>("X", dims, std::vector<float>(size, 0.0f));
      break;
    case LikeInputType::kFloat16:
      test.AddInput<MLFloat16>("X", dims, std::vector<MLFloat16>(size, MLFloat16(0.0f)));
      break;
    case LikeInputType::kInt32:
      test.AddInput<int32_t>("X", dims, std::vector<int32_t>(size, 0));
      break;
    case LikeInputType::kInt64:
      test.AddInput<int64_t>("X", dims, std::vector<int64_t>(size, 0));
      break;
    case LikeInputType::kBool: {
      auto values = std::make_unique<bool[]>(size);
      test.AddInput<bool>("X", dims, values.get(), size);
      break;
    }
    case LikeInputType::kNone:
      break;
  }
}

void AddDummyOutput(OpTester& test, TensorProto_DataType output_dtype, const std::vector<int64_t>& dims) {
  const size_t size = static_cast<size_t>(TensorShape(dims).Size());
  if (output_dtype == TensorProto::FLOAT16) {
    test.AddOutput<MLFloat16>("Y", dims, std::vector<MLFloat16>(size, MLFloat16(0.0f)));
  } else {
    test.AddOutput<float>("Y", dims, std::vector<float>(size, 0.0f));
  }
}

std::vector<float> ExtractOutputAsFloats(const Tensor& output_tensor, TensorProto_DataType output_dtype) {
  if (output_dtype == TensorProto::FLOAT16) {
    const auto span = output_tensor.DataAsSpan<MLFloat16>();
    std::vector<float> values;
    values.reserve(span.size());
    for (const MLFloat16 val : span) {
      values.push_back(val.ToFloat());
    }
    return values;
  }

  const auto span = output_tensor.DataAsSpan<float>();
  return std::vector<float>(span.begin(), span.end());
}

struct NormalCase {
  const char* name;
  int opset_version;
  LikeInputType like_input;
  std::optional<TensorProto_DataType> dtype_attr;
  TensorProto_DataType expected_dtype;
  std::vector<int64_t> dims;
  std::optional<float> mean;
  std::optional<float> scale;
  std::optional<float> seed;
};

struct UniformCase {
  const char* name;
  int opset_version;
  LikeInputType like_input;
  std::optional<TensorProto_DataType> dtype_attr;
  TensorProto_DataType expected_dtype;
  std::vector<int64_t> dims;
  std::optional<float> low;
  std::optional<float> high;
  std::optional<float> seed;
};

void RunNormalCases(gsl::span<const NormalCase> cases) {
  for (const auto& tc : cases) {
    SCOPED_TRACE(tc.name);
    // Check provider availability before constructing OpTester because ~BaseTester() traps in Debug builds if unrun.
    auto provider = CreateWebGpuProvider(/*enable_int64=*/false);
    if (!provider) {
      GTEST_SKIP() << "WebGPU execution provider is not available.";
    }
    const bool is_like = tc.like_input != LikeInputType::kNone;
    OpTester test(is_like ? "RandomNormalLike" : "RandomNormal", tc.opset_version);
    if (tc.mean.has_value()) {
      test.AddAttribute("mean", *tc.mean);
    }
    if (tc.scale.has_value()) {
      test.AddAttribute("scale", *tc.scale);
    }
    if (tc.seed.has_value()) {
      test.AddAttribute("seed", *tc.seed);
    }
    if (tc.dtype_attr.has_value()) {
      test.AddAttribute<int64_t>("dtype", static_cast<int64_t>(*tc.dtype_attr));
    }
    if (is_like) {
      AddLikeInput(test, tc.like_input, tc.dims);
    } else {
      test.AddAttribute("shape", tc.dims);
    }
    AddDummyOutput(test, tc.expected_dtype, tc.dims);

    const float expected_mean = tc.mean.value_or(0.0f);
    const float expected_scale = tc.scale.value_or(1.0f);
    const size_t expected_size = static_cast<size_t>(TensorShape(tc.dims).Size());
    test.SetCustomOutputVerifier([&](const std::vector<OrtValue>& fetches, const std::string& provider_type) {
      ASSERT_EQ(provider_type, kWebGpuExecutionProvider);
      ASSERT_EQ(fetches.size(), 1u);
      const auto& output_tensor = fetches[0].Get<Tensor>();
      ASSERT_EQ(output_tensor.Shape(), TensorShape(tc.dims));

      const std::vector<float> values = ExtractOutputAsFloats(output_tensor, tc.expected_dtype);
      ASSERT_EQ(values.size(), expected_size);
      for (float v : values) {
        ASSERT_TRUE(std::isfinite(v));
      }

      if (expected_size == 0) {
        return;
      }

      if (expected_scale == 0.0f) {
        const float clean_mean = (expected_mean == 0.0f) ? 0.0f : expected_mean;
        const float expected_const = (tc.expected_dtype == TensorProto::FLOAT16)
                                         ? MLFloat16(clean_mean).ToFloat()
                                         : clean_mean;
        for (float v : values) {
          if (tc.expected_dtype == TensorProto::FLOAT) {
            EXPECT_EQ(std::bit_cast<uint32_t>(v), std::bit_cast<uint32_t>(expected_const));
          } else {
            EXPECT_EQ(v, expected_const);
          }
        }
        return;
      }

      if (expected_size >= 1024) {
        double sum = 0.0;
        for (float v : values) {
          sum += static_cast<double>(v);
        }
        const double sample_mean = sum / static_cast<double>(expected_size);

        double sq_diff_sum = 0.0;
        for (float v : values) {
          const double diff = static_cast<double>(v) - sample_mean;
          sq_diff_sum += diff * diff;
        }
        const double sample_std = std::sqrt(sq_diff_sum / static_cast<double>(expected_size));

        const double mean_tol = 5.0 * static_cast<double>(expected_scale) /
                                    std::sqrt(static_cast<double>(expected_size)) +
                                (tc.expected_dtype == TensorProto::FLOAT16 ? 0.02 : 0.0);
        const double std_tol = 5.0 * static_cast<double>(expected_scale) /
                                   std::sqrt(2.0 * static_cast<double>(expected_size)) +
                               (tc.expected_dtype == TensorProto::FLOAT16 ? 0.03 : 0.0);
        EXPECT_NEAR(sample_mean, static_cast<double>(expected_mean), mean_tol);
        EXPECT_NEAR(sample_std, static_cast<double>(expected_scale), std_tol);

        const double mean_abs = std::abs(static_cast<double>(expected_mean));
        const double approx_ulp =
            (tc.expected_dtype == TensorProto::FLOAT16)
                ? std::max(std::ldexp(1.0, -24), std::ldexp(mean_abs, -10))
                : std::max(static_cast<double>(std::numeric_limits<float>::denorm_min()), std::ldexp(mean_abs, -23));
        if (static_cast<double>(expected_scale) >= 16.0 * approx_ulp) {
          std::vector<float> sorted = values;
          std::sort(sorted.begin(), sorted.end());
          const size_t distinct_count = static_cast<size_t>(std::unique(sorted.begin(), sorted.end()) - sorted.begin());
          EXPECT_GT(distinct_count, std::min<size_t>(expected_size / 2u, 64u));

          if (tc.expected_dtype == TensorProto::FLOAT && expected_mean == 0.0f &&
              expected_scale >= 0.5f * std::numeric_limits<float>::min()) {
            size_t nonzero_count = 0;
            size_t neg_count = 0;
            size_t pos_count = 0;
            size_t subnormal_count = 0;
            const float flt_min = std::numeric_limits<float>::min();
            for (float v : values) {
              if (v != 0.0f) {
                ++nonzero_count;
                if (std::abs(v) < flt_min) {
                  ++subnormal_count;
                }
                if (v < 0.0f) {
                  ++neg_count;
                } else {
                  ++pos_count;
                }
              }
            }
            EXPECT_GE(nonzero_count, expected_size - expected_size / 100u);
            EXPECT_GT(neg_count, 0u);
            EXPECT_GT(pos_count, 0u);
            if (expected_scale <= flt_min) {
              EXPECT_GT(subnormal_count, 0u);
            }
          }
        }
      }
    });

    RunOnWebGpu(test, std::move(provider));
  }
}

void ProbeFp16SubnormalSupport(bool& preserved) {
  preserved = false;
  // Check provider availability before constructing OpTester because ~BaseTester() traps in Debug builds if unrun.
  auto provider = CreateWebGpuProvider(/*enable_int64=*/false);
  if (!provider) {
    GTEST_SKIP() << "WebGPU execution provider is not available.";
  }
  OpTester test("Cast", 21);
  test.AddAttribute<int64_t>("to", static_cast<int64_t>(TensorProto::FLOAT16));
  test.AddInput<float>("X", {1}, {-std::ldexp(1.0f, -20)});
  test.AddOutput<MLFloat16>("Y", {1}, {MLFloat16(0.0f)});
  test.SetCustomOutputVerifier([&preserved](const std::vector<OrtValue>& fetches, const std::string& provider_type) {
    ASSERT_EQ(provider_type, kWebGpuExecutionProvider);
    ASSERT_EQ(fetches.size(), 1u);
    preserved = fetches[0].Get<Tensor>().Data<MLFloat16>()[0].ToFloat() != 0.0f;
  });
  RunOnWebGpu(test, std::move(provider));
}

void RunUniformCases(gsl::span<const UniformCase> cases, bool fp16_subnormals_preserved = true) {
  for (const auto& tc : cases) {
    SCOPED_TRACE(tc.name);
    // Check provider availability before constructing OpTester because ~BaseTester() traps in Debug builds if unrun.
    auto provider = CreateWebGpuProvider(/*enable_int64=*/false);
    if (!provider) {
      GTEST_SKIP() << "WebGPU execution provider is not available.";
    }
    const bool is_like = tc.like_input != LikeInputType::kNone;
    OpTester test(is_like ? "RandomUniformLike" : "RandomUniform", tc.opset_version);
    if (tc.low.has_value()) {
      test.AddAttribute("low", *tc.low);
    }
    if (tc.high.has_value()) {
      test.AddAttribute("high", *tc.high);
    }
    if (tc.seed.has_value()) {
      test.AddAttribute("seed", *tc.seed);
    }
    if (tc.dtype_attr.has_value()) {
      test.AddAttribute<int64_t>("dtype", static_cast<int64_t>(*tc.dtype_attr));
    }
    if (is_like) {
      AddLikeInput(test, tc.like_input, tc.dims);
    } else {
      test.AddAttribute("shape", tc.dims);
    }
    AddDummyOutput(test, tc.expected_dtype, tc.dims);

    const float expected_low = tc.low.value_or(0.0f);
    const float expected_high = tc.high.value_or(1.0f);
    const size_t expected_size = static_cast<size_t>(TensorShape(tc.dims).Size());
    test.SetCustomOutputVerifier([&](const std::vector<OrtValue>& fetches, const std::string& provider_type) {
      ASSERT_EQ(provider_type, kWebGpuExecutionProvider);
      ASSERT_EQ(fetches.size(), 1u);
      const auto& output_tensor = fetches[0].Get<Tensor>();
      ASSERT_EQ(output_tensor.Shape(), TensorShape(tc.dims));

      const std::vector<float> values = ExtractOutputAsFloats(output_tensor, tc.expected_dtype);
      ASSERT_EQ(values.size(), expected_size);
      if (expected_low == expected_high) {
        const float clean_low = (expected_low == 0.0f) ? 0.0f : expected_low;
        const float expected_const = (tc.expected_dtype == TensorProto::FLOAT16)
                                         ? MLFloat16(clean_low).ToFloat()
                                         : clean_low;
        for (float v : values) {
          ASSERT_TRUE(std::isfinite(v));
          if (tc.expected_dtype == TensorProto::FLOAT) {
            EXPECT_EQ(std::bit_cast<uint32_t>(v), std::bit_cast<uint32_t>(expected_const));
          } else {
            EXPECT_EQ(v, expected_const);
          }
        }
        return;
      }
      for (float v : values) {
        ASSERT_TRUE(std::isfinite(v));
        ASSERT_GE(v, expected_low);
        ASSERT_LT(v, expected_high);
      }

      const double low_d = static_cast<double>(expected_low);
      const double high_d = static_cast<double>(expected_high);
      const double span = high_d - low_d;
      const double max_abs = std::max(std::abs(low_d), std::abs(high_d));
      const double approx_ulp =
          (tc.expected_dtype == TensorProto::FLOAT16)
              ? std::max(std::ldexp(1.0, -24), std::ldexp(max_abs, -10))
              : std::max(static_cast<double>(std::numeric_limits<float>::denorm_min()), std::ldexp(max_abs, -23));
      const double fp16_min_normal = std::ldexp(1.0, -14);
      const double fp16_subnormal_overlap =
          (tc.expected_dtype == TensorProto::FLOAT16)
              ? std::max(0.0, std::min(high_d, fp16_min_normal) - std::max(low_d, -fp16_min_normal))
              : 0.0;
      const bool has_substantial_fp16_subnormals = (span > 0.0) && (fp16_subnormal_overlap >= 0.1 * span);
      const bool has_fp16_subnormal_ftz_distortion = (span > 0.0) && (fp16_subnormal_overlap >= 0.01 * span);
      const bool within_dtype_range =
          (tc.expected_dtype != TensorProto::FLOAT16) || (low_d >= -65504.0 && high_d <= 65504.0);

      if (has_substantial_fp16_subnormals && fp16_subnormals_preserved && expected_size >= 1024) {
        const float min_normal = std::ldexp(1.0f, -14);
        size_t subnormal_count = 0;
        for (float v : values) {
          const float av = std::abs(v);
          if (av > 0.0f && av < min_normal) {
            ++subnormal_count;
          }
        }
        EXPECT_GT(subnormal_count, 0u);
      }

      if (within_dtype_range && expected_size >= 8 && span >= 16.0 * approx_ulp &&
          (!has_fp16_subnormal_ftz_distortion || fp16_subnormals_preserved)) {
        std::vector<float> sorted = values;
        std::sort(sorted.begin(), sorted.end());
        const size_t distinct_count = static_cast<size_t>(std::unique(sorted.begin(), sorted.end()) - sorted.begin());
        EXPECT_GT(distinct_count, std::min<size_t>(expected_size / 2u, 64u));
      }

      if (within_dtype_range && expected_low < 0.0f && expected_high > 0.0f && expected_size >= 128 &&
          -low_d >= 0.05 * span && high_d >= 0.05 * span && span >= 16.0 * approx_ulp) {
        size_t neg_count = 0;
        size_t pos_count = 0;
        for (float v : values) {
          if (v < 0.0f) {
            ++neg_count;
          } else if (v > 0.0f) {
            ++pos_count;
          }
        }
        EXPECT_GT(neg_count, 0u);
        EXPECT_GT(pos_count, 0u);
      }

      if (within_dtype_range && expected_size >= 1024 && span >= 16.0 * approx_ulp &&
          (!has_fp16_subnormal_ftz_distortion || fp16_subnormals_preserved)) {
        double sum = 0.0;
        for (float v : values) {
          sum += static_cast<double>(v);
        }
        const double sample_mean = sum / static_cast<double>(expected_size);

        double sq_diff_sum = 0.0;
        for (float v : values) {
          const double diff = static_cast<double>(v) - sample_mean;
          sq_diff_sum += diff * diff;
        }
        const double sample_std = std::sqrt(sq_diff_sum / static_cast<double>(expected_size));

        const double expected_mean = 0.5 * (low_d + high_d);
        const double expected_std = span / std::sqrt(12.0);
        const double mean_tol = 5.0 * expected_std / std::sqrt(static_cast<double>(expected_size)) + 2.0 * approx_ulp;
        const double std_tol =
            5.0 * expected_std / std::sqrt(2.0 * static_cast<double>(expected_size)) + 2.0 * approx_ulp;
        EXPECT_NEAR(sample_mean, expected_mean, mean_tol);
        EXPECT_NEAR(sample_std, expected_std, std_tol);
      }
    });

    RunOnWebGpu(test, std::move(provider));
  }
}

TEST(WebGpuRandomTest, RandomNormalAndLike) {
  const float flt_min = std::numeric_limits<float>::min();
  const std::vector<NormalCase> cases = {
      {"Normal_FP32_Vectorized_Opset7", 7, LikeInputType::kNone, TensorProto::FLOAT, TensorProto::FLOAT, {256, 256}, 1.0f, 10.0f, 123.0f},
      {"Normal_FP32_Vectorized_Opset22", 22, LikeInputType::kNone, TensorProto::FLOAT, TensorProto::FLOAT, {256, 256}, -2.5f, 4.0f, 456.0f},
      {"Normal_FP32_UnalignedRem1", 7, LikeInputType::kNone, TensorProto::FLOAT, TensorProto::FLOAT, {255, 255}, 1.0f, 10.0f, 123.0f},
      {"Normal_FP32_UnalignedRem2", 22, LikeInputType::kNone, TensorProto::FLOAT, TensorProto::FLOAT, {127, 130}, -1.0f, 5.0f, 321.0f},
      // The layout transformer requires model opset >= 7; opset 7 exercises the 1-21 kernel registration.
      {"Normal_DefaultAttrs_Opset7", 7, LikeInputType::kNone, std::nullopt, TensorProto::FLOAT, {128, 128}, std::nullopt, std::nullopt, std::nullopt},
      {"Normal_UnseededCustomAttrs", 22, LikeInputType::kNone, TensorProto::FLOAT, TensorProto::FLOAT, {128, 128}, 5.0f, 2.0f, std::nullopt},
      {"Normal_ZeroScale", 22, LikeInputType::kNone, TensorProto::FLOAT, TensorProto::FLOAT, {17}, 3.25f, 0.0f, 42.0f},
      {"Normal_NegZeroScale", 22, LikeInputType::kNone, TensorProto::FLOAT, TensorProto::FLOAT, {16}, -2.25f, -0.0f, 42.0f},
      {"Normal_SmallTail1", 22, LikeInputType::kNone, TensorProto::FLOAT, TensorProto::FLOAT, {1}, 0.0f, 1.0f, 11.0f},
      {"Normal_SmallTail3", 22, LikeInputType::kNone, TensorProto::FLOAT, TensorProto::FLOAT, {3}, 0.0f, 1.0f, 13.0f},
      {"Normal_Scalar", 22, LikeInputType::kNone, TensorProto::FLOAT, TensorProto::FLOAT, {}, -0.5f, 2.0f, 14.0f},
      {"Normal_Empty", 22, LikeInputType::kNone, TensorProto::FLOAT, TensorProto::FLOAT, {0, 4}, 0.0f, 1.0f, 15.0f},
      {"NormalLike_InferFP32_Opset7", 7, LikeInputType::kFloat, std::nullopt, TensorProto::FLOAT, {256, 256}, 1.0f, 10.0f, 123.0f},
      {"NormalLike_Int32ToFP32", 22, LikeInputType::kInt32, TensorProto::FLOAT, TensorProto::FLOAT, {128, 129}, 2.0f, 3.0f, 99.0f},
      {"NormalLike_Int64ToFP32_Int64Disabled", 22, LikeInputType::kInt64, TensorProto::FLOAT, TensorProto::FLOAT, {128, 128}, -1.5f, 2.5f, 101.0f},
      {"NormalLike_BoolToFP32", 22, LikeInputType::kBool, TensorProto::FLOAT, TensorProto::FLOAT, {33, 31}, 0.0f, 1.0f, 103.0f},
      {"NormalLike_Empty", 22, LikeInputType::kFloat, std::nullopt, TensorProto::FLOAT, {3, 0, 2}, 0.0f, 1.0f, 104.0f},
      // Tiny-scale and subnormal-mean regressions guarding against FP32 FTZ/DAZ flushing.
      {"Normal_FP32_TinyScale_FltMin", 22, LikeInputType::kNone, TensorProto::FLOAT, TensorProto::FLOAT, {4096}, 0.0f, flt_min, 107.0f},
      {"NormalLike_FP32_TinyScale_FltMin", 22, LikeInputType::kFloat, std::nullopt, TensorProto::FLOAT, {4096}, 0.0f, flt_min, 107.0f},
      {"Normal_FP32_TinyScale_HalfFltMin", 22, LikeInputType::kNone, TensorProto::FLOAT, TensorProto::FLOAT, {4096}, 0.0f, 0.5f * flt_min, 107.0f},
      {"NormalLike_FP32_TinyScale_HalfFltMin", 22, LikeInputType::kFloat, std::nullopt, TensorProto::FLOAT, {4096}, 0.0f, 0.5f * flt_min, 107.0f},
      {"NormalLike_FP32_TinyScale_Unaligned", 22, LikeInputType::kFloat, std::nullopt, TensorProto::FLOAT, {4095}, 0.5f * flt_min, 0.5f * flt_min, 107.0f},
      {"Normal_FP32_ZeroScale_PosSubnormalMean", 22, LikeInputType::kNone, TensorProto::FLOAT, TensorProto::FLOAT, {4}, 0.5f * flt_min, 0.0f, 107.0f},
      {"Normal_FP32_ZeroScale_NegSubnormalMean", 22, LikeInputType::kNone, TensorProto::FLOAT, TensorProto::FLOAT, {4}, -0.5f * flt_min, 0.0f, 107.0f},
      {"NormalLike_FP32_ZeroScale_PosSubnormalMean", 22, LikeInputType::kFloat, std::nullopt, TensorProto::FLOAT, {15}, 0.5f * flt_min, 0.0f, 107.0f},
      {"NormalLike_FP32_ZeroScale_NegSubnormalMean", 22, LikeInputType::kFloat, std::nullopt, TensorProto::FLOAT, {15}, -0.5f * flt_min, 0.0f, 107.0f},
      // Large mean + tiny scale must safely stay on kDirect without overflowing mean * 2^64.
      {"Normal_FP32_LargeMean_TinyScale", 22, LikeInputType::kNone, TensorProto::FLOAT, TensorProto::FLOAT, {16}, 1e30f, 0.5f * flt_min, 107.0f},
  };
  RunNormalCases(cases);
}

// Separate FP16 cases so non-ShaderF16 adapters that unwind on skip still run all FP32 cases above.
TEST(WebGpuRandomTest, RandomNormalAndLikeFP16) {
  const std::vector<NormalCase> cases = {
      {"Normal_FP16_Vectorized_Opset7", 7, LikeInputType::kNone, TensorProto::FLOAT16, TensorProto::FLOAT16, {256, 256}, 0.0f, 2.0f, 312.0f},
      {"Normal_FP16_Vectorized_Opset22", 22, LikeInputType::kNone, TensorProto::FLOAT16, TensorProto::FLOAT16, {256, 256}, 1.5f, 3.0f, 789.0f},
      {"Normal_FP16_UnalignedRem3", 22, LikeInputType::kNone, TensorProto::FLOAT16, TensorProto::FLOAT16, {127, 129}, 0.5f, 1.5f, 654.0f},
      {"Normal_SmallTail2", 22, LikeInputType::kNone, TensorProto::FLOAT16, TensorProto::FLOAT16, {2}, 0.0f, 1.0f, 12.0f},
      {"NormalLike_InferFP16_Opset22", 22, LikeInputType::kFloat16, std::nullopt, TensorProto::FLOAT16, {255, 255}, -0.5f, 2.0f, 312.0f},
      {"NormalLike_Int64ToFP16_Int64Disabled", 7, LikeInputType::kInt64, TensorProto::FLOAT16, TensorProto::FLOAT16, {63, 65}, 0.25f, 1.25f, 102.0f},
  };
  RunNormalCases(cases);
}

TEST(WebGpuRandomTest, RandomUniformAndLike) {
  const float tiny_base = std::ldexp(1.0f, -102);
  const float flt_min = std::numeric_limits<float>::min();
  const float flt_max = std::numeric_limits<float>::max();
  const std::vector<UniformCase> cases = {
      {"Uniform_FP32_Vectorized_Opset7", 7, LikeInputType::kNone, TensorProto::FLOAT, TensorProto::FLOAT, {256, 256}, 0.0f, 10.0f, 123.0f},
      {"Uniform_FP32_Vectorized_Opset22", 22, LikeInputType::kNone, TensorProto::FLOAT, TensorProto::FLOAT, {256, 256}, -8.0f, 4.0f, 456.0f},
      {"Uniform_FP32_UnalignedRem1", 7, LikeInputType::kNone, TensorProto::FLOAT, TensorProto::FLOAT, {255, 255}, -3.0f, 7.0f, 123.0f},
      {"Uniform_FP32_UnalignedRem2", 22, LikeInputType::kNone, TensorProto::FLOAT, TensorProto::FLOAT, {127, 130}, 10.0f, 22.0f, 321.0f},
      {"Uniform_DefaultAttrs_Opset7", 7, LikeInputType::kNone, std::nullopt, TensorProto::FLOAT, {128, 128}, std::nullopt, std::nullopt, std::nullopt},
      {"Uniform_UnseededCustomAttrs", 22, LikeInputType::kNone, TensorProto::FLOAT, TensorProto::FLOAT, {128, 128}, 10.0f, 20.0f, std::nullopt},
      {"Uniform_SmallTail3", 22, LikeInputType::kNone, TensorProto::FLOAT, TensorProto::FLOAT, {3}, -1.0f, 1.0f, 13.0f},
      {"Uniform_Scalar", 22, LikeInputType::kNone, TensorProto::FLOAT, TensorProto::FLOAT, {}, 2.0f, 5.0f, 14.0f},
      {"Uniform_Empty", 22, LikeInputType::kNone, TensorProto::FLOAT, TensorProto::FLOAT, {0, 4}, 0.0f, 1.0f, 15.0f},
      {"UniformLike_InferFP32_Opset7", 7, LikeInputType::kFloat, std::nullopt, TensorProto::FLOAT, {256, 256}, 0.0f, 10.0f, 123.0f},
      {"UniformLike_Int32ToFP32", 22, LikeInputType::kInt32, TensorProto::FLOAT, TensorProto::FLOAT, {128, 129}, -4.0f, 4.0f, 99.0f},
      {"UniformLike_Int64ToFP32_Int64Disabled", 22, LikeInputType::kInt64, TensorProto::FLOAT, TensorProto::FLOAT, {128, 128}, -2.0f, 6.0f, 101.0f},
      {"UniformLike_BoolToFP32", 22, LikeInputType::kBool, TensorProto::FLOAT, TensorProto::FLOAT, {33, 31}, 0.0f, 1.0f, 103.0f},
      {"UniformLike_Empty", 22, LikeInputType::kFloat, std::nullopt, TensorProto::FLOAT, {2, 0}, 0.0f, 1.0f, 104.0f},
      // Endpoint regression ensuring scaled/rounded results never hit the excluded upper bound `high`.
      {"Uniform_FP32_AdjacentBounds", 22, LikeInputType::kNone, TensorProto::FLOAT, TensorProto::FLOAT, {4096}, 1.0f, std::nextafter(1.0f, 2.0f), 105.0f},
      {"Uniform_FP32_NegativeToZero", 22, LikeInputType::kNone, TensorProto::FLOAT, TensorProto::FLOAT, {4096}, -1.0f, 0.0f, 106.0f},
      // Overflow-span regressions where `high - low` exceeds FLT_MAX while both bounds are finite.
      {"Uniform_FP32_OverflowSpan", 22, LikeInputType::kNone, TensorProto::FLOAT, TensorProto::FLOAT, {4096}, -2e38f, 2e38f, 107.0f},
      {"UniformLike_FP32_OverflowSpan_Unaligned", 22, LikeInputType::kFloat, std::nullopt, TensorProto::FLOAT, {4095}, -2e38f, 2e38f, 107.0f},
      {"Uniform_FP32_OverflowSpan_AsymmetricMax", 22, LikeInputType::kNone, TensorProto::FLOAT, TensorProto::FLOAT, {4096}, -std::numeric_limits<float>::max(), 1e38f, 108.0f},
      {"UniformLike_FP32_OverflowSpan_FullRange", 22, LikeInputType::kFloat, std::nullopt, TensorProto::FLOAT, {4095}, -std::numeric_limits<float>::max(), std::numeric_limits<float>::max(), 109.0f},
      // Small-span regressions where `span * 2^-24` would underflow to FP32 subnormal and flush to zero on FTZ GPUs.
      {"Uniform_FP32_SmallSpan", 22, LikeInputType::kNone, TensorProto::FLOAT, TensorProto::FLOAT, {16}, tiny_base, 1.5f * tiny_base, 107.0f},
      {"UniformLike_FP32_SmallSpan_Unaligned", 22, LikeInputType::kFloat, std::nullopt, TensorProto::FLOAT, {15}, -1.5f * tiny_base, -tiny_base, 107.0f},
      {"Uniform_FP32_SmallSpan_Large", 22, LikeInputType::kNone, TensorProto::FLOAT, TensorProto::FLOAT, {4096}, tiny_base, 1.5f * tiny_base, 107.0f},
      {"Uniform_FP32_SmallSpan_NearFltMin", 22, LikeInputType::kNone, TensorProto::FLOAT, TensorProto::FLOAT, {4096}, std::numeric_limits<float>::min(), 2.0f * std::numeric_limits<float>::min(), 107.0f},
      {"UniformLike_FP32_SmallSpan_NegNearFltMin", 22, LikeInputType::kFloat, std::nullopt, TensorProto::FLOAT, {4095}, -2.0f * std::numeric_limits<float>::min(), -std::numeric_limits<float>::min(), 107.0f},
      {"Uniform_FP32_SmallSpan_CrossZero", 22, LikeInputType::kNone, TensorProto::FLOAT, TensorProto::FLOAT, {4096}, -std::ldexp(1.0f, -104), std::ldexp(1.0f, -104), 107.0f},
      // Huge finite spans that stay on `kDirect` (span <= FLT_MAX); guards against `(r >> 8) * span` overflow.
      {"Uniform_FP32_DirectMaxFiniteSpan_NegToZero", 22, LikeInputType::kNone, TensorProto::FLOAT, TensorProto::FLOAT, {4096}, -flt_max, 0.0f, 107.0f},
      {"UniformLike_FP32_DirectMaxFiniteSpan_ZeroToPos", 22, LikeInputType::kFloat, std::nullopt, TensorProto::FLOAT, {4095}, 0.0f, flt_max, 107.0f},
      {"Uniform_FP32_DirectMaxFiniteSpan_Symmetric", 22, LikeInputType::kNone, TensorProto::FLOAT, TensorProto::FLOAT, {4096}, -0.5f * flt_max, 0.5f * flt_max, 107.0f},
      // Exact 2^-102 threshold between `kDirect` and `kScaledPow2`.
      {"Uniform_FP32_ThresholdDirect_NegToZero", 22, LikeInputType::kNone, TensorProto::FLOAT, TensorProto::FLOAT, {4096}, -tiny_base, 0.0f, 107.0f},
      {"UniformLike_FP32_ThresholdScaled_NegToZero", 22, LikeInputType::kFloat, std::nullopt, TensorProto::FLOAT, {4095}, -std::nextafter(tiny_base, 0.0f), 0.0f, 107.0f},
      // FP32 subnormal intervals (< FLT_MIN, straddling FLT_MIN, and kDirect with subnormal endpoints).
      {"Uniform_FP32_Subnormal_Positive", 22, LikeInputType::kNone, TensorProto::FLOAT, TensorProto::FLOAT, {4096}, 0.25f * flt_min, flt_min, 107.0f},
      {"UniformLike_FP32_Subnormal_ToZero", 22, LikeInputType::kFloat, std::nullopt, TensorProto::FLOAT, {4095}, -0.5f * flt_min, 0.0f, 107.0f},
      {"Uniform_FP32_Subnormal_FromZero", 22, LikeInputType::kNone, TensorProto::FLOAT, TensorProto::FLOAT, {4096}, 0.0f, flt_min, 107.0f},
      {"Uniform_FP32_Subnormal_CrossNormal", 22, LikeInputType::kNone, TensorProto::FLOAT, TensorProto::FLOAT, {4096}, 0.5f * flt_min, 2.0f * flt_min, 107.0f},
      {"UniformLike_FP32_Subnormal_Deep", 22, LikeInputType::kFloat, std::nullopt, TensorProto::FLOAT, {4095}, std::ldexp(1.0f, -140), std::ldexp(1.0f, -130), 107.0f},
      {"Uniform_FP32_Direct_SubnormalLow", 22, LikeInputType::kNone, TensorProto::FLOAT, TensorProto::FLOAT, {4096}, 0.5f * flt_min, 1.0f, 107.0f},
      {"UniformLike_FP32_Direct_SubnormalHigh", 22, LikeInputType::kFloat, std::nullopt, TensorProto::FLOAT, {4095}, -1.0f, -0.5f * flt_min, 107.0f},
      // Degenerate finite equal bounds (`low == high`) return constant outputs matching CPU/ONNX reference behavior.
      {"Uniform_FP32_EqualBounds_NonEmpty", 22, LikeInputType::kNone, TensorProto::FLOAT, TensorProto::FLOAT, {4}, 1.0f, 1.0f, 107.0f},
      {"Uniform_FP32_EqualBounds_Empty", 22, LikeInputType::kNone, TensorProto::FLOAT, TensorProto::FLOAT, {0}, 1.0f, 1.0f, 107.0f},
      {"UniformLike_FP32_EqualBounds_NonEmpty", 22, LikeInputType::kFloat, std::nullopt, TensorProto::FLOAT, {4}, 1.0f, 1.0f, 107.0f},
      {"UniformLike_FP32_EqualBounds_Unaligned", 22, LikeInputType::kFloat, std::nullopt, TensorProto::FLOAT, {15}, -3.5f, -3.5f, 107.0f},
      {"UniformLike_FP32_EqualBounds_Empty", 22, LikeInputType::kFloat, std::nullopt, TensorProto::FLOAT, {0}, 1.0f, 1.0f, 107.0f},
      {"Uniform_FP32_EqualBounds_NegZero", 22, LikeInputType::kNone, TensorProto::FLOAT, TensorProto::FLOAT, {4}, -0.0f, 0.0f, 107.0f},
      {"Uniform_FP32_EqualBounds_PosSubnormal", 22, LikeInputType::kNone, TensorProto::FLOAT, TensorProto::FLOAT, {4}, 0.5f * flt_min, 0.5f * flt_min, 107.0f},
      {"Uniform_FP32_EqualBounds_NegSubnormal", 22, LikeInputType::kNone, TensorProto::FLOAT, TensorProto::FLOAT, {4}, -0.5f * flt_min, -0.5f * flt_min, 107.0f},
      {"UniformLike_FP32_EqualBounds_PosSubnormal", 22, LikeInputType::kFloat, std::nullopt, TensorProto::FLOAT, {15}, 0.5f * flt_min, 0.5f * flt_min, 107.0f},
      {"UniformLike_FP32_EqualBounds_NegSubnormal", 22, LikeInputType::kFloat, std::nullopt, TensorProto::FLOAT, {15}, -0.5f * flt_min, -0.5f * flt_min, 107.0f},
      {"Uniform_FP32_EqualBounds_MinSubnormal", 22, LikeInputType::kNone, TensorProto::FLOAT, TensorProto::FLOAT, {4}, std::numeric_limits<float>::denorm_min(), std::numeric_limits<float>::denorm_min(), 107.0f},
      {"UniformLike_FP32_EqualBounds_NegMinSubnormal", 22, LikeInputType::kFloat, std::nullopt, TensorProto::FLOAT, {4}, -std::numeric_limits<float>::denorm_min(), -std::numeric_limits<float>::denorm_min(), 107.0f},
  };
  RunUniformCases(cases);

  // Also verify finite equal bounds (including FP32 subnormals) with default SessionOptions (CPU fallback allowed).
  for (const bool is_like : {false, true}) {
    for (const float bound : {1.0f, 0.5f * flt_min, -0.5f * flt_min}) {
      for (const std::vector<int64_t>& dims : {std::vector<int64_t>{4}, std::vector<int64_t>{0}}) {
        SCOPED_TRACE(testing::Message() << (is_like ? "RandomUniformLike" : "RandomUniform")
                                        << " fallback_allowed bound=" << bound
                                        << " size=" << TensorShape(dims).Size());
        auto provider = CreateWebGpuProvider(/*enable_int64=*/false);
        if (!provider) {
          GTEST_SKIP() << "WebGPU execution provider is not available.";
        }
        OpTester test(is_like ? "RandomUniformLike" : "RandomUniform", 22);
        test.AddAttribute("low", bound);
        test.AddAttribute("high", bound);
        if (is_like) {
          AddLikeInput(test, LikeInputType::kFloat, dims);
        } else {
          test.AddAttribute<int64_t>("dtype", static_cast<int64_t>(TensorProto::FLOAT));
          test.AddAttribute("shape", dims);
        }
        const size_t expected_size = static_cast<size_t>(TensorShape(dims).Size());
        AddDummyOutput(test, TensorProto::FLOAT, dims);
        test.SetCustomOutputVerifier([dims, expected_size, bound](const std::vector<OrtValue>& fetches,
                                                                  const std::string& /*provider_type*/) {
          ASSERT_EQ(fetches.size(), 1u);
          const auto& output_tensor = fetches[0].Get<Tensor>();
          ASSERT_EQ(output_tensor.Shape(), TensorShape(dims));
          const auto span = output_tensor.DataAsSpan<float>();
          ASSERT_EQ(span.size(), expected_size);
          for (float v : span) {
            EXPECT_EQ(std::bit_cast<uint32_t>(v), std::bit_cast<uint32_t>(bound));
          }
        });
        SessionOptions session_options;
        session_options.graph_optimization_level = TransformerLevel::Default;
        test.Config(session_options).ConfigEp(std::move(provider)).RunWithConfig();
      }
    }
  }
}

// Separate FP16 cases so non-ShaderF16 adapters that unwind on skip still run all FP32 cases above.
TEST(WebGpuRandomTest, RandomUniformAndLikeFP16) {
  bool fp16_subnormals_preserved = false;
  ProbeFp16SubnormalSupport(fp16_subnormals_preserved);
  if (::testing::Test::IsSkipped()) {
    return;
  }
  const std::vector<UniformCase> cases = {
      {"Uniform_FP16_Vectorized_Opset7", 7, LikeInputType::kNone, TensorProto::FLOAT16, TensorProto::FLOAT16, {256, 256}, -5.0f, 5.0f, 312.0f},
      {"Uniform_FP16_Vectorized_Opset22", 22, LikeInputType::kNone, TensorProto::FLOAT16, TensorProto::FLOAT16, {256, 256}, 0.0f, 8.0f, 789.0f},
      {"Uniform_FP16_UnalignedRem3", 22, LikeInputType::kNone, TensorProto::FLOAT16, TensorProto::FLOAT16, {127, 129}, -2.0f, 6.0f, 654.0f},
      {"UniformLike_InferFP16_Opset22", 22, LikeInputType::kFloat16, std::nullopt, TensorProto::FLOAT16, {255, 255}, -5.0f, 5.0f, 312.0f},
      {"UniformLike_Int64ToFP16_Int64Disabled", 7, LikeInputType::kInt64, TensorProto::FLOAT16, TensorProto::FLOAT16, {63, 65}, 1.0f, 9.0f, 102.0f},
      // Endpoint regressions ensuring scaled/rounded results never hit the excluded upper bound `high`.
      {"Uniform_FP16_UnitInterval", 22, LikeInputType::kNone, TensorProto::FLOAT16, TensorProto::FLOAT16, {256, 256}, 0.0f, 1.0f, 106.0f},
      {"Uniform_FP16_AdjacentBounds", 22, LikeInputType::kNone, TensorProto::FLOAT16, TensorProto::FLOAT16, {4096}, 1.0f, 1.0f + 1.0f / 1024.0f, 107.0f},
      {"Uniform_FP16_NegativeToZero", 22, LikeInputType::kNone, TensorProto::FLOAT16, TensorProto::FLOAT16, {256, 256}, -1.0f, 0.0f, 108.0f},
      {"UniformLike_FP16_UnitInterval_Unaligned", 22, LikeInputType::kFloat16, std::nullopt, TensorProto::FLOAT16, {255, 255}, 0.0f, 1.0f, 109.0f},
      // Lower-bound rounding regressions ensuring FP16 casts never round below `low`.
      {"Uniform_FP16_NarrowAboveOne", 22, LikeInputType::kNone, TensorProto::FLOAT16, TensorProto::FLOAT16, {16}, 1.0001f, 1.001f, 107.0f},
      {"UniformLike_FP16_NarrowAboveOne_Unaligned", 22, LikeInputType::kFloat16, std::nullopt, TensorProto::FLOAT16, {15}, 1.0001f, 1.001f, 107.0f},
      {"Uniform_FP16_NonExactDecimalBounds", 22, LikeInputType::kNone, TensorProto::FLOAT16, TensorProto::FLOAT16, {256, 256}, 0.1f, 0.2f, 107.0f},
      {"UniformLike_FP16_NonExactDecimalBounds_Unaligned", 22, LikeInputType::kFloat16, std::nullopt, TensorProto::FLOAT16, {255, 255}, 0.1f, 0.2f, 107.0f},
      // Subnormal-preservation and FTZ-safe zero-exclusion regressions.
      {"Uniform_FP16_SubnormalToZero", 22, LikeInputType::kNone, TensorProto::FLOAT16, TensorProto::FLOAT16, {4096}, -std::ldexp(1.0f, -14), 0.0f, 107.0f},
      {"UniformLike_FP16_SubnormalToZero_Unaligned", 22, LikeInputType::kFloat16, std::nullopt, TensorProto::FLOAT16, {4095}, -std::ldexp(1.0f, -14), 0.0f, 107.0f},
      {"Uniform_FP16_PositiveSubnormalLower", 22, LikeInputType::kNone, TensorProto::FLOAT16, TensorProto::FLOAT16, {4096}, std::ldexp(1.0f, -20), std::ldexp(1.0f, -13), 107.0f},
      {"UniformLike_FP16_PositiveSubnormalLower_Unaligned", 22, LikeInputType::kFloat16, std::nullopt, TensorProto::FLOAT16, {4095}, std::ldexp(1.0f, -20), std::ldexp(1.0f, -13), 107.0f},
      // Empty outputs remain valid even when the interval contains no finite FLOAT16 value.
      {"Uniform_FP16_Empty_NoValidHalf", 22, LikeInputType::kNone, TensorProto::FLOAT16, TensorProto::FLOAT16, {0, 4}, 1.0001f, 1.0002f, 107.0f},
      {"UniformLike_FP16_Empty_AboveMax", 22, LikeInputType::kFloat16, std::nullopt, TensorProto::FLOAT16, {0, 3}, 70000.0f, 80000.0f, 107.0f},
      // Saturation/overflow/tiny-cross-zero FLOAT16 boundary regressions.
      {"Uniform_FP16_MaxFiniteClamp", 22, LikeInputType::kNone, TensorProto::FLOAT16, TensorProto::FLOAT16, {256}, 65504.0f, 70000.0f, 107.0f},
      {"UniformLike_FP16_MinFiniteClamp", 22, LikeInputType::kFloat16, std::nullopt, TensorProto::FLOAT16, {255}, -70000.0f, -65503.0f, 107.0f},
      {"Uniform_FP16_OverflowSpan", 22, LikeInputType::kNone, TensorProto::FLOAT16, TensorProto::FLOAT16, {4096}, -2e38f, 2e38f, 107.0f},
      {"UniformLike_FP16_SmallSpan_CrossZero", 22, LikeInputType::kFloat16, std::nullopt, TensorProto::FLOAT16, {255}, -std::ldexp(1.0f, -105), std::ldexp(1.0f, -105), 107.0f},
      // Degenerate finite equal bounds within [-65504, 65504] return constant FLOAT16 outputs.
      {"Uniform_FP16_EqualBounds_NonEmpty", 22, LikeInputType::kNone, TensorProto::FLOAT16, TensorProto::FLOAT16, {4}, 1.0f, 1.0f, 107.0f},
      {"Uniform_FP16_EqualBounds_Empty", 22, LikeInputType::kNone, TensorProto::FLOAT16, TensorProto::FLOAT16, {0}, 1.0f, 1.0f, 107.0f},
      {"UniformLike_FP16_EqualBounds_NonEmpty", 22, LikeInputType::kFloat16, std::nullopt, TensorProto::FLOAT16, {15}, 1.0f, 1.0f, 107.0f},
      {"UniformLike_FP16_EqualBounds_Empty", 22, LikeInputType::kFloat16, std::nullopt, TensorProto::FLOAT16, {0}, 1.0f, 1.0f, 107.0f},
      {"Uniform_FP16_EqualBounds_NonExactDecimal", 22, LikeInputType::kNone, TensorProto::FLOAT16, TensorProto::FLOAT16, {16}, 0.1f, 0.1f, 107.0f},
      {"Uniform_FP16_Empty_EqualAboveMax", 22, LikeInputType::kNone, TensorProto::FLOAT16, TensorProto::FLOAT16, {0, 4}, 70000.0f, 70000.0f, 107.0f},
  };
  RunUniformCases(cases, fp16_subnormals_preserved);

  // Nonempty FLOAT16 outputs whose interval contains no finite half, or invalid bounds, must fail cleanly.
  struct InvalidFp16Case {
    const char* name;
    bool is_like;
    std::vector<int64_t> dims;
    float low;
    float high;
    const char* expected_error;
  };
  const std::vector<InvalidFp16Case> invalid_cases = {
      {"Uniform_FP16_NoValidHalf", false, {16}, 1.0001f, 1.0002f, "contains no finite FLOAT16 value"},
      {"UniformLike_FP16_NoValidHalf", true, {15}, 1.0001f, 1.0002f, "contains no finite FLOAT16 value"},
      {"Uniform_FP16_AboveMax", false, {16}, 70000.0f, 80000.0f, "contains no finite FLOAT16 value"},
      {"UniformLike_FP16_AboveMax", true, {15}, 70000.0f, 80000.0f, "contains no finite FLOAT16 value"},
      {"Uniform_FP16_BelowMin", false, {16}, -80000.0f, -70000.0f, "contains no finite FLOAT16 value"},
      {"UniformLike_FP16_BelowMin", true, {15}, -80000.0f, -70000.0f, "contains no finite FLOAT16 value"},
      {"Uniform_FP16_EqualAboveMax", false, {16}, 70000.0f, 70000.0f, "contains no finite FLOAT16 value"},
      {"UniformLike_FP16_ReversedAboveMax", true, {15}, 80000.0f, 70000.0f, "requires finite bounds with low <= high"},
      {"Uniform_FP16_ExcludedNegMax", false, {16}, -70000.0f, -65504.0f, "contains no finite FLOAT16 value"},
      {"UniformLike_FP16_LowJustAboveMax", true, {15}, std::nextafter(65504.0f, std::numeric_limits<float>::infinity()), 70000.0f, "contains no finite FLOAT16 value"},
  };
  for (const auto& tc : invalid_cases) {
    SCOPED_TRACE(tc.name);
    // Check provider availability before constructing OpTester because ~BaseTester() traps in Debug builds if unrun.
    auto provider = CreateWebGpuProvider(/*enable_int64=*/false);
    if (!provider) {
      GTEST_SKIP() << "WebGPU execution provider is not available.";
    }
    OpTester test(tc.is_like ? "RandomUniformLike" : "RandomUniform", 22);
    test.AddAttribute("low", tc.low);
    test.AddAttribute("high", tc.high);
    test.AddAttribute("seed", 107.0f);
    if (tc.is_like) {
      AddLikeInput(test, LikeInputType::kFloat16, tc.dims);
    } else {
      test.AddAttribute<int64_t>("dtype", static_cast<int64_t>(TensorProto::FLOAT16));
      test.AddAttribute("shape", tc.dims);
    }
    AddDummyOutput(test, TensorProto::FLOAT16, tc.dims);
    RunOnWebGpuExpectFailure(test, std::move(provider), tc.expected_error);
  }
}

TEST(WebGpuRandomTest, InvalidAttributes) {
  struct InvalidUniformCase {
    const char* name;
    bool is_like;
    std::vector<int64_t> dims;
    float low;
    float high;
  };
  const float inf = std::numeric_limits<float>::infinity();
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const std::vector<InvalidUniformCase> uniform_cases = {
      {"Uniform_ReversedBounds", false, {16}, 5.0f, 2.0f},
      {"Uniform_ReversedBounds_Empty", false, {0, 4}, 5.0f, 2.0f},
      {"UniformLike_ReversedBounds", true, {15}, 5.0f, 2.0f},
      {"Uniform_NegInfLow", false, {16}, -inf, 1.0f},
      {"Uniform_PosInfHigh", false, {16}, 0.0f, inf},
      {"Uniform_InfBoth", false, {16}, -inf, inf},
      {"Uniform_NaNLow", false, {16}, nan, 1.0f},
      {"UniformLike_NaNHigh", true, {15}, 0.0f, nan},
  };
  for (const auto& tc : uniform_cases) {
    SCOPED_TRACE(tc.name);
    // Check provider availability before constructing OpTester because ~BaseTester() traps in Debug builds if unrun.
    auto provider = CreateWebGpuProvider(/*enable_int64=*/false);
    if (!provider) {
      GTEST_SKIP() << "WebGPU execution provider is not available.";
    }
    OpTester test(tc.is_like ? "RandomUniformLike" : "RandomUniform", 22);
    test.AddAttribute("low", tc.low);
    test.AddAttribute("high", tc.high);
    test.AddAttribute("seed", 107.0f);
    if (tc.is_like) {
      AddLikeInput(test, LikeInputType::kFloat, tc.dims);
    } else {
      test.AddAttribute<int64_t>("dtype", static_cast<int64_t>(TensorProto::FLOAT));
      test.AddAttribute("shape", tc.dims);
    }
    AddDummyOutput(test, TensorProto::FLOAT, tc.dims);
    RunOnWebGpuExpectFailure(test, std::move(provider), "requires finite bounds with low <= high");
  }

  struct InvalidNormalCase {
    const char* name;
    bool is_like;
    std::vector<int64_t> dims;
    float mean;
    float scale;
  };
  const std::vector<InvalidNormalCase> normal_cases = {
      {"Normal_NegativeScale", false, {16}, 0.0f, -1.0f},
      {"Normal_NegativeScale_Empty", false, {0, 4}, 0.0f, -1.0f},
      {"NormalLike_NegativeTinyScale", true, {15}, 0.0f, -1e-6f},
      {"Normal_NaNMean", false, {16}, nan, 1.0f},
      {"Normal_PosInfMean", false, {16}, inf, 1.0f},
      {"Normal_NegInfMean", false, {16}, -inf, 1.0f},
      {"Normal_NaNScale", false, {16}, 0.0f, nan},
      {"NormalLike_PosInfScale", true, {15}, 0.0f, inf},
  };
  for (const auto& tc : normal_cases) {
    SCOPED_TRACE(tc.name);
    // Check provider availability before constructing OpTester because ~BaseTester() traps in Debug builds if unrun.
    auto provider = CreateWebGpuProvider(/*enable_int64=*/false);
    if (!provider) {
      GTEST_SKIP() << "WebGPU execution provider is not available.";
    }
    OpTester test(tc.is_like ? "RandomNormalLike" : "RandomNormal", 22);
    test.AddAttribute("mean", tc.mean);
    test.AddAttribute("scale", tc.scale);
    test.AddAttribute("seed", 107.0f);
    if (tc.is_like) {
      AddLikeInput(test, LikeInputType::kFloat, tc.dims);
    } else {
      test.AddAttribute<int64_t>("dtype", static_cast<int64_t>(TensorProto::FLOAT));
      test.AddAttribute("shape", tc.dims);
    }
    AddDummyOutput(test, TensorProto::FLOAT, tc.dims);
    RunOnWebGpuExpectFailure(test, std::move(provider), "requires finite mean and finite scale >= 0");
  }
}

TEST(WebGpuRandomTest, SeedDeterminismVectorScalarEquivalenceAndRunProgression) {
  auto capture_nth_run = [](const char* op_name, const std::vector<int64_t>& dims, std::optional<float> seed,
                            int num_run_calls, std::vector<float>& captured) {
    // Check provider availability before constructing OpTester because ~BaseTester() traps in Debug builds if unrun.
    auto provider = CreateWebGpuProvider(/*enable_int64=*/false);
    if (!provider) {
      GTEST_SKIP() << "WebGPU execution provider is not available.";
    }
    OpTester test(op_name, 22);
    if (seed.has_value()) {
      test.AddAttribute("seed", *seed);
    }
    test.AddAttribute("shape", dims);
    test.AddAttribute<int64_t>("dtype", TensorProto::FLOAT);
    test.AddOutput<float>("Y", dims, std::vector<float>(static_cast<size_t>(TensorShape(dims).Size()), 0.0f));
    test.SetNumRunCalls(num_run_calls);
    test.SetCustomOutputVerifier([&captured](const std::vector<OrtValue>& fetches, const std::string& provider_type) {
      ASSERT_EQ(provider_type, kWebGpuExecutionProvider);
      ASSERT_EQ(fetches.size(), 1u);
      const auto span = fetches[0].Get<Tensor>().DataAsSpan<float>();
      captured.assign(span.begin(), span.end());
    });
    RunOnWebGpu(test, std::move(provider));
  };

  for (const char* op_name : {"RandomNormal", "RandomUniform"}) {
    SCOPED_TRACE(op_name);

    // 1. Two independent sessions with the same seed (including negative seed) must match bit-for-bit.
    for (float seed : {42.0f, -42.0f}) {
      std::vector<float> run_a;
      std::vector<float> run_b;
      capture_nth_run(op_name, {16}, seed, 1, run_a);
      if (::testing::Test::IsSkipped()) {
        return;
      }
      capture_nth_run(op_name, {16}, seed, 1, run_b);
      ASSERT_EQ(run_a.size(), 16u);
      EXPECT_EQ(run_a, run_b);
    }

    // 2. Different seeds must produce distinct sequences.
    std::vector<float> seed_1;
    std::vector<float> seed_2;
    capture_nth_run(op_name, {16}, 100.0f, 1, seed_1);
    capture_nth_run(op_name, {16}, 101.0f, 1, seed_2);
    EXPECT_NE(seed_1, seed_2);

    // 3. Vectorized path (size=8, components=4) and scalar-tail path (size=7, components=1) must share
    // the exact same Philox prefix for identical seed.
    std::vector<float> aligned_8;
    std::vector<float> unaligned_7;
    capture_nth_run(op_name, {8}, 777.0f, 1, aligned_8);
    capture_nth_run(op_name, {7}, 777.0f, 1, unaligned_7);
    ASSERT_EQ(aligned_8.size(), 8u);
    ASSERT_EQ(unaligned_7.size(), 7u);
    for (size_t i = 0; i < 7; ++i) {
      EXPECT_EQ(aligned_8[i], unaligned_7[i]) << "Mismatch at index " << i;
    }

    // 4. Consecutive Run() calls on the same session must deterministically advance the Philox counter offset.
    std::vector<float> first_call;
    std::vector<float> second_call_a;
    std::vector<float> second_call_b;
    capture_nth_run(op_name, {16}, 777.0f, 1, first_call);
    capture_nth_run(op_name, {16}, 777.0f, 2, second_call_a);
    capture_nth_run(op_name, {16}, 777.0f, 2, second_call_b);
    ASSERT_EQ(second_call_a.size(), 16u);
    EXPECT_NE(first_call, second_call_a);
    EXPECT_EQ(second_call_a, second_call_b);

    // 5. Unseeded Run() calls must advance PhiloxGenerator::Default() within the same session (graph capture off).
    for (const bool is_like : {false, true}) {
      const std::string unseeded_op = is_like ? std::string(op_name) + "Like" : std::string(op_name);
      SCOPED_TRACE(unseeded_op);
      auto provider = CreateWebGpuProvider(/*enable_int64=*/false);
      if (!provider) {
        GTEST_SKIP() << "WebGPU execution provider is not available.";
      }
      const std::vector<int64_t> dims{16};
      MultiRunOpTester test(unseeded_op, 22);
      if (is_like) {
        AddLikeInput(test, LikeInputType::kFloat, dims);
      } else {
        test.AddAttribute("shape", dims);
        test.AddAttribute<int64_t>("dtype", TensorProto::FLOAT);
      }
      AddDummyOutput(test, TensorProto::FLOAT, dims);
      std::vector<float> unseeded_first;
      std::vector<float> unseeded_second;
      test.RunTwiceOnSameWebGpuSession(std::move(provider), unseeded_first, unseeded_second);
      ASSERT_EQ(unseeded_first.size(), 16u);
      ASSERT_EQ(unseeded_second.size(), 16u);
      EXPECT_NE(unseeded_first, unseeded_second);
    }
  }
}

}  // namespace
}  // namespace onnxruntime::test

#endif  // USE_WEBGPU
