// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "core/common/float8.h"
#include "core/providers/webgpu/math/subgroup_matrix_config.h"
#include "core/providers/webgpu/program_cache_key.h"
#include "core/providers/webgpu/shader_helper.h"
#include "core/providers/webgpu/webgpu_context.h"
#include "core/session/onnxruntime_session_options_config_keys.h"
#include "test/common/tensor_op_test_utils.h"
#include "test/providers/provider_test_utils.h"
#include "test/util/include/default_providers.h"

namespace onnxruntime {
namespace test {

#if defined(USE_WEBGPU) && !defined(DISABLE_FLOAT8_TYPES)
namespace {
class SubgroupIdTestProgram final : public webgpu::Program<SubgroupIdTestProgram> {
 public:
  SubgroupIdTestProgram() : Program{"SubgroupIdTest"} {}
  Status GenerateShaderCode(webgpu::ShaderHelper&) const override { return Status::OK(); }
};

void RunFp8MatMul(const std::vector<int64_t>& a_dims, int64_t n, int64_t block_size,
                  bool with_a_scale, bool with_bias, bool distinct_rows = false) {
  auto ep = DefaultWebGpuExecutionProvider();
  if (!ep) {
    GTEST_SKIP() << "WebGPU execution provider is not available";
  }

  const auto k = a_dims.back();
  int64_t m = 1;
  for (size_t i = 0; i + 1 < a_dims.size(); ++i) {
    m *= a_dims[i];
  }
  const auto blocks = (k + block_size - 1) / block_size;
  std::vector<MLFloat16> a;
  std::vector<Float8E4M3FN> b;
  std::vector<float> scales;
  std::vector<MLFloat16> biases;
  for (int64_t i = 0; i < m * k; ++i) {
    a.emplace_back(0.125f * static_cast<float>((i % 11) - 5) +
                   (distinct_rows ? 0.015625f * static_cast<float>(i / k) : 0.0f));
  }
  for (int64_t i = 0; i < n; ++i) {
    biases.emplace_back(static_cast<float>((i % 5) - 2) * 0.25f);
    for (int64_t j = 0; j < blocks; ++j) {
      scales.push_back(0.125f * static_cast<float>(1 + (i + j) % 4));
    }
    for (int64_t j = 0; j < k; ++j) {
      b.emplace_back(0.25f * static_cast<float>(((i * 3 + j) % 9) - 4), true);
    }
  }

  std::vector<MLFloat16> expected;
  expected.reserve(m * n);
  for (int64_t row = 0; row < m; ++row) {
    for (int64_t col = 0; col < n; ++col) {
      float sum = 0.0f;
      for (int64_t j = 0; j < k; ++j) {
        float activation = a[row * k + j].ToFloat();
        if (with_a_scale) {
          activation = MLFloat16(Float8E4M3FN(activation / 0.375f, true).ToFloat() * 0.375f).ToFloat();
        }
        const auto weight = MLFloat16(b[col * k + j].ToFloat() *
                                      scales[col * blocks + j / block_size])
                                .ToFloat();
        sum += activation * weight;
      }
      expected.emplace_back(MLFloat16(sum + (with_bias ? biases[col].ToFloat() : 0.0f)));
    }
  }

  std::vector<int64_t> output_dims(a_dims.begin(), a_dims.end());
  output_dims.back() = n;
  OpTester test("MatMulBlockQuantizedFp8Weight", 1, onnxruntime::kMSDomain);
  test.AddAttribute("block_size", block_size);
  test.AddInput<MLFloat16>("A", a_dims, a);
  test.AddInput<Float8E4M3FN>("B", {n, k}, b, /*is_initializer=*/true);
  test.AddInput<float>("b_scale", {n, blocks}, scales, /*is_initializer=*/true);
  if (with_a_scale) {
    test.AddInput<float>("a_scale", {}, {0.375f}, /*is_initializer=*/true);
  } else {
    test.AddOptionalInputEdge<float>();
  }
  if (with_bias) {
    test.AddInput<MLFloat16>("bias", {n}, biases);
  }
  test.AddOutput<MLFloat16>("Y", output_dims, expected);
  test.SetOutputTolerance(0.03f);
  SessionOptions options;
  ASSERT_STATUS_OK(options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
  std::vector<std::unique_ptr<IExecutionProvider>> providers;
  providers.push_back(std::move(ep));
  test.Run(options, OpTester::ExpectResult::kExpectSuccess, {}, {}, nullptr, &providers);
}

bool SupportsFp8MatrixPath() {
  const auto& context = webgpu::WebGpuContextFactory::DefaultContext();
  bool supported = false;
  if (context.Instance().HasWGSLLanguageFeature(wgpu::WGSLLanguageFeatureName::SubgroupId) &&
      context.DeviceHasFeature(wgpu::FeatureName::ChromiumExperimentalSubgroupMatrix)) {
    const auto& configs = context.SubgroupMatrixConfigs();
    const auto& adapter = context.AdapterInfo();
    supported = webgpu::detail::SelectSubgroupMatrixConfigFromAdapterConfigs(
                    {configs.configs, configs.configCount}, adapter.subgroupMinSize, adapter.subgroupMaxSize,
                    context.DeviceHasFeature(wgpu::FeatureName::SubgroupSizeControl),
                    {{wgpu::SubgroupMatrixComponentType::F16, wgpu::SubgroupMatrixComponentType::F32,
                      16, 16, 16, 32, false}})
                    .has_value();
  }
  webgpu::WebGpuContextFactory::ReleaseContext(0);
  return supported;
}
}  // namespace

TEST(MatMulBlockQuantizedFp8WeightTest, SubgroupIdIsOptInAndCacheKeyed) {
  if (!DefaultWebGpuExecutionProvider()) {
    GTEST_SKIP() << "WebGPU execution provider is not available";
  }
  const auto& context = webgpu::WebGpuContextFactory::DefaultContext();
  SubgroupIdTestProgram program;
  const auto original_key = webgpu::CalculateProgramCacheKey(program, {}, {});
  webgpu::ShaderHelper ordinary_shader(program, program.Metadata(), context, {}, {}, 1, 1, 1);
  ASSERT_STATUS_OK(ordinary_shader.Init());
  std::string ordinary_code;
  std::vector<int> ordinary_ranks;
  ASSERT_STATUS_OK(ordinary_shader.GenerateSourceCode(ordinary_code, ordinary_ranks));
  EXPECT_EQ(ordinary_code.find("@builtin(subgroup_id)"), std::string::npos);

  program.SetUseSubgroupId(true);
  EXPECT_NE(original_key, webgpu::CalculateProgramCacheKey(program, {}, {}));
  webgpu::ShaderHelper matrix_shader(program, program.Metadata(), context, {}, {}, 1, 1, 1);
  const bool supported = context.DeviceHasFeature(wgpu::FeatureName::Subgroups) &&
                         context.Instance().HasWGSLLanguageFeature(wgpu::WGSLLanguageFeatureName::SubgroupId);
  const auto status = matrix_shader.Init();
  EXPECT_EQ(status.IsOK(), supported);
  if (supported) {
    std::string matrix_code;
    std::vector<int> matrix_ranks;
    ASSERT_STATUS_OK(matrix_shader.GenerateSourceCode(matrix_code, matrix_ranks));
    EXPECT_NE(matrix_code.find("@builtin(subgroup_id)"), std::string::npos);
    EXPECT_NE(matrix_code.find("@builtin(num_subgroups)"), std::string::npos);
  }
  webgpu::WebGpuContextFactory::ReleaseContext(0);
}

TEST(MatMulBlockQuantizedFp8WeightTest, DecodeRankOneOddBytes) {
  RunFp8MatMul({3}, 1, 2, false, false);
}

TEST(MatMulBlockQuantizedFp8WeightTest, ScalarDispatchBeyondWebGpuDimensionLimit) {
  RunFp8MatMul({1, 1}, 65537, 1, false, false);
}

TEST(MatMulBlockQuantizedFp8WeightTest, DecodeWithBlockScalesAndBias) {
  RunFp8MatMul({1, 33}, 19, 16, false, true);
}

TEST(MatMulBlockQuantizedFp8WeightTest, ActivationQdqBatched) {
  RunFp8MatMul({2, 3, 33}, 19, 16, true, true);
}

TEST(MatMulBlockQuantizedFp8WeightTest, MatrixTailWithBlockScales) {
  if (!DefaultWebGpuExecutionProvider()) {
    GTEST_SKIP() << "WebGPU execution provider is not available";
  }
  if (!SupportsFp8MatrixPath()) {
    GTEST_SKIP() << "16x16x16 FP16/F32 subgroup matrix with subgroup size 32 is unavailable";
  }
  RunFp8MatMul({9, 33}, 19, 16, false, true);
}

TEST(MatMulBlockQuantizedFp8WeightTest, MatrixWithActivationQdq) {
  if (!DefaultWebGpuExecutionProvider()) {
    GTEST_SKIP() << "WebGPU execution provider is not available";
  }
  if (!SupportsFp8MatrixPath()) {
    GTEST_SKIP() << "16x16x16 FP16/F32 subgroup matrix with subgroup size 32 is unavailable";
  }
  RunFp8MatMul({8, 32}, 16, 32, true, false);
}

TEST(MatMulBlockQuantizedFp8WeightTest, MatrixSubgroupTilesAndSecondWorkgroup) {
  if (!DefaultWebGpuExecutionProvider()) {
    GTEST_SKIP() << "WebGPU execution provider is not available";
  }
  if (!SupportsFp8MatrixPath()) {
    GTEST_SKIP() << "16x16x16 FP16/F32 subgroup matrix with subgroup size 32 is unavailable";
  }
  RunFp8MatMul({64, 16}, 16, 16, false, false, true);
  RunFp8MatMul({65, 16}, 16, 16, false, false, true);
}

TEST(MatMulBlockQuantizedFp8WeightTest, SubnormalSignedWeightsAndBias) {
  auto ep = DefaultWebGpuExecutionProvider();
  if (!ep) {
    GTEST_SKIP() << "WebGPU execution provider is not available";
  }
  const std::vector<Float8E4M3FN> b{
      Float8E4M3FN(uint8_t{0x01}, Float8E4M3FN::FromBits()),
      Float8E4M3FN(uint8_t{0x87}, Float8E4M3FN::FromBits()),
      Float8E4M3FN(0.5625f, true),
      Float8E4M3FN(-1.0f, true)};
  float expected = 0.25f;
  for (const auto weight : b) {
    expected += weight.ToFloat();
  }
  OpTester test("MatMulBlockQuantizedFp8Weight", 1, onnxruntime::kMSDomain);
  test.AddAttribute("block_size", int64_t{4});
  test.AddInput<MLFloat16>("A", {1, 4}, std::vector<MLFloat16>(4, MLFloat16(1.0f)));
  test.AddInput<Float8E4M3FN>("B", {1, 4}, b, true);
  test.AddInput<float>("b_scale", {1, 1}, {1.0f});
  test.AddOptionalInputEdge<float>();
  test.AddInput<MLFloat16>("bias", {1}, {MLFloat16(0.25f)});
  test.AddOutput<MLFloat16>("Y", {1, 1}, {MLFloat16(expected)});
  SessionOptions options;
  ASSERT_STATUS_OK(options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
  std::vector<std::unique_ptr<IExecutionProvider>> providers;
  providers.push_back(std::move(ep));
  test.Run(options, OpTester::ExpectResult::kExpectSuccess, {}, {}, nullptr, &providers);
}

TEST(MatMulBlockQuantizedFp8WeightTest, ActivationQdqPreservesNaN) {
  auto ep = DefaultWebGpuExecutionProvider();
  if (!ep) {
    GTEST_SKIP() << "WebGPU execution provider is not available";
  }
  const float nan = std::numeric_limits<float>::quiet_NaN();
  OpTester test("MatMulBlockQuantizedFp8Weight", 1, onnxruntime::kMSDomain);
  test.AddAttribute("block_size", int64_t{1});
  test.AddInput<MLFloat16>("A", {2, 1}, ToFloat16({nan, 1.0f}));
  test.AddInput<Float8E4M3FN>("B", {1, 1}, {Float8E4M3FN(1.0f, true)}, true);
  test.AddInput<float>("b_scale", {1, 1}, {1.0f});
  test.AddInput<float>("a_scale", {}, {0.375f});
  test.AddOutput<MLFloat16>("Y", {2, 1}, ToFloat16({nan, 1.03125f}));
  SessionOptions options;
  ASSERT_STATUS_OK(options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
  std::vector<std::unique_ptr<IExecutionProvider>> providers;
  providers.push_back(std::move(ep));
  test.Run(options, OpTester::ExpectResult::kExpectSuccess, {}, {}, nullptr, &providers);
}

TEST(MatMulBlockQuantizedFp8WeightTest, ActivationQdqTieAndSaturation) {
  auto ep = DefaultWebGpuExecutionProvider();
  if (!ep) {
    GTEST_SKIP() << "WebGPU execution provider is not available";
  }
  OpTester test("MatMulBlockQuantizedFp8Weight", 1, onnxruntime::kMSDomain);
  test.AddAttribute("block_size", int64_t{1});
  test.AddInput<MLFloat16>("A", {7, 1},
                           ToFloat16({0.3984375f, -0.3984375f, 0.4453125f, -0.4453125f,
                                      200.0f, -200.0f, 0.0f}));
  test.AddInput<Float8E4M3FN>("B", {1, 1}, {Float8E4M3FN(1.0f, true)}, true);
  test.AddInput<float>("b_scale", {1, 1}, {1.0f});
  test.AddInput<float>("a_scale", {}, {0.375f});
  test.AddOutput<MLFloat16>("Y", {7, 1},
                            ToFloat16({0.375f, -0.375f, 0.46875f, -0.46875f,
                                       168.0f, -168.0f, 0.0f}));
  SessionOptions options;
  ASSERT_STATUS_OK(options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
  std::vector<std::unique_ptr<IExecutionProvider>> providers;
  providers.push_back(std::move(ep));
  test.Run(options, OpTester::ExpectResult::kExpectSuccess, {}, {}, nullptr, &providers);
}

TEST(MatMulBlockQuantizedFp8WeightTest, ActivationQdqAdjacentEvenAndOddTies) {
  for (float scale : {0.375f, 0.75f, 1.0f}) {
    auto ep = DefaultWebGpuExecutionProvider();
    if (!ep) {
      GTEST_SKIP() << "WebGPU execution provider is not available";
    }
    const float factor = scale / 0.375f;
    const float delta = factor * 0.000244140625f;
    const float even_tie = factor * 0.3984375f;
    const float odd_tie = factor * 0.4453125f;
    OpTester test("MatMulBlockQuantizedFp8Weight", 1, onnxruntime::kMSDomain);
    test.AddAttribute("block_size", int64_t{1});
    test.AddInput<MLFloat16>("A", {6, 1},
                             ToFloat16({even_tie - delta, even_tie, even_tie + delta,
                                        odd_tie - delta, odd_tie, odd_tie + delta}));
    test.AddInput<Float8E4M3FN>("B", {1, 1}, {Float8E4M3FN(1.0f, true)}, true);
    test.AddInput<float>("b_scale", {1, 1}, {1.0f});
    test.AddInput<float>("a_scale", {}, {scale});
    test.AddOutput<MLFloat16>("Y", {6, 1},
                              ToFloat16({factor * 0.375f, factor * 0.375f, factor * 0.421875f,
                                         factor * 0.421875f, factor * 0.46875f, factor * 0.46875f}));
    SessionOptions options;
    ASSERT_STATUS_OK(options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
    std::vector<std::unique_ptr<IExecutionProvider>> providers;
    providers.push_back(std::move(ep));
    test.Run(options, OpTester::ExpectResult::kExpectSuccess, {}, {}, nullptr, &providers);
  }
}

TEST(MatMulBlockQuantizedFp8WeightTest, ActivationQdqReciprocalMidpoint) {
  auto ep = DefaultWebGpuExecutionProvider();
  if (!ep) {
    GTEST_SKIP() << "WebGPU execution provider is not available";
  }
  constexpr float scale = 1.21603262424469f;
  const auto input = ToFloat16({0.0272979736328125f, 0.027313232421875f, 0.0273284912109375f});
  ASSERT_LT(input[1].ToFloat() * (1.0f / scale), 0.0224609375f);

  OpTester test("MatMulBlockQuantizedFp8Weight", 1, onnxruntime::kMSDomain);
  test.AddAttribute("block_size", int64_t{1});
  test.AddInput<MLFloat16>("A", {3, 1}, input);
  test.AddInput<Float8E4M3FN>("B", {1, 1}, {Float8E4M3FN(1.0f, true)}, true);
  test.AddInput<float>("b_scale", {1, 1}, {1.0f});
  test.AddInput<float>("a_scale", {}, {scale});
  test.AddOutput<MLFloat16>("Y", {3, 1},
                            ToFloat16({0.021484375f * scale, 0.021484375f * scale, 0.0234375f * scale}));
  SessionOptions options;
  ASSERT_STATUS_OK(options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
  std::vector<std::unique_ptr<IExecutionProvider>> providers;
  providers.push_back(std::move(ep));
  test.Run(options, OpTester::ExpectResult::kExpectSuccess, {}, {}, nullptr, &providers);
}

TEST(MatMulBlockQuantizedFp8WeightTest, EmptyReductionWithBias) {
  RunFp8MatMul({2, 0}, 3, 16, false, true);
}

TEST(MatMulBlockQuantizedFp8WeightTest, EmptyOutput) {
  RunFp8MatMul({0, 16}, 3, 16, false, false);
}

TEST(MatMulBlockQuantizedFp8WeightTest, InvalidScaleShape) {
  auto ep = DefaultWebGpuExecutionProvider();
  if (!ep) {
    GTEST_SKIP() << "WebGPU execution provider is not available";
  }
  OpTester test("MatMulBlockQuantizedFp8Weight", 1, onnxruntime::kMSDomain);
  test.AddAttribute("block_size", int64_t{16});
  test.AddInput<MLFloat16>("A", {1, 17}, std::vector<MLFloat16>(17, MLFloat16(1.0f)));
  test.AddInput<Float8E4M3FN>("B", {1, 17}, std::vector<Float8E4M3FN>(17, Float8E4M3FN(1.0f, true)));
  test.AddInput<float>("b_scale", {1, 1}, {1.0f});
  test.AddOutput<MLFloat16>("Y", {1, 1}, {MLFloat16(17.0f)});
  SessionOptions options;
  ASSERT_STATUS_OK(options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
  std::vector<std::unique_ptr<IExecutionProvider>> providers;
  providers.push_back(std::move(ep));
  test.Run(options, OpTester::ExpectResult::kExpectFailure, "b_scale must have shape", {}, nullptr, &providers);
}

#endif

}  // namespace test
}  // namespace onnxruntime
