// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "gtest/gtest.h"
#include "test/providers/provider_test_utils.h"
#include "test/common/tensor_op_test_utils.h"
#include "test/util/include/default_providers.h"

#if defined(USE_CUDA)
#include "test/common/cuda_op_test_utils.h"
#endif

using namespace std;
namespace onnxruntime {
namespace test {

template <typename T>
class InstanceNormalizationOpTest : public ::testing::Test {
};
using InstanceNormalizationOpTestTypes = ::testing::Types<float, MLFloat16>;
TYPED_TEST_SUITE(InstanceNormalizationOpTest, InstanceNormalizationOpTestTypes);

// Disable TensorRT on some of the tests because its parser doesn't support weight as input

TYPED_TEST(InstanceNormalizationOpTest, InstanceNorm) {
  auto run_test = [](bool is_initializer) {
    OpTester test("InstanceNormalization");
    test.AddAttribute("epsilon", 0.3F);

    vector<float> input = {3.1513367F, 9.283596F, 1.4546119F, 5.4617004F,
                           8.519701F, 1.2382338F, 1.7930176F, 5.1099434F,
                           7.9195533F, 7.638727F, 8.065445F, 3.8082376F,

                           2.3667817F, 2.8248506F, 3.7754705F, 5.861325F,
                           5.058735F, 3.2787242F, 3.6843839F, 9.755121F,
                           2.7902672F, 7.3974323F, 8.283609F, 8.488337F};
    vector<int64_t> input_dims = {2, 3, 4};
    test.AddInput<TypeParam>("input", input_dims, GetTypedArray<TypeParam>(input));

    // vector<float> scale = {2.1F, 0.1F, 1.F};
    vector<float> scale = {1.0F, 1.0F, 1.F};
    vector<int64_t> scale_dims = {3};
    test.AddInput<TypeParam>("scale", scale_dims, GetTypedArray<TypeParam>(scale), is_initializer);

    // vector<float> B = {2.3F, 1.5F, 0.F};
    vector<float> B = {0.0F, 0.0F, 0.F};
    vector<int64_t> B_dims = {3};
    test.AddInput<TypeParam>("B", B_dims, GetTypedArray<TypeParam>(B), is_initializer);

    vector<float> expected_output = {-0.56495477F, 1.48930046F, -1.13334329F, 0.20899761F,
                                     1.46688162F, -0.98600774F, -0.79911913F, 0.31824524F,
                                     0.57370438F, 0.42193634F, 0.6525492F, -1.64818992F,

                                     -0.92380346F, -0.60808484F, 0.04711878F, 1.48476953F,
                                     -0.14644464F, -0.82262872F, -0.66852817F, 1.63760153F,
                                     -1.65898662F, 0.27618144F, 0.64840618F, 0.734399F};
    test.AddOutput<TypeParam>("Y", input_dims, GetTypedArray<TypeParam>(expected_output));
#ifdef USE_WEBGPU
    if constexpr (std::is_same<TypeParam, MLFloat16>::value) {
      test.SetOutputTolerance(0.005F, 0.005F);
    }
#endif
    test.Run(OpTester::ExpectResult::kExpectSuccess, "", {kTensorrtExecutionProvider});
  };
  run_test(false);
  run_test(true);
}

TYPED_TEST(InstanceNormalizationOpTest, InstanceNormBatch1) {
  auto run_test = [](bool is_initializer) {
    OpTester test("InstanceNormalization");
    test.AddAttribute("epsilon", 0.3F);

    vector<float> input = {3.1513367F, 9.283596F, 1.4546119F, 5.4617004F,
                           8.519701F, 1.2382338F, 1.7930176F, 5.1099434F,
                           7.9195533F, 7.638727F, 8.065445F, 3.8082376F};
    vector<int64_t> input_dims = {1, 3, 4};
    test.AddInput<TypeParam>("input", input_dims, GetTypedArray<TypeParam>(input));

    vector<float> scale = {1.0F, 1.0F, 1.F};
    vector<int64_t> scale_dims = {3};
    test.AddInput<TypeParam>("scale", scale_dims, GetTypedArray<TypeParam>(scale), is_initializer);

    vector<float> B = {0.0F, 0.0F, 0.F};
    vector<int64_t> B_dims = {3};
    test.AddInput<TypeParam>("B", B_dims, GetTypedArray<TypeParam>(B), is_initializer);

    vector<float> expected_output = {-0.56495477F, 1.48930046F, -1.13334329F, 0.20899761F,
                                     1.46688162F, -0.98600774F, -0.79911913F, 0.31824524F,
                                     0.57370438F, 0.42193634F, 0.6525492F, -1.64818992F};
    test.AddOutput<TypeParam>("Y", input_dims, GetTypedArray<TypeParam>(expected_output));
#ifdef USE_WEBGPU
    if constexpr (std::is_same<TypeParam, MLFloat16>::value) {
      test.SetOutputTolerance(0.005F, 0.005F);
    }
#endif
    test.Run(OpTester::ExpectResult::kExpectSuccess, "", {kTensorrtExecutionProvider});
  };
  run_test(false);
  run_test(true);
}

TEST(InstanceNormalizationOpTest, InstanceNormBatch2) {
  OpTester test("InstanceNormalization");
  test.AddAttribute("epsilon", 0.3F);

  vector<float> input = {3.1513367F, 9.283596F, 1.4546119F, 5.4617004F,
                         8.519701F, 1.2382338F, 1.7930176F, 5.1099434F,
                         7.9195533F, 7.638727F, 8.065445F, 3.8082376F,

                         3.1513367F, 9.283596F, 1.4546119F, 5.4617004F,
                         8.519701F, 1.2382338F, 1.7930176F, 5.1099434F,
                         7.9195533F, 7.638727F, 8.065445F, 3.8082376F};
  vector<int64_t> input_dims = {2, 3, 4};
  test.AddInput<float>("input", input_dims, input);

  vector<float> scale = {1.0F, 1.0F, 1.F};
  vector<int64_t> scale_dims = {3};
  test.AddInput<float>("scale", scale_dims, scale);

  vector<float> B = {0.0F, 0.0F, 0.F};
  vector<int64_t> B_dims = {3};
  test.AddInput<float>("B", B_dims, B);

  vector<float> expected_output = {-0.56495477F, 1.48930046F, -1.13334329F, 0.20899761F,
                                   1.46688162F, -0.98600774F, -0.79911913F, 0.31824524F,
                                   0.57370438F, 0.42193634F, 0.6525492F, -1.64818992F,

                                   -0.56495477F, 1.48930046F, -1.13334329F, 0.20899761F,
                                   1.46688162F, -0.98600774F, -0.79911913F, 0.31824524F,
                                   0.57370438F, 0.42193634F, 0.6525492F, -1.64818992F};

  test.AddOutput<float>("Y", input_dims, expected_output);
  test.Run(OpTester::ExpectResult::kExpectSuccess, "", {kTensorrtExecutionProvider});
}

// Only a few EPs have float 16 support
#if defined(USE_CUDA) || defined(USE_COREML) || defined(USE_WEBGPU)

TEST(InstanceNormalizationOpTest, InstanceNormBatch1_fp16) {
  OpTester test("InstanceNormalization");
  test.AddAttribute("epsilon", 0.3F);

  vector<float> input = {3.1513367F, 9.283596F, 1.4546119F, 5.4617004F,
                         8.519701F, 1.2382338F, 1.7930176F, 5.1099434F,
                         7.9195533F, 7.638727F, 8.065445F, 3.8082376F};
  vector<int64_t> input_dims = {1, 3, 4};

  vector<float> scale = {1.0F, 1.0F, 1.F};
  vector<int64_t> scale_dims = {3};

  vector<float> B = {0.0F, 0.0F, 0.F};
  vector<int64_t> B_dims = {3};

  vector<float> expected_output = {-0.56495477F, 1.48930046F, -1.13334329F, 0.20899761F,
                                   1.46688162F, -0.98600774F, -0.79911913F, 0.31824524F,
                                   0.57370438F, 0.42193634F, 0.6525492F, -1.64818992F};

  constexpr size_t input_size = 1 * 3 * 4;

  vector<MLFloat16> input_fp16(input_size);
  vector<MLFloat16> scale_fp16(3);
  vector<MLFloat16> B_fp16(3);
  vector<MLFloat16> expected_output_fp16(input_size);

  ConvertFloatToMLFloat16(input.data(), input_fp16.data(), input_size);
  ConvertFloatToMLFloat16(scale.data(), scale_fp16.data(), 3);
  ConvertFloatToMLFloat16(B.data(), B_fp16.data(), 3);
  ConvertFloatToMLFloat16(expected_output.data(), expected_output_fp16.data(), input_size);

  test.AddInput<MLFloat16>("X", input_dims, input_fp16);
  test.AddInput<MLFloat16>("scale", {3}, scale_fp16);
  test.AddInput<MLFloat16>("B", {3}, B_fp16);
  test.AddOutput<MLFloat16>("Y", input_dims, expected_output_fp16);
#ifdef USE_WEBGPU
  test.SetOutputTolerance(0.005F, 0.005F);
#endif
  test.Run(OpTester::ExpectResult::kExpectSuccess, "", {kTensorrtExecutionProvider});
}

TEST(InstanceNormalizationOpTest, InstanceNormBatch2_fp16) {
  OpTester test("InstanceNormalization");
  test.AddAttribute("epsilon", 0.3F);

  vector<float> input = {3.1513367F, 9.283596F, 1.4546119F, 5.4617004F,
                         8.519701F, 1.2382338F, 1.7930176F, 5.1099434F,
                         7.9195533F, 7.638727F, 8.065445F, 3.8082376F,

                         3.1513367F, 9.283596F, 1.4546119F, 5.4617004F,
                         8.519701F, 1.2382338F, 1.7930176F, 5.1099434F,
                         7.9195533F, 7.638727F, 8.065445F, 3.8082376F};
  vector<int64_t> input_dims = {2, 3, 4};

  vector<float> scale = {1.0F, 1.0F, 1.F};
  vector<int64_t> scale_dims = {3};

  vector<float> B = {0.0F, 0.0F, 0.F};
  vector<int64_t> B_dims = {3};

  vector<float> expected_output = {-0.56495477F, 1.48930046F, -1.13334329F, 0.20899761F,
                                   1.46688162F, -0.98600774F, -0.79911913F, 0.31824524F,
                                   0.57370438F, 0.42193634F, 0.6525492F, -1.64818992F,

                                   -0.56495477F, 1.48930046F, -1.13334329F, 0.20899761F,
                                   1.46688162F, -0.98600774F, -0.79911913F, 0.31824524F,
                                   0.57370438F, 0.42193634F, 0.6525492F, -1.64818992F};

  constexpr size_t input_size = 2 * 3 * 4;

  vector<MLFloat16> input_fp16(input_size);
  vector<MLFloat16> scale_fp16(3);
  vector<MLFloat16> B_fp16(3);
  vector<MLFloat16> expected_output_fp16(input_size);

  ConvertFloatToMLFloat16(input.data(), input_fp16.data(), input_size);
  ConvertFloatToMLFloat16(scale.data(), scale_fp16.data(), 3);
  ConvertFloatToMLFloat16(B.data(), B_fp16.data(), 3);
  ConvertFloatToMLFloat16(expected_output.data(), expected_output_fp16.data(), input_size);

  test.AddInput<MLFloat16>("X", input_dims, input_fp16);
  test.AddInput<MLFloat16>("scale", {3}, scale_fp16);
  test.AddInput<MLFloat16>("B", {3}, B_fp16);
  test.AddOutput<MLFloat16>("Y", input_dims, expected_output_fp16);
#ifdef USE_WEBGPU
  test.SetOutputTolerance(0.005F, 0.005F);
#endif
  test.Run(OpTester::ExpectResult::kExpectSuccess, "", {kTensorrtExecutionProvider});
}

#endif

#ifdef USE_CUDA
TEST(InstanceNormalizationOpTest, InstanceNormEmptyChannel_Cuda) {
  if (!HasCudaEnvironment(0)) {
    GTEST_SKIP() << "CUDA not available";
  }

  OpTester test("InstanceNormalization");
  test.AddAttribute("epsilon", 0.3F);

  test.AddInput<float>("input", {2, 0, 4, 4}, {});
  test.AddInput<float>("scale", {0}, {});
  test.AddInput<float>("B", {0}, {});
  test.AddOutput<float>("Y", {2, 0, 4, 4}, {});

  std::vector<std::unique_ptr<IExecutionProvider>> cuda_only_ep;
  cuda_only_ep.push_back(DefaultCudaExecutionProvider());
  test.Run(OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &cuda_only_ep);
}

TEST(InstanceNormalizationOpTest, InstanceNormEmptyBatch_Cuda) {
  if (!HasCudaEnvironment(0)) {
    GTEST_SKIP() << "CUDA not available";
  }

  OpTester test("InstanceNormalization");
  test.AddAttribute("epsilon", 0.3F);

  test.AddInput<float>("input", {0, 3, 4, 4}, {});
  test.AddInput<float>("scale", {3}, {1.0f, 1.0f, 1.0f});
  test.AddInput<float>("B", {3}, {0.0f, 0.0f, 0.0f});
  test.AddOutput<float>("Y", {0, 3, 4, 4}, {});

  std::vector<std::unique_ptr<IExecutionProvider>> cuda_only_ep;
  cuda_only_ep.push_back(DefaultCudaExecutionProvider());
  test.Run(OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &cuda_only_ep);
}
#endif

TEST(InstanceNormalizationOpTest, InstanceNorm_2) {
  OpTester test("InstanceNormalization");
  test.AddAttribute("epsilon", 0.3F);

  vector<float> input = {2.676342F, 4.1100464F, 4.570907F,
                         5.8493505F, 4.772751F, 7.1669755F,
                         2.8400702F, 8.903057F, 1.2464883F,
                         7.034208F, 4.755743F, 6.0282083F,
                         2.2634823F, 2.7829134F, 8.206701F,
                         9.7143545F, 3.8208177F, 7.2309036F,
                         8.887503F, 9.05146F, 1.7653979F,
                         1.351493F, 2.5284739F, 8.903282F,
                         1.8851215F, 4.7899685F, 9.621006F,
                         5.7984877F, 7.226894F, 3.8396406F,
                         7.1785083F, 8.511631F, 1.1645945F,
                         7.751299F, 9.89975F, 7.733491F};
  vector<int64_t> input_dims = {2, 3, 2, 1, 3};
  test.AddInput<float>("input", input_dims, input);

  vector<float> scale = {4.753198F, 7.4829206F, 1.0010294F};
  vector<int64_t> scale_dims = {3};
  test.AddInput<float>("scale", scale_dims, scale);

  vector<float> B = {3.720993F, 2.320803F, 1.8310473F};
  vector<int64_t> B_dims = {3};
  test.AddInput<float>("B", B_dims, B);

  vector<float> expected_output = {-3.1855264F, 1.3537457F, 2.8128836F,
                                   6.860582F, 3.451944F, 11.032334F,
                                   -4.252796F, 13.116836F, -8.8181925F,
                                   7.7628374F, 1.2353455F, 4.880785F,
                                   0.6543751F, 0.83380324F, 2.7073524F,
                                   3.2281437F, 1.1923285F, 2.3702807F,
                                   8.316614F, 8.533577F, -1.1079268F,
                                   -1.6556396F, -0.098163605F, 8.337496F,
                                   -8.482306F, 0.1348517F, 14.466003F,
                                   3.1265988F, 7.3639297F, -2.684272F,
                                   1.88028F, 2.353724F, -0.25549555F,
                                   2.0837004F, 2.8466992F, 2.0773761F};
  test.AddOutput<float>("Y", input_dims, expected_output);
  test.Run(OpTester::ExpectResult::kExpectSuccess, "", {kTensorrtExecutionProvider});
}

TEST(InstanceNormalizationOpTest, InstanceNormNCHW) {
  OpTester test("InstanceNormalization");
  test.AddAttribute("epsilon", 0.009999999776482582f);

  vector<float> input = {1.0f, 2.0f, 3.0f, 2.0f, 2.0f, 2.0f};
  vector<int64_t> input_dims = {1, 2, 1, 3};
  test.AddInput<float>("input", input_dims, input);

  vector<float> scale = {1.0f, 1.0f};
  vector<int64_t> scale_dims = {2};
  test.AddInput<float>("scale", scale_dims, scale);

  vector<float> B = {0.0f, 2.0f};
  vector<int64_t> B_dims = {2};
  test.AddInput<float>("B", B_dims, B);

  vector<float> expected_output = {-1.21566f, 0.0f, 1.21566f, 2.0f, 2.0f, 2.0f};
  test.AddOutput<float>("Y", input_dims, expected_output);

  test.Run(OpTester::ExpectResult::kExpectSuccess, "", {
                                                           kTensorrtExecutionProvider,
                                                       });
}

TEST(InstanceNormalizationOpTest, InstanceNormLargeSpatial_TwoStage) {
  auto run_case = [](const vector<int64_t>& dims, float epsilon) {
    OpTester test("InstanceNormalization");
    test.AddAttribute("epsilon", epsilon);

    const int64_t batch = dims[0];
    const int64_t channels = dims[1];
    const int64_t spatial = dims[2];
    const size_t total = static_cast<size_t>(batch * channels * spatial);
    vector<float> input(total);
    vector<float> scale(static_cast<size_t>(channels));
    vector<float> bias(static_cast<size_t>(channels));
    for (int64_t c = 0; c < channels; ++c) {
      scale[static_cast<size_t>(c)] = 0.75f + 0.5f * static_cast<float>(c);
      bias[static_cast<size_t>(c)] = -0.25f + 0.3f * static_cast<float>(c);
    }
    vector<float> expected(total);
    for (int64_t n = 0; n < batch; ++n) {
      for (int64_t c = 0; c < channels; ++c) {
        const size_t base = static_cast<size_t>((n * channels + c) * spatial);
        double sum = 0.0;
        double sum_sq = 0.0;
        for (int64_t s = 0; s < spatial; ++s) {
          const float v = std::sin(static_cast<float>((n + 1) * 0.13 + (c + 1) * 0.29 + s * 0.017)) * 2.0f + 0.5f;
          input[base + static_cast<size_t>(s)] = v;
          sum += static_cast<double>(v);
          sum_sq += static_cast<double>(v) * static_cast<double>(v);
        }
        const double mean = sum / static_cast<double>(spatial);
        const double var = std::max(sum_sq / static_cast<double>(spatial) - mean * mean, 0.0);
        const double inv_std = 1.0 / std::sqrt(var + static_cast<double>(epsilon));
        for (int64_t s = 0; s < spatial; ++s) {
          expected[base + static_cast<size_t>(s)] =
              static_cast<float>((static_cast<double>(input[base + static_cast<size_t>(s)]) - mean) * inv_std *
                                     static_cast<double>(scale[static_cast<size_t>(c)]) +
                                 static_cast<double>(bias[static_cast<size_t>(c)]));
        }
      }
    }

    test.AddInput<float>("input", dims, input);
    test.AddInput<float>("scale", {channels}, scale);
    test.AddInput<float>("B", {channels}, bias);
    test.AddOutput<float>("Y", dims, expected);
    test.SetOutputAbsErr("Y", 1e-4f);
    test.SetOutputRelErr("Y", 1e-4f);
    test.Run(OpTester::ExpectResult::kExpectSuccess, "", {kTensorrtExecutionProvider});
  };

  // Vectorized (components=4) single-unit 2-stage reduction.
  run_case({1, 1, 16384}, 1e-5f);
  // Scalar (components=1) odd spatial length with remainder partitioning.
  run_case({2, 1, 9001}, 1e-5f);
}

TEST(InstanceNormalizationOpTest, InstanceNormLargeSpatial_TwoStage_fp16) {
  OpTester test("InstanceNormalization");
  const float epsilon = 1e-5f;
  test.AddAttribute("epsilon", epsilon);

  const vector<int64_t> dims = {1, 2, 16384};
  const int64_t channels = dims[1];
  const int64_t spatial = dims[2];
  const size_t total = static_cast<size_t>(channels * spatial);
  vector<float> input_f(total);
  vector<float> scale_f = {1.25f, 0.8f};
  vector<float> bias_f = {0.1f, -0.2f};
  vector<float> expected_f(total);

  for (int64_t c = 0; c < channels; ++c) {
    const size_t base = static_cast<size_t>(c * spatial);
    double sum = 0.0;
    double sum_sq = 0.0;
    for (int64_t s = 0; s < spatial; ++s) {
      const float v = MLFloat16(std::cos(static_cast<float>((c + 1) * 0.37 + s * 0.011)) * 1.5f).ToFloat();
      input_f[base + static_cast<size_t>(s)] = v;
      sum += static_cast<double>(v);
      sum_sq += static_cast<double>(v) * static_cast<double>(v);
    }
    const double mean = sum / static_cast<double>(spatial);
    const double var = std::max(sum_sq / static_cast<double>(spatial) - mean * mean, 0.0);
    const double inv_std = 1.0 / std::sqrt(var + static_cast<double>(epsilon));
    for (int64_t s = 0; s < spatial; ++s) {
      expected_f[base + static_cast<size_t>(s)] =
          static_cast<float>((static_cast<double>(input_f[base + static_cast<size_t>(s)]) - mean) * inv_std *
                                 static_cast<double>(scale_f[static_cast<size_t>(c)]) +
                             static_cast<double>(bias_f[static_cast<size_t>(c)]));
    }
  }

  test.AddInput<MLFloat16>("input", dims, ToFloat16(input_f));
  test.AddInput<MLFloat16>("scale", {channels}, ToFloat16(scale_f));
  test.AddInput<MLFloat16>("B", {channels}, ToFloat16(bias_f));
  test.AddOutput<MLFloat16>("Y", dims, ToFloat16(expected_f));
  test.SetOutputAbsErr("Y", 5e-3f);
  test.SetOutputRelErr("Y", 5e-3f);
  test.Run(OpTester::ExpectResult::kExpectSuccess, "", {kTensorrtExecutionProvider});
}

#if defined(USE_WEBGPU)
TEST(InstanceNormalizationOpTest, InstanceNormWebGpu_SegmentedAndSpareWorkgroups) {
  auto run_limited = [](const vector<int64_t>& dims, uint64_t max_binding, uint32_t max_wg_dim) {
    WebGpuExecutionProviderTestOptions options{};
    options.max_storage_buffer_binding_size = max_binding;
    options.max_compute_workgroups_per_dimension = max_wg_dim;
    auto provider = WebGpuExecutionProviderWithTestOptions(options);
    if (!provider) {
      GTEST_SKIP() << "Artificial device limits require the native test factory.";
    }

    const float epsilon = 1e-5f;
    const int64_t batch = dims[0];
    const int64_t channels = dims[1];
    const int64_t spatial = dims[2];
    const size_t total = static_cast<size_t>(batch * channels * spatial);
    vector<float> input(total);
    vector<float> scale(static_cast<size_t>(channels), 1.25f);
    vector<float> bias(static_cast<size_t>(channels), -0.5f);
    vector<float> expected(total);

    for (int64_t n = 0; n < batch; ++n) {
      for (int64_t c = 0; c < channels; ++c) {
        const size_t base = static_cast<size_t>((n * channels + c) * spatial);
        double sum = 0.0;
        double sum_sq = 0.0;
        for (int64_t s = 0; s < spatial; ++s) {
          const float v = std::sin(static_cast<float>((n + 1) * 0.19 + (c + 1) * 0.31 + s * 0.43)) * 1.5f;
          input[base + static_cast<size_t>(s)] = v;
          sum += static_cast<double>(v);
          sum_sq += static_cast<double>(v) * static_cast<double>(v);
        }
        const double mean = sum / static_cast<double>(spatial);
        const double var = std::max(sum_sq / static_cast<double>(spatial) - mean * mean, 0.0);
        const double inv_std = 1.0 / std::sqrt(var + static_cast<double>(epsilon));
        for (int64_t s = 0; s < spatial; ++s) {
          expected[base + static_cast<size_t>(s)] =
              static_cast<float>((static_cast<double>(input[base + static_cast<size_t>(s)]) - mean) * inv_std * 1.25 -
                                 0.5);
        }
      }
    }

    OpTester test("InstanceNormalization");
    test.AddAttribute("epsilon", epsilon);
    test.AddInput<float>("input", dims, input);
    test.AddInput<float>("scale", {channels}, scale);
    test.AddInput<float>("B", {channels}, bias);
    test.AddOutput<float>("Y", dims, expected);
    test.SetOutputAbsErr("Y", 1e-4f);
    test.SetOutputRelErr("Y", 1e-4f);
    test.ConfigEp(std::move(provider)).RunWithConfig();
  };

  // 2-stage path over segmented storage buffers (557056 B / 262144 B = 3 segments; 7 buffers <= WebGPU min 8)
  // with 34 partial workgroups (reshaped to 6x6, 2 spare) and 17 final workgroups (reshaped to 5x5, 8 spare),
  // exercising spare-workgroup guards in both statistics shaders.
  run_limited({17, 1, 8192}, 262144, 16);
  // 1-stage path with 85 workgroups reshaped to 10x10 (15 spare workgroups) over segmented buffers
  // (5440 B / 2048 B = 3 segments; 7 buffers <= WebGPU min 8).
  run_limited({85, 1, 16}, 2048, 16);
}

TEST(InstanceNormalizationOpTest, InstanceNormWebGpu_EmptyTensor) {
  auto provider = DefaultWebGpuExecutionProvider();
  if (!provider) {
    GTEST_SKIP() << "WebGPU execution provider is not available.";
  }
  OpTester test("InstanceNormalization");
  test.AddAttribute("epsilon", 1e-5f);
  test.AddInput<float>("input", {0, 2, 16}, {});
  test.AddInput<float>("scale", {2}, {1.0f, 1.0f});
  test.AddInput<float>("B", {2}, {0.0f, 0.0f});
  test.AddOutput<float>("Y", {0, 2, 16}, {});
  test.ConfigEp(std::move(provider)).RunWithConfig();
}

TEST(InstanceNormalizationOpTest, InstanceNormWebGpu_TwoStage_LargeMeanVarianceAccuracy) {
  auto run_centered_case = [](int64_t spatial, float offset, float amplitude, float abs_err) {
    auto provider = DefaultWebGpuExecutionProvider();
    if (!provider) {
      GTEST_SKIP() << "WebGPU execution provider is not available.";
    }
    constexpr float epsilon = 1e-5f;
    const vector<int64_t> dims = {1, 1, spatial};
    vector<float> input(static_cast<size_t>(spatial));
    double sum = 0.0;
    for (int64_t s = 0; s < spatial; ++s) {
      const float v = offset + std::sin(static_cast<float>(s * 0.017)) * amplitude;
      input[static_cast<size_t>(s)] = v;
      sum += static_cast<double>(v);
    }
    const double mean = sum / static_cast<double>(spatial);
    double centered_sq_sum = 0.0;
    for (int64_t s = 0; s < spatial; ++s) {
      const double diff = static_cast<double>(input[static_cast<size_t>(s)]) - mean;
      centered_sq_sum += diff * diff;
    }
    const double var = centered_sq_sum / static_cast<double>(spatial);
    const double inv_std = 1.0 / std::sqrt(var + static_cast<double>(epsilon));
    vector<float> expected(static_cast<size_t>(spatial));
    for (int64_t s = 0; s < spatial; ++s) {
      expected[static_cast<size_t>(s)] =
          static_cast<float>((static_cast<double>(input[static_cast<size_t>(s)]) - mean) * inv_std);
    }

    OpTester test("InstanceNormalization");
    test.AddAttribute("epsilon", epsilon);
    test.AddInput<float>("input", dims, input);
    test.AddInput<float>("scale", {1}, {1.0f});
    test.AddInput<float>("B", {1}, {0.0f});
    test.AddOutput<float>("Y", dims, expected);
    test.SetOutputAbsErr("Y", abs_err);
    test.SetOutputRelErr("Y", abs_err);
    test.ConfigEp(std::move(provider)).RunWithConfig();
  };

  // Near-constant FP32 inputs with a large nonzero mean (1e4^2 = 1e8, ULP = 8.0 >> var ~ 0.06):
  // raw E[x^2] - E[x]^2 cancels to zero and amplifies output via 1/sqrt(eps), whereas two-stage
  // guarded-shift Welford/Chan preserves centered variance accuracy on both vectorized (16384)
  // and scalar (9001) paths.
  run_centered_case(16384, 10000.0f, 0.35f, 1e-4f);
  run_centered_case(9001, 10000.0f, 0.35f, 1e-4f);

  // Sparse 1-ULP perturbation around 32768 on [1, 1, 2049]: unshifted Welford rounds away small
  // mean updates at full input magnitude, while guarded-shift Welford + separate (x - ref) - mean_delta
  // keeps error below 1e-5 against the FP64 centered reference (y[0] ~ +1.10867).
  {
    auto provider = DefaultWebGpuExecutionProvider();
    if (!provider) {
      GTEST_SKIP() << "WebGPU execution provider is not available.";
    }
    constexpr int64_t spatial = 2049;
    constexpr float epsilon = 1e-5f;
    const vector<int64_t> dims = {1, 1, spatial};
    vector<float> input(static_cast<size_t>(spatial), 32768.0f);
    double sum = 0.0;
    for (int64_t s = 0; s < spatial; ++s) {
      if (s % 16 == 0) {
        input[static_cast<size_t>(s)] = 32768.00390625f;
      }
      sum += static_cast<double>(input[static_cast<size_t>(s)]);
    }
    const double mean = sum / static_cast<double>(spatial);
    double centered_sq_sum = 0.0;
    for (int64_t s = 0; s < spatial; ++s) {
      const double diff = static_cast<double>(input[static_cast<size_t>(s)]) - mean;
      centered_sq_sum += diff * diff;
    }
    const double var = centered_sq_sum / static_cast<double>(spatial);
    const double inv_std = 1.0 / std::sqrt(var + static_cast<double>(epsilon));
    vector<float> expected(static_cast<size_t>(spatial));
    for (int64_t s = 0; s < spatial; ++s) {
      expected[static_cast<size_t>(s)] =
          static_cast<float>((static_cast<double>(input[static_cast<size_t>(s)]) - mean) * inv_std);
    }

    OpTester test("InstanceNormalization");
    test.AddAttribute("epsilon", epsilon);
    test.AddInput<float>("input", dims, input);
    test.AddInput<float>("scale", {1}, {1.0f});
    test.AddInput<float>("B", {1}, {0.0f});
    test.AddOutput<float>("Y", dims, expected);
    test.SetOutputAbsErr("Y", 1e-5f);
    test.SetOutputRelErr("Y", 1e-5f);
    test.ConfigEp(std::move(provider)).RunWithConfig();
  }

  // Single-stage constant input with a large nonzero value: storing the mean in reference (with
  // zero residual) ensures subtraction happens before scaling so fused FMA cannot expose rounding
  // error from a pre-multiplied -mean * scale term.
  {
    auto provider = DefaultWebGpuExecutionProvider();
    if (!provider) {
      GTEST_SKIP() << "WebGPU execution provider is not available.";
    }
    constexpr int64_t spatial = 16;
    const vector<int64_t> dims = {1, 1, spatial};
    vector<float> input(static_cast<size_t>(spatial), 10000.0f);
    vector<float> expected(static_cast<size_t>(spatial), 0.0f);

    OpTester test("InstanceNormalization");
    test.AddAttribute("epsilon", 1e-5f);
    test.AddInput<float>("input", dims, input);
    test.AddInput<float>("scale", {1}, {1.0f});
    test.AddInput<float>("B", {1}, {0.0f});
    test.AddOutput<float>("Y", dims, expected);
    test.SetOutputAbsErr("Y", 1e-5f);
    test.SetOutputRelErr("Y", 1e-5f);
    test.ConfigEp(std::move(provider)).RunWithConfig();
  }
}
#endif

}  // namespace test
}  // namespace onnxruntime
