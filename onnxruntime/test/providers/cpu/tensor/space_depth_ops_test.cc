// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <limits>
#include <random>
#include <string>
#include <type_traits>
#include <unordered_set>

#include "gtest/gtest.h"
#include "test/providers/provider_test_utils.h"
#include "test/util/include/default_providers.h"
#include "core/framework/allocator.h"
#include "core/framework/utils.h"
#include "core/providers/cpu/tensor/space_depth_ops.h"
#include "core/mlas/inc/mlas.h"
#include "test/unittest_util/graph_transform_test_builder.h"
#include "test/util/include/default_providers.h"
#include "test/util/include/inference_session_wrapper.h"

namespace onnxruntime {
namespace test {

template <typename T>
class TensorOpTest : public ::testing::Test {
};

using TensorOpTestTypes = ::testing::Types<float, MLFloat16, uint8_t, int8_t>;
TYPED_TEST_SUITE(TensorOpTest, TensorOpTestTypes);

TEST(TensorOpTest, RejectsNonPositiveBlocksizeBeforeShapeArithmetic) {
  auto allocator = std::make_shared<CPUAllocator>();
  Tensor input(DataTypeImpl::GetType<float>(), TensorShape({1, 1, 2, 2}), allocator);

  for (const auto& [blocksize, is_space_to_depth] :
       std::vector<std::pair<int64_t, bool>>{{0, true}, {-1, false}}) {
    int64_t batch = 0;
    int64_t input_depth = 0;
    int64_t input_height = 0;
    int64_t input_width = 0;
    int64_t output_depth = 0;
    int64_t output_height = 0;
    int64_t output_width = 0;
    const auto status = space_depth_internal::InputValidationsAndOutputDimsCalc(
        blocksize, input, batch, input_depth, input_height, input_width,
        output_depth, output_height, output_width, is_space_to_depth);
    EXPECT_EQ(status.Code(), common::StatusCode::INVALID_ARGUMENT);
    EXPECT_THAT(status.ErrorMessage(), testing::HasSubstr("blocksize to be greater than 0"));
  }
}

TEST(TensorOpTest, RejectsBlocksizeWhoseSquareExceedsInt64) {
  auto allocator = std::make_shared<CPUAllocator>();
  Tensor input(DataTypeImpl::GetType<float>(), TensorShape({1, 1, 2, 2}), allocator);
  int64_t batch = 0;
  int64_t input_depth = 0;
  int64_t input_height = 0;
  int64_t input_width = 0;
  int64_t output_depth = 0;
  int64_t output_height = 0;
  int64_t output_width = 0;

  const auto status = space_depth_internal::InputValidationsAndOutputDimsCalc(
      int64_t{1} << 32, input, batch, input_depth, input_height, input_width,
      output_depth, output_height, output_width, false);

  EXPECT_EQ(status.Code(), common::StatusCode::INVALID_ARGUMENT);
  EXPECT_THAT(status.ErrorMessage(), testing::HasSubstr("multiple of (block_size * block_size)"));
}

TEST(TensorOpTest, SpaceToDepthOpset28Modes) {
  constexpr int64_t blocksize = 2;
  const std::vector<float> input = {0.f, 1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f,
                                    8.f, 9.f, 10.f, 11.f, 12.f, 13.f, 14.f, 15.f};

  for (const auto& [mode, expected] : std::vector<std::pair<std::string, std::vector<float>>>{
           {"DCR", {0.f, 2.f, 8.f, 10.f, 1.f, 3.f, 9.f, 11.f, 4.f, 6.f, 12.f, 14.f, 5.f, 7.f, 13.f, 15.f}},
           {"CRD", {0.f, 2.f, 1.f, 3.f, 4.f, 6.f, 5.f, 7.f, 8.f, 10.f, 9.f, 11.f, 12.f, 14.f, 13.f, 15.f}}}) {
    OpTester test("SpaceToDepth", 28);
    test.SetAllowUnreleasedOnnxOpset();
    test.AddAttribute("blocksize", blocksize);
    test.AddAttribute("mode", mode.c_str());
    test.AddInput<float>("input", {1, 2, 2, 4}, input);
    test.AddOutput<float>("output", {1, 8, 1, 2}, expected);
    std::vector<std::unique_ptr<IExecutionProvider>> execution_providers;
    execution_providers.push_back(DefaultCpuExecutionProvider());
    test.Run(OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &execution_providers);
  }
}

TEST(TensorOpTest, SpaceToDepthOpset28BlocksizeThree) {
  OpTester test("SpaceToDepth", 28);
  test.SetAllowUnreleasedOnnxOpset();
  test.AddAttribute("blocksize", int64_t{3});
  test.AddAttribute("mode", "CRD");
  test.AddInput<float>("input", {1, 1, 3, 6},
                       {0.f, 1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f, 8.f,
                        9.f, 10.f, 11.f, 12.f, 13.f, 14.f, 15.f, 16.f, 17.f});
  test.AddOutput<float>("output", {1, 9, 1, 2},
                        {0.f, 3.f, 1.f, 4.f, 2.f, 5.f, 6.f, 9.f, 7.f,
                         10.f, 8.f, 11.f, 12.f, 15.f, 13.f, 16.f, 14.f, 17.f});
  test.Run();
}

#if defined(USE_CUDA) && defined(ENABLE_CUDA_NHWC_OPS)
TEST(TensorOpTest, SpaceToDepthOpset28NhwcCrd) {
  auto cuda_provider = DefaultCudaExecutionProvider();
  if (cuda_provider == nullptr) {
    GTEST_SKIP() << "CUDA execution provider is not available.";
  }

  OpTester test("SpaceToDepth", 28, kMSInternalNHWCDomain);
  test.SetAllowUnreleasedOnnxOpset();
  test.AddAttribute("blocksize", int64_t{2});
  test.AddAttribute("mode", "CRD");
  test.AddInput<float>("input", {1, 2, 4, 2},
                       {0.f, 1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f,
                        8.f, 9.f, 10.f, 11.f, 12.f, 13.f, 14.f, 15.f});
  test.AddOutput<float>("output", {1, 1, 2, 8},
                        {0.f, 2.f, 8.f, 10.f, 1.f, 3.f, 9.f, 11.f,
                         4.f, 6.f, 12.f, 14.f, 5.f, 7.f, 13.f, 15.f});

  std::vector<std::unique_ptr<IExecutionProvider>> execution_providers;
  execution_providers.push_back(std::move(cuda_provider));
  test.Run(OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &execution_providers);
}
#endif

TEST(TensorOpTest, DepthToSpaceOpset28Modes) {
  constexpr int64_t blocksize = 2;
  const std::vector<float> expected = {0.f, 1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f,
                                       8.f, 9.f, 10.f, 11.f, 12.f, 13.f, 14.f, 15.f};

  for (const auto& [mode, input] : std::vector<std::pair<std::string, std::vector<float>>>{
           {"DCR", {0.f, 2.f, 8.f, 10.f, 1.f, 3.f, 9.f, 11.f, 4.f, 6.f, 12.f, 14.f, 5.f, 7.f, 13.f, 15.f}},
           {"CRD", {0.f, 2.f, 1.f, 3.f, 4.f, 6.f, 5.f, 7.f, 8.f, 10.f, 9.f, 11.f, 12.f, 14.f, 13.f, 15.f}}}) {
    OpTester test("DepthToSpace", 28);
    test.SetAllowUnreleasedOnnxOpset();
    test.AddAttribute("blocksize", blocksize);
    test.AddAttribute("mode", mode.c_str());
    test.AddInput<float>("input", {1, 8, 1, 2}, input);
    test.AddOutput<float>("output", {1, 2, 2, 4}, expected);
    test.Run();
  }
}

TEST(TensorOpTest, DepthToSpaceOpset28BlocksizeThree) {
  OpTester test("DepthToSpace", 28);
  test.SetAllowUnreleasedOnnxOpset();
  test.AddAttribute("blocksize", int64_t{3});
  test.AddAttribute("mode", "CRD");
  test.AddInput<float>("input", {1, 9, 1, 2},
                       {0.f, 3.f, 1.f, 4.f, 2.f, 5.f, 6.f, 9.f, 7.f,
                        10.f, 8.f, 11.f, 12.f, 15.f, 13.f, 16.f, 14.f, 17.f});
  test.AddOutput<float>("output", {1, 1, 3, 6},
                        {0.f, 1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f, 8.f,
                         9.f, 10.f, 11.f, 12.f, 13.f, 14.f, 15.f, 16.f, 17.f});
  test.Run();
}

TEST(TensorOpTest, SpaceDepthOpset28RejectsInvalidAttributesAndShapes) {
  const auto run_on_cpu = [](OpTester& test, const char* expected_failure) {
    std::vector<std::unique_ptr<IExecutionProvider>> execution_providers;
    execution_providers.push_back(DefaultCpuExecutionProvider());
    test.Run(OpTester::ExpectResult::kExpectFailure, expected_failure, {}, nullptr, &execution_providers);
  };

  {
    OpTester test("SpaceToDepth", 28);
    test.SetAllowUnreleasedOnnxOpset();
    test.AddAttribute("blocksize", int64_t{2});
    test.AddAttribute("mode", "invalid");
    test.AddInput<float>("input", {1, 1, 2, 2}, {0.f, 1.f, 2.f, 3.f});
    test.AddOutput<float>("output", {1, 4, 1, 1}, {0.f, 1.f, 2.f, 3.f});
    run_on_cpu(test, "only 'DCR' and 'CRD' modes are supported");
  }

  {
    OpTester test("DepthToSpace", 28);
    test.SetAllowUnreleasedOnnxOpset();
    test.AddAttribute("blocksize", int64_t{2});
    test.AddAttribute("mode", "invalid");
    test.AddInput<float>("input", {1, 4, 1, 1}, {0.f, 1.f, 2.f, 3.f});
    test.AddOutput<float>("output", {1, 1, 2, 2}, {0.f, 1.f, 2.f, 3.f});
    run_on_cpu(test, "only 'DCR' and 'CRD' modes are supported");
  }

  {
    OpTester test("SpaceToDepth", 28);
    test.SetAllowUnreleasedOnnxOpset();
    test.AddAttribute("blocksize", int64_t{2});
    test.AddInput<float>("input", {1, 1, 3, 4}, std::vector<float>(12));
    test.AddOutput<float>("output", {1, 4, 1, 2}, std::vector<float>(8));
    run_on_cpu(test, "input height to be a multiple");
  }

  {
    OpTester test("DepthToSpace", 28);
    test.SetAllowUnreleasedOnnxOpset();
    test.AddAttribute("blocksize", int64_t{2});
    test.AddInput<float>("input", {1, 3, 1, 1}, std::vector<float>(3));
    test.AddOutput<float>("output", {1, 1, 2, 2}, std::vector<float>(4));
    run_on_cpu(test, "Can't merge shape info");
  }
}

TEST(TensorOpTest, SpaceToDepthTest_1) {
  OpTester test("SpaceToDepth");
  constexpr int64_t blocksize = 2;
  test.AddAttribute("blocksize", blocksize);
  constexpr int64_t N = 1, C = 2, H = 2, W = 4;
  const std::vector<float> X =
      {0.0f, 0.1f, 0.2f, 0.3f,
       1.0f, 1.1f, 1.2f, 1.3f,

       2.0f, 2.1f, 2.2f, 2.3f,
       3.0f, 3.1f, 3.2f, 3.3f};

  test.AddInput<float>("input", {N, C, H, W}, X);

  const std::vector<float> result = {
      0.0f, 0.2f,
      2.0f, 2.2f,

      0.1f, 0.3f,
      2.1f, 2.3f,

      1.0f, 1.2f,
      3.0f, 3.2f,

      1.1f, 1.3f,
      3.1f, 3.3f};
  test.AddOutput<float>("output", {N, C * blocksize * blocksize, H / blocksize, W / blocksize}, result);

  test.Run(OpTester::ExpectResult::kExpectSuccess);
}

TEST(TensorOpTest, SpaceToDepthTest_1_double) {
  OpTester test("SpaceToDepth");
  constexpr int64_t blocksize = 2;
  test.AddAttribute("blocksize", blocksize);
  constexpr int64_t N = 1, C = 2, H = 2, W = 4;
  const std::vector<double> X =
      {0.0, 0.1, 0.2, 0.3,
       1.0, 1.1, 1.2, 1.3,

       2.0, 2.1, 2.2, 2.3,
       3.0, 3.1, 3.2, 3.3};

  test.AddInput<double>("input", {N, C, H, W}, X);

  const std::vector<double> result = {
      0.0, 0.2,
      2.0, 2.2,

      0.1, 0.3,
      2.1, 2.3,

      1.0, 1.2,
      3.0, 3.2,

      1.1, 1.3,
      3.1, 3.3};

  test.AddOutput<double>("output", {N, C * blocksize * blocksize, H / blocksize, W / blocksize}, result);
  test.Run();
}

TEST(TensorOpTest, SpaceToDepthOpset28ModesAndProviderRouting) {
  const std::vector<float> input{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
  const std::vector<float> dcr{0, 2, 8, 10, 1, 3, 9, 11, 4, 6, 12, 14, 5, 7, 13, 15};
  const std::vector<float> crd{0, 2, 1, 3, 4, 6, 5, 7, 8, 10, 9, 11, 12, 14, 13, 15};
  for (int opset : {13, 27, 28}) {
    for (const std::string mode : {"", "DCR", "CRD"}) {
      if (opset < 28 && !mode.empty()) {
        continue;
      }
      SCOPED_TRACE(opset);
      SCOPED_TRACE(mode);
      Model model("SpaceToDepthRouting", false, ModelMetaData(), PathString(),
                  IOnnxRuntimeOpSchemaRegistryList(), {{kOnnxDomain, opset}}, {},
                  DefaultLoggingManager().DefaultLogger());
      ModelTestBuilder builder(model.MainGraph());
      auto* x = builder.MakeInput<float>({1, 2, 2, 4}, input);
      auto* z = builder.MakeOutput();
      auto& node = builder.AddNode("SpaceToDepth", {x}, {z});
      node.AddAttribute("blocksize", int64_t{2});
      if (!mode.empty()) {
        node.AddAttribute("mode", mode);
      }
      builder.SetGraphOutputs();
      ASSERT_STATUS_OK(model.MainGraph().Resolve());
      std::string model_data;
      ASSERT_TRUE(model.ToProto().SerializeToString(&model_data));

      InlinedVector<std::unique_ptr<IExecutionProvider>> providers;
      providers.push_back(DefaultCpuExecutionProvider());
      providers.push_back(DefaultCudaExecutionProvider());
      const IExecutionProvider* cuda_nhwc_provider = nullptr;
#ifdef ENABLE_CUDA_NHWC_OPS
      providers.push_back(DefaultCudaNHWCExecutionProvider());
      cuda_nhwc_provider = providers.back().get();
#endif
      providers.push_back(DefaultDmlExecutionProvider());
      providers.push_back(DefaultOpenVINOExecutionProvider());
      providers.push_back(DefaultMIGraphXExecutionProvider());
#ifdef USE_CANN
      OrtCANNProviderOptions cann_options{};
      cann_options.enable_cann_graph = 1;
      auto cann_factory = CannProviderFactoryCreator::Create(&cann_options);
      ASSERT_NE(cann_factory, nullptr);
      providers.push_back(cann_factory->CreateProvider());
#endif
      for (auto& provider : providers) {
        if (!provider) {
          continue;
        }
        const std::string provider_type = provider->Type();
        const bool is_cuda_nhwc = provider.get() == cuda_nhwc_provider;
        SCOPED_TRACE(provider_type);
        SCOPED_TRACE(is_cuda_nhwc);
        SessionOptions options;
        options.graph_optimization_level = TransformerLevel::Default;
        options.enable_mem_pattern = false;
        options.execution_mode = ExecutionMode::ORT_SEQUENTIAL;
        InferenceSessionWrapper session{options, GetEnvironment()};
        ASSERT_STATUS_OK(session.RegisterExecutionProvider(std::move(provider)));
        ASSERT_STATUS_OK(session.Load(model_data.data(), static_cast<int>(model_data.size())));
        ASSERT_STATUS_OK(session.Initialize());
        const bool falls_back_to_cpu =
            opset == 28 && ((provider_type == kDmlExecutionProvider && mode == "CRD") ||
                            provider_type == kOpenVINOExecutionProvider ||
                            provider_type == kMIGraphXExecutionProvider ||
                            provider_type == kCannExecutionProvider);
        const bool uses_native_kernel = falls_back_to_cpu || provider_type == kCpuExecutionProvider ||
                                        provider_type == kCudaExecutionProvider;
        if (uses_native_kernel || provider_type == kDmlExecutionProvider ||
            provider_type == kOpenVINOExecutionProvider) {
          const std::string expected_provider = falls_back_to_cpu ? kCpuExecutionProvider : provider_type;
          size_t compute_node_count = 0;
          size_t layout_transpose_count = 0;
          for (const auto& resolved_node : session.GetGraph().Nodes()) {
            if (utils::IsMemcpyNode(resolved_node)) {
              continue;
            }
            EXPECT_EQ(resolved_node.GetExecutionProviderType(), expected_provider);
            // NHWC CUDA wraps the native kernel with NCHW/NHWC layout conversions.
            if (is_cuda_nhwc && resolved_node.OpType() == "Transpose") {
              ++layout_transpose_count;
              continue;
            }
            ++compute_node_count;
            // Graph EPs may replace supported operators with fused nodes.
            if (uses_native_kernel) {
              EXPECT_EQ(resolved_node.OpType(), "SpaceToDepth");
            }
          }
          EXPECT_EQ(compute_node_count, 1u);
          EXPECT_EQ(layout_transpose_count, is_cuda_nhwc ? 2u : 0u);
        }

        std::vector<OrtValue> fetches;
        ASSERT_STATUS_OK(session.Run(RunOptions{}, builder.feeds_, builder.output_names_, &fetches));
        ASSERT_EQ(fetches.size(), 1u);
        const auto& tensor = fetches[0].Get<Tensor>();
        EXPECT_EQ(tensor.Shape(), TensorShape({1, 8, 1, 2}));
        const auto& expected = mode == "CRD" ? crd : dcr;
        const auto* actual = tensor.Data<float>();
        EXPECT_EQ(std::vector<float>(actual, actual + tensor.Shape().Size()), expected);
      }
    }
  }
}

TEST(TensorOpTest, SpaceToDepthTest_2) {
  OpTester test("SpaceToDepth");
  constexpr int64_t blocksize = 3;
  test.AddAttribute("blocksize", blocksize);
  constexpr int64_t N = 2, C = 3, H = 3, W = 6;
  const std::vector<float> X = {
      0., 1., 2., 3., 4., 5., 6., 7., 8., 9., 10.,
      11., 12., 13., 14., 15., 16., 17., 18., 19., 20., 21.,
      22., 23., 24., 25., 26., 27., 28., 29., 30., 31., 32.,
      33., 34., 35., 36., 37., 38., 39., 40., 41., 42., 43.,
      44., 45., 46., 47., 48., 49., 50., 51., 52., 53., 54.,
      55., 56., 57., 58., 59., 60., 61., 62., 63., 64., 65.,
      66., 67., 68., 69., 70., 71., 72., 73., 74., 75., 76.,
      77., 78., 79., 80., 81., 82., 83., 84., 85., 86., 87.,
      88., 89., 90., 91., 92., 93., 94., 95., 96., 97., 98.,
      99., 100., 101., 102., 103., 104., 105., 106., 107.};

  test.AddInput<float>("input", {N, C, H, W}, X);

  const std::vector<float> result = {
      0., 3., 18., 21., 36., 39., 1., 4., 19., 22., 37.,
      40., 2., 5., 20., 23., 38., 41., 6., 9., 24., 27.,
      42., 45., 7., 10., 25., 28., 43., 46., 8., 11., 26.,
      29., 44., 47., 12., 15., 30., 33., 48., 51., 13., 16.,
      31., 34., 49., 52., 14., 17., 32., 35., 50., 53., 54.,
      57., 72., 75., 90., 93., 55., 58., 73., 76., 91., 94.,
      56., 59., 74., 77., 92., 95., 60., 63., 78., 81., 96.,
      99., 61., 64., 79., 82., 97., 100., 62., 65., 80., 83.,
      98., 101., 66., 69., 84., 87., 102., 105., 67., 70., 85.,
      88., 103., 106., 68., 71., 86., 89., 104., 107.};
  test.AddOutput<float>("output", {2, 27, 1, 2}, result);

  test.Run(OpTester::ExpectResult::kExpectSuccess);
}

TEST(TensorOpTest, SpaceToDepthTest_3) {
  // Test swizzling with H_output > 1
  OpTester test("SpaceToDepth");
  constexpr int64_t blocksize = 2;
  test.AddAttribute("blocksize", blocksize);
  constexpr int64_t N = 1, C = 2, H = 4, W = 8;

  const std::vector<float> X = {
      0.0f, 0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 0.7f,
      1.0f, 1.1f, 1.2f, 1.3f, 1.4f, 1.5f, 1.6f, 1.7f,

      2.0f, 2.1f, 2.2f, 2.3f, 2.4f, 2.5f, 2.6f, 2.7f,
      3.0f, 3.1f, 3.2f, 3.3f, 3.4f, 3.5f, 3.6f, 3.7f,

      4.0f, 4.1f, 4.2f, 4.3f, 4.4f, 4.5f, 4.6f, 4.7f,
      5.0f, 5.1f, 5.2f, 5.3f, 5.4f, 5.5f, 5.6f, 5.7f,
      6.0f, 6.1f, 6.2f, 6.3f, 6.4f, 6.5f, 6.6f, 6.7f,
      7.0f, 7.1f, 7.2f, 7.3f, 7.4f, 7.5f, 7.6f, 7.7f};

  test.AddInput<float>("input", {N, C, H, W}, X);

  const std::vector<float> result = {
      0.0f, 0.2f, 0.4f, 0.6f,
      2.0f, 2.2f, 2.4f, 2.6f,
      4.0f, 4.2f, 4.4f, 4.6f,
      6.0f, 6.2f, 6.4f, 6.6f,

      0.1f, 0.3f, 0.5f, 0.7f,
      2.1f, 2.3f, 2.5f, 2.7f,
      4.1f, 4.3f, 4.5f, 4.7f,
      6.1f, 6.3f, 6.5f, 6.7f,

      1.0f, 1.2f, 1.4f, 1.6f,
      3.0f, 3.2f, 3.4f, 3.6f,
      5.0f, 5.2f, 5.4f, 5.6f,
      7.0f, 7.2f, 7.4f, 7.6f,

      1.1f, 1.3f, 1.5f, 1.7f,
      3.1f, 3.3f, 3.5f, 3.7f,
      5.1f, 5.3f, 5.5f, 5.7f,
      7.1f, 7.3f, 7.5f, 7.7f};

  test.AddOutput<float>("output", {N, C * blocksize * blocksize, H / blocksize, W / blocksize}, result);

  test.Run();
}

TYPED_TEST(TensorOpTest, SpaceToDepthTest_int) {
  // Same data as SpaceToDepthTest_2 (values 0..107 fit in both int8_t and uint8_t).
  // The typed suite covers float, MLFloat16, uint8_t and int8_t. The CPU kernel under
  // test supports float/uint8_t/int8_t; MLFloat16 only runs on EPs that support it (e.g. CUDA).
  OpTester test("SpaceToDepth");
  constexpr int64_t blocksize = 3;
  test.AddAttribute("blocksize", blocksize);
  constexpr int64_t N = 2, C = 3, H = 3, W = 6;
  const std::vector<float> X = {
      0., 1., 2., 3., 4., 5., 6., 7., 8., 9., 10.,
      11., 12., 13., 14., 15., 16., 17., 18., 19., 20., 21.,
      22., 23., 24., 25., 26., 27., 28., 29., 30., 31., 32.,
      33., 34., 35., 36., 37., 38., 39., 40., 41., 42., 43.,
      44., 45., 46., 47., 48., 49., 50., 51., 52., 53., 54.,
      55., 56., 57., 58., 59., 60., 61., 62., 63., 64., 65.,
      66., 67., 68., 69., 70., 71., 72., 73., 74., 75., 76.,
      77., 78., 79., 80., 81., 82., 83., 84., 85., 86., 87.,
      88., 89., 90., 91., 92., 93., 94., 95., 96., 97., 98.,
      99., 100., 101., 102., 103., 104., 105., 106., 107.};

  const std::vector<float> result = {
      0., 3., 18., 21., 36., 39., 1., 4., 19., 22., 37.,
      40., 2., 5., 20., 23., 38., 41., 6., 9., 24., 27.,
      42., 45., 7., 10., 25., 28., 43., 46., 8., 11., 26.,
      29., 44., 47., 12., 15., 30., 33., 48., 51., 13., 16.,
      31., 34., 49., 52., 14., 17., 32., 35., 50., 53., 54.,
      57., 72., 75., 90., 93., 55., 58., 73., 76., 91., 94.,
      56., 59., 74., 77., 92., 95., 60., 63., 78., 81., 96.,
      99., 61., 64., 79., 82., 97., 100., 62., 65., 80., 83.,
      98., 101., 66., 69., 84., 87., 102., 105., 67., 70., 85.,
      88., 103., 106., 68., 71., 86., 89., 104., 107.};

  const std::vector<int64_t> output_shape = {2, 27, 1, 2};

  if constexpr (std::is_same<TypeParam, float>::value) {
    test.AddInput<float>("input", {N, C, H, W}, X);
    test.AddOutput<float>("output", output_shape, result);
  } else if constexpr (std::is_same<TypeParam, MLFloat16>::value) {
    std::vector<TypeParam> X_fp16(X.size());
    std::vector<TypeParam> result_fp16(result.size());
    ConvertFloatToMLFloat16(X.data(), X_fp16.data(), X.size());
    ConvertFloatToMLFloat16(result.data(), result_fp16.data(), result.size());
    test.AddInput<TypeParam>("input", {N, C, H, W}, X_fp16);
    test.AddOutput<TypeParam>("output", output_shape, result_fp16);
  } else if constexpr (std::is_same<TypeParam, uint8_t>::value) {
    std::vector<uint8_t> X_u8(X.size());
    std::vector<uint8_t> result_u8(result.size());
    ConvertFloatToUint8_t(X.data(), X_u8.data(), X.size());
    ConvertFloatToUint8_t(result.data(), result_u8.data(), result.size());
    test.AddInput<uint8_t>("input", {N, C, H, W}, X_u8);
    test.AddOutput<uint8_t>("output", output_shape, result_u8);
  } else if constexpr (std::is_same<TypeParam, int8_t>::value) {
    std::vector<int8_t> X_i8(X.size());
    std::vector<int8_t> result_i8(result.size());
    ConvertFloatToInt8_t(X.data(), X_i8.data(), X.size());
    ConvertFloatToInt8_t(result.data(), result_i8.data(), result.size());
    test.AddInput<int8_t>("input", {N, C, H, W}, X_i8);
    test.AddOutput<int8_t>("output", output_shape, result_i8);
  } else {
    ORT_THROW("Type not supported");
  }

  // Exclude the QNN EP, which does not support all of the tested element types (e.g. MLFloat16 and 8-bit integer).
  std::unordered_set<std::string> excluded_eps = {kQnnExecutionProvider};
  if constexpr (std::is_same<TypeParam, int8_t>::value) {
    // TensorRT does not reject int8 input up front (as it does for uint8); instead it accepts the node
    // and then fails at engine build time because int8 I/O without Q/DQ layers needs a calibrator or a
    // set dynamic range. This op's 8-bit integer support targets the CPU EP, so exclude TensorRT here.
    excluded_eps.insert(kTensorrtExecutionProvider);
  }
  test.Run(OpTester::ExpectResult::kExpectSuccess, "", excluded_eps);
}

// Explicitly exercises the opset 13 SpaceToDepth kernel registration with the supported element types.
// Uses small data within int8_t's range [-128, 127] so the float -> int8_t conversion is exact.
TYPED_TEST(TensorOpTest, SpaceToDepthTest_int_opset13) {
  OpTester test("SpaceToDepth", 13);  // create an opset 13 model
  constexpr int64_t blocksize = 2;
  test.AddAttribute("blocksize", blocksize);
  constexpr int64_t N = 1, C = 2, H = 2, W = 4;
  const std::vector<float> X = {0., 1., 2., 3., 4., 5., 6., 7.,
                                8., 9., 10., 11., 12., 13., 14., 15.};
  const std::vector<float> result = {0., 2., 8., 10., 1., 3., 9., 11.,
                                     4., 6., 12., 14., 5., 7., 13., 15.};
  const std::vector<int64_t> output_shape = {N, C * blocksize * blocksize, H / blocksize, W / blocksize};

  if constexpr (std::is_same<TypeParam, float>::value) {
    test.AddInput<float>("input", {N, C, H, W}, X);
    test.AddOutput<float>("output", output_shape, result);
  } else if constexpr (std::is_same<TypeParam, MLFloat16>::value) {
    std::vector<TypeParam> X_fp16(X.size());
    std::vector<TypeParam> result_fp16(result.size());
    ConvertFloatToMLFloat16(X.data(), X_fp16.data(), X.size());
    ConvertFloatToMLFloat16(result.data(), result_fp16.data(), result.size());
    test.AddInput<TypeParam>("input", {N, C, H, W}, X_fp16);
    test.AddOutput<TypeParam>("output", output_shape, result_fp16);
  } else if constexpr (std::is_same<TypeParam, uint8_t>::value) {
    std::vector<uint8_t> X_u8(X.size());
    std::vector<uint8_t> result_u8(result.size());
    ConvertFloatToUint8_t(X.data(), X_u8.data(), X.size());
    ConvertFloatToUint8_t(result.data(), result_u8.data(), result.size());
    test.AddInput<uint8_t>("input", {N, C, H, W}, X_u8);
    test.AddOutput<uint8_t>("output", output_shape, result_u8);
  } else if constexpr (std::is_same<TypeParam, int8_t>::value) {
    std::vector<int8_t> X_i8(X.size());
    std::vector<int8_t> result_i8(result.size());
    ConvertFloatToInt8_t(X.data(), X_i8.data(), X.size());
    ConvertFloatToInt8_t(result.data(), result_i8.data(), result.size());
    test.AddInput<int8_t>("input", {N, C, H, W}, X_i8);
    test.AddOutput<int8_t>("output", output_shape, result_i8);
  } else {
    ORT_THROW("Type not supported");
  }

  // Exclude the QNN EP, which does not support all of the tested element types (e.g. MLFloat16 and 8-bit integer).
  std::unordered_set<std::string> excluded_eps = {kQnnExecutionProvider};
  if constexpr (std::is_same<TypeParam, int8_t>::value) {
    // TensorRT does not reject int8 input up front (as it does for uint8); instead it accepts the node
    // and then fails at engine build time because int8 I/O without Q/DQ layers needs a calibrator or a
    // set dynamic range. This op's 8-bit integer support targets the CPU EP, so exclude TensorRT here.
    excluded_eps.insert(kTensorrtExecutionProvider);
  }
  test.Run(OpTester::ExpectResult::kExpectSuccess, "", excluded_eps);
}

// Explicitly exercises the opset 13 DepthToSpace kernel registration with the supported element types.
// Uses small data within int8_t's range [-128, 127] so the float -> int8_t conversion is exact.
TYPED_TEST(TensorOpTest, DepthToSpaceTest_int_opset13) {
  OpTester test("DepthToSpace", 13);  // create an opset 13 model (default mode = "DCR")
  constexpr int64_t blocksize = 2;
  test.AddAttribute("blocksize", blocksize);
  constexpr int64_t N = 1, C = 8, H = 1, W = 2;
  const std::vector<float> X = {0., 1., 2., 3., 4., 5., 6., 7.,
                                8., 9., 10., 11., 12., 13., 14., 15.};
  const std::vector<float> result = {0., 4., 1., 5., 8., 12., 9., 13.,
                                     2., 6., 3., 7., 10., 14., 11., 15.};
  const std::vector<int64_t> output_shape = {N, C / (blocksize * blocksize), H * blocksize, W * blocksize};

  if constexpr (std::is_same<TypeParam, float>::value) {
    test.AddInput<float>("input", {N, C, H, W}, X);
    test.AddOutput<float>("output", output_shape, result);
  } else if constexpr (std::is_same<TypeParam, MLFloat16>::value) {
    std::vector<TypeParam> X_fp16(X.size());
    std::vector<TypeParam> result_fp16(result.size());
    ConvertFloatToMLFloat16(X.data(), X_fp16.data(), X.size());
    ConvertFloatToMLFloat16(result.data(), result_fp16.data(), result.size());
    test.AddInput<TypeParam>("input", {N, C, H, W}, X_fp16);
    test.AddOutput<TypeParam>("output", output_shape, result_fp16);
  } else if constexpr (std::is_same<TypeParam, uint8_t>::value) {
    std::vector<uint8_t> X_u8(X.size());
    std::vector<uint8_t> result_u8(result.size());
    ConvertFloatToUint8_t(X.data(), X_u8.data(), X.size());
    ConvertFloatToUint8_t(result.data(), result_u8.data(), result.size());
    test.AddInput<uint8_t>("input", {N, C, H, W}, X_u8);
    test.AddOutput<uint8_t>("output", output_shape, result_u8);
  } else if constexpr (std::is_same<TypeParam, int8_t>::value) {
    std::vector<int8_t> X_i8(X.size());
    std::vector<int8_t> result_i8(result.size());
    ConvertFloatToInt8_t(X.data(), X_i8.data(), X.size());
    ConvertFloatToInt8_t(result.data(), result_i8.data(), result.size());
    test.AddInput<int8_t>("input", {N, C, H, W}, X_i8);
    test.AddOutput<int8_t>("output", output_shape, result_i8);
  } else {
    ORT_THROW("Type not supported");
  }

  // Exclude the QNN EP, which does not support all of the tested element types (e.g. MLFloat16 and 8-bit integer).
  std::unordered_set<std::string> excluded_eps = {kQnnExecutionProvider};
  if constexpr (std::is_same<TypeParam, int8_t>::value) {
    // TensorRT does not reject int8 input up front (as it does for uint8); instead it accepts the node
    // and then fails at engine build time because int8 I/O without Q/DQ layers needs a calibrator or a
    // set dynamic range. This op's 8-bit integer support targets the CPU EP, so exclude TensorRT here.
    excluded_eps.insert(kTensorrtExecutionProvider);
  }
  test.Run(OpTester::ExpectResult::kExpectSuccess, "", excluded_eps);
}

TEST(TensorOpTest, DepthToSpaceTest_1) {
  OpTester test("DepthToSpace", 7);  // create an opset 7 model
  constexpr int64_t blocksize = 2;
  test.AddAttribute("blocksize", blocksize);

  constexpr int64_t N = 1, C = 8, H = 1, W = 2;
  const std::vector<float> X = {
      0.0f, 0.2f,
      2.0f, 2.2f,

      0.1f, 0.3f,
      2.1f, 2.3f,

      1.0f, 1.2f,
      3.0f, 3.2f,

      1.1f, 1.3f,
      3.1f, 3.3f};

  test.AddInput<float>("input", {N, C, H, W}, X);

  const std::vector<float> result =
      {0.0f, 0.1f, 0.2f, 0.3f,
       1.0f, 1.1f, 1.2f, 1.3f,

       2.0f, 2.1f, 2.2f, 2.3f,
       3.0f, 3.1f, 3.2f, 3.3f};
  test.AddOutput<float>("output", {N, C / (blocksize * blocksize), H * blocksize, W * blocksize}, result);
  test.Run();
}

TEST(TensorOpTest, DepthToSpaceTest_1_double) {
  OpTester test("DepthToSpace", 7);  // create an opset 7 model
  constexpr int64_t blocksize = 2;
  test.AddAttribute("blocksize", blocksize);

  constexpr int64_t N = 1, C = 8, H = 1, W = 2;
  const std::vector<double> X = {
      0.0, 0.2,
      2.0, 2.2,

      0.1, 0.3,
      2.1, 2.3,

      1.0, 1.2,
      3.0, 3.2,

      1.1, 1.3,
      3.1, 3.3};

  test.AddInput<double>("input", {N, C, H, W}, X);

  const std::vector<double> result =
      {0.0, 0.1, 0.2, 0.3,
       1.0, 1.1, 1.2, 1.3,

       2.0, 2.1, 2.2, 2.3,
       3.0, 3.1, 3.2, 3.3};
  test.AddOutput<double>("output", {N, C / (blocksize * blocksize), H * blocksize, W * blocksize}, result);
  test.Run();
}

TEST(TensorOpTest, DepthToSpaceTest_2) {
  OpTester test("DepthToSpace", 7);  // create an opset 7 model
  constexpr int64_t blocksize = 2;
  test.AddAttribute("blocksize", blocksize);

  constexpr int64_t N = 2, C = 12, H = 3, W = 2;
  const std::vector<float> X = {
      0., 1., 2., 3., 4., 5., 6., 7., 8., 9., 10.,
      11., 12., 13., 14., 15., 16., 17., 18., 19., 20., 21.,
      22., 23., 24., 25., 26., 27., 28., 29., 30., 31., 32.,
      33., 34., 35., 36., 37., 38., 39., 40., 41., 42., 43.,
      44., 45., 46., 47., 48., 49., 50., 51., 52., 53., 54.,
      55., 56., 57., 58., 59., 60., 61., 62., 63., 64., 65.,
      66., 67., 68., 69., 70., 71., 72., 73., 74., 75., 76.,
      77., 78., 79., 80., 81., 82., 83., 84., 85., 86., 87.,
      88., 89., 90., 91., 92., 93., 94., 95., 96., 97., 98.,
      99., 100., 101., 102., 103., 104., 105., 106., 107., 108., 109.,
      110., 111., 112., 113., 114., 115., 116., 117., 118., 119., 120.,
      121., 122., 123., 124., 125., 126., 127., 128., 129., 130., 131.,
      132., 133., 134., 135., 136., 137., 138., 139., 140., 141., 142.,
      143.};

  test.AddInput<float>("input", {N, C, H, W}, X);

  const std::vector<float> result = {
      0., 18., 1., 19., 36., 54., 37., 55., 2., 20., 3.,
      21., 38., 56., 39., 57., 4., 22., 5., 23., 40., 58.,
      41., 59., 6., 24., 7., 25., 42., 60., 43., 61., 8.,
      26., 9., 27., 44., 62., 45., 63., 10., 28., 11., 29.,
      46., 64., 47., 65., 12., 30., 13., 31., 48., 66., 49.,
      67., 14., 32., 15., 33., 50., 68., 51., 69., 16., 34.,
      17., 35., 52., 70., 53., 71., 72., 90., 73., 91., 108.,
      126., 109., 127., 74., 92., 75., 93., 110., 128., 111., 129.,
      76., 94., 77., 95., 112., 130., 113., 131., 78., 96., 79.,
      97., 114., 132., 115., 133., 80., 98., 81., 99., 116., 134.,
      117., 135., 82., 100., 83., 101., 118., 136., 119., 137., 84.,
      102., 85., 103., 120., 138., 121., 139., 86., 104., 87., 105.,
      122., 140., 123., 141., 88., 106., 89., 107., 124., 142., 125.,
      143.};
  test.AddOutput<float>("output", {2, 3, 6, 4}, result);
  test.Run();
}

TYPED_TEST(TensorOpTest, DepthToSpaceTest_3) {
  OpTester test("DepthToSpace", 11);  // create an opset 11 model with missing default attribute
  constexpr int64_t blocksize = 2;
  test.AddAttribute("blocksize", blocksize);

  constexpr int64_t N = 2, C = 12, H = 3, W = 2;
  const std::vector<float> X = {
      0., 1., 2., 3., 4., 5., 6., 7., 8., 9., 10.,
      11., 12., 13., 14., 15., 16., 17., 18., 19., 20., 21.,
      22., 23., 24., 25., 26., 27., 28., 29., 30., 31., 32.,
      33., 34., 35., 36., 37., 38., 39., 40., 41., 42., 43.,
      44., 45., 46., 47., 48., 49., 50., 51., 52., 53., 54.,
      55., 56., 57., 58., 59., 60., 61., 62., 63., 64., 65.,
      66., 67., 68., 69., 70., 71., 72., 73., 74., 75., 76.,
      77., 78., 79., 80., 81., 82., 83., 84., 85., 86., 87.,
      88., 89., 90., 91., 92., 93., 94., 95., 96., 97., 98.,
      99., 100., 101., 102., 103., 104., 105., 106., 107., 108., 109.,
      110., 111., 112., 113., 114., 115., 116., 117., 118., 119., 120.,
      121., 122., 123., 124., 125., 126., 127., 128., 129., 130., 131.,
      132., 133., 134., 135., 136., 137., 138., 139., 140., 141., 142.,
      143.};

  const std::vector<float> result = {
      0., 18., 1., 19., 36., 54., 37., 55., 2., 20., 3.,
      21., 38., 56., 39., 57., 4., 22., 5., 23., 40., 58.,
      41., 59., 6., 24., 7., 25., 42., 60., 43., 61., 8.,
      26., 9., 27., 44., 62., 45., 63., 10., 28., 11., 29.,
      46., 64., 47., 65., 12., 30., 13., 31., 48., 66., 49.,
      67., 14., 32., 15., 33., 50., 68., 51., 69., 16., 34.,
      17., 35., 52., 70., 53., 71., 72., 90., 73., 91., 108.,
      126., 109., 127., 74., 92., 75., 93., 110., 128., 111., 129.,
      76., 94., 77., 95., 112., 130., 113., 131., 78., 96., 79.,
      97., 114., 132., 115., 133., 80., 98., 81., 99., 116., 134.,
      117., 135., 82., 100., 83., 101., 118., 136., 119., 137., 84.,
      102., 85., 103., 120., 138., 121., 139., 86., 104., 87., 105.,
      122., 140., 123., 141., 88., 106., 89., 107., 124., 142., 125.,
      143.};

  if constexpr (std::is_same<TypeParam, float>::value) {
    test.AddInput<float>("input", {N, C, H, W}, X);
    test.AddOutput<float>("output", {2, 3, 6, 4}, result);
  } else if constexpr (std::is_same<TypeParam, MLFloat16>::value) {
    std::vector<TypeParam> X_fp16(X.size());
    std::vector<TypeParam> result_fp16(result.size());
    ConvertFloatToMLFloat16(X.data(), X_fp16.data(), X.size());
    ConvertFloatToMLFloat16(result.data(), result_fp16.data(), result.size());
    test.AddInput<TypeParam>("input", {N, C, H, W}, X_fp16);
    test.AddOutput<TypeParam>("output", {2, 3, 6, 4}, result_fp16);
  } else if constexpr (std::is_same<TypeParam, uint8_t>::value) {
    std::vector<uint8_t> X_u8(X.size());
    std::vector<uint8_t> result_u8(result.size());
    ConvertFloatToUint8_t(X.data(), X_u8.data(), X.size());
    ConvertFloatToUint8_t(result.data(), result_u8.data(), result.size());
    test.AddInput<uint8_t>("input", {N, C, H, W}, X_u8);
    test.AddOutput<uint8_t>("output", {2, 3, 6, 4}, result_u8);
  } else if constexpr (std::is_same<TypeParam, int8_t>::value) {
    // Note: this shared float data runs up to 143, outside int8_t's range [-128, 127], so the
    // float -> int8_t conversion of those values is implementation-defined. That is intentional and
    // harmless here: DepthToSpace is a pure permutation and the same conversion is applied to both the
    // input and the expected output, so the values wrap identically on both sides and still match.
    std::vector<int8_t> X_i8(X.size());
    std::vector<int8_t> result_i8(result.size());
    ConvertFloatToInt8_t(X.data(), X_i8.data(), X.size());
    ConvertFloatToInt8_t(result.data(), result_i8.data(), result.size());
    test.AddInput<int8_t>("input", {N, C, H, W}, X_i8);
    test.AddOutput<int8_t>("output", {2, 3, 6, 4}, result_i8);
  } else {
    ORT_THROW("Type not supported");
  }

  // type not supported by QNN EP: MLFloat16 and unsigned char
  std::unordered_set<std::string> excluded_eps = {kQnnExecutionProvider};
  if constexpr (std::is_same<TypeParam, int8_t>::value) {
    // TensorRT does not reject int8 input up front (as it does for uint8); instead it accepts the node
    // and then fails at engine build time because int8 I/O without Q/DQ layers needs a calibrator or a
    // set dynamic range. This op's 8-bit integer support targets the CPU EP, so exclude TensorRT here.
    excluded_eps.insert(kTensorrtExecutionProvider);
  }
  test.Run(OpTester::ExpectResult::kExpectSuccess, "", excluded_eps);
}

TYPED_TEST(TensorOpTest, DepthToSpaceTest_4) {
  OpTester test("DepthToSpace", 11);  // create an opset 11 model with attribute present = "DCR" mode
  constexpr int64_t blocksize = 2;
  test.AddAttribute("blocksize", blocksize);
  test.AddAttribute("mode", "DCR");

  constexpr int64_t N = 2, C = 12, H = 3, W = 2;
  const std::vector<float> X = {
      0., 1., 2., 3., 4., 5., 6., 7., 8., 9., 10.,
      11., 12., 13., 14., 15., 16., 17., 18., 19., 20., 21.,
      22., 23., 24., 25., 26., 27., 28., 29., 30., 31., 32.,
      33., 34., 35., 36., 37., 38., 39., 40., 41., 42., 43.,
      44., 45., 46., 47., 48., 49., 50., 51., 52., 53., 54.,
      55., 56., 57., 58., 59., 60., 61., 62., 63., 64., 65.,
      66., 67., 68., 69., 70., 71., 72., 73., 74., 75., 76.,
      77., 78., 79., 80., 81., 82., 83., 84., 85., 86., 87.,
      88., 89., 90., 91., 92., 93., 94., 95., 96., 97., 98.,
      99., 100., 101., 102., 103., 104., 105., 106., 107., 108., 109.,
      110., 111., 112., 113., 114., 115., 116., 117., 118., 119., 120.,
      121., 122., 123., 124., 125., 126., 127., 128., 129., 130., 131.,
      132., 133., 134., 135., 136., 137., 138., 139., 140., 141., 142.,
      143.};

  const std::vector<float> result = {
      0., 18., 1., 19., 36., 54., 37., 55., 2., 20., 3.,
      21., 38., 56., 39., 57., 4., 22., 5., 23., 40., 58.,
      41., 59., 6., 24., 7., 25., 42., 60., 43., 61., 8.,
      26., 9., 27., 44., 62., 45., 63., 10., 28., 11., 29.,
      46., 64., 47., 65., 12., 30., 13., 31., 48., 66., 49.,
      67., 14., 32., 15., 33., 50., 68., 51., 69., 16., 34.,
      17., 35., 52., 70., 53., 71., 72., 90., 73., 91., 108.,
      126., 109., 127., 74., 92., 75., 93., 110., 128., 111., 129.,
      76., 94., 77., 95., 112., 130., 113., 131., 78., 96., 79.,
      97., 114., 132., 115., 133., 80., 98., 81., 99., 116., 134.,
      117., 135., 82., 100., 83., 101., 118., 136., 119., 137., 84.,
      102., 85., 103., 120., 138., 121., 139., 86., 104., 87., 105.,
      122., 140., 123., 141., 88., 106., 89., 107., 124., 142., 125.,
      143.};

  if constexpr (std::is_same<TypeParam, float>::value) {
    test.AddInput<float>("input", {N, C, H, W}, X);
    test.AddOutput<float>("output", {2, 3, 6, 4}, result);
  } else if constexpr (std::is_same<TypeParam, MLFloat16>::value) {
    std::vector<TypeParam> X_fp16(X.size());
    std::vector<TypeParam> result_fp16(result.size());
    ConvertFloatToMLFloat16(X.data(), X_fp16.data(), X.size());
    ConvertFloatToMLFloat16(result.data(), result_fp16.data(), result.size());
    test.AddInput<TypeParam>("input", {N, C, H, W}, X_fp16);
    test.AddOutput<TypeParam>("output", {2, 3, 6, 4}, result_fp16);
  } else if constexpr (std::is_same<TypeParam, uint8_t>::value) {
    std::vector<uint8_t> X_u8(X.size());
    std::vector<uint8_t> result_u8(result.size());
    ConvertFloatToUint8_t(X.data(), X_u8.data(), X.size());
    ConvertFloatToUint8_t(result.data(), result_u8.data(), result.size());
    test.AddInput<uint8_t>("input", {N, C, H, W}, X_u8);
    test.AddOutput<uint8_t>("output", {2, 3, 6, 4}, result_u8);
  } else if constexpr (std::is_same<TypeParam, int8_t>::value) {
    // Note: this shared float data runs up to 143, outside int8_t's range [-128, 127], so the
    // float -> int8_t conversion of those values is implementation-defined. That is intentional and
    // harmless here: DepthToSpace is a pure permutation and the same conversion is applied to both the
    // input and the expected output, so the values wrap identically on both sides and still match.
    std::vector<int8_t> X_i8(X.size());
    std::vector<int8_t> result_i8(result.size());
    ConvertFloatToInt8_t(X.data(), X_i8.data(), X.size());
    ConvertFloatToInt8_t(result.data(), result_i8.data(), result.size());
    test.AddInput<int8_t>("input", {N, C, H, W}, X_i8);
    test.AddOutput<int8_t>("output", {2, 3, 6, 4}, result_i8);
  } else {
    ORT_THROW("Type not supported");
  }

  // type not supported by QNN EP: MLFloat16 and unsigned char
  std::unordered_set<std::string> excluded_eps = {kQnnExecutionProvider};
  if constexpr (std::is_same<TypeParam, int8_t>::value) {
    // TensorRT does not reject int8 input up front (as it does for uint8); instead it accepts the node
    // and then fails at engine build time because int8 I/O without Q/DQ layers needs a calibrator or a
    // set dynamic range. This op's 8-bit integer support targets the CPU EP, so exclude TensorRT here.
    excluded_eps.insert(kTensorrtExecutionProvider);
  }
  test.Run(OpTester::ExpectResult::kExpectSuccess, "", excluded_eps);
}

TYPED_TEST(TensorOpTest, DepthToSpaceTest_5) {
  OpTester test("DepthToSpace", 11);  // create an opset 11 model with attribute present = "CRD" mode
  constexpr int64_t blocksize = 2;
  test.AddAttribute("blocksize", blocksize);
  test.AddAttribute("mode", "CRD");

  constexpr int64_t N = 1, C = 4, H = 2, W = 3;
  const std::vector<float> X = {0., 1., 2.,
                                3., 4., 5.,
                                9., 10., 11.,
                                12., 13., 14.,
                                18., 19., 20.,
                                21., 22., 23.,
                                27., 28., 29.,
                                30., 31., 32.};

  const std::vector<float> result = {0., 9., 1., 10., 2., 11.,
                                     18., 27., 19., 28., 20., 29.,
                                     3., 12., 4., 13., 5., 14.,
                                     21., 30., 22., 31., 23., 32.};

  if constexpr (std::is_same<TypeParam, float>::value) {
    test.AddInput<float>("input", {N, C, H, W}, X);
    test.AddOutput<float>("output", {1, 1, 4, 6}, result);
  } else if constexpr (std::is_same<TypeParam, MLFloat16>::value) {
    std::vector<TypeParam> X_fp16(X.size());
    std::vector<TypeParam> result_fp16(result.size());
    ConvertFloatToMLFloat16(X.data(), X_fp16.data(), X.size());
    ConvertFloatToMLFloat16(result.data(), result_fp16.data(), result.size());
    test.AddInput<TypeParam>("input", {N, C, H, W}, X_fp16);
    test.AddOutput<TypeParam>("output", {1, 1, 4, 6}, result_fp16);
  } else if constexpr (std::is_same<TypeParam, uint8_t>::value) {
    std::vector<uint8_t> X_u8(X.size());
    std::vector<uint8_t> result_u8(result.size());
    ConvertFloatToUint8_t(X.data(), X_u8.data(), X.size());
    ConvertFloatToUint8_t(result.data(), result_u8.data(), result.size());
    test.AddInput<uint8_t>("input", {N, C, H, W}, X_u8);
    test.AddOutput<uint8_t>("output", {1, 1, 4, 6}, result_u8);
  } else if constexpr (std::is_same<TypeParam, int8_t>::value) {
    std::vector<int8_t> X_i8(X.size());
    std::vector<int8_t> result_i8(result.size());
    ConvertFloatToInt8_t(X.data(), X_i8.data(), X.size());
    ConvertFloatToInt8_t(result.data(), result_i8.data(), result.size());
    test.AddInput<int8_t>("input", {N, C, H, W}, X_i8);
    test.AddOutput<int8_t>("output", {1, 1, 4, 6}, result_i8);
  } else {
    ORT_THROW("Type not supported");
  }

  // type not supported by QNN EP: MLFloat16 and unsigned char
  std::unordered_set<std::string> excluded_eps = {kQnnExecutionProvider};
  if constexpr (std::is_same<TypeParam, int8_t>::value) {
    // TensorRT does not reject int8 input up front (as it does for uint8); instead it accepts the node
    // and then fails at engine build time because int8 I/O without Q/DQ layers needs a calibrator or a
    // set dynamic range. This op's 8-bit integer support targets the CPU EP, so exclude TensorRT here.
    excluded_eps.insert(kTensorrtExecutionProvider);
  }
  test.Run(OpTester::ExpectResult::kExpectSuccess, "", excluded_eps);
}

TEST(TensorOpTest, DepthToSpaceTest_CRD_Batched) {
  OpTester test("DepthToSpace", 11);  // create an opset 11 model with attribute present = "CRD" mode
  constexpr int64_t blocksize = 2;
  test.AddAttribute("blocksize", blocksize);
  test.AddAttribute("mode", "CRD");

  constexpr int64_t N = 2, C = 4, H = 2, W = 3;
  std::vector<float> X = {0., 1., 2.,
                          3., 4., 5.,
                          9., 10., 11.,
                          12., 13., 14.,
                          18., 19., 20.,
                          21., 22., 23.,
                          27., 28., 29.,
                          30., 31., 32.};

  // append same data but in reverse order so we can tell if the batch output is wrong
  X.insert(X.end(), X.rbegin(), X.rend());

  test.AddInput<float>("input", {N, C, H, W}, X);

  std::vector<float> result = {0., 9., 1., 10., 2., 11.,
                               18., 27., 19., 28., 20., 29.,
                               3., 12., 4., 13., 5., 14.,
                               21., 30., 22., 31., 23., 32.};
  result.insert(result.end(), result.rbegin(), result.rend());

  test.AddOutput<float>("output", {2, 1, 4, 6}, result);
  test.Run();
}

// DepthToSpace straight from the ONNX definition: output (n, c, h * bs + i, w * bs + j)
// reads input channel (i * bs + j) * C_out + c for DCR and c * bs * bs + i * bs + j for CRD.
template <typename T>
std::vector<T> DepthToSpaceReference(const std::vector<T>& x, int64_t n, int64_t c, int64_t h, int64_t w,
                                     int64_t bs, bool dcr) {
  const int64_t c_out = c / (bs * bs);
  const int64_t h_out = h * bs;
  const int64_t w_out = w * bs;
  std::vector<T> y(x.size());
  for (int64_t b = 0; b < n; ++b) {
    for (int64_t co = 0; co < c_out; ++co) {
      for (int64_t oh = 0; oh < h_out; ++oh) {
        for (int64_t ow = 0; ow < w_out; ++ow) {
          const int64_t i = oh % bs;
          const int64_t j = ow % bs;
          const int64_t ci = dcr ? (i * bs + j) * c_out + co : co * bs * bs + i * bs + j;
          y[((b * c_out + co) * h_out + oh) * w_out + ow] = x[((b * c + ci) * h + oh / bs) * w + ow / bs];
        }
      }
    }
  }
  return y;
}

template <typename T>
void RunDepthToSpaceAgainstReference(int64_t n, int64_t c_out, int64_t h, int64_t w, int64_t bs,
                                     const std::string& mode, std::mt19937& rng) {
  const int64_t c = c_out * bs * bs;
  std::vector<T> x(static_cast<size_t>(n * c * h * w));
  if constexpr (std::is_floating_point_v<T>) {
    std::uniform_real_distribution<double> dist(-1000.0, 1000.0);
    for (auto& v : x) v = static_cast<T>(dist(rng));
  } else {
    std::uniform_int_distribution<int> dist(std::numeric_limits<T>::min(), std::numeric_limits<T>::max());
    for (auto& v : x) v = static_cast<T>(dist(rng));
  }

  OpTester test("DepthToSpace", 13);
  test.AddAttribute("blocksize", bs);
  test.AddAttribute("mode", mode);
  test.AddInput<T>("input", {n, c, h, w}, x);
  test.AddOutput<T>("output", {n, c_out, h * bs, w * bs},
                    DepthToSpaceReference(x, n, c, h, w, bs, mode == "DCR"));
  test.ConfigEp(DefaultCpuExecutionProvider()).RunWithConfig();
}

template <typename T>
void RunDepthToSpaceShapeSweep() {
  std::mt19937 rng(1234);
  for (const std::string mode : {"DCR", "CRD"}) {
    for (int64_t bs : {1, 2, 3, 4, 8}) {
      for (int64_t n : {1, 3}) {
        for (int64_t w : {1, 7, 64, 65}) {
          SCOPED_TRACE(mode + " bs=" + std::to_string(bs) + " n=" + std::to_string(n) + " w=" + std::to_string(w));
          RunDepthToSpaceAgainstReference<T>(n, 3, 5, w, bs, mode, rng);
        }
      }
    }
  }
}

TEST(TensorOpTest, DepthToSpaceMatchesReference_float) { RunDepthToSpaceShapeSweep<float>(); }
TEST(TensorOpTest, DepthToSpaceMatchesReference_double) { RunDepthToSpaceShapeSweep<double>(); }
TEST(TensorOpTest, DepthToSpaceMatchesReference_uint8) { RunDepthToSpaceShapeSweep<uint8_t>(); }
TEST(TensorOpTest, DepthToSpaceMatchesReference_int8) { RunDepthToSpaceShapeSweep<int8_t>(); }

// Large enough (16 MiB) that the work is split across the intra-op thread pool.
TEST(TensorOpTest, DepthToSpaceMatchesReference_Large) {
  std::mt19937 rng(5678);
  for (const std::string mode : {"DCR", "CRD"}) {
    SCOPED_TRACE(mode);
    RunDepthToSpaceAgainstReference<float>(1, 64, 64, 64, 4, mode, rng);
  }
}

// The parallel split is sized from the dimensions rather than the element
// count, so the last case has to cost nothing despite its large extent.
TEST(TensorOpTest, DepthToSpaceEmptyInput) {
  struct Case {
    int64_t n, c, h, w, bs;
  };
  const std::vector<Case> cases = {
      {0, 4, 2, 2, 2},
      {1, 0, 1, 1, 2},
      {1, 4, 0, 2, 2},
      {1, 4, 2, 0, 2},
      {1, 4, 1000000000, 0, 2},
  };

  for (const auto& c : cases) {
    for (const std::string mode : {"DCR", "CRD"}) {
      SCOPED_TRACE(mode + " n=" + std::to_string(c.n) + " c=" + std::to_string(c.c) +
                   " h=" + std::to_string(c.h) + " w=" + std::to_string(c.w) +
                   " bs=" + std::to_string(c.bs));
      OpTester test("DepthToSpace", 13);
      test.AddAttribute("blocksize", c.bs);
      test.AddAttribute("mode", mode);
      test.AddInput<float>("input", {c.n, c.c, c.h, c.w}, {});
      test.AddOutput<float>("output", {c.n, c.c / c.bs / c.bs, c.h * c.bs, c.w * c.bs}, {});
      test.ConfigEp(DefaultCpuExecutionProvider()).RunWithConfig();
    }
  }
}

// The last work item must not form a source pointer past the end of the input.
// Caught by UBSan rather than by a wrong result, so the shapes are chosen to put
// the final advance beyond the allocation: DCR reaches element 38 of 32 here.
TEST(TensorOpTest, DepthToSpaceStaysInsideInput) {
  std::mt19937 rng(91011);
  for (const std::string mode : {"DCR", "CRD"}) {
    SCOPED_TRACE(mode);
    RunDepthToSpaceAgainstReference<float>(1, 2, 2, 2, 2, mode, rng);
  }
}

}  // namespace test
}  // namespace onnxruntime
