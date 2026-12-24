// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#if !defined(ORT_MINIMAL_BUILD) && !defined(DISABLE_CONTRIB_OPS)

#include <cstdint>
#include <string>
#include <type_traits>
#include <variant>
#include <vector>

#include "gtest/gtest.h"

#include "core/graph/model.h"
#include "core/providers/webgpu/webgpu_provider_options.h"
#if !defined(ORT_USE_EP_API_ADAPTERS)
#include "core/providers/webgpu/webgpu_context.h"
#endif
#include "core/session/inference_session.h"
#include "core/session/onnxruntime_session_options_config_keys.h"
#include "default_providers.h"
#include "test/test_environment.h"
#include "test/unittest_util/graph_transform_test_builder.h"
#include "test/util/include/asserts.h"
#include "test/util/include/compare_ortvalue.h"
#include "test/util/include/inference_session_wrapper.h"

namespace onnxruntime {
namespace test {
namespace {

struct ResizeConcatCase {
  std::vector<int64_t> x_shape;
  std::vector<int64_t> skip_shape;
  std::vector<float> scales;
  std::vector<float> roi;
  std::string mode = "nearest";
  std::string coordinate_mode = "asymmetric";
  std::string nearest_mode = "floor";
  float extrapolation_value = 0.0f;
  bool expect_fusion = true;
  bool symbolic_channels = false;
  bool symbolic_batch = false;
  uint32_t extra_skip_count = 0;
  uint32_t max_storage_buffers = 0;
  uint32_t session_max_storage_buffers = 0;
  uint64_t test_max_storage_binding_size = 0;
};

std::vector<float> MakeValues(int64_t count, int offset) {
  std::vector<float> values(static_cast<size_t>(count));
  for (int64_t i = 0; i < count; ++i) {
    values[static_cast<size_t>(i)] = static_cast<float>((i * 7 + offset) % 23 - 11) / 8.0f;
  }
  return values;
}

template <typename T>
std::vector<T> ConvertValues(const std::vector<float>& values) {
  std::vector<T> converted;
  converted.reserve(values.size());
  for (float value : values) {
    converted.emplace_back(value);
  }
  return converted;
}

template <typename T>
void RunResizeConcatCase(const ResizeConcatCase& test_case) {
  ConfigOptions provider_options;
  if (test_case.max_storage_buffers != 0) {
    ASSERT_STATUS_OK(provider_options.AddConfigEntry(
        webgpu::options::kMaxStorageBuffersPerShaderStage,
        std::to_string(test_case.max_storage_buffers).c_str()));
  }
  std::unique_ptr<IExecutionProvider> webgpu_ep;
  if (test_case.test_max_storage_binding_size != 0) {
    WebGpuExecutionProviderTestOptions test_options{};
    test_options.max_storage_buffer_binding_size = test_case.test_max_storage_binding_size;
    webgpu_ep = WebGpuExecutionProviderWithTestOptions(provider_options, test_options);
  } else if (test_case.max_storage_buffers != 0) {
    webgpu_ep = WebGpuExecutionProviderWithOptions(provider_options);
  } else {
    webgpu_ep = DefaultWebGpuExecutionProvider();
  }
  if (!webgpu_ep) {
    GTEST_SKIP() << "WebGPU execution provider is not available.";
  }

  const auto x_data = ConvertValues<T>(
      MakeValues(test_case.x_shape[0] * test_case.x_shape[1] * test_case.x_shape[2] * test_case.x_shape[3], 1));

  Model model("WebGpuResizeConcat", false, ModelMetaData(), PathString(), IOnnxRuntimeOpSchemaRegistryList(),
              {{kOnnxDomain, 18}, {kMSDomain, 1}}, {}, DefaultLoggingManager().DefaultLogger());
  Graph& graph = model.MainGraph();
  ModelTestBuilder builder(graph);
  NodeArg* x = nullptr;
  std::vector<NodeArg*> skip_args;
  const size_t skip_count = 1u + test_case.extra_skip_count;
  skip_args.reserve(skip_count);
  using Dim = std::variant<int64_t, std::string>;
  const auto make_dim = [](int64_t value, bool symbolic, const char* name) -> Dim {
    return symbolic ? Dim{std::string{name}} : Dim{value};
  };
  auto allocator = TestCPUExecutionProvider()->CreatePreferredAllocators()[0];
  if (test_case.symbolic_channels || test_case.symbolic_batch) {
    x = builder.MakeSymbolicInput<T>({make_dim(test_case.x_shape[0], test_case.symbolic_batch, "x_batch"),
                                      Dim{test_case.x_shape[1]},
                                      Dim{test_case.x_shape[2]},
                                      make_dim(test_case.x_shape[3], test_case.symbolic_channels, "x_channel")});
    OrtValue x_value;
    CreateMLValue<T>(allocator, test_case.x_shape, x_data, &x_value);
    builder.feeds_.emplace(x->Name(), std::move(x_value));
  } else {
    x = builder.MakeInput<T>(test_case.x_shape, x_data);
  }
  for (size_t skip_index = 0; skip_index < skip_count; ++skip_index) {
    const auto skip_data = ConvertValues<T>(
        MakeValues(test_case.skip_shape[0] * test_case.skip_shape[1] * test_case.skip_shape[2] *
                       test_case.skip_shape[3],
                   9 + static_cast<int>(skip_index) * 17));
    NodeArg* skip = nullptr;
    if (test_case.symbolic_channels || test_case.symbolic_batch) {
      skip = builder.MakeSymbolicInput<T>(
          {make_dim(test_case.skip_shape[0], test_case.symbolic_batch, "skip_batch"),
           Dim{test_case.skip_shape[1]},
           Dim{test_case.skip_shape[2]},
           make_dim(test_case.skip_shape[3], test_case.symbolic_channels, "skip_channel")});
      OrtValue skip_value;
      CreateMLValue<T>(allocator, test_case.skip_shape, skip_data, &skip_value);
      builder.feeds_.emplace(skip->Name(), std::move(skip_value));
    } else {
      skip = builder.MakeInput<T>(test_case.skip_shape, skip_data);
    }
    skip_args.push_back(skip);
  }
  auto* scales = builder.MakeInitializer<float>({4}, test_case.scales);
  auto* empty = &graph.GetOrCreateNodeArg("", nullptr);
  NodeArg* roi = empty;
  if (!test_case.roi.empty()) {
    roi = builder.MakeInitializer<float>({static_cast<int64_t>(test_case.roi.size())}, test_case.roi);
  }
  auto* resized = builder.MakeIntermediate();
  auto* output = builder.MakeOutput();
  auto& resize = builder.AddNode("Resize", {x, roi, scales}, {resized});
  resize.AddAttribute("mode", test_case.mode);
  resize.AddAttribute("coordinate_transformation_mode", test_case.coordinate_mode);
  resize.AddAttribute("nearest_mode", test_case.nearest_mode);
  resize.AddAttribute("extrapolation_value", test_case.extrapolation_value);
  std::vector<NodeArg*> concat_inputs;
  concat_inputs.reserve(skip_count + 1);
  concat_inputs.push_back(resized);
  concat_inputs.insert(concat_inputs.end(), skip_args.begin(), skip_args.end());
  auto& concat = builder.AddNode("Concat", concat_inputs, {output});
  concat.AddAttribute("axis", int64_t{3});
  builder.SetGraphOutputs();
  ASSERT_STATUS_OK(graph.Resolve());

  std::string model_data;
  model.ToProto().SerializeToString(&model_data);

  auto run_model = [&](std::unique_ptr<IExecutionProvider> ep, bool disable_cpu_fallback,
                       bool check_graph, std::vector<OrtValue>& fetches) {
    SessionOptions options;
    if (disable_cpu_fallback) {
      ASSERT_STATUS_OK(options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
    }
    if (test_case.session_max_storage_buffers != 0) {
      const std::string limit = std::to_string(test_case.session_max_storage_buffers);
      ASSERT_STATUS_OK(options.config_options.AddConfigEntry(
          webgpu::options::kMaxStorageBuffersPerShaderStage, limit.c_str()));
    }
    InferenceSessionWrapper session(options, GetEnvironment());
    if (ep != nullptr) {
      ASSERT_STATUS_OK(session.RegisterExecutionProvider(std::move(ep)));
    }
    ASSERT_STATUS_OK(session.Load(model_data.data(), static_cast<int>(model_data.size())));
    ASSERT_STATUS_OK(session.Initialize());
    if (check_graph) {
      int resize_count = 0;
      int concat_count = 0;
      int fused_count = 0;
      for (const auto& node : session.GetGraph().Nodes()) {
        resize_count += node.Domain() == kOnnxDomain && node.OpType() == "Resize" ? 1 : 0;
        concat_count += node.Domain() == kOnnxDomain && node.OpType() == "Concat" ? 1 : 0;
        fused_count += node.Domain() == kMSDomain && node.OpType() == "ResizeConcat" ? 1 : 0;
      }
      if (test_case.expect_fusion) {
        EXPECT_EQ(resize_count, 0);
        EXPECT_EQ(concat_count, 0);
        EXPECT_EQ(fused_count, 1);
      } else {
        EXPECT_EQ(resize_count, 1);
        EXPECT_EQ(concat_count, 1);
        EXPECT_EQ(fused_count, 0);
      }
    }
    RunOptions session_run_options;
    ASSERT_STATUS_OK(session.Run(session_run_options, builder.feeds_, builder.output_names_, &fetches));
  };

  std::vector<OrtValue> expected;
  ASSERT_NO_FATAL_FAILURE(run_model(nullptr, /*disable_cpu_fallback=*/false, /*check_graph=*/false, expected));
  std::vector<OrtValue> actual;
  ASSERT_NO_FATAL_FAILURE(
      run_model(std::move(webgpu_ep), /*disable_cpu_fallback=*/true, /*check_graph=*/true, actual));
  if (testing::Test::IsSkipped()) {
    return;
  }
  ASSERT_EQ(actual.size(), 1u);
  ASSERT_EQ(expected.size(), 1u);
  const auto [result, message] = CompareOrtValue(
      actual[0], expected[0], std::is_same_v<T, float> ? 1e-6 : 1e-2, std::is_same_v<T, float> ? 1e-5 : 1e-2,
      false);
  EXPECT_EQ(result, COMPARE_RESULT::SUCCESS) << message;
}

TEST(WebGpuResizeConcatFusionTest, FusesAndMatchesReference) {
  ResizeConcatCase test_case;
  test_case.x_shape = {1, 4, 4, 8};
  test_case.skip_shape = {1, 8, 8, 4};
  test_case.scales = {1.0f, 2.0f, 2.0f, 1.0f};
  RunResizeConcatCase<float>(test_case);
}

TEST(WebGpuResizeConcatFusionTest, FusesFloat16) {
  ResizeConcatCase test_case;
  test_case.x_shape = {1, 4, 4, 8};
  test_case.skip_shape = {1, 8, 8, 4};
  test_case.scales = {1.0f, 2.0f, 2.0f, 1.0f};
  RunResizeConcatCase<MLFloat16>(test_case);
}

TEST(WebGpuResizeConcatFusionTest, FusesVec2ChannelsAndHalfPixel) {
  ResizeConcatCase test_case;
  test_case.x_shape = {1, 3, 5, 6};
  test_case.skip_shape = {1, 6, 10, 2};
  test_case.scales = {1.0f, 2.0f, 2.0f, 1.0f};
  test_case.coordinate_mode = "half_pixel";
  test_case.nearest_mode = "round_prefer_floor";
  RunResizeConcatCase<float>(test_case);
}

TEST(WebGpuResizeConcatFusionTest, FusesScalarChannels) {
  ResizeConcatCase test_case;
  test_case.x_shape = {1, 3, 4, 3};
  test_case.skip_shape = {1, 6, 8, 2};
  test_case.scales = {1.0f, 2.0f, 2.0f, 1.0f};
  test_case.coordinate_mode = "align_corners";
  test_case.nearest_mode = "ceil";
  RunResizeConcatCase<float>(test_case);
}

TEST(WebGpuResizeConcatFusionTest, FusesRoiExtrapolation) {
  ResizeConcatCase test_case;
  test_case.x_shape = {1, 2, 2, 8};
  test_case.skip_shape = {1, 4, 4, 4};
  test_case.scales = {1.0f, 2.0f, 2.0f, 1.0f};
  test_case.roi = {0.0f, 0.0f, 0.0f, 0.0f, 0.75f, 0.75f, 0.75f, 0.75f};
  test_case.coordinate_mode = "tf_crop_and_resize";
  test_case.nearest_mode = "floor";
  test_case.extrapolation_value = -3.5f;
  RunResizeConcatCase<float>(test_case);
}

TEST(WebGpuResizeConcatFusionTest, DoesNotFuseSymbolicChannels) {
  ResizeConcatCase test_case;
  test_case.x_shape = {1, 4, 4, 8};
  test_case.skip_shape = {1, 8, 8, 4};
  test_case.scales = {1.0f, 2.0f, 2.0f, 1.0f};
  test_case.symbolic_channels = true;
  test_case.expect_fusion = false;
  RunResizeConcatCase<float>(test_case);
}

TEST(WebGpuResizeConcatFusionTest, FusesEmptySpatialDimensions) {
  ResizeConcatCase test_case;
  test_case.x_shape = {1, 0, 4, 8};
  test_case.skip_shape = {1, 0, 8, 4};
  test_case.scales = {1.0f, 2.0f, 2.0f, 1.0f};
  RunResizeConcatCase<float>(test_case);
}

TEST(WebGpuResizeConcatFusionTest, FusesEmptySkipChannels) {
  ResizeConcatCase test_case;
  test_case.x_shape = {1, 4, 4, 8};
  test_case.skip_shape = {1, 8, 8, 0};
  test_case.scales = {1.0f, 2.0f, 2.0f, 1.0f};
  RunResizeConcatCase<float>(test_case);
}

TEST(WebGpuResizeConcatFusionTest, DoesNotFuseEmptySkipChannelsWithSymbolicShape) {
  ResizeConcatCase test_case;
  test_case.x_shape = {1, 4, 4, 8};
  test_case.skip_shape = {1, 8, 8, 0};
  test_case.scales = {1.0f, 2.0f, 2.0f, 1.0f};
  test_case.symbolic_channels = true;
  test_case.expect_fusion = false;
  RunResizeConcatCase<float>(test_case);
}

TEST(WebGpuResizeConcatFusionTest, DoesNotFuseZeroChannelResizeWithSymbolicShape) {
  ResizeConcatCase test_case;
  test_case.x_shape = {1, 4, 4, 0};
  test_case.skip_shape = {1, 8, 8, 4};
  test_case.scales = {1.0f, 2.0f, 2.0f, 1.0f};
  test_case.symbolic_channels = true;
  test_case.expect_fusion = false;
  RunResizeConcatCase<float>(test_case);
}

TEST(WebGpuResizeConcatFusionTest, DoesNotFuseZeroBatchWithSymbolicShape) {
  ResizeConcatCase test_case;
  test_case.x_shape = {0, 4, 4, 8};
  test_case.skip_shape = {0, 8, 8, 4};
  test_case.scales = {1.0f, 2.0f, 2.0f, 1.0f};
  test_case.symbolic_batch = true;
  test_case.expect_fusion = false;
  RunResizeConcatCase<float>(test_case);
}

TEST(WebGpuResizeConcatFusionTest, DoesNotFuseSymbolicDownsamplingWithTightBindings) {
  ResizeConcatCase test_case;
  test_case.x_shape = {1, 8, 6, 4};
  test_case.skip_shape = {1, 4, 3, 4};
  test_case.scales = {1.0f, 0.5f, 0.5f, 1.0f};
  test_case.symbolic_channels = true;
  test_case.max_storage_buffers = 4;
  test_case.session_max_storage_buffers = 4;
  test_case.test_max_storage_binding_size = 256;
  test_case.expect_fusion = false;
  RunResizeConcatCase<float>(test_case);
}

TEST(WebGpuResizeConcatFusionTest, FusesMultiInputConcatWithResizeInMiddle) {
  ConfigOptions provider_options;
  ASSERT_STATUS_OK(provider_options.AddConfigEntry(webgpu::options::kMaxStorageBuffersPerShaderStage, "8"));
  auto webgpu_ep = WebGpuExecutionProviderWithOptions(provider_options);
  if (!webgpu_ep) {
    GTEST_SKIP() << "WebGPU execution provider is not available.";
  }

  const std::vector<int64_t> x_shape{1, 2, 3, 8};
  const std::vector<int64_t> skip_shape{1, 4, 6, 4};
  const auto x_data = MakeValues(1 * 2 * 3 * 8, 1);

  Model model("WebGpuResizeConcatMulti", false, ModelMetaData(), PathString(), IOnnxRuntimeOpSchemaRegistryList(),
              {{kOnnxDomain, 18}, {kMSDomain, 1}}, {}, DefaultLoggingManager().DefaultLogger());
  Graph& graph = model.MainGraph();
  ModelTestBuilder builder(graph);
  auto* x = builder.MakeInput<float>(x_shape, x_data);
  std::vector<NodeArg*> concat_inputs;
  concat_inputs.reserve(8);
  for (int i = 0; i < 7; ++i) {
    const auto skip_data = MakeValues(1 * 4 * 6 * 4, 5 + i * 6);
    concat_inputs.push_back(builder.MakeInput<float>(skip_shape, skip_data));
  }
  auto* scales = builder.MakeInitializer<float>({4}, {1.0f, 2.0f, 2.0f, 1.0f});
  auto* empty = &graph.GetOrCreateNodeArg("", nullptr);
  auto* resized = builder.MakeIntermediate();
  auto* output = builder.MakeOutput();
  auto& resize = builder.AddNode("Resize", {x, empty, scales}, {resized});
  resize.AddAttribute("mode", "nearest");
  resize.AddAttribute("coordinate_transformation_mode", "asymmetric");
  resize.AddAttribute("nearest_mode", "floor");
  concat_inputs.insert(concat_inputs.begin() + 3, resized);
  auto& concat = builder.AddNode("Concat", concat_inputs, {output});
  concat.AddAttribute("axis", int64_t{3});
  builder.SetGraphOutputs();
  ASSERT_STATUS_OK(graph.Resolve());

  std::string model_data;
  model.ToProto().SerializeToString(&model_data);

  auto run_model = [&](std::unique_ptr<IExecutionProvider> ep, bool disable_cpu_fallback,
                       bool check_graph, std::vector<OrtValue>& fetches) {
    SessionOptions options;
    if (disable_cpu_fallback) {
      ASSERT_STATUS_OK(options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
      ASSERT_STATUS_OK(options.config_options.AddConfigEntry(
          webgpu::options::kMaxStorageBuffersPerShaderStage, "8"));
    }
    InferenceSessionWrapper session(options, GetEnvironment());
    if (ep != nullptr) {
      ASSERT_STATUS_OK(session.RegisterExecutionProvider(std::move(ep)));
    }
    ASSERT_STATUS_OK(session.Load(model_data.data(), static_cast<int>(model_data.size())));
    ASSERT_STATUS_OK(session.Initialize());
    if (check_graph) {
      int fused_count = 0;
      for (const auto& node : session.GetGraph().Nodes()) {
        fused_count += node.Domain() == kMSDomain && node.OpType() == "ResizeConcat" ? 1 : 0;
        EXPECT_FALSE((node.Domain() == kOnnxDomain && node.OpType() == "Resize") ||
                     (node.Domain() == kOnnxDomain && node.OpType() == "Concat"));
      }
      EXPECT_EQ(fused_count, 1);
    }
    RunOptions run_options;
    ASSERT_STATUS_OK(session.Run(run_options, builder.feeds_, builder.output_names_, &fetches));
  };

  std::vector<OrtValue> expected;
  ASSERT_NO_FATAL_FAILURE(run_model(nullptr, false, false, expected));
  std::vector<OrtValue> actual;
  ASSERT_NO_FATAL_FAILURE(run_model(std::move(webgpu_ep), true, true, actual));
  ASSERT_EQ(actual.size(), 1u);
  ASSERT_EQ(expected.size(), 1u);
  const auto [result, message] = CompareOrtValue(actual[0], expected[0], 1e-6, 1e-5, false);
  EXPECT_EQ(result, COMPARE_RESULT::SUCCESS) << message;
}

TEST(WebGpuResizeConcatFusionTest, FusesBatchGreaterThanOne) {
  ResizeConcatCase test_case;
  test_case.x_shape = {2, 4, 4, 8};
  test_case.skip_shape = {2, 8, 8, 4};
  test_case.scales = {1.0f, 2.0f, 2.0f, 1.0f};
  RunResizeConcatCase<float>(test_case);
}

TEST(WebGpuResizeConcatFusionTest, FusesBatchedDispatchesWhenBindingsExceedLimit) {
  ResizeConcatCase test_case;
  test_case.x_shape = {1, 2, 3, 8};
  test_case.skip_shape = {1, 4, 6, 4};
  test_case.scales = {1.0f, 2.0f, 2.0f, 1.0f};
  test_case.extra_skip_count = 3;
  test_case.max_storage_buffers = 4;
  RunResizeConcatCase<float>(test_case);
}

TEST(WebGpuResizeConcatFusionTest, DoesNotFuseWhenProviderBindingLimitTooSmall) {
  ResizeConcatCase test_case;
  test_case.x_shape = {1, 8, 6, 4};
  test_case.skip_shape = {1, 4, 3, 4};
  test_case.scales = {1.0f, 0.5f, 0.5f, 1.0f};
  test_case.max_storage_buffers = 4;
  test_case.session_max_storage_buffers = 8;
  test_case.test_max_storage_binding_size = 256;
  test_case.expect_fusion = false;
  RunResizeConcatCase<float>(test_case);
}

TEST(WebGpuResizeConcatFusionTest, DoesNotFuseWithUnalignedBindingSizeLimit) {
  ResizeConcatCase test_case;
  test_case.x_shape = {1, 3, 1, 43};
  test_case.skip_shape = {1, 1, 1, 22};
  test_case.scales = {1.0f, 0.5f, 1.0f, 1.0f};
  test_case.max_storage_buffers = 4;
  test_case.session_max_storage_buffers = 4;
  test_case.test_max_storage_binding_size = 260;
  test_case.expect_fusion = false;
  RunResizeConcatCase<float>(test_case);
}

TEST(WebGpuResizeConcatFusionTest, DoesNotFuseLinearResize) {
  ResizeConcatCase test_case;
  test_case.x_shape = {1, 4, 4, 8};
  test_case.skip_shape = {1, 8, 8, 4};
  test_case.scales = {1.0f, 2.0f, 2.0f, 1.0f};
  test_case.mode = "linear";
  test_case.expect_fusion = false;
  RunResizeConcatCase<float>(test_case);
}

}  // namespace
}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD) && !defined(DISABLE_CONTRIB_OPS)
