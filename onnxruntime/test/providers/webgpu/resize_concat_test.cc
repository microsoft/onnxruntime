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
  std::unique_ptr<IExecutionProvider> webgpu_ep;
  if (test_case.max_storage_buffers != 0) {
    ConfigOptions provider_options;
    ASSERT_STATUS_OK(provider_options.AddConfigEntry(
        webgpu::options::kMaxStorageBuffersPerShaderStage,
        std::to_string(test_case.max_storage_buffers).c_str()));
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
    if (test_case.max_storage_buffers != 0) {
      const std::string limit = std::to_string(test_case.max_storage_buffers);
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

TEST(WebGpuResizeConcatFusionTest, FusesSymbolicChannels) {
  ResizeConcatCase test_case;
  test_case.x_shape = {1, 4, 4, 8};
  test_case.skip_shape = {1, 8, 8, 4};
  test_case.scales = {1.0f, 2.0f, 2.0f, 1.0f};
  test_case.symbolic_channels = true;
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

TEST(WebGpuResizeConcatFusionTest, FusesEmptySkipChannelsWithSymbolicShape) {
  ResizeConcatCase test_case;
  test_case.x_shape = {1, 4, 4, 8};
  test_case.skip_shape = {1, 8, 8, 0};
  test_case.scales = {1.0f, 2.0f, 2.0f, 1.0f};
  test_case.symbolic_channels = true;
  RunResizeConcatCase<float>(test_case);
}

TEST(WebGpuResizeConcatFusionTest, FusesZeroChannelResizeWithSymbolicShape) {
  ResizeConcatCase test_case;
  test_case.x_shape = {1, 4, 4, 0};
  test_case.skip_shape = {1, 8, 8, 4};
  test_case.scales = {1.0f, 2.0f, 2.0f, 1.0f};
  test_case.symbolic_channels = true;
  RunResizeConcatCase<float>(test_case);
}

TEST(WebGpuResizeConcatFusionTest, FusesZeroBatchWithSymbolicShape) {
  ResizeConcatCase test_case;
  test_case.x_shape = {0, 4, 4, 8};
  test_case.skip_shape = {0, 8, 8, 4};
  test_case.scales = {1.0f, 2.0f, 2.0f, 1.0f};
  test_case.symbolic_batch = true;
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

struct ResizeConcatConvRunOptions {
  bool disable_prepacking = false;
  uint32_t max_storage_buffers = 0;
  bool expect_conv_fusion = true;
  int64_t batch = 1;
  int64_t low_h = 2;
  int64_t low_w = 3;
  int64_t skip_h = 4;
  int64_t skip_w = 6;
  int64_t cout = 32;
  std::vector<float> scales{1.0f, 2.0f, 2.0f, 1.0f};
  bool resize_input_second = false;
  bool symbolic_spatial = false;
};

template <typename T>
void RunResizeConcatConvCase(const ResizeConcatConvRunOptions& run_options) {
  auto webgpu_ep = DefaultWebGpuExecutionProvider();
  if (!webgpu_ep) {
    GTEST_SKIP() << "WebGPU execution provider is not available.";
  }
#if !defined(ORT_USE_EP_API_ADAPTERS)
  if constexpr (std::is_same_v<T, MLFloat16>) {
    const auto& context = webgpu::WebGpuContextFactory::GetContext(webgpu_ep->GetDeviceId());
    if (!context.DeviceHasFeature(wgpu::FeatureName::ShaderF16)) {
      GTEST_SKIP() << "WebGPU adapter does not support shader-f16.";
    }
  }
#endif
  const int64_t low_channels = 8;
  const int64_t skip_channels = 4;
  const std::vector<int64_t> x_shape{run_options.batch, run_options.low_h, run_options.low_w, low_channels};
  const std::vector<int64_t> skip_shape{run_options.batch, run_options.skip_h, run_options.skip_w, skip_channels};
  const std::vector<int64_t> weight_shape{run_options.cout, low_channels + skip_channels, 3, 3};
  const std::vector<int64_t> bias_shape{run_options.cout};
  const auto count_elements = [](const std::vector<int64_t>& shape) {
    int64_t count = 1;
    for (int64_t dim : shape) {
      count *= dim;
    }
    return count;
  };
  const auto x_data = ConvertValues<T>(MakeValues(count_elements(x_shape), 1));
  const auto skip_data = ConvertValues<T>(MakeValues(count_elements(skip_shape), 7));
  const auto weight_data = ConvertValues<T>(MakeValues(count_elements(weight_shape), 3));
  const auto bias_data = ConvertValues<T>(MakeValues(count_elements(bias_shape), 5));

  Model model("WebGpuResizeConcatConv", false, ModelMetaData(), PathString(), IOnnxRuntimeOpSchemaRegistryList(),
              {{kOnnxDomain, 18}, {kMSDomain, 1}, {kMSInternalNHWCDomain, 18}},
              {}, DefaultLoggingManager().DefaultLogger());
  Graph& graph = model.MainGraph();
  ModelTestBuilder builder(graph);
  NodeArg* x = nullptr;
  NodeArg* skip = nullptr;
  if (run_options.symbolic_spatial) {
    using Dim = std::variant<int64_t, std::string>;
    x = builder.MakeSymbolicInput<T>({Dim{run_options.batch}, Dim{std::string{"low_h"}}, Dim{std::string{"low_w"}},
                                      Dim{low_channels}});
    skip = builder.MakeSymbolicInput<T>({Dim{run_options.batch}, Dim{std::string{"out_h"}},
                                         Dim{std::string{"out_w"}}, Dim{skip_channels}});
    auto allocator = TestCPUExecutionProvider()->CreatePreferredAllocators()[0];
    OrtValue x_value;
    OrtValue skip_value;
    CreateMLValue<T>(allocator, x_shape, x_data, &x_value);
    CreateMLValue<T>(allocator, skip_shape, skip_data, &skip_value);
    builder.feeds_.emplace(x->Name(), std::move(x_value));
    builder.feeds_.emplace(skip->Name(), std::move(skip_value));
  } else {
    x = builder.MakeInput<T>(x_shape, x_data);
    skip = builder.MakeInput<T>(skip_shape, skip_data);
  }
  auto* scales = builder.MakeInitializer<float>({4}, run_options.scales);
  auto* weight = builder.MakeInitializer<T>(weight_shape, weight_data);
  auto* bias = builder.MakeInitializer<T>(bias_shape, bias_data);
  auto* empty = &graph.GetOrCreateNodeArg("", nullptr);
  auto* resized = builder.MakeIntermediate();
  auto* concat_out = builder.MakeIntermediate();
  auto* output = builder.MakeOutput();
  auto& resize = builder.AddNode("Resize", {x, empty, scales}, {resized});
  resize.AddAttribute("mode", "nearest");
  resize.AddAttribute("coordinate_transformation_mode", "asymmetric");
  resize.AddAttribute("nearest_mode", "floor");
  std::vector<NodeArg*> concat_inputs = run_options.resize_input_second
                                            ? std::vector<NodeArg*>{skip, resized}
                                            : std::vector<NodeArg*>{resized, skip};
  auto& concat = builder.AddNode("Concat", concat_inputs, {concat_out});
  concat.AddAttribute("axis", int64_t{3});
  auto& conv = builder.AddNode("Conv", {concat_out, weight, bias}, {output}, kMSInternalNHWCDomain);
  conv.AddAttribute("kernel_shape", std::vector<int64_t>{3, 3});
  conv.AddAttribute("pads", std::vector<int64_t>{1, 1, 1, 1});
  conv.AddAttribute("strides", std::vector<int64_t>{1, 1});
  conv.AddAttribute("dilations", std::vector<int64_t>{1, 1});
  conv.AddAttribute("group", int64_t{1});
  conv.AddAttribute("activation", "Relu");
  builder.SetGraphOutputs();
  ASSERT_STATUS_OK(graph.Resolve());

  std::string model_data;
  model.ToProto().SerializeToString(&model_data);

  auto run_model = [&](bool disable_fusion, bool check_graph, bool expect_conv_fusion,
                       std::vector<OrtValue>& fetches) {
    SessionOptions options;
    ASSERT_STATUS_OK(options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
    if (disable_fusion) {
      ASSERT_STATUS_OK(options.config_options.AddConfigEntry(kOrtSessionOptionsDisableSpecifiedOptimizers,
                                                              "WebGpuResizeConcatFusion"));
    }
    if (run_options.disable_prepacking) {
      ASSERT_STATUS_OK(options.config_options.AddConfigEntry(kOrtSessionOptionsConfigDisablePrepacking, "1"));
    }
    std::unique_ptr<IExecutionProvider> ep;
    if (run_options.max_storage_buffers != 0) {
      const std::string limit = std::to_string(run_options.max_storage_buffers);
      ASSERT_STATUS_OK(options.config_options.AddConfigEntry(
          webgpu::options::kMaxStorageBuffersPerShaderStage, limit.c_str()));
      ConfigOptions provider_options;
      ASSERT_STATUS_OK(provider_options.AddConfigEntry(
          webgpu::options::kMaxStorageBuffersPerShaderStage, limit.c_str()));
      ep = WebGpuExecutionProviderWithOptions(provider_options);
    } else {
      ep = DefaultWebGpuExecutionProvider();
    }
    if (!ep) {
      GTEST_SKIP() << "WebGPU execution provider is not available.";
    }
    InferenceSessionWrapper session(options, GetEnvironment());
    ASSERT_STATUS_OK(session.RegisterExecutionProvider(std::move(ep)));
    ASSERT_STATUS_OK(session.Load(model_data.data(), static_cast<int>(model_data.size())));
    ASSERT_STATUS_OK(session.Initialize());
    if (check_graph) {
      int resize_concat_count = 0;
      int fused_count = 0;
      int conv_count = 0;
      for (const auto& node : session.GetGraph().Nodes()) {
        resize_concat_count += node.Domain() == kMSDomain && node.OpType() == "ResizeConcat" ? 1 : 0;
        fused_count += node.Domain() == kMSDomain && node.OpType() == "ResizeConcatConv" ? 1 : 0;
        conv_count += node.Domain() == kMSInternalNHWCDomain && node.OpType() == "Conv" ? 1 : 0;
      }
      if (expect_conv_fusion) {
        EXPECT_EQ(resize_concat_count, 0);
        EXPECT_EQ(fused_count, 1);
        EXPECT_EQ(conv_count, 0);
      } else {
        EXPECT_EQ(resize_concat_count, 1);
        EXPECT_EQ(fused_count, 0);
        EXPECT_EQ(conv_count, 1);
      }
    }
    RunOptions session_run_options;
    ASSERT_STATUS_OK(session.Run(session_run_options, builder.feeds_, builder.output_names_, &fetches));
  };

  const bool expect_conv_fusion = run_options.expect_conv_fusion;
  if (run_options.symbolic_spatial &&
      (run_options.low_h == 0 || run_options.low_w == 0 || run_options.skip_h == 0 || run_options.skip_w == 0)) {
    std::vector<OrtValue> actual;
    ASSERT_NO_FATAL_FAILURE(run_model(false, true, expect_conv_fusion, actual));
    ASSERT_EQ(actual.size(), 1u);
    EXPECT_EQ(actual[0].Get<Tensor>().Shape().Size(), 0);
    return;
  }
  std::vector<OrtValue> expected;
  ASSERT_NO_FATAL_FAILURE(run_model(true, false, false, expected));
  std::vector<OrtValue> actual;
  ASSERT_NO_FATAL_FAILURE(run_model(false, true, expect_conv_fusion, actual));
  ASSERT_EQ(actual.size(), 1u);
  ASSERT_EQ(expected.size(), 1u);
  const bool is_float = std::is_same_v<T, float>;
  const auto [result, message] = CompareOrtValue(actual[0], expected[0],
                                                 is_float ? 1e-5 : 1e-2, is_float ? 1e-5 : 1e-2, false);
  EXPECT_EQ(result, COMPARE_RESULT::SUCCESS) << message;
}

TEST(WebGpuResizeConcatFusionTest, FusesResizeConcatIntoFollowingConv) {
  RunResizeConcatConvCase<float>({});
}

TEST(WebGpuResizeConcatFusionTest, FusesResizeConcatIntoFollowingConvDisablePrepacking) {
  ResizeConcatConvRunOptions run_options;
  run_options.disable_prepacking = true;
  RunResizeConcatConvCase<float>(run_options);
}

TEST(WebGpuResizeConcatFusionTest, FusesResizeConcatIntoFollowingConvBatchAndScalarTile) {
  ResizeConcatConvRunOptions run_options;
  run_options.batch = 2;
  run_options.cout = 16;
  RunResizeConcatConvCase<float>(run_options);
}

TEST(WebGpuResizeConcatFusionTest, FusesResizeConcatIntoFollowingConvAsymmetricShifts) {
  ResizeConcatConvRunOptions run_options;
  run_options.low_h = 2;
  run_options.low_w = 2;
  run_options.skip_h = 4;
  run_options.skip_w = 8;
  run_options.scales = {1.0f, 2.0f, 4.0f, 1.0f};
  RunResizeConcatConvCase<float>(run_options);
}

TEST(WebGpuResizeConcatFusionTest, FusesResizeConcatIntoFollowingConvSymbolicZeroSpatial) {
  ResizeConcatConvRunOptions run_options;
  run_options.symbolic_spatial = true;
  run_options.low_h = 0;
  run_options.low_w = 4;
  run_options.skip_h = 0;
  run_options.skip_w = 8;
  RunResizeConcatConvCase<float>(run_options);
}

TEST(WebGpuResizeConcatFusionTest, DoesNotFuseResizeConcatConvFloat16) {
  ResizeConcatConvRunOptions run_options;
  run_options.expect_conv_fusion = false;
  RunResizeConcatConvCase<MLFloat16>(run_options);
}

TEST(WebGpuResizeConcatFusionTest, DoesNotFuseResizeConcatConvNonZeroResizeInputIndex) {
  ResizeConcatConvRunOptions run_options;
  run_options.resize_input_second = true;
  run_options.expect_conv_fusion = false;
  RunResizeConcatConvCase<float>(run_options);
}

TEST(WebGpuResizeConcatFusionTest, DoesNotFuseResizeConcatConvNonPowerOfTwoScale) {
  ResizeConcatConvRunOptions run_options;
  run_options.low_h = 2;
  run_options.low_w = 2;
  run_options.skip_h = 3;
  run_options.skip_w = 4;
  run_options.scales = {1.0f, 1.5f, 2.0f, 1.0f};
  run_options.expect_conv_fusion = false;
  RunResizeConcatConvCase<float>(run_options);
}

TEST(WebGpuResizeConcatFusionTest, DoesNotFuseResizeConcatConvUnsupportedOutputChannels) {
  ResizeConcatConvRunOptions run_options;
  run_options.cout = 24;
  run_options.expect_conv_fusion = false;
  RunResizeConcatConvCase<float>(run_options);
}

TEST(WebGpuResizeConcatFusionTest, FallsBackToMaterializedConvWhenStorageBuffersExceedLimit) {
  ConfigOptions provider_options;
  ASSERT_STATUS_OK(provider_options.AddConfigEntry(webgpu::options::kMaxStorageBuffersPerShaderStage, "5"));
  WebGpuExecutionProviderTestOptions test_options;
  test_options.max_storage_buffer_binding_size = 12000;
  {
    auto probe_ep = WebGpuExecutionProviderWithTestOptions(provider_options, test_options);
    if (!probe_ep) {
      GTEST_SKIP() << "WebGPU execution provider is not available.";
    }
  }
  const std::vector<int64_t> low_shape{1, 5, 5, 4};
  const std::vector<int64_t> skip_shape{1, 10, 10, 4};
  const std::vector<int64_t> weight_shape{32, 8, 3, 3};
  const std::vector<int64_t> bias_shape{32};
  const auto low_data = MakeValues(1 * 5 * 5 * 4, 1);
  const auto skip_data = MakeValues(1 * 10 * 10 * 4, 7);
  const auto weight_data = MakeValues(32 * 8 * 3 * 3, 3);
  const auto bias_data = MakeValues(32, 5);

  Model model("WebGpuResizeConcatConvFallback", false, ModelMetaData(), PathString(),
              IOnnxRuntimeOpSchemaRegistryList(),
              {{kOnnxDomain, 18}, {kMSDomain, 1}, {kMSInternalNHWCDomain, 18}},
              {}, DefaultLoggingManager().DefaultLogger());
  Graph& graph = model.MainGraph();
  ModelTestBuilder builder(graph);
  using Dim = std::variant<int64_t, std::string>;
  auto* x = builder.MakeSymbolicInput<float>({Dim{1}, Dim{std::string{"low_h"}}, Dim{std::string{"low_w"}},
                                              Dim{4}});
  auto* skip = builder.MakeSymbolicInput<float>({Dim{1}, Dim{std::string{"out_h"}}, Dim{std::string{"out_w"}},
                                                 Dim{4}});
  auto allocator = TestCPUExecutionProvider()->CreatePreferredAllocators()[0];
  OrtValue low_value;
  OrtValue skip_value;
  CreateMLValue<float>(allocator, low_shape, low_data, &low_value);
  CreateMLValue<float>(allocator, skip_shape, skip_data, &skip_value);
  builder.feeds_.emplace(x->Name(), std::move(low_value));
  builder.feeds_.emplace(skip->Name(), std::move(skip_value));
  auto* scales = builder.MakeInitializer<float>({4}, {1.0f, 2.0f, 2.0f, 1.0f});
  auto* weight = builder.MakeInitializer<float>(weight_shape, weight_data);
  auto* bias = builder.MakeInitializer<float>(bias_shape, bias_data);
  auto* empty = &graph.GetOrCreateNodeArg("", nullptr);
  auto* resized = builder.MakeIntermediate();
  auto* concat_out = builder.MakeIntermediate();
  auto* output = builder.MakeOutput();
  auto& resize = builder.AddNode("Resize", {x, empty, scales}, {resized});
  resize.AddAttribute("mode", "nearest");
  resize.AddAttribute("coordinate_transformation_mode", "asymmetric");
  resize.AddAttribute("nearest_mode", "floor");
  auto& concat = builder.AddNode("Concat", {resized, skip}, {concat_out});
  concat.AddAttribute("axis", int64_t{3});
  auto& conv = builder.AddNode("Conv", {concat_out, weight, bias}, {output}, kMSInternalNHWCDomain);
  conv.AddAttribute("kernel_shape", std::vector<int64_t>{3, 3});
  conv.AddAttribute("pads", std::vector<int64_t>{1, 1, 1, 1});
  conv.AddAttribute("strides", std::vector<int64_t>{1, 1});
  conv.AddAttribute("dilations", std::vector<int64_t>{1, 1});
  conv.AddAttribute("group", int64_t{1});
  conv.AddAttribute("activation", "Relu");
  builder.SetGraphOutputs();
  ASSERT_STATUS_OK(graph.Resolve());

  std::string model_data;
  model.ToProto().SerializeToString(&model_data);
  auto run_model = [&](bool disable_fusion, bool check_graph, std::vector<OrtValue>& fetches) {
    SessionOptions options;
    ASSERT_STATUS_OK(options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
    ASSERT_STATUS_OK(options.config_options.AddConfigEntry(webgpu::options::kMaxStorageBuffersPerShaderStage, "5"));
    ASSERT_STATUS_OK(options.config_options.AddConfigEntry(webgpu::options::kMaxStorageBufferBindingSize, "12000"));
    if (disable_fusion) {
      ASSERT_STATUS_OK(options.config_options.AddConfigEntry(kOrtSessionOptionsDisableSpecifiedOptimizers,
                                                              "WebGpuResizeConcatFusion"));
    }
    auto ep = WebGpuExecutionProviderWithTestOptions(provider_options, test_options);
    if (!ep) {
      GTEST_SKIP() << "WebGPU execution provider is not available.";
    }
    InferenceSessionWrapper session(options, GetEnvironment());
    ASSERT_STATUS_OK(session.RegisterExecutionProvider(std::move(ep)));
    ASSERT_STATUS_OK(session.Load(model_data.data(), static_cast<int>(model_data.size())));
    ASSERT_STATUS_OK(session.Initialize());
    if (check_graph) {
      int fused_count = 0;
      for (const auto& node : session.GetGraph().Nodes()) {
        fused_count += node.Domain() == kMSDomain && node.OpType() == "ResizeConcatConv" ? 1 : 0;
      }
      EXPECT_EQ(fused_count, 1);
    }
    RunOptions run_options;
    ASSERT_STATUS_OK(session.Run(run_options, builder.feeds_, builder.output_names_, &fetches));
  };

  std::vector<OrtValue> expected;
  ASSERT_NO_FATAL_FAILURE(run_model(true, false, expected));
  std::vector<OrtValue> actual;
  ASSERT_NO_FATAL_FAILURE(run_model(false, true, actual));
  ASSERT_EQ(actual.size(), 1u);
  ASSERT_EQ(expected.size(), 1u);
  const auto [result, message] = CompareOrtValue(actual[0], expected[0], 1e-5, 1e-5, false);
  EXPECT_EQ(result, COMPARE_RESULT::SUCCESS) << message;
}

TEST(WebGpuResizeConcatFusionTest, DoesNotFuseResizeConcatConvWhenStorageBuffersTooSmall) {
  ResizeConcatConvRunOptions run_options;
  run_options.max_storage_buffers = 4;
  run_options.expect_conv_fusion = false;
  RunResizeConcatConvCase<float>(run_options);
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
