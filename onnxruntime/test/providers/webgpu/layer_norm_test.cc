// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <cmath>
#include <array>
#include <algorithm>
#include <cstdio>
#include <type_traits>

#include "gtest/gtest.h"

#include "core/common/inlined_containers.h"
#include "core/framework/kernel_registry.h"
#include "core/framework/kernel_type_str_resolver.h"
#include "core/graph/model.h"
#include "core/session/onnxruntime_session_options_config_keys.h"
#include "test/providers/provider_test_utils.h"
#include "test/util/include/default_providers.h"
#include "test/util/include/test_environment.h"
#if defined(USE_WEBGPU) && !defined(ORT_MINIMAL_BUILD) && !defined(ENABLE_TRAINING_CORE)
#include "core/session/IOBinding.h"
#include "test/util/include/file_util.h"
#include "test/util/include/inference_session_wrapper.h"
#include "test/util/include/test_utils.h"
#include "test/unittest_util/graph_transform_test_builder.h"
#endif

#if !defined(DISABLE_CONTRIB_OPS)

namespace onnxruntime {
namespace test {
namespace {

#if defined(USE_WEBGPU) && !defined(ORT_MINIMAL_BUILD) && !defined(ENABLE_TRAINING_CORE)
template <typename T>
void RunSimplifiedLayerNormFusionTest(bool rank_one = false, bool scale_first = false, bool promoted_fp16 = false) {
  SCOPED_TRACE(::onnxruntime::MakeString("rank_one=", rank_one, ", scale_first=", scale_first,
                                         ", promoted_fp16=", promoted_fp16));
  auto ep = DefaultWebGpuExecutionProvider();
  if (!ep) {
    GTEST_SKIP() << "WebGPU execution provider is not available.";
  }
  const std::unordered_map<std::string, int> opsets{{kOnnxDomain, 17}};
  Model model("DecomposedRMSNorm", false, ModelMetaData(), PathString(),
              IOnnxRuntimeOpSchemaRegistryList(), opsets, {}, DefaultLoggingManager().DefaultLogger());
  auto& graph = model.MainGraph();
  ModelTestBuilder builder(graph);
  std::vector<T> values{T(-2.0f), T(-0.5f), T(0.25f), T(3.0f),
                        T(0.125f), T(1.0f), T(-1.5f), T(2.5f)};
  if (rank_one) values.resize(4);
  if (promoted_fp16) values.assign(8, T(1e-6f));
  auto* input = builder.MakeInput<T>(rank_one ? std::vector<int64_t>{4} : std::vector<int64_t>{2, 4}, values);
  auto* scale = builder.MakeInitializer<T>(
      {4}, promoted_fp16 ? std::vector<T>(4, T(1.0f)) : std::vector<T>{T(0.5f), T(1.0f), T(1.5f), T(2.0f)});
  NodeArg* base = input;
  if (promoted_fp16) {
    base = builder.MakeIntermediate();
    builder.AddNode("Cast", {input}, {base}).AddAttribute("to", int64_t{ONNX_NAMESPACE::TensorProto_DataType_FLOAT});
  }
  NodeArg* exponent = promoted_fp16 ? builder.MakeScalarInitializer<float>(2.0f)
                                    : builder.MakeScalarInitializer<T>(T(2.0f));
  NodeArg* epsilon = promoted_fp16 ? builder.MakeScalarInitializer<float>(1e-10f)
                                   : builder.MakeScalarInitializer<T>(T(0.125f));
  auto* squared = builder.MakeIntermediate();
  auto* mean = builder.MakeIntermediate();
  auto* variance = builder.MakeIntermediate();
  auto* stddev = builder.MakeIntermediate();
  auto* normalized = builder.MakeIntermediate();
  auto* output = builder.MakeOutput();
  builder.AddNode("Pow", {base, exponent}, {squared});
  builder.AddNode("ReduceMean", {squared}, {mean}).AddAttribute("axes", std::vector<int64_t>{-1});
  builder.AddNode("Add", {mean, epsilon}, {variance});
  builder.AddNode("Sqrt", {variance}, {stddev});
  builder.AddNode("Div", {base, stddev}, {normalized});
  if (promoted_fp16) {
    auto* cast_output = builder.MakeIntermediate();
    builder.AddNode("Cast", {normalized}, {cast_output})
        .AddAttribute("to", int64_t{ONNX_NAMESPACE::TensorProto_DataType_FLOAT16});
    normalized = cast_output;
  }
  builder.AddNode("Mul", scale_first ? std::vector<NodeArg*>{scale, normalized} : std::vector<NodeArg*>{normalized, scale},
                  {output});
  builder.SetGraphOutputs();
  ASSERT_STATUS_OK(graph.Resolve());
  std::string data;
  ASSERT_TRUE(model.ToProto().SerializeToString(&data));
  const gsl::span<const std::byte> bytes{reinterpret_cast<const std::byte*>(data.data()), data.size()};
  const std::function<void(const Graph&)> check_fusion =
      [scale_name = scale->Name(), promoted_fp16](const Graph& optimized) {
        if (promoted_fp16) {
          int casts = 0;
          for (const auto& node : optimized.Nodes()) {
            EXPECT_NE(node.OpType(), "SimplifiedLayerNormalization");
            if (node.OpType() == "Cast") ++casts;
          }
          EXPECT_EQ(casts, 2);
          return;
        }
        ASSERT_EQ(optimized.NumberOfNodes(), 1);
        const auto& node = *optimized.Nodes().begin();
        EXPECT_EQ(node.OpType(), "SimplifiedLayerNormalization");
        EXPECT_EQ(node.GetExecutionProviderType(), kWebGpuExecutionProvider);
        ASSERT_EQ(node.InputDefs().size(), 2u);
        EXPECT_EQ(node.InputDefs()[1]->Name(), scale_name);
        ASSERT_EQ(node.OutputDefs().size(), 1u);
        EXPECT_EQ(node.OutputDefs()[0]->TypeAsProto()->tensor_type().elem_type(),
                  utils::ToTensorProtoElementType<T>());
      };
  EPVerificationParams params;
  params.ep_node_assignment = ExpectedEPNodeAssignment::All;
  // FP16 CPU fallback rounds intermediate results; the fused shader accumulates in FP32.
  params.fp32_abs_err = promoted_fp16 ? 1e-4f : (std::is_same_v<T, MLFloat16> ? 0.005f : 1e-5f);
  params.graph_verifier = &check_fusion;
  RunAndVerifyOutputsWithEP(bytes, "SimplifiedLayerNormFusionWebGpu", std::move(ep), builder.feeds_, params);
}

TEST(LayerNorm_WebGPU, SimplifiedLayerNormFusionFloat32) {
  RunSimplifiedLayerNormFusionTest<float>();
}

TEST(LayerNorm_WebGPU, SimplifiedLayerNormFusionRankOneFloat32) {
  for (bool scale_first : {false, true}) {
    RunSimplifiedLayerNormFusionTest<float>(true, scale_first);
  }
}

TEST(LayerNorm_WebGPU, SimplifiedLayerNormFusionRejectsPromotedFp16) {
  RunSimplifiedLayerNormFusionTest<MLFloat16>(false, false, true);
}

TEST(LayerNorm_WebGPU, SimplifiedLayerNormFusionFloat16) {
  RunSimplifiedLayerNormFusionTest<MLFloat16>();
}

TEST(LayerNorm_WebGPU, SkipSimplifiedLayerNormResidualChain) {
  auto ep = DefaultWebGpuExecutionProvider();
  if (!ep) {
    GTEST_SKIP() << "WebGPU execution provider is not available.";
  }
  const std::unordered_map<std::string, int> opsets{{kOnnxDomain, 17}, {kMSDomain, 1}};
  Model model("SkipRMSNorm", false, ModelMetaData(), PathString(), IOnnxRuntimeOpSchemaRegistryList(),
              opsets, {}, DefaultLoggingManager().DefaultLogger());
  auto& graph = model.MainGraph();
  ModelTestBuilder builder(graph);
  std::string skip_name, normalized_name;
  // Widths 124 and 128 share the same vec4 geometry with different row and skip sizes.
  for (int64_t width : {7, 18, 124, 128, 960, 1024, 3072}) {
    const int64_t rows = width == 1024 ? 1 : 5;
    std::vector<float> x(rows * width), skip(rows * width), scale(width), bias(width);
    for (int64_t i = 0; i < rows * width; ++i) {
      x[i] = 0.25f * static_cast<float>(i % 17 - 8);
      skip[i] = 0.125f * static_cast<float>(i % 11 - 5);
    }
    for (int64_t j = 0; j < width; ++j) {
      scale[j] = 0.5f * static_cast<float>(1 + j % 3);
      bias[j] = 0.125f * static_cast<float>(j % 5 - 2);
    }
    auto* input = builder.MakeInput<float>({rows, width}, x);
    auto* residual = builder.MakeInput<float>({rows, width}, skip);
    auto* gamma = builder.MakeInitializer<float>({width}, scale);
    auto* norm_bias = builder.MakeInitializer<float>({width}, bias);
    auto* y = builder.MakeOutput();
    auto* sum = builder.MakeOutput();
    auto* unused = builder.MakeOptionalTensor();
    builder.AddNode("SkipSimplifiedLayerNormalization", {input, residual, gamma, norm_bias},
                    {y, unused, unused, sum}, kMSDomain);
    // Keep opposite inputs live at 124 and 128 to exercise each reuse path independently.
    // Otherwise both can be reused, even for a single row that normally splits across workgroups.
    auto* next_y = width == 124 ? builder.MakeOutput() : builder.MakeIntermediate();
    auto* next_sum = width == 128 ? builder.MakeOutput() : builder.MakeIntermediate();
    builder.AddNode("SkipSimplifiedLayerNormalization", {y, sum, gamma},
                    {next_y, unused, unused, next_sum}, kMSDomain);
    auto* last_y = builder.MakeIntermediate();
    auto* last_sum = builder.MakeIntermediate();
    builder.AddNode("SkipSimplifiedLayerNormalization", {next_y, next_sum, gamma, norm_bias},
                    {last_y, unused, unused, last_sum}, kMSDomain);
    // Graph outputs cannot reuse skip. Keep the single-row result intermediate so the same
    // buffer holds the rounded sum and then the normalized value when output 3 is absent.
    auto* normalized = rows == 1 ? builder.MakeIntermediate() : builder.MakeOutput();
    builder.AddNode("SkipSimplifiedLayerNormalization", {last_y, last_sum, gamma}, {normalized}, kMSDomain);
    if (rows == 1) {
      skip_name = last_sum->Name();
      normalized_name = normalized->Name();
      builder.AddNode("Neg", {normalized}, {builder.MakeOutput()});
    }
  }
  builder.SetGraphOutputs();
  ASSERT_STATUS_OK(graph.Resolve());
  std::string data;
  ASSERT_TRUE(model.ToProto().SerializeToString(&data));
  SessionOptions options;
  InferenceSessionWrapper cpu(options, GetEnvironment());
  InferenceSessionWrapper webgpu(options, GetEnvironment());
  ASSERT_STATUS_OK(webgpu.RegisterExecutionProvider(std::move(ep)));
  for (auto* session : {&cpu, &webgpu}) {
    ASSERT_STATUS_OK(session->Load(data.data(), static_cast<int>(data.size())));
    ASSERT_STATUS_OK(session->Initialize());
  }
  VerifyEPNodeAssignment(webgpu.GetGraph(), kWebGpuExecutionProvider, ExpectedEPNodeAssignment::All);

  const auto& state = webgpu.GetSessionState();
  OrtValueIndex skip_idx, normalized_idx;
  ASSERT_STATUS_OK(state.GetOrtValueNameIdxMap().GetIdx(skip_name, skip_idx));
  ASSERT_STATUS_OK(state.GetOrtValueNameIdxMap().GetIdx(normalized_name, normalized_idx));
  const auto& plan = state.GetExecutionPlan()->GetAllocationPlan();
  // The skip input may itself reuse an earlier intermediate in the chain.
  const auto& skip_plan = plan[skip_idx];
  ASSERT_EQ(plan[normalized_idx].alloc_kind, AllocKind::kReuse);
  EXPECT_EQ(plan[normalized_idx].reused_buffer,
            skip_plan.alloc_kind == AllocKind::kReuse ? skip_plan.reused_buffer : skip_idx);

  std::vector<OrtValue> expected, actual;
  ASSERT_STATUS_OK(cpu.Run(builder.feeds_, builder.output_names_, &expected));
  ASSERT_STATUS_OK(webgpu.Run(builder.feeds_, builder.output_names_, &actual));
  ASSERT_EQ(actual.size(), expected.size());
  for (size_t i = 0; i < expected.size(); ++i) {
    VerifyOutput(builder.output_names_[i], expected[i].Get<Tensor>(), actual[i].Get<Tensor>(), 1e-5f);
  }
}

TEST(LayerNorm_WebGPU, SkipSimplifiedLayerNormRejectsBroadcastSkipAlias) {
  auto ep = DefaultWebGpuExecutionProvider();
  if (!ep) {
    GTEST_SKIP() << "WebGPU execution provider is not available.";
  }
  const auto device = ep->GetDevice();
  Model model("SkipRMSNorm", false, ModelMetaData(), PathString(), IOnnxRuntimeOpSchemaRegistryList(),
              {{kOnnxDomain, 17}, {kMSDomain, 1}}, {}, DefaultLoggingManager().DefaultLogger());
  ModelTestBuilder builder(model.MainGraph());
  auto* x = builder.MakeInput<float>({2, 1, 8}, std::vector<float>(16, 0.0f));
  auto* skip = builder.MakeInput<float>({1, 1, 8}, {1, -1, 1, -1, 1, -1, 1, -1});
  auto* gamma = builder.MakeInitializer<float>({8}, std::vector<float>(8, 1.0f));
  auto* y = builder.MakeOutput();
  builder.AddNode("SkipSimplifiedLayerNormalization", {x, skip, gamma}, {y}, kMSDomain)
      .AddAttribute("epsilon", 0.0f);
  builder.SetGraphOutputs();
  ASSERT_STATUS_OK(model.MainGraph().Resolve());
  const auto data = model.ToProto().SerializeAsString();
  SessionOptions options;
  ASSERT_STATUS_OK(options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
  InferenceSessionWrapper session(options, GetEnvironment());
  ASSERT_STATUS_OK(session.RegisterExecutionProvider(std::move(ep)));
  ASSERT_STATUS_OK(session.Load(data.data(), static_cast<int>(data.size())));
  ASSERT_STATUS_OK(session.Initialize());

  // Bind a one-row skip view of the two-row output allocation.
  const auto allocator = session.GetSessionState().GetAllocator(device);
  ASSERT_NE(allocator, nullptr);
  OrtValue output, skip_view;
  const auto& source = builder.feeds_.at(skip->Name()).Get<Tensor>();
  Tensor::InitOrtValue(source.DataType(), {2, 1, 8}, allocator, output);
  auto& storage = *output.GetMutable<Tensor>();
  Tensor::InitOrtValue(source.DataType(), source.Shape(), storage.MutableDataRaw(), storage.Location(), skip_view);
  ASSERT_STATUS_OK(session.GetDataTransferManager().CopyTensor(source, *skip_view.GetMutable<Tensor>()));
  std::unique_ptr<IOBinding> binding;
  ASSERT_STATUS_OK(session.NewIOBinding(&binding));
  ASSERT_STATUS_OK(binding->BindInput(x->Name(), builder.feeds_.at(x->Name())));
  ASSERT_STATUS_OK(binding->BindInput(skip->Name(), skip_view));
  ASSERT_STATUS_OK(binding->BindOutput(y->Name(), output));
  const auto status = session.Run(RunOptions{}, *binding);
  ASSERT_EQ(status.Code(), common::FAIL) << status.ErrorMessage();
  EXPECT_NE(status.ErrorMessage().find("broadcast skip"), std::string::npos) << status.ErrorMessage();

  // A separate output must still read the original skip row twice.
  ASSERT_STATUS_OK(binding->BindOutput(y->Name()));
  ASSERT_STATUS_OK(session.Run(RunOptions{}, *binding));
  const auto& result = binding->GetOutputs()[0].Get<Tensor>();
  for (int i = 0; i < 16; ++i) {
    EXPECT_NEAR(result.Data<float>()[i], source.Data<float>()[i % 8], 1e-5f);
  }
}

#if defined(ORT_ENABLE_STREAM) && !defined(__wasm__)
void RunSkipSimplifiedLayerNormMultiStreamTest(bool use_view) {
  // Two nonempty streams on the same device select the multi-stream reuse planner.
  PathString config = ORT_TSTR("webgpu_skip_rms_norm_streams_XXXXXX");
  FILE* file = nullptr;
  ASSERT_NO_FATAL_FAILURE(CreateTestFile(file, config));
  ScopedFileDeleter cleanup{config};
  const int written = std::fprintf(file, R"({"type":"DeviceBasedPartitioner","devices":["1","1"],
                                           "streams":[["produce",%s"norm","consume"],["other"]]})",
                                   use_view ? R"("view",)" : "");
  ASSERT_EQ(std::fclose(file), 0);
  ASSERT_GE(written, 0);
  SessionOptions options;
  options.graph_optimization_level = TransformerLevel::Default;
  ASSERT_STATUS_OK(options.config_options.AddConfigEntry(kNodePartitionConfigFile, ToUTF8String(config).c_str()));
  ASSERT_STATUS_OK(options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));

  for (bool consume_sum : {false, true}) {
    for (bool repeated : {false, true}) {
      SCOPED_TRACE(MakeString("use_view=", use_view, ", consume_sum=", consume_sum, ", repeated=", repeated));
      auto ep = DefaultWebGpuExecutionProvider();
      if (!ep) {
        GTEST_SKIP() << "WebGPU execution provider is not available.";
      }
      Model model("SkipRMSNorm", false, ModelMetaData(), PathString(), IOnnxRuntimeOpSchemaRegistryList(),
                  {{kOnnxDomain, 17}, {kMSDomain, 1}}, {}, DefaultLoggingManager().DefaultLogger());
      auto& graph = model.MainGraph();
      ModelTestBuilder builder(graph);
      auto* x = builder.MakeInput<float>({2, 4}, std::vector<float>(8, 1.0f));
      auto* s = builder.MakeInput<float>({2, 4}, std::vector<float>(8, -3.0f));
      auto* gamma = builder.MakeInitializer<float>({4}, {1, 2, 3, 4});
      auto* t = builder.MakeIntermediate();
      auto* intermediate = builder.MakeIntermediate();
      graph.AddNode("produce", "Neg", "", {x}, {t});
      // A view has a different name but still shares t's allocation.
      auto* candidate = t;
      if (use_view) {
        candidate = builder.MakeIntermediate();
        auto* dims = builder.MakeInitializer<int64_t>({2}, {2, 4});
        graph.AddNode("view", "Reshape", "", {t, dims}, {candidate});
      }
      // Output 0 can reuse skip, output 3 can reuse input.
      std::vector<NodeArg*> outputs{intermediate};
      if (consume_sum) {
        auto* unused = builder.MakeOptionalTensor();
        outputs = {builder.MakeOutput(), unused, unused, intermediate};
      }
      auto* other = repeated ? t : s;
      auto* input = consume_sum ? candidate : other;
      auto* skip = consume_sum ? other : candidate;
      graph.AddNode("norm", "SkipSimplifiedLayerNormalization", "", {input, skip, gamma}, outputs, nullptr, kMSDomain)
          .AddAttribute("epsilon", 0.0f);
      graph.AddNode("consume", "Neg", "", {intermediate}, {builder.MakeOutput()});
      graph.AddNode("other", "Neg", "", {s}, {builder.MakeOutput()});
      builder.SetGraphOutputs();
      ASSERT_STATUS_OK(graph.Resolve());
      const auto data = model.ToProto().SerializeAsString();
      InferenceSessionWrapper session(options, GetEnvironment());
      ASSERT_STATUS_OK(session.RegisterExecutionProvider(std::move(ep)));
      ASSERT_STATUS_OK(session.Load(data.data(), static_cast<int>(data.size())));
      ASSERT_STATUS_OK(session.Initialize());

      const auto& state = session.GetSessionState();
      const auto& plan = *state.GetExecutionPlan();
      ASSERT_EQ(plan.execution_plan.size(), 2u);
      OrtValueIndex source, target;
      ASSERT_STATUS_OK(state.GetOrtValueNameIdxMap().GetIdx(t->Name(), source));
      ASSERT_STATUS_OK(state.GetOrtValueNameIdxMap().GetIdx(intermediate->Name(), target));
      if (use_view) {
        OrtValueIndex view;
        ASSERT_STATUS_OK(state.GetOrtValueNameIdxMap().GetIdx(candidate->Name(), view));
        ASSERT_EQ(plan.GetAllocationPlan()[view].alloc_kind, AllocKind::kReuse);
        ASSERT_EQ(plan.GetAllocationPlan()[view].reused_buffer, source);
      }
      const auto& allocation = plan.GetAllocationPlan()[target];
      ASSERT_EQ(allocation.alloc_kind == AllocKind::kReuse && allocation.reused_buffer == source, !repeated);

      std::vector<OrtValue> results;
      ASSERT_STATUS_OK(session.Run(builder.feeds_, builder.output_names_, &results));
      ASSERT_EQ(results.size(), builder.output_names_.size());
      for (int i = 0; i < 8; ++i) {
        const float scale = static_cast<float>(1 + i % 4);
        if (consume_sum) {
          EXPECT_FLOAT_EQ(results[0].Get<Tensor>().Data<float>()[i], -scale);
          EXPECT_FLOAT_EQ(results[1].Get<Tensor>().Data<float>()[i], repeated ? 2.0f : 4.0f);
        } else {
          EXPECT_FLOAT_EQ(results[0].Get<Tensor>().Data<float>()[i], scale);
        }
        EXPECT_FLOAT_EQ(results.back().Get<Tensor>().Data<float>()[i], 3.0f);
      }
    }
  }
}

TEST(LayerNorm_WebGPU, SkipSimplifiedLayerNormMultiStreamRepeatedInput) {
  RunSkipSimplifiedLayerNormMultiStreamTest(false);
  RunSkipSimplifiedLayerNormMultiStreamTest(true);
}
#endif
#endif

TEST(LayerNorm_WebGPU, SkipSimplifiedLayerNormLowWorkgroupLimits) {
#if defined(ORT_USE_EP_API_ADAPTERS)
  GTEST_SKIP() << "Workgroup limit test options require the native test factory.";
#else
  // Cap invocations for packed rows and X independently for a wide row.
  for (int64_t width : {960, 3072, 4}) {
    SCOPED_TRACE(width);
    WebGpuExecutionProviderTestOptions options{};
    if (width == 3072) {
      options.max_compute_workgroup_size_x = 128;
    } else {
      options.max_compute_invocations_per_workgroup = 128;
    }
    auto provider = WebGpuExecutionProviderWithTestOptions(options);
    if (!provider) {
      GTEST_SKIP() << "WebGPU EP test options are not available";
    }

    // Leave a partial last group even when a single lane handles the entire row.
    const int64_t rows = width == 4 ? 129 : 5;
    const TensorShapeVector shape{rows, width};
    std::vector<float> input(rows * width), skip(rows * width);
    for (size_t i = 0; i < input.size(); ++i) {
      input[i] = i % 3 == 0 ? -1.0f : 1.0f;
      skip[i] = -0.5f * input[i];
    }

    SessionOptions session_options;
    ASSERT_STATUS_OK(session_options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
    OpTester test("SkipSimplifiedLayerNormalization", 1, kMSDomain);
    // The residual has magnitude 0.5, so its mean square plus epsilon is exactly one.
    test.AddAttribute("epsilon", 0.75f);
    test.AddInput<float>("input", shape, input);
    test.AddInput<float>("skip", shape, skip);
    test.AddInput<float>("gamma", {width}, std::vector<float>(width, 2.0f));
    test.AddOutput<float>("output", shape, input);
    test.Config(session_options).ConfigEp(std::move(provider)).RunWithConfig();
  }
#endif
}

// `with_stats` adds Mean and InvStdDev, or only InvStdDev for SimplifiedLayerNormalization.
template <typename T, typename V>
void RunLayerNormTest(bool simplified, bool has_bias, bool with_stats) {
  // Cover scalar, vec2, vec4, multiple elements per thread, and split normalization. The simplified shader gives each
  // row 1 to 256 threads, and these shapes hit every count; the last eight span several workgroups, most leaving the
  // last one partly empty.
  for (const auto& dims : {TensorShapeVector{2, 3}, {2, 6}, {2, 128}, {2, 260}, {2, 1024}, {1, 1024}, {300, 6}, {300, 7}, {150, 18}, {70, 128}, {37, 37}, {21, 260}, {3, 1028}, {3, 2052}}) {
    SCOPED_TRACE(MakeString("shape=", TensorShape(dims), ", simplified=", simplified, ", bias=", has_bias,
                            ", stats=", with_stats));
    auto webgpu_ep = DefaultWebGpuExecutionProvider();
    if (!webgpu_ep) {
      GTEST_SKIP() << "WebGPU execution provider is not available.";
    }

    constexpr float epsilon = 1e-5f;
    const int64_t norm_count = dims[0];
    const int64_t norm_size = dims[1];
    InlinedVector<T> input;
    InlinedVector<V> scale;
    InlinedVector<V> bias;
    InlinedVector<V> expected;
    InlinedVector<float> mean;
    InlinedVector<float> inv_std_dev;
    input.reserve(norm_count * norm_size);
    expected.reserve(norm_count * norm_size);
    scale.reserve(norm_size);
    bias.reserve(norm_size);
    mean.reserve(norm_count);
    inv_std_dev.reserve(norm_count);

    for (int64_t j = 0; j < norm_size; ++j) {
      scale.emplace_back(0.5f * static_cast<float>(1 + j % 3));
      bias.emplace_back(0.125f * static_cast<float>(j % 5 - 2));
    }

    for (int64_t n = 0; n < norm_count; ++n) {
      double sum = 0.0;
      for (int64_t j = 0; j < norm_size; ++j) {
        // A prime period longer than the rows in one workgroup keeps nearby rows distinct.
        input.emplace_back(0.25f * static_cast<float>(j % 17 - 8) + 0.5f * static_cast<float>(n % 257));
        sum += static_cast<float>(input.back());
      }
      const double row_mean = simplified ? 0.0 : sum / norm_size;
      double squared_deviation = 0.0;
      for (int64_t j = 0; j < norm_size; ++j) {
        const double deviation = static_cast<float>(input[n * norm_size + j]) - row_mean;
        squared_deviation += deviation * deviation;
      }
      const double row_inv_std_dev = 1.0 / std::sqrt(squared_deviation / norm_size + epsilon);
      mean.push_back(static_cast<float>(row_mean));
      inv_std_dev.push_back(static_cast<float>(row_inv_std_dev));
      for (int64_t j = 0; j < norm_size; ++j) {
        const V normalized(static_cast<float>((static_cast<float>(input[n * norm_size + j]) - row_mean) * row_inv_std_dev));
        expected.emplace_back(static_cast<float>(normalized) * static_cast<float>(scale[j]) +
                              (has_bias ? static_cast<float>(bias[j]) : 0.0f));
      }
    }

    OpTester test(simplified ? "SimplifiedLayerNormalization" : "LayerNormalization", 15);
    test.AddAttribute("epsilon", epsilon);
    test.AddInput<T>("X", dims, input.data(), input.size());
    test.AddInput<V>("Scale", {norm_size}, scale.data(), scale.size(), true);
    if (has_bias) {
      test.AddInput<V>("B", {norm_size}, bias.data(), bias.size(), true);
    }
    test.AddOutput<V>("Y", dims, expected.data(), expected.size());
    constexpr float tolerance = std::is_same_v<V, MLFloat16> ? 0.002f : 1e-5f;
    test.SetOutputAbsErr("Y", tolerance);
    test.SetOutputRelErr("Y", tolerance);
    if (with_stats) {
      if (!simplified) {
        test.AddOutput<float>("Mean", {norm_count, 1}, mean.data(), mean.size());
      }
      test.AddOutput<float>("InvStdDev", {norm_count, 1}, inv_std_dev.data(), inv_std_dev.size());
    }
    SessionOptions session_options;
    ASSERT_STATUS_OK(session_options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
    test.Config(session_options).ConfigEp(std::move(webgpu_ep)).RunWithConfig();
    if (testing::Test::IsSkipped()) {
      return;
    }
    ASSERT_EQ(test.GetFetches().size(), with_stats ? (simplified ? 2u : 3u) : 1u);
  }
}

template <typename T, typename V>
void RunLayerNormTests() {
  RunLayerNormTest<T, V>(false, false, true);
  RunLayerNormTest<T, V>(false, true, true);
  RunLayerNormTest<T, V>(true, false, false);
  RunLayerNormTest<T, V>(true, false, true);
}

template <typename T>
void RunLayerNormLargeOffsetTest(bool constant) {
  // Include the issue's shape, scalar/vec2/vec4, and both normalization dispatch paths.
  for (const auto& dims : {TensorShapeVector{1, 16}, {2, 3}, {2, 6}, {2, 16}, {2, 260}, {2, 1024}, {1, 512}, {1, 1024}}) {
    // 4080.11767578125 rounds away from itself after an FP32 sum/divide for a three-element constant row.
    for (float input_offset : {1000.0f, 2396.814f, 4080.11767578125f, 10000.0f}) {
      for (bool has_bias : {false, true}) {
        SCOPED_TRACE(MakeString("shape=", TensorShape(dims), ", offset=", input_offset,
                                ", constant=", constant, ", bias=", has_bias));
        auto webgpu_ep = DefaultWebGpuExecutionProvider();
        if (!webgpu_ep) {
          GTEST_SKIP() << "WebGPU execution provider is not available.";
        }

        constexpr float epsilon = 1e-5f;
        const int64_t norm_count = dims[0];
        const int64_t norm_size = dims[1];
        InlinedVector<T> input, scale, bias, expected;
        InlinedVector<float> mean, inv_std_dev;
        input.reserve(norm_count * norm_size);
        expected.reserve(norm_count * norm_size);
        scale.reserve(norm_size);
        bias.reserve(norm_size);
        mean.reserve(norm_count);
        inv_std_dev.reserve(norm_count);
        for (int64_t j = 0; j < norm_size; ++j) {
          scale.emplace_back(0.5f * static_cast<float>(1 + j % 3));
          bias.emplace_back(0.125f * static_cast<float>(j % 5 - 2));
        }
        for (int64_t n = 0; n < norm_count; ++n) {
          double sum = 0.0;
          for (int64_t j = 0; j < norm_size; ++j) {
            input.emplace_back((n == 0 ? input_offset : -input_offset) +
                               (constant ? 0.0f : 0.5f * static_cast<float>(j % 17 - 8)));
            sum += static_cast<float>(input.back());
          }
          const double row_mean = sum / norm_size;
          double squared_deviation = 0.0;
          for (int64_t j = 0; j < norm_size; ++j) {
            const double deviation = static_cast<float>(input[n * norm_size + j]) - row_mean;
            squared_deviation += deviation * deviation;
          }
          const double row_inv_std_dev = 1.0 / std::sqrt(squared_deviation / norm_size + epsilon);
          mean.push_back(static_cast<float>(row_mean));
          inv_std_dev.push_back(static_cast<float>(row_inv_std_dev));
          for (int64_t j = 0; j < norm_size; ++j) {
            const T normalized(static_cast<float>((static_cast<float>(input[n * norm_size + j]) - row_mean) *
                                                  row_inv_std_dev));
            expected.emplace_back(static_cast<float>(normalized) * static_cast<float>(scale[j]) +
                                  (has_bias ? static_cast<float>(bias[j]) : 0.0f));
          }
        }

        OpTester test("LayerNormalization", 17);
        test.AddAttribute("epsilon", epsilon);
        test.AddInput<T>("X", dims, input.data(), input.size());
        test.AddInput<T>("Scale", {norm_size}, scale.data(), scale.size(), true);
        if (has_bias) {
          test.AddInput<T>("B", {norm_size}, bias.data(), bias.size(), true);
        }
        test.AddOutput<T>("Y", dims, expected.data(), expected.size());
        test.AddOutput<float>("Mean", {norm_count, 1}, mean.data(), mean.size());
        test.AddOutput<float>("InvStdDev", {norm_count, 1}, inv_std_dev.data(), inv_std_dev.size());
        // GPU arithmetic may round the large mean to FP32 before subtraction.
        const float tolerance = constant ? 1e-5f : (std::is_same_v<T, MLFloat16> ? 0.002f : 1e-4f);
        test.SetOutputAbsErr("Y", tolerance);
        test.SetOutputRelErr("Y", tolerance);
        SessionOptions session_options;
        ASSERT_STATUS_OK(session_options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
        test.Config(session_options).ConfigEp(std::move(webgpu_ep)).RunWithConfig();
        if (testing::Test::IsSkipped()) {
          return;
        }
        ASSERT_EQ(test.GetFetches().size(), 3u);
      }
    }
  }
}

void RunLayerNormMixedSignMeanTest(int64_t norm_size) {
  for (int opset : {15, 17}) {
    for (float residual : {1.0f, -1.0f}) {
      for (bool has_inv_std_dev : {false, true}) {
        SCOPED_TRACE(MakeString("norm_size=", norm_size, ", opset=", opset, ", residual=", residual,
                                ", inv_std_dev=", has_inv_std_dev));
        auto webgpu_ep = DefaultWebGpuExecutionProvider();
        if (!webgpu_ep) {
          GTEST_SKIP() << "WebGPU execution provider is not available.";
        }

        constexpr float epsilon = 1e-5f;
        InlinedVector<float> input(static_cast<size_t>(norm_size), residual);
        input[0] = 1e8f;
        input[1] = -1e8f;
        const double mean = static_cast<double>(residual) * (norm_size - 2) / norm_size;
        double squared_deviation = 0.0;
        for (float value : input) {
          const double deviation = static_cast<double>(value) - mean;
          squared_deviation += deviation * deviation;
        }
        const double inv_std_dev = 1.0 / std::sqrt(squared_deviation / norm_size + epsilon);
        InlinedVector<float> expected;
        expected.reserve(norm_size);
        for (float value : input) {
          expected.push_back(static_cast<float>((static_cast<double>(value) - mean) * inv_std_dev));
        }

        OpTester test("LayerNormalization", opset);
        test.AddAttribute("epsilon", epsilon);
        test.AddInput<float>("X", {1, norm_size}, input.data(), input.size());
        const InlinedVector<float> scale(static_cast<size_t>(norm_size), 1.0f);
        test.AddInput<float>("Scale", {norm_size}, scale.data(), scale.size(), true);
        test.AddOutput<float>("Y", {1, norm_size}, expected.data(), expected.size());
        test.AddOutput<float>("Mean", {1, 1}, {static_cast<float>(mean)});
        test.SetOutputAbsErr("Mean", 1e-6f);
        test.SetOutputRelErr("Mean", 1e-6f);
        if (has_inv_std_dev) {
          test.AddOutput<float>("InvStdDev", {1, 1}, {static_cast<float>(inv_std_dev)});
        }
        SessionOptions session_options;
        ASSERT_STATUS_OK(session_options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
        test.Config(session_options).ConfigEp(std::move(webgpu_ep)).RunWithConfig();
        ASSERT_EQ(test.GetFetches().size(), has_inv_std_dev ? 3u : 2u);
      }
    }
  }
}

void RunLayerNormCancellationTest(int64_t norm_size, bool scaled_output, bool all_permutations = true,
                                  float residual = 1.0f) {
  // Permute the large cancelling values and small residuals across vector lanes.
  std::array<float, 4> values = scaled_output ? std::array<float, 4>{-1e8f, -1.0f, 1.0f, 1e8f}
                                              : std::array<float, 4>{-1e8f, 0.0f, residual, 1e8f};
  do {
    for (int output_mask : {0, 1, 2, 3}) {
      SCOPED_TRACE(MakeString("norm_size=", norm_size, ", scaled_output=", scaled_output,
                              ", outputs=", output_mask, ", values=", values[0], ",", values[1], ",", values[2], ",", values[3]));
      auto webgpu_ep = DefaultWebGpuExecutionProvider();
      if (!webgpu_ep) {
        GTEST_SKIP() << "WebGPU execution provider is not available.";
      }
      constexpr float epsilon = 1e-5f;
      const float scale_value = scaled_output ? 1e8f : 1.0f;
      InlinedVector<float> input(static_cast<size_t>(norm_size), 0.0f);
      std::copy(values.begin(), values.end(), input.begin());
      const double mean = scaled_output ? 0.0 : static_cast<double>(residual) / norm_size;
      double squared_deviation = 0.0;
      for (float value : input) {
        const double deviation = static_cast<double>(value) - mean;
        squared_deviation += deviation * deviation;
      }
      const double inv_std_dev = 1.0 / std::sqrt(squared_deviation / norm_size + epsilon);
      InlinedVector<float> expected;
      expected.reserve(norm_size);
      for (float value : input) {
        expected.push_back(static_cast<float>((static_cast<double>(value) - mean) * inv_std_dev * scale_value));
      }
      OpTester test("LayerNormalization", 17);
      test.AddAttribute("epsilon", epsilon);
      test.AddInput<float>("X", {1, norm_size}, input.data(), input.size());
      const InlinedVector<float> scale(static_cast<size_t>(norm_size), scale_value);
      test.AddInput<float>("Scale", {norm_size}, scale.data(), scale.size(), true);
      test.AddOutput<float>("Y", {1, norm_size}, expected.data(), expected.size());
      test.SetOutputAbsErr("Y", 1e-5f);
      test.SetOutputRelErr("Y", 1e-5f);
      if (output_mask & 1) {
        test.AddOutput<float>("Mean", {1, 1}, {static_cast<float>(mean)});
        test.SetOutputAbsErr("Mean", 1e-6f);
        test.SetOutputRelErr("Mean", 1e-6f);
      } else if (output_mask & 2) {
        test.AddOptionalOutputEdge<float>();
      }
      if (output_mask & 2) {
        test.AddOutput<float>("InvStdDev", {1, 1}, {static_cast<float>(inv_std_dev)});
      }
      SessionOptions session_options;
      ASSERT_STATUS_OK(session_options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
      test.Config(session_options).ConfigEp(std::move(webgpu_ep)).RunWithConfig();
    }
  } while (all_permutations && std::next_permutation(values.begin(), values.end()));
}

template <typename V, typename U>
void CheckLayerNormKernelTypes(const KernelRegistry& kernel_registry, bool simplified, bool expect_supported) {
  SCOPED_TRACE(MakeString("simplified=", simplified, ", V=", DataTypeImpl::ToString(DataTypeImpl::GetTensorType<V>()),
                          ", U=", DataTypeImpl::ToString(DataTypeImpl::GetTensorType<U>())));
  // Kernel registration checks need a graph without an OpTester inference run.
  const auto& logger = DefaultLoggingManager().DefaultLogger();
  Model model("LayerNormKernelTypes", false, ModelMetaData{}, PathString{}, IOnnxRuntimeOpSchemaRegistryList{},
              {{kOnnxDomain, 15}}, {}, logger);
  auto& graph = model.MainGraph();
  auto& x = graph.GetOrCreateNodeArg("X", DataTypeImpl::GetTensorType<float>()->GetTypeProto());
  const auto* v_type = DataTypeImpl::GetTensorType<V>()->GetTypeProto();
  const auto* u_type = DataTypeImpl::GetTensorType<U>()->GetTypeProto();
  auto& scale = graph.GetOrCreateNodeArg("Scale", v_type);
  InlinedVector<NodeArg*> outputs{&graph.GetOrCreateNodeArg("Y", v_type)};
  if (!simplified) {
    outputs.push_back(&graph.GetOrCreateNodeArg("Mean", u_type));
  }
  outputs.push_back(&graph.GetOrCreateNodeArg("InvStdDev", u_type));
  auto& node = graph.AddNode("LayerNorm", simplified ? "SimplifiedLayerNormalization" : "LayerNormalization", "",
                             {&x, &scale}, outputs);
  node.AddAttribute("stash_type", static_cast<int64_t>(std::is_same_v<U, double>
                                                           ? ONNX_NAMESPACE::TensorProto_DataType_DOUBLE
                                                           : ONNX_NAMESPACE::TensorProto_DataType_FLOAT));

  ASSERT_STATUS_OK(graph.Resolve());
  ASSERT_EQ(graph.NumberOfNodes(), 1u);
  const KernelCreateInfo* kernel_create_info = nullptr;
  const auto status = kernel_registry.TryFindKernel(node, kWebGpuExecutionProvider,
                                                    OpSchemaKernelTypeStrResolver{}, logger, &kernel_create_info);
  EXPECT_EQ(status.IsOK(), expect_supported) << status.ErrorMessage();
  EXPECT_EQ(kernel_create_info != nullptr, expect_supported);
}

}  // namespace

TEST(LayerNorm_WebGPU, KernelTypeSupport) {
  auto webgpu_ep = DefaultWebGpuExecutionProvider();
  if (!webgpu_ep) {
    GTEST_SKIP() << "WebGPU execution provider is not available.";
  }
  auto kernel_registry = webgpu_ep->GetKernelRegistry();
  ASSERT_NE(kernel_registry, nullptr);
  for (bool simplified : {false, true}) {
    CheckLayerNormKernelTypes<float, float>(*kernel_registry, simplified, true);
    CheckLayerNormKernelTypes<MLFloat16, float>(*kernel_registry, simplified, true);
    CheckLayerNormKernelTypes<double, float>(*kernel_registry, simplified, false);
    CheckLayerNormKernelTypes<BFloat16, float>(*kernel_registry, simplified, false);
    CheckLayerNormKernelTypes<float, double>(*kernel_registry, simplified, false);
  }
}

TEST(LayerNorm_WebGPU, Float16InputFloat32Output) {
  RunLayerNormTests<MLFloat16, float>();
}

TEST(LayerNorm_WebGPU, Float32InputFloat16Output) {
  RunLayerNormTests<float, MLFloat16>();
}

TEST(LayerNorm_WebGPU, Float16) {
  RunLayerNormTests<MLFloat16, MLFloat16>();
}

TEST(LayerNorm_WebGPU, Float32) {
  RunLayerNormTests<float, float>();
}

TEST(LayerNorm_WebGPU, ConstantFloat32) {
  RunLayerNormLargeOffsetTest<float>(true);
}

TEST(LayerNorm_WebGPU, ConstantFloat16) {
  RunLayerNormLargeOffsetTest<MLFloat16>(true);
}

TEST(LayerNorm_WebGPU, NearlyConstantFloat32) {
  RunLayerNormLargeOffsetTest<float>(false);
}

TEST(LayerNorm_WebGPU, NearlyConstantFloat16) {
  RunLayerNormLargeOffsetTest<MLFloat16>(false);
}

TEST(LayerNorm_WebGPU, MixedSignMean) {
  RunLayerNormMixedSignMeanTest(4);
}

TEST(LayerNorm_WebGPU, MixedSignMeanSplit) {
  RunLayerNormMixedSignMeanTest(512);
  RunLayerNormMixedSignMeanTest(1024);
}

TEST(LayerNorm_WebGPU, ScaledCancellation) {
  RunLayerNormCancellationTest(4, true);
  RunLayerNormCancellationTest(5, true, /*all_permutations=*/false);
  RunLayerNormCancellationTest(6, true, /*all_permutations=*/false);
  RunLayerNormCancellationTest(260, true, /*all_permutations=*/false);
}

TEST(LayerNorm_WebGPU, ScaledCancellationSplit) {
  RunLayerNormCancellationTest(512, true);
  RunLayerNormCancellationTest(1024, true, /*all_permutations=*/false);
}

TEST(LayerNorm_WebGPU, MeanCancellationOrder) {
  RunLayerNormCancellationTest(4, false);
  RunLayerNormCancellationTest(5, false, /*all_permutations=*/false);
  RunLayerNormCancellationTest(6, false, /*all_permutations=*/false);
  RunLayerNormCancellationTest(260, false, /*all_permutations=*/false);
}

TEST(LayerNorm_WebGPU, MeanCancellationOrderSplit) {
  RunLayerNormCancellationTest(512, false);
  RunLayerNormCancellationTest(1024, false, /*all_permutations=*/false);
}

TEST(LayerNorm_WebGPU, MeanRoundingCorrection) {
  // Unlike +/-1, +/-5 changes the rounded sum with 1e8, so the rounding error must be recovered.
  for (int64_t norm_size : {4, 512}) {
    for (float residual : {-5.0f, 5.0f}) {
      RunLayerNormCancellationTest(norm_size, false, /*all_permutations=*/false, residual);
    }
  }
}

}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(DISABLE_CONTRIB_OPS)
