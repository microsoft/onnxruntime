// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#if !defined(__wasm__)

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "gtest/gtest.h"
#include "core/providers/webgpu/webgpu_context.h"
#include "core/providers/webgpu/webgpu_provider_factory_creator.h"
#include "core/session/onnxruntime_session_options_config_keys.h"
#include "core/session/inference_session.h"
#include "core/session/IOBinding.h"
#include "test/util/include/test_environment.h"
#include "test/providers/provider_test_utils.h"
#include "test/util/include/default_providers.h"

namespace onnxruntime::test {
namespace {

class StorageBindingOpTester : public OpTester {
 public:
  using OpTester::GetInputData;
  using OpTester::GetOutputData;
  using OpTester::OpTester;
  void MarkExecuted() { SetTestFunctionCalled(); }
};

// Use an actual eight-binding device even on GPUs whose adapter supports more.
class WebGpuStorageBindingTest : public testing::Test {
 protected:
  void SetUp() override {
    auto bootstrap = DefaultWebGpuExecutionProvider();
    ASSERT_NE(bootstrap, nullptr);
    const auto& bootstrap_context = webgpu::WebGpuContextFactory::GetContext(0);
    instance_ = bootstrap_context.Instance();
    wgpu::RequestAdapterOptions request;
    request.backendType = bootstrap_context.AdapterInfo().backendType;
    wgpu::Adapter adapter;
    auto adapter_future = instance_.RequestAdapter(
        &request, wgpu::CallbackMode::WaitAnyOnly,
        [](wgpu::RequestAdapterStatus status, wgpu::Adapter value, wgpu::StringView, wgpu::Adapter* result) {
          if (status == wgpu::RequestAdapterStatus::Success) *result = std::move(value);
        },
        &adapter);
    ASSERT_EQ(instance_.WaitAny(adapter_future, UINT64_MAX), wgpu::WaitStatus::Success);
    ASSERT_NE(adapter, nullptr);
    wgpu::Limits limits;
    ASSERT_EQ(adapter.GetLimits(&limits), wgpu::Status::Success);
    limits.maxStorageBuffersPerShaderStage = 8;
    std::vector<wgpu::FeatureName> features{wgpu::FeatureName::ImplicitDeviceSynchronization};
    for (auto feature : {wgpu::FeatureName::ShaderF16, wgpu::FeatureName::Subgroups,
                         wgpu::FeatureName::ChromiumExperimentalSubgroupMatrix}) {
      if (adapter.HasFeature(feature)) features.push_back(feature);
    }
    wgpu::DeviceDescriptor descriptor;
    descriptor.requiredLimits = &limits;
    descriptor.requiredFeatures = features.data();
    descriptor.requiredFeatureCount = features.size();
    auto device_future = adapter.RequestDevice(
        &descriptor, wgpu::CallbackMode::WaitAnyOnly,
        [](wgpu::RequestDeviceStatus status, wgpu::Device value, wgpu::StringView, wgpu::Device* result) {
          if (status == wgpu::RequestDeviceStatus::Success) *result = std::move(value);
        },
        &device_);
    ASSERT_EQ(instance_.WaitAny(device_future, UINT64_MAX), wgpu::WaitStatus::Success);
    ASSERT_NE(device_, nullptr);
  }

  std::unique_ptr<IExecutionProvider> CreateEp(const ConfigOptions& extra_options = {}, uint64_t max_binding_size = 0) {
    ConfigOptions options = extra_options;
    using namespace webgpu::options;
    ORT_THROW_IF_ERROR(options.AddConfigEntry(kDeviceId, "32757"));
    ORT_THROW_IF_ERROR(options.AddConfigEntry(kWebGpuInstance, std::to_string(reinterpret_cast<uintptr_t>(instance_.Get())).c_str()));
    ORT_THROW_IF_ERROR(options.AddConfigEntry(kWebGpuDevice, std::to_string(reinterpret_cast<uintptr_t>(device_.Get())).c_str()));
    ORT_THROW_IF_ERROR(options.AddConfigEntry(kPreserveDevice, "0"));
    WebGpuExecutionProviderTestOptions test_options;
    test_options.max_storage_buffer_binding_size = max_binding_size;
    auto ep = max_binding_size == 0
                  ? WebGpuProviderFactoryCreator::Create(options)->CreateProvider()
                  : WebGpuProviderFactoryCreator::CreateForTesting(options, test_options)->CreateProvider();
    ORT_ENFORCE(webgpu::WebGpuContextFactory::GetContext(32757).DeviceLimits().maxStorageBuffersPerShaderStage == 8);
    return ep;
  }

  void Run(OpTester& test, const ConfigOptions& extra_options = {}, uint64_t max_binding_size = 0) {
    std::vector<std::unique_ptr<IExecutionProvider>> providers;
    providers.push_back(CreateEp(extra_options, max_binding_size));
    SessionOptions session_options;
    ASSERT_STATUS_OK(session_options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
    test.Run(session_options, OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &providers);
  }

  void RunCapturedPackedGqa(StorageBindingOpTester& test, const ConfigOptions& options, int bits) {
    test.MarkExecuted();
    auto& model = test.BuildModel();
    ASSERT_STATUS_OK(model.MainGraph().Resolve());
    const std::string bytes = model.ToProto().SerializeAsString();
    SessionOptions session_options;
    ASSERT_STATUS_OK(session_options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
    InferenceSession session(session_options, GetEnvironment());
    auto provider = CreateEp(options);
    auto* ep = provider.get();
    ASSERT_STATUS_OK(session.RegisterExecutionProvider(std::move(provider)));
    ASSERT_STATUS_OK(session.Load(bytes.data(), static_cast<int>(bytes.size())));
    ASSERT_STATUS_OK(session.Initialize());
    OrtMemoryInfo gpu_info(WEBGPU_BUFFER, OrtDeviceAllocator,
                           ep->GetDevice());
    auto allocator = session.GetAllocator(gpu_info);
    ASSERT_NE(allocator, nullptr);
    auto cpu_allocator = std::make_shared<CPUAllocator>();
    auto transfer = ep->GetDataTransfer();
    std::unique_ptr<IOBinding> binding;
    ASSERT_STATUS_OK(session.NewIOBinding(&binding));
    InlinedHashMap<std::string, OrtValue> inputs;
    for (const auto& input : test.GetInputData()) {
      if (!input.def.Exists()) continue;
      const auto& cpu = input.data.Get<Tensor>();
      Tensor gpu(cpu.DataType(), cpu.Shape(), allocator);
      ASSERT_STATUS_OK(transfer->CopyTensor(cpu, gpu));
      OrtValue value;
      Tensor::InitOrtValue(std::move(gpu), value);
      inputs.emplace(input.def.Name(), value);
      ASSERT_STATUS_OK(binding->BindInput(input.def.Name(), value));
    }
    OrtValue output;
    Tensor::InitOrtValue(Tensor(DataTypeImpl::GetType<float>(), TensorShape{1, 1, 32}, allocator), output);
    ASSERT_STATUS_OK(binding->BindOutput("output", output));
    ASSERT_STATUS_OK(binding->BindOutput("present_key", inputs.at("past_key")));
    ASSERT_STATUS_OK(binding->BindOutput("present_value", inputs.at("past_value")));
    float initial_key_scale = 0.f;
    for (int run = 0; run < 3; ++run) {
      if (run == 2) {
        // The two length tensors are the smallest compatible pair. Replay must
        // refresh them so that the new K/V lands in row 1 and row 0 survives.
        for (auto& input : test.GetInputData()) {
          if (!input.def.Exists()) continue;
          auto& cpu = *input.data.GetMutable<Tensor>();
          if (input.def.Name() == "seqlens_k") {
            cpu.MutableData<int32_t>()[0] = 1;
          } else if (input.def.Name() == "total_sequence_length") {
            cpu.MutableData<int32_t>()[0] = 2;
          } else if (input.def.Name() == "cos_cache") {
            std::fill_n(cpu.MutableData<float>(), cpu.Shape().Size(), 2.f);
          } else if (input.def.Name() == "query") {
            // Zero queries give both cache rows equal attention weights.
            std::fill_n(cpu.MutableData<float>(), 32, 0.f);
            cpu.MutableData<float>()[48] = 3.f;
          } else {
            continue;
          }
          ASSERT_STATUS_OK(transfer->CopyTensor(cpu, *inputs.at(input.def.Name()).GetMutable<Tensor>()));
        }
      }
      ASSERT_STATUS_OK(binding->SynchronizeInputs());
      ASSERT_STATUS_OK(session.Run(RunOptions{}, *binding));
      Tensor result(DataTypeImpl::GetType<float>(), output.Get<Tensor>().Shape(), cpu_allocator);
      ASSERT_STATUS_OK(transfer->CopyTensor(output.Get<Tensor>(), result));
      for (int i = 0; i < 32; ++i) {
        // A 16-element impulse transforms to unit coordinates 1/4. Q4 snaps
        // those to its outer centroid 0.2377; the inverse transform scales by 4.
        const float quantized_impulse_factor = bits == 4 ? 4.f * .2377f : 1.f;
        const float expected = i % 16 == 0 ? (run == 2 ? 2.5f : 2.f) * quantized_impulse_factor : 0.f;
        EXPECT_NEAR(result.Data<float>()[i], expected, 1e-4f);
      }
      const auto& key = inputs.at("past_key").Get<Tensor>();
      Tensor key_copy(key.DataType(), key.Shape(), cpu_allocator);
      ASSERT_STATUS_OK(transfer->CopyTensor(key, key_copy));
      if (bits == 0) {
        for (int i = 0; i < 16; ++i) {
          EXPECT_NEAR(key_copy.Data<float>()[i], 1.f, 1e-5f);
          if (run == 2) {
            EXPECT_NEAR(key_copy.Data<float>()[16 + i], 2.f, 1e-5f);
          }
        }
      } else {
        // Each quantized row starts with an fp32 scale. Doubling cosine doubles the new row's scale.
        const float scale = key_copy.Data<float>()[0];
        ASSERT_GT(scale, 0.f);
        if (run == 0) initial_key_scale = scale;
        EXPECT_NEAR(scale, initial_key_scale, initial_key_scale * 1e-4f);
        if (run == 2) {
          EXPECT_NEAR(key_copy.Data<float>()[key.Shape()[3]], 2.f * initial_key_scale, initial_key_scale * 1e-4f);
        }
      }
    }
    EXPECT_TRUE(ep->IsGraphCaptured(0));
  }

#ifndef DISABLE_CONTRIB_OPS
  void CheckAliasedState(StorageBindingOpTester& test,
                         const std::unordered_map<std::string, std::string>& aliases,
                         std::string_view expected_error) {
    test.MarkExecuted();
    auto& model = test.BuildModel();
    ASSERT_STATUS_OK(model.MainGraph().Resolve());
    const auto bytes = model.ToProto().SerializeAsString();
    SessionOptions options;
    ASSERT_STATUS_OK(options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
    InferenceSession session(options, GetEnvironment());
    ConfigOptions config;
    // Submit every dispatch so a failed Run cannot hide an unsubmitted state update.
    ASSERT_STATUS_OK(config.AddConfigEntry(webgpu::options::kMaxNumPendingDispatches, "1"));
    auto provider = CreateEp(config, 256);
    auto* ep = provider.get();
    ASSERT_STATUS_OK(session.RegisterExecutionProvider(std::move(provider)));
    ASSERT_STATUS_OK(session.Load(bytes.data(), static_cast<int>(bytes.size())));
    ASSERT_STATUS_OK(session.Initialize());
    auto allocator = session.GetAllocator(OrtMemoryInfo(WEBGPU_BUFFER, OrtDeviceAllocator, ep->GetDevice()));
    ASSERT_NE(allocator, nullptr);
    auto transfer = ep->GetDataTransfer();
    std::unique_ptr<IOBinding> binding;
    ASSERT_STATUS_OK(session.NewIOBinding(&binding));
    std::unordered_map<std::string, OrtValue> state;
    for (const auto& input : test.GetInputData()) {
      if (!input.def.Exists()) continue;
      const auto& name = input.def.Name();
      auto alias = aliases.find(name);
      if (alias == aliases.end()) {
        ASSERT_STATUS_OK(binding->BindInput(name, input.data));
        continue;
      }
      const auto& cpu = input.data.Get<Tensor>();
      Tensor gpu(cpu.DataType(), cpu.Shape(), allocator);
      ASSERT_STATUS_OK(transfer->CopyTensor(cpu, gpu));
      auto& value = state[alias->second];
      Tensor::InitOrtValue(std::move(gpu), value);
      ASSERT_STATUS_OK(binding->BindInput(name, value));
    }
    ASSERT_EQ(state.size(), aliases.size());
    for (const auto& output : test.GetOutputData()) {
      if (!output.def.Exists()) continue;
      const auto& name = output.def.Name();
      auto it = state.find(name);
      if (it == state.end()) {
        ASSERT_STATUS_OK(binding->BindOutput(name, ep->GetDevice()));
      } else {
        ASSERT_STATUS_OK(binding->BindOutput(name, it->second));
      }
    }
    ASSERT_STATUS_OK(binding->SynchronizeInputs());
    const auto status = session.Run(RunOptions{}, *binding);
    if (expected_error.empty()) {
      ASSERT_STATUS_OK(status);
    } else {
      ASSERT_EQ(status.Code(), common::StatusCode::NOT_IMPLEMENTED) << status.ErrorMessage();
      ASSERT_NE(status.ErrorMessage().find(expected_error), std::string::npos) << status.ErrorMessage();
    }

    // On failure compare with the original inputs, on success with the expected outputs.
    size_t checked = 0;
    for (const auto& expected : expected_error.empty() ? test.GetOutputData() : test.GetInputData()) {
      if (!expected.def.Exists()) continue;
      const auto& name = expected.def.Name();
      if (!expected_error.empty() && !aliases.contains(name)) continue;
      auto it = state.find(expected_error.empty() ? name : aliases.at(name));
      if (it == state.end()) continue;
      SCOPED_TRACE(name);
      const auto& cpu = expected.data.Get<Tensor>();
      Tensor result(cpu.DataType(), cpu.Shape(), std::make_shared<CPUAllocator>());
      ASSERT_STATUS_OK(transfer->CopyTensor(it->second.Get<Tensor>(), result));
      EXPECT_EQ(std::memcmp(cpu.DataRaw(), result.DataRaw(), cpu.SizeInBytes()), 0);
      ++checked;
    }
    EXPECT_EQ(checked, aliases.size());
  }
#endif

  bool HasFP16() const { return device_.HasFeature(wgpu::FeatureName::ShaderF16); }

 private:
  wgpu::Instance instance_;
  wgpu::Device device_;
};

#ifndef DISABLE_CONTRIB_OPS
TEST_F(WebGpuStorageBindingTest, PackedIndexerPreflightPreservesAliasedState) {
  // A segmented key state makes the update pack nine bindings into eight.
  // Selection alone needs nine output bindings. Also exercise a QSA capture
  // whose output consumes all eight bindings while selection still fits.
  for (const std::string_view stage : {"QsaSelect", "CsaSelect", "QsaCapture"}) {
    SCOPED_TRACE(stage);
    const bool csa = stage == "CsaSelect";
    const bool capture = stage == "QsaCapture";
    const int head_size = capture ? 64 : 12;
    const int width = csa ? 2 * head_size : head_size;
    const int capacity = capture ? 1 : 6;
    const int selected = capture ? 1 : 512;
    const std::vector<float> ones(head_size, 1.f), state(capacity * head_size, -7.f), buffer(width, -9.f);
    StorageBindingOpTester test("PackedSparseAttentionIndexer", 1, kMSDomain);
    test.AddAttribute("policy_mode", std::string(csa ? "csa" : "qsa"));
    test.AddAttribute<int64_t>("compress_ratio", 1);
    test.AddAttribute<int64_t>("state_capacity", capacity);
    test.AddAttribute<int64_t>(csa ? "index_topk" : "token_budget", selected);
    test.AddInput<float>("query", {1, head_size}, ones);
    test.AddInput<float>("key", {1, width}, std::vector<float>(width, 2.f));
    test.AddInput<float>("query_norm_weight", {head_size}, ones);
    test.AddInput<float>("key_norm_weight", {head_size}, ones);
    test.AddInput<float>("cos_cache", {2, 2}, {1, 1, 1, 1});
    test.AddInput<float>("sin_cache", {2, 2}, {0, 0, 0, 0});
    test.AddInput<int32_t>("cumulative_sequence_lengths", {2}, {0, 1});
    test.AddInput<int32_t>("past_sequence_lengths", {1}, {0});
    if (csa) {
      test.AddInput<float>("gate", {1, width}, std::vector<float>(width, 0.f));
      test.AddInput<float>("position_bias", {1, width}, std::vector<float>(width, 0.f));
      test.AddInput<float>("head_weights", {1, 1}, {1.f});
      test.AddInput<int64_t>("position_ids", {1}, {0});
    } else {
      test.AddOptionalInputEdge<float>();
      test.AddOptionalInputEdge<float>();
      test.AddOptionalInputEdge<float>();
      test.AddOptionalInputEdge<int64_t>();
    }
    test.AddInput<float>("past_key_state", {1, capacity, head_size}, state);
    test.AddInput<float>("past_kv_buffer", {1, 1, width}, buffer);
    if (csa) {
      test.AddInput<float>("past_gate_buffer", {1, 1, width}, buffer);
    } else {
      test.AddOptionalInputEdge<float>();
    }
    test.AddInput<int32_t>("past_state_lengths", {1, 2}, {0, 0});
    if (capture) {
      test.AddAttribute<int64_t>("state_update_capacity", 8);
      test.AddInput<int32_t>("state_update_capture_count", {1}, {1});
    }
    test.AddOutput<int32_t>("selected_indices", {1, selected}, std::vector<int32_t>(selected, 0));
    test.AddOutput<int32_t>("selected_counts", {1}, {0});
    test.AddOutput<float>("present_key_state", {1, capacity, head_size}, state);
    test.AddOutput<float>("present_kv_buffer", {1, 1, width}, buffer);
    if (csa) {
      test.AddOutput<float>("present_gate_buffer", {1, 1, width}, buffer);
    } else {
      test.AddOptionalOutputEdge<float>();
    }
    test.AddOutput<int32_t>("present_state_lengths", {1, 2}, {0, 0});
    if (capture) {
      test.AddOutput<float>("state_update", {1, 8, head_size}, std::vector<float>(8 * head_size, 0.f));
    }

    std::unordered_map<std::string, std::string> aliases{{"past_key_state", "present_key_state"},
                                                         {"past_kv_buffer", "present_kv_buffer"},
                                                         {"past_state_lengths", "present_state_lengths"}};
    if (csa) aliases.emplace("past_gate_buffer", "present_gate_buffer");
    CheckAliasedState(test, aliases, stage);
  }
}

TEST_F(WebGpuStorageBindingTest, SparsePagedAttentionPreflightPreservesAliasedCaches) {
  if (!HasFP16()) GTEST_SKIP() << "Requires shader-f16";
  // Three bindings per cache leave two for scatter after packing K and V.
  // Main attention still needs at least three for query, metadata and output.
  StorageBindingOpTester test("SparsePagedAttention", 1, kMSDomain);
  test.AddAttribute<int64_t>("num_heads", 1);
  test.AddAttribute<int64_t>("kv_num_heads", 1);
  const std::vector<MLFloat16> cache(3 * 16 * 8, MLFloat16(-7.f));
  test.AddInput<MLFloat16>("query", {1, 8}, std::vector<MLFloat16>(8, MLFloat16(0.f)));
  test.AddInput<MLFloat16>("key", {1, 8}, std::vector<MLFloat16>(8, MLFloat16(2.f)));
  test.AddInput<MLFloat16>("value", {1, 8}, std::vector<MLFloat16>(8, MLFloat16(3.f)));
  test.AddInput<MLFloat16>("key_cache", {3, 16, 1, 8}, cache);
  test.AddInput<MLFloat16>("value_cache", {3, 16, 1, 8}, cache);
  test.AddInput<int32_t>("cumulative_sequence_length", {2}, {0, 1});
  test.AddInput<int32_t>("past_seqlens", {1}, {0});
  test.AddInput<int32_t>("block_table", {1, 1}, {0});
  test.AddInput<int32_t>("slot_mapping", {1}, {0});
  test.AddInput<int32_t>("selected_indices", {1, 1}, {0});
  test.AddInput<int32_t>("selected_counts", {1}, {1});
  test.AddOutput<MLFloat16>("output", {1, 8}, std::vector<MLFloat16>(8, MLFloat16(3.f)));
  test.AddOutput<MLFloat16>("key_cache_out", {3, 16, 1, 8}, cache);
  test.AddOutput<MLFloat16>("value_cache_out", {3, 16, 1, 8}, cache);
  CheckAliasedState(test, {{"key_cache", "key_cache_out"}, {"value_cache", "value_cache_out"}},
                    "SparsePagedAttentionMain");
}

TEST_F(WebGpuStorageBindingTest, AttentionPreflightPreservesAliasedCaches) {
  // All full-size floats occupy one binding each. Only the three int32
  // inputs can share a binding, and only when (max_selected + 2) * 4 fits.
  for (int width : {64, 62}) {
    SCOPED_TRACE(width);
    StorageBindingOpTester test("DynamicSparseAttention", 1, kMSDomain);
    test.AddAttribute<int64_t>("num_heads", 1);
    test.AddAttribute<int64_t>("kv_num_heads", 1);
    test.AddAttribute<int64_t>("local_window_size", 1);
    test.AddAttribute("attention_mode", std::string("local_plus_selected"));
    test.AddAttribute("selected_kv_source", std::string("auxiliary"));
    test.AddAttribute<int64_t>("auxiliary_kv_shared", 0);
    test.AddInput<float>("query", {1, 1, 64}, std::vector<float>(64, 0.f));
    test.AddInput<float>("key", {1, 1, 64}, std::vector<float>(64, 2.f));
    test.AddInput<float>("value", {1, 1, 64}, std::vector<float>(64, 3.f));
    test.AddInput<float>("past_key", {1, 1, 1, 64}, std::vector<float>(64, -7.f));
    test.AddInput<float>("past_value", {1, 1, 1, 64}, std::vector<float>(64, -9.f));
    test.AddInput<float>("auxiliary_key", {1, 1, 1, 64}, std::vector<float>(64, 4.f));
    test.AddInput<float>("auxiliary_value", {1, 1, 1, 64}, std::vector<float>(64, 6.f));
    test.AddInput<int32_t>("selected_indices", {1, width}, std::vector<int32_t>(width, 0));
    test.AddInput<int32_t>("selected_counts", {1}, {1});
    test.AddInput<int32_t>("seqlens_k", {1}, {0});
    test.AddInput<int32_t>("total_sequence_length", {}, {1});
    test.AddOptionalInputEdge<float>();
    test.AddOptionalInputEdge<float>();
    test.AddOptionalInputEdge<int64_t>();
    test.AddOptionalInputEdge<float>();
    test.AddOptionalInputEdge<float>();
    test.AddInput<float>("head_sink", {1}, {0.f});
    test.AddOutput<float>("output", {1, 1, 64}, std::vector<float>(64, 3.f));
    test.AddOutput<float>("present_key", {1, 1, 1, 64}, std::vector<float>(64, 2.f));
    test.AddOutput<float>("present_value", {1, 1, 1, 64}, std::vector<float>(64, 3.f));

    CheckAliasedState(test, {{"past_key", "present_key"}, {"past_value", "present_value"}},
                      width == 64 ? "9 after eligible input packing" : "");
  }
}
#endif

TEST_F(WebGpuStorageBindingTest, EinsumManyInputs) {
  for (int count : {7, 8, 9, 17, 33}) {
    SCOPED_TRACE(count);
    OpTester test("Einsum", 12);
    std::string equation;
    for (int i = 0; i < count; ++i) {
      if (i) equation += ',';
      equation += 'i';
      test.AddInput<float>(("X" + std::to_string(i)).c_str(), {3}, {1.f, 2.f, .5f});
    }
    test.AddAttribute("equation", equation + "->i");
    test.AddOutput<float>("Y", {3}, {1.f, std::ldexp(1.f, count), std::ldexp(1.f, -count)});
    Run(test);
  }
}

TEST_F(WebGpuStorageBindingTest, EinsumPackedCopyTail) {
  if (!HasFP16()) GTEST_SKIP() << "shader-f16 is unavailable";
  // Fourteen inputs plus Y require seven savings. Pack eight inputs in
  // batches of seven and one, with alignment gaps and a nonzero tail offset.
  OpTester test("Einsum", 12);
  test.AddInput<MLFloat16>("X0", {3}, {MLFloat16(1.f), MLFloat16(2.f), MLFloat16(3.f)});
  std::string equation = "i";
  for (int i = 1; i < 14; ++i) {
    equation += ",j";
    test.AddInput<MLFloat16>(("X" + std::to_string(i)).c_str(), {5},
                             std::vector<MLFloat16>(5, MLFloat16(i == 7 ? 2.f : 1.f)));
  }
  test.AddAttribute("equation", equation + "->j");
  test.AddOutput<MLFloat16>("Y", {5}, std::vector<MLFloat16>(5, MLFloat16(12.f)));
  Run(test);
}

TEST_F(WebGpuStorageBindingTest, EinsumOddFP16AndScalarReduction) {
  if (!HasFP16()) GTEST_SKIP() << "shader-f16 is unavailable";
  for (int size : {3, 5}) {
    for (bool reduce : {false, true}) {
      OpTester test("Einsum", 12);
      std::string equation;
      for (int i = 0; i < 9; ++i) {
        if (i) equation += ',';
        equation += 'i';
        test.AddInput<MLFloat16>(("X" + std::to_string(i)).c_str(), {size}, std::vector<MLFloat16>(size, MLFloat16(1.f)));
      }
      test.AddAttribute("equation", equation + (reduce ? "->" : "->i"));
      test.AddOutput<MLFloat16>("Y", reduce ? std::vector<int64_t>{} : std::vector<int64_t>{size},
                                std::vector<MLFloat16>(reduce ? 1 : size, MLFloat16(reduce ? static_cast<float>(size) : 1.f)));
      Run(test);
    }
  }
}

TEST_F(WebGpuStorageBindingTest, SplitManyOutputs) {
  for (int count : {7, 8, 9, 17, 33}) {
    for (int inner : {3, 4}) {
      for (bool include_empty : {false, true}) {
        SCOPED_TRACE(testing::Message() << count << " outputs, inner=" << inner);
        std::vector<int64_t> sizes;
        for (int i = 0; i < count; ++i) sizes.push_back(i % 4 + (include_empty ? 0 : 1));
        const int64_t total = std::accumulate(sizes.begin(), sizes.end(), int64_t{0});
        std::vector<float> input(2 * total * inner);
        std::iota(input.begin(), input.end(), 1.f);
        OpTester test("Split", 13);
        test.AddAttribute<int64_t>("axis", -2);
        test.AddInput<float>("X", {2, total, inner}, input);
        test.AddInput<int64_t>("split", {count}, sizes, true);
        int64_t offset = 0;
        for (int i = 0; i < count; ++i) {
          std::vector<float> expected;
          for (int outer = 0; outer < 2; ++outer) {
            const auto begin = input.begin() + (outer * total + offset) * inner;
            expected.insert(expected.end(), begin, begin + sizes[i] * inner);
          }
          test.AddOutput<float>(("Y" + std::to_string(i)).c_str(), {2, sizes[i], inner}, expected);
          offset += sizes[i];
        }
        Run(test);
      }
    }
  }
}

TEST_F(WebGpuStorageBindingTest, ConcatManyInputsAndEmptyInputs) {
  for (bool empty_prefix : {false, true}) {
    OpTester test("Concat", 13);
    test.AddAttribute<int64_t>("axis", 1);
    std::vector<float> expected;
    for (int outer = 0; outer < 2; ++outer) {
      for (int i = 0; i < 17; ++i) expected.insert(expected.end(), 3, static_cast<float>(i + outer));
    }
    if (empty_prefix) {
      for (int i = 0; i < 9; ++i) test.AddInput<float>(("empty" + std::to_string(i)).c_str(), {2, 0, 3}, {});
    }
    for (int i = 0; i < 17; ++i) {
      const float value = static_cast<float>(i);
      test.AddInput<float>(("X" + std::to_string(i)).c_str(), {2, 1, 3}, {value, value, value, value + 1, value + 1, value + 1});
    }
    test.AddOutput<float>("Y", {2, 17, 3}, expected);
    Run(test);
  }
}

TEST_F(WebGpuStorageBindingTest, VariadicMinMaxManyInputs) {
  for (const char* op : {"Min", "Max"}) {
    OpTester test(op, 13);
    for (int i = 0; i < 17; ++i) test.AddInput<float>(("X" + std::to_string(i)).c_str(), {2}, {static_cast<float>(i), static_cast<float>(-i)});
    test.AddOutput<float>("Y", {2}, std::string_view(op) == "Max" ? std::vector<float>{16, 0} : std::vector<float>{0, -16});
    Run(test);
  }
}

TEST_F(WebGpuStorageBindingTest, GRUAllOptionalInputs) {
  for (int64_t linear : {0, 1}) {
    std::vector<float> state{.25f, -.5f}, output;
    const std::vector<float> x{1, 2, 3, 4};
    for (int t = 0; t < 2; ++t) {
      for (int b = 0; b < 2; ++b) {
        if (t >= 2 - b) {
          output.push_back(0);
          continue;
        }
        const float candidate = std::tanh(x[t * 2 + b] + .25f * state[b] + (linear ? .2f : .3f));
        state[b] = .5f * (state[b] + candidate);
        output.push_back(state[b]);
      }
    }
    OpTester test("GRU", 14);
    test.AddAttribute<int64_t>("hidden_size", 1);
    test.AddAttribute("linear_before_reset", linear);
    test.AddInput<float>("X", {2, 2, 1}, x);
    test.AddInput<float>("W", {1, 3, 1}, {0, 0, 1}, true);
    test.AddInput<float>("R", {1, 3, 1}, {0, 0, .5f}, true);
    test.AddInput<float>("B", {1, 6}, {0, 0, .1f, 0, 0, .2f}, true);
    test.AddInput<int32_t>("sequence_lens", {2}, {2, 1});
    test.AddInput<float>("initial_h", {1, 2, 1}, {.25f, -.5f});
    test.AddOutput<float>("Y", {2, 1, 2, 1}, output);
    test.AddOutput<float>("Y_h", {1, 2, 1}, state);
    Run(test);
  }
}

TEST_F(WebGpuStorageBindingTest, LSTMAllOptionalInputs) {
  OpTester test("LSTM", 14);
  test.AddAttribute<int64_t>("hidden_size", 1);
  test.AddInput<float>("X", {2, 2, 1}, {1, 2, 3, 4});
  test.AddInput<float>("W", {1, 4, 1}, std::vector<float>(4, 0), true);
  test.AddInput<float>("R", {1, 4, 1}, std::vector<float>(4, 0), true);
  test.AddInput<float>("B", {1, 8}, std::vector<float>(8, 0), true);
  test.AddInput<int32_t>("sequence_lens", {2}, {2, 1});
  test.AddInput<float>("initial_h", {1, 2, 1}, {0, 0});
  test.AddInput<float>("initial_c", {1, 2, 1}, {2, 4});
  test.AddInput<float>("P", {1, 3}, {0, 0, 0}, true);
  test.AddOutput<float>("Y", {2, 1, 2, 1}, {.5f * std::tanh(1.f), .5f * std::tanh(2.f), .5f * std::tanh(.5f), 0});
  test.AddOutput<float>("Y_h", {1, 2, 1}, {.5f * std::tanh(.5f), .5f * std::tanh(2.f)});
  test.AddOutput<float>("Y_c", {1, 2, 1}, {.5f, 2});
  Run(test);
}

TEST_F(WebGpuStorageBindingTest, StepwiseRecurrentStates) {
  // The full f32 projection exceeds one 256-byte segment. Each individual
  // state, input and output fits, forcing the stepwise kernels.
  constexpr int steps = 24;
  for (bool lstm : {false, true}) {
    const int gates = lstm ? 4 : 3;
    OpTester test(lstm ? "LSTM" : "GRU", 14);
    test.AddAttribute<int64_t>("hidden_size", 1);
    test.AddInput<float>("X", {steps, 1, 1}, std::vector<float>(steps, 1.f));
    test.AddInput<float>("W", {1, gates, 1}, std::vector<float>(gates, 0.f));
    test.AddInput<float>("R", {1, gates, 1}, std::vector<float>(gates, 0.f));
    test.AddInput<float>("B", {1, gates * 2}, std::vector<float>(gates * 2, 0.f));
    test.AddInput<int32_t>("sequence_lens", {1}, {steps});
    test.AddInput<float>("initial_h", {1, 1, 1}, {1.f});
    if (lstm) {
      test.AddInput<float>("initial_c", {1, 1, 1}, {1.f});
      test.AddInput<float>("P", {1, 3}, {0.f, 0.f, 0.f});
    }
    std::vector<float> expected;
    float state = 1.f;
    for (int i = 0; i < steps; ++i) {
      state *= 0.5f;
      expected.push_back(lstm ? 0.5f * std::tanh(state) : state);
    }
    test.AddOutput<float>("Y", {steps, 1, 1, 1}, expected);
    test.AddOutput<float>("Y_h", {1, 1, 1}, {expected.back()});
    if (lstm) test.AddOutput<float>("Y_c", {1, 1, 1}, {state});
    Run(test, {}, 256);
  }
}

TEST_F(WebGpuStorageBindingTest, StepwiseLstmWithSegmentedSequence) {
  // X and Y each need two segments. Neither 16-byte weight fits beside a
  // 244-byte state, so packing W and R still leaves nine bindings with Y.
  constexpr int steps = 2;
  constexpr int batch_size = 61;
  OpTester test("LSTM", 14);
  test.AddAttribute<int64_t>("hidden_size", 1);
  test.AddInput<float>("X", {steps, batch_size, 1}, std::vector<float>(steps * batch_size, 1.f));
  test.AddInput<float>("W", {1, 4, 1}, {0, 0, 0, 1});
  test.AddInput<float>("R", {1, 4, 1}, {0, 0, 0, 0});
  std::vector<float> expected;
  float cell = 0.f;
  for (int t = 0; t < steps; ++t) {
    cell = .5f * (cell + std::tanh(1.f));
    expected.insert(expected.end(), batch_size, .5f * std::tanh(cell));
  }
  test.AddOutput<float>("Y", {steps, 1, batch_size, 1}, expected);
  Run(test, {}, 256);
}

TEST_F(WebGpuStorageBindingTest, EinsumNumberedSegments) {
  // With i=13 the seven vectors pack into two buffers. With i=3 the
  // second segment of input1 must not collide with the separate input11.
  for (bool segmented : {false, true}) {
    const int rows = segmented ? 3 : 13;
    const int cols = segmented ? 22 : 2;
    OpTester test("Einsum", 12);
    std::string equation;
    for (int i = 0; i < 12; ++i) {
      if (i) equation += ',';
      const bool matrix = segmented ? i == 1 : i == 0 || i >= 8;
      equation += matrix ? "ij" : "i";
      std::vector<int64_t> shape{rows};
      if (matrix) shape.push_back(cols);
      std::vector<float> values(matrix ? rows * cols : rows, i == 11 ? 3.f : 1.f);
      if (matrix && segmented) values[64] = 5.f;
      test.AddInput<float>(("X" + std::to_string(i)).c_str(), shape, values);
    }
    test.AddAttribute("equation", equation + "->ij");
    std::vector<float> expected(rows * cols, 3.f);
    if (segmented) expected[64] = 15.f;
    test.AddOutput<float>("Y", {rows, cols}, expected);
    Run(test, {}, 256);
  }
}

TEST_F(WebGpuStorageBindingTest, EinsumMixedInputSizes) {
  // At 16 rows both vectors and one matrix share a binding. At 20 rows
  // packing vectors together leaves one or two bindings over budget.
  for (const auto& [rows, vector_count] : {std::pair{16, 2}, std::pair{20, 2}, std::pair{20, 6}}) {
    SCOPED_TRACE(rows);
    SCOPED_TRACE(vector_count);
    OpTester test("Einsum", 12);
    std::string equation;
    float product = 1.f;
    for (int i = 0; i < vector_count; ++i) {
      equation += "i,";
      const float factor = static_cast<float>(i + 2);
      product *= factor;
      test.AddInput<float>(("X" + std::to_string(i)).c_str(), {rows}, std::vector<float>(rows, factor));
    }
    test.AddAttribute("equation", equation + "ij,ij,ij,ij,ij,ij,ij->i");
    std::vector<float> expected(rows, 2.f * product);
    for (int i = 0; i < 7; ++i) {
      std::vector<float> matrix(rows * 2, 1.f);
      matrix[2 * i + 1] = static_cast<float>(i + 2);
      expected[i] = product * (1.f + matrix[2 * i + 1]);
      test.AddInput<float>(("M" + std::to_string(i)).c_str(), {rows, 2}, matrix);
    }
    test.AddOutput<float>("Y", {rows}, expected);
    Run(test, {}, 256);
  }
}

TEST_F(WebGpuStorageBindingTest, EinsumDescendingAndSegmentedPacking) {
  // Five 80+160 byte pairs leave nine bindings. The last vector fits
  // alongside the 320-byte matrix without adding a third segment.
  OpTester test("Einsum", 12);
  test.AddAttribute("equation", std::string("i,i,i,i,i,i,ij,ij,ij,ij,ij,ik->i"));
  for (int i = 0; i < 6; ++i) {
    test.AddInput<float>(("V" + std::to_string(i)).c_str(), {20}, std::vector<float>(20, 1.f));
  }
  for (int i = 0; i < 5; ++i) {
    test.AddInput<float>(("M" + std::to_string(i)).c_str(), {20, 2}, std::vector<float>(40, 1.f));
  }
  std::vector<float> matrix(80, 1.f);
  matrix[44] = 3.f;  // First element of the second packed segment.
  matrix[64] = 5.f;  // First element of the second source segment.
  test.AddInput<float>("K", {20, 4}, matrix);
  std::vector<float> expected(20, 8.f);
  expected[11] = 12.f;
  expected[16] = 16.f;
  test.AddOutput<float>("Y", {20}, expected);
  Run(test, {}, 256);
}

TEST_F(WebGpuStorageBindingTest, EinsumMixedSegmentPair) {
  // Four 192-byte vectors and two 288-byte vectors need eight bindings
  // before the output. A 192+288 pair fits in two segments instead of three.
  OpTester test("Einsum", 12);
  test.AddAttribute("equation", std::string("ij,ij,ij,ij,ik,ik->i"));
  for (int i = 0; i < 6; ++i) {
    const int cols = i < 4 ? 2 : 3;
    std::vector<float> values(24 * cols, 1.f);
    if (i == 4) values[16] = 4.f;  // First element in the second packed segment.
    test.AddInput<float>(("X" + std::to_string(i)).c_str(), {24, cols}, values);
  }
  std::vector<float> expected(24, 6.f);
  expected[5] = 12.f;
  test.AddOutput<float>("Y", {24}, expected);
  Run(test, {}, 256);
}

TEST_F(WebGpuStorageBindingTest, EinsumMultiplePackedBuffers) {
  // 33 inputs of 12 bytes cannot share a single 256-byte binding.
  // Give each group a distinct non-unit factor to check both backing buffers.
  OpTester test("Einsum", 12);
  std::string equation;
  for (int i = 0; i < 33; ++i) {
    if (i) equation += ',';
    equation += 'i';
    std::vector<float> values{1.f, 1.f, 1.f};
    if (i == 0) values = {7.f, 11.f, 13.f};
    if (i == 20) values = {3.f, 2.f, 1.f};  // Last view in the first buffer.
    if (i == 21) values = {2.f, 3.f, 5.f};  // First view in the second buffer.
    test.AddInput<float>(("X" + std::to_string(i)).c_str(), {3}, values);
  }
  test.AddAttribute("equation", equation + "->i");
  test.AddOutput<float>("Y", {3}, {42.f, 66.f, 65.f});
  Run(test, {}, 256);
}

TEST_F(WebGpuStorageBindingTest, ConcatAndSplitCountStorageSegments) {
  std::vector<float> values(320);
  std::iota(values.begin(), values.end(), 1.f);
  for (bool split : {false, true}) {
    OpTester test(split ? "Split" : "Concat", 13);
    test.AddAttribute<int64_t>("axis", 0);
    if (split) {
      test.AddInput<float>("X", {320}, values);
      test.AddInput<int64_t>("split", {4}, {80, 80, 80, 80}, true);
      for (int i = 0; i < 4; ++i) {
        test.AddOutput<float>(("Y" + std::to_string(i)).c_str(), {80},
                              std::vector<float>(values.begin() + i * 80, values.begin() + (i + 1) * 80));
      }
    } else {
      for (int i = 0; i < 4; ++i) {
        test.AddInput<float>(("X" + std::to_string(i)).c_str(), {80},
                             std::vector<float>(values.begin() + i * 80, values.begin() + (i + 1) * 80));
      }
      test.AddOutput<float>("Y", {320}, values);
    }
    Run(test, {}, 256);
  }
}

#ifndef DISABLE_CONTRIB_OPS
TEST_F(WebGpuStorageBindingTest, QsaCaptureWithPackedKey) {
  // At capacity 8, state_update spans six bindings. The packed key view
  // needs its own offset alongside the operator's key_offset within a row.
  for (int capacity : {1, 8}) {
    SCOPED_TRACE(capacity);
    OpTester test("PackedSparseAttentionIndexer", 1, kMSDomain);
    test.AddAttribute("policy_mode", std::string("qsa"));
    test.AddAttribute<int64_t>("compress_ratio", 1);
    test.AddAttribute<int64_t>("state_capacity", 1);
    test.AddAttribute<int64_t>("token_budget", 1);
    test.AddAttribute<int64_t>("state_update_capacity", capacity);
    const std::vector<float> ones(12, 1.f), zeros(48, 0.f);
    test.AddInput<float>("query", {1, 12}, ones);
    test.AddInput<float>("key", {1, 12}, std::vector<float>(12, 2.f));
    test.AddInput<float>("query_norm_weight", {12}, ones);
    test.AddInput<float>("key_norm_weight", {12}, ones);
    test.AddInput<float>("cos_cache", {2, 2}, {1, 1, 1, 1});
    test.AddInput<float>("sin_cache", {2, 2}, {0, 0, 0, 0});
    test.AddInput<int32_t>("cumulative_sequence_lengths", {5}, {0, 1, 1, 1, 1});
    test.AddInput<int32_t>("past_sequence_lengths", {4}, {0, 0, 0, 0});
    test.AddOptionalInputEdge<float>();    // gate
    test.AddOptionalInputEdge<float>();    // position_bias
    test.AddOptionalInputEdge<float>();    // head_weights
    test.AddOptionalInputEdge<int64_t>();  // position_ids
    test.AddInput<float>("past_key_state", {4, 1, 12}, zeros);
    test.AddInput<float>("past_kv_buffer", {4, 1, 12}, zeros);
    test.AddOptionalInputEdge<float>();  // past_gate_buffer
    test.AddInput<int32_t>("past_state_lengths", {4, 2}, std::vector<int32_t>(8, 0));
    test.AddInput<int32_t>("state_update_capture_count", {4}, {1, 0, 0, 0});
    test.AddInput<int32_t>("state_update_active", {1}, {1});
    test.AddOutput<int32_t>("selected_indices", {1, 1}, {0});
    test.AddOutput<int32_t>("selected_counts", {1}, {1});
    auto expected_state = zeros;
    std::fill_n(expected_state.begin(), 12, 1.f);
    test.AddOutput<float>("present_key_state", {4, 1, 12}, expected_state, false, 0.f, 1e-4f);
    test.AddOutput<float>("present_kv_buffer", {4, 1, 12}, zeros);
    test.AddOptionalOutputEdge<float>();
    test.AddOutput<int32_t>("present_state_lengths", {4, 2}, {1, 0, 0, 0, 0, 0, 0, 0});
    std::vector<float> expected_update(48 * capacity, 0.f);
    std::fill_n(expected_update.begin(), 12, 1.f);
    test.AddOutput<float>("state_update", {4, capacity, 12}, expected_update, false, 0.f, 1e-4f);
    Run(test, {}, 256);
  }
}

TEST_F(WebGpuStorageBindingTest, NGramHashMappingWithSignedInputIndex) {
  // A second multiplier segment forces input_ids and eos_token_id to share a binding.
  for (int count : {3, 65}) {
    SCOPED_TRACE(count);
    OpTester test("NGramHashMapping", 1, kMSDomain);
    test.AddAttribute<int64_t>("max_ngram_size", 3);
    test.AddAttribute<int64_t>("n_head_per_ngram", 2);
    test.AddAttribute<int64_t>("pad_id", 0);
    test.AddAttribute<int64_t>("reset_on_eos", 1);
    test.AddInput<int32_t>("input_ids", {1, 1}, {6});
    std::vector<int32_t> multipliers{11, 13, 17};
    multipliers.insert(multipliers.end(), count - 3, 19);
    test.AddInput<int32_t>("multipliers", {count}, multipliers);
    test.AddInput<int32_t>("vocab_sizes", {4}, {101, 103, 107, 109});
    test.AddInput<int32_t>("past_ids", {1, 2}, {4, 5});
    test.AddInput<int32_t>("head_offsets", {4}, {0, 0, 0, 0});
    test.AddInput<int32_t>("eos_token_id", {}, {9});
    test.AddInput<int32_t>("segment_ids", {1, 1}, {1});
    test.AddOutput<int32_t>("hash_ids", {1, 1, 4}, {3, 3, 71, 71});
    test.AddOutput<int32_t>("present_ids", {1, 2}, {5, 6});
    Run(test, {}, 256);
  }
}

TEST_F(WebGpuStorageBindingTest, VarlenNGramWithBothHistoryOutputs) {
  OpTester test("VarlenNGramHashMapping", 1, kMSDomain);
  test.AddAttribute<int64_t>("max_ngram_size", 3);
  test.AddAttribute<int64_t>("n_head_per_ngram", 2);
  test.AddAttribute<int64_t>("pad_id", 0);
  test.AddAttribute<int64_t>("reset_on_eos", 1);
  test.AddInput<int32_t>("input_ids", {1}, {6});
  test.AddInput<int32_t>("multipliers", {3}, {11, 13, 17});
  test.AddInput<int32_t>("vocab_sizes", {4}, {101, 103, 107, 109});
  test.AddInput<int32_t>("cumulative_sequence_length", {2}, {0, 1});
  test.AddInput<int32_t>("past_ids", {1, 2}, {4, 5});
  test.AddOptionalInputEdge<int32_t>();
  test.AddInput<int32_t>("eos_token_id", {}, {9});
  test.AddInput<int32_t>("segment_ids", {1}, {1});
  test.AddInput<int32_t>("past_segment_ids", {1, 2}, {0, 0});
  // Segment change resets both earlier tokens to EOS for hashing.
  test.AddOutput<int32_t>("hash_ids", {1, 4}, {55, 55, 67, 65});
  test.AddOutput<int32_t>("present_ids", {1, 2}, {5, 6});
  test.AddOutput<int32_t>("present_segment_ids", {1, 2}, {0, 1});
  Run(test);
}

TEST_F(WebGpuStorageBindingTest, MatMulNBitsQkvPacksScales) {
  OpTester test("MatMulNBitsQkv", 1, kMSDomain);
  test.AddAttribute<int64_t>("K", 32);
  test.AddAttribute<int64_t>("Nq", 4);
  test.AddAttribute<int64_t>("Nkv", 2);
  test.AddAttribute<int64_t>("bits", 4);
  test.AddAttribute<int64_t>("block_size", 32);
  test.AddAttribute<int64_t>("accuracy_level", 0);
  test.AddAttribute<float>("epsilon", 1e-6f);
  test.AddInput<float>("A", {1, 32}, std::vector<float>(32, 1.f));
  test.AddOptionalInputEdge<float>();
  test.AddInput<float>("norm_scale", {32}, std::vector<float>(32, 1.f), true);
  for (int i = 0; i < 3; ++i) {
    const int n = i == 0 ? 4 : 2;
    test.AddInput<uint8_t>(("B" + std::to_string(i)).c_str(), {n, 1, 16}, std::vector<uint8_t>(n * 16, 0x99), true);
    test.AddInput<float>(("scales" + std::to_string(i)).c_str(), {n, 1}, std::vector<float>(n, static_cast<float>(i + 1)), true);
    test.AddOptionalInputEdge<float>();
    test.AddOutput<float>(("Y" + std::to_string(i)).c_str(), {1, n},
                          std::vector<float>(n, 32.f * static_cast<float>(i + 1) / std::sqrt(1.f + 1e-6f)));
  }
  Run(test);
}

TEST_F(WebGpuStorageBindingTest, VarlenCausalConvAllOptionalInputs) {
  OpTester test("VarlenCausalConvWithState", 1, kMSDomain);
  test.AddAttribute<int64_t>("state_update_capacity", 2);
  test.AddAttribute("activation", "none");
  test.AddInput<float>("input", {3, 2}, {2, 4, 6, 8, 10, 12});
  test.AddInput<float>("weight", {2, 1, 3}, {1, 2, 3, 2, 1, .5f}, true);
  test.AddInput<int32_t>("cu_seqlens", {3}, {0, 2, 3});
  test.AddInput<float>("bias", {2}, {.3f, -.2f}, true);
  test.AddInput<float>("initial_state", {2, 2, 2}, {1, 2, 3, 4, 5, 6, 7, 8}, true);
  test.AddInput<int32_t>("capture_count", {2}, {1, 1});
  test.AddOutput<float>("output", {3, 2}, {11.3f, 11.8f, 24.3f, 15.8f, 47.3f, 27.8f});
  test.AddOutput<float>("final_state", {2, 2, 2}, {2, 6, 4, 8, 6, 10, 8, 12});
  test.AddOutput<float>("state_update", {2, 2, 2}, {2, 4, 0, 0, 10, 12, 0, 0});
  Run(test);
}

TEST_F(WebGpuStorageBindingTest, GQAFusedQKNormRotary) {
  constexpr int head_size = 16;
  OpTester test("GroupQueryAttention", 1, kMSDomain);
  test.AddAttribute<int64_t>("num_heads", 2);
  test.AddAttribute<int64_t>("kv_num_heads", 1);
  test.AddAttribute<int64_t>("do_rotary", 1);
  test.AddAttribute<float>("qk_norm_epsilon", 1e-5f);
  test.AddInput<float>("query", {1, 1, 2 * head_size}, std::vector<float>(2 * head_size, 1.f));
  test.AddInput<float>("key", {1, 1, head_size}, std::vector<float>(head_size, 1.f));
  test.AddInput<float>("value", {1, 1, head_size}, std::vector<float>(head_size, 2.f));
  test.AddInput<float>("past_key", {1, 1, 4, head_size}, std::vector<float>(4 * head_size, 1.f));
  test.AddInput<float>("past_value", {1, 1, 4, head_size}, std::vector<float>(4 * head_size, 2.f));
  test.AddInput<int32_t>("seqlens_k", {1}, {4});
  test.AddInput<int32_t>("total_sequence_length", {1}, {5}, true);
  test.AddInput<float>("cos_cache", {8, head_size / 2}, std::vector<float>(4 * head_size, 1.f));
  test.AddInput<float>("sin_cache", {8, head_size / 2}, std::vector<float>(4 * head_size, 0.f));
  test.AddInput<int64_t>("position_ids", {1, 1}, {4});
  for (int i = 0; i < 4; ++i) test.AddOptionalInputEdge<float>();
  test.AddInput<float>("q_norm_weight", {head_size}, std::vector<float>(head_size, 1.f));
  test.AddInput<float>("k_norm_weight", {head_size}, std::vector<float>(head_size, 1.f));
  test.AddOutput<float>("output", {1, 1, 2 * head_size}, std::vector<float>(2 * head_size, 2.f));
  std::vector<float> expected_key(4 * head_size, 1.f);
  expected_key.insert(expected_key.end(), head_size, 1.f / std::sqrt(1.f + 1e-5f));
  test.AddOutput<float>("present_key", {1, 1, 5, head_size}, expected_key);
  test.AddOutput<float>("present_value", {1, 1, 5, head_size}, std::vector<float>(5 * head_size, 2.f));
  Run(test);
}

TEST_F(WebGpuStorageBindingTest, GQAPackedRotaryIndirectDispatch) {
  constexpr int head_size = 16;
  for (int bits : {0, 4, 8}) {
    SCOPED_TRACE(bits);
    const int cache_head_size = bits == 0 ? head_size : 1 + head_size * bits / 32;
    StorageBindingOpTester test("GroupQueryAttention", 1, kMSDomain);
    if (bits != 0) test.AddShapeToTensorData(false);
    test.AddAttribute<int64_t>("num_heads", 2);
    test.AddAttribute<int64_t>("kv_num_heads", 1);
    test.AddAttribute<int64_t>("do_rotary", 1);
    std::vector<float> qkv(3 * head_size, 1.f);
    qkv.insert(qkv.end(), head_size, 0.f);
    qkv[3 * head_size] = 2.f;
    test.AddInput<float>("query", {1, 1, 4 * head_size}, qkv);
    test.AddOptionalInputEdge<float>();
    test.AddOptionalInputEdge<float>();
    test.AddInput<float>("past_key", {1, 1, 8, cache_head_size}, std::vector<float>(8 * cache_head_size, 0.f));
    test.AddInput<float>("past_value", {1, 1, 8, cache_head_size}, std::vector<float>(8 * cache_head_size, 0.f));
    test.AddInput<int32_t>("seqlens_k", {1}, {0});
    test.AddInput<int32_t>("total_sequence_length", {1}, {1});
    test.AddInput<float>("cos_cache", {8, head_size / 2}, std::vector<float>(4 * head_size, 1.f));
    test.AddInput<float>("sin_cache", {8, head_size / 2}, std::vector<float>(4 * head_size, 0.f));
    test.AddOptionalInputEdge<int64_t>();
    test.AddOptionalInputEdge<float>();
    test.AddOptionalInputEdge<float>();
    std::vector<float> expected_output(2 * head_size, 0.f);
    expected_output[0] = expected_output[head_size] = 2.f;
    test.AddOutput<float>("output", {1, 1, 2 * head_size}, expected_output);
    std::vector<float> expected_key(8 * cache_head_size, 0.f), expected_value(8 * cache_head_size, 0.f);
    std::fill_n(expected_key.begin(), head_size, 1.f);
    expected_value[0] = 2.f;
    test.AddOutput<float>("present_key", {1, 1, 8, cache_head_size}, expected_key);
    test.AddOutput<float>("present_value", {1, 1, 8, cache_head_size}, expected_value);
    ConfigOptions options;
    ASSERT_STATUS_OK(options.AddConfigEntry(webgpu::options::kEnableGraphCapture, "1"));
    if (bits != 0) {
      ASSERT_STATUS_OK(options.AddConfigEntry(webgpu::options::kKvCacheQuantizationBits, std::to_string(bits).c_str()));
    }
    RunCapturedPackedGqa(test, options, bits);
  }
}

#endif

}  // namespace
}  // namespace onnxruntime::test

#endif  // !defined(__wasm__)
