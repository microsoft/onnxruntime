// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "core/common/inlined_containers_fwd.h"
#include "core/framework/data_types_internal.h"
#include "core/framework/to_tensor_proto_element_type.h"

#include "test/util/include/default_providers.h"

#include "core/session/lora_adapters.h"
#include "lora/adapter_format_version.h"
#include "lora/adapter_format_utils.h"
#if defined(USE_WEBGPU) && !defined(ORT_MINIMAL_BUILD) && !defined(ORT_DISABLE_LORA_INPUT_CACHE)
#include "core/session/inference_session.h"
#include "core/session/onnxruntime_cxx_api.h"
#include "core/session/onnxruntime_run_options_config_keys.h"
#include "core/session/onnxruntime_session_options_config_keys.h"
#include "test/test_environment.h"
#if !defined(ORT_USE_EP_API_ADAPTERS) && !defined(__wasm__)
#include "core/common/logging/sinks/clog_sink.h"
#include "core/framework/data_transfer.h"
#include "core/providers/webgpu/webgpu_context.h"
#include "core/providers/webgpu/webgpu_execution_provider.h"
#include "core/session/allocator_adapters.h"
#endif

#include <future>
#endif
#if defined(ORT_UNIT_TEST_HAS_WEBGPU_PLUGIN_EP) && !defined(ORT_MINIMAL_BUILD) && !defined(ORT_DISABLE_LORA_INPUT_CACHE)
#include "core/session/onnxruntime_cxx_api.h"
#include "core/session/onnxruntime_ep_device_ep_metadata_keys.h"
#include "core/session/onnxruntime_session_options_config_keys.h"
#include "test/providers/webgpu/plugin/webgpu_plugin_test_utils.h"
#if !defined(USE_EXTERNAL_DAWN) && !defined(BUILD_DAWN_SHARED_LIBRARY)
#if defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wstrict-aliasing"
#endif
#include "dawn/dawn_proc.h"
#include "dawn/native/DawnNative.h"
#if defined(__GNUC__)
#pragma GCC diagnostic pop
#endif
#endif
#endif
#if !defined(ORT_MINIMAL_BUILD) && defined(USE_CUDA) && defined(ORT_UNIT_TEST_HAS_CUDA_PLUGIN_EP) && \
    defined(ORT_UNIT_TEST_ENABLE_DYNAMIC_PLUGIN_EP_USAGE)
#include "test/unittest_util/test_dynamic_plugin_ep.h"
#endif
#if (defined(ORT_UNIT_TEST_HAS_WEBGPU_PLUGIN_EP) && !defined(ORT_MINIMAL_BUILD) && \
     !defined(ORT_DISABLE_LORA_INPUT_CACHE)) ||                                    \
    (!defined(ORT_MINIMAL_BUILD) && defined(USE_CUDA) &&                           \
     defined(ORT_UNIT_TEST_HAS_CUDA_PLUGIN_EP) &&                                  \
     defined(ORT_UNIT_TEST_ENABLE_DYNAMIC_PLUGIN_EP_USAGE))
extern std::unique_ptr<Ort::Env> ort_env;
#endif

#include "gtest/gtest.h"
#include <algorithm>
#include <array>
#include <cmath>

#include "test/util/include/asserts.h"

namespace onnxruntime {
namespace test {

namespace {

constexpr const int kAdapterVersion = 1;
constexpr const int kModelVersion = 1;

template <class T>
struct ReadAndValidateData {
  void operator()(const Tensor& parameter) const {
    auto data = parameter.DataAsSpan<T>();
    for (size_t i = static_cast<size_t>(data[0]), size = data.size(); i < size; ++i) {
      ASSERT_EQ(static_cast<T>(i), data[i]);
    }
  }
};

template <>
struct ReadAndValidateData<float> {
  void operator()(const Tensor& parameter) const {
    auto data = parameter.DataAsSpan<float>();
    for (size_t i = static_cast<size_t>(data[0]), size = data.size(); i < size; ++i) {
      ASSERT_FALSE(std::isnan(data[i]));
      ASSERT_TRUE(std::isfinite(data[i]));
      ASSERT_EQ(static_cast<float>(i), data[i]);
    }
  }
};

template <>
struct ReadAndValidateData<double> {
  void operator()(const Tensor& parameter) const {
    auto data = parameter.DataAsSpan<double>();
    for (size_t i = static_cast<size_t>(data[0]), size = data.size(); i < size; ++i) {
      ASSERT_FALSE(std::isnan(data[i]));
      ASSERT_TRUE(std::isfinite(data[i]));
      ASSERT_EQ(static_cast<double>(i), data[i]);
    }
  }
};

template <>
struct ReadAndValidateData<BFloat16> {
  void operator()(const Tensor& parameter) const {
    auto data = parameter.DataAsSpan<BFloat16>();
    for (size_t i = static_cast<size_t>(data[0].ToFloat()), size = data.size(); i < size; ++i) {
      ASSERT_FALSE(data[i].IsNaN());
      ASSERT_FALSE(data[i].IsInfinity());
      ASSERT_EQ(static_cast<float>(i), data[i].ToFloat());
    }
  }
};

template <>
struct ReadAndValidateData<MLFloat16> {
  void operator()(const Tensor& parameter) const {
    auto data = parameter.DataAsSpan<MLFloat16>();
    for (size_t i = static_cast<size_t>(data[0].ToFloat()), size = data.size(); i < size; ++i) {
      ASSERT_FALSE(data[i].IsNaN());
      ASSERT_FALSE(data[i].IsInfinity());
      ASSERT_EQ(static_cast<float>(i), data[i].ToFloat());
    }
  }
};

auto verify_load = [](const lora::LoraAdapter& adapter) {
  ASSERT_EQ(kAdapterVersion, adapter.AdapterVersion());
  ASSERT_EQ(kModelVersion, adapter.ModelVersion());

  const auto param_num = adapter.GetParamNum();
  ASSERT_EQ(param_num, 2U);

  InlinedVector<const char*> names;
  InlinedVector<const OrtValue*> ort_values;
  names.reserve(param_num);
  ort_values.reserve(param_num);

  adapter.OutputAdapterParameters(std::back_inserter(names), std::back_inserter(ort_values));
  ASSERT_EQ(param_num, names.size());
  ASSERT_EQ(param_num, ort_values.size());

  for (size_t i = 0; i < param_num; ++i) {
    const auto& name = names[i];
    const auto* ort_value = ort_values[i];
    ASSERT_TRUE(name != nullptr);
    ASSERT_TRUE(ort_value->IsTensor());

    const auto& tensor = ort_value->Get<Tensor>();
    ASSERT_NE(tensor.GetElementType(), ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED);

    const auto shape = tensor.Shape().GetDims();
    ASSERT_EQ(2U, shape.size());
    ASSERT_EQ(8, shape[0]);
    ASSERT_EQ(4, shape[1]);

    // Read all the elements to make sure they are accessible
    // only on CPU
    const auto& mem_info = tensor.Location();
    if (mem_info.device.Type() == OrtDevice::CPU) {
      utils::MLTypeCallDispatcher<float, double, int8_t, uint8_t,
                                  int16_t, uint16_t, int32_t, uint32_t,
                                  int64_t, uint64_t,
                                  BFloat16, MLFloat16>
          disp(tensor.GetElementType());
      disp.Invoke<ReadAndValidateData>(tensor);
    }
  }
};

constexpr const std::array<int64_t, 2> param_shape = {8, 4};

template <class T>
struct CreateParam {
  InlinedVector<T> operator()() const {
    InlinedVector<T> param(32);
    std::iota(param.begin(), param.end(), T{0});
    return param;
  }
};

template <class T>
struct GenerateTestParameters {
  std::vector<uint8_t> operator()() const {
    constexpr const auto data_type = utils::ToTensorProtoElementType<T>();

    InlinedVector<T> param_1(32);
    InlinedVector<T> param_2(32);
    if constexpr (std::is_same<T, MLFloat16>::value || std::is_same<T, BFloat16>::value) {
      for (float f = 0.f; f < 32; ++f) {
        param_1[static_cast<size_t>(f)] = static_cast<T>(f);
        param_2[static_cast<size_t>(f)] = static_cast<T>(f + 32);
      }
    } else {
      std::iota(param_1.begin(), param_1.end(), T{0});
      std::iota(param_2.begin(), param_2.end(), T{32});
    }

    adapters::utils::AdapterFormatBuilder adapter_builder;
    adapter_builder.AddParameter("param_1", static_cast<adapters::TensorDataType>(data_type),
                                 param_shape, ReinterpretAsSpan<const uint8_t>(gsl::make_span(param_1)));
    adapter_builder.AddParameter("param_2", static_cast<adapters::TensorDataType>(data_type),
                                 param_shape, ReinterpretAsSpan<const uint8_t>(gsl::make_span(param_2)));

    return adapter_builder.Finish(kAdapterVersion, kModelVersion);
  }
};

template <class T>
struct TestDataType {
  void operator()() const {
    const auto test_params = GenerateTestParameters<T>()();
    lora::LoraAdapter lora_adapter;
    lora_adapter.Load(std::move(test_params));
    verify_load(lora_adapter);
  }
};
}  // namespace

TEST(LoraAdapterTest, Load) {
  // Test different data types
  const auto data_types = gsl::make_span(adapters::EnumValuesTensorDataType());
  for (size_t i = 1, size = data_types.size(); i < size; ++i) {
    const auto dt = data_types[i];

    using namespace adapters;
    if (dt == TensorDataType::STRING ||
        dt == TensorDataType::BOOL ||
        dt == TensorDataType::COMPLEX64 ||
        dt == TensorDataType::COMPLEX128 ||
        static_cast<int>(dt) >= static_cast<int>(TensorDataType::BFLOAT16))
      continue;

    onnxruntime::utils::MLTypeCallDispatcher<float, double, int8_t, uint8_t,
                                             int16_t, uint16_t, int32_t, uint32_t,
                                             int64_t, uint64_t,
                                             BFloat16, MLFloat16>
        disp(static_cast<int32_t>(data_types[i]));
    disp.Invoke<TestDataType>();
  }
}

#if !defined(ORT_DISABLE_LORA_INPUT_CACHE)
TEST(LoraAdapterTest, CacheTokenChangesOnReload) {
  lora::LoraAdapter adapter;
  const auto unloaded_token = adapter.CacheToken();
  adapter.Load(GenerateTestParameters<float>()());
  EXPECT_NE(unloaded_token, adapter.CacheToken());

  std::weak_ptr<const int> previous_token = adapter.CacheToken();
  adapter.Load(GenerateTestParameters<float>()());
  EXPECT_TRUE(previous_token.expired());
  EXPECT_NE(unloaded_token, adapter.CacheToken());
}
#endif  // !defined(ORT_DISABLE_LORA_INPUT_CACHE)

#if defined(USE_WEBGPU) && !defined(ORT_MINIMAL_BUILD) && !defined(ORT_DISABLE_LORA_INPUT_CACHE)
namespace {
constexpr auto kWebGpuLoraModel = ORT_TSTR("testdata/lora/two_params_lora_model.onnx");

std::vector<uint8_t> BuildWebGpuLoraTestAdapter(const std::array<float, 4>& a_values) {
  constexpr std::array<int64_t, 2> a_shape{4, 1}, b_shape{1, 4};
  constexpr std::array<float, 4> b_values{7, 8, 9, 10};
  adapters::utils::AdapterFormatBuilder builder;
  builder.AddParameter("lora_param_a", adapters::TensorDataType::FLOAT, a_shape,
                       ReinterpretAsSpan<const uint8_t>(gsl::make_span(a_values)));
  builder.AddParameter("lora_param_b", adapters::TensorDataType::FLOAT, b_shape,
                       ReinterpretAsSpan<const uint8_t>(gsl::make_span(b_values)));
  return builder.Finish(kAdapterVersion, kModelVersion);
}
}  // namespace

TEST(LoraAdapterTest, WebGpuCachePreservesSelectedAdapterFeed) {
  auto provider = DefaultWebGpuExecutionProvider();
  if (!provider) {
    GTEST_SKIP() << "WebGPU execution provider is unavailable";
  }

  SessionOptions session_options;
  ASSERT_STATUS_OK(session_options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
  InferenceSession session(session_options, GetEnvironment());
  ASSERT_STATUS_OK(session.RegisterExecutionProvider(std::move(provider)));
  ASSERT_STATUS_OK(session.Load(kWebGpuLoraModel));
  ASSERT_STATUS_OK(session.Initialize());

  lora::LoraAdapter first;
  lora::LoraAdapter second;
  first.Load(BuildWebGpuLoraTestAdapter({3, 4, 5, 6}));
  second.Load(BuildWebGpuLoraTestAdapter({6, 8, 10, 12}));

  OrtValue input;
  Tensor::InitOrtValue(DataTypeImpl::GetType<float>(), TensorShape{4, 4}, std::make_shared<CPUAllocator>(), input);
  std::fill_n(input.GetMutable<Tensor>()->MutableData<float>(), 16, 1.0f);
  const std::array<std::string, 1> output_names{"output"};
  RunOptions run_options;
  run_options.active_adapters = {&first, &second};
  auto check_output = [&](float expected) {
    NameMLValMap feeds{{"input_x", input}};
    // Match Python's first-insertion-wins behavior for overlapping adapter names.
    for (const auto* adapter : run_options.active_adapters) {
      const auto [begin, end] = adapter->GetParamIterators();
      for (auto it = begin; it != end; ++it) {
        feeds.try_emplace(it->first, it->second.GetMapped());
      }
    }

    std::vector<OrtValue> outputs;
    ASSERT_STATUS_OK(session.Run(run_options, feeds, output_names, &outputs));
    ASSERT_EQ(outputs.size(), 1u);
    EXPECT_FLOAT_EQ(outputs.front().Get<Tensor>().Data<float>()[0], expected);
  };

  check_output(154.0f);
  std::swap(run_options.active_adapters[0], run_options.active_adapters[1]);
  check_output(280.0f);
  std::swap(run_options.active_adapters[0], run_options.active_adapters[1]);
  check_output(154.0f);

  // Reload the same adapter in the same session after populating its device cache.
  first.Load(BuildWebGpuLoraTestAdapter({9, 12, 15, 18}));
  check_output(406.0f);
  check_output(406.0f);
}

#if !defined(ORT_USE_EP_API_ADAPTERS) && !defined(__wasm__)
namespace {
struct LoraUploadCount {
  const Tensor* source = nullptr;
  size_t count = 0;
};

class CountingLoraDataTransfer : public IDataTransfer {
 public:
  CountingLoraDataTransfer(std::unique_ptr<IDataTransfer> transfer, LoraUploadCount& uploads)
      : transfer_(std::move(transfer)), uploads_(uploads) {}

  bool CanCopy(const OrtDevice& source, const OrtDevice& target) const override {
    return transfer_->CanCopy(source, target);
  }

  Status CopyTensor(const Tensor& source, Tensor& target) const override {
    uploads_.count += &source == uploads_.source && !target.Location().device.UsesCpuMemory();
    return transfer_->CopyTensor(source, target);
  }

  Status CopyTensors(const std::vector<SrcDstPair>& copies) const override {
    uploads_.count += std::count_if(copies.begin(), copies.end(), [this](const auto& pair) {
      return &pair.src.get() == uploads_.source && !pair.dst.get().Location().device.UsesCpuMemory();
    });
    return transfer_->CopyTensors(copies);
  }

 private:
  std::unique_ptr<IDataTransfer> transfer_;
  LoraUploadCount& uploads_;
};

class BoundedLiveAllocAllocator : public IAllocator {
 public:
  explicit BoundedLiveAllocAllocator(AllocatorPtr inner, bool stream_aware = false)
      : IAllocator(inner->Info()), inner_(std::move(inner)), stream_aware_(stream_aware) {}

  void* Alloc(size_t size) override {
    if (size > 0 && max_live_allocs_ > 0 && live_allocs_ >= max_live_allocs_) {
      ORT_THROW("BoundedLiveAllocAllocator live allocation limit reached");
    }
    void* ptr = inner_->Alloc(size);
    if (ptr != nullptr) {
      ++live_allocs_;
      peak_live_allocs_ = std::max(peak_live_allocs_, live_allocs_);
    }
    return ptr;
  }

  void Free(void* p) override {
    if (p != nullptr) {
      --live_allocs_;
    }
    inner_->Free(p);
  }

  void GetStats(AllocatorStats* stats) override {
    inner_->GetStats(stats);
  }

  bool IsStreamAware() const override { return stream_aware_; }

  void* AllocOnStream(size_t size, Stream* /*stream*/) override {
    return Alloc(size);
  }

  void SetMaxLiveAllocs(size_t limit) { max_live_allocs_ = limit; }
  size_t LiveAllocs() const { return live_allocs_; }
  size_t PeakLiveAllocs() const { return peak_live_allocs_; }
  void ResetPeakLiveAllocs() { peak_live_allocs_ = live_allocs_; }

 private:
  AllocatorPtr inner_;
  bool stream_aware_ = false;
  size_t max_live_allocs_ = 0;
  size_t live_allocs_ = 0;
  size_t peak_live_allocs_ = 0;
};

class CountingLoraWebGpuProvider : public WebGpuExecutionProvider {
 public:
  explicit CountingLoraWebGpuProvider(int device_id, bool wrap_bounded_allocator = false,
                                      bool simulate_stream_aware_allocator = false)
      : WebGpuExecutionProvider(device_id, webgpu::WebGpuContextFactory::GetContext(device_id), {}),
        wrap_bounded_allocator_(wrap_bounded_allocator),
        simulate_stream_aware_allocator_(simulate_stream_aware_allocator) {}

  std::unique_ptr<IDataTransfer> GetDataTransfer() const override {
    return std::make_unique<CountingLoraDataTransfer>(WebGpuExecutionProvider::GetDataTransfer(), uploads);
  }

  std::vector<AllocatorPtr> CreatePreferredAllocators() override {
    auto allocators = WebGpuExecutionProvider::CreatePreferredAllocators();
    if (wrap_bounded_allocator_) {
      for (auto& alloc : allocators) {
        if (alloc && !alloc->Info().device.UsesCpuMemory() &&
            alloc->Info().alloc_type != OrtReadOnlyAllocator) {
          bounded_allocator = std::make_shared<BoundedLiveAllocAllocator>(
              std::move(alloc), simulate_stream_aware_allocator_);
          alloc = bounded_allocator;
          break;
        }
      }
    }
    return allocators;
  }

  mutable LoraUploadCount uploads;
  std::shared_ptr<BoundedLiveAllocAllocator> bounded_allocator;

 private:
  bool wrap_bounded_allocator_ = false;
  bool simulate_stream_aware_allocator_ = false;
};

class LoraTestAllocatorProvider : public IExecutionProvider {
 public:
  explicit LoraTestAllocatorProvider(AllocatorPtr allocator)
      : IExecutionProvider("LoraTestAllocatorProvider", allocator->Info().device),
        allocator_(std::move(allocator)) {}

  std::vector<AllocatorPtr> CreatePreferredAllocators() override { return {allocator_}; }

 private:
  AllocatorPtr allocator_;
};
}  // namespace

class WebGpuLoraCachePolicyTest : public testing::TestWithParam<bool> {};

TEST_P(WebGpuLoraCachePolicyTest, UploadsAndReleasesDeviceInputs) {
  const bool cache_enabled = GetParam();
  auto default_provider = DefaultWebGpuExecutionProvider();
  if (!default_provider) {
    GTEST_SKIP() << "WebGPU execution provider is unavailable";
  }
  auto provider = std::make_shared<CountingLoraWebGpuProvider>(default_provider->GetDeviceId());
  default_provider.reset();

  SessionOptions session_options;
  session_options.graph_optimization_level = TransformerLevel::Default;
  ASSERT_STATUS_OK(session_options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
  if (!cache_enabled) {
    ASSERT_STATUS_OK(session_options.config_options.AddConfigEntry(kOrtSessionOptionsConfigDisableLoraInputCache, "1"));
  }
  InferenceSession session(session_options, GetEnvironment());
  ASSERT_STATUS_OK(session.RegisterExecutionProvider(provider));
  ASSERT_STATUS_OK(session.Load(kWebGpuLoraModel));
  ASSERT_STATUS_OK(session.Initialize());
  auto allocator = session.GetSessionState().GetAllocator(provider->GetDevice());
  ASSERT_NE(allocator, nullptr);

  OrtValue input;
  Tensor::InitOrtValue(DataTypeImpl::GetType<float>(), TensorShape{4, 4}, std::make_shared<CPUAllocator>(), input);
  std::fill_n(input.GetMutable<Tensor>()->MutableData<float>(), 16, 1.0f);
  const std::array<std::string, 1> output_names{"output"};
  auto run = [&](const RunOptions& options, const NameMLValMap& feeds, float expected) {
    std::vector<OrtValue> outputs;
    ASSERT_STATUS_OK(session.Run(options, feeds, output_names, &outputs));
    ASSERT_EQ(outputs.size(), 1u);
    EXPECT_FLOAT_EQ(outputs.front().Get<Tensor>().Data<float>()[0], expected);
  };
  auto allocation_count = [&] {
    AllocatorStats stats{};
    allocator->GetStats(&stats);
    return stats.num_allocs;
  };
  const NameMLValMap base_feeds{{"input_x", input}};
  run(RunOptions{}, base_feeds, 28.0f);
  const auto baseline_allocations = allocation_count();
  {
    lora::LoraAdapter adapter;
    adapter.Load(BuildWebGpuLoraTestAdapter({3, 4, 5, 6}));
    RunOptions options;
    options.active_adapters = {&adapter};
    auto feeds = base_feeds;
    const auto [begin, end] = adapter.GetParamIterators();
    for (auto it = begin; it != end; ++it) {
      feeds.emplace(it->first, it->second.GetMapped());
    }
    provider->uploads.source = &feeds.at("lora_param_a").Get<Tensor>();

    RunOptions unsynchronized_options = options;
    ASSERT_STATUS_OK(unsynchronized_options.config_options.AddConfigEntry(
        kOrtRunOptionsConfigDisableSynchronizeExecutionProviders, "1"));
    run(unsynchronized_options, feeds, 154.0f);
    EXPECT_EQ(provider->uploads.count, 1u);
    EXPECT_EQ(allocation_count(), baseline_allocations);

    const auto retained_allocations = baseline_allocations + (cache_enabled ? 2 : 0);
    run(options, feeds, 154.0f);
    EXPECT_EQ(provider->uploads.count, 2u);
    EXPECT_EQ(allocation_count(), retained_allocations);

    run(unsynchronized_options, feeds, 154.0f);
    EXPECT_EQ(provider->uploads.count, 3u);
    EXPECT_EQ(allocation_count(), retained_allocations);

    run(options, feeds, 154.0f);
    EXPECT_EQ(provider->uploads.count, cache_enabled ? 3u : 4u);
    EXPECT_EQ(allocation_count(), retained_allocations);
    provider->uploads.source = nullptr;
  }

  run(RunOptions{}, base_feeds, 28.0f);
  EXPECT_EQ(allocation_count(), baseline_allocations);
}

INSTANTIATE_TEST_SUITE_P(WebGpu, WebGpuLoraCachePolicyTest, testing::Bool());

TEST(LoraAdapterTest, WebGpuCacheEvictsLeastRecentlyUsedAdapter) {
  auto default_provider = DefaultWebGpuExecutionProvider();
  if (!default_provider) {
    GTEST_SKIP() << "WebGPU execution provider is unavailable";
  }
  auto provider = std::make_shared<CountingLoraWebGpuProvider>(default_provider->GetDeviceId(),
                                                               /*wrap_bounded_allocator=*/true);
  default_provider.reset();

  SessionOptions session_options;
  session_options.graph_optimization_level = TransformerLevel::Default;
  ASSERT_STATUS_OK(session_options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
  InferenceSession session(session_options, GetEnvironment());
  ASSERT_STATUS_OK(session.RegisterExecutionProvider(provider));
  ASSERT_STATUS_OK(session.Load(kWebGpuLoraModel));
  ASSERT_STATUS_OK(session.Initialize());
  auto allocator = session.GetSessionState().GetAllocator(provider->GetDevice());
  ASSERT_NE(allocator, nullptr);
  ASSERT_NE(provider->bounded_allocator, nullptr);
  ASSERT_EQ(allocator, provider->bounded_allocator);

  OrtValue input;
  Tensor::InitOrtValue(DataTypeImpl::GetType<float>(), TensorShape{4, 4}, std::make_shared<CPUAllocator>(), input);
  std::fill_n(input.GetMutable<Tensor>()->MutableData<float>(), 16, 1.0f);
  const std::array<std::string, 1> output_names{"output"};
  const NameMLValMap base_feeds{{"input_x", input}};

  auto run = [&](const RunOptions& options, const NameMLValMap& feeds, float expected) {
    std::vector<OrtValue> outputs;
    ASSERT_STATUS_OK(session.Run(options, feeds, output_names, &outputs));
    ASSERT_EQ(outputs.size(), 1u);
    EXPECT_FLOAT_EQ(outputs.front().Get<Tensor>().Data<float>()[0], expected);
  };
  auto allocation_count = [&] {
    AllocatorStats stats{};
    allocator->GetStats(&stats);
    return stats.num_allocs;
  };

  run(RunOptions{}, base_feeds, 28.0f);
  const auto baseline_allocations = allocation_count();

  constexpr size_t kCacheCapacity = 2;
  constexpr size_t kNumAdapters = kCacheCapacity + 1;
  constexpr size_t kAllocationsPerAdapter = 2;
  const size_t full_cache_allocations = baseline_allocations + kCacheCapacity * kAllocationsPerAdapter;
  std::array<lora::LoraAdapter, kNumAdapters> adapters;
  std::array<NameMLValMap, kNumAdapters> adapter_feeds;
  for (size_t i = 0; i < kNumAdapters; ++i) {
    const float scale = static_cast<float>(i + 1);
    adapters[i].Load(BuildWebGpuLoraTestAdapter({3 * scale, 4 * scale, 5 * scale, 6 * scale}));
    adapter_feeds[i] = base_feeds;
    const auto [begin, end] = adapters[i].GetParamIterators();
    for (auto it = begin; it != end; ++it) {
      adapter_feeds[i].emplace(it->first, it->second.GetMapped());
    }
  }

  auto run_adapter = [&](size_t idx) {
    RunOptions options;
    options.active_adapters = {&adapters[idx]};
    const float scale = static_cast<float>(idx + 1);
    run(options, adapter_feeds[idx], 28.0f + 126.0f * scale);
  };

  provider->uploads.source = &adapter_feeds[0].at("lora_param_a").Get<Tensor>();
  for (size_t i = 0; i < kCacheCapacity; ++i) {
    provider->bounded_allocator->ResetPeakLiveAllocs();
    run_adapter(i);
  }
  const size_t full_cache_peak = provider->bounded_allocator->PeakLiveAllocs();
  EXPECT_EQ(provider->uploads.count, 1u);
  EXPECT_EQ(allocation_count(), full_cache_allocations);

  // Touch adapter 0 so adapter 1 becomes the least-recently-used entry.
  run_adapter(0);
  EXPECT_EQ(provider->uploads.count, 1u);

  // The third adapter must evict adapter 1 before allocating within the full-cache budget.
  provider->bounded_allocator->SetMaxLiveAllocs(full_cache_peak);
  run_adapter(2);
  EXPECT_EQ(allocation_count(), full_cache_allocations);

  // Adapter 0 should still be cached (no re-upload).
  run_adapter(0);
  EXPECT_EQ(provider->uploads.count, 1u);

  // Adapter 1 needs a re-upload. It supplies both feeds, so the two shadowed cached adapters
  // can be evicted before allocation.
  provider->uploads.source = &adapter_feeds[1].at("lora_param_a").Get<Tensor>();
  provider->uploads.count = 0;
  {
    RunOptions overlap_options;
    overlap_options.active_adapters = {&adapters[1], &adapters[0], &adapters[2]};
    run(overlap_options, adapter_feeds[1], 28.0f + 126.0f * 2.0f);
  }
  EXPECT_EQ(provider->uploads.count, 1u);
  EXPECT_EQ(allocation_count(), full_cache_allocations);
  provider->uploads.source = nullptr;
}

TEST(LoraAdapterTest, WebGpuCacheAllowsStreamAwareWebGpuAllocator) {
  auto default_provider = DefaultWebGpuExecutionProvider();
  if (!default_provider) {
    GTEST_SKIP() << "WebGPU execution provider is unavailable";
  }
  // Simulate WebGPU plugin EP's stream-aware WEBGPU_BUFFER allocator.
  auto provider = std::make_shared<CountingLoraWebGpuProvider>(default_provider->GetDeviceId(),
                                                               /*wrap_bounded_allocator=*/true,
                                                               /*simulate_stream_aware_allocator=*/true);
  default_provider.reset();

  SessionOptions session_options;
  session_options.graph_optimization_level = TransformerLevel::Default;
  ASSERT_STATUS_OK(session_options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
  InferenceSession session(session_options, GetEnvironment());
  ASSERT_STATUS_OK(session.RegisterExecutionProvider(provider));
  ASSERT_STATUS_OK(session.Load(kWebGpuLoraModel));
  ASSERT_STATUS_OK(session.Initialize());
  auto allocator = session.GetSessionState().GetAllocator(provider->GetDevice());
  ASSERT_EQ(allocator, provider->bounded_allocator);
  ASSERT_TRUE(allocator->IsStreamAware());
  ASSERT_EQ(allocator->Info().name, WEBGPU_BUFFER);

  OrtValue input;
  Tensor::InitOrtValue(DataTypeImpl::GetType<float>(), TensorShape{4, 4}, std::make_shared<CPUAllocator>(), input);
  std::fill_n(input.GetMutable<Tensor>()->MutableData<float>(), 16, 1.0f);
  const std::array<std::string, 1> output_names{"output"};
  const NameMLValMap base_feeds{{"input_x", input}};

  auto run = [&](const RunOptions& options, const NameMLValMap& feeds, float expected) {
    std::vector<OrtValue> outputs;
    ASSERT_STATUS_OK(session.Run(options, feeds, output_names, &outputs));
    ASSERT_EQ(outputs.size(), 1u);
    EXPECT_FLOAT_EQ(outputs.front().Get<Tensor>().Data<float>()[0], expected);
  };

  run(RunOptions{}, base_feeds, 28.0f);
  const size_t baseline_live = provider->bounded_allocator->LiveAllocs();

  lora::LoraAdapter adapter;
  adapter.Load(BuildWebGpuLoraTestAdapter({3, 4, 5, 6}));
  NameMLValMap feeds = base_feeds;
  const auto [begin, end] = adapter.GetParamIterators();
  for (auto it = begin; it != end; ++it) {
    feeds.emplace(it->first, it->second.GetMapped());
  }
  RunOptions options;
  options.active_adapters = {&adapter};
  provider->uploads.source = &feeds.at("lora_param_a").Get<Tensor>();

  // Stream-aware WebGPU allocators (e.g., plugin WebGPU EP) still cache LoRA inputs.
  run(options, feeds, 154.0f);
  EXPECT_EQ(provider->uploads.count, 1u);
  EXPECT_EQ(provider->bounded_allocator->LiveAllocs(), baseline_live + 2);

  run(options, feeds, 154.0f);
  EXPECT_EQ(provider->uploads.count, 1u);
  EXPECT_EQ(provider->bounded_allocator->LiveAllocs(), baseline_live + 2);
  provider->uploads.source = nullptr;
}

static void TestWebGpuCacheSkipsForeignAllocator(bool use_env_allocators) {
  auto default_provider = DefaultWebGpuExecutionProvider();
  if (!default_provider) {
    GTEST_SKIP() << "WebGPU execution provider is unavailable";
  }
  const int device_id = default_provider->GetDeviceId();
  AllocatorPtr base_webgpu_allocator;
  for (auto& alloc : default_provider->CreatePreferredAllocators()) {
    if (alloc && !alloc->Info().device.UsesCpuMemory() &&
        alloc->Info().alloc_type != OrtReadOnlyAllocator) {
      base_webgpu_allocator = std::move(alloc);
      break;
    }
  }
  ASSERT_NE(base_webgpu_allocator, nullptr);
  auto foreign_allocator = std::make_shared<BoundedLiveAllocAllocator>(std::move(base_webgpu_allocator));
  OrtAllocatorImplWrappingIAllocator env_ort_allocator(foreign_allocator);

  // Keep default_provider alive for the lifetime of foreign_allocator, whose
  // GpuBufferAllocator getters borrow default_provider's BufferManager/Recording.
  auto provider = std::make_shared<CountingLoraWebGpuProvider>(device_id, /*wrap_bounded_allocator=*/true);

  auto logging_manager = std::make_unique<logging::LoggingManager>(
      std::unique_ptr<logging::ISink>(new logging::CLogSink()), logging::Severity::kWARNING, false,
      logging::LoggingManager::InstanceType::Temporal);
  std::unique_ptr<Environment> env;
  ASSERT_STATUS_OK(Environment::Create(std::move(logging_manager), env));
  if (use_env_allocators) {
    ASSERT_STATUS_OK(env->RegisterAllocator(&env_ort_allocator));
  }
  auto unregister_env_allocator = gsl::finally([&] {
    if (use_env_allocators) {
      EXPECT_STATUS_OK(env->UnregisterAllocator(foreign_allocator->Info()));
    }
  });

  {
    SessionOptions session_options;
    session_options.graph_optimization_level = TransformerLevel::Default;
    ASSERT_STATUS_OK(session_options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
    if (use_env_allocators) {
      ASSERT_STATUS_OK(session_options.config_options.AddConfigEntry(kOrtSessionOptionsConfigUseEnvAllocators, "1"));
    }
    InferenceSession session(session_options, *env);
    if (!use_env_allocators) {
      ASSERT_STATUS_OK(session.RegisterExecutionProvider(std::make_shared<LoraTestAllocatorProvider>(foreign_allocator)));
    }
    ASSERT_STATUS_OK(session.RegisterExecutionProvider(provider));
    ASSERT_STATUS_OK(session.Load(kWebGpuLoraModel));
    ASSERT_STATUS_OK(session.Initialize());

    // Both routes register the same WEBGPU_BUFFER memory info as the WebGPU EP.
    auto allocator = session.GetSessionState().GetAllocator(provider->GetDevice());
    ASSERT_NE(allocator, nullptr);
    ASSERT_NE(allocator, provider->bounded_allocator);
    ASSERT_EQ(allocator->Info().name, WEBGPU_BUFFER);
    if (use_env_allocators) {
      ASSERT_EQ(allocator->GetWrappedOrtAllocator(), &env_ort_allocator);
    } else {
      ASSERT_EQ(allocator, foreign_allocator);
    }

    OrtValue input;
    Tensor::InitOrtValue(DataTypeImpl::GetType<float>(), TensorShape{4, 4}, std::make_shared<CPUAllocator>(), input);
    std::fill_n(input.GetMutable<Tensor>()->MutableData<float>(), 16, 1.0f);
    const std::array<std::string, 1> output_names{"output"};
    const NameMLValMap base_feeds{{"input_x", input}};

    auto run = [&](const RunOptions& options, const NameMLValMap& feeds, float expected) {
      std::vector<OrtValue> outputs;
      ASSERT_STATUS_OK(session.Run(options, feeds, output_names, &outputs));
      ASSERT_EQ(outputs.size(), 1u);
      EXPECT_FLOAT_EQ(outputs.front().Get<Tensor>().Data<float>()[0], expected);
    };

    run(RunOptions{}, base_feeds, 28.0f);
    const size_t baseline_live = foreign_allocator->LiveAllocs();

    lora::LoraAdapter adapter;
    adapter.Load(BuildWebGpuLoraTestAdapter({3, 4, 5, 6}));
    NameMLValMap feeds = base_feeds;
    const auto [begin, end] = adapter.GetParamIterators();
    for (auto it = begin; it != end; ++it) {
      feeds.emplace(it->first, it->second.GetMapped());
    }
    RunOptions options;
    options.active_adapters = {&adapter};
    provider->uploads.source = &feeds.at("lora_param_a").Get<Tensor>();

    run(options, feeds, 154.0f);
    EXPECT_EQ(provider->uploads.count, 1u);
    EXPECT_EQ(foreign_allocator->LiveAllocs(), baseline_live);

    run(options, feeds, 154.0f);
    EXPECT_EQ(provider->uploads.count, 2u);
    EXPECT_EQ(foreign_allocator->LiveAllocs(), baseline_live);
    provider->uploads.source = nullptr;
  }
}

TEST(LoraAdapterTest, WebGpuCacheSkipsWhenUsingEnvAllocators) {
  TestWebGpuCacheSkipsForeignAllocator(/*use_env_allocators=*/true);
}

TEST(LoraAdapterTest, WebGpuCacheSkipsWhenUsingAnotherProvidersAllocator) {
  TestWebGpuCacheSkipsForeignAllocator(/*use_env_allocators=*/false);
}

class WebGpuLoraCacheApiTest : public testing::Test {
 protected:
  static constexpr std::array<int64_t, 2> kInputShape{4, 4};
  static constexpr std::array<const char*, 3> kInputNames{"input_x", "lora_param_a", "lora_param_b"};
  static constexpr std::array<const char*, 1> kOutputNames{"output"};

  Ort::Env env_{ORT_LOGGING_LEVEL_WARNING, "WebGpuLoraCacheApiTest"};
  Ort::AllocatorWithDefaultOptions cpu_allocator_;

  Ort::Session CreateSession(bool capture = false) {
    Ort::SessionOptions options;
    options.SetIntraOpNumThreads(2);
    options.SetGraphOptimizationLevel(ORT_DISABLE_ALL);
    options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1");
    options.AppendExecutionProvider("WebGPU", {{"enableGraphCapture", capture ? "1" : "0"}});
    return Ort::Session{env_, kWebGpuLoraModel, options};
  }

  Ort::Value CreateInput(const std::array<int64_t, 2>& shape, float value) {
    auto tensor = Ort::Value::CreateTensor<float>(cpu_allocator_, shape.data(), shape.size());
    std::fill_n(tensor.GetTensorMutableData<float>(), shape[0] * shape[1], value);
    return tensor;
  }

  static Ort::LoraAdapter CreateAdapter(const std::array<float, 4>& weights) {
    auto buffer = BuildWebGpuLoraTestAdapter(weights);
    return Ort::LoraAdapter::CreateLoraAdapterFromArray(buffer.data(), buffer.size(), nullptr);
  }
};

TEST_F(WebGpuLoraCacheApiTest, ReplayPreservesAdapterWeightsAcrossLifetimes) {
  auto session = CreateSession(/*capture=*/true);
  auto input = CreateInput(kInputShape, 1.0f);
  Ort::MemoryInfo gpu_memory("WebGPU_Buffer", OrtDeviceAllocator, 0, OrtMemTypeDefault);
  Ort::Allocator gpu_allocator(session, gpu_memory);
  auto first_output = Ort::Value::CreateTensor<float>(gpu_allocator, kInputShape.data(), kInputShape.size());
  auto second_output = Ort::Value::CreateTensor<float>(gpu_allocator, kInputShape.data(), kInputShape.size());
  auto readback = CreateInput(kInputShape, 0.0f);

  auto run = [&](const std::array<float, 4>& weights, const char* graph_id, Ort::Value& output, float expected) {
    auto adapter = CreateAdapter(weights);
    Ort::RunOptions options;
    options.AddActiveLoraAdapter(adapter);
    options.AddConfigEntry(kOrtRunOptionsConfigCudaGraphAnnotation, graph_id);
    session.Run(options, kInputNames.data(), &input, 1, kOutputNames.data(), &output, 1);
    Ort::ThrowOnError(env_.CopyTensor(output, readback, nullptr));
    EXPECT_FLOAT_EQ(readback.GetTensorData<float>()[0], expected);
  };

  run({3, 4, 5, 6}, "1", first_output, 154.0f);
  run({6, 8, 10, 12}, "2", second_output, 280.0f);
  run({3, 4, 5, 6}, "1", first_output, 154.0f);
}

TEST_F(WebGpuLoraCacheApiTest, RunWithBindingPreservesExplicitAndDefaultInputs) {
  auto session = CreateSession();
  auto input = CreateInput(kInputShape, 1.0f);
  auto a = CreateInput({4, 1}, 1.0f);
  auto b = CreateInput({1, 4}, 2.0f);
  auto adapter = CreateAdapter({3, 4, 5, 6});
  Ort::RunOptions options;
  options.AddActiveLoraAdapter(adapter);

  auto output = session.Run(options, kInputNames.data(), &input, 1, kOutputNames.data(), 1);
  ASSERT_FLOAT_EQ(output[0].GetTensorData<float>()[0], 154.0f);

  auto cpu_memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  Ort::IoBinding binding(session);
  binding.BindInput(kInputNames[0], input);
  binding.BindOutput(kOutputNames[0], cpu_memory);
  session.Run(options, binding);
  EXPECT_FLOAT_EQ(binding.GetOutputValues()[0].GetTensorData<float>()[0], 28.0f);

  binding.BindInput(kInputNames[1], a);
  binding.BindInput(kInputNames[2], b);
  session.Run(options, binding);
  EXPECT_FLOAT_EQ(binding.GetOutputValues()[0].GetTensorData<float>()[0], 36.0f);
}

TEST_F(WebGpuLoraCacheApiTest, RunAsyncPreservesExplicitAndDefaultInputs) {
  auto session = CreateSession();
  std::array inputs{CreateInput(kInputShape, 1.0f), CreateInput({4, 1}, 1.0f), CreateInput({1, 4}, 2.0f)};
  auto adapter = CreateAdapter({3, 4, 5, 6});
  Ort::RunOptions options;
  options.AddActiveLoraAdapter(adapter);

  auto output = session.Run(options, kInputNames.data(), inputs.data(), 1, kOutputNames.data(), 1);
  ASSERT_FLOAT_EQ(output[0].GetTensorData<float>()[0], 154.0f);

  auto check_async = [&](size_t input_count, float expected) {
    std::promise<OrtStatusPtr> result;
    auto completion = result.get_future();
    Ort::Value async_output{nullptr};
    session.RunAsync(options, kInputNames.data(), inputs.data(), input_count, kOutputNames.data(), &async_output, 1, [](void* state, OrtValue**, size_t, OrtStatusPtr status) { static_cast<std::promise<OrtStatusPtr>*>(state)->set_value(status); }, &result);
    Ort::ThrowOnError(completion.get());
    EXPECT_FLOAT_EQ(async_output.GetTensorData<float>()[0], expected);
  };

  check_async(1, 28.0f);
  check_async(inputs.size(), 36.0f);
}
#endif  // !defined(ORT_USE_EP_API_ADAPTERS) && !defined(__wasm__)
#endif  // defined(USE_WEBGPU) && !defined(ORT_MINIMAL_BUILD) && !defined(ORT_DISABLE_LORA_INPUT_CACHE)

TEST(LoraAdapterTest, CreateOrtValueOverLoraParameter_ValidParam) {
  // Build a valid adapter with a single float parameter, then call
  // CreateOrtValueOverLoraParameter on the deserialized Parameter.
  constexpr std::array<int64_t, 2> shape = {8, 4};
  InlinedVector<float> data(32);
  std::iota(data.begin(), data.end(), 0.f);

  adapters::utils::AdapterFormatBuilder adapter_builder;
  adapter_builder.AddParameter("valid_param", adapters::TensorDataType::FLOAT,
                               shape, ReinterpretAsSpan<const uint8_t>(gsl::make_span(data)));

  auto buffer = adapter_builder.Finish(kAdapterVersion, kModelVersion);

  const auto* adapter = adapters::utils::ValidateAndGetAdapterFromBytes(buffer);
  ASSERT_NE(adapter, nullptr);
  ASSERT_NE(adapter->parameters(), nullptr);
  ASSERT_EQ(adapter->parameters()->size(), 1u);

  const auto* param = adapter->parameters()->Get(0);
  auto [name, ort_value] = adapters::utils::CreateOrtValueOverLoraParameter(*param);

  ASSERT_EQ(name, "valid_param");
  ASSERT_TRUE(ort_value.IsTensor());

  const auto& tensor = ort_value.Get<Tensor>();
  ASSERT_EQ(tensor.GetElementType(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);

  auto dims = tensor.Shape().GetDims();
  ASSERT_EQ(dims.size(), 2u);
  ASSERT_EQ(dims[0], 8);
  ASSERT_EQ(dims[1], 4);

  auto result_span = tensor.DataAsSpan<float>();
  ASSERT_EQ(result_span.size(), 32u);
  for (size_t i = 0; i < result_span.size(); ++i) {
    ASSERT_EQ(static_cast<float>(i), result_span[i]);
  }
}

#ifndef ORT_NO_EXCEPTIONS

namespace {
// Helper that wraps a single Parameter offset into a finished Adapter flatbuffer
// and returns a pointer to the deserialized Parameter.
// The FlatBufferBuilder must outlive the returned pointer.
const adapters::Parameter* BuildAdapterAndGetParam(flatbuffers::FlatBufferBuilder& fbb,
                                                   flatbuffers::Offset<adapters::Parameter> param_offset) {
  auto params_offset = fbb.CreateVector(&param_offset, 1);
  auto adapter_offset = adapters::CreateAdapter(
      fbb, adapters::kAdapterFormatVersion, kAdapterVersion, kModelVersion, params_offset);
  adapters::FinishAdapterBuffer(fbb, adapter_offset);

  const auto* adapter = adapters::GetAdapter(fbb.GetBufferPointer());
  return adapter->parameters()->Get(0);
}

void ExpectUnsupportedLoraParameterType(const adapters::Parameter& param) {
  try {
    adapters::utils::CreateOrtValueOverLoraParameter(param);
    FAIL() << "Expected unsupported LoRA parameter data_type to be rejected";
  } catch (const OnnxRuntimeException& ex) {
    EXPECT_NE(std::string(ex.what()).find("not a supported LoRA parameter type"), std::string::npos);
  }
}
}  // namespace

TEST(LoraAdapterTest, CreateOrtValueOverLoraParameter_RawDataSizeMismatch) {
  // Craft a flatbuffer Parameter where raw_data has fewer bytes than
  // shape (8 x 4) * sizeof(float) = 128 bytes.
  // We supply only 64 bytes (half the expected amount) so the validation
  // inside CreateOrtValueOverLoraParameter must throw.
  flatbuffers::FlatBufferBuilder fbb;

  auto name_offset = fbb.CreateString("bad_param");
  std::vector<int64_t> dims = {8, 4};
  auto dims_offset = fbb.CreateVector(dims);

  // 8 * 4 floats = 32 elements = 128 bytes expected.
  // Provide only 64 bytes (16 floats worth) to trigger the mismatch.
  std::vector<uint8_t> short_data(64, 0);
  fbb.ForceVectorAlignment(short_data.size(), sizeof(uint8_t), 8);
  auto data_offset = fbb.CreateVector(short_data);

  auto param_offset = adapters::CreateParameter(
      fbb, name_offset, dims_offset, adapters::TensorDataType::FLOAT, data_offset);

  // Wrap the single parameter inside an Adapter so the buffer is valid flatbuffers.
  auto params_offset = fbb.CreateVector(&param_offset, 1);
  auto adapter_offset = adapters::CreateAdapter(
      fbb, adapters::kAdapterFormatVersion, kAdapterVersion, kModelVersion, params_offset);
  adapters::FinishAdapterBuffer(fbb, adapter_offset);

  auto* buf = fbb.GetBufferPointer();

  // Retrieve the Parameter from the Adapter
  const auto* adapter = adapters::GetAdapter(buf);
  ASSERT_NE(adapter, nullptr);
  ASSERT_NE(adapter->parameters(), nullptr);
  ASSERT_EQ(adapter->parameters()->size(), 1u);

  const auto* param = adapter->parameters()->Get(0);
  ASSERT_NE(param, nullptr);

  // The raw_data is 64 bytes but shape says 8x4 floats = 128 bytes.
  // CreateOrtValueOverLoraParameter must throw.
  ASSERT_THROW(adapters::utils::CreateOrtValueOverLoraParameter(*param), OnnxRuntimeException);
}

TEST(LoraAdapterTest, CreateOrtValueOverLoraParameter_ExcessRawData) {
  // Craft a flatbuffer Parameter where raw_data has MORE bytes than expected.
  // Shape (2, 2) with float => 4 elements => 16 bytes expected, but we supply 32.
  flatbuffers::FlatBufferBuilder fbb;

  auto name_offset = fbb.CreateString("excess_param");
  std::vector<int64_t> dims = {2, 2};
  auto dims_offset = fbb.CreateVector(dims);

  // 2 * 2 floats = 4 elements = 16 bytes expected.  Supply 32.
  std::vector<uint8_t> excess_data(32, 0);
  fbb.ForceVectorAlignment(excess_data.size(), sizeof(uint8_t), 8);
  auto data_offset = fbb.CreateVector(excess_data);

  auto param_offset = adapters::CreateParameter(
      fbb, name_offset, dims_offset, adapters::TensorDataType::FLOAT, data_offset);

  auto params_offset = fbb.CreateVector(&param_offset, 1);
  auto adapter_offset = adapters::CreateAdapter(
      fbb, adapters::kAdapterFormatVersion, kAdapterVersion, kModelVersion, params_offset);
  adapters::FinishAdapterBuffer(fbb, adapter_offset);

  const auto* adapter = adapters::GetAdapter(fbb.GetBufferPointer());
  ASSERT_NE(adapter, nullptr);

  const auto* param = adapter->parameters()->Get(0);
  ASSERT_NE(param, nullptr);

  // Excess data should also trigger the mismatch throw.
  ASSERT_THROW(adapters::utils::CreateOrtValueOverLoraParameter(*param), OnnxRuntimeException);
}

TEST(LoraAdapterTest, CreateOrtValueOverLoraParameter_MissingName) {
  // Parameter with null name should throw gracefully.
  flatbuffers::FlatBufferBuilder fbb;

  std::vector<int64_t> dims = {2, 2};
  std::vector<uint8_t> raw_data(16, 0);  // 2*2 floats = 16 bytes

  // name is nullptr, all other fields are valid
  auto param_offset = adapters::CreateParameterDirect(
      fbb, /*name=*/nullptr, &dims, adapters::TensorDataType::FLOAT, &raw_data);

  const auto* param = BuildAdapterAndGetParam(fbb, param_offset);
  ASSERT_NE(param, nullptr);
  ASSERT_EQ(param->name(), nullptr);

  ASSERT_THROW(adapters::utils::CreateOrtValueOverLoraParameter(*param), OnnxRuntimeException);
}

TEST(LoraAdapterTest, CreateOrtValueOverLoraParameter_MissingDims) {
  // Parameter with null dims should throw gracefully.
  flatbuffers::FlatBufferBuilder fbb;

  std::vector<uint8_t> raw_data(16, 0);

  // dims is nullptr
  auto param_offset = adapters::CreateParameterDirect(
      fbb, "no_dims_param", /*dims=*/nullptr, adapters::TensorDataType::FLOAT, &raw_data);

  const auto* param = BuildAdapterAndGetParam(fbb, param_offset);
  ASSERT_NE(param, nullptr);
  ASSERT_EQ(param->dims(), nullptr);

  ASSERT_THROW(adapters::utils::CreateOrtValueOverLoraParameter(*param), OnnxRuntimeException);
}

TEST(LoraAdapterTest, CreateOrtValueOverLoraParameter_EmptyDims) {
  // Parameter with an empty dims vector should throw gracefully.
  flatbuffers::FlatBufferBuilder fbb;

  std::vector<int64_t> empty_dims;
  std::vector<uint8_t> raw_data(16, 0);

  auto param_offset = adapters::CreateParameterDirect(
      fbb, "empty_dims_param", &empty_dims, adapters::TensorDataType::FLOAT, &raw_data);

  const auto* param = BuildAdapterAndGetParam(fbb, param_offset);
  ASSERT_NE(param, nullptr);
  ASSERT_EQ(param->dims()->size(), 0u);

  ASSERT_THROW(adapters::utils::CreateOrtValueOverLoraParameter(*param), OnnxRuntimeException);
}

TEST(LoraAdapterTest, CreateOrtValueOverLoraParameter_MissingRawData) {
  // Parameter with null raw_data should throw gracefully.
  flatbuffers::FlatBufferBuilder fbb;

  std::vector<int64_t> dims = {2, 2};

  // raw_data is nullptr
  auto param_offset = adapters::CreateParameterDirect(
      fbb, "no_data_param", &dims, adapters::TensorDataType::FLOAT, /*raw_data=*/nullptr);

  const auto* param = BuildAdapterAndGetParam(fbb, param_offset);
  ASSERT_NE(param, nullptr);
  ASSERT_EQ(param->raw_data(), nullptr);

  ASSERT_THROW(adapters::utils::CreateOrtValueOverLoraParameter(*param), OnnxRuntimeException);
}

TEST(LoraAdapterTest, CreateOrtValueOverLoraParameter_UndefinedDataType) {
  // Parameter with UNDEFINED data_type should throw gracefully.
  flatbuffers::FlatBufferBuilder fbb;

  std::vector<int64_t> dims = {2, 2};
  std::vector<uint8_t> raw_data(16, 0);

  // data_type defaults to UNDEFINED when not set
  auto param_offset = adapters::CreateParameterDirect(
      fbb, "undef_type_param", &dims, adapters::TensorDataType::UNDEFINED, &raw_data);

  const auto* param = BuildAdapterAndGetParam(fbb, param_offset);
  ASSERT_NE(param, nullptr);
  ASSERT_EQ(param->data_type(), adapters::TensorDataType::UNDEFINED);

  ExpectUnsupportedLoraParameterType(*param);
}

TEST(LoraAdapterTest, CreateOrtValueOverLoraParameter_StringDataType) {
  flatbuffers::FlatBufferBuilder fbb;

  // Provide raw_data sized to pass the old size check: shape [2] * sizeof(std::string).
  // The guard must reject the type before reaching the size check.
  std::vector<int64_t> dims = {2};
  std::vector<uint8_t> raw_data(2 * sizeof(std::string), 0x41);

  auto param_offset = adapters::CreateParameterDirect(
      fbb, "string_type_param", &dims, adapters::TensorDataType::STRING, &raw_data);

  const auto* param = BuildAdapterAndGetParam(fbb, param_offset);
  ASSERT_NE(param, nullptr);
  ASSERT_EQ(param->data_type(), adapters::TensorDataType::STRING);

  ExpectUnsupportedLoraParameterType(*param);
}

TEST(LoraAdapterTest, CreateOrtValueOverLoraParameter_UndeclaredDataType) {
  flatbuffers::FlatBufferBuilder fbb;

  std::vector<int64_t> dims = {2};
  std::vector<uint8_t> raw_data(2, 0);
  constexpr int32_t undeclared_data_type = 21;
  const auto data_type = static_cast<adapters::TensorDataType>(undeclared_data_type);

  auto param_offset = adapters::CreateParameterDirect(
      fbb, "undeclared_type_param", &dims, data_type, &raw_data);

  const auto* param = BuildAdapterAndGetParam(fbb, param_offset);
  ASSERT_NE(param, nullptr);
  ASSERT_EQ(static_cast<int32_t>(param->data_type()), undeclared_data_type);

  ExpectUnsupportedLoraParameterType(*param);
}

TEST(LoraAdapterTest, CreateOrtValueOverLoraParameter_BoolDataType) {
  flatbuffers::FlatBufferBuilder fbb;

  std::vector<int64_t> dims = {1};
  std::vector<uint8_t> raw_data = {2};

  auto param_offset = adapters::CreateParameterDirect(
      fbb, "bool_type_param", &dims, adapters::TensorDataType::BOOL, &raw_data);

  const auto* param = BuildAdapterAndGetParam(fbb, param_offset);
  ASSERT_NE(param, nullptr);
  ASSERT_EQ(param->data_type(), adapters::TensorDataType::BOOL);

  ExpectUnsupportedLoraParameterType(*param);
}

#endif  // ORT_NO_EXCEPTIONS

namespace {

class NoDataTransferAllocator final : public IAllocator {
 public:
  NoDataTransferAllocator()
      : IAllocator(OrtMemoryInfo("NoDataTransfer", OrtDeviceAllocator,
                                 OrtDevice(OrtDevice::GPU, OrtDevice::MemType::DEFAULT,
                                           OrtDevice::VendorIds::NONE, 0))) {}

  void* Alloc(size_t) override {
    ++allocation_count_;
    return nullptr;
  }

  void Free(void*) override {}

  size_t AllocationCount() const {
    return allocation_count_;
  }

 private:
  ORT_DISALLOW_COPY_ASSIGNMENT_AND_MOVE(NoDataTransferAllocator);
  size_t allocation_count_{0};
};

void VerifyMappedParametersAreUsed(const lora::LoraAdapter& adapter) {
  auto [begin, end] = adapter.GetParamIterators();
  for (; begin != end; ++begin) {
    const auto& param = begin->second;
    EXPECT_EQ(&param.GetMapped(), &param.GetDeviceOrMapped());
    EXPECT_EQ(param.GetDeviceOrMapped().Get<Tensor>().Location().device.Type(), OrtDevice::CPU);
  }
}

}  // namespace

TEST(LoraAdapterTest, UnavailableDataTransferKeepsMappedValues) {
  auto allocator = std::make_shared<NoDataTransferAllocator>();
  auto* allocator_ptr = allocator.get();
  lora::LoraAdapter adapter(std::move(allocator));

  adapter.Load(GenerateTestParameters<float>()());

  EXPECT_EQ(allocator_ptr->AllocationCount(), 0U);
  VerifyMappedParametersAreUsed(adapter);
}

#ifndef ORT_NO_EXCEPTIONS
TEST(LoraAdapterTest, CpuAllocatorIsRejected) {
  auto cpu_ep = DefaultCpuExecutionProvider();
  auto cpu_allocator = cpu_ep->CreatePreferredAllocators()[0];
  lora::LoraAdapter adapter(std::move(cpu_allocator));

  EXPECT_THROW(adapter.Load(GenerateTestParameters<float>()()), OnnxRuntimeException);
}
#endif

#if !defined(ORT_MINIMAL_BUILD) && defined(USE_CUDA) && defined(ORT_UNIT_TEST_HAS_CUDA_PLUGIN_EP) && \
    defined(ORT_UNIT_TEST_ENABLE_DYNAMIC_PLUGIN_EP_USAGE)
TEST(LoraAdapterTest, CudaPluginAllocatorKeepsMappedValues) {
  const auto ep_name = dynamic_plugin_ep_infra::GetEpName();
  if (!ep_name.has_value() || *ep_name != dynamic_plugin_ep_infra::kCudaExecutionProviderPluginName) {
    GTEST_SKIP() << "CUDA plugin EP is not registered";
  }

  auto cuda_ep = DefaultCudaExecutionProvider();
  ASSERT_NE(cuda_ep, nullptr);
  auto cuda_allocators = cuda_ep->CreatePreferredAllocators();
  ASSERT_FALSE(cuda_allocators.empty());
  ASSERT_EQ(cuda_allocators[0]->Info().device.Type(), OrtDevice::GPU);
  ASSERT_EQ(cuda_allocators[0]->Info().device.Vendor(), OrtDevice::VendorIds::NVIDIA);

  lora::LoraAdapter adapter(std::move(cuda_allocators[0]));
  adapter.Load(GenerateTestParameters<float>()());

  VerifyMappedParametersAreUsed(adapter);
}

TEST(LoraAdapterTest, CudaPluginRunCopiesMappedValues) {
  const auto ep_name = dynamic_plugin_ep_infra::GetEpName();
  if (!ep_name.has_value() || *ep_name != dynamic_plugin_ep_infra::kCudaExecutionProviderPluginName) {
    GTEST_SKIP() << "CUDA plugin EP is not registered";
  }

  Ort::ConstEpDevice cuda_device;
  for (const auto& ep_device : ort_env->GetEpDevices()) {
    if (std::string_view{ep_device.EpName()} == dynamic_plugin_ep_infra::kCudaExecutionProviderPluginName) {
      cuda_device = ep_device;
      break;
    }
  }
  ASSERT_NE(cuda_device, nullptr);

  auto device_memory_info = cuda_device.GetMemoryInfo(OrtDeviceMemoryType_DEFAULT);
  ASSERT_NE(device_memory_info, nullptr);
  auto allocator = ort_env->GetSharedAllocator(device_memory_info);
  ASSERT_NE(allocator, nullptr);

  constexpr const ORTCHAR_T* adapter_path = ORT_TSTR("testdata/lora/two_params_lora_model.onnx_adapter");
  auto adapter = Ort::LoraAdapter::CreateLoraAdapter(adapter_path, allocator);

  Ort::SessionOptions session_options;
  session_options.AppendExecutionProvider_V2(*ort_env, {cuda_device}, Ort::KeyValuePairs{});
  Ort::Session session(*ort_env, ORT_TSTR("testdata/lora/two_params_lora_model.onnx"), session_options);
  auto input_devices = session.GetEpDeviceForInputs();
  // LoRA parameters are overridable initializers, so only input_x is included in the session input devices.
  ASSERT_EQ(input_devices.size(), 1U);
  ASSERT_NE(input_devices[0], nullptr);
  EXPECT_EQ(std::string_view{input_devices[0].EpName()},
            dynamic_plugin_ep_infra::kCudaExecutionProviderPluginName);

  Ort::RunOptions run_options;
  run_options.AddActiveLoraAdapter(adapter);

  constexpr std::array<int64_t, 2> input_shape{4, 4};
  std::array<float, 16> input{};
  input.fill(1.0f);
  auto input_value = Ort::Value::CreateTensor<float>(
      Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeCPU),
      input.data(), input.size(), input_shape.data(), input_shape.size());

  constexpr const char* input_names[]{"input_x"};
  constexpr const char* output_names[]{"output"};
  auto outputs = session.Run(run_options, input_names, &input_value, 1, output_names, 1);

  constexpr std::array<float, 16> expected_output{
      154.f, 176.f, 198.f, 220.f,
      154.f, 176.f, 198.f, 220.f,
      154.f, 176.f, 198.f, 220.f,
      154.f, 176.f, 198.f, 220.f};
  ASSERT_EQ(outputs.size(), 1U);
  ASSERT_EQ(outputs[0].GetTensorTypeAndShapeInfo().GetElementCount(), expected_output.size());
  const auto* output = outputs[0].GetTensorData<float>();
  for (size_t i = 0; i < expected_output.size(); ++i) {
    EXPECT_NEAR(output[i], expected_output[i], 0.06f);
  }
}
#endif

#if defined(ORT_UNIT_TEST_HAS_WEBGPU_PLUGIN_EP) && !defined(ORT_MINIMAL_BUILD) && !defined(ORT_DISABLE_LORA_INPUT_CACHE)
TEST(LoraAdapterTest, WebGpuPluginCachesLoraInputs) {
  ScopedWebGpuPluginRegistration registration(*ort_env, "webgpu_lora_cache_test");
  Ort::ConstEpDevice webgpu_device{nullptr};
  for (const auto& candidate : registration.GetEpDevices()) {
    const auto metadata = candidate.Device().Metadata().GetKeyValuePairs();
    const auto is_virtual = metadata.find(kOrtHardwareDevice_MetadataKey_IsVirtual);
    if (is_virtual == metadata.end() || is_virtual->second != "1") {
      webgpu_device = candidate;
      break;
    }
  }
  if (webgpu_device == nullptr) {
    GTEST_SKIP() << "Non-virtual WebGPU plugin EP device is unavailable";
  }

  constexpr const ORTCHAR_T* adapter_path = ORT_TSTR("testdata/lora/two_params_lora_model.onnx_adapter");
  auto adapter = Ort::LoraAdapter::CreateLoraAdapter(adapter_path, nullptr);

  constexpr std::array<int64_t, 2> input_shape{4, 4};
  std::array<float, 16> input{};
  input.fill(1.0f);
  auto input_value = Ort::Value::CreateTensor<float>(
      Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeCPU),
      input.data(), input.size(), input_shape.data(), input_shape.size());
  constexpr const char* input_names[]{"input_x"};
  constexpr const char* output_names[]{"output"};

#if !defined(USE_EXTERNAL_DAWN) && !defined(BUILD_DAWN_SHARED_LIBRARY) && GTEST_HAS_DEATH_TEST
  // Use a death test so replacing the global Dawn proc table is isolated from other tests.
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  ASSERT_EXIT(
      ([&]() {
        // Count the two 16-byte LoRA adapter uploads ({4, 1} and {1, 4} float32 tensors) to
        // storage buffers across both WebGPU upload paths: single-input queueWriteBuffer and
        // batched MapWrite staging CopyBufferToBuffer. Filtering on 16-byte storage targets
        // excludes input_x (64 bytes), shader uniform writes (non-Storage), and readbacks.
        constexpr uint64_t kAdapterParamBytes = 4 * sizeof(float);
        static std::atomic<size_t> adapter_uploads{0};
        static DawnProcTable orig_procs{};
        orig_procs = dawn::native::GetProcs();
        auto procs = orig_procs;
        procs.queueWriteBuffer = [](WGPUQueue queue, WGPUBuffer buffer, uint64_t bufferOffset,
                                    const void* data, size_t size) {
          if (size == kAdapterParamBytes &&
              (orig_procs.bufferGetUsage(buffer) & WGPUBufferUsage_Storage) != 0) {
            adapter_uploads.fetch_add(1, std::memory_order_relaxed);
          }
          orig_procs.queueWriteBuffer(queue, buffer, bufferOffset, data, size);
        };
        procs.commandEncoderCopyBufferToBuffer = [](WGPUCommandEncoder encoder, WGPUBuffer source,
                                                    uint64_t sourceOffset, WGPUBuffer destination,
                                                    uint64_t destinationOffset, uint64_t size) {
          if (size == kAdapterParamBytes &&
              (orig_procs.bufferGetUsage(source) & WGPUBufferUsage_MapWrite) != 0 &&
              (orig_procs.bufferGetUsage(destination) & WGPUBufferUsage_Storage) != 0) {
            adapter_uploads.fetch_add(1, std::memory_order_relaxed);
          }
          orig_procs.commandEncoderCopyBufferToBuffer(encoder, source, sourceOffset, destination,
                                                      destinationOffset, size);
        };
        dawnProcSetProcs(&procs);

        auto measure_two_runs = [&](bool disable_cache, size_t& run1_uploads, size_t& run2_uploads) -> int {
          Ort::SessionOptions session_options;
          session_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1");
          if (disable_cache) {
            session_options.AddConfigEntry(kOrtSessionOptionsConfigDisableLoraInputCache, "1");
          }
          session_options.AppendExecutionProvider_V2(
              *ort_env, {webgpu_device},
              {{"dawnProcTable", std::to_string(reinterpret_cast<uintptr_t>(&procs))}});
          Ort::Session session(*ort_env, ORT_TSTR("testdata/lora/two_params_lora_model.onnx"), session_options);

          Ort::RunOptions run_options;
          run_options.AddActiveLoraAdapter(adapter);

          adapter_uploads.store(0, std::memory_order_relaxed);
          auto out1 = session.Run(run_options, input_names, &input_value, 1, output_names, 1);
          run1_uploads = adapter_uploads.load(std::memory_order_relaxed);
          if (std::abs(out1[0].GetTensorData<float>()[0] - 154.0f) > 0.06f) {
            std::fprintf(stderr, "Unexpected run1 output: %f\n", out1[0].GetTensorData<float>()[0]);
            return 1;
          }

          adapter_uploads.store(0, std::memory_order_relaxed);
          auto out2 = session.Run(run_options, input_names, &input_value, 1, output_names, 1);
          run2_uploads = adapter_uploads.load(std::memory_order_relaxed);
          if (std::abs(out2[0].GetTensorData<float>()[0] - 154.0f) > 0.06f) {
            std::fprintf(stderr, "Unexpected run2 output: %f\n", out2[0].GetTensorData<float>()[0]);
            return 2;
          }
          return 0;
        };

        // With caching enabled: run 1 uploads both 16-byte LoRA tensors (2); run 2 uploads 0.
        size_t cached_run1 = 0, cached_run2 = 0;
        if (int rc = measure_two_runs(/*disable_cache=*/false, cached_run1, cached_run2); rc != 0) {
          std::_Exit(rc);
        }
        if (cached_run1 != 2 || cached_run2 != 0) {
          std::fprintf(stderr, "Expected cached WebGPU plugin adapter uploads 2 then 0, got %zu then %zu\n",
                       cached_run1, cached_run2);
          std::_Exit(3);
        }

        // Control check with caching disabled: both runs must upload both 16-byte LoRA tensors (2 then 2).
        size_t uncached_run1 = 0, uncached_run2 = 0;
        if (int rc = measure_two_runs(/*disable_cache=*/true, uncached_run1, uncached_run2); rc != 0) {
          std::_Exit(rc + 10);
        }
        if (uncached_run1 != 2 || uncached_run2 != 2) {
          std::fprintf(stderr, "Expected uncached WebGPU plugin adapter uploads 2 then 2, got %zu then %zu\n",
                       uncached_run1, uncached_run2);
          std::_Exit(4);
        }

        std::fputs("WebGPU plugin reused cached LoRA uploads\n", stderr);
        std::_Exit(0);
      })(),
      ::testing::ExitedWithCode(0), "WebGPU plugin reused cached LoRA uploads");
#else
  Ort::SessionOptions session_options;
  session_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1");
  session_options.AppendExecutionProvider_V2(*ort_env, {webgpu_device}, Ort::KeyValuePairs{});
  Ort::Session session(*ort_env, ORT_TSTR("testdata/lora/two_params_lora_model.onnx"), session_options);

  Ort::RunOptions run_options;
  run_options.AddActiveLoraAdapter(adapter);
  auto out1 = session.Run(run_options, input_names, &input_value, 1, output_names, 1);
  auto out2 = session.Run(run_options, input_names, &input_value, 1, output_names, 1);
  EXPECT_NEAR(out1[0].GetTensorData<float>()[0], 154.0f, 0.06f);
  EXPECT_NEAR(out2[0].GetTensorData<float>()[0], 154.0f, 0.06f);
#endif
}
#endif

#ifdef USE_CUDA
TEST(LoraAdapterTest, VerifyDeviceCopy) {
  auto cpu_ep = DefaultCpuExecutionProvider();
  auto cpu_allocator = cpu_ep->CreatePreferredAllocators()[0];
  auto cuda_ep = DefaultCudaExecutionProvider();
  auto cuda_allocator = cuda_ep->CreatePreferredAllocators()[0];

  auto gpu_transfer = cuda_ep->GetDataTransfer();

  auto test_params = GenerateTestParameters<float>()();
  lora::LoraAdapter adapter(std::move(cuda_allocator));
  adapter.Load(std::move(test_params));

  auto [begin, end] = adapter.GetParamIterators();
  for (; begin != end; ++begin) {
    const auto& [_, param] = *begin;
    const auto& tensor_device = param.GetDeviceOrMapped().Get<Tensor>();
    const auto& mem_info = tensor_device.Location();
    ASSERT_EQ(mem_info.device.Type(), OrtDevice::GPU);
    ASSERT_EQ(mem_info.device.Vendor(), OrtDevice::VendorIds::NVIDIA);

    const auto& tensor_cpu = param.GetMapped().Get<Tensor>();
    ASSERT_EQ(tensor_cpu.Shape().Size(), tensor_device.Shape().Size());

    Tensor copy(tensor_cpu.DataType(), tensor_cpu.Shape(), cpu_allocator);
    ASSERT_TRUE(gpu_transfer->CanCopy(tensor_device.Location().device,
                                      copy.Location().device));
    ASSERT_STATUS_OK(gpu_transfer->CopyTensor(tensor_device, copy));

    auto expected_span = tensor_cpu.DataAsSpan<float>();
    auto copy_span = copy.DataAsSpan<float>();

    ASSERT_EQ(expected_span, copy_span);
  }
}
#endif
}  // namespace test
}  // namespace onnxruntime
