// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "core/session/plugin_ep/ep_plugin_provider_interfaces.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <optional>
#include <string>

#include "gsl/gsl"
#include "gtest/gtest.h"

#include "core/common/logging/sinks/file_sink.h"
#include "core/common/path_string.h"
#include "core/framework/config_options.h"
#include "core/framework/data_types.h"
#include "core/framework/kernel_def_builder.h"
#include "core/framework/op_kernel.h"
#include "core/framework/plugin_data_transfer.h"
#include "core/framework/resource_accountant.h"
#include "core/framework/stream_handles.h"
#include "core/graph/constants.h"
#include "core/graph/graph_viewer.h"
#include "core/graph/model.h"
#include "core/optimizer/graph_optimizer_registry.h"
#include "core/session/abi_devices.h"
#include "core/session/onnxruntime_ep_device_ep_metadata_keys.h"
#include "core/session/onnxruntime_cxx_api.h"
#include "core/session/onnxruntime_session_options_config_keys.h"
#include "core/session/plugin_ep/ep_allocator_utils.h"
#include "test/capturing_sink.h"
#include "test/util/include/api_asserts.h"
#include "test/util/include/asserts.h"
#include "test/util/include/file_util.h"
#include "test/util/include/test_environment.h"

namespace onnxruntime::test {

namespace {

struct OpaqueValueCallbackState {
  int created = 0;
  int released = 0;
};

void* ORT_API_CALL CreateOpaqueValue(void* user_data) {
  auto& state = *static_cast<OpaqueValueCallbackState*>(user_data);
  ++state.created;
  return new int(42);
}

void* ORT_API_CALL CreateNullOpaqueValue(void* /*user_data*/) { return nullptr; }

void ORT_API_CALL ReleaseOpaqueValue(void* user_data, void* value) {
  auto& state = *static_cast<OpaqueValueCallbackState*>(user_data);
  ++state.released;
  delete static_cast<int*>(value);
}

class TestOpaqueKernelContext final : public OpKernelContext {
 public:
  TestOpaqueKernelContext(const NonTensorTypeBase* type, const logging::Logger& logger)
      : OpKernelContext(nullptr, logger, nullptr), type_(type) {
    ORT_THROW_IF_ERROR(type_->CreateOrtValue(input_));
    ORT_THROW_IF_ERROR(type_->CreateOrtValue(output_));
  }

  int InputCount() const override { return 1; }
  int OutputCount() const override { return 1; }
  MLDataType InputType(int /*index*/) const override { return type_; }
  MLDataType OutputType(int /*index*/) const override { return type_; }

 protected:
  const OrtValue* GetInputMLValue(int /*index*/) const override { return &input_; }
  OrtValue* GetOrCreateOutputMLValue(int /*index*/) override { return &output_; }
  Status TryGetOrCreateOutputMLValue(int /*index*/, OrtValue*& value) override {
    value = &output_;
    return Status::OK();
  }

 private:
  const NonTensorTypeBase* type_;
  OrtValue input_;
  OrtValue output_;
};

}  // namespace

// Helper class to access public ORT APIs.
struct ApiPtrs {
  ApiPtrs() : ort_api{::OrtGetApiBase()->GetApi(ORT_API_VERSION)},
              ep_api{ort_api->GetEpApi()} {
  }

  const gsl::not_null<const ::OrtApi*> ort_api;
  const gsl::not_null<const ::OrtEpApi*> ep_api;
};

static void CheckStringInFile(const PathString& filename, const std::string& look_for) {
  std::ifstream ifs{filename};
  ASSERT_TRUE(ifs);
  std::string content(std::istreambuf_iterator<char>{ifs},
                      std::istreambuf_iterator<char>{});

  EXPECT_NE(content.find(look_for), std::string::npos);
}

static void CheckFileIsEmpty(const PathString& filename) {
  std::ifstream ifs{filename};
  ASSERT_TRUE(ifs);
  std::string content(std::istreambuf_iterator<char>{ifs},
                      std::istreambuf_iterator<char>{});

  EXPECT_TRUE(content.empty());
}

// Normally, a plugin EP would be implemented in a separate library.
// The `test_plugin_ep` namespace contains a local implementation intended for unit testing.
namespace test_plugin_ep {

struct TestOrtEp : ::OrtEp, ApiPtrs {
  TestOrtEp() : ::OrtEp{}, ApiPtrs{} {
    ort_version_supported = ORT_API_VERSION;

    GetName = GetNameImpl;

    // Individual tests should fill out the other function pointers as needed.
  }

  static const char* ORT_API_CALL GetNameImpl(const OrtEp* /*this_ptr*/) noexcept {
    constexpr const char* ep_name = "TestOrtEp";
    return ep_name;
  }

  // OrtMemoryDevice returned by GetDefaultMemoryDeviceImpl. nullptr means "defer to ORT".
  const OrtMemoryDevice* test_default_memory_device = nullptr;
  mutable std::atomic<int> get_default_memory_device_call_count{0};
  int requested_stream_device_id = -1;

  static OrtStatus* ORT_API_CALL GetDefaultMemoryDeviceImpl(const OrtEp* this_ptr,
                                                            const OrtMemoryDevice** device) noexcept {
    const auto* test_ep = static_cast<const TestOrtEp*>(this_ptr);
    test_ep->get_default_memory_device_call_count.fetch_add(1, std::memory_order_relaxed);
    *device = test_ep->test_default_memory_device;
    return nullptr;
  }
};

// This factory doesn't do anything other than implement ReleaseEp().
// It is only used to create the UniqueOrtEp that is required by PluginExecutionProvider.
struct TestOrtEpFactory : ::OrtEpFactory {
  TestOrtEpFactory() : ::OrtEpFactory{} {
    ort_version_supported = ORT_API_VERSION;
    ReleaseEp = ReleaseEpImpl;
  }

  static void ORT_API_CALL ReleaseEpImpl(::OrtEpFactory* /*this_ptr*/, OrtEp* ep) noexcept {
    delete static_cast<TestOrtEp*>(ep);
  }
};

static TestOrtEpFactory g_test_ort_ep_factory{};

std::unique_ptr<OrtHardwareDevice> MakeTestOrtHardwareDevice(OrtHardwareDeviceType type) {
  auto hw_device = std::make_unique<OrtHardwareDevice>();
  hw_device->type = type;
  hw_device->vendor_id = 0xBE57;
  hw_device->device_id = 0;
  hw_device->vendor = "Contoso";
  return hw_device;
}

std::unique_ptr<OrtEpDevice> MakeTestOrtEpDevice(const OrtHardwareDevice* hardware_device,
                                                 OrtEpFactory& ep_factory,
                                                 const OrtMemoryInfo* device_memory_info,
                                                 const OrtMemoryInfo* host_accessible_memory_info) {
  auto ep_device = std::make_unique<OrtEpDevice>();
  ep_device->ep_name = "TestOrtEp";
  ep_device->ep_vendor = "Contoso";
  ep_device->device = hardware_device;
  ep_device->ep_factory = &ep_factory;
  ep_device->device_memory_info = device_memory_info;
  ep_device->host_accessible_memory_info = host_accessible_memory_info;
  return ep_device;
}

std::unique_ptr<OrtEpDevice> MakeTestOrtEpDevice(const OrtHardwareDevice* hardware_device,
                                                 const OrtMemoryInfo* device_memory_info = nullptr,
                                                 const OrtMemoryInfo* host_accessible_memory_info = nullptr) {
  return MakeTestOrtEpDevice(hardware_device, g_test_ort_ep_factory, device_memory_info, host_accessible_memory_info);
}

OrtDevice MakeTestOrtDevice(OrtDevice::DeviceType device_type, OrtDevice::MemoryType memory_type) {
  return OrtDevice(device_type, memory_type, /*vendor_id*/ 0xBE57, /*device_id*/ 0, /*alignment*/ 16);
}

struct MakeTestOrtEpResult {
  std::unique_ptr<IExecutionProvider> ep;  // the IExecutionProvider wrapping the TestOrtEp
  gsl::not_null<TestOrtEp*> ort_ep;        // the wrapped TestOrtEp, owned by `ep`
};

// Creates an IExecutionProvider that wraps a TestOrtEp.
// The TestOrtEp is also exposed so that tests can manipulate its function pointers directly.
// `setup` runs on the raw TestOrtEp before PluginExecutionProvider is constructed --
// callbacks consulted at construction time (e.g., GetDefaultMemoryDevice seeding
// default_device_) must be configured here.
// `session_options` defaults to empty session options; pass entries to exercise the host's session config handling.
MakeTestOrtEpResult MakeTestOrtEp(OrtEpFactory& ep_factory,
                                  std::vector<const OrtEpDevice*> ep_devices,
                                  std::function<void(TestOrtEp&)> setup = nullptr,
                                  const Ort::SessionOptions* session_options = nullptr) {
  // Default OrtHardwareDevice and OrtEpDevice used if the caller does not explicitly provide ep_devices.
  static std::unique_ptr<OrtHardwareDevice> ort_hw_device = MakeTestOrtHardwareDevice(OrtHardwareDeviceType_CPU);
  static std::unique_ptr<OrtEpDevice> ort_ep_device = MakeTestOrtEpDevice(ort_hw_device.get());

  auto ort_ep_raw = std::make_unique<TestOrtEp>().release();
  auto ort_ep = UniqueOrtEp(ort_ep_raw, OrtEpDeleter{ep_factory});
  if (setup) {
    setup(*ort_ep_raw);
  }
  const Ort::SessionOptions default_session_options{};
  const Ort::SessionOptions& ort_session_options = session_options != nullptr ? *session_options
                                                                              : default_session_options;

  if (ep_devices.empty()) {
    ep_devices.push_back(ort_ep_device.get());
  }

  auto& logging_manager = DefaultLoggingManager();
  auto ep = std::make_unique<PluginExecutionProvider>(std::move(ort_ep),
                                                      *static_cast<const OrtSessionOptions*>(ort_session_options),
                                                      ep_factory,
                                                      ep_devices,
                                                      /*kernel_registry*/ nullptr,
                                                      logging_manager.DefaultLogger());

  auto result = MakeTestOrtEpResult{std::move(ep), ort_ep_raw};
  return result;
}

MakeTestOrtEpResult MakeTestOrtEp(std::vector<const OrtEpDevice*> ep_devices = {},
                                  std::function<void(TestOrtEp&)> setup = nullptr) {
  return MakeTestOrtEp(g_test_ort_ep_factory, std::move(ep_devices), std::move(setup));
}

using LookUpKernelFunc = std::function<const KernelCreateInfo*(const Node&)>;

class MockKernelLookup : public IExecutionProvider::IKernelLookup {
 public:
  explicit MockKernelLookup(LookUpKernelFunc lookup = nullptr) : lookup_{lookup} {}

  const KernelCreateInfo* LookUpKernel(const Node& node) const override {
    return lookup_ != nullptr ? lookup_(node) : nullptr;
  }

 private:
  LookUpKernelFunc lookup_ = nullptr;
};

const OrtLogger& GetDefaultOrtLogger() {
  const auto& logger = DefaultLoggingManager().DefaultLogger();
  return *reinterpret_cast<const OrtLogger*>(&logger);
}

// Test OrtEpFactory that creates a caller-provided OrtEp and tracks ReleaseEp calls.
// Used to test PluginExecutionProviderFactory creation and sanity-check behavior.
struct TestOrtEpFactoryForCreateProvider : ::OrtEpFactory {
  TestOrtEpFactoryForCreateProvider() : ::OrtEpFactory{} {
    ort_version_supported = ORT_API_VERSION;
    GetName = GetNameImpl;
    CreateEp = CreateEpImpl;
    ReleaseEp = ReleaseEpImpl;
  }

  void SetNextEp(std::unique_ptr<TestOrtEp> ep) {
    next_ep_ = std::move(ep);
  }

  static const char* ORT_API_CALL GetNameImpl(const OrtEpFactory* /*this_ptr*/) noexcept {
    return "TestOrtEp";
  }

  static OrtStatus* ORT_API_CALL CreateEpImpl(OrtEpFactory* this_ptr,
                                              const OrtHardwareDevice* const* /*hw_devices*/,
                                              const OrtKeyValuePairs* const* /*ep_metadata*/,
                                              size_t /*num_devices*/,
                                              const OrtSessionOptions* /*session_options*/,
                                              const OrtLogger* /*logger*/,
                                              OrtEp** ep_out) noexcept {
    auto& self = *static_cast<TestOrtEpFactoryForCreateProvider*>(this_ptr);
    *ep_out = self.next_ep_.release();
    return nullptr;
  }

  static void ORT_API_CALL ReleaseEpImpl(OrtEpFactory* this_ptr, OrtEp* ep) noexcept {
    auto& self = *static_cast<TestOrtEpFactoryForCreateProvider*>(this_ptr);
    ++self.release_ep_count_;
    delete static_cast<TestOrtEp*>(ep);
  }

  int GetReleaseEpCount() const {
    return release_ep_count_;
  }

 private:
  int release_ep_count_ = 0;
  std::unique_ptr<TestOrtEp> next_ep_;
};

// Test context for PluginExecutionProviderFactory creation tests.
struct CreateProviderTestContext {
  CreateProviderTestContext()
      : hw_device(MakeTestOrtHardwareDevice(OrtHardwareDeviceType_CPU)),
        ep_device(MakeTestOrtEpDevice(hw_device.get(), ep_factory,
                                      /*device_memory_info*/ nullptr,
                                      /*host_accessible_memory_info*/ nullptr)),
        ep_devices{ep_device.get()},
        provider_factory(ep_factory, ep_devices) {
  }

  Status Create(std::unique_ptr<PluginExecutionProvider>& plugin_ep_out) {
    Ort::SessionOptions session_options;
    return provider_factory.CreatePluginExecutionProvider(*static_cast<const OrtSessionOptions*>(session_options),
                                                          GetDefaultOrtLogger(), plugin_ep_out);
  }

  TestOrtEpFactoryForCreateProvider ep_factory;
  std::unique_ptr<OrtHardwareDevice> hw_device;
  std::unique_ptr<OrtEpDevice> ep_device;
  std::vector<const OrtEpDevice*> ep_devices;
  PluginExecutionProviderFactory provider_factory;
};

}  // namespace test_plugin_ep

TEST(PluginExecutionProviderFactoryTest, CreatePluginExecutionProviderFailsWithNullGetNamePointer) {
  test_plugin_ep::CreateProviderTestContext context;

  auto ort_ep = std::make_unique<test_plugin_ep::TestOrtEp>();
  ort_ep->GetName = nullptr;
  context.ep_factory.SetNextEp(std::move(ort_ep));

  std::unique_ptr<PluginExecutionProvider> plugin_ep;
  const Status status = context.Create(plugin_ep);

  ASSERT_FALSE(status.IsOK());
  EXPECT_THAT(status.ErrorMessage(), ::testing::HasSubstr("null GetName function pointer"));
  EXPECT_EQ(context.ep_factory.GetReleaseEpCount(), 1);
}

TEST(PluginExecutionProviderFactoryTest, CreatePluginExecutionProviderFailsWhenGetNameReturnsNull) {
  test_plugin_ep::CreateProviderTestContext context;

  auto ort_ep = std::make_unique<test_plugin_ep::TestOrtEp>();
  ort_ep->GetName = [](const OrtEp* /*this_ptr*/) noexcept -> const char* {
    return nullptr;
  };
  context.ep_factory.SetNextEp(std::move(ort_ep));

  std::unique_ptr<PluginExecutionProvider> plugin_ep;
  const Status status = context.Create(plugin_ep);

  ASSERT_FALSE(status.IsOK());
  EXPECT_THAT(status.ErrorMessage(), ::testing::HasSubstr("GetName function returned null"));
  EXPECT_EQ(context.ep_factory.GetReleaseEpCount(), 1);
}

TEST(PluginExecutionProviderFactoryTest, CreatePluginExecutionProviderFailsForTooLowVersion) {
  test_plugin_ep::CreateProviderTestContext context;

  auto ort_ep = std::make_unique<test_plugin_ep::TestOrtEp>();
  ort_ep->ort_version_supported = 0;
  context.ep_factory.SetNextEp(std::move(ort_ep));

  std::unique_ptr<PluginExecutionProvider> plugin_ep;
  const Status status = context.Create(plugin_ep);

  ASSERT_FALSE(status.IsOK());
  EXPECT_THAT(status.ErrorMessage(), ::testing::HasSubstr("invalid ort_version_supported"));
  EXPECT_EQ(context.ep_factory.GetReleaseEpCount(), 1);
}

// Test that the "all_or_external_only" value is only recognized in the "weightless_supported_modes" EP metadata entry.
// The older "weightless_support" entry only allows the values defined in version 1.29, so a mode selected with
// "ep.enable_weightless_mode" is rejected before the EP is created.
TEST(PluginExecutionProviderFactoryTest, CreatePluginExecutionProvider_WeightlessAggregateValueOnlyInNewMetadataKey) {
  auto create = [](const char* metadata_key) -> Status {
    test_plugin_ep::CreateProviderTestContext context;
    context.ep_device->ep_metadata.Add(metadata_key, "all_or_external_only");
    context.ep_factory.SetNextEp(std::make_unique<test_plugin_ep::TestOrtEp>());

    Ort::SessionOptions session_options;
    session_options.AddConfigEntry(kOrtSessionOptionEpEnableWeightlessMode, "2");

    std::unique_ptr<PluginExecutionProvider> plugin_ep;
    return context.provider_factory.CreatePluginExecutionProvider(
        *static_cast<const OrtSessionOptions*>(session_options), test_plugin_ep::GetDefaultOrtLogger(), plugin_ep);
  };

  ASSERT_STATUS_OK(create(kOrtEpDevice_EpMetadataKey_WeightlessSupportedModes));

  Status status = create(kOrtEpDevice_EpMetadataKey_WeightlessSupport);
  ASSERT_FALSE(status.IsOK());
  EXPECT_EQ(status.Code(), common::EP_FAIL);
  EXPECT_THAT(status.ErrorMessage(), ::testing::HasSubstr("EP metadata 'weightless_support' = "
                                                          "'all_or_external_only', which is not recognized"));
}

TEST(PluginExecutionProviderFactoryTest, CreatePluginExecutionProviderAcceptsHighVersion) {
  test_plugin_ep::CreateProviderTestContext context;

  auto ort_ep = std::make_unique<test_plugin_ep::TestOrtEp>();
  ort_ep->ort_version_supported = ORT_API_VERSION + 1;
  context.ep_factory.SetNextEp(std::move(ort_ep));

  std::unique_ptr<PluginExecutionProvider> plugin_ep;

  ASSERT_STATUS_OK(context.Create(plugin_ep));
  ASSERT_NE(plugin_ep, nullptr);

  EXPECT_EQ(context.ep_factory.GetReleaseEpCount(), 0);

  plugin_ep.reset();
  EXPECT_EQ(context.ep_factory.GetReleaseEpCount(), 1);
}

TEST(PluginExecutionProviderTest, GetPreferredLayout) {
  auto [ep, ort_ep] = test_plugin_ep::MakeTestOrtEp();

  {
    ort_ep->GetPreferredDataLayout = nullptr;
    ASSERT_EQ(ep->GetPreferredLayout(), DataLayout::NCHW);
  }

  {
    auto prefer_nhwc_fn = [](OrtEp* /*this_ptr*/, OrtEpDataLayout* preferred_data_layout) noexcept -> ::OrtStatus* {
      *preferred_data_layout = OrtEpDataLayout::OrtEpDataLayout_NCHW;
      return nullptr;
    };
    ort_ep->GetPreferredDataLayout = prefer_nhwc_fn;
    ASSERT_EQ(ep->GetPreferredLayout(), DataLayout::NCHW);
  }

#if !defined(ORT_NO_EXCEPTIONS)
  {
    auto invalid_layout_fn = [](OrtEp* /*this_ptr*/, OrtEpDataLayout* preferred_data_layout) noexcept -> ::OrtStatus* {
      *preferred_data_layout = static_cast<OrtEpDataLayout>(-1);
      return nullptr;
    };
    ort_ep->GetPreferredDataLayout = invalid_layout_fn;
    ASSERT_THROW(ep->GetPreferredLayout(), OnnxRuntimeException);
  }

  {
    auto failing_fn = [](OrtEp* this_ptr, OrtEpDataLayout* /*preferred_data_layout*/) noexcept -> ::OrtStatus* {
      auto* test_ort_ep = static_cast<test_plugin_ep::TestOrtEp*>(this_ptr);
      return test_ort_ep->ort_api->CreateStatus(OrtErrorCode::ORT_FAIL, "I can't decide what data layout I prefer.");
    };
    ort_ep->GetPreferredDataLayout = failing_fn;
    ASSERT_THROW(ep->GetPreferredLayout(), OnnxRuntimeException);
  }
#endif  // !defined(ORT_NO_EXCEPTIONS)
}

TEST(PluginExecutionProviderTest, ShouldConvertDataLayoutForOp) {
  auto [ep, ort_ep] = test_plugin_ep::MakeTestOrtEp();

  {
    ort_ep->ShouldConvertDataLayoutForOp = nullptr;
    ASSERT_EQ(ep->ShouldConvertDataLayoutForOp("", "Conv", DataLayout::NHWC), std::nullopt);
  }

  {
    auto custom_nhwc_op_determination_fn = [](OrtEp* /*this_ptr*/,
                                              const char* /*node_domain*/,
                                              const char* node_op_type,
                                              OrtEpDataLayout target_data_layout,
                                              int* should_convert) noexcept -> ::OrtStatus* {
      EXPECT_EQ(target_data_layout, OrtEpDataLayout::OrtEpDataLayout_NHWC);

      if (node_op_type == std::string_view{"Conv"}) {
        *should_convert = 1;
      } else if (node_op_type == std::string_view{"BatchNormalization"}) {
        *should_convert = 0;
      } else {
        *should_convert = -1;
      }
      return nullptr;
    };
    ort_ep->ShouldConvertDataLayoutForOp = custom_nhwc_op_determination_fn;

    std::optional<bool> should_convert{};

    should_convert = ep->ShouldConvertDataLayoutForOp("", "Conv", DataLayout::NHWC);
    ASSERT_NE(should_convert, std::nullopt);
    ASSERT_EQ(*should_convert, true);

    should_convert = ep->ShouldConvertDataLayoutForOp("", "BatchNormalization", DataLayout::NHWC);
    ASSERT_NE(should_convert, std::nullopt);
    ASSERT_EQ(*should_convert, false);

    should_convert = ep->ShouldConvertDataLayoutForOp("", "GridSample", DataLayout::NHWC);
    ASSERT_EQ(should_convert, std::nullopt);
  }

#if !defined(ORT_NO_EXCEPTIONS)
  {
    auto failing_fn = [](OrtEp* this_ptr,
                         const char* /*node_domain*/,
                         const char* /*node_op_type*/,
                         OrtEpDataLayout /*target_data_layout*/,
                         int* /*should_convert*/) noexcept -> ::OrtStatus* {
      auto* test_ort_ep = static_cast<test_plugin_ep::TestOrtEp*>(this_ptr);
      return test_ort_ep->ort_api->CreateStatus(OrtErrorCode::ORT_FAIL,
                                                "To convert to NHWC or not to convert to NHWC...");
    };
    ort_ep->ShouldConvertDataLayoutForOp = failing_fn;
    ASSERT_THROW(ep->ShouldConvertDataLayoutForOp("", "Conv", DataLayout::NHWC), OnnxRuntimeException);
  }
#endif  // !defined(ORT_NO_EXCEPTIONS)
}

TEST(PluginExecutionProviderTest, InferOrtDeviceFromDeviceMemoryInfo) {
  // 1 OrtEpDevice without a device_memory_info.
  // PluginExecutionProvider should decide to use a default OrtDevice.
  {
    auto ort_hw_device = test_plugin_ep::MakeTestOrtHardwareDevice(OrtHardwareDeviceType_CPU);
    auto ort_ep_device = test_plugin_ep::MakeTestOrtEpDevice(ort_hw_device.get());
    std::vector<const OrtEpDevice*> ep_devices{ort_ep_device.get()};

    auto [ep, ort_ep] = test_plugin_ep::MakeTestOrtEp(ep_devices);
    ASSERT_EQ(ep->GetOrtDeviceByMemType(OrtMemTypeDefault), OrtDevice());
  }

  // 1 OrtEpDevice with a device_memory_info.
  // PluginExecutionProvider should decide to use the OrtDevice from the device_memory_info.
  {
    auto ort_device = test_plugin_ep::MakeTestOrtDevice(OrtDevice::GPU, OrtDevice::MemType::DEFAULT);
    auto ort_memory_info = std::make_unique<OrtMemoryInfo>("TestOrtEp GPU", OrtAllocatorType::OrtDeviceAllocator,
                                                           ort_device, OrtMemTypeDefault);

    auto ort_hw_device = test_plugin_ep::MakeTestOrtHardwareDevice(OrtHardwareDeviceType_GPU);
    auto ort_ep_device = test_plugin_ep::MakeTestOrtEpDevice(ort_hw_device.get(),
                                                             /*device_memory_info*/ ort_memory_info.get());
    std::vector<const OrtEpDevice*> ep_devices{ort_ep_device.get()};

    auto [ep, ort_ep] = test_plugin_ep::MakeTestOrtEp(ep_devices);
    ASSERT_EQ(ep->GetOrtDeviceByMemType(OrtMemTypeDefault), ort_device);
  }

  // 2 OrtEpDevice instances with the same device_memory_info.
  // PluginExecutionProvider should decide to use the OrtDevice from the device_memory_info.
  {
    auto ort_device = test_plugin_ep::MakeTestOrtDevice(OrtDevice::CPU, OrtDevice::MemType::DEFAULT);
    auto ort_memory_info = std::make_unique<OrtMemoryInfo>("TestOrtEp CPU", OrtAllocatorType::OrtDeviceAllocator,
                                                           ort_device, OrtMemTypeDefault);

    auto ort_hw_device_gpu = test_plugin_ep::MakeTestOrtHardwareDevice(OrtHardwareDeviceType_GPU);
    auto ort_hw_device_npu = test_plugin_ep::MakeTestOrtHardwareDevice(OrtHardwareDeviceType_NPU);
    auto ort_ep_device_gpu = test_plugin_ep::MakeTestOrtEpDevice(ort_hw_device_gpu.get(), ort_memory_info.get());
    auto ort_ep_device_npu = test_plugin_ep::MakeTestOrtEpDevice(ort_hw_device_npu.get(), ort_memory_info.get());
    std::vector<const OrtEpDevice*> ep_devices{ort_ep_device_gpu.get(), ort_ep_device_npu.get()};

    auto [ep, ort_ep] = test_plugin_ep::MakeTestOrtEp(ep_devices);
    ASSERT_EQ(ep->GetOrtDeviceByMemType(OrtMemTypeDefault), ort_device);
  }

  // 2 OrtEpDevice instances with the different (but equivalent) device_memory_info pointers.
  // PluginExecutionProvider should decide to use a OrtDevice that is equal to the devices used by both
  // device_memory_info pointers.
  {
    auto ort_device = test_plugin_ep::MakeTestOrtDevice(OrtDevice::CPU, OrtDevice::MemType::DEFAULT);
    auto ort_memory_info_0 = std::make_unique<OrtMemoryInfo>("TestOrtEp CPU", OrtAllocatorType::OrtDeviceAllocator,
                                                             ort_device, OrtMemTypeDefault);
    auto ort_memory_info_1 = std::make_unique<OrtMemoryInfo>("TestOrtEp CPU", OrtAllocatorType::OrtDeviceAllocator,
                                                             ort_device, OrtMemTypeDefault);

    auto ort_hw_device_gpu = test_plugin_ep::MakeTestOrtHardwareDevice(OrtHardwareDeviceType_GPU);
    auto ort_hw_device_npu = test_plugin_ep::MakeTestOrtHardwareDevice(OrtHardwareDeviceType_NPU);
    auto ort_ep_device_gpu = test_plugin_ep::MakeTestOrtEpDevice(ort_hw_device_gpu.get(), ort_memory_info_0.get());
    auto ort_ep_device_npu = test_plugin_ep::MakeTestOrtEpDevice(ort_hw_device_npu.get(), ort_memory_info_1.get());
    std::vector<const OrtEpDevice*> ep_devices{ort_ep_device_gpu.get(), ort_ep_device_npu.get()};

    auto [ep, ort_ep] = test_plugin_ep::MakeTestOrtEp(ep_devices);
    ASSERT_EQ(ep->GetOrtDeviceByMemType(OrtMemTypeDefault), ort_device);
  }

  // 1 OrtEpDevice with only a host_accessible_memory_info.
  // PluginExecutionProvider should decide to use a default OrtDevice (cpu).
  {
    auto ort_device = test_plugin_ep::MakeTestOrtDevice(OrtDevice::GPU, OrtDevice::MemType::HOST_ACCESSIBLE);
    auto ort_memory_info = std::make_unique<OrtMemoryInfo>("TestOrtEp GPU", OrtAllocatorType::OrtDeviceAllocator,
                                                           ort_device, OrtMemTypeDefault);

    auto ort_hw_device = test_plugin_ep::MakeTestOrtHardwareDevice(OrtHardwareDeviceType_GPU);
    auto ort_ep_device = test_plugin_ep::MakeTestOrtEpDevice(ort_hw_device.get(),
                                                             /*device_memory_info*/ nullptr,
                                                             /*host_accessible_memory_info*/ ort_memory_info.get());
    std::vector<const OrtEpDevice*> ep_devices{ort_ep_device.get()};

    auto [ep, ort_ep] = test_plugin_ep::MakeTestOrtEp(ep_devices);
    ASSERT_EQ(ep->GetOrtDeviceByMemType(OrtMemTypeDefault), OrtDevice());
  }

  // 2 OrtEpDevice instances with DIFFERENT device_memory_info instances, no GetDefaultMemoryDevice.
  // PluginExecutionProvider falls back to the first OrtEpDevice's device_memory_info.
  {
    auto ort_device_gpu = test_plugin_ep::MakeTestOrtDevice(OrtDevice::GPU, OrtDevice::MemType::DEFAULT);
    auto ort_memory_info_gpu = std::make_unique<OrtMemoryInfo>("TestOrtEp GPU", OrtAllocatorType::OrtDeviceAllocator,
                                                               ort_device_gpu, OrtMemTypeDefault);

    auto ort_device_npu = test_plugin_ep::MakeTestOrtDevice(OrtDevice::NPU, OrtDevice::MemType::DEFAULT);
    auto ort_memory_info_npu = std::make_unique<OrtMemoryInfo>("TestOrtEp NPU", OrtAllocatorType::OrtDeviceAllocator,
                                                               ort_device_npu, OrtMemTypeDefault);

    auto ort_hw_device_gpu = test_plugin_ep::MakeTestOrtHardwareDevice(OrtHardwareDeviceType_GPU);
    auto ort_hw_device_npu = test_plugin_ep::MakeTestOrtHardwareDevice(OrtHardwareDeviceType_NPU);
    auto ort_ep_device_gpu = test_plugin_ep::MakeTestOrtEpDevice(ort_hw_device_gpu.get(), ort_memory_info_gpu.get());
    auto ort_ep_device_npu = test_plugin_ep::MakeTestOrtEpDevice(ort_hw_device_npu.get(), ort_memory_info_npu.get());
    std::vector<const OrtEpDevice*> ep_devices{ort_ep_device_gpu.get(), ort_ep_device_npu.get()};

    auto [ep, ort_ep] = test_plugin_ep::MakeTestOrtEp(ep_devices);
    ASSERT_EQ(ep->GetOrtDeviceByMemType(OrtMemTypeDefault), ort_device_gpu);
  }
}

// When the EP implements GetDefaultMemoryDevice, the result seeds default_device_ at
// construction and is returned by GetOrtDeviceByMemType(OrtMemTypeDefault) at runtime.
TEST(PluginExecutionProviderTest, GetDefaultMemoryDevice_SeedsDefaultDevice) {
  auto ort_device = test_plugin_ep::MakeTestOrtDevice(OrtDevice::GPU, OrtDevice::MemType::HOST_ACCESSIBLE);

  // ep_device intentionally has no device_memory_info -- the legacy path would yield
  // OrtDevice() (plain CPU). The callback must override that.
  auto ort_hw_device = test_plugin_ep::MakeTestOrtHardwareDevice(OrtHardwareDeviceType_GPU);
  auto ort_ep_device = test_plugin_ep::MakeTestOrtEpDevice(ort_hw_device.get());
  std::vector<const OrtEpDevice*> ep_devices{ort_ep_device.get()};

  auto [ep, ort_ep] = test_plugin_ep::MakeTestOrtEp(ep_devices, [&](test_plugin_ep::TestOrtEp& test_ep) {
    test_ep.GetDefaultMemoryDevice = test_plugin_ep::TestOrtEp::GetDefaultMemoryDeviceImpl;
    test_ep.test_default_memory_device = static_cast<const OrtMemoryDevice*>(&ort_device);
  });

  ASSERT_EQ(ep->GetDevice(), ort_device);
  ASSERT_EQ(ep->GetOrtDeviceByMemType(OrtMemTypeDefault), ort_device);
  ASSERT_GE(ort_ep->get_default_memory_device_call_count.load(), 1);
}

TEST(PluginExecutionProviderTest, SessionStreamReceivesRequestedMemoryDevice) {
  struct StreamRegistry : IStreamCommandHandleRegistry {
    CreateStreamFn create_stream;
    WaitNotificationFn GetWaitHandle(const OrtDevice&, const OrtDevice&) const override { return {}; }
    CreateStreamFn GetCreateStreamFn(OrtDevice::DeviceType) const override { return create_stream; }
    void RegisterWaitFn(OrtDevice::DeviceType, OrtDevice::DeviceType, WaitNotificationFn) override {}
    void RegisterCreateStreamFn(OrtDevice::DeviceType, CreateStreamFn function) override {
      create_stream = std::move(function);
    }
  } registry;
  auto& factory = test_plugin_ep::g_test_ort_ep_factory;
  const auto original_is_stream_aware = factory.IsStreamAware;
  auto restore_factory = gsl::finally([&]() { factory.IsStreamAware = original_is_stream_aware; });
  factory.IsStreamAware = [](const OrtEpFactory*) noexcept { return true; };
  const auto advertised_device = test_plugin_ep::MakeTestOrtDevice(OrtDevice::GPU, OrtDevice::MemType::DEFAULT);
  const OrtMemoryInfo memory_info{"TestOrtEp GPU", OrtDeviceAllocator, advertised_device, OrtMemTypeDefault};
  auto hardware_device = test_plugin_ep::MakeTestOrtHardwareDevice(OrtHardwareDeviceType_GPU);
  auto ep_device = test_plugin_ep::MakeTestOrtEpDevice(hardware_device.get(), &memory_info);
  auto [ep, ort_ep] = test_plugin_ep::MakeTestOrtEp({ep_device.get()});
  ort_ep->CreateSyncStreamForDevice = [](OrtEp* this_ptr, const OrtMemoryDevice* device,
                                         OrtSyncStreamImpl** stream) noexcept -> OrtStatus* {
    auto* test_ep = static_cast<test_plugin_ep::TestOrtEp*>(this_ptr);
    test_ep->requested_stream_device_id = test_ep->ep_api->MemoryDevice_GetDeviceId(device);
    auto stream_impl = std::make_unique<OrtSyncStreamImpl>();
    stream_impl->ort_version_supported = ORT_API_VERSION;
    stream_impl->GetHandle = [](OrtSyncStreamImpl*) noexcept -> void* { return nullptr; };
    stream_impl->Release = [](OrtSyncStreamImpl* impl) noexcept { delete impl; };
    *stream = stream_impl.release();
    return nullptr;
  };
  AllocatorMap allocators;
  ep->RegisterStreamHandlers(registry, allocators);
  const auto create_stream = registry.GetCreateStreamFn(OrtDevice::GPU);
  ASSERT_TRUE(create_stream);
  const OrtDevice requested_device{OrtDevice::GPU, OrtDevice::MemType::DEFAULT, 0xBE57, 7};
  const auto stream = create_stream(requested_device);
  ASSERT_NE(stream, nullptr);
  EXPECT_EQ(ort_ep->requested_stream_device_id, 7);
}

// Version gate: ort_version_supported < 27 must bypass the callback. Without this guard
// ORT would call into a function pointer the EP didn't claim to support.
TEST(PluginExecutionProviderTest, GetDefaultMemoryDevice_VersionGateBypassesCallback) {
  auto callback_device = test_plugin_ep::MakeTestOrtDevice(OrtDevice::GPU, OrtDevice::MemType::DEFAULT);

  auto fallback_device = test_plugin_ep::MakeTestOrtDevice(OrtDevice::NPU, OrtDevice::MemType::DEFAULT);
  auto fallback_mem_info = std::make_unique<OrtMemoryInfo>("TestOrtEp NPU", OrtAllocatorType::OrtDeviceAllocator,
                                                           fallback_device, OrtMemTypeDefault);

  auto ort_hw_device = test_plugin_ep::MakeTestOrtHardwareDevice(OrtHardwareDeviceType_NPU);
  auto ort_ep_device = test_plugin_ep::MakeTestOrtEpDevice(ort_hw_device.get(), fallback_mem_info.get());
  std::vector<const OrtEpDevice*> ep_devices{ort_ep_device.get()};

  auto [ep, ort_ep] = test_plugin_ep::MakeTestOrtEp(ep_devices, [&](test_plugin_ep::TestOrtEp& test_ep) {
    test_ep.ort_version_supported = 26;  // older than the GetDefaultMemoryDevice API version
    test_ep.GetDefaultMemoryDevice = test_plugin_ep::TestOrtEp::GetDefaultMemoryDeviceImpl;
    test_ep.test_default_memory_device = static_cast<const OrtMemoryDevice*>(&callback_device);
  });

  ASSERT_EQ(ep->GetDevice(), fallback_device);
  ASSERT_EQ(ep->GetOrtDeviceByMemType(OrtMemTypeDefault), fallback_device);
  ASSERT_EQ(ort_ep->get_default_memory_device_call_count.load(), 0);
}

// Heterogeneous ep_devices: GetOrtDeviceForPluginEp throws when ep_devices have
// inconsistent device_memory_info. The callback unblocks that case by letting the EP
// name a representative device directly.
TEST(PluginExecutionProviderTest, GetDefaultMemoryDevice_HeterogeneousEpDevicesUnblocked) {
  auto gpu_device = test_plugin_ep::MakeTestOrtDevice(OrtDevice::GPU, OrtDevice::MemType::DEFAULT);
  auto gpu_mem_info = std::make_unique<OrtMemoryInfo>("TestOrtEp GPU", OrtAllocatorType::OrtDeviceAllocator,
                                                      gpu_device, OrtMemTypeDefault);
  auto npu_device = test_plugin_ep::MakeTestOrtDevice(OrtDevice::NPU, OrtDevice::MemType::DEFAULT);
  auto npu_mem_info = std::make_unique<OrtMemoryInfo>("TestOrtEp NPU", OrtAllocatorType::OrtDeviceAllocator,
                                                      npu_device, OrtMemTypeDefault);

  auto representative_device = test_plugin_ep::MakeTestOrtDevice(OrtDevice::GPU,
                                                                 OrtDevice::MemType::HOST_ACCESSIBLE);

  auto ort_hw_device_gpu = test_plugin_ep::MakeTestOrtHardwareDevice(OrtHardwareDeviceType_GPU);
  auto ort_hw_device_npu = test_plugin_ep::MakeTestOrtHardwareDevice(OrtHardwareDeviceType_NPU);
  auto ort_ep_device_gpu = test_plugin_ep::MakeTestOrtEpDevice(ort_hw_device_gpu.get(), gpu_mem_info.get());
  auto ort_ep_device_npu = test_plugin_ep::MakeTestOrtEpDevice(ort_hw_device_npu.get(), npu_mem_info.get());
  std::vector<const OrtEpDevice*> ep_devices{ort_ep_device_gpu.get(), ort_ep_device_npu.get()};

  auto [ep, ort_ep] = test_plugin_ep::MakeTestOrtEp(ep_devices, [&](test_plugin_ep::TestOrtEp& test_ep) {
    test_ep.GetDefaultMemoryDevice = test_plugin_ep::TestOrtEp::GetDefaultMemoryDeviceImpl;
    test_ep.test_default_memory_device = static_cast<const OrtMemoryDevice*>(&representative_device);
  });

  ASSERT_EQ(ep->GetDevice(), representative_device);
}

#if !defined(ORT_NO_EXCEPTIONS)
// A non-OK status from the callback must propagate out of PluginExecutionProvider
// construction via Ort::ThrowOnError.
TEST(PluginExecutionProviderTest, GetDefaultMemoryDevice_StatusErrorThrows) {
  auto ort_hw_device = test_plugin_ep::MakeTestOrtHardwareDevice(OrtHardwareDeviceType_GPU);
  auto ort_ep_device = test_plugin_ep::MakeTestOrtEpDevice(ort_hw_device.get());
  std::vector<const OrtEpDevice*> ep_devices{ort_ep_device.get()};

  ASSERT_THROW(test_plugin_ep::MakeTestOrtEp(ep_devices, [&](test_plugin_ep::TestOrtEp& test_ep) {
                 test_ep.GetDefaultMemoryDevice = [](const OrtEp* /*this_ptr*/, const OrtMemoryDevice** /*device*/) noexcept {
                   return Ort::Status("injected failure", ORT_FAIL).release();
                 };
               }),
               Ort::Exception);
}
#endif  // !defined(ORT_NO_EXCEPTIONS)

static void LoadModelAndAssignNodesToEp(const ORTCHAR_T* model_path,
                                        const char* ep_name,
                                        const std::unordered_set<std::string>& ep_node_names,
                                        /*out*/ std::shared_ptr<Model>& model) {
  ASSERT_STATUS_OK(Model::Load(model_path, model, nullptr,
                               DefaultLoggingManager().DefaultLogger()));

  Graph& graph = model->MainGraph();

  for (Node& node : graph.Nodes()) {
    if (ep_node_names.count(node.Name()) > 0) {
      node.SetExecutionProviderType(ep_name);
    }
  }
}

static OrtStatus* ORT_API_CALL GetCapabilityTakeAllNodesOneGroup(OrtEp* this_ptr, const OrtGraph* graph,
                                                                 OrtEpGraphSupportInfo* graph_support_info) noexcept {
  auto* this_ep = static_cast<test_plugin_ep::TestOrtEp*>(this_ptr);

  size_t num_nodes = 0;
  if (OrtStatus* st = this_ep->ort_api->Graph_GetNumNodes(graph, &num_nodes); st != nullptr) {
    return st;
  }

  std::vector<const OrtNode*> nodes(num_nodes);
  if (OrtStatus* st = this_ep->ort_api->Graph_GetNodes(graph, nodes.data(), nodes.size()); st != nullptr) {
    return st;
  }

  if (OrtStatus* st = this_ep->ep_api->EpGraphSupportInfo_AddNodesToFuse(graph_support_info,
                                                                         nodes.data(), nodes.size(), nullptr);
      st != nullptr) {
    return st;
  }

  return nullptr;
}

static OrtStatus* ORT_API_CALL GetCapabilityTakeAllNodesTwoGroups(OrtEp* this_ptr, const OrtGraph* graph,
                                                                  OrtEpGraphSupportInfo* graph_support_info) noexcept {
  auto* this_ep = static_cast<test_plugin_ep::TestOrtEp*>(this_ptr);

  size_t num_nodes = 0;
  if (OrtStatus* st = this_ep->ort_api->Graph_GetNumNodes(graph, &num_nodes); st != nullptr) {
    return st;
  }

  std::vector<const OrtNode*> nodes(num_nodes);
  if (OrtStatus* st = this_ep->ort_api->Graph_GetNodes(graph, nodes.data(), nodes.size()); st != nullptr) {
    return st;
  }

  // Expect at least 2 nodes. If not, this is really a testing/setup error.
  if (num_nodes < 2) {
    return this_ep->ort_api->CreateStatus(OrtErrorCode::ORT_FAIL,
                                          "Expected at least two nodes in call to GetCapability");
  }

  std::vector<const OrtNode*> node_group1;
  std::vector<const OrtNode*> node_group2;

  for (size_t i = 0; i < num_nodes; i++) {
    if (i < num_nodes / 2) {
      node_group1.push_back(nodes[i]);
    } else {
      node_group2.push_back(nodes[i]);
    }
  }

  if (OrtStatus* st = this_ep->ep_api->EpGraphSupportInfo_AddNodesToFuse(graph_support_info,
                                                                         node_group1.data(), node_group1.size(),
                                                                         nullptr);
      st != nullptr) {
    return st;
  }

  if (OrtStatus* st = this_ep->ep_api->EpGraphSupportInfo_AddNodesToFuse(graph_support_info,
                                                                         node_group2.data(), node_group2.size(),
                                                                         nullptr);
      st != nullptr) {
    return st;
  }

  return nullptr;
}

static OrtStatus* ORT_API_CALL GetCapabilityTakeSingleNode(OrtEp* this_ptr, const OrtGraph* graph,
                                                           OrtEpGraphSupportInfo* graph_support_info) noexcept {
  auto* this_ep = static_cast<test_plugin_ep::TestOrtEp*>(this_ptr);

  size_t num_nodes = 0;
  if (OrtStatus* st = this_ep->ort_api->Graph_GetNumNodes(graph, &num_nodes); st != nullptr) {
    return st;
  }

  std::vector<const OrtNode*> nodes(num_nodes);
  if (OrtStatus* st = this_ep->ort_api->Graph_GetNodes(graph, nodes.data(), nodes.size()); st != nullptr) {
    return st;
  }

  // Take only the first node that has a registered kernel for this EP.
  for (const OrtNode* node : nodes) {
    const OrtKernelDef* kernel_def = nullptr;
    OrtStatus* status = this_ep->ep_api->EpGraphSupportInfo_LookUpKernel(graph_support_info, node, &kernel_def);

    if (status != nullptr) {
      return status;
    }

    if (kernel_def != nullptr) {
      if (OrtStatus* st = this_ep->ep_api->EpGraphSupportInfo_AddSingleNode(graph_support_info, node);
          st != nullptr) {
        return st;
      }

      break;
    }
  }

  return nullptr;
}

// Tests that GetCapability() doesn't crash if a plugin EP tries to claim a mix of unassigned nodes and
// nodes that are already assigned to another EP.
TEST(PluginExecutionProviderTest, GetCapability_ClaimNodesAssignedToOtherEP) {
  std::filesystem::path log_file = ORT_TSTR("log_get_capability.txt");

  // Helper function that loads a model (Add -> Mul -> Add) and assigns some or all of the nodes to another EP.
  // Then, IExecutionProvider::GetCapability() is called to test the expected behavior.
  auto run_test = [&log_file](IExecutionProvider& ep,
                              const std::unordered_set<std::string>& nodes_for_other_ep,
                              const std::unordered_set<std::string>& nodes_for_this_ep,
                              const char* expected_log_string,
                              test_plugin_ep::LookUpKernelFunc lookup_kernel_func = nullptr) {
    std::shared_ptr<Model> model;
    ASSERT_NO_FATAL_FAILURE(LoadModelAndAssignNodesToEp(ORT_TSTR("testdata/add_mul_add.onnx"),
                                                        "OtherEp", nodes_for_other_ep, model));

    std::filesystem::remove(log_file);

    // Call IExecutionProvider::GetCapability and check results + logs.
    {
      logging::LoggingManager log_manager{std::make_unique<logging::FileSink>(log_file, false, false),
                                          logging::Severity::kWARNING, false,
                                          logging::LoggingManager::InstanceType::Temporal};
      auto file_logger = log_manager.CreateLogger("FileLogger");
      ep.SetLogger(file_logger.get());  // Make EP log to a file.

      GraphViewer graph_viewer(model->MainGraph());
      auto compute_capabilities = ep.GetCapability(graph_viewer,
                                                   test_plugin_ep::MockKernelLookup(lookup_kernel_func),
                                                   GraphOptimizerRegistry(nullptr, nullptr, file_logger.get()),
                                                   nullptr);

      ASSERT_EQ(compute_capabilities.size(), nodes_for_this_ep.empty() ? 0 : 1);

      if (compute_capabilities.size() == 1) {
        ASSERT_EQ(compute_capabilities[0]->sub_graph->nodes.size(), nodes_for_this_ep.size());

        for (NodeIndex node_index : compute_capabilities[0]->sub_graph->nodes) {
          const Node* node = graph_viewer.GetNode(node_index);
          ASSERT_NE(node, nullptr);
          EXPECT_EQ(nodes_for_this_ep.count(node->Name()), 1);
        }
      }
    }

    ASSERT_TRUE(std::filesystem::exists(log_file));

    if (expected_log_string != nullptr) {
      EXPECT_NO_FATAL_FAILURE(CheckStringInFile(log_file, expected_log_string));
    } else {
      EXPECT_NO_FATAL_FAILURE(CheckFileIsEmpty(log_file));
    }
  };

  constexpr std::array<const char*, 3> node_names = {"add_0", "mul_0", "add_1"};

  auto [ep, ort_ep] = test_plugin_ep::MakeTestOrtEp();

  // Load a model and assign all of its nodes to another EP named 'OtherEp'.
  // The plugin EP tries to claim all nodes in a single group via EpGraphSupportInfo_AddNodesToFuse.
  // IExecutionProvider::GetCapability() should return an empty result and log a warning.
  ort_ep->GetCapability = GetCapabilityTakeAllNodesOneGroup;
  std::unordered_set<std::string> nodes_for_other_ep = {"add_0", "mul_0", "add_1"};
  std::unordered_set<std::string> nodes_for_this_ep;
  run_test(*ep, nodes_for_other_ep, nodes_for_this_ep,
           "Found one or more nodes that were already assigned to a different EP named 'OtherEp'");

  // Load a model and assign only one node to another EP named 'OtherEp'.
  // The plugin EP tries to claim all nodes in a single group.
  // IExecutionProvider::GetCapability() should return an empty result and log a warning.
  ort_ep->GetCapability = GetCapabilityTakeAllNodesOneGroup;
  for (const char* node_name : node_names) {
    nodes_for_other_ep = std::unordered_set<std::string>{node_name};
    nodes_for_this_ep = std::unordered_set<std::string>{};
    run_test(*ep, nodes_for_other_ep, nodes_for_this_ep,
             "Found one or more nodes that were already assigned to a different EP named 'OtherEp'");
  }

  // Load a model and assign only the last Add node to another EP named 'OtherEp'.
  // The plugin EP tries to claim all nodes in the following 2 groups: (add_0), (mul_0, add_1).
  // IExecutionProvider::GetCapability() will only return (add_0) because the second group has a node
  // that was assigned to 'OtherEp'.
  ort_ep->GetCapability = GetCapabilityTakeAllNodesTwoGroups;
  nodes_for_other_ep = std::unordered_set<std::string>{"add_1"};
  nodes_for_this_ep = std::unordered_set<std::string>{"add_0"};
  run_test(*ep, nodes_for_other_ep, nodes_for_this_ep,
           "Found one or more nodes that were already assigned to a different EP named 'OtherEp'");

  // Load a model and assign only the first Add node to another EP named 'OtherEp'.
  // The plugin EP tries to claim all nodes in the following 2 groups: (add_0), (mul_0, add_1).
  // IExecutionProvider::GetCapability() will only return (mul_0, add_1) because the first group has a node
  // that was assigned to 'OtherEp'.
  ort_ep->GetCapability = GetCapabilityTakeAllNodesTwoGroups;
  nodes_for_other_ep = std::unordered_set<std::string>{"add_0"};
  nodes_for_this_ep = std::unordered_set<std::string>{"mul_0", "add_1"};
  run_test(*ep, nodes_for_other_ep, nodes_for_this_ep,
           "Found one or more nodes that were already assigned to a different EP named 'OtherEp'");

  // Build dummy kernel definition for an Add node. Retrieved by OrtEp using EpGraphSupportInfo_LookUpKernel().
  KernelDefBuilder builder;
  builder.SetName("Add").SinceVersion(1).Provider("TestOrtEp");
  auto add_kernel_create_info = std::make_unique<KernelCreateInfo>(builder.Build(), nullptr);

  auto mock_kernel_lookup_fn = [&add_kernel_create_info](const Node& node) -> const KernelCreateInfo* {
    // Only return a result for an Add node.
    if (add_kernel_create_info->kernel_def->OpName() == node.OpType()) {
      return add_kernel_create_info.get();
    }
    return nullptr;
  };

  // Load a model and assign the first Add node to another EP named 'OtherEp'.
  // The plugin EP will try to take only the first Add node with a single call to EpGraphSupportInfo_AddSingleNode.
  // IExecutionProvider::GetCapability() will return an empty result and log a warning.
  ort_ep->GetCapability = GetCapabilityTakeSingleNode;
  nodes_for_other_ep = std::unordered_set<std::string>{"add_0"};
  nodes_for_this_ep = std::unordered_set<std::string>{};
  run_test(*ep, nodes_for_other_ep, nodes_for_this_ep,
           "Found one or more nodes that were already assigned to a different EP named 'OtherEp'",
           mock_kernel_lookup_fn);

  // Load a model and assign the last Add node to another EP named 'OtherEp'.
  // The plugin EP will try to take only the first Add node with a single call to EpGraphSupportInfo_AddSingleNode.
  // IExecutionProvider::GetCapability() will return a single capability and will not log warnings.
  ort_ep->GetCapability = GetCapabilityTakeSingleNode;
  nodes_for_other_ep = std::unordered_set<std::string>{"add_1"};
  nodes_for_this_ep = std::unordered_set<std::string>{"add_0"};
  run_test(*ep, nodes_for_other_ep, nodes_for_this_ep,
           /*expected_log_string*/ nullptr, mock_kernel_lookup_fn);

  std::filesystem::remove(log_file);
}

// Test plugin EP's use of the EpGraphSupportInfo_LookUpKernel API.
TEST(PluginExecutionProviderTest, GetCapability_LookUpKernel) {
  // Helper that calls IExecutionProvider::GetCapability and checks expected results.
  auto run_test = [](IExecutionProvider& ep, const std::unordered_set<std::string>& expected_claimed_nodes,
                     test_plugin_ep::LookUpKernelFunc lookup_kernel_func) {
    const logging::Logger& logger = DefaultLoggingManager().DefaultLogger();

    std::shared_ptr<Model> model;
    ASSERT_STATUS_OK(Model::Load(ORT_TSTR("testdata/add_mul_add.onnx"), model, nullptr,
                                 DefaultLoggingManager().DefaultLogger()));

    {
      ep.SetLogger(&logger);

      GraphViewer graph_viewer(model->MainGraph());
      auto compute_capabilities = ep.GetCapability(graph_viewer,
                                                   test_plugin_ep::MockKernelLookup(lookup_kernel_func),
                                                   GraphOptimizerRegistry(nullptr, nullptr, &logger),
                                                   nullptr);

      ASSERT_EQ(compute_capabilities.size(), expected_claimed_nodes.empty() ? 0 : 1);

      if (compute_capabilities.size() == 1) {
        ASSERT_EQ(compute_capabilities[0]->sub_graph->nodes.size(), expected_claimed_nodes.size());

        for (NodeIndex node_index : compute_capabilities[0]->sub_graph->nodes) {
          const Node* node = graph_viewer.GetNode(node_index);
          ASSERT_NE(node, nullptr);
          EXPECT_EQ(expected_claimed_nodes.count(node->Name()), 1);
        }
      }
    }
  };

  auto [ep, ort_ep] = test_plugin_ep::MakeTestOrtEp();

  // Build dummy kernel lookup function that always returns null. Used by OrtEp using EpGraphSupportInfo_LookUpKernel().
  // Expect that the plugin EP will not claim any nodes because no valid kernel definitions are registered.
  {
    auto mock_kernel_lookup_fn = [](const Node& /*node*/) -> const KernelCreateInfo* {
      return nullptr;
    };

    ort_ep->GetCapability = GetCapabilityTakeSingleNode;
    std::unordered_set<std::string> expected_claimed_nodes;  // Empty. No nodes should be claimed.
    run_test(*ep, expected_claimed_nodes, mock_kernel_lookup_fn);
  }

  // Test a kernel lookup function that only returns a kernel definition for a Mul node.
  // Expect that plugin EP will take only the Mul node.
  {
    KernelDefBuilder builder;
    builder.SetName("Mul").SinceVersion(1).Provider("TestOrtEp");
    auto kernel_create_info = std::make_unique<KernelCreateInfo>(builder.Build(), nullptr);

    auto mock_kernel_lookup_fn = [&kernel_create_info](const Node& node) -> const KernelCreateInfo* {
      if (kernel_create_info->kernel_def->OpName() == node.OpType()) {
        return kernel_create_info.get();
      }
      return nullptr;
    };

    ort_ep->GetCapability = GetCapabilityTakeSingleNode;
    std::unordered_set<std::string> expected_claimed_nodes = {"mul_0"};
    run_test(*ep, expected_claimed_nodes, mock_kernel_lookup_fn);
  }
}

TEST(PluginExecutionProviderTest, KernelDefCxxApis) {
  auto check_kernel_def = [&](const KernelDef& expected, Ort::ConstKernelDef actual) -> void {
    EXPECT_EQ(expected.OpName(), actual.GetOperatorType());
    EXPECT_EQ(expected.Domain(), actual.GetDomain());

    auto [expected_start, expected_end] = expected.SinceVersion();
    auto [actual_start, actual_end] = actual.GetSinceVersion();

    EXPECT_EQ(expected_start, actual_start);

    if (expected_end != actual_end) {
      // Instead of using INT_MAX, the public API just sets the start version equal to the end version.
      EXPECT_EQ(actual_start, actual_end);
      EXPECT_EQ(expected_end, std::numeric_limits<int>::max());
    }

    EXPECT_EQ(expected.Provider(), actual.GetExecutionProvider());
    EXPECT_EQ(expected.InputMemoryType(0), actual.GetInputMemType(0));
    EXPECT_EQ(expected.InputMemoryType(1), actual.GetInputMemType(1));
    EXPECT_EQ(expected.OutputMemoryType(1), actual.GetOutputMemType(1));
  };

  // Check that C++ APIs for Ort::KernelDef return the expected values.
  {
    KernelDefBuilder builder;
    std::unique_ptr<KernelDef> expected_def = builder.SetName("Mul")
                                                  .SetDomain("TestDomain")
                                                  .SinceVersion(3, 13)
                                                  .Provider("TestOrtEp")
                                                  .InputMemoryType(OrtMemTypeCPUInput, 0)
                                                  .InputMemoryType(OrtMemTypeCPUInput, 1)
                                                  .OutputMemoryType(OrtMemTypeCPUOutput, 1)
                                                  .Build();

    Ort::KernelDefBuilder api_builder;
    Ort::KernelDef actual_def = api_builder.SetOperatorType("Mul")
                                    .SetDomain("TestDomain")
                                    .SetSinceVersion(3, 13)
                                    .SetExecutionProvider("TestOrtEp")
                                    .SetInputMemType(0, OrtMemTypeCPUInput)
                                    .SetInputMemType(1, OrtMemTypeCPUInput)
                                    .SetOutputMemType(1, OrtMemTypeCPUOutput)
                                    .Build();

    EXPECT_NO_FATAL_FAILURE(check_kernel_def(*expected_def, actual_def.GetConst()));
  }

  // SinceVersion with no explicit end (defaults to start version)
  {
    KernelDefBuilder builder;
    std::unique_ptr<KernelDef> expected_def = builder.SetName("Mul")
                                                  .SetDomain("TestDomain")
                                                  .Provider("TestOrtEp")
                                                  .SinceVersion(3)  // end should default to INT_MAX (means not set)
                                                  .Build();

    Ort::KernelDefBuilder api_builder;
    Ort::KernelDef actual_def = api_builder.SetOperatorType("Mul")
                                    .SetDomain("TestDomain")
                                    .SetExecutionProvider("TestOrtEp")
                                    .SetSinceVersion(3, 3)  // start == end (only one version supported)
                                    .Build();
    EXPECT_NO_FATAL_FAILURE(check_kernel_def(*expected_def, actual_def.GetConst()));
  }
}

// Test that Compile() logs a warning when the value returned by GetWeightlessSupport() does not match the weightless EP
// metadata, and only fails if the EP does not support the requested mode.
TEST(PluginExecutionProviderTest, Compile_WeightlessSupportDoesNotMatchEpMetadata) {
  auto hw_device = test_plugin_ep::MakeTestOrtHardwareDevice(OrtHardwareDeviceType_CPU);
  auto ep_device = test_plugin_ep::MakeTestOrtEpDevice(hw_device.get());
  ep_device->ep_metadata.Add(kOrtEpDevice_EpMetadataKey_WeightlessSupportedModes, "all_or_external_only");
  const std::vector<const OrtEpDevice*> ep_devices{ep_device.get()};

  using GetWeightlessSupportFn = OrtStatus*(ORT_API_CALL*)(const OrtEp*, OrtWeightlessSupport*) noexcept;
  GetWeightlessSupportFn external_only = [](const OrtEp*, OrtWeightlessSupport* support) noexcept -> ::OrtStatus* {
    *support = OrtWeightlessSupport_EXTERNAL_ONLY;
    return nullptr;
  };
  GetWeightlessSupportFn all_or_external_only = [](const OrtEp*,
                                                   OrtWeightlessSupport* support) noexcept -> ::OrtStatus* {
    *support = OrtWeightlessSupport_ALL_OR_EXTERNAL_ONLY;
    return nullptr;
  };

  // Calls Compile() without fused nodes, which still validates the weightless mode, and returns the logged messages.
  auto compile = [](const std::vector<const OrtEpDevice*>& ep_devices, const char* weightless_mode,
                    GetWeightlessSupportFn get_weightless_support, std::vector<std::string>& messages) -> Status {
    auto capturing_sink = std::make_unique<CapturingSink>();
    CapturingSink* sink = capturing_sink.get();
    logging::LoggingManager logging_manager(std::move(capturing_sink), logging::Severity::kWARNING, false,
                                            logging::LoggingManager::InstanceType::Temporal);
    std::unique_ptr<logging::Logger> logger = logging_manager.CreateLogger("WeightlessTest");

    Ort::SessionOptions session_options;
    session_options.AddConfigEntry(kOrtSessionOptionEpEnableWeightlessMode, weightless_mode);

    auto ort_ep = std::make_unique<test_plugin_ep::TestOrtEp>();
    ort_ep->GetWeightlessSupport = get_weightless_support;
    ort_ep->Compile = [](OrtEp*, const OrtGraph**, const OrtNode**, size_t, OrtNodeComputeInfo**,
                         OrtNode**) noexcept -> ::OrtStatus* { return nullptr; };
    ort_ep->ReleaseNodeComputeInfos = [](OrtEp*, OrtNodeComputeInfo**, size_t) noexcept {};

    Status status;
    {
      PluginExecutionProvider ep(UniqueOrtEp(ort_ep.release(), OrtEpDeleter{test_plugin_ep::g_test_ort_ep_factory}),
                                 *static_cast<const OrtSessionOptions*>(session_options),
                                 test_plugin_ep::g_test_ort_ep_factory, ep_devices, /*kernel_registry*/ nullptr,
                                 *logger);
      std::vector<NodeComputeInfo> node_compute_infos;
      status = ep.Compile({}, node_compute_infos);
    }

    messages = sink->Messages();
    return status;
  };

  const std::string mismatch =
      "GetWeightlessSupport() returns 'external_only', but the EP metadata of the EP's devices supports "
      "'all_or_external_only' in common: EP metadata 'weightless_supported_modes' = 'all_or_external_only'";
  auto has_mismatch_warning = [&mismatch](const std::vector<std::string>& messages) {
    return std::any_of(messages.begin(), messages.end(), [&mismatch](const std::string& message) {
      return message.find("[W:") != std::string::npos && message.find(mismatch) != std::string::npos;
    });
  };

  // The requested mode is supported by both, so the mismatch is only a warning.
  {
    std::vector<std::string> messages;
    ASSERT_STATUS_OK(compile(ep_devices, "1", external_only, messages));
    EXPECT_TRUE(has_mismatch_warning(messages));
  }

  // The requested mode is not supported by GetWeightlessSupport(): the error includes the mismatch.
  {
    std::vector<std::string> messages;
    Status status = compile(ep_devices, "2", external_only, messages);
    ASSERT_FALSE(status.IsOK());
    EXPECT_EQ(status.Code(), common::EP_FAIL);
    EXPECT_THAT(status.ErrorMessage(), ::testing::HasSubstr(mismatch));
    EXPECT_TRUE(has_mismatch_warning(messages));
  }

  // GetWeightlessSupport() matches the EP metadata: no warning.
  {
    std::vector<std::string> messages;
    ASSERT_STATUS_OK(compile(ep_devices, "1", all_or_external_only, messages));
    EXPECT_FALSE(has_mismatch_warning(messages));
  }

  // "all_or_external_only" is not valid in the older "weightless_support" EP metadata entry, so it does not match.
  {
    auto legacy_ep_device = test_plugin_ep::MakeTestOrtEpDevice(hw_device.get());
    legacy_ep_device->ep_metadata.Add(kOrtEpDevice_EpMetadataKey_WeightlessSupport, "all_or_external_only");
    const std::vector<const OrtEpDevice*> legacy_ep_devices{legacy_ep_device.get()};

    std::vector<std::string> messages;
    ASSERT_STATUS_OK(compile(legacy_ep_devices, "1", all_or_external_only, messages));
    const std::string legacy_mismatch =
        "GetWeightlessSupport() returns 'all_or_external_only', but the EP metadata of the EP's devices includes "
        "values that are not recognized: EP metadata 'weightless_support' = 'all_or_external_only'";
    EXPECT_TRUE(std::any_of(messages.begin(), messages.end(), [&legacy_mismatch](const std::string& message) {
      return message.find("[W:") != std::string::npos && message.find(legacy_mismatch) != std::string::npos;
    }));
  }

  // An EP instance created for several devices supports the modes all of them support: here "external_only", common
  // to a device that reports "all_or_external_only" and one that reports "external_only".
  {
    auto external_only_ep_device = test_plugin_ep::MakeTestOrtEpDevice(hw_device.get());
    external_only_ep_device->ep_metadata.Add(kOrtEpDevice_EpMetadataKey_WeightlessSupportedModes, "external_only");
    const std::vector<const OrtEpDevice*> heterogeneous_ep_devices{ep_device.get(), external_only_ep_device.get()};
    auto has_any_warning = [](const std::vector<std::string>& messages) {
      return std::any_of(messages.begin(), messages.end(), [](const std::string& message) {
        return message.find("[W:") != std::string::npos &&
               message.find("GetWeightlessSupport() returns") != std::string::npos;
      });
    };

    // Matches the common support: no warning.
    std::vector<std::string> messages;
    ASSERT_STATUS_OK(compile(heterogeneous_ep_devices, "1", external_only, messages));
    EXPECT_FALSE(has_any_warning(messages));

    // Does not match the common support.
    messages.clear();
    ASSERT_STATUS_OK(compile(heterogeneous_ep_devices, "1", all_or_external_only, messages));
    const std::string heterogeneous_mismatch =
        "GetWeightlessSupport() returns 'all_or_external_only', but the EP metadata of the EP's devices supports "
        "'external_only' in common:";
    EXPECT_TRUE(std::any_of(messages.begin(), messages.end(), [&heterogeneous_mismatch](const std::string& message) {
      return message.find("[W:") != std::string::npos && message.find(heterogeneous_mismatch) != std::string::npos;
    }));
  }
}

// Test that the external dependencies of the EPContext nodes generated in weightless mode include the initializers
// defined inside the subgraphs of the compiled nodes. Here the EP compiles a whole If node with a branch-local
// initializer, which can't be an input of the fused node, so the EP obtains it itself and, in
// OrtWeightlessSupport_ALL mode, depends on the source model for it. The initializer is either consumed by a node of
// the branch, or returned directly by a branch without nodes.
TEST(PluginExecutionProviderTest, Compile_WeightlessDependenciesIncludeSubgraphInitializers) {
  auto set_tensor_type = [](ONNX_NAMESPACE::ValueInfoProto& value_info, const std::string& name, int32_t elem_type,
                            std::initializer_list<int64_t> dims) {
    value_info.set_name(name);
    auto* tensor_type = value_info.mutable_type()->mutable_tensor_type();
    tensor_type->set_elem_type(elem_type);
    auto* shape = tensor_type->mutable_shape();
    for (int64_t dim : dims) {
      shape->add_dim()->set_dim_value(dim);
    }
  };

  auto add_initializer = [](ONNX_NAMESPACE::GraphProto& graph, const std::string& name) {
    auto* initializer = graph.add_initializer();
    initializer->set_name(name);
    initializer->set_data_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT);
    initializer->add_dims(2);
    initializer->add_float_data(1.0f);
    initializer->add_float_data(2.0f);
  };

  // Branch: out = Mul(X, W), where W is a branch-local initializer.
  auto make_mul_branch = [&](const std::string& name) {
    ONNX_NAMESPACE::GraphProto branch;
    branch.set_name(name);
    add_initializer(branch, name + "_W");
    auto* mul = branch.add_node();
    mul->set_op_type("Mul");
    mul->add_input("X");
    mul->add_input(name + "_W");
    mul->add_output(name + "_out");
    set_tensor_type(*branch.add_output(), name + "_out", ONNX_NAMESPACE::TensorProto_DataType_FLOAT, {2});
    return branch;
  };

  // Branch without nodes that returns a branch-local initializer.
  auto make_initializer_only_branch = [&](const std::string& name) {
    ONNX_NAMESPACE::GraphProto branch;
    branch.set_name(name);
    add_initializer(branch, name + "_W");
    set_tensor_type(*branch.add_output(), name + "_W", ONNX_NAMESPACE::TensorProto_DataType_FLOAT, {2});
    return branch;
  };

  // Branch: out = Identity(X), without initializers.
  auto make_identity_branch = [&](const std::string& name) {
    ONNX_NAMESPACE::GraphProto branch;
    branch.set_name(name);
    auto* identity = branch.add_node();
    identity->set_op_type("Identity");
    identity->add_input("X");
    identity->add_output(name + "_out");
    set_tensor_type(*branch.add_output(), name + "_out", ONNX_NAMESPACE::TensorProto_DataType_FLOAT, {2});
    return branch;
  };

  // Compiles Y = If(cond) { then_branch } else { else_branch } in OrtWeightlessSupport_ALL mode and returns the
  // external dependencies of the EPContext node.
  auto get_dependencies = [&](ONNX_NAMESPACE::GraphProto then_branch, ONNX_NAMESPACE::GraphProto else_branch,
                              IExecutionProvider::EpContextExternalDependencies& dependencies) {
    ONNX_NAMESPACE::ModelProto model_proto;
    model_proto.set_ir_version(ONNX_NAMESPACE::Version::IR_VERSION);
    auto* opset = model_proto.add_opset_import();
    opset->set_domain("");
    opset->set_version(13);

    auto* main_graph = model_proto.mutable_graph();
    main_graph->set_name("main_graph");
    set_tensor_type(*main_graph->add_input(), "cond", ONNX_NAMESPACE::TensorProto_DataType_BOOL, {});
    set_tensor_type(*main_graph->add_input(), "X", ONNX_NAMESPACE::TensorProto_DataType_FLOAT, {2});
    set_tensor_type(*main_graph->add_output(), "Y", ONNX_NAMESPACE::TensorProto_DataType_FLOAT, {2});
    auto* if_node_proto = main_graph->add_node();
    if_node_proto->set_op_type("If");
    if_node_proto->set_name("if_node");
    if_node_proto->add_input("cond");
    if_node_proto->add_output("Y");
    auto* then_attribute = if_node_proto->add_attribute();
    then_attribute->set_name("then_branch");
    then_attribute->set_type(ONNX_NAMESPACE::AttributeProto_AttributeType_GRAPH);
    *then_attribute->mutable_g() = std::move(then_branch);
    auto* else_attribute = if_node_proto->add_attribute();
    else_attribute->set_name("else_branch");
    else_attribute->set_type(ONNX_NAMESPACE::AttributeProto_AttributeType_GRAPH);
    *else_attribute->mutable_g() = std::move(else_branch);

    std::shared_ptr<Model> model;
    ASSERT_STATUS_OK(Model::Load(std::move(model_proto), model, nullptr, DefaultLoggingManager().DefaultLogger()));
    Graph& graph = model->MainGraph();

    // Fuse the If node, as the partitioner does before calling IExecutionProvider::Compile().
    const Node* if_node = graph.GetProducerNode("Y");
    ASSERT_NE(if_node, nullptr);
    IndexedSubGraph indexed_sub_graph;
    indexed_sub_graph.nodes.push_back(if_node->Index());
    auto meta_def = std::make_unique<IndexedSubGraph::MetaDef>();
    meta_def->name = "TestOrtEp_if_node";
    meta_def->domain = "TestOrtEp";
    meta_def->since_version = 1;
    meta_def->inputs = {"cond", "X"};
    meta_def->outputs = {"Y"};
    indexed_sub_graph.SetMetaDef(std::move(meta_def));
    GraphViewer graph_viewer(graph, indexed_sub_graph);
    Node& fused_node = graph.BeginFuseSubGraph(indexed_sub_graph, "TestOrtEp_if_node");

    auto hw_device = test_plugin_ep::MakeTestOrtHardwareDevice(OrtHardwareDeviceType_CPU);
    auto ep_device = test_plugin_ep::MakeTestOrtEpDevice(hw_device.get());
    ep_device->ep_metadata.Add(kOrtEpDevice_EpMetadataKey_WeightlessSupportedModes, "all");
    const std::vector<const OrtEpDevice*> ep_devices{ep_device.get()};

    Ort::SessionOptions session_options;
    session_options.AddConfigEntry(kOrtSessionOptionEpContextEnable, "1");
    session_options.AddConfigEntry(kOrtSessionOptionEpEnableWeightlessMode, "2");

    auto ort_ep = std::make_unique<test_plugin_ep::TestOrtEp>();
    ort_ep->GetWeightlessSupport = [](const OrtEp*, OrtWeightlessSupport* support) noexcept -> ::OrtStatus* {
      *support = OrtWeightlessSupport_ALL;
      return nullptr;
    };
    // ORT determines the dependencies before it calls OrtEp::Compile(), so the test EP stops the compilation there
    // instead of creating compute infos and EPContext nodes.
    ort_ep->Compile = [](OrtEp* this_ptr, const OrtGraph**, const OrtNode**, size_t, OrtNodeComputeInfo**,
                         OrtNode**) noexcept -> ::OrtStatus* {
      auto* test_ort_ep = static_cast<test_plugin_ep::TestOrtEp*>(this_ptr);
      return test_ort_ep->ort_api->CreateStatus(ORT_FAIL, "Test EP stops after ORT determines the dependencies.");
    };
    ort_ep->ReleaseNodeComputeInfos = [](OrtEp*, OrtNodeComputeInfo**, size_t) noexcept {};

    PluginExecutionProvider ep(UniqueOrtEp(ort_ep.release(), OrtEpDeleter{test_plugin_ep::g_test_ort_ep_factory}),
                               *static_cast<const OrtSessionOptions*>(session_options),
                               test_plugin_ep::g_test_ort_ep_factory, ep_devices, /*kernel_registry*/ nullptr,
                               DefaultLoggingManager().DefaultLogger());

    std::vector<NodeComputeInfo> node_compute_infos;
    Status status = ep.Compile({IExecutionProvider::FusedNodeAndGraph{fused_node, graph_viewer}}, node_compute_infos);
    ASSERT_FALSE(status.IsOK());
    ASSERT_THAT(status.ErrorMessage(), ::testing::HasSubstr("Test EP stops after ORT determines the dependencies."));

    dependencies = ep.GetEpContextExternalDependencies();
  };

  // The then-branch consumes its initializer in a node.
  {
    IExecutionProvider::EpContextExternalDependencies dependencies;
    ASSERT_NO_FATAL_FAILURE(get_dependencies(make_mul_branch("then"), make_identity_branch("else"), dependencies));
    EXPECT_TRUE(dependencies.source_model);
    EXPECT_FALSE(dependencies.external_weights);
  }

  // The else-branch has no nodes and returns its initializer directly.
  {
    IExecutionProvider::EpContextExternalDependencies dependencies;
    ASSERT_NO_FATAL_FAILURE(
        get_dependencies(make_identity_branch("then"), make_initializer_only_branch("else"), dependencies));
    EXPECT_TRUE(dependencies.source_model);
    EXPECT_FALSE(dependencies.external_weights);
  }
}

TEST(PluginExecutionProviderTest, IsConcurrentRunSupported) {
  auto [ep, ort_ep] = test_plugin_ep::MakeTestOrtEp();

  {
    ort_ep->IsConcurrentRunSupported = nullptr;
    ASSERT_TRUE(ep->ConcurrentRunSupported());
  }

  {
    auto concurrent_run_is_unsupported = [](OrtEp* /*this_ptr*/, bool* is_supported) noexcept -> ::OrtStatus* {
      *is_supported = false;
      return nullptr;
    };

    ort_ep->IsConcurrentRunSupported = concurrent_run_is_unsupported;
    ASSERT_FALSE(ep->ConcurrentRunSupported());
  }

#if !defined(ORT_NO_EXCEPTIONS)
  {
    auto failing_fn = [](OrtEp* this_ptr, bool* /*is_supported*/) noexcept -> ::OrtStatus* {
      auto* test_ort_ep = static_cast<test_plugin_ep::TestOrtEp*>(this_ptr);
      return test_ort_ep->ort_api->CreateStatus(OrtErrorCode::ORT_FAIL, "Concurrency? What's that?");
    };

    ort_ep->IsConcurrentRunSupported = failing_fn;
    ASSERT_THROW(ep->ConcurrentRunSupported(), OnnxRuntimeException);
  }
#endif  // !defined(ORT_NO_EXCEPTIONS)
}

TEST(PluginExecutionProviderTest, RegisterOpaqueDataType) {
  const auto& ep_api = Ort::GetEpApi();
  OpaqueValueCallbackState callback_state;
  const OrtDataType* type = nullptr;
  constexpr char domain[] = "com.microsoft.onnxruntime.test.plugin";
  constexpr char name[] = "OpaqueValue";
  const std::string type_string = "opaque(" + std::string(domain) + "," + name + ")";

  ASSERT_ORTSTATUS_OK(ep_api.RegisterOpaqueDataType(domain, name, sizeof(int), CreateOpaqueValue,
                                                    ReleaseOpaqueValue, &callback_state, &type));
  ASSERT_NE(type, nullptr);
  EXPECT_EQ(DataTypeImpl::GetDataType(type_string), reinterpret_cast<MLDataType>(type));

  // Validation failures are reported as statuses, including in builds without exceptions.
  const auto is_error = [](OrtStatus* status) { return !Ort::Status{status}.IsOK(); };
  const OrtDataType* duplicate_type = nullptr;
  EXPECT_TRUE(is_error(ep_api.RegisterOpaqueDataType(domain, name, sizeof(int), CreateOpaqueValue,
                                                     ReleaseOpaqueValue, &callback_state, &duplicate_type)));
  EXPECT_TRUE(is_error(ep_api.RegisterOpaqueDataType("", name, sizeof(int), CreateOpaqueValue,
                                                     ReleaseOpaqueValue, &callback_state, &duplicate_type)));
  EXPECT_TRUE(is_error(ep_api.RegisterOpaqueDataType(domain, "Unused", 0, CreateOpaqueValue,
                                                     ReleaseOpaqueValue, &callback_state, &duplicate_type)));
  EXPECT_TRUE(is_error(ep_api.RegisterOpaqueDataType(domain, "Unused", sizeof(int), CreateOpaqueValue,
                                                     ReleaseOpaqueValue, &callback_state, nullptr)));
  EXPECT_EQ(duplicate_type, nullptr);

  const OrtDataType* other_type = nullptr;
  ASSERT_ORTSTATUS_OK(ep_api.RegisterOpaqueDataType(domain, "OtherOpaqueValue", sizeof(int), CreateOpaqueValue,
                                                    ReleaseOpaqueValue, &callback_state, &other_type));
  const OrtDataType* float_tensor_type = nullptr;
  ASSERT_ORTSTATUS_OK(ep_api.GetTensorDataType(ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &float_tensor_type));

  {
    TestOpaqueKernelContext context(reinterpret_cast<const NonTensorTypeBase*>(type),
                                    DefaultLoggingManager().DefaultLogger());
    EXPECT_EQ(callback_state.created, 2);

    const void* input_value = nullptr;
    ASSERT_ORTSTATUS_OK(ep_api.KernelContext_GetOpaqueInput(
        reinterpret_cast<const OrtKernelContext*>(&context), 0, type, &input_value));
    ASSERT_NE(input_value, nullptr);
    EXPECT_EQ(*static_cast<const int*>(input_value), 42);

    void* output_value = nullptr;
    ASSERT_ORTSTATUS_OK(ep_api.KernelContext_GetOpaqueOutput(
        reinterpret_cast<OrtKernelContext*>(&context), 0, type, &output_value));
    ASSERT_NE(output_value, nullptr);
    EXPECT_EQ(*static_cast<const int*>(output_value), 42);

    Ort::KernelContext cxx_context(reinterpret_cast<OrtKernelContext*>(&context));
    EXPECT_EQ(cxx_context.GetOpaqueInput(0, type), input_value);
    EXPECT_EQ(cxx_context.GetOpaqueOutput(0, type), output_value);

    const auto* ort_context = reinterpret_cast<OrtKernelContext*>(&context);
    const void* rejected_input = nullptr;
    void* rejected_output = nullptr;
    EXPECT_TRUE(is_error(ep_api.KernelContext_GetOpaqueInput(ort_context, 1, type, &rejected_input)));
    EXPECT_TRUE(is_error(ep_api.KernelContext_GetOpaqueOutput(
        const_cast<OrtKernelContext*>(ort_context), 1, type, &rejected_output)));
    EXPECT_TRUE(is_error(ep_api.KernelContext_GetOpaqueInput(ort_context, 0, other_type, &rejected_input)));
    EXPECT_TRUE(is_error(ep_api.KernelContext_GetOpaqueOutput(
        const_cast<OrtKernelContext*>(ort_context), 0, other_type, &rejected_output)));
    EXPECT_TRUE(is_error(ep_api.KernelContext_GetOpaqueInput(ort_context, 0, float_tensor_type, &rejected_input)));
    EXPECT_TRUE(is_error(ep_api.KernelContext_GetOpaqueInput(ort_context, 0, type, nullptr)));
    EXPECT_EQ(rejected_input, nullptr);
    EXPECT_EQ(rejected_output, nullptr);

    const auto* expected_type = reinterpret_cast<MLDataType>(type);
    const auto* input = context.GetInputOrtValue(0);
    OrtValue* output = nullptr;
    ASSERT_STATUS_OK(context.GetOrCreateOutputOrtValue(0, output));
    EXPECT_EQ(input->GetOpaqueData(expected_type), input_value);
    EXPECT_EQ(output->GetMutableOpaqueData(expected_type), output_value);
    *static_cast<int*>(output->GetMutableOpaqueData(expected_type)) = 43;
    EXPECT_EQ(*static_cast<const int*>(output->GetOpaqueData(expected_type)), 43);

#if !defined(ORT_NO_EXCEPTIONS)
    EXPECT_THROW(input->GetOpaqueData(nullptr), OnnxRuntimeException);
    EXPECT_THROW(output->GetMutableOpaqueData(nullptr), OnnxRuntimeException);
    const auto tensor_type = DataTypeImpl::GetType<Tensor>();
    EXPECT_THROW(input->GetOpaqueData(tensor_type), OnnxRuntimeException);
    EXPECT_THROW(output->GetMutableOpaqueData(tensor_type), OnnxRuntimeException);

    OrtValue empty;
    EXPECT_THROW(empty.GetOpaqueData(expected_type), OnnxRuntimeException);
    EXPECT_THROW(empty.GetMutableOpaqueData(expected_type), OnnxRuntimeException);
    empty.Init(nullptr, expected_type, static_cast<DeleteFunc>([](void*) {}));
    EXPECT_THROW(empty.GetOpaqueData(expected_type), OnnxRuntimeException);
    EXPECT_THROW(empty.GetMutableOpaqueData(expected_type), OnnxRuntimeException);

    OrtValue tensor;
    tensor.Init(nullptr, tensor_type, static_cast<DeleteFunc>([](void*) {}));
    EXPECT_THROW(tensor.GetOpaqueData(tensor_type), OnnxRuntimeException);
    EXPECT_THROW(tensor.GetMutableOpaqueData(tensor_type), OnnxRuntimeException);
#endif
  }
  EXPECT_EQ(callback_state.released, 2);

  ASSERT_ORTSTATUS_OK(ep_api.UnregisterOpaqueDataType(type));
  EXPECT_EQ(DataTypeImpl::GetDataType(type_string), nullptr);

  EXPECT_TRUE(is_error(ep_api.UnregisterOpaqueDataType(type)));
  EXPECT_TRUE(is_error(ep_api.UnregisterOpaqueDataType(nullptr)));
  ASSERT_ORTSTATUS_OK(ep_api.UnregisterOpaqueDataType(other_type));
  EXPECT_EQ(callback_state.created, callback_state.released);
}

TEST(PluginExecutionProviderTest, OpaqueDataTypeMatchesDomainAndReportsCreateFailure) {
  const auto& ep_api = Ort::GetEpApi();
  OpaqueValueCallbackState callback_state;
  const OrtDataType* first = nullptr;
  const OrtDataType* second = nullptr;
  const OrtDataType* failing = nullptr;
  ASSERT_ORTSTATUS_OK(ep_api.RegisterOpaqueDataType("com.microsoft.onnxruntime.test.plugin_a", "State", sizeof(int),
                                                    CreateOpaqueValue, ReleaseOpaqueValue, &callback_state, &first));
  ASSERT_ORTSTATUS_OK(ep_api.RegisterOpaqueDataType("com.microsoft.onnxruntime.test.plugin_b", "State", sizeof(int),
                                                    CreateOpaqueValue, ReleaseOpaqueValue, &callback_state, &second));
  ASSERT_ORTSTATUS_OK(ep_api.RegisterOpaqueDataType(
      "com.microsoft.onnxruntime.test.plugin_a", "FailingState", sizeof(int),
      CreateNullOpaqueValue, ReleaseOpaqueValue, &callback_state, &failing));

  // Kernel type constraints match through IsCompatible, so same-name types in other domains must not match.
  const auto* first_type = reinterpret_cast<MLDataType>(first);
  const auto* second_type = reinterpret_cast<MLDataType>(second);
  EXPECT_TRUE(first_type->IsCompatible(*first_type->GetTypeProto()));
  EXPECT_FALSE(first_type->IsCompatible(*second_type->GetTypeProto()));
  EXPECT_FALSE(second_type->IsCompatible(*first_type->GetTypeProto()));

  OrtValue value;
  const Status status = reinterpret_cast<const NonTensorTypeBase*>(failing)->CreateOrtValue(value);
  EXPECT_FALSE(status.IsOK());
  EXPECT_THAT(status.ErrorMessage(), ::testing::HasSubstr("create callback returned null"));
  EXPECT_FALSE(value.IsAllocated());
  EXPECT_EQ(callback_state.released, 0);

  ASSERT_ORTSTATUS_OK(ep_api.UnregisterOpaqueDataType(failing));
  ASSERT_ORTSTATUS_OK(ep_api.UnregisterOpaqueDataType(second));
  ASSERT_ORTSTATUS_OK(ep_api.UnregisterOpaqueDataType(first));
}

// Tests for the Ort::OpSchema C++ wrapper API and Ort::GetOpSchema free function.
// These test the C++ layer over the OrtEpApi OpSchema functions using well-known ONNX operator schemas
// from the global ONNX schema registry.

// Test that GetOpSchema returns null for various not-found cases.
TEST(OpSchemaCxxApiTest, GetOpSchema_NotFound) {
  // Unknown op name
  Ort::OpSchema schema_unknown = Ort::GetOpSchema("NonExistentOpXYZ_12345", 20, "");
  EXPECT_EQ(static_cast<OrtOpSchema*>(schema_unknown), nullptr);

  // Relu was introduced in opset 1, so max_inclusive_version=0 should not find it.
  Ort::OpSchema schema_v0 = Ort::GetOpSchema("Relu", 0, "");
  EXPECT_EQ(static_cast<OrtOpSchema*>(schema_v0), nullptr);

  // Wrong domain
  Ort::OpSchema schema_bad_domain = Ort::GetOpSchema("Relu", 20, "com.nonexistent.domain");
  EXPECT_EQ(static_cast<OrtOpSchema*>(schema_bad_domain), nullptr);
}

// Test version differentiation and "ai.onnx" domain alias normalization.
TEST(OpSchemaCxxApiTest, DifferentVersionsAndDomainAlias) {
  // Relu was introduced in opset 1 and updated in opset 6, 13, and 14.
  // Querying at version 5 should return the opset 1 schema.
  Ort::OpSchema schema_v5 = Ort::GetOpSchema("Relu", 5, "");
  ASSERT_NE(static_cast<OrtOpSchema*>(schema_v5), nullptr);
  EXPECT_EQ(schema_v5.GetSinceVersion(), 1);

  // Querying at version 6 with "ai.onnx" domain alias should return the opset 6 schema.
  Ort::OpSchema schema_v6 = Ort::GetOpSchema("Relu", 6, kOnnxDomainAlias);
  ASSERT_NE(static_cast<OrtOpSchema*>(schema_v6), nullptr);
  EXPECT_EQ(schema_v6.GetSinceVersion(), 6);

  // "ai.onnx" and "" should resolve to the same schema at the same version.
  Ort::OpSchema schema_canonical = Ort::GetOpSchema("Relu", 20, "");
  Ort::OpSchema schema_alias = Ort::GetOpSchema("Relu", 20, kOnnxDomainAlias);
  ASSERT_NE(static_cast<OrtOpSchema*>(schema_canonical), nullptr);
  ASSERT_NE(static_cast<OrtOpSchema*>(schema_alias), nullptr);
  EXPECT_EQ(schema_canonical.GetSinceVersion(), schema_alias.GetSinceVersion());
}

// Test OpSchema methods on the "Add" operator (2 inputs, 1 output, shared constraint T).
// Also tests pointer identity: inputs/output sharing a constraint return the same pointer.
TEST(OpSchemaCxxApiTest, AddSchemaProperties) {
  int opset_version = 20;
  Ort::OpSchema schema = Ort::GetOpSchema("Add", opset_version, "");
  ASSERT_NE(static_cast<OrtOpSchema*>(schema), nullptr);

  // The "since version" will be <= to the opset version used to retrieve the schema.
  EXPECT_LT(schema.GetSinceVersion(), opset_version + 1);
  EXPECT_GT(schema.GetSinceVersion(), 0);

  // Add has 2 inputs: A, B
  ASSERT_EQ(schema.GetNumInputs(), 2u);
  EXPECT_EQ(schema.GetInputName(0), "A");
  EXPECT_EQ(schema.GetInputName(1), "B");

  // Both inputs should have a type constraint named "T"
  Ort::ConstOpSchemaTypeConstraint tc_input0 = schema.GetInputTypeConstraint(0);
  Ort::ConstOpSchemaTypeConstraint tc_input1 = schema.GetInputTypeConstraint(1);
  ASSERT_NE(static_cast<const OrtOpSchemaTypeConstraint*>(tc_input0), nullptr);
  ASSERT_NE(static_cast<const OrtOpSchemaTypeConstraint*>(tc_input1), nullptr);
  EXPECT_EQ(tc_input0.GetTypeParamName(), "T");
  EXPECT_EQ(tc_input1.GetTypeParamName(), "T");

  // Add has 1 output: C
  ASSERT_EQ(schema.GetNumOutputs(), 1u);
  EXPECT_EQ(schema.GetOutputName(0), "C");

  Ort::ConstOpSchemaTypeConstraint tc_output0 = schema.GetOutputTypeConstraint(0);
  ASSERT_NE(static_cast<const OrtOpSchemaTypeConstraint*>(tc_output0), nullptr);
  EXPECT_EQ(tc_output0.GetTypeParamName(), "T");

  // Both inputs and the output share constraint "T" — should return the same pointer.
  EXPECT_EQ(static_cast<const OrtOpSchemaTypeConstraint*>(tc_input0),
            static_cast<const OrtOpSchemaTypeConstraint*>(tc_input1));
  EXPECT_EQ(static_cast<const OrtOpSchemaTypeConstraint*>(tc_input0),
            static_cast<const OrtOpSchemaTypeConstraint*>(tc_output0));
}

// Tests for the OrtOpSchemaTypeConstraint API (per-constraint entity).

// Test type constraints for the Add operator (single constraint T on all inputs/outputs).
TEST(OpSchemaTypeConstraintTest, Add_SingleConstraint) {
  Ort::OpSchema schema = Ort::GetOpSchema("Add", 20, "");
  ASSERT_NE(static_cast<OrtOpSchema*>(schema), nullptr);

  ASSERT_EQ(schema.GetTypeConstraintCount(), 1u);

  // Constraint "T"
  Ort::ConstOpSchemaTypeConstraint tc = schema.GetTypeConstraint(0);
  EXPECT_EQ(tc.GetTypeParamName(), "T");

  // T should allow tensor(float) and tensor(double) among others
  auto allowed_types = tc.GetAllowedTypes();
  EXPECT_GT(allowed_types.size(), 1u);
  EXPECT_THAT(allowed_types, ::testing::Contains("tensor(float)")) << "Expected T to allow tensor(float)";
  EXPECT_THAT(allowed_types, ::testing::Contains("tensor(double)")) << "Expected T to allow tensor(double)";

  // Both inputs use T
  auto input_indices = tc.GetInputIndices();
  ASSERT_EQ(input_indices.size(), 2u);
  EXPECT_EQ(input_indices[0], 0u);
  EXPECT_EQ(input_indices[1], 1u);

  // Output uses T
  auto output_indices = tc.GetOutputIndices();
  ASSERT_EQ(output_indices.size(), 1u);
  EXPECT_EQ(output_indices[0], 0u);
}

// Test type constraints for LSTM (multiple constraints: T and T1).
TEST(OpSchemaTypeConstraintTest, LSTM_MultipleConstraints) {
  Ort::OpSchema schema = Ort::GetOpSchema("LSTM", 20, "");
  ASSERT_NE(static_cast<OrtOpSchema*>(schema), nullptr);

  // LSTM has at least T and T1
  ASSERT_GE(schema.GetTypeConstraintCount(), 2u);

  // Find the T and T1 constraints by name
  const OrtOpSchemaTypeConstraint* t_ptr = nullptr;
  const OrtOpSchemaTypeConstraint* t1_ptr = nullptr;
  Ort::ConstOpSchemaTypeConstraint t_tc{nullptr};
  Ort::ConstOpSchemaTypeConstraint t1_tc{nullptr};
  for (size_t i = 0; i < schema.GetTypeConstraintCount(); ++i) {
    auto tc = schema.GetTypeConstraint(i);
    if (tc.GetTypeParamName() == "T") {
      t_ptr = static_cast<const OrtOpSchemaTypeConstraint*>(tc);
      t_tc = tc;
    } else if (tc.GetTypeParamName() == "T1") {
      t1_ptr = static_cast<const OrtOpSchemaTypeConstraint*>(tc);
      t1_tc = tc;
    }
  }

  ASSERT_NE(t_ptr, nullptr) << "Expected to find type constraint 'T'";
  ASSERT_NE(t1_ptr, nullptr) << "Expected to find type constraint 'T1'";

  // T should include tensor(float) and tensor(double)
  auto t_types = t_tc.GetAllowedTypes();
  EXPECT_GT(t_types.size(), 0u);
  EXPECT_THAT(t_types, ::testing::Contains("tensor(float)")) << "Expected T to allow tensor(float)";
  EXPECT_THAT(t_types, ::testing::Contains("tensor(double)")) << "Expected T to allow tensor(double)";

  // T1 should include tensor(int32) (sequence_lens is int32)
  auto t1_types = t1_tc.GetAllowedTypes();
  EXPECT_GT(t1_types.size(), 0u);

  // T1 is for sequence_lens which is int32
  EXPECT_THAT(t1_types, ::testing::Contains("tensor(int32)")) << "Expected T1 to allow tensor(int32)";

  // T should map to inputs X (0), W (1), R (2), B (3), initial_h (5), initial_c (6), P (7)
  auto t_inputs = t_tc.GetInputIndices();
  EXPECT_EQ(t_inputs.size(), 7u);
  EXPECT_EQ(t_inputs[0], 0u);  // X
  EXPECT_EQ(t_inputs[1], 1u);  // W
  EXPECT_EQ(t_inputs[2], 2u);  // R
  EXPECT_EQ(t_inputs[3], 3u);  // B
  EXPECT_EQ(t_inputs[4], 5u);  // initial_h
  EXPECT_EQ(t_inputs[5], 6u);  // initial_c
  EXPECT_EQ(t_inputs[6], 7u);  // P

  // T should map to outputs Y (0), Y_h (1), Y_c (2)
  auto t_outputs = t_tc.GetOutputIndices();
  ASSERT_EQ(t_outputs.size(), 3u);
  EXPECT_EQ(t_outputs[0], 0u);  // Y
  EXPECT_EQ(t_outputs[1], 1u);  // Y_h
  EXPECT_EQ(t_outputs[2], 2u);  // Y_c

  // T1 should map to the sequence_lens input (index 4)
  auto t1_inputs = t1_tc.GetInputIndices();
  ASSERT_EQ(t1_inputs.size(), 1u);
  EXPECT_EQ(t1_inputs[0], 4u);  // sequence_lens is the 5th input (index 4)

  // T1 should not map to any outputs
  auto t1_outputs = t1_tc.GetOutputIndices();
  EXPECT_EQ(t1_outputs.size(), 0u);
}

#if !defined(ORT_NO_EXCEPTIONS)
// Test out-of-range index for type constraint accessors.
TEST(OpSchemaTypeConstraintTest, OutOfRangeIndex) {
  Ort::OpSchema schema = Ort::GetOpSchema("Add", 20, "");
  ASSERT_NE(static_cast<OrtOpSchema*>(schema), nullptr);

  size_t count = schema.GetTypeConstraintCount();

  // Accessing beyond the count should throw
  EXPECT_THROW(schema.GetTypeConstraint(count), Ort::Exception);
}
#endif  // !defined(ORT_NO_EXCEPTIONS)

TEST(PluginExecutionProviderTest, CreateProfilingEvent_AllCategories) {
  const OrtProfilingEventCategory categories[] = {
      OrtProfilingEventCategory_SESSION,
      OrtProfilingEventCategory_NODE,
      OrtProfilingEventCategory_KERNEL,
      OrtProfilingEventCategory_API,
  };

  for (auto cat : categories) {
    OrtProfilingEvent* event = nullptr;
    Ort::Status status{Ort::GetEpApi().CreateProfilingEvent(
        cat, -1, -1, "test", 0, 0, nullptr, nullptr, 0, &event)};
    Ort::ProfilingEvent cxx_event(event);

    ASSERT_TRUE(status.IsOK()) << "Failed for category " << static_cast<int>(cat);
    ASSERT_NE(event, nullptr);

    OrtProfilingEventCategory actual_cat{};
    ASSERT_ORTSTATUS_OK(Ort::GetEpApi().ProfilingEvent_GetCategory(event, &actual_cat));
    EXPECT_EQ(actual_cat, cat);
  }
}

TEST(PluginExecutionProviderTest, CreateProfilingEvent_NullOutput) {
  const auto& ep_api = Ort::GetEpApi();

  Ort::Status status{ep_api.CreateProfilingEvent(
      OrtProfilingEventCategory_KERNEL, -1, -1,
      "event", 0, 0, nullptr, nullptr, 0, /*out=*/nullptr)};

  ASSERT_FALSE(status.IsOK());
  ASSERT_THAT(status.GetErrorMessage(), ::testing::HasSubstr("output parameter is NULL"));
}

TEST(PluginExecutionProviderTest, ProfilingEvent_GetArgValue_NullKey) {
  const auto& ep_api = Ort::GetEpApi();

  OrtProfilingEvent* event = nullptr;
  ASSERT_ORTSTATUS_OK(ep_api.CreateProfilingEvent(
      OrtProfilingEventCategory_KERNEL, -1, -1,
      "event", 0, 0, nullptr, nullptr, 0, &event));

  Ort::ProfilingEvent cxx_event(event);

  const char* val = nullptr;
  Ort::Status status{ep_api.ProfilingEvent_GetArgValue(event, /*key=*/nullptr, &val)};
  ASSERT_FALSE(status.IsOK());
  ASSERT_THAT(status.GetErrorMessage(), ::testing::HasSubstr("Key parameter is NULL"));
}

TEST(PluginExecutionProviderTest, ProfilingEvent_GetArgValue_NullOutput) {
  const auto& ep_api = Ort::GetEpApi();

  OrtProfilingEvent* event = nullptr;
  ASSERT_ORTSTATUS_OK(ep_api.CreateProfilingEvent(
      OrtProfilingEventCategory_KERNEL, -1, -1,
      "event", 0, 0, nullptr, nullptr, 0, &event));

  Ort::ProfilingEvent cxx_event(event);

  Ort::Status status{ep_api.ProfilingEvent_GetArgValue(event, "key", /*out=*/nullptr)};
  ASSERT_FALSE(status.IsOK());
  ASSERT_THAT(status.GetErrorMessage(), ::testing::HasSubstr("Output parameter is NULL"));
}

#if !defined(ORT_NO_EXCEPTIONS)
TEST(PluginExecutionProviderTest, ProfilingEvent_CxxWrapper) {
  // Test the owning ProfilingEvent C++ wrapper with args.
  std::unordered_map<std::string, std::string> args = {{"op_name", "Conv"},
                                                       {"parent_name", "Conv_node_event"}};

  Ort::ProfilingEvent event(OrtProfilingEventCategory_NODE, /*process_id=*/1, /*thread_id=*/2,
                            "node_exec", /*timestamp_us=*/5000, /*duration_us=*/300,
                            args);

  EXPECT_EQ(event.GetCategory(), OrtProfilingEventCategory_NODE);
  EXPECT_STREQ(event.GetName(), "node_exec");
  EXPECT_EQ(event.GetTimestampUs(), 5000);
  EXPECT_EQ(event.GetDurationUs(), 300);
  EXPECT_EQ(event.GetArgValue("op_name"), args["op_name"]);
  EXPECT_EQ(event.GetArgValue("parent_name"), args["parent_name"]);
  EXPECT_EQ(event.GetArgValue("missing"), nullptr);
}

TEST(PluginExecutionProviderTest, ProfilingEvent_CxxWrapper_ArgsCArrays) {
  std::array<const char*, 2> arg_keys = {"op_name", "parent_name"};
  std::array<const char*, 2> arg_values = {"Conv", "Conv_node_event"};

  Ort::ProfilingEvent event(OrtProfilingEventCategory_NODE, /*process_id=*/1, /*thread_id=*/2,
                            "node_exec", /*timestamp_us=*/5000, /*duration_us=*/300,
                            arg_keys.data(), arg_values.data(), arg_keys.size());

  EXPECT_EQ(event.GetCategory(), OrtProfilingEventCategory_NODE);
  EXPECT_STREQ(event.GetName(), "node_exec");
  EXPECT_EQ(event.GetTimestampUs(), 5000);
  EXPECT_EQ(event.GetDurationUs(), 300);
  EXPECT_STREQ(event.GetArgValue("op_name"), arg_values[0]);
  EXPECT_STREQ(event.GetArgValue("parent_name"), arg_values[1]);
  EXPECT_EQ(event.GetArgValue("missing"), nullptr);
}

TEST(PluginExecutionProviderTest, ProfilingEvent_CxxWrapper_NoArgs) {
  Ort::ProfilingEvent event(OrtProfilingEventCategory_API, -1, -1,
                            "api_call", 0, 100);

  EXPECT_EQ(event.GetCategory(), OrtProfilingEventCategory_API);
  EXPECT_STREQ(event.GetName(), "api_call");
  EXPECT_EQ(event.GetTimestampUs(), 0);
  EXPECT_EQ(event.GetDurationUs(), 100);
  EXPECT_EQ(event.GetArgValue("any_key"), nullptr);
}

TEST(PluginExecutionProviderTest, ProfilingEvent_ConstWrapper) {
  // Create an event, then wrap the raw pointer as ConstProfilingEvent (non-owning).
  Ort::ProfilingEvent owned_event(OrtProfilingEventCategory_KERNEL, 10, 20,
                                  "kernel_op", 999, 111);

  Ort::ConstProfilingEvent const_event = owned_event.GetConst();

  EXPECT_EQ(const_event.GetCategory(), OrtProfilingEventCategory_KERNEL);
  EXPECT_STREQ(const_event.GetName(), "kernel_op");
  EXPECT_EQ(const_event.GetTimestampUs(), 999);
  EXPECT_EQ(const_event.GetDurationUs(), 111);
}
#endif  // !defined(ORT_NO_EXCEPTIONS)

// ---------------------------------------------------------------------------
// Test that CreatePreferredAllocators wraps a Shrink-capable plugin allocator
// as IArena (not just IAllocator), so ShrinkMemoryArenas can find it.
// ---------------------------------------------------------------------------

namespace {

// Minimal fake OrtAllocator with Shrink support.
// Tracks Shrink calls via a counter.
struct FakeArenaOrtAllocator : OrtAllocator {
  int shrink_call_count = 0;
  OrtMemoryInfo* mem_info = nullptr;
};

static void* ORT_API_CALL FakeAlloc(OrtAllocator*, size_t) noexcept { return nullptr; }
static void ORT_API_CALL FakeFree(OrtAllocator*, void*) noexcept {}
static const OrtMemoryInfo* ORT_API_CALL FakeInfo(const OrtAllocator* self) noexcept {
  return static_cast<const FakeArenaOrtAllocator*>(self)->mem_info;
}
static OrtStatus* ORT_API_CALL FakeShrink(OrtAllocator* self) noexcept {
  static_cast<FakeArenaOrtAllocator*>(self)->shrink_call_count++;
  return nullptr;
}
static OrtStatus* ORT_API_CALL FakeGetStats(const OrtAllocator*, OrtKeyValuePairs** out) noexcept {
  ::OrtGetApiBase()->GetApi(ORT_API_VERSION)->CreateKeyValuePairs(out);
  return nullptr;
}

static FakeArenaOrtAllocator MakeFakeArenaAllocator(OrtMemoryInfo* mem_info, bool with_shrink = true) {
  FakeArenaOrtAllocator fa{};
  static_assert(std::is_standard_layout_v<OrtAllocator>);
  std::memset(static_cast<OrtAllocator*>(&fa), 0, sizeof(OrtAllocator));
  fa.version = ORT_API_VERSION;
  fa.mem_info = mem_info;
  fa.Alloc = FakeAlloc;
  fa.Free = FakeFree;
  fa.Info = FakeInfo;
  fa.Shrink = with_shrink ? FakeShrink : nullptr;
  fa.GetStats = FakeGetStats;
  return fa;
}

// Namespace-level storage so C function pointers can access the fake allocator.
static OrtAllocator* g_fake_allocator_for_test = nullptr;
static int g_fake_allocator_release_count = 0;

static OrtStatus* ORT_API_CALL FakeCreateAllocator(OrtEp*, const OrtMemoryInfo*,
                                                   OrtAllocator** out) noexcept {
  *out = g_fake_allocator_for_test;
  return nullptr;
}

static OrtStatus* ORT_API_CALL FakeCreateAllocatorWithError(OrtEp*, const OrtMemoryInfo*,
                                                            OrtAllocator** out) noexcept {
  *out = g_fake_allocator_for_test;
  return Ort::GetApi().CreateStatus(ORT_FAIL, "injected allocator creation failure");
}

static OrtStatus* ORT_API_CALL FakeCreateNullAllocator(OrtEp*, const OrtMemoryInfo*,
                                                       OrtAllocator** out) noexcept {
  *out = nullptr;
  return nullptr;
}

static OrtStatus* ORT_API_CALL UnexpectedFactoryCreateAllocator(OrtEpFactory*, const OrtMemoryInfo*,
                                                                const OrtKeyValuePairs*, OrtAllocator** out) noexcept {
  *out = nullptr;
  return Ort::GetApi().CreateStatus(ORT_FAIL, "Unexpected call to OrtEpFactory::CreateAllocator");
}

static void ORT_API_CALL FakeReleaseAllocator(OrtEpFactory*, OrtAllocator*) noexcept {
  // No-op: tests own the fake allocator lifetime.
}

static void ORT_API_CALL FakeReleaseAllocatorCounting(OrtEpFactory*, OrtAllocator*) noexcept {
  ++g_fake_allocator_release_count;
}

}  // namespace

TEST(PluginExecutionProviderTest, CreatePreferredAllocators_ShrinkCapableAllocatorExposedAsArena) {
  // Set up a device with device_memory_info so CreatePreferredAllocators iterates it.
  auto ort_device = test_plugin_ep::MakeTestOrtDevice(OrtDevice::GPU, OrtDevice::MemType::DEFAULT);
  auto ort_memory_info = std::make_unique<OrtMemoryInfo>("FakeGPU", OrtAllocatorType::OrtDeviceAllocator,
                                                         ort_device, OrtMemTypeDefault);

  // Create the fake arena allocator with Shrink support.
  auto fake_allocator = MakeFakeArenaAllocator(ort_memory_info.get(), /*with_shrink=*/true);
  FakeArenaOrtAllocator* fake_alloc_ptr = &fake_allocator;

  auto ort_hw_device = test_plugin_ep::MakeTestOrtHardwareDevice(OrtHardwareDeviceType_GPU);
  auto ort_ep_device = test_plugin_ep::MakeTestOrtEpDevice(ort_hw_device.get(), ort_memory_info.get());
  std::vector<const OrtEpDevice*> ep_devices{ort_ep_device.get()};

  auto [ep, ort_ep] = test_plugin_ep::MakeTestOrtEp(ep_devices);

  g_fake_allocator_for_test = fake_alloc_ptr;
  ort_ep->CreateAllocator = FakeCreateAllocator;
  test_plugin_ep::g_test_ort_ep_factory.CreateAllocator = UnexpectedFactoryCreateAllocator;
  test_plugin_ep::g_test_ort_ep_factory.ReleaseAllocator = FakeReleaseAllocator;

  auto allocators = ep->CreatePreferredAllocators();
  ASSERT_EQ(allocators.size(), 1u);

  // The allocator supports Shrink, so it should be wrapped as IArena.
  auto* arena = allocators[0]->AsArena();
  ASSERT_NE(arena, nullptr) << "Shrink-capable plugin allocator must be exposed as IArena";

  // Shrink should forward to the fake allocator's Shrink callback.
  ASSERT_EQ(fake_alloc_ptr->shrink_call_count, 0);
  auto status = arena->Shrink();
  ASSERT_TRUE(status.IsOK());
  EXPECT_EQ(fake_alloc_ptr->shrink_call_count, 1);
}

TEST(PluginExecutionProviderTest, CreatePreferredAllocators_NonShrinkAllocatorNotExposedAsArena) {
  auto ort_device = test_plugin_ep::MakeTestOrtDevice(OrtDevice::GPU, OrtDevice::MemType::DEFAULT);
  auto ort_memory_info = std::make_unique<OrtMemoryInfo>("FakeGPU", OrtAllocatorType::OrtDeviceAllocator,
                                                         ort_device, OrtMemTypeDefault);

  auto fake_allocator = MakeFakeArenaAllocator(ort_memory_info.get(), /*with_shrink=*/false);
  FakeArenaOrtAllocator* fake_alloc_ptr = &fake_allocator;

  auto ort_hw_device = test_plugin_ep::MakeTestOrtHardwareDevice(OrtHardwareDeviceType_GPU);
  auto ort_ep_device = test_plugin_ep::MakeTestOrtEpDevice(ort_hw_device.get(), ort_memory_info.get());
  std::vector<const OrtEpDevice*> ep_devices{ort_ep_device.get()};

  auto [ep, ort_ep] = test_plugin_ep::MakeTestOrtEp(ep_devices);

  g_fake_allocator_for_test = fake_alloc_ptr;
  ort_ep->CreateAllocator = FakeCreateAllocator;
  test_plugin_ep::g_test_ort_ep_factory.CreateAllocator = UnexpectedFactoryCreateAllocator;
  test_plugin_ep::g_test_ort_ep_factory.ReleaseAllocator = FakeReleaseAllocator;

  auto allocators = ep->CreatePreferredAllocators();
  ASSERT_EQ(allocators.size(), 1u);

  // Without Shrink, the allocator should NOT be exposed as IArena.
  EXPECT_EQ(allocators[0]->AsArena(), nullptr)
      << "Non-Shrink allocator must not be exposed as IArena";
}

#if !defined(ORT_NO_EXCEPTIONS)
TEST(PluginExecutionProviderTest, CreatePreferredAllocators_ReleasesReturnedAllocatorOnError) {
  auto ort_device = test_plugin_ep::MakeTestOrtDevice(OrtDevice::GPU, OrtDevice::MemType::DEFAULT);
  auto ort_memory_info = std::make_unique<OrtMemoryInfo>("FakeGPU", OrtAllocatorType::OrtDeviceAllocator,
                                                         ort_device, OrtMemTypeDefault);
  auto fake_allocator = MakeFakeArenaAllocator(ort_memory_info.get());
  auto ort_hw_device = test_plugin_ep::MakeTestOrtHardwareDevice(OrtHardwareDeviceType_GPU);
  auto ort_ep_device = test_plugin_ep::MakeTestOrtEpDevice(ort_hw_device.get(), ort_memory_info.get());
  std::vector<const OrtEpDevice*> ep_devices{ort_ep_device.get()};
  auto [ep, ort_ep] = test_plugin_ep::MakeTestOrtEp(ep_devices);

  g_fake_allocator_for_test = &fake_allocator;
  g_fake_allocator_release_count = 0;
  ort_ep->CreateAllocator = FakeCreateAllocatorWithError;
  test_plugin_ep::g_test_ort_ep_factory.CreateAllocator = UnexpectedFactoryCreateAllocator;
  test_plugin_ep::g_test_ort_ep_factory.ReleaseAllocator = FakeReleaseAllocatorCounting;

  try {
    static_cast<void>(ep->CreatePreferredAllocators());
    FAIL() << "Expected allocator creation to fail";
  } catch (const OnnxRuntimeException& ex) {
    EXPECT_THAT(ex.what(), ::testing::HasSubstr("injected allocator creation failure"));
  }
  EXPECT_EQ(g_fake_allocator_release_count, 1);
}
#endif  // !defined(ORT_NO_EXCEPTIONS)

TEST(PluginExecutionProviderTest, CreatePreferredAllocators_AllowsNullAllocator) {
  auto ort_device = test_plugin_ep::MakeTestOrtDevice(OrtDevice::GPU, OrtDevice::MemType::DEFAULT);
  auto ort_memory_info = std::make_unique<OrtMemoryInfo>("FakeGPU", OrtAllocatorType::OrtDeviceAllocator,
                                                         ort_device, OrtMemTypeDefault);
  auto ort_hw_device = test_plugin_ep::MakeTestOrtHardwareDevice(OrtHardwareDeviceType_GPU);
  auto ort_ep_device = test_plugin_ep::MakeTestOrtEpDevice(ort_hw_device.get(), ort_memory_info.get());
  std::vector<const OrtEpDevice*> ep_devices{ort_ep_device.get()};
  auto [ep, ort_ep] = test_plugin_ep::MakeTestOrtEp(ep_devices);

  g_fake_allocator_release_count = 0;
  ort_ep->CreateAllocator = FakeCreateNullAllocator;
  test_plugin_ep::g_test_ort_ep_factory.CreateAllocator = UnexpectedFactoryCreateAllocator;
  test_plugin_ep::g_test_ort_ep_factory.ReleaseAllocator = FakeReleaseAllocatorCounting;

  EXPECT_TRUE(ep->CreatePreferredAllocators().empty());
  EXPECT_EQ(g_fake_allocator_release_count, 0);
}

TEST(PluginExecutionProviderTest, CreatePreferredAllocators_AllowsNullFactoryCreateAllocator) {
  test_plugin_ep::TestOrtEpFactory ep_factory;
  auto ort_device = test_plugin_ep::MakeTestOrtDevice(OrtDevice::GPU, OrtDevice::MemType::DEFAULT);
  auto ort_memory_info = std::make_unique<OrtMemoryInfo>("FakeGPU", OrtAllocatorType::OrtDeviceAllocator,
                                                         ort_device, OrtMemTypeDefault);
  auto fake_allocator = MakeFakeArenaAllocator(ort_memory_info.get());
  auto ort_hw_device = test_plugin_ep::MakeTestOrtHardwareDevice(OrtHardwareDeviceType_GPU);
  auto ort_ep_device =
      test_plugin_ep::MakeTestOrtEpDevice(ort_hw_device.get(), ep_factory, ort_memory_info.get(), nullptr);
  std::vector<const OrtEpDevice*> ep_devices{ort_ep_device.get()};
  auto [ep, ort_ep] = test_plugin_ep::MakeTestOrtEp(ep_factory, ep_devices);

  g_fake_allocator_for_test = &fake_allocator;
  ort_ep->CreateAllocator = FakeCreateAllocator;
  ep_factory.CreateAllocator = nullptr;
  ep_factory.ReleaseAllocator = FakeReleaseAllocator;

  auto allocators = ep->CreatePreferredAllocators();
  ASSERT_EQ(allocators.size(), 1u);
}

TEST(PluginExecutionProviderTest, CreatePreferredAllocators_AllowsNoCreateAllocatorCallbacks) {
  test_plugin_ep::TestOrtEpFactory ep_factory;
  auto ort_device = test_plugin_ep::MakeTestOrtDevice(OrtDevice::GPU, OrtDevice::MemType::DEFAULT);
  auto ort_memory_info = std::make_unique<OrtMemoryInfo>("FakeGPU", OrtAllocatorType::OrtDeviceAllocator,
                                                         ort_device, OrtMemTypeDefault);
  auto ort_hw_device = test_plugin_ep::MakeTestOrtHardwareDevice(OrtHardwareDeviceType_GPU);
  auto ort_ep_device =
      test_plugin_ep::MakeTestOrtEpDevice(ort_hw_device.get(), ep_factory, ort_memory_info.get(), nullptr);
  std::vector<const OrtEpDevice*> ep_devices{ort_ep_device.get()};
  auto [ep, ort_ep] = test_plugin_ep::MakeTestOrtEp(ep_factory, ep_devices);

  ort_ep->CreateAllocator = nullptr;
  ep_factory.CreateAllocator = nullptr;
  ep_factory.ReleaseAllocator = nullptr;

  EXPECT_TRUE(ep->CreatePreferredAllocators().empty());
}

TEST(PluginExecutionProviderTest, CreateAndWrapEpAllocator_AllowsNoCreateAllocatorCallbacks) {
  test_plugin_ep::TestOrtEpFactory ep_factory;
  auto ort_device = test_plugin_ep::MakeTestOrtDevice(OrtDevice::GPU, OrtDevice::MemType::DEFAULT);
  OrtMemoryInfo ort_memory_info{"FakeGPU", OrtAllocatorType::OrtDeviceAllocator, ort_device, OrtMemTypeDefault};

  AllocatorPtr allocator;
  OrtAllocator* raw_allocator = nullptr;
  ASSERT_STATUS_OK(ep_allocator_utils::CreateAndWrapEpAllocator(
      ep_factory, ort_memory_info, nullptr, allocator, &raw_allocator));
  EXPECT_EQ(allocator, nullptr);
  EXPECT_EQ(raw_allocator, nullptr);
}

TEST(PluginExecutionProviderTest, CreateAndWrapEpAllocator_RejectsMissingReleaseAllocator) {
  test_plugin_ep::TestOrtEpFactory ep_factory;
  auto ort_device = test_plugin_ep::MakeTestOrtDevice(OrtDevice::GPU, OrtDevice::MemType::DEFAULT);
  OrtMemoryInfo ort_memory_info{"FakeGPU", OrtAllocatorType::OrtDeviceAllocator, ort_device, OrtMemTypeDefault};
  test_plugin_ep::TestOrtEp ort_ep;

  ort_ep.CreateAllocator = FakeCreateAllocator;
  ep_factory.CreateAllocator = nullptr;
  ep_factory.ReleaseAllocator = nullptr;

  AllocatorPtr allocator;
  const auto status = ep_allocator_utils::CreateAndWrapEpAllocator(
      &ort_ep, ep_factory, ort_memory_info, nullptr, allocator);
  ASSERT_FALSE(status.IsOK());
  EXPECT_THAT(status.ErrorMessage(), ::testing::HasSubstr("OrtEpFactory must implement ReleaseAllocator"));
}

#if !defined(ORT_NO_EXCEPTIONS)
TEST(PluginExecutionProviderTest, CreatePreferredAllocators_RejectsAllocatorWithNullMemoryInfo) {
  auto ort_device = test_plugin_ep::MakeTestOrtDevice(OrtDevice::GPU, OrtDevice::MemType::DEFAULT);
  auto ort_memory_info = std::make_unique<OrtMemoryInfo>("FakeGPU", OrtAllocatorType::OrtDeviceAllocator,
                                                         ort_device, OrtMemTypeDefault);
  auto fake_allocator = MakeFakeArenaAllocator(nullptr);
  auto ort_hw_device = test_plugin_ep::MakeTestOrtHardwareDevice(OrtHardwareDeviceType_GPU);
  auto ort_ep_device = test_plugin_ep::MakeTestOrtEpDevice(ort_hw_device.get(), ort_memory_info.get());
  std::vector<const OrtEpDevice*> ep_devices{ort_ep_device.get()};
  auto [ep, ort_ep] = test_plugin_ep::MakeTestOrtEp(ep_devices);

  g_fake_allocator_for_test = &fake_allocator;
  g_fake_allocator_release_count = 0;
  ort_ep->CreateAllocator = FakeCreateAllocator;
  test_plugin_ep::g_test_ort_ep_factory.CreateAllocator = UnexpectedFactoryCreateAllocator;
  test_plugin_ep::g_test_ort_ep_factory.ReleaseAllocator = FakeReleaseAllocatorCounting;

  try {
    static_cast<void>(ep->CreatePreferredAllocators());
    FAIL() << "Expected allocator validation to fail";
  } catch (const OnnxRuntimeException& ex) {
    EXPECT_THAT(ex.what(), ::testing::HasSubstr("OrtEp returned an allocator with null memory info."));
  }
  EXPECT_EQ(g_fake_allocator_release_count, 1);
}
#endif  // !defined(ORT_NO_EXCEPTIONS)

#if !defined(ORT_MINIMAL_BUILD) || defined(ORT_EXTENDED_MINIMAL_BUILD)
namespace {

// What the host handed OrtEpFactory::CreateAllocator while creating a PluginExecutionProvider's allocators.
struct CapturedAllocatorOptions {
  int calls{0};
  std::optional<std::string> device_mem_limit;
};

CapturedAllocatorOptions g_captured_allocator_options;

OrtStatus* ORT_API_CALL CapturingFactoryCreateAllocator(OrtEpFactory*, const OrtMemoryInfo*,
                                                        const OrtKeyValuePairs* options,
                                                        OrtAllocator** out) noexcept {
  ++g_captured_allocator_options.calls;
  if (options != nullptr) {
    if (const char* limit = Ort::GetApi().GetKeyValue(options, "gpu_device_mem_limit")) {
      g_captured_allocator_options.device_mem_limit = limit;
    }
  }
  *out = nullptr;
  return nullptr;
}

const char* ORT_API_CALL CudaEpName(const OrtEp*) noexcept {
  return kCudaExecutionProvider;
}

// Creates the allocators of a PluginExecutionProvider built from `session_config` and reports what its factory saw.
CapturedAllocatorOptions CaptureAllocatorOptions(
    bool is_cuda_ep, const std::vector<std::pair<std::string, std::string>>& session_config) {
  g_captured_allocator_options = {};

  auto ort_device = test_plugin_ep::MakeTestOrtDevice(OrtDevice::GPU, OrtDevice::MemType::DEFAULT);
  auto ort_memory_info = std::make_unique<OrtMemoryInfo>("FakeGPU", OrtAllocatorType::OrtDeviceAllocator,
                                                         ort_device, OrtMemTypeDefault);
  auto ort_hw_device = test_plugin_ep::MakeTestOrtHardwareDevice(OrtHardwareDeviceType_GPU);

  test_plugin_ep::TestOrtEpFactory ep_factory;
  ep_factory.CreateAllocator = CapturingFactoryCreateAllocator;
  ep_factory.ReleaseAllocator = FakeReleaseAllocator;
  auto ort_ep_device = test_plugin_ep::MakeTestOrtEpDevice(ort_hw_device.get(), ep_factory, ort_memory_info.get(),
                                                           /*host_accessible_memory_info*/ nullptr);

  Ort::SessionOptions session_options;
  for (const auto& [key, value] : session_config) {
    session_options.AddConfigEntry(key.c_str(), value.c_str());
  }

  auto [ep, ort_ep] = test_plugin_ep::MakeTestOrtEp(
      ep_factory, {ort_ep_device.get()},
      [is_cuda_ep](test_plugin_ep::TestOrtEp& test_ep) {
        if (is_cuda_ep) {
          test_ep.GetName = CudaEpName;
        }
      },
      &session_options);

  static_cast<void>(ep->CreatePreferredAllocators());
  return g_captured_allocator_options;
}

}  // namespace

// session.moe.offload.gpu_device_mem_limit is a session-level key, not an ep.cuda.* option. The host hands it to the
// CUDA plugin EP's allocator factory so an allocator request that no pending session account owns still gets the limit.
TEST(PluginExecutionProviderTest, CreatePreferredAllocators_ForwardsSessionDeviceMemLimitToCudaEp) {
  const auto captured = CaptureAllocatorOptions(
      /*is_cuda_ep*/ true, {{kOrtSessionOptionsMoeOffloadGpuDeviceMemLimit, "4096"}});

  EXPECT_EQ(captured.calls, 1);
  ASSERT_TRUE(captured.device_mem_limit.has_value());
  EXPECT_EQ(*captured.device_mem_limit, "4096");
}

TEST(PluginExecutionProviderTest, CreatePreferredAllocators_OmitsDeviceMemLimitWhenSessionKeyIsUnset) {
  const auto captured = CaptureAllocatorOptions(/*is_cuda_ep*/ true, {{"ep.cuda.arena.max_mem", "2097152"}});

  EXPECT_EQ(captured.calls, 1);
  EXPECT_FALSE(captured.device_mem_limit.has_value());
}

TEST(PluginExecutionProviderTest, CreatePreferredAllocators_DoesNotForwardDeviceMemLimitToOtherEps) {
  const auto captured = CaptureAllocatorOptions(
      /*is_cuda_ep*/ false, {{kOrtSessionOptionsMoeOffloadGpuDeviceMemLimit, "4096"}});

  EXPECT_EQ(captured.calls, 1);
  EXPECT_FALSE(captured.device_mem_limit.has_value());
}

// The limit is spelled only as the session-level key; an EP-scoped spelling is not an alias for it.
TEST(PluginExecutionProviderTest, CreatePreferredAllocators_IgnoresEpScopedDeviceMemLimit) {
  const auto captured = CaptureAllocatorOptions(/*is_cuda_ep*/ true, {{"ep.cuda.gpu_device_mem_limit", "4096"}});

  EXPECT_EQ(captured.calls, 1);
  EXPECT_FALSE(captured.device_mem_limit.has_value());
}
#endif  // !defined(ORT_MINIMAL_BUILD) || defined(ORT_EXTENDED_MINIMAL_BUILD)

TEST(PluginExecutionProviderTest, IsGraphCaptureEnabled) {
  auto [ep, ort_ep] = test_plugin_ep::MakeTestOrtEp();

  {
    // NULL function pointer should return false (default behavior).
    ort_ep->IsGraphCaptureEnabled = nullptr;
    ASSERT_FALSE(ep->IsGraphCaptureEnabled());
  }

  {
    // Non-NULL implementation returning true.
    // IsGraphCaptured and ReplayGraph must also be set for IsGraphCaptureEnabled() to return true.
    auto graph_capture_enabled = [](const OrtEp* /*this_ptr*/) noexcept -> bool {
      return true;
    };
    auto is_graph_captured = [](const OrtEp* /*this_ptr*/, int /*graph_annotation_id*/) noexcept -> bool {
      return false;
    };
    auto replay_graph = [](OrtEp* /*this_ptr*/, int /*graph_annotation_id*/) noexcept -> ::OrtStatus* {
      return nullptr;
    };
    ort_ep->IsGraphCaptureEnabled = graph_capture_enabled;
    ort_ep->IsGraphCaptured = is_graph_captured;
    ort_ep->ReplayGraph = replay_graph;
    ASSERT_TRUE(ep->IsGraphCaptureEnabled());
    ort_ep->IsGraphCaptureEnabled = nullptr;  // Restore.
    ort_ep->IsGraphCaptured = nullptr;        // Restore.
    ort_ep->ReplayGraph = nullptr;            // Restore.
  }

  {
    // Non-NULL implementation returning false.
    auto graph_capture_disabled = [](const OrtEp* /*this_ptr*/) noexcept -> bool {
      return false;
    };
    ort_ep->IsGraphCaptureEnabled = graph_capture_disabled;
    ASSERT_FALSE(ep->IsGraphCaptureEnabled());
  }

  {
    // Backward compatibility: version < 26 should return false even if function pointer is set.
    auto graph_capture_enabled = [](const OrtEp* /*this_ptr*/) noexcept -> bool {
      return true;
    };
    ort_ep->IsGraphCaptureEnabled = graph_capture_enabled;
    ort_ep->ort_version_supported = 25;
    ASSERT_FALSE(ep->IsGraphCaptureEnabled());
    ort_ep->ort_version_supported = ORT_API_VERSION;  // Restore.
  }

  {
    // IsGraphCaptureEnabled returns true but IsGraphCaptured is NULL.
    // Should return false because ORT-managed graph capture requires IsGraphCaptured.
    auto graph_capture_enabled = [](const OrtEp* /*this_ptr*/) noexcept -> bool {
      return true;
    };
    auto replay_graph = [](OrtEp* /*this_ptr*/, int /*graph_annotation_id*/) noexcept -> ::OrtStatus* {
      return nullptr;
    };
    ort_ep->IsGraphCaptureEnabled = graph_capture_enabled;
    ort_ep->IsGraphCaptured = nullptr;
    ort_ep->ReplayGraph = replay_graph;
    ASSERT_FALSE(ep->IsGraphCaptureEnabled());
    ort_ep->IsGraphCaptureEnabled = nullptr;  // Restore.
    ort_ep->ReplayGraph = nullptr;            // Restore.
  }

  {
    // IsGraphCaptureEnabled returns true but ReplayGraph is NULL.
    // Should return false because ORT-managed graph capture requires ReplayGraph.
    auto graph_capture_enabled = [](const OrtEp* /*this_ptr*/) noexcept -> bool {
      return true;
    };
    auto is_graph_captured = [](const OrtEp* /*this_ptr*/, int /*graph_annotation_id*/) noexcept -> bool {
      return false;
    };
    ort_ep->IsGraphCaptureEnabled = graph_capture_enabled;
    ort_ep->IsGraphCaptured = is_graph_captured;
    ort_ep->ReplayGraph = nullptr;
    ASSERT_FALSE(ep->IsGraphCaptureEnabled());
    ort_ep->IsGraphCaptureEnabled = nullptr;  // Restore.
    ort_ep->IsGraphCaptured = nullptr;        // Restore.
  }
}

TEST(PluginExecutionProviderTest, IsGraphCaptured) {
  auto [ep, ort_ep] = test_plugin_ep::MakeTestOrtEp();

  {
    // NULL function pointer should return false (default behavior).
    ort_ep->IsGraphCaptured = nullptr;
    ASSERT_FALSE(ep->IsGraphCaptured(0));
  }

  {
    // Non-NULL implementation that checks graph_annotation_id.
    auto graph_captured_for_id_42 = [](const OrtEp* /*this_ptr*/, int graph_annotation_id) noexcept -> bool {
      return graph_annotation_id == 42;
    };
    ort_ep->IsGraphCaptured = graph_captured_for_id_42;
    ASSERT_TRUE(ep->IsGraphCaptured(42));
    ASSERT_FALSE(ep->IsGraphCaptured(0));
    ASSERT_FALSE(ep->IsGraphCaptured(-1));
  }

  {
    // Backward compatibility: version < 26 should return false even if function pointer is set.
    auto always_captured = [](const OrtEp* /*this_ptr*/, int /*graph_annotation_id*/) noexcept -> bool {
      return true;
    };
    ort_ep->IsGraphCaptured = always_captured;
    ort_ep->ort_version_supported = 25;
    ASSERT_FALSE(ep->IsGraphCaptured(0));
    ort_ep->ort_version_supported = ORT_API_VERSION;  // Restore.
  }
}

TEST(PluginExecutionProviderTest, ReplayGraph) {
  auto [ep, ort_ep] = test_plugin_ep::MakeTestOrtEp();

  {
    // NULL function pointer should return OK (default behavior).
    ort_ep->ReplayGraph = nullptr;
    ASSERT_STATUS_OK(ep->ReplayGraph(0));
  }

  {
    // Non-NULL implementation returning OK.
    auto replay_ok = [](OrtEp* /*this_ptr*/, int /*graph_annotation_id*/) noexcept -> ::OrtStatus* {
      return nullptr;
    };
    ort_ep->ReplayGraph = replay_ok;
    ASSERT_STATUS_OK(ep->ReplayGraph(0));
  }

  {
    // Non-NULL implementation returning an error.
    auto replay_fail = [](OrtEp* this_ptr, int /*graph_annotation_id*/) noexcept -> ::OrtStatus* {
      auto* test_ort_ep = static_cast<test_plugin_ep::TestOrtEp*>(this_ptr);
      return test_ort_ep->ort_api->CreateStatus(OrtErrorCode::ORT_FAIL, "Graph replay failed");
    };
    ort_ep->ReplayGraph = replay_fail;
    auto status = ep->ReplayGraph(0);
    ASSERT_FALSE(status.IsOK());
    ASSERT_THAT(status.ErrorMessage(), ::testing::HasSubstr("Graph replay failed"));
  }

  {
    // Backward compatibility: version < 26 should return OK even if function pointer is set.
    auto replay_fail = [](OrtEp* this_ptr, int /*graph_annotation_id*/) noexcept -> ::OrtStatus* {
      auto* test_ort_ep = static_cast<test_plugin_ep::TestOrtEp*>(this_ptr);
      return test_ort_ep->ort_api->CreateStatus(OrtErrorCode::ORT_FAIL, "Should not be called");
    };
    ort_ep->ReplayGraph = replay_fail;
    ort_ep->ort_version_supported = 25;
    ASSERT_STATUS_OK(ep->ReplayGraph(0));
    ort_ep->ort_version_supported = ORT_API_VERSION;  // Restore.
  }
}

TEST(PluginExecutionProviderTest, ReleaseCapturedGraph) {
  auto [ep, ort_ep] = test_plugin_ep::MakeTestOrtEp();

  {
    // NULL function pointer should return OK (default behavior).
    ort_ep->ReleaseCapturedGraph = nullptr;
    ASSERT_STATUS_OK(ep->ReleaseCapturedGraph(0));
  }

  {
    // Non-NULL implementation returning OK.
    auto release_ok = [](OrtEp* /*this_ptr*/, int /*graph_annotation_id*/) noexcept -> ::OrtStatus* {
      return nullptr;
    };
    ort_ep->ReleaseCapturedGraph = release_ok;
    ASSERT_STATUS_OK(ep->ReleaseCapturedGraph(0));
  }

  {
    // Non-NULL implementation returning an error.
    auto release_fail = [](OrtEp* this_ptr, int /*graph_annotation_id*/) noexcept -> ::OrtStatus* {
      auto* test_ort_ep = static_cast<test_plugin_ep::TestOrtEp*>(this_ptr);
      return test_ort_ep->ort_api->CreateStatus(OrtErrorCode::ORT_FAIL, "Release captured graph failed");
    };
    ort_ep->ReleaseCapturedGraph = release_fail;
    auto status = ep->ReleaseCapturedGraph(0);
    ASSERT_FALSE(status.IsOK());
    ASSERT_THAT(status.ErrorMessage(), ::testing::HasSubstr("Release captured graph failed"));
  }

  {
    // Backward compatibility: version < 27 should return OK even if function pointer is set.
    auto release_fail = [](OrtEp* this_ptr, int /*graph_annotation_id*/) noexcept -> ::OrtStatus* {
      auto* test_ort_ep = static_cast<test_plugin_ep::TestOrtEp*>(this_ptr);
      return test_ort_ep->ort_api->CreateStatus(OrtErrorCode::ORT_FAIL, "Should not be called");
    };
    ort_ep->ReleaseCapturedGraph = release_fail;
    ort_ep->ort_version_supported = 26;
    ASSERT_STATUS_OK(ep->ReleaseCapturedGraph(0));
    ort_ep->ort_version_supported = ORT_API_VERSION;  // Restore.
  }
}

TEST(PluginExecutionProviderTest, GetGraphCaptureNodeAssignmentPolicy) {
  auto [ep, ort_ep] = test_plugin_ep::MakeTestOrtEp();

  {
    // NULL function pointer should return ALL_NODES_ON_EP (strictest default).
    ort_ep->GetGraphCaptureNodeAssignmentPolicy = nullptr;
    ASSERT_EQ(ep->GetGraphCaptureNodeAssignmentPolicy(), OrtGraphCaptureNodeAssignmentPolicy_ALL_NODES_ON_EP);
  }

  {
    // Non-NULL implementation returning ALL_NODES_ON_EP.
    auto all_nodes_on_ep = [](const OrtEp* /*this_ptr*/) noexcept -> OrtGraphCaptureNodeAssignmentPolicy {
      return OrtGraphCaptureNodeAssignmentPolicy_ALL_NODES_ON_EP;
    };
    ort_ep->GetGraphCaptureNodeAssignmentPolicy = all_nodes_on_ep;
    ASSERT_EQ(ep->GetGraphCaptureNodeAssignmentPolicy(), OrtGraphCaptureNodeAssignmentPolicy_ALL_NODES_ON_EP);
  }

  {
    // Non-NULL implementation returning ALLOW_CPU_FOR_SHAPES.
    auto allow_cpu = [](const OrtEp* /*this_ptr*/) noexcept -> OrtGraphCaptureNodeAssignmentPolicy {
      return OrtGraphCaptureNodeAssignmentPolicy_ALLOW_CPU_FOR_SHAPES;
    };
    ort_ep->GetGraphCaptureNodeAssignmentPolicy = allow_cpu;
    ASSERT_EQ(ep->GetGraphCaptureNodeAssignmentPolicy(), OrtGraphCaptureNodeAssignmentPolicy_ALLOW_CPU_FOR_SHAPES);
  }

  {
    // Backward compatibility: version < 26 should return ALL_NODES_ON_EP even if function pointer is set.
    auto allow_cpu = [](const OrtEp* /*this_ptr*/) noexcept -> OrtGraphCaptureNodeAssignmentPolicy {
      return OrtGraphCaptureNodeAssignmentPolicy_ALLOW_CPU_FOR_SHAPES;
    };
    ort_ep->GetGraphCaptureNodeAssignmentPolicy = allow_cpu;
    ort_ep->ort_version_supported = 25;
    ASSERT_EQ(ep->GetGraphCaptureNodeAssignmentPolicy(), OrtGraphCaptureNodeAssignmentPolicy_ALL_NODES_ON_EP);
    ort_ep->ort_version_supported = ORT_API_VERSION;  // Restore.
  }
}

// Helper: create a no-threshold resource accountant via the real factory (config ",").
static IResourceAccountant* CreateNoThresholdAccountant(std::optional<ResourceAccountantMap>& acc_map) {
  ConfigOptions config;
  EXPECT_STATUS_OK(config.AddConfigEntry(kOrtSessionOptionsResourceCudaPartitioningSettings, ","));
  EXPECT_STATUS_OK(CreateAccountants(config, /*model_path=*/{}, acc_map));
  auto it = acc_map->find(kCudaExecutionProvider);
  return it != acc_map->end() ? it->second.get() : nullptr;
}

#if !defined(DISABLE_CONTRIB_OPS)
TEST(PluginExecutionProviderTest, GetCapability_CudaGqaRequiresProvenEstimate) {
  enum class AccountingMode {
    None,
    AdHoc,
    Profile,
  };
  const auto run_test = [](bool fuse_nodes, AccountingMode accounting_mode, bool previously_assigned,
                           const char* ep_name, const char* envelope) {
    const bool use_accountant = accounting_mode != AccountingMode::None;
    const bool use_profile = accounting_mode == AccountingMode::Profile;
    SCOPED_TRACE(::testing::Message() << "fuse_nodes=" << fuse_nodes << ", use_accountant=" << use_accountant
                                      << ", use_profile=" << use_profile
                                      << ", previously_assigned=" << previously_assigned << ", ep_name=" << ep_name
                                      << ", envelope=" << envelope);
    auto [ep, ort_ep] = test_plugin_ep::MakeTestOrtEp({}, [ep_name](test_plugin_ep::TestOrtEp& test_ep) {
      if (std::strcmp(ep_name, kCudaExecutionProvider) == 0) {
        test_ep.GetName = [](const OrtEp*) noexcept { return kCudaExecutionProvider; };
      }
    });
    ort_ep->GetCapability = fuse_nodes ? GetCapabilityTakeAllNodesOneGroup
                                       : [](OrtEp* this_ptr, const OrtGraph* graph,
                                            OrtEpGraphSupportInfo* graph_support_info) noexcept -> OrtStatus* {
      auto* test_ep = static_cast<test_plugin_ep::TestOrtEp*>(this_ptr);
      for (const auto& node : Ort::ConstGraph{graph}.GetNodes()) {
        if (auto* status = test_ep->ep_api->EpGraphSupportInfo_AddSingleNode(graph_support_info, node)) {
          return status;
        }
      }
      return nullptr;
    };

    const auto& logger = DefaultLoggingManager().DefaultLogger();
    Model model("gqa_plugin_capacity", false, logger);
    Graph& graph = model.MainGraph();
    const auto make_arg = [&graph](const char* name, int32_t element_type,
                                   std::initializer_list<int64_t> dimensions) {
      ONNX_NAMESPACE::TypeProto type;
      auto* tensor = type.mutable_tensor_type();
      tensor->set_elem_type(element_type);
      auto* shape = tensor->mutable_shape();
      for (int64_t dimension : dimensions) {
        shape->add_dim()->set_dim_value(dimension);
      }
      return &graph.GetOrCreateNodeArg(name, &type);
    };
    constexpr int32_t kFloat16 = ONNX_NAMESPACE::TensorProto_DataType_FLOAT16;
    constexpr int32_t kInt32 = ONNX_NAMESPACE::TensorProto_DataType_INT32;
    auto* query = make_arg("query", kFloat16, {1, 1, 64});
    auto* key = make_arg("key", kFloat16, {1, 1, 32});
    auto* value = make_arg("value", kFloat16, {1, 1, 32});
    auto* past_key = make_arg("past_key", kFloat16, {1, 1, 128, 32});
    auto* past_value = make_arg("past_value", kFloat16, {1, 1, 128, 32});
    auto* seqlens = make_arg("seqlens_k", kInt32, {1});
    auto* total_length = make_arg("total_sequence_length", kInt32, {});
    auto* output = make_arg("output", kFloat16, {1, 1, 64});
    auto* present_key = make_arg("present_key", kFloat16, {1, 1, 128, 32});
    auto* present_value = make_arg("present_value", kFloat16, {1, 1, 128, 32});
    auto& gqa = graph.AddNode("gqa", "GroupQueryAttention", "",
                              {query, key, value, past_key, past_value, seqlens, total_length},
                              {output, present_key, present_value}, nullptr, kMSDomain);
    gqa.AddAttribute("num_heads", int64_t{2});
    gqa.AddAttribute("kv_num_heads", int64_t{1});
    auto* identity_output = make_arg("identity_output", kFloat16, {1, 1, 64});
    graph.AddNode("identity", "Identity", "", {output}, {identity_output});
    ASSERT_STATUS_OK(graph.Resolve());
    if (previously_assigned) {
      gqa.SetExecutionProviderType(ep_name);
    }

    PathString stats_path = ORT_TSTR("gqa_plugin_stats_XXXXXX");
    if (use_profile) {
      FILE* stats_file = nullptr;
      ASSERT_NO_FATAL_FAILURE(CreateTestFile(stats_file, stats_path));
      ASSERT_NE(stats_file, nullptr);
      ASSERT_EQ(std::fclose(stats_file), 0);
    }
    ScopedFileDeleter stats_cleanup(use_profile ? stats_path : PathString{});
    if (use_profile) {
      std::ofstream stats{std::filesystem::path{stats_path}};
      ASSERT_TRUE(stats);
      stats << "#name,input_sizes,initializers_sizes,total_dynamic_sizes,total_temp_allocations\n"
            << IResourceAccountant::MakeUniqueNodeName(gqa) << ",0,0,0,0\n";
      stats.close();
      ASSERT_TRUE(stats);
    }

    ConfigOptions config;
    const std::string settings = (std::strcmp(envelope, "0") == 0 ? "," : "1024,") +
                                 (use_profile ? ToUTF8String(stats_path) : std::string{});
    ASSERT_STATUS_OK(config.AddConfigEntry(kOrtSessionOptionsResourceCudaPartitioningSettings, settings.c_str()));
    ASSERT_STATUS_OK(config.AddConfigEntry(kOrtSessionOptionsCudaGqaWorkspaceMaxTotalSequenceLength, envelope));
    std::optional<ResourceAccountantMap> acc_map;
    ASSERT_STATUS_OK(CreateAccountants(config, /*model_path=*/{}, acc_map));
    auto* accountant = acc_map->at(kCudaExecutionProvider).get();
    if (use_profile) {
      EXPECT_EQ(std::get<size_t>(accountant->ComputeResourceCount(gqa)), 0u);
      EXPECT_EQ(accountant->GetPendingWorkspaceEstimateSelection(gqa.Index()).source,
                WorkspaceEstimateSource::kProfile);
      accountant->ResetForNewPass();
    }
    GraphViewer graph_viewer(graph);
    auto capabilities = ep->GetCapability(graph_viewer, test_plugin_ep::MockKernelLookup(),
                                          GraphOptimizerRegistry(nullptr, nullptr, &logger),
                                          use_accountant ? accountant : nullptr);

    const bool decline_gqa = use_accountant && !previously_assigned &&
                             std::strcmp(ep_name, kCudaExecutionProvider) == 0;
    ASSERT_EQ(capabilities.size(), fuse_nodes ? (decline_gqa ? 0u : 1u) : (decline_gqa ? 1u : 2u));
    if (decline_gqa && !fuse_nodes) {
      ASSERT_EQ(capabilities[0]->sub_graph->nodes.size(), 1u);
      EXPECT_EQ(graph.GetNode(capabilities[0]->sub_graph->nodes[0])->OpType(), "Identity");
      EXPECT_TRUE(capabilities[0]->sub_graph->IsAccountingEnabled());
    }
    EXPECT_FALSE(accountant->IsStopIssued());
  };

  for (bool fuse_nodes : {false, true}) {
    for (AccountingMode accounting_mode : {AccountingMode::None, AccountingMode::AdHoc, AccountingMode::Profile}) {
      for (bool previously_assigned : {false, true}) {
        for (const char* ep_name : {kCudaExecutionProvider, "TestOrtEp"}) {
          for (const char* envelope : {"0", "512"}) {
            run_test(fuse_nodes, accounting_mode, previously_assigned, ep_name, envelope);
          }
        }
      }
    }
  }
}
#endif  // !defined(DISABLE_CONTRIB_OPS)

// Helper: call GetCapability on a mock EP with a no-threshold accountant, returning the accountant for inspection.
static IResourceAccountant* CallGetCapabilityWithAccountant(
    IExecutionProvider& ep,
    test_plugin_ep::TestOrtEp* ort_ep,
    std::optional<ResourceAccountantMap>& acc_map) {
  ort_ep->GetCapability = GetCapabilityTakeAllNodesOneGroup;

  std::shared_ptr<Model> model;
  EXPECT_STATUS_OK(Model::Load(ORT_TSTR("testdata/add_mul_add.onnx"), model, nullptr,
                               DefaultLoggingManager().DefaultLogger()));

  auto* accountant = CreateNoThresholdAccountant(acc_map);
  EXPECT_NE(accountant, nullptr);
  EXPECT_FALSE(accountant->GetThreshold().has_value());

  GraphViewer graph_viewer(model->MainGraph());
  auto& logger = DefaultLoggingManager().DefaultLogger();
  ep.SetLogger(&logger);
  ep.GetCapability(graph_viewer,
                   test_plugin_ep::MockKernelLookup(),
                   GraphOptimizerRegistry(nullptr, nullptr, &logger),
                   accountant);
  return accountant;
}

// GetAvailableResource returns TotalBytes → threshold should be set to that value.
TEST(PluginExecutionProviderTest, GetAvailableResource_SetsThresholdFromTotalBytes) {
  auto [ep, ort_ep] = test_plugin_ep::MakeTestOrtEp();

  constexpr uint64_t kBudget = 42000;

  ort_ep->GetAvailableResource = [](const OrtEp* /*this_ptr*/, OrtResourceCount* available) noexcept -> OrtStatus* {
    *available = OrtResourceCount::FromTotalBytes(42000);
    return nullptr;
  };

  std::optional<ResourceAccountantMap> acc_map;
  auto* accountant = CallGetCapabilityWithAccountant(*ep, ort_ep, acc_map);

  ASSERT_TRUE(accountant->GetThreshold().has_value());
  EXPECT_EQ(std::get<size_t>(*accountant->GetThreshold()), static_cast<size_t>(kBudget));
}

// GetAvailableResource returns None → threshold should remain unset (EP has no info).
TEST(PluginExecutionProviderTest, GetAvailableResource_NoneKindLeavesThresholdUnset) {
  auto [ep, ort_ep] = test_plugin_ep::MakeTestOrtEp();

  ort_ep->GetAvailableResource = [](const OrtEp* /*this_ptr*/, OrtResourceCount* available) noexcept -> OrtStatus* {
    *available = OrtResourceCount::None();
    return nullptr;
  };

  std::optional<ResourceAccountantMap> acc_map;
  auto* accountant = CallGetCapabilityWithAccountant(*ep, ort_ep, acc_map);

  EXPECT_FALSE(accountant->GetThreshold().has_value());
}

// GetAvailableResource returns an error status → threshold should remain unset.
TEST(PluginExecutionProviderTest, GetAvailableResource_ErrorLeavesThresholdUnset) {
  auto [ep, ort_ep] = test_plugin_ep::MakeTestOrtEp();

  ort_ep->GetAvailableResource = [](const OrtEp* this_ptr, OrtResourceCount* /*available*/) noexcept -> OrtStatus* {
    auto* test_ep = static_cast<const test_plugin_ep::TestOrtEp*>(this_ptr);
    return test_ep->ort_api->CreateStatus(ORT_RUNTIME_EXCEPTION, "device unavailable");
  };

  std::optional<ResourceAccountantMap> acc_map;
  auto* accountant = CallGetCapabilityWithAccountant(*ep, ort_ep, acc_map);

  EXPECT_FALSE(accountant->GetThreshold().has_value());
}

// GetAvailableResource is nullptr (old EP) → threshold should remain unset, no crash.
TEST(PluginExecutionProviderTest, GetAvailableResource_NullCallbackLeavesThresholdUnset) {
  auto [ep, ort_ep] = test_plugin_ep::MakeTestOrtEp();

  ort_ep->GetAvailableResource = nullptr;

  std::optional<ResourceAccountantMap> acc_map;
  auto* accountant = CallGetCapabilityWithAccountant(*ep, ort_ep, acc_map);

  EXPECT_FALSE(accountant->GetThreshold().has_value());
}

// OnSessionInitializationEnd is nullptr -> falls back to base class (returns OK).
TEST(PluginExecutionProviderTest, OnSessionInitializationEnd_NullCallback) {
  auto [ep, ort_ep] = test_plugin_ep::MakeTestOrtEp();

  ort_ep->OnSessionInitializationEnd = nullptr;
  ASSERT_STATUS_OK(ep->OnSessionInitializationEnd());
}

// OnSessionInitializationEnd returns OK status.
TEST(PluginExecutionProviderTest, OnSessionInitializationEnd_Success) {
  auto [ep, ort_ep] = test_plugin_ep::MakeTestOrtEp();

  ort_ep->OnSessionInitializationEnd = [](OrtEp* /*this_ptr*/) noexcept -> OrtStatus* {
    return nullptr;
  };

  ASSERT_STATUS_OK(ep->OnSessionInitializationEnd());
}

// OnSessionInitializationEnd returns an error status -> error propagates.
TEST(PluginExecutionProviderTest, OnSessionInitializationEnd_Error) {
  auto [ep, ort_ep] = test_plugin_ep::MakeTestOrtEp();

  ort_ep->OnSessionInitializationEnd = [](OrtEp* this_ptr) noexcept -> OrtStatus* {
    auto* test_ep = static_cast<test_plugin_ep::TestOrtEp*>(this_ptr);
    return test_ep->ort_api->CreateStatus(ORT_RUNTIME_EXCEPTION, "cleanup failed");
  };

  auto status = ep->OnSessionInitializationEnd();
  ASSERT_FALSE(status.IsOK());
  EXPECT_THAT(status.ErrorMessage(), ::testing::HasSubstr("cleanup failed"));
}

// OnSessionInitializationEnd with old ort_version_supported -> falls back to base class even if pointer is set.
TEST(PluginExecutionProviderTest, OnSessionInitializationEnd_OldVersionFallback) {
  auto [ep, ort_ep] = test_plugin_ep::MakeTestOrtEp();

  ort_ep->OnSessionInitializationEnd = [](OrtEp* this_ptr) noexcept -> OrtStatus* {
    auto* test_ep = static_cast<test_plugin_ep::TestOrtEp*>(this_ptr);
    return test_ep->ort_api->CreateStatus(ORT_RUNTIME_EXCEPTION, "should not be called");
  };

  // Simulate an older EP version that doesn't have this field.
  ort_ep->ort_version_supported = 26;

  ASSERT_STATUS_OK(ep->OnSessionInitializationEnd());
}

TEST(PluginDataTransferTest, OwnsAndReleasesImplementation) {
  struct TestDataTransferImpl : OrtDataTransferImpl {
    explicit TestDataTransferImpl(size_t& release_count) : release_count{release_count} {
      Release = [](OrtDataTransferImpl* this_ptr) noexcept {
        auto* impl = static_cast<TestDataTransferImpl*>(this_ptr);
        ++impl->release_count;
        delete impl;
      };
      CanCopy = [](const OrtDataTransferImpl*, const OrtMemoryDevice*, const OrtMemoryDevice*) noexcept {
        return false;
      };
      CopyTensors = [](OrtDataTransferImpl*, const OrtValue**, OrtValue**, OrtSyncStream**, size_t) noexcept {
        return static_cast<OrtStatus*>(nullptr);
      };
    }

    size_t& release_count;
  };

  size_t release_count = 0;
  {
    plugin_ep::DataTransfer data_transfer{
        plugin_ep::OrtDataTransferImplUniquePtr{new TestDataTransferImpl{release_count}}};
  }

  EXPECT_EQ(release_count, 1u);
}

#if !defined(ORT_NO_EXCEPTIONS)
TEST(PluginDataTransferTest, RejectsImplementationWithMissingRequiredFunction) {
  auto make_data_transfer_impl = []() {
    OrtDataTransferImpl impl{};
    impl.Release = [](OrtDataTransferImpl*) noexcept {};
    impl.CanCopy = [](const OrtDataTransferImpl*, const OrtMemoryDevice*, const OrtMemoryDevice*) noexcept {
      return false;
    };
    impl.CopyTensors = [](OrtDataTransferImpl*, const OrtValue**, OrtValue**, OrtSyncStream**, size_t) noexcept {
      return static_cast<OrtStatus*>(nullptr);
    };
    return impl;
  };

  {
    auto impl = make_data_transfer_impl();
    impl.Release = nullptr;
    EXPECT_THROW(plugin_ep::DataTransfer{plugin_ep::OrtDataTransferImplUniquePtr{&impl}}, OnnxRuntimeException);
  }

  {
    auto impl = make_data_transfer_impl();
    impl.CanCopy = nullptr;
    EXPECT_THROW(plugin_ep::DataTransfer{plugin_ep::OrtDataTransferImplUniquePtr{&impl}}, OnnxRuntimeException);
  }

  {
    auto impl = make_data_transfer_impl();
    impl.CopyTensors = nullptr;
    EXPECT_THROW(plugin_ep::DataTransfer{plugin_ep::OrtDataTransferImplUniquePtr{&impl}}, OnnxRuntimeException);
  }
}
#endif

#if !defined(ORT_MINIMAL_BUILD) && !defined(__wasm__)
namespace {

struct ExternalDataLoaderPluginTestContext {
  struct MockDataTransferImpl : OrtDataTransferImpl {
    explicit MockDataTransferImpl(ExternalDataLoaderPluginTestContext& owner) : owner(owner) {
      ort_version_supported = ORT_API_VERSION;
      Release = ReleaseImpl;
      CanCopy = CanCopyImpl;
      CopyTensors = CopyTensorsImpl;
    }

    static void ORT_API_CALL ReleaseImpl(OrtDataTransferImpl* this_ptr) noexcept {
      auto* self = static_cast<MockDataTransferImpl*>(this_ptr);
      ++self->owner.data_transfer_release_count;
      delete self;
    }

    static bool ORT_API_CALL CanCopyImpl(const OrtDataTransferImpl* this_ptr,
                                         const OrtMemoryDevice* src_device,
                                         const OrtMemoryDevice* dst_device) noexcept {
      const auto& ctx = static_cast<const MockDataTransferImpl*>(this_ptr)->owner;
      const auto& src = *static_cast<const OrtDevice*>(src_device);
      const auto& dst = *static_cast<const OrtDevice*>(dst_device);
      if (dst.Type() != OrtDevice::GPU || dst.MemType() != OrtDevice::MemType::DEFAULT) {
        return false;
      }
      if (src.Type() == OrtDevice::GPU && src.MemType() == OrtDevice::MemType::HOST_ACCESSIBLE) {
        return ctx.allow_pinned_to_device;
      }
      if (src.Type() == OrtDevice::CPU) {
        return ctx.allow_pageable_to_device;
      }
      return false;
    }

    static OrtStatus* ORT_API_CALL CopyTensorsImpl(OrtDataTransferImpl*,
                                                   const OrtValue**,
                                                   OrtValue**,
                                                   OrtSyncStream**,
                                                   size_t) noexcept {
      return nullptr;
    }

    ExternalDataLoaderPluginTestContext& owner;
  };

  ExternalDataLoaderPluginTestContext() {
    ResetCallbacks();
  }

  void ResetCallbacks() {
    ep_factory.CreateDataTransfer = CreateDataTransferImpl;
    ep_factory.IsStreamAware = IsStreamAwareImpl;
    ep_factory.CreateSyncStreamForDevice = CreateSyncStreamForDeviceImpl;
    ep_factory.CreateAllocator = CreateAllocatorImpl;
    ep_factory.ReleaseAllocator = FakeReleaseAllocator;

    is_cuda_ep = true;
    is_stream_aware = true;
    create_data_transfer_fails = false;
    create_data_transfer_returns_null = false;
    null_data_transfer_can_copy = false;
    null_data_transfer_copy_tensors = false;
    allow_pinned_to_device = true;
    allow_pageable_to_device = true;
  }

  static OrtStatus* ORT_API_CALL CreateDataTransferImpl(OrtEpFactory* this_ptr,
                                                        OrtDataTransferImpl** out) noexcept {
    auto& ctx = *reinterpret_cast<ExternalDataLoaderPluginTestContext*>(
        reinterpret_cast<char*>(this_ptr) - offsetof(ExternalDataLoaderPluginTestContext, ep_factory));
    if (ctx.create_data_transfer_fails) {
      *out = nullptr;
      return Ort::GetApi().CreateStatus(ORT_FAIL, "simulated CreateDataTransfer failure");
    }
    if (ctx.create_data_transfer_returns_null) {
      *out = nullptr;
      return nullptr;
    }
    auto impl = std::make_unique<MockDataTransferImpl>(ctx);
    if (ctx.null_data_transfer_can_copy) {
      impl->CanCopy = nullptr;
    }
    if (ctx.null_data_transfer_copy_tensors) {
      impl->CopyTensors = nullptr;
    }
    *out = impl.release();
    return nullptr;
  }

  static bool ORT_API_CALL IsStreamAwareImpl(const OrtEpFactory* this_ptr) noexcept {
    const auto& ctx = *reinterpret_cast<const ExternalDataLoaderPluginTestContext*>(
        reinterpret_cast<const char*>(this_ptr) - offsetof(ExternalDataLoaderPluginTestContext, ep_factory));
    return ctx.is_stream_aware;
  }

  static OrtStatus* ORT_API_CALL CreateSyncStreamForDeviceImpl(OrtEpFactory*,
                                                               const OrtMemoryDevice*,
                                                               const OrtKeyValuePairs*,
                                                               OrtSyncStreamImpl** out) noexcept {
    *out = nullptr;
    return nullptr;
  }

  static OrtStatus* ORT_API_CALL EpCreateSyncStreamForDeviceImpl(OrtEp*,
                                                                 const OrtMemoryDevice*,
                                                                 OrtSyncStreamImpl** out) noexcept {
    *out = nullptr;
    return nullptr;
  }

  static OrtStatus* ORT_API_CALL CreateAllocatorImpl(OrtEpFactory*,
                                                     const OrtMemoryInfo*,
                                                     const OrtKeyValuePairs*,
                                                     OrtAllocator** out) noexcept {
    *out = nullptr;
    return nullptr;
  }

  test_plugin_ep::MakeTestOrtEpResult MakeEp(
      const std::vector<std::pair<std::string, std::string>>& session_config = {},
      uint32_t vendor_id = OrtDevice::VendorIds::NVIDIA,
      OrtDevice::DeviceType device_type = OrtDevice::GPU,
      bool include_device_mem_info = true,
      bool include_host_accessible_mem_info = true,
      std::function<void(test_plugin_ep::TestOrtEp&)> extra_setup = nullptr) {
    gpu_device = OrtDevice(device_type, OrtDevice::MemType::DEFAULT, vendor_id, /*device_id*/ 0, /*alignment*/ 16);
    pinned_device = OrtDevice(OrtDevice::GPU, OrtDevice::MemType::HOST_ACCESSIBLE, vendor_id, /*device_id*/ 0,
                              /*alignment*/ 16);
    device_memory_info = std::make_unique<OrtMemoryInfo>(
        "Cuda", OrtAllocatorType::OrtDeviceAllocator, gpu_device, OrtMemTypeDefault);
    host_accessible_memory_info = std::make_unique<OrtMemoryInfo>(
        "CudaPinned", OrtAllocatorType::OrtDeviceAllocator, pinned_device, OrtMemTypeCPUInput);
    hw_device = test_plugin_ep::MakeTestOrtHardwareDevice(
        device_type == OrtDevice::GPU ? OrtHardwareDeviceType_GPU : OrtHardwareDeviceType_CPU);
    ep_device = test_plugin_ep::MakeTestOrtEpDevice(
        hw_device.get(), ep_factory,
        include_device_mem_info ? device_memory_info.get() : nullptr,
        include_host_accessible_mem_info ? host_accessible_memory_info.get() : nullptr);

    Ort::SessionOptions session_options;
    for (const auto& [key, value] : session_config) {
      session_options.AddConfigEntry(key.c_str(), value.c_str());
    }

    return test_plugin_ep::MakeTestOrtEp(
        ep_factory, {ep_device.get()},
        [this, extra_setup](test_plugin_ep::TestOrtEp& test_ep) {
          if (is_cuda_ep) {
            test_ep.GetName = CudaEpName;
          }
          if (extra_setup) {
            extra_setup(test_ep);
          }
        },
        &session_options);
  }

  test_plugin_ep::TestOrtEpFactory ep_factory;
  OrtDevice gpu_device;
  OrtDevice pinned_device;
  std::unique_ptr<OrtMemoryInfo> device_memory_info;
  std::unique_ptr<OrtMemoryInfo> host_accessible_memory_info;
  std::unique_ptr<OrtHardwareDevice> hw_device;
  std::unique_ptr<OrtEpDevice> ep_device;

  bool is_cuda_ep{true};
  bool is_stream_aware{true};
  bool create_data_transfer_fails{false};
  bool create_data_transfer_returns_null{false};
  bool null_data_transfer_can_copy{false};
  bool null_data_transfer_copy_tensors{false};
  bool allow_pinned_to_device{true};
  bool allow_pageable_to_device{true};
  size_t data_transfer_release_count{0};
};

}  // namespace

TEST(PluginExecutionProviderTest, GetExternalDataLoaderSelectionAndConfiguration) {
  ExternalDataLoaderPluginTestContext ctx;

  // Baseline: CUDA plugin with all required callbacks and transfer capabilities returns an enabled loader.
  {
    ctx.ResetCallbacks();
    auto [ep, ort_ep] = ctx.MakeEp();
    auto loader = ep->GetExternalDataLoader();
    ASSERT_NE(loader, nullptr);
    EXPECT_TRUE(loader->IsEnabled());
    EXPECT_TRUE(loader->CanLoad(*ctx.device_memory_info));
    EXPECT_FALSE(loader->CanLoad(*ctx.host_accessible_memory_info));
  }

  // Non-CUDA plugin EPs or non-NVIDIA devices are rejected.
  {
    ctx.ResetCallbacks();
    ctx.is_cuda_ep = false;
    auto [ep, ort_ep] = ctx.MakeEp();
    EXPECT_EQ(ep->GetExternalDataLoader(), nullptr);
  }
  {
    ctx.ResetCallbacks();
    auto [ep, ort_ep] = ctx.MakeEp({}, /*vendor_id=*/0xBE57);
    EXPECT_EQ(ep->GetExternalDataLoader(), nullptr);
  }
  {
    ctx.ResetCallbacks();
    auto [ep, ort_ep] = ctx.MakeEp({}, OrtDevice::VendorIds::NVIDIA, OrtDevice::CPU);
    EXPECT_EQ(ep->GetExternalDataLoader(), nullptr);
  }
  {
    ctx.ResetCallbacks();
    auto [ep, ort_ep] = ctx.MakeEp({}, OrtDevice::VendorIds::NVIDIA, OrtDevice::GPU,
                                   /*include_device_mem_info=*/false, /*include_host_accessible_mem_info=*/true);
    EXPECT_EQ(ep->GetExternalDataLoader(), nullptr);
  }
  {
    ctx.ResetCallbacks();
    auto [ep, ort_ep] = ctx.MakeEp({}, OrtDevice::VendorIds::NVIDIA, OrtDevice::GPU,
                                   /*include_device_mem_info=*/true, /*include_host_accessible_mem_info=*/false);
    EXPECT_EQ(ep->GetExternalDataLoader(), nullptr);
  }

  // Missing required factory/EP callbacks return nullptr.
  {
    ctx.ResetCallbacks();
    ctx.ep_factory.CreateDataTransfer = nullptr;
    auto [ep, ort_ep] = ctx.MakeEp();
    EXPECT_EQ(ep->GetExternalDataLoader(), nullptr);
  }
  {
    ctx.ResetCallbacks();
    ctx.ep_factory.IsStreamAware = nullptr;
    auto [ep, ort_ep] = ctx.MakeEp();
    EXPECT_EQ(ep->GetExternalDataLoader(), nullptr);
  }
  {
    ctx.ResetCallbacks();
    ctx.is_stream_aware = false;
    auto [ep, ort_ep] = ctx.MakeEp();
    EXPECT_EQ(ep->GetExternalDataLoader(), nullptr);
  }
  {
    ctx.ResetCallbacks();
    ctx.ep_factory.CreateSyncStreamForDevice = nullptr;
    auto [ep, ort_ep] = ctx.MakeEp();
    EXPECT_EQ(ep->GetExternalDataLoader(), nullptr);

    ort_ep->CreateSyncStreamForDevice = ExternalDataLoaderPluginTestContext::EpCreateSyncStreamForDeviceImpl;
    EXPECT_NE(ep->GetExternalDataLoader(), nullptr);
  }
  {
    ctx.ResetCallbacks();
    ctx.ep_factory.CreateAllocator = nullptr;
    auto [ep, ort_ep] = ctx.MakeEp();
    EXPECT_EQ(ep->GetExternalDataLoader(), nullptr);

    ort_ep->CreateAllocator = FakeCreateNullAllocator;
    EXPECT_NE(ep->GetExternalDataLoader(), nullptr);
  }

  // Null/failing CreateDataTransfer or incomplete OrtDataTransferImpl callbacks return nullptr.
  {
    ctx.ResetCallbacks();
    ctx.create_data_transfer_fails = true;
    auto [ep, ort_ep] = ctx.MakeEp();
    EXPECT_EQ(ep->GetExternalDataLoader(), nullptr);
  }
  {
    ctx.ResetCallbacks();
    ctx.create_data_transfer_returns_null = true;
    auto [ep, ort_ep] = ctx.MakeEp();
    EXPECT_EQ(ep->GetExternalDataLoader(), nullptr);
  }
  {
    ctx.ResetCallbacks();
    auto [ep, ort_ep] = ctx.MakeEp();
    ctx.ep_factory.CreateDataTransfer = [](OrtEpFactory*, OrtDataTransferImpl** out) noexcept -> OrtStatus* {
      static OrtDataTransferImpl incomplete{};
      incomplete = {};
      incomplete.CanCopy = ExternalDataLoaderPluginTestContext::MockDataTransferImpl::CanCopyImpl;
      incomplete.CopyTensors = ExternalDataLoaderPluginTestContext::MockDataTransferImpl::CopyTensorsImpl;
      *out = &incomplete;
      return nullptr;
    };
    EXPECT_EQ(ep->GetExternalDataLoader(), nullptr);
  }
  {
    ctx.ResetCallbacks();
    ctx.null_data_transfer_can_copy = true;
    const size_t releases_before = ctx.data_transfer_release_count;
    auto [ep, ort_ep] = ctx.MakeEp();
    EXPECT_EQ(ep->GetExternalDataLoader(), nullptr);
    EXPECT_EQ(ctx.data_transfer_release_count, releases_before + 1);
  }
  {
    ctx.ResetCallbacks();
    ctx.null_data_transfer_copy_tensors = true;
    const size_t releases_before = ctx.data_transfer_release_count;
    auto [ep, ort_ep] = ctx.MakeEp();
    EXPECT_EQ(ep->GetExternalDataLoader(), nullptr);
    EXPECT_EQ(ctx.data_transfer_release_count, releases_before + 1);
  }

  // CanCopy rejecting either pinned-to-device or pageable-to-device returns nullptr.
  {
    ctx.ResetCallbacks();
    ctx.allow_pinned_to_device = false;
    const size_t releases_before = ctx.data_transfer_release_count;
    auto [ep, ort_ep] = ctx.MakeEp();
    EXPECT_EQ(ep->GetExternalDataLoader(), nullptr);
    EXPECT_EQ(ctx.data_transfer_release_count, releases_before + 1);
  }
  {
    ctx.ResetCallbacks();
    ctx.allow_pageable_to_device = false;
    const size_t releases_before = ctx.data_transfer_release_count;
    auto [ep, ort_ep] = ctx.MakeEp();
    EXPECT_EQ(ep->GetExternalDataLoader(), nullptr);
    EXPECT_EQ(ctx.data_transfer_release_count, releases_before + 1);
  }

  // Provider option aliases and disablement via reading_threads=0.
  for (const char* key : {"ep.cudaexecutionprovider.external_data_loader_reading_threads",
                          "ep.cuda.external_data_loader_reading_threads",
                          "external_data_loader_reading_threads"}) {
    SCOPED_TRACE(key);
    ctx.ResetCallbacks();
    auto [ep, ort_ep] = ctx.MakeEp({{key, "0"}});
    EXPECT_EQ(ep->GetExternalDataLoader(), nullptr);
  }

  // Canonical EP-prefixed key takes precedence over flat alias and session-level Configure().
  {
    ctx.ResetCallbacks();
    auto [ep, ort_ep] = ctx.MakeEp({
        {"external_data_loader_reading_threads", "0"},
        {"ep.cudaexecutionprovider.external_data_loader_reading_threads", "4"},
    });
    auto loader = ep->GetExternalDataLoader();
    ASSERT_NE(loader, nullptr);
    EXPECT_TRUE(loader->IsEnabled());

    ExternalDataLoaderOptions session_options{};
    session_options.reading_threads = 0;
    ASSERT_STATUS_OK(loader->Configure(session_options));
    EXPECT_TRUE(loader->IsEnabled());
  }

  // Session-level Configure() can disable or validate options when provider options were not explicitly set.
  {
    ctx.ResetCallbacks();
    auto [ep, ort_ep] = ctx.MakeEp();
    auto loader = ep->GetExternalDataLoader();
    ASSERT_NE(loader, nullptr);

    ExternalDataLoaderOptions invalid_options{};
    invalid_options.reading_threads = ExternalDataLoaderOptions::kMaxReadingThreads + 1;
    EXPECT_FALSE(loader->Configure(invalid_options).IsOK());

    ExternalDataLoaderOptions disable_options{};
    disable_options.reading_threads = 0;
    ASSERT_STATUS_OK(loader->Configure(disable_options));
    EXPECT_FALSE(loader->IsEnabled());
  }
}
#endif  // !defined(ORT_MINIMAL_BUILD) && !defined(__wasm__)

}  // namespace onnxruntime::test
