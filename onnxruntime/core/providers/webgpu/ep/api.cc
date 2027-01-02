// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>

#include <gsl/gsl>

#include "ep/api.h"

#include "core/platform/env_var.h"
#include "core/providers/webgpu/ep/factory.h"
#include "core/providers/webgpu/ep/runtime_compatibility.h"
#include "core/session/onnxruntime_env_config_keys.h"

// When this EP is statically linked into the host binary instead of being built as a separate shared library, the
// entry points below are given a `WebGpu_` prefix.
//
// The shared library build must leave the entry points unprefixed, because they are resolved by exact name.
#if defined(ORT_PLUGIN_EP_STATICALLY_LINKED)
#define ORT_PLUGIN_EP_ENTRY_POINT_CONCAT_IMPL(prefix, name) prefix##name
#define ORT_PLUGIN_EP_ENTRY_POINT_CONCAT(prefix, name) ORT_PLUGIN_EP_ENTRY_POINT_CONCAT_IMPL(prefix, name)
#define ORT_PLUGIN_EP_ENTRY_POINT(name) ORT_PLUGIN_EP_ENTRY_POINT_CONCAT(WebGpu_, name)
#else
#define ORT_PLUGIN_EP_ENTRY_POINT(name) name
#endif

// To make symbols visible on macOS/iOS. Only needed when this EP is built as a separate shared library.
#if defined(__APPLE__) && !defined(ORT_PLUGIN_EP_STATICALLY_LINKED)
#define EXPORT_SYMBOL __attribute__((visibility("default")))
#else
#define EXPORT_SYMBOL
#endif

namespace onnxruntime {
namespace webgpu {
void CleanupWebGpuContexts();
void CleanupKernelRegistries();
}  // namespace webgpu
}  // namespace onnxruntime

#if !defined(ORT_PLUGIN_EP_STATICALLY_LINKED)
namespace google {
namespace protobuf {
void ShutdownProtobufLibrary();
}  // namespace protobuf
}  // namespace google
#endif

namespace {
// Set to "1" to allow WebGPU to be advertised against a CPU hardware device when no GPU hardware device is available.
constexpr const char* kAllowSoftwareAdapterEnvironmentVariable = "ORT_WEBGPU_EP_ALLOW_SOFTWARE_ADAPTER";

// The same library can be registered under multiple names, and ORT creates a factory for each registration. All of
// them share this module's global state (default logger, kernel registries, WebGPU contexts), so that state is set up
// with the first factory and cleaned up only when the last one is released.
//
// The mutex is intentionally leaked so that it is still usable if a factory is released during static destruction,
// e.g. from a static OrtEnv's destructor when this EP is statically linked into the host binary.
std::mutex& FactoryLifetimeMutex() {
  static std::mutex* mutex = new std::mutex();
  return *mutex;
}

size_t g_num_factories = 0;  // Guarded by FactoryLifetimeMutex().
}  // namespace

extern "C" {
//
// Public symbols
//
EXPORT_SYMBOL OrtStatus* ORT_PLUGIN_EP_ENTRY_POINT(CreateEpFactories)(
    const char* /*registration_name*/, const OrtApiBase* ort_api_base,
    const OrtLogger* default_logger,
    OrtEpFactory** factories, size_t max_factories, size_t* num_factories) noexcept {
  {
    // Note: We can't use the EXCEPTION_TO_RETURNED_STATUS_BEGIN/EXCEPTION_TO_RETURNED_STATUS_END macros around the
    // call to `onnxruntime::ep::ApiInit()` because they depend on the API to create `OrtStatus`. We need to create an
    // `OrtStatus` more conservatively.

    // Creates an `OrtStatus` for the error or falls back to printing the error message and aborting.
    auto report_error = [](const OrtApiBase* ort_api_base, const char* message) -> OrtStatus* {
      if (ort_api_base != nullptr) {
        // Note: `OrtApi::CreateStatus` has been around since the v1 API, so we'll try to obtain it with the v1 API.
        // The `static_assert` ensures that `CreateStatus` has the same offset in the `OrtApi` struct in v1 and the
        // current version. `OrtApiBase::GetApi()` could theoretically return `OrtApi` structs with different layouts
        // for different versions, but `CreateStatus` has maintained the same offset across all versions so far.
        constexpr size_t kCreateStatusOffsetInV1Api = 0;
        static_assert(offsetof(OrtApi, CreateStatus) / sizeof(void*) == kCreateStatusOffsetInV1Api,
                      "OrtApi::CreateStatus is not at the same offset as it was in the v1 OrtApi.");
        if (const OrtApi* ort_api_v1 = ort_api_base->GetApi(1); ort_api_v1 != nullptr) {
          return ort_api_v1->CreateStatus(OrtErrorCode::ORT_FAIL, message);
        }
      }

      fprintf(stderr, "Error: %s\nUnable to use OrtApi::CreateStatus() to create an OrtStatus. Aborting.\n", message);
      std::abort();
    };

    try {
      // Manual init for the C++ API
      onnxruntime::ep::ApiInit(ort_api_base, ORT_PLUGIN_EP_MIN_ORT_VERSION);
    } catch (const std::exception& e) {
      return report_error(ort_api_base, e.what());
    } catch (...) {
      return report_error(ort_api_base, "Unknown exception");
    }
  }

  EXCEPTION_TO_RETURNED_STATUS_BEGIN

  if (max_factories < 1) {
    return onnxruntime::ep::Api().ort.CreateStatus(ORT_INVALID_ARGUMENT,
                                                   "Not enough space to return EP factory. Need at least one.");
  }

  Ort::KeyValuePairs env_config = Ort::GetEnvConfigEntries();
  onnxruntime::webgpu::ep::Factory::Config factory_config;
  const char* allow_virtual_devices_value = env_config.GetValue(kOrtEnvAllowVirtualDevices);
  factory_config.allow_virtual_devices =
      allow_virtual_devices_value != nullptr && std::strcmp(allow_virtual_devices_value, "1") == 0;

  factory_config.allow_software_adapter =
      onnxruntime::detail::GetEnvironmentVar(kAllowSoftwareAdapterEnvironmentVariable) == "1";

  std::lock_guard<std::mutex> factory_lifetime_lock(FactoryLifetimeMutex());
  const bool is_first_factory = g_num_factories == 0;

  // Initialize the global default logger
  if (is_first_factory) {
    ::onnxruntime::ep::adapter::LoggingManager::CreateDefaultLogger(default_logger);
  }

  // ReleaseEpFactory destroys the logger, but ORT only calls it for a factory returned by this function. If anything
  // fails before the first factory is returned, destroy the logger here instead so that it is not leaked.
  bool factory_returned = false;
  auto destroy_logger_on_failure = gsl::finally([is_first_factory, &factory_returned]() {
    if (is_first_factory && !factory_returned) {
      ::onnxruntime::ep::adapter::LoggingManager::DestroyDefaultLogger();
    }
  });

  if (onnxruntime::webgpu::ep::UseSerializedExecutionMode()) {
    LOGS_DEFAULT(INFO) << "WebGPU EP uses serialized compatibility mode. Serialize all WebGPU operations on the same device. "
                          "Upgrade to the latest ONNX Runtime for concurrent Session execution.";
  }

  if (factory_config.allow_software_adapter) {
    LOGS_DEFAULT(WARNING) << kAllowSoftwareAdapterEnvironmentVariable
                          << "=1: WebGPU EP may use a CPU hardware device to make the WebGPU EP selectable as an ORT "
                             "EP device when no GPU hardware device is available.";
  }

  // Factory could use registration_name or define its own EP name.
  std::unique_ptr<OrtEpFactory> factory =
      std::make_unique<onnxruntime::webgpu::ep::Factory>(factory_config);

  factories[0] = factory.release();
  *num_factories = 1;
  ++g_num_factories;
  factory_returned = true;

  return nullptr;

  EXCEPTION_TO_RETURNED_STATUS_END
}

EXPORT_SYMBOL OrtStatus* ORT_PLUGIN_EP_ENTRY_POINT(ReleaseEpFactory)(OrtEpFactory* factory) noexcept {
  EXCEPTION_TO_RETURNED_STATUS_BEGIN
  std::lock_guard<std::mutex> factory_lifetime_lock(FactoryLifetimeMutex());

  // STEP.1 - Release the factory
  delete static_cast<onnxruntime::webgpu::ep::Factory*>(factory);

  if (g_num_factories > 0) {
    --g_num_factories;
  }

  // Factories from other registrations of this library still use the global state below.
  if (g_num_factories > 0) {
    return nullptr;
  }

  // STEP.2 - Clean up cached kernel registries
  onnxruntime::webgpu::CleanupKernelRegistries();

  // STEP.3 - Clean up WebGPU contexts
  onnxruntime::webgpu::CleanupWebGpuContexts();

  // STEP.4 - Destroy the global default logger wrapper
  ::onnxruntime::ep::adapter::LoggingManager::DestroyDefaultLogger();

#if !defined(ORT_PLUGIN_EP_STATICALLY_LINKED)
  // STEP.5 - Shutdown protobuf library.
  // Only do this when this EP owns the process-global state, i.e. when it is built as a separate library.
  // When statically linked into the host binary, protobuf is shared with the host, which owns its lifetime.
  google::protobuf::ShutdownProtobufLibrary();
#endif

  return nullptr;
  EXCEPTION_TO_RETURNED_STATUS_END
}

}  // extern "C"
