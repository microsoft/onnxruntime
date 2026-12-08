// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#if defined(_WIN32) && !defined(ORT_PLUGIN_EP_STATICALLY_LINKED)
#include <Windows.h>
#endif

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

#if defined(_WIN32) && !defined(ORT_PLUGIN_EP_STATICALLY_LINKED)
namespace google {
namespace protobuf {
void ShutdownProtobufLibrary();
}  // namespace protobuf
}  // namespace google
#endif

namespace {
// Set to "1" to allow WebGPU to be advertised against a CPU hardware device when no GPU hardware device is available.
constexpr const char* kAllowSoftwareAdapterEnvironmentVariable = "ORT_WEBGPU_EP_ALLOW_SOFTWARE_ADAPTER";
}  // namespace

extern "C" {
//
// Public symbols
//
EXPORT_SYMBOL OrtStatus* ORT_PLUGIN_EP_ENTRY_POINT(CreateEpFactories)(
    const char* registration_name, const OrtApiBase* ort_api_base,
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

  const bool use_serialized_execution_mode = onnxruntime::webgpu::ep::UseSerializedExecutionMode();

  // The last step that can fail. Also sets up the process-wide state, including the default logger.
  auto* factory = onnxruntime::webgpu::ep::Factory::Create(factory_config, registration_name, default_logger);

  // Logging must not fail the call once the factory exists.
  ORT_TRY {
    if (use_serialized_execution_mode) {
      LOGS_DEFAULT(INFO) << "WebGPU EP uses serialized compatibility mode. Serialize all WebGPU operations on the same device. "
                            "Upgrade to the latest ONNX Runtime for concurrent Session execution.";
    }

    if (factory_config.allow_software_adapter) {
      LOGS_DEFAULT(WARNING) << kAllowSoftwareAdapterEnvironmentVariable
                            << "=1: WebGPU EP may use a CPU hardware device to make the WebGPU EP selectable as an ORT "
                               "EP device when no GPU hardware device is available.";
    }
  }
  ORT_CATCH(...) {
  }

  factories[0] = factory;
  *num_factories = 1;
  return nullptr;

  EXCEPTION_TO_RETURNED_STATUS_END
}

EXPORT_SYMBOL OrtStatus* ORT_PLUGIN_EP_ENTRY_POINT(ReleaseEpFactory)(OrtEpFactory* factory) noexcept {
  if (factory != nullptr) {
    // The process-wide state is torn down when the last factory is destroyed.
    onnxruntime::webgpu::ep::Factory::ReleaseOrtReference(static_cast<onnxruntime::webgpu::ep::Factory*>(factory));
  }

  return nullptr;
}

#if defined(_WIN32) && !defined(ORT_PLUGIN_EP_STATICALLY_LINKED)
// Protobuf can't be reinitialized after it is shut down, so it is shut down when the library is unloaded rather than
// when its last factory is released: the library stays loaded while another module holds a reference to it, and a
// later registration would then use protobuf after shutdown. Like onnxruntime.dll, it is not shut down at process
// termination unless ONNXRUNTIME_ENABLE_MEMLEAK_CHECK is defined, which the build enables by default on Windows.
//
// On other platforms the library does not shut protobuf down, like libonnxruntime.so. A library can stay loaded after
// it is closed there, e.g. macOS does not unload a library that contains Objective-C code.
BOOL APIENTRY DllMain(HMODULE /*module*/, DWORD reason, LPVOID reserved) {
  // `reserved` is null when the library is unloaded dynamically and non-null at process termination.
  const bool process_terminating = reserved != nullptr;
#if defined(ONNXRUNTIME_ENABLE_MEMLEAK_CHECK)
  constexpr bool shutdown_at_termination = true;
#else
  constexpr bool shutdown_at_termination = false;
#endif
  if (reason == DLL_PROCESS_DETACH && (!process_terminating || shutdown_at_termination)) {
    google::protobuf::ShutdownProtobufLibrary();
  }

  return TRUE;
}
#endif

}  // extern "C"
