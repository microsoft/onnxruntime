// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// this file contains implementations of the C API

#include <cassert>
#include <cstddef>
#include <new>
#include <utility>

#include "ort_env.h"
#include "core/session/ort_apis.h"
#include "core/session/environment.h"
#include "core/session/allocator_adapters.h"
#include "core/session/user_logging_sink.h"
#include "core/common/logging/logging.h"
#include "core/framework/provider_shutdown.h"
#include "core/platform/logging/make_platform_default_log_sink.h"

// Whether the process is shutting down
std::atomic<bool> g_is_shutting_down(false);
using namespace onnxruntime;
using namespace onnxruntime::logging;

#if defined(USE_WEBGPU) && !defined(ORT_USE_EP_API_ADAPTERS)
namespace onnxruntime {
namespace webgpu {
bool CleanupWebGpuContexts();
void CancelPendingWebGpuContextsCleanup();
}  // namespace webgpu
}  // namespace onnxruntime
#endif

OrtEnv* OrtEnv::p_instance_;
int OrtEnv::ref_count_ = 0;

/*static*/
std::recursive_mutex& OrtEnv::Mutex() {
  // Use non-destructing static storage so the mutex is lazily initialized on first use (avoiding a
  // module-load .CRT$XCU dynamic initializer) and remains valid during process shutdown if an
  // earlier-registered global or atexit handler calls OrtEnv::Release().
  alignas(std::recursive_mutex) static std::byte mutex_storage[sizeof(std::recursive_mutex)];
#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable : 26409 26426)
#endif
  static std::recursive_mutex* const mutex = new (mutex_storage) std::recursive_mutex();
#ifdef _MSC_VER
#pragma warning(pop)
#endif
  return *mutex;
}

OrtEnv::OrtEnv(std::unique_ptr<onnxruntime::Environment> value1)
    : value_(std::move(value1)) {
#if defined(USE_WEBGPU) && !defined(ORT_USE_EP_API_ADAPTERS)
  // WebGPU contexts that a previous environment's cleanup kept for live sessions are in use again.
  webgpu::CancelPendingWebGpuContextsCleanup();
#endif
}

OrtEnv::~OrtEnv() {
// We don't support any shared providers in the minimal build yet
#if !defined(ORT_MINIMAL_BUILD)
  UnloadSharedProviders();
#endif

#if defined(USE_WEBGPU) && !defined(ORT_USE_EP_API_ADAPTERS)
  // Explicitly destroy the Environment first, which will properly clean up DataTransferManager
  // and call ReleaseImpl on WebGpuDataTransferImpl
  value_.reset();

  // Now that Environment is destroyed and all data transfers are cleaned up,
  // we can safely cleanup any remaining WebGPU contexts. Contexts that live sessions still use are destroyed when the
  // sessions release them.
  ORT_IGNORE_RETURN_VALUE(webgpu::CleanupWebGpuContexts());
#endif
}

/*static*/
OrtEnvPtr OrtEnv::GetOrCreateInstance(const OrtEnv::LoggingManagerConstructionInfo& lm_info,
                                      onnxruntime::common::Status& status,
                                      const OrtThreadingOptions* tp_options,
                                      const OrtKeyValuePairs* config_entries) {
  std::lock_guard<std::recursive_mutex> lock(Mutex());
  if (!p_instance_) {
    std::unique_ptr<LoggingManager> lmgr;
    std::string name = lm_info.logid;

    std::unique_ptr<ISink> sink = nullptr;
    if (lm_info.sink_factory) {
      sink = lm_info.sink_factory();
    } else if (lm_info.logging_function) {
      sink = std::make_unique<UserLoggingSink>(lm_info.logging_function, lm_info.logger_param);

    } else {
      sink = MakePlatformDefaultLogSink();
    }
    auto etwOverrideSeverity = logging::OverrideLevelWithEtw(static_cast<Severity>(lm_info.default_warning_level));
    sink = EnhanceSinkWithEtw(std::move(sink), static_cast<Severity>(lm_info.default_warning_level),
                              etwOverrideSeverity);
    lmgr = std::make_unique<LoggingManager>(std::move(sink),
                                            std::min(static_cast<Severity>(lm_info.default_warning_level), etwOverrideSeverity),
                                            false,
                                            LoggingManager::InstanceType::Default,
                                            &name);

    const bool create_global_thread_pools = tp_options != nullptr;
    std::unique_ptr<onnxruntime::Environment> env;
    status = onnxruntime::Environment::Create(std::move(lmgr), env, tp_options,
                                              create_global_thread_pools, config_entries);

    if (!status.IsOK()) {
      return OrtEnvPtr(nullptr, OrtEnv::Release);
    }
    // Use 'new' to allocate OrtEnv, as it will be managed by p_instance_
    // and deleted in ReleaseEnv or leaked if g_is_process_shutting_down is true.
    p_instance_ = new OrtEnv(std::move(env));

    // Take this caller's reference before running any execution provider code below, so that if a provider
    // acquires and releases an OrtEnvPtr the instance isn't destroyed out from under us. Holding it in an OrtEnvPtr
    // also unpublishes and destroys the half-built instance if anything below fails or throws.
    ++ref_count_;
    OrtEnvPtr instance{p_instance_, OrtEnv::Release};

#if !defined(ORT_MINIMAL_BUILD)
    // Register statically linked plugin EPs *after* p_instance_ is published. They use the public ORT API, so any
    // OrtEnv API they call while enumerating their devices must be able to find the instance. Mutex() is recursive so
    // that such a call from this thread doesn't self-deadlock.
    status = p_instance_->GetEnvironment().CreateAndRegisterStaticPluginEps(
        Environment::StaticPluginEpRegistrationToken{});

    if (!status.IsOK()) {
      return OrtEnvPtr(nullptr, OrtEnv::Release);
    }
#endif  // !defined(ORT_MINIMAL_BUILD)

    return instance;
  }

  ++ref_count_;
  return OrtEnvPtr(p_instance_, OrtEnv::Release);
}

/*static*/
void OrtEnv::Release(OrtEnv* env_ptr) {
  if (!env_ptr) {
    return;  // nothing to release
  }

  OrtEnv* instance_to_delete = nullptr;

  {  // Scope for the lock guard
    std::lock_guard<std::recursive_mutex> lock(Mutex());
    assert(p_instance_ == env_ptr);

    --ref_count_;
    if (ref_count_ == 0) {
      if (!g_is_shutting_down.load(std::memory_order_acquire)) {
        instance_to_delete = p_instance_;  // Point to the instance to be deleted.
        p_instance_ = nullptr;             // Set the static instance pointer to nullptr under the lock.
      } else {
#if !defined(ONNXRUNTIME_ENABLE_MEMLEAK_CHECK)
        // Process is shutting down, let it leak.
        // p_instance_ remains as is (though ref_count_ is 0), future CreateEnv calls
        // would increment ref_count_ on this "leaked" instance.
        // This behavior matches the requirement to "just let the memory leak out".
#else
        // we're tracing for memory leaks so we want to avoid as many leaks as possible and the leaks are considered
        // as failures for test apps.
        instance_to_delete = p_instance_;
        p_instance_ = nullptr;
#endif
      }
    }
  }  // Mutex() is released here when lock_guard goes out of scope.

  // Perform the deletion outside the lock if an instance was marked for deletion.
  // instance_to_delete can be null here, but it's perfectly safe to delete a nullptr
  delete instance_to_delete;
}

/*static*/
OrtEnvPtr OrtEnv::TryGetInstance() {
  std::lock_guard<std::recursive_mutex> lock(Mutex());

  if (p_instance_) {
    ++ref_count_;
  }

  return OrtEnvPtr(p_instance_, OrtEnv::Release);
}

onnxruntime::logging::LoggingManager* OrtEnv::GetLoggingManager() const {
  return value_->GetLoggingManager();
}

void OrtEnv::SetLoggingManager(std::unique_ptr<onnxruntime::logging::LoggingManager> logging_manager) {
  value_->SetLoggingManager(std::move(logging_manager));
}
