// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "factory.h"
#include "allocator.h"
#include "ep.h"
#include "runtime_compatibility.h"

#include "core/framework/error_code_helper.h"
#include "core/graph/constants.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdio>
#include <functional>
#include <iterator>
#include <memory>
#include <mutex>
#include <new>
#include <string>

#if defined(_WIN32)
#include <Windows.h>
#elif !defined(ORT_PLUGIN_EP_STATICALLY_LINKED)
#include <dlfcn.h>
#endif

#include "core/common/inlined_containers.h"
#include "core/framework/execution_provider.h"
#include "core/framework/config_options.h"
#include "core/providers/webgpu/webgpu_provider_factory_creator.h"
#include "core/providers/webgpu/webgpu_execution_provider.h"
#include "core/providers/webgpu/webgpu_context.h"
#include "core/providers/webgpu/allocator.h"
#include "core/providers/webgpu/data_transfer.h"
#include "core/session/onnxruntime_ep_device_ep_metadata_keys.h"
#include "core/session/onnxruntime_session_options_config_keys.h"

namespace onnxruntime {
namespace webgpu {
void CleanupKernelRegistries();

namespace ep {

using onnxruntime::ep::Api;

namespace {

using AdapterLogger = ::onnxruntime::ep::adapter::Logger;
using AdapterLoggingManager = ::onnxruntime::ep::adapter::LoggingManager;
using ::onnxruntime::logging::Severity;

// A factory that ORT created for a registration of the library.
struct Registration {
  // Identifies the factory while ORT holds its reference. Not dereferenced.
  const Factory* factory;
  std::string name;
  const OrtLogger* ort_logger;
  // Forwards to `ort_logger`. Kept until the process-wide state is torn down, because other threads may still be using
  // it after it stops being the default logger.
  std::unique_ptr<AdapterLogger> logger;
  // ORT has not released the factory.
  bool held_by_ort;
  // The default logger may forward to `ort_logger`.
  bool active;
};

// The process-wide state that all factories share. See the Factory class comment.
struct ProcessState {
  std::mutex mutex;
  // In the order in which ORT created the factories.
  InlinedVector<Registration> registrations;
  // Live factories, including those that ORT released but that EPs or allocators still reference.
  size_t num_factories = 0;
  // The default logger while no registration is active.
  const AdapterLogger discarding_logger{nullptr};
};

ProcessState& GetProcessState() {
  // Never destroyed, so it stays usable if a factory is released during process exit after static destruction.
  alignas(ProcessState) static std::byte storage[sizeof(ProcessState)];
  static ProcessState* const state = new (storage) ProcessState();
  return *state;
}

size_t CountActiveRegistrationsLocked(const ProcessState& state) noexcept {
  return static_cast<size_t>(std::count_if(state.registrations.begin(), state.registrations.end(),
                                           [](const Registration& registration) { return registration.active; }));
}

// Makes the logger of the newest active registration the default logger, or discards messages if there is none.
void UpdateDefaultLoggerLocked(ProcessState& state) noexcept {
  const auto newest_active =
      std::find_if(state.registrations.rbegin(), state.registrations.rend(),
                   [](const Registration& registration) { return registration.active; });
  AdapterLoggingManager::SetDefaultLogger(newest_active != state.registrations.rend() ? newest_active->logger.get()
                                                                                      : &state.discarding_logger);
}

// Records that ORT released `factory`. Returns false if ORT does not hold it.
bool ReleaseRegistrationLocked(ProcessState& state, const Factory* factory) noexcept {
  const auto released = std::find_if(state.registrations.begin(), state.registrations.end(),
                                     [factory](const Registration& registration) {
                                       return registration.held_by_ort && registration.factory == factory;
                                     });
  if (released == state.registrations.end()) {
    return false;
  }

  released->held_by_ort = false;
  released->active = false;

  // ORT 1.30 and earlier load the library to reject a duplicate registration name, and never release the factory that
  // they create for it. That factory has the name and logger of the registration that it duplicates and is newer.
  for (auto newer = std::next(released); newer != state.registrations.end(); ++newer) {
    if (newer->active && newer->ort_logger == released->ort_logger && newer->name == released->name) {
      newer->active = false;
    }
  }

  return true;
}

std::atomic<bool> g_process_exiting{false};

// Destroyed with the static objects of this library, i.e. when the library is unloaded or the process exits.
struct ProcessExitMarker {
  ~ProcessExitMarker() { g_process_exiting.store(true, std::memory_order_relaxed); }
};

void EnsureProcessExitMarker() {
  // Constructed when the first factory is created, so it is destroyed before the static objects that existed by then.
  // Static objects that are created later, e.g. lazily by Dawn, may be destroyed before it.
  static ProcessExitMarker marker;
}

// Returns true once the process has started to exit. The static objects of this library, and on Windows the libraries
// that the WebGPU contexts depend on, may already be uninitialized by then, so the process-wide state is not torn down.
bool IsProcessExiting() {
  if (g_process_exiting.load(std::memory_order_relaxed)) {
    return true;
  }

#if defined(_WIN32)
  using RtlDllShutdownInProgressFn = BOOLEAN(NTAPI*)();
  const HMODULE ntdll = ::GetModuleHandleW(L"ntdll.dll");
  const auto is_dll_shutdown_in_progress =
      ntdll == nullptr
          ? nullptr
          : reinterpret_cast<RtlDllShutdownInProgressFn>(::GetProcAddress(ntdll, "RtlDllShutdownInProgress"));
  return is_dll_shutdown_in_progress != nullptr && is_dll_shutdown_in_progress();
#else
  return false;
#endif
}

#if !defined(ORT_PLUGIN_EP_STATICALLY_LINKED)
#if defined(_WIN32)
using PinError = DWORD;
#else
using PinError = const char*;
#endif

// Keeps this library loaded until the process exits. Returns false and sets `error` on failure.
bool PinLibrary(PinError& error) noexcept {
#if defined(_WIN32)
  HMODULE module = nullptr;
  if (::GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_PIN,
                           reinterpret_cast<LPCWSTR>(&PinLibrary), &module) == FALSE) {
    error = ::GetLastError();
    return false;
  }

  return true;
#else
  Dl_info info{};
  if (dladdr(reinterpret_cast<void*>(&PinLibrary), &info) == 0 || info.dli_fname == nullptr) {
    error = "dladdr failed";
    return false;
  }

  // The handle is never closed, which keeps the library loaded. RTLD_NODELETE only has an effect where the loader
  // applies it to a library that is already loaded, e.g. glibc, but not macOS or Android.
  if (dlopen(info.dli_fname, RTLD_NOW | RTLD_NOLOAD | RTLD_NODELETE) == nullptr) {
    const char* const message = dlerror();
    error = message != nullptr ? message : "dlopen failed";
    return false;
  }

  return true;
#endif
}
#endif

// Tears down the process-wide state after the last factory, and with it every EP and allocator, was destroyed.
// Returns false and the contexts that are still referenced if the state is kept.
bool TearDownProcessState(ProcessState& state, std::string& referenced_contexts) {
  if (!WebGpuContextFactory::Cleanup(&referenced_contexts)) {
    // A remaining reference is a leak, because every EP and allocator is gone. Keep the state the contexts may use.
    return false;
  }

  CleanupKernelRegistries();
  // No other thread uses the loggers of the registrations anymore.
  AdapterLoggingManager::SetDefaultLogger(&state.discarding_logger);
  state.registrations.clear();
  return true;
}

void OnFactoryDestroyed() noexcept {
  if (IsProcessExiting()) {
    return;
  }

  auto& state = GetProcessState();
  std::unique_lock<std::mutex> lock{state.mutex};
  if (state.num_factories == 0) {
    lock.unlock();
    LogDefaultNoThrow<Severity::kERROR>("A WebGPU EP factory was destroyed while no WebGPU EP factory is alive.");
    assert(false && "Unbalanced WebGPU EP factory destruction");
    return;
  }

  if (--state.num_factories != 0) {
    return;
  }

  std::string referenced_contexts;
  std::array<char, 256> exception_message{};
  bool torn_down = false;
  ORT_TRY {
    torn_down = TearDownProcessState(state, referenced_contexts);
  }
  ORT_CATCH(const std::exception& ex) {
    ORT_HANDLE_EXCEPTION([&]() { std::snprintf(exception_message.data(), exception_message.size(), "%s", ex.what()); });
  }
  ORT_CATCH(...) {
    std::snprintf(exception_message.data(), exception_message.size(), "%s", "unknown exception");
  }
  lock.unlock();

  if (torn_down) {
    return;
  }

  if (exception_message[0] != '\0') {
    LogDefaultNoThrow<Severity::kERROR>(
        "Failed to tear down the WebGPU EP state after every WebGPU EP and allocator was released: ",
        exception_message.data());
  } else {
    LogDefaultNoThrow<Severity::kERROR>(
        "Kept the WebGPU EP state after every WebGPU EP and allocator was released, because WebGPU contexts are still "
        "referenced: ",
        referenced_contexts);
  }

  // The kept state may still log, and the environment that the default logger forwards to may be destroyed next.
  lock.lock();
  if (state.num_factories == 0) {
    AdapterLoggingManager::SetDefaultLogger(&state.discarding_logger);
  }
}

}  // namespace

Factory* Factory::Create(Config config, const char* registration_name, const OrtLogger* default_logger) {
  // Everything that can fail is done before the process-wide state is changed.
  const auto destroy = [](Factory* factory) { delete factory; };
  std::unique_ptr<Factory, decltype(destroy)> factory{new Factory(config, registration_name), destroy};
  Registration registration{factory.get(), factory->registration_name_, default_logger,
                            std::make_unique<AdapterLogger>(default_logger), true, true};

  auto& state = GetProcessState();
  bool reused_kept_contexts = false;
  size_t num_active_registrations = 0;
  size_t num_factories = 0;
  {
    std::lock_guard<std::mutex> lock{state.mutex};
    EnsureProcessExitMarker();
    state.registrations.reserve(state.registrations.size() + 1);
    if (state.num_factories == 0) {
      // The library is in use again, so contexts that a previous teardown kept are no longer pending destruction.
      reused_kept_contexts = WebGpuContextFactory::CancelPendingCleanup();
    }

    state.registrations.push_back(std::move(registration));
    ++state.num_factories;
    UpdateDefaultLoggerLocked(state);
    num_active_registrations = CountActiveRegistrationsLocked(state);
    num_factories = state.num_factories;
  }

  LogDefaultNoThrow<Severity::kVERBOSE>(
      "Registered the WebGPU EP library as '", factory->registration_name_,
      "'. Active registrations: ", num_active_registrations, ", live factories: ", num_factories,
      reused_kept_contexts ? ". Reusing WebGPU contexts that a previous teardown kept." : ".");
  return factory.release();
}

void Factory::ReleaseOrtReference(Factory* factory) noexcept {
  auto& state = GetProcessState();
  if (IsProcessExiting()) {
    // Tearing down the process-wide state is unsafe and unnecessary during process exit, so the factory is leaked.
#if !defined(_WIN32) && !defined(ORT_PLUGIN_EP_STATICALLY_LINKED)
    // ORT may unload the library before it releases the EPs and allocators that the factory created. Windows does not
    // unload libraries during process exit.
    if (factory->ref_count_.load(std::memory_order_acquire) != 1) {
      PinError error{};
      PinLibrary(error);
    }
#endif

    // The environment that the registration's logger forwards to may be destroyed next. A thread that the process exit
    // terminated may hold the mutex.
    std::unique_lock<std::mutex> lock{state.mutex, std::try_to_lock};
    if (lock.owns_lock()) {
      ReleaseRegistrationLocked(state, factory);
      UpdateDefaultLoggerLocked(state);
    } else {
      AdapterLoggingManager::SetDefaultLogger(&state.discarding_logger);
    }

    return;
  }

  bool held_by_ort = false;
  size_t num_active_registrations = 0;
  size_t num_factories = 0;
  {
    std::lock_guard<std::mutex> lock{state.mutex};
    held_by_ort = ReleaseRegistrationLocked(state, factory);
    num_active_registrations = CountActiveRegistrationsLocked(state);
    num_factories = state.num_factories;
  }

  if (!held_by_ort) {
    // The factory may be destroyed already, so it is not dereferenced.
    LogDefaultNoThrow<Severity::kERROR>("ORT released WebGPU EP factory ", static_cast<const void*>(factory),
                                        ", which it does not hold.");
    assert(false && "Unbalanced WebGPU EP ReleaseEpFactory");
    return;
  }

  // The logging below is done while the reference is held, so the process-wide state that it uses can't be torn down
  // concurrently.
  const uint32_t num_dependents = factory->ref_count_.load(std::memory_order_acquire) - 1;
  if (num_dependents != 0) {
    // E.g. the host unregistered the library or destroyed the environment before releasing a session. ORT unloads the
    // library after this returns, but it later releases these EPs and allocators through the factory.
    const auto log_error = [&](const auto&... details) {
      LogDefaultNoThrow<Severity::kERROR>(
          "WebGPU EP library registration '", factory->registration_name_, "' was released while ", num_dependents,
          " WebGPU EPs or allocators that it created are still alive. ", details...,
          "Release all sessions, allocators and tensors that use the WebGPU EP before unregistering its library or "
          "releasing the environment.");
    };
#if defined(ORT_PLUGIN_EP_STATICALLY_LINKED)
    log_error();
#else
    PinError pin_error{};
    if (PinLibrary(pin_error)) {
      log_error("The library stays loaded until the process exits. ");
    } else {
      log_error("Failed to keep the library loaded (error ", pin_error, "), so releasing them may crash. ");
    }
#endif
  }

  const size_t num_remaining_factories = num_dependents != 0 ? num_factories : num_factories - 1;
  if (num_active_registrations == 0 && num_remaining_factories != 0) {
    LogDefaultNoThrow<Severity::kWARNING>(
        "No WebGPU EP library registration is left, but ", num_remaining_factories,
        " WebGPU EP factories are still alive. WebGPU EP messages are discarded from now on, because the environment "
        "that they would be logged to may be destroyed.");
  } else {
    LogDefaultNoThrow<Severity::kVERBOSE>("Released the WebGPU EP library registration '",
                                          factory->registration_name_, "'. Active registrations: ",
                                          num_active_registrations, ", live factories: ", num_remaining_factories,
                                          ".");
  }

  // The default logger is updated afterwards, so that an error from tearing down the process-wide state is logged to the
  // environment that releases the last registration.
  factory->Release();

  std::lock_guard<std::mutex> lock{state.mutex};
  UpdateDefaultLoggerLocked(state);
}

// Constructor
Factory::Factory(Config config, const char* registration_name)
    : OrtEpFactory{},
      config_{config},
      registration_name_{registration_name != nullptr ? registration_name : ""},
      default_memory_info_{WEBGPU_BUFFER, OrtMemoryInfoDeviceType_GPU,
                           0,  // vendor id
                           0,  // device id
                           OrtDeviceMemoryType_DEFAULT,
                           0,  // alignment
                           OrtDeviceAllocator},
      readonly_memory_info_{WEBGPU_BUFFER, OrtMemoryInfoDeviceType_GPU,
                            0,  // vendor id
                            0,  // device id
                            OrtDeviceMemoryType_DEFAULT,
                            0,  // alignment
                            OrtReadOnlyAllocator} {
  ort_version_supported = ORT_API_VERSION;

  GetName = GetNameImpl;
  GetVendor = GetVendorImpl;
  GetVendorId = GetVendorIdImpl;
  GetVersion = GetVersionImpl;

  GetSupportedDevices = GetSupportedDevicesImpl;
  CreateEp = CreateEpImpl;
  ReleaseEp = ReleaseEpImpl;

  CreateAllocator = CreateAllocatorImpl;
  ReleaseAllocator = ReleaseAllocatorImpl;
  CreateDataTransfer = CreateDataTransferImpl;

  IsStreamAware = IsStreamAwareImpl;
  // Session streams are created by OrtEp; reject unsupported factory streams explicitly.
  CreateSyncStreamForDevice = CreateSyncStreamForDeviceImpl;

  if (config_.allow_virtual_devices) {
    Ort::KeyValuePairs hw_metadata;
    hw_metadata.Add(kOrtHardwareDevice_MetadataKey_IsVirtual, "1");
    OrtStatus* status = Api().ep.CreateHardwareDevice(OrtHardwareDeviceType::OrtHardwareDeviceType_GPU,
                                                      /*vendor_id=*/0, /*device_id=*/0,
                                                      GetVendorImpl(this), hw_metadata,
                                                      &virtual_hw_device_);
    Ort::ThrowOnError(status);
  }
}

// Destructor: release the virtual hardware device if one was created.
Factory::~Factory() {
  if (virtual_hw_device_ != nullptr) {
    Api().ep.ReleaseHardwareDevice(virtual_hw_device_);
    virtual_hw_device_ = nullptr;
  }
}

void Factory::AddRef() noexcept {
  ref_count_.fetch_add(1, std::memory_order_relaxed);
}

void Factory::Release() noexcept {
  const uint32_t previous_ref_count = ref_count_.fetch_sub(1, std::memory_order_acq_rel);
  assert(previous_ref_count != 0);
  if (previous_ref_count == 1) {
    delete this;
    OnFactoryDestroyed();
  }
}

// Static C API implementations

const char* ORT_API_CALL Factory::GetNameImpl(const OrtEpFactory* /*this_ptr*/) noexcept {
  return kWebGpuExecutionProvider;
}

const char* ORT_API_CALL Factory::GetVendorImpl(const OrtEpFactory* /*this_ptr*/) noexcept {
  return "Microsoft";
}

uint32_t ORT_API_CALL Factory::GetVendorIdImpl(const OrtEpFactory* /*this_ptr*/) noexcept {
  return 0;
}

const char* ORT_API_CALL Factory::GetVersionImpl(const OrtEpFactory* /*this_ptr*/) noexcept {
  return ORT_PLUGIN_EP_VERSION;
}

OrtStatus* ORT_API_CALL Factory::GetSupportedDevicesImpl(
    OrtEpFactory* this_ptr,
    const OrtHardwareDevice* const* devices,
    size_t num_devices,
    OrtEpDevice** ep_devices,
    size_t max_ep_devices,
    size_t* p_num_ep_devices) noexcept {
  EXCEPTION_TO_RETURNED_STATUS_BEGIN
  auto factory = static_cast<Factory*>(this_ptr);

  size_t& num_ep_devices = *p_num_ep_devices;
  num_ep_devices = 0;

  for (size_t i = 0; i < num_devices && num_ep_devices < max_ep_devices; ++i) {
    const OrtHardwareDevice& device = *devices[i];
    if (Api().ort.HardwareDevice_Type(&device) == OrtHardwareDeviceType::OrtHardwareDeviceType_GPU) {
      // TODO: any metadata or options to add?
      OrtEpDevice* ep_device = nullptr;
      ORT_API_RETURN_IF_ERROR(Api().ep.CreateEpDevice(this_ptr,
                                                      &device, nullptr, nullptr,
                                                      &ep_device));
      ORT_API_RETURN_IF_ERROR(Api().ep.EpDevice_AddAllocatorInfo(ep_device, factory->default_memory_info_));
      ORT_API_RETURN_IF_ERROR(Api().ep.EpDevice_AddAllocatorInfo(ep_device, factory->readonly_memory_info_));
      ep_devices[num_ep_devices++] = ep_device;
    }
  }

  // Fall back to advertising WebGPU against the CPU device when no GPU-backed WebGPU EP device was added.
  if (factory->config_.allow_software_adapter &&
      num_ep_devices == 0 && num_devices > 0 && max_ep_devices > 0) {
    const auto* devices_end = devices + num_devices;
    const auto* cpu_device_it = std::find_if(devices, devices_end, [](const OrtHardwareDevice* device) {
      return Api().ort.HardwareDevice_Type(device) == OrtHardwareDeviceType::OrtHardwareDeviceType_CPU;
    });
    if (cpu_device_it != devices_end) {
      OrtEpDevice* ep_device = nullptr;
      ORT_API_RETURN_IF_ERROR(Api().ep.CreateEpDevice(this_ptr, *cpu_device_it, nullptr, nullptr, &ep_device));
      ORT_API_RETURN_IF_ERROR(Api().ep.EpDevice_AddAllocatorInfo(ep_device, factory->default_memory_info_));
      ORT_API_RETURN_IF_ERROR(Api().ep.EpDevice_AddAllocatorInfo(ep_device, factory->readonly_memory_info_));
      ep_devices[num_ep_devices++] = ep_device;
    }
  }

  // If the environment allows virtual devices, register a virtual GPU EP device (vendor/device id 0) so
  // the WebGPU EP stays selectable for a device-free compile-only session on hosts where OS device
  // enumeration finds no GPU (e.g. a Win32k-lockdown sandbox). It is offered *in addition* to any real
  // GPU device, so the device-free path remains exercisable on a host that also has a real GPU. Since
  // allow_virtual_devices is opt-in, normal (real GPU) usage is unaffected.
  if (factory->config_.allow_virtual_devices && num_ep_devices < max_ep_devices) {
    OrtEpDevice* ep_device = nullptr;
    ORT_API_RETURN_IF_ERROR(Api().ep.CreateEpDevice(this_ptr, factory->virtual_hw_device_,
                                                    nullptr, nullptr, &ep_device));
    // No allocator info: a virtual device only backs a device-free compile-only session, which stops
    // before session-state finalization and never allocates. Leaving the memory info unset also avoids
    // ORT trying to create a shared WebGPU allocator (environment.cc) with no underlying device.
    ep_devices[num_ep_devices++] = ep_device;
  }

  return nullptr;
  EXCEPTION_TO_RETURNED_STATUS_END
}

OrtStatus* ORT_API_CALL Factory::CreateEpImpl(
    OrtEpFactory* this_ptr,
    const OrtHardwareDevice* const* devices,
    const OrtKeyValuePairs* const* /*ep_metadata*/,
    size_t num_devices,
    const OrtSessionOptions* session_options,
    const OrtLogger* logger,
    OrtEp** ep) noexcept {
  EXCEPTION_TO_RETURNED_STATUS_BEGIN
  if (num_devices != 1) {
    return Api().ort.CreateStatus(ORT_INVALID_ARGUMENT,
                                  "WebGPU EP factory currently only supports one device at a time.");
  }

  OrtKeyValuePairs* session_config_entries = nullptr;
  ORT_API_RETURN_IF_ERROR(Api().ort.GetSessionOptionsConfigEntries(session_options, &session_config_entries));
  Ort::KeyValuePairs session_config_entries_holder(session_config_entries);  // allow automatic release

  auto config_options = ConfigOptions{};
  const char* const* keys = nullptr;
  const char* const* values = nullptr;
  size_t num_entries = 0;
  Api().ort.GetKeyValuePairs(session_config_entries, &keys, &values, &num_entries);
  for (size_t i = 0; i < num_entries; ++i) {
    auto status = config_options.AddConfigEntry(keys[i], values[i]);
    if (!status.IsOK()) {
      return Api().ort.CreateStatus((OrtErrorCode)status.Code(), status.ErrorMessage().c_str());
    }
  }

  // A virtual GPU device has no real GPU behind it, so it can only back a device-free compile-only session
  // (see the concept map in webgpu_context.cc). Reject the invalid combination up front with a clear message
  // instead of letting Dawn fail obscurely when it later tries to create a device.
  const bool compile_only = config_options.GetConfigOrDefault(kOrtSessionOptionCompileOnly, "0") == "1";
  const OrtKeyValuePairs* device_metadata = Api().ort.HardwareDevice_Metadata(devices[0]);
  const bool selected_virtual_device =
      device_metadata != nullptr &&
      Api().ort.GetKeyValue(device_metadata, kOrtHardwareDevice_MetadataKey_IsVirtual) != nullptr;
  if (selected_virtual_device && !compile_only) {
    return Api().ort.CreateStatus(
        ORT_INVALID_ARGUMENT,
        "WebGPU EP was selected on a virtual GPU device, which has no real GPU behind it and can only serve "
        "a compile-only session (session.compile_only=1). Select a real GPU device to run inference.");
  }

  auto webgpu_ep_factory = WebGpuProviderFactoryCreator::Create(config_options);
  auto webgpu_ep = webgpu_ep_factory->CreateProvider(*session_options, *logger);
  static_cast<WebGpuExecutionProvider*>(webgpu_ep.get())->SetEpLogger(logger);
  auto factory = static_cast<Factory*>(this_ptr);
  const int context_id = webgpu_ep->GetDeviceId();
  auto* webgpu_ep_ptr = static_cast<WebGpuExecutionProvider*>(webgpu_ep.get());
  // A device-free context (compile-only session) gets a no-op allocator: a real GpuBufferAllocator
  // needs a device, and such a session stops before finalization and never allocates.
  const bool device_free = !WebGpuContextFactory::GetContext(context_id).HasDevice();
  // These implementations belong to this Session, not the Env shared allocator below.
  // Serialized-mode callers serialize all operations; internal Run allocations can defer their clears.
  auto device_alloc = webgpu::CreateWebGpuAllocator(
      context_id,
      device_free,
      [webgpu_ep_ptr]() -> const webgpu::BufferManager& { return webgpu_ep_ptr->BufferManager(); },
      [webgpu_ep_ptr]() -> webgpu::CommandRecordingState& { return webgpu_ep_ptr->Recording(); },
      false,
      UseSerializedExecutionMode()
          ? std::function<bool()>{[webgpu_ep_ptr]() { return !webgpu_ep_ptr->IsRunActive(); }}
          : std::function<bool()>{});
  Ep::Config webgpu_ep_config{
      CPUAllocator::DefaultInstance(),  // CPU allocator
      device_alloc,                     // also retained by the EP adapter as the kernel temp-space allocator
      webgpu::CreateWebGpuAllocator(
          context_id,
          device_free,
          [webgpu_ep_ptr]() -> const webgpu::BufferManager& {
            return webgpu_ep_ptr->InitializerBufferManager();
          },
          [webgpu_ep_ptr]() -> webgpu::CommandRecordingState& { return webgpu_ep_ptr->Recording(); },
          true),  // read-only initializers: separate allocator, same Session recording
  };
  *ep = new Ep(std::move(webgpu_ep), *factory, *logger, webgpu_ep_config);
  factory->AddRef();
  return nullptr;
  EXCEPTION_TO_RETURNED_STATUS_END
}

void ORT_API_CALL Factory::ReleaseEpImpl(OrtEpFactory* this_ptr, OrtEp* ep) noexcept {
  if (ep == nullptr) {
    return;
  }

  delete static_cast<Ep*>(ep);
  static_cast<Factory*>(this_ptr)->Release();
}

OrtStatus* ORT_API_CALL Factory::CreateAllocatorImpl(
    OrtEpFactory* this_ptr,
    const OrtMemoryInfo* memory_info,
    const OrtKeyValuePairs* /*allocator_options*/,
    OrtAllocator** allocator) noexcept {
  EXCEPTION_TO_RETURNED_STATUS_BEGIN
  Ort::ConstMemoryInfo ort_memory_info{memory_info};

  if (ort_memory_info.GetAllocatorType() != OrtDeviceAllocator ||
      ort_memory_info.GetDeviceId() != 0 ||
      ort_memory_info.GetAllocatorName() != WEBGPU_BUFFER) {
    return Api().ort.CreateStatus(ORT_INVALID_ARGUMENT,
                                  "Unsupported memory info for shared allocator.");
  }

  // Env allocations submit their own clears and never borrow a Session recording.
  *allocator = new onnxruntime::ep::adapter::Allocator(
      memory_info,
      [](const OrtMemoryInfo&) -> AllocatorPtr {
        // Shared allocators can be registered before session provider options arrive.
        // Defer context acquisition until allocation so registration does not create
        // a device with default properties before the requested configuration that
        // may override those properties becomes available. Retain the acquired
        // context for the allocator's lifetime.
        struct DeferredContextHolder {
          std::once_flag init_flag;
          std::shared_ptr<WebGpuContext> context;

          const BufferManager& GetBufferManager() {
            std::call_once(init_flag, [this]() {
              context = std::shared_ptr<WebGpuContext>(
                  &WebGpuContextFactory::DefaultContext(),
                  [](WebGpuContext*) { WebGpuContextFactory::ReleaseContext(0); });
            });
            return context->BufferManager();
          }
        };
        auto context_holder = std::make_shared<DeferredContextHolder>();
        return std::make_shared<GpuBufferAllocator>(
            0,
            [context_holder = std::move(context_holder)]() -> const BufferManager& { return context_holder->GetBufferManager(); },
            std::function<CommandRecordingState&()>{},
            false);
      });
  static_cast<Factory*>(this_ptr)->AddRef();
  return nullptr;
  EXCEPTION_TO_RETURNED_STATUS_END
}

void ORT_API_CALL Factory::ReleaseAllocatorImpl(OrtEpFactory* this_ptr, OrtAllocator* allocator) noexcept {
  if (allocator == nullptr) {
    return;
  }

  if (!TryReleaseWebGpuSessionAllocator(allocator)) {
    delete static_cast<onnxruntime::ep::adapter::Allocator*>(allocator);
  }

  static_cast<Factory*>(this_ptr)->Release();
}

OrtStatus* ORT_API_CALL Factory::CreateDataTransferImpl(
    OrtEpFactory* /*this_ptr*/,
    OrtDataTransferImpl** data_transfer) noexcept {
  EXCEPTION_TO_RETURNED_STATUS_BEGIN
  *data_transfer = OrtWebGpuCreateDataTransfer();
  return nullptr;
  EXCEPTION_TO_RETURNED_STATUS_END
}

bool ORT_API_CALL Factory::IsStreamAwareImpl(const OrtEpFactory* /*this_ptr*/) noexcept {
  return true;
}

OrtStatus* ORT_API_CALL Factory::CreateSyncStreamForDeviceImpl(
    OrtEpFactory* /*this_ptr*/,
    const OrtMemoryDevice* /*memory_device*/,
    const OrtKeyValuePairs* /*stream_options*/,
    OrtSyncStreamImpl** /*stream*/) noexcept {
  EXCEPTION_TO_RETURNED_STATUS_BEGIN
  return Api().ort.CreateStatus(ORT_NOT_IMPLEMENTED,
                                "WebGPU supports Session-owned streams only; factory streams are not supported.");
  EXCEPTION_TO_RETURNED_STATUS_END
}

}  // namespace ep
}  // namespace webgpu
}  // namespace onnxruntime
