// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <type_traits>

#include "ep.h"

namespace onnxruntime {
namespace webgpu {
namespace ep {

/// <summary>
/// A bridge class between the EP API and the WebGPU EP Factory implementation.
///
/// The library creates a factory for each registration, e.g. when an application registers it under two names, or when
/// an older ORT loads it only to reject a duplicate registration name. All factories share process-wide state: the
/// default logger, the cached kernel registries and the WebGPU contexts. It is set up for the first factory and torn
/// down when the last factory is destroyed. The default logger forwards to the environment of the newest registration
/// that ORT has not released, and discards messages while there is none.
///
/// A factory is reference counted. ORT holds one reference, which it releases with ReleaseEpFactory, and each EP and
/// allocator that the factory created holds one, because ORT releases them through the factory. If a session outlives
/// the registration, e.g. because the host unregisters the library or destroys the environment before releasing the
/// session, ORT may release the factory and unload the library while the session still uses it. When that happens, the
/// factory pins the library in memory so that the session can still be used and released.
/// </summary>
class Factory : public OrtEpFactory {
 public:
  struct Config {
    // Allow the WebGPU EP to be advertised against a CPU hardware device when no GPU hardware device is available.
    // This only makes the WebGPU EP selectable as an EP device; Dawn selects and configures the software adapter
    // independently.
    bool allow_software_adapter{false};

    // Allow advertising an additional virtual GPU device for device-free compile-only sessions.
    bool allow_virtual_devices{false};
  };

  // Creates the factory for a registration of this library. `default_logger` is ORT's default logger.
  static Factory* Create(Config config, const char* registration_name, const OrtLogger* default_logger);

  // Releases ORT's reference to the factory.
  static void ReleaseOrtReference(Factory* factory) noexcept;

  // Adds and releases a reference for an EP or allocator that the factory created.
  void AddRef() noexcept;
  void Release() noexcept;

 private:
  Factory(Config config, const char* registration_name);
  ~Factory();
  // Static C API implementations
  static const char* ORT_API_CALL GetNameImpl(const OrtEpFactory* this_ptr) noexcept;
  static const char* ORT_API_CALL GetVendorImpl(const OrtEpFactory* this_ptr) noexcept;
  static uint32_t ORT_API_CALL GetVendorIdImpl(const OrtEpFactory* this_ptr) noexcept;
  static const char* ORT_API_CALL GetVersionImpl(const OrtEpFactory* this_ptr) noexcept;

  static OrtStatus* ORT_API_CALL GetSupportedDevicesImpl(
      OrtEpFactory* this_ptr,
      const OrtHardwareDevice* const* devices,
      size_t num_devices,
      OrtEpDevice** ep_devices,
      size_t max_ep_devices,
      size_t* p_num_ep_devices) noexcept;

  static OrtStatus* ORT_API_CALL CreateEpImpl(
      OrtEpFactory* this_ptr,
      const OrtHardwareDevice* const* devices,
      const OrtKeyValuePairs* const* ep_metadata,
      size_t num_devices,
      const OrtSessionOptions* session_options,
      const OrtLogger* logger,
      OrtEp** ep) noexcept;

  static void ORT_API_CALL ReleaseEpImpl(OrtEpFactory* this_ptr, OrtEp* ep) noexcept;

  static OrtStatus* ORT_API_CALL CreateAllocatorImpl(
      OrtEpFactory* this_ptr,
      const OrtMemoryInfo* memory_info,
      const OrtKeyValuePairs* allocator_options,
      OrtAllocator** allocator) noexcept;

  static void ORT_API_CALL ReleaseAllocatorImpl(OrtEpFactory* this_ptr, OrtAllocator* allocator) noexcept;

  static OrtStatus* ORT_API_CALL CreateDataTransferImpl(
      OrtEpFactory* this_ptr,
      OrtDataTransferImpl** data_transfer) noexcept;

  static bool ORT_API_CALL IsStreamAwareImpl(const OrtEpFactory* this_ptr) noexcept;

  static OrtStatus* ORT_API_CALL CreateSyncStreamForDeviceImpl(
      OrtEpFactory* this_ptr,
      const OrtMemoryDevice* memory_device,
      const OrtKeyValuePairs* stream_options,
      OrtSyncStreamImpl** stream) noexcept;

  const Config config_;
  const std::string registration_name_;

  std::atomic<uint32_t> ref_count_{1};

  Ort::MemoryInfo default_memory_info_;
  Ort::MemoryInfo readonly_memory_info_;  // used for initializers

  // Owned virtual GPU hardware device created when the environment allows virtual devices (OrtEnv config
  // "allow_virtual_devices"=1). Released in the destructor. nullptr when virtual devices are disabled.
  OrtHardwareDevice* virtual_hw_device_ = nullptr;
};

}  // namespace ep
}  // namespace webgpu
}  // namespace onnxruntime
