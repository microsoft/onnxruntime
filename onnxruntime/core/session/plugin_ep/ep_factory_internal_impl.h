// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <string>

#include "core/framework/execution_provider.h"
#include "core/framework/provider_options.h"
#include "core/session/onnxruntime_c_api.h"
#include "core/session/ort_apis.h"

namespace onnxruntime {
class EpFactoryInternal;
struct SessionOptions;

// class with virtual methods that are implemented for each internal EP
class EpFactoryInternalImpl {
 public:
  EpFactoryInternalImpl(const std::string& ep_name, const std::string& vendor, uint32_t vendor_id)
      : ep_name_(ep_name), vendor_(vendor), vendor_id_(vendor_id) {
  }

  const char* GetName() const noexcept { return ep_name_.c_str(); }
  const char* GetVendor() const noexcept { return vendor_.c_str(); }
  uint32_t GetVendorId() const noexcept { return vendor_id_; }
  const char* GetVersion() const noexcept;

  virtual OrtStatus* GetSupportedDevices(EpFactoryInternal& ep_factory,
                                         _In_reads_(num_devices) const OrtHardwareDevice* const* devices,
                                         _In_ size_t num_devices,
                                         _Inout_ OrtEpDevice** ep_devices,
                                         _In_ size_t max_ep_devices,
                                         _Out_ size_t* num_ep_devices) noexcept = 0;

  // Do not mark implementations of this method noexcept. EpFactoryInternal::CreateIExecutionProvider catches
  // their exceptions and returns an error status. With noexcept, the process would terminate instead.
  virtual OrtStatus* CreateIExecutionProvider(_In_reads_(num_devices) const OrtHardwareDevice* const* devices,
                                              _In_reads_(num_devices) const OrtKeyValuePairs* const* ep_metadata_pairs,
                                              _In_ size_t num_devices,
                                              _In_ const OrtSessionOptions* session_options,
                                              _In_ const OrtLogger* logger,
                                              _Out_ std::unique_ptr<IExecutionProvider>* ep) = 0;

  virtual OrtStatus* CreateAllocator(_In_ const OrtMemoryInfo* /*memory_info*/,
                                     _In_opt_ const OrtKeyValuePairs* /*allocator_options*/,
                                     _Outptr_ OrtAllocator** allocator) noexcept {
    // default implementation does not add OrtMemoryInfo to OrtEpDevice instances returned
    // so this should never be called
    *allocator = nullptr;
    return OrtApis::CreateStatus(ORT_NOT_IMPLEMENTED, "CreateAllocator is not implemented for this EP factory.");
  }

  virtual void ReleaseAllocator(_In_ OrtAllocator* /*allocator*/) noexcept {
    // we don't create any allocators so we don't need to release any
  }

  virtual OrtStatus* CreateDataTransfer(_Outptr_result_maybenull_ OrtDataTransferImpl** data_transfer) noexcept {
    *data_transfer = nullptr;
    return nullptr;  // Default implementation does nothing
  }

  virtual bool IsStreamAware() const noexcept {
    return false;
  }

  virtual OrtStatus* ValidateCompiledModelCompatibilityInfo(
      _In_reads_(num_devices) const OrtHardwareDevice* const* devices,
      _In_ size_t num_devices,
      _In_ const char* compatibility_info,
      _Out_ OrtCompiledModelCompatibility* model_compatibility) noexcept {
    ORT_UNUSED_PARAMETER(devices);
    ORT_UNUSED_PARAMETER(num_devices);
    ORT_UNUSED_PARAMETER(compatibility_info);
    // Default implementation: mark as not applicable
    *model_compatibility = OrtCompiledModelCompatibility_EP_NOT_APPLICABLE;
    return nullptr;
  }

  virtual OrtStatus* CreateSyncStreamForDevice(_In_ const OrtMemoryDevice* /*memory_device*/,
                                               _In_opt_ const OrtKeyValuePairs* /*stream_options*/,
                                               _Outptr_result_maybenull_ OrtSyncStreamImpl** stream) noexcept {
    *stream = nullptr;
    return OrtApis::CreateStatus(ORT_NOT_IMPLEMENTED,
                                 "CreateSyncStreamForDevice is not implemented for this EP factory.");
  }

  virtual OrtStatus* GetDeviceMemoryCapacity(
      _In_ const OrtEpDevice* /*ep_device*/,
      _In_ OrtDeviceMemoryType /*memory_type*/,
      _Out_opt_ uint64_t* /*total_memory_bytes*/,
      _Out_opt_ uint64_t* /*available_memory_bytes*/) noexcept {
    return OrtApis::CreateStatus(ORT_NOT_IMPLEMENTED,
                                 "GetDeviceMemoryCapacity is not implemented for this EP factory.");
  }

  virtual OrtStatus* CreateExternalResourceImporterForDevice(
      _In_ const OrtEpDevice* /*ep_device*/,
      _Outptr_result_maybenull_ OrtExternalResourceImporterImpl** importer) noexcept {
    // Default implementation does not support external resource import
    *importer = nullptr;
    return nullptr;
  }

  virtual OrtStatus* GetHardwareDeviceIncompatibilityDetails(_In_ const OrtHardwareDevice* /*hw*/,
                                                             _Inout_ OrtDeviceEpIncompatibilityDetails* /*details*/) noexcept {
    // Default implementation: leave details unchanged (device assumed compatible)
    return nullptr;
  }

  virtual OrtStatus* InitGraphicsInterop(_In_ const OrtEpDevice* /*ep_device*/,
                                         _In_ const OrtGraphicsInteropConfig* /*config*/) noexcept {
    // Default implementation: graphics interop not supported
    return OrtApis::CreateStatus(ORT_NOT_IMPLEMENTED,
                                 "InitGraphicsInterop is not implemented for this EP factory.");
  }

  virtual OrtStatus* DeinitGraphicsInterop(_In_ const OrtEpDevice* /*ep_device*/) noexcept {
    // Default implementation: graphics interop not supported
    return OrtApis::CreateStatus(ORT_NOT_IMPLEMENTED,
                                 "DeinitGraphicsInterop is not implemented for this EP factory.");
  }

  virtual OrtStatus* GetNumCustomOpDomains(_Out_ size_t* num_domains) const noexcept {
    *num_domains = 0;
    return nullptr;
  }

  virtual OrtStatus* GetCustomOpDomains(_Out_writes_all_(num_domains) OrtCustomOpDomain** domains,
                                        _In_ size_t num_domains) const noexcept {
    ORT_UNUSED_PARAMETER(domains);
    ORT_UNUSED_PARAMETER(num_domains);
    return nullptr;
  }

  virtual OrtStatus* SelectBestModelCandidate(
      _In_ const OrtHardwareDevice* device,
      _In_reads_(num_candidates) const OrtKeyValuePairs* const* candidates,
      _In_ size_t num_candidates,
      _In_opt_ const OrtSessionOptions* session_options,
      _Out_ size_t* selected_index) noexcept {
    ORT_UNUSED_PARAMETER(device);
    ORT_UNUSED_PARAMETER(session_options);
    if (candidates == nullptr || num_candidates == 0 || selected_index == nullptr) {
      return OrtApis::CreateStatus(ORT_INVALID_ARGUMENT,
                                   "Invalid arguments to SelectBestModelCandidate.");
    }

    // Default implementation: all candidates are unsupported, sets `selected_index` to SIZE_MAX.
    *selected_index = SIZE_MAX;
    return nullptr;
  }

  // Function ORT calls to release an EP instance.
  void ReleaseEp(OrtEp* ep);

  virtual ~EpFactoryInternalImpl() = default;

 protected:
  ProviderOptions GetOptionsFromSessionOptions(const SessionOptions& session_options) const;

 private:
  const std::string ep_name_;  // EP name library was registered with
  const std::string vendor_;   // EP vendor name
  const uint32_t vendor_id_;   // EP vendor ID
};
}  // namespace onnxruntime
