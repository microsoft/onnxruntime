// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once
#include <atomic>
#include <vector>

#include "core/platform/telemetry.h"
#include "core/platform/telemetry_entry_point.h"
#include <Windows.h>
#include <TraceLoggingProvider.h>
#include <mutex>
#include "core/platform/windows/TraceLoggingConfig.h"

static constexpr size_t TelemetrySampleCount = 10;

namespace onnxruntime {

namespace telemetry_internal {
// Comma-separated Windows services hosted by this process (cached for the process lifetime).
std::string GetWindowsServiceNamesForCurrentProcess();
// Entry point of a generic host process such as python.exe (cached for the process lifetime).
telemetry_detail::HostEntryPoint GetWindowsHostEntryPoint();
}  // namespace telemetry_internal

/**
 * derives and implments a Telemetry provider on Windows
 */
class WindowsTelemetry : public Telemetry {
 public:
  // these are allowed to be created, WindowsEnv will create one
  WindowsTelemetry();
  ~WindowsTelemetry();

  void EnableTelemetryEvents() const override;
  void DisableTelemetryEvents() const override;
  void SetLanguageProjection(uint32_t projection) const override;

  bool IsEnabled() const override;

  // Get the current logging level
  unsigned char Level() const override;

  // Get the current keyword
  UINT64 Keyword() const override;

  // Get the ETW registration status
  // static HRESULT Status();

  void LogProcessInfo() const override;

  void LogSessionCreationStart(uint32_t session_id) const override;

  void LogEvaluationStop(uint32_t session_id) const override;

  void LogEvaluationStart(uint32_t session_id) const override;

  void LogSessionCreation(uint32_t session_id, int64_t ir_version, const std::string& model_producer_name,
                          const std::string& model_producer_version, const std::string& model_domain,
                          const std::unordered_map<std::string, int>& domain_to_version_map,
                          const std::string& model_file_name,
                          const std::string& model_graph_name,
                          const std::string& model_weight_type,
                          const std::string& model_graph_hash,
                          const std::string& model_weight_hash,
                          const std::unordered_map<std::string, std::string>& model_metadata,
                          const std::string& loadedFrom, const std::vector<std::string>& execution_provider_ids,
                          const std::string& hardware_device_types,
                          const std::string& hardware_vendor_ids,
                          const std::string& ep_versions,
                          bool use_fp16, bool captureState) const override;

  void LogCompileModelStart(uint32_t session_id,
                            const std::string& input_source,
                            const std::string& output_target,
                            uint32_t flags,
                            int graph_optimization_level,
                            bool embed_ep_context,
                            bool has_external_initializers_file,
                            const std::vector<std::string>& execution_provider_ids) const override;

  void LogCompileModelComplete(uint32_t session_id,
                               bool success,
                               uint32_t error_code,
                               uint32_t error_category,
                               const std::string& error_message) const override;

  void LogRuntimeError(uint32_t session_id, const common::Status& status, const char* file,
                       const char* function, uint32_t line) const override;

  void LogRuntimeInferenceError(uint32_t session_id, const common::Status& status,
                                const std::string& ep_versions,
                                const std::string& ep_device_types) const override;

  void LogRuntimePerf(uint32_t session_id, uint32_t total_runs_since_last, int64_t total_run_duration_since_last,
                      const std::unordered_map<int64_t, long long>& duration_per_batch_size) const override;

  void LogEpDeviceUsage(uint32_t session_id,
                        const std::string& ep_type,
                        const std::string& hardware_device_type,
                        uint32_t hardware_vendor_id,
                        uint32_t hardware_device_id,
                        const std::string& hardware_vendor,
                        const std::string& ep_vendor,
                        const std::string& ep_version,
                        int assigned_node_count,
                        uint32_t total_runs_since_last,
                        int64_t total_run_duration_since_last) const override;

  void LogExecutionProviderEvent(LUID* adapterLuid) const override;

  void LogDriverInfoEvent(const std::string_view device_class,
                          const std::wstring_view& driver_names,
                          const std::wstring_view& driver_versions) const override;

  void LogAutoEpSelection(uint32_t session_id, const std::string& selection_policy,
                          const std::vector<std::string>& requested_execution_provider_ids,
                          const std::vector<std::string>& available_execution_provider_ids) const override;

  void LogProviderOptions(const std::string& provider_id,
                          const std::string& provider_options_string,
                          bool captureState) const override;

  void LogModelLoadStart(uint32_t session_id) const override;

  void LogModelLoadEnd(uint32_t session_id, const common::Status& status,
                       int64_t duration_us) const override;

  void LogSessionCreationEnd(uint32_t session_id,
                             const common::Status& status,
                             int64_t duration_us) const override;

  void LogRegisterEpLibraryWithLibPath(const std::string& registration_name,
                                       const std::string& lib_path) const override;

  void LogRegisterEpLibraryStart(const std::string& registration_name) const override;

  void LogRegisterEpLibraryEnd(const std::string& registration_name,
                               const common::Status& status,
                               int64_t duration_us) const override;

  using EtwInternalCallback = std::function<void(LPCGUID SourceId, ULONG IsEnabled, UCHAR Level,
                                                 ULONGLONG MatchAnyKeyword, ULONGLONG MatchAllKeyword,
                                                 PEVENT_FILTER_DESCRIPTOR FilterData, PVOID CallbackContext)>;

  static void RegisterInternalCallback(const EtwInternalCallback& callback);

  static void UnregisterInternalCallback(const EtwInternalCallback& callback);

 private:
  static std::mutex mutex_;
  static uint32_t global_register_count_;
  static bool enabled_;
  static uint32_t projection_;

  static std::vector<const EtwInternalCallback*> callbacks_;
  static std::mutex callbacks_mutex_;
  static std::mutex provider_change_mutex_;
  static UCHAR level_;
  static ULONGLONG keyword_;

  static void InvokeCallbacks(LPCGUID SourceId, ULONG IsEnabled, UCHAR Level, ULONGLONG MatchAnyKeyword,
                              ULONGLONG MatchAllKeyword, PEVENT_FILTER_DESCRIPTOR FilterData, PVOID CallbackContext);

  static void NTAPI ORT_TL_EtwEnableCallback(
      _In_ LPCGUID SourceId,
      _In_ ULONG IsEnabled,
      _In_ UCHAR Level,
      _In_ ULONGLONG MatchAnyKeyword,
      _In_ ULONGLONG MatchAllKeyword,
      _In_opt_ PEVENT_FILTER_DESCRIPTOR FilterData,
      _In_opt_ PVOID CallbackContext);
};

}  // namespace onnxruntime
