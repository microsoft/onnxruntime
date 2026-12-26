// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <filesystem>
#include <functional>
#include <optional>
#include <string>
#include <vector>

#include "core/session/onnxruntime_cxx_api.h"

namespace onnxruntime {
namespace test {

using RegisteredEpDeviceUniquePtr = std::unique_ptr<const OrtEpDevice, std::function<void(const OrtEpDevice*)>>;

struct Utils {
  struct ExamplePluginInfo {
    ExamplePluginInfo(std::filesystem::path lib_path, const char* reg_name, const char* ep_name);

    std::filesystem::path library_path;
    std::string registration_name;
    std::string ep_name;
  };

  static const ExamplePluginInfo example_ep_info;                  // example_plugin_ep.dll
  static const ExamplePluginInfo example_ep_virt_gpu_info;         // example_plugin_ep_virt_gpu.dll
  static const ExamplePluginInfo example_ep_kernel_registry_info;  // example_plugin_ep_kernel_registry.dll

  // get the OrtEpDevice for an arbitrary EP from the environment
  static void GetEp(Ort::Env& env, const std::string& ep_name, const OrtEpDevice*& ep_device);

  // Register the example EP library, get the OrtEpDevice for it, and return a unique pointer that will
  // automatically unregister the EP library.
  static void RegisterAndGetExampleEp(Ort::Env& env, const ExamplePluginInfo& ep_info,
                                      RegisteredEpDeviceUniquePtr& example_ep);

  struct ExampleEpHooks {
    using ResetSyncCountFn = void (*)();
    using GetSyncCountFn = uint64_t (*)();
    using ResetPreallocatedOutputQueryFn = void (*)();
    using GetPreallocatedOutputQueryResultFn = int (*)();
    using GetPreallocatedOutputBadIndexRejectedFn = int (*)();
    using SetCreateDataTransferFailureFn = void (*)(int enabled);
    using ResetEnableWeightlessOptionFn = void (*)();
    using GetEnableWeightlessOptionFn = int (*)();
    using GetEnableWeightlessEpContextNodesOptionFn = int (*)();
    using ResetSavedInitializerCountFn = void (*)();
    using GetSavedInitializerCountFn = uint64_t (*)();
    using ResetWeightlessSourceModelBufferFn = void (*)();
    using GetWeightlessSourceModelBufferFn = void (*)(const void** data, size_t* length);
    using SetLegacyWeightlessSupportMetadataFn = void (*)(const char* value);

    GetSyncCountFn get_ep_cache_outstanding_buffer_count{};
    ResetSyncCountFn reset_ep_cache_counts{};
    GetSyncCountFn get_ep_cache_plan_created_count{};
    GetSyncCountFn get_ep_cache_plan_reused_count{};
    ResetSyncCountFn reset_sync_count{};
    GetSyncCountFn get_sync_count{};
    ResetPreallocatedOutputQueryFn reset_preallocated_output_query{};
    GetPreallocatedOutputQueryResultFn get_preallocated_output_query_result{};
    GetPreallocatedOutputBadIndexRejectedFn get_preallocated_output_bad_index_rejected{};
    SetCreateDataTransferFailureFn set_create_data_transfer_failure{};
    ResetEnableWeightlessOptionFn reset_enable_weightless_option{};
    GetEnableWeightlessOptionFn get_enable_weightless_option{};
    GetEnableWeightlessEpContextNodesOptionFn get_enable_weightless_ep_context_nodes_option{};
    ResetSavedInitializerCountFn reset_saved_initializer_count{};
    GetSavedInitializerCountFn get_saved_initializer_count{};
    ResetWeightlessSourceModelBufferFn reset_weightless_source_model_buffer{};
    GetWeightlessSourceModelBufferFn get_weightless_source_model_buffer{};
    SetLegacyWeightlessSupportMetadataFn set_legacy_weightless_support_metadata{};
  };

  using LoadExampleEpHooksPtr = std::unique_ptr<ExampleEpHooks, std::function<void(ExampleEpHooks*)>>;

  static void LoadExampleEpHooks(const Utils::ExamplePluginInfo& ep_info,
                                 LoadExampleEpHooksPtr& example_ep_hooks);
};

// Runs the mul_1.onnx inference test with ep_name selected in two ways:
// - automatically through "test.ep_to_select", when test_auto_select is true.
// - explicitly through SessionOptionsAppendExecutionProvider_V2.
// Both paths pass provider_options to the EP: as prefixed session options on the auto-selection path and as
// ep_options on the V2 path. The V2 path uses the devices chosen by select_devices, or the first OrtEpDevice
// advertised for ep_name when no selector is provided. If library_path is provided, the helper registers the
// plugin EP library before creating the session.
// disable_cpu_ep_fallback applies to both paths. It requires the selected EP to handle the entire graph, preventing
// a false pass caused by unsupported nodes falling back to the ORT CPU EP.
void RunBasicTest(const std::string& ep_name, std::optional<std::filesystem::path> library_path,
                  const Ort::KeyValuePairs& provider_options = Ort::KeyValuePairs{},
                  const std::function<void(std::vector<const OrtEpDevice*>&)>& select_devices = nullptr,
                  bool test_auto_select = true,
                  bool disable_cpu_ep_fallback = false);

}  // namespace test
}  // namespace onnxruntime
