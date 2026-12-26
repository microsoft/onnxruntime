// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "test/autoep/test_autoep_utils.h"

#include <algorithm>
#include <gtest/gtest.h>

#include "core/session/onnxruntime_cxx_api.h"
#include "test/util/include/api_asserts.h"
#include "test/util/include/file_util.h"

#if defined(_WIN32)
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace onnxruntime {
namespace test {

Utils::ExamplePluginInfo::ExamplePluginInfo(std::filesystem::path lib_path, const char* reg_name, const char* ep_name)
    : library_path(std::move(lib_path)), registration_name(reg_name), ep_name(ep_name) {}

const Utils::ExamplePluginInfo Utils::example_ep_info(
    GetSharedLibraryFileName(ORT_TSTR("example_plugin_ep")),
    // The example_plugin_ep always uses the registration name as the EP name.
    "example_ep",
    "example_ep");

const Utils::ExamplePluginInfo Utils::example_ep_virt_gpu_info(
    GetSharedLibraryFileName(ORT_TSTR("example_plugin_ep_virt_gpu")),
    "example_plugin_ep_virt_gpu.virtual",  // Ends in ".virtual" to allow creation of virtual devices.
    // This EP's name is hardcoded to the following
    "EpVirtualGpu");

const Utils::ExamplePluginInfo Utils::example_ep_kernel_registry_info(
    GetSharedLibraryFileName(ORT_TSTR("example_plugin_ep_kernel_registry")),
    "example_plugin_ep_kernel_registry",
    "ExampleKernelEp");

void Utils::GetEp(Ort::Env& env, const std::string& ep_name, const OrtEpDevice*& ep_device) {
  const OrtApi& c_api = Ort::GetApi();
  const OrtEpDevice* const* ep_devices = nullptr;
  size_t num_devices;
  ASSERT_ORTSTATUS_OK(c_api.GetEpDevices(env, &ep_devices, &num_devices));

  auto it = std::find_if(ep_devices, ep_devices + num_devices,
                         [&c_api, &ep_name](const OrtEpDevice* ep_device) {
                           // example ep uses registration name as ep name
                           return c_api.EpDevice_EpName(ep_device) == ep_name;
                         });

  if (it == ep_devices + num_devices) {
    ep_device = nullptr;
  } else {
    ep_device = *it;
  }
}

void Utils::RegisterAndGetExampleEp(Ort::Env& env, const ExamplePluginInfo& ep_info,
                                    RegisteredEpDeviceUniquePtr& registered_ep) {
  const OrtApi& c_api = Ort::GetApi();
  // this should load the library and create OrtEpDevice
  ASSERT_ORTSTATUS_OK(c_api.RegisterExecutionProviderLibrary(env,
                                                             ep_info.registration_name.c_str(),
                                                             ep_info.library_path.c_str()));
  const OrtEpDevice* example_ep = nullptr;
  GetEp(env, ep_info.ep_name, example_ep);
  ASSERT_NE(example_ep, nullptr);

  registered_ep = RegisteredEpDeviceUniquePtr(example_ep, [&env, &ep_info, c_api](const OrtEpDevice* /*ep*/) {
    Ort::Status ignored{c_api.UnregisterExecutionProviderLibrary(env, ep_info.registration_name.c_str())};
  });
}

void Utils::LoadExampleEpHooks(const ExamplePluginInfo& ep_info,
                               LoadExampleEpHooksPtr& example_ep_hooks) {
  ExampleEpHooks hooks{};
#if defined(_WIN32)
  HMODULE lib = LoadLibraryW(ep_info.library_path.wstring().c_str());
  ASSERT_NE(lib, nullptr);

  hooks.get_ep_cache_outstanding_buffer_count = reinterpret_cast<ExampleEpHooks::GetSyncCountFn>(
      GetProcAddress(lib, "ExampleEpTestHooks_GetEpCacheOutstandingBufferCount"));
  hooks.reset_ep_cache_counts = reinterpret_cast<ExampleEpHooks::ResetSyncCountFn>(
      GetProcAddress(lib, "ExampleEpTestHooks_ResetEpCacheCounts"));
  hooks.get_ep_cache_plan_created_count = reinterpret_cast<ExampleEpHooks::GetSyncCountFn>(
      GetProcAddress(lib, "ExampleEpTestHooks_GetEpCachePlanCreatedCount"));
  hooks.get_ep_cache_plan_reused_count = reinterpret_cast<ExampleEpHooks::GetSyncCountFn>(
      GetProcAddress(lib, "ExampleEpTestHooks_GetEpCachePlanReusedCount"));
  hooks.reset_sync_count = reinterpret_cast<ExampleEpHooks::ResetSyncCountFn>(
      GetProcAddress(lib, "ExampleEpTestHooks_ResetSyncCount"));
  hooks.get_sync_count = reinterpret_cast<ExampleEpHooks::GetSyncCountFn>(
      GetProcAddress(lib, "ExampleEpTestHooks_GetSyncCount"));
  hooks.reset_preallocated_output_query = reinterpret_cast<ExampleEpHooks::ResetPreallocatedOutputQueryFn>(
      GetProcAddress(lib, "ExampleEpTestHooks_ResetPreallocatedOutputQuery"));
  hooks.get_preallocated_output_query_result = reinterpret_cast<ExampleEpHooks::GetPreallocatedOutputQueryResultFn>(
      GetProcAddress(lib, "ExampleEpTestHooks_GetPreallocatedOutputQueryResult"));
  hooks.get_preallocated_output_bad_index_rejected =
      reinterpret_cast<ExampleEpHooks::GetPreallocatedOutputBadIndexRejectedFn>(
          GetProcAddress(lib, "ExampleEpTestHooks_GetPreallocatedOutputBadIndexRejected"));
  hooks.set_create_data_transfer_failure = reinterpret_cast<ExampleEpHooks::SetCreateDataTransferFailureFn>(
      GetProcAddress(lib, "ExampleEpTestHooks_SetCreateDataTransferFailure"));
  hooks.reset_enable_weightless_option = reinterpret_cast<ExampleEpHooks::ResetEnableWeightlessOptionFn>(
      GetProcAddress(lib, "ExampleEpTestHooks_ResetEnableWeightlessOption"));
  hooks.get_enable_weightless_option = reinterpret_cast<ExampleEpHooks::GetEnableWeightlessOptionFn>(
      GetProcAddress(lib, "ExampleEpTestHooks_GetEnableWeightlessOption"));
  hooks.get_enable_weightless_ep_context_nodes_option =
      reinterpret_cast<ExampleEpHooks::GetEnableWeightlessEpContextNodesOptionFn>(
          GetProcAddress(lib, "ExampleEpTestHooks_GetEnableWeightlessEpContextNodesOption"));
  hooks.reset_saved_initializer_count = reinterpret_cast<ExampleEpHooks::ResetSavedInitializerCountFn>(
      GetProcAddress(lib, "ExampleEpTestHooks_ResetSavedInitializerCount"));
  hooks.get_saved_initializer_count = reinterpret_cast<ExampleEpHooks::GetSavedInitializerCountFn>(
      GetProcAddress(lib, "ExampleEpTestHooks_GetSavedInitializerCount"));
  hooks.reset_weightless_source_model_buffer = reinterpret_cast<ExampleEpHooks::ResetWeightlessSourceModelBufferFn>(
      GetProcAddress(lib, "ExampleEpTestHooks_ResetWeightlessSourceModelBuffer"));
  hooks.get_weightless_source_model_buffer = reinterpret_cast<ExampleEpHooks::GetWeightlessSourceModelBufferFn>(
      GetProcAddress(lib, "ExampleEpTestHooks_GetWeightlessSourceModelBuffer"));
  hooks.set_legacy_weightless_support_metadata =
      reinterpret_cast<ExampleEpHooks::SetLegacyWeightlessSupportMetadataFn>(
          GetProcAddress(lib, "ExampleEpTestHooks_SetLegacyWeightlessSupportMetadata"));
#else
  void* lib = dlopen(ep_info.library_path.c_str(), RTLD_LAZY | RTLD_LOCAL);
  ASSERT_NE(lib, nullptr);

  hooks.get_ep_cache_outstanding_buffer_count = reinterpret_cast<ExampleEpHooks::GetSyncCountFn>(
      dlsym(lib, "ExampleEpTestHooks_GetEpCacheOutstandingBufferCount"));
  hooks.reset_ep_cache_counts = reinterpret_cast<ExampleEpHooks::ResetSyncCountFn>(
      dlsym(lib, "ExampleEpTestHooks_ResetEpCacheCounts"));
  hooks.get_ep_cache_plan_created_count = reinterpret_cast<ExampleEpHooks::GetSyncCountFn>(
      dlsym(lib, "ExampleEpTestHooks_GetEpCachePlanCreatedCount"));
  hooks.get_ep_cache_plan_reused_count = reinterpret_cast<ExampleEpHooks::GetSyncCountFn>(
      dlsym(lib, "ExampleEpTestHooks_GetEpCachePlanReusedCount"));
  hooks.reset_sync_count = reinterpret_cast<Utils::ExampleEpHooks::ResetSyncCountFn>(
      dlsym(lib, "ExampleEpTestHooks_ResetSyncCount"));
  hooks.get_sync_count = reinterpret_cast<Utils::ExampleEpHooks::GetSyncCountFn>(
      dlsym(lib, "ExampleEpTestHooks_GetSyncCount"));
  hooks.reset_preallocated_output_query = reinterpret_cast<Utils::ExampleEpHooks::ResetPreallocatedOutputQueryFn>(
      dlsym(lib, "ExampleEpTestHooks_ResetPreallocatedOutputQuery"));
  hooks.get_preallocated_output_query_result =
      reinterpret_cast<Utils::ExampleEpHooks::GetPreallocatedOutputQueryResultFn>(
          dlsym(lib, "ExampleEpTestHooks_GetPreallocatedOutputQueryResult"));
  hooks.get_preallocated_output_bad_index_rejected =
      reinterpret_cast<Utils::ExampleEpHooks::GetPreallocatedOutputBadIndexRejectedFn>(
          dlsym(lib, "ExampleEpTestHooks_GetPreallocatedOutputBadIndexRejected"));
  hooks.set_create_data_transfer_failure = reinterpret_cast<Utils::ExampleEpHooks::SetCreateDataTransferFailureFn>(
      dlsym(lib, "ExampleEpTestHooks_SetCreateDataTransferFailure"));
  hooks.reset_enable_weightless_option = reinterpret_cast<Utils::ExampleEpHooks::ResetEnableWeightlessOptionFn>(
      dlsym(lib, "ExampleEpTestHooks_ResetEnableWeightlessOption"));
  hooks.get_enable_weightless_option = reinterpret_cast<Utils::ExampleEpHooks::GetEnableWeightlessOptionFn>(
      dlsym(lib, "ExampleEpTestHooks_GetEnableWeightlessOption"));
  hooks.get_enable_weightless_ep_context_nodes_option =
      reinterpret_cast<Utils::ExampleEpHooks::GetEnableWeightlessEpContextNodesOptionFn>(
          dlsym(lib, "ExampleEpTestHooks_GetEnableWeightlessEpContextNodesOption"));
  hooks.reset_saved_initializer_count = reinterpret_cast<Utils::ExampleEpHooks::ResetSavedInitializerCountFn>(
      dlsym(lib, "ExampleEpTestHooks_ResetSavedInitializerCount"));
  hooks.get_saved_initializer_count = reinterpret_cast<Utils::ExampleEpHooks::GetSavedInitializerCountFn>(
      dlsym(lib, "ExampleEpTestHooks_GetSavedInitializerCount"));
  hooks.reset_weightless_source_model_buffer =
      reinterpret_cast<Utils::ExampleEpHooks::ResetWeightlessSourceModelBufferFn>(
          dlsym(lib, "ExampleEpTestHooks_ResetWeightlessSourceModelBuffer"));
  hooks.get_weightless_source_model_buffer =
      reinterpret_cast<Utils::ExampleEpHooks::GetWeightlessSourceModelBufferFn>(
          dlsym(lib, "ExampleEpTestHooks_GetWeightlessSourceModelBuffer"));
  hooks.set_legacy_weightless_support_metadata =
      reinterpret_cast<Utils::ExampleEpHooks::SetLegacyWeightlessSupportMetadataFn>(
          dlsym(lib, "ExampleEpTestHooks_SetLegacyWeightlessSupportMetadata"));
#endif

  example_ep_hooks = LoadExampleEpHooksPtr(
      new ExampleEpHooks(std::move(hooks)),
      [lib](Utils::ExampleEpHooks* hook) {
        delete hook;
#if defined(_WIN32)
        FreeLibrary(lib);
#else
        dlclose(lib);
#endif
      });
}

}  // namespace test
}  // namespace onnxruntime
