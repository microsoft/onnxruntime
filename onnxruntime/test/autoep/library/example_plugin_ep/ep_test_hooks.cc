// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#define EXAMPLE_PLUGIN_EP_BUILD
#include "ep_test_hooks.h"
#include <atomic>
#include <mutex>
#include <string>

std::atomic<uint64_t> g_sync_count{0};
std::atomic<int> g_preallocated_output_query_result{-1};
std::atomic<int> g_preallocated_output_bad_index_rejected{-1};
std::atomic<bool> g_create_data_transfer_should_fail{false};
std::atomic<int> g_enable_weightless_option{-2};
std::atomic<int> g_enable_weightless_ep_context_nodes_option{-2};
std::atomic<uint64_t> g_saved_initializer_count{0};
std::atomic<const void*> g_weightless_source_model_data{nullptr};
std::atomic<size_t> g_weightless_source_model_data_length{0};

extern "C" void ExampleEpTestHooks_ResetSyncCount() { g_sync_count.store(0); }
extern "C" uint64_t ExampleEpTestHooks_GetSyncCount() { return g_sync_count.load(); }
extern "C" void ExampleEpTestHooks_ResetPreallocatedOutputQuery() {
  g_preallocated_output_query_result.store(-1);
  g_preallocated_output_bad_index_rejected.store(-1);
}
extern "C" int ExampleEpTestHooks_GetPreallocatedOutputQueryResult() {
  return g_preallocated_output_query_result.load();
}
extern "C" int ExampleEpTestHooks_GetPreallocatedOutputBadIndexRejected() {
  return g_preallocated_output_bad_index_rejected.load();
}
extern "C" void ExampleEpTestHooks_SetCreateDataTransferFailure(int enabled) {
  g_create_data_transfer_should_fail.store(enabled != 0);
}
void RecordPreallocatedOutputQueryResult(int has_preallocated_output) {
  g_preallocated_output_query_result.store(has_preallocated_output);
}
void RecordPreallocatedOutputBadIndexRejected(int rejected) {
  g_preallocated_output_bad_index_rejected.store(rejected);
}
bool ShouldFailCreateDataTransfer() {
  return g_create_data_transfer_should_fail.load();
}
extern "C" void ExampleEpTestHooks_ResetEnableWeightlessOption() {
  g_enable_weightless_option.store(-2);
  g_enable_weightless_ep_context_nodes_option.store(-2);
}
extern "C" int ExampleEpTestHooks_GetEnableWeightlessOption() { return g_enable_weightless_option.load(); }
extern "C" int ExampleEpTestHooks_GetEnableWeightlessEpContextNodesOption() {
  return g_enable_weightless_ep_context_nodes_option.load();
}
void RecordEnableWeightlessOption(int value) { g_enable_weightless_option.store(value); }
void RecordEnableWeightlessEpContextNodesOption(int value) { g_enable_weightless_ep_context_nodes_option.store(value); }
extern "C" void ExampleEpTestHooks_ResetSavedInitializerCount() { g_saved_initializer_count.store(0); }
extern "C" uint64_t ExampleEpTestHooks_GetSavedInitializerCount() { return g_saved_initializer_count.load(); }
void RecordSavedInitializer() { ++g_saved_initializer_count; }
extern "C" void ExampleEpTestHooks_ResetWeightlessSourceModelBuffer() {
  RecordWeightlessSourceModelBuffer(nullptr, 0);
}
extern "C" void ExampleEpTestHooks_GetWeightlessSourceModelBuffer(const void** data, size_t* length) {
  *data = g_weightless_source_model_data.load();
  *length = g_weightless_source_model_data_length.load();
}
namespace {
std::mutex g_legacy_weightless_support_metadata_mutex;
std::string g_legacy_weightless_support_metadata = "all";
}  // namespace

extern "C" void ExampleEpTestHooks_SetLegacyWeightlessSupportMetadata(const char* value) {
  std::lock_guard<std::mutex> lock(g_legacy_weightless_support_metadata_mutex);
  g_legacy_weightless_support_metadata = value != nullptr ? value : "all";
}
const char* GetLegacyWeightlessSupportMetadata() {
  std::lock_guard<std::mutex> lock(g_legacy_weightless_support_metadata_mutex);
  return g_legacy_weightless_support_metadata.c_str();
}
void RecordWeightlessSourceModelBuffer(const void* data, size_t length) {
  g_weightless_source_model_data.store(data);
  g_weightless_source_model_data_length.store(length);
}

namespace {
std::atomic<uint64_t> ep_cache_outstanding_buffer_count{0};
std::atomic<uint64_t> ep_cache_plan_created_count{0};
std::atomic<uint64_t> ep_cache_plan_reused_count{0};
}  // namespace

extern "C" void ExampleEpTestHooks_ResetEpCacheCounts() {
  ep_cache_plan_created_count.store(0);
  ep_cache_plan_reused_count.store(0);
}
extern "C" uint64_t ExampleEpTestHooks_GetEpCachePlanCreatedCount() {
  return ep_cache_plan_created_count.load();
}
extern "C" uint64_t ExampleEpTestHooks_GetEpCachePlanReusedCount() {
  return ep_cache_plan_reused_count.load();
}
void RecordEpCachePlanCreated() { ep_cache_plan_created_count.fetch_add(1); }
void RecordEpCachePlanReused() { ep_cache_plan_reused_count.fetch_add(1); }

extern "C" uint64_t ExampleEpTestHooks_GetEpCacheOutstandingBufferCount() {
  return ep_cache_outstanding_buffer_count.load();
}
void RecordEpCacheBufferAllocated() { ep_cache_outstanding_buffer_count.fetch_add(1); }
void RecordEpCacheBufferFreed() { ep_cache_outstanding_buffer_count.fetch_sub(1); }
