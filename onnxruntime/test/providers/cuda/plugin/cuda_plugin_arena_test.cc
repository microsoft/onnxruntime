// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// Tests for the CUDA plugin EP arena allocator integration.
// Validates that CreateAllocatorImpl wraps raw allocators in CudaArenaAllocator,
// arena stats are reported, and CUDA device/pinned memory is properly managed.

#if defined(ORT_UNIT_TEST_HAS_CUDA_PLUGIN_EP)

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <functional>
#include <string>
#include <unordered_map>
#include <vector>

#include <cuda_runtime_api.h>
#include <gtest/gtest.h>
#include <gsl/gsl>

#include "core/common/span_utils.h"
#include "core/session/abi_devices.h"
#include "core/session/onnxruntime_cxx_api.h"
#include "core/session/onnxruntime_session_options_config_keys.h"
#include "lora/adapter_format_utils.h"
#include "test/util/include/file_util.h"

extern std::unique_ptr<Ort::Env> ort_env;

namespace onnxruntime {
namespace test {
namespace {

constexpr const char* kCudaPluginEpRegistrationName = "CudaPluginArenaTest";

// Session-level key shared with the bundled CUDA EP; the plugin EP does not scope it under ep.cuda.
constexpr const char* kDeviceMemLimitSessionKey = "session.moe.offload.gpu_device_mem_limit";

// Helper: get a stat value as string from allocator stats, or empty if not found.
std::string GetStatValue(const Ort::KeyValuePairs& stats, const char* key) {
  const char* v = stats.GetValue(key);
  return v ? std::string(v) : std::string{};
}

// Helper: get a stat value as int64, returning 0 if not found.
int64_t GetStatInt(const Ort::KeyValuePairs& stats, const char* key) {
  const char* v = stats.GetValue(key);
  return v ? std::stoll(v) : 0;
}

std::atomic<int> g_external_alloc_calls{0};
std::atomic<int> g_external_free_calls{0};

void* CountingExternalAlloc(size_t size) {
  ++g_external_alloc_calls;
  void* ptr = nullptr;
  return cudaMalloc(&ptr, size) == cudaSuccess ? ptr : nullptr;
}

void CountingExternalFree(void* ptr) {
  ++g_external_free_calls;
  ASSERT_EQ(cudaSuccess, cudaFree(ptr));
}

// Resolve the CUDA plugin EP shared library path.
std::filesystem::path GetCudaPluginLibraryPath() {
  return GetSharedLibraryFileName(ORT_TSTR("onnxruntime_providers_cuda"));
}

// RAII handle that registers/unregisters the CUDA plugin EP library.
class ScopedCudaPluginRegistration {
 public:
  ScopedCudaPluginRegistration(Ort::Env& env, const char* registration_name)
      : env_(env), name_(registration_name) {
    auto lib_path = GetCudaPluginLibraryPath();
    if (!std::filesystem::exists(lib_path)) {
      available_ = false;
      return;
    }
    env_.RegisterExecutionProviderLibrary(name_.c_str(), lib_path.c_str());
    available_ = true;
  }

  ~ScopedCudaPluginRegistration() {
    if (available_) {
      try {
        env_.UnregisterExecutionProviderLibrary(name_.c_str());
      } catch (...) {
      }
    }
  }

  bool IsAvailable() const { return available_; }

  ScopedCudaPluginRegistration(const ScopedCudaPluginRegistration&) = delete;
  ScopedCudaPluginRegistration& operator=(const ScopedCudaPluginRegistration&) = delete;

 private:
  Ort::Env& env_;
  std::string name_;
  bool available_ = false;
};

// Find the CUDA plugin EP device after registration.
Ort::ConstEpDevice FindCudaPluginDevice(Ort::Env& env) {
  auto ep_devices = env.GetEpDevices();
  for (const auto& device : ep_devices) {
    if (strcmp(device.EpName(), "CUDAExecutionProvider") == 0 &&
        device.EpMetadata().GetValue("cuda_device_id") != nullptr) {
      return device;
    }
  }
  return Ort::ConstEpDevice{nullptr};
}

}  // namespace

TEST(CudaPluginDeviceDiscoveryTest, ReturnsDeviceWhenCudaRuntimeFindsGpu) {
  int device_count = 0;
  cudaError_t err = cudaGetDeviceCount(&device_count);
  if (err != cudaSuccess || device_count == 0) {
    GTEST_SKIP() << "No CUDA device available.";
  }

  Ort::Env env;
  ScopedCudaPluginRegistration registration(env, "CudaPluginDeviceDiscoveryTest");
  if (!registration.IsAvailable()) {
    GTEST_SKIP() << "CUDA plugin EP library not found.";
  }

  auto cuda_device = FindCudaPluginDevice(env);
  ASSERT_TRUE(cuda_device) << "CUDA runtime found " << device_count
                           << " device(s), but GetEpDevices() did not return the CUDA plugin EP.";
}

TEST(CudaPluginDeviceDiscoveryTest, CreatesRuntimeDevicesWithoutPlatformDevices) {
  int device_count = 0;
  cudaError_t err = cudaGetDeviceCount(&device_count);
  if (err != cudaSuccess || device_count == 0) {
    GTEST_SKIP() << "No CUDA device available.";
  }

  Ort::Env env;
  ScopedCudaPluginRegistration registration(env, "CudaPluginRuntimeDiscoveryTest");
  if (!registration.IsAvailable()) {
    GTEST_SKIP() << "CUDA plugin EP library not found.";
  }

  auto registered_cuda_device = FindCudaPluginDevice(env);
  ASSERT_TRUE(registered_cuda_device);
  const auto* registered_ep_device =
      static_cast<const OrtEpDevice*>(registered_cuda_device);
  OrtEpFactory* factory = registered_ep_device->GetMutableFactory();
  ASSERT_NE(factory, nullptr);

  std::array<OrtEpDevice*, 8> runtime_devices{};
  size_t num_runtime_devices = 0;
  Ort::Status status{factory->GetSupportedDevices(
      factory, nullptr, 0, runtime_devices.data(), runtime_devices.size(),
      &num_runtime_devices)};
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();

  auto release_runtime_devices = gsl::finally([&]() {
    for (size_t i = 0; i < num_runtime_devices; ++i) {
      Ort::GetApi().GetEpApi()->ReleaseEpDevice(runtime_devices[i]);
    }
  });

  ASSERT_EQ(num_runtime_devices,
            std::min(static_cast<size_t>(device_count), runtime_devices.size()));
  for (size_t i = 0; i < num_runtime_devices; ++i) {
    Ort::ConstEpDevice runtime_device{runtime_devices[i]};
    EXPECT_STREQ(runtime_device.Device().Metadata().GetValue("cuda_runtime_discovered"), "1");

    cudaDeviceProp prop;
    ASSERT_EQ(cudaGetDeviceProperties(&prop, static_cast<int>(i)), cudaSuccess);
    EXPECT_STREQ(runtime_device.Device().Metadata().GetValue("Discrete"),
                 prop.integrated == 0 ? "1" : "0");
  }
}

class CudaPluginArenaTest : public ::testing::Test {
 protected:
  void SetUp() override {
    int device_count = 0;
    cudaError_t err = cudaGetDeviceCount(&device_count);
    if (err != cudaSuccess || device_count == 0) {
      GTEST_SKIP() << "No CUDA device available.";
    }

    registration_ = std::make_unique<ScopedCudaPluginRegistration>(
        *ort_env, kCudaPluginEpRegistrationName);
    if (!registration_->IsAvailable()) {
      GTEST_SKIP() << "CUDA plugin EP library not found.";
    }

    cuda_device_ = FindCudaPluginDevice(*ort_env);
    if (!cuda_device_) {
      GTEST_SKIP() << "No CUDA plugin EP device found after registration.";
    }
  }

  void TearDown() override {
    EXPECT_EQ(cudaSuccess, cudaDeviceSynchronize());
    registration_.reset();
  }

  std::unique_ptr<ScopedCudaPluginRegistration> registration_;
  Ort::ConstEpDevice cuda_device_{nullptr};
};

// Verify that the shared device allocator is backed by an arena.
TEST_F(CudaPluginArenaTest, DeviceAllocator_IsArena) {
  auto device_memory_info = cuda_device_.GetMemoryInfo(OrtDeviceMemoryType_DEFAULT);
  auto allocator = ort_env->GetSharedAllocator(device_memory_info);
  ASSERT_NE(allocator, nullptr);

  void* p = allocator.Alloc(1024);
  ASSERT_NE(p, nullptr);
  allocator.Free(p);

  auto stats = allocator.GetStats();
  EXPECT_FALSE(GetStatValue(stats, "NumAllocs").empty());
  EXPECT_FALSE(GetStatValue(stats, "NumArenaExtensions").empty());
  EXPECT_GE(GetStatInt(stats, "NumArenaExtensions"), 1);
}

// Verify that CUDA device memory allocated through the arena is usable.
TEST_F(CudaPluginArenaTest, DeviceAllocator_CudaMemoryIsValid) {
  auto device_memory_info = cuda_device_.GetMemoryInfo(OrtDeviceMemoryType_DEFAULT);
  auto allocator = ort_env->GetSharedAllocator(device_memory_info);
  ASSERT_NE(allocator, nullptr);

  constexpr size_t kBytes = 4096;
  void* gpu_ptr = allocator.Alloc(kBytes);
  ASSERT_NE(gpu_ptr, nullptr);
  auto gpu_ptr_guard = std::unique_ptr<void, std::function<void(void*)>>(
      gpu_ptr, [&allocator](void* p) { allocator.Free(p); });

  ASSERT_EQ(cudaSuccess, cudaMemset(gpu_ptr, 0xAB, kBytes));
  ASSERT_EQ(cudaSuccess, cudaDeviceSynchronize());

  std::vector<unsigned char> host_buf(kBytes);
  ASSERT_EQ(cudaSuccess, cudaMemcpy(host_buf.data(), gpu_ptr, kBytes, cudaMemcpyDeviceToHost));
  for (size_t i = 0; i < kBytes; ++i) {
    ASSERT_EQ(host_buf[i], 0xAB) << "Mismatch at byte " << i;
  }
}

// Verify that multiple alloc/free cycles reuse arena memory (no new extensions).
TEST_F(CudaPluginArenaTest, DeviceAllocator_ArenaReusesMemory) {
  auto device_memory_info = cuda_device_.GetMemoryInfo(OrtDeviceMemoryType_DEFAULT);
  auto allocator = ort_env->GetSharedAllocator(device_memory_info);
  ASSERT_NE(allocator, nullptr);

  constexpr size_t kBytes = 512;

  void* p1 = allocator.Alloc(kBytes);
  ASSERT_NE(p1, nullptr);
  allocator.Free(p1);

  auto stats1 = allocator.GetStats();
  int64_t extensions_after_first = GetStatInt(stats1, "NumArenaExtensions");

  void* p2 = allocator.Alloc(kBytes);
  ASSERT_NE(p2, nullptr);
  allocator.Free(p2);

  auto stats2 = allocator.GetStats();
  int64_t extensions_after_second = GetStatInt(stats2, "NumArenaExtensions");

  EXPECT_EQ(extensions_after_first, extensions_after_second)
      << "Arena should reuse previously freed chunk without extending.";
}

TEST_F(CudaPluginArenaTest, DeviceAllocator_ActiveCaptureReleaseQuarantinesChunk) {
  auto allocator = ort_env->CreateSharedAllocator(
      cuda_device_, OrtDeviceMemoryType_DEFAULT,
      OrtDeviceAllocator, {});
  ASSERT_NE(allocator, nullptr);
  auto restore_default = std::unique_ptr<void, std::function<void(void*)>>(
      reinterpret_cast<void*>(1), [&](void*) {
        ort_env->CreateSharedAllocator(
            cuda_device_, OrtDeviceMemoryType_DEFAULT,
            OrtDeviceAllocator, {});
      });

  Ort::SyncStream stream = cuda_device_.CreateSyncStream();
  auto* raw_allocator = static_cast<OrtAllocator*>(allocator);
  auto* raw_stream = static_cast<OrtSyncStream*>(stream);
  ASSERT_NE(raw_allocator->AllocOnStream, nullptr);

  constexpr size_t kBytes = 4096;
  void* quarantined_ptr = raw_allocator->AllocOnStream(raw_allocator, kBytes, raw_stream);
  ASSERT_NE(quarantined_ptr, nullptr);
  allocator.Free(quarantined_ptr);

  cudaStream_t cuda_stream = static_cast<cudaStream_t>(stream.GetHandle());
  bool capture_active = false;
  cudaGraph_t graph = nullptr;
  auto capture_cleanup = std::unique_ptr<void, std::function<void(void*)>>(
      reinterpret_cast<void*>(1), [&](void*) {
        if (capture_active) {
          cudaGraph_t cleanup_graph = nullptr;
          if (cudaStreamEndCapture(cuda_stream, &cleanup_graph) == cudaSuccess && cleanup_graph != nullptr) {
            cudaGraphDestroy(cleanup_graph);
          }
        }
        if (graph != nullptr) {
          cudaGraphDestroy(graph);
        }
      });

  ASSERT_EQ(cudaSuccess, cudaStreamBeginCapture(cuda_stream, cudaStreamCaptureModeThreadLocal));
  capture_active = true;
  ASSERT_EQ(cudaSuccess, cudaMemsetAsync(quarantined_ptr, 0, kBytes, cuda_stream));

  const int64_t allocated_before_release = GetStatInt(allocator.GetStats(), "TotalAllocatedBytes");
  stream = Ort::SyncStream{nullptr};

  ASSERT_EQ(cudaSuccess, cudaStreamEndCapture(cuda_stream, &graph));
  capture_active = false;
  ASSERT_NE(graph, nullptr);

  EXPECT_EQ(allocator.Alloc(kBytes), nullptr);

  allocator.Shrink();
  EXPECT_GE(GetStatInt(allocator.GetStats(), "TotalAllocatedBytes"), allocated_before_release);
}

// Verify multiple concurrent allocations from the arena.
TEST_F(CudaPluginArenaTest, DeviceAllocator_MultipleAllocations) {
  auto device_memory_info = cuda_device_.GetMemoryInfo(OrtDeviceMemoryType_DEFAULT);
  auto allocator = ort_env->GetSharedAllocator(device_memory_info);
  ASSERT_NE(allocator, nullptr);

  constexpr int kNumAllocs = 10;
  constexpr size_t kBytes = 2048;
  std::vector<void*> ptrs;
  ptrs.reserve(kNumAllocs);

  // RAII cleanup: free all pointers on early exit.
  auto cleanup = [&]() {
    for (void* ptr : ptrs) allocator.Free(ptr);
  };
  auto guard = std::unique_ptr<void, std::function<void(void*)>>(
      reinterpret_cast<void*>(1), [&](void*) { cleanup(); });

  for (int i = 0; i < kNumAllocs; ++i) {
    void* p = allocator.Alloc(kBytes);
    ASSERT_NE(p, nullptr) << "Allocation " << i << " failed.";
    ASSERT_EQ(cudaSuccess, cudaMemset(p, static_cast<int>(i & 0xFF), kBytes));
    ptrs.push_back(p);
  }

  ASSERT_EQ(cudaSuccess, cudaDeviceSynchronize());

  std::vector<unsigned char> host_buf(kBytes);
  for (int i = 0; i < kNumAllocs; ++i) {
    ASSERT_EQ(cudaSuccess, cudaMemcpy(host_buf.data(), ptrs[i], kBytes, cudaMemcpyDeviceToHost));
    unsigned char expected = static_cast<unsigned char>(i & 0xFF);
    for (size_t j = 0; j < kBytes; ++j) {
      ASSERT_EQ(host_buf[j], expected) << "Mismatch at alloc " << i << " byte " << j;
    }
  }

  // Guard will free remaining pointers; clear to avoid double-free.
  cleanup();
  ptrs.clear();

  auto stats = allocator.GetStats();
  EXPECT_GE(GetStatInt(stats, "NumAllocs"), kNumAllocs);
}

// Verify that the pinned allocator is also backed by an arena.
TEST_F(CudaPluginArenaTest, PinnedAllocator_IsArena) {
  auto pinned_memory_info = cuda_device_.GetMemoryInfo(OrtDeviceMemoryType_HOST_ACCESSIBLE);
  if (!pinned_memory_info) {
    GTEST_SKIP() << "No pinned memory info available for this device.";
  }

  auto allocator = ort_env->GetSharedAllocator(pinned_memory_info);
  if (!allocator) {
    GTEST_SKIP() << "No shared pinned allocator available.";
  }

  void* p = allocator.Alloc(1024);
  ASSERT_NE(p, nullptr);

  std::memset(p, 0xCD, 1024);
  auto* bytes = static_cast<unsigned char*>(p);
  EXPECT_EQ(bytes[0], 0xCD);
  EXPECT_EQ(bytes[1023], 0xCD);

  allocator.Free(p);

  auto stats = allocator.GetStats();
  EXPECT_GE(GetStatInt(stats, "NumArenaExtensions"), 1);
}

// Verify arena can handle zero-size allocation.
TEST_F(CudaPluginArenaTest, DeviceAllocator_ZeroSizeAlloc) {
  auto device_memory_info = cuda_device_.GetMemoryInfo(OrtDeviceMemoryType_DEFAULT);
  auto allocator = ort_env->GetSharedAllocator(device_memory_info);
  ASSERT_NE(allocator, nullptr);

  void* p = allocator.Alloc(0);
  EXPECT_EQ(p, nullptr);

  allocator.Free(nullptr);
}

TEST_F(CudaPluginArenaTest, ExternalAllocator_IsSessionScoped) {
  auto device_memory_info = cuda_device_.GetMemoryInfo(OrtDeviceMemoryType_DEFAULT);

  g_external_alloc_calls = 0;
  g_external_free_calls = 0;

  {
    Ort::SessionOptions so;
    std::unordered_map<std::string, std::string> provider_options = {
        {"gpu_external_alloc", std::to_string(reinterpret_cast<std::uintptr_t>(&CountingExternalAlloc))},
        {"gpu_external_free", std::to_string(reinterpret_cast<std::uintptr_t>(&CountingExternalFree))},
    };
    so.AppendExecutionProvider_V2(*ort_env, {cuda_device_}, provider_options);

    Ort::Session session(*ort_env, ORT_TSTR("testdata/mul_1.onnx"), so);
    Ort::Allocator allocator(session, device_memory_info);
    void* ptr = allocator.Alloc(1024);
    ASSERT_NE(ptr, nullptr);
    allocator.Free(ptr);
  }

  const int external_allocs_after_external_session = g_external_alloc_calls.load();
  EXPECT_GT(external_allocs_after_external_session, 0);
  EXPECT_EQ(g_external_free_calls.load(), external_allocs_after_external_session);

  {
    Ort::SessionOptions so;
    std::unordered_map<std::string, std::string> provider_options;
    so.AppendExecutionProvider_V2(*ort_env, {cuda_device_}, provider_options);

    Ort::Session session(*ort_env, ORT_TSTR("testdata/mul_1.onnx"), so);
    Ort::Allocator allocator(session, device_memory_info);
    void* ptr = allocator.Alloc(1024);
    ASSERT_NE(ptr, nullptr);
    allocator.Free(ptr);
  }

  EXPECT_EQ(g_external_alloc_calls.load(), external_allocs_after_external_session)
      << "A later session without external allocator options must not inherit callbacks from an earlier session.";
}

// A captured CUDA graph keeps writing to chunks its session freed, so sessions must not share a device arena.
TEST_F(CudaPluginArenaTest, DeviceAllocator_IsSessionScoped) {
  auto device_memory_info = cuda_device_.GetMemoryInfo(OrtDeviceMemoryType_DEFAULT);

  Ort::SessionOptions so;
  std::unordered_map<std::string, std::string> provider_options;
  so.AppendExecutionProvider_V2(*ort_env, {cuda_device_}, provider_options);

  Ort::Session session_a(*ort_env, ORT_TSTR("testdata/mul_1.onnx"), so);
  Ort::Session session_b(*ort_env, ORT_TSTR("testdata/mul_1.onnx"), so);
  Ort::Allocator allocator_a(session_a, device_memory_info);
  Ort::Allocator allocator_b(session_b, device_memory_info);
  auto shared_allocator = ort_env->GetSharedAllocator(device_memory_info);
  ASSERT_NE(shared_allocator, nullptr);

  const int64_t a_allocs_before = GetStatInt(allocator_a.GetStats(), "NumAllocs");
  const int64_t b_allocs_before = GetStatInt(allocator_b.GetStats(), "NumAllocs");
  const int64_t shared_allocs_before = GetStatInt(shared_allocator.GetStats(), "NumAllocs");

  void* ptr = allocator_a.Alloc(1024);
  ASSERT_NE(ptr, nullptr);
  allocator_a.Free(ptr);

  EXPECT_EQ(GetStatInt(allocator_a.GetStats(), "NumAllocs"), a_allocs_before + 1);
  EXPECT_EQ(GetStatInt(allocator_b.GetStats(), "NumAllocs"), b_allocs_before);
  EXPECT_EQ(GetStatInt(shared_allocator.GetStats(), "NumAllocs"), shared_allocs_before);
}

TEST_F(CudaPluginArenaTest, DeviceAllocator_HonorsPerSessionArenaOptions) {
  auto device_memory_info = cuda_device_.GetMemoryInfo(OrtDeviceMemoryType_DEFAULT);
  std::unordered_map<std::string, std::string> provider_options;

  Ort::SessionOptions small_arena_options;
  small_arena_options.AddConfigEntry("ep.cuda.arena.max_mem", "2097152");
  small_arena_options.AppendExecutionProvider_V2(*ort_env, {cuda_device_}, provider_options);

  Ort::SessionOptions large_arena_options;
  large_arena_options.AddConfigEntry("ep.cuda.arena.max_mem", "16777216");
  large_arena_options.AppendExecutionProvider_V2(*ort_env, {cuda_device_}, provider_options);

  Ort::Session small_arena_session(*ort_env, ORT_TSTR("testdata/mul_1.onnx"), small_arena_options);
  Ort::Session large_arena_session(*ort_env, ORT_TSTR("testdata/mul_1.onnx"), large_arena_options);
  Ort::Allocator small_arena_allocator(small_arena_session, device_memory_info);
  Ort::Allocator large_arena_allocator(large_arena_session, device_memory_info);

  EXPECT_EQ(GetStatInt(small_arena_allocator.GetStats(), "Limit"), 2 * 1024 * 1024);
  EXPECT_EQ(GetStatInt(large_arena_allocator.GetStats(), "Limit"), 16 * 1024 * 1024);

  constexpr size_t kAllocationSize = 4 * 1024 * 1024;
  EXPECT_EQ(small_arena_allocator.Alloc(kAllocationSize), nullptr);
  void* ptr = large_arena_allocator.Alloc(kAllocationSize);
  ASSERT_NE(ptr, nullptr);
  large_arena_allocator.Free(ptr);
}

// session.moe.offload.gpu_device_mem_limit caps the device memory a session's CUDA allocators may reserve. It is read
// from the session config rather than from the ep.cuda.* options, matching the bundled CUDA EP.
TEST_F(CudaPluginArenaTest, SessionDeviceMemLimit_AppliesToTheLimitedSessionOnly) {
  auto device_memory_info = cuda_device_.GetMemoryInfo(OrtDeviceMemoryType_DEFAULT);
  const std::unordered_map<std::string, std::string> provider_options;

  const auto create_session = [&](const char* limit) {
    Ort::SessionOptions so;
    if (limit != nullptr) {
      so.AddConfigEntry(kDeviceMemLimitSessionKey, limit);
    }
    so.AppendExecutionProvider_V2(*ort_env, {cuda_device_}, provider_options);
    return Ort::Session(*ort_env, ORT_TSTR("testdata/mul_1.onnx"), so);
  };

  // A limit below the first device allocation fails the session, and must not leak into the sessions created after it.
  EXPECT_THROW(create_session("1024"), Ort::Exception);

  for (const char* limit : {static_cast<const char*>(nullptr), "0", "1073741824"}) {
    SCOPED_TRACE(limit == nullptr ? "<unset>" : limit);
    auto session = create_session(limit);
    Ort::Allocator allocator(session, device_memory_info);
    void* ptr = allocator.Alloc(1024);
    ASSERT_NE(ptr, nullptr);
    allocator.Free(ptr);
  }
}

TEST_F(CudaPluginArenaTest, SessionDeviceMemLimit_RejectsInvalidValues) {
  const std::unordered_map<std::string, std::string> provider_options;

  for (const char* bad_value : {"", "-1", "abc", "1.5", "1 GiB", "18446744073709551616"}) {
    SCOPED_TRACE(std::string("value='") + bad_value + "'");
    Ort::SessionOptions so;
    so.AddConfigEntry(kDeviceMemLimitSessionKey, bad_value);
    so.AppendExecutionProvider_V2(*ort_env, {cuda_device_}, provider_options);

    try {
      Ort::Session session(*ort_env, ORT_TSTR("testdata/mul_1.onnx"), so);
      FAIL() << "Expected session creation to reject an invalid device memory limit.";
    } catch (const Ort::Exception& ex) {
      EXPECT_NE(std::string(ex.what()).find(kDeviceMemLimitSessionKey), std::string::npos) << ex.what();
    }
  }
}

TEST_F(CudaPluginArenaTest, SessionDeviceMemLimit_RejectsExternalAllocator) {
  Ort::SessionOptions so;
  so.AddConfigEntry(kDeviceMemLimitSessionKey, "1073741824");
  const std::unordered_map<std::string, std::string> provider_options = {
      {"gpu_external_alloc", std::to_string(reinterpret_cast<std::uintptr_t>(&CountingExternalAlloc))},
      {"gpu_external_free", std::to_string(reinterpret_cast<std::uintptr_t>(&CountingExternalFree))},
  };
  so.AppendExecutionProvider_V2(*ort_env, {cuda_device_}, provider_options);

  try {
    Ort::Session session(*ort_env, ORT_TSTR("testdata/mul_1.onnx"), so);
    FAIL() << "Expected the device memory limit to be rejected together with an external CUDA allocator.";
  } catch (const Ort::Exception& ex) {
    EXPECT_NE(std::string(ex.what()).find(kDeviceMemLimitSessionKey), std::string::npos) << ex.what();
    EXPECT_NE(std::string(ex.what()).find("does not support external CUDA allocators"), std::string::npos)
        << ex.what();
  }
}

TEST_F(CudaPluginArenaTest, CudaGraphRejectsEnvironmentAllocator) {
  Ort::SessionOptions so;
  so.AddConfigEntry("session.use_env_allocators", "1");
  std::unordered_map<std::string, std::string> provider_options = {
      {"enable_cuda_graph", "1"},
  };
  so.AppendExecutionProvider_V2(*ort_env, {cuda_device_}, provider_options);

  try {
    Ort::Session session(*ort_env, ORT_TSTR("testdata/mul_1.onnx"), so);
    FAIL() << "Expected session creation to reject a shared environment allocator with CUDA graphs.";
  } catch (const Ort::Exception& ex) {
    EXPECT_EQ(ex.GetOrtErrorCode(), ORT_INVALID_ARGUMENT);
    EXPECT_NE(std::string(ex.what()).find("session.use_env_allocators=1"), std::string::npos);
  }
}

// Verify arena handles a large allocation.
TEST_F(CudaPluginArenaTest, DeviceAllocator_LargeAllocation) {
  auto device_memory_info = cuda_device_.GetMemoryInfo(OrtDeviceMemoryType_DEFAULT);
  auto allocator = ort_env->GetSharedAllocator(device_memory_info);
  ASSERT_NE(allocator, nullptr);

  constexpr size_t kLargeSize = 32 * 1024 * 1024;
  void* p = allocator.Alloc(kLargeSize);
  ASSERT_NE(p, nullptr);
  auto p_guard = std::unique_ptr<void, std::function<void(void*)>>(
      p, [&allocator](void* ptr) { allocator.Free(ptr); });

  ASSERT_EQ(cudaSuccess, cudaMemset(p, 0xFF, kLargeSize));
  ASSERT_EQ(cudaSuccess, cudaDeviceSynchronize());
}

// Verify GetStats reports InUse correctly during allocation lifecycle.
TEST_F(CudaPluginArenaTest, DeviceAllocator_StatsTrackBytesInUse) {
  auto device_memory_info = cuda_device_.GetMemoryInfo(OrtDeviceMemoryType_DEFAULT);
  auto allocator = ort_env->GetSharedAllocator(device_memory_info);
  ASSERT_NE(allocator, nullptr);

  auto stats_before = allocator.GetStats();
  int64_t inuse_before = GetStatInt(stats_before, "InUse");

  constexpr size_t kBytes = 4096;
  void* p = allocator.Alloc(kBytes);
  ASSERT_NE(p, nullptr);

  auto stats_during = allocator.GetStats();
  int64_t inuse_during = GetStatInt(stats_during, "InUse");
  EXPECT_GT(inuse_during, inuse_before);

  allocator.Free(p);

  auto stats_after = allocator.GetStats();
  int64_t inuse_after = GetStatInt(stats_after, "InUse");
  EXPECT_LE(inuse_after, inuse_before);
}

// Verify GetStats reports RequestedInUse correctly (actual requested bytes, excludes padding).
TEST_F(CudaPluginArenaTest, DeviceAllocator_StatsTrackBytesRequestedInUse) {
  auto device_memory_info = cuda_device_.GetMemoryInfo(OrtDeviceMemoryType_DEFAULT);
  auto allocator = ort_env->GetSharedAllocator(device_memory_info);
  ASSERT_NE(allocator, nullptr);

  auto stats_before = allocator.GetStats();
  int64_t requested_before = GetStatInt(stats_before, "RequestedInUse");

  constexpr size_t kBytes = 100;  // intentionally not a power-of-2 to highlight rounding difference
  void* p = allocator.Alloc(kBytes);
  ASSERT_NE(p, nullptr);

  auto stats_during = allocator.GetStats();
  int64_t requested_during = GetStatInt(stats_during, "RequestedInUse");
  int64_t inuse_during = GetStatInt(stats_during, "InUse");
  EXPECT_EQ(requested_during - requested_before, static_cast<int64_t>(kBytes));
  EXPECT_GE(inuse_during, requested_during);  // InUse >= RequestedInUse due to rounding

  allocator.Free(p);

  auto stats_after = allocator.GetStats();
  int64_t requested_after = GetStatInt(stats_after, "RequestedInUse");
  EXPECT_EQ(requested_after, requested_before);
}

// Verify arena can be replaced via CreateSharedAllocator with custom config.
// Restores the default allocator at the end to avoid affecting shuffled test ordering.
TEST_F(CudaPluginArenaTest, DeviceAllocator_ReplaceWithCustomConfig) {
  auto device_memory_info = cuda_device_.GetMemoryInfo(OrtDeviceMemoryType_DEFAULT);
  auto allocator = ort_env->GetSharedAllocator(device_memory_info);
  ASSERT_NE(allocator, nullptr);

  Ort::KeyValuePairs allocator_options;
  allocator_options.Add("arena.initial_chunk_size_bytes", "25600");

  auto new_allocator = ort_env->CreateSharedAllocator(
      cuda_device_, OrtDeviceMemoryType_DEFAULT,
      OrtDeviceAllocator,
      allocator_options);
  ASSERT_NE(new_allocator, nullptr);

  void* p = new_allocator.Alloc(256);
  ASSERT_NE(p, nullptr);
  new_allocator.Free(p);

  auto stats = new_allocator.GetStats();
  int64_t total_allocated = GetStatInt(stats, "TotalAllocated");
  EXPECT_EQ(total_allocated, 25600);

  // Restore the default shared allocator so subsequent tests (under --gtest_shuffle)
  // can call GetSharedAllocator without hitting an empty slot.
  ort_env->CreateSharedAllocator(
      cuda_device_, OrtDeviceMemoryType_DEFAULT,
      OrtDeviceAllocator, {});
}

// --- Negative / defensive tests ---

TEST_F(CudaPluginArenaTest, DeviceAllocator_FreeNullptrIsSafe) {
  auto device_memory_info = cuda_device_.GetMemoryInfo(OrtDeviceMemoryType_DEFAULT);
  auto allocator = ort_env->GetSharedAllocator(device_memory_info);
  ASSERT_NE(allocator, nullptr);

  // Free(nullptr) should be a no-op; must not crash.
  allocator.Free(nullptr);
}

TEST_F(CudaPluginArenaTest, DeviceAllocator_InvalidConfigIsRejected) {
  // Providing a non-numeric value for a numeric arena config key should
  // result in an invalid ArenaConfig (IsValid() == false) which causes
  // CreateSharedAllocator to return an error.
  Ort::KeyValuePairs bad_options;
  bad_options.Add("arena.initial_chunk_size_bytes", "not_a_number");

  try {
    ORT_IGNORE_RETURN_VALUE(ort_env->CreateSharedAllocator(
        cuda_device_, OrtDeviceMemoryType_DEFAULT,
        OrtDeviceAllocator,
        bad_options));
    // If we get here, the allocator was created — that's wrong.
    // Clean up and fail.
    ort_env->CreateSharedAllocator(
        cuda_device_, OrtDeviceMemoryType_DEFAULT,
        OrtDeviceAllocator, {});
    FAIL() << "Expected CreateSharedAllocator to reject invalid config.";
  } catch (const Ort::Exception&) {
    // Expected: invalid config should produce an error.
  }

  // Restore the default shared allocator.
  ort_env->CreateSharedAllocator(
      cuda_device_, OrtDeviceMemoryType_DEFAULT,
      OrtDeviceAllocator, {});
}

TEST_F(CudaPluginArenaTest, DeviceAllocator_NegativeConfigIsRejected) {
  // Negative values for arena config should fail validation.
  Ort::KeyValuePairs bad_options;
  bad_options.Add("arena.initial_chunk_size_bytes", "-100");

  try {
    ORT_IGNORE_RETURN_VALUE(ort_env->CreateSharedAllocator(
        cuda_device_, OrtDeviceMemoryType_DEFAULT,
        OrtDeviceAllocator,
        bad_options));
    ort_env->CreateSharedAllocator(
        cuda_device_, OrtDeviceMemoryType_DEFAULT,
        OrtDeviceAllocator, {});
    FAIL() << "Expected CreateSharedAllocator to reject negative config value.";
  } catch (const Ort::Exception&) {
    // Expected
  }

  ort_env->CreateSharedAllocator(
      cuda_device_, OrtDeviceMemoryType_DEFAULT,
      OrtDeviceAllocator, {});
}

TEST_F(CudaPluginArenaTest, DeviceAllocator_MaxMemZeroTreatedAsUnlimited) {
  // arena.max_mem=0 should be treated as unlimited (SIZE_MAX).
  // The arena should create successfully and allow allocations.
  Ort::KeyValuePairs options;
  options.Add("arena.max_mem", "0");

  auto allocator = ort_env->CreateSharedAllocator(
      cuda_device_, OrtDeviceMemoryType_DEFAULT,
      OrtDeviceAllocator,
      options);
  ASSERT_NE(allocator, nullptr);

  void* p = allocator.Alloc(1024);
  ASSERT_NE(p, nullptr);
  allocator.Free(p);

  // Restore default.
  ort_env->CreateSharedAllocator(
      cuda_device_, OrtDeviceMemoryType_DEFAULT,
      OrtDeviceAllocator, {});
}

TEST_F(CudaPluginArenaTest, DeviceAllocator_ReserveRespectsBudget) {
  // Set a small max_mem budget and verify Reserve returns nullptr
  // when allocation would exceed it.
  Ort::KeyValuePairs options;
  options.Add("arena.max_mem", "65536");
  options.Add("arena.initial_chunk_size_bytes", "4096");

  auto allocator = ort_env->CreateSharedAllocator(
      cuda_device_, OrtDeviceMemoryType_DEFAULT,
      OrtDeviceAllocator,
      options);
  ASSERT_NE(allocator, nullptr);

  // Reserve more than the budget should return nullptr.
  void* p = allocator.Reserve(128 * 1024);
  EXPECT_EQ(p, nullptr);

  // Restore default.
  ort_env->CreateSharedAllocator(
      cuda_device_, OrtDeviceMemoryType_DEFAULT,
      OrtDeviceAllocator, {});
}

// ---------------------------------------------------------------------------
// CudaMempoolOrtAllocator tests
// ---------------------------------------------------------------------------

TEST_F(CudaPluginArenaTest, Mempool_BasicAllocFree) {
  // Enable mempool and verify basic alloc/free roundtrip on device memory.
  Ort::KeyValuePairs options;
  options.Add("arena.use_cuda_mempool", "1");

  auto allocator = ort_env->CreateSharedAllocator(
      cuda_device_, OrtDeviceMemoryType_DEFAULT,
      OrtDeviceAllocator,
      options);
  ASSERT_NE(allocator, nullptr);

  // RAII: restore default allocator on any exit path.
  auto restore_default = std::unique_ptr<void, std::function<void(void*)>>(
      reinterpret_cast<void*>(1), [&](void*) {
        ort_env->CreateSharedAllocator(
            cuda_device_, OrtDeviceMemoryType_DEFAULT,
            OrtDeviceAllocator, {});
      });

  constexpr size_t kBytes = 4096;
  void* p = allocator.Alloc(kBytes);
  ASSERT_NE(p, nullptr);
  auto p_guard = std::unique_ptr<void, std::function<void(void*)>>(
      p, [&allocator](void* ptr) { allocator.Free(ptr); });

  // Verify the memory is usable on the GPU.
  ASSERT_EQ(cudaSuccess, cudaMemset(p, 0xAB, kBytes));
  ASSERT_EQ(cudaSuccess, cudaDeviceSynchronize());

  std::vector<unsigned char> host_buf(kBytes);
  ASSERT_EQ(cudaSuccess, cudaMemcpy(host_buf.data(), p, kBytes, cudaMemcpyDeviceToHost));
  for (size_t i = 0; i < kBytes; ++i) {
    ASSERT_EQ(host_buf[i], 0xAB) << "Mismatch at byte " << i;
  }
}

TEST_F(CudaPluginArenaTest, Mempool_MultipleAllocations) {
  Ort::KeyValuePairs options;
  options.Add("arena.use_cuda_mempool", "1");

  auto allocator = ort_env->CreateSharedAllocator(
      cuda_device_, OrtDeviceMemoryType_DEFAULT,
      OrtDeviceAllocator,
      options);
  ASSERT_NE(allocator, nullptr);

  // RAII: restore default allocator on any exit path.
  auto restore_default = std::unique_ptr<void, std::function<void(void*)>>(
      reinterpret_cast<void*>(1), [&](void*) {
        ort_env->CreateSharedAllocator(
            cuda_device_, OrtDeviceMemoryType_DEFAULT,
            OrtDeviceAllocator, {});
      });

  constexpr int kNumAllocs = 8;
  constexpr size_t kBytes = 2048;
  std::vector<void*> ptrs;
  ptrs.reserve(kNumAllocs);

  auto cleanup_ptrs = [&]() {
    for (void* ptr : ptrs) allocator.Free(ptr);
  };
  auto ptrs_guard = std::unique_ptr<void, std::function<void(void*)>>(
      reinterpret_cast<void*>(1), [&](void*) { cleanup_ptrs(); });

  for (int i = 0; i < kNumAllocs; ++i) {
    void* p = allocator.Alloc(kBytes);
    ASSERT_NE(p, nullptr) << "Allocation " << i << " failed.";
    ASSERT_EQ(cudaSuccess, cudaMemset(p, static_cast<int>(i & 0xFF), kBytes));
    ptrs.push_back(p);
  }

  ASSERT_EQ(cudaSuccess, cudaDeviceSynchronize());

  std::vector<unsigned char> host_buf(kBytes);
  for (int i = 0; i < kNumAllocs; ++i) {
    ASSERT_EQ(cudaSuccess, cudaMemcpy(host_buf.data(), ptrs[i], kBytes, cudaMemcpyDeviceToHost));
    unsigned char expected = static_cast<unsigned char>(i & 0xFF);
    for (size_t j = 0; j < kBytes; ++j) {
      ASSERT_EQ(host_buf[j], expected) << "Mismatch at alloc " << i << " byte " << j;
    }
  }

  // Explicit cleanup; clear to prevent guard double-free.
  cleanup_ptrs();
  ptrs.clear();
}

TEST_F(CudaPluginArenaTest, Mempool_StatsAreReported) {
  Ort::KeyValuePairs options;
  options.Add("arena.use_cuda_mempool", "1");

  auto allocator = ort_env->CreateSharedAllocator(
      cuda_device_, OrtDeviceMemoryType_DEFAULT,
      OrtDeviceAllocator,
      options);
  ASSERT_NE(allocator, nullptr);

  auto restore_default = std::unique_ptr<void, std::function<void(void*)>>(
      reinterpret_cast<void*>(1), [&](void*) {
        ort_env->CreateSharedAllocator(
            cuda_device_, OrtDeviceMemoryType_DEFAULT,
            OrtDeviceAllocator, {});
      });

  constexpr size_t kBytes = 1024;
  void* p = allocator.Alloc(kBytes);
  ASSERT_NE(p, nullptr);
  auto p_guard = std::unique_ptr<void, std::function<void(void*)>>(
      p, [&allocator](void* ptr) { allocator.Free(ptr); });

  auto stats = allocator.GetStats();
  EXPECT_GE(GetStatInt(stats, "NumAllocs"), 1);
  EXPECT_GT(GetStatInt(stats, "InUse"), 0);

  p_guard.reset();  // Free p

  auto stats_after = allocator.GetStats();
  EXPECT_EQ(GetStatInt(stats_after, "InUse"), 0);
}

TEST_F(CudaPluginArenaTest, Mempool_ZeroSizeAllocReturnsNull) {
  Ort::KeyValuePairs options;
  options.Add("arena.use_cuda_mempool", "1");

  auto allocator = ort_env->CreateSharedAllocator(
      cuda_device_, OrtDeviceMemoryType_DEFAULT,
      OrtDeviceAllocator,
      options);
  ASSERT_NE(allocator, nullptr);

  auto restore_default = std::unique_ptr<void, std::function<void(void*)>>(
      reinterpret_cast<void*>(1), [&](void*) {
        ort_env->CreateSharedAllocator(
            cuda_device_, OrtDeviceMemoryType_DEFAULT,
            OrtDeviceAllocator, {});
      });

  void* p = allocator.Alloc(0);
  EXPECT_EQ(p, nullptr);

  // Free(nullptr) should be safe.
  allocator.Free(nullptr);
}

TEST_F(CudaPluginArenaTest, Mempool_LargeAllocation) {
  Ort::KeyValuePairs options;
  options.Add("arena.use_cuda_mempool", "1");

  auto allocator = ort_env->CreateSharedAllocator(
      cuda_device_, OrtDeviceMemoryType_DEFAULT,
      OrtDeviceAllocator,
      options);
  ASSERT_NE(allocator, nullptr);

  // RAII: restore default allocator on any exit path.
  auto restore_default = std::unique_ptr<void, std::function<void(void*)>>(
      reinterpret_cast<void*>(1), [&](void*) {
        ort_env->CreateSharedAllocator(
            cuda_device_, OrtDeviceMemoryType_DEFAULT,
            OrtDeviceAllocator, {});
      });

  constexpr size_t kLargeSize = 32 * 1024 * 1024;  // 32 MB
  void* p = allocator.Alloc(kLargeSize);
  ASSERT_NE(p, nullptr);
  auto p_guard = std::unique_ptr<void, std::function<void(void*)>>(
      p, [&allocator](void* ptr) { allocator.Free(ptr); });

  ASSERT_EQ(cudaSuccess, cudaMemset(p, 0xFF, kLargeSize));
  ASSERT_EQ(cudaSuccess, cudaDeviceSynchronize());
}

TEST_F(CudaPluginArenaTest, Mempool_CustomReleaseThreshold) {
  // Verify mempool can be created with a custom release threshold.
  Ort::KeyValuePairs options;
  options.Add("arena.use_cuda_mempool", "1");
  options.Add("arena.cuda_mempool_release_threshold", "1048576");  // 1 MB

  auto allocator = ort_env->CreateSharedAllocator(
      cuda_device_, OrtDeviceMemoryType_DEFAULT,
      OrtDeviceAllocator,
      options);
  ASSERT_NE(allocator, nullptr);

  auto restore_default = std::unique_ptr<void, std::function<void(void*)>>(
      reinterpret_cast<void*>(1), [&](void*) {
        ort_env->CreateSharedAllocator(
            cuda_device_, OrtDeviceMemoryType_DEFAULT,
            OrtDeviceAllocator, {});
      });

  void* p = allocator.Alloc(4096);
  ASSERT_NE(p, nullptr);
  allocator.Free(p);
}

TEST_F(CudaPluginArenaTest, Mempool_FreeNullptrIsSafe) {
  Ort::KeyValuePairs options;
  options.Add("arena.use_cuda_mempool", "1");

  auto allocator = ort_env->CreateSharedAllocator(
      cuda_device_, OrtDeviceMemoryType_DEFAULT,
      OrtDeviceAllocator,
      options);
  ASSERT_NE(allocator, nullptr);

  auto restore_default = std::unique_ptr<void, std::function<void(void*)>>(
      reinterpret_cast<void*>(1), [&](void*) {
        ort_env->CreateSharedAllocator(
            cuda_device_, OrtDeviceMemoryType_DEFAULT,
            OrtDeviceAllocator, {});
      });

  // Must not crash.
  allocator.Free(nullptr);
}

// ---------------------------------------------------------------------------
// Arena config coverage tests
// ---------------------------------------------------------------------------

// Verify kSameAsRequested extend strategy allocates exactly the requested amount.
TEST_F(CudaPluginArenaTest, DeviceAllocator_SameAsRequestedStrategy) {
  Ort::KeyValuePairs options;
  options.Add("arena.extend_strategy", "1");  // kSameAsRequested
  options.Add("arena.initial_chunk_size_bytes", "4096");

  auto allocator = ort_env->CreateSharedAllocator(
      cuda_device_, OrtDeviceMemoryType_DEFAULT,
      OrtDeviceAllocator,
      options);
  ASSERT_NE(allocator, nullptr);

  auto restore_default = std::unique_ptr<void, std::function<void(void*)>>(
      reinterpret_cast<void*>(1), [&](void*) {
        ort_env->CreateSharedAllocator(
            cuda_device_, OrtDeviceMemoryType_DEFAULT,
            OrtDeviceAllocator, {});
      });

  void* p = allocator.Alloc(2048);
  ASSERT_NE(p, nullptr);
  allocator.Free(p);

  auto stats = allocator.GetStats();
  // kSameAsRequested: each extension allocates exactly what's needed (rounded to kMinAllocationSize).
  EXPECT_GE(GetStatInt(stats, "NumArenaExtensions"), 1);
}

// Verify max_dead_bytes_per_chunk config is accepted and arena works.
TEST_F(CudaPluginArenaTest, DeviceAllocator_MaxDeadBytesConfig) {
  Ort::KeyValuePairs options;
  options.Add("arena.max_dead_bytes_per_chunk", "1024");

  auto allocator = ort_env->CreateSharedAllocator(
      cuda_device_, OrtDeviceMemoryType_DEFAULT,
      OrtDeviceAllocator,
      options);
  ASSERT_NE(allocator, nullptr);

  auto restore_default = std::unique_ptr<void, std::function<void(void*)>>(
      reinterpret_cast<void*>(1), [&](void*) {
        ort_env->CreateSharedAllocator(
            cuda_device_, OrtDeviceMemoryType_DEFAULT,
            OrtDeviceAllocator, {});
      });

  // A small max_dead_bytes forces more aggressive splitting.
  void* p1 = allocator.Alloc(512);
  ASSERT_NE(p1, nullptr);
  void* p2 = allocator.Alloc(256);
  ASSERT_NE(p2, nullptr);
  allocator.Free(p1);
  allocator.Free(p2);
}

// Verify initial_growth_chunk_size_bytes config is accepted.
TEST_F(CudaPluginArenaTest, DeviceAllocator_InitialGrowthChunkSizeConfig) {
  Ort::KeyValuePairs options;
  options.Add("arena.initial_growth_chunk_size_bytes", "8192");

  auto allocator = ort_env->CreateSharedAllocator(
      cuda_device_, OrtDeviceMemoryType_DEFAULT,
      OrtDeviceAllocator,
      options);
  ASSERT_NE(allocator, nullptr);

  auto restore_default = std::unique_ptr<void, std::function<void(void*)>>(
      reinterpret_cast<void*>(1), [&](void*) {
        ort_env->CreateSharedAllocator(
            cuda_device_, OrtDeviceMemoryType_DEFAULT,
            OrtDeviceAllocator, {});
      });

  void* p = allocator.Alloc(1024);
  ASSERT_NE(p, nullptr);
  allocator.Free(p);
}

// Verify max_power_of_two_extend_bytes config is accepted.
TEST_F(CudaPluginArenaTest, DeviceAllocator_MaxPowerOfTwoExtendConfig) {
  Ort::KeyValuePairs options;
  options.Add("arena.max_power_of_two_extend_bytes", "1048576");  // 1 MB cap

  auto allocator = ort_env->CreateSharedAllocator(
      cuda_device_, OrtDeviceMemoryType_DEFAULT,
      OrtDeviceAllocator,
      options);
  ASSERT_NE(allocator, nullptr);

  auto restore_default = std::unique_ptr<void, std::function<void(void*)>>(
      reinterpret_cast<void*>(1), [&](void*) {
        ort_env->CreateSharedAllocator(
            cuda_device_, OrtDeviceMemoryType_DEFAULT,
            OrtDeviceAllocator, {});
      });

  void* p = allocator.Alloc(2048);
  ASSERT_NE(p, nullptr);
  allocator.Free(p);
}

// Verify multiple config keys combined.
TEST_F(CudaPluginArenaTest, DeviceAllocator_CombinedConfig) {
  Ort::KeyValuePairs options;
  options.Add("arena.extend_strategy", "1");  // kSameAsRequested
  options.Add("arena.initial_chunk_size_bytes", "8192");
  options.Add("arena.max_dead_bytes_per_chunk", "512");
  options.Add("arena.max_mem", "2097152");  // 2 MB

  auto allocator = ort_env->CreateSharedAllocator(
      cuda_device_, OrtDeviceMemoryType_DEFAULT,
      OrtDeviceAllocator,
      options);
  ASSERT_NE(allocator, nullptr);

  auto restore_default = std::unique_ptr<void, std::function<void(void*)>>(
      reinterpret_cast<void*>(1), [&](void*) {
        ort_env->CreateSharedAllocator(
            cuda_device_, OrtDeviceMemoryType_DEFAULT,
            OrtDeviceAllocator, {});
      });

  void* p = allocator.Alloc(4096);
  ASSERT_NE(p, nullptr);
  allocator.Free(p);

  auto stats = allocator.GetStats();
  EXPECT_GE(GetStatInt(stats, "NumAllocs"), 1);
}

// Verify arena chunk splitting: allocate a large chunk then a small one.
// The second allocation should reuse a split portion of the first free chunk.
TEST_F(CudaPluginArenaTest, DeviceAllocator_ChunkSplitting) {
  Ort::KeyValuePairs options;
  options.Add("arena.initial_chunk_size_bytes", "65536");
  options.Add("arena.max_dead_bytes_per_chunk", "256");  // force aggressive splitting

  auto allocator = ort_env->CreateSharedAllocator(
      cuda_device_, OrtDeviceMemoryType_DEFAULT,
      OrtDeviceAllocator,
      options);
  ASSERT_NE(allocator, nullptr);

  auto restore_default = std::unique_ptr<void, std::function<void(void*)>>(
      reinterpret_cast<void*>(1), [&](void*) {
        ort_env->CreateSharedAllocator(
            cuda_device_, OrtDeviceMemoryType_DEFAULT,
            OrtDeviceAllocator, {});
      });

  // First alloc triggers arena extension.
  void* p1 = allocator.Alloc(256);
  ASSERT_NE(p1, nullptr);

  auto stats1 = allocator.GetStats();
  int64_t ext1 = GetStatInt(stats1, "NumArenaExtensions");

  // Second alloc should reuse the remainder of the first chunk (no new extension).
  void* p2 = allocator.Alloc(256);
  ASSERT_NE(p2, nullptr);

  auto stats2 = allocator.GetStats();
  int64_t ext2 = GetStatInt(stats2, "NumArenaExtensions");
  EXPECT_EQ(ext1, ext2) << "Second alloc should split from existing chunk, not extend.";

  allocator.Free(p1);
  allocator.Free(p2);
}

// Verify chunk coalescing: alloc two adjacent chunks, free both, then alloc a large one
// that only fits if the two free chunks are merged.
TEST_F(CudaPluginArenaTest, DeviceAllocator_ChunkCoalescing) {
  Ort::KeyValuePairs options;
  // Use kNextPowerOfTwo (default) so that both small allocations come from
  // a single extension region and their freed chunks are contiguous.
  options.Add("arena.initial_chunk_size_bytes", "16384");

  auto allocator = ort_env->CreateSharedAllocator(
      cuda_device_, OrtDeviceMemoryType_DEFAULT,
      OrtDeviceAllocator,
      options);
  ASSERT_NE(allocator, nullptr);

  auto restore_default = std::unique_ptr<void, std::function<void(void*)>>(
      reinterpret_cast<void*>(1), [&](void*) {
        ort_env->CreateSharedAllocator(
            cuda_device_, OrtDeviceMemoryType_DEFAULT,
            OrtDeviceAllocator, {});
      });

  constexpr size_t kSize = 4096;
  void* p1 = allocator.Alloc(kSize);
  void* p2 = allocator.Alloc(kSize);
  ASSERT_NE(p1, nullptr);
  ASSERT_NE(p2, nullptr);

  auto stats_before = allocator.GetStats();
  int64_t ext_before = GetStatInt(stats_before, "NumArenaExtensions");

  // Free both — the arena should coalesce them into a single free chunk.
  allocator.Free(p1);
  allocator.Free(p2);

  // Allocate a size that fits into the coalesced free chunk.
  void* p3 = allocator.Alloc(kSize * 2);
  ASSERT_NE(p3, nullptr);

  auto stats_after = allocator.GetStats();
  int64_t ext_after = GetStatInt(stats_after, "NumArenaExtensions");
  // Coalescing: the large alloc should reuse the merged free chunk without extending.
  EXPECT_EQ(ext_before, ext_after) << "Coalesced free chunk should serve the large alloc.";

  allocator.Free(p3);
}

// Verify Reserve within budget succeeds and the reserved memory is freed correctly.
TEST_F(CudaPluginArenaTest, DeviceAllocator_ReserveWithinBudget) {
  Ort::KeyValuePairs options;
  options.Add("arena.max_mem", "2097152");  // 2 MB
  options.Add("arena.initial_chunk_size_bytes", "4096");

  auto allocator = ort_env->CreateSharedAllocator(
      cuda_device_, OrtDeviceMemoryType_DEFAULT,
      OrtDeviceAllocator,
      options);
  ASSERT_NE(allocator, nullptr);

  auto restore_default = std::unique_ptr<void, std::function<void(void*)>>(
      reinterpret_cast<void*>(1), [&](void*) {
        ort_env->CreateSharedAllocator(
            cuda_device_, OrtDeviceMemoryType_DEFAULT,
            OrtDeviceAllocator, {});
      });

  void* p = allocator.Reserve(4096);
  ASSERT_NE(p, nullptr);

  // Reserved memory contributes to InUse.
  auto stats = allocator.GetStats();
  EXPECT_GT(GetStatInt(stats, "InUse"), 0);
  EXPECT_GE(GetStatInt(stats, "NumReserves"), 1);

  // Free the reserved chunk.
  allocator.Free(p);

  auto stats_after = allocator.GetStats();
  EXPECT_EQ(GetStatInt(stats_after, "InUse"), 0);
}

// Verify max_mem exactly exhausted: alloc up to the limit, then one more should fail.
TEST_F(CudaPluginArenaTest, DeviceAllocator_MaxMemExhaustion) {
  constexpr size_t kMaxMem = 65536;
  Ort::KeyValuePairs options;
  options.Add("arena.max_mem", std::to_string(kMaxMem).c_str());
  options.Add("arena.initial_chunk_size_bytes", std::to_string(kMaxMem).c_str());

  auto allocator = ort_env->CreateSharedAllocator(
      cuda_device_, OrtDeviceMemoryType_DEFAULT,
      OrtDeviceAllocator,
      options);
  ASSERT_NE(allocator, nullptr);

  auto restore_default = std::unique_ptr<void, std::function<void(void*)>>(
      reinterpret_cast<void*>(1), [&](void*) {
        ort_env->CreateSharedAllocator(
            cuda_device_, OrtDeviceMemoryType_DEFAULT,
            OrtDeviceAllocator, {});
      });

  // Exhaust the arena.
  void* p1 = allocator.Alloc(kMaxMem);
  ASSERT_NE(p1, nullptr);

  // Arena is full — next alloc should return nullptr (not crash).
  void* p2 = allocator.Alloc(256);
  EXPECT_EQ(p2, nullptr);

  allocator.Free(p1);
}

// Verify non-numeric max_mem is rejected.
TEST_F(CudaPluginArenaTest, DeviceAllocator_InvalidMaxMemIsRejected) {
  Ort::KeyValuePairs bad_options;
  bad_options.Add("arena.max_mem", "abc");

  try {
    ORT_IGNORE_RETURN_VALUE(ort_env->CreateSharedAllocator(
        cuda_device_, OrtDeviceMemoryType_DEFAULT,
        OrtDeviceAllocator,
        bad_options));
    ort_env->CreateSharedAllocator(
        cuda_device_, OrtDeviceMemoryType_DEFAULT,
        OrtDeviceAllocator, {});
    FAIL() << "Expected CreateSharedAllocator to reject invalid max_mem.";
  } catch (const Ort::Exception&) {
    // Expected
  }

  ort_env->CreateSharedAllocator(
      cuda_device_, OrtDeviceMemoryType_DEFAULT,
      OrtDeviceAllocator, {});
}

// Verify pinned allocator with custom config.
TEST_F(CudaPluginArenaTest, PinnedAllocator_CustomConfig) {
  auto pinned_memory_info = cuda_device_.GetMemoryInfo(OrtDeviceMemoryType_HOST_ACCESSIBLE);
  if (!pinned_memory_info) {
    GTEST_SKIP() << "No pinned memory info available for this device.";
  }

  Ort::KeyValuePairs options;
  options.Add("arena.initial_chunk_size_bytes", "16384");

  auto allocator = ort_env->CreateSharedAllocator(
      cuda_device_, OrtDeviceMemoryType_HOST_ACCESSIBLE,
      OrtDeviceAllocator,
      options);
  if (!allocator) {
    GTEST_SKIP() << "No shared pinned allocator from CreateSharedAllocator.";
  }

  auto restore_default = std::unique_ptr<void, std::function<void(void*)>>(
      reinterpret_cast<void*>(1), [&](void*) {
        ort_env->CreateSharedAllocator(
            cuda_device_, OrtDeviceMemoryType_HOST_ACCESSIBLE,
            OrtDeviceAllocator, {});
      });

  void* p = allocator.Alloc(1024);
  ASSERT_NE(p, nullptr);

  // Pinned memory should be directly usable from host.
  std::memset(p, 0xAA, 1024);
  auto* bytes = static_cast<unsigned char*>(p);
  EXPECT_EQ(bytes[0], 0xAA);
  EXPECT_EQ(bytes[1023], 0xAA);

  allocator.Free(p);

  auto stats = allocator.GetStats();
  EXPECT_EQ(GetStatInt(stats, "TotalAllocated"), 16384);
}

// Verify pinned: alloc, free, realloc reuses memory.
TEST_F(CudaPluginArenaTest, PinnedAllocator_Reuse) {
  auto pinned_memory_info = cuda_device_.GetMemoryInfo(OrtDeviceMemoryType_HOST_ACCESSIBLE);
  if (!pinned_memory_info) {
    GTEST_SKIP() << "No pinned memory info available for this device.";
  }

  auto allocator = ort_env->GetSharedAllocator(pinned_memory_info);
  if (!allocator) {
    GTEST_SKIP() << "No shared pinned allocator available.";
  }

  void* p1 = allocator.Alloc(512);
  ASSERT_NE(p1, nullptr);
  allocator.Free(p1);

  auto stats1 = allocator.GetStats();
  int64_t ext1 = GetStatInt(stats1, "NumArenaExtensions");

  void* p2 = allocator.Alloc(512);
  ASSERT_NE(p2, nullptr);
  allocator.Free(p2);

  auto stats2 = allocator.GetStats();
  int64_t ext2 = GetStatInt(stats2, "NumArenaExtensions");
  EXPECT_EQ(ext1, ext2) << "Pinned arena should reuse freed chunk.";
}

// Verify all stat keys are reported for the device arena.
TEST_F(CudaPluginArenaTest, DeviceAllocator_AllStatsKeysPresent) {
  auto device_memory_info = cuda_device_.GetMemoryInfo(OrtDeviceMemoryType_DEFAULT);
  auto allocator = ort_env->GetSharedAllocator(device_memory_info);
  ASSERT_NE(allocator, nullptr);

  void* p = allocator.Alloc(1024);
  ASSERT_NE(p, nullptr);
  allocator.Free(p);

  auto stats = allocator.GetStats();
  // All known stat keys should be present.
  EXPECT_FALSE(GetStatValue(stats, "Limit").empty());
  EXPECT_FALSE(GetStatValue(stats, "InUse").empty());
  EXPECT_FALSE(GetStatValue(stats, "TotalAllocated").empty());
  EXPECT_FALSE(GetStatValue(stats, "MaxInUse").empty());
  EXPECT_FALSE(GetStatValue(stats, "NumAllocs").empty());
  EXPECT_FALSE(GetStatValue(stats, "NumReserves").empty());
  EXPECT_FALSE(GetStatValue(stats, "NumArenaExtensions").empty());
  EXPECT_FALSE(GetStatValue(stats, "NumArenaShrinkages").empty());
  EXPECT_FALSE(GetStatValue(stats, "MaxAllocSize").empty());
}

// Verify mempool bytes_to_keep_on_shrink config is accepted.
TEST_F(CudaPluginArenaTest, Mempool_BytesToKeepOnShrinkConfig) {
  Ort::KeyValuePairs options;
  options.Add("arena.use_cuda_mempool", "1");
  options.Add("arena.cuda_mempool_bytes_to_keep_on_shrink", "65536");

  auto allocator = ort_env->CreateSharedAllocator(
      cuda_device_, OrtDeviceMemoryType_DEFAULT,
      OrtDeviceAllocator,
      options);
  ASSERT_NE(allocator, nullptr);

  auto restore_default = std::unique_ptr<void, std::function<void(void*)>>(
      reinterpret_cast<void*>(1), [&](void*) {
        ort_env->CreateSharedAllocator(
            cuda_device_, OrtDeviceMemoryType_DEFAULT,
            OrtDeviceAllocator, {});
      });

  void* p = allocator.Alloc(4096);
  ASSERT_NE(p, nullptr);
  allocator.Free(p);
}

// Verify mempool all stat keys present.
TEST_F(CudaPluginArenaTest, Mempool_AllStatsKeysPresent) {
  Ort::KeyValuePairs options;
  options.Add("arena.use_cuda_mempool", "1");

  auto allocator = ort_env->CreateSharedAllocator(
      cuda_device_, OrtDeviceMemoryType_DEFAULT,
      OrtDeviceAllocator,
      options);
  ASSERT_NE(allocator, nullptr);

  auto restore_default = std::unique_ptr<void, std::function<void(void*)>>(
      reinterpret_cast<void*>(1), [&](void*) {
        ort_env->CreateSharedAllocator(
            cuda_device_, OrtDeviceMemoryType_DEFAULT,
            OrtDeviceAllocator, {});
      });

  void* p = allocator.Alloc(256);
  ASSERT_NE(p, nullptr);
  allocator.Free(p);

  auto stats = allocator.GetStats();
  EXPECT_FALSE(GetStatValue(stats, "NumAllocs").empty());
  EXPECT_FALSE(GetStatValue(stats, "TotalAllocated").empty());
  EXPECT_FALSE(GetStatValue(stats, "InUse").empty());
  EXPECT_FALSE(GetStatValue(stats, "MaxInUse").empty());
  EXPECT_FALSE(GetStatValue(stats, "MaxAllocSize").empty());
}

// Verify that Shrink on the device arena frees unused regions and updates stats.
TEST_F(CudaPluginArenaTest, DeviceAllocator_ShrinkFreesUnusedRegions) {
  auto device_memory_info = cuda_device_.GetMemoryInfo(OrtDeviceMemoryType_DEFAULT);

  // Create a fresh allocator so stats are clean regardless of test order.
  ort_env->CreateSharedAllocator(
      cuda_device_, OrtDeviceMemoryType_DEFAULT,
      OrtDeviceAllocator, {});
  auto restore = std::unique_ptr<void, std::function<void(void*)>>(
      reinterpret_cast<void*>(1), [&](void*) {
        ort_env->CreateSharedAllocator(
            cuda_device_, OrtDeviceMemoryType_DEFAULT,
            OrtDeviceAllocator, {});
      });

  auto allocator = ort_env->GetSharedAllocator(device_memory_info);
  ASSERT_NE(allocator, nullptr);

  // Allocate and free to create a region.
  constexpr size_t kBytes = 4096;
  void* p = allocator.Alloc(kBytes);
  ASSERT_NE(p, nullptr);
  allocator.Free(p);

  auto stats_before = allocator.GetStats();
  int64_t total_before = GetStatInt(stats_before, "TotalAllocated");
  ASSERT_GT(total_before, 0);

  // Shrink should free the (now entirely free) region.
  allocator.Shrink();

  auto stats_after = allocator.GetStats();
  int64_t total_after = GetStatInt(stats_after, "TotalAllocated");
  EXPECT_LT(total_after, total_before);
  EXPECT_GE(GetStatInt(stats_after, "NumArenaShrinkages"), 1);
}

// Verify that Shrink does not free regions that have live allocations.
TEST_F(CudaPluginArenaTest, DeviceAllocator_ShrinkKeepsLiveRegions) {
  auto device_memory_info = cuda_device_.GetMemoryInfo(OrtDeviceMemoryType_DEFAULT);

  // Fresh allocator for isolation.
  ort_env->CreateSharedAllocator(
      cuda_device_, OrtDeviceMemoryType_DEFAULT,
      OrtDeviceAllocator, {});
  auto restore = std::unique_ptr<void, std::function<void(void*)>>(
      reinterpret_cast<void*>(1), [&](void*) {
        ort_env->CreateSharedAllocator(
            cuda_device_, OrtDeviceMemoryType_DEFAULT,
            OrtDeviceAllocator, {});
      });

  auto allocator = ort_env->GetSharedAllocator(device_memory_info);
  ASSERT_NE(allocator, nullptr);

  constexpr size_t kBytes = 4096;
  void* p = allocator.Alloc(kBytes);
  ASSERT_NE(p, nullptr);
  auto p_guard = std::unique_ptr<void, std::function<void(void*)>>(
      p, [&allocator](void* ptr) { allocator.Free(ptr); });

  auto stats_before = allocator.GetStats();
  int64_t total_before = GetStatInt(stats_before, "TotalAllocated");

  // Shrink while allocation is live — nothing should change.
  allocator.Shrink();

  auto stats_after = allocator.GetStats();
  EXPECT_EQ(GetStatInt(stats_after, "TotalAllocated"), total_before);
}

// Verify that Shrink on the pinned arena works.
TEST_F(CudaPluginArenaTest, PinnedAllocator_ShrinkFreesUnusedRegions) {
  auto pinned_memory_info = cuda_device_.GetMemoryInfo(OrtDeviceMemoryType_HOST_ACCESSIBLE);
  if (!pinned_memory_info) {
    GTEST_SKIP() << "No pinned memory info available for this device.";
  }

  // Fresh allocator for isolation.
  ort_env->CreateSharedAllocator(
      cuda_device_, OrtDeviceMemoryType_HOST_ACCESSIBLE,
      OrtDeviceAllocator, {});
  auto restore = std::unique_ptr<void, std::function<void(void*)>>(
      reinterpret_cast<void*>(1), [&](void*) {
        ort_env->CreateSharedAllocator(
            cuda_device_, OrtDeviceMemoryType_HOST_ACCESSIBLE,
            OrtDeviceAllocator, {});
      });

  auto allocator = ort_env->GetSharedAllocator(pinned_memory_info);
  if (!allocator) {
    GTEST_SKIP() << "No shared pinned allocator available.";
  }

  void* p = allocator.Alloc(1024);
  ASSERT_NE(p, nullptr);
  allocator.Free(p);

  auto stats_before = allocator.GetStats();
  int64_t total_before = GetStatInt(stats_before, "TotalAllocated");
  ASSERT_GT(total_before, 0);

  allocator.Shrink();

  auto stats_after = allocator.GetStats();
  EXPECT_LT(GetStatInt(stats_after, "TotalAllocated"), total_before);
  EXPECT_GE(GetStatInt(stats_after, "NumArenaShrinkages"), 1);
}

// Verify that Shrink on the mempool allocator increments shrinkage counter.
TEST_F(CudaPluginArenaTest, MempoolAllocator_ShrinkTrimsPool) {
  // Create a mempool-based allocator via session config.
  Ort::KeyValuePairs options;
  options.Add("arena.use_cuda_mempool", "1");

  ort_env->CreateSharedAllocator(
      cuda_device_, OrtDeviceMemoryType_DEFAULT,
      OrtDeviceAllocator,
      options);

  auto device_memory_info = cuda_device_.GetMemoryInfo(OrtDeviceMemoryType_DEFAULT);
  auto allocator = ort_env->GetSharedAllocator(device_memory_info);
  ASSERT_NE(allocator, nullptr);

  auto restore_default = std::unique_ptr<void, std::function<void(void*)>>(
      reinterpret_cast<void*>(1), [&](void*) {
        ort_env->CreateSharedAllocator(
            cuda_device_, OrtDeviceMemoryType_DEFAULT,
            OrtDeviceAllocator, {});
      });

  // Allocate and free to make the pool non-empty.
  void* p = allocator.Alloc(1024);
  ASSERT_NE(p, nullptr);
  allocator.Free(p);
  cudaDeviceSynchronize();

  auto stats_before = allocator.GetStats();
  int64_t shrinkages_before = GetStatInt(stats_before, "NumArenaShrinkages");

  allocator.Shrink();

  auto stats_after = allocator.GetStats();
  EXPECT_EQ(GetStatInt(stats_after, "NumArenaShrinkages"), shrinkages_before + 1);
}

#if !defined(ORT_DISABLE_LORA_INPUT_CACHE)
// Verify that LoRA adapter input caching works safely with the CUDA plugin mempool allocator:
// first upload is properly ordered with the stream-independent allocation, repeated runs reuse
// the cached device tensors without re-allocating, and releasing the adapter reclaims memory.
TEST_F(CudaPluginArenaTest, MempoolAllocator_LoraInputCacheUploadReuseAndCleanup) {
  Ort::SessionOptions session_options;
  session_options.SetGraphOptimizationLevel(ORT_DISABLE_ALL);
  session_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1");
  session_options.AddConfigEntry("ep.cuda.arena.use_cuda_mempool", "1");
  std::vector<Ort::ConstEpDevice> devices{cuda_device_};
  session_options.AppendExecutionProvider_V2(*ort_env, devices, {});

  const auto model_path = ORT_TSTR("testdata/lora/two_params_lora_model.onnx");
  Ort::Session session(*ort_env, model_path, session_options);

  auto device_memory_info = cuda_device_.GetMemoryInfo(OrtDeviceMemoryType_DEFAULT);
  Ort::Allocator allocator(session, device_memory_info);

  // Verify the session actually selected the CUDA mempool allocator (no BFC padding:
  // RequestedInUse == InUse for an unaligned small allocation, whereas BFC rounds up to 256B).
  {
    void* probe = allocator.Alloc(16);
    ASSERT_NE(probe, nullptr);
    const auto probe_stats = allocator.GetStats();
    const int64_t in_use = GetStatInt(probe_stats, "InUse");
    const int64_t req_in_use = GetStatInt(probe_stats, "RequestedInUse");
    allocator.Free(probe);
    if (in_use != req_in_use) {
      GTEST_SKIP() << "CUDA mempool allocator not supported on this device/driver (fell back to BFC arena).";
    }
  }

  Ort::AllocatorWithDefaultOptions cpu_allocator;
  constexpr std::array<int64_t, 2> kInputShape{4, 4};
  auto input = Ort::Value::CreateTensor<float>(cpu_allocator, kInputShape.data(), kInputShape.size());
  std::fill_n(input.GetTensorMutableData<float>(), 16, 1.0f);
  constexpr std::array<const char*, 1> kInputNames{"input_x"};
  constexpr std::array<const char*, 1> kOutputNames{"output"};

  // Baseline run without adapter to establish steady-state mempool usage.
  {
    Ort::RunOptions base_opts;
    auto outputs = session.Run(base_opts, kInputNames.data(), &input, 1, kOutputNames.data(), 1);
    ASSERT_EQ(outputs.size(), 1u);
    EXPECT_FLOAT_EQ(outputs[0].GetTensorData<float>()[0], 28.0f);
  }
  const auto baseline_stats = allocator.GetStats();
  const int64_t baseline_in_use = GetStatInt(baseline_stats, "InUse");
  const int64_t allocs_before_first = GetStatInt(baseline_stats, "NumAllocs");

  // Build an adapter buffer in memory.
  constexpr std::array<int64_t, 2> a_shape{4, 1}, b_shape{1, 4};
  constexpr std::array<float, 4> a_values{3, 4, 5, 6};
  constexpr std::array<float, 4> b_values{7, 8, 9, 10};
  adapters::utils::AdapterFormatBuilder builder;
  builder.AddParameter("lora_param_a", adapters::TensorDataType::FLOAT, a_shape,
                       ReinterpretAsSpan<const uint8_t>(gsl::make_span(a_values)));
  builder.AddParameter("lora_param_b", adapters::TensorDataType::FLOAT, b_shape,
                       ReinterpretAsSpan<const uint8_t>(gsl::make_span(b_values)));
  auto adapter_bytes = builder.Finish(1, 1);

  {
    auto adapter = Ort::LoraAdapter::CreateLoraAdapterFromArray(
        adapter_bytes.data(), adapter_bytes.size(), nullptr);
    Ort::RunOptions run_opts;
    run_opts.AddActiveLoraAdapter(adapter);

    // First run: allocates retained device buffers and uploads adapter weights.
    auto out1 = session.Run(run_opts, kInputNames.data(), &input, 1, kOutputNames.data(), 1);
    ASSERT_EQ(out1.size(), 1u);
    EXPECT_FLOAT_EQ(out1[0].GetTensorData<float>()[0], 154.0f);

    const auto stats_after_first = allocator.GetStats();
    const int64_t cached_in_use = GetStatInt(stats_after_first, "InUse");
    const int64_t allocs_after_first = GetStatInt(stats_after_first, "NumAllocs");
    const int64_t first_run_allocs = allocs_after_first - allocs_before_first;
    EXPECT_GT(cached_in_use, baseline_in_use);

    // Second run: reuses cached device tensors (no additional retained bytes).
    auto out2 = session.Run(run_opts, kInputNames.data(), &input, 1, kOutputNames.data(), 1);
    ASSERT_EQ(out2.size(), 1u);
    EXPECT_FLOAT_EQ(out2[0].GetTensorData<float>()[0], 154.0f);

    const auto stats_after_second = allocator.GetStats();
    const int64_t second_run_allocs = GetStatInt(stats_after_second, "NumAllocs") - allocs_after_first;
    EXPECT_EQ(GetStatInt(stats_after_second, "InUse"), cached_in_use);
    // Reusing cached feeds avoids the 2 per-run adapter allocations.
    EXPECT_LE(second_run_allocs, first_run_allocs - 2);
  }

  // Adapter is destroyed; next run prunes expired cache entries and frees mempool memory.
  {
    Ort::RunOptions cleanup_opts;
    auto outputs = session.Run(cleanup_opts, kInputNames.data(), &input, 1, kOutputNames.data(), 1);
    ASSERT_EQ(outputs.size(), 1u);
    EXPECT_FLOAT_EQ(outputs[0].GetTensorData<float>()[0], 28.0f);
  }
  EXPECT_EQ(GetStatInt(allocator.GetStats(), "InUse"), baseline_in_use);
}
#endif  // !defined(ORT_DISABLE_LORA_INPUT_CACHE)

}  // namespace test
}  // namespace onnxruntime

#endif  // defined(ORT_UNIT_TEST_HAS_CUDA_PLUGIN_EP)
