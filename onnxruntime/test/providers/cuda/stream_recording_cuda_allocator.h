// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// Recording CUDA device allocator for session tests that require every per-run device allocation to be
// tagged with the run's stream. Register it as the environment's shared CUDA allocator and set
// session.use_env_allocators. test_cases/stream_recording_allocator.h is the counterpart for tests
// that call CUDA EP internals directly.

#pragma once

#include <string>
#include <vector>

#include <cuda_runtime_api.h>

#include "core/framework/allocator.h"
#include "core/framework/stream_handles.h"

namespace onnxruntime {
namespace test {

// A device allocator over raw cudaMalloc/cudaFree that records which entry point each allocation
// came in on. There is no arena underneath: every request is a distinct call, so the counts are
// exactly the number of buffers allocated since the last Reset().
class StreamRecordingCudaAllocator : public IAllocator {
 public:
  explicit StreamRecordingCudaAllocator(const OrtDevice& device)
      : IAllocator(OrtMemoryInfo(CUDA, OrtDeviceAllocator, device, OrtMemTypeDefault)) {}

  bool IsStreamAware() const override { return true; }

  void* Alloc(size_t size) override {
    ++untagged_allocs;
    untagged_sizes.push_back(size);
    return CudaAlloc(size);
  }

  void* AllocOnStream(size_t size, Stream* stream) override {
    ++stream_allocs;
    streams.push_back(stream);
    return CudaAlloc(size);
  }

  // Counted apart from Alloc(): Reserve() deliberately bypasses the arena (GetTransientScratchBuffer).
  void* Reserve(size_t size) override {
    ++reserve_allocs;
    return CudaAlloc(size);
  }

  void Free(void* p) override {
    if (p != nullptr) {
      cudaSetDevice(Info().device.Id());
      cudaFree(p);
    }
  }

  // Session initialization allocates through this allocator too; call this right before Run().
  void Reset() {
    untagged_allocs = 0;
    stream_allocs = 0;
    reserve_allocs = 0;
    untagged_sizes.clear();
    streams.clear();
  }

  // Renders the untagged allocation sizes so a failure names what was missed rather than just
  // reporting a count.
  std::string UntaggedSummary() const {
    std::string out = "untagged device allocations, sizes in bytes:";
    for (size_t size : untagged_sizes) {
      out += " " + std::to_string(size);
    }
    return out;
  }

  int untagged_allocs = 0;
  int stream_allocs = 0;
  int reserve_allocs = 0;
  std::vector<size_t> untagged_sizes;
  std::vector<Stream*> streams;

 private:
  // ORT calls in on several threads and the current device is per thread, so select it every time,
  // as CUDAAllocator does.
  void* CudaAlloc(size_t size) {
    if (size == 0) {
      return nullptr;
    }
    void* p = nullptr;
    if (cudaSetDevice(Info().device.Id()) != cudaSuccess || cudaMalloc(&p, size) != cudaSuccess) {
      return nullptr;
    }
    return p;
  }
};

}  // namespace test
}  // namespace onnxruntime
