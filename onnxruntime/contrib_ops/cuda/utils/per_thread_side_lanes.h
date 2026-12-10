// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <cuda_runtime_api.h>

#include <array>
#include <cstddef>
#include <mutex>
#include <thread>

namespace onnxruntime {
namespace contrib {
namespace cuda {

// A side stream with the events that fork work to it from an op's stream and join the work back.
struct CudaSideLane {
  cudaStream_t stream = nullptr;
  cudaEvent_t fork = nullptr;
  cudaEvent_t join = nullptr;
};

// The side lanes of one op, one per thread that runs it. Ops fork part of their work onto a lane only while their
// stream is being captured. A stream that joins a capture stays in it until that capture ends, and the CUDA EP
// captures per thread, so two threads that capture at the same time must not share a lane.
class PerThreadCudaSideLanes {
 public:
  PerThreadCudaSideLanes() = default;
  PerThreadCudaSideLanes(const PerThreadCudaSideLanes&) = delete;
  PerThreadCudaSideLanes& operator=(const PerThreadCudaSideLanes&) = delete;

  ~PerThreadCudaSideLanes() {
    for (size_t i = 0; i < count_; ++i) Destroy(lanes_[i].lane);
  }

  // The calling thread's lane. It is created on the thread's first call while `stream` is not capturing, since streams
  // are created outside capture only. Null before that, after a creation failure and beyond kMaxThreads threads; the
  // caller then keeps the work on its stream.
  const CudaSideLane* Get(cudaStream_t stream) {
    const std::thread::id self = std::this_thread::get_id();
    std::lock_guard<std::mutex> lock(mutex_);
    for (size_t i = 0; i < count_; ++i) {
      if (lanes_[i].thread == self) return &lanes_[i].lane;
    }
    if (failed_ || count_ == kMaxThreads) return nullptr;
    cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &capture_status) != cudaSuccess) {
      static_cast<void>(cudaGetLastError());
      return nullptr;
    }
    if (capture_status != cudaStreamCaptureStatusNone) return nullptr;
    CudaSideLane lane;
    if (cudaStreamCreateWithFlags(&lane.stream, cudaStreamNonBlocking) != cudaSuccess ||
        cudaEventCreateWithFlags(&lane.fork, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&lane.join, cudaEventDisableTiming) != cudaSuccess) {
      static_cast<void>(cudaGetLastError());
      Destroy(lane);
      failed_ = true;
      return nullptr;
    }
    // The array never reallocates, so lanes handed out stay valid while other threads add theirs.
    lanes_[count_] = {self, lane};
    return &lanes_[count_++].lane;
  }

 private:
  static constexpr size_t kMaxThreads = 16;

  struct Entry {
    std::thread::id thread;
    CudaSideLane lane;
  };

  // Errors are ignored: at process exit the CUDA context may already be gone.
  static void Destroy(const CudaSideLane& lane) noexcept {
    if (lane.join != nullptr) static_cast<void>(cudaEventDestroy(lane.join));
    if (lane.fork != nullptr) static_cast<void>(cudaEventDestroy(lane.fork));
    if (lane.stream != nullptr) static_cast<void>(cudaStreamDestroy(lane.stream));
  }

  std::mutex mutex_;
  std::array<Entry, kMaxThreads> lanes_{};
  size_t count_ = 0;
  bool failed_ = false;
};

}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
