// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// This is a provider-world translation unit: it reaches into CUDA EP internals, so it goes through provider_api.h
// instead of the core framework headers.

#include "gtest/gtest.h"

// The minimal CUDA build has no cuBLAS, which CudaStream needs for a stream it doesn't own.
#if !defined(USE_CUDA_MINIMAL)

#include <atomic>
#include <chrono>
#include <memory>
#include <thread>

#include "core/providers/shared_library/provider_api.h"
#include "core/providers/cuda/cuda_graph.h"
#include "core/providers/cuda/cuda_stream_handle.h"

namespace onnxruntime {
namespace test {

// A CudaStream that wraps a stream it doesn't own, as with user_compute_stream and use_ep_level_unified_stream.
class CudaBorrowedStreamTest : public ::testing::Test {
 protected:
  void SetUp() override {
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
      GTEST_SKIP() << "No CUDA device available";
    }

    CUDA_CALL_THROW(cudaSetDevice(0));
    CUDA_CALL_THROW(cudaStreamCreateWithFlags(&cuda_stream_, cudaStreamNonBlocking));
    CUBLAS_CALL_THROW(cublasCreate(&cublas_handle_));
    stream_ = std::make_unique<CudaStream>(cuda_stream_, device_, /*cpu_allocator*/ nullptr,
                                           /*release_cpu_buffer_on_cuda_stream*/ false, /*own_flag*/ false,
                                           /*external_cudnn_handle*/ nullptr, cublas_handle_,
                                           CUDAExecutionProviderInfo{});
  }

  void TearDown() override {
    stream_.reset();
    if (cuda_stream_ != nullptr) {
      static_cast<void>(cudaStreamSynchronize(cuda_stream_));
      static_cast<void>(cudaStreamDestroy(cuda_stream_));
    }
    if (cublas_handle_ != nullptr) {
      static_cast<void>(cublasDestroy(cublas_handle_));
    }
  }

  const OrtDevice device_{OrtDevice::GPU, OrtDevice::MemType::DEFAULT, OrtDevice::VendorIds::NVIDIA, 0};
  cudaStream_t cuda_stream_ = nullptr;
  cublasHandle_t cublas_handle_ = nullptr;
  std::unique_ptr<CudaStream> stream_;
};

TEST_F(CudaBorrowedStreamTest, FlushWaitsForPendingWork) {
  std::atomic<bool> done{false};
  const auto slow_work = [](void* data) {
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    static_cast<std::atomic<bool>*>(data)->store(true);
  };
  ASSERT_EQ(cudaLaunchHostFunc(cuda_stream_, slow_work, &done), cudaSuccess);

  stream_->Flush();
  EXPECT_TRUE(done.load());

  // Don't leave the work running with a pointer to 'done' if Flush didn't wait.
  ASSERT_EQ(cudaStreamSynchronize(cuda_stream_), cudaSuccess);
}

TEST_F(CudaBorrowedStreamTest, FlushDoesNotBreakGraphCapture) {
  ASSERT_EQ(cudaStreamBeginCapture(cuda_stream_, cudaStreamCaptureModeThreadLocal), cudaSuccess);
  EXPECT_NO_THROW(stream_->Flush());

  // Synchronizing the stream would have invalidated the capture.
  cudaGraph_t graph = nullptr;
  EXPECT_EQ(cudaStreamEndCapture(cuda_stream_, &graph), cudaSuccess);
  if (graph != nullptr) {
    EXPECT_EQ(cudaGraphDestroy(graph), cudaSuccess);
  }
}

TEST_F(CudaBorrowedStreamTest, GraphCleanupContinuesAfterDestroyFailure) {
  ASSERT_NE(cudaGraphExecDestroy(nullptr), cudaSuccess);
  static_cast<void>(cudaGetLastError());

  CudaGraphSet graphs;
  graphs.Put(1, nullptr);
  graphs.Put(2, nullptr);
  EXPECT_NO_THROW(graphs.Clear());
  EXPECT_FALSE(graphs.Contains(1));
  EXPECT_FALSE(graphs.Contains(2));

  graphs.Put(3, nullptr);
}

}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(USE_CUDA_MINIMAL)
