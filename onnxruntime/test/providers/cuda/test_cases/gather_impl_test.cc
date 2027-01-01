// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#ifndef USE_CUDA_MINIMAL

#include <memory>

#include "gtest/gtest.h"
#include "core/providers/cuda/shared_inc/cuda_call.h"
#include "core/providers/cuda/tensor/gather_impl.h"

namespace onnxruntime::cuda::test {
namespace {

struct DeviceDeleter {
  void operator()(void* p) const { cudaFree(p); }
};

std::unique_ptr<void, DeviceDeleter> AllocateDeviceBuffer(size_t bytes) {
  void* buffer = nullptr;
  CUDA_CALL_THROW(cudaMalloc(&buffer, bytes));
  return std::unique_ptr<void, DeviceDeleter>(buffer);
}

TEST(GatherImplTest, WritesTailBeyondFloatPrecision) {
  constexpr int counts[] = {256, 16777216, 16777217, 16785409};
  constexpr size_t max_bytes = static_cast<size_t>(counts[3]) * sizeof(int32_t);
  auto input = AllocateDeviceBuffer(max_bytes);
  auto output = AllocateDeviceBuffer(max_bytes);
  auto indices = AllocateDeviceBuffer(sizeof(int32_t));
  CUDA_CALL_THROW(cudaMemset(input.get(), 0x2a, max_bytes));
  CUDA_CALL_THROW(cudaMemset(indices.get(), 0, sizeof(int32_t)));

  for (int count : counts) {
    SCOPED_TRACE(count);
    const size_t bytes = static_cast<size_t>(count) * sizeof(int32_t);
    CUDA_CALL_THROW(cudaMemset(output.get(), 0, bytes));
    const fast_divmod block_size(count);
    GatherImpl(nullptr, count, 1, block_size, block_size, indices.get(), sizeof(int32_t),
               input.get(), sizeof(int32_t), output.get(), count);
    CUDA_CALL_THROW(cudaGetLastError());
    int32_t tail[2]{};
    CUDA_CALL_THROW(cudaMemcpy(tail, static_cast<int32_t*>(output.get()) + count - 2, sizeof(tail),
                               cudaMemcpyDeviceToHost));
    EXPECT_EQ(tail[0], 0x2a2a2a2a);
    EXPECT_EQ(tail[1], 0x2a2a2a2a);
  }
}

}  // namespace
}  // namespace onnxruntime::cuda::test

#endif
