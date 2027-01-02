// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#ifndef USE_CUDA_MINIMAL

#include <memory>
#include <type_traits>
#include <vector>

#include "gtest/gtest.h"
#include "core/providers/cuda/shared_inc/cuda_call.h"
#include "core/providers/cuda/tensor/gather_impl.h"

namespace onnxruntime::cuda::test {
namespace {

struct DeviceDeleter {
  void operator()(void* p) const { cudaFree(p); }
};

struct StreamDeleter {
  void operator()(cudaStream_t s) const {
    if (s != nullptr) {
      static_cast<void>(cudaStreamDestroy(s));
    }
  }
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

TEST(GatherImplTest, ZeroElementsIsNoOp) {
  const fast_divmod block_size(1);
  EXPECT_NO_THROW(GatherImpl(nullptr, 1, 1, block_size, block_size, nullptr, sizeof(int32_t), nullptr,
                             sizeof(int32_t), nullptr, 0));
  EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

TEST(GatherImplTest, ChainedDependentGathersOnSameStream) {
  constexpr int kCount = 256;
  const size_t bytes = static_cast<size_t>(kCount) * sizeof(int32_t);
  auto input = AllocateDeviceBuffer(bytes);
  auto mid = AllocateDeviceBuffer(bytes);
  auto output = AllocateDeviceBuffer(bytes);
  auto idx1 = AllocateDeviceBuffer(bytes);
  auto idx2 = AllocateDeviceBuffer(bytes);

  std::vector<int32_t> host_input(kCount);
  std::vector<int32_t> host_idx1(kCount);
  std::vector<int32_t> host_idx2(kCount);
  for (int i = 0; i < kCount; ++i) {
    host_input[i] = i * 3 + 7;
    host_idx1[i] = kCount - 1 - i;
    host_idx2[i] = (i * 5 + 11) % kCount;
  }
  CUDA_CALL_THROW(cudaMemcpy(input.get(), host_input.data(), bytes, cudaMemcpyHostToDevice));
  CUDA_CALL_THROW(cudaMemcpy(idx1.get(), host_idx1.data(), bytes, cudaMemcpyHostToDevice));
  CUDA_CALL_THROW(cudaMemcpy(idx2.get(), host_idx2.data(), bytes, cudaMemcpyHostToDevice));

  cudaStream_t raw_stream = nullptr;
  CUDA_CALL_THROW(cudaStreamCreateWithFlags(&raw_stream, cudaStreamNonBlocking));
  std::unique_ptr<std::remove_pointer_t<cudaStream_t>, StreamDeleter> stream(raw_stream);
  const fast_divmod output_block_size(kCount);
  const fast_divmod block_size(1);

  GatherImpl(stream.get(), kCount, kCount, output_block_size, block_size, idx1.get(), sizeof(int32_t), input.get(),
             sizeof(int32_t), mid.get(), kCount);
  GatherImpl(stream.get(), kCount, kCount, output_block_size, block_size, idx2.get(), sizeof(int32_t), mid.get(),
             sizeof(int32_t), output.get(), kCount);

  std::vector<int32_t> host_output(kCount, 0);
  CUDA_CALL_THROW(cudaMemcpyAsync(host_output.data(), output.get(), bytes, cudaMemcpyDeviceToHost, stream.get()));
  CUDA_CALL_THROW(cudaStreamSynchronize(stream.get()));

  for (int i = 0; i < kCount; ++i) {
    EXPECT_EQ(host_output[i], host_input[host_idx1[host_idx2[i]]]);
  }
}

}  // namespace
}  // namespace onnxruntime::cuda::test

#endif
