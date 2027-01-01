// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#ifdef USE_CUDA

#include <cuda_runtime_api.h>
#include <vector>

#include "gtest/gtest.h"
#include "core/providers/cuda/multi_tensor/common.cuh"

namespace onnxruntime {
namespace test {

TEST(MultiTensorTest, CoincidentChunkAndTensorLimits) {
  constexpr int group_size = 4;
  using Group = cuda::ChunkGroup<group_size>;
  constexpr int num_groups = Group::max_tensor_group_count;
  constexpr int num_chunks = Group::max_block_count;
  // Fill both limits on the same chunk, then start a new batch with one more tensor.
  std::vector<int> sizes(num_groups + 1, 1);
  sizes[num_groups - 1] += num_chunks - num_groups;
  std::vector<std::vector<void*>> pointers(sizes.size(), std::vector<void*>(group_size));
  auto launch_sizes = [&]() {
    std::vector<int> launches;
    cuda::launch_multi_tensor_functor<group_size>(
        nullptr, 1, sizes, pointers,
        [&](cudaStream_t, const Group& group) { launches.push_back(group.chunk_count); });
    return launches;
  };

  EXPECT_EQ(launch_sizes(), (std::vector<int>{num_chunks, 1}));

  // If the last tensor crosses the block limit, its remaining chunk must still run.
  ++sizes[num_groups - 1];
  EXPECT_EQ(launch_sizes(), (std::vector<int>{num_chunks, 1, 1}));
}

}  // namespace test
}  // namespace onnxruntime

#endif  // USE_CUDA
