// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "contrib_ops/cuda/llm/kernels/quantization.cuh"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "core/providers/cuda/cuda_common.h"

namespace onnxruntime::test {
namespace {

using namespace onnxruntime::llm::kernels;

constexpr int kThreadsPerBlock = 256;  // as in the kernels that quantize the activations of the MoE runner

// The steps of a row in the kernels that quantize activations to NVFP4 and MXFP8, reduced to the part in which lanes
// exchange data. It needs none of the FP4 instructions, so it runs on every device.
template <int LanesPerSf>
__global__ void SfBlockMaxKernel(const half2* local_max, half2* block_max, uint32_t* named_lanes, int elems_in_row) {
  for (int elem = threadIdx.x; elem < elems_in_row; elem += blockDim.x) {
    named_lanes[elem] = sf_lane_mask<LanesPerSf>();
    block_max[elem] = sf_block_max<LanesPerSf>(local_max[elem]);
  }
}

template <typename T>
auto AllocateDevice(size_t count) {
  T* data = nullptr;
  CUDA_CALL_THROW(cudaMalloc(&data, count * sizeof(T)));
  return std::unique_ptr<T, decltype(&cudaFree)>(data, cudaFree);
}

template <int VecSize>
void CheckLanesOfBlocks() {
  constexpr int kLanesPerSf = VecSize / CVT_FP4_ELTS_PER_THREAD;
  // A warp converts 256 values per step. All rows but those of 512 values end with a step for a part of a warp: its
  // first 8, 24, 8 and 8 lanes.
  for (const int hidden_size : {64, 192, 320, 512, 33 * 64}) {
    SCOPED_TRACE("hidden size " + std::to_string(hidden_size));
    const int elems = hidden_size / CVT_FP4_ELTS_PER_THREAD;
    std::vector<half2> local_max(elems);
    for (int elem = 0; elem < elems; ++elem) {
      local_max[elem] = __floats2half2_rn(static_cast<float>(elem * 7 % 61), static_cast<float>(elem * 11 % 53));
    }
    auto d_local_max = AllocateDevice<half2>(elems);
    auto d_block_max = AllocateDevice<half2>(elems);
    auto d_named_lanes = AllocateDevice<uint32_t>(elems);
    CUDA_CALL_THROW(cudaMemcpy(d_local_max.get(), local_max.data(), elems * sizeof(half2), cudaMemcpyHostToDevice));
    SfBlockMaxKernel<kLanesPerSf><<<1, kThreadsPerBlock, 0, static_cast<cudaStream_t>(nullptr)>>>(
        d_local_max.get(), d_block_max.get(), d_named_lanes.get(), elems);
    CUDA_CALL_THROW(cudaGetLastError());
    std::vector<half2> block_max(elems);
    std::vector<uint32_t> named_lanes(elems);
    CUDA_CALL_THROW(cudaMemcpy(block_max.data(), d_block_max.get(), elems * sizeof(half2), cudaMemcpyDeviceToHost));
    CUDA_CALL_THROW(
        cudaMemcpy(named_lanes.data(), d_named_lanes.get(), elems * sizeof(uint32_t), cudaMemcpyDeviceToHost));

    for (int elem = 0; elem < elems; ++elem) {
      const int lanes_in_step = std::min(elems - elem / 32 * 32, 32);
      const uint32_t lanes_taking_part = static_cast<uint32_t>((uint64_t{1} << lanes_in_step) - 1);
      ASSERT_EQ(named_lanes[elem] & ~lanes_taking_part, 0u)
          << "the shuffle of lane " << elem % 32 << " names lanes that are not in the step";

      const int block = elem / kLanesPerSf * kLanesPerSf;
      half2 expected = local_max[block];
      for (int i = block + 1; i < block + kLanesPerSf; ++i) {
        expected = __floats2half2_rn(std::max(__half2float(expected.x), __half2float(local_max[i].x)),
                                     std::max(__half2float(expected.y), __half2float(local_max[i].y)));
      }
      ASSERT_EQ(__half2float(block_max[elem].x), __half2float(expected.x)) << "element " << elem;
      ASSERT_EQ(__half2float(block_max[elem].y), __half2float(expected.y)) << "element " << elem;
    }
  }
}

}  // namespace

TEST(Fp4QuantizationLanesTest, ShufflesOfNvfp4BlocksStayWithinTheStep) { CheckLanesOfBlocks<16>(); }

TEST(Fp4QuantizationLanesTest, ShufflesOfMxfp8BlocksStayWithinTheStep) { CheckLanesOfBlocks<32>(); }

}  // namespace onnxruntime::test
