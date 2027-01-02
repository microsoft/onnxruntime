// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "core/providers/cuda/cu_inc/common.cuh"
#include "core/providers/cuda/cu_inc/programmatic_launch.cuh"
#include "gather_impl.h"

namespace onnxruntime {
namespace cuda {

__host__ __device__ inline int64_t GetIndexValue(const void* index_data, size_t index_element_size, size_t offset) {
  switch (index_element_size) {
    case sizeof(int32_t):
      return *(reinterpret_cast<const int32_t*>(index_data) + offset);
      break;
    case sizeof(int64_t):
      return *(reinterpret_cast<const int64_t*>(index_data) + offset);
      break;
    default:
      break;
  }
  // What is a sensible thing to do here?
  assert(false);
  return std::numeric_limits<int64_t>::max();
}

template <typename T>
__global__ void _GatherKernel(
    const int64_t input_block_size,
    const int64_t indices_max,
    const fast_divmod output_block_size,
    const fast_divmod block_size,
    const void* indices_data,
    const size_t index_element_size,
    const T* input_data,
    T* output_data,
    const CUDA_LONG N) {
  GridLaunchDependents();
  GridWait();
  CALCULATE_ELEMENTWISE_INDEX_OR_EXIT(id, N);
  int input_block_index, block_offset;
  output_block_size.divmod(id, input_block_index, block_offset);
  int indices_index, offset;
  block_size.divmod(block_offset, indices_index, offset);
  int64_t idx = GetIndexValue(indices_data, index_element_size, indices_index);
  idx = idx < 0 ? idx + indices_max : idx;
  if (idx < 0 || idx >= indices_max) {
    output_data[id] = 0;
    return;
  }

  // Use int64_t to avoid overflow when the input tensor has more than
  // INT32_MAX elements (e.g. a [262144, 8960] embedding table = 2.35B).
  int64_t input_index = static_cast<int64_t>(input_block_index) * input_block_size +
                        idx * block_size.d_ + offset;
  output_data[id] = input_data[input_index];
}

void GatherImpl(
    cudaStream_t stream,
    const int64_t input_block_size,
    const int64_t indices_max,
    const fast_divmod& output_block_size,
    const fast_divmod& block_size,
    const void* indices_data,
    size_t index_element_size,
    const void* input_data,
    size_t element_size,
    void* output_data,
    const size_t N) {
  if (N == 0) {
    return;
  }
  const dim3 blocks_per_grid(static_cast<unsigned int>(CeilDiv(N, GridDim::maxThreadsPerBlock)));
  const dim3 threads_per_block(GridDim::maxThreadsPerBlock);

  switch (element_size) {
#define CASE_ELEMENT_TYPE(type)                                                                                   \
  case sizeof(type): {                                                                                            \
    using CudaType = typename ToCudaType<type>::MappedType;                                                       \
    CUDA_CALL_THROW(LaunchOverlapped<_GatherKernel<CudaType>>(                                                    \
        blocks_per_grid, threads_per_block, stream, input_block_size, indices_max, output_block_size, block_size, \
        indices_data, index_element_size, reinterpret_cast<const CudaType*>(input_data),                          \
        reinterpret_cast<CudaType*>(output_data), static_cast<CUDA_LONG>(N)));                                    \
  } break
    CASE_ELEMENT_TYPE(int8_t);
    CASE_ELEMENT_TYPE(int16_t);
    CASE_ELEMENT_TYPE(int32_t);
    CASE_ELEMENT_TYPE(int64_t);
#undef CASE_ELEMENT_TYPE
    default:
      ORT_THROW("Unsupported element size by the Gather CUDA kernel");
  }
}

}  // namespace cuda
}  // namespace onnxruntime
