// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <cstdint>
#include <vector>

#include <cuda_runtime.h>

#include "contrib_ops/cpu/bert/tree_parent_ids_helper.h"
#include "core/providers/cuda/cuda_common.h"

namespace onnxruntime {
namespace contrib {
namespace cuda {

// Validates device-resident `tree_parent_ids` on the host before writing any KV cache or recurrent/conv state
// when not capturing a CUDA graph, so an eager run with a malformed tree returns an error.
// See tree_verify::ValidateTreeParentIdsHost for the exact contract.
// `has_tree_rows` stays true during graph capture because the values cannot be inspected then.
// A captured graph replays without this check, since a captured decoder step is replayed with a new draft tree on
// every step. The consuming kernels therefore validate each sequence on device with the same contract
// (tree_parent_ids_device.cuh): a malformed sequence gets NaN in every output element, and the kernels write nothing
// to its KV cache, recurrent/conv state or state_update capture entries (a separate present/final state output
// receives a copy of the past/initial state; pending transitions are not applied). Every ancestor walk is also
// bounded, so even a malformed tree never reads or writes outside the sequence's tokens, cache, or state.
//
// Validate each eager use: the execution planner can recycle a buffer for another graph value within one Run.
inline Status ValidateTreeParentIdsCuda(cudaStream_t stream,
                                        const char* op_name,
                                        const int32_t* d_tree_parent_ids,
                                        const int32_t* d_cu_seqlens,
                                        int64_t batch,
                                        int64_t total_tokens,
                                        int64_t uniform_seq_len = 0,
                                        bool* has_tree_rows = nullptr) {
  if (has_tree_rows != nullptr) {
    *has_tree_rows = d_tree_parent_ids != nullptr && total_tokens > 0;
  }
  if (d_tree_parent_ids == nullptr || total_tokens <= 0) {
    return Status::OK();
  }
  cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
  CUDA_RETURN_IF_ERROR(cudaStreamIsCapturing(stream, &cap_status));
  if (cap_status != cudaStreamCaptureStatusNone) {
    return Status::OK();
  }
  std::vector<int32_t> h_parents(static_cast<size_t>(total_tokens));
  CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(
      h_parents.data(), d_tree_parent_ids,
      static_cast<size_t>(total_tokens) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
  std::vector<int32_t> h_cu;
  if (d_cu_seqlens != nullptr) {
    h_cu.resize(static_cast<size_t>(batch + 1));
    CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(
        h_cu.data(), d_cu_seqlens,
        static_cast<size_t>(batch + 1) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
  }
  CUDA_RETURN_IF_ERROR(cudaStreamSynchronize(stream));
  return tree_verify::ValidateTreeParentIdsHost(
      op_name, h_parents.data(), h_cu.empty() ? nullptr : h_cu.data(), batch, total_tokens, uniform_seq_len,
      has_tree_rows);
}

}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
