// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <cstdint>

#include <cuda_runtime.h>

#include "contrib_ops/cpu/bert/tree_parent_ids_helper.h"

namespace onnxruntime {
namespace contrib {
namespace cuda {
namespace tree_verify_device {

// Device-side form of the per-sequence tree_parent_ids contract of tree_verify::ValidateTreeParentIdsHost.
// Eager runs validate on the host and return an error. A replayed CUDA graph skips that host check, because each
// speculative step replays the captured graph with a new draft tree, so every consuming kernel classifies its own
// sequence with these helpers before writing anything for it. For a kInvalid sequence the kernel writes NaN to every
// output element of the sequence and leaves its KV cache, recurrent / conv state, and state_update capture entries
// as an eager rejection would: unchanged, with no pending transition consumed.
enum class TreeRowKind : int {
  kLinear = 0,   // no tree_parent_ids, an empty sequence, or a sequence whose entries are all -2
  kTree = 1,     // at most 32 tokens and -1 <= tree_parent_ids[t] < t for every local index t
  kInvalid = 2,  // anything else
};

__device__ __forceinline__ bool TreeParentIsValid(int32_t parent, int64_t t, bool linear) {
  return linear ? parent == tree_verify::kLinearRowSentinel : (parent >= -1 && parent < t);
}

// Classifies the sequence [start, start + seq_len) from a single thread.
__device__ __forceinline__ TreeRowKind TreeRowKindSerial(const int32_t* tree_parent_ids, int64_t start,
                                                         int64_t seq_len) {
  if (tree_parent_ids == nullptr || seq_len <= 0) {
    return TreeRowKind::kLinear;
  }
  const bool linear = tree_parent_ids[start] == tree_verify::kLinearRowSentinel;
  if (!linear && seq_len > tree_verify::kMaxTreeTokensPerSeq) {
    return TreeRowKind::kInvalid;
  }
  for (int64_t t = 0; t < seq_len; ++t) {
    if (!TreeParentIsValid(tree_parent_ids[start + t], t, linear)) {
      return TreeRowKind::kInvalid;
    }
  }
  return linear ? TreeRowKind::kLinear : TreeRowKind::kTree;
}

// Warp-cooperative TreeRowKindSerial. Every lane of a full warp must call it with the same arguments; `lane` is the
// caller's lane index in [0, 32). Returns the same value on every lane.
__device__ __forceinline__ TreeRowKind TreeRowKindWarp(const int32_t* tree_parent_ids, int64_t start,
                                                       int64_t seq_len, int lane) {
  if (tree_parent_ids == nullptr || seq_len <= 0) {
    return TreeRowKind::kLinear;
  }
  const bool linear = tree_parent_ids[start] == tree_verify::kLinearRowSentinel;
  if (!linear && seq_len > tree_verify::kMaxTreeTokensPerSeq) {
    return TreeRowKind::kInvalid;
  }
  bool ok = true;
  for (int64_t t = lane; t < seq_len; t += 32) {
    ok = ok && TreeParentIsValid(tree_parent_ids[start + t], t, linear);
  }
  if (!__all_sync(0xffffffffu, ok)) {
    return TreeRowKind::kInvalid;
  }
  return linear ? TreeRowKind::kLinear : TreeRowKind::kTree;
}

// Block-cooperative TreeRowKindSerial. Every thread of the block must call it with the same arguments, since it
// synchronizes the block. Returns the same value on every thread.
__device__ __forceinline__ TreeRowKind TreeRowKindBlock(const int32_t* tree_parent_ids, int64_t start,
                                                        int64_t seq_len) {
  if (tree_parent_ids == nullptr || seq_len <= 0) {
    return TreeRowKind::kLinear;
  }
  const bool linear = tree_parent_ids[start] == tree_verify::kLinearRowSentinel;
  if (!linear && seq_len > tree_verify::kMaxTreeTokensPerSeq) {
    return TreeRowKind::kInvalid;
  }
  const int64_t tid = threadIdx.x + static_cast<int64_t>(blockDim.x) * (threadIdx.y + blockDim.y * threadIdx.z);
  const int64_t num_threads = static_cast<int64_t>(blockDim.x) * blockDim.y * blockDim.z;
  int bad = 0;
  for (int64_t t = tid; t < seq_len; t += num_threads) {
    bad |= TreeParentIsValid(tree_parent_ids[start + t], t, linear) ? 0 : 1;
  }
  if (__syncthreads_or(bad) != 0) {
    return TreeRowKind::kInvalid;
  }
  return linear ? TreeRowKind::kLinear : TreeRowKind::kTree;
}

// Quiet NaN written to every output element of a kInvalid sequence.
__device__ __forceinline__ float InvalidTreeRowOutput() {
  return __int_as_float(0x7fc00000);
}

}  // namespace tree_verify_device
}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
