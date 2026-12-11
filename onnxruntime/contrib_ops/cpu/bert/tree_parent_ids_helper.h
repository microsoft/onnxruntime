// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <cstdint>
#include <vector>

#include "core/common/common.h"
#include "core/common/status.h"

namespace onnxruntime {
namespace contrib {
namespace tree_verify {

constexpr int32_t kLinearRowSentinel = -2;
constexpr int64_t kMaxTreeTokensPerSeq = 32;

// Validates `tree_parent_ids` for `batch` sequences.
// Contract:
//   - If `cu_seqlens` is provided, sequence b spans `[cu_seqlens[b], cu_seqlens[b + 1])`;
//     otherwise each sequence has uniform length `uniform_seq_len`.
//   - For any non-empty sequence b:
//     * If `tree_parent_ids[start] == -2`, sequence b runs in standard linear mode and every entry
//       in `[start, end)` must equal `-2`.
//     * Otherwise sequence b runs in tree verification mode: `seq_len <= 32` and every local index
//       `t in [0, seq_len)` must have `tree_parent_ids[start + t]` in `[-1, t)` (strict topological
//       order: `-1` for a tree root, or a strictly earlier ancestor `0 <= parent < t`).
// When `has_tree_rows` is non-null it receives false only if every validated sequence is in linear
// (-2) mode, so the caller may treat the input as absent; it is true whenever any sequence may be a tree.
inline Status ValidateTreeParentIdsHost(const char* op_name,
                                        const int32_t* tree_parent_ids,
                                        const int32_t* cu_seqlens,
                                        int64_t batch,
                                        int64_t total_tokens,
                                        int64_t uniform_seq_len = 0,
                                        bool* has_tree_rows = nullptr) {
  if (has_tree_rows != nullptr) {
    *has_tree_rows = tree_parent_ids != nullptr && total_tokens != 0;
  }
  if (tree_parent_ids == nullptr || total_tokens == 0) {
    return Status::OK();
  }
  bool any_tree_rows = false;
  for (int64_t b = 0; b < batch; ++b) {
    int64_t start = 0;
    int64_t end = 0;
    if (cu_seqlens != nullptr) {
      start = static_cast<int64_t>(cu_seqlens[b]);
      end = static_cast<int64_t>(cu_seqlens[b + 1]);
      if (start < 0 || end < start || end > total_tokens) {
        // Leave out-of-range cu_seqlens to the operator's sequence sanitizer / validation.
        any_tree_rows = true;
        continue;
      }
    } else {
      start = b * uniform_seq_len;
      end = start + uniform_seq_len;
    }
    const int64_t seq_len = end - start;
    if (seq_len <= 0) {
      continue;
    }
    if (tree_parent_ids[start] == kLinearRowSentinel) {
      for (int64_t t = 1; t < seq_len; ++t) {
        if (tree_parent_ids[start + t] != kLinearRowSentinel) {
          return ORT_MAKE_STATUS(
              ONNXRUNTIME, INVALID_ARGUMENT, op_name,
              ": linear-mode sequence (tree_parent_ids[0] == -2) at batch ", b,
              " must contain -2 for every token; got ", tree_parent_ids[start + t], " at local index ", t);
        }
      }
      continue;
    }
    any_tree_rows = true;
    if (seq_len > kMaxTreeTokensPerSeq) {
      return ORT_MAKE_STATUS(
          ONNXRUNTIME, INVALID_ARGUMENT, op_name,
          ": tree sequence at batch ", b, " has length ", seq_len,
          ", exceeding the maximum supported tree width of ", kMaxTreeTokensPerSeq,
          " (use -2 sentinel entries for longer linear sequences).");
    }
    for (int64_t t = 0; t < seq_len; ++t) {
      const int32_t parent = tree_parent_ids[start + t];
      if (parent < -1 || parent >= t) {
        return ORT_MAKE_STATUS(
            ONNXRUNTIME, INVALID_ARGUMENT, op_name,
            ": tree_parent_ids[", t, "] = ", parent, " at batch ", b,
            " violates topological order; expected -1 (root) or 0 <= parent < ", t,
            " (or -2 for an entire linear sequence).");
      }
    }
  }
  if (has_tree_rows != nullptr) {
    *has_tree_rows = any_tree_rows;
  }
  return Status::OK();
}

}  // namespace tree_verify
}  // namespace contrib
}  // namespace onnxruntime
