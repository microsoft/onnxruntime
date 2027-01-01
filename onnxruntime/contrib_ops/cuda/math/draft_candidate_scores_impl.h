// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <cuda_runtime_api.h>

#include <cstdint>

#include "core/common/status.h"

namespace onnxruntime {
namespace contrib {
namespace cuda {
namespace draft_scores {

constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr int kMaxTopK = 32;
constexpr int kRankTile = 16;  // of a tensor-core product
constexpr int kMaxRank = 1024;
constexpr int kSlice = 4096;  // logits per block of the first kernel
constexpr int kMaxSlices = 256;

template <typename T>
struct Args {
  const T* logits;           // [rows, vocab]
  const T* hidden;           // [rows, rank]
  const int64_t* input_ids;  // [batch, block_length]
  const T* predecessors;     // [ids, rank]
  const T* successors;       // [ids, rank]
  const float* unary_scale;  // [drafts]
  const float* pair_scale;   // [drafts]
  const int64_t* token_ids;  // [vocab] or null
  int32_t* candidate_ids;    // [rows, top_k]
  float* scores;             // [rows, top_k, top_k]
  uint32_t* partial;         // scratch, [rows, slices, top_k]
  int64_t vocab;
  int64_t ids;  // rows of the codebooks
  int batch;
  int drafts;
  int block_length;
  int rank;
  int top_k;
  int slices;  // of a row of logits
};

// The products need tensor cores for T, which sm_80 and later have.
bool IsSupported();

template <typename T>
Status Launch(cudaStream_t stream, const Args<T>& args);

}  // namespace draft_scores
}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
