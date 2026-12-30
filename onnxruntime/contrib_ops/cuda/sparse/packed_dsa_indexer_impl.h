// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "core/common/status.h"

namespace onnxruntime {
namespace contrib {
namespace cuda {

struct PackedDsaIndexerParams {
  int total_tokens = 0;
  int batch_size = 0;
  int num_heads = 0;
  int head_size = 0;
  int64_t state_capacity = 0;
  int index_topk = 0;
  // Column stride of the score scratch, at least every visible position of a query in this call.
  int score_stride = 0;
  // Queries scored per pass; the score scratch holds query_chunk rows.
  int query_chunk = 0;
  bool fp8_round = false;
  float scale = 1.0f;
  // Tensor-core scoring requires sm_80+; below it every pass uses the scalar kernel.
  int sm_major = 0;
};

// Floats of score scratch and int32 of per-token position scratch the launcher needs.
size_t PackedDsaIndexerScoreFloats(const PackedDsaIndexerParams& params);

template <typename T>
Status LaunchPackedDsaIndexer(cudaStream_t stream, const PackedDsaIndexerParams& params, const T* query,
                              const T* key, const T* head_weights, const int32_t* cumulative_sequence_lengths,
                              const int32_t* past_sequence_lengths, T* key_state, int32_t* state_lengths,
                              int32_t* selected_indices, int32_t* selected_counts, T* query_scratch,
                              int32_t* position_scratch, float* score_scratch);

template <typename T>
Status LaunchFp8BlockRoundTrip(cudaStream_t stream, const T* input, T* output, int64_t num_blocks, int block_size);

template <typename T>
Status LaunchDsaCaptureKeys(cudaStream_t stream, const PackedDsaIndexerParams& p,
                            const int32_t* cumulative_sequence_lengths, const int32_t* past_sequence_lengths,
                            const int32_t* capture_count, const T* key_state, int capacity, T* state_update);

}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
