// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>

#include "core/providers/cuda/cuda_common.h"

namespace onnxruntime {
namespace contrib {
namespace cuda {

// Causal attention of one sequence's short step (the committed tokens and the block of a block drafter, or a few
// speculative tokens) over a paged BF16 cache that a sliding window, or its capacity, bounds to at most 8K keys. Head
// size 128, grouped query attention.
//
// FlashAttention's split-KV kernel gives every head its own blocks, with a tile of 64 query rows that such a step
// leaves mostly empty, so the heads of a group load the same keys and values again and most products are padding. Here
// a block takes 32 query rows, tokens x heads of one KV head, and one tile of 128 keys. A second kernel merges the
// tiles.
struct PagedBlockAttentionParams {
  const __nv_bfloat16* query = nullptr;      // [tokens, num_heads, 128]
  const __nv_bfloat16* key_cache = nullptr;  // [num_blocks, block_size, kv_heads, 128]
  const __nv_bfloat16* value_cache = nullptr;
  const int* block_table = nullptr;           // [max_blocks_per_seq]
  const int* past_seqlens = nullptr;          // [1] cache length before the step
  const int* cumulative_seqlens_q = nullptr;  // [2] rows from the sum on do not belong to the sequence and become zero
  float scale = 1.0f;
  int tokens = 0;
  int num_heads = 0;
  int kv_heads = 0;
  int block_size = 0;
  int max_blocks_per_seq = 0;
  int num_blocks = 0;
  int local_window = 0;             // <= 0: global attention
  int num_splits = 0;               // PagedBlockAttentionSplits
  float* partial_o = nullptr;       // [row blocks, kv_heads, splits, 32, 128] unnormalized sums
  float2* partial_ml = nullptr;     // [row blocks, kv_heads, splits, 32] maximum (log2 domain) and sum
  __nv_bfloat16* output = nullptr;  // [tokens, num_heads, 128]
  // The sequence lengths and the rows of earlier steps are complete when the first kernel starts: its predecessor waits
  // for the kernels before it and only then lets its dependents launch, as the QK prologue does.
  bool metadata_ready = false;
};

// Key tiles that a step can touch, for the static shapes of a launch; 0 if the kernel does not support them.
// max_kv_len is the capacity of the block table.
int PagedBlockAttentionSplits(int num_heads, int kv_heads, int head_size, int block_size, int max_kv_len,
                              int local_window);

size_t PagedBlockAttentionPartialOutBytes(int tokens, int num_heads, int kv_heads, int splits);
size_t PagedBlockAttentionPartialMlBytes(int tokens, int num_heads, int kv_heads, int splits);

Status LaunchPagedBlockAttention(const PagedBlockAttentionParams& params, cudaStream_t stream);

}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
