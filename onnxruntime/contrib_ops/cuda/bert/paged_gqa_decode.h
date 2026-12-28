// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "core/providers/cuda/cuda_common.h"

namespace onnxruntime {
namespace contrib {
namespace cuda {

// Paged decode / speculative-verify attention (1..32 query tokens per request, causal within the step) for a 16-row
// query group per KV head (GQA group sizes 8 and 16) over an INT8 or packed INT4 cache with head size 128, BF16 query
// and output, as Muse Glimmer decodes. The K scale is already folded into the query (PagedAttention's XQA fold); the
// per-channel V scale and the optional sigmoid output gate are applied when the result is written, with the rounding of
// PagedVScaleOutputGateKernel.
//
// Split-KV: grid (splits, kv heads, query tokens), 4 warps per CTA, each warp a 32-key tile. Tensor-core MMAs multiply
// the query by the keys in BF16 and the probabilities by the values in FP16; both hold every INT8 / INT4 code exactly.
// With more than one split, every CTA writes an unnormalized partial and a second kernel merges the splits and applies
// the epilogue. The split count is a function of static shapes only, so the launch is CUDA-graph replayable while the
// KV length grows.
//
// On SM 9.0, multi-token steps over a long global INT8 cache use a warpgroup-MMA split kernel that shares each converted
// key / value tile between four query tokens (paged_gqa_verify_sm90.cu), with the same partials and merge.
//
// query, key_cache and value_cache are read with 16-byte loads (PagedGqaDecodeAligned).
struct PagedGqaDecodeParams {
  const __nv_bfloat16* query = nullptr;  // [tokens, num_heads, 128], K scale folded
  // [num_blocks, block_size, kv_heads, 128] INT8, or with int4 [.., 64] bytes holding channels 2c (low nibble) and
  // 2c + 1 (high nibble) as codes q + 8, PagedAttention's packed INT4 layout.
  const void* key_cache = nullptr;
  const void* value_cache = nullptr;
  bool int4 = false;
  const int* block_table = nullptr;           // [batch, max_blocks_per_seq]
  const int* past_seqlens = nullptr;          // [batch] cache length before this step's token
  const int* cumulative_seqlens_q = nullptr;  // [batch + 1]
  const float* qk_scale_mult = nullptr;       // optional device scalar multiplied into `scale` (the K-scale normalizer)
  float scale = 1.0f;
  int batch = 0;
  int tokens = 0;  // query tokens of the step: the sum of the requests' query lengths
  int num_heads = 0;
  int kv_heads = 0;
  int block_size = 0;
  int max_blocks_per_seq = 0;
  int num_blocks = 0;
  int local_window = 0;  // <= 0: global attention
  int num_splits = 1;
  float* partial_o = nullptr;           // [tokens, kv_heads, splits, 16, 128]
  float* partial_ml = nullptr;          // [tokens, kv_heads, splits, 16, 2] (log2-domain max, sum)
  __nv_bfloat16* output = nullptr;      // [tokens, num_heads, 128]
  const float* v_scale = nullptr;       // per-channel [kv_heads * 128], or null for none
  const __nv_bfloat16* gate = nullptr;  // sigmoid output gate rows, or null
  int gate_stride = 0;                  // elements between consecutive tokens' gate rows
  // The sequence metadata (cumulative_seqlens_q, past_seqlens) were written behind a kernel that waits for its
  // predecessor before it lets its dependents launch (the fused QK prologue), so the split kernel may read them
  // before its own PDL wait.
  bool metadata_ready = false;
  // Optional speculative tree ([tokens], PagedAttention's tree_parent_ids): a tree sequence's token sees the cache before
  // the step and its own ancestors in the step, and its sliding window is measured from position past + depth.
  // Sequences whose first entry is -2 stay linear (causal).
  const int32_t* tree_parent_ids = nullptr;
  bool wgmma = false;    // PagedGqaDecodePlan::wgmma
  bool prefill = false;  // PagedGqaDecodePlan::prefill
  // Optional second form of the output: `encoding_terms` NVFP4 values per element in units of the constant *encoding_scale,
  // see math/nvfp4_terms.h. Written by the merge of the splits, see PagedGqaDecodeCanEncode.
  int encoding_terms = 0;
  const float* encoding_scale = nullptr;
  uint8_t* encoded_output = nullptr;
};

// Query tokens per block and keys per tile of the SM 9.0 verify kernel (paged_gqa_verify_sm90.cu).
constexpr int kPagedGqaVerifyBlockTokens = 4;
constexpr int kPagedGqaVerifyTileKeys = 128;

struct PagedGqaDecodePlan {
  int num_splits = 1;
  bool wgmma = false;    // the SM 9.0 warpgroup-MMA verify kernel instead of the mma.sync kernel
  bool prefill = false;  // the INT8 prompt kernel (paged_gqa_prefill.cu), without splits
};

inline bool PagedGqaDecodeAligned(const void* p) { return reinterpret_cast<uintptr_t>(p) % 16 == 0; }

// Whether the build has the SM 9.0 warpgroup-MMA kernel.
bool PagedGqaWgmmaBuilt();

bool PagedGqaDecodeSupported(int num_heads, int kv_heads, int head_size, int block_size);

// Kernel and split count for the static shapes of a launch: max_kv_len is the block-table capacity (max_blocks_per_seq *
// block_size) and local_window bounds it for sliding-window layers. wgmma_min_kv_len: global INT8 verify steps (group 16)
// with at least this capacity use the warpgroup-MMA kernel on SM 9.0; < 0 disables it.
PagedGqaDecodePlan PlanPagedGqaDecode(int tokens, int num_heads, int kv_heads, int block_size, int max_kv_len,
                                      int local_window, bool int4, int device_sm, int sm_count, int wgmma_min_kv_len);

// Whether the plan's launch can write encoded_output on this device.
bool PagedGqaDecodeCanEncode(const PagedGqaDecodePlan& plan, int tokens, int num_heads, int terms, int device_sm);

size_t PagedGqaDecodePartialOutBytes(int tokens, int kv_heads, int splits);
size_t PagedGqaDecodePartialMlBytes(int tokens, int kv_heads, int splits);

Status LaunchPagedGqaDecode(const PagedGqaDecodeParams& params, cudaStream_t stream);

// Prompts: causal attention of many consecutive tokens of one sequence over an INT8 cache, with INT8 queries and 8-bit
// probabilities on the integer tensor cores. The result differs from the kernels above within that precision.
bool PagedGqaPrefillSupported(int batch, int tokens, int num_heads, int kv_heads, int head_size, int block_size,
                              int device_sm);
Status LaunchPagedGqaPrefill(const PagedGqaDecodeParams& params, cudaStream_t stream);

// The split pass of the wgmma plan; LaunchPagedGqaDecode calls it and merges the splits.
Status LaunchPagedGqaVerifySm90(const PagedGqaDecodeParams& params, cudaStream_t stream);

}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
