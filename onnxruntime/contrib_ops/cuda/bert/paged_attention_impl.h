// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once
#include "core/providers/cuda/shared_inc/cuda_utils.h"
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include "contrib_ops/cpu/bert/attention_common.h"
#include "contrib_ops/cpu/bert/attention_parameters.h"
#include "contrib_ops/cuda/bert/attention_data.h"
#include "core/framework/allocator.h"

namespace onnxruntime {
namespace contrib {
namespace cuda {

template <typename T, typename TCACHE>
Status QkvToContext(
    const cudaDeviceProp& device_prop,
    cublasHandle_t& cublas,
    Stream* stream,
    contrib::PagedAttentionParameters& parameters,
    PagedAttentionData<T, TCACHE>& data);

template <typename T, typename TCACHE>
Status PreparePagedAttentionQueryAndCache(
    const cudaDeviceProp& device_prop,
    Stream* stream,
    contrib::PagedAttentionParameters& parameters,
    PagedAttentionData<T, TCACHE>& data,
    T** query,
    T** key,
    T** value,
    int* key_stride,
    int* value_stride);

template <typename T>
Status LaunchUnpackQKVCumulative(const T* packed_qkv, T* unpacked_q, T* unpacked_k, T* unpacked_v, const int num_heads,
                                 const int kv_num_heads, const int head_size, const int token_count, cudaStream_t stream,
                                 const int max_threads_per_block);

Status LaunchGetCumulativeSeqlensKV(int32_t* cumulative_seqlens_kv,
                                    const int32_t* cumulative_seqlens_q,
                                    const int32_t* past_seqlens,
                                    int batch_size,
                                    cudaStream_t stream);

Status GetSanitizeSequenceLengthsWorkspaceSize(int batch_size,
                                               size_t& workspace_bytes,
                                               cudaStream_t stream);

Status LaunchSanitizeSequenceLengths(int32_t* sanitized_cumulative_seqlens_q,
                                     int32_t* sanitized_past_seqlens,
                                     int32_t* sequence_validity,
                                     int32_t* cumulative_seqlens_kv,
                                     const int32_t* cumulative_seqlens_q,
                                     const int32_t* past_seqlens,
                                     void* workspace,
                                     size_t workspace_bytes,
                                     int batch_size,
                                     int max_num_blocks_per_seq,
                                     int block_size,
                                     int token_count,
                                     cudaStream_t stream);

Status LaunchSanitizeBlockTable(const int32_t* block_table, int32_t* sanitized_block_table,
                                size_t element_count, int num_blocks, cudaStream_t stream);
Status LaunchPrepareCudnnBlockTable(const int32_t* block_table, int32_t* cudnn_block_table,
                                    const int32_t* cumulative_seqlens_kv,
                                    int32_t* cudnn_seqlens_kv, int32_t* sequence_validity,
                                    size_t element_count, int batch_size,
                                    int max_num_blocks_per_seq, int block_size,
                                    cudaStream_t stream);
// Device-side tree_parent_ids validation, which a replayed CUDA graph relies on because the host check of eager runs
// is skipped there. LaunchClassifyTreeRows sets tree_row_invalid[b] to 1 for a malformed sequence and 0 otherwise;
// such a sequence stores no K/V (PagedAttentionData::tree_row_invalid) and LaunchMaskInvalidTreeRowOutputs writes
// NaN to its output rows.
Status LaunchClassifyTreeRows(const int32_t* tree_parent_ids, const int32_t* cumulative_seqlens_q,
                              int32_t* tree_row_invalid, int batch_size, int token_count, cudaStream_t stream);
template <typename T>
Status LaunchMaskInvalidTreeRowOutputs(T* output, const int32_t* tree_row_invalid,
                                       const int32_t* cumulative_seqlens_q, int batch_size,
                                       int v_hidden_size, cudaStream_t stream);
// output = T(output * T(sigmoid(gate))) elementwise over `count` elements: the 'output_gate' epilogue of the
// standard (non-relative) path, rounded like a Sigmoid node followed by a Mul node in T.
template <typename T>
Status LaunchSigmoidOutputGate(T* output, const T* gate, int64_t count, int64_t row_size, int64_t gate_stride,
                               cudaStream_t stream);
// Paged decode backend sizing helpers, used by paged_attention.cc to test eligibility (the kernel
// needs more dynamic shared memory than the device provides for very wide heads) and to size the
// split-KV workspaces.
size_t GetPagedDecodeSharedMemoryBytes(const int head_size);
int ComputePagedDecodeSplits(const int token_count, const int num_heads, const int max_kv_len,
                             const int multi_processor_count);

// Shared memory required by the unfused latent (absorbed MLA) kernel. Used by paged_attention.cc to
// reject a latent configuration the device cannot hold instead of failing at launch time.
size_t GetPagedLatentSharedMemoryBytes(const int head_size, const int v_head_size);

enum class RelKvType : int {
  kBf16 = 0,
  kInt8 = 1,
  kFp16 = 2,
};

// Parameters of relative-position PagedAttention. The kernels are specialized for num_heads = 24,
// kv_num_heads = 8, head_dim = 128, d_rel = 16 and rel_extent = 1024; the operator validates that before launch.
struct RelPagedAttentionParams {
  int batch_size{0};
  int num_tokens{0};
  int num_heads{24};
  int kv_num_heads{8};
  int head_dim{128};
  int d_rel{16};
  int rel_extent{1024};
  int kv_row_stride{1024};
  int num_blocks{0};
  int block_size{256};
  int max_blocks_per_seq{0};
  int local_window_size{-1};
  int max_query_len_bound{0};
  int max_kv_len_bound{0};
  float scale{0.08838834764831845f};
  float qk_clip{0.0f};
  float rel_clip{0.0f};
  float v_rms_norm_eps{1e-6f};
  float log_scale_floor{0.0f};
  float log_scale_alpha{0.0f};
  int sm_count{128};
  bool v_rms_norm{false};
  bool sink_per_token{false};
  RelKvType kv_type{RelKvType::kBf16};
};

size_t GetRelPagedAttentionWorkspaceBytes(const RelPagedAttentionParams& p);

Status GetPagedAttentionBf16TcSupport(int device_id, bool& supported);

Status LaunchRelPagedAttentionCuda(
    cudaStream_t stream,
    const void* q_raw,
    const void* k_in,
    const void* v_in,
    const void* r_raw,
    const void* gate_raw,
    const void* sink_raw,
    const float* q_clip_scale,
    const float* r_clip_scale,
    const float* rel_pos_table,
    const int64_t* position_ids,
    void* key_cache,
    void* value_cache,
    const float* k_scale,
    const float* v_scale,
    const int32_t* cu_seqlens,
    const int32_t* past_seqlens,
    const int32_t* sequence_validity,
    const int32_t* block_table,
    const RelPagedAttentionParams& p,
    void* workspace,
    void* attn_out);

}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
