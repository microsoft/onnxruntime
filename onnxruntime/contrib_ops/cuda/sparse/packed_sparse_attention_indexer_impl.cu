// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
//
// Correctness-first implementation of com.microsoft.PackedSparseAttentionIndexer. It shares its
// block reductions, deterministic argmax/selection helpers, RoPE math and causal-threshold formula
// with com.microsoft.SparseAttentionIndexer via sparse_attention_indexer_device_math.cuh, and
// reuses the CSA window-plan arithmetic directly on the device from
// sparse_attention_indexer_common.h (its helpers are SAI_HOST_DEVICE). What is packed-specific:
// token-major (not batch-major) layout, cumulative_sequence_lengths / past_sequence_lengths driven
// per-request bookkeeping, fully in-place fixed-capacity state update (no growing/concatenating
// state), and plain causal visibility derived from packed metadata (no dense mask).
//
// Device-side safety: every per-request quantity (past_sequence_lengths, past_state_lengths,
// cumulative offsets) is read directly from device memory inside the kernels below -- there is no
// host readback or stream synchronization. Values are always clamped into the fixed-capacity range
// before use, so malformed metadata can make the result semantically wrong but can never cause an
// out-of-bounds access or an overlapping write. State-capacity overflow is *rejected*, not
// silently truncated: if a request's new blocks/windows would not all fit in state_capacity this
// call, the update kernel applies none of them (present_state_lengths / present_key_state /
// present_kv_buffer / present_gate_buffer for that request are left exactly as their past_*
// counterparts) and records the rejection in a small overflow_flags workspace; the select kernels
// then force that request's selected_indices/selected_counts to the deterministic safe empty
// result (-1 / 0) for this call instead of selecting against a partially updated state. See
// QsaUpdateStateKernel / CsaUpdateStateKernel / QsaSelectKernel / CsaSelectKernel.
//
// See docs/contrib_ops/cuda/packed_sparse_attention_indexer.md for the full operator contract.

#include "contrib_ops/cuda/sparse/packed_sparse_attention_indexer_impl.h"
#include "contrib_ops/cuda/sparse/qsa_topk.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <type_traits>

#include "contrib_ops/cpu/sparse/packed_sparse_attention_indexer_common.h"
#include "contrib_ops/cuda/bert/tree_parent_ids_device.cuh"
#include "contrib_ops/cuda/sparse/sparse_attention_indexer_device_math.cuh"
#include "core/platform/env_var_utils.h"
#include "core/providers/cuda/cu_inc/cub.cuh"
#include "core/providers/cuda/cu_inc/cuda_type_helper.cuh"
#include "core/providers/cuda/cu_inc/topk_warp_sort.cuh"
#include "core/providers/cuda/cu_inc/pdl.cuh"
#include "core/providers/cuda/cu_inc/programmatic_launch.cuh"
#include "core/providers/cuda/cuda_per_device_flag.h"

namespace onnxruntime {
namespace contrib {
namespace cuda {

namespace psai = onnxruntime::contrib::packed_sparse_attention_indexer;
namespace topk = onnxruntime::cuda::topk;

// What the path of a tree row adds to the selection at the last committed position (QsaTreePathBlocksKernel): the blocks
// that the path closes compete with the committed ones for the top-k, and the rest of the path is the trailing block.
struct alignas(16) QsaTreeRow {
  static constexpr int kMaxRows = static_cast<int>(tree_verify::kMaxTreeTokensPerSeq);
  static constexpr int kRatio = 4;  // the compress_ratio of the calls that use it
  static constexpr int kMaxLength = kRatio - 1 + kMaxRows;
  static constexpr int kMaxBlocks = kMaxLength / kRatio;

  int kind;    // tree_verify_device::TreeRowKind of the request
  int blocks;  // blocks that the path closes; their indices follow those of the committed blocks
  int length;  // positions behind the committed blocks: the committed trailing buffer and the path
  int unused;
  uint64_t keys[kMaxBlocks];       // stable sort keys of the blocks in decreasing order
  int32_t cache_rows[kMaxLength];  // the cache row of each position
};

namespace {

// The block reductions below halve the active thread count, so this must stay a power of two.
constexpr int kThreads = 128;
constexpr int kWarpSize = 32;
constexpr int kBoundedTopKMax = 512;
static_assert(kBoundedTopKMax == qsa_topk::kTopK);
constexpr int kBoundedTopKItemsPerThread = kBoundedTopKMax / kThreads;
constexpr int kDistributedTopKMaxRows = 64;
constexpr int kDistributedTopKMinBlocks = 2048;
constexpr int kHierarchicalTileBlocks = 8;
constexpr int kHierarchicalTopKTileBlocks = 32;
constexpr int kHierarchicalScoreThreads = 1024;
constexpr int kHierarchicalTileScoreThreads = 512;
constexpr int kHierarchicalScoreMaxBlocksPerRow = 128;
constexpr int kHierarchicalMergeThreads = 256;
constexpr int kQwenHeadSize = 128;
constexpr int kQwenCompressRatio = 4;
constexpr int kQwenNumHeads = 4;
static_assert(QsaTreeRow::kRatio == kQwenCompressRatio);
// The blocks are divided among this many CTAs of the tensor-core scorer. A group of 1024 rows then has 1344 CTAs, which
// are full waves on GPUs with 170 and with 48 SMs.
constexpr int kPromptBlockShares = 21;

template <typename Kernel>
Status ConfigureDynamicSharedMemory(Kernel kernel, size_t bytes, const char* kernel_name) {
  int device = 0;
  int max_bytes = 0;
  CUDA_RETURN_IF_ERROR(cudaGetDevice(&device));
  CUDA_RETURN_IF_ERROR(cudaDeviceGetAttribute(&max_bytes, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
  ORT_RETURN_IF_ERROR(psai::ValidateDynamicSharedMemory(bytes, static_cast<size_t>(max_bytes), kernel_name));
  return CUDA_CALL(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, max_bytes));
}

// The tree kernels also use static shared memory, so a request beyond the default limit opts in to exactly the dynamic
// bytes it needs (8 rows with 4 heads of 128 and 512 blocks need about 15 KiB).
template <typename Kernel>
Status ConfigureTreeSharedMemory(Kernel kernel, size_t bytes, const char* kernel_name) {
  if (bytes <= 40 * 1024) return Status::OK();
  int device = 0;
  int max_bytes = 0;
  cudaFuncAttributes attributes{};
  CUDA_RETURN_IF_ERROR(cudaGetDevice(&device));
  CUDA_RETURN_IF_ERROR(cudaDeviceGetAttribute(&max_bytes, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
  CUDA_RETURN_IF_ERROR(cudaFuncGetAttributes(&attributes, kernel));
  ORT_RETURN_IF_ERROR(psai::ValidateDynamicSharedMemory(
      bytes, static_cast<size_t>(max_bytes) - std::min(static_cast<size_t>(max_bytes), attributes.sharedSizeBytes),
      kernel_name));
  return CUDA_CALL(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(bytes)));
}

bool UseHierarchicalQsaTopK(const PackedSparseAttentionIndexerParams& params) {
  return params.total_tokens > 0 && params.total_tokens <= kDistributedTopKMaxRows &&
         params.state_capacity >= kDistributedTopKMinBlocks &&
         params.head_size == kQwenHeadSize && params.compress_ratio == kQwenCompressRatio &&
         params.num_heads == kQwenNumHeads && params.block_topk > kSaiFastTopKMax &&
         params.block_topk <= kBoundedTopKMax;
}

bool UseRaggedQsaPrefill(const PackedSparseAttentionIndexerParams& params) {
  return params.total_tokens > kDistributedTopKMaxRows &&
         params.head_size == kQwenHeadSize && params.compress_ratio == kQwenCompressRatio &&
         params.num_heads == kQwenNumHeads;
}

int GetHierarchicalTileCount(const PackedSparseAttentionIndexerParams& params) {
  return (params.state_capacity + kHierarchicalTopKTileBlocks - 1) / kHierarchicalTopKTileBlocks;
}

// The decode selection keeps the 512 best scoring blocks. ORT_PACKED_SPARSE_INDEXER_COMPACT_TOPK=0 merges the lists of
// all tiles instead of reducing every 2048-key chunk first, and ORT_QSA_COMPACT_RADIX=0 reduces the chunks with the CUB
// merge sort instead of a radix select.
bool UseCompactQsaTopK() {
  static const int compact_topk =
      ParseEnvironmentVariableWithDefault<int>("ORT_PACKED_SPARSE_INDEXER_COMPACT_TOPK", 1);
  ORT_ENFORCE(compact_topk == 0 || compact_topk == 1, "ORT_PACKED_SPARSE_INDEXER_COMPACT_TOPK must be 0 or 1.");
  return compact_topk != 0;
}
bool UseRadixQsaTopK() {
  static const bool radix_compact = ParseEnvironmentVariableWithDefault<int>("ORT_QSA_COMPACT_RADIX", 1) != 0;
  return UseCompactQsaTopK() && radix_compact;
}
int GetHierarchicalChunkCount(const PackedSparseAttentionIndexerParams& params) {
  return (GetHierarchicalTileCount(params) * kHierarchicalTopKTileBlocks + qsa_topk::kChunkSize - 1) /
         qsa_topk::kChunkSize;
}

template <typename T>
struct alignas(sizeof(T) * 4) QsaVector4 {
  T values[4];
};

template <typename T>
__device__ __forceinline__ float4 LoadQsaVector4(const T* source) {
  const QsaVector4<T> packed = *reinterpret_cast<const QsaVector4<T>*>(source);
  return make_float4(to_float<T>(packed.values[0]), to_float<T>(packed.values[1]),
                     to_float<T>(packed.values[2]), to_float<T>(packed.values[3]));
}

// Tokens whose selection the call produces (see PackedSparseAttentionIndexerParams::active_rows).
__device__ __forceinline__ int QsaActiveTokens(const PackedSparseAttentionIndexerParams& params) {
  if (params.active_rows == nullptr) return params.total_tokens;
  const int64_t active = *params.active_rows;
  return active > 0 && active < params.total_tokens ? static_cast<int>(active) : params.total_tokens;
}

// Whether a request of a tree call is a tree. The capture rows of the key-state update then hold raw keys only (the rows that
// close a block in row order do not close the blocks of a path).
__device__ __forceinline__ bool QsaIsTreeRequest(int request_start, const PackedSparseAttentionIndexerParams& params) {
  return params.tree_parent_ids != nullptr && request_start >= 0 && request_start < params.total_tokens &&
         params.tree_parent_ids[request_start] != tree_verify::kLinearRowSentinel;
}

// Largest b such that cumulative_sequence_lengths[b] <= token, assuming the array is nondecreasing.
// If the data itself is malformed this may attribute a token to the wrong request, but the result
// is always an index in [0, batch_size), so it can never cause an out-of-bounds access.
__device__ __forceinline__ int PackedBatchOfToken(const int32_t* cumulative_sequence_lengths, int batch_size,
                                                  int token) {
  int lo = 0;
  int hi = batch_size - 1;
  while (lo < hi) {
    const int mid = lo + (hi - lo + 1) / 2;
    if (cumulative_sequence_lengths[mid] <= token) {
      lo = mid;
    } else {
      hi = mid - 1;
    }
  }
  return lo;
}

template <typename T>
__global__ void ElementwiseCopyKernel(const T* src, T* dst, int64_t count) {
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    dst[i] = src[i];
  }
}

// ---------------------------------------------------------------------------------------------
// policy_mode = "qsa"
// ---------------------------------------------------------------------------------------------

template <typename T, typename TState>
__global__ void QsaUpdateStateBlocksKernel(const T* key, const T* key_norm_weight, const T* cos_cache,
                                           const T* sin_cache, const int32_t* cumulative_sequence_lengths,
                                           const int32_t* past_sequence_lengths, const int32_t* past_state_lengths,
                                           const int32_t* state_update_capture_count, bool state_update_active,
                                           TState* present_key_state, T* state_update,
                                           PackedSparseAttentionIndexerParams params) {
  extern __shared__ float shared[];
  float* pooled = shared;
  float* reduction = shared + params.head_size;

  for (int b = static_cast<int>(blockIdx.x); b < params.batch_size; b += static_cast<int>(gridDim.x)) {
    const int req_start = cumulative_sequence_lengths[b];
    const int req_end = cumulative_sequence_lengths[b + 1];
    const int raw_key_len = past_state_lengths[b * 2 + psai::kKeyStateLength];
    const int raw_buf_len = past_state_lengths[b * 2 + psai::kBufferLength];
    const int past_sequence_length = past_sequence_lengths[b];
    const bool invalid_metadata =
        cumulative_sequence_lengths[0] != 0 ||
        cumulative_sequence_lengths[params.batch_size] != params.total_tokens ||
        req_start < 0 || req_end < req_start || req_end > params.total_tokens ||
        past_sequence_length < 0 || raw_key_len < 0 || raw_key_len > params.state_capacity ||
        raw_buf_len < 0 || raw_buf_len >= params.compress_ratio ||
        raw_key_len != past_sequence_length / params.compress_ratio ||
        raw_buf_len != past_sequence_length % params.compress_ratio;
    const int req_len = invalid_metadata ? 0 : req_end - req_start;
    const int old_key_len = min(max(raw_key_len, 0), params.state_capacity);
    const int old_buf_len = min(max(raw_buf_len, 0), params.compress_ratio - 1);
    const int pending = old_buf_len + req_len;
    const int full_new_block_count = pending / params.compress_ratio;
    const int capacity_left = params.state_capacity - old_key_len;
    const bool rejected = invalid_metadata || full_new_block_count > capacity_left;
    const int new_block_count = rejected ? 0 : full_new_block_count;
    const bool capture_active = !rejected && state_update != nullptr && state_update_capture_count != nullptr &&
                                state_update_active;
    const int capture_count = capture_active
                                  ? min(max(state_update_capture_count[b], 0),
                                        min(req_len, params.state_update_capacity))
                                  : 0;
    const bool raw_captures = capture_count > 0 && QsaIsTreeRequest(req_start, params);

    for (int k = 1 + static_cast<int>(blockIdx.y); k < new_block_count; k += static_cast<int>(gridDim.y)) {
      float sum_squares = 0.0f;
      for (int d = static_cast<int>(threadIdx.x); d < params.head_size; d += static_cast<int>(blockDim.x)) {
        float sum = 0.0f;
        for (int t = 0; t < params.compress_ratio; ++t) {
          const int virtual_pos = k * params.compress_ratio + t;
          sum += to_float<T>(key[(static_cast<int64_t>(req_start) + (virtual_pos - old_buf_len)) *
                                     params.key_row_stride +
                                 d]);
        }
        const float p = sum / static_cast<float>(params.compress_ratio);
        pooled[d] = p;
        sum_squares += p * p;
      }
      sum_squares = SaiBlockSum(sum_squares, reduction);
      const float inverse_rms = rsqrtf(sum_squares / static_cast<float>(params.head_size) + params.epsilon);
      for (int d = static_cast<int>(threadIdx.x); d < params.head_size; d += static_cast<int>(blockDim.x)) {
        pooled[d] = pooled[d] * inverse_rms * to_float<T>(key_norm_weight[d]);
      }
      __syncthreads();

      const int entry = old_key_len + k;
      const int rope_position =
          SaiClampPosition(static_cast<int64_t>(entry) * params.compress_ratio, params.max_rotary_length);
      const int64_t cache_offset =
          (static_cast<int64_t>(params.cos_cache_batched ? b : 0) * params.max_rotary_length + rope_position) *
          params.rotary_width;
      const int64_t out_base = (static_cast<int64_t>(b) * params.state_capacity + entry) * params.head_size;
      const int completion_token = (k + 1) * params.compress_ratio - old_buf_len - 1;
      const int64_t capture_base =
          (static_cast<int64_t>(b) * params.state_update_capacity + completion_token) * params.head_size;
      for (int d = static_cast<int>(threadIdx.x); d < params.head_size; d += static_cast<int>(blockDim.x)) {
        const float rot = SaiLeadingRope<T>(pooled, params.rotary_width, cos_cache + cache_offset,
                                            sin_cache + cache_offset, d);
        present_key_state[out_base + d] = from_float<TState>(rot);
        if (!raw_captures && completion_token < capture_count) {
          state_update[capture_base + d] = from_float<T>(rot);
        }
      }
      __syncthreads();
    }
  }
}

// One block per request: forms every newly-closed compress_ratio block (mean-pool -> RMSNorm ->
// leading RoPE -> append into fixed-capacity key_state) and publishes the raw trailing buffer.
// Reads only past_kv_buffer / key (never present_kv_buffer / present_key_state), so it is correct
// whether or not the present/past tensors are the same aliased allocation.
template <typename T, typename TState, bool kFirstBlockOnly = false>
__global__ void QsaUpdateStateKernel(const T* key, const T* key_norm_weight, const T* cos_cache,
                                     const T* sin_cache, const int32_t* cumulative_sequence_lengths,
                                     const int32_t* past_sequence_lengths, const T* past_kv_buffer,
                                     const int32_t* past_state_lengths, const int32_t* state_update_capture_count,
                                     bool state_update_active,
                                     TState* present_key_state, T* present_kv_buffer,
                                     int32_t* present_state_lengths, T* state_update, int32_t* overflow_flags,
                                     PackedSparseAttentionIndexerParams params) {
  extern __shared__ float shared[];
  float* pooled = shared;
  float* rotated = shared + params.head_size;
  float* reduction = shared + 2 * params.head_size;

  for (int b = static_cast<int>(blockIdx.x); b < params.batch_size; b += static_cast<int>(gridDim.x)) {
    const int req_start = cumulative_sequence_lengths[b];
    const int req_end = cumulative_sequence_lengths[b + 1];
    const int raw_key_len = past_state_lengths[b * 2 + psai::kKeyStateLength];
    const int raw_buf_len = past_state_lengths[b * 2 + psai::kBufferLength];
    const int past_sequence_length = past_sequence_lengths[b];
    const bool invalid_metadata =
        cumulative_sequence_lengths[0] != 0 ||
        cumulative_sequence_lengths[params.batch_size] != params.total_tokens ||
        req_start < 0 || req_end < req_start || req_end > params.total_tokens ||
        past_sequence_length < 0 || raw_key_len < 0 || raw_key_len > params.state_capacity ||
        raw_buf_len < 0 || raw_buf_len >= params.compress_ratio ||
        raw_key_len != past_sequence_length / params.compress_ratio ||
        raw_buf_len != past_sequence_length % params.compress_ratio;
    const int req_len = invalid_metadata ? 0 : req_end - req_start;
    const int old_key_len = min(max(raw_key_len, 0), params.state_capacity);
    const int old_buf_len = min(max(raw_buf_len, 0), params.compress_ratio - 1);

    const int pending = old_buf_len + req_len;
    const int full_new_block_count = pending / params.compress_ratio;
    const int capacity_left = params.state_capacity - old_key_len;  // >= 0 by construction of old_key_len
    // Reject (do not partially apply) a step that would need more than the fixed state_capacity:
    // no new blocks are formed and the buffer is left exactly as it was, so a rejected step is a
    // deterministic no-op on state rather than a silent partial truncation.
    const bool rejected = invalid_metadata || full_new_block_count > capacity_left;
    const int new_block_count = rejected ? 0 : full_new_block_count;
    const int new_buf_len = rejected ? old_buf_len : (pending % params.compress_ratio);
    const bool capture_active = !rejected && state_update != nullptr && state_update_capture_count != nullptr &&
                                state_update_active;
    const int capture_count = capture_active
                                  ? min(max(state_update_capture_count[b], 0),
                                        min(req_len, params.state_update_capacity))
                                  : 0;
    const bool raw_captures = capture_count > 0 && QsaIsTreeRequest(req_start, params);

    // Barrier: every thread has now read past_state_lengths (identically) before any thread below
    // writes present_state_lengths, which keeps this correct even if the two tensors alias.
    __syncthreads();

    if (threadIdx.x == 0) {
      present_state_lengths[b * 2 + psai::kKeyStateLength] = old_key_len + new_block_count;
      present_state_lengths[b * 2 + psai::kBufferLength] = new_buf_len;
      overflow_flags[b] = invalid_metadata ? psai::kStateStatusInvalidMetadata
                          : rejected       ? psai::kStateStatusCapacityOverflow
                                           : psai::kStateStatusOk;
    }

    // One element per thread rather than one row per thread, which left head_size serial loads on the few
    // threads that own a row; the copies are pure, so the order does not matter.
    for (int idx = static_cast<int>(threadIdx.x); idx < capture_count * params.head_size;
         idx += static_cast<int>(blockDim.x)) {
      const int t = idx / params.head_size;
      const int d = idx - t * params.head_size;
      if (raw_captures || (old_buf_len + t + 1) % params.compress_ratio != 0) {
        const int64_t capture_base =
            (static_cast<int64_t>(b) * params.state_update_capacity + t) * params.head_size;
        const int64_t key_base = (static_cast<int64_t>(req_start) + t) * params.key_row_stride;
        state_update[capture_base + d] = key[key_base + d];
      }
    }
    // Rows below capture_count are all written: the copies above take the tokens that close no block, and the
    // block loop below (with QsaUpdateStateBlocksKernel for k >= 1 when it runs) the ones that do. The rest is
    // zeroed here in place of a memset of the whole buffer.
    if (state_update != nullptr) {
      const int64_t capture_rows_base = static_cast<int64_t>(b) * params.state_update_capacity * params.head_size;
      for (int idx = capture_count * params.head_size + static_cast<int>(threadIdx.x);
           idx < params.state_update_capacity * params.head_size; idx += static_cast<int>(blockDim.x)) {
        state_update[capture_rows_base + idx] = from_float<T>(0.0f);
      }
    }
    // Buffer entries this step does not write keep their past values (a rejected step writes none of them). With
    // separate past/present buffers this replaces a whole-buffer copy kernel before this one. The entries are
    // disjoint from the ones the publish loop below writes, so the copy is issued here, ahead of the block math.
    if (present_kv_buffer != past_kv_buffer) {
      const int begin = (rejected ? 0 : new_buf_len) * params.head_size;
      const int end = params.buffer_capacity * params.head_size;
      const int64_t buffer_base = static_cast<int64_t>(b) * params.buffer_capacity * params.head_size;
      const T* src = past_kv_buffer + buffer_base;
      T* dst = present_kv_buffer + buffer_base;
      constexpr int kVec = static_cast<int>(sizeof(uint4) / sizeof(T));
      if ((reinterpret_cast<uintptr_t>(src) & 15u) == 0 && (reinterpret_cast<uintptr_t>(dst) & 15u) == 0 &&
          begin % kVec == 0 && end % kVec == 0) {
        for (int i = begin / kVec + static_cast<int>(threadIdx.x); i < end / kVec; i += static_cast<int>(blockDim.x)) {
          reinterpret_cast<uint4*>(dst)[i] = reinterpret_cast<const uint4*>(src)[i];
        }
      } else {
        for (int i = begin + static_cast<int>(threadIdx.x); i < end; i += static_cast<int>(blockDim.x)) {
          dst[i] = src[i];
        }
      }
    }
    __syncthreads();

    const int loop_limit = kFirstBlockOnly ? min(new_block_count, 1) : new_block_count;
    for (int k = 0; k < loop_limit; ++k) {
      float sum_squares = 0.0f;
      for (int d = static_cast<int>(threadIdx.x); d < params.head_size; d += static_cast<int>(blockDim.x)) {
        float sum = 0.0f;
        for (int t = 0; t < params.compress_ratio; ++t) {
          const int virtual_pos = k * params.compress_ratio + t;
          sum += virtual_pos < old_buf_len
                     ? to_float<T>(past_kv_buffer[(static_cast<int64_t>(b) * params.buffer_capacity + virtual_pos) *
                                                      params.head_size +
                                                  d])
                     : to_float<T>(key[(static_cast<int64_t>(req_start) + (virtual_pos - old_buf_len)) *
                                           params.key_row_stride +
                                       d]);
        }
        const float p = sum / static_cast<float>(params.compress_ratio);
        pooled[d] = p;
        sum_squares += p * p;
      }
      sum_squares = SaiBlockSum(sum_squares, reduction);
      const float inverse_rms = rsqrtf(sum_squares / static_cast<float>(params.head_size) + params.epsilon);
      for (int d = static_cast<int>(threadIdx.x); d < params.head_size; d += static_cast<int>(blockDim.x)) {
        pooled[d] = pooled[d] * inverse_rms * to_float<T>(key_norm_weight[d]);
      }
      __syncthreads();

      const int entry = old_key_len + k;
      const int rope_position =
          SaiClampPosition(static_cast<int64_t>(entry) * params.compress_ratio, params.max_rotary_length);
      const int64_t cache_offset =
          (static_cast<int64_t>(params.cos_cache_batched ? b : 0) * params.max_rotary_length + rope_position) *
          params.rotary_width;
      const int64_t out_base = (static_cast<int64_t>(b) * params.state_capacity + entry) * params.head_size;
      const int completion_token = (k + 1) * params.compress_ratio - old_buf_len - 1;
      const int64_t capture_base =
          (static_cast<int64_t>(b) * params.state_update_capacity + completion_token) * params.head_size;
      for (int d = static_cast<int>(threadIdx.x); d < params.head_size; d += static_cast<int>(blockDim.x)) {
        const float rot = SaiLeadingRope<T>(pooled, params.rotary_width, cos_cache + cache_offset,
                                            sin_cache + cache_offset, d);
        present_key_state[out_base + d] = from_float<TState>(rot);
        if (!raw_captures && completion_token < capture_count) {
          state_update[capture_base + d] = from_float<T>(rot);
        }
      }
      __syncthreads();
    }
    (void)rotated;

    // Publish the raw trailing buffer. Skipped entirely on overflow: the copy above keeps past_kv_buffer's
    // contents unchanged, which is exactly the prior valid buffer this rejected step must preserve.
    if (!rejected) {
      for (int idx = static_cast<int>(threadIdx.x); idx < new_buf_len * params.head_size;
           idx += static_cast<int>(blockDim.x)) {
        const int t = idx / params.head_size;
        const int d = idx - t * params.head_size;
        const int virtual_pos = new_block_count * params.compress_ratio + t;
        const int64_t out_base = (static_cast<int64_t>(b) * params.buffer_capacity + t) * params.head_size;
        const float value =
            virtual_pos < old_buf_len
                ? to_float<T>(
                      past_kv_buffer[(static_cast<int64_t>(b) * params.buffer_capacity + virtual_pos) *
                                         params.head_size +
                                     d])
                : to_float<T>(
                      key[(static_cast<int64_t>(req_start) + (virtual_pos - old_buf_len)) *
                              params.key_row_stride +
                          d]);
        present_kv_buffer[out_base + d] = from_float<T>(value);
      }
    }
    __syncthreads();
  }
}

// Decode form of QsaUpdateStateKernel (no QsaUpdateStateBlocksKernel): one thread block cluster per request. CTA 0
// does the bookkeeping (lengths, capture rows, zeroing, buffer copy and publish); CTA 1 + k forms newly closed block k
// with the same code and block size as the loop of QsaUpdateStateKernel, so the blocks are formed in parallel instead
// of one after another and the results are bit-identical. The block CTAs read past_state_lengths and past_kv_buffer
// and then arrive on a cluster barrier; CTA 0 waits on it before it writes present_state_lengths or publishes the
// trailing buffer, which keeps aliased past/present tensors correct as in the single-block kernel.
template <typename T, typename TState>
__global__ void QsaUpdateStateClusterKernel(const T* key, const T* key_norm_weight, const T* cos_cache,
                                            const T* sin_cache, const int32_t* cumulative_sequence_lengths,
                                            const int32_t* past_sequence_lengths, const T* past_kv_buffer,
                                            const int32_t* past_state_lengths,
                                            const int32_t* state_update_capture_count, bool state_update_active,
                                            TState* present_key_state, T* present_kv_buffer,
                                            int32_t* present_state_lengths, T* state_update, int32_t* overflow_flags,
                                            PackedSparseAttentionIndexerParams params) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  extern __shared__ float shared[];
  float* pooled = shared;
  float* reduction = shared + 2 * params.head_size;
  unsigned int rank = 0;
  unsigned int cluster_size = 1;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
  asm volatile("mov.u32 %0, %%cluster_nctarank;" : "=r"(cluster_size));
  // Every CTA of a cluster has the same b, so a whole cluster returns together.
  const int b = static_cast<int>(blockIdx.x / cluster_size);
  if (b >= params.batch_size) return;

  const int req_start = cumulative_sequence_lengths[b];
  const int req_end = cumulative_sequence_lengths[b + 1];
  const int raw_key_len = past_state_lengths[b * 2 + psai::kKeyStateLength];
  const int raw_buf_len = past_state_lengths[b * 2 + psai::kBufferLength];
  const int past_sequence_length = past_sequence_lengths[b];
  const bool invalid_metadata =
      cumulative_sequence_lengths[0] != 0 ||
      cumulative_sequence_lengths[params.batch_size] != params.total_tokens ||
      req_start < 0 || req_end < req_start || req_end > params.total_tokens ||
      past_sequence_length < 0 || raw_key_len < 0 || raw_key_len > params.state_capacity ||
      raw_buf_len < 0 || raw_buf_len >= params.compress_ratio ||
      raw_key_len != past_sequence_length / params.compress_ratio ||
      raw_buf_len != past_sequence_length % params.compress_ratio;
  const int req_len = invalid_metadata ? 0 : req_end - req_start;
  const int old_key_len = min(max(raw_key_len, 0), params.state_capacity);
  const int old_buf_len = min(max(raw_buf_len, 0), params.compress_ratio - 1);

  const int pending = old_buf_len + req_len;
  const int full_new_block_count = pending / params.compress_ratio;
  const int capacity_left = params.state_capacity - old_key_len;
  const bool rejected = invalid_metadata || full_new_block_count > capacity_left;
  const int new_block_count = rejected ? 0 : full_new_block_count;
  const int new_buf_len = rejected ? old_buf_len : (pending % params.compress_ratio);
  const bool capture_active = !rejected && state_update != nullptr && state_update_capture_count != nullptr &&
                              state_update_active;
  const int capture_count = capture_active
                                ? min(max(state_update_capture_count[b], 0),
                                      min(req_len, params.state_update_capacity))
                                : 0;
  const bool raw_captures = capture_count > 0 && QsaIsTreeRequest(req_start, params);

  if (rank > 0) {
    const int k = static_cast<int>(rank) - 1;
    if (k < new_block_count) {
      const int entry = old_key_len + k;
      const int rope_position =
          SaiClampPosition(static_cast<int64_t>(entry) * params.compress_ratio, params.max_rotary_length);
      const int64_t cache_offset =
          (static_cast<int64_t>(params.cos_cache_batched ? b : 0) * params.max_rotary_length + rope_position) *
          params.rotary_width;
      // With one channel per thread, the norm weight and the cos/sin entries are loaded up front so that they overlap
      // the key loads; cos/sin go through the unused second shared-memory row for SaiLeadingRope.
      const int d0 = static_cast<int>(threadIdx.x);
      const bool preload = params.head_size <= static_cast<int>(blockDim.x) &&
                           2 * params.rotary_width * static_cast<int>(sizeof(T)) <=
                               params.head_size * static_cast<int>(sizeof(float));
      T norm0{}, cos0{}, sin0{};
      if (preload && d0 < params.head_size) {
        norm0 = key_norm_weight[d0];
        if (d0 < params.rotary_width) {
          cos0 = cos_cache[cache_offset + d0];
          sin0 = sin_cache[cache_offset + d0];
        }
      }
      float sum_squares = 0.0f;
      for (int d = static_cast<int>(threadIdx.x); d < params.head_size; d += static_cast<int>(blockDim.x)) {
        float sum = 0.0f;
        for (int t = 0; t < params.compress_ratio; ++t) {
          const int virtual_pos = k * params.compress_ratio + t;
          sum += virtual_pos < old_buf_len
                     ? to_float<T>(past_kv_buffer[(static_cast<int64_t>(b) * params.buffer_capacity + virtual_pos) *
                                                      params.head_size +
                                                  d])
                     : to_float<T>(key[(static_cast<int64_t>(req_start) + (virtual_pos - old_buf_len)) *
                                           params.key_row_stride +
                                       d]);
        }
        const float p = sum / static_cast<float>(params.compress_ratio);
        pooled[d] = p;
        sum_squares += p * p;
      }
      sum_squares = SaiBlockSum(sum_squares, reduction);
      const float inverse_rms = rsqrtf(sum_squares / static_cast<float>(params.head_size) + params.epsilon);
      for (int d = static_cast<int>(threadIdx.x); d < params.head_size; d += static_cast<int>(blockDim.x)) {
        pooled[d] = pooled[d] * inverse_rms * to_float<T>(preload ? norm0 : key_norm_weight[d]);
      }
      T* staged_cos = reinterpret_cast<T*>(shared + params.head_size);
      T* staged_sin = staged_cos + params.rotary_width;
      if (preload && d0 < params.rotary_width) {
        staged_cos[d0] = cos0;
        staged_sin[d0] = sin0;
      }
      __syncthreads();

      const T* cos_row = preload ? staged_cos : cos_cache + cache_offset;
      const T* sin_row = preload ? staged_sin : sin_cache + cache_offset;
      const int64_t out_base = (static_cast<int64_t>(b) * params.state_capacity + entry) * params.head_size;
      const int completion_token = (k + 1) * params.compress_ratio - old_buf_len - 1;
      const int64_t capture_base =
          (static_cast<int64_t>(b) * params.state_update_capacity + completion_token) * params.head_size;
      for (int d = static_cast<int>(threadIdx.x); d < params.head_size; d += static_cast<int>(blockDim.x)) {
        const float rot = SaiLeadingRope<T>(pooled, params.rotary_width, cos_row, sin_row, d);
        present_key_state[out_base + d] = from_float<TState>(rot);
        if (!raw_captures && completion_token < capture_count) {
          state_update[capture_base + d] = from_float<T>(rot);
        }
      }
    }
    // This CTA's reads of past_state_lengths and past_kv_buffer are done.
    asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
    return;
  }

  // CTA 0. Capture rows, zeroing and the copy of the buffer entries this step does not write touch nothing the block
  // CTAs read or write, so they run before the barrier.
  for (int idx = static_cast<int>(threadIdx.x); idx < capture_count * params.head_size;
       idx += static_cast<int>(blockDim.x)) {
    const int t = idx / params.head_size;
    const int d = idx - t * params.head_size;
    if (raw_captures || (old_buf_len + t + 1) % params.compress_ratio != 0) {
      const int64_t capture_base =
          (static_cast<int64_t>(b) * params.state_update_capacity + t) * params.head_size;
      const int64_t key_base = (static_cast<int64_t>(req_start) + t) * params.key_row_stride;
      state_update[capture_base + d] = key[key_base + d];
    }
  }
  if (state_update != nullptr) {
    const int64_t capture_rows_base = static_cast<int64_t>(b) * params.state_update_capacity * params.head_size;
    for (int idx = capture_count * params.head_size + static_cast<int>(threadIdx.x);
         idx < params.state_update_capacity * params.head_size; idx += static_cast<int>(blockDim.x)) {
      state_update[capture_rows_base + idx] = from_float<T>(0.0f);
    }
  }
  if (present_kv_buffer != past_kv_buffer) {
    const int begin = (rejected ? 0 : new_buf_len) * params.head_size;
    const int end = params.buffer_capacity * params.head_size;
    const int64_t buffer_base = static_cast<int64_t>(b) * params.buffer_capacity * params.head_size;
    const T* src = past_kv_buffer + buffer_base;
    T* dst = present_kv_buffer + buffer_base;
    constexpr int kVec = static_cast<int>(sizeof(uint4) / sizeof(T));
    if ((reinterpret_cast<uintptr_t>(src) & 15u) == 0 && (reinterpret_cast<uintptr_t>(dst) & 15u) == 0 &&
        begin % kVec == 0 && end % kVec == 0) {
      for (int i = begin / kVec + static_cast<int>(threadIdx.x); i < end / kVec; i += static_cast<int>(blockDim.x)) {
        reinterpret_cast<uint4*>(dst)[i] = reinterpret_cast<const uint4*>(src)[i];
      }
    } else {
      for (int i = begin + static_cast<int>(threadIdx.x); i < end; i += static_cast<int>(blockDim.x)) {
        dst[i] = src[i];
      }
    }
  }
  // The publish loads read only past_kv_buffer and key, which nobody writes before the barrier, so they are issued
  // here; their stores (and any entries past the register copies) follow the barrier.
  constexpr int kPublishRegs = 4;
  const int publish_count = rejected ? 0 : new_buf_len * params.head_size;
  float publish[kPublishRegs];
#pragma unroll
  for (int i = 0; i < kPublishRegs; ++i) {
    const int idx = static_cast<int>(threadIdx.x) + i * static_cast<int>(blockDim.x);
    if (idx < publish_count) {
      const int t = idx / params.head_size;
      const int d = idx - t * params.head_size;
      const int virtual_pos = new_block_count * params.compress_ratio + t;
      publish[i] =
          virtual_pos < old_buf_len
              ? to_float<T>(
                    past_kv_buffer[(static_cast<int64_t>(b) * params.buffer_capacity + virtual_pos) *
                                       params.head_size +
                                   d])
              : to_float<T>(
                    key[(static_cast<int64_t>(req_start) + (virtual_pos - old_buf_len)) *
                            params.key_row_stride +
                        d]);
    }
  }
  // Every thread of this CTA has read past_state_lengths above, and the block CTAs arrive once they have read theirs
  // and the past buffer, so after the wait both may be overwritten even if they alias the present tensors.
  asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");

  if (threadIdx.x == 0) {
    present_state_lengths[b * 2 + psai::kKeyStateLength] = old_key_len + new_block_count;
    present_state_lengths[b * 2 + psai::kBufferLength] = new_buf_len;
    overflow_flags[b] = invalid_metadata ? psai::kStateStatusInvalidMetadata
                        : rejected       ? psai::kStateStatusCapacityOverflow
                                         : psai::kStateStatusOk;
  }
#pragma unroll
  for (int i = 0; i < kPublishRegs; ++i) {
    const int idx = static_cast<int>(threadIdx.x) + i * static_cast<int>(blockDim.x);
    if (idx < publish_count) {
      const int t = idx / params.head_size;
      const int d = idx - t * params.head_size;
      const int64_t out_base = (static_cast<int64_t>(b) * params.buffer_capacity + t) * params.head_size;
      present_kv_buffer[out_base + d] = from_float<T>(publish[i]);
    }
  }
  for (int idx = static_cast<int>(threadIdx.x) + kPublishRegs * static_cast<int>(blockDim.x); idx < publish_count;
       idx += static_cast<int>(blockDim.x)) {
    const int t = idx / params.head_size;
    const int d = idx - t * params.head_size;
    const int virtual_pos = new_block_count * params.compress_ratio + t;
    const int64_t out_base = (static_cast<int64_t>(b) * params.buffer_capacity + t) * params.head_size;
    const float value =
        virtual_pos < old_buf_len
            ? to_float<T>(
                  past_kv_buffer[(static_cast<int64_t>(b) * params.buffer_capacity + virtual_pos) *
                                     params.head_size +
                                 d])
            : to_float<T>(
                  key[(static_cast<int64_t>(req_start) + (virtual_pos - old_buf_len)) *
                          params.key_row_stride +
                      d]);
    present_kv_buffer[out_base + d] = from_float<T>(value);
  }
#endif
}

// The position that the selection places a row of a tree call at: the last committed one for a tree request, whose rows
// all continue it, the row's own otherwise. Request boundaries are validated by the key-state update, so a malformed
// start only reads in bounds here; such a request is rejected with the safe empty selection.
__device__ __forceinline__ int64_t QsaTreeSelectionPosition(int request_start, int past_length,
                                                            const int64_t* position_ids, int token,
                                                            const PackedSparseAttentionIndexerParams& params) {
  return QsaIsTreeRequest(request_start, params) ? static_cast<int64_t>(past_length) - 1
         : position_ids != nullptr               ? position_ids[token]
                                                 : static_cast<int64_t>(past_length) + (token - request_start);
}

// One block per (token, head): rotates the query once so downstream scoring kernels only ever dot
// two already-rotated/prepared vectors. kUseLeadingRope selects the qsa convention (position
// defaults to past_sequence_lengths[batch] + request-local offset when position_ids is absent);
// otherwise the csa trailing convention with positions always taken from position_ids.
// kTree: the kernel also gives every row the position that the selection places it at (selection_positions), the last
// committed one for the rows of a tree request.
template <typename T, bool kUseLeadingRope, bool kTree = false>
__global__ void PackedRotateQueryKernel(const T* query, const T* query_norm_weight,
                                        const T* cos_cache, const T* sin_cache,
                                        const int32_t* cumulative_sequence_lengths,
                                        const int32_t* past_sequence_lengths, const int64_t* position_ids,
                                        float* query_rotated, PackedSparseAttentionIndexerParams params,
                                        int64_t* selection_positions = nullptr) {
  extern __shared__ float shared[];
  float* reduction = shared + params.head_size;
  const int64_t rows = static_cast<int64_t>(QsaActiveTokens(params)) * params.num_heads;
  for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
    const int token = static_cast<int>(row / params.num_heads);
    const int batch = PackedBatchOfToken(cumulative_sequence_lengths, params.batch_size, token);
    const int64_t input_base = static_cast<int64_t>(token) * params.query_row_stride +
                               static_cast<int64_t>(row % params.num_heads) * params.head_size;
    if constexpr (kTree) {
      if (threadIdx.x == 0 && row % params.num_heads == 0) {
        selection_positions[token] =
            QsaTreeSelectionPosition(cumulative_sequence_lengths[batch], past_sequence_lengths[batch], position_ids,
                                     token, params);
      }
    }

    for (int d = static_cast<int>(threadIdx.x); d < params.head_size; d += static_cast<int>(blockDim.x)) {
      shared[d] = to_float<T>(query[input_base + d]);
    }
    __syncthreads();

    float sum_squares = 0.0f;
    for (int d = static_cast<int>(threadIdx.x); d < params.head_size; d += static_cast<int>(blockDim.x)) {
      sum_squares += shared[d] * shared[d];
    }
    sum_squares = SaiBlockSum(sum_squares, reduction);
    const float inverse_rms = rsqrtf(sum_squares / static_cast<float>(params.head_size) + params.epsilon);
    for (int d = static_cast<int>(threadIdx.x); d < params.head_size; d += static_cast<int>(blockDim.x)) {
      shared[d] = shared[d] * inverse_rms * to_float<T>(query_norm_weight[d]);
    }
    __syncthreads();

    const int64_t abs_position =
        params.has_position_ids
            ? position_ids[token]
            : static_cast<int64_t>(past_sequence_lengths[batch]) + (token - cumulative_sequence_lengths[batch]);
    const int position = SaiClampPosition(abs_position, params.max_rotary_length);
    const int64_t cache_offset =
        (static_cast<int64_t>(params.cos_cache_batched ? batch : 0) * params.max_rotary_length + position) *
        params.rotary_width;
    const T* cos_row = cos_cache + cache_offset;
    const T* sin_row = sin_cache + cache_offset;

    for (int d = static_cast<int>(threadIdx.x); d < params.head_size; d += static_cast<int>(blockDim.x)) {
      query_rotated[row * params.head_size + d] =
          kUseLeadingRope ? SaiLeadingRope<T>(shared, params.rotary_width, cos_row, sin_row, d)
                          : SaiTrailingRope<T>(shared, params.head_size, params.rotary_width, cos_row, sin_row, d);
    }
    __syncthreads();
  }
}

// One block per (token, key_state slot). Scores are directly dotted against the already-prepared
// present_key_state entry (unlike the dense op, no per-query pooling/normalize/rotate is repeated
// here because the packed contract stores fully-prepared blocks in key_state).
template <typename T, typename TState>
__global__ void QsaBlockScoreKernel(const TState* present_key_state, const float* query_rotated,
                                    const int32_t* cumulative_sequence_lengths,
                                    const int32_t* past_sequence_lengths, const int64_t* position_ids,
                                    const int32_t* present_state_lengths, float* block_scores,
                                    PackedSparseAttentionIndexerParams params) {
  extern __shared__ float reduction[];
  const int64_t total = static_cast<int64_t>(params.total_tokens) * params.state_capacity;
  for (int64_t work = blockIdx.x; work < total; work += gridDim.x) {
    const int token = static_cast<int>(work / params.state_capacity);
    const int block_index = static_cast<int>(work % params.state_capacity);
    const int batch = PackedBatchOfToken(cumulative_sequence_lengths, params.batch_size, token);
    const int key_len_after = present_state_lengths[batch * 2 + psai::kKeyStateLength];

    if (block_index >= key_len_after) {
      if (threadIdx.x == 0) {
        block_scores[work] = SaiNegativeInfinity();
      }
      continue;
    }

    const int64_t abs_position =
        params.has_position_ids
            ? position_ids[token]
            : static_cast<int64_t>(past_sequence_lengths[batch]) + (token - cumulative_sequence_lengths[batch]);
    const int64_t causal_count = SaiCausalThreshold(abs_position, params.compress_ratio);
    const int64_t visible_block_count = causal_count < key_len_after ? causal_count : key_len_after;
    if (static_cast<int64_t>(block_index) >= visible_block_count) {
      if (threadIdx.x == 0) {
        block_scores[work] = SaiNegativeInfinity();
      }
      continue;
    }

    const int64_t key_base = (static_cast<int64_t>(batch) * params.state_capacity + block_index) * params.head_size;
    float score = 0.0f;
    for (int head = 0; head < params.num_heads; ++head) {
      const float* query_head =
          query_rotated + (static_cast<int64_t>(token) * params.num_heads + head) * params.head_size;
      float partial = 0.0f;
      for (int d = static_cast<int>(threadIdx.x); d < params.head_size; d += static_cast<int>(blockDim.x)) {
        partial += query_head[d] * to_float<TState>(present_key_state[key_base + d]);
      }
      score += fmaxf(SaiBlockSum(partial, reduction), 0.0f);
    }
    if (threadIdx.x == 0) {
      block_scores[work] = score * params.scale;
    }
    __syncthreads();
  }
}

// BF16 Tensor-Core (m16n8k16) prefill block-score kernel for batch_size == 1 (16 tokens/CTA, 32 key blocks/tile).
// Each warp owns 4 consecutive tokens x 4 heads = 16 rows (exact M=16 of m16n8k16), summing ReLU across the 4 heads
// with just two warp shuffles (xor 4, xor 8) and writing coalesced block_scores. kHalf rounds to FP16
// instead of BF16, reads the keys from half_keys and stores the scores of a row as FP16 at the start of its row.
template <typename TState, bool kHalf = false>
__global__ void __launch_bounds__(128, 4)
    QsaRaggedPrefillScoreTcKernel(const TState* __restrict__ present_key_state,
                                  const float* __restrict__ query_rotated,
                                  const int32_t* __restrict__ cumulative_sequence_lengths,
                                  const int32_t* __restrict__ past_sequence_lengths,
                                  const int64_t* __restrict__ position_ids,
                                  const int32_t* __restrict__ present_state_lengths,
                                  const int32_t* __restrict__ overflow_flags,
                                  float* __restrict__ block_scores,
                                  PackedSparseAttentionIndexerParams params,
                                  const __half* __restrict__ half_keys = nullptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  // Two values rounded to the operand type of the product.
  const auto pack2 = [](float x, float y) {
    if constexpr (kHalf) {
      const half2 v = __floats2half2_rn(x, y);
      return *reinterpret_cast<const uint32_t*>(&v);
    } else {
      const __nv_bfloat162 v = __floats2bfloat162_rn(x, y);
      return *reinterpret_cast<const uint32_t*>(&v);
    }
  };
  constexpr int kTokensPerCta = 16;
  constexpr int kKTile = 32;
  constexpr int kKStride = kQwenHeadSize + 8;  // 136 bf16 (272 B, conflict-free)
  __shared__ __align__(16) __nv_bfloat16 sK[2][kKTile][kKStride];
  __shared__ int s_block_counts[kTokensPerCta];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;  // 0..3 (4 tokens per warp)
  const int lane = tid & 31;  // 0..31
  const int g = lane >> 2;    // 0..7
  const int t = lane & 3;     // 0..3

  const int key_len_after = present_state_lengths[psai::kKeyStateLength];
  const int overflowed = overflow_flags[0];
  const int past_len = past_sequence_lengths[0];
  const int seq_start = cumulative_sequence_lengths[0];

  for (int token_base = params.first_row + static_cast<int>(blockIdx.x) * kTokensPerCta; token_base < params.end_row;
       token_base += static_cast<int>(gridDim.x) * kTokensPerCta) {
    if (tid < kTokensPerCta) {
      const int tok = token_base + tid;
      if (tok < params.total_tokens && overflowed == 0) {
        const int64_t abs_pos = params.has_position_ids
                                    ? position_ids[tok]
                                    : static_cast<int64_t>(past_len) + (tok - seq_start);
        const int64_t causal = SaiCausalThreshold(abs_pos, kQwenCompressRatio);
        const int64_t vis = causal < key_len_after ? causal : static_cast<int64_t>(key_len_after);
        s_block_counts[tid] = static_cast<int>(vis < 0 ? 0 : vis);
      } else {
        s_block_counts[tid] = 0;
      }
    }
    __syncthreads();

    int max_bc = 0;
#pragma unroll
    for (int i = 0; i < kTokensPerCta; ++i) {
      max_bc = max(max_bc, s_block_counts[i]);
    }
    // The second grid dimension divides the key tiles.
    const int key_tiles = (max_bc + kKTile - 1) / kKTile;
    const int first_blk = static_cast<int>(key_tiles * blockIdx.y / gridDim.y) * kKTile;
    const int end_blk = min(static_cast<int>(key_tiles * (blockIdx.y + 1) / gridDim.y) * kKTile, max_bc);
    if (first_blk >= end_blk) {
      __syncthreads();
      continue;
    }

    // Load warp's 16 query rows (4 tokens x 4 heads) x 128 dims into BF16 MMA A fragments qf[8][4].
    const int tok_lo = token_base + warp * 4 + (g >> 2);
    const int tok_hi = token_base + warp * 4 + 2 + (g >> 2);
    const int q_head = g & 3;
    const float* q_lo_ptr = (tok_lo < params.total_tokens)
                                ? query_rotated + (static_cast<int64_t>(tok_lo) * kQwenNumHeads + q_head) * kQwenHeadSize
                                : nullptr;
    const float* q_hi_ptr = (tok_hi < params.total_tokens)
                                ? query_rotated + (static_cast<int64_t>(tok_hi) * kQwenNumHeads + q_head) * kQwenHeadSize
                                : nullptr;

    uint32_t qf[8][4];
#pragma unroll
    for (int kk = 0; kk < 8; ++kk) {
      const int d0 = kk * 16 + 2 * t;
      const int d1 = d0 + 8;
      if (q_lo_ptr != nullptr) {
        const float2 v0 = *reinterpret_cast<const float2*>(q_lo_ptr + d0);
        const float2 v1 = *reinterpret_cast<const float2*>(q_lo_ptr + d1);
        qf[kk][0] = pack2(v0.x, v0.y);
        qf[kk][2] = pack2(v1.x, v1.y);
      } else {
        qf[kk][0] = 0u;
        qf[kk][2] = 0u;
      }
      if (q_hi_ptr != nullptr) {
        const float2 v0 = *reinterpret_cast<const float2*>(q_hi_ptr + d0);
        const float2 v1 = *reinterpret_cast<const float2*>(q_hi_ptr + d1);
        qf[kk][1] = pack2(v0.x, v0.y);
        qf[kk][3] = pack2(v1.x, v1.y);
      } else {
        qf[kk][1] = 0u;
        qf[kk][3] = 0u;
      }
    }

    // A tile of 32 key blocks x 128 dims: 8 dims of 4 blocks per thread.
    uint4 k_part[4];
    const auto load_k_tile = [&](int blk_base) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int vec_idx = i * 128 + tid;
        const int blk = blk_base + (vec_idx >> 4);
        const int64_t source = static_cast<int64_t>(blk) * kQwenHeadSize + ((vec_idx & 15) << 3);
        k_part[i] = make_uint4(0u, 0u, 0u, 0u);
        if (blk >= max_bc) continue;
        if constexpr (kHalf) {
          k_part[i] = *reinterpret_cast<const uint4*>(half_keys + source);
        } else {
          const float4 v0 = LoadQsaVector4(present_key_state + source);
          const float4 v1 = LoadQsaVector4(present_key_state + source + 4);
          k_part[i] = make_uint4(pack2(v0.x, v0.y), pack2(v0.z, v0.w), pack2(v1.x, v1.y), pack2(v1.z, v1.w));
        }
      }
    };
    const auto store_k_tile = [&](int buf) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int vec_idx = i * 128 + tid;
        *reinterpret_cast<uint4*>(&sK[buf][vec_idx >> 4][(vec_idx & 15) << 3]) = k_part[i];
      }
    };

    const int bc_lo = s_block_counts[warp * 4 + (g >> 2)];
    const int bc_hi = s_block_counts[warp * 4 + 2 + (g >> 2)];
    const bool is_head0 = (g & 3) == 0;

    load_k_tile(first_blk);
    store_k_tile(0);
    __syncthreads();

    for (int blk_base = first_blk; blk_base < end_blk; blk_base += kKTile) {
      const int cur = ((blk_base - first_blk) >> 5) & 1;
      // The next tile stays in registers during the products, which therefore do not wait for its loads.
      const bool has_next = blk_base + kKTile < end_blk;
      if (has_next) load_k_tile(blk_base + kKTile);

      float acc[4][4] = {{0}};
#pragma unroll
      for (int kk = 0; kk < 8; ++kk) {
        const int d0 = kk * 16 + 2 * t;
        const int d1 = d0 + 8;
#pragma unroll
        for (int n = 0; n < 4; ++n) {
          const int kb = n * 8 + g;
          const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sK[cur][kb][d0]);
          const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sK[cur][kb][d1]);
          if constexpr (kHalf) {
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                : "+f"(acc[n][0]), "+f"(acc[n][1]), "+f"(acc[n][2]), "+f"(acc[n][3])
                : "r"(qf[kk][0]), "r"(qf[kk][1]), "r"(qf[kk][2]), "r"(qf[kk][3]), "r"(b0), "r"(b1));
          } else {
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                : "+f"(acc[n][0]), "+f"(acc[n][1]), "+f"(acc[n][2]), "+f"(acc[n][3])
                : "r"(qf[kk][0]), "r"(qf[kk][1]), "r"(qf[kk][2]), "r"(qf[kk][3]), "r"(b0), "r"(b1));
          }
        }
      }

      // Apply ReLU and reduce across the 4 query heads (lane bits 2 and 3).
#pragma unroll
      for (int n = 0; n < 4; ++n) {
        const int b_col0 = blk_base + n * 8 + 2 * t;
        const int b_col1 = b_col0 + 1;
        float s0 = fmaxf(acc[n][0], 0.0f);
        float s1 = fmaxf(acc[n][1], 0.0f);
        float s2 = fmaxf(acc[n][2], 0.0f);
        float s3 = fmaxf(acc[n][3], 0.0f);
        s0 += __shfl_xor_sync(0xffffffffu, s0, 4);
        s0 += __shfl_xor_sync(0xffffffffu, s0, 8);
        s1 += __shfl_xor_sync(0xffffffffu, s1, 4);
        s1 += __shfl_xor_sync(0xffffffffu, s1, 8);
        s2 += __shfl_xor_sync(0xffffffffu, s2, 4);
        s2 += __shfl_xor_sync(0xffffffffu, s2, 8);
        s3 += __shfl_xor_sync(0xffffffffu, s3, 4);
        s3 += __shfl_xor_sync(0xffffffffu, s3, 8);
        if constexpr (kHalf) {
          // The columns of a lane are adjacent and the first is even.
          const auto store = [&](int tok, int bc, float x, float y) {
            if (tok >= params.total_tokens || b_col0 >= bc) return;
            const half2 v = __floats2half2_rn(x * params.scale, y * params.scale);
            __half* dst =
                reinterpret_cast<__half*>(block_scores + static_cast<int64_t>(tok) * params.state_capacity) + b_col0;
            if (b_col1 < bc) {
              *reinterpret_cast<half2*>(dst) = v;
            } else {
              *dst = v.x;
            }
          };
          if (is_head0) {
            store(tok_lo, bc_lo, s0, s1);
            store(tok_hi, bc_hi, s2, s3);
          }
        } else if (is_head0) {
          if (tok_lo < params.total_tokens) {
            float* dst = block_scores + static_cast<int64_t>(tok_lo) * params.state_capacity;
            if (b_col0 < bc_lo) {
              const float v = s0 * params.scale;
              dst[b_col0] = v == 0.0f ? 0.0f : v;
            }
            if (b_col1 < bc_lo) {
              const float v = s1 * params.scale;
              dst[b_col1] = v == 0.0f ? 0.0f : v;
            }
          }
          if (tok_hi < params.total_tokens) {
            float* dst = block_scores + static_cast<int64_t>(tok_hi) * params.state_capacity;
            if (b_col0 < bc_hi) {
              const float v = s2 * params.scale;
              dst[b_col0] = v == 0.0f ? 0.0f : v;
            }
            if (b_col1 < bc_hi) {
              const float v = s3 * params.scale;
              dst[b_col1] = v == 0.0f ? 0.0f : v;
            }
          }
        }
      }
      if (has_next) store_k_tile(cur ^ 1);
      __syncthreads();
    }
  }
#endif
}

// One CTA per packed query row. Eight state blocks are scored concurrently, with one warp per
// (state block, query head). Unlike the generic rectangular launch, each CTA stops at its row's
// live causal block count and never launches or writes work for unused fixed-capacity slots.
// WarpHeads instead keeps all heads in one warp to reuse keys without CTA-wide barriers.
template <typename T, typename TState, bool WarpHeads = false>
__global__ void QsaRaggedPrefillScoreKernel(const TState* present_key_state, const float* query_rotated,
                                            const int32_t* cumulative_sequence_lengths,
                                            const int32_t* past_sequence_lengths, const int64_t* position_ids,
                                            const int32_t* present_state_lengths, const int32_t* overflow_flags,
                                            float* block_scores, PackedSparseAttentionIndexerParams params) {
  __shared__ float head_scores[kHierarchicalTileBlocks][kQwenNumHeads];
  __shared__ float4 s_queries[4][kQwenNumHeads][kWarpSize];
  __shared__ int s_block_counts[8];
  __shared__ int s_batches[8];

  const int warp = static_cast<int>(threadIdx.x) / kWarpSize;
  const int lane = static_cast<int>(threadIdx.x) % kWarpSize;
  const int block_slot = WarpHeads ? warp : warp / kQwenNumHeads;
  const int head = warp % kQwenNumHeads;

  if constexpr (WarpHeads) {
    auto reduce_4tokens_4heads = [&](float (&s)[4][kQwenNumHeads]) -> float {
      float a[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float v_lo = s[i >> 2][i & 3];
        const float v_hi = s[(i + 8) >> 2][(i + 8) & 3];
        const float send = (lane & 16) ? v_lo : v_hi;
        const float recv = __shfl_xor_sync(0xffffffffu, send, 16);
        a[i] = ((lane & 16) ? v_hi : v_lo) + recv;
      }
      float b[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float send = (lane & 8) ? a[i] : a[i + 4];
        const float recv = __shfl_xor_sync(0xffffffffu, send, 8);
        b[i] = ((lane & 8) ? a[i + 4] : a[i]) + recv;
      }
      float c[2];
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const float send = (lane & 4) ? b[i] : b[i + 2];
        const float recv = __shfl_xor_sync(0xffffffffu, send, 4);
        c[i] = ((lane & 4) ? b[i + 2] : b[i]) + recv;
      }
      const float send2 = (lane & 2) ? c[0] : c[1];
      const float recv2 = __shfl_xor_sync(0xffffffffu, send2, 2);
      float d = ((lane & 2) ? c[1] : c[0]) + recv2;
      d += __shfl_xor_sync(0xffffffffu, d, 1);
      const float hs = fmaxf(d, 0.0f);
      const float h1 = __shfl_xor_sync(0xffffffffu, hs, 2);
      const float h2 = __shfl_xor_sync(0xffffffffu, hs, 4);
      const float h3 = __shfl_xor_sync(0xffffffffu, hs, 6);
      return (((0.0f + hs) + h1) + h2) + h3;
    };

    for (int token_base = static_cast<int>(blockIdx.x) * 8; token_base < params.total_tokens;
         token_base += static_cast<int>(gridDim.x) * 8) {
      if (threadIdx.x < 8) {
        const int t = static_cast<int>(threadIdx.x);
        const int token = token_base + t;
        if (token < params.total_tokens) {
          const int batch = PackedBatchOfToken(cumulative_sequence_lengths, params.batch_size, token);
          const int key_len_after = present_state_lengths[batch * 2 + psai::kKeyStateLength];
          const int64_t abs_position =
              params.has_position_ids
                  ? position_ids[token]
                  : static_cast<int64_t>(past_sequence_lengths[batch]) + (token - cumulative_sequence_lengths[batch]);
          const int64_t causal_count = SaiCausalThreshold(abs_position, kQwenCompressRatio);
          const int64_t visible_64 = causal_count < key_len_after ? causal_count : static_cast<int64_t>(key_len_after);
          s_block_counts[t] = overflow_flags[batch] == 0 ? static_cast<int>(visible_64 < 0 ? 0 : visible_64) : 0;
          s_batches[t] = batch;
        } else {
          s_block_counts[t] = 0;
          s_batches[t] = 0;
        }
      }
      if (warp < 4) {
        const int token = token_base + 4 + warp;
#pragma unroll
        for (int query_head = 0; query_head < kQwenNumHeads; ++query_head) {
          s_queries[warp][query_head][lane] =
              token < params.total_tokens
                  ? LoadQsaVector4(query_rotated +
                                   (static_cast<int64_t>(token) * kQwenNumHeads + query_head) * kQwenHeadSize +
                                   lane * 4)
                  : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
      }
      __syncthreads();

      float4 q_reg[4][kQwenNumHeads];
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        const int token = token_base + t;
#pragma unroll
        for (int query_head = 0; query_head < kQwenNumHeads; ++query_head) {
          q_reg[t][query_head] =
              token < params.total_tokens
                  ? LoadQsaVector4(query_rotated +
                                   (static_cast<int64_t>(token) * kQwenNumHeads + query_head) * kQwenHeadSize +
                                   lane * 4)
                  : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
      }

      int max_bc0 = max(max(s_block_counts[0], s_block_counts[1]), max(s_block_counts[2], s_block_counts[3]));
      int max_bc1 = max(max(s_block_counts[4], s_block_counts[5]), max(s_block_counts[6], s_block_counts[7]));
      int max_block_count = max(max_bc0, max_bc1);
      const int batch0 = s_batches[0];
      const bool same_batch = (s_batches[0] == s_batches[1] && s_batches[0] == s_batches[2] &&
                               s_batches[0] == s_batches[3] && s_batches[0] == s_batches[4] &&
                               s_batches[0] == s_batches[5] && s_batches[0] == s_batches[6] &&
                               s_batches[0] == s_batches[7]);
      if (same_batch) {
        const int t_lane = lane >> 3;
        const bool is_writer = (lane & 7) == 0;
        for (int block_index = block_slot; block_index < max_block_count; block_index += kHierarchicalTileBlocks) {
          const int64_t key_base =
              (static_cast<int64_t>(batch0) * params.state_capacity + block_index) * kQwenHeadSize;
          const float4 key_value = LoadQsaVector4(present_key_state + key_base + lane * 4);
          if (block_index < max_bc0) {
            float s0[4][kQwenNumHeads];
#pragma unroll
            for (int t = 0; t < 4; ++t) {
#pragma unroll
              for (int query_head = 0; query_head < kQwenNumHeads; ++query_head) {
                const float4 qv = q_reg[t][query_head];
                s0[t][query_head] = qv.x * key_value.x + qv.y * key_value.y + qv.z * key_value.z + qv.w * key_value.w;
              }
            }
            const float tot0 = reduce_4tokens_4heads(s0);
            if (is_writer && block_index < s_block_counts[t_lane]) {
              const float scaled_score = tot0 * params.scale;
              block_scores[static_cast<int64_t>(token_base + t_lane) * params.state_capacity + block_index] =
                  scaled_score == 0.0f ? 0.0f : scaled_score;
            }
          }
          if (block_index < max_bc1) {
            float s1[4][kQwenNumHeads];
#pragma unroll
            for (int t = 0; t < 4; ++t) {
#pragma unroll
              for (int query_head = 0; query_head < kQwenNumHeads; ++query_head) {
                const float4 qv = s_queries[t][query_head][lane];
                s1[t][query_head] = qv.x * key_value.x + qv.y * key_value.y + qv.z * key_value.z + qv.w * key_value.w;
              }
            }
            const float tot1 = reduce_4tokens_4heads(s1);
            if (is_writer && block_index < s_block_counts[4 + t_lane]) {
              const float scaled_score = tot1 * params.scale;
              block_scores[static_cast<int64_t>(token_base + 4 + t_lane) * params.state_capacity + block_index] =
                  scaled_score == 0.0f ? 0.0f : scaled_score;
            }
          }
        }
      } else {
        for (int t = 0; t < 8; ++t) {
          const int token = token_base + t;
          const int bc = s_block_counts[t];
          const int batch = s_batches[t];
          for (int block_index = block_slot; block_index < bc; block_index += kHierarchicalTileBlocks) {
            const int64_t key_base =
                (static_cast<int64_t>(batch) * params.state_capacity + block_index) * kQwenHeadSize;
            const float4 key_value = LoadQsaVector4(present_key_state + key_base + lane * 4);
            float total_score = 0.0f;
#pragma unroll
            for (int query_head = 0; query_head < kQwenNumHeads; ++query_head) {
              const float4 query_value = t < 4 ? q_reg[t][query_head] : s_queries[t - 4][query_head][lane];
              float score = query_value.x * key_value.x + query_value.y * key_value.y +
                            query_value.z * key_value.z + query_value.w * key_value.w;
              score = topk::WarpReduceSum(score);
              total_score += fmaxf(score, 0.0f);
            }
            if (lane == 0) {
              const float scaled_score = total_score * params.scale;
              block_scores[static_cast<int64_t>(token) * params.state_capacity + block_index] =
                  scaled_score == 0.0f ? 0.0f : scaled_score;
            }
          }
        }
      }
      __syncthreads();
    }
  } else {
    for (int token = static_cast<int>(blockIdx.x); token < params.total_tokens;
         token += static_cast<int>(gridDim.x)) {
      const int batch = PackedBatchOfToken(cumulative_sequence_lengths, params.batch_size, token);
      const int key_len_after = present_state_lengths[batch * 2 + psai::kKeyStateLength];
      const int64_t abs_position =
          params.has_position_ids
              ? position_ids[token]
              : static_cast<int64_t>(past_sequence_lengths[batch]) + (token - cumulative_sequence_lengths[batch]);
      const int64_t causal_count = SaiCausalThreshold(abs_position, kQwenCompressRatio);
      const int64_t visible_64 = causal_count < key_len_after ? causal_count : static_cast<int64_t>(key_len_after);
      const int block_count = overflow_flags[batch] == 0 ? static_cast<int>(visible_64 < 0 ? 0 : visible_64) : 0;

      for (int tile_start = 0; tile_start < block_count; tile_start += kHierarchicalTileBlocks) {
        const int block_index = tile_start + block_slot;
        float score = 0.0f;
        if (block_index < block_count) {
          const int d = lane * 4;
          const int64_t query_base =
              (static_cast<int64_t>(token) * kQwenNumHeads + head) * kQwenHeadSize;
          const int64_t key_base =
              (static_cast<int64_t>(batch) * params.state_capacity + block_index) * kQwenHeadSize;
          const float4 query_value = LoadQsaVector4(query_rotated + query_base + d);
          const float4 key_value = LoadQsaVector4(present_key_state + key_base + d);
          score = query_value.x * key_value.x + query_value.y * key_value.y +
                  query_value.z * key_value.z + query_value.w * key_value.w;
          score = topk::WarpReduceSum(score);
        }
        if (lane == 0) {
          head_scores[block_slot][head] = fmaxf(score, 0.0f);
        }
        __syncthreads();
        if (threadIdx.x < kHierarchicalTileBlocks && tile_start + threadIdx.x < block_count) {
          float total_score = 0.0f;
#pragma unroll
          for (int query_head = 0; query_head < kQwenNumHeads; ++query_head) {
            total_score += head_scores[threadIdx.x][query_head];
          }
          const float scaled_score = total_score * params.scale;
          block_scores[static_cast<int64_t>(token) * params.state_capacity + tile_start + threadIdx.x] =
              scaled_score == 0.0f ? 0.0f : scaled_score;
        }
        __syncthreads();
      }
    }
  }
}

template <typename T, typename TState>
__global__ void QsaScoreTileTopKKernel(const TState* present_key_state, const float* query_rotated,
                                       const int32_t* cumulative_sequence_lengths,
                                       const int32_t* past_sequence_lengths, const int64_t* position_ids,
                                       const int32_t* present_state_lengths, const int32_t* overflow_flags,
                                       uint64_t* tile_keys, int tile_count, bool compact_topk,
                                       PackedSparseAttentionIndexerParams params) {
  __shared__ uint64_t keys[kHierarchicalTopKTileBlocks];
  __shared__ float head_scores[kHierarchicalTopKTileBlocks][kQwenNumHeads];

  const int warp = static_cast<int>(threadIdx.x) / kWarpSize;
  const int lane = static_cast<int>(threadIdx.x) % kWarpSize;
  const int block_slot = warp;
  const int blocks_per_row = min(tile_count, kHierarchicalScoreMaxBlocksPerRow);
  const int first_tile = static_cast<int>(blockIdx.x) % blocks_per_row;
  const int token = static_cast<int>(blockIdx.x) / blocks_per_row;
  if (token >= QsaActiveTokens(params)) {
    return;
  }
  const int batch = PackedBatchOfToken(cumulative_sequence_lengths, params.batch_size, token);
  const int key_len_after = present_state_lengths[batch * 2 + psai::kKeyStateLength];
  const int64_t abs_position =
      params.has_position_ids
          ? position_ids[token]
          : static_cast<int64_t>(past_sequence_lengths[batch]) + (token - cumulative_sequence_lengths[batch]);
  const int64_t causal_count = SaiCausalThreshold(abs_position, kQwenCompressRatio);
  const int64_t visible_64 = causal_count < key_len_after ? causal_count : static_cast<int64_t>(key_len_after);
  const int block_count = overflow_flags[batch] == 0 ? static_cast<int>(visible_64 < 0 ? 0 : visible_64) : 0;
  if (block_count <= params.complete_row_blocks) {
    return;  // QsaCompactRadixTopKKernel lists all blocks of the row without their keys.
  }

  const int live_tiles = (block_count + kHierarchicalTopKTileBlocks - 1) / kHierarchicalTopKTileBlocks;
  const int key_stride = tile_count * kHierarchicalTopKTileBlocks;
  const int64_t row_base = static_cast<int64_t>(token) * key_stride;
  // Compact mode initializes the padded suffix of the last active 2048-key chunk, plus only element 0 of each
  // subsequent inactive chunk (which QsaCompactTileTopKKernel checks as a sentinel). The non-compact merge reads
  // every key list, so it needs the entire suffix initialized.
  const int live_elems = live_tiles * kHierarchicalTopKTileBlocks;
  const int active_chunk_end =
      compact_topk
          ? min(key_stride, ((live_elems + qsa_topk::kChunkSize - 1) / qsa_topk::kChunkSize) * qsa_topk::kChunkSize)
          : key_stride;
  for (int index = live_elems + first_tile * blockDim.x + threadIdx.x;
       index < active_chunk_end; index += blocks_per_row * blockDim.x) {
    tile_keys[row_base + index] = topk::kPaddingSortKey;
  }
  const int first_inactive_chunk = (active_chunk_end + qsa_topk::kChunkSize - 1) / qsa_topk::kChunkSize;
  const int total_chunks = (key_stride + qsa_topk::kChunkSize - 1) / qsa_topk::kChunkSize;
  if (threadIdx.x == 0) {
    for (int c = first_inactive_chunk + first_tile; c < total_chunks; c += blocks_per_row) {
      tile_keys[row_base + c * qsa_topk::kChunkSize] = topk::kPaddingSortKey;
    }
  }
  if (first_tile >= live_tiles) {
    return;
  }
  const int d = lane * 4;
  float4 query_values[kQwenNumHeads];
#pragma unroll
  for (int head = 0; head < kQwenNumHeads; ++head) {
    const int64_t query_base =
        (static_cast<int64_t>(token) * kQwenNumHeads + head) * kQwenHeadSize;
    query_values[head] = LoadQsaVector4(query_rotated + query_base + d);
  }
  for (int tile = first_tile; tile < live_tiles; tile += blocks_per_row) {
    const int64_t output_base = row_base + tile * kHierarchicalTopKTileBlocks;
    for (int slot = block_slot; slot < kHierarchicalTopKTileBlocks;
         slot += kHierarchicalTileScoreThreads / kWarpSize) {
      const int block_index = tile * kHierarchicalTopKTileBlocks + slot;
      float4 key_value = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      if (block_index < block_count) {
        const int64_t key_base =
            (static_cast<int64_t>(batch) * params.state_capacity + block_index) * kQwenHeadSize;
        key_value = LoadQsaVector4(present_key_state + key_base + d);
      }
#pragma unroll
      for (int head = 0; head < kQwenNumHeads; ++head) {
        float score = 0.0f;
        if (block_index < block_count) {
          const float4 query_value = query_values[head];
          score = query_value.x * key_value.x + query_value.y * key_value.y +
                  query_value.z * key_value.z + query_value.w * key_value.w;
          score = topk::WarpReduceSum(score);
        }
        if (lane == 0) {
          head_scores[slot][head] = fmaxf(score, 0.0f);
        }
      }
    }
    __syncthreads();
    if (threadIdx.x < kHierarchicalTopKTileBlocks) {
      const int tile_block = tile * kHierarchicalTopKTileBlocks + static_cast<int>(threadIdx.x);
      uint64_t key = topk::kPaddingSortKey;
      if (tile_block < block_count) {
        float total_score = 0.0f;
#pragma unroll
        for (int query_head = 0; query_head < kQwenNumHeads; ++query_head) {
          total_score += head_scores[threadIdx.x][query_head];
        }
        const float scaled_score = total_score * params.scale;
        key = topk::PackStableSortKey(scaled_score == 0.0f ? 0.0f : scaled_score, tile_block);
      }
      keys[threadIdx.x] = key;
    }
    __syncthreads();
    if (warp == 0) {
      uint64_t key = keys[lane];
#pragma unroll
      for (int width = 2; width <= kHierarchicalTopKTileBlocks; width *= 2) {
#pragma unroll
        for (int stride = width / 2; stride > 0; stride /= 2) {
          const uint64_t other = __shfl_xor_sync(0xffffffffU, key, stride);
          const bool take_maximum = ((lane & width) == 0) == ((lane & stride) == 0);
          key = take_maximum ? max(key, other) : min(key, other);
        }
      }
      keys[lane] = key;
    }
    __syncthreads();
    if (threadIdx.x < kHierarchicalTopKTileBlocks) {
      tile_keys[output_base + threadIdx.x] = keys[threadIdx.x];
    }
    __syncthreads();
  }
}

template <typename T, typename TState, int kGroupTokens = 4>
__global__ __launch_bounds__(256) void QsaScoreTileTopKMultiTokenKernel(
    const TState* present_key_state, const float* query_rotated,
    const int32_t* cumulative_sequence_lengths, const int32_t* past_sequence_lengths,
    const int64_t* position_ids, const int32_t* present_state_lengths, const int32_t* overflow_flags,
    uint64_t* tile_keys, int tile_count, bool compact_topk, PackedSparseAttentionIndexerParams params) {
  onnxruntime::cuda::GridLaunchDependents();
  constexpr int kThreads = 256;
  constexpr int kWarps = kThreads / kWarpSize;  // 8 warps
  __shared__ float4 s_q[kGroupTokens][kQwenNumHeads][kWarpSize];
  __shared__ uint64_t s_keys[kGroupTokens][kHierarchicalTopKTileBlocks];

  const int warp = static_cast<int>(threadIdx.x) / kWarpSize;
  const int lane = static_cast<int>(threadIdx.x) % kWarpSize;
  const int blocks_per_group = min(tile_count, kHierarchicalScoreMaxBlocksPerRow);
  const int first_tile = static_cast<int>(blockIdx.x) % blocks_per_group;
  const int group = static_cast<int>(blockIdx.x) / blocks_per_group;
  const int active_tokens = QsaActiveTokens(params);
  const int tok_base = group * kGroupTokens;
  if (tok_base >= active_tokens) {
    return;
  }
  const int n_q = min(kGroupTokens, active_tokens - tok_base);
  const int key_stride = tile_count * kHierarchicalTopKTileBlocks;
  const int total_chunks = (key_stride + qsa_topk::kChunkSize - 1) / qsa_topk::kChunkSize;

  int batch[kGroupTokens];
  int block_count[kGroupTokens];
  int live_tiles[kGroupTokens];
  int64_t row_base[kGroupTokens];
  int max_live_tiles = 0;
  int max_block_count = 0;
  bool same_batch = true;

#pragma unroll
  for (int q = 0; q < kGroupTokens; ++q) {
    if (q < n_q) {
      const int tok = tok_base + q;
      const int b = PackedBatchOfToken(cumulative_sequence_lengths, params.batch_size, tok);
      batch[q] = b;
      if (b != batch[0]) same_batch = false;
      const int key_len_after = present_state_lengths[b * 2 + psai::kKeyStateLength];
      const int64_t abs_position =
          params.has_position_ids
              ? position_ids[tok]
              : static_cast<int64_t>(past_sequence_lengths[b]) + (tok - cumulative_sequence_lengths[b]);
      const int64_t causal_count = SaiCausalThreshold(abs_position, kQwenCompressRatio);
      const int64_t visible_64 = causal_count < key_len_after ? causal_count : static_cast<int64_t>(key_len_after);
      const int bc = overflow_flags[b] == 0 ? static_cast<int>(visible_64 < 0 ? 0 : visible_64) : 0;
      if (bc <= params.complete_row_blocks) {
        // QsaCompactRadixTopKKernel lists all blocks of the row without their keys.
        block_count[q] = 0;
        live_tiles[q] = 0;
        row_base[q] = 0;
        continue;
      }
      block_count[q] = bc;
      const int lt = (bc + kHierarchicalTopKTileBlocks - 1) / kHierarchicalTopKTileBlocks;
      live_tiles[q] = lt;
      row_base[q] = static_cast<int64_t>(tok) * key_stride;
      if (lt > max_live_tiles) max_live_tiles = lt;
      if (bc > max_block_count) max_block_count = bc;

      const int live_elems = lt * kHierarchicalTopKTileBlocks;
      const int active_chunk_end =
          compact_topk
              ? min(key_stride,
                    ((live_elems + qsa_topk::kChunkSize - 1) / qsa_topk::kChunkSize) * qsa_topk::kChunkSize)
              : key_stride;
      for (int index = live_elems + first_tile * kThreads + static_cast<int>(threadIdx.x);
           index < active_chunk_end; index += blocks_per_group * kThreads) {
        tile_keys[row_base[q] + index] = topk::kPaddingSortKey;
      }
      const int first_inactive_chunk = (active_chunk_end + qsa_topk::kChunkSize - 1) / qsa_topk::kChunkSize;
      if (threadIdx.x == 0) {
        for (int c = first_inactive_chunk + first_tile; c < total_chunks; c += blocks_per_group) {
          tile_keys[row_base[q] + c * qsa_topk::kChunkSize] = topk::kPaddingSortKey;
        }
      }
    } else {
      batch[q] = batch[0];
      block_count[q] = 0;
      live_tiles[q] = 0;
      row_base[q] = 0;
    }
  }

  if (first_tile >= max_live_tiles) {
    return;
  }

  const int d = lane * 4;
  const int total_qh = n_q * kQwenNumHeads;
  for (int qh = warp; qh < total_qh; qh += kWarps) {
    const int q = qh / kQwenNumHeads;
    const int head = qh - q * kQwenNumHeads;
    const int64_t query_base =
        (static_cast<int64_t>(tok_base + q) * kQwenNumHeads + head) * kQwenHeadSize;
    s_q[q][head][lane] = LoadQsaVector4(query_rotated + query_base + d);
  }
  __syncthreads();

  for (int tile = first_tile; tile < max_live_tiles; tile += blocks_per_group) {
    if (same_batch) {
      const int64_t batch_key_base = static_cast<int64_t>(batch[0]) * params.state_capacity;
      for (int slot = warp; slot < kHierarchicalTopKTileBlocks; slot += kWarps) {
        const int block_index = tile * kHierarchicalTopKTileBlocks + slot;
        float4 key_value = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (block_index < max_block_count) {
          const int64_t key_base = (batch_key_base + block_index) * kQwenHeadSize;
          key_value = LoadQsaVector4(present_key_state + key_base + d);
        }
#pragma unroll
        for (int q = 0; q < kGroupTokens; ++q) {
          if (q < n_q) {
            uint64_t key = topk::kPaddingSortKey;
            if (block_index < block_count[q]) {
              float total_score = 0.0f;
#pragma unroll
              for (int head = 0; head < kQwenNumHeads; ++head) {
                const float4 qv = s_q[q][head][lane];
                float score = qv.x * key_value.x + qv.y * key_value.y +
                              qv.z * key_value.z + qv.w * key_value.w;
                score = topk::WarpReduceSum(score);
                if (lane == 0) {
                  total_score += fmaxf(score, 0.0f);
                }
              }
              if (lane == 0) {
                const float scaled_score = total_score * params.scale;
                key = topk::PackStableSortKey(scaled_score == 0.0f ? 0.0f : scaled_score, block_index);
              }
            }
            if (lane == 0) {
              s_keys[q][slot] = key;
            }
          }
        }
      }
    } else {
      for (int slot = warp; slot < kHierarchicalTopKTileBlocks; slot += kWarps) {
        const int block_index = tile * kHierarchicalTopKTileBlocks + slot;
#pragma unroll
        for (int q = 0; q < kGroupTokens; ++q) {
          if (q < n_q) {
            uint64_t key = topk::kPaddingSortKey;
            if (block_index < block_count[q]) {
              const int64_t key_base =
                  (static_cast<int64_t>(batch[q]) * params.state_capacity + block_index) * kQwenHeadSize;
              const float4 key_value = LoadQsaVector4(present_key_state + key_base + d);
              float total_score = 0.0f;
#pragma unroll
              for (int head = 0; head < kQwenNumHeads; ++head) {
                const float4 qv = s_q[q][head][lane];
                float score = qv.x * key_value.x + qv.y * key_value.y +
                              qv.z * key_value.z + qv.w * key_value.w;
                score = topk::WarpReduceSum(score);
                if (lane == 0) {
                  total_score += fmaxf(score, 0.0f);
                }
              }
              if (lane == 0) {
                const float scaled_score = total_score * params.scale;
                key = topk::PackStableSortKey(scaled_score == 0.0f ? 0.0f : scaled_score, block_index);
              }
            }
            if (lane == 0) {
              s_keys[q][slot] = key;
            }
          }
        }
      }
    }
    __syncthreads();
    if (warp < n_q && tile < live_tiles[warp]) {
      uint64_t key = s_keys[warp][lane];
#pragma unroll
      for (int width = 2; width <= kHierarchicalTopKTileBlocks; width *= 2) {
#pragma unroll
        for (int stride = width / 2; stride > 0; stride /= 2) {
          const uint64_t other = __shfl_xor_sync(0xffffffffU, key, stride);
          const bool take_maximum = ((lane & width) == 0) == ((lane & stride) == 0);
          key = take_maximum ? max(key, other) : min(key, other);
        }
      }
      tile_keys[row_base[warp] + tile * kHierarchicalTopKTileBlocks + lane] = key;
    }
    __syncthreads();
  }
}

__device__ __forceinline__ uint64_t QsaMergeRank(const uint64_t* left, int left_count,
                                                 const uint64_t* right, int right_count, int rank) {
  int low = max(0, rank - right_count);
  int high = min(rank, left_count);
  while (low <= high) {
    const int left_rank = (low + high) / 2;
    const int right_rank = rank - left_rank;
    if (left_rank > 0 && right_rank < right_count && left[left_rank - 1] < right[right_rank]) {
      high = left_rank - 1;
    } else if (right_rank > 0 && left_rank < left_count && right[right_rank - 1] < left[left_rank]) {
      low = left_rank + 1;
    } else {
      const uint64_t left_key = left_rank < left_count ? left[left_rank] : topk::kPaddingSortKey;
      const uint64_t right_key = right_rank < right_count ? right[right_rank] : topk::kPaddingSortKey;
      return max(left_key, right_key);
    }
  }
  return topk::kPaddingSortKey;
}

__global__ void QsaMergeTileTopKKernel(const uint64_t* input_keys, uint64_t* output_keys,
                                       int key_stride, int list_width, int rows) {
  const int pairs_per_row = (key_stride + 2 * list_width - 1) / (2 * list_width);
  const int64_t total_pairs = static_cast<int64_t>(rows) * pairs_per_row;
  for (int64_t work = blockIdx.x; work < total_pairs; work += gridDim.x) {
    const int pair = static_cast<int>(work % pairs_per_row);
    const int64_t row = work / pairs_per_row;
    const int left_start = pair * 2 * list_width;
    const int right_start = left_start + list_width;
    const int left_count = min(min(list_width, kBoundedTopKMax), max(0, key_stride - left_start));
    const int right_count = min(min(list_width, kBoundedTopKMax), max(0, key_stride - right_start));
    const int output_count = min(left_count + right_count, kBoundedTopKMax);
    const int64_t row_base = row * key_stride;
    const uint64_t* left = input_keys + row_base + left_start;
    const uint64_t* right = input_keys + row_base + right_start;
    const bool left_empty = left_count == 0 || left[0] == topk::kPaddingSortKey;
    const bool right_empty = right_count == 0 || right[0] == topk::kPaddingSortKey;
    for (int rank = threadIdx.x; rank < output_count; rank += blockDim.x) {
      uint64_t key = topk::kPaddingSortKey;
      if (left_empty) {
        key = rank < right_count ? right[rank] : topk::kPaddingSortKey;
      } else if (right_empty) {
        key = rank < left_count ? left[rank] : topk::kPaddingSortKey;
      } else {
        key = QsaMergeRank(left, left_count, right, right_count, rank);
      }
      output_keys[row_base + left_start + rank] = key;
    }
  }
}

__global__ void QsaMergeTwoLevelsTopKKernel(const uint64_t* input_keys, uint64_t* output_keys,
                                            int key_stride, int list_width, int rows) {
  __shared__ uint64_t inputs[4 * kBoundedTopKMax];
  __shared__ uint64_t intermediate[2 * kBoundedTopKMax];
  const int groups_per_row = (key_stride + 4 * list_width - 1) / (4 * list_width);
  const int input_width = min(list_width, kBoundedTopKMax);
  const int intermediate_width = min(2 * list_width, kBoundedTopKMax);
  const int64_t total_groups = static_cast<int64_t>(rows) * groups_per_row;
  for (int64_t work = blockIdx.x; work < total_groups; work += gridDim.x) {
    const int start = static_cast<int>(work % groups_per_row) * 4 * list_width;
    const int64_t row_base = (work / groups_per_row) * key_stride;
    for (int index = threadIdx.x; index < 4 * input_width; index += blockDim.x) {
      const int source = start + (index / input_width) * list_width + index % input_width;
      inputs[index] = source < key_stride ? input_keys[row_base + source] : topk::kPaddingSortKey;
    }
    __syncthreads();
    for (int index = threadIdx.x; index < 2 * intermediate_width; index += blockDim.x) {
      const int half = index / intermediate_width;
      const int rank = index % intermediate_width;
      const int left_start = start + half * 2 * list_width;
      const int right_start = left_start + list_width;
      const int left_count = min(min(list_width, kBoundedTopKMax), max(0, key_stride - left_start));
      const int right_count = min(min(list_width, kBoundedTopKMax), max(0, key_stride - right_start));
      uint64_t key = topk::kPaddingSortKey;
      if (rank < left_count + right_count) {
        const uint64_t* left = inputs + half * 2 * input_width;
        const uint64_t* right = left + input_width;
        if (left_count == 0 || left[0] == topk::kPaddingSortKey) {
          key = rank < right_count ? right[rank] : topk::kPaddingSortKey;
        } else if (right_count == 0 || right[0] == topk::kPaddingSortKey) {
          key = rank < left_count ? left[rank] : topk::kPaddingSortKey;
        } else {
          key = QsaMergeRank(left, left_count, right, right_count, rank);
        }
      }
      intermediate[index] = key;
    }
    __syncthreads();
    const int left_count = min(intermediate_width, key_stride - start);
    const int right_count = min(intermediate_width, max(0, key_stride - start - 2 * list_width));
    const int output_count = min(left_count + right_count, kBoundedTopKMax);
    const uint64_t* right = intermediate + intermediate_width;
    for (int rank = threadIdx.x; rank < output_count; rank += blockDim.x) {
      uint64_t key;
      if (intermediate[0] == topk::kPaddingSortKey) {
        key = rank < right_count ? right[rank] : topk::kPaddingSortKey;
      } else if (right_count == 0 || right[0] == topk::kPaddingSortKey) {
        key = rank < left_count ? intermediate[rank] : topk::kPaddingSortKey;
      } else {
        key = QsaMergeRank(intermediate, left_count, right, right_count, rank);
      }
      output_keys[row_base + start + rank] = key;
    }
    __syncthreads();
  }
}

// The per-token values QsaEmitTopKRow needs besides the sorted keys.
struct QsaEmitMeta {
  int64_t abs_position;
  int block_count;
  bool overflow;
};

__device__ __forceinline__ QsaEmitMeta QsaLoadEmitMeta(int token, const int32_t* cumulative_sequence_lengths,
                                                       const int32_t* past_sequence_lengths,
                                                       const int64_t* position_ids,
                                                       const int32_t* present_state_lengths,
                                                       const int32_t* overflow_flags,
                                                       const PackedSparseAttentionIndexerParams& params) {
  const int batch = PackedBatchOfToken(cumulative_sequence_lengths, params.batch_size, token);
  QsaEmitMeta meta;
  meta.abs_position =
      params.has_position_ids
          ? position_ids[token]
          : static_cast<int64_t>(past_sequence_lengths[batch]) + (token - cumulative_sequence_lengths[batch]);
  const int key_len_after = present_state_lengths[batch * 2 + psai::kKeyStateLength];
  const int64_t causal_count = SaiCausalThreshold(meta.abs_position, params.compress_ratio);
  const int64_t visible_64 = causal_count < key_len_after ? causal_count : static_cast<int64_t>(key_len_after);
  meta.overflow = overflow_flags[batch] != 0;
  meta.block_count = !meta.overflow ? static_cast<int>(visible_64 < 0 ? 0 : visible_64) : 0;
  return meta;
}

// Emits what follows the `selected` blocks of a row: the visible tokens of the trailing block, the padding and the
// count.
__device__ __forceinline__ void QsaEmitTailAndCount(int32_t* output, int token, const QsaEmitMeta& meta, int selected,
                                                    int32_t* selected_counts,
                                                    const PackedSparseAttentionIndexerParams& params) {
  const int64_t block_start = static_cast<int64_t>(meta.block_count) * params.compress_ratio;
  const int64_t natural_tail = meta.abs_position >= block_start ? meta.abs_position - block_start + 1 : 0;
  const int remaining_capacity = params.capacity - selected * params.compress_ratio;
  const int64_t tail_count_64 = natural_tail < remaining_capacity ? natural_tail : remaining_capacity;
  const int tail_count = !meta.overflow ? static_cast<int>(tail_count_64 < 0 ? 0 : tail_count_64) : 0;
  for (int t = threadIdx.x; t < tail_count; t += blockDim.x) {
    output[selected * params.compress_ratio + t] = static_cast<int32_t>(block_start + t);
  }
  for (int position = selected * params.compress_ratio + tail_count + threadIdx.x;
       position < params.output_capacity; position += blockDim.x) {
    output[position] = -1;
  }
  if (threadIdx.x == 0) {
    selected_counts[token] = selected * params.compress_ratio + tail_count;
  }
}

// Emits a row that keeps all of its visible blocks: every token up to its own position.
__device__ __forceinline__ void QsaEmitCompleteRow(int token, const QsaEmitMeta& meta, int32_t* selected_indices,
                                                   int32_t* selected_counts,
                                                   const PackedSparseAttentionIndexerParams& params) {
  int32_t* output = selected_indices + static_cast<int64_t>(token) * params.output_capacity;
  for (int position = threadIdx.x; position < meta.block_count * params.compress_ratio; position += blockDim.x) {
    output[position] = position;
  }
  QsaEmitTailAndCount(output, token, meta, meta.block_count, selected_counts, params);
}

__device__ __forceinline__ void QsaEmitTopKRowMeta(const uint64_t* top_keys, int token, const QsaEmitMeta& meta,
                                                   int32_t* selected_indices, int32_t* selected_counts,
                                                   const PackedSparseAttentionIndexerParams& params) {
  int32_t* output = selected_indices + static_cast<int64_t>(token) * params.output_capacity;
  const int selected = min(params.block_topk, meta.block_count);
  for (int rank = threadIdx.x; rank < selected; rank += blockDim.x) {
    const int selected_block = topk::UnpackStableSortIndex(top_keys[rank]);
    for (int t = 0; t < params.compress_ratio; ++t) {
      output[rank * params.compress_ratio + t] = selected_block * params.compress_ratio + t;
    }
  }
  QsaEmitTailAndCount(output, token, meta, selected, selected_counts, params);
}

// Copies the tree row of `token` into shared memory. A block barrier has to follow.
__device__ __forceinline__ void QsaLoadTreeRow(const QsaTreeRow* tree_rows, int token, QsaTreeRow* shared_row) {
  static_assert(sizeof(QsaTreeRow) % sizeof(uint4) == 0 && sizeof(QsaTreeRow) / sizeof(uint4) <= kThreads);
  if (threadIdx.x < sizeof(QsaTreeRow) / sizeof(uint4)) {
    reinterpret_cast<uint4*>(shared_row)[threadIdx.x] =
        reinterpret_cast<const uint4*>(tree_rows + token)[threadIdx.x];
  }
}

// QsaEmitTopKRowMeta for a row of a tree call: the selection of the linear sequence along the row's ancestor path. The
// blocks that the path closes are merged into the committed top keys. Path positions refer to the cache rows that the
// attention writes them to (committed length + row). A malformed tree gets the empty selection.
__device__ __forceinline__ void QsaEmitTreeTopKRowMeta(const uint64_t* top_keys, int token, const QsaEmitMeta& meta,
                                                       const QsaTreeRow& tree_row, int32_t* selected_indices,
                                                       int32_t* selected_counts,
                                                       const PackedSparseAttentionIndexerParams& params) {
  if (meta.overflow || tree_row.kind == static_cast<int>(tree_verify_device::TreeRowKind::kLinear)) {
    QsaEmitTopKRowMeta(top_keys, token, meta, selected_indices, selected_counts, params);
    return;
  }
  constexpr int kRatio = QsaTreeRow::kRatio;
  int32_t* output = selected_indices + static_cast<int64_t>(token) * params.output_capacity;
  const bool valid = tree_row.kind == static_cast<int>(tree_verify_device::TreeRowKind::kTree);
  const int blocks = valid ? tree_row.blocks : 0;
  const int selected = valid ? min(params.block_topk, meta.block_count + blocks) : 0;
  for (int rank = static_cast<int>(threadIdx.x); rank < selected; rank += static_cast<int>(blockDim.x)) {
    int before = 0;  // path blocks in front of this rank; the padding behind the committed keys is below every key
    while (before < blocks && before < rank && tree_row.keys[before] > top_keys[rank - before - 1]) ++before;
    const uint64_t committed_key = top_keys[rank - before];
    const bool path_block = before < blocks && tree_row.keys[before] > committed_key;
    const int block = topk::UnpackStableSortIndex(path_block ? tree_row.keys[before] : committed_key);
    for (int t = 0; t < kRatio; ++t) {
      output[rank * kRatio + t] =
          path_block ? tree_row.cache_rows[(block - meta.block_count) * kRatio + t] : block * kRatio + t;
    }
  }
  const int tail_begin = blocks * kRatio;
  const int tail_count = valid ? min(tree_row.length - tail_begin, max(params.capacity - selected * kRatio, 0)) : 0;
  for (int t = static_cast<int>(threadIdx.x); t < tail_count; t += static_cast<int>(blockDim.x)) {
    output[selected * kRatio + t] = tree_row.cache_rows[tail_begin + t];
  }
  const int count = selected * kRatio + tail_count;
  for (int position = count + static_cast<int>(threadIdx.x); position < params.output_capacity;
       position += static_cast<int>(blockDim.x)) {
    output[position] = -1;
  }
  if (threadIdx.x == 0) selected_counts[token] = count;
}

// QsaEmitCompleteRow for a row of a tree call: every committed block, then the path from the trailing buffer on.
__device__ __forceinline__ void QsaEmitCompleteTreeRow(int token, const QsaEmitMeta& meta, const QsaTreeRow& tree_row,
                                                       int32_t* selected_indices, int32_t* selected_counts,
                                                       const PackedSparseAttentionIndexerParams& params) {
  if (meta.overflow || tree_row.kind == static_cast<int>(tree_verify_device::TreeRowKind::kLinear)) {
    QsaEmitCompleteRow(token, meta, selected_indices, selected_counts, params);
    return;
  }
  int32_t* output = selected_indices + static_cast<int64_t>(token) * params.output_capacity;
  const bool valid = tree_row.kind == static_cast<int>(tree_verify_device::TreeRowKind::kTree);
  const int committed = valid ? meta.block_count * QsaTreeRow::kRatio : 0;
  const int count = valid ? min(committed + tree_row.length, params.capacity) : 0;
  for (int position = static_cast<int>(threadIdx.x); position < params.output_capacity;
       position += static_cast<int>(blockDim.x)) {
    output[position] = position < committed ? position : position < count ? tree_row.cache_rows[position - committed] : -1;
  }
  if (threadIdx.x == 0) selected_counts[token] = count;
}

// kTree: `tree_row` is the token's row of params.tree_rows in shared memory.
template <bool kTree>
__device__ __forceinline__ void QsaEmitTopKRow(const uint64_t* top_keys, int token,
                                               const int32_t* cumulative_sequence_lengths,
                                               const int32_t* past_sequence_lengths,
                                               const int64_t* position_ids,
                                               const int32_t* present_state_lengths,
                                               const int32_t* overflow_flags,
                                               int32_t* selected_indices, int32_t* selected_counts,
                                               const PackedSparseAttentionIndexerParams& params,
                                               const QsaTreeRow* tree_row) {
  const QsaEmitMeta meta = QsaLoadEmitMeta(token, cumulative_sequence_lengths, past_sequence_lengths, position_ids,
                                           present_state_lengths, overflow_flags, params);
  if constexpr (kTree) {
    QsaEmitTreeTopKRowMeta(top_keys, token, meta, *tree_row, selected_indices, selected_counts, params);
  } else {
    QsaEmitTopKRowMeta(top_keys, token, meta, selected_indices, selected_counts, params);
  }
}

template <bool kTree>
__global__ void QsaEmitHierarchicalTopKKernel(const uint64_t* tile_keys,
                                              const int32_t* cumulative_sequence_lengths,
                                              const int32_t* past_sequence_lengths,
                                              const int64_t* position_ids,
                                              const int32_t* present_state_lengths,
                                              const int32_t* overflow_flags, int key_stride,
                                              int32_t* selected_indices, int32_t* selected_counts,
                                              PackedSparseAttentionIndexerParams params) {
  __shared__ QsaTreeRow tree_row;
  for (int token = static_cast<int>(blockIdx.x); token < QsaActiveTokens(params); token += static_cast<int>(gridDim.x)) {
    if constexpr (kTree) {
      __syncthreads();
      QsaLoadTreeRow(params.tree_rows, token, &tree_row);
      __syncthreads();
    }
    QsaEmitTopKRow<kTree>(tile_keys + static_cast<int64_t>(token) * key_stride, token,
                          cumulative_sequence_lengths, past_sequence_lengths, position_ids,
                          present_state_lengths, overflow_flags, selected_indices, selected_counts, params, &tree_row);
  }
}

template <bool kTree>
__global__ void QsaFinalMergeAndEmitKernel(const uint64_t* compacted_keys,
                                           const int32_t* cumulative_sequence_lengths,
                                           const int32_t* past_sequence_lengths,
                                           const int64_t* position_ids,
                                           const int32_t* present_state_lengths,
                                           const int32_t* overflow_flags, int compact_stride, int chunks,
                                           int32_t* selected_indices, int32_t* selected_counts,
                                           PackedSparseAttentionIndexerParams params,
                                           bool skip_emitted_rows = false) {
  onnxruntime::cuda::GridLaunchDependents();
  __shared__ uint64_t merged[kBoundedTopKMax];
  __shared__ QsaTreeRow tree_row;
  const int tid = static_cast<int>(threadIdx.x);
  const int active_tokens = QsaActiveTokens(params);
  // QsaCompactRadixTopKKernel has listed all blocks of a complete row. The metadata may be read before the wait: the
  // kernels that write it ended before the scoring kernel started.
  const auto is_complete = [&](int token) {
    return token < active_tokens && params.complete_row_blocks >= 0 &&
           QsaLoadEmitMeta(token, cumulative_sequence_lengths, past_sequence_lengths, position_ids,
                           present_state_lengths, overflow_flags, params)
                   .block_count <= params.complete_row_blocks;
  };
  const int first_token = static_cast<int>(blockIdx.x);
  const bool first_is_complete = is_complete(first_token);
  onnxruntime::cuda::GridWait();
  for (int token = first_token; token < active_tokens; token += static_cast<int>(gridDim.x)) {
    if (token == first_token ? first_is_complete : is_complete(token)) continue;
    const uint64_t* row = compacted_keys + static_cast<int64_t>(token) * compact_stride;
    // QsaCompactRadixTopKKernel already emitted rows whose live keys all fall in the first two chunks.
    if (skip_emitted_rows && row[0] != topk::kPaddingSortKey &&
        (chunks <= 2 || row[2 * kBoundedTopKMax] == topk::kPaddingSortKey)) {
      continue;
    }
    if constexpr (kTree) QsaLoadTreeRow(params.tree_rows, token, &tree_row);
    merged[tid] = row[tid];
    __syncthreads();
    for (int chunk = 1; chunk < chunks; ++chunk) {
      const uint64_t* next = row + chunk * kBoundedTopKMax;
      if (next[0] == topk::kPaddingSortKey) break;
      const uint64_t key = QsaMergeRank(merged, kBoundedTopKMax, next, kBoundedTopKMax, tid);
      __syncthreads();
      merged[tid] = key;
      __syncthreads();
    }
    QsaEmitTopKRow<kTree>(merged, token, cumulative_sequence_lengths, past_sequence_lengths, position_ids,
                          present_state_lengths, overflow_flags, selected_indices, selected_counts, params, &tree_row);
    __syncthreads();
  }
}

// Sorts the 512 keys of buf[1] descending with threads 0..127, four consecutive keys each: strides 1 and 2 stay in
// registers, 4..64 use shuffles and 128..256 the ping-pong buffers (named barrier 1). The result goes to `output` and,
// if `sorted` is set, to that shared array as well (after all reads of it); the other threads do nothing.
__device__ __forceinline__ void QsaBitonicSort512x4(uint64_t (*buf)[qsa_topk::kTopK], uint64_t* output,
                                                    uint64_t* sorted) {
  const int tid = static_cast<int>(threadIdx.x);
  if (tid >= 128) return;
  const int p0 = 4 * tid;
  uint64_t v[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) v[i] = buf[1][p0 + i];
  int sb = 0;
#pragma unroll
  for (int k = 2; k <= qsa_topk::kTopK; k <<= 1) {
#pragma unroll
    for (int j = k >> 1; j > 0; j >>= 1) {
      if (j >= 128) {
        // The last reads of buf[sb] were two shared-memory stages ago, before the previous barrier.
#pragma unroll
        for (int i = 0; i < 4; ++i) buf[sb][p0 + i] = v[i];
        asm volatile("bar.sync 1, 128;" ::: "memory");
        const bool keep_max = ((p0 & k) == 0) == ((p0 & j) == 0);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const uint64_t o = buf[sb][(p0 + i) ^ j];
          v[i] = keep_max ? max(v[i], o) : min(v[i], o);
        }
        sb ^= 1;
      } else if (j >= 4) {
        const bool keep_max = ((p0 & k) == 0) == ((p0 & j) == 0);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const uint64_t o = __shfl_xor_sync(0xffffffffu, v[i], j >> 2);
          v[i] = keep_max ? max(v[i], o) : min(v[i], o);
        }
      } else {
        // Pairs (0, 2), (1, 3) for j == 2, (0, 1), (2, 3) for j == 1; with k == 2 the direction alternates.
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          if ((i & j) == 0) {
            const bool desc = ((p0 + i) & k) == 0;
            const uint64_t hi = max(v[i], v[i + j]), lo = min(v[i], v[i + j]);
            v[i] = desc ? hi : lo;
            v[i + j] = desc ? lo : hi;
          }
        }
      }
    }
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) output[p0 + i] = v[i];
  if (sorted != nullptr) {
#pragma unroll
    for (int i = 0; i < 4; ++i) sorted[p0 + i] = v[i];
  }
}

// Loads kTiles sorted 32-key tiles per warp (warp w holds tiles w, w + 16, ..., one key per lane) and leaves the 512
// largest keys in buf[1], in any order. With more than 512 live keys a radix select finds the 512th largest: digits
// come from the top, and after each histogram the bucket holding the boundary becomes the prefix, until that whole
// bucket is selected; then (key & mask) >= prefix selects exactly 512. Live keys are unique (the block index is in
// the low bits) and the zero padding is never selected then. Two histograms alternate, so a pass clears the next one
// and needs two barriers. Starts and ends with a barrier.
template <int kTiles>
__device__ __forceinline__ void QsaRadixSelectTop512(const uint64_t* input, int count, unsigned int (*hist)[256],
                                                     uint64_t (*buf)[qsa_topk::kTopK], int* s_state) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5, lane = tid & 31;
  uint64_t keys[kTiles];
#pragma unroll
  for (int t = 0; t < kTiles; ++t) {
    const int index = (warp + 16 * t) * 32 + lane;
    keys[t] = index < count ? input[index] : topk::kPaddingSortKey;
  }
  if (tid < 256) {
    hist[0][tid] = 0;
    hist[1][tid] = 0;
  }
  if (tid == 0) {
    s_state[3] = 0;
    s_state[2] = keys[1] != topk::kPaddingSortKey;  // key 512 is live
  }
  __syncthreads();
  if (s_state[2] == 0) {
    // At most 512 live keys, all in tiles 0..15: they are taken with the padding.
    buf[1][tid] = keys[0];
    __syncthreads();
    return;
  }
  uint64_t prefix = 0, mask = 0;
  int need = qsa_topk::kTopK;
  int b = 0;
  for (int shift = 56; shift >= 0; shift -= 8, b ^= 1) {
#pragma unroll
    for (int t = 0; t < kTiles; ++t) {
      const bool match = (keys[t] & mask) == prefix;
      const unsigned int digit = static_cast<unsigned int>(keys[t] >> shift) & 255u;
      // Matching keys of a sorted tile with the same digit are adjacent: one atomic per run, from its last lane.
      const unsigned int prev_digit = __shfl_up_sync(0xffffffffu, digit, 1);
      const unsigned int next_digit = __shfl_down_sync(0xffffffffu, digit, 1);
      const unsigned int matches = __ballot_sync(0xffffffffu, match);
      const bool prev_same = lane > 0 && ((matches >> (lane - 1)) & 1u) && prev_digit == digit;
      const bool next_same = lane < 31 && ((matches >> (lane + 1)) & 1u) && next_digit == digit;
      const unsigned int starts = __ballot_sync(0xffffffffu, match && !prev_same);
      if (match && !next_same) {
        const int start = 31 - __clz(starts & (0xffffffffu >> (31 - lane)));
        atomicAdd(&hist[b][digit], static_cast<unsigned int>(lane - start + 1));
      }
    }
    __syncthreads();
    if (warp == 0) {
      // Lane l owns digits 255 - 8l .. 248 - 8l, highest first: find the digit where the count from the top reaches
      // `need`.
      const uint4 hi = *reinterpret_cast<const uint4*>(&hist[b][252 - 8 * lane]);
      const uint4 lo = *reinterpret_cast<const uint4*>(&hist[b][248 - 8 * lane]);
      const unsigned int c[8] = {hi.w, hi.z, hi.y, hi.x, lo.w, lo.z, lo.y, lo.x};
      unsigned int sum = 0;
#pragma unroll
      for (int i = 0; i < 8; ++i) sum += c[i];
      unsigned int incl = sum;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const unsigned int up = __shfl_up_sync(0xffffffffu, incl, o);
        if (lane >= o) incl += up;
      }
      const unsigned int excl = incl - sum;
      if (excl < static_cast<unsigned int>(need) && incl >= static_cast<unsigned int>(need)) {
        unsigned int above = excl;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          if (above + c[i] >= static_cast<unsigned int>(need)) {
            s_state[0] = 255 - 8 * lane - i;
            s_state[1] = static_cast<int>(above);
            s_state[2] = static_cast<int>(c[i]);
            break;
          }
          above += c[i];
        }
      }
    } else if (tid >= 256) {
      hist[b ^ 1][tid - 256] = 0;
    }
    __syncthreads();
    need -= s_state[1];
    prefix |= static_cast<uint64_t>(s_state[0]) << shift;
    mask |= 255ull << shift;
    if (s_state[2] == need) break;
  }
  // Gather the selected keys with one atomic per warp.
  unsigned int ballots[kTiles];
  int total = 0;
#pragma unroll
  for (int t = 0; t < kTiles; ++t) {
    ballots[t] = __ballot_sync(0xffffffffu, (keys[t] & mask) >= prefix);
    total += __popc(ballots[t]);
  }
  int base = 0;
  if (lane == 0 && total > 0) base = atomicAdd(&s_state[3], total);
  base = __shfl_sync(0xffffffffu, base, 0);
#pragma unroll
  for (int t = 0; t < kTiles; ++t) {
    if ((ballots[t] >> lane) & 1u) buf[1][base + __popc(ballots[t] & ((1u << lane) - 1u))] = keys[t];
    base += __popc(ballots[t]);
  }
  __syncthreads();
}

// Same result as qsa_topk::QsaCompactTileTopKKernel (the top 512 keys of a 2048-key chunk, sorted descending), with
// less work: a radix select finds the 512th largest key, then only the selected keys are sorted.
// With `emit_rows`, the CTA of chunk 0 of a row whose live keys all fall in chunks 0 and 1 selects over both and
// emits the row; QsaFinalMergeAndEmitKernel skips it. A complete row (params.complete_row_blocks) has no keys: that CTA
// lists all of its blocks.
template <bool kTree>
__global__ void __launch_bounds__(qsa_topk::kThreads) QsaCompactRadixTopKKernel(
    const uint64_t* input_keys, uint64_t* output_keys, int input_stride, int output_stride, bool emit_rows,
    const int32_t* cumulative_sequence_lengths, const int32_t* past_sequence_lengths, const int64_t* position_ids,
    const int32_t* present_state_lengths, const int32_t* overflow_flags, int32_t* selected_indices,
    int32_t* selected_counts, PackedSparseAttentionIndexerParams params) {
  static_assert(qsa_topk::kChunkSize == 2048 && qsa_topk::kTopK == 512 && qsa_topk::kThreads == 512);
  onnxruntime::cuda::GridLaunchDependents();
  constexpr int kChunk = qsa_topk::kChunkSize;
  __shared__ __align__(16) unsigned int hist[2][256];
  __shared__ __align__(16) uint64_t buf[2][qsa_topk::kTopK];
  __shared__ int s_state[4];
  __shared__ QsaTreeRow tree_row;
  const int token = static_cast<int>(blockIdx.y);
  if (token >= QsaActiveTokens(params)) return;
  // Only the scoring kernel and the kernel of the tree rows can still run. They neither write the metadata nor touch the
  // outputs.
  QsaEmitMeta meta{};
  if (params.complete_row_blocks >= 0) {
    meta = QsaLoadEmitMeta(token, cumulative_sequence_lengths, past_sequence_lengths, position_ids,
                           present_state_lengths, overflow_flags, params);
    if (meta.block_count <= params.complete_row_blocks) {
      if constexpr (kTree) {
        onnxruntime::cuda::GridWait();
        if (blockIdx.x == 0) {
          QsaLoadTreeRow(params.tree_rows, token, &tree_row);
          __syncthreads();
          QsaEmitCompleteTreeRow(token, meta, tree_row, selected_indices, selected_counts, params);
        }
      } else {
        if (blockIdx.x == 0) QsaEmitCompleteRow(token, meta, selected_indices, selected_counts, params);
        onnxruntime::cuda::GridWait();
      }
      return;
    }
  }
  onnxruntime::cuda::GridWait();
  const int tid = static_cast<int>(threadIdx.x);
  const int chunk_start = static_cast<int>(blockIdx.x) * kChunk;
  const uint64_t* input = input_keys + static_cast<int64_t>(token) * input_stride + chunk_start;
  uint64_t* output = output_keys + static_cast<int64_t>(token) * output_stride + blockIdx.x * qsa_topk::kTopK;
  const bool first_chunk = emit_rows && blockIdx.x == 0;
  const uint64_t head = input[0];
  const uint64_t head1 = first_chunk && input_stride > kChunk ? input[kChunk] : topk::kPaddingSortKey;
  const uint64_t head2 = first_chunk && input_stride > 2 * kChunk ? input[2 * kChunk] : topk::kPaddingSortKey;
  if (head == topk::kPaddingSortKey) {
    output[tid] = topk::kPaddingSortKey;
    return;
  }
  const bool emit = first_chunk && head2 == topk::kPaddingSortKey;
  if (emit) {
    if (params.complete_row_blocks < 0) {
      meta = QsaLoadEmitMeta(token, cumulative_sequence_lengths, past_sequence_lengths, position_ids,
                             present_state_lengths, overflow_flags, params);
    }
    if constexpr (kTree) QsaLoadTreeRow(params.tree_rows, token, &tree_row);  // the selection below has the barrier
  }
  if (emit && head1 != topk::kPaddingSortKey) {
    QsaRadixSelectTop512<8>(input, min(2 * kChunk, input_stride - chunk_start), hist, buf, s_state);
  } else {
    QsaRadixSelectTop512<4>(input, min(kChunk, input_stride - chunk_start), hist, buf, s_state);
  }
  QsaBitonicSort512x4(buf, output, emit ? buf[1] : nullptr);
  if (emit) {
    __syncthreads();
    if constexpr (kTree) {
      QsaEmitTreeTopKRowMeta(buf[1], token, meta, tree_row, selected_indices, selected_counts, params);
    } else {
      QsaEmitTopKRowMeta(buf[1], token, meta, selected_indices, selected_counts, params);
    }
  }
}

// One block per query token. Emits the token indices of the highest scoring blocks followed by the
// causally visible tokens of the trailing incomplete block, and the exact active count. A request
// whose update step was rejected for exceeding state_capacity this call (overflow_flags[batch] set)
// always gets the safe empty result: indices stay -1 (already reset below) and count is 0. With `rows` only the tokens
// whose entry is nonzero.
__global__ void QsaSelectKernel(const float* block_scores, const int32_t* topk_indices,
                                const int32_t* cumulative_sequence_lengths,
                                const int32_t* past_sequence_lengths, const int64_t* position_ids,
                                const int32_t* present_state_lengths, const int32_t* overflow_flags,
                                int32_t* selected_indices, int32_t* selected_counts, const int32_t* rows,
                                PackedSparseAttentionIndexerParams params) {
  extern __shared__ float shared[];
  float* shared_value = shared;
  const bool use_fast_topk = params.block_topk <= kSaiFastTopKMax;
  const int shared_entries = use_fast_topk ? static_cast<int>(blockDim.x) * params.block_topk
                                           : static_cast<int>(blockDim.x);
  int* shared_index = reinterpret_cast<int*>(shared + shared_entries);

  for (int token = params.first_row + static_cast<int>(blockIdx.x); token < params.end_row;
       token += static_cast<int>(gridDim.x)) {
    if (rows != nullptr && rows[token] == 0) continue;
    int32_t* out_row = selected_indices + static_cast<int64_t>(token) * params.output_capacity;
    for (int p = static_cast<int>(threadIdx.x); p < params.output_capacity; p += static_cast<int>(blockDim.x)) {
      out_row[p] = -1;
    }
    __syncthreads();

    const int batch = PackedBatchOfToken(cumulative_sequence_lengths, params.batch_size, token);
    if (overflow_flags[batch] != 0) {
      if (threadIdx.x == 0) {
        selected_counts[token] = 0;
      }
      __syncthreads();
      continue;
    }

    const int key_len_after = present_state_lengths[batch * 2 + psai::kKeyStateLength];
    const int64_t abs_position =
        params.has_position_ids
            ? position_ids[token]
            : static_cast<int64_t>(past_sequence_lengths[batch]) + (token - cumulative_sequence_lengths[batch]);
    const int64_t causal_count = SaiCausalThreshold(abs_position, params.compress_ratio);
    const int64_t visible_64 = causal_count < key_len_after ? causal_count : static_cast<int64_t>(key_len_after);
    const int visible_block_count = static_cast<int>(visible_64 < 0 ? 0 : visible_64);
    const int selected = params.block_topk < visible_block_count ? params.block_topk : visible_block_count;

    const float* scores_row = block_scores + static_cast<int64_t>(token) * params.state_capacity;

    int emitted_blocks = selected;
    if (topk_indices != nullptr) {
      const int32_t* topk_row = topk_indices + static_cast<int64_t>(token) * params.state_capacity;
      for (int rank = 0; rank < selected; ++rank) {
        const int selected_block = topk_row[rank];
        for (int t = static_cast<int>(threadIdx.x); t < params.compress_ratio;
             t += static_cast<int>(blockDim.x)) {
          out_row[rank * params.compress_ratio + t] = selected_block * params.compress_ratio + t;
        }
      }
      __syncthreads();
    } else if (selected > 0 && use_fast_topk) {
      SaiBlockTopK(scores_row, visible_block_count, selected, shared_value, shared_index);
      for (int rank = 0; rank < selected; ++rank) {
        const int selected_block = shared_index[rank];
        for (int t = static_cast<int>(threadIdx.x); t < params.compress_ratio;
             t += static_cast<int>(blockDim.x)) {
          out_row[rank * params.compress_ratio + t] = selected_block * params.compress_ratio + t;
        }
      }
      __syncthreads();
    } else {
      float previous_score = 0.0f;
      int previous_index = -1;
      emitted_blocks = 0;
      for (int rank = 0; rank < selected; ++rank) {
        float best_value = 0.0f;
        int best_index = -1;
        SaiScanForNext(scores_row, visible_block_count, previous_score, previous_index, &best_value, &best_index);
        shared_value[threadIdx.x] = best_value;
        shared_index[threadIdx.x] = best_index;
        __syncthreads();
        SaiBlockArgMax(shared_value, shared_index);
        previous_index = shared_index[0];
        previous_score = shared_value[0];
        __syncthreads();
        if (previous_index < 0) {
          break;
        }
        for (int t = static_cast<int>(threadIdx.x); t < params.compress_ratio;
             t += static_cast<int>(blockDim.x)) {
          out_row[rank * params.compress_ratio + t] = previous_index * params.compress_ratio + t;
        }
        emitted_blocks = rank + 1;
        __syncthreads();
      }
    }

    // The trailing incomplete block is always causally visible in full up to this query's own
    // position; only its indices are needed (SparsePagedAttention reads the raw main cache).
    const int64_t block_start = static_cast<int64_t>(visible_block_count) * params.compress_ratio;
    const int64_t natural_tail = abs_position >= block_start ? (abs_position - block_start + 1) : 0;
    const int remaining_capacity = params.capacity - emitted_blocks * params.compress_ratio;
    const int64_t tail_count_64 = natural_tail < remaining_capacity ? natural_tail : remaining_capacity;
    const int tail_count = static_cast<int>(tail_count_64 < 0 ? 0 : tail_count_64);
    for (int t = static_cast<int>(threadIdx.x); t < tail_count; t += static_cast<int>(blockDim.x)) {
      out_row[emitted_blocks * params.compress_ratio + t] = static_cast<int32_t>(block_start + t);
    }
    if (threadIdx.x == 0) {
      selected_counts[token] = emitted_blocks * params.compress_ratio + tail_count;
    }
    __syncthreads();
  }
}

// One block per packed query token. Radix-selects a bounded candidate set, then sorts only that
// set. The output aliases the corresponding score row after all scores for that row have been read. With `rows` only
// the tokens whose entry is nonzero.
__global__ void QsaPartialTopKKernel(float* block_scores, const int32_t* cumulative_sequence_lengths,
                                     const int32_t* past_sequence_lengths, const int64_t* position_ids,
                                     const int32_t* present_state_lengths, const int32_t* overflow_flags,
                                     const int32_t* rows, PackedSparseAttentionIndexerParams params) {
  using Sort = cub::BlockRadixSort<uint64_t, kThreads, kBoundedTopKItemsPerThread>;
  __shared__ union {
    uint32_t histogram[256];
    typename Sort::TempStorage sort;
  } temp;
  __shared__ uint64_t selected_keys[kBoundedTopKMax];
  __shared__ int32_t equal_warp_offsets[kThreads / kWarpSize + 1];
  __shared__ uint32_t prefix;
  __shared__ int remaining;
  __shared__ int gathered;
  __shared__ int equal_seen;

  for (int token = params.first_row + static_cast<int>(blockIdx.x); token < params.end_row;
       token += static_cast<int>(gridDim.x)) {
    if (rows != nullptr && rows[token] == 0) continue;
    const int batch = PackedBatchOfToken(cumulative_sequence_lengths, params.batch_size, token);
    if (overflow_flags[batch] != 0) {
      continue;
    }
    const int key_len_after = present_state_lengths[batch * 2 + psai::kKeyStateLength];
    const int64_t abs_position =
        params.has_position_ids
            ? position_ids[token]
            : static_cast<int64_t>(past_sequence_lengths[batch]) + (token - cumulative_sequence_lengths[batch]);
    const int64_t causal_count = SaiCausalThreshold(abs_position, params.compress_ratio);
    const int64_t visible_64 = causal_count < key_len_after ? causal_count : static_cast<int64_t>(key_len_after);
    const int block_count = static_cast<int>(visible_64 < 0 ? 0 : visible_64);
    const int selected = min(params.block_topk, block_count);
    if (selected == 0) {
      continue;
    }
    float* scores = block_scores + static_cast<int64_t>(token) * params.state_capacity;

    if (threadIdx.x == 0) {
      prefix = 0;
      remaining = selected;
    }
    __syncthreads();

    for (int shift = 24; shift >= 0; shift -= 8) {
      for (int bucket = threadIdx.x; bucket < 256; bucket += blockDim.x) {
        temp.histogram[bucket] = 0;
      }
      __syncthreads();
      const uint32_t current_prefix = prefix;
      for (int index = threadIdx.x; index < block_count; index += blockDim.x) {
        const uint32_t score_key = static_cast<uint32_t>(topk::PackStableSortKey(scores[index], 0) >> 32);
        if (shift == 24 || (score_key >> (shift + 8)) == (current_prefix >> (shift + 8))) {
          const uint32_t b = (score_key >> shift) & 0xffu;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
          // __match_any_sync requires SM70+; older targets still compile and use per-thread atomics.
          const unsigned int active = __activemask();
          const unsigned int peers = __match_any_sync(active, b);
          if ((threadIdx.x & 31) == static_cast<unsigned int>(__ffs(peers) - 1)) {
            atomicAdd(&temp.histogram[b], static_cast<uint32_t>(__popc(peers)));
          }
#else
          atomicAdd(&temp.histogram[b], 1u);
#endif
        }
      }
      __syncthreads();
      if (threadIdx.x == 0) {
        int rank = remaining;
        for (int bucket = 255; bucket >= 0; --bucket) {
          const int count = static_cast<int>(temp.histogram[bucket]);
          if (rank > count) {
            rank -= count;
          } else {
            prefix |= static_cast<uint32_t>(bucket) << shift;
            remaining = rank;
            break;
          }
        }
      }
      __syncthreads();
    }

    if (threadIdx.x == 0) {
      gathered = 0;
    }
    __syncthreads();
    const uint32_t threshold = prefix;
    for (int index = threadIdx.x; index < block_count; index += blockDim.x) {
      const uint64_t key = topk::PackStableSortKey(scores[index], index);
      if (static_cast<uint32_t>(key >> 32) > threshold) {
        const int slot = atomicAdd(&gathered, 1);
        selected_keys[slot] = key;
      }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
      equal_seen = 0;
    }
    __syncthreads();
    for (int base = 0; base < block_count && equal_seen < remaining; base += blockDim.x) {
      const int index = base + static_cast<int>(threadIdx.x);
      const bool equal = index < block_count &&
                         static_cast<uint32_t>(topk::PackStableSortKey(scores[index], 0) >> 32) == threshold;
      const unsigned int warp_mask = __ballot_sync(0xffffffffu, equal);
      const int lane = static_cast<int>(threadIdx.x) % kWarpSize;
      const int warp = static_cast<int>(threadIdx.x) / kWarpSize;
      const int lane_rank = __popc(warp_mask & (lane == 0 ? 0u : (1u << lane) - 1u));
      if (lane == 0) {
        equal_warp_offsets[warp] = __popc(warp_mask);
      }
      __syncthreads();
      if (threadIdx.x == 0) {
        int tile_total = 0;
        for (int i = 0; i < kThreads / kWarpSize; ++i) {
          const int warp_count = equal_warp_offsets[i];
          equal_warp_offsets[i] = tile_total;
          tile_total += warp_count;
        }
        equal_warp_offsets[kThreads / kWarpSize] = tile_total;
      }
      __syncthreads();
      const int equal_rank = equal_seen + equal_warp_offsets[warp] + lane_rank;
      if (equal && equal_rank < remaining) {
        selected_keys[gathered + equal_rank] = topk::PackStableSortKey(scores[index], index);
      }
      __syncthreads();
      if (threadIdx.x == 0) {
        equal_seen += equal_warp_offsets[kThreads / kWarpSize];
      }
      __syncthreads();
    }

    uint64_t keys[kBoundedTopKItemsPerThread];
#pragma unroll
    for (int item = 0; item < kBoundedTopKItemsPerThread; ++item) {
      const int rank = threadIdx.x * kBoundedTopKItemsPerThread + item;
      keys[item] = rank < selected ? selected_keys[rank] : topk::kPaddingSortKey;
    }
    Sort(temp.sort).SortDescending(keys);
    int32_t* topk_row = reinterpret_cast<int32_t*>(scores);
#pragma unroll
    for (int item = 0; item < kBoundedTopKItemsPerThread; ++item) {
      const int rank = threadIdx.x * kBoundedTopKItemsPerThread + item;
      if (rank < selected) {
        topk_row[rank] = topk::UnpackStableSortIndex(keys[item]);
      }
    }
    __syncthreads();
  }
}

#include "contrib_ops/cuda/sparse/packed_sparse_attention_indexer_two_pass.cuh"

// ---------------------------------------------------------------------------------------------
// policy_mode = "csa"
// ---------------------------------------------------------------------------------------------

// One block per request: closes every new compression window (softmax-gated pool -> RMSNorm ->
// trailing RoPE -> append into fixed-capacity key_state) using the shared CsaWindowPlan helper,
// and publishes the raw overlap+leftover buffer. Reads only past_kv_buffer / past_gate_buffer /
// key / gate (never the present_* tensors), so it is correct whether or not present/past alias.
template <typename T>
__global__ void CsaUpdateStateKernel(const T* key, const T* gate, const T* key_norm_weight, const T* cos_cache,
                                     const T* sin_cache, const T* position_bias,
                                     const int32_t* cumulative_sequence_lengths,
                                     const int32_t* past_sequence_lengths, const T* past_kv_buffer,
                                     const T* past_gate_buffer, const int32_t* past_state_lengths,
                                     T* present_key_state, T* present_kv_buffer, T* present_gate_buffer,
                                     int32_t* present_state_lengths, int32_t* overflow_flags,
                                     PackedSparseAttentionIndexerParams params) {
  extern __shared__ float shared[];
  float* pooled = shared;
  float* reduction = shared + params.head_size;
  const int width = 2 * params.head_size;

  for (int b = static_cast<int>(blockIdx.x); b < params.batch_size; b += static_cast<int>(gridDim.x)) {
    const int req_start = cumulative_sequence_lengths[b];
    const int req_end = cumulative_sequence_lengths[b + 1];
    const int raw_key_len = past_state_lengths[b * 2 + psai::kKeyStateLength];
    const int raw_buf_len = past_state_lengths[b * 2 + psai::kBufferLength];
    const bool invalid_metadata =
        cumulative_sequence_lengths[0] != 0 ||
        cumulative_sequence_lengths[params.batch_size] != params.total_tokens ||
        req_start < 0 || req_end < req_start || req_end > params.total_tokens ||
        (params.state_only && (req_start != b || req_end != b + 1)) ||
        (params.state_only && overflow_flags[b] != 0) ||
        past_sequence_lengths[b] < 0 || raw_key_len < 0 || raw_key_len > params.state_capacity ||
        raw_buf_len < 0 || raw_buf_len > params.buffer_capacity;
    const int req_len = invalid_metadata ? 0 : req_end - req_start;
    const int old_key_len = min(max(raw_key_len, 0), params.state_capacity);
    const int old_buf_len = min(max(raw_buf_len, 0), params.buffer_capacity);

    psai::CsaWindowPlan plan;
    const bool plan_ok = psai::TryComputeCsaWindowPlan(old_buf_len, req_len, params.compress_ratio, plan);
    // plan_ok is always true here: old_buf_len is clamped into [0, buffer_capacity) ==
    // [0, 2 * compress_ratio) and req_len >= 0, which are exactly the documented preconditions.
    const int full_new_window_count = plan_ok ? static_cast<int>(plan.new_window_count) : 0;
    const int capacity_left_raw = params.state_capacity - old_key_len;
    const int capacity_left = capacity_left_raw > 0 ? capacity_left_raw : 0;
    // Reject (do not partially apply) a step that would need more than the fixed state_capacity:
    // no new windows are closed and the buffer is left exactly as it was, so a rejected step is a
    // deterministic no-op on state rather than a silent partial truncation.
    const bool rejected = invalid_metadata || full_new_window_count > capacity_left;
    const int new_window_count = rejected ? 0 : full_new_window_count;
    const int present_buffer_length =
        rejected ? old_buf_len
                 : (static_cast<int>(plan.present_buffer_length) < params.buffer_capacity
                        ? static_cast<int>(plan.present_buffer_length)
                        : params.buffer_capacity);
    const int present_buffer_start = rejected ? 0 : static_cast<int>(plan.present_buffer_start);
    const int overlap_length = static_cast<int>(plan.overlap_length);

    // Barrier: every thread has now read past_state_lengths / computed the plan (identically)
    // before any thread below writes present_state_lengths, which keeps this correct even if the
    // two tensors alias.
    __syncthreads();

    if (threadIdx.x == 0) {
      present_state_lengths[b * 2 + psai::kKeyStateLength] = old_key_len + new_window_count;
      present_state_lengths[b * 2 + psai::kBufferLength] = present_buffer_length;
      overflow_flags[b] = invalid_metadata ? psai::kStateStatusInvalidMetadata
                          : rejected       ? psai::kStateStatusCapacityOverflow
                                           : psai::kStateStatusOk;
    }

    for (int k = 0; k < new_window_count; ++k) {
      const bool has_previous = k >= 1 || overlap_length >= params.compress_ratio;
      const int previous_base = overlap_length + (k - 1) * params.compress_ratio;
      const int current_base = overlap_length + k * params.compress_ratio;

      for (int d = static_cast<int>(threadIdx.x); d < params.head_size; d += static_cast<int>(blockDim.x)) {
        float max_gate = SaiNegativeInfinity();
        if (has_previous) {
          for (int slot = 0; slot < params.compress_ratio; ++slot) {
            const int virtual_pos = previous_base + slot;
            const float value =
                (virtual_pos < old_buf_len
                     ? to_float<T>(past_gate_buffer[(static_cast<int64_t>(b) * params.buffer_capacity +
                                                     virtual_pos) *
                                                        width +
                                                    d])
                     : to_float<T>(gate[(static_cast<int64_t>(req_start) + (virtual_pos - old_buf_len)) * width +
                                        d])) +
                to_float<T>(position_bias[static_cast<int64_t>(slot) * width + d]);
            max_gate = fmaxf(max_gate, value);
          }
        }
        for (int slot = 0; slot < params.compress_ratio; ++slot) {
          const int virtual_pos = current_base + slot;
          const float value =
              (virtual_pos < old_buf_len
                   ? to_float<T>(past_gate_buffer[(static_cast<int64_t>(b) * params.buffer_capacity + virtual_pos) *
                                                      width +
                                                  params.head_size + d])
                   : to_float<T>(gate[(static_cast<int64_t>(req_start) + (virtual_pos - old_buf_len)) * width +
                                      params.head_size + d])) +
              to_float<T>(position_bias[static_cast<int64_t>(slot) * width + params.head_size + d]);
          max_gate = fmaxf(max_gate, value);
        }

        float denominator = 0.0f;
        float accumulator = 0.0f;
        if (has_previous) {
          for (int slot = 0; slot < params.compress_ratio; ++slot) {
            const int virtual_pos = previous_base + slot;
            const float logit =
                (virtual_pos < old_buf_len
                     ? to_float<T>(past_gate_buffer[(static_cast<int64_t>(b) * params.buffer_capacity +
                                                     virtual_pos) *
                                                        width +
                                                    d])
                     : to_float<T>(gate[(static_cast<int64_t>(req_start) + (virtual_pos - old_buf_len)) * width +
                                        d])) +
                to_float<T>(position_bias[static_cast<int64_t>(slot) * width + d]);
            const float weight = __expf(logit - max_gate);
            denominator += weight;
            accumulator +=
                weight *
                (virtual_pos < old_buf_len
                     ? to_float<T>(past_kv_buffer[(static_cast<int64_t>(b) * params.buffer_capacity +
                                                   virtual_pos) *
                                                      width +
                                                  d])
                     : to_float<T>(key[(static_cast<int64_t>(req_start) + (virtual_pos - old_buf_len)) * width +
                                       d]));
          }
        }
        for (int slot = 0; slot < params.compress_ratio; ++slot) {
          const int virtual_pos = current_base + slot;
          const float logit =
              (virtual_pos < old_buf_len
                   ? to_float<T>(past_gate_buffer[(static_cast<int64_t>(b) * params.buffer_capacity + virtual_pos) *
                                                      width +
                                                  params.head_size + d])
                   : to_float<T>(gate[(static_cast<int64_t>(req_start) + (virtual_pos - old_buf_len)) * width +
                                      params.head_size + d])) +
              to_float<T>(position_bias[static_cast<int64_t>(slot) * width + params.head_size + d]);
          const float weight = __expf(logit - max_gate);
          denominator += weight;
          accumulator +=
              weight * (virtual_pos < old_buf_len
                            ? to_float<T>(past_kv_buffer[(static_cast<int64_t>(b) * params.buffer_capacity +
                                                          virtual_pos) *
                                                             width +
                                                         params.head_size + d])
                            : to_float<T>(key[(static_cast<int64_t>(req_start) + (virtual_pos - old_buf_len)) *
                                                  width +
                                              params.head_size + d]));
        }
        pooled[d] = denominator > 0.0f ? accumulator / denominator : 0.0f;
      }
      __syncthreads();

      float sum_squares = 0.0f;
      for (int d = static_cast<int>(threadIdx.x); d < params.head_size; d += static_cast<int>(blockDim.x)) {
        sum_squares += pooled[d] * pooled[d];
      }
      sum_squares = SaiBlockSum(sum_squares, reduction);
      const float inverse_rms = rsqrtf(sum_squares / static_cast<float>(params.head_size) + params.epsilon);
      for (int d = static_cast<int>(threadIdx.x); d < params.head_size; d += static_cast<int>(blockDim.x)) {
        pooled[d] = pooled[d] * inverse_rms * to_float<T>(key_norm_weight[d]);
      }
      __syncthreads();

      const int entry = old_key_len + k;
      const int rope_position =
          SaiClampPosition(static_cast<int64_t>(entry) * params.compress_ratio, params.max_rotary_length);
      const int64_t cache_offset =
          (static_cast<int64_t>(params.cos_cache_batched ? b : 0) * params.max_rotary_length + rope_position) *
          params.rotary_width;
      const int64_t out_base = (static_cast<int64_t>(b) * params.state_capacity + entry) * params.head_size;
      for (int d = static_cast<int>(threadIdx.x); d < params.head_size; d += static_cast<int>(blockDim.x)) {
        present_key_state[out_base + d] = from_float<T>(SaiTrailingRope<T>(
            pooled, params.head_size, params.rotary_width, cos_cache + cache_offset, sin_cache + cache_offset, d));
      }
      __syncthreads();
    }

    // Publish the raw overlap+leftover buffer. Skipped entirely on overflow: present_kv_buffer /
    // present_gate_buffer already hold past_kv_buffer's / past_gate_buffer's contents unchanged
    // (from the baseline copy in the Launch function below), which is exactly the prior valid
    // buffer this rejected step must preserve.
    if (!rejected) {
      for (int t = static_cast<int>(threadIdx.x); t < present_buffer_length; t += static_cast<int>(blockDim.x)) {
        const int virtual_pos = present_buffer_start + t;
        const int64_t out_base = (static_cast<int64_t>(b) * params.buffer_capacity + t) * width;
        for (int c = 0; c < width; ++c) {
          const float key_value =
              virtual_pos < old_buf_len
                  ? to_float<T>(
                        past_kv_buffer[(static_cast<int64_t>(b) * params.buffer_capacity + virtual_pos) * width + c])
                  : to_float<T>(key[(static_cast<int64_t>(req_start) + (virtual_pos - old_buf_len)) * width + c]);
          const float gate_value =
              virtual_pos < old_buf_len
                  ? to_float<T>(past_gate_buffer[(static_cast<int64_t>(b) * params.buffer_capacity + virtual_pos) *
                                                     width +
                                                 c])
                  : to_float<T>(gate[(static_cast<int64_t>(req_start) + (virtual_pos - old_buf_len)) * width + c]);
          present_kv_buffer[out_base + c] = from_float<T>(key_value);
          present_gate_buffer[out_base + c] = from_float<T>(gate_value);
        }
      }
    }
    __syncthreads();
  }
}

// One block per (token, key_state slot). Also applies the causal mask so the selection kernel only
// has to read scores.
template <typename T>
__global__ void CsaScoreKernel(const T* present_key_state, const float* query_rotated, const T* head_weights,
                               const int32_t* cumulative_sequence_lengths, const int64_t* position_ids,
                               const int32_t* present_state_lengths, float* scores,
                               PackedSparseAttentionIndexerParams params) {
  extern __shared__ float reduction[];
  const int64_t total = static_cast<int64_t>(params.total_tokens) * params.state_capacity;
  for (int64_t work = blockIdx.x; work < total; work += gridDim.x) {
    const int token = static_cast<int>(work / params.state_capacity);
    const int entry = static_cast<int>(work % params.state_capacity);
    const int batch = PackedBatchOfToken(cumulative_sequence_lengths, params.batch_size, token);
    const int key_len_after = present_state_lengths[batch * 2 + psai::kKeyStateLength];

    if (entry >= key_len_after) {
      if (threadIdx.x == 0) {
        scores[work] = SaiNegativeInfinity();
      }
      continue;
    }
    const int64_t threshold = SaiCausalThreshold(position_ids[token], params.compress_ratio);
    if (static_cast<int64_t>(entry) >= threshold) {
      if (threadIdx.x == 0) {
        scores[work] = SaiNegativeInfinity();
      }
      continue;
    }

    const int64_t key_base = (static_cast<int64_t>(batch) * params.state_capacity + entry) * params.head_size;
    float total_score = 0.0f;
    for (int head = 0; head < params.num_heads; ++head) {
      const float* query_head =
          query_rotated + (static_cast<int64_t>(token) * params.num_heads + head) * params.head_size;
      float partial = 0.0f;
      for (int d = static_cast<int>(threadIdx.x); d < params.head_size; d += static_cast<int>(blockDim.x)) {
        partial += query_head[d] * to_float<T>(present_key_state[key_base + d]);
      }
      const float dot = SaiBlockSum(partial, reduction);
      if (threadIdx.x == 0) {
        total_score += fmaxf(dot, 0.0f) * to_float<T>(head_weights[static_cast<int64_t>(token) * params.num_heads +
                                                                   head]);
      }
      __syncthreads();
    }
    if (threadIdx.x == 0) {
      scores[work] = total_score * params.scale * params.head_weight_scale;
    }
    __syncthreads();
  }
}

// One block per query token. Selects the index_topk highest scoring, causally-visible compressed
// entries and the exact active count. A request whose update step was rejected for exceeding
// state_capacity this call (overflow_flags[batch] set) always gets the safe empty result: indices
// stay -1 (already reset below) and count is 0.
__global__ void CsaSelectKernel(const float* scores, const int32_t* cumulative_sequence_lengths,
                                const int64_t* position_ids, const int32_t* present_state_lengths,
                                const int32_t* overflow_flags, int32_t* selected_indices,
                                int32_t* selected_counts, PackedSparseAttentionIndexerParams params) {
  extern __shared__ float shared[];
  float* shared_value = shared;
  int* shared_index = reinterpret_cast<int*>(shared + blockDim.x);

  for (int token = static_cast<int>(blockIdx.x); token < params.total_tokens; token += static_cast<int>(gridDim.x)) {
    int32_t* out_row = selected_indices + static_cast<int64_t>(token) * params.output_capacity;
    for (int p = static_cast<int>(threadIdx.x); p < params.output_capacity; p += static_cast<int>(blockDim.x)) {
      out_row[p] = -1;
    }
    __syncthreads();

    const int batch = PackedBatchOfToken(cumulative_sequence_lengths, params.batch_size, token);
    if (overflow_flags[batch] != 0) {
      if (threadIdx.x == 0) {
        selected_counts[token] = 0;
      }
      __syncthreads();
      continue;
    }

    const int key_len_after = present_state_lengths[batch * 2 + psai::kKeyStateLength];
    const int64_t threshold = SaiCausalThreshold(position_ids[token], params.compress_ratio);
    const int64_t visible_64 = threshold < key_len_after ? threshold : static_cast<int64_t>(key_len_after);
    const int visible = static_cast<int>(visible_64 < 0 ? 0 : visible_64);
    const int selected = params.index_topk < visible ? params.index_topk : visible;

    const float* scores_row = scores + static_cast<int64_t>(token) * params.state_capacity;
    float previous_score = 0.0f;
    int previous_index = -1;
    int emitted = 0;
    for (int rank = 0; rank < selected; ++rank) {
      float best_value = 0.0f;
      int best_index = -1;
      SaiScanForNext(scores_row, visible, previous_score, previous_index, &best_value, &best_index);
      shared_value[threadIdx.x] = best_value;
      shared_index[threadIdx.x] = best_index;
      __syncthreads();
      SaiBlockArgMax(shared_value, shared_index);
      previous_index = shared_index[0];
      previous_score = shared_value[0];
      __syncthreads();
      if (previous_index < 0) {
        break;
      }
      if (threadIdx.x == 0) {
        out_row[rank] = previous_index;
      }
      emitted = rank + 1;
      __syncthreads();
    }
    if (threadIdx.x == 0) {
      selected_counts[token] = emitted;
    }
    __syncthreads();
  }
}

}  // namespace

namespace {
__global__ void ValidatePackedReuseKernel(const int32_t* cumulative_lengths, int32_t* indices,
                                          int32_t* counts, int32_t* status, int capacity, int32_t* overflow_flags,
                                          const int32_t* past_sequence_lengths, const int32_t* past_state_lengths,
                                          int batch_size, int state_capacity, int compress_ratio, bool is_qsa) {
  const int row = blockIdx.x;
  __shared__ bool valid;
  if (threadIdx.x == 0) {
    const int past = past_sequence_lengths[row];
    const int64_t state_offset = static_cast<int64_t>(row) * 2;
    const int key_length = past_state_lengths[state_offset];
    const int buffer_length = past_state_lengths[state_offset + 1];
    valid = cumulative_lengths[0] == 0 && cumulative_lengths[batch_size] == batch_size &&
            cumulative_lengths[row] == row && cumulative_lengths[row + 1] == row + 1 &&
            status[row] == 0 && counts[row] >= 0 && counts[row] <= capacity &&
            past >= 0 && key_length >= 0 && key_length <= state_capacity &&
            buffer_length >= 0 && buffer_length < (is_qsa ? compress_ratio : int64_t{2} * compress_ratio) &&
            (!is_qsa || (key_length == past / compress_ratio && buffer_length == past % compress_ratio)) &&
            (overflow_flags == nullptr || overflow_flags[row] == 0);
  }
  __syncthreads();
  if (valid) return;
  for (int64_t column = threadIdx.x; column < capacity; column += blockDim.x) {
    indices[static_cast<int64_t>(row) * capacity + column] = -1;
  }
  if (threadIdx.x == 0) {
    counts[row] = 0;
    if (status[row] == 0) status[row] = 1;
    if (overflow_flags != nullptr && overflow_flags[row] == 0) {
      overflow_flags[row] = psai::kStateStatusInvalidMetadata;
    }
  }
}

// ---------------------------------------------------------------------------------------------------------------------
// Speculative tree verification (QSA). A tree request (tree_parent_ids[first row] != -2) runs the ordinary selection
// with every row placed at the last committed position (past_sequence_length - 1), so each selected row holds the
// top-k of the committed blocks plus the committed trailing buffer. Each row then gets the selection of the linear
// sequence along its own ancestor path: every block that path closes is pooled (with the arithmetic of
// QsaUpdateStateKernel, starting from the committed trailing buffer, so each root closes its own block) and merged into
// the top-k in decreasing score order, the trailing tail follows the path, and path tokens are mapped to the cache rows
// the attention writes them to (committed length + row). With the geometry of UseHierarchicalQsaTopK,
// QsaTreePathBlocksKernel pools and scores the blocks next to the key-state update and the kernel that emits the
// selection merges them; for any other geometry QsaTreeFixupKernel rewrites the emitted selection. Rows keep the
// key-state update of the row order; compact capture rows hold every row's raw key, so a caller commits an accepted path
// by compacting the capture rows into path order, replaying the trailing buffer and re-pooling the blocks the path
// closed.
// ---------------------------------------------------------------------------------------------------------------------
constexpr int kQsaTreeMaxRows = QsaTreeRow::kMaxRows;

// The rows of a request that a path can hold, and with them the most blocks it can close: the committed trailing buffer
// (< compress_ratio rows) comes first.
__host__ __device__ __forceinline__ int QsaTreeMaxPathRows(const PackedSparseAttentionIndexerParams& params) {
  return params.total_tokens < kQsaTreeMaxRows ? params.total_tokens : kQsaTreeMaxRows;
}
__host__ __device__ __forceinline__ int QsaTreeMaxPathBlocks(const PackedSparseAttentionIndexerParams& params) {
  return (params.compress_ratio - 1 + QsaTreeMaxPathRows(params)) / params.compress_ratio;
}

// The dynamic shared memory of QsaTreeFixupKernel.
struct QsaTreeBuffers {
  float* reduction;      // [kThreads]
  float* pooled;         // [head_size]
  float* query;          // [num_heads, head_size], the rotated query of the row
  float* path_keys;      // [path blocks, head_size], the prepared keys of the blocks that the path closes
  float* window_scores;  // [path blocks]
  float* path_scores;    // [path blocks]
  int* retained;         // [block_topk]
  int* end;

  __host__ __device__ __forceinline__ QsaTreeBuffers(float* shared, const PackedSparseAttentionIndexerParams& params)
      : reduction(shared),
        pooled(reduction + kThreads),
        query(pooled + params.head_size),
        path_keys(query + params.num_heads * params.head_size),
        window_scores(path_keys + QsaTreeMaxPathBlocks(params) * params.head_size),
        path_scores(window_scores + QsaTreeMaxPathBlocks(params)),
        retained(reinterpret_cast<int*>(path_scores + QsaTreeMaxPathBlocks(params))),
        end(retained + params.block_topk) {}
};

size_t QsaTreeFixupSharedBytes(const PackedSparseAttentionIndexerParams& params) {
  float* const base = nullptr;
  return static_cast<size_t>(QsaTreeBuffers(base, params).end - reinterpret_cast<int*>(base)) * sizeof(float);
}

// `committed_buffer` is the past trailing buffer as it was before the key-state update (a snapshot when the past and
// present buffers alias).
template <typename T>
struct QsaTreeInputs {
  const T* query;
  const T* key;
  const T* query_norm_weight;
  const T* key_norm_weight;
  const T* cos_cache;
  const T* sin_cache;
  const int32_t* cumulative_sequence_lengths;
  const int32_t* past_sequence_lengths;
  const int64_t* position_ids;  // the rows' own positions
  const T* committed_buffer;
};

// The path of a row. Virtual position v: the committed trailing buffer first, then the rows of the path (root first).
struct QsaTreePath {
  tree_verify_device::TreeRowKind kind;  // kLinear also for a request that the key-state update rejects
  int batch;
  int past_length;
  int committed_blocks;
  int committed_rows;  // of the trailing buffer
  int length;          // virtual positions
  int blocks;          // that the path closes, the root's own block included
  const int* rows;     // [path rows] of the request, shared memory

  __device__ __forceinline__ int32_t CacheRow(int v, int compress_ratio) const {
    return v < committed_rows ? committed_blocks * compress_ratio + v : past_length + rows[v - committed_rows];
  }
};

// Writes the path from its root to `row` to `path` and returns its length, or -1 for a malformed tree: a replayed CUDA graph
// skips the eager host validation, so every row checks its request (at most 32 parents). One thread, `parents` and `path`
// in shared memory.
__device__ __forceinline__ int QsaTreeBuildPath(const int* parents, int request_length, int row, int* path) {
  if (tree_verify_device::TreeRowKindSerial(parents, 0, request_length) != tree_verify_device::TreeRowKind::kTree) {
    return -1;
  }
  int length = 0;
  for (int node = row; node >= 0; node = parents[node]) ++length;
  for (int node = row, i = length; node >= 0; node = parents[node]) path[--i] = node;
  return length;
}

// SaiBlockSum of the first `columns` values of every thread in one pass, with its additions in its order, so that the sums
// have the same bits. `shared` is [columns, kThreads].
template <int kMaxColumns>
__device__ __forceinline__ void QsaBlockSums(float (&values)[kMaxColumns], int columns, float (*shared)[kThreads]) {
  static_assert(kThreads == 4 * kWarpSize);
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid % kWarpSize;
#pragma unroll
  for (int c = 0; c < kMaxColumns; ++c) {
    if (c < columns) shared[c][tid] = values[c];
  }
  __syncthreads();
  for (int c = tid / kWarpSize; c < columns; c += kThreads / kWarpSize) {
    const float* v = shared[c] + lane;
    float sum = (v[0] + v[64]) + (v[32] + v[96]);
#pragma unroll
    for (int stride = 16; stride > 0; stride >>= 1) {
      const float other = __shfl_down_sync(0xffffffffu, sum, stride);
      if (lane < stride) sum += other;
    }
    if (lane == 0) shared[c][0] = sum;
  }
  __syncthreads();
#pragma unroll
  for (int c = 0; c < kMaxColumns; ++c) {
    if (c < columns) values[c] = shared[c][0];
  }
}

// One block per row, for the geometry of UseHierarchicalQsaTopK: the QsaTreeRow that the emitting kernel merges into the
// row's selection. It pools, normalizes and rotates the blocks that the path closes (QsaUpdateStateKernel's arithmetic),
// prepares the row's query itself (PackedRotateQueryKernel's arithmetic) and scores them as QsaScoreTileTopKMultiTokenKernel
// would, so it depends on no other kernel of the op and runs next to them. There is little to compute, so the kernel takes
// as long as its dependent device loads and barriers: after the metadata it loads everything at once.
template <typename T, typename TState>
__global__ void __launch_bounds__(kThreads) QsaTreePathBlocksKernel(QsaTreeInputs<T> in, QsaTreeRow* tree_rows,
                                                                    PackedSparseAttentionIndexerParams params) {
  constexpr int kHeads = kQwenNumHeads, kRatio = kQwenCompressRatio, kMaxBlocks = QsaTreeRow::kMaxBlocks;
  constexpr int kColumns = kHeads + kMaxBlocks;  // the heads of the query, then the path's blocks
  static_assert(kThreads == kQwenHeadSize);      // a thread per channel
  __shared__ float raw_keys[QsaTreeRow::kMaxLength][kThreads];
  __shared__ __align__(16) float vectors[kColumns][kThreads];
  __shared__ float sums[kColumns][kThreads];
  __shared__ int parents[kQsaTreeMaxRows];
  __shared__ int path_rows[kQsaTreeMaxRows];
  __shared__ int path_length;
  __shared__ uint64_t keys[kMaxBlocks];
  const int d = static_cast<int>(threadIdx.x);
  const int token = static_cast<int>(blockIdx.x);
  if (token >= params.total_tokens) return;
  QsaTreeRow* out = tree_rows + token;

  const int batch = PackedBatchOfToken(in.cumulative_sequence_lengths, params.batch_size, token);
  const int first_start = in.cumulative_sequence_lengths[0];
  const int last_end = in.cumulative_sequence_lengths[params.batch_size];
  const int request_start = in.cumulative_sequence_lengths[batch];
  const int request_end = in.cumulative_sequence_lengths[batch + 1];
  const int past_length = in.past_sequence_lengths[batch];
  const int64_t own_position = params.has_position_ids && in.position_ids != nullptr ? in.position_ids[token] : -1;
  T query[kHeads];
#pragma unroll
  for (int h = 0; h < kHeads; ++h) {
    query[h] = in.query[static_cast<int64_t>(token) * params.query_row_stride + h * kQwenHeadSize + d];
  }
  const T query_norm = in.query_norm_weight[d];
  const T key_norm = in.key_norm_weight[d];
  const int request_length = request_end - request_start;
  const int row = token - request_start;
  // The key-state update rejects such a request, which then has the empty selection whatever its row says.
  if (first_start != 0 || last_end != params.total_tokens || request_start < 0 || row < 0 || row >= request_length ||
      request_end > params.total_tokens || past_length < 0) {
    if (d == 0) out->kind = static_cast<int>(tree_verify_device::TreeRowKind::kLinear);
    return;
  }

  const int committed_rows = past_length % kRatio;
  const int tree_length = min(request_length, kQsaTreeMaxRows);
  const int raw_rows = committed_rows + tree_length;
  const int raw_blocks = raw_rows / kRatio;  // no path closes more
  const int rotary_width = params.rotary_width;
  const auto rope_row = [&](int64_t position) -> int64_t {
    return (static_cast<int64_t>(params.cos_cache_batched ? batch : 0) * params.max_rotary_length +
            SaiClampPosition(position, params.max_rotary_length)) *
           rotary_width;
  };
  const int parent = d < tree_length ? params.tree_parent_ids[request_start + d] : 0;
  T cosine[1 + kMaxBlocks], sine[1 + kMaxBlocks];  // of the query, then of the blocks
  if (d < rotary_width) {
    const int64_t query_rope =
        rope_row(in.position_ids != nullptr && params.has_position_ids ? own_position
                                                                       : static_cast<int64_t>(past_length) + row);
    cosine[0] = in.cos_cache[query_rope + d];
    sine[0] = in.sin_cache[query_rope + d];
#pragma unroll
    for (int k = 0; k < kMaxBlocks; ++k) {
      if (k < raw_blocks) {
        const int64_t block_rope = rope_row(static_cast<int64_t>(past_length / kRatio + k) * kRatio);
        cosine[1 + k] = in.cos_cache[block_rope + d];
        sine[1 + k] = in.sin_cache[block_rope + d];
      }
    }
  }
  constexpr int kPassRows = 12;  // enough for 8 rows
  for (int first = 0; first < raw_rows; first += kPassRows) {
    T raw[kPassRows];
#pragma unroll
    for (int u = 0; u < kPassRows; ++u) {
      const int v = first + u;
      if (v < committed_rows) {
        raw[u] = in.committed_buffer[(static_cast<int64_t>(batch) * params.buffer_capacity + v) * kQwenHeadSize + d];
      } else if (v < raw_rows) {
        raw[u] = in.key[(static_cast<int64_t>(request_start) + v - committed_rows) * params.key_row_stride + d];
      }
    }
#pragma unroll
    for (int u = 0; u < kPassRows; ++u) {
      if (first + u < raw_rows) raw_keys[first + u][d] = to_float<T>(raw[u]);
    }
  }
  if (d < tree_length) parents[d] = parent;
  __syncthreads();
  if (parents[0] == tree_verify::kLinearRowSentinel) {
    if (d == 0) out->kind = static_cast<int>(tree_verify_device::TreeRowKind::kLinear);
    return;
  }
  if (d == 0) path_length = QsaTreeBuildPath(parents, request_length, row, path_rows);
  __syncthreads();
  if (path_length < 0) {
    if (d == 0) out->kind = static_cast<int>(tree_verify_device::TreeRowKind::kInvalid);
    return;
  }
  QsaTreePath path{};
  path.past_length = past_length;
  path.committed_blocks = past_length / kRatio;
  path.committed_rows = committed_rows;
  path.length = committed_rows + path_length;
  path.blocks = path.length / kRatio;
  path.rows = path_rows;
  if (d == 0) {
    *reinterpret_cast<int4*>(out) =
        make_int4(static_cast<int>(tree_verify_device::TreeRowKind::kTree), path.blocks, path.length, 0);
  }
  if (d < path.length) out->cache_rows[d] = path.CacheRow(d, kRatio);
  if (path.blocks == 0) return;

  const int columns = kHeads + path.blocks;
  float value[kColumns], square[kColumns];
#pragma unroll
  for (int c = 0; c < kColumns; ++c) {
    if (c >= columns) continue;
    if (c < kHeads) {
      value[c] = to_float<T>(query[c]);
    } else {
      float sum = 0.0f;
#pragma unroll
      for (int t = 0; t < kRatio; ++t) {
        const int v = (c - kHeads) * kRatio + t;
        sum += raw_keys[v < committed_rows ? v : committed_rows + path_rows[v - committed_rows]][d];
      }
      value[c] = sum / static_cast<float>(kRatio);
    }
    square[c] = value[c] * value[c];
  }
  QsaBlockSums(square, columns, sums);
#pragma unroll
  for (int c = 0; c < kColumns; ++c) {
    if (c >= columns) continue;
    const float inverse_rms = rsqrtf(square[c] / static_cast<float>(kQwenHeadSize) + params.epsilon);
    vectors[c][d] = value[c] * inverse_rms * to_float<T>(c < kHeads ? query_norm : key_norm);
  }
  __syncthreads();
  const int half = rotary_width / 2;
#pragma unroll
  for (int c = 0; c < kColumns; ++c) {
    if (c >= columns) continue;
    float rotated = vectors[c][d];
    if (d < rotary_width) {
      const int rope = c < kHeads ? 0 : c - kHeads + 1;
      const float paired = d < half ? -vectors[c][d + half] : vectors[c][d - half];
      rotated = rotated * to_float<T>(cosine[rope]) + paired * to_float<T>(sine[rope]);
    }
    value[c] = c < kHeads ? rotated : to_float<TState>(from_float<TState>(rotated));
  }
  __syncthreads();
#pragma unroll
  for (int c = 0; c < kColumns; ++c) {
    if (c < columns) vectors[c][d] = value[c];
  }
  __syncthreads();

  const int lane = d % kWarpSize;
  for (int k = d / kWarpSize; k < path.blocks; k += kThreads / kWarpSize) {
    const float4 key_value = reinterpret_cast<const float4*>(vectors[kHeads + k])[lane];
    float total_score = 0.0f;
#pragma unroll
    for (int h = 0; h < kHeads; ++h) {
      const float4 qv = reinterpret_cast<const float4*>(vectors[h])[lane];
      float score = qv.x * key_value.x + qv.y * key_value.y + qv.z * key_value.z + qv.w * key_value.w;
      score = topk::WarpReduceSum(score);
      total_score += fmaxf(score, 0.0f);
    }
    if (lane == 0) {
      const float scaled_score = total_score * params.scale;
      keys[k] = topk::PackStableSortKey(scaled_score == 0.0f ? 0.0f : scaled_score, path.committed_blocks + k);
    }
  }
  __syncthreads();
  if (d == 0) {
    for (int k = 1; k < path.blocks; ++k) {
      const uint64_t key = keys[k];
      int i = k;
      for (; i > 0 && keys[i - 1] < key; --i) keys[i] = keys[i - 1];
      keys[i] = key;
    }
  }
  __syncthreads();
  if (d < path.blocks) out->keys[d] = keys[d];
}

__global__ void QsaTreeSelectionPositionsKernel(const int32_t* cumulative_sequence_lengths,
                                                const int32_t* past_sequence_lengths, const int64_t* position_ids,
                                                int64_t* selection_positions,
                                                PackedSparseAttentionIndexerParams params) {
  for (int token = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); token < params.total_tokens;
       token += static_cast<int>(gridDim.x * blockDim.x)) {
    const int batch = PackedBatchOfToken(cumulative_sequence_lengths, params.batch_size, token);
    selection_positions[token] = QsaTreeSelectionPosition(
        cumulative_sequence_lengths[batch], past_sequence_lengths[batch], position_ids, token, params);
  }
}

// Loads the rotated query of `token` and prepares the keys of the blocks that its path closes (QsaUpdateStateKernel's
// arithmetic) in shared memory. Ends with a block barrier unless the kind is not kTree.
template <typename T, typename TState>
__device__ __forceinline__ QsaTreePath QsaTreePoolPath(const QsaTreeInputs<T>& in, const float* query_rotated,
                                                       const int32_t* overflow_flags, const QsaTreeBuffers& mem,
                                                       int token, const PackedSparseAttentionIndexerParams& params) {
  __shared__ int parents[kQsaTreeMaxRows];
  __shared__ int path_rows[kQsaTreeMaxRows];
  __shared__ int path_length;
  const int cr = params.compress_ratio;
  const int head_size = params.head_size;
  const int tid = static_cast<int>(threadIdx.x);
  const int threads = static_cast<int>(blockDim.x);
  QsaTreePath path{};
  path.kind = tree_verify_device::TreeRowKind::kLinear;
  const int batch = PackedBatchOfToken(in.cumulative_sequence_lengths, params.batch_size, token);
  // The boundaries of a request that the update accepted are valid.
  if (overflow_flags[batch] != 0) return path;
  const int request_start = in.cumulative_sequence_lengths[batch];
  const int request_length = in.cumulative_sequence_lengths[batch + 1] - request_start;
  if (!QsaIsTreeRequest(request_start, params)) return path;
  if (tid < min(request_length, kQsaTreeMaxRows)) parents[tid] = params.tree_parent_ids[request_start + tid];
  const int query_size = params.num_heads * head_size;
  for (int i = tid; i < query_size; i += threads) {
    mem.query[i] = query_rotated[static_cast<int64_t>(token) * query_size + i];
  }
  __syncthreads();
  if (tid == 0) path_length = QsaTreeBuildPath(parents, request_length, token - request_start, path_rows);
  __syncthreads();
  path.kind = path_length < 0 ? tree_verify_device::TreeRowKind::kInvalid : tree_verify_device::TreeRowKind::kTree;
  if (path_length < 0) return path;
  path.batch = batch;
  path.past_length = in.past_sequence_lengths[batch];
  path.committed_blocks = path.past_length / cr;
  path.committed_rows = path.past_length % cr;
  path.length = path.committed_rows + path_length;  // path_length = depth + 1
  path.blocks = path.length / cr;
  path.rows = path_rows;
  const auto raw_row = [&](int v) -> const T* {
    return v < path.committed_rows
               ? in.committed_buffer + (static_cast<int64_t>(batch) * params.buffer_capacity + v) * head_size
               : in.key + (static_cast<int64_t>(request_start) + path_rows[v - path.committed_rows]) * params.key_row_stride;
  };
  for (int k = 0; k < path.blocks; ++k) {
    float sum_squares = 0.0f;
    for (int d = tid; d < head_size; d += threads) {
      float sum = 0.0f;
      for (int t = 0; t < cr; ++t) sum += to_float<T>(raw_row(k * cr + t)[d]);
      const float p = sum / static_cast<float>(cr);
      mem.pooled[d] = p;
      sum_squares += p * p;
    }
    sum_squares = SaiBlockSum(sum_squares, mem.reduction);
    const float inverse_rms = rsqrtf(sum_squares / static_cast<float>(head_size) + params.epsilon);
    for (int d = tid; d < head_size; d += threads) {
      mem.pooled[d] = mem.pooled[d] * inverse_rms * to_float<T>(in.key_norm_weight[d]);
    }
    __syncthreads();
    const int position =
        SaiClampPosition(static_cast<int64_t>(path.committed_blocks + k) * cr, params.max_rotary_length);
    const int64_t rope =
        (static_cast<int64_t>(params.cos_cache_batched ? batch : 0) * params.max_rotary_length + position) *
        params.rotary_width;
    for (int d = tid; d < head_size; d += threads) {
      const float rotated = SaiLeadingRope<T>(mem.pooled, params.rotary_width, in.cos_cache + rope, in.sin_cache + rope, d);
      mem.path_keys[k * head_size + d] = to_float<TState>(from_float<TState>(rotated));
    }
    __syncthreads();
  }
  return path;
}

// One block per row: rewrites the selection that the ordinary kernels emitted for the row of a tree request.
template <typename T, typename TState>
__global__ void __launch_bounds__(kThreads) QsaTreeFixupKernel(QsaTreeInputs<T> in, const float* query_rotated,
                                                               const int32_t* overflow_flags,
                                                               const TState* present_key_state,
                                                               int32_t* selected_indices, int32_t* selected_counts,
                                                               PackedSparseAttentionIndexerParams params) {
  const int cr = params.compress_ratio;
  const int head_size = params.head_size;
  const int num_heads = params.num_heads;
  extern __shared__ float shared[];
  const QsaTreeBuffers mem(shared, params);
  float* window_scores = mem.window_scores;
  float* path_scores = mem.path_scores;
  int* retained = mem.retained;
  __shared__ bool window_evicted[kQsaTreeMaxRows];
  __shared__ bool path_block_kept[kQsaTreeMaxRows];
  __shared__ int insert_position[kQsaTreeMaxRows];
  __shared__ int sorted_blocks[kQsaTreeMaxRows];
  __shared__ int sorted_positions[kQsaTreeMaxRows];
  __shared__ int shared_retained_count;
  __shared__ int kept_count;

  const int tid = static_cast<int>(threadIdx.x);
  const int threads = static_cast<int>(blockDim.x);
  const int token = static_cast<int>(blockIdx.x);
  onnxruntime::cuda::GridLaunchDependents();
  if (token >= params.total_tokens) return;
  const int old_count = selected_counts[token];
  const QsaTreePath path = QsaTreePoolPath<T, TState>(in, query_rotated, overflow_flags, mem, token, params);
  if (path.kind == tree_verify_device::TreeRowKind::kLinear) return;
  int32_t* out_row = selected_indices + static_cast<int64_t>(token) * params.output_capacity;
  if (path.kind != tree_verify_device::TreeRowKind::kTree) {
    for (int p = tid; p < old_count; p += threads) out_row[p] = -1;
    if (tid == 0) selected_counts[token] = 0;
    return;
  }

  // The ordinary selection at the last committed position: committed blocks in decreasing score order (ties by the
  // smaller entry), then the committed trailing buffer, which the tail below rewrites.
  const int emitted = min(old_count / cr, params.block_topk);
  for (int rank = tid; rank < emitted; rank += threads) retained[rank] = out_row[rank * cr] / cr;
  __syncthreads();
  const int path_blocks = path.blocks;
  int retained_count = emitted;
  if (path_blocks == 0) {
    // The committed blocks stay as they are.
    if (tid == 0) kept_count = 0;
    __syncthreads();
  } else {
    // The score of a committed block or of a path block, computed by one full warp; every lane returns it.
    const int lane = tid % kWarpSize;
    const int warp = tid / kWarpSize;
    const int warps = threads / kWarpSize;
    const auto warp_score = [&](int committed_entry, const float* path_key) -> float {
      const TState* committed_key =
          path_key == nullptr
              ? present_key_state +
                    (static_cast<int64_t>(path.batch) * params.state_capacity + committed_entry) * head_size
              : nullptr;
      float score = 0.0f;
      for (int head = 0; head < num_heads; ++head) {
        float partial = 0.0f;
        for (int d = lane; d < head_size; d += kWarpSize) {
          const float key_value = path_key != nullptr ? path_key[d] : to_float<TState>(committed_key[d]);
          partial += mem.query[head * head_size + d] * key_value;
        }
        score += fmaxf(topk::WarpReduceSum(partial), 0.0f);
      }
      return score * params.scale;
    };
    const auto retained_score = [&](int rank) -> float { return warp_score(retained[rank], nullptr); };

    // Only the last `excess` committed blocks can lose their top-k place to path blocks (excess <= path_blocks).
    const int excess = max(emitted + path_blocks - params.block_topk, 0);
    const int first_candidate = max(emitted - excess, 0);
    const int window = emitted - first_candidate;
    for (int c = warp; c < window + path_blocks; c += warps) {
      const bool committed = c < window;
      const float score =
          committed ? retained_score(first_candidate + c) : warp_score(0, mem.path_keys + (c - window) * head_size);
      if (lane == 0) {
        if (committed) {
          window_scores[c] = score;
        } else {
          path_scores[c - window] = score;
        }
      }
    }
    __syncthreads();
    if (tid == 0) {
      for (int c = 0; c < window; ++c) window_evicted[c] = false;
      for (int k = 0; k < path_blocks; ++k) path_block_kept[k] = true;
      // Candidates are ordered by rank: the window (decreasing score, ties by smaller entry), then the path blocks
      // (larger entries). Evicting the last minimum keeps the op's rule that ties go to the smaller entry index.
      for (int e = 0; e < excess; ++e) {
        int worst = -1;
        float worst_score = 0.0f;
        for (int c = 0; c < window + path_blocks; ++c) {
          const bool present = c < window ? !window_evicted[c] : path_block_kept[c - window];
          if (!present) continue;
          const float score = c < window ? window_scores[c] : path_scores[c - window];
          if (worst < 0 || score <= worst_score) {
            worst = c;
            worst_score = score;
          }
        }
        if (worst < window) {
          window_evicted[worst] = true;
        } else {
          path_block_kept[worst - window] = false;
        }
      }
      // Retained committed blocks keep their order.
      int count = first_candidate;
      for (int c = 0; c < window; ++c) {
        if (window_evicted[c]) continue;
        retained[count++] = retained[first_candidate + c];
      }
      shared_retained_count = count;
    }
    __syncthreads();
    retained_count = shared_retained_count;

    // Each kept path block goes after the retained blocks that score at least as high (a retained block has the smaller
    // entry, so it wins a tie): a binary search over the retained blocks, which are in decreasing score order.
    for (int k = warp; k < path_blocks; k += warps) {
      if (!path_block_kept[k]) continue;
      int lo = 0;
      int hi = retained_count;
      while (lo < hi) {
        const int mid = (lo + hi) / 2;
        if (retained_score(mid) >= path_scores[k]) {
          lo = mid + 1;
        } else {
          hi = mid;
        }
      }
      if (lane == 0) insert_position[k] = lo;
    }
    __syncthreads();
    if (tid == 0) {
      // Kept path blocks in decreasing score order (ties by the smaller entry, i.e. the earlier block).
      int count = 0;
      for (int k = 0; k < path_blocks; ++k) {
        if (!path_block_kept[k]) continue;
        int i = count++;
        while (i > 0 && path_scores[sorted_blocks[i - 1]] < path_scores[k]) {
          sorted_blocks[i] = sorted_blocks[i - 1];
          --i;
        }
        sorted_blocks[i] = k;
      }
      for (int i = 0; i < count; ++i) {
        const int position = insert_position[sorted_blocks[i]];
        sorted_positions[i] = i > 0 ? max(position, sorted_positions[i - 1]) : position;
      }
      kept_count = count;
    }
    __syncthreads();

    // Merge: retained block m moves past the path blocks inserted at or before it; sorted path block i lands after
    // sorted_positions[i] retained blocks and the i path blocks before it. The blocks in front of the first change are in
    // place, and without a kept path block no committed one was evicted.
    const int unchanged = kept_count > 0 ? min(sorted_positions[0], first_candidate) : retained_count;
    for (int m = unchanged + tid; m < retained_count; m += threads) {
      int shift = 0;
      while (shift < kept_count && sorted_positions[shift] <= m) ++shift;
      for (int t = 0; t < cr; ++t) out_row[(m + shift) * cr + t] = retained[m] * cr + t;
    }
    for (int i = tid; i < kept_count; i += threads) {
      for (int t = 0; t < cr; ++t) {
        out_row[(sorted_positions[i] + i) * cr + t] = path.CacheRow(sorted_blocks[i] * cr + t, cr);
      }
    }
  }
  // The trailing incomplete block along the path, capped by the row capacity like QsaSelectKernel.
  const int block_slots = retained_count + kept_count;
  const int tail_begin = path_blocks * cr;
  const int tail_count = min(path.length - tail_begin, max(params.capacity - block_slots * cr, 0));
  for (int t = tid; t < tail_count; t += threads) {
    out_row[block_slots * cr + t] = path.CacheRow(tail_begin + t, cr);
  }
  const int new_count = block_slots * cr + tail_count;
  for (int p = new_count + tid; p < old_count; p += threads) out_row[p] = -1;
  if (tid == 0) selected_counts[token] = new_count;
}
}  // namespace

Status LaunchValidatePackedIndexerReuse(cudaStream_t stream, const int32_t* cumulative_lengths,
                                        const int32_t* past_sequence_lengths, const int32_t* past_state_lengths,
                                        int32_t* indices, int32_t* counts, int32_t* status,
                                        int batch_size, int capacity, int state_capacity, int compress_ratio,
                                        bool is_qsa, int32_t* overflow_flags) {
  if (batch_size == 0) return Status::OK();
  ValidatePackedReuseKernel<<<batch_size, kThreads, 0, stream>>>(
      cumulative_lengths, indices, counts, status, capacity, overflow_flags, past_sequence_lengths,
      past_state_lengths, batch_size, state_capacity, compress_ratio, is_qsa);
  return CUDA_CALL(cudaGetLastError());
}

namespace {
// Whether a prompt chunk is scored in FP16 on the tensor cores first (see
// packed_sparse_attention_indexer_two_pass.cuh). It takes a while for the second pass to pay off, so short states keep
// the FP32 scorer. The tensor-core kernels need an image for sm_80 or later.
bool UseTwoPassQsaPrefill(const PackedSparseAttentionIndexerParams& params) {
  static const bool enabled = ParseEnvironmentVariableWithDefault<bool>("ORT_PACKED_SPARSE_INDEXER_TWO_PASS", true);
  static onnxruntime::cuda::CudaPerDeviceFlag sm80_image;
  return enabled && UseRaggedQsaPrefill(params) && params.batch_size == 1 && params.total_tokens >= 64 &&
         params.block_topk > kSaiFastTopKMax && params.block_topk <= kBoundedTopKMax &&
         params.state_capacity >= 4 * params.block_topk && sm80_image.Get([](int /*device*/) {
           return onnxruntime::cuda::KernelImagesAtLeast(80, QsaRaggedPrefillScoreTcKernel<float, true>);
         });
}

// Rows of the score matrix. The scores of a prompt chunk can need gigabytes (1 GiB for 4096 rows and the 65539 blocks of
// a 256K context), so the two-pass selection handles equal groups of rows, whole 16-row tiles of the scorer, whose scores
// need at most 288 MiB. A tile that needs more is a group of its own.
int QsaScoreMatrixRows(const PackedSparseAttentionIndexerParams& params) {
  if (!UseTwoPassQsaPrefill(params)) return params.total_tokens;
  constexpr int64_t kMaxScores = int64_t{288} * 1024 * 1024 / sizeof(float);
  const int64_t rows = params.total_tokens;
  const int64_t max_rows = std::max<int64_t>(kMaxScores / params.state_capacity / 16 * 16, 16);
  const int64_t groups = (rows + max_rows - 1) / max_rows;
  const int64_t group_rows = (rows + groups - 1) / groups;
  return static_cast<int>(std::min(rows, (group_rows + 15) / 16 * 16));
}

size_t GetQsaPackedSelectionWorkspaceFloatCount(const PackedSparseAttentionIndexerParams& params) {
  const size_t rows = static_cast<size_t>(params.total_tokens);
  const size_t query_count = rows * params.num_heads * params.head_size;
  if (UseHierarchicalQsaTopK(params)) {
    const size_t key_count = rows * GetHierarchicalTileCount(params) * kHierarchicalTopKTileBlocks;
    return query_count + 4 * key_count;
  }
  // The two-pass prompt selection keeps the largest key norm, a flag per row and, from a 16-byte boundary, the keys in
  // FP16 behind the scores.
  const size_t score_rows = static_cast<size_t>(QsaScoreMatrixRows(params));
  const size_t score_count = score_rows * static_cast<size_t>(std::max(params.state_capacity, 1));
  if (!UseTwoPassQsaPrefill(params)) return query_count + score_count;
  const size_t count =
      query_count + score_count + score_rows + 1 + 4 + static_cast<size_t>(params.state_capacity) * kQwenHeadSize / 2;
  // Large requests are rounded up to 64 MiB: an arena can then serve states of different capacities from one region.
  constexpr size_t kGranularity = size_t{64} * 1024 * 1024 / sizeof(float);
  return count > kGranularity ? (count + kGranularity - 1) / kGranularity * kGranularity : count;
}

// Offset, in floats, of a tree call's int64 selection positions: after the selection workspace, which can hold an odd
// number of floats (an odd row count times an odd state_capacity), rounded up to 8-byte alignment.
size_t QsaTreeSelectionPositionsOffset(const PackedSparseAttentionIndexerParams& params) {
  return (GetQsaPackedSelectionWorkspaceFloatCount(params) + 1) / 2 * 2;
}

// Offset, in floats, of a tree call's QsaTreeRow per row, which only the hierarchical selection uses; 16-byte aligned.
size_t QsaTreeRowsOffset(const PackedSparseAttentionIndexerParams& params) {
  return (QsaTreeSelectionPositionsOffset(params) + 2 * static_cast<size_t>(params.total_tokens) + 3) / 4 * 4;
}

// Offset, in floats, of a tree call's snapshot of the committed trailing buffer (used when past and present alias).
size_t QsaTreeCommittedBufferOffset(const PackedSparseAttentionIndexerParams& params) {
  const size_t row_floats = UseHierarchicalQsaTopK(params) ? sizeof(QsaTreeRow) / sizeof(float) : 0;
  return QsaTreeRowsOffset(params) + static_cast<size_t>(params.total_tokens) * row_floats;
}

size_t QsaTreeCommittedBufferElements(const PackedSparseAttentionIndexerParams& params) {
  return static_cast<size_t>(params.batch_size) * params.buffer_capacity * params.head_size;
}
}  // namespace

size_t GetQsaPackedWorkspaceFloatCount(const PackedSparseAttentionIndexerParams& params) {
  // A tree call also keeps one int64 selection position per row, what each path adds to the selection and a snapshot of the
  // committed trailing buffer (at most 4 bytes per element) after the selection workspace.
  return params.tree_verify ? QsaTreeCommittedBufferOffset(params) + QsaTreeCommittedBufferElements(params)
                            : GetQsaPackedSelectionWorkspaceFloatCount(params);
}

size_t GetCsaPackedWorkspaceFloatCount(const PackedSparseAttentionIndexerParams& params) {
  if (params.state_only) return 0;
  const size_t rows = static_cast<size_t>(params.total_tokens);
  return rows * params.num_heads * params.head_size + rows * static_cast<size_t>(std::max(params.state_capacity, 1));
}

namespace {
// `params` / `position_ids` drive the selection (the root position of every row of a tree request) and
// `rotate_params` / `rotate_positions` the query rotation (the rows' own positions). With `tree`, whose results the
// kernels that emit the selection find in params.tree_rows, the rotation also writes `selection_positions`
// (= position_ids) and QsaTreePathBlocksKernel fills `tree_rows`, on `lane` when there is one.
template <typename T>
struct QsaTreeLaunch {
  QsaTreeInputs<T> inputs;
  int64_t* selection_positions;
  QsaTreeRow* tree_rows;
  const QsaSideLane* lane;
};

template <typename T, typename TState>
Status LaunchQsaPackedSparseAttentionIndexerImpl(
    cudaStream_t stream, const PackedSparseAttentionIndexerParams& params, const T* query, const T* key,
    const T* query_norm_weight, const T* key_norm_weight, const T* cos_cache, const T* sin_cache,
    const int32_t* cumulative_sequence_lengths,
    const int32_t* past_sequence_lengths, const int64_t* position_ids, const TState* past_key_state,
    const T* past_kv_buffer, const int32_t* past_state_lengths, const int32_t* state_update_capture_count,
    bool state_update_active, int32_t* selected_indices,
    int32_t* selected_counts, TState* present_key_state, T* present_kv_buffer, int32_t* present_state_lengths,
    T* state_update, float* float_workspace, int32_t* overflow_flags, const QsaSideLane* side_lane,
    const PackedSparseAttentionIndexerParams& rotate_params, const int64_t* rotate_positions,
    const QsaTreeLaunch<T>* tree = nullptr) {
  if (params.batch_size > 0) {
    const int64_t key_state_elems =
        static_cast<int64_t>(params.batch_size) * params.state_capacity * params.head_size;
    if (key_state_elems > 0 && present_key_state != past_key_state) {
      ElementwiseCopyKernel<TState><<<SaiGridForElements(key_state_elems, kThreads), kThreads, 0, stream>>>(
          past_key_state, present_key_state, key_state_elems);
    }
    // QsaUpdateStateKernel writes both state lengths of every request and copies the buffer entries it does not
    // write, so the trailing buffer and the lengths need no copy kernels here.
  }

  if (params.batch_size == 0) {
    return CUDA_CALL(cudaGetLastError());
  }

  const size_t value_bytes = static_cast<size_t>(params.head_size) * sizeof(float);
  float* query_rotated = float_workspace;
  const auto launch_rotate = [&](cudaStream_t rotate_stream) -> Status {
    const int64_t rotate_rows = static_cast<int64_t>(params.total_tokens) * params.num_heads;
    const int rotate_blocks = static_cast<int>(std::min<int64_t>(rotate_rows, kSaiMaxGridDimX));
    if (tree != nullptr) {
      ORT_RETURN_IF_ERROR(ConfigureDynamicSharedMemory(
          PackedRotateQueryKernel<T, true, true>, value_bytes + kThreads * sizeof(float), "PackedRotateQueryKernel"));
      PackedRotateQueryKernel<T, true, true>
          <<<rotate_blocks, kThreads, value_bytes + kThreads * sizeof(float), rotate_stream>>>(
              query, query_norm_weight, cos_cache, sin_cache, cumulative_sequence_lengths, past_sequence_lengths,
              rotate_positions, query_rotated, rotate_params, tree->selection_positions);
      return Status::OK();
    }
    ORT_RETURN_IF_ERROR(ConfigureDynamicSharedMemory(
        PackedRotateQueryKernel<T, true>, value_bytes + kThreads * sizeof(float), "PackedRotateQueryKernel"));
    PackedRotateQueryKernel<T, true>
        <<<rotate_blocks, kThreads, value_bytes + kThreads * sizeof(float), rotate_stream>>>(
            query, query_norm_weight, cos_cache, sin_cache, cumulative_sequence_lengths, past_sequence_lengths,
            rotate_positions, query_rotated, rotate_params, nullptr);
    return Status::OK();
  };
  const auto launch_path_blocks = [&](cudaStream_t path_stream) {
    QsaTreePathBlocksKernel<T, TState><<<params.total_tokens, kThreads, 0, path_stream>>>(tree->inputs, tree->tree_rows,
                                                                                          rotate_params);
  };
  // The query rotation reads only the query, so on the side lane it runs next to the key-state update. The fork is
  // recorded before the update but the rotation is enqueued after it, so the update's cluster launches first. The path
  // blocks of a tree depend on neither and take a lane of their own. The guards join the lanes on early returns.
  struct LaneJoin {
    cudaStream_t stream;
    const QsaSideLane* lane = nullptr;
    ~LaneJoin() {
      if (lane != nullptr) static_cast<void>(cudaStreamWaitEvent(stream, lane->join, 0));
    }
  } lane_join{stream}, path_join{stream};
  const bool rotate_on_lane = side_lane != nullptr && side_lane->stream != nullptr && params.total_tokens > 0;
  if (rotate_on_lane) {
    ORT_RETURN_IF_ERROR(CUDA_CALL(cudaEventRecord(side_lane->fork, stream)));
  }
  const bool paths_on_lane = tree != nullptr && tree->lane != nullptr && tree->lane->stream != nullptr;
  if (paths_on_lane) ORT_RETURN_IF_ERROR(CUDA_CALL(cudaEventRecord(tree->lane->fork, stream)));

  const int state_blocks = static_cast<int>(std::min<int64_t>(params.batch_size, kSaiMaxGridDimX));
  if (params.total_tokens >= 4 * params.compress_ratio && params.compress_ratio > 0) {
    const int parallel_blocks =
        std::min<int>((params.total_tokens + params.compress_ratio - 1) / params.compress_ratio, 512);
    ORT_RETURN_IF_ERROR(ConfigureDynamicSharedMemory(
        QsaUpdateStateBlocksKernel<T, TState>, value_bytes + kThreads * sizeof(float), "QsaUpdateStateBlocksKernel"));
    QsaUpdateStateBlocksKernel<T, TState>
        <<<dim3(state_blocks, parallel_blocks), kThreads, value_bytes + kThreads * sizeof(float), stream>>>(
            key, key_norm_weight, cos_cache, sin_cache, cumulative_sequence_lengths, past_sequence_lengths,
            past_state_lengths, state_update_capture_count, state_update_active, present_key_state, state_update,
            params);
    ORT_RETURN_IF_ERROR(ConfigureDynamicSharedMemory(
        QsaUpdateStateKernel<T, TState, true>, 2 * value_bytes + kThreads * sizeof(float), "QsaUpdateStateKernel"));
    QsaUpdateStateKernel<T, TState, true>
        <<<state_blocks, kThreads, 2 * value_bytes + kThreads * sizeof(float), stream>>>(
            key, key_norm_weight, cos_cache, sin_cache, cumulative_sequence_lengths, past_sequence_lengths,
            past_kv_buffer, past_state_lengths, state_update_capture_count, state_update_active, present_key_state,
            present_kv_buffer, present_state_lengths, state_update, overflow_flags, params);
  } else {
    // Decode: form the newly closed blocks in parallel CTAs of one cluster per request when the device supports it.
    const int max_new_blocks =
        params.compress_ratio > 0 ? (params.compress_ratio - 1 + params.total_tokens) / params.compress_ratio : 0;
    const int cluster = 1 + max_new_blocks;
    static const bool cluster_enabled =
        ParseEnvironmentVariableWithDefault<int>("ORT_QSA_UPDATE_STATE_CLUSTER", 1) != 0;
    static onnxruntime::cuda::CudaPerDeviceFlag cluster_sm90_image;
    const bool cluster_supported = cluster_enabled && cluster_sm90_image.Get([](int device) {
      return onnxruntime::cuda::DeviceRunsSm90Kernels(device, QsaUpdateStateClusterKernel<T, TState>);
    });
    bool launched = false;
    if (cluster_supported && max_new_blocks >= 1 && cluster <= 8 &&
        static_cast<int64_t>(params.batch_size) * cluster <= kSaiMaxGridDimX) {
      ORT_RETURN_IF_ERROR(ConfigureDynamicSharedMemory(QsaUpdateStateClusterKernel<T, TState>,
                                                       2 * value_bytes + kThreads * sizeof(float),
                                                       "QsaUpdateStateClusterKernel"));
      cudaLaunchConfig_t config = {};
      config.gridDim = dim3(static_cast<unsigned int>(params.batch_size * cluster));
      config.blockDim = dim3(kThreads);
      config.dynamicSmemBytes = 2 * value_bytes + kThreads * sizeof(float);
      config.stream = stream;
      cudaLaunchAttribute attr[1];
      attr[0].id = cudaLaunchAttributeClusterDimension;
      attr[0].val.clusterDim.x = static_cast<unsigned int>(cluster);
      attr[0].val.clusterDim.y = 1;
      attr[0].val.clusterDim.z = 1;
      config.attrs = attr;
      config.numAttrs = 1;
      launched = cudaLaunchKernelEx(&config, QsaUpdateStateClusterKernel<T, TState>, key, key_norm_weight, cos_cache,
                                    sin_cache, cumulative_sequence_lengths, past_sequence_lengths, past_kv_buffer,
                                    past_state_lengths, state_update_capture_count, state_update_active,
                                    present_key_state, present_kv_buffer, present_state_lengths, state_update,
                                    overflow_flags, params) == cudaSuccess;
      if (!launched) static_cast<void>(cudaGetLastError());
    }
    if (!launched) {
      ORT_RETURN_IF_ERROR(ConfigureDynamicSharedMemory(
          QsaUpdateStateKernel<T, TState, false>, 2 * value_bytes + kThreads * sizeof(float), "QsaUpdateStateKernel"));
      QsaUpdateStateKernel<T, TState, false>
          <<<state_blocks, kThreads, 2 * value_bytes + kThreads * sizeof(float), stream>>>(
              key, key_norm_weight, cos_cache, sin_cache, cumulative_sequence_lengths, past_sequence_lengths,
              past_kv_buffer, past_state_lengths, state_update_capture_count, state_update_active, present_key_state,
              present_kv_buffer, present_state_lengths, state_update, overflow_flags, params);
    }
  }
  if (rotate_on_lane) {
    ORT_RETURN_IF_ERROR(CUDA_CALL(cudaStreamWaitEvent(side_lane->stream, side_lane->fork, 0)));
    lane_join.lane = side_lane;
    ORT_RETURN_IF_ERROR(launch_rotate(side_lane->stream));
    ORT_RETURN_IF_ERROR(CUDA_CALL(cudaEventRecord(side_lane->join, side_lane->stream)));
  }
  if (paths_on_lane) {
    ORT_RETURN_IF_ERROR(CUDA_CALL(cudaStreamWaitEvent(tree->lane->stream, tree->lane->fork, 0)));
    path_join.lane = tree->lane;
    launch_path_blocks(tree->lane->stream);
    ORT_RETURN_IF_ERROR(CUDA_CALL(cudaEventRecord(tree->lane->join, tree->lane->stream)));
  }

  if (params.total_tokens == 0) {
    return CUDA_CALL(cudaGetLastError());
  }

  float* selection_workspace =
      query_rotated + static_cast<int64_t>(params.total_tokens) * params.num_heads * params.head_size;
  const bool use_hierarchical_topk = UseHierarchicalQsaTopK(params);
  const bool use_ragged_prefill = UseRaggedQsaPrefill(params);
  float* block_scores = use_hierarchical_topk ? nullptr : selection_workspace;

  if (lane_join.lane != nullptr) {
    lane_join.lane = nullptr;
    ORT_RETURN_IF_ERROR(CUDA_CALL(cudaStreamWaitEvent(stream, side_lane->join, 0)));
  } else {
    ORT_RETURN_IF_ERROR(launch_rotate(stream));
  }
  if (tree != nullptr && !paths_on_lane) launch_path_blocks(stream);

  const int token_blocks = static_cast<int>(std::min<int64_t>(params.total_tokens, kSaiMaxGridDimX));
  if (use_hierarchical_topk) {
    const int tile_count = GetHierarchicalTileCount(params);
    const int key_stride = tile_count * kHierarchicalTopKTileBlocks;
    const size_t key_count = static_cast<size_t>(params.total_tokens) * key_stride;
    uint64_t* merge_input = reinterpret_cast<uint64_t*>(selection_workspace);
    uint64_t* merge_output = merge_input + key_count;
    const int64_t tile_work =
        static_cast<int64_t>(params.total_tokens) * std::min(tile_count, kHierarchicalScoreMaxBlocksPerRow);
    const bool compact_topk = UseCompactQsaTopK();
    static const bool qsa_multi_token_score =
        ParseEnvironmentVariableWithDefault<int>("ORT_QSA_SCORE_MULTI_TOKEN", 1) != 0;
    const int blocks_per_row = std::min(tile_count, kHierarchicalScoreMaxBlocksPerRow);
    const int64_t group_count = (params.total_tokens + 3) / 4;
    const auto emit = tree != nullptr ? QsaEmitHierarchicalTopKKernel<true> : QsaEmitHierarchicalTopKKernel<false>;
    if (qsa_multi_token_score && params.total_tokens >= 4 && blocks_per_row > 0 &&
        group_count * blocks_per_row <= kSaiMaxGridDimX) {
      QsaScoreTileTopKMultiTokenKernel<T, TState, 4><<<static_cast<int>(group_count * blocks_per_row),
                                                       256, 0, stream>>>(
          present_key_state, query_rotated, cumulative_sequence_lengths, past_sequence_lengths, position_ids,
          present_state_lengths, overflow_flags, merge_input, tile_count, compact_topk, params);
    } else {
      QsaScoreTileTopKKernel<T, TState><<<static_cast<int>(std::min<int64_t>(tile_work, kSaiMaxGridDimX)),
                                          kHierarchicalTileScoreThreads, 0, stream>>>(
          present_key_state, query_rotated, cumulative_sequence_lengths, past_sequence_lengths, position_ids,
          present_state_lengths, overflow_flags, merge_input, tile_count, compact_topk, params);
    }
    if (path_join.lane != nullptr) {
      path_join.lane = nullptr;
      ORT_RETURN_IF_ERROR(CUDA_CALL(cudaStreamWaitEvent(stream, tree->lane->join, 0)));
    }
    if (compact_topk) {
      // The projections behind the indexer can load their weights while these kernels run.
      static onnxruntime::cuda::CudaPerDeviceFlag topk_sm90_image;
      const bool overlap_topk = topk_sm90_image.Get([](int device) {
        return onnxruntime::cuda::DeviceRunsSm90Kernels(device, QsaCompactRadixTopKKernel<false>,
                                                        QsaFinalMergeAndEmitKernel<false>);
      });
      const int chunks = GetHierarchicalChunkCount(params);
      const int compact_stride = chunks * kBoundedTopKMax;
      const bool radix_compact = UseRadixQsaTopK();
      const bool emit_rows = radix_compact && chunks <= 64;
      if (radix_compact) {
        const auto compact = tree != nullptr ? QsaCompactRadixTopKKernel<true> : QsaCompactRadixTopKKernel<false>;
        ORT_RETURN_IF_ERROR(CUDA_CALL(onnxruntime::cuda::LaunchKernel(
            compact, dim3(chunks, params.total_tokens), dim3(qsa_topk::kThreads), stream, overlap_topk, merge_input,
            merge_output, key_stride, compact_stride, emit_rows, cumulative_sequence_lengths, past_sequence_lengths,
            position_ids, present_state_lengths, overflow_flags, selected_indices, selected_counts, params)));
      } else {
        qsa_topk::QsaCompactTileTopKKernel<<<dim3(chunks, params.total_tokens), qsa_topk::kThreads, 0, stream>>>(
            merge_input, merge_output, key_stride, compact_stride, params.active_rows);
      }
      std::swap(merge_input, merge_output);
      if (chunks <= 64) {
        const auto merge_and_emit =
            tree != nullptr ? QsaFinalMergeAndEmitKernel<true> : QsaFinalMergeAndEmitKernel<false>;
        ORT_RETURN_IF_ERROR(CUDA_CALL(onnxruntime::cuda::LaunchKernel(
            merge_and_emit, dim3(token_blocks), dim3(kBoundedTopKMax), stream, overlap_topk, merge_input,
            cumulative_sequence_lengths, past_sequence_lengths, position_ids, present_state_lengths, overflow_flags,
            compact_stride, chunks, selected_indices, selected_counts, params, emit_rows)));
      } else {
        for (int list_width = kBoundedTopKMax; list_width < compact_stride; list_width *= 2) {
          const int pairs_per_row = (compact_stride + 2 * list_width - 1) / (2 * list_width);
          const int64_t merge_work = static_cast<int64_t>(params.total_tokens) * pairs_per_row;
          QsaMergeTileTopKKernel<<<static_cast<int>(std::min<int64_t>(merge_work, kSaiMaxGridDimX)),
                                   kHierarchicalMergeThreads, 0, stream>>>(
              merge_input, merge_output, compact_stride, list_width, params.total_tokens);
          std::swap(merge_input, merge_output);
        }
        emit<<<token_blocks, kThreads, 0, stream>>>(
            merge_input, cumulative_sequence_lengths, past_sequence_lengths, position_ids, present_state_lengths,
            overflow_flags, compact_stride, selected_indices, selected_counts, params);
      }
      return CUDA_CALL(cudaGetLastError());
    } else {
      for (int list_width = kHierarchicalTopKTileBlocks; list_width < key_stride;) {
        if (2 * list_width < key_stride) {
          const int groups_per_row = (key_stride + 4 * list_width - 1) / (4 * list_width);
          const int64_t merge_work = static_cast<int64_t>(params.total_tokens) * groups_per_row;
          QsaMergeTwoLevelsTopKKernel<<<static_cast<int>(std::min<int64_t>(merge_work, kSaiMaxGridDimX)),
                                        kHierarchicalMergeThreads, 0, stream>>>(
              merge_input, merge_output, key_stride, list_width, params.total_tokens);
          list_width *= 4;
        } else {
          const int pairs_per_row = (key_stride + 2 * list_width - 1) / (2 * list_width);
          const int64_t merge_work = static_cast<int64_t>(params.total_tokens) * pairs_per_row;
          QsaMergeTileTopKKernel<<<static_cast<int>(std::min<int64_t>(merge_work, kSaiMaxGridDimX)),
                                   kHierarchicalMergeThreads, 0, stream>>>(
              merge_input, merge_output, key_stride, list_width, params.total_tokens);
          list_width *= 2;
        }
        std::swap(merge_input, merge_output);
      }
    }
    emit<<<token_blocks, kThreads, 0, stream>>>(
        merge_input, cumulative_sequence_lengths, past_sequence_lengths, position_ids, present_state_lengths,
        overflow_flags, key_stride, selected_indices, selected_counts, params);
    return CUDA_CALL(cudaGetLastError());
  }

  // Only the two-pass selection splits the chunk into groups of rows.
  const int score_rows = QsaScoreMatrixRows(params);
  PackedSparseAttentionIndexerParams group = params;
  for (group.first_row = 0; group.first_row < params.total_tokens; group.first_row = group.end_row) {
    group.end_row = std::min(group.first_row + score_rows, params.total_tokens);
    const int rows = group.end_row - group.first_row;
    const int row_blocks = static_cast<int>(std::min<int64_t>(rows, kSaiMaxGridDimX));
    // The groups share the score matrix, but the kernels index it by token.
    float* group_scores = block_scores - static_cast<int64_t>(group.first_row) * params.state_capacity;
    const int32_t* topk_rows = nullptr;  // the rows that QsaPartialTopKKernel still has to select, null for all
    if (use_ragged_prefill) {
      const dim3 tc_grid(static_cast<unsigned int>(std::min<int64_t>((rows + 15) / 16, kSaiMaxGridDimX)),
                         kPromptBlockShares);
      // The tensor-core scorer rounds query/key to BF16, which departs from the FP32 scoring contract of the op, so it
      // is opt-in (ORT_PACKED_SPARSE_INDEXER_TC_SCORE=1, default off) and only used when both the query and the key
      // state are already BF16; FP32/FP16 queries or key states always keep the exact scorer so their top-k selection
      // is not perturbed by BF16 rounding.
      static const bool tc_score =
          ParseEnvironmentVariableWithDefault<bool>("ORT_PACKED_SPARSE_INDEXER_TC_SCORE", false);
      static const bool warp_heads =
          ParseEnvironmentVariableWithDefault<bool>("ORT_PACKED_SPARSE_INDEXER_WARP_HEADS", true);
      constexpr bool bf16_compute =
          std::is_same<T, __nv_bfloat16>::value && std::is_same<TState, __nv_bfloat16>::value;
      if (bf16_compute && tc_score && params.batch_size == 1 && params.total_tokens >= 64) {
        static onnxruntime::cuda::CudaPerDeviceFlag tc_sm80_image;
        const bool tc_kernel_ready = tc_sm80_image.Get([](int /*device*/) {
          return onnxruntime::cuda::KernelImagesAtLeast(80, QsaRaggedPrefillScoreTcKernel<TState>);
        });
        if (tc_kernel_ready) {
          QsaRaggedPrefillScoreTcKernel<TState><<<tc_grid, 128, 0, stream>>>(
              present_key_state, query_rotated, cumulative_sequence_lengths, past_sequence_lengths, position_ids,
              present_state_lengths, overflow_flags, group_scores, group);
        } else if (warp_heads) {
          const int token_tile_blocks =
              static_cast<int>(std::min<int64_t>((params.total_tokens + 7) / 8, kSaiMaxGridDimX));
          QsaRaggedPrefillScoreKernel<T, TState, true>
              <<<token_tile_blocks, kHierarchicalTileBlocks * kWarpSize, 0, stream>>>(
                  present_key_state, query_rotated, cumulative_sequence_lengths, past_sequence_lengths, position_ids,
                  present_state_lengths, overflow_flags, block_scores, params);
        } else {
          QsaRaggedPrefillScoreKernel<T, TState><<<token_blocks, kHierarchicalScoreThreads, 0, stream>>>(
              present_key_state, query_rotated, cumulative_sequence_lengths, past_sequence_lengths, position_ids,
              present_state_lengths, overflow_flags, block_scores, params);
        }
      } else if (UseTwoPassQsaPrefill(params)) {
        float* max_key_norm = block_scores + static_cast<int64_t>(score_rows) * params.state_capacity;
        int32_t* exact_rows = reinterpret_cast<int32_t*>(max_key_norm) + 1;
        __half* half_keys = reinterpret_cast<__half*>(
            (reinterpret_cast<uintptr_t>(exact_rows + score_rows) + 15) & ~static_cast<uintptr_t>(15));
        if (group.first_row == 0) {
          CUDA_RETURN_IF_ERROR(cudaMemsetAsync(max_key_norm, 0, sizeof(float), stream));
          QsaPrepareKeysKernel<TState><<<48, 256, 0, stream>>>(present_key_state, present_state_lengths, half_keys,
                                                               max_key_norm);
        }
        QsaRaggedPrefillScoreTcKernel<TState, true><<<tc_grid, 128, 0, stream>>>(
            present_key_state, query_rotated, cumulative_sequence_lengths, past_sequence_lengths, position_ids,
            present_state_lengths, overflow_flags, group_scores, group, half_keys);
        QsaTwoPassTopKKernel<TState><<<row_blocks, kTwoPassThreads, 0, stream>>>(
            present_key_state, query_rotated, max_key_norm, cumulative_sequence_lengths, past_sequence_lengths,
            position_ids, present_state_lengths, overflow_flags, group_scores, exact_rows - group.first_row,
            selected_indices, selected_counts, group);
        topk_rows = exact_rows - group.first_row;
      } else if (warp_heads) {
        const int token_tile_blocks =
            static_cast<int>(std::min<int64_t>((params.total_tokens + 7) / 8, kSaiMaxGridDimX));
        QsaRaggedPrefillScoreKernel<T, TState, true>
            <<<token_tile_blocks, kHierarchicalTileBlocks * kWarpSize, 0, stream>>>(
                present_key_state, query_rotated, cumulative_sequence_lengths, past_sequence_lengths, position_ids,
                present_state_lengths, overflow_flags, block_scores, params);
      } else {
        QsaRaggedPrefillScoreKernel<T, TState><<<token_blocks, kHierarchicalScoreThreads, 0, stream>>>(
            present_key_state, query_rotated, cumulative_sequence_lengths, past_sequence_lengths, position_ids,
            present_state_lengths, overflow_flags, block_scores, params);
      }
    } else if (params.state_capacity > 0) {
      const int64_t score_work = static_cast<int64_t>(params.total_tokens) * params.state_capacity;
      const int score_blocks = static_cast<int>(std::min<int64_t>(score_work, kSaiMaxGridDimX));
      QsaBlockScoreKernel<T, TState><<<score_blocks, kThreads, kThreads * sizeof(float), stream>>>(
          present_key_state, query_rotated, cumulative_sequence_lengths, past_sequence_lengths, position_ids,
          present_state_lengths, block_scores, params);
    }

    const bool use_bounded_topk = params.block_topk > kSaiFastTopKMax && params.block_topk <= kBoundedTopKMax;
    int32_t* topk_indices = use_bounded_topk ? reinterpret_cast<int32_t*>(group_scores) : nullptr;
    if (use_bounded_topk) {
      QsaPartialTopKKernel<<<row_blocks, kThreads, 0, stream>>>(
          group_scores, cumulative_sequence_lengths, past_sequence_lengths, position_ids, present_state_lengths,
          overflow_flags, topk_rows, group);
    }
    const int topk_shared_entries =
        !use_bounded_topk && params.block_topk <= kSaiFastTopKMax ? kThreads * params.block_topk : kThreads;
    QsaSelectKernel<<<row_blocks, kThreads,
                      static_cast<size_t>(topk_shared_entries) * (sizeof(float) + sizeof(int)), stream>>>(
        group_scores, topk_indices, cumulative_sequence_lengths, past_sequence_lengths, position_ids,
        present_state_lengths, overflow_flags, selected_indices, selected_counts, topk_rows, group);
  }

  return CUDA_CALL(cudaGetLastError());
}

// The value of PackedSparseAttentionIndexerParams::complete_row_blocks. With `reserved_blocks` more blocks, a complete
// row still fits its budget.
int QsaCompleteRowBlocks(const PackedSparseAttentionIndexerParams& params, int reserved_blocks) {
  return UseHierarchicalQsaTopK(params) && UseRadixQsaTopK() && GetHierarchicalChunkCount(params) <= 64
             ? std::max(params.block_topk - reserved_blocks, -1)
             : -1;
}

}  // namespace

template <typename T, typename TState>
Status LaunchQsaPackedSparseAttentionIndexer(
    cudaStream_t stream, const PackedSparseAttentionIndexerParams& params, const T* query, const T* key,
    const T* query_norm_weight, const T* key_norm_weight, const T* cos_cache, const T* sin_cache,
    const int32_t* cumulative_sequence_lengths,
    const int32_t* past_sequence_lengths, const int64_t* position_ids, const TState* past_key_state,
    const T* past_kv_buffer, const int32_t* past_state_lengths, const int32_t* state_update_capture_count,
    bool state_update_active, int32_t* selected_indices,
    int32_t* selected_counts, TState* present_key_state, T* present_kv_buffer, int32_t* present_state_lengths,
    T* state_update, float* float_workspace, int32_t* overflow_flags, const QsaSideLane* side_lane,
    const int32_t* tree_parent_ids, const QsaSideLane* tree_lane) {
  // Linear requests (-2) of a tree call select at their own positions and skip the fixup, so a long prefill chunk of a
  // tree-capable graph selects exactly as a linear call.
  if (tree_parent_ids == nullptr || !params.tree_verify || params.total_tokens == 0 || params.batch_size == 0) {
    PackedSparseAttentionIndexerParams linear_params = params;
    linear_params.complete_row_blocks = QsaCompleteRowBlocks(params, 0);
    return LaunchQsaPackedSparseAttentionIndexerImpl<T, TState>(
        stream, linear_params, query, key, query_norm_weight, key_norm_weight, cos_cache, sin_cache,
        cumulative_sequence_lengths, past_sequence_lengths, position_ids, past_key_state, past_kv_buffer,
        past_state_lengths, state_update_capture_count, state_update_active, selected_indices, selected_counts,
        present_key_state, present_kv_buffer, present_state_lengths, state_update, float_workspace, overflow_flags,
        side_lane, params, position_ids);
  }
  int64_t* selection_positions = reinterpret_cast<int64_t*>(float_workspace + QsaTreeSelectionPositionsOffset(params));
  // The key-state update publishes present_kv_buffer; when it aliases past_kv_buffer, the paths read the committed
  // trailing buffer from a snapshot taken before the update.
  const T* committed_buffer = past_kv_buffer;
  if (past_kv_buffer != nullptr && static_cast<const T*>(present_kv_buffer) == past_kv_buffer) {
    T* snapshot = reinterpret_cast<T*>(float_workspace + QsaTreeCommittedBufferOffset(params));
    const int64_t buffer_elems = static_cast<int64_t>(QsaTreeCommittedBufferElements(params));
    if (buffer_elems > 0) {
      ElementwiseCopyKernel<T><<<SaiGridForElements(buffer_elems, kThreads), kThreads, 0, stream>>>(
          past_kv_buffer, snapshot, buffer_elems);
    }
    committed_buffer = snapshot;
  }
  PackedSparseAttentionIndexerParams tree_params = params;
  tree_params.tree_parent_ids = tree_parent_ids;
  PackedSparseAttentionIndexerParams select_params = tree_params;
  select_params.has_position_ids = true;
  // The path of a tree row adds blocks to the committed ones, which must still fit its budget.
  select_params.complete_row_blocks = QsaCompleteRowBlocks(params, QsaTreeMaxPathBlocks(params));
  QsaTreeLaunch<T> tree{};
  tree.inputs = {query, key,
                 query_norm_weight, key_norm_weight,
                 cos_cache, sin_cache,
                 cumulative_sequence_lengths, past_sequence_lengths,
                 position_ids, committed_buffer};
  tree.selection_positions = selection_positions;
  tree.lane = tree_lane;
  const bool merge_when_emitted = UseHierarchicalQsaTopK(params);
  if (merge_when_emitted) {
    tree.tree_rows = reinterpret_cast<QsaTreeRow*>(float_workspace + QsaTreeRowsOffset(params));
    select_params.tree_rows = tree.tree_rows;
  } else {
    QsaTreeSelectionPositionsKernel<<<SaiGridForElements(params.total_tokens, kThreads), kThreads, 0, stream>>>(
        cumulative_sequence_lengths, past_sequence_lengths, position_ids, selection_positions, tree_params);
  }
  ORT_RETURN_IF_ERROR((LaunchQsaPackedSparseAttentionIndexerImpl<T, TState>(
      stream, select_params, query, key, query_norm_weight, key_norm_weight, cos_cache, sin_cache,
      cumulative_sequence_lengths, past_sequence_lengths, selection_positions, past_key_state, past_kv_buffer,
      past_state_lengths, state_update_capture_count, state_update_active, selected_indices, selected_counts,
      present_key_state, present_kv_buffer, present_state_lengths, state_update, float_workspace, overflow_flags,
      side_lane, tree_params, position_ids, merge_when_emitted ? &tree : nullptr)));
  if (merge_when_emitted) return Status::OK();
  const size_t fixup_shared = QsaTreeFixupSharedBytes(params);
  ORT_RETURN_IF_ERROR(ConfigureTreeSharedMemory(QsaTreeFixupKernel<T, TState>, fixup_shared, "QsaTreeFixupKernel"));
  const float* query_rotated = float_workspace;
  QsaTreeFixupKernel<T, TState><<<params.total_tokens, kThreads, fixup_shared, stream>>>(
      tree.inputs, query_rotated, overflow_flags, present_key_state, selected_indices, selected_counts, select_params);
  return CUDA_CALL(cudaGetLastError());
}

template <typename T>
Status LaunchCsaPackedSparseAttentionIndexer(
    cudaStream_t stream, const PackedSparseAttentionIndexerParams& params, const T* query, const T* key,
    const T* query_norm_weight, const T* key_norm_weight, const T* cos_cache, const T* sin_cache, const T* gate,
    const T* position_bias,
    const T* head_weights, const int32_t* cumulative_sequence_lengths, const int32_t* past_sequence_lengths,
    const int64_t* position_ids, const T* past_key_state, const T* past_kv_buffer, const T* past_gate_buffer,
    const int32_t* past_state_lengths, int32_t* selected_indices, int32_t* selected_counts, T* present_key_state,
    T* present_kv_buffer, T* present_gate_buffer, int32_t* present_state_lengths, float* float_workspace,
    int32_t* overflow_flags) {
  if (params.batch_size > 0) {
    const int64_t key_state_elems =
        static_cast<int64_t>(params.batch_size) * params.state_capacity * params.head_size;
    if (key_state_elems > 0 && present_key_state != past_key_state) {
      ElementwiseCopyKernel<T><<<SaiGridForElements(key_state_elems, kThreads), kThreads, 0, stream>>>(
          past_key_state, present_key_state, key_state_elems);
    }
    const int64_t buffer_elems =
        static_cast<int64_t>(params.batch_size) * params.buffer_capacity * 2 * params.head_size;
    if (buffer_elems > 0) {
      if (present_kv_buffer != past_kv_buffer) {
        ElementwiseCopyKernel<T><<<SaiGridForElements(buffer_elems, kThreads), kThreads, 0, stream>>>(
            past_kv_buffer, present_kv_buffer, buffer_elems);
      }
      if (present_gate_buffer != past_gate_buffer) {
        ElementwiseCopyKernel<T><<<SaiGridForElements(buffer_elems, kThreads), kThreads, 0, stream>>>(
            past_gate_buffer, present_gate_buffer, buffer_elems);
      }
    }
    if (present_state_lengths != past_state_lengths) {
      const int64_t length_elems = static_cast<int64_t>(params.batch_size) * psai::kStateLengthColumns;
      ElementwiseCopyKernel<int32_t><<<SaiGridForElements(length_elems, kThreads), kThreads, 0, stream>>>(
          past_state_lengths, present_state_lengths, length_elems);
    }
  }

  if (params.batch_size == 0) {
    return CUDA_CALL(cudaGetLastError());
  }

  const size_t value_bytes = static_cast<size_t>(params.head_size) * sizeof(float);
  const int state_blocks = static_cast<int>(std::min<int64_t>(params.batch_size, kSaiMaxGridDimX));
  ORT_RETURN_IF_ERROR(ConfigureDynamicSharedMemory(
      CsaUpdateStateKernel<T>, value_bytes + kThreads * sizeof(float), "CsaUpdateStateKernel"));
  CsaUpdateStateKernel<T><<<state_blocks, kThreads, value_bytes + kThreads * sizeof(float), stream>>>(
      key, gate, key_norm_weight, cos_cache, sin_cache, position_bias, cumulative_sequence_lengths,
      past_sequence_lengths, past_kv_buffer, past_gate_buffer, past_state_lengths, present_key_state,
      present_kv_buffer, present_gate_buffer, present_state_lengths, overflow_flags, params);

  if (params.total_tokens == 0 || params.state_only) {
    return CUDA_CALL(cudaGetLastError());
  }

  float* query_rotated = float_workspace;
  float* scores = float_workspace + static_cast<int64_t>(params.total_tokens) * params.num_heads * params.head_size;

  const int64_t rotate_rows = static_cast<int64_t>(params.total_tokens) * params.num_heads;
  const int rotate_blocks = static_cast<int>(std::min<int64_t>(rotate_rows, kSaiMaxGridDimX));
  ORT_RETURN_IF_ERROR(ConfigureDynamicSharedMemory(
      PackedRotateQueryKernel<T, false>, value_bytes + kThreads * sizeof(float), "PackedRotateQueryKernel"));
  PackedRotateQueryKernel<T, false><<<rotate_blocks, kThreads, value_bytes + kThreads * sizeof(float), stream>>>(
      query, query_norm_weight, cos_cache, sin_cache, cumulative_sequence_lengths, past_sequence_lengths,
      position_ids, query_rotated, params);

  if (params.state_capacity > 0) {
    const int64_t score_work = static_cast<int64_t>(params.total_tokens) * params.state_capacity;
    const int score_blocks = static_cast<int>(std::min<int64_t>(score_work, kSaiMaxGridDimX));
    CsaScoreKernel<T><<<score_blocks, kThreads, kThreads * sizeof(float), stream>>>(
        present_key_state, query_rotated, head_weights, cumulative_sequence_lengths, position_ids,
        present_state_lengths, scores, params);
  }

  const int token_blocks = static_cast<int>(std::min<int64_t>(params.total_tokens, kSaiMaxGridDimX));
  CsaSelectKernel<<<token_blocks, kThreads, kThreads * (sizeof(float) + sizeof(int)), stream>>>(
      scores, cumulative_sequence_lengths, position_ids, present_state_lengths, overflow_flags, selected_indices,
      selected_counts, params);

  return CUDA_CALL(cudaGetLastError());
}

#define INSTANTIATE_QSA(T, TState)                                                                           \
  template Status LaunchQsaPackedSparseAttentionIndexer<T, TState>(                                          \
      cudaStream_t, const PackedSparseAttentionIndexerParams&, const T*, const T*, const T*, const T*,       \
      const T*, const T*, const int32_t*, const int32_t*, const int64_t*, const TState*, const T*,           \
      const int32_t*, const int32_t*, bool, int32_t*, int32_t*, TState*, T*, int32_t*, T*, float*, int32_t*, \
      const QsaSideLane*, const int32_t*, const QsaSideLane*);

#define INSTANTIATE_CSA(T)                                                                                        \
  template Status LaunchCsaPackedSparseAttentionIndexer<T>(                                                       \
      cudaStream_t, const PackedSparseAttentionIndexerParams&, const T*, const T*, const T*, const T*,            \
      const T*, const T*, const T*, const T*, const T*, const int32_t*, const int32_t*, const int64_t*, const T*, \
      const T*, const T*, const int32_t*, int32_t*, int32_t*, T*, T*, T*, int32_t*, float*, int32_t*);

INSTANTIATE_QSA(float, float)
INSTANTIATE_QSA(half, half)
INSTANTIATE_QSA(__nv_bfloat16, __nv_bfloat16)
INSTANTIATE_QSA(__nv_bfloat16, float)

INSTANTIATE_CSA(float)
INSTANTIATE_CSA(half)
INSTANTIATE_CSA(__nv_bfloat16)

#undef INSTANTIATE_QSA
#undef INSTANTIATE_CSA

}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
