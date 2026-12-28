// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <algorithm>
#include <cassert>
#include <cfloat>  // FLT_MAX
#include <cuda_fp16.h>
#if defined(USE_FP8_KV_CACHE) && !defined(DISABLE_FLOAT8_TYPES)
#include <cuda_fp8.h>
#endif
#include <limits>
#include <memory>
#include <type_traits>
#include "core/providers/cuda/cu_inc/common.cuh"
#include "core/providers/cuda/cu_inc/pdl.cuh"
#include "core/providers/cuda/cuda_common.h"
#include "core/providers/cuda/shared_inc/fpgeneric.h"
#include "core/platform/env_var_utils.h"
#include "contrib_ops/cuda/bert/attention_softmax.h"
#include "contrib_ops/cuda/utils/dump_cuda_tensor.h"
#include "contrib_ops/cuda/bert/flash_attention/flash_api.h"
#include "contrib_ops/cuda/bert/flash_attention/flash.h"
#include "contrib_ops/cuda/bert/cutlass_fmha/memory_efficient_attention.h"
#include "contrib_ops/cuda/bert/cudnn_fmha/cudnn_flash_attention.h"
#include "contrib_ops/cuda/bert/paged_attention_impl.h"
#include "contrib_ops/cuda/bert/paged_block_attention.h"
#include "contrib_ops/cuda/bert/paged_gqa_decode.h"
#include "contrib_ops/cuda/bert/tree_parent_ids_device.cuh"
#include "contrib_ops/cuda/bert/group_query_attention_qdq.cuh"
#include "contrib_ops/cuda/bert/kv_cache_codecs.cuh"
#include "contrib_ops/cuda/bert/xqa/xqa_paged_loader.h"
#include "core/providers/cuda/shared_inc/cuda_call.h"
#include "contrib_ops/cuda/bert/rotary_embedding_impl.h"
#include <cublas_v2.h>

using namespace onnxruntime::cuda;

namespace onnxruntime {
namespace contrib {
namespace cuda {

__global__ void SanitizeBlockTableKernel(const int32_t* block_table, int32_t* sanitized_block_table,
                                         size_t element_count, int num_blocks) {
  const size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index < element_count) {
    const int32_t block_id = block_table[index];
    sanitized_block_table[index] = block_id >= -1 && block_id < num_blocks ? block_id : -1;
  }
}

Status LaunchSanitizeBlockTable(const int32_t* block_table, int32_t* sanitized_block_table,
                                size_t element_count, int num_blocks, cudaStream_t stream) {
  if (element_count == 0) {
    return Status::OK();
  }

  if (element_count > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                           "block_table element count exceeds the CUDA kernel indexing limit.");
  }
  constexpr int kBlockThreads = 256;
  const size_t blocks = (element_count + kBlockThreads - 1) / kBlockThreads;
  SanitizeBlockTableKernel<<<static_cast<unsigned int>(blocks), kBlockThreads, 0, stream>>>(
      block_table, sanitized_block_table, element_count, num_blocks);
  return CUDA_CALL(cudaGetLastError());
}

__global__ void PrepareCudnnBlockTableKernel(
    const int32_t* block_table, int32_t* cudnn_block_table,
    const int32_t* cumulative_seqlens_kv, int32_t* cudnn_seqlens_kv,
    int32_t* sequence_validity, int batch_size,
    int max_num_blocks_per_seq, int block_size) {
  for (int batch = blockIdx.x; batch < batch_size; batch += gridDim.x) {
    const int row_offset = batch * max_num_blocks_per_seq;
    if (threadIdx.x == 0) {
      const int sequence_length =
          cumulative_seqlens_kv[batch + 1] - cumulative_seqlens_kv[batch];
      const int live_blocks = (sequence_length + block_size - 1) / block_size;
      const int last_block_tokens = sequence_length % block_size;
      int mapped_blocks = 0;
      int mapped_length = 0;
      for (int block = 0; block < live_blocks; ++block) {
        const int block_id = block_table[row_offset + block];
        if (block_id >= 0) {
          cudnn_block_table[row_offset + mapped_blocks++] = block_id;
          mapped_length +=
              block + 1 == live_blocks && last_block_tokens != 0
                  ? last_block_tokens
                  : block_size;
        }
      }
      for (int block = mapped_blocks; block < max_num_blocks_per_seq; ++block) {
        cudnn_block_table[row_offset + block] = 0;
      }
      cudnn_seqlens_kv[batch] = mapped_length;
      if (mapped_length == 0 && sequence_validity != nullptr) {
        sequence_validity[batch] = 0;
      }
    }
  }
}

Status LaunchPrepareCudnnBlockTable(
    const int32_t* block_table, int32_t* cudnn_block_table,
    const int32_t* cumulative_seqlens_kv, int32_t* cudnn_seqlens_kv,
    int32_t* sequence_validity, size_t element_count, int batch_size,
    int max_num_blocks_per_seq, int block_size,
    cudaStream_t stream) {
  ORT_RETURN_IF_NOT(
      element_count <= static_cast<size_t>(std::numeric_limits<int32_t>::max()),
      "block_table element count exceeds the CUDA kernel indexing limit.");
  if (element_count == 0) {
    return Status::OK();
  }
  constexpr int kMaxBlocks = 65535;
  const int blocks = std::min(batch_size, kMaxBlocks);
  PrepareCudnnBlockTableKernel<<<blocks, 1, 0, stream>>>(
      block_table, cudnn_block_table, cumulative_seqlens_kv,
      cudnn_seqlens_kv, sequence_validity, batch_size,
      max_num_blocks_per_seq, block_size);
  return CUDA_CALL(cudaGetLastError());
}

template <typename T>
__global__ void MaskInvalidSequenceOutputs(
    T* output, const int32_t* sequence_validity,
    const int32_t* cumulative_seqlens_q, int batch_size, int v_hidden_size) {
  for (int batch = blockIdx.x; batch < batch_size; batch += gridDim.x) {
    if (sequence_validity[batch] != 0) {
      continue;
    }

    const int64_t query_start = cumulative_seqlens_q[batch];
    const int64_t query_length = cumulative_seqlens_q[batch + 1] - query_start;
    const int64_t element_count = query_length * v_hidden_size;
    for (int64_t offset = threadIdx.x; offset < element_count; offset += blockDim.x) {
      output[query_start * v_hidden_size + offset] = static_cast<T>(0.0f);
    }
  }
}

template <typename T>
Status LaunchMaskInvalidSequenceOutputs(
    T* output, const int32_t* sequence_validity,
    const int32_t* cumulative_seqlens_q, int batch_size,
    int v_hidden_size, cudaStream_t stream) {
  constexpr int kBlockThreads = 256;
  constexpr int kMaxBlocks = 65535;
  if (batch_size > 0 && v_hidden_size > 0) {
    const int blocks = std::min(batch_size, kMaxBlocks);
    MaskInvalidSequenceOutputs<<<blocks, kBlockThreads, 0, stream>>>(
        output, sequence_validity, cumulative_seqlens_q, batch_size, v_hidden_size);
  }
  return CUDA_CALL(cudaGetLastError());
}

// Flags each sequence whose tree_parent_ids row violates the contract of tree_verify::ValidateTreeParentIdsHost.
// Eager runs reject such input on the host, but a replayed CUDA graph skips that check (each speculative step
// replays with a new draft tree). The slot resolvers then store no K/V for a flagged sequence and
// MaskInvalidTreeRowOutputs makes its output rows NaN. One warp per sequence.
__global__ void ClassifyTreeRowsKernel(const int32_t* tree_parent_ids, const int32_t* cumulative_seqlens_q,
                                       int32_t* tree_row_invalid, int batch_size, int token_count) {
  const int lane = threadIdx.x;
  for (int batch = blockIdx.x; batch < batch_size; batch += gridDim.x) {
    const int start = cumulative_seqlens_q[batch];
    const int end = cumulative_seqlens_q[batch + 1];
    bool invalid = false;
    // Like the host validator, leave out-of-range offsets to the sequence sanitizer.
    if (start >= 0 && end >= start && end <= token_count) {
      invalid = tree_verify_device::TreeRowKindWarp(tree_parent_ids, start, end - start, lane) ==
                tree_verify_device::TreeRowKind::kInvalid;
    }
    if (lane == 0) {
      tree_row_invalid[batch] = invalid ? 1 : 0;
    }
  }
}

Status LaunchClassifyTreeRows(const int32_t* tree_parent_ids, const int32_t* cumulative_seqlens_q,
                              int32_t* tree_row_invalid, int batch_size, int token_count, cudaStream_t stream) {
  if (batch_size <= 0) {
    return Status::OK();
  }
  constexpr int kMaxBlocks = 65535;
  ClassifyTreeRowsKernel<<<std::min(batch_size, kMaxBlocks), 32, 0, stream>>>(
      tree_parent_ids, cumulative_seqlens_q, tree_row_invalid, batch_size, token_count);
  return CUDA_CALL(cudaGetLastError());
}

template <typename T>
__global__ void MaskInvalidTreeRowOutputs(
    T* output, const int32_t* tree_row_invalid,
    const int32_t* cumulative_seqlens_q, int batch_size, int v_hidden_size) {
  const T nan_output = static_cast<T>(tree_verify_device::InvalidTreeRowOutput());
  for (int batch = blockIdx.x; batch < batch_size; batch += gridDim.x) {
    if (tree_row_invalid[batch] == 0) {
      continue;
    }

    const int64_t query_start = cumulative_seqlens_q[batch];
    const int64_t query_length = cumulative_seqlens_q[batch + 1] - query_start;
    const int64_t element_count = query_length * v_hidden_size;
    for (int64_t offset = threadIdx.x; offset < element_count; offset += blockDim.x) {
      output[query_start * v_hidden_size + offset] = nan_output;
    }
  }
}

template <typename T>
Status LaunchMaskInvalidTreeRowOutputs(
    T* output, const int32_t* tree_row_invalid,
    const int32_t* cumulative_seqlens_q, int batch_size,
    int v_hidden_size, cudaStream_t stream) {
  constexpr int kBlockThreads = 256;
  constexpr int kMaxBlocks = 65535;
  if (batch_size > 0 && v_hidden_size > 0) {
    const int blocks = std::min(batch_size, kMaxBlocks);
    MaskInvalidTreeRowOutputs<<<blocks, kBlockThreads, 0, stream>>>(
        output, tree_row_invalid, cumulative_seqlens_q, batch_size, v_hidden_size);
  }
  return CUDA_CALL(cudaGetLastError());
}

template Status LaunchMaskInvalidTreeRowOutputs<half>(half*, const int32_t*, const int32_t*, int, int, cudaStream_t);
template Status LaunchMaskInvalidTreeRowOutputs<BFloat16>(BFloat16*, const int32_t*, const int32_t*, int, int,
                                                          cudaStream_t);

template <typename T, int kVec>
__global__ void SigmoidOutputGateKernel(T* output, const T* gate, int64_t count, int64_t row_size,
                                        int64_t gate_stride) {
  using VecT = onnxruntime::cuda::aligned_vector<T, kVec>;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t v = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; v * kVec < count; v += stride) {
    VecT out = *reinterpret_cast<const VecT*>(output + v * kVec);
    const int64_t e = v * kVec;
    const int64_t gate_index = gate_stride == row_size ? e : (e / row_size) * gate_stride + e % row_size;
    const VecT g = *reinterpret_cast<const VecT*>(gate + gate_index);
#pragma unroll
    for (int i = 0; i < kVec; ++i) {
      const float s = static_cast<float>(static_cast<T>(1.0f / (1.0f + __expf(-static_cast<float>(g.val[i])))));
      out.val[i] = static_cast<T>(static_cast<float>(out.val[i]) * s);
    }
    *reinterpret_cast<VecT*>(output + v * kVec) = out;
  }
}

// `gate` rows are gate_stride elements apart (row_size when the gate is its own tensor).
template <typename T>
Status LaunchSigmoidOutputGate(T* output, const T* gate, int64_t count, int64_t row_size, int64_t gate_stride,
                               cudaStream_t stream) {
  if (count <= 0) {
    return Status::OK();
  }
  constexpr int kThreads = 256;
  const bool vectorized = count % 8 == 0 && row_size % 8 == 0 && gate_stride % 8 == 0 &&
                          reinterpret_cast<uintptr_t>(output) % 16 == 0 && reinterpret_cast<uintptr_t>(gate) % 16 == 0;
  const int64_t vecs = vectorized ? count / 8 : count;
  const int blocks = static_cast<int>(std::min<int64_t>((vecs + kThreads - 1) / kThreads, 65535));
  if (vectorized) {
    SigmoidOutputGateKernel<T, 8><<<blocks, kThreads, 0, stream>>>(output, gate, count, row_size, gate_stride);
  } else {
    SigmoidOutputGateKernel<T, 1><<<blocks, kThreads, 0, stream>>>(output, gate, count, row_size, gate_stride);
  }
  return CUDA_CALL(cudaGetLastError());
}

template Status LaunchSigmoidOutputGate<half>(half*, const half*, int64_t, int64_t, int64_t, cudaStream_t);
template Status LaunchSigmoidOutputGate<BFloat16>(BFloat16*, const BFloat16*, int64_t, int64_t, int64_t,
                                                  cudaStream_t);

////////// Quantized paged KV cache helpers
//
// Symmetric, zero-point-free quantization with the same numerics GroupQueryAttention uses
// (group_query_attention_qdq.cuh): INT8 rounds to nearest and clamps to [-128, 127]; FP8 E4M3
// clamps to +/-448 and lets the hardware convert. The paged layout
// [num_blocks, block_size, kv_num_heads, head_size] makes the scale index trivial: the innermost
// (kv_head, channel) pair is exactly the PER_CHANNEL scale index, and it is layout-independent,
// which is why the (kv_num_heads, 1, head_size) scale shape can be reused verbatim from GQA.

constexpr int kPagedInt8Min = -128;
constexpr int kPagedInt8Max = 127;
constexpr float kPagedFp8E4M3Max = 448.0f;

// True when the cache element type stores a quantized value that must be scaled on read/write.
template <typename TCACHE>
struct IsQuantizedCache : std::false_type {};
template <>
struct IsQuantizedCache<int8_t> : std::true_type {};
#ifdef USE_INT4_KV_CACHE
template <>
struct IsQuantizedCache<uint8_t> : std::true_type {};
#endif
#if defined(USE_FP8_KV_CACHE) && !defined(DISABLE_FLOAT8_TYPES)
template <>
struct IsQuantizedCache<Float8E4M3FN> : std::true_type {};
#endif

// PER_CHANNEL uses the flattened kv-hidden channel_index; PER_TENSOR uses scale[0].
__device__ __forceinline__ float GetCacheScale(const float* __restrict__ scale, const int channel_index,
                                               const bool per_channel) {
  if (scale == nullptr) {
    return 1.0f;
  }
  return per_channel ? scale[channel_index] : scale[0];
}

template <typename T, typename TCACHE>
__device__ __forceinline__ TCACHE QuantizeToCache(const T value, const float scale) {
  if constexpr (std::is_same<TCACHE, int8_t>::value) {
    const float scaled = scale == 0.0f ? 0.0f : static_cast<float>(value) / scale;
    const float clamped = fminf(static_cast<float>(kPagedInt8Max), fmaxf(static_cast<float>(kPagedInt8Min), scaled));
    return static_cast<int8_t>(__float2int_rn(clamped));
#if defined(USE_FP8_KV_CACHE) && !defined(DISABLE_FLOAT8_TYPES)
  } else if constexpr (std::is_same<TCACHE, Float8E4M3FN>::value) {
    const float v = scale == 0.0f ? 0.0f : static_cast<float>(value) / scale;
    return Float8E4M3FN(fmaxf(-kPagedFp8E4M3Max, fminf(kPagedFp8E4M3Max, v)));
#endif
  } else {
    return static_cast<TCACHE>(value);
  }
}

template <typename T, typename TCACHE>
__device__ __forceinline__ T DequantizeFromCache(const TCACHE value, const float scale) {
  if constexpr (std::is_same<TCACHE, int8_t>::value) {
    return static_cast<T>(static_cast<float>(value) * scale);
#if defined(USE_FP8_KV_CACHE) && !defined(DISABLE_FLOAT8_TYPES)
  } else if constexpr (std::is_same<TCACHE, Float8E4M3FN>::value) {
    return static_cast<T>(value.ToFloat() * scale);
#endif
  } else {
    return static_cast<T>(value);
  }
}

template <typename TCACHE>
__device__ __forceinline__ float ReadPagedCache(const TCACHE* cache, int64_t logical_index) {
  if constexpr (std::is_same_v<TCACHE, uint8_t>) {
    const uint8_t packed = cache[logical_index / 2];
    return static_cast<float>(((packed >> ((logical_index & 1) * 4)) & 15) + kInt4Min);
  } else {
    return DequantizeFromCache<float, TCACHE>(cache[logical_index], 1.0f);
  }
}

////////// Auxiliary Kernels

template <typename T>
__global__ void UnpackQKVCumulative(const T* packed_qkv, T* unpacked_qkv, const int token_count, const int num_heads,
                                    const int kv_num_heads, const int head_size) {
  const int tid = threadIdx.x + blockIdx.x * blockDim.x;
  if (tid >= token_count * (num_heads + 2 * kv_num_heads) * head_size) {
    return;
  }
  const int q_hidden_size = num_heads * head_size;
  const int kv_hidden_size = kv_num_heads * head_size;
  const int in_seq_stride = q_hidden_size + 2 * kv_hidden_size;

  int packed_i;
  if (tid < token_count * q_hidden_size) {
    const int token_id = tid / q_hidden_size;
    const int offset = tid % q_hidden_size;
    packed_i = token_id * in_seq_stride + offset;
  } else if (tid < token_count * (q_hidden_size + kv_hidden_size)) {
    const int id = tid - token_count * q_hidden_size;
    const int token_id = id / kv_hidden_size;
    const int offset = id % kv_hidden_size;
    packed_i = token_id * in_seq_stride + q_hidden_size + offset;
  } else if (tid < token_count * (q_hidden_size + 2 * kv_hidden_size)) {
    const int id = tid - token_count * (q_hidden_size + kv_hidden_size);
    const int token_id = id / kv_hidden_size;
    const int offset = id % kv_hidden_size;
    packed_i = token_id * in_seq_stride + q_hidden_size + kv_hidden_size + offset;
  }
  unpacked_qkv[tid] = packed_qkv[packed_i];
}

// Since QKV is unpacked into a single workspace buffer, this is similar to a transpose
template <typename T>
Status LaunchUnpackQKVCumulative(const T* packed_qkv, T* unpacked_qkv, const int token_count, const int num_heads,
                                 const int kv_num_heads, const int head_size, cudaStream_t stream,
                                 const int max_threads_per_block) {
  const int threads = max_threads_per_block;
  const int blocks = (token_count * (num_heads + 2 * kv_num_heads) * head_size + threads - 1) / threads;
  UnpackQKVCumulative<T><<<blocks, threads, 0, stream>>>(packed_qkv, unpacked_qkv, token_count, num_heads, kv_num_heads,
                                                         head_size);
  return CUDA_CALL(cudaGetLastError());
}

template <typename T>
__global__ void UnpackV(const T* input, T* output, const int token_count, const int hidden_size,
                        const int packed_seq_stride) {
  const int tid = threadIdx.x + blockIdx.x * blockDim.x;
  if (tid < token_count * hidden_size) {
    int offset = tid % hidden_size;
    int token_id = tid / hidden_size;
    int packed_i = token_id * packed_seq_stride + offset;
    output[tid] = input[packed_i];
  }
}

template <typename T>
Status LaunchUnpackCumulative(const T* input, T* output, const int token_count, const int hidden_size,
                              const int packed_seq_stride, cudaStream_t stream, const int max_threads_per_block) {
  const int threads = std::min(max_threads_per_block, token_count * hidden_size);
  const int blocks = (token_count * hidden_size + threads - 1) / threads;
  UnpackV<T><<<blocks, threads, 0, stream>>>(input, output, token_count, hidden_size, packed_seq_stride);
  return CUDA_CALL(cudaGetLastError());
}

// Fused per-head RMSNorm (QK-Norm) + rotary embedding over the unpadded TxNxH layout.
//
// Both transformations are pure prologue work on Q and K, so fusing them keeps a single read of the
// (possibly packed) input and a single write of the workspace, and it keeps the whole prologue
// independent of which attention backend runs afterwards. Order matters: QK-Norm is applied to the
// raw projection *before* RoPE, matching the reference implementations (and GroupQueryAttention's
// UnpackRoPEAppend), so the value that lands in the paged KV cache is normalized-then-rotated K.
//
// Set norm_weight == nullptr to skip normalization, and rotary_embedding_dim == 0 to skip rotary
// (the kernel then degenerates to an unpack/copy). At least one of the two must be enabled,
// otherwise the caller should not launch this kernel at all.
//
// `rotary_offset` is the first channel of the head that RoPE covers: the rotated span is
// [rotary_offset, rotary_offset + rotary_embedding_dim) and every channel outside it is copied
// through. rotary_offset == 0 is the shipped prefix-RoPE behavior; absorbed MLA rotates only the
// k_pe suffix and passes rotary_offset == kv_lora_rank.
//
// blockDim.x is the smallest power of two >= head_size so the reduction tree is exact; threads with
// h >= head_size participate in the reduction (contributing 0) but perform no global access.
//
// The grid is indexed by *global token*, not by (sequence position, sequence): the owning sequence
// is recovered from cumulative_seqlens_q with a binary search. That keeps the launch exactly
// token_count * num_heads blocks for any raggedness -- there is no per-sequence padding to skip --
// and, more importantly, it removes the last dependence of the prologue on a host-computed
// max_query_len, which could only be obtained with a device-to-host synchronization
// (docs/contrib_ops/cuda/paged_attention.md section 4.7).
// Optional second tensor of a merged Q + K prologue launch, and an optional per-channel scale folded into the first
// tensor's output (the XQA PER_CHANNEL K fold).
template <typename T>
struct QkPrologueExtra {
  T* output2 = nullptr;
  const T* input2 = nullptr;
  const T* norm_weight2 = nullptr;
  int split_heads = INT_MAX;
  int3 in_strides2 = {0, 0, 0};
  int3 out_strides2 = {0, 0, 0};
  const float* fold_scale = nullptr;  // [kv_heads, head_size]
  int fold_count = 0;                 // kv_heads * head_size
  int fold_group = 1;                 // query heads per kv head
  float fold_attention_scale = 1.0f;
  float* fold_norm_out = nullptr;
  // fold_scale / the norm weights are constant initializers: read them before waiting for the query's producer.
  bool fold_scale_constant = false;
  bool norm_weight_constant = false;
  // The sequence lengths, the block table and the tree are inputs of the operator, not the output of a kernel it launches. No
  // kernel that lets the next one start early writes such integers, so they are complete when any kernel behind their writer
  // starts, and positions and cache slots can be looked up before waiting for the query's producer.
  bool metadata_complete = false;
  // Optional store of the second tensor (K) and of V into the paged cache, replacing ReshapeAndCache (derived slots
  // only). cache_kind: 0 = off, 1 = int8 quantization, 2 = copy into a cache of type T. Heads >= v_split_heads (after
  // the K heads) are V heads: they read value_input and are only stored.
  int cache_kind = 0;
  void* key_cache = nullptr;
  void* value_cache = nullptr;
  const float* k_cache_scale = nullptr;
  const float* v_cache_scale = nullptr;
  bool k_per_channel = false;
  bool v_per_channel = false;
  const T* value_input = nullptr;
  int value_seq_stride = 0;
  int v_split_heads = INT_MAX;
  int kv_hidden_size = 0;
  const int* block_table = nullptr;
  const int* sequence_validity = nullptr;
  const int* tree_row_invalid = nullptr;
  int max_num_blocks_per_seq = 0;
  int block_size = 0;
  int64_t num_slots = 0;
};

// Cache slot of token position s of sequence b, as DerivedSlotResolver computes it; -1 = do not store.
template <typename T>
__device__ __forceinline__ int64_t PrologueCacheSlot(const QkPrologueExtra<T>& extra, const int32_t* past_seqlens,
                                                     const int b, const int s) {
  if ((extra.sequence_validity != nullptr && extra.sequence_validity[b] == 0) ||
      (extra.tree_row_invalid != nullptr && extra.tree_row_invalid[b] != 0)) {
    return -1;
  }
  const int position = past_seqlens[b] + s;
  const int block_idx_in_seq = position / extra.block_size;
  if (position < 0 || block_idx_in_seq >= extra.max_num_blocks_per_seq) {
    return -1;
  }
  const int block_id = extra.block_table[b * extra.max_num_blocks_per_seq + block_idx_in_seq];
  if (block_id < 0) {
    return -1;
  }
  const int64_t slot = static_cast<int64_t>(block_id) * extra.block_size + position % extra.block_size;
  return slot < extra.num_slots ? slot : -1;
}

template <typename T>
__device__ __forceinline__ void PrologueStoreCache(void* cache, const int cache_kind, const int64_t index,
                                                   const T value, const float* scale, const int channel,
                                                   const bool per_channel) {
  if (cache_kind == 1) {
    const float sc = scale == nullptr ? 1.0f : (per_channel ? scale[channel] : scale[0]);
    const float scaled = sc == 0.0f ? 0.0f : static_cast<float>(value) / sc;
    const float clamped = fminf(127.0f, fmaxf(-128.0f, scaled));
    reinterpret_cast<int8_t*>(cache)[index] = static_cast<int8_t>(__float2int_rn(clamped));
  } else {
    reinterpret_cast<T*>(cache)[index] = value;
  }
}

// Power of two just above max_abs, the max |k_scale| (see PagedScaleNormalizerKernel for the derivation).
__device__ __forceinline__ float PagedPow2Normalizer(const float m, const float attention_scale) {
  const int headroom = 126 - ilogbf(fmaxf(attention_scale, 1.0f));
  const int exponent = max(min(ilogbf(m) + 1, headroom), -126);
  return m > 0.0f ? ldexpf(1.0f, exponent) : 1.0f;
}

// The per-channel K-scale fold factor of lane h of Q head n: scale / the power of two just above max|scale| (as
// PagedScaleNormalizerKernel computes it); *norm receives that normalizer. Block-wide: every thread must call it.
template <typename T>
__device__ __forceinline__ float QkPrologueFold(const QkPrologueExtra<T>& extra, int n, int h, int head_size,
                                                float* norm) {
  __shared__ float fold_max[32];
  float m = 0.0f;
  for (int i = h; i < extra.fold_count; i += blockDim.x) {
    const float v = fabsf(extra.fold_scale[i]);
    m = fmaxf(m, isfinite(v) ? v : 0.0f);
  }
  for (int offset = 16; offset > 0; offset >>= 1) {
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, offset));
  }
  if ((h & 31) == 0) {
    fold_max[h >> 5] = m;
  }
  __syncthreads();
  m = 0.0f;
  for (int w = 0; w < static_cast<int>((blockDim.x + 31) >> 5); ++w) {
    m = fmaxf(m, fold_max[w]);
  }
  *norm = PagedPow2Normalizer(m, extra.fold_attention_scale);
  return h < head_size ? extra.fold_scale[(n / extra.fold_group) * head_size + h] / *norm : 1.0f;
}

template <typename T>
__global__ void QkNormRotaryTNH(T* output,                            // TxNxH
                                const T* input,                       // TxNxH
                                const T* cos_cache,                   // Mx(H/2)
                                const T* sin_cache,                   // Mx(H/2)
                                const int rotary_cache_length,        // M (0 = unchecked legacy)
                                const int32_t* past_seqlens,          // B
                                const int32_t* cumulative_seqlens_q,  // B+1
                                const T* norm_weight,                 // H, or nullptr
                                const float epsilon,
                                const int batch_size,
                                const int head_size,
                                const int rotary_embedding_dim,
                                const int rotary_offset,
                                const bool interleaved,
                                int3 in_strides,   // TxNxH
                                int3 out_strides,  // TxNxH
                                const int32_t* tree_parent_ids = nullptr,
                                QkPrologueExtra<T> extra = {}) {
  // Use .x in innermost loop to access global memory efficiently

  const int t = blockIdx.x;  // index of the token in the unpadded input/output
  int n = blockIdx.y;
  const int h = threadIdx.x;
  const bool v_head = n >= extra.v_split_heads;  // V head of a fused cache store: uniform across the block
  // Heads >= extra.split_heads belong to the second tensor (K in a merged Q + K launch).
  const bool second = !v_head && n >= extra.split_heads;
  if (second) {
    n -= extra.split_heads;
    output = extra.output2;
    input = extra.input2;
    norm_weight = extra.norm_weight2;
    in_strides = extra.in_strides2;
    out_strides = extra.out_strides2;
  }
  const bool valid = h < head_size;
  // Optional fold of a per-channel K scale into Q (first tensor only); block (0, 0) publishes the normalizer. Constant
  // scales and norm weights are read before waiting for the producer of the input, so they overlap its tail; only the
  // normalizer's store, to scratch memory, waits.
  const bool fold_q = !v_head && !second && extra.fold_scale != nullptr;  // uniform across the block
  float fold = 1.0f;
  float fold_norm = 1.0f;
  if (fold_q && extra.fold_scale_constant) {
    fold = QkPrologueFold(extra, n, h, head_size, &fold_norm);
  }
  float weight = 1.0f;
  if (!v_head && norm_weight != nullptr && extra.norm_weight_constant && valid) {
    weight = static_cast<float>(norm_weight[h]);
  }
  // Inputs come from the preceding projection (programmatic dependent launch); the successor may start its setup.
  onnxruntime::cuda::PdlWait();
  onnxruntime::cuda::PdlLaunchDependents();
  if (v_head) {
    n -= extra.v_split_heads;
    if (h >= head_size) {
      return;
    }
    int left = 0;
    int right = batch_size;
    while (left < right) {
      const int mid = left + (right - left) / 2;
      if (t < cumulative_seqlens_q[mid + 1]) {
        right = mid;
      } else {
        left = mid + 1;
      }
    }
    if (left >= batch_size) {
      return;
    }
    const int64_t slot = PrologueCacheSlot(extra, past_seqlens, left, t - cumulative_seqlens_q[left]);
    if (slot >= 0) {
      const int channel = n * head_size + h;
      PrologueStoreCache<T>(extra.value_cache, extra.cache_kind, slot * extra.kv_hidden_size + channel,
                            extra.value_input[static_cast<int64_t>(t) * extra.value_seq_stride + channel],
                            extra.v_cache_scale, channel, extra.v_per_channel);
    }
    return;
  }
  if (fold_q && !extra.fold_scale_constant) {
    fold = QkPrologueFold(extra, n, h, head_size, &fold_norm);
  }
  if (fold_q && blockIdx.x == 0 && blockIdx.y == 0 && h == 0) {
    *extra.fold_norm_out = fold_norm;
  }

  // Every global load of the head is issued before the norm's reduction, so their round trips overlap.
  const T* input_data = input + t * in_strides.x + n * in_strides.y;
  T* output_data = output + t * out_strides.x + n * out_strides.y;
  float value = valid ? static_cast<float>(input_data[h]) : 0.0f;
  if (norm_weight != nullptr && !extra.norm_weight_constant && valid) {
    weight = static_cast<float>(norm_weight[h]);
  }

  // cumulative_seqlens_q is non-decreasing, so this finds the first sequence whose exclusive end
  // exceeds t -- which is the owning sequence, and correctly skips sequences with no new token.
  int left = 0;
  int right = batch_size;
  while (left < right) {
    const int mid = left + (right - left) / 2;
    if (t < cumulative_seqlens_q[mid + 1]) {
      right = mid;
    } else {
      left = mid + 1;
    }
  }
  const int b = left;
  // Defensive: a malformed cumulative_seqlens_q whose total disagrees with token_count would
  // otherwise read past the end of past_seqlens. Uniform across the block.
  if (b >= batch_size) {
    return;
  }
  const int s = t - cumulative_seqlens_q[b];  // position of the token within its own sequence

  // Fused cache store of a K head (the second tensor), with the value written to output_data.
  const int64_t k_slot =
      (valid && second && extra.cache_kind != 0) ? PrologueCacheSlot(extra, past_seqlens, b, s) : -1;

  // A channel outside [rotary_offset, rotary_offset + rotary_embedding_dim) is copied through.
  // rotary_embedding_dim == 0 makes every lane take this branch, which is the pure
  // normalize-and-copy (or plain unpack) path. past_seqlens / cos_cache / sin_cache are then
  // never dereferenced and may be null.
  const int hr = h - rotary_offset;
  const bool rotary_lane = valid && hr >= 0 && hr < rotary_embedding_dim;
  T cos_val = static_cast<T>(1.0f);
  T sin_val = static_cast<T>(0.0f);
  T sign = 0;
  int j = 0;
  if (rotary_lane) {
    // Cache is (M, H/2)
    const int half_rotary_embedding_dim = rotary_embedding_dim / 2;
    int local_pos = s;
    const int seq_start = cumulative_seqlens_q[b];
    const int seq_len = cumulative_seqlens_q[b + 1] - seq_start;
    if (tree_parent_ids != nullptr && seq_len > 0 && tree_parent_ids[seq_start] != -2) {
      int cur = s;
      int depth = -1;
      for (int step = 0; step < 32 && cur >= 0 && cur < seq_len; ++step) {
        ++depth;
        const int next_p = tree_parent_ids[seq_start + cur];
        cur = (next_p >= 0 && next_p < cur) ? next_p : -1;
      }
      local_pos = max(0, depth);
    }
    const int raw_pos = past_seqlens[b] + local_pos;
    const int position_id = raw_pos < 0 ? 0 : raw_pos;

    int cache_idx = 0;
    if (interleaved) {
      cache_idx = (hr / 2) % half_rotary_embedding_dim;
      sign = (hr % 2 == 0) ? -1 : 1;
      j = (hr % 2 == 0) ? hr + 1 : hr - 1;  // i - sign
    } else {
      cache_idx = hr % half_rotary_embedding_dim;
      sign = (hr < half_rotary_embedding_dim) ? -1 : 1;
      j = (hr + half_rotary_embedding_dim) % rotary_embedding_dim;
    }

    if (rotary_cache_length <= 0 || position_id < rotary_cache_length) {
      const int64_t cache_offset = static_cast<int64_t>(position_id) * half_rotary_embedding_dim;
      cos_val = cos_cache[cache_offset + cache_idx];
      sin_val = sin_cache[cache_offset + cache_idx];
    } else if (rotary_cache_length >= 2) {
      // Exact trigonometric angle addition beyond the precomputed cache length M:
      // position_id = q * (M - 1) + rem, keeping every cache load strictly in-bounds.
      const int step = rotary_cache_length - 1;
      const int q = position_id / step;
      const int rem = position_id - q * step;
      float c = static_cast<float>(cos_cache[static_cast<int64_t>(rem) * half_rotary_embedding_dim + cache_idx]);
      float sv = static_cast<float>(sin_cache[static_cast<int64_t>(rem) * half_rotary_embedding_dim + cache_idx]);
      const float cs =
          static_cast<float>(cos_cache[static_cast<int64_t>(step) * half_rotary_embedding_dim + cache_idx]);
      const float ss =
          static_cast<float>(sin_cache[static_cast<int64_t>(step) * half_rotary_embedding_dim + cache_idx]);
      for (int iter = 0; iter < q; ++iter) {
        const float next_c = c * cs - sv * ss;
        const float next_s = sv * cs + c * ss;
        c = next_c;
        sv = next_s;
      }
      cos_val = static_cast<T>(c);
      sin_val = static_cast<T>(sv);
    }
  }

  // Layout: blockDim.x floats for the reduction tree, then head_size elements of T holding the
  // (optionally normalized) head so the rotary step can read its partner lane without a second
  // global load. The float array comes first to keep both regions naturally aligned.
  extern __shared__ char smem[];
  float* reduce_buffer = reinterpret_cast<float*>(smem);
  T* head_values = reinterpret_cast<T*>(reduce_buffer + blockDim.x);

  if (norm_weight != nullptr) {
    // RMSNorm across head_size, accumulated in fp32 regardless of T.
    reduce_buffer[h] = value * value;
    __syncthreads();
    for (unsigned int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
      if (h < static_cast<int>(stride)) {
        reduce_buffer[h] += reduce_buffer[h + stride];
      }
      __syncthreads();
    }
    const float inv_rms = rsqrtf(reduce_buffer[0] / static_cast<float>(head_size) + epsilon);
    if (valid) {
      value = value * inv_rms * weight;
    }
  }

  if (valid) {
    head_values[h] = static_cast<T>(value);
  }
  __syncthreads();

  if (!valid) {
    return;
  }

  const auto store_k = [&](const T v) {
    if (k_slot >= 0) {
      const int channel = n * head_size + h;
      PrologueStoreCache<T>(extra.key_cache, extra.cache_kind, k_slot * extra.kv_hidden_size + channel, v,
                            extra.k_cache_scale, channel, extra.k_per_channel);
    }
  };
  if (!rotary_lane) {
    output_data[h] = fold == 1.0f ? head_values[h] : static_cast<T>(static_cast<float>(head_values[h]) * fold);
    store_k(head_values[h]);
    return;
  }
  const T rotated = head_values[h] * cos_val + sign * head_values[rotary_offset + j] * sin_val;
  output_data[h] = fold == 1.0f ? rotated : static_cast<T>(static_cast<float>(rotated) * fold);
  store_k(rotated);
}

// Reproduces QkNormRotaryTNH's shared-memory reduction tree (r[h] += r[h + s] for s = head_size / 2, ..., 1) on a
// group of kLanes threads that each hold the squares of kElems consecutive channels. The cross-thread levels run as a
// reduce-scatter that halves the live values per thread, then the last log2(kElems) levels pair the scatter bits.
// Every partial sum adds the same two values as the tree (float addition is commutative), so each thread of the
// group returns the tree's total bit for bit.
template <int kStride, int kLive, int kElems>
__device__ __forceinline__ void QkPrologueTreeLevels(float (&v)[kElems], const int lane, const unsigned mask) {
  if constexpr (kStride >= 1) {
    if constexpr (kLive > 1) {
      constexpr int kHalf = kLive / 2;
      const bool upper = (lane & kStride) != 0;
#pragma unroll
      for (int k = 0; k < kHalf; ++k) {
        const float send = upper ? v[k] : v[k + kHalf];
        const float keep = upper ? v[k + kHalf] : v[k];
        v[k] = keep + __shfl_xor_sync(mask, send, kStride);
      }
      QkPrologueTreeLevels<kStride / 2, kHalf, kElems>(v, lane, mask);
    } else {
      v[0] = v[0] + __shfl_xor_sync(mask, v[0], kStride);
      QkPrologueTreeLevels<kStride / 2, 1, kElems>(v, lane, mask);
    }
  }
}

template <int kLanes, int kElems>
__device__ __forceinline__ float QkPrologueTreeSum(float (&v)[kElems], const int lane, const unsigned mask) {
  static_assert(kLanes <= 32 && kElems <= kLanes && (kLanes & (kLanes - 1)) == 0 && (kElems & (kElems - 1)) == 0,
                "power-of-two lanes and channels per lane, within a warp");
  QkPrologueTreeLevels<kLanes / 2, kElems, kElems>(v, lane, mask);
#pragma unroll
  for (int s = kLanes / 2; s >= kLanes / kElems; s >>= 1) {
    v[0] = v[0] + __shfl_xor_sync(mask, v[0], s);
  }
  return v[0];
}

// QkPrologueFold's normalizer, the power of two just above max |fold_scale|, reduced by each warp on its own (the max
// does not depend on the order). Every lane of the warp must call it.
template <typename T>
__device__ __forceinline__ float QkPrologueWarpFoldNorm(const QkPrologueExtra<T>& extra) {
  float m = 0.0f;
  for (int i = static_cast<int>(threadIdx.x & 31); i < extra.fold_count; i += 32) {
    const float v = fabsf(extra.fold_scale[i]);
    m = fmaxf(m, isfinite(v) ? v : 0.0f);
  }
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, offset));
  }
  return PagedPow2Normalizer(m, extra.fold_attention_scale);
}

// PrologueStoreCache for kElems consecutive channels starting at `index` / `channel`, as one vector store.
template <typename T, int kElems>
__device__ __forceinline__ void PrologueStoreCacheVec(void* cache, const int cache_kind, const int64_t index,
                                                      const T (&value)[kElems], const float* scale, const int channel,
                                                      const bool per_channel) {
  if (cache_kind == 1) {
    onnxruntime::cuda::aligned_vector<int8_t, kElems> packed;
#pragma unroll
    for (int i = 0; i < kElems; ++i) {
      const float sc = scale == nullptr ? 1.0f : (per_channel ? scale[channel + i] : scale[0]);
      const float scaled = sc == 0.0f ? 0.0f : static_cast<float>(value[i]) / sc;
      const float clamped = fminf(127.0f, fmaxf(-128.0f, scaled));
      packed.val[i] = static_cast<int8_t>(__float2int_rn(clamped));
    }
    *reinterpret_cast<onnxruntime::cuda::aligned_vector<int8_t, kElems>*>(reinterpret_cast<int8_t*>(cache) + index) =
        packed;
  } else {
    onnxruntime::cuda::aligned_vector<T, kElems> v;
#pragma unroll
    for (int i = 0; i < kElems; ++i) {
      v.val[i] = value[i];
    }
    *reinterpret_cast<onnxruntime::cuda::aligned_vector<T, kElems>*>(reinterpret_cast<T*>(cache) + index) = v;
  }
}

// QkNormRotaryTNH for BFloat16 heads of kLanes * kElems channels with RoPE over the whole head (rotate-half) or
// none. kLanes threads handle one (token, head), kElems channels each with vector accesses, and consecutive groups
// take consecutive (token, head) pairs, so a block covers several heads instead of one and the norm needs no shared
// memory. Per channel it computes what QkNormRotaryTNH computes, in the same order, and its norm follows the same
// reduction tree, so the outputs and the cache contents are bitwise identical. kSpec compiles in the Q fold and the
// tree positions of speculative verification; without them the kernel assumes both are absent.
template <typename T, int kLanes, int kElems, bool kSpec>
__global__ void QkNormRotaryTNHVec(T* output, const T* input, const T* cos_cache, const T* sin_cache,
                                   const int rotary_cache_length, const int32_t* past_seqlens,
                                   const int32_t* cumulative_seqlens_q, const T* norm_weight, const float epsilon,
                                   const int batch_size, const int token_count, const int total_heads,
                                   const bool rotary, const int3 in_strides, const int3 out_strides,
                                   const int32_t* tree_parent_ids, const QkPrologueExtra<T> extra) {
  constexpr int kHeadSize = kLanes * kElems;
  constexpr int kHalfRotary = kHeadSize / 2;
  using Vec = onnxruntime::cuda::aligned_vector<T, kElems>;
  // The Q and K norm weights are kept as raw words, so that choosing one per head is a register select.
  using Raw = std::conditional_t<kElems == 8, uint4, uint2>;
  static_assert(sizeof(T) == 2 && sizeof(Raw) == sizeof(Vec), "16-bit activations, 4 or 8 channels per thread");
  const int lane = static_cast<int>(threadIdx.x) & (kLanes - 1);
  const unsigned mask =
      kLanes == 32 ? 0xffffffffu : ((1u << kLanes) - 1u) << (static_cast<int>(threadIdx.x) & 31 & ~(kLanes - 1));
  // The launcher guarantees that every task index fits in 32 bits, which keeps the (token, head) split cheap.
  const unsigned task_count = static_cast<unsigned>(token_count) * static_cast<unsigned>(total_heads);
  const unsigned task = blockIdx.x * (blockDim.x / kLanes) + threadIdx.x / kLanes;
  const int channel = lane * kElems;
  // Constant scales and norm weights are read before waiting for the producer of the input (see QkNormRotaryTNH).
  const bool fold_enabled = kSpec && extra.fold_scale != nullptr;  // uniform across the grid
  float fold_norm = 1.0f;
  if (fold_enabled && extra.fold_scale_constant) {
    fold_norm = QkPrologueWarpFoldNorm(extra);
  }
  Raw weight_q{};
  Raw weight_k{};
  if (extra.norm_weight_constant && task < task_count) {
    if (norm_weight != nullptr) {
      weight_q = *reinterpret_cast<const Raw*>(norm_weight + channel);
    }
    if (extra.norm_weight2 != nullptr) {
      weight_k = *reinterpret_cast<const Raw*>(extra.norm_weight2 + channel);
    }
  }
  // Every block waits before it exits, also one without work.
  const bool early = kSpec && extra.metadata_complete && (!fold_enabled || extra.fold_scale_constant) &&
                     (norm_weight == nullptr || extra.norm_weight_constant);
  const auto wait = [&]() {
    onnxruntime::cuda::PdlWait();
    onnxruntime::cuda::PdlLaunchDependents();
    if (fold_enabled && !extra.fold_scale_constant) {
      fold_norm = QkPrologueWarpFoldNorm(extra);
    }
    if (fold_enabled && blockIdx.x == 0 && threadIdx.x == 0) {
      *extra.fold_norm_out = fold_norm;
    }
  };
  if (!early) wait();
  // The depth of a node takes as many dependent loads as the node is deep. For a single sequence the warp holds the whole
  // row instead and follows the parents through its registers. Every lane takes part, so this comes before any return.
  const bool walk_in_warp = kSpec && tree_parent_ids != nullptr && batch_size == 1 && token_count <= 32;
  int warp_depth = -1;  // stays -1 for a linear sequence
  if (walk_in_warp) {
    const int entry = static_cast<int>(threadIdx.x) & 31;
    const int parent = entry < token_count ? tree_parent_ids[entry] : -1;
    if (__shfl_sync(0xffffffffu, parent, 0) != -2) {
      int cur = task < task_count ? static_cast<int>(task / static_cast<unsigned>(total_heads)) : -1;
      for (int step = 0; step < 32 && __any_sync(0xffffffffu, cur >= 0); ++step) {
        const int next_p = __shfl_sync(0xffffffffu, parent, cur & 31);
        if (cur >= 0) {
          ++warp_depth;
          cur = next_p < cur ? next_p : -1;
        }
      }
    }
  }
  if (task >= task_count) {
    if (early) wait();
    return;
  }
  if (!extra.norm_weight_constant) {
    if (norm_weight != nullptr) {
      weight_q = *reinterpret_cast<const Raw*>(norm_weight + channel);
    }
    if (extra.norm_weight2 != nullptr) {
      weight_k = *reinterpret_cast<const Raw*>(extra.norm_weight2 + channel);
    }
  }
  const int t = static_cast<int>(task / static_cast<unsigned>(total_heads));
  int n = static_cast<int>(task - static_cast<unsigned>(t) * static_cast<unsigned>(total_heads));
  const bool v_head = n >= extra.v_split_heads;
  const bool second = !v_head && n >= extra.split_heads;
  // The head's input load is issued before the dependent loads that locate its sequence and position.
  const T* src;
  if (v_head) {
    n -= extra.v_split_heads;
    src = extra.value_input + static_cast<int64_t>(t) * extra.value_seq_stride + n * kHeadSize;
  } else if (second) {
    n -= extra.split_heads;
    src = extra.input2 + static_cast<int64_t>(t) * extra.in_strides2.x + static_cast<int64_t>(n) * extra.in_strides2.y;
  } else {
    src = input + static_cast<int64_t>(t) * in_strides.x + static_cast<int64_t>(n) * in_strides.y;
  }
  Vec x;
  if (!early) x = *reinterpret_cast<const Vec*>(src + channel);

  // The owning sequence: the first whose exclusive end exceeds t (cumulative_seqlens_q is non-decreasing).
  int left = 0;
  int right = batch_size;
  while (left < right) {
    const int mid = left + (right - left) / 2;
    if (t < cumulative_seqlens_q[mid + 1]) {
      right = mid;
    } else {
      left = mid + 1;
    }
  }
  const int b = left;
  if (b >= batch_size) {
    if (early) wait();
    return;
  }
  const int s = t - cumulative_seqlens_q[b];

  if (v_head) {
    const int64_t slot = PrologueCacheSlot(extra, past_seqlens, b, s);
    if (early) {
      wait();
      x = *reinterpret_cast<const Vec*>(src + channel);
    }
    if (slot >= 0) {
      const int c = n * kHeadSize + channel;
      PrologueStoreCacheVec<T, kElems>(extra.value_cache, extra.cache_kind, slot * extra.kv_hidden_size + c, x.val,
                                       extra.v_cache_scale, c, extra.v_per_channel);
    }
    return;
  }
  const int64_t k_slot = (second && extra.cache_kind != 0) ? PrologueCacheSlot(extra, past_seqlens, b, s) : -1;

  T cos_val[kElems];
  T sin_val[kElems];
#pragma unroll
  for (int i = 0; i < kElems; ++i) {
    cos_val[i] = static_cast<T>(1.0f);
    sin_val[i] = static_cast<T>(0.0f);
  }
  if (rotary) {
    int local_pos = s;
    const int seq_start = cumulative_seqlens_q[b];
    const int seq_len = cumulative_seqlens_q[b + 1] - seq_start;
    if (walk_in_warp) {
      if (warp_depth >= 0) local_pos = warp_depth;
    } else if (kSpec && tree_parent_ids != nullptr && seq_len > 0 && tree_parent_ids[seq_start] != -2) {
      int cur = s;
      int depth = -1;
      for (int step = 0; step < 32 && cur >= 0 && cur < seq_len; ++step) {
        ++depth;
        const int next_p = tree_parent_ids[seq_start + cur];
        cur = (next_p >= 0 && next_p < cur) ? next_p : -1;
      }
      local_pos = max(0, depth);
    }
    const int raw_pos = past_seqlens[b] + local_pos;
    const int position_id = raw_pos < 0 ? 0 : raw_pos;
    const int cache_idx = channel % kHalfRotary;  // kElems consecutive cache entries
    if (rotary_cache_length <= 0 || position_id < rotary_cache_length) {
      const int64_t offset = static_cast<int64_t>(position_id) * kHalfRotary + cache_idx;
      const Vec c = *reinterpret_cast<const Vec*>(cos_cache + offset);
      const Vec sn = *reinterpret_cast<const Vec*>(sin_cache + offset);
#pragma unroll
      for (int i = 0; i < kElems; ++i) {
        cos_val[i] = c.val[i];
        sin_val[i] = sn.val[i];
      }
    } else if (rotary_cache_length >= 2) {
      // Exact angle addition beyond the cache length, as in QkNormRotaryTNH.
      const int step = rotary_cache_length - 1;
      const int q = position_id / step;
      const int rem = position_id - q * step;
#pragma unroll
      for (int i = 0; i < kElems; ++i) {
        const int ci = cache_idx + i;
        float c = static_cast<float>(cos_cache[static_cast<int64_t>(rem) * kHalfRotary + ci]);
        float sv = static_cast<float>(sin_cache[static_cast<int64_t>(rem) * kHalfRotary + ci]);
        const float cs = static_cast<float>(cos_cache[static_cast<int64_t>(step) * kHalfRotary + ci]);
        const float ss = static_cast<float>(sin_cache[static_cast<int64_t>(step) * kHalfRotary + ci]);
        for (int iter = 0; iter < q; ++iter) {
          const float next_c = c * cs - sv * ss;
          const float next_s = sv * cs + c * ss;
          c = next_c;
          sv = next_s;
        }
        cos_val[i] = static_cast<T>(c);
        sin_val[i] = static_cast<T>(sv);
      }
    }
  }
  if (early) {
    wait();
    x = *reinterpret_cast<const Vec*>(src + channel);
  }

  float value[kElems];
#pragma unroll
  for (int i = 0; i < kElems; ++i) {
    value[i] = static_cast<float>(x.val[i]);
  }
  if ((second ? extra.norm_weight2 : norm_weight) != nullptr) {
    Raw raw_weight;
    raw_weight.x = second ? weight_k.x : weight_q.x;
    raw_weight.y = second ? weight_k.y : weight_q.y;
    if constexpr (kElems == 8) {
      raw_weight.z = second ? weight_k.z : weight_q.z;
      raw_weight.w = second ? weight_k.w : weight_q.w;
    }
    Vec weight;
    memcpy(&weight, &raw_weight, sizeof(weight));
    // The explicitly rounded square, division and addition keep every step as QkNormRotaryTNH rounds it (its tree
    // stores the squares in shared memory), never contracted into a fused multiply-add.
    float squares[kElems];
#pragma unroll
    for (int i = 0; i < kElems; ++i) {
      squares[i] = __fmul_rn(value[i], value[i]);
    }
    const float sum = QkPrologueTreeSum<kLanes, kElems>(squares, lane, mask);
    const float inv_rms = rsqrtf(__fadd_rn(__fdiv_rn(sum, static_cast<float>(kHeadSize)), epsilon));
#pragma unroll
    for (int i = 0; i < kElems; ++i) {
      value[i] = value[i] * inv_rms * static_cast<float>(weight.val[i]);
    }
  }
  T head[kElems];
#pragma unroll
  for (int i = 0; i < kElems; ++i) {
    head[i] = static_cast<T>(value[i]);
  }
  T rotated[kElems];
  if (rotary) {
    // Rotate-half: channel h pairs with h + head_size / 2 (mod head_size), held by lane ^ (kLanes / 2) at the same i.
    uint32_t words[kElems / 2];
    memcpy(words, head, sizeof(words));
#pragma unroll
    for (int w = 0; w < kElems / 2; ++w) {
      words[w] = __shfl_xor_sync(mask, words[w], kLanes / 2);
    }
    // QkNormRotaryTNH multiplies the partner by sign = -1 in the first half, an exact negation. Flipping the sign bit
    // gives the same value (a NaN differs only in its sign bit, which the multiplication by sin canonicalizes).
    if (lane < kLanes / 2) {
#pragma unroll
      for (int w = 0; w < kElems / 2; ++w) {
        words[w] ^= 0x80008000u;
      }
    }
    T partner[kElems];
    memcpy(partner, words, sizeof(words));
#pragma unroll
    for (int i = 0; i < kElems; ++i) {
      rotated[i] = head[i] * cos_val[i] + partner[i] * sin_val[i];
    }
  } else {
#pragma unroll
    for (int i = 0; i < kElems; ++i) {
      rotated[i] = head[i];
    }
  }

  const bool fold_q = !second && fold_enabled;
  // fold_norm is a power of two, so multiplying by its exact reciprocal equals QkPrologueFold's division.
  const float inv_fold_norm = 1.0f / fold_norm;
  Vec out;
#pragma unroll
  for (int i = 0; i < kElems; ++i) {
    const float fold =
        fold_q ? extra.fold_scale[(n / extra.fold_group) * kHeadSize + channel + i] * inv_fold_norm : 1.0f;
    out.val[i] = fold == 1.0f ? rotated[i] : static_cast<T>(static_cast<float>(rotated[i]) * fold);
  }
  T* dst = second ? extra.output2 + static_cast<int64_t>(t) * extra.out_strides2.x +
                        static_cast<int64_t>(n) * extra.out_strides2.y
                  : output + static_cast<int64_t>(t) * out_strides.x + static_cast<int64_t>(n) * out_strides.y;
  *reinterpret_cast<Vec*>(dst + channel) = out;
  if (k_slot >= 0) {
    const int c = n * kHeadSize + channel;
    PrologueStoreCacheVec<T, kElems>(extra.key_cache, extra.cache_kind, k_slot * extra.kv_hidden_size + c, rotated,
                                     extra.k_cache_scale, c, extra.k_per_channel);
  }
}

// Launches the fused QK-Norm / rotary prologue. Pass norm_weight == nullptr to disable QK-Norm and
// rotary_embedding_dim == 0 to disable rotary; the caller is responsible for not invoking this when
// both are disabled and the input is not packed.
template <typename T>
Status LaunchQkNormRotaryKernel(cudaStream_t stream, T* output, const T* input, const int32_t* past_seqlens,
                                const int32_t* cumulative_seqlens_q, const T* cos_cache, const T* sin_cache,
                                const int rotary_cache_length, const T* norm_weight, const float epsilon,
                                const int batch_size, const int token_count, const int num_heads, const int head_size,
                                const int rotary_embedding_dim, const int rotary_offset, const bool interleaved,
                                const int in_seq_stride, const int max_threads_per_block,
                                const int32_t* tree_parent_ids = nullptr, QkPrologueExtra<T> extra = {},
                                const int extra_heads = 0, const bool allow_vectorized = false) {
  if (batch_size == 0 || token_count == 0 || num_heads == 0) {
    return Status::OK();
  }
  int3 in_strides = {in_seq_stride <= 0 ? num_heads * head_size : in_seq_stride, head_size, 1};
  int3 out_strides = {num_heads * head_size, head_size, 1};
  if (extra_heads > 0) {
    extra.split_heads = num_heads;
    extra.in_strides2 = {in_seq_stride <= 0 ? extra_heads * head_size : in_seq_stride, head_size, 1};
    extra.out_strides2 = {extra_heads * head_size, head_size, 1};
  }
  // Round up to a power of two so the reduction tree halves exactly.
  int tpb = 32;
  while (tpb < head_size) {
    tpb <<= 1;
  }
  ORT_ENFORCE(tpb <= max_threads_per_block,
              "PagedAttention prologue requires head_size rounded up to a power of two (", tpb,
              ") to be <= max_threads_per_block (", max_threads_per_block, ")");

  // A fused cache store adds one block row per V head after the K heads.
  const int v_heads = (extra.cache_kind != 0 && extra_heads > 0) ? extra_heads : 0;
  if (v_heads > 0) {
    extra.v_split_heads = num_heads + extra_heads;
  } else {
    extra.cache_kind = 0;
  }
  if constexpr (std::is_same_v<T, BFloat16>) {
    // BFloat16 heads of 128 channels with RoPE over the whole head (rotate-half) or none take the vectorized kernel,
    // which writes bitwise the same outputs and cache contents. 8 channels per thread with 256-thread blocks stream
    // long prefills best; 4 channels per thread with 128-thread blocks keep short speculative steps (the fold and
    // tree positions) at QkNormRotaryTNH's latency or better.
    const auto aligned = [](const void* p) { return reinterpret_cast<uintptr_t>(p) % 16 == 0; };
    const int total_heads = num_heads + extra_heads + v_heads;
    const bool rotary_ok = rotary_embedding_dim == 0 || (rotary_embedding_dim == head_size && rotary_offset == 0 &&
                                                         !interleaved && aligned(cos_cache) && aligned(sin_cache));
    const bool vectorized =
        allow_vectorized && head_size == 128 && rotary_ok &&
        static_cast<int64_t>(token_count) * total_heads <= std::numeric_limits<int32_t>::max() &&
        aligned(input) && aligned(output) && in_strides.x % 8 == 0 &&
        (norm_weight == nullptr || aligned(norm_weight)) &&
        (extra_heads == 0 || (aligned(extra.input2) && aligned(extra.output2) && extra.in_strides2.x % 8 == 0 &&
                              (extra.norm_weight2 == nullptr || aligned(extra.norm_weight2)))) &&
        (extra.cache_kind == 0 ||
         (aligned(extra.key_cache) && aligned(extra.value_cache) && aligned(extra.value_input) &&
          extra.value_seq_stride % 8 == 0 && extra.kv_hidden_size % 8 == 0));
    if (vectorized) {
      const bool spec = extra.fold_scale != nullptr || tree_parent_ids != nullptr;
      const int64_t task_count = static_cast<int64_t>(token_count) * total_heads;
      const int threads = spec ? 128 : 256;
      const int heads_per_block = threads / (spec ? 32 : 16);
      const dim3 vec_grid(static_cast<unsigned>((task_count + heads_per_block - 1) / heads_per_block));
      const bool rotary = rotary_embedding_dim != 0;
      if (spec) {
        static onnxruntime::cuda::CudaPerDeviceFlag spec_image_flag;
        return CUDA_CALL(onnxruntime::cuda::LaunchKernelPdl(
            spec_image_flag, QkNormRotaryTNHVec<T, 32, 4, true>, vec_grid, dim3(threads), 0, stream, output, input,
            cos_cache, sin_cache, rotary_cache_length, past_seqlens, cumulative_seqlens_q, norm_weight, epsilon,
            batch_size, token_count, total_heads, rotary, in_strides, out_strides, tree_parent_ids, extra));
      }
      static onnxruntime::cuda::CudaPerDeviceFlag stream_image_flag;
      return CUDA_CALL(onnxruntime::cuda::LaunchKernelPdl(
          stream_image_flag, QkNormRotaryTNHVec<T, 16, 8, false>, vec_grid, dim3(threads), 0, stream, output, input,
          cos_cache, sin_cache, rotary_cache_length, past_seqlens, cumulative_seqlens_q, norm_weight, epsilon,
          batch_size, token_count, total_heads, rotary, in_strides, out_strides, tree_parent_ids, extra));
    }
  }
  const size_t shared_bytes = static_cast<size_t>(tpb) * sizeof(float) + static_cast<size_t>(head_size) * sizeof(T);
  const dim3 grid(token_count, num_heads + extra_heads + v_heads);
  const dim3 block(tpb);
  static onnxruntime::cuda::CudaPerDeviceFlag image_flag;
  return CUDA_CALL(onnxruntime::cuda::LaunchKernelPdl(
      image_flag, QkNormRotaryTNH<T>, grid, block, shared_bytes, stream, output, input, cos_cache, sin_cache,
      rotary_cache_length, past_seqlens, cumulative_seqlens_q, norm_weight, epsilon, batch_size, head_size,
      rotary_embedding_dim, rotary_offset, interleaved, in_strides, out_strides, tree_parent_ids, extra));
}

struct MaxInt32 {
  __host__ __device__ __forceinline__ int32_t operator()(int32_t lhs, int32_t rhs) const {
    return lhs > rhs ? lhs : rhs;
  }
};

struct SaturatingAddInt32 {
  __host__ __device__ __forceinline__ int32_t operator()(int32_t lhs, int32_t rhs) const {
    const int64_t sum = static_cast<int64_t>(lhs) + rhs;
    return sum < INT32_MAX ? static_cast<int32_t>(sum) : INT32_MAX;
  }
};

template <int kBlockSize>
__global__ void GetCumulativeSeqlensKV(int32_t* cumulative_seqlens_kv, const int32_t* cumulative_seqlens_q,
                                       const int32_t* past_seqlens, const int batch_size) {
  typedef cub::BlockScan<int, kBlockSize> BlockScan;
  __shared__ typename BlockScan::TempStorage temp_storage;
  __shared__ int running_total;

  if (threadIdx.x == 0) {
    cumulative_seqlens_kv[0] = 0;
    running_total = 0;
  }
  __syncthreads();

  for (int base = 0; base < batch_size; base += kBlockSize) {
    const int id = base + static_cast<int>(threadIdx.x);
    const int length = (id < batch_size)
                           ? past_seqlens[id] + cumulative_seqlens_q[id + 1] - cumulative_seqlens_q[id]
                           : 0;
    int prefix = 0;
    int aggregate = 0;
    BlockScan(temp_storage).InclusiveSum(length, prefix, aggregate);
    if (id < batch_size) {
      cumulative_seqlens_kv[id + 1] = running_total + prefix;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      running_total += aggregate;
    }
    __syncthreads();
  }
}

Status LaunchGetCumulativeSeqlensKV(int32_t* cumulative_seqlens_kv, const int32_t* cumulative_seqlens_q,
                                    const int32_t* past_seqlens, const int batch_size, cudaStream_t stream) {
  constexpr int kThreads = 256;
  GetCumulativeSeqlensKV<kThreads><<<1, kThreads, 0, stream>>>(cumulative_seqlens_kv, cumulative_seqlens_q,
                                                               past_seqlens, batch_size);
  return CUDA_CALL(cudaGetLastError());
}

__global__ void ClampCumulativeSequenceLengths(int32_t* sanitized_cumulative_seqlens_q,
                                               const int32_t* cumulative_seqlens_q,
                                               int batch_size,
                                               int token_count) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index > batch_size) {
    return;
  }

  if (index == 0) {
    sanitized_cumulative_seqlens_q[index] = 0;
  } else if (index == batch_size) {
    sanitized_cumulative_seqlens_q[index] = token_count;
  } else {
    sanitized_cumulative_seqlens_q[index] = min(token_count, max(0, cumulative_seqlens_q[index]));
  }
}

__global__ void SanitizePastSequenceLengths(int32_t* sanitized_past_seqlens,
                                            int32_t* sequence_validity,
                                            int32_t* cumulative_seqlens_kv,
                                            const int32_t* sanitized_cumulative_seqlens_q,
                                            const int32_t* past_seqlens,
                                            int batch_size,
                                            int max_num_blocks_per_seq,
                                            int block_size) {
  const int b = blockIdx.x * blockDim.x + threadIdx.x;
  if (b < batch_size) {
    const int32_t query_length =
        sanitized_cumulative_seqlens_q[b + 1] - sanitized_cumulative_seqlens_q[b];
    const int64_t mapped_capacity = static_cast<int64_t>(max_num_blocks_per_seq) * block_size;
    const int64_t available_past_capacity = mapped_capacity - query_length;
    const int64_t max_past_length = available_past_capacity > 0 ? available_past_capacity : 0;
    const int64_t input_past_length = past_seqlens[b];
    if (query_length > mapped_capacity ||
        input_past_length < 0 || input_past_length > max_past_length) {
      sanitized_past_seqlens[b] = 0;
      sequence_validity[b] = 0;
      cumulative_seqlens_kv[b + 1] = 0;
      if (b == 0) {
        cumulative_seqlens_kv[0] = 0;
      }
      return;
    }
    sequence_validity[b] = 1;
    const int64_t bounded_past_length =
        input_past_length;
    sanitized_past_seqlens[b] = static_cast<int32_t>(bounded_past_length);

    const int64_t uncapped_kv_length = bounded_past_length + query_length;
    const int64_t kv_length = uncapped_kv_length < mapped_capacity ? uncapped_kv_length : mapped_capacity;
    cumulative_seqlens_kv[b + 1] =
        static_cast<int32_t>(kv_length < INT32_MAX ? kv_length : INT32_MAX);

    if (b == 0) {
      cumulative_seqlens_kv[0] = 0;
    }
  }
}

Status GetSanitizeSequenceLengthsWorkspaceSize(int batch_size,
                                               size_t& workspace_bytes,
                                               cudaStream_t stream) {
  if (batch_size <= 0 || batch_size > (INT32_MAX - 1) / 2) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                           "batch_size exceeds the sequence sanitizer indexing limit.");
  }
  if (batch_size < 256) {
    workspace_bytes = 0;
    return Status::OK();
  }
  const int element_count = batch_size + 1;
  int32_t* placeholder = nullptr;
  size_t max_scan_bytes = 0;
  size_t sum_scan_bytes = 0;
  CUDA_RETURN_IF_ERROR(cub::DeviceScan::InclusiveScan(
      nullptr, max_scan_bytes, placeholder, placeholder, MaxInt32{}, element_count, stream));
  CUDA_RETURN_IF_ERROR(cub::DeviceScan::InclusiveScan(
      nullptr, sum_scan_bytes, placeholder, placeholder, SaturatingAddInt32{}, element_count, stream));
  workspace_bytes = std::max(max_scan_bytes, sum_scan_bytes);
  return Status::OK();
}

__global__ void __launch_bounds__(256) FusedSanitizeSequenceLengthsSmallBatchKernel(
    int32_t* sanitized_cumulative_seqlens_q,
    int32_t* sanitized_past_seqlens,
    int32_t* sequence_validity,
    int32_t* cumulative_seqlens_kv,
    const int32_t* cumulative_seqlens_q,
    const int32_t* past_seqlens,
    int batch_size,
    int max_num_blocks_per_seq,
    int block_size,
    int token_count) {
  __shared__ int32_t s_q[256];
  __shared__ int32_t s_kv[256];
  const int tid = static_cast<int>(threadIdx.x);
  if (tid <= batch_size) {
    if (tid == 0) {
      s_q[0] = 0;
    } else if (tid == batch_size) {
      s_q[tid] = token_count;
    } else {
      s_q[tid] = min(token_count, max(0, cumulative_seqlens_q[tid]));
    }
  }
  __syncthreads();
  for (int offset = 1; offset <= batch_size; offset <<= 1) {
    int32_t val = tid <= batch_size ? s_q[tid] : 0;
    if (tid >= offset && tid <= batch_size) {
      val = max(s_q[tid - offset], val);
    }
    __syncthreads();
    if (tid <= batch_size) {
      s_q[tid] = val;
    }
    __syncthreads();
  }
  if (tid <= batch_size) {
    sanitized_cumulative_seqlens_q[tid] = s_q[tid];
  }
  if (tid == 0) {
    s_kv[0] = 0;
  }
  if (tid < batch_size) {
    const int32_t query_length = s_q[tid + 1] - s_q[tid];
    const int64_t mapped_capacity = static_cast<int64_t>(max_num_blocks_per_seq) * block_size;
    const int64_t available_past_capacity = mapped_capacity - query_length;
    const int64_t max_past_length = available_past_capacity > 0 ? available_past_capacity : 0;
    const int64_t input_past_length = past_seqlens[tid];
    if (query_length > mapped_capacity ||
        input_past_length < 0 || input_past_length > max_past_length) {
      sanitized_past_seqlens[tid] = 0;
      sequence_validity[tid] = 0;
      s_kv[tid + 1] = 0;
    } else {
      sequence_validity[tid] = 1;
      sanitized_past_seqlens[tid] = static_cast<int32_t>(input_past_length);
      const int64_t uncapped_kv_length = input_past_length + query_length;
      const int64_t kv_length = uncapped_kv_length < mapped_capacity ? uncapped_kv_length : mapped_capacity;
      s_kv[tid + 1] = static_cast<int32_t>(kv_length < INT32_MAX ? kv_length : INT32_MAX);
    }
  }
  __syncthreads();
  const SaturatingAddInt32 sat_add{};
  for (int offset = 1; offset <= batch_size; offset <<= 1) {
    int32_t val = tid <= batch_size ? s_kv[tid] : 0;
    if (tid >= offset && tid <= batch_size) {
      val = sat_add(s_kv[tid - offset], val);
    }
    __syncthreads();
    if (tid <= batch_size) {
      s_kv[tid] = val;
    }
    __syncthreads();
  }
  if (tid <= batch_size) {
    cumulative_seqlens_kv[tid] = s_kv[tid];
  }
}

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
                                     cudaStream_t stream) {
  if (batch_size <= 0 || batch_size > (INT32_MAX - 1) / 2) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                           "batch_size exceeds the sequence sanitizer indexing limit.");
  }
  if (batch_size < 256) {
    const int threads = ((batch_size + 1 + 31) / 32) * 32;
    FusedSanitizeSequenceLengthsSmallBatchKernel<<<1, threads, 0, stream>>>(
        sanitized_cumulative_seqlens_q, sanitized_past_seqlens, sequence_validity,
        cumulative_seqlens_kv, cumulative_seqlens_q, past_seqlens, batch_size,
        max_num_blocks_per_seq, block_size, token_count);
    return CUDA_CALL(cudaGetLastError());
  }
  constexpr int kBlockThreads = 256;
  const int cumulative_element_count = batch_size + 1;
  const int cumulative_blocks = (cumulative_element_count + kBlockThreads - 1) / kBlockThreads;
  ClampCumulativeSequenceLengths<<<cumulative_blocks, kBlockThreads, 0, stream>>>(
      sanitized_cumulative_seqlens_q, cumulative_seqlens_q, batch_size, token_count);
  CUDA_RETURN_IF_ERROR(cudaGetLastError());
  CUDA_RETURN_IF_ERROR(cub::DeviceScan::InclusiveScan(
      workspace, workspace_bytes,
      sanitized_cumulative_seqlens_q, sanitized_cumulative_seqlens_q,
      MaxInt32{}, cumulative_element_count, stream));

  const int batch_blocks = (batch_size + kBlockThreads - 1) / kBlockThreads;
  SanitizePastSequenceLengths<<<batch_blocks, kBlockThreads, 0, stream>>>(
      sanitized_past_seqlens, sequence_validity, cumulative_seqlens_kv, sanitized_cumulative_seqlens_q,
      past_seqlens, batch_size, max_num_blocks_per_seq, block_size);
  CUDA_RETURN_IF_ERROR(cudaGetLastError());
  CUDA_RETURN_IF_ERROR(cub::DeviceScan::InclusiveScan(
      workspace, workspace_bytes,
      cumulative_seqlens_kv, cumulative_seqlens_kv,
      SaturatingAddInt32{}, cumulative_element_count, stream));
  return Status::OK();
}

// Resolves the flat cache slot that a query token's K/V is written to, in the cache viewed as
// [num_blocks * block_size, kv_num_heads, head_size]. A negative result suppresses the store.
//
// DerivedSlotResolver reproduces the legacy behavior: append the token at
// past_seqlens[b] + (token_id - cumulative_seqlens_q[b]) of its own sequence. The binary search is
// guarded against token_id >= cumulative_seqlens_q[batch_size], which previously walked off the end
// of past_seqlens / block_table.
__device__ __forceinline__ int FindTokenBatch(
    int token_id, const int* cumulative_seqlens_q, int batch_size) {
  if (token_id < 0 || token_id >= cumulative_seqlens_q[batch_size]) {
    return -1;
  }
  int left = 0;
  int right = batch_size - 1;
  while (left < right) {
    const int mid = left + (right - left) / 2;
    if (token_id < cumulative_seqlens_q[mid + 1]) {
      right = mid;
    } else {
      left = mid + 1;
    }
  }
  return left;
}

struct DerivedSlotResolver {
  const int* __restrict__ block_table;
  const int* __restrict__ past_seqlens;
  const int* __restrict__ cumulative_seqlens_q;
  const int* __restrict__ sequence_validity;
  int batch_size;
  int max_num_blocks_per_seq;
  int block_size;
  // Nonzero for a sequence with a malformed tree_parent_ids row (see LaunchClassifyTreeRows); its K/V is not stored.
  const int* __restrict__ tree_row_invalid = nullptr;

  __device__ __forceinline__ int operator()(int token_id) const {
    const int batch_id = FindTokenBatch(token_id, cumulative_seqlens_q, batch_size);
    if (batch_id < 0 || (sequence_validity != nullptr && sequence_validity[batch_id] == 0) ||
        (tree_row_invalid != nullptr && tree_row_invalid[batch_id] != 0)) {
      return -1;
    }
    const int position = past_seqlens[batch_id] + (token_id - cumulative_seqlens_q[batch_id]);
    const int block_idx_in_seq = position / block_size;
    if (block_idx_in_seq < 0 || block_idx_in_seq >= max_num_blocks_per_seq) {
      return -1;
    }
    const int block_id = block_table[batch_id * max_num_blocks_per_seq + block_idx_in_seq];
    if (block_id < 0) {  // unmapped block
      return -1;
    }
    return block_id * block_size + position % block_size;
  }
};

// ExplicitSlotResolver consumes the scheduler-provided slot_mapping (input 10) directly. This is
// what prefix caching, chunked prefill and speculative decoding need: the scheduler, not the
// kernel, owns block placement. It also removes the per-thread binary search entirely.
struct ExplicitSlotResolver {
  const int* __restrict__ slot_mapping;
  const int* __restrict__ cumulative_seqlens_q = nullptr;
  const int* __restrict__ sequence_validity = nullptr;
  int batch_size = 0;
  const int* __restrict__ tree_row_invalid = nullptr;

  __device__ __forceinline__ int operator()(int token_id) const {
    if (sequence_validity != nullptr) {
      const int batch_id = FindTokenBatch(token_id, cumulative_seqlens_q, batch_size);
      if (batch_id < 0 || sequence_validity[batch_id] == 0) {
        return -1;
      }
    }
    if (tree_row_invalid != nullptr) {
      const int batch_id = FindTokenBatch(token_id, cumulative_seqlens_q, batch_size);
      if (batch_id >= 0 && tree_row_invalid[batch_id] != 0) {
        return -1;
      }
    }
    return slot_mapping[token_id];
  }
};

template <typename T, typename TCACHE, typename SlotResolver>
__global__ void ReshapeAndCache(const T* __restrict__ key, const T* __restrict__ value,
                                TCACHE* __restrict__ key_cache, TCACHE* __restrict__ value_cache,
                                const float* __restrict__ k_scale, const float* __restrict__ v_scale,
                                const bool k_per_channel, const bool v_per_channel,
                                const SlotResolver resolver, const int64_t total_elems,
                                const int kv_hidden_size, const int key_stride, const int value_stride,
                                const int64_t num_slots) {
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t tid = threadIdx.x + static_cast<int64_t>(blockIdx.x) * blockDim.x;
       tid < total_elems;
       tid += stride) {
    const int token_id = static_cast<int>(tid / kv_hidden_size);
    const int hidden_offset = static_cast<int>(tid % kv_hidden_size);

    const int slot = resolver(token_id);
    // slot < 0 means "do not write this token" (unmapped block, or an explicit -1 in slot_mapping
    // for a prefix-cache hit / rejected speculative token). The Q of such a token still attends.
    if (slot < 0 || slot >= num_slots) {
      continue;
    }

    const int64_t key_id = static_cast<int64_t>(token_id) * key_stride + hidden_offset;
    const int64_t dst_id = static_cast<int64_t>(slot) * kv_hidden_size + hidden_offset;
    // hidden_offset is (kv_head * head_size + channel), which is exactly the PER_CHANNEL scale
    // index. For an unquantized cache the scale pointers are null and this compiles to a copy.
    key_cache[dst_id] =
        QuantizeToCache<T, TCACHE>(key[key_id], GetCacheScale(k_scale, hidden_offset, k_per_channel));
    // In LATENT (MLA) mode there is no separate value tensor or value cache: V is the leading
    // v_head_size channels of the latent row that was just written above.
    if (value_cache != nullptr) {
      const int64_t value_id = static_cast<int64_t>(token_id) * value_stride + hidden_offset;
      value_cache[dst_id] =
          QuantizeToCache<T, TCACHE>(value[value_id], GetCacheScale(v_scale, hidden_offset, v_per_channel));
    }
  }
}

template <typename T, typename TCACHE, typename SlotResolver>
Status LaunchReshapeAndCacheImpl(const T* key, const T* value, TCACHE* key_cache, TCACHE* value_cache,
                                 const float* k_scale, const float* v_scale, const bool k_per_channel,
                                 const bool v_per_channel, const SlotResolver& resolver, const int token_count,
                                 const int kv_hidden_size, const int key_stride, const int value_stride,
                                 const int64_t num_slots, cudaStream_t stream, const int max_threads_per_block) {
  const int64_t total_elems = static_cast<int64_t>(token_count) * kv_hidden_size;
  if (total_elems == 0) {
    return Status::OK();
  }
  const int threads = static_cast<int>(std::min<int64_t>(max_threads_per_block, total_elems));
  const int blocks = static_cast<int>(std::min<int64_t>((total_elems + threads - 1) / threads, 65535));
  ReshapeAndCache<T, TCACHE, SlotResolver><<<blocks, threads, 0, stream>>>(
      key, value, key_cache, value_cache, k_scale, v_scale, k_per_channel, v_per_channel, resolver, total_elems,
      kv_hidden_size, key_stride, value_stride, num_slots);
  return CUDA_CALL(cudaGetLastError());
}

template <typename T, typename TCACHE, typename SlotResolver>
__global__ void ReshapeAndCacheHeads(const T* input, TCACHE* cache, const float* static_scale,
                                     bool per_channel, SlotResolver resolver, int head_size, int kv_num_heads,
                                     int input_stride, int64_t num_slots) {
  const int token = blockIdx.x;
  const int head = blockIdx.y;
  const int channel = threadIdx.x;
  const int slot = resolver(token);
  if (slot < 0 || slot >= num_slots) return;
  // Staging buffer for the INT4 nibble pack below.
  extern __shared__ float shared_values[];
  float value = channel < head_size
                    ? static_cast<float>(input[static_cast<int64_t>(token) * input_stride + head * head_size + channel])
                    : 0.0f;
  const int64_t scale_index = static_cast<int64_t>(slot) * kv_num_heads + head;
  const float scale = channel < head_size ? GetCacheScale(static_scale, head * head_size + channel, per_channel) : 1.0f;
  if constexpr (std::is_same_v<TCACHE, uint8_t>) {
    const float scaled = scale == 0.0f ? 0.0f : value / scale;
    const float clamped = fminf(static_cast<float>(kInt4Max), fmaxf(static_cast<float>(kInt4Min), scaled));
    shared_values[channel] = static_cast<float>(__float2int_rn(clamped) - kInt4Min);
    __syncthreads();
    if (channel < (head_size + 1) / 2) {
      const int low = static_cast<int>(shared_values[2 * channel]);
      const int high = 2 * channel + 1 < head_size ? static_cast<int>(shared_values[2 * channel + 1]) : -kInt4Min;
      cache[scale_index * ((head_size + 1) / 2) + channel] = static_cast<uint8_t>(low | (high << 4));
    }
  } else if (channel < head_size) {
    cache[scale_index * head_size + channel] = QuantizeToCache<float, TCACHE>(value, scale);
  }
}

template <typename T, typename TCACHE, typename SlotResolver>
Status LaunchCacheHeads(const T* key, const T* value, PagedAttentionData<T, TCACHE>& data,
                        const PagedAttentionParameters& parameters, SlotResolver resolver,
                        int key_stride, int value_stride, cudaStream_t stream) {
  int threads = 1;
  while (threads < parameters.head_size) threads <<= 1;
  const dim3 grid(parameters.token_count, parameters.kv_num_heads);
  const int64_t num_slots = static_cast<int64_t>(parameters.num_blocks) * parameters.block_size;
  ReshapeAndCacheHeads<<<grid, threads, threads * sizeof(float), stream>>>(
      key, data.key_cache, data.k_scale, parameters.k_quant_type == KVQuantizationType::PER_CHANNEL, resolver,
      parameters.head_size, parameters.kv_num_heads, key_stride, num_slots);
  CUDA_RETURN_IF_ERROR(cudaGetLastError());
  if (data.value_cache != nullptr) {
    ReshapeAndCacheHeads<<<grid, threads, threads * sizeof(float), stream>>>(
        value, data.value_cache, data.v_scale, parameters.v_quant_type == KVQuantizationType::PER_CHANNEL, resolver,
        parameters.head_size, parameters.kv_num_heads, value_stride, num_slots);
  }
  return CUDA_CALL(cudaGetLastError());
}

template <typename T, typename TCACHE>
Status LaunchReshapeAndCache(const T* key, const T* value, TCACHE* key_cache, TCACHE* value_cache,
                             const float* k_scale, const float* v_scale, const bool k_per_channel,
                             const bool v_per_channel, const int* block_table,
                             const int* past_seqlens, const int* cumulative_seqlens_q,
                             const int* sequence_validity, const int* slot_mapping,
                             const int batch_size, const int max_num_blocks_per_seq, const int token_count,
                             const int kv_hidden_size, const int block_size, const int num_blocks,
                             const int key_stride, const int value_stride, cudaStream_t stream,
                             const int max_threads_per_block, const int* tree_row_invalid = nullptr) {
  const int64_t num_slots = static_cast<int64_t>(num_blocks) * block_size;
  if (slot_mapping != nullptr) {
    ExplicitSlotResolver resolver{
        slot_mapping, cumulative_seqlens_q, sequence_validity, batch_size, tree_row_invalid};
    return LaunchReshapeAndCacheImpl<T, TCACHE, ExplicitSlotResolver>(
        key, value, key_cache, value_cache, k_scale, v_scale, k_per_channel, v_per_channel, resolver,
        token_count, kv_hidden_size, key_stride, value_stride, num_slots, stream, max_threads_per_block);
  }
  DerivedSlotResolver resolver{
      block_table, past_seqlens, cumulative_seqlens_q, sequence_validity,
      batch_size, max_num_blocks_per_seq, block_size, tree_row_invalid};
  return LaunchReshapeAndCacheImpl<T, TCACHE, DerivedSlotResolver>(
      key, value, key_cache, value_cache, k_scale, v_scale, k_per_channel, v_per_channel, resolver,
      token_count, kv_hidden_size, key_stride, value_stride, num_slots, stream, max_threads_per_block);
}

// Exact attention-sink epilogue. FlashAttention returns
//   lse[t,h] = log(sum_j exp(x_j))  and  o[t,h] = (sum_j exp(x_j) v_j) / sum_j exp(x_j),
// and a sink only adds the extra logit s_h to the denominator, so the corrected output is the
// elementwise rescale  o *= exp(lse) / (exp(lse) + exp(s_h)) = 1 / (1 + exp(s_h - lse)).
// This is numerically stable for both signs of (s_h - lse), needs no change to the Flash kernel,
// and composes with sliding window, softcap and GQA grouping because lse already reflects the mask.
template <typename T>
__global__ void ApplyHeadSink(T* __restrict__ output, const float* __restrict__ softmax_lse,
                              const T* __restrict__ head_sink, const int token_count, const int num_heads,
                              const int head_size, const int64_t total_elems) {
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  const int64_t num_heads_times_head = static_cast<int64_t>(num_heads) * head_size;
  for (int64_t tid = threadIdx.x + static_cast<int64_t>(blockIdx.x) * blockDim.x;
       tid < total_elems;
       tid += stride) {
    const int head_id = static_cast<int>((tid / head_size) % num_heads);
    const int token_id = static_cast<int>(tid / num_heads_times_head);
    // Varlen LSE layout is [num_heads, token_count] (Flash's unpadded_lse with num_splits <= 1).
    const float lse = softmax_lse[static_cast<int64_t>(head_id) * token_count + token_id];
    const float sink = (head_sink == nullptr) ? 0.0f : static_cast<float>(head_sink[head_id]);
    // lse == +inf marks a fully masked row (output already zero) -> factor 1; lse == -inf gives
    // factor 0. expf saturates correctly in both cases, so no special casing is needed.
    const float factor = 1.0f / (1.0f + expf(sink - lse));
    output[tid] = static_cast<T>(static_cast<float>(output[tid]) * factor);
  }
}

template <typename T>
Status LaunchApplyHeadSink(T* output, const float* softmax_lse, const T* head_sink, const int token_count,
                           const int num_heads, const int head_size, cudaStream_t stream,
                           const int max_threads_per_block) {
  const int64_t total_elems = static_cast<int64_t>(token_count) * num_heads * head_size;
  if (total_elems == 0) {
    return Status::OK();
  }
  const int threads = static_cast<int>(std::min<int64_t>(max_threads_per_block, total_elems));
  const int blocks = static_cast<int>(std::min<int64_t>((total_elems + threads - 1) / threads, 65535));
  ApplyHeadSink<T><<<blocks, threads, 0, stream>>>(output, softmax_lse, head_sink, token_count, num_heads,
                                                   head_size, total_elems);
  return CUDA_CALL(cudaGetLastError());
}

// A windowed gather starts at a multiple of this many keys, so that every key tile a prefill kernel reads at the
// window's left edge is gathered: FlashAttention's kBlockN (flash::GetPagedKvGatherAlignment) and the 128-row key tiles
// of cuDNN SDPA.
constexpr int kPagedKvWindowGatherAlignment = 256;
static_assert(kPagedKvWindowGatherAlignment % flash::GetPagedKvGatherAlignment(64) == 0 &&
                  kPagedKvWindowGatherAlignment % flash::GetPagedKvGatherAlignment(128) == 0,
              "the window gather alignment must cover FlashAttention's key tiles");

// Gather paged KV into packed-varlen [total_kv_tokens, out_num_heads, head_size], dequantizing on
// the fly when the cache is quantized. out_num_heads == num_heads expands GQA groups (what the
// CUTLASS memory-efficient kernel needs); out_num_heads == kv_num_heads keeps the grouped layout
// (what FlashAttention's non-paged varlen entry point needs).
// total_elems = total_kv_tokens * out_num_heads * head_size can exceed INT32_MAX for realistic
// large-context GQA configs (e.g., 2M tokens * 64 * 128 = 16.4B), so the linear index is int64_t
// and the kernel uses a grid-stride loop instead of a single (tid >= total_elems) early-exit.
template <typename T, typename TCACHE>
__global__ void GatherAndExpandPagedKVCache(const TCACHE* __restrict__ key_cache,
                                            const TCACHE* __restrict__ value_cache,
                                            T* __restrict__ gathered_key,
                                            T* __restrict__ gathered_value,
                                            const float* __restrict__ k_scale,
                                            const float* __restrict__ v_scale,
                                            const bool k_per_channel,
                                            const bool v_per_channel,
                                            const int* __restrict__ block_table,
                                            const int* __restrict__ cumulative_seqlens_kv,
                                            const int batch_size,
                                            const int num_heads,
                                            const int kv_num_heads,
                                            const int head_size,
                                            const int block_size,
                                            const int max_num_blocks_per_seq,
                                            const int* __restrict__ cumulative_seqlens_q,
                                            const int local_window_size,
                                            const int64_t total_elems) {
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  const int64_t num_heads_times_head = static_cast<int64_t>(num_heads) * head_size;
  const int q_kv_head_ratio = num_heads / kv_num_heads;
  const int64_t page_stride = static_cast<int64_t>(block_size) * kv_num_heads * head_size;
  const bool windowed = cumulative_seqlens_q != nullptr && local_window_size > 0;
  const int window_batch = windowed ? static_cast<int>(blockIdx.y) : 0;
  const int window_length = windowed ? cumulative_seqlens_kv[window_batch + 1] -
                                           cumulative_seqlens_kv[window_batch]
                                     : 0;
  const int query_length = windowed ? cumulative_seqlens_q[window_batch + 1] -
                                          cumulative_seqlens_q[window_batch]
                                    : 0;
  const int gather_alignment = kPagedKvWindowGatherAlignment;
  const int first_token = windowed ? max(0, window_length - query_length - (local_window_size - 1)) /
                                         gather_alignment * gather_alignment
                                   : 0;
  const int64_t active_elems = windowed ? static_cast<int64_t>(window_length - first_token) * num_heads_times_head
                                        : total_elems;

  for (int64_t element = threadIdx.x + static_cast<int64_t>(blockIdx.x) * blockDim.x;
       element < active_elems;
       element += stride) {
    const int64_t tid = windowed ? static_cast<int64_t>(cumulative_seqlens_kv[window_batch] + first_token) *
                                           num_heads_times_head +
                                       element
                                 : element;
    const int h = static_cast<int>(tid % head_size);
    const int head_id = static_cast<int>((tid / head_size) % num_heads);
    const int token_id = static_cast<int>(tid / num_heads_times_head);

    // cumulative_seqlens_kv is a prefix sum of non-negative per-batch KV lengths
    // (past_seqlens[i] + new_tokens[i]), so it is monotonically non-decreasing for
    // any valid op input — the same assumption the previous linear scan made.
    // Binary-search for the batch this token belongs to: log2(batch_size) is strictly
    // better than the linear scan, which ran once per (token, head, h) element and
    // multiplied its cost by num_heads * head_size.
    int left = windowed ? window_batch : 0;
    int right = windowed ? window_batch : batch_size;
    while (left < right) {
      const int mid = left + (right - left) / 2;
      if (token_id < cumulative_seqlens_kv[mid + 1]) {
        right = mid;
      } else {
        left = mid + 1;
      }
    }
    const int batch_id = left;

    // Defensive: a malformed cumulative_seqlens_kv (or a total_kv_tokens that disagrees with it)
    // would leave batch_id == batch_size and walk off the end of block_table.
    if (batch_id >= batch_size) {
      continue;
    }

    const int pos = token_id - cumulative_seqlens_kv[batch_id];
    const int block_idx_in_seq = pos / block_size;
    const int block_offset = pos % block_size;
    if (block_idx_in_seq >= max_num_blocks_per_seq) {
      continue;
    }
    const int block_id = block_table[batch_id * max_num_blocks_per_seq + block_idx_in_seq];
    if (block_id < 0) {
      gathered_key[tid] = static_cast<T>(0.f);
      gathered_value[tid] = static_cast<T>(0.f);
      continue;
    }

    // GQA expansion: each output head maps to kv_head_id = head_id / (num_heads / kv_num_heads).
    // For MHA (num_heads == kv_num_heads) this is the identity.
    const int kv_head_id = head_id / q_kv_head_ratio;
    const int channel_index = kv_head_id * head_size + h;

    const int64_t paged_idx = static_cast<int64_t>(block_id) * page_stride +
                              static_cast<int64_t>(block_offset) * kv_num_heads * head_size +
                              kv_head_id * head_size +
                              h;

    gathered_key[tid] = static_cast<T>(ReadPagedCache(key_cache, paged_idx) *
                                       GetCacheScale(k_scale, channel_index, k_per_channel));
    gathered_value[tid] = static_cast<T>(ReadPagedCache(value_cache, paged_idx) *
                                         GetCacheScale(v_scale, channel_index, v_per_channel));
  }
}

template <typename T, int StaticHeadSize, int StaticKvHeads>
__global__ void GatherInt8PagedKVCacheVectorized(
    const int8_t* __restrict__ key_cache, const int8_t* __restrict__ value_cache,
    T* __restrict__ gathered_key, T* __restrict__ gathered_value,
    const float* __restrict__ k_scale, const float* __restrict__ v_scale,
    const bool k_per_channel, const bool v_per_channel,
    const int* __restrict__ block_table, const int* __restrict__ cumulative_seqlens_kv,
    const int block_size, const int max_num_blocks_per_seq,
    const int* __restrict__ cumulative_seqlens_q, const int local_window_size,
    const int kv_num_heads, const int head_size) {
  constexpr int kVectorSize = 8;
  const int effective_head_size = StaticHeadSize == 0 ? head_size : StaticHeadSize;
  const int hidden_size = (StaticKvHeads == 0 ? kv_num_heads : StaticKvHeads) * effective_head_size;
  const int vectors_per_token = hidden_size / kVectorSize;
  const int batch_id = blockIdx.y;
  const int first_kv = cumulative_seqlens_kv[batch_id];
  const int kv_length = cumulative_seqlens_kv[batch_id + 1] - first_kv;
  const bool windowed = cumulative_seqlens_q != nullptr && local_window_size > 0;
  const int query_length = windowed ? cumulative_seqlens_q[batch_id + 1] - cumulative_seqlens_q[batch_id] : 0;
  const int gather_alignment = kPagedKvWindowGatherAlignment;
  const int first_token = windowed ? max(0, kv_length - query_length - (local_window_size - 1)) /
                                         gather_alignment * gather_alignment
                                   : 0;
  const int64_t vector_count = static_cast<int64_t>(kv_length - first_token) * vectors_per_token;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t vector_index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       vector_index < vector_count; vector_index += stride) {
    const int token = first_token + static_cast<int>(vector_index / vectors_per_token);
    const int channel = static_cast<int>(vector_index % vectors_per_token) * kVectorSize;
    const int page = token / block_size;
    if (page >= max_num_blocks_per_seq) {
      continue;
    }
    const int block_id = block_table[batch_id * max_num_blocks_per_seq + page];
    alignas(16) T key_values[kVectorSize];
    alignas(16) T value_values[kVectorSize];
    uint2 key_bits = make_uint2(0, 0);
    uint2 value_bits = make_uint2(0, 0);
    if (block_id >= 0) {
      const int64_t source = (static_cast<int64_t>(block_id) * block_size + token % block_size) * hidden_size + channel;
      key_bits = *reinterpret_cast<const uint2*>(key_cache + source);
      value_bits = *reinterpret_cast<const uint2*>(value_cache + source);
    }
#pragma unroll
    for (int offset = 0; offset < kVectorSize; ++offset) {
      const uint32_t key_word = offset < 4 ? key_bits.x : key_bits.y;
      const uint32_t value_word = offset < 4 ? value_bits.x : value_bits.y;
      const int8_t key_byte = static_cast<int8_t>(key_word >> ((offset % 4) * 8));
      const int8_t value_byte = static_cast<int8_t>(value_word >> ((offset % 4) * 8));
      key_values[offset] = block_id < 0 ? static_cast<T>(0.0f)
                                        : static_cast<T>(static_cast<float>(key_byte) *
                                                         GetCacheScale(k_scale, channel + offset, k_per_channel));
      value_values[offset] = block_id < 0 ? static_cast<T>(0.0f)
                                          : static_cast<T>(static_cast<float>(value_byte) *
                                                           GetCacheScale(v_scale, channel + offset, v_per_channel));
    }
    const int64_t destination = (static_cast<int64_t>(first_kv) + token) * hidden_size + channel;
    *reinterpret_cast<uint4*>(gathered_key + destination) = *reinterpret_cast<const uint4*>(key_values);
    *reinterpret_cast<uint4*>(gathered_value + destination) = *reinterpret_cast<const uint4*>(value_values);
  }
}

template <typename T, typename TCACHE>
Status LaunchGatherAndExpandPagedKVCache(const TCACHE* key_cache, const TCACHE* value_cache,
                                         T* gathered_key, T* gathered_value,
                                         const float* k_scale, const float* v_scale,
                                         const bool k_per_channel, const bool v_per_channel,
                                         const int* block_table, const int* cumulative_seqlens_kv,
                                         const int batch_size, const int num_heads,
                                         const int kv_num_heads, const int head_size,
                                         const int block_size, const int max_num_blocks_per_seq,
                                         const int total_kv_tokens, cudaStream_t stream,
                                         const int max_threads_per_block,
                                         const int* cumulative_seqlens_q = nullptr,
                                         const int local_window_size = -1,
                                         const int max_query_len = 0,
                                         const bool use_int8_vectorized_gather = false,
                                         const int max_kv_len = 0) {
  const int64_t total_elems = static_cast<int64_t>(total_kv_tokens) * num_heads * head_size;
  if (total_elems == 0) {
    return Status::OK();
  }
  const bool windowed = cumulative_seqlens_q != nullptr && local_window_size > 0;
  const int gather_alignment = kPagedKvWindowGatherAlignment;
  const int64_t launch_tokens = windowed ? std::min<int64_t>(
                                               total_kv_tokens, static_cast<int64_t>(max_query_len) + local_window_size +
                                                                    gather_alignment - 1)
                                         : total_kv_tokens;
  if constexpr (std::is_same_v<TCACHE, int8_t> && sizeof(T) == 2) {
    const bool aligned_cache = reinterpret_cast<uintptr_t>(key_cache) % alignof(uint2) == 0 &&
                               reinterpret_cast<uintptr_t>(value_cache) % alignof(uint2) == 0;
    if (use_int8_vectorized_gather && aligned_cache && num_heads == kv_num_heads && head_size % 8 == 0 &&
        batch_size <= 65535) {
      constexpr int kThreads = 256;
      const int64_t row_tokens = windowed ? launch_tokens : std::min<int64_t>(total_kv_tokens, max_kv_len > 0 ? max_kv_len : total_kv_tokens);
      const int64_t vector_count = row_tokens * kv_num_heads * (head_size / 8);
      const int vector_blocks = static_cast<int>(std::min<int64_t>((vector_count + kThreads - 1) / kThreads, 4096));
      const dim3 vector_grid(vector_blocks, batch_size);
      if (head_size == 128 && kv_num_heads == 8) {
        GatherInt8PagedKVCacheVectorized<T, 128, 8><<<vector_grid, kThreads, 0, stream>>>(
            key_cache, value_cache, gathered_key, gathered_value, k_scale, v_scale, k_per_channel, v_per_channel,
            block_table, cumulative_seqlens_kv, block_size, max_num_blocks_per_seq,
            cumulative_seqlens_q, local_window_size, kv_num_heads, head_size);
      } else {
        GatherInt8PagedKVCacheVectorized<T, 0, 0><<<vector_grid, kThreads, 0, stream>>>(
            key_cache, value_cache, gathered_key, gathered_value, k_scale, v_scale, k_per_channel, v_per_channel,
            block_table, cumulative_seqlens_kv, block_size, max_num_blocks_per_seq,
            cumulative_seqlens_q, local_window_size, kv_num_heads, head_size);
      }
      return CUDA_CALL(cudaGetLastError());
    }
  }
  const int64_t launch_elems = launch_tokens * num_heads * head_size;
  // The kernel uses a grid-stride loop, so the block count is clamped rather than allowed to
  // overflow int for very large contexts.
  const int threads = static_cast<int>(std::min<int64_t>(max_threads_per_block, launch_elems));
  const int blocks = static_cast<int>(std::min<int64_t>((launch_elems + threads - 1) / threads, 65535));
  const dim3 grid(blocks, windowed ? batch_size : 1);
  GatherAndExpandPagedKVCache<T, TCACHE><<<grid, threads, 0, stream>>>(
      key_cache, value_cache, gathered_key, gathered_value, k_scale, v_scale, k_per_channel, v_per_channel,
      block_table, cumulative_seqlens_kv,
      batch_size, num_heads, kv_num_heads, head_size,
      block_size, max_num_blocks_per_seq, cumulative_seqlens_q, local_window_size, total_elems);
  return CUDA_CALL(cudaGetLastError());
}

////////// Paged decode attention (flash-decoding style, reads the paged cache in place)
//
// Selected when the static shapes say the step is decode-shaped (token_count == batch_size). Unlike
// the gather-based path it never materializes a dense FP16 copy of the live context: K and V are
// read straight out of their pages and dequantized in registers, so a decode step touches the KV
// cache exactly once at its stored precision.
//
// The shape test is a heuristic, not a proof: token_count == batch_size does not guarantee that
// every sequence contributes exactly one query token (one may contribute two while another
// contributes none). The kernel is therefore indexed by *global query token* and derives both the
// owning sequence and the token's position inside it from cumulative_seqlens_q on device, so it
// stays correct for arbitrary ragged input -- including full prefill. Correctness never depends on
// the host heuristic being right, only speed. See
// docs/contrib_ops/cuda/paged_attention.md section 4.7.
//
// Both scales are folded instead of applied per element, which is exact and free:
//   * K: q'_c = q_c * k_scale_c, so dot(q', k_raw) == dot(q, dequant(k)). PER_TENSOR degenerates to
//     a uniform pre-scale of Q, which is why no separate code path is needed.
//   * V: out_c = (sum_t p_t * v_raw[t][c]) * v_scale_c -- the scale does not depend on t, so it
//     factors out of the accumulation entirely and is applied once in the reduce kernel. It also
//     never enters the softmax denominator.
//
// The KV range of a sequence is split across `num_splits` CTAs; each emits a partial
// (max, denominator, unnormalized accumulator) triple that PagedDecodeReduce combines.

constexpr int kPagedDecodeThreads = 128;
constexpr int kPagedDecodeTile = 128;  // KV tokens scored per iteration
constexpr int kPagedDecodeMaxSplits = 64;

// Cache element -> float. Identical to DequantizeFromCache with a scale of 1, kept separate because
// the decode kernel folds the scales into Q and into the output instead of applying them per read.
template <typename TCACHE>
__device__ __forceinline__ float CacheToFloat(const TCACHE value) {
#if defined(USE_FP8_KV_CACHE) && !defined(DISABLE_FLOAT8_TYPES)
  if constexpr (std::is_same<TCACHE, Float8E4M3FN>::value) {
    return value.ToFloat();
  } else  // NOLINT(readability/braces)
#endif
  {
    return static_cast<float>(value);
  }
}

template <typename TCACHE>
__device__ __forceinline__ float4 ReadPagedCacheVec4(const TCACHE* cache, int64_t base_index) {
  // The address decides, not the index: an I/O-bound cache may start at any element.
  const bool aligned = reinterpret_cast<uintptr_t>(cache + base_index) % (4 * sizeof(TCACHE)) == 0;
  if constexpr (std::is_same_v<TCACHE, int8_t>) {
    if (aligned) {
      const char4 v = *reinterpret_cast<const char4*>(cache + base_index);
      return make_float4(static_cast<float>(v.x), static_cast<float>(v.y),
                         static_cast<float>(v.z), static_cast<float>(v.w));
    }
  } else if constexpr (std::is_same_v<TCACHE, half>) {
    if (aligned) {
      const uint2 raw = *reinterpret_cast<const uint2*>(cache + base_index);
      const half2 h0 = *reinterpret_cast<const half2*>(&raw.x);
      const half2 h1 = *reinterpret_cast<const half2*>(&raw.y);
      const float2 f0 = __half22float2(h0);
      const float2 f1 = __half22float2(h1);
      return make_float4(f0.x, f0.y, f1.x, f1.y);
    }
  } else if constexpr (std::is_same_v<TCACHE, __nv_bfloat16>) {
    if (aligned) {
      const uint2 raw = *reinterpret_cast<const uint2*>(cache + base_index);
      const __nv_bfloat162 b0 = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
      const __nv_bfloat162 b1 = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
      const float2 f0 = __bfloat1622float2(b0);
      const float2 f1 = __bfloat1622float2(b1);
      return make_float4(f0.x, f0.y, f1.x, f1.y);
    }
  }
  return make_float4(ReadPagedCache(cache, base_index + 0),
                     ReadPagedCache(cache, base_index + 1),
                     ReadPagedCache(cache, base_index + 2),
                     ReadPagedCache(cache, base_index + 3));
}

// Number of channel groups the PV accumulation is split into. When head_size < blockDim, several
// groups of `head_size` threads each walk a disjoint subset of the tile's tokens and their partial
// accumulators are summed at the end; this keeps every thread busy and keeps the V reads
// warp-contiguous in the channel dimension.
__host__ __device__ __forceinline__ int PagedDecodeChannelGroups(const int head_size) {
  return head_size >= kPagedDecodeThreads ? 1 : (kPagedDecodeThreads / head_size);
}

template <typename T, typename TCACHE>
__global__ void PagedDecodeSplitKV(const T* __restrict__ query,
                                   const TCACHE* __restrict__ key_cache,
                                   const TCACHE* __restrict__ value_cache,
                                   const float* __restrict__ k_scale,
                                   const int* __restrict__ cumulative_seqlens_q,
                                   const int* __restrict__ cumulative_seqlens_kv,
                                   const int* __restrict__ block_table,
                                   float* __restrict__ partial_out,
                                   float* __restrict__ partial_max,
                                   float* __restrict__ partial_sum,
                                   const int batch_size,
                                   const int num_heads,
                                   const int kv_num_heads,
                                   const int head_size,
                                   const int block_size,
                                   const int max_num_blocks_per_seq,
                                   const int token_count,
                                   const int num_splits,
                                   const float scale,
                                   const float softcap,
                                   const int local_window_size,
                                   const bool is_causal,
                                   const bool k_per_channel,
                                   const int32_t* __restrict__ tree_parent_ids = nullptr) {
  extern __shared__ float paged_decode_smem[];
  const int channel_groups = PagedDecodeChannelGroups(head_size);
  const int acc_elems = channel_groups * head_size;
  // Carve the dynamic block into: Q (head_size), the tile's logits (kPagedDecodeTile), the output
  // accumulator (acc_elems), a block-reduction scratchpad (kPagedDecodeThreads) and the tile's
  // resolved page ids (kPagedDecodeTile ints).
  float* q_sh = paged_decode_smem;
  float* logits_sh = q_sh + head_size;
  float* acc_sh = logits_sh + kPagedDecodeTile;
  float* red_sh = acc_sh + acc_elems;
  int* block_id_sh = reinterpret_cast<int*>(red_sh + kPagedDecodeThreads);

  const int head_id = blockIdx.x;
  const int token_id = blockIdx.y;
  const int split_id = blockIdx.z;
  const int tid = threadIdx.x;

  // One CTA owns one (query token, query head) pair. cumulative_seqlens_q is non-decreasing, so
  // this binary search returns the first sequence whose exclusive end exceeds token_id -- the
  // owning sequence -- and skips sequences that contribute no token at all.
  int left = 0;
  int right = batch_size;
  while (left < right) {
    const int mid = left + (right - left) / 2;
    if (token_id < cumulative_seqlens_q[mid + 1]) {
      right = mid;
    } else {
      left = mid + 1;
    }
  }
  const int batch_id = left;
  // Defensive: a cumulative_seqlens_q whose total disagrees with token_count would otherwise walk
  // off the end of cumulative_seqlens_kv and block_table. Uniform across the block.
  if (batch_id >= batch_size) {
    return;
  }

  const int64_t partial_head_index =
      (static_cast<int64_t>(split_id) * token_count + token_id) * num_heads + head_id;

  // Resolve the query position even for non-causal attention: the left window stays anchored
  // there, while the right bound expands to the full live context.
  const int seq_q_start = cumulative_seqlens_q[batch_id];
  const int q_index = token_id - seq_q_start;
  const int q_len = cumulative_seqlens_q[batch_id + 1] - seq_q_start;
  const int seq_kv_len = cumulative_seqlens_kv[batch_id + 1] - cumulative_seqlens_kv[batch_id];
  const int past_len = seq_kv_len - q_len;
  const bool is_tree = tree_parent_ids != nullptr && q_len > 0 && tree_parent_ids[seq_q_start] != -2;
  uint32_t tree_mask = 0u;
  int eff_q_pos = q_index;
  if (is_tree) {
    int cur = q_index;
    int depth = -1;
    for (int step = 0; step < 32 && cur >= 0 && cur < q_len; ++step) {
      if (local_window_size <= 0 || step < local_window_size) {
        tree_mask |= (uint32_t{1} << cur);
      }
      ++depth;
      const int next_parent = tree_parent_ids[seq_q_start + cur];
      cur = (next_parent >= 0 && next_parent < cur) ? next_parent : -1;
    }
    eff_q_pos = max(0, depth);
  }
  const int query_end = past_len + q_index + 1;
  const int window_anchor_end = past_len + eff_q_pos + 1;
  const int kv_len = is_causal ? query_end : seq_kv_len;

  // Sliding window matches FlashAttention's window_size_left = local_window_size - 1.
  const int tokens_per_split = (kv_len + num_splits - 1) / num_splits;
  int kv_begin = split_id * tokens_per_split;
  const int kv_end = min(kv_len, kv_begin + tokens_per_split);
  if (local_window_size > 0) {
    kv_begin = max(kv_begin, window_anchor_end - local_window_size);
  }

  if (kv_begin >= kv_end) {
    if (tid == 0) {
      partial_max[partial_head_index] = -FLT_MAX;
      partial_sum[partial_head_index] = 0.0f;
    }
    return;
  }

  const int kv_head_id = head_id / (num_heads / kv_num_heads);
  const int64_t head_offset_in_page = static_cast<int64_t>(kv_head_id) * head_size;
  const int64_t token_stride_in_page = static_cast<int64_t>(kv_num_heads) * head_size;

  const T* q_ptr = query + (static_cast<int64_t>(token_id) * num_heads + head_id) * head_size;
  for (int c = tid; c < head_size; c += kPagedDecodeThreads) {
    q_sh[c] = static_cast<float>(q_ptr[c]) * GetCacheScale(k_scale, kv_head_id * head_size + c, k_per_channel);
  }
  for (int c = tid; c < acc_elems; c += kPagedDecodeThreads) {
    acc_sh[c] = 0.0f;
  }
  __syncthreads();

  constexpr int kNumWarps = kPagedDecodeThreads / 32;
  const int warp_id = tid / 32;
  const int lane_id = tid % 32;
  // FlashAttention computes softcap as scale_softmax * tanh(qk_raw * softmax_scale / softcap) with
  // scale_softmax == softcap (flash_api.cc), so the effective logit is
  // softcap * tanh(qk * scale / softcap). Match that exactly.
  const float softcap_scale = softcap > 0.0f ? (scale / softcap) : 0.0f;

  float m_state = -FLT_MAX;
  float l_state = 0.0f;

  // Fast register-resident online softmax path for head_size <= 256 (multiple of 4) and non-subbyte
  // caches: each warp independently scans every kNumWarps-th KV token using vectorized 4-channel
  // loads and combines across the 4 warps once after the loop, avoiding all per-tile barriers.
  if constexpr (!std::is_same_v<TCACHE, uint8_t>) {
    if (head_size <= 256 && (head_size & 3) == 0) {
      const int c0 = lane_id * 4;
      const int c1 = 128 + lane_id * 4;
      const bool has0 = c0 < head_size;
      const bool has1 = c1 < head_size;

      float q0_x = 0.f, q0_y = 0.f, q0_z = 0.f, q0_w = 0.f;
      float q1_x = 0.f, q1_y = 0.f, q1_z = 0.f, q1_w = 0.f;
      if (has0) {
        q0_x = q_sh[c0 + 0];
        q0_y = q_sh[c0 + 1];
        q0_z = q_sh[c0 + 2];
        q0_w = q_sh[c0 + 3];
      }
      if (has1) {
        q1_x = q_sh[c1 + 0];
        q1_y = q_sh[c1 + 1];
        q1_z = q_sh[c1 + 2];
        q1_w = q_sh[c1 + 3];
      }

      float v0_x = 0.f, v0_y = 0.f, v0_z = 0.f, v0_w = 0.f;
      float v1_x = 0.f, v1_y = 0.f, v1_z = 0.f, v1_w = 0.f;
      float m_w = -FLT_MAX;
      float l_w = 0.0f;

      for (int pos = kv_begin + warp_id; pos < kv_end; pos += kNumWarps) {
        if (is_tree && pos >= past_len) {
          const int draft_idx = pos - past_len;
          if (draft_idx >= 32 || ((tree_mask >> draft_idx) & 1u) == 0u) {
            continue;
          }
        }
        const int block_index = pos / block_size;
        const int block_id = block_index < max_num_blocks_per_seq
                                 ? block_table[batch_id * max_num_blocks_per_seq + block_index]
                                 : -1;
        if (block_id < 0) {
          continue;
        }
        const int64_t kv_offset =
            (static_cast<int64_t>(block_id) * block_size + (pos % block_size)) * token_stride_in_page +
            head_offset_in_page;

        float dot = 0.0f;
        if (has0) {
          const float4 k0 = ReadPagedCacheVec4(key_cache, kv_offset + c0);
          dot = fmaf(q0_x, k0.x, fmaf(q0_y, k0.y, fmaf(q0_z, k0.z, q0_w * k0.w)));
        }
        if (has1) {
          const float4 k1 = ReadPagedCacheVec4(key_cache, kv_offset + c1);
          dot = fmaf(q1_x, k1.x, fmaf(q1_y, k1.y, fmaf(q1_z, k1.z, fmaf(q1_w, k1.w, dot))));
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
          dot += __shfl_xor_sync(0xFFFFFFFFU, dot, offset);
        }

        const float logit = softcap > 0.0f ? softcap * tanhf(dot * softcap_scale) : dot * scale;
        const float m_new = fmaxf(m_w, logit);
        const float alpha = (m_w == -FLT_MAX) ? 0.0f : __expf(m_w - m_new);
        const float p = __expf(logit - m_new);
        l_w = l_w * alpha + p;
        m_w = m_new;

        if (has0) {
          const float4 fv0 = ReadPagedCacheVec4(value_cache, kv_offset + c0);
          v0_x = fmaf(v0_x, alpha, p * fv0.x);
          v0_y = fmaf(v0_y, alpha, p * fv0.y);
          v0_z = fmaf(v0_z, alpha, p * fv0.z);
          v0_w = fmaf(v0_w, alpha, p * fv0.w);
        }
        if (has1) {
          const float4 fv1 = ReadPagedCacheVec4(value_cache, kv_offset + c1);
          v1_x = fmaf(v1_x, alpha, p * fv1.x);
          v1_y = fmaf(v1_y, alpha, p * fv1.y);
          v1_z = fmaf(v1_z, alpha, p * fv1.z);
          v1_w = fmaf(v1_w, alpha, p * fv1.w);
        }
      }

      if (lane_id == 0) {
        logits_sh[warp_id] = m_w;
        logits_sh[kNumWarps + warp_id] = l_w;
      }
      __syncthreads();

      m_state = -FLT_MAX;
#pragma unroll
      for (int w = 0; w < kNumWarps; ++w) {
        if (logits_sh[kNumWarps + w] > 0.0f) {
          m_state = fmaxf(m_state, logits_sh[w]);
        }
      }
      l_state = 0.0f;
      float w_scale = 0.0f;
#pragma unroll
      for (int w = 0; w < kNumWarps; ++w) {
        const float lw = logits_sh[kNumWarps + w];
        const float ws = (lw > 0.0f && m_state > -FLT_MAX) ? __expf(logits_sh[w] - m_state) : 0.0f;
        l_state += lw * ws;
        if (w == warp_id) {
          w_scale = ws;
        }
      }

      v0_x *= w_scale;
      v0_y *= w_scale;
      v0_z *= w_scale;
      v0_w *= w_scale;
      v1_x *= w_scale;
      v1_y *= w_scale;
      v1_z *= w_scale;
      v1_w *= w_scale;

      for (int w = 0; w < kNumWarps; ++w) {
        if (warp_id == w) {
          if (has0) {
            acc_sh[c0 + 0] += v0_x;
            acc_sh[c0 + 1] += v0_y;
            acc_sh[c0 + 2] += v0_z;
            acc_sh[c0 + 3] += v0_w;
          }
          if (has1) {
            acc_sh[c1 + 0] += v1_x;
            acc_sh[c1 + 1] += v1_y;
            acc_sh[c1 + 2] += v1_z;
            acc_sh[c1 + 3] += v1_w;
          }
        }
        __syncthreads();
      }

      const int64_t out_base =
          ((static_cast<int64_t>(split_id) * token_count + token_id) * num_heads + head_id) * head_size;
      for (int c = tid; c < head_size; c += kPagedDecodeThreads) {
        partial_out[out_base + c] = acc_sh[c];
      }
      if (tid == 0) {
        partial_max[partial_head_index] = m_state;
        partial_sum[partial_head_index] = l_state;
      }
      return;
    }
  }

  for (int tile_begin = kv_begin; tile_begin < kv_end; tile_begin += kPagedDecodeTile) {
    const int tile_len = min(kPagedDecodeTile, kv_end - tile_begin);

    // ---- QK: one warp per KV token, 32 lanes cooperating on the head-size dot product ----
    for (int t = warp_id; t < tile_len; t += kNumWarps) {
      const int pos = tile_begin + t;
      const bool tree_masked =
          is_tree && pos >= past_len &&
          ((pos - past_len) >= 32 || ((tree_mask >> (pos - past_len)) & 1u) == 0u);
      const int block_index = pos / block_size;
      const int block_id = (!tree_masked && block_index < max_num_blocks_per_seq)
                               ? block_table[batch_id * max_num_blocks_per_seq + block_index]
                               : -1;
      float dot = 0.0f;
      if (block_id >= 0) {
        const int64_t key_offset =
            (static_cast<int64_t>(block_id) * block_size + (pos % block_size)) * token_stride_in_page +
            head_offset_in_page;
        for (int c = lane_id; c < head_size; c += 32) {
          dot += q_sh[c] * ReadPagedCache(key_cache, key_offset + c);
        }
      }
#pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1) {
        dot += __shfl_xor_sync(0xFFFFFFFFU, dot, offset);
      }
      if (lane_id == 0) {
        block_id_sh[t] = block_id;
        logits_sh[t] = block_id < 0 ? -FLT_MAX
                                    : (softcap > 0.0f ? softcap * tanhf(dot * softcap_scale) : dot * scale);
      }
    }
    __syncthreads();

    // ---- tile max ----
    float local_max = -FLT_MAX;
    for (int t = tid; t < tile_len; t += kPagedDecodeThreads) {
      local_max = fmaxf(local_max, logits_sh[t]);
    }
    red_sh[tid] = local_max;
    __syncthreads();
    for (int stride = kPagedDecodeThreads / 2; stride > 0; stride >>= 1) {
      if (tid < stride) {
        red_sh[tid] = fmaxf(red_sh[tid], red_sh[tid + stride]);
      }
      __syncthreads();
    }
    const float m_tile = red_sh[0];
    __syncthreads();

    // A tile whose pages are all unmapped contributes nothing and would otherwise make the
    // rescale factor exp(-FLT_MAX - -FLT_MAX) == 1 for masked entries.
    if (m_tile == -FLT_MAX) {
      continue;
    }

    const float m_new = fmaxf(m_state, m_tile);
    const float alpha = __expf(m_state - m_new);  // 0 on the first tile (m_state == -FLT_MAX)

    float local_sum = 0.0f;
    for (int t = tid; t < tile_len; t += kPagedDecodeThreads) {
      const float p = __expf(logits_sh[t] - m_new);
      logits_sh[t] = p;
      local_sum += p;
    }
    red_sh[tid] = local_sum;
    __syncthreads();
    for (int stride = kPagedDecodeThreads / 2; stride > 0; stride >>= 1) {
      if (tid < stride) {
        red_sh[tid] += red_sh[tid + stride];
      }
      __syncthreads();
    }
    const float sum_tile = red_sh[0];
    __syncthreads();

    l_state = l_state * alpha + sum_tile;
    m_state = m_new;

    // ---- PV: consecutive threads own consecutive channels so the V reads stay coalesced ----
    if (channel_groups == 1) {
      if (head_size <= 2 * kPagedDecodeThreads) {
        const int c0 = tid;
        const int c1 = tid + kPagedDecodeThreads;
        const bool has_c0 = c0 < head_size;
        const bool has_c1 = c1 < head_size;
        float acc0 = has_c0 ? acc_sh[c0] * alpha : 0.0f;
        float acc1 = has_c1 ? acc_sh[c1] * alpha : 0.0f;
        if (has_c0) {
          for (int t = 0; t < tile_len; ++t) {
            const int block_id = block_id_sh[t];
            if (block_id < 0) {
              continue;
            }
            const int pos = tile_begin + t;
            const int64_t value_offset =
                (static_cast<int64_t>(block_id) * block_size + pos % block_size) * token_stride_in_page +
                head_offset_in_page;
            const float prob = logits_sh[t];
            acc0 += prob * ReadPagedCache(value_cache, value_offset + c0);
            if (has_c1) {
              acc1 += prob * ReadPagedCache(value_cache, value_offset + c1);
            }
          }
          acc_sh[c0] = acc0;
          if (has_c1) acc_sh[c1] = acc1;
        }
      } else {
        for (int c = tid; c < head_size; c += kPagedDecodeThreads) {
          float acc = acc_sh[c] * alpha;
          for (int t = 0; t < tile_len; ++t) {
            const int block_id = block_id_sh[t];
            if (block_id < 0) {
              continue;
            }
            const int pos = tile_begin + t;
            const int64_t value_offset =
                (static_cast<int64_t>(block_id) * block_size + pos % block_size) * token_stride_in_page +
                head_offset_in_page;
            acc += logits_sh[t] * ReadPagedCache(value_cache, value_offset + c);
          }
          acc_sh[c] = acc;
        }
      }
    } else if (tid < acc_elems) {
      const int group = tid / head_size;
      const int c = tid - group * head_size;
      float acc = acc_sh[tid] * alpha;
      for (int t = group; t < tile_len; t += channel_groups) {
        const int block_id = block_id_sh[t];
        if (block_id < 0) {
          continue;
        }
        const int pos = tile_begin + t;
        const int64_t value_offset =
            (static_cast<int64_t>(block_id) * block_size + pos % block_size) * token_stride_in_page +
            head_offset_in_page;
        acc += logits_sh[t] * ReadPagedCache(value_cache, value_offset + c);
      }
      acc_sh[tid] = acc;
    }
    __syncthreads();
  }

  const int64_t out_base =
      ((static_cast<int64_t>(split_id) * token_count + token_id) * num_heads + head_id) * head_size;
  for (int c = tid; c < head_size; c += kPagedDecodeThreads) {
    float acc = 0.0f;
    for (int group = 0; group < channel_groups; ++group) {
      acc += acc_sh[group * head_size + c];
    }
    partial_out[out_base + c] = acc;
  }
  if (tid == 0) {
    partial_max[partial_head_index] = m_state;
    partial_sum[partial_head_index] = l_state;
  }
}

// Combine the per-split partials, apply the (folded) V scale and close the softmax. The attention
// sink enters here as one extra logit in the denominator, which is exactly what the FlashAttention
// path's ApplyHeadSink epilogue computes from the log-sum-exp.
template <typename T>
__global__ void PagedDecodeReduce(T* __restrict__ output,
                                  const float* __restrict__ partial_out,
                                  const float* __restrict__ partial_max,
                                  const float* __restrict__ partial_sum,
                                  const float* __restrict__ v_scale,
                                  const T* __restrict__ head_sink,
                                  const int num_heads,
                                  const int kv_num_heads,
                                  const int head_size,
                                  const int token_count,
                                  const int num_splits,
                                  const bool v_per_channel,
                                  const bool use_smooth_softmax) {
  __shared__ float weight_sh[kPagedDecodeMaxSplits];
  __shared__ float max_sh[kPagedDecodeMaxSplits];
  __shared__ float sum_sh[kPagedDecodeMaxSplits];

  const int head_id = blockIdx.x;
  const int token_id = blockIdx.y;
  const int tid = threadIdx.x;
  const int64_t row_base = (static_cast<int64_t>(token_id) * num_heads + head_id) * head_size;

  if (tid < num_splits) {
    const int64_t index = (static_cast<int64_t>(tid) * token_count + token_id) * num_heads + head_id;
    const float s_val = partial_sum[index];
    max_sh[tid] = s_val > 0.0f ? partial_max[index] : -FLT_MAX;
    sum_sh[tid] = s_val;
  }
  __syncthreads();

  float m_final = -FLT_MAX;
  for (int s = 0; s < num_splits; ++s) {
    m_final = fmaxf(m_final, max_sh[s]);
  }

  if (m_final == -FLT_MAX) {
    for (int c = tid; c < head_size; c += blockDim.x) {
      output[row_base + c] = static_cast<T>(0.0f);
    }
    return;
  }

  if (tid < num_splits) {
    weight_sh[tid] = sum_sh[tid] > 0.0f ? __expf(max_sh[tid] - m_final) : 0.0f;
  }
  __syncthreads();

  float l_final = 0.0f;
  for (int s = 0; s < num_splits; ++s) {
    l_final += sum_sh[s] * weight_sh[s];
  }
  if (use_smooth_softmax) {
    const float sink = head_sink == nullptr ? 0.0f : static_cast<float>(head_sink[head_id]);
    l_final += __expf(sink - m_final);
  }

  const float inv_l = l_final > 0.0f ? (1.0f / l_final) : 0.0f;
  const int kv_head_id = head_id / (num_heads / kv_num_heads);
  const int64_t head_stride = static_cast<int64_t>(token_count) * num_heads * head_size;
  const int64_t base_offset = (static_cast<int64_t>(token_id) * num_heads + head_id) * head_size;
  for (int c = tid; c < head_size; c += blockDim.x) {
    float acc = 0.0f;
    const float* col_ptr = partial_out + base_offset + c;
    for (int s = 0; s < num_splits; ++s) {
      const float w = weight_sh[s];
      if (w > 0.0f) {
        acc = fmaf(__ldg(col_ptr + static_cast<int64_t>(s) * head_stride), w, acc);
      }
    }
    output[row_base + c] = static_cast<T>(acc * inv_l *
                                          GetCacheScale(v_scale, kv_head_id * head_size + c, v_per_channel));
  }
}

// Splits are only worth it when there are not enough (query token, head) pairs to fill the device.
// max_kv_len only sizes the launch, so a replay-invariant upper bound is a valid argument: an
// over-estimate costs empty splits that exit after a single device read.
int ComputePagedDecodeSplits(const int token_count, const int num_heads, const int max_kv_len,
                             const int multi_processor_count) {
  const int base_ctas = token_count * num_heads;
  if (base_ctas <= 0 || base_ctas >= 8 * multi_processor_count) {
    return 1;
  }
  const int by_occupancy = (8 * multi_processor_count + base_ctas - 1) / base_ctas;
  const int by_length = (max_kv_len + kPagedDecodeTile - 1) / kPagedDecodeTile;
  return std::max(1, std::min(std::min(by_occupancy, by_length), kPagedDecodeMaxSplits));
}

size_t GetPagedDecodeSharedMemoryBytes(const int head_size) {
  const size_t float_elems = static_cast<size_t>(head_size) + kPagedDecodeTile +
                             static_cast<size_t>(PagedDecodeChannelGroups(head_size)) * head_size +
                             kPagedDecodeThreads;
  return float_elems * sizeof(float) + static_cast<size_t>(kPagedDecodeTile) * sizeof(int);
}

__device__ __forceinline__ uint32_t PackPagedBf16Pair(const __nv_bfloat16* p) {
  return *reinterpret_cast<const uint32_t*>(p);
}

__device__ __forceinline__ uint32_t PackPagedTwoBf16(__nv_bfloat16 lo, __nv_bfloat16 hi) {
  const __nv_bfloat162 v = __halves2bfloat162(lo, hi);
  return *reinterpret_cast<const uint32_t*>(&v);
}

__device__ __forceinline__ uint4 UnpackPagedInt8x8ScaledBf16(uint2 q8, const float (&sc)[8]) {
  const int8_t b0 = static_cast<int8_t>(q8.x & 0xFFu);
  const int8_t b1 = static_cast<int8_t>((q8.x >> 8) & 0xFFu);
  const int8_t b2 = static_cast<int8_t>((q8.x >> 16) & 0xFFu);
  const int8_t b3 = static_cast<int8_t>((q8.x >> 24) & 0xFFu);
  const int8_t b4 = static_cast<int8_t>(q8.y & 0xFFu);
  const int8_t b5 = static_cast<int8_t>((q8.y >> 8) & 0xFFu);
  const int8_t b6 = static_cast<int8_t>((q8.y >> 16) & 0xFFu);
  const int8_t b7 = static_cast<int8_t>((q8.y >> 24) & 0xFFu);
  const __nv_bfloat162 p0 = __floats2bfloat162_rn(static_cast<float>(b0) * sc[0], static_cast<float>(b1) * sc[1]);
  const __nv_bfloat162 p1 = __floats2bfloat162_rn(static_cast<float>(b2) * sc[2], static_cast<float>(b3) * sc[3]);
  const __nv_bfloat162 p2 = __floats2bfloat162_rn(static_cast<float>(b4) * sc[4], static_cast<float>(b5) * sc[5]);
  const __nv_bfloat162 p3 = __floats2bfloat162_rn(static_cast<float>(b6) * sc[6], static_cast<float>(b7) * sc[7]);
  return make_uint4(*reinterpret_cast<const uint32_t*>(&p0),
                    *reinterpret_cast<const uint32_t*>(&p1),
                    *reinterpret_cast<const uint32_t*>(&p2),
                    *reinterpret_cast<const uint32_t*>(&p3));
}

__device__ __forceinline__ uint4 UnpackPagedInt8x8RawBf16(uint2 q8) {
  const int8_t b0 = static_cast<int8_t>(q8.x & 0xFFu);
  const int8_t b1 = static_cast<int8_t>((q8.x >> 8) & 0xFFu);
  const int8_t b2 = static_cast<int8_t>((q8.x >> 16) & 0xFFu);
  const int8_t b3 = static_cast<int8_t>((q8.x >> 24) & 0xFFu);
  const int8_t b4 = static_cast<int8_t>(q8.y & 0xFFu);
  const int8_t b5 = static_cast<int8_t>((q8.y >> 8) & 0xFFu);
  const int8_t b6 = static_cast<int8_t>((q8.y >> 16) & 0xFFu);
  const int8_t b7 = static_cast<int8_t>((q8.y >> 24) & 0xFFu);
  const __nv_bfloat162 p0 = __floats2bfloat162_rn(static_cast<float>(b0), static_cast<float>(b1));
  const __nv_bfloat162 p1 = __floats2bfloat162_rn(static_cast<float>(b2), static_cast<float>(b3));
  const __nv_bfloat162 p2 = __floats2bfloat162_rn(static_cast<float>(b4), static_cast<float>(b5));
  const __nv_bfloat162 p3 = __floats2bfloat162_rn(static_cast<float>(b6), static_cast<float>(b7));
  return make_uint4(*reinterpret_cast<const uint32_t*>(&p0),
                    *reinterpret_cast<const uint32_t*>(&p1),
                    *reinterpret_cast<const uint32_t*>(&p2),
                    *reinterpret_cast<const uint32_t*>(&p3));
}

__device__ __forceinline__ uint32_t PackPagedBf16PairScaled(const __nv_bfloat16* p, float s0, float s1) {
  const __nv_bfloat162 v = __ldg(reinterpret_cast<const __nv_bfloat162*>(p));
  const __nv_bfloat162 res = __floats2bfloat162_rn(__bfloat162float(v.x) * s0, __bfloat162float(v.y) * s1);
  return *reinterpret_cast<const uint32_t*>(&res);
}

__device__ __forceinline__ uint32_t PackPagedBf16PairToFp16(const __nv_bfloat16* p) {
  const __nv_bfloat162 v = __ldg(reinterpret_cast<const __nv_bfloat162*>(p));
  const float2 f = __bfloat1622float2(v);
  const __half2 h = __floats2half2_rn(f.x, f.y);
  return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ uint32_t PackPagedBf16PairToFp16Scaled(const __nv_bfloat16* p, float inv_scale) {
  const __nv_bfloat162 v = __ldg(reinterpret_cast<const __nv_bfloat162*>(p));
  const float2 f = __bfloat1622float2(v);
  const __half2 h = __floats2half2_rn(f.x * inv_scale, f.y * inv_scale);
  return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ float ComputeRelRowFp16Scale(const __nv_bfloat16* q_ptr, int t, bool valid) {
  float max_abs = 0.0f;
  if (valid) {
#pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
      const int k_col = kt * 16 + 2 * t;
      const float2 f0 = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(q_ptr + k_col)));
      const float2 f1 = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(q_ptr + k_col + 8)));
      max_abs = fmaxf(max_abs, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
    }
  }
  max_abs = fmaxf(max_abs, __shfl_xor_sync(0xffffffffu, max_abs, 1));
  max_abs = fmaxf(max_abs, __shfl_xor_sync(0xffffffffu, max_abs, 2));
  // Keep normal values bit-exact (scale=1.0) and scale down finite BF16 magnitudes > 32768 so FP16 conversion
  // never overflows to inf.
  return (max_abs > 32768.0f && isfinite(max_abs)) ? (max_abs * (1.0f / 32768.0f)) : 1.0f;
}

__device__ __forceinline__ uint32_t PackPagedFloatPairToFp16(const float* p) {
  const float2 f = __ldg(reinterpret_cast<const float2*>(p));
  const __half2 h = __floats2half2_rn(f.x, f.y);
  return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ void MmaPagedTcBf16(
    float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
      "{%0, %1, %2, %3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}

__device__ __forceinline__ void MmaPagedTcFp16(
    float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
      "{%0, %1, %2, %3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}

__device__ __forceinline__ void LdMatrixPagedX2B16(
    uint32_t& r0, uint32_t& r1, const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
               : "=r"(r0), "=r"(r1)
               : "r"(addr));
#else
  (void)smem_ptr;
  r0 = r1 = 0u;
#endif
}

__device__ __forceinline__ void CpAsyncCg16(void* smem_dst, const void* gmem_src, bool pred) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
  const int src_bytes = pred ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(gmem_src), "r"(src_bytes));
#else
  if (pred) {
    *reinterpret_cast<uint4*>(smem_dst) = __ldg(reinterpret_cast<const uint4*>(gmem_src));
  } else {
    *reinterpret_cast<uint4*>(smem_dst) = make_uint4(0u, 0u, 0u, 0u);
  }
#endif
}

__device__ __forceinline__ void LdMatrixPagedX4Bf16(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const __nv_bfloat16* smem_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(addr));
#else
  (void)smem_ptr;
  r0 = r1 = r2 = r3 = 0u;
#endif
}

__device__ __forceinline__ void LdMatrixPagedX4TransBf16(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const __nv_bfloat16* smem_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(addr));
#else
  (void)smem_ptr;
  r0 = r1 = r2 = r3 = 0u;
#endif
}

__device__ __forceinline__ void CpAsyncCa16(void* smem_dst, const void* gmem_src, bool pred) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
  const int src_bytes = pred ? 16 : 0;
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(gmem_src), "r"(src_bytes));
#else
  (void)smem_dst;
  (void)gmem_src;
  (void)pred;
#endif
}

__device__ __forceinline__ void CpAsyncCommitGroup() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("cp.async.commit_group;\n" ::);
#endif
}

template <int kKeep>
__device__ __forceinline__ void CpAsyncWaitGroup() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("cp.async.wait_group %0;\n" ::"n"(kKeep));
#endif
}

__device__ __forceinline__ float FastExp2Ftz(float x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
  return y;
#else
  return exp2f(x);
#endif
}

// Grouped-Query Multi-Token Tensor-Core Split-KV INT8 Paged Decode kernel (head_size == 128, group_size <= 4).
// Grid: (batch_size, kv_num_heads, num_splits), Block: 128 (4 warps; warp g_h < group_size owns query head
// hk * group_size + g_h across up to 16 query tokens simultaneously), reading each INT8 KV page ONCE from HBM!
__global__ void __launch_bounds__(128, 3) PagedDecodeGroupedTcInt8H128Kernel(
    const __nv_bfloat16* __restrict__ query,
    const int8_t* __restrict__ key_cache,
    const int8_t* __restrict__ value_cache,
    const float* __restrict__ k_scale,
    const int* __restrict__ cumulative_seqlens_q,
    const int* __restrict__ cumulative_seqlens_kv,
    const int* __restrict__ block_table,
    float* __restrict__ partial_out,
    float* __restrict__ partial_max,
    float* __restrict__ partial_sum,
    const int num_heads,
    const int kv_num_heads,
    const int block_size,
    const int max_num_blocks_per_seq,
    const int num_blocks,
    const int token_count,
    const int num_splits,
    const float scale,
    const float softcap,
    const int local_window_size,
    const bool is_causal,
    const bool k_per_channel,
    const int32_t* __restrict__ tree_parent_ids = nullptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  constexpr int kBlockN = 32;
  constexpr int kStride = 136;

  const int seq = static_cast<int>(blockIdx.x);
  const int hk = static_cast<int>(blockIdx.y);
  const int split = static_cast<int>(blockIdx.z);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;  // 0..3
  const int lane = tid & 31;
  const int g = lane >> 2;  // 0..7
  const int t = lane & 3;   // 0..3
  const int group_size = num_heads / kv_num_heads;

  const int seq_q_start = __ldg(cumulative_seqlens_q + seq);
  const int seq_q_end = __ldg(cumulative_seqlens_q + seq + 1);
  const int seq_q_len = seq_q_end - seq_q_start;
  if (seq_q_len <= 0) {
    return;
  }
  const int seq_kv_len = __ldg(cumulative_seqlens_kv + seq + 1) - __ldg(cumulative_seqlens_kv + seq);
  const int past_len = seq_kv_len - seq_q_len;
  const bool is_tree = tree_parent_ids != nullptr && tree_parent_ids[seq_q_start] != -2;
  const float softcap_scale = softcap > 0.0f ? (scale / softcap) : 0.0f;

  __shared__ __align__(16) __nv_bfloat16 s_k[kBlockN * kStride];
  __shared__ __align__(16) __nv_bfloat16 s_v[kBlockN * kStride];
  __shared__ __align__(16) int8_t s_k_i8[2][kBlockN * 128];
  __shared__ __align__(16) int8_t s_v_i8[2][kBlockN * 128];

  const int* seq_bt = block_table + static_cast<int64_t>(seq) * max_num_blocks_per_seq;
  const int h = hk * group_size + warp;

  auto build_tree_mask = [&](int qi, int& out_depth) -> uint32_t {
    uint32_t m_bits = 0u;
    int d = -1;
    int cur = qi;
    for (int step = 0; step < 32 && cur >= 0 && cur < seq_q_len; ++step) {
      if (local_window_size <= 0 || step < local_window_size) {
        m_bits |= (uint32_t{1} << cur);
      }
      ++d;
      const int next_p = tree_parent_ids[seq_q_start + cur];
      cur = (next_p >= 0 && next_p < cur) ? next_p : -1;
    }
    out_depth = max(0, d);
    return m_bits;
  };

  for (int q_base = 0; q_base < seq_q_len; q_base += 16) {
    const int q_sub_len = min(16, seq_q_len - q_base);
    const int min_q_end = is_tree ? (past_len + 1) : (past_len + q_base + 1);
    const int max_q_end = past_len + q_base + q_sub_len;
    const int tile_kv_lo = (local_window_size > 0) ? max(0, min_q_end - local_window_size) : 0;
    const int tile_kv_hi = is_causal ? max_q_end : seq_kv_len;

    const int total_blks32 = (max(0, tile_kv_hi - tile_kv_lo) + 31) >> 5;
    const int blks_per_split = (total_blks32 + num_splits - 1) / num_splits;
    const int n_begin = tile_kv_lo + split * blks_per_split * kBlockN;
    const int n_end = min(tile_kv_hi, n_begin + blks_per_split * kBlockN);

    const int row0_qi = q_base + g;
    const int row1_qi = q_base + g + 8;
    const bool row0_valid = (warp < group_size) && (g < q_sub_len);
    const bool row1_valid = (warp < group_size) && (g + 8 < q_sub_len);
    const int row0_tok = seq_q_start + (row0_valid ? row0_qi : q_base);
    const int row1_tok = seq_q_start + (row1_valid ? row1_qi : q_base);

    if (n_begin >= n_end) {
      if (warp < group_size && t == 0) {
        if (row0_valid) {
          const int64_t idx0 = (static_cast<int64_t>(split) * token_count + row0_tok) * num_heads + h;
          partial_max[idx0] = -FLT_MAX;
          partial_sum[idx0] = 0.0f;
        }
        if (row1_valid) {
          const int64_t idx1 = (static_cast<int64_t>(split) * token_count + row1_tok) * num_heads + h;
          partial_max[idx1] = -FLT_MAX;
          partial_sum[idx1] = 0.0f;
        }
      }
      continue;
    }

    int row0_depth = row0_qi, row1_depth = row1_qi;
    const uint32_t row0_tree_mask = (is_tree && row0_valid) ? build_tree_mask(row0_qi, row0_depth) : 0u;
    const uint32_t row1_tree_mask = (is_tree && row1_valid) ? build_tree_mask(row1_qi, row1_depth) : 0u;
    const int row0_qend = past_len + row0_qi + 1;
    const int row1_qend = past_len + row1_qi + 1;
    const int row0_lo = (local_window_size > 0) ? max(0, past_len + row0_depth + 1 - local_window_size) : 0;
    const int row1_lo = (local_window_size > 0) ? max(0, past_len + row1_depth + 1 - local_window_size) : 0;
    const int row0_hi = is_causal ? row0_qend : seq_kv_len;
    const int row1_hi = is_causal ? row1_qend : seq_kv_len;

    uint32_t q_frag[8][4] = {};
    if (warp < group_size) {
      const __nv_bfloat16* q_ptr0 = query + (static_cast<int64_t>(row0_tok) * num_heads + h) * 128;
      const __nv_bfloat16* q_ptr1 = query + (static_cast<int64_t>(row1_tok) * num_heads + h) * 128;
#pragma unroll
      for (int kt = 0; kt < 8; ++kt) {
        const int k_col = kt * 16 + 2 * t;
        const float ks0 = GetCacheScale(k_scale, hk * 128 + k_col, k_per_channel);
        const float ks1 = GetCacheScale(k_scale, hk * 128 + k_col + 1, k_per_channel);
        const float ks2 = GetCacheScale(k_scale, hk * 128 + k_col + 8, k_per_channel);
        const float ks3 = GetCacheScale(k_scale, hk * 128 + k_col + 9, k_per_channel);
        q_frag[kt][0] = row0_valid ? PackPagedBf16PairScaled(q_ptr0 + k_col, ks0, ks1) : 0u;
        q_frag[kt][1] = row1_valid ? PackPagedBf16PairScaled(q_ptr1 + k_col, ks0, ks1) : 0u;
        q_frag[kt][2] = row0_valid ? PackPagedBf16PairScaled(q_ptr0 + k_col + 8, ks2, ks3) : 0u;
        q_frag[kt][3] = row1_valid ? PackPagedBf16PairScaled(q_ptr1 + k_col + 8, ks2, ks3) : 0u;
      }
    }

    constexpr float kLog2E = 1.4426950408889634f;
    constexpr float kLn2 = 0.6931471805599453f;
    const float scale_log2 = scale * kLog2E;
    float m0 = -INFINITY, m1 = -INFINITY;
    float l0 = 0.0f, l1 = 0.0f;
    float o_acc[16][4] = {};
    const bool aligned_page_tiles = (block_size >= 32) && ((block_size & 31) == 0);
    const bool kv_ptr_aligned16 =
        ((reinterpret_cast<uintptr_t>(key_cache) & 15u) == 0) &&
        ((reinterpret_cast<uintptr_t>(value_cache) & 15u) == 0);
    const bool use_cp_async_pipe = aligned_page_tiles && kv_ptr_aligned16 && ((n_begin & 31) == 0);

    auto issue_d_i8_async = [&](int tile_n0, int stg) {
      const int page_idx = tile_n0 / block_size;
      const int slot_base = tile_n0 - page_idx * block_size;
      const int blk = (page_idx < max_num_blocks_per_seq) ? __ldg(seq_bt + page_idx) : -1;
      const bool page_ok = (blk >= 0 && blk < num_blocks);
      const int64_t page_base =
          page_ok ? ((static_cast<int64_t>(blk) * block_size + slot_base) * kv_num_heads + hk) * 128 : 0;
      const int8_t* k_ptr = key_cache + page_base;
      const int8_t* v_ptr = value_cache + page_base;
#pragma unroll
      for (int it = 0; it < 4; ++it) {
        const int idx = tid + it * 128;
        const bool is_v = (idx >= 256);
        const int local_idx = idx & 255;
        const int kn = local_idx >> 3;
        const int col16 = (local_idx & 7) << 4;
        const bool valid = page_ok && (tile_n0 + kn < n_end);
        const int64_t g_off = static_cast<int64_t>(kn) * kv_num_heads * 128 + col16;
        if (!is_v) {
          CpAsyncCa16(s_k_i8[stg] + kn * 128 + col16, k_ptr + g_off, valid);
        } else {
          CpAsyncCa16(s_v_i8[stg] + kn * 128 + col16, v_ptr + g_off, valid);
        }
      }
      CpAsyncCommitGroup();
    };

    if (use_cp_async_pipe && n_begin < n_end) {
      issue_d_i8_async(n_begin, 0);
    }

    int d_stage = 0;
    for (int n0 = n_begin; n0 < n_end; n0 += kBlockN, d_stage ^= 1) {
      if (use_cp_async_pipe) {
        if (n0 + kBlockN < n_end) {
          issue_d_i8_async(n0 + kBlockN, d_stage ^ 1);
          CpAsyncWaitGroup<1>();
        } else {
          CpAsyncWaitGroup<0>();
        }
        __syncthreads();
#pragma unroll
        for (int it = 0; it < 4; ++it) {
          const int u4_idx = tid + it * 128;
          const int kn = u4_idx >> 4;
          const int col8 = (u4_idx & 15) << 3;
          const uint2 k_q8 = *reinterpret_cast<const uint2*>(s_k_i8[d_stage] + kn * 128 + col8);
          const uint2 v_q8 = *reinterpret_cast<const uint2*>(s_v_i8[d_stage] + kn * 128 + col8);
          *reinterpret_cast<uint4*>(s_k + kn * kStride + col8) = UnpackPagedInt8x8RawBf16(k_q8);
          *reinterpret_cast<uint4*>(s_v + kn * kStride + col8) = UnpackPagedInt8x8RawBf16(v_q8);
        }
        __syncthreads();
      } else {
#pragma unroll
        for (int it = 0; it < 4; ++it) {
          const int u4_idx = tid + it * 128;
          const int kn = u4_idx >> 4;
          const int col8 = (u4_idx & 15) << 3;
          const int k_pos = n0 + kn;
          uint4 kv_u4 = make_uint4(0u, 0u, 0u, 0u);
          uint4 vv_u4 = make_uint4(0u, 0u, 0u, 0u);
          if (k_pos < n_end) {
            const int page_idx = k_pos / block_size;
            const int slot = k_pos % block_size;
            if (page_idx < max_num_blocks_per_seq) {
              const int blk = __ldg(seq_bt + page_idx);
              if (blk >= 0 && blk < num_blocks) {
                const int64_t base = ((static_cast<int64_t>(blk) * block_size + slot) * kv_num_heads + hk) * 128 + col8;
                const uint2 k_q8 = __ldg(reinterpret_cast<const uint2*>(key_cache + base));
                const uint2 v_q8 = __ldg(reinterpret_cast<const uint2*>(value_cache + base));
                kv_u4 = UnpackPagedInt8x8RawBf16(k_q8);
                vv_u4 = UnpackPagedInt8x8RawBf16(v_q8);
              }
            }
          }
          *reinterpret_cast<uint4*>(s_k + kn * kStride + col8) = kv_u4;
          *reinterpret_cast<uint4*>(s_v + kn * kStride + col8) = vv_u4;
        }
        __syncthreads();
      }

      if (warp < group_size) {
        float s_frag[4][4] = {};
#pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
#pragma unroll
          for (int nt_pair = 0; nt_pair < 2; ++nt_pair) {
            const int nt_lane = nt_pair * 2 + (lane >> 4);
            const int col_off = ((lane >> 3) & 1) * 8;
            uint32_t kb0, kb1, kb2, kb3;
            LdMatrixPagedX4Bf16(kb0, kb1, kb2, kb3,
                                s_k + (nt_lane * 8 + (lane & 7)) * kStride + kt * 16 + col_off);
            MmaPagedTcBf16(s_frag[nt_pair * 2 + 0], q_frag[kt][0], q_frag[kt][1], q_frag[kt][2], q_frag[kt][3], kb0, kb1);
            MmaPagedTcBf16(s_frag[nt_pair * 2 + 1], q_frag[kt][0], q_frag[kt][1], q_frag[kt][2], q_frag[kt][3], kb2, kb3);
          }
        }

        auto key_page_mapped = [&](int k_pos) {
          if (k_pos < 0 || k_pos >= n_end) return false;
          const int page_idx = k_pos / block_size;
          if (page_idx >= max_num_blocks_per_seq) return false;
          const int blk = __ldg(seq_bt + page_idx);
          return blk >= 0 && blk < num_blocks;
        };
        const bool tile_all_mapped =
            (n0 + 32 <= n_end) && key_page_mapped(n0) && key_page_mapped(n0 + 16) && key_page_mapped(n0 + 31);
        float row0_tile_max = -INFINITY;
        float row1_tile_max = -INFINITY;
        const bool fast_full_tile =
            tile_all_mapped && (!is_tree || n0 + 32 <= past_len) && (softcap <= 0.0f) && (n0 + 32 <= n_end) &&
            (n0 >= row0_lo) && (n0 >= row1_lo) &&
            (n0 + 32 <= row0_hi) && (n0 + 32 <= row1_hi);
        if (fast_full_tile) {
#pragma unroll
          for (int nt = 0; nt < 4; ++nt) {
            row0_tile_max = fmaxf(row0_tile_max, fmaxf(s_frag[nt][0], s_frag[nt][1]));
            row1_tile_max = fmaxf(row1_tile_max, fmaxf(s_frag[nt][2], s_frag[nt][3]));
          }
          row0_tile_max = row0_valid ? (row0_tile_max * scale_log2) : -INFINITY;
          row1_tile_max = row1_valid ? (row1_tile_max * scale_log2) : -INFINITY;
        } else {
#pragma unroll
          for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
            for (int c = 0; c < 2; ++c) {
              const int k_pos = n0 + nt * 8 + 2 * t + c;
              const bool k_mapped = tile_all_mapped || key_page_mapped(k_pos);
              const bool tree_ok0 = !is_tree || k_pos < past_len ||
                                    ((k_pos - past_len) < 32 && ((row0_tree_mask >> (k_pos - past_len)) & 1u) != 0u);
              const bool tree_ok1 = !is_tree || k_pos < past_len ||
                                    ((k_pos - past_len) < 32 && ((row1_tree_mask >> (k_pos - past_len)) & 1u) != 0u);
              const bool vis0 =
                  k_mapped && row0_valid && tree_ok0 && (k_pos < n_end) && (k_pos >= row0_lo) && (k_pos < row0_hi);
              const bool vis1 =
                  k_mapped && row1_valid && tree_ok1 && (k_pos < n_end) && (k_pos >= row1_lo) && (k_pos < row1_hi);
              const float v0 = vis0
                                   ? (softcap > 0.0f ? (softcap * tanhf(s_frag[nt][c] * softcap_scale) * kLog2E)
                                                     : (s_frag[nt][c] * scale_log2))
                                   : -INFINITY;
              const float v1 = vis1
                                   ? (softcap > 0.0f ? (softcap * tanhf(s_frag[nt][2 + c] * softcap_scale) * kLog2E)
                                                     : (s_frag[nt][2 + c] * scale_log2))
                                   : -INFINITY;
              s_frag[nt][c] = v0;
              s_frag[nt][2 + c] = v1;
              row0_tile_max = fmaxf(row0_tile_max, v0);
              row1_tile_max = fmaxf(row1_tile_max, v1);
            }
          }
        }

#pragma unroll
        for (int off = 2; off > 0; off >>= 1) {
          row0_tile_max = fmaxf(row0_tile_max, __shfl_xor_sync(0xffffffffu, row0_tile_max, off));
          row1_tile_max = fmaxf(row1_tile_max, __shfl_xor_sync(0xffffffffu, row1_tile_max, off));
        }

        const float m0_new = fmaxf(m0, row0_tile_max);
        const float m1_new = fmaxf(m1, row1_tile_max);
        const float alpha0 = (m0 == -INFINITY) ? 0.0f : ((m0_new == m0) ? 1.0f : FastExp2Ftz(m0 - m0_new));
        const float alpha1 = (m1 == -INFINITY) ? 0.0f : ((m1_new == m1) ? 1.0f : FastExp2Ftz(m1 - m1_new));
        const float m0_safe = (m0_new == -INFINITY) ? 0.0f : m0_new;
        const float m1_safe = (m1_new == -INFINITY) ? 0.0f : m1_new;

        if (alpha0 != 1.0f) {
#pragma unroll
          for (int dt = 0; dt < 16; ++dt) {
            o_acc[dt][0] *= alpha0;
            o_acc[dt][1] *= alpha0;
          }
        }
        if (alpha1 != 1.0f) {
#pragma unroll
          for (int dt = 0; dt < 16; ++dt) {
            o_acc[dt][2] *= alpha1;
            o_acc[dt][3] *= alpha1;
          }
        }

        float p_sum0 = 0.0f, p_sum1 = 0.0f;
        uint32_t p_frag[2][4];
        if (fast_full_tile) {
#pragma unroll
          for (int ks = 0; ks < 2; ++ks) {
            const int nt_lo = ks * 2 + 0;
            const int nt_hi = ks * 2 + 1;
            const float p00 = row0_valid ? FastExp2Ftz(fmaf(s_frag[nt_lo][0], scale_log2, -m0_safe)) : 0.0f;
            const float p01 = row0_valid ? FastExp2Ftz(fmaf(s_frag[nt_lo][1], scale_log2, -m0_safe)) : 0.0f;
            const float p10 = row1_valid ? FastExp2Ftz(fmaf(s_frag[nt_lo][2], scale_log2, -m1_safe)) : 0.0f;
            const float p11 = row1_valid ? FastExp2Ftz(fmaf(s_frag[nt_lo][3], scale_log2, -m1_safe)) : 0.0f;
            const float q00 = row0_valid ? FastExp2Ftz(fmaf(s_frag[nt_hi][0], scale_log2, -m0_safe)) : 0.0f;
            const float q01 = row0_valid ? FastExp2Ftz(fmaf(s_frag[nt_hi][1], scale_log2, -m0_safe)) : 0.0f;
            const float q10 = row1_valid ? FastExp2Ftz(fmaf(s_frag[nt_hi][2], scale_log2, -m1_safe)) : 0.0f;
            const float q11 = row1_valid ? FastExp2Ftz(fmaf(s_frag[nt_hi][3], scale_log2, -m1_safe)) : 0.0f;
            p_sum0 += p00 + p01 + q00 + q01;
            p_sum1 += p10 + p11 + q10 + q11;
            const __nv_bfloat162 bf_a0 = __floats2bfloat162_rn(p00, p01);
            const __nv_bfloat162 bf_a1 = __floats2bfloat162_rn(p10, p11);
            const __nv_bfloat162 bf_a2 = __floats2bfloat162_rn(q00, q01);
            const __nv_bfloat162 bf_a3 = __floats2bfloat162_rn(q10, q11);
            p_frag[ks][0] = *reinterpret_cast<const uint32_t*>(&bf_a0);
            p_frag[ks][1] = *reinterpret_cast<const uint32_t*>(&bf_a1);
            p_frag[ks][2] = *reinterpret_cast<const uint32_t*>(&bf_a2);
            p_frag[ks][3] = *reinterpret_cast<const uint32_t*>(&bf_a3);
          }
        } else {
#pragma unroll
          for (int ks = 0; ks < 2; ++ks) {
            const int nt_lo = ks * 2 + 0;
            const int nt_hi = ks * 2 + 1;
            const float p00 = FastExp2Ftz(s_frag[nt_lo][0] - m0_safe);
            const float p01 = FastExp2Ftz(s_frag[nt_lo][1] - m0_safe);
            const float p10 = FastExp2Ftz(s_frag[nt_lo][2] - m1_safe);
            const float p11 = FastExp2Ftz(s_frag[nt_lo][3] - m1_safe);
            const float q00 = FastExp2Ftz(s_frag[nt_hi][0] - m0_safe);
            const float q01 = FastExp2Ftz(s_frag[nt_hi][1] - m0_safe);
            const float q10 = FastExp2Ftz(s_frag[nt_hi][2] - m1_safe);
            const float q11 = FastExp2Ftz(s_frag[nt_hi][3] - m1_safe);
            p_sum0 += p00 + p01 + q00 + q01;
            p_sum1 += p10 + p11 + q10 + q11;
            const __nv_bfloat162 bf_a0 = __floats2bfloat162_rn(p00, p01);
            const __nv_bfloat162 bf_a1 = __floats2bfloat162_rn(p10, p11);
            const __nv_bfloat162 bf_a2 = __floats2bfloat162_rn(q00, q01);
            const __nv_bfloat162 bf_a3 = __floats2bfloat162_rn(q10, q11);
            p_frag[ks][0] = *reinterpret_cast<const uint32_t*>(&bf_a0);
            p_frag[ks][1] = *reinterpret_cast<const uint32_t*>(&bf_a1);
            p_frag[ks][2] = *reinterpret_cast<const uint32_t*>(&bf_a2);
            p_frag[ks][3] = *reinterpret_cast<const uint32_t*>(&bf_a3);
          }
        }

#pragma unroll
        for (int off = 2; off > 0; off >>= 1) {
          p_sum0 += __shfl_xor_sync(0xffffffffu, p_sum0, off);
          p_sum1 += __shfl_xor_sync(0xffffffffu, p_sum1, off);
        }
        l0 = l0 * alpha0 + p_sum0;
        l1 = l1 * alpha1 + p_sum1;
        m0 = m0_new;
        m1 = m1_new;

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
          const int kn_row = ks * 16 + (lane & 15);
#pragma unroll
          for (int dt_pair = 0; dt_pair < 8; ++dt_pair) {
            const int d_off = (dt_pair * 2 + (lane >> 4)) * 8;
            uint32_t vb0, vb1, vb2, vb3;
            LdMatrixPagedX4TransBf16(vb0, vb1, vb2, vb3, s_v + kn_row * kStride + d_off);
            MmaPagedTcBf16(o_acc[dt_pair * 2 + 0], p_frag[ks][0], p_frag[ks][1], p_frag[ks][2], p_frag[ks][3], vb0, vb1);
            MmaPagedTcBf16(o_acc[dt_pair * 2 + 1], p_frag[ks][0], p_frag[ks][1], p_frag[ks][2], p_frag[ks][3], vb2, vb3);
          }
        }
      }
      if (!use_cp_async_pipe) {
        __syncthreads();
      }
    }

    if (warp < group_size) {
      if (row0_valid) {
        const int64_t idx0 = (static_cast<int64_t>(split) * token_count + row0_tok) * num_heads + h;
        if (t == 0) {
          partial_max[idx0] = (l0 > 0.0f) ? (m0 * kLn2) : -FLT_MAX;
          partial_sum[idx0] = l0;
        }
        float* po0 = partial_out + idx0 * 128;
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
          const int col0 = dt * 8 + 2 * t;
          *reinterpret_cast<float2*>(po0 + col0) = make_float2(o_acc[dt][0], o_acc[dt][1]);
        }
      }
      if (row1_valid) {
        const int64_t idx1 = (static_cast<int64_t>(split) * token_count + row1_tok) * num_heads + h;
        if (t == 0) {
          partial_max[idx1] = (l1 > 0.0f) ? (m1 * kLn2) : -FLT_MAX;
          partial_sum[idx1] = l1;
        }
        float* po1 = partial_out + idx1 * 128;
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
          const int col0 = dt * 8 + 2 * t;
          *reinterpret_cast<float2*>(po1 + col0) = make_float2(o_acc[dt][2], o_acc[dt][3]);
        }
      }
    }
    if (q_base + 16 < seq_q_len) {
      __syncthreads();
    }
  }
#endif
}

// Zero-gather-buffer Tensor-Core INT8 Paged Prefill kernel for non-causal GQA (head_size == 128, group_size <= 4).
// Streams INT8 K/V pages directly from the paged cache into shared memory across 128 query vectors per CTA
// (8 warps x 16 rows = (128 / group_size) query tokens x group_size heads), eliminating the 500+ MiB dense
// BF16 gathered_key/gathered_value HBM scratch buffer at 128K context!
__global__ void __launch_bounds__(256, 2) PagedNonCausalPrefillTcInt8H128Kernel(
    const __nv_bfloat16* __restrict__ query,
    const int8_t* __restrict__ key_cache,
    const int8_t* __restrict__ value_cache,
    const float* __restrict__ k_scale,
    const float* __restrict__ v_scale,
    const int* __restrict__ cumulative_seqlens_q,
    const int* __restrict__ cumulative_seqlens_kv,
    const int* __restrict__ block_table,
    __nv_bfloat16* __restrict__ output,
    const int num_heads,
    const int kv_num_heads,
    const int block_size,
    const int max_num_blocks_per_seq,
    const int num_blocks,
    const float scale,
    const float softcap,
    const int local_window_size,
    const bool k_per_channel,
    const bool v_per_channel) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  constexpr int kBlockN = 32;
  constexpr int kStride = 136;

  const int q_tile_idx = static_cast<int>(blockIdx.x);
  const int hk = static_cast<int>(blockIdx.y);
  const int seq = static_cast<int>(blockIdx.z);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;  // 0..7
  const int lane = tid & 31;
  const int g = lane >> 2;  // 0..7
  const int t = lane & 3;   // 0..3
  const int group_size = num_heads / kv_num_heads;
  const int q_per_tile = 128 / group_size;

  const int seq_q_start = __ldg(cumulative_seqlens_q + seq);
  const int seq_q_end = __ldg(cumulative_seqlens_q + seq + 1);
  const int seq_q_len = seq_q_end - seq_q_start;
  const int q_base = q_tile_idx * q_per_tile;
  if (seq_q_len <= 0 || q_base >= seq_q_len) {
    return;
  }

  const int q_sub_len = min(q_per_tile, seq_q_len - q_base);
  const int active_rows = q_sub_len * group_size;
  const int seq_kv_len = __ldg(cumulative_seqlens_kv + seq + 1) - __ldg(cumulative_seqlens_kv + seq);
  const float softcap_scale = softcap > 0.0f ? (scale / softcap) : 0.0f;

  const int r0 = warp * 16 + g;
  const int r1 = warp * 16 + g + 8;
  const bool row0_valid = (r0 < active_rows);
  const bool row1_valid = (r1 < active_rows);
  const int row0_qi = q_base + (row0_valid ? (r0 / group_size) : 0);
  const int row1_qi = q_base + (row1_valid ? (r1 / group_size) : 0);
  const int row0_h = hk * group_size + (row0_valid ? (r0 % group_size) : 0);
  const int row1_h = hk * group_size + (row1_valid ? (r1 % group_size) : 0);
  const int row0_tok = seq_q_start + row0_qi;
  const int row1_tok = seq_q_start + row1_qi;

  const int min_q_end = seq_kv_len - seq_q_len + q_base + 1;
  const int n_begin = (local_window_size > 0) ? max(0, min_q_end - local_window_size) : 0;
  const int n_end = seq_kv_len;

  const int row0_qend = seq_kv_len - seq_q_len + row0_qi + 1;
  const int row1_qend = seq_kv_len - seq_q_len + row1_qi + 1;
  const int row0_lo = (local_window_size > 0) ? max(0, row0_qend - local_window_size) : 0;
  const int row1_lo = (local_window_size > 0) ? max(0, row1_qend - local_window_size) : 0;

  uint32_t q_frag[8][4] = {};
  const __nv_bfloat16* q_ptr0 = query + (static_cast<int64_t>(row0_tok) * num_heads + row0_h) * 128;
  const __nv_bfloat16* q_ptr1 = query + (static_cast<int64_t>(row1_tok) * num_heads + row1_h) * 128;
#pragma unroll
  for (int kt = 0; kt < 8; ++kt) {
    const int k_col = kt * 16 + 2 * t;
    const float ks0 = GetCacheScale(k_scale, hk * 128 + k_col, k_per_channel);
    const float ks1 = GetCacheScale(k_scale, hk * 128 + k_col + 1, k_per_channel);
    const float ks2 = GetCacheScale(k_scale, hk * 128 + k_col + 8, k_per_channel);
    const float ks3 = GetCacheScale(k_scale, hk * 128 + k_col + 9, k_per_channel);
    q_frag[kt][0] = row0_valid ? PackPagedBf16PairScaled(q_ptr0 + k_col, ks0, ks1) : 0u;
    q_frag[kt][1] = row1_valid ? PackPagedBf16PairScaled(q_ptr1 + k_col, ks0, ks1) : 0u;
    q_frag[kt][2] = row0_valid ? PackPagedBf16PairScaled(q_ptr0 + k_col + 8, ks2, ks3) : 0u;
    q_frag[kt][3] = row1_valid ? PackPagedBf16PairScaled(q_ptr1 + k_col + 8, ks2, ks3) : 0u;
  }

  __shared__ __align__(16) __nv_bfloat16 s_k[kBlockN * kStride];
  __shared__ __align__(16) __nv_bfloat16 s_v[kBlockN * kStride];
  __shared__ __align__(16) int8_t s_k_i8[2][kBlockN * 128];
  __shared__ __align__(16) int8_t s_v_i8[2][kBlockN * 128];

  const int* seq_bt = block_table + static_cast<int64_t>(seq) * max_num_blocks_per_seq;
  constexpr float kLog2E = 1.4426950408889634f;
  const float scale_log2 = scale * kLog2E;
  float m0 = -INFINITY, m1 = -INFINITY;
  float l0 = 0.0f, l1 = 0.0f;
  float o_acc[16][4] = {};
  const bool aligned_page_tiles = (block_size >= 32) && ((block_size & 31) == 0);
  const bool kv_ptr_aligned16 =
      ((reinterpret_cast<uintptr_t>(key_cache) & 15u) == 0) &&
      ((reinterpret_cast<uintptr_t>(value_cache) & 15u) == 0);
  const bool use_cp_async_pipe = aligned_page_tiles && kv_ptr_aligned16 && ((n_begin & 31) == 0);

  auto issue_nc_i8_async = [&](int tile_n0, int stg) {
    const int page_idx = tile_n0 / block_size;
    const int slot_base = tile_n0 - page_idx * block_size;
    const int blk = (page_idx < max_num_blocks_per_seq) ? __ldg(seq_bt + page_idx) : -1;
    const bool page_ok = (blk >= 0 && blk < num_blocks);
    const int64_t page_base =
        page_ok ? ((static_cast<int64_t>(blk) * block_size + slot_base) * kv_num_heads + hk) * 128 : 0;
    const int8_t* k_ptr = key_cache + page_base;
    const int8_t* v_ptr = value_cache + page_base;
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int idx = tid + it * 256;
      const bool is_v = (idx >= 256);
      const int local_idx = idx & 255;
      const int kn = local_idx >> 3;
      const int col16 = (local_idx & 7) << 4;
      const bool valid = page_ok && (tile_n0 + kn < n_end);
      const int64_t g_off = static_cast<int64_t>(kn) * kv_num_heads * 128 + col16;
      if (!is_v) {
        CpAsyncCa16(s_k_i8[stg] + kn * 128 + col16, k_ptr + g_off, valid);
      } else {
        CpAsyncCa16(s_v_i8[stg] + kn * 128 + col16, v_ptr + g_off, valid);
      }
    }
    CpAsyncCommitGroup();
  };

  if (use_cp_async_pipe && n_begin < n_end) {
    issue_nc_i8_async(n_begin, 0);
  }

  int nc_stage = 0;
  for (int n0 = n_begin; n0 < n_end; n0 += kBlockN, nc_stage ^= 1) {
    if (use_cp_async_pipe) {
      if (n0 + kBlockN < n_end) {
        issue_nc_i8_async(n0 + kBlockN, nc_stage ^ 1);
        CpAsyncWaitGroup<1>();
      } else {
        CpAsyncWaitGroup<0>();
      }
      __syncthreads();
#pragma unroll
      for (int it = 0; it < 2; ++it) {
        const int u4_idx = tid + it * 256;
        const int kn = u4_idx >> 4;
        const int col8 = (u4_idx & 15) << 3;
        const uint2 k_q8 = *reinterpret_cast<const uint2*>(s_k_i8[nc_stage] + kn * 128 + col8);
        const uint2 v_q8 = *reinterpret_cast<const uint2*>(s_v_i8[nc_stage] + kn * 128 + col8);
        *reinterpret_cast<uint4*>(s_k + kn * kStride + col8) = UnpackPagedInt8x8RawBf16(k_q8);
        *reinterpret_cast<uint4*>(s_v + kn * kStride + col8) = UnpackPagedInt8x8RawBf16(v_q8);
      }
      __syncthreads();
    } else {
#pragma unroll
      for (int it = 0; it < 2; ++it) {
        const int u4_idx = tid + it * 256;
        const int kn = u4_idx >> 4;
        const int col8 = (u4_idx & 15) << 3;
        const int k_pos = n0 + kn;
        uint4 kv_u4 = make_uint4(0u, 0u, 0u, 0u);
        uint4 vv_u4 = make_uint4(0u, 0u, 0u, 0u);
        if (k_pos < n_end) {
          const int page_idx = k_pos / block_size;
          const int slot = k_pos % block_size;
          if (page_idx < max_num_blocks_per_seq) {
            const int blk = __ldg(seq_bt + page_idx);
            if (blk >= 0 && blk < num_blocks) {
              const int64_t base = ((static_cast<int64_t>(blk) * block_size + slot) * kv_num_heads + hk) * 128 + col8;
              const uint2 k_q8 = __ldg(reinterpret_cast<const uint2*>(key_cache + base));
              const uint2 v_q8 = __ldg(reinterpret_cast<const uint2*>(value_cache + base));
              kv_u4 = UnpackPagedInt8x8RawBf16(k_q8);
              vv_u4 = UnpackPagedInt8x8RawBf16(v_q8);
            }
          }
        }
        *reinterpret_cast<uint4*>(s_k + kn * kStride + col8) = kv_u4;
        *reinterpret_cast<uint4*>(s_v + kn * kStride + col8) = vv_u4;
      }
      __syncthreads();
    }

    if (warp * 16 < active_rows) {
      float s_frag[4][4] = {};
#pragma unroll
      for (int kt = 0; kt < 8; ++kt) {
#pragma unroll
        for (int nt_pair = 0; nt_pair < 2; ++nt_pair) {
          const int nt_lane = nt_pair * 2 + (lane >> 4);
          const int col_off = ((lane >> 3) & 1) * 8;
          uint32_t kb0, kb1, kb2, kb3;
          LdMatrixPagedX4Bf16(kb0, kb1, kb2, kb3,
                              s_k + (nt_lane * 8 + (lane & 7)) * kStride + kt * 16 + col_off);
          MmaPagedTcBf16(s_frag[nt_pair * 2 + 0], q_frag[kt][0], q_frag[kt][1], q_frag[kt][2], q_frag[kt][3], kb0, kb1);
          MmaPagedTcBf16(s_frag[nt_pair * 2 + 1], q_frag[kt][0], q_frag[kt][1], q_frag[kt][2], q_frag[kt][3], kb2, kb3);
        }
      }

      auto key_page_mapped = [&](int k_pos) {
        if (k_pos < 0 || k_pos >= n_end) return false;
        const int page_idx = k_pos / block_size;
        if (page_idx >= max_num_blocks_per_seq) return false;
        const int blk = __ldg(seq_bt + page_idx);
        return blk >= 0 && blk < num_blocks;
      };
      const bool tile_all_mapped =
          (n0 + 32 <= n_end) && key_page_mapped(n0) && key_page_mapped(n0 + 16) && key_page_mapped(n0 + 31);
      float row0_tile_max = -INFINITY;
      float row1_tile_max = -INFINITY;
      const bool fast_full_tile =
          tile_all_mapped && (softcap <= 0.0f) && (n0 + 32 <= n_end) && (n0 >= row0_lo) && (n0 >= row1_lo);
      if (fast_full_tile) {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          row0_tile_max = fmaxf(row0_tile_max, fmaxf(s_frag[nt][0], s_frag[nt][1]));
          row1_tile_max = fmaxf(row1_tile_max, fmaxf(s_frag[nt][2], s_frag[nt][3]));
        }
        row0_tile_max = row0_valid ? (row0_tile_max * scale_log2) : -INFINITY;
        row1_tile_max = row1_valid ? (row1_tile_max * scale_log2) : -INFINITY;
      } else {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
          for (int c = 0; c < 2; ++c) {
            const int k_pos = n0 + nt * 8 + 2 * t + c;
            const bool k_mapped = tile_all_mapped || key_page_mapped(k_pos);
            const bool vis0 = k_mapped && row0_valid && (k_pos < n_end) && (k_pos >= row0_lo);
            const bool vis1 = k_mapped && row1_valid && (k_pos < n_end) && (k_pos >= row1_lo);
            const float v0 = vis0
                                 ? (softcap > 0.0f ? (softcap * tanhf(s_frag[nt][c] * softcap_scale) * kLog2E)
                                                   : (s_frag[nt][c] * scale_log2))
                                 : -INFINITY;
            const float v1 = vis1
                                 ? (softcap > 0.0f ? (softcap * tanhf(s_frag[nt][2 + c] * softcap_scale) * kLog2E)
                                                   : (s_frag[nt][2 + c] * scale_log2))
                                 : -INFINITY;
            s_frag[nt][c] = v0;
            s_frag[nt][2 + c] = v1;
            row0_tile_max = fmaxf(row0_tile_max, v0);
            row1_tile_max = fmaxf(row1_tile_max, v1);
          }
        }
      }

#pragma unroll
      for (int off = 2; off > 0; off >>= 1) {
        row0_tile_max = fmaxf(row0_tile_max, __shfl_xor_sync(0xffffffffu, row0_tile_max, off));
        row1_tile_max = fmaxf(row1_tile_max, __shfl_xor_sync(0xffffffffu, row1_tile_max, off));
      }

      const float m0_new = fmaxf(m0, row0_tile_max);
      const float m1_new = fmaxf(m1, row1_tile_max);
      const float alpha0 = (m0 == -INFINITY) ? 0.0f : ((m0_new == m0) ? 1.0f : FastExp2Ftz(m0 - m0_new));
      const float alpha1 = (m1 == -INFINITY) ? 0.0f : ((m1_new == m1) ? 1.0f : FastExp2Ftz(m1 - m1_new));
      const float m0_safe = (m0_new == -INFINITY) ? 0.0f : m0_new;
      const float m1_safe = (m1_new == -INFINITY) ? 0.0f : m1_new;

      if (alpha0 != 1.0f) {
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
          o_acc[dt][0] *= alpha0;
          o_acc[dt][1] *= alpha0;
        }
      }
      if (alpha1 != 1.0f) {
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
          o_acc[dt][2] *= alpha1;
          o_acc[dt][3] *= alpha1;
        }
      }

      float p_sum0 = 0.0f, p_sum1 = 0.0f;
      uint32_t p_frag[2][4];
      if (fast_full_tile) {
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
          const int nt_lo = ks * 2 + 0;
          const int nt_hi = ks * 2 + 1;
          const float p00 = row0_valid ? FastExp2Ftz(fmaf(s_frag[nt_lo][0], scale_log2, -m0_safe)) : 0.0f;
          const float p01 = row0_valid ? FastExp2Ftz(fmaf(s_frag[nt_lo][1], scale_log2, -m0_safe)) : 0.0f;
          const float p10 = row1_valid ? FastExp2Ftz(fmaf(s_frag[nt_lo][2], scale_log2, -m1_safe)) : 0.0f;
          const float p11 = row1_valid ? FastExp2Ftz(fmaf(s_frag[nt_lo][3], scale_log2, -m1_safe)) : 0.0f;
          const float q00 = row0_valid ? FastExp2Ftz(fmaf(s_frag[nt_hi][0], scale_log2, -m0_safe)) : 0.0f;
          const float q01 = row0_valid ? FastExp2Ftz(fmaf(s_frag[nt_hi][1], scale_log2, -m0_safe)) : 0.0f;
          const float q10 = row1_valid ? FastExp2Ftz(fmaf(s_frag[nt_hi][2], scale_log2, -m1_safe)) : 0.0f;
          const float q11 = row1_valid ? FastExp2Ftz(fmaf(s_frag[nt_hi][3], scale_log2, -m1_safe)) : 0.0f;
          p_sum0 += p00 + p01 + q00 + q01;
          p_sum1 += p10 + p11 + q10 + q11;
          const __nv_bfloat162 bf_a0 = __floats2bfloat162_rn(p00, p01);
          const __nv_bfloat162 bf_a1 = __floats2bfloat162_rn(p10, p11);
          const __nv_bfloat162 bf_a2 = __floats2bfloat162_rn(q00, q01);
          const __nv_bfloat162 bf_a3 = __floats2bfloat162_rn(q10, q11);
          p_frag[ks][0] = *reinterpret_cast<const uint32_t*>(&bf_a0);
          p_frag[ks][1] = *reinterpret_cast<const uint32_t*>(&bf_a1);
          p_frag[ks][2] = *reinterpret_cast<const uint32_t*>(&bf_a2);
          p_frag[ks][3] = *reinterpret_cast<const uint32_t*>(&bf_a3);
        }
      } else {
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
          const int nt_lo = ks * 2 + 0;
          const int nt_hi = ks * 2 + 1;
          const float p00 = FastExp2Ftz(s_frag[nt_lo][0] - m0_safe);
          const float p01 = FastExp2Ftz(s_frag[nt_lo][1] - m0_safe);
          const float p10 = FastExp2Ftz(s_frag[nt_lo][2] - m1_safe);
          const float p11 = FastExp2Ftz(s_frag[nt_lo][3] - m1_safe);
          const float q00 = FastExp2Ftz(s_frag[nt_hi][0] - m0_safe);
          const float q01 = FastExp2Ftz(s_frag[nt_hi][1] - m0_safe);
          const float q10 = FastExp2Ftz(s_frag[nt_hi][2] - m1_safe);
          const float q11 = FastExp2Ftz(s_frag[nt_hi][3] - m1_safe);
          p_sum0 += p00 + p01 + q00 + q01;
          p_sum1 += p10 + p11 + q10 + q11;
          const __nv_bfloat162 bf_a0 = __floats2bfloat162_rn(p00, p01);
          const __nv_bfloat162 bf_a1 = __floats2bfloat162_rn(p10, p11);
          const __nv_bfloat162 bf_a2 = __floats2bfloat162_rn(q00, q01);
          const __nv_bfloat162 bf_a3 = __floats2bfloat162_rn(q10, q11);
          p_frag[ks][0] = *reinterpret_cast<const uint32_t*>(&bf_a0);
          p_frag[ks][1] = *reinterpret_cast<const uint32_t*>(&bf_a1);
          p_frag[ks][2] = *reinterpret_cast<const uint32_t*>(&bf_a2);
          p_frag[ks][3] = *reinterpret_cast<const uint32_t*>(&bf_a3);
        }
      }

#pragma unroll
      for (int off = 2; off > 0; off >>= 1) {
        p_sum0 += __shfl_xor_sync(0xffffffffu, p_sum0, off);
        p_sum1 += __shfl_xor_sync(0xffffffffu, p_sum1, off);
      }
      l0 = l0 * alpha0 + p_sum0;
      l1 = l1 * alpha1 + p_sum1;
      m0 = m0_new;
      m1 = m1_new;

#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        const int kn_row = ks * 16 + (lane & 15);
#pragma unroll
        for (int dt_pair = 0; dt_pair < 8; ++dt_pair) {
          const int d_off = (dt_pair * 2 + (lane >> 4)) * 8;
          uint32_t vb0, vb1, vb2, vb3;
          LdMatrixPagedX4TransBf16(vb0, vb1, vb2, vb3, s_v + kn_row * kStride + d_off);
          MmaPagedTcBf16(o_acc[dt_pair * 2 + 0], p_frag[ks][0], p_frag[ks][1], p_frag[ks][2], p_frag[ks][3], vb0, vb1);
          MmaPagedTcBf16(o_acc[dt_pair * 2 + 1], p_frag[ks][0], p_frag[ks][1], p_frag[ks][2], p_frag[ks][3], vb2, vb3);
        }
      }
    }
    if (!use_cp_async_pipe) {
      __syncthreads();
    }
  }

  if (row0_valid) {
    const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    __nv_bfloat16* out0 = output + (static_cast<int64_t>(row0_tok) * num_heads + row0_h) * 128;
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
      const int col0 = dt * 8 + 2 * t;
      const float vs0 = GetCacheScale(v_scale, hk * 128 + col0, v_per_channel);
      const float vs1 = GetCacheScale(v_scale, hk * 128 + col0 + 1, v_per_channel);
      *reinterpret_cast<__nv_bfloat162*>(out0 + col0) =
          __floats2bfloat162_rn(o_acc[dt][0] * inv_l0 * vs0, o_acc[dt][1] * inv_l0 * vs1);
    }
  }
  if (row1_valid) {
    const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    __nv_bfloat16* out1 = output + (static_cast<int64_t>(row1_tok) * num_heads + row1_h) * 128;
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
      const int col0 = dt * 8 + 2 * t;
      const float vs0 = GetCacheScale(v_scale, hk * 128 + col0, v_per_channel);
      const float vs1 = GetCacheScale(v_scale, hk * 128 + col0 + 1, v_per_channel);
      *reinterpret_cast<__nv_bfloat162*>(out1 + col0) =
          __floats2bfloat162_rn(o_acc[dt][2] * inv_l1 * vs0, o_acc[dt][3] * inv_l1 * vs1);
    }
  }
#endif
}

template <typename T, typename TCACHE>
Status LaunchPagedDecodeAttention(const T* query, const TCACHE* key_cache, const TCACHE* value_cache,
                                  const float* k_scale, const float* v_scale,
                                  const bool k_per_channel, const bool v_per_channel,
                                  const int* cumulative_seqlens_q, const int* cumulative_seqlens_kv,
                                  const int* block_table, const T* head_sink, T* output,
                                  float* partial_out, float* partial_max, float* partial_sum,
                                  const int batch_size, const int num_heads, const int kv_num_heads,
                                  const int head_size, const int block_size, const int max_num_blocks_per_seq,
                                  const int num_blocks,
                                  const int token_count, const int num_splits, const float scale,
                                  const float softcap, const int local_window_size, const bool is_causal,
                                  const bool use_smooth_softmax, cudaStream_t stream,
                                  const bool bf16_tc_supported = false,
                                  const int32_t* tree_parent_ids = nullptr) {
  if constexpr ((std::is_same_v<T, BFloat16> || std::is_same_v<T, __nv_bfloat16>) && std::is_same_v<TCACHE, int8_t>) {
    const int group_size = num_heads / kv_num_heads;
    if (bf16_tc_supported && head_size == 128 && group_size >= 1 && group_size <= 4 &&
        reinterpret_cast<uintptr_t>(key_cache) % 8 == 0 &&
        reinterpret_cast<uintptr_t>(value_cache) % 8 == 0) {
      const dim3 tc_grid(batch_size, kv_num_heads, num_splits);
      PagedDecodeGroupedTcInt8H128Kernel<<<tc_grid, 128, 0, stream>>>(
          reinterpret_cast<const __nv_bfloat16*>(query), key_cache, value_cache, k_scale,
          cumulative_seqlens_q, cumulative_seqlens_kv, block_table,
          partial_out, partial_max, partial_sum, num_heads, kv_num_heads, block_size, max_num_blocks_per_seq,
          num_blocks, token_count, num_splits, scale, softcap, local_window_size, is_causal, k_per_channel,
          tree_parent_ids);
      CUDA_RETURN_IF_ERROR(cudaGetLastError());

      const dim3 reduce_grid(num_heads, token_count);
      PagedDecodeReduce<T><<<reduce_grid, kPagedDecodeThreads, 0, stream>>>(
          output, partial_out, partial_max, partial_sum, v_scale, head_sink, num_heads, kv_num_heads,
          head_size, token_count, num_splits, v_per_channel, use_smooth_softmax);
      return CUDA_CALL(cudaGetLastError());
    }
  }
  const size_t smem_bytes = GetPagedDecodeSharedMemoryBytes(head_size);
  const dim3 grid(num_heads, token_count, num_splits);
  PagedDecodeSplitKV<T, TCACHE><<<grid, kPagedDecodeThreads, smem_bytes, stream>>>(
      query, key_cache, value_cache, k_scale, cumulative_seqlens_q, cumulative_seqlens_kv, block_table,
      partial_out, partial_max, partial_sum, batch_size, num_heads, kv_num_heads, head_size, block_size,
      max_num_blocks_per_seq, token_count, num_splits, scale, softcap, local_window_size, is_causal, k_per_channel,
      tree_parent_ids);
  CUDA_RETURN_IF_ERROR(cudaGetLastError());

  const dim3 reduce_grid(num_heads, token_count);
  PagedDecodeReduce<T><<<reduce_grid, kPagedDecodeThreads, 0, stream>>>(
      output, partial_out, partial_max, partial_sum, v_scale, head_sink, num_heads, kv_num_heads,
      head_size, token_count, num_splits, v_per_channel, use_smooth_softmax);
  return CUDA_CALL(cudaGetLastError());
}

////////// Unfused paged latent attention (absorbed MLA reference)
//
// Absorbed MLA is MQA with a wide key head and a narrower value head that *aliases* the leading
// v_head_size channels of the same cached row (docs/contrib_ops/cuda/paged_attention.md §12.2):
//
//   key   = [compressed_kv (kv_lora_rank) ; k_pe (qk_rope_head_dim)]   -> head_size    (576 in V3)
//   value = compressed_kv                                             -> v_head_size  (512 in V3)
//
// Neither FlashAttention nor the CUTLASS fMHA wrapper can express that: both cap head_size at 256
// and require v_head_size == head_size. This kernel is the correctness oracle called for in §12.7,
// and it is the only backend for LATENT until a fused MLA kernel lands. It handles arbitrary query
// lengths (prefill, chunked prefill and decode all take the same path), so causality is resolved
// per query token instead of assuming one new token per sequence.
//
// One CTA owns one (query token, query head) pair and streams the whole KV range in tiles, keeping
// an online-softmax (m, l) state and a v_head_size-wide fp32 accumulator in shared memory. The
// quantization scales are folded exactly as in the decode kernel: k_scale into Q at load time, and
// v_scale into the epilogue, so neither ever enters the softmax denominator.

constexpr int kLatentThreads = 256;
constexpr int kLatentTile = 64;  // KV tokens scored per iteration

// Shared memory: Q (head_size) + output accumulator (v_head_size) + tile logits + block reduction
// scratchpad, all fp32, followed by the tile's resolved page ids.
size_t GetPagedLatentSharedMemoryBytes(const int head_size, const int v_head_size) {
  const size_t float_elems = static_cast<size_t>(head_size) + static_cast<size_t>(v_head_size) +
                             kLatentTile + kLatentThreads;
  return float_elems * sizeof(float) + static_cast<size_t>(kLatentTile) * sizeof(int);
}

template <typename T, typename TCACHE>
__global__ void PagedLatentAttentionKernel(const T* __restrict__ query,             // [token, N, head_size]
                                           const TCACHE* __restrict__ key_cache,    // paged, head_size wide
                                           const TCACHE* __restrict__ value_cache,  // == key_cache in LATENT
                                           const float* __restrict__ k_scale,
                                           const float* __restrict__ v_scale,
                                           const int* __restrict__ cumulative_seqlens_q,
                                           const int* __restrict__ past_seqlens,
                                           const int* __restrict__ block_table,
                                           T* __restrict__ output,  // [token, N, v_head_size]
                                           const int batch_size,
                                           const int num_heads,
                                           const int kv_num_heads,
                                           const int head_size,
                                           const int v_head_size,
                                           const int block_size,
                                           const int max_num_blocks_per_seq,
                                           const float scale,
                                           const float softcap,
                                           const int local_window_size,
                                           const bool is_causal,
                                           const bool k_per_channel,
                                           const bool v_per_channel) {
  extern __shared__ float paged_latent_smem[];
  float* q_sh = paged_latent_smem;
  float* acc_sh = q_sh + head_size;
  float* logits_sh = acc_sh + v_head_size;
  float* red_sh = logits_sh + kLatentTile;
  int* block_id_sh = reinterpret_cast<int*>(red_sh + kLatentThreads);

  const int token_id = blockIdx.x;
  const int head_id = blockIdx.y;
  const int tid = threadIdx.x;

  // Locate the sequence this packed token belongs to and its position inside that sequence.
  // cumulative_seqlens_q is a non-decreasing prefix sum, so a binary search is exact for ragged
  // batches, including sequences that contribute zero new tokens.
  int left = 0;
  int right = batch_size - 1;
  while (left < right) {
    const int mid = left + (right - left) / 2;
    if (token_id < cumulative_seqlens_q[mid + 1]) {
      right = mid;
    } else {
      left = mid + 1;
    }
  }
  const int batch_id = left;
  const int s = token_id - cumulative_seqlens_q[batch_id];

  const int query_end = past_seqlens[batch_id] + s + 1;
  const int q_len = cumulative_seqlens_q[batch_id + 1] - cumulative_seqlens_q[batch_id];
  const int kv_end = is_causal ? query_end : past_seqlens[batch_id] + q_len;
  int kv_begin = 0;
  if (local_window_size > 0) {
    // local_window_size counts the current token, matching mha_varlen_fwd's window_size_left = W-1.
    kv_begin = max(0, query_end - local_window_size);
  }

  const int kv_head_id = head_id / (num_heads / kv_num_heads);
  const int64_t token_stride_in_page = static_cast<int64_t>(kv_num_heads) * head_size;
  const int64_t head_offset_in_page = static_cast<int64_t>(kv_head_id) * head_size;

  // Fold k_scale into Q: dot(q * k_scale, k_raw) == dot(q, dequant(k)), exactly.
  const T* q_ptr = query + (static_cast<int64_t>(token_id) * num_heads + head_id) * head_size;
  for (int c = tid; c < head_size; c += kLatentThreads) {
    q_sh[c] = static_cast<float>(q_ptr[c]) * GetCacheScale(k_scale, kv_head_id * head_size + c, k_per_channel);
  }
  for (int c = tid; c < v_head_size; c += kLatentThreads) {
    acc_sh[c] = 0.0f;
  }
  __syncthreads();

  constexpr int kNumWarps = kLatentThreads / 32;
  const int warp_id = tid / 32;
  const int lane_id = tid % 32;
  // Match FlashAttention's softcap spelling: softcap * tanh(qk * scale / softcap).
  const float softcap_scale = softcap > 0.0f ? (scale / softcap) : 0.0f;

  float m_state = -FLT_MAX;
  float l_state = 0.0f;

  for (int tile_begin = kv_begin; tile_begin < kv_end; tile_begin += kLatentTile) {
    const int tile_len = min(kLatentTile, kv_end - tile_begin);

    // ---- QK over the full head_size (compressed_kv and k_pe together) ----
    for (int t = warp_id; t < tile_len; t += kNumWarps) {
      const int pos = tile_begin + t;
      const int block_index = pos / block_size;
      const int block_id = block_index < max_num_blocks_per_seq
                               ? block_table[batch_id * max_num_blocks_per_seq + block_index]
                               : -1;
      float dot = 0.0f;
      if (block_id >= 0) {
        const TCACHE* k_ptr = key_cache +
                              (static_cast<int64_t>(block_id) * block_size + (pos % block_size)) * token_stride_in_page +
                              head_offset_in_page;
        for (int c = lane_id; c < head_size; c += 32) {
          dot += q_sh[c] * CacheToFloat<TCACHE>(k_ptr[c]);
        }
      }
#pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1) {
        dot += __shfl_xor_sync(0xFFFFFFFFU, dot, offset);
      }
      if (lane_id == 0) {
        block_id_sh[t] = block_id;
        logits_sh[t] = block_id < 0 ? -FLT_MAX
                                    : (softcap > 0.0f ? softcap * tanhf(dot * softcap_scale) : dot * scale);
      }
    }
    __syncthreads();

    // ---- tile max ----
    float local_max = -FLT_MAX;
    for (int t = tid; t < tile_len; t += kLatentThreads) {
      local_max = fmaxf(local_max, logits_sh[t]);
    }
    red_sh[tid] = local_max;
    __syncthreads();
    for (int stride = kLatentThreads / 2; stride > 0; stride >>= 1) {
      if (tid < stride) {
        red_sh[tid] = fmaxf(red_sh[tid], red_sh[tid + stride]);
      }
      __syncthreads();
    }
    const float m_tile = red_sh[0];
    __syncthreads();

    // A tile whose pages are all unmapped contributes nothing; skipping it also avoids the
    // degenerate rescale exp(-FLT_MAX - -FLT_MAX) == 1.
    if (m_tile == -FLT_MAX) {
      continue;
    }

    const float m_new = fmaxf(m_state, m_tile);
    const float alpha = __expf(m_state - m_new);  // 0 on the first contributing tile

    float local_sum = 0.0f;
    for (int t = tid; t < tile_len; t += kLatentThreads) {
      const float p = __expf(logits_sh[t] - m_new);
      logits_sh[t] = p;
      local_sum += p;
    }
    red_sh[tid] = local_sum;
    __syncthreads();
    for (int stride = kLatentThreads / 2; stride > 0; stride >>= 1) {
      if (tid < stride) {
        red_sh[tid] += red_sh[tid + stride];
      }
      __syncthreads();
    }
    const float sum_tile = red_sh[0];
    __syncthreads();

    l_state = l_state * alpha + sum_tile;
    m_state = m_new;

    // ---- PV over the leading v_head_size channels of the same cached rows ----
    for (int c = tid; c < v_head_size; c += kLatentThreads) {
      float acc = acc_sh[c] * alpha;
      for (int t = 0; t < tile_len; ++t) {
        const int block_id = block_id_sh[t];
        if (block_id < 0) {
          continue;
        }
        const int pos = tile_begin + t;
        const TCACHE* v_ptr = value_cache +
                              (static_cast<int64_t>(block_id) * block_size + (pos % block_size)) * token_stride_in_page +
                              head_offset_in_page;
        acc += logits_sh[t] * CacheToFloat<TCACHE>(v_ptr[c]);
      }
      acc_sh[c] = acc;
    }
    __syncthreads();
  }

  const int64_t out_base = (static_cast<int64_t>(token_id) * num_heads + head_id) * v_head_size;
  const float inv_l = (m_state == -FLT_MAX || l_state <= 0.0f) ? 0.0f : (1.0f / l_state);
  for (int c = tid; c < v_head_size; c += kLatentThreads) {
    // V channels are a prefix of the head_size-wide cached row, so a PER_CHANNEL scale is indexed
    // with the head_size stride even though only v_head_size of those channels are read.
    output[out_base + c] = static_cast<T>(acc_sh[c] * inv_l *
                                          GetCacheScale(v_scale, kv_head_id * head_size + c, v_per_channel));
  }
}

template <typename T, typename TCACHE>
Status LaunchPagedLatentAttention(const T* query, const TCACHE* key_cache, const TCACHE* value_cache,
                                  const float* k_scale, const float* v_scale, const bool k_per_channel,
                                  const bool v_per_channel, const int* cumulative_seqlens_q,
                                  const int* past_seqlens, const int* block_table, T* output,
                                  const int batch_size, const int num_heads, const int kv_num_heads,
                                  const int head_size, const int v_head_size, const int block_size,
                                  const int max_num_blocks_per_seq, const int token_count, const float scale,
                                  const float softcap, const int local_window_size, const bool is_causal,
                                  cudaStream_t stream) {
  const size_t smem_bytes = GetPagedLatentSharedMemoryBytes(head_size, v_head_size);
  const dim3 grid(token_count, num_heads);
  PagedLatentAttentionKernel<T, TCACHE><<<grid, kLatentThreads, smem_bytes, stream>>>(
      query, key_cache, value_cache, k_scale, v_scale, cumulative_seqlens_q, past_seqlens, block_table, output,
      batch_size, num_heads, kv_num_heads, head_size, v_head_size, block_size, max_num_blocks_per_seq, scale,
      softcap, local_window_size, is_causal, k_per_channel, v_per_channel);
  return CUDA_CALL(cudaGetLastError());
}

////////// Launch Kernels

// Prologue shared by every backend: unpack packed QKV, run the fused QK-Norm + rotary kernel when
// requested, and scatter K/V into the paged cache (quantizing on the way in when the cache is
// quantized). None of this depends on which attention backend runs afterwards. On return
// *query_out points at the densified, post-prologue Q.
// Row stride of a packed QKV query (wider than Q + K + V when the output gate is packed after V).
inline int PackedQkvStride(const contrib::PagedAttentionParameters& parameters) {
  return parameters.packed_qkv_stride > 0 ? parameters.packed_qkv_stride
                                          : parameters.hidden_size + 2 * parameters.kv_hidden_size;
}

template <typename T, typename TCACHE>
Status PrepareQueryAndCache(cudaStream_t stream, contrib::PagedAttentionParameters& parameters,
                            PagedAttentionData<T, TCACHE>& data, const int max_threads_per_block,
                            T** query_out, T** key_out = nullptr, T** value_out = nullptr,
                            int* key_stride_out = nullptr, int* value_stride_out = nullptr) {
  const int batch_size = parameters.batch_size;
  const int token_count = parameters.token_count;
  const int q_hidden_size = parameters.hidden_size;
  const int kv_hidden_size = parameters.kv_hidden_size;
  const int num_heads = parameters.num_heads;
  const int kv_num_heads = parameters.kv_num_heads;
  const int head_size = parameters.head_size;

  T* query = const_cast<T*>(data.query);
  T* key;
  T* value;
  if (!parameters.is_packed_qkv) {
    key = const_cast<T*>(data.key);
    value = const_cast<T*>(data.value);
  } else {
    key = reinterpret_cast<T*>(query) + static_cast<size_t>(num_heads * head_size);
    value = reinterpret_cast<T*>(key) + static_cast<size_t>(kv_num_heads * head_size);
  }

  int* cumulative_seqlens_q = const_cast<int*>(data.cumulative_seqlens_q);
  int* past_seqlens = const_cast<int*>(data.past_seqlens);
  bool cache_stored = false;

  if (parameters.do_rotary || parameters.use_qk_norm) {
    // Fused QK-Norm + rotary prologue. Also unpacks Q and K in case of packed_qkv.
    // One launch covers the Q heads and then the K heads. With prologue_q_out set (XQA PER_CHANNEL K), Q is written
    // there with the K scale folded in and the fold's normalizer is published, replacing two follow-up kernels.
    // The cuDNN prefill reads Q from its padded buffer, so the prologue writes it there directly.
    auto q_buffer = data.prologue_q_out != nullptr    ? data.prologue_q_out
                    : data.cudnn_prefill_q != nullptr ? data.cudnn_prefill_q
                                                      : data.workspace_buffer;
    auto k_buffer = data.workspace_buffer + token_count * num_heads * head_size;
    const int packed_seq_stride = parameters.is_packed_qkv ? PackedQkvStride(parameters) : -1;
    const int rotary_dim = parameters.do_rotary ? parameters.rotary_dim : 0;
    QkPrologueExtra<T> extra;
    extra.output2 = k_buffer;
    extra.input2 = key;
    extra.norm_weight2 = data.k_norm_weight;
    extra.norm_weight_constant = data.qk_norm_weights_constant;
    extra.metadata_complete = data.sequence_validity == nullptr && data.tree_row_invalid == nullptr;
    if (data.prologue_q_out != nullptr) {
      extra.fold_scale = data.k_scale;
      extra.fold_scale_constant = data.k_scale_constant;
      extra.fold_count = kv_num_heads * head_size;
      extra.fold_group = num_heads / kv_num_heads;
      extra.fold_attention_scale = data.prologue_attention_scale;
      extra.fold_norm_out = data.prologue_q_scale_norm;
    }
    // Store K and V into the paged cache from the prologue itself (one launch instead of two) for derived slots.
    constexpr bool kFusableCache = std::is_same_v<TCACHE, int8_t> || std::is_same_v<TCACHE, T>;
    static const bool fused_store_enabled =
        ParseEnvironmentVariableWithDefault<int>("ORT_PAGED_FUSED_KV_STORE", 1) != 0;
    if (kFusableCache && fused_store_enabled && data.slot_mapping == nullptr && !parameters.is_latent_kv &&
        data.value_cache != nullptr && data.block_table != nullptr) {
      extra.cache_kind = std::is_same_v<TCACHE, int8_t> ? 1 : 2;
      extra.key_cache = data.key_cache;
      extra.value_cache = data.value_cache;
      extra.k_cache_scale = data.k_scale;
      extra.v_cache_scale = data.v_scale;
      extra.k_per_channel = parameters.k_quant_type == KVQuantizationType::PER_CHANNEL;
      extra.v_per_channel = parameters.v_quant_type == KVQuantizationType::PER_CHANNEL;
      extra.value_input = value;
      extra.value_seq_stride = parameters.is_packed_qkv ? PackedQkvStride(parameters) : kv_hidden_size;
      extra.kv_hidden_size = kv_hidden_size;
      extra.block_table = data.block_table;
      extra.sequence_validity = data.sequence_validity;
      extra.tree_row_invalid = data.tree_row_invalid;
      extra.max_num_blocks_per_seq = parameters.max_num_blocks_per_seq;
      extra.block_size = parameters.block_size;
      extra.num_slots = static_cast<int64_t>(parameters.num_blocks) * parameters.block_size;
      cache_stored = true;
    }
    ORT_RETURN_IF_ERROR(LaunchQkNormRotaryKernel<T>(
        stream, q_buffer, query, past_seqlens, cumulative_seqlens_q, data.cos_cache, data.sin_cache,
        data.rotary_cache_length, data.q_norm_weight, parameters.qk_norm_epsilon, batch_size, token_count, num_heads,
        head_size, rotary_dim, parameters.rotary_offset, parameters.rotary_interleaved, packed_seq_stride,
        max_threads_per_block, data.tree_parent_ids, extra, kv_num_heads, data.vectorized_qk_prologue));
    query = q_buffer;
    key = k_buffer;
  } else if (parameters.is_packed_qkv) {
    // Only unpack Q. K and V are unpacked by ReshapeAndCache.
    auto q_buffer = data.cudnn_prefill_q != nullptr ? data.cudnn_prefill_q : data.workspace_buffer;
    const int packed_seq_stride = PackedQkvStride(parameters);
    ORT_RETURN_IF_ERROR(LaunchUnpackCumulative<T>(
        query, q_buffer, token_count, q_hidden_size, packed_seq_stride, stream, max_threads_per_block));
    query = q_buffer;
  }

  // Insert key and value into block-based KV cache. The prologue (if it ran) already densified K
  // into the workspace, so only the "no prologue" packed-QKV case still needs the packed stride.
  const bool k_is_packed = parameters.is_packed_qkv && !(parameters.do_rotary || parameters.use_qk_norm);
  const int key_stride = k_is_packed ? PackedQkvStride(parameters) : kv_hidden_size;
  const int value_stride = parameters.is_packed_qkv ? PackedQkvStride(parameters) : kv_hidden_size;
  const bool k_per_channel = parameters.k_quant_type == KVQuantizationType::PER_CHANNEL;
  const bool v_per_channel = parameters.v_quant_type == KVQuantizationType::PER_CHANNEL;
  if (cache_stored) {
    // Done by the prologue.
  } else if constexpr (std::is_same_v<TCACHE, uint8_t>) {
    if (data.slot_mapping != nullptr) {
      ORT_RETURN_IF_ERROR(LaunchCacheHeads(
          key, value, data, parameters,
          ExplicitSlotResolver{
              data.slot_mapping, cumulative_seqlens_q,
              data.sequence_validity, batch_size, data.tree_row_invalid},
          key_stride, value_stride, stream));
    } else {
      DerivedSlotResolver resolver{
          data.block_table, past_seqlens, cumulative_seqlens_q,
          data.sequence_validity, batch_size,
          parameters.max_num_blocks_per_seq, parameters.block_size, data.tree_row_invalid};
      ORT_RETURN_IF_ERROR(LaunchCacheHeads(key, value, data, parameters, resolver, key_stride, value_stride, stream));
    }
  } else {
    ORT_RETURN_IF_ERROR((LaunchReshapeAndCache<T, TCACHE>(
        key, value, data.key_cache, data.value_cache, data.k_scale, data.v_scale, k_per_channel, v_per_channel,
        const_cast<int*>(data.block_table), past_seqlens, cumulative_seqlens_q,
        data.sequence_validity, data.slot_mapping, batch_size,
        parameters.max_num_blocks_per_seq, token_count, kv_hidden_size, parameters.block_size,
        parameters.num_blocks, key_stride, value_stride, stream, max_threads_per_block,
        data.tree_row_invalid)));
  }

  *query_out = query;
  if (key_out != nullptr) {
    *key_out = key;
    *value_out = value;
    *key_stride_out = key_stride;
    *value_stride_out = value_stride;
  }
  return Status::OK();
}

// LATENT (absorbed MLA) backend. The latent row is written to the single physical cache by the
// shared prologue (which also applies offset RoPE to the k_pe suffix), then the unfused latent
// kernel reads K and V out of that same cache.
template <typename T, typename TCACHE>
Status LatentAttention(
    const cudaDeviceProp& device_prop,
    cudaStream_t stream,
    contrib::PagedAttentionParameters& parameters,
    PagedAttentionData<T, TCACHE>& data,
    float scale) {
  T* query = nullptr;
  ORT_RETURN_IF_ERROR((PrepareQueryAndCache<T, TCACHE>(stream, parameters, data,
                                                       device_prop.maxThreadsPerBlock, &query)));

  // V shares the physical elements of K, so it must be dequantized with the scale those elements
  // were stored with: k_scale, not v_scale (which validation requires to be absent in LATENT).
  ORT_RETURN_IF_ERROR((LaunchPagedLatentAttention<T, TCACHE>(
      query, data.key_cache, /*value_cache*/ data.key_cache, data.k_scale, /*v_scale*/ data.k_scale,
      parameters.k_quant_type == KVQuantizationType::PER_CHANNEL,
      parameters.k_quant_type == KVQuantizationType::PER_CHANNEL,
      data.cumulative_seqlens_q, data.past_seqlens, data.block_table, data.output,
      parameters.batch_size, parameters.num_heads, parameters.kv_num_heads, parameters.head_size,
      parameters.v_head_size, parameters.block_size, parameters.max_num_blocks_per_seq,
      parameters.token_count, scale, parameters.softcap, parameters.local_window_size, parameters.is_causal, stream)));

  DUMP_TENSOR_INIT();
  DUMP_TENSOR("latent (MLA) paged attention output", data.output, parameters.token_count, parameters.num_heads,
              parameters.v_head_size);

  return Status::OK();
}

template <typename T, typename TCACHE>
Status PagedDecodeAttention(
    const cudaDeviceProp& device_prop,
    cudaStream_t stream,
    contrib::PagedAttentionParameters& parameters,
    PagedAttentionData<T, TCACHE>& data,
    float scale) {
  T* query = nullptr;
  ORT_RETURN_IF_ERROR((PrepareQueryAndCache<T, TCACHE>(stream, parameters, data,
                                                       device_prop.maxThreadsPerBlock, &query)));

  ORT_RETURN_IF_ERROR((LaunchPagedDecodeAttention<T, TCACHE>(
      query, data.key_cache, data.value_cache, data.k_scale, data.v_scale,
      parameters.k_quant_type == KVQuantizationType::PER_CHANNEL,
      parameters.v_quant_type == KVQuantizationType::PER_CHANNEL,
      data.cumulative_seqlens_q, data.cumulative_seqlens_kv, data.block_table, data.head_sink, data.output,
      data.decode_partial_out, data.decode_partial_max, data.decode_partial_sum,
      parameters.batch_size, parameters.num_heads, parameters.kv_num_heads, parameters.head_size,
      parameters.block_size, parameters.max_num_blocks_per_seq, parameters.num_blocks,
      parameters.token_count, data.num_splits,
      scale, parameters.softcap, parameters.local_window_size, parameters.is_causal,
      parameters.use_smooth_softmax, stream,
      device_prop.major >= 8 && data.bf16_tc_supported,
      data.tree_parent_ids)));

  DUMP_TENSOR_INIT();
  DUMP_TENSOR("paged decode attention output", data.output, parameters.token_count, parameters.num_heads,
              parameters.head_size);

  return Status::OK();
}

////////// Paged XQA decode backend
//
// PagedDecodeSplitKV above is a portable scalar kernel: it dequantizes one cache element per
// thread into fp32 and reduces through shared memory, which sustains only a small fraction of
// HBM bandwidth. XQA is the tensor-core decode kernel already used by GroupQueryAttention, and
// TensorRT-LLM's copy of it (contrib_ops/cuda/bert/xqa) supports a paged cache directly. Three
// things have to be reconciled to use it here:
//
//  1. Page size. XQA requires tokensPerPage to divide its CTA tile in the sequence dimension, so
//     the kernels are compiled for kXqaTokensPerPage (128) tokens. PagedAttention's block_size is
//     a graph attribute (256 by default). Because the KV pool is contiguous --
//     [num_blocks, block_size, kv_num_heads, head_size] -- and XQA's PAGED_KV_CACHE_LAYOUT == 1
//     page is exactly [tokens_per_page, kv_num_heads, head_size], block b is bit-for-bit the
//     concatenation of pages [b * pages_per_block, (b + 1) * pages_per_block). ExpandBlockTable-
//     ToPages rewrites blocks larger than 128 tokens accordingly. A 128-token block table is
//     already in XQA page units and passes through without scratch allocation or expansion.
//  2. Per-channel scales. XQA only accepts a scalar dequantization scale per cache. A PER_CHANNEL
//     scale is folded out exactly the same way GroupQueryAttention does it (see the derivation
//     next to LaunchScaleHeadsByChannelScale in group_query_attention_qdq.cuh): k_scale into Q
//     (it multiplies the QK contraction dim) and v_scale into the attention output (it is a free
//     dim of the PV accumulation, so it never touches the softmax denominator). The K fold is
//     normalized by a power of two so the fp16 copy of Q cannot overflow; see
//     PagedScaleNormalizerKernel.
//  3. Attention sinks. XQA consumes them as fp32, laid out [kv_head][group] -- which is ORT's
//     [num_heads] order -- so only a dtype conversion is needed.

// block_table [batch, max_num_blocks_per_seq] -> page_table [batch, max_num_blocks_per_seq *
// pages_per_block]. An unmapped block (-1) expands to unmapped pages.
__global__ void ExpandBlockTableToPages(const int* __restrict__ block_table,
                                        int* __restrict__ page_table,
                                        const int max_num_blocks_per_seq,
                                        const int pages_per_block,
                                        const int total_pages) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= total_pages) {
    return;
  }
  const int pages_per_seq = max_num_blocks_per_seq * pages_per_block;
  const int seq = i / pages_per_seq;
  const int page_in_seq = i - seq * pages_per_seq;
  const int block_id = block_table[seq * max_num_blocks_per_seq + page_in_seq / pages_per_block];
  page_table[i] = block_id < 0 ? -1 : block_id * pages_per_block + (page_in_seq % pages_per_block);
}

// Multiply every head vector by a PER_CHANNEL scale indexed [kv_head, channel]. Used to fold
// k_scale into Q before XQA and v_scale into XQA's output afterwards. dst may alias src (the
// output scaling is done in place), so neither pointer is marked __restrict__.
// When scale_norm is set, the scale is divided by it first; XQA multiplies the same value back
// into qkScale, which keeps the folded product inside T's range without changing the result.
template <typename T>
__global__ void PagedFoldChannelScaleKernel(T* dst,
                                            const T* src,
                                            const float* __restrict__ channel_scale,
                                            const float* __restrict__ scale_norm,
                                            const int num_heads, const int head_size,
                                            const int group_size, const int64_t total_elements) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= total_elements) {
    return;
  }
  const int h = static_cast<int>(i / head_size) % num_heads;
  const int c = static_cast<int>(i % head_size);
  const float scale = channel_scale[(h / group_size) * head_size + c];
  const float normalized_scale = (scale_norm == nullptr) ? scale : (scale / scale_norm[0]);
  dst[i] = static_cast<T>(static_cast<float>(src[i]) * normalized_scale);
}

// out = T(T(out * v_scale[kv_head, channel]) * T(sigmoid(gate))): the PER_CHANNEL V fold followed by the output
// gate, rounded as the two separate passes would be.
template <typename T>
__global__ void PagedVScaleOutputGateKernel(T* out, const float* __restrict__ v_scale, const T* __restrict__ gate,
                                            const int num_heads, const int head_size, const int group_size,
                                            const int64_t total_elements, const int gate_stride) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const bool active = i < total_elements;
  const int h = static_cast<int>(i / head_size) % num_heads;
  const int c = static_cast<int>(i % head_size);
  const float vs = active ? v_scale[(h / group_size) * head_size + c] : 0.0f;  // constant: read before the PDL wait
  onnxruntime::cuda::PdlWait();
  onnxruntime::cuda::PdlLaunchDependents();
  if (!active) {
    return;
  }
  const T scaled = static_cast<T>(static_cast<float>(out[i]) * vs);
  const int row_size = num_heads * head_size;
  const int64_t g = gate_stride == row_size ? i : (i / row_size) * gate_stride + i % row_size;
  const float s = static_cast<float>(static_cast<T>(1.0f / (1.0f + __expf(-static_cast<float>(gate[g])))));
  out[i] = static_cast<T>(static_cast<float>(scaled) * s);
}

// Normalizer for the PER_CHANNEL K fold, computed in one block so the XQA path stays capturable.
//
// The fold stores Q * k_scale in T, so a large scale saturates fp16 and a zero cache code then
// turns that infinity into a NaN. Dividing the scale table by this normalizer and handing the
// normalizer to XQA as its scalar K scale keeps the product in range: XQA folds it back into
// qkScale once per CTA, outside the K/V loop, so the result is unchanged.
//
// The normalizer is the power of two just above max|k_scale| rather than max|k_scale| itself:
// dividing by it is exact, so the fold adds no rounding of its own; qkScale * norm is an exponent
// adjustment in fp32, so reapplying it is exact too; and every normalized scale then lies in
// (0, 1], so |Q * s| <= |Q| and the fp16 store cannot overflow for any finite table. The exponent
// is bounded so both the normalizer and attention_scale * normalizer stay in fp32's normal range.
//
// Channels more than 24 binades below the largest flush to zero in fp16. Calibrated tables sit far
// inside that budget (the widest we have measured spans 4.9 binades), but a table that does not can
// be routed to the portable FP32 kernel with ORT_ENABLE_XQA_PER_CHANNEL_KV=0.
__global__ void PagedScaleNormalizerKernel(float* __restrict__ out, const float* __restrict__ scale,
                                           const int count, const float attention_scale) {
  constexpr int kWarpSize = 32;
  __shared__ float warp_max[kWarpSize];
  float local = 0.0f;
  for (int i = threadIdx.x; i < count; i += blockDim.x) {
    const float s = fabsf(scale[i]);
    local = fmaxf(local, isfinite(s) ? s : 0.0f);
  }
  for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
    local = fmaxf(local, __shfl_down_sync(0xffffffffu, local, offset));
  }
  const int lane = threadIdx.x % kWarpSize;
  const int warp = threadIdx.x / kWarpSize;
  if (lane == 0) {
    warp_max[warp] = local;
  }
  __syncthreads();
  if (warp == 0) {
    const int num_warps = (blockDim.x + kWarpSize - 1) / kWarpSize;
    local = lane < num_warps ? warp_max[lane] : 0.0f;
    for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
      local = fmaxf(local, __shfl_down_sync(0xffffffffu, local, offset));
    }
    if (lane == 0) {
      // An all-zero (or non-finite) table would make the normalized fold 0/0, so it reports 1.
      // 126 - ilogb(attention_scale) keeps attention_scale * 2^e below 2^127.
      const int headroom = 126 - ilogbf(fmaxf(attention_scale, 1.0f));
      const int exponent = max(min(ilogbf(local) + 1, headroom), -126);
      out[0] = local > 0.0f ? ldexpf(1.0f, exponent) : 1.0f;
    }
  }
}

template <typename T>
__global__ void PagedConvertHeadSinkToFloatKernel(float* __restrict__ dst, const T* __restrict__ src,
                                                  const int count) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) {
    dst[i] = static_cast<float>(src[i]);
  }
}

// Packed mask for the speculative XQA kernel: row = query token (global, packed token-major),
// bit p of word w = "may attend to draft token w*32+p".
__global__ void PagedXqaSpecDecMaskKernel(uint32_t* __restrict__ mask,
                                          const int* __restrict__ cumulative_seqlens_q,
                                          const int32_t* __restrict__ tree_parent_ids,
                                          const int batch_size,
                                          const int token_count,
                                          const int words_per_row,
                                          const bool is_causal) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= token_count * words_per_row) {
    return;
  }

  const int token_id = i / words_per_row;
  const int word = i - token_id * words_per_row;
  int lo = 0;
  int hi = batch_size;
  while (lo < hi) {
    const int mid = lo + (hi - lo) / 2;
    if (token_id < cumulative_seqlens_q[mid + 1]) {
      hi = mid;
    } else {
      lo = mid + 1;
    }
  }

  const int seq_start = cumulative_seqlens_q[lo];
  const int local_row = token_id - seq_start;
  const int q_len = cumulative_seqlens_q[lo + 1] - seq_start;
  if (tree_parent_ids != nullptr && q_len > 0 && tree_parent_ids[seq_start] != -2) {
    uint32_t word_mask = 0u;
    int cur = local_row;
    for (int step = 0; step < 32 && cur >= 0 && cur < q_len; ++step) {
      if ((cur >> 5) == word) {
        word_mask |= (uint32_t{1} << (cur & 31));
      }
      const int next_parent = tree_parent_ids[seq_start + cur];
      cur = (next_parent >= 0 && next_parent < cur) ? next_parent : -1;
    }
    mask[i] = word_mask;
    return;
  }
  const int allowed_bits = (is_causal ? local_row + 1 : q_len) - word * 32;
  // Do NOT write this as `clamped == 32`. ptxas (CUDA 13.0.48) folds min/max into VIMNMX.RELU and
  // then reuses that instruction's clamp predicate for an equality test against the clamp bound
  // with inverted polarity, so `max(0, min(32, x)) == 32` is true for every x. That silently made
  // every mask word all-ones, i.e. no intra-block causal mask at all.
  uint32_t value;
  if (allowed_bits >= 32) {
    value = ~uint32_t{0};
  } else if (allowed_bits <= 0) {
    value = 0u;
  } else {
    value = (uint32_t{1} << allowed_bits) - 1u;
  }
  mask[i] = value;
}

template <typename T, typename TCACHE>
Status PagedXqaDecodeAttention(
    const cudaDeviceProp& device_prop,
    cudaStream_t stream,
    contrib::PagedAttentionParameters& parameters,
    PagedAttentionData<T, TCACHE>& data,
    float scale) {
  const int max_threads_per_block = device_prop.maxThreadsPerBlock;
  const int batch_size = parameters.batch_size;
  const int num_heads = parameters.num_heads;
  const int kv_num_heads = parameters.kv_num_heads;
  const int head_size = parameters.head_size;

  const bool k_per_channel_fold = parameters.k_quant_type == KVQuantizationType::PER_CHANNEL;
  const bool prologue_fold = k_per_channel_fold && (parameters.do_rotary || parameters.use_qk_norm) &&
                             data.xqa_query != nullptr && data.xqa_k_scale_norm != nullptr;
  if (prologue_fold) {
    data.prologue_q_out = data.xqa_query;
    data.prologue_q_scale_norm = data.xqa_k_scale_norm;
    data.prologue_attention_scale = scale;
  }
  T* query = nullptr;
  ORT_RETURN_IF_ERROR((PrepareQueryAndCache<T, TCACHE>(stream, parameters, data, max_threads_per_block, &query)));
  data.prologue_q_out = nullptr;

  const int pages_per_block = parameters.block_size / onnxruntime::contrib::cuda::kXqaTokensPerPage;
  const int max_pages_per_seq = parameters.max_num_blocks_per_seq * pages_per_block;
  const int* page_table = data.block_table;
  if (pages_per_block > 1 && !data.use_gqa_decode) {
    ORT_RETURN_IF_NOT(data.xqa_page_table_scratch, "XQA page-table scratch was not allocated.");
    const int total_pages = batch_size * max_pages_per_seq;
    const int blocks = (total_pages + max_threads_per_block - 1) / max_threads_per_block;
    ExpandBlockTableToPages<<<blocks, max_threads_per_block, 0, stream>>>(
        data.block_table, data.xqa_page_table_scratch,
        parameters.max_num_blocks_per_seq, pages_per_block, total_pages);
    CUDA_RETURN_IF_ERROR(cudaGetLastError());
    page_table = data.xqa_page_table_scratch;
  }

  const bool k_per_channel = parameters.k_quant_type == KVQuantizationType::PER_CHANNEL;
  const bool v_per_channel = parameters.v_quant_type == KVQuantizationType::PER_CHANNEL;
  const int64_t q_elements = static_cast<int64_t>(parameters.token_count) * num_heads * head_size;

  if (k_per_channel && !prologue_fold) {
    // Q may point straight at the (const) graph input when there is no packed-QKV / rotary
    // prologue, so the scaled copy always goes to a dedicated scratch buffer.
    ORT_RETURN_IF_NOT(data.xqa_k_scale_norm, "XQA k_scale normalizer scratch was not allocated.");
    ORT_RETURN_IF_NOT(data.xqa_query, "XQA folded-query scratch was not allocated.");
    PagedScaleNormalizerKernel<<<1, 256, 0, stream>>>(data.xqa_k_scale_norm, data.k_scale,
                                                      kv_num_heads * head_size, scale);
    CUDA_RETURN_IF_ERROR(cudaGetLastError());
    const int blocks = static_cast<int>((q_elements + max_threads_per_block - 1) / max_threads_per_block);
    PagedFoldChannelScaleKernel<T><<<blocks, max_threads_per_block, 0, stream>>>(
        data.xqa_query, query, data.k_scale, data.xqa_k_scale_norm, num_heads, head_size,
        num_heads / kv_num_heads, q_elements);
    CUDA_RETURN_IF_ERROR(cudaGetLastError());
    query = data.xqa_query;
  }

  const float* attention_sinks = nullptr;
  if (parameters.use_smooth_softmax && data.head_sink != nullptr) {
    const int blocks = (num_heads + max_threads_per_block - 1) / max_threads_per_block;
    PagedConvertHeadSinkToFloatKernel<T><<<blocks, max_threads_per_block, 0, stream>>>(
        data.xqa_head_sink, data.head_sink, num_heads);
    CUDA_RETURN_IF_ERROR(cudaGetLastError());
    attention_sinks = data.xqa_head_sink;
  }

  constexpr bool kIsFp8Cache =
#if defined(USE_FP8_KV_CACHE) && !defined(DISABLE_FLOAT8_TYPES)
      std::is_same<TCACHE, Float8E4M3FN>::value;
#else
      false;
#endif
  constexpr bool kIsInt8Cache = std::is_same<TCACHE, int8_t>::value;
  constexpr bool kIsInt4Cache = std::is_same_v<TCACHE, uint8_t>;
  const XqaQuantType kv_quant_type =
      kIsInt4Cache  ? XqaQuantType::kInt4
      : kIsFp8Cache ? XqaQuantType::kFp8
                    : (kIsInt8Cache ? XqaQuantType::kInt8 : XqaQuantType::kNone);
  // A PER_CHANNEL K scale is folded into Q up to a power-of-two normalizer, which XQA reapplies as
  // its scalar scale; a PER_CHANNEL V scale is applied to the output below, so XQA sees a null
  // scale (one).
  const float* xqa_k_scale = k_per_channel ? data.xqa_k_scale_norm : data.k_scale;
  const float* xqa_v_scale = v_per_channel ? nullptr : data.v_scale;
  if constexpr (std::is_same_v<T, BFloat16> && (std::is_same_v<TCACHE, int8_t> || kIsInt4Cache)) {
    if (data.use_gqa_decode) {
      PagedGqaDecodeParams gp;
      gp.query = reinterpret_cast<const __nv_bfloat16*>(query);
      gp.key_cache = data.key_cache;
      gp.value_cache = data.value_cache;
      gp.int4 = kIsInt4Cache;
      gp.block_table = data.block_table;
      gp.past_seqlens = data.past_seqlens;
      gp.cumulative_seqlens_q = data.cumulative_seqlens_q;
      gp.qk_scale_mult = xqa_k_scale;
      gp.scale = scale;
      gp.batch = batch_size;
      gp.tokens = parameters.token_count;
      gp.num_heads = num_heads;
      gp.kv_heads = kv_num_heads;
      gp.block_size = parameters.block_size;
      gp.max_blocks_per_seq = parameters.max_num_blocks_per_seq;
      gp.num_blocks = parameters.num_blocks;
      gp.local_window = parameters.local_window_size;
      gp.num_splits = data.gqa_decode_splits;
      gp.wgmma = data.gqa_decode_wgmma;
      gp.prefill = data.gqa_decode_prefill;
      gp.partial_o = data.gqa_partial_o;
      gp.partial_ml = data.gqa_partial_ml;
      gp.output = reinterpret_cast<__nv_bfloat16*>(data.output);
      gp.v_scale = v_per_channel ? data.v_scale : nullptr;
      gp.gate = reinterpret_cast<const __nv_bfloat16*>(data.output_gate);
      gp.gate_stride = data.output_gate_stride > 0 ? data.output_gate_stride : num_heads * head_size;
      // The fused QK prologue (launched for rotary or QK-norm) waits for its predecessor before its dependents launch.
      gp.metadata_ready = parameters.do_rotary || parameters.use_qk_norm;
      gp.tree_parent_ids = data.tree_parent_ids;
      gp.encoding_terms = data.encoding_terms;
      gp.encoding_scale = data.encoding_scale;
      gp.encoded_output = data.encoded_output;
      ORT_RETURN_IF_ERROR(LaunchPagedGqaDecode(gp, stream));
      data.output_gate_applied = data.output_gate != nullptr;
      DUMP_TENSOR_INIT();
      DUMP_TENSOR("paged gqa decode attention output", data.output, parameters.token_count, parameters.num_heads,
                  parameters.head_size);
      return Status::OK();
    }
  }
  if (data.use_xqa_spec_dec) {
    ORT_RETURN_IF_NOT(data.xqa_spec_dec_mask, "Speculative XQA mask scratch was not allocated.");
    const int words_per_row = (data.max_query_len + 31) / 32;
    const int mask_words = parameters.token_count * words_per_row;
    const int blocks = (mask_words + max_threads_per_block - 1) / max_threads_per_block;
    PagedXqaSpecDecMaskKernel<<<blocks, max_threads_per_block, 0, stream>>>(
        data.xqa_spec_dec_mask, data.cumulative_seqlens_q, data.tree_parent_ids, batch_size,
        parameters.token_count, words_per_row, parameters.is_causal);
    CUDA_RETURN_IF_ERROR(cudaGetLastError());

    ORT_RETURN_IF_ERROR(LaunchXQAPagedSpecDecKernel(
        device_prop, stream,
        reinterpret_cast<const void*>(query),
        reinterpret_cast<const void*>(data.key_cache),
        reinterpret_cast<const void*>(data.value_cache),
        reinterpret_cast<void*>(data.output), page_table,
        batch_size, num_heads, kv_num_heads, head_size, max_pages_per_seq,
        scale, parameters.local_window_size, data.past_seqlens,
        data.max_query_len, data.cumulative_seqlens_q, data.xqa_spec_dec_mask,
        attention_sinks, xqa_k_scale, xqa_v_scale, kv_quant_type,
        std::is_same<T, BFloat16>::value,
        data.xqa_workspace, data.xqa_workspace_size));
  } else {
    ORT_RETURN_IF_ERROR(LaunchXQAPagedKernel(
        device_prop, stream,
        reinterpret_cast<const void*>(query),
        reinterpret_cast<const void*>(data.key_cache),
        reinterpret_cast<const void*>(data.value_cache),
        reinterpret_cast<void*>(data.output), page_table,
        batch_size, num_heads, kv_num_heads, head_size, max_pages_per_seq,
        scale, parameters.local_window_size, data.past_seqlens, attention_sinks,
        xqa_k_scale, xqa_v_scale, kv_quant_type, std::is_same<T, BFloat16>::value,
        data.xqa_workspace, data.xqa_workspace_size));
  }

  if (v_per_channel && data.output_gate != nullptr) {
    // V scale and the sigmoid output gate in one pass; the operator then skips its own gate epilogue.
    const int blocks = static_cast<int>((q_elements + max_threads_per_block - 1) / max_threads_per_block);
    static onnxruntime::cuda::CudaPerDeviceFlag image_flag;
    CUDA_RETURN_IF_ERROR(onnxruntime::cuda::LaunchKernelPdl(
        image_flag, PagedVScaleOutputGateKernel<T>, dim3(blocks), dim3(max_threads_per_block), 0, stream,
        data.output, data.v_scale, data.output_gate, num_heads, head_size, num_heads / kv_num_heads, q_elements,
        data.output_gate_stride > 0 ? data.output_gate_stride : num_heads * head_size));
    data.output_gate_applied = true;
  } else if (v_per_channel) {
    const int blocks = static_cast<int>((q_elements + max_threads_per_block - 1) / max_threads_per_block);
    PagedFoldChannelScaleKernel<T><<<blocks, max_threads_per_block, 0, stream>>>(
        data.output, data.output, data.v_scale, /*scale_norm*/ nullptr, num_heads, head_size,
        num_heads / kv_num_heads, q_elements);
    CUDA_RETURN_IF_ERROR(cudaGetLastError());
  }

  DUMP_TENSOR_INIT();
  DUMP_TENSOR("paged xqa decode attention output", data.output, parameters.token_count, parameters.num_heads,
              parameters.head_size);

  return Status::OK();
}

// cuDNN paged SDPA decode kernel. Opt-in on H100+ for one-token-per-sequence decode when the cache
// is unquantized and none of the fused options are requested. Runs the shared rotary / QK-Norm /
// ReshapeAndCache prologue (so cache and Q are up to date), derives per-batch KV lengths for the
// padding mask, then hands off to the cudnn-frontend graph in cudnn_flash_attention.cc.
template <typename T, typename TCACHE>
Status CudnnPagedAttention(
    const cudaDeviceProp& device_prop,
    Stream* ort_stream,
    contrib::PagedAttentionParameters& parameters,
    PagedAttentionData<T, TCACHE>& data) {
  auto stream = static_cast<cudaStream_t>(ort_stream->GetHandle());
  const int max_threads_per_block = device_prop.maxThreadsPerBlock;

  T* query = nullptr;
  // Apply rotary / QK-Norm to Q, unpack packed_qkv Q into workspace, insert K/V into the paged
  // cache. Every case cuDNN paged serves has token_count == batch_size and max_query_len == 1, so
  // the packed decode Q layout (one token per sequence) survives the prologue verbatim.
  ORT_RETURN_IF_ERROR((PrepareQueryAndCache<T, TCACHE>(stream, parameters, data,
                                                       max_threads_per_block, &query)));

  cudnnHandle_t cudnn_handle = static_cast<cudnnHandle_t>(data.cudnn_handle);
  bool cache_hit = false;
  const bool ok = onnxruntime::cudnn_sdpa::run_paged(
      /*output=*/reinterpret_cast<void*>(data.output),
      /*q=*/reinterpret_cast<void*>(query),
      /*k_cache=*/reinterpret_cast<void*>(data.key_cache),
      /*v_cache=*/reinterpret_cast<void*>(data.value_cache),
      /*block_table=*/const_cast<int*>(data.cudnn_block_table),
      /*mask_sequence_lengths_kv=*/data.cudnn_seqlens_kv,
      parameters.batch_size,
      parameters.num_heads,
      parameters.kv_num_heads,
      parameters.head_size,
      parameters.head_size,  // head_size_v == head_size in every SEPARATE-mode configuration
      parameters.num_blocks,
      parameters.block_size,
      parameters.max_num_blocks_per_seq,
      data.cudnn_scale,
      std::is_same<T, BFloat16>::value,
      cudnn_handle,
      ort_stream,
      data.cudnn_allocator,
      &cache_hit);
  if (data.cudnn_debug_info) {
    printf("Operator=PagedAttention CudnnPagedGraphCacheHit=%d\n", cache_hit ? 1 : 0);
  }
  if (!ok) {
    // The cuDNN paged graph was not available at dispatch time. PagedAttention runs a
    // try_build_paged_graph probe before selecting this backend, so a false here means either the
    // node's first Compute was under CUDA graph capture (probe deferred, cache miss disallowed) or
    // the shape signature has genuinely changed since the probe. Either way, surface a clear
    // Status rather than silently mis-executing.
    return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL,
                           "PagedAttention: cuDNN paged SDPA graph unavailable at dispatch "
                           "(build failed or attempted during CUDA graph capture). Run at least "
                           "one Compute step outside capture to warm the graph cache, or set "
                           "ORT_ENABLE_CUDNN_FLASH_ATTENTION=0 to disable this backend.");
  }

  DUMP_TENSOR_INIT();
  DUMP_TENSOR("cudnn paged sdpa output", data.output, parameters.token_count, parameters.num_heads,
              parameters.head_size);
  return Status::OK();
}

#if USE_FLASH_ATTENTION
template <typename T, typename TCACHE>
Status FlashAttention(
    const cudaDeviceProp& device_prop,
    cudaStream_t stream,
    contrib::PagedAttentionParameters& parameters,
    PagedAttentionData<T, TCACHE>& data,
    float scale) {
  // Get parameters
  const int max_threads_per_block = device_prop.maxThreadsPerBlock;
  const int batch_size = parameters.batch_size;
  const int token_count = parameters.token_count;
  const int num_heads = parameters.num_heads;
  const int kv_num_heads = parameters.kv_num_heads;
  const int head_size = parameters.head_size;
  const float softcap = parameters.softcap;
  bool is_bf16 = std::is_same<T, BFloat16>::value;
  const int local_window_size = parameters.local_window_size;
  const int max_num_blocks_per_seq = parameters.max_num_blocks_per_seq;
  const int block_size = parameters.block_size;
  // Upper bound on the number of query tokens any one sequence contributes, from paged_attention.cc.
  // mha_varlen_fwd only uses it as `params.seqlen_q` to size the grid in the query dimension; every
  // actual per-sequence length is re-read from cu_seqlens inside the kernel, and an m-block past a
  // sequence's real length exits immediately. An over-estimate therefore costs empty blocks, not
  // correctness (docs/contrib_ops/cuda/paged_attention.md section 4.7).
  const int max_query_len = data.max_query_len;

  // cumulative_seqlens_kv is populated by the caller (paged_attention.cc) before QkvToContext;
  // shared across the FA and MEA dispatch paths.
  int* cumulative_seqlens_q = const_cast<int*>(data.cumulative_seqlens_q);
  int* cumulative_seqlens_kv = data.cumulative_seqlens_kv;
  int* block_table = const_cast<int*>(data.block_table);

  T* query = nullptr;
  ORT_RETURN_IF_ERROR((PrepareQueryAndCache<T, TCACHE>(stream, parameters, data, max_threads_per_block, &query)));
  const bool k_per_channel = parameters.k_quant_type == KVQuantizationType::PER_CHANNEL;
  const bool v_per_channel = parameters.v_quant_type == KVQuantizationType::PER_CHANNEL;

  // Launch kernel
  void* q = reinterpret_cast<void*>(query);
  void* output = reinterpret_cast<void*>(data.output);
  void* softmax_lse = reinterpret_cast<void*>(data.softmax_lse);

  if constexpr (IsQuantizedCache<TCACHE>::value) {
    if constexpr ((std::is_same_v<T, BFloat16> || std::is_same_v<T, __nv_bfloat16>) && std::is_same_v<TCACHE, int8_t>) {
      if (data.gathered_key == nullptr) {
        const int group_size = num_heads / kv_num_heads;
        const int q_per_tile = 128 / group_size;
        const int num_q_tiles = std::max(1, (max_query_len + q_per_tile - 1) / q_per_tile);
        const dim3 pf_grid(num_q_tiles, kv_num_heads, batch_size);
        PagedNonCausalPrefillTcInt8H128Kernel<<<pf_grid, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(query), data.key_cache, data.value_cache, data.k_scale, data.v_scale,
            cumulative_seqlens_q, cumulative_seqlens_kv, block_table,
            reinterpret_cast<__nv_bfloat16*>(data.output),
            num_heads, kv_num_heads, block_size, max_num_blocks_per_seq, parameters.num_blocks,
            scale, softcap, local_window_size, k_per_channel, v_per_channel);
        CUDA_RETURN_IF_ERROR(cudaGetLastError());
        DUMP_TENSOR_INIT();
        DUMP_TENSOR("flash attention output", data.output, token_count, num_heads, head_size);
        return Status::OK();
      }
    }
    ORT_RETURN_IF_ERROR((LaunchGatherAndExpandPagedKVCache<T, TCACHE>(
        data.key_cache, data.value_cache, data.gathered_key, data.gathered_value,
        data.k_scale, data.v_scale, k_per_channel, v_per_channel,
        block_table, cumulative_seqlens_kv, batch_size, /*num_heads*/ kv_num_heads, kv_num_heads,
        head_size, block_size, max_num_blocks_per_seq, data.total_kv_tokens, stream, max_threads_per_block,
        data.use_int8_paged_prefill ? cumulative_seqlens_q : nullptr, local_window_size, max_query_len,
        data.use_int8_vectorized_gather, data.max_kv_len)));

    ORT_RETURN_IF_ERROR(onnxruntime::flash::mha_varlen_fwd(
        device_prop, stream, q, reinterpret_cast<void*>(data.gathered_key),
        reinterpret_cast<void*>(data.gathered_value), output, cumulative_seqlens_q, cumulative_seqlens_kv,
        /*seqused_k*/ nullptr, /*block_table*/ nullptr, softmax_lse, batch_size, num_heads, kv_num_heads, head_size,
        max_query_len, data.max_kv_len, token_count, scale, softcap, parameters.is_causal, is_bf16,
        local_window_size - 1, /*max_num_blocks_per_seq*/ 0, /*page_block_size*/ 1,
        data.flash_num_splits, data.flash_softmax_lse_accum, data.flash_out_accum,
        data.use_int8_tiled_prefill));
  } else {
    ORT_RETURN_IF_ERROR(onnxruntime::flash::mha_varlen_fwd(
        device_prop, stream, q, reinterpret_cast<void*>(data.key_cache),
        reinterpret_cast<void*>(data.value_cache), output, cumulative_seqlens_q, cumulative_seqlens_kv,
        /*seqused_k*/ nullptr, block_table, softmax_lse, batch_size, num_heads, kv_num_heads, head_size,
        max_query_len, data.max_kv_len, token_count, scale, softcap, parameters.is_causal, is_bf16,
        local_window_size - 1, max_num_blocks_per_seq, block_size,
        data.flash_num_splits, data.flash_softmax_lse_accum, data.flash_out_accum));
  }

  if (parameters.use_smooth_softmax) {
    // Sink-bearing steps remain unsplit until the split-combine LSE layout is qualified.
    ORT_RETURN_IF_ERROR(LaunchApplyHeadSink<T>(data.output, data.softmax_lse, data.head_sink, token_count,
                                               num_heads, head_size, stream, max_threads_per_block));
  }

  DUMP_TENSOR_INIT();
  DUMP_TENSOR("flash attention output", data.output, token_count, num_heads, head_size);

  return Status::OK();
}
#endif

#if USE_MEMORY_EFFICIENT_ATTENTION
// Fallback when FlashAttention is unavailable (SM<80 or ORT_DISABLE_FLASH_ATTENTION=1).
// Mirrors the FlashAttention preprocessing (rotary, unpack, ReshapeAndCache), then gathers
// the paged KV cache into a packed-varlen [total_kv_tokens, num_heads, head_size] buffer and
// dispatches to CUTLASS memory-efficient attention via its seqstart_q / seqstart_k varlen ABI.
// Caller must populate data.gathered_key / data.gathered_value / data.total_kv_tokens.
template <typename T, typename TCACHE>
Status EfficientAttention(
    const cudaDeviceProp& device_prop,
    cudaStream_t stream,
    contrib::PagedAttentionParameters& parameters,
    PagedAttentionData<T, TCACHE>& data,
    float scale) {
  const int max_threads_per_block = device_prop.maxThreadsPerBlock;
  const int batch_size = parameters.batch_size;
  [[maybe_unused]] const int token_count = parameters.token_count;
  const int num_heads = parameters.num_heads;
  const int kv_num_heads = parameters.kv_num_heads;
  const int head_size = parameters.head_size;
  const int block_size = parameters.block_size;
  const int max_num_blocks_per_seq = parameters.max_num_blocks_per_seq;
  const int local_window_size = parameters.local_window_size;
  // Upper bounds from paged_attention.cc, not exact values. total_kv_tokens only sizes the gather
  // (the gather kernel skips indices past the real end of the packed layout) and max_query_len only
  // sizes MEA's `grid_x = ceil_div(sequence_length, kQueriesPerBlock)`; in varlen mode the CUTLASS
  // kernel re-reads num_queries / num_keys from seqstart_q / seqstart_k on device, so a block past
  // a sequence's real length returns without doing any work.
  const int total_kv_tokens = data.total_kv_tokens;
  const int max_query_len = data.max_query_len;

  // cumulative_seqlens_kv is populated by the caller (paged_attention.cc) before QkvToContext;
  // shared across FA and MEA dispatch paths.
  int* cumulative_seqlens_q = const_cast<int*>(data.cumulative_seqlens_q);
  int* cumulative_seqlens_kv = data.cumulative_seqlens_kv;
  int* block_table = const_cast<int*>(data.block_table);

  T* query = nullptr;
  ORT_RETURN_IF_ERROR((PrepareQueryAndCache<T, TCACHE>(stream, parameters, data, max_threads_per_block, &query)));
  const bool k_per_channel = parameters.k_quant_type == KVQuantizationType::PER_CHANNEL;
  const bool v_per_channel = parameters.v_quant_type == KVQuantizationType::PER_CHANNEL;

  ORT_RETURN_IF_ERROR((LaunchGatherAndExpandPagedKVCache<T, TCACHE>(
      data.key_cache, data.value_cache, data.gathered_key, data.gathered_value,
      data.k_scale, data.v_scale, k_per_channel, v_per_channel,
      block_table, cumulative_seqlens_kv, batch_size, num_heads, kv_num_heads,
      head_size, block_size, max_num_blocks_per_seq, total_kv_tokens, stream, max_threads_per_block)));

  MemoryEfficientAttentionParams p;
  p.sm = device_prop.major * 10 + device_prop.minor;
  p.is_bf16 = std::is_same<T, BFloat16>::value;
  p.is_half = !p.is_bf16 && (sizeof(T) == 2);
  p.batch_size = batch_size;
  p.num_heads = num_heads;
  p.sequence_length = max_query_len;
  p.kv_sequence_length = total_kv_tokens;
  p.max_sequence_length = total_kv_tokens;
  p.qk_head_size = head_size;
  p.v_head_size = head_size;
  p.causal = parameters.is_causal;
  p.scale = scale;
  p.softcap = parameters.softcap;
  p.local_window_size = local_window_size;
  p.seqstart_q_ptr = cumulative_seqlens_q;
  p.seqstart_k_ptr = cumulative_seqlens_kv;
  p.seqlen_k_ptr = nullptr;
  p.query = query;
  p.key = data.gathered_key;
  p.value = data.gathered_value;
  p.attn_bias = nullptr;
  p.is_kv_bsnh = true;
  p.has_custom_right_padding = false;
  p.output = data.output;
  p.workspace = MemoryEfficientAttentionParams::need_workspace(head_size, sizeof(T) == sizeof(float))
                    ? data.fmha_buffer
                    : nullptr;
  p.stream = stream;
  run_memory_efficient_attention(p);

  DUMP_TENSOR_INIT();
  DUMP_TENSOR("mea paged attention output", data.output, token_count, num_heads, head_size);

  return Status::OK();
}
#endif

////////// API Functions

template <typename T>
Status PreparePagedAttentionQkvPrologueTyped(
    const cudaDeviceProp& device_prop,
    cudaStream_t stream,
    const contrib::PagedAttentionParameters& parameters,
    const T* query_in,
    const T* key_in,
    const T* value_in,
    T* workspace_buffer,
    const int32_t* past_seqlens,
    const int32_t* cumulative_seqlens_q,
    const T* cos_cache,
    const T* sin_cache,
    int rotary_cache_length,
    const T* q_norm_weight,
    const T* k_norm_weight,
    const T** query_out,
    const T** key_out,
    const T** value_out,
    int* key_stride_out,
    int* value_stride_out) {
  const int batch_size = parameters.batch_size;
  const int token_count = parameters.token_count;
  const int q_hidden_size = parameters.hidden_size;
  const int kv_hidden_size = parameters.kv_hidden_size;
  const int num_heads = parameters.num_heads;
  const int kv_num_heads = parameters.kv_num_heads;
  const int head_size = parameters.head_size;

  const T* query = query_in;
  const T* key = parameters.is_packed_qkv
                     ? (query_in + static_cast<size_t>(num_heads * head_size))
                     : key_in;
  const T* value = parameters.is_packed_qkv
                       ? (key + static_cast<size_t>(kv_num_heads * head_size))
                       : value_in;

  if (parameters.do_rotary || parameters.use_qk_norm) {
    T* q_buffer = workspace_buffer;
    T* k_buffer = workspace_buffer + static_cast<size_t>(token_count) * num_heads * head_size;
    const int packed_seq_stride = parameters.is_packed_qkv ? (num_heads + 2 * kv_num_heads) * head_size : -1;
    const int rotary_dim = parameters.do_rotary ? parameters.rotary_dim : 0;
    ORT_RETURN_IF_ERROR(LaunchQkNormRotaryKernel<T>(
        stream, q_buffer, query, const_cast<int*>(past_seqlens), const_cast<int*>(cumulative_seqlens_q),
        cos_cache, sin_cache, rotary_cache_length, q_norm_weight, parameters.qk_norm_epsilon,
        batch_size, token_count, num_heads, head_size, rotary_dim, parameters.rotary_offset,
        parameters.rotary_interleaved, packed_seq_stride, device_prop.maxThreadsPerBlock));
    ORT_RETURN_IF_ERROR(LaunchQkNormRotaryKernel<T>(
        stream, k_buffer, key, const_cast<int*>(past_seqlens), const_cast<int*>(cumulative_seqlens_q),
        cos_cache, sin_cache, rotary_cache_length, k_norm_weight, parameters.qk_norm_epsilon,
        batch_size, token_count, kv_num_heads, head_size, rotary_dim, parameters.rotary_offset,
        parameters.rotary_interleaved, packed_seq_stride, device_prop.maxThreadsPerBlock));
    query = q_buffer;
    key = k_buffer;
  } else if (parameters.is_packed_qkv) {
    T* q_buffer = workspace_buffer;
    const int packed_seq_stride = q_hidden_size + 2 * kv_hidden_size;
    ORT_RETURN_IF_ERROR(LaunchUnpackCumulative<T>(
        query, q_buffer, token_count, q_hidden_size, packed_seq_stride, stream, device_prop.maxThreadsPerBlock));
    query = q_buffer;
  }

  const bool k_is_packed = parameters.is_packed_qkv && !(parameters.do_rotary || parameters.use_qk_norm);
  *query_out = query;
  *key_out = key;
  *value_out = value;
  *key_stride_out = k_is_packed ? (q_hidden_size + 2 * kv_hidden_size) : kv_hidden_size;
  *value_stride_out = parameters.is_packed_qkv ? (q_hidden_size + 2 * kv_hidden_size) : kv_hidden_size;
  return Status::OK();
}

Status PreparePagedAttentionQkvPrologue(
    bool is_bf16,
    const cudaDeviceProp& device_prop,
    cudaStream_t stream,
    const contrib::PagedAttentionParameters& parameters,
    const void* query_in,
    const void* key_in,
    const void* value_in,
    void* workspace_buffer,
    const int32_t* past_seqlens,
    const int32_t* cumulative_seqlens_q,
    const void* cos_cache,
    const void* sin_cache,
    int rotary_cache_length,
    const void* q_norm_weight,
    const void* k_norm_weight,
    const void** query_out,
    const void** key_out,
    const void** value_out,
    int* key_stride_out,
    int* value_stride_out) {
  if (is_bf16) {
    const BFloat16 *q = nullptr, *k = nullptr, *v = nullptr;
    ORT_RETURN_IF_ERROR(PreparePagedAttentionQkvPrologueTyped<BFloat16>(
        device_prop, stream, parameters,
        static_cast<const BFloat16*>(query_in), static_cast<const BFloat16*>(key_in),
        static_cast<const BFloat16*>(value_in), static_cast<BFloat16*>(workspace_buffer),
        past_seqlens, cumulative_seqlens_q,
        static_cast<const BFloat16*>(cos_cache), static_cast<const BFloat16*>(sin_cache),
        rotary_cache_length,
        static_cast<const BFloat16*>(q_norm_weight), static_cast<const BFloat16*>(k_norm_weight),
        &q, &k, &v, key_stride_out, value_stride_out));
    *query_out = q;
    *key_out = k;
    *value_out = v;
    return Status::OK();
  }
  const half *q = nullptr, *k = nullptr, *v = nullptr;
  ORT_RETURN_IF_ERROR(PreparePagedAttentionQkvPrologueTyped<half>(
      device_prop, stream, parameters,
      static_cast<const half*>(query_in), static_cast<const half*>(key_in),
      static_cast<const half*>(value_in), static_cast<half*>(workspace_buffer),
      past_seqlens, cumulative_seqlens_q,
      static_cast<const half*>(cos_cache), static_cast<const half*>(sin_cache),
      rotary_cache_length,
      static_cast<const half*>(q_norm_weight), static_cast<const half*>(k_norm_weight),
      &q, &k, &v, key_stride_out, value_stride_out));
  *query_out = q;
  *key_out = k;
  *value_out = v;
  return Status::OK();
}

template <typename T, typename TCACHE>
Status PreparePagedAttentionQueryAndCache(
    const cudaDeviceProp& device_prop,
    Stream* ort_stream,
    contrib::PagedAttentionParameters& parameters,
    PagedAttentionData<T, TCACHE>& data,
    T** query,
    T** key,
    T** value,
    int* key_stride,
    int* value_stride) {
  return PrepareQueryAndCache<T, TCACHE>(
      static_cast<cudaStream_t>(ort_stream->GetHandle()), parameters, data,
      device_prop.maxThreadsPerBlock, query, key, value, key_stride, value_stride);
}

// The actual {s_q, s_kv} of the single sequence of a cuDNN prefill (clamped to the graph's capacities), and zeros in
// the staging rows [s_kv, round_up(s_kv, 256)) that cuDNN's 128-row key tiles read.
template <typename T>
__global__ void CudnnPrefillLengthsKernel(const int* __restrict__ cumulative_seqlens_q,
                                          const int* __restrict__ cumulative_seqlens_kv, int* __restrict__ seq_lens,
                                          T* __restrict__ key, T* __restrict__ value, const int kv_hidden_size,
                                          const int q_capacity, const int kv_capacity, const int staging_rows) {
  const int kv_length = min(max(cumulative_seqlens_kv[1] - cumulative_seqlens_kv[0], 0), min(kv_capacity, staging_rows));
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    seq_lens[0] = min(max(cumulative_seqlens_q[1] - cumulative_seqlens_q[0], 0), q_capacity);
    seq_lens[1] = kv_length;
  }
  const int tail_end = min((kv_length + 255) / 256 * 256, staging_rows);
  const int64_t first = static_cast<int64_t>(kv_length) * kv_hidden_size;
  const int64_t count = static_cast<int64_t>(tail_end - kv_length) * kv_hidden_size;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += stride) {
    key[first + i] = static_cast<T>(0.0f);
    value[first + i] = static_cast<T>(0.0f);
  }
}

// Causal prefill of one sequence on cuDNN SDPA (cudnn_sdpa::run_prefill): the quantized cache is dequantized into the
// dense staging buffers as for FlashAttention, the prologue writes Q straight into the padded query buffer, and a
// padded output is copied back. With cudnn_prefill_host_seqlens, the sequence lengths are copied to the host ahead of
// the prologue and awaited behind the gather, which keep the GPU busy meanwhile.
template <typename T, typename TCACHE>
Status CudnnPrefillAttention(const cudaDeviceProp& device_prop, Stream* ort_stream,
                             contrib::PagedAttentionParameters& parameters, PagedAttentionData<T, TCACHE>& data,
                             float scale) {
  if constexpr (!IsQuantizedCache<TCACHE>::value) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL, "PagedAttention: the cuDNN prefill expects a quantized KV cache.");
  } else {
    auto stream = static_cast<cudaStream_t>(ort_stream->GetHandle());
    const int max_threads_per_block = device_prop.maxThreadsPerBlock;
    int* host_seqlens = data.cudnn_prefill_host_seqlens;
    std::unique_ptr<std::remove_pointer_t<cudaEvent_t>, decltype(&cudaEventDestroy)> host_seqlens_ready(
        nullptr, cudaEventDestroy);
    if (host_seqlens != nullptr) {
      cudaEvent_t event = nullptr;
      CUDA_RETURN_IF_ERROR(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
      host_seqlens_ready.reset(event);
      CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(host_seqlens, data.cumulative_seqlens_q, 2 * sizeof(int),
                                           cudaMemcpyDeviceToHost, stream));
      CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(host_seqlens + 2, data.cumulative_seqlens_kv, 2 * sizeof(int),
                                           cudaMemcpyDeviceToHost, stream));
      CUDA_RETURN_IF_ERROR(cudaEventRecord(event, stream));
    }
    T* query = nullptr;
    ORT_RETURN_IF_ERROR((PrepareQueryAndCache<T, TCACHE>(stream, parameters, data, max_threads_per_block, &query)));
    const size_t rows_bytes =
        sizeof(T) * static_cast<size_t>(parameters.token_count) * parameters.num_heads * parameters.head_size;
    if (query != data.cudnn_prefill_q) {
      CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(data.cudnn_prefill_q, query, rows_bytes, cudaMemcpyDeviceToDevice, stream));
    }
    const bool k_per_channel = parameters.k_quant_type == KVQuantizationType::PER_CHANNEL;
    const bool v_per_channel = parameters.v_quant_type == KVQuantizationType::PER_CHANNEL;
    ORT_RETURN_IF_ERROR((LaunchGatherAndExpandPagedKVCache<T, TCACHE>(
        data.key_cache, data.value_cache, data.gathered_key, data.gathered_value, data.k_scale, data.v_scale,
        k_per_channel, v_per_channel, data.block_table, data.cumulative_seqlens_kv, parameters.batch_size,
        /*num_heads*/ parameters.kv_num_heads, parameters.kv_num_heads, parameters.head_size, parameters.block_size,
        parameters.max_num_blocks_per_seq, data.total_kv_tokens, stream, max_threads_per_block,
        data.use_int8_paged_prefill ? data.cumulative_seqlens_q : nullptr, parameters.local_window_size,
        data.max_query_len, data.use_int8_vectorized_gather, data.max_kv_len)));
    CudnnPrefillLengthsKernel<T><<<32, 256, 0, stream>>>(
        data.cumulative_seqlens_q, data.cumulative_seqlens_kv, data.cudnn_prefill_seq_lens, data.gathered_key,
        data.gathered_value, parameters.kv_num_heads * parameters.head_size, data.cudnn_prefill_q_capacity,
        data.cudnn_prefill_kv_capacity, data.cudnn_prefill_staging_rows);
    CUDA_RETURN_IF_ERROR(cudaGetLastError());
    int s_q = 0;
    int s_kv = 0;
    if (host_seqlens != nullptr) {
      CUDA_RETURN_IF_ERROR(cudaEventSynchronize(host_seqlens_ready.get()));
      // The clamps of CudnnPrefillLengthsKernel.
      s_q = std::clamp(host_seqlens[1] - host_seqlens[0], 0, data.cudnn_prefill_q_capacity);
      s_kv = std::clamp(host_seqlens[3] - host_seqlens[2], 0,
                        std::min(data.cudnn_prefill_kv_capacity, data.cudnn_prefill_staging_rows));
      if (s_q == 0 || s_q > s_kv) {
        // Only malformed lengths leave the query rows without a defined context.
        CUDA_RETURN_IF_ERROR(cudaMemsetAsync(data.output, 0, rows_bytes, stream));
        return Status::OK();
      }
    }
    const onnxruntime::cudnn_sdpa::PrefillParams prefill_params{
        parameters.num_heads, parameters.kv_num_heads, parameters.head_size, data.cudnn_prefill_q_capacity,
        data.cudnn_prefill_kv_capacity, scale, std::max(parameters.local_window_size, 0), std::is_same_v<T, BFloat16>,
        /*host_lengths*/ host_seqlens != nullptr};
    onnxruntime::cudnn_sdpa::run_prefill(prefill_params, data.cudnn_prefill_out, data.cudnn_prefill_q,
                                         data.gathered_key, data.gathered_value, data.cudnn_prefill_seq_lens, s_q, s_kv,
                                         static_cast<cudnnHandle_t>(data.cudnn_handle), ort_stream,
                                         data.cudnn_allocator);
    if (data.cudnn_prefill_out != data.output) {
      CUDA_RETURN_IF_ERROR(
          cudaMemcpyAsync(data.output, data.cudnn_prefill_out, rows_bytes, cudaMemcpyDeviceToDevice, stream));
    }
    DUMP_TENSOR_INIT();
    DUMP_TENSOR("cudnn prefill output", data.output, parameters.token_count, parameters.num_heads,
                parameters.head_size);
    return Status::OK();
  }
}

template <typename T, typename TCACHE>
Status BlockAttention(const cudaDeviceProp& device_prop, cudaStream_t stream,
                      contrib::PagedAttentionParameters& parameters, PagedAttentionData<T, TCACHE>& data, float scale) {
  if constexpr (std::is_same_v<T, BFloat16> && std::is_same_v<TCACHE, BFloat16>) {
    T* query = nullptr;
    ORT_RETURN_IF_ERROR((PrepareQueryAndCache<T, TCACHE>(stream, parameters, data, device_prop.maxThreadsPerBlock,
                                                         &query)));
    PagedBlockAttentionParams p;
    p.query = reinterpret_cast<const __nv_bfloat16*>(query);
    p.key_cache = reinterpret_cast<const __nv_bfloat16*>(data.key_cache);
    p.value_cache = reinterpret_cast<const __nv_bfloat16*>(data.value_cache);
    p.block_table = data.block_table;
    p.past_seqlens = data.past_seqlens;
    p.cumulative_seqlens_q = data.cumulative_seqlens_q;
    p.scale = scale;
    p.tokens = parameters.token_count;
    p.num_heads = parameters.num_heads;
    p.kv_heads = parameters.kv_num_heads;
    p.block_size = parameters.block_size;
    p.max_blocks_per_seq = parameters.max_num_blocks_per_seq;
    p.num_blocks = parameters.num_blocks;
    p.local_window = parameters.local_window_size;
    p.num_splits = data.block_attention_splits;
    p.partial_o = data.block_partial_o;
    p.partial_ml = reinterpret_cast<float2*>(data.block_partial_ml);
    p.output = reinterpret_cast<__nv_bfloat16*>(data.output);
    // The fused QK prologue (launched for rotary or QK-norm) waits for its predecessor before its dependents launch.
    p.metadata_ready = parameters.do_rotary || parameters.use_qk_norm;
    ORT_RETURN_IF_ERROR(LaunchPagedBlockAttention(p, stream));
    DUMP_TENSOR_INIT();
    DUMP_TENSOR("paged block attention output", data.output, parameters.token_count, parameters.num_heads,
                parameters.head_size);
    return Status::OK();
  } else {
    return ORT_MAKE_STATUS(ONNXRUNTIME, NOT_IMPLEMENTED, "The block attention needs a BFloat16 cache.");
  }
}

template <typename T, typename TCACHE>
Status QkvToContext(
    const cudaDeviceProp& device_prop,
    cublasHandle_t& /*cublas*/,
    Stream* ort_stream,
    contrib::PagedAttentionParameters& parameters,
    PagedAttentionData<T, TCACHE>& data) {
  auto stream = static_cast<cudaStream_t>(ort_stream->GetHandle());
  const float scale = parameters.scale == 0.0f ? 1.f / sqrt(static_cast<float>(parameters.head_size)) : parameters.scale;
  Status attention_status;

  // LATENT (MLA) has its own backend: no other kernel can serve v_head_size != head_size over a
  // single aliased cache. Validation guarantees an explicit scale here, so the default above is
  // never the one used.
  if (parameters.is_latent_kv) {
    attention_status = LatentAttention(device_prop, stream, parameters, data, scale);
  } else if (data.use_xqa_decode) {
    attention_status = PagedXqaDecodeAttention(device_prop, stream, parameters, data, scale);
  } else if (data.use_cudnn_paged) {
    attention_status = CudnnPagedAttention(device_prop, ort_stream, parameters, data);
  } else if (data.use_cudnn_prefill) {
    attention_status = CudnnPrefillAttention(device_prop, ort_stream, parameters, data, scale);
  } else if (data.use_paged_decode) {
    attention_status = PagedDecodeAttention(device_prop, stream, parameters, data, scale);
  } else if (data.block_attention_splits > 0) {
    attention_status = BlockAttention(device_prop, stream, parameters, data, scale);
#if USE_FLASH_ATTENTION
  } else if (data.use_flash_attention) {
    attention_status = FlashAttention(device_prop, stream, parameters, data, scale);
#endif
#if USE_MEMORY_EFFICIENT_ATTENTION
  } else if (data.use_memory_efficient_attention) {
    attention_status = EfficientAttention(device_prop, stream, parameters, data, scale);
#endif
  } else {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT, "No PagedAttention kernel available for the current configuration.");
  }

  ORT_RETURN_IF_ERROR(attention_status);
  if (data.sequence_validity != nullptr) {
    ORT_RETURN_IF_ERROR(LaunchMaskInvalidSequenceOutputs(
        data.output, data.sequence_validity, data.cumulative_seqlens_q,
        parameters.batch_size, parameters.v_hidden_size, stream));
  }
  if (data.tree_row_invalid != nullptr) {
    ORT_RETURN_IF_ERROR(LaunchMaskInvalidTreeRowOutputs(
        data.output, data.tree_row_invalid, data.cumulative_seqlens_q,
        parameters.batch_size, parameters.v_hidden_size, stream));
  }
  return Status::OK();
}

#define INSTANTIATE_PAGED_ATTENTION(T, TCACHE)                   \
  template struct PagedAttentionData<T, TCACHE>;                 \
  template Status PreparePagedAttentionQueryAndCache<T, TCACHE>( \
      const cudaDeviceProp& device_prop, Stream* stream,         \
      contrib::PagedAttentionParameters& parameters,             \
      PagedAttentionData<T, TCACHE>& data, T** query, T** key,   \
      T** value, int* key_stride, int* value_stride);            \
  template Status QkvToContext<T, TCACHE>(                       \
      const cudaDeviceProp& device_prop,                         \
      cublasHandle_t& cublas,                                    \
      Stream* ort_stream,                                        \
      contrib::PagedAttentionParameters& parameters,             \
      PagedAttentionData<T, TCACHE>& data);

INSTANTIATE_PAGED_ATTENTION(half, half)
INSTANTIATE_PAGED_ATTENTION(BFloat16, BFloat16)
INSTANTIATE_PAGED_ATTENTION(half, int8_t)
INSTANTIATE_PAGED_ATTENTION(BFloat16, int8_t)
#ifdef USE_INT4_KV_CACHE
INSTANTIATE_PAGED_ATTENTION(half, uint8_t)
INSTANTIATE_PAGED_ATTENTION(BFloat16, uint8_t)
#endif
#if defined(USE_FP8_KV_CACHE) && !defined(DISABLE_FLOAT8_TYPES)
INSTANTIATE_PAGED_ATTENTION(half, Float8E4M3FN)
INSTANTIATE_PAGED_ATTENTION(BFloat16, Float8E4M3FN)
#endif

#undef INSTANTIATE_PAGED_ATTENTION

namespace {

__device__ __forceinline__ float RelRoundBf16(float v) {
  return __bfloat162float(__float2bfloat16_rn(v));
}

__device__ __forceinline__ float RelWarpReduceSum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, off);
  }
  return v;
}

__device__ __forceinline__ int RelFindSeqIndex(const int32_t* __restrict__ cu_seqlens, int batch_size, int tok) {
  int lo = 0;
  int hi = batch_size;
  while (lo + 1 < hi) {
    const int mid = (lo + hi) >> 1;
    if (__ldg(cu_seqlens + mid) <= tok) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  return lo;
}

__device__ __forceinline__ uint4 RelUnpackInt8x8ScaledToBf16U4(uint2 q8, const float* sc8) {
  const int8_t b0 = static_cast<int8_t>(q8.x & 0xFFu);
  const int8_t b1 = static_cast<int8_t>((q8.x >> 8) & 0xFFu);
  const int8_t b2 = static_cast<int8_t>((q8.x >> 16) & 0xFFu);
  const int8_t b3 = static_cast<int8_t>(q8.x >> 24);
  const int8_t b4 = static_cast<int8_t>(q8.y & 0xFFu);
  const int8_t b5 = static_cast<int8_t>((q8.y >> 8) & 0xFFu);
  const int8_t b6 = static_cast<int8_t>((q8.y >> 16) & 0xFFu);
  const int8_t b7 = static_cast<int8_t>(q8.y >> 24);
  const __nv_bfloat162 p0 = __floats2bfloat162_rn(static_cast<float>(b0) * sc8[0], static_cast<float>(b1) * sc8[1]);
  const __nv_bfloat162 p1 = __floats2bfloat162_rn(static_cast<float>(b2) * sc8[2], static_cast<float>(b3) * sc8[3]);
  const __nv_bfloat162 p2 = __floats2bfloat162_rn(static_cast<float>(b4) * sc8[4], static_cast<float>(b5) * sc8[5]);
  const __nv_bfloat162 p3 = __floats2bfloat162_rn(static_cast<float>(b6) * sc8[6], static_cast<float>(b7) * sc8[7]);
  return make_uint4(*reinterpret_cast<const uint32_t*>(&p0),
                    *reinterpret_cast<const uint32_t*>(&p1),
                    *reinterpret_cast<const uint32_t*>(&p2),
                    *reinterpret_cast<const uint32_t*>(&p3));
}

__device__ __forceinline__ uint4 UnpackPagedFp16x8ToBf16(uint4 fp16_u4) {
  const half2 h0 = *reinterpret_cast<const half2*>(&fp16_u4.x);
  const half2 h1 = *reinterpret_cast<const half2*>(&fp16_u4.y);
  const half2 h2 = *reinterpret_cast<const half2*>(&fp16_u4.z);
  const half2 h3 = *reinterpret_cast<const half2*>(&fp16_u4.w);
  const __nv_bfloat162 b0 = __float22bfloat162_rn(__half22float2(h0));
  const __nv_bfloat162 b1 = __float22bfloat162_rn(__half22float2(h1));
  const __nv_bfloat162 b2 = __float22bfloat162_rn(__half22float2(h2));
  const __nv_bfloat162 b3 = __float22bfloat162_rn(__half22float2(h3));
  return make_uint4(*reinterpret_cast<const uint32_t*>(&b0),
                    *reinterpret_cast<const uint32_t*>(&b1),
                    *reinterpret_cast<const uint32_t*>(&b2),
                    *reinterpret_cast<const uint32_t*>(&b3));
}

// Parallelized per-(token, kv_head) prologue: grid = (num_tokens, 8), block = 128 (4 warps).
// Warps 0..2 process the 3 query/rel heads for KV head `hk = blockIdx.y` in parallel;
__device__ __forceinline__ bool RelSeqValid(
    const int32_t* cu_seqlens, int batch_size, int num_tokens, int q_start, int q_end, int past,
    int max_blocks_per_seq, int block_size) {
  if (__ldg(cu_seqlens) != 0 || __ldg(cu_seqlens + batch_size) != num_tokens) return false;
  if (q_start < 0 || q_start > q_end || q_end > num_tokens || past < 0) return false;
  const int64_t seqlen_k = static_cast<int64_t>(past) + static_cast<int64_t>(q_end - q_start);
  const int64_t cap = static_cast<int64_t>(max_blocks_per_seq) * static_cast<int64_t>(block_size);
  return seqlen_k <= cap && seqlen_k <= static_cast<int64_t>(INT_MAX);
}

// Warp 3 processes K/V clipping, V-RMSNorm, optional FP16/INT8 conversion, and paged KV append concurrently.
template <RelKvType kKvType, bool kPrepareOnly = false>
__global__ __launch_bounds__(128) void RelAttnPrologueKernel(
    const __nv_bfloat16* __restrict__ q_raw,
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    const __nv_bfloat16* __restrict__ r_raw,
    const float* __restrict__ q_clip_scale,
    const float* __restrict__ r_clip_scale,
    const int64_t* __restrict__ position_ids,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ past_seqlens,
    const int32_t* __restrict__ sequence_validity,
    const int32_t* __restrict__ block_table,
    __nv_bfloat16* __restrict__ q_prep,
    float* __restrict__ r_prep_f32,
    void* __restrict__ key_cache,
    void* __restrict__ value_cache,
    const float* __restrict__ k_scale,
    const float* __restrict__ v_scale,
    RelPagedAttentionParams p) {
  const int tok = static_cast<int>(blockIdx.x);
  const int hk = static_cast<int>(blockIdx.y);  // 0..7
  if (tok >= p.num_tokens || hk >= 8) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;  // 0..3
  const int lane = tid & 31;  // 0..31

  if (warp < 3) {
    const int h = hk * 3 + warp;
    const bool apply_tau = (p.log_scale_alpha > 0.0f && position_ids != nullptr);
    float tau = 1.0f;
    if (apply_tau) {
      const float pos_f = static_cast<float>(__ldg(position_ids + tok)) + 1.0f;
      const float ratio = fmaxf(1.0f, pos_f / p.log_scale_floor);
      tau = 1.0f + p.log_scale_alpha * logf(ratio);
    }

    const __nv_bfloat16* q_src = q_raw + (static_cast<int64_t>(tok) * 24 + h) * 128;
    float qv[4];
    float q_sq = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int d = lane * 4 + j;
      const float qs = q_clip_scale ? __ldg(q_clip_scale + h * 128 + d) : 1.0f;
      qv[j] = __bfloat162float(__ldg(q_src + d)) * qs;
      q_sq += qv[j] * qv[j];
    }
    const float q_fac = (p.qk_clip > 0.0f) ? fminf(1.0f, p.qk_clip / (sqrtf(RelWarpReduceSum(q_sq)) + 1e-6f)) : 1.0f;
    __nv_bfloat16* q_dst = q_prep + (static_cast<int64_t>(tok) * 24 + h) * 128;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float y = RelRoundBf16(qv[j] * q_fac);
      if (apply_tau) y = RelRoundBf16(y * tau);
      q_dst[lane * 4 + j] = __float2bfloat16_rn(y);
    }

    float rv = 0.0f;
    if (lane < 16) {
      const float rs = r_clip_scale ? __ldg(r_clip_scale + h * 16 + lane) : 1.0f;
      rv = __bfloat162float(__ldg(r_raw + (static_cast<int64_t>(tok) * 24 + h) * 16 + lane)) * rs;
    }
    const float r_fac =
        (p.rel_clip > 0.0f) ? fminf(1.0f, p.rel_clip / (sqrtf(RelWarpReduceSum(rv * rv)) + 1e-6f)) : 1.0f;
    if (lane < 16) {
      float ry = RelRoundBf16(rv * r_fac);
      if (apply_tau) ry = RelRoundBf16(ry * tau);
      r_prep_f32[(static_cast<int64_t>(tok) * 24 + h) * 16 + lane] = ry;
    }
    return;
  }

  // Warp 3: K/V clip, V-RMSNorm, optional FP16/INT8 conversion, and paged KV cache write for KV head `hk`.
  const int seq = RelFindSeqIndex(cu_seqlens, p.batch_size, tok);
  const int q_start = __ldg(cu_seqlens + seq);
  const int q_end = __ldg(cu_seqlens + seq + 1);
  const int past_seq = __ldg(past_seqlens + seq);
  const bool cu_valid =
      (sequence_validity == nullptr || __ldg(sequence_validity + seq) != 0) &&
      RelSeqValid(cu_seqlens, p.batch_size, p.num_tokens, q_start, q_end, past_seq,
                  p.max_blocks_per_seq, p.block_size);
  const bool tok_valid = cu_valid && (tok >= q_start && tok < q_end);
  const int kv_pos = tok_valid ? static_cast<int>(static_cast<int64_t>(past_seq) + (tok - q_start)) : -1;

  if (tok_valid && kv_pos >= 0) {
    const int page_idx = kv_pos / p.block_size;
    const int slot = kv_pos % p.block_size;
    if (page_idx < p.max_blocks_per_seq) {
      const int blk = __ldg(block_table + static_cast<int64_t>(seq) * p.max_blocks_per_seq + page_idx);
      if (blk >= 0 && blk < p.num_blocks) {
        const __nv_bfloat16* k_src = k_in + static_cast<int64_t>(tok) * p.kv_row_stride + hk * 128;
        const __nv_bfloat16* v_src = v_in + static_cast<int64_t>(tok) * p.kv_row_stride + hk * 128;
        float kv_v[4], vv_v[4];
        float k_sq = 0.0f, v_sq = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int d = lane * 4 + j;
          kv_v[j] = __bfloat162float(__ldg(k_src + d));
          vv_v[j] = __bfloat162float(__ldg(v_src + d));
          k_sq += kv_v[j] * kv_v[j];
          v_sq += vv_v[j] * vv_v[j];
        }
        const float k_fac =
            (p.qk_clip > 0.0f) ? fminf(1.0f, p.qk_clip / (sqrtf(RelWarpReduceSum(k_sq)) + 1e-6f)) : 1.0f;
        const float v_rstd = p.v_rms_norm ? rsqrtf(RelWarpReduceSum(v_sq) * (1.0f / 128.0f) + p.v_rms_norm_eps) : 1.0f;

        const int64_t cache_base = kPrepareOnly
                                       ? (static_cast<int64_t>(tok) * 8 + hk) * 128
                                       : ((static_cast<int64_t>(blk) * p.block_size + slot) * 8 + hk) * 128;
        if constexpr (kKvType == RelKvType::kInt8) {
          const float* ks_ptr = k_scale + hk * 128 + lane * 4;
          const float* vs_ptr = v_scale + hk * 128 + lane * 4;
          uint32_t k_pack = 0u;
          uint32_t v_pack = 0u;
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const float kv_f = RelRoundBf16(kv_v[j] * k_fac);
            const float vv_f = RelRoundBf16(vv_v[j] * v_rstd);
            const int8_t kq = QuantizeToCache<float, int8_t>(kv_f, __ldg(ks_ptr + j));
            const int8_t vq = QuantizeToCache<float, int8_t>(vv_f, __ldg(vs_ptr + j));
            k_pack |= (static_cast<uint32_t>(static_cast<uint8_t>(kq)) << (8 * j));
            v_pack |= (static_cast<uint32_t>(static_cast<uint8_t>(vq)) << (8 * j));
          }
          *reinterpret_cast<uint32_t*>(static_cast<int8_t*>(key_cache) + cache_base + lane * 4) = k_pack;
          *reinterpret_cast<uint32_t*>(static_cast<int8_t*>(value_cache) + cache_base + lane * 4) = v_pack;
        } else if constexpr (kKvType == RelKvType::kFp16) {
          // BF16 inputs can exceed the FP16 range when qk_clip / v_rms_norm are disabled. Saturate so
          // the cache never holds inf, which would turn the attention scores into NaN.
          constexpr float kFp16Max = 65504.0f;
          half2 k_h[2], v_h[2];
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            k_h[j] = __floats2half2_rn(fminf(fmaxf(kv_v[2 * j] * k_fac, -kFp16Max), kFp16Max),
                                       fminf(fmaxf(kv_v[2 * j + 1] * k_fac, -kFp16Max), kFp16Max));
            v_h[j] = __floats2half2_rn(fminf(fmaxf(vv_v[2 * j] * v_rstd, -kFp16Max), kFp16Max),
                                       fminf(fmaxf(vv_v[2 * j + 1] * v_rstd, -kFp16Max), kFp16Max));
          }
          *reinterpret_cast<uint2*>(static_cast<half*>(key_cache) + cache_base + lane * 4) =
              make_uint2(*reinterpret_cast<const uint32_t*>(&k_h[0]), *reinterpret_cast<const uint32_t*>(&k_h[1]));
          *reinterpret_cast<uint2*>(static_cast<half*>(value_cache) + cache_base + lane * 4) =
              make_uint2(*reinterpret_cast<const uint32_t*>(&v_h[0]), *reinterpret_cast<const uint32_t*>(&v_h[1]));
        } else {
          __nv_bfloat16* k_dst = static_cast<__nv_bfloat16*>(key_cache) + cache_base;
          __nv_bfloat16* v_dst = static_cast<__nv_bfloat16*>(value_cache) + cache_base;
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const int d = lane * 4 + j;
            k_dst[d] = __float2bfloat16_rn(kv_v[j] * k_fac);
            v_dst[d] = __float2bfloat16_rn(vv_v[j] * v_rstd);
          }
        }
      }
    }
  }
}

// Fused relative prologue for the dynamic-scale formats. Same grid and Q/R/K/V math as
// RelAttnPrologueKernel<kBf16, true>; additionally Hadamard-rotates Q (when K is rotated) and quantizes the
// BF16-rounded K/V rows straight into the paged cache + scale planes. Bit-exact with the unfused sequence
// prepare -> generic format append -> Q rotation, which each round through BF16 at the same points.
template <RelKvType kKvType>
__global__ __launch_bounds__(128) void RelAttnDynamicKvPrologueKernel(
    const __nv_bfloat16* __restrict__ q_raw,
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    const __nv_bfloat16* __restrict__ r_raw,
    const float* __restrict__ q_clip_scale,
    const float* __restrict__ r_clip_scale,
    const int64_t* __restrict__ position_ids,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ past_seqlens,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ seq_valid,
    __nv_bfloat16* __restrict__ q_prep,
    float* __restrict__ r_prep_f32,
    void* __restrict__ key_cache,
    void* __restrict__ value_cache,
    void* __restrict__ k_side,
    void* __restrict__ v_side,
    int32_t* __restrict__ err_flag,
    bool rotate_k,
    bool rotate_v,
    RelPagedAttentionParams p) {
  static_assert(kKvType == RelKvType::kInt8G64 || kKvType == RelKvType::kK8V4 ||
                kKvType == RelKvType::kFp8PerTokenHead || kKvType == RelKvType::kInt8PerTokenHead ||
                kKvType == RelKvType::kNvfp4G16);
  constexpr int kR = 4;  // 128 / 32
  __shared__ float s_row[5][128];
  const int tok = static_cast<int>(blockIdx.x);
  const int hk = static_cast<int>(blockIdx.y);
  if (tok >= p.num_tokens || hk >= 8) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  if (warp < 3) {
    const int h = hk * 3 + warp;
    const bool apply_tau = (p.log_scale_alpha > 0.0f && position_ids != nullptr);
    float tau = 1.0f;
    if (apply_tau) {
      const float pos_f = static_cast<float>(__ldg(position_ids + tok)) + 1.0f;
      const float ratio = fmaxf(1.0f, pos_f / p.log_scale_floor);
      tau = 1.0f + p.log_scale_alpha * logf(ratio);
    }

    const __nv_bfloat16* q_src = q_raw + (static_cast<int64_t>(tok) * 24 + h) * 128;
    float qv[4];
    float q_sq = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int d = lane * 4 + j;
      const float qs = q_clip_scale ? __ldg(q_clip_scale + h * 128 + d) : 1.0f;
      qv[j] = __bfloat162float(__ldg(q_src + d)) * qs;
      q_sq += qv[j] * qv[j];
    }
    const float q_fac = (p.qk_clip > 0.0f) ? fminf(1.0f, p.qk_clip / (sqrtf(RelWarpReduceSum(q_sq)) + 1e-6f)) : 1.0f;
    __nv_bfloat16* q_dst = q_prep + (static_cast<int64_t>(tok) * 24 + h) * 128;
    if (rotate_k) {
      float* row = s_row[warp];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float y = RelRoundBf16(qv[j] * q_fac);
        if (apply_tau) y = RelRoundBf16(y * tau);
        row[lane * 4 + j] = y;
      }
      __syncwarp();
      float rv4[kR];
#pragma unroll
      for (int r = 0; r < kR; ++r) rv4[r] = row[lane + 32 * r];
      KvNormalizedHadamardWarp<128>(rv4, lane);
#pragma unroll
      for (int r = 0; r < kR; ++r) q_dst[lane + 32 * r] = __float2bfloat16_rn(rv4[r]);
    } else {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float y = RelRoundBf16(qv[j] * q_fac);
        if (apply_tau) y = RelRoundBf16(y * tau);
        q_dst[lane * 4 + j] = __float2bfloat16_rn(y);
      }
    }

    float rv = 0.0f;
    if (lane < 16) {
      const float rs = r_clip_scale ? __ldg(r_clip_scale + h * 16 + lane) : 1.0f;
      rv = __bfloat162float(__ldg(r_raw + (static_cast<int64_t>(tok) * 24 + h) * 16 + lane)) * rs;
    }
    const float r_fac =
        (p.rel_clip > 0.0f) ? fminf(1.0f, p.rel_clip / (sqrtf(RelWarpReduceSum(rv * rv)) + 1e-6f)) : 1.0f;
    if (lane < 16) {
      float ry = RelRoundBf16(rv * r_fac);
      if (apply_tau) ry = RelRoundBf16(ry * tau);
      r_prep_f32[(static_cast<int64_t>(tok) * 24 + h) * 16 + lane] = ry;
    }
    return;
  }

  // Warp 3: K/V clip, V-RMSNorm, rotation and quantized append for KV head `hk`.
  const int seq = RelFindSeqIndex(cu_seqlens, p.batch_size, tok);
  const int q_start = __ldg(cu_seqlens + seq);
  const int q_end = __ldg(cu_seqlens + seq + 1);
  const int past_seq = __ldg(past_seqlens + seq);
  const bool cu_valid = (__ldg(cu_seqlens) == 0) && (__ldg(cu_seqlens + p.batch_size) == p.num_tokens) &&
                        (q_start >= 0) && (q_start <= q_end) && (q_end <= p.num_tokens) && (past_seq >= 0);
  const bool tok_valid = cu_valid && (tok >= q_start && tok < q_end) &&
                         (seq_valid == nullptr || __ldg(seq_valid + seq) != 0);
  if (!tok_valid) return;
  const int kv_pos = past_seq + (tok - q_start);
  const int page_idx = kv_pos / p.block_size;
  if (page_idx >= p.max_blocks_per_seq) return;
  const int blk = __ldg(block_table + static_cast<int64_t>(seq) * p.max_blocks_per_seq + page_idx);
  if (blk < 0) return;
  if (blk >= p.num_blocks) {
    // New tokens must land in device blocks; a host destination is an invariant violation.
    if (lane == 0 && err_flag != nullptr) atomicExch(err_flag, 1);
    return;
  }
  const int slot = kv_pos % p.block_size;

  const __nv_bfloat16* k_src = k_in + static_cast<int64_t>(tok) * p.kv_row_stride + hk * 128;
  const __nv_bfloat16* v_src = v_in + static_cast<int64_t>(tok) * p.kv_row_stride + hk * 128;
  float kv_v[4], vv_v[4];
  float k_sq = 0.0f, v_sq = 0.0f;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int d = lane * 4 + j;
    kv_v[j] = __bfloat162float(__ldg(k_src + d));
    vv_v[j] = __bfloat162float(__ldg(v_src + d));
    k_sq += kv_v[j] * kv_v[j];
    v_sq += vv_v[j] * vv_v[j];
  }
  const float k_fac = (p.qk_clip > 0.0f) ? fminf(1.0f, p.qk_clip / (sqrtf(RelWarpReduceSum(k_sq)) + 1e-6f)) : 1.0f;
  const float v_rstd = p.v_rms_norm ? rsqrtf(RelWarpReduceSum(v_sq) * (1.0f / 128.0f) + p.v_rms_norm_eps) : 1.0f;

  // Re-layout both rows to coordinate (lane + 32 * r), as the generic append reads the prepared BF16 rows.
  float* k_row = s_row[3];
  float* v_row = s_row[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    k_row[lane * 4 + j] = RelRoundBf16(kv_v[j] * k_fac);
    v_row[lane * 4 + j] = RelRoundBf16(vv_v[j] * v_rstd);
  }
  __syncwarp();
  float kr[kR], vr[kR];
#pragma unroll
  for (int r = 0; r < kR; ++r) {
    kr[r] = k_row[lane + 32 * r];
    vr[r] = v_row[lane + 32 * r];
  }
  __syncwarp();
  if (rotate_k) KvNormalizedHadamardWarp<128>(kr, lane);
  if (rotate_v) KvNormalizedHadamardWarp<128>(vr, lane);

  const int64_t row_index = (static_cast<int64_t>(blk) * p.block_size + slot) * 8 + hk;
  if constexpr (kKvType == RelKvType::kInt8G64) {
    KvEncodeInt8G64RowWarp<128>(kr, lane, static_cast<int8_t*>(key_cache) + row_index * 128,
                                static_cast<__half*>(k_side) + row_index * 2);
    KvEncodeInt8G64RowWarp<128>(vr, lane, static_cast<int8_t*>(value_cache) + row_index * 128,
                                static_cast<__half*>(v_side) + row_index * 2);
  } else if constexpr (kKvType == RelKvType::kInt8PerTokenHead) {
    KvEncodeInt8PerTokenHeadRowWarp<128>(kr, lane, static_cast<int8_t*>(key_cache) + row_index * 128,
                                         static_cast<float*>(k_side) + row_index);
    KvEncodeInt8PerTokenHeadRowWarp<128>(vr, lane, static_cast<int8_t*>(value_cache) + row_index * 128,
                                         static_cast<float*>(v_side) + row_index);
  } else if constexpr (kKvType == RelKvType::kNvfp4G16) {
    KvEncodeNvfp4G16RowWarp<128>(kr, lane, k_row, static_cast<uint8_t*>(key_cache) + row_index * 64,
                                 static_cast<uint8_t*>(k_side) + row_index * 8);
    KvEncodeNvfp4G16RowWarp<128>(vr, lane, v_row, static_cast<uint8_t*>(value_cache) + row_index * 64,
                                 static_cast<uint8_t*>(v_side) + row_index * 8);
  } else {
    KvEncodeFp8RowWarp<128>(kr, lane, static_cast<uint8_t*>(key_cache) + row_index * 128,
                            static_cast<__half*>(k_side) + row_index);
    if constexpr (kKvType == RelKvType::kK8V4) {
      // k_row is free again after the __syncwarp above; reuse it as the NVFP4 staging row.
      KvEncodeNvfp4G16RowWarp<128>(vr, lane, k_row, static_cast<uint8_t*>(value_cache) + row_index * 64,
                                   static_cast<uint8_t*>(v_side) + row_index * 8);
    } else {
      KvEncodeFp8RowWarp<128>(vr, lane, static_cast<uint8_t*>(value_cache) + row_index * 128,
                              static_cast<__half*>(v_side) + row_index);
    }
  }
}

// One warp per (token, head) of the [num_tokens, 24 * 128] BF16 output. Order matches the unfused path:
// zero invalid tokens -> inverse V rotation -> output gate -> NaN poison on a flagged error.
__global__ void RelDynamicKvEpilogueKernel(
    __nv_bfloat16* __restrict__ out, const __nv_bfloat16* __restrict__ gate,
    const int32_t* __restrict__ cu_seqlens, const int32_t* __restrict__ seq_valid,
    int batch_size, int num_tokens, bool rotate_v, const int32_t* __restrict__ err_flag,
    int32_t* __restrict__ host_err_flag) {
  constexpr int kR = 4;
  const int64_t unit = static_cast<int64_t>(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
  if (unit >= static_cast<int64_t>(num_tokens) * 24) return;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  __nv_bfloat16* row = out + unit * 128;

  const int32_t code = err_flag != nullptr ? *err_flag : 0;
  if (code != 0) {
    if (unit == 0 && lane == 0 && host_err_flag != nullptr) {
      *reinterpret_cast<volatile int32_t*>(host_err_flag) = code;
    }
    const __nv_bfloat16 nan_v = __float2bfloat16(NAN);
#pragma unroll
    for (int r = 0; r < kR; ++r) row[lane + 32 * r] = nan_v;
    return;
  }

  const int tok = static_cast<int>(unit / 24);
  bool valid = tok < __ldg(cu_seqlens + batch_size);
  if (valid && seq_valid != nullptr) {
    valid = __ldg(seq_valid + RelFindSeqIndex(cu_seqlens, batch_size, tok)) != 0;
  }
  if (!valid) {
#pragma unroll
    for (int r = 0; r < kR; ++r) row[lane + 32 * r] = __float2bfloat16(0.0f);
    return;
  }
  if (!rotate_v && gate == nullptr) return;

  float y[kR];
#pragma unroll
  for (int r = 0; r < kR; ++r) y[r] = __bfloat162float(row[lane + 32 * r]);
  if (rotate_v) {
    KvNormalizedHadamardWarp<128>(y, lane);
#pragma unroll
    for (int r = 0; r < kR; ++r) y[r] = RelRoundBf16(y[r]);
  }
  if (gate != nullptr) {
    const __nv_bfloat16* g = gate + unit * 128;
#pragma unroll
    for (int r = 0; r < kR; ++r) y[r] = y[r] / (1.0f + expf(-__bfloat162float(__ldg(g + lane + 32 * r))));
  }
#pragma unroll
  for (int r = 0; r < kR; ++r) row[lane + 32 * r] = __float2bfloat16_rn(y[r]);
}

__device__ __forceinline__ float ReadRelHeadSink(
    const __nv_bfloat16* __restrict__ sink_raw, bool sink_per_token, int tok, int h, float lse) {
  if (sink_raw == nullptr) return (lse == -INFINITY) ? 0.0f : 1.0f;
  if (lse == -INFINITY) return 0.0f;
  const int64_t idx = sink_per_token ? (static_cast<int64_t>(tok) * 24 + h) : static_cast<int64_t>(h);
  const float sink_v = __bfloat162float(__ldg(sink_raw + idx));
  return 1.0f / (1.0f + expf(-(lse - sink_v)));
}

constexpr bool RelUsesDynamicKvScales(RelKvType type) {
  return type == RelKvType::kK8V4 || type == RelKvType::kInt8G64 ||
         type == RelKvType::kFp8PerTokenHead || type == RelKvType::kInt8PerTokenHead ||
         type == RelKvType::kNvfp4G16;
}

__device__ __forceinline__ float2 RelDecodeFp8Pair(uint16_t bits) {
#if defined(USE_FP8_KV_CACHE) && !defined(DISABLE_FLOAT8_TYPES)
  return __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2(bits, __NV_E4M3)));
#else
  return make_float2(KvDecodeFp8E4M3(static_cast<uint8_t>(bits)),
                     KvDecodeFp8E4M3(static_cast<uint8_t>(bits >> 8)));
#endif
}

__device__ __forceinline__ float RelDecodeFp4(uint32_t nibble) {
  // Register-only lookup of twice the E2M1 magnitude, avoiding a local array.
  const uint32_t magnitude = __byte_perm(0x03020100u, 0x0c080604u, nibble & 7u) & 255u;
  const float value = static_cast<float>(magnitude) * 0.5f;
  return __uint_as_float(__float_as_uint(value) | ((nibble & 8u) << 28));
}

template <RelKvType kKvType, bool kValue>
__device__ __forceinline__ float4 RelLoadDynamicKv4(
    const void* cache, const void* scales, int64_t row, int channel) {
  static_assert(RelUsesDynamicKvScales(kKvType));
  const auto* data = static_cast<const uint8_t*>(cache);
  if constexpr (kKvType == RelKvType::kInt8G64 || kKvType == RelKvType::kInt8PerTokenHead) {
    const uint32_t bits = __ldg(reinterpret_cast<const uint32_t*>(data + row * 128 + channel));
    const float scale = kKvType == RelKvType::kInt8G64
                            ? __half2float(__ldg(static_cast<const half*>(scales) + row * 2 + channel / 64))
                            : __ldg(static_cast<const float*>(scales) + row);
    return make_float4(static_cast<float>(static_cast<int8_t>(bits & 255u)) * scale,
                       static_cast<float>(static_cast<int8_t>((bits >> 8) & 255u)) * scale,
                       static_cast<float>(static_cast<int8_t>((bits >> 16) & 255u)) * scale,
                       static_cast<float>(static_cast<int8_t>(bits >> 24)) * scale);
  } else if constexpr ((kKvType == RelKvType::kK8V4 && kValue) || kKvType == RelKvType::kNvfp4G16) {
    const uint16_t bits = __ldg(reinterpret_cast<const uint16_t*>(data + row * 64 + channel / 2));
    const float scale = RelDecodeFp8Pair(__ldg(static_cast<const uint8_t*>(scales) + row * 8 + channel / 16)).x;
    return make_float4(RelDecodeFp4(bits) * scale, RelDecodeFp4(bits >> 4) * scale,
                       RelDecodeFp4(bits >> 8) * scale, RelDecodeFp4(bits >> 12) * scale);
  } else {
    const uint32_t bits = __ldg(reinterpret_cast<const uint32_t*>(data + row * 128 + channel));
    const float scale = __half2float(__ldg(static_cast<const half*>(scales) + row));
    const float2 a = RelDecodeFp8Pair(static_cast<uint16_t>(bits));
    const float2 b = RelDecodeFp8Pair(static_cast<uint16_t>(bits >> 16));
    return make_float4(a.x * scale, a.y * scale, b.x * scale, b.y * scale);
  }
}

template <RelKvType kKvType, bool kValue>
__device__ __forceinline__ uint4 RelLoadDynamicKv8(
    const void* cache, const void* scales, int64_t element_offset) {
  const int64_t row = element_offset / 128;
  const int channel = static_cast<int>(element_offset % 128);
  float4 a, b;
  if constexpr (kKvType == RelKvType::kNvfp4G16) {
    // Eight-channel-aligned tile loads share one group16 scale.
    const uint32_t bits = __ldg(reinterpret_cast<const uint32_t*>(
        static_cast<const uint8_t*>(cache) + row * 64 + channel / 2));
    const float scale = RelDecodeFp8Pair(
                            __ldg(static_cast<const uint8_t*>(scales) + row * 8 + channel / 16))
                            .x;
    a = make_float4(RelDecodeFp4(bits) * scale, RelDecodeFp4(bits >> 4) * scale,
                    RelDecodeFp4(bits >> 8) * scale, RelDecodeFp4(bits >> 12) * scale);
    b = make_float4(RelDecodeFp4(bits >> 16) * scale, RelDecodeFp4(bits >> 20) * scale,
                    RelDecodeFp4(bits >> 24) * scale, RelDecodeFp4(bits >> 28) * scale);
  } else {
    a = RelLoadDynamicKv4<kKvType, kValue>(cache, scales, row, channel);
    b = RelLoadDynamicKv4<kKvType, kValue>(cache, scales, row, channel + 4);
  }
  const __nv_bfloat162 b0 = __floats2bfloat162_rn(a.x, a.y);
  const __nv_bfloat162 b1 = __floats2bfloat162_rn(a.z, a.w);
  const __nv_bfloat162 b2 = __floats2bfloat162_rn(b.x, b.y);
  const __nv_bfloat162 b3 = __floats2bfloat162_rn(b.z, b.w);
  return make_uint4(*reinterpret_cast<const uint32_t*>(&b0), *reinterpret_cast<const uint32_t*>(&b1),
                    *reinterpret_cast<const uint32_t*>(&b2), *reinterpret_cast<const uint32_t*>(&b3));
}

template <RelKvType kKvType>
__global__ __launch_bounds__(128) void RelDecodeSplitKvKernel(
    const __nv_bfloat16* __restrict__ q_prep,
    const float* __restrict__ r_prep_f32,
    const float* __restrict__ rel_bias,
    const void* __restrict__ key_cache,
    const void* __restrict__ value_cache,
    const float* __restrict__ k_scale,
    const float* __restrict__ v_scale,
    const __nv_bfloat16* __restrict__ gate_raw,
    const __nv_bfloat16* __restrict__ sink_raw,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ past_seqlens,
    const int32_t* __restrict__ block_table,
    RelPagedAttentionParams p,
    int num_splits,
    float* __restrict__ part_out,
    float* __restrict__ part_lse,
    __nv_bfloat16* __restrict__ attn_out) {
  const int tok = static_cast<int>(blockIdx.x);
  const int hk = static_cast<int>(blockIdx.y);
  const int split = static_cast<int>(blockIdx.z);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const int seq = RelFindSeqIndex(cu_seqlens, p.batch_size, tok);
  const int q_start = __ldg(cu_seqlens + seq);
  const int q_end = __ldg(cu_seqlens + seq + 1);
  const int past = __ldg(past_seqlens + seq);
  const bool seq_valid =
      RelSeqValid(cu_seqlens, p.batch_size, p.num_tokens, q_start, q_end, past, p.max_blocks_per_seq, p.block_size) &&
      (tok >= q_start && tok < q_end);
  if (!seq_valid) {
    if (warp < 3) {
      const int h_e = hk * 3 + warp;
      if (num_splits > 1) {
        if (lane == 0) part_lse[(static_cast<int64_t>(split) * p.num_tokens + tok) * 24 + h_e] = -INFINITY;
      } else {
        __nv_bfloat16* out_ptr = attn_out + (static_cast<int64_t>(tok) * 24 + h_e) * 128 + lane * 4;
#pragma unroll
        for (int j = 0; j < 4; ++j) out_ptr[j] = __float2bfloat16_rn(0.0f);
      }
    }
    return;
  }
  const int seqlen_k = past + (q_end - q_start);
  const int q_pos = past + (tok - q_start);

  const int k_lo = (p.local_window_size > 0) ? max(0, q_pos - (p.local_window_size - 1)) : 0;
  const int k_hi = min(seqlen_k, q_pos + 1);

  const int total_keys = max(0, k_hi - k_lo);
  const int keys_per_split = (total_keys + num_splits - 1) / num_splits;
  const int s_begin = k_lo + split * keys_per_split;
  const int s_end = min(k_hi, s_begin + keys_per_split);
  if (s_begin >= s_end && num_splits > 1) {
    if (warp < 3 && lane == 0) {
      part_lse[(static_cast<int64_t>(split) * p.num_tokens + tok) * 24 + hk * 3 + warp] = -INFINITY;
    }
    return;
  }

  float q_reg[3][4];
  float r_reg[3];
  float vs_reg[4] = {1.0f, 1.0f, 1.0f, 1.0f};
#pragma unroll
  for (int g = 0; g < 3; ++g) {
    const int h = hk * 3 + g;
    const __nv_bfloat16* q_src = q_prep + (static_cast<int64_t>(tok) * 24 + h) * 128 + lane * 4;
    const uint2 q_u2 = __ldg(reinterpret_cast<const uint2*>(q_src));
    const __nv_bfloat162 b0 = *reinterpret_cast<const __nv_bfloat162*>(&q_u2.x);
    const __nv_bfloat162 b1 = *reinterpret_cast<const __nv_bfloat162*>(&q_u2.y);
    q_reg[g][0] = __bfloat162float(b0.x) * p.scale;
    q_reg[g][1] = __bfloat162float(b0.y) * p.scale;
    q_reg[g][2] = __bfloat162float(b1.x) * p.scale;
    q_reg[g][3] = __bfloat162float(b1.y) * p.scale;
    r_reg[g] = (lane < 16) ? __ldg(r_prep_f32 + (static_cast<int64_t>(tok) * 24 + h) * 16 + lane) : 0.0f;
  }
  if constexpr (kKvType == RelKvType::kInt8) {
    const float* ks_ptr = k_scale + hk * 128 + lane * 4;
    const float* vs_ptr = v_scale + hk * 128 + lane * 4;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float ks = __ldg(ks_ptr + j);
      vs_reg[j] = __ldg(vs_ptr + j);
      q_reg[0][j] *= ks;
      q_reg[1][j] *= ks;
      q_reg[2][j] *= ks;
    }
  }

  float m_i[3] = {-INFINITY, -INFINITY, -INFINITY};
  float l_i[3] = {0.0f, 0.0f, 0.0f};
  float acc[3][4] = {};

  const int32_t* seq_bt = block_table + static_cast<int64_t>(seq) * p.max_blocks_per_seq;
  const int page_begin = s_begin / p.block_size;
  const int page_end = (s_end - 1) / p.block_size;

  for (int page_idx = page_begin; page_idx <= page_end; ++page_idx) {
    if (page_idx >= p.max_blocks_per_seq) break;
    const int blk = __ldg(seq_bt + page_idx);
    if (blk < 0 || blk >= p.num_blocks) continue;
    const int page_k0 = page_idx * p.block_size;
    const int slot_lo = max(0, s_begin - page_k0);
    const int slot_hi = min(p.block_size, s_end - page_k0);
    const int64_t blk_base = static_cast<int64_t>(blk) * p.block_size;
    // Warps own positions by k_pos % 4, so each warp accumulates the same tokens in the same order for any
    // block_size (a per-page rotation would restart at every page boundary).
    const int slot_first = slot_lo + ((warp - (page_k0 + slot_lo)) & 3);
    for (int slot = slot_first; slot < slot_hi; slot += 4) {
      const int k_pos = page_k0 + slot;
      const int64_t kv_off = ((blk_base + slot) * 8 + hk) * 128 + lane * 4;
      float kv0, kv1, kv2, kv3, vv0, vv1, vv2, vv3;
      if constexpr (kKvType == RelKvType::kInt8) {
        const uint32_t k_u32 = __ldg(reinterpret_cast<const uint32_t*>(static_cast<const int8_t*>(key_cache) + kv_off));
        const uint32_t v_u32 = __ldg(reinterpret_cast<const uint32_t*>(static_cast<const int8_t*>(value_cache) + kv_off));
        kv0 = static_cast<float>(static_cast<int8_t>(k_u32 & 0xFFu));
        kv1 = static_cast<float>(static_cast<int8_t>((k_u32 >> 8) & 0xFFu));
        kv2 = static_cast<float>(static_cast<int8_t>((k_u32 >> 16) & 0xFFu));
        kv3 = static_cast<float>(static_cast<int8_t>(k_u32 >> 24));
        vv0 = static_cast<float>(static_cast<int8_t>(v_u32 & 0xFFu)) * vs_reg[0];
        vv1 = static_cast<float>(static_cast<int8_t>((v_u32 >> 8) & 0xFFu)) * vs_reg[1];
        vv2 = static_cast<float>(static_cast<int8_t>((v_u32 >> 16) & 0xFFu)) * vs_reg[2];
        vv3 = static_cast<float>(static_cast<int8_t>(v_u32 >> 24)) * vs_reg[3];
      } else if constexpr (RelUsesDynamicKvScales(kKvType)) {
        const int64_t row = kv_off / 128;
        const float4 k = RelLoadDynamicKv4<kKvType, false>(key_cache, p.k_dynamic_scale, row, lane * 4);
        const float4 v = RelLoadDynamicKv4<kKvType, true>(value_cache, p.v_dynamic_scale, row, lane * 4);
        kv0 = k.x;
        kv1 = k.y;
        kv2 = k.z;
        kv3 = k.w;
        vv0 = v.x;
        vv1 = v.y;
        vv2 = v.z;
        vv3 = v.w;
      } else if constexpr (kKvType == RelKvType::kFp16) {
        const uint2 k_u2 = __ldg(reinterpret_cast<const uint2*>(static_cast<const half*>(key_cache) + kv_off));
        const half2 kh0 = *reinterpret_cast<const half2*>(&k_u2.x);
        const half2 kh1 = *reinterpret_cast<const half2*>(&k_u2.y);
        kv0 = __half2float(kh0.x);
        kv1 = __half2float(kh0.y);
        kv2 = __half2float(kh1.x);
        kv3 = __half2float(kh1.y);

        const uint2 v_u2 = __ldg(reinterpret_cast<const uint2*>(static_cast<const half*>(value_cache) + kv_off));
        const half2 vh0 = *reinterpret_cast<const half2*>(&v_u2.x);
        const half2 vh1 = *reinterpret_cast<const half2*>(&v_u2.y);
        vv0 = __half2float(vh0.x);
        vv1 = __half2float(vh0.y);
        vv2 = __half2float(vh1.x);
        vv3 = __half2float(vh1.y);
      } else {
        const uint2 k_u2 = __ldg(reinterpret_cast<const uint2*>(static_cast<const __nv_bfloat16*>(key_cache) + kv_off));
        const __nv_bfloat162 kb0 = *reinterpret_cast<const __nv_bfloat162*>(&k_u2.x);
        const __nv_bfloat162 kb1 = *reinterpret_cast<const __nv_bfloat162*>(&k_u2.y);
        kv0 = __bfloat162float(kb0.x);
        kv1 = __bfloat162float(kb0.y);
        kv2 = __bfloat162float(kb1.x);
        kv3 = __bfloat162float(kb1.y);

        const uint2 v_u2 = __ldg(reinterpret_cast<const uint2*>(static_cast<const __nv_bfloat16*>(value_cache) + kv_off));
        const __nv_bfloat162 vb0 = *reinterpret_cast<const __nv_bfloat162*>(&v_u2.x);
        const __nv_bfloat162 vb1 = *reinterpret_cast<const __nv_bfloat162*>(&v_u2.y);
        vv0 = __bfloat162float(vb0.x);
        vv1 = __bfloat162float(vb0.y);
        vv2 = __bfloat162float(vb1.x);
        vv3 = __bfloat162float(vb1.y);
      }

      const int dist = q_pos - k_pos;
      const float rb = (lane < 16 && dist >= 0 && dist < 1024) ? __ldg(rel_bias + lane * 1024 + dist) : 0.0f;
#pragma unroll
      for (int g = 0; g < 3; ++g) {
        float dot = q_reg[g][0] * kv0 + q_reg[g][1] * kv1 + q_reg[g][2] * kv2 + q_reg[g][3] * kv3 + r_reg[g] * rb;
        dot = RelWarpReduceSum(dot);
        const float m_new = fmaxf(m_i[g], dot);
        const float alpha = (m_i[g] == -INFINITY) ? 0.0f : __expf(m_i[g] - m_new);
        const float pw = __expf(dot - m_new);
        l_i[g] = l_i[g] * alpha + pw;
        acc[g][0] = acc[g][0] * alpha + pw * vv0;
        acc[g][1] = acc[g][1] * alpha + pw * vv1;
        acc[g][2] = acc[g][2] * alpha + pw * vv2;
        acc[g][3] = acc[g][3] * alpha + pw * vv3;
        m_i[g] = m_new;
      }
    }
  }

  __shared__ float s_m[3][4];
  __shared__ float s_l[3][4];
  __shared__ float s_o[3][4][128];

#pragma unroll
  for (int g = 0; g < 3; ++g) {
    if (lane == 0) {
      s_m[g][warp] = m_i[g];
      s_l[g][warp] = l_i[g];
    }
    s_o[g][warp][lane * 4 + 0] = acc[g][0];
    s_o[g][warp][lane * 4 + 1] = acc[g][1];
    s_o[g][warp][lane * 4 + 2] = acc[g][2];
    s_o[g][warp][lane * 4 + 3] = acc[g][3];
  }
  __syncthreads();

  if (warp < 3) {
    const int g = warp;
    const int h = hk * 3 + g;
    float m_max = -INFINITY;
#pragma unroll
    for (int w = 0; w < 4; ++w) m_max = fmaxf(m_max, s_m[g][w]);

    float l_sum = 0.0f;
    float o_merged[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (m_max > -INFINITY) {
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        if (s_l[g][w] > 0.0f) {
          const float scale_w = expf(s_m[g][w] - m_max);
          l_sum += s_l[g][w] * scale_w;
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            o_merged[j] += s_o[g][w][lane * 4 + j] * scale_w;
          }
        }
      }
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    const float lse = (l_sum > 0.0f) ? (m_max + logf(l_sum)) : -INFINITY;

    if (num_splits == 1) {
      const float sink_sig = ReadRelHeadSink(sink_raw, p.sink_per_token, tok, h, lse);
      const __nv_bfloat16* gate_ptr =
          gate_raw ? (gate_raw + (static_cast<int64_t>(tok) * 24 + h) * 128 + lane * 4) : nullptr;
      __nv_bfloat16* out_ptr = attn_out + (static_cast<int64_t>(tok) * 24 + h) * 128 + lane * 4;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float g_sig = gate_ptr ? (1.0f / (1.0f + expf(-__bfloat162float(__ldg(gate_ptr + j))))) : 1.0f;
        out_ptr[j] = __float2bfloat16_rn((o_merged[j] * inv_l) * sink_sig * g_sig);
      }
    } else {
      const int64_t part_idx = (static_cast<int64_t>(split) * p.num_tokens + tok) * 24 + h;
      if (lane == 0) part_lse[part_idx] = lse;
      float* po = part_out + part_idx * 128 + lane * 4;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        po[j] = o_merged[j] * inv_l;
      }
    }
  }
}

__device__ __forceinline__ bool RelKeyPageMapped(
    const int32_t* __restrict__ block_table,
    int seq,
    int k_pos,
    int block_size,
    int max_blocks_per_seq,
    int num_blocks) {
  const int blk_idx = k_pos / block_size;
  if (blk_idx < 0 || blk_idx >= max_blocks_per_seq) return false;
  const int phys = __ldg(block_table + static_cast<int64_t>(seq) * max_blocks_per_seq + blk_idx);
  return phys >= 0 && phys < num_blocks;
}

template <RelKvType kKvType>
__global__ __launch_bounds__(128) void RelVerifyTcSplitKvKernel(
    const __nv_bfloat16* __restrict__ q_prep,
    const float* __restrict__ r_prep_f32,
    const float* __restrict__ rel_bias,
    const void* __restrict__ key_cache,
    const void* __restrict__ value_cache,
    const float* __restrict__ k_scale,
    const float* __restrict__ v_scale,
    const __nv_bfloat16* __restrict__ gate_raw,
    const __nv_bfloat16* __restrict__ sink_raw,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ past_seqlens,
    const int32_t* __restrict__ block_table,
    RelPagedAttentionParams p,
    int num_splits,
    float* __restrict__ part_out,
    float* __restrict__ part_lse,
    __nv_bfloat16* __restrict__ attn_out) {
  constexpr bool kInt8Kv = (kKvType == RelKvType::kInt8);
  constexpr bool kFp16Kv = (kKvType == RelKvType::kFp16);
  constexpr int kBlockN = 32;
  constexpr int kStride = 136;

  const int seq = static_cast<int>(blockIdx.x);
  const int hk = static_cast<int>(blockIdx.y);
  const int split = static_cast<int>(blockIdx.z);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;

  const int q_start = __ldg(cu_seqlens + seq);
  const int q_end = __ldg(cu_seqlens + seq + 1);
  const int past = __ldg(past_seqlens + seq);
  const bool seq_valid =
      RelSeqValid(cu_seqlens, p.batch_size, p.num_tokens, q_start, q_end, past, p.max_blocks_per_seq, p.block_size);
  const int q_len = seq_valid ? min(16, max(0, q_end - q_start)) : 0;
  if (q_len <= 0) return;
  const int seqlen_k = past + (q_end - q_start);
  const int k_lo = (p.local_window_size > 0) ? max(0, past - (p.local_window_size - 1)) : 0;
  const int k_hi = min(seqlen_k, past + q_len);

  const int total_blks32 = (max(0, k_hi - k_lo) + 31) >> 5;
  const int blks_per_split = (total_blks32 + num_splits - 1) / num_splits;
  const int n_begin = k_lo + split * blks_per_split * kBlockN;
  const int n_end = min(k_hi, n_begin + blks_per_split * kBlockN);
  if (n_begin >= n_end && num_splits > 1) {
    if (warp < 3 && t == 0) {
      const int h_e = hk * 3 + warp;
      if (g < q_len) part_lse[(static_cast<int64_t>(split) * p.num_tokens + q_start + g) * 24 + h_e] = -INFINITY;
      if (g + 8 < q_len) part_lse[(static_cast<int64_t>(split) * p.num_tokens + q_start + g + 8) * 24 + h_e] = -INFINITY;
    }
    return;
  }

  constexpr int kVerifyKvStages = kInt8Kv ? 1 : 2;
  constexpr int kVerifyI8Bytes = kInt8Kv ? (kBlockN * 128) : 16;
  __shared__ __align__(16) __nv_bfloat16 s_k[kVerifyKvStages][kBlockN * kStride];
  __shared__ __align__(16) __nv_bfloat16 s_v[kVerifyKvStages][kBlockN * kStride];
  __shared__ __align__(16) int8_t s_k_i8[2][kVerifyI8Bytes];
  __shared__ __align__(16) int8_t s_v_i8[2][kVerifyI8Bytes];
  __shared__ float s_r[3][16][16];

  for (int idx = tid; idx < 3 * 16 * 16; idx += 128) {
    const int gh = idx >> 8;
    const int qi = (idx >> 4) & 15;
    const int m = idx & 15;
    s_r[gh][qi][m] = (qi < q_len)
                         ? __ldg(r_prep_f32 + (static_cast<int64_t>(q_start + qi) * 24 + hk * 3 + gh) * 16 + m)
                         : 0.0f;
  }

  const int h = hk * 3 + warp;
  const int row0_qi = g;
  const int row1_qi = g + 8;
  const bool row0_valid = (warp < 3) && (row0_qi < q_len);
  const bool row1_valid = (warp < 3) && (row1_qi < q_len);
  const int row0_tok = q_start + (row0_valid ? row0_qi : 0);
  const int row1_tok = q_start + (row1_valid ? row1_qi : 0);
  const int row0_pos = past + row0_qi;
  const int row1_pos = past + row1_qi;

  uint32_t q_frag[8][4] = {};
  float q_scale0 = 1.0f;
  float q_scale1 = 1.0f;
  if (warp < 3) {
    const __nv_bfloat16* q_ptr0 = q_prep + (static_cast<int64_t>(row0_tok) * 24 + h) * 128;
    const __nv_bfloat16* q_ptr1 = q_prep + (static_cast<int64_t>(row1_tok) * 24 + h) * 128;
    float q_inv0 = 1.0f;
    float q_inv1 = 1.0f;
    if constexpr (kFp16Kv) {
      if (!(p.qk_clip > 0.0f && p.qk_clip <= 32768.0f && p.log_scale_alpha <= 0.0f)) {
        q_scale0 = ComputeRelRowFp16Scale(q_ptr0, t, row0_valid);
        q_scale1 = ComputeRelRowFp16Scale(q_ptr1, t, row1_valid);
        q_inv0 = 1.0f / q_scale0;
        q_inv1 = 1.0f / q_scale1;
      }
    }
#pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
      const int k_col = kt * 16 + 2 * t;
      if constexpr (kInt8Kv) {
        const float ks0 = __ldg(k_scale + hk * 128 + k_col);
        const float ks1 = __ldg(k_scale + hk * 128 + k_col + 1);
        const float ks2 = __ldg(k_scale + hk * 128 + k_col + 8);
        const float ks3 = __ldg(k_scale + hk * 128 + k_col + 9);
        q_frag[kt][0] = row0_valid ? PackPagedBf16PairScaled(q_ptr0 + k_col, ks0, ks1) : 0u;
        q_frag[kt][1] = row1_valid ? PackPagedBf16PairScaled(q_ptr1 + k_col, ks0, ks1) : 0u;
        q_frag[kt][2] = row0_valid ? PackPagedBf16PairScaled(q_ptr0 + k_col + 8, ks2, ks3) : 0u;
        q_frag[kt][3] = row1_valid ? PackPagedBf16PairScaled(q_ptr1 + k_col + 8, ks2, ks3) : 0u;
      } else if constexpr (kFp16Kv) {
        q_frag[kt][0] = row0_valid ? PackPagedBf16PairToFp16Scaled(q_ptr0 + k_col, q_inv0) : 0u;
        q_frag[kt][1] = row1_valid ? PackPagedBf16PairToFp16Scaled(q_ptr1 + k_col, q_inv1) : 0u;
        q_frag[kt][2] = row0_valid ? PackPagedBf16PairToFp16Scaled(q_ptr0 + k_col + 8, q_inv0) : 0u;
        q_frag[kt][3] = row1_valid ? PackPagedBf16PairToFp16Scaled(q_ptr1 + k_col + 8, q_inv1) : 0u;
      } else {
        q_frag[kt][0] = row0_valid ? PackPagedBf16Pair(q_ptr0 + k_col) : 0u;
        q_frag[kt][1] = row1_valid ? PackPagedBf16Pair(q_ptr1 + k_col) : 0u;
        q_frag[kt][2] = row0_valid ? PackPagedBf16Pair(q_ptr0 + k_col + 8) : 0u;
        q_frag[kt][3] = row1_valid ? PackPagedBf16Pair(q_ptr1 + k_col + 8) : 0u;
      }
    }
  }
  __syncthreads();

  float m0 = -INFINITY, m1 = -INFINITY;
  float l0 = 0.0f, l1 = 0.0f;
  float o_acc[16][4] = {};

  const int32_t* seq_bt = block_table + static_cast<int64_t>(seq) * p.max_blocks_per_seq;
  const int max_q_pos = past + q_len - 1;
  constexpr float kLog2E = 1.4426950408889634f;
  constexpr float kLn2 = 0.6931471805599453f;
  const float scale_log2_0 = p.scale * kLog2E * q_scale0;
  const float scale_log2_1 = p.scale * kLog2E * q_scale1;
  const bool aligned_page_tiles = (p.block_size >= 32) && ((p.block_size & 31) == 0);
  const bool kv_ptr_aligned16 =
      ((reinterpret_cast<uintptr_t>(key_cache) & 15u) == 0) &&
      ((reinterpret_cast<uintptr_t>(value_cache) & 15u) == 0);
  // Dynamic formats dequantize through RelLoadDynamicKv8, so they stay on the synchronous loader; the cp.async
  // pipe stages raw int8 / 16-bit rows.
  const bool use_cp_async_pipe = !RelUsesDynamicKvScales(kKvType) && aligned_page_tiles && kv_ptr_aligned16 &&
                                 ((n_begin & 31) == 0);

  auto issue_v_tile_async = [&](int tile_n0, int stg) {
    const int page_idx = tile_n0 / p.block_size;
    const int slot_base = tile_n0 - page_idx * p.block_size;
    const int blk = (page_idx < p.max_blocks_per_seq) ? __ldg(seq_bt + page_idx) : -1;
    const bool page_ok = (blk >= 0 && blk < p.num_blocks);
    const int64_t page_base =
        page_ok ? ((static_cast<int64_t>(blk) * p.block_size + slot_base) * 8 + hk) * 128 : 0;
    if constexpr (kInt8Kv) {
      const int8_t* k_ptr = static_cast<const int8_t*>(key_cache) + page_base;
      const int8_t* v_ptr = static_cast<const int8_t*>(value_cache) + page_base;
#pragma unroll
      for (int it = 0; it < 4; ++it) {
        const int idx = tid + it * 128;
        const bool is_v = (idx >= 256);
        const int local_idx = idx & 255;
        const int kn = local_idx >> 3;
        const int col16 = (local_idx & 7) << 4;
        const bool valid = page_ok && (tile_n0 + kn < n_end);
        const int64_t g_off = static_cast<int64_t>(kn) * (8 * 128) + col16;
        if (!is_v) {
          CpAsyncCa16(s_k_i8[stg] + kn * 128 + col16, k_ptr + g_off, valid);
        } else {
          CpAsyncCa16(s_v_i8[stg] + kn * 128 + col16, v_ptr + g_off, valid);
        }
      }
    } else {
      const uint8_t* k_ptr = static_cast<const uint8_t*>(key_cache) + page_base * 2;
      const uint8_t* v_ptr = static_cast<const uint8_t*>(value_cache) + page_base * 2;
#pragma unroll
      for (int it = 0; it < 8; ++it) {
        const int idx = tid + it * 128;
        const bool is_v = (idx >= 512);
        const int local_idx = idx & 511;
        const int kn = local_idx >> 4;
        const int col8 = (local_idx & 15) << 3;
        const bool valid = page_ok && (tile_n0 + kn < n_end);
        const int64_t g_bytes = (static_cast<int64_t>(kn) * (8 * 128) + col8) * 2;
        if (!is_v) {
          CpAsyncCg16(s_k[stg] + kn * kStride + col8, k_ptr + g_bytes, valid);
        } else {
          CpAsyncCg16(s_v[stg] + kn * kStride + col8, v_ptr + g_bytes, valid);
        }
      }
    }
    CpAsyncCommitGroup();
  };

  if (use_cp_async_pipe && n_begin < n_end) {
    issue_v_tile_async(n_begin, 0);
  }

  int v_stage = 0;
  for (int n0 = n_begin; n0 < n_end; n0 += kBlockN, v_stage ^= 1) {
    const __nv_bfloat16* cur_sk = s_k[kInt8Kv ? 0 : v_stage];
    const __nv_bfloat16* cur_sv = s_v[kInt8Kv ? 0 : v_stage];
    if (use_cp_async_pipe) {
      if (n0 + kBlockN < n_end) {
        issue_v_tile_async(n0 + kBlockN, v_stage ^ 1);
        CpAsyncWaitGroup<1>();
      } else {
        CpAsyncWaitGroup<0>();
      }
      __syncthreads();
      if constexpr (kInt8Kv) {
#pragma unroll
        for (int it = 0; it < 4; ++it) {
          const int u4_idx = tid + it * 128;
          const int kn = u4_idx >> 4;
          const int col8 = (u4_idx & 15) << 3;
          const uint2 k_q8 = *reinterpret_cast<const uint2*>(s_k_i8[v_stage] + kn * 128 + col8);
          const uint2 v_q8 = *reinterpret_cast<const uint2*>(s_v_i8[v_stage] + kn * 128 + col8);
          *reinterpret_cast<uint4*>(s_k[0] + kn * kStride + col8) = UnpackPagedInt8x8RawBf16(k_q8);
          *reinterpret_cast<uint4*>(s_v[0] + kn * kStride + col8) = UnpackPagedInt8x8RawBf16(v_q8);
        }
        __syncthreads();
      }
    }
    if (!use_cp_async_pipe) {
      cur_sk = s_k[0];
      cur_sv = s_v[0];
      if (aligned_page_tiles && (n0 & 31) == 0) {
        const int page_idx = n0 / p.block_size;
        const int slot_base = n0 - page_idx * p.block_size;
        const int blk = (page_idx < p.max_blocks_per_seq) ? __ldg(seq_bt + page_idx) : -1;
        const bool page_ok = (blk >= 0 && blk < p.num_blocks);
        const int64_t page_base =
            page_ok ? ((static_cast<int64_t>(blk) * p.block_size + slot_base) * 8 + hk) * 128 : 0;
#pragma unroll
        for (int it = 0; it < 4; ++it) {
          const int u4_idx = tid + it * 128;
          const int kn = u4_idx >> 4;
          const int col8 = (u4_idx & 15) << 3;
          uint4 kv_u4 = make_uint4(0u, 0u, 0u, 0u);
          uint4 vv_u4 = make_uint4(0u, 0u, 0u, 0u);
          if (page_ok && (n0 + kn < n_end)) {
            const int64_t base = page_base + static_cast<int64_t>(kn) * (8 * 128) + col8;
            if constexpr (kInt8Kv) {
              const uint2 k_q8 = __ldg(reinterpret_cast<const uint2*>(static_cast<const int8_t*>(key_cache) + base));
              const uint2 v_q8 = __ldg(reinterpret_cast<const uint2*>(static_cast<const int8_t*>(value_cache) + base));
              kv_u4 = UnpackPagedInt8x8RawBf16(k_q8);
              vv_u4 = UnpackPagedInt8x8RawBf16(v_q8);
            } else if constexpr (RelUsesDynamicKvScales(kKvType)) {
              kv_u4 = RelLoadDynamicKv8<kKvType, false>(key_cache, p.k_dynamic_scale, base);
              vv_u4 = RelLoadDynamicKv8<kKvType, true>(value_cache, p.v_dynamic_scale, base);
            } else if constexpr (kFp16Kv) {
              kv_u4 = __ldg(reinterpret_cast<const uint4*>(static_cast<const half*>(key_cache) + base));
              vv_u4 = __ldg(reinterpret_cast<const uint4*>(static_cast<const half*>(value_cache) + base));
            } else {
              kv_u4 = __ldg(reinterpret_cast<const uint4*>(static_cast<const __nv_bfloat16*>(key_cache) + base));
              vv_u4 = __ldg(reinterpret_cast<const uint4*>(static_cast<const __nv_bfloat16*>(value_cache) + base));
            }
          }
          *reinterpret_cast<uint4*>(s_k[0] + kn * kStride + col8) = kv_u4;
          *reinterpret_cast<uint4*>(s_v[0] + kn * kStride + col8) = vv_u4;
        }
      } else {
#pragma unroll
        for (int it = 0; it < 4; ++it) {
          const int u4_idx = tid + it * 128;
          const int kn = u4_idx >> 4;
          const int col8 = (u4_idx & 15) << 3;
          const int k_pos = n0 + kn;
          uint4 kv_u4 = make_uint4(0u, 0u, 0u, 0u);
          uint4 vv_u4 = make_uint4(0u, 0u, 0u, 0u);
          if (k_pos < n_end) {
            const int page_idx = k_pos / p.block_size;
            const int slot = k_pos % p.block_size;
            if (page_idx < p.max_blocks_per_seq) {
              const int blk = __ldg(seq_bt + page_idx);
              if (blk >= 0 && blk < p.num_blocks) {
                const int64_t base = ((static_cast<int64_t>(blk) * p.block_size + slot) * 8 + hk) * 128 + col8;
                if constexpr (kInt8Kv) {
                  const uint2 k_q8 = __ldg(reinterpret_cast<const uint2*>(static_cast<const int8_t*>(key_cache) + base));
                  const uint2 v_q8 = __ldg(reinterpret_cast<const uint2*>(static_cast<const int8_t*>(value_cache) + base));
                  kv_u4 = UnpackPagedInt8x8RawBf16(k_q8);
                  vv_u4 = UnpackPagedInt8x8RawBf16(v_q8);
                } else if constexpr (RelUsesDynamicKvScales(kKvType)) {
                  kv_u4 = RelLoadDynamicKv8<kKvType, false>(key_cache, p.k_dynamic_scale, base);
                  vv_u4 = RelLoadDynamicKv8<kKvType, true>(value_cache, p.v_dynamic_scale, base);
                } else if constexpr (kFp16Kv) {
                  kv_u4 = __ldg(reinterpret_cast<const uint4*>(static_cast<const half*>(key_cache) + base));
                  vv_u4 = __ldg(reinterpret_cast<const uint4*>(static_cast<const half*>(value_cache) + base));
                } else {
                  kv_u4 = __ldg(reinterpret_cast<const uint4*>(static_cast<const __nv_bfloat16*>(key_cache) + base));
                  vv_u4 = __ldg(reinterpret_cast<const uint4*>(static_cast<const __nv_bfloat16*>(value_cache) + base));
                }
              }
            }
          }
          *reinterpret_cast<uint4*>(s_k[0] + kn * kStride + col8) = kv_u4;
          *reinterpret_cast<uint4*>(s_v[0] + kn * kStride + col8) = vv_u4;
        }
      }
      __syncthreads();
    }

    if (warp < 3) {
      float s_frag[4][4] = {};
#pragma unroll
      for (int kt = 0; kt < 8; ++kt) {
#pragma unroll
        for (int nt_pair = 0; nt_pair < 2; ++nt_pair) {
          const int nt_lane = nt_pair * 2 + (lane >> 4);
          const int col_off = ((lane >> 3) & 1) * 8;
          uint32_t kb0, kb1, kb2, kb3;
          LdMatrixPagedX4Bf16(kb0, kb1, kb2, kb3,
                              cur_sk + (nt_lane * 8 + (lane & 7)) * kStride + kt * 16 + col_off);
          if constexpr (kFp16Kv) {
            MmaPagedTcFp16(s_frag[nt_pair * 2 + 0], q_frag[kt][0], q_frag[kt][1], q_frag[kt][2], q_frag[kt][3], kb0, kb1);
            MmaPagedTcFp16(s_frag[nt_pair * 2 + 1], q_frag[kt][0], q_frag[kt][1], q_frag[kt][2], q_frag[kt][3], kb2, kb3);
          } else {
            MmaPagedTcBf16(s_frag[nt_pair * 2 + 0], q_frag[kt][0], q_frag[kt][1], q_frag[kt][2], q_frag[kt][3], kb0, kb1);
            MmaPagedTcBf16(s_frag[nt_pair * 2 + 1], q_frag[kt][0], q_frag[kt][1], q_frag[kt][2], q_frag[kt][3], kb2, kb3);
          }
        }
      }

      float row0_tile_max = -INFINITY;
      float row1_tile_max = -INFINITY;
      const bool tile_all_mapped =
          RelKeyPageMapped(block_table, seq, n0, p.block_size, p.max_blocks_per_seq, p.num_blocks) &&
          RelKeyPageMapped(block_table, seq, n0 + 16, p.block_size, p.max_blocks_per_seq, p.num_blocks) &&
          RelKeyPageMapped(block_table, seq, n0 + 31, p.block_size, p.max_blocks_per_seq, p.num_blocks);
      const bool fast_far_tile = tile_all_mapped && (past - (n0 + 31) >= 1024) && (n0 + 32 <= n_end) &&
                                 (p.local_window_size <= 0 || (max_q_pos - n0) < p.local_window_size);
      if (fast_far_tile) {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          row0_tile_max = fmaxf(row0_tile_max, fmaxf(s_frag[nt][0], s_frag[nt][1]));
          row1_tile_max = fmaxf(row1_tile_max, fmaxf(s_frag[nt][2], s_frag[nt][3]));
        }
        row0_tile_max = row0_valid ? (row0_tile_max * scale_log2_0) : -INFINITY;
        row1_tile_max = row1_valid ? (row1_tile_max * scale_log2_1) : -INFINITY;
      } else {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
          for (int c = 0; c < 2; ++c) {
            const int k_pos = n0 + nt * 8 + 2 * t + c;
            const bool k_mapped =
                tile_all_mapped ||
                RelKeyPageMapped(block_table, seq, k_pos, p.block_size, p.max_blocks_per_seq, p.num_blocks);
            const int dist0 = row0_pos - k_pos;
            const int dist1 = row1_pos - k_pos;
            const bool vis0 = k_mapped && row0_valid && (k_pos < n_end) && (dist0 >= 0) &&
                              (p.local_window_size <= 0 || dist0 < p.local_window_size);
            const bool vis1 = k_mapped && row1_valid && (k_pos < n_end) && (dist1 >= 0) &&
                              (p.local_window_size <= 0 || dist1 < p.local_window_size);
            float v0 = -INFINITY;
            if (vis0) {
              float rb0 = 0.0f;
              if (dist0 < 1024) {
#pragma unroll
                for (int m = 0; m < 16; ++m) rb0 += s_r[warp][row0_qi][m] * __ldg(rel_bias + m * 1024 + dist0);
              }
              v0 = fmaf(s_frag[nt][c], scale_log2_0, rb0 * kLog2E);
            }
            float v1 = -INFINITY;
            if (vis1) {
              float rb1 = 0.0f;
              if (dist1 < 1024) {
#pragma unroll
                for (int m = 0; m < 16; ++m) rb1 += s_r[warp][row1_qi][m] * __ldg(rel_bias + m * 1024 + dist1);
              }
              v1 = fmaf(s_frag[nt][2 + c], scale_log2_1, rb1 * kLog2E);
            }
            s_frag[nt][c] = v0;
            s_frag[nt][2 + c] = v1;
            row0_tile_max = fmaxf(row0_tile_max, v0);
            row1_tile_max = fmaxf(row1_tile_max, v1);
          }
        }
      }

#pragma unroll
      for (int off = 2; off > 0; off >>= 1) {
        row0_tile_max = fmaxf(row0_tile_max, __shfl_xor_sync(0xffffffffu, row0_tile_max, off));
        row1_tile_max = fmaxf(row1_tile_max, __shfl_xor_sync(0xffffffffu, row1_tile_max, off));
      }

      const float m0_new = fmaxf(m0, row0_tile_max);
      const float m1_new = fmaxf(m1, row1_tile_max);
      const float alpha0 = (m0 == -INFINITY) ? 0.0f : ((m0_new == m0) ? 1.0f : FastExp2Ftz(m0 - m0_new));
      const float alpha1 = (m1 == -INFINITY) ? 0.0f : ((m1_new == m1) ? 1.0f : FastExp2Ftz(m1 - m1_new));
      const float m0_safe = (m0_new == -INFINITY) ? 0.0f : m0_new;
      const float m1_safe = (m1_new == -INFINITY) ? 0.0f : m1_new;

      if (alpha0 != 1.0f) {
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
          o_acc[dt][0] *= alpha0;
          o_acc[dt][1] *= alpha0;
        }
      }
      if (alpha1 != 1.0f) {
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
          o_acc[dt][2] *= alpha1;
          o_acc[dt][3] *= alpha1;
        }
      }

      float p_sum0 = 0.0f, p_sum1 = 0.0f;
      uint32_t p_frag[2][4];
      if (fast_far_tile) {
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
          const int nt_lo = ks * 2 + 0;
          const int nt_hi = ks * 2 + 1;
          const float p00 = row0_valid ? FastExp2Ftz(fmaf(s_frag[nt_lo][0], scale_log2_0, -m0_safe)) : 0.0f;
          const float p01 = row0_valid ? FastExp2Ftz(fmaf(s_frag[nt_lo][1], scale_log2_0, -m0_safe)) : 0.0f;
          const float p10 = row1_valid ? FastExp2Ftz(fmaf(s_frag[nt_lo][2], scale_log2_1, -m1_safe)) : 0.0f;
          const float p11 = row1_valid ? FastExp2Ftz(fmaf(s_frag[nt_lo][3], scale_log2_1, -m1_safe)) : 0.0f;
          const float q00 = row0_valid ? FastExp2Ftz(fmaf(s_frag[nt_hi][0], scale_log2_0, -m0_safe)) : 0.0f;
          const float q01 = row0_valid ? FastExp2Ftz(fmaf(s_frag[nt_hi][1], scale_log2_0, -m0_safe)) : 0.0f;
          const float q10 = row1_valid ? FastExp2Ftz(fmaf(s_frag[nt_hi][2], scale_log2_1, -m1_safe)) : 0.0f;
          const float q11 = row1_valid ? FastExp2Ftz(fmaf(s_frag[nt_hi][3], scale_log2_1, -m1_safe)) : 0.0f;
          p_sum0 += p00 + p01 + q00 + q01;
          p_sum1 += p10 + p11 + q10 + q11;
          if constexpr (kFp16Kv) {
            const __half2 h_a0 = __floats2half2_rn(p00, p01);
            const __half2 h_a1 = __floats2half2_rn(p10, p11);
            const __half2 h_a2 = __floats2half2_rn(q00, q01);
            const __half2 h_a3 = __floats2half2_rn(q10, q11);
            p_frag[ks][0] = *reinterpret_cast<const uint32_t*>(&h_a0);
            p_frag[ks][1] = *reinterpret_cast<const uint32_t*>(&h_a1);
            p_frag[ks][2] = *reinterpret_cast<const uint32_t*>(&h_a2);
            p_frag[ks][3] = *reinterpret_cast<const uint32_t*>(&h_a3);
          } else {
            const __nv_bfloat162 bf_a0 = __floats2bfloat162_rn(p00, p01);
            const __nv_bfloat162 bf_a1 = __floats2bfloat162_rn(p10, p11);
            const __nv_bfloat162 bf_a2 = __floats2bfloat162_rn(q00, q01);
            const __nv_bfloat162 bf_a3 = __floats2bfloat162_rn(q10, q11);
            p_frag[ks][0] = *reinterpret_cast<const uint32_t*>(&bf_a0);
            p_frag[ks][1] = *reinterpret_cast<const uint32_t*>(&bf_a1);
            p_frag[ks][2] = *reinterpret_cast<const uint32_t*>(&bf_a2);
            p_frag[ks][3] = *reinterpret_cast<const uint32_t*>(&bf_a3);
          }
        }
      } else {
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
          const int nt_lo = ks * 2 + 0;
          const int nt_hi = ks * 2 + 1;
          const float p00 = FastExp2Ftz(s_frag[nt_lo][0] - m0_safe);
          const float p01 = FastExp2Ftz(s_frag[nt_lo][1] - m0_safe);
          const float p10 = FastExp2Ftz(s_frag[nt_lo][2] - m1_safe);
          const float p11 = FastExp2Ftz(s_frag[nt_lo][3] - m1_safe);
          const float q00 = FastExp2Ftz(s_frag[nt_hi][0] - m0_safe);
          const float q01 = FastExp2Ftz(s_frag[nt_hi][1] - m0_safe);
          const float q10 = FastExp2Ftz(s_frag[nt_hi][2] - m1_safe);
          const float q11 = FastExp2Ftz(s_frag[nt_hi][3] - m1_safe);
          p_sum0 += p00 + p01 + q00 + q01;
          p_sum1 += p10 + p11 + q10 + q11;
          if constexpr (kFp16Kv) {
            const __half2 h_a0 = __floats2half2_rn(p00, p01);
            const __half2 h_a1 = __floats2half2_rn(p10, p11);
            const __half2 h_a2 = __floats2half2_rn(q00, q01);
            const __half2 h_a3 = __floats2half2_rn(q10, q11);
            p_frag[ks][0] = *reinterpret_cast<const uint32_t*>(&h_a0);
            p_frag[ks][1] = *reinterpret_cast<const uint32_t*>(&h_a1);
            p_frag[ks][2] = *reinterpret_cast<const uint32_t*>(&h_a2);
            p_frag[ks][3] = *reinterpret_cast<const uint32_t*>(&h_a3);
          } else {
            const __nv_bfloat162 bf_a0 = __floats2bfloat162_rn(p00, p01);
            const __nv_bfloat162 bf_a1 = __floats2bfloat162_rn(p10, p11);
            const __nv_bfloat162 bf_a2 = __floats2bfloat162_rn(q00, q01);
            const __nv_bfloat162 bf_a3 = __floats2bfloat162_rn(q10, q11);
            p_frag[ks][0] = *reinterpret_cast<const uint32_t*>(&bf_a0);
            p_frag[ks][1] = *reinterpret_cast<const uint32_t*>(&bf_a1);
            p_frag[ks][2] = *reinterpret_cast<const uint32_t*>(&bf_a2);
            p_frag[ks][3] = *reinterpret_cast<const uint32_t*>(&bf_a3);
          }
        }
      }

#pragma unroll
      for (int off = 2; off > 0; off >>= 1) {
        p_sum0 += __shfl_xor_sync(0xffffffffu, p_sum0, off);
        p_sum1 += __shfl_xor_sync(0xffffffffu, p_sum1, off);
      }
      l0 = l0 * alpha0 + p_sum0;
      l1 = l1 * alpha1 + p_sum1;
      m0 = m0_new;
      m1 = m1_new;

#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        const int kn_row = ks * 16 + (lane & 15);
#pragma unroll
        for (int dt_pair = 0; dt_pair < 8; ++dt_pair) {
          const int d_off = (dt_pair * 2 + (lane >> 4)) * 8;
          uint32_t vb0, vb1, vb2, vb3;
          LdMatrixPagedX4TransBf16(vb0, vb1, vb2, vb3, cur_sv + kn_row * kStride + d_off);
          if constexpr (kFp16Kv) {
            MmaPagedTcFp16(o_acc[dt_pair * 2 + 0], p_frag[ks][0], p_frag[ks][1], p_frag[ks][2], p_frag[ks][3], vb0, vb1);
            MmaPagedTcFp16(o_acc[dt_pair * 2 + 1], p_frag[ks][0], p_frag[ks][1], p_frag[ks][2], p_frag[ks][3], vb2, vb3);
          } else {
            MmaPagedTcBf16(o_acc[dt_pair * 2 + 0], p_frag[ks][0], p_frag[ks][1], p_frag[ks][2], p_frag[ks][3], vb0, vb1);
            MmaPagedTcBf16(o_acc[dt_pair * 2 + 1], p_frag[ks][0], p_frag[ks][1], p_frag[ks][2], p_frag[ks][3], vb2, vb3);
          }
        }
      }
    }
    if (!use_cp_async_pipe || (!kInt8Kv && (n0 + kBlockN < n_end))) {
      __syncthreads();
    }
  }

  if (warp < 3) {
    if (row0_valid) {
      const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
      const float lse0 = (l0 > 0.0f) ? (m0 * kLn2 + logf(l0)) : -INFINITY;
      if (num_splits == 1) {
        const float s_sig0 = ReadRelHeadSink(sink_raw, p.sink_per_token, row0_tok, h, lse0);
        const __nv_bfloat16* g_ptr0 =
            gate_raw ? (gate_raw + (static_cast<int64_t>(row0_tok) * 24 + h) * 128) : nullptr;
        __nv_bfloat16* o_ptr0 = attn_out + (static_cast<int64_t>(row0_tok) * 24 + h) * 128;
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
          const int col0 = dt * 8 + 2 * t;
          const float vs0 = kInt8Kv ? __ldg(v_scale + hk * 128 + col0) : 1.0f;
          const float vs1 = kInt8Kv ? __ldg(v_scale + hk * 128 + col0 + 1) : 1.0f;
          const float g0 = g_ptr0 ? (1.0f / (1.0f + expf(-__bfloat162float(__ldg(g_ptr0 + col0))))) : 1.0f;
          const float g1 = g_ptr0 ? (1.0f / (1.0f + expf(-__bfloat162float(__ldg(g_ptr0 + col0 + 1))))) : 1.0f;
          *reinterpret_cast<__nv_bfloat162*>(o_ptr0 + col0) =
              __floats2bfloat162_rn((o_acc[dt][0] * inv_l0 * vs0) * s_sig0 * g0,
                                    (o_acc[dt][1] * inv_l0 * vs1) * s_sig0 * g1);
        }
      } else {
        const int64_t part_idx0 = (static_cast<int64_t>(split) * p.num_tokens + row0_tok) * 24 + h;
        if (t == 0) part_lse[part_idx0] = lse0;
        float* po0 = part_out + part_idx0 * 128;
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
          const int col0 = dt * 8 + 2 * t;
          const float vs0 = kInt8Kv ? __ldg(v_scale + hk * 128 + col0) : 1.0f;
          const float vs1 = kInt8Kv ? __ldg(v_scale + hk * 128 + col0 + 1) : 1.0f;
          *reinterpret_cast<float2*>(po0 + col0) =
              make_float2(o_acc[dt][0] * inv_l0 * vs0, o_acc[dt][1] * inv_l0 * vs1);
        }
      }
    }
    if (row1_valid) {
      const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
      const float lse1 = (l1 > 0.0f) ? (m1 * kLn2 + logf(l1)) : -INFINITY;
      if (num_splits == 1) {
        const float s_sig1 = ReadRelHeadSink(sink_raw, p.sink_per_token, row1_tok, h, lse1);
        const __nv_bfloat16* g_ptr1 =
            gate_raw ? (gate_raw + (static_cast<int64_t>(row1_tok) * 24 + h) * 128) : nullptr;
        __nv_bfloat16* o_ptr1 = attn_out + (static_cast<int64_t>(row1_tok) * 24 + h) * 128;
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
          const int col0 = dt * 8 + 2 * t;
          const float vs0 = kInt8Kv ? __ldg(v_scale + hk * 128 + col0) : 1.0f;
          const float vs1 = kInt8Kv ? __ldg(v_scale + hk * 128 + col0 + 1) : 1.0f;
          const float g0 = g_ptr1 ? (1.0f / (1.0f + expf(-__bfloat162float(__ldg(g_ptr1 + col0))))) : 1.0f;
          const float g1 = g_ptr1 ? (1.0f / (1.0f + expf(-__bfloat162float(__ldg(g_ptr1 + col0 + 1))))) : 1.0f;
          *reinterpret_cast<__nv_bfloat162*>(o_ptr1 + col0) =
              __floats2bfloat162_rn((o_acc[dt][2] * inv_l1 * vs0) * s_sig1 * g0,
                                    (o_acc[dt][3] * inv_l1 * vs1) * s_sig1 * g1);
        }
      } else {
        const int64_t part_idx1 = (static_cast<int64_t>(split) * p.num_tokens + row1_tok) * 24 + h;
        if (t == 0) part_lse[part_idx1] = lse1;
        float* po1 = part_out + part_idx1 * 128;
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
          const int col0 = dt * 8 + 2 * t;
          const float vs0 = kInt8Kv ? __ldg(v_scale + hk * 128 + col0) : 1.0f;
          const float vs1 = kInt8Kv ? __ldg(v_scale + hk * 128 + col0 + 1) : 1.0f;
          *reinterpret_cast<float2*>(po1 + col0) =
              make_float2(o_acc[dt][2] * inv_l1 * vs0, o_acc[dt][3] * inv_l1 * vs1);
        }
      }
    }
  }
}

__global__ __launch_bounds__(128) void RelDecodeCombineKernel(
    const float* __restrict__ part_out,
    const float* __restrict__ part_lse,
    const __nv_bfloat16* __restrict__ gate_raw,
    const __nv_bfloat16* __restrict__ sink_raw,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ past_seqlens,
    __nv_bfloat16* __restrict__ attn_out,
    int batch_size,
    int num_tokens,
    int max_blocks_per_seq,
    int block_size,
    int num_splits,
    bool sink_per_token) {
  const int64_t th = static_cast<int64_t>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int tok = static_cast<int>(th / 24);
  const int h = static_cast<int>(th % 24);

  const int seq = RelFindSeqIndex(cu_seqlens, batch_size, tok);
  const int q_start = __ldg(cu_seqlens + seq);
  const int q_end = __ldg(cu_seqlens + seq + 1);
  const int past = __ldg(past_seqlens + seq);
  const bool seq_valid =
      RelSeqValid(cu_seqlens, batch_size, num_tokens, q_start, q_end, past, max_blocks_per_seq, block_size) &&
      (q_start <= tok) && (tok < q_end);
  if (!seq_valid) {
    attn_out[th * 128 + tid] = __float2bfloat16_rn(0.0f);
    return;
  }

  float m_max = -INFINITY;
  for (int s = 0; s < num_splits; ++s) {
    const float lse_s = __ldg(part_lse + static_cast<int64_t>(s) * num_tokens * 24 + th);
    m_max = fmaxf(m_max, lse_s);
  }

  float sum_w = 0.0f;
  float acc = 0.0f;
  if (m_max > -INFINITY) {
    for (int s = 0; s < num_splits; ++s) {
      const int64_t p_idx = static_cast<int64_t>(s) * num_tokens * 24 + th;
      const float lse_s = __ldg(part_lse + p_idx);
      if (lse_s > -INFINITY) {
        const float w = expf(lse_s - m_max);
        sum_w += w;
        acc += w * __ldg(part_out + p_idx * 128 + tid);
      }
    }
  }

  const float lse = (sum_w > 0.0f) ? (m_max + logf(sum_w)) : -INFINITY;
  const float o_val = (sum_w > 0.0f) ? (acc / sum_w) : 0.0f;
  const float sink_sig = ReadRelHeadSink(sink_raw, sink_per_token, tok, h, lse);
  const float g_sig = gate_raw ? (1.0f / (1.0f + expf(-__bfloat162float(__ldg(gate_raw + th * 128 + tid))))) : 1.0f;
  attn_out[th * 128 + tid] = __float2bfloat16_rn(o_val * sink_sig * g_sig);
}

template <RelKvType kKvType>
struct RelPrefill64Smem {
  static constexpr bool kInt8Kv = (kKvType == RelKvType::kInt8);
  static constexpr int kBlockN = 32;
  static constexpr int kStride = 136;
  static constexpr int kKvStages = kInt8Kv ? 1 : 2;
  static constexpr int kI8Bytes = kInt8Kv ? (kBlockN * 128) : 16;
  static constexpr int kBandRows = 96;
  static constexpr int kBandLd = 24;
  static constexpr int kGxLd = 49;

  alignas(16) __nv_bfloat16 s_k[kKvStages][kBlockN * kStride];
  alignas(16) __nv_bfloat16 s_v[kKvStages][kBlockN * kStride];
  alignas(16) int8_t s_k_i8[2][kI8Bytes];
  alignas(16) int8_t s_v_i8[2][kI8Bytes];
  alignas(16) __half s_band[kBandRows][kBandLd];
  alignas(16) float s_gx[12][16][kGxLd];
  float s_vs[128];
};

template <RelKvType kKvType, int kBlockM = 32>
__global__ __launch_bounds__((kBlockM / 16) * 96, (kBlockM == 32) ? 2 : 1) void RelPrefillTcKernel(
    const __nv_bfloat16* __restrict__ q_prep,
    const void* __restrict__ key_cache,
    const void* __restrict__ value_cache,
    const float* __restrict__ k_scale,
    const float* __restrict__ v_scale,
    const float* __restrict__ r_prep_f32,
    const float* __restrict__ rel_bias,
    const __nv_bfloat16* __restrict__ gate_raw,
    const __nv_bfloat16* __restrict__ sink_raw,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ past_seqlens,
    const int32_t* __restrict__ block_table,
    RelPagedAttentionParams p,
    __nv_bfloat16* __restrict__ attn_out) {
  static_assert(kBlockM == 32 || kBlockM == 64, "kBlockM must be 32 or 64");
  constexpr bool kInt8Kv = (kKvType == RelKvType::kInt8);
  constexpr bool kFp16Kv = (kKvType == RelKvType::kFp16);
  constexpr int kThreads = (kBlockM / 16) * 96;
  constexpr int kBlockN = 32;
  constexpr int kStride = 136;

  // Schedule longest causal query tiles first (LPT) so light early query tiles fill tail raggedness.
  const int m_tile = static_cast<int>(gridDim.x - 1u - blockIdx.x);
  const int hk = static_cast<int>(blockIdx.y);
  const int seq = static_cast<int>(blockIdx.z);

  const int q_start = __ldg(cu_seqlens + seq);
  const int q_end = __ldg(cu_seqlens + seq + 1);
  const int past = __ldg(past_seqlens + seq);
  const bool seq_valid =
      RelSeqValid(cu_seqlens, p.batch_size, p.num_tokens, q_start, q_end, past, p.max_blocks_per_seq, p.block_size);
  const int q_len = seq_valid ? (q_end - q_start) : 0;
  const int tile_q0 = m_tile * kBlockM;
  if (tile_q0 >= q_len) return;

  const int seqlen_k = past + q_len;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int warp_m = warp / 3;
  const int warp_g = warp % 3;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int h = hk * 3 + warp_g;

  extern __shared__ __align__(16) uint8_t dyn_smem_raw[];
  __shared__ __align__(16) __nv_bfloat16 s_k_32[(kBlockM == 32) ? (kBlockN * kStride) : 1];
  __shared__ __align__(16) __nv_bfloat16 s_v_32[(kBlockM == 32) ? (kBlockN * kStride) : 1];
  __shared__ float s_r_32[(kBlockM == 32) ? 3 : 1][(kBlockM == 32) ? 32 : 1][(kBlockM == 32) ? 16 : 1];
  __shared__ float s_vs_32[(kBlockM == 32 && kInt8Kv) ? 128 : 1];

  auto* sm64 = reinterpret_cast<RelPrefill64Smem<kKvType>*>(dyn_smem_raw);
  float* s_vs = (kBlockM == 64) ? sm64->s_vs : s_vs_32;

  if constexpr (kBlockM == 32) {
    for (int idx = tid; idx < 3 * 32 * 16; idx += kThreads) {
      const int gh = idx / (32 * 16);
      const int ql = (idx >> 4) & 31;
      const int m = idx & 15;
      const int q_abs = tile_q0 + ql;
      s_r_32[gh][ql][m] = (q_abs < q_len)
                              ? __ldg(r_prep_f32 + (static_cast<int64_t>(q_start + q_abs) * 24 + hk * 3 + gh) * 16 + m)
                              : 0.0f;
    }
  }
  if constexpr (kInt8Kv) {
    if (tid < 128) {
      s_vs[tid] = __ldg(v_scale + hk * 128 + tid);
    }
  }
  if constexpr (kBlockM == 32 || kInt8Kv) {
    __syncthreads();
  }

  const int row0_ql = warp_m * 16 + g;
  const int row1_ql = row0_ql + 8;
  const int warp_q0 = tile_q0 + warp_m * 16;
  const int row0_q_local = warp_q0 + g;
  const int row1_q_local = warp_q0 + g + 8;
  const bool row0_valid = (row0_q_local < q_len);
  const bool row1_valid = (row1_q_local < q_len);
  const int row0_tok = q_start + (row0_valid ? row0_q_local : 0);
  const int row1_tok = q_start + (row1_valid ? row1_q_local : 0);
  const int row0_pos = past + row0_q_local;
  const int row1_pos = past + row1_q_local;

  uint32_t q_frag[8][4];
  const __nv_bfloat16* q_ptr0 = q_prep + (static_cast<int64_t>(row0_tok) * 24 + h) * 128;
  const __nv_bfloat16* q_ptr1 = q_prep + (static_cast<int64_t>(row1_tok) * 24 + h) * 128;
  float q_scale0 = 1.0f;
  float q_scale1 = 1.0f;
  float q_inv0 = 1.0f;
  float q_inv1 = 1.0f;
  if constexpr (kFp16Kv) {
    if (!(p.qk_clip > 0.0f && p.qk_clip <= 32768.0f && p.log_scale_alpha <= 0.0f)) {
      q_scale0 = ComputeRelRowFp16Scale(q_ptr0, t, row0_valid);
      q_scale1 = ComputeRelRowFp16Scale(q_ptr1, t, row1_valid);
      q_inv0 = 1.0f / q_scale0;
      q_inv1 = 1.0f / q_scale1;
    }
  }
#pragma unroll
  for (int kt = 0; kt < 8; ++kt) {
    const int k_col = kt * 16 + 2 * t;
    if constexpr (kInt8Kv) {
      const float ks0 = __ldg(k_scale + hk * 128 + k_col);
      const float ks1 = __ldg(k_scale + hk * 128 + k_col + 1);
      const float ks2 = __ldg(k_scale + hk * 128 + k_col + 8);
      const float ks3 = __ldg(k_scale + hk * 128 + k_col + 9);
      q_frag[kt][0] = row0_valid ? PackPagedBf16PairScaled(q_ptr0 + k_col, ks0, ks1) : 0u;
      q_frag[kt][1] = row1_valid ? PackPagedBf16PairScaled(q_ptr1 + k_col, ks0, ks1) : 0u;
      q_frag[kt][2] = row0_valid ? PackPagedBf16PairScaled(q_ptr0 + k_col + 8, ks2, ks3) : 0u;
      q_frag[kt][3] = row1_valid ? PackPagedBf16PairScaled(q_ptr1 + k_col + 8, ks2, ks3) : 0u;
    } else if constexpr (kFp16Kv) {
      q_frag[kt][0] = row0_valid ? PackPagedBf16PairToFp16Scaled(q_ptr0 + k_col, q_inv0) : 0u;
      q_frag[kt][1] = row1_valid ? PackPagedBf16PairToFp16Scaled(q_ptr1 + k_col, q_inv1) : 0u;
      q_frag[kt][2] = row0_valid ? PackPagedBf16PairToFp16Scaled(q_ptr0 + k_col + 8, q_inv0) : 0u;
      q_frag[kt][3] = row1_valid ? PackPagedBf16PairToFp16Scaled(q_ptr1 + k_col + 8, q_inv1) : 0u;
    } else {
      q_frag[kt][0] = row0_valid ? PackPagedBf16Pair(q_ptr0 + k_col) : 0u;
      q_frag[kt][1] = row1_valid ? PackPagedBf16Pair(q_ptr1 + k_col) : 0u;
      q_frag[kt][2] = row0_valid ? PackPagedBf16Pair(q_ptr0 + k_col + 8) : 0u;
      q_frag[kt][3] = row1_valid ? PackPagedBf16Pair(q_ptr1 + k_col + 8) : 0u;
    }
  }

  uint32_t r_frag[4] = {};
  if constexpr (kBlockM == 64) {
    const float* r_ptr0 = r_prep_f32 + (static_cast<int64_t>(row0_tok) * 24 + h) * 16 + 2 * t;
    const float* r_ptr1 = r_prep_f32 + (static_cast<int64_t>(row1_tok) * 24 + h) * 16 + 2 * t;
    r_frag[0] = row0_valid ? PackPagedFloatPairToFp16(r_ptr0) : 0u;
    r_frag[1] = row1_valid ? PackPagedFloatPairToFp16(r_ptr1) : 0u;
    r_frag[2] = row0_valid ? PackPagedFloatPairToFp16(r_ptr0 + 8) : 0u;
    r_frag[3] = row1_valid ? PackPagedFloatPairToFp16(r_ptr1 + 8) : 0u;
  }

  float m0 = -INFINITY, m1 = -INFINITY;
  float l0 = 0.0f, l1 = 0.0f;
  float o_acc[16][4] = {};

  const int tile_pos_min = past + tile_q0;
  const int tile_pos_max = past + min(q_len, tile_q0 + kBlockM) - 1;
  const int warp_pos_min = past + warp_q0;
  const int warp_pos_max = past + min(q_len, warp_q0 + 16) - 1;
  const int kv_begin = (p.local_window_size > 0)
                           ? ((max(0, tile_pos_min - (p.local_window_size - 1)) / kBlockN) * kBlockN)
                           : 0;
  const int kv_end = min(seqlen_k, tile_pos_max + 1);
  const int32_t* seq_bt = block_table + static_cast<int64_t>(seq) * p.max_blocks_per_seq;
  constexpr float kLog2E = 1.4426950408889634f;
  constexpr float kLn2 = 0.6931471805599453f;
  const float scale_log2_0 = p.scale * kLog2E * q_scale0;
  const float scale_log2_1 = p.scale * kLog2E * q_scale1;
  const bool aligned_page_tiles = (p.block_size >= 32) && ((p.block_size & 31) == 0);
  const bool kv_ptr_aligned16 =
      ((reinterpret_cast<uintptr_t>(key_cache) & 15u) == 0) &&
      ((reinterpret_cast<uintptr_t>(value_cache) & 15u) == 0);

  auto issue_pf_tile_async = [&](int tile_n0, int stg) {
    if constexpr (kBlockM == 64) {
      const int page_idx = tile_n0 / p.block_size;
      const int slot_base = tile_n0 - page_idx * p.block_size;
      const int blk = (page_idx < p.max_blocks_per_seq) ? __ldg(seq_bt + page_idx) : -1;
      const bool page_ok = (blk >= 0 && blk < p.num_blocks);
      const int64_t page_base =
          page_ok ? ((static_cast<int64_t>(blk) * p.block_size + slot_base) * 8 + hk) * 128 : 0;
      if constexpr (kInt8Kv) {
        const int8_t* k_base_ptr = static_cast<const int8_t*>(key_cache) + page_base;
        const int8_t* v_base_ptr = static_cast<const int8_t*>(value_cache) + page_base;
        for (int idx = tid; idx < 512; idx += kThreads) {
          const bool is_v = (idx >= 256);
          const int local_idx = idx & 255;
          const int kn = local_idx >> 3;
          const int col16 = (local_idx & 7) << 4;
          const bool valid = page_ok && (tile_n0 + kn < seqlen_k);
          const int64_t g_off = static_cast<int64_t>(kn) * (8 * 128) + col16;
          if (!is_v) {
            CpAsyncCg16(sm64->s_k_i8[stg] + kn * 128 + col16, k_base_ptr + g_off, valid);
          } else {
            CpAsyncCg16(sm64->s_v_i8[stg] + kn * 128 + col16, v_base_ptr + g_off, valid);
          }
        }
      } else {
        const uint8_t* k_base_ptr = static_cast<const uint8_t*>(key_cache) + page_base * 2;
        const uint8_t* v_base_ptr = static_cast<const uint8_t*>(value_cache) + page_base * 2;
        for (int idx = tid; idx < 1024; idx += kThreads) {
          const bool is_v = (idx >= 512);
          const int local_idx = idx & 511;
          const int kn = local_idx >> 4;
          const int col8 = (local_idx & 15) << 3;
          const bool valid = page_ok && (tile_n0 + kn < seqlen_k);
          const int64_t g_bytes = (static_cast<int64_t>(kn) * (8 * 128) + col8) * 2;
          if (!is_v) {
            CpAsyncCg16(sm64->s_k[stg] + kn * kStride + col8, k_base_ptr + g_bytes, valid);
          } else {
            CpAsyncCg16(sm64->s_v[stg] + kn * kStride + col8, v_base_ptr + g_bytes, valid);
          }
        }
      }
      CpAsyncCommitGroup();
    }
  };

  auto load_rel_band64 = [&](int n0) {
    if constexpr (kBlockM == 64) {
      const int d_base = tile_pos_min - (n0 + 31);
      if (d_base < 1024) {
        const int bt = tid / 24;        // 0..15
        const int bb = (tid % 24) * 4;  // 0..92
        const float* rb_row = rel_bias + bt * 1024;
#pragma unroll
        for (int u = 0; u < 4; ++u) {
          const int d = d_base + bb + u;
          sm64->s_band[bb + u][bt] = __float2half_rn((d >= 0 && d < 1024) ? __ldg(rb_row + d) : 0.0f);
        }
      }
    }
  };

  // Dynamic formats dequantize through RelLoadDynamicKv8 on the synchronous loader (see RelVerifyTcSplitKvKernel).
  const bool use_cp_async_pipe = (kBlockM == 64) && !RelUsesDynamicKvScales(kKvType) && aligned_page_tiles &&
                                 kv_ptr_aligned16 && ((kv_begin & 31) == 0);
  if constexpr (kBlockM == 64) {
    if (use_cp_async_pipe && kv_begin < kv_end) {
      issue_pf_tile_async(kv_begin, 0);
    }
  }

  int stage = 0;
  for (int n0 = kv_begin; n0 < kv_end; n0 += kBlockN, stage ^= 1) {
    __nv_bfloat16* cur_sk_mut = (kBlockM == 64) ? sm64->s_k[kInt8Kv ? 0 : stage] : s_k_32;
    __nv_bfloat16* cur_sv_mut = (kBlockM == 64) ? sm64->s_v[kInt8Kv ? 0 : stage] : s_v_32;
    if constexpr (kBlockM == 64) {
      if (use_cp_async_pipe) {
        const bool has_next = (n0 + kBlockN < kv_end);
        if (has_next) {
          issue_pf_tile_async(n0 + kBlockN, stage ^ 1);
        }
        // Overlap rel_bias band load with cp.async latency.
        load_rel_band64(n0);
        if (has_next) {
          CpAsyncWaitGroup<1>();
        } else {
          CpAsyncWaitGroup<0>();
        }
        __syncthreads();
        if constexpr (kInt8Kv) {
          for (int u4_idx = tid; u4_idx < 512; u4_idx += kThreads) {
            const int kn = u4_idx >> 4;
            const int col8 = (u4_idx & 15) << 3;
            const uint2 k_q8 = *reinterpret_cast<const uint2*>(sm64->s_k_i8[stage] + kn * 128 + col8);
            const uint2 v_q8 = *reinterpret_cast<const uint2*>(sm64->s_v_i8[stage] + kn * 128 + col8);
            *reinterpret_cast<uint4*>(sm64->s_k[0] + kn * kStride + col8) = UnpackPagedInt8x8RawBf16(k_q8);
            *reinterpret_cast<uint4*>(sm64->s_v[0] + kn * kStride + col8) = UnpackPagedInt8x8RawBf16(v_q8);
          }
          __syncthreads();
        }
      }
    }
    if (!use_cp_async_pipe) {
      cur_sk_mut = (kBlockM == 64) ? sm64->s_k[0] : s_k_32;
      cur_sv_mut = (kBlockM == 64) ? sm64->s_v[0] : s_v_32;
      load_rel_band64(n0);
      if (aligned_page_tiles && (n0 & 31) == 0) {
        const int page_idx = n0 / p.block_size;
        const int slot_base = n0 - page_idx * p.block_size;
        const int blk = (page_idx < p.max_blocks_per_seq) ? __ldg(seq_bt + page_idx) : -1;
        const bool page_ok = (blk >= 0 && blk < p.num_blocks);
        const int64_t page_base =
            page_ok ? ((static_cast<int64_t>(blk) * p.block_size + slot_base) * 8 + hk) * 128 : 0;
        for (int u4_idx = tid; u4_idx < 512; u4_idx += kThreads) {
          const int kn = u4_idx >> 4;
          const int col8 = (u4_idx & 15) << 3;
          uint4 kv_u4 = make_uint4(0u, 0u, 0u, 0u);
          uint4 vv_u4 = make_uint4(0u, 0u, 0u, 0u);
          if (page_ok && (n0 + kn < seqlen_k)) {
            const int64_t base = page_base + static_cast<int64_t>(kn) * (8 * 128) + col8;
            if constexpr (kInt8Kv) {
              const uint2 k_q8 = __ldg(reinterpret_cast<const uint2*>(static_cast<const int8_t*>(key_cache) + base));
              const uint2 v_q8 = __ldg(reinterpret_cast<const uint2*>(static_cast<const int8_t*>(value_cache) + base));
              kv_u4 = UnpackPagedInt8x8RawBf16(k_q8);
              vv_u4 = UnpackPagedInt8x8RawBf16(v_q8);
            } else if constexpr (RelUsesDynamicKvScales(kKvType)) {
              kv_u4 = RelLoadDynamicKv8<kKvType, false>(key_cache, p.k_dynamic_scale, base);
              vv_u4 = RelLoadDynamicKv8<kKvType, true>(value_cache, p.v_dynamic_scale, base);
            } else if constexpr (kFp16Kv) {
              kv_u4 = __ldg(reinterpret_cast<const uint4*>(static_cast<const half*>(key_cache) + base));
              vv_u4 = __ldg(reinterpret_cast<const uint4*>(static_cast<const half*>(value_cache) + base));
            } else {
              kv_u4 = __ldg(reinterpret_cast<const uint4*>(static_cast<const __nv_bfloat16*>(key_cache) + base));
              vv_u4 = __ldg(reinterpret_cast<const uint4*>(static_cast<const __nv_bfloat16*>(value_cache) + base));
            }
          }
          *reinterpret_cast<uint4*>(cur_sk_mut + kn * kStride + col8) = kv_u4;
          *reinterpret_cast<uint4*>(cur_sv_mut + kn * kStride + col8) = vv_u4;
        }
      } else {
        for (int u4_idx = tid; u4_idx < 512; u4_idx += kThreads) {
          const int kn = u4_idx >> 4;
          const int col8 = (u4_idx & 15) << 3;
          const int k_pos = n0 + kn;
          uint4 kv_u4 = make_uint4(0u, 0u, 0u, 0u);
          uint4 vv_u4 = make_uint4(0u, 0u, 0u, 0u);
          if (k_pos < seqlen_k) {
            const int page_idx = k_pos / p.block_size;
            const int slot = k_pos % p.block_size;
            if (page_idx < p.max_blocks_per_seq) {
              const int blk = __ldg(seq_bt + page_idx);
              if (blk >= 0 && blk < p.num_blocks) {
                const int64_t base = ((static_cast<int64_t>(blk) * p.block_size + slot) * 8 + hk) * 128 + col8;
                if constexpr (kInt8Kv) {
                  const uint2 k_q8 = __ldg(reinterpret_cast<const uint2*>(static_cast<const int8_t*>(key_cache) + base));
                  const uint2 v_q8 = __ldg(reinterpret_cast<const uint2*>(static_cast<const int8_t*>(value_cache) + base));
                  kv_u4 = UnpackPagedInt8x8RawBf16(k_q8);
                  vv_u4 = UnpackPagedInt8x8RawBf16(v_q8);
                } else if constexpr (RelUsesDynamicKvScales(kKvType)) {
                  kv_u4 = RelLoadDynamicKv8<kKvType, false>(key_cache, p.k_dynamic_scale, base);
                  vv_u4 = RelLoadDynamicKv8<kKvType, true>(value_cache, p.v_dynamic_scale, base);
                } else if constexpr (kFp16Kv) {
                  kv_u4 = __ldg(reinterpret_cast<const uint4*>(static_cast<const half*>(key_cache) + base));
                  vv_u4 = __ldg(reinterpret_cast<const uint4*>(static_cast<const half*>(value_cache) + base));
                } else {
                  kv_u4 = __ldg(reinterpret_cast<const uint4*>(static_cast<const __nv_bfloat16*>(key_cache) + base));
                  vv_u4 = __ldg(reinterpret_cast<const uint4*>(static_cast<const __nv_bfloat16*>(value_cache) + base));
                }
              }
            }
          }
          *reinterpret_cast<uint4*>(cur_sk_mut + kn * kStride + col8) = kv_u4;
          *reinterpret_cast<uint4*>(cur_sv_mut + kn * kStride + col8) = vv_u4;
        }
      }
      __syncthreads();
    }
    const __nv_bfloat16* cur_sk = cur_sk_mut;
    const __nv_bfloat16* cur_sv = cur_sv_mut;

    const bool warp_tile_active =
        (warp_q0 < q_len) && (n0 <= warp_pos_max) &&
        (p.local_window_size <= 0 || (warp_pos_min - (n0 + 31)) < p.local_window_size);
    if (warp_tile_active) {
      float s_frag[4][4] = {};
#pragma unroll
      for (int kt = 0; kt < 8; ++kt) {
#pragma unroll
        for (int nt_pair = 0; nt_pair < 2; ++nt_pair) {
          const int nt_lane = nt_pair * 2 + (lane >> 4);
          const int col_off = ((lane >> 3) & 1) * 8;
          uint32_t kb0, kb1, kb2, kb3;
          LdMatrixPagedX4Bf16(kb0, kb1, kb2, kb3,
                              cur_sk + (nt_lane * 8 + (lane & 7)) * kStride + kt * 16 + col_off);
          if constexpr (kFp16Kv) {
            MmaPagedTcFp16(s_frag[nt_pair * 2 + 0], q_frag[kt][0], q_frag[kt][1], q_frag[kt][2], q_frag[kt][3], kb0, kb1);
            MmaPagedTcFp16(s_frag[nt_pair * 2 + 1], q_frag[kt][0], q_frag[kt][1], q_frag[kt][2], q_frag[kt][3], kb2, kb3);
          } else {
            MmaPagedTcBf16(s_frag[nt_pair * 2 + 0], q_frag[kt][0], q_frag[kt][1], q_frag[kt][2], q_frag[kt][3], kb0, kb1);
            MmaPagedTcBf16(s_frag[nt_pair * 2 + 1], q_frag[kt][0], q_frag[kt][1], q_frag[kt][2], q_frag[kt][3], kb2, kb3);
          }
        }
      }

      float row0_tile_max = -INFINITY;
      float row1_tile_max = -INFINITY;
      const bool tile_all_mapped =
          RelKeyPageMapped(block_table, seq, n0, p.block_size, p.max_blocks_per_seq, p.num_blocks) &&
          RelKeyPageMapped(block_table, seq, n0 + 16, p.block_size, p.max_blocks_per_seq, p.num_blocks) &&
          RelKeyPageMapped(block_table, seq, n0 + 31, p.block_size, p.max_blocks_per_seq, p.num_blocks);
      const bool fast_far_tile = tile_all_mapped && (warp_pos_min - (n0 + 31) >= 1024) && (n0 + 32 <= seqlen_k) &&
                                 (p.local_window_size <= 0 || (warp_pos_max - n0) < p.local_window_size);
      if (fast_far_tile) {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          row0_tile_max = fmaxf(row0_tile_max, fmaxf(s_frag[nt][0], s_frag[nt][1]));
          row1_tile_max = fmaxf(row1_tile_max, fmaxf(s_frag[nt][2], s_frag[nt][3]));
        }
        row0_tile_max = row0_valid ? (row0_tile_max * scale_log2_0) : -INFINITY;
        row1_tile_max = row1_valid ? (row1_tile_max * scale_log2_1) : -INFINITY;
      } else if constexpr (kBlockM == 64) {
        const bool warp_needs_bias = (warp_pos_min - (n0 + 31) < 1024);
        if (warp_needs_bias) {
          const int jw = warp_m * 16;
          float ga[6][4];
#pragma unroll
          for (int nt = 0; nt < 6; ++nt) {
            ga[nt][0] = ga[nt][1] = ga[nt][2] = ga[nt][3] = 0.0f;
            uint32_t b0, b1;
            LdMatrixPagedX2B16(b0, b1, &sm64->s_band[jw + nt * 8 + (lane & 7)][((lane >> 3) & 1) * 8]);
            MmaPagedTcFp16(ga[nt], r_frag[0], r_frag[1], r_frag[2], r_frag[3], b0, b1);
          }
          auto& gx = sm64->s_gx[warp];
#pragma unroll
          for (int nt = 0; nt < 6; ++nt) {
            gx[g][nt * 8 + 2 * t] = ga[nt][0];
            gx[g][nt * 8 + 2 * t + 1] = ga[nt][1];
            gx[g + 8][nt * 8 + 2 * t] = ga[nt][2];
            gx[g + 8][nt * 8 + 2 * t + 1] = ga[nt][3];
          }
          __syncwarp();
#pragma unroll
          for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
            for (int c = 0; c < 2; ++c) {
              const int kk = nt * 8 + 2 * t + c;
              const int k_pos = n0 + kk;
              const bool k_mapped =
                  tile_all_mapped ||
                  RelKeyPageMapped(block_table, seq, k_pos, p.block_size, p.max_blocks_per_seq, p.num_blocks);
              const int dist0 = row0_pos - k_pos;
              const int dist1 = row1_pos - k_pos;
              const bool vis0 = k_mapped && row0_valid && (k_pos < seqlen_k) && (dist0 >= 0) &&
                                (p.local_window_size <= 0 || dist0 < p.local_window_size);
              const bool vis1 = k_mapped && row1_valid && (k_pos < seqlen_k) && (dist1 >= 0) &&
                                (p.local_window_size <= 0 || dist1 < p.local_window_size);
              const float v0 = vis0 ? fmaf(s_frag[nt][c], scale_log2_0, gx[g][g - kk + 31] * kLog2E) : -INFINITY;
              const float v1 =
                  vis1 ? fmaf(s_frag[nt][2 + c], scale_log2_1, gx[g + 8][g + 8 - kk + 31] * kLog2E) : -INFINITY;
              s_frag[nt][c] = v0;
              s_frag[nt][2 + c] = v1;
              row0_tile_max = fmaxf(row0_tile_max, v0);
              row1_tile_max = fmaxf(row1_tile_max, v1);
            }
          }
          __syncwarp();
        } else {
#pragma unroll
          for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
            for (int c = 0; c < 2; ++c) {
              const int k_pos = n0 + nt * 8 + 2 * t + c;
              const bool k_mapped =
                  tile_all_mapped ||
                  RelKeyPageMapped(block_table, seq, k_pos, p.block_size, p.max_blocks_per_seq, p.num_blocks);
              const int dist0 = row0_pos - k_pos;
              const int dist1 = row1_pos - k_pos;
              const bool vis0 = k_mapped && row0_valid && (k_pos < seqlen_k) && (dist0 >= 0) &&
                                (p.local_window_size <= 0 || dist0 < p.local_window_size);
              const bool vis1 = k_mapped && row1_valid && (k_pos < seqlen_k) && (dist1 >= 0) &&
                                (p.local_window_size <= 0 || dist1 < p.local_window_size);
              const float v0 = vis0 ? (s_frag[nt][c] * scale_log2_0) : -INFINITY;
              const float v1 = vis1 ? (s_frag[nt][2 + c] * scale_log2_1) : -INFINITY;
              s_frag[nt][c] = v0;
              s_frag[nt][2 + c] = v1;
              row0_tile_max = fmaxf(row0_tile_max, v0);
              row1_tile_max = fmaxf(row1_tile_max, v1);
            }
          }
        }
      } else {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
          for (int c = 0; c < 2; ++c) {
            const int k_pos = n0 + nt * 8 + 2 * t + c;
            const bool k_mapped =
                tile_all_mapped ||
                RelKeyPageMapped(block_table, seq, k_pos, p.block_size, p.max_blocks_per_seq, p.num_blocks);
            const int dist0 = row0_pos - k_pos;
            const int dist1 = row1_pos - k_pos;
            const bool vis0 = k_mapped && row0_valid && (k_pos < seqlen_k) && (dist0 >= 0) &&
                              (p.local_window_size <= 0 || dist0 < p.local_window_size);
            const bool vis1 = k_mapped && row1_valid && (k_pos < seqlen_k) && (dist1 >= 0) &&
                              (p.local_window_size <= 0 || dist1 < p.local_window_size);
            float v0 = -INFINITY;
            if (vis0) {
              float rb0 = 0.0f;
              if (dist0 < 1024) {
#pragma unroll
                for (int m = 0; m < 16; ++m) rb0 += s_r_32[warp_g][row0_ql][m] * __ldg(rel_bias + m * 1024 + dist0);
              }
              v0 = fmaf(s_frag[nt][c], scale_log2_0, rb0 * kLog2E);
            }
            float v1 = -INFINITY;
            if (vis1) {
              float rb1 = 0.0f;
              if (dist1 < 1024) {
#pragma unroll
                for (int m = 0; m < 16; ++m) rb1 += s_r_32[warp_g][row1_ql][m] * __ldg(rel_bias + m * 1024 + dist1);
              }
              v1 = fmaf(s_frag[nt][2 + c], scale_log2_1, rb1 * kLog2E);
            }
            s_frag[nt][c] = v0;
            s_frag[nt][2 + c] = v1;
            row0_tile_max = fmaxf(row0_tile_max, v0);
            row1_tile_max = fmaxf(row1_tile_max, v1);
          }
        }
      }

#pragma unroll
      for (int off = 2; off > 0; off >>= 1) {
        row0_tile_max = fmaxf(row0_tile_max, __shfl_xor_sync(0xffffffffu, row0_tile_max, off));
        row1_tile_max = fmaxf(row1_tile_max, __shfl_xor_sync(0xffffffffu, row1_tile_max, off));
      }

      const float m0_new = fmaxf(m0, row0_tile_max);
      const float m1_new = fmaxf(m1, row1_tile_max);
      const float alpha0 = (m0 == -INFINITY) ? 0.0f : ((m0_new == m0) ? 1.0f : FastExp2Ftz(m0 - m0_new));
      const float alpha1 = (m1 == -INFINITY) ? 0.0f : ((m1_new == m1) ? 1.0f : FastExp2Ftz(m1 - m1_new));
      const float m0_safe = (m0_new == -INFINITY) ? 0.0f : m0_new;
      const float m1_safe = (m1_new == -INFINITY) ? 0.0f : m1_new;

      if (alpha0 != 1.0f) {
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
          o_acc[dt][0] *= alpha0;
          o_acc[dt][1] *= alpha0;
        }
      }
      if (alpha1 != 1.0f) {
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
          o_acc[dt][2] *= alpha1;
          o_acc[dt][3] *= alpha1;
        }
      }

      float p_sum0 = 0.0f;
      float p_sum1 = 0.0f;
      uint32_t p_frag[2][4];
      if (fast_far_tile) {
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
          const int nt_lo = ks * 2 + 0;
          const int nt_hi = ks * 2 + 1;
          const float p00 = row0_valid ? FastExp2Ftz(fmaf(s_frag[nt_lo][0], scale_log2_0, -m0_safe)) : 0.0f;
          const float p01 = row0_valid ? FastExp2Ftz(fmaf(s_frag[nt_lo][1], scale_log2_0, -m0_safe)) : 0.0f;
          const float p10 = row1_valid ? FastExp2Ftz(fmaf(s_frag[nt_lo][2], scale_log2_1, -m1_safe)) : 0.0f;
          const float p11 = row1_valid ? FastExp2Ftz(fmaf(s_frag[nt_lo][3], scale_log2_1, -m1_safe)) : 0.0f;
          const float q00 = row0_valid ? FastExp2Ftz(fmaf(s_frag[nt_hi][0], scale_log2_0, -m0_safe)) : 0.0f;
          const float q01 = row0_valid ? FastExp2Ftz(fmaf(s_frag[nt_hi][1], scale_log2_0, -m0_safe)) : 0.0f;
          const float q10 = row1_valid ? FastExp2Ftz(fmaf(s_frag[nt_hi][2], scale_log2_1, -m1_safe)) : 0.0f;
          const float q11 = row1_valid ? FastExp2Ftz(fmaf(s_frag[nt_hi][3], scale_log2_1, -m1_safe)) : 0.0f;
          p_sum0 += p00 + p01 + q00 + q01;
          p_sum1 += p10 + p11 + q10 + q11;
          if constexpr (kFp16Kv) {
            const __half2 h_a0 = __floats2half2_rn(p00, p01);
            const __half2 h_a1 = __floats2half2_rn(p10, p11);
            const __half2 h_a2 = __floats2half2_rn(q00, q01);
            const __half2 h_a3 = __floats2half2_rn(q10, q11);
            p_frag[ks][0] = *reinterpret_cast<const uint32_t*>(&h_a0);
            p_frag[ks][1] = *reinterpret_cast<const uint32_t*>(&h_a1);
            p_frag[ks][2] = *reinterpret_cast<const uint32_t*>(&h_a2);
            p_frag[ks][3] = *reinterpret_cast<const uint32_t*>(&h_a3);
          } else {
            const __nv_bfloat162 bf_a0 = __floats2bfloat162_rn(p00, p01);
            const __nv_bfloat162 bf_a1 = __floats2bfloat162_rn(p10, p11);
            const __nv_bfloat162 bf_a2 = __floats2bfloat162_rn(q00, q01);
            const __nv_bfloat162 bf_a3 = __floats2bfloat162_rn(q10, q11);
            p_frag[ks][0] = *reinterpret_cast<const uint32_t*>(&bf_a0);
            p_frag[ks][1] = *reinterpret_cast<const uint32_t*>(&bf_a1);
            p_frag[ks][2] = *reinterpret_cast<const uint32_t*>(&bf_a2);
            p_frag[ks][3] = *reinterpret_cast<const uint32_t*>(&bf_a3);
          }
        }
      } else {
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
          const int nt_lo = ks * 2 + 0;
          const int nt_hi = ks * 2 + 1;
          const float p00 = FastExp2Ftz(s_frag[nt_lo][0] - m0_safe);
          const float p01 = FastExp2Ftz(s_frag[nt_lo][1] - m0_safe);
          const float p10 = FastExp2Ftz(s_frag[nt_lo][2] - m1_safe);
          const float p11 = FastExp2Ftz(s_frag[nt_lo][3] - m1_safe);
          const float q00 = FastExp2Ftz(s_frag[nt_hi][0] - m0_safe);
          const float q01 = FastExp2Ftz(s_frag[nt_hi][1] - m0_safe);
          const float q10 = FastExp2Ftz(s_frag[nt_hi][2] - m1_safe);
          const float q11 = FastExp2Ftz(s_frag[nt_hi][3] - m1_safe);
          p_sum0 += p00 + p01 + q00 + q01;
          p_sum1 += p10 + p11 + q10 + q11;
          if constexpr (kFp16Kv) {
            const __half2 h_a0 = __floats2half2_rn(p00, p01);
            const __half2 h_a1 = __floats2half2_rn(p10, p11);
            const __half2 h_a2 = __floats2half2_rn(q00, q01);
            const __half2 h_a3 = __floats2half2_rn(q10, q11);
            p_frag[ks][0] = *reinterpret_cast<const uint32_t*>(&h_a0);
            p_frag[ks][1] = *reinterpret_cast<const uint32_t*>(&h_a1);
            p_frag[ks][2] = *reinterpret_cast<const uint32_t*>(&h_a2);
            p_frag[ks][3] = *reinterpret_cast<const uint32_t*>(&h_a3);
          } else {
            const __nv_bfloat162 bf_a0 = __floats2bfloat162_rn(p00, p01);
            const __nv_bfloat162 bf_a1 = __floats2bfloat162_rn(p10, p11);
            const __nv_bfloat162 bf_a2 = __floats2bfloat162_rn(q00, q01);
            const __nv_bfloat162 bf_a3 = __floats2bfloat162_rn(q10, q11);
            p_frag[ks][0] = *reinterpret_cast<const uint32_t*>(&bf_a0);
            p_frag[ks][1] = *reinterpret_cast<const uint32_t*>(&bf_a1);
            p_frag[ks][2] = *reinterpret_cast<const uint32_t*>(&bf_a2);
            p_frag[ks][3] = *reinterpret_cast<const uint32_t*>(&bf_a3);
          }
        }
      }

#pragma unroll
      for (int off = 2; off > 0; off >>= 1) {
        p_sum0 += __shfl_xor_sync(0xffffffffu, p_sum0, off);
        p_sum1 += __shfl_xor_sync(0xffffffffu, p_sum1, off);
      }
      l0 = l0 * alpha0 + p_sum0;
      l1 = l1 * alpha1 + p_sum1;
      m0 = m0_new;
      m1 = m1_new;

#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        const int kn_row = ks * 16 + (lane & 15);
#pragma unroll
        for (int dt_pair = 0; dt_pair < 8; ++dt_pair) {
          const int d_off = (dt_pair * 2 + (lane >> 4)) * 8;
          uint32_t vb0, vb1, vb2, vb3;
          LdMatrixPagedX4TransBf16(vb0, vb1, vb2, vb3, cur_sv + kn_row * kStride + d_off);
          if constexpr (kFp16Kv) {
            MmaPagedTcFp16(o_acc[dt_pair * 2 + 0], p_frag[ks][0], p_frag[ks][1], p_frag[ks][2], p_frag[ks][3], vb0, vb1);
            MmaPagedTcFp16(o_acc[dt_pair * 2 + 1], p_frag[ks][0], p_frag[ks][1], p_frag[ks][2], p_frag[ks][3], vb2, vb3);
          } else {
            MmaPagedTcBf16(o_acc[dt_pair * 2 + 0], p_frag[ks][0], p_frag[ks][1], p_frag[ks][2], p_frag[ks][3], vb0, vb1);
            MmaPagedTcBf16(o_acc[dt_pair * 2 + 1], p_frag[ks][0], p_frag[ks][1], p_frag[ks][2], p_frag[ks][3], vb2, vb3);
          }
        }
      }
    }
    if (n0 + kBlockN < kv_end) {
      __syncthreads();
    }
  }

  if (row0_valid) {
    const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float lse0 = (l0 > 0.0f) ? (m0 * kLn2 + logf(l0)) : -INFINITY;
    const float s_sig0 = ReadRelHeadSink(sink_raw, p.sink_per_token, row0_tok, h, lse0);
    const __nv_bfloat16* g_ptr0 =
        gate_raw ? (gate_raw + (static_cast<int64_t>(row0_tok) * 24 + h) * 128) : nullptr;
    __nv_bfloat16* o_ptr0 = attn_out + (static_cast<int64_t>(row0_tok) * 24 + h) * 128;
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
      const int col0 = dt * 8 + 2 * t;
      const float vs0 = kInt8Kv ? s_vs[col0] : 1.0f;
      const float vs1 = kInt8Kv ? s_vs[col0 + 1] : 1.0f;
      const float g0 = g_ptr0 ? (1.0f / (1.0f + expf(-__bfloat162float(__ldg(g_ptr0 + col0))))) : 1.0f;
      const float g1 = g_ptr0 ? (1.0f / (1.0f + expf(-__bfloat162float(__ldg(g_ptr0 + col0 + 1))))) : 1.0f;
      *reinterpret_cast<__nv_bfloat162*>(o_ptr0 + col0) =
          __floats2bfloat162_rn((o_acc[dt][0] * inv_l0 * vs0) * s_sig0 * g0,
                                (o_acc[dt][1] * inv_l0 * vs1) * s_sig0 * g1);
    }
  }
  if (row1_valid) {
    const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    const float lse1 = (l1 > 0.0f) ? (m1 * kLn2 + logf(l1)) : -INFINITY;
    const float s_sig1 = ReadRelHeadSink(sink_raw, p.sink_per_token, row1_tok, h, lse1);
    const __nv_bfloat16* g_ptr1 =
        gate_raw ? (gate_raw + (static_cast<int64_t>(row1_tok) * 24 + h) * 128) : nullptr;
    __nv_bfloat16* o_ptr1 = attn_out + (static_cast<int64_t>(row1_tok) * 24 + h) * 128;
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
      const int col0 = dt * 8 + 2 * t;
      const float vs0 = kInt8Kv ? s_vs[col0] : 1.0f;
      const float vs1 = kInt8Kv ? s_vs[col0 + 1] : 1.0f;
      const float g0 = g_ptr1 ? (1.0f / (1.0f + expf(-__bfloat162float(__ldg(g_ptr1 + col0))))) : 1.0f;
      const float g1 = g_ptr1 ? (1.0f / (1.0f + expf(-__bfloat162float(__ldg(g_ptr1 + col0 + 1))))) : 1.0f;
      *reinterpret_cast<__nv_bfloat162*>(o_ptr1 + col0) =
          __floats2bfloat162_rn((o_acc[dt][2] * inv_l1 * vs0) * s_sig1 * g0,
                                (o_acc[dt][3] * inv_l1 * vs1) * s_sig1 * g1);
    }
  }
}

size_t RelAlign256(size_t v) {
  return (v + 255u) & ~size_t{255u};
}

int ChooseRelDecodeSplits(const RelPagedAttentionParams& p) {
  const int eff_kv = (p.local_window_size > 0)
                         ? std::min(p.max_kv_len_bound, p.local_window_size + p.max_query_len_bound)
                         : p.max_kv_len_bound;
  if (eff_kv <= 64) return 1;
  const int base_ctas = (p.max_query_len_bound > 1)
                            ? std::max(1, p.batch_size * p.kv_num_heads)
                            : std::max(1, p.num_tokens * p.kv_num_heads);
  const int splits_per_wave = std::max(1, p.sm_count / base_ctas);
  const bool extra_wave = eff_kv >= 16384 &&
                          (p.kv_type == RelKvType::kBf16 || p.kv_type == RelKvType::kK8V4 ||
                           p.kv_type == RelKvType::kNvfp4G16);
  const int target_splits = std::max(1, (p.sm_count * (extra_wave ? 4 : 3)) / base_ctas);
  const int max_by_len = (eff_kv + 63) / 64;
  int raw = std::clamp(std::min(target_splits, max_by_len), 1, 64);
  if (raw > splits_per_wave) {
    const int waves = raw / splits_per_wave;
    const int rem = raw - waves * splits_per_wave;
    if (rem > 0 && rem < (splits_per_wave + 1) / 2) {
      raw = waves * splits_per_wave;
    }
  }
  return raw;
}

}  // namespace

Status GetPagedAttentionBf16TcSupport(int device_id, bool& supported) {
  int previous_device = -1;
  CUDA_RETURN_IF_ERROR(cudaGetDevice(&previous_device));
  auto restore_device = gsl::finally([previous_device, device_id]() {
    if (previous_device != device_id) {
      ORT_IGNORE_RETURN_VALUE(CUDA_CALL(cudaSetDevice(previous_device)));
    }
  });
  if (previous_device != device_id) {
    CUDA_RETURN_IF_ERROR(cudaSetDevice(device_id));
  }
  cudaFuncAttributes attributes{};
  CUDA_RETURN_IF_ERROR(cudaFuncGetAttributes(&attributes, PagedDecodeGroupedTcInt8H128Kernel));
  supported = attributes.ptxVersion >= 80;
  return Status::OK();
}

size_t GetRelPagedAttentionWorkspaceBytes(const RelPagedAttentionParams& p, bool prepared) {
  const size_t q_bytes = prepared ? 0 : RelAlign256(static_cast<size_t>(p.num_tokens) * 24 * 128 * sizeof(__nv_bfloat16));
  const size_t r_bytes = prepared ? 0 : RelAlign256(static_cast<size_t>(p.num_tokens) * 24 * 16 * sizeof(float));
  if (p.max_query_len_bound <= 16) {
    size_t split_bytes = 0;
    const int splits = ChooseRelDecodeSplits(p);
    if (splits > 1) {
      split_bytes += RelAlign256(static_cast<size_t>(splits) * p.num_tokens * 24 * 128 * sizeof(float));
      split_bytes += RelAlign256(static_cast<size_t>(splits) * p.num_tokens * 24 * sizeof(float));
    }
    return q_bytes + r_bytes + split_bytes;
  }
  return q_bytes + r_bytes;
}

Status PrepareRelPagedAttentionQkv(
    cudaStream_t stream, const void* q, const void* k, const void* v, const void* r,
    const float* q_clip_scale, const float* r_clip_scale, const int64_t* position_ids,
    const int32_t* cu_seqlens, const int32_t* past_seqlens, const int32_t* block_table,
    const RelPagedAttentionParams& p, void* q_prepared, void* k_prepared, void* v_prepared,
    float* r_prepared) {
  RelAttnPrologueKernel<RelKvType::kBf16, true><<<dim3(p.num_tokens, 8), 128, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(q), static_cast<const __nv_bfloat16*>(k),
      static_cast<const __nv_bfloat16*>(v), static_cast<const __nv_bfloat16*>(r),
      q_clip_scale, r_clip_scale, position_ids, cu_seqlens, past_seqlens, nullptr, block_table,
      static_cast<__nv_bfloat16*>(q_prepared), r_prepared, k_prepared, v_prepared,
      nullptr, nullptr, p);
  return CUDA_CALL(cudaGetLastError());
}

Status PrepareRelPagedAttentionDynamicKv(
    cudaStream_t stream, const void* q, const void* k, const void* v, const void* r,
    const float* q_clip_scale, const float* r_clip_scale, const int64_t* position_ids,
    const int32_t* cu_seqlens, const int32_t* past_seqlens, const int32_t* block_table,
    const int32_t* seq_valid, const RelPagedAttentionParams& p, bool rotate_k, bool rotate_v,
    void* q_prepared, float* r_prepared, void* key_cache, void* value_cache, int32_t* err_flag) {
  ORT_RETURN_IF_NOT(p.k_dynamic_scale != nullptr && p.v_dynamic_scale != nullptr,
                    "Fused dynamic KV prologue requires K and V scale planes.");
  if (p.num_tokens <= 0) return Status::OK();
  const dim3 grid(p.num_tokens, 8);
  auto* k_side = const_cast<void*>(p.k_dynamic_scale);
  auto* v_side = const_cast<void*>(p.v_dynamic_scale);
#define ORT_REL_DYNAMIC_PROLOGUE(TYPE)                                                                         \
  RelAttnDynamicKvPrologueKernel<TYPE><<<grid, 128, 0, stream>>>(                                              \
      static_cast<const __nv_bfloat16*>(q), static_cast<const __nv_bfloat16*>(k),                              \
      static_cast<const __nv_bfloat16*>(v), static_cast<const __nv_bfloat16*>(r), q_clip_scale, r_clip_scale,  \
      position_ids, cu_seqlens, past_seqlens, block_table, seq_valid, static_cast<__nv_bfloat16*>(q_prepared), \
      r_prepared, key_cache, value_cache, k_side, v_side, err_flag, rotate_k, rotate_v, p)
  if (p.kv_type == RelKvType::kInt8G64) {
    ORT_REL_DYNAMIC_PROLOGUE(RelKvType::kInt8G64);
  } else if (p.kv_type == RelKvType::kK8V4) {
    ORT_REL_DYNAMIC_PROLOGUE(RelKvType::kK8V4);
  } else if (p.kv_type == RelKvType::kFp8PerTokenHead) {
    ORT_REL_DYNAMIC_PROLOGUE(RelKvType::kFp8PerTokenHead);
  } else if (p.kv_type == RelKvType::kInt8PerTokenHead) {
    ORT_REL_DYNAMIC_PROLOGUE(RelKvType::kInt8PerTokenHead);
  } else if (p.kv_type == RelKvType::kNvfp4G16) {
    ORT_REL_DYNAMIC_PROLOGUE(RelKvType::kNvfp4G16);
  } else {
    return ORT_MAKE_STATUS(ONNXRUNTIME, NOT_IMPLEMENTED, "Unsupported fused dynamic KV prologue format.");
  }
#undef ORT_REL_DYNAMIC_PROLOGUE
  return CUDA_CALL(cudaGetLastError());
}

Status LaunchRelDynamicKvEpilogue(
    cudaStream_t stream, void* attn_out, const void* gate, const int32_t* cu_seqlens, const int32_t* seq_valid,
    int batch_size, int num_tokens, bool rotate_v, const int32_t* err_flag, int32_t* host_err_flag) {
  if (num_tokens <= 0) return Status::OK();
  constexpr int kWarpsPerBlock = 8;
  const int64_t units = static_cast<int64_t>(num_tokens) * 24;
  const int blocks = static_cast<int>((units + kWarpsPerBlock - 1) / kWarpsPerBlock);
  RelDynamicKvEpilogueKernel<<<blocks, kWarpsPerBlock * 32, 0, stream>>>(
      static_cast<__nv_bfloat16*>(attn_out), static_cast<const __nv_bfloat16*>(gate), cu_seqlens, seq_valid,
      batch_size, num_tokens, rotate_v, err_flag, host_err_flag);
  return CUDA_CALL(cudaGetLastError());
}

template <RelKvType kKvType>
Status LaunchRelPagedAttentionPreparedTyped(
    cudaStream_t stream,
    const __nv_bfloat16* q_prep,
    const float* r_prep,
    const void* gate_raw,
    const void* sink_raw,
    const float* rel_bias,
    const void* key_cache,
    const void* value_cache,
    const float* k_scale,
    const float* v_scale,
    const int32_t* cu_seqlens,
    const int32_t* past_seqlens,
    const int32_t* sequence_validity,
    const int32_t* block_table,
    const RelPagedAttentionParams& p,
    void* workspace,
    void* attn_out) {
  constexpr bool kInt8Kv = (kKvType == RelKvType::kInt8);
  const float* ks = kInt8Kv ? k_scale : nullptr;
  const float* vs = kInt8Kv ? v_scale : nullptr;

  uint8_t* ws = static_cast<uint8_t*>(workspace);
  // Zero-initialize output so any malformed sequence metadata yields documented zero output instead of stale data.
  CUDA_RETURN_IF_ERROR(
      cudaMemsetAsync(attn_out, 0, static_cast<size_t>(p.num_tokens) * 24 * 128 * sizeof(__nv_bfloat16), stream));

  if (p.max_query_len_bound <= 16) {
    const int num_splits = ChooseRelDecodeSplits(p);
    float* part_out = nullptr;
    float* part_lse = nullptr;
    if (num_splits > 1) {
      part_out = reinterpret_cast<float*>(ws);
      ws += RelAlign256(static_cast<size_t>(num_splits) * p.num_tokens * 24 * 128 * sizeof(float));
      part_lse = reinterpret_cast<float*>(ws);
    }
    if (p.max_query_len_bound <= 1) {
      const dim3 grid(static_cast<unsigned int>(p.num_tokens), 8u, static_cast<unsigned int>(num_splits));
      RelDecodeSplitKvKernel<kKvType><<<grid, 128, 0, stream>>>(
          q_prep, r_prep, rel_bias, key_cache, value_cache, ks, vs,
          static_cast<const __nv_bfloat16*>(gate_raw), static_cast<const __nv_bfloat16*>(sink_raw),
          cu_seqlens, past_seqlens, block_table, p, num_splits, part_out, part_lse,
          static_cast<__nv_bfloat16*>(attn_out));
    } else {
      const dim3 grid(static_cast<unsigned int>(p.batch_size), 8u, static_cast<unsigned int>(num_splits));
      RelVerifyTcSplitKvKernel<kKvType><<<grid, 128, 0, stream>>>(
          q_prep, r_prep, rel_bias, key_cache, value_cache, ks, vs,
          static_cast<const __nv_bfloat16*>(gate_raw), static_cast<const __nv_bfloat16*>(sink_raw),
          cu_seqlens, past_seqlens, block_table, p, num_splits, part_out, part_lse,
          static_cast<__nv_bfloat16*>(attn_out));
    }
    CUDA_RETURN_IF_ERROR(cudaGetLastError());

    if (num_splits > 1) {
      RelDecodeCombineKernel<<<static_cast<unsigned int>(p.num_tokens * 24), 128, 0, stream>>>(
          part_out, part_lse,
          static_cast<const __nv_bfloat16*>(gate_raw),
          static_cast<const __nv_bfloat16*>(sink_raw),
          cu_seqlens, past_seqlens,
          static_cast<__nv_bfloat16*>(attn_out),
          p.batch_size, p.num_tokens, p.max_blocks_per_seq, p.block_size, num_splits, p.sink_per_token);
      CUDA_RETURN_IF_ERROR(cudaGetLastError());
    }
  } else if (p.max_query_len_bound >= 64) {
    constexpr size_t kSmemBytes64 = sizeof(RelPrefill64Smem<kKvType>);
    static thread_local int configured_dev = -1;
    static thread_local bool supports_smem64 = false;
    int cur_dev = 0;
    CUDA_RETURN_IF_ERROR(cudaGetDevice(&cur_dev));
    if (configured_dev != cur_dev) {
      int max_optin = 0;
      CUDA_RETURN_IF_ERROR(cudaDeviceGetAttribute(&max_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, cur_dev));
      if (static_cast<size_t>(max_optin) >= kSmemBytes64) {
        supports_smem64 =
            (cudaFuncSetAttribute(RelPrefillTcKernel<kKvType, 64>,
                                  cudaFuncAttributeMaxDynamicSharedMemorySize,
                                  static_cast<int>(kSmemBytes64)) == cudaSuccess);
        if (!supports_smem64) {
          static_cast<void>(cudaGetLastError());
        }
      } else {
        supports_smem64 = false;
      }
      configured_dev = cur_dev;
    }
    if (supports_smem64) {
      const dim3 grid(static_cast<unsigned int>((p.max_query_len_bound + 63) / 64),
                      8u,
                      static_cast<unsigned int>(p.batch_size));
      RelPrefillTcKernel<kKvType, 64><<<grid, 384, kSmemBytes64, stream>>>(
          q_prep, key_cache, value_cache, ks, vs, r_prep, rel_bias,
          static_cast<const __nv_bfloat16*>(gate_raw), static_cast<const __nv_bfloat16*>(sink_raw),
          cu_seqlens, past_seqlens, block_table, p, static_cast<__nv_bfloat16*>(attn_out));
    } else {
      const dim3 grid(static_cast<unsigned int>((p.max_query_len_bound + 31) / 32),
                      8u,
                      static_cast<unsigned int>(p.batch_size));
      RelPrefillTcKernel<kKvType, 32><<<grid, 192, 0, stream>>>(
          q_prep, key_cache, value_cache, ks, vs, r_prep, rel_bias,
          static_cast<const __nv_bfloat16*>(gate_raw), static_cast<const __nv_bfloat16*>(sink_raw),
          cu_seqlens, past_seqlens, block_table, p, static_cast<__nv_bfloat16*>(attn_out));
    }
    CUDA_RETURN_IF_ERROR(cudaGetLastError());
  } else {
    const dim3 grid(static_cast<unsigned int>((p.max_query_len_bound + 31) / 32),
                    8u,
                    static_cast<unsigned int>(p.batch_size));
    RelPrefillTcKernel<kKvType, 32><<<grid, 192, 0, stream>>>(
        q_prep, key_cache, value_cache, ks, vs, r_prep, rel_bias,
        static_cast<const __nv_bfloat16*>(gate_raw), static_cast<const __nv_bfloat16*>(sink_raw),
        cu_seqlens, past_seqlens, block_table, p, static_cast<__nv_bfloat16*>(attn_out));
    CUDA_RETURN_IF_ERROR(cudaGetLastError());
  }
  if (sequence_validity != nullptr) {
    return LaunchMaskInvalidSequenceOutputs(
        static_cast<__nv_bfloat16*>(attn_out), sequence_validity, cu_seqlens,
        p.batch_size, p.num_heads * p.head_dim, stream);
  }
  return Status::OK();
}

Status LaunchRelPagedAttentionPreparedCuda(
    cudaStream_t stream, const void* q_prepared, const float* r_prepared, const float* rel_bias,
    const void* sink, const void* key_cache, const void* value_cache,
    const int32_t* cu_seqlens, const int32_t* past_seqlens, const int32_t* block_table,
    const RelPagedAttentionParams& p, void* workspace, void* attn_out) {
  ORT_RETURN_IF_NOT(RelUsesDynamicKvScales(p.kv_type) && p.k_dynamic_scale && p.v_dynamic_scale,
                    "Prepared relative attention requires a supported dynamic KV format and its scales.");
  if (p.kv_type == RelKvType::kInt8G64) {
    return LaunchRelPagedAttentionPreparedTyped<RelKvType::kInt8G64>(
        stream, static_cast<const __nv_bfloat16*>(q_prepared), r_prepared, nullptr, sink, rel_bias,
        key_cache, value_cache, nullptr, nullptr, cu_seqlens, past_seqlens, nullptr, block_table, p, workspace,
        attn_out);
  }
  if (p.kv_type == RelKvType::kFp8PerTokenHead) {
    return LaunchRelPagedAttentionPreparedTyped<RelKvType::kFp8PerTokenHead>(
        stream, static_cast<const __nv_bfloat16*>(q_prepared), r_prepared, nullptr, sink, rel_bias,
        key_cache, value_cache, nullptr, nullptr, cu_seqlens, past_seqlens, nullptr, block_table, p, workspace,
        attn_out);
  }
  if (p.kv_type == RelKvType::kInt8PerTokenHead) {
    return LaunchRelPagedAttentionPreparedTyped<RelKvType::kInt8PerTokenHead>(
        stream, static_cast<const __nv_bfloat16*>(q_prepared), r_prepared, nullptr, sink, rel_bias,
        key_cache, value_cache, nullptr, nullptr, cu_seqlens, past_seqlens, nullptr, block_table, p, workspace,
        attn_out);
  }
  if (p.kv_type == RelKvType::kNvfp4G16) {
    return LaunchRelPagedAttentionPreparedTyped<RelKvType::kNvfp4G16>(
        stream, static_cast<const __nv_bfloat16*>(q_prepared), r_prepared, nullptr, sink, rel_bias,
        key_cache, value_cache, nullptr, nullptr, cu_seqlens, past_seqlens, nullptr, block_table, p, workspace,
        attn_out);
  }
  return LaunchRelPagedAttentionPreparedTyped<RelKvType::kK8V4>(
      stream, static_cast<const __nv_bfloat16*>(q_prepared), r_prepared, nullptr, sink, rel_bias,
      key_cache, value_cache, nullptr, nullptr, cu_seqlens, past_seqlens, nullptr, block_table, p, workspace,
      attn_out);
}

template <RelKvType kKvType>
Status LaunchRelPagedAttentionTyped(
    cudaStream_t stream, const void* q_raw, const void* k_in, const void* v_in, const void* r_raw,
    const void* gate_raw, const void* sink_raw, const float* q_clip_scale, const float* r_clip_scale,
    const float* rel_bias, const int64_t* position_ids, void* key_cache, void* value_cache,
    const float* k_scale, const float* v_scale,
    const int32_t* cu_seqlens, const int32_t* past_seqlens, const int32_t* sequence_validity,
    const int32_t* block_table, const RelPagedAttentionParams& p, void* workspace, void* attn_out) {
  uint8_t* ws = static_cast<uint8_t*>(workspace);
  auto* q_prep = reinterpret_cast<__nv_bfloat16*>(ws);
  ws += RelAlign256(static_cast<size_t>(p.num_tokens) * 24 * 128 * sizeof(__nv_bfloat16));
  auto* r_prep = reinterpret_cast<float*>(ws);
  ws += RelAlign256(static_cast<size_t>(p.num_tokens) * 24 * 16 * sizeof(float));
  RelAttnPrologueKernel<kKvType><<<dim3(p.num_tokens, 8), 128, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(q_raw), static_cast<const __nv_bfloat16*>(k_in),
      static_cast<const __nv_bfloat16*>(v_in), static_cast<const __nv_bfloat16*>(r_raw),
      q_clip_scale, r_clip_scale, position_ids, cu_seqlens, past_seqlens, sequence_validity, block_table,
      q_prep, r_prep, key_cache, value_cache, k_scale, v_scale, p);
  CUDA_RETURN_IF_ERROR(cudaGetLastError());
  return LaunchRelPagedAttentionPreparedTyped<kKvType>(
      stream, q_prep, r_prep, gate_raw, sink_raw, rel_bias, key_cache, value_cache, k_scale, v_scale,
      cu_seqlens, past_seqlens, sequence_validity, block_table, p, ws, attn_out);
}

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
    void* attn_out) {
  switch (p.kv_type) {
    case RelKvType::kK8V4:
    case RelKvType::kInt8G64:
    case RelKvType::kFp8PerTokenHead:
    case RelKvType::kInt8PerTokenHead:
    case RelKvType::kNvfp4G16:
      return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                             "Dynamic KV formats require prepared relative attention inputs.");
    case RelKvType::kInt8:
      return LaunchRelPagedAttentionTyped<RelKvType::kInt8>(
          stream, q_raw, k_in, v_in, r_raw, gate_raw, sink_raw, q_clip_scale, r_clip_scale, rel_pos_table, position_ids,
          key_cache, value_cache, k_scale, v_scale, cu_seqlens, past_seqlens, sequence_validity, block_table, p,
          workspace, attn_out);
    case RelKvType::kFp16:
      return LaunchRelPagedAttentionTyped<RelKvType::kFp16>(
          stream, q_raw, k_in, v_in, r_raw, gate_raw, sink_raw, q_clip_scale, r_clip_scale, rel_pos_table, position_ids,
          key_cache, value_cache, k_scale, v_scale, cu_seqlens, past_seqlens, sequence_validity, block_table, p,
          workspace, attn_out);
    case RelKvType::kBf16:
    default:
      return LaunchRelPagedAttentionTyped<RelKvType::kBf16>(
          stream, q_raw, k_in, v_in, r_raw, gate_raw, sink_raw, q_clip_scale, r_clip_scale, rel_pos_table, position_ids,
          key_cache, value_cache, k_scale, v_scale, cu_seqlens, past_seqlens, sequence_validity, block_table, p,
          workspace, attn_out);
  }
}

}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
