// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "contrib_ops/cuda/bert/sparse_paged_attention_impl.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cfloat>
#include <type_traits>

#include "contrib_ops/cuda/bert/paged_attention_impl.h"
#include "core/framework/stream_handles.h"
#include "core/providers/cuda/shared_inc/cuda_call.h"

namespace onnxruntime {
namespace contrib {
namespace cuda {

template <typename TCACHE>
__device__ __forceinline__ float SparseCacheValue(TCACHE value, const float* scale,
                                                  int scale_index, bool per_channel) {
  float result = static_cast<float>(value);
  if constexpr (std::is_same<TCACHE, int8_t>::value) {
    result *= scale == nullptr ? 1.0f : scale[per_channel ? scale_index : 0];
  }
  return result;
}

template <typename T>
__device__ __forceinline__ float SparseActivationValue(T value) {
  return static_cast<float>(value);
}

constexpr int kSparsePagedAttentionThreads = 128;
constexpr int kSparsePagedAttentionTile = 128;
constexpr int kSparsePagedAttentionMaxSplits = 32;
constexpr int64_t kSparsePagedAttentionDirectCandidate = int64_t{1} << 62;

__host__ __device__ __forceinline__ int SparsePagedAttentionChannelGroups(const int head_size) {
  return head_size >= kSparsePagedAttentionThreads ? 1 : (kSparsePagedAttentionThreads / head_size);
}

template <typename T, typename TCACHE>
__global__ void SparsePagedAttentionSplitKernel(
    const T* query, const T* current_key, const T* current_value,
    const TCACHE* key_cache, const TCACHE* value_cache,
    const float* k_scale, const float* v_scale, const int* cumulative_seqlens_q,
    const int* past_seqlens, const int* block_table, const int* slot_mapping, const int* selected_indices,
    const int* selected_counts, const T* auxiliary_key, const T* auxiliary_value,
    const int* auxiliary_lengths, float* partial_out, float* partial_max,
    float* partial_sum, T* output, const T* head_sink, int batch_size,
    int token_count, int num_heads, int kv_num_heads, int head_size, int block_size,
    int num_blocks, int max_num_blocks_per_seq, int max_selected_entries,
    int auxiliary_capacity, int auxiliary_num_heads, int current_key_stride,
    int current_value_stride, float scale, float softcap,
    int local_window_size, bool is_causal, bool local_plus_selected,
    bool selected_from_auxiliary, bool auxiliary_kv_shared, bool k_per_channel,
    bool v_per_channel, int num_splits) {
  const int64_t token_head_id = blockIdx.x;
  const int head_id = static_cast<int>(token_head_id % num_heads);
  const int token_id = static_cast<int>(token_head_id / num_heads);
  const int split_id = blockIdx.y;
  const int tid = threadIdx.x;

  int batch_id = 0;
  while (batch_id + 1 < batch_size && token_id >= cumulative_seqlens_q[batch_id + 1]) {
    ++batch_id;
  }
  const int query_index = token_id - cumulative_seqlens_q[batch_id];
  const int query_position = past_seqlens[batch_id] + query_index;
  const int query_length = cumulative_seqlens_q[batch_id + 1] - cumulative_seqlens_q[batch_id];
  const int main_length = past_seqlens[batch_id] + query_length;
  const int kv_head_id = head_id / (num_heads / kv_num_heads);
  const int64_t query_base = (static_cast<int64_t>(token_id) * num_heads + head_id) * head_size;
  const int64_t partial_head_index =
      (static_cast<int64_t>(split_id) * token_count + token_id) * num_heads + head_id;

  extern __shared__ float shared[];
  const int channel_groups = SparsePagedAttentionChannelGroups(head_size);
  const int accumulator_elements = channel_groups * head_size;
  float* query_shared = shared;
  float* logits = query_shared + head_size;
  float* accumulator = logits + kSparsePagedAttentionTile;
  float* reduction = accumulator + accumulator_elements;
  const int candidate_ref_offset =
      (head_size + kSparsePagedAttentionTile + accumulator_elements + kSparsePagedAttentionThreads + 1) & ~1;
  int64_t* candidate_refs = reinterpret_cast<int64_t*>(shared + candidate_ref_offset);
  for (int c = tid; c < head_size; c += kSparsePagedAttentionThreads) {
    query_shared[c] = SparseActivationValue(query[query_base + c]);
  }
  for (int c = tid; c < accumulator_elements; c += kSparsePagedAttentionThreads) {
    accumulator[c] = 0.0f;
  }
  __syncthreads();

  int local_begin = 0;
  int local_end = -1;
  if (local_plus_selected) {
    local_end = is_causal ? query_position : main_length - 1;
    local_begin = local_window_size > 0 ? max(0, query_position - local_window_size + 1) : 0;
  }

  const int selected_count = min(max(selected_counts[token_id], 0), max_selected_entries);
  const int candidate_count = (local_end >= local_begin ? local_end - local_begin + 1 : 0) + selected_count;
  const int local_count = local_end >= local_begin ? local_end - local_begin + 1 : 0;
  const int candidates_per_split = (candidate_count + num_splits - 1) / num_splits;
  const int candidate_begin = split_id * candidates_per_split;
  const int candidate_end = min(candidate_count, candidate_begin + candidates_per_split);

  if (candidate_begin >= candidate_end) {
    if (num_splits == 1) {
      const int64_t output_base = (static_cast<int64_t>(token_id) * num_heads + head_id) * head_size;
      for (int c = tid; c < head_size; c += kSparsePagedAttentionThreads) {
        output[output_base + c] = static_cast<T>(0.0f);
      }
      return;
    }
    if (tid == 0) {
      partial_max[partial_head_index] = -FLT_MAX;
      partial_sum[partial_head_index] = 0.0f;
    }
    return;
  }

  constexpr int kNumWarps = kSparsePagedAttentionThreads / 32;
  const int warp_id = tid / 32;
  const int lane_id = tid % 32;
  float running_max = -FLT_MAX;
  float running_sum = 0.0f;

  for (int tile_begin = candidate_begin; tile_begin < candidate_end; tile_begin += kSparsePagedAttentionTile) {
    const int tile_length = min(kSparsePagedAttentionTile, candidate_end - tile_begin);

    for (int tile_offset = warp_id; tile_offset < tile_length; tile_offset += kNumWarps) {
      const int candidate = tile_begin + tile_offset;
      const bool is_local = candidate < local_count;
      const int selected_slot = candidate - local_count;
      const int logical_position =
          is_local ? local_begin + candidate
                   : selected_indices[static_cast<int64_t>(token_id) * max_selected_entries + selected_slot];
      const bool use_auxiliary = !is_local && selected_from_auxiliary;
      int64_t candidate_ref = -1;

      if (logical_position >= 0 &&
          !(!is_local && !use_auxiliary && local_plus_selected &&
            logical_position >= local_begin && logical_position <= local_end)) {
        if (use_auxiliary) {
          if (auxiliary_lengths != nullptr && logical_position < auxiliary_lengths[batch_id] &&
              logical_position < auxiliary_capacity) {
            candidate_ref = -static_cast<int64_t>(logical_position) - 2;
          }
        } else if (logical_position < main_length && (!is_causal || logical_position <= query_position)) {
          if (logical_position >= past_seqlens[batch_id]) {
            const int current_token = cumulative_seqlens_q[batch_id] + logical_position - past_seqlens[batch_id];
            const int logical_block = logical_position / block_size;
            const int physical_block = logical_block < max_num_blocks_per_seq
                                           ? block_table[static_cast<int64_t>(batch_id) * max_num_blocks_per_seq +
                                                         logical_block]
                                           : -1;
            const int64_t cache_capacity = static_cast<int64_t>(num_blocks) * block_size;
            const int64_t mapped_slot = physical_block >= 0
                                            ? static_cast<int64_t>(physical_block) * block_size +
                                                  logical_position % block_size
                                            : -1;
            const int64_t slot = slot_mapping == nullptr ? mapped_slot : slot_mapping[current_token];
            if (physical_block >= 0 && physical_block < num_blocks) {
              if (slot >= 0 && static_cast<int64_t>(slot) < cache_capacity) {
                if constexpr (std::is_same<TCACHE, int8_t>::value) {
                  // Read back the quantized row so current and past tokens have identical semantics.
                  candidate_ref = slot;
                } else {
                  candidate_ref = kSparsePagedAttentionDirectCandidate + current_token;
                }
              } else if (slot < 0 && mapped_slot >= 0 && mapped_slot < cache_capacity) {
                // A suppressed write can denote a prefix-cache hit; read its logical cache row.
                candidate_ref = mapped_slot;
              }
            }
          } else {
            const int logical_block = logical_position / block_size;
            if (logical_block < max_num_blocks_per_seq) {
              const int physical_block =
                  block_table[static_cast<int64_t>(batch_id) * max_num_blocks_per_seq + logical_block];
              if (physical_block >= 0 && physical_block < num_blocks) {
                candidate_ref = static_cast<int64_t>(physical_block) * block_size + logical_position % block_size;
              }
            }
          }
        }
      }

      float dot = 0.0f;
      if (candidate_ref != -1) {
        const bool candidate_is_auxiliary = candidate_ref < -1;
        const bool candidate_is_direct = candidate_ref >= kSparsePagedAttentionDirectCandidate;
        const int64_t candidate_location = candidate_is_auxiliary
                                               ? -candidate_ref - 2
                                               : (candidate_is_direct
                                                      ? candidate_ref - kSparsePagedAttentionDirectCandidate
                                                      : candidate_ref);
        if (candidate_is_auxiliary) {
          const int auxiliary_head = auxiliary_num_heads == 1 ? 0 : kv_head_id;
          const int64_t auxiliary_base =
              ((static_cast<int64_t>(batch_id) * auxiliary_capacity + candidate_location) *
                   auxiliary_num_heads +
               auxiliary_head) *
              head_size;
          for (int c = lane_id; c < head_size; c += 32) {
            dot += query_shared[c] * SparseActivationValue(auxiliary_key[auxiliary_base + c]);
          }
        } else if (candidate_is_direct) {
          const int64_t current_base = candidate_location * current_key_stride + kv_head_id * head_size;
          for (int c = lane_id; c < head_size; c += 32) {
            dot += query_shared[c] * SparseActivationValue(current_key[current_base + c]);
          }
        } else {
          const int64_t cache_base =
              (candidate_location * kv_num_heads + kv_head_id) * head_size;
          const int scale_base = kv_head_id * head_size;
          for (int c = lane_id; c < head_size; c += 32) {
            dot += query_shared[c] * SparseCacheValue(key_cache[cache_base + c], k_scale,
                                                      scale_base + c, k_per_channel);
          }
        }
      }
#pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1) {
        dot += __shfl_xor_sync(0xFFFFFFFFU, dot, offset);
      }
      if (lane_id == 0) {
        candidate_refs[tile_offset] = candidate_ref;
        const float scaled_dot = dot * scale;
        logits[tile_offset] = candidate_ref == -1
                                  ? -FLT_MAX
                                  : (softcap > 0.0f ? tanhf(scaled_dot / softcap) * softcap : scaled_dot);
      }
    }
    __syncthreads();

    float tile_max = -FLT_MAX;
    for (int index = tid; index < tile_length; index += kSparsePagedAttentionThreads) {
      tile_max = fmaxf(tile_max, logits[index]);
    }
    reduction[tid] = tile_max;
    __syncthreads();
    for (int stride = kSparsePagedAttentionThreads / 2; stride > 0; stride >>= 1) {
      if (tid < stride) {
        reduction[tid] = fmaxf(reduction[tid], reduction[tid + stride]);
      }
      __syncthreads();
    }
    tile_max = reduction[0];
    __syncthreads();
    if (tile_max == -FLT_MAX) {
      continue;
    }

    const float new_max = fmaxf(running_max, tile_max);
    const float old_weight = __expf(running_max - new_max);
    float local_sum = 0.0f;
    for (int index = tid; index < tile_length; index += kSparsePagedAttentionThreads) {
      const float weight = __expf(logits[index] - new_max);
      logits[index] = weight;
      local_sum += weight;
    }
    reduction[tid] = local_sum;
    __syncthreads();
    for (int stride = kSparsePagedAttentionThreads / 2; stride > 0; stride >>= 1) {
      if (tid < stride) {
        reduction[tid] += reduction[tid + stride];
      }
      __syncthreads();
    }
    running_sum = running_sum * old_weight + reduction[0];
    running_max = new_max;
    __syncthreads();

    if (channel_groups == 1) {
      for (int c = tid; c < head_size; c += kSparsePagedAttentionThreads) {
        float value_sum = accumulator[c] * old_weight;
        for (int index = 0; index < tile_length; ++index) {
          const int64_t candidate_ref = candidate_refs[index];
          if (candidate_ref == -1) {
            continue;
          }
          const bool candidate_is_auxiliary = candidate_ref < -1;
          const bool candidate_is_direct = candidate_ref >= kSparsePagedAttentionDirectCandidate;
          const int64_t candidate_location = candidate_is_auxiliary
                                                 ? -candidate_ref - 2
                                                 : (candidate_is_direct
                                                        ? candidate_ref - kSparsePagedAttentionDirectCandidate
                                                        : candidate_ref);
          if (candidate_is_auxiliary) {
            const int auxiliary_head = auxiliary_num_heads == 1 ? 0 : kv_head_id;
            const int64_t auxiliary_base =
                ((static_cast<int64_t>(batch_id) * auxiliary_capacity + candidate_location) *
                     auxiliary_num_heads +
                 auxiliary_head) *
                head_size;
            const T* auxiliary_row = auxiliary_kv_shared ? auxiliary_key + auxiliary_base
                                                         : auxiliary_value + auxiliary_base;
            value_sum += logits[index] * SparseActivationValue(auxiliary_row[c]);
          } else if (candidate_is_direct) {
            const int64_t current_base = candidate_location * current_value_stride + kv_head_id * head_size;
            value_sum += logits[index] * SparseActivationValue(current_value[current_base + c]);
          } else {
            const int64_t cache_base =
                (candidate_location * kv_num_heads + kv_head_id) * head_size;
            value_sum += logits[index] * SparseCacheValue(value_cache[cache_base + c], v_scale,
                                                          kv_head_id * head_size + c, v_per_channel);
          }
        }
        accumulator[c] = value_sum;
      }
    } else if (tid < accumulator_elements) {
      const int group = tid / head_size;
      const int c = tid - group * head_size;
      float value_sum = accumulator[tid] * old_weight;
      for (int index = group; index < tile_length; index += channel_groups) {
        const int64_t candidate_ref = candidate_refs[index];
        if (candidate_ref == -1) {
          continue;
        }
        const bool candidate_is_auxiliary = candidate_ref < -1;
        const bool candidate_is_direct = candidate_ref >= kSparsePagedAttentionDirectCandidate;
        const int64_t candidate_location = candidate_is_auxiliary
                                               ? -candidate_ref - 2
                                               : (candidate_is_direct
                                                      ? candidate_ref - kSparsePagedAttentionDirectCandidate
                                                      : candidate_ref);
        if (candidate_is_auxiliary) {
          const int auxiliary_head = auxiliary_num_heads == 1 ? 0 : kv_head_id;
          const int64_t auxiliary_base =
              ((static_cast<int64_t>(batch_id) * auxiliary_capacity + candidate_location) *
                   auxiliary_num_heads +
               auxiliary_head) *
              head_size;
          const T* auxiliary_row = auxiliary_kv_shared ? auxiliary_key + auxiliary_base
                                                       : auxiliary_value + auxiliary_base;
          value_sum += logits[index] * SparseActivationValue(auxiliary_row[c]);
        } else if (candidate_is_direct) {
          const int64_t current_base = candidate_location * current_value_stride + kv_head_id * head_size;
          value_sum += logits[index] * SparseActivationValue(current_value[current_base + c]);
        } else {
          const int64_t cache_base =
              (candidate_location * kv_num_heads + kv_head_id) * head_size;
          value_sum += logits[index] * SparseCacheValue(value_cache[cache_base + c], v_scale,
                                                        kv_head_id * head_size + c, v_per_channel);
        }
      }
      accumulator[tid] = value_sum;
    }
    __syncthreads();
  }

  const int64_t output_base = num_splits == 1
                                  ? (static_cast<int64_t>(token_id) * num_heads + head_id) * head_size
                                  : partial_head_index * head_size;
  float inverse_sum = 1.0f;
  if (num_splits == 1) {
    const float final_max = head_sink == nullptr ? running_max : fmaxf(running_max, SparseActivationValue(head_sink[head_id]));
    const float final_sum = running_sum * __expf(running_max - final_max) +
                            (head_sink == nullptr ? 0.0f : __expf(SparseActivationValue(head_sink[head_id]) - final_max));
    inverse_sum = final_sum > 0.0f ? __expf(running_max - final_max) / final_sum : 0.0f;
  }
  for (int c = tid; c < head_size; c += kSparsePagedAttentionThreads) {
    float value_sum = 0.0f;
    for (int group = 0; group < channel_groups; ++group) {
      value_sum += accumulator[group * head_size + c];
    }
    if (num_splits == 1) {
      output[output_base + c] = static_cast<T>(value_sum * inverse_sum);
    } else {
      partial_out[output_base + c] = value_sum;
    }
  }
  if (num_splits > 1 && tid == 0) {
    partial_max[partial_head_index] = running_max;
    partial_sum[partial_head_index] = running_sum;
  }
}

template <typename T>
__global__ void SparsePagedAttentionReduceKernel(
    T* output, const float* partial_out, const float* partial_max,
    const float* partial_sum, const T* head_sink, int token_count,
    int num_heads, int head_size, int num_splits) {
  __shared__ float weights[kSparsePagedAttentionMaxSplits];
  __shared__ float maxima[kSparsePagedAttentionMaxSplits];
  __shared__ float sums[kSparsePagedAttentionMaxSplits];
  const int64_t token_head_id = blockIdx.x;
  const int head_id = static_cast<int>(token_head_id % num_heads);
  const int token_id = static_cast<int>(token_head_id / num_heads);
  const int tid = threadIdx.x;

  if (tid < num_splits) {
    const int64_t index = (static_cast<int64_t>(tid) * token_count + token_id) * num_heads + head_id;
    maxima[tid] = partial_max[index];
    sums[tid] = partial_sum[index];
  }
  __syncthreads();

  float final_max = head_sink == nullptr ? -FLT_MAX : SparseActivationValue(head_sink[head_id]);
  for (int split = 0; split < num_splits; ++split) {
    if (sums[split] > 0.0f) {
      final_max = fmaxf(final_max, maxima[split]);
    }
  }

  float final_sum = head_sink == nullptr ? 0.0f : __expf(SparseActivationValue(head_sink[head_id]) - final_max);
  for (int split = 0; split < num_splits; ++split) {
    const float weight = sums[split] > 0.0f ? __expf(maxima[split] - final_max) : 0.0f;
    if (tid == 0) {
      weights[split] = weight;
    }
    final_sum += sums[split] * weight;
  }
  __syncthreads();

  const int64_t output_base = (static_cast<int64_t>(token_id) * num_heads + head_id) * head_size;
  const float inverse_sum = final_sum > 0.0f ? 1.0f / final_sum : 0.0f;
  const int64_t split_stride = static_cast<int64_t>(token_count) * num_heads * head_size;
  const float* head_partials = partial_out + (static_cast<int64_t>(token_id) * num_heads + head_id) * head_size;
  // blockIdx.y selects a slice of kSparsePagedAttentionThreads channels, one channel per thread.
  const int c = static_cast<int>(blockIdx.y) * kSparsePagedAttentionThreads + tid;
  if (c < head_size) {
    float value_sum = 0.0f;
    // Empty splits leave their partial rows unwritten, so load unconditionally (letting the loads overlap) and
    // select on the weight instead of multiplying possibly non-finite garbage.
#pragma unroll 16
    for (int split = 0; split < num_splits; ++split) {
      const float weight = weights[split];
      const float partial = head_partials[split * split_stride + c];
      value_sum += weight > 0.0f ? partial * weight : 0.0f;
    }
    output[output_base + c] = static_cast<T>(value_sum * inverse_sum);
  }
}

// ---------------------------------------------------------------------------------------------------------------
// Tensor-core path for selected-only MQA/GQA groups of 16 query heads per KV head with 16-bit K/V caches.
// One block owns one (token, split, kv head); the group's 16 heads form the M dimension of mma.m16n8k16, so every
// selected K/V row is read once per group instead of once per head. Tiles of kMqaTileKeys rows are gathered with
// cp.async (masked rows are zero-filled), S = Q K^T and O += P V run on tensor cores with FP32 accumulation, and the
// online softmax state is shared across the warps through shared memory. Partial results use the same layout as
// SparsePagedAttentionSplitKernel, so SparsePagedAttentionReduceKernel combines the splits.
constexpr int kMqaGroupHeads = 16;
constexpr int kMqaTileKeys = 32;
constexpr int kMqaWarps = 4;
constexpr int kMqaThreads = kMqaWarps * 32;
constexpr int kMqaRowPad = 8;  // 16 bytes of row padding keeps ldmatrix rows on distinct banks
constexpr int kMqaHeadSize = 256;

template <int kHeadSize>
constexpr size_t SparseMqaSharedBytes() {
  return (2 * static_cast<size_t>(kMqaTileKeys) * (kHeadSize + kMqaRowPad) +
          static_cast<size_t>(kMqaGroupHeads) * (kMqaTileKeys + kMqaRowPad)) *
             sizeof(uint16_t) +
         2 * static_cast<size_t>(kMqaWarps) * kMqaGroupHeads * sizeof(float) +
         2 * static_cast<size_t>(kMqaTileKeys) * sizeof(const void*);
}

__device__ __forceinline__ void MqaCpAsync16(void* shared_dst, const void* global_src, bool valid) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const unsigned dst = static_cast<unsigned>(__cvta_generic_to_shared(shared_dst));
  const int src_bytes = valid ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(global_src), "r"(src_bytes));
#endif
}

__device__ __forceinline__ void MqaCpAsyncWaitAll() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.wait_all;\n" ::);
#endif
}

__device__ __forceinline__ void MqaLdMatrixX4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(p));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(address));
#endif
}

__device__ __forceinline__ void MqaLdMatrixX4Trans(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
                                                   const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(p));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(address));
#endif
}

template <bool kBf16>
__device__ __forceinline__ void MqaMma(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  if constexpr (kBf16) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
        "{%0, %1, %2, %3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
  } else {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
        "{%0, %1, %2, %3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
  }
#endif
}

template <bool kBf16>
__device__ __forceinline__ uint32_t MqaPack(float lo, float hi) {
  if constexpr (kBf16) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&v);
  } else {
    const half2 v = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&v);
  }
}

template <bool kBf16>
__device__ __forceinline__ float2 MqaUnpack(uint32_t bits) {
  if constexpr (kBf16) {
    return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bits));
  } else {
    return __half22float2(*reinterpret_cast<const half2*>(&bits));
  }
}

// An int8 cache (PER_TENSOR / PER_CHANNEL scales) is read back for current tokens too, as in the split kernel. Its
// key scale is folded into the query fragments and its value scale applied to O, so the int8 tiles convert exactly to
// the 16-bit operands of the same mma path.
template <typename T, typename TCACHE, int kHeadSize>
__global__ void __launch_bounds__(kMqaThreads) SparsePagedAttentionMqaKernel(
    const T* __restrict__ query, const T* __restrict__ current_key, const T* __restrict__ current_value,
    const TCACHE* __restrict__ key_cache, const TCACHE* __restrict__ value_cache, const float* __restrict__ k_scale,
    const float* __restrict__ v_scale, bool k_per_channel, bool v_per_channel,
    const int* __restrict__ cumulative_seqlens_q,
    const int* __restrict__ past_seqlens, const int* __restrict__ block_table, const int* __restrict__ slot_mapping,
    const int* __restrict__ selected_indices, const int* __restrict__ selected_counts,
    float* __restrict__ partial_out, float* __restrict__ partial_max, float* __restrict__ partial_sum,
    T* __restrict__ output, int batch_size, int token_count, int num_heads, int kv_num_heads, int block_size,
    int num_blocks, int max_num_blocks_per_seq, int max_selected_entries, int current_key_stride,
    int current_value_stride, float scale, bool is_causal, int num_splits) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr bool kBf16 = !std::is_same<T, half>::value;
  constexpr bool kInt8 = std::is_same<TCACHE, int8_t>::value;
  constexpr int kRowBytes = kHeadSize * static_cast<int>(sizeof(TCACHE));
  constexpr int kKSteps = kHeadSize / 16;
  constexpr int kWarpCols = kHeadSize / kMqaWarps;
  constexpr int kNTiles = kWarpCols / 8;
  constexpr int kRowStride = kHeadSize + kMqaRowPad;
  constexpr int kPStride = kMqaTileKeys + kMqaRowPad;
  constexpr int kChunks = kHeadSize / 8;
  static_assert(kHeadSize % 64 == 0 && kKSteps % 2 == 0 && kNTiles % 2 == 0, "unsupported head size");
  static_assert(kMqaTileKeys == kMqaWarps * 8 && kMqaTileKeys % 16 == 0, "each warp scores one 8-key n tile");

  extern __shared__ __align__(16) unsigned char mqa_shared[];
  uint16_t* k_tile = reinterpret_cast<uint16_t*>(mqa_shared);
  uint16_t* v_tile = k_tile + kMqaTileKeys * kRowStride;
  uint16_t* p_tile = v_tile + kMqaTileKeys * kRowStride;
  float* red_max = reinterpret_cast<float*>(p_tile + kMqaGroupHeads * kPStride);
  float* red_sum = red_max + kMqaWarps * kMqaGroupHeads;
  const unsigned char** k_rows = reinterpret_cast<const unsigned char**>(red_sum + kMqaWarps * kMqaGroupHeads);
  const unsigned char** v_rows = k_rows + kMqaTileKeys;

  const int token_id = static_cast<int>(blockIdx.x);
  const int split_id = static_cast<int>(blockIdx.y);
  const int kv_head_id = static_cast<int>(blockIdx.z);
  const int head0 = kv_head_id * kMqaGroupHeads;
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int g = lane >> 2;
  const int t4 = lane & 3;

  int batch_id = 0;
  while (batch_id + 1 < batch_size && token_id >= cumulative_seqlens_q[batch_id + 1]) {
    ++batch_id;
  }
  const int past = past_seqlens[batch_id];
  const int query_position = past + token_id - cumulative_seqlens_q[batch_id];
  const int main_length = past + cumulative_seqlens_q[batch_id + 1] - cumulative_seqlens_q[batch_id];

  const int selected_count = min(max(selected_counts[token_id], 0), max_selected_entries);
  int per_split = (selected_count + num_splits - 1) / num_splits;
  per_split = (per_split + kMqaTileKeys - 1) / kMqaTileKeys * kMqaTileKeys;
  const int begin = split_id * per_split;
  const int end = min(selected_count, begin + per_split);

  const int64_t partial_lo = (static_cast<int64_t>(split_id) * token_count + token_id) * num_heads + head0 + g;
  const int64_t partial_hi = partial_lo + 8;
  if (begin >= end) {
    if (num_splits == 1) {
      uint16_t* out = reinterpret_cast<uint16_t*>(output) +
                      (static_cast<int64_t>(token_id) * num_heads + head0) * kHeadSize;
      for (int i = tid; i < kMqaGroupHeads * kHeadSize; i += kMqaThreads) {
        out[i] = 0;
      }
    } else if (warp == 0 && t4 == 0) {
      partial_max[partial_lo] = -FLT_MAX;
      partial_sum[partial_lo] = 0.0f;
      partial_max[partial_hi] = -FLT_MAX;
      partial_sum[partial_hi] = 0.0f;
    }
    return;
  }

  // The group's queries as mma A fragments: rows are heads, columns the head dimension.
  const uint16_t* q = reinterpret_cast<const uint16_t*>(query) +
                      (static_cast<int64_t>(token_id) * num_heads + head0) * kHeadSize;
  uint32_t qa[kKSteps][4];
#pragma unroll
  for (int ks = 0; ks < kKSteps; ++ks) {
    const int c = ks * 16 + 2 * t4;
    qa[ks][0] = *reinterpret_cast<const uint32_t*>(q + g * kHeadSize + c);
    qa[ks][1] = *reinterpret_cast<const uint32_t*>(q + (g + 8) * kHeadSize + c);
    qa[ks][2] = *reinterpret_cast<const uint32_t*>(q + g * kHeadSize + c + 8);
    qa[ks][3] = *reinterpret_cast<const uint32_t*>(q + (g + 8) * kHeadSize + c + 8);
    if constexpr (kInt8) {
      const float* ksc = k_scale + (k_per_channel ? kv_head_id * kHeadSize : 0);
      const float s0 = ksc[k_per_channel ? c : 0];
      const float s1 = ksc[k_per_channel ? c + 1 : 0];
      const float s8 = ksc[k_per_channel ? c + 8 : 0];
      const float s9 = ksc[k_per_channel ? c + 9 : 0];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 v = MqaUnpack<kBf16>(qa[ks][i]);
        qa[ks][i] = i < 2 ? MqaPack<kBf16>(v.x * s0, v.y * s1) : MqaPack<kBf16>(v.x * s8, v.y * s9);
      }
    }
  }

  float o[kNTiles][4];
#pragma unroll
  for (int nt = 0; nt < kNTiles; ++nt) {
    o[nt][0] = o[nt][1] = o[nt][2] = o[nt][3] = 0.0f;
  }
  float m_lo = -FLT_MAX;
  float m_hi = -FLT_MAX;
  float l_lo = 0.0f;
  float l_hi = 0.0f;
  const int64_t cache_capacity = static_cast<int64_t>(num_blocks) * block_size;
  const unsigned char* key_cache8 = reinterpret_cast<const unsigned char*>(key_cache);
  const unsigned char* value_cache8 = reinterpret_cast<const unsigned char*>(value_cache);
  const uint16_t* current_key16 = reinterpret_cast<const uint16_t*>(current_key);
  const uint16_t* current_value16 = reinterpret_cast<const uint16_t*>(current_value);

  for (int tile = begin; tile < end; tile += kMqaTileKeys) {
    const int tile_length = min(kMqaTileKeys, end - tile);
    if (tid < kMqaTileKeys) {
      // Same candidate resolution as SparsePagedAttentionSplitKernel for selected-only main-cache rows.
      const unsigned char* key_row = nullptr;
      const unsigned char* value_row = nullptr;
      if (tid < tile_length) {
        const int logical = selected_indices[static_cast<int64_t>(token_id) * max_selected_entries + tile + tid];
        if (logical >= 0 && logical < main_length && (!is_causal || logical <= query_position)) {
          const int logical_block = logical / block_size;
          const int physical_block =
              logical_block < max_num_blocks_per_seq
                  ? block_table[static_cast<int64_t>(batch_id) * max_num_blocks_per_seq + logical_block]
                  : -1;
          int64_t cache_row = -1;
          if (physical_block >= 0 && physical_block < num_blocks) {
            const int64_t mapped_slot = static_cast<int64_t>(physical_block) * block_size + logical % block_size;
            if (logical >= past) {
              const int current_token = cumulative_seqlens_q[batch_id] + logical - past;
              const int64_t slot = slot_mapping == nullptr ? mapped_slot : slot_mapping[current_token];
              if (slot >= 0 && slot < cache_capacity) {
                if constexpr (kInt8) {
                  cache_row = slot;  // the quantized row the cache write just stored
                } else {
                  key_row = reinterpret_cast<const unsigned char*>(
                      current_key16 + static_cast<int64_t>(current_token) * current_key_stride +
                      kv_head_id * kHeadSize);
                  value_row = reinterpret_cast<const unsigned char*>(
                      current_value16 + static_cast<int64_t>(current_token) * current_value_stride +
                      kv_head_id * kHeadSize);
                }
              } else if (slot < 0 && mapped_slot < cache_capacity) {
                // A suppressed write can denote a prefix-cache hit; read its logical cache row.
                cache_row = mapped_slot;
              }
            } else {
              cache_row = mapped_slot;
            }
          }
          if (cache_row >= 0) {
            key_row = key_cache8 + (cache_row * kv_num_heads + kv_head_id) * kRowBytes;
            value_row = value_cache8 + (cache_row * kv_num_heads + kv_head_id) * kRowBytes;
          }
        }
      }
      k_rows[tid] = key_row;
      v_rows[tid] = value_row;
    }
    __syncthreads();

    if constexpr (kInt8) {
      // 16 int8 values per load, converted exactly to the 16-bit tile (scales are applied outside the mma).
      constexpr int kChunks8 = kHeadSize / 16;
      for (int i = tid; i < kMqaTileKeys * kChunks8; i += kMqaThreads) {
        const int r = i / kChunks8;
        const int c = (i - r * kChunks8) * 16;
        const bool valid = k_rows[r] != nullptr;
        const int4 kq = valid ? __ldg(reinterpret_cast<const int4*>(k_rows[r] + c)) : make_int4(0, 0, 0, 0);
        const int4 vq = valid ? __ldg(reinterpret_cast<const int4*>(v_rows[r] + c)) : make_int4(0, 0, 0, 0);
        const int8_t* k8 = reinterpret_cast<const int8_t*>(&kq);
        const int8_t* v8 = reinterpret_cast<const int8_t*>(&vq);
        uint32_t kw[8];
        uint32_t vw[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          kw[j] = MqaPack<kBf16>(static_cast<float>(k8[2 * j]), static_cast<float>(k8[2 * j + 1]));
          vw[j] = MqaPack<kBf16>(static_cast<float>(v8[2 * j]), static_cast<float>(v8[2 * j + 1]));
        }
        uint4* kd = reinterpret_cast<uint4*>(k_tile + r * kRowStride + c);
        uint4* vd = reinterpret_cast<uint4*>(v_tile + r * kRowStride + c);
        kd[0] = make_uint4(kw[0], kw[1], kw[2], kw[3]);
        kd[1] = make_uint4(kw[4], kw[5], kw[6], kw[7]);
        vd[0] = make_uint4(vw[0], vw[1], vw[2], vw[3]);
        vd[1] = make_uint4(vw[4], vw[5], vw[6], vw[7]);
      }
    } else {
      const uint16_t* key_cache16 = reinterpret_cast<const uint16_t*>(key_cache);
      const uint16_t* value_cache16 = reinterpret_cast<const uint16_t*>(value_cache);
      for (int i = tid; i < kMqaTileKeys * kChunks; i += kMqaThreads) {
        const int r = i / kChunks;
        const int c = (i - r * kChunks) * 8;
        const uint16_t* key_row = reinterpret_cast<const uint16_t*>(k_rows[r]);
        const bool valid = key_row != nullptr;
        MqaCpAsync16(k_tile + r * kRowStride + c, valid ? key_row + c : key_cache16, valid);
        MqaCpAsync16(v_tile + r * kRowStride + c,
                     valid ? reinterpret_cast<const uint16_t*>(v_rows[r]) + c : value_cache16, valid);
      }
      MqaCpAsyncWaitAll();
    }
    __syncthreads();

    // Scores of this warp's 8 keys for all 16 heads.
    float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int ks = 0; ks < kKSteps; ks += 2) {
      uint32_t b0, b1, b2, b3;
      MqaLdMatrixX4(b0, b1, b2, b3, k_tile + (warp * 8 + (lane & 7)) * kRowStride + ks * 16 + (lane >> 3) * 8);
      MqaMma<kBf16>(s, qa[ks], b0, b1);
      MqaMma<kBf16>(s, qa[ks + 1], b2, b3);
    }
    const int j0 = warp * 8 + 2 * t4;
    const bool valid0 = k_rows[j0] != nullptr;
    const bool valid1 = k_rows[j0 + 1] != nullptr;
    const float s0 = valid0 ? s[0] * scale : -FLT_MAX;
    const float s1 = valid1 ? s[1] * scale : -FLT_MAX;
    const float s2 = valid0 ? s[2] * scale : -FLT_MAX;
    const float s3 = valid1 ? s[3] * scale : -FLT_MAX;
    float max_lo = fmaxf(s0, s1);
    float max_hi = fmaxf(s2, s3);
    max_lo = fmaxf(max_lo, __shfl_xor_sync(0xffffffffu, max_lo, 1));
    max_lo = fmaxf(max_lo, __shfl_xor_sync(0xffffffffu, max_lo, 2));
    max_hi = fmaxf(max_hi, __shfl_xor_sync(0xffffffffu, max_hi, 1));
    max_hi = fmaxf(max_hi, __shfl_xor_sync(0xffffffffu, max_hi, 2));
    if (t4 == 0) {
      red_max[warp * kMqaGroupHeads + g] = max_lo;
      red_max[warp * kMqaGroupHeads + g + 8] = max_hi;
    }
    __syncthreads();
    float tile_max_lo = red_max[g];
    float tile_max_hi = red_max[g + 8];
#pragma unroll
    for (int w = 1; w < kMqaWarps; ++w) {
      tile_max_lo = fmaxf(tile_max_lo, red_max[w * kMqaGroupHeads + g]);
      tile_max_hi = fmaxf(tile_max_hi, red_max[w * kMqaGroupHeads + g + 8]);
    }
    const float new_lo = fmaxf(m_lo, tile_max_lo);
    const float new_hi = fmaxf(m_hi, tile_max_hi);
    const float alpha_lo = __expf(m_lo - new_lo);
    const float alpha_hi = __expf(m_hi - new_hi);
    // P is rounded to 16 bits for the PV product; the softmax denominator sums the same rounded values.
    const uint32_t p_lo = MqaPack<kBf16>(valid0 ? __expf(s0 - new_lo) : 0.0f, valid1 ? __expf(s1 - new_lo) : 0.0f);
    const uint32_t p_hi = MqaPack<kBf16>(valid0 ? __expf(s2 - new_hi) : 0.0f, valid1 ? __expf(s3 - new_hi) : 0.0f);
    *reinterpret_cast<uint32_t*>(p_tile + g * kPStride + j0) = p_lo;
    *reinterpret_cast<uint32_t*>(p_tile + (g + 8) * kPStride + j0) = p_hi;
    const float2 pr_lo = MqaUnpack<kBf16>(p_lo);
    const float2 pr_hi = MqaUnpack<kBf16>(p_hi);
    float sum_lo = pr_lo.x + pr_lo.y;
    float sum_hi = pr_hi.x + pr_hi.y;
    sum_lo += __shfl_xor_sync(0xffffffffu, sum_lo, 1);
    sum_lo += __shfl_xor_sync(0xffffffffu, sum_lo, 2);
    sum_hi += __shfl_xor_sync(0xffffffffu, sum_hi, 1);
    sum_hi += __shfl_xor_sync(0xffffffffu, sum_hi, 2);
    if (t4 == 0) {
      red_sum[warp * kMqaGroupHeads + g] = sum_lo;
      red_sum[warp * kMqaGroupHeads + g + 8] = sum_hi;
    }
    __syncthreads();
    float tile_sum_lo = 0.0f;
    float tile_sum_hi = 0.0f;
#pragma unroll
    for (int w = 0; w < kMqaWarps; ++w) {
      tile_sum_lo += red_sum[w * kMqaGroupHeads + g];
      tile_sum_hi += red_sum[w * kMqaGroupHeads + g + 8];
    }
    l_lo = l_lo * alpha_lo + tile_sum_lo;
    l_hi = l_hi * alpha_hi + tile_sum_hi;
    m_lo = new_lo;
    m_hi = new_hi;
#pragma unroll
    for (int nt = 0; nt < kNTiles; ++nt) {
      o[nt][0] *= alpha_lo;
      o[nt][1] *= alpha_lo;
      o[nt][2] *= alpha_hi;
      o[nt][3] *= alpha_hi;
    }

    // O[:, warp columns] += P V.
#pragma unroll
    for (int kk = 0; kk < kMqaTileKeys / 16; ++kk) {
      uint32_t a[4];
      MqaLdMatrixX4(a[0], a[1], a[2], a[3], p_tile + (lane & 15) * kPStride + kk * 16 + (lane >> 4) * 8);
#pragma unroll
      for (int nt = 0; nt < kNTiles; nt += 2) {
        uint32_t b0, b1, b2, b3;
        MqaLdMatrixX4Trans(b0, b1, b2, b3,
                           v_tile + (kk * 16 + (lane & 7) + ((lane >> 3) & 1) * 8) * kRowStride + warp * kWarpCols +
                               nt * 8 + (lane >> 4) * 8);
        MqaMma<kBf16>(o[nt], a, b0, b1);
        MqaMma<kBf16>(o[nt + 1], a, b2, b3);
      }
    }
    __syncthreads();
  }

  if constexpr (kInt8) {
    // O is linear in V, so the value scale applies to the (partial) outputs.
    const float* vsc = v_scale + (v_per_channel ? kv_head_id * kHeadSize : 0);
#pragma unroll
    for (int nt = 0; nt < kNTiles; ++nt) {
      const int c = warp * kWarpCols + nt * 8 + 2 * t4;
      const float s0 = vsc[v_per_channel ? c : 0];
      const float s1 = vsc[v_per_channel ? c + 1 : 0];
      o[nt][0] *= s0;
      o[nt][1] *= s1;
      o[nt][2] *= s0;
      o[nt][3] *= s1;
    }
  }

  if (num_splits == 1) {
    const float inverse_lo = l_lo > 0.0f ? 1.0f / l_lo : 0.0f;
    const float inverse_hi = l_hi > 0.0f ? 1.0f / l_hi : 0.0f;
    uint16_t* out_lo = reinterpret_cast<uint16_t*>(output) +
                       (static_cast<int64_t>(token_id) * num_heads + head0 + g) * kHeadSize;
    uint16_t* out_hi = out_lo + 8 * kHeadSize;
#pragma unroll
    for (int nt = 0; nt < kNTiles; ++nt) {
      const int c = warp * kWarpCols + nt * 8 + 2 * t4;
      *reinterpret_cast<uint32_t*>(out_lo + c) = MqaPack<kBf16>(o[nt][0] * inverse_lo, o[nt][1] * inverse_lo);
      *reinterpret_cast<uint32_t*>(out_hi + c) = MqaPack<kBf16>(o[nt][2] * inverse_hi, o[nt][3] * inverse_hi);
    }
  } else {
    float* partial_lo_out = partial_out + partial_lo * kHeadSize;
    float* partial_hi_out = partial_out + partial_hi * kHeadSize;
#pragma unroll
    for (int nt = 0; nt < kNTiles; ++nt) {
      const int c = warp * kWarpCols + nt * 8 + 2 * t4;
      *reinterpret_cast<float2*>(partial_lo_out + c) = make_float2(o[nt][0], o[nt][1]);
      *reinterpret_cast<float2*>(partial_hi_out + c) = make_float2(o[nt][2], o[nt][3]);
    }
    if (warp == 0 && t4 == 0) {
      partial_max[partial_lo] = m_lo;
      partial_sum[partial_lo] = l_lo;
      partial_max[partial_hi] = m_hi;
      partial_sum[partial_hi] = l_hi;
    }
  }
#endif
}

bool CanUseSparsePagedAttentionMqa(const contrib::PagedAttentionParameters& parameters,
                                   SparseAttentionMode attention_mode, SelectedKvSource selected_kv_source,
                                   bool has_head_sink, bool cache_matches_activation, int device_sm) {
  return cache_matches_activation && device_sm >= 80 && attention_mode == SparseAttentionMode::kSelectedOnly &&
         selected_kv_source == SelectedKvSource::kMain && !has_head_sink && parameters.softcap == 0.0f &&
         parameters.head_size == kMqaHeadSize && parameters.kv_num_heads > 0 &&
         parameters.num_heads == kMqaGroupHeads * parameters.kv_num_heads;
}

int ComputeSparsePagedAttentionMqaSplits(const int token_count, const int kv_num_heads,
                                         const int max_candidate_count, const int multi_processor_count) {
  const int64_t base_blocks = static_cast<int64_t>(token_count) * kv_num_heads;
  if (base_blocks <= 0 || base_blocks >= 2 * multi_processor_count) {
    return 1;
  }
  const int by_occupancy = static_cast<int>((2 * multi_processor_count + base_blocks - 1) / base_blocks);
  const int by_length = (max_candidate_count + kMqaTileKeys - 1) / kMqaTileKeys;
  return max(1, min(min(by_occupancy, by_length), kSparsePagedAttentionMaxSplits));
}

int ComputeSparsePagedAttentionSplits(
    const int token_count, const int num_heads, const int max_candidate_count,
    const int multi_processor_count) {
  const int64_t base_blocks = static_cast<int64_t>(token_count) * num_heads;
  if (base_blocks <= 0 || base_blocks >= 2 * multi_processor_count) {
    return 1;
  }
  const int by_occupancy = static_cast<int>((2 * multi_processor_count + base_blocks - 1) / base_blocks);
  const int by_length = (max_candidate_count + kSparsePagedAttentionTile - 1) / kSparsePagedAttentionTile;
  return max(1, min(min(by_occupancy, by_length), kSparsePagedAttentionMaxSplits));
}

size_t GetSparsePagedAttentionSharedMemoryBytes(const int head_size) {
  const size_t float_elements = static_cast<size_t>(head_size) + kSparsePagedAttentionTile +
                                static_cast<size_t>(SparsePagedAttentionChannelGroups(head_size)) * head_size +
                                kSparsePagedAttentionThreads;
  const size_t aligned_float_elements = (float_elements + 1) & ~size_t{1};
  return aligned_float_elements * sizeof(float) + static_cast<size_t>(kSparsePagedAttentionTile) * sizeof(int64_t);
}

template <typename T, typename TCACHE>
Status SparseQkvToContext(
    const cudaDeviceProp& device_prop, Stream* stream,
    contrib::PagedAttentionParameters& parameters, PagedAttentionData<T, TCACHE>& data,
    const int* selected_indices, const int* selected_counts, int max_selected_entries,
    const T* auxiliary_key, const T* auxiliary_value, const int* auxiliary_lengths,
    int auxiliary_capacity, int auxiliary_num_heads, SparseAttentionMode attention_mode,
    SelectedKvSource selected_kv_source, bool auxiliary_kv_shared,
    float* partial_out, float* partial_max, float* partial_sum, int num_splits) {
  const size_t shared_memory_bytes = GetSparsePagedAttentionSharedMemoryBytes(parameters.head_size);
  if (shared_memory_bytes > static_cast<size_t>(device_prop.sharedMemPerBlock)) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                           "SparsePagedAttention requires ", shared_memory_bytes,
                           " bytes of shared memory, but the device provides ",
                           device_prop.sharedMemPerBlock, " bytes.");
  }
  const int64_t token_head_count = static_cast<int64_t>(parameters.token_count) * parameters.num_heads;
  if (token_head_count > device_prop.maxGridSize[0]) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                           "SparsePagedAttention requires ", token_head_count,
                           " token-head blocks, but the device grid X dimension supports ",
                           device_prop.maxGridSize[0], ".");
  }

  T* prepared_query = nullptr;
  T* prepared_key = nullptr;
  T* prepared_value = nullptr;
  int prepared_key_stride = 0;
  int prepared_value_stride = 0;
  ORT_RETURN_IF_ERROR((PreparePagedAttentionQueryAndCache<T, TCACHE>(
      device_prop, stream, parameters, data, &prepared_query, &prepared_key, &prepared_value,
      &prepared_key_stride, &prepared_value_stride)));

  const float attention_scale =
      parameters.scale == 0.0f ? 1.0f / sqrtf(static_cast<float>(parameters.head_size))
                               : parameters.scale;
  if constexpr (std::is_same<T, TCACHE>::value || std::is_same<TCACHE, int8_t>::value) {
    constexpr bool kInt8Cache = std::is_same<TCACHE, int8_t>::value;
    const auto aligned16 = [](const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15) == 0; };
    const bool scales_ok = !kInt8Cache || (data.k_scale != nullptr && data.v_scale != nullptr);
    if (scales_ok &&
        CanUseSparsePagedAttentionMqa(parameters, attention_mode, selected_kv_source, data.head_sink != nullptr,
                                      true, device_prop.major * 10 + device_prop.minor) &&
        aligned16(prepared_query) && aligned16(prepared_key) && aligned16(prepared_value) &&
        aligned16(data.key_cache) && aligned16(data.value_cache) && prepared_key_stride % 8 == 0 &&
        prepared_value_stride % 8 == 0) {
      const dim3 mqa_grid(static_cast<unsigned int>(parameters.token_count), num_splits,
                          static_cast<unsigned int>(parameters.kv_num_heads));
      SparsePagedAttentionMqaKernel<T, TCACHE, kMqaHeadSize><<<mqa_grid, kMqaThreads,
                                                               SparseMqaSharedBytes<kMqaHeadSize>(),
                                                               static_cast<cudaStream_t>(stream->GetHandle())>>>(
          prepared_query, prepared_key, prepared_value, data.key_cache, data.value_cache, data.k_scale, data.v_scale,
          parameters.k_quant_type == KVQuantizationType::PER_CHANNEL,
          parameters.v_quant_type == KVQuantizationType::PER_CHANNEL, data.cumulative_seqlens_q,
          data.past_seqlens, data.block_table, data.slot_mapping, selected_indices, selected_counts, partial_out,
          partial_max, partial_sum, data.output, parameters.batch_size, parameters.token_count, parameters.num_heads,
          parameters.kv_num_heads, parameters.block_size, parameters.num_blocks, parameters.max_num_blocks_per_seq,
          max_selected_entries, prepared_key_stride, prepared_value_stride, attention_scale, parameters.is_causal,
          num_splits);
      ORT_RETURN_IF_ERROR(CUDA_CALL(cudaGetLastError()));
      if (num_splits > 1) {
        const dim3 reduce_grid(static_cast<unsigned int>(token_head_count),
                               static_cast<unsigned int>((parameters.head_size + kSparsePagedAttentionThreads - 1) /
                                                         kSparsePagedAttentionThreads));
        SparsePagedAttentionReduceKernel<T><<<reduce_grid, kSparsePagedAttentionThreads, 0,
                                              static_cast<cudaStream_t>(stream->GetHandle())>>>(
            data.output, partial_out, partial_max, partial_sum, data.head_sink,
            parameters.token_count, parameters.num_heads, parameters.head_size, num_splits);
      }
      return CUDA_CALL(cudaGetLastError());
    }
  }

  const dim3 grid(static_cast<unsigned int>(token_head_count), num_splits);
  SparsePagedAttentionSplitKernel<T, TCACHE><<<grid, kSparsePagedAttentionThreads, shared_memory_bytes,
                                               static_cast<cudaStream_t>(stream->GetHandle())>>>(
      prepared_query, prepared_key, prepared_value, data.key_cache, data.value_cache, data.k_scale, data.v_scale,
      data.cumulative_seqlens_q, data.past_seqlens, data.block_table, data.slot_mapping, selected_indices,
      selected_counts, auxiliary_key, auxiliary_value, auxiliary_lengths, partial_out,
      partial_max, partial_sum, data.output, data.head_sink, parameters.batch_size, parameters.token_count, parameters.num_heads,
      parameters.kv_num_heads, parameters.head_size, parameters.block_size,
      parameters.num_blocks, parameters.max_num_blocks_per_seq, max_selected_entries,
      auxiliary_capacity, auxiliary_num_heads, prepared_key_stride, prepared_value_stride,
      attention_scale, parameters.softcap,
      parameters.local_window_size, parameters.is_causal,
      attention_mode == SparseAttentionMode::kLocalPlusSelected,
      selected_kv_source == SelectedKvSource::kAuxiliary, auxiliary_kv_shared,
      parameters.k_quant_type == KVQuantizationType::PER_CHANNEL,
      parameters.v_quant_type == KVQuantizationType::PER_CHANNEL, num_splits);
  ORT_RETURN_IF_ERROR(CUDA_CALL(cudaGetLastError()));

  if (num_splits > 1) {
    const dim3 reduce_grid(static_cast<unsigned int>(token_head_count),
                           static_cast<unsigned int>((parameters.head_size + kSparsePagedAttentionThreads - 1) /
                                                     kSparsePagedAttentionThreads));
    SparsePagedAttentionReduceKernel<T><<<reduce_grid, kSparsePagedAttentionThreads, 0,
                                          static_cast<cudaStream_t>(stream->GetHandle())>>>(
        data.output, partial_out, partial_max, partial_sum, data.head_sink,
        parameters.token_count, parameters.num_heads, parameters.head_size, num_splits);
  }
  return CUDA_CALL(cudaGetLastError());
}

#define INSTANTIATE_SPARSE_PAGED_ATTENTION(T, TCACHE)                        \
  template Status SparseQkvToContext<T, TCACHE>(                             \
      const cudaDeviceProp&, Stream*, contrib::PagedAttentionParameters&,    \
      PagedAttentionData<T, TCACHE>&, const int*, const int*, int, const T*, \
      const T*, const int*, int, int, SparseAttentionMode, SelectedKvSource, \
      bool, float*, float*, float*, int);

INSTANTIATE_SPARSE_PAGED_ATTENTION(half, half)
INSTANTIATE_SPARSE_PAGED_ATTENTION(BFloat16, BFloat16)
INSTANTIATE_SPARSE_PAGED_ATTENTION(half, int8_t)
INSTANTIATE_SPARSE_PAGED_ATTENTION(BFloat16, int8_t)

#undef INSTANTIATE_SPARSE_PAGED_ATTENTION

}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
