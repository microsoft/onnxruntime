// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "contrib_ops/cuda/bert/dynamic_sparse_attention_impl.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <algorithm>
#include <cfloat>
#include <cstdint>
#include <limits>
#include <optional>
#include <type_traits>

#include "contrib_ops/cuda/bert/dynamic_sparse_attention_cptc.cuh"
#include "contrib_ops/cuda/bert/dynamic_sparse_attention_dynamic_kv.cuh"
#include "contrib_ops/cuda/bert/dynamic_sparse_attention_prefill.cuh"
#include "contrib_ops/cuda/bert/dynamic_sparse_attention_prefill_int8.cuh"
#include "contrib_ops/cuda/bert/dynamic_sparse_attention_prefill_int8_union.cuh"
#include "core/common/safeint.h"
#include "core/providers/cuda/cu_inc/pdl.cuh"
#include "core/providers/cuda/cu_inc/programmatic_launch.cuh"
#include "core/providers/cuda/cuda_common.h"

// Include env_var_utils.h after cuda_common.h: the latter transitively pulls in provider_api.h,
// which defines SHARED_PROVIDER and suppresses env_var_utils.h's own logging.h include.
#include "core/platform/env_var_utils.h"

namespace onnxruntime {
namespace contrib {
namespace cuda {

namespace {

constexpr int kSplitCandidateSize = 256;
constexpr int kTargetSplitBlocks = 1024;
constexpr size_t kMaxFusedSharedBytes = 16 * 1024;
constexpr size_t kMaxValidationSharedBytes = 32 * 1024;
constexpr int kGroupedPrefillCandidatesPerTile = 8;
constexpr int kGroupedPrefillQueryHeadsPerBlock = 6;
constexpr int kGroupedDecodeQueryHeadsPerBlock = 8;
constexpr int kGroupedDecodeCandidatesPerSplit = 64;
constexpr int kTargetGroupedDecodeBlocks = 128;
constexpr int kGroupedQuantizedDecodeCandidatesPerSplit = 32;
constexpr int kTargetGroupedQuantizedDecodeBlocks = 512;

template <typename T>
__device__ __forceinline__ float ToFloat(T value) {
  return static_cast<float>(value);
}

template <typename T>
__device__ __forceinline__ T FromFloat(float value) {
  return static_cast<T>(value);
}

__device__ __forceinline__ int8_t QuantizeCacheValue(float value, float scale) {
  return static_cast<int8_t>(__float2int_rn(fminf(127.0f, fmaxf(-128.0f, value / scale))));
}

__device__ __forceinline__ uint32_t PackMmaHalf2(half low, half high) {
  return static_cast<uint32_t>(__half_as_ushort(low)) |
         (static_cast<uint32_t>(__half_as_ushort(high)) << 16);
}

__device__ __forceinline__ void MmaM16N8K16(float (&output)[4],
                                            const uint32_t (&query_fragment)[4],
                                            const uint32_t (&key_fragment)[2]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(output[0]), "+f"(output[1]), "+f"(output[2]), "+f"(output[3])
      : "r"(query_fragment[0]), "r"(query_fragment[1]),
        "r"(query_fragment[2]), "r"(query_fragment[3]),
        "r"(key_fragment[0]), "r"(key_fragment[1]));
#else
  ORT_UNUSED_PARAMETER(output);
  ORT_UNUSED_PARAMETER(query_fragment);
  ORT_UNUSED_PARAMETER(key_fragment);
#endif
}

// Copies one head_size == 256 K/V row into shared memory with one 16-byte chunk per lane. Tensors bound
// through IOBinding (cache outputs, auxiliary inputs) can start at any element offset, so a source that is
// not 16-byte aligned is copied element-wise instead of faulting with cudaErrorMisalignedAddress.
template <typename T>
__device__ __forceinline__ void StageHeadRow(T* shared_row, const T* global_row, int lane, int head_size) {
  if ((reinterpret_cast<uintptr_t>(global_row) & 15) == 0) {
    reinterpret_cast<uint4*>(shared_row)[lane] = reinterpret_cast<const uint4*>(global_row)[lane];
  } else {
    for (int d = lane; d < head_size; d += 32) {
      shared_row[d] = global_row[d];
    }
  }
}

__device__ __forceinline__ void SetValidationError(int32_t* error_flag,
                                                   DynamicSparseAttentionValidationError error) {
  const int32_t previous =
      atomicCAS(error_flag, kDynamicSparseAttentionValidationOk, static_cast<int32_t>(error));
  if (previous == kDynamicSparseAttentionInvalidCommittedLength) {
    atomicCAS(error_flag, kDynamicSparseAttentionInvalidCommittedLength, static_cast<int32_t>(error));
  }
}

__global__ void ValidateInputsKernel(const int32_t* selected_indices,
                                     const int32_t* selected_counts,
                                     const int32_t* seqlens_k,
                                     const int64_t* position_ids,
                                     int batch_size,
                                     int sequence_length,
                                     int max_selected,
                                     int maximum_total_length,
                                     int main_capacity,
                                     int auxiliary_sequence_length,
                                     int rotary_max_position,
                                     bool do_rotary,
                                     bool use_auxiliary,
                                     uint32_t* validation_hash_table,
                                     size_t validation_hash_entries,
                                     bool use_shared_hash_table,
                                     int32_t* error_flag,
                                     const float* key_scale,
                                     const float* value_scale,
                                     int cache_channels,
                                     const int32_t* committed_length,
                                     int committed_length_stride,
                                     const int64_t* active_rows = nullptr,
                                     const int32_t* row_offsets = nullptr) {
  const int row = static_cast<int>(blockIdx.x);
  const int row_count = batch_size * sequence_length;
  int b = row / sequence_length;
  int s = row - b * sequence_length;
  if (b >= batch_size) {
    return;
  }
  if (row_offsets != nullptr) dsa_prefill::LocateRow(row_offsets, batch_size, row, b, s, sequence_length);
  // Rows past the active count of a batch-1 verify window are not computed (their selections are not produced),
  // so they are not validated either.
  if (row >= dsa_prefill::ActiveRows(active_rows, row_count)) {
    return;
  }
  if (row == 0 && key_scale != nullptr) {
    for (int i = threadIdx.x; i < cache_channels; i += blockDim.x) {
      if (!(key_scale[i] > 0.0f) || !isfinite(key_scale[i]) ||
          !(value_scale[i] > 0.0f) || !isfinite(value_scale[i])) {
        SetValidationError(error_flag, kDynamicSparseAttentionInvalidCacheScale);
      }
    }
  }

  extern __shared__ uint32_t shared_hash_table[];
  if (use_shared_hash_table) {
    for (size_t i = threadIdx.x; i < validation_hash_entries; i += blockDim.x) {
      shared_hash_table[i] = std::numeric_limits<uint32_t>::max();
    }
  }
  __syncthreads();

  __shared__ int count;
  __shared__ int source_length;
  __shared__ int query_position;
  __shared__ int first_error_index;
  __shared__ bool row_is_valid;
  if (threadIdx.x == 0) {
    first_error_index = std::numeric_limits<int>::max();
    row_is_valid = false;
    const int64_t total_length_64 = static_cast<int64_t>(seqlens_k[b]) + 1;
    if (total_length_64 < sequence_length ||
        total_length_64 > maximum_total_length ||
        total_length_64 > main_capacity) {
      SetValidationError(error_flag, kDynamicSparseAttentionInvalidSequenceLength);
    } else {
      const int total_length = static_cast<int>(total_length_64);
      query_position = total_length - sequence_length + s;
      if (do_rotary) {
        const int64_t position = position_ids == nullptr
                                     ? static_cast<int64_t>(query_position)
                                     : position_ids[row];
        if (position < 0 || position >= rotary_max_position) {
          SetValidationError(error_flag, kDynamicSparseAttentionInvalidPosition);
        } else {
          row_is_valid = true;
        }
      } else {
        row_is_valid = true;
      }

      count = selected_counts[row];
      if (count < 0 || count > max_selected) {
        SetValidationError(error_flag, kDynamicSparseAttentionInvalidCount);
        row_is_valid = false;
      }
      source_length = use_auxiliary ? auxiliary_sequence_length : total_length;
    }
  }
  __syncthreads();
  if (!row_is_valid) {
    return;
  }

  const int32_t* row_indices =
      max_selected == 0 ? selected_indices : selected_indices + static_cast<int64_t>(row) * max_selected;
  uint32_t* row_hash_table =
      use_shared_hash_table
          ? shared_hash_table
          : validation_hash_table + static_cast<size_t>(row) * validation_hash_entries;
  for (int i = static_cast<int>(threadIdx.x); i < max_selected; i += static_cast<int>(blockDim.x)) {
    const int index = row_indices[i];
    DynamicSparseAttentionValidationError error = kDynamicSparseAttentionValidationOk;
    if (i >= count) {
      if (index != -1) {
        error = kDynamicSparseAttentionInvalidPadding;
      }
    } else if (index < 0) {
      error = kDynamicSparseAttentionNegativeIndex;
    } else if (index >= source_length) {
      error = kDynamicSparseAttentionIndexOutOfBounds;
    } else if (!use_auxiliary && index > query_position) {
      error = kDynamicSparseAttentionNonCausalIndex;
    } else {
      const uint32_t hash_mask = static_cast<uint32_t>(validation_hash_entries - 1);
      uint32_t slot = static_cast<uint32_t>(index) * 0x9E3779B9U & hash_mask;
      for (size_t probe = 0; probe < validation_hash_entries; ++probe) {
        const uint32_t previous = atomicCAS(
            row_hash_table + slot, std::numeric_limits<uint32_t>::max(), static_cast<uint32_t>(index));
        if (previous == std::numeric_limits<uint32_t>::max()) {
          break;
        }
        if (previous == static_cast<uint32_t>(index)) {
          error = kDynamicSparseAttentionDuplicateIndex;
          break;
        }
        slot = (slot + 1) & hash_mask;
      }
    }
    if (error != kDynamicSparseAttentionValidationOk) {
      atomicMin(&first_error_index, i);
    }
  }
  __syncthreads();
  if (first_error_index != std::numeric_limits<int>::max()) {
    if (threadIdx.x == 0) {
      const int i = first_error_index;
      const int index = row_indices[i];
      DynamicSparseAttentionValidationError error;
      if (i >= count) {
        error = kDynamicSparseAttentionInvalidPadding;
      } else if (index < 0) {
        error = kDynamicSparseAttentionNegativeIndex;
      } else if (index >= source_length) {
        error = kDynamicSparseAttentionIndexOutOfBounds;
      } else if (!use_auxiliary && index > query_position) {
        error = kDynamicSparseAttentionNonCausalIndex;
      } else {
        error = kDynamicSparseAttentionDuplicateIndex;
      }
      SetValidationError(error_flag, error);
    }
    return;
  }

  if (s == 0 && threadIdx.x == 0 && committed_length != nullptr) {
    const int64_t committed = committed_length[b * committed_length_stride];
    const int64_t total = committed + sequence_length;
    if (committed < 0 || total > main_capacity || seqlens_k[b] != total - 1) {
      atomicCAS(error_flag, kDynamicSparseAttentionValidationOk,
                kDynamicSparseAttentionInvalidCommittedLength);
    }
  }
}

template <typename HeadT, typename CosSinT>
__device__ __forceinline__ float ApplyRotaryFloat(const HeadT* head_values,
                                                  int h,
                                                  int position,
                                                  const CosSinT* cos_cache,
                                                  const CosSinT* sin_cache,
                                                  int rotary_dim,
                                                  int rotary_offset,
                                                  bool interleaved,
                                                  bool rotary_fp32 = false) {
  const int relative_h = h - rotary_offset;
  if (relative_h < 0 || relative_h >= rotary_dim) {
    return ToFloat(head_values[h]);
  }

  const int half_rotary_dim = rotary_dim / 2;
  int cache_index;
  int partner;
  float sign;
  if (interleaved) {
    cache_index = relative_h / 2;
    partner = (relative_h % 2 == 0) ? relative_h + 1 : relative_h - 1;
    sign = relative_h % 2 == 0 ? -1.0f : 1.0f;
  } else {
    cache_index = relative_h % half_rotary_dim;
    partner = (relative_h + half_rotary_dim) % rotary_dim;
    sign = relative_h < half_rotary_dim ? -1.0f : 1.0f;
  }

  const int64_t cache_offset = static_cast<int64_t>(position) * half_rotary_dim + cache_index;
  const float cos_val = rotary_fp32 ? reinterpret_cast<const float*>(cos_cache)[cache_offset]
                                    : ToFloat(cos_cache[cache_offset]);
  const float sin_val = rotary_fp32 ? reinterpret_cast<const float*>(sin_cache)[cache_offset]
                                    : ToFloat(sin_cache[cache_offset]);
  return ToFloat(head_values[h]) * cos_val +
         sign * ToFloat(head_values[rotary_offset + partner]) * sin_val;
}

template <typename T>
__global__ void PrepareQueryKernel(const T* query,
                                   T* prepared_query,
                                   const int32_t* seqlens_k,
                                   const int64_t* position_ids,
                                   const T* cos_cache,
                                   const T* sin_cache,
                                   const T* norm_weight,
                                   int block_count,
                                   int sequence_length,
                                   int num_heads,
                                   int head_size,
                                   int input_stride,
                                   int rotary_dim,
                                   int rotary_max_position,
                                   int rotary_offset,
                                   bool rotary_interleaved,
                                   float epsilon,
                                   bool output_fp16 = false,
                                   bool query_fp16 = false,
                                   bool rotary_fp32 = false,
                                   bool norm_fp32 = false,
                                   const int64_t* active_rows = nullptr,
                                   const int32_t* row_offsets = nullptr) {
  onnxruntime::cuda::GridLaunchDependents();
  const int block = static_cast<int>(blockIdx.x);
  if (block >= block_count) {
    return;
  }
  const int head = block % num_heads;
  const int row = block / num_heads;
  if (row >= dsa_prefill::ActiveRows(active_rows, block_count / num_heads)) {
    return;
  }
  int b = row / sequence_length;
  int s = row - b * sequence_length;
  if (row_offsets != nullptr) dsa_prefill::LocateRow(row_offsets, block_count / num_heads / sequence_length, row, b, s, sequence_length);
  const int h = static_cast<int>(threadIdx.x);

  extern __shared__ unsigned char shared_bytes[];
  float* reduction = reinterpret_cast<float*>(shared_bytes);
  __shared__ float warp_sums[32];

  float value = 0.0f;
  if (h < head_size) {
    const int64_t input_offset = static_cast<int64_t>(row) * input_stride +
                                 static_cast<int64_t>(head) * head_size + h;
    value = query_fp16 ? ToFloat(reinterpret_cast<const half*>(query)[input_offset])
                       : ToFloat(query[input_offset]);
  }
  if (norm_weight != nullptr) {
    float sum = value * value;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      sum += __shfl_xor_sync(0xffffffffu, sum, offset);
    }
    const int warp = h >> 5;
    const int lane = h & 31;
    const int num_warps = static_cast<int>(blockDim.x) >> 5;
    if (lane == 0) {
      warp_sums[warp] = sum;
    }
    __syncthreads();
    if (h < head_size) {
      float total = 0.0f;
      for (int w = 0; w < num_warps; ++w) {
        total += warp_sums[w];
      }
      const float nw = norm_fp32 ? reinterpret_cast<const float*>(norm_weight)[h] : ToFloat(norm_weight[h]);
      value *= rsqrtf(total / static_cast<float>(head_size) + epsilon) * nw;
    }
  }
  // Normalization and RoPE stay in FP32; the query is rounded once, to the attention query type.
  if (h < head_size) {
    reduction[h] = value;
  }
  if (rotary_dim > 0) {
    __syncthreads();
  }
  if (h < head_size) {
    float result_f32 = value;
    if (rotary_dim > 0) {
      const int64_t position = position_ids == nullptr
                                   ? static_cast<int64_t>(seqlens_k[b]) + 1 - sequence_length + s
                                   : position_ids[row];
      if (position >= 0 && position < rotary_max_position) {
        result_f32 = ApplyRotaryFloat(reduction, h, static_cast<int>(position), cos_cache, sin_cache,
                                      rotary_dim, rotary_offset, rotary_interleaved, rotary_fp32);
      }
    }
    const int64_t output_offset =
        (static_cast<int64_t>(row) * num_heads + head) * head_size + h;
    if (output_fp16) {
      reinterpret_cast<half*>(prepared_query)[output_offset] = __float2half_rn(result_f32);
    } else {
      prepared_query[output_offset] = FromFloat<T>(result_f32);
    }
  }
  // When this kernel overlaps the one that appends to the cache, it still ends after it, so that waiting for this
  // kernel is enough. It reads nothing the other one writes.
  onnxruntime::cuda::GridWait();
}

template <typename T>
__global__ void AppendKvKernel(const T* query,
                               const T* key,
                               const T* value,
                               T* present_key,
                               T* present_value,
                               const int32_t* seqlens_k,
                               const int64_t* position_ids,
                               const T* cos_cache,
                               const T* sin_cache,
                               const T* norm_weight,
                               int block_count,
                               int sequence_length,
                               int kv_num_heads,
                               int head_size,
                               int query_hidden_size,
                               int kv_hidden_size,
                               int packed_stride,
                               int cache_capacity,
                               int rotary_dim,
                               int rotary_max_position,
                               int rotary_offset,
                               bool rotary_interleaved,
                               bool is_packed,
                               float epsilon,
                               bool quantized_cache,
                               bool fp16_cache,
                               bool query_fp16,
                               bool key_fp16,
                               bool value_fp16,
                               const float* key_scale,
                               const float* value_scale,
                               const int64_t* active_rows = nullptr,
                               T* hot_key = nullptr,
                               T* hot_value = nullptr,
                               const int32_t* page_table = nullptr,
                               int hot_capacity = 0,
                               bool rotary_fp32 = false,
                               bool norm_fp32 = false,
                               const int32_t* row_offsets = nullptr) {
  onnxruntime::cuda::GridLaunchDependents();
  const int block = static_cast<int>(blockIdx.x);
  if (block >= block_count) {
    return;
  }
  const int kv_head = block % kv_num_heads;
  const int row = block / kv_num_heads;
  // A row past the active count of a batch-1 verify window is never committed: its cache position lies past the
  // committed length, and the next window writes it again before any row can attend to it.
  if (row >= dsa_prefill::ActiveRows(active_rows, block_count / kv_num_heads)) {
    return;
  }
  int b = row / sequence_length;
  int s = row - b * sequence_length;
  if (row_offsets != nullptr) dsa_prefill::LocateRow(row_offsets, block_count / kv_num_heads / sequence_length, row, b, s, sequence_length);
  const int64_t destination_sequence_64 =
      static_cast<int64_t>(seqlens_k[b]) + 1 - sequence_length + s;
  if (destination_sequence_64 < 0 || destination_sequence_64 >= cache_capacity) {
    return;
  }
  const int destination_sequence = static_cast<int>(destination_sequence_64);
  const int h = static_cast<int>(threadIdx.x);

  extern __shared__ unsigned char shared_bytes[];
  float* reduction = reinterpret_cast<float*>(shared_bytes);
  __shared__ float warp_sums[32];

  const int64_t row_start = static_cast<int64_t>(row) *
                            (is_packed ? packed_stride : kv_hidden_size);
  const int64_t key_offset = row_start +
                             (is_packed ? query_hidden_size : 0) +
                             static_cast<int64_t>(kv_head) * head_size + h;
  const int64_t value_offset = row_start +
                               (is_packed ? query_hidden_size + kv_hidden_size : 0) +
                               static_cast<int64_t>(kv_head) * head_size + h;
  const bool k_is_fp16 = is_packed ? query_fp16 : key_fp16;
  const bool v_is_fp16 = is_packed ? query_fp16 : value_fp16;
  float key_value = 0.0f;
  if (h < head_size) {
    key_value = k_is_fp16
                    ? ToFloat(reinterpret_cast<const half*>(is_packed ? query : key)[key_offset])
                    : ToFloat((is_packed ? query : key)[key_offset]);
  }
  if (norm_weight != nullptr) {
    float sum = key_value * key_value;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      sum += __shfl_xor_sync(0xffffffffu, sum, offset);
    }
    const int warp = h >> 5;
    const int lane = h & 31;
    const int num_warps = static_cast<int>(blockDim.x) >> 5;
    if (lane == 0) {
      warp_sums[warp] = sum;
    }
    __syncthreads();
    if (h < head_size) {
      float total = 0.0f;
      for (int w = 0; w < num_warps; ++w) {
        total += warp_sums[w];
      }
      const float nw = norm_fp32 ? reinterpret_cast<const float*>(norm_weight)[h] : ToFloat(norm_weight[h]);
      key_value *= rsqrtf(total / static_cast<float>(head_size) + epsilon) * nw;
    }
  }
  // Normalization and RoPE stay in FP32; the key is rounded once, by the conversion to the cache type.
  if (h < head_size) {
    reduction[h] = key_value;
  }
  if (rotary_dim > 0) {
    __syncthreads();
  }
  if (h < head_size) {
    float result_f32 = key_value;
    if (rotary_dim > 0) {
      const int64_t position = position_ids == nullptr
                                   ? static_cast<int64_t>(destination_sequence)
                                   : position_ids[row];
      if (position >= 0 && position < rotary_max_position) {
        result_f32 = ApplyRotaryFloat(reduction, h, static_cast<int>(position), cos_cache, sin_cache,
                                      rotary_dim, rotary_offset, rotary_interleaved, rotary_fp32);
      }
    }
    const int64_t cache_offset =
        ((static_cast<int64_t>(b) * kv_num_heads + kv_head) * cache_capacity +
         destination_sequence) *
            head_size +
        h;
    int64_t hot_offset = -1;
    if (hot_key != nullptr && page_table != nullptr && hot_capacity > 0) {
      const int sl = page_table[destination_sequence >> 2];
      if (sl >= 0) {
        const int hot_pos = (sl << 2) | (destination_sequence & 3);
        hot_offset = ((static_cast<int64_t>(b) * kv_num_heads + kv_head) * hot_capacity + hot_pos) * head_size + h;
      }
    }
    if (quantized_cache) {
      const int channel = kv_head * head_size + h;
      const float value_f32 = v_is_fp16
                                  ? ToFloat(reinterpret_cast<const half*>(is_packed ? query : value)[value_offset])
                                  : ToFloat((is_packed ? query : value)[value_offset]);
      const int8_t qk = QuantizeCacheValue(result_f32, key_scale[channel]);
      const int8_t qv = QuantizeCacheValue(value_f32, value_scale[channel]);
      if (hot_offset >= 0) {
        reinterpret_cast<int8_t*>(hot_key)[hot_offset] = qk;
        reinterpret_cast<int8_t*>(hot_value)[hot_offset] = qv;
      }
      reinterpret_cast<int8_t*>(present_key)[cache_offset] = qk;
      reinterpret_cast<int8_t*>(present_value)[cache_offset] = qv;
    } else if (fp16_cache) {
      const half hk = __float2half_rn(result_f32);
      const half hv = v_is_fp16
                          ? reinterpret_cast<const half*>(is_packed ? query : value)[value_offset]
                          : __float2half_rn(ToFloat((is_packed ? query : value)[value_offset]));
      if (hot_offset >= 0) {
        reinterpret_cast<half*>(hot_key)[hot_offset] = hk;
        reinterpret_cast<half*>(hot_value)[hot_offset] = hv;
      }
      reinterpret_cast<half*>(present_key)[cache_offset] = hk;
      reinterpret_cast<half*>(present_value)[cache_offset] = hv;
    } else {
      const T tk = FromFloat<T>(result_f32);
      const T tv = (is_packed ? query : value)[value_offset];
      if (hot_offset >= 0) {
        hot_key[hot_offset] = tk;
        hot_value[hot_offset] = tv;
      }
      present_key[cache_offset] = tk;
      present_value[cache_offset] = tv;
    }
  }
}

template <typename T>
__global__ void FusedDynamicSparseAttentionKernel(const T* query,
                                                  const T* main_key,
                                                  const T* main_value,
                                                  const T* auxiliary_key,
                                                  const T* auxiliary_value,
                                                  const int32_t* selected_indices,
                                                  const int32_t* selected_counts,
                                                  const int32_t* seqlens_k,
                                                  const T* head_sink,
                                                  T* output,
                                                  int block_count,
                                                  int sequence_length,
                                                  int num_heads,
                                                  int kv_num_heads,
                                                  int head_size,
                                                  int main_capacity,
                                                  int auxiliary_sequence_length,
                                                  int max_selected,
                                                  int local_window_size,
                                                  int candidate_capacity,
                                                  float scale,
                                                  bool local_plus_selected,
                                                  bool selected_from_auxiliary,
                                                  bool use_smooth_softmax,
                                                  bool quantized_cache,
                                                  bool fp16_cache,
                                                  const float* key_scale,
                                                  const float* value_scale,
                                                  bool query_fp16 = false,
                                                  const int32_t* page_table = nullptr,
                                                  int kv_stride_capacity = 0,
                                                  const T* fallback_key = nullptr,
                                                  const T* fallback_value = nullptr,
                                                  const T* output_gate = nullptr) {
  const int block = static_cast<int>(blockIdx.x);
  if (block >= block_count) {
    return;
  }

  const int stride_cap = kv_stride_capacity > 0 ? kv_stride_capacity : main_capacity;

  const int head = block % num_heads;
  const int row = block / num_heads;
  const int b = row / sequence_length;
  const int s = row - b * sequence_length;
  const int h = static_cast<int>(threadIdx.x);
  const int lane = h & 31;
  const int warp = h >> 5;
  const int warp_count = static_cast<int>(blockDim.x) >> 5;
  const int kv_head = head / (num_heads / kv_num_heads);
  const int64_t total_length_64 = static_cast<int64_t>(seqlens_k[b]) + 1;
  const bool valid_length = total_length_64 >= sequence_length && total_length_64 <= main_capacity;
  const int total_length = valid_length ? static_cast<int>(total_length_64) : 0;
  const int query_position = valid_length ? total_length - sequence_length + s : -1;
  const T* query_head = query + (static_cast<int64_t>(row) * num_heads + head) * head_size;

  int local_start = 0;
  int local_count = 0;
  if (local_plus_selected) {
    local_start = max(0, query_position - local_window_size + 1);
    const int local_end = min(query_position, min(total_length, main_capacity) - 1);
    local_count = max(0, local_end - local_start + 1);
  }
  int selected_count = selected_counts[row];
  selected_count = max(0, min(selected_count, max_selected));
  const int candidate_count = local_count + selected_count;
  const int32_t* row_indices =
      max_selected == 0 ? selected_indices : selected_indices + static_cast<int64_t>(row) * max_selected;

  extern __shared__ float shared[];
  float* logits = shared;
  float* reduction = logits + candidate_capacity;
  T* shared_query = reinterpret_cast<T*>(reduction + blockDim.x);
  if (h < head_size && !(fp16_cache || query_fp16)) {
    shared_query[h] = query_head[h];
  }
  __syncthreads();

  for (int candidate = warp; candidate < candidate_count; candidate += warp_count) {
    int index;
    int phys_index = -1;
    const T* key_src = main_key;
    int eff_stride = stride_cap;
    const T* key_head = nullptr;
    bool valid = true;
    if (candidate < local_count) {
      index = local_start + candidate;
      phys_index = index;
      if (page_table != nullptr) {
        const int sl = page_table[index >> 2];
        if (sl >= 0) {
          phys_index = (sl << 2) | (index & 3);
        } else if (fallback_key != nullptr) {
          key_src = fallback_key;
          eff_stride = main_capacity;
        } else {
          valid = false;
        }
      }
      if (valid) {
        const int64_t offset =
            ((static_cast<int64_t>(b) * kv_num_heads + kv_head) * eff_stride + phys_index) * head_size;
        key_head = (quantized_cache || fp16_cache) ? nullptr : key_src + offset;
      }
    } else {
      index = row_indices[candidate - local_count];
      if (selected_from_auxiliary) {
        valid = index >= 0 && index < auxiliary_sequence_length;
        if (valid) {
          const int64_t offset =
              ((static_cast<int64_t>(b) * kv_num_heads + kv_head) * auxiliary_sequence_length + index) * head_size;
          key_head = auxiliary_key + offset;
        }
      } else {
        valid = index >= 0 && index < total_length && index <= query_position && index < main_capacity;
        if (local_plus_selected && index >= local_start && index <= query_position) {
          valid = false;
        }
        phys_index = index;
        if (valid && page_table != nullptr) {
          const int sl = page_table[index >> 2];
          if (sl >= 0) {
            phys_index = (sl << 2) | (index & 3);
          } else if (fallback_key != nullptr) {
            key_src = fallback_key;
            eff_stride = main_capacity;
          } else {
            valid = false;
          }
        }
        if (valid) {
          const int64_t offset =
              ((static_cast<int64_t>(b) * kv_num_heads + kv_head) * eff_stride + phys_index) * head_size;
          key_head = (quantized_cache || fp16_cache) ? nullptr : key_src + offset;
        }
      }
    }

    float dot = 0.0f;
    if (valid) {
      for (int d = lane; d < head_size; d += 32) {
        const bool from_main = (candidate < local_count || !selected_from_auxiliary);
        const bool quantized = quantized_cache && from_main;
        const bool fp16 = fp16_cache && from_main;
        const int64_t offset =
            ((static_cast<int64_t>(b) * kv_num_heads + kv_head) * eff_stride + phys_index) * head_size + d;
        const float key_value = quantized
                                    ? static_cast<float>(reinterpret_cast<const int8_t*>(key_src)[offset]) *
                                          key_scale[kv_head * head_size + d]
                                    : (fp16 ? ToFloat(reinterpret_cast<const half*>(key_src)[offset])
                                            : ToFloat(key_head[d]));
        const float q_val =
            (fp16_cache || query_fp16)
                ? ToFloat(reinterpret_cast<const half*>(query)[(static_cast<int64_t>(row) * num_heads + head) * head_size + d])
                : ToFloat(shared_query[d]);
        dot += q_val * key_value;
      }
      for (int offset = 16; offset > 0; offset >>= 1) {
        dot += __shfl_down_sync(0xffffffff, dot, offset);
      }
    }
    if (lane == 0) {
      logits[candidate] = valid ? dot * scale : -CUDART_INF_F;
    }
  }
  __syncthreads();

  float thread_max = use_smooth_softmax && h == 0
                         ? (head_sink == nullptr ? 0.0f : ToFloat(head_sink[head]))
                         : -FLT_MAX;
  for (int candidate = h; candidate < candidate_count; candidate += static_cast<int>(blockDim.x)) {
    thread_max = fmaxf(thread_max, logits[candidate]);
  }
  reduction[h] = thread_max;
  __syncthreads();
  for (unsigned int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (h < static_cast<int>(stride)) {
      reduction[h] = fmaxf(reduction[h], reduction[h + stride]);
    }
    __syncthreads();
  }
  const float max_logit = reduction[0];
  __syncthreads();

  float thread_sum = 0.0f;
  if (use_smooth_softmax && h == 0) {
    const float sink = head_sink == nullptr ? 0.0f : ToFloat(head_sink[head]);
    thread_sum = expf(sink - max_logit);
  }
  for (int candidate = h; candidate < candidate_count; candidate += static_cast<int>(blockDim.x)) {
    const float logit = logits[candidate];
    const float weight = logit == -CUDART_INF_F ? 0.0f : expf(logit - max_logit);
    logits[candidate] = weight;
    thread_sum += weight;
  }
  reduction[h] = thread_sum;
  __syncthreads();
  for (unsigned int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (h < static_cast<int>(stride)) {
      reduction[h] += reduction[h + stride];
    }
    __syncthreads();
  }
  const float denominator = reduction[0];
  __syncthreads();

  if (h < head_size) {
    float accumulator = 0.0f;
    for (int candidate = 0; candidate < candidate_count; ++candidate) {
      const float weight = logits[candidate];
      int index;
      int phys_index = -1;
      const T* val_src = main_value;
      int eff_stride = stride_cap;
      const T* value_head;
      if (candidate < local_count) {
        index = local_start + candidate;
        phys_index = index;
        if (page_table != nullptr) {
          const int sl = page_table[index >> 2];
          if (sl >= 0) {
            phys_index = (sl << 2) | (index & 3);
          } else if (fallback_value != nullptr) {
            val_src = fallback_value;
            eff_stride = main_capacity;
          } else {
            continue;
          }
        }
        const int64_t offset =
            ((static_cast<int64_t>(b) * kv_num_heads + kv_head) * eff_stride + phys_index) * head_size;
        value_head = (quantized_cache || fp16_cache) ? nullptr : val_src + offset;
      } else {
        index = row_indices[candidate - local_count];
        if (selected_from_auxiliary
                ? index < 0 || index >= auxiliary_sequence_length
                : index < 0 || index >= total_length || index > query_position || index >= main_capacity ||
                      (local_plus_selected && index >= local_start)) {
          continue;
        }
        if (selected_from_auxiliary) {
          const int64_t offset =
              ((static_cast<int64_t>(b) * kv_num_heads + kv_head) * auxiliary_sequence_length + index) * head_size;
          value_head = auxiliary_value + offset;
        } else {
          phys_index = index;
          if (page_table != nullptr) {
            const int sl = page_table[index >> 2];
            if (sl >= 0) {
              phys_index = (sl << 2) | (index & 3);
            } else if (fallback_value != nullptr) {
              val_src = fallback_value;
              eff_stride = main_capacity;
            } else {
              continue;
            }
          }
          const int64_t offset =
              ((static_cast<int64_t>(b) * kv_num_heads + kv_head) * eff_stride + phys_index) * head_size;
          value_head = (quantized_cache || fp16_cache) ? nullptr : val_src + offset;
        }
      }
      const bool from_main = (candidate < local_count || !selected_from_auxiliary);
      const bool quantized = quantized_cache && from_main;
      const bool fp16 = fp16_cache && from_main;
      const int64_t offset =
          ((static_cast<int64_t>(b) * kv_num_heads + kv_head) * eff_stride + phys_index) * head_size + h;
      const float value = quantized
                              ? static_cast<float>(reinterpret_cast<const int8_t*>(val_src)[offset]) *
                                    value_scale[kv_head * head_size + h]
                              : (fp16 ? ToFloat(reinterpret_cast<const half*>(val_src)[offset])
                                      : ToFloat(value_head[h]));
      accumulator += weight * value;
    }

    const int64_t output_offset =
        (static_cast<int64_t>(row) * num_heads + head) * head_size + h;
    float out_val = denominator == 0.0f ? 0.0f : (accumulator / denominator);
    if (output_gate != nullptr) {
      out_val *= dsa_prefill::SigmoidGate(ToFloat(output_gate[output_offset]));
    }
    output[output_offset] = FromFloat<T>(out_val);
  }
}

template <typename T, int kQueryHeadsPerBlock, bool kFp16Cache = false>
__global__ void GroupedPrefillDynamicSparseAttentionKernel(
    const T* query,
    const T* main_key,
    const T* main_value,
    const T* auxiliary_key,
    const T* auxiliary_value,
    const int32_t* selected_indices,
    const int32_t* selected_counts,
    const int32_t* seqlens_k,
    const T* head_sink,
    T* output,
    int block_count,
    int sequence_length,
    int num_heads,
    int kv_num_heads,
    int head_size,
    int main_capacity,
    int auxiliary_sequence_length,
    int max_selected,
    int local_window_size,
    float scale,
    bool local_plus_selected,
    bool selected_from_auxiliary,
    bool use_smooth_softmax,
    const T* output_gate = nullptr) {
  const int block = static_cast<int>(blockIdx.x);
  if (block >= block_count) {
    return;
  }

  const int query_heads_per_kv = num_heads / kv_num_heads;
  const int head_tiles = (query_heads_per_kv + kQueryHeadsPerBlock - 1) / kQueryHeadsPerBlock;
  const int row = block / (kv_num_heads * head_tiles);
  const int kv_tile = block - row * kv_num_heads * head_tiles;
  const int kv_head = kv_tile / head_tiles;
  const int head_tile = kv_tile - kv_head * head_tiles;
  const int group_head = head_tile * kQueryHeadsPerBlock + static_cast<int>(threadIdx.x) / 32;
  const bool active_head = group_head < query_heads_per_kv;
  const int head = kv_head * query_heads_per_kv + group_head;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int b = row / sequence_length;
  const int s = row - b * sequence_length;
  const int64_t total_length_64 = static_cast<int64_t>(seqlens_k[b]) + 1;
  const bool valid_length = total_length_64 >= sequence_length && total_length_64 <= main_capacity;
  const int total_length = valid_length ? static_cast<int>(total_length_64) : 0;
  const int query_position = valid_length ? total_length - sequence_length + s : -1;

  int local_start = 0;
  int local_count = 0;
  if (local_plus_selected) {
    local_start = max(0, query_position - local_window_size + 1);
    const int local_end = min(query_position, min(total_length, main_capacity) - 1);
    local_count = max(0, local_end - local_start + 1);
  }
  const int selected_count = max(0, min(selected_counts[row], max_selected));
  const int candidate_count = local_count + selected_count;
  const int32_t* row_indices =
      max_selected == 0 ? selected_indices : selected_indices + static_cast<int64_t>(row) * max_selected;

  using CacheT = std::conditional_t<kFp16Cache, half, T>;
  extern __shared__ unsigned char shared_bytes[];
  CacheT* shared_key = reinterpret_cast<CacheT*>(shared_bytes);
  CacheT* shared_value = shared_key + kGroupedPrefillCandidatesPerTile * head_size;
  __shared__ bool candidate_valid[kGroupedPrefillCandidatesPerTile];
  __shared__ half mma_query[kGroupedPrefillQueryHeadsPerBlock * 256];
  __shared__ float mma_scores[kGroupedPrefillQueryHeadsPerBlock * kGroupedPrefillCandidatesPerTile];

  constexpr int kValuesPerLane = 8;
  float query_values[kValuesPerLane]{};
  float accumulator[kValuesPerLane]{};
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  if constexpr (std::is_same_v<T, half>) {
    const int group_head_base = head_tile * kQueryHeadsPerBlock;
    for (int index = static_cast<int>(threadIdx.x);
         index < kGroupedPrefillQueryHeadsPerBlock * head_size;
         index += static_cast<int>(blockDim.x)) {
      const int local_head = index / head_size;
      const int head_offset = index - local_head * head_size;
      const int staged_group_head = group_head_base + local_head;
      mma_query[index] = staged_group_head < query_heads_per_kv
                             ? query[(static_cast<int64_t>(row) * num_heads +
                                      kv_head * query_heads_per_kv + staged_group_head) *
                                         head_size +
                                     head_offset]
                             : half{0.0f};
    }
    __syncthreads();
  } else
#endif
      if (active_head) {
    const CacheT* query_head =
        reinterpret_cast<const CacheT*>(query) + (static_cast<int64_t>(row) * num_heads + head) * head_size;
#pragma unroll
    for (int i = 0; i < kValuesPerLane; ++i) {
      query_values[i] = ToFloat(query_head[lane + i * 32]);
    }
  }

  float running_max = -FLT_MAX;
  float running_sum = 0.0f;
  if (active_head && use_smooth_softmax) {
    running_max = head_sink == nullptr ? 0.0f : ToFloat(head_sink[head]);
    running_sum = 1.0f;
  }

  for (int candidate_start = 0; candidate_start < candidate_count;
       candidate_start += kGroupedPrefillCandidatesPerTile) {
    const int tile_count = min(kGroupedPrefillCandidatesPerTile, candidate_count - candidate_start);
    const int load_warp = static_cast<int>(threadIdx.x) / 32;
    const int load_lane = static_cast<int>(threadIdx.x) & 31;
    for (int load_candidate = load_warp; load_candidate < tile_count;
         load_candidate += kQueryHeadsPerBlock) {
      int candidate_index = 0;
      int candidate_is_auxiliary = 0;
      int is_valid = 0;
      if (load_lane == 0) {
        const int candidate = candidate_start + load_candidate;
        is_valid = valid_length;
        if (candidate < local_count) {
          candidate_index = local_start + candidate;
        } else {
          candidate_index = row_indices[candidate - local_count];
          candidate_is_auxiliary = selected_from_auxiliary;
          if (selected_from_auxiliary) {
            is_valid = is_valid && candidate_index >= 0 &&
                       candidate_index < auxiliary_sequence_length;
          } else {
            is_valid = is_valid && candidate_index >= 0 && candidate_index < total_length &&
                       candidate_index <= query_position && candidate_index < main_capacity;
            if (local_plus_selected && candidate_index >= local_start &&
                candidate_index <= query_position) {
              is_valid = false;
            }
          }
        }
        candidate_valid[load_candidate] = is_valid;
      }
      candidate_index = __shfl_sync(0xffffffff, candidate_index, 0);
      candidate_is_auxiliary = __shfl_sync(0xffffffff, candidate_is_auxiliary, 0);
      is_valid = __shfl_sync(0xffffffff, is_valid, 0);

      const int shared_offset = load_candidate * head_size;
      if (is_valid) {
        const int64_t source_length = candidate_is_auxiliary
                                          ? auxiliary_sequence_length
                                          : main_capacity;
        const int64_t offset =
            ((static_cast<int64_t>(b) * kv_num_heads + kv_head) * source_length +
             candidate_index) *
            head_size;
        if constexpr (kFp16Cache) {
          if (candidate_is_auxiliary) {
            for (int d = load_lane; d < head_size; d += 32) {
              shared_key[shared_offset + d] = FromFloat<half>(ToFloat(auxiliary_key[offset + d]));
              shared_value[shared_offset + d] = FromFloat<half>(ToFloat(auxiliary_value[offset + d]));
            }
          } else {
            const half* key_head = reinterpret_cast<const half*>(main_key) + offset;
            const half* value_head = reinterpret_cast<const half*>(main_value) + offset;
            StageHeadRow(shared_key + shared_offset, key_head, load_lane, head_size);
            StageHeadRow(shared_value + shared_offset, value_head, load_lane, head_size);
          }
        } else {
          const T* key_head = candidate_is_auxiliary
                                  ? auxiliary_key + offset
                                  : main_key + offset;
          const T* value_head = candidate_is_auxiliary
                                    ? auxiliary_value + offset
                                    : main_value + offset;
          StageHeadRow(shared_key + shared_offset, key_head, load_lane, head_size);
          StageHeadRow(shared_value + shared_offset, value_head, load_lane, head_size);
        }
      }
    }
    __syncthreads();

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if constexpr (std::is_same_v<T, half>) {
      if (threadIdx.x < 32) {
        const int mma_lane = static_cast<int>(threadIdx.x);
        const int row_pair = mma_lane >> 2;
        const int k_pair = (mma_lane & 3) * 2;
        float score_fragment[4]{};
        for (int k_start = 0; k_start < head_size; k_start += 16) {
          const int first_k = k_start + k_pair;
          const int second_k = first_k + 8;
          uint32_t query_fragment[4]{};
          if (row_pair < kGroupedPrefillQueryHeadsPerBlock) {
            query_fragment[0] = *reinterpret_cast<const uint32_t*>(
                mma_query + row_pair * head_size + first_k);
            query_fragment[2] = *reinterpret_cast<const uint32_t*>(
                mma_query + row_pair * head_size + second_k);
          }
          const uint32_t key_fragment[2]{
              *reinterpret_cast<const uint32_t*>(
                  shared_key + row_pair * head_size + first_k),
              *reinterpret_cast<const uint32_t*>(
                  shared_key + row_pair * head_size + second_k)};
          MmaM16N8K16(score_fragment, query_fragment, key_fragment);
        }
        const int score_column = (mma_lane & 3) * 2;
        if (row_pair < kGroupedPrefillQueryHeadsPerBlock) {
          mma_scores[row_pair * kGroupedPrefillCandidatesPerTile + score_column] = score_fragment[0];
          mma_scores[row_pair * kGroupedPrefillCandidatesPerTile + score_column + 1] = score_fragment[1];
        }
      }
      __syncthreads();
    }
#endif

    for (int tile_candidate = 0; tile_candidate < tile_count; ++tile_candidate) {
      if (active_head && candidate_valid[tile_candidate]) {
        const int shared_offset = tile_candidate * head_size;
        float score;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        if constexpr (std::is_same_v<T, half>) {
          score = mma_scores[static_cast<int>(threadIdx.x) / 32 *
                                 kGroupedPrefillCandidatesPerTile +
                             tile_candidate] *
                  scale;
        } else
#endif
        {
          float dot = 0.0f;
#pragma unroll
          for (int i = 0; i < kValuesPerLane; ++i) {
            dot += query_values[i] * ToFloat(shared_key[shared_offset + lane + i * 32]);
          }
          for (int offset = 16; offset > 0; offset >>= 1) {
            dot += __shfl_down_sync(0xffffffff, dot, offset);
          }
          score = __shfl_sync(0xffffffff, dot, 0) * scale;
        }
        const float next_max = fmaxf(running_max, score);
        const float old_scale = running_sum == 0.0f ? 0.0f : expf(running_max - next_max);
        const float weight = expf(score - next_max);
#pragma unroll
        for (int i = 0; i < kValuesPerLane; ++i) {
          accumulator[i] = accumulator[i] * old_scale +
                           weight * ToFloat(shared_value[shared_offset + lane + i * 32]);
        }
        running_max = next_max;
        running_sum = running_sum * old_scale + weight;
      }
    }
    __syncthreads();
  }

  if (active_head) {
    const int64_t head_base = (static_cast<int64_t>(row) * num_heads + head) * head_size;
    T* output_head = output + head_base;
#pragma unroll
    for (int i = 0; i < kValuesPerLane; ++i) {
      const int ch = lane + i * 32;
      float out_val = running_sum == 0.0f ? 0.0f : (accumulator[i] / running_sum);
      if (output_gate != nullptr) {
        out_val *= dsa_prefill::SigmoidGate(ToFloat(output_gate[head_base + ch]));
      }
      output_head[ch] = FromFloat<T>(out_val);
    }
  }
}

__device__ __forceinline__ float4 DequantizeCacheWord(uint32_t packed, float4 scales) {
  return make_float4(
      static_cast<float>(static_cast<int32_t>(packed << 24) >> 24) * scales.x,
      static_cast<float>(static_cast<int32_t>(packed << 16) >> 24) * scales.y,
      static_cast<float>(static_cast<int32_t>(packed << 8) >> 24) * scales.z,
      static_cast<float>(static_cast<int32_t>(packed) >> 24) * scales.w);
}

template <typename T, int kQueryHeadsPerBlock, bool kWarpLocalMetadata,
          bool kQuantizedCache = false, bool kVectorizedStaging = false, bool kFp16Cache = false>
__global__ void GroupedDecodeDynamicSparseAttentionKernel(
    const T* query,
    const T* main_key,
    const T* main_value,
    const T* auxiliary_key,
    const T* auxiliary_value,
    const int32_t* selected_indices,
    const int32_t* selected_counts,
    const int32_t* seqlens_k,
    const T* head_sink,
    float* partial_max,
    float* partial_sum,
    float* partial_output,
    int grouped_block_count,
    int split_count,
    int sequence_length,
    int num_heads,
    int kv_num_heads,
    int head_size,
    int main_capacity,
    int auxiliary_sequence_length,
    int max_selected,
    int local_window_size,
    float scale,
    bool local_plus_selected,
    bool selected_from_auxiliary,
    bool use_smooth_softmax,
    const float* key_scale,
    const float* value_scale,
    bool query_fp16 = false,
    const int32_t* page_table = nullptr,
    int kv_stride_capacity = 0,
    const T* fallback_key = nullptr,
    const T* fallback_value = nullptr) {
  const int block = static_cast<int>(blockIdx.x);
  if (block >= grouped_block_count) {
    return;
  }
  const int stride_cap = kv_stride_capacity > 0 ? kv_stride_capacity : main_capacity;

  const int split = block % split_count;
  const int grouped_block = block / split_count;
  const int query_heads_per_kv = num_heads / kv_num_heads;
  const int head_tiles = (query_heads_per_kv + kQueryHeadsPerBlock - 1) / kQueryHeadsPerBlock;
  const int row = grouped_block / (kv_num_heads * head_tiles);
  const int b = row / sequence_length;
  const int s = row - b * sequence_length;
  const int kv_tile = grouped_block - row * kv_num_heads * head_tiles;
  const int kv_head = kv_tile / head_tiles;
  const int head_tile = kv_tile - kv_head * head_tiles;
  const int group_head = head_tile * kQueryHeadsPerBlock + static_cast<int>(threadIdx.x) / 32;
  const bool active_head = group_head < query_heads_per_kv;
  const int head = kv_head * query_heads_per_kv + group_head;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int64_t total_length_64 = static_cast<int64_t>(seqlens_k[b]) + 1;
  const bool valid_length = total_length_64 >= sequence_length && total_length_64 <= main_capacity;
  const int total_length = valid_length ? static_cast<int>(total_length_64) : 0;
  const int query_position = valid_length ? total_length - sequence_length + s : -1;

  int local_start = 0;
  int local_count = 0;
  if (local_plus_selected) {
    local_start = max(0, query_position - local_window_size + 1);
    const int local_end = min(query_position, min(total_length, main_capacity) - 1);
    local_count = max(0, local_end - local_start + 1);
  }
  const int selected_count = max(0, min(selected_counts[row], max_selected));
  const int candidate_count = local_count + selected_count;
  constexpr int kCandidatesPerSplit = kQuantizedCache ? kGroupedQuantizedDecodeCandidatesPerSplit
                                                      : kGroupedDecodeCandidatesPerSplit;
  const int candidate_begin = split * kCandidatesPerSplit;
  const int32_t* row_indices =
      max_selected == 0 ? selected_indices : selected_indices + static_cast<int64_t>(row) * max_selected;

  extern __shared__ unsigned char shared_bytes[];
  using CacheT = std::conditional_t<kFp16Cache, half, T>;
  using SharedT = std::conditional_t<kQuantizedCache, float, CacheT>;
  SharedT* shared_key = reinterpret_cast<SharedT*>(shared_bytes);
  SharedT* shared_value = shared_key + kGroupedPrefillCandidatesPerTile * head_size;
  __shared__ int candidate_indices[kGroupedPrefillCandidatesPerTile];
  __shared__ bool candidate_valid[kGroupedPrefillCandidatesPerTile];
  __shared__ bool candidate_sources[kGroupedPrefillCandidatesPerTile];
  constexpr int kMmaHeads = (std::is_same_v<T, half> && !kQuantizedCache) ? kQueryHeadsPerBlock : 1;
  __shared__ half mma_query[kMmaHeads * 256];
  __shared__ float mma_scores[kMmaHeads * kGroupedPrefillCandidatesPerTile];

  constexpr int kValuesPerLane = 8;
  float query_values[kValuesPerLane]{};
  float accumulator[kValuesPerLane]{};
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  if constexpr (std::is_same_v<T, half> && !kQuantizedCache) {
    const int group_head_base = head_tile * kQueryHeadsPerBlock;
    for (int index = static_cast<int>(threadIdx.x);
         index < kQueryHeadsPerBlock * head_size;
         index += static_cast<int>(blockDim.x)) {
      const int local_head = index / head_size;
      const int head_offset = index - local_head * head_size;
      const int staged_group_head = group_head_base + local_head;
      mma_query[index] = staged_group_head < query_heads_per_kv
                             ? query[(static_cast<int64_t>(row) * num_heads +
                                      kv_head * query_heads_per_kv + staged_group_head) *
                                         head_size +
                                     head_offset]
                             : half{0.0f};
    }
    __syncthreads();
  } else
#endif
      if (active_head) {
    const int64_t head_base = (static_cast<int64_t>(row) * num_heads + head) * head_size;
    if (kFp16Cache || query_fp16) {
      const half* query_head = reinterpret_cast<const half*>(query) + head_base;
#pragma unroll
      for (int i = 0; i < kValuesPerLane; ++i) {
        query_values[i] = ToFloat(query_head[lane + i * 32]);
      }
    } else {
      const CacheT* query_head = reinterpret_cast<const CacheT*>(query) + head_base;
#pragma unroll
      for (int i = 0; i < kValuesPerLane; ++i) {
        query_values[i] = ToFloat(query_head[lane + i * 32]);
      }
    }
  }

  float running_max = -FLT_MAX;
  float running_sum = 0.0f;
  if (active_head && split == 0 && use_smooth_softmax) {
    running_max = head_sink == nullptr ? 0.0f : ToFloat(head_sink[head]);
    running_sum = 1.0f;
  }

  for (int candidate_start = candidate_begin; candidate_start < candidate_count;) {
    const int tile_count = min(kGroupedPrefillCandidatesPerTile, candidate_count - candidate_start);
    const int load_candidate = static_cast<int>(threadIdx.x) / 32;
    const int load_lane = static_cast<int>(threadIdx.x) & 31;
    int candidate_index = 0;
    int candidate_is_auxiliary = 0;
    int is_valid = 0;
    if constexpr (!kWarpLocalMetadata) {
      if (threadIdx.x < tile_count) {
        const int tile_candidate = static_cast<int>(threadIdx.x);
        const int candidate = candidate_start + tile_candidate;
        candidate_valid[tile_candidate] = total_length > 0 && total_length <= main_capacity;
        candidate_sources[tile_candidate] = false;
        if (candidate < local_count) {
          candidate_indices[tile_candidate] = local_start + candidate;
        } else {
          candidate_indices[tile_candidate] = row_indices[candidate - local_count];
          candidate_sources[tile_candidate] = selected_from_auxiliary;
          if (selected_from_auxiliary) {
            candidate_valid[tile_candidate] =
                candidate_valid[tile_candidate] && candidate_indices[tile_candidate] >= 0 &&
                candidate_indices[tile_candidate] < auxiliary_sequence_length;
          } else {
            candidate_valid[tile_candidate] =
                candidate_valid[tile_candidate] && candidate_indices[tile_candidate] >= 0 &&
                candidate_indices[tile_candidate] < total_length &&
                candidate_indices[tile_candidate] <= query_position;
            if (local_plus_selected && candidate_indices[tile_candidate] >= local_start) {
              candidate_valid[tile_candidate] = false;
            }
          }
        }
      }
      __syncthreads();
    }
    if (load_candidate < tile_count) {
      if constexpr (kWarpLocalMetadata) {
        if (load_lane == 0) {
          const int candidate = candidate_start + load_candidate;
          is_valid = total_length > 0 && total_length <= main_capacity;
          if (candidate < local_count) {
            candidate_index = local_start + candidate;
          } else {
            candidate_index = row_indices[candidate - local_count];
            candidate_is_auxiliary = selected_from_auxiliary;
            if (selected_from_auxiliary) {
              is_valid = is_valid && candidate_index >= 0 &&
                         candidate_index < auxiliary_sequence_length;
            } else {
              is_valid = is_valid && candidate_index >= 0 && candidate_index < total_length &&
                         candidate_index <= query_position;
              if (local_plus_selected && candidate_index >= local_start) {
                is_valid = false;
              }
            }
          }
          candidate_valid[load_candidate] = is_valid;
        }
        candidate_index = __shfl_sync(0xffffffff, candidate_index, 0);
        candidate_is_auxiliary = __shfl_sync(0xffffffff, candidate_is_auxiliary, 0);
        is_valid = __shfl_sync(0xffffffff, is_valid, 0);
      } else {
        candidate_index = candidate_indices[load_candidate];
        candidate_is_auxiliary = candidate_sources[load_candidate];
        is_valid = candidate_valid[load_candidate];
      }

      const int shared_offset = load_candidate * head_size;
      const T* eff_main_key = main_key;
      const T* eff_main_value = main_value;
      int64_t eff_main_stride = stride_cap;
      if (is_valid && !candidate_is_auxiliary && page_table != nullptr) {
        const int sl = page_table[candidate_index >> 2];
        if (sl >= 0) {
          candidate_index = (sl << 2) | (candidate_index & 3);
        } else if (fallback_key != nullptr && fallback_value != nullptr) {
          eff_main_key = fallback_key;
          eff_main_value = fallback_value;
          eff_main_stride = main_capacity;
        } else {
          is_valid = 0;
          if (load_lane == 0) candidate_valid[load_candidate] = false;
        }
      }
      if (is_valid) {
        const int64_t source_length = candidate_is_auxiliary
                                          ? auxiliary_sequence_length
                                          : eff_main_stride;
        const int64_t offset =
            ((static_cast<int64_t>(b) * kv_num_heads + kv_head) * source_length +
             candidate_index) *
            head_size;
        if constexpr (kQuantizedCache && kVectorizedStaging) {
          const int d = load_lane * 8;
          float4* staged_key = reinterpret_cast<float4*>(shared_key + shared_offset + d);
          float4* staged_value = reinterpret_cast<float4*>(shared_value + shared_offset + d);
          if (candidate_is_auxiliary) {
            const uint4 packed_key = __ldg(reinterpret_cast<const uint4*>(auxiliary_key + offset + d));
            const uint4 packed_value = __ldg(reinterpret_cast<const uint4*>(auxiliary_value + offset + d));
            const T* key = reinterpret_cast<const T*>(&packed_key);
            const T* value = reinterpret_cast<const T*>(&packed_value);
            staged_key[0] = make_float4(ToFloat(key[0]), ToFloat(key[1]), ToFloat(key[2]), ToFloat(key[3]));
            staged_key[1] = make_float4(ToFloat(key[4]), ToFloat(key[5]), ToFloat(key[6]), ToFloat(key[7]));
            staged_value[0] = make_float4(ToFloat(value[0]), ToFloat(value[1]), ToFloat(value[2]), ToFloat(value[3]));
            staged_value[1] = make_float4(ToFloat(value[4]), ToFloat(value[5]), ToFloat(value[6]), ToFloat(value[7]));
          } else {
            const uint2 packed_key = __ldg(reinterpret_cast<const uint2*>(
                reinterpret_cast<const int8_t*>(eff_main_key) + offset + d));
            const uint2 packed_value = __ldg(reinterpret_cast<const uint2*>(
                reinterpret_cast<const int8_t*>(eff_main_value) + offset + d));
            const float4* key_scales = reinterpret_cast<const float4*>(key_scale + kv_head * head_size + d);
            const float4* value_scales = reinterpret_cast<const float4*>(value_scale + kv_head * head_size + d);
            staged_key[0] = DequantizeCacheWord(packed_key.x, __ldg(key_scales));
            staged_key[1] = DequantizeCacheWord(packed_key.y, __ldg(key_scales + 1));
            staged_value[0] = DequantizeCacheWord(packed_value.x, __ldg(value_scales));
            staged_value[1] = DequantizeCacheWord(packed_value.y, __ldg(value_scales + 1));
          }
        } else if constexpr (kQuantizedCache) {
          for (int d = load_lane; d < head_size; d += 32) {
            const int channel = kv_head * head_size + d;
            shared_key[shared_offset + d] =
                candidate_is_auxiliary
                    ? ToFloat(auxiliary_key[offset + d])
                    : static_cast<float>(reinterpret_cast<const int8_t*>(eff_main_key)[offset + d]) *
                          key_scale[channel];
            shared_value[shared_offset + d] =
                candidate_is_auxiliary
                    ? ToFloat(auxiliary_value[offset + d])
                    : static_cast<float>(reinterpret_cast<const int8_t*>(eff_main_value)[offset + d]) *
                          value_scale[channel];
          }
        } else if constexpr (kFp16Cache) {
          if (candidate_is_auxiliary) {
            for (int d = load_lane; d < head_size; d += 32) {
              shared_key[shared_offset + d] = FromFloat<half>(ToFloat(auxiliary_key[offset + d]));
              shared_value[shared_offset + d] = FromFloat<half>(ToFloat(auxiliary_value[offset + d]));
            }
          } else {
            const half* key_head = reinterpret_cast<const half*>(eff_main_key) + offset;
            const half* value_head = reinterpret_cast<const half*>(eff_main_value) + offset;
            StageHeadRow(shared_key + shared_offset, key_head, load_lane, head_size);
            StageHeadRow(shared_value + shared_offset, value_head, load_lane, head_size);
          }
        } else {
          const T* key_head = candidate_is_auxiliary ? auxiliary_key + offset : eff_main_key + offset;
          const T* value_head = candidate_is_auxiliary ? auxiliary_value + offset : eff_main_value + offset;
          StageHeadRow(shared_key + shared_offset, key_head, load_lane, head_size);
          StageHeadRow(shared_value + shared_offset, value_head, load_lane, head_size);
        }
      }
    }
    __syncthreads();

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if constexpr (std::is_same_v<T, half> && !kQuantizedCache) {
      if (threadIdx.x < 32) {
        const int mma_lane = static_cast<int>(threadIdx.x);
        const int row_pair = mma_lane >> 2;
        const int second_row = row_pair + 8;
        const int k_pair = (mma_lane & 3) * 2;
        float score_fragment[4]{};
        for (int k_start = 0; k_start < head_size; k_start += 16) {
          const int first_k = k_start + k_pair;
          const int second_k = first_k + 8;
          const uint32_t query_fragment[4]{
              *reinterpret_cast<const uint32_t*>(
                  mma_query + row_pair * head_size + first_k),
              second_row < kQueryHeadsPerBlock
                  ? *reinterpret_cast<const uint32_t*>(
                        mma_query + second_row * head_size + first_k)
                  : 0u,
              *reinterpret_cast<const uint32_t*>(
                  mma_query + row_pair * head_size + second_k),
              second_row < kQueryHeadsPerBlock
                  ? *reinterpret_cast<const uint32_t*>(
                        mma_query + second_row * head_size + second_k)
                  : 0u};
          const uint32_t key_fragment[2]{
              *reinterpret_cast<const uint32_t*>(
                  shared_key + row_pair * head_size + first_k),
              *reinterpret_cast<const uint32_t*>(
                  shared_key + row_pair * head_size + second_k)};
          MmaM16N8K16(score_fragment, query_fragment, key_fragment);
        }
        const int score_column = (mma_lane & 3) * 2;
        mma_scores[row_pair * kGroupedPrefillCandidatesPerTile + score_column] = score_fragment[0];
        mma_scores[row_pair * kGroupedPrefillCandidatesPerTile + score_column + 1] = score_fragment[1];
        if (second_row < kQueryHeadsPerBlock) {
          mma_scores[second_row * kGroupedPrefillCandidatesPerTile + score_column] = score_fragment[2];
          mma_scores[second_row * kGroupedPrefillCandidatesPerTile + score_column + 1] = score_fragment[3];
        }
      }
      __syncthreads();
    }
#endif

    for (int tile_candidate = 0; tile_candidate < tile_count; ++tile_candidate) {
      if (active_head && candidate_valid[tile_candidate]) {
        const int shared_offset = tile_candidate * head_size;
        float score;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        if constexpr (std::is_same_v<T, half> && !kQuantizedCache) {
          score = mma_scores[static_cast<int>(threadIdx.x) / 32 *
                                 kGroupedPrefillCandidatesPerTile +
                             tile_candidate] *
                  scale;
        } else
#endif
        {
          float dot = 0.0f;
#pragma unroll
          for (int i = 0; i < kValuesPerLane; ++i) {
            dot += query_values[i] * ToFloat(shared_key[shared_offset + lane + i * 32]);
          }
          for (int offset = 16; offset > 0; offset >>= 1) {
            dot += __shfl_down_sync(0xffffffff, dot, offset);
          }
          score = __shfl_sync(0xffffffff, dot, 0) * scale;
        }
        const float next_max = fmaxf(running_max, score);
        const float old_scale = running_sum == 0.0f ? 0.0f : expf(running_max - next_max);
        const float weight = expf(score - next_max);
#pragma unroll
        for (int i = 0; i < kValuesPerLane; ++i) {
          accumulator[i] = accumulator[i] * old_scale +
                           weight * ToFloat(shared_value[shared_offset + lane + i * 32]);
        }
        running_max = next_max;
        running_sum = running_sum * old_scale + weight;
      }
    }
    __syncthreads();

    candidate_start += kGroupedPrefillCandidatesPerTile;
    if (candidate_start % kCandidatesPerSplit == 0) {
      candidate_start += (split_count - 1) * kCandidatesPerSplit;
    }
  }

  if (active_head) {
    const int partial_block = (row * num_heads + head) * split_count + split;
    if (lane == 0) {
      partial_max[partial_block] = running_max;
      partial_sum[partial_block] = running_sum;
    }
#pragma unroll
    for (int i = 0; i < kValuesPerLane; ++i) {
      partial_output[static_cast<int64_t>(partial_block) * head_size + lane + i * 32] = accumulator[i];
    }
  }
}

template <typename T>
__global__ void SplitDynamicSparseAttentionKernel(const T* query,
                                                  const T* main_key,
                                                  const T* main_value,
                                                  const T* auxiliary_key,
                                                  const T* auxiliary_value,
                                                  const int32_t* selected_indices,
                                                  const int32_t* selected_counts,
                                                  const int32_t* seqlens_k,
                                                  const T* head_sink,
                                                  float* partial_max,
                                                  float* partial_sum,
                                                  float* partial_output,
                                                  T* output,
                                                  int partial_block_count,
                                                  int split_count,
                                                  int sequence_length,
                                                  int num_heads,
                                                  int kv_num_heads,
                                                  int head_size,
                                                  int main_capacity,
                                                  int auxiliary_sequence_length,
                                                  int max_selected,
                                                  int local_window_size,
                                                  float scale,
                                                  bool local_plus_selected,
                                                  bool selected_from_auxiliary,
                                                  bool use_smooth_softmax,
                                                  bool quantized_cache,
                                                  bool fp16_cache,
                                                  const float* key_scale,
                                                  const float* value_scale,
                                                  bool query_fp16 = false,
                                                  const int32_t* page_table = nullptr,
                                                  int kv_stride_capacity = 0,
                                                  const T* fallback_key = nullptr,
                                                  const T* fallback_value = nullptr,
                                                  const T* output_gate = nullptr) {
  const int partial_block = static_cast<int>(blockIdx.x);
  if (partial_block >= partial_block_count) {
    return;
  }
  const int stride_cap = kv_stride_capacity > 0 ? kv_stride_capacity : main_capacity;

  const int split = partial_block % split_count;
  const int query_block = partial_block / split_count;
  const int head = query_block % num_heads;
  const int row = query_block / num_heads;
  const int b = row / sequence_length;
  const int s = row - b * sequence_length;
  const int h = static_cast<int>(threadIdx.x);
  const int lane = h & 31;
  const int warp = h >> 5;
  const int warp_count = static_cast<int>(blockDim.x) >> 5;
  const int kv_head = head / (num_heads / kv_num_heads);
  const int64_t total_length_64 = static_cast<int64_t>(seqlens_k[b]) + 1;
  const bool valid_length = total_length_64 >= sequence_length && total_length_64 <= main_capacity;
  const int total_length = valid_length ? static_cast<int>(total_length_64) : 0;
  const int query_position = valid_length ? total_length - sequence_length + s : -1;
  const T* query_head = query + (static_cast<int64_t>(row) * num_heads + head) * head_size;

  int local_start = 0;
  int local_count = 0;
  if (local_plus_selected) {
    local_start = max(0, query_position - local_window_size + 1);
    const int local_end = min(query_position, min(total_length, main_capacity) - 1);
    local_count = max(0, local_end - local_start + 1);
  }
  const int selected_count = max(0, min(selected_counts[row], max_selected));
  const int candidate_count = local_count + selected_count;
  const int32_t* row_indices =
      max_selected == 0 ? selected_indices : selected_indices + static_cast<int64_t>(row) * max_selected;

  extern __shared__ float shared[];
  float* logits = shared;
  float* reduction = logits + kSplitCandidateSize;
  T* shared_query = reinterpret_cast<T*>(reduction + blockDim.x);
  if (h < head_size && !(fp16_cache || query_fp16)) {
    shared_query[h] = query_head[h];
  }
  __syncthreads();

  float running_max = use_smooth_softmax && split == 0
                          ? (head_sink == nullptr ? 0.0f : ToFloat(head_sink[head]))
                          : -FLT_MAX;
  float running_sum = use_smooth_softmax && split == 0 ? 1.0f : 0.0f;
  float running_accumulator = 0.0f;
  const int candidate_stride = split_count * kSplitCandidateSize;
  for (int candidate_start = split * kSplitCandidateSize;
       candidate_start < candidate_count;
       candidate_start += candidate_stride) {
    const int split_candidate_count =
        min(kSplitCandidateSize, candidate_count - candidate_start);

    for (int split_candidate = warp; split_candidate < split_candidate_count;
         split_candidate += warp_count) {
      const int candidate = candidate_start + split_candidate;
      int index;
      int phys_index = -1;
      const T* key_src = main_key;
      int eff_stride = stride_cap;
      const T* key_head = nullptr;
      bool valid = true;
      if (candidate < local_count) {
        index = local_start + candidate;
        phys_index = index;
        if (page_table != nullptr) {
          const int sl = page_table[index >> 2];
          if (sl >= 0) {
            phys_index = (sl << 2) | (index & 3);
          } else if (fallback_key != nullptr) {
            key_src = fallback_key;
            eff_stride = main_capacity;
          } else {
            valid = false;
          }
        }
        if (valid) {
          const int64_t offset =
              ((static_cast<int64_t>(b) * kv_num_heads + kv_head) * eff_stride + phys_index) * head_size;
          key_head = (quantized_cache || fp16_cache) ? nullptr : key_src + offset;
        }
      } else {
        index = row_indices[candidate - local_count];
        if (selected_from_auxiliary) {
          valid = index >= 0 && index < auxiliary_sequence_length;
          if (valid) {
            const int64_t offset =
                ((static_cast<int64_t>(b) * kv_num_heads + kv_head) * auxiliary_sequence_length + index) * head_size;
            key_head = auxiliary_key + offset;
          }
        } else {
          valid = index >= 0 && index < total_length && index <= query_position && index < main_capacity;
          if (local_plus_selected && index >= local_start && index <= query_position) {
            valid = false;
          }
          phys_index = index;
          if (valid && page_table != nullptr) {
            const int sl = page_table[index >> 2];
            if (sl >= 0) {
              phys_index = (sl << 2) | (index & 3);
            } else if (fallback_key != nullptr) {
              key_src = fallback_key;
              eff_stride = main_capacity;
            } else {
              valid = false;
            }
          }
          if (valid) {
            const int64_t offset =
                ((static_cast<int64_t>(b) * kv_num_heads + kv_head) * eff_stride + phys_index) * head_size;
            key_head = (quantized_cache || fp16_cache) ? nullptr : key_src + offset;
          }
        }
      }

      float dot = 0.0f;
      if (valid) {
        for (int d = lane; d < head_size; d += 32) {
          const bool from_main = (candidate < local_count || !selected_from_auxiliary);
          const bool quantized = quantized_cache && from_main;
          const bool fp16 = fp16_cache && from_main;
          const int64_t offset =
              ((static_cast<int64_t>(b) * kv_num_heads + kv_head) * eff_stride + phys_index) * head_size + d;
          const float key_value = quantized
                                      ? static_cast<float>(reinterpret_cast<const int8_t*>(key_src)[offset]) *
                                            key_scale[kv_head * head_size + d]
                                      : (fp16 ? ToFloat(reinterpret_cast<const half*>(key_src)[offset])
                                              : ToFloat(key_head[d]));
          const float q_val =
              (fp16_cache || query_fp16)
                  ? ToFloat(reinterpret_cast<const half*>(query)[(static_cast<int64_t>(row) * num_heads + head) * head_size + d])
                  : ToFloat(shared_query[d]);
          dot += q_val * key_value;
        }
        for (int offset = 16; offset > 0; offset >>= 1) {
          dot += __shfl_down_sync(0xffffffff, dot, offset);
        }
      }
      if (lane == 0) {
        logits[split_candidate] = valid ? dot * scale : -CUDART_INF_F;
      }
    }
    __syncthreads();

    float thread_max = -FLT_MAX;
    for (int candidate = h; candidate < split_candidate_count;
         candidate += static_cast<int>(blockDim.x)) {
      thread_max = fmaxf(thread_max, logits[candidate]);
    }
    reduction[h] = thread_max;
    __syncthreads();
    for (unsigned int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
      if (h < static_cast<int>(stride)) {
        reduction[h] = fmaxf(reduction[h], reduction[h + stride]);
      }
      __syncthreads();
    }
    const float tile_max = reduction[0];
    const float next_max = fmaxf(running_max, tile_max);
    const float old_scale = running_sum == 0.0f ? 0.0f : expf(running_max - next_max);
    __syncthreads();

    float thread_sum = 0.0f;
    for (int candidate = h; candidate < split_candidate_count;
         candidate += static_cast<int>(blockDim.x)) {
      const float logit = logits[candidate];
      const float weight = logit == -CUDART_INF_F ? 0.0f : expf(logit - next_max);
      logits[candidate] = weight;
      thread_sum += weight;
    }
    reduction[h] = thread_sum;
    __syncthreads();
    for (unsigned int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
      if (h < static_cast<int>(stride)) {
        reduction[h] += reduction[h + stride];
      }
      __syncthreads();
    }
    const float tile_sum = reduction[0];
    __syncthreads();

    if (h < head_size) {
      float tile_accumulator = 0.0f;
      for (int split_candidate = 0; split_candidate < split_candidate_count; ++split_candidate) {
        const float weight = logits[split_candidate];
        const int candidate = candidate_start + split_candidate;
        int index;
        int phys_index = -1;
        const T* val_src = main_value;
        int eff_stride = stride_cap;
        const T* value_head;
        if (candidate < local_count) {
          index = local_start + candidate;
          phys_index = index;
          if (page_table != nullptr) {
            const int sl = page_table[index >> 2];
            if (sl >= 0) {
              phys_index = (sl << 2) | (index & 3);
            } else if (fallback_value != nullptr) {
              val_src = fallback_value;
              eff_stride = main_capacity;
            } else {
              continue;
            }
          }
          const int64_t offset =
              ((static_cast<int64_t>(b) * kv_num_heads + kv_head) * eff_stride + phys_index) * head_size;
          value_head = (quantized_cache || fp16_cache) ? nullptr : val_src + offset;
        } else {
          index = row_indices[candidate - local_count];
          if (selected_from_auxiliary
                  ? index < 0 || index >= auxiliary_sequence_length
                  : index < 0 || index >= total_length || index > query_position || index >= main_capacity ||
                        (local_plus_selected && index >= local_start)) {
            continue;
          }
          if (selected_from_auxiliary) {
            const int64_t offset =
                ((static_cast<int64_t>(b) * kv_num_heads + kv_head) * auxiliary_sequence_length + index) * head_size;
            value_head = auxiliary_value + offset;
          } else {
            phys_index = index;
            if (page_table != nullptr) {
              const int sl = page_table[index >> 2];
              if (sl >= 0) {
                phys_index = (sl << 2) | (index & 3);
              } else if (fallback_value != nullptr) {
                val_src = fallback_value;
                eff_stride = main_capacity;
              } else {
                continue;
              }
            }
            const int64_t offset =
                ((static_cast<int64_t>(b) * kv_num_heads + kv_head) * eff_stride + phys_index) * head_size;
            value_head = (quantized_cache || fp16_cache) ? nullptr : val_src + offset;
          }
        }
        const bool from_main = (candidate < local_count || !selected_from_auxiliary);
        const bool quantized = quantized_cache && from_main;
        const bool fp16 = fp16_cache && from_main;
        const int64_t offset =
            ((static_cast<int64_t>(b) * kv_num_heads + kv_head) * eff_stride + phys_index) * head_size + h;
        const float value = quantized
                                ? static_cast<float>(reinterpret_cast<const int8_t*>(val_src)[offset]) *
                                      value_scale[kv_head * head_size + h]
                                : (fp16 ? ToFloat(reinterpret_cast<const half*>(val_src)[offset])
                                        : ToFloat(value_head[h]));
        tile_accumulator += weight * value;
      }
      running_accumulator =
          running_accumulator * old_scale + tile_accumulator;
    }

    running_max = next_max;
    running_sum = running_sum * old_scale + tile_sum;
    __syncthreads();
  }
  if (split_count == 1) {
    if (h < head_size) {
      const int64_t out_idx = static_cast<int64_t>(query_block) * head_size + h;
      float out_val = running_sum == 0.0f ? 0.0f : (running_accumulator / running_sum);
      if (output_gate != nullptr) {
        out_val *= dsa_prefill::SigmoidGate(ToFloat(output_gate[out_idx]));
      }
      output[out_idx] = FromFloat<T>(out_val);
    }
  } else {
    if (h == 0) {
      partial_max[partial_block] = running_max;
      partial_sum[partial_block] = running_sum;
    }
    if (h < head_size) {
      partial_output[static_cast<int64_t>(partial_block) * head_size + h] =
          running_accumulator;
    }
  }
}

template <typename T>
__global__ void MergeDynamicSparseAttentionKernel(const float* partial_max,
                                                  const float* partial_sum,
                                                  const float* partial_output,
                                                  T* output,
                                                  int query_block_count,
                                                  int split_count,
                                                  int head_size,
                                                  const T* output_gate,
                                                  const int64_t* active_rows = nullptr,
                                                  int num_heads = 1) {
  const int query_block = static_cast<int>(blockIdx.x);
  if (query_block >= query_block_count) {
    return;
  }
  const int h = static_cast<int>(threadIdx.x);
  if (active_rows != nullptr &&
      query_block / num_heads >= dsa_prefill::ActiveRows(active_rows, query_block_count / num_heads)) {
    if (h < head_size) {
      output[static_cast<int64_t>(query_block) * head_size + h] = FromFloat<T>(0.0f);
    }
    return;
  }
  const int partial_start = query_block * split_count;

  extern __shared__ float reduction[];
  float thread_max = -FLT_MAX;
  for (int split = h; split < split_count; split += static_cast<int>(blockDim.x)) {
    thread_max = fmaxf(thread_max, partial_max[partial_start + split]);
  }
  reduction[h] = thread_max;
  __syncthreads();
  for (unsigned int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (h < static_cast<int>(stride)) {
      reduction[h] = fmaxf(reduction[h], reduction[h + stride]);
    }
    __syncthreads();
  }
  const float max_logit = reduction[0];
  __syncthreads();

  float thread_sum = 0.0f;
  for (int split = h; split < split_count; split += static_cast<int>(blockDim.x)) {
    const float split_max = partial_max[partial_start + split];
    if (partial_sum[partial_start + split] != 0.0f) {
      thread_sum += partial_sum[partial_start + split] * expf(split_max - max_logit);
    }
  }
  reduction[h] = thread_sum;
  __syncthreads();
  for (unsigned int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (h < static_cast<int>(stride)) {
      reduction[h] += reduction[h + stride];
    }
    __syncthreads();
  }
  const float denominator = reduction[0];
  __syncthreads();

  if (h < head_size) {
    float accumulator = 0.0f;
    for (int split = 0; split < split_count; ++split) {
      const float split_max = partial_max[partial_start + split];
      if (partial_sum[partial_start + split] != 0.0f) {
        const float merge_scale = expf(split_max - max_logit);
        const int64_t partial_offset =
            (static_cast<int64_t>(partial_start + split) * head_size) + h;
        accumulator += partial_output[partial_offset] * merge_scale;
      }
    }
    const int64_t out_idx = static_cast<int64_t>(query_block) * head_size + h;
    float out_val = denominator == 0.0f ? 0.0f : (accumulator / denominator);
    if (output_gate != nullptr) {
      out_val *= dsa_prefill::SigmoidGate(ToFloat(output_gate[out_idx]));
    }
    output[out_idx] = FromFloat<T>(out_val);
  }
}

template <typename T, bool kSharedScales = false, bool kRotateV = false, bool kRhtSigns = false>
__global__ void MergeGroupedDecodeDynamicSparseAttentionKernel(const float* partial_max,
                                                               const float* partial_sum,
                                                               const float* partial_output,
                                                               T* output,
                                                               int query_block_count,
                                                               int split_count,
                                                               int head_size,
                                                               const int64_t* active_rows = nullptr,
                                                               dsa_prefill::DecodeSplitPlan plan = {},
                                                               int num_heads = 1,
                                                               const T* output_gate = nullptr) {
  // The projection behind this kernel can load its weights while the attention kernel still runs.
  onnxruntime::cuda::GridLaunchDependents();
  onnxruntime::cuda::GridWait();
  const int query_block = static_cast<int>(blockIdx.x);
  if (query_block >= query_block_count) {
    return;
  }

  const int h = static_cast<int>(threadIdx.x);
  const int lane = h & 31;
  if (active_rows != nullptr || plan.enabled) {
    const int active = dsa_prefill::ActiveRows(active_rows, query_block_count / num_heads);
    if (query_block / num_heads >= active) {
      // A row past the active count is never accepted; it gets a zero output instead of a stale one.
      if (h < head_size) {
        output[static_cast<int64_t>(query_block) * head_size + h] = FromFloat<T>(0.0f);
      }
      return;
    }
    if (plan.enabled) {
      split_count = plan.splits[active];
    }
  }
  const int partial_start = query_block * split_count;
  __shared__ float max_logit;
  __shared__ float denominator;
  __shared__ float split_scales[kSharedScales ? dsa_prefill::kMaxPlanSplits : 1];
  __shared__ unsigned active_splits[2];
  __shared__ float warp_max[2];
  __shared__ float warp_sum[2];

  if constexpr (kSharedScales) {
    // Up to 64 splits: lane l of warp w owns split 32 w + l. With at most 32 splits the second warp has no active
    // split, which keeps the result bit-identical to a one-warp reduction.
    const int w = h >> 5;
    float split_max = -FLT_MAX;
    if (h < dsa_prefill::kMaxPlanSplits) {
      split_max = h < split_count ? partial_max[partial_start + h] : -FLT_MAX;
      float value = split_max;
      for (int offset = 16; offset > 0; offset >>= 1) {
        value = fmaxf(value, __shfl_down_sync(0xffffffff, value, offset));
      }
      if (lane == 0) {
        warp_max[w] = value;
      }
    }
    __syncthreads();
    if (h < dsa_prefill::kMaxPlanSplits) {
      const float maximum = split_count > 32 ? fmaxf(warp_max[0], warp_max[1]) : warp_max[0];
      const float sum = h < split_count ? partial_sum[partial_start + h] : 0.0f;
      const bool active = h < split_count && sum != 0.0f;
      const float factor = active ? expf(split_max - maximum) : 0.0f;
      split_scales[h] = factor;
      const unsigned mask = __ballot_sync(0xffffffff, active);
      float value = active ? sum * factor : 0.0f;
      for (int offset = 16; offset > 0; offset >>= 1) {
        value += __shfl_down_sync(0xffffffff, value, offset);
      }
      if (lane == 0) {
        warp_sum[w] = value;
        active_splits[w] = mask;
      }
    }
    __syncthreads();
    if (h == 0) {
      denominator = split_count > 32 ? warp_sum[0] + warp_sum[1] : warp_sum[0];
    }
    __syncthreads();

    if (h < head_size) {
      float accumulator = 0.0f;
      for (int half = 0; half < (split_count > 32 ? 2 : 1); ++half) {
        const unsigned mask = active_splits[half];
        const int end = mask == 0 ? 0 : 32 - __clz(mask);
        // Load eight splits' partials before adding them in split order, so the loads overlap instead of each
        // one waiting for the previous add.
        for (int base = 0; base < end; base += 8) {
          float values[8];
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            const int bit = base + j;
            values[j] = bit < end && (mask & (1u << bit))
                            ? partial_output[static_cast<int64_t>(partial_start + half * 32 + bit) * head_size + h]
                            : 0.0f;
          }
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            const int bit = base + j;
            // Do not skip an active split whose scale underflows: zero times a
            // nonfinite partial must retain the generic path's behavior.
            if (bit < end && (mask & (1u << bit))) {
              accumulator += values[j] * split_scales[half * 32 + bit];
            }
          }
        }
      }
      const int64_t out_idx = static_cast<int64_t>(query_block) * head_size + h;
      float out_val = denominator == 0.0f ? 0.0f : (accumulator / denominator);
      if constexpr (kRotateV) {
        __shared__ float s_rot[256];
        s_rot[h] = out_val;
        __syncthreads();
        if (h < 32) {
          float rv[8];
#pragma unroll
          for (int r = 0; r < 8; ++r) rv[r] = s_rot[lane + 32 * r];
          KvNormalizedHadamardWarp<256>(rv, lane);
          if constexpr (kRhtSigns) {
            KvApplyRhtSignsWarp<256>(rv, lane);
          }
#pragma unroll
          for (int r = 0; r < 8; ++r) s_rot[lane + 32 * r] = rv[r];
        }
        __syncthreads();
        out_val = s_rot[h];
      }
      if (output_gate != nullptr) {
        out_val *= dsa_prefill::SigmoidGate(ToFloat(output_gate[out_idx]));
      }
      output[out_idx] = FromFloat<T>(out_val);
    }
    return;
  }

  if (h < 32) {
    float value = lane < split_count ? partial_max[partial_start + lane] : -FLT_MAX;
    for (int offset = 16; offset > 0; offset >>= 1) {
      value = fmaxf(value, __shfl_down_sync(0xffffffff, value, offset));
    }
    if (lane == 0) {
      max_logit = value;
    }
  }
  __syncthreads();

  if (h < 32) {
    float value = 0.0f;
    if (lane < split_count && partial_sum[partial_start + lane] != 0.0f) {
      value = partial_sum[partial_start + lane] *
              expf(partial_max[partial_start + lane] - max_logit);
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
      value += __shfl_down_sync(0xffffffff, value, offset);
    }
    if (lane == 0) {
      denominator = value;
    }
  }
  __syncthreads();

  if (h < head_size) {
    float accumulator = 0.0f;
    for (int split = 0; split < split_count; ++split) {
      const float split_max = partial_max[partial_start + split];
      if (partial_sum[partial_start + split] != 0.0f) {
        const int64_t partial_offset =
            (static_cast<int64_t>(partial_start + split) * head_size) + h;
        accumulator += partial_output[partial_offset] * expf(split_max - max_logit);
      }
    }
    const int64_t out_idx = static_cast<int64_t>(query_block) * head_size + h;
    float out_val = denominator == 0.0f ? 0.0f : (accumulator / denominator);
    if (output_gate != nullptr) {
      out_val *= dsa_prefill::SigmoidGate(ToFloat(output_gate[out_idx]));
    }
    output[out_idx] = FromFloat<T>(out_val);
  }
}

int GetThreadsPerBlock(int head_size) {
  int threads = 32;
  while (threads < head_size) {
    threads *= 2;
  }
  return threads;
}

Status CheckBlockCount(int64_t block_count, const char* kernel_name) {
  ORT_RETURN_IF_NOT(block_count <= std::numeric_limits<int>::max(),
                    "DynamicSparseAttention: ", kernel_name, " requires too many thread blocks.");
  return Status::OK();
}

int64_t GetCandidateCapacity(const DynamicSparseAttentionParameters& parameters) {
  return static_cast<int64_t>(parameters.max_selected) +
         (parameters.attention_mode == DynamicSparseAttentionMode::kLocalPlusSelected
              ? std::min(parameters.local_window_size, parameters.cache_capacity)
              : 0);
}

int GetAttentionSplitCount(const DynamicSparseAttentionParameters& parameters) {
  const int64_t candidate_tiles =
      (GetCandidateCapacity(parameters) + kSplitCandidateSize - 1) /
      kSplitCandidateSize;
  const int64_t query_blocks =
      static_cast<int64_t>(parameters.batch_size) *
      parameters.sequence_length * parameters.num_heads;
  const int64_t occupancy_splits =
      std::max<int64_t>(1, (kTargetSplitBlocks + query_blocks - 1) / query_blocks);
  return static_cast<int>(std::min(candidate_tiles, occupancy_splits));
}

// A null pointer is treated as aligned because kernels do not dereference it.
bool IsAligned(const void* pointer, size_t alignment) {
  return reinterpret_cast<uintptr_t>(pointer) % alignment == 0;
}

bool UseFusedAttention(const DynamicSparseAttentionParameters& parameters,
                       size_t element_size,
                       size_t max_shared_memory_per_block) {
  if (GetCandidateCapacity(parameters) > kSplitCandidateSize) {
    return false;
  }

  const int threads = GetThreadsPerBlock(parameters.head_size);
  const int fused_threads = threads < 128 ? 128 : threads;
  const size_t fused_shared_bytes =
      (static_cast<size_t>(GetCandidateCapacity(parameters)) + static_cast<size_t>(fused_threads)) * sizeof(float) +
      static_cast<size_t>(parameters.head_size) * element_size;
  return fused_shared_bytes <= kMaxFusedSharedBytes &&
         fused_shared_bytes < max_shared_memory_per_block;
}

int GetGroupedHeadTiles(const DynamicSparseAttentionParameters& parameters,
                        int query_heads_per_block) {
  const int query_heads_per_kv = parameters.num_heads / parameters.kv_num_heads;
  return (query_heads_per_kv + query_heads_per_block - 1) / query_heads_per_block;
}

size_t GetGroupedAttentionSharedBytes(const DynamicSparseAttentionParameters& parameters,
                                      size_t element_size) {
  return 2 * kGroupedPrefillCandidatesPerTile *
         static_cast<size_t>(parameters.head_size) * element_size;
}

bool SupportsGroupedAttention(const DynamicSparseAttentionParameters& parameters,
                              size_t element_size,
                              size_t max_shared_memory_per_block,
                              bool fp16_cache) {
  // FP16 staging would narrow the floating-point auxiliary cache.
  return element_size == sizeof(half) &&
         (!fp16_cache || parameters.selected_kv_source != DynamicSparseAttentionKvSource::kAuxiliary) &&
         parameters.head_size == 256 &&
         parameters.num_heads > parameters.kv_num_heads &&
         parameters.num_heads % parameters.kv_num_heads == 0 &&
         GetGroupedAttentionSharedBytes(parameters, element_size) < max_shared_memory_per_block;
}

bool UseGroupedPrefillAttention(const DynamicSparseAttentionParameters& parameters,
                                size_t element_size,
                                size_t max_shared_memory_per_block,
                                bool fp16_cache = false) {
  return parameters.sequence_length > 1 &&
         SupportsGroupedAttention(parameters, element_size, max_shared_memory_per_block, fp16_cache);
}

bool UseGroupedDecodeAttention(const DynamicSparseAttentionParameters& parameters,
                               size_t element_size,
                               size_t max_shared_memory_per_block,
                               bool quantized_cache = false,
                               bool fp16_cache = false) {
  return parameters.sequence_length >= 1 &&
         parameters.sequence_length <= 8 &&
         parameters.num_heads / parameters.kv_num_heads >= 4 &&
         GetCandidateCapacity(parameters) > kSplitCandidateSize &&
         SupportsGroupedAttention(parameters, element_size, max_shared_memory_per_block, fp16_cache) &&
         (!quantized_cache ||
          GetGroupedAttentionSharedBytes(parameters, sizeof(float)) < max_shared_memory_per_block);
}

int GetGroupedDecodeHeadsPerBlock(const DynamicSparseAttentionParameters& parameters) {
  const int query_heads_per_kv = parameters.num_heads / parameters.kv_num_heads;
  return (query_heads_per_kv == 12) ? 12 : kGroupedDecodeQueryHeadsPerBlock;
}

int GetGroupedDecodeSplitCount(const DynamicSparseAttentionParameters& parameters, bool quantized_cache = false) {
  const int candidates_per_split = quantized_cache ? kGroupedQuantizedDecodeCandidatesPerSplit
                                                   : kGroupedDecodeCandidatesPerSplit;
  const int target_blocks = quantized_cache ? kTargetGroupedQuantizedDecodeBlocks : kTargetGroupedDecodeBlocks;
  const int64_t candidate_splits =
      (GetCandidateCapacity(parameters) + candidates_per_split - 1) / candidates_per_split;
  const int64_t grouped_head_blocks =
      static_cast<int64_t>(parameters.batch_size) * parameters.sequence_length * parameters.kv_num_heads *
      GetGroupedHeadTiles(parameters, GetGroupedDecodeHeadsPerBlock(parameters));
  const int64_t occupancy_splits =
      std::max<int64_t>(1, (target_blocks + grouped_head_blocks - 1) /
                               grouped_head_blocks);
  const int64_t max_splits = quantized_cache ? 32 : candidate_splits;
  return static_cast<int>(std::min({candidate_splits, occupancy_splits, max_splits}));
}

// Workspace splits of the FP16-KV tensor-core decode kernel: one 64-candidate tile per split at most, up to
// kMaxPlanSplits. A selection of token_budget + compress_ratio - 1 candidates has a nearly empty last tile, so a cap
// of 8 splits (the generic grouped-decode choice for 8 rows) left 5 tiles on every split of a 33-tile row.
int GetFp16TcDecodeWorkspaceSplits(const DynamicSparseAttentionParameters& parameters) {
  const int64_t tiles = (static_cast<int64_t>(parameters.max_selected) + dsa_prefill::kTile - 1) / dsa_prefill::kTile;
  return static_cast<int>(std::max<int64_t>(1, std::min<int64_t>(tiles, dsa_prefill::kMaxPlanSplits)));
}

// Split count of the tensor-core INT8 decode kernel: one CTA per (row, KV head, split), each consuming at least one
// 64-candidate tile. The automatic choice is the smallest power-of-two number of tiles per split with which all CTAs
// fit one wave of the device, resident_ctas being the SM count times the CTAs per SM that the kernel's shared-memory
// and register footprint allow (396 on an H200). A partly filled second wave costs more than longer splits do (H200
// with the occupancy limited to one CTA per SM, 8 rows, 32 tiles: 16 splits take 18.7 us, 8 splits 14.7 us), and a
// power of two spreads the tiles evenly (H200, 16 rows, 32 tiles: 11 splits of up to 3 tiles take 20.5 us, 8 splits
// 18.5 us). The kernel is not flat in the tiles per split (H200, 8 rows, 32 tiles: 1 -> 20.4 us, 2 -> 15.0, 4 -> 14.5,
// 8 -> 19.5, 16 -> 30.9). The count never exceeds the split count the workspace was sized for. A positive
// tiles_per_split_override replaces the automatic choice.
int GetInt8TcDecodeSplitCount(const DynamicSparseAttentionParameters& parameters, int workspace_splits,
                              int tiles_per_split_override, int resident_ctas,
                              int cand_tile = dsa_prefill::kTile) {
  const int64_t tiles = (static_cast<int64_t>(parameters.max_selected) + cand_tile - 1) / cand_tile;
  // When max_selected only slightly exceeds a multiple of cand_tile (e.g. token_budget=2048 + compress_ratio-1 = 2051
  // -> 32 full tiles plus a 3-candidate tail tile), size the 1-wave tiles_per_split against the full tiles so a tiny
  // tail tile does not force tiles_per_split to double from 2 to 4 and halve SM occupancy.
  const int64_t full_tiles = std::max<int64_t>(1, static_cast<int64_t>(parameters.max_selected) / cand_tile);
  const int64_t wave_tiles =
      (parameters.max_selected % cand_tile) <= (cand_tile / 4) ? full_tiles : tiles;
  const int64_t row_kv_heads =
      static_cast<int64_t>(parameters.batch_size) * parameters.sequence_length * parameters.kv_num_heads;
  int64_t tiles_per_split = tiles_per_split_override;
  if (tiles_per_split <= 0) {
    tiles_per_split = 1;
    while (tiles_per_split * std::max(resident_ctas, 1) < wave_tiles * row_kv_heads) {
      tiles_per_split *= 2;
    }
  }
  const int64_t splits = (tiles + tiles_per_split - 1) / tiles_per_split;
  return static_cast<int>(std::max<int64_t>(1, std::min<int64_t>({splits, workspace_splits, 32})));
}

size_t GetValidationHashEntries(const DynamicSparseAttentionParameters& parameters) {
  if (parameters.max_selected == 0) {
    return 0;
  }

  const size_t max_selected = static_cast<size_t>(parameters.max_selected);
  const size_t target_entries = max_selected + (max_selected + 1) / 2;
  size_t hash_entries = 1;
  while (hash_entries < target_entries) {
    hash_entries <<= 1;
  }
  return hash_entries;
}

bool UseSharedValidationHashTable(const DynamicSparseAttentionParameters& parameters,
                                  size_t max_shared_memory_per_block) {
  const size_t shared_bytes = GetValidationHashEntries(parameters) * sizeof(uint32_t);
  return shared_bytes <= kMaxValidationSharedBytes &&
         shared_bytes < max_shared_memory_per_block;
}

}  // namespace

size_t GetDynamicSparseAttentionValidationWorkspaceSize(
    const DynamicSparseAttentionParameters& parameters,
    size_t max_shared_memory_per_block) {
  if (UseSharedValidationHashTable(parameters, max_shared_memory_per_block)) {
    return 0;
  }

  const size_t row_count =
      SafeInt<size_t>(parameters.batch_size) * parameters.sequence_length;
  return SafeInt<size_t>(row_count) * GetValidationHashEntries(parameters);
}

bool DynamicKvTensorCoreEligible(const DynamicSparseAttentionParameters& parameters, bool bf16_activations,
                                 bool has_head_sink) {
  return bf16_activations && !has_head_sink && parameters.head_size == dsa_dynamic_kv::kDynHeadDim &&
         parameters.attention_mode == DynamicSparseAttentionMode::kSelectedOnly &&
         parameters.selected_kv_source == DynamicSparseAttentionKvSource::kMain &&
         !parameters.use_smooth_softmax && parameters.max_selected > 0 &&
         parameters.num_heads / parameters.kv_num_heads <= dsa_dynamic_kv::kDynMaxGroup;
}

size_t GetDynamicSparseAttentionWorkspaceSize(
    const DynamicSparseAttentionParameters& parameters,
    size_t element_size,
    size_t max_shared_memory_per_block,
    bool quantized_cache,
    bool fp16_cache,
    bool hot_cache_decode,
    DsaDynamicKvMode dynamic_kv_mode,
    bool bf16_activations,
    bool has_head_sink) {
  if (dynamic_kv_mode != DsaDynamicKvMode::kNone) {
    if (parameters.sequence_length > 8) {
      if (IsDsaCptcMode(dynamic_kv_mode)) {
        // Two BF16 rotated-chunk scratch tensors (K and V): 2 * B * Hkv * S * D * 2 bytes == B * Hkv * S * D floats.
        return SafeInt<size_t>(parameters.batch_size) * parameters.kv_num_heads *
               parameters.sequence_length * parameters.head_size;
      }
      return 0;
    }
    // The CPTC decode kernels and the dynamic-KV tensor-core kernel's split-K decode use this workspace; the
    // dynamic-KV reference kernel never reads it.
    if (parameters.max_selected <= 0 ||
        (!IsDsaCptcMode(dynamic_kv_mode) &&
         !DynamicKvTensorCoreEligible(parameters, bf16_activations, has_head_sink))) {
      return 0;
    }
    const size_t query_blocks =
        SafeInt<size_t>(parameters.batch_size) * parameters.sequence_length * parameters.num_heads;
    const size_t tiles = (static_cast<size_t>(parameters.max_selected) + dsa_dynamic_kv::kDynDecodeCandTile - 1) /
                         dsa_dynamic_kv::kDynDecodeCandTile;
    const size_t split_count = std::max<size_t>(1, std::min<size_t>(tiles, dsa_prefill::kMaxPlanSplits));
    return SafeInt<size_t>(query_blocks) * split_count *
           (static_cast<size_t>(parameters.head_size) + 2);
  }
  if (quantized_cache) {
    if (GetCandidateCapacity(parameters) <= kSplitCandidateSize) return 0;
    const size_t query_blocks =
        SafeInt<size_t>(parameters.batch_size) * parameters.sequence_length * parameters.num_heads;
    const int split_count =
        UseGroupedDecodeAttention(parameters, element_size, max_shared_memory_per_block, true)
            ? GetGroupedDecodeSplitCount(parameters, true)
            : GetAttentionSplitCount(parameters);
    return SafeInt<size_t>(query_blocks) * split_count *
           (static_cast<size_t>(parameters.head_size) + 2);
  }
  const bool grouped_decode =
      UseGroupedDecodeAttention(parameters, element_size, max_shared_memory_per_block, false, fp16_cache);
  if (!grouped_decode) {
    if (!hot_cache_decode &&
        UseGroupedPrefillAttention(parameters, element_size, max_shared_memory_per_block, fp16_cache)) {
      return 0;
    }
    if (UseFusedAttention(parameters, element_size, max_shared_memory_per_block)) {
      return 0;
    }
  }

  const size_t query_blocks =
      static_cast<size_t>(parameters.batch_size) * parameters.sequence_length * parameters.num_heads;
  size_t split_count =
      grouped_decode
          ? GetGroupedDecodeSplitCount(parameters)
          : GetAttentionSplitCount(parameters);
  if (split_count == 1 && !grouped_decode) {
    return 0;
  }
  if (grouped_decode && fp16_cache) {
    split_count = std::max<size_t>(split_count, GetFp16TcDecodeWorkspaceSplits(parameters));
  }
  return SafeInt<size_t>(query_blocks) * split_count *
         (static_cast<size_t>(parameters.head_size) + 2);
}

// Clears the validation outputs: one kernel node in place of one or two memset nodes, which each add several
// microseconds of dependency latency inside a CUDA graph.
__global__ void ResetValidationStateKernel(int32_t* error_flag, uint32_t* hash_table, size_t hash_elements) {
  const size_t first = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (first == 0) {
    *error_flag = 0;
  }
  for (size_t i = first; i < hash_elements; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    hash_table[i] = std::numeric_limits<uint32_t>::max();
  }
}

Status ValidateDynamicSparseAttentionOnDevice(
    cudaStream_t stream,
    const int32_t* selected_indices,
    const int32_t* selected_counts,
    const int32_t* seqlens_k,
    const int64_t* position_ids,
    const DynamicSparseAttentionParameters& parameters,
    int32_t* error_flag,
    uint32_t* validation_bitmap,
    size_t max_shared_memory_per_block,
    bool copy_result_to_host,
    const float* key_scale,
    const float* value_scale,
    const int32_t* committed_length,
    int committed_length_stride,
    const int64_t* active_rows,
    const int32_t* row_offsets) {
  const int64_t row_count =
      static_cast<int64_t>(parameters.batch_size) * parameters.sequence_length;
  const size_t validation_hash_entries = GetValidationHashEntries(parameters);
  const bool use_shared_hash_table =
      UseSharedValidationHashTable(parameters, max_shared_memory_per_block);
  const size_t validation_hash_elements =
      use_shared_hash_table ? 0 : static_cast<size_t>(row_count) * validation_hash_entries;
  {
    constexpr int kResetThreads = 256;
    const size_t reset_blocks =
        std::min<size_t>(std::max<size_t>((validation_hash_elements + kResetThreads - 1) / kResetThreads, 1), 1024);
    ResetValidationStateKernel<<<static_cast<int>(reset_blocks), kResetThreads, 0, stream>>>(
        error_flag, validation_bitmap, validation_hash_elements);
    CUDA_RETURN_IF_ERROR(cudaGetLastError());
  }
  ORT_RETURN_IF_ERROR(CheckBlockCount(row_count, "validation"));
  int validation_threads = 32;
  while (validation_threads < parameters.max_selected && validation_threads < 1024) {
    validation_threads <<= 1;
  }
  const size_t validation_shared_bytes =
      use_shared_hash_table ? validation_hash_entries * sizeof(uint32_t) : 0;
  ValidateInputsKernel<<<static_cast<int>(row_count), validation_threads,
                         validation_shared_bytes, stream>>>(
      selected_indices, selected_counts, seqlens_k, position_ids,
      parameters.batch_size, parameters.sequence_length, parameters.max_selected,
      parameters.total_sequence_length,
      parameters.cache_capacity, parameters.auxiliary_sequence_length,
      parameters.rotary_max_position, parameters.do_rotary,
      parameters.selected_kv_source == DynamicSparseAttentionKvSource::kAuxiliary,
      validation_bitmap, validation_hash_entries, use_shared_hash_table, error_flag,
      key_scale, value_scale, parameters.kv_num_heads * parameters.head_size,
      committed_length, committed_length_stride, active_rows, row_offsets);
  CUDA_RETURN_IF_ERROR(cudaGetLastError());

  if (!copy_result_to_host) {
    return Status::OK();
  }
  return ReadDynamicSparseAttentionValidationStatus(stream, error_flag);
}

Status ReadDynamicSparseAttentionValidationStatus(cudaStream_t stream, const int32_t* error_flag) {
  int32_t host_error = kDynamicSparseAttentionValidationOk;
  CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(
      &host_error, error_flag, sizeof(host_error), cudaMemcpyDeviceToHost, stream));
  CUDA_RETURN_IF_ERROR(cudaStreamSynchronize(stream));
  if (host_error == kDynamicSparseAttentionValidationOk) {
    return Status::OK();
  }

  const char* message = "selected inputs are invalid";
  switch (host_error) {
    case kDynamicSparseAttentionInvalidCount:
      message = "selected_counts values must be in [0, max_selected]";
      break;
    case kDynamicSparseAttentionInvalidPadding:
      message = "selected_indices entries after selected_counts must be -1";
      break;
    case kDynamicSparseAttentionNegativeIndex:
      message = "active selected_indices entries must be nonnegative";
      break;
    case kDynamicSparseAttentionIndexOutOfBounds:
      message = "selected_indices contains an out-of-bounds index";
      break;
    case kDynamicSparseAttentionDuplicateIndex:
      message = "selected_indices contains a duplicate active index";
      break;
    case kDynamicSparseAttentionNonCausalIndex:
      message = "main selected_indices must not refer to a future key";
      break;
    case kDynamicSparseAttentionInvalidSequenceLength:
      message = "seqlens_k values are incompatible with the current sequence and cache capacity";
      break;
    case kDynamicSparseAttentionInvalidPosition:
      message = "a rotary position is outside the rotary cache";
      break;
    case kDynamicSparseAttentionInvalidCommittedLength:
      message = "committed_length is inconsistent with seqlens_k, sequence_length, or cache_capacity";
      break;
    case kDynamicSparseAttentionInvalidCacheScale:
      message = "INT8 cache scales must be positive and finite";
      break;
    case kDynamicSparseAttentionInvalidCptcLength:
      message =
          "SealKV CPTC requires a row to start at position zero or continue an initialized cache with unchanged "
          "bindings, and cannot roll back into sealed rows";
      break;
    default:
      break;
  }
  return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                         "DynamicSparseAttention: ", message, ".");
}

namespace {

constexpr int kDsaResolveThreads = 1024;

// Exclusive prefix sum across kDsaResolveThreads threads; `total` receives the block sum.
__device__ __forceinline__ int DsaKvBlockScan(int v, int* warp_sums, int& total) {
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  int x = v;
#pragma unroll
  for (int offset = 1; offset < 32; offset <<= 1) {
    const int y = __shfl_up_sync(0xffffffffu, x, offset);
    if (lane >= offset) x += y;
  }
  if (lane == 31) warp_sums[warp] = x;
  __syncthreads();
  if (warp == 0) {
    int t = warp_sums[lane];
#pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
      const int y = __shfl_up_sync(0xffffffffu, t, offset);
      if (lane >= offset) t += y;
    }
    warp_sums[lane] = t;
  }
  __syncthreads();
  total = warp_sums[31];
  const int excl = x - v + (warp > 0 ? warp_sums[warp - 1] : 0);
  __syncthreads();
  return excl;
}

__global__ void DsaKvHotResetKernel(DsaKvHotCacheMap m) {
  const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int stride = static_cast<int>(gridDim.x * blockDim.x);
  for (int i = idx; i < m.n_blocks; i += stride) {
    m.page_table[i] = -1;
  }
  for (int i = idx; i < m.n_slots; i += stride) {
    m.slot_block[i] = -1;
    m.slot_stamp[i] = 0;
    m.slot_ref[i] = 0;
  }
  if (idx < kDsaKvHotCtlInts) {
    m.ctl[idx] = (idx == 4) ? -1 : 0;
  }
}

// Capturable on-GPU CLOCK second-chance resolver for 4-token KV blocks.
// Ensures both newly appended blocks [dest_start >> 2 .. (active_end - 1) >> 2] and all selected candidate blocks
// across the active query rows reside in `hot_key` / `hot_value`. Bounds miss writes to `m.n_slots` so sparse
// selections that exceed the hot cache cannot corrupt adjacent metadata; any unplaced block stays unmapped (-1) and
// is read directly from the authoritative mapped K/V fallback in attention.
__global__ void __launch_bounds__(kDsaResolveThreads) DsaKvHotResolveKernel(
    DsaKvHotCacheMap m,
    const int32_t* __restrict__ selected_indices,
    const int32_t* __restrict__ selected_counts,
    const int32_t* __restrict__ seqlens_k,
    int sequence_length,
    int main_capacity,
    int max_selected,
    bool local_plus_selected,
    int local_window_size,
    const int64_t* __restrict__ active_rows) {
  __shared__ int s_nmiss;
  __shared__ int s_overflow;
  __shared__ int s_h2d_miss;
  __shared__ int s_lookups;
  __shared__ int s_cut;
  __shared__ int warp_sums[32];

  const int tid = static_cast<int>(threadIdx.x);
  const int64_t total_len_64 = static_cast<int64_t>(seqlens_k[0]) + 1;
  if (total_len_64 < sequence_length || total_len_64 > main_capacity) {
    if (tid == 0) m.ctl[2] = 0;
    return;
  }
  const int total_len = static_cast<int>(total_len_64);
  const int dest_start = total_len - sequence_length;
  const int effective_rows = dsa_prefill::ActiveRows(active_rows, sequence_length);
  const int active_end = dest_start + effective_rows;
  const int end_block = (total_len + kDsaKvHotPageTokens - 1) >> 2;

  // Detect start of a new conversation turn (`dest_start == 0` or rollback past the previous committed floor)
  // directly on device so captured CUDA graph replays self-reset without host intervention.
  const int prev_dest_start = m.ctl[4];
  const int prev_high_blocks = m.ctl[5];
  if (dest_start == 0 || (prev_dest_start >= 0 && dest_start <= prev_dest_start)) {
    const int clear_blocks = min(m.n_blocks, max(prev_high_blocks, end_block));
    for (int i = tid; i < clear_blocks; i += kDsaResolveThreads) {
      m.page_table[i] = -1;
    }
    for (int i = tid; i < m.n_slots; i += kDsaResolveThreads) {
      m.slot_block[i] = -1;
      m.slot_stamp[i] = 0;
      m.slot_ref[i] = 0;
    }
    if (tid == 0) {
      m.ctl[0] = 0;
      m.ctl[1] = 0;
    }
    __syncthreads();
  }

  int epoch = m.ctl[0] + 1;
  if (epoch <= 0) {
    for (int i = tid; i < m.n_slots; i += kDsaResolveThreads) {
      m.slot_stamp[i] = 0;
    }
    epoch = 1;
    __syncthreads();
  }

  if (tid == 0) {
    s_nmiss = 0;
    s_overflow = 0;
    s_h2d_miss = 0;
    s_lookups = 0;
  }
  __syncthreads();

  auto touch_block = [&](int b) {
    if (b < 0 || b >= m.n_blocks) return;
    const int sl = m.page_table[b];
    if (sl >= 0) {
      m.slot_stamp[sl] = epoch;
      m.slot_ref[sl] = 1;
    } else if (sl == -1 && atomicCAS(&m.page_table[b], -1, -2) == -1) {
      const int pos = atomicAdd(&s_nmiss, 1);
      if (pos < m.n_slots) {
        m.miss_block[pos] = b;
      } else {
        // Leave page_table[b] == -2 until phase 3 cleanup so other threads do not re-claim it.
        s_overflow = 1;
      }
    }
  };

  // 1a. Claim newly appended blocks first so active AppendKv writes always receive hot slots before selected blocks.
  if (effective_rows > 0) {
    const int first_new_block = dest_start >> 2;
    const int last_new_block = (active_end - 1) >> 2;
    for (int b = first_new_block + tid; b <= last_new_block; b += kDsaResolveThreads) {
      touch_block(b);
    }
  }
  __syncthreads();

  // 1b. Touch/claim every selected block (and optional local window) across the active query rows only.
  int lookups = 0;
  for (int q = 0; q < effective_rows; ++q) {
    const int query_pos = dest_start + q;
    if (local_plus_selected) {
      const int local_start = max(0, query_pos - local_window_size + 1);
      const int local_end = min(query_pos, min(total_len, main_capacity) - 1);
      if (local_end >= local_start) {
        for (int b = (local_start >> 2) + tid; b <= (local_end >> 2); b += kDsaResolveThreads) {
          ++lookups;
          touch_block(b);
        }
      }
    }
    const int count = max(0, min(selected_counts[q], max_selected));
    const int32_t* qi = max_selected == 0 ? selected_indices : selected_indices + static_cast<int64_t>(q) * max_selected;
    for (int i = tid; i < count; i += kDsaResolveThreads) {
      const int idx = qi[i];
      if (idx < 0 || idx >= total_len || idx > query_pos || idx >= main_capacity) continue;
      if (local_plus_selected) {
        const int local_start = max(0, query_pos - local_window_size + 1);
        if (idx >= local_start) continue;
      }
      const int b = idx >> 2;
      if (i > 0) {
        const int prev = qi[i - 1];
        if (prev >= 0 && prev < total_len && prev <= query_pos && prev < main_capacity && (prev >> 2) == b) {
          continue;
        }
      }
      ++lookups;
      touch_block(b);
    }
  }
  if (lookups > 0) atomicAdd(&s_lookups, lookups);
  __syncthreads();

  // 2. CLOCK second-chance victim sweep across n_slots (sweep_width <= n_slots prevents visiting a slot twice per step).
  const int need = min(s_nmiss, m.n_slots);
  const int n_slots = m.n_slots;
  const int sweep_width = min(kDsaResolveThreads, n_slots);
  int hand = m.ctl[1];
  int got = 0;
  for (int scanned = 0; got < need && scanned < 3 * n_slots; scanned += sweep_width) {
    const int j = (tid < sweep_width) ? static_cast<int>((static_cast<int64_t>(hand) + tid) % n_slots) : 0;
    const bool mine = (tid < sweep_width) && (m.slot_stamp[j] == epoch);
    const bool cand = (tid < sweep_width) && !mine && (m.slot_block[j] < 0 || m.slot_ref[j] == 0);
    int total = 0;
    const int rank = DsaKvBlockScan(cand ? 1 : 0, warp_sums, total);
    const int want = need - got;
    if (tid == 0) s_cut = sweep_width;
    __syncthreads();
    if (cand && rank == want - 1) s_cut = tid + 1;
    __syncthreads();
    const int cut = s_cut;
    if (cand && rank < want) {
      m.miss_slot[got + rank] = j;
      m.slot_stamp[j] = epoch;
    } else if (tid < cut && !mine) {
      m.slot_ref[j] = 0;
    }
    got += min(total, want);
    hand = static_cast<int>((static_cast<int64_t>(hand) + cut) % n_slots);
    __syncthreads();
  }

  // 3. Re-point page_table; blocks with (b * 4 < dest_start) have pre-existing committed tokens in host memory.
  const int placed = min(got, need);
  int local_h2d = 0;
  for (int k = tid; k < need; k += kDsaResolveThreads) {
    const int b = m.miss_block[k];
    if (k >= placed) {
      m.page_table[b] = -1;
      continue;
    }
    const int sl = m.miss_slot[k];
    const int old = m.slot_block[sl];
    if (old >= 0) m.page_table[old] = -1;
    m.slot_block[sl] = b;
    m.slot_stamp[sl] = epoch;
    m.slot_ref[sl] = 1;
    m.page_table[b] = sl;
    if ((b << 2) < dest_start) ++local_h2d;
  }
  if (local_h2d > 0) atomicAdd(&s_h2d_miss, local_h2d);
  __syncthreads();

  if (s_overflow != 0) {
    // Release any overflowed blocks still tagged -2 so attention reads them via the mapped host fallback.
    for (int i = tid; i < m.n_blocks; i += kDsaResolveThreads) {
      if (m.page_table[i] == -2) m.page_table[i] = -1;
    }
    __syncthreads();
  }

  if (tid == 0) {
    m.ctl[0] = epoch;
    m.ctl[1] = hand;
    m.ctl[2] = placed;
    if (s_overflow != 0 || placed < need) m.ctl[3] = 1;
    m.ctl[4] = dest_start;
    m.ctl[5] = need > 0 || prev_dest_start < 0 || dest_start <= prev_dest_start
                   ? max((dest_start <= prev_dest_start ? 0 : prev_high_blocks), end_block)
                   : max(prev_high_blocks, end_block);
    unsigned long long* counters = reinterpret_cast<unsigned long long*>(m.ctl + 6);
    counters[0] += static_cast<unsigned long long>(s_h2d_miss);
    counters[1] += static_cast<unsigned long long>(s_lookups);
    counters[2] += 1ULL;
  }
}

__device__ __forceinline__ void CopyContiguousBytes(uint8_t* dst, const uint8_t* src, int bytes) {
  const int tid = static_cast<int>(threadIdx.x);
  const int stride = static_cast<int>(blockDim.x);
  if ((bytes & 15) == 0 && ((reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src)) & 15) == 0) {
    const int vecs = bytes >> 4;
    const uint4* src4 = reinterpret_cast<const uint4*>(src);
    uint4* dst4 = reinterpret_cast<uint4*>(dst);
    for (int i = tid; i < vecs; i += stride) {
      dst4[i] = src4[i];
    }
  } else {
    for (int i = tid; i < bytes; i += stride) {
      dst[i] = src[i];
    }
  }
}

// Copies missed 4-token KV blocks from `src_key`/`src_value` (stride `src_capacity`) into `m.hot_key`/`m.hot_value`
// (stride `m.hot_capacity`). When `skip_pure_new` is true (decode), blocks with `4 * b >= ctl[4]` have no committed
// tokens prior to the current step and are populated directly by AppendKvKernel without reading host memory.
__global__ void DsaKvHotCopyKernel(
    DsaKvHotCacheMap m,
    const uint8_t* __restrict__ src_key,
    const uint8_t* __restrict__ src_value,
    int kv_num_heads,
    int src_capacity,
    int row_bytes,
    bool skip_pure_new) {
  const int placed = m.ctl[2];
  const int dest_start = m.ctl[4];
  uint8_t* dst_key = static_cast<uint8_t*>(m.hot_key);
  uint8_t* dst_value = static_cast<uint8_t*>(m.hot_value);
  const bool base_aligned_16 =
      ((reinterpret_cast<uintptr_t>(src_key) | reinterpret_cast<uintptr_t>(src_value) |
        reinterpret_cast<uintptr_t>(dst_key) | reinterpret_cast<uintptr_t>(dst_value)) &
       15) == 0 &&
      (row_bytes & 15) == 0;
  const int tid = static_cast<int>(threadIdx.x);
  const int stride = static_cast<int>(blockDim.x);
  for (int k = static_cast<int>(blockIdx.x); k < placed; k += static_cast<int>(gridDim.x)) {
    const int b = m.miss_block[k];
    if (skip_pure_new && (b << 2) >= dest_start) continue;
    const int sl = m.miss_slot[k];
    const int src_pos = b << 2;
    const int dst_pos = sl << 2;
    const int valid_tokens = min(kDsaKvHotPageTokens, max(0, src_capacity - src_pos));
    const int copy_bytes = valid_tokens * row_bytes;
    if (copy_bytes <= 0) continue;
    if (!skip_pure_new && base_aligned_16 && (copy_bytes & 15) == 0) {
      // Prefill VRAM->VRAM staging: flatten (kv_head, K/V, uint4-lane) across all threads in the CTA for peak HBM BW.
      const int vecs_per_buf = copy_bytes >> 4;
      const int total_vecs = kv_num_heads * 2 * vecs_per_buf;
      for (int i = tid; i < total_vecs; i += stride) {
        const int buf_id = i / vecs_per_buf;
        const int v_idx = i - buf_id * vecs_per_buf;
        const int h = buf_id >> 1;
        const bool is_v = (buf_id & 1) != 0;
        const int64_t src_off = (static_cast<int64_t>(h) * src_capacity + src_pos) * row_bytes;
        const int64_t dst_off = (static_cast<int64_t>(h) * m.hot_capacity + dst_pos) * row_bytes;
        const uint4* src4 = reinterpret_cast<const uint4*>((is_v ? src_value : src_key) + src_off);
        uint4* dst4 = reinterpret_cast<uint4*>((is_v ? dst_value : dst_key) + dst_off);
        dst4[v_idx] = src4[v_idx];
      }
    } else {
      for (int h = 0; h < kv_num_heads; ++h) {
        const int64_t src_off = (static_cast<int64_t>(h) * src_capacity + src_pos) * row_bytes;
        const int64_t dst_off = (static_cast<int64_t>(h) * m.hot_capacity + dst_pos) * row_bytes;
        CopyContiguousBytes(dst_key + dst_off, src_key + src_off, copy_bytes);
        CopyContiguousBytes(dst_value + dst_off, src_value + src_off, copy_bytes);
      }
    }
  }
}

__global__ void DsaPrefillClearStageMetaKernel(uint32_t* block_bitmap, int bitmap_words, int32_t* stage_list) {
  const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int stride = static_cast<int>(gridDim.x * blockDim.x);
  for (int i = idx; i < bitmap_words; i += stride) {
    block_bitmap[i] = 0u;
  }
  if (idx == 0) {
    stage_list[0] = 0;
  }
}

__global__ void DsaPrefillMarkBlocksKernel(
    const int32_t* __restrict__ selected_indices,
    const int32_t* __restrict__ selected_counts,
    const int32_t* __restrict__ seqlens_k,
    uint32_t* __restrict__ block_bitmap,
    int sequence_length,
    int main_capacity,
    int max_selected,
    bool local_plus_selected,
    int local_window_size) {
  const int64_t total_len_64 = static_cast<int64_t>(seqlens_k[0]) + 1;
  if (total_len_64 < sequence_length || total_len_64 > main_capacity) return;
  const int total_len = static_cast<int>(total_len_64);
  const int pos = total_len - sequence_length;
  if (pos <= 0) return;
  const int prefix_block_limit = (pos + kDsaKvHotPageTokens - 1) >> 2;

  if (blockIdx.x == 0 && threadIdx.x == 0 && (pos & 3) != 0) {
    const int boundary_b = pos >> 2;
    atomicOr(&block_bitmap[boundary_b >> 5], 1u << (boundary_b & 31));
  }

  for (int row = static_cast<int>(blockIdx.x); row < sequence_length; row += static_cast<int>(gridDim.x)) {
    const int query_pos = pos + row;
    if (local_plus_selected) {
      const int local_start = max(0, query_pos - local_window_size + 1);
      const int local_end = min(pos - 1, min(query_pos, main_capacity - 1));
      for (int b = (local_start >> 2) + static_cast<int>(threadIdx.x);
           local_end >= local_start && b <= (local_end >> 2);
           b += static_cast<int>(blockDim.x)) {
        const uint32_t mask = 1u << (b & 31);
        if ((block_bitmap[b >> 5] & mask) == 0u) {
          atomicOr(&block_bitmap[b >> 5], mask);
        }
      }
    }
    const int count = max(0, min(selected_counts[row], max_selected));
    const int32_t* qi = max_selected == 0 ? selected_indices : selected_indices + static_cast<int64_t>(row) * max_selected;
    for (int i = static_cast<int>(threadIdx.x); i < count; i += static_cast<int>(blockDim.x)) {
      const int idx = qi[i];
      if (idx < 0 || idx >= pos || idx > query_pos || idx >= main_capacity) continue;
      const int b = idx >> 2;
      if (b >= prefix_block_limit) continue;
      const uint32_t mask = 1u << (b & 31);
      if ((block_bitmap[b >> 5] & mask) == 0u) {
        atomicOr(&block_bitmap[b >> 5], mask);
      }
    }
  }
}

// Single-CTA ordered compaction so `stage_list[1..count]` stays ascending (attention sinks at positions 0.. come first).
__global__ void __launch_bounds__(kDsaResolveThreads) DsaPrefillCompactBlocksKernel(
    const uint32_t* __restrict__ block_bitmap,
    const int32_t* __restrict__ seqlens_k,
    int32_t* __restrict__ stage_list,
    int32_t* __restrict__ hot_ctl,
    int sequence_length,
    int main_capacity) {
  __shared__ int warp_sums[32];
  const int tid = static_cast<int>(threadIdx.x);
  const int64_t total_len_64 = static_cast<int64_t>(seqlens_k[0]) + 1;
  if (total_len_64 < sequence_length || total_len_64 > main_capacity) {
    if (tid == 0) stage_list[0] = 0;
    return;
  }
  const int pos = static_cast<int>(total_len_64) - sequence_length;
  if (pos <= 0) {
    if (tid == 0) stage_list[0] = 0;
    return;
  }
  const int prefix_blocks = (pos + kDsaKvHotPageTokens - 1) >> 2;
  const int words = (prefix_blocks + 31) >> 5;
  int out_pos = 0;
  for (int base_w = 0; base_w < words; base_w += kDsaResolveThreads) {
    const int w = base_w + tid;
    const uint32_t bits = (w < words) ? block_bitmap[w] : 0u;
    const int pop = __popc(bits);
    int chunk_total = 0;
    const int base_rank = DsaKvBlockScan(pop, warp_sums, chunk_total);
    uint32_t rem = bits;
    int offset = 0;
    while (rem != 0u) {
      const int bit = __ffs(rem) - 1;
      stage_list[1 + out_pos + base_rank + offset] = (w << 5) + bit;
      rem &= (rem - 1u);
      ++offset;
    }
    out_pos += chunk_total;
    __syncthreads();
  }
  if (tid == 0) {
    stage_list[0] = out_pos;
    if (hot_ctl != nullptr) {
      unsigned long long* counters = reinterpret_cast<unsigned long long*>(hot_ctl + 6);
      counters[3] += static_cast<unsigned long long>(out_pos);
    }
  }
}

__global__ void DsaPrefillStageCopyInKernel(
    const int32_t* __restrict__ stage_list,
    const uint8_t* __restrict__ host_key,
    const uint8_t* __restrict__ host_value,
    uint8_t* __restrict__ stage_key,
    uint8_t* __restrict__ stage_value,
    int kv_num_heads,
    int cache_capacity,
    int row_bytes) {
  const int count = stage_list[0];
  for (int k = static_cast<int>(blockIdx.x); k < count; k += static_cast<int>(gridDim.x)) {
    const int b = stage_list[1 + k];
    const int pos = b << 2;
    const int valid_tokens = min(kDsaKvHotPageTokens, max(0, cache_capacity - pos));
    const int copy_bytes = valid_tokens * row_bytes;
    if (copy_bytes <= 0) continue;
    for (int h = 0; h < kv_num_heads; ++h) {
      const int64_t off = (static_cast<int64_t>(h) * cache_capacity + pos) * row_bytes;
      CopyContiguousBytes(stage_key + off, host_key + off, copy_bytes);
      CopyContiguousBytes(stage_value + off, host_value + off, copy_bytes);
    }
  }
}

__global__ void DsaPrefillStageCopyOutKernel(
    const int32_t* __restrict__ seqlens_k,
    const uint8_t* __restrict__ stage_key,
    const uint8_t* __restrict__ stage_value,
    uint8_t* __restrict__ host_key,
    uint8_t* __restrict__ host_value,
    int sequence_length,
    int kv_num_heads,
    int cache_capacity,
    int row_bytes) {
  const int64_t total_len_64 = static_cast<int64_t>(seqlens_k[0]) + 1;
  if (total_len_64 < sequence_length || total_len_64 > cache_capacity) return;
  const int pos = static_cast<int>(total_len_64) - sequence_length;
  const int64_t span_bytes = static_cast<int64_t>(sequence_length) * row_bytes;
  const int64_t idx0 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int h = 0; h < kv_num_heads; ++h) {
    const int64_t off = (static_cast<int64_t>(h) * cache_capacity + pos) * row_bytes;
    const uint8_t* sk = stage_key + off;
    const uint8_t* sv = stage_value + off;
    uint8_t* hk = host_key + off;
    uint8_t* hv = host_value + off;
    if ((span_bytes & 15) == 0 &&
        ((reinterpret_cast<uintptr_t>(sk) | reinterpret_cast<uintptr_t>(sv) |
          reinterpret_cast<uintptr_t>(hk) | reinterpret_cast<uintptr_t>(hv)) &
         15) == 0) {
      const int64_t vecs = span_bytes >> 4;
      const uint4* sk4 = reinterpret_cast<const uint4*>(sk);
      const uint4* sv4 = reinterpret_cast<const uint4*>(sv);
      uint4* hk4 = reinterpret_cast<uint4*>(hk);
      uint4* hv4 = reinterpret_cast<uint4*>(hv);
      for (int64_t i = idx0; i < vecs; i += stride) {
        hk4[i] = sk4[i];
        hv4[i] = sv4[i];
      }
    } else {
      for (int64_t i = idx0; i < span_bytes; i += stride) {
        hk[i] = sk[i];
        hv[i] = sv[i];
      }
    }
  }
}

// Resets `m` after a prefill chunk and populates `miss_block`/`miss_slot` with up to `n_slots` blocks already resident
// in `stage_key`/`stage_value` (the newly appended tail blocks plus the lowest-index staged prefix / sink blocks),
// followed by DsaKvHotCopyKernel (VRAM -> VRAM) so decode starts with a pre-warmed hot cache at zero PCIe cost.
__global__ void __launch_bounds__(kDsaResolveThreads) DsaSeedHotCacheMapKernel(
    DsaKvHotCacheMap m,
    const int32_t* __restrict__ stage_list,
    const int32_t* __restrict__ seqlens_k,
    int sequence_length,
    int cache_capacity) {
  const int tid = static_cast<int>(threadIdx.x);
  for (int i = tid; i < m.n_blocks; i += kDsaResolveThreads) {
    m.page_table[i] = -1;
  }
  for (int i = tid; i < m.n_slots; i += kDsaResolveThreads) {
    m.slot_block[i] = -1;
    m.slot_stamp[i] = 0;
    m.slot_ref[i] = 0;
  }
  __syncthreads();

  const int64_t total_len_64 = static_cast<int64_t>(seqlens_k[0]) + 1;
  if (total_len_64 < sequence_length || total_len_64 > cache_capacity) {
    if (tid == 0) {
      m.ctl[0] = 0;
      m.ctl[1] = 0;
      m.ctl[2] = 0;
      m.ctl[4] = -1;
      m.ctl[5] = 0;
    }
    return;
  }

  const int total_len = static_cast<int>(total_len_64);
  const int pos = total_len - sequence_length;
  const int end_block = (total_len + kDsaKvHotPageTokens - 1) >> 2;
  const int pos_block = pos >> 2;
  const int tail_blocks = max(0, end_block - pos_block);
  const int tail_take = min(m.n_slots, tail_blocks);
  const int tail_first = end_block - tail_take;

  const int staged_prefix_count = (stage_list != nullptr) ? stage_list[0] : 0;
  __shared__ int s_prefix_take;
  if (tid == 0) {
    int p_take = 0;
    const int room = m.n_slots - tail_take;
    while (p_take < staged_prefix_count && p_take < room && stage_list[1 + p_take] < tail_first) {
      ++p_take;
    }
    s_prefix_take = p_take;
  }
  __syncthreads();

  const int prefix_take = s_prefix_take;
  const int total_placed = prefix_take + tail_take;
  for (int s = tid; s < total_placed; s += kDsaResolveThreads) {
    const int b = (s < prefix_take) ? stage_list[1 + s] : (tail_first + (s - prefix_take));
    m.miss_block[s] = b;
    m.miss_slot[s] = s;
    m.page_table[b] = s;
    m.slot_block[s] = b;
    m.slot_stamp[s] = 1;
    m.slot_ref[s] = 1;
  }
  if (tid == 0) {
    m.ctl[0] = 1;
    m.ctl[1] = (m.n_slots > 0) ? (total_placed % m.n_slots) : 0;
    m.ctl[2] = total_placed;
    m.ctl[4] = total_len - 1;
    m.ctl[5] = end_block;
  }
}

}  // namespace

Status ResetDsaKvHotCacheMap(cudaStream_t stream, const DsaKvHotCacheMap& map) {
  if (map.page_table == nullptr || map.ctl == nullptr) return Status::OK();
  DsaKvHotResetKernel<<<128, 256, 0, stream>>>(map);
  return CUDA_CALL(cudaGetLastError());
}

DsaKvHotCacheCounters ReadDsaKvHotCacheCounters(const DsaKvHotCacheMap& map) {
  DsaKvHotCacheCounters out{};
  if (map.ctl == nullptr) return out;
  alignas(unsigned long long) int32_t host_ctl[kDsaKvHotCtlInts]{};
  if (cudaMemcpy(host_ctl, map.ctl, sizeof(host_ctl), cudaMemcpyDeviceToHost) != cudaSuccess) {
    static_cast<void>(cudaGetLastError());
    return out;
  }
  const unsigned long long* u = reinterpret_cast<const unsigned long long*>(host_ctl + 6);
  out.h2d_miss_blocks = u[0];
  out.block_lookups = u[1];
  out.decode_calls = u[2];
  out.prefill_staged_blocks = u[3];
  out.overflow = (host_ctl[3] != 0);
  return out;
}

namespace {

__device__ __forceinline__ bool DsaCptcRowAccepted(const DsaCptcDenseCache& dense, const int32_t* seqlens_k,
                                                   int batch, int sequence_length, int capacity) {
  const int64_t total = static_cast<int64_t>(seqlens_k[batch]) + 1;
  const int64_t start = total - sequence_length;
  if (start < 0 || total > capacity) return false;
  if (start == 0) return true;
  const int committed = dense.committed_length[batch];
  if (committed < 0 || start > committed) return false;
  const int sealed = dense.sealed_end[batch];
  return sealed == kDsaCptcSinkTokens || start >= sealed;
}

// Grid: (batch, kv_num_heads). Runs before any CPTC kernel of the step reads or writes the window.
__global__ void DsaCptcPreflightKernel(DsaCptcDenseCache dense, const int32_t* __restrict__ seqlens_k,
                                       int32_t* __restrict__ effective_seqlens_k, int32_t* error_flag,
                                       int batch_size, int sequence_length, int kv_num_heads, int head_size,
                                       int capacity, bool require_all_rows_valid) {
  const int batch = static_cast<int>(blockIdx.x);
  const int kv_head = static_cast<int>(blockIdx.y);
  bool accepted = DsaCptcRowAccepted(dense, seqlens_k, batch, sequence_length, capacity);
  if (accepted && require_all_rows_valid) {
    for (int b = 0; b < batch_size && accepted; ++b) {
      accepted = DsaCptcRowAccepted(dense, seqlens_k, b, sequence_length, capacity);
    }
  }
  if (kv_head == 0 && threadIdx.x == 0) {
    effective_seqlens_k[batch] = accepted ? seqlens_k[batch] : -1;
    if (!accepted && error_flag != nullptr) {
      atomicCAS(error_flag, kDynamicSparseAttentionValidationOk, kDynamicSparseAttentionInvalidCptcLength);
    }
  }
  if (!accepted || seqlens_k[batch] + 1 != sequence_length) return;

  // head_size is a multiple of 32, so every per-head plane is a whole number of 16-byte vectors.
  const int64_t bh = static_cast<int64_t>(batch) * kv_num_heads + kv_head;
  const int64_t sink_vectors = static_cast<int64_t>(kDsaCptcSinkTokens) * head_size / 8;
  const int64_t ring_vectors = static_cast<int64_t>(kDsaCptcRingTokens) * head_size / 8;
  const uint4 zero = make_uint4(0, 0, 0, 0);
  uint4* sink_key = reinterpret_cast<uint4*>(dense.sink_key) + bh * sink_vectors;
  uint4* sink_value = reinterpret_cast<uint4*>(dense.sink_value) + bh * sink_vectors;
  uint4* ring_key = reinterpret_cast<uint4*>(dense.ring_key) + bh * ring_vectors;
  uint4* ring_value = reinterpret_cast<uint4*>(dense.ring_value) + bh * ring_vectors;
  for (int64_t i = threadIdx.x; i < sink_vectors; i += blockDim.x) {
    sink_key[i] = zero;
    sink_value[i] = zero;
  }
  for (int64_t i = threadIdx.x; i < ring_vectors; i += blockDim.x) {
    ring_key[i] = zero;
    ring_value[i] = zero;
  }
}

// Grid: (x, batch). Runs after every CPTC kernel of the step. A captured batch-1 verify window may process only its
// first active rows, so the committed length ends after them: a later step cannot start past the written rows.
template <typename T>
__global__ void DsaCptcCommitKernel(DsaCptcDenseCache dense, const int32_t* __restrict__ effective_seqlens_k,
                                    T* __restrict__ output, int64_t output_elements_per_batch,
                                    const int64_t* __restrict__ active_rows, int sequence_length) {
  const int batch = static_cast<int>(blockIdx.y);
  const int32_t length = effective_seqlens_k[batch];
  if (length >= 0) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
      const int skipped = sequence_length - dsa_prefill::ActiveRows(active_rows, sequence_length);
      dense.committed_length[batch] = length + 1 - skipped;
    }
    return;
  }
  const T nan_value = dsa_dynamic_kv::StoreFromFloat<T>(__int_as_float(0x7fc00000));
  T* row_output = output + static_cast<int64_t>(batch) * output_elements_per_batch;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < output_elements_per_batch;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    row_output[i] = nan_value;
  }
}

}  // namespace

Status LaunchDsaCptcPreflight(cudaStream_t stream, const DsaCptcDenseCache& dense, const int32_t* seqlens_k,
                              int32_t* effective_seqlens_k, int32_t* error_flag, int batch_size,
                              int sequence_length, int kv_num_heads, int head_size, int capacity,
                              bool require_all_rows_valid) {
  ORT_RETURN_IF_NOT(dense.committed_length != nullptr && dense.sealed_end != nullptr && head_size % 8 == 0,
                    "DynamicSparseAttention: SealKV CPTC preflight requires an initialized window.");
  if (batch_size <= 0) return Status::OK();
  const dim3 grid(static_cast<unsigned int>(batch_size), static_cast<unsigned int>(kv_num_heads));
  DsaCptcPreflightKernel<<<grid, 256, 0, stream>>>(dense, seqlens_k, effective_seqlens_k, error_flag, batch_size,
                                                   sequence_length, kv_num_heads, head_size, capacity,
                                                   require_all_rows_valid);
  return CUDA_CALL(cudaGetLastError());
}

template <typename T>
Status LaunchDsaCptcCommit(cudaStream_t stream, const DsaCptcDenseCache& dense, const int32_t* effective_seqlens_k,
                           T* output, int batch_size, int64_t output_elements_per_batch, const int64_t* active_rows,
                           int sequence_length) {
  if (batch_size <= 0) return Status::OK();
  ORT_RETURN_IF(active_rows != nullptr && batch_size != 1,
                "DynamicSparseAttention: SealKV CPTC active rows require a single batch row.");
  constexpr int kThreads = 256;
  const int64_t blocks = std::min<int64_t>(
      std::max<int64_t>((output_elements_per_batch + kThreads - 1) / kThreads, 1), 1024);
  const dim3 grid(static_cast<unsigned int>(blocks), static_cast<unsigned int>(batch_size));
  DsaCptcCommitKernel<T><<<grid, kThreads, 0, stream>>>(dense, effective_seqlens_k, output,
                                                        output_elements_per_batch, active_rows, sequence_length);
  return CUDA_CALL(cudaGetLastError());
}

template Status LaunchDsaCptcCommit<float>(cudaStream_t, const DsaCptcDenseCache&, const int32_t*, float*, int,
                                           int64_t, const int64_t*, int);
template Status LaunchDsaCptcCommit<half>(cudaStream_t, const DsaCptcDenseCache&, const int32_t*, half*, int,
                                          int64_t, const int64_t*, int);
template Status LaunchDsaCptcCommit<__nv_bfloat16>(cudaStream_t, const DsaCptcDenseCache&, const int32_t*,
                                                   __nv_bfloat16*, int, int64_t, const int64_t*, int);

template <typename T>
Status LaunchDynamicSparseAttention(
    cudaStream_t stream,
    const DynamicSparseAttentionParameters& parameters,
    const DynamicSparseAttentionData<T>& data,
    bool initialize_key_cache,
    bool initialize_value_cache,
    const cudaDeviceProp& device_prop,
    const std::function<void*(size_t)>& allocate_union_workspace) {
  const int max_threads_per_block = device_prop.maxThreadsPerBlock;
  const size_t max_shared_memory_per_block = device_prop.sharedMemPerBlock;
  const int threads = GetThreadsPerBlock(parameters.head_size);
  ORT_RETURN_IF_NOT(threads <= max_threads_per_block,
                    "DynamicSparseAttention: head_size exceeds the CUDA thread-block limit.");

  if (data.dynamic_kv_mode != DsaDynamicKvMode::kNone) {
    ORT_RETURN_IF(data.row_offsets != nullptr, "DynamicSparseAttention: row_offsets need an INT8 KV cache.");
    // The dynamic-KV kernels attend over the selected main-cache tokens only.
    if (parameters.attention_mode != DynamicSparseAttentionMode::kSelectedOnly ||
        parameters.selected_kv_source != DynamicSparseAttentionKvSource::kMain) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, NOT_IMPLEMENTED,
                             "DynamicSparseAttention dynamic KV formats (k8v4, nvfp4_g16, k4v4_cptc, k4v2_cptc) support only "
                             "attention_mode='selected_only' with selected_kv_source='main'.");
    }
    const int64_t total_slots =
        static_cast<int64_t>(parameters.batch_size) * parameters.kv_num_heads * parameters.cache_capacity;
    const size_t key_row_bytes =
        data.dynamic_kv_mode == DsaDynamicKvMode::kK8V4       ? static_cast<size_t>(parameters.head_size)
        : data.dynamic_kv_mode == DsaDynamicKvMode::kK2V2Cptc ? static_cast<size_t>(parameters.head_size / 4)
                                                              : static_cast<size_t>(parameters.head_size / 2);
    const size_t val_row_bytes =
        (data.dynamic_kv_mode == DsaDynamicKvMode::kK4V2Cptc || data.dynamic_kv_mode == DsaDynamicKvMode::kK2V2Cptc)
            ? static_cast<size_t>(parameters.head_size / 4)
            : static_cast<size_t>(parameters.head_size / 2);
    const size_t key_bytes = SafeInt<size_t>(total_slots) * key_row_bytes;
    const size_t val_bytes = SafeInt<size_t>(total_slots) * val_row_bytes;
    if (initialize_key_cache) {
      if (data.past_key == nullptr) {
        CUDA_RETURN_IF_ERROR(cudaMemsetAsync(data.present_key, 0, key_bytes, stream));
      } else {
        CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(
            data.present_key, data.past_key, key_bytes, cudaMemcpyDeviceToDevice, stream));
      }
    }
    if (initialize_value_cache) {
      if (data.past_value == nullptr) {
        CUDA_RETURN_IF_ERROR(cudaMemsetAsync(data.present_value, 0, val_bytes, stream));
      } else {
        CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(
            data.present_value, data.past_value, val_bytes, cudaMemcpyDeviceToDevice, stream));
      }
    }

    const int total_rows = parameters.batch_size * parameters.sequence_length;
    const int packed_stride = parameters.query_hidden_size + 2 * parameters.kv_hidden_size;
    const dim3 append_grid(static_cast<unsigned int>(total_rows), static_cast<unsigned int>(parameters.kv_num_heads));

    auto launch_append = [&](auto mode_tag, auto hd_tag) {
      constexpr DsaDynamicKvMode kM = decltype(mode_tag)::value;
      constexpr int kHD = decltype(hd_tag)::value;
      dsa_dynamic_kv::DsaAppendDynamicKvKernel<T, kM, kHD><<<append_grid, 64, 0, stream>>>(
          data.query, data.key, data.value, reinterpret_cast<uint8_t*>(data.present_key),
          reinterpret_cast<uint8_t*>(data.present_value), data.key_side, data.value_side,
          data.seqlens_k, data.position_ids, data.cos_cache, data.sin_cache, data.k_norm_weight,
          total_rows, parameters.sequence_length, parameters.kv_num_heads,
          parameters.query_hidden_size, parameters.kv_hidden_size, packed_stride,
          parameters.cache_capacity, parameters.rotary_dim, parameters.rotary_max_position,
          parameters.rotary_offset, parameters.rotary_interleaved, parameters.is_packed_qkv,
          parameters.qk_norm_epsilon, data.query_fp16, data.key_fp16, data.value_fp16, data.rotary_fp32, data.norm_fp32,
          data.active_rows);
    };
    auto dispatch_append_hd = [&](auto mode_tag) -> Status {
      switch (parameters.head_size) {
        case 32:
          launch_append(mode_tag, std::integral_constant<int, 32>{});
          break;
        case 64:
          launch_append(mode_tag, std::integral_constant<int, 64>{});
          break;
        case 128:
          launch_append(mode_tag, std::integral_constant<int, 128>{});
          break;
        case 256:
          launch_append(mode_tag, std::integral_constant<int, 256>{});
          break;
        default:
          return ORT_MAKE_STATUS(ONNXRUNTIME, NOT_IMPLEMENTED,
                                 "DynamicSparseAttention dynamic KV requires head_size in {32, 64, 128, 256}.");
      }
      return CUDA_CALL(cudaGetLastError());
    };
    const bool cptc_prefill = IsDsaCptcMode(data.dynamic_kv_mode) && parameters.sequence_length > 8;
    __nv_bfloat16* chunk_rot_k = nullptr;
    __nv_bfloat16* chunk_rot_v = nullptr;
    auto prepare_or_append_cptc = [&](bool prepare_chunk) -> Status {
      const bool is_k2v2 = data.dynamic_kv_mode == DsaDynamicKvMode::kK2V2Cptc;
      const bool is_k4v2 = data.dynamic_kv_mode == DsaDynamicKvMode::kK4V2Cptc;
      ORT_RETURN_IF_NOT(data.cptc_dense_cache != nullptr,
                        "DynamicSparseAttention: CPTC requires initialized dense sink/ring buffers.");
      const DsaCptcDenseCache dense = *data.cptc_dense_cache;
      auto launch_cptc_append_seal = [&](auto hd_tag) -> Status {
        constexpr int kHD = decltype(hd_tag)::value;
        constexpr size_t kSealSmem = dsa_cptc::SealBlocksSharedBytes<kHD>();
        const size_t max_optin_smem = static_cast<size_t>(
            std::max<size_t>(device_prop.sharedMemPerBlock, device_prop.sharedMemPerBlockOptin));
        auto launch_seal_2bit = [&](auto from_prefill_tag, auto dual_role_tag, const dim3& grid,
                                    const __nv_bfloat16* rot_k, const __nv_bfloat16* rot_v) -> Status {
          constexpr bool kFromPrefill = decltype(from_prefill_tag)::value;
          constexpr bool kDualRole = decltype(dual_role_tag)::value;
          constexpr size_t kSeal2Smem4 = dsa_cptc::SealBlocks2BitSharedBytes<kHD, 4>();
          if (kSeal2Smem4 <= max_optin_smem) {
            auto seal_2b = dsa_cptc::DsaCptcSealBlocks2BitKernel<kHD, kFromPrefill, 4, kDualRole>;
            CUDA_RETURN_IF_ERROR(cudaFuncSetAttribute(
                seal_2b, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kSeal2Smem4)));
            seal_2b<<<grid, 128, kSeal2Smem4, stream>>>(
                rot_k, rot_v, dense,
                reinterpret_cast<uint8_t*>(data.present_key), reinterpret_cast<uint8_t*>(data.present_value),
                reinterpret_cast<uint8_t*>(data.key_side), reinterpret_cast<uint8_t*>(data.value_side),
                data.seqlens_k, parameters.sequence_length, parameters.kv_num_heads, parameters.cache_capacity);
          } else {
            constexpr size_t kSeal2Smem2 = dsa_cptc::SealBlocks2BitSharedBytes<kHD, 2>();
            auto seal_2b = dsa_cptc::DsaCptcSealBlocks2BitKernel<kHD, kFromPrefill, 2, kDualRole>;
            CUDA_RETURN_IF_ERROR(cudaFuncSetAttribute(
                seal_2b, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kSeal2Smem2)));
            seal_2b<<<grid, 64, kSeal2Smem2, stream>>>(
                rot_k, rot_v, dense,
                reinterpret_cast<uint8_t*>(data.present_key), reinterpret_cast<uint8_t*>(data.present_value),
                reinterpret_cast<uint8_t*>(data.key_side), reinterpret_cast<uint8_t*>(data.value_side),
                data.seqlens_k, parameters.sequence_length, parameters.kv_num_heads, parameters.cache_capacity);
          }
          return CUDA_CALL(cudaGetLastError());
        };
        if (parameters.sequence_length > 8) {
          if (prepare_chunk) {
            ORT_RETURN_IF_NOT(data.attention_workspace != nullptr,
                              "DynamicSparseAttention: CPTC prefill requires rotated-chunk workspace.");
            const size_t chunk_elems = SafeInt<size_t>(parameters.batch_size) * parameters.kv_num_heads *
                                       parameters.sequence_length * kHD;
            chunk_rot_k = reinterpret_cast<__nv_bfloat16*>(data.attention_workspace);
            chunk_rot_v = chunk_rot_k + chunk_elems;
            dsa_cptc::DsaCptcRotateChunkKernel<T, kHD><<<append_grid, 64, 0, stream>>>(
                data.query, data.key, data.value, chunk_rot_k, chunk_rot_v, dense,
                data.seqlens_k, data.position_ids, data.cos_cache, data.sin_cache, data.k_norm_weight,
                total_rows, parameters.sequence_length, parameters.kv_num_heads,
                parameters.query_hidden_size, parameters.kv_hidden_size, packed_stride,
                parameters.cache_capacity, parameters.rotary_dim, parameters.rotary_max_position,
                parameters.rotary_offset, parameters.rotary_interleaved, parameters.is_packed_qkv,
                parameters.qk_norm_epsilon, data.query_fp16, data.key_fp16, data.value_fp16,
                data.rotary_fp32, data.norm_fp32);
            return CUDA_CALL(cudaGetLastError());
          }

          const int max_new_blocks =
              (parameters.sequence_length + kDsaCptcRingTokens) / kDsaCptcBlockSize + 1;
          if (is_k2v2) {
            const dim3 seal_grid_2(static_cast<unsigned int>(max_new_blocks),
                                   static_cast<unsigned int>(parameters.kv_num_heads * 2),
                                   static_cast<unsigned int>(parameters.batch_size));
            ORT_RETURN_IF_ERROR(launch_seal_2bit(std::true_type{}, std::true_type{}, seal_grid_2,
                                                 chunk_rot_k, chunk_rot_v));
          } else if (!is_k4v2) {
            auto seal_kernel = dsa_cptc::DsaCptcSealBlocksKernel<kHD, true, false>;
            CUDA_RETURN_IF_ERROR(cudaFuncSetAttribute(
                seal_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kSealSmem)));
            const dim3 seal_grid(static_cast<unsigned int>(max_new_blocks),
                                 static_cast<unsigned int>(parameters.kv_num_heads * 2),
                                 static_cast<unsigned int>(parameters.batch_size));
            seal_kernel<<<seal_grid, 128, kSealSmem, stream>>>(
                chunk_rot_k, chunk_rot_v, dense,
                reinterpret_cast<uint8_t*>(data.present_key), reinterpret_cast<uint8_t*>(data.present_value),
                reinterpret_cast<uint8_t*>(data.key_side), reinterpret_cast<uint8_t*>(data.value_side),
                data.seqlens_k, parameters.sequence_length, parameters.kv_num_heads, parameters.cache_capacity);
            CUDA_RETURN_IF_ERROR(cudaGetLastError());
          } else {
            auto seal_k = dsa_cptc::DsaCptcSealBlocksKernel<kHD, true, true>;
            CUDA_RETURN_IF_ERROR(cudaFuncSetAttribute(
                seal_k, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kSealSmem)));
            const dim3 seal_grid_1(static_cast<unsigned int>(max_new_blocks),
                                   static_cast<unsigned int>(parameters.kv_num_heads),
                                   static_cast<unsigned int>(parameters.batch_size));
            seal_k<<<seal_grid_1, 128, kSealSmem, stream>>>(
                chunk_rot_k, chunk_rot_v, dense,
                reinterpret_cast<uint8_t*>(data.present_key), reinterpret_cast<uint8_t*>(data.present_value),
                reinterpret_cast<uint8_t*>(data.key_side), reinterpret_cast<uint8_t*>(data.value_side),
                data.seqlens_k, parameters.sequence_length, parameters.kv_num_heads, parameters.cache_capacity);
            CUDA_RETURN_IF_ERROR(cudaGetLastError());

            ORT_RETURN_IF_ERROR(launch_seal_2bit(std::true_type{}, std::false_type{}, seal_grid_1,
                                                 nullptr, chunk_rot_v));
          }

          const int copy_count = std::min(parameters.sequence_length, kDsaCptcRingTokens);
          const dim3 ring_grid(static_cast<unsigned int>(parameters.batch_size * copy_count),
                               static_cast<unsigned int>(parameters.kv_num_heads));
          dsa_cptc::DsaCptcUpdateRingKernel<kHD><<<ring_grid, 64, 0, stream>>>(
              chunk_rot_k, chunk_rot_v, dense, data.seqlens_k, parameters.sequence_length,
              copy_count, parameters.kv_num_heads, parameters.cache_capacity);
          return CUDA_CALL(cudaGetLastError());
        } else {
          // Decode (CUDA-Graph safe): seal any completed blocks from ring BEFORE overwriting ring slots.
          if (is_k2v2) {
            const dim3 seal_grid_2(2u,
                                   static_cast<unsigned int>(parameters.kv_num_heads * 2),
                                   static_cast<unsigned int>(parameters.batch_size));
            ORT_RETURN_IF_ERROR(launch_seal_2bit(std::false_type{}, std::true_type{}, seal_grid_2, nullptr, nullptr));
          } else if (!is_k4v2) {
            auto seal_kernel = dsa_cptc::DsaCptcSealBlocksKernel<kHD, false, false>;
            CUDA_RETURN_IF_ERROR(cudaFuncSetAttribute(
                seal_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kSealSmem)));
            const dim3 seal_grid(2u,
                                 static_cast<unsigned int>(parameters.kv_num_heads * 2),
                                 static_cast<unsigned int>(parameters.batch_size));
            seal_kernel<<<seal_grid, 128, kSealSmem, stream>>>(
                nullptr, nullptr, dense,
                reinterpret_cast<uint8_t*>(data.present_key), reinterpret_cast<uint8_t*>(data.present_value),
                reinterpret_cast<uint8_t*>(data.key_side), reinterpret_cast<uint8_t*>(data.value_side),
                data.seqlens_k, parameters.sequence_length, parameters.kv_num_heads, parameters.cache_capacity);
            CUDA_RETURN_IF_ERROR(cudaGetLastError());
          } else {
            auto seal_k = dsa_cptc::DsaCptcSealBlocksKernel<kHD, false, true>;
            CUDA_RETURN_IF_ERROR(cudaFuncSetAttribute(
                seal_k, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kSealSmem)));
            const dim3 seal_grid_1(2u,
                                   static_cast<unsigned int>(parameters.kv_num_heads),
                                   static_cast<unsigned int>(parameters.batch_size));
            seal_k<<<seal_grid_1, 128, kSealSmem, stream>>>(
                nullptr, nullptr, dense,
                reinterpret_cast<uint8_t*>(data.present_key), reinterpret_cast<uint8_t*>(data.present_value),
                reinterpret_cast<uint8_t*>(data.key_side), reinterpret_cast<uint8_t*>(data.value_side),
                data.seqlens_k, parameters.sequence_length, parameters.kv_num_heads, parameters.cache_capacity);
            CUDA_RETURN_IF_ERROR(cudaGetLastError());

            ORT_RETURN_IF_ERROR(launch_seal_2bit(std::false_type{}, std::false_type{}, seal_grid_1, nullptr, nullptr));
          }

          dsa_cptc::DsaCptcAppendRingSinkKernel<T, kHD><<<append_grid, 64, 0, stream>>>(
              data.query, data.key, data.value, dense,
              data.seqlens_k, data.position_ids, data.cos_cache, data.sin_cache, data.k_norm_weight,
              total_rows, parameters.sequence_length, parameters.kv_num_heads,
              parameters.query_hidden_size, parameters.kv_hidden_size, packed_stride,
              parameters.cache_capacity, parameters.rotary_dim, parameters.rotary_max_position,
              parameters.rotary_offset, parameters.rotary_interleaved, parameters.is_packed_qkv,
              parameters.qk_norm_epsilon, data.query_fp16, data.key_fp16, data.value_fp16,
              data.rotary_fp32, data.norm_fp32, data.active_rows);
          return CUDA_CALL(cudaGetLastError());
        }
      };
      switch (parameters.head_size) {
        case 32:
          return launch_cptc_append_seal(std::integral_constant<int, 32>{});
        case 64:
          return launch_cptc_append_seal(std::integral_constant<int, 64>{});
        case 128:
          return launch_cptc_append_seal(std::integral_constant<int, 128>{});
        case 256:
          return launch_cptc_append_seal(std::integral_constant<int, 256>{});
        default:
          return ORT_MAKE_STATUS(ONNXRUNTIME, NOT_IMPLEMENTED,
                                 "DynamicSparseAttention k4v4_cptc requires head_size in {32, 64, 128, 256}.");
      }
    };
    if (data.dynamic_kv_mode == DsaDynamicKvMode::kK8V4) {
      ORT_RETURN_IF_ERROR(dispatch_append_hd(std::integral_constant<DsaDynamicKvMode, DsaDynamicKvMode::kK8V4>{}));
    } else if (data.dynamic_kv_mode == DsaDynamicKvMode::kNvfp4G16) {
      ORT_RETURN_IF_ERROR(dispatch_append_hd(std::integral_constant<DsaDynamicKvMode, DsaDynamicKvMode::kNvfp4G16>{}));
    } else {
      ORT_RETURN_IF_ERROR(prepare_or_append_cptc(cptc_prefill));
    }

    const int64_t query_blocks =
        static_cast<int64_t>(parameters.batch_size) * parameters.sequence_length * parameters.num_heads;
    ORT_RETURN_IF_ERROR(CheckBlockCount(query_blocks, "dynamic KV query preparation"));
    const bool need_prepare_query =
        parameters.is_packed_qkv || data.q_norm_weight != nullptr || parameters.rotary_dim > 0;
    const bool query_for_attn_fp16 = data.query_fp16;
    const T* query_for_attn = need_prepare_query ? data.prepared_query : data.query;
    if (need_prepare_query) {
      const size_t prepare_shared_bytes = static_cast<size_t>(threads) * sizeof(float);
      PrepareQueryKernel<<<static_cast<int>(query_blocks), threads, prepare_shared_bytes, stream>>>(
          data.query, data.prepared_query, data.seqlens_k, data.position_ids,
          data.cos_cache, data.sin_cache, data.q_norm_weight,
          static_cast<int>(query_blocks), parameters.sequence_length, parameters.num_heads,
          parameters.head_size,
          parameters.is_packed_qkv ? packed_stride : parameters.query_hidden_size,
          parameters.rotary_dim, parameters.rotary_max_position, parameters.rotary_offset,
          parameters.rotary_interleaved, parameters.qk_norm_epsilon,
          query_for_attn_fp16, data.query_fp16, data.rotary_fp32, data.norm_fp32, data.active_rows);
      CUDA_RETURN_IF_ERROR(cudaGetLastError());
    }

    static const bool force_dyn_ref = ParseEnvironmentVariableWithDefault<int>("ORT_DSA_DYNAMIC_KV_REF", 0) != 0;
    const bool tc_eligible =
        !force_dyn_ref && device_prop.major >= 8 &&
        DynamicKvTensorCoreEligible(parameters, std::is_same_v<T, __nv_bfloat16>, data.head_sink != nullptr) &&
        IsAligned(data.present_key, 16) && IsAligned(data.present_value, 16) &&
        IsAligned(data.value_side, 16) &&
        (data.dynamic_kv_mode == DsaDynamicKvMode::kK8V4 || IsAligned(data.key_side, 16)) &&
        (!IsDsaCptcMode(data.dynamic_kv_mode) ||
         (parameters.cache_capacity % 4 == 0 && data.cptc_dense_cache != nullptr));

    if constexpr (std::is_same_v<T, __nv_bfloat16>) {
      if (tc_eligible) {
        auto try_launch_tc = [&](auto mode_tag) -> std::optional<Status> {
          constexpr DsaDynamicKvMode kM = decltype(mode_tag)::value;
          const bool use_split_k =
              parameters.sequence_length <= 8 && data.attention_workspace != nullptr &&
              IsAligned(data.attention_workspace, 16);
          const auto tc_kernel = use_split_k
                                     ? dsa_dynamic_kv::DynamicSparseAttentionDynamicKvTcKernel<kM, true>
                                     : dsa_dynamic_kv::DynamicSparseAttentionDynamicKvTcKernel<kM, false>;
          cudaFuncAttributes attributes{};
          CUDA_RETURN_IF_ERROR(cudaFuncGetAttributes(&attributes, tc_kernel));
          if (attributes.ptxVersion < 80) return std::nullopt;

          if (use_split_k) {
            constexpr size_t kSmem = dsa_dynamic_kv::DynamicKvTcSharedBytes<kM, true>();
            CUDA_RETURN_IF_ERROR(cudaFuncSetAttribute(
                tc_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kSmem)));
            int blocks_per_sm = 0;
            CUDA_RETURN_IF_ERROR(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                &blocks_per_sm, tc_kernel, dsa_dynamic_kv::kDynThreads, kSmem));
            const int resident_ctas = std::max(1, device_prop.multiProcessorCount * std::max(blocks_per_sm, 1));
            const int64_t tiles =
                (static_cast<int64_t>(parameters.max_selected) + dsa_dynamic_kv::kDynDecodeCandTile - 1) /
                dsa_dynamic_kv::kDynDecodeCandTile;
            const int64_t ws_splits = std::max<int64_t>(1, std::min<int64_t>(tiles, dsa_prefill::kMaxPlanSplits));

            dsa_prefill::DecodeSplitPlan plan;
            int grid_splits = 1;
            int split_count = static_cast<int>(ws_splits);
            if (total_rows <= dsa_prefill::kMaxPlanRows) {
              const int first_active = data.active_rows != nullptr ? 1 : total_rows;
              plan.enabled = 1;
              for (int active = 1; active <= total_rows; ++active) {
                int64_t tiles_per_split = 1;
                while (tiles_per_split * resident_ctas < tiles * active * parameters.kv_num_heads) {
                  tiles_per_split *= 2;
                }
                const int splits = static_cast<int>(std::max<int64_t>(
                    1, std::min<int64_t>((tiles + tiles_per_split - 1) / tiles_per_split, ws_splits)));
                plan.splits[active] = splits;
                if (active >= first_active) {
                  grid_splits = std::max(grid_splits, (active * splits + total_rows - 1) / total_rows);
                }
              }
              split_count = plan.splits[total_rows];
            } else {
              int64_t tiles_per_split = 1;
              while (tiles_per_split * resident_ctas < tiles * total_rows * parameters.kv_num_heads) {
                tiles_per_split *= 2;
              }
              split_count = static_cast<int>(std::max<int64_t>(
                  1, std::min<int64_t>((tiles + tiles_per_split - 1) / tiles_per_split, ws_splits)));
              grid_splits = split_count;
            }
            const int64_t partial_blocks = query_blocks * (plan.enabled ? grid_splits : split_count);
            float* partial_output = data.attention_workspace;
            float* partial_max = partial_output + partial_blocks * parameters.head_size;
            float* partial_sum = partial_max + partial_blocks;

            const dim3 grid(static_cast<unsigned int>(total_rows),
                            static_cast<unsigned int>(parameters.kv_num_heads),
                            static_cast<unsigned int>(plan.enabled ? grid_splits : split_count));
            tc_kernel<<<grid, dsa_dynamic_kv::kDynThreads, kSmem, stream>>>(
                query_for_attn, reinterpret_cast<const uint8_t*>(data.present_key),
                reinterpret_cast<const uint8_t*>(data.present_value), data.key_side,
                reinterpret_cast<const uint8_t*>(data.value_side), data.selected_indices, data.selected_counts,
                data.seqlens_k, data.output, partial_max, partial_sum, partial_output, split_count,
                parameters.sequence_length, parameters.num_heads, parameters.kv_num_heads,
                parameters.cache_capacity, parameters.max_selected, parameters.scale, query_for_attn_fp16,
                data.active_rows, plan, data.output_gate);
            CUDA_RETURN_IF_ERROR(cudaGetLastError());

            MergeGroupedDecodeDynamicSparseAttentionKernel<T, true, true>
                <<<static_cast<int>(query_blocks), threads, 0, stream>>>(
                    partial_max, partial_sum, partial_output, data.output,
                    static_cast<int>(query_blocks), split_count, parameters.head_size,
                    data.active_rows, plan, parameters.num_heads, data.output_gate);
            return CUDA_CALL(cudaGetLastError());
          } else {
            constexpr size_t kSmem = dsa_dynamic_kv::DynamicKvTcSharedBytes<kM, false>();
            CUDA_RETURN_IF_ERROR(cudaFuncSetAttribute(
                tc_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kSmem)));
            const dim3 grid(static_cast<unsigned int>(total_rows),
                            static_cast<unsigned int>(parameters.kv_num_heads));
            tc_kernel<<<grid, dsa_dynamic_kv::kDynThreads, kSmem, stream>>>(
                query_for_attn, reinterpret_cast<const uint8_t*>(data.present_key),
                reinterpret_cast<const uint8_t*>(data.present_value), data.key_side,
                reinterpret_cast<const uint8_t*>(data.value_side), data.selected_indices, data.selected_counts,
                data.seqlens_k, data.output, nullptr, nullptr, nullptr, 1,
                parameters.sequence_length, parameters.num_heads, parameters.kv_num_heads,
                parameters.cache_capacity, parameters.max_selected, parameters.scale, query_for_attn_fp16,
                data.active_rows, dsa_prefill::DecodeSplitPlan{}, data.output_gate);
            return CUDA_CALL(cudaGetLastError());
          }
        };
        if (data.dynamic_kv_mode == DsaDynamicKvMode::kK8V4 ||
            data.dynamic_kv_mode == DsaDynamicKvMode::kNvfp4G16) {
          auto status = data.dynamic_kv_mode == DsaDynamicKvMode::kK8V4
                            ? try_launch_tc(std::integral_constant<DsaDynamicKvMode, DsaDynamicKvMode::kK8V4>{})
                            : try_launch_tc(std::integral_constant<DsaDynamicKvMode, DsaDynamicKvMode::kNvfp4G16>{});
          if (status.has_value()) return std::move(*status);
        } else {
          const DsaCptcDenseCache dense = *data.cptc_dense_cache;
          const bool use_split_k =
              parameters.sequence_length <= 8 && data.attention_workspace != nullptr &&
              IsAligned(data.attention_workspace, 16);
          auto try_launch_cptc_tc = [&](auto kbits_tag, auto vbits_tag) -> std::optional<Status> {
            constexpr int kKBits = decltype(kbits_tag)::value;
            constexpr int kVBits = decltype(vbits_tag)::value;
            const auto tc_kernel = use_split_k
                                       ? dsa_cptc::DynamicSparseAttentionCptcTcKernel<true, kKBits, kVBits>
                                       : dsa_cptc::DynamicSparseAttentionCptcTcKernel<false, kKBits, kVBits>;
            cudaFuncAttributes attributes{};
            CUDA_RETURN_IF_ERROR(cudaFuncGetAttributes(&attributes, tc_kernel));
            if (attributes.ptxVersion < 80) return std::nullopt;

            if (use_split_k) {
              constexpr size_t kSmem = dsa_cptc::CptcTcSharedBytes<true, kKBits, kVBits>();
              CUDA_RETURN_IF_ERROR(cudaFuncSetAttribute(
                  tc_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kSmem)));
              int blocks_per_sm = 0;
              CUDA_RETURN_IF_ERROR(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                  &blocks_per_sm, tc_kernel, dsa_cptc::kCptcThreads, kSmem));
              const int resident_ctas = std::max(1, device_prop.multiProcessorCount * std::max(blocks_per_sm, 1));
              const int64_t tiles =
                  (static_cast<int64_t>(parameters.max_selected) + dsa_cptc::kCptcDecodeCandTile - 1) /
                  dsa_cptc::kCptcDecodeCandTile;
              const int64_t full_tiles =
                  std::max<int64_t>(1, static_cast<int64_t>(parameters.max_selected) / dsa_cptc::kCptcDecodeCandTile);
              const int64_t wave_tiles =
                  (parameters.max_selected % dsa_cptc::kCptcDecodeCandTile) <= (dsa_cptc::kCptcDecodeCandTile / 4)
                      ? full_tiles
                      : tiles;
              const int64_t ws_splits = std::max<int64_t>(1, std::min<int64_t>(tiles, dsa_prefill::kMaxPlanSplits));

              dsa_prefill::DecodeSplitPlan plan;
              int grid_splits = 1;
              int split_count = static_cast<int>(ws_splits);
              if (total_rows <= dsa_prefill::kMaxPlanRows) {
                const int first_active = data.active_rows != nullptr ? 1 : total_rows;
                plan.enabled = 1;
                for (int active = 1; active <= total_rows; ++active) {
                  int64_t tiles_per_split = 1;
                  while (tiles_per_split * resident_ctas < wave_tiles * active * parameters.kv_num_heads) {
                    tiles_per_split *= 2;
                  }
                  const int splits = static_cast<int>(std::max<int64_t>(
                      1, std::min<int64_t>((tiles + tiles_per_split - 1) / tiles_per_split, ws_splits)));
                  plan.splits[active] = splits;
                  if (active >= first_active) {
                    grid_splits = std::max(grid_splits, (active * splits + total_rows - 1) / total_rows);
                  }
                }
                split_count = plan.splits[total_rows];
              } else {
                int64_t tiles_per_split = 1;
                while (tiles_per_split * resident_ctas < wave_tiles * total_rows * parameters.kv_num_heads) {
                  tiles_per_split *= 2;
                }
                split_count = static_cast<int>(std::max<int64_t>(
                    1, std::min<int64_t>((tiles + tiles_per_split - 1) / tiles_per_split, ws_splits)));
                grid_splits = split_count;
              }
              const int64_t partial_blocks = query_blocks * (plan.enabled ? grid_splits : split_count);
              float* partial_output = data.attention_workspace;
              float* partial_max = partial_output + partial_blocks * parameters.head_size;
              float* partial_sum = partial_max + partial_blocks;

              const dim3 grid(static_cast<unsigned int>(total_rows),
                              static_cast<unsigned int>(parameters.kv_num_heads),
                              static_cast<unsigned int>(plan.enabled ? grid_splits : split_count));
              tc_kernel<<<grid, dsa_cptc::kCptcThreads, kSmem, stream>>>(
                  query_for_attn, reinterpret_cast<const uint8_t*>(data.present_key),
                  reinterpret_cast<const uint8_t*>(data.present_value),
                  reinterpret_cast<const uint8_t*>(data.key_side),
                  reinterpret_cast<const uint8_t*>(data.value_side), dense, nullptr, nullptr,
                  data.selected_indices, data.selected_counts, data.seqlens_k, data.output,
                  partial_max, partial_sum, partial_output, split_count,
                  parameters.sequence_length, parameters.num_heads, parameters.kv_num_heads,
                  parameters.cache_capacity, parameters.max_selected, parameters.scale, query_for_attn_fp16,
                  data.active_rows, plan, data.output_gate);
              CUDA_RETURN_IF_ERROR(cudaGetLastError());

              MergeGroupedDecodeDynamicSparseAttentionKernel<T, true, true, true>
                  <<<static_cast<int>(query_blocks), threads, 0, stream>>>(
                      partial_max, partial_sum, partial_output, data.output,
                      static_cast<int>(query_blocks), split_count, parameters.head_size,
                      data.active_rows, plan, parameters.num_heads, data.output_gate);
              return CUDA_CALL(cudaGetLastError());
            } else {
              constexpr size_t kSmem = dsa_cptc::CptcTcSharedBytes<false, kKBits, kVBits>();
              CUDA_RETURN_IF_ERROR(cudaFuncSetAttribute(
                  tc_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kSmem)));
              const dim3 grid(static_cast<unsigned int>(total_rows),
                              static_cast<unsigned int>(parameters.kv_num_heads));
              tc_kernel<<<grid, dsa_cptc::kCptcThreads, kSmem, stream>>>(
                  query_for_attn, reinterpret_cast<const uint8_t*>(data.present_key),
                  reinterpret_cast<const uint8_t*>(data.present_value),
                  reinterpret_cast<const uint8_t*>(data.key_side),
                  reinterpret_cast<const uint8_t*>(data.value_side), dense, chunk_rot_k, chunk_rot_v,
                  data.selected_indices, data.selected_counts, data.seqlens_k, data.output,
                  nullptr, nullptr, nullptr, 1,
                  parameters.sequence_length, parameters.num_heads, parameters.kv_num_heads,
                  parameters.cache_capacity, parameters.max_selected, parameters.scale, query_for_attn_fp16,
                  data.active_rows, dsa_prefill::DecodeSplitPlan{}, data.output_gate);
              CUDA_RETURN_IF_ERROR(cudaGetLastError());
              return cptc_prefill ? prepare_or_append_cptc(false) : Status::OK();
            }
          };
          auto status = data.dynamic_kv_mode == DsaDynamicKvMode::kK2V2Cptc
                            ? try_launch_cptc_tc(std::integral_constant<int, 2>{}, std::integral_constant<int, 2>{})
                        : data.dynamic_kv_mode == DsaDynamicKvMode::kK4V2Cptc
                            ? try_launch_cptc_tc(std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{})
                            : try_launch_cptc_tc(std::integral_constant<int, 4>{}, std::integral_constant<int, 4>{});
          if (status.has_value()) return std::move(*status);
        }
      }
    }

    // Reference FP32 fallback when the tensor-core path is ineligible or was compiled below SM80.
    constexpr int kRefWarps = 4;
    const int ref_blocks = static_cast<int>((query_blocks + kRefWarps - 1) / kRefWarps);
    auto launch_ref = [&](auto mode_tag, auto hd_tag) {
      constexpr DsaDynamicKvMode kM = decltype(mode_tag)::value;
      constexpr int kHD = decltype(hd_tag)::value;
      dsa_dynamic_kv::DsaDynamicKvReferenceKernel<T, kM, kHD><<<ref_blocks, kRefWarps * 32, 0, stream>>>(
          query_for_attn, reinterpret_cast<const uint8_t*>(data.present_key),
          reinterpret_cast<const uint8_t*>(data.present_value), data.key_side,
          reinterpret_cast<const uint8_t*>(data.value_side), data.selected_indices, data.selected_counts,
          data.seqlens_k, data.head_sink, data.output_gate, data.output,
          total_rows, parameters.sequence_length, parameters.num_heads, parameters.kv_num_heads,
          parameters.cache_capacity, parameters.max_selected, parameters.scale, query_for_attn_fp16,
          parameters.use_smooth_softmax, data.active_rows);
    };
    auto dispatch_ref_hd = [&](auto mode_tag) -> Status {
      switch (parameters.head_size) {
        case 32:
          launch_ref(mode_tag, std::integral_constant<int, 32>{});
          break;
        case 64:
          launch_ref(mode_tag, std::integral_constant<int, 64>{});
          break;
        case 128:
          launch_ref(mode_tag, std::integral_constant<int, 128>{});
          break;
        case 256:
          launch_ref(mode_tag, std::integral_constant<int, 256>{});
          break;
        default:
          return ORT_MAKE_STATUS(ONNXRUNTIME, NOT_IMPLEMENTED,
                                 "DynamicSparseAttention dynamic KV requires head_size in {32, 64, 128, 256}.");
      }
      return CUDA_CALL(cudaGetLastError());
    };
    if (data.dynamic_kv_mode == DsaDynamicKvMode::kK8V4) {
      return dispatch_ref_hd(std::integral_constant<DsaDynamicKvMode, DsaDynamicKvMode::kK8V4>{});
    } else if (data.dynamic_kv_mode == DsaDynamicKvMode::kNvfp4G16) {
      return dispatch_ref_hd(std::integral_constant<DsaDynamicKvMode, DsaDynamicKvMode::kNvfp4G16>{});
    } else {
      const DsaCptcDenseCache dense = *data.cptc_dense_cache;
      const auto cptc_mode = data.dynamic_kv_mode;
      auto launch_cptc_ref = [&](auto hd_tag) {
        auto run_ref_bits = [&](auto kb_tag, auto vb_tag) {
          constexpr int kHD = decltype(hd_tag)::value;
          constexpr int kKB = decltype(kb_tag)::value;
          constexpr int kVB = decltype(vb_tag)::value;
          dsa_cptc::DsaCptcReferenceKernel<T, kHD, kKB, kVB><<<ref_blocks, kRefWarps * 32, 0, stream>>>(
              query_for_attn, reinterpret_cast<const uint8_t*>(data.present_key),
              reinterpret_cast<const uint8_t*>(data.present_value),
              reinterpret_cast<const uint8_t*>(data.key_side),
              reinterpret_cast<const uint8_t*>(data.value_side), dense, chunk_rot_k, chunk_rot_v,
              data.selected_indices, data.selected_counts, data.seqlens_k,
              data.head_sink, data.output_gate, data.output,
              total_rows, parameters.sequence_length, parameters.num_heads, parameters.kv_num_heads,
              parameters.cache_capacity, parameters.max_selected, parameters.scale, query_for_attn_fp16,
              parameters.use_smooth_softmax, data.active_rows);
        };
        if (cptc_mode == DsaDynamicKvMode::kK2V2Cptc) {
          run_ref_bits(std::integral_constant<int, 2>{}, std::integral_constant<int, 2>{});
        } else if (cptc_mode == DsaDynamicKvMode::kK4V2Cptc) {
          run_ref_bits(std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{});
        } else {
          run_ref_bits(std::integral_constant<int, 4>{}, std::integral_constant<int, 4>{});
        }
      };
      switch (parameters.head_size) {
        case 32:
          launch_cptc_ref(std::integral_constant<int, 32>{});
          break;
        case 64:
          launch_cptc_ref(std::integral_constant<int, 64>{});
          break;
        case 128:
          launch_cptc_ref(std::integral_constant<int, 128>{});
          break;
        case 256:
          launch_cptc_ref(std::integral_constant<int, 256>{});
          break;
        default:
          return ORT_MAKE_STATUS(ONNXRUNTIME, NOT_IMPLEMENTED,
                                 "DynamicSparseAttention k4v4_cptc requires head_size in {32, 64, 128, 256}.");
      }
      CUDA_RETURN_IF_ERROR(cudaGetLastError());
      return cptc_prefill ? prepare_or_append_cptc(false) : Status::OK();
    }
  }

  const int64_t cache_elements =
      static_cast<int64_t>(parameters.batch_size) * parameters.kv_num_heads *
      parameters.cache_capacity * parameters.head_size;
  const size_t elem_bytes =
      data.quantized_cache ? size_t{1} : (data.fp16_cache ? sizeof(half) : sizeof(T));
  const size_t cache_bytes = SafeInt<size_t>(cache_elements) * elem_bytes;
  ORT_RETURN_IF_NOT(
      data.past_key == nullptr ||
          parameters.past_cache_capacity == parameters.cache_capacity,
      "DynamicSparseAttention: past and present cache capacities must match.");
  if (initialize_key_cache) {
    if (data.past_key == nullptr) {
      CUDA_RETURN_IF_ERROR(cudaMemsetAsync(data.present_key, 0, cache_bytes, stream));
    } else {
      CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(
          data.present_key, data.past_key, cache_bytes, cudaMemcpyDeviceToDevice, stream));
    }
  }
  if (initialize_value_cache) {
    if (data.past_value == nullptr) {
      CUDA_RETURN_IF_ERROR(cudaMemsetAsync(data.present_value, 0, cache_bytes, stream));
    } else {
      CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(
          data.present_value, data.past_value, cache_bytes, cudaMemcpyDeviceToDevice, stream));
    }
  }

  const int64_t query_blocks =
      static_cast<int64_t>(parameters.batch_size) * parameters.sequence_length * parameters.num_heads;
  const int64_t kv_blocks =
      static_cast<int64_t>(parameters.batch_size) * parameters.sequence_length * parameters.kv_num_heads;
  ORT_RETURN_IF_ERROR(CheckBlockCount(query_blocks, "query preparation"));
  ORT_RETURN_IF_ERROR(CheckBlockCount(kv_blocks, "KV append"));
  const size_t prepare_shared_bytes = static_cast<size_t>(threads) * sizeof(float);
  const int packed_stride =
      parameters.query_hidden_size + 2 * parameters.kv_hidden_size;

  const bool local_plus_selected =
      parameters.attention_mode == DynamicSparseAttentionMode::kLocalPlusSelected;
  const bool use_hot_decode = (data.hot_cache != nullptr && data.use_hot_cache_decode);
  const bool use_prefill_stage = (data.prefill_stage != nullptr && !use_hot_decode);
  const int row_bytes = static_cast<int>(parameters.head_size * elem_bytes);

  T* attn_key = data.present_key;
  T* attn_value = data.present_value;
  const int32_t* attn_page_table = nullptr;
  int attn_kv_stride = 0;
  const T* attn_fallback_key = nullptr;
  const T* attn_fallback_value = nullptr;

  bool append_is_last = false;  // the last kernel launched so far appends to the cache
  if (use_hot_decode) {
    const DsaKvHotCacheMap& hc = *data.hot_cache;
    DsaKvHotResolveKernel<<<1, kDsaResolveThreads, 0, stream>>>(
        hc, data.selected_indices, data.selected_counts, data.seqlens_k,
        parameters.sequence_length, parameters.cache_capacity, parameters.max_selected,
        local_plus_selected, parameters.local_window_size, data.active_rows);
    CUDA_RETURN_IF_ERROR(cudaGetLastError());

    DsaKvHotCopyKernel<<<64, 64, 0, stream>>>(
        hc, reinterpret_cast<const uint8_t*>(data.present_key),
        reinterpret_cast<const uint8_t*>(data.present_value),
        parameters.kv_num_heads, parameters.cache_capacity, row_bytes, /*skip_pure_new=*/true);
    CUDA_RETURN_IF_ERROR(cudaGetLastError());

    AppendKvKernel<<<static_cast<int>(kv_blocks), threads, prepare_shared_bytes, stream>>>(
        data.query, data.key, data.value, data.present_key, data.present_value,
        data.seqlens_k, data.position_ids, data.cos_cache, data.sin_cache,
        data.k_norm_weight, static_cast<int>(kv_blocks), parameters.sequence_length,
        parameters.kv_num_heads, parameters.head_size, parameters.query_hidden_size,
        parameters.kv_hidden_size, packed_stride, parameters.cache_capacity,
        parameters.rotary_dim, parameters.rotary_max_position, parameters.rotary_offset,
        parameters.rotary_interleaved, parameters.is_packed_qkv,
        parameters.qk_norm_epsilon, data.quantized_cache, data.fp16_cache,
        data.query_fp16, data.key_fp16, data.value_fp16, data.key_scale, data.value_scale,
        data.active_rows,
        reinterpret_cast<T*>(hc.hot_key), reinterpret_cast<T*>(hc.hot_value),
        hc.page_table, hc.hot_capacity, data.rotary_fp32, data.norm_fp32);
    CUDA_RETURN_IF_ERROR(cudaGetLastError());

    attn_key = reinterpret_cast<T*>(hc.hot_key);
    attn_value = reinterpret_cast<T*>(hc.hot_value);
    attn_page_table = hc.page_table;
    attn_kv_stride = hc.hot_capacity;
    attn_fallback_key = data.present_key;
    attn_fallback_value = data.present_value;
  } else if (use_prefill_stage) {
    const DsaKvPrefillStage& st = *data.prefill_stage;
    const int bitmap_words = (st.n_blocks + 31) >> 5;
    DsaPrefillClearStageMetaKernel<<<max(1, (bitmap_words + 255) / 256), 256, 0, stream>>>(
        st.block_bitmap, bitmap_words, st.stage_list);
    CUDA_RETURN_IF_ERROR(cudaGetLastError());

    DsaPrefillMarkBlocksKernel<<<min(512, max(1, parameters.sequence_length)), 256, 0, stream>>>(
        data.selected_indices, data.selected_counts, data.seqlens_k, st.block_bitmap,
        parameters.sequence_length, parameters.cache_capacity, parameters.max_selected,
        local_plus_selected, parameters.local_window_size);
    CUDA_RETURN_IF_ERROR(cudaGetLastError());

    DsaPrefillCompactBlocksKernel<<<1, kDsaResolveThreads, 0, stream>>>(
        st.block_bitmap, data.seqlens_k, st.stage_list,
        data.hot_cache != nullptr ? data.hot_cache->ctl : nullptr,
        parameters.sequence_length, parameters.cache_capacity);
    CUDA_RETURN_IF_ERROR(cudaGetLastError());

    DsaPrefillStageCopyInKernel<<<128, 128, 0, stream>>>(
        st.stage_list, reinterpret_cast<const uint8_t*>(data.present_key),
        reinterpret_cast<const uint8_t*>(data.present_value),
        reinterpret_cast<uint8_t*>(st.stage_key), reinterpret_cast<uint8_t*>(st.stage_value),
        parameters.kv_num_heads, parameters.cache_capacity, row_bytes);
    CUDA_RETURN_IF_ERROR(cudaGetLastError());

    T* stage_key_t = reinterpret_cast<T*>(st.stage_key);
    T* stage_val_t = reinterpret_cast<T*>(st.stage_value);
    AppendKvKernel<T><<<static_cast<int>(kv_blocks), threads, prepare_shared_bytes, stream>>>(
        data.query, data.key, data.value, stage_key_t, stage_val_t,
        data.seqlens_k, data.position_ids, data.cos_cache, data.sin_cache,
        data.k_norm_weight, static_cast<int>(kv_blocks), parameters.sequence_length,
        parameters.kv_num_heads, parameters.head_size, parameters.query_hidden_size,
        parameters.kv_hidden_size, packed_stride, parameters.cache_capacity,
        parameters.rotary_dim, parameters.rotary_max_position, parameters.rotary_offset,
        parameters.rotary_interleaved, parameters.is_packed_qkv,
        parameters.qk_norm_epsilon, data.quantized_cache, data.fp16_cache,
        data.query_fp16, data.key_fp16, data.value_fp16, data.key_scale, data.value_scale,
        nullptr, nullptr, nullptr, nullptr, 0, data.rotary_fp32, data.norm_fp32);
    CUDA_RETURN_IF_ERROR(cudaGetLastError());

    DsaPrefillStageCopyOutKernel<<<64, 256, 0, stream>>>(
        data.seqlens_k, reinterpret_cast<const uint8_t*>(st.stage_key),
        reinterpret_cast<const uint8_t*>(st.stage_value),
        reinterpret_cast<uint8_t*>(data.present_key), reinterpret_cast<uint8_t*>(data.present_value),
        parameters.sequence_length, parameters.kv_num_heads, parameters.cache_capacity, row_bytes);
    CUDA_RETURN_IF_ERROR(cudaGetLastError());

    attn_key = stage_key_t;
    attn_value = stage_val_t;
  } else {
    AppendKvKernel<T><<<static_cast<int>(kv_blocks), threads, prepare_shared_bytes, stream>>>(
        data.query, data.key, data.value, data.present_key, data.present_value,
        data.seqlens_k, data.position_ids, data.cos_cache, data.sin_cache,
        data.k_norm_weight, static_cast<int>(kv_blocks), parameters.sequence_length,
        parameters.kv_num_heads, parameters.head_size, parameters.query_hidden_size,
        parameters.kv_hidden_size, packed_stride, parameters.cache_capacity,
        parameters.rotary_dim, parameters.rotary_max_position, parameters.rotary_offset,
        parameters.rotary_interleaved, parameters.is_packed_qkv,
        parameters.qk_norm_epsilon, data.quantized_cache, data.fp16_cache,
        data.query_fp16, data.key_fp16, data.value_fp16, data.key_scale, data.value_scale,
        data.active_rows, nullptr, nullptr, nullptr, 0, data.rotary_fp32, data.norm_fp32, data.row_offsets);
    CUDA_RETURN_IF_ERROR(cudaGetLastError());
    onnxruntime::cuda::StreamLaunchOrder::NoteBarrier(stream);  // a plain launch
    append_is_last = true;
  }

  ORT_RETURN_IF_ERROR(CheckBlockCount(query_blocks, "attention"));
  const int64_t candidate_capacity_64 =
      static_cast<int64_t>(parameters.max_selected) +
      (local_plus_selected ? std::min(parameters.local_window_size, parameters.cache_capacity) : 0);
  ORT_RETURN_IF_NOT(candidate_capacity_64 <= std::numeric_limits<int>::max(),
                    "DynamicSparseAttention: candidate count exceeds CUDA kernel limits.");
  const int candidate_capacity = static_cast<int>(candidate_capacity_64);
  const int fused_threads = threads < 128 && max_threads_per_block >= 128 ? 128 : threads;
  const size_t fused_shared_bytes =
      (static_cast<size_t>(candidate_capacity) + static_cast<size_t>(fused_threads)) * sizeof(float) +
      static_cast<size_t>(parameters.head_size) * sizeof(T);
  const int grouped_decode_heads_per_block = GetGroupedDecodeHeadsPerBlock(parameters);
  const int grouped_decode_threads = 32 * grouped_decode_heads_per_block;
  constexpr int kGroupedPrefillThreads = 32 * kGroupedPrefillQueryHeadsPerBlock;
  const bool grouped_decode_threads_supported = grouped_decode_threads <= max_threads_per_block;
  const bool grouped_prefill_threads_supported = kGroupedPrefillThreads <= max_threads_per_block;
  const bool use_grouped_decode =
      grouped_decode_threads_supported &&
      UseGroupedDecodeAttention(parameters, sizeof(T), max_shared_memory_per_block, data.quantized_cache, data.fp16_cache);
  bool use_prefill_kernel = false;
  bool use_fp16_tc_prefill_fast = false;
  bool use_fp16_tc_prefill_tile32 = false;
  bool use_int8_tc_prefill = false;
  bool use_int8_tc_prefill_two_buffer = false;
  if constexpr (std::is_same_v<T, __nv_bfloat16>) {
    if (!use_grouped_decode) {
      const bool enabled = data.prefill_kernel;
      // max_shared_memory_per_block is the default 48 KB limit; the kernel opts in to more and requires SM80+.
      const int cc_major = device_prop.major;
      const int optin_shared = static_cast<int>(device_prop.sharedMemPerBlockOptin);
      const int sm_shared = static_cast<int>(device_prop.sharedMemPerMultiprocessor);
      constexpr int kMaxGridDimYZ = 65535;
      // The kernel issues 16-byte (INT8: 8-byte) cp.async copies from the caches, float4 loads of the INT8
      // scales and bfloat162 stores to the output. Tensors bound through IOBinding can start at any element
      // offset, so misaligned buffers use the generic kernels instead of faulting.
      const size_t cache_alignment = data.quantized_cache ? 8 : 16;
      const bool buffers_aligned =
          IsAligned(attn_key, cache_alignment) && IsAligned(attn_value, cache_alignment) &&
          IsAligned(data.output, 4) && (data.output_gate == nullptr || IsAligned(data.output_gate, 4)) &&
          (!data.quantized_cache || (IsAligned(data.key_scale, 16) && IsAligned(data.value_scale, 16)));
      const int tile32_prefill_env =
          ParseEnvironmentVariableWithDefault<int>("ORT_DSA_PREFILL_FP16_TC_TILE32", -1);
      use_fp16_tc_prefill_tile32 =
          tile32_prefill_env > 0 ||
          (tile32_prefill_env < 0 &&
           static_cast<size_t>(sm_shared) < 2 * dsa_prefill::kFp16TcTile64PrefillSharedBytes &&
           static_cast<size_t>(sm_shared) >= 2 * dsa_prefill::kFp16TcTile32PrefillSharedBytes);
      const size_t fp16_tc_prefill_shared = use_fp16_tc_prefill_tile32
                                                ? dsa_prefill::kFp16TcTile32PrefillSharedBytes
                                                : dsa_prefill::kFp16TcTile64PrefillSharedBytes;
      use_fp16_tc_prefill_fast =
          data.fp16_cache && static_cast<size_t>(optin_shared) >= fp16_tc_prefill_shared;
      const size_t req_prefill_shared =
          use_fp16_tc_prefill_fast ? fp16_tc_prefill_shared : dsa_prefill::kSharedBytes;
      use_prefill_kernel =
          enabled && buffers_aligned && cc_major >= 8 && parameters.sequence_length >= 8 &&
          parameters.head_size == dsa_prefill::kHeadDim && !local_plus_selected &&
          parameters.selected_kv_source == DynamicSparseAttentionKvSource::kMain &&
          !parameters.use_smooth_softmax && parameters.max_selected > 0 &&
          parameters.kv_num_heads > 0 && parameters.kv_num_heads <= kMaxGridDimYZ &&
          parameters.num_heads % parameters.kv_num_heads == 0 &&
          parameters.num_heads / parameters.kv_num_heads <= dsa_prefill::kMaxGroup &&
          static_cast<size_t>(optin_shared) >= req_prefill_shared;
      if (use_prefill_kernel) {
        cudaFuncAttributes attributes{};
        if (use_fp16_tc_prefill_fast) {
          const auto fp16_kernel = use_fp16_tc_prefill_tile32
                                       ? dsa_prefill::DynamicSparseAttentionFp16TcKernel<false, 32>
                                       : dsa_prefill::DynamicSparseAttentionFp16TcKernel<false, 64>;
          CUDA_RETURN_IF_ERROR(cudaFuncGetAttributes(&attributes, fp16_kernel));
        } else {
          const auto kernel = data.quantized_cache
                                  ? dsa_prefill::DynamicSparseAttentionPrefillKernel<true, false>
                                  : (data.fp16_cache
                                         ? dsa_prefill::DynamicSparseAttentionPrefillKernel<false, true>
                                         : dsa_prefill::DynamicSparseAttentionPrefillKernel<false, false>);
          CUDA_RETURN_IF_ERROR(cudaFuncGetAttributes(&attributes, kernel));
        }
        use_prefill_kernel = attributes.ptxVersion >= 80;
      }
      // The tensor-core INT8 variant converts the cached rows in registers; it needs 16-byte cache rows and 8-byte
      // output vectors, and a softmax scale of at most kInt8TcMaxScale so that it does not amplify its fp16 rounding
      // of Q * key_scale (the BF16-dequantizing kernel above is the fallback). The op validates the scale as finite and
      // non-negative.
      use_int8_tc_prefill_two_buffer =
          static_cast<size_t>(sm_shared) < 2 * dsa_prefill::kInt8SharedBytes &&
          static_cast<size_t>(sm_shared) >= 2 * dsa_prefill::kInt8TwoBufferSharedBytes;
      const size_t req_int8_prefill_shared =
          use_int8_tc_prefill_two_buffer ? dsa_prefill::kInt8TwoBufferSharedBytes : dsa_prefill::kInt8SharedBytes;
      const bool fallback_aligned_16 =
          attn_page_table == nullptr || (IsAligned(attn_fallback_key, 16) && IsAligned(attn_fallback_value, 16));
      use_int8_tc_prefill =
          use_prefill_kernel && data.quantized_cache &&
          data.prefill_int8_tc && parameters.scale <= dsa_prefill::kInt8TcMaxScale &&
          IsAligned(attn_key, 16) && IsAligned(attn_value, 16) && fallback_aligned_16 &&
          IsAligned(data.output, 8) && (data.output_gate == nullptr || IsAligned(data.output_gate, 8)) &&
          static_cast<size_t>(optin_shared) >= req_int8_prefill_shared;
      if (use_int8_tc_prefill) {
        cudaFuncAttributes attributes{};
        const auto tc_kernel = use_int8_tc_prefill_two_buffer
                                   ? dsa_prefill::DynamicSparseAttentionInt8TcKernel<false, true>
                                   : dsa_prefill::DynamicSparseAttentionInt8TcKernel<false, false>;
        CUDA_RETURN_IF_ERROR(cudaFuncGetAttributes(&attributes, tc_kernel));
        use_int8_tc_prefill = attributes.ptxVersion >= 80;
      }
    }
  }

  // When Int8Tc prefill runs with aligned Q/norm/rotary inputs and standard power-of-2 partial RoPE, fuse Q RMSNorm
  // and RoPE directly into the Int8Tc query-staging pass so PrepareQueryKernel and its DRAM round-trip are skipped.
  const bool inline_q_rotary_ok =
      parameters.rotary_dim == 0 ||
      (parameters.rotary_offset == 0 && !parameters.rotary_interleaved &&
       (parameters.rotary_dim == 64 || parameters.rotary_dim == 128 || parameters.rotary_dim == 256) &&
       IsAligned(data.cos_cache, 16) && IsAligned(data.sin_cache, 16));
  const bool inline_q_norm_ok = data.q_norm_weight == nullptr || IsAligned(data.q_norm_weight, 16);
  const bool use_inline_q_prep =
      use_int8_tc_prefill && !parameters.is_packed_qkv &&
      (data.q_norm_weight != nullptr || parameters.rotary_dim > 0) &&
      IsAligned(data.query, 16) && inline_q_rotary_ok && inline_q_norm_ok;
  dsa_prefill::InlineQPrepParams inline_q_prep{};
  if (use_inline_q_prep) {
    inline_q_prep.q_norm_weight = data.q_norm_weight;
    inline_q_prep.cos_cache = data.cos_cache;
    inline_q_prep.sin_cache = data.sin_cache;
    inline_q_prep.position_ids = data.position_ids;
    inline_q_prep.rotary_dim = parameters.rotary_dim;
    inline_q_prep.rotary_max_position = parameters.rotary_max_position;
    inline_q_prep.qk_norm_epsilon = parameters.qk_norm_epsilon;
    inline_q_prep.norm_fp32 = data.norm_fp32;
    inline_q_prep.rotary_fp32 = data.rotary_fp32;
  }

  // Keep full 10-bit FP16 mantissa when PrepareQueryKernel runs for quantized-cache BF16 attention (matching
  // RMSNormRotary(output_fp16=1)) whenever the selected attention kernel supports FP16 queries.
  const bool query_for_attn_fp16 =
      use_inline_q_prep
          ? data.query_fp16
          : (data.fp16_cache ||
             (data.quantized_cache &&
              (data.query_fp16 ||
               (std::is_same_v<T, __nv_bfloat16> && (!use_prefill_kernel || use_int8_tc_prefill) &&
                (data.q_norm_weight != nullptr || parameters.rotary_dim > 0)))));
  const bool need_prepare_query =
      !use_inline_q_prep &&
      (parameters.is_packed_qkv || data.q_norm_weight != nullptr || parameters.rotary_dim > 0 ||
       (query_for_attn_fp16 != data.query_fp16) || !IsAligned(data.query, 16));
  const T* query_for_attn = need_prepare_query ? data.prepared_query : data.query;
  if (need_prepare_query) {
    const auto prepare = [&](auto launch) {
      return launch(data.query, data.prepared_query, data.seqlens_k, data.position_ids,
                    data.cos_cache, data.sin_cache, data.q_norm_weight,
                    static_cast<int>(query_blocks), parameters.sequence_length, parameters.num_heads,
                    parameters.head_size,
                    parameters.is_packed_qkv ? packed_stride : parameters.query_hidden_size,
                    parameters.rotary_dim, parameters.rotary_max_position, parameters.rotary_offset,
                    parameters.rotary_interleaved, parameters.qk_norm_epsilon,
                    query_for_attn_fp16, data.query_fp16, data.rotary_fp32, data.norm_fp32, data.active_rows, data.row_offsets);
    };
    CUDA_RETURN_IF_ERROR(prepare([&](auto... args) -> cudaError_t {
      if (append_is_last) {
        // Everything in front of the append has finished when it starts, and the two kernels are independent.
        static onnxruntime::cuda::CudaPerDeviceFlag prepare_sm90_image;
        return onnxruntime::cuda::LaunchKernelPdl(prepare_sm90_image, PrepareQueryKernel<T>,
                                                  dim3(static_cast<unsigned>(query_blocks)), dim3(threads),
                                                  prepare_shared_bytes, stream, args...);
      }
      PrepareQueryKernel<T><<<static_cast<int>(query_blocks), threads, prepare_shared_bytes, stream>>>(args...);
      return cudaGetLastError();
    }));
  }
  if constexpr (std::is_same_v<T, __nv_bfloat16>) {
    if (!use_grouped_decode) {
      const bool fallback_aligned_16 =
          attn_page_table == nullptr || (IsAligned(attn_fallback_key, 16) && IsAligned(attn_fallback_value, 16));
      if (use_fp16_tc_prefill_fast && !IsAligned(query_for_attn, 16)) {
        use_fp16_tc_prefill_fast = false;
      }
      // The BF16-dequantizing prefill kernel cannot preserve FP16 query precision, and DynamicSparseAttentionPrefillKernel
      // does not implement page-table translation for compact hot-cache buffers.
      if (data.quantized_cache && query_for_attn_fp16 && !use_int8_tc_prefill) {
        use_prefill_kernel = false;
      }
      if (attn_page_table != nullptr &&
          !(use_int8_tc_prefill || (data.fp16_cache && use_fp16_tc_prefill_fast && fallback_aligned_16))) {
        use_prefill_kernel = false;
      }
    }
  }
  // Decode (sequence_length <= 8) over the INT8 cache: the same tensor-core pipeline split over the candidate tiles of
  // each (row, KV head); the partials go through the grouped decode merge kernel.
  bool use_int8_tc_decode = false;
  bool use_int8_tc_decode_two_buffer = false;
  int int8_tc_decode_resident_ctas = 0;
  if constexpr (std::is_same_v<T, __nv_bfloat16>) {
    if (use_grouped_decode && data.quantized_cache && data.decode_int8_tc) {
      const int cc_major = device_prop.major;
      const int optin_shared = static_cast<int>(device_prop.sharedMemPerBlockOptin);
      const int sm_shared = static_cast<int>(device_prop.sharedMemPerMultiprocessor);
      constexpr int kMaxGridDimY = 65535;
      use_int8_tc_decode_two_buffer =
          static_cast<size_t>(sm_shared) < 2 * dsa_prefill::kInt8SplitKSharedBytes &&
          static_cast<size_t>(sm_shared) >= 2 * dsa_prefill::kInt8SplitKTwoBufferSharedBytes;
      const size_t req_int8_decode_shared =
          use_int8_tc_decode_two_buffer ? dsa_prefill::kInt8SplitKTwoBufferSharedBytes
                                        : dsa_prefill::kInt8SplitKSharedBytes;
      // The kernel loads 16-byte query / scale vectors, gathers 16-byte cache chunks and stores 16-byte partials;
      // buffers bound through IOBinding can start at any element offset, so misaligned ones use the generic kernel.
      // Like the prefill variant it needs a softmax scale of at most kInt8TcMaxScale, which keeps the fp16 rounding of
      // Q * key_scale from being amplified.
      use_int8_tc_decode =
          cc_major >= 8 && parameters.scale <= dsa_prefill::kInt8TcMaxScale &&
          parameters.head_size == dsa_prefill::kHeadDim && !local_plus_selected &&
          parameters.selected_kv_source == DynamicSparseAttentionKvSource::kMain &&
          !parameters.use_smooth_softmax && parameters.max_selected > 0 && parameters.kv_num_heads <= kMaxGridDimY &&
          parameters.num_heads / parameters.kv_num_heads <= dsa_prefill::kMaxGroup &&
          IsAligned(query_for_attn, 16) && IsAligned(attn_key, 16) && IsAligned(attn_value, 16) &&
          (attn_page_table == nullptr || (IsAligned(attn_fallback_key, 16) && IsAligned(attn_fallback_value, 16))) &&
          IsAligned(data.key_scale, 16) && IsAligned(data.value_scale, 16) &&
          IsAligned(data.attention_workspace, 16) &&
          static_cast<size_t>(optin_shared) >= req_int8_decode_shared;
      if (use_int8_tc_decode) {
        // A build whose PTX is older than compute_80 holds an empty stub for the kernel.
        cudaFuncAttributes attributes{};
        const auto tc_kernel = use_int8_tc_decode_two_buffer
                                   ? dsa_prefill::DynamicSparseAttentionInt8TcKernel<true, true>
                                   : dsa_prefill::DynamicSparseAttentionInt8TcKernel<true, false>;
        CUDA_RETURN_IF_ERROR(cudaFuncGetAttributes(&attributes, tc_kernel));
        use_int8_tc_decode = attributes.ptxVersion >= 80;
      }
      if (use_int8_tc_decode) {
        // The split count targets one wave of resident CTAs: the occupancy query needs the shared-memory opt-in.
        const auto tc_kernel = use_int8_tc_decode_two_buffer
                                   ? dsa_prefill::DynamicSparseAttentionInt8TcKernel<true, true>
                                   : dsa_prefill::DynamicSparseAttentionInt8TcKernel<true, false>;
        CUDA_RETURN_IF_ERROR(cudaFuncSetAttribute(
            tc_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(req_int8_decode_shared)));
        int blocks_per_multiprocessor = 0;
        CUDA_RETURN_IF_ERROR(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &blocks_per_multiprocessor, tc_kernel, dsa_prefill::kThreads,
            req_int8_decode_shared));
        int8_tc_decode_resident_ctas = device_prop.multiProcessorCount * blocks_per_multiprocessor;
      }
    }
  }
  ORT_RETURN_IF(data.row_offsets != nullptr && !use_int8_tc_decode,
                "DynamicSparseAttention: row_offsets need the tensor-core decode kernel over an INT8 cache.");
  bool use_fp16_tc_decode = false;
  bool use_fp16_tc_decode_tile32 = false;
  int fp16_tc_decode_resident_ctas = 0;
  if constexpr (std::is_same_v<T, __nv_bfloat16>) {
    if (use_grouped_decode && data.fp16_cache && data.decode_int8_tc) {
      const int cc_major = device_prop.major;
      const int optin_shared = static_cast<int>(device_prop.sharedMemPerBlockOptin);
      const int sm_shared = static_cast<int>(device_prop.sharedMemPerMultiprocessor);
      constexpr int kMaxGridDimY = 65535;
      use_fp16_tc_decode_tile32 =
          static_cast<size_t>(sm_shared) < 2 * dsa_prefill::kFp16TcTile64SplitKSharedBytes &&
          static_cast<size_t>(sm_shared) >= 2 * dsa_prefill::kFp16TcTile32SplitKSharedBytes;
      const size_t req_fp16_decode_shared =
          use_fp16_tc_decode_tile32 ? dsa_prefill::kFp16TcTile32SplitKSharedBytes
                                    : dsa_prefill::kFp16TcTile64SplitKSharedBytes;
      use_fp16_tc_decode =
          cc_major >= 8 && parameters.head_size == dsa_prefill::kHeadDim && !local_plus_selected &&
          parameters.selected_kv_source == DynamicSparseAttentionKvSource::kMain &&
          !parameters.use_smooth_softmax && parameters.max_selected > 0 && parameters.kv_num_heads <= kMaxGridDimY &&
          parameters.num_heads / parameters.kv_num_heads <= dsa_prefill::kMaxGroup &&
          IsAligned(query_for_attn, 16) && IsAligned(attn_key, 16) && IsAligned(attn_value, 16) &&
          (attn_page_table == nullptr || (IsAligned(attn_fallback_key, 16) && IsAligned(attn_fallback_value, 16))) &&
          IsAligned(data.attention_workspace, 16) &&
          static_cast<size_t>(optin_shared) >= req_fp16_decode_shared;
      if (use_fp16_tc_decode) {
        cudaFuncAttributes attributes{};
        const auto tc_kernel = use_fp16_tc_decode_tile32
                                   ? dsa_prefill::DynamicSparseAttentionFp16TcKernel<true, 32>
                                   : dsa_prefill::DynamicSparseAttentionFp16TcKernel<true, 64>;
        CUDA_RETURN_IF_ERROR(cudaFuncGetAttributes(&attributes, tc_kernel));
        use_fp16_tc_decode = attributes.ptxVersion >= 80;
      }
      if (use_fp16_tc_decode) {
        const auto tc_kernel = use_fp16_tc_decode_tile32
                                   ? dsa_prefill::DynamicSparseAttentionFp16TcKernel<true, 32>
                                   : dsa_prefill::DynamicSparseAttentionFp16TcKernel<true, 64>;
        CUDA_RETURN_IF_ERROR(cudaFuncSetAttribute(
            tc_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(req_fp16_decode_shared)));
        int blocks_per_multiprocessor = 0;
        CUDA_RETURN_IF_ERROR(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &blocks_per_multiprocessor, tc_kernel, dsa_prefill::kThreads, req_fp16_decode_shared));
        fp16_tc_decode_resident_ctas = device_prop.multiProcessorCount * blocks_per_multiprocessor;
      }
    }
  }
  if (use_grouped_decode) {
    const int workspace_splits = GetGroupedDecodeSplitCount(parameters, data.quantized_cache);
    // GetDynamicSparseAttentionWorkspaceSize sizes the FP16-KV decode workspace for this many splits.
    const int fp16_tc_workspace_splits =
        data.fp16_cache ? std::max(workspace_splits, GetFp16TcDecodeWorkspaceSplits(parameters)) : workspace_splits;
    int split_count =
        use_int8_tc_decode
            ? GetInt8TcDecodeSplitCount(parameters, workspace_splits, data.decode_int8_tc_tiles_per_split,
                                        int8_tc_decode_resident_ctas)
            : (use_fp16_tc_decode
                   ? GetInt8TcDecodeSplitCount(parameters, fp16_tc_workspace_splits,
                                               data.decode_int8_tc_tiles_per_split, fp16_tc_decode_resident_ctas,
                                               use_fp16_tc_decode_tile32 ? 32 : 64)
                   : workspace_splits);
    // Split plan of the FP16-KV tensor-core decode kernel (see dsa_prefill::DecodeSplitPlan): the splits per row are
    // chosen like GetInt8TcDecodeSplitCount but for the rows that are active, and the grid holds enough CTAs for the
    // largest of the plans the active-row count can select.
    dsa_prefill::DecodeSplitPlan plan;
    int grid_splits = split_count;
    const int rows = parameters.batch_size * parameters.sequence_length;
    static const bool use_split_plan = ParseEnvironmentVariableWithDefault<int>("ORT_DSA_DECODE_SPLIT_PLAN", 1) != 0;
    if (use_fp16_tc_decode && use_split_plan && rows <= dsa_prefill::kMaxPlanRows &&
        threads >= dsa_prefill::kMaxPlanSplits) {
      const int cand_tile = use_fp16_tc_decode_tile32 ? 32 : 64;
      const int64_t tiles = (static_cast<int64_t>(parameters.max_selected) + cand_tile - 1) / cand_tile;
      const int64_t plan_split_cap = std::min<int64_t>(fp16_tc_workspace_splits, dsa_prefill::kMaxPlanSplits);
      const int first_active = data.active_rows != nullptr ? 1 : rows;
      plan.enabled = 1;
      grid_splits = 1;
      for (int active = 1; active <= rows; ++active) {
        int64_t tiles_per_split = data.decode_int8_tc_tiles_per_split;
        if (tiles_per_split <= 0) {
          tiles_per_split = 1;
          while (tiles_per_split * std::max(fp16_tc_decode_resident_ctas, 1) <
                 tiles * active * parameters.kv_num_heads) {
            tiles_per_split *= 2;
          }
        }
        const int splits = static_cast<int>(
            std::max<int64_t>(1, std::min<int64_t>((tiles + tiles_per_split - 1) / tiles_per_split, plan_split_cap)));
        plan.splits[active] = splits;
        if (active >= first_active) {
          grid_splits = std::max(grid_splits, (active * splits + rows - 1) / rows);
        }
      }
      split_count = plan.splits[rows];
    }
    const int64_t partial_blocks = query_blocks * (plan.enabled ? grid_splits : split_count);
    const int64_t grouped_blocks =
        static_cast<int64_t>(parameters.batch_size) * parameters.sequence_length * parameters.kv_num_heads *
        GetGroupedHeadTiles(parameters, grouped_decode_heads_per_block) * split_count;
    ORT_RETURN_IF_ERROR(CheckBlockCount(partial_blocks, "grouped decode partials"));
    ORT_RETURN_IF_ERROR(CheckBlockCount(grouped_blocks, "grouped decode attention"));
    ORT_RETURN_IF_NOT(data.attention_workspace != nullptr,
                      "DynamicSparseAttention: grouped decode workspace is required.");
    float* partial_max = data.attention_workspace;
    float* partial_sum = partial_max + partial_blocks;
    float* partial_output = partial_sum + partial_blocks;
    if (use_int8_tc_decode || use_fp16_tc_decode) {
      // The partial vectors come first so that they stay 16-byte aligned whatever the number of partial blocks.
      partial_output = data.attention_workspace;
      partial_max = partial_output + partial_blocks * parameters.head_size;
      partial_sum = partial_max + partial_blocks;
    }
    const size_t grouped_shared_bytes =
        GetGroupedAttentionSharedBytes(parameters,
                                       data.quantized_cache ? sizeof(float) : (data.fp16_cache ? sizeof(half) : sizeof(T)));
    if (use_int8_tc_decode) {
      if constexpr (std::is_same_v<T, __nv_bfloat16>) {
        const dim3 grid(static_cast<unsigned>(parameters.batch_size * parameters.sequence_length),
                        static_cast<unsigned>(parameters.kv_num_heads), static_cast<unsigned>(split_count));
        // Only the kernels that append to the cache and prepare the query can still run when this one starts.
        static onnxruntime::cuda::CudaPerDeviceFlag attend_sm90_image;
        const auto attend = [&](auto* kernel, size_t shared_bytes) {
          return onnxruntime::cuda::LaunchKernelPdl(
              attend_sm90_image, kernel, grid, dim3(dsa_prefill::kThreads), shared_bytes, stream, query_for_attn,
              reinterpret_cast<const int8_t*>(attn_key), reinterpret_cast<const int8_t*>(attn_value),
              data.selected_indices, data.selected_counts, data.seqlens_k, static_cast<__nv_bfloat16*>(nullptr),
              partial_max, partial_sum, partial_output, split_count, parameters.sequence_length, parameters.num_heads,
              parameters.kv_num_heads, parameters.cache_capacity, parameters.max_selected, parameters.scale,
              data.key_scale, data.value_scale, query_for_attn_fp16, static_cast<const int32_t*>(attn_page_table),
              attn_kv_stride, reinterpret_cast<const int8_t*>(attn_fallback_key),
              reinterpret_cast<const int8_t*>(attn_fallback_value), static_cast<const __nv_bfloat16*>(nullptr),
              dsa_prefill::InlineQPrepParams{}, data.active_rows, static_cast<const int32_t*>(nullptr), 0, 0, data.row_offsets);
        };
        if (use_int8_tc_decode_two_buffer) {
          CUDA_RETURN_IF_ERROR(attend(dsa_prefill::DynamicSparseAttentionInt8TcKernel<true, true>,
                                      dsa_prefill::kInt8SplitKTwoBufferSharedBytes));
        } else {
          CUDA_RETURN_IF_ERROR(attend(dsa_prefill::DynamicSparseAttentionInt8TcKernel<true, false>,
                                      dsa_prefill::kInt8SplitKSharedBytes));
        }
      }
    } else if (use_fp16_tc_decode) {
      if constexpr (std::is_same_v<T, __nv_bfloat16>) {
        const dim3 grid(static_cast<unsigned>(parameters.batch_size * parameters.sequence_length),
                        static_cast<unsigned>(parameters.kv_num_heads), static_cast<unsigned>(grid_splits));
        if (use_fp16_tc_decode_tile32) {
          dsa_prefill::DynamicSparseAttentionFp16TcKernel<true, 32>
              <<<grid, dsa_prefill::kThreads, dsa_prefill::kFp16TcTile32SplitKSharedBytes, stream>>>(
                  query_for_attn, reinterpret_cast<const __half*>(attn_key),
                  reinterpret_cast<const __half*>(attn_value), data.selected_indices, data.selected_counts,
                  data.seqlens_k, nullptr, partial_max, partial_sum, partial_output, split_count,
                  parameters.sequence_length, parameters.num_heads, parameters.kv_num_heads, parameters.cache_capacity,
                  parameters.max_selected, parameters.scale, data.active_rows, plan, attn_page_table, attn_kv_stride,
                  reinterpret_cast<const __half*>(attn_fallback_key),
                  reinterpret_cast<const __half*>(attn_fallback_value));
        } else {
          dsa_prefill::DynamicSparseAttentionFp16TcKernel<true, 64>
              <<<grid, dsa_prefill::kThreads, dsa_prefill::kFp16TcTile64SplitKSharedBytes, stream>>>(
                  query_for_attn, reinterpret_cast<const __half*>(attn_key),
                  reinterpret_cast<const __half*>(attn_value), data.selected_indices, data.selected_counts,
                  data.seqlens_k, nullptr, partial_max, partial_sum, partial_output, split_count,
                  parameters.sequence_length, parameters.num_heads, parameters.kv_num_heads, parameters.cache_capacity,
                  parameters.max_selected, parameters.scale, data.active_rows, plan, attn_page_table, attn_kv_stride,
                  reinterpret_cast<const __half*>(attn_fallback_key),
                  reinterpret_cast<const __half*>(attn_fallback_value));
        }
      }
    } else if (data.quantized_cache) {
      static const int vectorized_staging =
          ParseEnvironmentVariableWithDefault<int>("ORT_DSA_INT8_VECTOR_STAGING", 1);
      ORT_ENFORCE(vectorized_staging == 0 || vectorized_staging == 1,
                  "ORT_DSA_INT8_VECTOR_STAGING must be 0 or 1.");
      // Vector staging loads 16-byte auxiliary K/V and scale chunks and 8-byte INT8 cache chunks. Tensors bound
      // through IOBinding can start at any element offset, so misaligned buffers use scalar staging.
      const bool use_vector_staging =
          vectorized_staging != 0 &&
          IsAligned(data.key_scale, 16) && IsAligned(data.value_scale, 16) &&
          IsAligned(data.auxiliary_key, 16) && IsAligned(data.auxiliary_value, 16) &&
          IsAligned(attn_key, 8) && IsAligned(attn_value, 8) &&
          (attn_page_table == nullptr || (IsAligned(attn_fallback_key, 8) && IsAligned(attn_fallback_value, 8)));
      const auto launch = [&](auto heads_tag, auto vectorized) {
        constexpr int kHeads = decltype(heads_tag)::value;
        GroupedDecodeDynamicSparseAttentionKernel<T, kHeads, true, true,
                                                  decltype(vectorized)::value>
            <<<static_cast<int>(grouped_blocks), 32 * kHeads, grouped_shared_bytes, stream>>>(
                query_for_attn, attn_key, attn_value,
                data.auxiliary_key, data.auxiliary_value, data.selected_indices,
                data.selected_counts, data.seqlens_k, data.head_sink,
                partial_max, partial_sum, partial_output,
                static_cast<int>(grouped_blocks), split_count, parameters.sequence_length,
                parameters.num_heads, parameters.kv_num_heads, parameters.head_size,
                parameters.cache_capacity, parameters.auxiliary_sequence_length,
                parameters.max_selected, parameters.local_window_size, parameters.scale,
                local_plus_selected,
                parameters.selected_kv_source == DynamicSparseAttentionKvSource::kAuxiliary,
                parameters.use_smooth_softmax, data.key_scale, data.value_scale, query_for_attn_fp16,
                attn_page_table, attn_kv_stride, attn_fallback_key, attn_fallback_value);
      };
      if (grouped_decode_heads_per_block == 12) {
        if (use_vector_staging) {
          launch(std::integral_constant<int, 12>{}, std::true_type{});
        } else {
          launch(std::integral_constant<int, 12>{}, std::false_type{});
        }
      } else {
        if (use_vector_staging) {
          launch(std::integral_constant<int, kGroupedDecodeQueryHeadsPerBlock>{}, std::true_type{});
        } else {
          launch(std::integral_constant<int, kGroupedDecodeQueryHeadsPerBlock>{}, std::false_type{});
        }
      }
    } else {
      const auto launch_non_quantized_decode = [&](auto heads_tag, auto warp_local_tag, auto fp16_cache_tag) {
        constexpr int kHeads = decltype(heads_tag)::value;
        constexpr bool kWarpLocal = decltype(warp_local_tag)::value;
        constexpr bool kFp16 = decltype(fp16_cache_tag)::value;
        GroupedDecodeDynamicSparseAttentionKernel<T, kHeads, kWarpLocal, false, false, kFp16>
            <<<static_cast<int>(grouped_blocks), 32 * kHeads, grouped_shared_bytes, stream>>>(
                query_for_attn, attn_key, attn_value,
                data.auxiliary_key, data.auxiliary_value, data.selected_indices,
                data.selected_counts, data.seqlens_k, data.head_sink,
                partial_max, partial_sum, partial_output,
                static_cast<int>(grouped_blocks), split_count, parameters.sequence_length,
                parameters.num_heads, parameters.kv_num_heads, parameters.head_size,
                parameters.cache_capacity, parameters.auxiliary_sequence_length,
                parameters.max_selected, parameters.local_window_size, parameters.scale,
                local_plus_selected,
                parameters.selected_kv_source == DynamicSparseAttentionKvSource::kAuxiliary,
                parameters.use_smooth_softmax, nullptr, nullptr, false,
                attn_page_table, attn_kv_stride, attn_fallback_key, attn_fallback_value);
      };
      const auto dispatch_fp16 = [&](auto heads_tag, auto warp_local_tag) {
        if (data.fp16_cache) {
          launch_non_quantized_decode(heads_tag, warp_local_tag, std::true_type{});
        } else {
          launch_non_quantized_decode(heads_tag, warp_local_tag, std::false_type{});
        }
      };
      if (grouped_decode_heads_per_block == 12) {
        dispatch_fp16(std::integral_constant<int, 12>{}, std::true_type{});
      } else {
        dispatch_fp16(std::integral_constant<int, kGroupedDecodeQueryHeadsPerBlock>{}, std::true_type{});
      }
    }
    CUDA_RETURN_IF_ERROR(cudaGetLastError());

    static onnxruntime::cuda::CudaPerDeviceFlag merge_sm90_image;
    const bool overlap_merge = merge_sm90_image.Get([](int device) {
      return onnxruntime::cuda::DeviceRunsSm90Kernels(device, MergeGroupedDecodeDynamicSparseAttentionKernel<T, true>,
                                                      MergeGroupedDecodeDynamicSparseAttentionKernel<T, false>);
    });
    if (plan.enabled) {
      // The plan's kernels map rows and splits the same way; the shared-scale merge handles up to 64 splits.
      CUDA_RETURN_IF_ERROR(onnxruntime::cuda::LaunchKernel(
          MergeGroupedDecodeDynamicSparseAttentionKernel<T, true>, dim3(static_cast<unsigned>(query_blocks)),
          dim3(threads), stream, overlap_merge, partial_max, partial_sum, partial_output, data.output,
          static_cast<int>(query_blocks), split_count, parameters.head_size, data.active_rows, plan,
          parameters.num_heads, data.output_gate));
    } else if (split_count <= 32) {
      static const int shared_scales =
          ParseEnvironmentVariableWithDefault<int>("ORT_DSA_SHARED_SCALE_MERGE", 1);
      ORT_ENFORCE(shared_scales == 0 || shared_scales == 1,
                  "ORT_DSA_SHARED_SCALE_MERGE must be 0 or 1.");
      const auto merge = [&](auto specialized) {
        return onnxruntime::cuda::LaunchKernel(
            MergeGroupedDecodeDynamicSparseAttentionKernel<T, decltype(specialized)::value>,
            dim3(static_cast<unsigned>(query_blocks)), dim3(threads), stream, overlap_merge, partial_max, partial_sum,
            partial_output, data.output, static_cast<int>(query_blocks), split_count, parameters.head_size,
            data.active_rows, dsa_prefill::DecodeSplitPlan{}, parameters.num_heads, data.output_gate);
      };
      CUDA_RETURN_IF_ERROR(shared_scales ? merge(std::true_type{}) : merge(std::false_type{}));
    } else {
      const size_t merge_shared_bytes = static_cast<size_t>(threads) * sizeof(float);
      MergeDynamicSparseAttentionKernel<<<static_cast<int>(query_blocks), threads, merge_shared_bytes, stream>>>(
          partial_max, partial_sum, partial_output, data.output,
          static_cast<int>(query_blocks), split_count, parameters.head_size,
          data.output_gate, data.active_rows, parameters.num_heads);
    }
  } else if (use_prefill_kernel) {
    if constexpr (std::is_same_v<T, __nv_bfloat16>) {
      const dim3 grid(static_cast<unsigned>(parameters.batch_size * parameters.sequence_length),
                      static_cast<unsigned>(parameters.kv_num_heads));
      if (use_int8_tc_prefill) {
        const size_t union_bytes =
            dsa_prefill::GetInt8UnionWorkspaceBytes(parameters.batch_size, parameters.sequence_length);
        const bool can_use_int8_union =
            allocate_union_workspace && union_bytes > 0 && union_bytes <= (64u << 20) &&
            parameters.kv_num_heads > 0 &&
            (parameters.num_heads / parameters.kv_num_heads) == dsa_prefill::kUnionHeads &&
            parameters.sequence_length >= 16 &&
            device_prop.sharedMemPerBlockOptin >= dsa_prefill::kUnionSharedBytes;
        bool use_int8_union = false;
        if (can_use_int8_union) {
          cudaFuncAttributes union_attr{};
          if (cudaFuncGetAttributes(&union_attr, dsa_prefill::DynamicSparseAttentionInt8TcUnionKernel) == cudaSuccess) {
            use_int8_union = union_attr.ptxVersion >= 80;
          } else {
            (void)cudaGetLastError();
          }
        }
        const int32_t* fallback_union_counts = nullptr;
        int fallback_union_stride_ints = 0;
        int fallback_tiles_per_batch = 0;
        if (use_int8_union) {
          static_assert(sizeof(dsa_prefill::UnionTile) % sizeof(int32_t) == 0, "UnionTile must be 4-byte aligned");
          const int tiles_per_batch = (parameters.sequence_length + dsa_prefill::kUnionQ - 1) / dsa_prefill::kUnionQ;
          const int total_tiles = parameters.batch_size * tiles_per_batch;
          auto* union_tiles = static_cast<dsa_prefill::UnionTile*>(allocate_union_workspace(union_bytes));
          dsa_prefill::DynamicSparseAttentionBuildUnionKernel<<<static_cast<unsigned>(total_tiles),
                                                                dsa_prefill::kUnionThreads, 0, stream>>>(
              data.selected_indices, data.selected_counts, data.seqlens_k, parameters.sequence_length,
              parameters.cache_capacity, parameters.max_selected, tiles_per_batch, union_tiles);
          CUDA_RETURN_IF_ERROR(cudaFuncSetAttribute(
              dsa_prefill::DynamicSparseAttentionInt8TcUnionKernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
              static_cast<int>(dsa_prefill::kUnionSharedBytes)));
          const dim3 union_grid(static_cast<unsigned>(total_tiles), static_cast<unsigned>(parameters.kv_num_heads));
          dsa_prefill::DynamicSparseAttentionInt8TcUnionKernel<<<union_grid, dsa_prefill::kUnionThreads,
                                                                 dsa_prefill::kUnionSharedBytes, stream>>>(
              query_for_attn, reinterpret_cast<const int8_t*>(attn_key),
              reinterpret_cast<const int8_t*>(attn_value), data.selected_indices, data.selected_counts,
              data.seqlens_k, data.output, union_tiles, tiles_per_batch, parameters.sequence_length,
              parameters.num_heads, parameters.kv_num_heads, parameters.cache_capacity, parameters.max_selected,
              parameters.scale, data.key_scale, data.value_scale, query_for_attn_fp16,
              attn_page_table, attn_kv_stride,
              reinterpret_cast<const int8_t*>(attn_fallback_key),
              reinterpret_cast<const int8_t*>(attn_fallback_value),
              data.output_gate, inline_q_prep);
          fallback_union_counts = reinterpret_cast<const int32_t*>(union_tiles);
          fallback_union_stride_ints = static_cast<int>(sizeof(dsa_prefill::UnionTile) / sizeof(int32_t));
          fallback_tiles_per_batch = tiles_per_batch;
        }
        if (use_int8_tc_prefill_two_buffer) {
          CUDA_RETURN_IF_ERROR(cudaFuncSetAttribute(
              dsa_prefill::DynamicSparseAttentionInt8TcKernel<false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize,
              static_cast<int>(dsa_prefill::kInt8TwoBufferSharedBytes)));
          dsa_prefill::DynamicSparseAttentionInt8TcKernel<false, true>
              <<<grid, dsa_prefill::kThreads, dsa_prefill::kInt8TwoBufferSharedBytes, stream>>>(
                  query_for_attn, reinterpret_cast<const int8_t*>(attn_key),
                  reinterpret_cast<const int8_t*>(attn_value), data.selected_indices, data.selected_counts,
                  data.seqlens_k, data.output, nullptr, nullptr, nullptr, 1, parameters.sequence_length,
                  parameters.num_heads, parameters.kv_num_heads, parameters.cache_capacity, parameters.max_selected,
                  parameters.scale, data.key_scale, data.value_scale, query_for_attn_fp16,
                  attn_page_table, attn_kv_stride,
                  reinterpret_cast<const int8_t*>(attn_fallback_key),
                  reinterpret_cast<const int8_t*>(attn_fallback_value),
                  data.output_gate, inline_q_prep, nullptr,
                  fallback_union_counts, fallback_union_stride_ints, fallback_tiles_per_batch);
        } else {
          CUDA_RETURN_IF_ERROR(cudaFuncSetAttribute(
              dsa_prefill::DynamicSparseAttentionInt8TcKernel<false, false>,
              cudaFuncAttributeMaxDynamicSharedMemorySize,
              static_cast<int>(dsa_prefill::kInt8SharedBytes)));
          dsa_prefill::DynamicSparseAttentionInt8TcKernel<false, false>
              <<<grid, dsa_prefill::kThreads, dsa_prefill::kInt8SharedBytes, stream>>>(
                  query_for_attn, reinterpret_cast<const int8_t*>(attn_key),
                  reinterpret_cast<const int8_t*>(attn_value), data.selected_indices, data.selected_counts,
                  data.seqlens_k, data.output, nullptr, nullptr, nullptr, 1, parameters.sequence_length,
                  parameters.num_heads, parameters.kv_num_heads, parameters.cache_capacity, parameters.max_selected,
                  parameters.scale, data.key_scale, data.value_scale, query_for_attn_fp16,
                  attn_page_table, attn_kv_stride,
                  reinterpret_cast<const int8_t*>(attn_fallback_key),
                  reinterpret_cast<const int8_t*>(attn_fallback_value),
                  data.output_gate, inline_q_prep, nullptr,
                  fallback_union_counts, fallback_union_stride_ints, fallback_tiles_per_batch);
        }
      } else if (data.quantized_cache) {
        CUDA_RETURN_IF_ERROR(cudaFuncSetAttribute(
            dsa_prefill::DynamicSparseAttentionPrefillKernel<true, false>, cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(dsa_prefill::kSharedBytes)));
        dsa_prefill::DynamicSparseAttentionPrefillKernel<true, false>
            <<<grid, dsa_prefill::kThreads, dsa_prefill::kSharedBytes, stream>>>(
                query_for_attn, attn_key, attn_value, data.selected_indices, data.selected_counts,
                data.seqlens_k, data.output, parameters.sequence_length, parameters.num_heads, parameters.kv_num_heads,
                parameters.cache_capacity, parameters.max_selected, parameters.scale, data.key_scale, data.value_scale,
                data.output_gate);
      } else if (data.fp16_cache) {
        if (use_fp16_tc_prefill_fast) {
          if (use_fp16_tc_prefill_tile32) {
            CUDA_RETURN_IF_ERROR(cudaFuncSetAttribute(
                dsa_prefill::DynamicSparseAttentionFp16TcKernel<false, 32>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                static_cast<int>(dsa_prefill::kFp16TcTile32PrefillSharedBytes)));
            dsa_prefill::DynamicSparseAttentionFp16TcKernel<false, 32>
                <<<grid, dsa_prefill::kThreads, dsa_prefill::kFp16TcTile32PrefillSharedBytes, stream>>>(
                    query_for_attn, reinterpret_cast<const __half*>(attn_key),
                    reinterpret_cast<const __half*>(attn_value), data.selected_indices, data.selected_counts,
                    data.seqlens_k, data.output, nullptr, nullptr, nullptr, 1, parameters.sequence_length,
                    parameters.num_heads, parameters.kv_num_heads, parameters.cache_capacity, parameters.max_selected,
                    parameters.scale, nullptr, dsa_prefill::DecodeSplitPlan{}, attn_page_table, attn_kv_stride,
                    reinterpret_cast<const __half*>(attn_fallback_key),
                    reinterpret_cast<const __half*>(attn_fallback_value), data.output_gate);
          } else {
            CUDA_RETURN_IF_ERROR(cudaFuncSetAttribute(
                dsa_prefill::DynamicSparseAttentionFp16TcKernel<false, 64>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                static_cast<int>(dsa_prefill::kFp16TcTile64PrefillSharedBytes)));
            dsa_prefill::DynamicSparseAttentionFp16TcKernel<false, 64>
                <<<grid, dsa_prefill::kThreads, dsa_prefill::kFp16TcTile64PrefillSharedBytes, stream>>>(
                    query_for_attn, reinterpret_cast<const __half*>(attn_key),
                    reinterpret_cast<const __half*>(attn_value), data.selected_indices, data.selected_counts,
                    data.seqlens_k, data.output, nullptr, nullptr, nullptr, 1, parameters.sequence_length,
                    parameters.num_heads, parameters.kv_num_heads, parameters.cache_capacity, parameters.max_selected,
                    parameters.scale, nullptr, dsa_prefill::DecodeSplitPlan{}, attn_page_table, attn_kv_stride,
                    reinterpret_cast<const __half*>(attn_fallback_key),
                    reinterpret_cast<const __half*>(attn_fallback_value), data.output_gate);
          }
        } else {
          CUDA_RETURN_IF_ERROR(cudaFuncSetAttribute(
              dsa_prefill::DynamicSparseAttentionPrefillKernel<false, true>,
              cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(dsa_prefill::kSharedBytes)));
          dsa_prefill::DynamicSparseAttentionPrefillKernel<false, true>
              <<<grid, dsa_prefill::kThreads, dsa_prefill::kSharedBytes, stream>>>(
                  query_for_attn, attn_key, attn_value, data.selected_indices, data.selected_counts,
                  data.seqlens_k, data.output, parameters.sequence_length, parameters.num_heads, parameters.kv_num_heads,
                  parameters.cache_capacity, parameters.max_selected, parameters.scale, nullptr, nullptr,
                  data.output_gate);
        }
      } else {
        CUDA_RETURN_IF_ERROR(cudaFuncSetAttribute(
            dsa_prefill::DynamicSparseAttentionPrefillKernel<false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(dsa_prefill::kSharedBytes)));
        dsa_prefill::DynamicSparseAttentionPrefillKernel<false, false>
            <<<grid, dsa_prefill::kThreads, dsa_prefill::kSharedBytes, stream>>>(
                query_for_attn, attn_key, attn_value, data.selected_indices, data.selected_counts,
                data.seqlens_k, data.output, parameters.sequence_length, parameters.num_heads, parameters.kv_num_heads,
                parameters.cache_capacity, parameters.max_selected, parameters.scale, nullptr, nullptr,
                data.output_gate);
      }
    }
  } else if (!data.quantized_cache && attn_page_table == nullptr && grouped_prefill_threads_supported &&
             UseGroupedPrefillAttention(parameters, sizeof(T), max_shared_memory_per_block, data.fp16_cache)) {
    const int64_t grouped_blocks =
        static_cast<int64_t>(parameters.batch_size) * parameters.sequence_length *
        parameters.kv_num_heads * GetGroupedHeadTiles(parameters, kGroupedPrefillQueryHeadsPerBlock);
    ORT_RETURN_IF_ERROR(CheckBlockCount(grouped_blocks, "grouped prefill attention"));
    const size_t grouped_shared_bytes =
        GetGroupedAttentionSharedBytes(parameters, data.fp16_cache ? sizeof(half) : sizeof(T));
    if (data.fp16_cache) {
      GroupedPrefillDynamicSparseAttentionKernel<T, kGroupedPrefillQueryHeadsPerBlock, true>
          <<<static_cast<int>(grouped_blocks), kGroupedPrefillThreads, grouped_shared_bytes, stream>>>(
              query_for_attn, attn_key, attn_value,
              data.auxiliary_key, data.auxiliary_value, data.selected_indices,
              data.selected_counts, data.seqlens_k, data.head_sink, data.output,
              static_cast<int>(grouped_blocks), parameters.sequence_length, parameters.num_heads,
              parameters.kv_num_heads, parameters.head_size, parameters.cache_capacity,
              parameters.auxiliary_sequence_length, parameters.max_selected,
              parameters.local_window_size, parameters.scale, local_plus_selected,
              parameters.selected_kv_source == DynamicSparseAttentionKvSource::kAuxiliary,
              parameters.use_smooth_softmax, data.output_gate);
    } else {
      GroupedPrefillDynamicSparseAttentionKernel<T, kGroupedPrefillQueryHeadsPerBlock, false>
          <<<static_cast<int>(grouped_blocks), kGroupedPrefillThreads, grouped_shared_bytes, stream>>>(
              query_for_attn, attn_key, attn_value,
              data.auxiliary_key, data.auxiliary_value, data.selected_indices,
              data.selected_counts, data.seqlens_k, data.head_sink, data.output,
              static_cast<int>(grouped_blocks), parameters.sequence_length, parameters.num_heads,
              parameters.kv_num_heads, parameters.head_size, parameters.cache_capacity,
              parameters.auxiliary_sequence_length, parameters.max_selected,
              parameters.local_window_size, parameters.scale, local_plus_selected,
              parameters.selected_kv_source == DynamicSparseAttentionKvSource::kAuxiliary,
              parameters.use_smooth_softmax, data.output_gate);
    }
  } else if (data.quantized_cache
                 ? candidate_capacity <= kSplitCandidateSize
                 : UseFusedAttention(parameters, sizeof(T), max_shared_memory_per_block)) {
    ORT_RETURN_IF_NOT(fused_shared_bytes <= max_shared_memory_per_block,
                      "DynamicSparseAttention: quantized cache attention exceeds shared-memory capacity.");
    FusedDynamicSparseAttentionKernel<<<static_cast<int>(query_blocks), fused_threads, fused_shared_bytes, stream>>>(
        query_for_attn, attn_key, attn_value,
        data.auxiliary_key, data.auxiliary_value, data.selected_indices,
        data.selected_counts, data.seqlens_k, data.head_sink, data.output,
        static_cast<int>(query_blocks), parameters.sequence_length, parameters.num_heads,
        parameters.kv_num_heads, parameters.head_size, parameters.cache_capacity,
        parameters.auxiliary_sequence_length, parameters.max_selected,
        parameters.local_window_size, candidate_capacity, parameters.scale,
        local_plus_selected,
        parameters.selected_kv_source == DynamicSparseAttentionKvSource::kAuxiliary,
        parameters.use_smooth_softmax, data.quantized_cache, data.fp16_cache, data.key_scale, data.value_scale,
        query_for_attn_fp16, attn_page_table, attn_kv_stride, attn_fallback_key, attn_fallback_value,
        data.output_gate);
  } else {
    const int split_count = GetAttentionSplitCount(parameters);
    const int64_t partial_blocks = query_blocks * split_count;
    ORT_RETURN_IF_ERROR(CheckBlockCount(partial_blocks, "split attention"));
    ORT_RETURN_IF_NOT(split_count == 1 || data.attention_workspace != nullptr,
                      "DynamicSparseAttention: split attention workspace is required.");
    float* partial_max = data.attention_workspace;
    float* partial_sum = split_count == 1 ? nullptr : partial_max + partial_blocks;
    float* partial_output = split_count == 1 ? nullptr : partial_sum + partial_blocks;
    const int split_threads = threads < 128 && max_threads_per_block >= 128 ? 128 : threads;
    const size_t split_shared_bytes =
        (static_cast<size_t>(kSplitCandidateSize) + static_cast<size_t>(split_threads)) * sizeof(float) +
        static_cast<size_t>(parameters.head_size) * sizeof(T);
    ORT_RETURN_IF_NOT(split_shared_bytes < max_shared_memory_per_block,
                      "DynamicSparseAttention: split attention exceeds the CUDA shared-memory limit.");
    SplitDynamicSparseAttentionKernel<<<static_cast<int>(partial_blocks), split_threads, split_shared_bytes, stream>>>(
        query_for_attn, attn_key, attn_value,
        data.auxiliary_key, data.auxiliary_value, data.selected_indices,
        data.selected_counts, data.seqlens_k, data.head_sink,
        partial_max, partial_sum, partial_output, data.output,
        static_cast<int>(partial_blocks), split_count,
        parameters.sequence_length, parameters.num_heads,
        parameters.kv_num_heads, parameters.head_size, parameters.cache_capacity,
        parameters.auxiliary_sequence_length, parameters.max_selected,
        parameters.local_window_size, parameters.scale,
        local_plus_selected,
        parameters.selected_kv_source == DynamicSparseAttentionKvSource::kAuxiliary,
        parameters.use_smooth_softmax, data.quantized_cache, data.fp16_cache, data.key_scale, data.value_scale,
        query_for_attn_fp16, attn_page_table, attn_kv_stride, attn_fallback_key, attn_fallback_value,
        data.output_gate);
    CUDA_RETURN_IF_ERROR(cudaGetLastError());

    if (split_count > 1) {
      const size_t merge_shared_bytes = static_cast<size_t>(threads) * sizeof(float);
      MergeDynamicSparseAttentionKernel<<<static_cast<int>(query_blocks), threads, merge_shared_bytes, stream>>>(
          partial_max, partial_sum, partial_output, data.output,
          static_cast<int>(query_blocks), split_count, parameters.head_size, data.output_gate);
    }
  }
  CUDA_RETURN_IF_ERROR(cudaGetLastError());

  if (use_prefill_stage && data.hot_cache != nullptr) {
    DsaSeedHotCacheMapKernel<<<1, kDsaResolveThreads, 0, stream>>>(
        *data.hot_cache, data.prefill_stage->stage_list, data.seqlens_k,
        parameters.sequence_length, parameters.cache_capacity);
    CUDA_RETURN_IF_ERROR(cudaGetLastError());

    DsaKvHotCopyKernel<<<256, 256, 0, stream>>>(
        *data.hot_cache, reinterpret_cast<const uint8_t*>(data.prefill_stage->stage_key),
        reinterpret_cast<const uint8_t*>(data.prefill_stage->stage_value),
        parameters.kv_num_heads, parameters.cache_capacity, row_bytes, /*skip_pure_new=*/false);
  }
  return CUDA_CALL(cudaGetLastError());
}

template Status LaunchDynamicSparseAttention<float>(
    cudaStream_t, const DynamicSparseAttentionParameters&,
    const DynamicSparseAttentionData<float>&, bool, bool, const cudaDeviceProp&,
    const std::function<void*(size_t)>&);
template Status LaunchDynamicSparseAttention<half>(
    cudaStream_t, const DynamicSparseAttentionParameters&,
    const DynamicSparseAttentionData<half>&, bool, bool, const cudaDeviceProp&,
    const std::function<void*(size_t)>&);
template Status LaunchDynamicSparseAttention<__nv_bfloat16>(
    cudaStream_t, const DynamicSparseAttentionParameters&,
    const DynamicSparseAttentionData<__nv_bfloat16>&, bool, bool, const cudaDeviceProp&,
    const std::function<void*(size_t)>&);

}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
