// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
#pragma once

#include <cuda_fp16.h>
#include <type_traits>
#ifdef USE_FP8_KV_CACHE
#include <cuda_fp8.h>
#endif

#include "contrib_ops/cuda/bert/group_query_attention_impl.h"
#include "contrib_ops/cpu/bert/attention_common.h"
#include "contrib_ops/cuda/bert/rotary_common.cuh"
#include "core/providers/cuda/cuda_common.h"
#include "core/providers/cuda/cuda_type_conversion.h"
#include "core/providers/cuda/shared_inc/cuda_call.h"
#include "core/providers/cuda/cu_inc/common.cuh"

using namespace onnxruntime::cuda;

namespace onnxruntime {
namespace contrib {
namespace cuda {

// Fused kernel: Unpack QKV + Apply RoPE to Q and K + Append K/V directly to cache + Quantize if needed
//
// This kernel performs the following:
// 1. Unpacks Q, K, V from input tensor(s). The input can be a single packed QKV tensor
//    or three separate Q, K, V tensors.
// 2. Applies Rotary Positional Embedding (RoPE) to Q and K if rotary_dim > 0.
// 3. Appends K and V to the KV cache at the correct sequence index (past_seq_len + s).
//    - Performs on-the-fly quantization (Int8 or Int4) if configured (BIT_WIDTH < 16).
//    - Supports both BNSH and BSNH layouts for the KV cache.
// 4. Writes the rotated Q back to global memory (unpacked_q) for the subsequent attention kernel,
//    optionally pre-scaled by a per-channel K dequantization scale (q_fold_scale).
//
// Template Parameters:
// - T: The floating point type for query (half or __nv_bfloat16).
// - U: The cache element type (T for no quant, int8_t for INT8, uint8_t for INT4, __nv_fp8_e4m3 for FP8).
// - BIT_WIDTH: The bit width for KV cache quantization (16=none, 8=Int8/FP8, 4=Int4).
// - MAX_HEAD_SIZE: Maximum supported head size, used for shared memory allocation.
template <typename T, typename U, int BIT_WIDTH = 16, int MAX_HEAD_SIZE = 256>
__global__ void UnpackRoPEAppend(
    const T* packed_qkv,
    const T* query,
    const T* key,
    const T* value,
    T* unpacked_q,
    U* k_cache,
    U* v_cache,
    const float* k_scale,
    const float* v_scale,
    // Per-channel K dequantization scale of shape (kv_num_heads, 1, head_size) to fold into the
    // stored Q, or nullptr. The indexing flattens the singleton middle dimension. Used by the XQA
    // per-channel decode path: XQA only accepts a scalar dequant scale, and because the channel dim
    // is contracted by Q*K.T, scaling Q by the K scale is exactly equivalent to dequantizing K.
    // Folding it here is free -- this kernel already loads and stores Q.
    const float* q_fold_scale,
    const int num_heads,
    const int kv_num_heads,
    const int head_size,
    const int d,  // packed QKV hidden stride = (num_heads + 2*kv_num_heads) * head_size
    // RoPE position bound: number of valid entries in cos_cache/sin_cache. This is always an
    // ABSOLUTE position limit and must not be conflated with the KV cache capacity below. For a
    // windowed (shorter-than-total) cache the two differ, and using the capacity here would
    // silently skip RoPE for every absolute position >= capacity -- an accuracy bug, not a crash.
    const int rope_max_pos,
    // KV cache capacity in positions: bounds the cache write index and defines the sequence
    // stride. Equal to rope_max_pos for a full-length cache.
    const int cache_capacity,
    const int* past_seq_lens,  // absolute past lengths, used for RoPE positions only
    // Cache-relative append offsets. Equals past_seq_lens for a full-length cache; for a windowed
    // (sliding_window_cache) layer it is the post-eviction offset within the capacity-C buffer.
    const int* cache_past_seq_lens,
    // Per-batch valid sequence end in the destination cache (total_seq_lens for a full-length cache,
    // cache_total_seq_lens for a windowed cache), or nullptr when all sequence_length tokens are valid.
    // Tokens at cache_s >= valid_seq_lens[b] are right-padding and are written as zeros to the cache.
    const int* valid_seq_lens,
    const T* cos_cache,
    const T* sin_cache,
    const int rotary_dim,
    const int64_t* position_ids,
    const bool interleaved,
    const bool is_cache_bnsh,
    const bool k_per_channel,
    const bool v_per_channel,
    // QK-Norm (per-head Q/K RMSNorm) weights of shape (head_size,), shared across heads.
    // nullptr disables normalization for the corresponding head type; V heads are never normalized.
    const T* q_norm_weight,
    const T* k_norm_weight,
    const float q_norm_epsilon, const float k_norm_epsilon, const int min_first_prompt_length,
    const int* query_seqlens) {
  using LoadT = float4;
  constexpr int elements_per_thread = sizeof(LoadT) / sizeof(T);

  // Determine grid coordinates:
  // - s: current sequence index (within the new tokens batch)
  // - head_idx: global head index (0 to num_heads + 2*kv_num_heads - 1);
  //   when unpacked_q == nullptr, query blocks are omitted and blockIdx.y covers K and V only.
  // - b: batch index
  const int s = blockIdx.x;
  const int head_idx = (unpacked_q == nullptr ? num_heads : 0) + blockIdx.y;
  const int b = blockIdx.z;
  // Each block owns one token/head. Return uniformly before any input, weight, position or scale
  // loads, and before all QK-Norm/RoPE barriers. Never write query padding into the resident cache.
  if (query_seqlens != nullptr && s >= max(0, min(query_seqlens[b], static_cast<int>(gridDim.x)))) {
    return;
  }
  // The condition is uniform across the block, including every shared-memory barrier below.
  // A nonzero minimum restricts float-KV replay to first prompts. A singleton is a first prompt only
  // with a tight total_sequence_length of 1; a capacity-valued bound preserves quantized decode.
  if (min_first_prompt_length > 0 &&
      (past_seq_lens[b] != 0 || (valid_seq_lens != nullptr && valid_seq_lens[b] < min_first_prompt_length))) {
    return;
  }
  const int tid = threadIdx.x;
  // h: the starting channel index for this thread (multiple elements per thread via LoadT)
  const int h = tid * elements_per_thread;

  // Guard work with 'valid' instead of early return to ensure all threads reach __syncthreads()
  const bool valid = (h < head_size);

  const int q_hidden = num_heads * head_size;
  const int k_hidden = kv_num_heads * head_size;
  const int sequence_length = gridDim.x;  // Number of new tokens in this launch

  __shared__ T shared_head[MAX_HEAD_SIZE];
  // Per-block reduction buffer for the QK-Norm sum-of-squares. One block handles one (b, s, head),
  // and blockDim.x == head_size / elements_per_thread (<= MAX_HEAD_SIZE / elements_per_thread).
  __shared__ float s_qk_reduce[MAX_HEAD_SIZE / elements_per_thread];

  // Determine Head Type and Offset within the packed hidden dimension [Q, K, V]
  enum HeadType { QUERY,
                  KEY,
                  VALUE };
  HeadType head_type;
  int n;  // Index relative to its specific type
  int offset_in_hidden;

  if (head_idx < num_heads) {
    head_type = QUERY;
    n = head_idx;
    offset_in_hidden = n * head_size;
  } else if (head_idx < num_heads + kv_num_heads) {
    head_type = KEY;
    n = head_idx - num_heads;
    offset_in_hidden = q_hidden + n * head_size;
  } else {
    head_type = VALUE;
    n = head_idx - (num_heads + kv_num_heads);
    offset_in_hidden = q_hidden + k_hidden + n * head_size;
  }

  // 1. Load data into Registers
  alignas(16) T vals[elements_per_thread];
  if (valid) {
    if (packed_qkv != nullptr) {
      const int64_t packed_idx = static_cast<int64_t>(b) * sequence_length * d +
                                 static_cast<int64_t>(s) * d +
                                 static_cast<int64_t>(offset_in_hidden) + h;
      *reinterpret_cast<LoadT*>(vals) = reinterpret_cast<const LoadT*>(packed_qkv)[packed_idx / elements_per_thread];
    } else {
      if (head_type == QUERY) {
        const int64_t q_idx = static_cast<int64_t>(b) * sequence_length * q_hidden +
                              static_cast<int64_t>(s) * q_hidden +
                              static_cast<int64_t>(n) * head_size + h;
        *reinterpret_cast<LoadT*>(vals) = reinterpret_cast<const LoadT*>(query)[q_idx / elements_per_thread];
      } else if (head_type == KEY) {
        const int64_t k_idx = static_cast<int64_t>(b) * sequence_length * k_hidden +
                              static_cast<int64_t>(s) * k_hidden +
                              static_cast<int64_t>(n) * head_size + h;
        *reinterpret_cast<LoadT*>(vals) = reinterpret_cast<const LoadT*>(key)[k_idx / elements_per_thread];
      } else {
        const int64_t v_idx = static_cast<int64_t>(b) * sequence_length * k_hidden +
                              static_cast<int64_t>(s) * k_hidden +
                              static_cast<int64_t>(n) * head_size + h;
        *reinterpret_cast<LoadT*>(vals) = reinterpret_cast<const LoadT*>(value)[v_idx / elements_per_thread];
      }
    }
  }

  // 2. Process RoPE (Rotary Positional Embedding)
  // Non-interleaved RoPE requires full head visibility to pair channels (h, h + d/2).
  // We use shared memory as a staging buffer to allow any thread to access its pair.
  const bool is_qk = (head_type == QUERY || head_type == KEY);

  // 1.5 QK-Norm: per-head RMSNorm applied BEFORE RoPE (Qwen3 / Gemma 2-3 / OLMo2 / SmolLM3).
  // Each block processes a single head, so head_type (and thus norm_weight) is uniform across the
  // block, which makes the __syncthreads below safe. Q heads use q_norm_weight, K heads use
  // k_norm_weight, and V heads are skipped. The weight is shared across heads (indexed by channel).
  const T* norm_weight = (head_type == QUERY) ? q_norm_weight : ((head_type == KEY) ? k_norm_weight : nullptr);
  if (is_qk && norm_weight != nullptr) {
    float partial = 0.0f;
    if (valid) {
#pragma unroll
      for (int i = 0; i < elements_per_thread; ++i) {
        const float f = static_cast<float>(vals[i]);
        partial += f * f;
      }
    }
    s_qk_reduce[tid] = partial;
    __syncthreads();
    // blockDim.x == head_size / elements_per_thread is small (<= 64). A linear reduction is robust
    // for any (possibly non-power-of-two) thread count and avoids tree-reduction edge cases.
    // Reduce once in tid==0 and broadcast inv_rms via shared memory to avoid the redundant
    // O(blockDim.x^2) shared reads that result from every thread summing the partials.
    if (tid == 0) {
      float sumsq = 0.0f;
      for (int t = 0; t < blockDim.x; ++t) {
        sumsq += s_qk_reduce[t];
      }
      s_qk_reduce[0] = rsqrtf(sumsq / static_cast<float>(head_size) + (head_type == QUERY ? q_norm_epsilon : k_norm_epsilon));
    }
    __syncthreads();
    const float inv_rms = s_qk_reduce[0];
    if (valid) {
#pragma unroll
      for (int i = 0; i < elements_per_thread; ++i) {
        vals[i] = static_cast<T>(static_cast<float>(vals[i]) * inv_rms * static_cast<float>(norm_weight[h + i]));
      }
    }
  }

  if (valid && rotary_dim > 0 && is_qk && !interleaved) {
    T* shared_ptr = &shared_head[h];
    *reinterpret_cast<LoadT*>(shared_ptr) = *reinterpret_cast<LoadT*>(vals);
  }

  // CRITICAL: Barrier must be outside the 'if(valid)' and 'if(is_qk)' blocks
  // to ensure every thread in the block participates and shared memory is ready.
  __syncthreads();

  const int cache_s = cache_past_seq_lens[b] + s;
  const bool is_valid_token = (valid_seq_lens == nullptr) || (cache_s < valid_seq_lens[b]);

  if (valid && rotary_dim > 0 && is_qk) {
    const int past_seq_len = past_seq_lens[b];
    const int64_t pos_base = static_cast<int64_t>(b) * sequence_length;
    // Calculate global position for RoPE: use position_ids if provided, else rely on past_seq_len.
    int64_t pos_val = (position_ids != nullptr) ? position_ids[pos_base + s] : static_cast<int64_t>(past_seq_len + s);
#if !defined(NDEBUG)
    if (tid == 0 && is_valid_token) {
      CUDA_KERNEL_ASSERT(pos_val >= 0 && pos_val < static_cast<int64_t>(rope_max_pos));
    }
#endif
    if (pos_val >= 0 && pos_val < static_cast<int64_t>(rope_max_pos)) {
      int pos_id = static_cast<int>(pos_val);
      const int h_idx = h / elements_per_thread;

      onnxruntime::contrib::cuda::RotaryDispatcher<LoadT, T>::apply(
          *reinterpret_cast<LoadT*>(vals),
          reinterpret_cast<const LoadT*>(cos_cache),
          reinterpret_cast<const LoadT*>(sin_cache),
          rotary_dim, h_idx, pos_id, interleaved,
          reinterpret_cast<const LoadT*>(shared_head),
          0);
    }
  }

  // 3. Store results back to Global Memory (Unpacked Q and Quantized KV Cache)
  if (valid) {
    if (head_type == QUERY) {
      if (unpacked_q != nullptr) {
        if (q_fold_scale != nullptr) {
          // Q head n attends to KV head n / group_size, whose per-channel K scale we fold in here.
          const float* sc = q_fold_scale +
                            static_cast<int64_t>(n / (num_heads / kv_num_heads)) * head_size + h;
#pragma unroll
          for (int i = 0; i < elements_per_thread; ++i) {
            vals[i] = static_cast<T>(static_cast<float>(vals[i]) * sc[i]);
          }
        }
        // Store rotated Q to global memory for the Attention kernel
        const int64_t q_out_idx = static_cast<int64_t>(b) * sequence_length * q_hidden +
                                  static_cast<int64_t>(s) * q_hidden +
                                  static_cast<int64_t>(n) * head_size + h;
        reinterpret_cast<LoadT*>(unpacked_q)[q_out_idx / elements_per_thread] = *reinterpret_cast<LoadT*>(vals);
      }
    } else {
      // Store K or V into the KV cache at the cache-relative index (cache_past_seqlen + s).
      // Right-padded positions (cache_s >= valid_seq_lens[b]) are zeroed so padding tokens never
      // pollute the cache or leave uninitialized values in a windowed staging buffer.
      if (!is_valid_token) {
#pragma unroll
        for (int i = 0; i < elements_per_thread; ++i) {
          vals[i] = static_cast<T>(0.0f);
        }
      }
      // Two-sided bound: the lower check mirrors the position guard above and prevents a
      // negative offset from being sign-extended into the cache index arithmetic below.
      if (cache_s >= 0 && cache_s < cache_capacity) {
        void* cache_ptr = (head_type == KEY) ? k_cache : v_cache;
        if (cache_ptr != nullptr) {
          int64_t cache_idx;
          if (is_cache_bnsh) {
            // BNSH layout: [Batch, NumHeads, SeqLen, HeadSize]
            // Note: For BIT_WIDTH=4, head_size refers to the number of UNPACKED elements.
            // stride_s is the number of bytes occupied by head_size elements.
            const int64_t stride_s = (BIT_WIDTH == 4) ? (head_size / 2) : head_size;
            const int64_t stride_n = cache_capacity * stride_s;
            const int64_t stride_b = kv_num_heads * stride_n;
            cache_idx = static_cast<int64_t>(b) * stride_b +
                        static_cast<int64_t>(n) * stride_n +
                        static_cast<int64_t>(cache_s) * stride_s +
                        (BIT_WIDTH == 4 ? h / 2 : h);
          } else {
            // BSNH layout: [Batch, SeqLen, NumHeads, HeadSize]
            const int64_t stride_n = (BIT_WIDTH == 4) ? (head_size / 2) : head_size;
            const int64_t stride_s = kv_num_heads * stride_n;
            const int64_t stride_b = cache_capacity * stride_s;
            cache_idx = static_cast<int64_t>(b) * stride_b +
                        static_cast<int64_t>(cache_s) * stride_s +
                        static_cast<int64_t>(n) * stride_n +
                        (BIT_WIDTH == 4 ? h / 2 : h);
          }

          if constexpr (BIT_WIDTH == 16 || BIT_WIDTH == 32) {
            // No quantization: direct store
            reinterpret_cast<LoadT*>(cache_ptr)[cache_idx / elements_per_thread] = *reinterpret_cast<LoadT*>(vals);
          } else if constexpr (BIT_WIDTH == 8) {
            // 8-bit quantization: either INT8 or FP8 E4M3 based on cache type U
            const float* scale_buffer = (head_type == KEY) ? k_scale : v_scale;
            const bool scale_per_channel = (head_type == KEY) ? k_per_channel : v_per_channel;
            uint64_t packed = 0;
#ifdef USE_FP8_KV_CACHE
            if constexpr (std::is_same<U, __nv_fp8_e4m3>::value) {
              // FP8 E4M3 Quantization: scale and convert to FP8 format
              constexpr float kFp8E4M3Max = 448.0f;
              for (int i = 0; i < elements_per_thread; ++i) {
                float sc = scale_per_channel ? scale_buffer[n * head_size + h + i] : scale_buffer[0];
                float scaled_val = min(kFp8E4M3Max, max(-kFp8E4M3Max, static_cast<float>(vals[i]) * (sc == 0.0f ? 0.0f : 1.0f / sc)));
                __nv_fp8_e4m3 fp8_val = __nv_fp8_e4m3(scaled_val);
                packed |= (static_cast<uint64_t>(*reinterpret_cast<uint8_t*>(&fp8_val)) << (i * 8));
              }
            } else
#endif
            {
              // INT8 Quantization: round and clamp to [-128, 127]
              for (int i = 0; i < elements_per_thread; ++i) {
                float sc = scale_per_channel ? scale_buffer[n * head_size + h + i] : scale_buffer[0];
                int8_t q = static_cast<int8_t>(max(-128.0f, min(127.0f, rintf(static_cast<float>(vals[i]) * (sc == 0.0f ? 0.0f : 1.0f / sc)))));
                packed |= (static_cast<uint64_t>(static_cast<uint8_t>(q)) << (i * 8));
              }
            }
            // Store 8 elements (8 bytes) at once
            unsigned char* cache_byte_ptr = reinterpret_cast<unsigned char*>((head_type == KEY) ? k_cache : v_cache);
            reinterpret_cast<uint64_t*>(cache_byte_ptr + cache_idx)[0] = packed;
          } else if constexpr (BIT_WIDTH == 4) {
            // Int4 Quantization: 2 elements per byte
            constexpr float kInt4Min = -8.0f;
            constexpr float kInt4Max = 7.0f;
            const float* scale_buffer = (head_type == KEY) ? k_scale : v_scale;
            const bool scale_per_channel = (head_type == KEY) ? k_per_channel : v_per_channel;
            uint32_t packed = 0;
            for (int i = 0; i < elements_per_thread / 2; ++i) {
              // Elements are paired as (0,1), (2,3), etc. into single bytes.
              float s0 = scale_per_channel ? scale_buffer[n * head_size + h + i * 2] : scale_buffer[0];
              float s1 = scale_per_channel ? scale_buffer[n * head_size + h + i * 2 + 1] : scale_buffer[0];
              int8_t q0 = static_cast<int8_t>(max(kInt4Min, min(kInt4Max, rintf(static_cast<float>(vals[i * 2]) * (s0 == 0 ? 0 : 1.0f / s0)))));
              int8_t q1 = static_cast<int8_t>(max(kInt4Min, min(kInt4Max, rintf(static_cast<float>(vals[i * 2 + 1]) * (s1 == 0 ? 0 : 1.0f / s1)))));
              uint8_t p = ((q0 + 8) & 0x0F) | (((q1 + 8) & 0x0F) << 4);
              packed |= (static_cast<uint32_t>(p) << (i * 8));
            }
            // Store 8 elements (4 bytes) at once
            reinterpret_cast<uint32_t*>(cache_ptr)[cache_idx / 4] = packed;
          }
        }
      }
    }
  }
}

// Internal dispatcher that selects the appropriate template specialization based on head_size.
// MAX_HEAD_SIZE is used to optimize shared memory usage and kernel performance.
template <typename T, typename U, int BIT_WIDTH>
Status DispatchUnpackRoPEAppendHeadSize(
    const dim3& grid, const dim3& block, cudaStream_t stream,
    const T* packed_qkv, const T* query, const T* key, const T* value,
    T* unpacked_q, U* k_cache, U* v_cache,
    const float* k_scale, const float* v_scale, const float* q_fold_scale,
    const int num_heads, const int kv_num_heads, const int head_size, const int d,
    const int rope_max_pos, const int cache_capacity,
    const int* past_seq_lens, const int* cache_past_seq_lens, const int* valid_seq_lens,
    const T* cos_cache, const T* sin_cache, const int rotary_dim,
    const int64_t* position_ids, const bool interleaved, const bool is_cache_bnsh,
    const bool k_per_channel, const bool v_per_channel,
    const T* q_norm_weight, const T* k_norm_weight, const float q_norm_epsilon, const float k_norm_epsilon,
    const int min_first_prompt_length, const int* query_seqlens) {
  if (head_size <= 64) {
    UnpackRoPEAppend<T, U, BIT_WIDTH, 64><<<grid, block, 0, stream>>>(
        packed_qkv, query, key, value, unpacked_q, k_cache, v_cache, k_scale, v_scale, q_fold_scale,
        num_heads, kv_num_heads, head_size, d, rope_max_pos, cache_capacity,
        past_seq_lens, cache_past_seq_lens, valid_seq_lens,
        cos_cache, sin_cache, rotary_dim, position_ids, interleaved, is_cache_bnsh, k_per_channel, v_per_channel,
        q_norm_weight, k_norm_weight, q_norm_epsilon, k_norm_epsilon, min_first_prompt_length, query_seqlens);
  } else if (head_size <= 128) {
    UnpackRoPEAppend<T, U, BIT_WIDTH, 128><<<grid, block, 0, stream>>>(
        packed_qkv, query, key, value, unpacked_q, k_cache, v_cache, k_scale, v_scale, q_fold_scale,
        num_heads, kv_num_heads, head_size, d, rope_max_pos, cache_capacity,
        past_seq_lens, cache_past_seq_lens, valid_seq_lens,
        cos_cache, sin_cache, rotary_dim, position_ids, interleaved, is_cache_bnsh, k_per_channel, v_per_channel,
        q_norm_weight, k_norm_weight, q_norm_epsilon, k_norm_epsilon, min_first_prompt_length, query_seqlens);
  } else if (head_size <= 256) {
    UnpackRoPEAppend<T, U, BIT_WIDTH, 256><<<grid, block, 0, stream>>>(
        packed_qkv, query, key, value, unpacked_q, k_cache, v_cache, k_scale, v_scale, q_fold_scale,
        num_heads, kv_num_heads, head_size, d, rope_max_pos, cache_capacity,
        past_seq_lens, cache_past_seq_lens, valid_seq_lens,
        cos_cache, sin_cache, rotary_dim, position_ids, interleaved, is_cache_bnsh, k_per_channel, v_per_channel,
        q_norm_weight, k_norm_weight, q_norm_epsilon, k_norm_epsilon, min_first_prompt_length, query_seqlens);
  } else if (head_size <= 512) {
    UnpackRoPEAppend<T, U, BIT_WIDTH, 512><<<grid, block, 0, stream>>>(
        packed_qkv, query, key, value, unpacked_q, k_cache, v_cache, k_scale, v_scale, q_fold_scale,
        num_heads, kv_num_heads, head_size, d, rope_max_pos, cache_capacity,
        past_seq_lens, cache_past_seq_lens, valid_seq_lens,
        cos_cache, sin_cache, rotary_dim, position_ids, interleaved, is_cache_bnsh, k_per_channel, v_per_channel,
        q_norm_weight, k_norm_weight, q_norm_epsilon, k_norm_epsilon, min_first_prompt_length, query_seqlens);
  } else {
    return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL, "Head size (", head_size, ") exceeds maximum supported MAX_HEAD_SIZE (512).");
  }
  return CUDA_CALL(cudaGetLastError());
}

// Public entry point to launch the Unpack+RoPE+Append kernel.
// Handles parameter validation, grid/block sizing, and type-based dispatching.
// Template parameters:
// - T: Query/Key/Value floating point type (half or __nv_bfloat16)
// - U: Cache element type (T for no quant, int8_t for INT8, uint8_t for INT4, __nv_fp8_e4m3 for FP8)
template <typename T, typename U>
Status LaunchUnpackRoPEAppend(
    const T* packed_qkv, const T* query, const T* key, const T* value,
    T* unpacked_q, U* k_cache, U* v_cache,
    const float* k_scale, const float* v_scale, const float* q_fold_scale,
    const int num_heads, const int kv_num_heads, const int head_size,
    const int sequence_length, const int batch_size,
    const int rope_max_pos, const int cache_capacity,
    const int* past_seq_lens, const int* cache_past_seq_lens,
    const T* cos_cache, const T* sin_cache,
    const int rotary_dim, const int64_t* position_ids, const bool interleaved,
    const bool is_cache_bnsh, const KVQuantizationType k_quant_type, const KVQuantizationType v_quant_type,
    const T* q_norm_weight, const T* k_norm_weight, const float q_norm_epsilon, const float k_norm_epsilon,
    cudaStream_t stream, const int max_threads_per_block,
    const int* valid_seq_lens = nullptr, const int min_first_prompt_length = 0,
    const int* query_seqlens = nullptr) {
  static_assert(std::is_same<T, typename onnxruntime::cuda::OrtToCudaType<T>::type>::value);
  static_assert(std::is_same<U, typename onnxruntime::cuda::OrtToCudaType<U>::type>::value);

  // A full-length (non-windowed) cache passes the same buffer for both; keep the call sites simple.
  if (cache_past_seq_lens == nullptr) {
    cache_past_seq_lens = past_seq_lens;
  }

  constexpr int elements_per_vector = sizeof(float4) / sizeof(T);

  if (head_size % elements_per_vector != 0) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL, "Head size must be divisible by vector size (16 bytes).");
  }

  if (rotary_dim > head_size) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL, "rotary_dim (", rotary_dim, ") cannot exceed head_size (", head_size, ").");
  }

  if (!interleaved && rotary_dim % 2 != 0) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL, "Non-interleaved RoPE requires even rotary_dim.");
  }

  const int total_heads = num_heads + 2 * kv_num_heads;
  const int d = total_heads * head_size;
  const int launch_heads = (unpacked_q == nullptr) ? (2 * kv_num_heads) : total_heads;

  const int threads_per_block = (head_size + elements_per_vector - 1) / elements_per_vector;
  if (threads_per_block > max_threads_per_block) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL, "Head size too large for current block configuration.");
  }

  if (launch_heads > 65535) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL, "Total heads (", launch_heads, ") exceeds CUDA grid limit (65535).");
  }
  if (batch_size > 65535) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL, "batch_size (", batch_size, ") exceeds CUDA grid limit (65535).");
  }

  const dim3 grid(sequence_length, launch_heads, batch_size);
  const dim3 block(threads_per_block);

  const bool k_per_channel = (k_quant_type == KVQuantizationType::PER_CHANNEL);
  const bool v_per_channel = (v_quant_type == KVQuantizationType::PER_CHANNEL);

  // Dispatch based on cache type U:
  // - std::is_same<T, U>: No quantization (BIT_WIDTH=16)
  // - std::is_same<U, int8_t> or FP8: 8-bit quantization (BIT_WIDTH=8)
  // - std::is_same<U, uint8_t>: 4-bit quantization (BIT_WIDTH=4)
  if constexpr (std::is_same<T, U>::value) {
    // No quantization: cache type same as input type
    return DispatchUnpackRoPEAppendHeadSize<T, U, 16>(
        grid, block, stream, packed_qkv, query, key, value, unpacked_q, k_cache, v_cache,
        k_scale, v_scale, q_fold_scale, num_heads, kv_num_heads, head_size, d, rope_max_pos, cache_capacity,
        past_seq_lens, cache_past_seq_lens, valid_seq_lens,
        cos_cache, sin_cache, rotary_dim, position_ids, interleaved, is_cache_bnsh, k_per_channel, v_per_channel,
        q_norm_weight, k_norm_weight, q_norm_epsilon, k_norm_epsilon, min_first_prompt_length, query_seqlens);
  } else if constexpr (std::is_same<U, int8_t>::value
#ifdef USE_FP8_KV_CACHE
                       || std::is_same<U, __nv_fp8_e4m3>::value
#endif
  ) {
    // INT8 or FP8 quantization (both 8-bit, distinguished inside kernel by type check)
    return DispatchUnpackRoPEAppendHeadSize<T, U, 8>(
        grid, block, stream, packed_qkv, query, key, value, unpacked_q, k_cache, v_cache,
        k_scale, v_scale, q_fold_scale, num_heads, kv_num_heads, head_size, d, rope_max_pos, cache_capacity,
        past_seq_lens, cache_past_seq_lens, valid_seq_lens,
        cos_cache, sin_cache, rotary_dim, position_ids, interleaved, is_cache_bnsh, k_per_channel, v_per_channel,
        q_norm_weight, k_norm_weight, q_norm_epsilon, k_norm_epsilon, min_first_prompt_length, query_seqlens);
#ifdef USE_INT4_KV_CACHE
  } else if constexpr (std::is_same<U, uint8_t>::value) {
    // INT4 quantization (packed 2 elements per byte)
    return DispatchUnpackRoPEAppendHeadSize<T, U, 4>(
        grid, block, stream, packed_qkv, query, key, value, unpacked_q, k_cache, v_cache,
        k_scale, v_scale, q_fold_scale, num_heads, kv_num_heads, head_size, d, rope_max_pos, cache_capacity,
        past_seq_lens, cache_past_seq_lens, valid_seq_lens,
        cos_cache, sin_cache, rotary_dim, position_ids, interleaved, is_cache_bnsh, k_per_channel, v_per_channel,
        q_norm_weight, k_norm_weight, q_norm_epsilon, k_norm_epsilon, min_first_prompt_length, query_seqlens);
#endif
  } else {
    return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL, "Unsupported cache type U for GQA quantization.");
  }
}

}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
