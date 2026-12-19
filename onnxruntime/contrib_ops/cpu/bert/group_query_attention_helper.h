// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <algorithm>
#include <limits>

#include "core/common/common.h"
#include "core/providers/common.h"
#include "contrib_ops/cpu/bert/attention_common.h"
#include "contrib_ops/cpu/bert/attention_parameters.h"

namespace onnxruntime {
namespace contrib {
namespace group_query_attention_helper {

struct FlashAttentionBlockSizes {
  int q_block_size;
  int kv_block_size;
};

inline FlashAttentionBlockSizes GetFlashAttentionBlockSizes(int l2_cache_size, int head_size) {
  // Unknown cache sizes must not collapse FlashAttention to 1x1 tiles. This is a tiling budget,
  // not a claim about the hardware cache topology.
  constexpr int kFallbackCacheBudget = 1024 * 1024;
  const int effective_l2_cache_size = l2_cache_size > 0 ? l2_cache_size : kFallbackCacheBudget;
  const int kv_block_size = std::max(
      effective_l2_cache_size / (static_cast<int>(sizeof(float)) * 4 * (head_size + head_size)), 1);
  return {std::min(kv_block_size, 2 * head_size), kv_block_size};
}

template <typename T>
Status Check_Q_K_V(const T* query, const T* key, const T* value, const int num_heads, const int kv_num_heads,
                   int& batch_size, int& sequence_length, int& kv_sequence_length,
                   int& q_hidden_size, int& kv_hidden_size, int& head_size) {
  const auto& query_dims = query->Shape().GetDims();
  if (query_dims.size() != 3) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT, "Input 'query' is expected to have 3 dimensions, got ",
                           query_dims.size());
  }
  batch_size = static_cast<int>(query_dims[0]);
  sequence_length = static_cast<int>(query_dims[1]);
  q_hidden_size = static_cast<int>(query_dims[2]);
  // query_seqlens uses a manual copy path that does not reshape-check the hidden size; truncating
  // the per-head width would make its strides inconsistent with the query buffer and can write past scratch.
  if (q_hidden_size % num_heads != 0) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                           "query hidden size must be divisible by num_heads. Got query hidden size % num_heads == ",
                           q_hidden_size % num_heads);
  }
  head_size = static_cast<int>(q_hidden_size) / num_heads;
  if (head_size % 8 != 0) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                           "head_size must be a multiple of 8. Got head_size % 8 == ",
                           head_size % 8);
  }
  if (value == nullptr) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                           "Input 'key' and 'value' shall be both present, or both absent in the case of packed qkv.");
  }
  const auto& key_dims = key->Shape().GetDims();
  if (key_dims.size() != 3) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT, "Input 'key' is expected to have 3 dimensions, got ",
                           key_dims.size());
  } else if (query_dims[0] != key_dims[0]) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                           "Input 'query' and 'key' shall have same dim 0 (batch size)");
  }
  kv_sequence_length = static_cast<int>(key_dims[1]);
  kv_hidden_size = static_cast<int>(key_dims[2]);
  if (kv_hidden_size % kv_num_heads != 0) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                           "kv_hidden_size must be a multiple of kv_num_heads. Got kv_hidden_size % kv_num_heads == ",
                           kv_hidden_size % kv_num_heads);
  } else if (kv_hidden_size / kv_num_heads != head_size) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                           "kv_hidden_size / kv_num_heads must be equal to head_size. Got kv_hidden_size / kv_num_heads == ",
                           kv_hidden_size / kv_num_heads);
  }
  const auto& value_dims = value->Shape().GetDims();
  if (value_dims.size() != 3) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT, "Input 'value' is expected to have 3 dimensions, got ",
                           value_dims.size());
  } else if (query_dims[0] != value_dims[0]) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                           "Input 'query' and 'value' shall have same dim 0 (batch size)");
  } else if (key_dims[1] != value_dims[1]) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                           "Input 'key' and 'value' shall have same dim 1 (sequence length)");
  } else if (value_dims[2] != kv_hidden_size) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT, "Input 'value' is expected to have same hidden size as key.");
  }
  return Status::OK();
}

template <typename T>
Status Check_QKV(const T* packed_qkv, const T* value, const int num_heads, const int kv_num_heads, int& batch_size,
                 int& sequence_length, int& q_hidden_size, int& kv_hidden_size, int& head_size) {
  const auto& packed_dims = packed_qkv->Shape().GetDims();
  if (packed_dims.size() != 3) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT, "Input 'query' is expected to have 3 dimensions, got ",
                           packed_dims.size());
  }
  batch_size = static_cast<int>(packed_dims[0]);
  sequence_length = static_cast<int>(packed_dims[1]);
  const int64_t packed_head_count = static_cast<int64_t>(num_heads) + 2LL * kv_num_heads;
  if (packed_dims[2] > std::numeric_limits<int>::max() || packed_dims[2] % packed_head_count != 0) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                           "Packed QKV width must fit in int and be divisible by the packed head count.");
  }
  head_size = static_cast<int>(packed_dims[2] / packed_head_count);
  // Check packed qkv
  if (head_size % 8 != 0) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                           "head_size must be a multiple of 8. Got head_size % 8 == ",
                           head_size % 8);
  }
  if (value != nullptr) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                           "Input 'key' and 'value' shall be both present, or both absent in the case of packed qkv.");
  }
  q_hidden_size = head_size * num_heads;
  kv_hidden_size = head_size * kv_num_heads;
  return Status::OK();
}

template <typename T>
Status CheckPast(const T* past_key, const T* past_value, int batch_size, int kv_num_heads, int head_size, int kv_cache_bit_width,
                 int& past_sequence_length, int kv_cache_extra_bits = 0) {
  const auto& past_key_dims = past_key->Shape().GetDims();
  const auto& past_value_dims = past_value->Shape().GetDims();

  if (past_key_dims.size() != 4) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                           "Input 'past_key' is expected to have 4 dimensions, got ",
                           past_key_dims.size());
  }
  if (past_value_dims.size() != 4) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                           "Input 'past_value' is expected to have 4 dimensions, got ",
                           past_value_dims.size());
  }

  if (past_key_dims[0] != batch_size) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                           "Input 'past_key' dimension 0 should be batch_size, got ",
                           past_key_dims[0]);
  }
  if (past_value_dims[0] != batch_size) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                           "Input 'past_value' dimension 0 should be batch_size, got ",
                           past_value_dims[0]);
  }

  if (past_key_dims[2] != past_value_dims[2]) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                           "BNSH Input 'past_key' and 'past_value' should have same dimension 2 (max sequence"
                           "length or past sequence length), got ",
                           past_key_dims[1]);
  }
  if (past_key_dims[1] != kv_num_heads) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                           "Input 'past_key' shall have kv_num_heads");
  }
  if (past_value_dims[1] != kv_num_heads) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                           "Input 'past_value' shall have kv_num_heads");
  }
  // We assume all sequence in past kv are right-padded to max or past sequence length
  past_sequence_length = static_cast<int>(past_key_dims[2]);

  // Compute expected KV cache head dimension from quantization parameters.
  // kv_cache_bit_width: bits per element (4 or 8). 0 means no quantization.
  // kv_cache_extra_bits: additional metadata bits per head
  // (e.g., 32bits for TurboQuant storing scale).
  int packed_head_size;
  if (kv_cache_bit_width == 0) {
    packed_head_size = head_size;
  } else {
    int bits_per_element = static_cast<int>(past_key->DataType()->Size()) * 8;
    packed_head_size = (head_size * kv_cache_bit_width + kv_cache_extra_bits) / bits_per_element;
  }
  if (past_key_dims[3] != packed_head_size) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                           "Input 'past_key' dimension 3 should match the packed KV head dimension, got ",
                           past_key_dims[3], " expected ", packed_head_size);
  }
  if (past_value_dims[3] != packed_head_size) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                           "Input 'past_value' dimension 3 should match the packed KV head dimension, got ",
                           past_value_dims[3], " expected ", packed_head_size);
  }
  return Status::OK();
}

template <typename T>
Status CheckRotaryCaches(const T* cos_cache, const T* sin_cache, int head_size, int total_sequence_length,
                         int& rotary_dim) {
  if (cos_cache->Shape() != sin_cache->Shape()) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                           "cos_cache and sin_cache must have the same shape. Got cos_cache shape ",
                           cos_cache->Shape(), " and sin_cache shape ", sin_cache->Shape(), ".");
  }

  const auto& cos_dims = cos_cache->Shape().GetDims();

  if (head_size % 16 != 0) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                           "head_size shall be a multiple of 16. Got head_size % 16 == ",
                           head_size % 16);
  }

  if (cos_dims[0] < total_sequence_length) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                           "cos_cache dimension 0 shall not be less than total_sequence_length.");
  }

  if (cos_dims[1] > (head_size / 16) * 8 || cos_dims[1] % 8 != 0) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                           "cos_cache dimension 1 must be <= head_size / 2 and a multiple of 8.");
  }

  rotary_dim = static_cast<int>(cos_dims[1] * 2);
  return Status::OK();
}

// Validates the optional query_seqlens input (right-padded query chunks, see the operator description).
// Shape and structural requirements are always checked. The per-entry values are checked only when
// they are readable on the host; an execution provider that reads them on the device (CUDA) clamps
// them instead.
template <typename T = Tensor>
Status CheckQuerySeqlens(const T* query_seqlens,
                         const T* seqlens_k,
                         int batch_size,
                         int sequence_length,
                         int kv_sequence_length,
                         bool has_past,
                         bool sliding_window_cache,
                         int past_sequence_length,
                         int cache_capacity,
                         bool is_total_seqlen_on_cpu,
                         int total_sequence_length) {
  const auto& dims = query_seqlens->Shape().GetDims();
  if (dims.size() != 1 || dims[0] != static_cast<int64_t>(batch_size)) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                           "query_seqlens must be a 1D tensor of shape (batch_size=", batch_size, "), got ",
                           query_seqlens->Shape(), ".");
  }
  if (!has_past) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                           "query_seqlens requires past_key and past_value to be present.");
  }
  if (kv_sequence_length != sequence_length) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                           "query_seqlens requires new key/value with kv_sequence_length == sequence_length. "
                           "Got sequence_length=",
                           sequence_length, ", kv_sequence_length=", kv_sequence_length, ".");
  }
  // A cache that is not windowed holds the whole padded chunk after the valid past tokens.
  if (!sliding_window_cache && sequence_length > cache_capacity) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                           "query_seqlens requires the KV cache capacity (", cache_capacity,
                           ") to hold a whole query chunk (sequence_length=", sequence_length, ").");
  }

  if (query_seqlens->Location().device.Type() != OrtDevice::CPU ||
      seqlens_k->Location().device.Type() != OrtDevice::CPU) {
    return Status::OK();
  }

  const int32_t* valid_lengths = query_seqlens->template Data<int32_t>();
  const int32_t* seqlens_k_data = seqlens_k->template Data<int32_t>();
  for (int b = 0; b < batch_size; ++b) {
    const int64_t total = static_cast<int64_t>(seqlens_k_data[b]) + 1;
    const int64_t valid = valid_lengths[b];
    if (total < 1) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                             "seqlens_k[", b, "] = ", seqlens_k_data[b], " must not be negative when query_seqlens is given.");
    }
    const int64_t max_valid = std::min<int64_t>(sequence_length, total);
    if (valid < 0 || valid > max_valid) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                             "query_seqlens[", b, "] = ", valid, " must be in [0, min(sequence_length, seqlens_k[", b,
                             "] + 1)] = [0, ", max_valid, "].");
    }
    if (is_total_seqlen_on_cpu && total > total_sequence_length) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                             "seqlens_k[", b, "] + 1 = ", total, " exceeds total_sequence_length (",
                             total_sequence_length, ") when query_seqlens is given.");
    }
    // The cached tokens come from past_key/past_value; a windowed cache keeps only its most recent ones.
    if (!sliding_window_cache && total - valid > past_sequence_length) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                             "query_seqlens[", b, "] = ", valid, " leaves ", total - valid,
                             " cached tokens, but past_key and past_value hold only ", past_sequence_length, " rows.");
    }
    if (!sliding_window_cache && total - valid + sequence_length > cache_capacity) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                             "query_seqlens[", b, "] = ", valid, " leaves ", total - valid,
                             " cached tokens, and the padded chunk of ", sequence_length,
                             " tokens does not fit in the KV cache capacity (", cache_capacity, ").");
    }
  }
  return Status::OK();
}

template <typename T = Tensor>
Status CheckInputs(const T* query,
                   const T* key,
                   const T* value,
                   const T* past_key,
                   const T* past_value,
                   const T* cos_cache,
                   const T* sin_cache,
                   void* parameters,
                   int num_heads,
                   int kv_num_heads,
                   const T* seqlens_k,
                   const T* total_seqlen,
                   float scale,
                   float softcap,
                   int kv_cache_bit_width,
                   int max_threads_per_block = 0,
                   int kv_cache_extra_bits = 0,
                   bool sliding_window_cache = false,
                   int local_window_size = -1,
                   const T* query_seqlens = nullptr) {
  if (max_threads_per_block > 0 && num_heads > max_threads_per_block) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT, "num_heads should be no larger than ", max_threads_per_block);
  }
  // Note: Here S* is seqlen_past_kv_cache, S+ is seqlen_present_kv_cache
  //     past_key                   : (B, N_k, S*, H) or (B, N_k, S+, H) or nullptr
  //     past_value                 : (B, N_k, S*, H) or (B, N_k, S+, H) or nullptr
  // no packing for q/k/v:
  //     query            (Q)       : (B, S, D) or (B, S, (D_q + 2 D_kv))
  //     key              (K)       : (B, S, D_kv) or nullptr
  //     value            (V)       : (B, S, D_kv) or nullptr

  AttentionQkvFormat qkv_format = Q_K_V_BSNH;
  AttentionQkvFormat past_kv_format = Q_K_V_BNSH;

  if (num_heads % kv_num_heads != 0) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                           "num_heads must be a multiple of kv_num_heads. Got num_heads % kv_num_heads == ",
                           num_heads % kv_num_heads);
  }

  if (kv_cache_bit_width != 0 && kv_cache_bit_width != 4 && kv_cache_bit_width != 8) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                           "kv_cache_bit_width must be 0, 4 or 8. Got kv_cache_bit_width == ", kv_cache_bit_width);
  }

  int batch_size = 0;
  int sequence_length = 0;
  int kv_sequence_length = 0;
  int q_hidden_size = 0;
  int kv_hidden_size = 0;
  int head_size = 0;
  const bool is_packed_qkv = (key == nullptr);
  if (!is_packed_qkv) {
    ORT_RETURN_IF_ERROR(Check_Q_K_V(query, key, value, num_heads, kv_num_heads, batch_size, sequence_length,
                                    kv_sequence_length, q_hidden_size, kv_hidden_size, head_size));
  } else {
    qkv_format = QKV_BS3NH;
    ORT_RETURN_IF_ERROR(Check_QKV(query, value, num_heads, kv_num_heads, batch_size, sequence_length, q_hidden_size,
                                  kv_hidden_size, head_size));
    kv_sequence_length = sequence_length;
  }

  if (kv_cache_extra_bits != 0 && kv_cache_bit_width == 0) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                           "kv_cache_extra_bits requires kv_cache_bit_width to be non-zero.");
  }

  // Check past-present KV
  int32_t past_sequence_length = 0;
  if (past_key != nullptr && past_value != nullptr) {
    ORT_RETURN_IF_ERROR(CheckPast(past_key, past_value, batch_size, kv_num_heads, head_size, kv_cache_bit_width, past_sequence_length, kv_cache_extra_bits));
    // When past KV exists, Q and K/V must have the same sequence length,
    // UNLESS kv_sequence_length is 0 (shared KV: new K/V are empty, past buffer
    // already contains the full shared KV cache — no append needed).
    if (kv_sequence_length != sequence_length && kv_sequence_length != 0) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                             "query and key must have the same sequence length when past_key is provided, "
                             "or key sequence length must be 0 for shared KV (no new KV to append). "
                             "Got sequence_length=",
                             sequence_length, ", kv_sequence_length=", kv_sequence_length);
    }
  } else if (past_key != nullptr || past_value != nullptr) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                           "Input 'past_key' and 'past_value' shall be both present or both absent.");
  } else if (kv_sequence_length != sequence_length) {
    // Without past KV, Q and K/V must have the same sequence length.
    // Cross-attention (different Q/KV lengths) is not supported by GQA.
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                           "query and key must have the same sequence length when past_key is not provided. "
                           "Got sequence_length=",
                           sequence_length, ", kv_sequence_length=", kv_sequence_length);
  }

  // Spec requires 1D shape (batch_size), but older model builders may add unit
  // dimensions (e.g. [B, 1] instead of [B]). Allow shapes where each dim is 1 or batch_size.
  if (seqlens_k->Shape().NumDimensions() == 0) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                           "seqlens_k must be at least 1D, got scalar.");
  }
  const auto& seqlens_k_dim = seqlens_k->Shape().GetDims();
  if (seqlens_k->Shape().Size() != static_cast<int64_t>(batch_size)) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                           "seqlens_k must have batch_size (", batch_size, ") elements, got ",
                           seqlens_k->Shape().Size(), ".");
  }
  for (size_t i = 0; i < seqlens_k_dim.size(); ++i) {
    if (seqlens_k_dim[i] != 1 && seqlens_k_dim[i] != static_cast<int64_t>(batch_size)) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                             "seqlens_k has unexpected shape. Each dimension must be 1 or batch_size (",
                             batch_size, "), got dim[", i, "] = ", seqlens_k_dim[i], ".");
    }
  }

  if (!onnxruntime::IsScalarOr1ElementVector(total_seqlen)) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                           "total_sequence_length tensor must be of one element.");
  }

  // A value on the device itself cannot be read here (WebGPU under graph capture), so validation is skipped. One
  // copied from a device node sits in host-accessible memory, and the planner waits for that copy before this kernel.
  const bool is_total_seqlen_on_cpu = total_seqlen->Location().device.UsesCpuMemory();
  int total_sequence_length = is_total_seqlen_on_cpu ? *((*total_seqlen).template Data<int32_t>()) : 0;
  if (is_total_seqlen_on_cpu && total_sequence_length <= 0) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                           "total_sequence_length must be positive, got ", total_sequence_length, ".");
  }

  if (is_total_seqlen_on_cpu && !sliding_window_cache) {
    if (total_sequence_length < kv_sequence_length) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                             "total_sequence_length must be at least kv_sequence_length for a non-sliding cache. Got ",
                             total_sequence_length, " and ", kv_sequence_length, ".");
    }
    // With query_seqlens, total_sequence_length is only an upper bound, so a growing cache is not tied to
    // past_sequence_length + kv_sequence_length; CheckQuerySeqlens checks every entry against the real bounds.
    if (query_seqlens == nullptr && total_sequence_length > past_sequence_length &&
        total_sequence_length - kv_sequence_length != past_sequence_length) {
      return ORT_MAKE_STATUS(
          ONNXRUNTIME, INVALID_ARGUMENT,
          "total_sequence_length must equal past_sequence_length + kv_sequence_length for a dynamic cache, or be "
          "no greater than past_sequence_length for a static cache. Got total_sequence_length=",
          total_sequence_length, ", past_sequence_length=", past_sequence_length,
          ", kv_sequence_length=", kv_sequence_length, ".");
    }
  }

  int present_sequence_length = std::max(total_sequence_length, past_sequence_length);

  // Windowed KV cache: the bound past/present buffer *is* the capacity C, which is intentionally
  // smaller than total_sequence_length. The op keeps only the min(T, C) most recent tokens, so the
  // present tensor must keep the buffer's own sequence dimension instead of growing to T.
  int kv_cache_capacity = 0;
  if (sliding_window_cache) {
    if (local_window_size <= 0) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                             "sliding_window_cache=1 requires local_window_size > 0.");
    }
    if (past_key == nullptr || past_value == nullptr) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                             "sliding_window_cache=1 requires past_key and past_value to be present.");
    }
    if (kv_sequence_length == 0) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                             "sliding_window_cache=1 is not supported when kv_sequence_length == 0 (shared KV).");
    }

    // The windowed-cache compaction/staging kernels copy raw KV rows using 16-byte vectors.
    // Enforce an aligned row size so sliding_window_cache fails with a clear INVALID_ARGUMENT.
    if (kv_cache_bit_width == 8 && (head_size % 16) != 0) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                             "sliding_window_cache: head_size (", head_size,
                             ") must be a multiple of 16 for an 8-bit KV cache.");
    }
    if (kv_cache_bit_width == 4 && (head_size % 32) != 0) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                             "sliding_window_cache: head_size (", head_size,
                             ") must be a multiple of 32 for a 4-bit KV cache.");
    }

    kv_cache_capacity = past_sequence_length;
    present_sequence_length = past_sequence_length;

    // The cache must be able to hold the whole window; everything older is unreachable anyway.
    // There is deliberately no requirement involving sequence_length: a multi-token step runs
    // against a longer staging buffer, so it never has to fit into C.
    if (kv_cache_capacity < local_window_size) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                             "sliding_window_cache: KV cache capacity (", kv_cache_capacity,
                             ") must be at least local_window_size (", local_window_size, ").");
    }
  }

  int rotary_max_position = 0;
  int rotary_dim = 0;
  if (cos_cache != nullptr && sin_cache != nullptr) {
    ORT_RETURN_IF_ERROR(CheckRotaryCaches(cos_cache, sin_cache, head_size, total_sequence_length, rotary_dim));
    rotary_max_position = static_cast<int>(cos_cache->Shape().GetDims()[0]);

    // Validate seqlens_k against rotary cache size when rotary embeddings are enabled.
    // This prevents OOB access when deriving position IDs from seqlens_k during rotary embedding.
    const bool is_seqlens_k_on_cpu = (seqlens_k->Location().device.Type() == OrtDevice::CPU);
    if (is_seqlens_k_on_cpu) {
      const int64_t rotary_cache_max_seq = cos_cache->Shape().GetDims()[0];
      const int32_t* seqlens_k_data = seqlens_k->template Data<int32_t>();
      for (int b = 0; b < batch_size; b++) {
        if (seqlens_k_data[b] < 0 || static_cast<int64_t>(seqlens_k_data[b]) >= rotary_cache_max_seq) {
          return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                                 "seqlens_k[", b, "] = ", seqlens_k_data[b],
                                 " is out of range for rotary cache dimension 0 (", rotary_cache_max_seq, ")");
        }
      }
    }
  } else if (cos_cache != nullptr || sin_cache != nullptr) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                           "Input 'cos_cache' and 'sin_cache' shall be both present or both absent.");
  }

  // Skip prompt type detection when total_seqlen is on GPU (graph capture mode)
  bool is_subsequent_prompt = false;
  bool is_first_prompt = false;
  if (query_seqlens != nullptr) {
    ORT_RETURN_IF_ERROR(CheckQuerySeqlens(query_seqlens, seqlens_k, batch_size, sequence_length, kv_sequence_length,
                                          past_key != nullptr && past_value != nullptr, sliding_window_cache,
                                          past_sequence_length, present_sequence_length, is_total_seqlen_on_cpu,
                                          total_sequence_length));
  }

  if (query_seqlens != nullptr) {
    // The explicit lengths define the past length of every entry, so total_sequence_length (an upper
    // bound here) must not be used to tell a first prompt from a later chunk.
    is_subsequent_prompt = true;
  } else if (is_total_seqlen_on_cpu) {
    if (sequence_length > 1 && sequence_length != total_sequence_length) {
      if (batch_size != 1) {
        return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                               "batch_size must be 1 when sequence_length > 1 and past context is given.");
      }
      is_subsequent_prompt = true;
    }

    is_first_prompt = (sequence_length == total_sequence_length);
    if (!is_subsequent_prompt && !is_first_prompt && sequence_length != 1) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                             "sequence_length shall be 1 when it is not prompt.");
    }
  }

  if (parameters != nullptr) {
    GroupQueryAttentionParameters* output_parameters = reinterpret_cast<GroupQueryAttentionParameters*>(parameters);
    output_parameters->batch_size = batch_size;
    output_parameters->sequence_length = sequence_length;                  // sequence length of Q
    output_parameters->kv_sequence_length = kv_sequence_length;            // sequence length of K/V inputs
    output_parameters->seqlen_past_kv_cache = past_sequence_length;        // max sequence length of past kv tensors
    output_parameters->seqlen_present_kv_cache = present_sequence_length;  // max sequence length of present kv tensors
    output_parameters->total_sequence_length = total_sequence_length;      // total sequence length
    output_parameters->hidden_size = q_hidden_size;
    output_parameters->num_heads = num_heads;
    output_parameters->head_size = head_size;
    output_parameters->kv_hidden_size = kv_hidden_size;
    output_parameters->kv_num_heads = kv_num_heads;
    output_parameters->rotary_dim = rotary_dim;
    output_parameters->rotary_max_position = rotary_max_position;
    output_parameters->is_windowed_kv_cache = sliding_window_cache;
    output_parameters->kv_cache_capacity = kv_cache_capacity;
    output_parameters->kv_cache_real_capacity = kv_cache_capacity;
    output_parameters->is_packed_qkv = is_packed_qkv;
    output_parameters->is_unidirectional = true;
    output_parameters->is_subsequent_prompt = is_subsequent_prompt;
    output_parameters->is_first_prompt = is_first_prompt;
    output_parameters->scale = scale;
    output_parameters->softcap = softcap;
    output_parameters->qkv_format = qkv_format;
    output_parameters->past_kv_format = past_kv_format;
  }

  return Status::OK();
}

template <typename T = Tensor>
Status CheckCustomAttentionInputs(const T* position_ids,
                                  const T* attention_bias,
                                  const T* head_sink,
                                  const GroupQueryAttentionParameters& parameters,
                                  bool support_windowed_attention_bias = false) {
  if (position_ids != nullptr) {
    const auto& pos_ids_shape = position_ids->Shape();
    if (pos_ids_shape[0] != parameters.batch_size) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                             "position_ids dimension 0 must be equal to the batch size, got ", pos_ids_shape[0]);
    }

    if (pos_ids_shape[1] < parameters.sequence_length) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                             "position_ids dimension 1 must be at least sequence length, got ", pos_ids_shape[1]);
    }
  }

  if (attention_bias != nullptr) {
    if (parameters.is_windowed_kv_cache && !support_windowed_attention_bias) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, NOT_IMPLEMENTED,
                             "attention_bias with sliding_window_cache is not implemented in GroupQueryAttention.");
    }

    const auto& attn_bias_shape = attention_bias->Shape();
    // TensorShape::operator[] is unchecked — validate the rank before indexing dims.
    if (attn_bias_shape.NumDimensions() != 4) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                             "attention_bias must be a 4D tensor, got ", attn_bias_shape.NumDimensions(),
                             " dimensions");
    }
    if ((attn_bias_shape[0] != parameters.batch_size) && (attn_bias_shape[0] != 1)) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                             "attention_bias dimension 0 must be equal to the batch size or 1, got ", attn_bias_shape[0]);
    }

    if ((attn_bias_shape[1] != parameters.num_heads) && (attn_bias_shape[1] != 1)) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                             "attention_bias dimension 1 must be equal to the num heads or 1, got ", attn_bias_shape[1]);
    }

    if (attn_bias_shape[2] != parameters.sequence_length) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                             "attention_bias dimension 2 must be equal to the sequence length, got ", attn_bias_shape[2]);
    }

    if (attn_bias_shape[3] != parameters.total_sequence_length) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                             "attention_bias dimension 3 must be equal to total_sequence_length, got ", attn_bias_shape[3]);
    }
  }

  if (head_sink != nullptr) {
    const auto& head_sink_shape = head_sink->Shape();
    if (head_sink_shape.NumDimensions() != 1) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT, "head_sink must be a 1D tensor");
    }

    if (head_sink_shape[0] != parameters.num_heads) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                             "head_sink dimension 0 must be equal to the num heads, got ", head_sink_shape[0]);
    }
  }

  return Status::OK();
}

template <typename T = Tensor>
Status CheckOutputs(const T* output_qk, int qk_output) {
  const bool is_valid_qk_output = qk_output == static_cast<int>(QKOutputType::NO_OUTPUT) ||
                                  qk_output == static_cast<int>(QKOutputType::BEFORE_SOFTMAX) ||
                                  qk_output == static_cast<int>(QKOutputType::AFTER_SOFTMAX);
  if (!is_valid_qk_output) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT, "qk_output attribute received unsupported value ", qk_output);
  }

  if (qk_output != static_cast<int>(QKOutputType::NO_OUTPUT) && output_qk == nullptr) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                           "qk_output attribute was configured but output buffer was not provided");
  }

  return Status::OK();
}

inline Status CheckNoQKOutput(int num_outputs, int qk_output) {
  if (num_outputs > 3) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                           "output_qk optional output is not supported");
  }

  if (qk_output != static_cast<int>(QKOutputType::NO_OUTPUT)) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                           "qk_output attribute is not supported");
  }

  return Status::OK();
}

}  // namespace group_query_attention_helper
}  // namespace contrib
}  // namespace onnxruntime
