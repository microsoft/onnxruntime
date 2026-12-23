// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <initializer_list>
#include <limits>

#include "core/common/common.h"
#include "core/common/safeint.h"
#include "core/providers/common.h"
#include "contrib_ops/cpu/bert/attention_common.h"
#include "contrib_ops/cpu/bert/attention_parameters.h"

namespace onnxruntime {
namespace contrib {
namespace sparse_attention_helper {

inline bool ProductExceedsInt32Max(std::initializer_list<int64_t> factors) {
  int32_t product = 1;
  for (int64_t factor : factors) {
    int32_t next_product;
    if (factor < 0 || !SafeMultiply(product, factor, next_product)) return true;
    product = next_product;
  }
  return false;
}

inline Status ValidateAttributes(const SparseAttentionParameters& parameters) {
  const int num_heads = parameters.num_heads;
  const int kv_num_heads = parameters.kv_num_heads;

  if (!(num_heads > 0 && kv_num_heads > 0 && num_heads % kv_num_heads == 0)) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                           "num_heads must be positive and divisible by positive kv_num_heads");
  }
  if (static_cast<int64_t>(num_heads) + 2 * static_cast<int64_t>(kv_num_heads) >
      std::numeric_limits<int>::max()) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                           "num_heads + 2 * kv_num_heads must fit in int32");
  }
  if (parameters.sparse_block_size != 16 && parameters.sparse_block_size != 32 &&
      parameters.sparse_block_size != 64 && parameters.sparse_block_size != 128) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                           "sparse_block_size must be 16, 32, 64, or 128");
  }

  return Status::OK();
}

inline Status CheckInputs(void* params,
                          const Tensor* query,
                          const Tensor* key,
                          const Tensor* value,
                          const Tensor* past_key,
                          const Tensor* past_value,
                          const Tensor* cos_cache,
                          const Tensor* sin_cache,
                          const Tensor* block_row_indices,
                          const Tensor* block_col_indices,
                          const Tensor* total_key_lengths,
                          const Tensor* total_seq_len) {
  // No packing for q/k/v:
  //   query                (batch_size, sequence_length, num_heads * head_size)
  //   key                  (batch_size, kv_sequence_length, kv_num_heads * head_size)
  //   value                (batch_size, kv_sequence_length, kv_num_heads * head_size)
  // Packed q/k/v:
  //   query                (batch_size, sequence_length, (num_heads + 2 * kv_num_heads) * head_size)
  //   key                  nullptr
  //   value                nullptr
  // Shape for other inputs:
  //   past_key             (batch_size, kv_num_heads, max_cache_sequence_length, head_size)
  //   past_value           (batch_size, kv_num_heads, max_cache_sequence_length, head_size)
  //   block_row_indices    (num_layout, max_blocks + 1), where max_blocks = max_sequence_length / sparse_block_size
  //   block_col_indices    (num_layout, max_nnz)
  //   total_key_lengths    (batch_size)
  //   total_seq_len        (1)
  //   cos_cache            (max_rotary_sequence_length, rotary_dim / 2) when do_rotary is true.
  //   sin_cache            (max_rotary_sequence_length, rotary_dim / 2) when do_rotary is true.

  assert(params != nullptr);
  SparseAttentionParameters* parameters = reinterpret_cast<SparseAttentionParameters*>(params);

  // The following parameters shall be set by parsing node attributes before calling CheckInputs.
  const int num_heads = parameters->num_heads;
  const int kv_num_heads = parameters->kv_num_heads;
  const bool do_rotary = parameters->do_rotary;

  ORT_RETURN_IF_ERROR(ValidateAttributes(*parameters));

  constexpr bool is_past_bsnh = false;
  const bool is_packed_qkv = key == nullptr;

  const auto& query_dims = query->Shape().GetDims();
  if (query_dims.size() != 3) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT, "Input 'query' is expected to have 3 dimensions, got ",
                           query_dims.size());
  }

  for (int64_t dim : query_dims) {
    if (dim <= 0 || dim > std::numeric_limits<int>::max()) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                             "query dimensions must be positive and fit in int32");
    }
  }

  int batch_size = static_cast<int>(query_dims[0]);
  int sequence_length = static_cast<int>(query_dims[1]);
  int q_hidden_size = static_cast<int>(query_dims[2]);

  int head_size = 0;
  int kv_hidden_size = 0;
  if (!is_packed_qkv) {
    // Check key and value when not packed
    if (q_hidden_size % num_heads != 0) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                             "query hidden size must be divisible by num_heads");
    }
    head_size = static_cast<int>(q_hidden_size) / num_heads;
    if (head_size % 8 != 0) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                             "head_size must be a multiple of 8. Got head_size = ",
                             head_size);
    }
    if (value == nullptr) {
      return ORT_MAKE_STATUS(
          ONNXRUNTIME, INVALID_ARGUMENT,
          "Input 'key' and 'value' shall be both present, or both absent in the case of packed qkv.");
    }
    const auto& key_dims = key->Shape().GetDims();
    if (key_dims.size() != 3) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT, "Input 'key' is expected to have 3 dimensions, got ",
                             key_dims.size());
    }

    if (query_dims[0] != key_dims[0]) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                             "Input 'query' and 'key' shall have same dim 0 (batch size)");
    }
    if (query_dims[1] != key_dims[1]) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                             "Input 'query' and 'key' shall have same dim 1 (sequence length)");
    }

    if (key_dims[2] != static_cast<int64_t>(kv_num_heads) * head_size) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                             "key hidden size must equal kv_num_heads * head_size");
    }
    kv_hidden_size = static_cast<int>(key_dims[2]);

    if (key->Shape() != value->Shape()) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                             "Input 'key' and 'value' shall have same shape");
    }
  } else {
    // packed qkv
    if (static_cast<int>(q_hidden_size) % (num_heads + 2 * kv_num_heads) != 0) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                             "packed qkv hidden size= ", q_hidden_size, " does not match num_heads and kv_num_heads",
                             num_heads, kv_num_heads);
    }

    head_size = static_cast<int>(q_hidden_size) / (num_heads + 2 * kv_num_heads);
    if (head_size % 8 != 0) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                             "head_size must be a multiple of 8. Got head_size = ", head_size);
    }

    if (value != nullptr) {
      return ORT_MAKE_STATUS(
          ONNXRUNTIME, INVALID_ARGUMENT,
          "Input 'key' and 'value' shall be both present, or both absent in the case of packed qkv.");
    }

    q_hidden_size = head_size * num_heads;
    kv_hidden_size = head_size * kv_num_heads;
  }

  if (head_size <= 0) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT, "head_size must be positive");
  }

  if (!onnxruntime::IsScalarOr1ElementVector(total_seq_len)) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                           "total_sequence_length tensor must be of one element.");
  }
  int total_sequence_length = *((*total_seq_len).template Data<int32_t>());
  if (total_sequence_length < sequence_length) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                           "total_sequence_length must be no less than sequence_length");
  }

  // Check block_row_indices
  const auto& block_row_indices_dim = block_row_indices->Shape().GetDims();
  if (!(block_row_indices_dim.size() == 2 &&
        block_row_indices_dim[0] > 0 &&
        block_row_indices_dim[1] > 1 &&
        block_row_indices_dim[1] <= std::numeric_limits<int>::max() &&
        (static_cast<int64_t>(num_heads) % block_row_indices_dim[0] == 0L))) {
    return ORT_MAKE_STATUS(
        ONNXRUNTIME, INVALID_ARGUMENT,
        "block_row_indices must have shape (num_layout, max_blocks + 1) where num_heads is divisible by num_layout.");
  }
  int max_blocks = static_cast<int>(block_row_indices_dim[1]) - 1;

  // Check block_col_indices
  const auto& block_col_indices_dim = block_col_indices->Shape().GetDims();
  if (!(block_col_indices_dim.size() == 2 &&
        block_col_indices_dim[0] == block_row_indices_dim[0] &&
        block_col_indices_dim[1] <= std::numeric_limits<int>::max() &&
        block_col_indices_dim[1] <= static_cast<int64_t>(max_blocks) * max_blocks)) {
    return ORT_MAKE_STATUS(
        ONNXRUNTIME, INVALID_ARGUMENT,
        "block_col_indices must have shape (num_layout, max_nnz), "
        "where max_nnz <= max_blocks * max_blocks.");
  }

  int max_sequence_length;
  if (!SafeMultiply(max_blocks, parameters->sparse_block_size, max_sequence_length)) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                           "max_blocks * sparse_block_size must fit in int32");
  }
  if (ProductExceedsInt32Max({block_row_indices_dim[0], block_row_indices_dim[1]}) ||
      ProductExceedsInt32Max({block_col_indices_dim[0], block_col_indices_dim[1]})) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT, "CSR tensor sizes must fit in int32");
  }
  if (max_sequence_length < total_sequence_length) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                           "max_sequence_length should be no less than total_sequence_length:",
                           total_sequence_length,
                           ", max_sequence_length deduced from block_row_indices:", max_sequence_length);
  }

  // Check kv cache
  if (past_key == nullptr || past_value == nullptr) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT, "past_key and past_value must be provided");
  }
  if (past_key->Shape() != past_value->Shape()) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                           "Input 'past_key' and 'past_value' shall have same shape");
  }

  const auto& past_key_dims = past_key->Shape().GetDims();
  if (past_key_dims.size() != 4) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                           "Input 'past_key' is expected to have 4 dimensions, got ",
                           past_key_dims.size());
  }

  if (past_key_dims[0] != batch_size) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                           "Input 'past_key' dimension 0 should be batch_size ", batch_size, ", got ",
                           past_key_dims[0]);
  }

  if (past_key_dims[is_past_bsnh ? 2 : 1] != kv_num_heads) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT, "Input 'past_key' shall have kv_num_heads");
  }

  if (past_key_dims[is_past_bsnh ? 1 : 2] > std::numeric_limits<int>::max()) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT, "max_cache_sequence_length must fit in int32");
  }
  int max_cache_sequence_length = static_cast<int>(past_key_dims[is_past_bsnh ? 1 : 2]);
  if (max_cache_sequence_length < total_sequence_length) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                           "max_cache_sequence_length should be no less than total_sequence_length:",
                           total_sequence_length,
                           ", max_cache_sequence_length:", max_cache_sequence_length);
  }

  if (past_key_dims[3] != head_size) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                           "Input 'past_key' dimension 3 should be same as head_size, got ",
                           past_key_dims[3]);
  }

  // Check the shape of total_key_sequence_lengths.
  const auto& k_len_dim = total_key_lengths->Shape().GetDims();
  if (k_len_dim.size() != 1 || k_len_dim[0] != batch_size) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                           "key_total_sequence_lengths must have shape (batch_size).");
  }

  int rotary_dim = 0;
  int max_rotary_sequence_length = 0;
  if (do_rotary) {
    if (cos_cache == nullptr || sin_cache == nullptr) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                             "cos_cache and sin_cache must be passed to SparseAttention when do_rotary = 1");
    }

    const auto& cos_dims = cos_cache->Shape().GetDims();
    const auto& sin_dims = sin_cache->Shape().GetDims();
    if (cos_dims.size() != 2 || sin_dims.size() != 2) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                             "cos_cache and sin_cache must have 2 dimensions");
    }

    if (head_size % 16 != 0) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                             "head_size shall be a multiple of 16. Got head_size = ",
                             head_size);
    }
    if (cos_dims[0] != sin_dims[0]) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                             "cos_cache and sin_cache dimension 0 should be same size.");
    }

    if (cos_dims[0] > std::numeric_limits<int>::max()) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                             "max_rotary_sequence_length must fit in int32");
    }
    max_rotary_sequence_length = static_cast<int>(cos_dims[0]);
    if (max_rotary_sequence_length < total_sequence_length) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                             "max_rotary_sequence_length should be no less than total_sequence_length:",
                             total_sequence_length,
                             ", max_rotary_sequence_length:", max_rotary_sequence_length);
    }

    if (cos_dims[1] <= 0 || cos_dims[1] > (head_size / 16) * 8 || cos_dims[1] % 8 != 0) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                             "cos_cache dimension 1 must be positive, <= head_size / 2 and a multiple of 8.");
    }
    if (sin_dims[1] <= 0 || sin_dims[1] > (head_size / 16) * 8 || sin_dims[1] % 8 != 0) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                             "sin_cache dimension 1 must be positive, <= head_size / 2 and a multiple of 8.");
    }
    if (cos_dims[1] != sin_dims[1]) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                             "cos_cache and sin_cache dimension 1 must be the same.");
    }
    rotary_dim = static_cast<int>(cos_dims[1] * 2);
  }

  parameters->batch_size = batch_size;
  parameters->sequence_length = sequence_length;
  parameters->total_sequence_length = total_sequence_length;
  parameters->max_sequence_length = max_sequence_length;
  parameters->max_cache_sequence_length = max_cache_sequence_length;
  parameters->max_rotary_sequence_length = max_rotary_sequence_length;
  parameters->hidden_size = q_hidden_size;
  parameters->head_size = head_size;
  parameters->kv_hidden_size = kv_hidden_size;
  parameters->rotary_dim = rotary_dim;
  parameters->is_packed_qkv = is_packed_qkv;
  parameters->num_sparse_layout = static_cast<int>(block_row_indices_dim[0]);
  parameters->stride_row_indices = static_cast<int>(block_row_indices_dim[1]);
  parameters->stride_col_indices = static_cast<int>(block_col_indices_dim[1]);

  // Buffer sizes and kernel strides are computed as products of these dimensions, and the Triton kernels
  // take 32-bit strides. Reject shapes whose products do not fit in int32 so that the sizes and offsets
  // derived from them cannot wrap.
  if (ProductExceedsInt32Max({batch_size, sequence_length,
                              static_cast<int64_t>(num_heads) + 2 * static_cast<int64_t>(kv_num_heads), head_size})) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                           "batch_size * sequence_length * (num_heads + 2 * kv_num_heads) * head_size shall not "
                           "exceed int32 max");
  }

  if (ProductExceedsInt32Max({batch_size, kv_num_heads, max_cache_sequence_length, head_size})) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                           "batch_size * kv_num_heads * max_cache_sequence_length * head_size shall not exceed "
                           "int32 max");
  }

  return Status::OK();
}

}  // namespace sparse_attention_helper
}  // namespace contrib
}  // namespace onnxruntime
