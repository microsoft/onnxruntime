// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once
#include "core/common/safeint.h"
#include "core/providers/cpu/llm/attention_parameters.h"
#include "core/util/shape_checker.h"

namespace onnxruntime {
namespace attention_helper {

inline Status ComputeOutputShapeForAttention(
    const Tensor* Q,
    const Tensor* K,
    const Tensor* V,
    const Tensor* attn_mask,
    const Tensor* past_key,
    const Tensor* past_value,
    const Tensor* nonpad_kv_seqlen,
    bool is_causal,
    float softcap,
    int softmax_precision,
    QKMatMulOutputMode qk_matmul_output_mode,
    int kv_num_heads,
    int q_num_heads,
    float scale,
    AttentionParameters& parameters,
    TensorShape& y_shape,
    TensorShape& present_key_shape,
    TensorShape& present_value_shape,
    TensorShape& output_qk_shape,
    bool skip_nonpad_data_validation = false,
    bool allow_q_sequence_broadcast = false) {
  ORT_ENFORCE(Q != nullptr && K != nullptr && V != nullptr,
              "Q, K, and V inputs must not be null");
  int q_dims = onnxruntime::narrow<int>(Q->Shape().NumDimensions());
  int k_dims = onnxruntime::narrow<int>(K->Shape().NumDimensions());
  int v_dims = onnxruntime::narrow<int>(V->Shape().NumDimensions());
  ORT_ENFORCE(q_dims == 3 || q_dims == 4, "Q must be a 3D or 4D tensor");
  ORT_ENFORCE(q_dims == k_dims, "Q and K must have the same rank.");
  ORT_ENFORCE(q_dims == v_dims, "Q and V must have the same rank.");

  ORT_ENFORCE((past_key == nullptr) == (past_value == nullptr), "past_key and past_value must be both null or both not null");
  ORT_ENFORCE(Q->Shape()[0] == K->Shape()[0], "inconsistent batch_size (between Q and K)");
  ORT_ENFORCE(Q->Shape()[0] == V->Shape()[0], "inconsistent batch_size (between Q and V)");
  ORT_ENFORCE(past_key == nullptr || Q->Shape()[0] == past_key->Shape()[0], "inconsistent batch_size (between Q and past_key)");
  ORT_ENFORCE(past_value == nullptr || Q->Shape()[0] == past_value->Shape()[0], "inconsistent batch_size (between Q and past_value)");
  ORT_ENFORCE(past_value == nullptr || past_value->Shape()[2] == past_key->Shape()[2], "inconsistent past_sequence_length (between past_key and past_value)");

  parameters.is_causal = is_causal;
  parameters.softcap = softcap;
  parameters.softmax_precision = softmax_precision;
  parameters.qk_matmul_output_mode = qk_matmul_output_mode;         // output mode for Q*K matmul
  parameters.batch_size = onnxruntime::narrow<int>(Q->Shape()[0]);  // Q.shape[0], K.shape[0], V.shape[0] (4D)

  ORT_ENFORCE(parameters.batch_size > 0, "Batch size must be greater than 0");
  ORT_ENFORCE(attn_mask == nullptr || (attn_mask->Shape().NumDimensions() >= 2 && attn_mask->Shape().NumDimensions() <= 4), "attn_mask must be 2D or 3D or 4D tensor");

  // The second-to-last dimension of attn_mask must be q_sequence_length, or 1 if the kernel can broadcast it.
  const auto is_valid_mask_q_dim = [&](int64_t q_sequence_length) {
    if (attn_mask == nullptr) {
      return true;
    }
    const int64_t mask_q_dim = attn_mask->Shape()[attn_mask->Shape().NumDimensions() - 2];
    return mask_q_dim == q_sequence_length || (allow_q_sequence_broadcast && mask_q_dim == 1);
  };

  if (q_dims == 4) {
    // 4D
    parameters.kv_num_heads = kv_num_heads > 0 ? kv_num_heads : onnxruntime::narrow<int>(K->Shape()[1]);  // K.shape[1] or V.shape[1] (4D)
    parameters.q_num_heads = q_num_heads > 0 ? q_num_heads : onnxruntime::narrow<int>(Q->Shape()[1]);     // Q.shape[1] (4D)

    ORT_ENFORCE(parameters.kv_num_heads > 0, "KV number of heads must be greater than 0");
    ORT_ENFORCE(parameters.q_num_heads > 0, "Q number of heads must be greater than 0");
    ORT_ENFORCE(parameters.kv_num_heads == onnxruntime::narrow<int>(K->Shape()[1]), "kv_num_heads different from K.shape[1]");
    ORT_ENFORCE(parameters.kv_num_heads == onnxruntime::narrow<int>(V->Shape()[1]), "kv_num_heads different from V.shape[1]");
    ORT_ENFORCE(parameters.q_num_heads == onnxruntime::narrow<int>(Q->Shape()[1]), "q_num_heads different from Q.shape[1]");
    ORT_ENFORCE(Q->Shape()[3] == K->Shape()[3], "inconsistent head_size");
    ORT_ENFORCE(K->Shape()[2] == V->Shape()[2], "inconsistent kv_sequence_length");
    ORT_ENFORCE(is_valid_mask_q_dim(Q->Shape()[2]), "inconsistent q_sequence_length (between attn_mask and Q)");

    // From shapes
    parameters.transpose_output = false;                                      // whether to transpose the input/output with permutation (0, 2, 1, 3)
    parameters.q_sequence_length = onnxruntime::narrow<int>(Q->Shape()[2]);   // Q.shape[2] (4D)
    parameters.head_size = onnxruntime::narrow<int>(Q->Shape()[3]);           // Q.shape[3] (4D)
    parameters.kv_sequence_length = onnxruntime::narrow<int>(K->Shape()[2]);  // K.shape[2] or V.shape[2] (4D)
    parameters.v_head_size = onnxruntime::narrow<int>(V->Shape()[3]);         // V.shape[3] (4D)
    parameters.past_sequence_length = past_key == nullptr                     // past_key.shape[2] or past_value.shape[2] (4D) or given by the mask
                                          ? 0
                                          : onnxruntime::narrow<int>(past_key->Shape()[2]);

    y_shape = {static_cast<int64_t>(parameters.batch_size),
               static_cast<int64_t>(parameters.q_num_heads),
               static_cast<int64_t>(parameters.q_sequence_length),
               static_cast<int64_t>(parameters.v_head_size)};
  } else {
    // 3D
    parameters.kv_num_heads = kv_num_heads;
    parameters.q_num_heads = q_num_heads;

    ORT_ENFORCE(parameters.kv_num_heads > 0, "KV number of heads must be greater than 0");
    ORT_ENFORCE(parameters.q_num_heads > 0, "Q number of heads must be greater than 0");
    // From shapes
    ORT_ENFORCE(Q->Shape()[2] % parameters.q_num_heads == 0, "inconsistent q_hidden_size, it should be a multiple of q_num_heads");
    ORT_ENFORCE(V->Shape()[2] % parameters.kv_num_heads == 0, "inconsistent v_hidden_size, it should be a multiple of kv_num_heads");

    parameters.transpose_output = true;  // whether to transpose the input/output with permutation (0, 2, 1, 3)
    parameters.q_sequence_length = onnxruntime::narrow<int>(Q->Shape()[1]);

    ORT_ENFORCE(is_valid_mask_q_dim(Q->Shape()[1]), "inconsistent q_sequence_length (between attn_mask and Q)");

    parameters.head_size = onnxruntime::narrow<int>(Q->Shape()[2]) / parameters.q_num_heads;
    parameters.kv_sequence_length = onnxruntime::narrow<int>(K->Shape()[1]);
    parameters.v_head_size = onnxruntime::narrow<int>(V->Shape()[2]) / parameters.kv_num_heads;

    // The 3D branch derives head_size from Q alone and kv_sequence_length from K alone. The K
    // hidden width and V sequence length are used as strides / row counts in downstream GEMM and
    // KV-cache copies, so they must line up with the derived values.
    ORT_ENFORCE(K->Shape()[2] == SafeInt<int64_t>(parameters.kv_num_heads) * parameters.head_size,
                "inconsistent head_size (between Q and K): K.shape[2]=", K->Shape()[2],
                " expected kv_num_heads * head_size = ", parameters.kv_num_heads, " * ",
                parameters.head_size);
    ORT_ENFORCE(K->Shape()[1] == V->Shape()[1],
                "inconsistent kv_sequence_length (between K and V): K.shape[1]=", K->Shape()[1],
                " V.shape[1]=", V->Shape()[1]);

    parameters.past_sequence_length = past_key == nullptr
                                          ? 0
                                          : onnxruntime::narrow<int>(past_key->Shape()[2]);

    y_shape = {static_cast<int64_t>(parameters.batch_size),
               static_cast<int64_t>(parameters.q_sequence_length),
               static_cast<int64_t>(parameters.q_num_heads * parameters.v_head_size)};
  }
  parameters.total_sequence_length = parameters.past_sequence_length + parameters.kv_sequence_length;
  parameters.checkParameters();

  // Handle nonpad_kv_seqlen (Opset 24+)
  if (nonpad_kv_seqlen != nullptr) {
    ORT_ENFORCE(nonpad_kv_seqlen->Shape().NumDimensions() == 1,
                "nonpad_kv_seqlen must be a 1D tensor");
    ORT_ENFORCE(nonpad_kv_seqlen->Shape()[0] == parameters.batch_size,
                "nonpad_kv_seqlen must have shape [batch_size], got ",
                nonpad_kv_seqlen->Shape()[0], " vs batch_size=", parameters.batch_size);
    ORT_ENFORCE(past_key == nullptr && past_value == nullptr,
                "nonpad_kv_seqlen should not be used together with past_key and past_value inputs");
    parameters.has_nonpad_kv_seqlen = true;
    parameters.nonpad_kv_seqlen_data = nonpad_kv_seqlen->Data<int64_t>();
    // Validate each value is in [0, total_sequence_length].
    // Skip when data is on GPU (CUDA path sets skip_nonpad_data_validation=true).
    if (!skip_nonpad_data_validation) {
      for (int i = 0; i < parameters.batch_size; ++i) {
        ORT_ENFORCE(parameters.nonpad_kv_seqlen_data[i] >= 0 &&
                        parameters.nonpad_kv_seqlen_data[i] <= parameters.total_sequence_length,
                    "nonpad_kv_seqlen[", i, "] = ", parameters.nonpad_kv_seqlen_data[i],
                    " is out of range [0, ", parameters.total_sequence_length, "]");
      }
    }
  } else {
    parameters.has_nonpad_kv_seqlen = false;
    parameters.nonpad_kv_seqlen_data = nullptr;
  }

  ORT_ENFORCE(parameters.q_num_heads % parameters.kv_num_heads == 0, "q_num_heads must be a multiple of kv_num_heads. This is required for grouped/multi-query and multi-headed attention.");
  // TODO: The ONNX spec allows attn_mask last dim to be shorter than total_sequence_length,
  // with positions beyond the mask padded with -inf. Currently we enforce exact match.
  // To support: change == to <=, allocate padded buffer, fill remainder with -inf.
  // See ONNX spec: 'The last dimension can also be shorter than total_sequence_length
  // and will be padded to total_sequence_length with negative infinity.'
  ORT_ENFORCE(attn_mask == nullptr || attn_mask->Shape()[attn_mask->Shape().NumDimensions() - 1] == parameters.total_sequence_length,
              "inconsistent total_sequence_length (between attn_mask and past_key and past_value)");
  ORT_ENFORCE(attn_mask == nullptr ||
                  attn_mask->Shape().NumDimensions() < 3 ||
                  attn_mask->Shape()[attn_mask->Shape().NumDimensions() - 3] == 1 ||
                  attn_mask->Shape()[attn_mask->Shape().NumDimensions() - 3] == parameters.q_num_heads,
              "attn_mask must be broadcastable to (batch_size, q_num_heads, q_sequence_length, total_sequence_length) but is not compatible with q_num_heads");
  ORT_ENFORCE(attn_mask == nullptr ||
                  attn_mask->Shape().NumDimensions() < 4 ||
                  attn_mask->Shape()[0] == 1 ||
                  attn_mask->Shape()[0] == parameters.batch_size,
              "attn_mask must be broadcastable to (batch_size, q_num_heads, q_sequence_length, total_sequence_length) but is not compatible with batch_size");
  ASSERT_TENSOR_DIMS(past_key, parameters.batch_size, parameters.kv_num_heads, parameters.past_sequence_length, parameters.head_size);
  ASSERT_TENSOR_DIMS(past_value, parameters.batch_size, parameters.kv_num_heads, parameters.past_sequence_length, parameters.v_head_size);
  parameters.scale = std::isnan(scale) ? static_cast<float>(1.0 / sqrt(parameters.head_size)) : scale;

  present_key_shape = {static_cast<int64_t>(parameters.batch_size),
                       static_cast<int64_t>(parameters.kv_num_heads),
                       static_cast<int64_t>(parameters.total_sequence_length),
                       static_cast<int64_t>(parameters.head_size)};
  present_value_shape = {static_cast<int64_t>(parameters.batch_size),
                         static_cast<int64_t>(parameters.kv_num_heads),
                         static_cast<int64_t>(parameters.total_sequence_length),
                         static_cast<int64_t>(parameters.v_head_size)};
  output_qk_shape = {static_cast<int64_t>(parameters.batch_size),
                     static_cast<int64_t>(parameters.q_num_heads),
                     static_cast<int64_t>(parameters.q_sequence_length),
                     static_cast<int64_t>(parameters.total_sequence_length)};
  return Status::OK();
}
}  // namespace attention_helper
}  // namespace onnxruntime
