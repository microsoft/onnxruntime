// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "contrib_ops/cpu/bert/varlen_causal_conv_with_state.h"
#include "contrib_ops/cpu/bert/tree_parent_ids_helper.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include "contrib_ops/cpu/bert/causal_conv_with_state_helper.h"
#include "core/common/safeint.h"
#include "core/framework/tensor.h"
#include "core/platform/threadpool.h"

namespace onnxruntime {
namespace contrib {

#define REGISTER_KERNEL_TYPED(T)                                        \
  ONNX_OPERATOR_TYPED_KERNEL_EX(                                        \
      VarlenCausalConvWithState,                                        \
      kMSDomain,                                                        \
      1,                                                                \
      T,                                                                \
      kCpuExecutionProvider,                                            \
      (*KernelDefBuilder::Create())                                     \
          .MayInplace(4, 1)                                             \
          .TypeConstraint("T", DataTypeImpl::GetTensorType<T>())        \
          .TypeConstraint("TW", DataTypeImpl::GetTensorType<T>())       \
          .TypeConstraint("M", DataTypeImpl::GetTensorType<int32_t>()), \
      VarlenCausalConvWithState<T>);

REGISTER_KERNEL_TYPED(float)
REGISTER_KERNEL_TYPED(MLFloat16)
REGISTER_KERNEL_TYPED(BFloat16)

#undef REGISTER_KERNEL_TYPED

template <typename T>
VarlenCausalConvWithState<T>::VarlenCausalConvWithState(const OpKernelInfo& info) : OpKernel(info) {
  activation_ = info.GetAttrOrDefault<std::string>("activation", "none");
  ORT_ENFORCE(activation_ == "none" || activation_ == "silu" || activation_ == "swish",
              "activation must be one of: none, silu, swish");

  ORT_ENFORCE(info.GetAttrOrDefault<int64_t>("group_size", 1) == 1 &&
                  info.GetAttrOrDefault<int64_t>("delta_offset", 0) == 0 &&
                  info.GetAttrOrDefault<int64_t>("skip_connection", 0) == 0 &&
                  info.GetAttrOrDefault<float>("output_scale", 1.0f) == 1.0f &&
                  info.GetAttrOrDefault<int64_t>("state_slice_offset", 0) == 0 &&
                  info.GetAttrOrDefault<int64_t>("total_state_channels", 0) == 0 &&
                  info.GetAttrOrDefault<std::string>("delta_layout", "tap_major") == "tap_major",
              "CPU VarlenCausalConvWithState does not support dynamic grouped convolution or extended conv attributes (CUDA only)");

  const int64_t state_update_capacity = info.GetAttrOrDefault<int64_t>("state_update_capacity", 0);
  ORT_ENFORCE(state_update_capacity >= 0 && state_update_capacity <= kMaxStateWindow,
              "state_update_capacity must be in [0, ", kMaxStateWindow, "]");
  state_update_capacity_ = static_cast<int>(state_update_capacity);

  ORT_THROW_IF_ERROR(causal_conv_with_state_helper::ParseDilation(info, dilation_));
}

template <typename T>
Status VarlenCausalConvWithState<T>::Compute(OpKernelContext* context) const {
  ORT_RETURN_IF(context->Input<Tensor>(6) != nullptr || context->Input<Tensor>(7) != nullptr ||
                    (context->InputCount() > 8 && context->Input<Tensor>(8) != nullptr) ||
                    (context->InputCount() > 9 && context->Input<Tensor>(9) != nullptr) ||
                    (context->InputCount() > 10 && context->Input<Tensor>(10) != nullptr),
                "CPU VarlenCausalConvWithState does not support dynamic grouped convolution or extended conv inputs (CUDA only)");
  const Tensor* input_tensor = context->Input<Tensor>(0);
  const Tensor* weight_tensor = context->Input<Tensor>(1);
  ORT_RETURN_IF(weight_tensor != nullptr && input_tensor != nullptr &&
                    weight_tensor->DataType() != input_tensor->DataType(),
                "CPU VarlenCausalConvWithState requires weight and input to share the same element type");
  const Tensor* cu_seqlens_tensor = context->Input<Tensor>(2);
  const Tensor* bias_tensor = context->Input<Tensor>(3);
  const Tensor* initial_state_tensor = context->Input<Tensor>(4);
  const Tensor* capture_count_tensor = context->Input<Tensor>(5);
  const Tensor* pending_tensor = context->InputCount() > 11 ? context->Input<Tensor>(11) : nullptr;
  const Tensor* pending_count_tensor = context->InputCount() > 12 ? context->Input<Tensor>(12) : nullptr;
  const Tensor* tree_parent_ids_tensor = context->InputCount() > 13 ? context->Input<Tensor>(13) : nullptr;

  ORT_RETURN_IF_NOT(input_tensor != nullptr, "input is required");
  ORT_RETURN_IF_NOT(weight_tensor != nullptr, "weight is required");
  ORT_RETURN_IF_NOT(cu_seqlens_tensor != nullptr, "cumulative_sequence_length input is required");
  ORT_RETURN_IF_NOT(initial_state_tensor != nullptr, "initial_state input is required");
  ORT_RETURN_IF_NOT((state_update_capacity_ > 0) == (capture_count_tensor != nullptr),
                    "capture_count must be present exactly when state_update_capacity is positive");

  const auto& input_shape = input_tensor->Shape();
  const auto& weight_shape = weight_tensor->Shape();
  ORT_RETURN_IF_NOT(input_shape.NumDimensions() == 2,
                    "input must be rank 2 (total_tokens, channels), got rank ", input_shape.NumDimensions());
  ORT_RETURN_IF_NOT(weight_shape.NumDimensions() == 3,
                    "weight must be rank 3 (channels, 1, kernel_size), got rank ", weight_shape.NumDimensions());

  const auto& cu_seqlens_shape = cu_seqlens_tensor->Shape();
  ORT_RETURN_IF_NOT(cu_seqlens_shape.NumDimensions() == 1 && cu_seqlens_shape[0] >= 2,
                    "cumulative_sequence_length must be rank 1 with at least 2 elements");
  const int64_t batch_size = cu_seqlens_shape[0] - 1;
  const int64_t total_tokens = input_shape[0];
  const int64_t channels = input_shape[1];
  ORT_RETURN_IF_NOT(total_tokens >= batch_size && channels > 0,
                    "total_tokens must be at least batch_size and channels must be positive");
  ORT_RETURN_IF_NOT(weight_shape[0] == channels && weight_shape[1] == 1 && weight_shape[2] >= 1,
                    "weight must have shape (channels, 1, kernel_size)");

  const int64_t kernel_size = weight_shape[2];
  const int64_t pad = (kernel_size - 1) * dilation_;

  if (bias_tensor != nullptr) {
    ORT_RETURN_IF_NOT(bias_tensor->Shape().NumDimensions() == 1 && bias_tensor->Shape()[0] == channels,
                      "bias must have shape (channels)");
  }
  if (capture_count_tensor != nullptr) {
    ORT_RETURN_IF_NOT(capture_count_tensor->Shape().NumDimensions() == 1 &&
                          capture_count_tensor->Shape()[0] == batch_size,
                      "capture_count must have shape (batch_size)");
  }

  const TensorShape state_shape({batch_size, channels, pad});
  ORT_RETURN_IF_NOT(initial_state_tensor->Shape() == state_shape,
                    "initial_state must have shape ", state_shape.ToString());

  const TensorShape state_update_shape({batch_size, state_update_capacity_, channels});
  ORT_RETURN_IF_NOT((pending_tensor == nullptr) == (pending_count_tensor == nullptr),
                    "pending_state_update and pending_count must be provided together");
  if (pending_tensor != nullptr) {
    ORT_RETURN_IF_NOT(state_update_capacity_ > 0, "pending state updates require state_update_capacity > 0");
    ORT_RETURN_IF_NOT(pending_tensor->Shape() == state_update_shape,
                      "pending_state_update must have shape ", state_update_shape.ToString());
    ORT_RETURN_IF_NOT(pending_count_tensor->Shape() == TensorShape({batch_size}),
                      "pending_count must have shape (batch_size)");
  }
  const T* pending_data = pending_tensor != nullptr ? pending_tensor->Data<T>() : nullptr;
  const int32_t* pending_counts = pending_count_tensor != nullptr ? pending_count_tensor->Data<int32_t>() : nullptr;
  const int32_t* tree_parent_ids = nullptr;
  if (tree_parent_ids_tensor != nullptr) {
    ORT_RETURN_IF(dilation_ != 1 || kernel_size > 8,
                  "VarlenCausalConvWithState tree_parent_ids requires dilation=1 and kernel_size<=8");
    ORT_RETURN_IF_NOT(tree_parent_ids_tensor->Shape() == TensorShape({total_tokens}),
                      "tree_parent_ids must have shape (total_tokens)");
    tree_parent_ids = tree_parent_ids_tensor->Data<int32_t>();
    ORT_RETURN_IF_ERROR(tree_verify::ValidateTreeParentIdsHost(
        "VarlenCausalConvWithState", tree_parent_ids, cu_seqlens_tensor->Data<int32_t>(),
        batch_size, total_tokens));
  }

  Tensor* output_tensor = context->Output(0, input_shape);
  Tensor* final_state_tensor = context->Output(1, state_shape);
  Tensor* state_update_tensor =
      context->Output(2, state_update_shape);
  if (pending_tensor != nullptr && state_update_tensor != nullptr) {
    // state_update is cleared before the pending values are read, so the two must not share memory.
    const auto pending_begin = reinterpret_cast<uintptr_t>(pending_tensor->DataRaw());
    const auto pending_end = pending_begin + pending_tensor->SizeInBytes();
    const auto update_begin = reinterpret_cast<uintptr_t>(state_update_tensor->DataRaw());
    const auto update_end = update_begin + state_update_tensor->SizeInBytes();
    ORT_RETURN_IF(std::max(pending_begin, update_begin) < std::min(pending_end, update_end),
                  "VarlenCausalConvWithState: pending_state_update must not share memory with state_update");
  }
  if (pending_tensor != nullptr && final_state_tensor != nullptr) {
    // Channels run in parallel and write final_state while other channels still read pending values.
    const auto pending_begin = reinterpret_cast<uintptr_t>(pending_tensor->DataRaw());
    const auto pending_end = pending_begin + pending_tensor->SizeInBytes();
    const auto state_begin = reinterpret_cast<uintptr_t>(final_state_tensor->DataRaw());
    const auto state_end = state_begin + final_state_tensor->SizeInBytes();
    ORT_RETURN_IF(std::max(pending_begin, state_begin) < std::min(pending_end, state_end),
                  "VarlenCausalConvWithState: pending_state_update must not share memory with final_state");
  }
  if (state_update_tensor != nullptr && state_update_tensor->SizeInBytes() > 0) {
    std::memset(state_update_tensor->MutableDataRaw(), 0, state_update_tensor->SizeInBytes());
  }

  const T* input_data = input_tensor->Data<T>();
  const T* weight_data = weight_tensor->Data<T>();
  const T* bias_data = bias_tensor != nullptr ? bias_tensor->Data<T>() : nullptr;
  const T* init_state_data = initial_state_tensor->Data<T>();
  const int32_t* cu_seqlens = cu_seqlens_tensor->Data<int32_t>();
  ORT_RETURN_IF_NOT(cu_seqlens[0] == 0 && cu_seqlens[batch_size] == total_tokens,
                    "cumulative_sequence_length must start at 0 and end at total_tokens");
  for (int64_t b = 0; b < batch_size; ++b) {
    ORT_RETURN_IF_NOT(cu_seqlens[b] <= cu_seqlens[b + 1],
                      "cumulative_sequence_length must be non-decreasing");
  }
  const int32_t* capture_counts =
      capture_count_tensor != nullptr ? capture_count_tensor->Data<int32_t>() : nullptr;
  T* output_data = output_tensor->MutableData<T>();
  T* final_state_data = final_state_tensor->MutableData<T>();
  T* state_update_data =
      state_update_tensor != nullptr ? state_update_tensor->MutableData<T>() : nullptr;

  const bool apply_silu = (activation_ == "silu" || activation_ == "swish");
  const int64_t total_tasks = batch_size * channels;

  concurrency::ThreadPool::TryBatchParallelFor(
      context->GetOperatorThreadPool(), onnxruntime::narrow<ptrdiff_t>(total_tasks),
      [&](ptrdiff_t task_idx) {
        const int64_t b = task_idx / channels;
        const int64_t c = task_idx % channels;

        int64_t start = std::clamp<int64_t>(cu_seqlens[b], 0, total_tokens);
        int64_t end = std::clamp<int64_t>(cu_seqlens[b + 1], start, total_tokens);
        const int64_t seq_len = end - start;

        const int64_t state_base = (b * channels + c) * pad;
        const int64_t pending_n =
            pending_counts != nullptr
                ? std::clamp<int64_t>(pending_counts[b], 0, state_update_capacity_)
                : 0;
        std::vector<float> window(static_cast<size_t>(pad + seq_len));
        std::vector<T> window_raw(static_cast<size_t>(pad + seq_len));
        for (int64_t i = 0; i < pad; ++i) {
          // Shift the stored window left by the pending values.
          const int64_t j = i + pending_n;
          const T v = j < pad ? init_state_data[state_base + j]
                              : pending_data[(b * state_update_capacity_ + (j - pad)) * channels + c];
          window_raw[static_cast<size_t>(i)] = v;
          window[static_cast<size_t>(i)] = static_cast<float>(v);
        }
        for (int64_t t = 0; t < seq_len; ++t) {
          const T v = input_data[(start + t) * channels + c];
          window_raw[static_cast<size_t>(pad + t)] = v;
          window[static_cast<size_t>(pad + t)] = static_cast<float>(v);
        }

        const T* w = weight_data + c * kernel_size;
        const float bias_val = bias_data != nullptr ? static_cast<float>(bias_data[c]) : 0.0f;
        const bool is_tree = tree_parent_ids != nullptr && seq_len > 0 && tree_parent_ids[start] != -2;

        if (is_tree) {
          for (int64_t t = 0; t < seq_len; ++t) {
            T taps[8];
            int64_t cur = t;
            int64_t state_slot = pad - 1;
            for (int64_t k = kernel_size - 1; k >= 0; --k) {
              if (cur >= 0 && cur < seq_len) {
                taps[k] = window_raw[static_cast<size_t>(pad + cur)];
                const int32_t next_parent = tree_parent_ids[start + cur];
                cur = (next_parent >= 0 && next_parent < cur) ? next_parent : -1;
              } else {
                taps[k] = (state_slot >= 0) ? window_raw[static_cast<size_t>(state_slot)] : static_cast<T>(0.0f);
                --state_slot;
              }
            }
            float sum = bias_val;
            for (int64_t k = 0; k < kernel_size; ++k) {
              sum += static_cast<float>(w[k]) * static_cast<float>(taps[k]);
            }
            if (apply_silu) {
              sum = sum / (1.0f + std::exp(-sum));
            }
            output_data[(start + t) * channels + c] = static_cast<T>(sum);
          }

          if (capture_counts != nullptr && state_update_data != nullptr && state_update_capacity_ > 0) {
            const int64_t captured = std::max<int64_t>(
                0, std::min<int64_t>({capture_counts[b], state_update_capacity_, seq_len}));
            for (int64_t t = 0; t < captured; ++t) {
              state_update_data[(b * state_update_capacity_ + t) * channels + c] =
                  window_raw[static_cast<size_t>(pad + t)];
            }
          }

          const bool deferred_row = pending_counts != nullptr && state_update_data != nullptr && seq_len > 0 &&
                                    std::min<int64_t>(capture_counts[b], state_update_capacity_) == seq_len;
          if (deferred_row) {
            for (int64_t i = 0; i < pad; ++i) {
              final_state_data[state_base + i] = window_raw[static_cast<size_t>(i)];
            }
          } else {
            T final_taps[8];
            int64_t cur = seq_len - 1;
            int64_t state_slot = pad - 1;
            for (int64_t k = pad - 1; k >= 0; --k) {
              if (cur >= 0 && cur < seq_len) {
                final_taps[k] = window_raw[static_cast<size_t>(pad + cur)];
                const int32_t next_parent = tree_parent_ids[start + cur];
                cur = (next_parent >= 0 && next_parent < cur) ? next_parent : -1;
              } else {
                final_taps[k] = (state_slot >= 0) ? window_raw[static_cast<size_t>(state_slot)] : static_cast<T>(0.0f);
                --state_slot;
              }
            }
            for (int64_t i = 0; i < pad; ++i) {
              final_state_data[state_base + i] = final_taps[i];
            }
          }
          return;
        }

        for (int64_t t = 0; t < seq_len; ++t) {
          float sum = bias_val;
          for (int64_t k = 0; k < kernel_size; ++k) {
            sum += static_cast<float>(w[k]) * window[static_cast<size_t>(t + k * dilation_)];
          }
          if (apply_silu) {
            sum = sum / (1.0f + std::exp(-sum));
          }
          output_data[(start + t) * channels + c] = static_cast<T>(sum);
        }

        if (capture_counts != nullptr && state_update_data != nullptr && state_update_capacity_ > 0) {
          const int64_t captured = std::max<int64_t>(
              0, std::min<int64_t>({capture_counts[b], state_update_capacity_, seq_len}));
          for (int64_t t = 0; t < captured; ++t) {
            state_update_data[(b * state_update_capacity_ + t) * channels + c] =
                window_raw[static_cast<size_t>(pad + t)];
          }
        }

        // A deferred row (every token captured) keeps its post-pending window; its captures become the
        // caller's pending updates for the next call.
        const bool deferred_row = pending_counts != nullptr && state_update_data != nullptr && seq_len > 0 &&
                                  std::min<int64_t>(capture_counts[b], state_update_capacity_) == seq_len;
        const int64_t final_offset = deferred_row ? 0 : seq_len;
        for (int64_t i = 0; i < pad; ++i) {
          final_state_data[state_base + i] = window_raw[static_cast<size_t>(final_offset + i)];
        }
      },
      0);

  return Status::OK();
}

template class VarlenCausalConvWithState<float>;
template class VarlenCausalConvWithState<MLFloat16>;
template class VarlenCausalConvWithState<BFloat16>;

}  // namespace contrib
}  // namespace onnxruntime
