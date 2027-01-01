// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "contrib_ops/cuda/bert/varlen_causal_conv_with_state.h"
#include "contrib_ops/cuda/bert/tree_parent_ids_cuda_helper.h"
#include "contrib_ops/cpu/bert/causal_conv_with_state_helper.h"
#include "core/providers/cuda/cuda_common.h"
#include "core/providers/cuda/cuda_type_conversion.h"
#include "core/providers/cuda/shared_inc/cuda_utils.h"

#include <algorithm>
#include <cstdint>
#include <limits>

namespace onnxruntime {
namespace contrib {
namespace cuda {

using namespace onnxruntime::cuda;  // CudaKernel, Stream, GetDeviceProp, ToCudaType

namespace {
template <typename T>
std::vector<MLDataType> GetVarlenConvWeightTypes() {
  if constexpr (std::is_same_v<T, float>) {
    return {DataTypeImpl::GetTensorType<float>()};
  } else {
    return {DataTypeImpl::GetTensorType<T>(), DataTypeImpl::GetTensorType<float>()};
  }
}
}  // namespace

#define REGISTER_KERNEL_TYPED(T)                                        \
  ONNX_OPERATOR_TYPED_KERNEL_EX(                                        \
      VarlenCausalConvWithState,                                        \
      kMSDomain,                                                        \
      1,                                                                \
      T,                                                                \
      kCudaExecutionProvider,                                           \
      (*KernelDefBuilder::Create())                                     \
          .MayInplace(9, 1)                                             \
          .MayInplace(4, 1)                                             \
          .MayInplace(10, 2)                                            \
          .TypeConstraint("T", DataTypeImpl::GetTensorType<T>())        \
          .TypeConstraint("TW", GetVarlenConvWeightTypes<T>())          \
          .TypeConstraint("M", DataTypeImpl::GetTensorType<int32_t>()), \
      VarlenCausalConvWithState<T>);

REGISTER_KERNEL_TYPED(float)
REGISTER_KERNEL_TYPED(MLFloat16)
REGISTER_KERNEL_TYPED(BFloat16)

template <typename T>
VarlenCausalConvWithState<T>::VarlenCausalConvWithState(const OpKernelInfo& info) : CudaKernel(info) {
  activation_ = info.GetAttrOrDefault<std::string>("activation", "none");
  ORT_ENFORCE(activation_ == "none" || activation_ == "silu" || activation_ == "swish",
              "activation must be one of: none, silu, swish");

  const int64_t state_update_capacity = info.GetAttrOrDefault<int64_t>("state_update_capacity", 0);
  ORT_ENFORCE(state_update_capacity >= 0 && state_update_capacity <= kMaxStateWindow,
              "state_update_capacity must be in [0, ", kMaxStateWindow, "]");
  state_update_capacity_ = static_cast<int>(state_update_capacity);

  ORT_THROW_IF_ERROR(causal_conv_with_state_helper::ParseDilation(info, dilation_));
  const int64_t group_size = info.GetAttrOrDefault<int64_t>("group_size", 1);
  const int64_t delta_offset = info.GetAttrOrDefault<int64_t>("delta_offset", 0);
  const std::string delta_layout = info.GetAttrOrDefault<std::string>("delta_layout", "tap_major");
  ORT_ENFORCE(delta_layout == "tap_major" || delta_layout == "group_major",
              "delta_layout must be 'tap_major' or 'group_major'");
  delta_group_major_ = (delta_layout == "group_major");
  ORT_ENFORCE(group_size >= 1 && group_size <= std::numeric_limits<int>::max() &&
                  delta_offset >= 0 && delta_offset <= std::numeric_limits<int>::max() - 2,
              "invalid group_size or delta_offset");
  group_size_ = static_cast<int>(group_size);
  delta_offset_ = static_cast<int>(delta_offset);

  skip_connection_ = info.GetAttrOrDefault<int64_t>("skip_connection", 0) != 0;
  output_scale_ = info.GetAttrOrDefault<float>("output_scale", 1.0f);
  ORT_ENFORCE(std::isfinite(output_scale_), "output_scale must be finite");
  const int64_t state_slice_offset = info.GetAttrOrDefault<int64_t>("state_slice_offset", 0);
  const int64_t total_state_channels = info.GetAttrOrDefault<int64_t>("total_state_channels", 0);
  ORT_ENFORCE(state_slice_offset >= 0 && state_slice_offset <= std::numeric_limits<int>::max() &&
                  total_state_channels >= 0 && total_state_channels <= std::numeric_limits<int>::max(),
              "invalid state_slice_offset or total_state_channels");
  state_slice_offset_ = static_cast<int>(state_slice_offset);
  total_state_channels_ = static_cast<int>(total_state_channels);
}

template <typename T>
Status VarlenCausalConvWithState<T>::ComputeInternal(OpKernelContext* context) const {
  const Tensor* input_tensor = context->Input<Tensor>(0);
  const Tensor* weight_tensor = context->Input<Tensor>(1);
  const Tensor* cu_seqlens_tensor = context->Input<Tensor>(2);
  const Tensor* bias_tensor = context->Input<Tensor>(3);  // optional
  const Tensor* initial_state_tensor = context->Input<Tensor>(4);
  const Tensor* capture_count_tensor = context->Input<Tensor>(5);  // optional
  const Tensor* kernel_delta_tensor = context->Input<Tensor>(6);
  const Tensor* previous_mask_tensor = context->Input<Tensor>(7);
  const Tensor* residual_tensor = context->InputCount() > 8 ? context->Input<Tensor>(8) : nullptr;
  const Tensor* base_final_state_tensor = context->InputCount() > 9 ? context->Input<Tensor>(9) : nullptr;
  const Tensor* base_state_update_tensor = context->InputCount() > 10 ? context->Input<Tensor>(10) : nullptr;
  const Tensor* pending_state_update_tensor = context->InputCount() > 11 ? context->Input<Tensor>(11) : nullptr;
  const Tensor* pending_count_tensor = context->InputCount() > 12 ? context->Input<Tensor>(12) : nullptr;
  const Tensor* tree_parent_ids_tensor = context->InputCount() > 13 ? context->Input<Tensor>(13) : nullptr;

  ORT_RETURN_IF_NOT(input_tensor != nullptr, "input is required");
  ORT_RETURN_IF_NOT(weight_tensor != nullptr, "weight is required");
  ORT_RETURN_IF_NOT(cu_seqlens_tensor != nullptr, "cumulative_sequence_length input is required");
  ORT_RETURN_IF_NOT(initial_state_tensor != nullptr, "initial_state input is required");
  ORT_RETURN_IF_NOT((state_update_capacity_ > 0) == (capture_count_tensor != nullptr),
                    "capture_count must be present exactly when state_update_capacity is positive");
  ORT_RETURN_IF_NOT(kernel_delta_tensor != nullptr || previous_mask_tensor == nullptr,
                    "previous_mask requires kernel_delta");
  ORT_RETURN_IF_NOT(kernel_delta_tensor != nullptr ||
                        (group_size_ == 1 && delta_offset_ == 0 && !delta_group_major_),
                    "group_size, delta_offset, and delta_layout require kernel_delta");

  const auto& input_shape = input_tensor->Shape();
  const auto& weight_shape = weight_tensor->Shape();

  ORT_RETURN_IF_NOT(input_shape.NumDimensions() == 2,
                    "input must be rank 2 (total_tokens, channels), got rank ", input_shape.NumDimensions());
  ORT_RETURN_IF_NOT(weight_shape.NumDimensions() == 3,
                    "weight must be rank 3 (channels, 1, kernel_size), got rank ", weight_shape.NumDimensions());

  const auto& cu_seqlens_shape = cu_seqlens_tensor->Shape();
  ORT_RETURN_IF_NOT(cu_seqlens_shape.NumDimensions() == 1,
                    "cumulative_sequence_length must be rank 1 (batch_size + 1), got rank ",
                    cu_seqlens_shape.NumDimensions());
  ORT_RETURN_IF_NOT(cu_seqlens_shape[0] >= 1,
                    "cumulative_sequence_length must have at least 1 element (batch_size + 1), got ",
                    cu_seqlens_shape[0]);
  // batch_size = cu_seqlens.Shape()[0] - 1, never derived from total_tokens: a ragged batch has
  // no fixed relationship between the two beyond total_tokens >= batch_size.
  const int64_t batch_size_64 = cu_seqlens_shape[0] - 1;
  ORT_RETURN_IF_NOT(batch_size_64 <= std::numeric_limits<int>::max(),
                    "batch size is too large for the CUDA kernel");
  const int batch_size = static_cast<int>(batch_size_64);

  if (capture_count_tensor != nullptr) {
    const auto& capture_count_shape = capture_count_tensor->Shape();
    ORT_RETURN_IF_NOT(capture_count_shape.NumDimensions() == 1 && capture_count_shape[0] == batch_size_64,
                      "capture_count must have shape (", batch_size_64, "), got ",
                      capture_count_shape.ToString());
  }

  const int64_t total_tokens_64 = input_shape[0];
  const int64_t channels_64 = input_shape[1];
  ORT_RETURN_IF_NOT(total_tokens_64 <= std::numeric_limits<int>::max() &&
                        channels_64 <= std::numeric_limits<int>::max(),
                    "input dimensions are too large for the CUDA kernel");
  ORT_RETURN_IF_NOT(total_tokens_64 >= batch_size_64,
                    "total_tokens must be at least batch_size because every sequence must contain a token");
  ORT_RETURN_IF_NOT(batch_size_64 > 0 || total_tokens_64 == 0, "an empty batch must have no tokens");
  ORT_RETURN_IF_NOT(channels_64 > 0, "input channel dimension must be positive");
  const int channels = static_cast<int>(channels_64);

  ORT_RETURN_IF_NOT(weight_shape[0] == channels_64,
                    "weight[0] (", weight_shape[0], ") must match input channels (", channels_64, ")");
  ORT_RETURN_IF_NOT(weight_shape[1] == 1,
                    "weight[1] must be 1 for depthwise convolution, got ", weight_shape[1]);
  const int64_t kernel_size_64 = weight_shape[2];
  ORT_RETURN_IF_NOT(kernel_size_64 >= 1 && kernel_size_64 <= std::numeric_limits<int>::max(),
                    "weight last dim (kernel_size) must be positive, got ", kernel_size_64);
  const int kernel_size = static_cast<int>(kernel_size_64);
  const int64_t pad_64 = (kernel_size_64 - 1) * dilation_;
  ORT_RETURN_IF_NOT(pad_64 <= std::numeric_limits<int>::max(),
                    "(kernel_size - 1) * dilation is too large for the CUDA kernel");
  const int pad = static_cast<int>(pad_64);

  int projected_taps = 0;
  int groups = 0;
  if (kernel_delta_tensor != nullptr) {
    ORT_RETURN_IF_NOT(dilation_ == 1 && activation_ == "none" && bias_tensor == nullptr,
                      "dynamic VarlenCausalConvWithState requires dilation=1, activation=none and no bias");
    ORT_RETURN_IF_NOT(channels % group_size_ == 0, "group_size must divide channels");
    groups = channels / group_size_;
    const auto& delta_shape = kernel_delta_tensor->Shape();
    if (previous_mask_tensor != nullptr) {
      ORT_RETURN_IF_NOT(kernel_size == 2 && !delta_group_major_,
                        "masked dynamic VarlenCausalConvWithState requires kernel_size=2 and tap_major layout");
      ORT_RETURN_IF_NOT(delta_shape.NumDimensions() == 3 && delta_shape[0] == total_tokens_64 &&
                            delta_shape[1] >= static_cast<int64_t>(delta_offset_) + 2 &&
                            delta_shape[1] <= std::numeric_limits<int>::max() && delta_shape[2] == groups,
                        "kernel_delta must have shape (total_tokens, projected_taps, channels/group_size)");
      projected_taps = static_cast<int>(delta_shape[1]);
      ORT_RETURN_IF_NOT(previous_mask_tensor->Shape() == TensorShape({total_tokens_64, 1}),
                        "previous_mask must have shape (total_tokens, 1)");
    } else {
      ORT_RETURN_IF_NOT(kernel_size >= 2 && kernel_size <= 8,
                        "unmasked dynamic VarlenCausalConvWithState requires kernel_size in 2..8");
      const int tap_axis = delta_group_major_ ? 2 : 1;
      const int grp_axis = delta_group_major_ ? 1 : 2;
      ORT_RETURN_IF_NOT(delta_shape.NumDimensions() == 3 && delta_shape[0] == total_tokens_64 &&
                            delta_shape[tap_axis] >= static_cast<int64_t>(delta_offset_) + kernel_size &&
                            delta_shape[tap_axis] <= std::numeric_limits<int>::max() &&
                            delta_shape[grp_axis] == groups,
                        "kernel_delta shape mismatch for unmasked dynamic VarlenCausalConvWithState");
      projected_taps = static_cast<int>(delta_shape[tap_axis]);
    }
  }

  if (bias_tensor != nullptr) {
    const auto& bias_shape = bias_tensor->Shape();
    ORT_RETURN_IF_NOT(bias_shape.NumDimensions() == 1 && bias_shape[0] == channels_64,
                      "bias must have shape (", channels_64, "), got ", bias_shape.ToString());
  }
  if (residual_tensor != nullptr) {
    ORT_RETURN_IF_NOT(residual_tensor->Shape() == input_shape,
                      "residual must match input shape ", input_shape.ToString());
  }

  const auto& init_shape = initial_state_tensor->Shape();
  ORT_RETURN_IF_NOT(init_shape.NumDimensions() == 3 && init_shape[0] == batch_size_64 && init_shape[2] == pad &&
                        static_cast<int64_t>(state_slice_offset_) + channels_64 <= init_shape[1] &&
                        init_shape[1] <= std::numeric_limits<int>::max(),
                    "initial_state must have shape compatible with batch_size=", batch_size_64,
                    ", state_slice_offset=", state_slice_offset_, ", channels=", channels_64, ", pad=", pad,
                    ", got ", init_shape.ToString());
  const int past_state_channels = static_cast<int>(init_shape[1]);
  const int out_state_channels = (total_state_channels_ > 0) ? total_state_channels_ : channels;
  const int out_slice_offset = (total_state_channels_ > 0) ? state_slice_offset_ : 0;
  ORT_RETURN_IF_NOT(static_cast<int64_t>(out_slice_offset) + channels_64 <= out_state_channels,
                    "out_slice_offset + channels exceeds out_state_channels");

  const TensorShape final_state_shape({batch_size_64, out_state_channels, pad});
  const TensorShape state_update_shape({batch_size_64, state_update_capacity_, out_state_channels});
  if (base_final_state_tensor != nullptr) {
    ORT_RETURN_IF_NOT(base_final_state_tensor->Shape() == final_state_shape && out_state_channels > channels,
                      "base_final_state shape mismatch");
  }
  if (base_state_update_tensor != nullptr) {
    ORT_RETURN_IF_NOT(state_update_capacity_ > 0 && base_state_update_tensor->Shape() == state_update_shape &&
                          out_state_channels > channels,
                      "base_state_update shape mismatch");
  }

  const bool weight_is_f32_mismatch = !std::is_same_v<T, float> && weight_tensor->IsDataType<float>();
  const bool use_extended =
      weight_is_f32_mismatch ||
      (kernel_delta_tensor != nullptr && previous_mask_tensor == nullptr) ||
      skip_connection_ ||
      output_scale_ != 1.0f ||
      residual_tensor != nullptr ||
      past_state_channels != channels ||
      out_state_channels != channels ||
      state_slice_offset_ != 0 ||
      base_final_state_tensor != nullptr ||
      base_state_update_tensor != nullptr;
  ORT_RETURN_IF_NOT((pending_state_update_tensor == nullptr) == (pending_count_tensor == nullptr),
                    "pending_state_update and pending_count must be provided together");
  if (pending_count_tensor != nullptr) {
    ORT_RETURN_IF(use_extended || kernel_delta_tensor != nullptr,
                  "pending state updates are not supported with dynamic or extended conv features");
    ORT_RETURN_IF_NOT(state_update_capacity_ > 0, "pending state updates require state_update_capacity > 0");
    ORT_RETURN_IF_NOT(pending_state_update_tensor->Shape() == state_update_shape,
                      "pending_state_update must have shape ", state_update_shape.ToString());
    ORT_RETURN_IF_NOT(pending_count_tensor->Shape() == TensorShape({batch_size_64}),
                      "pending_count must have shape (", batch_size_64, ")");
  }
  ORT_RETURN_IF(use_extended && previous_mask_tensor != nullptr,
                "VarlenCausalConvWithState previous_mask is not supported with extended conv features");
  if (tree_parent_ids_tensor != nullptr) {
    ORT_RETURN_IF(use_extended || kernel_delta_tensor != nullptr || dilation_ != 1 || kernel_size > 8,
                  "VarlenCausalConvWithState tree_parent_ids requires basic mode with dilation=1 and kernel_size<=8");
    ORT_RETURN_IF_NOT(tree_parent_ids_tensor->Shape() == TensorShape({total_tokens_64}),
                      "VarlenCausalConvWithState tree_parent_ids must have shape (", total_tokens_64, ")");
    bool has_tree_rows = true;
    ORT_RETURN_IF_ERROR(ValidateTreeParentIdsCuda(
        Stream(context), "VarlenCausalConvWithState", tree_parent_ids_tensor->Data<int32_t>(),
        cu_seqlens_tensor->Data<int32_t>(), batch_size_64, total_tokens_64, /*uniform_seq_len=*/0, &has_tree_rows));
    // An eager step whose sequences are all linear (-2), e.g. a prefill chunk of a tree-capable graph, runs the
    // linear kernels, including the split prefix/body launch of long rows.
    if (!has_tree_rows) tree_parent_ids_tensor = nullptr;
  }

  Tensor* output_tensor = context->Output(0, input_shape);
  Tensor* final_state_tensor = context->Output(1, final_state_shape);
  Tensor* state_update_tensor = context->Output(2, state_update_shape);
  if (batch_size == 0) {
    return Status::OK();  // An empty batch (e.g. a speculative drafter step without query blocks): empty outputs.
  }
  if (pending_state_update_tensor != nullptr && state_update_tensor != nullptr) {
    // state_update is cleared before the pending values are read, so the two must not share memory.
    const auto pending_begin = reinterpret_cast<uintptr_t>(pending_state_update_tensor->DataRaw());
    const auto pending_end = pending_begin + pending_state_update_tensor->SizeInBytes();
    const auto update_begin = reinterpret_cast<uintptr_t>(state_update_tensor->DataRaw());
    const auto update_end = update_begin + state_update_tensor->SizeInBytes();
    ORT_RETURN_IF(std::max(pending_begin, update_begin) < std::min(pending_end, update_end),
                  "VarlenCausalConvWithState: pending_state_update must not share memory with state_update");
  }
  if (pending_state_update_tensor != nullptr && final_state_tensor != nullptr) {
    // Threads write final_state while other threads still read pending values.
    const auto pending_begin = reinterpret_cast<uintptr_t>(pending_state_update_tensor->DataRaw());
    const auto pending_end = pending_begin + pending_state_update_tensor->SizeInBytes();
    const auto state_begin = reinterpret_cast<uintptr_t>(final_state_tensor->DataRaw());
    const auto state_end = state_begin + final_state_tensor->SizeInBytes();
    ORT_RETURN_IF(std::max(pending_begin, state_begin) < std::min(pending_end, state_end),
                  "VarlenCausalConvWithState: pending_state_update must not share memory with final_state");
  }
  if (!use_extended && state_update_capacity_ > 0 && state_update_tensor != nullptr) {
    const size_t count = SafeInt<size_t>(batch_size) * state_update_capacity_ * out_state_channels;
    // Cleared with a kernel: inside a CUDA graph a memset node adds several microseconds of
    // dependency latency, while a kernel node adds well under one. Fill indexes with 32-bit ints.
    constexpr size_t kMaxFillWords = size_t{1} << 30;
    if ((count * sizeof(T)) % sizeof(int32_t) == 0 && count * sizeof(T) / sizeof(int32_t) <= kMaxFillWords) {
      onnxruntime::cuda::Fill<int32_t>(Stream(context), static_cast<int32_t*>(state_update_tensor->MutableDataRaw()),
                                       0, static_cast<int64_t>(count * sizeof(T) / sizeof(int32_t)));
      CUDA_RETURN_IF_ERROR(cudaGetLastError());
    } else {
      CUDA_RETURN_IF_ERROR(cudaMemsetAsync(
          state_update_tensor->MutableDataRaw(), 0, count * sizeof(T), Stream(context)));
    }
  }

  bool apply_silu = (activation_ == "silu" || activation_ == "swish");

  // total_tokens == batch_size selects a candidate decode path. That path still reads and
  // validates each exact [b, b + 1] offset interval before accessing any data.
  const bool all_ones = (total_tokens_64 == batch_size_64);

  typedef typename OrtToCudaType<T>::type CudaT;

  VarlenCausalConvExtendedParams ext_params{};
  const VarlenCausalConvExtendedParams* ext_ptr = nullptr;
  if (use_extended) {
    ext_params.weight_f32 = weight_tensor->IsDataType<float>() ? weight_tensor->Data<float>() : nullptr;
    ext_params.residual = residual_tensor ? residual_tensor->DataRaw() : nullptr;
    ext_params.base_final_state = base_final_state_tensor ? base_final_state_tensor->DataRaw() : nullptr;
    ext_params.base_state_update = base_state_update_tensor ? base_state_update_tensor->DataRaw() : nullptr;
    ext_params.delta_group_major = delta_group_major_;
    ext_params.skip_connection = skip_connection_;
    ext_params.output_scale = output_scale_;
    ext_params.past_state_channels = past_state_channels;
    ext_params.state_slice_offset = state_slice_offset_;
    ext_params.out_state_channels = out_state_channels;
    ext_params.out_slice_offset = out_slice_offset;
    ext_ptr = &ext_params;
  }

  return LaunchVarlenCausalConvWithStateKernel<CudaT>(
      Stream(context),
      reinterpret_cast<const CudaT*>(input_tensor->Data<T>()),
      weight_is_f32_mismatch ? nullptr : reinterpret_cast<const CudaT*>(weight_tensor->Data<T>()),
      bias_tensor ? reinterpret_cast<const CudaT*>(bias_tensor->Data<T>()) : nullptr,
      reinterpret_cast<const CudaT*>(initial_state_tensor->Data<T>()),
      reinterpret_cast<CudaT*>(output_tensor->MutableData<T>()),
      reinterpret_cast<CudaT*>(final_state_tensor->MutableData<T>()),
      state_update_capacity_ > 0 && state_update_tensor
          ? reinterpret_cast<CudaT*>(state_update_tensor->MutableData<T>())
          : nullptr,
      cu_seqlens_tensor->Data<int32_t>(),
      capture_count_tensor ? capture_count_tensor->Data<int32_t>() : nullptr,
      batch_size,
      static_cast<int>(total_tokens_64),
      all_ones,
      channels,
      kernel_size,
      dilation_,
      apply_silu,
      GetDeviceProp().maxThreadsPerBlock,
      state_update_capacity_,
      kernel_delta_tensor ? reinterpret_cast<const CudaT*>(kernel_delta_tensor->Data<T>()) : nullptr,
      previous_mask_tensor ? reinterpret_cast<const CudaT*>(previous_mask_tensor->Data<T>()) : nullptr,
      projected_taps, groups, group_size_, delta_offset_, ext_ptr,
      pending_state_update_tensor ? reinterpret_cast<const CudaT*>(pending_state_update_tensor->Data<T>()) : nullptr,
      pending_count_tensor ? pending_count_tensor->Data<int32_t>() : nullptr,
      tree_parent_ids_tensor ? tree_parent_ids_tensor->Data<int32_t>() : nullptr);
}

}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
