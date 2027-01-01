// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "contrib_ops/cuda/bert/engram_injection.h"

#include <type_traits>

#include "contrib_ops/cuda/bert/engram_injection_impl.h"
#include "core/providers/cuda/cuda_common.h"
#include "core/providers/cuda/cuda_type_conversion.h"

using namespace onnxruntime::cuda;

namespace onnxruntime {
namespace contrib {
namespace cuda {

#define REGISTER_KERNEL_TYPED(T)                                         \
  ONNX_OPERATOR_TYPED_KERNEL_EX(                                         \
      EngramInjection,                                                   \
      kMSDomain,                                                         \
      1,                                                                 \
      T,                                                                 \
      kCudaExecutionProvider,                                            \
      (*KernelDefBuilder::Create())                                      \
          .TypeConstraint("T", DataTypeImpl::GetTensorType<T>())         \
          .TypeConstraint("M", DataTypeImpl::GetTensorType<float>())     \
          .TypeConstraint("TI", DataTypeImpl::GetTensorType<int32_t>()), \
      EngramInjection<T>);

REGISTER_KERNEL_TYPED(BFloat16)
REGISTER_KERNEL_TYPED(MLFloat16)

#undef REGISTER_KERNEL_TYPED

template <typename T>
EngramInjection<T>::EngramInjection(const OpKernelInfo& info) : CudaKernel(info) {
  num_branches_ = info.GetAttrOrDefault<int64_t>("num_branches", 0);
  epsilon_ = info.GetAttrOrDefault<float>("epsilon", 1e-6f);
  score_divisor_ = info.GetAttrOrDefault<float>("score_divisor", 1.0f);
  score_epsilon_ = info.GetAttrOrDefault<float>("score_epsilon", 1e-6f);
  dilation_ = info.GetAttrOrDefault<int64_t>("dilation", 1);
  state_length_ = info.GetAttrOrDefault<int64_t>("state_length", 0);
  state_update_capacity_ = info.GetAttrOrDefault<int64_t>("state_update_capacity", 0);
  ORT_ENFORCE(num_branches_ > 0, "EngramInjection requires a positive num_branches");
  ORT_ENFORCE(score_divisor_ != 0.0f, "EngramInjection requires a score_divisor that is not zero");
  ORT_ENFORCE(dilation_ > 0 && state_update_capacity_ >= 0, "invalid dilation or state_update_capacity");
  if (state_length_ == 0) state_length_ = (engram::kTaps - 1) * dilation_;
  ORT_ENFORCE(state_length_ >= (engram::kTaps - 1) * dilation_,
              "EngramInjection needs a state_length of at least 3 * dilation, got ", state_length_);
  const Tensor* constant_input = nullptr;
  weights_are_constant_ = true;
  for (const int index : {4, 5, 6, 7}) {
    weights_are_constant_ = weights_are_constant_ && info.TryGetConstantInput(index, &constant_input);
  }
}

template <typename T>
Status EngramInjection<T>::ComputeInternal(OpKernelContext* context) const {
  using CudaT = std::conditional_t<std::is_same_v<T, MLFloat16>, half, __nv_bfloat16>;
  const Tensor* streams = context->Input<Tensor>(0);
  const Tensor* block_output = context->Input<Tensor>(1);
  const Tensor* post_gate = context->Input<Tensor>(2);
  const Tensor* memory = context->Input<Tensor>(3);
  const Tensor* key_scale = context->Input<Tensor>(4);
  const Tensor* query_scale = context->Input<Tensor>(5);
  const Tensor* value_scale = context->Input<Tensor>(6);
  const Tensor* conv_weight = context->Input<Tensor>(7);
  const Tensor* past_state = context->InputCount() > 8 ? context->Input<Tensor>(8) : nullptr;
  const Tensor* tree_parents = context->InputCount() > 9 ? context->Input<Tensor>(9) : nullptr;
  const Tensor* row_offsets = context->InputCount() > 10 ? context->Input<Tensor>(10) : nullptr;

  const TensorShape& shape = streams->Shape();
  ORT_RETURN_IF_NOT(shape.NumDimensions() == 3, "streams must have rank 3");
  const int64_t batch = shape[0], length = shape[1], channels = shape[2];
  const int64_t hidden = channels / num_branches_;
  ORT_RETURN_IF_NOT(channels > 0 && channels % num_branches_ == 0 && hidden % engram::kVector == 0 &&
                        hidden <= engram::kMaxHidden,
                    "EngramInjection supports a hidden size that is a multiple of 4 up to ", engram::kMaxHidden);
  // The convolution maps positions and the rows of the state to grid.y and batches to grid.z, which CUDA caps at 65535.
  ORT_RETURN_IF_NOT(batch < 65536 && length + state_length_ < 65536, "EngramInjection: too many positions");
  ORT_RETURN_IF_NOT((block_output == nullptr) == (post_gate == nullptr),
                    "block_output and post_gate must be given together");
  if (block_output != nullptr) {
    ORT_RETURN_IF_NOT(block_output->Shape() == TensorShape({batch, length, hidden}),
                      "block_output must have shape (batch, length, H)");
    ORT_RETURN_IF_NOT(post_gate->Shape() == TensorShape({batch, length, num_branches_}),
                      "post_gate must have shape (batch, length, num_branches)");
  }
  ORT_RETURN_IF_NOT(memory->Shape() == TensorShape({batch, length, channels + hidden}),
                    "memory must have shape (batch, length, (num_branches + 1) * H)");
  ORT_RETURN_IF_NOT(key_scale->Shape().Size() == channels && query_scale->Shape().Size() == channels &&
                        value_scale->Shape().Size() == channels,
                    "the scales must have num_branches * H values");
  ORT_RETURN_IF_NOT(conv_weight->Shape() == TensorShape({channels, 1, engram::kTaps}),
                    "conv_weight must have shape (num_branches * H, 1, ", engram::kTaps, ")");
  const TensorShape state_shape({batch, channels, state_length_});
  ORT_RETURN_IF_NOT(past_state == nullptr || past_state->Shape() == state_shape,
                    "past_state must have shape (batch, num_branches * H, state_length)");
  ORT_RETURN_IF_NOT(tree_parents == nullptr || tree_parents->Shape() == TensorShape({batch * length}),
                    "tree_parent_ids must have shape (batch * length)");
  if (row_offsets != nullptr) {
    ORT_RETURN_IF_NOT(row_offsets->Shape() == TensorShape({batch + 1}), "row_offsets must have shape (batch + 1)");
    // One request, or prompts: every request has `length` rows.
    if (batch == 1 || length > state_update_capacity_) row_offsets = nullptr;
    ORT_RETURN_IF(row_offsets != nullptr && tree_parents != nullptr && state_update_capacity_ > engram::kMaxTreeRows,
                  "row_offsets with tree_parent_ids need a state_update_capacity of at most ", engram::kMaxTreeRows);
  }
  // As in CausalConvWithState: a longer step is a prompt chunk, never a tree.
  if (length > engram::kMaxTreeRows) tree_parents = nullptr;

  Tensor* output = context->Output(0, shape);
  Tensor* present_state = context->Output(1, state_shape);
  Tensor* state_update = state_update_capacity_ > 0 && context->OutputCount() > 2
                             ? context->Output(2, TensorShape({batch, state_update_capacity_, channels}))
                             : nullptr;
  if (batch == 0) return Status::OK();
  ORT_RETURN_IF_NOT(length > 0, "EngramInjection requires at least one position");

  const auto data = [](const Tensor* t) { return t ? reinterpret_cast<const CudaT*>(t->Data<T>()) : nullptr; };
  const auto mutable_data = [](Tensor* t) { return t ? reinterpret_cast<CudaT*>(t->MutableData<T>()) : nullptr; };
  const size_t rows = static_cast<size_t>(batch * length);
  auto scratch = GetScratchBuffer<T>(rows * static_cast<size_t>(channels + num_branches_), GetComputeStream(context));

  engram::Args<CudaT> args{};
  args.streams = data(streams);
  args.block_output = data(block_output);
  args.post_gate = data(post_gate);
  args.memory = data(memory);
  args.key_scale = key_scale->Data<float>();
  args.query_scale = query_scale->Data<float>();
  args.value_scale = value_scale->Data<float>();
  args.conv_weight = data(conv_weight);
  args.past_state = data(past_state);
  args.tree_parents = tree_parents != nullptr ? tree_parents->Data<int32_t>() : nullptr;
  args.row_offsets = row_offsets != nullptr ? row_offsets->Data<int32_t>() : nullptr;
  args.output = mutable_data(output);
  args.present_state = mutable_data(present_state);
  args.state_update = mutable_data(state_update);
  args.normed = reinterpret_cast<CudaT*>(scratch.get());
  args.gates = args.normed + rows * static_cast<size_t>(channels);
  args.batch = narrow<int>(batch);
  args.length = narrow<int>(length);
  args.max_length = row_offsets != nullptr ? narrow<int>(state_update_capacity_) : args.length;
  args.branches = narrow<int>(num_branches_);
  args.hidden = narrow<int>(hidden);
  args.dilation = narrow<int>(dilation_);
  args.state_length = narrow<int>(state_length_);
  args.state_update_capacity = narrow<int>(state_update_capacity_);
  args.epsilon = epsilon_;
  args.score_divisor = score_divisor_;
  args.score_epsilon = score_epsilon_;
  return engram::Launch<CudaT>(Stream(context), args, weights_are_constant_);
}

}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
