// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "contrib_ops/cuda/bert/gated_delta_net_mixer.h"

#include <cmath>
#include <limits>
#include <string>
#include <type_traits>

#include "contrib_ops/cpu/bert/linear_attention_gates_helper.h"
#include "contrib_ops/cuda/bert/causal_conv_with_state_impl.h"
#include "contrib_ops/cuda/bert/gated_delta_net_impl.h"
#include "contrib_ops/cuda/bert/gated_delta_net_mixer_impl.h"
#include "contrib_ops/cuda/bert/linear_attention_gates_impl.h"
#include "contrib_ops/cuda/bert/tree_parent_ids_cuda_helper.h"
#include "contrib_ops/cuda/cuda_session_options.h"
#include "core/platform/env_var_utils.h"
#include "core/providers/cuda/cuda_common.h"
#include "core/providers/cuda/cuda_type_conversion.h"
#include "core/providers/cuda/decode_active_rows.h"

namespace onnxruntime {
namespace contrib {
namespace cuda {

using onnxruntime::cuda::CudaKernel;
using onnxruntime::cuda::OrtToCudaType;
namespace gdn = gated_delta_net;
namespace mixer = gated_delta_net_mixer;

namespace {

bool Overlaps(const Tensor& a, const Tensor& b) {
  const uintptr_t a_begin = reinterpret_cast<uintptr_t>(a.DataRaw());
  const uintptr_t b_begin = reinterpret_cast<uintptr_t>(b.DataRaw());
  return a.SizeInBytes() > 0 && b.SizeInBytes() > 0 && a_begin < b_begin + b.SizeInBytes() &&
         b_begin < a_begin + a.SizeInBytes();
}

}  // namespace

#define REGISTER_KERNEL_TYPED(T)                                        \
  ONNX_OPERATOR_TYPED_KERNEL_EX(                                        \
      GatedDeltaNetMixer,                                               \
      kMSDomain,                                                        \
      1,                                                                \
      T,                                                                \
      kCudaExecutionProvider,                                           \
      (*KernelDefBuilder::Create())                                     \
          .TypeConstraint("T", DataTypeImpl::GetTensorType<T>())        \
          .TypeConstraint("TS", DataTypeImpl::GetTensorType<float>())   \
          .TypeConstraint("TG", {DataTypeImpl::GetTensorType<float>(),  \
                                 DataTypeImpl::GetTensorType<T>()})     \
          .TypeConstraint("TI", DataTypeImpl::GetTensorType<int32_t>()) \
          .MayInplace(7, 2),                                            \
      GatedDeltaNetMixer<T>);

REGISTER_KERNEL_TYPED(float)
REGISTER_KERNEL_TYPED(MLFloat16)
REGISTER_KERNEL_TYPED(BFloat16)

template <typename T>
GatedDeltaNetMixer<T>::GatedDeltaNetMixer(const OpKernelInfo& info) : CudaKernel(info) {
  const int64_t state_length = info.GetAttrOrDefault<int64_t>("state_length", 0);
  ORT_ENFORCE(state_length >= 0 && state_length <= std::numeric_limits<int>::max(),
              "state_length must be non-negative, got ", state_length);
  state_length_attr_ = static_cast<int>(state_length);
  const int64_t capacity = info.GetAttrOrDefault<int64_t>("state_update_capacity", 0);
  ORT_ENFORCE(capacity >= 0 && capacity <= 8, "state_update_capacity must be in [0, 8], got ", capacity);
  state_update_capacity_ = static_cast<int>(capacity);
  if (state_update_capacity_ == 0) {
#ifdef BUILD_CUDA_EP_AS_PLUGIN
    const auto& kinfo = info.GetKernelInfo();
    const size_t num_outputs = kinfo.GetOutputCount();
    ORT_ENFORCE(num_outputs <= 3 || kinfo.GetOutputName(3).empty(),
                "GatedDeltaNetMixer: conv_state_update output requires state_update_capacity > 0");
    ORT_ENFORCE(num_outputs <= 4 || kinfo.GetOutputName(4).empty(),
                "GatedDeltaNetMixer: recurrent_state_update output requires state_update_capacity > 0");
#else
    const auto& outputs = info.node().OutputDefs();
    ORT_ENFORCE(outputs.size() <= 3 || !outputs[3]->Exists(),
                "GatedDeltaNetMixer: conv_state_update output requires state_update_capacity > 0");
    ORT_ENFORCE(outputs.size() <= 4 || !outputs[4]->Exists(),
                "GatedDeltaNetMixer: recurrent_state_update output requires state_update_capacity > 0");
#endif
  }
  scale_ = info.GetAttrOrDefault<float>("scale", 0.0f);
  epsilon_ = info.GetAttrOrDefault<float>("epsilon", 1e-6f);
  ORT_ENFORCE(std::isfinite(epsilon_) && epsilon_ >= 0.0f, "epsilon must be finite and non-negative");
  const auto activation = linear_attention_gates_helper::ParseGatedRMSNormActivationOrThrow(
      info.GetAttrOrDefault<std::string>("norm_activation", "silu"));
  silu_gate_ = activation == linear_attention_gates_helper::GatedRMSNormActivation::kSilu;
  const int64_t transpose = info.GetAttrOrDefault<int64_t>("transpose_value_heads", 0);
  ORT_ENFORCE(transpose == 0 || transpose == 1, "transpose_value_heads must be 0 or 1, got ", transpose);
  transpose_value_heads_ = transpose == 1;

  // The unfused path runs GatedDeltaNet, so it honors the same engine and precision settings.
  forced_engine_ = gdn::EngineFromName(ParseEnvironmentVariableWithDefault<std::string>("ORT_GDN_PLAN", ""));
  bf16_precision_ = gdn::Bf16Precision::kFp32;
  has_session_bf16_precision_ = false;
  const auto from_config = info.GetConfigOptions().GetConfigEntry(gdn::kGatedDeltaNetBf16PrecisionConfig);
  if (from_config.has_value()) {
    ORT_ENFORCE(gdn::TryParseBf16Precision(*from_config, &bf16_precision_), gdn::kGatedDeltaNetBf16PrecisionConfig,
                " must be one of: fp32, fp16, bf16, got '", *from_config, "'");
    has_session_bf16_precision_ = true;
  } else {
    const std::string env_val =
        ParseEnvironmentVariableWithDefault<std::string>(gdn::kGatedDeltaNetBf16PrecisionEnv, "");
    if (!env_val.empty()) {
      ORT_ENFORCE(gdn::TryParseBf16Precision(env_val, &bf16_precision_), gdn::kGatedDeltaNetBf16PrecisionEnv,
                  " must be one of: fp32, fp16, bf16, got '", env_val, "'");
    }
  }
  fp16_state_guard_ =
      ReadCudaSessionSwitch(info, kOrtSessionOptionsCudaGatedDeltaNetFp16StateGuard, "ORT_GDN_FP16_STATE_GUARD", true);
  const Tensor* constant_input = nullptr;
  conv_weight_is_constant_ = info.TryGetConstantInput(4, &constant_input);
  conv_bias_is_constant_ = info.TryGetConstantInput(5, &constant_input);
}

template <typename T>
Status GatedDeltaNetMixer<T>::ComputeInternal(OpKernelContext* context) const {
  const Tensor* projected = context->Input<Tensor>(0);
  const Tensor* z = context->Input<Tensor>(1);
  const Tensor* decay = context->Input<Tensor>(2);
  const Tensor* beta = context->Input<Tensor>(3);
  const Tensor* conv_weight = context->Input<Tensor>(4);
  const Tensor* conv_bias = context->Input<Tensor>(5);
  const Tensor* past_conv = context->Input<Tensor>(6);
  const Tensor* past_state = context->Input<Tensor>(7);
  const Tensor* a_log = context->Input<Tensor>(8);
  const Tensor* dt_bias = context->Input<Tensor>(9);
  const Tensor* norm_weight = context->Input<Tensor>(10);
  const Tensor* capture_count = context->Input<Tensor>(11);

  const auto optional_input = [context](int index) {
    return context->InputCount() > index ? context->Input<Tensor>(index) : nullptr;
  };
  const Tensor* pending_conv = optional_input(12);
  const Tensor* pending_state = optional_input(13);
  const Tensor* pending_count = optional_input(14);
  const Tensor* tree_parent_ids = optional_input(15);
  const Tensor* row_offsets = optional_input(16);

  ORT_RETURN_IF_NOT((state_update_capacity_ > 0) == (capture_count != nullptr),
                    "capture_count must be present exactly when state_update_capacity is positive");
  ORT_RETURN_IF_NOT((pending_conv != nullptr) == (pending_count != nullptr) &&
                        (pending_state != nullptr) == (pending_count != nullptr),
                    "pending_conv_state_update, pending_recurrent_state_update and pending_count must be provided "
                    "together");
  ORT_RETURN_IF_NOT(pending_count == nullptr || state_update_capacity_ > 0,
                    "the pending state updates require a positive state_update_capacity");
  const int64_t max_int = std::numeric_limits<int>::max();

  const auto& state_shape = past_state->Shape();
  ORT_RETURN_IF_NOT(state_shape.NumDimensions() == 4,
                    "past_recurrent_state must be [batch, num_heads_v, head_size_v, head_size_qk]");
  ORT_RETURN_IF_NOT(state_shape[0] > 0 && state_shape[0] <= 65535 && state_shape[1] > 0 &&
                        state_shape[1] <= max_int && state_shape[2] > 0 && state_shape[2] <= max_int &&
                        state_shape[3] > 0 && state_shape[3] <= max_int,
                    "past_recurrent_state dimensions must be positive, with a batch of at most 65535");
  const int batch = static_cast<int>(state_shape[0]);
  const int num_heads_v = static_cast<int>(state_shape[1]);
  const int head_size_v = static_cast<int>(state_shape[2]);
  const int head_size_qk = static_cast<int>(state_shape[3]);

  const auto& weight_shape = conv_weight->Shape();
  ORT_RETURN_IF_NOT(weight_shape.NumDimensions() == 3 && weight_shape[1] == 1 && weight_shape[2] > 0 &&
                        weight_shape[2] <= max_int && weight_shape[0] <= max_int,
                    "conv_weight must be [conv_channels, 1, kernel_size]");
  const int64_t conv_channels = weight_shape[0];
  const int kernel_size = static_cast<int>(weight_shape[2]);
  const int64_t value_width = static_cast<int64_t>(num_heads_v) * head_size_v;
  ORT_RETURN_IF_NOT(conv_channels > value_width && (conv_channels - value_width) % (2 * head_size_qk) == 0,
                    "conv_weight must have 2 * num_heads_qk * head_size_qk + num_heads_v * head_size_v channels");
  const int64_t num_heads_qk64 = (conv_channels - value_width) / (2 * head_size_qk);
  ORT_RETURN_IF_NOT(num_heads_qk64 > 0 && num_heads_v % num_heads_qk64 == 0,
                    "num_heads_v (", num_heads_v, ") must be a positive multiple of num_heads_qk (", num_heads_qk64,
                    ")");
  const int num_heads_qk = static_cast<int>(num_heads_qk64);
  const int state_length = state_length_attr_ > 0 ? state_length_attr_ : kernel_size - 1;
  ORT_RETURN_IF_NOT(state_length >= kernel_size - 1, "state_length (", state_length,
                    ") must be at least kernel_size - 1 (", kernel_size - 1, ")");

  const auto& proj_shape = projected->Shape();
  ORT_RETURN_IF_NOT(proj_shape.NumDimensions() == 3 && proj_shape[0] == batch,
                    "projected must be [batch, sequence_length, width]");
  ORT_RETURN_IF_NOT(proj_shape[1] > 0 && proj_shape[1] <= 65535, "sequence_length must be in [1, 65535]");
  const int seq_len = static_cast<int>(proj_shape[1]);
  const int64_t projected_width = proj_shape[2];
  ORT_RETURN_IF_NOT(projected_width == conv_channels + (z == nullptr ? value_width : 0),
                    "projected must be [batch, sequence_length, conv_channels] with input z, or "
                    "[batch, sequence_length, conv_channels + num_heads_v * head_size_v] without it");
  ORT_RETURN_IF_NOT(z == nullptr || z->Shape() == TensorShape({batch, seq_len, value_width}),
                    "z must be [batch, sequence_length, num_heads_v * head_size_v]");
  const int64_t decay_width = beta == nullptr ? 2LL * num_heads_v : num_heads_v;
  ORT_RETURN_IF_NOT(decay->Shape() == TensorShape({batch, seq_len, decay_width}),
                    "decay must be [batch, sequence_length, num_heads_v] with input beta, or "
                    "[batch, sequence_length, 2 * num_heads_v] without it");
  ORT_RETURN_IF_NOT(beta == nullptr || beta->Shape() == TensorShape({batch, seq_len, num_heads_v}),
                    "beta must be [batch, sequence_length, num_heads_v]");
  ORT_RETURN_IF_NOT(decay->IsDataType<float>() || decay->IsDataType<T>(), "decay must be float or T");
  ORT_RETURN_IF_NOT(beta == nullptr || beta->GetElementType() == decay->GetElementType(),
                    "beta must have the element type of decay");
  const size_t gate_bytes = decay->DataType()->Size();
  ORT_RETURN_IF_NOT(conv_bias == nullptr || conv_bias->Shape() == TensorShape({conv_channels}),
                    "conv_bias must be [conv_channels]");
  ORT_RETURN_IF_NOT(past_conv->Shape() == TensorShape({batch, conv_channels, state_length}),
                    "past_conv_state must be [batch, conv_channels, state_length]");
  ORT_RETURN_IF_NOT(a_log->Shape() == TensorShape({num_heads_v}) && dt_bias->Shape() == TensorShape({num_heads_v}),
                    "a_log and dt_bias must be [num_heads_v]");
  ORT_RETURN_IF_NOT(norm_weight->Shape() == TensorShape({head_size_v}), "norm_weight must be [head_size_v]");
  ORT_RETURN_IF_NOT(capture_count == nullptr || capture_count->Shape() == TensorShape({batch}),
                    "capture_count must be [batch]");

  // Requests of different lengths: only a decode step has them. A request keeps the whole captured window within the capacity.
  if (row_offsets != nullptr) {
    ORT_RETURN_IF_NOT(row_offsets->Shape() == TensorShape({static_cast<int64_t>(batch) + 1}), "row_offsets must be [batch + 1]");
    if (batch == 1 || seq_len > mixer::kMaxTokens) row_offsets = nullptr;  // one request, or a prompt: all have seq_len rows
  }

  if (pending_count != nullptr) {
    ORT_RETURN_IF_NOT(pending_conv->Shape() == TensorShape({batch, state_update_capacity_, conv_channels}),
                      "pending_conv_state_update must be [batch, state_update_capacity, conv_channels]");
    ORT_RETURN_IF_NOT(
        pending_state->Shape() ==
            TensorShape({batch, state_update_capacity_ * (num_heads_v + num_heads_qk64 * head_size_qk + value_width)}),
        "pending_recurrent_state_update must have the shape of recurrent_state_update");
    ORT_RETURN_IF_NOT(pending_count->Shape() == TensorShape({batch}), "pending_count must be [batch]");
  }

  // As in GatedDeltaNet: requests of more than 32 tokens and steps whose requests are all linear run as without trees.
  if (tree_parent_ids != nullptr && seq_len > tree_verify::kMaxTreeTokensPerSeq) tree_parent_ids = nullptr;
  if (tree_parent_ids != nullptr) {
    const int64_t tokens = static_cast<int64_t>(batch) * seq_len;
    ORT_RETURN_IF_NOT(tree_parent_ids->Shape() == TensorShape({tokens}),
                      "tree_parent_ids must be [batch * sequence_length]");
    bool has_tree_rows = true;
    ORT_RETURN_IF_ERROR(ValidateTreeParentIdsCuda(Stream(context), "GatedDeltaNetMixer",
                                                  tree_parent_ids->Data<int32_t>(),
                                                  row_offsets != nullptr ? row_offsets->Data<int32_t>() : nullptr, batch, tokens,
                                                  row_offsets != nullptr ? 0 : seq_len,
                                                  &has_tree_rows));
    if (!has_tree_rows) tree_parent_ids = nullptr;
  }

  // A batch-1 verify window only needs the rows the MoE offload computes, as in GatedDeltaNet (see
  // core/providers/cuda/decode_active_rows.h).
  static const bool use_active_rows = ParseEnvironmentVariableWithDefault<int>("ORT_GDN_ACTIVE_ROWS", 1) != 0;
  const int64_t* active_rows = nullptr;
  if (use_active_rows && batch == 1 && seq_len >= 2 && seq_len <= 8) {
    active_rows = onnxruntime::cuda::CapturedDecodeActiveRows(Stream(context));
  }

  Layout layout;
  layout.batch = batch;
  layout.seq_len = seq_len;
  layout.num_heads_qk = num_heads_qk;
  layout.num_heads_v = num_heads_v;
  layout.head_size_qk = head_size_qk;
  layout.head_size_v = head_size_v;
  layout.kernel_size = kernel_size;
  layout.state_length = state_length;
  layout.conv_channels = conv_channels;
  layout.value_width = value_width;
  layout.projected_width = projected_width;
  layout.z = z != nullptr ? z->DataRaw() : static_cast<const uint8_t*>(projected->DataRaw()) + conv_channels * static_cast<int64_t>(sizeof(T));
  layout.z_stride = z != nullptr ? value_width : projected_width;
  layout.beta = beta != nullptr ? beta->DataRaw() : static_cast<const uint8_t*>(decay->DataRaw()) + static_cast<int64_t>(num_heads_v) * gate_bytes;
  layout.gate_bytes = gate_bytes;
  layout.gates_in_input_type = !decay->IsDataType<float>();
  layout.decay_stride = decay_width;
  layout.beta_stride = beta != nullptr ? num_heads_v : decay_width;
  layout.active_rows = active_rows;
  layout.tree_parent_ids = tree_parent_ids != nullptr ? tree_parent_ids->Data<int32_t>() : nullptr;

  Tensor* output = context->Output(0, TensorShape({batch, seq_len, value_width}));
  Tensor* present_conv = context->Output(1, past_conv->Shape());
  Tensor* present_state = context->Output(2, state_shape);

  // Several thread blocks read the history of a convolution channel while one of them writes the channel's present
  // state, so the kernels read a copy of the history when present_conv_state is bound to the buffer of
  // past_conv_state.
  IAllocatorUniquePtr<uint8_t> history_copy;
  layout.conv_history = past_conv->DataRaw();
  if (Overlaps(*past_conv, *present_conv)) {
    history_copy = GetScratchBuffer<uint8_t>(past_conv->SizeInBytes(), GetComputeStream(context));
    CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(history_copy.get(), past_conv->DataRaw(), past_conv->SizeInBytes(),
                                         cudaMemcpyDeviceToDevice, Stream(context)));
    layout.conv_history = history_copy.get();
  }

  const bool aligned = ((reinterpret_cast<uintptr_t>(projected->DataRaw()) |
                         reinterpret_cast<uintptr_t>(layout.z) | reinterpret_cast<uintptr_t>(output->MutableDataRaw()) |
                         reinterpret_cast<uintptr_t>(norm_weight->DataRaw())) &
                        7u) == 0 &&
                       ((reinterpret_cast<uintptr_t>(past_state->DataRaw()) |
                         reinterpret_cast<uintptr_t>(present_state->MutableDataRaw())) &
                        15u) == 0 &&
                       layout.z_stride % 4 == 0 &&
                       // The keys of the pending transitions, which follow the decays, are read four at a time.
                       (pending_count == nullptr ||
                        ((reinterpret_cast<uintptr_t>(pending_state->DataRaw()) & 15u) == 0 &&
                         state_update_capacity_ * static_cast<int64_t>(num_heads_v) % 4 == 0));
  Tensor* conv_update = nullptr;
  Tensor* capsule = nullptr;
  if (state_update_capacity_ > 0) {
    conv_update = context->Output(3, TensorShape({batch, state_update_capacity_, conv_channels}));
    capsule = context->Output(4, TensorShape({batch, CapsuleWidth(layout)}));
  }
  bool prompt_kernel = false;
  if constexpr (std::is_same_v<T, BFloat16>) {
    if (seq_len >= gdn::kChunkedMinTokens) {
      gdn::Descriptor recurrence;
      ORT_RETURN_IF_ERROR(GetRecurrenceDescriptor(layout, recurrence));
      const cudaDeviceProp& prop = GetDeviceProp();
      const auto address = [](const Tensor* tensor) {
        return tensor != nullptr ? reinterpret_cast<uintptr_t>(tensor->DataRaw()) : uintptr_t{0};
      };
      // The kernel loads the projections and stores the captured keys 16 bytes at a time, and has the operand precision of
      // the bf16 setting. It runs one thread block per value head, so where GatedDeltaNet selects its split engine, which
      // fills a large GPU, the composition is faster.
      prompt_kernel = aligned && ((address(projected) | address(capsule)) & 15u) == 0 &&
                      (address(conv_update) & 7u) == 0 && projected_width % 8 == 0 &&
                      state_update_capacity_ * static_cast<int64_t>(num_heads_v) % 4 == 0 &&
                      recurrence.bf16_precision == gdn::Bf16Precision::kBf16 &&
                      forced_engine_ == gdn::Engine::kAuto && active_rows == nullptr && tree_parent_ids == nullptr &&
                      mixer::SupportsPromptKernel(prop.major, prop.sharedMemPerBlockOptin, batch, seq_len, num_heads_qk,
                                                  num_heads_v, head_size_qk, head_size_v, kernel_size, state_length,
                                                  state_update_capacity_) &&
                      gdn::SelectPlan(recurrence, prop.sharedMemPerBlockOptin).engine != gdn::Engine::kChunkedSplit;
    }
  }
  if (!aligned || (!prompt_kernel && !mixer::SupportsFused(batch, seq_len, num_heads_qk, num_heads_v, head_size_qk,
                                                           head_size_v, kernel_size, state_length, sizeof(T)))) {
    ORT_RETURN_IF(row_offsets != nullptr, "GatedDeltaNetMixer: row_offsets need the fused decode kernel");
    return ComputeUnfused(context, layout);
  }

  if constexpr (sizeof(T) == 2) {
    typedef typename OrtToCudaType<T>::type CudaT;
    if (!prompt_kernel && !mixer::FusedKernelAvailable<CudaT>(GetDeviceProp().major)) {
      ORT_RETURN_IF(row_offsets != nullptr, "GatedDeltaNetMixer: row_offsets need the fused decode kernel (sm_90 or later)");
      return ComputeUnfused(context, layout);
    }
    ORT_RETURN_IF_ERROR(CheckPendingUpdates(pending_conv, pending_state, conv_update, capsule));
    mixer::Params<CudaT> p;
    p.projected = reinterpret_cast<const CudaT*>(projected->Data<T>());
    p.z = static_cast<const CudaT*>(layout.z);
    p.decay = decay->DataRaw();
    p.beta = layout.beta;
    p.gates_in_input_type = layout.gates_in_input_type;
    p.conv_weight = reinterpret_cast<const CudaT*>(conv_weight->Data<T>());
    p.conv_bias = conv_bias != nullptr ? reinterpret_cast<const CudaT*>(conv_bias->Data<T>()) : nullptr;
    p.past_conv = static_cast<const CudaT*>(layout.conv_history);
    p.present_conv = reinterpret_cast<CudaT*>(present_conv->MutableData<T>());
    p.past_state = past_state->Data<float>();
    p.present_state = present_state->MutableData<float>();
    if (conv_update != nullptr) p.conv_update = reinterpret_cast<CudaT*>(conv_update->MutableData<T>());
    if (capsule != nullptr) {
      p.state_update = capsule->MutableData<float>();
      p.capture_count = capture_count != nullptr ? capture_count->Data<int32_t>() : nullptr;
    }
    if (pending_count != nullptr) {
      p.pending_conv = reinterpret_cast<const CudaT*>(pending_conv->Data<T>());
      p.pending_state = pending_state->Data<float>();
      p.pending_count = pending_count->Data<int32_t>();
      p.defers = conv_update != nullptr && capsule != nullptr;
      // The schema rules out that a node of this run writes the states and the pending updates.
      p.early_loads = conv_weight_is_constant_ && (conv_bias == nullptr || conv_bias_is_constant_);
    }
    p.a_log = a_log->Data<float>();
    p.dt_bias = dt_bias->Data<float>();
    p.norm_weight = reinterpret_cast<const CudaT*>(norm_weight->Data<T>());
    p.active_rows = active_rows;
    p.tree_parent_ids = layout.tree_parent_ids;
    p.row_offsets = row_offsets != nullptr ? row_offsets->Data<int32_t>() : nullptr;
    p.output = reinterpret_cast<CudaT*>(output->MutableData<T>());
    p.projected_stride = projected_width;
    p.z_stride = layout.z_stride;
    p.decay_stride = layout.decay_stride;
    p.beta_stride = layout.beta_stride;
    p.batch = batch;
    p.seq_len = seq_len;
    p.num_heads_qk = num_heads_qk;
    p.num_heads_v = num_heads_v;
    p.state_length = state_length;
    p.capacity = state_update_capacity_;
    p.scale = scale_ != 0.0f ? scale_ : 1.0f / std::sqrt(static_cast<float>(head_size_qk));
    p.epsilon = epsilon_;
    p.silu_gate = silu_gate_;
    p.transpose_heads = transpose_value_heads_;
    if constexpr (std::is_same_v<T, BFloat16>) {
      if (prompt_kernel) {
        IAllocatorUniquePtr<CudaT> folded_history;
        if (pending_count != nullptr) {
          // A prompt chunk is longer than any captured update, so its requests are not deferred: apply their pending
          // updates first.
          folded_history = GetScratchBuffer<CudaT>(static_cast<size_t>(batch * conv_channels * state_length),
                                                   GetComputeStream(context));
          ORT_RETURN_IF_ERROR(mixer::LaunchFoldConvHistory<CudaT>(p.past_conv, p.pending_conv, p.pending_count,
                                                                  folded_history.get(), batch,
                                                                  static_cast<int>(conv_channels), state_length,
                                                                  state_update_capacity_, Stream(context)));
          p.past_conv = folded_history.get();
          gdn::Descriptor desc{};
          desc.batch = batch;
          desc.num_heads_q = desc.num_heads_k = num_heads_qk;
          desc.num_heads_v = num_heads_v;
          desc.head_size_qk = head_size_qk;
          desc.head_size_v = head_size_v;
          desc.state_update_capacity = state_update_capacity_;
          gdn::VariantPack<CudaT> pack{};
          pack.initial_state = p.past_state;
          pack.final_state = p.present_state;
          pack.pending_state_update = p.pending_state;
          pack.pending_count = p.pending_count;
          ORT_RETURN_IF_ERROR(gdn::LaunchFoldPendingState<CudaT>(desc, pack, Stream(context)));
          p.past_state = p.present_state;
        }
        return mixer::LaunchGatedDeltaNetMixerPrompt(p, Stream(context));
      }
    }
    return mixer::LaunchGatedDeltaNetMixer<CudaT>(p, Stream(context));
  } else {
    return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL, "GatedDeltaNetMixer: the fused kernel needs a 16-bit type");
  }
}

template <typename T>
Status GatedDeltaNetMixer<T>::CheckPendingUpdates(const Tensor* pending_conv, const Tensor* pending_state,
                                                  const Tensor* conv_update, const Tensor* state_update) const {
  if (pending_state == nullptr) return Status::OK();
  // The kernels write captured rows while others still read pending ones.
  ORT_RETURN_IF((conv_update != nullptr && Overlaps(*pending_conv, *conv_update)) ||
                    (state_update != nullptr && Overlaps(*pending_state, *state_update)),
                "the pending state updates must not share memory with the state update outputs");
  return Status::OK();
}

template <typename T>
Status GatedDeltaNetMixer<T>::GetBf16Precision(gdn::Bf16Precision& precision) const {
  precision = bf16_precision_;
  if (!has_session_bf16_precision_) {
    const std::string env_val =
        ParseEnvironmentVariableWithDefault<std::string>(gdn::kGatedDeltaNetBf16PrecisionEnv, "");
    if (!env_val.empty()) {
      ORT_RETURN_IF_NOT(gdn::TryParseBf16Precision(env_val, &precision), gdn::kGatedDeltaNetBf16PrecisionEnv,
                        " must be one of: fp32, fp16, bf16, got '", env_val, "'");
    }
  }
  return Status::OK();
}

template <typename T>
Status GatedDeltaNetMixer<T>::GetRecurrenceDescriptor(const Layout& layout, gdn::Descriptor& desc) const {
  desc = {};
  desc.total_tokens = static_cast<int64_t>(layout.batch) * layout.seq_len;
  desc.batch = layout.batch;
  desc.num_heads_q = layout.num_heads_qk;
  desc.num_heads_k = layout.num_heads_qk;
  desc.num_heads_v = layout.num_heads_v;
  desc.head_size_qk = layout.head_size_qk;
  desc.head_size_v = layout.head_size_v;
  desc.chunk_size = 64;
  desc.state_update_capacity = state_update_capacity_;
  desc.state_update_active = state_update_capacity_ > 0;
  desc.update_rule = gdn::UpdateRule::kGatedDelta;
  desc.gate_activation = gdn::GateActivation::kSoftplusDecay;
  desc.beta_activation = gdn::BetaActivation::kSigmoid;
  if constexpr (std::is_same_v<T, MLFloat16>) {
    desc.io_type = gdn::IoType::kFloat16;
  } else if constexpr (std::is_same_v<T, BFloat16>) {
    desc.io_type = gdn::IoType::kBFloat16;
  } else {
    desc.io_type = gdn::IoType::kFloat;
  }
  desc.qk_l2_norm = true;
  desc.preferred_engine = forced_engine_;
  desc.fp16_state_guard = fp16_state_guard_;
  desc.sm_major = GetDeviceProp().major;
  desc.sm_minor = GetDeviceProp().minor;
  return GetBf16Precision(desc.bf16_precision);
}

template <typename T>
Status GatedDeltaNetMixer<T>::ComputeUnfused(OpKernelContext* context, const Layout& layout) const {
  typedef typename OrtToCudaType<T>::type CudaT;
  const cudaStream_t stream = Stream(context);
  auto compute_stream = GetComputeStream(context);

  const Tensor* projected = context->Input<Tensor>(0);
  const Tensor* decay_input = context->Input<Tensor>(2);
  const Tensor* conv_weight = context->Input<Tensor>(4);
  const Tensor* conv_bias = context->Input<Tensor>(5);
  const Tensor* past_conv = context->Input<Tensor>(6);
  const Tensor* past_state = context->Input<Tensor>(7);
  const Tensor* a_log = context->Input<Tensor>(8);
  const Tensor* dt_bias = context->Input<Tensor>(9);
  const Tensor* norm_weight = context->Input<Tensor>(10);
  const Tensor* capture_count = context->Input<Tensor>(11);

  const int batch = layout.batch;
  const int seq_len = layout.seq_len;
  const int num_heads_v = layout.num_heads_v;
  const int head_size_qk = layout.head_size_qk;
  const int head_size_v = layout.head_size_v;
  const int64_t key_width = static_cast<int64_t>(layout.num_heads_qk) * head_size_qk;
  const int64_t value_width = layout.value_width;
  const int64_t conv_channels = layout.conv_channels;
  const int64_t tokens = static_cast<int64_t>(batch) * seq_len;
  // The tree kernels compute every row; the rows after the active ones are never committed.
  const int64_t* active_rows = layout.tree_parent_ids != nullptr ? nullptr : layout.active_rows;
  ORT_RETURN_IF_NOT(layout.projected_width <= std::numeric_limits<int>::max(), "projected width must fit in int32");

  Tensor* output = context->Output(0, TensorShape({batch, seq_len, value_width}));
  Tensor* present_conv = context->Output(1, past_conv->Shape());
  Tensor* present_state = context->Output(2, past_state->Shape());
  Tensor* conv_update = nullptr;
  Tensor* capsule = nullptr;
  if (state_update_capacity_ > 0) {
    conv_update = context->Output(3, TensorShape({batch, state_update_capacity_, conv_channels}));
    capsule = context->Output(4, TensorShape({batch, CapsuleWidth(layout)}));
  }

  const Tensor* pending_count = context->InputCount() > 14 ? context->Input<Tensor>(14) : nullptr;
  const Tensor* pending_state = pending_count != nullptr ? context->Input<Tensor>(13) : nullptr;
  const auto* conv_history = static_cast<const CudaT*>(layout.conv_history);
  IAllocatorUniquePtr<CudaT> folded_history;
  if (pending_count != nullptr) {
    const Tensor* pending_conv = context->Input<Tensor>(12);
    ORT_RETURN_IF_ERROR(CheckPendingUpdates(pending_conv, pending_state, conv_update, capsule));
    folded_history = GetScratchBuffer<CudaT>(static_cast<size_t>(batch * conv_channels * layout.state_length),
                                             compute_stream);
    ORT_RETURN_IF_ERROR(mixer::LaunchFoldConvHistory<CudaT>(
        conv_history, reinterpret_cast<const CudaT*>(pending_conv->Data<T>()), pending_count->Data<int32_t>(),
        folded_history.get(), batch, static_cast<int>(conv_channels), layout.state_length, state_update_capacity_,
        stream));
    conv_history = folded_history.get();
  }

  // CausalConvWithState(projected[..., :conv_channels]).
  auto conv_out = GetScratchBuffer<CudaT>(static_cast<size_t>(tokens * conv_channels), compute_stream);
  ORT_RETURN_IF_ERROR(LaunchCausalConvProjectionKernel<CudaT>(
      stream, reinterpret_cast<const CudaT*>(projected->Data<T>()),
      reinterpret_cast<const CudaT*>(conv_weight->Data<T>()),
      conv_bias != nullptr ? reinterpret_cast<const CudaT*>(conv_bias->Data<T>()) : nullptr,
      conv_history, conv_out.get(),
      reinterpret_cast<CudaT*>(present_conv->MutableData<T>()), batch, static_cast<int>(conv_channels), seq_len,
      layout.kernel_size, /*dilation=*/1, static_cast<int>(layout.projected_width), /*channel_offset=*/0,
      layout.state_length, /*state_channels_last=*/false, /*apply_silu=*/true,
      conv_update != nullptr ? reinterpret_cast<CudaT*>(conv_update->MutableData<T>()) : nullptr,
      state_update_capacity_, active_rows, layout.tree_parent_ids));

  // Without both state updates the caller could not commit the tokens later, so the states advance as usual.
  const bool defers = pending_count != nullptr && conv_update != nullptr && capsule != nullptr;
  if (defers) {
    ORT_RETURN_IF_ERROR(mixer::LaunchKeepDeferredConvHistory<CudaT>(
        conv_history, pending_count->Data<int32_t>(), capture_count->Data<int32_t>(), active_rows,
        reinterpret_cast<CudaT*>(present_conv->MutableData<T>()), batch, seq_len, static_cast<int>(conv_channels),
        layout.state_length, state_update_capacity_, stream));
  }

  // GatedDeltaNet reads dense [tokens, num_heads_v] gates; split the combined input.
  const size_t head_bytes = static_cast<size_t>(num_heads_v) * layout.gate_bytes;
  const void* decay = decay_input->DataRaw();
  const void* beta = layout.beta;
  IAllocatorUniquePtr<uint8_t> gate_buffer;
  if (layout.decay_stride != num_heads_v) {
    gate_buffer = GetScratchBuffer<uint8_t>(2 * static_cast<size_t>(tokens) * head_bytes, compute_stream);
    uint8_t* dense_decay = gate_buffer.get();
    uint8_t* dense_beta = dense_decay + static_cast<size_t>(tokens) * head_bytes;
    CUDA_RETURN_IF_ERROR(cudaMemcpy2DAsync(dense_decay, head_bytes, decay, layout.decay_stride * layout.gate_bytes,
                                           head_bytes, static_cast<size_t>(tokens), cudaMemcpyDeviceToDevice, stream));
    CUDA_RETURN_IF_ERROR(cudaMemcpy2DAsync(dense_beta, head_bytes, beta, layout.beta_stride * layout.gate_bytes,
                                           head_bytes, static_cast<size_t>(tokens), cudaMemcpyDeviceToDevice, stream));
    decay = dense_decay;
    beta = dense_beta;
  }

  // GatedDeltaNet with the packed QKV conv_out, as configured by the composition.
  gdn::Descriptor desc;
  ORT_RETURN_IF_ERROR(GetRecurrenceDescriptor(layout, desc));
  desc.tree_verify = layout.tree_parent_ids != nullptr;
  const cudaDeviceProp& prop = GetDeviceProp();
  gdn::Plan plan = gdn::SelectPlan(desc, prop.sharedMemPerBlockOptin);
  if (forced_engine_ == gdn::Engine::kChunked || forced_engine_ == gdn::Engine::kChunkedSplit) {
    ORT_RETURN_IF_NOT(plan.engine == forced_engine_, "GatedDeltaNetMixer: the ", gdn::EngineName(forced_engine_),
                      " engine cannot serve this descriptor (",
                      plan.reject_reason ? plan.reject_reason : "no reason recorded", ")");
  } else if (forced_engine_ == gdn::Engine::kRecurrent) {
    plan.engine = gdn::Engine::kRecurrent;
    plan.warp_specialized = gdn::RecurrentIsWarpSpecialized(head_size_qk);
    plan.state_update_tail_pass = false;
    plan.short_row_tail_pass = false;
  } else if (forced_engine_ == gdn::Engine::kCudnn) {
    plan.engine = gdn::Engine::kCudnn;
  }
  ORT_RETURN_IF_NOT(plan.supported, "GatedDeltaNetMixer: no supported plan (",
                    plan.reject_reason ? plan.reject_reason : "unknown", ")");
  ORT_RETURN_IF_NOT(plan.engine != gdn::Engine::kCudnn,
                    "GatedDeltaNetMixer: the cuDNN engine is reserved and not implemented");
  ORT_RETURN_IF(desc.tree_verify && !plan.warp_specialized,
                "GatedDeltaNetMixer: tree_parent_ids requires head_size_qk in {64, 128, 256}");
  if (plan.engine == gdn::Engine::kRecurrent && !plan.warp_specialized) {
    const size_t smem = gdn::RecurrentSmemBytes(head_size_qk, head_size_v);
    ORT_RETURN_IF_NOT(smem <= prop.sharedMemPerBlockOptin, "GatedDeltaNetMixer: the recurrent engine needs ", smem,
                      " bytes of shared memory but the device allows ", prop.sharedMemPerBlockOptin);
  }

  const size_t key_row_bytes = static_cast<size_t>(key_width) * sizeof(T);
  const size_t value_row_bytes = static_cast<size_t>(value_width) * sizeof(T);
  const bool direct_packed_decode = plan.engine == gdn::Engine::kRecurrent && plan.warp_specialized &&
                                    (tokens <= 8LL * batch || desc.tree_verify);
  if (active_rows != nullptr && !direct_packed_decode) {
    return ORT_MAKE_STATUS(
        ONNXRUNTIME, NOT_IMPLEMENTED,
        "GatedDeltaNetMixer: ep.cuda.decode_active_rows_ptr capture is unsupported for fallback geometries "
        "that cannot run the active-row-aware recurrent kernel.");
  }
  // The chunked engines read the packed convolution output in place, as for GatedDeltaNet with a packed query.
  const bool direct_packed_qkv = direct_packed_decode || plan.engine == gdn::Engine::kChunked ||
                                 (plan.engine == gdn::Engine::kChunkedSplit && !desc.decay_per_key_dim);
  const size_t unpacked_bytes =
      direct_packed_qkv ? 0 : static_cast<size_t>(tokens) * (2 * key_row_bytes + value_row_bytes);
  IAllocatorUniquePtr<uint8_t> workspace;
  if (unpacked_bytes + plan.workspace_bytes > 0) {
    workspace = GetScratchBuffer<uint8_t>(unpacked_bytes + plan.workspace_bytes, compute_stream);
  }
  const CudaT* query_data = conv_out.get();
  const CudaT* key_data = query_data + key_width;
  const CudaT* value_data = key_data + key_width;
  if (!direct_packed_qkv) {
    const size_t packed_row_bytes = static_cast<size_t>(conv_channels) * sizeof(T);
    auto* unpacked_query = workspace.get();
    auto* unpacked_key = unpacked_query + static_cast<size_t>(tokens) * key_row_bytes;
    auto* unpacked_value = unpacked_key + static_cast<size_t>(tokens) * key_row_bytes;
    const auto* packed = reinterpret_cast<const uint8_t*>(conv_out.get());
    CUDA_RETURN_IF_ERROR(cudaMemcpy2DAsync(unpacked_query, key_row_bytes, packed, packed_row_bytes, key_row_bytes,
                                           static_cast<size_t>(tokens), cudaMemcpyDeviceToDevice, stream));
    CUDA_RETURN_IF_ERROR(cudaMemcpy2DAsync(unpacked_key, key_row_bytes, packed + key_row_bytes, packed_row_bytes,
                                           key_row_bytes, static_cast<size_t>(tokens), cudaMemcpyDeviceToDevice,
                                           stream));
    CUDA_RETURN_IF_ERROR(cudaMemcpy2DAsync(unpacked_value, value_row_bytes, packed + 2 * key_row_bytes,
                                           packed_row_bytes, value_row_bytes, static_cast<size_t>(tokens),
                                           cudaMemcpyDeviceToDevice, stream));
    query_data = reinterpret_cast<const CudaT*>(unpacked_query);
    key_data = reinterpret_cast<const CudaT*>(unpacked_key);
    value_data = reinterpret_cast<const CudaT*>(unpacked_value);
  }

  auto core = GetScratchBuffer<CudaT>(static_cast<size_t>(tokens * value_width), compute_stream);
  gdn::VariantPack<CudaT> pack{};
  pack.query = query_data;
  pack.key = key_data;
  pack.value = value_data;
  pack.packed_qkv = direct_packed_qkv;
  pack.capture_count = capture_count != nullptr ? capture_count->Data<int32_t>() : nullptr;
  pack.decay = decay;
  pack.beta = beta;
  pack.gates_in_input_type = layout.gates_in_input_type;
  pack.initial_state = past_state->Data<float>();
  pack.a_log = a_log->Data<float>();
  pack.dt_bias = dt_bias->Data<float>();
  pack.output = core.get();
  pack.final_state = present_state->MutableData<float>();
  pack.state_update = capsule != nullptr ? capsule->MutableData<float>() : nullptr;
  pack.active_rows = active_rows;
  pack.tree_parent_ids = layout.tree_parent_ids;
  if (pending_count != nullptr) {
    pack.pending_state_update = pending_state->Data<float>();
    pack.pending_count = pending_count->Data<int32_t>();
    pack.mixer_deferral = true;
    pack.defer_state_update = defers;
  }
  if (plan.workspace_bytes > 0) pack.workspace = workspace.get() + unpacked_bytes;
  const float scale = scale_ != 0.0f ? scale_ : 1.0f / std::sqrt(static_cast<float>(head_size_qk));
  ORT_RETURN_IF_ERROR(gdn::LaunchGatedDeltaNet<CudaT>(desc, plan, pack, scale, prop.maxThreadsPerBlock,
                                                      static_cast<size_t>(prop.sharedMemPerBlockOptin), stream));
  conv_out.reset();

  // GatedRMSNorm(Heads(core), norm_weight, z).
  const auto* z_data = static_cast<const CudaT*>(layout.z);
  auto* output_data = reinterpret_cast<CudaT*>(output->MutableData<T>());
  const auto* weight_data = reinterpret_cast<const CudaT*>(norm_weight->Data<T>());
  const bool aligned = ((reinterpret_cast<uintptr_t>(z_data) | reinterpret_cast<uintptr_t>(output_data) |
                         reinterpret_cast<uintptr_t>(weight_data)) &
                        7u) == 0 &&
                       layout.z_stride % 4 == 0;
  if constexpr (sizeof(T) == 2) {
    if (head_size_v == mixer::kHeadSize && aligned) {
      return mixer::LaunchGatedDeltaNetMixerNorm<CudaT>(core.get(), z_data, layout.z_stride, weight_data, output_data,
                                                        tokens, layout.num_heads_qk, num_heads_v, epsilon_, silu_gate_,
                                                        transpose_value_heads_, stream);
    }
  }
  // Other shapes: put the heads in output order and the gate in a dense tensor, then run GatedRMSNorm's kernel.
  const CudaT* norm_input = core.get();
  IAllocatorUniquePtr<CudaT> permuted;
  if (transpose_value_heads_) {
    permuted = GetScratchBuffer<CudaT>(static_cast<size_t>(tokens * value_width), compute_stream);
    const int group_size = num_heads_v / layout.num_heads_qk;
    const size_t head_row_bytes = static_cast<size_t>(head_size_v) * sizeof(T);
    // Value head kh * G + r moves to r * num_heads_qk + kh: for each r, the num_heads_qk heads of every token.
    for (int r = 0; r < group_size; ++r) {
      cudaMemcpy3DParms copy{};
      copy.srcPtr = make_cudaPitchedPtr(core.get() + static_cast<int64_t>(r) * head_size_v,
                                        group_size * head_row_bytes, head_row_bytes, layout.num_heads_qk);
      copy.dstPtr = make_cudaPitchedPtr(permuted.get() + static_cast<int64_t>(r) * layout.num_heads_qk * head_size_v,
                                        head_row_bytes, head_row_bytes, num_heads_v);
      copy.extent = make_cudaExtent(head_row_bytes, layout.num_heads_qk, static_cast<size_t>(tokens));
      copy.kind = cudaMemcpyDeviceToDevice;
      CUDA_RETURN_IF_ERROR(cudaMemcpy3DAsync(&copy, stream));
    }
    norm_input = permuted.get();
  }
  const CudaT* gate = z_data;
  IAllocatorUniquePtr<CudaT> gate_dense;
  if (layout.z_stride != value_width) {
    gate_dense = GetScratchBuffer<CudaT>(static_cast<size_t>(tokens * value_width), compute_stream);
    CUDA_RETURN_IF_ERROR(cudaMemcpy2DAsync(gate_dense.get(), value_row_bytes, z_data, layout.z_stride * sizeof(T),
                                           value_row_bytes, static_cast<size_t>(tokens), cudaMemcpyDeviceToDevice,
                                           stream));
    gate = gate_dense.get();
  }
  return LaunchGatedRMSNormKernel<CudaT>(
      stream, output_data, norm_input, weight_data, gate, tokens * num_heads_v, head_size_v, epsilon_,
      silu_gate_ ? linear_attention_gates_helper::GatedRMSNormActivation::kSilu
                 : linear_attention_gates_helper::GatedRMSNormActivation::kSigmoid,
      prop.maxThreadsPerBlock);
}

template class GatedDeltaNetMixer<float>;
template class GatedDeltaNetMixer<MLFloat16>;
template class GatedDeltaNetMixer<BFloat16>;

}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
