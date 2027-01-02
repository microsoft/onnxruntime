// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "contrib_ops/cuda/bert/gated_delta_net.h"
#include "contrib_ops/cuda/bert/tree_parent_ids_cuda_helper.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <type_traits>

#include "contrib_ops/cuda/bert/gated_delta_net_impl.h"
#include "contrib_ops/cuda/cuda_session_options.h"
#include "core/providers/cuda/cuda_common.h"
#include "core/providers/cuda/cuda_type_conversion.h"
#include "core/providers/cuda/decode_active_rows.h"
#include "core/platform/env_var_utils.h"

namespace onnxruntime {
namespace contrib {
namespace cuda {

using onnxruntime::cuda::CudaKernel;
using onnxruntime::cuda::OrtToCudaType;
namespace gdn = gated_delta_net;

#define REGISTER_KERNEL_TYPED(T)                                           \
  ONNX_OPERATOR_TYPED_KERNEL_EX(                                           \
      GatedDeltaNet,                                                       \
      kMSDomain,                                                           \
      1,                                                                   \
      T,                                                                   \
      kCudaExecutionProvider,                                              \
      (*KernelDefBuilder::Create())                                        \
          .TypeConstraint("T", DataTypeImpl::GetTensorType<T>())           \
          .TypeConstraint("TS", DataTypeImpl::GetTensorType<float>())      \
          .TypeConstraint("TG", {DataTypeImpl::GetTensorType<float>(),     \
                                 DataTypeImpl::GetTensorType<MLFloat16>(), \
                                 DataTypeImpl::GetTensorType<BFloat16>()}) \
          .TypeConstraint("TI", DataTypeImpl::GetTensorType<int32_t>())    \
          .InputMemoryType(OrtMemTypeCPUInput, 10)                         \
          .MayInplace(6, 1),                                               \
      GatedDeltaNet<T>);

REGISTER_KERNEL_TYPED(float)
REGISTER_KERNEL_TYPED(MLFloat16)
REGISTER_KERNEL_TYPED(BFloat16)

template <typename T>
GatedDeltaNet<T>::GatedDeltaNet(const OpKernelInfo& info) : CudaKernel(info) {
  const std::string rule = info.GetAttrOrDefault<std::string>("update_rule", "gated_delta");
  if (rule == "linear") {
    update_rule_ = gdn::UpdateRule::kLinear;
  } else if (rule == "gated") {
    update_rule_ = gdn::UpdateRule::kGated;
  } else if (rule == "delta") {
    update_rule_ = gdn::UpdateRule::kDelta;
  } else if (rule == "gated_delta") {
    update_rule_ = gdn::UpdateRule::kGatedDelta;
  } else {
    ORT_THROW("update_rule must be one of: linear, gated, delta, gated_delta");
  }

  const std::string gate = info.GetAttrOrDefault<std::string>("gate_activation", "none");
  if (gate == "none") {
    gate_activation_ = gdn::GateActivation::kNone;
  } else if (gate == "softplus" || gate == "qwen") {
    gate_activation_ = gdn::GateActivation::kSoftplusDecay;
  } else if (gate == "sigmoid" || gate == "kda") {
    gate_activation_ = gdn::GateActivation::kSigmoidDecay;
  } else {
    ORT_THROW("gate_activation must be one of: none, softplus (alias: qwen), sigmoid (alias: kda)");
  }
  gate_lower_bound_ = info.GetAttrOrDefault<float>("gate_lower_bound", -5.0f);
  ORT_ENFORCE(std::isfinite(gate_lower_bound_) && gate_lower_bound_ < 0.0f,
              "gate_lower_bound must be finite and negative");

  const std::string beta = info.GetAttrOrDefault<std::string>("beta_activation", "none");
  if (beta == "none") {
    beta_activation_ = gdn::BetaActivation::kNone;
  } else if (beta == "sigmoid") {
    beta_activation_ = gdn::BetaActivation::kSigmoid;
  } else {
    ORT_THROW("beta_activation must be one of: none, sigmoid");
  }

  scale_ = info.GetAttrOrDefault<float>("scale", 0.0f);
  const int64_t chunk_size = info.GetAttrOrDefault<int64_t>("chunk_size", 64);
  ORT_ENFORCE(chunk_size > 0 && chunk_size <= std::numeric_limits<int>::max(),
              "chunk_size must be positive and fit in int32, got ", chunk_size);
  chunk_size_ = static_cast<int>(chunk_size);
  const int64_t state_update_capacity =
      info.GetAttrOrDefault<int64_t>("state_update_capacity", 0);
  ORT_ENFORCE(state_update_capacity >= 0 && state_update_capacity <= std::numeric_limits<int>::max(),
              "state_update_capacity must be non-negative and fit in int32, got ", state_update_capacity);
  state_update_capacity_ = static_cast<int>(state_update_capacity);
  qk_l2_norm_ = info.GetAttrOrDefault<int64_t>("qk_l2_norm", 0) != 0;

  forced_engine_ = gdn::EngineFromName(
      ParseEnvironmentVariableWithDefault<std::string>("ORT_GDN_PLAN", ""));
  reg16_split_enabled_ = ReadCudaSessionSwitch(
      info, kOrtSessionOptionsCudaGatedDeltaNetReg16Prefill, "ORT_GDN_REG16_PREFILL", GetDeviceProp().major != 9);

  const auto from_config =
      info.GetConfigOptions().GetConfigEntry(gdn::kGatedDeltaNetBf16PrecisionConfig);
  if (from_config.has_value()) {
    ORT_ENFORCE(gdn::TryParseBf16Precision(*from_config, &bf16_precision_),
                gdn::kGatedDeltaNetBf16PrecisionConfig,
                " must be one of: fp32, fp16, bf16, got '", *from_config, "'");
    has_session_bf16_precision_ = true;
  } else {
    const std::string env_val =
        ParseEnvironmentVariableWithDefault<std::string>(gdn::kGatedDeltaNetBf16PrecisionEnv, "");
    if (!env_val.empty()) {
      ORT_ENFORCE(gdn::TryParseBf16Precision(env_val, &bf16_precision_),
                  gdn::kGatedDeltaNetBf16PrecisionEnv,
                  " must be one of: fp32, fp16, bf16, got '", env_val, "'");
    }
  }
  fp16_state_guard_ = ReadCudaSessionSwitch(info, kOrtSessionOptionsCudaGatedDeltaNetFp16StateGuard,
                                            "ORT_GDN_FP16_STATE_GUARD", true);
}

template <typename T>
Status GatedDeltaNet<T>::ComputeInternal(OpKernelContext* context) const {
  typedef typename OrtToCudaType<T>::type CudaT;

  const Tensor* query = context->Input<Tensor>(0);
  const Tensor* key = context->Input<Tensor>(1);
  const Tensor* value = context->Input<Tensor>(2);
  const Tensor* cu_seqlens = context->Input<Tensor>(3);
  const Tensor* decay = context->Input<Tensor>(4);
  const Tensor* beta = context->Input<Tensor>(5);
  const Tensor* initial_state = context->Input<Tensor>(6);
  const Tensor* a_log = context->Input<Tensor>(7);
  const Tensor* dt_bias = context->Input<Tensor>(8);
  const Tensor* capture_count = context->Input<Tensor>(9);
  const Tensor* state_update_active = context->Input<Tensor>(10);

  ORT_RETURN_IF_NOT(query != nullptr, "query is required");
  for (const Tensor* gate : {decay, beta}) {
    ORT_RETURN_IF_NOT(gate == nullptr || gate->IsDataType<float>() ||
                          gate->GetElementType() == query->GetElementType(),
                      "decay and beta must be float or match the query element type");
  }

  ORT_RETURN_IF_NOT((state_update_capacity_ > 0) == (capture_count != nullptr),
                    "capture_count must be present exactly when state_update_capacity is positive");

  const bool needs_decay =
      update_rule_ == gdn::UpdateRule::kGated ||
      update_rule_ == gdn::UpdateRule::kGatedDelta;
  const bool needs_beta =
      update_rule_ == gdn::UpdateRule::kDelta ||
      update_rule_ == gdn::UpdateRule::kGatedDelta;
  ORT_RETURN_IF_NOT(needs_decay == (decay != nullptr),
                    "decay input presence must match update_rule");
  ORT_RETURN_IF_NOT(needs_beta == (beta != nullptr),
                    "beta input presence must match update_rule");

  const bool is_packed_qkv = key == nullptr && value == nullptr;
  ORT_RETURN_IF_NOT(is_packed_qkv || (key != nullptr && value != nullptr),
                    "key and value must be both present or both absent");

  const auto& q_shape = query->Shape();
  const size_t qkv_rank = q_shape.NumDimensions();
  ORT_RETURN_IF_NOT(is_packed_qkv ? (qkv_rank == 2 || qkv_rank == 3) : (qkv_rank == 3 || qkv_rank == 4),
                    is_packed_qkv
                        ? "packed QKV must be rank 2 [total_tokens, packed_size] or rank 3 "
                          "[batch, sequence, packed_size]"
                        : "query, key and value must be rank 3 [total_tokens, num_heads, head_size] or "
                          "rank 4 [batch, sequence, num_heads, head_size]");

  // Leading token axes: one when packed, two when the batch and sequence axes are explicit.
  // Both spellings have the identical token-major memory layout, so only the shapes differ.
  const size_t token_dims = qkv_rank - (is_packed_qkv ? 1 : 2);
  const int64_t total_tokens = q_shape.SizeToDimension(token_dims);
  const int64_t max_int = std::numeric_limits<int>::max();
  ORT_RETURN_IF_NOT(total_tokens > 0 && total_tokens <= max_int,
                    "total_tokens must be positive and fit in int32");

  int num_heads_q = 0;
  int num_heads_k = 0;
  int num_heads_v = 0;
  int head_size_qk = 0;
  int head_size_v = 0;
  if (is_packed_qkv) {
    ORT_RETURN_IF_NOT(initial_state != nullptr,
                      "initial_state is required to derive packed QKV dimensions");
    const auto& state_shape = initial_state->Shape();
    ORT_RETURN_IF_NOT(state_shape.NumDimensions() == 4,
                      "initial_state must be rank 4 [batch, num_heads_v, head_size_v, head_size_qk]");
    ORT_RETURN_IF_NOT(state_shape[1] > 0 && state_shape[1] <= max_int &&
                          state_shape[2] > 0 && state_shape[2] <= max_int &&
                          state_shape[3] > 0 && state_shape[3] <= max_int,
                      "packed QKV head counts and head sizes must be positive and fit in int32");
    num_heads_v = static_cast<int>(state_shape[1]);
    head_size_v = static_cast<int>(state_shape[2]);
    head_size_qk = static_cast<int>(state_shape[3]);
    const int64_t packed_size = q_shape[token_dims];
    const int64_t value_size = static_cast<int64_t>(num_heads_v) * head_size_v;
    ORT_RETURN_IF_NOT(packed_size > value_size &&
                          (packed_size - value_size) % (2 * head_size_qk) == 0,
                      "packed QKV last dimension must be 2 * num_heads_q * head_size_qk + "
                      "num_heads_v * head_size_v");
    num_heads_q = static_cast<int>((packed_size - value_size) / (2 * head_size_qk));
    num_heads_k = num_heads_q;
  } else {
    const auto& k_shape = key->Shape();
    const auto& v_shape = value->Shape();
    ORT_RETURN_IF_NOT(k_shape.NumDimensions() == qkv_rank && v_shape.NumDimensions() == qkv_rank,
                      "query, key and value must have the same rank");
    ORT_RETURN_IF_NOT(k_shape.SizeToDimension(token_dims) == total_tokens &&
                          v_shape.SizeToDimension(token_dims) == total_tokens,
                      "query, key and value must agree on total_tokens");
    ORT_RETURN_IF_NOT(q_shape[token_dims] <= max_int && k_shape[token_dims] <= max_int &&
                          v_shape[token_dims] <= max_int && q_shape[token_dims + 1] <= max_int &&
                          v_shape[token_dims + 1] <= max_int,
                      "head counts and head sizes must fit in int32");
    num_heads_q = static_cast<int>(q_shape[token_dims]);
    num_heads_k = static_cast<int>(k_shape[token_dims]);
    num_heads_v = static_cast<int>(v_shape[token_dims]);
    head_size_qk = static_cast<int>(q_shape[token_dims + 1]);
    head_size_v = static_cast<int>(v_shape[token_dims + 1]);
    ORT_RETURN_IF_NOT(k_shape[token_dims + 1] == head_size_qk,
                      "key head_size must equal query head_size");
  }

  ORT_RETURN_IF_NOT(num_heads_q == num_heads_k,
                    "num_heads_q (", num_heads_q, ") must equal num_heads_k (", num_heads_k, ")");
  ORT_RETURN_IF_NOT(num_heads_v > 0 && num_heads_q > 0 && num_heads_v % num_heads_q == 0,
                    "num_heads_v (", num_heads_v, ") must be a positive multiple of num_heads_q (",
                    num_heads_q, ")");

  if (initial_state != nullptr) {
    const size_t r = initial_state->Shape().NumDimensions();
    ORT_RETURN_IF_NOT(r == 4,
                      "initial_state must be rank 4 [batch, num_heads_v, head_size_v, "
                      "head_size_qk]");
  }

  int64_t batch_dim = 1;
  if (cu_seqlens != nullptr) {
    ORT_RETURN_IF_NOT(token_dims == 1,
                      "cu_seqlens describes ragged packing, so query/key/value must be rank 3");
    ORT_RETURN_IF_NOT(cu_seqlens->Shape().NumDimensions() == 1 && cu_seqlens->Shape()[0] >= 2,
                      "cu_seqlens must be rank 1 with at least 2 elements");
    batch_dim = cu_seqlens->Shape()[0] - 1;
  } else if (token_dims == 2) {
    batch_dim = q_shape[0];
  } else {
    // Uniform packing. The batch size comes from the state, which GenAI always binds.
    ORT_RETURN_IF_NOT(initial_state != nullptr,
                      "cu_seqlens is absent, so initial_state is required to determine batch size");
    batch_dim = initial_state->Shape()[initial_state->Shape().NumDimensions() - 4];
  }
  ORT_RETURN_IF_NOT(batch_dim > 0 && batch_dim <= max_int,
                    "batch size must be positive and fit in int32");
  const int batch = static_cast<int>(batch_dim);
  if (cu_seqlens == nullptr && token_dims == 1) {
    ORT_RETURN_IF_NOT(batch > 0 && total_tokens % batch == 0,
                      "total_tokens (", total_tokens, ") must be divisible by batch (", batch, ")");
  }

  if (initial_state != nullptr) {
    const auto& s = initial_state->Shape();
    const size_t o = s.NumDimensions() - 4;
    ORT_RETURN_IF_NOT(s[o] == batch && s[o + 1] == num_heads_v && s[o + 2] == head_size_v &&
                          s[o + 3] == head_size_qk,
                      "initial_state must be [batch, num_heads_v, head_size_v, head_size_qk] "
                      "(V-major)");
  }

  // decay and beta carry the same leading token axes as query/key/value; a trailing
  // head_size_qk axis makes the decay per key dimension.
  const bool decay_per_key_dim =
      decay != nullptr && decay->Shape().NumDimensions() == token_dims + 2;
  if (decay != nullptr) {
    const auto& d = decay->Shape();
    ORT_RETURN_IF_NOT(d.NumDimensions() == token_dims + 1 || decay_per_key_dim,
                      "decay must be [...tokens, num_heads_v] or "
                      "[...tokens, num_heads_v, head_size_qk]");
    ORT_RETURN_IF_NOT(d.SizeToDimension(token_dims) == total_tokens && d[token_dims] == num_heads_v,
                      "decay must be [...tokens, num_heads_v] or "
                      "[...tokens, num_heads_v, head_size_qk]");
    if (decay_per_key_dim) {
      ORT_RETURN_IF_NOT(d[token_dims + 1] == head_size_qk,
                        "per-key-dim decay last axis must be head_size_qk");
    }
  }
  if (beta != nullptr) {
    const auto& b = beta->Shape();
    ORT_RETURN_IF_NOT(b.NumDimensions() == token_dims + 1 &&
                          b.SizeToDimension(token_dims) == total_tokens &&
                          b[token_dims] == num_heads_v,
                      "beta must be [...tokens, num_heads_v]");
  }
  bool dt_bias_per_key_dim = false;
  if (gate_activation_ == gdn::GateActivation::kSoftplusDecay ||
      gate_activation_ == gdn::GateActivation::kSigmoidDecay) {
    ORT_RETURN_IF_NOT(a_log != nullptr && dt_bias != nullptr,
                      "gate_activation=softplus/sigmoid requires a_log and dt_bias");
    ORT_RETURN_IF_NOT(a_log->Shape().NumDimensions() == 1 && a_log->Shape()[0] == num_heads_v,
                      "a_log must be [num_heads_v]");
    const auto& dt_shape = dt_bias->Shape();
    const bool scalar_bias = dt_shape.NumDimensions() == 1 && dt_shape[0] == num_heads_v;
    const bool key_dim_bias =
        decay_per_key_dim &&
        ((dt_shape.NumDimensions() == 1 &&
          dt_shape[0] == static_cast<int64_t>(num_heads_v) * head_size_qk) ||
         (dt_shape.NumDimensions() == 2 && dt_shape[0] == num_heads_v &&
          dt_shape[1] == head_size_qk));
    ORT_RETURN_IF_NOT(scalar_bias || key_dim_bias,
                      "dt_bias must be [num_heads_v] or (for per-key-dim decay) "
                      "[num_heads_v, head_size_qk] / [num_heads_v * head_size_qk]");
    dt_bias_per_key_dim = key_dim_bias;
  } else {
    ORT_RETURN_IF_NOT(a_log == nullptr && dt_bias == nullptr,
                      "a_log and dt_bias require gate_activation=softplus or sigmoid");
  }

  if (capture_count != nullptr) {
    ORT_RETURN_IF_NOT(capture_count->Shape().NumDimensions() == 1 &&
                          capture_count->Shape()[0] == batch,
                      "capture_count must be [batch]");
  }
  if (state_update_active != nullptr) {
    ORT_RETURN_IF_NOT(state_update_active->Shape().NumDimensions() == 1 &&
                          state_update_active->Shape()[0] == 1,
                      "state_update_active must be [1]");
  }
  const Tensor* pending_state_update = context->Input<Tensor>(11);
  const Tensor* pending_count = context->Input<Tensor>(12);
  const Tensor* tree_parent_ids = context->InputCount() > 13 ? context->Input<Tensor>(13) : nullptr;
  // Equal-length sequences longer than any tree (32 rows) can only be linear, e.g. the prefill chunks of a
  // tree-capable graph: run the linear engines so prefill keeps the chunked algorithm and its numerics.
  if (tree_parent_ids != nullptr && cu_seqlens == nullptr && total_tokens > 32LL * batch) tree_parent_ids = nullptr;
  ORT_RETURN_IF_NOT((pending_state_update == nullptr) == (pending_count == nullptr),
                    "pending_state_update and pending_count must be provided together");
  if (tree_parent_ids != nullptr) {
    ORT_RETURN_IF(state_update_capacity_ > 32,
                  "GatedDeltaNet: tree_parent_ids requires state_update_capacity <= 32, got ", state_update_capacity_);
    ORT_RETURN_IF_NOT(tree_parent_ids->Shape() == TensorShape({total_tokens}),
                      "tree_parent_ids must have shape [total_tokens]");
    bool has_tree_rows = true;
    ORT_RETURN_IF_ERROR(ValidateTreeParentIdsCuda(
        Stream(context), "GatedDeltaNet", tree_parent_ids->Data<int32_t>(),
        cu_seqlens != nullptr ? cu_seqlens->Data<int32_t>() : nullptr,
        batch, total_tokens, cu_seqlens == nullptr ? (total_tokens / batch) : 0, &has_tree_rows));
    // An eager step whose sequences are all linear (-2) runs the linear engines too.
    if (!has_tree_rows) tree_parent_ids = nullptr;
  }
  if (pending_count != nullptr) {
    ORT_RETURN_IF_NOT(state_update_capacity_ > 0,
                      "pending_state_update requires a positive state_update_capacity");
    ORT_RETURN_IF_NOT(initial_state != nullptr, "pending_state_update requires initial_state");
    ORT_RETURN_IF_NOT(pending_count->Shape().NumDimensions() == 1 && pending_count->Shape()[0] == batch,
                      "pending_count must be [batch]");
  }

  const int out_heads = std::max(num_heads_q, num_heads_v);
  TensorShapeVector out_dims(q_shape.GetDims().begin(), q_shape.GetDims().begin() + token_dims);
  out_dims.push_back(out_heads);
  out_dims.push_back(head_size_v);
  Tensor* output = context->Output(0, TensorShape(out_dims));

  TensorShape state_shape{batch, num_heads_v, head_size_v, head_size_qk};
  Tensor* final_state = context->Output(1, state_shape);

  const int64_t decay_capture_width =
      decay_per_key_dim ? static_cast<int64_t>(num_heads_v) * head_size_qk : num_heads_v;
  const int64_t state_update_width = static_cast<int64_t>(state_update_capacity_) *
                                     (decay_capture_width + num_heads_k * head_size_qk +
                                      num_heads_v * head_size_v);
  Tensor* state_update = context->Output(2, TensorShape{batch, state_update_width});
  if (pending_state_update != nullptr && state_update != nullptr) {
    // The kernels write captured transitions while other rows still read pending ones, and an inactive capture is
    // cleared first, so the two must not share memory.
    const auto pending_begin = reinterpret_cast<uintptr_t>(pending_state_update->DataRaw());
    const auto pending_end = pending_begin + pending_state_update->SizeInBytes();
    const auto update_begin = reinterpret_cast<uintptr_t>(state_update->DataRaw());
    const auto update_end = update_begin + state_update->SizeInBytes();
    ORT_RETURN_IF(std::max(pending_begin, update_begin) < std::min(pending_end, update_end),
                  "GatedDeltaNet: pending_state_update must not share memory with state_update");
  }
  if (pending_state_update != nullptr) {
    ORT_RETURN_IF_NOT(pending_state_update->Shape().NumDimensions() == 2 &&
                          pending_state_update->Shape()[0] == batch &&
                          pending_state_update->Shape()[1] == state_update_width,
                      "pending_state_update must be [batch, ", state_update_width, "]");
    ORT_RETURN_IF_NOT(final_state != nullptr, "pending_state_update requires the present_state output");
    // Blocks write final_state while other blocks still read pending transitions.
    const auto pending_begin = reinterpret_cast<uintptr_t>(pending_state_update->DataRaw());
    const auto pending_end = pending_begin + pending_state_update->SizeInBytes();
    const auto state_begin = reinterpret_cast<uintptr_t>(final_state->DataRaw());
    const auto state_end = state_begin + final_state->SizeInBytes();
    ORT_RETURN_IF(std::max(pending_begin, state_begin) < std::min(pending_end, state_end),
                  "GatedDeltaNet: pending_state_update must not share memory with final_state");
  }

  gdn::Descriptor desc{};
  desc.total_tokens = total_tokens;
  desc.batch = batch;
  desc.num_heads_q = num_heads_q;
  desc.num_heads_k = num_heads_k;
  desc.num_heads_v = num_heads_v;
  desc.head_size_qk = head_size_qk;
  desc.head_size_v = head_size_v;
  desc.chunk_size = chunk_size_;
  desc.state_update_capacity = state_update_capacity_;
  desc.state_update_active =
      state_update_capacity_ > 0 &&
      (state_update_active == nullptr || state_update_active->Data<int32_t>()[0] != 0);
  // Select tree-aware execution whenever tree_parent_ids is provided, regardless of capture activation or aggregate
  // batch length; each row's leading sentinel (-2) selects standard linear recurrence for long linear rows.
  desc.tree_verify = (tree_parent_ids != nullptr);
  desc.update_rule = update_rule_;
  desc.gate_activation = gate_activation_;
  desc.beta_activation = beta_activation_;
  desc.gate_lower_bound = gate_lower_bound_;
  if constexpr (std::is_same_v<T, MLFloat16>) {
    desc.io_type = gdn::IoType::kFloat16;
  } else if constexpr (std::is_same_v<T, BFloat16>) {
    desc.io_type = gdn::IoType::kBFloat16;
  } else {
    desc.io_type = gdn::IoType::kFloat;
  }
  desc.qk_l2_norm = qk_l2_norm_;
  desc.decay_per_key_dim = decay_per_key_dim;
  desc.dt_bias_per_key_dim = dt_bias_per_key_dim;
  desc.ragged = cu_seqlens != nullptr;
  desc.preferred_engine = forced_engine_;
  desc.fp16_state_guard = fp16_state_guard_;
  desc.bf16_precision = bf16_precision_;
  if (!has_session_bf16_precision_) {
    const std::string env_val =
        ParseEnvironmentVariableWithDefault<std::string>(gdn::kGatedDeltaNetBf16PrecisionEnv, "");
    if (!env_val.empty()) {
      ORT_RETURN_IF_NOT(
          gdn::TryParseBf16Precision(env_val, &desc.bf16_precision),
          gdn::kGatedDeltaNetBf16PrecisionEnv,
          " must be one of: fp32, fp16, bf16, got '", env_val, "'");
    }
  }

  const cudaDeviceProp& prop = GetDeviceProp();
  desc.sm_major = prop.major;
  desc.sm_minor = prop.minor;
  // The split engine reads packed values in place.
  const T* values = is_packed_qkv ? query->Data<T>() + 2 * static_cast<size_t>(num_heads_q) * head_size_qk
                                  : value->Data<T>();
  desc.reg16_split_available = reg16_split_enabled_ && gdn::Reg16SplitAvailable(desc, values, output->DataRaw());

  gdn::Plan plan = gdn::SelectPlan(desc, prop.sharedMemPerBlockOptin);
  if (forced_engine_ == gdn::Engine::kChunked ||
      forced_engine_ == gdn::Engine::kChunkedSplit) {
    ORT_RETURN_IF_NOT(
        plan.engine == forced_engine_,
        "GatedDeltaNet: the ", gdn::EngineName(forced_engine_),
        " engine cannot serve this descriptor (",
        plan.reject_reason ? plan.reject_reason : "no reason recorded", ")");
  } else if (forced_engine_ == gdn::Engine::kRecurrent) {
    plan.engine = gdn::Engine::kRecurrent;
    // Match the fallback path's kernel choice: the override must measure what the
    // heuristic would have run, not the generic kernel.
    plan.warp_specialized = gdn::RecurrentIsWarpSpecialized(head_size_qk);
    plan.state_update_tail_pass = false;
    plan.short_row_tail_pass = false;
  } else if (forced_engine_ == gdn::Engine::kCudnn) {
    plan.engine = gdn::Engine::kCudnn;
  }
  ORT_RETURN_IF_NOT(plan.supported, "GatedDeltaNet: no supported plan (",
                    plan.reject_reason ? plan.reject_reason : "unknown", ")");
  ORT_RETURN_IF_NOT(plan.engine != gdn::Engine::kCudnn,
                    "GatedDeltaNet: the cuDNN engine is reserved and not implemented");
  ORT_RETURN_IF(desc.tree_verify && !plan.warp_specialized,
                "GatedDeltaNet: tree_parent_ids requires head_size_qk in {64, 128, 256}");

  if (plan.engine == gdn::Engine::kRecurrent && !plan.warp_specialized) {
    const size_t smem = gdn::RecurrentSmemBytes(head_size_qk, head_size_v);
    ORT_RETURN_IF_NOT(smem <= prop.sharedMemPerBlockOptin,
                      "GatedDeltaNet: the recurrent engine needs ", smem,
                      " bytes of shared memory but the device allows ",
                      prop.sharedMemPerBlockOptin);
  }
  LOGS_DEFAULT(VERBOSE) << "GatedDeltaNet: using the " << gdn::EngineName(plan.engine) << " engine"
                        << (plan.reg16_split ? " with the register-resident kernels" : "");

  const size_t query_row_bytes = static_cast<size_t>(num_heads_q) * head_size_qk * sizeof(T);
  const size_t key_row_bytes = static_cast<size_t>(num_heads_k) * head_size_qk * sizeof(T);
  const size_t value_row_bytes = static_cast<size_t>(num_heads_v) * head_size_v * sizeof(T);
  const bool direct_packed_decode = is_packed_qkv && plan.engine == gdn::Engine::kRecurrent &&
                                    plan.warp_specialized && (total_tokens <= 8LL * batch || desc.tree_verify);
  const bool direct_packed_qkv =
      direct_packed_decode ||
      (is_packed_qkv &&
       (plan.engine == gdn::Engine::kChunked ||
        (plan.engine == gdn::Engine::kChunkedSplit && !desc.decay_per_key_dim)));
  const size_t unpacked_qkv_bytes = is_packed_qkv && !direct_packed_qkv
                                        ? static_cast<size_t>(total_tokens) *
                                              (query_row_bytes + key_row_bytes + value_row_bytes)
                                        : 0;
  IAllocatorUniquePtr<uint8_t> workspace;
  if (unpacked_qkv_bytes + plan.workspace_bytes > 0) {
    workspace = GetScratchBuffer<uint8_t>(unpacked_qkv_bytes + plan.workspace_bytes,
                                          GetComputeStream(context));
  }

  const cudaStream_t stream = Stream(context);
  const CudaT* query_data = reinterpret_cast<const CudaT*>(query->Data<T>());
  const CudaT* key_data = key != nullptr ? reinterpret_cast<const CudaT*>(key->Data<T>()) : nullptr;
  const CudaT* value_data = value != nullptr ? reinterpret_cast<const CudaT*>(value->Data<T>()) : nullptr;
  if (direct_packed_qkv) {
    key_data = query_data + query_row_bytes / sizeof(T);
    value_data = key_data + key_row_bytes / sizeof(T);
  } else if (is_packed_qkv) {
    const size_t packed_row_bytes = query_row_bytes + key_row_bytes + value_row_bytes;
    auto* unpacked_query = workspace.get();
    auto* unpacked_key = unpacked_query + static_cast<size_t>(total_tokens) * query_row_bytes;
    auto* unpacked_value = unpacked_key + static_cast<size_t>(total_tokens) * key_row_bytes;
    CUDA_RETURN_IF_ERROR(cudaMemcpy2DAsync(unpacked_query, query_row_bytes,
                                           query_data, packed_row_bytes, query_row_bytes,
                                           static_cast<size_t>(total_tokens), cudaMemcpyDeviceToDevice, stream));
    CUDA_RETURN_IF_ERROR(cudaMemcpy2DAsync(unpacked_key, key_row_bytes,
                                           reinterpret_cast<const uint8_t*>(query_data) + query_row_bytes,
                                           packed_row_bytes, key_row_bytes,
                                           static_cast<size_t>(total_tokens), cudaMemcpyDeviceToDevice, stream));
    CUDA_RETURN_IF_ERROR(cudaMemcpy2DAsync(unpacked_value, value_row_bytes,
                                           reinterpret_cast<const uint8_t*>(query_data) + query_row_bytes + key_row_bytes,
                                           packed_row_bytes, value_row_bytes,
                                           static_cast<size_t>(total_tokens), cudaMemcpyDeviceToDevice, stream));
    query_data = reinterpret_cast<const CudaT*>(unpacked_query);
    key_data = reinterpret_cast<const CudaT*>(unpacked_key);
    value_data = reinterpret_cast<const CudaT*>(unpacked_value);
  }

  gdn::VariantPack<CudaT> pack{};
  pack.query = query_data;
  pack.key = key_data;
  pack.value = value_data;
  pack.packed_qkv = direct_packed_qkv;
  pack.cu_seqlens = cu_seqlens != nullptr ? cu_seqlens->Data<int32_t>() : nullptr;
  pack.capture_count = desc.state_update_active ? capture_count->Data<int32_t>() : nullptr;
  pack.decay = decay != nullptr ? decay->DataRaw() : nullptr;
  pack.beta = beta != nullptr ? beta->DataRaw() : nullptr;
  const Tensor* gate = decay != nullptr ? decay : beta;
  pack.gates_in_input_type = gate != nullptr && !gate->IsDataType<float>();
  pack.initial_state = initial_state != nullptr ? initial_state->Data<float>() : nullptr;
  pack.a_log = a_log != nullptr ? a_log->Data<float>() : nullptr;
  pack.dt_bias = dt_bias != nullptr ? dt_bias->Data<float>() : nullptr;
  pack.output = reinterpret_cast<CudaT*>(output->MutableData<T>());
  pack.final_state = final_state != nullptr ? final_state->MutableData<float>() : nullptr;
  pack.state_update = state_update != nullptr ? state_update->MutableData<float>() : nullptr;
  if (pending_count != nullptr) {
    pack.pending_state_update = pending_state_update->Data<float>();
    pack.pending_count = pending_count->Data<int32_t>();
    // A row is only deferred when its transitions are returned in state_update; without that output the caller
    // could not advance the state later, so every row commits normally.
    pack.defer_state_update = state_update != nullptr;
  }
  // A batch-1 verify window only needs the rows the MoE offload computes (see VariantPack::active_rows and
  // core/providers/cuda/decode_active_rows.h).
  static const bool use_active_rows = ParseEnvironmentVariableWithDefault<int>("ORT_GDN_ACTIVE_ROWS", 1) != 0;
  if (use_active_rows && !desc.tree_verify && batch == 1 && total_tokens >= 2 && total_tokens <= 8) {
    pack.active_rows = onnxruntime::cuda::CapturedDecodeActiveRows(Stream(context));
  }
  pack.tree_parent_ids = (desc.tree_verify && tree_parent_ids != nullptr) ? tree_parent_ids->Data<int32_t>() : nullptr;

  // Only the inactive case is cleared. While capture is active the kernels write just the
  // captured prefix, and the schema declares the remaining entries unspecified.
  if (state_update != nullptr && state_update_capacity_ > 0 && !desc.state_update_active) {
    CUDA_RETURN_IF_ERROR(cudaMemsetAsync(pack.state_update, 0, state_update->SizeInBytes(), stream));
  }
  const float scale = scale_ != 0.0f ? scale_ : 1.0f / std::sqrt(static_cast<float>(head_size_qk));

  if (plan.workspace_bytes > 0) {
    pack.workspace = workspace.get() + unpacked_qkv_bytes;
  }

  return gdn::LaunchGatedDeltaNet<CudaT>(
      desc, plan, pack, scale, prop.maxThreadsPerBlock,
      static_cast<size_t>(prop.sharedMemPerBlockOptin), stream);
}

}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
