// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "contrib_ops/cuda/math/router_gate_up_proj.h"

#include <cstdint>
#include <limits>
#include <type_traits>

#include "contrib_ops/cuda/math/router_gate_up_proj_impl.h"
#include "contrib_ops/cuda/quantization/q8_prefill_weight_range.h"
#include "contrib_ops/cuda/moe/decode_l2_prefetch.h"
#include "core/providers/cuda/cuda_common.h"

// Include env_var_utils.h after cuda_common.h (see hyper_connection_low_rank_mix_impl.cu).
#include "core/platform/env_var_utils.h"
#include "core/session/onnxruntime_session_options_config_keys.h"

using namespace onnxruntime::cuda;

namespace onnxruntime {
namespace contrib {
namespace cuda {

#define REGISTER_KERNEL_TYPED(T)                                  \
  ONNX_OPERATOR_TYPED_KERNEL_EX(                                  \
      RouterGateUpProj,                                           \
      kMSDomain,                                                  \
      1,                                                          \
      T,                                                          \
      kCudaExecutionProvider,                                     \
      (*KernelDefBuilder::Create())                               \
          .TypeConstraint("T", DataTypeImpl::GetTensorType<T>()), \
      RouterGateUpProj<T>);

REGISTER_KERNEL_TYPED(BFloat16)
REGISTER_KERNEL_TYPED(MLFloat16)

#undef REGISTER_KERNEL_TYPED

template <typename T>
RouterGateUpProj<T>::RouterGateUpProj(const OpKernelInfo& info) : CudaKernel(info) {
  router_size_ = info.GetAttrOrDefault<int64_t>("router_size", 0);
  ORT_ENFORCE(router_size_ > 0, "RouterGateUpProj requires a positive router_size");
  const std::string activation = info.GetAttrOrDefault<std::string>("activation", "swiglu");
  ORT_ENFORCE(activation == "swiglu", "RouterGateUpProj supports activation 'swiglu' only, got '", activation, "'");
  limit_ = info.GetAttrOrDefault<float>("limit", 0.0f);
  alpha_ = info.GetAttrOrDefault<float>("activation_alpha", 1.0f);
  beta_ = info.GetAttrOrDefault<float>("activation_beta", 0.0f);
  // The fused kernel can prefetch W before it waits for the producer of X, which is only valid for a constant W.
  const Tensor* constant_input = nullptr;
  weight_is_constant_ = info.TryGetConstantInput(1, &constant_input);
  // Quantizing the shared-expert columns of W to INT8 (one FP16 scale per 32 rows; the router columns stay 16-bit)
  // changes the results slightly, so it is opt-in: session config ep.cuda.router_gate_up_shexp_q8 ("0" or "1"), else
  // ORT_ROUTER_GATE_UP_SHEXP_Q8 (default off).
  const std::string q8_cfg = info.GetConfigOptions().GetConfigOrDefault("ep.cuda.router_gate_up_shexp_q8", "");
  ORT_ENFORCE(q8_cfg.empty() || q8_cfg == "0" || q8_cfg == "1",
              "ep.cuda.router_gate_up_shexp_q8 must be \"0\" or \"1\", got \"", q8_cfg, "\"");
  enable_shexp_q8_ = q8_cfg.empty()
                         ? onnxruntime::ParseEnvironmentVariableWithDefault<bool>("ORT_ROUTER_GATE_UP_SHEXP_Q8", false)
                         : q8_cfg == "1";
  const std::string w8a8_cfg = info.GetConfigOptions().GetConfigOrDefault(kOrtSessionOptionsCudaRouterGateUpW8A8Prefill, "");
  ORT_ENFORCE(w8a8_cfg.empty() || w8a8_cfg == "0" || w8a8_cfg == "1",
              kOrtSessionOptionsCudaRouterGateUpW8A8Prefill, " must be \"0\" or \"1\", got \"", w8a8_cfg, "\"");
  enable_shexp_w8a8_prefill_ = w8a8_cfg.empty()
                                   ? ParseEnvironmentVariableWithDefault<int>("ORT_ROUTER_GATE_UP_W8A8_PREFILL", 0) != 0
                                   : w8a8_cfg == "1";
}

template <typename T>
Status RouterGateUpProj<T>::PrePack(const Tensor& tensor, int input_idx, AllocatorPtr alloc,
                                    bool& is_packed, PrePackedWeights* /*prepacked_weights*/) {
  is_packed = false;
  if (input_idx != 1 || tensor.Shape().NumDimensions() != 2) {
    return Status::OK();
  }
  const int64_t k = tensor.Shape()[0];
  const int64_t n = tensor.Shape()[1];
  const int64_t rest = n - router_size_;
  if (!enable_shexp_q8_ || k < 1024 || (k % 32) != 0 || router_size_ < 128 || (router_size_ % 128) != 0 ||
      rest <= 0 || (rest % 128) != 0) {
    return Status::OK();
  }
  // Only the fused kernel reads the INT8 columns directly; any other call would have to unpack W first. Rows (1) and
  // the null pointers only stand in for the per-call checks.
  if (!RouterGateUpProjUsesFusedKernel(GetDeviceProp().major, 1, k, router_size_, rest / 2, nullptr, nullptr)) {
    return Status::OK();
  }

  const size_t router_bytes = static_cast<size_t>(k * router_size_) * sizeof(uint16_t);
  const size_t router_aligned = (router_bytes + 255u) & ~size_t{255u};
  const size_t q8_bytes = static_cast<size_t>(k * rest);
  const size_t q8_aligned = (q8_bytes + 255u) & ~size_t{255u};
  const size_t scale_bytes = static_cast<size_t>((k / 32) * rest) * sizeof(uint16_t);
  const size_t scale_aligned = (scale_bytes + 255u) & ~size_t{255u};
  constexpr size_t kSm80CounterBytes = kSm80CounterSlots * kSm80CounterSlotBytes;
  auto buf = IAllocator::MakeUniquePtr<uint8_t>(alloc, router_aligned + q8_aligned + scale_aligned + kSm80CounterBytes,
                                                false, nullptr);
  void* dst_router = buf.get();
  int8_t* dst_q8 = reinterpret_cast<int8_t*>(buf.get() + router_aligned);
  void* dst_scale = buf.get() + router_aligned + q8_aligned;
  unsigned int* dst_counters = reinterpret_cast<unsigned int*>(buf.get() + router_aligned + q8_aligned + scale_aligned);

  IAllocatorUniquePtr<uint8_t> d_src_tmp;
  const void* d_src = nullptr;
  if (tensor.Location().device.Type() == OrtDevice::GPU) {
    d_src = tensor.DataRaw();
  } else {
    d_src_tmp = IAllocator::MakeUniquePtr<uint8_t>(alloc, tensor.SizeInBytes(), false, nullptr);
    CUDA_RETURN_IF_ERROR(cudaMemcpy(d_src_tmp.get(), tensor.DataRaw(), tensor.SizeInBytes(), cudaMemcpyHostToDevice));
    d_src = d_src_tmp.get();
  }

  constexpr bool is_bf16 = std::is_same_v<T, BFloat16>;
  ORT_RETURN_IF_ERROR(PackRouterGateUpShexpQ8(
      cudaStreamLegacy, is_bf16, d_src, k, n, router_size_, dst_router, dst_q8, dst_scale));
  CUDA_RETURN_IF_ERROR(cudaMemsetAsync(dst_counters, 0, kSm80CounterBytes, cudaStreamLegacy));
  CUDA_RETURN_IF_ERROR(cudaStreamSynchronize(cudaStreamLegacy));
  if (enable_shexp_w8a8_prefill_ && (GetDeviceProp().major >= 12 ||
                                     (GetDeviceProp().major == 8 && GetDeviceProp().minor == 9))) {
    ORT_RETURN_IF_ERROR(CheckQ8PrefillWeightRange<T>(dst_scale, static_cast<size_t>(k / 32),
                                                     static_cast<size_t>(rest), enable_shexp_w8a8_prefill_));
  }

  packed_buf_ = std::move(buf);
  w_router_ = dst_router;
  w_shexp_q8_ = dst_q8;
  s_shexp_f16_ = dst_scale;
  sm80_counters_ = dst_counters;
  packed_k_ = k;
  packed_n_ = n;
  resident_units_ = RouterGateUpProjResidentUnits(is_bf16, k);
  is_packed = true;
  return Status::OK();
}

template <typename T>
unsigned int* RouterGateUpProj<T>::Sm80CountersFor(cudaStream_t stream) const {
  // cudaStreamPerThread names a different stream in each host thread, so it cannot key a shared counter slot.
  if (sm80_counters_ == nullptr || stream == cudaStreamPerThread) return nullptr;
  std::lock_guard<std::mutex> lock(sm80_slot_mutex_);
  for (int i = 0; i < sm80_slots_used_; ++i) {
    if (sm80_slot_streams_[i] == stream) return sm80_counters_ + i * (kSm80CounterSlotBytes / sizeof(unsigned int));
  }
  if (sm80_slots_used_ == kSm80CounterSlots) return nullptr;
  const int slot = sm80_slots_used_++;
  sm80_slot_streams_[slot] = stream;
  return sm80_counters_ + slot * (kSm80CounterSlotBytes / sizeof(unsigned int));
}

template <typename T>
Status RouterGateUpProj<T>::ComputeInternal(OpKernelContext* context) const {
  const Tensor* x = context->Input<Tensor>(0);
  // A prepacked W is no longer an input of the kernel: its initializer was released.
  const Tensor* w = w_router_ != nullptr ? nullptr : context->Input<Tensor>(1);
  const TensorShape& x_shape = x->Shape();

  ORT_RETURN_IF_NOT(x_shape.NumDimensions() >= 1, "X must have rank >= 1");
  const size_t last_axis = x_shape.NumDimensions() - 1;
  const int64_t k = x_shape[last_axis];
  int64_t n = 0;
  if (w_router_ != nullptr) {
    ORT_RETURN_IF_NOT(packed_k_ == k, "Prepacked W's first dimension must match X's last dimension");
    n = packed_n_;
  } else {
    ORT_RETURN_IF_NOT(w != nullptr && w->Shape().NumDimensions() == 2, "W must have rank 2");
    ORT_RETURN_IF_NOT(w->Shape()[0] == k, "W's first dimension must match X's last dimension");
    n = w->Shape()[1];
  }
  const int64_t rest = n - router_size_;
  ORT_RETURN_IF_NOT(rest > 0 && rest % 2 == 0,
                    "W's second dimension must be router_size plus an even positive number");
  const int64_t inter = rest / 2;
  const int64_t rows = x_shape.SizeToDimension(last_axis);

  TensorShapeVector router_dims = x_shape.AsShapeVector();
  router_dims[last_axis] = router_size_;
  TensorShapeVector act_dims = x_shape.AsShapeVector();
  act_dims[last_axis] = inter;
  Tensor* router = context->Output(0, TensorShape(router_dims));
  Tensor* act = context->Output(1, TensorShape(act_dims));
  if (rows == 0) return Status::OK();

  constexpr bool is_bf16 = std::is_same_v<T, BFloat16>;
  const void* w_ptr = (w_router_ != nullptr) ? w_router_ : w->DataRaw();
  // The prefetch keeps the address for later decode steps: the kernel's prepacked buffer or a constant W only.
  if (decode_l2_prefetch::Active()) {
    if (w_router_ != nullptr) {
      const size_t router_bytes =
          (static_cast<size_t>(packed_k_ * router_size_) * sizeof(uint16_t) + 255u) & ~size_t{255u};
      const size_t q8_bytes = (static_cast<size_t>(packed_k_ * rest) + 255u) & ~size_t{255u};
      const size_t scale_bytes = static_cast<size_t>((packed_k_ / 32) * rest) * sizeof(uint16_t);
      decode_l2_prefetch::NoteWeights(GetSessionKey(), this, w_router_, router_bytes + q8_bytes + scale_bytes);
    } else if (weight_is_constant_ && w->Location().device.Type() == OrtDevice::GPU) {
      decode_l2_prefetch::NoteWeights(GetSessionKey(), this, w->DataRaw(), w->SizeInBytes());
    }
  }
  if (RouterGateUpProjUsesFusedKernel(GetDeviceProp().major, rows, k, router_size_, inter, x->DataRaw(),
                                      w_ptr)) {
    static const bool pdl_enabled =
        onnxruntime::ParseEnvironmentVariableWithDefault<int>("ORT_ROUTER_GATE_UP_PDL", 1) != 0;
    IAllocatorUniquePtr<float> sm80_partials;
    unsigned int* sm80_counters = nullptr;
    if (GetDeviceProp().major == 8 && w_shexp_q8_ != nullptr && sm80_counters_ != nullptr &&
        (router_size_ & 31) == 0 && (inter & 31) == 0 && (k % 1024) == 0) {
      const size_t units32 = static_cast<size_t>((router_size_ >> 5) + (inter >> 5));
      if (units32 <= kSm80CounterSlotBytes / sizeof(unsigned int)) {
        sm80_counters = Sm80CountersFor(Stream(context));
        if (sm80_counters != nullptr) {
          sm80_partials = GetScratchBuffer<float>(units32 * 8u * 2u * static_cast<size_t>(rows) * 32u,
                                                  GetComputeStream(context));
        }
      }
    }
    return LaunchRouterGateUpProjFused(Stream(context), resident_units_, weight_is_constant_ && pdl_enabled, is_bf16,
                                       x->DataRaw(), w_ptr, router->MutableDataRaw(), act->MutableDataRaw(), rows, k, n,
                                       router_size_, inter, limit_, alpha_, beta_, w_shexp_q8_, s_shexp_f16_,
                                       sm80_partials.get(), sm80_counters);
  }

  // With |a|, |w| <= 127 the INT32 accumulator of the W8A8 GEMM cannot overflow while K <= (2^31 - 1) / 127^2.
  constexpr int64_t kMaxW8A8K = std::numeric_limits<int32_t>::max() / (127 * 127);
  if (enable_shexp_w8a8_prefill_ && w_shexp_q8_ != nullptr &&
      (GetDeviceProp().major >= 12 || (GetDeviceProp().major == 8 && GetDeviceProp().minor == 9)) && rows >= 256 &&
      k > 0 && k <= kMaxW8A8K && (k % 32) == 0 && (inter % 16) == 0 &&
      (reinterpret_cast<uintptr_t>(x->DataRaw()) & 15u) == 0 &&
      (reinterpret_cast<uintptr_t>(act->MutableDataRaw()) & 7u) == 0) {
    const size_t w8a8_bytes = RouterGateUpProjShexpW8A8ScratchBytes(rows, k, inter);
    auto w8a8_scratch = GetScratchBuffer<uint8_t>(w8a8_bytes, GetComputeStream(context));
    return LaunchRouterGateUpProjShexpW8A8(GetCublasHandle(context), Stream(context), is_bf16, x->DataRaw(), w_router_,
                                           w_shexp_q8_, s_shexp_f16_, w8a8_scratch.get(), router->MutableDataRaw(),
                                           act->MutableDataRaw(), rows, k, router_size_, inter, limit_, alpha_, beta_);
  }

  IAllocatorUniquePtr<T> w_unpacked;
  const void* w_gemm = w_ptr;
  if (w_shexp_q8_ != nullptr) {
    w_unpacked = GetScratchBuffer<T>(static_cast<size_t>(k * n), GetComputeStream(context));
    ORT_RETURN_IF_ERROR(UnpackRouterGateUpShexpQ8(
        Stream(context), is_bf16, w_router_, w_shexp_q8_, s_shexp_f16_, k, n, router_size_, w_unpacked.get()));
    w_gemm = w_unpacked.get();
  }
  auto scratch = GetScratchBuffer<T>(static_cast<size_t>(rows * n), GetComputeStream(context));
  return LaunchRouterGateUpProjGeneric(GetCublasHandle(context), Stream(context), is_bf16, x->DataRaw(), w_gemm,
                                       scratch.get(), router->MutableDataRaw(), act->MutableDataRaw(), rows, k, n,
                                       router_size_, inter, limit_, alpha_, beta_);
}

}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
