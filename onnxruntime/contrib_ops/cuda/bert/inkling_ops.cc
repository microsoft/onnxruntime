// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#ifndef DISABLE_CONTRIB_OPS

#include "contrib_ops/cuda/bert/inkling_ops.h"

#include <algorithm>
#include <cmath>
#include <limits>

#include "contrib_ops/cpu/quantization/gguf_quant_tables.h"
#include "core/common/safeint.h"
#include "core/providers/cuda/cuda_common.h"

namespace onnxruntime {
namespace contrib {
namespace cuda {

ONNX_OPERATOR_KERNEL_EX(
    InklingAttnRes,
    kMSDomain,
    1,
    kCudaExecutionProvider,
    (*KernelDefBuilder::Create())
        .TypeConstraint("T", DataTypeImpl::GetTensorType<BFloat16>())
        .TypeConstraint("TF", DataTypeImpl::GetTensorType<float>()),
    InklingAttnRes);

ONNX_OPERATOR_KERNEL_EX(
    InklingLoopControl,
    kMSDomain,
    1,
    kCudaExecutionProvider,
    (*KernelDefBuilder::Create())
        .TypeConstraint("T", DataTypeImpl::GetTensorType<BFloat16>())
        .TypeConstraint("TF", DataTypeImpl::GetTensorType<float>()),
    InklingLoopControl);

ONNX_OPERATOR_KERNEL_EX(
    InklingAttnProj,
    kMSDomain,
    1,
    kCudaExecutionProvider,
    (*KernelDefBuilder::Create())
        .TypeConstraint("T", DataTypeImpl::GetTensorType<BFloat16>())
        .TypeConstraint("TU8", DataTypeImpl::GetTensorType<uint8_t>()),
    InklingAttnProj);

InklingAttnRes::InklingAttnRes(const OpKernelInfo& info) : CudaKernel(info) {
  eps_ = info.GetAttrOrDefault<float>("eps", 1e-6f);
  static_weights_ = info.GetAttrOrDefault<int64_t>("static_weights", 0) != 0;
  ORT_ENFORCE(std::isfinite(eps_) && eps_ > 0.0f, "InklingAttnRes requires eps > 0");
}

Status InklingAttnRes::ComputeInternal(OpKernelContext* context) const {
  const Tensor* query = context->Input<Tensor>(0);
  const Tensor* norm_weight = context->Input<Tensor>(1);
  ORT_RETURN_IF_NOT(query != nullptr && query->Shape().NumDimensions() == 2,
                    "InklingAttnRes query must be 2D");
  const int64_t num_queries = query->Shape()[0];
  ORT_RETURN_IF_NOT(num_queries >= 1 && num_queries <= 4, "InklingAttnRes requires Q in 1..4");

  const void* srcs[5] = {};
  int num_srcs = 0;
  bool seen_missing_src = false;
  TensorShape src_shape;
  for (int i = 0; i < 5; ++i) {
    const Tensor* s = context->InputCount() > (2 + i) ? context->Input<Tensor>(2 + i) : nullptr;
    if (!s) {
      seen_missing_src = true;
      continue;
    }
    ORT_RETURN_IF(seen_missing_src, "InklingAttnRes optional source inputs must be contiguous without gaps");
    if (num_srcs == 0) {
      src_shape = s->Shape();
      ORT_RETURN_IF_NOT(src_shape.NumDimensions() >= 2, "InklingAttnRes src0 rank must be >= 2");
    } else {
      ORT_RETURN_IF_NOT(s->Shape() == src_shape, "InklingAttnRes source shapes must match");
    }
    srcs[num_srcs++] = s->DataRaw();
  }
  ORT_RETURN_IF_NOT(num_srcs >= 1, "InklingAttnRes requires at least src0");

  const int64_t hidden_size = src_shape[src_shape.NumDimensions() - 1];
  ORT_RETURN_IF_NOT(hidden_size > 0 && hidden_size <= 8192, "InklingAttnRes hidden_size out of range");
  if (static_weights_) {
    ORT_RETURN_IF_NOT(query->Shape()[1] == num_srcs,
                      "InklingAttnRes static_weights requires query [Q, num_srcs]");
  } else {
    ORT_RETURN_IF_NOT(query->Shape()[1] == hidden_size,
                      "InklingAttnRes requires query [Q, hidden_size]");
  }

  bool norm_broadcast = false;
  if (norm_weight != nullptr) {
    const auto& nw_shape = norm_weight->Shape();
    ORT_RETURN_IF_NOT((nw_shape.NumDimensions() == 1 && nw_shape[0] == hidden_size) ||
                          (nw_shape.NumDimensions() == 2 &&
                           (nw_shape[0] == 1 || nw_shape[0] == num_queries) &&
                           nw_shape[1] == hidden_size),
                      "InklingAttnRes norm_weight shape mismatch");
    norm_broadcast = (nw_shape.NumDimensions() == 1) || (nw_shape[0] == 1);
  }

  const int64_t num_tokens = src_shape.SizeToDimension(src_shape.NumDimensions() - 1);
  ORT_RETURN_IF_NOT(num_tokens >= 0 && num_tokens <= std::numeric_limits<int>::max(),
                    "InklingAttnRes token count out of range");

  void* outs[4] = {};
  for (int q = 0; q < num_queries; ++q) {
    Tensor* out_q = context->Output(q, src_shape);
    if (q == 0) {
      ORT_RETURN_IF_NOT(out_q != nullptr, "InklingAttnRes missing required output 0");
    }
    outs[q] = out_q != nullptr ? out_q->MutableDataRaw() : nullptr;
  }
  for (int q = static_cast<int>(num_queries); q < context->OutputCount(); ++q) {
    ORT_RETURN_IF(context->Output(q, src_shape) != nullptr,
                  "InklingAttnRes unexpected output at index ", q, " for Q=", num_queries);
  }
  if (num_tokens == 0) return Status::OK();

  return LaunchInklingAttnResCuda(
      Stream(context),
      query->Data<float>(),
      norm_weight ? norm_weight->Data<float>() : nullptr,
      norm_broadcast,
      static_weights_,
      srcs,
      num_srcs,
      outs,
      static_cast<int>(num_queries),
      static_cast<int>(num_tokens),
      static_cast<int>(hidden_size),
      eps_);
}

InklingLoopControl::InklingLoopControl(const OpKernelInfo& info) : CudaKernel(info) {
  eps_ = info.GetAttrOrDefault<float>("eps", 1e-6f);
  ORT_ENFORCE(std::isfinite(eps_) && eps_ > 0.0f, "InklingLoopControl requires eps > 0");
  const Tensor* c2 = nullptr;
  const Tensor* c3 = nullptr;
  const Tensor* c4 = nullptr;
  weights_are_constant_ =
      info.TryGetConstantInput(2, &c2) && info.TryGetConstantInput(3, &c3) && info.TryGetConstantInput(4, &c4);
}

Status InklingLoopControl::ComputeInternal(OpKernelContext* context) const {
  const Tensor* cur = context->Input<Tensor>(0);
  const Tensor* msg = context->Input<Tensor>(1);
  const Tensor* w_down = context->Input<Tensor>(2);
  const Tensor* w_gf = context->Input<Tensor>(3);
  const Tensor* out_norm = context->Input<Tensor>(4);
  ORT_RETURN_IF_NOT(cur && msg && w_down && w_gf && out_norm,
                    "InklingLoopControl requires all 5 inputs");
  const auto& c_shape = cur->Shape();
  ORT_RETURN_IF_NOT(c_shape.NumDimensions() >= 2 && msg->Shape() == c_shape,
                    "InklingLoopControl cur and msg shapes must match");
  const int64_t hidden = c_shape[c_shape.NumDimensions() - 1];
  const int64_t num_tokens = c_shape.SizeToDimension(c_shape.NumDimensions() - 1);
  ORT_RETURN_IF_NOT(hidden > 0 && hidden <= (std::numeric_limits<int>::max() / 2) &&
                        num_tokens >= 0 && num_tokens <= std::numeric_limits<int>::max(),
                    "InklingLoopControl hidden or token count out of supported range");
  ORT_RETURN_IF_NOT(w_down->Shape().NumDimensions() == 2 && w_down->Shape()[0] == 2 * hidden,
                    "InklingLoopControl w_down must be [2*D, rank]");
  const int64_t rank = w_down->Shape()[1];
  ORT_RETURN_IF_NOT(rank > 0 && rank <= 1024 && w_gf->Shape() == TensorShape({rank, 2 * hidden}) &&
                        out_norm->Shape() == TensorShape({hidden}),
                    "InklingLoopControl weight shape mismatch");

  Tensor* out = context->Output(0, c_shape);
  if (num_tokens == 0) return Status::OK();

  const size_t b_gate_in = ((SafeInt<size_t>(num_tokens) * 2 * hidden * sizeof(BFloat16)) + 255u) & ~size_t{255u};
  const size_t b_gate = ((SafeInt<size_t>(num_tokens) * rank * sizeof(BFloat16)) + 255u) & ~size_t{255u};
  const size_t b_gf = ((SafeInt<size_t>(num_tokens) * 2 * hidden * sizeof(float)) + 255u) & ~size_t{255u};
  auto scratch = GetScratchBuffer<uint8_t>(b_gate_in + b_gate + b_gf + sizeof(int32_t), GetComputeStream(context));
  uint8_t* sp = scratch.get();
  int32_t* d_done_counter = reinterpret_cast<int32_t*>(sp + b_gate_in + b_gate + b_gf);

  return LaunchInklingLoopControlCuda(
      GetCublasHandle(context),
      Stream(context),
      cur->DataRaw(),
      msg->DataRaw(),
      w_down->DataRaw(),
      w_gf->DataRaw(),
      out_norm->Data<float>(),
      sp,
      sp + b_gate_in,
      reinterpret_cast<float*>(sp + b_gate_in + b_gate),
      d_done_counter,
      out->MutableDataRaw(),
      static_cast<int>(num_tokens),
      static_cast<int>(hidden),
      static_cast<int>(rank),
      eps_,
      weights_are_constant_ && w_down->Location().device.Type() == OrtDevice::GPU &&
          w_gf->Location().device.Type() == OrtDevice::GPU && out_norm->Location().device.Type() == OrtDevice::GPU);
}

InklingAttnProj::InklingAttnProj(const OpKernelInfo& info) : CudaKernel(info) {
  k_ = info.GetAttrOrDefault<int64_t>("K", 2304);
  n_q_ = info.GetAttrOrDefault<int64_t>("N_q", 3072);
  n_kv_ = info.GetAttrOrDefault<int64_t>("N_kv", 1024);
  n_r_ = info.GetAttrOrDefault<int64_t>("N_r", 384);
  n_gate_ = info.GetAttrOrDefault<int64_t>("N_gate", 3072);
  n_sink_ = info.GetAttrOrDefault<int64_t>("N_sink", 24);
  wq_type_ = info.GetAttrOrDefault<int64_t>("wq_type", 8);
  wk_type_ = info.GetAttrOrDefault<int64_t>("wk_type", 8);
  wv_type_ = info.GetAttrOrDefault<int64_t>("wv_type", 8);
  wr_type_ = info.GetAttrOrDefault<int64_t>("wr_type", 8);
  wgate_type_ = info.GetAttrOrDefault<int64_t>("wgate_type", 8);
  wsink_type_ = info.GetAttrOrDefault<int64_t>("wsink_type", 30);
  ORT_ENFORCE(k_ == 2304 &&
                  n_q_ > 0 && n_q_ <= 65536 && (n_q_ & 7) == 0 &&
                  n_kv_ > 0 && n_kv_ <= 65536 && (n_kv_ & 7) == 0 &&
                  n_r_ > 0 && n_r_ <= 65536 && (n_r_ & 7) == 0 &&
                  n_gate_ > 0 && n_gate_ <= 65536 && (n_gate_ & 7) == 0 &&
                  n_sink_ > 0 && n_sink_ <= 65536 && (n_sink_ & 7) == 0,
              "InklingAttnProj invalid dimensions");
  const auto is_supported_type = [](int64_t t) {
    return gguf_quant::IsGgmlTypeSupported(t) || t == gguf_quant::kGgmlTypeNVFP4;
  };
  ORT_ENFORCE(is_supported_type(wq_type_) &&
                  is_supported_type(wk_type_) &&
                  is_supported_type(wv_type_) &&
                  is_supported_type(wr_type_) &&
                  is_supported_type(wgate_type_) &&
                  is_supported_type(wsink_type_),
              "InklingAttnProj unsupported GGUF weight quantization type");
  if (GetDeviceProp().major >= 8) {
    ORT_THROW_IF_ERROR(GetInklingBf16TcSupport(info.GetExecutionProvider()->GetDeviceId(), bf16_tc_supported_));
  }
}

Status InklingAttnProj::ComputeInternal(OpKernelContext* context) const {
  const Tensor* in_q = context->Input<Tensor>(0);
  const Tensor* in_k = context->Input<Tensor>(1);
  const Tensor* in_v = context->Input<Tensor>(2);
  const Tensor* wq = context->Input<Tensor>(3);
  const Tensor* wk = context->Input<Tensor>(4);
  const Tensor* wv = context->Input<Tensor>(5);
  const Tensor* wr = context->Input<Tensor>(6);
  const Tensor* wgate = context->Input<Tensor>(7);
  const Tensor* wsink = context->Input<Tensor>(8);
  const Tensor* k_conv_proj = context->InputCount() > 9 ? context->Input<Tensor>(9) : nullptr;
  const Tensor* v_conv_proj = context->InputCount() > 10 ? context->Input<Tensor>(10) : nullptr;
  ORT_RETURN_IF_NOT(in_q && in_k && in_v && wq && wk && wv && wr && wgate && wsink,
                    "InklingAttnProj requires 9 base inputs");
  ORT_RETURN_IF_NOT((k_conv_proj == nullptr) == (v_conv_proj == nullptr),
                    "InklingAttnProj requires both k_conv_proj and v_conv_proj or neither");
  ORT_RETURN_IF_NOT(in_q->Shape().NumDimensions() == 2 && in_q->Shape()[1] == k_ &&
                        in_k->Shape() == in_q->Shape() && in_v->Shape() == in_q->Shape(),
                    "InklingAttnProj activation shape mismatch");
  if (k_conv_proj != nullptr) {
    ORT_RETURN_IF_NOT(k_conv_proj->Shape() == TensorShape({32, k_}) &&
                          v_conv_proj->Shape() == TensorShape({32, k_}),
                      "InklingAttnProj k/v_conv_proj must be [32, K]");
  }
  const int64_t num_tokens = in_q->Shape()[0];
  ORT_RETURN_IF_NOT(num_tokens >= 0 && num_tokens <= std::numeric_limits<int>::max(),
                    "InklingAttnProj token count out of range");

  InklingAttnProjParams p{};
  p.num_tokens = static_cast<int>(num_tokens);
  p.k = static_cast<int>(k_);
  p.n_q = static_cast<int>(n_q_);
  p.n_kv = static_cast<int>(n_kv_);
  p.n_r = static_cast<int>(n_r_);
  p.n_gate = static_cast<int>(n_gate_);
  p.n_sink = static_cast<int>(n_sink_);
  p.wq_type = static_cast<int>(wq_type_);
  p.wk_type = static_cast<int>(wk_type_);
  p.wv_type = static_cast<int>(wv_type_);
  p.wr_type = static_cast<int>(wr_type_);
  p.wgate_type = static_cast<int>(wgate_type_);
  p.wsink_type = static_cast<int>(wsink_type_);
  p.rb_q = gguf_quant::GgmlRowBytes(p.wq_type, k_);
  p.rb_k = gguf_quant::GgmlRowBytes(p.wk_type, k_);
  p.rb_v = gguf_quant::GgmlRowBytes(p.wv_type, k_);
  p.rb_r = gguf_quant::GgmlRowBytes(p.wr_type, k_);
  p.rb_gate = gguf_quant::GgmlRowBytes(p.wgate_type, k_);
  p.rb_sink = gguf_quant::GgmlRowBytes(p.wsink_type, k_);
  p.has_dyn_conv = (k_conv_proj != nullptr);
  p.bf16_tc_supported = bf16_tc_supported_;

  ORT_RETURN_IF_NOT(wq->Shape() == TensorShape({n_q_, p.rb_q}) &&
                        wk->Shape() == TensorShape({n_kv_, p.rb_k}) &&
                        wv->Shape() == TensorShape({n_kv_, p.rb_v}) &&
                        wr->Shape() == TensorShape({n_r_, p.rb_r}) &&
                        wgate->Shape() == TensorShape({n_gate_, p.rb_gate}) &&
                        wsink->Shape() == TensorShape({n_sink_, p.rb_sink}),
                    "InklingAttnProj weight shape mismatch");

  Tensor* q_raw = context->Output(0, TensorShape({num_tokens, n_q_}));
  Tensor* kv_cat = context->Output(1, TensorShape({num_tokens, 2 * n_kv_}));
  Tensor* r_raw = context->Output(2, TensorShape({num_tokens, n_r_}));
  Tensor* gate_raw = context->Output(3, TensorShape({num_tokens, n_gate_}));
  Tensor* sink_raw = context->Output(4, TensorShape({num_tokens, n_sink_}));
  Tensor* kvd_3d = context->Output(5, TensorShape({num_tokens, 16, 4}));
  ORT_RETURN_IF(kvd_3d != nullptr && !p.has_dyn_conv,
                "InklingAttnProj: output kvd_3d requires both k_conv_proj and v_conv_proj inputs");
  p.has_dyn_conv = (kvd_3d != nullptr);
  if (num_tokens == 0) return Status::OK();

  const bool same_qkv = (in_q->DataRaw() == in_k->DataRaw()) && (in_q->DataRaw() == in_v->DataRaw());
  const size_t ws_bytes = GetInklingAttnProjWorkspaceBytes(p, same_qkv);
  IAllocatorUniquePtr<uint8_t> ws;
  if (ws_bytes > 0) {
    ws = GetScratchBuffer<uint8_t>(ws_bytes, GetComputeStream(context));
  }

  return LaunchInklingAttnProjCuda(
      GetCublasHandle(context),
      Stream(context),
      in_q->DataRaw(),
      in_k->DataRaw(),
      in_v->DataRaw(),
      wq->Data<uint8_t>(),
      wk->Data<uint8_t>(),
      wv->Data<uint8_t>(),
      wr->Data<uint8_t>(),
      wgate->Data<uint8_t>(),
      wsink->Data<uint8_t>(),
      p.has_dyn_conv ? k_conv_proj->DataRaw() : nullptr,
      p.has_dyn_conv ? v_conv_proj->DataRaw() : nullptr,
      p,
      ws.get(),
      q_raw->MutableDataRaw(),
      kv_cat->MutableDataRaw(),
      r_raw->MutableDataRaw(),
      gate_raw->MutableDataRaw(),
      sink_raw->MutableDataRaw(),
      kvd_3d ? kvd_3d->MutableDataRaw() : nullptr);
}

}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime

#endif  // DISABLE_CONTRIB_OPS
