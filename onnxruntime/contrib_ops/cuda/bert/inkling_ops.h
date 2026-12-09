// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#ifndef DISABLE_CONTRIB_OPS

#include <cstdint>
#include "core/providers/cuda/cuda_kernel.h"

namespace onnxruntime {
namespace contrib {
namespace cuda {

using namespace onnxruntime::cuda;

Status LaunchInklingAttnResCuda(
    cudaStream_t stream,
    const float* query,
    const float* norm_weight,
    bool norm_broadcast,
    bool static_weights,
    const void* const* srcs,
    int num_srcs,
    void* const* outs,
    int num_queries,
    int num_tokens,
    int hidden_size,
    float eps);

Status LaunchInklingLoopControlCuda(
    cublasHandle_t cublas,
    cudaStream_t stream,
    const void* cur,
    const void* msg,
    const void* w_down,
    const void* w_gain_forget,
    const float* out_norm_weight,
    void* scratch_gate_in,
    void* scratch_gate,
    float* scratch_gf,
    int32_t* d_done_counter,
    void* out,
    int num_tokens,
    int hidden_size,
    int rank,
    float eps,
    bool weights_are_constant = false);

struct InklingAttnProjParams {
  int num_tokens{0};
  int k{2304};
  int n_q{3072};
  int n_kv{1024};
  int n_r{384};
  int n_gate{3072};
  int n_sink{24};
  int wq_type{8};
  int wk_type{8};
  int wv_type{8};
  int wr_type{8};
  int wgate_type{8};
  int wsink_type{30};
  int64_t rb_q{0};
  int64_t rb_k{0};
  int64_t rb_v{0};
  int64_t rb_r{0};
  int64_t rb_gate{0};
  int64_t rb_sink{0};
  bool has_dyn_conv{false};
  bool bf16_tc_supported{false};
};

Status GetInklingBf16TcSupport(int device_id, bool& supported);

size_t GetInklingAttnProjWorkspaceBytes(const InklingAttnProjParams& p, bool same_qkv);

Status LaunchInklingAttnProjCuda(
    cublasHandle_t cublas,
    cudaStream_t stream,
    const void* in_q,
    const void* in_k,
    const void* in_v,
    const uint8_t* wq,
    const uint8_t* wk,
    const uint8_t* wv,
    const uint8_t* wr,
    const uint8_t* wgate,
    const uint8_t* wsink,
    const void* k_conv_proj,
    const void* v_conv_proj,
    const InklingAttnProjParams& p,
    void* workspace,
    void* q_raw,
    void* kv_cat,
    void* r_raw,
    void* gate_raw,
    void* sink_raw,
    void* kvd_3d);

class InklingAttnRes final : public CudaKernel {
 public:
  explicit InklingAttnRes(const OpKernelInfo& info);
  Status ComputeInternal(OpKernelContext* context) const override;

 private:
  float eps_{1e-6f};
  bool static_weights_{false};
};

class InklingLoopControl final : public CudaKernel {
 public:
  explicit InklingLoopControl(const OpKernelInfo& info);
  Status ComputeInternal(OpKernelContext* context) const override;

 private:
  float eps_{1e-6f};
  bool weights_are_constant_{false};
};

class InklingAttnProj final : public CudaKernel {
 public:
  explicit InklingAttnProj(const OpKernelInfo& info);
  Status ComputeInternal(OpKernelContext* context) const override;

 private:
  int64_t k_{2304};
  int64_t n_q_{3072};
  int64_t n_kv_{1024};
  int64_t n_r_{384};
  int64_t n_gate_{3072};
  int64_t n_sink_{24};
  int64_t wq_type_{8};
  int64_t wk_type_{8};
  int64_t wv_type_{8};
  int64_t wr_type_{8};
  int64_t wgate_type_{8};
  int64_t wsink_type_{30};
  bool bf16_tc_supported_{false};
};

}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime

#endif  // DISABLE_CONTRIB_OPS
