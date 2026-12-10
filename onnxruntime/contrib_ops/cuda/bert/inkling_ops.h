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

// CUDA limits of AttentionResidual.
constexpr int kAttentionResidualMaxSources = 64;
constexpr int kAttentionResidualMaxOutputs = 16;

// scale == 0 selects 1 / sqrt(hidden_size) for the attention logits.
Status LaunchAttentionResidualCuda(
    cudaStream_t stream,
    const float* query,
    const float* norm_weight,
    bool norm_broadcast,
    bool static_weights,
    const void* const* srcs,
    int num_srcs,
    void* const* outs,
    int num_outputs,
    int num_tokens,
    int hidden_size,
    float eps,
    float output_norm_eps,
    float scale,
    bool normalize_values);

// out_norm_weight may be null, in which case the output is not normalized.
Status LaunchGatedLowRankUpdateCuda(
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
    float output_norm_eps,
    bool weights_are_constant = false);

struct PackedAttentionProjectionParams {
  int num_tokens{0};
  int k{2304};
  int n_q{3072};
  int n_kv{1024};
  int n_r{384};
  int n_gate{3072};
  int n_sink{24};
  int wq_packed_type{8};
  int wk_packed_type{8};
  int wv_packed_type{8};
  int wr_packed_type{8};
  int wgate_packed_type{8};
  int wsink_packed_type{30};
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

size_t GetPackedAttentionProjectionWorkspaceBytes(const PackedAttentionProjectionParams& p, bool same_qkv);

Status LaunchPackedAttentionProjectionCuda(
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
    const PackedAttentionProjectionParams& p,
    void* workspace,
    void* q_raw,
    void* kv_cat,
    void* r_raw,
    void* gate_raw,
    void* sink_raw,
    void* kvd_3d);

class AttentionResidual final : public CudaKernel {
 public:
  explicit AttentionResidual(const OpKernelInfo& info);
  Status ComputeInternal(OpKernelContext* context) const override;

 private:
  float eps_{1e-6f};
  float output_norm_eps_{1e-6f};
  float scale_{0.0f};
  bool normalize_values_{true};
  bool static_weights_{false};
};

class GatedLowRankUpdate final : public CudaKernel {
 public:
  explicit GatedLowRankUpdate(const OpKernelInfo& info);
  Status ComputeInternal(OpKernelContext* context) const override;

 private:
  float eps_{1e-6f};
  float output_norm_eps_{1e-6f};
  bool weights_are_constant_{false};
  bool norm_weight_is_constant_{false};
};

class PackedAttentionProjection final : public CudaKernel {
 public:
  explicit PackedAttentionProjection(const OpKernelInfo& info);
  Status ComputeInternal(OpKernelContext* context) const override;

 private:
  int64_t k_{2304};
  int64_t n_q_{3072};
  int64_t n_kv_{1024};
  int64_t n_r_{384};
  int64_t n_gate_{3072};
  int64_t n_sink_{24};
  int64_t wq_packed_type_{8};
  int64_t wk_packed_type_{8};
  int64_t wv_packed_type_{8};
  int64_t wr_packed_type_{8};
  int64_t wgate_packed_type_{8};
  int64_t wsink_packed_type_{30};
  bool bf16_tc_supported_{false};
};

}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime

#endif  // DISABLE_CONTRIB_OPS
