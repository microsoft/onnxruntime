// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <limits>

#include "core/providers/cuda/cuda_kernel.h"

namespace onnxruntime::contrib::cuda {

template <typename T>
class HyperConnectionLowRankMix final : public onnxruntime::cuda::CudaKernel {
 public:
  explicit HyperConnectionLowRankMix(const OpKernelInfo& info);
  Status PrePack(const Tensor& tensor, int input_idx, AllocatorPtr alloc,
                 bool& is_packed, PrePackedWeights* prepacked_weights) override;
  Status ComputeInternal(OpKernelContext* context) const override;

 private:
  int64_t num_branches_;
  float epsilon_;
  float reduction_scale_;
  float silu_alpha_;
  float gate_div_;
  float gate_mul_;
  bool weights_are_constant_{false};
  bool down_weight_is_constant_{false};
  bool up_weight_is_constant_{false};
  // PrePack the down/up weights as hc8 (INT8 with an FP16 scale per 32 rows). Opt-in: it changes the results slightly.
  bool enable_hc8_{false};
  bool hc8_noncluster_{false};
  // Prefill path that also quantizes the down activations to INT8 for an INT8 tensor-core hc8 up GEMM. Opt-in.
  bool enable_hc8_fused_up_{false};
  // SM 9.0 prefill with the norm and the pre-mix fused into the down and up GEMMs. On by default.
  bool enable_lazy_norm_{true};
  // max|norm_scale| and the largest sum of squares of a column of a branch of inject_weight, measured by PrePack: the
  // lazy pre-norm path needs them in range (HyperConnectionLazyNormWeightsInRange), so it stays off until both are.
  double norm_scale_amax_{std::numeric_limits<double>::infinity()};
  double inject_column_squares_{std::numeric_limits<double>::infinity()};
  // SM120+ prefill that also quantizes the normalized streams to INT8 (down GEMM, PreMix, injection). Opt-in.
  bool enable_hc8_w8a8_down_prefill_{false};

  IAllocatorUniquePtr<uint8_t> down_hc8_buf_;
  const int8_t* down_q8_ = nullptr;
  const void* down_scale_f16_ = nullptr;
  int64_t down_k_ = 0;
  int64_t down_rank_ = 0;

  IAllocatorUniquePtr<uint8_t> up_hc8_buf_;
  const int8_t* up_q8_ = nullptr;
  const void* up_scale_f16_ = nullptr;
  int64_t up_rank_ = 0;
  int64_t up_k_ = 0;
};

}  // namespace onnxruntime::contrib::cuda
