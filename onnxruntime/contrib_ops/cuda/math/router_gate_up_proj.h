// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include "core/providers/cuda/cuda_kernel.h"

namespace onnxruntime {
namespace contrib {
namespace cuda {

using namespace onnxruntime::cuda;

// First projection of a MoE layer with a shared expert: one GEMM whose columns are split into the router logits and
// the gate/up halves of the shared expert, followed by the gated activation (MatMul + Split + SwiGLU).
template <typename T>
class RouterGateUpProj final : public CudaKernel {
 public:
  explicit RouterGateUpProj(const OpKernelInfo& info);
  Status PrePack(const Tensor& tensor, int input_idx, AllocatorPtr alloc,
                 bool& is_packed, PrePackedWeights* prepacked_weights) override;
  Status ComputeInternal(OpKernelContext* context) const override;

 private:
  int64_t router_size_;
  float limit_;
  float alpha_;
  float beta_;
  bool weight_is_constant_{false};
  // PrePack the shared-expert columns of W as INT8 with an FP16 scale per 32 rows. Opt-in: it changes the results
  // slightly.
  bool enable_shexp_q8_{false};
  bool enable_shexp_w8a8_prefill_{false};

  IAllocatorUniquePtr<uint8_t> packed_buf_;
  const void* w_router_ = nullptr;
  const int8_t* w_shexp_q8_ = nullptr;
  const void* s_shexp_f16_ = nullptr;
  unsigned int* sm80_counters_ = nullptr;
  int64_t packed_k_ = 0;
  int64_t packed_n_ = 0;
};

}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
