// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include "core/providers/cuda/cuda_kernel.h"

namespace onnxruntime::contrib::cuda {

// Sandwich (post- and pre-sublayer) RMSNorm with a residual add, see SandwichNorm in bert_defs.cc.
template <typename T>
class SandwichNorm final : public onnxruntime::cuda::CudaKernel {
 public:
  explicit SandwichNorm(const OpKernelInfo& info);
  Status ComputeInternal(OpKernelContext* context) const override;

 private:
  float epsilon_;
  float post_epsilon_;
  // The kernel reads the scales before waiting for the producer of residual / update (programmatic dependent
  // launch), which is only safe for initializers; other scales get a plain launch.
  bool scale_is_constant_{false};
  bool post_scale_is_constant_{false};
  int terms_{0};
  bool encoding_scale_is_constant_{false};
};

}  // namespace onnxruntime::contrib::cuda
