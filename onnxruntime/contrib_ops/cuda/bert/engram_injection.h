// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include "core/providers/cuda/cuda_kernel.h"

namespace onnxruntime {
namespace contrib {
namespace cuda {

using namespace onnxruntime::cuda;

// Adds the embeddings of an n-gram table to the streams of a hyper connection (see the operator schema): two overlapped
// kernels instead of about seventeen.
template <typename T>
class EngramInjection final : public CudaKernel {
 public:
  explicit EngramInjection(const OpKernelInfo& info);
  Status ComputeInternal(OpKernelContext* context) const override;

 private:
  int64_t num_branches_;
  float epsilon_;
  float score_divisor_;
  float score_epsilon_;
  int64_t dilation_;
  int64_t state_length_;
  int64_t state_update_capacity_;
  bool weights_are_constant_{false};
};

}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
