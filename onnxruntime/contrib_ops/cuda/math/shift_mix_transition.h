// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include "core/providers/cuda/cuda_kernel.h"

namespace onnxruntime {
namespace contrib {
namespace cuda {

using namespace onnxruntime::cuda;

// Everything between two projections of a DFlash2 drafter sublayer (see the operator schema): two elementwise kernels
// around the mixing projection instead of about fifteen.
template <typename T>
class ShiftMixTransition final : public CudaKernel {
 public:
  explicit ShiftMixTransition(const OpKernelInfo& info);
  Status ComputeInternal(OpKernelContext* context) const override;

 private:
  int64_t block_length_;
  float epsilon_;
  bool weights_are_constant_{false};
};

}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime