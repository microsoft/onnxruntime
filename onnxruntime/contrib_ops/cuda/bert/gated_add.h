// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include "core/providers/cuda/cuda_kernel.h"

namespace onnxruntime {
namespace contrib {
namespace cuda {

// output = x + round_to_T(y * gate), with gate broadcast across the last dimension.
template <typename T>
class GatedAdd final : public onnxruntime::cuda::CudaKernel {
 public:
  explicit GatedAdd(const OpKernelInfo& info) : CudaKernel(info) {
    // A constant projected-gate weight may be read before the producer of the other inputs finishes, which lets
    // the projected-gate kernel use programmatic dependent launch.
    const Tensor* constant_weight = nullptr;
    gate_weight_is_constant_ = info.TryGetConstantInput(3, &constant_weight);
  }
  Status ComputeInternal(OpKernelContext* context) const override;

 private:
  bool gate_weight_is_constant_{false};
};

}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime