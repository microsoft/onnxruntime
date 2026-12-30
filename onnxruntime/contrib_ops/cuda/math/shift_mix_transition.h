// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include "core/providers/cuda/cuda_kernel.h"

namespace onnxruntime {
namespace contrib {
namespace cuda {

using namespace onnxruntime::cuda;

// Everything between two projections of a DFlash2 drafter sublayer (see the operator schema): two kernels, or three where the
// mixing projection is not constant or too wide, instead of about fifteen.
template <typename T>
class ShiftMixTransition final : public CudaKernel {
 public:
  explicit ShiftMixTransition(const OpKernelInfo& info);
  Status PrePack(const Tensor& tensor, int input_idx, AllocatorPtr alloc, bool& is_packed,
                 PrePackedWeights* prepacked_weights) override;
  Status ComputeInternal(OpKernelContext* context) const override;

 private:
  int64_t block_length_;
  float epsilon_;
  bool norm_is_constant_{false};
  bool mix_is_constant_{false};
  IAllocatorUniquePtr<T> packed_mix_;  // mix_weight as shift_mix::LaunchFused reads it
  TensorShape mix_shape_;
};

}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime