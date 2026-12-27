// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include "core/providers/cuda/cuda_kernel.h"

namespace onnxruntime {
namespace contrib {
namespace cuda {

using namespace onnxruntime::cuda;

// All between the LM head of a DFlash2 drafter and its lattice of draft candidates (see the operator schema): two
// kernels instead of about seventeen.
template <typename T>
class DraftCandidateScores final : public CudaKernel {
 public:
  explicit DraftCandidateScores(const OpKernelInfo& info);
  Status ComputeInternal(OpKernelContext* context) const override;

 private:
  int64_t top_k_;
};

}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
