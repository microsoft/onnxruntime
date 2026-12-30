// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include "core/providers/cuda/cuda_kernel.h"

namespace onnxruntime {
namespace contrib {
namespace cuda {

using onnxruntime::cuda::CudaKernel;

template <typename T>
class WideResidualNorm final : public CudaKernel {
 public:
  explicit WideResidualNorm(const OpKernelInfo& info);
  Status ComputeInternal(OpKernelContext* context) const override;

 private:
  float epsilon_;
};

template <typename T>
class SquaredRelu final : public CudaKernel {
 public:
  explicit SquaredRelu(const OpKernelInfo& info);
  Status ComputeInternal(OpKernelContext* context) const override;

 private:
  float clamp_;
};

template <typename T>
class GatedGroupRMSNorm final : public CudaKernel {
 public:
  explicit GatedGroupRMSNorm(const OpKernelInfo& info);
  Status ComputeInternal(OpKernelContext* context) const override;

 private:
  int64_t group_size_;
  float epsilon_;
};

}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
