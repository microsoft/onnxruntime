// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <cuda_runtime.h>
#include <cstdint>

#include "core/providers/cuda/cuda_kernel.h"

namespace onnxruntime {
namespace contrib {
namespace cuda {

using namespace onnxruntime::cuda;

Status LaunchFastWalshHadamardCuda(
    cudaStream_t stream,
    const void* x,
    const float* pre_scale,
    const float* post_scale,
    void* y,
    int elem_dtype,
    int64_t rows,
    int64_t k,
    int block_size,
    float inv_sqrt);

template <typename T>
class FastWalshHadamard final : public CudaKernel {
 public:
  explicit FastWalshHadamard(const OpKernelInfo& info);
  Status ComputeInternal(OpKernelContext* context) const override;

 private:
  int64_t block_size_{0};
  float inv_sqrt_{1.0f};
};

}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
