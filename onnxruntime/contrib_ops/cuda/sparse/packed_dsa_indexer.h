// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include "core/common/common.h"
#include "core/providers/cuda/cuda_kernel.h"

namespace onnxruntime {
namespace contrib {
namespace cuda {

template <typename T>
class PackedDsaIndexer final : public onnxruntime::cuda::CudaKernel {
 public:
  explicit PackedDsaIndexer(const OpKernelInfo& info);
  Status ComputeInternal(OpKernelContext* context) const override;

 private:
  int index_topk_;
  int64_t state_capacity_;
  bool fp8_round_;
  float scale_;
  int query_chunk_;
  int state_update_capacity_;
};

template <typename T>
class Fp8BlockRoundTrip final : public onnxruntime::cuda::CudaKernel {
 public:
  explicit Fp8BlockRoundTrip(const OpKernelInfo& info);
  Status ComputeInternal(OpKernelContext* context) const override;

 private:
  int block_size_;
};

}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
