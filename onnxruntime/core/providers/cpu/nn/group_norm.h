// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include "core/framework/op_kernel.h"

namespace onnxruntime {

// ONNX GroupNormalization-21 (ai.onnx). Not to be confused with the com.microsoft.GroupNorm contrib op.
template <typename T>
class GroupNorm final : public OpKernel {
 public:
  explicit GroupNorm(const OpKernelInfo& info);

  Status Compute(OpKernelContext* context) const override;

 private:
  float epsilon_;
  int64_t num_groups_;
  int64_t stash_type_;
};

}  // namespace onnxruntime
