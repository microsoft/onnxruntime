// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include "core/common/status.h"
#include "core/framework/tensor.h"

namespace onnxruntime::webgpu {
class ComputeContext;
Status ComputeGlobalAveragePoolNhwc(ComputeContext& context, const Tensor& input, Tensor& output,
                                    const Tensor* residual = nullptr, bool single_pass = false);
}  // namespace onnxruntime::webgpu
