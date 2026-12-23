// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <cstdint>

#include "core/common/inlined_containers.h"
#include "core/framework/tensor.h"
#include "core/providers/webgpu/compute_context.h"
#include "core/providers/webgpu/tensor/resize_impl.h"

namespace onnxruntime {
namespace webgpu {

Status RunResizeConcatProgram(ComputeContext& context,
                              const Tensor& input,
                              const InlinedVector<const Tensor*>& skips,
                              int64_t resize_input_index,
                              ResizeCoordinateTransformationMode coordinate_mode,
                              ResizeNearestMode nearest_mode,
                              bool extrapolation_enabled,
                              float extrapolation_value,
                              const InlinedVector<float>& roi,
                              const InlinedVector<float>& scales,
                              Tensor& output);

}  // namespace webgpu
}  // namespace onnxruntime
