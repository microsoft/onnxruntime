// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <cstdint>

#include "core/common/status.h"
#include "core/framework/tensor.h"

namespace onnxruntime::webgpu {
class ComputeContext;
Status ComputeGlobalAveragePoolNhwc(ComputeContext& context, const Tensor& input, Tensor& output);

namespace detail {
uint32_t GetGlobalAveragePoolPartitions(uint32_t spatial, uint64_t output_elements, uint32_t components,
                                        uint64_t max_buffer_size, uint64_t max_storage_buffer_binding_size);
}
}  // namespace onnxruntime::webgpu
