// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <cstdint>

#include "core/optimizer/graph_transformer.h"

namespace onnxruntime {

// Fuses a WebGPU NHWC nearest-neighbor Resize whose output feeds a channel-axis Concat
// with the skip input, so the upsampled tensor is written directly into the concatenated output.
class WebGpuResizeConcatFusion final : public GraphTransformer {
 public:
  static constexpr uint32_t kDefaultMaxStorageBuffersPerShaderStage = 8;
  static constexpr uint64_t kDefaultMaxStorageBufferBindingSize = 128ULL * 1024 * 1024;

  WebGpuResizeConcatFusion(uint32_t max_storage_buffers_per_shader_stage = kDefaultMaxStorageBuffersPerShaderStage,
                           uint64_t max_storage_buffer_binding_size = kDefaultMaxStorageBufferBindingSize)
      : GraphTransformer("WebGpuResizeConcatFusion", {kWebGpuExecutionProvider}),
        max_storage_buffers_per_shader_stage_{max_storage_buffers_per_shader_stage},
        max_storage_buffer_binding_size_{max_storage_buffer_binding_size} {}
  ORT_DISALLOW_COPY_ASSIGNMENT_AND_MOVE(WebGpuResizeConcatFusion);

 private:
  Status ApplyImpl(Graph& graph, bool& modified, int graph_level, const logging::Logger& logger) const override;

  uint32_t max_storage_buffers_per_shader_stage_;
  uint64_t max_storage_buffer_binding_size_;
};

}  // namespace onnxruntime
