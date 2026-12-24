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
  WebGpuResizeConcatFusion()
      : GraphTransformer("WebGpuResizeConcatFusion", {kWebGpuExecutionProvider}) {
  }
  ORT_DISALLOW_COPY_ASSIGNMENT_AND_MOVE(WebGpuResizeConcatFusion);

 private:
  Status ApplyImpl(Graph& graph, bool& modified, int graph_level, const logging::Logger& logger) const override;
};

}  // namespace onnxruntime
