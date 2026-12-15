// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
#pragma once

#include "core/optimizer/graph_transformer.h"

namespace onnxruntime {
class SqueezeExcitationFusion final : public GraphTransformer {
 public:
  ORT_DISALLOW_COPY_ASSIGNMENT_AND_MOVE(SqueezeExcitationFusion);
  explicit SqueezeExcitationFusion(bool fuse_projection = false)
      : GraphTransformer("SqueezeExcitationFusion", {kWebGpuExecutionProvider}), fuse_projection_(fuse_projection) {}
  Status ApplyImpl(Graph& graph, bool& modified, int graph_level, const logging::Logger& logger) const override;

 private:
  const bool fuse_projection_;
};
}  // namespace onnxruntime
