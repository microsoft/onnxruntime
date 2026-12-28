// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include "core/optimizer/graph_transformer.h"

namespace onnxruntime {

// Rewrite x * (Clip(x + 3, 0, 6) / 6) to the ONNX HardSwish operator.
class HardSwishFusion : public GraphTransformer {
 public:
  ORT_DISALLOW_COPY_ASSIGNMENT_AND_MOVE(HardSwishFusion);

  explicit HardSwishFusion(const InlinedHashSet<std::string_view>& compatible_execution_providers = {}) noexcept
      : GraphTransformer("HardSwishFusion", compatible_execution_providers) {}

  Status ApplyImpl(Graph& graph, bool& modified, int graph_level, const logging::Logger& logger) const override;
};

}  // namespace onnxruntime
