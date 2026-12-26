// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include "core/optimizer/graph_transformer.h"

namespace onnxruntime {

/**
@Class SkipLayerNormFusion

Rewrite graph fusing Add + [Simplified] Layer Normalization subgraph to a single Skip[Simplified]LayerNormalization
node.

*/
class SkipLayerNormFusion : public GraphTransformer {
 public:
  gsl::span<const std::string_view> GetRequiredOpTypes() const override {
    static constexpr std::array<std::string_view, 2> kOps = {"LayerNormalization", "SimplifiedLayerNormalization"};
    return kOps;
  }

  bool CanPreFilterByCompatibleExecutionProviders() const override { return true; }

  explicit SkipLayerNormFusion(const InlinedHashSet<std::string_view>& compatible_execution_providers = {}) noexcept
      : GraphTransformer("SkipLayerNormFusion", compatible_execution_providers) {}

  Status ApplyImpl(Graph& graph, bool& modified, int graph_level, const logging::Logger& logger) const override;
};

}  // namespace onnxruntime
