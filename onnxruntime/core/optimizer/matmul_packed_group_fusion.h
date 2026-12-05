// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include "core/optimizer/graph_transformer.h"

namespace onnxruntime {

// Fuses 2..8 sibling com.microsoft::MatMulPacked Trellis / native EXL3 projections sharing the same
// activation tensor A (plus any last-axis Concat consumers whose inputs are exclusively produced by
// a subset of those sibling projections) into a single com.microsoft::MatMulPackedTrellisGroup node.
class MatMulPackedTrellisGroupFusion : public GraphTransformer {
 public:
  explicit MatMulPackedTrellisGroupFusion(
      const InlinedHashSet<std::string_view>& compatible_execution_providers = {}) noexcept
      : GraphTransformer("MatMulPackedTrellisGroupFusion", compatible_execution_providers) {}

 private:
  Status ApplyImpl(Graph& graph, bool& modified, int graph_level, const logging::Logger& logger) const override;
};

}  // namespace onnxruntime
