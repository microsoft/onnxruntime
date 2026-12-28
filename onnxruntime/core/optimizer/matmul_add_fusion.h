// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include "core/optimizer/graph_transformer.h"

namespace onnxruntime {

class MatMulAddFusion : public GraphTransformer {
 public:
  gsl::span<const std::string_view> GetRequiredOpTypes() const override {
    static constexpr std::array<std::string_view, 1> kOps = {"MatMul"};
    return kOps;
  }

  bool CanPreFilterByCompatibleExecutionProviders() const override { return true; }

  MatMulAddFusion(const InlinedHashSet<std::string_view>& compatible_execution_providers = {},
                  const bool preserve_attention_pattern = true) noexcept
      : GraphTransformer("MatMulAddFusion", compatible_execution_providers),
        preserve_attention_pattern_(preserve_attention_pattern) {}

  Status ApplyImpl(Graph& graph, bool& modified, int graph_level, const logging::Logger& logger) const override;

 private:
  bool preserve_attention_pattern_;
};

}  // namespace onnxruntime
