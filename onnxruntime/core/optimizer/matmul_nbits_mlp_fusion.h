// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include "core/optimizer/graph_transformer.h"

namespace onnxruntime {

// Fuses the SwiGLU gated-activation subgraph (gate / up MatMulNBits projections around a
// SimplifiedLayerNormalization anchor) into a single MatMulNBitsMlp contrib op:
//
//   ... -> [Skip]SimplifiedLayerNormalization -+-> MatMulNBits (gate) -+-> Sigmoid -+
//                              |               |                       |            v
//                              |               |                       +----------> Mul (silu) -+
//                              |               +-> MatMulNBits (up) ---------------------------+--> Mul -> out
//                              +--> (optional) skip residual passthrough --> downstream consumers
//
// becomes
//
//   ... -> MatMulNBitsMlp(activation="silu") -+-> out
//                                             +-> (optional) residual passthrough
//
// The downstream "down" projection (a third MatMulNBits that follows the gated-activation
// output) is intentionally NOT part of this fusion -- it remains a separate MatMulNBits node
// in the resulting graph.
//
// Only activation="silu" (i.e. x * Sigmoid(x)) is matched / emitted, and the fusion is restricted
// to the WebGPU EP because MatMulNBitsMlp is a WebGPU-only contrib op.
class MatMulNBitsMlpFusion : public GraphTransformer {
 public:
  explicit MatMulNBitsMlpFusion(
      const InlinedHashSet<std::string_view>& compatible_execution_providers = {},
      bool enable_qlora_fusion = false) noexcept
      : GraphTransformer("MatMulNBitsMlpFusion", compatible_execution_providers),
        enable_qlora_fusion_(enable_qlora_fusion) {}

  bool ShouldOnlyApplyOnce() const override { return true; }

  bool CanDeferGraphResolve() const override { return true; }

  gsl::span<const std::string_view> GetRequiredOpTypes() const override {
    static constexpr std::array<std::string_view, 2> kOps = {"MatMulNBits", "MatMulNBitsQLoRA"};
    return kOps;
  }

 private:
  Status ApplyImpl(Graph& graph, bool& modified, int graph_level, const logging::Logger& logger) const override;

  const bool enable_qlora_fusion_;
};

}  // namespace onnxruntime
