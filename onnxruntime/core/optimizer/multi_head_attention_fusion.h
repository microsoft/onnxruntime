// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include "core/optimizer/graph_transformer.h"

namespace onnxruntime {

/**
@Class MultiHeadAttentionFusion

Fuses unmasked scaled-dot-product attention into a com.microsoft MultiHeadAttention node for the WebGPU EP.

Three structural patterns are supported:

1. ViT-style head-split attention (e.g. HuggingFace ViT / DINOv2) with separate Q, K and V projections:

    Q -> Reshape[*,*,N,H] -> Transpose(0,2,1,3) --+
                                                  MatMul -> Div|Mul(scalar)? -> Softmax(-1)
    K -> Reshape[*,*,N,H] -> Transpose(0,2,3,1) --+                                 |
                                                                                    MatMul -> Transpose(0,2,1,3)
    V -> Reshape[*,*,N,H] -> Transpose(0,2,1,3) ------------------------------------+         -> Reshape(out)

   Rewritten to:

    Q -> Reshape[*,*,N,H] -> Reshape[0,0,-1] --+
    K -> Reshape[*,*,N,H] -> Reshape[0,0,-1] --+-> MultiHeadAttention(num_heads=N, scale) -> Reshape(out)
    V -> Reshape[*,*,N,H] -> Reshape[0,0,-1] --+

2. General 4D BNSH SDPA (e.g. post-RoPE audio transformers such as BS-RoFormer), with optional pre-MatMul
   scalar Q/K scaling, optional upstream Q Transpose(0,2,1,3) bypass, and optional downstream Transpose(0,2,1,3)
   bypass (into a fusable Reshape) or zero-copy Reshape([0,0,N,H]) replacement. K and V stay in 4D BNSH layout:

    Q [B,N,Sq,H] (or BSNH -> Transpose(0,2,1,3)) -> Mul|Div(scalar)? --+
                                                                       MatMul -> Div|Mul(scalar)? -> Softmax(-1)
    K [B,N,Sk,H] -> Transpose(0,1,3,2) -> Mul|Div(scalar)? ------------+                                |
                                                                                                        MatMul -> ...
    V [B,N,Sk,H] ---------------------------------------------------------------------------------------+

3. Static batch-1 SBNH SDPA (e.g. PyTorch nn.MultiheadAttention / HTDemucs), where Q/K/V enter as [S,1,N,H] via
   Transpose(1,2,0,3) / Transpose(1,2,3,0) with optional pre-MatMul scalar scaling and exit via Transpose(2,0,1,3)
   (bypassed into a fusable Reshape or replaced with zero-copy Reshape([-1,1,N,H])). All 4 transposes are eliminated
   and inputs/outputs are reshaped directly between [S,1,N,H] and [1,S,N*H].

Besides the structural match, the fusion requires Q, K and V to share their batch dim, head count and head size, and
it only fires when the WebGPU MultiHeadAttention kernel would take its dense FlashAttention prefill path: a head size
that is a multiple of 8 and fits the guaranteed workgroup storage, and a query length that is not statically known to
be below 32 (or below 128 on pure 4D BNSH when both Q and output Transpose(0,2,1,3) dispatches must be inserted).
These cutoffs are specific to the WebGPU kernel, so the transformer is only meant to be registered for the WebGPU EP.
*/
class MultiHeadAttentionFusion : public GraphTransformer {
 public:
  explicit MultiHeadAttentionFusion(const InlinedHashSet<std::string_view>& compatible_execution_providers) noexcept
      : GraphTransformer("MultiHeadAttentionFusion", compatible_execution_providers) {
  }

  gsl::span<const std::string_view> GetRequiredOpTypes() const override {
    static constexpr std::array<std::string_view, 1> kOps = {"Softmax"};
    return kOps;
  }

  bool CanPreFilterByCompatibleExecutionProviders() const override { return true; }

  Status ApplyImpl(Graph& graph, bool& modified, int graph_level, const logging::Logger& logger) const override;
};

}  // namespace onnxruntime
