// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "core/optimizer/swiglu_fusion.h"

#include <array>

#include "core/framework/tensorprotoutils.h"
#include "core/graph/graph_utils.h"
#include "core/optimizer/utils.h"

namespace onnxruntime {

namespace {

// QuickGelu's schema default; QuickGeluFusion always writes the attribute explicitly.
constexpr float kQuickGeluDefaultAlpha = 1.702f;

// Mul broadcasts but SwiGLU does not, so both operands must provably share one shape.
bool HaveSameShape(const NodeArg& a, const NodeArg& b) {
  const auto* shape_a = a.Shape();
  const auto* shape_b = b.Shape();
  if (shape_a == nullptr || shape_b == nullptr || shape_a->dim_size() == 0 ||
      shape_a->dim_size() != shape_b->dim_size()) {
    return false;
  }

  for (int i = 0; i < shape_a->dim_size(); ++i) {
    const auto& dim_a = shape_a->dim(i);
    const auto& dim_b = shape_b->dim(i);
    if (utils::HasDimValue(dim_a) && utils::HasDimValue(dim_b)) {
      if (dim_a.dim_value() != dim_b.dim_value()) return false;
    } else if (utils::HasDimParam(dim_a) && utils::HasDimParam(dim_b)) {
      if (dim_a.dim_param() != dim_b.dim_param()) return false;
    } else {
      return false;
    }
  }
  return true;
}

bool IsSupportedType(const NodeArg& arg) {
  const auto* type = arg.Type();
  return type != nullptr &&
         (*type == "tensor(float)" || *type == "tensor(float16)" || *type == "tensor(bfloat16)");
}

// Checks whether `gate` (output 0) and `up` (output 1) are the two equal last-axis halves of a single
// `Split` node with no other consumers, allowing CUDA `SwiGLU` to slice `[.., 2 * cols]` directly
// without materializing the `Split` outputs in memory.
Node* TryMatchEqualLastAxisSplit(Graph& graph, const Node& quick_gelu_node, const Node& mul_node, int up_index,
                                 const NodeArg& gate_arg) {
  if (mul_node.GetExecutionProviderType() != kCudaExecutionProvider) {
    return nullptr;
  }

  const Node::EdgeEnd* gate_edge = graph_utils::GetInputEdge(quick_gelu_node, 0);
  const Node::EdgeEnd* up_edge = graph_utils::GetInputEdge(mul_node, up_index);
  if (gate_edge == nullptr || up_edge == nullptr ||
      gate_edge->GetNode().Index() != up_edge->GetNode().Index() ||
      gate_edge->GetSrcArgIndex() != 0 || up_edge->GetSrcArgIndex() != 1) {
    return nullptr;
  }

  Node* split_node = graph.GetNode(gate_edge->GetNode().Index());
  if (split_node == nullptr ||
      !graph_utils::IsSupportedOptypeVersionAndDomain(*split_node, "Split", {1, 2, 11, 13, 18}) ||
      split_node->GetExecutionProviderType() != mul_node.GetExecutionProviderType() ||
      split_node->OutputDefs().size() != 2 ||
      !optimizer_utils::CheckOutputEdges(graph, *split_node, 2) ||
      graph_utils::GetInputEdge(*split_node, 1) != nullptr) {
    return nullptr;
  }

  const auto& split_inputs = split_node->InputDefs();
  if (split_inputs.empty() || split_inputs[0] == nullptr || !IsSupportedType(*split_inputs[0])) {
    return nullptr;
  }
  const auto* packed_shape = split_inputs[0]->Shape();
  const auto* gate_shape = gate_arg.Shape();
  if (packed_shape == nullptr || gate_shape == nullptr ||
      packed_shape->dim_size() == 0 || packed_shape->dim_size() != gate_shape->dim_size()) {
    return nullptr;
  }

  const int rank = packed_shape->dim_size();
  const auto* axis_attr = graph_utils::GetNodeAttribute(*split_node, "axis");
  const int64_t axis = axis_attr != nullptr ? axis_attr->i() : 0;
  if (axis != -1 && axis != static_cast<int64_t>(rank - 1)) {
    return nullptr;
  }

  // Equal explicit sizes only prove the halves are equal when their sum is the input width. With a symbolic width a
  // mismatched input would make Split fail at run time but SwiGLU succeed, so keep Split unless the width is known.
  const auto& gate_last_dim = gate_shape->dim(rank - 1);
  const auto& packed_last_dim = packed_shape->dim(rank - 1);
  const auto explicit_halves_cover_input = [&](int64_t half) {
    return half >= 0 && utils::HasDimValue(packed_last_dim) && packed_last_dim.dim_value() == 2 * half;
  };

  if (split_inputs.size() >= 2 && split_inputs[1] != nullptr && split_inputs[1]->Exists()) {
    InlinedVector<int64_t> split_sizes;
    if (!optimizer_utils::AppendTensorFromInitializer(graph, *split_inputs[1], split_sizes, /*require_constant=*/true) ||
        split_sizes.size() != 2 || split_sizes[0] != split_sizes[1] || !explicit_halves_cover_input(split_sizes[0])) {
      return nullptr;
    }
    return split_node;
  }

  if (const auto* split_attr = graph_utils::GetNodeAttribute(*split_node, "split"); split_attr != nullptr) {
    if (split_attr->ints_size() != 2 || split_attr->ints(0) != split_attr->ints(1) ||
        !explicit_halves_cover_input(split_attr->ints(0))) {
      return nullptr;
    }
    return split_node;
  }

  // Split-18 without an explicit `split` input divides into equal halves iff the split dimension is even.
  if (utils::HasDimValue(packed_last_dim)) {
    if (packed_last_dim.dim_value() < 0 || packed_last_dim.dim_value() % 2 != 0) {
      return nullptr;
    }
    if (utils::HasDimValue(gate_last_dim) && packed_last_dim.dim_value() != 2 * gate_last_dim.dim_value()) {
      return nullptr;
    }
    return split_node;
  }

  return nullptr;
}

}  // namespace

Status SwiGluFusion::ApplyImpl(Graph& graph, bool& modified, int graph_level, const logging::Logger& logger) const {
  GraphViewer graph_viewer(graph);
  const auto& node_topology_list = graph_viewer.GetNodesInTopologicalOrder();
  for (auto node_index : node_topology_list) {
    auto* p_node = graph.GetNode(node_index);
    if (p_node == nullptr) continue;

    Node& mul_node = *p_node;
    ORT_RETURN_IF_ERROR(Recurse(mul_node, modified, graph_level, logger));

    if (!graph_utils::IsSupportedOptypeVersionAndDomain(mul_node, "Mul", {7, 13, 14}) ||
        !graph_utils::IsSupportedProvider(mul_node, GetCompatibleExecutionProviders())) {
      continue;
    }

    int gate_index = -1;
    for (int i = 0; i < 2; ++i) {
      const Node* input_node = graph_utils::GetInputNode(mul_node, i);
      if (input_node != nullptr &&
          graph_utils::IsSupportedOptypeVersionAndDomain(*input_node, "QuickGelu", {1}, kMSDomain) &&
          input_node->GetExecutionProviderType() == mul_node.GetExecutionProviderType() &&
          optimizer_utils::CheckOutputEdges(graph, *input_node, 1)) {
        gate_index = i;
        break;
      }
    }
    if (gate_index < 0) continue;

    const int up_index = 1 - gate_index;
    Node& quick_gelu_node = *graph.GetNode(graph_utils::GetInputNode(mul_node, gate_index)->Index());
    NodeArg* gate_arg = quick_gelu_node.MutableInputDefs()[0];
    NodeArg* up_arg = mul_node.MutableInputDefs()[up_index];
    if (!IsSupportedType(*gate_arg) || !HaveSameShape(*gate_arg, *up_arg)) continue;

    const auto* alpha_attr = graph_utils::GetNodeAttribute(quick_gelu_node, "alpha");
    const float alpha = alpha_attr != nullptr ? alpha_attr->f() : kQuickGeluDefaultAlpha;

    if (Node* split_node = TryMatchEqualLastAxisSplit(graph, quick_gelu_node, mul_node, up_index, *gate_arg);
        split_node != nullptr) {
      NodeArg* packed_arg = split_node->MutableInputDefs()[0];
      Node& swiglu_node = graph.AddNode(graph.GenerateNodeName(mul_node.Name() + "/SwiGluFusion/"), "SwiGLU",
                                        "fused Split, QuickGelu, and Mul", std::array{packed_arg},
                                        std::array{mul_node.MutableOutputDefs()[0]}, nullptr, kMSDomain);
      swiglu_node.AddAttribute("activation_alpha", alpha);
      swiglu_node.AddAttribute("round_activation", static_cast<int64_t>(1));
      swiglu_node.SetExecutionProviderType(mul_node.GetExecutionProviderType());

      graph_utils::FinalizeNodeFusion(graph, {*split_node, quick_gelu_node, mul_node}, swiglu_node);
      modified = true;
      continue;
    }

    // FinalizeNodeFusion only moves input edges of the first fused node, so `up` is re-wired below.
    const Node::EdgeEnd* up_edge = graph_utils::GetInputEdge(mul_node, up_index);
    const NodeIndex up_src_node = up_edge != nullptr ? up_edge->GetNode().Index() : 0;
    const int up_src_arg_index = up_edge != nullptr ? up_edge->GetSrcArgIndex() : -1;

    Node& swiglu_node = graph.AddNode(graph.GenerateNodeName(mul_node.Name() + "/SwiGluFusion/"), "SwiGLU",
                                      "fused QuickGelu and Mul", std::array{gate_arg, up_arg},
                                      std::array{mul_node.MutableOutputDefs()[0]}, nullptr, kMSDomain);
    swiglu_node.AddAttribute("activation_alpha", alpha);
    // QuickGelu rounds to T before the Mul; keep that rounding so the fusion does not change results.
    swiglu_node.AddAttribute("round_activation", static_cast<int64_t>(1));
    swiglu_node.SetExecutionProviderType(mul_node.GetExecutionProviderType());

    graph_utils::FinalizeNodeFusion(graph, {quick_gelu_node, mul_node}, swiglu_node);
    if (up_src_arg_index >= 0) {
      graph.AddEdge(up_src_node, swiglu_node.Index(), up_src_arg_index, 1);
    }
    modified = true;
  }

  return Status::OK();
}

}  // namespace onnxruntime
