// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "core/optimizer/gemm_transpose_fusion.h"

#include <algorithm>

#include "core/common/inlined_containers.h"
#include "core/graph/graph_utils.h"
#include "core/optimizer/initializer.h"
#include "core/optimizer/utils.h"

using namespace ONNX_NAMESPACE;
using namespace onnxruntime::common;
namespace onnxruntime {

static bool IsMatrixTranspose(const Node& transpose_node) {
  const auto perm_attr = transpose_node.GetAttributes().find("perm");
  if (perm_attr != transpose_node.GetAttributes().end()) {
    const auto perms = RetrieveValues<int64_t>(perm_attr->second);
    return perms.size() == 2 && perms[0] == 1 && perms[1] == 0;
  }

  const auto* shape = transpose_node.InputDefs()[0]->Shape();
  return shape != nullptr && shape->dim_size() == 2;
}

Status GemmTransposeFusion::Apply(Graph& graph, Node& node, RewriteRuleEffect& modified, const logging::Logger&) const {
  auto& gemm_node = node;
  const Node* A_node_ptr = graph_utils::GetInputNode(gemm_node, 0);
  const Node* B_node_ptr = graph_utils::GetInputNode(gemm_node, 1);
  const auto output_node_ptr = gemm_node.OutputNodesBegin();

  // get currently set attributes of Gemm
  bool transA = static_cast<bool>(gemm_node.GetAttributes().at("transA").i());
  bool transB = static_cast<bool>(gemm_node.GetAttributes().at("transB").i());

  std::vector<std::reference_wrapper<Node>> nodes_to_remove;
  auto new_gemm_input_defs = gemm_node.MutableInputDefs();

  // Producers of the inputs the new Gemm may read, taken from live edges. The by-name producer lookup can be stale in
  // the middle of a pass, e.g. after an earlier fusion replaced the node that produced a name.
  InlinedHashMap<const NodeArg*, std::pair<NodeIndex, int>> input_producers;
  auto add_input_producers = [&input_producers](const Node& consumer) {
    for (auto it = consumer.InputEdgesBegin(), end = consumer.InputEdgesEnd(); it != end; ++it) {
      input_producers.emplace(consumer.InputDefs()[it->GetDstArgIndex()],
                              std::make_pair(it->GetNode().Index(), it->GetSrcArgIndex()));
    }
  };
  add_input_producers(gemm_node);

  // check if input A is a Transpose
  if (A_node_ptr != nullptr && A_node_ptr->OpType() == "Transpose" && IsMatrixTranspose(*A_node_ptr) &&
      !graph.NodeProducesGraphOutput(*A_node_ptr)) {
    // make sure all consumers are gemm nodes to avoid possible double transpose
    std::vector<const Node*> gemm_nodes = graph_utils::FindChildrenByType(*A_node_ptr, "Gemm");
    if (gemm_nodes.size() == A_node_ptr->GetOutputEdgesCount()) {
      Node& A_node = *graph.GetNode(A_node_ptr->Index());
      add_input_producers(A_node);
      transA = !transA;
      if (A_node.GetOutputEdgesCount() > 1) {
        // remove only the edge between the Transpose and Gemm nodes, the Transpose won't be removed
        // since it's still connected to other Gemm. When transformation for the last connected Gemm is
        // being processed, it would fall into the else {} below to remove the Transpose node
        int output_idx = graph_utils::GetNodeOutputIndexFromOutputName(A_node, gemm_node.MutableInputDefs()[0]->Name());
        graph.RemoveEdge(A_node.Index(), gemm_node.Index(), output_idx, 0);
      } else {
        nodes_to_remove.push_back(A_node);
      }
      new_gemm_input_defs[0] = A_node.MutableInputDefs()[0];
    }
  }
  // check if input B is a Transpose
  if (B_node_ptr != nullptr && B_node_ptr->OpType() == "Transpose" && IsMatrixTranspose(*B_node_ptr) &&
      !graph.NodeProducesGraphOutput(*B_node_ptr)) {
    std::vector<const Node*> gemm_nodes = graph_utils::FindChildrenByType(*B_node_ptr, "Gemm");
    if (gemm_nodes.size() == B_node_ptr->GetOutputEdgesCount()) {
      Node& B_node = *graph.GetNode(B_node_ptr->Index());
      add_input_producers(B_node);
      transB = !transB;
      if (B_node.GetOutputEdgesCount() > 1) {
        int output_idx = graph_utils::GetNodeOutputIndexFromOutputName(B_node, gemm_node.MutableInputDefs()[1]->Name());
        graph.RemoveEdge(B_node.Index(), gemm_node.Index(), output_idx, 1);
      } else {
        nodes_to_remove.push_back(B_node);
      }
      new_gemm_input_defs[1] = B_node.MutableInputDefs()[0];
    }
  }

  nodes_to_remove.push_back(gemm_node);

  // check if output node is Transpose
  if (output_node_ptr != gemm_node.OutputNodesEnd() &&
      gemm_node.InputDefs().size() <= 2 &&  // C is missing
      output_node_ptr->OpType() == "Transpose" && IsMatrixTranspose(*output_node_ptr)) {
    Node& output_node = *graph.GetNode(output_node_ptr->Index());
    // (AB)' = B'A' : reverse the inputs
    std::reverse(new_gemm_input_defs.begin(), new_gemm_input_defs.end());
    bool new_transB = !transA;
    transA = !transB;
    transB = new_transB;

    nodes_to_remove.push_back(output_node);
  }

  Node& new_gemm_node = graph.AddNode(graph.GenerateNodeName(gemm_node.Name() + "/GemmTransposeFusion/"),
                                      gemm_node.OpType(),
                                      "Fused Gemm with Transpose",
                                      new_gemm_input_defs,
                                      {},
                                      gemm_node,
                                      nullptr,
                                      gemm_node.Domain());
  new_gemm_node.AddAttribute("transA", static_cast<int64_t>(transA));
  new_gemm_node.AddAttribute("transB", static_cast<int64_t>(transB));
  new_gemm_node.AddAttribute("alpha", gemm_node.GetAttributes().at("alpha").f());
  new_gemm_node.AddAttribute("beta", gemm_node.GetAttributes().at("beta").f());

  new_gemm_node.SetExecutionProviderType(gemm_node.GetExecutionProviderType());

  // FinalizeNodeFusion only moves the input edges of nodes_to_remove[0]. Connect every other input to its producer,
  // e.g. a Transpose that is kept because it has a non-Gemm consumer. Without the edge, later rewrites such as
  // EliminateIdentity treat that consumer as the only one and may rename the producer's output.
  for (int i = 0, end = static_cast<int>(new_gemm_input_defs.size()); i < end; ++i) {
    const auto producer = input_producers.find(new_gemm_input_defs[i]);
    if (producer == input_producers.end()) {
      continue;
    }
    const auto [producer_index, src_idx] = producer->second;
    if (std::any_of(nodes_to_remove.begin(), nodes_to_remove.end(),
                    [producer_index](const Node& n) { return n.Index() == producer_index; })) {
      continue;
    }
    graph.AddEdge(producer_index, new_gemm_node.Index(), src_idx, i);
  }

  graph_utils::FinalizeNodeFusion(graph, nodes_to_remove, new_gemm_node);

  modified = RewriteRuleEffect::kRemovedCurrentNode;

  return Status::OK();
}

bool GemmTransposeFusion::SatisfyCondition(const Graph& graph, const Node& node, const logging::Logger&) const {
  if (!graph_utils::IsSupportedOptypeVersionAndDomain(node, "Gemm", {1, 6, 7, 9, 11, 13}) ||
      node.GetOutputEdgesCount() > 1) {
    return false;
  }

  // Fusion can be applied if there is a transpose at either of the inputs
  for (auto node_it = node.InputNodesBegin(); node_it != node.InputNodesEnd(); ++node_it) {
    if (graph_utils::IsSupportedOptypeVersionAndDomain(*node_it, "Transpose", {1, 13, 21, 23, 24, 25}) &&
        IsMatrixTranspose(*node_it) &&
        !graph.NodeProducesGraphOutput(*node_it) &&
        // Make sure the two nodes do not span execution providers.
        node_it->GetExecutionProviderType() == node.GetExecutionProviderType()) {
      // acceptable if all consumer(s) are gemm node(s)
      std::vector<const Node*> gemm_nodes = graph_utils::FindChildrenByType(*node_it, "Gemm");
      if (gemm_nodes.size() == node_it->GetOutputEdgesCount()) {
        return true;
      }
    }
  }

  // Fusion can be applied if there is a Transpose at the output of Gemm
  // by the rule (AB)' = B'A' provided that C is missing
  // Supported for Opset >=11 as earlier opsets have C as a required input
  if (!graph_utils::IsSupportedOptypeVersionAndDomain(node, "Gemm", {11, 13}) ||
      graph.NodeProducesGraphOutput(node) ||
      // verify that C is missing
      node.InputDefs().size() > 2) {
    return false;
  }

  const auto next_node_it = node.OutputNodesBegin();
  if (next_node_it != node.OutputNodesEnd() &&
      graph_utils::IsSupportedOptypeVersionAndDomain(*next_node_it, "Transpose", {1, 13, 21, 23, 24, 25}) &&
      IsMatrixTranspose(*next_node_it) &&
      next_node_it->GetInputEdgesCount() == 1 &&
      // Make sure the two nodes do not span execution providers.
      next_node_it->GetExecutionProviderType() == node.GetExecutionProviderType()) {
    return true;
  }

  // none of the above transpose conditions were met
  return false;
}

}  // namespace onnxruntime
