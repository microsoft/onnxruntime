// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "core/optimizer/matmul_nbits_qkv_fusion.h"

#include <array>
#include <optional>
#include <vector>

#include "core/graph/graph_utils.h"
#include "core/graph/node_attr_utils.h"
#include "core/optimizer/matmul_nbits_fusion_utils.h"
#include "core/optimizer/utils.h"

namespace onnxruntime {

namespace {

using matmul_nbits_fusion_utils::GetFloatAttr;
using matmul_nbits_fusion_utils::GetIntAttr;
using matmul_nbits_fusion_utils::HasInput;
using matmul_nbits_fusion_utils::HasProducedOutput;
using matmul_nbits_fusion_utils::IsSupportedSimplifiedLayerNormalization;
using matmul_nbits_fusion_utils::IsSupportedSkipSimplifiedLayerNormalization;

bool IsSupportedNormForFusion(const Node& node) {
  return IsSupportedSimplifiedLayerNormalization(node) || IsSupportedSkipSimplifiedLayerNormalization(node);
}

bool IsMatMulNBitsWithoutOptionalInputs(const Node& node) {
  if (graph_utils::IsSupportedOptypeVersionAndDomain(node, "MatMulNBitsQLoRA", {1}, kMSDomain)) {
    return node.InputDefs().size() == 7 && GetIntAttr(node, "lora_bits", 8) == 8 &&
           GetIntAttr(node, "lora_block_size", 32) == 32;
  }
  return graph_utils::IsSupportedOptypeVersionAndDomain(node, "MatMulNBits", {1}, kMSDomain) &&
         !HasInput(node, 3) && !HasInput(node, 4) && !HasInput(node, 5);
}

struct QkvNodes {
  const Node* q = nullptr;
  const Node* k = nullptr;
  const Node* v = nullptr;
};

bool HasOutputConsumers(const Node& node, size_t index) {
  if (!HasProducedOutput(node, index)) {
    return false;
  }
  for (auto edge_it = node.OutputEdgesBegin(); edge_it != node.OutputEdgesEnd(); ++edge_it) {
    if (static_cast<size_t>(edge_it->GetSrcArgIndex()) == index) {
      return true;
    }
  }
  return false;
}

// Output 0 of the norm is consumed by the fused op, so it must not be a graph output.
// For SkipSimplifiedLayerNormalization the optional residual sum at output 3 is
// preserved by the fused MatMulNBitsQkv op, so it is allowed to remain a graph output.
// Outputs 1 and 2 (mean / inv_std_var) are not exposed by the fused op and must not
// be graph outputs or feed any downstream nodes.
bool IsSupportedNormGraphOutputsForFusion(const Graph& graph, const Node& norm) {
  const auto graph_output_indices = graph.GetNodeOutputsInGraphOutputs(norm);
  const bool is_skip_sln = IsSupportedSkipSimplifiedLayerNormalization(norm);
  for (int idx : graph_output_indices) {
    if (idx == 0) {
      return false;
    }
    if (idx == 1 || idx == 2) {
      return false;
    }
    if (idx == 3 && !is_skip_sln) {
      return false;
    }
  }
  // Mean / inv_std_var (outputs 1 and 2) must not feed downstream nodes either.
  for (size_t i = 1; i <= 2 && i < norm.OutputDefs().size(); ++i) {
    if (HasOutputConsumers(norm, i)) {
      return false;
    }
  }
  return true;
}

std::optional<QkvNodes> GetQkvNodes(const Graph& graph, const Node& norm) {
  if (!HasProducedOutput(norm, 0) || !IsSupportedNormGraphOutputsForFusion(graph, norm)) {
    return std::nullopt;
  }

  std::array<const Node*, 3> consumers{};
  size_t consumer_index = 0;
  for (auto edge_it = norm.OutputEdgesBegin(); edge_it != norm.OutputEdgesEnd(); ++edge_it) {
    if (edge_it->GetSrcArgIndex() != 0) {
      continue;
    }

    if (consumer_index >= consumers.size()) {
      return std::nullopt;
    }

    if (edge_it->GetDstArgIndex() != 0) {
      return std::nullopt;
    }

    const Node* consumer = graph.GetNode(edge_it->GetNode().Index());
    if (consumer == nullptr || !IsMatMulNBitsWithoutOptionalInputs(*consumer)) {
      return std::nullopt;
    }

    consumers[consumer_index++] = consumer;
  }

  if (consumer_index != consumers.size()) {
    return std::nullopt;
  }

  const int64_t n0 = GetIntAttr(*consumers[0], "N", -1, true);
  const int64_t n1 = GetIntAttr(*consumers[1], "N", -1, true);
  const int64_t n2 = GetIntAttr(*consumers[2], "N", -1, true);

  // Identify Q vs K/V by the `N` attribute: in GQA/MQA models (Qwen3, Llama3,
  // Mistral, ...) Q projects to a different hidden dim than K/V which share
  // N_kv. This is the only pattern the fused MatMulNBitsQkv kernel currently
  // targets. Classic MHA models (GPT-2, BERT) where N_q == N_kv don't match
  // any of the n_q != n_kv branches below and fall through to nullopt — safe
  // but a missed optimization. Supporting equal-N MHA would require a
  // disambiguator (e.g. attention-graph topology) and is left for a future
  // change.
  QkvNodes qkv;
  if (n0 != n1 && n1 == n2) {
    qkv = {consumers[0], consumers[1], consumers[2]};
  } else if (n1 != n0 && n0 == n2) {
    qkv = {consumers[1], consumers[0], consumers[2]};
  } else if (n2 != n0 && n0 == n1) {
    qkv = {consumers[2], consumers[0], consumers[1]};
  } else {
    return std::nullopt;
  }

  return qkv;
}

bool HasSupportedExecutionProvider(const Node& node) {
  return node.GetExecutionProviderType() == kWebGpuExecutionProvider;
}

bool IsFuseCandidate(const Node& norm, const QkvNodes& qkv) {
  if (!IsSupportedNormForFusion(norm) || qkv.q == nullptr || qkv.k == nullptr || qkv.v == nullptr) {
    return false;
  }

  if (!HasSupportedExecutionProvider(norm) || !HasSupportedExecutionProvider(*qkv.q) ||
      !HasSupportedExecutionProvider(*qkv.k) || !HasSupportedExecutionProvider(*qkv.v)) {
    return false;
  }
  if (qkv.q->OpType() != qkv.k->OpType() || qkv.q->OpType() != qkv.v->OpType()) return false;
  if (qkv.q->OpType() == "MatMulNBitsQLoRA") {
    const auto elem_type = [](const Node& n, size_t idx) -> int32_t {
      if (idx >= n.InputDefs().size() || n.InputDefs()[idx] == nullptr) {
        return ONNX_NAMESPACE::TensorProto::UNDEFINED;
      }
      const auto* t = n.InputDefs()[idx]->TypeAsProto();
      return (t && t->has_tensor_type()) ? t->tensor_type().elem_type() : ONNX_NAMESPACE::TensorProto::UNDEFINED;
    };
    const int32_t q_ta = elem_type(*qkv.q, 3);
    const int32_t q_ts = elem_type(*qkv.q, 4);
    if (q_ta == ONNX_NAMESPACE::TensorProto::UNDEFINED || q_ts == ONNX_NAMESPACE::TensorProto::UNDEFINED) {
      return false;
    }
    for (const Node* projection : {qkv.k, qkv.v}) {
      if (GetIntAttr(*projection, "lora_bits", 8) != GetIntAttr(*qkv.q, "lora_bits", 8) ||
          GetIntAttr(*projection, "lora_block_size", 32) != GetIntAttr(*qkv.q, "lora_block_size", 32) ||
          elem_type(*projection, 3) != q_ta || elem_type(*projection, 4) != q_ts) {
        return false;
      }
    }
  }

  const size_t min_norm_inputs = IsSupportedSkipSimplifiedLayerNormalization(norm) ? 3u : 2u;
  if (norm.InputDefs().size() < min_norm_inputs || qkv.q->InputDefs().empty() || qkv.k->InputDefs().empty() || qkv.v->InputDefs().empty()) {
    return false;
  }

  if (qkv.q->InputDefs()[0] != norm.OutputDefs()[0] || qkv.k->InputDefs()[0] != norm.OutputDefs()[0] ||
      qkv.v->InputDefs()[0] != norm.OutputDefs()[0]) {
    return false;
  }

  const int64_t q_k = GetIntAttr(*qkv.q, "K", -1, true);
  const int64_t k_k = GetIntAttr(*qkv.k, "K", -1, true);
  const int64_t v_k = GetIntAttr(*qkv.v, "K", -1, true);
  const int64_t q_bits = GetIntAttr(*qkv.q, "bits", 4);
  const int64_t k_bits = GetIntAttr(*qkv.k, "bits", 4);
  const int64_t v_bits = GetIntAttr(*qkv.v, "bits", 4);
  const int64_t q_block_size = GetIntAttr(*qkv.q, "block_size", -1, true);
  const int64_t k_block_size = GetIntAttr(*qkv.k, "block_size", -1, true);
  const int64_t v_block_size = GetIntAttr(*qkv.v, "block_size", -1, true);
  const int64_t q_accuracy_level = GetIntAttr(*qkv.q, "accuracy_level", 0);
  const int64_t k_accuracy_level = GetIntAttr(*qkv.k, "accuracy_level", 0);
  const int64_t v_accuracy_level = GetIntAttr(*qkv.v, "accuracy_level", 0);

  // Fusion intentionally narrower than the kernel: although MatMulNBits
  // accepts {2, 4, 8} bits and any block_size, the MatMulNBitsQkv fused
  // decode fast path is only specialized for 4-bit / block_size=32 (see
  // contrib_ops/webgpu/quantization/matmul_nbits_qkv.cc). Rewriting the graph
  // for other configs would force a kernel-side fallback to the unfused path
  // while losing the ability to run the original Q/K/V projections with their
  // own preferred kernels, so we skip fusion for them.
  return q_k == k_k && q_k == v_k &&
         q_bits == k_bits && q_bits == v_bits && q_bits == 4 &&
         q_block_size == k_block_size && q_block_size == v_block_size && q_block_size == 32 &&
         q_accuracy_level == k_accuracy_level && q_accuracy_level == v_accuracy_level;
}

}  // namespace

Status MatMulNBitsQkvFusion::ApplyImpl(Graph& graph, bool& modified, int graph_level,
                                       const logging::Logger& logger) const {
  GraphViewer graph_viewer(graph);
  const auto& node_topology_list = graph_viewer.GetNodesInTopologicalOrder();

  for (auto node_index : node_topology_list) {
    auto* node_ptr = graph.GetNode(node_index);
    if (node_ptr == nullptr) {
      continue;
    }

    auto& node = *node_ptr;
    ORT_RETURN_IF_ERROR(Recurse(node, modified, graph_level, logger));

    if (!IsSupportedNormForFusion(node)) {
      continue;
    }

    const auto qkv_nodes = GetQkvNodes(graph, node);
    if (!qkv_nodes || !IsFuseCandidate(node, *qkv_nodes)) {
      continue;
    }
    if (qkv_nodes->q->OpType() == "MatMulNBitsQLoRA" && !enable_qlora_fusion_) {
      continue;
    }

    const int64_t K = GetIntAttr(*qkv_nodes->q, "K", -1, true);
    const int64_t Nq = GetIntAttr(*qkv_nodes->q, "N", -1, true);
    const int64_t Nkv = GetIntAttr(*qkv_nodes->k, "N", -1, true);
    const int64_t bits = GetIntAttr(*qkv_nodes->q, "bits", 4);
    const int64_t block_size = GetIntAttr(*qkv_nodes->q, "block_size", -1, true);
    const int64_t accuracy_level = GetIntAttr(*qkv_nodes->q, "accuracy_level", 0);
    const float epsilon = GetFloatAttr(node, "epsilon", 1e-6f);

    const bool is_skip_sln = IsSupportedSkipSimplifiedLayerNormalization(node);

    LOGS(logger, VERBOSE) << "MatMulNBitsQkvFusion: matched norm='" << node.Name()
                          << "' q='" << qkv_nodes->q->Name() << "' k='" << qkv_nodes->k->Name()
                          << "' v='" << qkv_nodes->v->Name() << "' attrs={K=" << K
                          << ", Nq=" << Nq << ", Nkv=" << Nkv << ", bits=" << bits
                          << ", block_size=" << block_size << ", accuracy_level=" << accuracy_level
                          << ", epsilon=" << epsilon << ", skip_sln=" << is_skip_sln << "}";

    NodeAttributes attrs;
    utils::SetNodeAttribute(utils::MakeAttribute("K", K), attrs);
    utils::SetNodeAttribute(utils::MakeAttribute("Nq", Nq), attrs);
    utils::SetNodeAttribute(utils::MakeAttribute("Nkv", Nkv), attrs);
    utils::SetNodeAttribute(utils::MakeAttribute("bits", bits), attrs);
    utils::SetNodeAttribute(utils::MakeAttribute("block_size", block_size), attrs);
    utils::SetNodeAttribute(utils::MakeAttribute("accuracy_level", accuracy_level), attrs);
    utils::SetNodeAttribute(utils::MakeAttribute("epsilon", epsilon), attrs);
    const bool is_qlora = qkv_nodes->q->OpType() == "MatMulNBitsQLoRA";
    if (is_qlora) {
      utils::SetNodeAttribute(utils::MakeAttribute("lora_bits", GetIntAttr(*qkv_nodes->q, "lora_bits", 8)), attrs);
      utils::SetNodeAttribute(utils::MakeAttribute("lora_block_size", GetIntAttr(*qkv_nodes->q, "lora_block_size", 32)), attrs);
    }

    NodeArg& empty_arg = graph.GetOrCreateNodeArg("", nullptr);

    InlinedVector<NodeArg*> fused_inputs{
        const_cast<NodeArg*>(node.InputDefs()[0]),
        is_skip_sln ? const_cast<NodeArg*>(node.InputDefs()[1]) : &empty_arg,
        const_cast<NodeArg*>(node.InputDefs()[is_skip_sln ? 2 : 1]),
        const_cast<NodeArg*>(qkv_nodes->q->InputDefs()[1]),
        const_cast<NodeArg*>(qkv_nodes->q->InputDefs()[2]),
        &empty_arg,
        const_cast<NodeArg*>(qkv_nodes->k->InputDefs()[1]),
        const_cast<NodeArg*>(qkv_nodes->k->InputDefs()[2]),
        &empty_arg,
        const_cast<NodeArg*>(qkv_nodes->v->InputDefs()[1]),
        const_cast<NodeArg*>(qkv_nodes->v->InputDefs()[2]),
        &empty_arg,
    };
    if (is_qlora) {
      for (const Node* projection : {qkv_nodes->q, qkv_nodes->k, qkv_nodes->v}) {
        for (size_t input = 3; input < 7; ++input) {
          fused_inputs.push_back(const_cast<NodeArg*>(projection->InputDefs()[input]));
        }
      }
    }

    InlinedVector<NodeArg*> fused_outputs{
        const_cast<NodeArg*>(qkv_nodes->q->OutputDefs()[0]),
        const_cast<NodeArg*>(qkv_nodes->k->OutputDefs()[0]),
        const_cast<NodeArg*>(qkv_nodes->v->OutputDefs()[0]),
    };
    if (is_skip_sln && HasProducedOutput(node, 3)) {
      fused_outputs.push_back(const_cast<NodeArg*>(node.OutputDefs()[3]));
    }

    const bool has_residual_output = is_skip_sln && HasProducedOutput(node, 3);
    const std::string norm_name = node.Name();
    const std::string q_name = qkv_nodes->q->Name();
    const std::string k_name = qkv_nodes->k->Name();
    const std::string v_name = qkv_nodes->v->Name();

    const auto norm_input_edges = graph_utils::GraphEdge::GetNodeInputEdges(node);
    const auto q_input_edges = graph_utils::GraphEdge::GetNodeInputEdges(*qkv_nodes->q);
    const auto k_input_edges = graph_utils::GraphEdge::GetNodeInputEdges(*qkv_nodes->k);
    const auto v_input_edges = graph_utils::GraphEdge::GetNodeInputEdges(*qkv_nodes->v);
    const auto q_output_edges = graph_utils::GraphEdge::GetNodeOutputEdges(*qkv_nodes->q);
    const auto k_output_edges = graph_utils::GraphEdge::GetNodeOutputEdges(*qkv_nodes->k);
    const auto v_output_edges = graph_utils::GraphEdge::GetNodeOutputEdges(*qkv_nodes->v);
    const auto norm_output_edges = has_residual_output
                                       ? graph_utils::GraphEdge::GetNodeOutputEdges(node)
                                       : std::vector<graph_utils::GraphEdge>{};
    auto detach_and_remove_node = [&](Node& target) {
      for (const NodeArg* input_arg : target.InputDefs()) {
        if (input_arg != nullptr && input_arg->Exists()) {
          graph.RemoveConsumerNode(input_arg->Name(), &target);
        }
      }
      for (const NodeArg* output_arg : target.OutputDefs()) {
        if (output_arg != nullptr && output_arg->Exists()) {
          graph.RemoveProducerNode(output_arg->Name());
        }
      }
      graph_utils::RemoveNodeOutputEdges(graph, target);
      graph.RemoveNode(target.Index());
    };

    detach_and_remove_node(const_cast<Node&>(*qkv_nodes->q));
    detach_and_remove_node(const_cast<Node&>(*qkv_nodes->k));
    detach_and_remove_node(const_cast<Node&>(*qkv_nodes->v));
    detach_and_remove_node(node);

    const char* fused_op = is_qlora ? "MatMulNBitsQLoRAQkv" : "MatMulNBitsQkv";
    Node& fused_node = graph.AddNode(graph.GenerateNodeName(fused_op),
                                     fused_op,
                                     "fused SimplifiedLayerNormalization with Q/K/V MatMulNBits projections",
                                     fused_inputs,
                                     fused_outputs,
                                     &attrs,
                                     kMSDomain);
    fused_node.SetExecutionProviderType(kWebGpuExecutionProvider);
    ORT_RETURN_IF_NOT(graph.SetOpSchemaFromRegistryForNode(fused_node),
                      "Failed to set op schema for ", fused_node.Name());
    for (const NodeArg* input_arg : fused_node.InputDefs()) {
      if (input_arg != nullptr && input_arg->Exists()) {
        graph.AddConsumerNode(input_arg->Name(), &fused_node);
      }
    }
    for (const NodeArg* output_arg : fused_node.OutputDefs()) {
      if (output_arg != nullptr && output_arg->Exists()) {
        graph.UpdateProducerNode(output_arg->Name(), fused_node.Index());
      }
    }

    LOGS(logger, VERBOSE) << "MatMulNBitsQkvFusion: created fused node '" << fused_node.Name()
                          << "' from norm='" << norm_name << "' q='" << q_name
                          << "' k='" << k_name << "' v='" << v_name << "'";

    for (const auto& input_edge : norm_input_edges) {
      int fused_input_index = input_edge.dst_arg_index;
      if (!is_skip_sln && input_edge.dst_arg_index == 1) {
        fused_input_index = 2;
      }

      graph.AddEdge(input_edge.src_node, fused_node.Index(), input_edge.src_arg_index, fused_input_index);
    }

    // Q/K/V weight + scale tensors are usually initializers, but if any of them is produced
    // by an upstream node we must rewire that producer edge to the fused input slot.
    auto add_input_edge_if_present = [&](const std::vector<graph_utils::GraphEdge>& edges,
                                         int source_input_index,
                                         int fused_input_index) {
      for (const auto& input_edge : edges) {
        if (input_edge.dst_arg_index == source_input_index) {
          graph.AddEdge(input_edge.src_node, fused_node.Index(), input_edge.src_arg_index, fused_input_index);
        }
      }
    };

    add_input_edge_if_present(q_input_edges, 1, 3);   // q_weight
    add_input_edge_if_present(q_input_edges, 2, 4);   // q_scales
    add_input_edge_if_present(k_input_edges, 1, 6);   // k_weight
    add_input_edge_if_present(k_input_edges, 2, 7);   // k_scales
    add_input_edge_if_present(v_input_edges, 1, 9);   // v_weight
    add_input_edge_if_present(v_input_edges, 2, 10);  // v_scales
    if (is_qlora) {
      const std::array<const std::vector<graph_utils::GraphEdge>*, 3> input_edges{
          &q_input_edges, &k_input_edges, &v_input_edges};
      for (int projection = 0; projection < 3; ++projection) {
        for (int input = 3; input < 7; ++input) {
          add_input_edge_if_present(*input_edges[projection], input, 12 + projection * 4 + input - 3);
        }
      }
    }

    for (const auto& output_edge : q_output_edges) {
      graph.AddEdge(fused_node.Index(), output_edge.dst_node, 0, output_edge.dst_arg_index);
    }
    for (const auto& output_edge : k_output_edges) {
      graph.AddEdge(fused_node.Index(), output_edge.dst_node, 1, output_edge.dst_arg_index);
    }
    for (const auto& output_edge : v_output_edges) {
      graph.AddEdge(fused_node.Index(), output_edge.dst_node, 2, output_edge.dst_arg_index);
    }
    if (has_residual_output) {
      for (const auto& output_edge : norm_output_edges) {
        if (output_edge.src_arg_index == 3) {
          graph.AddEdge(fused_node.Index(), output_edge.dst_node, 3, output_edge.dst_arg_index);
        }
      }
    }

    modified = true;
  }

  return Status::OK();
}

}  // namespace onnxruntime
