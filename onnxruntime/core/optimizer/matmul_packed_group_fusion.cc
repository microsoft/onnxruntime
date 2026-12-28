// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "core/optimizer/matmul_packed_group_fusion.h"

#include <cstdlib>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "core/graph/graph_utils.h"
#include "core/graph/node_attr_utils.h"
#include "core/optimizer/utils.h"
#include "core/platform/env_var_utils.h"

namespace onnxruntime {

namespace {

constexpr int kMaxGroupMembers = 8;
constexpr int64_t kMaxTrellisK = 524288;
constexpr int64_t kMaxTrellisN = 2097152;
constexpr int64_t kMaxGroupCounterBlocks = 65536 / static_cast<int64_t>(sizeof(int));

bool IsGroupFusionEnabled() {
  return ParseEnvironmentVariableWithDefault<int>("ORT_MATMUL_PACKED_TRELLIS_GROUP_FUSION", 1) != 0;
}

bool IsCptcPackedType(int64_t pt) {
  return pt >= 131 && pt <= 140;
}

bool IsTrellisPackedType(int64_t pt) {
  return (pt >= 111 && pt <= 118) || pt == 122 || pt == 123 || IsCptcPackedType(pt);
}

bool HasArg(const Node& node, size_t idx) {
  return idx < node.InputDefs().size() && node.InputDefs()[idx] != nullptr && node.InputDefs()[idx]->Exists();
}

bool GetIntAttrOrDefault(const Node& node, const std::string& name, int64_t default_val, int64_t& out,
                         bool required = false) {
  const auto* attr = graph_utils::GetNodeAttribute(node, name);
  if (attr == nullptr) {
    if (required) return false;
    out = default_val;
    return true;
  }
  if (attr->type() != ONNX_NAMESPACE::AttributeProto_AttributeType_INT) return false;
  out = attr->i();
  return true;
}

struct CandidateMember {
  Node* node{nullptr};
  int64_t k{0};
  int64_t n{0};
  int64_t packed_type{0};
  int64_t had_flags{0};
  int64_t input_mask{0};
  int64_t activation_type{0};
};

bool ParseSupportedTrellisHadFlags(const Node& node, int64_t n, int64_t& had_flags) {
  const auto* attr = graph_utils::GetNodeAttribute(node, "trellis_desc");
  if (attr == nullptr || attr->ints_size() == 0) {
    had_flags = 0;
    return true;
  }
  if (attr->type() != ONNX_NAMESPACE::AttributeProto_AttributeType_INTS || attr->ints_size() != 7) {
    return false;
  }
  const int64_t rows_kind = attr->ints(0);
  const int64_t rows_block = attr->ints(1);
  const int64_t rows_shards = attr->ints(2);
  const int64_t cols_kind = attr->ints(3);
  const int64_t cols_block = attr->ints(4);
  const int64_t cols_shards = attr->ints(5);
  const int64_t nparts = attr->ints(6);
  if (nparts != 0) return false;

  const bool rows_ok = (rows_kind == 0) || (rows_kind == 1 && rows_block == 128 && rows_shards == 1 && (n % 128) == 0);
  const bool cols_ok = (cols_kind == 0) || (cols_kind == 1 && cols_block == 128 && cols_shards == 1);
  if (!rows_ok || !cols_ok) return false;

  had_flags = ((cols_kind == 1) ? int64_t{1} : int64_t{0}) | ((rows_kind == 1) ? int64_t{2} : int64_t{0});
  return true;
}

bool TryMatchEligibleMember(Graph& graph, Node& node, CandidateMember& out) {
  if (!graph_utils::IsSupportedOptypeVersionAndDomain(node, "MatMulPacked", {1}, kMSDomain)) return false;
  if (node.GetExecutionProviderType() != kCudaExecutionProvider) return false;
  if (!HasArg(node, 0) || !HasArg(node, 1) || node.InputDefs().size() > 6) return false;
  if (node.OutputDefs().size() != 1 || node.OutputDefs()[0] == nullptr || !node.OutputDefs()[0]->Exists()) {
    return false;
  }

  // Reject optional global_scale (2) and input_hadamard_signs (5).
  if (HasArg(node, 2) || HasArg(node, 5)) return false;

  const NodeArg* a_arg = node.InputDefs()[0];
  if (a_arg->TypeAsProto() == nullptr || !a_arg->TypeAsProto()->has_tensor_type()) return false;
  const int32_t elem_type = a_arg->TypeAsProto()->tensor_type().elem_type();
  if (elem_type != ONNX_NAMESPACE::TensorProto_DataType_FLOAT16 &&
      elem_type != ONNX_NAMESPACE::TensorProto_DataType_BFLOAT16) {
    return false;
  }

  int64_t k = 0, n = 0, packed_type = 0, output_dtype = 0;
  if (!GetIntAttrOrDefault(node, "K", 0, k, /*required=*/true) || k <= 0 || k > kMaxTrellisK || (k % 128) != 0) {
    return false;
  }
  if (!GetIntAttrOrDefault(node, "N", 0, n, /*required=*/true) || n <= 0 || n > kMaxTrellisN || (n % 16) != 0) {
    return false;
  }
  if (!GetIntAttrOrDefault(node, "packed_type", 0, packed_type, /*required=*/true) ||
      !IsTrellisPackedType(packed_type)) {
    return false;
  }
  if (!GetIntAttrOrDefault(node, "output_dtype", 0, output_dtype) ||
      (output_dtype != 0 && output_dtype != elem_type)) {
    return false;
  }

  int64_t activation_type = 0;
  if (const auto* act_attr = graph_utils::GetNodeAttribute(node, "activation_type"); act_attr != nullptr) {
    if (act_attr->type() != ONNX_NAMESPACE::AttributeProto_AttributeType_STRING) {
      return false;
    }
    const std::string& act = act_attr->s();
    if (act.empty() || act == "none") {
      activation_type = 0;
    } else if (act == "relu2" || act == "relu_squared") {
      activation_type = 1;
    } else if (act == "silu" || act == "swish") {
      activation_type = 2;
    } else {
      return false;
    }
  }
  if (const auto* sc_attr = graph_utils::GetNodeAttribute(node, "softcap"); sc_attr != nullptr) {
    if (sc_attr->type() != ONNX_NAMESPACE::AttributeProto_AttributeType_FLOAT || sc_attr->f() != 0.0f) {
      return false;
    }
  }

  // The fused group op has no input Hadamard; leave such nodes to MatMulPacked (which rejects them for trellis types).
  int64_t input_hadamard_block_size = 0;
  if (!GetIntAttrOrDefault(node, "input_hadamard_block_size", 0, input_hadamard_block_size) ||
      input_hadamard_block_size != 0) {
    return false;
  }

  int64_t had_flags = 0;
  if (!ParseSupportedTrellisHadFlags(node, n, had_flags)) return false;

  // Require B and any present side tensors (pre, post) to be constant initializers so sibling
  // projections have no dynamic input dependencies other than A (guaranteeing topological acyclicity).
  if (!graph_utils::IsConstantInitializer(graph, node.InputDefs()[1]->Name(), /*check_outer_scope=*/true)) {
    return false;
  }
  int64_t input_mask = 0;
  for (size_t slot = 3; slot <= 4; ++slot) {
    if (HasArg(node, slot)) {
      if (!graph_utils::IsConstantInitializer(graph, node.InputDefs()[slot]->Name(), /*check_outer_scope=*/true)) {
        return false;
      }
      input_mask |= (int64_t{1} << (slot - 3));
    }
  }

  out.node = &node;
  out.k = k;
  out.n = n;
  out.packed_type = packed_type;
  out.had_flags = had_flags;
  out.input_mask = input_mask;
  out.activation_type = activation_type;
  return true;
}

bool IsLastAxisConcat(const Node& concat_node, const NodeArg* a_arg) {
  if (!graph_utils::IsSupportedOptypeVersionAndDomain(concat_node, "Concat", {4, 11, 13}, kOnnxDomain)) {
    return false;
  }
  if (concat_node.GetExecutionProviderType() != kCudaExecutionProvider) return false;
  if (concat_node.OutputDefs().size() != 1 || concat_node.OutputDefs()[0] == nullptr ||
      !concat_node.OutputDefs()[0]->Exists()) {
    return false;
  }
  int64_t axis = 0;
  if (!GetIntAttrOrDefault(concat_node, "axis", 0, axis, /*required=*/true)) return false;
  if (axis == -1) return true;
  if (a_arg->Shape() != nullptr && a_arg->Shape()->dim_size() >= 1) {
    return axis == static_cast<int64_t>(a_arg->Shape()->dim_size()) - 1;
  }
  return false;
}

void FuseChunk(Graph& graph, const NodeArg* a_arg, const std::vector<CandidateMember>& chunk,
               bool& modified, const logging::Logger& logger) {
  if (chunk.size() < 2 || chunk.size() > static_cast<size_t>(kMaxGroupMembers)) return;

  int64_t total_cbs = 0;
  std::unordered_map<const NodeArg*, size_t> out_arg_to_member;
  for (size_t i = 0; i < chunk.size(); ++i) {
    total_cbs += ((chunk[i].n / 16) + 7) / 8;
    out_arg_to_member[chunk[i].node->OutputDefs()[0]] = i;
  }
  if (total_cbs > kMaxGroupCounterBlocks) return;

  // Detect last-axis Concat consumers whose inputs are distinct single-use non-graph-output members of chunk.
  struct AbsorbedConcat {
    Node* concat_node{nullptr};
    std::vector<size_t> member_indices;
  };
  std::vector<AbsorbedConcat> concats;
  std::unordered_map<size_t, size_t> member_to_concat;

  for (size_t i = 0; i < chunk.size(); ++i) {
    Node& m_node = *chunk[i].node;
    if (member_to_concat.count(i) > 0) continue;
    if (m_node.GetOutputEdgesCount() != 1 || !graph.GetNodeOutputsInGraphOutputs(m_node).empty()) continue;

    const Node& consumer_const = m_node.OutputEdgesBegin()->GetNode();
    Node* consumer = graph.GetNode(consumer_const.Index());
    if (consumer == nullptr || !IsLastAxisConcat(*consumer, a_arg)) continue;

    const auto& c_inputs = consumer->InputDefs();
    if (c_inputs.size() < 2 || c_inputs.size() > chunk.size()) continue;

    std::vector<size_t> c_members;
    c_members.reserve(c_inputs.size());
    std::unordered_set<size_t> seen;
    int64_t concat_cols = 0;
    bool ok = true;
    for (const NodeArg* c_in : c_inputs) {
      const auto it = out_arg_to_member.find(c_in);
      if (it == out_arg_to_member.end()) {
        ok = false;
        break;
      }
      const size_t m_idx = it->second;
      Node& src_m = *chunk[m_idx].node;
      if (!seen.insert(m_idx).second || member_to_concat.count(m_idx) > 0 ||
          src_m.GetOutputEdgesCount() != 1 || !graph.GetNodeOutputsInGraphOutputs(src_m).empty()) {
        ok = false;
        break;
      }
      concat_cols += chunk[m_idx].n;
      c_members.push_back(m_idx);
    }
    if (!ok || concat_cols <= 0 || concat_cols > kMaxTrellisN) continue;

    const size_t c_id = concats.size();
    for (size_t m_idx : c_members) {
      member_to_concat[m_idx] = c_id;
    }
    concats.push_back(AbsorbedConcat{consumer, std::move(c_members)});
  }

  // Build ordered member list and output mapping so concatenated members appear in Concat input order.
  std::vector<CandidateMember> ordered;
  ordered.reserve(chunk.size());
  std::vector<int64_t> output_map;
  output_map.reserve(chunk.size());
  InlinedVector<NodeArg*> fused_outputs;
  std::vector<std::vector<graph_utils::GraphEdge>> output_edges_per_slot;
  std::unordered_set<size_t> emitted_members;
  std::unordered_set<size_t> emitted_concats;

  for (size_t i = 0; i < chunk.size(); ++i) {
    if (emitted_members.count(i) > 0) continue;
    const auto cit = member_to_concat.find(i);
    if (cit != member_to_concat.end()) {
      const size_t c_id = cit->second;
      if (!emitted_concats.insert(c_id).second) continue;
      const auto& ac = concats[c_id];
      const int64_t out_slot = static_cast<int64_t>(fused_outputs.size());
      fused_outputs.push_back(ac.concat_node->MutableOutputDefs()[0]);
      output_edges_per_slot.push_back(graph_utils::GraphEdge::GetNodeOutputEdges(*ac.concat_node));
      for (size_t m_idx : ac.member_indices) {
        emitted_members.insert(m_idx);
        ordered.push_back(chunk[m_idx]);
        output_map.push_back(out_slot);
      }
    } else {
      emitted_members.insert(i);
      const int64_t out_slot = static_cast<int64_t>(fused_outputs.size());
      fused_outputs.push_back(chunk[i].node->MutableOutputDefs()[0]);
      output_edges_per_slot.push_back(graph_utils::GraphEdge::GetNodeOutputEdges(*chunk[i].node));
      ordered.push_back(chunk[i]);
      output_map.push_back(out_slot);
    }
  }

  std::vector<int64_t> n_list, packed_types, had_flags, input_mask, activation_types;
  n_list.reserve(ordered.size());
  packed_types.reserve(ordered.size());
  had_flags.reserve(ordered.size());
  input_mask.reserve(ordered.size());
  activation_types.reserve(ordered.size());
  bool has_activation = false;

  InlinedVector<NodeArg*> fused_inputs;
  fused_inputs.push_back(const_cast<NodeArg*>(a_arg));
  for (const auto& m : ordered) {
    n_list.push_back(m.n);
    packed_types.push_back(m.packed_type);
    had_flags.push_back(m.had_flags);
    input_mask.push_back(m.input_mask);
    activation_types.push_back(m.activation_type);
    has_activation |= (m.activation_type != 0);
    fused_inputs.push_back(m.node->MutableInputDefs()[1]);
    if (m.input_mask & 1) fused_inputs.push_back(m.node->MutableInputDefs()[3]);
    if (m.input_mask & 2) fused_inputs.push_back(m.node->MutableInputDefs()[4]);
  }

  NodeAttributes attrs;
  utils::SetNodeAttribute(utils::MakeAttribute("K", ordered[0].k), attrs);
  utils::SetNodeAttribute(utils::MakeAttribute("N_list", n_list), attrs);
  utils::SetNodeAttribute(utils::MakeAttribute("packed_types", packed_types), attrs);
  utils::SetNodeAttribute(utils::MakeAttribute("had_flags", had_flags), attrs);
  utils::SetNodeAttribute(utils::MakeAttribute("input_mask", input_mask), attrs);
  utils::SetNodeAttribute(utils::MakeAttribute("output_map", output_map), attrs);
  if (has_activation) {
    utils::SetNodeAttribute(utils::MakeAttribute("activation_types", activation_types), attrs);
  }

  // Capture any producer edge for shared input A (dst_arg_index == 0) before removing nodes.
  const auto first_member_in_edges = graph_utils::GraphEdge::GetNodeInputEdges(*ordered[0].node);

  for (const auto& ac : concats) {
    graph_utils::RemoveNodeOutputEdges(graph, *ac.concat_node);
    graph.RemoveNode(ac.concat_node->Index());
  }
  for (const auto& m : ordered) {
    graph_utils::RemoveNodeOutputEdges(graph, *m.node);
    graph.RemoveNode(m.node->Index());
  }

  Node& fused_node = graph.AddNode(graph.GenerateNodeName("MatMulPackedGroup"),
                                   "MatMulPackedGroup",
                                   "Fused sibling Trellis/EXL3 MatMulPacked group",
                                   fused_inputs,
                                   fused_outputs,
                                   &attrs,
                                   kMSDomain);
  fused_node.SetExecutionProviderType(kCudaExecutionProvider);

  for (const auto& in_edge : first_member_in_edges) {
    if (in_edge.dst_arg_index == 0) {
      graph.AddEdge(in_edge.src_node, fused_node.Index(), in_edge.src_arg_index, 0);
    }
  }
  for (size_t slot = 0; slot < output_edges_per_slot.size(); ++slot) {
    for (const auto& out_edge : output_edges_per_slot[slot]) {
      graph.AddEdge(fused_node.Index(), out_edge.dst_node, static_cast<int>(slot), out_edge.dst_arg_index);
    }
  }

  LOGS(logger, VERBOSE) << "MatMulPackedTrellisGroupFusion: fused " << ordered.size()
                        << " MatMulPacked nodes and " << concats.size()
                        << " Concat nodes on A='" << a_arg->Name() << "' into '" << fused_node.Name() << "'";
  modified = true;
}

}  // namespace

Status MatMulPackedTrellisGroupFusion::ApplyImpl(Graph& graph, bool& modified, int graph_level,
                                                 const logging::Logger& logger) const {
  if (!IsGroupFusionEnabled()) return Status::OK();

  GraphViewer graph_viewer(graph);
  const auto& node_topology_list = graph_viewer.GetNodesInTopologicalOrder();

  struct GroupKey {
    const NodeArg* a_arg{nullptr};
    int64_t k{0};
    bool is_cptc{false};
    bool operator==(const GroupKey& o) const noexcept {
      return a_arg == o.a_arg && k == o.k && is_cptc == o.is_cptc;
    }
  };
  struct GroupKeyHash {
    size_t operator()(const GroupKey& g) const noexcept {
      return std::hash<const void*>{}(g.a_arg) ^
             (std::hash<int64_t>{}(g.k) * static_cast<size_t>(0x9e3779b97f4a7c15ULL)) ^
             (g.is_cptc ? static_cast<size_t>(0x517cc1b727220a95ULL) : size_t{0});
    }
  };

  std::vector<GroupKey> group_order;
  std::unordered_map<GroupKey, std::vector<CandidateMember>, GroupKeyHash> groups;

  for (auto node_index : node_topology_list) {
    Node* node_ptr = graph.GetNode(node_index);
    if (node_ptr == nullptr) continue;

    ORT_RETURN_IF_ERROR(Recurse(*node_ptr, modified, graph_level, logger));

    CandidateMember cand;
    if (!TryMatchEligibleMember(graph, *node_ptr, cand)) continue;

    const GroupKey key{node_ptr->InputDefs()[0], cand.k, IsCptcPackedType(cand.packed_type)};
    auto [it, inserted] = groups.try_emplace(key);
    if (inserted) group_order.push_back(key);
    it->second.push_back(cand);
  }

  for (const auto& key : group_order) {
    const auto& members = groups[key];
    if (members.size() < 2) continue;

    for (size_t start = 0; start < members.size(); start += static_cast<size_t>(kMaxGroupMembers)) {
      const size_t end = std::min(members.size(), start + static_cast<size_t>(kMaxGroupMembers));
      if (end - start < 2) break;
      std::vector<CandidateMember> chunk(members.begin() + static_cast<ptrdiff_t>(start),
                                         members.begin() + static_cast<ptrdiff_t>(end));
      FuseChunk(graph, key.a_arg, chunk, modified, logger);
    }
  }

  return Status::OK();
}

}  // namespace onnxruntime
