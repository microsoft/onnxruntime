// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "core/optimizer/squeeze_excitation_fusion.h"

#include <algorithm>
#include <array>

#include "core/graph/graph_utils.h"
#include "core/optimizer/utils.h"

namespace onnxruntime {
namespace {
Node* OnlyConsumer(Graph& graph, const Node& node) {
  return node.GetOutputEdgesCount() == 1 && !graph.NodeProducesGraphOutput(node)
             ? graph.GetNode(node.OutputNodesBegin()->Index())
             : nullptr;
}

bool SameStaticShape(const NodeArg& a, const NodeArg& b) {
  const auto* x = a.Shape();
  const auto* y = b.Shape();
  if (!x || !y || x->dim_size() != 4 || y->dim_size() != 4 || a.Type() != b.Type()) return false;
  for (int i = 0; i < 4; ++i) {
    if (!x->dim(i).has_dim_value() || !y->dim(i).has_dim_value() ||
        x->dim(i).dim_value() <= 0 || x->dim(i).dim_value() != y->dim(i).dim_value()) return false;
  }
  return true;
}

bool AttributeValuesEqual(const Node& node, const char* name, size_t count, int64_t value) {
  const auto found = node.GetAttributes().find(name);
  if (found == node.GetAttributes().end()) return true;
  const auto& values = found->second.ints();
  return static_cast<size_t>(values.size()) == count &&
         std::all_of(values.begin(), values.end(), [value](int64_t n) { return n == value; });
}

bool IsProjection(const Node& node, const NodeArg& x, const char* activation) {
  if (node.OpType() != "Conv" || node.Domain() != kMSInternalNHWCDomain ||
      node.GetExecutionProviderType() != kWebGpuExecutionProvider || node.InputDefs().size() != 3 ||
      node.InputDefs()[0] != &x || !node.InputDefs()[2]->Exists()) return false;
  const auto& attrs = node.GetAttributes();
  const auto group = attrs.find("group");
  const auto act = attrs.find("activation");
  return (group == attrs.end() || group->second.i() == 1) && act != attrs.end() && act->second.s() == activation &&
         AttributeValuesEqual(node, "strides", 2, 1) && AttributeValuesEqual(node, "dilations", 2, 1) &&
         AttributeValuesEqual(node, "pads", 4, 0);
}

bool ValidWeights(const Graph& graph, const Node& first, const Node& second, const NodeArg& x) {
  const auto* w1 = graph_utils::GetConstantInitializer(graph, first.InputDefs()[1]->Name());
  const auto* b1 = graph_utils::GetConstantInitializer(graph, first.InputDefs()[2]->Name());
  const auto* w2 = graph_utils::GetConstantInitializer(graph, second.InputDefs()[1]->Name());
  const auto* b2 = graph_utils::GetConstantInitializer(graph, second.InputDefs()[2]->Name());
  const auto* shape = x.Shape();
  if (!w1 || !b1 || !w2 || !b2 || !shape || shape->dim_size() != 4 || !shape->dim(3).has_dim_value() ||
      w1->dims_size() != 4 || w2->dims_size() != 4 || b1->dims_size() != 1 || b2->dims_size() != 1) return false;
  const int64_t c = shape->dim(3).dim_value();
  const int64_t hidden = w1->dims(0);
  const auto type = w1->data_type();
  if (type != ONNX_NAMESPACE::TensorProto_DataType_FLOAT && type != ONNX_NAMESPACE::TensorProto_DataType_FLOAT16) return false;
  return c > 0 && c <= 128 && c % 4 == 0 && hidden > 0 && hidden <= 128 &&
         w1->dims(1) == c && w1->dims(2) == 1 && w1->dims(3) == 1 && b1->dims(0) == hidden &&
         w2->dims(0) == c && w2->dims(1) == hidden && w2->dims(2) == 1 && w2->dims(3) == 1 && b2->dims(0) == c &&
         b1->data_type() == type && w2->data_type() == type && b2->data_type() == type;
}

bool ValidOutputProjection(const Graph& graph, const Node& node, const NodeArg& x) {
  if (node.OpType() != "Conv" || node.Domain() != kMSInternalNHWCDomain ||
      node.GetExecutionProviderType() != kWebGpuExecutionProvider || node.InputDefs().size() != 3 ||
      node.InputDefs()[0] != &x || !node.InputDefs()[2]->Exists()) return false;
  const auto& attrs = node.GetAttributes();
  const auto group = attrs.find("group");
  const auto act = attrs.find("activation");
  const auto auto_pad = attrs.find("auto_pad");
  if ((group != attrs.end() && group->second.i() != 1) ||
      (act != attrs.end() && act->second.s() != "Relu") ||
      (auto_pad != attrs.end() && auto_pad->second.s() != "NOTSET" && auto_pad->second.s() != "VALID") ||
      !AttributeValuesEqual(node, "strides", 2, 1) || !AttributeValuesEqual(node, "dilations", 2, 1) ||
      !AttributeValuesEqual(node, "pads", 4, 0)) return false;
  const auto* w = graph_utils::GetConstantInitializer(graph, node.InputDefs()[1]->Name());
  const auto* b = graph_utils::GetConstantInitializer(graph, node.InputDefs()[2]->Name());
  const auto* shape = x.Shape();
  if (!w || !b || !shape || shape->dim_size() != 4 || !shape->dim(3).has_dim_value() ||
      w->dims_size() != 4 || b->dims_size() != 1) return false;
  return w->dims(0) > 0 && w->dims(0) <= 128 && w->dims(0) % 4 == 0 &&
         w->dims(1) == shape->dim(3).dim_value() && w->dims(2) == 1 && w->dims(3) == 1 &&
         b->dims(0) == w->dims(0) && w->data_type() == b->data_type() &&
         node.InputDefs()[1]->Type() == x.Type() && node.InputDefs()[2]->Type() == x.Type();
}
}  // namespace

Status SqueezeExcitationFusion::ApplyImpl(Graph& graph, bool& modified, int graph_level,
                                          const logging::Logger& logger) const {
  GraphViewer viewer(graph);
  for (auto index : viewer.GetNodesInTopologicalOrder()) {
    auto* pool = graph.GetNode(index);
    if (!pool) continue;
    ORT_RETURN_IF_ERROR(Recurse(*pool, modified, graph_level, logger));
    if (pool->OpType() != "GlobalAveragePool" || pool->Domain() != kMSInternalNHWCDomain ||
        pool->GetExecutionProviderType() != kWebGpuExecutionProvider) continue;
    auto* first = OnlyConsumer(graph, *pool);
    auto* second = first ? OnlyConsumer(graph, *first) : nullptr;
    auto* mul = second ? OnlyConsumer(graph, *second) : nullptr;
    if (!first || !second || !mul || !IsProjection(*first, *pool->OutputDefs()[0], "Relu") ||
        !IsProjection(*second, *first->OutputDefs()[0], "Sigmoid") ||
        !graph_utils::IsSupportedOptypeVersionAndDomain(*mul, "Mul", {7, 13, 14}) ||
        mul->GetExecutionProviderType() != kWebGpuExecutionProvider || mul->InputDefs().size() != 2) continue;
    auto* x = pool->MutableInputDefs()[0];
    NodeArg* s = nullptr;
    if (mul->InputDefs()[0] == second->OutputDefs()[0]) s = mul->MutableInputDefs()[1];
    if (mul->InputDefs()[1] == second->OutputDefs()[0]) s = mul->MutableInputDefs()[0];
    static constexpr std::array supported_types{"tensor(float)", "tensor(float16)"};
    if (!s || !SameStaticShape(*x, *s) || !SameStaticShape(*x, *mul->OutputDefs()[0]) ||
        !optimizer_utils::IsSupportedDataType(*pool, supported_types) || !ValidWeights(graph, *first, *second, *x)) continue;

    Node* add = nullptr;
    NodeArg* pool_residual = nullptr;
    const auto* producer = graph_utils::GetInputNode(*pool, 0);
    if (producer && producer->GetExecutionProviderType() == kWebGpuExecutionProvider &&
        graph_utils::IsSupportedOptypeVersionAndDomain(*producer, "Add", {7, 13, 14}) &&
        producer->InputDefs().size() == 2 && producer->GetOutputEdgesCount() == 1 &&
        !graph.NodeProducesGraphOutput(*producer) &&
        SameStaticShape(*x, *producer->InputDefs()[0]) && SameStaticShape(*x, *producer->InputDefs()[1])) {
      add = graph.GetNode(producer->Index());
      const size_t selected = add->InputDefs()[1] == s ? 1 : 0;
      x = add->MutableInputDefs()[selected];
      pool_residual = add->MutableInputDefs()[1 - selected];
    }
    std::vector<NodeArg*> inputs{x, first->MutableInputDefs()[1], first->MutableInputDefs()[2],
                                 second->MutableInputDefs()[1], second->MutableInputDefs()[2], s};
    Node* output_add = nullptr;
    Node* projection = nullptr;
    const auto* shape = x->Shape();
    if (fuse_projection_ && shape && shape->dim(1).has_dim_value() && shape->dim(2).has_dim_value() &&
        shape->dim(1).dim_value() * shape->dim(2).dim_value() >= 4096) {
      auto* candidate_add = OnlyConsumer(graph, *mul);
      auto* candidate_conv = candidate_add ? OnlyConsumer(graph, *candidate_add) : nullptr;
      if (candidate_add && candidate_conv &&
          graph_utils::IsSupportedOptypeVersionAndDomain(*candidate_add, "Add", {7, 13, 14}) &&
          candidate_add->GetExecutionProviderType() == kWebGpuExecutionProvider &&
          candidate_add->InputDefs().size() == 2 &&
          SameStaticShape(*s, *candidate_add->InputDefs()[0]) &&
          SameStaticShape(*s, *candidate_add->InputDefs()[1]) &&
          ValidOutputProjection(graph, *candidate_conv, *candidate_add->OutputDefs()[0])) {
        output_add = candidate_add;
        projection = candidate_conv;
        inputs.resize(10, &graph.GetOrCreateNodeArg("", nullptr));
        inputs[6] = projection->MutableInputDefs()[1];
        inputs[7] = projection->MutableInputDefs()[2];
        inputs[9] = output_add->MutableInputDefs()[output_add->InputDefs()[0] == mul->OutputDefs()[0] ? 1 : 0];
      }
    }
    if (pool_residual) {
      inputs.resize(11, &graph.GetOrCreateNodeArg("", nullptr));
      inputs[10] = pool_residual;
    }
    InlinedVector<std::reference_wrapper<Node>> nodes;
    if (add) nodes.emplace_back(*add);
    nodes.emplace_back(*pool);
    nodes.emplace_back(*first);
    nodes.emplace_back(*second);
    nodes.emplace_back(*mul);
    if (projection) {
      nodes.emplace_back(*output_add);
      nodes.emplace_back(*projection);
    }
    struct InputEdge {
      NodeIndex producer;
      int output_index;
      std::string name;
    };
    InlinedVector<InputEdge> edges;
    for (const Node& n : nodes) {
      for (auto e = n.InputEdgesBegin(); e != n.InputEdgesEnd(); ++e) {
        edges.push_back({e->GetNode().Index(), e->GetSrcArgIndex(), n.InputDefs()[e->GetDstArgIndex()]->Name()});
      }
    }
    Node& fused = graph.AddNode(graph.GenerateNodeName("SqueezeExcitationFusion"), "SqueezeExcitation",
                                "fused NHWC squeeze excitation", inputs,
                                projection ? projection->MutableOutputDefs() : mul->MutableOutputDefs(), nullptr, kMSDomain);
    if (projection) {
      for (const auto* name : {"activation", "activation_params"}) {
        const auto it = projection->GetAttributes().find(name);
        if (it != projection->GetAttributes().end()) fused.AddAttributeProto(it->second);
      }
    }
    fused.SetExecutionProviderType(kWebGpuExecutionProvider);
    graph_utils::FinalizeNodeFusion(graph, nodes, fused);
    InlinedHashSet<int> connected;
    for (auto e = fused.InputEdgesBegin(); e != fused.InputEdgesEnd(); ++e) connected.insert(e->GetDstArgIndex());
    for (size_t i = 0; i < inputs.size(); ++i) {
      if (!inputs[i]->Exists() || connected.count(static_cast<int>(i))) continue;
      for (const auto& edge : edges) {
        if (edge.name == inputs[i]->Name() && graph.GetNode(edge.producer)) {
          graph.AddEdge(edge.producer, fused.Index(), edge.output_index, static_cast<int>(i));
          break;
        }
      }
    }
    modified = true;
  }
  return Status::OK();
}
}  // namespace onnxruntime
