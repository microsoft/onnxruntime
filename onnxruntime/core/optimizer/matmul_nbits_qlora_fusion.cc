// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "core/optimizer/matmul_nbits_qlora_fusion.h"

#include "core/graph/graph_utils.h"
#include "core/graph/node_attr_utils.h"
#include "core/optimizer/matmul_nbits_fusion_utils.h"
#include "core/optimizer/utils.h"

namespace onnxruntime {
namespace {

const Node* Producer(const Graph& graph, const Node& node, int input) {
  const auto* edge = graph_utils::GetInputEdge(node, input);
  return edge ? graph.GetNode(edge->GetNode().Index()) : nullptr;
}

bool Private(const Graph& graph, const Node& node) {
  return !graph.NodeProducesGraphOutput(node) && optimizer_utils::CheckOutputEdges(graph, node, 1);
}

bool Shape(const NodeArg& arg, std::initializer_list<int64_t> expected, int empty_axis = -1) {
  const auto* shape = arg.Shape();
  if (!shape || shape->dim_size() != static_cast<int>(expected.size())) return false;
  int index = 0;
  for (auto value : expected) {
    const auto& dim = shape->dim(index);
    if (index++ == empty_axis && (!dim.has_dim_value() || dim.dim_value() == 0)) continue;
    if (!dim.has_dim_value() || dim.dim_value() != value) return false;
  }
  return true;
}

bool AdapterShape(const Graph& graph, const NodeArg& arg, std::initializer_list<int64_t> expected, int empty_axis) {
  // K/N attributes establish the logical rank even when an overridable default
  // is empty. Only the axis used by the QLoRA empty-adapter convention may vary.
  if (!Shape(arg, expected, empty_axis)) return false;
  const ONNX_NAMESPACE::TensorProto* init = nullptr;
  if (graph.GetInitializedTensor(arg.Name(), init)) {
    if (init->dims_size() != static_cast<int>(expected.size())) return false;
    int index = 0;
    for (auto value : expected) {
      const auto dim = init->dims(index);
      if (dim != value && !(index == empty_axis && dim == 0)) return false;
      ++index;
    }
  }
  return true;
}

bool Projection(const Node* node, int64_t bits) {
  using namespace matmul_nbits_fusion_utils;
  return node && graph_utils::IsSupportedOptypeVersionAndDomain(*node, "MatMulNBits", {1}, kMSDomain) &&
         node->GetExecutionProviderType() == kWebGpuExecutionProvider && GetIntAttr(*node, "bits", 4) == bits &&
         GetIntAttr(*node, "block_size", -1, true) == 32 && GetIntAttr(*node, "weight_prepacked", 0) == 0 &&
         !HasInput(*node, 3) && !HasInput(*node, 4) && !HasInput(*node, 5) &&
         (bits != 8 || GetIntAttr(*node, "accuracy_level", 0) == 0);
}

bool WebGpuMatMul(const Node* node) {
  return node && graph_utils::IsSupportedOptypeVersionAndDomain(*node, "MatMul", {1, 9, 13}) &&
         node->GetExecutionProviderType() == kWebGpuExecutionProvider && node->InputDefs().size() == 2;
}

struct RawInt8WeightSource {
  const Node* dq = nullptr;
  const Node* cast = nullptr;
  NodeArg* weight = nullptr;
  NodeArg* scale = nullptr;
  int32_t scale_elem_type = ONNX_NAMESPACE::TensorProto::UNDEFINED;
};

// Matches [DequantizeLinear(int8, axis=0, block_size=32) -> (optional Cast to float_type)]
// feeding input 1 of a WebGPU MatMul adapter projection.
bool MatchRawInt8WeightSource(const Graph& graph, const Node& matmul, int32_t float_type,
                              RawInt8WeightSource& out) {
  using namespace matmul_nbits_fusion_utils;
  const Node* src = Producer(graph, matmul, 1);
  if (!src || src->GetExecutionProviderType() != kWebGpuExecutionProvider || !Private(graph, *src)) {
    return false;
  }
  const Node* cast = nullptr;
  const Node* dq = src;
  if (graph_utils::IsSupportedOptypeVersionAndDomain(*src, "Cast", {6, 9, 13, 19, 21, 23, 24, 25})) {
    if (GetIntAttr(*src, "to", -1) != float_type) {
      return false;
    }
    cast = src;
    dq = Producer(graph, *cast, 0);
    if (!dq || dq->GetExecutionProviderType() != kWebGpuExecutionProvider || !Private(graph, *dq)) {
      return false;
    }
  }
  if (!graph_utils::IsSupportedOptypeVersionAndDomain(*dq, "DequantizeLinear", {21, 23, 24, 25})) {
    return false;
  }
  if (dq->InputDefs().size() < 2 || HasInput(*dq, 2)) {
    return false;
  }
  const int64_t axis = GetIntAttr(*dq, "axis", 1);
  if ((axis != 0 && axis != -2) || GetIntAttr(*dq, "block_size", 0) != 32) {
    return false;
  }
  const auto* weight = dq->InputDefs()[0];
  const auto* scale = dq->InputDefs()[1];
  if (!weight || !scale) {
    return false;
  }
  const auto* weight_type = weight->TypeAsProto();
  const auto* scale_type = scale->TypeAsProto();
  if (!weight_type || !weight_type->has_tensor_type() ||
      weight_type->tensor_type().elem_type() != ONNX_NAMESPACE::TensorProto::INT8 ||
      !scale_type || !scale_type->has_tensor_type()) {
    return false;
  }
  const int32_t scale_elem = scale_type->tensor_type().elem_type();
  if (scale_elem != ONNX_NAMESPACE::TensorProto::FLOAT && scale_elem != ONNX_NAMESPACE::TensorProto::FLOAT16) {
    return false;
  }
  if (!cast && scale_elem != float_type) {
    return false;
  }
  // Raw INT8 kernels dequantize in FP32 and cast to the activation dtype, which matches
  // DequantizeLinear(FP32)->Cast(FP16) and same-dtype DequantizeLinear, but would drop
  // the intermediate FP16 rounding of DequantizeLinear(FP16)->Cast(FP32).
  if (cast && scale_elem == ONNX_NAMESPACE::TensorProto::FLOAT16 &&
      float_type == ONNX_NAMESPACE::TensorProto::FLOAT) {
    return false;
  }
  out.dq = dq;
  out.cast = cast;
  out.weight = const_cast<NodeArg*>(weight);
  out.scale = const_cast<NodeArg*>(scale);
  out.scale_elem_type = scale_elem;
  return true;
}

bool RawInt8AdapterShape(const Graph& graph, const NodeArg& arg, int fixed_axis, int64_t expected_fixed,
                         int64_t& dynamic_dim) {
  dynamic_dim = -1;
  const auto* shape = arg.Shape();
  if (!shape || shape->dim_size() != 2) {
    return false;
  }
  const auto& fixed_dim = shape->dim(fixed_axis);
  if (!fixed_dim.has_dim_value() || fixed_dim.dim_value() != expected_fixed) {
    return false;
  }
  const auto& dyn = shape->dim(1 - fixed_axis);
  if (dyn.has_dim_value()) {
    if (dyn.dim_value() < 0) return false;
    dynamic_dim = dyn.dim_value();
  }
  const ONNX_NAMESPACE::TensorProto* init = nullptr;
  if (graph.GetInitializedTensor(arg.Name(), init)) {
    if (init->dims_size() != 2 || init->dims(fixed_axis) != expected_fixed || init->dims(1 - fixed_axis) < 0) {
      return false;
    }
  }
  return true;
}

}  // namespace

Status MatMulNBitsQLoRAFusion::ApplyImpl(Graph& graph, bool& modified, int graph_level,
                                         const logging::Logger& logger) const {
  using namespace matmul_nbits_fusion_utils;
  GraphViewer viewer(graph);
  for (auto index : viewer.GetNodesInTopologicalOrder()) {
    auto* add = graph.GetNode(index);
    if (!add) continue;
    ORT_RETURN_IF_ERROR(Recurse(*add, modified, graph_level, logger));
    if (!graph_utils::IsSupportedOptypeVersionAndDomain(*add, "Add", {7, 13, 14}) ||
        add->GetExecutionProviderType() != kWebGpuExecutionProvider)
      continue;
    auto* base = Producer(graph, *add, 0);
    auto* up = Producer(graph, *add, 1);
    if (!Projection(base, 4)) std::swap(base, up);
    if (!Projection(base, 4) || !up || !Private(graph, *base) || !Private(graph, *up)) continue;

    const int64_t k = GetIntAttr(*base, "K", -1, true);
    const int64_t n = GetIntAttr(*base, "N", -1, true);
    if (k <= 0 || k % 32 != 0 || n <= 0) continue;

    const auto* x_arg = base->InputDefs()[0];
    const auto* x_type = x_arg->TypeAsProto();
    if (!x_type || !x_type->has_tensor_type()) continue;
    const auto float_type = x_type->tensor_type().elem_type();
    if (float_type != ONNX_NAMESPACE::TensorProto::FLOAT16 && float_type != ONNX_NAMESPACE::TensorProto::FLOAT)
      continue;
    const auto* w_type = base->InputDefs()[1]->TypeAsProto();
    const auto* s_type = base->InputDefs()[2]->TypeAsProto();
    if (!w_type || !w_type->has_tensor_type() ||
        w_type->tensor_type().elem_type() != ONNX_NAMESPACE::TensorProto::UINT8 ||
        !s_type || !s_type->has_tensor_type() || s_type->tensor_type().elem_type() != float_type) {
      continue;
    }
    if (!x_arg->Shape() || x_arg->Shape()->dim_size() < 2 || !Shape(*base->InputDefs()[1], {n, k / 32, 16})) {
      continue;
    }
    const auto* s = base->InputDefs()[2]->Shape();
    const bool flat_scales = s && s->dim_size() == 1 && s->dim(0).has_dim_value() &&
                             s->dim(0).dim_value() / n == k / 32 && s->dim(0).dim_value() % n == 0;
    if (!flat_scales && !Shape(*base->InputDefs()[2], {n, k / 32})) continue;

    InlinedVector<NodeArg*> inputs;
    std::array<const Node*, 7> sources{};
    std::array<int, 7> slots{};
    InlinedVector<const Node*> to_remove;

    if (Projection(up, 8)) {
      auto* down = Producer(graph, *up, 0);
      if (!Projection(down, 8) || down->InputDefs()[0] != x_arg || !Private(graph, *down)) continue;
      if (GetIntAttr(*down, "K", -1, true) != k || GetIntAttr(*down, "N", -1, true) != 32 ||
          GetIntAttr(*up, "K", -1, true) != 32 || GetIntAttr(*up, "N", -1, true) != n)
        continue;
      inputs = {
          const_cast<NodeArg*>(base->InputDefs()[0]), const_cast<NodeArg*>(base->InputDefs()[1]),
          const_cast<NodeArg*>(base->InputDefs()[2]), const_cast<NodeArg*>(down->InputDefs()[1]),
          const_cast<NodeArg*>(down->InputDefs()[2]), const_cast<NodeArg*>(up->InputDefs()[1]),
          const_cast<NodeArg*>(up->InputDefs()[2])};
      bool types_ok = true;
      for (size_t i = 3; i < inputs.size(); ++i) {
        const auto* type = inputs[i]->TypeAsProto();
        const auto expected = (i == 3 || i == 5) ? ONNX_NAMESPACE::TensorProto::UINT8 : float_type;
        types_ok &= type && type->has_tensor_type() && type->tensor_type().elem_type() == expected;
      }
      if (!types_ok || !AdapterShape(graph, *inputs[3], {32, k / 32, 32}, 0) ||
          !AdapterShape(graph, *inputs[4], {32, k / 32}, 0) ||
          !AdapterShape(graph, *inputs[5], {n, 1, 32}, 1) || !AdapterShape(graph, *inputs[6], {n, 1}, 1))
        continue;
      sources = {base, base, base, down, down, up, up};
      slots = {0, 1, 2, 1, 2, 1, 2};
      to_remove = {base, down, up, add};
    } else if (WebGpuMatMul(up)) {
      auto* down = Producer(graph, *up, 0);
      if (!WebGpuMatMul(down) || down->InputDefs()[0] != x_arg || !Private(graph, *down)) continue;
      RawInt8WeightSource src_a;
      RawInt8WeightSource src_b;
      if (!MatchRawInt8WeightSource(graph, *down, float_type, src_a) ||
          !MatchRawInt8WeightSource(graph, *up, float_type, src_b) ||
          src_a.scale_elem_type != src_b.scale_elem_type) {
        continue;
      }
      int64_t rank_a = -1, rank_a_scales = -1, rank_b = -1, rank_b_blocks = -1;
      if (!RawInt8AdapterShape(graph, *src_a.weight, 0, k, rank_a) ||
          !RawInt8AdapterShape(graph, *src_a.scale, 0, k / 32, rank_a_scales) ||
          !RawInt8AdapterShape(graph, *src_b.weight, 1, n, rank_b) ||
          !RawInt8AdapterShape(graph, *src_b.scale, 1, n, rank_b_blocks)) {
        continue;
      }
      if ((rank_a > 0 && rank_a_scales >= 0 && rank_a != rank_a_scales) ||
          (rank_a > 0 && rank_b > 0 && rank_a != rank_b) ||
          (rank_b > 0 && rank_b_blocks >= 0 && rank_b_blocks != (rank_b + 31) / 32)) {
        continue;
      }
      inputs = {
          const_cast<NodeArg*>(base->InputDefs()[0]), const_cast<NodeArg*>(base->InputDefs()[1]),
          const_cast<NodeArg*>(base->InputDefs()[2]), src_a.weight, src_a.scale, src_b.weight, src_b.scale};
      sources = {base, base, base, src_a.dq, src_a.dq, src_b.dq, src_b.dq};
      slots = {0, 1, 2, 0, 1, 0, 1};
      to_remove = {base, down, up, add, src_a.dq, src_b.dq};
      if (src_a.cast) to_remove.push_back(src_a.cast);
      if (src_b.cast) to_remove.push_back(src_b.cast);
    } else {
      continue;
    }

    auto attrs = base->GetAttributes();
    attrs.erase("weight_prepacked");
    utils::SetNodeAttribute(utils::MakeAttribute("lora_bits", int64_t{8}), attrs);
    utils::SetNodeAttribute(utils::MakeAttribute("lora_block_size", int64_t{32}), attrs);
    auto& fused = graph.AddNode(graph.GenerateNodeName("MatMulNBitsQLoRA"), "MatMulNBitsQLoRA",
                                "fused unmerged INT8 LoRA projection", inputs, add->MutableOutputDefs(), &attrs,
                                kMSDomain);
    fused.SetExecutionProviderType(kWebGpuExecutionProvider);
    for (int i = 0; i < 7; ++i) {
      if (const auto* edge = graph_utils::GetInputEdge(*sources[i], slots[i])) {
        graph.AddEdge(edge->GetNode().Index(), fused.Index(), edge->GetSrcArgIndex(), i);
      }
    }
    const auto outputs = graph_utils::GraphEdge::GetNodeOutputEdges(*add);
    InlinedVector<NodeIndex> removed;
    removed.reserve(to_remove.size());
    for (const Node* node : to_remove) {
      removed.push_back(node->Index());
      graph_utils::RemoveNodeOutputEdges(graph, *graph.GetNode(node->Index()));
    }
    for (auto node : removed) graph.RemoveNode(node);
    for (const auto& edge : outputs) graph.AddEdge(fused.Index(), edge.dst_node, 0, edge.dst_arg_index);
    // Preserve initializer shapes and data. Replacing full-size zero weights with
    // empty adapters would bypass arithmetic, including NaN/Inf propagation.
    modified = true;
    LOGS(logger, VERBOSE) << "MatMulNBitsQLoRAFusion: " << fused.Name();
  }
  return Status::OK();
}

}  // namespace onnxruntime
