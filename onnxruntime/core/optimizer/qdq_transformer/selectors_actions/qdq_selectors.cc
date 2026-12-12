// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#if !defined(ORT_MINIMAL_BUILD) || defined(ORT_EXTENDED_MINIMAL_BUILD)

#include "core/optimizer/qdq_transformer/selectors_actions/qdq_selectors.h"

#include <cmath>

#include "core/graph/constants.h"
#include "core/graph/graph.h"
#include "core/graph/graph_utils.h"
#include "core/mlas/inc/mlas_q4.h"
#include "core/optimizer/initializer.h"
#include "core/optimizer/qdq_transformer/qdq_util.h"
#include "core/optimizer/qdq_transformer/selectors_actions/shared/utils.h"
#include "core/optimizer/utils.h"

namespace onnxruntime {
namespace QDQ {
namespace {

constexpr bool Is16BitIntType(int32_t data_type) {
  return (data_type == ONNX_NAMESPACE::TensorProto_DataType::TensorProto_DataType_INT16) ||
         (data_type == ONNX_NAMESPACE::TensorProto_DataType::TensorProto_DataType_UINT16);
}

constexpr bool Is2BitIntType(int32_t data_type) {
  return (data_type == ONNX_NAMESPACE::TensorProto_DataType::TensorProto_DataType_INT2) ||
         (data_type == ONNX_NAMESPACE::TensorProto_DataType::TensorProto_DataType_UINT2);
}

constexpr bool Is4BitIntType(int32_t data_type) {
  return (data_type == ONNX_NAMESPACE::TensorProto_DataType::TensorProto_DataType_INT4) ||
         (data_type == ONNX_NAMESPACE::TensorProto_DataType::TensorProto_DataType_UINT4);
}

constexpr bool Is8BitIntType(int32_t data_type) {
  return (data_type == ONNX_NAMESPACE::TensorProto_DataType::TensorProto_DataType_INT8) ||
         (data_type == ONNX_NAMESPACE::TensorProto_DataType::TensorProto_DataType_UINT8);
}

// Returns true if the data type is a sub-byte or byte quantized integer type
// suitable for MatMulNBits fusion (2, 4, or 8 bit).
constexpr bool IsNBitsIntType(int32_t data_type) {
  return Is2BitIntType(data_type) || Is4BitIntType(data_type) || Is8BitIntType(data_type);
}

constexpr bool IsFloatQuantType(int32_t data_type) {
  return (data_type == ONNX_NAMESPACE::TensorProto_DataType::TensorProto_DataType_FLOAT8E4M3FN) ||
         (data_type == ONNX_NAMESPACE::TensorProto_DataType::TensorProto_DataType_FLOAT8E4M3FNUZ) ||
         (data_type == ONNX_NAMESPACE::TensorProto_DataType::TensorProto_DataType_FLOAT8E5M2) ||
         (data_type == ONNX_NAMESPACE::TensorProto_DataType::TensorProto_DataType_FLOAT8E5M2FNUZ) ||
         (data_type == ONNX_NAMESPACE::TensorProto_DataType::TensorProto_DataType_FLOAT8E8M0) ||
         (data_type == ONNX_NAMESPACE::TensorProto_DataType::TensorProto_DataType_FLOAT4E2M1);
}

// The QLinear*/QGemm replacement ops only accept integer quantized types, and dropping the Q/DQ nodes feeds the
// quantized tensor to the target op directly, which most ops do not accept for float8/float4. Either rewrite would
// produce an invalid graph, so node groups with float quantized types are left unchanged.
bool HasFloatQuantType(const GraphViewer& graph_viewer, const NodeGroup& node_group) {
  const auto is_float_quant_arg = [](const NodeArg* arg) {
    const auto* type_proto = arg != nullptr ? arg->TypeAsProto() : nullptr;
    return type_proto != nullptr && type_proto->has_tensor_type() &&
           IsFloatQuantType(type_proto->tensor_type().elem_type());
  };

  for (NodeIndex dq_idx : node_group.dq_nodes) {
    const Node* dq_node = graph_viewer.GetNode(dq_idx);
    if (dq_node != nullptr && is_float_quant_arg(dq_node->InputDefs()[0])) {
      return true;
    }
  }

  for (NodeIndex q_idx : node_group.q_nodes) {
    const Node* q_node = graph_viewer.GetNode(q_idx);
    if (q_node != nullptr && is_float_quant_arg(q_node->OutputDefs()[0])) {
      return true;
    }
  }

  return false;
}

// adjust for an optional input/output that has an entry but does not exist
int NumActualValues(const Node& node, bool input) {
  const auto& defs = input ? node.InputDefs() : node.OutputDefs();
  return gsl::narrow_cast<int>(
      std::count_if(defs.cbegin(), defs.cend(), [](const NodeArg* def) { return def && def->Exists(); }));
}

std::vector<const Node*> FindQDQNodes(const GraphViewer& graph_viewer, const Node& node, bool find_dq_nodes) {
  // First get all the upstream (DQ) or downstream (Q) nodes
  std::vector<const Node*> nodes = find_dq_nodes ? graph_utils::FindParentsByType(node, QDQ::DQOpName)
                                                 : graph_utils::FindChildrenByType(node, QDQ::QOpName);

  // Remove all the nodes which are not in the graph_viewer
  nodes.erase(std::remove_if(nodes.begin(), nodes.end(),
                             [&graph_viewer](const Node* _node) {
                               return _node == nullptr || graph_viewer.GetNode(_node->Index()) == nullptr;
                             }),
              nodes.end());

  return nodes;
}

bool HasPerTensorQuantizationParams(const Node* node, bool allow_1d) {
  const auto is_supported = [allow_1d](const NodeArg& input) {
    return optimizer_utils::IsScalar(input) && (allow_1d || input.Shape()->dim_size() == 0);
  };
  const auto& inputs = node->InputDefs();
  return is_supported(*inputs[1]) &&
         (inputs.size() < 3 || !inputs[2]->Exists() || is_supported(*inputs[2]));
}

bool HasSupportedQLinearMatMulBParams(const Node* node) {
  if (HasPerTensorQuantizationParams(node, true)) {
    return true;
  }

  const auto& inputs = node->InputDefs();
  const auto* b_shape = inputs[0]->Shape();

  if (!b_shape || b_shape->dim_size() != 2 ||
      !b_shape->dim(1).has_dim_value()) {
    return false;
  }

  // Per-column quantization must use B's last dimension.
  const auto* axis_attr = graph_utils::GetNodeAttribute(*node, "axis");
  const int64_t axis = axis_attr ? axis_attr->i() : 1;
  if (axis != 1 && axis != -1) {
    return false;
  }

  const int64_t n = b_shape->dim(1).dim_value();
  const auto has_n_elements = [n](const NodeArg* arg) {
    const auto* shape = arg->Shape();
    return shape && shape->dim_size() == 1 && shape->dim(0).has_dim_value() &&
           shape->dim(0).dim_value() == n;
  };

  return has_n_elements(inputs[1]) &&
         (inputs.size() < 3 || !inputs[2]->Exists() ||
          has_n_elements(inputs[2]));
}
}  // namespace

bool NodeGroupSelector::CheckQDQNodes(const GraphViewer& graph_viewer, const Node& node,
                                      const Node* redundant_clip_node, const std::vector<const Node*>& dq_nodes,
                                      const std::vector<const Node*>& q_nodes, int num_dq_inputs,
                                      bool is_empty_q_nodes_allowed) const {
  if (num_dq_inputs == -1) {
    num_dq_inputs = NumActualValues(node, true);
  }

  // The input is a Graph Viewer, so cannot use graph_utils or optimizer_utils
  if (num_dq_inputs != gsl::narrow_cast<int>(dq_nodes.size())) {
    return false;
  }

  if (const auto qdq_validation_status =
          NodeGroup::CanCreateNodeGroup(graph_viewer, node, redundant_clip_node, dq_nodes, q_nodes);
      !qdq_validation_status.IsOK()) {
    return false;
  }

  if (q_nodes.empty()) {
    return is_empty_q_nodes_allowed;
  }

  int num_outputs = NumActualValues(node, false);  // number of outputs that exist
  return (num_outputs == gsl::narrow_cast<int>(q_nodes.size())) && q_nodes.size() == node.GetOutputEdgesCount() &&
         !graph_viewer.NodeProducesGraphOutput(node);
}

std::optional<NodeGroup> NodeGroupSelector::GetQDQSelection(const GraphViewer& graph_viewer, const Node& node) const {
  std::vector<const Node*> dq_nodes = FindQDQNodes(graph_viewer, node, true);

  // For redundant clip node, currently only support node with only one output, which is consumed by Clip/Relu->Q.
  const Node* clip_node = nullptr;
  if (node.GetOutputEdgesCount() == 1) {
    const Node& next_node = *node.OutputNodesBegin();
    if ((next_node.OpType() == "Relu" || next_node.OpType() == "Clip") && next_node.GetOutputEdgesCount() == 1 &&
        !graph_viewer.NodeProducesGraphOutput(next_node)) {
      clip_node = &next_node;
    }
  }

  std::vector<const Node*> q_nodes = FindQDQNodes(graph_viewer, (clip_node ? *clip_node : node), false);

  if (clip_node && (q_nodes.size() != 1 || !IsClipMadeRedundantByQ(graph_viewer.GetGraph(), *clip_node, *q_nodes[0]))) {
    return std::nullopt;
  }

  // When here, if clip_node is not nullptr, it is redundant.
  if (!Check(graph_viewer, node, clip_node, dq_nodes, q_nodes)) {
    return std::nullopt;
  }

  NodeGroup node_group;
  node_group.dq_nodes.reserve(dq_nodes.size());
  node_group.q_nodes.reserve(q_nodes.size());
  node_group.target_node = node.Index();
  if (clip_node) {
    node_group.redundant_clip_node = clip_node->Index();
  }
  auto get_node_idx = [&](const Node* n) { return n->Index(); };
  std::transform(dq_nodes.begin(), dq_nodes.end(), std::back_inserter(node_group.dq_nodes), get_node_idx);
  std::transform(q_nodes.begin(), q_nodes.end(), std::back_inserter(node_group.q_nodes), get_node_idx);
  return node_group;
}

std::optional<NodesToOptimizeIndices> BaseSelector::Select(const GraphViewer& graph_viewer, const Node& node) const {
  const std::string_view node_ep = node.GetExecutionProviderType();

  if (!compatible_providers_.empty() &&
      std::find(compatible_providers_.begin(), compatible_providers_.end(), node_ep) == compatible_providers_.end()) {
    return std::nullopt;
  }

  const auto qdq_group = node_group_selector_->GetQDQSelection(graph_viewer, node);
  if (!qdq_group.has_value()) {
    return std::nullopt;
  }

  if (HasFloatQuantType(graph_viewer, *qdq_group)) {
    return std::nullopt;
  }

  NodesToOptimizeIndicesBuilder builder;
  // TODO(edgchen1) update NodeGroup to use InlinedVector
  builder.input_nodes.assign(qdq_group->dq_nodes.begin(), qdq_group->dq_nodes.end());
  builder.output_nodes.assign(qdq_group->q_nodes.begin(), qdq_group->q_nodes.end());
  // builder.input_nodes = qdq_group->dq_nodes;
  // builder.output_nodes = qdq_group->q_nodes;
  builder.target_node = qdq_group->target_node;

  UpdateBuilder(builder);
  auto indices = builder.Build();

  // Append the redundant Clip/Relu after the outputs so it is removed with the group. Otherwise the target survives
  // (its consumer is outside the removal set) and collides with the same-named replacement node.
  if (qdq_group->redundant_clip_node.has_value()) {
    indices.nodes.push_back(*qdq_group->redundant_clip_node);
  }

  return indices;
}

bool DropQDQNodeGroupSelector::Check(const GraphViewer& graph_viewer, const Node& node, const Node* redundant_clip_node,
                                     const std::vector<const Node*>& dq_nodes,
                                     const std::vector<const Node*>& q_nodes) const {
  if (redundant_clip_node) {
    return false;
  }

  if (!CheckQDQNodes(graph_viewer, node, nullptr, dq_nodes, q_nodes, 1)) {
    return false;
  }

  int32_t dt_input = dq_nodes[0]->InputDefs()[0]->TypeAsProto()->tensor_type().elem_type();
  int32_t dt_output = q_nodes[0]->OutputDefs()[0]->TypeAsProto()->tensor_type().elem_type();

  if (dt_input != dt_output) {
    return false;
  }

  if (!allow_16bit_ && Is16BitIntType(dt_input)) {
    return false;
  }

  if (!allow_4bit_ && Is4BitIntType(dt_input)) {
    return false;
  }

  // Resize output depends on both the interpolation mode and the coordinate transformation mode:
  //   - "nearest" mode copies existing input values, so it can operate directly on quantized integers.
  //   - Non-nearest modes (e.g., "linear", "cubic") interpolate using float arithmetic, which is only
  //     correct in the dequantized (float) domain, so QDQ must be preserved.
  //   - "tf_crop_and_resize" writes extrapolation_value (authored in the float domain) into out-of-crop
  //     positions; dropping QDQ would store that float value raw in the quantized domain, even for nearest.
  // Only allow dropping QDQ for nearest mode without tf_crop_and_resize coordinate transformation.
  if (node.OpType() == "Resize") {
    const auto& attrs = node.GetAttributes();
    // "mode" defaults to "nearest" when absent. It is always present after Graph::Resolve() injects
    // schema defaults; the absence check is a defensive fallback for hand-built/unresolved graphs.
    const auto mode_iter = attrs.find("mode");
    if (mode_iter != attrs.end() && mode_iter->second.s() != "nearest") {
      return false;
    }
    const auto coord_mode_iter = attrs.find("coordinate_transformation_mode");
    if (coord_mode_iter != attrs.end() && coord_mode_iter->second.s() == "tf_crop_and_resize") {
      return false;
    }
  }

  const Node& dq_node = *dq_nodes.front();
  const Node& q_node = *q_nodes.front();

  auto get_const_initializer = [&graph_viewer](const std::string& initializer_name) {
    return graph_viewer.GetConstantInitializer(initializer_name, true);
  };

  if (!allow_nonpositive_scale_) {
    // IsQDQPairSupported will check that the scale is the same between q_node and dq_node.
    if (!IsQOrDQScalePositiveConstantScalar(graph_viewer.GetGraph(), q_node, get_const_initializer,
                                            graph_viewer.ModelPath())) {
      return false;
    }
  }

  return IsQDQPairSupported(graph_viewer.GetGraph(), q_node, dq_node, get_const_initializer, graph_viewer.ModelPath());
}

bool DropDQNodeGroupSelector::Check(const GraphViewer& graph_viewer, const Node& node, const Node* redundant_clip_node,
                                    const std::vector<const Node*>& dq_nodes,
                                    const std::vector<const Node*>& q_nodes) const {
  if (redundant_clip_node) {
    return false;
  }

  constexpr int num_dq_inputs = 1;
  if (num_dq_inputs != gsl::narrow_cast<int>(dq_nodes.size())) {
    return false;
  }

  if (const auto qdq_validation_status = NodeGroup::CanCreateNodeGroup(graph_viewer, node, nullptr, dq_nodes, q_nodes);
      !qdq_validation_status.IsOK()) {
    return false;
  }

  (void)q_nodes;
  const Node& dq_node = *dq_nodes.front();
  const int32_t dt_input = dq_node.InputDefs()[0]->TypeAsProto()->tensor_type().elem_type();

  // 16-bit int types must be explicitly allowed.
  if (!allow_16bit_ && Is16BitIntType(dt_input)) {
    return false;
  }

  if (!allow_4bit_ && Is4BitIntType(dt_input)) {
    return false;
  }

  auto get_const_initializer = [&graph_viewer](const std::string& initializer_name) {
    return graph_viewer.GetConstantInitializer(initializer_name, true);
  };

  return IsDQSupported(dq_node, get_const_initializer);
}

bool UnaryNodeGroupSelector::Check(const GraphViewer& graph_viewer, const Node& node, const Node* redundant_clip_node,
                                   const std::vector<const Node*>& dq_nodes,
                                   const std::vector<const Node*>& q_nodes) const {
  if (!CheckQDQNodes(graph_viewer, node, redundant_clip_node, dq_nodes, q_nodes, 1)) {
    return false;
  }

  int32_t dt_input = dq_nodes[0]->InputDefs()[0]->TypeAsProto()->tensor_type().elem_type();
  int32_t dt_output = q_nodes[0]->OutputDefs()[0]->TypeAsProto()->tensor_type().elem_type();

  if (dt_input != dt_output) {
    return false;
  }

  // 16-bit int types must be explicitly allowed.
  if (!allow_16bit_ && Is16BitIntType(dt_input)) {
    return false;
  }

  if (!allow_4bit_ && Is4BitIntType(dt_input)) {
    return false;
  }

  if (!allow_nonpositive_scale_) {
    auto get_const_initializer = [&graph_viewer](const std::string& initializer_name) {
      return graph_viewer.GetConstantInitializer(initializer_name, true);
    };

    const Node& dq_node = *dq_nodes.front();
    if (!IsQOrDQScalePositiveConstantScalar(graph_viewer.GetGraph(), dq_node, get_const_initializer,
                                            graph_viewer.ModelPath())) {
      return false;
    }
  }

  return true;
}

bool ClipNodeGroupSelector::Check(const GraphViewer& graph_viewer, const Node& node, const Node* redundant_clip_node,
                                  const std::vector<const Node*>& dq_nodes,
                                  const std::vector<const Node*>& q_nodes) const {
  // Clip can have 1, 2, or 3 DQ inputs:
  // - 1 DQ: only data input is quantized
  // - 2 DQ: data and min or max are quantized
  // - 3 DQ: data, min, and max are all quantized
  const size_t num_dq_nodes = dq_nodes.size();
  if (num_dq_nodes < 1 || num_dq_nodes > 3) {
    return false;
  }

  if (!CheckQDQNodes(graph_viewer, node, redundant_clip_node, dq_nodes, q_nodes, static_cast<int>(num_dq_nodes))) {
    return false;
  }

  int32_t dt_input = dq_nodes[0]->InputDefs()[0]->TypeAsProto()->tensor_type().elem_type();
  int32_t dt_output = q_nodes[0]->OutputDefs()[0]->TypeAsProto()->tensor_type().elem_type();

  if (dt_input != dt_output) {
    return false;
  }

  // 16-bit int types must be explicitly allowed.
  if (!allow_16bit_ && Is16BitIntType(dt_input)) {
    return false;
  }

  if (!allow_4bit_ && Is4BitIntType(dt_input)) {
    return false;
  }

  return true;
}

bool BinaryNodeGroupSelector::Check(const GraphViewer& graph_viewer, const Node& node, const Node* redundant_clip_node,
                                    const std::vector<const Node*>& dq_nodes,
                                    const std::vector<const Node*>& q_nodes) const {
  if (!CheckQDQNodes(graph_viewer, node, redundant_clip_node, dq_nodes, q_nodes)) {
    return false;
  }

  // QLinearAdd and QLinearMul require rank-zero scales and zero points.
  if (require_scalar_quant_params_) {
    const auto is_supported = [](const Node* qdq) { return HasPerTensorQuantizationParams(qdq, false); };
    if (!std::all_of(dq_nodes.begin(), dq_nodes.end(), is_supported) ||
        !std::all_of(q_nodes.begin(), q_nodes.end(), is_supported)) {
      return false;
    }
  }

  int32_t dt_input_1 = dq_nodes[0]->InputDefs()[0]->TypeAsProto()->tensor_type().elem_type();
  int32_t dt_input_2 = dq_nodes[1]->InputDefs()[0]->TypeAsProto()->tensor_type().elem_type();
  int32_t dt_output = q_nodes[0]->OutputDefs()[0]->TypeAsProto()->tensor_type().elem_type();

  // All input and output types must match.
  if (dt_input_1 != dt_input_2 || dt_input_1 != dt_output) {
    return false;
  }

  // 16-bit int types must be explicitly allowed.
  if (!allow_16bit_ && Is16BitIntType(dt_input_1)) {
    return false;
  }

  if (!allow_4bit_ && Is4BitIntType(dt_input_1)) {
    return false;
  }

  return true;
}

bool VariadicNodeGroupSelector::Check(const GraphViewer& graph_viewer, const Node& node,
                                      const Node* redundant_clip_node, const std::vector<const Node*>& dq_nodes,
                                      const std::vector<const Node*>& q_nodes) const {
  if (!CheckQDQNodes(graph_viewer, node, redundant_clip_node, dq_nodes, q_nodes)) {
    return false;
  }

  // QLinearConcat supports scalar or length-one parameters, but not per-axis quantization.
  if (require_per_tensor_quant_params_) {
    const auto is_supported = [](const Node* qdq) { return HasPerTensorQuantizationParams(qdq, true); };
    if (!std::all_of(dq_nodes.begin(), dq_nodes.end(), is_supported) ||
        !std::all_of(q_nodes.begin(), q_nodes.end(), is_supported)) {
      return false;
    }
  }

  // All DQs' inputs and Q's output should have same data type
  int32_t dt_input = dq_nodes[0]->InputDefs()[0]->TypeAsProto()->tensor_type().elem_type();
  for (size_t dq_idx = 1; dq_idx < dq_nodes.size(); dq_idx++) {
    if (dt_input != dq_nodes[dq_idx]->InputDefs()[0]->TypeAsProto()->tensor_type().elem_type()) {
      return false;
    }
  }

  int32_t dt_output = q_nodes[0]->OutputDefs()[0]->TypeAsProto()->tensor_type().elem_type();
  for (size_t q_idx = 1; q_idx < q_nodes.size(); q_idx++) {
    if (dt_output != q_nodes[q_idx]->OutputDefs()[0]->TypeAsProto()->tensor_type().elem_type()) {
      return false;
    }
  }

  if (dt_input != dt_output) {
    return false;
  }

  // 16-bit int types must be explicitly allowed.
  if (!allow_16bit_ && Is16BitIntType(dt_input)) {
    return false;
  }

  if (!allow_4bit_ && Is4BitIntType(dt_input)) {
    return false;
  }

  return true;
}

void InputVariadicSelector::UpdateBuilder(NodesToOptimizeIndicesBuilder& builder) const {
  builder.num_input_defs = 1;  // set to 1 as the first input is variadic
}

bool SplitNodeGroupSelector::Check(const GraphViewer& graph_viewer, const Node& node, const Node* redundant_clip_node,
                                   const std::vector<const Node*>& dq_nodes,
                                   const std::vector<const Node*>& q_nodes) const {
  if (redundant_clip_node) {
    return false;
  }

  if (!CheckQDQNodes(graph_viewer, node, nullptr, dq_nodes, q_nodes, 1)) {
    return false;
  }

  auto get_const_initializer = [&graph_viewer](const std::string& initializer_name) {
    return graph_viewer.GetConstantInitializer(initializer_name, true);
  };

  const Node& dq_node = *dq_nodes.front();
  int32_t dt_input = dq_node.InputDefs()[0]->TypeAsProto()->tensor_type().elem_type();

  if (!allow_4bit_ && Is4BitIntType(dt_input)) {
    return false;
  }

  // All Q outputs should have same data type and (optionally) equal quantization parameters as the input.
  for (size_t q_idx = 0; q_idx < q_nodes.size(); q_idx++) {
    const Node& q_node = *q_nodes[q_idx];

    if (dt_input != q_node.OutputDefs()[0]->TypeAsProto()->tensor_type().elem_type()) {
      return false;
    }

    if (req_equal_quant_params_ &&
        !IsQDQPairSupported(graph_viewer.GetGraph(), q_node, dq_node, get_const_initializer, graph_viewer.ModelPath())) {
      return false;
    }
  }

  return true;
}

void SplitSelector::UpdateBuilder(NodesToOptimizeIndicesBuilder& builder) const {
  builder.num_output_defs = 1;  // set to 1 as the first output is variadic
}

// Validates that the bias DQ's scale matches input_scale * weight_scale[i] for each output channel.
// ONNX QLinearConv requires bias to be in int32 with scale = x_scale * w_scale[i].
// If this condition is violated, the fused output would be silently incorrect.
// Returns false (conservative) if any scale initializer is not a constant or types are non-conformant.
static bool CheckConvBiasScale(const GraphViewer& graph_viewer,
                               const Node& input_dq, const Node& weight_dq, const Node& bias_dq) {
  const auto* x_scale_arg = input_dq.InputDefs()[QDQ::InputIndex::SCALE_ID];
  const auto* w_scale_arg = weight_dq.InputDefs()[QDQ::InputIndex::SCALE_ID];
  const auto* b_scale_arg = bias_dq.InputDefs()[QDQ::InputIndex::SCALE_ID];

  const auto* x_scale_proto = graph_viewer.GetConstantInitializer(x_scale_arg->Name(), true);
  const auto* w_scale_proto = graph_viewer.GetConstantInitializer(w_scale_arg->Name(), true);
  const auto* b_scale_proto = graph_viewer.GetConstantInitializer(b_scale_arg->Name(), true);

  if (!x_scale_proto || !w_scale_proto || !b_scale_proto) {
    return false;  // conservative: cannot verify
  }

  // Input scale must be scalar (rank 0 or 1-element rank-1).
  if (x_scale_proto->dims_size() != 0 &&
      !(x_scale_proto->dims_size() == 1 && x_scale_proto->dims(0) == 1)) {
    return false;
  }

  const Initializer x_scale_init{graph_viewer.GetGraph(), *x_scale_proto, graph_viewer.ModelPath()};
  const Initializer w_scale_init{graph_viewer.GetGraph(), *w_scale_proto, graph_viewer.ModelPath()};
  const Initializer b_scale_init{graph_viewer.GetGraph(), *b_scale_proto, graph_viewer.ModelPath()};

  // All scales must be float32 for standard QLinearConv.
  if (x_scale_init.data_type() != ONNX_NAMESPACE::TensorProto_DataType_FLOAT ||
      w_scale_init.data_type() != ONNX_NAMESPACE::TensorProto_DataType_FLOAT ||
      b_scale_init.data_type() != ONNX_NAMESPACE::TensorProto_DataType_FLOAT) {
    return false;
  }

  const auto x_scales = x_scale_init.DataAsSpan<float>();
  const auto w_scales = w_scale_init.DataAsSpan<float>();
  const auto b_scales = b_scale_init.DataAsSpan<float>();

  // Guard against empty initializers — an empty span would cause an out-of-bounds
  // access on x_scales[0] or w_scales[i] / b_scales[i] below.
  if (x_scales.empty() || w_scales.empty() || b_scales.empty()) {
    return false;
  }

  const float x_scale = x_scales[0];
  const size_t w_num = w_scales.size();  // 1 for per-tensor weight scale, C_out for per-channel
  const size_t b_num = b_scales.size();  // 1 for scalar bias scale, C_out for per-channel

  // Each scale tensor must be either scalar or per-channel (C_out). When one is
  // per-channel and the other is scalar, broadcast the scalar across channels.
  if (w_num != 1 && b_num != 1 && w_num != b_num) {
    return false;
  }
  const size_t num_channels = std::max(w_num, b_num);

  // Looser tolerances than optimizer_utils::IsInitializerWithExpectedValue (atol=1e-8, rtol=1e-5)
  // are used intentionally: bias_scale is computed as input_scale * weight_scale and may
  // accumulate fp rounding error from upstream quantization tools, so a tighter check
  // would reject otherwise valid fusions in practice.
  constexpr float atol = 1e-6f;
  constexpr float rtol = 1e-2f;

  // x_scale is a scalar — check it once here rather than redundantly on every loop iteration.
  if (!std::isfinite(x_scale)) {
    return false;
  }

  for (size_t i = 0; i < num_channels; ++i) {
    const float w_scale = (w_num == 1) ? w_scales[0] : w_scales[i];
    const float b_scale = (b_num == 1) ? b_scales[0] : b_scales[i];
    // Reject non-finite per-channel values: NaN compares unequal to itself so
    // the tolerance check below could pass or fail unpredictably; Inf * Inf =
    // Inf which also produces unreliable results.  Be conservative and refuse fusion.
    if (!std::isfinite(w_scale) || !std::isfinite(b_scale)) {
      return false;
    }
    const float expected = x_scale * w_scale;
    if (std::abs(b_scale - expected) > (atol + rtol * std::abs(expected))) {
      return false;
    }
  }

  return true;
}

// Validates that the bias DQ's zero point is absent or a constant int32 initializer whose every
// element is zero. ONNX QLinearConv (int32 bias path) assumes bias_zero_point == 0; a nonzero value
// would shift all output activations silently after fusion since QLinearConv has no bias_zero_point
// input.
// Returns false (conservative) if a zero-point name is set but not a constant, or if any element is
// nonzero or the dtype is unexpected.
static bool CheckConvBiasZeroPoint(const GraphViewer& graph_viewer, const Node& bias_dq) {
  const auto& bias_dq_inputs = bias_dq.InputDefs();
  // Zero-point is optional input at index 2.
  if (bias_dq_inputs.size() < 3 || !bias_dq_inputs[QDQ::InputIndex::ZERO_POINT_ID] ||
      !bias_dq_inputs[QDQ::InputIndex::ZERO_POINT_ID]->Exists()) {
    return true;  // absent zero-point is implicitly zero — allow fusion
  }

  const auto* zp_arg = bias_dq_inputs[QDQ::InputIndex::ZERO_POINT_ID];
  const auto* zp_proto = graph_viewer.GetConstantInitializer(zp_arg->Name(), true);
  if (!zp_proto) {
    return false;  // zero-point present but not constant — cannot verify
  }

  // Fusion to QLinearConv assumes bias is symmetrically quantized (zero_point == 0).
  // If a nonzero bias zero-point is present we skip fusion to avoid producing an
  // arithmetically incorrect QLinearConv (which has no bias zero-point input).
  const Initializer zp_init{graph_viewer.GetGraph(), *zp_proto, graph_viewer.ModelPath()};
  if (zp_init.data_type() != ONNX_NAMESPACE::TensorProto_DataType_INT32) {
    return false;  // unexpected dtype for bias zero-point
  }

  const auto zp_values = zp_init.DataAsSpan<int32_t>();
  // An empty zero-point initializer is malformed; reject fusion rather than
  // silently treating it as "all zeros".
  if (zp_values.empty()) {
    return false;
  }

  for (const int32_t v : zp_values) {
    if (v != 0) {
      return false;
    }
  }

  return true;
}

bool ConvNodeGroupSelector::Check(const GraphViewer& graph_viewer, const Node& node, const Node* redundant_clip_node,
                                  const std::vector<const Node*>& dq_nodes,
                                  const std::vector<const Node*>& q_nodes) const {
  if (!CheckQDQNodes(graph_viewer, node, redundant_clip_node, dq_nodes, q_nodes)) {
    return false;
  }

  // input and output types need to be same
  int32_t dt_input = dq_nodes[0]->InputDefs()[0]->TypeAsProto()->tensor_type().elem_type();
  int32_t dt_weight = dq_nodes[1]->InputDefs()[0]->TypeAsProto()->tensor_type().elem_type();
  int32_t dt_output = q_nodes[0]->OutputDefs()[0]->TypeAsProto()->tensor_type().elem_type();
  if (dt_input != dt_output) {
    return false;
  }

  if (!allow_4bit_weight_ && Is4BitIntType(dt_weight)) {
    return false;
  }

  if (dt_input == ONNX_NAMESPACE::TensorProto_DataType::TensorProto_DataType_INT8) {
    if (!int8_allowed_ || dt_weight != dt_input) {
      return false;
    }
  }

  if (dq_nodes.size() == 3) {  // has bias
    int32_t dt_bias = dq_nodes[2]->InputDefs()[0]->TypeAsProto()->tensor_type().elem_type();
    if (dt_bias != ONNX_NAMESPACE::TensorProto_DataType::TensorProto_DataType_INT32) {
      return false;
    }

    // Verify bias scale == input_scale * weight_scale[i] per ONNX QLinearConv spec.
    // If scales don't match within tolerance, skip fusion to avoid silent numerical errors.
    if (!CheckConvBiasScale(graph_viewer, *dq_nodes[0], *dq_nodes[1], *dq_nodes[2])) {
      return false;
    }

    // Verify bias zero-point is absent or all-zero. A nonzero bias zero-point would silently
    // shift all output activations after fusion since QLinearConv has no bias_zero_point input.
    if (!CheckConvBiasZeroPoint(graph_viewer, *dq_nodes[2])) {
      return false;
    }
  }

  // 16-bit int types must be explicitly allowed.
  if (!allow_16bit_ && (Is16BitIntType(dt_input) || Is16BitIntType(dt_weight))) {
    return false;
  }

  return true;
}

void ConvSelector::UpdateBuilder(NodesToOptimizeIndicesBuilder& builder) const {
  builder.input_nodes.resize(3, NodesToOptimizeIndices::kEmptyNodeIndex);
}

bool EinsumNodeGroupSelector::Check(const GraphViewer& graph_viewer,
                                    const Node& node, const Node* redundant_clip_node,
                                    const std::vector<const Node*>& dq_nodes,
                                    const std::vector<const Node*>& q_nodes) const {
  if (!CheckQDQNodes(graph_viewer, node, redundant_clip_node, dq_nodes, q_nodes, /*num_dq_inputs=*/-1,
                     /*is_empty_q_nodes_allowed=*/true)) {
    return false;
  }
  size_t num_dq_inputs = dq_nodes.size();
  for (size_t i = 0; i < num_dq_inputs; ++i) {
    int32_t dt_input = dq_nodes[i]->InputDefs()[0]->TypeAsProto()->tensor_type().elem_type();
    if (!allow_int8_ && dt_input == ONNX_NAMESPACE::TensorProto_DataType::TensorProto_DataType_INT8) {
      return false;
    }
    if (!allow_16bit_ && Is16BitIntType(dt_input)) {
      return false;
    }
    if (!allow_4bit_ && Is4BitIntType(dt_input)) {
      return false;
    }
  }
  if (!q_nodes.empty()) {
    int32_t dt_input0 = dq_nodes[0]->InputDefs()[0]->TypeAsProto()->tensor_type().elem_type();
    int32_t dt_output = q_nodes[0]->OutputDefs()[0]->TypeAsProto()->tensor_type().elem_type();
    if (dt_input0 != dt_output) {
      return false;
    }
  }
  return true;
}

bool ReciprocalNodeGroupSelector::Check(const GraphViewer& graph_viewer,
                                        const Node& node, const Node* redundant_clip_node,
                                        const std::vector<const Node*>& dq_nodes,
                                        const std::vector<const Node*>& q_nodes) const {
  if (!CheckQDQNodes(graph_viewer, node, redundant_clip_node, dq_nodes, q_nodes, /*num_dq_inputs=*/-1,
                     /*is_empty_q_nodes_allowed=*/true)) {
    return false;
  }
  size_t num_dq_inputs = dq_nodes.size();
  for (size_t i = 0; i < num_dq_inputs; ++i) {
    int32_t dt_input = dq_nodes[i]->InputDefs()[0]->TypeAsProto()->tensor_type().elem_type();
    if (!allow_int8_ && dt_input == ONNX_NAMESPACE::TensorProto_DataType::TensorProto_DataType_INT8) {
      return false;
    }
    if (!allow_16bit_ && Is16BitIntType(dt_input)) {
      return false;
    }
    if (!allow_4bit_ && Is4BitIntType(dt_input)) {
      return false;
    }
  }
  if (!q_nodes.empty()) {
    int32_t dt_input0 = dq_nodes[0]->InputDefs()[0]->TypeAsProto()->tensor_type().elem_type();
    int32_t dt_output = q_nodes[0]->OutputDefs()[0]->TypeAsProto()->tensor_type().elem_type();
    if (dt_input0 != dt_output) {
      return false;
    }
  }
  return true;
}

bool MatMulNodeGroupSelector::Check(const GraphViewer& graph_viewer, const Node& node, const Node* redundant_clip_node,
                                    const std::vector<const Node*>& dq_nodes,
                                    const std::vector<const Node*>& q_nodes) const {
  if (dq_nodes.size() != 2) {
    return false;
  }

  int32_t dt_input = dq_nodes[0]->InputDefs()[0]->TypeAsProto()->tensor_type().elem_type();
  int32_t dt_weight = dq_nodes[1]->InputDefs()[0]->TypeAsProto()->tensor_type().elem_type();

  if (dt_input == ONNX_NAMESPACE::TensorProto_DataType::TensorProto_DataType_INT8) {
    if (!int8_allowed_ || dt_weight != dt_input) {
      return false;
    }
  }

  // 16-bit int types must be explicitly allowed.
  if (!allow_16bit_ && (Is16BitIntType(dt_input) || Is16BitIntType(dt_weight))) {
    return false;
  }

  // 4-bit int types must be explicitly allowed.
  if (!allow_4bit_ && (Is4BitIntType(dt_input) || Is4BitIntType(dt_weight))) {
    return false;
  }

  // potential match for QLinearMatMul or MatMulIntegerToFloat
  bool qlinear = !q_nodes.empty();

  if (qlinear) {
    // QLinearMatMul
    if (!CheckQDQNodes(graph_viewer, node, redundant_clip_node, dq_nodes, q_nodes)) {
      return false;
    }

    // QLinearMatMul only supports per-tensor quantization for A and Y. B may
    // use per-column quantization, but the DQ axis is not carried into
    // QLinearMatMul and must already describe that same last dimension.
    if (check_qlinear_matmul_params_ &&
        (!HasPerTensorQuantizationParams(dq_nodes[0], true) ||
         !HasSupportedQLinearMatMulBParams(dq_nodes[1]) ||
         !HasPerTensorQuantizationParams(q_nodes[0], true))) {
      return false;
    }

    int32_t dt_output = q_nodes[0]->OutputDefs()[0]->TypeAsProto()->tensor_type().elem_type();
    return dt_input == dt_output;
  } else {
    // can be converted to MatMulIntegerToFloat if EP supports that.
    if (!matmulintegertofloat_allowed_ || !Is8BitIntType(dt_input) || !Is8BitIntType(dt_weight)) {
      return false;
    }

    // Scales and output share one floating type; the CPU kernel only supports FLOAT.
    const int32_t dt_scale_a = dq_nodes[0]->InputDefs()[1]->TypeAsProto()->tensor_type().elem_type();
    const int32_t dt_scale_b = dq_nodes[1]->InputDefs()[1]->TypeAsProto()->tensor_type().elem_type();
    const int32_t dt_output = node.OutputDefs()[0]->TypeAsProto()->tensor_type().elem_type();
    return dt_scale_a == dt_output && dt_scale_b == dt_output &&
           (dt_output == ONNX_NAMESPACE::TensorProto::FLOAT ||
            (dt_output == ONNX_NAMESPACE::TensorProto::FLOAT16 &&
             node.GetExecutionProviderType() != kCpuExecutionProvider));
  }
}

static bool IsGemmTransB(const Node& node) {
  if (node.OpType() != "Gemm") {
    return false;
  }
  const auto* trans_b = graph_utils::GetNodeAttribute(node, "transB");
  return trans_b != nullptr && trans_b->i() != 0;
}

static bool IsSignedNBitsIntType(int32_t data_type) {
  return data_type == ONNX_NAMESPACE::TensorProto_DataType::TensorProto_DataType_INT2 ||
         data_type == ONNX_NAMESPACE::TensorProto_DataType::TensorProto_DataType_INT4 ||
         data_type == ONNX_NAMESPACE::TensorProto_DataType::TensorProto_DataType_INT8;
}

static int64_t ComputeSelectorEffectiveBlockSize(int64_t session_block_size, int64_t K) {
  if (session_block_size > 0) {
    return session_block_size;
  }
  if (session_block_size == -1) {
    int64_t best_bs = kMatMulNBitsMinBlockSize;
    int64_t best_padding = (((K + (kMatMulNBitsMinBlockSize - 1)) / kMatMulNBitsMinBlockSize) *
                            kMatMulNBitsMinBlockSize) -
                           K;
    for (int64_t bs = kMatMulNBitsMinBlockSize * 2;
         bs <= std::min(K, kMatMulNBitsMaxBlockSize);
         bs *= 2) {
      int64_t padding = (((K + bs - 1) / bs) * bs) - K;
      if (padding <= best_padding) {
        best_padding = padding;
        best_bs = bs;
      }
    }
    return best_bs;
  }
  return 32;
}

// Validate that a DQ node has the correct structure for MatMulNBits fusion.
// Supports three quantization granularities:
// - Blockwise:
//   * trans_b == false: weight [K, N], axis=0, scale/zp [ceil(K/bs), N]
//   * trans_b == true:  weight [N, K], axis=1 (or -1), scale/zp [N, ceil(K/bs)]
// - Per-tensor: scale is scalar (rank 0), no block_size attribute
// - Per-channel:
//   * trans_b == false: weight [K, N], axis=1 (or absent), scale/zp [N]
//   * trans_b == true:  weight [N, K], axis=0 (or -2), scale/zp [N]
// In all cases: weight type is 2/4/8-bit int, scale type is float or float16 matching DQ output type,
// and weight/scale/zp are local constant initializers.
static bool ValidateDQForMatMulNBits(const Graph& graph, const Node& dq_node, const Node& target_node,
                                     int64_t block_size_for_non_blockwise, bool trans_b = false) {
  if ((dq_node.Domain() != kOnnxDomain && dq_node.Domain() != kMSDomain) ||
      dq_node.InputDefs().size() < 2) {
    return false;
  }

  const auto* weight_arg = dq_node.InputDefs()[0];
  const auto* scale_arg = dq_node.InputDefs()[1];
  const auto* zero_point_arg = dq_node.InputDefs().size() == 3 && dq_node.InputDefs()[2]->Exists()
                                   ? dq_node.InputDefs()[2]
                                   : nullptr;
  int32_t dt_weight = weight_arg->TypeAsProto()->tensor_type().elem_type();
  int32_t dt_scales = scale_arg->TypeAsProto()->tensor_type().elem_type();

  if (dt_scales != ONNX_NAMESPACE::TensorProto_DataType::TensorProto_DataType_FLOAT &&
      dt_scales != ONNX_NAMESPACE::TensorProto_DataType::TensorProto_DataType_FLOAT16) {
    return false;
  }

  // Opset-23 allows DQ output_dtype != scale dtype (e.g. fp16 scale with fp32 output or bfloat16 output),
  // whereas MatMulNBits binds A, scales, and Y to a single T1 type parameter.
  const auto* dq_out_type = dq_node.OutputDefs().empty() || !dq_node.OutputDefs()[0]
                                ? nullptr
                                : dq_node.OutputDefs()[0]->TypeAsProto();
  if (!dq_out_type || !dq_out_type->has_tensor_type() ||
      dq_out_type->tensor_type().elem_type() != dt_scales) {
    return false;
  }

  if (!IsNBitsIntType(dt_weight)) {
    return false;
  }

  // Weight, scale, and zero-point must be constant initializers in the local graph (the action
  // looks up initializers in the local graph and does not pull outer-scope subgraph captures).
  const auto* weight_tensor_proto = graph.GetConstantInitializer(weight_arg->Name(), /*check_outer_scope=*/false);
  const auto* scale_tensor_proto = graph.GetConstantInitializer(scale_arg->Name(), /*check_outer_scope=*/false);
  const auto* zp_tensor_proto =
      zero_point_arg ? graph.GetConstantInitializer(zero_point_arg->Name(), /*check_outer_scope=*/false) : nullptr;

  if (!weight_tensor_proto || !scale_tensor_proto) {
    return false;
  }

  if (zero_point_arg && !zp_tensor_proto) {
    return false;
  }

  // weight must be rank 2 with positive K and N
  if (weight_tensor_proto->dims_size() != 2) {
    return false;
  }

  const int64_t K = trans_b ? weight_tensor_proto->dims()[1] : weight_tensor_proto->dims()[0];
  const int64_t N = trans_b ? weight_tensor_proto->dims()[0] : weight_tensor_proto->dims()[1];
  if (K <= 0 || N <= 0) {
    return false;
  }

  const int64_t bits = Is8BitIntType(dt_weight) ? 8 : (Is4BitIntType(dt_weight) ? 4 : 2);
  const auto& target_ep = target_node.GetExecutionProviderType();
  const bool allow_cpu_large_block = target_ep == kCpuExecutionProvider;
  const bool is_dml = target_ep == kDmlExecutionProvider;

  const auto& dq_attrs = dq_node.GetAttributes();
  const auto block_size_iter = dq_attrs.find("block_size");
  const bool has_block_size = block_size_iter != dq_attrs.end() && block_size_iter->second.i() > 0;
  int64_t effective_block_size = 0;

  if (has_block_size) {
    const auto a_iter = dq_attrs.find("axis");
    if (trans_b) {
      // Blockwise along K (axis 1 or -1; DQ default axis is 1).
      if (a_iter != dq_attrs.end() && a_iter->second.i() != 1 && a_iter->second.i() != -1) {
        return false;
      }
    } else {
      if (a_iter == dq_attrs.end() || a_iter->second.i() != 0) {
        return false;
      }
    }

    const auto block_size = block_size_iter->second.i();
    if (!IsValidMatMulNBitsBlockSize(block_size)) {
      if (!allow_cpu_large_block || !IsValidCpuLargeMatMulNBitsBlockSize(block_size, bits)) {
        return false;
      }
    }
    effective_block_size = block_size;

    if (scale_tensor_proto->dims_size() != 2 ||
        (zp_tensor_proto && zp_tensor_proto->dims_size() != 2)) {
      return false;
    }

    const int64_t expected_scale_dim0 = trans_b ? N : (K + block_size - 1) / block_size;
    const int64_t expected_scale_dim1 = trans_b ? (K + block_size - 1) / block_size : N;
    if (scale_tensor_proto->dims()[0] != expected_scale_dim0 ||
        scale_tensor_proto->dims()[1] != expected_scale_dim1 ||
        (zp_tensor_proto && (zp_tensor_proto->dims()[0] != scale_tensor_proto->dims()[0] ||
                             zp_tensor_proto->dims()[1] != scale_tensor_proto->dims()[1]))) {
      return false;
    }
  } else {
    // --- Per-tensor or per-channel path ---
    int scale_rank = scale_tensor_proto->dims_size();

    if (scale_rank == 0) {
      // Per-tensor: scalar scale, optional scalar zp
      if (zp_tensor_proto && zp_tensor_proto->dims_size() != 0) {
        return false;
      }
    } else if (scale_rank == 1 && scale_tensor_proto->dims()[0] == N) {
      const auto a_iter = dq_attrs.find("axis");
      if (trans_b) {
        // Per-channel along N (axis 0 or -2); DQ default axis is 1 so axis must be explicitly 0 or -2.
        if (a_iter == dq_attrs.end() || (a_iter->second.i() != 0 && a_iter->second.i() != -2)) {
          return false;
        }
      } else {
        // Per-channel (axis=1): scale shape [N], axis must be 1 (or absent, since DQ default is 1).
        if (a_iter != dq_attrs.end() && a_iter->second.i() != 1 && a_iter->second.i() != -1) {
          return false;
        }
      }
      if (zp_tensor_proto && (zp_tensor_proto->dims_size() != 1 || zp_tensor_proto->dims()[0] != N)) {
        return false;
      }
    } else {
      // Unsupported quantization granularity
      return false;
    }

    effective_block_size = ComputeSelectorEffectiveBlockSize(block_size_for_non_blockwise, K);
    if (!IsValidMatMulNBitsBlockSize(effective_block_size)) {
      return false;
    }
  }

  // Ensure the weight shape and effective block size satisfy the packer's MLAS shape bounds.
  if (!MlasQDQBlockwiseShapeIsValid(K, N, effective_block_size, bits, true, true)) {
    return false;
  }

  // DirectML MatMulNBits kernel constraints (Level 2 runs after partitioning without re-running DML Query):
  // - Only 4-bit and 8-bit weights (no 2-bit).
  // - K must be a multiple of effective_block_size.
  // - Activation A must have rank >= 2.
  // - Signed weights without explicit zero_point are rejected because DML_QUANTIZATION_TYPE_SCALE
  //   assumes zero-point 0 rather than 2^(bits-1).
  // - 8-bit explicit zero-points with odd quant_num hit DML's even-stride rounding bug.
  if (is_dml) {
    if (bits != 4 && bits != 8) {
      return false;
    }
    if (K % effective_block_size != 0) {
      return false;
    }
    const auto* a_shape = target_node.InputDefs()[0] ? target_node.InputDefs()[0]->Shape() : nullptr;
    if (!a_shape || a_shape->dim_size() < 2) {
      return false;
    }
    const bool is_signed = IsSignedNBitsIntType(dt_weight);
    if (is_signed && !zp_tensor_proto) {
      return false;
    }
    const int64_t quant_num = K / effective_block_size;
    const bool will_have_zp = (zp_tensor_proto != nullptr) || !is_signed;
    if (bits == 8 && will_have_zp && (quant_num % 2 != 0)) {
      return false;
    }
  }

  return true;
}

// Validate Gemm attributes for DQ->MatMulNBits fusion.
// Gemm must be equivalent to MatMul: alpha=1, transA=0, transB in {0, 1}.
// If bias exists, beta must be 1 and bias shape must be [N].
// alpha and beta must be exactly 1: MatMulNBits drops them, so any other value, including NaN or a value
// within rounding distance of 1, would change the result.
static bool ValidateGemmForDQMatMulNBits(const Graph& graph, const Node& gemm_node, const Node& weight_dq_node) {
  if (const auto* alpha_attr = graph_utils::GetNodeAttribute(gemm_node, "alpha");
      alpha_attr && !(alpha_attr->f() == 1.0f))
    return false;
  if (const auto* trans_a = graph_utils::GetNodeAttribute(gemm_node, "transA");
      trans_a && trans_a->i() != 0)
    return false;
  const bool trans_b = IsGemmTransB(gemm_node);

  const auto& inputs = gemm_node.InputDefs();
  if (inputs.size() > 2 && inputs[2] && inputs[2]->Exists()) {
    // DirectML MatMulNBits does not support bias (input 5).
    if (gemm_node.GetExecutionProviderType() == kDmlExecutionProvider) {
      return false;
    }

    // Bias exists — beta must be exactly 1.0
    if (const auto* beta_attr = graph_utils::GetNodeAttribute(gemm_node, "beta");
        beta_attr && !(beta_attr->f() == 1.0f))
      return false;

    // Bias shape must be [N] where N = weight dim 0 (transB=1) or dim 1 (transB=0).
    const auto* weight_arg = weight_dq_node.InputDefs()[0];
    const auto* weight_initializer = graph.GetConstantInitializer(weight_arg->Name(), true);
    const int n_dim_idx = trans_b ? 0 : 1;
    int64_t N = -1;

    if (weight_initializer) {
      if (weight_initializer->dims_size() != 2) {
        return false;
      }
      N = weight_initializer->dims(n_dim_idx);
    } else {
      const auto* weight_shape = weight_arg->Shape();
      if (!weight_shape || weight_shape->dim_size() != 2 ||
          !utils::HasDimValue(weight_shape->dim(n_dim_idx))) {
        return false;
      }
      N = weight_shape->dim(n_dim_idx).dim_value();
    }

    const auto* bias_arg = inputs[2];
    const auto* bias_initializer = graph.GetConstantInitializer(bias_arg->Name(), true);

    if (bias_initializer) {
      if (bias_initializer->dims_size() != 1 ||
          bias_initializer->dims(0) != N) {
        return false;
      }
    } else {
      const auto* bias_shape = bias_arg->Shape();
      if (!bias_shape || bias_shape->dim_size() != 1 ||
          !utils::HasDimValue(bias_shape->dim(0)) ||
          bias_shape->dim(0).dim_value() != N) {
        return false;
      }
    }
  }

  return true;
}

bool DQMatMulNodeGroupSelector::Check(const GraphViewer& graph_viewer, const Node& node,
                                      const Node* redundant_clip_node, const std::vector<const Node*>& dq_nodes,
                                      const std::vector<const Node*>& q_nodes) const {
  if (redundant_clip_node) {
    return false;
  }

  const auto& graph = graph_viewer.GetGraph();
  const bool is_gemm = node.OpType() == "Gemm";
  const auto& input_defs = node.InputDefs();
  if (input_defs.size() < 2) {
    return false;
  }

  // Assign DQ roles by the target input they feed, not by their position in dq_nodes.
  const Node* activation_dq = nullptr;
  const Node* weight_dq = nullptr;
  const Node* bias_dq = nullptr;
  for (const auto* dq : dq_nodes) {
    const NodeArg* dq_output = dq->OutputDefs()[0];
    if (dq_output == input_defs[0] && activation_dq == nullptr) {
      activation_dq = dq;
    } else if (dq_output == input_defs[1] && weight_dq == nullptr) {
      weight_dq = dq;
    } else if (is_gemm && input_defs.size() > 2 && dq_output == input_defs[2] && bias_dq == nullptr) {
      bias_dq = dq;
    } else {
      return false;
    }
  }

  if (!weight_dq || activation_dq == weight_dq) {
    return false;
  }

  // FindQDQNodes matches only by OpType; reject custom-domain DequantizeLinear nodes
  // before inspecting their inputs or attributes.
  if ((weight_dq->Domain() != kOnnxDomain && weight_dq->Domain() != kMSDomain) ||
      weight_dq->InputDefs().size() < 2) {
    return false;
  }

  if (!allow_16bit_activation_boundaries_) {
    // Float activations only: no activation DQ and no output Q.
    if (activation_dq != nullptr || !q_nodes.empty()) {
      return false;
    }
  } else {
    // Only INT16/UINT16 activation boundaries are accepted here. They are kept in the graph as-is.
    if (activation_dq == nullptr && q_nodes.empty()) {
      return false;
    }

    if (activation_dq != nullptr &&
        !Is16BitIntType(activation_dq->InputDefs()[0]->TypeAsProto()->tensor_type().elem_type())) {
      return false;
    }

    if (!q_nodes.empty()) {
      // Every consumer of the target output must be a 16-bit Q, and the output must not be a graph output.
      if (q_nodes.size() != node.GetOutputEdgesCount() || graph_viewer.NodeProducesGraphOutput(node)) {
        return false;
      }

      for (const auto* q : q_nodes) {
        if (q->InputDefs()[0] != node.OutputDefs()[0] ||
            !Is16BitIntType(q->OutputDefs()[0]->TypeAsProto()->tensor_type().elem_type())) {
          return false;
        }
      }
    }
  }

  // Weight DQ must have exactly 1 output edge and not be a graph output
  if (!optimizer_utils::CheckOutputEdges(graph, *weight_dq, 1)) {
    return false;
  }

  // Reject fusion if the weight or scale initializer is shared (consumed by more than one node).
  // When two DQ nodes reference the same initializer (tied embedding pattern, issue #28306),
  // the first fusion would consume the initializer, leaving the second DQ unable to find it —
  // causing a crash in TransposeDQWeightsForMatMulNBits with "Missing required scale".
  // We only check weight/scale here; the bias initializer (input 2 on Gemm) is passed through
  // untouched by the action, so sharing it across Gemm nodes is safe.
  // Note: GetConsumerNodes only counts consumers at the current graph level; initializers
  // captured by subgraph bodies (Loop/If) are not counted, so this guard is best-effort.
  const auto* weight_arg = weight_dq->InputDefs()[0];
  const auto* scale_arg = weight_dq->InputDefs()[1];
  if (graph.GetConsumerNodes(weight_arg->Name()).size() > 1 ||
      graph.GetConsumerNodes(scale_arg->Name()).size() > 1) {
    return false;
  }

  if (is_gemm) {
    // Validate Gemm attributes (alpha=1, transA=0, transB in {0,1}, beta=1 if bias)
    if (!ValidateGemmForDQMatMulNBits(graph, node, *weight_dq)) {
      return false;
    }
  }

  return ValidateDQForMatMulNBits(graph, *weight_dq, node,
                                  block_size_for_non_blockwise_,
                                  is_gemm && IsGemmTransB(node));
}

// Check if a QDQ node's scale/zero_point shape is scalar or 1D with a compatible size.
// When expected_n <= 0 (default), only accepts scalar or 1D with size 1 (per-tensor quantization).
// When expected_n > 0, also accepts 1D with size equal to expected_n (per-column quantization).
// Rejects when shape or dim is unknown to avoid incorrect fusion.
static bool IsScalarOr1DWithSizeOneOrN(const NodeArg* arg, int64_t expected_n = -1) {
  if (!arg || !arg->Exists()) {
    return true;  // absent optional input is OK
  }

  const auto* shape = arg->Shape();
  if (!shape) {
    return false;  // unknown shape, reject to avoid incorrect fusion
  }

  int rank = shape->dim_size();
  if (rank == 0) {
    return true;  // scalar
  }

  if (rank == 1) {
    const auto& dim = shape->dim(0);
    if (!dim.has_dim_value()) {
      return false;  // unknown dim, reject to avoid incorrect fusion
    }

    if (expected_n > 0) {
      return dim.dim_value() == 1 || dim.dim_value() == expected_n;
    } else {
      return dim.dim_value() == 1;
    }
  }

  return false;  // rank > 1
}

bool GemmNodeGroupSelector::Check(const GraphViewer& graph_viewer, const Node& node, const Node* redundant_clip_node,
                                  const std::vector<const Node*>& dq_nodes,
                                  const std::vector<const Node*>& q_nodes) const {
  if (!CheckQDQNodes(graph_viewer, node, redundant_clip_node, dq_nodes, q_nodes, -1 /*num_dq_inputs*/,
                     true /*is_empty_q_nodes_allowed*/)) {
    return false;
  }

  // QGemm requires FLOAT scales and FLOAT results when the output is not quantized.
  if (node.InputDefs()[0]->TypeAsProto()->tensor_type().elem_type() != ONNX_NAMESPACE::TensorProto_DataType_FLOAT ||
      dq_nodes[0]->InputDefs()[1]->TypeAsProto()->tensor_type().elem_type() != ONNX_NAMESPACE::TensorProto_DataType_FLOAT ||
      dq_nodes[1]->InputDefs()[1]->TypeAsProto()->tensor_type().elem_type() != ONNX_NAMESPACE::TensorProto_DataType_FLOAT ||
      (!q_nodes.empty() &&
       q_nodes[0]->InputDefs()[1]->TypeAsProto()->tensor_type().elem_type() != ONNX_NAMESPACE::TensorProto_DataType_FLOAT)) {
    return false;
  }

  // Validate scale/zero_point shapes are compatible with QGemm.
  // QGemm requires:
  //   A: scale/zero_point must be scalar or 1D with size 1
  //   B: scale/zero_point must be scalar or 1D with size 1 or N, scale and zero_point must have the same shape size
  //   Y: scale/zero_point must be scalar or 1D with size 1
  //
  // QGemm requires a_zero_point and b_zero_point as mandatory inputs.
  // DQ nodes must have zero_point (input 2) that actually exists.
  const auto& a_defs = dq_nodes[0]->InputDefs();
  if (a_defs.size() <= 2 || !a_defs[2]->Exists()) {
    return false;  // DQ_A missing zero_point, QGemm requires it
  }

  if (!IsScalarOr1DWithSizeOneOrN(a_defs[1]) ||
      !IsScalarOr1DWithSizeOneOrN(a_defs[2])) {
    return false;
  }

  const auto& b_defs = dq_nodes[1]->InputDefs();
  if (b_defs.size() <= 2 || !b_defs[2]->Exists()) {
    return false;  // DQ_B missing zero_point, QGemm requires it
  }

  // Try to get N for validating per-column scale/zero_point size.
  // N depends on transB: if transB=1, N=B.shape[0]; otherwise N=B.shape[1].
  int64_t expected_n = -1;
  const auto* b_weight_shape = b_defs[0]->Shape();
  if (b_weight_shape && b_weight_shape->dim_size() == 2) {
    const auto* trans_b_attr = graph_utils::GetNodeAttribute(node, "transB");
    bool trans_b = trans_b_attr && trans_b_attr->i() != 0;
    int n_dim = trans_b ? 0 : 1;
    if (b_weight_shape->dim(n_dim).has_dim_value()) {
      expected_n = b_weight_shape->dim(n_dim).dim_value();
    }
  }

  if (!IsScalarOr1DWithSizeOneOrN(b_defs[1], expected_n) ||
      !IsScalarOr1DWithSizeOneOrN(b_defs[2], expected_n)) {
    return false;
  }

  // B's scale and zero_point must have the same rank and the same dim value.
  const auto* b_scale_shape = b_defs[1]->Shape();
  const auto* b_zp_shape = b_defs[2]->Shape();
  if (b_scale_shape && b_zp_shape) {
    if (b_scale_shape->dim_size() != b_zp_shape->dim_size()) {
      return false;
    }

    if (b_scale_shape->dim_size() == 1 &&
        b_scale_shape->dim(0).dim_value() != b_zp_shape->dim(0).dim_value()) {
      return false;
    }
  }

  // input and output types need to be same
  int32_t dt_A = dq_nodes[0]->InputDefs()[0]->TypeAsProto()->tensor_type().elem_type();
  int32_t dt_B = dq_nodes[1]->InputDefs()[0]->TypeAsProto()->tensor_type().elem_type();

  if (dt_A == ONNX_NAMESPACE::TensorProto_DataType::TensorProto_DataType_INT8) {
    if (dt_A != dt_B) {  // if A is signed int, B must be signed int
      return false;
    }
  }

  if (!q_nodes.empty()) {
    int32_t dt_Y = q_nodes[0]->OutputDefs()[0]->TypeAsProto()->tensor_type().elem_type();
    if (dt_A != dt_Y) {  // activation and output must be same type
      return false;
    }

    // QGemm requires Y's scale and zero_point to be scalar or 1D with size 1.
    const auto& y_defs = q_nodes[0]->InputDefs();
    if (!IsScalarOr1DWithSizeOneOrN(y_defs[1]) ||
        (y_defs.size() > 2 && !IsScalarOr1DWithSizeOneOrN(y_defs[2]))) {
      return false;
    }
  }

  // 16-bit int types must be explicitly allowed.
  if (!allow_16bit_ && (Is16BitIntType(dt_A) || Is16BitIntType(dt_B))) {
    return false;
  }

  if (!allow_4bit_ && (Is4BitIntType(dt_A) || Is4BitIntType(dt_B))) {
    return false;
  }

  if (dq_nodes.size() < 3) {  // no bias
    return true;
  }

  // When bias is present, QGemm folds bias into the int32 accumulator before
  // applying the alpha*sa*sb output scale, which would incorrectly scale the
  // bias by alpha. Require alpha==1 and beta==1 so the fused path is exact.
  if (node.GetAttributes().at("alpha").f() != 1.0) {
    return false;
  }

  if (node.GetAttributes().at("beta").f() != 1.0) {  // beta needs to be 1.0
    return false;
  }

  int32_t dt_bias = dq_nodes[2]->InputDefs()[0]->TypeAsProto()->tensor_type().elem_type();
  return dt_bias == ONNX_NAMESPACE::TensorProto_DataType::TensorProto_DataType_INT32;
}

void GemmSelector::UpdateBuilder(NodesToOptimizeIndicesBuilder& builder) const {
  builder.input_nodes.resize(3, NodesToOptimizeIndices::kEmptyNodeIndex);
}

std::optional<NodesToOptimizeIndices> DQMatMulToMatMulNBitsSelector::Select(const GraphViewer& graph_viewer,
                                                                            const Node& node) const {
  const auto selection = BaseSelector::Select(graph_viewer, node);
  if (!selection.has_value()) {
    return std::nullopt;
  }

  const NodeArg* weight_def = node.InputDefs()[1];
  NodeIndex weight_dq_index = NodesToOptimizeIndices::kEmptyNodeIndex;
  for (int i = 0; i < selection->num_inputs; ++i) {
    const NodeIndex index = selection->nodes[i];
    const Node* dq = index == NodesToOptimizeIndices::kEmptyNodeIndex ? nullptr : graph_viewer.GetNode(index);
    if (dq != nullptr && dq->OutputDefs()[0] == weight_def) {
      weight_dq_index = dq->Index();
      break;
    }
  }

  if (weight_dq_index == NodesToOptimizeIndices::kEmptyNodeIndex) {
    return std::nullopt;
  }

  NodesToOptimizeIndicesBuilder builder;
  builder.input_nodes.push_back(weight_dq_index);
  builder.target_node = node.Index();
  return builder.Build();
}

bool WhereNodeGroupSelector::Check(const GraphViewer& graph_viewer, const Node& node, const Node* redundant_clip_node,
                                   const std::vector<const Node*>& dq_nodes,
                                   const std::vector<const Node*>& q_nodes) const {
  // Where has 1 boolean input and 2 dq inputs
  if (!CheckQDQNodes(graph_viewer, node, redundant_clip_node, dq_nodes, q_nodes, 2)) {
    return false;
  }

  const int32_t dt_input_1 = dq_nodes[0]->InputDefs()[0]->TypeAsProto()->tensor_type().elem_type();
  const int32_t dt_input_2 = dq_nodes[1]->InputDefs()[0]->TypeAsProto()->tensor_type().elem_type();
  const int32_t dt_output = q_nodes[0]->OutputDefs()[0]->TypeAsProto()->tensor_type().elem_type();

  // All input and output types must match.
  if (dt_input_1 != dt_input_2 || dt_input_1 != dt_output) {
    return false;
  }

  // 16-bit int types must be explicitly allowed.
  if (!allow_16bit_ && Is16BitIntType(dt_input_1)) {
    return false;
  }

  if (!allow_4bit_ && Is4BitIntType(dt_input_1)) {
    return false;
  }

  return true;
}

bool PadNodeGroupSelector::Check(const GraphViewer& graph_viewer, const Node& node, const Node* redundant_clip_node,
                                 const std::vector<const Node*>& dq_nodes,
                                 const std::vector<const Node*>& q_nodes) const {
  // Pad can have 1 or 2 dq input, the optional input constant_value can be quantized or non-quantized.
  // QNN supports data input quantized with constant_value input non-quantized.
  int num_dq_inputs = static_cast<int>(dq_nodes.size());
  if (num_dq_inputs < 1 || num_dq_inputs > 2) {
    return false;
  }

  if (!CheckQDQNodes(graph_viewer, node, redundant_clip_node, dq_nodes, q_nodes, num_dq_inputs)) {
    return false;
  }

  const int32_t dt_input_1 = dq_nodes[0]->InputDefs()[0]->TypeAsProto()->tensor_type().elem_type();
  const int32_t dt_output = q_nodes[0]->OutputDefs()[0]->TypeAsProto()->tensor_type().elem_type();
  if (dq_nodes.size() > 1) {
    const int32_t dt_input_2 = dq_nodes[1]->InputDefs()[0]->TypeAsProto()->tensor_type().elem_type();
    return dt_input_1 == dt_input_2 && dt_input_1 == dt_output;
  } else {
    return dt_input_1 == dt_output;
  }
}

bool InstanceAndLayerNormalizationNodeGroupSelector::Check(const GraphViewer& graph_viewer, const Node& node,
                                                           const Node* redundant_clip_node,
                                                           const std::vector<const Node*>& dq_nodes,
                                                           const std::vector<const Node*>& q_nodes) const {
  if (!CheckQDQNodes(graph_viewer, node, redundant_clip_node, dq_nodes, q_nodes)) {
    return false;
  }

  int32_t dt_input = dq_nodes[0]->InputDefs()[0]->TypeAsProto()->tensor_type().elem_type();
  int32_t dt_bias = 0;
  bool has_bias = false;
  // bias is optional for LayerNorm
  if (dq_nodes.size() > 2) {
    has_bias = true;
    dt_bias = dq_nodes[2]->InputDefs()[0]->TypeAsProto()->tensor_type().elem_type();
  }
  int32_t dt_output = q_nodes[0]->OutputDefs()[0]->TypeAsProto()->tensor_type().elem_type();

  // Input, output, need to be the same type. The bias is int32.
  // Scale can be different with input for a16w8 case
  return (dt_input == dt_output) &&
         (has_bias ? dt_bias == ONNX_NAMESPACE::TensorProto_DataType::TensorProto_DataType_INT32 : true);
}

bool BatchNormalizationNodeGroupSelector::Check(const GraphViewer& graph_viewer, const Node& node,
                                                const Node* redundant_clip_node,
                                                const std::vector<const Node*>& dq_nodes,
                                                const std::vector<const Node*>& q_nodes) const {
  // BatchNormalization has 5 inputs: x, scale, bias, mean, var.
  // Require DQ on x and scale (indices 0,1). mean, var may optionally have DQ.
  const int num_dq_nodes = gsl::narrow_cast<int>(dq_nodes.size());
  if (num_dq_nodes < 3 || num_dq_nodes > 5) {
    return false;
  }

  if (!CheckQDQNodes(graph_viewer, node, redundant_clip_node, dq_nodes, q_nodes, num_dq_nodes)) {
    return false;
  }

  int32_t dt_input = dq_nodes[0]->InputDefs()[0]->TypeAsProto()->tensor_type().elem_type();
  int32_t dt_scale = dq_nodes[1]->InputDefs()[0]->TypeAsProto()->tensor_type().elem_type();
  int32_t dt_output = q_nodes[0]->OutputDefs()[0]->TypeAsProto()->tensor_type().elem_type();
  if (dt_input != dt_output) {
    return false;
  }

  if (dt_input == ONNX_NAMESPACE::TensorProto_DataType::TensorProto_DataType_INT8) {
    if (!int8_allowed_ || dt_scale != dt_input) {
      return false;
    }
  }

  return true;
}

bool LogicalComparisonNodeGroupSelector::Check(const GraphViewer& graph_viewer, const Node& node,
                                               const Node* redundant_clip_node, const std::vector<const Node*>& dq_nodes,
                                               const std::vector<const Node*>& q_nodes) const {
  if (!CheckQDQNodes(graph_viewer, node, redundant_clip_node, dq_nodes, q_nodes, -1, true)) {
    return false;
  }

  int32_t dt_input_1 = dq_nodes[0]->InputDefs()[0]->TypeAsProto()->tensor_type().elem_type();
  int32_t dt_input_2 = dq_nodes[1]->InputDefs()[0]->TypeAsProto()->tensor_type().elem_type();
  return dt_input_1 == dt_input_2;
}

bool TopKNodeGroupSelector::Check(const GraphViewer& graph_viewer, const Node& node, const Node* redundant_clip_node,
                                  const std::vector<const Node*>& dq_nodes,
                                  const std::vector<const Node*>& q_nodes) const {
  // Not support for now. Need to handle the indices output if we want to support it.
  if (redundant_clip_node) {
    return false;
  }

  constexpr int num_dq_inputs = 1;
  constexpr int num_q_outputs = 1;
  if (num_dq_inputs != gsl::narrow_cast<int>(dq_nodes.size())) {
    return false;
  }

  if (const auto qdq_validation_status =
          QDQ::NodeGroup::CanCreateNodeGroup(graph_viewer, node, nullptr, dq_nodes, q_nodes);
      !qdq_validation_status.IsOK()) {
    return false;
  }

  if (num_q_outputs != gsl::narrow_cast<int>(q_nodes.size())) {
    return false;
  }

  const Node& dq_node = *dq_nodes.front();
  const Node& q_node = *q_nodes.front();

  int32_t dt_input = dq_node.InputDefs()[0]->TypeAsProto()->tensor_type().elem_type();
  int32_t dt_output = q_node.OutputDefs()[0]->TypeAsProto()->tensor_type().elem_type();

  if (dt_input != dt_output) {
    return false;
  }

  auto get_const_initializer = [&graph_viewer](const std::string& initializer_name) {
    return graph_viewer.GetConstantInitializer(initializer_name, true);
  };

  return IsQDQPairSupported(graph_viewer.GetGraph(), q_node, dq_node, get_const_initializer, graph_viewer.ModelPath());
}

bool CumSumNodeGroupSelector::Check(const GraphViewer& graph_viewer, const Node& node, const Node* redundant_clip_node,
                                    const std::vector<const Node*>& dq_nodes,
                                    const std::vector<const Node*>& q_nodes) const {
  // Only the first input has DQ node
  if (!CheckQDQNodes(graph_viewer, node, redundant_clip_node, dq_nodes, q_nodes, 1)) {
    return false;
  }

  int32_t dt_input = dq_nodes[0]->InputDefs()[0]->TypeAsProto()->tensor_type().elem_type();
  int32_t dt_output = q_nodes[0]->OutputDefs()[0]->TypeAsProto()->tensor_type().elem_type();

  if (dt_input != dt_output) {
    return false;
  }

  return true;
}

bool ScatterElementsNodeGroupSelector::Check(const GraphViewer& graph_viewer, const Node& node, const Node* redundant_clip_node,
                                             const std::vector<const Node*>& dq_nodes,
                                             const std::vector<const Node*>& q_nodes) const {
  // ScatterElements has 1 INT32 input and 2 dq inputs
  if (!CheckQDQNodes(graph_viewer, node, redundant_clip_node, dq_nodes, q_nodes, 2)) {
    return false;
  }
  const int32_t dt_input_1 = dq_nodes[0]->InputDefs()[0]->TypeAsProto()->tensor_type().elem_type();
  const int32_t dt_input_2 = dq_nodes[1]->InputDefs()[0]->TypeAsProto()->tensor_type().elem_type();
  const int32_t dt_output = q_nodes[0]->OutputDefs()[0]->TypeAsProto()->tensor_type().elem_type();

  // All input and output types must match.
  if (dt_input_1 != dt_input_2 || dt_input_1 != dt_output) {
    return false;
  }

  return true;
}

bool RMSNormalizationNodeGroupSelector::Check(const GraphViewer& graph_viewer, const Node& node,
                                              const Node* redundant_clip_node,
                                              const std::vector<const Node*>& dq_nodes,
                                              const std::vector<const Node*>& q_nodes) const {
  if (!CheckQDQNodes(graph_viewer, node, redundant_clip_node, dq_nodes, q_nodes)) {
    return false;
  }

  int32_t dt_input = dq_nodes[0]->InputDefs()[0]->TypeAsProto()->tensor_type().elem_type();
  int32_t dt_output = q_nodes[0]->OutputDefs()[0]->TypeAsProto()->tensor_type().elem_type();

  // input and output need to be the same type.
  return (dt_input == dt_output);
}

}  // namespace QDQ
}  // namespace onnxruntime

#endif  // #if !defined(ORT_MINIMAL_BUILD) || defined(ORT_EXTENDED_MINIMAL_BUILD)
