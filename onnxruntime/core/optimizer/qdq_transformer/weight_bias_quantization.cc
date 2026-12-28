// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "core/optimizer/qdq_transformer/weight_bias_quantization.h"

#include <cmath>
#include <limits>
#include <optional>

#include "core/common/common.h"
#include "core/providers/common.h"
#include "core/util/qmath.h"
#include "core/graph/graph_utils.h"
#include "core/graph/graph_viewer.h"
#include "core/optimizer/initializer.h"
#include "core/optimizer/utils.h"
#include "core/optimizer/qdq_transformer/qdq_util.h"

namespace onnxruntime {

/**
 * Checks whether or not the output path from a given node leads to a QuantizeLinear op, optionally, with no
 * branching ReLU or Clip op in between. See also: NodeGroupSelector::GetQDQSelection() in qdq_selectors.cc.
 *
 * @param node The starting node to check the output path from.
 * @param graph The graph containing the nodes.
 *
 * @return true if the path exist, false otherwise.
 */
static bool IsNoBranchPathToQuantizeLinear(const Node& node, const Graph& graph) {
  const Node* current = &node;
  while (true) {
    // Conv / ConvTranspose / Gemm produces single output
    if (current->OutputDefs().size() != 1) {
      return false;
    }
    const std::vector<const Node*>& consumers = graph.GetConsumerNodes(current->OutputDefs()[0]->Name());
    // Branching or no consumer: not eligible
    if (consumers.size() != 1) {
      return false;
    }
    const Node* consumer = consumers[0];
    if (consumer->OpType() == QDQ::QOpName) {
      return true;
    }
    // Allow ReLU or Clip, see also: NodeGroupSelector::GetQDQSelection() in qdq_selectors.cc.
    if (consumer->OpType() != "Relu" && consumer->OpType() != "Clip") {
      return false;
    }
    current = consumer;
  }
}

static bool CanQuantizeFloatBias(const Graph& graph, const NodeArg& bias_arg, const NodeArg& input_scale_arg,
                                 const NodeArg* weight_scale_arg, float calculated_weight_scale) {
  const auto* bias_proto = graph.GetConstantInitializer(bias_arg.Name(), true);
  const auto* input_scale_proto = graph.GetConstantInitializer(input_scale_arg.Name(), true);
  if (!bias_proto || !input_scale_proto || input_scale_proto->data_type() != ONNX_NAMESPACE::TensorProto_DataType_FLOAT) {
    return false;
  }

  const Initializer bias(graph, *bias_proto, graph.ModelPath(), true);
  const Initializer input_scale(graph, *input_scale_proto, graph.ModelPath(), true);
  if (input_scale.size() != 1) {
    return false;
  }

  gsl::span<const float> weight_scales{&calculated_weight_scale, 1};
  std::optional<Initializer> weight_scale;
  if (weight_scale_arg) {
    const auto* proto = graph.GetConstantInitializer(weight_scale_arg->Name(), true);
    if (!proto || proto->data_type() != ONNX_NAMESPACE::TensorProto_DataType_FLOAT) {
      return false;
    }

    weight_scale.emplace(graph, *proto, graph.ModelPath(), true);
    weight_scales = weight_scale->DataAsSpan<float>();
  }

  const auto bias_values = bias.DataAsSpan<float>();
  if (weight_scales.size() != 1 && weight_scales.size() != bias_values.size()) {
    return false;
  }

  for (size_t i = 0; i < bias_values.size(); ++i) {
    // Match the float32 Mul, Div and Round before checking the Cast's range in double.
    const float scale = input_scale.data<float>()[0] * weight_scales[weight_scales.size() == 1 ? 0 : i];
    if (!(scale > 0.0f) || !std::isfinite(scale)) {
      return false;
    }

    const double rounded = RoundHalfToEven(bias_values[i] / scale);
    if (!(rounded >= std::numeric_limits<int32_t>::min() && rounded <= std::numeric_limits<int32_t>::max())) {
      return false;
    }
  }

  return true;
}

Status WeightBiasQuantization::ApplyImpl(Graph& graph, bool& modified, int graph_level,
                                         const logging::Logger& logger) const {
  const GraphViewer graph_viewer{graph};
  const auto& node_indices = graph_viewer.GetNodesInTopologicalOrder();
  for (const auto node_idx : node_indices) {
    auto* node_ptr = graph.GetNode(node_idx);
    if (!node_ptr) {
      continue;
    }

    Node& node = *node_ptr;
    ORT_RETURN_IF_ERROR(Recurse(node, modified, graph_level, logger));

    if (node.OpType() != "Conv" && node.OpType() != "ConvTranspose" && node.OpType() != "Gemm") {
      continue;
    }

    const auto& input_defs = node.InputDefs();
    const NodeArg* input_arg = input_defs[0];
    const NodeArg* weight_arg = input_defs[1];
    const NodeArg* bias_arg = input_defs.size() >= 3 && input_defs[2]->Exists() ? input_defs[2] : nullptr;
    const Node* parent_node_0 = graph.GetProducerNode(input_arg->Name());
    const Node* parent_node_1 = graph.GetProducerNode(weight_arg->Name());

    // Currently we require input is Dequantized with per-tensor scale.
    if (!parent_node_0 || parent_node_0->OpType() != QDQ::DQOpName ||
        !optimizer_utils::IsScalar(*parent_node_0->InputDefs()[1])) {
      continue;
    }

    // Check if the output path leads to QuantizeLinear with optionally ReLU or Clip op in between.
    if (!IsNoBranchPathToQuantizeLinear(node, graph)) {
      continue;
    }

    Node& dq_0 = *graph.GetNode(parent_node_0->Index());
    Node* dq_1 = nullptr;
    const ONNX_NAMESPACE::TensorProto* weight_proto = nullptr;
    if (parent_node_1 && parent_node_1->OpType() == QDQ::DQOpName) {
      dq_1 = graph.GetNode(parent_node_1->Index());
    } else if (!graph_utils::IsInitializer(graph, weight_arg->Name(), true) ||
               !graph.GetInitializedTensor(weight_arg->Name(), weight_proto) ||
               weight_proto->data_type() != ONNX_NAMESPACE::TensorProto_DataType_FLOAT) {
      // Support float32 weight initializer only for now.
      continue;
    }

    const auto* bias_proto = bias_arg ? graph.GetInitializer(bias_arg->Name(), true) : nullptr;
    int64_t bias_size = -1;
    if (bias_arg) {
      auto bias_shape = bias_arg->Shape();
      if (!bias_proto || !bias_shape || bias_shape->dim_size() != 1) {
        continue;
      }

      bias_size = bias_shape->dim(0).dim_value();
    }

    // Nothing to do if neither weight nor bias is initializer.
    if (dq_1 && bias_size == -1) {
      continue;
    }

    bool is_per_tensor_scale = true;
    // If weight is quantized, it's either per-tensor or per-channel on specific axis (0 for Conv and 1 for Gemm).
    if (dq_1 && !optimizer_utils::IsScalar(*dq_1->InputDefs()[1])) {
      is_per_tensor_scale = false;
      auto weight_scale_shape = dq_1->InputDefs()[1]->Shape();
      if (!weight_scale_shape || weight_scale_shape->dim_size() != 1 || !weight_scale_shape->dim(0).has_dim_value() ||
          weight_scale_shape->dim(0).dim_value() != bias_size) {
        continue;
      }

      const auto& dq_attrs = dq_1->GetAttributes();
      auto attr_it = dq_attrs.find("block_size");
      // Default value of block_size=0 has no significance. Don't skip weight_bias_quantization.
      if (attr_it != dq_attrs.end() && attr_it->second.i() != 0) {
        continue;
      }

      int64_t axis = 1;
      if (auto axis_iter = dq_attrs.find("axis"); axis_iter != dq_attrs.end()) {
        axis = axis_iter->second.i();
        const ONNX_NAMESPACE::TensorShapeProto* weight_shape = weight_arg->Shape();
        if (!weight_shape && dq_1->InputDefs()[0]) {
          weight_shape = dq_1->InputDefs()[0]->Shape();
        }
        if (axis < 0) {
          if (!weight_shape) {
            continue;
          }
          axis = HandleNegativeAxis(axis, weight_shape->dim_size());
        }
      }

      int64_t expected_axis = 0;
      if (node.OpType() == "Gemm") {
        int64_t transB = 0;
        const auto& gemm_attrs = node.GetAttributes();
        if (auto trans_b_iter = gemm_attrs.find("transB"); trans_b_iter != gemm_attrs.end()) {
          transB = trans_b_iter->second.i();
        }
        expected_axis = transB == 0 ? 1 : 0;
      } else if (node.OpType() == "ConvTranspose") {
        expected_axis = 1;
      }

      if (axis != expected_axis) {
        continue;
      }
    }

    NodeArg* weight_scale_arg = dq_1 ? dq_1->MutableInputDefs()[1] : nullptr;
    float scale = 0.0f;
    int8_t zp = 0;
    if (!dq_1) {
      Initializer initializer(graph, *weight_proto, graph.ModelPath());
      const float* weight_data = initializer.data<float>();

      // Quantize float32 weight to int8_t (per-tensor, symmetric).
      // int8_t quantization of input[1] works with input[0] of all types.
      GetQuantizationParameter(weight_data, static_cast<int64_t>(initializer.size()), scale, zp, nullptr);
    }

    // Keep the float bias when the int32 rewrite cannot be proven safe.
    if (bias_proto && bias_proto->data_type() == ONNX_NAMESPACE::TensorProto_DataType_FLOAT &&
        !CanQuantizeFloatBias(graph, *bias_arg, *dq_0.InputDefs()[1], weight_scale_arg, scale)) {
      continue;
    }

    if (!dq_1) {
      // Weight scale initializer.
      ONNX_NAMESPACE::TensorProto weight_scale_proto;
      weight_scale_proto.set_name(graph.GenerateNodeArgName(node.Name() + "_weight_scale"));
      weight_scale_proto.set_data_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT);
      weight_scale_proto.mutable_float_data()->Add(scale);
      weight_scale_arg = &graph_utils::AddInitializerWithOrtValue(graph, weight_scale_proto);

      // Weight zero point initializer.
      ONNX_NAMESPACE::TensorProto weight_zp_proto;
      weight_zp_proto.set_name(graph.GenerateNodeArgName(node.Name() + "_weight_zp"));
      weight_zp_proto.set_data_type(ONNX_NAMESPACE::TensorProto_DataType_INT8);
      weight_zp_proto.mutable_int32_data()->Add(static_cast<int32_t>(zp));
      NodeArg& weight_zp_arg = graph_utils::AddInitializerWithOrtValue(graph, weight_zp_proto);

      // Q from float32 to int8.
      ONNX_NAMESPACE::TypeProto weight_q_type_proto;
      weight_q_type_proto.mutable_tensor_type()->set_elem_type(ONNX_NAMESPACE::TensorProto_DataType_INT8);
      *weight_q_type_proto.mutable_tensor_type()->mutable_shape() = *weight_arg->Shape();
      NodeArg& weight_q_arg =
          graph.GetOrCreateNodeArg(graph.GenerateNodeArgName(node.Name() + "_weight_q"), &weight_q_type_proto);
      Node& weight_q_node = graph.AddNode(
          graph.GenerateNodeArgName(node.Name() + "_weight_q"), QDQ::QOpName, "Weight Q node",
          {node.MutableInputDefs()[1], weight_scale_arg, &weight_zp_arg}, {&weight_q_arg}, node, nullptr, node.Domain());

      // DQ from int8 to float32.
      NodeArg& weight_dq_arg =
          graph.GetOrCreateNodeArg(graph.GenerateNodeArgName(node.Name() + "_weight_dq"), weight_arg->TypeAsProto());
      Node& weight_dq_node =
          graph.AddNode(graph.GenerateNodeArgName(node.Name() + "_weight_dq"), QDQ::DQOpName, "Weight DQ node",
                        {&weight_q_arg, weight_scale_arg, &weight_zp_arg}, {&weight_dq_arg}, node, nullptr, node.Domain());
      graph.AddEdge(weight_q_node.Index(), weight_dq_node.Index(), 0, 0);
      node.MutableInputDefs()[1] = &weight_dq_arg;
      graph.AddEdge(weight_dq_node.Index(), node.Index(), 0, 1);
    }

    if (bias_size != -1) {
      // Bias is quantized to int32. Q cannot support int32 as target type, need to compose the whole computation.
      // bias_scale = input_scale * weight_scale.
      NodeArg& bias_scale_arg = graph.GetOrCreateNodeArg(graph.GenerateNodeArgName(node.Name() + "_bias_scale"),
                                                         weight_scale_arg->TypeAsProto());
      Node& mul_node =
          graph.AddNode(graph.GenerateNodeName(node.Name() + "_scale"), "Mul", "Bias scale node",
                        {dq_0.MutableInputDefs()[1], weight_scale_arg}, {&bias_scale_arg}, node, nullptr, node.Domain());

      // fp_bias / scale.
      NodeArg& bias_div_arg =
          graph.GetOrCreateNodeArg(graph.GenerateNodeArgName(node.Name() + "_bias_div"), bias_arg->TypeAsProto());
      Node& div_node =
          graph.AddNode(graph.GenerateNodeName(node.Name() + "_bias_div"), "Div", "Bias div node",
                        {node.MutableInputDefs()[2], &bias_scale_arg}, {&bias_div_arg}, node, nullptr, node.Domain());
      graph.AddEdge(mul_node.Index(), div_node.Index(), 0, 1);

      // Round(fp_bias / scale).
      NodeArg& bias_div_round_arg =
          graph.GetOrCreateNodeArg(graph.GenerateNodeArgName(node.Name() + "_bias_div_round"), bias_arg->TypeAsProto());
      Node& round_node =
          graph.AddNode(graph.GenerateNodeName(node.Name() + "_bias_div_round"), "Round", "Bias div round node",
                        {&bias_div_arg}, {&bias_div_round_arg}, node, nullptr, node.Domain());
      graph.AddEdge(div_node.Index(), round_node.Index(), 0, 0);

      // Cast(Round(fp_bias / scale)) to int32.
      ONNX_NAMESPACE::TypeProto bias_int32_type_proto;
      bias_int32_type_proto.mutable_tensor_type()->set_elem_type(ONNX_NAMESPACE::TensorProto_DataType_INT32);
      *bias_int32_type_proto.mutable_tensor_type()->mutable_shape() = *bias_arg->Shape();
      NodeArg& bias_int32_arg =
          graph.GetOrCreateNodeArg(graph.GenerateNodeArgName(node.Name() + "_bias_int32"), &bias_int32_type_proto);
      Node& cast_node = graph.AddNode(graph.GenerateNodeName(node.Name() + "_bias_int32"), "Cast", "Bias INT32 node",
                                      {&bias_div_round_arg}, {&bias_int32_arg}, node, nullptr, node.Domain());
      cast_node.AddAttribute("to", static_cast<int64_t>(ONNX_NAMESPACE::TensorProto_DataType_INT32));
      graph.AddEdge(round_node.Index(), cast_node.Index(), 0, 0);

      // Bias DQ node produces output to Conv/Gemm node's input_2, with scale = input_scale_0 * input_scale_1, zp = 0.
      NodeArg& bias_dq_arg =
          graph.GetOrCreateNodeArg(graph.GenerateNodeArgName(node.Name() + "_bias_dq"), bias_arg->TypeAsProto());
      Node& bias_dq_node =
          graph.AddNode(graph.GenerateNodeName(node.Name() + "_bias_dq"), QDQ::DQOpName, "Bias DQ node",
                        {&bias_int32_arg, &bias_scale_arg}, {&bias_dq_arg}, node, nullptr, node.Domain());
      if (!is_per_tensor_scale) {
        bias_dq_node.AddAttribute("axis", static_cast<int64_t>(0));
      }

      graph.AddEdge(cast_node.Index(), bias_dq_node.Index(), 0, 0);
      graph.AddEdge(mul_node.Index(), bias_dq_node.Index(), 0, 1);
      node.MutableInputDefs()[2] = &bias_dq_arg;
      graph.AddEdge(bias_dq_node.Index(), node.Index(), 0, 2);
    }

    modified = true;
  }

  return Status::OK();
}

}  // namespace onnxruntime
