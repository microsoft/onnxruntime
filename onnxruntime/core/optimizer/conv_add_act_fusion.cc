// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <deque>
#include "core/graph/graph_utils.h"
#include "core/optimizer/initializer.h"
#include "core/optimizer/conv_add_act_fusion.h"
#include "core/mlas/inc/mlas.h"
#include "core/graph/node_attr_utils.h"
#include "core/optimizer/utils.h"

using namespace ONNX_NAMESPACE;
using namespace ::onnxruntime::common;
namespace onnxruntime {
namespace {

namespace selectors {
bool HasElementDataType(const NodeArg& node_arg, int32_t data_type) {
  if (!node_arg.Exists()) {
    return false;
  }

  const auto* type_proto = node_arg.TypeAsProto();
  if (!type_proto) {
    return false;
  }

  int32_t actual_data_type;
  if (!utils::TryGetElementDataType(*type_proto, actual_data_type)) {
    return false;
  }

  return data_type == actual_data_type;
}

const Node* GetLoneConsumerNode(const GraphViewer& graph_viewer, const Node& node) {
  if (!optimizer_utils::CheckOutputEdges(graph_viewer.GetGraph(), node, 1)) {
    return nullptr;
  }
  return &*node.OutputNodesBegin();
}

bool IsWebGpuSpatialResidualEligible(const Node& conv) {
  if (conv.Domain() != kMSInternalNHWCDomain || conv.OpType() != "Conv") {
    return false;
  }
  const auto& input_defs = conv.InputDefs();
  if (input_defs.size() < 3 || !HasElementDataType(*input_defs[0], ONNX_NAMESPACE::TensorProto_DataType_FLOAT) ||
      graph_utils::GetNodeAttribute(conv, "activation") != nullptr) {
    return false;
  }
  const auto* group = graph_utils::GetNodeAttribute(conv, "group");
  if (group != nullptr && group->i() != 1) {
    return false;
  }
  const auto attr_is_one = [&conv](const char* name) {
    const auto* attr = graph_utils::GetNodeAttribute(conv, name);
    if (attr == nullptr) {
      return true;
    }
    return attr->ints_size() == 2 && attr->ints(0) == 1 && attr->ints(1) == 1;
  };
  if (!attr_is_one("strides") || !attr_is_one("dilations")) {
    return false;
  }
  const auto* weight_shape = input_defs[1]->Shape();
  if (weight_shape == nullptr || weight_shape->dim_size() != 4) {
    return false;
  }
  for (int i = 0; i < 4; ++i) {
    if (!utils::HasDimValue(weight_shape->dim(i)) || weight_shape->dim(i).dim_value() <= 0) {
      return false;
    }
  }
  const int64_t output_channels = weight_shape->dim(0).dim_value();
  const int64_t input_channels = weight_shape->dim(1).dim_value();
  if (weight_shape->dim(2).dim_value() != 3 || weight_shape->dim(3).dim_value() != 3 ||
      input_channels < 4 || input_channels % 4 != 0 || input_channels > 0xFFFFFFFFLL ||
      output_channels > 0xFFFFFFFFLL) {
    return false;
  }
  return output_channels <= 16 || output_channels % 32 == 0;
}

bool IsResidualShapeCompatible(const NodeArg& conv_output, const NodeArg& residual,
                               bool allow_broadcast, size_t channel_axis) {
  const auto* conv_shape = conv_output.Shape();
  const auto* residual_shape = residual.Shape();
  if (conv_shape == nullptr || residual_shape == nullptr || conv_shape->dim_size() != 4 ||
      residual_shape->dim_size() != 4) {
    return false;
  }
  for (int i = 0; i < 4; ++i) {
    const auto& conv_dim = conv_shape->dim(i);
    const auto& residual_dim = residual_shape->dim(i);
    const bool conv_known = utils::HasDimValue(conv_dim);
    const bool residual_known = utils::HasDimValue(residual_dim);
    if ((conv_known && conv_dim.dim_value() == 0) || (residual_known && residual_dim.dim_value() == 0)) {
      return false;
    }
    if (conv_known && residual_known) {
      if (conv_dim.dim_value() == residual_dim.dim_value()) {
        continue;
      }
      if (allow_broadcast && static_cast<size_t>(i) != channel_axis && residual_dim.dim_value() == 1) {
        continue;
      }
      return false;
    }
    if (allow_broadcast && residual_known && residual_dim.dim_value() == 1 &&
        static_cast<size_t>(i) != channel_axis) {
      continue;
    }
    if (allow_broadcast) {
      const bool is_spatial = i == 1 || i == 2;
      if (is_spatial && !conv_known && !residual_known) {
        // ONNX shape inference often gives independent symbolic dims to two branches
        // of the same spatial shape; runtime validation checks the residual shape.
        continue;
      }
      if (conv_known && !residual_known) {
        if (conv_dim.dim_value() == 1 || static_cast<size_t>(i) == channel_axis) {
          return false;
        }
        continue;
      }
    }
    if (!utils::HasDimParam(conv_dim) || !utils::HasDimParam(residual_dim) ||
        conv_dim.dim_param() != residual_dim.dim_param()) {
      return false;
    }
  }
  return true;
}

class ConvAddActivationSelector : public NodeSelector {
 public:
  ConvAddActivationSelector() = default;
  std::optional<NodesToOptimizeIndices> Select(const GraphViewer& graph_viewer, const Node& node) const override {
    const std::string_view node_ep = node.GetExecutionProviderType();
    if (node_ep == kCpuExecutionProvider) {
#ifdef MLAS_F16VEC_INTRINSICS_SUPPORTED
      if (!HasElementDataType(*node.InputDefs()[0], ONNX_NAMESPACE::TensorProto_DataType_FLOAT) &&
          !HasElementDataType(*node.InputDefs()[0], ONNX_NAMESPACE::TensorProto_DataType_FLOAT16)) {
        return std::nullopt;
      }
#else
      if (!HasElementDataType(*node.InputDefs()[0], ONNX_NAMESPACE::TensorProto_DataType_FLOAT)) {
        return std::nullopt;
      }
#endif  // MLAS_F16VEC_INTRINSICS_SUPPORTED
    } else if (node_ep == kWebGpuExecutionProvider) {
      if (!HasElementDataType(*node.InputDefs()[0], ONNX_NAMESPACE::TensorProto_DataType_FLOAT)) {
        return std::nullopt;
      }
    } else {
      return std::nullopt;
    }

    const bool allow_symbolic_spatial_dims = node_ep == kWebGpuExecutionProvider;
    if (node.OpType() != "Conv" && node.OpType() != "NhwcFusedConv") {
      return std::nullopt;
    }
    const auto& conv_inputs = node.InputDefs();
    if (conv_inputs.size() < 3 || conv_inputs.size() >= 4 ||
        graph_utils::GetNodeAttribute(node, "activation") != nullptr) {
      return std::nullopt;
    }
    if (node.OpType() == "NhwcFusedConv" && node.InputArgCount().size() >= 5) {
      return std::nullopt;
    }
    if (node_ep == kWebGpuExecutionProvider && !IsWebGpuSpatialResidualEligible(node)) {
      return std::nullopt;
    }

    const auto* add_node = GetLoneConsumerNode(graph_viewer, node);
    if (add_node == nullptr || add_node->GetExecutionProviderType() != node_ep ||
        !graph_utils::IsSupportedOptypeVersionAndDomain(*add_node, "Add", {7, 13, 14})) {
      return std::nullopt;
    }
    const auto& add_inputs = add_node->InputDefs();
    if (add_inputs.size() != 2 || add_inputs[0] == nullptr || add_inputs[1] == nullptr) {
      return std::nullopt;
    }
    const std::string& conv_output_name = node.OutputDefs()[0]->Name();
    size_t conv_input_idx = 2;
    for (size_t i = 0; i < 2; ++i) {
      if (add_inputs[i]->Name() == conv_output_name) {
        if (conv_input_idx != 2) {
          return std::nullopt;
        }
        conv_input_idx = i;
      }
    }
    if (conv_input_idx == 2) {
      return std::nullopt;
    }
    const NodeArg* residual_arg = add_inputs[1 - conv_input_idx];
    const size_t channel_axis = node.Domain() == kMSInternalNHWCDomain || node.OpType() == "NhwcFusedConv" ? 3 : 1;
    if (!IsResidualShapeCompatible(*node.OutputDefs()[0], *residual_arg, allow_symbolic_spatial_dims,
                                   channel_axis)) {
      return std::nullopt;
    }

    // GetLoneConsumerNode will ensure outputedge_count is 1
    const auto* act_node = GetLoneConsumerNode(graph_viewer, *add_node);
    if (act_node == nullptr || act_node->GetExecutionProviderType() != node_ep ||
        !SelectActivation(graph_viewer, *act_node)) {
      act_node = nullptr;
    }

    NodesToOptimizeIndicesBuilder builder{};
    builder.target_node = node.Index();
    builder.output_nodes = {add_node->Index()};
    if (act_node != nullptr) {
      builder.output_nodes.push_back(act_node->Index());
    }
    return builder.Build();
  }

  static bool SelectActivation(const GraphViewer& graph_viewer, const Node& activation_node) {
    auto is_supported_cpu_ep_activation = [&graph_viewer](const Node& activation_node) {
      if (graph_utils::IsSupportedOptypeVersionAndDomain(activation_node, "Relu", {6, 13, 14}) ||
          graph_utils::IsSupportedOptypeVersionAndDomain(activation_node, "Sigmoid", {6, 13}) ||
          graph_utils::IsSupportedOptypeVersionAndDomain(activation_node, "Tanh", {6, 13}) ||
          graph_utils::IsSupportedOptypeVersionAndDomain(activation_node, "LeakyRelu", {6, 16})) {
        return true;
      }

      if (graph_utils::IsSupportedOptypeVersionAndDomain(activation_node, "Clip", {6, 11, 12, 13})) {
        float min, max;
        if (!optimizer_utils::GetClipConstantMinMax(graph_viewer.GetGraph(), activation_node, min, max)) {
          return false;
        }
        return true;
      }

      if (graph_utils::IsSupportedOptypeVersionAndDomain(activation_node, "HardSigmoid", {6, 22})) {
        return true;
      }
      return false;
    };
    return is_supported_cpu_ep_activation(activation_node);
  }
};

}  // namespace selectors

namespace actions {
using NTO = NodesToOptimize;

class FuseConvAddActivationAction : public ReplaceWithNew {
 public:
  FuseConvAddActivationAction() = default;

 private:
  std::string OpType(const RuntimeState& runtimeState) const override {
    const auto& target = runtimeState.selected_nodes.Target();
    const auto* channels_last_attr = graph_utils::GetNodeAttribute(target, "channels_last");
    const bool channels_last = channels_last_attr != nullptr && channels_last_attr->i() != 0;
    const std::string& op_type = target.OpType();

    // Internal NHWC Conv keeps its op type/domain after fusion.
    if (target.Domain() == kMSInternalNHWCDomain) {
      return op_type;
    }

    // If channels_last is set, use NHWC fused convolution regardless of original op type.
    if (channels_last) {
      return "NhwcFusedConv";
    }

    // Without channels_last, convert Conv to FusedConv, and leave other op types unchanged.
    if (op_type == "Conv") {
      return "FusedConv";
    }

    return op_type;
  }

  std::string Domain(const RuntimeState& state) const override {
    const auto domain = state.selected_nodes.Target().Domain();
    return domain == kOnnxDomain ? kMSDomain : domain;
  }

  NodeAttributes ExtraAttributes(const RuntimeState& state) const override {
    NodeAttributes extra_fused_conv_attributes;

    const auto* activation = state.selected_nodes.Output(state.selected_nodes.num_outputs - 1);
    if (state.selected_nodes.num_outputs == 1 || activation->OpType() == "Add") {
      // activation node is the last node in conv+add+activation fusion pattern, while conv+add is also possible
      return extra_fused_conv_attributes;
    }
    ORT_ENFORCE(activation != nullptr, "Expected activation node.");

    const auto& activation_op_type = activation->OpType();
    utils::SetNodeAttribute(utils::MakeAttribute("activation", activation_op_type), extra_fused_conv_attributes);

    InlinedVector<float> activation_params;
    if (activation_op_type == "LeakyRelu") {
      activation_params.push_back(graph_utils::GetNodeAttribute(*activation, "alpha")->f());
    } else if (activation_op_type == "Clip") {
      float min, max;
      ORT_ENFORCE(optimizer_utils::GetClipConstantMinMax(state.graph, *activation, min, max),
                  "Failed to get Clip min/max constants.");
      activation_params.push_back(min);
      activation_params.push_back(max);
    } else if (activation_op_type == "HardSigmoid") {
      auto* alpha_attr = graph_utils::GetNodeAttribute(*activation, "alpha");
      auto* beta_attr = graph_utils::GetNodeAttribute(*activation, "beta");
      float alpha = (alpha_attr == nullptr ? 0.2f : alpha_attr->f());
      float beta = (beta_attr == nullptr ? 0.5f : beta_attr->f());
      activation_params.push_back(alpha);
      activation_params.push_back(beta);
    }

    if (!activation_params.empty()) {
      utils::SetNodeAttribute(utils::MakeAttribute("activation_params", activation_params),
                              extra_fused_conv_attributes);
    }

    return extra_fused_conv_attributes;
  }

  std::vector<NodeAndMoveInfo> ValueMoves(const RuntimeState& state) const override {
    const auto& conv = state.selected_nodes.Target();
    ORT_ENFORCE(conv.GetOutputEdgesCount() == 1 && conv.OutputNodesBegin()->OpType() == "Add",
                "Expected Conv then Add.");

    const auto add_input_idx = 1 - conv.OutputEdgesBegin()->GetDstArgIndex();

    const auto conv_location = NTO::NodeLocation{NTO::NodeType::kTarget, 0};
    const auto add_location = NTO::NodeLocation{NTO::NodeType::kOutput, 0};
    const auto activation_location = NTO::NodeLocation{NTO::NodeType::kOutput, 1};
    // Conv+add+activation
    if (state.selected_nodes.num_outputs == 2) {
      return {
          MoveAll(conv_location, ArgType::kInput),                                       // move all inputs from conv
          MoveAndAppend(add_location, ArgType::kInput, add_input_idx, ArgType::kInput),  // append add input
          MoveAll(activation_location, ArgType::kOutput),                                // move all outputs from relu
      };
    } else {
      // Conv+Add only
      return {
          MoveAll(conv_location, ArgType::kInput),                                       // move all inputs from conv
          MoveAndAppend(add_location, ArgType::kInput, add_input_idx, ArgType::kInput),  // append add input
          MoveAll(add_location, ArgType::kOutput),                                       // move all outputs from relu
      };
    }
  }
};
}  // namespace actions

void RegisterConvAddActivationFusionRules(SelectorActionRegistry& registry) {
  auto action = std::make_unique<actions::FuseConvAddActivationAction>();
  auto selector = std::make_unique<selectors::ConvAddActivationSelector>();
  std::string msDomainNhwcFusedConv = SelectorActionRegistry::OpVersionsMapKey("NhwcFusedConv", kMSDomain);
  std::string internalNhwcConv = SelectorActionRegistry::OpVersionsMapKey("Conv", kMSInternalNHWCDomain);
  registry.RegisterSelectorAndAction("ConvAddAct",
                                     {{"Conv", {1, 11, 22}},
                                      {internalNhwcConv, {1, 11, 22}},
                                      {msDomainNhwcFusedConv, {1, 11, 22}}},
                                     std::move(selector), std::move(action));
}

SelectorActionRegistry CreateSelectorActionRegistry() {
  SelectorActionRegistry registry{};
  RegisterConvAddActivationFusionRules(registry);
  return registry;
}

}  // namespace
ConvAddActivationFusion::ConvAddActivationFusion(const InlinedHashSet<std::string_view>& compatible_execution_providers,
                                                 const SatApplyContextVariant& apply_context)
    : SelectorActionTransformer{
          "ConvAddActivationFusion", CreateSelectorActionRegistry(), apply_context, compatible_execution_providers} {
}
}  // namespace onnxruntime
