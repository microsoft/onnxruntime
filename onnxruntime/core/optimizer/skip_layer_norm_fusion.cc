// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
#include "core/framework/tensorprotoutils.h"
#include "core/optimizer/initializer.h"
#include "core/optimizer/skip_layer_norm_fusion.h"
#include "core/graph/contrib_ops/contrib_defs.h"
#include "core/graph/graph_utils.h"
#include "float.h"
#include <deque>

using namespace ONNX_NAMESPACE;
using namespace onnxruntime::common;
namespace onnxruntime {

// LayerNorm supports limited data types.
static constexpr std::array supported_data_types{
    "tensor(float16)", "tensor(float)", "tensor(bfloat16)"};

static bool IsSupportedDataType(const Node& node) {
  for (const auto& input_arg : node.InputDefs()) {
    if (std::find(supported_data_types.begin(), supported_data_types.end(),
                  *(input_arg->Type())) == supported_data_types.end()) {
      return false;
    }
  }
  return true;
}

// For SimplifiedLayerNormalization (is_simplified), the Add may have other consumers, which are rewired to the
// input_skip_bias_sum output of the fused SkipSimplifiedLayerNormalization.
static bool CheckFirstAdd(Node& add, ProviderType providertype, bool is_simplified) {
  if (providertype != add.GetExecutionProviderType() ||
      !IsSupportedDataType(add) ||
      (!is_simplified && add.GetOutputEdgesCount() != 1)) {
    return false;
  }

  // Check the input dimensions of the "Add" node.
  const TensorShapeProto* add_input1_shape = add.MutableInputDefs()[0]->Shape();
  const TensorShapeProto* add_input2_shape = add.MutableInputDefs()[1]->Shape();

  if (add_input1_shape == nullptr || add_input2_shape == nullptr) {
    return false;
  }
  // "Add" inputs have to be 3d.
  if (add_input1_shape->dim_size() != 3 || add_input2_shape->dim_size() != 3) {
    return false;
  }
  // "Add" inputs have to be of same dimensions.
  bool is_valid_input = true;
  for (int i = 0; i < 3; i++) {
    if (!utils::HasDimValue(add_input1_shape->dim(i)) ||
        !utils::HasDimValue(add_input2_shape->dim(i)) ||
        add_input1_shape->dim(i).dim_value() != add_input2_shape->dim(i).dim_value()) {
      // Allow dimension only has dim_param.
      if (!utils::HasDimParam(add_input1_shape->dim(i)) ||
          !utils::HasDimParam(add_input2_shape->dim(i)) ||
          add_input1_shape->dim(i).dim_param() != add_input2_shape->dim(i).dim_param()) {
        is_valid_input = false;
        break;
      }
    }
  }
  return is_valid_input;
}

// Add2 is the 2nd add of the to be fused sub-graph
// The 1st input should be a 3D tensor
// The 2nd input should be a 1D constant value
static bool CheckSecondAdd(Graph& graph, Node& add, ProviderType providertype) {
  if (providertype != add.GetExecutionProviderType() ||
      !IsSupportedDataType(add) ||
      add.GetOutputEdgesCount() != 1) {
    return false;
  }

  // The 2nd input should be a constant value
  if (!graph_utils::NodeArgIsConstant(graph, *(add.MutableInputDefs()[1]))) {
    return false;
  }

  // Check the input dimensions of the "Add" node.
  const TensorShapeProto* add_input1_shape = add.MutableInputDefs()[0]->Shape();
  const TensorShapeProto* add_input2_shape = add.MutableInputDefs()[1]->Shape();

  if (add_input1_shape == nullptr || add_input2_shape == nullptr) {
    return false;
  }

  return add_input1_shape->dim_size() == 3 &&
         add_input2_shape->dim_size() == 1 &&
         utils::HasDimValue(add_input1_shape->dim(2)) &&
         utils::HasDimValue(add_input2_shape->dim(0)) &&
         add_input1_shape->dim(2).dim_value() == add_input2_shape->dim(0).dim_value();
}

// Add a Cast to convert input from float16/bfloat16 to float when input type is different fromm output type
static NodeArg* CastToFloat(Graph& graph, NodeArg* input, int32_t output_data_type, ProviderType provider_type) {
  if (nullptr == input->Type() ||
      input->TypeAsProto()->tensor_type().elem_type() == output_data_type ||
      output_data_type != ONNX_NAMESPACE::TensorProto_DataType_FLOAT) {
    return input;
  }

  auto input_shape = input->Shape();
  TypeProto input_float;
  input_float.mutable_tensor_type()->set_elem_type(TensorProto_DataType_FLOAT);
  for (auto i = 0; i < input_shape->dim_size(); ++i) {
    auto dim = input_float.mutable_tensor_type()->mutable_shape()->add_dim();
    *dim = input_shape->dim(i);
  }
  auto& cast_float = graph.GetOrCreateNodeArg(graph.GenerateNodeArgName(input->Name() + "_Float"), &input_float);

  auto& node = graph.AddNode(graph.GenerateNodeName(input->Name() + "_Cast"),
                             "Cast",
                             "Cast Input to float",
                             std::array{input},
                             std::array{&cast_float},
                             nullptr,
                             kOnnxDomain);

  node.AddAttribute("to", int64_t{ONNX_NAMESPACE::TensorProto_DataType_FLOAT});
  node.SetExecutionProviderType(provider_type);
  return &cast_float;
}

/**
Skip Layer Normalization will fuse Add + LayerNormalization into one node, and another Add if applicable

Before fusion:
Format 1:
    [Sub1]  C    [Sub2]
        \  /     /
        Add2    /
           \   /
            Add1
             |
     LayerNormalization

Format 2:
      [Sub1] [Sub2]  C
         \      \   /
          \     Add2
           \    /
            Add1
             |
     LayerNormalization

Format 3:
      [Sub1]   [Sub2]
         \       /
          \     /
           \   /
            Add1
             |
     LayerNormalization

After fusion:
       [Sub1]   [Sub1]
         \      /
          \    /
    SkipLayerNormalization

SimplifiedLayerNormalization is fused into SkipSimplifiedLayerNormalization in the same way, except that only Format 3
is matched. In pre-norm models the sum is also the residual input of the next layer, so Add1 may have other consumers;
they are rewired to the input_skip_bias_sum output (output 3) of SkipSimplifiedLayerNormalization.

Note: This fusion doesn't consider the following case:
      [Sub1]   [Sub2]
         \       /
        Add2  Add3
           \   /
            Add1
             |
     LayerNormalization
*/

Status SkipLayerNormFusion::ApplyImpl(Graph& graph, bool& modified, int graph_level,
                                      const logging::Logger& logger) const {
  GraphViewer graph_viewer(graph);
  const auto& node_topology_list = graph_viewer.GetNodesInTopologicalOrder();
  InlinedVector<std::reference_wrapper<Node>> nodes_to_remove;
  InlinedHashSet<NodeIndex> fused_add_nodes;
  for (auto node_index : node_topology_list) {
    Node* p_layernorm = graph.GetNode(node_index);
    if (p_layernorm == nullptr)
      continue;  // node was removed in an earlier fusion.

    Node& ln_node = *p_layernorm;
    ORT_RETURN_IF_ERROR(Recurse(ln_node, modified, graph_level, logger));

    const bool is_simplified =
        graph_utils::IsSupportedOptypeVersionAndDomain(ln_node, "SimplifiedLayerNormalization", {1});
    if ((!is_simplified && !graph_utils::IsSupportedOptypeVersionAndDomain(ln_node, "LayerNormalization", {1, 17})) ||
        !graph_utils::IsSupportedProvider(ln_node, GetCompatibleExecutionProviders()) ||
        !IsSupportedDataType(ln_node)) {
      continue;
    }

    ProviderType provider_type = ln_node.GetExecutionProviderType();
    if (is_simplified) {
      // Provider-specific guards for SimplifiedLayerNormalization:
      // - JSEP: its SkipLayerNormalization shader cache key omits `simplified`.
      // - CPU: widens fp16/bf16 to fp32 before input + skip, dropping intermediate standalone Add rounding.
      // - CUDA: computes (gamma * x) * rsigma, which can overflow fp32 for extreme scales in float/bfloat16.
      const std::string& input_type = *ln_node.InputDefs()[0]->Type();
      if (provider_type == kJsExecutionProvider ||
          (provider_type == kCpuExecutionProvider && input_type != "tensor(float)") ||
          (provider_type == kCudaExecutionProvider && input_type != "tensor(float16)")) {
        continue;
      }
      // SkipSimplifiedLayerNormalization uses one type for its inputs and outputs, and only the normalized output
      // of SimplifiedLayerNormalization is carried over.
      if (ln_node.InputDefs()[0]->Type() != ln_node.OutputDefs()[0]->Type() ||
          (ln_node.OutputDefs().size() > 1 && ln_node.OutputDefs()[1]->Exists())) {
        continue;
      }
      // SkipSimplifiedLayerNormalization has no axis attribute and always normalizes the last dimension.
      // CheckFirstAdd only accepts 3D inputs, so that is axis -1 (the default) or 2.
      const auto* axis_attr = graph_utils::GetNodeAttribute(ln_node, "axis");
      if (axis_attr != nullptr && axis_attr->i() != -1 && axis_attr->i() != 2) {
        continue;
      }
      // CPU and CUDA SkipSimplifiedLayerNormalization kernels enforce epsilon >= 0 at construction.
      const auto* epsilon_attr = graph_utils::GetNodeAttribute(ln_node, "epsilon");
      if (epsilon_attr != nullptr && !(epsilon_attr->f() >= 0.0f)) {
        continue;
      }
    }

    enum class Format : int8_t {
      Format1,
      Format2,
      Format3,
      None
    };

    Node* p_add1 = nullptr;
    Node* p_add2 = nullptr;
    Format matched_format = Format::None;

    // The matcher paths are passed inline via FindPath's std::initializer_list overload. Their
    // backing arrays are stack temporaries, so they stay clear of the GCC 15 -Wfree-nonheap-object
    // false positive that fired on the equivalent local std::vector's heap-buffer destructor.
    std::vector<const Node::EdgeEnd*> edges;
    // Formats 1 and 2 fold a bias Add. The fused kernels add the bias to input + skip, which rounds differently from
    // adding it to one of them first, so SimplifiedLayerNormalization leaves that Add in place.
    // Format 1
    if (!is_simplified &&
        graph_utils::FindPath(ln_node, true,
                              {{0, 0, "Add", {7, 13, 14}, kOnnxDomain},
                               {0, 0, "Add", {7, 13, 14}, kOnnxDomain}},
                              edges, logger)) {
      p_add1 = const_cast<Node*>(&edges[0]->GetNode());
      p_add2 = const_cast<Node*>(&edges[1]->GetNode());

      if (CheckFirstAdd(*p_add1, provider_type, is_simplified) &&
          CheckSecondAdd(graph, *p_add2, provider_type) &&
          !graph.NodeProducesGraphOutput(*p_add1) &&
          !graph.NodeProducesGraphOutput(*p_add2)) {
        matched_format = Format::Format1;
      }
    }

    if (!is_simplified && matched_format == Format::None) {
      // Format 2
      if (graph_utils::FindPath(ln_node, true,
                                {{0, 0, "Add", {7, 13, 14}, kOnnxDomain},
                                 {0, 1, "Add", {7, 13, 14}, kOnnxDomain}},
                                edges, logger)) {
        p_add1 = const_cast<Node*>(&edges[0]->GetNode());
        p_add2 = const_cast<Node*>(&edges[1]->GetNode());

        if (CheckFirstAdd(*p_add1, provider_type, is_simplified) &&
            CheckSecondAdd(graph, *p_add2, provider_type) &&
            !graph.NodeProducesGraphOutput(*p_add1) &&
            !graph.NodeProducesGraphOutput(*p_add2)) {
          matched_format = Format::Format2;
        }
      }
    }

    if (matched_format == Format::None) {
      // Format 3
      if (graph_utils::FindPath(ln_node, true,
                                {{0, 0, "Add", {7, 13, 14}, kOnnxDomain}},
                                edges, logger)) {
        p_add1 = const_cast<Node*>(&edges[0]->GetNode());

        if (CheckFirstAdd(*p_add1, provider_type, is_simplified) &&
            !graph.NodeProducesGraphOutput(*p_add1)) {
          matched_format = Format::Format3;
        }
      }
    }

    // With is_simplified, an Add may feed more than one norm; fuse it only once.
    if (matched_format == Format::None || fused_add_nodes.count(p_add1->Index()) > 0) {
      continue;
    }
    const size_t first_node_to_remove = nodes_to_remove.size();

    // SkipLayerNormalization kernel requires gamma and beta to be 1D.
    // Skip fusion if gamma or beta have more than 1 dimension.
    const NodeArg* gamma_arg = ln_node.MutableInputDefs()[1];
    const TensorShapeProto* gamma_shape = gamma_arg->Shape();
    if (gamma_shape != nullptr && gamma_shape->dim_size() != 1) {
      continue;
    }
    // SkipSimplifiedLayerNormalization does not broadcast gamma, and its CPU kernel rejects a zero hidden size.
    if (is_simplified &&
        (gamma_shape == nullptr || gamma_shape->dim(0) != p_add1->InputDefs()[0]->Shape()->dim(2) ||
         (gamma_shape->dim(0).has_dim_value() && gamma_shape->dim(0).dim_value() == 0))) {
      continue;
    }
    // If Add1 has other consumers, the fused node also produces its output. A gamma computed by a node could
    // depend on that output, which would create a cycle.
    if (p_add1->GetOutputEdgesCount() > 1 && graph.GetProducerNode(gamma_arg->Name()) != nullptr) {
      continue;
    }
    if (ln_node.MutableInputDefs().size() > 2) {
      const NodeArg* beta_arg = ln_node.MutableInputDefs()[2];
      const TensorShapeProto* beta_shape = beta_arg->Shape();
      if (beta_shape != nullptr && beta_shape->dim_size() != 1) {
        continue;
      }
    }

    NodeArg beta_place_holder("", nullptr);

    // Get the inputs for the new SkipLayerNormalization node.
    InlinedVector<NodeArg*> skip_layer_norm_input_defs{p_add1->MutableInputDefs()[0],
                                                       p_add1->MutableInputDefs()[1],
                                                       ln_node.MutableInputDefs()[1]};
    // SkipSimplifiedLayerNormalization has no beta input.
    if (!is_simplified) {
      skip_layer_norm_input_defs.push_back(
          ln_node.MutableInputDefs().size() == 2 ? &beta_place_holder : ln_node.MutableInputDefs()[2]);
    }

    if (matched_format == Format::Format1) {
      skip_layer_norm_input_defs[0] = p_add2->MutableInputDefs()[0];
      skip_layer_norm_input_defs.push_back(p_add2->MutableInputDefs()[1]);
      nodes_to_remove.push_back(*p_add2);
    } else if (matched_format == Format::Format2) {
      skip_layer_norm_input_defs[1] = p_add2->MutableInputDefs()[0];
      skip_layer_norm_input_defs.push_back(p_add2->MutableInputDefs()[1]);
      nodes_to_remove.push_back(*p_add2);
    }

    nodes_to_remove.push_back(*p_add1);
    nodes_to_remove.push_back(ln_node);
    fused_add_nodes.insert(p_add1->Index());

    InlinedVector<NodeArg*> skip_layer_norm_output_defs(ln_node.MutableOutputDefs().begin(),
                                                        ln_node.MutableOutputDefs().end());
    NodeArg output_place_holder("", nullptr);
    if (is_simplified) {
      skip_layer_norm_output_defs.resize(1);
      // The sum still has other consumers; produce it as output 3 (input_skip_bias_sum).
      if (p_add1->GetOutputEdgesCount() > 1) {
        skip_layer_norm_output_defs.insert(skip_layer_norm_output_defs.end(),
                                           {&output_place_holder, &output_place_holder,
                                            p_add1->MutableOutputDefs()[0]});
      }
    }

    // If input types are different than output type and output type is float, insert cast node after inputs.
    for (auto& input_def : skip_layer_norm_input_defs) {
      input_def = CastToFloat(graph,
                              input_def,
                              ln_node.MutableOutputDefs()[0]->TypeAsProto()->tensor_type().elem_type(),
                              provider_type);
    }

    const std::string op_type = is_simplified ? "SkipSimplifiedLayerNormalization" : "SkipLayerNormalization";
    Node& skip_layer_norm_node = graph.AddNode(graph.GenerateNodeName(op_type),
                                               op_type,
                                               "fused SkipLayerNorm subgraphs ",
                                               skip_layer_norm_input_defs,
                                               skip_layer_norm_output_defs, {}, kMSDomain);
    // Get attribute "epsilon" from "LayerNormalization" node if available. Else, default value
    // will be used.
    NodeAttributes ln_attrs = ln_node.GetAttributes();
    NodeAttributes::const_iterator epsilon = ln_attrs.find("epsilon");
    if (epsilon != ln_attrs.end()) {
      skip_layer_norm_node.AddAttributeProto(epsilon->second);
    } else {
      skip_layer_norm_node.AddAttribute("epsilon", contrib::kDefaultSkipLayerNormEpsilon);
    }
    // Assign provider to this new node. Provider should be same as the provider for old node.
    skip_layer_norm_node.SetExecutionProviderType(provider_type);

    InlinedVector<NodeIndex> source_node_indices;
    source_node_indices.reserve(nodes_to_remove.size() - first_node_to_remove);
    for (size_t i = first_node_to_remove; i < nodes_to_remove.size(); ++i) {
      source_node_indices.push_back(nodes_to_remove[i].get().Index());
    }
    graph.NotifyNodeReplacement(source_node_indices, skip_layer_norm_node.Index());
  }

  for (const auto& node : nodes_to_remove) {
    graph_utils::RemoveNodeOutputEdges(graph, node);
    graph.RemoveNode(node.get().Index());
  }

  if (!nodes_to_remove.empty()) {
    modified = true;
  }

  return Status::OK();
}
}  // namespace onnxruntime
