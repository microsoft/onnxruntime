// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "matmul_integer_to_float.h"

#include "core/graph/graph_utils.h"
#include "core/optimizer/initializer.h"
#include "core/optimizer/utils.h"

using namespace ONNX_NAMESPACE;
using namespace ::onnxruntime::common;
namespace onnxruntime {

// Check if bias is a 1-D tensor, or N-D tensor with the prior N-1 dimension equal to 1.
// And its last dimension equal to MatMul's last dimension
static bool CheckBiasShape(const TensorShapeProto* bias_shape) {
  if (nullptr == bias_shape || bias_shape->dim_size() < 1) {
    return false;
  }

  // First N-1 dimension must equal to 1
  for (int i = 0; i < bias_shape->dim_size() - 1; i++) {
    if (bias_shape->dim(i).dim_value() != 1) {
      return false;
    }
  }

  int64_t bias_last_dim = bias_shape->dim(bias_shape->dim_size() - 1).dim_value();

  // Don't allow last dimension to be 1, to be on the safe side
  return bias_last_dim > 1;
}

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

static bool DimensionsMatch(const TensorShapeProto::Dimension& lhs, const TensorShapeProto::Dimension& rhs) {
  if (lhs.has_dim_value()) {
    return rhs.has_dim_value() && lhs.dim_value() == rhs.dim_value();
  }
  return lhs.has_dim_param() && !lhs.dim_param().empty() && rhs.has_dim_param() && lhs.dim_param() == rhs.dim_param();
}

static bool BroadcastPreservesOutputShape(const NodeArg& input, const NodeArg& output) {
  const auto* input_shape = input.Shape();
  if (!input_shape) {
    return false;
  }
  if (input_shape->dim_size() == 0) {
    return true;
  }
  const auto* output_shape = output.Shape();
  if (!output_shape || input_shape->dim_size() > output_shape->dim_size()) {
    return false;
  }
  const int offset = output_shape->dim_size() - input_shape->dim_size();
  for (int i = 0; i < input_shape->dim_size(); ++i) {
    const auto& dim = input_shape->dim(i);
    if (dim.dim_value() != 1 && !DimensionsMatch(dim, output_shape->dim(i + offset))) {
      return false;
    }
  }
  return true;
}

static bool CanFuseCpuBias(const TensorShapeProto* weights, const Node& scale_mul) {
  // Vector weights have no output column axis for the kernel's bias.
  if (!weights || weights->dim_size() < 2) {
    return false;
  }

  const auto& first_scale = *scale_mul.InputDefs()[0];
  const auto& second_scale = *scale_mul.InputDefs()[1];
  const bool first_scalar = optimizer_utils::IsScalar(first_scale);
  const bool second_scalar = optimizer_utils::IsScalar(second_scale);
  if (first_scalar && second_scalar) {
    return true;
  }
  if (!first_scalar && !second_scalar) {
    return false;
  }

  // Bias can only be fused if all scaling is done by the GEMM output processor.
  const auto* scale = first_scalar ? second_scale.Shape() : first_scale.Shape();
  if (!scale) {
    return false;
  }
  const int rank = scale->dim_size();
  if (rank == 1 && weights->dim_size() == 2) {
    return DimensionsMatch(scale->dim(0), weights->dim(1));
  }
  if (rank != weights->dim_size() || scale->dim(rank - 2).dim_value() != 1) {
    return false;
  }
  // FixupScaleTensor won't move a higher-rank scale ending in 1 from A to B.
  if (!first_scalar && (!scale->dim(rank - 1).has_dim_value() || scale->dim(rank - 1).dim_value() == 1)) {
    return false;
  }
  for (int i = 0; i < rank; ++i) {
    if (i != rank - 2 && !DimensionsMatch(scale->dim(i), weights->dim(i))) {
      return false;
    }
  }
  return true;
}

// Return total mnumber of Elements.
static uint64_t NumElements(const TensorShapeProto* tensor_shape) {
  if (nullptr == tensor_shape || tensor_shape->dim_size() < 1) {
    return 0;
  }
  uint64_t num_elements = 1;

  for (int i = 0; i < tensor_shape->dim_size(); i++) {
    num_elements *= tensor_shape->dim(i).dim_value();
  }
  return num_elements;
}

bool CheckMatMulLargeTensors(const Node& matmulinteger_node, const Node& cast_node) {
  const auto a_def = matmulinteger_node.InputDefs()[0];
  const auto b_def = matmulinteger_node.InputDefs()[1];
  const int a_dim_size = a_def->Shape()->dim_size();
  const int b_dim_size = b_def->Shape()->dim_size();
  uint64_t a_num_elements = NumElements(a_def->Shape());
  uint64_t b_num_elements = NumElements(b_def->Shape());

  if (a_dim_size != b_dim_size) {
    bool a_is_broadcasted = a_dim_size < b_dim_size;
    if (a_is_broadcasted) {
      for (int i = 0; i < b_dim_size - a_dim_size; i++) {
        a_num_elements *= b_def->Shape()->dim(i).dim_value();
      }
    } else {
      for (int i = 0; i < a_dim_size - b_dim_size; i++) {
        b_num_elements *= a_def->Shape()->dim(i).dim_value();
      }
    }
  }

  int output_data_type = HasElementDataType(*cast_node.OutputDefs()[0], ONNX_NAMESPACE::TensorProto_DataType_FLOAT16) ? 2 : 4;
  uint64_t total_bytes = (a_num_elements + b_num_elements) * output_data_type;

  if (total_bytes > UINT32_MAX) {
    return true;
  }
  return false;
}

/**
MatMulIntegerToFloatFusion will fuse subgraph like below into MatMulIntegerToFloat:

 A   A_Zero B B_Zero  A_Scale) B_Scale  Bias (Const, Optional)
  \    |    |    /        \      /             |
   \   |    |   /          \    /              |
    \  |    |  /            \  /               |
    MatMulInteger            Mul               |                             (A, B, A_Scale, B_Scale, A_Zero, B_Zero, Bias)
      |                       |                |                                               |
      v                       v                |                                               v
     Cast ------------------>Mul               |          ---->                       MatMulIntegerToFloat
                              |                |                                               |
                              v                |                                               v
                             Add <-------------+                                           (output)
                              |
                              v
                          (output)

 */
Status MatMulIntegerToFloatFusion::ApplyImpl(Graph& graph, bool& modified, int graph_level, const logging::Logger& logger) const {
  GraphViewer graph_viewer(graph);
  const auto& node_topology_list = graph_viewer.GetNodesInTopologicalOrder();
  InlinedVector<NodeIndex> nodes_to_remove;
  InlinedHashSet<NodeIndex> node_indices_to_remove;

  for (auto node_index : node_topology_list) {
    auto* node_ptr = graph.GetNode(node_index);
    if (nullptr == node_ptr)
      continue;  // node was removed

    auto& mul_node = *node_ptr;

    ORT_RETURN_IF_ERROR(Recurse(mul_node, modified, graph_level, logger));
    const bool is_dml_ep = node_ptr->GetExecutionProviderType() == kDmlExecutionProvider;
    if (!graph_utils::IsSupportedOptypeVersionAndDomain(mul_node, "Mul", {7, 13, 14}) ||
        !graph_utils::IsSupportedProvider(mul_node, GetCompatibleExecutionProviders()) ||
        (!is_dml_ep && HasElementDataType(*mul_node.InputDefs()[0], ONNX_NAMESPACE::TensorProto_DataType_FLOAT16))) {
      continue;
    }

    const Node* p_cast_node = graph_utils::FirstParentByType(mul_node, "Cast");
    if (p_cast_node == nullptr) {
      continue;
    }

    const Node* p_matmulinteger_node = graph_utils::FirstParentByType(*p_cast_node, "MatMulInteger");
    if (p_matmulinteger_node == nullptr) {
      continue;
    }

    const Node* p_mul_node_right = graph_utils::FirstParentByType(mul_node, "Mul");
    if (p_mul_node_right == nullptr) {
      continue;
    }

    Node& cast_node = *graph.GetNode(p_cast_node->Index());
    Node& matmulinteger_node = *graph.GetNode(p_matmulinteger_node->Index());
    Node& mul_node_right = *graph.GetNode(p_mul_node_right->Index());

    if (!is_dml_ep &&
        (!BroadcastPreservesOutputShape(*mul_node_right.InputDefs()[0], *cast_node.OutputDefs()[0]) ||
         !BroadcastPreservesOutputShape(*mul_node_right.InputDefs()[1], *cast_node.OutputDefs()[0]))) {
      continue;
    }

    if (node_indices_to_remove.contains(matmulinteger_node.Index()) ||
        node_indices_to_remove.contains(cast_node.Index()) ||
        node_indices_to_remove.contains(mul_node_right.Index()) ||
        node_indices_to_remove.contains(mul_node.Index())) {
      continue;
    }

    // Check Nodes' Edges count and Nodes' outputs are not in Graph output
    if (!optimizer_utils::CheckOutputEdges(graph, cast_node, 1) ||
        !optimizer_utils::CheckOutputEdges(graph, matmulinteger_node, 1) ||
        !optimizer_utils::CheckOutputEdges(graph, mul_node_right, 1)) {
      continue;
    }

    const Node* p_dynamicquantize_node = graph_utils::FirstParentByType(*p_matmulinteger_node, "DynamicQuantizeLinear");

    // Check MatMulInteger Nodes' input is coming from DynamicQuantizeLinear
    // For larger tensors DynamicQuantizeLinear -> MatMulInteger is used to be resource efficient
    // And we have better MatMulInteger Metacommand coverage in DML
    if (is_dml_ep && p_dynamicquantize_node) {
      if (CheckMatMulLargeTensors(matmulinteger_node, cast_node)) {
        continue;
      }
    }

    // Find bias node
    Node* p_add_node = nullptr;
    int idx = 0;
    if (optimizer_utils::CheckOutputEdges(graph, mul_node, 1)) {
      const Node* tmp_add_node = graph_utils::FirstChildByType(mul_node, "Add");
      if (nullptr != tmp_add_node &&
          (is_dml_ep || CanFuseCpuBias(matmulinteger_node.InputDefs()[1]->Shape(), mul_node_right))) {
        // check both "inputs" to find bias, caters for edge case where bias index in InputDefs is not what is expected
        for (idx = 0; idx < 2; ++idx) {
          const NodeArg& candidate = *(tmp_add_node->InputDefs()[idx]);
          if (graph_utils::IsConstantInitializer(graph, candidate.Name(), true) &&
              CheckBiasShape(candidate.Shape()) &&
              (is_dml_ep || BroadcastPreservesOutputShape(candidate, *cast_node.OutputDefs()[0]))) {
            p_add_node = graph.GetNode(tmp_add_node->Index());
            break;
          }
        }
      }
    }

    // DynamicQuantizeLinear outputs are only used by one MatMulInteger,
    // thus it can fused into DynamicQuantizeMatMul
    NodeArg optional_node_arg("", nullptr);
    InlinedVector<NodeArg*> input_defs{
        matmulinteger_node.MutableInputDefs()[0],
        matmulinteger_node.MutableInputDefs()[1],
        mul_node_right.MutableInputDefs()[0],
        mul_node_right.MutableInputDefs()[1],
        &optional_node_arg,
        &optional_node_arg};

    if (p_matmulinteger_node->InputDefs().size() >= 3) {
      // Add zero point of A
      input_defs[4] = matmulinteger_node.MutableInputDefs()[2];

      // Add zero point of B
      if (p_matmulinteger_node->InputDefs().size() >= 4) {
        input_defs[5] = matmulinteger_node.MutableInputDefs()[3];
      }
    }

    if (p_add_node != nullptr) {
      input_defs.push_back(p_add_node->MutableInputDefs()[idx]);
    }

    std::string op_type = "MatMulIntegerToFloat";
    Node& fused_node = graph.AddNode(matmulinteger_node.Name(),
                                     op_type,
                                     "",
                                     input_defs,
                                     p_add_node != nullptr ? p_add_node->MutableOutputDefs() : mul_node.MutableOutputDefs(),
                                     nullptr,
                                     kMSDomain);
    // Assign provider to this new node. Provider should be same as the provider for old node.
    fused_node.SetExecutionProviderType(mul_node.GetExecutionProviderType());

    for (Node* node : {&matmulinteger_node, &cast_node, &mul_node_right, &mul_node}) {
      nodes_to_remove.push_back(node->Index());
      node_indices_to_remove.insert(node->Index());
    }
    if (p_add_node != nullptr) {
      nodes_to_remove.push_back(p_add_node->Index());
      node_indices_to_remove.insert(p_add_node->Index());
    }
  }

  modified = modified || !nodes_to_remove.empty();

  for (const auto node_index : nodes_to_remove) {
    Node* node = graph.GetNode(node_index);
    ORT_ENFORCE(node != nullptr, "Node scheduled for removal was already removed.");
    graph_utils::RemoveNodeOutputEdges(graph, *node);
    graph.RemoveNode(node_index);
  }

  return Status::OK();
}
}  // namespace onnxruntime
