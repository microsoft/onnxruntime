// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
#include "core/optimizer/initializer.h"
#include "core/optimizer/layer_norm_fusion.h"
#include "core/graph/graph_utils.h"
#include "core/optimizer/utils.h"
#include "float.h"
#include <algorithm>
#include <cstdint>
#include <deque>

using namespace ONNX_NAMESPACE;
using namespace onnxruntime::common;
namespace onnxruntime {

// LayerNorm supports limited data types.
static constexpr std::array<std::string_view, 4> supported_data_types{"tensor(float16)", "tensor(float)", "tensor(double)", "tensor(bfloat16)"};

static bool IsSupportedDataType(const Node& node, int first_n_inputs = -1) {
  int input_index = 0;
  for (const auto& input_arg : node.InputDefs()) {
    if (first_n_inputs != -1 && input_index >= first_n_inputs) {
      return true;
    }
    if (std::find(supported_data_types.begin(), supported_data_types.end(),
                  *(input_arg->Type())) == supported_data_types.end()) {
      return false;
    }
    ++input_index;
  }
  return true;
}

static bool CheckAxesOnReduceMean(std::vector<int64_t>& axes_values, int64_t rank) {
  // axes has be to be consecutive and constains the last dim.
  std::sort(axes_values.begin(), axes_values.end());
  if (axes_values.back() > 0) {
    // if reduce_mean node has input shape [N, C1, C2, C3] and  axes_values = [1, 2], it's invalid.
    // handle axes_values with both positive and negative values.
    if (rank == -1) {
      return false;
    }
    std::transform(axes_values.begin(), axes_values.end(), axes_values.begin(),
                   [rank](int64_t v) { return v >= 0 ? v - rank : v; });
    std::sort(axes_values.begin(), axes_values.end());
  }
  // check if axes are consecutive
  for (size_t i = 1; i < axes_values.size(); i++) {
    if (axes_values[i] != axes_values[i - 1] + 1) {
      axes_values.clear();
      break;
    }
  }

  if (axes_values.empty() || axes_values.back() != -1) {
    // axes_values should contain the last dim.
    return false;
  }
  // ReduceMean before opset 11 accepts out-of-range axes, for example on a scalar.
  return rank == -1 || axes_values.front() >= -rank;
}

// Compares two shape dimensions for provable equality. dim_value() is 0 when a dim only
// carries a dim_param, so symbolic dims must be compared via dim_param() instead.
static bool AreDimsProvablyEqual(const TensorShapeProto::Dimension& a, const TensorShapeProto::Dimension& b) {
  if (a.has_dim_value() && b.has_dim_value()) {
    return a.dim_value() == b.dim_value();
  }
  return a.has_dim_param() && b.has_dim_param() && !a.dim_param().empty() && a.dim_param() == b.dim_param();
}

// Returns true when broadcasting 'shape' against 'reference_shape' may expand the reference
// shape. LayerNormalization preserves the normalized input shape, so a trailing Mul/Add whose
// broadcast could expand it must not be fused. Only a dim of 1 or a dim provably equal to the
// reference dim is known safe: an unproven symbolic or unknown dim may still differ at runtime
// (e.g. scale [2] against input [N] expands under Mul when N == 1, while LayerNormalization
// preserves the input shape and the ORT kernel rejects the mismatched scale).
static bool BroadcastMayExpandShape(const TensorShapeProto& shape, const TensorShapeProto& reference_shape) {
  if (shape.dim_size() > reference_shape.dim_size()) {
    return true;
  }

  const int offset = reference_shape.dim_size() - shape.dim_size();
  for (int i = 0; i < shape.dim_size(); ++i) {
    const auto& dim = shape.dim(i);
    const auto& ref_dim = reference_shape.dim(offset + i);
    if (dim.has_dim_value() && dim.dim_value() == 1) {
      continue;  // 1 broadcasts against any dim without expanding the reference shape.
    }
    if (AreDimsProvablyEqual(dim, ref_dim)) {
      continue;
    }
    // Anything else is unsafe: a concrete mismatch provably changes the shape, and a symbolic
    // or unknown dim that cannot be proven equal may still differ at runtime.
    return true;
  }

  return false;
}

static std::vector<int64_t> GetAxesFromReduceMeanNode(Node& reduce_mean_node, const Graph& graph) {
  const onnxruntime::NodeAttributes& attributes = reduce_mean_node.GetAttributes();
  std::vector<int64_t> axes_values;
  // TODO: modify this codes when opset >= 18 (axes is an input).
  if (attributes.find("axes") != attributes.end()) {
    axes_values = RetrieveValues<int64_t>(attributes.at("axes"));
  } else if (reduce_mean_node.InputDefs().size() == 2) {
    const auto* axes = reduce_mean_node.InputDefs()[1];
    const auto* axes_const = graph.GetConstantInitializer(axes->Name(), true);
    if (axes_const != nullptr) {
      Initializer initializer{graph, *axes_const, graph.ModelPath()};
      auto span_axes = initializer.DataAsSpan<int64_t>();
      axes_values.insert(axes_values.end(), span_axes.begin(), span_axes.end());
    }
  }
  return axes_values;
};

template <typename T>
static bool TryGetScalarInitializer(const Graph& graph, const NodeArg& node_arg, T& value) {
  const auto* tensor_proto = graph_utils::GetConstantInitializer(graph, node_arg.Name());
  if (tensor_proto == nullptr) {
    return false;
  }

  Initializer initializer{graph, *tensor_proto, graph.ModelPath()};
  if (initializer.size() != 1) {
    return false;
  }

  switch (tensor_proto->data_type()) {
    case ONNX_NAMESPACE::TensorProto_DataType_FLOAT:
      value = static_cast<T>(initializer.data<float>()[0]);
      return true;
    case ONNX_NAMESPACE::TensorProto_DataType_FLOAT16:
      value = static_cast<T>(initializer.data<MLFloat16>()[0]);
      return true;
    case ONNX_NAMESPACE::TensorProto_DataType_DOUBLE:
      value = static_cast<T>(initializer.data<double>()[0]);
      return true;
    case ONNX_NAMESPACE::TensorProto_DataType_BFLOAT16:
      value = static_cast<T>(initializer.data<BFloat16>()[0]);
      return true;
    case ONNX_NAMESPACE::TensorProto_DataType_INT8:
      value = static_cast<T>(initializer.data<int8_t>()[0]);
      return true;
    case ONNX_NAMESPACE::TensorProto_DataType_INT16:
      value = static_cast<T>(initializer.data<int16_t>()[0]);
      return true;
    case ONNX_NAMESPACE::TensorProto_DataType_INT32:
      value = static_cast<T>(initializer.data<int32_t>()[0]);
      return true;
    case ONNX_NAMESPACE::TensorProto_DataType_INT64:
      value = static_cast<T>(initializer.data<int64_t>()[0]);
      return true;
    case ONNX_NAMESPACE::TensorProto_DataType_UINT8:
      value = static_cast<T>(initializer.data<uint8_t>()[0]);
      return true;
    case ONNX_NAMESPACE::TensorProto_DataType_UINT16:
      value = static_cast<T>(initializer.data<uint16_t>()[0]);
      return true;
    case ONNX_NAMESPACE::TensorProto_DataType_UINT32:
      value = static_cast<T>(initializer.data<uint32_t>()[0]);
      return true;
    case ONNX_NAMESPACE::TensorProto_DataType_UINT64:
      value = static_cast<T>(initializer.data<uint64_t>()[0]);
      return true;
    default:
      return false;
  }
}

static bool TryGetScalarInitializerOrFloatCastAsDouble(const Graph& graph, const NodeArg& node_arg, double& value) {
  if (TryGetScalarInitializer(graph, node_arg, value)) {
    return true;
  }

  const Node* cast_node = graph.GetProducerNode(node_arg.Name());
  if (cast_node == nullptr ||
      !graph_utils::IsSupportedOptypeVersionAndDomain(*cast_node, "Cast", {9, 13, 19, 21, 23, 24, 25, 28}) ||
      cast_node->InputDefs().empty() || cast_node->InputDefs()[0] == nullptr) {
    return false;
  }

  const auto to_it = cast_node->GetAttributes().find("to");
  float cast_value = 0.0f;
  if (to_it == cast_node->GetAttributes().end() ||
      to_it->second.i() != ONNX_NAMESPACE::TensorProto_DataType_FLOAT ||
      !TryGetScalarInitializer(graph, *cast_node->InputDefs()[0], cast_value)) {
    return false;
  }

  value = static_cast<double>(cast_value);
  return true;
}

static bool IsPowExponentTwo(const Graph& graph, const Node& pow_node) {
  const auto& pow_inputs = pow_node.InputDefs();
  if (pow_inputs.size() < 2 || pow_inputs[1] == nullptr) {
    return false;
  }

  double exponent_value = 0.0;
  if (TryGetScalarInitializer(graph, *pow_inputs[1], exponent_value)) {
    return exponent_value == 2.0;
  }

  const Node* exponent_input_node = graph_utils::GetInputNode(pow_node, 1);
  if (exponent_input_node == nullptr ||
      !graph_utils::IsSupportedOptypeVersionAndDomain(*exponent_input_node, "Cast", {9, 13, 19, 21, 23, 24, 25, 28}) ||
      exponent_input_node->InputDefs().empty() || exponent_input_node->InputDefs()[0] == nullptr) {
    return false;
  }

  return TryGetScalarInitializer(graph, *exponent_input_node->InputDefs()[0], exponent_value) &&
         exponent_value == 2.0;
}

static const NodeArg* GetOtherAddInput(const Node& add_node, const NodeArg& known_input) {
  const auto& add_inputs = add_node.InputDefs();
  if (add_inputs.size() < 2) {
    return nullptr;
  }

  if (add_inputs[0] != nullptr && add_inputs[0]->Name() == known_input.Name()) {
    return add_inputs[1];
  }

  if (add_inputs[1] != nullptr && add_inputs[1]->Name() == known_input.Name()) {
    return add_inputs[0];
  }

  return nullptr;
}

static bool KeepsReducedDims(const Node& reduce_mean_node) {
  const auto* keepdims = graph_utils::GetNodeAttribute(reduce_mean_node, "keepdims");
  return keepdims == nullptr || keepdims->i() == 1;
}

// The output of a Cast may not have an inferred shape yet. It has the shape of the Cast input.
static const ONNX_NAMESPACE::TensorShapeProto* GetShapeThroughCast(const Graph& graph, const NodeArg& arg) {
  if (arg.Shape() != nullptr) {
    return arg.Shape();
  }
  const Node* producer = graph.GetProducerNode(arg.Name());
  const bool is_cast = producer != nullptr && graph_utils::IsSupportedOptypeVersionAndDomain(
                                                  *producer, "Cast", {9, 13, 19, 21, 23, 24, 25, 28});
  return is_cast ? producer->InputDefs()[0]->Shape() : nullptr;
}

// Broadcasting a single-element constant with more dimensions than X raises the output rank. The fused node keeps
// the rank of X, which must not be a scalar.
static bool PreservesRank(const Graph& graph, const NodeArg& constant, const NodeArg& x) {
  const auto* constant_shape = GetShapeThroughCast(graph, constant);
  const auto* x_shape = GetShapeThroughCast(graph, x);
  const int x_rank = x_shape != nullptr ? x_shape->dim_size() : 1;
  return constant_shape != nullptr && x_rank > 0 && constant_shape->dim_size() <= x_rank;
}

/**
Layer Normalization will fuse LayerNormalization into one node :
+---------------------+
|                     |
|                     v
X --> ReduceMean --> Sub --> Pow --> ReduceMean --> Add --> Sqrt --> Div --> Mul --> Add
                      |                                               ^
                      |                                               |
                      +-----------------------------------------------+
It also handles cases of duplicated sub nodes exported from older version of PyTorch :
+---------------------+
|                     v
|          +-------> Sub ---------------------------------------------+
|          |                                                          |
|          |                                                          v
X --> ReduceMean --> Sub --> Pow --> ReduceMean --> Add --> Sqrt --> Div --> Mul --> Add
|                     ^
|                     |
+---------------------+

In recent pytorch, Cast nodes may be inserted before Pow to ensure that both inputs 'base' and 'power' are the same type
due to restriction in older opsets. Therefore, Layer Normalization will also handle the case below :
+---------------------+
|                     |
|                     v
X --> ReduceMean --> Sub --> Cast --> Pow --> ReduceMean --> Add --> Sqrt --> Div --> Mul --> Add
                              |                                                ^
                              |                                                |
                              +------------------------------------------------+
+---------------------+       Cast
|                     |        |
|                     v        v
X --> ReduceMean --> Sub -->  Pow --> ReduceMean --> Add --> Sqrt --> Div --> Mul --> Add
                      |                                                ^
                      |                                                |
                      +------------------------------------------------+

When using Apex O2, a Cast node may be inserted between Div and Mul, Layer Normalization will also handle the case below:
+---------------------+
|                     |
|                     v
X --> ReduceMean --> Sub --> Pow --> ReduceMean --> Add --> Sqrt --> Div --> Cast --> Mul --> Add
                      |                                               ^
                      |                                               |
                      +-----------------------------------------------+

OR

         +---------------------+
         |                     |
         |                     v
X --> Cast --> ReduceMean --> Sub --> Pow --> ReduceMean --> Add --> Sqrt --> Div --> Cast --> Mul --> Add
                               |                                               ^
                               |                                               |
                               +-----------------------------------------------+

Logically since LayerNormalization supports input and scale/bias in different data types, and during the kernel execution,
data are casted to float/double to calculate for precision, so if there is any Cast Ops in the sub-graph, we can remove it.
Such Cast Op can be the input of the sub-graph, or an Cast Op between the Div and Mul nodes.
*/
Status LayerNormFusion::ApplyImpl(Graph& graph, bool& modified, int graph_level, const logging::Logger& logger) const {
  const auto& version_map = graph.DomainToVersionMap();
  const auto& onnx_version = version_map.find(kOnnxDomain);
  // LayerNorm is an official ONNX operator as of opset 17, so we can fuse in level 1 if it is available
  const bool onnx_layernorm_available = (onnx_version != version_map.end() && onnx_version->second >= 17);
  const bool fuse_in_level_1 = onnx_layernorm_available || allow_contrib_op_in_level_1_;

  if ((optimization_level_ == TransformerLevel::Level1 && !fuse_in_level_1) ||
      // The following check assumes that there is a LayerNormFusion instance registered in Level1 that may have
      // already done this fusion, in which case we don't need to do it again.
      (optimization_level_ == TransformerLevel::Level2 && fuse_in_level_1)) {
    return Status::OK();
  }

  const auto compatible_providers = GetCompatibleExecutionProviders();

  GraphViewer graph_viewer(graph);
  const auto& node_topology_list = graph_viewer.GetNodesInTopologicalOrder();
  InlinedVector<std::reference_wrapper<Node>> nodes_to_remove;
  for (auto node_index : node_topology_list) {
    nodes_to_remove.clear();
    auto* p_reduce_mean = graph.GetNode(node_index);
    if (p_reduce_mean == nullptr)
      continue;  // we removed the node as part of an earlier fusion

    Node& reduce_mean_node = *p_reduce_mean;
    ORT_RETURN_IF_ERROR(Recurse(reduce_mean_node, modified, graph_level, logger));

    if (!graph_utils::IsSupportedOptypeVersionAndDomain(reduce_mean_node, "ReduceMean", {1, 11, 13, 18}) ||
        !graph_utils::IsSupportedProvider(reduce_mean_node, GetCompatibleExecutionProviders()) ||
        (reduce_mean_node.GetOutputEdgesCount() != 1 && reduce_mean_node.GetOutputEdgesCount() != 2) ||
        graph.NodeProducesGraphOutput(reduce_mean_node) ||
        !IsSupportedDataType(reduce_mean_node, 1)) {
      continue;
    }
    nodes_to_remove.push_back(reduce_mean_node);

    // Loop through the children of current "ReduceMean" node. See if they match ["Sub"] or ["Sub", "Sub"]
    int subCnt = 0;
    const Node* p_sub_node = nullptr;
    const Node* p_sub_node_dup = nullptr;
    for (auto iter = reduce_mean_node.OutputNodesBegin(); iter != reduce_mean_node.OutputNodesEnd(); ++iter) {
      if ((*iter).OpType().compare("Sub") == 0) {
        if (subCnt == 0) {
          p_sub_node = &(*iter);
        } else {
          p_sub_node_dup = &(*iter);
        }
        subCnt++;
      } else {
        // doesn't match layer norm pattern. break.
        subCnt = -1;
        break;
      }
    }

    if (subCnt != 1 && subCnt != 2) {
      continue;
    }

    Node& sub_node = *graph.GetNode(p_sub_node->Index());
    if (!graph_utils::IsSupportedOptypeVersionAndDomain(sub_node, "Sub", {7, 13, 14}) ||
        sub_node.GetExecutionProviderType() != reduce_mean_node.GetExecutionProviderType() ||
        !IsSupportedDataType(sub_node)) {
      continue;
    }
    nodes_to_remove.push_back(sub_node);

    // Apex O2 pattern specific match starts...
    // Logically since we support input and scale/bias in different data types, those Cast Ops in sub-graph
    // can be removed. This is one possible place a Cast Op can exist, that is the input of the sub-graph.
    // Make sure it consumes by the sub-graph only.
    const NodeArg* p_reduce_mean_input = reduce_mean_node.MutableInputDefs()[0];
    const NodeArg* p_sub_input = nullptr;
    for (NodeArg* node_arg : sub_node.MutableInputDefs()) {
      if (node_arg != reduce_mean_node.MutableOutputDefs()[0]) {
        p_sub_input = node_arg;
        break;
      }
    }

    if (!p_reduce_mean_input || !p_sub_input || p_reduce_mean_input != p_sub_input) {
      continue;
    }

    if (p_sub_node_dup) {
      const NodeArg* p_sub_dup_input = nullptr;
      for (NodeArg* node_arg : graph.GetNode(p_sub_node_dup->Index())->MutableInputDefs()) {
        if (node_arg != reduce_mean_node.MutableOutputDefs()[0]) {
          p_sub_dup_input = node_arg;
          break;
        }
      }
      if (!p_sub_dup_input || p_reduce_mean_input != p_sub_dup_input) {
        continue;
      }
    }

    const Node* p_reduce_mean_input_node = graph_utils::GetInputNode(reduce_mean_node, 0);
    bool has_leading_cast = false;
    if (p_reduce_mean_input_node) {
      Node& reduce_mean_input_node = *graph.GetNode(p_reduce_mean_input_node->Index());
      // If input to the 1st ReduceMean is a Cast, and the Cast has same consumer count as subCnt + 1
      if (graph_utils::IsSupportedOptypeVersionAndDomain(reduce_mean_input_node, "Cast", {9, 13, 19, 21, 23, 24, 25, 28}) &&
          reduce_mean_input_node.GetExecutionProviderType() == reduce_mean_node.GetExecutionProviderType() &&
          optimizer_utils::CheckOutputEdges(graph, reduce_mean_input_node, static_cast<size_t>(subCnt) + 1)) {
        nodes_to_remove.insert(nodes_to_remove.begin(), reduce_mean_input_node);
        has_leading_cast = true;
      }
    }
    // Apex O2 pattern specific match ends...

    // Find the "Div" node after "Sub". It's possible that there is "Cast" node after "Sub" node.
    const Node* p_cast1 = nullptr;
    if (!p_sub_node_dup && sub_node.GetOutputEdgesCount() == 1) {
      Node& cast_node = *graph.GetNode(sub_node.OutputNodesBegin()->Index());
      if (graph_utils::IsSupportedOptypeVersionAndDomain(cast_node, "Cast", {9, 13, 19, 21, 23, 24, 25, 28}) &&
          cast_node.GetExecutionProviderType() == reduce_mean_node.GetExecutionProviderType() &&
          optimizer_utils::CheckOutputEdges(graph, cast_node, 2u) && IsSupportedDataType(cast_node)) {
        p_cast1 = &cast_node;
        nodes_to_remove.push_back(cast_node);
      }
    }

    if (!optimizer_utils::CheckOutputEdges(graph, sub_node, subCnt == 1 && !p_cast1 ? 2u : 1u)) {
      continue;
    }

    const Node* p_div = nullptr;
    p_div = graph_utils::FirstChildByType(p_cast1 ? *p_cast1 : sub_node, "Div");

    // Find the sub_dup node if exist
    if (p_sub_node_dup != nullptr) {
      Node& sub_node_dup = *graph.GetNode(p_sub_node_dup->Index());
      if (!graph_utils::IsSupportedOptypeVersionAndDomain(sub_node_dup, "Sub", {7, 13, 14}) ||
          sub_node_dup.GetExecutionProviderType() != reduce_mean_node.GetExecutionProviderType() ||
          !optimizer_utils::CheckOutputEdges(graph, sub_node, 1) ||
          !IsSupportedDataType(sub_node_dup)) {
        continue;
      }
      nodes_to_remove.push_back(sub_node_dup);
      // Find Div node after the duplicated sub node if it's not found after the first sub node.
      if (p_div == nullptr) {
        p_div = graph_utils::FirstChildByType(sub_node_dup, "Div");
      }
    }

    if (p_div == nullptr) {
      continue;
    }
    Node& div_node = *graph.GetNode(p_div->Index());
    if (!graph_utils::IsSupportedOptypeVersionAndDomain(div_node, "Div", {7, 13, 14}) ||
        div_node.GetExecutionProviderType() != reduce_mean_node.GetExecutionProviderType() ||
        !optimizer_utils::CheckOutputEdges(graph, div_node, 1) ||
        !IsSupportedDataType(div_node)) {
      continue;
    }
    nodes_to_remove.push_back(div_node);

    // Traceback the div node to find sqrt --> div
    const Node* p_sqrt = graph_utils::FirstParentByType(div_node, "Sqrt");
    if (p_sqrt == nullptr) {
      continue;
    }
    Node& sqrt_node = *graph.GetNode(p_sqrt->Index());

    if (!graph_utils::IsSupportedOptypeVersionAndDomain(sqrt_node, "Sqrt", {6, 13}) ||
        sqrt_node.GetExecutionProviderType() != reduce_mean_node.GetExecutionProviderType() ||
        !optimizer_utils::CheckOutputEdges(graph, sqrt_node, 1) ||
        !IsSupportedDataType(sqrt_node) ||
        sqrt_node.GetInputEdgesCount() == 0) {
      continue;
    }
    nodes_to_remove.push_back(sqrt_node);

    // Traceback the sqrt node to find add --> sqrt
    Node& add2_node = *graph.GetNode(sqrt_node.InputNodesBegin()->Index());
    if (!graph_utils::IsSupportedOptypeVersionAndDomain(add2_node, "Add", {7, 13, 14}) ||
        add2_node.GetExecutionProviderType() != reduce_mean_node.GetExecutionProviderType() ||
        !optimizer_utils::CheckOutputEdges(graph, add2_node, 1) ||
        !IsSupportedDataType(add2_node)) {
      continue;
    }
    nodes_to_remove.push_back(add2_node);
    // Traceback the add node to find reduceMean --> add
    const Node* p_reduce_mean2 = nullptr;

    p_reduce_mean2 = graph_utils::FirstParentByType(add2_node, "ReduceMean");
    if (p_reduce_mean2 == nullptr) {
      continue;
    }
    Node& reduce_mean2_node = *graph.GetNode(p_reduce_mean2->Index());
    if (!graph_utils::IsSupportedOptypeVersionAndDomain(reduce_mean2_node, "ReduceMean", {1, 11, 13, 18}) ||
        reduce_mean2_node.GetExecutionProviderType() != reduce_mean_node.GetExecutionProviderType() ||
        !optimizer_utils::CheckOutputEdges(graph, reduce_mean2_node, 1) ||
        !IsSupportedDataType(reduce_mean2_node, 1) ||
        reduce_mean2_node.GetInputEdgesCount() == 0) {
      continue;
    }
    nodes_to_remove.push_back(reduce_mean2_node);

    // Traceback the reduceMean node to find pow --> reduceMean
    Node& pow_node = *graph.GetNode(reduce_mean2_node.InputNodesBegin()->Index());
    if (!graph_utils::IsSupportedOptypeVersionAndDomain(pow_node, "Pow", {7, 12, 13, 15}) ||
        pow_node.GetExecutionProviderType() != reduce_mean_node.GetExecutionProviderType() ||
        !optimizer_utils::CheckOutputEdges(graph, pow_node, 1) ||
        !IsSupportedDataType(pow_node)) {
      continue;
    }
    nodes_to_remove.push_back(pow_node);

    // check if Cast node exists: either between sub and pow, or as second input to pow
    const Node* p_cast2 = graph_utils::FirstParentByType(pow_node, "Cast");
    if (p_cast2 != nullptr && p_cast2 != p_cast1) {
      Node& cast_node = *graph.GetNode(p_cast2->Index());
      if (!graph_utils::IsSupportedOptypeVersionAndDomain(cast_node, "Cast", {9, 13, 19, 21, 23, 24, 25, 28}) ||
          cast_node.GetExecutionProviderType() != reduce_mean_node.GetExecutionProviderType() ||
          !optimizer_utils::CheckOutputEdges(graph, cast_node, 1)) {
        continue;
      }
      nodes_to_remove.push_back(cast_node);
    } else if (!p_cast2) {
      const Node* p_sub2_node = graph_utils::FirstParentByType(pow_node, "Sub");
      if (!p_sub2_node || (p_sub2_node != p_sub_node && p_sub2_node != p_sub_node_dup)) {
        continue;
      }
    }

    // Apex O2 pattern specific match starts...
    // Logically since we support input and scale/bias in different data types, those Cast Ops in sub-graph
    // can be removed. This is one possible place a Cast Op can exist, that is between Div and Mul nodes.
    // div --> mul or div --> cast --> mul
    NodeArg* normalized_output = div_node.MutableOutputDefs()[0];
    Node* next_node = graph.GetNode(div_node.OutputNodesBegin()->Index());
    if (graph_utils::IsSupportedOptypeVersionAndDomain(*next_node, "Cast", {9, 13, 19, 21, 23, 24, 25, 28}) &&
        optimizer_utils::CheckOutputEdges(graph, *next_node, 1)) {
      nodes_to_remove.push_back(*next_node);
      normalized_output = next_node->MutableOutputDefs()[0];
      next_node = graph.GetNode(next_node->OutputNodesBegin()->Index());
    }
    // Apex O2 pattern specific match ends...

    Node& mul_node = *next_node;
    if (!graph_utils::IsSupportedOptypeVersionAndDomain(mul_node, "Mul", {7, 13, 14}) ||
        mul_node.GetExecutionProviderType() != reduce_mean_node.GetExecutionProviderType() ||
        !optimizer_utils::CheckOutputEdges(graph, mul_node, 1) ||
        !IsSupportedDataType(mul_node)) {
      continue;
    }
    nodes_to_remove.push_back(mul_node);

    // mul --> add
    // Need not check output edges of last node since they will be moved to fused node.
    Node& last_add_node = *graph.GetNode(mul_node.OutputNodesBegin()->Index());
    if (!graph_utils::IsSupportedOptypeVersionAndDomain(last_add_node, "Add", {7, 13, 14}) ||
        last_add_node.GetExecutionProviderType() != reduce_mean_node.GetExecutionProviderType() ||
        !IsSupportedDataType(last_add_node)) {
      continue;
    }
    nodes_to_remove.push_back(last_add_node);

    // get axes attributes

    auto axes_values = GetAxesFromReduceMeanNode(reduce_mean_node, graph);
    auto axes2_values = GetAxesFromReduceMeanNode(reduce_mean2_node, graph);

    // empty axes means reduce over all axes, which is not supported on layer-norm
    if (axes_values.empty() || axes2_values.empty()) {
      continue;
    }

    const auto* input_shape = GetShapeThroughCast(graph, *reduce_mean_node.InputDefs()[0]);
    auto rank = input_shape ? input_shape->dim().size() : -1;
    if (!CheckAxesOnReduceMean(axes_values, rank) ||
        !CheckAxesOnReduceMean(axes2_values, rank) ||
        axes_values != axes2_values) {
      continue;
    }

    // The unfused graph can return an empty tensor, but LayerNormalization rejects
    // a zero-sized normalized extent. Do not count symbolic dimensions as zero.
    if (input_shape != nullptr &&
        std::any_of(axes_values.begin(), axes_values.end(), [input_shape, rank](int64_t axis) {
          const auto& dim = input_shape->dim(static_cast<int>(axis + rank));
          return dim.has_dim_value() && dim.dim_value() == 0;
        })) {
      continue;
    }

#ifdef ENABLE_TRAINING_CORE
#else
    // scale as 1D
    if (axes_values.size() != 1) {
      continue;
    }
#endif

    // Get the inputs for the new LayerNormalization node.
    // scale and bias could be multi-dims; we only support it for training at the moment
    // because SkipLayerNorm kernel, for example, has dependency on single dim size.
    // Select scale and bias by graph connectivity (the Mul/Add input that is not the
    // normalized data path) rather than by rank alone: rank alone can pick the wrong
    // operand when both Mul inputs share the rank (e.g. rank-1 input with Mul(scale, div_out))
    // and cannot detect expanding broadcasts.
    NodeArg* scale = nullptr;
    for (NodeArg* input : mul_node.MutableInputDefs()) {
      if (input->Name() != normalized_output->Name()) {
        scale = input;
        break;
      }
    }

    NodeArg* bias = nullptr;
    NodeArg* mul_output = mul_node.MutableOutputDefs()[0];
    for (NodeArg* input : last_add_node.MutableInputDefs()) {
      if (input->Name() != mul_output->Name()) {
        bias = input;
        break;
      }
    }

    if (scale == nullptr || scale->Shape() == nullptr || bias == nullptr || bias->Shape() == nullptr) {
      continue;
    }

    if (scale->Shape()->dim_size() != static_cast<int>(axes_values.size()) ||
        bias->Shape()->dim_size() != static_cast<int>(axes_values.size())) {
      continue;
    }

    // Scale and bias must have the same shape. Compare symbolic dims via dim_param():
    // dim_value() is 0 for a dim that only has a dim_param, so a plain dim_value()
    // comparison would wrongly treat different symbolic dims as equal.
    bool same_dim = true;
    for (int i = 0; i < scale->Shape()->dim_size(); i++) {
      if (!AreDimsProvablyEqual(scale->Shape()->dim(i), bias->Shape()->dim(i))) {
        same_dim = false;
        break;
      }
    }
    if (!same_dim) {
      continue;
    }

    NodeArg* x_input = has_leading_cast ? graph.GetNode(p_reduce_mean_input_node->Index())->MutableInputDefs()[0]
                                        : reduce_mean_node.MutableInputDefs()[0];

    // LayerNormalization preserves the normalized input shape, so the trailing Mul/Add
    // broadcast must not expand it. Reject unless every scale/bias dim is 1 or provably equal
    // to the input dim: an unproven symbolic or unknown dim may still expand at runtime.
    if (x_input->Shape() != nullptr &&
        (BroadcastMayExpandShape(*scale->Shape(), *x_input->Shape()) ||
         BroadcastMayExpandShape(*bias->Shape(), *x_input->Shape()))) {
      continue;
    }

    // CPU doesn't support fp16
    if (reduce_mean_node.GetExecutionProviderType() == kCpuExecutionProvider &&
        x_input->TypeAsProto()->tensor_type().elem_type() == ONNX_NAMESPACE::TensorProto_DataType_FLOAT16) {
      continue;
    }

    const NodeArg* epsilon_input = GetOtherAddInput(add2_node, *reduce_mean2_node.MutableOutputDefs()[0]);
    double epsilon = 0.0;
    if (epsilon_input == nullptr ||
        !TryGetScalarInitializerOrFloatCastAsDouble(graph, *epsilon_input, epsilon) ||
        static_cast<double>(static_cast<float>(epsilon)) != epsilon) {
      continue;
    }

    InlinedVector<NodeArg*> layer_norm_input_defs{x_input, scale, bias};
    Node& layer_norm_node = graph.AddNode(graph.GenerateNodeName(mul_node.Name() + "/LayerNormFusion/"),
                                          "LayerNormalization",
                                          "fused LayerNorm subgraphs ",
                                          layer_norm_input_defs,
                                          {}, mul_node, nullptr, kOnnxDomain);
    layer_norm_node.AddAttribute("epsilon", static_cast<float>(epsilon));

    // The axis definition of layer_norm is ranging from axis to the last dim
    layer_norm_node.AddAttribute("axis", static_cast<int64_t>(axes_values[0]));

    // Set stash_type to double if any input is double, default value if float.
    if (x_input->TypeAsProto()->tensor_type().elem_type() == ONNX_NAMESPACE::TensorProto_DataType_DOUBLE ||
        scale->TypeAsProto()->tensor_type().elem_type() == ONNX_NAMESPACE::TensorProto_DataType_DOUBLE) {
      layer_norm_node.AddAttribute("stash_type", static_cast<int64_t>(ONNX_NAMESPACE::TensorProto_DataType_DOUBLE));
    }

    // Assign provider to this new node. Provider should be same as the provider for old node.
    layer_norm_node.SetExecutionProviderType(reduce_mean_node.GetExecutionProviderType());

    // move input edges to add (first in list) across to the layer_norm_node.
    // move output definitions and output edges from mul_node (last in list) to layer_norm_node.
    // remove all the other nodes.
    graph_utils::FinalizeNodeFusion(graph, nodes_to_remove, layer_norm_node);

#ifdef ENABLE_TRAINING_CORE
    // add two extra output defs, so we have 3 output defs that match what gradient builder expected
    layer_norm_node.MutableOutputDefs().push_back(&graph.GetOrCreateNodeArg(graph.GenerateNodeArgName("saved_mean"), nullptr));
    layer_norm_node.MutableOutputDefs().push_back(&graph.GetOrCreateNodeArg(graph.GenerateNodeArgName("saved_inv_std_var"), nullptr));
#endif

    modified = true;
  }
  return Status::OK();
}

/**
Layer Normalization will fuse LayerNormalization into one node :

X --> Pow --> ReduceMean --> Add --> Sqrt --> Div --> Mul
|                                              ^
|                                              |
+----------------------------------------------+
Additional FP16 patterns supported:

X --> Cast1 --> Pow --> ReduceMean --> Add --> Sqrt --> Div --> Cast2 --> Mul
        |                                               ^                  ^
        |                                               |                  |
        +-----------------------------------------------+                Scale

Since SimplifiedLayerNormalization supports input and scale in different data types,
and during the kernel execution, data are casted to float/double to calculate for precision,
so we can fuse it to a single SimplifiedLayerNormalization, the output type is same as Scale.
This results in the graph:

X ------> SimplifiedLayerNormalization
              ^
Scale --------|
*/
Status SimplifiedLayerNormFusion::ApplyImpl(Graph& graph, bool& modified, int graph_level,
                                            const logging::Logger& logger) const {
  GraphViewer graph_viewer(graph);
  const auto& node_topology_list = graph_viewer.GetNodesInTopologicalOrder();
  InlinedVector<std::reference_wrapper<Node>> nodes_to_remove;
  for (auto node_index : node_topology_list) {
    nodes_to_remove.clear();
    auto* p_pow = graph.GetNode(node_index);
    if (p_pow == nullptr) continue;  // we removed the node as part of an earlier fusion

    Node& pow_node = *p_pow;
    ORT_RETURN_IF_ERROR(Recurse(pow_node, modified, graph_level, logger));

    // Only the Pow base/output type must be supported by SimplifiedLayerNormalization. The exponent can
    // be an integer scalar 2 per the Pow schema and is validated separately.
    if (!graph_utils::IsSupportedOptypeVersionAndDomain(pow_node, "Pow", {7, 12, 13, 15}) ||
        !graph_utils::IsSupportedProvider(pow_node, GetCompatibleExecutionProviders()) ||
        !optimizer_utils::CheckOutputEdges(graph, pow_node, 1) || graph.NodeProducesGraphOutput(pow_node) ||
        !IsSupportedDataType(pow_node, 1) || !IsPowExponentTwo(graph, pow_node)) {
      continue;
    }
    nodes_to_remove.push_back(pow_node);

    const Node* p_reduce_mean = nullptr;

    p_reduce_mean = graph_utils::FirstChildByType(pow_node, "ReduceMean");
    if (p_reduce_mean == nullptr) {
      continue;
    }
    Node& reduce_mean_node = *graph.GetNode(p_reduce_mean->Index());
    if (!graph_utils::IsSupportedOptypeVersionAndDomain(reduce_mean_node, "ReduceMean", {1, 11, 13, 18}) ||
        reduce_mean_node.GetExecutionProviderType() != pow_node.GetExecutionProviderType() ||
        !optimizer_utils::CheckOutputEdges(graph, reduce_mean_node, 1) || !IsSupportedDataType(reduce_mean_node, 1) ||
        !KeepsReducedDims(reduce_mean_node) || reduce_mean_node.GetInputEdgesCount() == 0) {
      continue;
    }
    nodes_to_remove.push_back(reduce_mean_node);

    const Node* p_add = graph_utils::FirstChildByType(reduce_mean_node, "Add");
    if (p_add == nullptr) {
      continue;
    }
    Node& add_node = *graph.GetNode(p_add->Index());
    if (!graph_utils::IsSupportedOptypeVersionAndDomain(add_node, "Add", {7, 13, 14}) ||
        add_node.GetExecutionProviderType() != pow_node.GetExecutionProviderType() ||
        !optimizer_utils::CheckOutputEdges(graph, add_node, 1) || !IsSupportedDataType(add_node)) {
      continue;
    }
    nodes_to_remove.push_back(add_node);

    const NodeArg* epsilon_input = GetOtherAddInput(add_node, *reduce_mean_node.MutableOutputDefs()[0]);
    if (epsilon_input == nullptr) {
      continue;
    }

    const Node* p_sqrt = graph_utils::FirstChildByType(add_node, "Sqrt");
    if (p_sqrt == nullptr) {
      continue;
    }
    Node& sqrt_node = *graph.GetNode(p_sqrt->Index());

    if (!graph_utils::IsSupportedOptypeVersionAndDomain(sqrt_node, "Sqrt", {6, 13}) ||
        sqrt_node.GetExecutionProviderType() != pow_node.GetExecutionProviderType() ||
        !optimizer_utils::CheckOutputEdges(graph, sqrt_node, 1) || !IsSupportedDataType(sqrt_node) ||
        sqrt_node.GetInputEdgesCount() == 0) {
      continue;
    }
    nodes_to_remove.push_back(sqrt_node);

    const Node* p_div = graph_utils::FirstChildByType(sqrt_node, "Div");
    if (p_div == nullptr) {
      continue;
    }
    Node& div_node = *graph.GetNode(p_div->Index());
    if (!graph_utils::IsSupportedOptypeVersionAndDomain(div_node, "Div", {7, 13, 14}) ||
        div_node.GetExecutionProviderType() != pow_node.GetExecutionProviderType() ||
        !optimizer_utils::CheckOutputEdges(graph, div_node, 1) || !IsSupportedDataType(div_node)) {
      continue;
    }
    nodes_to_remove.push_back(div_node);

    // Check Div and Pow has same input, and if this input is a Cast, we can also remove it.
    const NodeArg* p_div_input = div_node.MutableInputDefs()[0];
    const NodeArg* p_pow_input = pow_node.MutableInputDefs()[0];
    if (!p_pow_input || !p_div_input || p_div_input != p_pow_input) {
      continue;
    }

    // There are only 4 possible cases (x=Pow->ReduceMean->Add->Sqrt->Div and cannot on fp16 type, y=Mul):
    // 1. Cast(to:float)->x->Cast(to:fp16)->y : SimplifiedLayerNorm(T:fp16,V:fp16)
    // 2. Cast(to:float)->x->y : SimplifiedLayerNorm(T:fp16,V:float)
    // 3. x->Cast(to:fp16)->y : SimplifiedLayerNorm(T:float,V:fp16)
    // 4. x->y : SimplifiedLayerNorm(T:float,V:float)
    // They all work for GPU EP.
    // For CPU EP, we have only SimplifiedlayerNorm(T:float,V:float) implementation, so only #4 works. We made an
    // exception here, since pre-training optimization happens without device assignment. skip_device_check_ is the
    // flag to disable device check intent only for pre-training optimization.
    // For #1 and #2, if we treat the entry Cast as a normal node, meaning has_leading_cast is false, then for #2,
    // we can still fuse it to "Cast(to:float)->SimplifiedlayerNorm(T:float,V:float)" (same as applying #4 to the x->y
    // after Cast), so the condition for CPU EP to fuse or not is always setting has_leading_cast to false and checking
    // if there is a Cast between x and y. Having Cast between means cannot fuse.
    const Node* p_pow_input_node = graph_utils::GetInputNode(pow_node, 0);
    // WebGPU follows the CPU rule: its fp16 kernel narrows inv_std_dev, so folding the Casts could overflow.
    bool has_leading_cast = false;
    bool is_gpu_ep = pow_node.GetExecutionProviderType() == kCudaExecutionProvider || skip_device_check_;
    if (is_gpu_ep && p_pow_input_node) {
      Node& pow_input_node = *graph.GetNode(p_pow_input_node->Index());
      // If input to Pow is a Cast, and the Cast has 2 consumers only (Pow, Div)
      if (graph_utils::IsSupportedOptypeVersionAndDomain(pow_input_node, "Cast", {9, 13, 19, 21, 23, 24, 25, 28}) &&
          pow_input_node.GetExecutionProviderType() == pow_node.GetExecutionProviderType() &&
          optimizer_utils::CheckOutputEdges(graph, pow_input_node, 2)) {
        nodes_to_remove.insert(nodes_to_remove.begin(), pow_input_node);
        has_leading_cast = true;
      }
    }

    // div --> mul or div --> cast --> mul
    const NodeArg* normalized_output = div_node.OutputDefs()[0];
    Node* next_node = graph.GetNode(div_node.OutputNodesBegin()->Index());
    if (graph_utils::IsSupportedOptypeVersionAndDomain(*next_node, "Cast", {9, 13, 19, 21, 23, 24, 25, 28}) &&
        optimizer_utils::CheckOutputEdges(graph, *next_node, 1)) {
      if (!is_gpu_ep) continue;
      nodes_to_remove.push_back(*next_node);
      normalized_output = next_node->OutputDefs()[0];
      next_node = graph.GetNode(next_node->OutputNodesBegin()->Index());
    }

    Node& mul_node = *next_node;
    if (!graph_utils::IsSupportedOptypeVersionAndDomain(mul_node, "Mul", {7, 13, 14}) ||
        mul_node.GetExecutionProviderType() != pow_node.GetExecutionProviderType() || !IsSupportedDataType(mul_node)) {
      continue;
    }
    nodes_to_remove.push_back(mul_node);

    // get axes attributes
    std::vector<int64_t> axes_values = GetAxesFromReduceMeanNode(reduce_mean_node, graph);

    if (axes_values.empty()) {
      continue;
    }

    auto rmean_input_shape = reduce_mean_node.MutableInputDefs()[0]->Shape();
    auto rank = rmean_input_shape ? rmean_input_shape->dim().size() : -1;
    if (!CheckAxesOnReduceMean(axes_values, rank)) {
      continue;
    }

    const NodeArg& x_arg = *pow_node.InputDefs()[0];
    if (!PreservesRank(graph, *pow_node.InputDefs()[1], x_arg) || !PreservesRank(graph, *epsilon_input, x_arg)) {
      continue;
    }

#ifdef ENABLE_TRAINING_CORE
#else
    // scale as 1D
    if (axes_values.size() != 1) {
      continue;
    }
#endif

    // The unfused graph can return an empty tensor, but SimplifiedLayerNormalization rejects
    // a zero-sized normalized extent. Do not count symbolic dimensions as zero.
    if (rmean_input_shape != nullptr &&
        std::any_of(axes_values.begin(), axes_values.end(), [rmean_input_shape, rank](int64_t axis) {
          const auto& dim = rmean_input_shape->dim(static_cast<int>(axis + rank));
          return dim.has_dim_value() && dim.dim_value() == 0;
        })) {
      continue;
    }

    // Get the inputs for the new LayerNormalization node.
    // scale and bias could be multi-dims; we only support it for training at the moment
    // because SkipLayerNorm kernel, for example, has dependency on single dim size
    NodeArg* scale = nullptr;
    for (size_t i = 0; i < mul_node.MutableInputDefs().size(); i++) {
      // For rank-one X, both Mul operands are 1D. Exclude the matched normalization output.
      if (mul_node.MutableInputDefs()[i] == normalized_output) {
        continue;
      }
      if (mul_node.MutableInputDefs()[i]->Shape() == nullptr) {
        continue;
      }
#ifdef ENABLE_TRAINING_CORE
      if (axes_values.empty() ||
          mul_node.MutableInputDefs()[i]->Shape()->dim_size() == static_cast<int>(axes_values.size())) {
        scale = mul_node.MutableInputDefs()[i];
      }
#else
      // Scale must be 1d.
      if (mul_node.MutableInputDefs()[i]->Shape()->dim_size() == 1) {
        scale = mul_node.MutableInputDefs()[i];
      }
#endif
    }

    if (scale == nullptr) {
      continue;
    }

    NodeArg* x_input = has_leading_cast ? graph.GetNode(p_pow_input_node->Index())->MutableInputDefs()[0]
                                        : pow_node.MutableInputDefs()[0];

    if (pow_node.GetExecutionProviderType() == kWebGpuExecutionProvider) {
#ifdef ENABLE_TRAINING_CORE
      // Training builds also match multi-axis scales, which the checks below do not cover.
      continue;
#else
      const auto* x_type = x_input->TypeAsProto();
      const auto* scale_type = scale->TypeAsProto();
      if (x_type == nullptr || scale_type == nullptr || !x_type->has_tensor_type() ||
          !scale_type->has_tensor_type()) {
        continue;
      }
      const auto element_type = x_type->tensor_type().elem_type();
      // Downstream quantized fusions require X and scale to have the same type.
      if ((element_type != ONNX_NAMESPACE::TensorProto_DataType_FLOAT &&
           element_type != ONNX_NAMESPACE::TensorProto_DataType_FLOAT16) ||
          element_type != scale_type->tensor_type().elem_type()) {
        continue;
      }
      const auto* x_shape = GetShapeThroughCast(graph, *x_input);
      const auto* scale_shape = scale->Shape();
      if (x_shape == nullptr || x_shape->dim_size() == 0 || scale_shape == nullptr ||
          scale_shape->dim_size() != 1) {
        continue;
      }
      const auto& last_dim = x_shape->dim(x_shape->dim_size() - 1);
      const auto& scale_dim = scale_shape->dim(0);
      // The WebGPU kernel requires the full normalized suffix, not a broadcast scale.
      if (!last_dim.has_dim_value() || !scale_dim.has_dim_value() ||
          last_dim.dim_value() != scale_dim.dim_value()) {
        continue;
      }
#endif
    }

    // CPU doesn't support fp16
    if (reduce_mean_node.GetExecutionProviderType() == kCpuExecutionProvider &&
        x_input->TypeAsProto()->tensor_type().elem_type() == ONNX_NAMESPACE::TensorProto_DataType_FLOAT16) {
      continue;
    }

    double epsilon = 0.0;
    if (!TryGetScalarInitializerOrFloatCastAsDouble(graph, *epsilon_input, epsilon) ||
        static_cast<double>(static_cast<float>(epsilon)) != epsilon) {
      continue;
    }

    InlinedVector<NodeArg*> layer_norm_input_defs{x_input, scale};
    Node& layer_norm_node =
        graph.AddNode(graph.GenerateNodeName(mul_node.Name() + "/SimplifiedLayerNormFusion/"), "SimplifiedLayerNormalization",
                      "fused LayerNorm subgraphs ", layer_norm_input_defs, {}, mul_node, nullptr, kOnnxDomain);
    layer_norm_node.AddAttribute("epsilon", static_cast<float>(epsilon));

    // Set stash_type to double if any input is double, default value if float.
    if (x_input->TypeAsProto()->tensor_type().elem_type() == ONNX_NAMESPACE::TensorProto_DataType_DOUBLE ||
        scale->TypeAsProto()->tensor_type().elem_type() == ONNX_NAMESPACE::TensorProto_DataType_DOUBLE) {
      layer_norm_node.AddAttribute("stash_type", static_cast<int64_t>(ONNX_NAMESPACE::TensorProto_DataType_DOUBLE));
    }

    layer_norm_node.AddAttribute("axis", static_cast<int64_t>(axes_values[0]));

    // Assign provider to this new node. Provider should be same as the provider for old node.
    layer_norm_node.SetExecutionProviderType(reduce_mean_node.GetExecutionProviderType());

    // FinalizeNodeFusion moves every input edge of the first node by NodeArg name. Disconnect inputs
    // that the replacement does not use, such as a Pow exponent produced by a mixed-precision Cast.
    // Keep track of their producers so they can be removed if this fusion makes them dead.
    InlinedHashSet<NodeIndex> unused_input_node_indices;
    // Pow may follow a leading Cast and not be the first node finalized. Track its exponent producer
    // explicitly because removing Pow will disconnect that edge without moving it to the replacement.
    if (const Node* pow_exponent_input_node = graph_utils::GetInputNode(pow_node, 1)) {
      unused_input_node_indices.insert(pow_exponent_input_node->Index());
    }

    const auto first_node_input_edges = graph_utils::GraphEdge::GetNodeInputEdges(nodes_to_remove.front().get());
    for (const auto& input_edge : first_node_input_edges) {
      const bool is_replacement_input =
          std::any_of(layer_norm_input_defs.cbegin(), layer_norm_input_defs.cend(),
                      [&input_edge](const NodeArg* input) { return input->Name() == input_edge.arg_name; });
      if (!is_replacement_input) {
        unused_input_node_indices.insert(input_edge.src_node);
        graph.RemoveEdge(input_edge.src_node, input_edge.dst_node,
                         input_edge.src_arg_index, input_edge.dst_arg_index);
      }
    }

    // move input edges from the first node in nodes_to_remove to layer_norm_node.
    // move output definitions and output edges from mul_node (last in list) to layer_norm_node.
    // remove all the other nodes.
    graph_utils::FinalizeNodeFusion(graph, nodes_to_remove, layer_norm_node);

    // Remove unused input producers and any newly dead upstream nodes only after their final consumer is
    // fused. A producer can be shared by multiple matched subgraphs, so it must remain while it still has users.
    for (const NodeIndex unused_input_node_index : unused_input_node_indices) {
      Node* unused_input_node = graph.GetNode(unused_input_node_index);
      if (unused_input_node != nullptr && unused_input_node->GetOutputEdgesCount() == 0 &&
          !graph.NodeProducesGraphOutput(*unused_input_node)) {
        graph_utils::RemoveNodesWithOneOutputBottomUp(graph, *unused_input_node);
      }
    }

#ifdef ENABLE_TRAINING_CORE
    // add one extra output def, so we have 2 output defs that match what gradient builder expected
    layer_norm_node.MutableOutputDefs().push_back(
        &graph.GetOrCreateNodeArg(graph.GenerateNodeArgName("saved_inv_std_var"), nullptr));
#endif

    modified = true;
  }
  return Status::OK();
}

}  // namespace onnxruntime
