// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "core/optimizer/initializer.h"
#include "core/optimizer/gelu_fusion.h"
#include "core/optimizer/utils.h"
#include "core/graph/graph_utils.h"
#include "float.h"
#include <deque>
#include <numbers>
#include <string_view>

using namespace ONNX_NAMESPACE;
using namespace onnxruntime::common;
namespace onnxruntime {

// Gelu supports limited data types.
static std::vector<std::string> supported_data_types{"tensor(float16)", "tensor(float)", "tensor(double)"};

static bool IsSupportedDataType(const Node& node) {
  for (const auto& input_arg : node.InputDefs()) {
    if (std::find(supported_data_types.begin(), supported_data_types.end(),
                  *(input_arg->Type())) == supported_data_types.end()) {
      return false;
    }
  }
  return true;
}

static bool IsSupportedCpuGeluTargetDataType(const Node& node, std::string_view target_domain) {
  const auto& provider_type = node.GetExecutionProviderType();
  // Level 1 runs before partitioning, so an empty provider cannot be treated as CPU.
  // Keep those graphs eligible for providers such as CUDA that support additional dtypes.
  if (provider_type != kCpuExecutionProvider) {
    return true;
  }

  const auto* input_type = node.InputDefs()[0]->Type();
  if (input_type == nullptr) {
    return false;
  }

  // com.microsoft.Gelu(1) has a CPU kernel only for float. The official ONNX Gelu(20)
  // CPU kernel also supports float16.
  if (target_domain == kMSDomain) {
    return *input_type == "tensor(float)";
  }

  if (target_domain == kOnnxDomain) {
    return *input_type == "tensor(float)" || *input_type == "tensor(float16)";
  }

  return true;
}
/*
     This function fuses subgraph like the following into one Gelu node.
     Subgraph pattern 1:
                   +-------Mul(0.5)---------------------+
                   |                                    |
                   |                                    v
                [root] --> Div -----> Erf  --> Add --> Mul ==>
                          (B=1.4142...)        (1)

      Subgraph pattern 2:
                   +------------------------------------+
                   |                                    |
                   |                                    v
                [root] --> Div -----> Erf  --> Add --> Mul -->Mul ==>
                          (B=1.4142...)        (1)            (0.5)

      Subgraph pattern 3 (same ops as pattern 2, Mul operand order reversed):
                   +------------------------------------+
                   |                                    |
                   |                                    v
                [root] --> Div -----> Erf  --> Add --> Mul -->Mul ==>
                          (B=1.4142...)        (1)     (0.5)

       After Fusion:
                [root]--> Gelu ==>
*/
Status GeluFusion::ApplyImpl(Graph& graph, bool& modified, int graph_level, const logging::Logger& logger) const {
  const auto& version_map = graph.DomainToVersionMap();
  const auto& onnx_version = version_map.find(kOnnxDomain);
  // Gelu is an official ONNX operator as of opset 20, so we can fuse in level 1 if it is available
  const bool onnx_gelu_available = (onnx_version != version_map.end() && onnx_version->second >= 20);
  const bool fuse_in_level_1 = onnx_gelu_available || allow_contrib_op_in_level_1_;
  const auto op_domain = fuse_in_level_1 && onnx_gelu_available ? kOnnxDomain : kMSDomain;

  if ((optimization_level_ == TransformerLevel::Level1 && !fuse_in_level_1) ||
      // The following check assumes that there is a GeluFusion instance registered in Level1 that may have
      // already done this fusion, in which case we don't need to do it again.
      (optimization_level_ == TransformerLevel::Level2 && fuse_in_level_1)) {
    return Status::OK();
  }

  const auto compatible_providers = GetCompatibleExecutionProviders();

  GraphViewer graph_viewer(graph);
  const auto& node_topology_list = graph_viewer.GetNodesInTopologicalOrder();

  for (auto node_index : node_topology_list) {
    auto* p_div = graph.GetNode(node_index);
    if (p_div == nullptr)
      continue;  // we removed the node as part of an earlier fusion

    Node& div = *p_div;
    ORT_RETURN_IF_ERROR(Recurse(div, modified, graph_level, logger));

    if (!graph_utils::IsSupportedOptypeVersionAndDomain(div, "Div", {7, 13, 14}) ||
        !graph_utils::IsSupportedProvider(div, GetCompatibleExecutionProviders()) ||
        !optimizer_utils::CheckOutputEdges(graph, div, 1) ||
        !IsSupportedDataType(div) ||
        !IsSupportedCpuGeluTargetDataType(div, op_domain)) {
      continue;
    }

    // Check second input is sqrt(2)
    // Some Bert model uses this approximation of SQRT2 in the Gelu function
    float approximated_sqrt_two = 1.4142099618911743f;
    if (!optimizer_utils::IsInitializerWithExpectedValue(graph, *(div.InputDefs()[1]), approximated_sqrt_two, true) &&
        !optimizer_utils::IsInitializerWithExpectedValue(graph, *(div.InputDefs()[1]), std::numbers::sqrt2_v<float>, true)) {
      continue;
    }

    Node& erf_node = *graph.GetNode(div.OutputNodesBegin()->Index());
    if (!graph_utils::IsSupportedOptypeVersionAndDomain(erf_node, "Erf", {9, 13}) ||
        erf_node.GetExecutionProviderType() != div.GetExecutionProviderType() ||
        !optimizer_utils::CheckOutputEdges(graph, erf_node, 1) ||
        !IsSupportedDataType(erf_node)) {
      continue;
    }

    Node& add_node = *graph.GetNode(erf_node.OutputNodesBegin()->Index());
    if (!graph_utils::IsSupportedOptypeVersionAndDomain(add_node, "Add", {7, 13, 14}) ||
        add_node.GetExecutionProviderType() != div.GetExecutionProviderType() ||
        !optimizer_utils::CheckOutputEdges(graph, add_node, 1) ||
        !IsSupportedDataType(add_node)) {
      continue;
    }

    // Check the other input node (e.g. not the Erf) is 1.0f.
    bool is_erf_first_input = (add_node.InputDefs()[0]->Name() == erf_node.MutableOutputDefs()[0]->Name());
    const auto& add_const_input_arg = add_node.InputDefs()[is_erf_first_input ? 1 : 0];
    if (!optimizer_utils::IsInitializerWithExpectedValue(graph, *add_const_input_arg, 1.0f, true)) {
      continue;
    }

    Node& mul_node = *graph.GetNode(add_node.OutputNodesBegin()->Index());
    // note: output edges count doesn't matter as the new Gelu node will produce outputs with the same names
    if (!graph_utils::IsSupportedOptypeVersionAndDomain(mul_node, "Mul", {7, 13, 14}) ||
        mul_node.GetExecutionProviderType() != div.GetExecutionProviderType() ||
        !IsSupportedDataType(mul_node)) {
      continue;
    }

    bool is_pattern_1 = true;
    const Node* p_mul2_node = graph_utils::FirstParentByType(mul_node, "Mul");
    // A Mul that produces the GELU input, e.g. x = Mul(a, b) feeding both the Div and the Mul
    // below, is not the Mul(0.5) of pattern 1. Treating it as one makes the root lookup fail and
    // drops the fusion instead of falling through to pattern 2.
    if (p_mul2_node != nullptr && p_mul2_node->OutputDefs()[0]->Name() == div.InputDefs()[0]->Name()) {
      p_mul2_node = nullptr;
    }
    if (p_mul2_node != nullptr) {
      // Match subgraph pattern 1
      Node& mul2_node = *graph.GetNode(p_mul2_node->Index());
      if (!graph_utils::IsSupportedOptypeVersionAndDomain(mul2_node, "Mul", {7, 13, 14}) ||
          mul2_node.GetExecutionProviderType() != div.GetExecutionProviderType() ||
          !optimizer_utils::CheckOutputEdges(graph, mul2_node, 1) ||
          !IsSupportedDataType(mul2_node)) {
        continue;
      }

      // One input of mul2_node shall be the subgraph input
      auto root_index = optimizer_utils::IndexOfNodeInput(*p_mul2_node, *div.InputDefs()[0]);
      if (root_index < 0)
        continue;

      // Check the other input node is 0.5f.
      int mul_const_input_index = (root_index == 0 ? 1 : 0);

      const auto& mul_const_input_arg = mul2_node.InputDefs()[mul_const_input_index];
      if (!optimizer_utils::IsInitializerWithExpectedValue(graph, *mul_const_input_arg, 0.5f, true)) {
        continue;
      }
    } else {
      is_pattern_1 = false;

      // Match subgraph pattern 2 or pattern 3. Both are Add -> Mul -> Mul, where one Mul
      // multiplies by root and the other by 0.5; they differ only in which comes first.
      // Multiplication commutes, so both orderings compute the same Gelu value, but this
      // matcher is structural and needs an explicit branch for each order.
      if (!optimizer_utils::CheckOutputEdges(graph, mul_node, 1)) {
        continue;
      }

      // Does this first Mul (mul_node) multiply by root directly? That's pattern 2.
      // Either way, p_second_mul_node ends up as whichever Mul is topologically last —
      // its output becomes the fused Gelu node's output.
      auto root_index = optimizer_utils::IndexOfNodeInput(mul_node, *div.InputDefs()[0]);
      Node* p_second_mul_node = nullptr;
      Node* p_half_mul_node = nullptr;  // whichever Mul multiplies by 0.5 (for the value check below)

      if (root_index >= 0) {
        // Pattern 2: Add -> Mul(root, ·) -> Mul(0.5, ·). mul_node is the root-multiply
        // (first); its sole consumer is the 0.5-multiply (second/last).
        Node& next_mul_node = *graph.GetNode(mul_node.OutputNodesBegin()->Index());
        if (!graph_utils::IsSupportedOptypeVersionAndDomain(next_mul_node, "Mul", {7, 13, 14}) ||
            next_mul_node.GetExecutionProviderType() != div.GetExecutionProviderType() ||
            !IsSupportedDataType(next_mul_node)) {
          continue;
        }
        p_second_mul_node = &next_mul_node;
        p_half_mul_node = &next_mul_node;
      } else {
        // Pattern 3: Add -> Mul(0.5, ·) -> Mul(root, ·). mul_node is the 0.5-multiply
        // (first); its sole consumer must be the root-multiply (second/last).
        Node* p_next_mul = graph.GetNode(mul_node.OutputNodesBegin()->Index());
        if (p_next_mul == nullptr ||
            !graph_utils::IsSupportedOptypeVersionAndDomain(*p_next_mul, "Mul", {7, 13, 14}) ||
            p_next_mul->GetExecutionProviderType() != div.GetExecutionProviderType() ||
            !IsSupportedDataType(*p_next_mul)) {
          continue;
        }

        auto root_index_pattern_3 = optimizer_utils::IndexOfNodeInput(*p_next_mul, *div.InputDefs()[0]);
        if (root_index_pattern_3 < 0)
          continue;

        p_second_mul_node = p_next_mul;
        p_half_mul_node = &mul_node;
      }

      // Check that one input of the 0.5-multiply node is the 0.5f constant (don't assume
      // which index — its other input is whichever tensor flows in from the other Mul/Add).
      bool found_half_const = false;
      for (int idx = 0; idx < 2; ++idx) {
        if (optimizer_utils::IsInitializerWithExpectedValue(graph, *(p_half_mul_node->InputDefs()[idx]), 0.5f, true)) {
          found_half_const = true;
          break;
        }
      }
      if (!found_half_const) {
        continue;
      }

      p_mul2_node = p_second_mul_node;
    }

    const std::array gelu_input_defs{div.MutableInputDefs()[0]};
    Node& gelu_node = graph.AddNode(graph.GenerateNodeName("Gelu"),
                                    "Gelu",
                                    "fused Gelu subgraphs ",
                                    gelu_input_defs,
                                    {}, div, nullptr, op_domain);

    // Assign provider to this new node. Provider should be same as the provider for old node.
    gelu_node.SetExecutionProviderType(div.GetExecutionProviderType());

    // move input edges to div (first in list) across to the gelu_node.
    // move output definitions and output edges from mul_node (last in list) to gelu_node.
    // remove all the other nodes.
    Node& mul2 = *graph.GetNode(p_mul2_node->Index());
    if (is_pattern_1) {
      graph_utils::FinalizeNodeFusion(graph, {div, erf_node, add_node, mul2, mul_node}, gelu_node);
    } else {
      graph_utils::FinalizeNodeFusion(graph, {div, erf_node, add_node, mul_node, mul2}, gelu_node);
    }

    modified = true;
  }

  return Status::OK();
}
}  // namespace onnxruntime
