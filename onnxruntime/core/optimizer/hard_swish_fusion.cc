// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "core/optimizer/hard_swish_fusion.h"

#include <array>
#include <cmath>

#include "core/graph/graph_utils.h"
#include "core/optimizer/initializer.h"
#include "core/optimizer/utils.h"

namespace onnxruntime {
namespace {

Node* SingleConsumer(Graph& graph, const Node& node) {
  if (node.GetOutputEdgesCount() != 1 || graph.NodeProducesGraphOutput(node)) {
    return nullptr;
  }
  return graph.GetNode(node.OutputNodesBegin()->Index());
}

const NodeArg* OtherInput(const Node& node, const NodeArg& input) {
  if (node.InputDefs().size() != 2) {
    return nullptr;
  }
  if (node.InputDefs()[0] == &input) {
    return node.InputDefs()[1];
  }
  if (node.InputDefs()[1] == &input) {
    return node.InputDefs()[0];
  }
  return nullptr;
}

bool IsMul(const Node& node) {
  return graph_utils::IsSupportedOptypeVersionAndDomain(node, "Mul", {7, 13, 14});
}

bool IsConstantValue(const Graph& graph, const NodeArg& arg, float expected) {
  const auto* tensor = graph_utils::GetConstantInitializer(graph, arg.Name());
  if (!tensor) {
    return false;
  }
  for (auto dim : tensor->dims()) {
    if (dim != 1) {
      return false;
    }
  }
  Initializer value(graph, *tensor, graph.ModelPath());
  // Exporters also represent scalar broadcasts as tensors with shape [1, 1, ...].
  if (value.size() != 1) {
    return false;
  }
  if (value.data_type() == ONNX_NAMESPACE::TensorProto_DataType_FLOAT) {
    return value.data<float>()[0] == expected;
  }
  if (value.data_type() == ONNX_NAMESPACE::TensorProto_DataType_FLOAT16) {
    return value.data<MLFloat16>()[0].val == MLFloat16(expected).val;
  }
  return false;
}

bool IsScale(const Graph& graph, const Node& node, const NodeArg& input) {
  if (IsMul(node)) {
    const auto* scale = OtherInput(node, input);
    return scale && IsConstantValue(graph, *scale, 1.0f / 6.0f);
  }
  return graph_utils::IsSupportedOptypeVersionAndDomain(node, "Div", {7, 13, 14}) &&
         node.InputDefs()[0] == &input &&
         IsConstantValue(graph, *node.InputDefs()[1], 6.0f);
}

}  // namespace

Status HardSwishFusion::ApplyImpl(Graph& graph, bool& modified, int graph_level,
                                  const logging::Logger& logger) const {
  const auto& versions = graph.DomainToVersionMap();
  const auto onnx_version = versions.find(kOnnxDomain);
  if (onnx_version == versions.end() || onnx_version->second < 14) {
    return Status::OK();
  }

  GraphViewer graph_viewer(graph);
  for (auto index : graph_viewer.GetNodesInTopologicalOrder()) {
    auto* add = graph.GetNode(index);
    if (!add) {
      continue;
    }
    ORT_RETURN_IF_ERROR(Recurse(*add, modified, graph_level, logger));

    static constexpr std::array supported_types{"tensor(float)", "tensor(float16)"};
    if (!graph_utils::IsSupportedOptypeVersionAndDomain(*add, "Add", {7, 13, 14}) ||
        !graph_utils::IsSupportedProvider(*add, GetCompatibleExecutionProviders()) ||
        !optimizer_utils::IsSupportedDataType(*add, supported_types)) {
      continue;
    }

    NodeArg* input = nullptr;
    for (size_t i = 0; i < 2; ++i) {
      if (IsConstantValue(graph, *add->InputDefs()[i], 3.0f)) {
        input = add->MutableInputDefs()[1 - i];
        break;
      }
    }
    if (!input) {
      continue;
    }

    auto* clip = SingleConsumer(graph, *add);
    float min, max;
    if (!clip || !graph_utils::IsSupportedOptypeVersionAndDomain(*clip, "Clip", {11, 12, 13}) ||
        clip->InputDefs()[0] != add->OutputDefs()[0] ||
        !optimizer_utils::GetClipConstantMinMax(graph, *clip, min, max) || min != 0.0f || std::signbit(min) || max != 6.0f) {
      continue;
    }

    auto* first_mul = SingleConsumer(graph, *clip);
    auto* last_mul = first_mul ? SingleConsumer(graph, *first_mul) : nullptr;
    if (!last_mul) {
      continue;
    }

    // Keep the scale before the final product: (x * clip) / 6 can overflow before division.
    if (!IsScale(graph, *first_mul, *clip->OutputDefs()[0]) ||
        !IsMul(*last_mul) || OtherInput(*last_mul, *first_mul->OutputDefs()[0]) != input) {
      continue;
    }

    const auto& provider = add->GetExecutionProviderType();
    if (clip->GetExecutionProviderType() != provider || first_mul->GetExecutionProviderType() != provider ||
        last_mul->GetExecutionProviderType() != provider) {
      continue;
    }

    // A [1] constant can promote a scalar input to rank one. HardSwish must preserve that shape.
    const auto* input_shape = input->Shape();
    const auto* output_shape = last_mul->OutputDefs()[0]->Shape();
    if (!input_shape || !output_shape || input_shape->dim_size() != output_shape->dim_size()) {
      continue;
    }

    Node& hard_swish = graph.AddNode(graph.GenerateNodeName("HardSwishFusion"), "HardSwish",
                                     "fused HardSwish", {input}, last_mul->MutableOutputDefs());
    hard_swish.SetExecutionProviderType(provider);
    graph_utils::FinalizeNodeFusion(graph, {*add, *clip, *first_mul, *last_mul}, hard_swish);
    modified = true;
  }
  return Status::OK();
}

}  // namespace onnxruntime
