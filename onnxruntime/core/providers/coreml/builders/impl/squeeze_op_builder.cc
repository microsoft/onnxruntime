// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "core/framework/tensorprotoutils.h"
#include "core/providers/common.h"
#include "core/providers/coreml/builders/impl/base_op_builder.h"
#include "core/providers/coreml/builders/impl/builder_utils.h"
#include "core/providers/coreml/builders/model_builder.h"
#include "core/providers/coreml/builders/op_builder_factory.h"
#include "core/providers/coreml/shape_utils.h"
#include "core/providers/shared/utils/utils.h"
#include "core/optimizer/initializer.h"
#include "core/providers/cpu/tensor/unsqueeze.h"

#ifdef __APPLE__
#include <TargetConditionals.h>
#endif

namespace onnxruntime {
namespace coreml {

class SqueezeOpBuilder : public BaseOpBuilder {
  void AddInitializersToSkip(ModelBuilder& model_builder, const Node& node) const override;

  Status AddToModelBuilderImpl(ModelBuilder& model_builder, const Node& node,
                               const logging::Logger& logger) const override;

  bool IsOpSupportedImpl(const Node& node, const OpBuilderInputParams& input_params,
                         const logging::Logger& logger) const override;
  bool SupportsMLProgram() const override { return true; }

  // SqueezeOpBuilder handles both Squeeze and Unsqueeze; both are shape-only.
  bool IsTrivial(const Node& /*node*/) const override { return true; }
};

namespace {
void GetAxes(ModelBuilder& model_builder, const Node& node, TensorShapeVector& axes) {
  // Squeeze opset 13 use input as axes
  if (node.SinceVersion() > 12) {
    // If axes is not provided, return an empty axes as default to squeeze all
    if (node.InputDefs().size() > 1) {
      const auto& axes_tensor = *model_builder.GetConstantInitializer(node.InputDefs()[1]->Name());
      const Initializer unpacked_tensor(model_builder.GetGraphViewer().GetGraph(), axes_tensor,
                                        model_builder.GetGraphViewer().ModelPath());
      // 'axes' may be 0-D (a single axis), so take the element count from the data, not dims()[0].
      auto raw_axes = unpacked_tensor.DataAsSpan<int64_t>();
      axes.assign(raw_axes.begin(), raw_axes.end());
    }
  } else {
    NodeAttrHelper helper(node);
    auto axes_attr = helper.Get("axes", std::vector<int64_t>());
    axes.assign(axes_attr.begin(), axes_attr.end());
  }
}
}  // namespace

void SqueezeOpBuilder::AddInitializersToSkip(ModelBuilder& model_builder, const Node& node) const {
  if (node.SinceVersion() > 12 && node.InputDefs().size() > 1) {
    model_builder.AddInitializerToSkip(node.InputDefs()[1]->Name());
  }
}

void HandleUnsqueezeScalarInput(ModelBuilder& model_builder,
                                const Node& node, const logging::Logger& logger) {
  const auto& input_defs(node.InputDefs());
  TensorShapeVector axes;
  GetAxes(model_builder, node, axes);

  std::vector<int64_t> input_shape;
  GetShape(*input_defs[0], input_shape, logger);
  auto op = model_builder.CreateOperation(node, "reshape");
  AddOperationInput(*op, "x", input_defs[0]->Name());
  TensorShapeVector output_shape = UnsqueezeBase::ComputeOutputShape(TensorShape(input_shape), axes);
  AddOperationInput(*op, "shape", model_builder.AddConstant(op->type(), "shape", AsSpan(output_shape)));
  AddOperationOutput(*op, *node.OutputDefs()[0]);
  model_builder.AddOperation(std::move(op));
}

Status SqueezeOpBuilder::AddToModelBuilderImpl(ModelBuilder& model_builder,
                                               const Node& node,
                                               [[maybe_unused]] const logging::Logger& logger) const {
  std::unique_ptr<COREML_SPEC::NeuralNetworkLayer> layer = model_builder.CreateNNLayer(node);
  auto* coreml_squeeze = layer->mutable_squeeze();
  TensorShapeVector axes;
  GetAxes(model_builder, node, axes);

  const auto& input_defs(node.InputDefs());
  if (model_builder.CreateMLProgram()) {
    using namespace CoreML::Specification::MILSpec;

    // MLProgram does not support scalar values -- we convert the scalars to 1D tensors.
    // So there is a bug when we attempt to unsqueeze what is a
    // scalar value in the ONNX graph to a 1D tensor.
    if (node.OpType() == "Unsqueeze" && input_defs[0]->Shape()->dim_size() < 2) {
      HandleUnsqueezeScalarInput(model_builder, node, logger);
      return Status::OK();
    }

    std::string_view coreml_op_type = node.OpType() == "Squeeze" ? "squeeze" : "expand_dims";
    std::unique_ptr<Operation> op = model_builder.CreateOperation(node, coreml_op_type);
    AddOperationInput(*op, "x", input_defs[0]->Name());

    if (!axes.empty()) {
      // coreml supports negative axes
      AddOperationInput(*op, "axes", model_builder.AddConstant(op->type(), "axes", AsSpan(axes)));
    }
    AddOperationOutput(*op, *node.OutputDefs()[0]);
    model_builder.AddOperation(std::move(op));
  } else {
    if (axes.empty()) {
      coreml_squeeze->set_squeezeall(true);
    } else {
      *coreml_squeeze->mutable_axes() = {axes.cbegin(), axes.cend()};
      coreml_squeeze->set_squeezeall(false);
    }

    *layer->mutable_input()->Add() = node.InputDefs()[0]->Name();
    *layer->mutable_output()->Add() = node.OutputDefs()[0]->Name();

    model_builder.AddLayer(std::move(layer));
  }
  return Status::OK();
}

bool SqueezeOpBuilder::IsOpSupportedImpl(const Node& node, const OpBuilderInputParams& input_params,
                                         const logging::Logger& logger) const {
  // Squeeze opset 13 uses input 1 as axes, if we have input 1 then it needs to be an initializer
  const auto& input_defs = node.InputDefs();
  if (node.SinceVersion() > 12 && input_defs.size() > 1) {
    const auto& axes_name = input_defs[1]->Name();
    if (!input_params.graph_viewer.GetConstantInitializer(axes_name)) {
      LOGS(logger, VERBOSE) << "Input axes must be known";
      return false;
    }
  }

  if (node.OpType() == "Unsqueeze") {
    if (!input_params.create_mlprogram) {
      return false;
    }

    int64_t num_of_new_dims = 0;
    if (node.SinceVersion() > 12) {
      // A 0-D 'axes' initializer holds one axis. torch.onnx emits it for the repeat_kv Unsqueeze in GQA attention.
      const auto* axes_tensor = input_params.graph_viewer.GetConstantInitializer(input_defs[1]->Name());
      num_of_new_dims = axes_tensor->dims_size() == 0 ? 1 : axes_tensor->dims(0);
    } else {
      NodeAttrHelper helper(node);
      auto axes = helper.Get("axes", std::vector<int64_t>());
      num_of_new_dims = static_cast<int64_t>(axes.size());
    }

    std::vector<int64_t> input_shape;
    if (!GetShape(*input_defs[0], input_shape, logger) || input_shape.size() + num_of_new_dims > 5) {
      LOGS(logger, VERBOSE) << "Unsqueeze to output shape with > 5 dimensions is not supported";
      return false;
    }
  }
  return true;
}

void CreateSqueezeOpBuilder(const std::string& op_type, OpBuilderRegistrations& op_registrations) {
  op_registrations.builders.push_back(std::make_unique<SqueezeOpBuilder>());
  op_registrations.op_builder_map.emplace(op_type, op_registrations.builders.back().get());
}

}  // namespace coreml
}  // namespace onnxruntime
