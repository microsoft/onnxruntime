// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <algorithm>
#include <limits>

#include "core/providers/coreml/builders/impl/base_op_builder.h"
#include "core/providers/coreml/builders/impl/builder_utils.h"
#include "core/providers/coreml/builders/model_builder.h"
#include "core/providers/coreml/shape_utils.h"
#include "core/providers/coreml/builders/op_builder_factory.h"
#include "core/providers/shared/utils/utils.h"  // for NodeAttrHelper

namespace onnxruntime::coreml {

class ShapeOpBuilder : public BaseOpBuilder {
  Status AddToModelBuilderImpl(ModelBuilder& model_builder, const Node& node,
                               const logging::Logger& logger) const override;

  bool IsOpSupportedImpl(const Node& node, const OpBuilderInputParams& input_params,
                         const logging::Logger& logger) const override;
  bool HasSupportedInputsImpl(const Node& node, const OpBuilderInputParams& input_params,
                              const logging::Logger& logger) const override;
  bool SupportsMLProgram() const override { return true; }
};

namespace {
bool NeedsSlice(const NodeAttrHelper& helper) {
  return helper.Get("start", int64_t{0}) != 0 ||
         helper.Get("end", std::numeric_limits<int64_t>::max()) != std::numeric_limits<int64_t>::max();
}

// ONNX Shape semantics: negative start/end count from the back, both are clamped to [0, rank],
// and end is exclusive, so end == rank (what torch.onnx emits for x.size(-1)) is valid.
std::pair<int64_t, int64_t> GetShapeSliceRange(const NodeAttrHelper& helper, int64_t rank) {
  auto clamp_to_rank = [rank](int64_t value) {
    return std::clamp<int64_t>(value < 0 ? value + rank : value, 0, rank);
  };
  const int64_t start = clamp_to_rank(helper.Get("start", int64_t{0}));
  const int64_t end = clamp_to_rank(helper.Get("end", rank));
  return {start, end};
}
}  // namespace

Status ShapeOpBuilder::AddToModelBuilderImpl(ModelBuilder& model_builder, const Node& node,
                                             const logging::Logger& /*logger*/) const {
  const auto& input_defs = node.InputDefs();

  if (model_builder.CreateMLProgram()) {
    using namespace CoreML::Specification::MILSpec;
    NodeAttrHelper node_attr_helper{node};

    int32_t output_datatype = ONNX_NAMESPACE::TensorProto_DataType_INT32;
    std::unique_ptr<Operation> op = model_builder.CreateOperation(node, "shape");
    AddOperationInput(*op, "x", input_defs[0]->Name());
    if (NeedsSlice(node_attr_helper)) {
      // IsOpSupportedImpl only accepts a sliced Shape when the input rank is known.
      const int64_t num_dims = input_defs[0]->Shape()->dim_size();
      const auto [start, end] = GetShapeSliceRange(node_attr_helper, num_dims);

      std::string_view layer_input_name_x = model_builder.GetUniqueName(node, "slice_by_size");
      std::vector<int64_t> x0_shape{num_dims};
      AddIntermediateOperationOutput(*op, layer_input_name_x, output_datatype, x0_shape);
      model_builder.AddOperation(std::move(op));

      auto slice_op = model_builder.CreateOperation(node, "slice_by_size");
      AddOperationInput(*slice_op, "x", layer_input_name_x);
      std::vector<int64_t> starts = {start};
      std::vector<int64_t> sizes = {end - start};
      AddOperationInput(*slice_op, "begin", model_builder.AddConstant(slice_op->type(), "begin", starts));
      AddOperationInput(*slice_op, "size", model_builder.AddConstant(slice_op->type(), "size", sizes));
      AddOperationOutput(*slice_op, *node.OutputDefs()[0]);
      model_builder.AddOperation(std::move(slice_op));
    } else {
      AddOperationOutput(*op, *node.OutputDefs()[0]);
      model_builder.AddOperation(std::move(op));
    }
  } else {
    auto layer = model_builder.CreateNNLayer(node);
    layer->mutable_getshape();
    *layer->mutable_input()->Add() = input_defs[0]->Name();
    *layer->mutable_output()->Add() = node.OutputDefs()[0]->Name();
    model_builder.AddLayer(std::move(layer));
  }
  return Status::OK();
}

bool ShapeOpBuilder::IsOpSupportedImpl(const Node& node, const OpBuilderInputParams& input_params,
                                       const logging::Logger& logger) const {
  NodeAttrHelper node_attr_helper{node};
  if (!input_params.create_mlprogram) {
    if (node_attr_helper.HasAttr("end")) {
      LOGS(logger, VERBOSE) << "Shape does not support 'end' attribute";
      return false;
    }

    if (node_attr_helper.Get("start", 0) != 0) {
      LOGS(logger, VERBOSE) << "Shape does not support 'start' attribute with value other than 0";
      return false;
    }
    return true;
  }

  if (!NeedsSlice(node_attr_helper)) {
    return true;
  }

  const auto* tensor_shape = node.InputDefs()[0]->Shape();
  if (tensor_shape == nullptr) {
    LOGS(logger, VERBOSE) << "Shape does not support slicing when tensor_shape is not available";
    return false;
  }

  const auto [start, end] = GetShapeSliceRange(node_attr_helper, tensor_shape->dim_size());
  if (end <= start) {
    LOGS(logger, VERBOSE) << "Shape does not support slicing to an empty output";
    return false;
  }

  return true;
}

bool ShapeOpBuilder::HasSupportedInputsImpl(const Node& node,
                                            [[maybe_unused]] const OpBuilderInputParams& input_params,
                                            const logging::Logger& logger) const {
  // We only check the type of input 0
  const auto& input = *node.InputDefs()[0];

  int32_t input_type;
  if (!GetType(input, input_type, logger)) {
    return false;
  }

  if (input_params.create_mlprogram) {
    if ((input_type == ONNX_NAMESPACE::TensorProto_DataType_INT32 ||
         input_type == ONNX_NAMESPACE::TensorProto_DataType_FLOAT ||
         input_type == ONNX_NAMESPACE::TensorProto_DataType_FLOAT16 ||
         input_type == ONNX_NAMESPACE::TensorProto_DataType_INT64)) {
      return true;
    } else {
      LOGS(logger, VERBOSE) << "[" << node.OpType()
                            << "] Input type: [" << input_type
                            << "] is not supported.";
      return false;
    }
  } else if (input_type != ONNX_NAMESPACE::TensorProto_DataType_FLOAT) {
    LOGS(logger, VERBOSE) << "[" << node.OpType()
                          << "] Input type: [" << input_type
                          << "] is not supported.";
    return false;
  }

  return true;
}

void CreateShapeOpBuilder(const std::string& op_type, OpBuilderRegistrations& op_registrations) {
  op_registrations.builders.push_back(std::make_unique<ShapeOpBuilder>());
  op_registrations.op_builder_map.emplace(op_type, op_registrations.builders.back().get());
}

}  // namespace onnxruntime::coreml
