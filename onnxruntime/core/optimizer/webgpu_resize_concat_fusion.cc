// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "core/optimizer/webgpu_resize_concat_fusion.h"

#include <array>
#include <cmath>
#include <limits>
#include <string_view>
#include <vector>

#include "core/graph/graph_utils.h"
#include "core/graph/node_attr_utils.h"
#include "core/optimizer/initializer.h"
#include "core/optimizer/utils.h"

namespace onnxruntime {
namespace {

bool IsSupportedCoordinateMode(std::string_view mode) {
  return mode == "half_pixel" || mode == "asymmetric" || mode == "pytorch_half_pixel" ||
         mode == "tf_half_pixel_for_nn" || mode == "align_corners" || mode == "tf_crop_and_resize" ||
         mode == "half_pixel_symmetric";
}

bool IsSupportedNearestMode(std::string_view mode) {
  return mode == "round_prefer_floor" || mode == "round_prefer_ceil" || mode == "floor" ||
         mode == "ceil" || mode == "simple";
}

int32_t GetTensorElemType(const NodeArg& arg) {
  const auto* type = arg.TypeAsProto();
  if (type == nullptr || !type->has_tensor_type() || !type->tensor_type().has_elem_type()) {
    return -1;
  }
  return type->tensor_type().elem_type();
}

bool GetShape4(const NodeArg& arg, std::array<int64_t, 4>& shape, std::array<bool, 4>& known) {
  const auto* proto = arg.Shape();
  if (proto == nullptr || proto->dim_size() != 4) {
    return false;
  }
  for (int i = 0; i < 4; ++i) {
    const auto& dim = proto->dim(i);
    if (utils::HasDimValue(dim)) {
      if (dim.dim_value() < 0) {
        return false;
      }
      shape[static_cast<size_t>(i)] = dim.dim_value();
      known[static_cast<size_t>(i)] = true;
    } else {
      known[static_cast<size_t>(i)] = false;
    }
  }
  return true;
}

std::string GetStringAttr(const Node& node, const char* name, const char* default_value) {
  const auto* attr = graph_utils::GetNodeAttribute(node, name);
  return attr == nullptr ? default_value : attr->s();
}

bool GetPowerOfTwoShift(float scale, int64_t& shift) {
  if (!(std::isfinite(scale) && scale >= 1.0f) || std::floor(scale) != scale ||
      static_cast<double>(scale) > 1073741824.0) {
    return false;
  }
  uint32_t value = static_cast<uint32_t>(scale);
  if ((value & (value - 1)) != 0) {
    return false;
  }
  shift = 0;
  while (value > 1) {
    value >>= 1;
    ++shift;
  }
  return true;
}

bool AttrIntsEqual(const Node& node, const char* name, std::initializer_list<int64_t> expected) {
  const auto* attr = graph_utils::GetNodeAttribute(node, name);
  if (attr == nullptr || attr->ints_size() != static_cast<int>(expected.size())) {
    return false;
  }
  int i = 0;
  for (int64_t value : expected) {
    if (attr->ints(i++) != value) {
      return false;
    }
  }
  return true;
}

bool KnownDimsConflict(const std::array<int64_t, 4>& a, const std::array<bool, 4>& a_known,
                       const std::array<int64_t, 4>& b, const std::array<bool, 4>& b_known, int axis) {
  return a_known[axis] && b_known[axis] && a[axis] != b[axis];
}



uint64_t StorageBufferSegments(const NodeArg& arg, uint64_t max_binding_size) {
  const int32_t elem_type = GetTensorElemType(arg);
  const uint64_t element_size =
      elem_type == ONNX_NAMESPACE::TensorProto_DataType_FLOAT
          ? sizeof(float)
          : (elem_type == ONNX_NAMESPACE::TensorProto_DataType_FLOAT16 ? sizeof(uint16_t) : 0);
  if (element_size == 0 || max_binding_size == 0) {
    return 1;
  }
  std::array<int64_t, 4> shape{};
  std::array<bool, 4> known{};
  if (!GetShape4(arg, shape, known)) {
    return 1;
  }
  uint64_t elements = 1;
  for (size_t i = 0; i < shape.size(); ++i) {
    if (!known[i]) {
      return max_binding_size == WebGpuResizeConcatFusion::kDefaultMaxStorageBufferBindingSize
                 ? 1
                 : std::numeric_limits<uint64_t>::max() / 16;
    }
    if (shape[i] == 0) {
      return 0;
    }
    if (shape[i] < 0 || elements > std::numeric_limits<uint64_t>::max() / static_cast<uint64_t>(shape[i])) {
      return std::numeric_limits<uint64_t>::max() / 16;
    }
    elements *= static_cast<uint64_t>(shape[i]);
  }
  const uint64_t bytes = elements * element_size;
  return bytes <= max_binding_size ? 1 : (bytes + max_binding_size - 1) / max_binding_size;
}

}  // namespace

Status WebGpuResizeConcatFusion::ApplyImpl(Graph& graph, bool& modified, int graph_level,
                                           const logging::Logger& logger) const {
  GraphViewer viewer(graph);
  for (auto index : viewer.GetNodesInTopologicalOrder()) {
    auto* node = graph.GetNode(index);
    if (node == nullptr) {
      continue;
    }
    ORT_RETURN_IF_ERROR(Recurse(*node, modified, graph_level, logger));

    auto* resize = node;
    if (resize->Domain() != kOnnxDomain || resize->OpType() != "Resize" || resize->SinceVersion() < 11 ||
        resize->GetExecutionProviderType() != kWebGpuExecutionProvider ||
        !optimizer_utils::CheckOutputEdges(graph, *resize, 1) || graph.NodeProducesGraphOutput(*resize)) {
      continue;
    }

    const auto& resize_inputs = resize->InputDefs();
    if (resize_inputs.size() < 3 || resize_inputs[0] == nullptr || resize_inputs[1] == nullptr ||
        resize_inputs[2] == nullptr || resize_inputs[2]->Name().empty() ||
        (resize_inputs.size() > 3 && resize_inputs[3] != nullptr && !resize_inputs[3]->Name().empty())) {
      continue;
    }

    const std::string mode = GetStringAttr(*resize, "mode", "nearest");
    if (mode != "nearest") {
      continue;
    }
    const auto* axes_attr = graph_utils::GetNodeAttribute(*resize, "axes");
    if (axes_attr != nullptr && axes_attr->ints_size() != 0) {
      continue;
    }
    const auto* antialias_attr = graph_utils::GetNodeAttribute(*resize, "antialias");
    if (antialias_attr != nullptr && antialias_attr->i() != 0) {
      continue;
    }
    const std::string keep_aspect_ratio_policy =
        GetStringAttr(*resize, "keep_aspect_ratio_policy", "stretch");
    if (keep_aspect_ratio_policy != "stretch") {
      continue;
    }
    const std::string coordinate_mode =
        GetStringAttr(*resize, "coordinate_transformation_mode", "half_pixel");
    const std::string nearest_mode = GetStringAttr(*resize, "nearest_mode", "round_prefer_floor");
    if (!IsSupportedCoordinateMode(coordinate_mode) || !IsSupportedNearestMode(nearest_mode)) {
      continue;
    }
    const auto* extrapolation_attr = graph_utils::GetNodeAttribute(*resize, "extrapolation_value");
    const float extrapolation_value = extrapolation_attr == nullptr ? 0.0f : extrapolation_attr->f();

    if (!resize_inputs[1]->Name().empty()) {
      const auto* roi_proto = graph_utils::GetConstantInitializer(graph, resize_inputs[1]->Name(), true);
      if (roi_proto == nullptr || roi_proto->data_type() != ONNX_NAMESPACE::TensorProto_DataType_FLOAT ||
          roi_proto->dims_size() != 1 || (roi_proto->dims(0) != 0 && roi_proto->dims(0) != 8)) {
        continue;
      }
    }

    const auto* scales_proto = graph_utils::GetConstantInitializer(graph, resize_inputs[2]->Name(), true);
    if (scales_proto == nullptr || scales_proto->data_type() != ONNX_NAMESPACE::TensorProto_DataType_FLOAT ||
        scales_proto->dims_size() != 1 || scales_proto->dims(0) != 4) {
      continue;
    }
    const Initializer scales(graph, *scales_proto, graph.ModelPath());
    const auto scales_data = scales.DataAsSpan<float>();
    if (scales_data[0] != 1.0f || scales_data[3] != 1.0f ||
        !(std::isfinite(scales_data[1]) && scales_data[1] > 0.0f) ||
        !(std::isfinite(scales_data[2]) && scales_data[2] > 0.0f)) {
      continue;
    }

    const auto* concat = &*resize->OutputNodesBegin();
    if (concat == nullptr || concat->Domain() != kOnnxDomain || concat->OpType() != "Concat" ||
        concat->SinceVersion() < 4 || concat->GetExecutionProviderType() != kWebGpuExecutionProvider) {
      continue;
    }
    const auto& concat_inputs = concat->InputDefs();
    if (concat_inputs.size() < 2 || concat->OutputDefs().empty() || concat->OutputDefs()[0] == nullptr) {
      continue;
    }
    const auto* axis_attr = graph_utils::GetNodeAttribute(*concat, "axis");
    if (axis_attr == nullptr || (axis_attr->i() != 3 && axis_attr->i() != -1)) {
      continue;
    }

    const int32_t x_type = GetTensorElemType(*resize_inputs[0]);
    if (x_type != ONNX_NAMESPACE::TensorProto_DataType_FLOAT &&
        x_type != ONNX_NAMESPACE::TensorProto_DataType_FLOAT16) {
      continue;
    }

    size_t resize_input_index = concat_inputs.size();
    std::vector<const NodeArg*> skip_args;
    skip_args.reserve(concat_inputs.size() - 1);
    bool concat_inputs_valid = true;
    for (size_t i = 0; i < concat_inputs.size(); ++i) {
      if (concat_inputs[i] == nullptr || concat_inputs[i]->Name().empty()) {
        concat_inputs_valid = false;
        break;
      }
      if (concat_inputs[i]->Name() == resize->OutputDefs()[0]->Name()) {
        if (resize_input_index != concat_inputs.size()) {
          concat_inputs_valid = false;
          break;
        }
        resize_input_index = i;
      } else {
        if (GetTensorElemType(*concat_inputs[i]) != x_type) {
          concat_inputs_valid = false;
          break;
        }
        skip_args.push_back(concat_inputs[i]);
      }
    }
    if (!concat_inputs_valid || resize_input_index == concat_inputs.size() || skip_args.empty()) {
      continue;
    }

    std::array<int64_t, 4> x_shape{};
    std::array<bool, 4> x_known{};
    std::array<int64_t, 4> resized_shape{};
    std::array<bool, 4> resized_known{};
    if (!GetShape4(*resize_inputs[0], x_shape, x_known) ||
        !GetShape4(*resize->OutputDefs()[0], resized_shape, resized_known)) {
      continue;
    }
    if ((x_known[0] && x_shape[0] <= 0) || (x_known[3] && x_shape[3] <= 0) ||
        (resized_known[0] && resized_shape[0] <= 0) ||
        (resized_known[3] && resized_shape[3] <= 0) ||
        KnownDimsConflict(x_shape, x_known, resized_shape, resized_known, 0) ||
        KnownDimsConflict(x_shape, x_known, resized_shape, resized_known, 3)) {
      continue;
    }
    bool shapes_valid = true;
    for (const NodeArg* skip_arg : skip_args) {
      std::array<int64_t, 4> skip_shape{};
      std::array<bool, 4> skip_known{};
      if (!GetShape4(*skip_arg, skip_shape, skip_known) ||
          (skip_known[0] && skip_shape[0] <= 0) || (skip_known[3] && skip_shape[3] < 0) ||
          KnownDimsConflict(x_shape, x_known, skip_shape, skip_known, 0) ||
          KnownDimsConflict(resized_shape, resized_known, skip_shape, skip_known, 0)) {
        shapes_valid = false;
        break;
      }
      for (int axis : {1, 2}) {
        const int64_t scale_num = axis == 1 ? 1 : 2;
        const int64_t expected = x_known[axis]
                                     ? static_cast<int64_t>(
                                           std::floor(scales_data[scale_num] *
                                                      static_cast<float>(x_shape[axis])))
                                     : 0;
        if ((x_known[axis] && resized_known[axis] && resized_shape[axis] != expected) ||
            (x_known[axis] && skip_known[axis] && skip_shape[axis] != expected) ||
            (resized_known[axis] && skip_known[axis] && resized_shape[axis] != skip_shape[axis])) {
          shapes_valid = false;
          break;
        }
      }
      if (!shapes_valid) {
        break;
      }
    }
    if (!shapes_valid) {
      continue;
    }

    const uint64_t output_bindings =
        StorageBufferSegments(*concat->OutputDefs()[0], max_storage_buffer_binding_size_);
    if (output_bindings + StorageBufferSegments(*resize_inputs[0], max_storage_buffer_binding_size_) >
        max_storage_buffers_per_shader_stage_) {
      continue;
    }
    bool skip_bindings_fit = true;
    for (const NodeArg* skip_arg : skip_args) {
      if (output_bindings + StorageBufferSegments(*skip_arg, max_storage_buffer_binding_size_) >
          max_storage_buffers_per_shader_stage_) {
        skip_bindings_fit = false;
        break;
      }
    }
    if (!skip_bindings_fit) {
      continue;
    }

    NodeArg* x = const_cast<NodeArg*>(resize_inputs[0]);
    NodeArg* roi = const_cast<NodeArg*>(resize_inputs[1]);
    NodeArg* scale_arg = const_cast<NodeArg*>(resize_inputs[2]);
    NodeArg* output = const_cast<NodeArg*>(concat->OutputDefs()[0]);

    const auto resize_input_edges = graph_utils::GraphEdge::GetNodeInputEdges(*resize);
    const auto concat_input_edges = graph_utils::GraphEdge::GetNodeInputEdges(*concat);
    const auto concat_output_edges = graph_utils::GraphEdge::GetNodeOutputEdges(*concat);
    const std::string resize_name = resize->Name();
    const std::string concat_name = concat->Name();
    const NodeIndex resize_index = resize->Index();
    const NodeIndex concat_index = concat->Index();

    NodeAttributes attrs;
    utils::SetNodeAttribute(utils::MakeAttribute("coordinate_transformation_mode", coordinate_mode), attrs);
    utils::SetNodeAttribute(utils::MakeAttribute("nearest_mode", nearest_mode), attrs);
    utils::SetNodeAttribute(utils::MakeAttribute("extrapolation_value", extrapolation_value), attrs);
    utils::SetNodeAttribute(utils::MakeAttribute("resize_input_index", static_cast<int64_t>(resize_input_index)), attrs);

    graph_utils::RemoveNodeOutputEdges(graph, *resize);
    graph_utils::RemoveNodeOutputEdges(graph, const_cast<Node&>(*concat));
    graph.RemoveNode(resize_index);
    graph.RemoveNode(concat_index);

    InlinedVector<NodeArg*> inputs{x, roi, scale_arg};
    inputs.reserve(3 + skip_args.size());
    for (const NodeArg* skip_arg : skip_args) {
      inputs.push_back(const_cast<NodeArg*>(skip_arg));
    }
    Node& fused = graph.AddNode(graph.GenerateNodeName("ResizeConcat"), "ResizeConcat",
                                "fused nearest-neighbor Resize and channel Concat",
                                inputs, {output}, &attrs, kMSDomain);
    fused.SetExecutionProviderType(kWebGpuExecutionProvider);

    for (const auto& edge : resize_input_edges) {
      if (edge.dst_arg_index <= 2) {
        graph.AddEdge(edge.src_node, fused.Index(), edge.src_arg_index, edge.dst_arg_index);
      }
    }
    for (const auto& edge : concat_input_edges) {
      const size_t concat_input_index = static_cast<size_t>(edge.dst_arg_index);
      if (concat_input_index == resize_input_index) {
        continue;
      }
      const size_t skip_index = concat_input_index < resize_input_index ? concat_input_index
                                                                        : concat_input_index - 1;
      graph.AddEdge(edge.src_node, fused.Index(), edge.src_arg_index, static_cast<int>(3 + skip_index));
    }
    for (const auto& edge : concat_output_edges) {
      graph.AddEdge(fused.Index(), edge.dst_node, 0, edge.dst_arg_index);
    }

    modified = true;
    LOGS(logger, VERBOSE) << "WebGpuResizeConcatFusion: fused Resize '" << resize_name << "' and Concat '"
                          << concat_name << "' into '" << fused.Name() << "'";
  }

  GraphViewer conv_viewer(graph);
  for (auto index : conv_viewer.GetNodesInTopologicalOrder()) {
    auto* resize_concat = graph.GetNode(index);
    if (resize_concat == nullptr || resize_concat->Domain() != kMSDomain ||
        resize_concat->OpType() != "ResizeConcat" ||
        resize_concat->GetExecutionProviderType() != kWebGpuExecutionProvider ||
        !optimizer_utils::CheckOutputEdges(graph, *resize_concat, 1) ||
        graph.NodeProducesGraphOutput(*resize_concat)) {
      continue;
    }
    const auto& rc_inputs = resize_concat->InputDefs();
    if (rc_inputs.size() != 4 || rc_inputs[0] == nullptr || rc_inputs[2] == nullptr ||
        rc_inputs[3] == nullptr || rc_inputs[2]->Name().empty() || rc_inputs[3]->Name().empty()) {
      continue;
    }
    const auto* rc_idx_attr = graph_utils::GetNodeAttribute(*resize_concat, "resize_input_index");
    if (rc_idx_attr != nullptr && rc_idx_attr->i() != 0) {
      continue;
    }
    if (GetStringAttr(*resize_concat, "coordinate_transformation_mode", "half_pixel") != "asymmetric" ||
        GetStringAttr(*resize_concat, "nearest_mode", "round_prefer_floor") != "floor") {
      continue;
    }
    if (rc_inputs[1] != nullptr && !rc_inputs[1]->Name().empty()) {
      const auto* roi_proto = graph_utils::GetConstantInitializer(graph, rc_inputs[1]->Name(), true);
      if (roi_proto == nullptr || roi_proto->data_type() != ONNX_NAMESPACE::TensorProto_DataType_FLOAT ||
          roi_proto->dims_size() != 1 || roi_proto->dims(0) != 0) {
        continue;
      }
    }
    const auto* scales_proto = graph_utils::GetConstantInitializer(graph, rc_inputs[2]->Name(), true);
    if (scales_proto == nullptr || scales_proto->data_type() != ONNX_NAMESPACE::TensorProto_DataType_FLOAT ||
        scales_proto->dims_size() != 1 || scales_proto->dims(0) != 4) {
      continue;
    }
    const Initializer scales(graph, *scales_proto, graph.ModelPath());
    const auto scales_data = scales.DataAsSpan<float>();
    int64_t shift_h = 0;
    int64_t shift_w = 0;
    if (scales_data[0] != 1.0f || scales_data[3] != 1.0f ||
        !GetPowerOfTwoShift(scales_data[1], shift_h) || !GetPowerOfTwoShift(scales_data[2], shift_w)) {
      continue;
    }

    const auto* conv = &*resize_concat->OutputNodesBegin();
    if (conv == nullptr || conv->Domain() != kMSInternalNHWCDomain || conv->OpType() != "Conv" ||
        conv->GetExecutionProviderType() != kWebGpuExecutionProvider ||
        resize_concat->OutputEdgesBegin()->GetDstArgIndex() != 0) {
      continue;
    }
    const auto& conv_inputs = conv->InputDefs();
    if (conv_inputs.size() != 3 || conv_inputs[1] == nullptr || conv_inputs[2] == nullptr ||
        conv_inputs[1]->Name().empty() || conv_inputs[2]->Name().empty()) {
      continue;
    }
    const auto* group_attr = graph_utils::GetNodeAttribute(*conv, "group");
    if ((group_attr != nullptr && group_attr->i() != 1) ||
        GetStringAttr(*conv, "auto_pad", "NOTSET") != "NOTSET" ||
        !AttrIntsEqual(*conv, "kernel_shape", {3, 3}) ||
        !AttrIntsEqual(*conv, "pads", {1, 1, 1, 1}) ||
        !AttrIntsEqual(*conv, "strides", {1, 1}) ||
        !AttrIntsEqual(*conv, "dilations", {1, 1})) {
      continue;
    }
    const auto* weight_proto = graph_utils::GetConstantInitializer(graph, conv_inputs[1]->Name(), true);
    if (weight_proto == nullptr || weight_proto->dims_size() != 4 ||
        weight_proto->dims(2) != 3 || weight_proto->dims(3) != 3) {
      continue;
    }
    const int64_t output_channels = weight_proto->dims(0);
    const int64_t input_channels = weight_proto->dims(1);
    if (output_channels <= 0 || input_channels <= 0 ||
        (output_channels > 16 && output_channels % 32 != 0)) {
      continue;
    }

    std::array<int64_t, 4> low_shape{};
    std::array<bool, 4> low_known{};
    std::array<int64_t, 4> skip_shape{};
    std::array<bool, 4> skip_known{};
    if (!GetShape4(*rc_inputs[0], low_shape, low_known) || !GetShape4(*rc_inputs[3], skip_shape, skip_known)) {
      continue;
    }
    if (!low_known[3] || low_shape[3] <= 0 || !skip_known[3] || skip_shape[3] <= 0 ||
        low_shape[3] % 4 != 0 || skip_shape[3] % 4 != 0 || low_shape[3] + skip_shape[3] != input_channels) {
      continue;
    }
    const int32_t low_type = GetTensorElemType(*rc_inputs[0]);
    if ((low_type != ONNX_NAMESPACE::TensorProto_DataType_FLOAT &&
         low_type != ONNX_NAMESPACE::TensorProto_DataType_FLOAT16) ||
        GetTensorElemType(*rc_inputs[3]) != low_type ||
        weight_proto->data_type() != (low_type == ONNX_NAMESPACE::TensorProto_DataType_FLOAT
                                          ? ONNX_NAMESPACE::TensorProto_DataType_FLOAT
                                          : ONNX_NAMESPACE::TensorProto_DataType_FLOAT16)) {
      continue;
    }
    if ((low_known[0] && skip_known[0] && low_shape[0] != skip_shape[0]) ||
        (low_known[1] && low_shape[1] <= 0) || (low_known[2] && low_shape[2] <= 0) ||
        (skip_known[1] && skip_shape[1] <= 0) || (skip_known[2] && skip_shape[2] <= 0) ||
        (low_known[1] && skip_known[1] && (low_shape[1] << shift_h) != skip_shape[1]) ||
        (low_known[2] && skip_known[2] && (low_shape[2] << shift_w) != skip_shape[2])) {
      continue;
    }

    NodeArg* low = const_cast<NodeArg*>(rc_inputs[0]);
    NodeArg* weight = const_cast<NodeArg*>(conv_inputs[1]);
    NodeArg* bias = const_cast<NodeArg*>(conv_inputs[2]);
    NodeArg* skip = const_cast<NodeArg*>(rc_inputs[3]);
    NodeArg* output = const_cast<NodeArg*>(conv->OutputDefs()[0]);

    const uint64_t conv_bindings =
        StorageBufferSegments(*low, max_storage_buffer_binding_size_) +
        StorageBufferSegments(*weight, max_storage_buffer_binding_size_) +
        StorageBufferSegments(*bias, max_storage_buffer_binding_size_) +
        StorageBufferSegments(*skip, max_storage_buffer_binding_size_) +
        StorageBufferSegments(*output, max_storage_buffer_binding_size_);
    if (conv_bindings > max_storage_buffers_per_shader_stage_) {
      continue;
    }

    const auto rc_input_edges = graph_utils::GraphEdge::GetNodeInputEdges(*resize_concat);
    const auto conv_input_edges = graph_utils::GraphEdge::GetNodeInputEdges(*conv);
    const auto conv_output_edges = graph_utils::GraphEdge::GetNodeOutputEdges(*conv);
    const NodeIndex rc_index = resize_concat->Index();
    const NodeIndex conv_index = conv->Index();

    NodeAttributes attrs;
    for (const char* name : {"auto_pad", "kernel_shape", "dilations", "strides", "pads", "group", "activation",
                             "activation_params"}) {
      if (const auto* attr = graph_utils::GetNodeAttribute(*conv, name)) {
        attrs.emplace(name, *attr);
      }
    }
    utils::SetNodeAttribute(utils::MakeAttribute("resize_shift_h", shift_h), attrs);
    utils::SetNodeAttribute(utils::MakeAttribute("resize_shift_w", shift_w), attrs);

    graph_utils::RemoveNodeOutputEdges(graph, *resize_concat);
    graph_utils::RemoveNodeOutputEdges(graph, const_cast<Node&>(*conv));
    graph.RemoveNode(rc_index);
    graph.RemoveNode(conv_index);

    InlinedVector<NodeArg*> inputs{low, weight, bias, skip};
    Node& fused = graph.AddNode(graph.GenerateNodeName("ResizeConcatConv"), "ResizeConcatConv",
                                "fused Resize, Concat and 3x3 Conv", inputs, {output}, &attrs, kMSDomain);
    fused.SetExecutionProviderType(kWebGpuExecutionProvider);

    for (const auto& edge : rc_input_edges) {
      if (edge.dst_arg_index == 0) {
        graph.AddEdge(edge.src_node, fused.Index(), edge.src_arg_index, 0);
      } else if (edge.dst_arg_index == 3) {
        graph.AddEdge(edge.src_node, fused.Index(), edge.src_arg_index, 3);
      }
    }
    for (const auto& edge : conv_input_edges) {
      if (edge.dst_arg_index == 1) {
        graph.AddEdge(edge.src_node, fused.Index(), edge.src_arg_index, 1);
      } else if (edge.dst_arg_index == 2) {
        graph.AddEdge(edge.src_node, fused.Index(), edge.src_arg_index, 2);
      }
    }
    for (const auto& edge : conv_output_edges) {
      graph.AddEdge(fused.Index(), edge.dst_node, 0, edge.dst_arg_index);
    }
    modified = true;
  }
  return Status::OK();
}

}  // namespace onnxruntime
