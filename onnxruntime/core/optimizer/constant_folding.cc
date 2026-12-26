// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <cassert>
#include <limits>
#include <string>

#include "core/optimizer/constant_folding.h"
#include "core/optimizer/initializer.h"
#include "core/optimizer/utils.h"
#include "core/graph/graph_utils.h"
#include "core/optimizer/optimizer_execution_frame.h"
#include "core/framework/op_kernel.h"
#include "core/framework/tensor.h"
#include "core/framework/tensorprotoutils.h"
#include "core/providers/cpu/tensor/reshape_helper.h"
#include "core/session/onnxruntime_session_options_config_keys.h"
#include "core/common/safeint.h"
#include "core/common/parse_string.h"

using namespace onnxruntime::common;

namespace onnxruntime {

ConstantFolding::ConstantFolding(const IExecutionProvider& execution_provider,
                                 bool skip_dequantize_linear,
                                 const ConfigOptions& config_options,
                                 const InlinedHashSet<std::string_view>& compatible_execution_providers,
                                 const InlinedHashSet<std::string>& excluded_initializers) noexcept
    : ConstantFolding("ConstantFolding", execution_provider, skip_dequantize_linear, config_options, compatible_execution_providers, excluded_initializers) {
}

ConstantFolding::ConstantFolding(const std::string& name,
                                 const IExecutionProvider& execution_provider,
                                 bool skip_dequantize_linear,
                                 const ConfigOptions& config_options,
                                 const InlinedHashSet<std::string_view>& compatible_execution_providers,
                                 const InlinedHashSet<std::string>& excluded_initializers) noexcept
    : GraphTransformer(name, compatible_execution_providers),
      skip_dequantize_linear_(skip_dequantize_linear),
      config_options_(config_options),
      excluded_initializers_(excluded_initializers),
      execution_provider_(execution_provider) {
}

// We need to handle a Shape node separately as the input doesn't need to be a constant initializer for
// Shape to be able to be constant folded.
static bool ConstantFoldShapeNode(Graph& graph, Node& node) {
  // Opset-15 Shape supports slicing using a 'start' and 'end' attribute
  const auto& shape_attributes = node.GetAttributes();

  int64_t start = 0;
  int64_t end = std::numeric_limits<int64_t>::max();

  for (const auto& attr : shape_attributes) {
    if (attr.first == "start") {
      start = attr.second.i();
    } else if (attr.first == "end") {
      end = attr.second.i();
    }
  }

  auto shape = node.MutableInputDefs()[0]->Shape();
  bool is_concrete_shape = true;
  std::vector<int64_t> dim_values;
  if (shape != nullptr) {
    for (int dim_index = 0; dim_index < shape->dim_size(); dim_index++) {
      auto dim = shape->dim(dim_index);
      if (!utils::HasDimValue(dim)) {
        is_concrete_shape = false;
        break;
      }
      dim_values.push_back(dim.dim_value());
    }
  } else {
    is_concrete_shape = false;
  }

  if (is_concrete_shape) {
    int64_t rank = static_cast<int64_t>(dim_values.size());

    // We ascertain the "true" starts/ends (if they were provided)
    // Opset-15 Shape op supports slicing shape values

    // Deal with negatives and clamp
    start = start < 0 ? start + rank : start;
    start = start < 0 ? 0 : ((start > rank) ? rank : start);

    end = end < 0 ? end + rank : end;
    end = end < 0 ? 0 : ((end > rank) ? rank : end);

    int64_t slice_length = end - start;
    size_t clamped_slice_length = slice_length < 0 ? 0 : static_cast<size_t>(slice_length);

    ONNX_NAMESPACE::TensorProto shape_constant;
    auto* constant_arg_out = node.MutableOutputDefs()[0];
    shape_constant.set_name(constant_arg_out->Name());
    shape_constant.set_data_type(ONNX_NAMESPACE::TensorProto_DataType_INT64);
    shape_constant.add_dims(clamped_slice_length);
    utils::SetRawDataInTensorProto(shape_constant, dim_values.data() + start, clamped_slice_length * sizeof(int64_t));
    ONNX_NAMESPACE::TensorShapeProto result_shape;
    result_shape.add_dim()->set_dim_value(clamped_slice_length);
    constant_arg_out->SetShape(result_shape);
    graph_utils::AddInitializerWithOrtValue(graph, shape_constant);
  }

  return is_concrete_shape;  // convert to constant if this is true
}

// Check if `data_type` is supported by the CPU Reshape kernel for the node's opset
// (matching DataTypeImpl::AllFixedSizeIRv4 for opset < 21 and AllFixedSizeIRv9 for opset >= 21;
// string tensors are excluded by the caller).
static bool IsSupportedCpuReshapeExternalDataType(ONNX_NAMESPACE::TensorProto_DataType data_type,
                                                  int since_version) {
  switch (data_type) {
    case ONNX_NAMESPACE::TensorProto_DataType_FLOAT:
    case ONNX_NAMESPACE::TensorProto_DataType_DOUBLE:
    case ONNX_NAMESPACE::TensorProto_DataType_INT64:
    case ONNX_NAMESPACE::TensorProto_DataType_UINT64:
    case ONNX_NAMESPACE::TensorProto_DataType_INT32:
    case ONNX_NAMESPACE::TensorProto_DataType_UINT32:
    case ONNX_NAMESPACE::TensorProto_DataType_INT16:
    case ONNX_NAMESPACE::TensorProto_DataType_UINT16:
    case ONNX_NAMESPACE::TensorProto_DataType_INT8:
    case ONNX_NAMESPACE::TensorProto_DataType_UINT8:
    case ONNX_NAMESPACE::TensorProto_DataType_FLOAT16:
    case ONNX_NAMESPACE::TensorProto_DataType_BFLOAT16:
    case ONNX_NAMESPACE::TensorProto_DataType_BOOL:
      return true;
#if !defined(DISABLE_FLOAT8_TYPES)
    case ONNX_NAMESPACE::TensorProto_DataType_FLOAT8E4M3FN:
    case ONNX_NAMESPACE::TensorProto_DataType_FLOAT8E4M3FNUZ:
    case ONNX_NAMESPACE::TensorProto_DataType_FLOAT8E5M2:
    case ONNX_NAMESPACE::TensorProto_DataType_FLOAT8E5M2FNUZ:
      return since_version >= 21;
#endif
    default:
      (void)since_version;
      return false;
  }
}

// Fast path for constant-folding Reshape on a file-backed external-data initializer:
// Reshape does not modify tensor bytes, so updating only the TensorProto dims avoids
// reading large external weights from disk and duplicating the buffer on CPU.
// Returns true if handled via metadata-only folding, false to fall back to kernel execution.
static bool TryConstantFoldExternalDataReshape(Graph& graph,
                                               Node& node,
                                               const InitializedTensorSet& constant_inputs,
                                               const logging::Logger& logger) {
  if (node.OpType() != "Reshape" || !node.Domain().empty()) {
    return false;
  }

  const auto& input_defs = node.InputDefs();
  const auto& output_defs = node.OutputDefs();
  if (input_defs.size() != 2 || output_defs.size() != 1 ||
      !input_defs[0]->Exists() || !input_defs[1]->Exists() || !output_defs[0]->Exists()) {
    return false;
  }

  const auto* output_type = output_defs[0]->TypeAsProto();
  if (output_type == nullptr || !utils::HasTensorType(*output_type)) {
    return false;
  }

  auto data_it = constant_inputs.find(input_defs[0]->Name());
  auto shape_it = constant_inputs.find(input_defs[1]->Name());
  if (data_it == constant_inputs.end() || shape_it == constant_inputs.end() ||
      data_it->second == nullptr || shape_it->second == nullptr) {
    return false;
  }

  const ONNX_NAMESPACE::TensorProto& data_proto = *data_it->second;
  const ONNX_NAMESPACE::TensorProto& shape_proto = *shape_it->second;

  // Only handle dense, file-backed external-data tensors here; inline and in-memory tensors
  // already live in RAM and go through the standard execution path.
  if (!utils::HasExternalDataInFile(data_proto) || utils::HasString(data_proto)) {
    return false;
  }

  // Ensure the data element type is supported by the CPU Reshape kernel for this opset
  // (also guarantees DataTypeImpl::TensorTypeFromONNXEnum will not abort/throw).
  const auto data_type = static_cast<ONNX_NAMESPACE::TensorProto_DataType>(data_proto.data_type());
  if (!IsSupportedCpuReshapeExternalDataType(data_type, node.SinceVersion())) {
    return false;
  }

  // Small tensors (<= kSmallTensorExternalDataThreshold) are cheap to materialize inline via
  // the standard folding path, matching TensorToTensorProto's threshold. Larger file-backed
  // external tensors remain file-backed and are materialized on demand in Graph::getInputData()
  // if a downstream op's shape inference actually reads their values.
  // Compute element count via SafeMultiply instead of TensorShape::Size() to avoid throwing on
  // overflowing dims (e.g., when max_output_size == 0 skips EstimateNodeOutputSizeInBytes).
  int64_t input_num_elements = 1;
  for (int64_t dim : data_proto.dims()) {
    if (dim < 0 || !SafeMultiply(input_num_elements, dim, input_num_elements)) {
      return false;
    }
  }
  if (static_cast<uint64_t>(input_num_elements) > std::numeric_limits<size_t>::max()) {
    return false;
  }
  const TensorShape input_shape = utils::GetTensorShapeFromTensorProto(data_proto);
  size_t input_size_bytes = 0;
  const MLDataType elt_type = DataTypeImpl::TensorTypeFromONNXEnum(data_type)->GetElementType();
  if (!Tensor::CalculateTensorStorageSize(elt_type, TensorShape({input_num_elements}), /*alignment*/ 0,
                                          input_size_bytes)
           .IsOK() ||
      input_size_bytes <= utils::kSmallTensorExternalDataThreshold) {
    return false;
  }

#if !defined(DISABLE_SPARSE_TENSORS)
  if (graph.IsSparseInitializer(data_proto.name())) {
    return false;
  }
#endif

  // Validate shape input is a 1-D INT64 tensor.
  if (shape_proto.data_type() != ONNX_NAMESPACE::TensorProto_DataType_INT64 ||
      shape_proto.dims_size() != 1) {
    return false;
  }

  TensorShapeVector requested_shape;
  bool allow_zero = false;
  if (const auto* allowzero_attr = graph_utils::GetNodeAttribute(node, "allowzero");
      allowzero_attr != nullptr && allowzero_attr->has_i()) {
    allow_zero = (allowzero_attr->i() == 1);
  }

  ORT_TRY {
    Initializer shape_init{graph, shape_proto, graph.ModelPath()};
    auto shape_span = shape_init.DataAsSpan<int64_t>();
    requested_shape.assign(shape_span.begin(), shape_span.end());
  }
  ORT_CATCH(const std::exception& ex) {
    ORT_HANDLE_EXCEPTION([&]() {
      LOGS(logger, WARNING) << "Failed to read Reshape shape tensor for node '"
                            << node.Name() << "': " << ex.what()
                            << ". Falling back to standard constant folding.";
    });
    return false;
  }

  if (!ReshapeHelper::TryComputeOutputShape(input_shape, requested_shape, allow_zero).IsOK()) {
    return false;
  }

  // Copy the TensorProto metadata and external_data descriptor without reading the payload bytes.
  // Strip any "prepacked*" entries since they are keyed to the pre-reshape tensor shape/layout.
  auto* constant_arg_out = node.MutableOutputDefs()[0];
  ONNX_NAMESPACE::TensorProto out_tensorproto = data_proto;
  out_tensorproto.set_name(constant_arg_out->Name());
  out_tensorproto.clear_dims();
  out_tensorproto.clear_external_data();
  for (const auto& entry : data_proto.external_data()) {
    if (entry.key().rfind("prepacked", 0) != 0) {
      *out_tensorproto.add_external_data() = entry;
    }
  }

  ONNX_NAMESPACE::TensorShapeProto result_shape;
  for (int64_t dim : requested_shape) {
    out_tensorproto.add_dims(dim);
    result_shape.add_dim()->set_dim_value(dim);
  }

  const Status add_status = graph.AddInitializedOrtValue(out_tensorproto, OrtValue());
  if (!add_status.IsOK()) {
    LOGS(logger, WARNING) << "Failed to register reshaped external-data initializer for node '"
                          << node.Name() << "': " << add_status.ErrorMessage();
    return false;
  }
  constant_arg_out->SetShape(result_shape);
  return true;
}

// This function inlines the appropriate subgraph. It does not literally fold it.
static Status ConstantFoldIfNode(Graph& graph, Node& if_node, const logging::Logger& logger, bool& folded) {
  folded = false;
  // First, find out which subgraph to inline
  // We need to fetch the constant argument.
  assert(if_node.InputDefs().size() == 1);
  const auto* condition_def = if_node.InputDefs()[0];

  // We need to check if the condition is a constant.
  constexpr bool check_outer_scope_true = true;
  const ONNX_NAMESPACE::TensorProto* initializer =
      graph.GetConstantInitializer(condition_def->Name(), check_outer_scope_true);
  if (initializer == nullptr) {
    return Status::OK();
  }

  // This is a boolean initializer with a single element.
  Initializer condition{graph, *initializer};
  ORT_RETURN_IF_NOT(condition.size() == 1, "If node condition initializer: `", condition_def->Name(),
                    "' is expected to have a single boolean element");

  const bool condition_value = *condition.data<bool>();

  auto status = graph.InlineIfSubgraph(condition_value, if_node, logger);

  if (!status.IsOK()) {
    LOGS(logger, WARNING) << "Unable to constant fold. InlineIfSubgraph failed "
                          << " node '" << if_node.Name() << "': "
                          << status.ErrorMessage();
    return status;
  }

  graph_utils::RemoveNodeOutputEdges(graph, if_node);
  graph.RemoveNode(if_node.Index());

  folded = true;
  return status;
}

// Default maximum output size per constant-folded node: 1 GB.
// This prevents malicious models from causing excessive memory allocation during optimization.
static constexpr int64_t kDefaultConstantFoldingMaxOutputSizeInBytes = 1024 * 1024 * 1024;

static size_t GetElementSizeForConstantFolding(ONNX_NAMESPACE::TensorProto_DataType elem_type) {
  // Complex types are excluded: ORT's tensor type system (DataTypeImpl::TensorTypeFromONNXEnum)
  // does not support them, so we cannot size them via Tensor::CalculateTensorStorageSize().
  // Returning 0 makes callers treat the size as unknown instead of attempting an unsupported
  // conversion.
  if (elem_type == ONNX_NAMESPACE::TensorProto_DataType_COMPLEX64 ||
      elem_type == ONNX_NAMESPACE::TensorProto_DataType_COMPLEX128) {
    return 0;
  }

  const size_t element_size = utils::GetElementSizeOfTensor(elem_type);
  if (element_size != 0) {
    return element_size;
  }

  // String tensors allocate storage for std::string slots even though the payload size is variable.
  return elem_type == ONNX_NAMESPACE::TensorProto_DataType_STRING ? sizeof(std::string) : 0;
}

// Computes the packed storage size in bytes for `num_elements` elements of `elem_type`.
// Delegates to Tensor::CalculateTensorStorageSize() so the sub-byte packing math (e.g. int4/uint4
// pack 2 elements per byte, int2/uint2 pack 4) lives in a single place and does not have to be kept
// in sync here. Returns -1 if the element type is not a recognized tensor element type or the
// computed size cannot be represented.
static int64_t ComputeTensorSizeInBytesForConstantFolding(ONNX_NAMESPACE::TensorProto_DataType elem_type,
                                                          int64_t num_elements) {
  if (GetElementSizeForConstantFolding(elem_type) == 0) {
    return -1;  // Unknown element type.
  }

  const MLDataType elt_type = DataTypeImpl::TensorTypeFromONNXEnum(elem_type)->GetElementType();
  size_t storage_size = 0;
  const Status status =
      Tensor::CalculateTensorStorageSize(elt_type, TensorShape({num_elements}), /*alignment*/ 0, storage_size);
  if (!status.IsOK() || storage_size > static_cast<size_t>(std::numeric_limits<int64_t>::max())) {
    return -1;
  }

  return static_cast<int64_t>(storage_size);
}

static int64_t EstimateTensorElementCount(const ONNX_NAMESPACE::TensorShapeProto& shape) {
  int64_t num_elements = 1;
  for (int i = 0; i < shape.dim_size(); ++i) {
    const auto& dim = shape.dim(i);
    if (!utils::HasDimValue(dim)) {
      return -1;  // Symbolic dimension
    }
    int64_t dim_value = dim.dim_value();
    if (dim_value < 0) {
      return -1;  // Invalid dimension
    }
    if (!SafeMultiply(num_elements, dim_value, num_elements)) {
      return -1;
    }
  }

  return num_elements;
}

static int64_t EstimateTensorSizeInBytes(const NodeArg& node_arg) {
  const auto* type_proto = node_arg.TypeAsProto();
  if (type_proto == nullptr || !utils::HasTensorType(*type_proto)) {
    return -1;  // Cannot estimate non-tensor or unknown types
  }

  const auto* shape = node_arg.Shape();
  if (shape == nullptr) {
    return -1;  // Unknown shape
  }

  auto elem_type = static_cast<ONNX_NAMESPACE::TensorProto_DataType>(
      type_proto->tensor_type().elem_type());
  size_t element_size = GetElementSizeForConstantFolding(elem_type);
  if (element_size == 0) {
    return -1;  // Unknown element type
  }

  int64_t num_elements = EstimateTensorElementCount(*shape);
  if (num_elements < 0) {
    return -1;
  }

  return ComputeTensorSizeInBytesForConstantFolding(elem_type, num_elements);
}

static int64_t EstimateUniqueOutputSizeInBytes(const Node& node) {
  const auto& input_defs = node.InputDefs();
  if (input_defs.empty() || input_defs[0] == nullptr) {
    return -1;
  }

  const int64_t input_num_elements = input_defs[0]->Shape() != nullptr
                                         ? EstimateTensorElementCount(*input_defs[0]->Shape())
                                         : -1;
  if (input_num_elements < 0) {
    return -1;
  }

  const auto* input_type_proto = input_defs[0]->TypeAsProto();
  if (input_type_proto == nullptr || !utils::HasTensorType(*input_type_proto)) {
    return -1;
  }

  auto input_elem_type = static_cast<ONNX_NAMESPACE::TensorProto_DataType>(
      input_type_proto->tensor_type().elem_type());
  const size_t input_element_size = GetElementSizeForConstantFolding(input_elem_type);
  if (input_element_size == 0) {
    return -1;
  }

  int64_t total_size = 0;
  const auto& output_defs = node.OutputDefs();
  for (size_t output_idx = 0; output_idx < output_defs.size(); ++output_idx) {
    const auto* output_def = output_defs[output_idx];
    if (!output_def->Exists()) {
      continue;
    }

    if (output_idx == 0) {
      // Output 0 has the same (possibly packed sub-byte) element type as the input.
      const int64_t output0_size = ComputeTensorSizeInBytesForConstantFolding(input_elem_type, input_num_elements);
      if (output0_size < 0) {
        return -1;  // Output 0 size is unknown; treat the whole node's output size as unknown.
      }
      if (!SafeAdd(total_size, output0_size, total_size)) {
        return -1;
      }
    } else {
      // The remaining Unique outputs are int64 index/count tensors.
      int64_t output_size = 0;
      if (!SafeMultiply(input_num_elements, sizeof(int64_t), output_size) ||
          !SafeAdd(total_size, output_size, total_size)) {
        return -1;
      }
    }
  }

  return total_size;
}

static int64_t EstimateIdentityOutputSizeInBytes(const Node& node) {
  const auto& input_defs = node.InputDefs();
  if (input_defs.empty() || input_defs[0] == nullptr) {
    return -1;
  }

  return EstimateTensorSizeInBytes(*input_defs[0]);
}

// ConstantOfShape's output shape is determined by the values of its first input (a shape tensor),
// which is required to be a constant initializer for the node to be eligible for constant folding.
// Compute the output byte size directly from that initializer so we do not have to rely on ONNX
// shape inference having propagated the shape onto the output NodeArg (which is not guaranteed
// for all opsets, all shapes-as-initializers, or all build configurations).
static int64_t EstimateConstantOfShapeOutputSizeInBytes(const Node& node, const Graph& graph) {
  const auto& input_defs = node.InputDefs();
  if (input_defs.empty() || input_defs[0] == nullptr || !input_defs[0]->Exists()) {
    return -1;
  }

  constexpr bool check_outer_scope = true;
  const ONNX_NAMESPACE::TensorProto* shape_init =
      graph.GetConstantInitializer(input_defs[0]->Name(), check_outer_scope);
  if (shape_init == nullptr) {
    return -1;
  }

  Initializer shape_data{graph, *shape_init, graph.ModelPath()};
  if (shape_data.data_type() != ONNX_NAMESPACE::TensorProto_DataType_INT64) {
    return -1;
  }

  int64_t num_elements = 1;
  for (int64_t dim : shape_data.DataAsSpan<int64_t>()) {
    if (dim < 0) {
      return -1;  // Invalid shape value; let the kernel reject it.
    }
    if (!SafeMultiply(num_elements, dim, num_elements)) {
      return -1;
    }
  }

  // Determine the element type of the output. The ONNX spec for ConstantOfShape defaults the
  // element type to float when the optional 'value' attribute is absent.
  auto elem_type = ONNX_NAMESPACE::TensorProto_DataType_FLOAT;
  const auto& attrs = node.GetAttributes();
  auto it = attrs.find("value");
  if (it != attrs.end() && it->second.type() == ONNX_NAMESPACE::AttributeProto::TENSOR) {
    const auto value_elem_type = static_cast<ONNX_NAMESPACE::TensorProto_DataType>(
        it->second.t().data_type());
    if (GetElementSizeForConstantFolding(value_elem_type) != 0) {
      elem_type = value_elem_type;
    }
  }

  return ComputeTensorSizeInBytesForConstantFolding(elem_type, num_elements);
}

// Estimate the total output size in bytes for a node using shape inference results.
// Returns -1 if the output size cannot be estimated (e.g., unknown shapes or types).
static int64_t EstimateNodeOutputSizeInBytes(const Node& node, const Graph& graph) {
  if (node.OpType() == "Identity" && node.Domain().empty()) {
    return EstimateIdentityOutputSizeInBytes(node);
  }

  if (node.OpType() == "Unique" && node.Domain().empty()) {
    return EstimateUniqueOutputSizeInBytes(node);
  }

  if (node.OpType() == "ConstantOfShape" && node.Domain().empty()) {
    return EstimateConstantOfShapeOutputSizeInBytes(node, graph);
  }

  int64_t total_size = 0;
  for (const auto* output_def : node.OutputDefs()) {
    if (!output_def->Exists()) {
      continue;
    }

    const int64_t output_size = EstimateTensorSizeInBytes(*output_def);
    if (output_size < 0) {
      return -1;
    }

    if (!SafeAdd(total_size, output_size, total_size)) {
      return -1;
    }
  }

  return total_size;
}

// Get the configured max output size from session options, or use the default.
static int64_t GetConstantFoldingMaxOutputSize(const ConfigOptions& config_options) {
  std::string max_size_str = config_options.GetConfigOrDefault(
      kOrtSessionOptionsConstantFoldingMaxOutputSizeInBytes,
      std::to_string(kDefaultConstantFoldingMaxOutputSizeInBytes));

  int64_t max_size = 0;
  if (!TryParseStringWithClassicLocale(max_size_str, max_size) || max_size < 0) {
    max_size = kDefaultConstantFoldingMaxOutputSizeInBytes;
  }

  return max_size;
}

Status ConstantFolding::ApplyImpl(Graph& graph, bool& modified, int graph_level, const logging::Logger& logger) const {
  // Track which NodeArgs have been newly folded to constants or had their shapes updated by
  // downstream re-inference, so we only re-run UpdateShapeInference on nodes within the dirty
  // cone instead of every remaining node in the graph. If an `If` node is inlined, fall back to
  // full re-inference because inlining introduces new nodes/edges outside the original topo order.
  bool force_update_all_shapes = false;
  InlinedHashSet<const NodeArg*> updated_node_args;
  GraphViewer graph_viewer(graph);
  auto& order = graph_viewer.GetNodesInTopologicalOrder();

#if !defined(DISABLE_SPARSE_TENSORS)
  std::function<bool(const std::string&)> is_sparse_initializer_check = [&graph](const std::string& name) -> bool {
    return graph.IsSparseInitializer(name);
  };
#endif

  const int64_t max_output_size = GetConstantFoldingMaxOutputSize(config_options_);

  for (NodeIndex i : order) {
    auto* node = graph.GetNode(i);
    if (!node || !AllowConstantFolding(*node)) {
      continue;
    }

    bool subgraph_modified = false;
    ORT_RETURN_IF_ERROR(Recurse(*node, subgraph_modified, graph_level, logger));
    if (subgraph_modified) {
      modified = true;
    }

    // Updating a node may allow shape inferencing to infer output shapes of downstream nodes,
    // so re-run shape inferencing on nodes whose inputs were affected by an earlier fold in this
    // graph. Ignore control flow nodes containing subgraphs for UpdateShapeInference itself, but
    // still propagate dirtiness through their outputs when their subgraph was modified or any of
    // their inputs/implicit inputs are dirty so downstream nodes do not miss shape re-inference.
    if (node->ContainsSubgraph()) {
      if (!force_update_all_shapes) {
        bool subgraph_node_dirty = subgraph_modified;
        if (!subgraph_node_dirty && !updated_node_args.empty()) {
          for (const NodeArg* input_def : node->InputDefs()) {
            if (input_def != nullptr && input_def->Exists() && updated_node_args.count(input_def) != 0) {
              subgraph_node_dirty = true;
              break;
            }
          }
          if (!subgraph_node_dirty) {
            for (const NodeArg* implicit_input_def : node->ImplicitInputDefs()) {
              if (implicit_input_def != nullptr && implicit_input_def->Exists() &&
                  updated_node_args.count(implicit_input_def) != 0) {
                subgraph_node_dirty = true;
                break;
              }
            }
          }
        }
        if (subgraph_node_dirty) {
          for (const NodeArg* output_def : node->OutputDefs()) {
            if (output_def != nullptr && output_def->Exists()) {
              updated_node_args.insert(output_def);
            }
          }
        }
      }
    } else if (force_update_all_shapes || !updated_node_args.empty()) {
      bool needs_shape_update = force_update_all_shapes;
      if (!needs_shape_update) {
        for (const NodeArg* input_def : node->InputDefs()) {
          if (input_def != nullptr && input_def->Exists() && updated_node_args.count(input_def) != 0) {
            needs_shape_update = true;
            break;
          }
        }
      }
      if (needs_shape_update) {
        ORT_RETURN_IF_ERROR(graph.UpdateShapeInference(*node));
        if (!force_update_all_shapes) {
          for (const NodeArg* output_def : node->OutputDefs()) {
            if (output_def != nullptr && output_def->Exists()) {
              updated_node_args.insert(output_def);
            }
          }
        }
      }
    }

    bool converted_to_constant = false;
    if (node->OpType().compare("If") == 0) {
      // This process constant folds the If node only,
      // but inlines the nodes of the corresponding branch graph.
      // It does not convert the node to a constant in a common sense.
      // We call it constant folding because the `If` node constant condition
      // may enable us to inline the corresponding branch graph.
      bool folded = false;
      ORT_RETURN_IF_ERROR(ConstantFoldIfNode(graph, *node, logger, folded));
      if (folded) {
        // Node removal is done within ConstantFoldIfNode()
        modified = true;
        force_update_all_shapes = true;
      }
    } else if (node->OpType().compare("Shape") == 0) {
      converted_to_constant = ConstantFoldShapeNode(graph, *node);
    } else {
      InitializedTensorSet constant_inputs;

      // Check if constant folding can be applied on this node.
      const auto can_constant_fold_node = [&](const Node& n, bool skip_inputs_constant_check = false) {
        return graph_utils::IsSupportedProvider(n, GetCompatibleExecutionProviders()) &&
               optimizer_utils::IsOperationDeterministic(n.Domain(), n.OpType()) &&
               // constant folding does not support executing a node that includes subgraphs (control flow operators,
               // such as If/Loop/Scan, fall into this category). individual nodes in the subgraph will be processed
               // by the Recurse call above
               !n.ContainsSubgraph() &&
               (skip_inputs_constant_check ||
                graph_utils::AllNodeInputsAreConstant(graph, n, constant_inputs, excluded_initializers_));
      };

      if (!can_constant_fold_node(*node)) {
        continue;
      }

      // if skip_dequantize_linear is true we want to maintain QDQ node units so avoid constant folding
      // DequantizeLinear unless we can fold the whole QDQ node unit
      if (skip_dequantize_linear_ && node->OpType() == "DequantizeLinear") {
        bool can_constant_fold_qdq_node_unit = false;

        // Simplest scenario where the whole QDQ node unit of (DQ -> X -> Q) can be constant folded is if:
        //   - the DQ node does not produce a graph output, and its output is only consumed by X
        //   - X is a deterministic node with a single input and single output
        //   - the output from X is not a graph output and is only consumed by a Q node
        if (optimizer_utils::CheckOutputEdges(graph, *node, 1)) {  // DQ does not produce graph output, single consumer
          const Node& node_x = *node->OutputNodesBegin();
          if (node_x.InputDefs().size() == 1 &&
              node_x.OutputDefs().size() == 1 &&
              optimizer_utils::CheckOutputEdges(graph, node_x, 1)) {
            const Node& probably_q = *node_x.OutputNodesBegin();

            if (probably_q.OpType() == "QuantizeLinear") {
              // the inputs to these nodes are not const yet, but will be if we constant fold,
              // so set skip_const_check to simulate that having happened
              constexpr bool skip_const_check = true;
              can_constant_fold_qdq_node_unit = can_constant_fold_node(node_x, skip_const_check) &&
                                                can_constant_fold_node(probably_q, skip_const_check);
            }
          }
        }

        if (!can_constant_fold_qdq_node_unit) {
          continue;
        }
      }

      // Check if the estimated output size exceeds the configured limit.
      // This prevents malicious models from causing excessive memory allocation during constant folding.
      if (max_output_size > 0) {
        int64_t estimated_size = -1;
        ORT_TRY {
          estimated_size = EstimateNodeOutputSizeInBytes(*node, graph);
        }
        ORT_CATCH(const std::exception&) {
          LOGS(logger, WARNING) << "Failed to estimate output size of "
                                << node->OpType() << " node '" << node->Name()
                                << "'. Skipping constant folding for this node.";
          continue;
        }

        if (estimated_size > max_output_size) {
          LOGS(logger, WARNING) << "Skipping constant folding for " << node->OpType()
                                << " node '" << node->Name()
                                << "' because estimated output size (" << estimated_size
                                << " bytes) exceeds the limit (" << max_output_size << " bytes).";
          continue;
        }
        if (estimated_size < 0) {
          LOGS(logger, INFO) << "Skipping constant folding for " << node->OpType()
                             << " node '" << node->Name()
                             << "' because output size could not be estimated before execution.";
          continue;
        }
      }

      if (TryConstantFoldExternalDataReshape(graph, *node, constant_inputs, logger)) {
        converted_to_constant = true;
      } else {
#if !defined(DISABLE_SPARSE_TENSORS)
        // Create execution frame for executing constant nodes.
        OptimizerExecutionFrame::Info info({node}, constant_inputs, graph.ModelPath(), execution_provider_,
                                           is_sparse_initializer_check, logger);
#else
        // Create execution frame for executing constant nodes.
        OptimizerExecutionFrame::Info info(
            {node}, constant_inputs, graph.ModelPath(), execution_provider_, [](const std::string&) { return false; },
            logger);
#endif

        std::vector<int> fetch_mlvalue_idxs;
        std::vector<size_t> fetch_to_output_idx;
        fetch_mlvalue_idxs.reserve(node->OutputDefs().size());
        fetch_to_output_idx.reserve(node->OutputDefs().size());

        for (size_t output_idx = 0; output_idx < node->OutputDefs().size(); ++output_idx) {
          const auto* node_out = node->OutputDefs()[output_idx];
          if (!node_out->Exists()) {
            continue;
          }

          const int ort_value_idx = info.GetMLValueIndex(node_out->Name());
          if (ort_value_idx < 0) {
            LOGS(logger, INFO) << "Skipping constant folding for " << node->OpType()
                               << " node '" << node->Name()
                               << "' because some outputs are not present in the graph.";
            fetch_mlvalue_idxs.clear();
            fetch_to_output_idx.clear();
            break;
          }

          fetch_mlvalue_idxs.push_back(ort_value_idx);
          fetch_to_output_idx.push_back(output_idx);
        }

        if (fetch_mlvalue_idxs.empty()) {
          continue;
        }

        const bool node_on_cpu_ep = node->GetExecutionProviderType() == kCpuExecutionProvider;

        std::unique_ptr<const OpKernel> kernel;

        if (!node_on_cpu_ep) {
          // We need to copy the string here instead of taking a reference to it since node->SetExecutionProviderType
          // will change the value of the reference
          auto ep_type = node->GetExecutionProviderType();

          // override the EP assigned to the node so that it will use the CPU kernel for Compute.
          node->SetExecutionProviderType(kCpuExecutionProvider);

          kernel = info.CreateKernel(node, config_options_);

          // undo the EP change to the value that was assigned at graph partitioning time
          node->SetExecutionProviderType(ep_type);
        } else {
          kernel = info.CreateKernel(node, config_options_);
        }

        // We currently constant fold using the CPU EP only.
        // If we can't find a CPU kernel for this node, then we can't proceed with constant folding.
        //
        // TODO(adrianlizarraga): Support constant folding with other execution providers. For example, we may be able
        // to use a CUDA kernel to constant fold operators with data types not supported by the CPU EP kernel.
        if (kernel == nullptr) {
          LOGS(logger, WARNING) << "Could not find a CPU kernel and hence "
                                << "can't constant fold " << node->OpType() << " node '" << node->Name() << "'";

          // Move on to the next candidate node
          continue;
        }

        OptimizerExecutionFrame frame(info, fetch_mlvalue_idxs);
#ifdef _WIN32
#pragma warning(push)
#pragma warning(disable : 6387)
#endif
        OpKernelContext op_kernel_context(&frame, kernel.get(), /*stream*/ nullptr, nullptr, logger);

        // Skip the current node if Compute fails so one bad constant-fold candidate does not abort
        // the entire constant folding pass.
        Status compute_status = Status::OK();
        ORT_TRY {
          compute_status = kernel->Compute(&op_kernel_context);
        }
        ORT_CATCH(const std::exception& ex) {
          ORT_HANDLE_EXCEPTION([&]() {
            LOGS(logger, WARNING) << "Exception during constant folding of " << node->OpType()
                                  << " node '" << node->Name() << "': " << ex.what()
                                  << ". Skipping constant folding for this node.";
          });
          continue;
        }

        if (!compute_status.IsOK()) {
          LOGS(logger, WARNING) << "Failure during constant folding of " << node->OpType()
                                << " node '" << node->Name() << "': " << compute_status.ErrorMessage()
                                << ". Skipping constant folding for this node.";
          continue;
        }
#ifdef _WIN32
#pragma warning(pop)
#endif

        std::vector<OrtValue> fetches;
        ORT_RETURN_IF_ERROR(frame.GetOutputs(fetches));

        // Post-execution size check: verify actual output sizes don't exceed the limit.
        // This catches cases where pre-execution shape inference couldn't determine the output size.
        if (max_output_size > 0) {
          int64_t actual_total_size = 0;
          bool size_exceeded = false;
          for (size_t fetch_idx = 0; fetch_idx < fetches.size(); ++fetch_idx) {
            if (fetches[fetch_idx].IsAllocated() && fetches[fetch_idx].IsTensor()) {
              const auto& tensor = fetches[fetch_idx].Get<Tensor>();
              if (!SafeAdd(actual_total_size, tensor.SizeInBytes(), actual_total_size)) {
                size_exceeded = true;
                break;
              }
            }
          }
          size_exceeded = size_exceeded || actual_total_size > max_output_size;

          if (size_exceeded) {
            LOGS(logger, WARNING) << "Skipping constant folding for " << node->OpType()
                                  << " node '" << node->Name()
                                  << "' because actual output size exceeds the limit ("
                                  << max_output_size << " bytes).";
            continue;
          }
        }

        // Go over all output node args and substitute them with the newly computed tensors, which will be
        // added to the graph as initializers.
        ORT_ENFORCE(fetches.size() == fetch_to_output_idx.size());
        converted_to_constant = true;
        for (size_t fetch_idx = 0; fetch_idx < fetches.size(); ++fetch_idx) {
          const auto output_idx = fetch_to_output_idx[fetch_idx];
          const auto& constant_arg_out = *node->OutputDefs()[output_idx];
          // XXX: Add support for SparseTensors outputs when we have sparse outputs
          if (!utils::HasTensorType(*constant_arg_out.TypeAsProto())) {
            LOGS(logger, INFO) << "Unsupported output type of " << constant_arg_out.Type()
                               << ". Can't constant fold " << node->OpType() << " node '" << node->Name() << "'";
            converted_to_constant = false;
            break;
          }
        }

        if (converted_to_constant) {
          for (size_t fetch_idx = 0; fetch_idx < fetches.size(); ++fetch_idx) {
            OrtValue& ort_value = fetches[fetch_idx];
            const auto output_idx = fetch_to_output_idx[fetch_idx];
            // Build the TensorProto that corresponds to the computed OrtValue and add it as initializer to the graph.
            auto* constant_arg_out = node->MutableOutputDefs()[output_idx];
            const Tensor& out_tensor = ort_value.Get<Tensor>();
            assert(out_tensor.OwnsBuffer());
            ONNX_NAMESPACE::TensorProto out_tensorproto = utils::TensorToTensorProto(
                out_tensor,
                constant_arg_out->Name(),
                /*use_tensor_buffer=*/true);

            ONNX_NAMESPACE::TensorShapeProto result_shape;
            for (auto& dim : out_tensor.Shape().GetDims()) {
              result_shape.add_dim()->set_dim_value(dim);
            }

            constant_arg_out->SetShape(result_shape);
            // Inline data does not need an OrtValue to keep a backing buffer alive.
            if (!utils::HasExternalData(out_tensorproto)) {
              ORT_THROW_IF_ERROR(graph.AddInitializedOrtValue(out_tensorproto, OrtValue()));
            } else {
              ORT_THROW_IF_ERROR(graph.AddInitializedOrtValue(out_tensorproto, ort_value));
            }
          }
        }
      }
    }

    if (converted_to_constant) {
      if (!force_update_all_shapes) {
        for (const NodeArg* output_def : node->OutputDefs()) {
          if (output_def != nullptr && output_def->Exists()) {
            updated_node_args.insert(output_def);
          }
        }
      }

      // Remove single-output node chain for inputs of the node
      auto p_ip_node = node->InputNodesBegin();
      const auto p_ip_node_end = node->InputNodesEnd();
      while (p_ip_node != p_ip_node_end) {
        const auto& input_node = *p_ip_node;
        // Update the node iterator before removing the corresponding node because removing
        // the node will invalidate the node iterator
        ++p_ip_node;
        graph_utils::RemoveNodesWithOneOutputBottomUp(graph, input_node);
      }

      // Remove the output edges of the constant node and then remove the node itself.
      graph_utils::RemoveNodeOutputEdges(graph, *node);
      graph.RemoveNode(node->Index());
      modified = true;
    }
  }

  return Status::OK();
}
}  // namespace onnxruntime
