// Copyright (c) Microsoft Corporation. All rights reserved.
// Copyright (c) Intel Corporation. All rights reserved.
// Licensed under the MIT License.

#include "core/providers/shared/utils/utils.h"
#include "core/providers/webnn/builders/helper.h"
#include "core/providers/webnn/builders/model_builder.h"
#include "core/providers/webnn/builders/op_builder_factory.h"

#include "base_op_builder.h"

namespace onnxruntime {
namespace webnn {

class MatMulNBitsBuilder : public BaseOpBuilder {
  // Add operator related.
 public:
  void AddInitializersToSkip(ModelBuilder& model_builder, const Node& node) const override;

 private:
  Status AddToModelBuilderImpl(ModelBuilder& model_builder, const Node& node,
                               const logging::Logger& logger) const override ORT_MUST_USE_RESULT;

  // Operator support related.
 private:
  bool IsOpSupportedImpl(const GraphViewer& graph_viewer, const Node& node,
                         const WebnnDeviceType /* device_type */, const logging::Logger& logger) const override;
  bool HasSupportedInputsImpl(const GraphViewer&, const Node& node,
                              const emscripten::val& wnn_limits, const logging::Logger& logger) const override;
  bool HasSupportedOutputsImpl(const Node& node, const emscripten::val& wnn_limits,
                               const logging::Logger& logger) const override;
};

void MatMulNBitsBuilder::AddInitializersToSkip(ModelBuilder& model_builder, const Node& node) const {
  // Inputs B and zero_points (if present) must be initializers.
  // For 4-bit: they are uint8 (packed pairs) and need re-registration as uint4 WebNN constants.
  // For 8-bit: B is uint8 and needs re-registration as uint8 WebNN constant with correct shape.
  //            zero_points (if present) also need re-registration.
  const auto& input_defs = node.InputDefs();
  NodeAttrHelper helper(node);
  const auto bits = helper.Get("bits", 4);

  if (bits == 8 ||
      (bits == 4 && input_defs[1]->TypeAsProto()->tensor_type().elem_type() ==
                        ONNX_NAMESPACE::TensorProto_DataType_UINT8)) {
    model_builder.AddInitializerToSkip(input_defs[1]->Name());  // B
    if (TensorExists(input_defs, 3)) {
      model_builder.AddInitializerToSkip(input_defs[3]->Name());  // zero_points
    }
  }
}

// WebNN doesn't provide a dedicated op for MatMulNBits, it can be simply decomposed by
// DequantizeLinear + Transpose + MatMul.
//
// Supports both 4-bit and 8-bit quantization:
// - 4-bit: B stored as uint8 (packed pairs), registered as 'uint4' with shape
//          [N, n_blocks_per_col, blob_size * 2].
// - 8-bit: B stored as uint8 (one element per byte), registered as 'uint8' with shape
//          [N, n_blocks_per_col, block_size].
//
// Common transformations:
// 1. scales: reshape to [N, n_blocks_per_col, 1].
// 2. zero_points: same shape as reshaped scales. If present, must be a constant initializer.
//                 Otherwise, created with default value (8 for uint4, 0 for uint8).
Status MatMulNBitsBuilder::AddToModelBuilderImpl(ModelBuilder& model_builder,
                                                 const Node& node,
                                                 const logging::Logger& logger) const {
  const auto& input_defs = node.InputDefs();
  const auto& output_defs = node.OutputDefs();
  const auto& initializers = model_builder.GetInitializerTensors();

  emscripten::val input = model_builder.GetOperand(input_defs[0]->Name());
  emscripten::val scales = model_builder.GetOperand(input_defs[2]->Name());

  std::vector<int64_t> B_shape;  // [N, n_blocks_per_col, blob_size]
  ORT_RETURN_IF_NOT(GetShape(*input_defs[1], B_shape, logger), "Cannot get B shape");

  NodeAttrHelper helper(node);
  const uint32_t K = helper.Get("K", 0);
  const uint32_t N = helper.Get("N", 0);
  const uint32_t bits = helper.Get("bits", 4);
  const uint32_t block_size = helper.Get("block_size", 32);
  const uint32_t n_blocks_per_col = SafeInt<uint32_t>(B_shape[1]);

  emscripten::val options = emscripten::val::object();
  emscripten::val dq_x = emscripten::val::undefined();
  emscripten::val x_zero_point = emscripten::val::undefined();
  const std::vector<uint32_t> x_scale_shape{N, n_blocks_per_col, 1};
  emscripten::val x_scale_shape_array = emscripten::val::array(x_scale_shape);
  const bool has_zero_points = TensorExists(input_defs, 3);

  if (bits == 4) {
    // 4-bit path: B is stored as uint8 (packed pairs), register as uint4 with doubled blob_size.
    const uint32_t double_blob_size = SafeInt<uint32_t>(B_shape[2] * 2);
    const std::vector<uint32_t> x_shape{N, n_blocks_per_col, double_blob_size};
    emscripten::val x_shape_array = emscripten::val::array(x_shape);
    emscripten::val x_desc = emscripten::val::object();
    x_desc.set("dataType", emscripten::val("uint4"));
    x_desc.set("shape", x_shape_array);
    x_desc.set("dimensions", x_shape_array);
    const auto B_tensor = *initializers.at(input_defs[1]->Name());
    ORT_RETURN_IF_ERROR(model_builder.RegisterConstant(B_tensor, dq_x, x_desc, logger));

    // zero_points for 4-bit
    emscripten::val zero_points_desc = emscripten::val::object();
    zero_points_desc.set("dataType", emscripten::val("uint4"));
    zero_points_desc.set("shape", x_scale_shape_array);
    zero_points_desc.set("dimensions", x_scale_shape_array);
    if (has_zero_points) {
      const auto zero_points_tensor = *initializers.at(input_defs[3]->Name());
      ORT_RETURN_IF_ERROR(model_builder.RegisterConstant(zero_points_tensor, x_zero_point, zero_points_desc, logger));
    } else {
      // Default zero_point for uint4 is 8
      const int8_t default_zero_point = 8;
      auto num_elements = (Product(x_scale_shape) + 1) / 2;
      emscripten::val default_zero_point_buffer = emscripten::val::global("Uint8Array").new_(num_elements);
      default_zero_point_buffer.call<void>("fill",
                                           emscripten::val(PackInt8ToUint8DoubledNibbles(
                                               default_zero_point, ONNX_NAMESPACE::TensorProto_DataType_UINT4)));
      x_zero_point =
          model_builder.GetBuilder().call<emscripten::val>("constant", zero_points_desc, default_zero_point_buffer);
    }
  } else {
    assert(bits == 8);
    // 8-bit path: B is stored as uint8 (one element per byte), register as uint8.
    const std::vector<uint32_t> x_shape{N, n_blocks_per_col, block_size};
    emscripten::val x_shape_array = emscripten::val::array(x_shape);
    emscripten::val x_desc = emscripten::val::object();
    x_desc.set("dataType", emscripten::val("uint8"));
    x_desc.set("shape", x_shape_array);
    x_desc.set("dimensions", x_shape_array);
    const auto B_tensor = *initializers.at(input_defs[1]->Name());
    ORT_RETURN_IF_ERROR(model_builder.RegisterConstant(B_tensor, dq_x, x_desc, logger));

    // zero_points for 8-bit
    emscripten::val zero_points_desc = emscripten::val::object();
    zero_points_desc.set("dataType", emscripten::val("uint8"));
    zero_points_desc.set("shape", x_scale_shape_array);
    zero_points_desc.set("dimensions", x_scale_shape_array);
    if (has_zero_points) {
      const auto zero_points_tensor = *initializers.at(input_defs[3]->Name());
      ORT_RETURN_IF_ERROR(model_builder.RegisterConstant(zero_points_tensor, x_zero_point, zero_points_desc, logger));
    } else {
      // Default zero_point for uint8 is 128 (mid-point of [0,255])
      auto num_elements = Product(x_scale_shape);
      emscripten::val default_zero_point_buffer = emscripten::val::global("Uint8Array").new_(num_elements);
      default_zero_point_buffer.call<void>("fill", 128);
      x_zero_point =
          model_builder.GetBuilder().call<emscripten::val>("constant", zero_points_desc, default_zero_point_buffer);
    }
  }

  // Prepare DequantizeLinear's x_scale input: reshape scales to [N, n_blocks_per_col, 1]
  options.set("label", node.Name() + "_reshape_scales");
  emscripten::val x_scale =
      model_builder.GetBuilder().call<emscripten::val>("reshape", scales, x_scale_shape_array, options);

  // DequantizeLinear
  options.set("label", node.Name() + "_dequantizeLinear");
  emscripten::val dq =
      model_builder.GetBuilder().call<emscripten::val>("dequantizeLinear", dq_x, x_scale, x_zero_point, options);

  // Reshape DequantizeLinear from [N, n_blocks_per_col, block_size] to 2D [N, K].
  // MatMulNBits pads K up to n_blocks_per_col * block_size when K is not an exact
  // multiple of block_size, so reshape to the (possibly padded) width first and then
  // slice off the padding columns below to obtain exactly [N, K].
  const uint32_t padded_K = n_blocks_per_col * block_size;
  options.set("label", node.Name() + "_reshape_dequantizeLinear");
  const std::vector<uint32_t> new_dq_shape{N, padded_K};
  emscripten::val new_dq_shape_array = emscripten::val::array(new_dq_shape);
  emscripten::val dq_reshaped =
      model_builder.GetBuilder().call<emscripten::val>("reshape", dq, new_dq_shape_array, options);

  // Discard the K-padding columns (only present when K % block_size != 0): slice [0:N, 0:K].
  if (padded_K != K) {
    options.set("label", node.Name() + "_slice_dequantizeLinear");
    const std::vector<uint32_t> slice_starts{0, 0};
    const std::vector<uint32_t> slice_sizes{N, K};
    dq_reshaped = model_builder.GetBuilder().call<emscripten::val>(
        "slice", dq_reshaped, emscripten::val::array(slice_starts), emscripten::val::array(slice_sizes), options);
  }

  // Transpose reshaped DequantizeLinear to [K, N]
  options.set("label", node.Name() + "_transpose_dequantizeLinear");
  emscripten::val dq_transposed = model_builder.GetBuilder().call<emscripten::val>("transpose", dq_reshaped, options);

  // MatMul
  options.set("label", node.Name() + "_matmul");
  emscripten::val output = model_builder.GetBuilder().call<emscripten::val>("matmul", input, dq_transposed, options);

  // Add output with bias if present
  if (TensorExists(input_defs, 5)) {
    emscripten::val bias = model_builder.GetOperand(input_defs[5]->Name());
    options.set("label", node.Name() + "_add_bias");
    output = model_builder.GetBuilder().call<emscripten::val>("add", output, bias, options);
  }

  model_builder.AddOperand(output_defs[0]->Name(), std::move(output));

  return Status::OK();
}

bool MatMulNBitsBuilder::IsOpSupportedImpl(const GraphViewer& graph_viewer,
                                           const Node& node,
                                           const WebnnDeviceType /* device_type */,
                                           const logging::Logger& logger) const {
  const auto& name = node.Name();
  const auto& input_defs = node.InputDefs();

  // Inputs B and zero_points (if present) must be initializers
  if (!graph_viewer.GetConstantInitializer(input_defs[1]->Name())) {  // B
    LOGS(logger, VERBOSE) << "Input B of MatMulNBits [" << name << "] must be known as initializer";
    return false;
  }
  if (TensorExists(input_defs, 3) && !graph_viewer.GetConstantInitializer(input_defs[3]->Name())) {  // zero_points
    LOGS(logger, VERBOSE) << "Input zero_points of MatMulNBits [" << name << "] must be known as initializer";
    return false;
  }

  // WebNN doesn't support g_idx input
  if (TensorExists(input_defs, 4)) {  // g_idx
    LOGS(logger, VERBOSE) << "Input g_idx of MatMulNBits [" << name << "] is not supported";
    return false;
  }

  NodeAttrHelper helper(node);
  const auto bits = helper.Get("bits", 4);
  if (bits != 4 && bits != 8) {
    LOGS(logger, VERBOSE) << "Only 4-bit and 8-bit quantization are supported for MatMulNBits [" << name
                          << "], got bits=" << bits;
    return false;
  }

  // A fused activation (activation="swiglu", CUDA only) halves the output width; WebNN builds the plain projection.
  if (!helper.Get("activation", std::string()).empty()) {
    LOGS(logger, VERBOSE) << "The activation attribute of MatMulNBits [" << name << "] is not supported";
    return false;
  }

  return true;
}

bool MatMulNBitsBuilder::HasSupportedInputsImpl(const GraphViewer&,
                                                const Node& node, const emscripten::val& wnn_limits,
                                                const logging::Logger& logger) const {
  const auto& input_defs = node.InputDefs();
  const std::string_view op_type = node.OpType();
  std::vector<int64_t> input_shape;
  if (!GetShape(*input_defs[0], input_shape, logger)) {
    return false;
  }

  int32_t A_type = 0;
  int32_t B_type = 0;
  int32_t scales_type = 0;
  int32_t zero_points_type = 0;
  if (!GetType(*input_defs[0], A_type, logger) ||
      !GetType(*input_defs[1], B_type, logger) ||
      !GetType(*input_defs[2], scales_type, logger)) {
    return false;
  }

  const bool has_zero_points = TensorExists(input_defs, 3);
  if (has_zero_points && !GetType(*input_defs[3], zero_points_type, logger)) {
    return false;
  }

  InlinedVector<int32_t, 2> input_types = {A_type, scales_type};
  if (!AreDataTypesSame(op_type, input_types, logger)) {
    return false;
  }

  if (A_type != ONNX_NAMESPACE::TensorProto_DataType_FLOAT && A_type != ONNX_NAMESPACE::TensorProto_DataType_FLOAT16) {
    LOGS(logger, VERBOSE) << "WebNN only supports float32 or float16 data type for input A of MatMulNBits";
    return false;
  }
  if (B_type != ONNX_NAMESPACE::TensorProto_DataType_UINT8) {
    LOGS(logger, VERBOSE) << "WebNN only supports uint8 data type for input B of MatMulNBits";
    return false;
  }
  if (has_zero_points && zero_points_type != ONNX_NAMESPACE::TensorProto_DataType_UINT8) {
    LOGS(logger, VERBOSE) << "WebNN only supports uint8 data type for input zero_points of MatMulNBits";
    return false;
  }

  // Determine the WebNN data type based on the bits attribute.
  // For 4-bit: data is packed uint4. For 8-bit: data is plain uint8.
  NodeAttrHelper attr_helper(node);
  const auto bits = attr_helper.Get("bits", 4);
  const int32_t dq_input_type = (bits == 8) ? ONNX_NAMESPACE::TensorProto_DataType_UINT8
                                            : ONNX_NAMESPACE::TensorProto_DataType_UINT4;

  // Ensure the quantized data type is supported by WebNN's dequantizeLinear op.
  // Also check that the zero_point type is supported (same type as quantized input).
  // Input rank: Only the rank of the first input (A) is flexible. Verify that its rank is supported by
  //             WebNN's matmul op.
  return IsDataTypeSupportedByOp("DequantizeLinear", dq_input_type,
                                 wnn_limits, "input", "x", logger) &&
         IsDataTypeSupportedByOp("DequantizeLinear", dq_input_type,
                                 wnn_limits, "zeroPoint", "x_zero_point", logger) &&
         IsRankSupportedByWebNNOp(wnn_limits, "matmul", "a", input_shape.size(), node.Name(), logger);
}

bool MatMulNBitsBuilder::HasSupportedOutputsImpl(const Node& node, const emscripten::val& wnn_limits,
                                                 const logging::Logger& logger) const {
  const auto& output_defs = node.OutputDefs();

  int32_t output_type = 0;
  if (!GetType(*output_defs[0], output_type, logger)) {
    return false;
  }

  if (output_type != ONNX_NAMESPACE::TensorProto_DataType_FLOAT &&
      output_type != ONNX_NAMESPACE::TensorProto_DataType_FLOAT16) {
    LOGS(logger, VERBOSE) << "WebNN only supports float32 or float16 data type for output of MatMulNBits";
    return false;
  }

  return true;
}

void CreateMatMulNBitsOpBuilder(const std::string& op_type, OpBuilderRegistrations& op_registrations) {
  op_registrations.builders.push_back(std::make_unique<MatMulNBitsBuilder>());
  op_registrations.op_builder_map.emplace(op_type, op_registrations.builders.back().get());
}

}  // namespace webnn
}  // namespace onnxruntime
