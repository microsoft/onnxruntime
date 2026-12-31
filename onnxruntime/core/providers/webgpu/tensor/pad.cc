// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <algorithm>
#include <limits>
#include <string>
#include <vector>

#include "core/util/math.h"
#include "core/providers/webgpu/string_macros.h"
#include "core/providers/webgpu/tensor/pad.h"
#include "core/providers/webgpu/shader_helper.h"
#include "core/providers/webgpu/webgpu_supported_types.h"
#include "core/providers/webgpu/webgpu_utils.h"

namespace onnxruntime {
namespace webgpu {

Status PadProgram::GenerateShaderCode(ShaderHelper& shader) const {
  if (is_packed_byte_) {
    return GeneratePackedByteShaderCode(shader);
  }

  const ShaderVariableHelper* data = nullptr;
  if (!dim_value_zero_) {
    data = &shader.AddInput("data", ShaderUsage::UseUniform | ShaderUsage::UseShapeAndStride);
  }
  const auto& output = shader.AddOutput("output", ShaderUsage::UseUniform | ShaderUsage::UseShapeAndStride | ShaderUsage::UseValueTypeAlias);

  return WGSL_TEMPLATE_APPLY(shader, "tensor/pad.wgsl.template",
                             WGSL_TEMPLATE_PARAMETER(dim_value_zero, dim_value_zero_),
                             WGSL_TEMPLATE_PARAMETER(is_float16, is_float16_),
                             WGSL_TEMPLATE_PARAMETER(pad_mode, mode_),
                             WGSL_TEMPLATE_OPTIONAL_VARIABLE(data, data),
                             WGSL_TEMPLATE_VARIABLE(output, output));
}

// uint8, int8 and bool tensors are stored four elements per u32 word, so each invocation computes
// four consecutive output elements and writes them as one word. The input and output are flattened
// to packed words, and their logical shapes come from indices variables. pad.wgsl.template only
// takes shader variables, so this path is generated here. The per-axis index math matches the
// template.
Status PadProgram::GeneratePackedByteShaderCode(ShaderHelper& shader) const {
  const ShaderVariableHelper* data = nullptr;
  if (!dim_value_zero_) {
    data = &shader.AddInput("data", ShaderUsage::None);
  }
  const auto& output = shader.AddOutput("output", ShaderUsage::None);

  // SetByOffset takes the four elements as vec4<bool> for bool and as vec4<u32> for uint8 and int8.
  // The setter generated for a segmented output does not convert its argument, so the types must
  // match. GetByOffset returns vec4<bool> for bool and the packed u32 word for uint8 and int8.
  const bool is_bool = Outputs()[0].var_type == ProgramVariableDataType::Boolx4;

  // The constant value is already reduced to its byte on the host. output_size is not 0 here, and
  // this form of the word count cannot overflow.
  shader.MainFunctionBody() << shader.GuardAgainstOutOfBoundsWorkgroupSizes("(uniforms.output_size - 1u) / 4u + 1u")
                            << (is_bool ? "  var value = vec4<bool>(uniforms.constant_value != 0u);\n"
                                        : "  var value = vec4<u32>(uniforms.constant_value);\n");

  if (!dim_value_zero_) {
    const auto& data_indices = shader.AddIndices("data_indices");
    const auto& output_indices = shader.AddIndices("output_indices");
    const int rank = output_indices.Rank();
    // Call Rank() on data_indices to ensure its shape/stride uniforms are emitted even when
    // non-constant modes don't call data_indices.IndicesGet(...) for data_indices_shape.
    ORT_IGNORE_RETURN_VALUE(data_indices.Rank());

    // Returns the input element offset that output element `output_offset` reads, or
    // USE_CONSTANT_VALUE if the element takes the constant value.
    auto& impl = shader.AdditionalImplementation();
    impl << "const USE_CONSTANT_VALUE = 0xFFFFFFFFu;\n"
         << "fn get_input_offset(output_offset: u32) -> u32 {\n"
         << "  let output_indices = " << output_indices.OffsetToIndices("output_offset") << ";\n"
         << "  var input_offset = u32(0);\n"
         << "  var in_coord = i32(0);\n"
         << "  for (var dim = 0; dim < " << rank << "; dim++) {\n"
         << "    let output_index = i32(" << output_indices.IndicesGet("output_indices", "dim") << ");\n"
         << "    let lower_pads = " << GetElementAt("uniforms.lower_pads", "dim", rank) << ";\n";
    switch (mode_) {
      case Mode::Constant:
        impl << "    let data_shape = i32(" << data_indices.IndicesGet("uniforms.data_indices_shape", "dim") << ");\n"
             << "    if (output_index < lower_pads) {\n"
             << "      return USE_CONSTANT_VALUE;\n"
             << "    }\n"
             << "    let coord = u32(output_index) - u32(lower_pads);\n"
             << "    if (coord >= u32(data_shape)) {\n"
             << "      return USE_CONSTANT_VALUE;\n"
             << "    }\n"
             << "    in_coord = i32(coord);\n";
        break;
      case Mode::Edge:
        impl << "    let axis_offset = " << GetElementAt("uniforms.input_offsets", "dim", rank) << ";\n"
             << "    let effective_extent = " << GetElementAt("uniforms.effective_extents", "dim", rank) << ";\n"
             << "    in_coord = axis_offset + clamp(output_index - lower_pads, 0, effective_extent - 1);\n";
        break;
      case Mode::Reflect:
        impl << "    let axis_offset = " << GetElementAt("uniforms.input_offsets", "dim", rank) << ";\n"
             << "    let effective_extent = " << GetElementAt("uniforms.effective_extents", "dim", rank) << ";\n"
             << "    if (effective_extent == 1) {\n"
             << "      in_coord = axis_offset;\n"
             << "    } else {\n"
             << "      let rel_coord = output_index - lower_pads;\n"
             << "      let dist = u32(select(rel_coord, -rel_coord, rel_coord < 0));\n"
             << "      let period = 2u * u32(effective_extent - 1);\n"
             << "      var rem = dist % period;\n"
             << "      if (rem >= u32(effective_extent)) {\n"
             << "        rem = period - rem;\n"
             << "      }\n"
             << "      in_coord = axis_offset + i32(rem);\n"
             << "    }\n";
        break;
      case Mode::Wrap:
        impl << "    let axis_offset = " << GetElementAt("uniforms.input_offsets", "dim", rank) << ";\n"
             << "    let effective_extent = " << GetElementAt("uniforms.effective_extents", "dim", rank) << ";\n"
             << "    let rel_coord = output_index - lower_pads;\n"
             << "    let wrapped = rel_coord % effective_extent;\n"
             << "    in_coord = axis_offset + select(wrapped, wrapped + effective_extent, wrapped < 0);\n";
        break;
      default:
        return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT, "Unsupported pad mode: ", static_cast<int>(mode_));
    }
    if (rank > 1) {
      // The stride of the innermost axis is 1 and is not part of the stride uniform.
      impl << "    if (dim < " << rank - 1 << ") {\n"
           << "      input_offset += u32(in_coord) * " << GetElementAt("uniforms.data_indices_stride", "dim", rank - 1) << ";\n"
           << "    } else {\n"
           << "      input_offset += u32(in_coord);\n"
           << "    }\n";
    } else {
      impl << "    input_offset += u32(in_coord);\n";
    }
    impl << "  }\n"
         << "  return input_offset;\n"
         << "}\n";

    const std::string input_word = data->GetByOffset("input_offset / 4u");
    if (word_aligned_) {
      // The four output elements are the four elements of one input word, or all take the constant value.
      shader.MainFunctionBody() << "  let input_offset = get_input_offset(global_idx * 4u);\n"
                                << "  if (input_offset != USE_CONSTANT_VALUE) {\n"
                                << "    value = " << (is_bool ? input_word : MakeString("unpack4xU8(", input_word, ")")) << ";\n"
                                << "  }\n";
    } else {
      const std::string input_element =
          is_bool ? MakeString(input_word, "[input_offset % 4u]")
                  : MakeString("(", input_word, " >> ((input_offset % 4u) * 8u)) & 0xFFu");
      shader.MainFunctionBody() << "  for (var i = 0u; i < 4u; i++) {\n"
                                << "    let output_offset = global_idx * 4u + i;\n"
                                << "    if (output_offset >= uniforms.output_size) {\n"
                                << "      break;\n"
                                << "    }\n"
                                << "    let input_offset = get_input_offset(output_offset);\n"
                                << "    if (input_offset != USE_CONSTANT_VALUE) {\n"
                                << "      value[i] = " << input_element << ";\n"
                                << "    }\n"
                                << "  }\n";
    }
  }

  // SetByOffset packs the four byte lanes into one u32 word.
  shader.MainFunctionBody() << "  " << output.SetByOffset("global_idx", "value") << "\n";
  return Status::OK();
}

Status Pad::ComputeInternal(ComputeContext& context) const {
  const Tensor* input_tensor = context.Input<Tensor>(0);
  auto const& input_shape = input_tensor->Shape();
  size_t dimension_count = input_shape.NumDimensions();

  const PadsVector* p_pads = &pads_;
  const PadsVector* p_slices = &slices_;

  PadsVector pads;
  PadsVector slices;
  // kOnnxDomain Pad opset >= 11 (Or) kMsDomain opset == 1
  if (is_dynamic_) {
    size_t data_rank = input_tensor->Shape().NumDimensions();

    const Tensor* pads_tensor = context.Input<Tensor>(1);
    auto pads_tensor_dims = pads_tensor->Shape().GetDims();
    ORT_ENFORCE(pads_tensor_dims.size() == 1 || (pads_tensor_dims.size() == 2 && pads_tensor_dims[0] == 1),
                "Pads tensor should be a 1D tensor of shape [2 * num_axes] "
                "or a 2D tensor of shape [1, 2 * num_axes]");

    const auto pads_data = pads_tensor->DataAsSpan<int64_t>();

    // Compute Pads by applying axes if specified otherwise copy the supplied pads.
    PadBase::ComputePadsImpl(context.KernelContext(), data_rank, pads_data, pads);

    // Separate out any negative pads into the slices array
    PadBase::SeparateNegativeToSlices(pads, slices);

    p_pads = &pads;
    p_slices = &slices;
  }

  auto output_dims(input_shape.AsShapeVector());
  ORT_RETURN_IF_NOT(dimension_count > 0, "Input tensor has no dimensions");
  ORT_ENFORCE(dimension_count * 2 == p_pads->size(), "'pads' attribute has wrong number of values");

  // Calculate output dimensions and post-slice effective extents in int64.
  std::vector<int64_t> lower_pads_i64(dimension_count);
  std::vector<int64_t> effective_extents_i64(dimension_count);
  bool dim_value_zero = false;
  bool no_effective_data = false;
  for (size_t i = 0; i < dimension_count; i++) {
    if (input_shape[i] == 0) {
      dim_value_zero = true;
    }
    // SeparateNegativeToSlices guarantees at most one of pads[k] and slices[k] is non-zero.
    const int64_t lower_pad = (*p_pads)[i] + (*p_slices)[i];
    const int64_t upper_pad = (*p_pads)[i + dimension_count] + (*p_slices)[i + dimension_count];
    lower_pads_i64[i] = lower_pad;

    int64_t dim_plus_lower = 0;
    int64_t output_dim = 0;
    bool output_dim_ok = SafeAdd(input_shape[i], lower_pad, dim_plus_lower) &&
                         SafeAdd(dim_plus_lower, upper_pad, output_dim);
    if (!output_dim_ok) {
      int64_t total_pad = 0;
      output_dim_ok = SafeAdd(lower_pad, upper_pad, total_pad) &&
                      SafeAdd(input_shape[i], total_pad, output_dim);
    }
    ORT_RETURN_IF_NOT(output_dim_ok,
                      "Pad output dimension overflows int64 for axis ", i);
    ORT_RETURN_IF_NOT(output_dim >= 0,
                      "Pad output dimension cannot be negative. Got ", output_dim, " for axis ", i);
    output_dims[i] = output_dim;

    int64_t after_begin_slice = 0;
    int64_t effective_extent_raw = 0;
    const bool slice_underflow = !SafeAdd(input_shape[i], (*p_slices)[i], after_begin_slice) ||
                                 !SafeAdd(after_begin_slice, (*p_slices)[i + dimension_count], effective_extent_raw);
    const int64_t effective_extent = slice_underflow ? 0 : std::max<int64_t>(effective_extent_raw, 0LL);
    if (effective_extent == 0) {
      no_effective_data = true;
    }
    effective_extents_i64[i] = effective_extent;
  }
  TensorShape output_shape(output_dims);

  const bool output_is_empty =
      std::any_of(output_dims.begin(), output_dims.end(), [](int64_t d) { return d == 0; });

  // special case when there is a dim value of 0 in the shape. behavior depends on mode
  if (dim_value_zero) {
    if (mode_ == Mode::Wrap) {
      for (size_t i = 0; i < dimension_count; ++i) {
        if (input_shape[i] == 0 && output_shape[i] > 0) {
          return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL,
                                 "Cannot use 'wrap' mode to pad dimension with a value of 0. Input shape:",
                                 input_shape);
        }
      }
    } else {
      ORT_RETURN_IF_ERROR(PadBase::HandleDimValueZero(mode_, input_shape, output_shape));
    }
  } else if (no_effective_data) {
    if (mode_ == Mode::Constant) {
      // No effective input data remains after cropping; fill output with the constant value.
      dim_value_zero = true;
    } else if (!output_is_empty) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL,
                             "Pad: invalid mode: ", static_cast<int>(mode_), " with zero effective input extent");
    }
  }

  // Empty outputs do not dispatch a shader; return early without enforcing shader-only int32 bounds.
  // Note: context.Output() still computes TensorShape::Size(), so shapes whose leading dimensions
  // overflow int64 before a trailing 0 are still subject to shared tensor sizing limits.
  if (output_is_empty) {
    context.Output(0, output_shape);
    return Status::OK();
  }
  uint32_t output_size = 1;
  for (int64_t dim : output_dims) {
    ORT_RETURN_IF_NOT(dim <= static_cast<int64_t>(std::numeric_limits<uint32_t>::max() / output_size),
                      "WebGPU Pad output element count exceeds uint32 range for output shape ", output_shape);
    output_size *= static_cast<uint32_t>(dim);
  }

  // Validate and narrow shader uniforms only when dispatching a compute pass.
  // For non-constant modes, pass pre_pad = (*p_pads)[i] (>= 0) directly in lower_pads so shaders
  // avoid computing lower_pads + input_offset per axis.
  std::vector<int32_t> lower_pads(dimension_count, 0);
  const bool use_slice_uniforms = !dim_value_zero && mode_ != Mode::Constant;
  std::vector<int32_t> effective_extents;
  std::vector<int32_t> input_offsets;
  if (use_slice_uniforms) {
    effective_extents.resize(dimension_count);
    input_offsets.resize(dimension_count);
  }
  if (!dim_value_zero) {
    for (size_t i = 0; i < dimension_count; ++i) {
      const int64_t shader_lower_pad = mode_ == Mode::Constant ? lower_pads_i64[i] : (*p_pads)[i];
      ORT_RETURN_IF_NOT(shader_lower_pad >= std::numeric_limits<int32_t>::min() &&
                            shader_lower_pad <= std::numeric_limits<int32_t>::max(),
                        "WebGPU Pad only supports lower pads in the int32 range. Got ", shader_lower_pad,
                        " for axis ", i);
      lower_pads[i] = static_cast<int32_t>(shader_lower_pad);
      ORT_RETURN_IF_NOT(input_shape[i] <= std::numeric_limits<int32_t>::max() &&
                            output_dims[i] <= std::numeric_limits<int32_t>::max(),
                        "WebGPU Pad only supports dimensions in the int32 range. Got input ",
                        input_shape[i], " and output ", output_dims[i], " for axis ", i);
      if (use_slice_uniforms) {
        ORT_RETURN_IF_NOT((*p_slices)[i] >= -static_cast<int64_t>(std::numeric_limits<int32_t>::max()),
                          "WebGPU Pad only supports input offsets in the int32 range. Got slice ",
                          (*p_slices)[i], " for axis ", i);
        ORT_RETURN_IF_NOT(effective_extents_i64[i] <= std::numeric_limits<int32_t>::max(),
                          "WebGPU Pad only supports effective extents in the int32 range. Got extent ",
                          effective_extents_i64[i], " for axis ", i);
        effective_extents[i] = static_cast<int32_t>(effective_extents_i64[i]);
        input_offsets[i] = static_cast<int32_t>(-(*p_slices)[i]);
      }
    }
  }

  auto* output_tensor = context.Output(0, output_shape);

  // Read constant value and bitcast to uint32.
  uint32_t value_uint32 = 0;
  const auto data_type = input_tensor->GetElementType();
  bool is_float16 = data_type == ONNX_NAMESPACE::TensorProto_DataType_FLOAT16;
  bool is_packed_byte = data_type == ONNX_NAMESPACE::TensorProto_DataType_UINT8 ||
                        data_type == ONNX_NAMESPACE::TensorProto_DataType_INT8 ||
                        data_type == ONNX_NAMESPACE::TensorProto_DataType_BOOL;
  const Tensor* value_tensor = context.Input<Tensor>(2);
  if (!is_dynamic_) {
    if (is_float16) {
      uint16_t value = math::floatToHalf(value_);
      std::memcpy(&value_uint32, &value, sizeof(value));
    } else {
      std::memcpy(&value_uint32, &value_, sizeof(value_uint32));
    }
  } else if (value_tensor) {
    ORT_ENFORCE(value_tensor->DataType() == input_tensor->DataType() && value_tensor->Shape().Size() == 1,
                "Value tensor should be a 1D tensor of size 1 with the same type as that of the input tensor");
    switch (data_type) {
      case ONNX_NAMESPACE::TensorProto_DataType_FLOAT16: {
        uint16_t value = value_tensor->Data<MLFloat16>()[0].val;
        std::memcpy(&value_uint32, &value, sizeof(value));
      } break;
      case ONNX_NAMESPACE::TensorProto_DataType_INT32:
      case ONNX_NAMESPACE::TensorProto_DataType_FLOAT:
      case ONNX_NAMESPACE::TensorProto_DataType_UINT32:
        std::memcpy(&value_uint32, value_tensor->DataRaw(), sizeof(value_uint32));
        break;
      case ONNX_NAMESPACE::TensorProto_DataType_UINT8:
      case ONNX_NAMESPACE::TensorProto_DataType_INT8:
      case ONNX_NAMESPACE::TensorProto_DataType_BOOL:
        // Keep the raw byte; the packed-byte shader copies bytes without interpreting them.
        value_uint32 = *static_cast<const uint8_t*>(value_tensor->DataRaw());
        break;
      default:
        return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT, "Unsupported input type: ", static_cast<int>(data_type));
    }
  }

  // If the innermost axis and both of its pads are multiples of 4, so is every output row, and each
  // output word maps to one whole input word or to the constant value. For edge, reflect and wrap
  // this holds only when the innermost axis is not padded.
  bool word_aligned = false;
  if (is_packed_byte && !dim_value_zero && dimension_count > 0) {
    const size_t last = dimension_count - 1;
    const int64_t last_lower_pad = lower_pads_i64[last];
    const int64_t last_upper_pad = output_dims[last] - input_shape[last] - last_lower_pad;
    word_aligned = input_shape[last] % 4 == 0 && last_lower_pad % 4 == 0 && last_upper_pad % 4 == 0 &&
                   (mode_ == Mode::Constant || (last_lower_pad == 0 && last_upper_pad == 0));
  }

  PadProgram program{mode_, dim_value_zero, is_float16, is_packed_byte, word_aligned};
  if (is_packed_byte) {
    // Four 8-bit elements per u32 word, one output word per invocation.
    const uint32_t output_word_count = CeilDiv<uint32_t>(output_size, 4u);
    if (!dim_value_zero) {
      program.AddInput({input_tensor, ProgramTensorMetadataDependency::Type, ProgramInput::Flatten, 4})
          .AddIndices(input_shape);
    }
    program.AddOutput({output_tensor, ProgramTensorMetadataDependency::Type, ProgramOutput::Flatten, 4})
        .SetDispatchGroupSize(CeilDiv<uint32_t>(output_word_count, WORKGROUP_SIZE));
    if (!dim_value_zero) {
      program.AddIndices(output_shape);
    }
  } else {
    if (!dim_value_zero) {
      program.AddInput({input_tensor, ProgramTensorMetadataDependency::Rank});
    }
    program.AddOutput({output_tensor, ProgramTensorMetadataDependency::TypeAndRank})
        .SetDispatchGroupSize(CeilDiv<uint32_t>(output_size, WORKGROUP_SIZE));
  }
  program.CacheHint(std::to_string(static_cast<int>(mode_)), dim_value_zero, word_aligned)
      .AddUniformVariables({{gsl::span<const int32_t>(lower_pads.data(), lower_pads.size())},
                            {output_size},
                            {value_uint32},
                            use_slice_uniforms ? ProgramUniformVariableValue{gsl::span<const int32_t>(effective_extents)}
                                               : ProgramUniformVariableValue{},
                            use_slice_uniforms ? ProgramUniformVariableValue{gsl::span<const int32_t>(input_offsets)}
                                               : ProgramUniformVariableValue{}});

  return context.RunProgram(program);
}

namespace {

// Opset 2-10 Pad only allows floating-point types, so the 8-bit types are added from opset 11.
// The schema allows bool from opset 13.
std::vector<MLDataType> PadTypeConstraints(int since_version) {
  std::vector<MLDataType> types = WebGpuSupportedNumberTypes();
  types.push_back(DataTypeImpl::GetTensorType<uint8_t>());
  types.push_back(DataTypeImpl::GetTensorType<int8_t>());
  if (since_version >= 13) {
    types.push_back(DataTypeImpl::GetTensorType<bool>());
  }
  return types;
}

}  // namespace

ONNX_OPERATOR_VERSIONED_KERNEL_EX(
    Pad,
    kOnnxDomain,
    2, 10,
    kWebGpuExecutionProvider,
    (*KernelDefBuilder::Create())
        .TypeConstraint("T", WebGpuSupportedNumberTypes()),
    Pad);
ONNX_OPERATOR_VERSIONED_KERNEL_EX(
    Pad,
    kOnnxDomain,
    11, 12,
    kWebGpuExecutionProvider,
    (*KernelDefBuilder::Create())
        .InputMemoryType(OrtMemTypeCPUInput, 1)
        .InputMemoryType(OrtMemTypeCPUInput, 2)
        .TypeConstraint("T", PadTypeConstraints(11)),
    Pad);
ONNX_OPERATOR_VERSIONED_KERNEL_EX(
    Pad,
    kOnnxDomain,
    13, 17,
    kWebGpuExecutionProvider,
    (*KernelDefBuilder::Create())
        .InputMemoryType(OrtMemTypeCPUInput, 1)
        .InputMemoryType(OrtMemTypeCPUInput, 2)
        .TypeConstraint("T", PadTypeConstraints(13)),
    Pad);
ONNX_OPERATOR_VERSIONED_KERNEL_EX(
    Pad,
    kOnnxDomain,
    18, 18,
    kWebGpuExecutionProvider,
    (*KernelDefBuilder::Create())
        .InputMemoryType(OrtMemTypeCPUInput, 1)
        .InputMemoryType(OrtMemTypeCPUInput, 2)
        .InputMemoryType(OrtMemTypeCPUInput, 3)
        .TypeConstraint("T", PadTypeConstraints(18)),
    Pad);
ONNX_OPERATOR_VERSIONED_KERNEL_EX(
    Pad,
    kOnnxDomain,
    19, 20,
    kWebGpuExecutionProvider,
    (*KernelDefBuilder::Create())
        .InputMemoryType(OrtMemTypeCPUInput, 1)
        .InputMemoryType(OrtMemTypeCPUInput, 2)
        .InputMemoryType(OrtMemTypeCPUInput, 3)
        .TypeConstraint("T", PadTypeConstraints(19)),
    Pad);
ONNX_OPERATOR_VERSIONED_KERNEL_EX(
    Pad,
    kOnnxDomain,
    21, 22,
    kWebGpuExecutionProvider,
    (*KernelDefBuilder::Create())
        .InputMemoryType(OrtMemTypeCPUInput, 1)
        .InputMemoryType(OrtMemTypeCPUInput, 2)
        .InputMemoryType(OrtMemTypeCPUInput, 3)
        .TypeConstraint("T", PadTypeConstraints(21)),
    Pad);
ONNX_OPERATOR_VERSIONED_KERNEL_EX(
    Pad,
    kOnnxDomain,
    23, 23,
    kWebGpuExecutionProvider,
    (*KernelDefBuilder::Create())
        .InputMemoryType(OrtMemTypeCPUInput, 1)
        .InputMemoryType(OrtMemTypeCPUInput, 2)
        .InputMemoryType(OrtMemTypeCPUInput, 3)
        .TypeConstraint("T", PadTypeConstraints(23)),
    Pad);
ONNX_OPERATOR_VERSIONED_KERNEL_EX(
    Pad,
    kOnnxDomain,
    24, 24,
    kWebGpuExecutionProvider,
    (*KernelDefBuilder::Create())
        .InputMemoryType(OrtMemTypeCPUInput, 1)
        .InputMemoryType(OrtMemTypeCPUInput, 2)
        .InputMemoryType(OrtMemTypeCPUInput, 3)
        .TypeConstraint("T", PadTypeConstraints(24)),
    Pad);
ONNX_OPERATOR_VERSIONED_KERNEL_EX(
    Pad,
    kOnnxDomain,
    25, 29,
    kWebGpuExecutionProvider,
    (*KernelDefBuilder::Create())
        .InputMemoryType(OrtMemTypeCPUInput, 1)
        .InputMemoryType(OrtMemTypeCPUInput, 2)
        .InputMemoryType(OrtMemTypeCPUInput, 3)
        .TypeConstraint("T", PadTypeConstraints(25)),
    Pad);
// ONNX Pad 30 expands the allowed tensor types; keep the WebGPU whitelist limited
// to the types implemented by PadTypeConstraints().
ONNX_OPERATOR_KERNEL_EX(
    Pad,
    kOnnxDomain,
    30,
    kWebGpuExecutionProvider,
    (*KernelDefBuilder::Create())
        .InputMemoryType(OrtMemTypeCPUInput, 1)
        .InputMemoryType(OrtMemTypeCPUInput, 2)
        .InputMemoryType(OrtMemTypeCPUInput, 3)
        .TypeConstraint("T", PadTypeConstraints(30)),
    Pad);

}  // namespace webgpu
}  // namespace onnxruntime
