// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <memory>
#include <string>
#include <sstream>
#include <variant>

#include "core/session/onnxruntime_c_api.h"

#include "core/providers/webgpu/shader_helper.h"
#include "core/providers/webgpu/program.h"
#include "core/providers/webgpu/program_cache_key.h"
#include <cstring>
#include "core/providers/webgpu/string_utils.h"
#include "core/providers/webgpu/string_macros.h"
#include "core/providers/webgpu/webgpu_context.h"

namespace onnxruntime {
namespace webgpu {

ShaderHelper::ShaderHelper(const ProgramBase& program,
                           const ProgramMetadata& program_metadata,
                           const WebGpuContext& webgpu_context,
                           const std::span<uint32_t> inputs_segments,
                           const std::span<uint32_t> outputs_segments,
                           uint32_t dispatch_group_size_x,
                           uint32_t dispatch_group_size_y,
                           uint32_t dispatch_group_size_z)
    : webgpu_context_{webgpu_context},
      limits_{webgpu_context.DeviceLimits()},
      inputs_segments_{inputs_segments},
      outputs_segments_{outputs_segments},
      dispatch_group_size_x_{dispatch_group_size_x},
      dispatch_group_size_y_{dispatch_group_size_y},
      dispatch_group_size_z_{dispatch_group_size_z},
      program_{program},
      program_metadata_{program_metadata},
      additional_implementation_ss_{kStringInitialSizeShaderSourceCodeAdditionalImplementation},
      main_function_prologue_ss_{1024},
      body_ss_{kStringInitialSizeShaderSourceCodeMain} {}

Status ShaderHelper::Init() {
  // dispatch group size is normalized so no need to validate it here
  ORT_RETURN_IF_NOT(!program_.UseSubgroupId() ||
                        (webgpu_context_.DeviceHasFeature(wgpu::FeatureName::Subgroups) &&
                         webgpu_context_.Instance().HasWGSLLanguageFeature(wgpu::WGSLLanguageFeatureName::SubgroupId)),
                    "Program ", program_.Name(), " requires subgroups and the subgroup_id WGSL language feature.");

  // validate workgroup size
  // normalize 0 (meaning "use default") the same way GenerateSourceCode() does, so validation
  // below reflects the effective workgroup size that will actually be used in the shader.
  auto workgroup_size_x = program_.WorkgroupSizeX() == 0 ? uint32_t(WORKGROUP_SIZE) : program_.WorkgroupSizeX();
  auto workgroup_size_y = program_.WorkgroupSizeY() == 0 ? uint32_t(1) : program_.WorkgroupSizeY();
  auto workgroup_size_z = program_.WorkgroupSizeZ() == 0 ? uint32_t(1) : program_.WorkgroupSizeZ();

  ORT_RETURN_IF_NOT(workgroup_size_x <= limits_.maxComputeWorkgroupSizeX &&
                        workgroup_size_y <= limits_.maxComputeWorkgroupSizeY &&
                        workgroup_size_z <= limits_.maxComputeWorkgroupSizeZ,
                    "Workgroup size exceeds the maximum allowed size [",
                    limits_.maxComputeWorkgroupSizeX, ", ",
                    limits_.maxComputeWorkgroupSizeY, ", ",
                    limits_.maxComputeWorkgroupSizeZ, "]");

  ORT_RETURN_IF_NOT(workgroup_size_x * workgroup_size_y * workgroup_size_z <= limits_.maxComputeInvocationsPerWorkgroup,
                    "Workgroup size exceeds the maximum allowed invocations ", limits_.maxComputeInvocationsPerWorkgroup);

  // validate the requested subgroup size (subgroup-size-control), if any
  if (auto subgroup_size = program_.SubgroupSize(); subgroup_size != 0) {
    const auto& adapter_info = webgpu_context_.AdapterInfo();
    ORT_RETURN_IF_NOT(webgpu_context_.DeviceHasFeature(wgpu::FeatureName::SubgroupSizeControl),
                      "Program ", program_.Name(), " requires subgroup-size-control but the device does not support it.");
    ORT_RETURN_IF_NOT((subgroup_size & (subgroup_size - 1)) == 0,
                      "Requested subgroup size ", subgroup_size, " is not a power of two.");
    ORT_RETURN_IF_NOT(subgroup_size >= adapter_info.subgroupMinSize && subgroup_size <= adapter_info.subgroupMaxSize,
                      "Requested subgroup size ", subgroup_size, " is outside the adapter's supported range [",
                      adapter_info.subgroupMinSize, ", ", adapter_info.subgroupMaxSize, "]");
    ORT_RETURN_IF_NOT(workgroup_size_x % subgroup_size == 0,
                      "Workgroup size x (", workgroup_size_x, ") must be a multiple of the requested subgroup size (", subgroup_size, ")");
  }

  // Keep the prologue separate so indirect-dispatch reads can use the helper
  // registered after the operator's GenerateShaderCode call.
  auto& prologue = main_function_prologue_ss_;
  bool use_indirect_dispatch = program_.IndirectDispatchTensor() != nullptr;

  // append header for main function so it is ready for user to append main function body
  prologue << "@compute @workgroup_size(workgroup_size_x, workgroup_size_y, workgroup_size_z)";
  if (program_.SubgroupSize() != 0) {
    prologue << " @subgroup_size(subgroup_size)";
  }
  prologue << "\n"
              "fn main(@builtin(global_invocation_id) global_id : vec3<u32>,\n"
              "        @builtin(workgroup_id) workgroup_id : vec3<u32>,\n"
              "        @builtin(local_invocation_index) local_idx : u32,\n"
              "        @builtin(local_invocation_id) local_id : vec3<u32>";
  if (webgpu_context_.DeviceHasFeature(wgpu::FeatureName::Subgroups)) {
    prologue << ",\n"
                "        @builtin(subgroup_invocation_id) sg_id : u32,\n";
    if (program_.UseSubgroupId()) {
      prologue << "        @builtin(subgroup_id) subgroup_index : u32,\n"
                  "        @builtin(num_subgroups) subgroup_count : u32,\n";
    }
    prologue << "        @builtin(subgroup_size) sg_size : u32";
  }
  // When using indirect dispatch, avoid @builtin(num_workgroups) to skip Dawn's validation
  // and duplication overhead in TransformIndirectDispatchBuffer.
  // Instead, the dispatch dimensions will be read from the indirect buffer at runtime.
  if (use_indirect_dispatch) {
    prologue << ") {\n";
  } else {
    prologue << ",\n"
                "        @builtin(num_workgroups) num_workgroups : vec3<u32>) {\n";
    prologue << "  let workgroup_idx = workgroup_id.z * num_workgroups[0] * num_workgroups[1] + workgroup_id.y * num_workgroups[0] + workgroup_id.x;\n"
                "  let global_idx = workgroup_idx * (workgroup_size_x * workgroup_size_y * workgroup_size_z) + local_idx;\n";
  }

  return Status::OK();
}

const ShaderVariableHelper& ShaderHelper::AddInput(const std::string& name, ShaderUsage usage) {
  const size_t input_index = input_vars_.size();
  ORT_ENFORCE(input_index < program_.Inputs().size(),
              "Too many inputs in the program (", program_.Inputs().size(), ")");

  const auto& dims = program_.Inputs()[input_index].use_override_shape ? program_.Inputs()[input_index].override_shape
                                                                       : program_.Inputs()[input_index].tensor->Shape();
  const size_t owner_index = program_.InputBufferOwner(input_index);
  const bool owns_storage_binding = owner_index == input_index;
  // Physical names are private to the helpers. Raw indexing by the logical name
  // must fail WGSL compilation instead of silently bypassing buffer views.
  std::string storage_name = "storage_" + name;
  if (!owns_storage_binding) {
    storage_name = input_vars_[owner_index]->storage_name_;
  }
  return AddVariableImpl(true,
                         name,
                         usage,
                         dims,
                         inputs_segments_[owner_index],
                         storage_name,
                         program_.Inputs()[input_index].buffer_offset_in_elements,
                         program_.Inputs()[input_index].is_buffer_view,
                         owns_storage_binding);
}

const ShaderVariableHelper& ShaderHelper::AddOutput(const std::string& name, ShaderUsage usage) {
  const size_t output_index = output_vars_.size();
  ORT_ENFORCE(output_index < program_.Outputs().size(),
              "Too many outputs in the program (", program_.Outputs().size(), ")");

  const auto& dims = program_.Outputs()[output_index].use_override_shape ? program_.Outputs()[output_index].override_shape
                                                                         : program_.Outputs()[output_index].tensor->Shape();
  const size_t owner_index = program_.OutputBufferOwner(output_index);
  const bool owns_storage_binding = owner_index == output_index;
  std::string storage_name = "storage_" + name;
  if (!owns_storage_binding) {
    storage_name = output_vars_[owner_index]->storage_name_;
  }
  return AddVariableImpl(false,
                         name,
                         usage,
                         dims,
                         outputs_segments_[owner_index],
                         storage_name,
                         program_.Outputs()[output_index].buffer_offset_in_elements,
                         program_.Outputs()[output_index].is_buffer_view,
                         owns_storage_binding);
}

const ShaderIndicesHelper& ShaderHelper::AddIndices(const std::string& name, ShaderUsage usage) {
  const size_t indices_index = indices_vars_.size();
  ORT_ENFORCE(indices_index < program_.Indices().size(),
              "Too many indices in the program (", program_.Indices().size(), ")");

  // usage of indices should not use flag other than UseUniform and UseIndicesTypeAlias
  ORT_ENFORCE(!(usage & ~(ShaderUsage::UseUniform | ShaderUsage::UseIndicesTypeAlias)),
              "Invalid usage for indices variable ", name);

  return *indices_vars_.emplace_back(
      std::make_unique<ShaderIndicesHelper>(name,
                                            ProgramVariableDataType::InvalidType,
                                            usage,
                                            program_.Indices()[indices_index]));
}

#ifndef NDEBUG  // if debug build
namespace {
// Validate if the tensor element type matches the program variable data type
Status ValidateVariableDataType(int32_t element_type, ProgramVariableDataType var_type, bool is_atomic = false) {
  if (is_atomic) {
    // float32, float32x4 and float16x4 are not valid data types for atomic. However the data may be bitcast-ed to i32 and used to simulate atomic operation using  atomicCompareExchangeWeak.
    ORT_RETURN_IF_NOT(var_type == ProgramVariableDataType::Int32 ||
                          var_type == ProgramVariableDataType::Uint32 ||
                          var_type == ProgramVariableDataType::Float32 ||
                          var_type == ProgramVariableDataType::Float16 ||
                          var_type == ProgramVariableDataType::Float16x4 ||
                          var_type == ProgramVariableDataType::Float32x4,
                      "Unexpected program variable type ", int(var_type), " for atomic variable");
  }

  switch (element_type) {
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT:
      ORT_RETURN_IF_NOT(var_type == ProgramVariableDataType::Float32 ||
                            var_type == ProgramVariableDataType::Float32x2 ||
                            var_type == ProgramVariableDataType::Float32x4,
                        "Unexpected program variable type ", int(var_type), " for float32 tensor");
      break;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16:
      ORT_RETURN_IF_NOT(var_type == ProgramVariableDataType::Float16 ||
                            var_type == ProgramVariableDataType::Float16x2 ||
                            var_type == ProgramVariableDataType::Float16x4,
                        "Unexpected program variable type ", int(var_type), " for float16 tensor");

      break;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32:
      ORT_RETURN_IF_NOT(var_type == ProgramVariableDataType::Int32 ||
                            var_type == ProgramVariableDataType::Int32x2 ||
                            var_type == ProgramVariableDataType::Int32x4,
                        "Unexpected program variable type ", int(var_type), " for int32 tensor");
      break;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT32:
      ORT_RETURN_IF_NOT(var_type == ProgramVariableDataType::Uint32 ||
                            var_type == ProgramVariableDataType::Uint32x2 ||
                            var_type == ProgramVariableDataType::Uint32x4,
                        "Unexpected program variable type ", int(var_type), " for uint32 tensor");
      break;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64:
      ORT_RETURN_IF_NOT(var_type == ProgramVariableDataType::Int64,
                        "Unexpected program variable type ", int(var_type), " for int64 tensor");
      break;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT64:
      ORT_RETURN_IF_NOT(var_type == ProgramVariableDataType::Uint64,
                        "Unexpected program variable type ", int(var_type), " for uint64 tensor");
      break;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL:
      ORT_RETURN_IF_NOT(var_type == ProgramVariableDataType::Boolx4,
                        "Unexpected program variable type ", int(var_type), " for bool tensor");
      break;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8:
      ORT_RETURN_IF_NOT(var_type == ProgramVariableDataType::Uint8x4 ||
                            var_type == ProgramVariableDataType::Uint8x8 ||
                            var_type == ProgramVariableDataType::Uint8x16,
                        "Unexpected program variable type ", int(var_type), " for uint8 tensor");
      break;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8:
      ORT_RETURN_IF_NOT(var_type == ProgramVariableDataType::Int8x4 ||
                            var_type == ProgramVariableDataType::Int8x8 ||
                            var_type == ProgramVariableDataType::Int8x16,
                        "Unexpected program variable type ", int(var_type), " for int8 tensor");
      break;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT4:
      ORT_RETURN_IF_NOT(var_type == ProgramVariableDataType::Int4x8,
                        "Unexpected program variable type ", int(var_type), " for int4 tensor");
      break;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT4:
      ORT_RETURN_IF_NOT(var_type == ProgramVariableDataType::Uint4x8,
                        "Unexpected program variable type ", int(var_type), " for uint4 tensor");
      break;
    default:
      ORT_RETURN_IF(true, "Unsupported data type: ", element_type);
      // todo: add int4/uint4
  }
  return Status::OK();
}

// Validate if the number of components and override shape match the original shape
Status ValidateVariableShape(const TensorShape& origin_shape,
                             bool use_override_shape,
                             const TensorShape& override_shape,
                             int num_components,
                             bool is_buffer_view,
                             uint32_t buffer_offset_in_elements) {
  if (is_buffer_view) {
    const uint64_t backing_element_count = (origin_shape.Size() + num_components - 1) / num_components;
    ORT_RETURN_IF_NOT(static_cast<uint64_t>(buffer_offset_in_elements) + override_shape.Size() <= backing_element_count,
                      "Packed buffer view exceeds the backing tensor.");
    return Status::OK();
  }
  if (use_override_shape) {
    // if override shape specified, assert override_size == ceil( origin_size / 4 )
    ORT_RETURN_IF_NOT((origin_shape.Size() + num_components - 1) / num_components == override_shape.Size(),
                      "Tensor original shape ", origin_shape, " cannot reshape to ", override_shape, " with component number ", num_components);
  }

  return Status::OK();
}

// Validate if the dependency and variable usage match
Status ValidateVariableDependency(ProgramTensorMetadataDependency dependency, ShaderUsage usage, bool is_input) {
  bool dependency_rank = (dependency & ProgramTensorMetadataDependency::Rank) == ProgramTensorMetadataDependency::Rank;
  bool dependency_shape = (dependency & ProgramTensorMetadataDependency::Shape) == ProgramTensorMetadataDependency::Shape;
  bool dependency_type = (dependency & ProgramTensorMetadataDependency::Type) == ProgramTensorMetadataDependency::Type;

  // if dependency is already set for shape, it is no need to set for rank.
  ORT_RETURN_IF(dependency_rank && dependency_shape,
                "Dependency cannot set for both \"Rank\" and \"Shape\".");

  // if dependency is set for shape, it's already part of the shader cache. no need to use uniform.
  ORT_RETURN_IF(dependency_shape && (usage & ShaderUsage::UseUniform),
                "Dependency is set for \"Shape\", using uniform for shape is not allowed.");

  // for input variable, check is more strict.
  // this is because usually output shape is determined by the existing information, which is already part of the shader cache.
  if (is_input) {
    // if dependency is not set for type, should not use type alias for element and value.
    // storage type is always used. so setting not depending on type is at user's own risk.
    ORT_RETURN_IF(!dependency_type && (usage & (ShaderUsage::UseElementTypeAlias | ShaderUsage::UseValueTypeAlias)),
                  "Input dependency is not set for \"Type\", but type alias for element type or value type is used.");

    // if dependency is not set for rank and shape, the shader should not use shape and stride.
    ORT_RETURN_IF(!dependency_rank && !dependency_shape && (usage & ShaderUsage::UseShapeAndStride),
                  "Input dependency is set for neither \"Rank\" nor \"Shape\", but variable shape and stride is used.");
  }

  return Status::OK();
}
}  // namespace

Status ShaderHelper::ValidateVariable(const ProgramInput& input, const ShaderVariableHelper& var) const {
  ORT_RETURN_IF_ERROR(ValidateVariableDataType(input.tensor->GetElementType(), var.type_));
  ORT_RETURN_IF_ERROR(ValidateVariableShape(input.tensor->Shape(),
                                            input.use_override_shape,
                                            input.use_override_shape ? input.override_shape : input.tensor->Shape(),
                                            var.num_components_,
                                            input.is_buffer_view,
                                            input.buffer_offset_in_elements));
  ORT_RETURN_IF_ERROR(ValidateVariableDependency(input.dependency, var.usage_, true));

  return Status::OK();
}
Status ShaderHelper::ValidateVariable(const ProgramOutput& output, const ShaderVariableHelper& var) const {
  ORT_RETURN_IF_ERROR(ValidateVariableDataType(output.tensor->GetElementType(), var.type_, output.is_atomic));
  ORT_RETURN_IF_ERROR(ValidateVariableShape(output.tensor->Shape(),
                                            output.use_override_shape,
                                            output.use_override_shape ? output.override_shape : output.tensor->Shape(),
                                            var.num_components_,
                                            output.is_buffer_view,
                                            output.buffer_offset_in_elements));
  ORT_RETURN_IF_ERROR(ValidateVariableDependency(output.dependency, var.usage_, false));

  return Status::OK();
}

#endif  // NDEBUG

ShaderVariableHelper& ShaderHelper::AddVariableImpl(bool is_input,
                                                    const std::string& name,
                                                    ShaderUsage usage,
                                                    const TensorShape& dims,
                                                    uint32_t segments,
                                                    std::string_view storage_name,
                                                    uint32_t storage_offset_in_elements,
                                                    bool use_uniform_storage_offset,
                                                    bool owns_storage_binding) {
  // Add the segments for the new variable we're about to create
  if (owns_storage_binding) {
    numbers_storage_buffers_ += segments;
  }
  ORT_ENFORCE(numbers_storage_buffers_ <= limits_.maxStorageBuffersPerShaderStage,
              "Too many storage buffers in shader. Current: ", numbers_storage_buffers_,
              ", Max is ", limits_.maxStorageBuffersPerShaderStage);

  ProgramVariableDataType type = ProgramVariableDataType::InvalidType;
  bool is_atomic = false;
  auto& vars = is_input ? input_vars_ : output_vars_;

  if (is_input) {
    const auto& input = program_.Inputs()[vars.size()];
    type = input.var_type;
  } else {
    const auto& output = program_.Outputs()[vars.size()];
    type = output.var_type;
    is_atomic = output.is_atomic;
  }

  const auto& var = vars.emplace_back(std::make_unique<ShaderVariableHelper>(name,
                                                                             storage_name,
                                                                             type,
                                                                             usage,
                                                                             dims,
                                                                             segments,
                                                                             storage_offset_in_elements,
                                                                             use_uniform_storage_offset,
                                                                             owns_storage_binding,
                                                                             limits_.maxStorageBufferBindingSize,
                                                                             is_atomic));
  return *var;
}

Status ShaderHelper::ValidateShapeForInputs() const {
  // Validate input as dependencies of shape_uniforms
  ORT_RETURN_IF_NOT(input_vars_.size() == program_.Inputs().size(),
                    "Mismatched input variable count. Shader: ", input_vars_.size(), ", Program: ", program_.Inputs().size());
  for (size_t i = 0; i < input_vars_.size(); i++) {
#ifndef NDEBUG  // if debug build
    // Validate input shape
    ORT_RETURN_IF_ERROR(ValidateVariable(program_.Inputs()[i], *input_vars_[i]));
#endif

    // check input dependencies with actual usages.
    auto usage = input_vars_[i]->usage_;
    auto dependency = program_.Inputs()[i].dependency;
    bool use_rank = (dependency & ProgramTensorMetadataDependency::Rank) == ProgramTensorMetadataDependency::Rank;
    bool use_shape = (dependency & ProgramTensorMetadataDependency::Shape) == ProgramTensorMetadataDependency::Shape;

    if (usage & ShaderUsage::UseShapeAndStride) {
      if (usage & ShaderUsage::UseUniform) {
        ORT_RETURN_IF_NOT((use_rank || input_vars_[i]->rank_ < 2) && !use_shape,
                          "When UseUniform is set in variable usage, the corresponding program input should depend on rank but not shape.");
      } else {
        ORT_RETURN_IF_NOT(use_shape,
                          "When UseUniform is not set in variable usage, the corresponding program input should depend on shape.");
        // If you want neither hard-coded shape nor shape uniform, use a flattened shape (rank=1).
        // This will not generate any shape variables in the shader, can you can only use offset to set/get values.
      }
    }
  }
  return Status::OK();
}

Status ShaderHelper::ValidateShapeForOutputs() const {
  // Validate output as dependencies of shape_uniforms
  ORT_RETURN_IF_NOT(output_vars_.size() == program_.Outputs().size(),
                    "Mismatched output variable count. Shader: ", output_vars_.size(), ", Program: ", program_.Outputs().size());

  for (size_t i = 0; i < output_vars_.size(); i++) {
#ifndef NDEBUG  // if debug build
    // Validate output shape
    ORT_RETURN_IF_ERROR(ValidateVariable(program_.Outputs()[i], *output_vars_[i]));
#endif

    // check output dependencies with actual usages.
    auto usage = output_vars_[i]->usage_;
    auto dependency = program_.Outputs()[i].dependency;
    bool use_shape = (dependency & ProgramTensorMetadataDependency::Shape) == ProgramTensorMetadataDependency::Shape;

    if (usage & ShaderUsage::UseShapeAndStride) {
      if (usage & ShaderUsage::UseUniform) {
        // output tensor shape check is looser than input tensor shape check, because output shape is always calculated so it is not
        // necessarily a part of the cache key.
        ORT_RETURN_IF_NOT(!use_shape,
                          "When UseUniform is set in variable usage, the corresponding program output should not depend on shape.");
      } else {
        ORT_RETURN_IF_NOT(use_shape,
                          "When UseUniform is not set in variable usage, the corresponding program output should depend on shape.");
      }
    }
  }
  return Status::OK();
}

Status ShaderHelper::ValidateIndices() const {
  ORT_RETURN_IF_NOT(indices_vars_.size() == program_.Indices().size(),
                    "Mismatched indices variable count. Shader: ", indices_vars_.size(), ", Program: ", program_.Indices().size());

  return Status::OK();
}

Status ShaderHelper::GenerateSourceCode(std::string& code, std::vector<int>& shape_uniform_ranks,
                                        std::vector<uint32_t>* view_offset_alignments) {
  SS(ss, kStringInitialSizeShaderSourceCode);

  //
  // Section feature enabling
  //
  if (std::any_of(program_.Inputs().begin(),
                  program_.Inputs().end(),
                  [](const ProgramInput& input) {
                    return input.tensor->GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16;
                  }) ||
      std::any_of(program_.Outputs().begin(),
                  program_.Outputs().end(),
                  [](const ProgramOutput& output) {
                    return output.tensor->GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16;
                  })) {
    // Keep this error wording stable: test/util/include/asserts.h matches
    // "requires f16 but the device does not support it." to centrally skip
    // FP16 tests on WebGPU adapters without ShaderF16.
    ORT_RETURN_IF_NOT(webgpu_context_.DeviceHasFeature(wgpu::FeatureName::ShaderF16), "Program ", program_.Name(), " requires f16 but the device does not support it.");
    ss << "enable f16;\n";
  }
  if (webgpu_context_.DeviceHasFeature(wgpu::FeatureName::Subgroups)) {
    ss << "enable subgroups;\n";
  }
  if (program_.SubgroupSize() != 0) {
    ss << "enable subgroup_size_control;\n";
  }
  if (webgpu_context_.DeviceHasFeature(wgpu::FeatureName::ChromiumExperimentalSubgroupMatrix)) {
    ss << "enable chromium_experimental_subgroup_matrix;\n";

    // Dawn enforces the subgroup matrix builtin arguments to be uniform in change https://dawn-review.googlesource.com/c/dawn/+/236054
    // Since we use `subgroup_id` as the subgroup matrix builtin argument, we have to turn off this restriction
    ss << "diagnostic (off, chromium.subgroup_matrix_uniformity);\n";
  }

  //
  // Section constants
  //
  ss << "const workgroup_size_x: u32 = " << (program_.WorkgroupSizeX() == 0 ? uint32_t(WORKGROUP_SIZE) : program_.WorkgroupSizeX())
     << ";\nconst workgroup_size_y: u32 = " << (program_.WorkgroupSizeY() == 0 ? uint32_t(1) : program_.WorkgroupSizeY())
     << ";\nconst workgroup_size_z: u32 = " << (program_.WorkgroupSizeZ() == 0 ? uint32_t(1) : program_.WorkgroupSizeZ())
     << ";\n";

  if (auto subgroup_size = program_.SubgroupSize(); subgroup_size != 0) {
    ss << "const subgroup_size: u32 = " << subgroup_size << ";\n";
  }

  for (const auto& constant : program_metadata_.constants) {
    ss << "const " << constant.name << ": " << constant.type << " = ";
    WriteConstantValue(ss, constant);
    ss << ";\n";
  }

  size_t override_constant_count = program_metadata_.overridable_constants.size();
  for (size_t i = 0; i < override_constant_count; ++i) {
    // size and type are previously checked to match
    const auto& constant_def = program_metadata_.overridable_constants[i];
    const auto& constant_override = program_.OverridableConstants()[i];

    ss << "override " << constant_def.name << ": " << constant_def.type << " = ";
    if (constant_override.has_value) {
      WriteConstantValue(ss, constant_override);
    } else {
      WriteConstantValue(ss, constant_def);
    }
    ss << ";\n";
  }

  //
  // Input/output variables
  //
  size_t binding_index = 0;  // running binding index accounting for segmented buffers
  // inputs
  for (size_t i = 0; i < input_vars_.size(); ++i) {
    const auto& input = input_vars_[i];
    if (!input->owns_storage_binding_) {
      continue;
    }
    uint32_t segments = input->segments_;
    for (uint32_t seg = 0; seg < segments; ++seg) {
      ss << "@group(0) @binding(" << binding_index++ << ") var<storage, read> ";
      if (seg == 0) {
        ss << input->storage_name_;
      } else {
        ss << input->storage_name_ << seg;  // matches ShaderVariableHelper::Impl (storage name + index)
      }
      ss << ": array<" << input->StorageType() << ">;\n";
    }
  }
  // outputs
  for (size_t i = 0; i < output_vars_.size(); ++i) {
    const auto& output = output_vars_[i];
    if (!output->owns_storage_binding_) {
      continue;
    }
    bool is_atomic = program_.Outputs()[i].is_atomic;
    uint32_t segments = output->segments_;
    for (uint32_t seg = 0; seg < segments; ++seg) {
      ss << "@group(0) @binding(" << binding_index++ << ") var<storage, read_write> ";
      if (seg == 0) {
        ss << output->storage_name_;
      } else {
        ss << output->storage_name_ << seg;
      }
      ss << ": array<";
      if (is_atomic) {
        if (output->type_ == ProgramVariableDataType::Float32 || output->type_ == ProgramVariableDataType::Float16x4 || output->type_ == ProgramVariableDataType::Float32x4) {
          ss << "atomic<i32>";  // emulate float atomic via i32
        } else if (output->type_ == ProgramVariableDataType::Uint32) {
          ss << "atomic<u32>";
        } else if (output->type_ == ProgramVariableDataType::Int32) {
          ss << "atomic<i32>";
        } else if (output->type_ == ProgramVariableDataType::Float16) {
          ss << "atomic<u32>";  // emulate f16 atomic via u32 (storing as packed u16)
        } else {
          ORT_RETURN_IF(true, "Unsupported atomic type: ", int(output->type_));
        }
      } else {
        ss << output->StorageType();
      }
      ss << ">;\n";
    }
  }

  //
  // uniform variables
  //

  // store shape uniform ranks in shape_uniform_ranks
  bool use_any_shape_uniform = false;
  ORT_ENFORCE(shape_uniform_ranks.empty());
  shape_uniform_ranks.reserve(input_vars_.size() + output_vars_.size() + indices_vars_.size());

  for (const auto& input : input_vars_) {
    bool use_uniform = (input->usage_ & ShaderUsage::UseUniform) &&
                       (input->usage_ & ShaderUsage::UseShapeAndStride) &&
                       input->rank_ > 0;
    use_any_shape_uniform |= use_uniform;
    shape_uniform_ranks.push_back(use_uniform ? input->rank_ : 0);
  }
  for (const auto& output : output_vars_) {
    bool use_uniform = (output->usage_ & ShaderUsage::UseUniform) &&
                       (output->usage_ & ShaderUsage::UseShapeAndStride) &&
                       output->rank_ > 0;
    use_any_shape_uniform |= use_uniform;
    shape_uniform_ranks.push_back(use_uniform ? output->rank_ : 0);
  }
  for (const auto& indices : indices_vars_) {
    bool use_uniform = (indices->usage_ & ShaderUsage::UseUniform) &&
                       (indices->usage_ & ShaderUsage::UseShapeAndStride) &&
                       indices->rank_ > 0;
    use_any_shape_uniform |= use_uniform;
    shape_uniform_ranks.push_back(use_uniform ? indices->rank_ : 0);
  }

  const bool use_buffer_view_offsets =
      std::any_of(program_.Inputs().cbegin(), program_.Inputs().cend(),
                  [](const ProgramInput& input) { return input.is_buffer_view; }) ||
      std::any_of(program_.Outputs().cbegin(), program_.Outputs().cend(),
                  [](const ProgramOutput& output) { return output.is_buffer_view; });
  if (use_any_shape_uniform || use_buffer_view_offsets ||
      std::any_of(program_.UniformVariables().cbegin(),
                  program_.UniformVariables().cend(),
                  [](const ProgramUniformVariableValue& x) { return x.length > 0; })) {
    const bool specialize_uniforms = ShouldSpecializeUniforms(program_);
    InlinedHashMap<std::string, ProgramUniformVariableValue> static_values;
    if (specialize_uniforms) {
      const auto capture_shape = [&](const auto& variable) {
        if (variable->rank_ == 0 || !(variable->usage_ & ShaderUsage::UseUniform) ||
            !(variable->usage_ & ShaderUsage::UseShapeAndStride)) return;
        InlinedVector<uint32_t> dimensions, strides;
        for (auto d : variable->dims_.GetDims()) dimensions.push_back(narrow<uint32_t>(d));
        for (int i = 1; i < variable->rank_; ++i) strides.push_back(narrow<uint32_t>(variable->dims_.SizeFromDimension(i)));
        static_values.emplace(variable->name_ + "_shape", ProgramUniformVariableValue{gsl::span<const uint32_t>(dimensions)});
        if (!strides.empty()) {
          static_values.emplace(variable->name_ + "_stride", ProgramUniformVariableValue{gsl::span<const uint32_t>(strides)});
        }
      };
      for (const auto& variable : input_vars_) capture_shape(variable);
      for (const auto& variable : output_vars_) capture_shape(variable);
      for (const auto& variable : indices_vars_) capture_shape(variable);
      for (size_t i = 0; i < program_.Inputs().size(); ++i) {
        if (program_.Inputs()[i].is_buffer_view) {
          static_values.emplace(input_vars_[i]->name_ + "_offset", program_.Inputs()[i].buffer_offset_in_elements);
        }
      }
      for (size_t i = 0; i < program_.Outputs().size(); ++i) {
        if (program_.Outputs()[i].is_buffer_view) {
          static_values.emplace(output_vars_[i]->name_ + "_offset", program_.Outputs()[i].buffer_offset_in_elements);
        }
      }
      for (size_t i = 0; i < program_.UniformVariables().size(); ++i) {
        static_values.emplace(program_metadata_.uniform_variables[i].name, program_.UniformVariables()[i]);
      }
    }
    OStringStream constant_initializer(256);
    bool first_constant = true;
    bool first = true;
    ss << "struct Uniforms {";

    // lambda append_uniform is used to append one uniform variable to the uniform struct
    auto append_uniform = [&](std::string_view name, ProgramUniformVariableDataType data_type, size_t length) {
      if (length == 0) {
        return;
      }

      if (first) {
        first = false;
      } else {
        ss << ",";
      }

      // The actual variable type for the uniform variable depends on the data type (T) and length (N).
      //
      // For T in [i32, u32, f32]:
      //   - If N == 1, the type is simply i32, u32, or f32.
      //   - If 2 < N <= 4, the type is vecN<i32>, vecN<u32>, or vecN<f32> where N is the length.
      //   - If N > 4, the type is array<vec4<T>, ceil(N / 4)>.
      //
      // For T is f16:
      //   - If N == 1 or N == 2, the type is u32.
      //   - If 2 < N <= 8, the type is vecX<u32> where X is ceil(N / 2).
      //   - If N > 8, the type is array<vec4<u32>, X> where X is ceil(N / 8).
      //
      // Note: Using f16 type in uniforms is not generally supported on all devices. We use a u32 variable to represent
      // 2 f16 values.

      if (data_type == ProgramUniformVariableDataType::Float16) {
        data_type = ProgramUniformVariableDataType::Uint32;  // f16 is represented as u32
        length = (length + 1) / 2;                           // each u32 can hold 2 f16 values
      }
      ss << "\n  " << name << ": ";
      if (length > 4) {
        size_t array_size = (length + 3) / 4;
        ss << "array<vec4<" << data_type << ">, " << array_size << ">";
      } else if (length > 1) {
        ss << "vec" << length << "<" << data_type << ">";
      } else {
        ss << data_type;
      }
      if (specialize_uniforms) {
        if (!first_constant) constant_initializer << ", ";
        first_constant = false;
        const auto& data = static_values.at(std::string(name)).data;
        const auto scalar = [&](size_t index) {
          uint32_t bits = 0;
          const size_t offset = index * sizeof(bits);
          if (offset < data.size()) std::memcpy(&bits, data.data() + offset, std::min(sizeof(bits), data.size() - offset));
          if (data_type == ProgramUniformVariableDataType::Float32 || data_type == ProgramUniformVariableDataType::Int32) {
            constant_initializer << "bitcast<" << data_type << ">(" << bits << "u)";
          } else {
            constant_initializer << bits << "u";
          }
        };
        const auto vector = [&](size_t start, size_t count) {
          if (count > 1) constant_initializer << "vec" << count << '<' << data_type << ">(";
          for (size_t i = 0; i < count; ++i) {
            if (i) constant_initializer << ", ";
            scalar(start + i);
          }
          if (count > 1) constant_initializer << ')';
        };
        if (length > 4) {
          const size_t count = (length + 3) / 4;
          constant_initializer << "array<vec4<" << data_type << ">, " << count << ">(";
          for (size_t i = 0; i < count; ++i) {
            if (i) constant_initializer << ", ";
            vector(i * 4, 4);
          }
          constant_initializer << ')';
        } else {
          vector(0, length);
        }
      }
    };

    for (const auto& input : input_vars_) {
      const size_t rank = input->rank_;
      if (rank > 0 && (input->usage_ & ShaderUsage::UseUniform) && (input->usage_ & ShaderUsage::UseShapeAndStride)) {
        std::string shape = input->name_ + "_shape";
        std::string stride = input->name_ + "_stride";
        append_uniform(shape, ProgramUniformVariableDataType::Uint32, rank);
        append_uniform(stride, ProgramUniformVariableDataType::Uint32, rank - 1);
      }
    }

    for (const auto& output : output_vars_) {
      const size_t rank = output->rank_;
      if (rank > 0 && (output->usage_ & ShaderUsage::UseUniform) && (output->usage_ & ShaderUsage::UseShapeAndStride)) {
        std::string shape = output->name_ + "_shape";
        std::string stride = output->name_ + "_stride";
        append_uniform(shape, ProgramUniformVariableDataType::Uint32, rank);
        append_uniform(stride, ProgramUniformVariableDataType::Uint32, rank - 1);
      }
    }

    for (const auto& indices : indices_vars_) {
      const size_t rank = indices->rank_;
      if (rank > 0 && (indices->usage_ & ShaderUsage::UseUniform) && (indices->usage_ & ShaderUsage::UseShapeAndStride)) {
        std::string shape = indices->name_ + "_shape";
        std::string stride = indices->name_ + "_stride";
        append_uniform(shape, ProgramUniformVariableDataType::Uint32, rank);
        append_uniform(stride, ProgramUniformVariableDataType::Uint32, rank - 1);
      }
    }

    for (size_t i = 0; i < input_vars_.size(); ++i) {
      if (program_.Inputs()[i].is_buffer_view) {
        append_uniform(MakeString(input_vars_[i]->name_, "_offset"),
                       ProgramUniformVariableDataType::Uint32, 1);
      }
    }
    for (size_t i = 0; i < output_vars_.size(); ++i) {
      if (program_.Outputs()[i].is_buffer_view) {
        append_uniform(MakeString(output_vars_[i]->name_, "_offset"),
                       ProgramUniformVariableDataType::Uint32, 1);
      }
    }

    for (size_t i = 0; i < program_.UniformVariables().size(); i++) {
      const auto& uniform_def = program_metadata_.uniform_variables[i];
      const auto& uniform_value = program_.UniformVariables()[i];
      append_uniform(uniform_def.name, uniform_def.data_type, uniform_value.length);
    }

    ss << "\n};\n"
          "@group(0) @binding("
       << binding_index << ") var<uniform> " << (specialize_uniforms ? "uniforms_buffer" : "uniforms") << ": Uniforms;\n";
    if (specialize_uniforms) ss << "const uniforms = Uniforms(" << std::move(constant_initializer).str() << ");\n";
  }

  std::string indirect_dispatch_prologue;
  if (program_.IndirectDispatchTensor() != nullptr) {
    ORT_RETURN_IF(input_vars_.empty() || input_vars_.back()->name_ != "indirect_buffer" ||
                      input_vars_.size() != program_.Inputs().size(),
                  "Indirect dispatch requires the trailing indirect_buffer input to be registered.");
    const auto& indirect = *input_vars_.back();
    indirect_dispatch_prologue = MakeStringWithClassicLocale(
        "  let num_workgroups_x = ", indirect.GetByOffset("0u"), ";\n",
        "  let num_workgroups_y = ", indirect.GetByOffset("1u"), ";\n",
        "  let workgroup_idx = workgroup_id.z * num_workgroups_x * num_workgroups_y + workgroup_id.y * num_workgroups_x + workgroup_id.x;\n",
        "  let global_idx = workgroup_idx * (workgroup_size_x * workgroup_size_y * workgroup_size_z) + local_idx;\n");
  }

  if (view_offset_alignments != nullptr) {
    ORT_ENFORCE(view_offset_alignments->empty());
    view_offset_alignments->reserve(input_vars_.size() + output_vars_.size());
    for (const auto& var : input_vars_) {
      view_offset_alignments->push_back(var->RequiredViewOffsetAlignment());
    }
    for (const auto& var : output_vars_) {
      view_offset_alignments->push_back(var->RequiredViewOffsetAlignment());
    }
  }

  //
  // Indices helper
  //
  ss << "\n";
  for (const auto& var : input_vars_) {
    var->Impl(ss);
  }
  for (const auto& var : output_vars_) {
    var->Impl(ss);
  }
  for (const auto& var : indices_vars_) {
    var->Impl(ss);
  }
  ss << "\n";

  //
  // Additional Implementation
  //
  ss << SS_GET(additional_implementation_ss_);

  //
  // Main Function Body
  //
  ss << SS_GET(main_function_prologue_ss_);
  ss << indirect_dispatch_prologue;
  ss << SS_GET(body_ss_);
  ss << "\n"
        "}\n";

  code = SS_GET(ss);
  return Status::OK();
}

}  // namespace webgpu
}  // namespace onnxruntime
