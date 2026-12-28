// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <span>
#include <sstream>

#include "core/providers/webgpu/webgpu_external_header.h"

#include "core/framework/tensor_shape.h"

#include "core/providers/webgpu/program.h"
#include "core/providers/webgpu/shader_variable.h"
#include "core/providers/webgpu/string_utils.h"

#include "core/providers/webgpu/wgsl_templates/wgsl_gen.h"

namespace onnxruntime {
namespace webgpu {

class ShaderHelper final {
  // The content of a shader code is composed of the following parts:
  //
  // **
  // ** section: feature sets definition
  // **
  //    // this sections enable features like "enable f16;". need to be defined at the beginning of the shader.
  //
  // **
  // ** section: constants and overridable constants
  // **
  //    // this section defines constants and overridable constants.
  //       - constants are defined as "const a:f32 = 1.0;". It's hard coded in the shader.
  //       - overridable constants are defined as "override a:f32 = 1.0;"  (may override or not)
  //                                           or "override b:u32;"        (must override)
  //         the value can be overridden by pipeline creation config.
  //
  // **
  // ** section: inputs and outputs
  // **
  //    // this section defines input and output variables.
  //       user can call shader_helper.AddVariable() to add input and output variables.
  //
  // **
  // ** section: uniforms
  // **
  //    // this section defines uniform type and variables.
  //
  // **
  // ** section: indices helper generated utility functions
  // **
  //    // this section defines utility functions to calculate indices.
  //
  // **
  // ** section: additional implementation
  // **
  //    // this section contains additional implementation provided by the user.
  //       user can call shader_helper.AppendImplementation() to append additional implementation.
  //
  // **
  // ** section: main function
  // **
  //    // this section contains the main function of the shader.
  //       user can call shader_helper.MainFunctionBody() to set the main function body.
  //

 public:
  ShaderHelper(const ProgramBase& program,
               const ProgramMetadata& program_metadata,
               const WebGpuContext& webgpu_context,
               const std::span<uint32_t> inputs_segments,
               const std::span<uint32_t> outputs_segments,
               uint32_t dispatch_group_size_x,
               uint32_t dispatch_group_size_y,
               uint32_t dispatch_group_size_z);

  Status Init();

  // Add an input variable to the shader.
  //
  // The name is logical, not a WGSL storage binding. Access storage only through
  // the returned helper so backing-buffer ownership, offsets and segments apply.
  const ShaderVariableHelper& AddInput(const std::string& name,
                                       ShaderUsage usage = ShaderUsage::UseIndicesTypeAlias | ShaderUsage::UseValueTypeAlias | ShaderUsage::UseUniform);

  // Add an output variable to the shader.
  //
  // As with inputs, storage reads and writes must use the returned helper.
  const ShaderVariableHelper& AddOutput(const std::string& name,
                                        ShaderUsage usage = ShaderUsage::UseIndicesTypeAlias | ShaderUsage::UseValueTypeAlias | ShaderUsage::UseUniform);

  // Add an indices variable to the shader.
  const ShaderIndicesHelper& AddIndices(const std::string& name, ShaderUsage usage = ShaderUsage::UseUniform);

  // Get the string stream for additional implementation code to the shader.
  inline OStringStream& AdditionalImplementation() {
    return additional_implementation_ss_;
  }

  // Get the string stream for the main function body of the shader.
  inline OStringStream& MainFunctionBody() {
    return body_ss_;
  }

  std::string GuardAgainstOutOfBoundsWorkgroupSizes(std::string_view size) const {
    return MakeStringWithClassicLocale("  if (global_idx >= ", size, ") { return; }\n");
  }

 private:
  template <typename ConstantType>  // ConstantType is one of {ProgramConstant, ProgramOverridableConstantValue, ProgramOverridableConstantDefinition}
  void WriteConstantValue(OStringStream& ss, const ConstantType& constant) const {
    switch (constant.type) {
      case ProgramConstantDataType::Float16:
        ss << constant.f16.ToFloat();
        break;
      case ProgramConstantDataType::Float32:
        ss << constant.f32;
        break;
      case ProgramConstantDataType::Int32:
        ss << constant.i32;
        break;
      case ProgramConstantDataType::Uint32:
        ss << constant.u32;
        break;
      case ProgramConstantDataType::Bool:
        ss << (constant.boolean ? "true" : "false");
        break;
      default:
        ORT_THROW("Invalid constant type", constant.type);
    }
  }

  ShaderVariableHelper& AddVariableImpl(bool is_input,
                                        const std::string& name,
                                        ShaderUsage usage,
                                        const TensorShape& dims,
                                        uint32_t segments,
                                        std::string_view storage_name,
                                        uint32_t storage_offset_in_elements,
                                        bool use_uniform_storage_offset,
                                        bool owns_storage_binding);

#ifndef NDEBUG  // if debug build
  Status ValidateVariable(const ProgramInput& input, const ShaderVariableHelper& var) const;
  Status ValidateVariable(const ProgramOutput& output, const ShaderVariableHelper& var) const;
#endif

  Status ValidateShapeForInputs() const;
  Status ValidateShapeForOutputs() const;
  Status ValidateIndices() const;

  // Generate source code.
  //
  // This function:
  // - performs validation if necessary,
  // - appends the ranks for variables to the shape_uniform_ranks.
  //   (The rank value is zero if no uniform is needed for the variable.)
  // - optionally appends per-binding view-offset alignment requirements (in elements)
  //   for inputs followed by outputs to view_offset_alignments.
  // - generates the final source code.
  //
  // \param code The generated full WGSL source code.
  // \param shape_uniform_ranks The ranks for variables that need a uniform for the shape.
  // \param view_offset_alignments Optional per-input/output view-offset alignment requirements.
  //
 public:
  Status GenerateSourceCode(std::string& code, std::vector<int>& shape_uniform_ranks,
                            std::vector<uint32_t>* view_offset_alignments = nullptr);

 private:
  friend class ProgramManager;

  const WebGpuContext& webgpu_context_;
  const wgpu::Limits& limits_;
  const std::span<uint32_t> inputs_segments_;
  const std::span<uint32_t> outputs_segments_;
  uint32_t dispatch_group_size_x_;
  uint32_t dispatch_group_size_y_;
  uint32_t dispatch_group_size_z_;

  const ProgramBase& program_;
  const ProgramMetadata& program_metadata_;

  uint32_t numbers_storage_buffers_ = 0;

  std::vector<std::unique_ptr<ShaderVariableHelper>> input_vars_;
  std::vector<std::unique_ptr<ShaderVariableHelper>> output_vars_;
  std::vector<std::unique_ptr<ShaderIndicesHelper>> indices_vars_;
  OStringStream additional_implementation_ss_;
  OStringStream main_function_prologue_ss_;
  OStringStream body_ss_;
};

}  // namespace webgpu
}  // namespace onnxruntime
