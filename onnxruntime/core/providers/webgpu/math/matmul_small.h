// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include "core/providers/webgpu/program.h"
#include "core/providers/webgpu/shader_helper.h"
#include "core/providers/webgpu/nn/fuse_utils.h"

namespace onnxruntime::webgpu {
class MatMulSmallSplitProgram final : public Program<MatMulSmallSplitProgram> {
 public:
  ORT_DISALLOW_COPY_ASSIGNMENT_AND_MOVE(MatMulSmallSplitProgram);
  MatMulSmallSplitProgram(const Activation& activation, bool bias, bool fp32, uint32_t lanes,
                          bool scale = false, bool residual = false, bool input_residual = false)
      : Program{"MatMulSmallSplit"}, activation_(activation), bias_(bias), fp32_(fp32), lanes_(lanes), scale_(scale), residual_(residual), input_residual_(input_residual) {}

  void SetRows(uint32_t rows) { rows_ = rows; }

  Status GenerateShaderCode(ShaderHelper& shader) const override {
    const auto& a = shader.AddInput("a", ShaderUsage::UseValueTypeAlias);
    const auto& b = shader.AddInput("b", ShaderUsage::None);
    const ShaderVariableHelper* bias = bias_ ? &shader.AddInput("bias", ShaderUsage::None) : nullptr;
    const ShaderVariableHelper* scale = scale_ ? &shader.AddInput("scale", ShaderUsage::None) : nullptr;
    const ShaderVariableHelper* residual = residual_ ? &shader.AddInput("residual", ShaderUsage::None) : nullptr;
    const ShaderVariableHelper* input_residual = input_residual_ ? &shader.AddInput("input_residual", ShaderUsage::None) : nullptr;
    const auto& output = shader.AddOutput("output", ShaderUsage::UseValueTypeAlias | ShaderUsage::UseElementTypeAlias);
    const std::string acc = fp32_ ? "vec4<f32>" : "output_value_t";
    shader.AdditionalImplementation() << GetActivationDeclaration(activation_, "output_value_t", "output_element_t");
    auto& body = shader.MainFunctionBody();
    const std::string dim_m = "uniforms.M";
    const std::string dim_n = "uniforms.N";
    const std::string dim_k = "uniforms.K";
    body << "let lane = sg_id % " << lanes_ << "u;\n"
         << "let index = workgroup_idx * (workgroup_size_x / " << lanes_ << "u) + subgroup_index * (sg_size / " << lanes_ << "u) + sg_id / " << lanes_ << "u;\n"
         << "let columns = " << dim_n << " / 4u;\n"
         << "let row = (index / columns) * " << rows_ << "u;\n"
         << "let col = index % columns;\n";
    for (uint32_t r = 0; r < rows_; ++r) body << "var total" << r << " = " << acc << "(0);\n";
    body << "for (var k = lane * 4u; k < " << dim_k << "; k += " << lanes_ * 4 << "u) {\n";
    for (uint32_t r = 0; r < rows_; ++r) {
      const auto offset = "(row + " + std::to_string(r) + "u) * (" + dim_k + " / 4u) + k / 4u";
      body << "var av" << r << " = a_value_t(0);\n"
           << "if (row + " << r << "u < " << dim_m << ") { av" << r << " = " << a.GetByOffset(offset);
      if (scale) body << " * " << scale->GetByOffset("k / 4u");
      if (input_residual) body << " + " << input_residual->GetByOffset(offset);
      body << "; }\n";
    }
    for (uint32_t i = 0; i < 4; ++i) {
      body << "let bv" << i << " = " << acc << "(" << b.GetByOffset("(k + " + std::to_string(i) + "u) * columns + col") << ");\n";
      for (uint32_t r = 0; r < rows_; ++r) {
        body << "total" << r << " = fma(bv" << i << ", " << acc << "(" << (fp32_ ? "f32(" : "")
             << "av" << r << "[" << i << "]" << (fp32_ ? ")" : "") << "), total" << r << ");\n";
      }
    }
    body << "}\n";
    for (uint32_t offset = 1; offset < lanes_; offset *= 2) {
      for (uint32_t r = 0; r < rows_; ++r) {
        body << "total" << r << " += subgroupShuffleXor(total" << r << ", " << offset << "u);\n";
      }
    }
    for (uint32_t r = 0; r < rows_; ++r) {
      const auto offset = "(row + " + std::to_string(r) + "u) * columns + col";
      body << "if (lane == 0u && row + " << r << "u < " << dim_m << ") {\nvar value = output_value_t(total" << r << ");\n";
      if (bias) body << "value += " << bias->GetByOffset("col") << ";\n";
      body << GetActivationSnippet(activation_, "output_value_t", "output_element_t");
      if (residual) body << "value += " << residual->GetByOffset(offset) << ";\n";
      body << output.SetByOffset(offset, "value") << "\n}\n";
    }
    return Status::OK();
  }

  WEBGPU_PROGRAM_DEFINE_UNIFORM_VARIABLES({"M", ProgramUniformVariableDataType::Uint32},
                                          {"N", ProgramUniformVariableDataType::Uint32},
                                          {"K", ProgramUniformVariableDataType::Uint32},
                                          WEBGPU_PROGRAM_ACTIVATION_UNIFORM_VARIABLES);

 private:
  const Activation activation_;
  bool bias_, fp32_;
  uint32_t lanes_;
  bool scale_, residual_, input_residual_;
  uint32_t rows_ = 1;
};

}  // namespace onnxruntime::webgpu
