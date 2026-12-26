// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include "core/providers/webgpu/nn/fuse_utils.h"
#include "core/providers/webgpu/program.h"
#include "core/providers/webgpu/shader_helper.h"
#include "core/providers/webgpu/webgpu_utils.h"

namespace onnxruntime::webgpu {

class MatMulPointwiseProgram final : public Program<MatMulPointwiseProgram> {
 public:
  MatMulPointwiseProgram(const Activation& activation, bool has_bias, uint32_t k, uint32_t n,
                         uint32_t column_tile, bool full_rows)
      : Program{"MatMulPointwise"},
        activation_(activation),
        has_bias_(has_bias),
        k_(k),
        n_(n),
        column_tile_(column_tile),
        full_rows_(full_rows) {}

  Status GenerateShaderCode(ShaderHelper& shader) const override {
    const auto& a = shader.AddInput("a", ShaderUsage::UseValueTypeAlias);
    const auto& b = shader.AddInput("b", ShaderUsage::None);
    const auto* bias = has_bias_ ? &shader.AddInput("bias", ShaderUsage::None) : nullptr;
    const auto& output = shader.AddOutput("output", ShaderUsage::UseValueTypeAlias | ShaderUsage::UseElementTypeAlias);
    auto& globals = shader.AdditionalImplementation();
    auto& body = shader.MainFunctionBody();
    globals << GetActivationDeclaration(activation_, "output_value_t", "output_element_t");
    const uint32_t columns = n_ / 4;
    const uint32_t groups_n = CeilDiv(columns, column_tile_);
    const uint32_t row_threads = WorkgroupSizeX() / column_tile_;
    body << "let columns = " << columns << "u;\n"
         << "let column_tile = " << column_tile_ << "u;\n"
         << "let row_threads = " << row_threads << "u;\n"
         << "let first_col = workgroup_idx % " << groups_n << "u * column_tile;\n";
    if (row_threads * column_tile_ != WorkgroupSizeX()) {
      body << "if (local_idx >= row_threads * column_tile) { return; }\n";
    }
    body << "let col = first_col + local_idx % column_tile;\n"
         << "let row = workgroup_idx / " << groups_n << "u * row_threads + local_idx / column_tile;\n";
    if (columns % column_tile_ != 0) {
      body << "if (col >= columns) { return; }\n";
    }
    if (!full_rows_) {
      body << "if (row >= uniforms.M) { return; }\n";
    }
    body << "var sum = output_value_t(0);\n";

    for (uint32_t k = 0; k < k_; k += 4) {
      body << "{ let k = " << k << "u;\n"
           << "let av = " << a.GetByOffset("row * " + std::to_string(k_ / 4) + "u + k / 4u") << ";\n";
      for (uint32_t i = 0; i < 4; ++i) {
        const auto offset = "(k + " + std::to_string(i) + "u) * columns + col";
        body << "sum = fma(" << b.GetByOffset(offset) << ", output_value_t(av[" << i << "]), sum);\n";
      }
      body << "}\n";
    }
    body << "var value = sum;\n";
    if (bias) {
      body << "value += " << bias->GetByOffset("col") << ";\n";
    }
    body << GetActivationSnippet(activation_, "output_value_t", "output_element_t")
         << output.SetByOffset("row * columns + col", "value");
    return Status::OK();
  }

  WEBGPU_PROGRAM_DEFINE_UNIFORM_VARIABLES({"M", ProgramUniformVariableDataType::Uint32},
                                          WEBGPU_PROGRAM_ACTIVATION_UNIFORM_VARIABLES);

 private:
  const Activation activation_;
  const bool has_bias_;
  const uint32_t k_;
  const uint32_t n_;
  const uint32_t column_tile_;
  const bool full_rows_;
};

}  // namespace onnxruntime::webgpu
