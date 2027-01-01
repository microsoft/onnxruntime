// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include "core/providers/webgpu/program.h"
#include "core/providers/webgpu/webgpu_kernel.h"
#include "core/providers/cpu/tensor/padbase.h"

namespace onnxruntime {
namespace webgpu {

class PadProgram final : public Program<PadProgram> {
 public:
  PadProgram(const Mode mode, bool dim_value_zero, bool is_float16, bool is_packed_byte = false,
             bool word_aligned = false)
      : Program<PadProgram>{"Pad"},
        mode_{mode},
        dim_value_zero_{dim_value_zero},
        is_float16_{is_float16},
        is_packed_byte_{is_packed_byte},
        word_aligned_{word_aligned} {}

  Status GenerateShaderCode(ShaderHelper& sh) const override;

  WEBGPU_PROGRAM_DEFINE_UNIFORM_VARIABLES({"lower_pads", ProgramUniformVariableDataType::Int32},
                                          {"output_size", ProgramUniformVariableDataType::Uint32},
                                          {"constant_value", ProgramUniformVariableDataType::Uint32},
                                          {"effective_extents", ProgramUniformVariableDataType::Int32},
                                          {"input_offsets", ProgramUniformVariableDataType::Int32});

 private:
  Status GeneratePackedByteShaderCode(ShaderHelper& sh) const;

  Mode mode_;
  bool dim_value_zero_;
  bool is_float16_;
  // uint8, int8 and bool tensors are stored four elements per u32 word.
  bool is_packed_byte_;
  // Packed path only: each output word takes one whole input word or the constant value.
  bool word_aligned_;
};

class Pad final : public PadBase, public WebGpuKernel {
 public:
  Pad(const OpKernelInfo& info) : PadBase(info), WebGpuKernel(info) {}

  Status ComputeInternal(ComputeContext& context) const override;
};

}  // namespace webgpu
}  // namespace onnxruntime
