// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include "core/providers/webgpu/webgpu_kernel.h"
#include "core/providers/webgpu/program.h"

namespace onnxruntime {
namespace webgpu {

class ComputeChannelScaleShiftProgram final : public Program<ComputeChannelScaleShiftProgram> {
 public:
  ComputeChannelScaleShiftProgram(int components, int workgroup_size)
      : Program{"ComputeChannelScaleShift"}, components_(components), workgroup_size_(workgroup_size) {}

  Status GenerateShaderCode(ShaderHelper& sh) const override;

  WEBGPU_PROGRAM_DEFINE_UNIFORM_VARIABLES({"channels", ProgramUniformVariableDataType::Uint32},
                                          {"spatial_vec", ProgramUniformVariableDataType::Uint32},
                                          {"total_workgroups", ProgramUniformVariableDataType::Uint32},
                                          {"epsilon", ProgramUniformVariableDataType::Float32});

  int components_;
  int workgroup_size_;
};

class ComputeChannelPartialSumProgram final : public Program<ComputeChannelPartialSumProgram> {
 public:
  ComputeChannelPartialSumProgram(int components, int workgroup_size)
      : Program{"ComputeChannelPartialSum"}, components_(components), workgroup_size_(workgroup_size) {}

  Status GenerateShaderCode(ShaderHelper& sh) const override;

  WEBGPU_PROGRAM_DEFINE_UNIFORM_VARIABLES({"spatial_vec", ProgramUniformVariableDataType::Uint32},
                                          {"parts_per_unit", ProgramUniformVariableDataType::Uint32},
                                          {"total_workgroups", ProgramUniformVariableDataType::Uint32});

  int components_;
  int workgroup_size_;
};

class ComputeChannelScaleShiftFromPartialProgram final : public Program<ComputeChannelScaleShiftFromPartialProgram> {
 public:
  explicit ComputeChannelScaleShiftFromPartialProgram(int workgroup_size)
      : Program{"ComputeChannelScaleShiftFromPartial"}, workgroup_size_(workgroup_size) {}

  Status GenerateShaderCode(ShaderHelper& sh) const override;

  WEBGPU_PROGRAM_DEFINE_UNIFORM_VARIABLES({"channels", ProgramUniformVariableDataType::Uint32},
                                          {"parts_per_unit", ProgramUniformVariableDataType::Uint32},
                                          {"spatial_size", ProgramUniformVariableDataType::Uint32},
                                          {"total_workgroups", ProgramUniformVariableDataType::Uint32},
                                          {"epsilon", ProgramUniformVariableDataType::Float32});

  int workgroup_size_;
};

class InstanceNormProgram final : public Program<InstanceNormProgram> {
 public:
  InstanceNormProgram() : Program{"InstanceNorm"} {}

  Status GenerateShaderCode(ShaderHelper& sh) const override;

  WEBGPU_PROGRAM_DEFINE_UNIFORM_VARIABLES({"output_size", ProgramUniformVariableDataType::Uint32});
};

class InstanceNormProgramNHWC final : public Program<InstanceNormProgramNHWC> {
 public:
  InstanceNormProgramNHWC(int components) : Program{"InstanceNormNHWC"}, components_(components) {}

  Status GenerateShaderCode(ShaderHelper& sh) const override;

  WEBGPU_PROGRAM_DEFINE_UNIFORM_VARIABLES({"output_size", ProgramUniformVariableDataType::Uint32}, {"components", ProgramUniformVariableDataType::Uint32}, {"C", ProgramUniformVariableDataType::Uint32}, {"H", ProgramUniformVariableDataType::Uint32});

 private:
  int components_;
};

template <bool is_nhwc>
class InstanceNorm final : public WebGpuKernel {
 public:
  InstanceNorm(const OpKernelInfo& info) : WebGpuKernel(info) {
    epsilon_ = info.GetAttrOrDefault<float>("epsilon", 1e-5f);
  }
  Status ComputeInternal(ComputeContext& context) const override;

 private:
  float epsilon_;
};
Status ComputeChannelScaleAndShift(ComputeContext& context, const Tensor* input, const Tensor* scale, const Tensor* bias, float epsilon, Tensor* output);

}  // namespace webgpu
}  // namespace onnxruntime
