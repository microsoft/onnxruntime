// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include "core/providers/webgpu/webgpu_supported_types.h"
#include "core/providers/webgpu/webgpu_kernel.h"
#include "core/providers/webgpu/program.h"

namespace onnxruntime {
namespace webgpu {

class TopKProgram final : public Program<TopKProgram> {
 public:
  TopKProgram(uint32_t wg, uint32_t shared_size, bool largest, bool is_fp16)
      : Program{"TopK"}, wg_{wg}, shared_size_{shared_size}, largest_{largest}, is_fp16_{is_fp16} {}

  Status GenerateShaderCode(ShaderHelper& sh) const override;

  WEBGPU_PROGRAM_DEFINE_UNIFORM_VARIABLES(
      {"cols", ProgramUniformVariableDataType::Int32},
      {"k", ProgramUniformVariableDataType::Int32});

 private:
  uint32_t wg_;
  uint32_t shared_size_;
  bool largest_;
  bool is_fp16_;
};

// Global-memory bitonic sort programs for cols > 2048
class TopKInitProgram final : public Program<TopKInitProgram> {
 public:
  TopKInitProgram(bool largest, bool is_fp16)
      : Program{"TopKInit"}, largest_{largest}, is_fp16_{is_fp16} {}

  Status GenerateShaderCode(ShaderHelper& sh) const override;

  WEBGPU_PROGRAM_DEFINE_UNIFORM_VARIABLES(
      {"cols", ProgramUniformVariableDataType::Int32},
      {"padded_cols", ProgramUniformVariableDataType::Int32});

 private:
  bool largest_;
  bool is_fp16_;
};

class TopKSortStepProgram final : public Program<TopKSortStepProgram> {
 public:
  TopKSortStepProgram(bool largest)
      : Program{"TopKSortStep"}, largest_{largest} {}

  Status GenerateShaderCode(ShaderHelper& sh) const override;

  WEBGPU_PROGRAM_DEFINE_UNIFORM_VARIABLES(
      {"block_size", ProgramUniformVariableDataType::Uint32},
      {"gap", ProgramUniformVariableDataType::Uint32},
      {"padded_cols", ProgramUniformVariableDataType::Uint32},
      {"total_threads", ProgramUniformVariableDataType::Uint32});

 private:
  bool largest_;
};

class TopKOutputProgram final : public Program<TopKOutputProgram> {
 public:
  TopKOutputProgram()
      : Program{"TopKOutput"} {}

  Status GenerateShaderCode(ShaderHelper& sh) const override;

  WEBGPU_PROGRAM_DEFINE_UNIFORM_VARIABLES(
      {"padded_cols", ProgramUniformVariableDataType::Int32},
      {"k", ProgramUniformVariableDataType::Int32});
};

// Chunked top-k for cols > 2048 and small k. Each workgroup takes the best kp (k rounded up to a power of two and at
// least 2) of a chunk of 2048 elements of one row and writes them sorted best first. The first level reads the input.
// Each later level merges 2048 / kp sorted candidate lists. The last level has one chunk per row and writes the k
// outputs.
class TopKChunkProgram final : public Program<TopKChunkProgram> {
 public:
  TopKChunkProgram(uint32_t kp, bool first, bool last, bool largest, bool is_fp16)
      : Program{"TopKChunk"}, kp_{kp}, first_{first}, last_{last}, largest_{largest}, is_fp16_{is_fp16} {}

  Status GenerateShaderCode(ShaderHelper& sh) const override;

  WEBGPU_PROGRAM_DEFINE_UNIFORM_VARIABLES(
      {"in_len", ProgramUniformVariableDataType::Uint32},
      {"num_chunks", ProgramUniformVariableDataType::Uint32},
      {"k", ProgramUniformVariableDataType::Uint32},
      {"total_workgroups", ProgramUniformVariableDataType::Uint32});

  static constexpr uint32_t kChunk = 2048;
  static constexpr uint32_t kWorkgroup = 256;
  static constexpr uint32_t kMaxK = 256;

 private:
  uint32_t kp_;
  bool first_;
  bool last_;
  bool largest_;
  bool is_fp16_;
};

class TopK final : public WebGpuKernel {
 public:
  TopK(const OpKernelInfo& info) : WebGpuKernel{info} {
    opset_ = info.node().SinceVersion();
    info.GetAttrOrDefault<int64_t>("axis", &axis_, -1);
    info.GetAttrOrDefault<int64_t>("largest", &largest_, 1);
    info.GetAttrOrDefault<int64_t>("sorted", &sorted_, 1);
    if (opset_ <= 9) {
      int64_t k_temp = 0;
      ORT_ENFORCE(info.GetAttr<int64_t>("k", &k_temp).IsOK());
      attr_k_ = k_temp;
    }
  }

  Status ComputeInternal(ComputeContext& context) const override;

 private:
  int64_t axis_ = -1;
  int64_t largest_ = 1;
  int64_t sorted_ = 1;
  int64_t attr_k_ = 0;
  int opset_;
};

}  // namespace webgpu
}  // namespace onnxruntime
