// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include "core/providers/webgpu/program.h"
#include "core/providers/webgpu/webgpu_kernel.h"

namespace onnxruntime {
namespace contrib {
namespace webgpu {

using namespace onnxruntime::webgpu;
using onnxruntime::webgpu::ComputeContext;

class SkipLayerNormProgram final : public Program<SkipLayerNormProgram> {
 public:
  SkipLayerNormProgram(bool has_beta, bool has_bias, bool has_input_skip_bias_sum, bool simplified,
                       bool split_hidden_dim, bool reuse_input, bool reuse_skip)
      : Program{"SkipLayerNorm"},
        hasBeta_{has_beta},
        hasBias_{has_bias},
        has_input_skip_bias_sum_{has_input_skip_bias_sum},
        simplified_{simplified},
        split_hidden_dim_{split_hidden_dim},
        reuse_input_{reuse_input},
        reuse_skip_{reuse_skip} {}

  Status GenerateShaderCode(ShaderHelper& sh) const override;

  WEBGPU_PROGRAM_DEFINE_UNIFORM_VARIABLES(
      {"components", ProgramUniformVariableDataType::Uint32},
      {"hidden_size", ProgramUniformVariableDataType::Uint32},
      {"epsilon", ProgramUniformVariableDataType::Float32},
      {"skip_size", ProgramUniformVariableDataType::Uint32},
      {"norm_count", ProgramUniformVariableDataType::Uint32});

 private:
  bool hasBeta_;
  bool hasBias_;
  bool has_input_skip_bias_sum_;
  bool simplified_;
  bool split_hidden_dim_;
  bool reuse_input_;
  bool reuse_skip_;
};

template <bool simplified>
class SkipLayerNorm final : public WebGpuKernel {
 public:
  SkipLayerNorm(const OpKernelInfo& info) : WebGpuKernel(info) {
    info.GetAttrOrDefault<float>("epsilon", &epsilon_, 1e-05f);
  }

  Status ComputeInternal(ComputeContext& context) const override;

 protected:
  std::string cache_hint;

 private:
  float epsilon_;
};

// Configures and dispatches a SkipLayerNormProgram. Centralizes program-setup logic
// (uniform variables, components, split_hidden_dim heuristic, workgroup sizing) so callers
// other than the SkipLayerNorm kernel (e.g. fused MatMulNBits ops) do not need to duplicate it.
// `beta`, `bias` and `input_skip_bias_sum` may be nullptr.
Status RunSkipLayerNormProgram(ComputeContext& context,
                               const Tensor* x,
                               const Tensor* skip,
                               const Tensor* gamma,
                               const Tensor* beta,
                               const Tensor* bias,
                               float epsilon,
                               bool simplified,
                               Tensor* output,
                               Tensor* input_skip_bias_sum);

}  // namespace webgpu
}  // namespace contrib
}  // namespace onnxruntime
