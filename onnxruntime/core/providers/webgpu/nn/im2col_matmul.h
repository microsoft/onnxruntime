// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <vector>

#include "core/framework/tensor.h"
#include "core/framework/tensor_shape.h"
#include "core/providers/webgpu/compute_context.h"
#include "core/providers/webgpu/program.h"
#include "core/providers/webgpu/shader_helper.h"
#include "core/providers/webgpu/nn/fuse_utils.h"

namespace onnxruntime {
namespace webgpu {

// im2col Conv that stages input and weight tiles in workgroup memory: HWIO weights, each invocation owns
// one output vec4 column over tile_m / row_lanes rows.
class Im2ColMatMulProgram final : public Program<Im2ColMatMulProgram> {
 public:
  struct Config {
    uint32_t workgroup_size;
    uint32_t tile_m;
    uint32_t tile_n;
    uint32_t chunk_k;
    bool rows_tail;
    bool channels_tail;
    bool reduction_tail;
    bool vec_src;
    bool vec_dst;
    bool has_bias;
  };

  Im2ColMatMulProgram(const Config& config, const Activation& activation)
      : Program("Im2ColMatMul"), config_(config), activation_(activation) {}

  Status GenerateShaderCode(ShaderHelper& shader) const override;

  WEBGPU_PROGRAM_DEFINE_UNIFORM_VARIABLES(
      {"src_h", ProgramUniformVariableDataType::Uint32},
      {"src_w", ProgramUniformVariableDataType::Uint32},
      {"channel_i", ProgramUniformVariableDataType::Uint32},
      {"channel_o", ProgramUniformVariableDataType::Uint32},
      {"kernel_w", ProgramUniformVariableDataType::Uint32},
      {"output_w", ProgramUniformVariableDataType::Uint32},
      {"im2col_m", ProgramUniformVariableDataType::Uint32},
      {"im2col_k", ProgramUniformVariableDataType::Uint32},
      {"M_tiles", ProgramUniformVariableDataType::Uint32},
      {"N_tiles", ProgramUniformVariableDataType::Uint32},
      {"batch", ProgramUniformVariableDataType::Uint32},
      {"stride_h", ProgramUniformVariableDataType::Uint32},
      {"stride_w", ProgramUniformVariableDataType::Uint32},
      {"pad_h", ProgramUniformVariableDataType::Uint32},
      {"pad_w", ProgramUniformVariableDataType::Uint32},
      {"dilation_h", ProgramUniformVariableDataType::Uint32},
      {"dilation_w", ProgramUniformVariableDataType::Uint32},
      WEBGPU_PROGRAM_ACTIVATION_UNIFORM_VARIABLES);

 private:
  Config config_;
  const Activation& activation_;
};

// True when the Conv can run through ApplyIm2ColMatMulProgram. Depends only on the weight shape (OIHW), data type
// and attributes, so PrePack and Compute always agree. The weight is consumed as HWIO.
bool CanApplyIm2ColMatMulProgram(bool is_channels_last,
                                 const Activation& activation,
                                 const TensorShape& kernel_shape,
                                 uint32_t group,
                                 MLDataType data_type);

// `hwio_weight` is [Kh, Kw, Cin, Cout]. Input 0 is NHWC and input 2 is the optional bias.
Status ApplyIm2ColMatMulProgram(ComputeContext& context,
                                const Activation& activation,
                                const std::vector<uint32_t>& dilations,
                                const std::vector<uint32_t>& pads,
                                const std::vector<uint32_t>& strides,
                                const Tensor* hwio_weight,
                                Tensor* output);

}  // namespace webgpu
}  // namespace onnxruntime
