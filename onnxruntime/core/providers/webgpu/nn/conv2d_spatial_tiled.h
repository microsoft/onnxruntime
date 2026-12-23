// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <cstdint>
#include <vector>

#include "core/framework/data_types.h"
#include "core/providers/webgpu/nn/fuse_utils.h"
#include "core/providers/webgpu/program.h"
#include "core/providers/webgpu/shader_helper.h"

namespace onnxruntime {
namespace webgpu {

struct Conv2dSpatialTiledConfig {
  uint32_t output_channels_tile = 0;
  uint32_t output_vectors_tile = 0;
  uint32_t output_components = 0;
  uint32_t tile_width = 0;
  uint32_t tile_height = 0;
  uint32_t patch_width = 0;
  uint32_t patch_height = 0;
  uint32_t pixel_threads = 0;
  uint32_t thread_count = 0;
  uint32_t workgroup_storage_bytes = 0;
};

// Spatial-tiled 3x3 NHWC support: FP32/FP16, group=1, dilation=1, stride 1,
// input channels a positive multiple of 4 and output channel counts that are a positive
// multiple of 32 (vec4 output tiles) or <= 16 (scalar output tiles with tail guards).
// Larger non-multiple-of-32 counts and stride 2 stay on Conv2dMM.
bool GetConv2dSpatialTiledConfig(uint32_t output_channels,
                                 Conv2dSpatialTiledConfig& config);

bool CanApplyConv2dSpatialTiled(bool is_channels_last, int64_t group, MLDataType data_type,
                                int64_t kernel_height, int64_t kernel_width,
                                const std::vector<uint32_t>& strides,
                                const std::vector<uint32_t>& dilations,
                                int64_t input_channels, int64_t output_channels);

bool Conv2dSpatialTiledFitsGeometry(int64_t batch, int64_t input_height, int64_t input_width,
                                    uint32_t input_channels, int64_t output_height, int64_t output_width,
                                    uint32_t output_channels, uint32_t pad_h, uint32_t pad_w);

bool Conv2dSpatialTiledFitsDeviceLimits(const Conv2dSpatialTiledConfig& config,
                                        uint32_t max_workgroup_size_x,
                                        uint32_t max_workgroup_size_y,
                                        uint32_t max_invocations_per_workgroup,
                                        uint32_t max_workgroup_storage_size);

class Conv2dSpatialTiledProgram final : public Program<Conv2dSpatialTiledProgram> {
 public:
  Conv2dSpatialTiledProgram(const Activation& activation, bool has_bias,
                            uint32_t output_components)
      : Program("Conv2dSpatialTiled"),
        activation_(activation),
        has_bias_(has_bias),
        output_components_(output_components) {}

  Status GenerateShaderCode(ShaderHelper& shader) const override;

  WEBGPU_PROGRAM_DEFINE_UNIFORM_VARIABLES(
      {"in_h", ProgramUniformVariableDataType::Uint32},
      {"in_w", ProgramUniformVariableDataType::Uint32},
      {"out_h", ProgramUniformVariableDataType::Uint32},
      {"out_w", ProgramUniformVariableDataType::Uint32},
      {"pads", ProgramUniformVariableDataType::Uint32},
      {"cin_vec", ProgramUniformVariableDataType::Uint32},
      {"cout_vec", ProgramUniformVariableDataType::Uint32},
      {"oc_tiles", ProgramUniformVariableDataType::Uint32},
      {"logical_dispatch_x", ProgramUniformVariableDataType::Uint32},
      {"logical_dispatch_y", ProgramUniformVariableDataType::Uint32},
      {"logical_dispatch_z", ProgramUniformVariableDataType::Uint32},
      WEBGPU_PROGRAM_ACTIVATION_UNIFORM_VARIABLES);

 private:
  const Activation& activation_;
  bool has_bias_;
  uint32_t output_components_;
};

// Dedicated program for ResizeConcatConv so the normal Conv2dSpatialTiled
// shader source and pipeline cache stay unchanged.
class ResizeConcatConvProgram final : public Program<ResizeConcatConvProgram> {
 public:
  ResizeConcatConvProgram(const Activation& activation, bool has_bias, uint32_t output_components)
      : Program("ResizeConcatConv"),
        activation_(activation),
        has_bias_(has_bias),
        output_components_(output_components) {}

  Status GenerateShaderCode(ShaderHelper& shader) const override;

  WEBGPU_PROGRAM_DEFINE_UNIFORM_VARIABLES(
      {"in_h", ProgramUniformVariableDataType::Uint32},
      {"in_w", ProgramUniformVariableDataType::Uint32},
      {"out_h", ProgramUniformVariableDataType::Uint32},
      {"out_w", ProgramUniformVariableDataType::Uint32},
      {"pads", ProgramUniformVariableDataType::Uint32},
      {"cin_vec", ProgramUniformVariableDataType::Uint32},
      {"cout_vec", ProgramUniformVariableDataType::Uint32},
      {"oc_tiles", ProgramUniformVariableDataType::Uint32},
      {"logical_dispatch_x", ProgramUniformVariableDataType::Uint32},
      {"logical_dispatch_y", ProgramUniformVariableDataType::Uint32},
      {"logical_dispatch_z", ProgramUniformVariableDataType::Uint32},
      {"low_h", ProgramUniformVariableDataType::Uint32},
      {"low_w", ProgramUniformVariableDataType::Uint32},
      {"low_c_vec", ProgramUniformVariableDataType::Uint32},
      {"skip_c_vec", ProgramUniformVariableDataType::Uint32},
      {"shift_h", ProgramUniformVariableDataType::Uint32},
      {"shift_w", ProgramUniformVariableDataType::Uint32},
      WEBGPU_PROGRAM_ACTIVATION_UNIFORM_VARIABLES);

 private:
  const Activation& activation_;
  bool has_bias_;
  uint32_t output_components_;
};

}  // namespace webgpu
}  // namespace onnxruntime
