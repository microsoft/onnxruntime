// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <cstdint>
#include <string_view>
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
  uint32_t pixel_block_width = 2;
  bool wide_tile = false;
};

// Spatial-tiled 3x3 NHWC support: FP32/FP16, group=1, dilation=1, stride 1,
// input channels a positive multiple of 4 and output channel counts that are a positive
// multiple of 32 (vec4 output tiles) or <= 16 (scalar output tiles with tail guards).
// Larger non-multiple-of-32 counts and stride 2 stay on Conv2dMM.
bool GetConv2dSpatialTiledConfig(uint32_t output_channels,
                                 Conv2dSpatialTiledConfig& config,
                                 bool narrow_output_tile = false,
                                 uint32_t pixel_block_width = 2,
                                 bool wide_tile = false);

// Pixel-block width for a thread along the tile width: 4-wide halves the per-tile pixel
// threads (16x8: 32 -> 16; 8x8: 16 -> 8) and total threads. Selected for small-subgroup
// adapters, for Turing, and for low input/output channel counts on Ampere, which measure
// faster at 4-wide while larger-channel shapes on newer NVIDIA families regress.
uint32_t Conv2dSpatialTiledPixelBlockWidth(uint32_t subgroup_min_size, std::string_view architecture,
                                           int64_t input_channels, int64_t output_channels);

// Whether a scalar-output config should use the 32-wide tile row instead of its default
// row width. Only scalar tiles with at most two output vectors benefit, and only on the
// 4-wide and Ampere paths.
bool Conv2dSpatialTiledPrefersWideScalarTile(const Conv2dSpatialTiledConfig& config,
                                             uint32_t pixel_block_width,
                                             std::string_view architecture);

bool CanApplyConv2dSpatialTiled(bool is_channels_last, int64_t group, MLDataType data_type,
                                int64_t kernel_height, int64_t kernel_width,
                                const std::vector<uint32_t>& strides,
                                const std::vector<uint32_t>& dilations,
                                int64_t input_channels, int64_t output_channels);

bool Conv2dSpatialTiledFitsGeometry(int64_t batch, int64_t input_height, int64_t input_width,
                                    uint32_t input_channels, int64_t output_height, int64_t output_width,
                                    uint32_t output_channels, uint32_t pad_h, uint32_t pad_w,
                                    bool narrow_output_tile = false, uint32_t pixel_block_width = 2,
                                    bool wide_tile = false);

bool Conv2dSpatialTiledFitsDeviceLimits(const Conv2dSpatialTiledConfig& config,
                                        uint32_t max_workgroup_size_x,
                                        uint32_t max_workgroup_size_y,
                                        uint32_t max_invocations_per_workgroup,
                                        uint32_t max_workgroup_storage_size);

// Whether a spatial-tiled dispatch should prefetch the next chunk's weights into
// registers to hide global load latency. Based only on dispatch parallelism.
bool Conv2dSpatialTiledPrefersWeightPrefetch(uint64_t workgroups);

// Whether the narrow output tile should replace the standard tile: only when both
// dispatches stay within the low-parallelism weight-prefetch gate and narrowing
// does not increase the workgroup count.
bool Conv2dSpatialTiledPrefersNarrowOutputTile(uint64_t base_workgroups, uint64_t narrow_workgroups);

class Conv2dSpatialTiledProgram final : public Program<Conv2dSpatialTiledProgram> {
 public:
  Conv2dSpatialTiledProgram(const Activation& activation, bool has_bias,
                            uint32_t output_components, bool has_residual = false,
                            bool broadcast_residual = false, bool prefetch_weights = false,
                            uint32_t pixel_block_width = 2, bool wide_tile = false)
      : Program("Conv2dSpatialTiled"),
        activation_(activation),
        has_bias_(has_bias),
        output_components_(output_components),
        prefetch_weights_(prefetch_weights),
        has_residual_(has_residual),
        broadcast_residual_(broadcast_residual),
        pixel_block_width_(pixel_block_width),
        wide_tile_(wide_tile) {}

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
  bool prefetch_weights_;
  bool has_residual_;
  bool broadcast_residual_;
  uint32_t pixel_block_width_;
  bool wide_tile_;
};

}  // namespace webgpu
}  // namespace onnxruntime
