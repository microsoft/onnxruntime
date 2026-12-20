#pragma once

#include <cstdint>
#include <string_view>
#include <vector>

#include "core/providers/webgpu/nn/fuse_utils.h"
#include "core/providers/webgpu/program.h"
#include "core/providers/webgpu/shader_helper.h"

namespace onnxruntime {
namespace webgpu {

inline constexpr uint32_t kConv2dSpatialTiledTileWidth = 8;
inline constexpr uint32_t kConv2dSpatialTiledTileHeight = 8;

struct Conv2dSpatialTiledConfig {
  uint32_t output_channels_tile = 0;
  uint32_t output_vectors_tile = 0;
  uint32_t stride = 0;
  uint32_t patch_width = 0;
  uint32_t patch_height = 0;
  uint32_t pixel_threads = 0;
  uint32_t thread_count = 0;
  uint32_t workgroup_storage_bytes = 0;
};

bool GetConv2dSpatialTiledConfig(uint32_t output_channels, uint32_t stride,
                                 Conv2dSpatialTiledConfig& config);

// Spatial-tiled 3x3 support matrix: FP32, NHWC, group=1, ReLU/no activation, dilation=1,
// stride 1 or stride 2 (the latter only when both output spatial dimensions are >= 64),
// input channels a positive multiple of 4 and output channels a positive multiple of 32.
// Everything else, and devices below the required workgroup/storage limits, fall back to Conv2dMM.
bool CanApplyConv2dSpatialTiled(bool is_channels_last, int64_t group,
                                ActivationKind activation_kind, bool is_float32,
                                uint32_t kernel_height, uint32_t kernel_width,
                                const std::vector<uint32_t>& strides,
                                const std::vector<uint32_t>& dilations,
                                uint32_t input_channels, uint32_t output_channels,
                                int64_t output_height, int64_t output_width);

bool Conv2dSpatialTiledFitsGeometry(int64_t batch, int64_t input_height, int64_t input_width,
                                    uint32_t input_channels, int64_t output_height, int64_t output_width,
                                    uint32_t output_channels, uint32_t pad_h, uint32_t pad_w);

// Defensive check for adapters reporting limits below WebGPU defaults or for future larger tiles.
bool Conv2dSpatialTiledFitsDeviceLimits(const Conv2dSpatialTiledConfig& config,
                                        uint32_t max_workgroup_size_x,
                                        uint32_t max_workgroup_size_y,
                                        uint32_t max_invocations_per_workgroup,
                                        uint32_t max_workgroup_storage_size);

// Enable only architectures measured on real hardware: Intel gen-12lp (UHD 770 / Iris Xe) and
// xe-lpg (Arrow Lake-S), plus NVIDIA Turing (RTX 2060 Mobile). Other architectures, including
// Ampere and Blackwell variants that regressed or were not validated, keep Conv2dMM.
inline bool IsConv2dSpatialTiledTarget(std::string_view vendor, std::string_view architecture) {
  if (vendor == std::string_view("intel")) {
    return architecture == std::string_view("gen-12lp") ||
           architecture == std::string_view("xe-lpg");
  }
  if (vendor == std::string_view("nvidia")) {
    return architecture == std::string_view("turing");
  }
  return false;
}

class Conv2dSpatialTiledProgram final : public Program<Conv2dSpatialTiledProgram> {
 public:
  Conv2dSpatialTiledProgram(const Activation& activation, bool has_bias,
                            uint32_t input_channels, uint32_t output_channels, uint32_t stride)
      : Program("Conv2dSpatialTiled"),
        activation_(activation),
        has_bias_(has_bias),
        input_channels_(input_channels),
        output_channels_(output_channels),
        stride_(stride) {}

  Status GenerateShaderCode(ShaderHelper& shader) const override;

  WEBGPU_PROGRAM_DEFINE_UNIFORM_VARIABLES(
      {"in_h", ProgramUniformVariableDataType::Uint32},
      {"in_w", ProgramUniformVariableDataType::Uint32},
      {"out_h", ProgramUniformVariableDataType::Uint32},
      {"out_w", ProgramUniformVariableDataType::Uint32},
      {"pads", ProgramUniformVariableDataType::Uint32},
      {"logical_dispatch_x", ProgramUniformVariableDataType::Uint32},
      {"logical_dispatch_y", ProgramUniformVariableDataType::Uint32},
      {"logical_dispatch_z", ProgramUniformVariableDataType::Uint32});

 private:
  const Activation& activation_;
  bool has_bias_;
  uint32_t input_channels_;
  uint32_t output_channels_;
  uint32_t stride_;
};

}  // namespace webgpu
}  // namespace onnxruntime
