// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once
#include <string_view>
#include <vector>
#include <string>
#include "core/common/inlined_containers.h"
#include "core/providers/webgpu/webgpu_supported_types.h"
#include "core/providers/webgpu/webgpu_kernel.h"
#include "core/providers/webgpu/program.h"
#include "core/framework/tensor_shape.h"
#include "core/framework/tensor.h"
#include "core/providers/webgpu/nn/fuse_utils.h"
#include "core/providers/webgpu/shader_helper.h"

namespace onnxruntime {
namespace webgpu {
// Direct NHWC convolution for 3x3 kernels with small/medium channel counts. Each thread computes
// one output pixel for an output-channel tile: the input tile and the weights for each input-channel
// chunk are staged in shared memory once per workgroup and reused across pixels and all nine taps.
// Output channels are accumulated in registers and written as vec4 when the channel count allows it.
class Conv2dDirectProgram final : public Program<Conv2dDirectProgram> {
 public:
  Conv2dDirectProgram(bool has_bias, bool relu, bool is_float16,
                      uint32_t input_channels, uint32_t output_channels,
                      uint32_t output_tile = 32)
      : Program{"Conv2dDirect"},
        has_bias_(has_bias),
        relu_(relu),
        is_float16_(is_float16),
        input_channels_(input_channels),
        output_channels_(output_channels),
        output_tile_(output_tile) {}

  Status GenerateShaderCode(ShaderHelper& sh) const override;

  WEBGPU_PROGRAM_DEFINE_UNIFORM_VARIABLES({"output_height", ProgramUniformVariableDataType::Uint32},
                                          {"output_width", ProgramUniformVariableDataType::Uint32},
                                          {"input_height", ProgramUniformVariableDataType::Uint32},
                                          {"input_width", ProgramUniformVariableDataType::Uint32},
                                          {"pad_h", ProgramUniformVariableDataType::Uint32},
                                          {"pad_w", ProgramUniformVariableDataType::Uint32},
                                          {"logical_dispatch_x", ProgramUniformVariableDataType::Uint32},
                                          {"logical_dispatch_y", ProgramUniformVariableDataType::Uint32},
                                          {"logical_dispatch_z", ProgramUniformVariableDataType::Uint32});

 private:
  bool has_bias_;
  bool relu_;
  bool is_float16_;
  uint32_t input_channels_;
  uint32_t output_channels_;
  uint32_t output_tile_;
};

inline uint32_t Conv2dDirectOutputTile(uint32_t output_channels, uint32_t output_tile_cap = 32) {
  return output_channels < output_tile_cap ? output_channels : output_tile_cap;
}

inline uint32_t Conv2dDirectOutputComponents(uint32_t output_channels) {
  return output_channels % 4 == 0 ? 4 : 1;
}

struct Conv2dDirectPolicy {
  uint32_t max_output_channels;
  uint32_t output_tile;
};

// Measured per-architecture tuning: Intel gen-12lp (UHD 770 / Iris Xe) wins with 16-channel
// output tiles; Intel xe-lpg (Arrow Lake-S) and NVIDIA Blackwell win with 32-channel tiles.
// Ampere/Turing and unmeasured GPUs keep the bounded <=16-channel direct path.
inline Conv2dDirectPolicy GetConv2dDirectPolicy(std::string_view vendor, std::string_view architecture) {
  if (vendor == std::string_view("intel")) {
    if (architecture == std::string_view("gen-12lp")) {
      return {64, 16};
    }
    if (architecture == std::string_view("xe-lpg")) {
      return {64, 32};
    }
  } else if (vendor == std::string_view("nvidia") &&
             architecture == std::string_view("blackwell")) {
    return {64, 32};
  }
  return {16, 32};
}

bool CanApplyConv2dDirect(bool is_channels_last, int64_t group, MLDataType data_type,
                          uint32_t kernel_height, uint32_t kernel_width,
                          const std::vector<uint32_t>& strides, const std::vector<uint32_t>& dilations,
                          uint32_t input_channels, uint32_t output_channels,
                          uint32_t max_output_channels = 64);

bool Conv2dDirectFitsIndexRange(int64_t batch, int64_t input_height, int64_t input_width,
                                uint32_t input_channels, int64_t output_height, int64_t output_width,
                                uint32_t output_channels, uint32_t pad_h, uint32_t pad_w);

class Conv2dMMProgram final : public Program<Conv2dMMProgram> {
 public:
  Conv2dMMProgram(const Activation& activation, uint32_t tile_inner, bool fit_a_outer, bool fit_b_outer, bool fit_inner, bool is_channels_last, bool is_vec4, bool has_bias, std::vector<uint32_t>&& element_size, InlinedVector<int64_t>&& elements_per_thread) : Program("Conv2dMM"),
                                                                                                                                                                                                                                                                   activation_(activation),
                                                                                                                                                                                                                                                                   tile_inner_(tile_inner),
                                                                                                                                                                                                                                                                   fit_a_outer_(fit_a_outer),
                                                                                                                                                                                                                                                                   fit_b_outer_(fit_b_outer),
                                                                                                                                                                                                                                                                   fit_inner_(fit_inner),
                                                                                                                                                                                                                                                                   is_channels_last_(is_channels_last),
                                                                                                                                                                                                                                                                   is_vec4_(is_vec4),
                                                                                                                                                                                                                                                                   has_bias_(has_bias),
                                                                                                                                                                                                                                                                   element_size_(std::move(element_size)),
                                                                                                                                                                                                                                                                   elements_per_thread_(std::move(elements_per_thread)) {}

  std::string Conv2dCommonSnippet(const ShaderVariableHelper& x, const ShaderVariableHelper& w, const Activation& activation, std::string data_type, uint32_t inner_element_size_x = 4, uint32_t inner_element_size_w = 4, uint32_t inner_element_size = 4) const;
  Status GenerateShaderCode(ShaderHelper& sh) const override;

  WEBGPU_PROGRAM_DEFINE_UNIFORM_VARIABLES(
      {"dim_a_outer", ProgramUniformVariableDataType::Uint32},
      {"dim_b_outer", ProgramUniformVariableDataType::Uint32},
      {"dim_inner", ProgramUniformVariableDataType::Uint32},
      {"pads", ProgramUniformVariableDataType::Uint32},
      {"strides", ProgramUniformVariableDataType::Uint32},
      {"dilations", ProgramUniformVariableDataType::Uint32},
      {"logical_dispatch_x", ProgramUniformVariableDataType::Uint32},
      {"logical_dispatch_y", ProgramUniformVariableDataType::Uint32},
      {"logical_dispatch_z", ProgramUniformVariableDataType::Uint32},
      WEBGPU_PROGRAM_ACTIVATION_UNIFORM_VARIABLES);

 private:
  const Activation& activation_;
  uint32_t tile_inner_;
  bool fit_a_outer_;
  bool fit_b_outer_;
  bool fit_inner_;
  bool is_channels_last_;
  bool is_vec4_;
  bool has_bias_;
  std::vector<uint32_t> element_size_;
  InlinedVector<int64_t> elements_per_thread_;
};

Conv2dMMProgram CreateConv2dMMProgram(const Activation& activation, const std::vector<const Tensor*>& inputs, const std::vector<uint32_t>& pads, const std::vector<uint32_t>& strides, const std::vector<uint32_t>& dilations, Tensor* output, uint32_t dim_a_outer, uint32_t dim_b_outer, uint32_t dim_inner, bool is_channels_last, const std::vector<TensorShape>& modified_input_output_shapes);

}  // namespace webgpu
}  // namespace onnxruntime
