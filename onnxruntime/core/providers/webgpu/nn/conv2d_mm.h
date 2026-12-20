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
// NVIDIA Conv2dMM wide-tile/swizzle tuning was measured across Turing (RTX 2060 Mobile),
// Ampere (RTX 3060) and Blackwell (RTX 5070/5080/5060). Other NVIDIA architectures keep
// the generic Conv2dMM shader until measured.
inline bool IsConv2dMMNvidiaTunedTarget(std::string_view vendor, std::string_view architecture) {
  return vendor == std::string_view("nvidia") &&
         (architecture == std::string_view("turing") ||
          architecture == std::string_view("ampere") ||
          architecture == std::string_view("blackwell"));
}

// 8x16 workgroup-Y tiling was measured beneficial on NVIDIA Turing/Ampere/Blackwell and
// Intel gen-12lp (UHD 770 / Iris Xe). Intel xe-lpg (Arrow Lake-S) and unmeasured GPUs keep 8x8.
inline bool IsConv2dMMWideWorkgroupYTarget(std::string_view vendor, std::string_view architecture) {
  return IsConv2dMMNvidiaTunedTarget(vendor, architecture) ||
         (vendor == std::string_view("intel") && architecture == std::string_view("gen-12lp"));
}

struct Conv2dMMStaticParams {
  uint32_t x_h = 0;
  uint32_t x_w = 0;
  uint32_t x_cvec = 0;
  uint32_t w_kw = 0;
  uint32_t w_cin = 0;
  uint32_t w_row_stride = 0;
  uint32_t dim_inner = 0;
  uint32_t out_w = 0;
  uint32_t pad_h = 0;
  uint32_t pad_w = 0;
  uint32_t stride_h = 1;
  uint32_t stride_w = 1;
  uint32_t dil_h = 1;
  uint32_t dil_w = 1;
  // Dimensions and attributes are only baked when the graph guarantees they cannot change between runs.
  bool specialize = false;
};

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
  bool UseRowTable() const;
  Conv2dMMProgram& SetStaticParams(const Conv2dMMStaticParams& params) {
    static_params_ = params;
    return *this;
  }
  Conv2dMMProgram& SetNvidiaTuning(bool enabled) {
    nvidia_tuning_ = enabled;
    return *this;
  }

  WEBGPU_PROGRAM_DEFINE_UNIFORM_VARIABLES(
      {"dim_a_outer", ProgramUniformVariableDataType::Uint32},
      {"dim_b_outer", ProgramUniformVariableDataType::Uint32},
      {"dim_inner", ProgramUniformVariableDataType::Uint32},
      {"pads", ProgramUniformVariableDataType::Uint32},
      {"strides", ProgramUniformVariableDataType::Uint32},
      {"dilations", ProgramUniformVariableDataType::Uint32},
      {"out_width_mul", ProgramUniformVariableDataType::Uint32},
      {"out_width_shift", ProgramUniformVariableDataType::Uint32},
      {"in_channels_mul", ProgramUniformVariableDataType::Uint32},
      {"in_channels_shift", ProgramUniformVariableDataType::Uint32},
      {"kernel_width_mul", ProgramUniformVariableDataType::Uint32},
      {"kernel_width_shift", ProgramUniformVariableDataType::Uint32},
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
  Conv2dMMStaticParams static_params_;
  bool nvidia_tuning_ = false;
};

Conv2dMMProgram CreateConv2dMMProgram(const Activation& activation, const std::vector<const Tensor*>& inputs, const std::vector<uint32_t>& pads, const std::vector<uint32_t>& strides, const std::vector<uint32_t>& dilations, Tensor* output, uint32_t dim_a_outer, uint32_t dim_b_outer, uint32_t dim_inner, bool is_channels_last, const std::vector<TensorShape>& modified_input_output_shapes, bool allow_nvidia_tuning, bool allow_wide_workgroup_y = false, bool specialize = false);

}  // namespace webgpu
}  // namespace onnxruntime
