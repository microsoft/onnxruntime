// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <string>
#include <sstream>
#include "core/providers/webgpu/nn/grouped_conv.h"
#include "core/providers/webgpu/shader_helper.h"
#include "core/providers/webgpu/shader_variable.h"
#include "core/providers/webgpu/nn/fuse_utils.h"

namespace onnxruntime {
namespace webgpu {

// NHWC depthwise: one output channel per group, so the channel index is shared by x, w and the
// output and the input-channel loop collapses. Everything is indexed in whole channel vectors,
// which is what makes this form worth separating - the general path below must index x one scalar
// channel at a time.
static std::string CalculateResultDepthwiseVec(const ShaderVariableHelper& x, const ShaderVariableHelper& w,
                                               uint32_t kernel_height, uint32_t kernel_width) {
  std::stringstream ss;
  if (kernel_height) {
    ss << "let x_row_base = batch * uniforms.x_shape[1];\n"
       << "let w_plane = uniforms.w_shape[2] * uniforms.w_shape[3];\n";
    for (uint32_t row = 0; row < kernel_height; ++row) {
      ss << "{ let xHeight = xRCCorner.x + " << row << " * i32(uniforms.dilations[0]);\n"
         << "if (xHeight >= 0 && xHeight < i32(uniforms.x_shape[1])) {\n"
         << "let x_base = ((x_row_base + u32(xHeight)) * uniforms.x_shape[2]) * uniforms.x_shape[3] + output_channel;\n";
      for (uint32_t col = 0; col < kernel_width; ++col) {
        ss << "{ let xWidth = xRCCorner.y + " << col << " * i32(uniforms.dilations[1]);\n"
           << "if (xWidth >= 0 && xWidth < i32(uniforms.x_shape[2])) {\n"
           << "value += " << x.GetByOffset("x_base + u32(xWidth) * uniforms.x_shape[3]")
           << " * " << w.GetByOffset(std::to_string(row * kernel_width + col) + "u * w_plane + output_channel")
           << ";\n}}\n";
      }
      ss << "}}\n";
    }
    return ss.str();
  }
  // Offsets are stepped rather than rebuilt: only the width index changes inside the inner loop,
  // and it moves by one channel vector, so a tap costs one multiply-add instead of the full
  // four-dimensional index construction. This kernel does nine of them per output for a 3x3 and is
  // bound by that arithmetic, not by its (fully cached) reads.
  ss << "let x_row_base = batch * uniforms.x_shape[1];\n"
     << "let w_plane = uniforms.w_shape[2] * uniforms.w_shape[3];\n"
     << "for (var wHeight: u32 = 0u; wHeight < uniforms.w_shape[0]; wHeight++) {\n"
     << "  let xHeight = xRCCorner.x + i32(wHeight * uniforms.dilations[0]);\n"
     << "  if (xHeight < 0 || xHeight >= i32(uniforms.x_shape[1])) {\n"
     << "    continue;\n"
     << "  }\n"
     << "  let x_base = ((x_row_base + u32(xHeight)) * uniforms.x_shape[2]) * uniforms.x_shape[3] + output_channel;\n"
     << "  let w_base = wHeight * uniforms.w_shape[1] * w_plane + output_channel;\n"
     << "  for (var wWidth: u32 = 0u; wWidth < uniforms.w_shape[1]; wWidth++) {\n"
     << "    let xWidth = xRCCorner.y + i32(wWidth * uniforms.dilations[1]);\n"
     << "    if (xWidth < 0 || xWidth >= i32(uniforms.x_shape[2])) {\n"
     << "      continue;\n"
     << "    }\n"
     << "    value += " << x.GetByOffset("x_base + u32(xWidth) * uniforms.x_shape[3]")
     << " * " << w.GetByOffset("w_base + wWidth * w_plane") << ";\n"
     << "  }\n"
     << "}\n";
  return ss.str();
}

std::string CanculateResult(const ShaderVariableHelper& x, const ShaderVariableHelper& w, bool is_channels_last) {
  std::stringstream ss;
  if (is_channels_last) {
    ss << "for (var wHeight: u32 = 0u; wHeight < uniforms.w_shape[0]; wHeight++) {\n"
       << "    let xHeight = xRCCorner.x + i32(wHeight * uniforms.dilations[0]);\n"
       << "    if (xHeight < 0 || xHeight >= i32(uniforms.x_shape[1])) {\n"
       << "      continue;\n"
       << "    }\n"
       << ""
       << "    for (var wWidth: u32 = 0u; wWidth < uniforms.w_shape[1]; wWidth++) {\n"
       << "      let xWidth = xRCCorner.y + i32(wWidth * uniforms.dilations[1]);\n"
       << "      if (xWidth < 0 || xWidth >= i32(uniforms.x_shape[2])) {\n"
       << "        continue;\n"
       << "      }\n"
       << ""
       << "    for (var wInChannel: u32 = 0u; wInChannel < uniforms.w_shape[2]; wInChannel++) {\n"
       << "      let input_channel = in_channel_offset + wInChannel;\n"
       << "      let x_indices = x_indices_t(batch, u32(xHeight), u32(xWidth), input_channel);\n"
       << "      let w_indices = w_indices_t(wHeight, wWidth, wInChannel, output_channel);\n"
       << "      let xVal = " << x.GetByIndices("x_indices") << ";\n"
       << "      let wVal = " << w.GetByIndices("w_indices") << ";\n"
       << "      value += xVal * wVal;\n"
       << "    }\n"
       << "  }\n"
       << "}\n";
  } else {
    ss << "for (var wInChannel: u32 = 0u; wInChannel < uniforms.w_shape[1]; wInChannel++) {\n"
       << "  let input_channel = in_channel_offset + wInChannel;\n"
       << "  for (var wHeight: u32 = 0u; wHeight < uniforms.w_shape[2]; wHeight++) {\n"
       << "    let xHeight = xRCCorner.x + i32(wHeight * uniforms.dilations[0]);\n"
       << ""
       << "    if (xHeight < 0 || xHeight >= i32(uniforms.x_shape[2])) {\n"
       << "      continue;\n"
       << "    }\n"
       << ""
       << "    for (var wWidth: u32 = 0u; wWidth < uniforms.w_shape[3]; wWidth++) {\n"
       << "      let xWidth = xRCCorner.y + i32(wWidth * uniforms.dilations[1]);\n"
       << "      if (xWidth < 0 || xWidth >= i32(uniforms.x_shape[3])) {\n"
       << "        continue;\n"
       << "      }\n"
       << ""
       << "      let x_indices = x_indices_t(batch, input_channel, u32(xHeight), u32(xWidth));\n"
       << "      let w_indices = w_indices_t(output_channel, wInChannel, wHeight, wWidth);\n"
       << "      let xVal = " << x.GetByIndices("x_indices") << ";\n"
       << "      let wVal = " << w.GetByIndices("w_indices") << ";\n"
       << "      value += xVal * wVal;\n"
       << "    }\n"
       << "  }\n"
       << "}\n";
  }
  return ss.str();
}

Status GroupedConvProgram::GenerateShaderCode(ShaderHelper& shader) const {
  // The depthwise form addresses x and w by offset, so it does not pull in the shape uniforms the
  // way GetByIndices does - but it still reads them for the loop bounds and the strides it steps
  // by, so ask for them explicitly.
  const auto& x = shader.AddInput("x", ShaderUsage::UseUniform | ShaderUsage::UseValueTypeAlias |
                                           ShaderUsage::UseIndicesTypeAlias | ShaderUsage::UseShapeAndStride);
  const auto& w = shader.AddInput("w", ShaderUsage::UseUniform | ShaderUsage::UseValueTypeAlias |
                                           ShaderUsage::UseIndicesTypeAlias | ShaderUsage::UseShapeAndStride);
  const auto& output = shader.AddOutput("output", ShaderUsage::UseUniform | ShaderUsage::UseIndicesTypeAlias | ShaderUsage::UseValueTypeAlias | ShaderUsage::UseElementTypeAlias);
  std::string apply_activation = GetActivationSnippet(activation_, "output_value_t", "output_element_t");
  shader.AdditionalImplementation() << GetActivationDeclaration(activation_, "output_value_t", "output_element_t");
  shader.MainFunctionBody() << shader.GuardAgainstOutOfBoundsWorkgroupSizes("uniforms.output_size")
                            << "let output_indices = " << output.OffsetToIndices("global_idx") << ";\n"
                            << "let batch: u32 = output_indices[0];\n"
                            << "let output_channel: u32 = " << output.IndicesGet("output_indices", is_channels_last_ ? "3" : "1") << ";\n"
                            << "let xRCCorner_x: u32 = " << output.IndicesGet("output_indices", is_channels_last_ ? "1" : "2") << ";\n"
                            << "let xRCCorner_y: u32 = " << output.IndicesGet("output_indices", is_channels_last_ ? "2" : "3") << ";\n"
                            << "let xRCCorner: vec2<i32> = vec2<i32>(i32(xRCCorner_x), i32(xRCCorner_y)) * "
                               "vec2<i32>(i32(uniforms.strides[0]), i32(uniforms.strides[1])) - "
                               "vec2<i32>(i32(uniforms.pads[0]), i32(uniforms.pads[1]));\n"
                            << "var value: output_value_t = output_value_t(0);\n";
  if (depthwise_vec_) {
    shader.MainFunctionBody() << CalculateResultDepthwiseVec(x, w, unroll_kernel_height_, unroll_kernel_width_);
  } else {
    shader.MainFunctionBody()
        << "let group_id = output_channel * uniforms.components / uniforms.output_channels_per_group;\n"
        << "let in_channel_offset = group_id * " << w.IndicesGet("uniforms.w_shape", is_channels_last_ ? 2 : 1) << ";\n"
        << CanculateResult(x, w, is_channels_last_);
  }
  if (has_bias_) {
    const auto& b = shader.AddInput("b", ShaderUsage::UseUniform | ShaderUsage::UseValueTypeAlias);
    shader.MainFunctionBody() << "value += " + b.GetByIndices("output_channel") + ";\n";
  }
  shader.MainFunctionBody() << apply_activation << "\n";
  shader.MainFunctionBody() << output.SetByOffset("global_idx", "value");
  return Status::OK();
}

}  // namespace webgpu
}  // namespace onnxruntime
