// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
#include <string>
#include <vector>
#include <iterator>
#include <algorithm>
#include "core/common/safeint.h"
#include "core/providers/webgpu/compute_context.h"
#include "core/providers/webgpu/nn/conv2d_mm.h"
#include "core/providers/webgpu/shader_helper.h"
#include "core/providers/webgpu/webgpu_supported_types.h"
#include "core/providers/webgpu/nn/activation_util.h"
#include "core/providers/webgpu/math/matmul_packed.h"
#include "core/providers/webgpu/nn/conv_utils.h"
#include "core/providers/webgpu/nn/fuse_utils.h"
#include "core/providers/webgpu/webgpu_utils.h"
#include "core/providers/webgpu/math/gemm_utils.h"

namespace onnxruntime {
namespace webgpu {
namespace {
// Finds (mul, shift) so that (x * mul) >> shift == x / d for every 0 <= x <= x_max,
// with the intermediate product fitting in uint32. Returns false when no such pair exists;
// the caller then keeps the integer division fallback.
bool FindMagicDivisor(uint32_t d, uint32_t x_max, uint32_t& mul_out, uint32_t& shift_out) {
  if (d == 0) {
    return false;
  }
  for (uint32_t shift = 1; shift <= 31; ++shift) {
    const uint64_t two_s = uint64_t{1} << shift;
    const uint64_t mul = (two_s + d - 1) / d;
    if (mul > 0xFFFFFFFFull || static_cast<uint64_t>(x_max) * mul > 0xFFFFFFFFull) {
      continue;
    }
    // With e = mul*d - 2^shift, floor(x*mul/2^shift) == floor(x/d) for all x <= x_max iff
    // (d-1)*2^shift + x_max*e < d*2^shift (the remainder plus the accumulated error stays
    // below one quotient step).
    const uint64_t e = mul * d - two_s;
    if ((static_cast<uint64_t>(d - 1) * two_s + static_cast<uint64_t>(x_max) * e) < static_cast<uint64_t>(d) * two_s) {
      mul_out = static_cast<uint32_t>(mul);
      shift_out = shift;
      return true;
    }
  }
  return false;
}
}  // namespace

std::string Conv2dMMProgram::Conv2dCommonSnippet(const ShaderVariableHelper& x, const ShaderVariableHelper& w, const Activation& activation, std::string data_type, uint32_t inner_element_size_x, uint32_t inner_element_size_w, uint32_t inner_element_size) const {
  const bool specialize = is_channels_last_ && static_params_.specialize;
  const Conv2dMMStaticParams& sp = static_params_;
  auto get_x_snippet = [&](int32_t inner_element_size) -> std::string {
    switch (inner_element_size) {
      case 1:
        return "resData = " + x.GetByOffset("xIndex") + ";";
      case 3:
        return "resData = vec3<x_element_t>(" + x.GetByOffset("xIndex") + ", " + x.GetByOffset("xIndex + 1") + ", " + x.GetByOffset("xIndex + 2") + ");";
      case 4:
        return "resData = " + x.GetByOffset("xIndex") + ";\n ";
      default:
        ORT_THROW("inner_element_size", inner_element_size, " is not supported.");
    }
  };
  const std::string w_row_stride = specialize ? std::to_string(sp.w_row_stride) : "i32(uniforms.w_shape[3])";
  auto get_w_snippet = [&](int32_t inner_element_size) -> std::string {
    switch (inner_element_size) {
      case 1:
        return "return " + w.GetByOffset("row * " + w_row_stride + " + colIn") + ";\n";
      case 4:
        return "return " + w.GetByOffset("row * " + w_row_stride + "  + colIn") + ";\n";
      default:
        ORT_THROW("inner_element_size ", inner_element_size, " is not supported.");
    }
  };
  // The vec3 path assembles three scalar loads, so its channel coordinate is not packed.
  const std::string coord_a_snippet = is_channels_last_ ? "let coord = vec4<i32>(batch, xRow, xCol, xCh / " + std::to_string(inner_element_size_x == 3 ? 1 : inner_element_size_x) + ");" : "let coord = vec4<i32>(batch, xCh, xRow, xCol);";
  const std::string coord_res_snippet = is_channels_last_
                                            ? (specialize
                                                   ? "let outRow = row / " + std::to_string(sp.out_w) +
                                                         ";\n"
                                                         "    let outCol = row - outRow * " +
                                                         std::to_string(sp.out_w) +
                                                         ";\n"
                                                         "    let coords = vec4<i32>(batch, outRow, outCol, col / " +
                                                         std::to_string(inner_element_size) + ");"
                                                   : "var outRow : i32; var outCol : i32;\n"
                                                     "    if (uniforms.out_width_mul != 0u) {\n"
                                                     "      outRow = i32((u32(row) * uniforms.out_width_mul) >> uniforms.out_width_shift);\n"
                                                     "    } else {\n"
                                                     "      outRow = row / outWidth;\n"
                                                     "    }\n"
                                                     "    outCol = row - outRow * outWidth;\n"
                                                     "    let coords = vec4<i32>(batch, outRow, outCol, col / " +
                                                         std::to_string(inner_element_size) + ");")
                                            : "let coords = vec4<i32>(batch, row, col / outWidth, col % outWidth);";

  const std::string xHeight = is_channels_last_
                                  ? (specialize ? std::to_string(sp.x_h) : "i32(uniforms.x_shape[1])")
                                  : "i32(uniforms.x_shape[2])";
  const std::string xWidth = is_channels_last_
                                 ? (specialize ? std::to_string(sp.x_w) : "i32(uniforms.x_shape[2])")
                                 : "i32(uniforms.x_shape[3])";
  const std::string row = is_channels_last_ ? "row" : "col";
  const std::string col = is_channels_last_ ? "col" : "row";
  std::stringstream read_x_snippet;
  read_x_snippet << "let inChannels = " << (specialize ? std::to_string(sp.w_cin) : "i32(uniforms.w_shape[2])") << ";\n";
  if (is_channels_last_) {
    if (UseRowTable()) {
      // The output row/column of every input row of the workgroup tile is constant across
      // the K loop; it is computed once into the shared tables before the loop starts.
      const uint32_t row_mask = WorkgroupSizeY() * static_cast<uint32_t>(elements_per_thread_[1]) - 1;
      read_x_snippet
          << "let outRow = mm_row_y[" << row << " & " << row_mask << "];\n"
          << "let outCol = mm_row_x[" << row << " & " << row_mask << "];\n";
    } else if (specialize) {
      // Shapes and attributes are baked into the shader, so the compiler folds the
      // coordinate arithmetic and its divisions into multiply-shifts/constants.
      read_x_snippet
          << "let outRow = " << row << " / " << sp.out_w << ";\n"
          << "let outCol = " << row << " - outRow * " << sp.out_w << ";\n";
    } else {
      // Offset arithmetic instead of repeated integer divisions, like the DirectML kernels.
      // The divisors are replaced by a multiply-shift pair when an exact one fits in uint32
      // (computed on the host), with the plain division kept as a fallback.
      read_x_snippet
          << "var outRow : i32;\n"
          << "var outCol : i32;\n"
          << "if (uniforms.out_width_mul != 0u) {\n"
          << "  outRow = i32((u32(" << row << ") * uniforms.out_width_mul) >> uniforms.out_width_shift);\n"
          << "} else {\n"
          << "  outRow = " << row << " / i32(uniforms.result_shape[2]);\n"
          << "}\n"
          << "outCol = " << row << " - outRow * i32(uniforms.result_shape[2]);\n";
    }
    if (specialize) {
      read_x_snippet
          << "let kOuter = " << col << " / " << sp.w_cin << ";\n"
          << "let xCh = " << col << " - kOuter * " << sp.w_cin << ";\n"
          << "let WRow = kOuter / " << sp.w_kw << ";\n"
          << "let WCol = kOuter - WRow * " << sp.w_kw << ";\n";
    } else {
      read_x_snippet
          << "var kOuter = 0;\n"
          << "var xCh = 0;\n"
          << "if (uniforms.in_channels_mul != 0u) {\n"
          << "  kOuter = i32((u32(" << col << ") * uniforms.in_channels_mul) >> uniforms.in_channels_shift);\n"
          << "} else {\n"
          << "  kOuter = " << col << " / inChannels;\n"
          << "}\n"
          << "xCh = " << col << " - kOuter * inChannels;\n"
          << "var WRow = 0;\n"
          << "if (uniforms.kernel_width_mul != 0u) {\n"
          << "  WRow = i32((u32(kOuter) * uniforms.kernel_width_mul) >> uniforms.kernel_width_shift);\n"
          << "} else {\n"
          << "  WRow = kOuter / i32(uniforms.w_shape[1]);\n"
          << "}\n"
          << "let WCol = kOuter - WRow * i32(uniforms.w_shape[1]);\n";
    }
  } else {
    read_x_snippet
        << "let outWidth = i32(uniforms.result_shape[3]);\n"
        << "let outRow = " << row << " / outWidth;\n "
        << "let outCol = " << row << " % outWidth;\n"
        << "let WRow = " << col << " / (i32(uniforms.w_shape[1]) * inChannels);\n"
        << "let WCol = " << col << " / inChannels % i32(uniforms.w_shape[1]);\n"
        << "let xCh = " << col << " % inChannels;\n";
  }
  if (specialize) {
    read_x_snippet
        << "let xRow = outRow * " << sp.stride_h << " + WRow * " << sp.dil_h << " - " << sp.pad_h << ";\n"
        << "let xCol = outCol * " << sp.stride_w << " + WCol * " << sp.dil_w << " - " << sp.pad_w << ";\n";
  } else {
    read_x_snippet
        << "let xRow = outRow * i32(uniforms.strides[0]) + i32(uniforms.dilations[0]) * WRow - i32(uniforms.pads[0]);\n"
        << "let xCol = outCol * i32(uniforms.strides[1]) + i32(uniforms.dilations[1]) * WCol - i32(uniforms.pads[1]);\n";
  }
  std::string coord_or_index;
  if (specialize) {
    const std::string ch_div = std::to_string(inner_element_size_x == 3 ? 1 : inner_element_size_x);
    coord_or_index = "  let xIndex = ((batch * " + std::to_string(sp.x_h) + " + xRow) * " +
                     std::to_string(sp.x_w) + " + xCol) * " + std::to_string(sp.x_cvec) + " + (xCh / " + ch_div + ");\n";
  } else {
    coord_or_index = "  " + coord_a_snippet + "\n  let xIndex = getIndexFromCoords4D(coord, vec4<i32>(uniforms.x_shape));\n";
  }
  read_x_snippet
      << "var resData = " << TypeSnippet(inner_element_size_x, data_type) << "(0.0);\n "
      << "// The bounds checking is always needed since we use it to pad zero for\n"
      << "// the \" same \" padding type.\n"
      << "if (xRow >= 0 && xRow < " << xHeight << " && xCol >= 0 && xCol < " << xWidth << ") {\n"
      << coord_or_index
      << "  " << get_x_snippet(inner_element_size_x)
      << "}\n"
      << "return resData;";
  std::stringstream sample_x;
  if (is_channels_last_) {
    if (fit_a_outer_ && fit_inner_) {
      sample_x << "let col = colIn * " << inner_element_size_x << ";\n"
               << read_x_snippet.str();
    } else {
      sample_x << "let col = colIn * " << inner_element_size_x << ";\n"
               << "if(row < i32(uniforms.dim_a_outer) && col < i32(uniforms.dim_inner)) {\n"
               << "  " << read_x_snippet.str() << "\n"
               << "}\n"
               << "return " << TypeSnippet(inner_element_size_x, data_type) << "(0.0);\n";
    }
  } else {
    if (fit_inner_ && fit_b_outer_) {
      sample_x << "let col = colIn * " << inner_element_size_x << ";\n"
               << read_x_snippet.str();
    } else {
      sample_x << "let col = colIn * " << inner_element_size_x << ";\n"
               << "if (row < i32(uniforms.dim_inner) && col < i32(uniforms.dim_b_outer)) {\n"
               << "  " << read_x_snippet.str() << "\n"
               << "}\n"
               << "return " << TypeSnippet(inner_element_size_x, data_type) << "(0.0);\n";
    }
  }
  std::stringstream sample_w;
  if (is_channels_last_) {
    if (fit_inner_ && fit_b_outer_) {
      sample_w << get_w_snippet(inner_element_size_w);
    } else {
      sample_w << "let col = colIn * " << inner_element_size_w << ";\n"
               << "if(row < i32(uniforms.dim_inner) && col < i32(uniforms.dim_b_outer)) {\n"
               << "  " << get_w_snippet(inner_element_size_w) << "\n"
               << "}\n"
               << "return " << TypeSnippet(inner_element_size_w, data_type) << "(0.0);\n";
    }
  } else {
    sample_w << "let col = colIn * " << inner_element_size_w << ";\n"
             << "if (row < i32(uniforms.dim_inner) && col < i32(uniforms.dim_a_outer)) {\n"
             << "  " << get_w_snippet(inner_element_size_w) << "\n"
             << "}\n"
             << "return " << TypeSnippet(inner_element_size_w, data_type) << "(0.0);\n";
  }
  const std::string res_type = TypeSnippet(inner_element_size, data_type);
  const std::string a_type = is_channels_last_ ? TypeSnippet(inner_element_size_x, data_type) : TypeSnippet(inner_element_size_w, data_type);
  const std::string b_type = is_channels_last_ ? TypeSnippet(inner_element_size_w, data_type) : TypeSnippet(inner_element_size_x, data_type);
  const std::string apply_activation = GetActivationSnippet(activation, res_type, data_type);
  std::stringstream user_code;
  // Emit activation helpers before mm_write uses them.
  user_code << GetActivationDeclaration(activation, res_type, data_type);
  user_code << "fn mm_readA(batch : i32, row : i32, colIn : i32) -> " << a_type << " {\n"
            << (is_channels_last_ ? sample_x.str() : sample_w.str())
            << "}\n"
            << "\n"
            << "fn mm_readB(batch : i32, row : i32, colIn : i32) -> " << b_type << " {\n"
            << (is_channels_last_ ? sample_w.str() : sample_x.str())
            << "}\n"
            << "\n"
            << "fn mm_write(batch : i32, row : i32, colIn : i32, valueIn : " << res_type << ") {\n"
            << "  let col = colIn * " << inner_element_size << ";\n"
            << "  if(row < i32(uniforms.dim_a_outer) && col < i32(uniforms.dim_b_outer)) {\n"
            << "    var value = valueIn;\n"
            << "    let outWidth = " << (is_channels_last_ ? " i32(uniforms.result_shape[2]) " : " i32(uniforms.result_shape[3]) ") << ";\n"
            << "    " << coord_res_snippet << "\n"
            << "    " << BiasSnippet(has_bias_) << "\n"
            << (has_residual_ ? "    value = value + getResidualByOutputCoords(coords);\n" : "")
            << "    " << apply_activation << "\n"
            << "    setOutputAtCoords(coords[0], coords[1], coords[2], coords[3], value);\n"
            << "  }\n"
            << "}\n";
  return user_code.str();
}

Status Conv2dMMProgram::GenerateShaderCode(ShaderHelper& shader) const {
  const auto& x = shader.AddInput("x", ShaderUsage::UseUniform | ShaderUsage::UseShapeAndStride | ShaderUsage::UseIndicesTypeAlias | ShaderUsage::UseValueTypeAlias | ShaderUsage::UseElementTypeAlias);
  const auto& w = shader.AddInput("w", ShaderUsage::UseUniform | ShaderUsage::UseShapeAndStride | ShaderUsage::UseIndicesTypeAlias | ShaderUsage::UseValueTypeAlias);
  const auto& result = shader.AddOutput("result", ShaderUsage::UseUniform | ShaderUsage::UseShapeAndStride | ShaderUsage::UseIndicesTypeAlias);

  std::stringstream declaration_functions;
  declaration_functions << "fn setOutputAtIndex(flatIndex : i32, value : " << (is_vec4_ ? "vec4<x_element_t>" : "x_element_t") << ") {\n"
                        << "  " << result.SetByOffset("u32(flatIndex)", (is_vec4_ ? "vec4<x_element_t>(value)" : "x_element_t(value)")) << "\n"
                        << "}\n"
                        << "fn setOutputAtCoords(d0 : i32, d1 : i32, d2 : i32, d3 : i32, value : " << (is_vec4_ ? "vec4<x_element_t>" : "x_element_t") << "){\n"
                        << "  let flatIndex = getOutputIndexFromCoords(vec4<i32>(d0, d1, d2, d3));\n"
                        << "  setOutputAtIndex(flatIndex, value);\n"
                        << "}\n";
  std::vector<const ShaderVariableHelper*> inputs = {&x, &w};
  if (has_bias_) {
    const auto& bias = shader.AddInput("bias", ShaderUsage::UseUniform | ShaderUsage::UseIndicesTypeAlias | ShaderUsage::UseValueTypeAlias | ShaderUsage::UseElementTypeAlias);
    inputs.push_back(&bias);
    declaration_functions << "fn getBiasByOutputCoords(coords : vec4<i32>) -> bias_value_t {" << "\n"
                          << "  return " << bias.GetByOffset(is_channels_last_ ? "u32(coords.w)" : "u32(coords.y)") << ";\n"
                          << "}";
  }
  if (has_residual_) {
    const auto& residual = shader.AddInput("residual", ShaderUsage::UseUniform | ShaderUsage::UseShapeAndStride | ShaderUsage::UseValueTypeAlias | ShaderUsage::UseElementTypeAlias);
    inputs.push_back(&residual);
    declaration_functions << "fn getResidualByOutputCoords(coords : vec4<i32>) -> "
                          << TypeSnippet(is_vec4_ ? 4 : 1, "x_element_t") << " {\n"
                          << "  let r = vec4<i32>(\n"
                          << "    select(0, coords.x, uniforms.residual_shape.x != 1u),\n"
                          << "    select(0, coords.y, uniforms.residual_shape.y != 1u),\n"
                          << "    select(0, coords.z, uniforms.residual_shape.z != 1u),\n"
                          << "    select(0, coords.w, uniforms.residual_shape.w != 1u));\n"
                          << "  let offset = u32(dot(r, vec4<i32>(i32(uniforms.residual_stride.x), "
                          << "i32(uniforms.residual_stride.y), i32(uniforms.residual_stride.z), 1)));\n"
                          << "  return " << residual.GetByOffset("offset") << ";\n"
                          << "}\n";
  }
  std::string section_prefix;
  std::string main_init;
  if (UseRowTable()) {
    const uint32_t row_per_thread = static_cast<uint32_t>(elements_per_thread_[1]);
    const uint32_t row_table_size = WorkgroupSizeY() * row_per_thread;
    const uint32_t thread_count = WorkgroupSizeX() * WorkgroupSizeY() * WorkgroupSizeZ();
    std::stringstream prefix;
    prefix << "var<workgroup> mm_row_y: array<i32, " << row_table_size << ">;\n"
           << "var<workgroup> mm_row_x: array<i32, " << row_table_size << ">;\n";
    section_prefix = prefix.str();

    std::stringstream init;
    init << "  for (var r = i32(local_idx); r < " << row_table_size << "; r = r + " << thread_count << ") {\n"
         << "    let row = globalRowStart + r;\n"
         << "    var outRow : i32;\n"
         << "    if (uniforms.out_width_mul != 0u) {\n"
         << "      outRow = i32((u32(row) * uniforms.out_width_mul) >> uniforms.out_width_shift);\n"
         << "    } else {\n"
         << "      outRow = row / i32(uniforms.result_shape[2]);\n"
         << "    }\n"
         << "    mm_row_y[r] = outRow;\n"
         << "    mm_row_x[r] = row - outRow * i32(uniforms.result_shape[2]);\n"
         << "  }\n"
         << "  workgroupBarrier();\n";
    main_init = init.str();
  }
  shader.AdditionalImplementation()
      << section_prefix
      << UtilFunctions("uniforms.result_stride")
      << declaration_functions.str()
      << Conv2dCommonSnippet(x, w, activation_, "x_element_t", element_size_[0], element_size_[1], element_size_[2]);
  std::string data_type = "x_element_t";

  return is_vec4_ ? MakeMatMulPackedVec4Source(shader, elements_per_thread_, WorkgroupSizeX(), WorkgroupSizeY(), data_type, /* batch_dims = */ nullptr, /* transpose_a = */ !is_channels_last_, /* transpose_b = */ false, 1.0f, true, 4, tile_inner_, false, 0, true, main_init, static_params_.specialize ? static_params_.dim_inner : 0u, is_channels_last_ && element_size_[0] == 4 && WorkgroupSizeX() >= 8 && WorkgroupSizeX() % 8 == 0)
                  : MakeMatMulPackedSource(shader, elements_per_thread_, WorkgroupSizeX(), WorkgroupSizeY(), data_type, /* batch_dims = */ nullptr, /*transpose_a = */ !is_channels_last_, /* transpose_b = */ false, 1.0f, true, tile_inner_, /* split_t = */ false, 0, true);
}

bool Conv2dMMProgram::UseRowTable() const {
  if (!is_vec4_ || !is_channels_last_ || WorkgroupSizeX() != 8) {
    return false;
  }
  const auto row_per_thread = elements_per_thread_[1];
  if (row_per_thread <= 0) {
    return false;
  }
  const uint32_t row_table_size = WorkgroupSizeY() * static_cast<uint32_t>(row_per_thread);
  return row_table_size >= 8 && row_table_size <= 256 && (row_table_size & (row_table_size - 1)) == 0;
}

Conv2dMMTuning SelectConv2dMMTuning(const ComputeContextBase& context, bool is_float16) {
  const auto& limits = context.DeviceLimits();
  // The wide tile uses at most 2048 vec4s of workgroup storage.
  const uint32_t wide_tile_storage = is_float16 ? 16384u : 32768u;
  return {
      limits.maxComputeWorkgroupSizeX >= 16 && limits.maxComputeWorkgroupSizeY >= 16 &&
          limits.maxComputeWorkgroupSizeZ >= 1 && limits.maxComputeInvocationsPerWorkgroup >= 256 &&
          limits.maxComputeWorkgroupStorageSize >= wide_tile_storage,
      limits.maxComputeWorkgroupSizeY >= 16 && limits.maxComputeInvocationsPerWorkgroup >= 128 &&
          limits.maxComputeWorkgroupStorageSize >= 16384u,
  };
}

Conv2dMMProgram CreateConv2dMMProgram(const Activation& activation, const std::vector<const Tensor*>& inputs, const std::vector<uint32_t>& pads, const std::vector<uint32_t>& strides, const std::vector<uint32_t>& dilations, Tensor* output, uint32_t dim_a_outer, uint32_t dim_b_outer, uint32_t dim_inner, bool is_channels_last, const std::vector<TensorShape>& input_output_shapes, bool allow_wide_tile, bool allow_wide_workgroup_y, bool specialize, const Tensor* residual) {
  const auto* input = inputs[0];
  const auto* weight = inputs[1];
  bool has_bias = inputs.size() > 2;
  const auto* bias = has_bias ? inputs[2] : nullptr;
  const bool has_residual = residual != nullptr;
  const auto& input_shape = input_output_shapes[0];
  auto in_channels = is_channels_last ? input_shape[3] : input_shape[1];
  const auto& output_shape = has_bias ? input_output_shapes[3] : input_output_shapes[2];
  auto batch_size = output_shape[0];
  const auto output_width = is_channels_last ? output_shape[2] : output_shape[3];
  const auto output_height = is_channels_last ? output_shape[1] : output_shape[2];
  const auto output_channels = is_channels_last ? output_shape[3] : output_shape[1];
  const int64_t output_spatial_size = SafeMul<int64_t>(output_width, output_height);
  // TODO: enable vec4 for NCHW
  const bool is_vec4 = is_channels_last && (in_channels % 4 == 0 || in_channels % 3 == 0) && output_channels % 4 == 0;

  // TODO: fine tune size
  const auto dispatch_x = is_channels_last ? output_channels : output_spatial_size;
  const auto dispatch_y = is_channels_last ? output_spatial_size : output_channels;
  // The wide tile and K=64 packing only apply to the vec4 (4 input channels per load)
  // path. Other paths keep the 8x8 workgroup so tile_inner stays divisible by its height.
  const bool use_vec4_tile = is_channels_last && is_vec4 && in_channels % 4 == 0;
  const uint32_t workgroup_x = (allow_wide_tile && use_vec4_tile && output_channels % 64 == 0) ? 16u : 8u;
  const uint32_t workgroup_y = (allow_wide_workgroup_y && use_vec4_tile && dim_a_outer > 8) ? 16u : 8u;
  std::vector<uint32_t> workgroup_size = {workgroup_x, workgroup_y, 1};
  InlinedVector<int64_t> elements_per_thread = {4, static_cast<int64_t>(dim_a_outer <= 8 ? 1 : 4), 1};

  const std::vector<uint32_t> dispatch = {
      narrow<uint32_t>(CeilDiv(CeilDiv(dispatch_x, static_cast<int64_t>(workgroup_size[0])), elements_per_thread[0])),
      narrow<uint32_t>(CeilDiv(CeilDiv(dispatch_y, static_cast<int64_t>(workgroup_size[1])), elements_per_thread[1])),
      narrow<uint32_t>(CeilDiv(CeilDiv(batch_size, static_cast<int64_t>(workgroup_size[2])), elements_per_thread[2])),
  };

  uint32_t inner_element_size = is_vec4 ? (is_channels_last && in_channels % 4 != 0 ? 3 : 4) : 1;
  auto tile_a_outer = static_cast<uint32_t>(workgroup_size[1] * elements_per_thread[1]);
  auto tile_b_outer = static_cast<uint32_t>(workgroup_size[0] * elements_per_thread[0]);
  auto tile_inner = std::max(workgroup_size[0] * inner_element_size, workgroup_size[1]);
  bool fit_a_outer = dim_a_outer % tile_a_outer == 0;
  bool fit_b_outer = dim_b_outer % tile_b_outer == 0;
  bool fit_inner = dim_inner % tile_inner == 0;
  std::vector<uint32_t> element_size = {is_vec4 ? inner_element_size : 1, static_cast<uint32_t>(is_vec4 ? 4 : 1), static_cast<uint32_t>(is_vec4 ? 4 : 1)};
  const auto components = is_vec4 ? 4 : 1;
  const auto input_components = static_cast<int>(inner_element_size == 3 ? 1 : inner_element_size);
  Conv2dMMProgram program(activation, tile_inner, fit_a_outer, fit_b_outer, fit_inner, is_channels_last, is_vec4, has_bias, has_residual, std::move(element_size), std::move(elements_per_thread));
  TensorShape reduced_input_shape = ReduceShapeByComponents(input_output_shapes[0], input_components);
  TensorShape reduced_weight_shape = ReduceShapeByComponents(input_output_shapes[1], components);
  TensorShape reduced_output_shape = ReduceShapeByComponents(input_output_shapes[has_bias ? 3 : 2], components);
  Conv2dMMStaticParams static_params;
  if (is_channels_last && reduced_input_shape.NumDimensions() == 4 &&
      reduced_weight_shape.NumDimensions() == 4 && reduced_output_shape.NumDimensions() == 4 &&
      pads.size() >= 2 && strides.size() >= 2 && dilations.size() >= 2) {
    static_params.specialize = specialize;
    if (specialize) {
      static_params.x_cvec = static_cast<uint32_t>(reduced_input_shape[3]);
      static_params.x_h = static_cast<uint32_t>(reduced_input_shape[1]);
      static_params.x_w = static_cast<uint32_t>(reduced_input_shape[2]);
      static_params.w_kw = static_cast<uint32_t>(reduced_weight_shape[1]);
      static_params.w_cin = static_cast<uint32_t>(reduced_weight_shape[2]);
      static_params.w_row_stride = static_cast<uint32_t>(reduced_weight_shape[3]);
      static_params.dim_inner = dim_inner;
      static_params.out_w = static_cast<uint32_t>(reduced_output_shape[2]);
      static_params.pad_h = pads[0];
      static_params.pad_w = pads[1];
    }
    static_params.stride_h = strides[0];
    static_params.stride_w = strides[1];
    static_params.dil_h = dilations[0];
    static_params.dil_w = dilations[1];
  }
  program.SetStaticParams(static_params);
  program.AddInputs({{input, ProgramTensorMetadataDependency::TypeAndRank, reduced_input_shape, input_components}, {weight, ProgramTensorMetadataDependency::TypeAndRank, reduced_weight_shape, components}});
  if (has_bias) {
    TensorShape reduced_bias_shape = ReduceShapeByComponents(input_output_shapes[2], components);
    program.AddInput({bias, ProgramTensorMetadataDependency::TypeAndRank, reduced_bias_shape, components});
  }
  if (has_residual) {
    TensorShape reduced_residual_shape = ReduceShapeByComponents(residual->Shape(), components);
    program.AddInput({residual, ProgramTensorMetadataDependency::TypeAndRank, reduced_residual_shape, components});
  }
  // Multiply-shift divisors for the channel-last input/output offset arithmetic. Zero mul
  // means no exact magic pair exists for the full index range; the shader then divides.
  uint32_t out_width_mul = 0;
  uint32_t out_width_shift = 0;
  uint32_t in_channels_mul = 0;
  uint32_t in_channels_shift = 0;
  uint32_t kernel_width_mul = 0;
  uint32_t kernel_width_shift = 0;
  if (is_channels_last) {
    const uint32_t out_width = narrow<uint32_t>(output_width);
    const uint64_t padded_rows =
        ((static_cast<uint64_t>(dim_a_outer) + tile_a_outer - 1) / tile_a_outer) * tile_a_outer;
    const uint32_t row_max = padded_rows > 0xFFFFFFFFull
                                 ? 0xFFFFFFFFu
                                 : static_cast<uint32_t>(padded_rows > 0 ? padded_rows - 1 : 0);
    if (!FindMagicDivisor(out_width, row_max, out_width_mul, out_width_shift)) {
      out_width_mul = out_width_shift = 0;
    }
    const uint64_t num_tiles = (static_cast<uint64_t>(dim_inner) + tile_inner - 1) / tile_inner;
    const uint64_t col_max64 = num_tiles * tile_inner;
    const uint32_t col_max = col_max64 > 0xFFFFFFFFull ? 0xFFFFFFFFu : static_cast<uint32_t>(col_max64);
    const uint32_t in_ch = narrow<uint32_t>(in_channels);
    if (in_ch != 0) {
      if (!FindMagicDivisor(in_ch, col_max, in_channels_mul, in_channels_shift)) {
        in_channels_mul = in_channels_shift = 0;
      }
      const uint64_t k_outer_max64 = col_max64 / in_ch + 1;
      const uint32_t k_outer_max = k_outer_max64 > 0xFFFFFFFFull ? 0xFFFFFFFFu : static_cast<uint32_t>(k_outer_max64);
      const uint32_t kernel_width = narrow<uint32_t>(input_output_shapes[1][1]);
      if (!FindMagicDivisor(kernel_width, k_outer_max, kernel_width_mul, kernel_width_shift)) {
        kernel_width_mul = kernel_width_shift = 0;
      }
    }
  }

  const auto stringify = [](const std::vector<uint32_t>& vec) -> std::string {
    std::ostringstream oss;
    std::transform(vec.begin(), vec.end(), std::ostream_iterator<std::string>(oss, ","), [](uint32_t i) { return std::to_string(i); });
    return oss.str();
  };

  program.CacheHint(activation.CacheKey(), is_channels_last, static_cast<uint32_t>(has_bias), static_cast<uint32_t>(has_residual), stringify({inner_element_size, static_cast<uint32_t>(is_vec4 ? 1 : 0), fit_a_outer, fit_b_outer, fit_inner, tile_a_outer, tile_b_outer, tile_inner, static_cast<uint32_t>(components), static_cast<uint32_t>(static_params.specialize), static_params.x_h, static_params.x_w, static_params.x_cvec, static_params.w_kw, static_params.w_cin, static_params.w_row_stride, static_params.dim_inner, static_params.out_w, static_params.pad_h, static_params.pad_w, static_params.specialize ? static_params.stride_h : 1, static_params.specialize ? static_params.stride_w : 1, static_params.specialize ? static_params.dil_h : 1, static_params.specialize ? static_params.dil_w : 1}))
      .AddOutput({output, ProgramTensorMetadataDependency::TypeAndRank, reduced_output_shape, components})
      .SetDispatchGroupSize(dispatch[0], dispatch[1], dispatch[2])
      .SetWorkgroupSize(workgroup_size[0], workgroup_size[1], workgroup_size[2])
      .AddUniformVariables({{static_cast<uint32_t>(dim_a_outer)},
                            {static_cast<uint32_t>(dim_b_outer)},
                            {static_cast<uint32_t>(dim_inner)},
                            {pads},
                            {strides},
                            {dilations},
                            {out_width_mul},
                            {out_width_shift},
                            {in_channels_mul},
                            {in_channels_shift},
                            {kernel_width_mul},
                            {kernel_width_shift},
                            {dispatch[0]},
                            {dispatch[1]},
                            {dispatch[2]}});
  // Activation uniforms must remain last because definitions and values are matched by index.
  AppendActivationUniformsData(activation, program);

  return program;
}

}  // namespace webgpu
}  // namespace onnxruntime
