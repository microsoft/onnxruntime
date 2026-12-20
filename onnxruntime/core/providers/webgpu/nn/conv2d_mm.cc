// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
#include <string>
#include <vector>
#include <iterator>
#include <algorithm>
#include <initializer_list>
#include <limits>
#include "core/common/safeint.h"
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
std::string Conv2dMMProgram::Conv2dCommonSnippet(const ShaderVariableHelper& x, const ShaderVariableHelper& w, const Activation& activation, std::string data_type, uint32_t inner_element_size_x, uint32_t inner_element_size_w, uint32_t inner_element_size) const {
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
  auto get_w_snippet = [&](int32_t inner_element_size) -> std::string {
    switch (inner_element_size) {
      case 1:
        return "return " + w.GetByOffset("row * i32(uniforms.w_shape[3]) + colIn") + ";\n";
      case 4:
        return "return " + w.GetByOffset("row * i32(uniforms.w_shape[3])  + colIn") + ";\n";
      default:
        ORT_THROW("inner_element_size ", inner_element_size, " is not supported.");
    }
  };
  // The vec3 path assembles three scalar loads, so its channel coordinate is not packed.
  const std::string coord_a_snippet = is_channels_last_ ? "let coord = vec4<i32>(batch, xRow, xCol, xCh / " + std::to_string(inner_element_size_x == 3 ? 1 : inner_element_size_x) + ");" : "let coord = vec4<i32>(batch, xCh, xRow, xCol);";
  const std::string coord_res_snippet = is_channels_last_ ? "let coords = vec4<i32>(batch, row / outWidth, row % outWidth, col / " + std::to_string(inner_element_size) + ");" : "let coords = vec4<i32>(batch, row, col / outWidth, col % outWidth);";

  const std::string xHeight = is_channels_last_ ? "i32(uniforms.x_shape[1])" : "i32(uniforms.x_shape[2])";
  const std::string xWidth = is_channels_last_ ? "i32(uniforms.x_shape[2])" : "i32(uniforms.x_shape[3])";
  const std::string row = is_channels_last_ ? "row" : "col";
  const std::string col = is_channels_last_ ? "col" : "row";
  std::stringstream read_x_snippet;
  read_x_snippet
      << "let inChannels = i32(uniforms.w_shape[2]);\n"
      << "let outWidth = " << (is_channels_last_ ? "i32(uniforms.result_shape[2])" : "i32(uniforms.result_shape[3])") << ";\n"
      << "let outRow = " << row << " / outWidth;\n "
      << "let outCol = " << row << " % outWidth;\n"
      << "let WRow = " << col << " / (i32(uniforms.w_shape[1]) * inChannels);\n"
      << "let WCol = " << col << " / inChannels % i32(uniforms.w_shape[1]);\n"
      << "let xRow = outRow * i32(uniforms.strides[0]) + i32(uniforms.dilations[0]) * WRow - i32(uniforms.pads[0]);\n"
      << "let xCol = outCol * i32(uniforms.strides[1]) + i32(uniforms.dilations[1]) * WCol - i32(uniforms.pads[1]);\n"
      << "let xCh = " << col << " % inChannels;\n"
      << "var resData = " << TypeSnippet(inner_element_size_x, data_type) << "(0.0);\n "
      << "// The bounds checking is always needed since we use it to pad zero for\n"
      << "// the \" same \" padding type.\n"
      << "if (xRow >= 0 && xRow < " << xHeight << " && xCol >= 0 && xCol < " << xWidth << ") {\n"
      << "  " << coord_a_snippet << "\n"
      << "  let xIndex = getIndexFromCoords4D(coord, vec4<i32>(uniforms.x_shape));\n"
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
  shader.AdditionalImplementation()
      << UtilFunctions("uniforms.result_stride")
      << declaration_functions.str()
      << Conv2dCommonSnippet(x, w, activation_, "x_element_t", element_size_[0], element_size_[1], element_size_[2]);
  std::string data_type = "x_element_t";

  return is_vec4_ ? MakeMatMulPackedVec4Source(shader, elements_per_thread_, WorkgroupSizeX(), WorkgroupSizeY(), data_type, /* batch_dims = */ nullptr, /* transpose_a = */ !is_channels_last_, /* transpose_b = */ false, 1.0f, true, 4, tile_inner_, false, 0, true)
                  : MakeMatMulPackedSource(shader, elements_per_thread_, WorkgroupSizeX(), WorkgroupSizeY(), data_type, /* batch_dims = */ nullptr, /*transpose_a = */ !is_channels_last_, /* transpose_b = */ false, 1.0f, true, tile_inner_, /* split_t = */ false, 0, true);
}

Conv2dMMProgram CreateConv2dMMProgram(const Activation& activation, const std::vector<const Tensor*>& inputs, const std::vector<uint32_t>& pads, const std::vector<uint32_t>& strides, const std::vector<uint32_t>& dilations, Tensor* output, uint32_t dim_a_outer, uint32_t dim_b_outer, uint32_t dim_inner, bool is_channels_last, const std::vector<TensorShape>& input_output_shapes) {
  const auto* input = inputs[0];
  const auto* weight = inputs[1];
  bool has_bias = inputs.size() > 2;
  const auto* bias = has_bias ? inputs[2] : nullptr;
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
  std::vector<uint32_t> workgroup_size = {8, 8, 1};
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
  Conv2dMMProgram program(activation, tile_inner, fit_a_outer, fit_b_outer, fit_inner, is_channels_last, is_vec4, has_bias, std::move(element_size), std::move(elements_per_thread));
  TensorShape reduced_input_shape = ReduceShapeByComponents(input_output_shapes[0], input_components);
  TensorShape reduced_weight_shape = ReduceShapeByComponents(input_output_shapes[1], components);
  TensorShape reduced_output_shape = ReduceShapeByComponents(input_output_shapes[has_bias ? 3 : 2], components);
  program.AddInputs({{input, ProgramTensorMetadataDependency::TypeAndRank, reduced_input_shape, input_components}, {weight, ProgramTensorMetadataDependency::TypeAndRank, reduced_weight_shape, components}});
  if (has_bias) {
    TensorShape reduced_bias_shape = ReduceShapeByComponents(input_output_shapes[2], components);
    program.AddInput({bias, ProgramTensorMetadataDependency::TypeAndRank, reduced_bias_shape, components});
  }
  const auto stringify = [](const std::vector<uint32_t>& vec) -> std::string {
    std::ostringstream oss;
    std::transform(vec.begin(), vec.end(), std::ostream_iterator<std::string>(oss, ","), [](uint32_t i) { return std::to_string(i); });
    return oss.str();
  };

  program.CacheHint(activation.CacheKey(), is_channels_last, stringify({inner_element_size, static_cast<uint32_t>(is_vec4 ? 1 : 0), fit_a_outer, fit_b_outer, fit_inner, tile_a_outer, tile_b_outer, tile_inner, static_cast<uint32_t>(components)}))
      .AddOutput({output, ProgramTensorMetadataDependency::TypeAndRank, reduced_output_shape, components})
      .SetDispatchGroupSize(dispatch[0], dispatch[1], dispatch[2])
      .SetWorkgroupSize(workgroup_size[0], workgroup_size[1], workgroup_size[2])
      .AddUniformVariables({{static_cast<uint32_t>(dim_a_outer)},
                            {static_cast<uint32_t>(dim_b_outer)},
                            {static_cast<uint32_t>(dim_inner)},
                            {pads},
                            {strides},
                            {dilations},
                            {dispatch[0]},
                            {dispatch[1]},
                            {dispatch[2]}});
  // Activation uniforms must remain last because definitions and values are matched by index.
  AppendActivationUniformsData(activation, program);

  return program;
}

bool CanApplyConv2dDirect(bool is_channels_last, int64_t group, MLDataType data_type,
                          uint32_t kernel_height, uint32_t kernel_width,
                          const std::vector<uint32_t>& strides, const std::vector<uint32_t>& dilations,
                          uint32_t input_channels, uint32_t output_channels,
                          uint32_t max_output_channels) {
  const bool supported_type = data_type == DataTypeImpl::GetType<float>() ||
                              data_type == DataTypeImpl::GetType<MLFloat16>();
  return is_channels_last && group == 1 && supported_type &&
         kernel_height == 3 && kernel_width == 3 &&
         strides.size() == 2 && strides[0] == 1 && strides[1] == 1 &&
         dilations.size() == 2 && dilations[0] == 1 && dilations[1] == 1 &&
         input_channels % 4 == 0 && input_channels >= 4 &&
         output_channels >= 1 && output_channels <= max_output_channels;
}

bool Conv2dDirectFitsIndexRange(int64_t batch, int64_t input_height, int64_t input_width,
                                uint32_t input_channels, int64_t output_height, int64_t output_width,
                                uint32_t output_channels, uint32_t pad_h, uint32_t pad_w) {
  constexpr int64_t kMaxInt32 = std::numeric_limits<int32_t>::max();
  if (batch <= 0 || input_height <= 0 || input_width <= 0 || output_height <= 0 || output_width <= 0 ||
      batch > kMaxInt32 || input_height > kMaxInt32 || input_width > kMaxInt32 ||
      output_height > kMaxInt32 || output_width > kMaxInt32 ||
      pad_h > static_cast<uint32_t>(kMaxInt32) || pad_w > static_cast<uint32_t>(kMaxInt32)) {
    return false;
  }
  const auto product_fits_int32 = [kMaxInt32](std::initializer_list<int64_t> factors) {
    uint64_t product = 1;
    for (const int64_t factor : factors) {
      if (factor <= 0 || product > static_cast<uint64_t>(kMaxInt32) / static_cast<uint64_t>(factor)) {
        return false;
      }
      product *= static_cast<uint64_t>(factor);
    }
    return true;
  };
  return product_fits_int32({batch, input_height, input_width, input_channels / 4}) &&
         product_fits_int32({batch, output_height, output_width, output_channels}) &&
         product_fits_int32({9, input_channels, output_channels});
}

Status Conv2dDirectProgram::GenerateShaderCode(ShaderHelper& shader) const {
  const auto& x = shader.AddInput("x", ShaderUsage::UseValueTypeAlias);
  const auto& w = shader.AddInput("w", ShaderUsage::UseValueTypeAlias);
  const ShaderVariableHelper* bias = nullptr;
  if (has_bias_) {
    bias = &shader.AddInput("bias", ShaderUsage::UseValueTypeAlias);
  }
  const auto& result = shader.AddOutput("result", ShaderUsage::UseValueTypeAlias);

  constexpr uint32_t kTile = 8;
  constexpr uint32_t kInTile = kTile + 2;
  constexpr uint32_t kThreads = 64;
  const uint32_t cin_vec = input_channels_ / 4;
  // Choose a chunk count that divides cin_vec so the loading and compute loops have no tail branches.
  const uint32_t chunks = (cin_vec % 2 == 0) ? 2u : 1u;
  const uint32_t out_tile = Conv2dDirectOutputTile(output_channels_, output_tile_);
  const uint32_t out_vec_tile = out_tile / 4;
  const uint32_t output_components = Conv2dDirectOutputComponents(output_channels_);
  const bool vector_output = output_components == 4;
  const uint32_t oc_tiles = (output_channels_ + out_tile - 1) / out_tile;
  const bool has_oc_tail = output_channels_ % out_tile != 0;
  const uint32_t cout_vec = output_channels_ / 4;
  const uint32_t input_tile_vecs = kInTile * kInTile * chunks;
  const uint32_t shared_weight_count = vector_output
                                           ? 9 * chunks * 4 * out_vec_tile
                                           : 9 * chunks * 4 * out_tile;
  const auto to_f32 = [this](const std::string& expression) {
    return is_float16_ ? "f32(" + expression + ")" : expression;
  };
  const auto to_f32_vec4 = [this](const std::string& expression) {
    return is_float16_ ? "vec4<f32>(" + expression + ")" : expression;
  };

  std::stringstream declarations;
  declarations << "var<workgroup> conv_tile: array<vec4<f32>, " << input_tile_vecs << ">;\n";
  if (vector_output) {
    declarations << "var<workgroup> conv_weights: array<vec4<f32>, " << shared_weight_count << ">;\n";
  } else {
    declarations << "var<workgroup> conv_weights: array<f32, " << shared_weight_count << ">;\n";
  }
  shader.AdditionalImplementation() << declarations.str();

  std::stringstream body;
  body << "  let logical_x = workgroup_idx % uniforms.logical_dispatch_x;\n"
       << "  let logical_yz = workgroup_idx / uniforms.logical_dispatch_x;\n"
       << "  let logical_y = logical_yz % uniforms.logical_dispatch_y;\n"
       << "  let logical_z = logical_yz / uniforms.logical_dispatch_y;\n"
       << "  if (logical_z >= uniforms.logical_dispatch_z) { return; }\n"
       << "  let batch = i32(logical_z / " << oc_tiles << "u);\n"
       << "  let oc_tile = i32(logical_z % " << oc_tiles << "u);\n"
       << "  let gx = i32(logical_x);\n"
       << "  let gy = i32(logical_y);\n"
       << "  let lx = i32(local_id.x);\n"
       << "  let ly = i32(local_id.y);\n"
       << "  let tid = i32(local_idx);\n";
  if (vector_output) {
    for (uint32_t g = 0; g < out_vec_tile; ++g) {
      body << "  var acc" << g << " = vec4<f32>(0.0);\n";
    }
  } else {
    for (uint32_t o = 0; o < out_tile; ++o) {
      body << "  var acc" << o << " : f32 = 0.0;\n";
    }
  }

  body << "  for (var c0 = 0; c0 < " << cin_vec << "; c0 = c0 + " << chunks << ") {\n"
       << "    for (var i = tid; i < " << input_tile_vecs << "; i = i + " << kThreads << ") {\n"
       << "      let p = i / " << chunks << ";\n"
       << "      let cc = i % " << chunks << ";\n"
       << "      let sy = p / " << kInTile << ";\n"
       << "      let sx = p % " << kInTile << ";\n"
       << "      let iy = gy * " << kTile << " + sy - i32(uniforms.pad_h);\n"
       << "      let ix = gx * " << kTile << " + sx - i32(uniforms.pad_w);\n"
       << "      var v = vec4<f32>(0.0);\n"
       << "      if (iy >= 0 && iy < i32(uniforms.input_height) && ix >= 0 && ix < i32(uniforms.input_width)) {\n"
       << "        let x_offset = ((u32(batch) * uniforms.input_height + u32(iy)) * uniforms.input_width + u32(ix)) * "
       << cin_vec << "u + u32(c0 + cc);\n"
       << "        v = " << to_f32_vec4(x.GetByOffset("x_offset")) << ";\n"
       << "      }\n"
       << "      conv_tile[i] = v;\n"
       << "    }\n";
  if (vector_output) {
    body << "    for (var i = tid; i < " << shared_weight_count << "; i = i + " << kThreads << ") {\n"
         << "      let oc = i % " << out_vec_tile << ";\n"
         << "      let q = i / " << out_vec_tile << ";\n"
         << "      let lane = q % 4;\n"
         << "      let qq = q / 4;\n"
         << "      let ch = qq % " << chunks << ";\n"
         << "      let tap = qq / " << chunks << ";\n"
         << "      let global_oc = oc_tile * " << out_vec_tile << " + oc;\n";
    if (has_oc_tail) {
      body << "      var wv = vec4<f32>(0.0);\n"
           << "      if (global_oc < " << cout_vec << ") {\n"
           << "        let w_offset = ((u32(tap) * " << input_channels_
           << "u + (u32(c0 + ch) * 4u + u32(lane))) * " << cout_vec << "u + u32(global_oc));\n"
           << "        wv = " << to_f32_vec4(w.GetByOffset("w_offset")) << ";\n"
           << "      }\n"
           << "      conv_weights[i] = wv;\n";
    } else {
      body << "      let w_offset = ((u32(tap) * " << input_channels_
           << "u + (u32(c0 + ch) * 4u + u32(lane))) * " << cout_vec << "u + u32(global_oc));\n"
           << "      conv_weights[i] = " << to_f32_vec4(w.GetByOffset("w_offset")) << ";\n";
    }
    body << "    }\n";
  } else {
    body << "    for (var i = tid; i < " << shared_weight_count << "; i = i + " << kThreads << ") {\n"
         << "      let o = i % " << out_tile << ";\n"
         << "      let q = i / " << out_tile << ";\n"
         << "      let lane = q % 4;\n"
         << "      let qq = q / 4;\n"
         << "      let ch = qq % " << chunks << ";\n"
         << "      let tap = qq / " << chunks << ";\n"
         << "      let global_oc = oc_tile * " << out_tile << " + o;\n";
    if (has_oc_tail) {
      body << "      var wv = 0.0;\n"
           << "      if (global_oc < " << output_channels_ << ") {\n"
           << "        let w_offset = (u32(tap) * " << input_channels_
           << "u + (u32(c0 + ch) * 4u + u32(lane))) * " << output_channels_ << "u + u32(global_oc);\n"
           << "        wv = " << to_f32(w.GetByOffset("w_offset")) << ";\n"
           << "      }\n"
           << "      conv_weights[i] = wv;\n";
    } else {
      body << "      let w_offset = (u32(tap) * " << input_channels_
           << "u + (u32(c0 + ch) * 4u + u32(lane))) * " << output_channels_ << "u + u32(global_oc);\n"
           << "      conv_weights[i] = " << to_f32(w.GetByOffset("w_offset")) << ";\n";
    }
    body << "    }\n";
  }
  body << "    workgroupBarrier();\n";

  for (uint32_t tap = 0; tap < 9; ++tap) {
    const uint32_t ky = tap / 3;
    const uint32_t kx = tap % 3;
    body << "    {\n"
         << "      let ib = ((ly + " << ky << ") * " << kInTile << " + (lx + " << kx << ")) * " << chunks << ";\n";
    for (uint32_t ch = 0; ch < chunks; ++ch) {
      body << "      {\n"
           << "        let v = conv_tile[ib + " << ch << "];\n";
      if (vector_output) {
        for (uint32_t g = 0; g < out_vec_tile; ++g) {
          const uint32_t base = (tap * chunks + ch) * 4 * out_vec_tile + g;
          body << "        acc" << g << " = acc" << g << " + v.x * conv_weights[" << base << "]"
               << " + v.y * conv_weights[" << base + out_vec_tile << "]"
               << " + v.z * conv_weights[" << base + 2 * out_vec_tile << "]"
               << " + v.w * conv_weights[" << base + 3 * out_vec_tile << "];\n";
        }
      } else {
        for (uint32_t o = 0; o < out_tile; ++o) {
          const uint32_t base = (tap * chunks + ch) * 4 * out_tile + o;
          body << "        acc" << o << " = acc" << o << " + v.x * conv_weights[" << base << "]"
               << " + v.y * conv_weights[" << base + out_tile << "]"
               << " + v.z * conv_weights[" << base + 2 * out_tile << "]"
               << " + v.w * conv_weights[" << base + 3 * out_tile << "];\n";
        }
      }
      body << "      }\n";
    }
    body << "    }\n";
  }
  body << "    workgroupBarrier();\n"
       << "  }\n"
       << "  let oy = gy * " << kTile << " + ly;\n"
       << "  let ox = gx * " << kTile << " + lx;\n"
       << "  if (oy < i32(uniforms.output_height) && ox < i32(uniforms.output_width)) {\n";

  if (vector_output) {
    body << "    let out_base = ((u32(batch) * uniforms.output_height + u32(oy)) * uniforms.output_width + u32(ox)) * "
         << cout_vec << "u + u32(oc_tile) * " << out_vec_tile << "u;\n";
    for (uint32_t g = 0; g < out_vec_tile; ++g) {
      const std::string indent = has_oc_tail ? "      " : "    ";
      if (has_oc_tail) {
        body << "    if (oc_tile * " << out_vec_tile << " + " << g << " < " << cout_vec << ") {\n";
      }
      body << indent << "var v" << g << " = acc" << g << ";\n";
      if (has_bias_) {
        const std::string bias_offset = "u32(oc_tile) * " + std::to_string(out_vec_tile) + "u + " +
                                        std::to_string(g) + "u";
        body << indent << "v" << g << " = v" << g << " + " << to_f32_vec4(bias->GetByOffset(bias_offset)) << ";\n";
      }
      if (relu_) {
        body << indent << "v" << g << " = max(v" << g << ", vec4<f32>(0.0));\n";
      }
      const std::string value = is_float16_ ? "vec4<f16>(v" + std::to_string(g) + ")" : "v" + std::to_string(g);
      body << indent << result.SetByOffset("out_base + " + std::to_string(g) + "u", value) << "\n";
      if (has_oc_tail) {
        body << "    }\n";
      }
    }
  } else {
    body << "    let out_base = ((u32(batch) * uniforms.output_height + u32(oy)) * uniforms.output_width + u32(ox)) * "
         << output_channels_ << "u + u32(oc_tile) * " << out_tile << "u;\n";
    for (uint32_t o = 0; o < out_tile; ++o) {
      const std::string indent = has_oc_tail ? "      " : "    ";
      if (has_oc_tail) {
        body << "    if (oc_tile * " << out_tile << " + " << o << " < " << output_channels_ << ") {\n";
      }
      body << indent << "var v" << o << " = acc" << o << ";\n";
      if (has_bias_) {
        const std::string bias_offset = "u32(oc_tile) * " + std::to_string(out_tile) + "u + " +
                                        std::to_string(o) + "u";
        body << indent << "v" << o << " = v" << o << " + " << to_f32(bias->GetByOffset(bias_offset)) << ";\n";
      }
      if (relu_) {
        body << indent << "v" << o << " = max(v" << o << ", 0.0);\n";
      }
      const std::string value = is_float16_ ? "f16(v" + std::to_string(o) + ")" : "v" + std::to_string(o);
      body << indent << result.SetByOffset("out_base + " + std::to_string(o) + "u", value) << "\n";
      if (has_oc_tail) {
        body << "    }\n";
      }
    }
  }
  body << "  }\n";
  shader.MainFunctionBody() << body.str();

  return Status::OK();
}

}  // namespace webgpu
}  // namespace onnxruntime
