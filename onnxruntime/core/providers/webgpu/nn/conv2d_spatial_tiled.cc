// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "core/providers/webgpu/nn/conv2d_spatial_tiled.h"

#include <initializer_list>
#include <limits>
#include <sstream>

#include "core/common/status.h"

namespace onnxruntime {
namespace webgpu {

namespace {
constexpr uint32_t kTileWidth = kConv2dSpatialTiledTileWidth;
constexpr uint32_t kTileHeight = kConv2dSpatialTiledTileHeight;
constexpr uint32_t kKernel = 3;
constexpr uint32_t kChunkVectorChannels = 4;
constexpr uint32_t kPixelBlockWidth = 2;
constexpr uint32_t kPixelBlockHeight = 2;
constexpr uint32_t kAccumulatorsPerThread = kPixelBlockWidth * kPixelBlockHeight;
constexpr uint32_t kPixelThreads = (kTileWidth * kTileHeight) / kAccumulatorsPerThread;

bool ProductFitsUint32(std::initializer_list<int64_t> factors) {
  uint64_t product = 1;
  constexpr uint64_t kMaxU32 = std::numeric_limits<uint32_t>::max();
  for (const int64_t factor : factors) {
    if (factor <= 0 || static_cast<uint64_t>(factor) > kMaxU32 / product) {
      return false;
    }
    product *= static_cast<uint64_t>(factor);
  }
  return true;
}
}  // namespace

bool GetConv2dSpatialTiledConfig(uint32_t output_channels, uint32_t stride,
                                 Conv2dSpatialTiledConfig& config) {
  if (output_channels < 32 || output_channels % 32 != 0 || (stride != 1 && stride != 2)) {
    return false;
  }
  const uint32_t output_channels_tile = output_channels % 64 == 0 ? 64 : 32;
  const uint32_t output_vectors_tile = output_channels_tile / 4;
  const uint32_t patch_width = (kTileWidth - 1) * stride + kKernel;
  const uint32_t patch_height = (kTileHeight - 1) * stride + kKernel;

  config.output_channels_tile = output_channels_tile;
  config.output_vectors_tile = output_vectors_tile;
  config.stride = stride;
  config.patch_width = patch_width;
  config.patch_height = patch_height;
  config.pixel_threads = kPixelThreads;
  config.thread_count = kPixelThreads * output_vectors_tile;
  // sx: one vec4<f32> per patch pixel. sw: 9 taps * 4 input channels * output vec4s.
  config.workgroup_storage_bytes =
      (patch_width * patch_height + 9 * kChunkVectorChannels * output_vectors_tile) * 16;
  return true;
}

bool CanApplyConv2dSpatialTiled(bool is_channels_last, int64_t group, MLDataType data_type,
                                int64_t kernel_height, int64_t kernel_width,
                                const std::vector<uint32_t>& strides,
                                const std::vector<uint32_t>& dilations,
                                int64_t input_channels, int64_t output_channels,
                                int64_t output_height, int64_t output_width) {
  const bool supported_type = data_type == DataTypeImpl::GetType<float>() ||
                              data_type == DataTypeImpl::GetType<MLFloat16>();
  constexpr int64_t kMaxU32 = std::numeric_limits<uint32_t>::max();
  if (!is_channels_last || group != 1 || !supported_type ||
      kernel_height != 3 || kernel_width != 3 ||
      strides.size() != 2 || strides[0] != strides[1] ||
      (strides[0] != 1 && strides[0] != 2) ||
      dilations.size() != 2 || dilations[0] != 1 || dilations[1] != 1 ||
      input_channels < 4 || input_channels > kMaxU32 || input_channels % 4 != 0 ||
      output_channels < 32 || output_channels > kMaxU32 || output_channels % 32 != 0) {
    return false;
  }
  // Tuning threshold from regression runs: stride-2 spatial tiles only pay off once both output
  // dimensions reach 64; smaller outputs previously favored Conv2dMM.
  if (strides[0] == 2 && (output_height < 64 || output_width < 64)) {
    return false;
  }
  Conv2dSpatialTiledConfig config;
  return GetConv2dSpatialTiledConfig(static_cast<uint32_t>(output_channels), strides[0], config);
}

bool Conv2dSpatialTiledFitsGeometry(int64_t batch, int64_t input_height, int64_t input_width,
                                    uint32_t input_channels, int64_t output_height, int64_t output_width,
                                    uint32_t output_channels, uint32_t stride, uint32_t pad_h, uint32_t pad_w) {
  constexpr int64_t kMaxInt32 = std::numeric_limits<int32_t>::max();
  constexpr uint64_t kMaxU32 = std::numeric_limits<uint32_t>::max();
  if (batch <= 0 || input_height <= 0 || input_width <= 0 || output_height <= 0 || output_width <= 0 ||
      batch > kMaxInt32 || input_height > kMaxInt32 || input_width > kMaxInt32 ||
      output_height > kMaxInt32 || output_width > kMaxInt32 ||
      pad_h > static_cast<uint32_t>(kMaxInt32) || pad_w > static_cast<uint32_t>(kMaxInt32) ||
      (stride != 1 && stride != 2) ||
      input_channels < 4 || input_channels % 4 != 0 ||
      output_channels < 32 || output_channels % 32 != 0) {
    return false;
  }
  if (!ProductFitsUint32({batch, input_height, input_width, input_channels / 4}) ||
      !ProductFitsUint32({batch, output_height, output_width, output_channels / 4}) ||
      !ProductFitsUint32({9, input_channels, output_channels / 4})) {
    return false;
  }
  const uint32_t output_channels_tile = output_channels % 64 == 0 ? 64 : 32;
  const uint64_t dispatch_x = (static_cast<uint64_t>(output_width) + kTileWidth - 1) / kTileWidth;
  const uint64_t dispatch_y = (static_cast<uint64_t>(output_height) + kTileHeight - 1) / kTileHeight;
  const uint64_t dispatch_z = static_cast<uint64_t>(batch) * (output_channels / output_channels_tile);
  if (dispatch_x > kMaxU32 || dispatch_y > kMaxU32 || dispatch_z > kMaxU32 ||
      dispatch_x > kMaxU32 / dispatch_y || dispatch_x * dispatch_y > kMaxU32 / dispatch_z) {
    return false;
  }
  // The shader computes tile coordinates in signed i32, including the halo offset and pad.
  const int64_t patch_width = (kTileWidth - 1) * static_cast<int64_t>(stride) + kKernel;
  const int64_t patch_height = (kTileHeight - 1) * static_cast<int64_t>(stride) + kKernel;
  const int64_t max_tile_x = (output_width - 1) / kTileWidth;
  const int64_t max_tile_y = (output_height - 1) / kTileHeight;
  if (max_tile_x * kTileWidth * stride + patch_width + pad_w > kMaxInt32 ||
      max_tile_y * kTileHeight * stride + patch_height + pad_h > kMaxInt32) {
    return false;
  }
  return true;
}

bool Conv2dSpatialTiledFitsDeviceLimits(const Conv2dSpatialTiledConfig& config,
                                        uint32_t max_workgroup_size_x,
                                        uint32_t max_workgroup_size_y,
                                        uint32_t max_invocations_per_workgroup,
                                        uint32_t max_workgroup_storage_size) {
  return max_workgroup_size_x >= config.pixel_threads &&
         max_workgroup_size_y >= config.output_vectors_tile &&
         max_invocations_per_workgroup >= config.thread_count &&
         max_workgroup_storage_size >= config.workgroup_storage_bytes;
}

Status Conv2dSpatialTiledProgram::GenerateShaderCode(ShaderHelper& shader) const {
  const uint32_t output_vectors_tile = WorkgroupSizeY();
  if ((stride_ != 1 && stride_ != 2) || WorkgroupSizeX() != kPixelThreads ||
      (output_vectors_tile != 8 && output_vectors_tile != 16)) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                           "Conv2dSpatialTiled does not support stride ", stride_,
                           " with workgroup size ", WorkgroupSizeX(), "x", output_vectors_tile, ".");
  }

  const auto& x = shader.AddInput("x", ShaderUsage::UseValueTypeAlias);
  const auto& w = shader.AddInput("w", ShaderUsage::UseValueTypeAlias);
  const ShaderVariableHelper* bias = nullptr;
  if (has_bias_) {
    bias = &shader.AddInput("bias", ShaderUsage::UseValueTypeAlias);
  }
  const auto& result = shader.AddOutput("result", ShaderUsage::UseValueTypeAlias);

  const uint32_t patch_width = (kTileWidth - 1) * stride_ + kKernel;
  const uint32_t patch_height = (kTileHeight - 1) * stride_ + kKernel;
  const uint32_t patch_pixels = patch_width * patch_height;
  const uint32_t shared_weights = 9 * kChunkVectorChannels * output_vectors_tile;
  const uint32_t thread_count = kPixelThreads * output_vectors_tile;
  const std::string apply_activation = GetActivationSnippet(activation_, "vec4<f32>", "f32");

  std::stringstream declarations;
  declarations << "var<workgroup> sx: array<vec4<f32>, " << patch_pixels << ">;\n"
               << "var<workgroup> sw: array<vec4<f32>, " << shared_weights << ">;\n"
               << GetActivationDeclaration(activation_, "vec4<f32>", "f32");
  shader.AdditionalImplementation() << declarations.str();

  std::stringstream body;
  body << "  let logical_x = workgroup_idx % uniforms.logical_dispatch_x;\n"
       << "  let logical_yz = workgroup_idx / uniforms.logical_dispatch_x;\n"
       << "  let logical_y = logical_yz % uniforms.logical_dispatch_y;\n"
       << "  let logical_z = logical_yz / uniforms.logical_dispatch_y;\n"
       << "  if (logical_z >= uniforms.logical_dispatch_z) { return; }\n"
       << "  let tile_x = i32(logical_x);\n"
       << "  let tile_y = i32(logical_y);\n"
       << "  let cin_vec = uniforms.cin_vec;\n"
       << "  let cout_vec = uniforms.cout_vec;\n"
       << "  let oc_tiles = uniforms.oc_tiles;\n"
       << "  let oc_wg = i32(logical_z % oc_tiles);\n"
       << "  let batch = i32(logical_z / oc_tiles);\n"
       << "  let in_h = i32(uniforms.in_h);\n"
       << "  let in_w = i32(uniforms.in_w);\n"
       << "  let out_h = i32(uniforms.out_h);\n"
       << "  let out_w = i32(uniforms.out_w);\n"
       << "  let pad_h = i32(uniforms.pads.x);\n"
       << "  let pad_w = i32(uniforms.pads.y);\n"
       << "  let pg = i32(local_id.x);\n"
       << "  let oc_in_tile = i32(local_id.y);\n"
       << "  let pgx = pg % " << kTileWidth / kPixelBlockWidth << ";\n"
       << "  let pgy = pg / " << kTileWidth / kPixelBlockWidth << ";\n"
       << "  let lx0 = pgx * " << kPixelBlockWidth << ";\n"
       << "  let ly0 = pgy * " << kPixelBlockHeight << ";\n"
       << "  let tid = i32(local_idx);\n";
  for (uint32_t j = 0; j < kAccumulatorsPerThread; ++j) {
    body << "  var acc" << j << " = vec4<f32>(0.0);\n";
  }
  body << "  for (var c = 0u; c < cin_vec; c = c + 1u) {\n"
       << "    for (var i = tid; i < " << patch_pixels << "; i = i + " << thread_count << ") {\n"
       << "      let py = i / " << patch_width << ";\n"
       << "      let px = i - py * " << patch_width << ";\n"
       << "      let iy = tile_y * " << kTileHeight * stride_ << " + py - pad_h;\n"
       << "      let ix = tile_x * " << kTileWidth * stride_ << " + px - pad_w;\n"
       << "      var v = vec4<f32>(0.0);\n"
       << "      if (iy >= 0 && iy < in_h && ix >= 0 && ix < in_w) {\n"
       << "        let x_offset = ((u32(batch) * uniforms.in_h + u32(iy)) * uniforms.in_w + u32(ix)) * cin_vec + c;\n"
       << "        v = vec4<f32>(" << x.GetByOffset("x_offset") << ");\n"
       << "      }\n"
       << "      sx[i] = v;\n"
       << "    }\n"
       << "    for (var i = tid; i < " << shared_weights << "; i = i + " << thread_count << ") {\n"
       << "      let oc = u32(i) % " << output_vectors_tile << "u;\n"
       << "      let q = u32(i) / " << output_vectors_tile << "u;\n"
       << "      let k = q % " << kChunkVectorChannels << "u;\n"
       << "      let tap = q / " << kChunkVectorChannels << "u;\n"
       << "      let w_offset = ((tap * (cin_vec * " << kChunkVectorChannels << "u) + (c * "
       << kChunkVectorChannels << "u + k)) * cout_vec + u32(oc_wg) * " << output_vectors_tile
       << "u + oc);\n"
       << "      sw[i] = vec4<f32>(" << w.GetByOffset("w_offset") << ");\n"
       << "    }\n"
       << "    workgroupBarrier();\n";
  for (uint32_t tap = 0; tap < 9; ++tap) {
    const uint32_t ky = tap / 3;
    const uint32_t kx = tap % 3;
    body << "    {\n"
         << "      let wb = " << tap * kChunkVectorChannels * output_vectors_tile << "u + u32(oc_in_tile);\n"
         << "      let w0 = sw[wb];\n"
         << "      let w1 = sw[wb + " << output_vectors_tile << "u];\n"
         << "      let w2 = sw[wb + " << 2 * output_vectors_tile << "u];\n"
         << "      let w3 = sw[wb + " << 3 * output_vectors_tile << "u];\n";
    for (uint32_t j = 0; j < kAccumulatorsPerThread; ++j) {
      const uint32_t dx = j % kPixelBlockWidth;
      const uint32_t dy = j / kPixelBlockWidth;
      body << "      let iv" << j << " = sx[(ly0 * " << stride_ << " + " << dy * stride_ + ky << ") * "
           << patch_width << " + (lx0 * " << stride_ << " + " << dx * stride_ + kx << ")];\n";
    }
    for (uint32_t j = 0; j < kAccumulatorsPerThread; ++j) {
      body << "      acc" << j << " = acc" << j << " + iv" << j << ".x * w0 + iv" << j
           << ".y * w1 + iv" << j << ".z * w2 + iv" << j << ".w * w3;\n";
    }
    body << "    }\n";
  }
  body << "    workgroupBarrier();\n"
       << "  }\n"
       << "  let oc_idx = oc_wg * " << output_vectors_tile << " + oc_in_tile;\n";
  if (has_bias_) {
    body << "  let bias_value = vec4<f32>(" << bias->GetByOffset("u32(oc_idx)") << ");\n";
  } else {
    body << "  let bias_value = vec4<f32>(0.0);\n";
  }
  for (uint32_t j = 0; j < kAccumulatorsPerThread; ++j) {
    const uint32_t dx = j % kPixelBlockWidth;
    const uint32_t dy = j / kPixelBlockWidth;
    body << "  {\n"
         << "    let ox = tile_x * " << kTileWidth << " + lx0 + " << dx << ";\n"
         << "    let oy = tile_y * " << kTileHeight << " + ly0 + " << dy << ";\n"
         << "    if (ox < out_w && oy < out_h) {\n"
         << "      let out_offset = ((u32(batch) * uniforms.out_h + u32(oy)) * uniforms.out_w + u32(ox)) * cout_vec + u32(oc_idx);\n"
         << "      var value = acc" << j << " + bias_value;\n";
    if (!apply_activation.empty()) {
      body << "      " << apply_activation << "\n";
    }
    body << "      " << result.SetByOffset("out_offset", "result_value_t(value)") << "\n"
         << "    }\n"
         << "  }\n";
  }

  shader.MainFunctionBody() << body.str();
  return Status::OK();
}

}  // namespace webgpu
}  // namespace onnxruntime
