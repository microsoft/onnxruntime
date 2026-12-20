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
constexpr uint32_t kPixelBlockHeight = 4;
constexpr uint32_t kAccumulatorsPerThread = kPixelBlockWidth * kPixelBlockHeight;
constexpr uint32_t kPixelThreads = (kTileWidth * kTileHeight) / kAccumulatorsPerThread;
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
  // sx: one vec4 per patch pixel. sw: 9 taps * 4 input channels * output vec4s.
  config.workgroup_storage_bytes =
      (patch_width * patch_height + 9 * kChunkVectorChannels * output_vectors_tile) * 16;
  return true;
}

bool CanApplyConv2dSpatialTiled(bool is_channels_last, int64_t group,
                                ActivationKind activation_kind, bool is_float32,
                                uint32_t kernel_height, uint32_t kernel_width,
                                const std::vector<uint32_t>& strides,
                                const std::vector<uint32_t>& dilations,
                                uint32_t input_channels, uint32_t output_channels,
                                int64_t output_height, int64_t output_width) {
  if (!is_channels_last || group != 1 || !is_float32 ||
      (activation_kind != ActivationKind::None && activation_kind != ActivationKind::Relu) ||
      kernel_height != 3 || kernel_width != 3 ||
      strides.size() != 2 || strides[0] != strides[1] ||
      (strides[0] != 1 && strides[0] != 2) ||
      dilations.size() != 2 || dilations[0] != 1 || dilations[1] != 1 ||
      input_channels < 4 || input_channels % 4 != 0) {
    return false;
  }
  // Tuning threshold from regression runs: stride-2 spatial tiles only pay off once both output
  // dimensions reach 64; smaller outputs previously favored Conv2dMM.
  if (strides[0] == 2 && (output_height < 64 || output_width < 64)) {
    return false;
  }
  Conv2dSpatialTiledConfig config;
  return GetConv2dSpatialTiledConfig(output_channels, strides[0], config);
}

bool Conv2dSpatialTiledFitsGeometry(int64_t batch, int64_t input_height, int64_t input_width,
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
  if (!product_fits_int32({batch, input_height, input_width, input_channels / 4}) ||
      !product_fits_int32({batch, output_height, output_width, output_channels / 4})) {
    return false;
  }
  const uint32_t output_channels_tile = output_channels % 64 == 0 ? 64 : 32;
  const uint64_t dispatch_x = (static_cast<uint64_t>(output_width) + kTileWidth - 1) / kTileWidth;
  const uint64_t dispatch_y = (static_cast<uint64_t>(output_height) + kTileHeight - 1) / kTileHeight;
  const uint64_t dispatch_z = static_cast<uint64_t>(batch) * (output_channels / output_channels_tile);
  const uint64_t max_u32 = std::numeric_limits<uint32_t>::max();
  if (dispatch_x > max_u32 || dispatch_y > max_u32 || dispatch_z > max_u32 ||
      dispatch_x > max_u32 / dispatch_y || dispatch_x * dispatch_y > max_u32 / dispatch_z) {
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
  Conv2dSpatialTiledConfig config;
  if (!GetConv2dSpatialTiledConfig(output_channels_, stride_, config)) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                           "Conv2dSpatialTiled does not support output channels ", output_channels_);
  }

  const auto& x = shader.AddInput("x", ShaderUsage::UseValueTypeAlias);
  const auto& w = shader.AddInput("w", ShaderUsage::UseValueTypeAlias);
  const ShaderVariableHelper* bias = nullptr;
  if (has_bias_) {
    bias = &shader.AddInput("bias", ShaderUsage::UseValueTypeAlias);
  }
  const auto& result = shader.AddOutput("result", ShaderUsage::UseValueTypeAlias);

  const uint32_t chunk_channels = kChunkVectorChannels;
  const uint32_t cin_vec = input_channels_ / kChunkVectorChannels;
  const uint32_t cout_vec = output_channels_ / 4;
  const uint32_t output_channels_tile = config.output_channels_tile;
  const uint32_t output_vectors_tile = config.output_vectors_tile;
  const uint32_t tile_width = kConv2dSpatialTiledTileWidth;
  const uint32_t tile_height = kConv2dSpatialTiledTileHeight;
  const uint32_t stride = config.stride;
  const uint32_t patch_width = config.patch_width;
  const uint32_t patch_height = config.patch_height;
  const uint32_t patch_pixels = patch_width * patch_height;
  const uint32_t oc_tiles = output_channels_ / output_channels_tile;
  const uint32_t thread_count = config.thread_count;
  const uint32_t shared_weights = 9 * chunk_channels * output_vectors_tile;
  const bool relu = activation_.activation_kind_ == ActivationKind::Relu;

  shader.AdditionalImplementation()
      << "var<workgroup> sx: array<vec4<f32>, " << patch_pixels << ">;\n"
      << "var<workgroup> sw: array<vec4<f32>, " << shared_weights << ">;\n";

  std::stringstream body;
  body << "  let logical_x = workgroup_idx % uniforms.logical_dispatch_x;\n"
       << "  let logical_yz = workgroup_idx / uniforms.logical_dispatch_x;\n"
       << "  let logical_y = logical_yz % uniforms.logical_dispatch_y;\n"
       << "  let logical_z = logical_yz / uniforms.logical_dispatch_y;\n"
       << "  if (logical_z >= uniforms.logical_dispatch_z) { return; }\n"
       << "  let tile_x = i32(logical_x);\n"
       << "  let tile_y = i32(logical_y);\n"
       << "  let oc_wg = i32(logical_z % " << oc_tiles << "u);\n"
       << "  let batch = i32(logical_z / " << oc_tiles << "u);\n"
       << "  let in_h = i32(uniforms.in_h);\n"
       << "  let in_w = i32(uniforms.in_w);\n"
       << "  let out_h = i32(uniforms.out_h);\n"
       << "  let out_w = i32(uniforms.out_w);\n"
       << "  let pad_h = i32(uniforms.pads[0]);\n"
       << "  let pad_w = i32(uniforms.pads[1]);\n"
       << "  let pg = i32(local_id.x);\n"
       << "  let oc_in_tile = i32(local_id.y);\n"
       << "  let pgx = pg % " << tile_width / kPixelBlockWidth << ";\n"
       << "  let pgy = pg / " << tile_width / kPixelBlockWidth << ";\n"
       << "  let lx0 = pgx * " << kPixelBlockWidth << ";\n"
       << "  let ly0 = pgy * " << kPixelBlockHeight << ";\n"
       << "  let tid = i32(local_idx);\n";
  for (uint32_t j = 0; j < kAccumulatorsPerThread; ++j) {
    body << "  var acc" << j << " = vec4<f32>(0.0);\n";
  }
  body << "  for (var c = 0; c < " << cin_vec << "; c = c + 1) {\n"
       << "    for (var i = tid; i < " << patch_pixels << "; i = i + " << thread_count << ") {\n"
       << "      let py = i / " << patch_width << ";\n"
       << "      let px = i - py * " << patch_width << ";\n"
       << "      let iy = tile_y * " << tile_height * stride << " + py - pad_h;\n"
       << "      let ix = tile_x * " << tile_width * stride << " + px - pad_w;\n"
       << "      var v = vec4<f32>(0.0);\n"
       << "      if (iy >= 0 && iy < in_h && ix >= 0 && ix < in_w) {\n"
       << "        let x_offset = ((u32(batch) * uniforms.in_h + u32(iy)) * uniforms.in_w + u32(ix)) * " << cin_vec << "u + u32(c);\n"
       << "        v = " << x.GetByOffset("x_offset") << ";\n"
       << "      }\n"
       << "      sx[i] = v;\n"
       << "    }\n"
       << "    for (var i = tid; i < " << shared_weights << "; i = i + " << thread_count << ") {\n"
       << "      let oc = i % " << output_vectors_tile << ";\n"
       << "      let q = i / " << output_vectors_tile << ";\n"
       << "      let k = q % " << chunk_channels << ";\n"
       << "      let tap = q / " << chunk_channels << ";\n"
       << "      let w_offset = ((u32(tap) * " << input_channels_ << "u + u32(c) * " << chunk_channels << "u + u32(k)) * "
       << cout_vec << "u + u32(oc_wg) * " << output_vectors_tile << "u + u32(oc));\n"
       << "      sw[i] = " << w.GetByOffset("w_offset") << ";\n"
       << "    }\n"
       << "    workgroupBarrier();\n";
  for (uint32_t tap = 0; tap < 9; ++tap) {
    const uint32_t ky = tap / 3;
    const uint32_t kx = tap % 3;
    body << "    {\n"
         << "      let wb = " << tap * chunk_channels * output_vectors_tile << " + oc_in_tile;\n"
         << "      let w0 = sw[wb];\n"
         << "      let w1 = sw[wb + " << output_vectors_tile << "];\n"
         << "      let w2 = sw[wb + " << 2 * output_vectors_tile << "];\n"
         << "      let w3 = sw[wb + " << 3 * output_vectors_tile << "];\n";
    for (uint32_t j = 0; j < kAccumulatorsPerThread; ++j) {
      const uint32_t dx = j % kPixelBlockWidth;
      const uint32_t dy = j / kPixelBlockWidth;
      body << "      let iv" << j << " = sx[(ly0 * " << stride << " + " << dy * stride + ky << ") * "
           << patch_width << " + (lx0 * " << stride << " + " << dx * stride + kx << ")];\n";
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
  for (uint32_t j = 0; j < kAccumulatorsPerThread; ++j) {
    const uint32_t dx = j % kPixelBlockWidth;
    const uint32_t dy = j / kPixelBlockWidth;
    body << "  {\n"
         << "    let ox = tile_x * " << tile_width << " + lx0 + " << dx << ";\n"
         << "    let oy = tile_y * " << tile_height << " + ly0 + " << dy << ";\n"
         << "    if (ox < out_w && oy < out_h) {\n"
         << "      let out_offset = ((u32(batch) * uniforms.out_h + u32(oy)) * uniforms.out_w + u32(ox)) * "
         << cout_vec << "u + u32(oc_idx);\n"
         << "      var v = acc" << j << ";\n";
    if (has_bias_) {
      body << "      v = v + " << bias->GetByOffset("u32(oc_idx)") << ";\n";
    }
    if (relu) {
      body << "      v = max(v, vec4<f32>(0.0));\n";
    }
    body << "      " << result.SetByOffset("out_offset", "v") << "\n"
         << "    }\n"
         << "  }\n";
  }

  shader.MainFunctionBody() << body.str();
  return Status::OK();
}

}  // namespace webgpu
}  // namespace onnxruntime
