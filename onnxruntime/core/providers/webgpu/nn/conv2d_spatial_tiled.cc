// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "core/providers/webgpu/nn/conv2d_spatial_tiled.h"

#include <algorithm>
#include <initializer_list>
#include <limits>
#include <sstream>

#include "core/common/status.h"
#include "core/providers/webgpu/compute_context.h"

namespace onnxruntime {
namespace webgpu {

namespace {
constexpr uint32_t kTileHeight = 8;
constexpr uint32_t kKernel = 3;
constexpr uint32_t kChunkVectorChannels = 4;
constexpr uint32_t kPixelBlockHeight = 2;

// Wider 16x8 spatial tiles when the workgroup has at most 8 output vectors (<=256
// threads): halving the tile count halves weight loads and barrier blocks.
uint32_t TileWidthFor(uint32_t output_vectors_tile) {
  return output_vectors_tile <= 8 ? 16u : 8u;
}

uint32_t OutputComponentsFor(uint32_t output_channels) {
  return output_channels % 32 == 0 ? 4u : 1u;
}

uint32_t OutputChannelsTileFor(uint32_t output_channels, bool narrow_output_tile) {
  if (output_channels % 32 == 0) {
    if (narrow_output_tile) {
      return 32u;
    }
    return output_channels % 64 == 0 ? 64u : 32u;
  }
  return std::min<uint32_t>(output_channels, 16u);
}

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

bool GetConfig(uint32_t output_channels, bool narrow_output_tile, bool allow_wide_tile,
               uint32_t pixel_block_width, Conv2dSpatialTiledConfig& config) {
  if (output_channels == 0 || (output_channels > 16 && output_channels % 32 != 0) ||
      (pixel_block_width != 2 && pixel_block_width != 4)) {
    return false;
  }
  const uint32_t output_components = OutputComponentsFor(output_channels);
  const uint32_t output_channels_tile = OutputChannelsTileFor(output_channels, narrow_output_tile);
  const uint32_t output_vectors_tile = output_components == 4 ? output_channels_tile / 4 : output_channels_tile;
  const uint32_t tile_width = allow_wide_tile ? TileWidthFor(output_vectors_tile) : 8u;
  const uint32_t accumulators_per_thread = pixel_block_width * kPixelBlockHeight;
  const uint32_t patch_width = (tile_width - 1) + kKernel;
  const uint32_t patch_height = (kTileHeight - 1) + kKernel;

  config.output_channels_tile = output_channels_tile;
  config.output_vectors_tile = output_vectors_tile;
  config.output_components = output_components;
  config.tile_width = tile_width;
  config.tile_height = kTileHeight;
  config.patch_width = patch_width;
  config.patch_height = patch_height;
  config.pixel_threads = (tile_width * kTileHeight) / accumulators_per_thread;
  config.thread_count = config.pixel_threads * output_vectors_tile;
  // sx: one vec4<f32> per patch pixel. sw: 9 taps * 4 input channels * output vectors/channels.
  const uint32_t shared_weights_bytes =
      9 * kChunkVectorChannels * output_vectors_tile * (output_components == 4 ? 16u : 4u);
  config.workgroup_storage_bytes = patch_width * patch_height * 16u + shared_weights_bytes;
  config.pixel_block_width = pixel_block_width;
  return true;
}

}  // namespace

uint32_t Conv2dSpatialTiledPixelBlockWidth(uint32_t subgroup_min_size, std::string_view architecture) {
  return ((subgroup_min_size > 0 && subgroup_min_size < 32) || architecture == "turing") ? 4u : 2u;
}

bool GetConv2dSpatialTiledConfig(uint32_t output_channels, Conv2dSpatialTiledConfig& config,
                                 bool narrow_output_tile, uint32_t pixel_block_width) {
  return GetConfig(output_channels, narrow_output_tile, /*allow_wide_tile=*/true, pixel_block_width, config);
}

bool CanApplyConv2dSpatialTiled(bool is_channels_last, int64_t group, MLDataType data_type,
                                int64_t kernel_height, int64_t kernel_width,
                                const std::vector<uint32_t>& strides,
                                const std::vector<uint32_t>& dilations,
                                int64_t input_channels, int64_t output_channels) {
  const bool supported_type = data_type == DataTypeImpl::GetType<float>() ||
                              data_type == DataTypeImpl::GetType<MLFloat16>();
  constexpr int64_t kMaxU32 = std::numeric_limits<uint32_t>::max();
  if (!is_channels_last || group != 1 || !supported_type ||
      kernel_height != 3 || kernel_width != 3 ||
      strides.size() != 2 || strides[0] != strides[1] || strides[0] != 1 ||
      dilations.size() != 2 || dilations[0] != 1 || dilations[1] != 1 ||
      input_channels < 4 || input_channels > kMaxU32 || input_channels % 4 != 0 ||
      output_channels < 1 || output_channels > kMaxU32) {
    return false;
  }
  // Stride-2 spatial tiles regress against Conv2dMM across NVIDIA/Intel; keep stride-2 on Conv2dMM.
  // The scalar output path is only a win for tiny output-channel counts; larger
  // non-multiple-of-32 counts stay on Conv2dMM's vec4 path.
  Conv2dSpatialTiledConfig config;
  return GetConv2dSpatialTiledConfig(static_cast<uint32_t>(output_channels), config);
}

bool Conv2dSpatialTiledFitsGeometry(int64_t batch, int64_t input_height, int64_t input_width,
                                    uint32_t input_channels, int64_t output_height, int64_t output_width,
                                    uint32_t output_channels, uint32_t pad_h, uint32_t pad_w,
                                    bool narrow_output_tile, bool allow_wide_tile) {
  constexpr int64_t kMaxInt32 = std::numeric_limits<int32_t>::max();
  constexpr uint64_t kMaxU32 = std::numeric_limits<uint32_t>::max();
  if (batch <= 0 || input_height <= 0 || input_width <= 0 || output_height <= 0 || output_width <= 0 ||
      batch > kMaxInt32 || input_height > kMaxInt32 || input_width > kMaxInt32 ||
      output_height > kMaxInt32 || output_width > kMaxInt32 ||
      pad_h > static_cast<uint32_t>(kMaxInt32) || pad_w > static_cast<uint32_t>(kMaxInt32) ||
      input_channels < 4 || input_channels % 4 != 0 || output_channels == 0) {
    return false;
  }
  const uint32_t output_components = OutputComponentsFor(output_channels);
  const uint32_t output_elements_per_pixel =
      output_components == 4 ? output_channels / 4 : output_channels;
  if (!ProductFitsUint32({batch, input_height, input_width, input_channels / 4}) ||
      !ProductFitsUint32({batch, output_height, output_width, output_elements_per_pixel}) ||
      !ProductFitsUint32({9, input_channels, output_elements_per_pixel})) {
    return false;
  }
  Conv2dSpatialTiledConfig config;
  // Pixel-block width changes the number of threads, but leaves the tile geometry unchanged.
  if (!GetConfig(output_channels, narrow_output_tile, allow_wide_tile, /*pixel_block_width=*/2, config)) {
    return false;
  }
  const uint32_t output_channels_tile = config.output_channels_tile;
  const uint32_t tile_width = config.tile_width;
  const uint32_t tile_height = config.tile_height;
  const uint64_t oc_tiles =
      (static_cast<uint64_t>(output_channels) + output_channels_tile - 1) / output_channels_tile;
  const uint64_t dispatch_x = (static_cast<uint64_t>(output_width) + tile_width - 1) / tile_width;
  const uint64_t dispatch_y = (static_cast<uint64_t>(output_height) + tile_height - 1) / tile_height;
  const uint64_t dispatch_z = static_cast<uint64_t>(batch) * oc_tiles;
  if (dispatch_x > kMaxU32 || dispatch_y > kMaxU32 || dispatch_z > kMaxU32 ||
      dispatch_x > kMaxU32 / dispatch_y || dispatch_x * dispatch_y > kMaxU32 / dispatch_z) {
    return false;
  }
  // The shader computes tile coordinates in signed i32, including the halo offset and pad.
  const int64_t patch_width = (tile_width - 1) + kKernel;
  const int64_t patch_height = (tile_height - 1) + kKernel;
  const int64_t max_tile_x = (output_width - 1) / tile_width;
  const int64_t max_tile_y = (output_height - 1) / tile_height;
  if (max_tile_x * tile_width + patch_width + pad_w > kMaxInt32 ||
      max_tile_y * tile_height + patch_height + pad_h > kMaxInt32) {
    return false;
  }
  return true;
}

// Low-parallelism dispatches cannot hide the global weight-load latency behind other
// workgroups, so prefetching the next input chunk's weights across compute pays off there.
bool Conv2dSpatialTiledPrefersWeightPrefetch(uint64_t workgroups) {
  constexpr uint64_t kMaxWorkgroupsForWeightPrefetch = 64;
  return workgroups > 0 && workgroups <= kMaxWorkgroupsForWeightPrefetch;
}

bool Conv2dSpatialTiledPrefersNarrowOutputTile(uint64_t base_workgroups, uint64_t narrow_workgroups) {
  return Conv2dSpatialTiledPrefersWeightPrefetch(base_workgroups) &&
         Conv2dSpatialTiledPrefersWeightPrefetch(narrow_workgroups) &&
         narrow_workgroups <= base_workgroups;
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

bool SelectConv2dSpatialTiledConfig(const ComputeContextBase& context, uint32_t output_channels,
                                    Conv2dSpatialTiledConfig& config, bool narrow_output_tile) {
  const auto& limits = context.DeviceLimits();
  const auto& adapter_info = context.AdapterInfo();
  const uint32_t subgroup_min_size =
      context.HasFeature(wgpu::FeatureName::Subgroups) ? adapter_info.subgroupMinSize : 0u;
  const uint32_t pixel_block_width = Conv2dSpatialTiledPixelBlockWidth(subgroup_min_size, adapter_info.architecture);
  const auto fits = [&] {
    return Conv2dSpatialTiledFitsDeviceLimits(config, limits.maxComputeWorkgroupSizeX,
                                              limits.maxComputeWorkgroupSizeY,
                                              limits.maxComputeInvocationsPerWorkgroup,
                                              limits.maxComputeWorkgroupStorageSize);
  };
  if (!GetConfig(output_channels, narrow_output_tile, /*allow_wide_tile=*/true, pixel_block_width, config)) {
    return false;
  }
  return fits() ||
         (config.tile_width == 16 &&
          GetConfig(output_channels, narrow_output_tile, /*allow_wide_tile=*/false, pixel_block_width, config) && fits());
}

Status Conv2dSpatialTiledProgram::GenerateShaderCode(ShaderHelper& shader) const {
  const uint32_t output_vectors_tile = WorkgroupSizeY();
  const uint32_t tile_height = kTileHeight;
  const bool vector_output = output_components_ == 4;
  if (pixel_block_width_ != 2 && pixel_block_width_ != 4) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                           "Conv2dSpatialTiled does not support pixel block width ", pixel_block_width_, ".");
  }
  const uint32_t pixel_block_width = pixel_block_width_;
  const uint32_t accumulators_per_thread = pixel_block_width_ * kPixelBlockHeight;
  const uint32_t tile_width = WorkgroupSizeX() * accumulators_per_thread / tile_height;
  const bool valid_components =
      (vector_output && (output_vectors_tile == 8 || output_vectors_tile == 16)) ||
      (output_components_ == 1 && output_vectors_tile >= 1 && output_vectors_tile <= 16);
  if (!valid_components || WorkgroupSizeX() != tile_width * tile_height / accumulators_per_thread ||
      (tile_width != 8 && (tile_width != 16 || output_vectors_tile > 8))) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                           "Conv2dSpatialTiled does not support output components ", output_components_,
                           " and workgroup size ", WorkgroupSizeX(), "x", output_vectors_tile, ".");
  }

  const auto& x = shader.AddInput("x", ShaderUsage::UseValueTypeAlias);
  const auto& w = shader.AddInput("w", ShaderUsage::UseValueTypeAlias);
  const ShaderVariableHelper* bias = nullptr;
  if (has_bias_) {
    bias = &shader.AddInput("bias", ShaderUsage::UseValueTypeAlias);
  }
  const ShaderVariableHelper* residual = nullptr;
  if (has_residual_) {
    ShaderUsage residual_usage = ShaderUsage::UseValueTypeAlias | ShaderUsage::UseElementTypeAlias;
    if (broadcast_residual_) {
      residual_usage |= ShaderUsage::UseUniform | ShaderUsage::UseShapeAndStride;
    }
    residual = &shader.AddInput("residual", residual_usage);
  }
  const auto& result = shader.AddOutput("result", ShaderUsage::UseValueTypeAlias);

  const uint32_t patch_width = (tile_width - 1) + kKernel;
  const uint32_t patch_height = (tile_height - 1) + kKernel;
  const uint32_t patch_pixels = patch_width * patch_height;
  const uint32_t shared_weights = 9 * kChunkVectorChannels * output_vectors_tile;
  const uint32_t thread_count = (tile_width * tile_height) / accumulators_per_thread * output_vectors_tile;
  const std::string value_type = vector_output ? "vec4<f32>" : "f32";
  const std::string apply_activation = GetActivationSnippet(activation_, value_type, "f32");
  const auto to_value_type = [&](const std::string& expression) {
    return value_type + "(" + expression + ")";
  };

  std::stringstream declarations;
  declarations << "var<workgroup> sx: array<vec4<f32>, " << patch_pixels << ">;\n"
               << "var<workgroup> sw: array<" << value_type << ", " << shared_weights << ">;\n"
               << GetActivationDeclaration(activation_, value_type, "f32");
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
       // Interleave output-channel vectors inside a warp so weight and input reads
       // broadcast across output vectors and output stores coalesce across channels.
       << "  let oc_in_tile = i32(local_idx % " << output_vectors_tile << "u);\n"
       << "  let pg = i32(local_idx / " << output_vectors_tile << "u);\n"
       << "  let pgx = pg % " << tile_width / pixel_block_width << ";\n"
       << "  let pgy = pg / " << tile_width / pixel_block_width << ";\n"
       << "  let lx0 = pgx * " << pixel_block_width << ";\n"
       << "  let ly0 = pgy * " << kPixelBlockHeight << ";\n"
       << "  let tid = i32(local_idx);\n";
  for (uint32_t j = 0; j < accumulators_per_thread; ++j) {
    body << "  var acc" << j << " = " << value_type << "(0.0);\n";
  }
  const uint32_t input_slots = (patch_pixels + thread_count - 1) / thread_count;
  const uint32_t weight_slots = (shared_weights + thread_count - 1) / thread_count;
  for (uint32_t s = 0; s < input_slots; ++s) {
    body << "  var is" << s << " = vec4<f32>(0.0);\n";
  }
  const auto emit_load_input_slots = [&](const std::string& c_expr) {
    for (uint32_t s = 0; s < input_slots; ++s) {
      body << "  {\n"
           << "    let i = tid + " << s * thread_count << ";\n"
           << "    var v = vec4<f32>(0.0);\n"
           << "    if (i < " << patch_pixels << " && " << c_expr << " < cin_vec) {\n"
           << "      let py = i / " << patch_width << ";\n"
           << "      let px = i - py * " << patch_width << ";\n"
           << "      let iy = tile_y * " << tile_height << " + py - pad_h;\n"
           << "      let ix = tile_x * " << tile_width << " + px - pad_w;\n"
           << "      if (iy >= 0 && iy < in_h && ix >= 0 && ix < in_w) {\n"
           << "        let x_offset = ((u32(batch) * uniforms.in_h + u32(iy)) * uniforms.in_w + u32(ix)) * cin_vec + "
           << c_expr << ";\n"
           << "        v = vec4<f32>(" << x.GetByOffset("x_offset") << ");\n"
           << "      }\n"
           << "    }\n"
           << "    is" << s << " = v;\n"
           << "  }\n";
    }
  };
  // The input patch is always prefetched into registers across compute. Weight prefetch
  // is selected only for low-parallelism dispatches where global load latency cannot be
  // hidden by other workgroups; higher-parallelism shapes keep weights between barriers
  // to avoid the register pressure that regresses otherwise.
  const auto emit_store_input_slots = [&]() {
    for (uint32_t s = 0; s < input_slots; ++s) {
      body << "  {\n"
           << "    let i = tid + " << s * thread_count << ";\n"
           << "    if (i < " << patch_pixels << ") { sx[i] = is" << s << "; }\n"
           << "  }\n";
    }
  };
  const auto emit_load_weight_slots = [&](const std::string& c_expr) {
    for (uint32_t s = 0; s < weight_slots; ++s) {
      body << "  {\n"
           << "    let i = tid + " << s * thread_count << ";\n"
           << "    var wv = " << value_type << "(0.0);\n"
           << "    if (i < " << shared_weights << " && " << c_expr << " < cin_vec) {\n"
           << "      let oc = u32(i) % " << output_vectors_tile << "u;\n"
           << "      let q = u32(i) / " << output_vectors_tile << "u;\n"
           << "      let k = q % " << kChunkVectorChannels << "u;\n"
           << "      let tap = q / " << kChunkVectorChannels << "u;\n"
           << "      let global_oc = u32(oc_wg) * " << output_vectors_tile << "u + oc;\n"
           << "      if (global_oc < cout_vec) {\n"
           << "        let w_offset = ((tap * (cin_vec * " << kChunkVectorChannels << "u) + ((" << c_expr << ") * "
           << kChunkVectorChannels << "u + k)) * cout_vec + global_oc);\n"
           << "        wv = " << to_value_type(w.GetByOffset("w_offset")) << ";\n"
           << "      }\n"
           << "    }\n"
           << "    if (i < " << shared_weights << ") { sw[i] = wv; }\n"
           << "  }\n";
    }
  };
  const auto emit_prefetch_weight_slots = [&](const std::string& c_expr) {
    for (uint32_t s = 0; s < weight_slots; ++s) {
      body << "  {\n"
           << "    let i = tid + " << s * thread_count << ";\n"
           << "    if (i < " << shared_weights << ") {\n"
           << "      let oc = u32(i) % " << output_vectors_tile << "u;\n"
           << "      let q = u32(i) / " << output_vectors_tile << "u;\n"
           << "      let k = q % " << kChunkVectorChannels << "u;\n"
           << "      let tap = q / " << kChunkVectorChannels << "u;\n"
           << "      let global_oc = u32(oc_wg) * " << output_vectors_tile << "u + oc;\n"
           << "      if (global_oc < cout_vec) {\n"
           << "        let w_offset = ((tap * (cin_vec * " << kChunkVectorChannels << "u) + ((" << c_expr << ") * "
           << kChunkVectorChannels << "u + k)) * cout_vec + global_oc);\n"
           << "        nw" << s << " = " << to_value_type(w.GetByOffset("w_offset")) << ";\n"
           << "      }\n"
           << "    }\n"
           << "  }\n";
    }
  };
  const auto emit_store_weight_slots = [&]() {
    for (uint32_t s = 0; s < weight_slots; ++s) {
      body << "  {\n"
           << "    let i = tid + " << s * thread_count << ";\n"
           << "    if (i < " << shared_weights << ") { sw[i] = nw" << s << "; }\n"
           << "  }\n";
    }
  };
  emit_load_input_slots("0u");
  emit_store_input_slots();
  emit_load_weight_slots("0u");
  body << "  workgroupBarrier();\n"
       << "  for (var c = 0u; c < cin_vec; c = c + 1u) {\n";
  if (prefetch_weights_) {
    for (uint32_t s = 0; s < weight_slots; ++s) {
      body << "    var nw" << s << " = " << value_type << "(0.0);\n";
    }
  }
  body << "    if (c + 1u < cin_vec) {\n";
  emit_load_input_slots("c + 1u");
  if (prefetch_weights_) {
    emit_prefetch_weight_slots("c + 1u");
  }
  body << "    }\n";
  {
    // Slide two input rows through registers: the 9 taps of a pixel block read
    // each distinct sx value once instead of 9x redundant shared loads, while
    // weight loads stay broadcast across the pixel threads.
    const uint32_t input_cols = pixel_block_width + kKernel - 1;
    for (uint32_t c = 0; c < input_cols; ++c) {
      body << "    var rA" << c << " = sx[ly0 * " << patch_width << " + (lx0 + " << c << ")];\n";
    }
    for (uint32_t c = 0; c < input_cols; ++c) {
      body << "    var rB" << c << " = sx[(ly0 + 1) * " << patch_width << " + (lx0 + " << c << ")];\n";
    }
    for (uint32_t ky = 0; ky < 3; ++ky) {
      if (ky > 0) {
        for (uint32_t c = 0; c < input_cols; ++c) {
          body << "    rA" << c << " = rB" << c << ";\n";
        }
        for (uint32_t c = 0; c < input_cols; ++c) {
          body << "    rB" << c << " = sx[(ly0 + " << (ky + 1) << ") * " << patch_width << " + (lx0 + " << c
               << ")];\n";
        }
      }
      for (uint32_t kx = 0; kx < 3; ++kx) {
        const uint32_t tap = ky * 3 + kx;
        body << "    {\n"
             << "      let wb = " << tap * kChunkVectorChannels * output_vectors_tile << "u + u32(oc_in_tile);\n"
             << "      let w0 = sw[wb];\n"
             << "      let w1 = sw[wb + " << output_vectors_tile << "u];\n"
             << "      let w2 = sw[wb + " << 2 * output_vectors_tile << "u];\n"
             << "      let w3 = sw[wb + " << 3 * output_vectors_tile << "u];\n";
        for (uint32_t dy = 0; dy < kPixelBlockHeight; ++dy) {
          const char* row = dy == 0 ? "rA" : "rB";
          for (uint32_t dx = 0; dx < pixel_block_width; ++dx) {
            const uint32_t j = dy * pixel_block_width + dx;
            const uint32_t col = kx + dx;
            body << "      acc" << j << " = acc" << j << " + " << row << col << ".x * w0 + " << row << col
                 << ".y * w1 + " << row << col << ".z * w2 + " << row << col << ".w * w3;\n";
          }
        }
        body << "    }\n";
      }
    }
  }
  body << "    if (c + 1u < cin_vec) {\n"
       << "      workgroupBarrier();\n";
  emit_store_input_slots();
  if (prefetch_weights_) {
    emit_store_weight_slots();
  } else {
    emit_load_weight_slots("c + 1u");
  }
  body << "      workgroupBarrier();\n"
       << "    }\n"
       << "  }\n"
       << "  let oc_idx = oc_wg * " << output_vectors_tile << " + oc_in_tile;\n";
  body << "  var bias_value = " << value_type << "(0.0);\n";
  if (has_bias_) {
    body << "  if (u32(oc_idx) < cout_vec) {\n"
         << "    bias_value = " << to_value_type(bias->GetByOffset("u32(oc_idx)")) << ";\n"
         << "  }\n";
  }
  for (uint32_t j = 0; j < accumulators_per_thread; ++j) {
    const uint32_t dx = j % pixel_block_width;
    const uint32_t dy = j / pixel_block_width;
    body << "  {\n"
         << "    let ox = tile_x * " << tile_width << " + lx0 + " << dx << ";\n"
         << "    let oy = tile_y * " << tile_height << " + ly0 + " << dy << ";\n"
         << "    if (ox < out_w && oy < out_h && u32(oc_idx) < cout_vec) {\n"
         << "      let out_offset = ((u32(batch) * uniforms.out_h + u32(oy)) * uniforms.out_w + u32(ox)) * cout_vec + u32(oc_idx);\n";
    if (has_residual_) {
      if (broadcast_residual_) {
        body << "      let rn = select(0, batch, uniforms.residual_shape.x != 1u);\n"
             << "      let rh = select(0, oy, uniforms.residual_shape.y != 1u);\n"
             << "      let rw = select(0, ox, uniforms.residual_shape.z != 1u);\n"
             << "      let residual_offset = u32(rn) * uniforms.residual_stride.x + u32(rh) * uniforms.residual_stride.y + "
                "u32(rw) * uniforms.residual_stride.z + u32(oc_idx);\n"
             << "      var residual_value = " << to_value_type(residual->GetByOffset("residual_offset")) << ";\n"
             << "      var value = (acc" << j << " + bias_value) + residual_value;\n";
      } else {
        body << "      var value = (acc" << j << " + bias_value) + "
             << to_value_type(residual->GetByOffset("out_offset")) << ";\n";
      }
    } else {
      body << "      var value = acc" << j << " + bias_value;\n";
    }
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
