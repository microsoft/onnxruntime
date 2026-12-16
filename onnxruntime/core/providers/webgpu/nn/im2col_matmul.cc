// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <algorithm>
#include <string>

#include "core/providers/webgpu/nn/im2col_matmul.h"
#include "core/providers/webgpu/webgpu_utils.h"

namespace onnxruntime {
namespace webgpu {

// The template dispatches on the numeric enum values.
static_assert(static_cast<int>(ActivationKind::None) == 0, "im2col_matmul template mirrors ActivationKind");
static_assert(static_cast<int>(ActivationKind::Relu) == 1, "im2col_matmul template mirrors ActivationKind");
static_assert(static_cast<int>(ActivationKind::Sigmoid) == 2, "im2col_matmul template mirrors ActivationKind");
static_assert(static_cast<int>(ActivationKind::Clip) == 3, "im2col_matmul template mirrors ActivationKind");
static_assert(static_cast<int>(ActivationKind::HardSigmoid) == 4, "im2col_matmul template mirrors ActivationKind");
static_assert(static_cast<int>(ActivationKind::LeakyRelu) == 5, "im2col_matmul template mirrors ActivationKind");
static_assert(static_cast<int>(ActivationKind::Tanh) == 6, "im2col_matmul template mirrors ActivationKind");
static_assert(static_cast<int>(ActivationKind::QuickGelu) == 7, "im2col_matmul template mirrors ActivationKind");
static_assert(static_cast<int>(ActivationKind::HardSwish) == 8, "im2col_matmul template mirrors ActivationKind");

namespace {

// Keep this list synchronized with the activation_kind branches in the WGSL template.
bool IsActivationSupported(const Activation& activation) {
  switch (activation.activation_kind_) {
    case ActivationKind::None:
    case ActivationKind::Relu:
    case ActivationKind::Sigmoid:
    case ActivationKind::Clip:
    case ActivationKind::HardSigmoid:
    case ActivationKind::LeakyRelu:
    case ActivationKind::Tanh:
    case ActivationKind::QuickGelu:
    case ActivationKind::HardSwish:
      return true;
    default:
      return false;
  }
}

uint32_t BitCeil(uint32_t value) {
  uint32_t result = 1;
  while (result < value) {
    result <<= 1;
  }
  return result;
}

Im2ColMatMulProgram::Config SelectTileConfig(uint32_t m, uint32_t k, uint32_t n) {
  // Output channels per workgroup: 64, or 32 for narrow N so threads are not spent on padding.
  const uint32_t tile_n = n > 32 ? 64 : 32;
  // Threads grow with the real output channels (N = 16 -> 64 threads, N >= 64 -> 256).
  const uint32_t workgroup_size = std::clamp(4 * BitCeil(std::min(n, 64u)), 32u, 256u);
  const uint32_t row_lanes = workgroup_size / (tile_n / 4);
  // Fewer rows per thread on small outputs, so enough workgroups are launched to fill the GPU.
  // The accumulators live in registers, so keep this small (at most 4 vec4 per thread).
  const uint32_t rows_per_thread = m >= 1024 ? 4 : (m >= 256 ? 2 : 1);

  Im2ColMatMulProgram::Config config{};
  config.workgroup_size = workgroup_size;
  config.tile_m = row_lanes * rows_per_thread;
  config.tile_n = tile_n;
  // K elements staged per iteration.
  config.chunk_k = std::min(k > 2048 ? 64u : 32u, std::max(BitCeil(k), 4u));
  return config;
}

}  // namespace

Status Im2ColMatMulProgram::GenerateShaderCode(ShaderHelper& shader) const {
  const auto& src = shader.AddInput("src", ShaderUsage::UseValueTypeAlias | ShaderUsage::UseElementTypeAlias);
  const auto& weight = shader.AddInput("weight", ShaderUsage::UseValueTypeAlias | ShaderUsage::UseElementTypeAlias);
  if (config_.has_bias) {
    shader.AddInput("bias", ShaderUsage::UseValueTypeAlias | ShaderUsage::UseElementTypeAlias);
  }
  const auto& output = shader.AddOutput("output", ShaderUsage::UseValueTypeAlias | ShaderUsage::UseElementTypeAlias);

  const uint32_t col_lanes = config_.tile_n / 4;
  const uint32_t row_lanes = config_.workgroup_size / col_lanes;
  ORT_ENFORCE(config_.tile_n % 4 == 0 && config_.workgroup_size % col_lanes == 0 && config_.tile_m % row_lanes == 0,
              "Tile must divide evenly across the workgroup.");
  ORT_ENFORCE(config_.tile_m / row_lanes <= 16, "Too many accumulators per thread.");

  return WGSL_TEMPLATE_APPLY(shader, "nn/im2col_matmul.wgsl.template",
                             WGSL_TEMPLATE_PARAMETER(activation_kind, static_cast<uint32_t>(activation_.activation_kind_)),
                             WGSL_TEMPLATE_PARAMETER(channels_tail, config_.channels_tail),
                             WGSL_TEMPLATE_PARAMETER(chunk_k, config_.chunk_k),
                             WGSL_TEMPLATE_PARAMETER(has_bias, config_.has_bias),
                             // Alpha 1 selects the QuickGelu variant without the multiply or alpha uniform.
                             WGSL_TEMPLATE_PARAMETER(quick_gelu_unit_alpha, activation_.HasUnitQuickGeluAlpha()),
                             WGSL_TEMPLATE_PARAMETER(reduction_tail, config_.reduction_tail),
                             WGSL_TEMPLATE_PARAMETER(rows_tail, config_.rows_tail),
                             WGSL_TEMPLATE_PARAMETER(tile_m, config_.tile_m),
                             WGSL_TEMPLATE_PARAMETER(tile_n, config_.tile_n),
                             WGSL_TEMPLATE_PARAMETER(vec_dst, config_.vec_dst),
                             WGSL_TEMPLATE_PARAMETER(vec_src, config_.vec_src),
                             WGSL_TEMPLATE_PARAMETER(workgroup_threads, config_.workgroup_size),
                             WGSL_TEMPLATE_VARIABLE(output, output),
                             WGSL_TEMPLATE_VARIABLE(src, src),
                             WGSL_TEMPLATE_VARIABLE(weight, weight));
}

Status ApplyIm2ColMatMulProgram(ComputeContext& context,
                                const Activation& activation,
                                const std::vector<uint32_t>& dilations,
                                const std::vector<uint32_t>& pads,
                                const std::vector<uint32_t>& strides,
                                const Tensor* hwio_weight,
                                Tensor* output) {
  const auto* src = context.Input<Tensor>(0);
  const auto* bias = context.Input<Tensor>(2);
  const bool has_bias = bias != nullptr;

  const TensorShape& weight_shape = hwio_weight->Shape();
  const uint32_t kernel_height = onnxruntime::narrow<uint32_t>(weight_shape[0]);
  const uint32_t kernel_width = onnxruntime::narrow<uint32_t>(weight_shape[1]);
  const uint32_t channel_input = onnxruntime::narrow<uint32_t>(weight_shape[2]);
  const uint32_t channel_output = onnxruntime::narrow<uint32_t>(weight_shape[3]);

  const TensorShape& src_shape = src->Shape();
  const TensorShape& output_shape = output->Shape();
  const uint32_t batch = onnxruntime::narrow<uint32_t>(src_shape[0]);
  const uint32_t src_height = onnxruntime::narrow<uint32_t>(src_shape[1]);
  const uint32_t src_width = onnxruntime::narrow<uint32_t>(src_shape[2]);
  const uint32_t output_height = onnxruntime::narrow<uint32_t>(output_shape[1]);
  const uint32_t output_width = onnxruntime::narrow<uint32_t>(output_shape[2]);

  const uint32_t m = output_height * output_width;
  const uint32_t k = kernel_height * kernel_width * channel_input;
  // With Cin not a multiple of 4 a vec4 of the reduction can straddle kernel positions, so src is gathered per scalar.
  const bool vec_src = channel_input % 4 == 0;
  // With Cout not a multiple of 4 the weight, bias and output cannot be bound as vec4, so they are accessed per scalar.
  const bool vec_dst = channel_output % 4 == 0;

  const int dst_components = vec_dst ? 4 : 1;
  auto add_tensors = [&](auto& program, int src_components) {
    program.AddInput({src, ProgramTensorMetadataDependency::TypeAndRank, src_components});
    program.AddInput({hwio_weight, ProgramTensorMetadataDependency::TypeAndRank, dst_components});
    if (has_bias) {
      program.AddInput({bias, ProgramTensorMetadataDependency::TypeAndRank, dst_components});
    }
    program.AddOutput({output, ProgramTensorMetadataDependency::TypeAndRank, dst_components});
  };

  Im2ColMatMulProgram::Config config = SelectTileConfig(m, k, channel_output);
  // Tails are specialized into the shader so aligned shapes skip the bounds checks.
  config.rows_tail = m % config.tile_m != 0;
  config.channels_tail = channel_output % config.tile_n != 0;
  config.reduction_tail = k % config.chunk_k != 0;
  config.vec_src = vec_src;
  config.vec_dst = vec_dst;
  config.has_bias = has_bias;

  const uint32_t m_tiles = CeilDiv(m, config.tile_m);
  const uint32_t n_tiles = CeilDiv(channel_output, config.tile_n);

  Im2ColMatMulProgram program{config, activation};
  program.SetWorkgroupSize(config.workgroup_size);
  program.SetDispatchGroupSize(m_tiles, n_tiles, batch);
  add_tensors(program, vec_src ? 4 : 1);
  program.AddUniformVariables({{src_height},
                               {src_width},
                               {channel_input},
                               {channel_output},
                               {kernel_width},
                               {output_width},
                               {m},
                               {k},
                               {m_tiles},
                               {n_tiles},
                               {strides[0]},
                               {strides[1]},
                               {pads[0]},
                               {pads[1]},
                               {dilations[0]},
                               {dilations[1]}});
  AppendActivationUniformsData(activation, program);
  program.CacheHint(config.workgroup_size, config.tile_m, config.tile_n, config.chunk_k,
                    config.rows_tail, config.channels_tail, config.reduction_tail, vec_src,
                    vec_dst, has_bias, activation.CacheKey());
  return context.RunProgram(program);
}

bool CanApplyIm2ColMatMulProgram(const bool is_channels_last,
                                 const Activation& activation,
                                 const TensorShape& kernel_shape,
                                 const uint32_t group,
                                 const MLDataType data_type) {
  // The kernel is performance-tuned for fp16. Use the default conv path for fp32.
  // TODO: Support !is_channels_last
  // TODO: Support group conv
  if (data_type != DataTypeImpl::GetType<MLFloat16>() || !is_channels_last || group != 1 ||
      !IsActivationSupported(activation)) {
    return false;
  }

  // Only 2D conv is handled. kernel_shape is the ONNX [Cout, Cin, Kh, Kw] shape; Conv1d is expanded to 4D by the
  // caller (Kh = 1) and rejected below.
  if (kernel_shape.NumDimensions() != 4) {
    return false;
  }

  // TODO: Support conv1d
  // TODO: Support conv2d_1x1
  return kernel_shape[2] != 1 && kernel_shape[3] != 1;
}

}  // namespace webgpu
}  // namespace onnxruntime
