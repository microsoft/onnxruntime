// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include "core/providers/webgpu/program.h"
#include "core/providers/webgpu/webgpu_kernel.h"

namespace onnxruntime {
namespace contrib {
namespace webgpu {

using namespace onnxruntime::webgpu;

struct DP4AQuantizedInput;

class MatMulNBitsWideTileProgram final : public Program<MatMulNBitsWideTileProgram> {
 public:
  MatMulNBitsWideTileProgram(bool has_zero_points, bool has_bias, bool has_weight_idx, bool has_weight_idx_indirect,
                             uint32_t tile_m, uint32_t tile_n, uint32_t nbits, uint32_t subgroup_min_size, bool acc_f32,
                             bool has_qlora_up = false)
      : Program{has_qlora_up ? "MatMulNBitsQLoRAUpWideTile" : "MatMulNBitsWideTile"},
        has_zero_points_{has_zero_points},
        has_bias_{has_bias},
        has_weight_idx_{has_weight_idx},
        has_weight_idx_indirect_{has_weight_idx_indirect},
        tile_m_(tile_m),
        tile_n_(tile_n),
        nbits_(nbits),
        subgroup_min_size_(subgroup_min_size),
        acc_f32_(acc_f32),
        has_qlora_up_(has_qlora_up) {}

  Status GenerateShaderCode(ShaderHelper& sh) const override;
  WEBGPU_PROGRAM_DEFINE_UNIFORM_VARIABLES(
      {"Batch", ProgramUniformVariableDataType::Uint32}, {"M", ProgramUniformVariableDataType::Uint32},
      {"N", ProgramUniformVariableDataType::Uint32}, {"K_of_a", ProgramUniformVariableDataType::Uint32},
      {"K_of_b", ProgramUniformVariableDataType::Uint32}, {"n_blocks_per_col", ProgramUniformVariableDataType::Uint32},
      {"zero_blocks_per_col", ProgramUniformVariableDataType::Uint32},
      {"num_N_tile", ProgramUniformVariableDataType::Uint32}, {"num_M_tile", ProgramUniformVariableDataType::Uint32},
      {"weight_idx", ProgramUniformVariableDataType::Uint32});

 private:
  bool has_zero_points_;
  bool has_bias_;
  bool has_weight_idx_;
  bool has_weight_idx_indirect_;
  uint32_t tile_m_;
  uint32_t tile_n_;
  uint32_t nbits_;
  uint32_t subgroup_min_size_;
  bool acc_f32_;
  bool has_qlora_up_;
};

class MatMulNBitsProgram final : public Program<MatMulNBitsProgram> {
 public:
  MatMulNBitsProgram(uint32_t tile_size, uint32_t nbits, bool has_zero_points, bool has_bias, bool has_weight_idx,
                     bool has_weight_idx_indirect, bool single_scale_weights, uint32_t tile_size_k_vec = 16,
                     bool broadcast_a_row = false, bool acc_f32 = false, bool has_qlora_up = false,
                     bool has_qlora_down = false, bool qlora_down_subgroups = false)
      : Program{has_qlora_down ? (qlora_down_subgroups ? "MatMulNBitsQLoRADownSubgroup" : "MatMulNBitsQLoRADown")
                : has_qlora_up ? "MatMulNBitsQLoRAUp"
                               : "MatMulNBits"},
        tile_size_(tile_size),
        nbits_(nbits),
        has_zero_points_(has_zero_points),
        has_bias_(has_bias),
        has_weight_idx_{has_weight_idx},
        has_weight_idx_indirect_{has_weight_idx_indirect},
        single_scale_weights_(single_scale_weights),
        tile_size_k_vec_(tile_size_k_vec),
        broadcast_a_row_(broadcast_a_row),
        acc_f32_(acc_f32),
        has_qlora_up_(has_qlora_up),
        has_qlora_down_(has_qlora_down),
        qlora_down_subgroups_(qlora_down_subgroups) {}
  Status GenerateShaderCode(ShaderHelper& sh) const override;
  WEBGPU_PROGRAM_DEFINE_UNIFORM_VARIABLES(
      {"M", ProgramUniformVariableDataType::Uint32}, {"N", ProgramUniformVariableDataType::Uint32},
      {"K", ProgramUniformVariableDataType::Uint32}, {"K_of_a", ProgramUniformVariableDataType::Uint32},
      {"K_of_b", ProgramUniformVariableDataType::Uint32}, {"block_size", ProgramUniformVariableDataType::Uint32},
      {"blocks_per_col", ProgramUniformVariableDataType::Uint32},
      {"zero_blocks_per_col", ProgramUniformVariableDataType::Uint32},
      {"num_N_tile", ProgramUniformVariableDataType::Uint32}, {"batch_count", ProgramUniformVariableDataType::Uint32},
      {"weight_idx", ProgramUniformVariableDataType::Uint32}, {"dispatch_M", ProgramUniformVariableDataType::Uint32});

 private:
  uint32_t tile_size_;
  uint32_t nbits_;
  bool has_zero_points_;
  bool has_bias_;
  bool has_weight_idx_;
  bool has_weight_idx_indirect_;
  bool single_scale_weights_;
  uint32_t tile_size_k_vec_;
  bool broadcast_a_row_;
  bool acc_f32_;
  bool has_qlora_up_;
  bool has_qlora_down_;
  bool qlora_down_subgroups_;
};

// Small-M and M-tiled MatMulNBits for 4-bit block-32 weights. Every workgroup computes one M-tile
// of tile_m (2..8) rows for lane_cols * cols_per_lane columns so each weight block is read and
// dequantized once per M-tile.
class MatMulNBitsSmallMProgram final : public Program<MatMulNBitsSmallMProgram> {
 public:
  MatMulNBitsSmallMProgram(uint32_t tile_m, uint32_t lane_cols, uint32_t cols_per_lane, bool fast_dequant,
                           bool has_zero_points, bool has_bias, bool has_weight_idx, bool acc_f32)
      : Program{"MatMulNBitsSmallM"},
        tile_m_{tile_m},
        lane_cols_{lane_cols},
        cols_per_lane_{cols_per_lane},
        fast_dequant_{fast_dequant},
        has_zero_points_{has_zero_points},
        has_bias_{has_bias},
        has_weight_idx_{has_weight_idx},
        acc_f32_{acc_f32} {}

  Status GenerateShaderCode(ShaderHelper& sh) const override;
  WEBGPU_PROGRAM_DEFINE_UNIFORM_VARIABLES(
      {"M", ProgramUniformVariableDataType::Uint32}, {"N", ProgramUniformVariableDataType::Uint32},
      {"K_of_a", ProgramUniformVariableDataType::Uint32}, {"K_of_b", ProgramUniformVariableDataType::Uint32},
      {"zero_blocks_per_col", ProgramUniformVariableDataType::Uint32},
      {"num_N_tile", ProgramUniformVariableDataType::Uint32},
      {"num_M_tile", ProgramUniformVariableDataType::Uint32},
      {"batch_count", ProgramUniformVariableDataType::Uint32},
      {"weight_idx", ProgramUniformVariableDataType::Uint32});

 private:
  uint32_t tile_m_;
  uint32_t lane_cols_;
  uint32_t cols_per_lane_;
  bool fast_dequant_;
  bool has_zero_points_;
  bool has_bias_;
  bool has_weight_idx_;
  bool acc_f32_;
};

class MatMulNBits final : public WebGpuKernel {
 public:
  MatMulNBits(const OpKernelInfo& info) : WebGpuKernel(info) {
    K_ = info.GetAttr<int64_t>("K");
    N_ = info.GetAttr<int64_t>("N");
    block_size_ = info.GetAttr<int64_t>("block_size");
    bits_ = info.GetAttr<int64_t>("bits");
    accuracy_level_ = info.GetAttrOrDefault<int64_t>("accuracy_level", 4);
    ORT_ENFORCE(bits_ == 4 || bits_ == 8 || bits_ == 2,
                "Only 4b/8b/2b quantization is supported for MatMulNBits op, additional bits support is planned.");
    ORT_ENFORCE(info.GetAttrOrDefault<std::string>("activation", "").empty(),
                "MatMulNBits: the activation attribute is not supported by the WebGPU execution provider.");
  }

  Status ComputeInternal(onnxruntime::webgpu::ComputeContext& context) const override;

 private:
  int64_t K_;
  int64_t N_;
  int64_t block_size_;
  int64_t accuracy_level_;
  int64_t bits_;
};

bool CanApplyWideTileMatMulNBits(uint32_t M,
                                 uint32_t K,
                                 uint32_t block_size,
                                 int64_t nbits,
                                 bool has_weight_idx_indirect = false,
                                 uint32_t components_a = 0,
                                 uint32_t components_b = 0);

// Shape heuristic for 4-bit block-32 base projections eligible for both kernels.
bool ShouldPreferTiledSmallMOverWideTile(uint32_t batch_count, uint32_t M, uint32_t N, bool is_f16);

Status ApplyMatMulNBits(const Tensor* a, const Tensor* b, const Tensor* scales, const Tensor* zero_points,
                        const Tensor* bias, int64_t K_op, int64_t N_op, int64_t block_size_op, int64_t accuracy_level,
                        int64_t bits_op, onnxruntime::webgpu::ComputeContext& context, Tensor* y,
                        const uint32_t weight_index = 0, const Tensor* weight_index_indirect = nullptr,
                        uint32_t override_M = 0, DP4AQuantizedInput* quantized_input = nullptr,
                        const Tensor* lora_t = nullptr, const Tensor* lora_b = nullptr,
                        const Tensor* lora_a_transposed = nullptr, Tensor* lora_a_output = nullptr,
                        const Tensor* lora_b_scales = nullptr, const Tensor* lora_a_scales = nullptr,
                        bool active_qlora_base = false);

}  // namespace webgpu
}  // namespace contrib
}  // namespace onnxruntime
