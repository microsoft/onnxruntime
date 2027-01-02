// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <algorithm>
#include <initializer_list>
#include <limits>
#include <optional>

#include "core/providers/webgpu/program.h"
#include "core/providers/webgpu/webgpu_kernel.h"

namespace onnxruntime {
namespace contrib {
namespace webgpu {

using namespace onnxruntime::webgpu;

bool UseDP4AKParallel(uint32_t M, uint32_t N, uint32_t K, uint32_t min_M_for_tile_optimization,
                      bool has_weight_idx_indirect);

// Invocation-local workspace, reusable only by projections of the same input tensor.
struct DP4AQuantizedInput {
  explicit DP4AQuantizedInput(bool fp32_scales = false) : fp32_scales(fp32_scales) {}
  // Preserve small FP16 activation scales when dividing by 127, before the
  // dot-product shader widens the scale product.
  bool fp32_scales;
  std::optional<Tensor> values;
  std::optional<Tensor> scales;
};

Status EnsureDP4AQuantizedInput(const Tensor* a, uint32_t batch_count, uint32_t M, uint32_t K,
                                onnxruntime::webgpu::ComputeContext& context, DP4AQuantizedInput& input);

constexpr uint32_t kDP4AFusedActivationTileK = 2048;

constexpr uint32_t DP4AFusedActivationTileWords(uint32_t k) {
  return std::min(k, kDP4AFusedActivationTileK) / 4u;
}

bool FitsDP4AFusedDecodeBindings(const wgpu::Limits& limits, const TensorShape& packed_a_shape,
                                 std::initializer_list<const Tensor*> tensors);

class DP4AMatMulQuantizeProgram final : public Program<DP4AMatMulQuantizeProgram> {
 public:
  explicit DP4AMatMulQuantizeProgram(bool fp32_scales, bool combined_output = false)
      : Program{"DP4AMatMulQuantize"}, fp32_scales_(fp32_scales), combined_output_(combined_output) {}
  Status GenerateShaderCode(ShaderHelper& sh) const override;
  WEBGPU_PROGRAM_DEFINE_UNIFORM_VARIABLES({"output_size", ProgramUniformVariableDataType::Uint32});

 private:
  bool fp32_scales_;
  bool combined_output_;
};

// Pack INT8 activations and their FP32 scales into one storage buffer for fused decode.
Status ApplyDP4AQuantizeCombined(const Tensor* a, uint32_t batch_count, uint32_t K,
                                 onnxruntime::webgpu::ComputeContext& context, Tensor* output);

class DP4AFusedDecodeProgram final : public Program<DP4AFusedDecodeProgram> {
 public:
  DP4AFusedDecodeProgram(bool is_mlp, uint32_t k, bool has_bias0 = false, bool has_bias1 = false,
                         uint32_t nbits = 4)
      : Program{is_mlp ? "DP4AFusedMlpDecode" : "DP4AFusedQkvDecode"},
        is_mlp_(is_mlp),
        packed_a_words_(DP4AFusedActivationTileWords(k)),
        tiled_k_(k > kDP4AFusedActivationTileK),
        has_bias0_(has_bias0),
        has_bias1_(has_bias1),
        nbits_(nbits) {}
  Status GenerateShaderCode(ShaderHelper& shader) const override;
  WEBGPU_PROGRAM_DEFINE_UNIFORM_VARIABLES(
      {"N0", ProgramUniformVariableDataType::Uint32},
      {"N1", ProgramUniformVariableDataType::Uint32},
      {"K", ProgramUniformVariableDataType::Uint32},
      {"batch_count", ProgramUniformVariableDataType::Uint32},
      {"num_tiles", ProgramUniformVariableDataType::Uint32},
      {"M", ProgramUniformVariableDataType::Uint32},
      {"block_size", ProgramUniformVariableDataType::Uint32},
      {"blocks_per_col", ProgramUniformVariableDataType::Uint32});

 private:
  bool is_mlp_;
  uint32_t packed_a_words_;
  bool tiled_k_;
  bool has_bias0_;
  bool has_bias1_;
  uint32_t nbits_;
};

class DP4AMatMulNBitsProgram final : public Program<DP4AMatMulNBitsProgram> {
 public:
  DP4AMatMulNBitsProgram(uint32_t block_size, uint32_t nbits, bool has_zero_points, bool has_bias, bool has_weight_idx,
                         bool has_weight_idx_indirect, bool is_qualcomm, bool acc_f32, bool per_channel, bool has_qlora_up,
                         bool per_vec4_qlora_up, bool shared_a_qlora_up, bool adreno_direct)
      : Program{has_qlora_up ? "DP4AMatMulNBitsQLoRAUp" : adreno_direct ? "DP4AMatMulNBitsAdreno"
                                                                        : "DP4AMatMulNBits"},
        block_size_(block_size),
        nbits_(nbits),
        has_bias_(has_bias),
        has_zero_points_(has_zero_points),
        has_weight_idx_(has_weight_idx),
        has_weight_idx_indirect_(has_weight_idx_indirect),
        is_qualcomm_(is_qualcomm),
        acc_f32_(acc_f32),
        per_channel_(per_channel),
        has_qlora_up_(has_qlora_up),
        per_vec4_qlora_up_(per_vec4_qlora_up),
        shared_a_qlora_up_(shared_a_qlora_up),
        adreno_direct_(adreno_direct) {}
  Status GenerateShaderCode(ShaderHelper& sh) const override;
  WEBGPU_PROGRAM_DEFINE_UNIFORM_VARIABLES(
      {"batch_count", ProgramUniformVariableDataType::Uint32}, {"M", ProgramUniformVariableDataType::Uint32},
      {"N", ProgramUniformVariableDataType::Uint32}, {"K", ProgramUniformVariableDataType::Uint32},
      {"K8", ProgramUniformVariableDataType::Uint32}, {"K16", ProgramUniformVariableDataType::Uint32},
      {"num_M_tile", ProgramUniformVariableDataType::Uint32}, {"num_N_tile", ProgramUniformVariableDataType::Uint32},
      {"zero_blocks_per_col", ProgramUniformVariableDataType::Uint32},
      {"weight_idx", ProgramUniformVariableDataType::Uint32},
      // B row length in 16-value units; exceeds K16 for padded per-channel blocks.
      {"b_k16", ProgramUniformVariableDataType::Uint32});

 private:
  uint32_t block_size_;
  uint32_t nbits_;
  bool has_bias_;
  bool has_zero_points_;
  bool has_weight_idx_;
  bool has_weight_idx_indirect_;
  bool is_qualcomm_;
  bool acc_f32_;
  bool per_channel_;
  bool has_qlora_up_;
  bool per_vec4_qlora_up_;
  bool shared_a_qlora_up_;
  bool adreno_direct_;
};

class DP4AMatMulNBitsKParallelProgram final : public Program<DP4AMatMulNBitsKParallelProgram> {
 public:
  DP4AMatMulNBitsKParallelProgram(uint32_t tile_size_k_vec, uint32_t tile_size, uint32_t nbits, bool has_zero_points,
                                  bool has_bias, bool has_weight_idx, bool has_weight_idx_indirect,
                                  bool single_scale_weights, bool broadcast_a_row = false, bool acc_f32 = false,
                                  bool has_qlora_up = false, bool has_qlora_down = false)
      : Program{has_qlora_down ? "DP4AMatMulNBitsQLoRADownKParallel"
                : has_qlora_up ? "DP4AMatMulNBitsQLoRAUpKParallel"
                               : "DP4AMatMulNBitsKParallelProgram"},
        tile_size_k_vec_(tile_size_k_vec),
        tile_size_(tile_size),
        nbits_(nbits),
        has_bias_(has_bias),
        has_zero_points_(has_zero_points),
        has_weight_idx_(has_weight_idx),
        has_weight_idx_indirect_(has_weight_idx_indirect),
        single_scale_weights_(single_scale_weights),
        broadcast_a_row_(broadcast_a_row),
        acc_f32_(acc_f32),
        has_qlora_up_(has_qlora_up),
        has_qlora_down_(has_qlora_down) {}
  Status GenerateShaderCode(ShaderHelper& sh) const override;
  WEBGPU_PROGRAM_DEFINE_UNIFORM_VARIABLES(
      {"batch_count", ProgramUniformVariableDataType::Uint32}, {"M", ProgramUniformVariableDataType::Uint32},
      {"N", ProgramUniformVariableDataType::Uint32}, {"K", ProgramUniformVariableDataType::Uint32},
      {"K16", ProgramUniformVariableDataType::Uint32}, {"K32", ProgramUniformVariableDataType::Uint32},
      {"block_size", ProgramUniformVariableDataType::Uint32}, {"num_N_tile", ProgramUniformVariableDataType::Uint32},
      {"zero_blocks_per_col", ProgramUniformVariableDataType::Uint32},
      {"weight_idx", ProgramUniformVariableDataType::Uint32}, {"dispatch_M", ProgramUniformVariableDataType::Uint32});

 private:
  uint32_t tile_size_k_vec_;
  uint32_t tile_size_;
  uint32_t nbits_;
  bool has_bias_;
  bool has_zero_points_;
  bool has_weight_idx_;
  bool has_weight_idx_indirect_;
  bool single_scale_weights_;
  bool broadcast_a_row_;
  bool acc_f32_;
  bool has_qlora_up_;
  bool has_qlora_down_;
};

Status ApplyDP4AMatrixMatMulNBits(const Tensor* a, const Tensor* b, const Tensor* scales, const Tensor* zero_points,
                                  const Tensor* bias, uint32_t batch_count, uint32_t M, uint32_t dispatch_M, uint32_t N,
                                  uint32_t K, uint32_t block_size, uint32_t zero_blocks_per_col,
                                  uint32_t min_M_for_tile_optimization, uint32_t nbits,
                                  onnxruntime::webgpu::ComputeContext& context, Tensor* y, const uint32_t weight_index,
                                  const Tensor* weight_index_indirect = nullptr,
                                  DP4AQuantizedInput* quantized_input = nullptr, const Tensor* lora_t = nullptr,
                                  const Tensor* lora_b = nullptr, const Tensor* lora_at = nullptr,
                                  Tensor* lora_down = nullptr, const Tensor* lora_b_scales = nullptr,
                                  const Tensor* lora_a_scales = nullptr);

// The optional M / has_weight_idx_indirect / y arguments fold the original
// dispatch-precondition (DP4A is preferred when M is large enough, or
// unconditionally on FP32 outputs and Qualcomm GPUs) into the feasibility check
// so callers don't need a separate wrapper. Defaults make the precondition
// trivially satisfied for callers that only want the feasibility check.
// Blocks padded beyond K are accepted only for a single weight matrix, not stacked expert weights.
bool CanApplyDP4AMatrixMatMulNBits(onnxruntime::webgpu::ComputeContext& context, uint64_t accuracy_level,
                                   uint32_t block_size, uint32_t N, uint32_t K, uint32_t nbits,
                                   uint32_t components_k, uint32_t M = std::numeric_limits<uint32_t>::max(),
                                   bool has_weight_idx_indirect = false, const Tensor* y = nullptr,
                                   bool single_weight_matrix = true);

}  // namespace webgpu
}  // namespace contrib
}  // namespace onnxruntime
