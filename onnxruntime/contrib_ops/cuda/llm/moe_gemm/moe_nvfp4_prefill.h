// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace onnxruntime::llm::kernels::moe_nvfp4_prefill {

constexpr size_t kWeightAlignment = 32;  // required of the weight and block scale pointers
constexpr size_t kInputAlignment = 16;   // required of the input

// Fused NVFP4 x NVFP4 experts for the QMoE prompt path on SM 12.0 and 12.1.
//
// The grouped-GEMM path runs gather + quantize, FC1, SwiGLU + quantize and FC2 as separate kernels that pass full-size
// tensors through device memory. Here every token is quantized once and one thread block then computes FC1, SwiGLU and
// FC2 of an expert for up to 64 routes, keeping the activation in shared memory. The rounding points are those of the
// grouped-GEMM path (FC1 output and activation rounded to the activation type, one MMA chain over K in ascending
// order), so both paths produce the same bits.
struct Params {
  const void* input{};                          // [num_rows, hidden_size], BFLOAT16 or FLOAT16
  bool is_fp16{};                               // activation type: FLOAT16 when true, else BFLOAT16
  const uint8_t* fc1_weights{};                 // [num_experts, 2 * inter_size, hidden_size / 2], row-major E2M1, even K in the low nibble
  const uint8_t* fc1_scales{};                  // [num_experts, 2 * inter_size, hidden_size / 16], row-major E4M3
  const float* fc1_global_scales{};             // [num_experts]
  const uint8_t* fc2_weights{};                 // [num_experts, hidden_size, inter_size / 2]
  const uint8_t* fc2_scales{};                  // [num_experts, hidden_size, inter_size / 16]
  const float* fc2_global_scales{};             // [num_experts]
  const int64_t* expert_first_route{};          // [num_experts + 1]
  const int* permuted_row_to_unpermuted_row{};  // [num_rows * top_k], values are rank * num_rows + row
  void* expert_output{};                        // [num_rows * top_k, hidden_size], activation type, in permuted route order
  int64_t num_rows{};
  int hidden_size{};
  int inter_size{};
  int num_experts{};
  int top_k{};
};

// Shapes and devices the fused kernels accept. SwiGLU must be interleaved with alpha 1, beta 0 and no limit, without
// expert biases; the caller checks those.
bool IsSupported(int sm, int64_t num_rows, int64_t hidden_size, int64_t inter_size, int64_t num_experts, int64_t top_k);

// Bytes of device scratch (quantized rows and the tile list) for num_rows tokens.
size_t GetWorkspaceSize(int64_t num_rows, int64_t hidden_size, int64_t num_experts, int64_t top_k);

// Launches the kernels on stream. workspace must be 256-byte aligned and hold GetWorkspaceSize bytes.
void Launch(const Params& params, void* workspace, cudaStream_t stream);

}  // namespace onnxruntime::llm::kernels::moe_nvfp4_prefill
