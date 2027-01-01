// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime_api.h>

#include "contrib_ops/cuda/llm/moe_gemm/common.h"

namespace onnxruntime::llm::kernels::cutlass_kernels {

struct Int2MoePrefillParams {
  const void* input = nullptr;
  const uint8_t* fc1_weights = nullptr;
  const uint8_t* fc2_weights = nullptr;
  const void* fc1_scales = nullptr;
  const void* fc2_scales = nullptr;
  const void* fc1_bias = nullptr;
  const void* fc2_bias = nullptr;
  const int* selected_experts = nullptr;
  const float* routing_weights = nullptr;
  int* unpermuted_to_permuted = nullptr;
  void* output = nullptr;
  bool is_bf16 = false;
  int64_t num_rows = 0;
  int hidden_size = 0;
  int inter_size = 0;
  int block_size = 0;
  int fc1_weight_bits = 0;
  int fc2_weight_bits = 0;
  bool weights_are_raw = false;
  bool weights_are_prepacked_int3 = false;
  int num_experts = 0;
  int top_k = 0;
  int sm = 0;
  int multiprocessor_count = 0;
  float alpha = 1.0f;
  float beta = 0.0f;
  float limit = 0.0f;
  bool swiglu_limit_after_activation = false;
  bool is_situ = false;
  // Gated activation applied after FC1. Must be an interleaved gated activation (Swiglu or Geglu);
  // both emit an fc1 output of width 2*inter_size. Defaults to Swiglu for back-compat.
  ActivationType activation_type = ActivationType::Swiglu;
  cudaStream_t stream = nullptr;
};

size_t GetInt2MoePrefillWorkspaceSize(const Int2MoePrefillParams& params);
void RunInt2MoePrefill(const Int2MoePrefillParams& params, void* workspace);

// Byte alignment the raw (`weights_are_raw`) packed-weight base pointer must satisfy for `weight_bits` (2, 3, or 4),
// because the repack kernel reads the weights as 8-, 4-, or 16-byte words. Throws for any other bit width.
size_t GetInt2MoePrefillRawWeightAlignment(int weight_bits);

}  // namespace onnxruntime::llm::kernels::cutlass_kernels
