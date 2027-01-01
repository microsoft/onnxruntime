// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace onnxruntime::contrib::cuda::fp4_decode {

struct Params {
  const void* act = nullptr;            // [m, k] BF16, or FP16 without is_bf16, 16-byte aligned
  const uint8_t* weight = nullptr;      // [n, k / 2], 16-byte aligned
  const uint8_t* scales = nullptr;      // [n, k / 16] E4M3
  const float* global_scale = nullptr;  // one value
  void* out = nullptr;                  // [m, n], or [m, n / 2] with swiglu, of the same type
  bool is_bf16 = true;
  int m = 0;
  int n = 0;
  int k = 0;
  // Columns are interleaved in blocks of 4 gate and 4 up columns; the output is their SwiGLU.
  bool swiglu = false;
  // Weights and scales are initializers, so they may be read while the kernels before this one still run.
  bool constant_weights = false;
  // The weights are in the order of the operator's weight_prepacked = 1.
  bool prepacked = false;
  int device_sm = 0;
};

// Decode and speculative-verify steps of MatMulBlockQuantizedFp4Weight (matmul_block_scaled_fp4_decode.cuh): 1..16 rows, or 1..32
// rows of BF16 activations with prepacked weights; K a multiple of 128 and N of 16. False without launching when it does not
// support the arguments, the device or the build (prepacked weights with FP16 activations are not supported).
bool LaunchDecodeGemv(const Params& params, cudaStream_t stream);

}  // namespace onnxruntime::contrib::cuda::fp4_decode
