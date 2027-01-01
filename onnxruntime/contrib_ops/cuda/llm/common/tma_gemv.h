// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// Y = A * W for 1..32 rows of a decode step and 4-bit weights, limited by the memory bandwidth of the device (SM 12.x).

#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace onnxruntime::llm::kernels::tma_gemv {

enum class WeightFormat {
  kNvfp4,  // E2M1 codes [n, k / 2], one E4M3 scale per 16 values [n, k / 16]
  kInt4,   // the SM80 interleaved layout of fpA_intB_gemv with one scale of the activation type per 32 values
};

struct Params {
  WeightFormat format;
  const void* act;            // [m, k], BF16 or FP16
  const void* weights;        // constant: read before the kernel that computes `act` has finished
  const void* weight_scales;  // constant; -24 times an INT4 scale must be exact (Params::short_scales of fpA_intB_gemv)
  const float* global_scale;  // NVFP4 only: one factor of the result
  void* out;                  // [m, n], or [m, n / 2] with swiglu
  int m;
  int n;
  int k;
  bool is_bf16;
  // Applies SiLU(gate) * up. The columns of the weights alternate blocks of 4 gate and 4 up columns.
  bool swiglu;
};

constexpr int kMaxRows = 32;

// Whether the kernel can run the product and was measured to be faster than the 16-byte load kernels: products that stream
// at least `kMinWeightBytes` from memory.
bool IsSupported(const Params& params, int device_sm);

// Returns false without launching if the device cannot run the kernel.
bool Launch(const Params& params, cudaStream_t stream);

}  // namespace onnxruntime::llm::kernels::tma_gemv
