// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include "contrib_ops/cuda/math/matmul_block_scaled_fp4_tiling.h"
#include "core/providers/cuda/cuda_kernel.h"

namespace onnxruntime::contrib::cuda {

// Weight-only NVFP4 (E2M1) matrix multiplication.
//
// The weight tensor B is stored as packed NVFP4: two E2M1 values per byte (low nibble first),
// with a per-16-block E4M3 scale (weight_scale) and a single global fp32 scale (weight_scale_2).
// The weight is dequantized to the activation type (FP16/BF16) and multiplied with the FP16/BF16
// activation, on any CUDA architecture. SM 12.x also has products on its FP4 tensor cores, see
// docs/contrib_ops/cuda/matmul_block_scaled_fp4.md.
class MatMulBlockQuantizedFp4Weight final : public onnxruntime::cuda::CudaKernel {
 public:
  explicit MatMulBlockQuantizedFp4Weight(const OpKernelInfo& info);

  Status ComputeInternal(OpKernelContext* context) const override;

 private:
  template <typename T>
  Status ComputeImpl(OpKernelContext* context) const;

  // Prompt products on the FP4 tensor cores, with activations quantized to NVFP4.
  template <typename T>
  Status ComputeW4A4(OpKernelContext* context, const Tensor& a, const Tensor& b, const Tensor& weight_scale,
                     const Tensor& weight_scale_2, const Tensor& input_scale, Tensor& y, int m, int n, int k) const;

  int64_t block_size_;
  int64_t input_terms_{1};
  // activation = "swiglu": the N columns alternate blocks of 4 gate and 4 up columns and the output is [M, N / 2].
  bool swiglu_{false};
  // The codes of B are in the order that the decode kernel reads (see the operator schema).
  bool weight_prepacked_{false};
  bool w4a4_prefill_{false};
  bool constant_weights_{false};
  bool constant_input_scale_{false};
  int sm_{0};
  // Weights the dequantized GEMM dequantizes at a time; ORT_FP4_DEQUANT_SLICE_ELEMENTS lowers it for tests.
  int64_t dequant_slice_elements_{int64_t{64} << 20};
};

// Dequantizes NVFP4 (E2M1) weights with per-block E4M3 scales and a global fp32 scale into
// FP16/BF16. b_packed is [N, K/2] uint8 (two E2M1 values per byte, low nibble first),
// weight_scale is [N, ceil(K/block_size)] uint8 (raw E4M3 bytes), weight_scale_2 is a device
// fp32 scalar. Output b_dequant is [N, K] in the activation type (is_bf16 selects BF16 vs FP16). With
// prepacked, b_packed has the order of weight_prepacked = 1, and N is a multiple of 4 and K of 128.
Status LaunchDequantizeNvFp4(void* b_dequant,
                             const void* b_packed,
                             const void* weight_scale,
                             const float* weight_scale_2,
                             int n,
                             int k,
                             int block_size,
                             bool is_bf16,
                             bool prepacked,
                             cudaStream_t stream);

// Adds a per-column bias of shape [N] to a [M, N] row-major output in place.
Status LaunchAddBiasNvFp4(void* y,
                          const void* bias,
                          int m,
                          int n,
                          bool is_bf16,
                          cudaStream_t stream);

// Fused NVFP4 weight-only GEMV fast path for the decode phase (small M). Reads the packed
// NVFP4 weight directly (no [N, K] dequant buffer). a is [M, K] activation (FP16/BF16),
// b_packed is [N, K/2] uint8 (two E2M1 values per byte), weight_scale is [N, ceil(K/block_size)]
// uint8 (raw E4M3 bytes), weight_scale_2 is a device fp32 scalar, bias is an optional [N] vector
// (may be null). Output y is [M, N] in the activation type. Requires block_size == 16 and
// k % 32 == 0. Runs on any architecture with NVFP4 conversion intrinsics (CUDA >= 12.8).
// device_prop selects the tensor-core sub-path (mma.m16n8k16, SM80+) and sizes the M-tiling and
// K-split heuristics from the multiprocessor count; see the kernel comment in
// matmul_block_scaled_fp4.cu. Lower architectures use the scalar warp-reduction path.
Status LaunchMatMulBlockQuantizedFp4WeightGemv(void* y,
                                               const void* a,
                                               const void* b_packed,
                                               const void* weight_scale,
                                               const float* weight_scale_2,
                                               const void* bias,
                                               int m,
                                               int n,
                                               int k,
                                               int block_size,
                                               bool is_bf16,
                                               const cudaDeviceProp& device_prop,
                                               cudaStream_t stream);

// Largest M selected for GEMV dispatch. The tensor-core default is conservative because the
// crossover with dequantize + cuBLAS depends on the matrix shape; ORT_FP4_GEMV_MAX_M can raise the
// limit through 64 for tuned workloads. The direct launcher accepts tensor-core cases through 64.
int MatMulBlockQuantizedFp4WeightGemvMaxM(int k, const cudaDeviceProp& device_prop);

// Y = A * W with NVFP4 weights and activations rounded to NVFP4, on the FP4 tensor cores of SM 12.x.
struct NvFp4PromptParams {
  const void* a;                // [m, k], FP16 or BF16
  const void* b;                // [n, k / 2] E2M1 codes, low nibble first
  const void* weight_scale;     // [n, k / 16] E4M3 scales
  const float* weight_scale_2;  // of the weight tensor
  const float* input_scale;     // unit of the activations' block scales: amax / 2688
  void* y;                      // [m, n], or [m, n / 2] with swiglu, type of a
  void* rows;                   // scratch, GetNvFp4PromptRowBytes()
  void* scales;                 // scratch, GetNvFp4PromptScaleBytes()
  int m;
  int n;
  int k;
  int terms;  // 1 or 2 NVFP4 values per activation; the second holds what the first leaves
  bool is_bf16;
  bool swiglu;  // see the operator's `activation`
};
// Needs block_size 16, K % 128 == 0, N % 64 == 0, 16-byte aligned A and Y and a build with code for the device.
bool IsNvFp4PromptProductSupported(int n, int k, const void* a, const void* y);
size_t GetNvFp4PromptRowBytes(int m, int k, int terms);
size_t GetNvFp4PromptScaleBytes(int n, int k);
Status LaunchNvFp4PromptProduct(const NvFp4PromptParams& params, cudaStream_t stream);

// The same product for 17..64 rows with three NVFP4 terms per activation, which is as exact as BF16 (`input_scale`, `terms`,
// `scales` and the terms of the prompts do not matter: the unit of a row's block scales comes from its largest magnitude).
// The weights and their scales must be constant: the kernels read them before the kernel in front has finished. Needs
// K % 256 == 0 and at least 14 MB of weights; `rows` holds GetNvFp4VerifyRowBytes().
bool IsNvFp4VerifyProductSupported(int m, int n, int k, const void* a, const void* b, const void* weight_scale);
size_t GetNvFp4VerifyRowBytes(int m, int k);
Status LaunchNvFp4VerifyProduct(const NvFp4PromptParams& params, cudaStream_t stream);

}  // namespace onnxruntime::contrib::cuda
