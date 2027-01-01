// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <mutex>
#include <vector>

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
class NvFp4Product : public onnxruntime::cuda::CudaKernel {
 protected:
  explicit NvFp4Product(const OpKernelInfo& info);

  // The tensors of a product and which of them are initializers. Kernels may read those before the kernel in front ends.
  struct Operands {
    const Tensor* b;
    const Tensor* weight_scale;
    const Tensor* weight_scale_2;
    const Tensor* input_scale;  // optional
    const Tensor* bias;         // optional
    bool constant_weights;
    bool constant_input_scale;
    bool swiglu;
  };
  static bool AreConstant(const OpKernelInfo& info, int first);
  Status CheckOperands(const Operands& operands, int64_t& n, int64_t& k) const;

  // y [m, n] (or [m, n / 2] with swiglu) = a [m, k] * the weights. encoded_a: a in the encoding of nvfp4_terms.h, or null.
  template <typename T>
  Status Multiply(OpKernelContext* context, const Operands& operands, const void* a, const Tensor* encoded_a, void* y,
                  int m, int n, int k) const;

  // Whether A is multiplied as a sum of `terms_` NVFP4 values.
  bool UsesTerms(const Operands& operands, const void* a, int m, int n, int k) const;
  // encoded_a when it fits the product. Models may hand over an encoding only for some row counts.
  const void* EncodedInput(const Tensor* encoded_a, int m, int k) const;

  int64_t block_size_;
  int64_t input_terms_{1};
  int terms_{3};
  bool swiglu_{false};
  // The codes of B are in the order that the decode kernel reads (see the operator schema).
  bool weight_prepacked_{false};
  bool w4a4_prefill_{false};
  int sm_{0};
  // Weights the dequantized GEMM dequantizes at a time; ORT_FP4_DEQUANT_SLICE_ELEMENTS lowers it for tests.
  int64_t dequant_slice_elements_{int64_t{64} << 20};

 private:
  // Prompt products on the FP4 tensor cores, with activations quantized to NVFP4.
  template <typename T>
  Status MultiplyW4A4(OpKernelContext* context, const Operands& operands, const void* a, void* y, int m, int n,
                      int k) const;
};

class MatMulBlockQuantizedFp4Weight final : public NvFp4Product {
 public:
  explicit MatMulBlockQuantizedFp4Weight(const OpKernelInfo& info);
  Status ComputeInternal(OpKernelContext* context) const override;

 private:
  template <typename T>
  Status ComputeImpl(OpKernelContext* context) const;

  bool constant_weights_{false};
  bool constant_input_scale_{false};
};

// The gate and up projection with SwiGLU and the down projection of an MLP. For few rows on SM 12.x the second one starts
// on the parts of the product that are there.
class GatedMlpBlockQuantizedFp4Weight final : public NvFp4Product {
 public:
  explicit GatedMlpBlockQuantizedFp4Weight(const OpKernelInfo& info);
  Status ComputeInternal(OpKernelContext* context) const override;

 private:
  template <typename T>
  Status ComputeImpl(OpKernelContext* context) const;
  // The words in which the first projection tells the second one what it has written. Each node and stream has its own: the
  // next user of the same words would clear them while they are read.
  Status ReadyWords(cudaStream_t stream, int words, uint32_t*& ready) const;

  struct Ready {
    cudaStream_t stream;
    int words;
    IAllocatorUniquePtr<uint32_t> data;
  };
  AllocatorPtr allocator_;
  mutable std::mutex ready_mutex_;
  mutable std::vector<Ready> ready_;
  bool constant_weights_{false};
  bool constant_input_scales_{false};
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

// The product for 2 to 64 rows with activations as sums of 2 or 3 NVFP4 values, see nvfp4_terms.h.
struct NvFp4TermsParams {
  const void* a;  // [m, k], FP16 or BF16; not read when `encoded`
  const void* b;
  const void* weight_scale;
  const float* weight_scale_2;
  const float* input_scale;
  void* y;
  void* rows;    // the encoded activations, nvfp4_terms::Bytes(m, k, terms), or GetNvFp4TermsRowBytes() of room for them
  bool encoded;  // `rows` holds them
  int m;
  int n;
  int k;
  int terms;
  bool is_bf16;
  bool swiglu;
};
// The weights, their scales and `input_scale` must be constant: the kernels read them before the kernel in front has finished.
bool IsNvFp4TermsProductSupported(int m, int n, int k, int terms, const void* a, const void* b, const void* weight_scale);
// Activations that this product encodes itself take the unit of each row's block scales from the row's largest magnitude, so
// `input_scale` does not bound them; encoded ones keep the unit their producer used, `input_scale`.
size_t GetNvFp4TermsRowBytes(int m, int k, int terms);
Status LaunchNvFp4TermsProduct(const NvFp4TermsParams& params, cudaStream_t stream);

// Both projections of a gated MLP as one pipeline: gate_up, whose `swiglu` product `down` takes; gate_up.y is not used and
// down.rows is scratch. `ready` holds down.k / 64 words that no other call uses while this one runs. Both products must be
// supported on their own.
bool IsNvFp4GatedMlpSupported(int m, int n, int down_k, int num_sms);
Status LaunchNvFp4GatedMlp(const NvFp4TermsParams& gate_up, const NvFp4TermsParams& down, uint32_t* ready,
                           cudaStream_t stream);

}  // namespace onnxruntime::contrib::cuda
