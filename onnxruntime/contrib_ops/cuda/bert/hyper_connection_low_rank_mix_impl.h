// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <cstddef>
#include <cstdint>

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include "core/common/status.h"

namespace onnxruntime::contrib::cuda {

struct HyperConnectionLowRankMixConfig {
  int64_t rows = 0;
  int branches = 0;  // C
  int hidden = 0;    // H, width of one branch; the streams have C * H features
  int rank = 0;      // R, width of the low-rank bottleneck
  float epsilon = 1e-5f;
  float reduction_scale = 1.0f;
  float silu_alpha = 1.0f;
  float gate_div = 1.0f;
  float gate_mul = 1.0f;
  bool require_tc8 = false;
  // ORT_HC8_NONCLUSTER: run hc8 decode on the non-cluster Tc8Hc8 kernels even where the cluster kernels can run.
  bool hc8_noncluster = false;
};

template <typename T>
struct HyperConnectionLowRankMixTensors {
  const T* streams = nullptr;
  const T* norm_scale = nullptr;
  const T* down_weight = nullptr;
  const T* up_weight = nullptr;
  const int8_t* down_q8 = nullptr;
  const void* down_scale_f16 = nullptr;
  const int8_t* up_q8 = nullptr;
  const void* up_scale_f16 = nullptr;
  const T* inject_weight = nullptr;
  const T* prev_block_output = nullptr;  // prologue inputs; both null or both non-null
  const T* prev_post_gate = nullptr;
  T* pre_output = nullptr;
  T* post_gate = nullptr;
  T* streams_out = nullptr;  // optional on the unfused path; required on the fused path when the prologue is present
  // The kernels that wrote streams and prev_post_gate have finished when the first kernel launched for this call
  // starts.
  bool prologue_is_written = false;
};

template <typename T>
Status QuantizeHyperConnectionHc8AlongRows(cudaStream_t stream, const T* src, int64_t rows, int64_t cols,
                                           int8_t* dst_q8, void* dst_scale_f16);

template <typename T>
Status DequantizeHyperConnectionHc8AlongRows(cudaStream_t stream, const int8_t* src_q8, const void* src_scale_f16,
                                             int64_t rows, int64_t cols, T* dst);

// Rows up to this value use the two-kernel fused path; larger inputs use the cuBLAS based path.
constexpr int64_t kHyperConnectionLowRankMixMaxFusedRows = 8;
constexpr int64_t kHyperConnectionLowRankMixMaxGroupedRows = 64;

// True when the fused two-kernel path supports this problem on the given device.
template <typename T>
bool CanUseFusedHyperConnectionLowRankMix(const cudaDeviceProp& device_prop,
                                          const HyperConnectionLowRankMixConfig& config);

// True when the fused kernels also support hc8 (prepacked INT8) weights for this problem. With hc8 weights the
// 16-bit weights are released, so a problem the fused hc8 kernels cannot run takes the unfused path, which
// dequantizes them.
bool CanUseFusedHyperConnectionLowRankMixHc8(const HyperConnectionLowRankMixConfig& config);

// Number of float elements of scratch memory the fused path needs.
size_t HyperConnectionLowRankMixFusedScratchElements(const HyperConnectionLowRankMixConfig& config);

// Programmatic dependent launch is enabled on sm_90+ only when the weight inputs are constant initializers.
template <typename T>
Status LaunchHyperConnectionLowRankMixFused(const cudaDeviceProp& device_prop, cudaStream_t stream,
                                            const HyperConnectionLowRankMixConfig& config,
                                            const HyperConnectionLowRankMixTensors<T>& tensors,
                                            float* scratch, bool weights_are_constant = false);

// The hc8 kernels of the fused path over groups of eight rows, for 9 to 64 rows on sm_90+: the verify steps of several requests.
// `tensors` must have streams_out when there is a prologue. The scratch memory is in floats and 16-byte aligned.
bool CanUseGroupedHyperConnectionLowRankMix(const cudaDeviceProp& device_prop, const HyperConnectionLowRankMixConfig& config,
                                            const HyperConnectionLowRankMixTensors<__nv_bfloat16>& tensors);
size_t HyperConnectionLowRankMixGroupedScratchElements(const HyperConnectionLowRankMixConfig& config);
Status LaunchHyperConnectionLowRankMixGrouped(cudaStream_t stream, const HyperConnectionLowRankMixConfig& config,
                                              const HyperConnectionLowRankMixTensors<__nv_bfloat16>& tensors, float* scratch,
                                              bool weights_are_constant);

// General path built from cuBLAS GEMMs and elementwise kernels. Scratch buffers (in elements of T):
// hn [rows, C * H], down [rows, R], up [rows, C * H].
template <typename T>
Status LaunchHyperConnectionLowRankMixUnfused(cublasHandle_t cublas, cudaStream_t stream,
                                              const HyperConnectionLowRankMixConfig& config,
                                              const HyperConnectionLowRankMixTensors<T>& tensors,
                                              T* hn, T* down, T* up);

// Fused INT8 Tensor-Core (m16n8k32) hc8 up + PreMix + InjectPostGate prefill path (eliminates BF16 up DRAM traffic).
size_t HyperConnectionLowRankMixFusedHc8UpScratchBytes(const HyperConnectionLowRankMixConfig& config);

// True when the loaded kernel image for the current device contains the SM80+ (INT8 m16n8k32) implementation of the
// fused hc8 up kernel. Cached per device.
bool HyperConnectionFusedHc8UpKernelImageReady();

template <typename T>
Status LaunchHyperConnectionLowRankMixFusedHc8Up(cudaStream_t stream,
                                                 const HyperConnectionLowRankMixConfig& config,
                                                 const HyperConnectionLowRankMixTensors<T>& tensors,
                                                 const T* hn, const T* down, uint8_t* scratch);

// Full W8A8 INT8 Tensor-Core hc8 prefill path: fused post-mix + RMSNorm + per-row INT8 quantization of the
// normalized streams, W8A8 cuBLAS down GEMM, fused dequant + ScaledSiLU + INT8 quantization, and the deterministic
// fused hc8 up + PreMix + InjectPostGate on the INT8 normalized streams. Rows run in bounded chunks; rows with
// non-finite normalized streams are recomputed exactly from the inputs.
size_t HyperConnectionLowRankMixFusedHc8W8A8ScratchBytes(const HyperConnectionLowRankMixConfig& config);

template <typename T>
Status LaunchHyperConnectionLowRankMixFusedHc8W8A8(cublasHandle_t cublas, cudaStream_t stream,
                                                   const HyperConnectionLowRankMixConfig& config,
                                                   const HyperConnectionLowRankMixTensors<T>& tensors,
                                                   uint8_t* scratch);

}  // namespace onnxruntime::contrib::cuda
