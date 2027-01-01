// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include "core/providers/cuda/cuda_common.h"

namespace onnxruntime {
namespace contrib {
namespace cuda {

// True when the single-kernel tensor-core path can run this call on the current device: a supported shape (rows <= 8,
// k > 0), operands aligned for its vector loads (W to 16 bytes, X to 4 bytes; a tensor can be a view at any 2-byte
// offset into a larger buffer), and a kernel image compiled for sm_90+. A build with only older PTX still loads on an
// sm_90 device through PTX JIT, but its kernel body is empty there.
bool RouterGateUpProjUsesFusedKernel(int sm_major, int64_t rows, int64_t k, int64_t router, int64_t inter,
                                     const void* x, const void* w);

Status PackRouterGateUpShexpQ8(cudaStream_t stream, bool is_bf16, const void* w_src, int64_t k, int64_t n,
                               int64_t router, void* w_router_dst, int8_t* w_shexp_q8_dst, void* s_shexp_f16_dst);

Status UnpackRouterGateUpShexpQ8(cudaStream_t stream, bool is_bf16, const void* w_router_src,
                                 const int8_t* w_shexp_q8_src, const void* s_shexp_f16_src,
                                 int64_t k, int64_t n, int64_t router, void* w_full_dst);

// Clusters of the fused kernel for K = `k` that fit on the current device at once, or 0 if this is not known. `k` must
// be one that RouterGateUpProjUsesFusedKernel accepts.
int RouterGateUpProjResidentUnits(bool is_bf16, int64_t k);

// Fused path: requires RouterGateUpProjUsesFusedKernel. Pointers are bfloat16 or float16 data (`is_bf16`). With
// `resident_units` from RouterGateUpProjResidentUnits, running clusters request the Q8 weights of waiting ones.
Status LaunchRouterGateUpProjFused(cudaStream_t stream, int resident_units, bool use_pdl, bool is_bf16, const void* x,
                                   const void* w, void* router_out, void* act_out, int64_t rows, int64_t k, int64_t n,
                                   int64_t router, int64_t inter, float limit, float alpha, float beta,
                                   const int8_t* w_shexp_q8 = nullptr, const void* s_shexp_f16 = nullptr,
                                   float* sm80_partials = nullptr, unsigned int* sm80_counters = nullptr);

// Generic path: y = x * w into `scratch` ([rows, n]) with cuBLAS, then a split + activation kernel. For k == 0 the
// projection is all zeros, as in MatMul, and only the activation runs.
Status LaunchRouterGateUpProjGeneric(cublasHandle_t cublas, cudaStream_t stream, bool is_bf16, const void* x,
                                     const void* w, void* scratch, void* router_out, void* act_out, int64_t rows,
                                     int64_t k, int64_t n, int64_t router, int64_t inter, float limit, float alpha,
                                     float beta);

// SM120+ hybrid prefill path for prepacked shexp Q8 weights: computes exact BF16/FP16 router logits directly into
// router_out and runs the shared-expert gate+up projection on W8A8 INT8 Tensor Cores with fused dequant + SwiGLU.
size_t RouterGateUpProjShexpW8A8ScratchBytes(int64_t rows, int64_t k, int64_t inter);

Status LaunchRouterGateUpProjShexpW8A8(cublasHandle_t cublas, cudaStream_t stream, bool is_bf16, const void* x,
                                       const void* w_router, const int8_t* w_shexp_q8, const void* s_shexp_f16,
                                       uint8_t* scratch, void* router_out, void* act_out, int64_t rows, int64_t k,
                                       int64_t router, int64_t inter, float limit, float alpha, float beta);

}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
