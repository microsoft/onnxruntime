// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <atomic>
#include <mutex>

#include "core/providers/cuda/cuda_kernel.h"
#include "core/providers/cuda/math/gemm_auto_tuner.h"
#include "core/providers/cpu/math/matmul_helper.h"

namespace onnxruntime {
namespace cuda {

// Resolves the fp16/bf16 small-M kernel policy from ORT_ENABLE_SMALL_N_GEMV, the session config
// ep.cuda.enable_gemm_auto_tune and ORT_CUDA_GEMM_AUTO_TUNE. The default is cuBLAS.
GemmDispatchPolicy GetGemmDispatchPolicy(const OpKernelInfo& info);
bool GetGemmGraphReplayTuning(const OpKernelInfo& info);
// Whether the small-M cluster GEMV is enabled (kSmallMClusterGemvConfig, else kSmallMClusterGemvEnvVar; default off).
bool GetSmallMClusterGemvEnabled(const OpKernelInfo& info);

template <typename T>
class MatMul final : public CudaKernel {
  using Base = CudaKernel;

 public:
  MatMul(const OpKernelInfo& info)
      : CudaKernel(info),
        alpha_{info.GetAttrOrDefault<float>("alpha", 1.0f)},
        trans_A_{info.GetAttrOrDefault<int64_t>("transA", 0) != 0},
        trans_B_{info.GetAttrOrDefault<int64_t>("transB", 0) != 0},
        trans_batch_a_{info.GetAttrOrDefault<int64_t>("transBatchA", 0) != 0},
        trans_batch_b_{info.GetAttrOrDefault<int64_t>("transBatchB", 0) != 0},
        gemm_policy_{GetGemmDispatchPolicy(info)},
        graph_replay_tuning_{GetGemmGraphReplayTuning(info)},
        small_m_cluster_gemv_{GetSmallMClusterGemvEnabled(info)} {
    const Tensor* constant_b = nullptr;
    b_is_constant_ = info.TryGetConstantInput(1, &constant_b);
  }

  Status ComputeInternal(OpKernelContext* context) const override;
  Status ComputeDefault(OpKernelContext* context, MatMulComputeHelper& helper) const;

 private:
  // Picks cuBLAS (`run_cublas`) or one of the eligible `candidates` (GemmKernelBit mask) for a single GEMM.
  template <typename RunCublas>
  Status SelectGemmKernel(OpKernelContext* ctx, const void* a, const void* b, void* c, int m, int n, int k,
                          uint8_t candidates, const RunCublas& run_cublas, GemmKernel& selected) const;
  Status RunGemmKernel(OpKernelContext* ctx, GemmKernel kernel, const void* a, const void* b, void* c, int m, int n,
                       int k) const;

  const float alpha_;
  const bool trans_A_;
  const bool trans_B_;
  const bool trans_batch_a_;
  const bool trans_batch_b_;
  const GemmDispatchPolicy gemm_policy_;
  const bool graph_replay_tuning_;
  const bool small_m_cluster_gemv_;
  // Set when a small-M cluster launch failed (a cluster that cannot be scheduled, for example under MPS); cuBLAS is
  // used from then on.
  mutable std::atomic<bool> small_m_cluster_failed_{false};
  bool b_is_constant_{false};
  mutable std::once_flag tinygemm2_init_flag_;
  mutable bool tinygemm2_supported_{false};
};

template <typename T>
Status FuncMatMul(
    // Use OpKernel and do a pointer cast to unify functional calls with other eps.
    // TODO: remove CudaKernel and OpKernelContext.
    const CudaKernel* cuda_kernel,
    // Do NOT use ctx to access inputs and outputs.
    // Inputs and outputs are passed in as function arguments.
    OpKernelContext* ctx,
    const Tensor* A,
    const Tensor* B,
    float alpha,
    bool trans_A,
    bool trans_B,
    bool trans_batch_A,
    bool trans_batch_B,
    Tensor* Y);

}  // namespace cuda
}  // namespace onnxruntime
