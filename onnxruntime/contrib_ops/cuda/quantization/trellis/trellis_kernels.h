// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// Clean-room ORT CUDA interface for 16x16 tail-biting trellis (EXL3 mul1 & INT8-table CPTC) dense decode GEMV,
// grouped GEMV, and prefill GEMM.

#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "core/common/status.h"

namespace onnxruntime {
namespace contrib {
namespace cuda {
namespace trellis {

enum class ElementType : int {
  kFloat32 = 0,
  kBFloat16 = 1,
  kFloat16 = 2,
};

enum class CodebookKind : int {
  kExl3Mul1 = 0,
  kCptcInt8 = 1,
};

inline constexpr int kMaxGemvRows = 32;
inline constexpr int kMaxGroupMembers = 8;
inline constexpr size_t kGemvCounterBytes = 65536;

struct DeviceInfo {
  int sm_count{1};
  int sm_arch{80};  // e.g. 80, 86, 89, 120
};

struct MatrixView {
  const uint8_t* codes{nullptr};  // device pointer, 16-byte aligned, input-tile-major (K/16, N/16, 16*bits)
  const float* pre{nullptr};      // optional device FP32 [K] (suh)
  const float* post{nullptr};     // optional device FP32 [N] (svh)
  int rate_code{0};               // 1..8 integer bpw, 9 = 2.5 bpw, 10 = 3.5 bpw
  int k{0};                       // positive multiple of 128
  int n{0};                       // positive multiple of 16
  bool had_in{false};             // fuse 128-point normalized Sylvester Hadamard on input
  bool had_out{false};            // fuse 128-point normalized Sylvester Hadamard on output (requires N % 128 == 0)
  CodebookKind codebook{CodebookKind::kExl3Mul1};
};

struct EpilogueParams {
  int activation_type{0};  // 0 = none, 1 = relu2, 2 = silu, 3 = softcap
  float softcap{0.0f};
  ElementType act_round_type{ElementType::kFloat16};
};

Status CheckKernelPtxSupport(int device_id, bool& supported);

size_t GetGemvWorkspaceBytes(int k, int n, int rows);

Status LaunchGemv(cudaStream_t stream,
                  const DeviceInfo& dev,
                  const MatrixView& mat,
                  const void* x,
                  ElementType x_type,
                  int64_t x_stride,
                  int rows,
                  void* out,
                  ElementType out_type,
                  int64_t out_stride,
                  const EpilogueParams& epilogue,
                  void* workspace,
                  size_t workspace_bytes);

size_t GetGemvGroupWorkspaceBytes(int count, const MatrixView* mats, int rows);

Status LaunchGemvGroup(cudaStream_t stream,
                       const DeviceInfo& dev,
                       int count,
                       const MatrixView* mats,
                       const void* x,
                       ElementType x_type,
                       int64_t x_stride,
                       int rows,
                       void* const* outs,
                       ElementType out_type,
                       const int64_t* out_strides,
                       void* workspace,
                       size_t workspace_bytes,
                       const EpilogueParams* epilogues = nullptr);

size_t GetGemmWorkspaceBytes(const DeviceInfo& dev, int k, int n, int rows);

Status LaunchGemm(cudaStream_t stream,
                  const DeviceInfo& dev,
                  const MatrixView& mat,
                  const void* x,
                  ElementType x_type,
                  int64_t x_stride,
                  int rows,
                  void* out,
                  ElementType out_type,
                  int64_t out_stride,
                  const EpilogueParams& epilogue,
                  void* workspace,
                  size_t workspace_bytes);

size_t GetCptcGemmWorkspaceBytes(const DeviceInfo& dev, int k, int n, int rows);

Status LaunchCptcGemm(cudaStream_t stream,
                      const DeviceInfo& dev,
                      const MatrixView& mat,
                      const void* x,
                      ElementType x_type,
                      int64_t x_stride,
                      int rows,
                      void* out,
                      ElementType out_type,
                      int64_t out_stride,
                      const EpilogueParams& epilogue,
                      void* workspace,
                      size_t workspace_bytes);

}  // namespace trellis
}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
