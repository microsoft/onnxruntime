// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <cstddef>
#include <cstdint>

#include "contrib_ops/cuda/quantization/matmul_packed.h"

namespace onnxruntime {
namespace contrib {
namespace cuda {
namespace matmul_packed_ptq1 {

bool GetPtq1FastWorkspaceBytes(const MatMulPackedParams& params, int64_t m, size_t& workspace_bytes);

// True when the PTQ1_0 fast path for this M can apply the input FastWalshHadamard (block 1024) in its quantizer.
bool CanFuseInputHadamard(const MatMulPackedParams& params, int64_t block_size, int64_t m);

bool CanUseQ4_0TcGemv(const MatMulPackedParams& params, int64_t m);

Status LaunchMatMulPackedPtq1OrQ4Fast(
    cudaStream_t stream,
    bool is_bf16,
    const void* a,
    const MatMulPackedParams& params,
    void* scratch_w,
    void* y,
    int m);

}  // namespace matmul_packed_ptq1
}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
