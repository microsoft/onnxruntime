// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

// Narrow bridge between the two translation units of the MatMulNBits workspace pilot's end-to-end
// test (Phase-A memory roadmap, issue microsoft/onnxruntime#29775):
//   - matmul_nbits_workspace_test.cc       : compiled with the CUDA-provider (shared-provider bridge)
//                                            headers; it knows the concrete MatMulNBits<T> type and
//                                            defines the probe below.
//   - matmul_nbits_e2e_workspace_test.cc   : compiled with the core framework headers (InferenceSession,
//                                            SessionState); it runs a real session and calls the probe.
// The two header worlds redefine the same logging macros and therefore cannot be mixed in a single
// translation unit, so this header intentionally pulls in NEITHER of them: it only forward-declares
// onnxruntime::OpKernel and uses size_t.

#include <cstddef>

namespace onnxruntime {
class OpKernel;

namespace test {

// Returns the workspace size (bytes) the fpA_intB CUTLASS runner requested on the most recent
// ComputeInternal() call of the given kernel, via MatMulNBits<MLFloat16>::LastComputeWorkspaceBytes().
// The caller MUST guarantee that `kernel` is a fp16 (MLFloat16) MatMulNBits kernel instance; the
// implementation performs a fixed-offset static_cast (MatMulNBits is single, non-virtual inheritance
// from OpKernel). See the definition in matmul_nbits_workspace_test.cc.
size_t GetMatMulNBitsLastComputeWorkspaceBytes(const OpKernel* kernel);

// A symmetric MatMulNBits node of block size 32 in the SM80 weight layout, and the device it runs on.
struct TacticProfilerProblem {
  bool bf16 = false;
  int bits = 8;
  int n = 0;
  int k = 0;
  int device_sm = 0;
  size_t l2_cache_bytes = 0;
  bool tensor_core_gemv = true;
};

// Returns the scratch size (bytes) that the tactic profiler of the node allocates to time M bucket `m`.
size_t GetTacticProfilerScratchBytes(const TacticProfilerProblem& problem, int m);

// contrib::cuda::HasFusedW8A8Kernel: whether the provider has the SM 12.x kernel of the W8A8 route for the device.
bool HasFusedW8A8Kernel(int device_id, int device_sm);

}  // namespace test
}  // namespace onnxruntime
