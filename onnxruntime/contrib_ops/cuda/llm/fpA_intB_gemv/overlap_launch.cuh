// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// Launches of the GEMV kernels that may start while the previous kernel of the stream still runs (programmatic dependent
// launch).
#pragma once

#include <cuda_runtime.h>

#include "contrib_ops/cuda/llm/fpA_intB_gemv/fpA_intB_gemv.h"
#include "core/providers/cuda/cuda_per_device_flag.h"

namespace onnxruntime::llm::kernels::fpA_intB_gemv {

// Whether kKernel can overlap the previous kernel on the current device. The image of exactly this kernel must have sm_90
// code: older code does not wait for the previous kernel.
template <auto kKernel>
bool CanOverlap() {
  static onnxruntime::cuda::CudaPerDeviceFlag can_overlap;
  return can_overlap.Get([](int /*device*/) {
    return OverlapAvailable() && onnxruntime::cuda::KernelImagesAtLeast(90, kKernel);
  });
}

// Launches `kernel` so that it overlaps the previous kernel. False without a launch when the driver rejects that.
template <typename... KernelArgs, typename... Args>
bool TryLaunchOverlapping(void (*kernel)(KernelArgs...), dim3 grid, dim3 block, cudaStream_t stream,
                          const Args&... args) {
  cudaLaunchConfig_t config = {};
  config.gridDim = grid;
  config.blockDim = block;
  config.stream = stream;
  cudaLaunchAttribute attribute[1];
  attribute[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attribute[0].val.programmaticStreamSerializationAllowed = 1;
  config.attrs = attribute;
  config.numAttrs = 1;
  if (cudaLaunchKernelEx(&config, kernel, args...) != cudaSuccess) {
    static_cast<void>(cudaGetLastError());
    return false;
  }
  return true;
}

// Launches `kernel`, overlapping the previous kernel if `overlap` is set, which requires CanOverlap. Clears `overlap` if
// only a plain launch succeeds.
template <typename... KernelArgs, typename... Args>
cudaError_t LaunchGemvKernel(bool& overlap, void (*kernel)(KernelArgs...), dim3 grid, dim3 block, cudaStream_t stream,
                             const Args&... args) {
  overlap = overlap && TryLaunchOverlapping(kernel, grid, block, stream, args...);
  if (overlap) {
    return cudaSuccess;
  }
  kernel<<<grid, block, 0, stream>>>(args...);
  return cudaGetLastError();
}

}  // namespace onnxruntime::llm::kernels::fpA_intB_gemv
