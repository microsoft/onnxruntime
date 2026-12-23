// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// Programmatic dependent launch (PDL) for chains of small dense kernels.
//
// A kernel launched with LaunchKernelPdl may start while its predecessor in the stream is still running. It must call
// PdlWait() before it reads anything the predecessor (or an earlier kernel) wrote and before it writes any buffer, and
// may read constants (weights) before that. PdlWait() returns once every prerequisite grid has completed and its
// writes are visible. Since each PDL kernel waits for its own predecessor before it completes, the dependency stays
// transitive along the stream. PdlLaunchDependents() lets the successor's blocks launch early; both are no-ops for a
// plain launch and on devices below SM90.
//
// ORT_DENSE_PDL=0 turns the PDL launches off (plain launches, identical results).

#pragma once

#include <cuda_runtime.h>

#include <cstdlib>
#include <utility>

#include "core/providers/cuda/cuda_per_device_flag.h"

namespace onnxruntime {
namespace cuda {

__device__ __forceinline__ void PdlWait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ void PdlLaunchDependents() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

// Read with std::getenv rather than env_var_utils.h: this header is included by translation units on both sides of the
// shared-provider boundary, and env_var_utils.h would pull in the core logging types ahead of provider_api.h.
inline bool DensePdlEnabled() {
  static const bool enabled = [] {
    const char* value = std::getenv("ORT_DENSE_PDL");
    return value == nullptr || std::atoi(value) != 0;
  }();
  return enabled;
}

// Launches `kernel` with programmatic stream serialization when enabled and the kernel image targets SM90+ (so it
// contains griddepcontrol.wait); otherwise, or if the driver rejects the attribute, with a plain launch.
// `image_flag` caches the per-device check; use one static flag per call site.
template <typename... KernelArgs, typename... Args>
cudaError_t LaunchKernelPdl(CudaPerDeviceFlag& image_flag, void (*kernel)(KernelArgs...), dim3 grid, dim3 block,
                            size_t shared_bytes, cudaStream_t stream, Args&&... args) {
  if (DensePdlEnabled() && image_flag.Get([kernel](int device) { return DeviceRunsSm90Kernels(device, kernel); })) {
    cudaLaunchConfig_t config = {};
    config.gridDim = grid;
    config.blockDim = block;
    config.dynamicSmemBytes = shared_bytes;
    config.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    config.attrs = attr;
    config.numAttrs = 1;
    const cudaError_t err = cudaLaunchKernelEx(&config, kernel, std::forward<Args>(args)...);
    if (err == cudaSuccess) {
      return err;
    }
    static_cast<void>(cudaGetLastError());
  }
  kernel<<<grid, block, shared_bytes, stream>>>(std::forward<Args>(args)...);
  return cudaGetLastError();
}

// LaunchKernelPdl if `overlap` is set, else a plain launch. For kernels that may overlap their predecessor only in some
// launches, for example because an earlier kernel can write what they read before PdlWait().
template <typename... KernelArgs, typename... Args>
cudaError_t LaunchKernelPdlIf(bool overlap, CudaPerDeviceFlag& image_flag, void (*kernel)(KernelArgs...), dim3 grid,
                              dim3 block, size_t shared_bytes, cudaStream_t stream, Args&&... args) {
  if (overlap) {
    return LaunchKernelPdl(image_flag, kernel, grid, block, shared_bytes, stream, std::forward<Args>(args)...);
  }
  kernel<<<grid, block, shared_bytes, stream>>>(std::forward<Args>(args)...);
  return cudaGetLastError();
}

}  // namespace cuda
}  // namespace onnxruntime
