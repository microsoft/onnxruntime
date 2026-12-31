// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
#pragma once

#include <cuda_runtime.h>

#include <utility>

#include "core/providers/cuda/cu_inc/stream_launch_order.h"
#include "core/providers/cuda/cuda_per_device_flag.h"

namespace onnxruntime {
namespace cuda {

// Programmatic dependent launch: a kernel launched with it may start while the previous kernel of the stream still
// runs. Such a kernel may read only data that no kernel still in flight writes (constant weights) before GridWait().
// Both calls are no-ops for plain launches and below sm_90.
__device__ __forceinline__ void GridWait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

// Lets the next kernel start if it is launched with programmatic dependent launch.
__device__ __forceinline__ void GridLaunchDependents() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

// Requests the 128-byte line at `address` for the L2 cache, without waiting for it. Never faults.
__device__ __forceinline__ void PrefetchL2(const void* address) {
  asm volatile("prefetch.global.L2 [%0];" ::"l"(address));
}

// Asks for the largest shared memory share of the on-chip memory. An SM changes that split only while it is idle, so
// kernels that should overlap each other need the same preference. Set once per kernel and device; a failure only costs
// overlap.
template <auto kKernel>
void PreferSharedMemory() {
  static CudaPerDeviceFlag is_set;
  static_cast<void>(is_set.Get([](int /*device*/) {
    const bool ok = cudaFuncSetAttribute(kKernel, cudaFuncAttributePreferredSharedMemoryCarveout,
                                         cudaSharedmemCarveoutMaxShared) == cudaSuccess;
    if (!ok) static_cast<void>(cudaGetLastError());
    return ok;
  }));
}

// Launches `kernel`, with programmatic dependent launch when `programmatic` is set. The caller must have checked that
// the loaded image has sm_90+ code: a kernel without GridWait() would read its inputs too early.
template <typename... KernelArgs, typename... Args>
cudaError_t LaunchKernel(void (*kernel)(KernelArgs...), dim3 grid, dim3 block, cudaStream_t stream, bool programmatic,
                         Args&&... args) {
  cudaLaunchConfig_t config{};
  config.gridDim = grid;
  config.blockDim = block;
  config.stream = stream;
  cudaLaunchAttribute attribute[1]{};
  attribute[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attribute[0].val.programmaticStreamSerializationAllowed = 1;
  config.attrs = attribute;
  if (programmatic) {
    config.numAttrs = 1;
    const cudaError_t status = cudaLaunchKernelEx(&config, kernel, static_cast<KernelArgs>(args)...);
    if (status != cudaErrorInvalidValue && status != cudaErrorNotSupported &&
        status != cudaErrorCallRequiresNewerDriver) {
      return status;
    }
    // An older driver can reject the attribute; a plain launch is always correct.
    static_cast<void>(cudaGetLastError());
  }
  config.numAttrs = 0;
  const cudaError_t status = cudaLaunchKernelEx(&config, kernel, static_cast<KernelArgs>(args)...);
  if (status == cudaSuccess) StreamLaunchOrder::NoteBarrier(stream);
  return status;
}

// Launches a kernel that calls GridWait() before anything else, overlapped with the kernel before it where the device
// and the loaded image support that. A kernel of a microsecond spends much of its time on starting its blocks.
template <auto kKernel, typename... Args>
cudaError_t LaunchOverlapped(dim3 grid, dim3 block, cudaStream_t stream, Args&&... args) {
  static CudaPerDeviceFlag sm90_image;
  const bool overlap = sm90_image.Get([](int device) { return DeviceRunsSm90Kernels(device, kKernel); });
  return LaunchKernel(kKernel, grid, block, stream, overlap, std::forward<Args>(args)...);
}

}  // namespace cuda
}  // namespace onnxruntime
