// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <cuda_runtime.h>

#include <array>
#include <atomic>
#include <cstdint>

namespace onnxruntime {
namespace cuda {

// A yes/no property of each CUDA device, such as whether the image of a kernel loaded there has sm_90 code, computed
// on first use per device. A process can drive GPUs of different architectures, so one process-wide answer would be
// wrong on the other devices. Use it as a function-local static.
class CudaPerDeviceFlag {
 public:
  // probe(device) for the current device, evaluated on its first use there. Concurrent first uses may both probe, so
  // the probe must give the same answer each time. False when the current device cannot be determined.
  template <typename Probe>
  bool Get(const Probe& probe) {
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess) {
      static_cast<void>(cudaGetLastError());
      return false;
    }
    if (device < 0 || device >= kMaxDevices) return false;
    int8_t state = states_[device].load(std::memory_order_acquire);
    if (state == 0) {
      state = probe(device) ? 1 : -1;
      states_[device].store(state, std::memory_order_release);
    }
    return state > 0;
  }

 private:
  static constexpr int kMaxDevices = 64;
  std::array<std::atomic<int8_t>, kMaxDevices> states_{};  // 0 = not probed yet, 1 = yes, -1 = no
};

// Whether the image loaded on the current device for each of `kernels` has code for at least `min_ptx_version` (for
// example 80 for sm_80). A lower ptxVersion means the body is what the build compiled for older architectures
// (typically an empty stub), whether the image is SASS for an older device or a JIT of older PTX. Clears the error of a
// failed query.
template <typename... Kernels>
bool KernelImagesAtLeast(int min_ptx_version, Kernels... kernels) {
  const auto image_ok = [min_ptx_version](auto kernel) {
    cudaFuncAttributes attributes{};
    return cudaFuncGetAttributes(&attributes, kernel) == cudaSuccess && attributes.ptxVersion >= min_ptx_version;
  };
  const bool ok = (image_ok(kernels) && ...);
  if (!ok) static_cast<void>(cudaGetLastError());
  return ok;
}

// Whether `device`, which must be the current device, is sm_90+ and its images of `kernels` have sm_90+ code.
template <typename... Kernels>
bool DeviceRunsSm90Kernels(int device, Kernels... kernels) {
  int major = 0;
  if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess) {
    static_cast<void>(cudaGetLastError());
    return false;
  }
  return major >= 9 && KernelImagesAtLeast(90, kernels...);
}

}  // namespace cuda
}  // namespace onnxruntime
