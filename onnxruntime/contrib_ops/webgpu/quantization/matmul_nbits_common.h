// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <cstdint>

namespace onnxruntime {
class Tensor;

namespace webgpu {
class ComputeContext;
}  // namespace webgpu
}  // namespace onnxruntime

namespace onnxruntime {
namespace contrib {
namespace webgpu {

inline constexpr uint32_t kMinMForTileOptimization = 4u;
inline constexpr uint32_t kSmallMMaxM = 8u;
inline constexpr uint32_t kMinMForLongPrefill = 256u;

inline constexpr bool IsShortPrefillM(uint32_t m) {
  return m > kMinMForTileOptimization && m < kMinMForLongPrefill;
}

/// Returns true when the default WebGPU device supports the DP4A kernel path
/// (Subgroups feature present and non-Apple vendor).
/// \p context_id is the WebGpuContext slot (0 for the default context).
bool HasDP4ADeviceSupport(int context_id = 0);

}  // namespace webgpu
}  // namespace contrib
}  // namespace onnxruntime
