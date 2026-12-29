// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <cuda_runtime.h>

#include "contrib_ops/cuda/moe/moe_packed.h"

namespace onnxruntime {
namespace contrib {
namespace cuda {

bool MoEPackedCptcPrefillPipeEnabled();
bool MoEPackedExl3PrefillPipeEnabled();

#if defined(USE_TRELLIS)
#if defined(__CUDACC__)
__device__ __forceinline__ float ScaleMoEPackedTrellisOutput(float value, float channel_scale, float expert_scale) {
  const float scaled = value * channel_scale;
  const float abs_expert_scale = fabsf(expert_scale);
  // The expert scale can bring an intermediate that overflowed or underflowed back into range.
  if ((isinf(scaled) && abs_expert_scale < 1.0f) ||
      (abs_expert_scale > 1.0f && fabsf(scaled) < 1.17549435e-38f && value != 0.0f && channel_scale != 0.0f)) {
    return static_cast<float>(static_cast<double>(value) * channel_scale * expert_scale);
  }
  return scaled * expert_scale;
}
#endif

// Native EXL3 and INT8-table CPTC experts. Each expert matrix [N outputs, K inputs] is one slab of N * row_bytes
// bytes: the trellis tiles ((K/16) * (N/16) tiles, k-tile major), then suh (fp16[K]), svh (fp16[N]) and zero
// padding. A matrix computes y = svh * H128(W^T H128(suh * x)) with normalized 128-point Hadamards; K and N are
// multiples of 128.
bool MoEPackedExl3Supported(const MoEPackedParams& params);
bool MoEPackedCptcSupported(const MoEPackedParams& params);
Status GetMoEPackedExl3KernelSupport(int device_id, bool& supported);
Status GetMoEPackedCptcKernelSupport(int device_id, bool& supported);

// FC1 + SwiGLU/SiTU and FC2 over expert tiles of any route count. Dispatches EXL3 or CPTC based on params.gate_type.
template <typename CudaT>
Status LaunchMoEPackedExl3Tiles(
    cudaStream_t stream,
    const CudaT* input,
    const uint8_t* gate_bank,
    const uint8_t* up_bank,
    const uint8_t* down_bank,
    const int* sorted_routes,
    const MoEPackedTile* tiles,
    const int* d_num_tiles,
    int launch_tiles,
    const MoEPackedParams& params,
    CudaT* fc1_out,
    CudaT* fc2_out,
    const uint8_t* const* gate_ptrs = nullptr,
    const uint8_t* const* up_ptrs = nullptr,
    const uint8_t* const* down_ptrs = nullptr,
    bool use_prefill_tiles = false,
    bool use_prefill_64 = false,
    bool use_prefill_128 = false,
    void* prefill_act_ws = nullptr,
    size_t prefill_act_ws_bytes = 0,
    bool fc2_out_scratch = true);

template <typename CudaT>
Status LaunchMoEPackedCptcTiles(
    cudaStream_t stream,
    const CudaT* input,
    const uint8_t* gate_bank,
    const uint8_t* up_bank,
    const uint8_t* down_bank,
    const int* sorted_routes,
    const MoEPackedTile* tiles,
    const int* d_num_tiles,
    int launch_tiles,
    const MoEPackedParams& params,
    CudaT* fc1_out,
    CudaT* fc2_out,
    const uint8_t* const* gate_ptrs = nullptr,
    const uint8_t* const* up_ptrs = nullptr,
    const uint8_t* const* down_ptrs = nullptr,
    bool use_prefill_tiles = false,
    bool use_prefill_64 = false,
    bool use_prefill_128 = false,
    void* prefill_act_ws = nullptr,
    size_t prefill_act_ws_bytes = 0,
    bool fc2_out_scratch = true);
#else
inline bool MoEPackedExl3Supported(const MoEPackedParams&) { return false; }
inline bool MoEPackedCptcSupported(const MoEPackedParams&) { return false; }
inline Status GetMoEPackedExl3KernelSupport(int, bool& supported) {
  supported = false;
  return Status::OK();
}
inline Status GetMoEPackedCptcKernelSupport(int, bool& supported) {
  supported = false;
  return Status::OK();
}
template <typename CudaT>
inline Status LaunchMoEPackedExl3Tiles(
    cudaStream_t, const CudaT*, const uint8_t*, const uint8_t*, const uint8_t*, const int*, const MoEPackedTile*,
    const int*, int, const MoEPackedParams&, CudaT*, CudaT*, const uint8_t* const* = nullptr,
    const uint8_t* const* = nullptr, const uint8_t* const* = nullptr, bool = false, bool = false,
    bool = false, void* = nullptr, size_t = 0, bool = true) {
  return ORT_MAKE_STATUS(ONNXRUNTIME, NOT_IMPLEMENTED, "MoEPacked trellis experts require onnxruntime_USE_TRELLIS=ON");
}
template <typename CudaT>
inline Status LaunchMoEPackedCptcTiles(
    cudaStream_t, const CudaT*, const uint8_t*, const uint8_t*, const uint8_t*, const int*, const MoEPackedTile*,
    const int*, int, const MoEPackedParams&, CudaT*, CudaT*, const uint8_t* const* = nullptr,
    const uint8_t* const* = nullptr, const uint8_t* const* = nullptr, bool = false, bool = false,
    bool = false, void* = nullptr, size_t = 0, bool = true) {
  return ORT_MAKE_STATUS(ONNXRUNTIME, NOT_IMPLEMENTED, "MoEPacked CPTC experts require onnxruntime_USE_TRELLIS=ON");
}
#endif

}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
