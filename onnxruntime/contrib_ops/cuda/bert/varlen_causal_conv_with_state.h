// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include "core/common/common.h"
#include "core/providers/cuda/cuda_kernel.h"

#include <cstdint>
#include <string>

namespace onnxruntime {
namespace contrib {
namespace cuda {

template <typename T>
class VarlenCausalConvWithState final : public onnxruntime::cuda::CudaKernel {
 public:
  VarlenCausalConvWithState(const OpKernelInfo& info);
  Status ComputeInternal(OpKernelContext* context) const override;

 private:
  std::string activation_;
  int state_update_capacity_;
  int dilation_;
  int group_size_;
  int delta_offset_;
  bool delta_group_major_{false};
  bool skip_connection_{false};
  float output_scale_{1.0f};
  int state_slice_offset_{0};
  int total_state_channels_{0};
};

struct VarlenCausalConvExtendedParams {
  const float* weight_f32{nullptr};
  const void* residual{nullptr};
  const void* base_final_state{nullptr};
  const void* base_state_update{nullptr};
  bool delta_group_major{false};
  bool skip_connection{false};
  float output_scale{1.0f};
  int past_state_channels{0};
  int state_slice_offset{0};
  int out_state_channels{0};
  int out_slice_offset{0};
};

// Launches the packed varlen causal-conv recurrence.
//
// input/output hold every sequence's tokens back to back along axis 0. cu_seqlens is a device
// int32 tensor of length (batch_size + 1): sequence r occupies the half-open token range
// [cu_seqlens[r], cu_seqlens[r + 1]). Offset *values* are a trusted producer precondition -- the
// device kernel validates the global endpoints and its local interval before any data access.
// Invalid offsets are contained by returning without data accesses; outputs are unspecified.
template <typename T>
Status LaunchVarlenCausalConvWithStateKernel(
    cudaStream_t stream,
    const T* input,                // [total_tokens, channels]
    const T* weight,               // [channels, 1, kernel_size] (or nullptr when ext->weight_f32 is set)
    const T* bias,                 // [channels] or nullptr
    const T* initial_state,        // [batch_size, state_channels, (kernel_size - 1) * dilation], required
    T* output,                     // [total_tokens, channels]
    T* final_state,                // [batch_size, out_state_channels, (kernel_size - 1) * dilation]
    T* state_update,               // [batch_size, state_update_capacity, out_state_channels] or nullptr
    const int32_t* cu_seqlens,     // [batch_size + 1], device-resident
    const int32_t* capture_count,  // [batch_size] or nullptr
    int batch_size,
    int total_tokens,
    bool all_ones,
    int channels,
    int kernel_size,
    int dilation,
    bool apply_silu,
    int max_threads_per_block,
    int state_update_capacity,
    const T* kernel_delta = nullptr,
    const T* previous_mask = nullptr,
    int projected_taps = 0,
    int groups = 0,
    int group_size = 1,
    int delta_offset = 0,
    const VarlenCausalConvExtendedParams* ext = nullptr,
    const T* pending_state_update = nullptr,    // [batch_size, state_update_capacity, channels] or nullptr
    const int32_t* pending_count = nullptr,     // [batch_size], device-resident, or nullptr
    const int32_t* tree_parent_ids = nullptr);  // [total_tokens], device-resident, or nullptr

}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
