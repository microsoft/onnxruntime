// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include "contrib_ops/cuda/bert/gated_delta_net_plan.h"
#include "core/providers/cuda/cuda_kernel.h"

namespace onnxruntime {
namespace contrib {
namespace cuda {

template <typename T>
class GatedDeltaNetMixer final : public onnxruntime::cuda::CudaKernel {
 public:
  explicit GatedDeltaNetMixer(const OpKernelInfo& info);
  Status ComputeInternal(OpKernelContext* context) const override;

 private:
  // Shapes and the views of the optional inputs: z and beta are either separate inputs or the trailing parts of
  // projected and decay.
  struct Layout {
    int batch = 0;
    int seq_len = 0;
    int num_heads_qk = 0;
    int num_heads_v = 0;
    int head_size_qk = 0;
    int head_size_v = 0;
    int kernel_size = 0;
    int state_length = 0;
    int64_t conv_channels = 0;
    int64_t value_width = 0;
    int64_t projected_width = 0;
    const void* z = nullptr;
    int64_t z_stride = 0;
    const void* beta = nullptr;
    int64_t decay_stride = 0;
    int64_t beta_stride = 0;
    size_t gate_bytes = 0;            // element size of decay and beta
    bool gates_in_input_type = true;  // decay and beta hold T instead of float
    const int64_t* active_rows = nullptr;
    const int32_t* tree_parent_ids = nullptr;  // set when a request may be a tree
    // The convolution history the kernels read: past_conv_state, or a copy of it when present_conv_state overlaps it.
    const void* conv_history = nullptr;
  };

  int64_t CapsuleWidth(const Layout& layout) const {
    return state_update_capacity_ *
           (layout.num_heads_v + static_cast<int64_t>(layout.num_heads_qk) * layout.head_size_qk + layout.value_width);
  }

  Status CheckPendingUpdates(const Tensor* pending_conv, const Tensor* pending_state, const Tensor* conv_update,
                             const Tensor* state_update) const;

  // The precision of the session option or the environment variable.
  Status GetBf16Precision(gated_delta_net::Bf16Precision& precision) const;

  // The recurrence of the composition, as a GatedDeltaNet node with packed QKV input describes it.
  Status GetRecurrenceDescriptor(const Layout& layout, gated_delta_net::Descriptor& desc) const;

  // The composition of CausalConvWithState, GatedDeltaNet and GatedRMSNorm, for the shapes the fused kernels do not
  // serve (prefill chunks, other head sizes, float).
  Status ComputeUnfused(OpKernelContext* context, const Layout& layout) const;

  int state_length_attr_;
  int state_update_capacity_;
  float scale_;
  float epsilon_;
  bool silu_gate_;
  bool transpose_value_heads_;
  bool conv_weight_is_constant_;
  bool conv_bias_is_constant_;
  // GatedDeltaNet settings that also apply to the unfused path.
  gated_delta_net::Engine forced_engine_;
  gated_delta_net::Bf16Precision bf16_precision_;
  bool has_session_bf16_precision_;
  bool fp16_state_guard_;
};

}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
