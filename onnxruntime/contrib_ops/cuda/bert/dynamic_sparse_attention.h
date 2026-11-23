// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <mutex>

#include "core/providers/cuda/cuda_kernel.h"
#include "contrib_ops/cuda/cuda_session_options.h"
#include "contrib_ops/cpu/bert/dynamic_sparse_attention_helper.h"

namespace onnxruntime {
namespace contrib {
namespace cuda {

template <typename T>
class DynamicSparseAttention final : public onnxruntime::cuda::CudaKernel {
 public:
  explicit DynamicSparseAttention(const OpKernelInfo& info);
  ~DynamicSparseAttention() override;
  Status ComputeInternal(OpKernelContext* context) const override;

 private:
  // Side stream for the input validation in captured graphs (see ComputeInternal).
  struct ValidationLane {
    cudaStream_t side{};
    cudaEvent_t fork{};
    cudaEvent_t join{};
  };
  // The lane once created, which happens outside stream capture; nullptr before that or if creation failed.
  ValidationLane* GetValidationLane(cudaStream_t stream) const;

  int num_heads_;
  int kv_num_heads_;
  int local_window_size_;
  int rotary_offset_;
  float scale_;
  bool has_scale_;
  float qk_norm_epsilon_;
  bool do_rotary_;
  bool rotary_interleaved_;
  bool use_smooth_softmax_;
  bool auxiliary_kv_shared_;
  bool strict_validation_;
  bool prefill_kernel_;
  bool prefill_int8_tc_;
  bool decode_int8_tc_;
  int decode_int8_tc_tiles_per_split_;
  DynamicSparseAttentionMode attention_mode_;
  DynamicSparseAttentionKvSource selected_kv_source_;
  bool validation_side_stream_;
  mutable std::mutex validation_lane_mutex_;
  mutable ValidationLane validation_lane_;
  mutable bool validation_lane_ready_{false};
  mutable bool validation_lane_failed_{false};
};

}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
