// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <memory>
#include <mutex>

#include "core/providers/cuda/cuda_kernel.h"
#include "contrib_ops/cuda/cuda_session_options.h"
#include "contrib_ops/cuda/utils/per_thread_side_lanes.h"
#include "contrib_ops/cpu/bert/dynamic_sparse_attention_helper.h"
#include "contrib_ops/cuda/bert/dynamic_sparse_attention_impl.h"

namespace onnxruntime {
namespace contrib {
namespace cuda {

struct DsaKvHotCacheState;
struct DsaCptcDenseCacheState;

template <typename T>
class DynamicSparseAttention final : public onnxruntime::cuda::CudaKernel {
 public:
  explicit DynamicSparseAttention(const OpKernelInfo& info);
  ~DynamicSparseAttention() override;
  Status ComputeInternal(OpKernelContext* context) const override;

 private:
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
  int kv_hot_cache_tokens_;
  bool kv_stream_log_;
  DsaDynamicKvMode dynamic_kv_mode_{DsaDynamicKvMode::kNone};
  int32_t expected_k_storage_type_{0};
  int32_t expected_v_storage_type_{0};
  DynamicSparseAttentionMode attention_mode_;
  DynamicSparseAttentionKvSource selected_kv_source_;
  bool validation_side_stream_;
  // Side streams for the input validation in captured graphs (see ComputeInternal).
  mutable PerThreadCudaSideLanes validation_lanes_;
  mutable std::mutex hot_cache_mutex_;
  mutable std::unique_ptr<DsaKvHotCacheState> hot_cache_state_;
  mutable std::unique_ptr<DsaCptcDenseCacheState> cptc_dense_state_;
};

}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
