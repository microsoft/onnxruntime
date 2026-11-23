// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <mutex>

#include "contrib_ops/cpu/sparse/packed_sparse_attention_indexer_common.h"
#include "contrib_ops/cuda/sparse/packed_sparse_attention_indexer_impl.h"
#include "core/common/common.h"
#include "core/providers/cuda/cuda_kernel.h"

namespace onnxruntime {
namespace contrib {
namespace cuda {

template <typename T, typename TState>
class PackedSparseAttentionIndexer final : public onnxruntime::cuda::CudaKernel {
 public:
  explicit PackedSparseAttentionIndexer(const OpKernelInfo& info);
  ~PackedSparseAttentionIndexer() override;
  Status ComputeInternal(OpKernelContext* context) const override;

 private:
  Status ComputeQsa(OpKernelContext* context) const;
  Status ComputeCsa(OpKernelContext* context, bool state_only = false) const;
  Status ComputeReuse(OpKernelContext* context) const;
  // The side lane of the QSA query rotation, created on the first call outside graph capture; null before that or
  // when creation failed.
  const QsaSideLane* GetRotateLane(cudaStream_t stream) const;

  packed_sparse_attention_indexer::Policy policy_;
  int64_t compress_ratio_;
  int64_t state_capacity_;
  int64_t state_update_capacity_;
  int64_t token_budget_;
  int64_t index_topk_;
  int64_t output_capacity_;
  bool advance_reuse_state_;
  float epsilon_;
  float scale_;
  float head_weight_scale_;
  bool has_scale_;
  bool has_head_weight_scale_;
  // ORT_QSA_ROTATE_SIDE_STREAM=0 keeps the query rotation on the op's stream in captured graphs.
  bool rotate_side_stream_ = true;
  mutable std::mutex rotate_lane_mutex_;
  mutable QsaSideLane rotate_lane_{};
  mutable bool rotate_lane_ready_ = false;
  mutable bool rotate_lane_failed_ = false;
};

}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
