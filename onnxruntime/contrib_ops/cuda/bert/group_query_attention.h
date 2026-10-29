// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <atomic>
#include <memory>
#include <mutex>
#include "core/framework/kernel_dispatch_policy.h"
#include "core/providers/cuda/cuda_kernel.h"
#include "contrib_ops/cuda/bert/group_query_attention_impl.h"
#include "contrib_ops/cuda/bert/group_query_attention_workspace_bounds.h"
#include "contrib_ops/cuda/bert/attention_kernel_options.h"
#include "contrib_ops/cpu/bert/attention_common.h"

namespace onnxruntime {
namespace contrib {
namespace cuda {

using namespace onnxruntime::cuda;

template <typename T, typename U>
class GroupQueryAttention final : public CudaKernel {
 public:
  GroupQueryAttention(const OpKernelInfo& info);
  Status ComputeInternal(OpKernelContext* context) const override;

  Status PrePack(const Tensor& tensor, int input_idx, AllocatorPtr alloc,
                 bool& is_packed, PrePackedWeights* prepacked_weights) override;

#if !defined(USE_CUDA_MINIMAL) && !defined(DISABLE_CONTRIB_OPS) && !defined(BUILD_CUDA_EP_AS_PLUGIN)
  Status DeclareWorkspaceRequirements(
      gsl::span<const WorkspaceInputShape> input_shapes,
      InlinedVector<WorkspaceRequirement>& requirements) const override;
#endif

 protected:
  int num_heads_;     // number of attention heads
  int kv_num_heads_;  // different for k and v for group query attention
  int local_window_size_;
  // sliding_window_cache attribute: past/present KV buffers are window-sized and the kernel uses
  // cache-relative indexing with shift compaction. Requires local_window_size_ > 0.
  bool sliding_window_cache_;
  bool is_unidirectional_;
  bool is_past_bsnh_;
  bool do_rotary_;
  bool rotary_interleaved_;
  bool use_smooth_softmax_;
  float q_norm_epsilon_;
  float k_norm_epsilon_;
  float scale_;
  float softcap_;
  bool disable_flash_attention_;
  bool disable_memory_efficient_attention_;
  bool disable_flash_decode_;
  bool enable_xqa_;                         // True when ORT_ENABLE_XQA != 0 (default: on) and T is fp16/bf16.
  bool enable_cudnn_flash_attention_;       // cuDNN SDPA explicitly enabled (env / sdpa_kernel)
  bool auto_enable_cudnn_flash_attention_;  // auto-prefer cuDNN SDPA on SM>=90 when no explicit kernel pinned
  int cudnn_max_query_length_ = 0;

  KVQuantizationType k_quant_type_;
  KVQuantizationType v_quant_type_;
  int kv_cache_bit_width_;
#if !defined(USE_CUDA_MINIMAL) && !defined(DISABLE_CONTRIB_OPS) && !defined(BUILD_CUDA_EP_AS_PLUGIN)
  int64_t max_total_sequence_length_ = 0;
#endif
  KernelDispatchPolicy dispatch_policy_ = KernelDispatchPolicy::Auto;
  // Construction and post-PrePack declaration finish before any Run. Relaxed
  // atomics do not publish a coherent three-phase snapshot; concurrent
  // re-declaration with Run is unsupported.
  mutable std::atomic<uint32_t> committed_prefill_backends_{
      static_cast<uint32_t>(GetGQAReachableBackendsForPhase(
          kAllGQAReachableBackends, GQAExecutionPhase::Prefill))};
  mutable std::atomic<uint32_t> committed_decode_backends_{
      static_cast<uint32_t>(GetGQAReachableBackendsForPhase(
          kAllGQAReachableBackends, GQAExecutionPhase::Decode))};
  mutable std::atomic<uint32_t> committed_chunked_prefill_backends_{
      static_cast<uint32_t>(GetGQAReachableBackendsForPhase(
          kAllGQAReachableBackends, GQAExecutionPhase::ChunkedPrefill))};

  void StoreCommittedBackends(
      const GQACommittedBackends& committed_backends) const noexcept {
    committed_prefill_backends_.store(
        static_cast<uint32_t>(committed_backends.prefill),
        std::memory_order_relaxed);
    committed_decode_backends_.store(
        static_cast<uint32_t>(committed_backends.decode),
        std::memory_order_relaxed);
    committed_chunked_prefill_backends_.store(
        static_cast<uint32_t>(committed_backends.chunked_prefill),
        std::memory_order_relaxed);
  }

  GQAReachableBackend GetGQAPermittedBackends(
      GQAExecutionPhase phase) const noexcept {
    uint32_t committed = 0;
    switch (phase) {
      case GQAExecutionPhase::Prefill:
        committed =
            committed_prefill_backends_.load(std::memory_order_relaxed);
        break;
      case GQAExecutionPhase::Decode:
        committed =
            committed_decode_backends_.load(std::memory_order_relaxed);
        break;
      case GQAExecutionPhase::ChunkedPrefill:
        committed =
            committed_chunked_prefill_backends_.load(std::memory_order_relaxed);
        break;
    }
    return static_cast<GQAReachableBackend>(committed);
  }

  bool IsGQABackendPermitted(
      GQAExecutionPhase phase,
      GQAReachableBackend backend) const noexcept {
    return HasGQAReachableBackend(GetGQAPermittedBackends(phase), backend);
  }

  static constexpr int kZerosCount = 256;  // In prompt case we create a zero buffer of size 256 for seqlen (assume batch_size <= 256)
  IAllocatorUniquePtr<int> zeros_;
  // Split decode path (see group_query_attention_split_decode.h). Its partials and counters persist
  // across runs (the counters must start at zero, and allocating during CUDA graph capture is not
  // allowed), so they live on the kernel and only grow, which happens in the warm-up runs.
  bool enable_split_decode_ = false;
  mutable std::mutex split_decode_mutex_;
  mutable IAllocatorUniquePtr<void> split_decode_partials_;
  mutable IAllocatorUniquePtr<void> split_decode_counters_;
  mutable size_t split_decode_partials_bytes_ = 0;
  mutable size_t split_decode_counters_bytes_ = 0;
  // FP32 head_sink cached in PrePack for the XQA path (empty when head_sink is not a constant initializer).
  IAllocatorUniquePtr<float> xqa_head_sink_;
  int xqa_head_sink_count_ = 0;  // Number of elements in xqa_head_sink_ (0 when not prepacked).
  // Cached result of the XQA shared-memory fit check for this node (-1 unknown, 0 does not fit,
  // 1 fits). head_size and group size are constant for a given GQA node, so the (device-symbol)
  // query is done once and reused to avoid a per-decode-step device->host copy.
  mutable std::atomic<int> xqa_shared_memory_ok_{-1};
  const AttentionKernelOptions* kernel_options_;
};

}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
