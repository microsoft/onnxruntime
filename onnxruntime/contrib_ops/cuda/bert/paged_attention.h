// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <atomic>
#include <memory>
#include <mutex>
#include <string>
#include "core/framework/kv_cache_format.h"
#include "core/providers/cuda/cuda_kernel.h"
#include "contrib_ops/cuda/bert/paged_attention_impl.h"
#include "contrib_ops/cuda/bert/paged_attention_kv_format.h"
#include "contrib_ops/cuda/bert/attention_kernel_options.h"

namespace onnxruntime {
namespace contrib {
namespace cuda {

using namespace onnxruntime::cuda;

// T is the activation type (float16 / bfloat16). TK and TV are the paged key/value cache storage
// types, which may differ (e.g. BF16 K / FP16 V, or FP8 K / NVFP4 uint8 V).
template <typename T, typename TK, typename TV = TK>
class PagedAttention final : public CudaKernel {
 public:
  PagedAttention(const OpKernelInfo& info);
  Status ComputeInternal(OpKernelContext* context) const override;

 private:
  // Standard symmetric path (only instantiated when TK == TV).
  Status ComputeStandard(OpKernelContext* context) const;
  // Format-aware path (independent K/V codecs, rotation, per-(token, head)/PER_GROUP).
  Status ComputeKvFormat(OpKernelContext* context) const;

 protected:
  int num_heads_;     // number of attention heads
  int kv_num_heads_;  // different for k and v for group query attention
  int local_window_size_;
  bool is_causal_;
  bool do_rotary_;
  bool rotary_interleaved_;
  float scale_;
  float softcap_;
  float qk_norm_epsilon_;
  KVQuantizationType k_quant_type_;
  KVQuantizationType v_quant_type_;
  // Logical element type stored in the cache when it cannot be expressed by the cache tensor's own
  // element type (sub-byte formats packed into uint8). DEFAULT uses the tensor's element type. The
  // attribute string is parsed once here so the hot path only compares enums.
  KVCacheDataType k_cache_dtype_;
  KVCacheDataType v_cache_dtype_;
  kv_cache::KvFormat k_format_;
  kv_cache::KvFormat v_format_;
  bool use_kv_format_path_{false};
  // Multi-head Latent Attention (docs/contrib_ops/cuda/paged_attention.md §12). is_latent_kv_ comes
  // from kv_cache_layout == "LATENT"; v_head_size_ == 0 means "same as head_size".
  bool is_latent_kv_;
  int v_head_size_;
  int rotary_offset_;
  bool output_gate_packed_ = false;  // the output gate is the tail of the packed QKV query rows
  float qk_clip_{0.0f};
  float rel_clip_{0.0f};
  bool v_rms_norm_{false};
  float v_rms_norm_epsilon_{1e-6f};
  float log_scale_floor_{0.0f};
  float log_scale_alpha_{0.0f};
  bool has_explicit_scale_;
  bool disable_flash_attention_;
  bool disable_memory_efficient_attention_;
  bool disable_paged_decode_;
  // Tensor-core XQA decode kernel for a quantized paged cache. Defaults on; ORT_ENABLE_XQA=0
  // disables it and falls back to the portable PagedDecodeSplitKV kernel.
  bool enable_xqa_;
  // Native FP16/BF16 cache specializations are opt-in because FlashAttention is competitive.
  bool enable_native_xqa_;
  // Folding a PER_CHANNEL K scale into the fp16 query is what lets XQA read a per-channel cache.
  // Defaults on; ORT_ENABLE_XQA_PER_CHANNEL_KV=0 routes those steps to the portable FP32 kernel,
  // which resolves scale tables whose dynamic range exceeds what the fold can represent.
  bool enable_per_channel_xqa_;
  // Decode and causal speculative verification of a 16-row query group per KV head (GQA 8 / 16, BF16 query, INT8
  // cache, head 128) run on the split-KV tensor-core kernel of paged_gqa_decode.cu instead of XQA. Defaults on;
  // ORT_PAGED_GQA_DECODE=0 keeps XQA.
  bool enable_gqa_decode_;
  int gqa_wgmma_min_kv_len_;
  // A short step of one sequence over a BF16 cache of at most 8K keys (a block drafter with a sliding window) runs on
  // the kernels of paged_block_attention.cu instead of FlashAttention's split-KV kernels. Defaults on for SM 12.0;
  // ORT_PAGED_BLOCK_ATTENTION=0/1 turns it off or on.
  bool enable_block_attention_;
  // The fused QK-Norm / RoPE prologue of BFloat16 heads of 128 channels runs the vectorized kernel, which is bitwise
  // identical to the per-head one. Defaults on; ORT_PAGED_QK_PROLOGUE_VEC=0 keeps one block per (token, head).
  bool enable_vectorized_qk_prologue_;
  // Causal prefill of one sequence over a quantized cache runs on cuDNN SDPA (SM 9.x) instead of FlashAttention, where
  // cuDNN's automatic tier is allowed. ORT_PAGED_CUDNN_PREFILL=0 keeps FlashAttention.
  bool enable_cudnn_prefill_;
  // Its full-attention layers read the sequence lengths back to run a graph without a padding mask, where cuDNN
  // supports that. ORT_PAGED_CUDNN_PREFILL=2 keeps the padding mask.
  bool enable_cudnn_prefill_host_lengths_;
  // Whether k_scale (input 14) and both QK-Norm weights (inputs 12, 13) are constant initializers.
  bool k_scale_constant_ = false;
  bool qk_norm_weights_constant_ = false;
  // Prompts over an INT8 cache multiply on the integer tensor cores where a kernel supports them
  // (ep.cuda.paged_attention_int8_prefill).
  bool int8_prefill_ = false;
  // NVFP4 values per element of the optional encoded_output, 0 for none.
  int encoding_terms_ = 0;
  // cuDNN paged SDPA (decode-only tier). Mirrors GroupQueryAttention: the standard sdpa_kernel bit
  // and ORT_ENABLE_CUDNN_FLASH_ATTENTION opt users in explicitly, and sm>=90 gets it automatically
  // via AllowCudnnFlashAttentionAuto(). ORT_ENABLE_CUDNN_FLASH_ATTENTION=0 is the shared kill switch
  // for every cuDNN attention path in the CUDA EP.
  bool enable_cudnn_paged_;
  bool auto_enable_cudnn_paged_;
  bool skip_input_sanitizer_;
  bool bf16_tc_supported_{false};
  // -1 = not yet resolved, 0 = the kernel needs more shared memory than this device allows,
  // 1 = it fits. Resolved once per node because it only depends on head_size / group size.
  mutable std::atomic<int> xqa_shared_memory_ok_{-1};
  mutable std::atomic<int> xqa_spec_dec_shared_memory_ok_{-1};
  int xqa_shared_memory_limit_for_test_;
  // No node-scalar latch for cuDNN paged: the graph cache in cudnn_flash_attention.cc is
  // thread_local and keyed on the full PagedGraphParams (shape + handle), so buildability is a
  // per-(thread, shape) property, not a per-node one. ComputeInternal calls try_build_paged_graph
  // every Run with the current shape; that call is a cache-first read (~10 ns steady state) and
  // folds the capture-mode check internally, so a shape change or a second worker thread cannot
  // stale a global latch into a hard dispatch failure.
  const AttentionKernelOptions* kernel_options_;
  // Per-node budget for the SealKV BF16 window kept while cptc_cache_generation is bound. Kernel-private until the
  // window becomes explicit graph I/O.
  static constexpr uint64_t kCptcWindowBudgetBytes = uint64_t{16} << 20;
  mutable std::mutex cptc_window_mutex_;
  mutable std::unique_ptr<PagedCptcWindowState> cptc_window_state_;
};

}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
