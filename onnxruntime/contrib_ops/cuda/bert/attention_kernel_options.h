// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once
#include <mutex>
#include <optional>
#include <string>
#include "contrib_ops/cpu/bert/attention_parameters.h"

namespace onnxruntime {
namespace contrib {
namespace cuda {
inline bool UseInt8PrefillTile64ForDevice(int device_sm) {
  return device_sm == 90 || device_sm == 121;
}

// Prefer native H512 decode over MEA; prefills retain MEA's bounded workspace.
inline bool PreferNativeGqa(const GroupQueryAttentionParameters& parameters,
                            int device_major, bool is_inputs_quantized, bool has_head_sink) {
  return !parameters.is_first_prompt && parameters.sequence_length == 1 && device_major >= 8 &&
         parameters.num_heads != parameters.kv_num_heads &&
         parameters.head_size == 512 && !is_inputs_quantized &&
         !parameters.use_smooth_softmax && !has_head_sink &&
         parameters.past_kv_format == AttentionQkvFormat::Q_K_V_BNSH;
}
}  // namespace cuda
}  // namespace contrib

struct AttentionKernelDebugInfo {
  std::optional<bool> use_latent_attention = std::nullopt;
  std::optional<bool> use_xqa = std::nullopt;
  std::optional<bool> use_gqa_tc_decode = std::nullopt;
  std::optional<bool> use_block_attention = std::nullopt;
  // The kernel of GQA_TC_DECODE: "wgmma", "mma.sync", or "mma.sync-only" when the build has no wgmma kernel.
  const char* gqa_tc_mma = nullptr;
  std::optional<bool> use_flash_attention = std::nullopt;
  std::optional<bool> use_lean_attention = std::nullopt;
  std::optional<bool> use_efficient_attention = std::nullopt;
  std::optional<bool> use_trt_fused_attention = std::nullopt;
  std::optional<bool> use_cudnn_flash_attention = std::nullopt;
  std::optional<bool> use_trt_flash_attention = std::nullopt;
  std::optional<bool> use_trt_cross_attention = std::nullopt;
  std::optional<bool> use_decoder_attention = std::nullopt;
  std::optional<int> num_splits = std::nullopt;
  std::optional<bool> use_split_decode = std::nullopt;  // GroupQueryAttention split decode (Flash backend)
  std::optional<int> gqa_group_size = std::nullopt;
  std::optional<int> effective_kv_length_bound = std::nullopt;
  std::optional<bool> xqa_page_table_expanded = std::nullopt;
  void SetTrtFusedKernel(bool enable_trt_flash_attention, int sequence_length);
  void Print(const char* operator_name, const std::string& node_name, bool is_float16, bool is_bfloat16) const;
  void Print(const char* operator_name, const std::string& node_name, bool is_float16, bool is_bfloat16,
             bool use_int8_paged_prefill) const;
};

class AttentionKernelOptions {
 public:
  void InitializeOnce(int sdpa_kernel, bool use_build_flag, bool check_cudnn_version = false);

  bool UseFlashAttention() const { return use_flash_attention_; }
  bool UseLeanAttention() const { return use_lean_attention_; }
  bool UseEfficientAttention() const { return use_efficient_attention_; }
  bool UseTrtFusedAttention() const { return use_trt_fused_attention_; }
  bool UseCudnnFlashAttention() const { return use_cudnn_flash_attention_; }
  bool UseUnfusedAttention() const { return use_unfused_; }
  bool UseTrtFlashAttention() const { return use_trt_flash_attention_; }
  bool UseTrtCrossAttention() const { return use_trt_cross_attention_; }
  bool UseDecoderAttention() const { return use_decoder_attention_; }

  // True when the SDPA kernel was explicitly selected via the sdpa_kernel provider option
  // (a positive bitmask). When false, the kernel selection follows defaults / environment
  // variables, which allows operators to auto-prefer cuDNN SDPA on SM>=90.
  bool HasExplicitKernelSelection() const { return has_explicit_kernel_selection_; }

  // True when operators may auto-prefer cuDNN SDPA on SM>=90. This is disabled when
  // the user explicitly pins kernels via sdpa_kernel or sets ORT_ENABLE_CUDNN_FLASH_ATTENTION=0.
  bool AllowCudnnFlashAttentionAuto() const {
    return !has_explicit_kernel_selection_ && !disable_auto_cudnn_flash_attention_;
  }

  bool AllowDebugInfo() const { return enable_kernel_debug_info_; }

  int MinSeqLenForFlashAttentionPackedQkv() const { return min_seq_len_for_flash_attention_packed_qkv_; }
  int MinSeqLenForEfficientAttentionFp32() const { return min_seq_len_for_efficient_attention_fp32_; }

 protected:
  void Print() const;

  void Initialize(int value, bool use_build_flag, bool check_cudnn_version);

 private:
  bool use_flash_attention_{true};
  bool use_lean_attention_{false};
  bool use_efficient_attention_{true};
  bool use_trt_fused_attention_{true};
  bool use_cudnn_flash_attention_{false};
  bool use_unfused_{true};

  bool use_trt_flash_attention_{true};
  bool use_trt_cross_attention_{true};

  bool use_decoder_attention_{true};

  bool has_explicit_kernel_selection_{false};
  bool disable_auto_cudnn_flash_attention_{false};

  bool enable_kernel_debug_info_{false};

  int min_seq_len_for_flash_attention_packed_qkv_{0};

  int min_seq_len_for_efficient_attention_fp32_{0};

  std::once_flag initialize_once_flag_;
};

}  // namespace onnxruntime
