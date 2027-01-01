// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "contrib_ops/cuda/bert/attention_kernel_options.h"
#include <iomanip>
#include <iostream>
#include <sstream>
#include "contrib_ops/cpu/bert/attention_common.h"
#include "core/providers/shared_library/provider_api.h"
#include "core/platform/env_var_utils.h"
#include "contrib_ops/cuda/bert/tensorrt_fused_multihead_attention/mha_runner.h"
#include "contrib_ops/cuda/bert/cudnn_fmha/cudnn_flash_attention.h"

using namespace onnxruntime::contrib::attention;

namespace onnxruntime {
void AttentionKernelOptions::Initialize(int value, bool use_build_flag, bool check_cudnn_version) {
  has_explicit_kernel_selection_ = (value > 0);
  disable_auto_cudnn_flash_attention_ = false;
  if (value > 0) {
    use_flash_attention_ = (value & static_cast<int>(AttentionBackend::FLASH_ATTENTION)) > 0;
#if USE_LEAN_ATTENTION
    use_lean_attention_ = (value & static_cast<int>(AttentionBackend::LEAN_ATTENTION)) > 0;
#endif
    use_efficient_attention_ = (value & static_cast<int>(AttentionBackend::EFFICIENT_ATTENTION)) > 0;
    use_trt_fused_attention_ = (value & static_cast<int>(AttentionBackend::TRT_FUSED_ATTENTION)) > 0;
    use_cudnn_flash_attention_ = (value & static_cast<int>(AttentionBackend::CUDNN_FLASH_ATTENTION)) > 0;

    use_unfused_ = (value & static_cast<int>(AttentionBackend::MATH)) > 0;
    use_trt_flash_attention_ = (value & static_cast<int>(AttentionBackend::TRT_FLASH_ATTENTION)) > 0;
    use_trt_cross_attention_ = (value & static_cast<int>(AttentionBackend::TRT_CROSS_ATTENTION)) > 0;

    use_decoder_attention_ = (value & static_cast<int>(AttentionBackend::DECODER_ATTENTION)) > 0;
  } else {
    use_flash_attention_ = !ParseEnvironmentVariableWithDefault<bool>(kDisableFlashAttention, false);
#if USE_LEAN_ATTENTION
    use_lean_attention_ = ParseEnvironmentVariableWithDefault<bool>(kEnableLeanAttention, false);
#endif
    use_efficient_attention_ = !ParseEnvironmentVariableWithDefault<bool>(kDisableMemoryEfficientAttention, false);
    use_trt_fused_attention_ = !ParseEnvironmentVariableWithDefault<bool>(kDisableFusedSelfAttention, false);
    const auto cudnn_flash_attention_env = ParseEnvironmentVariable<bool>(kEnableCudnnFlashAttention);
    if (cudnn_flash_attention_env.has_value()) {
      use_cudnn_flash_attention_ = *cudnn_flash_attention_env;
      disable_auto_cudnn_flash_attention_ = !use_cudnn_flash_attention_;
    } else {
      use_cudnn_flash_attention_ = false;
    }

    use_unfused_ = true;
    use_trt_flash_attention_ = !ParseEnvironmentVariableWithDefault<bool>(kDisableTrtFlashAttention, false);
    use_trt_cross_attention_ = !ParseEnvironmentVariableWithDefault<bool>(kDisableFusedCrossAttention, false);

    use_decoder_attention_ = !ParseEnvironmentVariableWithDefault<bool>(kDisableDecoderAttention, false);
  }

  enable_kernel_debug_info_ = ParseEnvironmentVariableWithDefault<bool>(kEnableAttentionKernelDebugInfo, false);

  // When value is positive, we use 0 as default minimum sequence lengths to align with common usage in testing.
  min_seq_len_for_flash_attention_packed_qkv_ = ParseEnvironmentVariableWithDefault<int>(
      kMinSeqLenForFlashAttentionPackedQKV,
      value > 0 ? 0 : kDefaultMinSeqLenForFlashAttentionPackedQKV);

  min_seq_len_for_efficient_attention_fp32_ = ParseEnvironmentVariableWithDefault<int>(
      kMinSeqLenForEfficientAttentionFp32,
      value > 0 ? 0 : kDefaultMinSeqLenForEfficientAttentionFp32);

  // Enable cuDNN flash attention only when it is stable (requires cuDNN version >= 9.3.0).
  if (use_cudnn_flash_attention_ && check_cudnn_version && !::onnxruntime::cudnn_sdpa::is_stable()) {
    use_cudnn_flash_attention_ = false;
    if (enable_kernel_debug_info_) {
      std::cout << "cuDNN Flash Attention is disabled. Requires cuDNN 9.3 or later." << std::endl;
    }
  }

  if (use_build_flag) {
    // Some kernels can be disabled at build time. If they are disabled, we should not use them.
#ifndef USE_FLASH_ATTENTION
    use_flash_attention_ = false;
#endif

#ifndef USE_LEAN_ATTENTION
    use_lean_attention_ = false;
#endif

#ifndef USE_MEMORY_EFFICIENT_ATTENTION
    use_efficient_attention_ = false;
#endif
  }
}

void AttentionKernelOptions::InitializeOnce(
    int sdpa_kernel, bool use_build_flag, bool check_cudnn_version) {
  std::call_once(this->initialize_once_flag_, [&]() {
    this->Initialize(sdpa_kernel, use_build_flag, check_cudnn_version);
    if (this->enable_kernel_debug_info_) {
      this->Print();
    }
  });
}

void AttentionKernelOptions::Print() const {
  std::stringstream sstream;
  sstream << "AttentionKernelOptions:";
  sstream << " FLASH_ATTENTION=" << int(use_flash_attention_);
#if USE_LEAN_ATTENTION
  sstream << " LEAN_ATTENTION=" << int(use_lean_attention_);
#endif
  sstream << " EFFICIENT_ATTENTION=" << int(use_efficient_attention_);
  sstream << " TRT_FUSED_ATTENTION=" << int(use_trt_fused_attention_);
  sstream << " CUDNN_FLASH_ATTENTION=" << int(use_cudnn_flash_attention_);
  sstream << " TRT_FLASH_ATTENTION=" << int(use_trt_flash_attention_);
  sstream << " TRT_CROSS_ATTENTION=" << int(use_trt_cross_attention_);
  sstream << " DECODER_ATTENTION=" << int(use_decoder_attention_);
  sstream << " MATH=" << int(use_unfused_);

  if (!use_unfused_) {
    sstream << std::endl
            << "Warning: Unfused kernel cannot be disabled right now. MATH=0 is ignored.";
  }

  // Output text in Cyan color to make it easier to spot
  std::cout << "\x1B[36m" << sstream.str() << "\x1B[0m" << std::endl;
}

// Classify the kernel used in TRT fused runner.
void AttentionKernelDebugInfo::SetTrtFusedKernel(bool enable_trt_flash_attention, int sequence_length) {
  if (enable_trt_flash_attention && sequence_length >= contrib::cuda::kMinSequenceLengthFlashAttention) {
    use_trt_flash_attention = true;
  } else {
    use_trt_fused_attention = true;
  }
}

void AttentionKernelDebugInfo::Print(const char* operator_name,
                                     const std::string& node_name,
                                     bool is_float16,
                                     bool is_bfloat16) const {
  Print(operator_name, node_name, is_float16, is_bfloat16, false);
}

void AttentionKernelDebugInfo::Print(const char* operator_name,
                                     const std::string& node_name,
                                     bool is_float16,
                                     bool is_bfloat16,
                                     bool use_int8_paged_prefill) const {
  std::stringstream sstream;
  sstream << "Operator=" << operator_name;

  if (node_name.length() > 0) {
    sstream << " Node=" << node_name;
  }

  if (is_bfloat16) {
    sstream << " DataType=bf16";
  } else if (is_float16) {
    sstream << " DataType=fp16";
  } else {
    sstream << " DataType=fp32";
  }

  sstream << " SdpaKernel=";
  if (use_latent_attention.has_value() && use_latent_attention.value()) {
    sstream << "LATENT_ATTENTION";
  } else if (use_gqa_tc_decode.has_value() && use_gqa_tc_decode.value()) {
    sstream << "GQA_TC_DECODE";
  } else if (use_block_attention.has_value() && use_block_attention.value()) {
    sstream << "BLOCK_ATTENTION";
  } else if (use_xqa.has_value() && use_xqa.value()) {
    sstream << "XQA";
  } else if (use_flash_attention.has_value() && use_flash_attention.value()) {
    sstream << (use_int8_paged_prefill ? "FLASH_ATTENTION_PAGED_INT8" : "FLASH_ATTENTION");
#if USE_LEAN_ATTENTION
  } else if (use_lean_attention.has_value() && use_lean_attention.value()) {
    sstream << "LEAN_ATTENTION";
#endif
  } else if (use_efficient_attention.has_value() && use_efficient_attention.value()) {
    sstream << "EFFICIENT_ATTENTION";
  } else if (use_trt_fused_attention.has_value() && use_trt_fused_attention.value()) {
    sstream << "TRT_FUSED_ATTENTION";
  } else if (use_cudnn_flash_attention.has_value() && use_cudnn_flash_attention.value()) {
    sstream << "CUDNN_FLASH_ATTENTION";
  } else if (use_trt_flash_attention.has_value() && use_trt_flash_attention.value()) {
    sstream << "TRT_FLASH_ATTENTION";
  } else if (use_trt_cross_attention.has_value() && use_trt_cross_attention.value()) {
    sstream << "TRT_CROSS_ATTENTION";
  } else if (use_decoder_attention.has_value() && use_decoder_attention.value()) {
    sstream << "DECODER_ATTENTION";
  } else {
    sstream << "MATH";
  }

  if (use_split_decode.has_value() && use_split_decode.value()) {
    sstream << " SplitDecode=1";
  }
  if (num_splits.has_value()) {
    sstream << " NumSplits=" << num_splits.value();
  }
  if (gqa_tc_mma != nullptr) {
    sstream << " GqaMma=" << gqa_tc_mma;
  }
  if (gqa_group_size.has_value()) {
    sstream << " GqaGroupSize=" << gqa_group_size.value();
  }
  if (effective_kv_length_bound.has_value()) {
    sstream << " EffectiveKvLengthBound=" << effective_kv_length_bound.value();
  }
  if (xqa_page_table_expanded.has_value()) {
    sstream << " XqaPageTable=" << (xqa_page_table_expanded.value() ? "expanded" : "native");
  }

  // Output text in Cyan color to make it easier to spot.
  std::cout << "\x1B[36m" << sstream.str() << "\x1B[0m" << std::endl;
}

}  // namespace onnxruntime
