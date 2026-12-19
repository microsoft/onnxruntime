// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <algorithm>
#include <cmath>
#include <limits>
#include <tuple>

#include "core/common/safeint.h"
#include "core/providers/cuda/cuda_common.h"
#include "core/platform/env_var_utils.h"
#include "core/session/onnxruntime_session_options_config_keys.h"
#include "contrib_ops/cuda/cuda_session_options.h"
#include "contrib_ops/cpu/utils/dump_tensor.h"
#include "contrib_ops/cuda/utils/dump_cuda_tensor.h"
#include "contrib_ops/cuda/bert/paged_attention_impl.h"
#include "contrib_ops/cuda/bert/paged_attention.h"
#include "contrib_ops/cuda/bert/tree_parent_ids_cuda_helper.h"
#include "contrib_ops/cpu/bert/paged_attention_helper.h"
#include "contrib_ops/cuda/bert/flash_attention/flash_api.h"
#include "contrib_ops/cuda/bert/cutlass_fmha/memory_efficient_attention.h"
#include "contrib_ops/cuda/bert/cudnn_fmha/cudnn_flash_attention.h"
#include "contrib_ops/cuda/bert/xqa/xqa_paged_loader.h"
#include "contrib_ops/cuda/bert/paged_gqa_decode.h"
#include "contrib_ops/cuda/llm/common/cuda_runtime_utils.h"

using namespace onnxruntime::cuda;
using namespace ::onnxruntime::common;
using namespace ONNX_NAMESPACE;

namespace onnxruntime {
namespace contrib {
namespace cuda {

constexpr int kFlashSplitKvMinSequenceLength = 512;
// The split-KV kernel's row block: a single-sequence step with more query tokens than this would
// already launch several row blocks per head.
constexpr int kFlashSplitKvMaxQueryLength = 64;

#define REGISTER_KERNEL_TYPED(T, TCACHE)                                      \
  ONNX_OPERATOR_TYPED_KERNEL_EX(                                              \
      PagedAttention,                                                         \
      kMSDomain,                                                              \
      1,                                                                      \
      T##_##TCACHE,                                                           \
      kCudaExecutionProvider,                                                 \
      (*KernelDefBuilder::Create())                                           \
          .TypeConstraint("T", DataTypeImpl::GetTensorType<T>())              \
          .TypeConstraint("T_CACHE", DataTypeImpl::GetTensorType<TCACHE>())   \
          .TypeConstraint("T_KV_SCALE", DataTypeImpl::GetTensorType<float>()) \
          .TypeConstraint("T_PARAM", DataTypeImpl::GetTensorType<float>())    \
          .TypeConstraint("S", DataTypeImpl::GetTensorType<int32_t>())        \
          .TypeConstraint("TI64", DataTypeImpl::GetTensorType<int64_t>())     \
          .InputMemoryType(OrtMemTypeCPUInput, 16),                           \
      PagedAttention<T, TCACHE>);

REGISTER_KERNEL_TYPED(MLFloat16, MLFloat16)
REGISTER_KERNEL_TYPED(BFloat16, BFloat16)
REGISTER_KERNEL_TYPED(BFloat16, MLFloat16)
REGISTER_KERNEL_TYPED(MLFloat16, int8_t)
REGISTER_KERNEL_TYPED(BFloat16, int8_t)
#ifdef USE_INT4_KV_CACHE
REGISTER_KERNEL_TYPED(MLFloat16, uint8_t)
REGISTER_KERNEL_TYPED(BFloat16, uint8_t)
#endif
#if defined(USE_FP8_KV_CACHE) && !defined(DISABLE_FLOAT8_TYPES)
REGISTER_KERNEL_TYPED(MLFloat16, Float8E4M3FN)
REGISTER_KERNEL_TYPED(BFloat16, Float8E4M3FN)
#endif

// True when TCACHE stores quantized values that need a scale on read/write.
template <typename TCACHE>
constexpr bool IsQuantizedCacheType() {
  if constexpr (std::is_same<TCACHE, int8_t>::value || std::is_same<TCACHE, uint8_t>::value) {
    return true;
#if defined(USE_FP8_KV_CACHE) && !defined(DISABLE_FLOAT8_TYPES)
  } else if constexpr (std::is_same<TCACHE, Float8E4M3FN>::value) {
    return true;
#endif
  } else {
    return false;
  }
}

// True when TCACHE is the FP8 cache element type. Split out from IsQuantizedCacheType because the
// XQA backend needs to tell the two quantized formats apart, and Float8E4M3FN is not necessarily a
// usable type in every build.
template <typename TCACHE>
constexpr bool IsFp8CacheType() {
#if defined(USE_FP8_KV_CACHE) && !defined(DISABLE_FLOAT8_TYPES)
  return std::is_same<TCACHE, Float8E4M3FN>::value;
#else
  return false;
#endif
}

// The element type TCACHE stores, named as a KVCacheDataType so that an explicit k_cache_dtype /
// v_cache_dtype attribute can be checked against it.
template <typename TCACHE>
constexpr KVCacheDataType CacheStorageDataType() {
  if constexpr (std::is_same<TCACHE, uint8_t>::value) {
    return KVCacheDataType::INT4;
  } else if constexpr (std::is_same<TCACHE, int8_t>::value) {
    return KVCacheDataType::INT8;
#if defined(USE_FP8_KV_CACHE) && !defined(DISABLE_FLOAT8_TYPES)
  } else if constexpr (std::is_same<TCACHE, Float8E4M3FN>::value) {
    return KVCacheDataType::FLOAT8E4M3FN;
#endif
  } else if constexpr (std::is_same<TCACHE, BFloat16>::value) {
    return KVCacheDataType::BFLOAT16;
  } else {
    return KVCacheDataType::FLOAT16;
  }
}

template <typename T, typename TCACHE>
PagedAttention<T, TCACHE>::PagedAttention(const OpKernelInfo& info)
    : CudaKernel(info) {
  int64_t num_heads = 0;
  int64_t kv_num_heads = 0;
  ORT_ENFORCE(info.GetAttr("num_heads", &num_heads).IsOK() && num_heads > 0);
  ORT_ENFORCE(info.GetAttr("kv_num_heads", &kv_num_heads).IsOK() && kv_num_heads > 0 && num_heads % kv_num_heads == 0);
  num_heads_ = static_cast<int>(num_heads);
  kv_num_heads_ = static_cast<int>(kv_num_heads);
  local_window_size_ = static_cast<int>(info.GetAttrOrDefault<int64_t>("local_window_size", -1));
  is_causal_ = info.GetAttrOrDefault<int64_t>("is_causal", 1) == 1;
  do_rotary_ = info.GetAttrOrDefault<int64_t>("do_rotary", 0) == 1;
  rotary_interleaved_ = info.GetAttrOrDefault<int64_t>("rotary_interleaved", 0) == 1;
  scale_ = info.GetAttrOrDefault<float>("scale", 0.0f);
  // scale == 0 selects the 1/sqrt(head_size) default. MLA derives its softmax scale from the
  // pre-absorption head width, so that default is silently wrong there and validation requires a
  // real value (see docs/contrib_ops/cuda/paged_attention.md §12.6).
  has_explicit_scale_ = scale_ != 0.0f;
  softcap_ = info.GetAttrOrDefault<float>("softcap", 0.0f);
  qk_norm_epsilon_ = info.GetAttrOrDefault<float>("qk_norm_epsilon", 1e-6f);
  ORT_ENFORCE(std::isfinite(qk_norm_epsilon_) && qk_norm_epsilon_ > 0.0f,
              "qk_norm_epsilon must be a positive finite number");
  k_quant_type_ = StringToKVQuantizationType(info.GetAttrOrDefault<std::string>("k_quant_type", "NONE"));
  v_quant_type_ = StringToKVQuantizationType(info.GetAttrOrDefault<std::string>("v_quant_type", "NONE"));
  // Empty means the cache tensor's element type is also its logical type. Packed uint8 caches
  // instead require an explicit int4 logical type. Other sub-byte formats remain unsupported. The
  // string is parsed once here; everything downstream compares the enum.
  k_cache_dtype_ = StringToKVCacheDataType(info.GetAttrOrDefault<std::string>("k_cache_dtype", ""));
  v_cache_dtype_ = StringToKVCacheDataType(info.GetAttrOrDefault<std::string>("v_cache_dtype", ""));

  // Multi-head Latent Attention. "SEPARATE" (the default) is the shipped two-cache layout;
  // "LATENT" makes value/value_cache absent and aliases V onto the leading v_head_size channels of
  // key_cache. Anything else is rejected here rather than silently treated as SEPARATE.
  const std::string kv_cache_layout = info.GetAttrOrDefault<std::string>("kv_cache_layout", "SEPARATE");
  ORT_ENFORCE(kv_cache_layout == "SEPARATE" || kv_cache_layout == "LATENT",
              "'kv_cache_layout' must be 'SEPARATE' or 'LATENT', got '", kv_cache_layout, "'");
  is_latent_kv_ = kv_cache_layout == "LATENT";
  v_head_size_ = static_cast<int>(info.GetAttrOrDefault<int64_t>("v_head_size", 0));
  ORT_ENFORCE(v_head_size_ >= 0, "'v_head_size' must be non-negative, got ", v_head_size_);
  rotary_offset_ = static_cast<int>(info.GetAttrOrDefault<int64_t>("rotary_offset", 0));
  output_gate_packed_ = info.GetAttrOrDefault<int64_t>("output_gate_packed", 0) != 0;
  ORT_ENFORCE(rotary_offset_ >= 0, "'rotary_offset' must be non-negative, got ", rotary_offset_);
  qk_clip_ = info.GetAttrOrDefault<float>("qk_clip", 0.0f);
  ORT_ENFORCE(std::isfinite(qk_clip_) && qk_clip_ >= 0.0f,
              "'qk_clip' must be finite and non-negative (0 disables clipping), got ", qk_clip_);
  rel_clip_ = info.GetAttrOrDefault<float>("rel_clip", 0.0f);
  ORT_ENFORCE(std::isfinite(rel_clip_) && rel_clip_ >= 0.0f,
              "'rel_clip' must be finite and non-negative (0 disables clipping), got ", rel_clip_);
  v_rms_norm_ = info.GetAttrOrDefault<int64_t>("v_rms_norm", 0) != 0;
  v_rms_norm_epsilon_ = info.GetAttrOrDefault<float>("v_rms_norm_epsilon", 1e-6f);
  ORT_ENFORCE(std::isfinite(v_rms_norm_epsilon_) && v_rms_norm_epsilon_ > 0.0f,
              "'v_rms_norm_epsilon' must be finite and positive, got ", v_rms_norm_epsilon_);
  log_scale_floor_ = info.GetAttrOrDefault<float>("log_scale_floor", 0.0f);
  log_scale_alpha_ = info.GetAttrOrDefault<float>("log_scale_alpha", 0.0f);
  ORT_ENFORCE(std::isfinite(log_scale_alpha_) && log_scale_alpha_ >= 0.0f,
              "'log_scale_alpha' must be finite and non-negative (0 disables log-temperature scaling), got ",
              log_scale_alpha_);
  ORT_ENFORCE(std::isfinite(log_scale_floor_) && log_scale_floor_ >= 0.0f &&
                  (log_scale_alpha_ == 0.0f || log_scale_floor_ > 0.0f),
              "'log_scale_floor' must be finite and non-negative, and positive when 'log_scale_alpha' > 0, got ",
              log_scale_floor_);

  kernel_options_ = this->GetAttentionKernelOptions();
  disable_flash_attention_ = sizeof(T) != 2 || !kernel_options_->UseFlashAttention();
  disable_memory_efficient_attention_ = sizeof(T) != 2 || !kernel_options_->UseEfficientAttention();
  disable_paged_decode_ = sizeof(T) != 2 || !kernel_options_->UseDecoderAttention();
  // Quantized-cache XQA defaults on, matching GroupQueryAttention. Native-cache XQA is opt-in
  // because it has not shown a consistent advantage over FlashAttention.
  const auto configured_xqa = info.GetConfigOptions().GetConfigEntry(kOrtSessionOptionsCudaPagedAttentionEnableXqa);
  const bool enable_xqa = configured_xqa.has_value()
                              ? ResolveCudaSessionSwitch(configured_xqa, kOrtSessionOptionsCudaPagedAttentionEnableXqa,
                                                         "ORT_ENABLE_XQA", true)
                              : ParseEnvironmentVariableWithDefault<int>("ORT_ENABLE_XQA", 1) != 0;
  const auto configured_native_xqa =
      info.GetConfigOptions().GetConfigEntry(kOrtSessionOptionsCudaPagedAttentionEnableXqaNativeKv);
  const bool enable_native_xqa =
      configured_native_xqa.has_value()
          ? ResolveCudaSessionSwitch(configured_native_xqa, kOrtSessionOptionsCudaPagedAttentionEnableXqaNativeKv,
                                     "ORT_ENABLE_XQA_NATIVE_KV", false)
          : ParseEnvironmentVariableWithDefault<int>("ORT_ENABLE_XQA_NATIVE_KV", 0) != 0;
  enable_xqa_ = sizeof(T) == 2 && enable_xqa;
  enable_native_xqa_ = enable_xqa_ && enable_native_xqa;
  // The PER_CHANNEL K fold covers every calibrated scale table we have measured. The opt-out exists
  // for tables whose channel scales span more than the fold can hold; see paged_attention.md §18.7.
  enable_per_channel_xqa_ =
      enable_xqa_ && (ParseEnvironmentVariableWithDefault<int>("ORT_ENABLE_XQA_PER_CHANNEL_KV", 1) != 0);
  enable_gqa_decode_ = enable_xqa_ && (ParseEnvironmentVariableWithDefault<int>("ORT_PAGED_GQA_DECODE", 1) != 0);
  xqa_shared_memory_limit_for_test_ =
      ParseEnvironmentVariableWithDefault<int>("ORT_TEST_ONLY_PAGED_ATTENTION_XQA_SHARED_MEMORY_LIMIT", -1);
  // cuDNN paged SDPA follows the same opt-in / auto-on pattern as GroupQueryAttention's cuDNN tier.
  constexpr bool kIsFp16OrBf16 = std::is_same_v<T, MLFloat16> || std::is_same_v<T, BFloat16>;
  enable_cudnn_paged_ = kIsFp16OrBf16 && kernel_options_->UseCudnnFlashAttention();
  auto_enable_cudnn_paged_ = kIsFp16OrBf16 && kernel_options_->AllowCudnnFlashAttentionAuto();
  const std::string skip_sanitizer_cfg =
      info.GetConfigOptions().GetConfigOrDefault(kOrtSessionOptionsPagedAttentionSkipInputSanitizer, "");
  ORT_ENFORCE(skip_sanitizer_cfg.empty() || skip_sanitizer_cfg == "0" || skip_sanitizer_cfg == "1",
              "Invalid value for ", kOrtSessionOptionsPagedAttentionSkipInputSanitizer, ": '",
              skip_sanitizer_cfg, "'. Expected '0' or '1'.");
  skip_input_sanitizer_ =
      skip_sanitizer_cfg == "1" ||
      (skip_sanitizer_cfg.empty() &&
       ParseEnvironmentVariableWithDefault<int>("ORT_PAGED_ATTENTION_SKIP_SANITIZER", 0) != 0);
  if (std::is_same_v<T, BFloat16> && GetDeviceProp().major >= 8) {
    ORT_THROW_IF_ERROR(GetPagedAttentionBf16TcSupport(info.GetExecutionProvider()->GetDeviceId(), bf16_tc_supported_));
  }
  // The split-KV GQA decode kernel is BF16 tensor-core code compiled for SM80 and later only. Steps it would take
  // without an XQA kernel skip the XQA image probe, so require an SM80+ image here (as the other BF16 TC routes do).
  enable_gqa_decode_ = enable_gqa_decode_ && bf16_tc_supported_;
}

namespace {

// The relative-position attention CUDA kernels in paged_attention_impl.cu are specialized for these dimensions.
constexpr int64_t kRelNumHeads = 24;
constexpr int64_t kRelKvNumHeads = 8;
constexpr int64_t kRelHeadSize = 128;
constexpr int64_t kRelDRel = 16;
constexpr int64_t kRelExtent = 1024;

// The tree-capable backends size their launches by the batch's largest query length, so the 32-token tree limit
// applies to every sequence of a batch that carries tree_parent_ids, including linear (-2) rows beside tree rows.
// Under CUDA graph capture the tree rows cannot be inspected, so even an all-linear batch counts.
Status MixedTreeBatchTooLongError(int max_query_len) {
  return ORT_MAKE_STATUS(
      ONNXRUNTIME, INVALID_ARGUMENT,
      "PagedAttention: tree_parent_ids supports at most 32 query tokens per sequence, and the limit applies to every "
      "sequence of the batch, including linear rows (tree_parent_ids == -2) beside tree rows; got max_query_len ",
      max_query_len,
      ". Run longer linear sequences in a separate call without tree_parent_ids. An all-linear tree_parent_ids input "
      "is treated as absent in eager runs, but not while capturing a CUDA graph.");
}

// Shared validation and clamping for optional host-side 'attention_metadata'
// ([max_query_len_bound, max_kv_len_bound] or [max_query_len_bound, max_kv_len_bound, max_kv_len_lower_bound]).
Status ParseAttentionMetadataBounds(const Tensor* attention_metadata,
                                    int default_max_query_len,
                                    int default_max_kv_len,
                                    int& max_query_len_bound,
                                    int& max_kv_len_bound,
                                    int& max_kv_len_lower_bound,
                                    bool allow_kv_append_only_sentinel = false,
                                    bool* out_kv_append_only = nullptr) {
  max_query_len_bound = default_max_query_len;
  max_kv_len_bound = default_max_kv_len;
  max_kv_len_lower_bound = 0;
  if (out_kv_append_only != nullptr) *out_kv_append_only = false;
  if (attention_metadata == nullptr) {
    return Status::OK();
  }
  const auto& metadata_dims = attention_metadata->Shape().GetDims();
  if (metadata_dims.size() != 1 || (metadata_dims[0] != 2 && metadata_dims[0] != 3)) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                           "Input 'attention_metadata' must have shape (2) or (3), got ",
                           attention_metadata->Shape().ToString());
  }
  const int32_t* metadata = attention_metadata->Data<int32_t>();
  const int metadata_query_bound = metadata[0];
  const int metadata_kv_bound = metadata[1];
  int metadata_kv_lower_bound = metadata_dims[0] == 3 ? metadata[2] : 0;
  if (allow_kv_append_only_sentinel && metadata_kv_lower_bound == -2) {
    if (out_kv_append_only != nullptr) *out_kv_append_only = true;
    metadata_kv_lower_bound = 0;
  }
  if (metadata_query_bound < 0 || metadata_kv_bound < 0 || metadata_kv_lower_bound < 0) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                           "PagedAttention: 'attention_metadata' entries must be non-negative, got [",
                           metadata_query_bound, ", ", metadata_kv_bound, ", ",
                           metadata_kv_lower_bound, "]. Use 0 for 'unknown'.");
  }
  if (metadata_query_bound > 0 && metadata_query_bound < max_query_len_bound) {
    max_query_len_bound = metadata_query_bound;
  }
  if (metadata_kv_bound > 0 && metadata_kv_bound < max_kv_len_bound) {
    max_kv_len_bound = metadata_kv_bound;
  }
  if (metadata_kv_lower_bound > max_kv_len_bound) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                           "PagedAttention: attention_metadata max_kv_len_lower_bound (",
                           metadata_kv_lower_bound, ") must not exceed max_kv_len_bound (",
                           max_kv_len_bound, ").");
  }
  max_kv_len_lower_bound = metadata_kv_lower_bound;
  return Status::OK();
}

}  // namespace

template <typename T, typename TCACHE>
Status PagedAttention<T, TCACHE>::ComputeInternal(OpKernelContext* context) const {
  auto ort_stream = GetOrtStream(context);
  cudaStream_t cuda_stream = static_cast<cudaStream_t>(ort_stream.get()->GetHandle());

  const Tensor* query = context->Input<Tensor>(0);
  const Tensor* key = context->Input<Tensor>(1);
  const Tensor* value = context->Input<Tensor>(2);
  const Tensor* key_cache = context->Input<Tensor>(3);
  const Tensor* value_cache = context->Input<Tensor>(4);
  const Tensor* cumulative_seqlens_q = context->Input<Tensor>(5);
  const Tensor* past_seqlens = context->Input<Tensor>(6);
  const Tensor* block_table = context->Input<Tensor>(7);
  const Tensor* cos_cache = context->Input<Tensor>(8);
  const Tensor* sin_cache = context->Input<Tensor>(9);
  const Tensor* slot_mapping = context->Input<Tensor>(10);
  const Tensor* head_sink = context->Input<Tensor>(11);
  const Tensor* q_norm_weight = context->Input<Tensor>(12);
  const Tensor* k_norm_weight = context->Input<Tensor>(13);
  const Tensor* k_scale = context->Input<Tensor>(14);
  const Tensor* v_scale = context->Input<Tensor>(15);
  // Resident in CPU memory (see the kernel def's InputMemoryType above).
  const Tensor* attention_metadata = context->Input<Tensor>(16);
  const Tensor* rel_query = context->InputCount() > 17 ? context->Input<Tensor>(17) : nullptr;
  const Tensor* rel_pos_table = context->InputCount() > 18 ? context->Input<Tensor>(18) : nullptr;
  const Tensor* output_gate = context->InputCount() > 19 ? context->Input<Tensor>(19) : nullptr;
  const Tensor* q_clip_scale = context->InputCount() > 20 ? context->Input<Tensor>(20) : nullptr;
  const Tensor* r_clip_scale = context->InputCount() > 21 ? context->Input<Tensor>(21) : nullptr;
  const Tensor* position_ids = context->InputCount() > 22 ? context->Input<Tensor>(22) : nullptr;
  const Tensor* tree_parent_ids = context->InputCount() > 23 ? context->Input<Tensor>(23) : nullptr;

  auto& device_prop = GetDeviceProp();

  if (rel_query != nullptr) {
    if (key == nullptr) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, NOT_IMPLEMENTED,
                             "PagedAttention relative-position attention does not support packed QKV; provide 'key'.");
    }
    if (tree_parent_ids != nullptr) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, NOT_IMPLEMENTED,
                             "PagedAttention relative-position attention does not support 'tree_parent_ids'.");
    }
    // Contract of relative-position attention. d_rel and rel_extent come from the input shapes.
    if (rel_pos_table == nullptr) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT, "PagedAttention: 'rel_query' requires 'rel_pos_table'.");
    }
    const auto& query_shape = query->Shape();
    if (query_shape.NumDimensions() != 2 || query_shape[1] % num_heads_ != 0) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                             "PagedAttention: 'query' must have shape (num_tokens, num_heads * head_size), got ",
                             query_shape.ToString());
    }
    const int64_t num_tokens = query_shape[0];
    const int64_t q_dim = query_shape[1];
    const int64_t head_dim = q_dim / num_heads_;
    const auto& rel_query_shape = rel_query->Shape();
    if (rel_query_shape.NumDimensions() != 2 || rel_query_shape[0] != num_tokens || rel_query_shape[1] <= 0 ||
        rel_query_shape[1] % num_heads_ != 0) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                             "PagedAttention: 'rel_query' must have shape (num_tokens, num_heads * d_rel), got ",
                             rel_query_shape.ToString());
    }
    const int64_t d_rel = rel_query_shape[1] / num_heads_;
    const auto& rel_pos_table_shape = rel_pos_table->Shape();
    if (rel_pos_table_shape.NumDimensions() != 2 || rel_pos_table_shape[0] != d_rel || rel_pos_table_shape[1] <= 0) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                             "PagedAttention: 'rel_pos_table' must have shape (d_rel, rel_extent) with d_rel = ", d_rel,
                             " from 'rel_query', got ", rel_pos_table_shape.ToString());
    }
    const int64_t rel_extent = rel_pos_table_shape[1];
    if (output_gate != nullptr && output_gate->Shape() != TensorShape({num_tokens, q_dim})) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                             "PagedAttention: 'output_gate' must have shape (num_tokens, num_heads * head_size) = ",
                             TensorShape({num_tokens, q_dim}).ToString(), ", got ", output_gate->Shape().ToString());
    }
    if (q_clip_scale != nullptr && q_clip_scale->Shape() != TensorShape({num_heads_, head_dim})) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                             "PagedAttention: 'q_clip_scale' must have shape (num_heads, head_size) = ",
                             TensorShape({num_heads_, head_dim}).ToString(), ", got ",
                             q_clip_scale->Shape().ToString());
    }
    if (r_clip_scale != nullptr && r_clip_scale->Shape() != TensorShape({num_heads_, d_rel})) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                             "PagedAttention: 'r_clip_scale' must have shape (num_heads, d_rel) = ",
                             TensorShape({num_heads_, d_rel}).ToString(), ", got ", r_clip_scale->Shape().ToString());
    }
    if (log_scale_alpha_ > 0.0f && (position_ids == nullptr || position_ids->Shape() != TensorShape({num_tokens}))) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                             "PagedAttention: 'log_scale_alpha' > 0 requires 'position_ids' with shape (num_tokens).");
    }
    bool sink_per_token = false;
    if (head_sink != nullptr) {
      const auto& sink_shape = head_sink->Shape();
      if (sink_shape != TensorShape({num_heads_}) && sink_shape != TensorShape({num_tokens, num_heads_})) {
        return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                               "PagedAttention: 'head_sink' must have shape (num_heads) or (num_tokens, num_heads), got ",
                               sink_shape.ToString());
      }
      sink_per_token = sink_shape.NumDimensions() == 2;
    }

    // Limits of the specialized CUDA implementation.
    constexpr bool kRelSupportedTypes =
        std::is_same_v<T, BFloat16> &&
        (std::is_same_v<TCACHE, BFloat16> || std::is_same_v<TCACHE, MLFloat16> || std::is_same_v<TCACHE, int8_t>);
    if constexpr (!kRelSupportedTypes) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, NOT_IMPLEMENTED,
                             "PagedAttention relative-position attention requires BFloat16 activations and a "
                             "BFloat16, Float16 or int8 KV cache.");
    }
    if (device_prop.major < 8 || !bf16_tc_supported_) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, NOT_IMPLEMENTED,
                             "PagedAttention relative-position attention requires SM80+ BF16 Tensor Core support.");
    }
    if (do_rotary_ || softcap_ != 0.0f || !is_causal_ || is_latent_kv_ || cos_cache != nullptr ||
        sin_cache != nullptr || slot_mapping != nullptr || q_norm_weight != nullptr || k_norm_weight != nullptr) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, NOT_IMPLEMENTED,
                             "PagedAttention relative-position attention does not support rotary embedding, softcap, "
                             "non-causal attention, latent KV cache, 'slot_mapping', or Q/K norm weights.");
    }
    if (num_heads_ != kRelNumHeads || kv_num_heads_ != kRelKvNumHeads || head_dim != kRelHeadSize ||
        d_rel != kRelDRel || rel_extent != kRelExtent) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, NOT_IMPLEMENTED,
                             "PagedAttention relative-position attention supports only num_heads=", kRelNumHeads,
                             ", kv_num_heads=", kRelKvNumHeads, ", head_size=", kRelHeadSize, ", d_rel=", kRelDRel,
                             " and rel_extent=", kRelExtent, ", got num_heads=", num_heads_,
                             ", kv_num_heads=", kv_num_heads_, ", head_size=", head_dim, ", d_rel=", d_rel,
                             " and rel_extent=", rel_extent, ".");
    }
    if (value_cache == nullptr) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                             "PagedAttention: 'value_cache' is required unless 'kv_cache_layout' is 'LATENT'.");
    }
    ORT_RETURN_IF_NOT(num_tokens <= (std::numeric_limits<int>::max() / kRelNumHeads),
                      "PagedAttention relative-position attention token count out of range");
    const int64_t kv_dim = static_cast<int64_t>(kv_num_heads_) * head_dim;
    const bool packed_kv = (value == nullptr);
    if (packed_kv) {
      ORT_RETURN_IF_NOT(key->Shape() == TensorShape({num_tokens, 2 * kv_dim}),
                        "PagedAttention packed KV requires key shape [T, 2 * kv_dim]");
    } else {
      ORT_RETURN_IF_NOT(key->Shape() == TensorShape({num_tokens, kv_dim}) &&
                            value->Shape() == TensorShape({num_tokens, kv_dim}),
                        "PagedAttention unpacked KV shape mismatch");
    }

    constexpr KVCacheDataType kStorageType = CacheStorageDataType<TCACHE>();
    ORT_RETURN_IF_NOT(
        (k_cache_dtype_ == KVCacheDataType::DEFAULT || k_cache_dtype_ == kStorageType) &&
            (v_cache_dtype_ == KVCacheDataType::DEFAULT || v_cache_dtype_ == kStorageType),
        "PagedAttention relative-position attention k_cache_dtype/v_cache_dtype must be empty or match the cache "
        "storage dtype");
    constexpr bool kRelInt8 = std::is_same_v<TCACHE, int8_t>;
    if (kRelInt8) {
      ORT_RETURN_IF_NOT(k_quant_type_ == KVQuantizationType::PER_CHANNEL &&
                            v_quant_type_ == KVQuantizationType::PER_CHANNEL &&
                            k_scale && v_scale &&
                            k_scale->Shape().Size() == kv_dim && v_scale->Shape().Size() == kv_dim,
                        "PagedAttention relative-position attention INT8 cache requires PER_CHANNEL k_scale and "
                        "v_scale");
    } else {
      ORT_RETURN_IF_NOT(k_quant_type_ == KVQuantizationType::NONE &&
                            v_quant_type_ == KVQuantizationType::NONE &&
                            k_scale == nullptr && v_scale == nullptr,
                        "PagedAttention relative-position attention FP16/BF16 cache does not support quantization "
                        "attributes or scales");
    }

    const auto& kc_shape = key_cache->Shape();
    ORT_RETURN_IF_NOT(kc_shape.NumDimensions() == 4 && value_cache->Shape() == kc_shape &&
                          kc_shape[0] > 0 && kc_shape[0] <= std::numeric_limits<int>::max() &&
                          kc_shape[1] >= 16 && kc_shape[1] <= std::numeric_limits<int>::max() &&
                          kc_shape[2] == kv_num_heads_ && kc_shape[3] == head_dim,
                      "PagedAttention key_cache/value_cache shape mismatch");
    ORT_RETURN_IF_NOT(cumulative_seqlens_q->Shape().NumDimensions() == 1 &&
                          cumulative_seqlens_q->Shape()[0] >= 2,
                      "PagedAttention cumulative_sequence_lengths must be 1D with length >= 2");
    const int64_t batch_size = cumulative_seqlens_q->Shape()[0] - 1;
    ORT_RETURN_IF_NOT(batch_size >= 1 && batch_size <= 65535 &&
                          past_seqlens->Shape() == TensorShape({batch_size}) &&
                          block_table->Shape().NumDimensions() == 2 && block_table->Shape()[0] == batch_size &&
                          block_table->Shape()[1] > 0 && block_table->Shape()[1] <= std::numeric_limits<int>::max(),
                      "PagedAttention batch/block_table shape mismatch");

    Tensor* output = context->Output(0, TensorShape({num_tokens, q_dim}));
    Tensor* kc_out = context->Output(1, kc_shape);
    Tensor* vc_out = context->Output(2, kc_shape);
    ORT_RETURN_IF_NOT((kc_out == nullptr || kc_out->MutableDataRaw() == key_cache->DataRaw()) &&
                          (vc_out == nullptr || vc_out->MutableDataRaw() == value_cache->DataRaw()),
                      "PagedAttention requires key_cache_out/value_cache_out to alias key_cache/value_cache");
    if (num_tokens == 0) return Status::OK();

    int max_q_bound = static_cast<int>(num_tokens);
    const SafeInt<int64_t> safe_max_kv_cap(block_table->Shape()[1]);
    const int64_t max_kv_cap64 =
        static_cast<int64_t>(std::min<uint64_t>(static_cast<uint64_t>(block_table->Shape()[1]) *
                                                    static_cast<uint64_t>(kc_shape[1]),
                                                static_cast<uint64_t>(std::numeric_limits<int>::max())));
    int max_kv_bound = static_cast<int>(max_kv_cap64);
    int max_kv_lower_bound = 0;
    ORT_RETURN_IF_ERROR(ParseAttentionMetadataBounds(
        attention_metadata, static_cast<int>(num_tokens), static_cast<int>(max_kv_cap64),
        max_q_bound, max_kv_bound, max_kv_lower_bound));
    ORT_UNUSED_PARAMETER(max_kv_lower_bound);

    const SafeInt<size_t> safe_batch(batch_size);
    const size_t block_table_elems = safe_batch * SafeInt<size_t>(block_table->Shape()[1]);
    ORT_RETURN_IF_NOT(block_table_elems <= static_cast<size_t>(std::numeric_limits<int32_t>::max()),
                      "block_table element count exceeds the CUDA kernel indexing limit.");
    ORT_RETURN_IF_NOT(safe_max_kv_cap * kc_shape[1] <= std::numeric_limits<int32_t>::max(),
                      "block_table sequence capacity exceeds the CUDA int32 indexing limit.");

    const int* active_block_table = block_table->Data<int32_t>();
    const int* active_cumulative_seqlens_q = cumulative_seqlens_q->Data<int32_t>();
    const int* active_past_seqlens = past_seqlens->Data<int32_t>();
    IAllocatorUniquePtr<int> sanitized_block_table;
    IAllocatorUniquePtr<int> sanitized_sequence_lengths;
    IAllocatorUniquePtr<int> sequence_validity;
    IAllocatorUniquePtr<void> cumulative_seqlens_kv_buffer;
    IAllocatorUniquePtr<void> sequence_sanitizer_workspace;
    if (!skip_input_sanitizer_) {
      sanitized_block_table = GetScratchBuffer<int>(block_table_elems, GetComputeStream(context));
      ORT_RETURN_IF_ERROR(LaunchSanitizeBlockTable(
          active_block_table, sanitized_block_table.get(), block_table_elems,
          static_cast<int>(kc_shape[0]), cuda_stream));
      active_block_table = sanitized_block_table.get();

      const size_t cu_len_count = safe_batch + 1;
      const size_t san_seq_count = SafeInt<size_t>(2) * safe_batch + 1;
      sanitized_sequence_lengths = GetScratchBuffer<int>(san_seq_count, GetComputeStream(context));
      int* san_cu_q = sanitized_sequence_lengths.get();
      int* san_past = san_cu_q + cu_len_count;
      sequence_validity = GetScratchBuffer<int>(static_cast<size_t>(batch_size), GetComputeStream(context));
      cumulative_seqlens_kv_buffer =
          GetScratchBuffer<void>(SafeInt<size_t>(sizeof(int)) * cu_len_count, GetComputeStream(context));
      size_t seq_ws_bytes = 0;
      ORT_RETURN_IF_ERROR(
          GetSanitizeSequenceLengthsWorkspaceSize(static_cast<int>(batch_size), seq_ws_bytes, cuda_stream));
      sequence_sanitizer_workspace = GetScratchBuffer<void>(seq_ws_bytes, GetComputeStream(context));
      ORT_RETURN_IF_ERROR(LaunchSanitizeSequenceLengths(
          san_cu_q, san_past, sequence_validity.get(),
          reinterpret_cast<int*>(cumulative_seqlens_kv_buffer.get()),
          cumulative_seqlens_q->Data<int32_t>(), past_seqlens->Data<int32_t>(),
          sequence_sanitizer_workspace.get(), seq_ws_bytes,
          static_cast<int>(batch_size), static_cast<int>(block_table->Shape()[1]),
          static_cast<int>(kc_shape[1]), static_cast<int>(num_tokens), cuda_stream));
      active_cumulative_seqlens_q = san_cu_q;
      active_past_seqlens = san_past;
    }

    RelPagedAttentionParams rp{};
    rp.batch_size = static_cast<int>(batch_size);
    rp.num_tokens = static_cast<int>(num_tokens);
    rp.num_heads = num_heads_;
    rp.kv_num_heads = kv_num_heads_;
    rp.head_dim = static_cast<int>(head_dim);
    rp.d_rel = static_cast<int>(d_rel);
    rp.rel_extent = static_cast<int>(rel_extent);
    rp.kv_row_stride = static_cast<int>(packed_kv ? (2 * kv_dim) : kv_dim);
    rp.num_blocks = static_cast<int>(kc_shape[0]);
    rp.block_size = static_cast<int>(kc_shape[1]);
    rp.max_blocks_per_seq = static_cast<int>(block_table->Shape()[1]);
    rp.local_window_size = local_window_size_;
    rp.max_query_len_bound = max_q_bound;
    rp.max_kv_len_bound = max_kv_bound;
    rp.scale = has_explicit_scale_ ? scale_ : (1.0f / std::sqrt(static_cast<float>(head_dim)));
    rp.qk_clip = qk_clip_;
    rp.rel_clip = rel_clip_;
    rp.v_rms_norm_eps = v_rms_norm_epsilon_;
    rp.log_scale_floor = log_scale_floor_;
    rp.log_scale_alpha = log_scale_alpha_;
    rp.sm_count = device_prop.multiProcessorCount;
    rp.v_rms_norm = v_rms_norm_;
    rp.sink_per_token = sink_per_token;
    rp.kv_type = std::is_same_v<TCACHE, int8_t>
                     ? RelKvType::kInt8
                     : (std::is_same_v<TCACHE, MLFloat16> ? RelKvType::kFp16 : RelKvType::kBf16);

    const size_t rel_ws_bytes = GetRelPagedAttentionWorkspaceBytes(rp);
    auto rel_ws = GetScratchBuffer<uint8_t>(rel_ws_bytes, GetComputeStream(context));
    const uint8_t* k_bytes = static_cast<const uint8_t*>(key->DataRaw());
    const void* v_ptr = packed_kv ? static_cast<const void*>(k_bytes + kv_dim * sizeof(T)) : value->DataRaw();

    return LaunchRelPagedAttentionCuda(
        cuda_stream,
        query->DataRaw(),
        key->DataRaw(),
        v_ptr,
        rel_query->DataRaw(),
        output_gate ? output_gate->DataRaw() : nullptr,
        head_sink ? head_sink->DataRaw() : nullptr,
        q_clip_scale ? q_clip_scale->Data<float>() : nullptr,
        r_clip_scale ? r_clip_scale->Data<float>() : nullptr,
        rel_pos_table->Data<float>(),
        position_ids ? position_ids->Data<int64_t>() : nullptr,
        const_cast<void*>(key_cache->DataRaw()),
        const_cast<void*>(value_cache->DataRaw()),
        k_scale ? k_scale->Data<float>() : nullptr,
        v_scale ? v_scale->Data<float>() : nullptr,
        active_cumulative_seqlens_q,
        active_past_seqlens,
        sequence_validity ? sequence_validity.get() : nullptr,
        active_block_table,
        rp,
        rel_ws.get(),
        output->MutableDataRaw());
  }

  // BFloat16 activations with a Float16 cache are only implemented by the relative-position kernels, so
  // the standard path is not instantiated for that combination.
  if constexpr (std::is_same_v<T, BFloat16> && std::is_same_v<TCACHE, MLFloat16>) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                           "PagedAttention with BFloat16 activations and Float16 KV cache requires rel_query.");
  } else {
    return ComputeStandard(context);
  }
}

template <typename T, typename TCACHE>
Status PagedAttention<T, TCACHE>::ComputeStandard(OpKernelContext* context) const {
  auto ort_stream = GetOrtStream(context);
  cudaStream_t cuda_stream = static_cast<cudaStream_t>(ort_stream.get()->GetHandle());

  const Tensor* query = context->Input<Tensor>(0);
  const Tensor* key = context->Input<Tensor>(1);
  const Tensor* value = context->Input<Tensor>(2);
  const Tensor* key_cache = context->Input<Tensor>(3);
  const Tensor* value_cache = context->Input<Tensor>(4);
  const Tensor* cumulative_seqlens_q = context->Input<Tensor>(5);
  const Tensor* past_seqlens = context->Input<Tensor>(6);
  const Tensor* block_table = context->Input<Tensor>(7);
  const Tensor* cos_cache = context->Input<Tensor>(8);
  const Tensor* sin_cache = context->Input<Tensor>(9);
  const Tensor* slot_mapping = context->Input<Tensor>(10);
  const Tensor* head_sink = context->Input<Tensor>(11);
  const Tensor* q_norm_weight = context->Input<Tensor>(12);
  const Tensor* k_norm_weight = context->Input<Tensor>(13);
  const Tensor* k_scale = context->Input<Tensor>(14);
  const Tensor* v_scale = context->Input<Tensor>(15);
  // Resident in CPU memory (see the kernel def's InputMemoryType above).
  const Tensor* attention_metadata = context->Input<Tensor>(16);
  const Tensor* rel_pos_table = context->InputCount() > 18 ? context->Input<Tensor>(18) : nullptr;
  const Tensor* output_gate = context->InputCount() > 19 ? context->Input<Tensor>(19) : nullptr;
  const Tensor* q_clip_scale = context->InputCount() > 20 ? context->Input<Tensor>(20) : nullptr;
  const Tensor* r_clip_scale = context->InputCount() > 21 ? context->Input<Tensor>(21) : nullptr;
  const Tensor* position_ids = context->InputCount() > 22 ? context->Input<Tensor>(22) : nullptr;
  const Tensor* tree_parent_ids = context->InputCount() > 23 ? context->Input<Tensor>(23) : nullptr;

  auto& device_prop = GetDeviceProp();
  PagedAttentionParameters parameters;
  typedef typename ToCudaType<T>::MappedType CudaT;
  typedef typename ToCudaType<TCACHE>::MappedType CudaTCache;
  constexpr bool kIsQuantizedCache = IsQuantizedCacheType<TCACHE>();
  PagedAttentionData<CudaT, CudaTCache> data;

  if (rel_pos_table != nullptr) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT, "PagedAttention: 'rel_pos_table' requires 'rel_query'.");
  }
  if (q_clip_scale != nullptr || r_clip_scale != nullptr || position_ids != nullptr ||
      qk_clip_ != 0.0f || rel_clip_ != 0.0f || v_rms_norm_ || log_scale_alpha_ != 0.0f) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, NOT_IMPLEMENTED,
                           "PagedAttention: 'q_clip_scale', 'r_clip_scale', 'position_ids', 'qk_clip', "
                           "'rel_clip', 'v_rms_norm' and 'log_scale_alpha' are currently supported only with "
                           "'rel_query'.");
  }

  // Check shapes of inputs to op and set parameters
  ORT_RETURN_IF_ERROR(paged_attention_helper::CheckInputs(query,
                                                          key,
                                                          value,
                                                          key_cache,
                                                          value_cache,
                                                          cumulative_seqlens_q,
                                                          past_seqlens,
                                                          block_table,
                                                          cos_cache,
                                                          sin_cache,
                                                          slot_mapping,
                                                          head_sink,
                                                          q_norm_weight,
                                                          k_norm_weight,
                                                          k_scale,
                                                          v_scale,
                                                          attention_metadata,
                                                          &parameters,
                                                          num_heads_,
                                                          kv_num_heads_,
                                                          scale_,
                                                          softcap_,
                                                          qk_norm_epsilon_,
                                                          k_quant_type_,
                                                          v_quant_type_,
                                                          k_cache_dtype_,
                                                          v_cache_dtype_,
                                                          CacheStorageDataType<TCACHE>(),
                                                          is_latent_kv_,
                                                          v_head_size_,
                                                          rotary_offset_,
                                                          has_explicit_scale_,
                                                          device_prop.maxThreadsPerBlock,
                                                          output_gate_packed_));
  if (output_gate_packed_ && output_gate != nullptr) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                           "PagedAttention: 'output_gate' must be absent when 'output_gate_packed' is set.");
  }
  parameters.local_window_size = local_window_size_;
  parameters.is_causal = is_causal_;
  parameters.do_rotary = do_rotary_;
  parameters.rotary_interleaved = rotary_interleaved_;
  const float cudnn_scale = parameters.scale == 0.0f
                                ? 1.0f / std::sqrt(static_cast<float>(parameters.head_size))
                                : parameters.scale;

  DUMP_STRING_INIT();
  DUMP_STRING("Batch size = ", parameters.batch_size);
  DUMP_STRING("Token count = ", parameters.token_count);
  DUMP_STRING("Q hidden size = ", parameters.hidden_size);
  DUMP_STRING("KV hidden size = ", parameters.kv_hidden_size);
  DUMP_STRING("Q num heads = ", parameters.num_heads);
  DUMP_STRING("KV num heads = ", parameters.kv_num_heads);
  DUMP_STRING("Head size = ", parameters.head_size);
  DUMP_STRING("V head size = ", parameters.v_head_size);
  DUMP_STRING("Latent (MLA) KV layout = ", parameters.is_latent_kv);
  DUMP_STRING("Rotary offset = ", parameters.rotary_offset);
  DUMP_STRING("Num blocks = ", parameters.num_blocks);
  DUMP_STRING("Block size = ", parameters.block_size);
  DUMP_STRING("Max num blocks per sequence = ", parameters.max_num_blocks_per_seq);
  DUMP_STRING("Rotary dimension = ", parameters.rotary_dim);
  DUMP_STRING("Is packed QKV = ", parameters.is_packed_qkv);

  // Check rotary
  if (do_rotary_ && (cos_cache == nullptr || sin_cache == nullptr)) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                           "cos_cache and sin_cache must be passed to PagedAttention when do_rotary = 1");
  }
  if (tree_parent_ids != nullptr) {
    ORT_RETURN_IF_NOT(tree_parent_ids->Shape() == TensorShape({parameters.token_count}),
                      "PagedAttention: tree_parent_ids must have shape [num_tokens]");
    bool has_tree_rows = true;
    ORT_RETURN_IF_ERROR(ValidateTreeParentIdsCuda(
        cuda_stream, "PagedAttention", tree_parent_ids->Data<int32_t>(),
        reinterpret_cast<const int32_t*>(cumulative_seqlens_q->Data<int>()),
        parameters.batch_size, parameters.token_count, /*uniform_seq_len=*/0, &has_tree_rows));
    // An all-sentinel (-2) input is plain linear causal attention, e.g. a long prefill through a
    // tree-capable graph. Treat it as absent so the linear backends (including FlashAttention)
    // stay eligible instead of being rejected by the tree-only dispatch restrictions.
    if (!has_tree_rows) {
      tree_parent_ids = nullptr;
    }
  }

  // Set output tensor shapes. In LATENT mode the output head width is v_head_size, so it is
  // narrower than the query head width (512 vs. 576 for DeepSeek-V3). v_hidden_size equals
  // hidden_size in every SEPARATE-mode model.
  TensorShapeVector output_shape(2);
  output_shape[0] = static_cast<int64_t>(parameters.token_count);
  output_shape[1] = static_cast<int64_t>(parameters.v_hidden_size);
  if (output_gate != nullptr &&
      (parameters.is_latent_kv || output_gate->Shape() != TensorShape(output_shape))) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                           "PagedAttention: 'output_gate' must have shape (num_tokens, num_heads * head_size) "
                           "and requires kv_cache_layout 'SEPARATE'.");
  }
  Tensor* output = context->Output(0, output_shape);

  TensorShapeVector key_cache_out_shape(4);
  key_cache_out_shape[0] = static_cast<int64_t>(parameters.num_blocks);
  key_cache_out_shape[1] = static_cast<int64_t>(parameters.block_size);
  key_cache_out_shape[2] = static_cast<int64_t>(parameters.kv_num_heads);
  key_cache_out_shape[3] = key_cache->Shape()[3];
  Tensor* key_cache_out = context->Output(1, key_cache_out_shape);

  // LATENT has a single physical cache, so there is no value_cache_out to produce.
  Tensor* value_cache_out = nullptr;
  if (!parameters.is_latent_kv) {
    TensorShapeVector value_cache_out_shape(4);
    value_cache_out_shape[0] = static_cast<int64_t>(parameters.num_blocks);
    value_cache_out_shape[1] = static_cast<int64_t>(parameters.block_size);
    value_cache_out_shape[2] = static_cast<int64_t>(parameters.kv_num_heads);
    value_cache_out_shape[3] = value_cache->Shape()[3];
    value_cache_out = context->Output(2, value_cache_out_shape);
  }

  if (key_cache_out != nullptr && key_cache->Data<TCACHE>() != key_cache_out->MutableData<TCACHE>()) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                           "key_cache and key_cache_out must be the same buffer");
  } else if (value_cache_out != nullptr && value_cache->Data<TCACHE>() != value_cache_out->MutableData<TCACHE>()) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                           "value_cache and value_cache_out must be the same buffer");
  }

  // Empty query input: output is already shaped [0, hidden_size], and the cache outputs
  // alias the input caches (verified above), so no backend kernel or cache update is needed.
  if (parameters.token_count == 0) {
    return Status::OK();
  }
  if (parameters.num_blocks <= 0) {
    return ORT_MAKE_STATUS(
        ONNXRUNTIME, INVALID_ARGUMENT,
        "PagedAttention requires at least one physical cache block for non-empty input.");
  }

  const SafeInt<size_t> safe_batch_size(parameters.batch_size);
  const size_t block_table_element_count =
      safe_batch_size * SafeInt<size_t>(parameters.max_num_blocks_per_seq);
  if (block_table_element_count > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                           "block_table element count exceeds the CUDA kernel indexing limit.");
  }
  SafeInt<int64_t> safe_max_kv_len_capacity(parameters.max_num_blocks_per_seq);
  safe_max_kv_len_capacity *= parameters.block_size;
  if (safe_max_kv_len_capacity > std::numeric_limits<int32_t>::max()) {
    return ORT_MAKE_STATUS(
        ONNXRUNTIME, INVALID_ARGUMENT,
        "block_table sequence capacity exceeds the CUDA int32 indexing limit.");
  }
  const int max_kv_len_capacity = static_cast<int>(safe_max_kv_len_capacity);
  IAllocatorUniquePtr<int> sanitized_block_table;
  const int* active_block_table = reinterpret_cast<const int*>(block_table->Data<int>());
  if (!skip_input_sanitizer_) {
    sanitized_block_table = GetScratchBuffer<int>(block_table_element_count, GetComputeStream(context));
    ORT_RETURN_IF_ERROR(LaunchSanitizeBlockTable(
        active_block_table,
        sanitized_block_table.get(), block_table_element_count, parameters.num_blocks,
        cuda_stream));
    active_block_table = sanitized_block_table.get();
  }

  // Kernel backend selection. The choice depends only on static shapes and on the optional
  // 'attention_metadata' bounds, never on a device-to-host readback, so it is identical on every
  // replay of a captured CUDA Graph (docs/contrib_ops/cuda/paged_attention.md section 4.7).
  //
  //   * FlashAttention (preferred for prefill / mixed batches).
  //   * cuDNN paged SDPA (preferred for eligible one-token decode steps).
  //   * PagedDecode: a flash-decoding style kernel that reads the paged cache in place and
  //     dequantizes in registers.
  //   * MemoryEfficientAttention: the general fallback; gathers pages into a dense buffer.
  //
  // The vendored FlashAttention paged kernel loads a whole kBlockN x head_size K/V tile using a
  // single (page, offset) pair, so a tile must never straddle a page boundary: block_size has to be
  // a multiple of kBlockN. kBlockN is fixed by head_size in run_mha_fwd_splitkv_dispatch. When the
  // model uses a smaller page than that, we fall back to another backend (both of which accept any
  // block_size) rather than rejecting the model.
  //
  // A quantized cache is exempt: FlashAttention cannot read a quantized page at all, so that path
  // dequantizes the live context into a dense buffer and uses the non-paged varlen entry point,
  // which has no page-alignment requirement.
  const int flash_min_block_size =
      parameters.head_size <= 64 ? 256 : (parameters.head_size <= 128 ? 128 : 64);

  // LATENT (absorbed MLA) has exactly one eligible backend: neither FlashAttention nor the CUTLASS
  // fMHA wrapper supports v_head_size != head_size or a head_size of 576, and the paged decode
  // kernel assumes a separate value cache. See docs/contrib_ops/cuda/paged_attention.md §12.7.
  const bool use_latent_attention = parameters.is_latent_kv;
  if (use_latent_attention) {
    const size_t latent_smem = GetPagedLatentSharedMemoryBytes(parameters.head_size, parameters.v_head_size);
    if (latent_smem > static_cast<size_t>(device_prop.sharedMemPerBlock)) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                             "PagedAttention: the unfused MLA backend needs ", latent_smem,
                             " bytes of shared memory for head_size=", parameters.head_size,
                             " and v_head_size=", parameters.v_head_size, ", but the device provides ",
                             device_prop.sharedMemPerBlock, " bytes per block.");
    }
  }

#if USE_FLASH_ATTENTION
  const bool flash_block_size_ok = kIsQuantizedCache || (parameters.block_size % flash_min_block_size) == 0;
  const bool flash_eligible = !use_latent_attention &&
                              !disable_flash_attention_ &&
                              flash_block_size_ok &&
                              onnxruntime::flash::is_supported<T>(device_prop,
                                                                  parameters.head_size,
                                                                  parameters.num_heads,
                                                                  parameters.kv_num_heads);
#else
  const bool flash_eligible = false;
#endif

#if USE_MEMORY_EFFICIENT_ATTENTION
  const int sm = device_prop.major * 10 + device_prop.minor;
  const bool is_half = std::is_same<T, MLFloat16>::value;
  const bool is_bf16 = std::is_same<T, BFloat16>::value;
  const bool mea_eligible =
      !use_latent_attention &&
      !flash_eligible &&
      !disable_memory_efficient_attention_ &&
      has_memory_efficient_attention(sm, is_half, is_bf16,
                                     parameters.head_size, parameters.head_size);
#else
  const bool mea_eligible = false;
#endif

  // The decode kernel keeps Q, the running accumulator and one KV tile in shared memory, which
  // bounds the head size it can serve.
  const bool decode_eligible =
      !use_latent_attention &&
      !disable_paged_decode_ &&
      parameters.token_count <= device_prop.maxGridSize[1] &&
      GetPagedDecodeSharedMemoryBytes(parameters.head_size) <= static_cast<size_t>(device_prop.sharedMemPerBlock);

  const size_t cumulative_sequence_length_count = safe_batch_size + 1;
  const size_t sanitized_sequence_length_count = SafeInt<size_t>(2) * safe_batch_size + 1;
  if (sanitized_sequence_length_count > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                           "sequence length element count exceeds the CUDA kernel indexing limit.");
  }
  const size_t cumulative_seqlens_kv_bytes =
      SafeInt<size_t>(sizeof(int)) * cumulative_sequence_length_count;
  auto cumulative_seqlens_kv_buffer = GetScratchBuffer<void>(cumulative_seqlens_kv_bytes, GetComputeStream(context));
  int* cumulative_seqlens_kv_ptr = reinterpret_cast<int*>(cumulative_seqlens_kv_buffer.get());
  IAllocatorUniquePtr<int> sanitized_sequence_lengths;
  IAllocatorUniquePtr<int> sequence_validity;
  IAllocatorUniquePtr<void> sequence_sanitizer_workspace;
  size_t sequence_sanitizer_workspace_bytes = 0;
  const int* active_cumulative_seqlens_q = reinterpret_cast<const int*>(cumulative_seqlens_q->Data<int>());
  const int* active_past_seqlens = reinterpret_cast<const int*>(past_seqlens->Data<int>());
  int* active_sequence_validity = nullptr;
  if (!skip_input_sanitizer_) {
    sanitized_sequence_lengths =
        GetScratchBuffer<int>(sanitized_sequence_length_count, GetComputeStream(context));
    int* sanitized_cumulative_seqlens_q = sanitized_sequence_lengths.get();
    int* sanitized_past_seqlens = sanitized_cumulative_seqlens_q + cumulative_sequence_length_count;
    sequence_validity = GetScratchBuffer<int>(parameters.batch_size, GetComputeStream(context));
    ORT_RETURN_IF_ERROR(GetSanitizeSequenceLengthsWorkspaceSize(
        parameters.batch_size, sequence_sanitizer_workspace_bytes, cuda_stream));
    sequence_sanitizer_workspace =
        GetScratchBuffer<void>(sequence_sanitizer_workspace_bytes, GetComputeStream(context));
    active_cumulative_seqlens_q = sanitized_cumulative_seqlens_q;
    active_past_seqlens = sanitized_past_seqlens;
    active_sequence_validity = sequence_validity.get();
  }

  // The fused prologue (QK-Norm and/or rotary) writes densified Q and K into the workspace, so it
  // needs room for both. Plain packed-QKV only needs to densify Q.
  const bool needs_qk_prologue = do_rotary_ || parameters.use_qk_norm;
  size_t workspace_buffer_bytes = 0;
  if (needs_qk_prologue) {
    workspace_buffer_bytes = sizeof(T) * parameters.token_count * (parameters.hidden_size + parameters.kv_hidden_size);
  } else if (parameters.is_packed_qkv) {
    workspace_buffer_bytes = sizeof(T) * parameters.token_count * parameters.hidden_size;
  }
  auto workspace_buffer = GetScratchBuffer<void>(workspace_buffer_bytes, GetComputeStream(context));

  if (!skip_input_sanitizer_) {
    // Canonicalize untrusted sequence metadata and populate cumulative_seqlens_kv for every backend.
    // This stays entirely on the compute stream, so CUDA Graph replay sees current values without a
    // host synchronization.
    ORT_RETURN_IF_ERROR(LaunchSanitizeSequenceLengths(
        const_cast<int*>(active_cumulative_seqlens_q),
        const_cast<int*>(active_past_seqlens),
        active_sequence_validity,
        cumulative_seqlens_kv_ptr,
        reinterpret_cast<const int*>(cumulative_seqlens_q->Data<int>()),
        reinterpret_cast<const int*>(past_seqlens->Data<int>()),
        sequence_sanitizer_workspace.get(),
        sequence_sanitizer_workspace_bytes,
        parameters.batch_size,
        parameters.max_num_blocks_per_seq,
        parameters.block_size,
        parameters.token_count,
        cuda_stream));
  }
  // Without the sanitizer, cumulative_seqlens_kv is computed only once a backend that reads it is selected: the
  // single-token XQA decode path does not, and skipping it saves a launch per layer per decode step.
  bool cumulative_seqlens_kv_pending = skip_input_sanitizer_;
  const auto ensure_cumulative_seqlens_kv = [&]() -> Status {
    if (cumulative_seqlens_kv_pending) {
      cumulative_seqlens_kv_pending = false;
      return LaunchGetCumulativeSeqlensKV(cumulative_seqlens_kv_ptr, active_cumulative_seqlens_q,
                                          active_past_seqlens, parameters.batch_size, cuda_stream);
    }
    return Status::OK();
  };
  // The host check above rejects a malformed tree in eager runs, but a replayed CUDA graph skips it and replays
  // every speculative step with a new draft tree. Classify each sequence on device so that a malformed one stores
  // no K/V and returns NaN output rows instead of corrupting the cache.
  IAllocatorUniquePtr<int> tree_row_invalid;
  if (tree_parent_ids != nullptr) {
    tree_row_invalid = GetScratchBuffer<int>(parameters.batch_size, GetComputeStream(context));
    ORT_RETURN_IF_ERROR(LaunchClassifyTreeRows(
        tree_parent_ids->Data<int32_t>(), active_cumulative_seqlens_q, tree_row_invalid.get(),
        parameters.batch_size, parameters.token_count, cuda_stream));
  }
  int total_kv_tokens = 0;
  int max_query_len = 0;
  int max_kv_len = 0;
  IAllocatorUniquePtr<void> gathered_key_buffer;
  IAllocatorUniquePtr<void> gathered_value_buffer;
  IAllocatorUniquePtr<void> fmha_buffer;

  // 'attention_metadata' supplies replay-wide upper bounds on the per-sequence query and KV
  // lengths, plus an optional replay-wide lower bound on the largest KV length
  // (docs/contrib_ops/cuda/paged_attention.md section 4.7). Bounds are all the backends need from
  // the host: they only select the kernel, size launch dimensions and size workspaces.
  // Every per-sequence length that enters a mask is re-read from device memory by the kernel
  // itself, which is what keeps a captured graph correct as the sequences grow.
  //
  // When no metadata is supplied the bounds degrade to the static capacities: at most token_count
  // query tokens can belong to a single sequence, and a sequence can address at most
  // block_table.shape[1] * block_size cached tokens. Those are valid but loose, so they cost some
  // empty thread blocks rather than correctness.
  const bool has_metadata_bounds = attention_metadata != nullptr;
  bool kv_append_only = false;
  int max_query_len_bound = parameters.token_count;
  int max_kv_len_bound = max_kv_len_capacity;
  int max_kv_len_lower_bound = 0;
  // max_kv_len_lower_bound == -2 selects append-only. It is read on the host like the other bounds, so a captured CUDA
  // graph keeps the choice made at capture: switching to or from append-only needs a separate graph or a new capture.
  ORT_RETURN_IF_ERROR(ParseAttentionMetadataBounds(
      attention_metadata, parameters.token_count, max_kv_len_capacity,
      max_query_len_bound, max_kv_len_bound, max_kv_len_lower_bound,
      /*allow_kv_append_only_sentinel=*/true, &kv_append_only));

  // Backend selection from static shapes alone.
  //
  // token_count <= batch_size is a *heuristic* for "at most one new token per sequence": it does not
  // prove that any particular sequence contributes at most one, only that they do on average. That
  // is fine because PagedDecodeSplitKV is indexed by global query token and resolves each token's
  // sequence and position from cumulative_seqlens_q on device, so it is correct for arbitrary ragged
  // input. The inequality rather than equality matters for continuous batching, where a scheduled
  // sequence may contribute no token on a given step.
  // Prefer it only where it is a clear win: a quantized cache (it avoids materializing and
  // dequantizing the whole live context), a supported native-cache XQA specialization, or when
  // FlashAttention is unavailable (it beats the dense-gather MemoryEfficientAttention fallback).
  const bool decode_shaped = parameters.token_count <= parameters.batch_size;
  const int group_size = parameters.num_heads / parameters.kv_num_heads;
  constexpr bool kIsFp16Cache =
      std::is_same<T, MLFloat16>::value && std::is_same<TCACHE, MLFloat16>::value;
  constexpr bool kIsNativeSpecXqaCache =
      (std::is_same<T, MLFloat16>::value && std::is_same<TCACHE, MLFloat16>::value) ||
      (std::is_same<T, BFloat16>::value && std::is_same<TCACHE, BFloat16>::value);
  constexpr bool kIsInt8Cache = std::is_same<TCACHE, int8_t>::value;
  const bool fp16_xqa_eligible =
      enable_native_xqa_ && has_metadata_bounds && kIsFp16Cache && device_prop.major >= 8 &&
      parameters.softcap == 0.0f && parameters.head_size == 256 && group_size == 6 &&
      (parameters.block_size % kXqaTokensPerPage) == 0;
  // Tree verification prefers native-cache XQA whenever XQA is enabled, even without the native-cache opt-in.
  // Disabling XQA selects the portable decode kernel instead.
  const bool native_spec_xqa_eligible =
      (enable_native_xqa_ || (enable_xqa_ && tree_parent_ids != nullptr)) && has_metadata_bounds &&
      kIsNativeSpecXqaCache && device_prop.major >= 8 && parameters.softcap == 0.0f && parameters.head_size == 256 &&
      group_size == 6 && (parameters.block_size % kXqaTokensPerPage) == 0;
  const bool is_fp8_cache = IsFp8CacheType<TCACHE>();
  const auto is_supported_quant_type = [](KVQuantizationType t) {
    return t == KVQuantizationType::PER_TENSOR || t == KVQuantizationType::PER_CHANNEL;
  };
  // A PER_CHANNEL K scale reaches XQA by being folded into the fp16/bf16 query, which only the
  // enable_per_channel_xqa_ switch turns on; everything else keeps the portable FP32 kernel.
  const bool per_channel_k = k_quant_type_ == KVQuantizationType::PER_CHANNEL;
  const bool per_channel_k_on_xqa = !per_channel_k || enable_per_channel_xqa_;
#ifdef USE_INT4_KV_CACHE
  // INT4 XQA reads the packed cache at unit scale, so it exists only for folded PER_CHANNEL scales.
  const bool int4_xqa_eligible =
      enable_xqa_ && enable_per_channel_xqa_ && std::is_same_v<TCACHE, uint8_t> &&
      ((std::is_same_v<T, MLFloat16> && parameters.head_size == 256) ||
       (std::is_same_v<T, BFloat16> && parameters.head_size == 128)) &&
      device_prop.major >= 8 && parameters.softcap == 0.0f && group_size == 6 &&
      (parameters.block_size % kXqaTokensPerPage) == 0 &&
      k_quant_type_ == KVQuantizationType::PER_CHANNEL && v_quant_type_ == KVQuantizationType::PER_CHANNEL;
#else
  constexpr bool int4_xqa_eligible = false;
#endif
  const bool quantized_xqa_eligible =
      int4_xqa_eligible || (enable_xqa_ && kIsQuantizedCache && !std::is_same_v<TCACHE, uint8_t> &&
                            device_prop.major >= 8 && parameters.softcap == 0.0f &&
                            (parameters.head_size == 64 || parameters.head_size == 128 || parameters.head_size == 256) &&
                            (group_size == 4 || group_size == 6 || group_size == 8 || group_size == 16 || group_size == 32) &&
                            (parameters.block_size % kXqaTokensPerPage) == 0 &&
                            is_supported_quant_type(k_quant_type_) && is_supported_quant_type(v_quant_type_) &&
                            (!is_fp8_cache || device_prop.major >= 9 || (device_prop.major == 8 && device_prop.minor == 9)));
  // Speculative verification steps (2..8 new tokens per sequence, 2..16 for the wide_spec_chain shapes) run on a
  // compiled paged XQA specialization (H256, plus causal H128 INT8 and BF16/INT4; BF16 INT8 also covers group 16)
  // with a packed mask built by PagedXqaSpecDecMaskKernel. The gate is the
  // metadata query bound, not the aggregate token count: a zero-heavy ragged step can have
  // token_count <= batch_size while still carrying a multi-token sequence. Local windows and
  // attention sinks stay eligible: the kernel's rows are flattened (query token, query head) pairs,
  // so it derives the window from each row's own query position and the sink from its own head.
  const bool bf16_int8_spec_xqa_eligible =
      quantized_xqa_eligible && std::is_same<T, BFloat16>::value && kIsInt8Cache &&
      (parameters.head_size == 256 || parameters.head_size == 128) && (group_size == 6 || group_size == 16);
  const bool bf16_int4_spec_xqa_eligible =
      int4_xqa_eligible && std::is_same_v<T, BFloat16> && parameters.head_size == 128;
  // Steps the split-KV GQA kernel serves although XQA has no kernel for them, through the XQA decode path (PER_CHANNEL
  // K scale folded into Q): decode and causal speculative verification of shapes without any XQA kernel (a packed INT4
  // cache with a 16-row query group, an INT8 cache in blocks that are not a multiple of XQA's 128-token page), and the
  // speculative verification of INT8 caches without a speculative XQA kernel (group 8).
  const bool gqa_shape_eligible =
      std::is_same_v<T, BFloat16> && enable_gqa_decode_ && enable_per_channel_xqa_ &&
      k_quant_type_ == KVQuantizationType::PER_CHANNEL && v_quant_type_ == KVQuantizationType::PER_CHANNEL &&
      parameters.softcap == 0.0f && !parameters.use_smooth_softmax && tree_parent_ids == nullptr &&
      PagedGqaDecodeSupported(parameters.num_heads, parameters.kv_num_heads, parameters.head_size,
                              parameters.block_size);
  const bool gqa_without_xqa =
      gqa_shape_eligible && ((std::is_same_v<TCACHE, uint8_t> && !int4_xqa_eligible) ||
                             (kIsInt8Cache && !quantized_xqa_eligible));
  const bool gqa_without_spec_xqa =
      gqa_shape_eligible && kIsInt8Cache && quantized_xqa_eligible && !bf16_int8_spec_xqa_eligible;
  // Chains of 9..16 tokens are validated for the group-16 BF16 / INT8 / H128 specialization (Muse Glimmer) and the
  // GQA-only routes. The other specializations keep the 8-token bound; longer steps take the INT8 paged prefill or the
  // portable kernels as before.
  const bool wide_spec_chain = (bf16_int8_spec_xqa_eligible && parameters.head_size == 128 && group_size == 16) ||
                               gqa_without_xqa || gqa_without_spec_xqa;
  const int xqa_spec_dec_max_query_len = (tree_parent_ids != nullptr) ? 32 : (wide_spec_chain ? 16 : 8);
  const int portable_spec_dec_max_query_len = (tree_parent_ids != nullptr) ? 32 : 16;
  const bool tree_spec_dec_window =
      tree_parent_ids != nullptr &&
      (has_metadata_bounds ? (max_query_len_bound > 1 && max_query_len_bound <= 32) : true);
  const bool xqa_spec_dec_candidate =
      decode_eligible && has_metadata_bounds && per_channel_k_on_xqa &&
      (tree_parent_ids == nullptr || parameters.local_window_size <= 0) &&
      ((quantized_xqa_eligible && std::is_same<T, MLFloat16>::value && group_size == 6) ||
       bf16_int8_spec_xqa_eligible || bf16_int4_spec_xqa_eligible || gqa_without_xqa || gqa_without_spec_xqa ||
       (native_spec_xqa_eligible && group_size == 6)) &&
      ((parameters.head_size == 256) ||
       (parameters.head_size == 128 && parameters.is_causal &&
        (kIsInt8Cache || bf16_int4_spec_xqa_eligible || gqa_without_xqa))) &&
      max_query_len_bound > 1 && max_query_len_bound <= xqa_spec_dec_max_query_len;
  const bool portable_spec_dec_candidate =
      (has_metadata_bounds ? (max_query_len_bound > 1 && max_query_len_bound <= portable_spec_dec_max_query_len)
                           : (tree_parent_ids != nullptr)) &&
      (std::is_same_v<TCACHE, uint8_t> || (kIsQuantizedCache && !xqa_spec_dec_candidate) ||
       (tree_spec_dec_window && !xqa_spec_dec_candidate));
  const bool cudnn_paged_enabled =
      enable_cudnn_paged_ || (auto_enable_cudnn_paged_ && device_prop.major >= 9);
  const bool cudnn_paged_eligible =
      cudnn_paged_enabled &&
      has_metadata_bounds &&
      max_query_len_bound == 1 &&
      parameters.token_count == parameters.batch_size &&
      !use_latent_attention &&
      !kIsQuantizedCache &&
      parameters.is_causal &&
      parameters.softcap == 0.0f &&
      parameters.local_window_size <= 0 &&
      !parameters.use_smooth_softmax &&
      onnxruntime::cudnn_sdpa::is_stable() &&
      onnxruntime::cudnn_sdpa::is_supported_paged(
          device_prop,
          parameters.num_heads, parameters.kv_num_heads,
          parameters.head_size, parameters.head_size,
          /*sequence_length_q=*/1,
          parameters.block_size);
  bool use_cudnn_paged = cudnn_paged_eligible && !fp16_xqa_eligible;
  if (use_cudnn_paged) {
    use_cudnn_paged = onnxruntime::cudnn_sdpa::try_build_paged_graph(
        parameters.batch_size,
        parameters.num_heads, parameters.kv_num_heads,
        parameters.head_size, parameters.head_size,
        parameters.num_blocks,
        parameters.block_size,
        parameters.max_num_blocks_per_seq,
        cudnn_scale,
        std::is_same<T, BFloat16>::value,
        GetCudnnHandle(context),
        ort_stream.get());
  }

  // cuDNN paged SDPA is causal-only. FlashAttention, paged decode, and CUTLASS all consume the
  // causality flag directly.
  bool use_paged_decode =
      !use_cudnn_paged &&
      decode_eligible &&
      ((decode_shaped && (kIsQuantizedCache || fp16_xqa_eligible || !flash_eligible)) ||
       xqa_spec_dec_candidate || portable_spec_dec_candidate);
  bool use_flash_attention = flash_eligible && !use_paged_decode && !use_cudnn_paged;
  bool use_memory_efficient_attention =
      mea_eligible && !use_paged_decode && !use_cudnn_paged;

  const bool use_int8_paged_prefill =
      use_flash_attention && kIsInt8Cache &&
      parameters.is_causal && has_metadata_bounds && max_query_len_bound > 8 &&
      parameters.local_window_size > 0 && parameters.batch_size <= 65535;

  const bool use_int8_direct_tc_prefill =
      use_flash_attention && std::is_same_v<T, BFloat16> && kIsInt8Cache &&
      !parameters.is_causal && !parameters.use_smooth_softmax &&
      parameters.head_size == 128 && group_size >= 1 && group_size <= 4 &&
      parameters.batch_size <= 65535 &&
      device_prop.major >= 8 && bf16_tc_supported_ &&
      reinterpret_cast<uintptr_t>(key_cache->DataRaw()) % 8 == 0 &&
      reinterpret_cast<uintptr_t>(value_cache->DataRaw()) % 8 == 0;

  // Quantized Flash and CUTLASS need dense staging. Native Flash reads the paged cache directly;
  // its page loader masks the documented -1 sentinel without materializing capacity-sized K/V.
  const bool needs_dense_kv =
      use_memory_efficient_attention || (use_flash_attention && kIsQuantizedCache && !use_int8_direct_tc_prefill);
  // The dense buffer keeps the grouped layout for FlashAttention (it does GQA internally) and is
  // GQA-expanded for the CUTLASS kernel.
  const int gathered_num_heads = use_memory_efficient_attention ? parameters.num_heads : parameters.kv_num_heads;

  // Prefer XQA where a matching native or quantized cache specialization is compiled. It is the
  // tensor-core kernel GroupQueryAttention uses and reads the paged cache in place.
  // XQA additionally lays its output out as one row per batch index, so unlike PagedDecodeSplitKV
  // it needs *proof* that every sequence contributes exactly one token, not just the shape
  // heuristic. token_count == batch_size rules out a sequence contributing none; max_query_len == 1,
  // from the metadata bound or from the readback below, then rules out any contributing two.
  bool xqa_candidate = false;
  if (use_paged_decode && enable_xqa_ && (kIsQuantizedCache || fp16_xqa_eligible) &&
      parameters.token_count == parameters.batch_size && per_channel_k_on_xqa) {
    xqa_candidate = kIsQuantizedCache ? (quantized_xqa_eligible || gqa_without_xqa) : fp16_xqa_eligible;
  }
  const XqaQuantType xqa_kv_quant_type =
      std::is_same_v<TCACHE, uint8_t> ? XqaQuantType::kInt4
      : !kIsQuantizedCache            ? XqaQuantType::kNone
                                      : (IsFp8CacheType<TCACHE>() ? XqaQuantType::kFp8 : XqaQuantType::kInt8);

  // Obtaining the exact lengths from the device means copying the two cumulative arrays back and
  // blocking the host until they land, which drains everything already queued on the compute
  // stream -- once per PagedAttention node, so once per layer per decoded token. It also makes the
  // node impossible to capture into a CUDA Graph, since a stream synchronization is not a
  // capturable operation.
  //
  // Nothing above needed it, and every remaining consumer is happy with an upper bound, with two
  // exceptions that only arise when the caller supplied no bounds at all:
  //
  //   1. The gather backends stage the live context into a buffer indexed by the *exact*
  //      total_kv_tokens. Sizing it by batch_size * max_kv_len_bound is replay-invariant and
  //      correct, but with no metadata that bound is the full block-table capacity, which would be
  //      a large over-allocation for a short prefill. Read the exact value back instead.
  //   2. XQA needs the one-token-per-sequence proof described above.
  //
  // During graph capture, static capacity bounds replace an otherwise-required readback. Optional
  // attention_metadata can tighten those bounds, but correctness and capture never require it.
  const bool needs_readback =
      !has_metadata_bounds && (needs_dense_kv || xqa_candidate || tree_parent_ids != nullptr);
  const bool perform_readback =
      needs_readback && !onnxruntime::llm::common::isCapturing(cuda_stream);

  if (!perform_readback) {
    max_query_len = max_query_len_bound;
    max_kv_len = max_kv_len_bound;
    // Upper bound: no sequence holds more than max_kv_len_bound cached tokens. Read only by the
    // gather backends, to size and to launch the staging buffer; the gather kernel derives each
    // token's sequence from cumulative_seqlens_kv on device and skips indices past the real end.
    total_kv_tokens = static_cast<int>(std::min<int64_t>(
        std::numeric_limits<int>::max(),
        static_cast<int64_t>(parameters.batch_size) * max_kv_len_bound));
  } else {
    ORT_RETURN_IF_ERROR(ensure_cumulative_seqlens_kv());
    const int kCumulativeCount = parameters.batch_size + 1;
    auto cum_q_pinned = this->AllocateBufferOnCPUPinned<int>(kCumulativeCount);
    auto cum_kv_pinned = this->AllocateBufferOnCPUPinned<int>(kCumulativeCount);
    auto original_cum_q_pinned = this->AllocateBufferOnCPUPinned<int>(kCumulativeCount);
    auto original_past_pinned = this->AllocateBufferOnCPUPinned<int>(parameters.batch_size);
    CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(cum_q_pinned.get(),
                                         active_cumulative_seqlens_q,
                                         sizeof(int) * kCumulativeCount, cudaMemcpyDeviceToHost, cuda_stream));
    CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(cum_kv_pinned.get(), cumulative_seqlens_kv_ptr,
                                         sizeof(int) * kCumulativeCount, cudaMemcpyDeviceToHost, cuda_stream));
    CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(
        original_cum_q_pinned.get(), cumulative_seqlens_q->Data<int>(),
        sizeof(int) * kCumulativeCount, cudaMemcpyDeviceToHost, cuda_stream));
    CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(
        original_past_pinned.get(), past_seqlens->Data<int>(),
        sizeof(int) * parameters.batch_size, cudaMemcpyDeviceToHost, cuda_stream));
    CUDA_RETURN_IF_ERROR(cudaStreamSynchronize(cuda_stream));

    ORT_RETURN_IF_ERROR(paged_attention_helper::CheckSequenceLengthAndPastValues(
        original_cum_q_pinned.get(),
        original_past_pinned.get(),
        parameters.batch_size,
        parameters.max_num_blocks_per_seq,
        parameters.block_size,
        parameters.token_count));
    ORT_RETURN_IF_ERROR(paged_attention_helper::CheckSequenceLengthValues(
        cum_q_pinned.get(),
        cum_kv_pinned.get(),
        parameters.batch_size,
        parameters.max_num_blocks_per_seq,
        parameters.block_size,
        parameters.token_count));

    for (int i = 0; i < parameters.batch_size; ++i) {
      const int q_len_i = cum_q_pinned.get()[i + 1] - cum_q_pinned.get()[i];
      if (q_len_i > max_query_len) {
        max_query_len = q_len_i;
      }
      const int kv_len_i = cum_kv_pinned.get()[i + 1] - cum_kv_pinned.get()[i];
      if (kv_len_i > max_kv_len) {
        max_kv_len = kv_len_i;
      }
    }
    total_kv_tokens = cum_kv_pinned.get()[parameters.batch_size];
    max_kv_len_lower_bound = max_kv_len;
    if (total_kv_tokens <= 0) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL,
                             "PagedAttention: total_kv_tokens is not positive (", total_kv_tokens,
                             ") for non-empty input.");
    }
    if (tree_parent_ids != nullptr && max_query_len > 32) {
      return MixedTreeBatchTooLongError(max_query_len);
    }
  }

  bool use_xqa_spec_dec = xqa_spec_dec_candidate && max_query_len > 1;
  bool use_xqa_decode = (xqa_candidate && max_query_len == 1) || use_xqa_spec_dec;
  // A step only the GQA kernel serves launches no XQA kernel, so it has no XQA shared-memory requirement to probe.
  const bool gqa_only_step = gqa_without_xqa || (gqa_without_spec_xqa && use_xqa_spec_dec);
  if (use_xqa_decode && !gqa_only_step) {
    // The kernel's dynamic shared-memory request is fixed at compile time for its target SM and
    // can exceed the opt-in limit of the device actually running it (e.g. a kernel JIT-compiled
    // from sm_90 PTX onto consumer Blackwell). Query it once per node -- it depends only on
    // head_size and the group size -- and fall back when it does not fit. The query is a
    // cudaMemcpyFromSymbol, which synchronizes and is therefore illegal during graph capture, so
    // skip XQA for that run and leave the result unresolved for a later non-capturing run.
    auto& xqa_smem_cache = use_xqa_spec_dec ? xqa_spec_dec_shared_memory_ok_ : xqa_shared_memory_ok_;
    int xqa_smem_ok = xqa_smem_cache.load(std::memory_order_relaxed);
    if (xqa_smem_ok < 0) {
      if (!onnxruntime::llm::common::isCapturing(cuda_stream)) {
        const size_t required_smem = use_xqa_spec_dec
                                         ? GetXQAPagedSpecDecRequiredSharedMemoryBytes(
                                               parameters.head_size, parameters.num_heads,
                                               parameters.kv_num_heads, xqa_kv_quant_type,
                                               std::is_same<T, BFloat16>::value)
                                         : GetXQAPagedRequiredSharedMemoryBytes(
                                               device_prop, parameters.head_size, parameters.num_heads,
                                               parameters.kv_num_heads, xqa_kv_quant_type,
                                               std::is_same<T, BFloat16>::value);
        const size_t shared_memory_limit = xqa_shared_memory_limit_for_test_ >= 0
                                               ? static_cast<size_t>(xqa_shared_memory_limit_for_test_)
                                               : device_prop.sharedMemPerBlockOptin;
        // A zero result means the selected CUDA image has no compatible XQA symbol or the symbol
        // query failed. Either case must use the portable fallback rather than attempting a launch.
        xqa_smem_ok = (required_smem != 0 && required_smem <= shared_memory_limit) ? 1 : 0;
        xqa_smem_cache.store(xqa_smem_ok, std::memory_order_relaxed);
      } else {
        xqa_smem_ok = 0;
      }
    }
    use_xqa_decode = (xqa_smem_ok != 0);
    use_xqa_spec_dec = use_xqa_decode && use_xqa_spec_dec;
  }
  // Decode and causal speculative verification (up to 16 query tokens per request) with a 16-row query group per KV
  // head: the split-KV tensor-core kernel replaces XQA (and its semaphore fill, speculative mask and V-scale / gate
  // epilogue) inside the XQA decode path. The split count depends on static shapes only.
  bool use_gqa_decode = false;
  int gqa_decode_splits = 1;
  if constexpr (std::is_same_v<T, BFloat16> && (kIsInt8Cache || std::is_same_v<TCACHE, uint8_t>)) {
    use_gqa_decode = use_xqa_decode && enable_gqa_decode_ &&
                     (use_xqa_spec_dec ? (parameters.is_causal && max_query_len_bound <= 16) : max_query_len == 1) &&
                     tree_parent_ids == nullptr && parameters.softcap == 0.0f && !parameters.use_smooth_softmax &&
                     v_quant_type_ == KVQuantizationType::PER_CHANNEL &&
                     PagedGqaDecodeSupported(parameters.num_heads, parameters.kv_num_heads, parameters.head_size,
                                             parameters.block_size);
    if (use_gqa_decode) {
      gqa_decode_splits = PagedGqaDecodeSplits(parameters.token_count, parameters.kv_num_heads,
                                               parameters.max_num_blocks_per_seq * parameters.block_size,
                                               parameters.local_window_size, device_prop.multiProcessorCount);
    }
  }
  if (gqa_only_step && !use_gqa_decode) {
    // No XQA kernel exists for this step: one the GQA kernel cannot take uses the portable paged kernels.
    use_xqa_decode = false;
    use_xqa_spec_dec = false;
  }
  if (fp16_xqa_eligible && cudnn_paged_eligible &&
      !use_cudnn_paged && !use_xqa_decode) {
    use_cudnn_paged = onnxruntime::cudnn_sdpa::try_build_paged_graph(
        parameters.batch_size,
        parameters.num_heads, parameters.kv_num_heads,
        parameters.head_size, parameters.head_size,
        parameters.num_blocks,
        parameters.block_size,
        parameters.max_num_blocks_per_seq,
        cudnn_scale,
        std::is_same<T, BFloat16>::value,
        GetCudnnHandle(context),
        ort_stream.get());
    if (use_cudnn_paged) {
      use_paged_decode = false;
      use_flash_attention = false;
    }
  }
  // Native-cache XQA promotion is speculative until the one-token-per-sequence and shared-memory
  // checks pass. Restore Flash for ragged decode steps and unsupported devices instead of leaving
  // them on the portable scalar paged-decode fallback. Dense KV staging was reserved above for
  // this fallback so unmapped pages remain masked. Skip when cuDNN paged
  // already won this step; the two selections would otherwise coexist for the corner case where
  // native XQA is opted in on a bf16 cache with head_size=256 / group_size=6 and max_query_len=1
  // (native_spec_xqa_eligible is a shape gate and stays true regardless of query length).
  if (!use_xqa_decode && !use_cudnn_paged && (fp16_xqa_eligible || native_spec_xqa_eligible) &&
      !tree_spec_dec_window && !kIsQuantizedCache && flash_eligible) {
    use_paged_decode = false;
    use_flash_attention = true;
  }
  if (tree_parent_ids != nullptr && !kv_append_only && max_query_len > 1 &&
      !use_paged_decode && !use_xqa_decode && !use_xqa_spec_dec) {
    if (max_query_len > 32) {
      return MixedTreeBatchTooLongError(max_query_len);
    }
    return ORT_MAKE_STATUS(
        ONNXRUNTIME, INVALID_ARGUMENT,
        "PagedAttention: tree_parent_ids with max_query_len > 1 requires PagedXqaSpecDec or the paged decode backend "
        "(max_query_len <= 32).");
  }
  if (kv_append_only) {
    use_cudnn_paged = false;
    use_paged_decode = false;
    use_xqa_decode = false;
    use_xqa_spec_dec = false;
    use_flash_attention = false;
    use_memory_efficient_attention = false;
  }
  if (!(use_xqa_decode && !use_xqa_spec_dec && tree_parent_ids == nullptr)) {
    ORT_RETURN_IF_ERROR(ensure_cumulative_seqlens_kv());
  }
  DUMP_STRING("Backend = ", kv_append_only         ? "kv append only"
                            : use_latent_attention ? "latent"
                            : use_xqa_decode       ? "paged decode (XQA)"
                            : use_cudnn_paged      ? "cuDNN paged SDPA"
                            : use_paged_decode     ? "paged decode"
                            : use_flash_attention  ? "flash attention"
                                                   : "memory efficient attention");

  if (!kv_append_only && !use_latent_attention && !use_paged_decode && !use_flash_attention &&
      !use_memory_efficient_attention && !use_cudnn_paged) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                           "PagedAttention requires FlashAttention (sm>=80, fp16/bf16, block_size a multiple of ",
                           flash_min_block_size, " for head_size ", parameters.head_size,
                           "), MemoryEfficientAttention (fp16 sm>=53, bf16 sm>=80, head_size<=1024 and %8==0), "
                           "cuDNN paged SDPA (cuDNN>=9.5, sm>=90, fp16/bf16 one-token decode with attention_metadata), "
                           "or the paged decode kernel (fp16/bf16, decode-shaped batch, i.e. "
                           "token_count <= batch_size; this step has token_count=",
                           parameters.token_count, " and batch_size=", parameters.batch_size,
                           ") to be available. Check ORT_DISABLE_FLASH_ATTENTION / "
                           "ORT_DISABLE_MEMORY_EFFICIENT_ATTENTION / ORT_DISABLE_DECODER_ATTENTION / "
                           "ORT_ENABLE_CUDNN_FLASH_ATTENTION env vars and "
                           "dtype/head_size/block_size.");
  }

  // The attention-sink epilogue rescales the output using FlashAttention's log-sum-exp, which the
  // CUTLASS memory-efficient kernel does not expose. The decode kernel folds the sink straight into
  // its softmax denominator, so only the MEA path has to fail loudly here.
  if (parameters.use_smooth_softmax && use_memory_efficient_attention) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                           "PagedAttention: 'head_sink' is only supported by the FlashAttention "
                           "and paged decode backends, but the MemoryEfficientAttention backend was selected "
                           "(head_size=",
                           parameters.head_size, ", block_size=", parameters.block_size,
                           "). FlashAttention requires sm>=80, fp16/bf16 and block_size a multiple of ",
                           flash_min_block_size, ".");
  }

  size_t softmax_lse_bytes = 0;
#if USE_FLASH_ATTENTION
  if (use_flash_attention && !use_int8_direct_tc_prefill) {
    softmax_lse_bytes = onnxruntime::flash::get_softmax_lse_size(parameters.token_count,
                                                                 parameters.num_heads);
  }
#endif
  auto softmax_lse_buffer = GetScratchBuffer<void>(softmax_lse_bytes, GetComputeStream(context));

  int flash_num_splits = 0;
  IAllocatorUniquePtr<void> flash_softmax_lse_accum_buffer;
  IAllocatorUniquePtr<void> flash_out_accum_buffer;
#if USE_FLASH_ATTENTION
  // A single sequence's speculative or block-drafting step carries a few query tokens, one row
  // block per head, which leaves most SMs idle unless the keys are split as well.
  const bool flash_single_sequence_split_kv =
      parameters.batch_size == 1 && max_query_len > 1 && max_query_len <= kFlashSplitKvMaxQueryLength;
  const bool use_flash_split_kv =
      use_flash_attention &&
      !parameters.use_smooth_softmax &&
      ((parameters.token_count == parameters.batch_size && max_query_len == 1 &&
        parameters.local_window_size <= 0) ||
       flash_single_sequence_split_kv);
  if (use_flash_split_kv) {
    // The combine kernel costs more than it saves for short decode contexts, even when a high
    // query-head count makes the occupancy heuristic select two splits. The upper bound sizes the
    // workspaces, while the replay-wide lower bound proves splitting is worthwhile on every replay.
    // A local window caps the keys the step reads, however long the cached sequence is.
    const int window_kv_cap = parameters.local_window_size > 0
                                  ? parameters.local_window_size + max_query_len
                                  : std::numeric_limits<int>::max();
    const int split_kv_len = std::min(max_kv_len, window_kv_cap);
    if (std::min(max_kv_len_lower_bound, window_kv_cap) > kFlashSplitKvMinSequenceLength) {
      const auto [num_splits, softmax_lse_accum_bytes, out_accum_bytes] =
          onnxruntime::flash::get_num_splits_and_buffer_sizes(
              parameters.batch_size, max_query_len, split_kv_len, parameters.num_heads,
              parameters.head_size, device_prop.multiProcessorCount);
      flash_num_splits = static_cast<int>(num_splits);
      flash_softmax_lse_accum_buffer =
          GetScratchBuffer<void>(softmax_lse_accum_bytes, GetComputeStream(context));
      flash_out_accum_buffer =
          GetScratchBuffer<void>(out_accum_bytes, GetComputeStream(context));
    }
  }
#else
  ORT_UNUSED_PARAMETER(max_kv_len_lower_bound);
#endif

  if (!kv_append_only && needs_dense_kv) {
    const size_t gather_elems = static_cast<size_t>(total_kv_tokens) *
                                gathered_num_heads * parameters.head_size;
    gathered_key_buffer = GetScratchBuffer<void>(sizeof(T) * gather_elems, GetComputeStream(context));
    gathered_value_buffer = GetScratchBuffer<void>(sizeof(T) * gather_elems, GetComputeStream(context));
  }

  // Split-KV workspaces for the decode kernel: one partial (accumulator, max, denominator) per
  // split. Splitting only pays off when there are too few (token, head) pairs to fill the GPU.
  int num_splits = 1;
  IAllocatorUniquePtr<void> decode_partial_out_buffer;
  IAllocatorUniquePtr<void> decode_partial_max_buffer;
  IAllocatorUniquePtr<void> decode_partial_sum_buffer;
  if (use_paged_decode && !use_xqa_decode) {
    const bool use_grouped_tc_int8_decode =
        std::is_same_v<T, BFloat16> && std::is_same_v<TCACHE, int8_t> &&
        parameters.head_size == 128 && group_size >= 1 && group_size <= 4 &&
        device_prop.major >= 8 && bf16_tc_supported_ &&
        reinterpret_cast<uintptr_t>(key_cache->DataRaw()) % 8 == 0 &&
        reinterpret_cast<uintptr_t>(value_cache->DataRaw()) % 8 == 0;
    data.bf16_tc_supported = bf16_tc_supported_;
    const int eff_kv_len = parameters.local_window_size > 0
                               ? std::min(max_kv_len, parameters.local_window_size + max_query_len)
                               : max_kv_len;
    if (use_grouped_tc_int8_decode) {
      const int base_ctas = std::max(1, parameters.batch_size * parameters.kv_num_heads);
      const int splits_per_wave = std::max(1, device_prop.multiProcessorCount / base_ctas);
      const int max_by_len = (eff_kv_len + 127) / 128;
      int raw = std::clamp(std::min(splits_per_wave * 3, max_by_len), 1, 48);
      if (raw > splits_per_wave) {
        const int waves = raw / splits_per_wave;
        const int rem = raw - waves * splits_per_wave;
        if (rem > 0 && rem < (splits_per_wave + 1) / 2) {
          raw = waves * splits_per_wave;
        }
      }
      num_splits = raw;
    } else {
      num_splits = ComputePagedDecodeSplits(parameters.token_count, parameters.num_heads, eff_kv_len,
                                            device_prop.multiProcessorCount);
    }
    const size_t rows = static_cast<size_t>(num_splits) * parameters.token_count * parameters.num_heads;
    decode_partial_out_buffer =
        GetScratchBuffer<void>(sizeof(float) * rows * parameters.head_size, GetComputeStream(context));
    decode_partial_max_buffer = GetScratchBuffer<void>(sizeof(float) * rows, GetComputeStream(context));
    decode_partial_sum_buffer = GetScratchBuffer<void>(sizeof(float) * rows, GetComputeStream(context));
  }

  // XQA scratch: semaphores + the multi-block (Flash Decoding) partials, the optional expanded page
  // table and the fp32 attention sinks. A native 128-token block
  // table is already in XQA page units and is passed through without an allocation.
  IAllocatorUniquePtr<void> xqa_workspace_buffer;
  IAllocatorUniquePtr<void> xqa_page_table_buffer;
  IAllocatorUniquePtr<void> xqa_query_buffer;
  IAllocatorUniquePtr<void> xqa_head_sink_buffer;
  IAllocatorUniquePtr<void> xqa_k_scale_norm_buffer;
  IAllocatorUniquePtr<void> xqa_spec_dec_mask_buffer;
  size_t xqa_workspace_bytes = 0;
  int xqa_max_pages_per_seq = 0;
  bool xqa_page_table_expanded = false;
  IAllocatorUniquePtr<void> gqa_partial_o_buffer;
  IAllocatorUniquePtr<void> gqa_partial_ml_buffer;
  if (use_gqa_decode && gqa_decode_splits > 1) {
    gqa_partial_o_buffer = GetScratchBuffer<void>(
        PagedGqaDecodePartialOutBytes(parameters.token_count, parameters.kv_num_heads, gqa_decode_splits),
        GetComputeStream(context));
    gqa_partial_ml_buffer = GetScratchBuffer<void>(
        PagedGqaDecodePartialMlBytes(parameters.token_count, parameters.kv_num_heads, gqa_decode_splits),
        GetComputeStream(context));
  }
  if (use_xqa_decode) {
    const int pages_per_block = parameters.block_size / kXqaTokensPerPage;
    xqa_page_table_expanded = pages_per_block > 1 && !use_gqa_decode;
    xqa_max_pages_per_seq = parameters.max_num_blocks_per_seq * pages_per_block;
    xqa_workspace_bytes = use_xqa_spec_dec
                              ? GetXQAPagedSpecDecWorkspaceSize(
                                    device_prop, parameters.batch_size, parameters.num_heads,
                                    parameters.kv_num_heads, parameters.head_size,
                                    xqa_max_pages_per_seq, max_query_len, xqa_kv_quant_type,
                                    std::is_same<T, BFloat16>::value)
                              : GetXQAScratchSize(
                                    device_prop, parameters.batch_size, parameters.num_heads,
                                    parameters.kv_num_heads, parameters.head_size,
                                    xqa_max_pages_per_seq * kXqaTokensPerPage,
                                    int4_xqa_eligible ? XqaQuantType::kNone : xqa_kv_quant_type,
                                    std::is_same<T, BFloat16>::value);
    if (use_gqa_decode) {
      xqa_workspace_bytes = 0;  // no XQA launch, semaphores or multi-block partials
    }
    xqa_workspace_buffer = GetScratchBuffer<void>(xqa_workspace_bytes, GetComputeStream(context));
    if (xqa_page_table_expanded) {
      xqa_page_table_buffer = GetScratchBuffer<void>(
          sizeof(int) * static_cast<size_t>(parameters.batch_size) * xqa_max_pages_per_seq,
          GetComputeStream(context));
    }
    if (parameters.use_smooth_softmax && head_sink != nullptr) {
      xqa_head_sink_buffer = GetScratchBuffer<void>(sizeof(float) * parameters.num_heads,
                                                    GetComputeStream(context));
    }
    if (per_channel_k) {
      // The k_scale fold writes a scaled copy of Q, which may otherwise alias a const graph input.
      const size_t q_elements = static_cast<size_t>(parameters.token_count) *
                                parameters.num_heads * parameters.head_size;
      xqa_query_buffer = GetScratchBuffer<void>(sizeof(CudaT) * q_elements, GetComputeStream(context));
      xqa_k_scale_norm_buffer = GetScratchBuffer<void>(sizeof(float), GetComputeStream(context));
    }
    if (use_xqa_spec_dec && !use_gqa_decode) {
      const size_t mask_words = static_cast<size_t>(parameters.token_count) * ((max_query_len + 31) / 32);
      xqa_spec_dec_mask_buffer = GetScratchBuffer<void>(sizeof(uint32_t) * mask_words, GetComputeStream(context));
    }
  }

#if USE_MEMORY_EFFICIENT_ATTENTION
  if (!kv_append_only && use_memory_efficient_attention) {
    if (MemoryEfficientAttentionParams::need_workspace(parameters.head_size, sizeof(T) == sizeof(float))) {
      // MEA output accumulator is float32 regardless of input dtype (see GQA pattern at
      // group_query_attention.cc:482); use sizeof(float), not sizeof(T).
      const size_t fmha_elems = static_cast<size_t>(parameters.token_count) *
                                parameters.num_heads * parameters.head_size;
      fmha_buffer = GetScratchBuffer<void>(sizeof(float) * fmha_elems, GetComputeStream(context));
    }
  }
#endif

  // cuDNN paged SDPA needs compacted page tables and their mapped per-sequence KV lengths.
  IAllocatorUniquePtr<void> cudnn_seqlens_kv_buffer;
  IAllocatorUniquePtr<int> cudnn_block_table_buffer;
  if (use_cudnn_paged) {
    cudnn_seqlens_kv_buffer = GetScratchBuffer<void>(
        sizeof(int) * static_cast<size_t>(parameters.batch_size), GetComputeStream(context));
    cudnn_block_table_buffer =
        GetScratchBuffer<int>(block_table_element_count, GetComputeStream(context));
    ORT_RETURN_IF_ERROR(LaunchPrepareCudnnBlockTable(
        active_block_table, cudnn_block_table_buffer.get(),
        cumulative_seqlens_kv_ptr,
        reinterpret_cast<int*>(cudnn_seqlens_kv_buffer.get()),
        active_sequence_validity, block_table_element_count,
        parameters.batch_size, parameters.max_num_blocks_per_seq,
        parameters.block_size, cuda_stream));
  }

  // Print debug info
  if (kernel_options_->AllowDebugInfo()) {
    AttentionKernelDebugInfo debug_info;
    debug_info.use_latent_attention = use_latent_attention;
    debug_info.use_xqa = use_xqa_decode && !use_gqa_decode;
    debug_info.use_gqa_tc_decode = use_gqa_decode;
    debug_info.use_flash_attention = use_flash_attention;
    debug_info.use_efficient_attention = use_memory_efficient_attention;
    debug_info.use_decoder_attention = use_paged_decode && !use_xqa_decode;
    debug_info.use_cudnn_flash_attention = use_cudnn_paged;
    if (use_flash_attention) {
      debug_info.num_splits = std::max(1, flash_num_splits);
    } else if (use_paged_decode && !use_xqa_decode) {
      debug_info.num_splits = num_splits;
    } else if (use_gqa_decode) {
      debug_info.num_splits = gqa_decode_splits;
    }
    debug_info.gqa_group_size = parameters.num_heads / parameters.kv_num_heads;
    debug_info.effective_kv_length_bound =
        parameters.local_window_size > 0 ? std::min(max_kv_len, parameters.local_window_size) : max_kv_len;
    if (use_xqa_decode && !use_gqa_decode) {
      debug_info.xqa_page_table_expanded = xqa_page_table_expanded;
    }

    debug_info.Print("PagedAttention",
                     this->Node().Name(),
                     std::is_same<T, MLFloat16>::value,
                     std::is_same<T, BFloat16>::value,
                     use_int8_paged_prefill);
  }

  // Set up data struct for kernel launch
  data.query = reinterpret_cast<const CudaT*>(query->Data<T>());
  data.key = key == nullptr ? nullptr : reinterpret_cast<const CudaT*>(key->Data<T>());
  data.value = value == nullptr ? nullptr : reinterpret_cast<const CudaT*>(value->Data<T>());
  data.key_cache = reinterpret_cast<CudaTCache*>(const_cast<TCACHE*>(key_cache->Data<TCACHE>()));
  // Absent in LATENT mode, where V is a slice of key_cache and ReshapeAndCache skips the V store.
  data.value_cache = value_cache == nullptr
                         ? nullptr
                         : reinterpret_cast<CudaTCache*>(const_cast<TCACHE*>(value_cache->Data<TCACHE>()));
  data.k_scale = k_scale == nullptr ? nullptr : k_scale->Data<float>();
  data.v_scale = v_scale == nullptr ? nullptr : v_scale->Data<float>();
  data.cumulative_seqlens_q = active_cumulative_seqlens_q;
  data.past_seqlens = active_past_seqlens;
  data.sequence_validity = active_sequence_validity;
  data.cumulative_seqlens_kv = cumulative_seqlens_kv_ptr;
  data.block_table = active_block_table;
  data.cudnn_block_table =
      use_cudnn_paged ? cudnn_block_table_buffer.get() : nullptr;
  data.slot_mapping = slot_mapping == nullptr ? nullptr : reinterpret_cast<const int*>(slot_mapping->Data<int>());
  data.head_sink = head_sink == nullptr ? nullptr : reinterpret_cast<const CudaT*>(head_sink->Data<T>());
  data.q_norm_weight = q_norm_weight == nullptr ? nullptr : reinterpret_cast<const CudaT*>(q_norm_weight->Data<T>());
  data.k_norm_weight = k_norm_weight == nullptr ? nullptr : reinterpret_cast<const CudaT*>(k_norm_weight->Data<T>());
  data.output = reinterpret_cast<CudaT*>(output->MutableData<T>());
  data.output_gate = output_gate == nullptr ? nullptr : reinterpret_cast<const CudaT*>(output_gate->Data<T>());
  if (output_gate_packed_) {
    // The gate occupies the trailing num_heads * head_size channels of every packed query row.
    data.output_gate = reinterpret_cast<const CudaT*>(query->Data<T>()) +
                       static_cast<size_t>(parameters.num_heads + 2 * parameters.kv_num_heads) * parameters.head_size;
    data.output_gate_stride = parameters.packed_qkv_stride;
  }
  data.use_flash_attention = use_flash_attention;
  data.use_int8_paged_prefill = use_int8_paged_prefill;
  data.use_int8_vectorized_gather =
      use_flash_attention && kIsInt8Cache && parameters.head_size % 8 == 0 &&
      max_query_len > 8 && parameters.batch_size <= 65535;
  data.use_int8_tiled_prefill =
      data.use_int8_vectorized_gather && flash_num_splits <= 1 && parameters.head_size == 128 &&
      parameters.kv_num_heads == 8 && group_size == 6 && parameters.is_causal &&
      UseInt8PrefillTile64ForDevice(device_prop.major * 10 + device_prop.minor) &&
      parameters.softcap == 0.0f &&
      k_quant_type_ == KVQuantizationType::PER_CHANNEL && v_quant_type_ == KVQuantizationType::PER_CHANNEL;
  data.use_memory_efficient_attention = use_memory_efficient_attention;
  data.use_paged_decode = use_paged_decode;
  data.use_xqa_decode = use_xqa_decode;
  data.use_xqa_spec_dec = use_xqa_spec_dec;
  data.use_gqa_decode = use_gqa_decode;
  data.gqa_decode_splits = gqa_decode_splits;
  data.gqa_partial_o = reinterpret_cast<float*>(gqa_partial_o_buffer.get());
  data.gqa_partial_ml = reinterpret_cast<float*>(gqa_partial_ml_buffer.get());
  data.use_cudnn_paged = use_cudnn_paged;
  if (softmax_lse_buffer != nullptr) {
    // FlashAttention always writes fp32 log-sum-exp, independent of T.
    data.softmax_lse = reinterpret_cast<float*>(softmax_lse_buffer.get());
  }
  data.flash_num_splits = flash_num_splits;
  data.flash_softmax_lse_accum = reinterpret_cast<float*>(flash_softmax_lse_accum_buffer.get());
  data.flash_out_accum = reinterpret_cast<float*>(flash_out_accum_buffer.get());
  data.max_kv_len = max_kv_len;
  if (workspace_buffer != nullptr) {
    data.workspace_buffer = reinterpret_cast<CudaT*>(workspace_buffer.get());
  }
  if (parameters.do_rotary) {
    data.cos_cache = reinterpret_cast<const CudaT*>(cos_cache->Data<T>());
    data.sin_cache = reinterpret_cast<const CudaT*>(sin_cache->Data<T>());
    data.rotary_cache_length = static_cast<int>(cos_cache->Shape()[0]);
  }
  data.max_query_len = max_query_len;  // consumed by all backends
  if (needs_dense_kv) {
    data.gathered_key = reinterpret_cast<CudaT*>(gathered_key_buffer.get());
    data.gathered_value = reinterpret_cast<CudaT*>(gathered_value_buffer.get());
    data.total_kv_tokens = total_kv_tokens;
  }
  if (use_paged_decode && !use_xqa_decode) {
    data.decode_partial_out = reinterpret_cast<float*>(decode_partial_out_buffer.get());
    data.decode_partial_max = reinterpret_cast<float*>(decode_partial_max_buffer.get());
    data.decode_partial_sum = reinterpret_cast<float*>(decode_partial_sum_buffer.get());
    data.num_splits = num_splits;
  }
  if (use_xqa_decode) {
    data.xqa_workspace = xqa_workspace_buffer.get();
    data.xqa_workspace_size = xqa_workspace_bytes;
    data.xqa_page_table_scratch = reinterpret_cast<int*>(xqa_page_table_buffer.get());
    data.xqa_query = reinterpret_cast<CudaT*>(xqa_query_buffer.get());
    data.xqa_head_sink = reinterpret_cast<float*>(xqa_head_sink_buffer.get());
    data.xqa_k_scale_norm = reinterpret_cast<float*>(xqa_k_scale_norm_buffer.get());
    data.xqa_spec_dec_mask = reinterpret_cast<uint32_t*>(xqa_spec_dec_mask_buffer.get());
  }
  data.tree_parent_ids = tree_parent_ids == nullptr ? nullptr : tree_parent_ids->Data<int32_t>();
  data.tree_row_invalid = tree_row_invalid.get();
  if (use_memory_efficient_attention && fmha_buffer != nullptr) {
    data.fmha_buffer = reinterpret_cast<CudaT*>(fmha_buffer.get());
  }

  if (use_cudnn_paged) {
    data.cudnn_allocator = Info().GetAllocator(OrtMemType::OrtMemTypeDefault);
    if (!data.cudnn_allocator) {
      ORT_RETURN_IF_ERROR(context->GetTempSpaceAllocator(&data.cudnn_allocator));
    }
    data.cudnn_handle = static_cast<void*>(GetCudnnHandle(context));
    data.cudnn_scale = cudnn_scale;
    data.cudnn_debug_info = kernel_options_->AllowDebugInfo();
    data.cudnn_seqlens_kv = reinterpret_cast<int*>(cudnn_seqlens_kv_buffer.get());
  }

  if (kv_append_only) {
    CudaT* unused_q = nullptr;
    ORT_RETURN_IF_ERROR((PreparePagedAttentionQueryAndCache<CudaT, CudaTCache>(
        device_prop, ort_stream.get(), parameters, data,
        &unused_q, nullptr, nullptr, nullptr, nullptr)));
    if (output->SizeInBytes() > 0) {
      CUDA_RETURN_IF_ERROR(cudaMemsetAsync(output->MutableDataRaw(), 0, output->SizeInBytes(), cuda_stream));
      if (data.tree_row_invalid != nullptr) {
        ORT_RETURN_IF_ERROR(LaunchMaskInvalidTreeRowOutputs<CudaT>(
            data.output, data.tree_row_invalid, data.cumulative_seqlens_q,
            parameters.batch_size, parameters.v_hidden_size, cuda_stream));
      }
    }
    return Status::OK();
  }

  cublasHandle_t cublas = GetCublasHandle(context);

  ORT_RETURN_IF_ERROR((QkvToContext<CudaT, CudaTCache>(
      device_prop, cublas, ort_stream.get(), parameters, data)));
  if (data.output_gate != nullptr && !data.output_gate_applied) {
    ORT_RETURN_IF_ERROR(LaunchSigmoidOutputGate<CudaT>(
        data.output, data.output_gate, output->Shape().Size(), parameters.v_hidden_size,
        data.output_gate_stride > 0 ? data.output_gate_stride : parameters.v_hidden_size, cuda_stream));
  }
  return Status::OK();
}

}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
