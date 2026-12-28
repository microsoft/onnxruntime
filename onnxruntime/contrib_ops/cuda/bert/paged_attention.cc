// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <algorithm>
#include <cmath>
#include <limits>
#include <tuple>
#include <utility>

#include "core/common/safeint.h"
#include "core/providers/cuda/cuda_common.h"
#include "core/platform/env_var_utils.h"
#include "core/session/onnxruntime_session_options_config_keys.h"
#include "contrib_ops/cuda/cuda_session_options.h"
#include "contrib_ops/cpu/utils/dump_tensor.h"
#include "contrib_ops/cuda/utils/dump_cuda_tensor.h"
#include "contrib_ops/cuda/bert/paged_attention_impl.h"
#include "contrib_ops/cuda/bert/paged_attention.h"
#include "contrib_ops/cuda/math/nvfp4_terms.h"
#include "contrib_ops/cuda/bert/tree_parent_ids_cuda_helper.h"
#include "contrib_ops/cpu/bert/paged_attention_helper.h"
#include "contrib_ops/cuda/bert/flash_attention/flash_api.h"
#include "contrib_ops/cuda/bert/cutlass_fmha/memory_efficient_attention.h"
#include "contrib_ops/cuda/bert/cudnn_fmha/cudnn_flash_attention.h"
#include "contrib_ops/cuda/bert/xqa/xqa_paged_loader.h"
#include "contrib_ops/cuda/bert/paged_block_attention.h"
#include "contrib_ops/cuda/bert/paged_gqa_decode.h"
#include "contrib_ops/cuda/llm/common/cuda_runtime_utils.h"

using namespace onnxruntime::cuda;
using namespace ::onnxruntime::common;
using namespace ONNX_NAMESPACE;

namespace onnxruntime {
namespace contrib {
namespace cuda {

// Optional input and output of PagedAttention for its output in NVFP4 values.
constexpr int kEncodingScaleInput = 25;
constexpr int kEncodedOutput = 5;
constexpr int kFlashSplitKvMinSequenceLength = 512;
// cuDNN prefill: the smallest query count it takes (shorter steps stay on FlashAttention) and the smallest key capacity
// of its graphs (the key capacity does not affect their speed, so one graph covers every context up to 1M keys).
constexpr int kCudnnPrefillMinQueries = 1024;
constexpr int kCudnnPrefillMaxPow2Queries = 8192;
constexpr int kCudnnPrefillMinKeys = 1 << 20;
// The split-KV kernel's row block: a single-sequence step with more query tokens than this would
// already launch several row blocks per head.
constexpr int kFlashSplitKvMaxQueryLength = 64;

#if defined(USE_FP8_KV_CACHE) && !defined(DISABLE_FLOAT8_TYPES)
#define KV_SCALE_TYPE_CONSTRAINTS BuildKernelDefConstraints<float, MLFloat16, uint8_t, Float8E4M3FN>()
#else
#define KV_SCALE_TYPE_CONSTRAINTS BuildKernelDefConstraints<float, MLFloat16, uint8_t>()
#endif

#define REGISTER_KERNEL_TYPED_KV_TAG(T, TK, TV, TAG)                                      \
  ONNX_OPERATOR_TYPED_KERNEL_EX(                                                          \
      PagedAttention,                                                                     \
      kMSDomain,                                                                          \
      1,                                                                                  \
      TAG,                                                                                \
      kCudaExecutionProvider,                                                             \
      (*KernelDefBuilder::Create())                                                       \
          .TypeConstraint("T", DataTypeImpl::GetTensorType<T>())                          \
          .TypeConstraint("T_CACHE_K", DataTypeImpl::GetTensorType<TK>())                 \
          .TypeConstraint("T_CACHE_V", DataTypeImpl::GetTensorType<TV>())                 \
          .TypeConstraint("T_K_SCALE", KV_SCALE_TYPE_CONSTRAINTS)                         \
          .TypeConstraint("T_V_SCALE", KV_SCALE_TYPE_CONSTRAINTS)                         \
          .TypeConstraint("T_PARAM", DataTypeImpl::GetTensorType<float>())                \
          .TypeConstraint("S", DataTypeImpl::GetTensorType<int32_t>())                    \
          .TypeConstraint("TI64", DataTypeImpl::GetTensorType<int64_t>())                 \
          .InputMemoryType(OrtMemTypeCPUInput, 16)                                        \
          .InputMemoryType(OrtMemTypeCPUInput, kv_cache::kPagedCptcCacheGenerationInput), \
      PagedAttention<T, TK, TV>);

#define REGISTER_KERNEL_TYPED(T, TCACHE) REGISTER_KERNEL_TYPED_KV_TAG(T, TCACHE, TCACHE, T##_##TCACHE)
#define REGISTER_KERNEL_TYPED_KV(T, TK, TV) REGISTER_KERNEL_TYPED_KV_TAG(T, TK, TV, T##_##TK##_##TV)

REGISTER_KERNEL_TYPED(MLFloat16, MLFloat16)
REGISTER_KERNEL_TYPED(BFloat16, BFloat16)
REGISTER_KERNEL_TYPED(BFloat16, MLFloat16)
// BF16 K with FP16 V ("k=bf16|v=fp16")
REGISTER_KERNEL_TYPED_KV(BFloat16, BFloat16, MLFloat16)
REGISTER_KERNEL_TYPED(MLFloat16, int8_t)
REGISTER_KERNEL_TYPED(BFloat16, int8_t)
#ifdef USE_INT4_KV_CACHE
REGISTER_KERNEL_TYPED(MLFloat16, uint8_t)
REGISTER_KERNEL_TYPED(BFloat16, uint8_t)
#endif
#if defined(USE_FP8_KV_CACHE) && !defined(DISABLE_FLOAT8_TYPES)
REGISTER_KERNEL_TYPED(MLFloat16, Float8E4M3FN)
REGISTER_KERNEL_TYPED(BFloat16, Float8E4M3FN)
#ifdef USE_INT4_KV_CACHE
// k8v4 preset: FP8 E4M3 K, NVFP4 uint8 V
REGISTER_KERNEL_TYPED_KV(MLFloat16, Float8E4M3FN, uint8_t)
REGISTER_KERNEL_TYPED_KV(BFloat16, Float8E4M3FN, uint8_t)
#endif
#endif

#undef KV_SCALE_TYPE_CONSTRAINTS
#undef REGISTER_KERNEL_TYPED_KV_TAG
#undef REGISTER_KERNEL_TYPED_KV
#undef REGISTER_KERNEL_TYPED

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

template <typename T, typename TK, typename TV>
PagedAttention<T, TK, TV>::PagedAttention(const OpKernelInfo& info)
    : CudaKernel(info) {
  const auto& node = this->Node();
  const auto has_output = [&](size_t index) {
#ifdef BUILD_CUDA_EP_AS_PLUGIN
    return node.OutputExists(index);
#else
    const auto& outputs = node.OutputDefs();
    return index < outputs.size() && outputs[index]->Exists();
#endif
  };
  ORT_ENFORCE(!has_output(3) || InputExists(info, 14), "k_scale is required when k_scale_out is present.");
  ORT_ENFORCE(!has_output(4) || InputExists(info, 15), "v_scale is required when v_scale_out is present.");
  int64_t num_heads = 0;
  int64_t kv_num_heads = 0;
  ORT_ENFORCE(info.GetAttr("num_heads", &num_heads).IsOK() && num_heads > 0);
  ORT_ENFORCE(info.GetAttr("kv_num_heads", &kv_num_heads).IsOK() && kv_num_heads > 0 && num_heads % kv_num_heads == 0);
  ORT_ENFORCE(num_heads <= std::numeric_limits<int>::max() && kv_num_heads <= std::numeric_limits<int>::max(),
              "PagedAttention: num_heads and kv_num_heads must fit in int32.");
  num_heads_ = static_cast<int>(num_heads);
  kv_num_heads_ = static_cast<int>(kv_num_heads);
  local_window_size_ = static_cast<int>(info.GetAttrOrDefault<int64_t>("local_window_size", -1));
  is_causal_ = info.GetAttrOrDefault<int64_t>("is_causal", 1) == 1;
  do_rotary_ = info.GetAttrOrDefault<int64_t>("do_rotary", 0) == 1;
  {
    const Tensor* constant = nullptr;
    k_scale_constant_ = info.TryGetConstantInput(14, &constant);
    if (has_output(kEncodedOutput)) {
      encoding_terms_ = static_cast<int>(info.GetAttrOrDefault<int64_t>("terms", static_cast<int64_t>(0)));
      ORT_ENFORCE(encoding_terms_ == 2 || encoding_terms_ == 3, "PagedAttention: encoded_output needs terms = 2 or 3.");
      ORT_ENFORCE(info.TryGetConstantInput(kEncodingScaleInput, &constant),
                  "PagedAttention: encoded_output needs a constant encoding_scale.");
      ORT_ENFORCE(!InputExists(info, 17), "PagedAttention: encoded_output is not supported with rel_query.");
    }
    qk_norm_weights_constant_ = info.TryGetConstantInput(12, &constant) && info.TryGetConstantInput(13, &constant);
  }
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

  const std::string k_fmt_str = info.GetAttrOrDefault<std::string>("k_cache_format", "");
  const std::string v_fmt_str = info.GetAttrOrDefault<std::string>("v_cache_format", "");
  if (!k_fmt_str.empty()) {
    std::string err;
    ORT_ENFORCE(kv_cache::ParseKvFormat(k_fmt_str, k_format_, err),
                "PagedAttention: invalid k_cache_format '", k_fmt_str, "': ", err);
  }
  if (!v_fmt_str.empty()) {
    std::string err;
    ORT_ENFORCE(kv_cache::ParseKvFormat(v_fmt_str, v_format_, err),
                "PagedAttention: invalid v_cache_format '", v_fmt_str, "': ", err);
  }
  // An explicit INT4 format states the logical type of its packed uint8 cache, so *_cache_dtype may be omitted.
  // Legacy nodes without a format still need the explicit dtype.
  for (auto [format, dtype] : {std::pair{&k_format_, &k_cache_dtype_}, std::pair{&v_format_, &v_cache_dtype_}}) {
    if (*dtype == KVCacheDataType::DEFAULT && !format->IsAuto() && format->element == kv_cache::KvLogicalType::kInt4) {
      *dtype = KVCacheDataType::INT4;
    }
  }
  constexpr int32_t kIoType = std::is_same_v<T, BFloat16> ? kv_cache::kDataTypeBFloat16 : kv_cache::kDataTypeFloat16;
  auto cache_type_code = [](auto* tag) constexpr -> int32_t {
    using TC = std::remove_pointer_t<decltype(tag)>;
    if constexpr (std::is_same_v<TC, MLFloat16>) {
      return kv_cache::kDataTypeFloat16;
    } else if constexpr (std::is_same_v<TC, BFloat16>) {
      return kv_cache::kDataTypeBFloat16;
    } else if constexpr (std::is_same_v<TC, int8_t>) {
      return kv_cache::kDataTypeInt8;
    } else if constexpr (std::is_same_v<TC, uint8_t>) {
      return kv_cache::kDataTypeUint8;
    }
#if !defined(DISABLE_FLOAT8_TYPES)
    else if constexpr (std::is_same_v<TC, Float8E4M3FN>) {
      return kv_cache::kDataTypeFloat8E4M3FN;
    }
#endif
    else {
      return kv_cache::kDataTypeUndefined;
    }
  };
  // Formats the tuned backends already serve (native, static-scale int8/fp8/int4) stay on the production
  // path; everything else runs on the experimental KvFormat kernels; unimplemented formats are rejected.
  auto side_needs_format_path = [&](const kv_cache::KvFormat& f, int32_t bound_storage_type,
                                    KVQuantizationType quant, const char* side) {
    if (f.IsAuto()) return false;
    const auto info = kv_cache::ClassifyKvSideCodec(f, kIoType);
    if (info.kind == kv_cache::KvSideCodecKind::kUnsupported) {
      ORT_NOT_IMPLEMENTED("PagedAttention (CUDA): ", side, " cache format '", kv_cache::KvFormatToString(f),
                          "' is not implemented: ", info.reason);
    }
    if (!kv_cache::IsStandardPagedKvSideCodec(info)) {
      return true;
    }
    ORT_ENFORCE(kv_cache::KvSideCodecStorageType(info.kind) == bound_storage_type,
                "PagedAttention (CUDA): ", side, " cache format '", kv_cache::KvFormatToString(f),
                "' does not match the bound cache tensor element type.");
    const KVQuantizationType expected_quant =
        (info.kind == kv_cache::KvSideCodecKind::kFp16 || info.kind == kv_cache::KvSideCodecKind::kBf16)
            ? KVQuantizationType::NONE
            : (info.static_per_channel ? KVQuantizationType::PER_CHANNEL : KVQuantizationType::PER_TENSOR);
    ORT_ENFORCE(quant == expected_quant,
                "PagedAttention (CUDA): ", side, " cache format '", kv_cache::KvFormatToString(f),
                "' does not match its quantization granularity attribute.");
    return false;
  };
  const bool k_needs_new =
      side_needs_format_path(k_format_, cache_type_code(static_cast<TK*>(nullptr)), k_quant_type_, "key");
  const bool v_needs_new =
      side_needs_format_path(v_format_, cache_type_code(static_cast<TV*>(nullptr)), v_quant_type_, "value");
  auto check_legacy_side = [](const kv_cache::KvFormat& f, KVQuantizationType quant, KVCacheDataType logical,
                              KVCacheDataType storage, const char* dtype_attr, const char* format_attr) {
    if (!f.IsAuto()) return;
    if (quant == KVQuantizationType::PER_GROUP || logical == KVCacheDataType::FLOAT4E2M1) {
      ORT_NOT_IMPLEMENTED("PagedAttention (CUDA): PER_GROUP or float4e2m1 requires the ", format_attr, " attribute.");
    }
    ORT_THROW_IF_ERROR(paged_attention_helper::CheckKVCacheDataType(logical, storage, dtype_attr));
  };
  check_legacy_side(k_format_, k_quant_type_, k_cache_dtype_, CacheStorageDataType<TK>(),
                    "k_cache_dtype", "k_cache_format");
  if (InputExists(info, 4)) {
    check_legacy_side(v_format_, v_quant_type_, v_cache_dtype_, CacheStorageDataType<TV>(),
                      "v_cache_dtype", "v_cache_format");
  }
  auto has_dynamic_scales = [](const kv_cache::KvFormat& f, KVQuantizationType quant, KVCacheDataType storage) {
    return f.IsAuto() ? quant == KVQuantizationType::PER_TOKEN_HEAD &&
                            (storage == KVCacheDataType::INT8 || storage == KVCacheDataType::INT4)
                      : f.NeedsSidePlane();
  };
  ORT_ENFORCE(!has_output(3) || has_dynamic_scales(k_format_, k_quant_type_, CacheStorageDataType<TK>()),
              "PagedAttention: k_scale_out requires a dynamic key scale side plane.");
  ORT_ENFORCE(!has_output(4) || has_dynamic_scales(v_format_, v_quant_type_, CacheStorageDataType<TV>()),
              "PagedAttention: v_scale_out requires a dynamic value scale side plane.");
  // Without its output, a dynamic side plane is updated in place. A constant initializer would then be overwritten,
  // and shared, by every run.
  for (const auto& [input_index, output_index, dynamic, name] :
       {std::tuple{14, size_t{3}, has_dynamic_scales(k_format_, k_quant_type_, CacheStorageDataType<TK>()), "k_scale"},
        std::tuple{15, size_t{4}, has_dynamic_scales(v_format_, v_quant_type_, CacheStorageDataType<TV>()),
                   "v_scale"}}) {
    const Tensor* constant_scale = nullptr;
    ORT_ENFORCE(!dynamic || has_output(output_index) || !info.TryGetConstantInput(input_index, &constant_scale),
                "PagedAttention: ", name, " is a dynamic scale side plane updated in place, so it cannot be a ",
                "constant initializer unless its scale output is produced.");
  }
  // BFloat16 activations with an FP16 cache are served by the standard backends only through the
  // relative-bias kernel (dispatched in ComputeInternal when rel_query != nullptr).
  use_kv_format_path_ = !std::is_same_v<TK, TV> || k_needs_new || v_needs_new ||
                        k_quant_type_ == KVQuantizationType::PER_TOKEN_HEAD ||
                        v_quant_type_ == KVQuantizationType::PER_TOKEN_HEAD;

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
  // KV capacity from which global multi-token GQA steps take the SM 9.0 wgmma kernel; -1 keeps the mma.sync kernel.
  gqa_wgmma_min_kv_len_ = ParseEnvironmentVariableWithDefault<int>("ORT_PAGED_GQA_WGMMA_MIN_KV", 6144);
  const std::string int8_prefill =
      info.GetConfigOptions()
          .GetConfigEntry(kOrtSessionOptionsCudaPagedAttentionInt8Prefill)
          .value_or(ParseEnvironmentVariableWithDefault<std::string>("ORT_PAGED_ATTENTION_INT8_PREFILL", "0"));
  ORT_ENFORCE(int8_prefill == "0" || int8_prefill == "1", "Invalid INT8 prefill option '", int8_prefill,
              "': expected 0 or 1.");
  int8_prefill_ = int8_prefill == "1";
  enable_vectorized_qk_prologue_ = ParseEnvironmentVariableWithDefault<int>("ORT_PAGED_QK_PROLOGUE_VEC", 1) != 0;
  xqa_shared_memory_limit_for_test_ =
      ParseEnvironmentVariableWithDefault<int>("ORT_TEST_ONLY_PAGED_ATTENTION_XQA_SHARED_MEMORY_LIMIT", -1);
  // cuDNN paged SDPA follows the same opt-in / auto-on pattern as GroupQueryAttention's cuDNN tier.
  constexpr bool kIsFp16OrBf16 = std::is_same_v<T, MLFloat16> || std::is_same_v<T, BFloat16>;
  enable_cudnn_paged_ = kIsFp16OrBf16 && kernel_options_->UseCudnnFlashAttention();
  auto_enable_cudnn_paged_ = kIsFp16OrBf16 && kernel_options_->AllowCudnnFlashAttentionAuto();
  const int cudnn_prefill_mode = ParseEnvironmentVariableWithDefault<int>("ORT_PAGED_CUDNN_PREFILL", 1);
  enable_cudnn_prefill_ = (enable_cudnn_paged_ || auto_enable_cudnn_paged_) && cudnn_prefill_mode != 0;
  enable_cudnn_prefill_host_lengths_ = cudnn_prefill_mode == 1;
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
  const cudaDeviceProp& device_prop = GetDeviceProp();
  enable_block_attention_ =
      bf16_tc_supported_ && std::is_same_v<TK, BFloat16> && std::is_same_v<TV, BFloat16> &&
      ParseEnvironmentVariableWithDefault<int>("ORT_PAGED_BLOCK_ATTENTION",
                                               device_prop.major == 12 && device_prop.minor == 0 ? 1 : 0) != 0;
}

namespace {

// The relative-position attention CUDA kernels in paged_attention_impl.cu are specialized for these dimensions.
constexpr int64_t kRelNumHeads = 24;
constexpr int64_t kRelKvNumHeads = 8;
constexpr int64_t kRelHeadSize = 128;
constexpr int64_t kRelDRel = 16;
constexpr int64_t kRelExtent = 1024;

constexpr int kMaxTreeQueryTokens = 32;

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

template <typename T, typename TK, typename TV>
Status PagedAttention<T, TK, TV>::ComputeInternal(OpKernelContext* context) const {
  const Tensor* rel_query_probe = context->InputCount() > 17 ? context->Input<Tensor>(17) : nullptr;
  // BFloat16 activations with an FP16 cache stay on the tuned relative-bias kernel when rel_query is present,
  // and use the KvFormat path for standard (non-relative) paged attention when a cache format is specified.
  const bool bf16_fp16_non_rel = std::is_same_v<T, BFloat16> && std::is_same_v<TK, MLFloat16> &&
                                 std::is_same_v<TV, MLFloat16> && rel_query_probe == nullptr &&
                                 (!k_format_.IsAuto() || !v_format_.IsAuto());
  if (use_kv_format_path_ || bf16_fp16_non_rel) {
    ORT_RETURN_IF(encoding_terms_ > 0, "PagedAttention: encoded_output is not supported with KV cache formats.");
    return ComputeKvFormat(context);
  }
  if constexpr (!std::is_same_v<TK, TV>) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                           "PagedAttention relative-bias path requires matching K/V cache types.");
  } else {
    using TCACHE = TK;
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
    // The scale type constraints also admit FP16/UINT8 side planes for runtime formats; this path reads FP32 only.
    if ((k_scale != nullptr && !k_scale->IsDataType<float>()) || (v_scale != nullptr && !v_scale->IsDataType<float>())) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                             "PagedAttention: k_scale and v_scale must be FP32 unless k_cache_format / v_cache_format "
                             "select a format with an FP16 or UINT8 scale side plane.");
    }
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
      if (output_gate_packed_) {
        return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                               "PagedAttention: 'output_gate_packed' requires a packed QKV 'query' "
                               "(no 'key' / 'value').");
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
  }  // end if constexpr (std::is_same_v<TK, TV>)
}

template <typename T, typename TK, typename TV>
Status PagedAttention<T, TK, TV>::ComputeStandard(OpKernelContext* context) const {
  if constexpr (!std::is_same_v<TK, TV>) {
    return ComputeKvFormat(context);
  } else {
    using TCACHE = TK;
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
      // The host attention_metadata query bound decides from shapes alone, so a step and a CUDA graph captured for
      // its shape take the same kernels (and scratch) whatever the parent values are. One token per sequence has no
      // tree structure (a root attends exactly as a linear decode token). A verify-sized step keeps the tree-capable
      // backends, which serve linear (-2) rows too; the device flags malformed rows (LaunchClassifyTreeRows). Larger
      // steps, e.g. a prefill through a tree-capable graph, are validated on the host and run linear without tree
      // rows.
      const int query_bound = attention_metadata != nullptr && attention_metadata->Shape().Size() >= 1
                                  ? attention_metadata->Data<int32_t>()[0]
                                  : 0;
      if (query_bound == 1) {
        tree_parent_ids = nullptr;
      } else if (query_bound > 1 && query_bound <= kMaxTreeQueryTokens) {
        // Still reject a malformed tree in eager runs (the helper is a no-op during graph capture), but keep the
        // tree-capable backends even for an all-linear input so the eager step and its captured graph match.
        if (!skip_input_sanitizer_) {
          ORT_RETURN_IF_ERROR(ValidateTreeParentIdsCuda(
              cuda_stream, "PagedAttention", tree_parent_ids->Data<int32_t>(),
              reinterpret_cast<const int32_t*>(cumulative_seqlens_q->Data<int>()),
              parameters.batch_size, parameters.token_count, /*uniform_seq_len=*/0));
        }
      } else if (skip_input_sanitizer_ && parameters.batch_size == 1 &&
                 parameters.token_count > tree_verify::kMaxTreeTokensPerSeq) {
        // The caller vouches for its inputs, and a valid sequence of this length is linear: no need to read it back.
        tree_parent_ids = nullptr;
      } else {
        bool has_tree_rows = true;
        ORT_RETURN_IF_ERROR(ValidateTreeParentIdsCuda(
            cuda_stream, "PagedAttention", tree_parent_ids->Data<int32_t>(),
            reinterpret_cast<const int32_t*>(cumulative_seqlens_q->Data<int>()),
            parameters.batch_size, parameters.token_count, /*uniform_seq_len=*/0, &has_tree_rows));
        // An all-sentinel (-2) input is plain linear causal attention. Treat it as absent so the linear backends
        // (including FlashAttention) stay eligible instead of being rejected by the tree-only dispatch restrictions.
        if (!has_tree_rows) {
          tree_parent_ids = nullptr;
        }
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
      if (encoding_terms_ > 0) context->Output(kEncodedOutput, TensorShape({0}));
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
    // no K/V and returns NaN output rows instead of corrupting the cache. A caller that skips the input sanitizer
    // vouches for tree_parent_ids as well, and is spared the two extra launches per layer (which also break its
    // programmatic-dependent-launch chain); the tree kernels bound every ancestor walk, so a malformed tree stays
    // memory-safe there.
    IAllocatorUniquePtr<int> tree_row_invalid;
    if (tree_parent_ids != nullptr && !skip_input_sanitizer_) {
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
    // XQA and the split-KV GQA kernel read Q and the quantized cache with 16-byte accesses, while an I/O-bound tensor
    // may start at any element. The cache is read in place, and so is Q unless unpacking, the QK prologue or the
    // PER_CHANNEL K-scale fold stages it. Other addresses take the portable kernel, which can read single elements.
    const auto aligned16 = [](const Tensor* tensor) {
      return tensor == nullptr || reinterpret_cast<uintptr_t>(tensor->DataRaw()) % 16 == 0;
    };
    const bool q_staged =
        needs_qk_prologue || parameters.is_packed_qkv || k_quant_type_ == KVQuantizationType::PER_CHANNEL;
    const bool xqa_inputs_aligned =
        (q_staged || aligned16(query)) && aligned16(key_cache) && aligned16(value_cache);
    // A PER_CHANNEL K scale reaches XQA by being folded into the fp16/bf16 query, which only the
    // enable_per_channel_xqa_ switch turns on; everything else keeps the portable FP32 kernel.
    const bool per_channel_k = k_quant_type_ == KVQuantizationType::PER_CHANNEL;
    const bool per_channel_k_on_xqa = !per_channel_k || enable_per_channel_xqa_;
#ifdef USE_INT4_KV_CACHE
    // INT4 XQA reads the packed cache at unit scale, so it exists only for folded PER_CHANNEL scales.
    const bool int4_xqa_eligible =
        enable_xqa_ && xqa_inputs_aligned && enable_per_channel_xqa_ && std::is_same_v<TCACHE, uint8_t> &&
        ((std::is_same_v<T, MLFloat16> && parameters.head_size == 256) ||
         (std::is_same_v<T, BFloat16> && parameters.head_size == 128)) &&
        device_prop.major >= 8 && parameters.softcap == 0.0f && group_size == 6 &&
        (parameters.block_size % kXqaTokensPerPage) == 0 &&
        k_quant_type_ == KVQuantizationType::PER_CHANNEL && v_quant_type_ == KVQuantizationType::PER_CHANNEL;
#else
    constexpr bool int4_xqa_eligible = false;
#endif
    const bool quantized_xqa_eligible =
        int4_xqa_eligible || (enable_xqa_ && xqa_inputs_aligned && kIsQuantizedCache &&
                              !std::is_same_v<TCACHE, uint8_t> &&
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
    // Steps the split-KV GQA kernel serves although XQA has no kernel for them, through the XQA decode path
    // (PER_CHANNEL K scale folded into Q): decode and causal speculative verification of shapes without any XQA
    // kernel (a packed INT4 cache with a 16-row query group, an INT8 cache in blocks that are not a multiple of XQA's
    // 128-token page), and the speculative verification of INT8 caches without a speculative XQA kernel (group 8).
    const bool gqa_shape_or_tree_eligible =
        std::is_same_v<T, BFloat16> && enable_gqa_decode_ && enable_per_channel_xqa_ && xqa_inputs_aligned &&
        k_quant_type_ == KVQuantizationType::PER_CHANNEL && v_quant_type_ == KVQuantizationType::PER_CHANNEL &&
        parameters.softcap == 0.0f && !parameters.use_smooth_softmax &&
        PagedGqaDecodeSupported(parameters.num_heads, parameters.kv_num_heads, parameters.head_size,
                                parameters.block_size);
    const bool gqa_shape_eligible = gqa_shape_or_tree_eligible && tree_parent_ids == nullptr;
    // Tree speculative verification of up to 32 tokens per sequence on the split-KV GQA kernel, which reads each
    // token's ancestors and depth from tree_parent_ids, so sliding-window layers stay on it too (XQA declines a tree
    // with a local window).
    const bool gqa_tree_step = gqa_shape_or_tree_eligible && tree_parent_ids != nullptr && parameters.is_causal &&
                               (kIsInt8Cache || std::is_same_v<TCACHE, uint8_t>) && has_metadata_bounds &&
                               max_query_len_bound > 1 && max_query_len_bound <= 32;
    const bool gqa_without_xqa =
        gqa_shape_eligible && ((std::is_same_v<TCACHE, uint8_t> && !int4_xqa_eligible) ||
                               (kIsInt8Cache && !quantized_xqa_eligible));
    const bool gqa_without_spec_xqa =
        gqa_shape_eligible && kIsInt8Cache && quantized_xqa_eligible && !bf16_int8_spec_xqa_eligible;
    // Chains of 9..16 tokens are validated for the group-16 BF16 / INT8 / H128 specialization (Muse Glimmer) and the
    // GQA-only routes. The other specializations keep the 8-token bound; longer steps take the INT8 paged prefill or
    // the portable kernels as before.
    const bool wide_spec_chain = (bf16_int8_spec_xqa_eligible && parameters.head_size == 128 && group_size == 16) ||
                                 gqa_without_xqa || gqa_without_spec_xqa;
    const int xqa_spec_dec_max_query_len = (tree_parent_ids != nullptr) ? 32 : (wide_spec_chain ? 16 : 8);
    const int portable_spec_dec_max_query_len = (tree_parent_ids != nullptr) ? 32 : 16;
    const bool tree_spec_dec_window =
        tree_parent_ids != nullptr &&
        (has_metadata_bounds ? (max_query_len_bound > 1 && max_query_len_bound <= 32) : true);
    const bool xqa_spec_dec_candidate =
        decode_eligible && has_metadata_bounds && per_channel_k_on_xqa &&
        (tree_parent_ids == nullptr || parameters.local_window_size <= 0 || gqa_tree_step) &&
        ((quantized_xqa_eligible && std::is_same<T, MLFloat16>::value && group_size == 6) ||
         bf16_int8_spec_xqa_eligible || bf16_int4_spec_xqa_eligible || gqa_without_xqa || gqa_without_spec_xqa ||
         gqa_tree_step || (native_spec_xqa_eligible && group_size == 6)) &&
        ((parameters.head_size == 256) ||
         (parameters.head_size == 128 && parameters.is_causal &&
          (kIsInt8Cache || bf16_int4_spec_xqa_eligible || gqa_without_xqa || gqa_tree_step))) &&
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
    // A prompt that the INT8 kernel serves, which shares the query fold and the epilogue of the GQA decode path.
    const bool gqa_prefill =
        int8_prefill_ && kIsInt8Cache && gqa_shape_eligible && !use_cudnn_paged && !kv_append_only &&
        parameters.is_causal && has_metadata_bounds && max_query_len_bound > 1 &&
        PagedGqaPrefillSupported(parameters.batch_size, parameters.token_count, parameters.num_heads,
                                 parameters.kv_num_heads, parameters.head_size, parameters.block_size,
                                 device_prop.major * 10 + device_prop.minor);
    bool use_paged_decode =
        gqa_prefill ||
        (!use_cudnn_paged &&
         decode_eligible &&
         ((decode_shaped && (kIsQuantizedCache || fp16_xqa_eligible || !flash_eligible)) ||
          xqa_spec_dec_candidate || portable_spec_dec_candidate));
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
    bool use_xqa_decode = (xqa_candidate && max_query_len == 1) || use_xqa_spec_dec || gqa_prefill;
    // A step only the GQA kernel serves launches no XQA kernel, so it has no XQA shared-memory requirement to probe.
    const bool gqa_only_step = gqa_prefill || gqa_without_xqa || (gqa_without_spec_xqa && use_xqa_spec_dec) ||
                               (gqa_tree_step && use_xqa_spec_dec);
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
    PagedGqaDecodePlan gqa_decode_plan;
    if constexpr (std::is_same_v<T, BFloat16> && (kIsInt8Cache || std::is_same_v<TCACHE, uint8_t>)) {
      use_gqa_decode = use_xqa_decode && !gqa_prefill && enable_gqa_decode_ &&
                       (use_xqa_spec_dec ? (parameters.is_causal && max_query_len_bound <= (gqa_tree_step ? 32 : 16))
                                         : max_query_len == 1) &&
                       (tree_parent_ids == nullptr || gqa_tree_step) && parameters.softcap == 0.0f &&
                       !parameters.use_smooth_softmax &&
                       v_quant_type_ == KVQuantizationType::PER_CHANNEL &&
                       PagedGqaDecodeSupported(parameters.num_heads, parameters.kv_num_heads, parameters.head_size,
                                               parameters.block_size);
      if (use_gqa_decode) {
        // token_count is the batch total. One token per request gives the wgmma kernel's four-token blocks no keys to share.
        const int wgmma_min_kv_len = use_xqa_spec_dec ? gqa_wgmma_min_kv_len_ : -1;
        gqa_decode_plan = PlanPagedGqaDecode(
            parameters.token_count, parameters.num_heads, parameters.kv_num_heads, parameters.block_size,
            parameters.max_num_blocks_per_seq * parameters.block_size, parameters.local_window_size,
            std::is_same_v<TCACHE, uint8_t>, device_prop.major * 10 + device_prop.minor,
            device_prop.multiProcessorCount, wgmma_min_kv_len);
      }
      if (gqa_prefill) {
        use_gqa_decode = true;
        gqa_decode_plan.prefill = true;
      }
    }
    Tensor* encoded_output = nullptr;
    if (encoding_terms_ > 0) {
      const bool encodes = use_gqa_decode && skip_input_sanitizer_ &&
                           PagedGqaDecodeCanEncode(gqa_decode_plan, parameters.token_count, parameters.num_heads,
                                                   encoding_terms_, device_prop.major * 10 + device_prop.minor);
      const size_t bytes = encodes ? nvfp4_terms::Bytes(parameters.token_count, parameters.hidden_size, encoding_terms_) : 0;
      encoded_output = context->Output(kEncodedOutput, TensorShape({static_cast<int64_t>(bytes)}));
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
    // Block-drafting and other short steps of one sequence share the keys and values between the heads of a group.
    int block_attention_splits = 0;
    if (enable_block_attention_ && use_flash_attention && parameters.batch_size == 1 && max_query_len > 1 &&
        parameters.token_count <= kFlashSplitKvMaxQueryLength && parameters.is_causal && parameters.softcap == 0.0f &&
        !parameters.use_smooth_softmax && tree_parent_ids == nullptr && aligned16(key_cache) &&
        aligned16(value_cache) && (parameters.is_packed_qkv || needs_qk_prologue || aligned16(query))) {
      block_attention_splits = PagedBlockAttentionSplits(
          parameters.num_heads, parameters.kv_num_heads, parameters.head_size, parameters.block_size,
          parameters.max_num_blocks_per_seq * parameters.block_size, parameters.local_window_size);
      use_flash_attention = block_attention_splits == 0;
    }
    // XQA decode and the split-KV GQA kernel (decode and causal speculative verification) read each sequence's length
    // from past_seqlens, as the block attention does, so only the other backends need cumulative_seqlens_kv.
    if (block_attention_splits == 0 &&
        !(use_xqa_decode && (use_gqa_decode || (!use_xqa_spec_dec && tree_parent_ids == nullptr)))) {
      ORT_RETURN_IF_ERROR(ensure_cumulative_seqlens_kv());
    }
    // Causal prefill of one sequence over a quantized cache runs on cuDNN SDPA over the dense staging buffers instead
    // of FlashAttention (2.0-2.6x faster on H200). A graph is built for capacities -- a few query counts and one key
    // count -- so that a few cached graphs serve every prefill chunk, with the actual lengths read on device as padding
    // masks. Those masks cost full attention 6-9%, so its eager steps read the lengths back and pass the actual shapes
    // instead; attention_metadata cannot replace that readback, because its bounds must never enter a mask. Building a
    // graph is not capturable.
    bool use_cudnn_prefill = false;
    onnxruntime::cudnn_sdpa::PrefillParams cudnn_prefill_params{};
    if (enable_cudnn_prefill_ && use_flash_attention && needs_dense_kv && kIsQuantizedCache && !kv_append_only &&
        parameters.batch_size == 1 && parameters.is_causal && parameters.softcap == 0.0f &&
        !parameters.use_smooth_softmax && tree_parent_ids == nullptr &&
        parameters.token_count >= kCudnnPrefillMinQueries && max_kv_len <= (1 << 30) &&
        onnxruntime::cudnn_sdpa::is_supported_prefill(device_prop, parameters.num_heads, parameters.kv_num_heads,
                                                      parameters.head_size)) {
      const auto next_pow2 = [](int value) {
        int p = 1;
        while (p < value) {
          p <<= 1;
        }
        return p;
      };
      // Full attention computes the padded query rows too, so its capacity exceeds the step by less than 1/8 of a power
      // of two (or kCudnnPrefillMinQueries rows). Windowed attention barely depends on them and keeps powers of two;
      // past kCudnnPrefillMaxPow2Queries, multiples of that many keep its padded Q / output buffers small.
      const int window = std::max(parameters.local_window_size, 0);
      const int q_pow2 = next_pow2(parameters.token_count);
      const int q_granularity = window == 0 ? std::max(q_pow2 / 8, kCudnnPrefillMinQueries)
                                            : std::min(q_pow2, kCudnnPrefillMaxPow2Queries);
      cudnn_prefill_params.num_heads_q = parameters.num_heads;
      cudnn_prefill_params.num_heads_kv = parameters.kv_num_heads;
      cudnn_prefill_params.head_size = parameters.head_size;
      cudnn_prefill_params.q_capacity = (parameters.token_count + q_granularity - 1) / q_granularity * q_granularity;
      cudnn_prefill_params.kv_capacity = next_pow2(std::max(max_kv_len, kCudnnPrefillMinKeys));
      cudnn_prefill_params.scale = cudnn_scale;
      cudnn_prefill_params.sliding_window = window;
      cudnn_prefill_params.is_bf16 = std::is_same_v<T, BFloat16>;
      cudnn_prefill_params.host_lengths = window == 0 && enable_cudnn_prefill_host_lengths_ &&
                                          onnxruntime::cudnn_sdpa::supports_prefill_host_lengths() &&
                                          !onnxruntime::llm::common::isCapturing(cuda_stream);
      use_cudnn_prefill = onnxruntime::cudnn_sdpa::try_build_prefill_graph(cudnn_prefill_params,
                                                                           GetCudnnHandle(context), cuda_stream);
    }
    DUMP_STRING("Backend = ", kv_append_only               ? "kv append only"
                              : use_latent_attention       ? "latent"
                              : use_xqa_decode             ? "paged decode (XQA)"
                              : use_cudnn_paged            ? "cuDNN paged SDPA"
                              : use_cudnn_prefill          ? "cuDNN prefill SDPA"
                              : use_paged_decode           ? "paged decode"
                              : block_attention_splits > 0 ? "block attention"
                              : use_flash_attention        ? "flash attention"
                                                           : "memory efficient attention");

    if (!kv_append_only && !use_latent_attention && !use_paged_decode && !use_flash_attention &&
        !use_memory_efficient_attention && !use_cudnn_paged && block_attention_splits == 0) {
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
        // Two split-KV CTAs (128 threads each) fit on an SM, so the wave-efficiency heuristic counts two slots per SM,
        // as upstream FlashAttention does: a 32-head drafter step over 1.4-1.8K keys then takes 8 splits instead of 4
        // (H200: 13.2 instead of 21.6 us).
        const auto [num_splits, softmax_lse_accum_bytes, out_accum_bytes] =
            onnxruntime::flash::get_num_splits_and_buffer_sizes(
                parameters.batch_size, max_query_len, split_kv_len, parameters.num_heads,
                parameters.head_size, 2 * static_cast<size_t>(device_prop.multiProcessorCount));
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
      // cuDNN reads whole 128-row key tiles, so its staging rows extend to a multiple of 256, zeroed past the keys.
      const size_t gathered_rows = use_cudnn_prefill ? static_cast<size_t>(total_kv_tokens + 255) / 256 * 256
                                                     : static_cast<size_t>(total_kv_tokens);
      const size_t gather_elems = gathered_rows * gathered_num_heads * parameters.head_size;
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
    IAllocatorUniquePtr<void> block_partial_o_buffer;
    IAllocatorUniquePtr<void> block_partial_ml_buffer;
    if (block_attention_splits > 0) {
      block_partial_o_buffer = GetScratchBuffer<void>(
          PagedBlockAttentionPartialOutBytes(parameters.token_count, parameters.num_heads, parameters.kv_num_heads,
                                             block_attention_splits),
          GetComputeStream(context));
      block_partial_ml_buffer = GetScratchBuffer<void>(
          PagedBlockAttentionPartialMlBytes(parameters.token_count, parameters.num_heads, parameters.kv_num_heads,
                                            block_attention_splits),
          GetComputeStream(context));
    }
    IAllocatorUniquePtr<void> gqa_partial_o_buffer;
    IAllocatorUniquePtr<void> gqa_partial_ml_buffer;
    if (use_gqa_decode && gqa_decode_plan.num_splits > 1) {
      gqa_partial_o_buffer = GetScratchBuffer<void>(
          PagedGqaDecodePartialOutBytes(parameters.token_count, parameters.kv_num_heads, gqa_decode_plan.num_splits),
          GetComputeStream(context));
      gqa_partial_ml_buffer = GetScratchBuffer<void>(
          PagedGqaDecodePartialMlBytes(parameters.token_count, parameters.kv_num_heads, gqa_decode_plan.num_splits),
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
      debug_info.use_block_attention = block_attention_splits > 0;
      debug_info.use_flash_attention = use_flash_attention && !use_cudnn_prefill;
      debug_info.use_efficient_attention = use_memory_efficient_attention;
      debug_info.use_decoder_attention = use_paged_decode && !use_xqa_decode;
      debug_info.use_cudnn_flash_attention = use_cudnn_paged || use_cudnn_prefill;
      if (use_flash_attention && !use_cudnn_prefill) {
        debug_info.num_splits = std::max(1, flash_num_splits);
      } else if (use_paged_decode && !use_xqa_decode) {
        debug_info.num_splits = num_splits;
      } else if (block_attention_splits > 0) {
        debug_info.num_splits = block_attention_splits;
      } else if (use_gqa_decode) {
        debug_info.num_splits = gqa_decode_plan.num_splits;
        debug_info.gqa_tc_mma =
            gqa_decode_plan.prefill ? "int8-prefill"
            : gqa_decode_plan.wgmma ? "wgmma"
                                    : (PagedGqaWgmmaBuilt() ? "mma.sync" : "mma.sync-only");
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
    data.block_attention_splits = block_attention_splits;
    data.block_partial_o = reinterpret_cast<float*>(block_partial_o_buffer.get());
    data.block_partial_ml = reinterpret_cast<float*>(block_partial_ml_buffer.get());
    data.use_gqa_decode = use_gqa_decode;
    data.gqa_decode_splits = gqa_decode_plan.num_splits;
    data.gqa_decode_wgmma = gqa_decode_plan.wgmma;
    data.gqa_decode_prefill = gqa_decode_plan.prefill;
    data.gqa_partial_o = reinterpret_cast<float*>(gqa_partial_o_buffer.get());
    data.gqa_partial_ml = reinterpret_cast<float*>(gqa_partial_ml_buffer.get());
    if (encoded_output != nullptr && encoded_output->SizeInBytes() > 0) {
      data.encoding_terms = encoding_terms_;
      data.encoding_scale = context->Input<Tensor>(kEncodingScaleInput)->Data<float>();
      data.encoded_output = encoded_output->MutableData<uint8_t>();
    }
    data.k_scale_constant = k_scale_constant_;
    data.qk_norm_weights_constant = qk_norm_weights_constant_;
    data.vectorized_qk_prologue = enable_vectorized_qk_prologue_;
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

    IAllocatorUniquePtr<void> cudnn_prefill_q_buffer;
    IAllocatorUniquePtr<void> cudnn_prefill_out_buffer;
    IAllocatorUniquePtr<void> cudnn_prefill_seq_lens_buffer;
    IAllocatorUniquePtr<int> cudnn_prefill_host_seqlens_buffer;
    if (use_cudnn_prefill) {
      const size_t padded_bytes = sizeof(T) * static_cast<size_t>(cudnn_prefill_params.q_capacity) *
                                  parameters.num_heads * parameters.head_size;
      cudnn_prefill_q_buffer = GetScratchBuffer<void>(padded_bytes, GetComputeStream(context));
      data.cudnn_prefill_out = data.output;
      // cuDNN returns wrong values for an output that is not 16-byte aligned.
      if (cudnn_prefill_params.q_capacity > parameters.token_count || !aligned16(output)) {
        cudnn_prefill_out_buffer = GetScratchBuffer<void>(padded_bytes, GetComputeStream(context));
        data.cudnn_prefill_out = reinterpret_cast<CudaT*>(cudnn_prefill_out_buffer.get());
      }
      if (cudnn_prefill_params.host_lengths) {
        cudnn_prefill_host_seqlens_buffer = this->AllocateBufferOnCPUPinned<int>(4);
        data.cudnn_prefill_host_seqlens = cudnn_prefill_host_seqlens_buffer.get();
      }
      cudnn_prefill_seq_lens_buffer = GetScratchBuffer<void>(2 * sizeof(int), GetComputeStream(context));
      data.use_cudnn_prefill = true;
      data.cudnn_prefill_q = reinterpret_cast<CudaT*>(cudnn_prefill_q_buffer.get());
      data.cudnn_prefill_seq_lens = reinterpret_cast<int*>(cudnn_prefill_seq_lens_buffer.get());
      data.cudnn_prefill_q_capacity = cudnn_prefill_params.q_capacity;
      data.cudnn_prefill_kv_capacity = cudnn_prefill_params.kv_capacity;
      data.cudnn_prefill_staging_rows = (total_kv_tokens + 255) / 256 * 256;
    }
    if (use_cudnn_paged || use_cudnn_prefill) {
      data.cudnn_allocator = Info().GetAllocator(OrtMemType::OrtMemTypeDefault);
      if (!data.cudnn_allocator) {
        ORT_RETURN_IF_ERROR(context->GetTempSpaceAllocator(&data.cudnn_allocator));
      }
      data.cudnn_handle = static_cast<void*>(GetCudnnHandle(context));
    }
    if (use_cudnn_paged) {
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
  }  // end if constexpr (std::is_same_v<TK, TV>)
}

template <typename T, typename TK, typename TV>
Status PagedAttention<T, TK, TV>::ComputeKvFormat(OpKernelContext* context) const {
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
  const Tensor* attention_metadata = context->Input<Tensor>(16);
  const Tensor* rel_query = context->InputCount() > 17 ? context->Input<Tensor>(17) : nullptr;
  const Tensor* rel_bias = context->InputCount() > 18 ? context->Input<Tensor>(18) : nullptr;
  const Tensor* output_gate = context->InputCount() > 19 ? context->Input<Tensor>(19) : nullptr;
  const Tensor* q_clip_scale = context->InputCount() > 20 ? context->Input<Tensor>(20) : nullptr;
  const Tensor* r_clip_scale = context->InputCount() > 21 ? context->Input<Tensor>(21) : nullptr;
  const Tensor* position_ids = context->InputCount() > 22 ? context->Input<Tensor>(22) : nullptr;
  const Tensor* tree_parent_ids = context->InputCount() > 23 ? context->Input<Tensor>(23) : nullptr;

  ORT_RETURN_IF_NOT(query != nullptr && key_cache != nullptr && value_cache != nullptr &&
                        cumulative_seqlens_q != nullptr && past_seqlens != nullptr && block_table != nullptr,
                    "PagedAttention: missing required inputs.");
  if (tree_parent_ids != nullptr) {
    // An all-linear (-2) tree is plain causal attention, as on the standard path; real tree rows are not implemented.
    ORT_RETURN_IF_NOT(query->Shape().NumDimensions() == 2 && cumulative_seqlens_q->Shape().NumDimensions() == 1 &&
                          cumulative_seqlens_q->Shape()[0] >= 2 &&
                          tree_parent_ids->Shape() == TensorShape({query->Shape()[0]}),
                      "PagedAttention: tree_parent_ids must have shape [num_tokens]");
    bool has_tree_rows = true;
    ORT_RETURN_IF_ERROR(ValidateTreeParentIdsCuda(
        cuda_stream, "PagedAttention", tree_parent_ids->Data<int32_t>(), cumulative_seqlens_q->Data<int32_t>(),
        cumulative_seqlens_q->Shape()[0] - 1, query->Shape()[0], /*uniform_seq_len=*/0, &has_tree_rows));
    if (has_tree_rows) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, NOT_IMPLEMENTED,
                             "PagedAttention (CUDA): tree_parent_ids with tree rows is not implemented with runtime KV "
                             "formats (all-linear -2 rows are accepted outside CUDA graph capture).");
    }
    tree_parent_ids = nullptr;
  }
  if (is_latent_kv_) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, NOT_IMPLEMENTED,
                           "PagedAttention (CUDA): kv_cache_layout=LATENT is not implemented with runtime KV formats.");
  }
  if (output_gate_packed_) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, NOT_IMPLEMENTED,
                           "PagedAttention (CUDA): 'output_gate_packed' is not implemented with runtime KV formats.");
  }
  {
    auto opt_in = [&](int idx) { return context->InputCount() > idx && context->Input<Tensor>(idx) != nullptr; };
    if (rel_query == nullptr && (opt_in(18) || opt_in(19) || opt_in(20) || opt_in(21) || opt_in(22) ||
                                 qk_clip_ > 0.0f || rel_clip_ > 0.0f || v_rms_norm_ || log_scale_alpha_ > 0.0f)) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                             "PagedAttention: relative-bias inputs/attributes require rel_query.");
    }
  }

  const auto& q_dims = query->Shape().GetDims();
  const auto& kc_dims = key_cache->Shape().GetDims();
  const auto& vc_dims = value_cache->Shape().GetDims();
  const auto& bt_dims = block_table->Shape().GetDims();
  ORT_RETURN_IF_NOT(q_dims.size() == 2 && kc_dims.size() == 4 && vc_dims.size() == 4 && bt_dims.size() == 2 &&
                        cumulative_seqlens_q->Shape().NumDimensions() == 1,
                    "PagedAttention: invalid tensor ranks.");

  const bool is_packed_qkv = (key == nullptr && value == nullptr);
  constexpr auto kMaxCudaDim = std::numeric_limits<int>::max();
  const int64_t head_divisor = is_packed_qkv ? num_heads_ + 2LL * kv_num_heads_ : num_heads_;
  const int64_t cumulative_count = cumulative_seqlens_q->Shape()[0];
  ORT_RETURN_IF_NOT(q_dims[0] >= 0 && q_dims[0] <= kMaxCudaDim / num_heads_ &&
                        q_dims[1] > 0 && q_dims[1] <= kMaxCudaDim &&
                        head_divisor <= kMaxCudaDim &&
                        cumulative_count >= 2 && cumulative_count <= kMaxCudaDim &&
                        kc_dims[0] > 0 && kc_dims[0] <= kMaxCudaDim && kc_dims[1] > 0 && kc_dims[1] <= kMaxCudaDim &&
                        bt_dims[1] > 0 && bt_dims[1] <= kMaxCudaDim / kc_dims[1] &&
                        bt_dims[1] <= kMaxCudaDim / (cumulative_count - 1),
                    "PagedAttention: runtime cache geometry exceeds CUDA int32 limits.");
  const int token_count = static_cast<int>(q_dims[0]);
  const int batch_size = static_cast<int>(cumulative_count - 1);
  const int head_size = static_cast<int>(q_dims[1] / head_divisor);
  const int hidden_size = num_heads_ * head_size;
  const int kv_hidden_size = kv_num_heads_ * head_size;
  const int num_device_blocks = static_cast<int>(kc_dims[0]);
  const int block_size = static_cast<int>(kc_dims[1]);
  const int max_num_blocks_per_seq = static_cast<int>(bt_dims[1]);
  // Every kernel below indexes V, the block table and past_seqlens with K's geometry and batch_size.
  ORT_RETURN_IF_NOT(token_count >= 0 && batch_size > 0 && head_size > 0 &&
                        cumulative_seqlens_q->Shape().NumDimensions() == 1 &&
                        past_seqlens->Shape() == TensorShape({batch_size}) && bt_dims[0] == batch_size &&
                        max_num_blocks_per_seq > 0 && num_device_blocks > 0 && block_size > 0 &&
                        kc_dims[2] == kv_num_heads_ && vc_dims[0] == num_device_blocks &&
                        vc_dims[1] == block_size && vc_dims[2] == kv_num_heads_,
                    "PagedAttention: sequence, block table, or cache geometry mismatch.");
  if (rel_query == nullptr) {
    ORT_RETURN_IF_NOT((key == nullptr) == (value == nullptr), "PagedAttention: key and value must be provided together.");
    ORT_RETURN_IF_NOT(is_packed_qkv
                          ? q_dims[1] == head_divisor * head_size
                          : (q_dims[1] == hidden_size && key->Shape() == TensorShape({token_count, kv_hidden_size}) &&
                             value->Shape() == TensorShape({token_count, kv_hidden_size})),
                      "PagedAttention: query, key, or value shape mismatch.");
  }
  if (rel_query != nullptr) {
    ORT_RETURN_IF_NOT((std::is_same_v<T, BFloat16>) && num_heads_ == 24 && kv_num_heads_ == 8 && head_size == 128,
                      "PagedAttention relative-bias runtime formats require BF16 activations, H=24, Hkv=8, D=128.");
    ORT_RETURN_IF_NOT(token_count >= 0 && q_dims[1] == hidden_size && batch_size > 0 &&
                          cumulative_seqlens_q->Shape().NumDimensions() == 1 &&
                          past_seqlens->Shape() == TensorShape({batch_size}) &&
                          bt_dims[0] == batch_size && max_num_blocks_per_seq > 0 &&
                          num_device_blocks > 0 && block_size >= 16 && kc_dims[2] == kv_num_heads_ &&
                          vc_dims[0] == num_device_blocks && vc_dims[1] == block_size && vc_dims[2] == kv_num_heads_,
                      "PagedAttention relative-bias runtime format query, sequence, or cache geometry mismatch.");
    ORT_RETURN_IF(do_rotary_ || softcap_ != 0.0f || !is_causal_ || cos_cache || sin_cache ||
                      slot_mapping || q_norm_weight || k_norm_weight,
                  "PagedAttention relative-bias runtime formats do not support rotary, softcap, non-causal, "
                  "slot_mapping, or external Q/K normalization.");
    const int64_t kv_dim = kv_hidden_size;
    ORT_RETURN_IF_NOT(key && key->Shape() == TensorShape({token_count, value ? kv_dim : 2 * kv_dim}) &&
                          (!value || value->Shape() == TensorShape({token_count, kv_dim})) &&
                          rel_query->Shape() == TensorShape({token_count, num_heads_ * 16}) &&
                          rel_bias && rel_bias->Shape() == TensorShape({16, 1024}) &&
                          (!output_gate || output_gate->Shape() == TensorShape({token_count, hidden_size})) &&
                          (!q_clip_scale || q_clip_scale->Shape().Size() == hidden_size) &&
                          (!r_clip_scale || r_clip_scale->Shape().Size() == num_heads_ * 16),
                      "PagedAttention relative-bias runtime format input shape mismatch.");
    ORT_RETURN_IF_NOT(log_scale_alpha_ <= 0.0f ||
                          (position_ids && position_ids->Shape() == TensorShape({token_count}) && log_scale_floor_ > 0.0f),
                      "PagedAttention relative-bias log scaling requires position_ids [T] and positive floor.");
  }
  ORT_RETURN_IF_NOT(!head_sink || head_sink->Shape() == TensorShape({num_heads_}) ||
                        (rel_query && head_sink->Shape() == TensorShape({token_count, num_heads_})),
                    "PagedAttention head_sink shape mismatch.");
  // The same slot_mapping / QK-norm / rotary checks as the standard path: the format kernels read slot_mapping per
  // token, the norm weights per channel, and the rotary caches over [rotary_offset, rotary_offset + rotary_dim).
  if (slot_mapping != nullptr) {
    ORT_RETURN_IF_ERROR(paged_attention_helper::CheckSlotMapping(slot_mapping, token_count));
  }
  ORT_RETURN_IF_ERROR(paged_attention_helper::CheckQKNormWeights(q_norm_weight, k_norm_weight, head_size));
  if (q_norm_weight != nullptr && !(qk_norm_epsilon_ > 0.0f)) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT, "qk_norm_epsilon must be positive, got ", qk_norm_epsilon_);
  }
  {
    int checked_rotary_dim = 0;
    if (do_rotary_ && (cos_cache == nullptr || sin_cache == nullptr)) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                             "Input 'cos_cache' and 'sin_cache' must be provided when 'do_rotary' is enabled.");
    }
    if (cos_cache != nullptr && sin_cache != nullptr) {
      ORT_RETURN_IF_ERROR(group_query_attention_helper::CheckRotaryCaches(cos_cache, sin_cache, head_size, 0,
                                                                          checked_rotary_dim));
    } else if (cos_cache != nullptr || sin_cache != nullptr) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                             "Input 'cos_cache' and 'sin_cache' shall be both present or both absent.");
    }
    if (rotary_offset_ % 8 != 0 || rotary_offset_ + checked_rotary_dim > head_size) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                             "'rotary_offset' must be a multiple of 8 and 'rotary_offset' + rotary_dim must not "
                             "exceed head_size. Got ",
                             rotary_offset_, " + ", checked_rotary_dim, " > ", head_size);
    }
  }
  if (v_head_size_ > 0 && v_head_size_ != head_size) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, NOT_IMPLEMENTED,
                           "PagedAttention (CUDA): v_head_size != head_size is not implemented with runtime KV "
                           "formats.");
  }
  // attention_metadata[2] == -2 selects append-only mode: append the new K/V and return a zero output.
  bool kv_append_only = false;
  int max_query_len_bound = token_count;
  int max_kv_len_bound = max_num_blocks_per_seq * block_size;
  {
    int max_kv_len_lower_bound = 0;
    ORT_RETURN_IF_ERROR(ParseAttentionMetadataBounds(
        attention_metadata, token_count, max_kv_len_bound, max_query_len_bound, max_kv_len_bound,
        max_kv_len_lower_bound, /*allow_kv_append_only_sentinel=*/true, &kv_append_only));
  }

  Tensor* output = context->Output(0, TensorShapeVector{token_count, hidden_size});
  Tensor* key_cache_out = context->Output(1, key_cache->Shape());
  Tensor* value_cache_out = context->Output(2, value_cache->Shape());
  Tensor* k_scale_out = (context->OutputCount() > 3 && k_scale != nullptr)
                            ? context->Output(3, k_scale->Shape())
                            : nullptr;
  Tensor* v_scale_out = (context->OutputCount() > 4 && v_scale != nullptr)
                            ? context->Output(4, v_scale->Shape())
                            : nullptr;

  if (key_cache_out != nullptr && key_cache->DataRaw() != key_cache_out->MutableDataRaw()) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT, "key_cache and key_cache_out must alias.");
  }
  if (value_cache_out != nullptr && value_cache->DataRaw() != value_cache_out->MutableDataRaw()) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT, "value_cache and value_cache_out must alias.");
  }
  // Scale-plane outputs may be bound in place or allocated by ORT. A separate output receives a copy of the input
  // plane below, and the append and attention then update and read that copy.
  const bool copy_k_scale_out = k_scale_out != nullptr && k_scale->DataRaw() != k_scale_out->MutableDataRaw();
  const bool copy_v_scale_out = v_scale_out != nullptr && v_scale->DataRaw() != v_scale_out->MutableDataRaw();
  auto& device_prop = GetDeviceProp();
  KvFormatPagedAttentionParams p;
  p.batch_size = batch_size;
  p.token_count = token_count;
  p.num_heads = num_heads_;
  p.kv_num_heads = kv_num_heads_;
  p.head_size = head_size;
  p.block_size = block_size;
  p.num_device_blocks = num_device_blocks;
  p.max_num_blocks_per_seq = max_num_blocks_per_seq;
  p.local_window_size = local_window_size_;
  p.sm_count = device_prop.multiProcessorCount;
  p.max_optin_smem = static_cast<size_t>(
      std::max<size_t>(device_prop.sharedMemPerBlock, device_prop.sharedMemPerBlockOptin));
  p.scale = scale_ == 0.0f ? (1.0f / std::sqrt(static_cast<float>(head_size))) : scale_;
  p.softcap = softcap_;
  p.is_causal = is_causal_;
  p.sink_per_token = head_sink && head_sink->Shape().NumDimensions() == 2;

  // The format-path append encodes one row per warp and the generic decode keeps 8 channels per lane.
  if (head_size % 32 != 0 || head_size > 256) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, NOT_IMPLEMENTED,
                           "PagedAttention (CUDA): this KV cache format requires head_size to be a multiple of 32 "
                           "up to 256, got ",
                           head_size);
  }

  ORT_RETURN_IF_ERROR(ResolveKvSideRuntime(
      k_format_, key_cache->GetElementType(), k_quant_type_, head_size, p.k_rt));
  ORT_RETURN_IF_ERROR(ResolveKvSideRuntime(
      v_format_, value_cache->GetElementType(), v_quant_type_, head_size, p.v_rt));

  const bool is_cptc = IsCptcSideCodec(p.k_rt.codec) || IsCptcSideCodec(p.v_rt.codec);
  std::unique_lock<std::mutex> cptc_lock;
  PagedCptcWindowState* window_state = nullptr;
  auto record_window_on_error = gsl::finally([&]() {
    if (window_state != nullptr) {
      static_cast<void>(window_state->Record(cuda_stream));
    }
  });
  auto finish_window = [&]() {
    auto* state = std::exchange(window_state, nullptr);
    return state == nullptr ? Status::OK() : state->Record(cuda_stream);
  };
  if (is_cptc) {
    ORT_RETURN_IF_NOT(IsCptcSideCodec(p.k_rt.codec) && IsCptcSideCodec(p.v_rt.codec),
                      "PagedAttention: CPTC requires both key and value caches to use CPTC codecs.");
    if (slot_mapping != nullptr) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, NOT_IMPLEMENTED,
                             "PagedAttention: SealKV CPTC does not support 'slot_mapping'; use 'block_table' and "
                             "'past_seqlens'.");
    }
    ORT_RETURN_IF_NOT(block_size >= 16 && (block_size % 16) == 0,
                      "PagedAttention: SealKV CPTC requires block_size to be a positive multiple of 16, got ",
                      block_size);
    ORT_RETURN_IF_NOT(kc_dims[0] == num_device_blocks && kc_dims[1] == block_size &&
                          static_cast<int64_t>(num_device_blocks) * block_size <= std::numeric_limits<int>::max(),
                      "PagedAttention: SealKV CPTC device cache slots must fit in an int32.");
    // Binding cptc_cache_generation opts in to the BF16 window; without it CPTC reads only the packed cache.
    constexpr int kGenerationInput = kv_cache::kPagedCptcCacheGenerationInput;
    const Tensor* generation = context->InputCount() > kGenerationInput ? context->Input<Tensor>(kGenerationInput)
                                                                        : nullptr;
    ORT_RETURN_IF_NOT(generation == nullptr || generation->Shape().NumDimensions() == 0,
                      "PagedAttention: cptc_cache_generation must be a scalar.");
    if (generation != nullptr && token_count != 0) {
      cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
      CUDA_RETURN_IF_ERROR(cudaStreamIsCapturing(cuda_stream, &cap_status));
      ORT_RETURN_IF_NOT(cap_status == cudaStreamCaptureStatusNone,
                        "PagedAttention: SealKV CPTC CUDA graphs keep no shared BF16 window; omit the "
                        "cptc_cache_generation input to read only the packed cache.");
      cptc_lock = std::unique_lock<std::mutex>(cptc_window_mutex_);
      if (!cptc_window_state_) cptc_window_state_ = std::make_unique<PagedCptcWindowState>();
      const std::array<const void*, 4> binding{key_cache->DataRaw(), value_cache->DataRaw(),
                                               k_scale != nullptr ? k_scale->DataRaw() : nullptr,
                                               v_scale != nullptr ? v_scale->DataRaw() : nullptr};
      const size_t packed_sub_block = SafeInt<size_t>(16) * kv_num_heads_ *
                                      (p.k_rt.data_extent + p.v_rt.data_extent + p.k_rt.side_extent + p.v_rt.side_extent);
      ORT_RETURN_IF_ERROR(cptc_window_state_->Prepare(Info().GetAllocator(OrtMemType::OrtMemTypeDefault), binding,
                                                      *generation->Data<int64_t>(),
                                                      batch_size, kv_num_heads_, head_size, block_size, packed_sub_block,
                                                      kCptcWindowBudgetBytes, cuda_stream));
      window_state = cptc_window_state_.get();
      p.cptc_window = window_state->cache;
    }
  }

  ORT_RETURN_IF_NOT(kc_dims[3] == p.k_rt.data_extent && vc_dims[3] == p.v_rt.data_extent,
                    "PagedAttention: cache last dim mismatch: key_cache=", kc_dims[3],
                    " expected=", p.k_rt.data_extent, ", value_cache=", vc_dims[3],
                    " expected=", p.v_rt.data_extent);

  // Dynamic side planes are written and read with the cache's block geometry; static scales are indexed per
  // channel or read as a single value.
  auto check_scale = [&](const Tensor* scale, const KvFormatSideRuntime& rt, const char* scale_name,
                         const char* quant_name) -> Status {
    if (rt.side_extent > 0) {
      ORT_RETURN_IF_NOT(scale != nullptr && scale->GetElementType() == rt.side_elem_type,
                        "PagedAttention: ", scale_name, " does not match the cache format's side-plane type.");
      const auto& dims = scale->Shape().GetDims();
      const size_t rank = dims.size();
      ORT_RETURN_IF_NOT(((rank == 3 && rt.side_extent == 1) || (rank == 4 && dims[3] == rt.side_extent)) &&
                            dims[0] == num_device_blocks && dims[1] == block_size && dims[2] == kv_num_heads_,
                        "PagedAttention: ", scale_name, " does not match the cache format's side-plane layout.");
      return Status::OK();
    }
    const bool is_static_quant = rt.codec == KvSideCodec::kInt8StaticFp32 ||
                                 rt.codec == KvSideCodec::kInt4StaticFp32 ||
                                 rt.codec == KvSideCodec::kFp8StaticFp32;
    ORT_RETURN_IF_NOT(scale == nullptr || scale->IsDataType<float>(),
                      "PagedAttention: ", scale_name, " must be FP32 for static quantization.");
    const auto quant_type = !is_static_quant        ? KVQuantizationType::NONE
                            : rt.static_per_channel ? KVQuantizationType::PER_CHANNEL
                                                    : KVQuantizationType::PER_TENSOR;
    return paged_attention_helper::CheckKVCacheQuantization(
        scale, scale_name, quant_name, quant_type, is_static_quant, kv_num_heads_, head_size);
  };
  ORT_RETURN_IF_ERROR(check_scale(k_scale, p.k_rt, "k_scale", "k_quant_type"));
  ORT_RETURN_IF_ERROR(check_scale(v_scale, p.v_rt, "v_scale", "v_quant_type"));

  if (copy_k_scale_out) {
    CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(k_scale_out->MutableDataRaw(), k_scale->DataRaw(), k_scale->SizeInBytes(),
                                         cudaMemcpyDeviceToDevice, cuda_stream));
  }
  if (copy_v_scale_out) {
    CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(v_scale_out->MutableDataRaw(), v_scale->DataRaw(), v_scale->SizeInBytes(),
                                         cudaMemcpyDeviceToDevice, cuda_stream));
  }

  if (token_count == 0) {
    return Status::OK();
  }

  // Sanitize sequences and the block table.
  const size_t bt_elems = static_cast<size_t>(batch_size) * static_cast<size_t>(max_num_blocks_per_seq);
  IAllocatorUniquePtr<int32_t> sanitized_bt;
  const int32_t* active_bt = block_table->Data<int32_t>();
  if (!skip_input_sanitizer_) {
    sanitized_bt = GetScratchBuffer<int32_t>(bt_elems, GetComputeStream(context));
    ORT_RETURN_IF_ERROR(LaunchSanitizeBlockTable(
        active_bt, sanitized_bt.get(), bt_elems, num_device_blocks, cuda_stream));
    active_bt = sanitized_bt.get();
  }

  const size_t cum_count = static_cast<size_t>(batch_size) + 1;
  auto cu_kv_buf = GetScratchBuffer<int32_t>(cum_count, GetComputeStream(context));
  IAllocatorUniquePtr<int32_t> san_seq_buf;
  IAllocatorUniquePtr<int32_t> seq_valid_buf;
  IAllocatorUniquePtr<void> seq_ws;
  const int32_t* active_cu_q = cumulative_seqlens_q->Data<int32_t>();
  const int32_t* active_past = past_seqlens->Data<int32_t>();
  int32_t* active_valid = nullptr;
  if (!skip_input_sanitizer_) {
    san_seq_buf = GetScratchBuffer<int32_t>(2 * static_cast<size_t>(batch_size) + 1, GetComputeStream(context));
    seq_valid_buf = GetScratchBuffer<int32_t>(batch_size, GetComputeStream(context));
    size_t ws_bytes = 0;
    ORT_RETURN_IF_ERROR(GetSanitizeSequenceLengthsWorkspaceSize(batch_size, ws_bytes, cuda_stream));
    seq_ws = GetScratchBuffer<void>(ws_bytes, GetComputeStream(context));
    int32_t* san_cu_q = san_seq_buf.get();
    int32_t* san_past = san_cu_q + cum_count;
    active_cu_q = san_cu_q;
    active_past = san_past;
    active_valid = seq_valid_buf.get();
    ORT_RETURN_IF_ERROR(LaunchSanitizeSequenceLengths(
        san_cu_q, san_past, active_valid, cu_kv_buf.get(),
        cumulative_seqlens_q->Data<int32_t>(), past_seqlens->Data<int32_t>(),
        seq_ws.get(), ws_bytes, batch_size, max_num_blocks_per_seq, block_size, token_count, cuda_stream));
  } else {
    ORT_RETURN_IF_ERROR(LaunchGetCumulativeSeqlensKV(
        cu_kv_buf.get(), active_cu_q, active_past, batch_size, cuda_stream));
  }

  // Q/K/V prologue (unpack + optional QK-Norm + RoPE).
  PagedAttentionParameters base_params{};
  base_params.batch_size = batch_size;
  base_params.token_count = token_count;
  base_params.num_heads = num_heads_;
  base_params.kv_num_heads = kv_num_heads_;
  base_params.head_size = head_size;
  base_params.v_head_size = head_size;
  base_params.hidden_size = hidden_size;
  base_params.v_hidden_size = hidden_size;
  base_params.kv_hidden_size = kv_hidden_size;
  base_params.is_packed_qkv = is_packed_qkv;
  base_params.do_rotary = do_rotary_;
  base_params.rotary_interleaved = rotary_interleaved_;
  base_params.rotary_offset = rotary_offset_;
  base_params.rotary_dim = (do_rotary_ && cos_cache != nullptr)
                               ? static_cast<int>(cos_cache->Shape().GetDims().back() * 2)
                               : 0;
  base_params.use_qk_norm = (q_norm_weight != nullptr && k_norm_weight != nullptr);
  base_params.qk_norm_epsilon = qk_norm_epsilon_;

  const void *q_ptr = nullptr, *k_ptr = nullptr, *v_ptr = nullptr;
  constexpr bool kIsBf16 = std::is_same_v<T, BFloat16>;
  const int rotary_len = cos_cache != nullptr ? static_cast<int>(cos_cache->Shape().GetDims()[0]) : 0;

  void* k_side_dev = (p.k_rt.side_extent > 0 && k_scale != nullptr)
                         ? (k_scale_out != nullptr ? k_scale_out->MutableDataRaw() : const_cast<void*>(k_scale->DataRaw()))
                         : nullptr;
  void* v_side_dev = (p.v_rt.side_extent > 0 && v_scale != nullptr)
                         ? (v_scale_out != nullptr ? v_scale_out->MutableDataRaw() : const_cast<void*>(v_scale->DataRaw()))
                         : nullptr;
  const float* k_static_scale = (p.k_rt.side_extent == 0 && k_scale != nullptr) ? k_scale->Data<float>() : nullptr;
  const float* v_static_scale = (p.v_rt.side_extent == 0 && v_scale != nullptr) ? v_scale->Data<float>() : nullptr;

  // Per-tensor block strides let asymmetric K/V formats (e.g. FP8 K + NVFP4 V) share one block table.
  const size_t block_slots_heads = static_cast<size_t>(block_size) * static_cast<size_t>(kv_num_heads_);
  KvPoolSet pools;
  pools.k = {static_cast<const uint8_t*>(key_cache->DataRaw()),
             block_slots_heads * p.k_rt.data_extent * p.k_rt.data_elem_bytes};
  pools.v = {static_cast<const uint8_t*>(value_cache->DataRaw()),
             block_slots_heads * p.v_rt.data_extent * p.v_rt.data_elem_bytes};
  if (k_side_dev != nullptr) {
    pools.k_side = {static_cast<const uint8_t*>(k_side_dev),
                    block_slots_heads * p.k_rt.side_extent * p.k_rt.side_elem_bytes};
  }
  if (v_side_dev != nullptr) {
    pools.v_side = {static_cast<const uint8_t*>(v_side_dev),
                    block_slots_heads * p.v_rt.side_extent * p.v_rt.side_elem_bytes};
  }

  // Keep the append error on this invocation's stream, including during CUDA graph replay.
  const size_t error_words = is_cptc ? 2 : 1;
  auto err_flag_buf = GetScratchBuffer<int32_t>(error_words, GetComputeStream(context));
  CUDA_RETURN_IF_ERROR(cudaMemsetAsync(err_flag_buf.get(), 0, error_words * sizeof(int32_t), cuda_stream));
  IAllocatorUniquePtr<uint64_t> cptc_staged_tags;
  IAllocatorUniquePtr<uint32_t> cptc_staged_masks;
  if (is_cptc) {
    p.cptc_rollback = err_flag_buf.get() + 1;
    const size_t slots = static_cast<size_t>(p.cptc_window.sink_slots) + p.cptc_window.ring_slots;
    if (slots != 0) {
      cptc_staged_tags = GetScratchBuffer<uint64_t>(slots, GetComputeStream(context));
      cptc_staged_masks = GetScratchBuffer<uint32_t>(slots, GetComputeStream(context));
      p.cptc_staged_tags = cptc_staged_tags.get();
      p.cptc_staged_masks = cptc_staged_masks.get();
    }
    ORT_RETURN_IF_ERROR(LaunchPagedCptcValidateSnapshots(pools, p, cuda_stream));
  }

  const bool k8v4 = p.k_rt.codec == KvSideCodec::kFp8PerTokenHeadFp16 && p.v_rt.codec == KvSideCodec::kNvfp4G16Fp8;
  const bool int8_g64 = p.k_rt.codec == KvSideCodec::kInt8G64Fp16 && p.v_rt.codec == KvSideCodec::kInt8G64Fp16;
  const bool fp8_token_head = p.k_rt.codec == KvSideCodec::kFp8PerTokenHeadFp16 &&
                              p.v_rt.codec == KvSideCodec::kFp8PerTokenHeadFp16;
  const bool int8_token_head = p.k_rt.codec == KvSideCodec::kInt8PerTokenHeadFp32 &&
                               p.v_rt.codec == KvSideCodec::kInt8PerTokenHeadFp32;
  const bool nvfp4_g16 = p.k_rt.codec == KvSideCodec::kNvfp4G16Fp8 && p.v_rt.codec == KvSideCodec::kNvfp4G16Fp8;
  const RelKvType relative_kv_type = int8_g64          ? RelKvType::kInt8G64
                                     : fp8_token_head  ? RelKvType::kFp8PerTokenHead
                                     : int8_token_head ? RelKvType::kInt8PerTokenHead
                                     : nvfp4_g16       ? RelKvType::kNvfp4G16
                                                       : RelKvType::kK8V4;
  // The tiled relative prefill puts the batch in grid.z; larger batches take the reference path.
  const bool optimized_relative = rel_query && kIsBf16 && bf16_tc_supported_ && block_size >= 32 &&
                                  block_size % 32 == 0 && (k8v4 || int8_g64 || fp8_token_head || int8_token_head || nvfp4_g16) &&
                                  (max_query_len_bound <= 16 || batch_size <= device_prop.maxGridSize[2]) &&
                                  reinterpret_cast<uintptr_t>(key_cache->DataRaw()) % alignof(uint32_t) == 0 &&
                                  reinterpret_cast<uintptr_t>(value_cache->DataRaw()) % alignof(uint32_t) == 0;
  // Fused prologue/epilogue: one kernel quantizes K/V into the cache and rotates Q; one finishes the output.
  const bool fused_dynamic = optimized_relative && !kv_append_only && slot_mapping == nullptr &&
                             k_side_dev != nullptr && v_side_dev != nullptr;

  size_t ws_row_elements = 0;
  if (rel_query != nullptr) {
    ws_row_elements = static_cast<size_t>(hidden_size) + (fused_dynamic ? 0 : 2 * static_cast<size_t>(kv_hidden_size));
  } else if (do_rotary_ || base_params.use_qk_norm) {
    ws_row_elements = static_cast<size_t>(hidden_size) + kv_hidden_size;
  } else if (is_packed_qkv) {
    ws_row_elements = static_cast<size_t>(hidden_size);
  }
  auto qkv_ws = GetScratchBuffer<void>(sizeof(T) * static_cast<size_t>(token_count) * ws_row_elements,
                                       GetComputeStream(context));

  IAllocatorUniquePtr<float> relative_query_buf;
  if (rel_query != nullptr) {
    relative_query_buf = GetScratchBuffer<float>(static_cast<size_t>(token_count) * num_heads_ * 16,
                                                 GetComputeStream(context));
    auto* prepared_q = static_cast<uint8_t*>(qkv_ws.get());
    const void* input_v = value ? value->DataRaw()
                                : static_cast<const uint8_t*>(key->DataRaw()) + sizeof(T) * kv_hidden_size;
    RelPagedAttentionParams rp{};
    rp.batch_size = batch_size;
    rp.num_tokens = token_count;
    rp.kv_row_stride = value ? kv_hidden_size : 2 * kv_hidden_size;
    rp.num_blocks = num_device_blocks;
    rp.block_size = block_size;
    rp.max_blocks_per_seq = max_num_blocks_per_seq;
    rp.local_window_size = local_window_size_;
    rp.qk_clip = qk_clip_;
    rp.rel_clip = rel_clip_;
    rp.v_rms_norm_eps = v_rms_norm_epsilon_;
    rp.v_rms_norm = v_rms_norm_;
    rp.log_scale_floor = log_scale_floor_;
    rp.log_scale_alpha = log_scale_alpha_;
    if (fused_dynamic) {
      rp.kv_type = relative_kv_type;
      rp.k_dynamic_scale = k_side_dev;
      rp.v_dynamic_scale = v_side_dev;
      ORT_RETURN_IF_ERROR(PrepareRelPagedAttentionDynamicKv(
          cuda_stream, query->DataRaw(), key->DataRaw(), input_v, rel_query->DataRaw(),
          q_clip_scale ? q_clip_scale->Data<float>() : nullptr,
          r_clip_scale ? r_clip_scale->Data<float>() : nullptr,
          position_ids ? position_ids->Data<int64_t>() : nullptr,
          active_cu_q, active_past, active_bt, active_valid, rp, p.k_rt.rotate_hadamard, p.v_rt.rotate_hadamard,
          prepared_q, relative_query_buf.get(), const_cast<void*>(key_cache->DataRaw()),
          const_cast<void*>(value_cache->DataRaw()), err_flag_buf.get()));
    } else {
      auto* prepared_k = prepared_q + sizeof(T) * static_cast<size_t>(token_count) * hidden_size;
      auto* prepared_v = prepared_k + sizeof(T) * static_cast<size_t>(token_count) * kv_hidden_size;
      CUDA_RETURN_IF_ERROR(cudaMemsetAsync(
          prepared_k, 0, sizeof(T) * static_cast<size_t>(token_count) * 2 * kv_hidden_size, cuda_stream));
      ORT_RETURN_IF_ERROR(PrepareRelPagedAttentionQkv(
          cuda_stream, query->DataRaw(), key->DataRaw(), input_v, rel_query->DataRaw(),
          q_clip_scale ? q_clip_scale->Data<float>() : nullptr,
          r_clip_scale ? r_clip_scale->Data<float>() : nullptr,
          position_ids ? position_ids->Data<int64_t>() : nullptr,
          active_cu_q, active_past, active_bt, rp,
          prepared_q, prepared_k, prepared_v, relative_query_buf.get()));
      k_ptr = prepared_k;
      v_ptr = prepared_v;
    }
    q_ptr = prepared_q;
    p.key_stride = p.value_stride = kv_hidden_size;
    p.relative_query = relative_query_buf.get();
    p.relative_bias = rel_bias->Data<float>();
  } else {
    ORT_RETURN_IF_ERROR(PreparePagedAttentionQkvPrologue(
        kIsBf16, device_prop, cuda_stream, base_params,
        query->DataRaw(), key ? key->DataRaw() : nullptr, value ? value->DataRaw() : nullptr,
        qkv_ws.get(), active_past, active_cu_q,
        cos_cache ? cos_cache->DataRaw() : nullptr, sin_cache ? sin_cache->DataRaw() : nullptr, rotary_len,
        q_norm_weight ? q_norm_weight->DataRaw() : nullptr, k_norm_weight ? k_norm_weight->DataRaw() : nullptr,
        &q_ptr, &k_ptr, &v_ptr, &p.key_stride, &p.value_stride));
  }

  auto append_kv = [&]() -> Status {
    ORT_RETURN_IF_ERROR(LaunchKvFormatAppend(
        kIsBf16, k_ptr, v_ptr,
        const_cast<void*>(key_cache->DataRaw()), const_cast<void*>(value_cache->DataRaw()),
        k_side_dev, v_side_dev, k_static_scale, v_static_scale,
        active_bt, active_past, active_cu_q, active_valid,
        slot_mapping ? slot_mapping->Data<int32_t>() : nullptr,
        p, err_flag_buf.get(), cuda_stream));
    return is_cptc ? LaunchPagedCptcSaveSnapshots(pools, p, cuda_stream) : Status::OK();
  };
  if (!fused_dynamic && (!is_cptc || kv_append_only)) {
    ORT_RETURN_IF_ERROR(append_kv());
  }

  if (kv_append_only) {
    CUDA_RETURN_IF_ERROR(cudaMemsetAsync(output->MutableDataRaw(), 0, output->SizeInBytes(), cuda_stream));
    ORT_RETURN_IF_ERROR(LaunchKvPoisonOutputIfFlagged(
        kIsBf16, output->MutableDataRaw(), static_cast<int64_t>(token_count) * hidden_size, err_flag_buf.get(),
        nullptr, cuda_stream));
    return finish_window();
  }

  const bool wide_cptc = is_cptc && !kIsBf16;
  const size_t rotated_element_bytes = wide_cptc ? sizeof(float) : sizeof(T);
  IAllocatorUniquePtr<void> cptc_key_buf, cptc_value_buf;
  if (is_cptc) {
    // Read the new chunk directly. Sealing before attention could mix future tokens
    // into the reconstructed rows of a partially visible sub-block.
    const int64_t heads = static_cast<int64_t>(token_count) * kv_num_heads_;
    const size_t bytes = SafeInt<size_t>(heads) * head_size * rotated_element_bytes;
    cptc_key_buf = GetScratchBuffer<void>(bytes, GetComputeStream(context));
    cptc_value_buf = GetScratchBuffer<void>(bytes, GetComputeStream(context));
    ORT_RETURN_IF_ERROR(LaunchKvFormatRhtHeads(kIsBf16, k_ptr, cptc_key_buf.get(), heads, head_size, false,
                                               cuda_stream, kv_num_heads_, p.key_stride));
    ORT_RETURN_IF_ERROR(LaunchKvFormatRhtHeads(kIsBf16, v_ptr, cptc_value_buf.get(), heads, head_size, false,
                                               cuda_stream, kv_num_heads_, p.value_stride));
    p.cptc_current_key = cptc_key_buf.get();
    p.cptc_current_value = cptc_value_buf.get();
  }

  // Rotate Q if K is Hadamard- or RHT-rotated (exact because R is orthogonal). The fused prologue already did; the
  // generic decode kernel applies a Hadamard rotation to Q in FP32 itself, so only RHT and the BF16 relative kernel
  // need a rotated copy.
  IAllocatorUniquePtr<void> q_rot_buf;
  p.rotate_query = p.k_rt.rotate_hadamard && !optimized_relative;
  // The relative epilogue applies the inverse Hadamard V rotation itself.
  p.rotate_output = p.v_rt.rotate_hadamard && rel_query == nullptr;
  if ((p.k_rt.rotate_rht || (p.k_rt.rotate_hadamard && optimized_relative)) && !fused_dynamic) {
    q_rot_buf = GetScratchBuffer<void>(rotated_element_bytes * static_cast<size_t>(token_count) * hidden_size,
                                       GetComputeStream(context));
    if (p.k_rt.rotate_rht) {
      ORT_RETURN_IF_ERROR(LaunchKvFormatRhtHeads(
          kIsBf16, q_ptr, q_rot_buf.get(), static_cast<int64_t>(token_count) * num_heads_, head_size,
          /*inverse=*/false, cuda_stream));
    } else {
      ORT_RETURN_IF_ERROR(LaunchKvFormatRotateHeads(
          kIsBf16, q_ptr, q_rot_buf.get(), static_cast<int64_t>(token_count) * num_heads_, head_size, cuda_stream));
    }
    q_ptr = q_rot_buf.get();
  }

  // Compute split count and launch split-KV decode/attention + LSE merge.
  p.max_kv_len = max_kv_len_bound;
  IAllocatorUniquePtr<float> cptc_output;
  if (wide_cptc) {
    cptc_output = GetScratchBuffer<float>(SafeInt<size_t>(token_count) * hidden_size, GetComputeStream(context));
  }
  void* rotated_output = wide_cptc ? cptc_output.get() : output->MutableDataRaw();
  if (optimized_relative) {
    RelPagedAttentionParams rp{};
    rp.batch_size = batch_size;
    rp.num_tokens = token_count;
    rp.num_blocks = num_device_blocks;
    rp.block_size = block_size;
    rp.max_blocks_per_seq = max_num_blocks_per_seq;
    rp.local_window_size = local_window_size_;
    rp.max_query_len_bound = max_query_len_bound;
    rp.max_kv_len_bound = max_kv_len_bound;
    rp.scale = p.scale;
    rp.sm_count = p.sm_count;
    rp.sink_per_token = p.sink_per_token;
    rp.kv_type = relative_kv_type;
    rp.k_dynamic_scale = k_side_dev;
    rp.v_dynamic_scale = v_side_dev;
    auto workspace = GetScratchBuffer<uint8_t>(GetRelPagedAttentionWorkspaceBytes(rp, true), GetComputeStream(context));
    if (active_valid && !fused_dynamic) {
      CUDA_RETURN_IF_ERROR(cudaMemsetAsync(output->MutableDataRaw(), 0, output->SizeInBytes(), cuda_stream));
    }
    ORT_RETURN_IF_ERROR(LaunchRelPagedAttentionPreparedCuda(
        cuda_stream, q_ptr, p.relative_query, p.relative_bias, head_sink ? head_sink->DataRaw() : nullptr,
        key_cache->DataRaw(), value_cache->DataRaw(), active_cu_q, active_past, active_bt,
        rp, workspace.get(), output->MutableDataRaw()));
  } else {
    const int num_splits = std::max(1, ComputePagedDecodeSplits(token_count, num_heads_, max_kv_len_bound, p.sm_count));
    const size_t partial_heads = static_cast<size_t>(num_splits) * token_count * num_heads_;
    auto partial_out = GetScratchBuffer<float>(partial_heads * head_size, GetComputeStream(context));
    auto partial_max = GetScratchBuffer<float>(partial_heads, GetComputeStream(context));
    auto partial_sum = GetScratchBuffer<float>(partial_heads, GetComputeStream(context));
    ORT_RETURN_IF_ERROR(LaunchKvFormatPagedDecode(
        kIsBf16, q_ptr, pools, k_static_scale, v_static_scale,
        head_sink ? head_sink->DataRaw() : nullptr,
        active_bt, active_cu_q, cu_kv_buf.get(), active_valid, p, num_splits,
        partial_out.get(), partial_max.get(), partial_sum.get(),
        rotated_output, cuda_stream));
  }

  if (rel_query != nullptr) {
    // Relative attention is BF16 with 24 x 128 heads. Its epilogue poisons on error, zeroes invalid rows, and only
    // then rotates and gates valid rows, so a NaN gate cannot leak into a masked row. CPTC appends the chunk and
    // saves its snapshots first, so append errors also poison the output. The epilogue only applies the Hadamard
    // inverse, so an RHT-rotated V is restored first.
    if (is_cptc) {
      ORT_RETURN_IF_ERROR(append_kv());
    }
    if (p.v_rt.rotate_rht) {
      ORT_RETURN_IF_ERROR(LaunchKvFormatRhtHeads(
          kIsBf16, output->DataRaw(), output->MutableDataRaw(),
          static_cast<int64_t>(token_count) * num_heads_, head_size, /*inverse=*/true, cuda_stream));
    }
    ORT_RETURN_IF_ERROR(LaunchRelDynamicKvEpilogue(
        cuda_stream, output->MutableDataRaw(), output_gate ? output_gate->DataRaw() : nullptr, active_cu_q,
        active_valid, batch_size, token_count, p.v_rt.rotate_hadamard, err_flag_buf.get(), nullptr));
    return finish_window();
  }

  // The merge kernel already applied an inverse Hadamard V rotation (H^T = H) in FP32; undo an RHT rotation here.
  if (p.v_rt.rotate_rht) {
    ORT_RETURN_IF_ERROR(LaunchKvFormatRhtHeads(
        kIsBf16, rotated_output, output->MutableDataRaw(),
        static_cast<int64_t>(token_count) * num_heads_, head_size, /*inverse=*/true, cuda_stream));
  }
  if (output_gate != nullptr) {
    ORT_RETURN_IF_ERROR(LaunchKvFormatOutputGate(
        kIsBf16, output->MutableDataRaw(), output_gate->DataRaw(),
        static_cast<int64_t>(token_count) * hidden_size, cuda_stream));
  }

  if (is_cptc) {
    ORT_RETURN_IF_ERROR(append_kv());
  }
  // Never return a silently truncated result: mark this invocation's output invalid.
  ORT_RETURN_IF_ERROR(LaunchKvPoisonOutputIfFlagged(
      kIsBf16, output->MutableDataRaw(), static_cast<int64_t>(token_count) * hidden_size, err_flag_buf.get(),
      nullptr, cuda_stream));

  return finish_window();
}

}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
