// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "core/optimizer/kv_cache_format_caps.h"

#include <string>

namespace onnxruntime {
namespace kv_cache {

namespace {

bool HasEp(const std::vector<std::string>& eps, std::string_view target) noexcept {
  for (const auto& ep : eps) {
    if (ep == target) return true;
  }
  return false;
}

bool IsFp16OrBf16(int32_t dt) noexcept {
  return dt == kDataTypeFloat16 || dt == kDataTypeBFloat16;
}

bool IsNativeKvSide(const KvFormat& f) noexcept {
  return f.IsAuto() || (f.encoding == KvEncoding::kNative && f.rotation == KvRotation::kNone &&
                        f.scale.granularity == KvQuantGranularity::kNone);
}

bool IsWebGpuFloatType(int32_t dt) noexcept {
  return dt == kDataTypeFloat || dt == kDataTypeFloat16;
}

// Whether a WebGPU kernel registration matches the node after the rewrite: partitioning assigns the node to WebGPU
// only if its type constraints accept the activation and the rewritten cache storage types.
bool WebGpuKernelMatches(const KvFormatCapsQuery& q) noexcept {
  const int32_t ks = q.pair.k.StorageDataType(q.activation_type);
  const int32_t vs = q.pair.v.StorageDataType(q.activation_type);
  if (q.op_type == "DynamicSparseAttention") {
    return IsWebGpuFloatType(q.activation_type) && IsWebGpuFloatType(ks) && IsWebGpuFloatType(vs);
  }
  return q.activation_type == kDataTypeFloat16 && ks == kDataTypeFloat16 && vs == kDataTypeFloat16;
}

constexpr const char* kWebGpuSummary =
    "WebGPU: native KV caches that store the activation type (PagedAttention and SparsePagedAttention: float16; "
    "DynamicSparseAttention: float or float16). Runtime KV formats need the CUDA EP.";

KvFormatCapsResult Unsupported(std::string reason, std::string summary) {
  KvFormatCapsResult r;
  r.supported = false;
  r.reason = std::move(reason);
  r.supported_summary = std::move(summary);
  return r;
}

KvFormatCapsResult Supported(KvFormatQuality quality, std::string reason, std::string summary) {
  KvFormatCapsResult r;
  r.supported = true;
  r.quality = quality;
  r.reason = std::move(reason);
  r.supported_summary = std::move(summary);
  return r;
}

// Classifies both sides and applies the geometry predicates shared by all CUDA ops.
bool ClassifyPair(const KvFormatCapsQuery& q, KvSideCodecInfo& k, KvSideCodecInfo& v, std::string& reason) {
  k = ClassifyKvSideCodec(q.pair.k, q.activation_type);
  if (k.kind == KvSideCodecKind::kUnsupported) {
    reason = "Key format '" + KvFormatToString(q.pair.k) + "' is not implemented: " + k.reason;
    return false;
  }
  v = ClassifyKvSideCodec(q.pair.v, q.activation_type);
  if (v.kind == KvSideCodecKind::kUnsupported) {
    reason = "Value format '" + KvFormatToString(q.pair.v) + "' is not implemented: " + v.reason;
    return false;
  }
  std::string geo;
  if (!CheckKvSideCodecGeometry(k, q.head_dim, geo)) {
    reason = "Key format: " + geo;
    return false;
  }
  if (!CheckKvSideCodecGeometry(v, q.head_dim, geo)) {
    reason = "Value format: " + geo;
    return false;
  }
  return true;
}

constexpr const char* kPagedSummary =
    "CUDA PagedAttention. Production: native fp16/bf16 (symmetric; bf16 activations may also use an fp16 cache), "
    "int8 / fp8e4m3 / int4 with fp32 PER_TENSOR or PER_CHANNEL scales. Experimental (runtime-format kernels, "
    "head_dim in {32,64,128,256}): bf16 K with fp16 V, presets int8_g64, fp8_token_head, nvfp4_g16, k8v4, k4v4_cptc, "
    "k4v2_cptc, k2v2_cptc; int8/int4 PER_TOKEN_HEAD. Not implemented: other K/V storage pairs.";

KvFormatCapsResult CheckCudaPagedAttention(const KvFormatCapsQuery& q) {
  if (!IsFp16OrBf16(q.activation_type)) {
    return Unsupported("CUDA PagedAttention requires float16 or bfloat16 activations", kPagedSummary);
  }

  KvSideCodecInfo k, v;
  std::string reason;
  if (!ClassifyPair(q, k, v, reason)) return Unsupported(reason, kPagedSummary);

  const bool k_is_cptc = k.kind == KvSideCodecKind::kCptc4L10Bms16Fp16 || k.kind == KvSideCodecKind::kCptc2L10Bms16Fp16;
  const bool v_is_cptc = v.kind == KvSideCodecKind::kCptc4L10Bms16Fp16 || v.kind == KvSideCodecKind::kCptc2L10Bms16Fp16;
  const bool is_k4v4_cptc = k.kind == KvSideCodecKind::kCptc4L10Bms16Fp16 && k.rotate_rht &&
                            v.kind == KvSideCodecKind::kCptc4L10Bms16Fp16 && v.rotate_rht;
  const bool is_k4v2_cptc = k.kind == KvSideCodecKind::kCptc4L10Bms16Fp16 && k.rotate_rht &&
                            v.kind == KvSideCodecKind::kCptc2L10Bms16Fp16 && v.rotate_rht;
  const bool is_k2v2_cptc = k.kind == KvSideCodecKind::kCptc2L10Bms16Fp16 && k.rotate_rht &&
                            v.kind == KvSideCodecKind::kCptc2L10Bms16Fp16 && v.rotate_rht;
  const bool is_cptc = is_k4v4_cptc || is_k4v2_cptc || is_k2v2_cptc;
  if ((k_is_cptc || v_is_cptc) && !is_cptc) {
    return Unsupported("CUDA PagedAttention CPTC supports only k4v4_cptc, k4v2_cptc, and k2v2_cptc pairs",
                       kPagedSummary);
  }
  if (q.pair.window.has_value()) {
    if (!is_cptc) {
      return Unsupported("recent-token windows are only implemented for CPTC presets on CUDA PagedAttention",
                         kPagedSummary);
    }
    const auto& w = *q.pair.window;
    const auto copy_codec = ClassifyKvSideCodec(w.copy_format, kDataTypeBFloat16);
    if (w.sink_tokens != 128 || w.ring_tokens != 256 || w.read_distance != 224 || !w.k || !w.v ||
        w.copy_format.encoding != KvEncoding::kNative || w.copy_format.element != KvLogicalType::kBFloat16 ||
        copy_codec.kind != KvSideCodecKind::kBf16 || copy_codec.rotate_hadamard || copy_codec.rotate_rht) {
      return Unsupported("CPTC presets support only the 128,256,224,kv,bf16 recent-token window", kPagedSummary);
    }
  }

  const int32_t ks = KvSideCodecStorageType(k.kind);
  const int32_t vs = KvSideCodecStorageType(v.kind);
  const bool act_bf16 = q.activation_type == kDataTypeBFloat16;

  // Registered PagedAttention<T, TK, TV> instantiations (cuda_contrib_kernels.cc).
  bool registered = false;
  if (ks == vs) {
    if (ks == kDataTypeFloat16) {
      registered = true;  // MLFloat16_MLFloat16, BFloat16_MLFloat16
    } else if (ks == kDataTypeBFloat16) {
      registered = act_bf16;  // BFloat16_BFloat16
    } else {
      registered = true;  // int8_t, uint8_t, Float8E4M3FN for both activations
    }
  } else if (ks == kDataTypeBFloat16 && vs == kDataTypeFloat16) {
    registered = act_bf16;  // BFloat16_BFloat16_MLFloat16
  } else if (ks == kDataTypeFloat8E4M3FN && vs == kDataTypeUint8) {
    registered = true;  // {MLFloat16,BFloat16}_Float8E4M3FN_uint8_t
  }
  if (!registered) {
    return Unsupported("no CUDA PagedAttention kernel is registered for K/V storage pair (" +
                           KvFormatToString(q.pair.k) + " / " + KvFormatToString(q.pair.v) +
                           ") with this activation type",
                       kPagedSummary);
  }

  const bool standard_backend = ks == vs && IsStandardPagedKvSideCodec(k) && IsStandardPagedKvSideCodec(v) &&
                                !(ks == kDataTypeFloat16 && act_bf16);  // bf16 act + fp16 cache: rel-bias kernel only
  if (standard_backend) {
    return Supported(KvFormatQuality::kProduction, "", kPagedSummary);
  }

  // Experimental reference path: warp-per-row append kernel.
  if (q.head_dim != 32 && q.head_dim != 64 && q.head_dim != 128 && q.head_dim != 256) {
    const std::string required =
        q.head_dim > 0 ? "head_dim in {32, 64, 128, 256}, got " + std::to_string(q.head_dim)
                       : std::string(
                             "a known head width in {32, 64, 128, 256}, which could not be derived from the "
                             "node's attributes, query/key shapes, or cache shape");
    return Unsupported("the experimental KvFormat PagedAttention kernels require " + required, kPagedSummary);
  }
  const bool k8v4 = k.kind == KvSideCodecKind::kFp8PerTokenHeadFp16 && v.kind == KvSideCodecKind::kNvfp4G16Fp8;
  const bool int8_g64 = k.kind == KvSideCodecKind::kInt8G64Fp16 && v.kind == KvSideCodecKind::kInt8G64Fp16;
  const bool fp8_token_head = k.kind == KvSideCodecKind::kFp8PerTokenHeadFp16 &&
                              v.kind == KvSideCodecKind::kFp8PerTokenHeadFp16;
  const bool int8_token_head = k.kind == KvSideCodecKind::kInt8PerTokenHeadFp32 &&
                               v.kind == KvSideCodecKind::kInt8PerTokenHeadFp32;
  const bool nvfp4_g16 = k.kind == KvSideCodecKind::kNvfp4G16Fp8 && v.kind == KvSideCodecKind::kNvfp4G16Fp8;
  return Supported(
      KvFormatQuality::kExperimental,
      k8v4 || int8_g64 || fp8_token_head || int8_token_head || nvfp4_g16
          ? "format uses optimized Inkling relative-attention kernels where eligible, reference kernels otherwise"
          : "format runs on the reference split-KV kernel",
      kPagedSummary);
}

constexpr const char* kSparsePagedSummary =
    "CUDA SparsePagedAttention. Production: native (== activation type) and int8 with fp32 PER_TENSOR or "
    "PER_CHANNEL scales. "
    "Not implemented: every other format (fp8, int4, NVFP4, PER_TOKEN_HEAD / PER_GROUP scales, rotation, asymmetric K/V).";

KvFormatCapsResult CheckCudaSparsePagedAttention(const KvFormatCapsQuery& q) {
  if (!IsFp16OrBf16(q.activation_type)) {
    return Unsupported("CUDA SparsePagedAttention requires float16 or bfloat16 activations", kSparsePagedSummary);
  }
  if (q.pair.window.has_value()) {
    return Unsupported("recent-token windows are not implemented for CUDA SparsePagedAttention", kSparsePagedSummary);
  }
  KvSideCodecInfo k, v;
  std::string reason;
  if (!ClassifyPair(q, k, v, reason)) return Unsupported(reason, kSparsePagedSummary);

  auto side_ok = [&](const KvSideCodecInfo& c) {
    if (c.rotate_hadamard || c.rotate_rht) return false;
    if (c.kind == KvSideCodecKind::kInt8StaticFp32) return true;
    return KvSideCodecStorageType(c.kind) == q.activation_type;
  };
  if (!side_ok(k) || !side_ok(v) || KvSideCodecStorageType(k.kind) != KvSideCodecStorageType(v.kind)) {
    return Unsupported("K/V format pair (" + KvFormatToString(q.pair.k) + " / " + KvFormatToString(q.pair.v) +
                           ") is not implemented by CUDA SparsePagedAttention",
                       kSparsePagedSummary);
  }
  return Supported(KvFormatQuality::kProduction, "", kSparsePagedSummary);
}

constexpr const char* kDynamicSparseSummary =
    "CUDA DynamicSparseAttention. Production: native (== activation type, or fp16) and int8 with fp32 "
    "PER_CHANNEL scales; host-backed past_key/past_value with the device hot cache (batch 1). "
    "Experimental (runtime-format kernels, head_dim in {32,64,128,256}): presets k8v4, nvfp4_g16, k4v4_cptc, k4v2_cptc, k2v2_cptc. "
    "Not implemented: every other format.";

KvFormatCapsResult CheckCudaDynamicSparseAttention(const KvFormatCapsQuery& q) {
  if (!IsFp16OrBf16(q.activation_type) && q.activation_type != kDataTypeFloat) {
    return Unsupported("CUDA DynamicSparseAttention requires float, float16, or bfloat16 activations",
                       kDynamicSparseSummary);
  }
  KvSideCodecInfo k, v;
  std::string reason;
  if (!ClassifyPair(q, k, v, reason)) return Unsupported(reason, kDynamicSparseSummary);

  const bool is_k8v4 = k.kind == KvSideCodecKind::kFp8PerTokenHeadFp16 && k.rotate_hadamard &&
                       v.kind == KvSideCodecKind::kNvfp4G16Fp8 && v.rotate_hadamard;
  const bool is_nvfp4 = k.kind == KvSideCodecKind::kNvfp4G16Fp8 && k.rotate_hadamard &&
                        v.kind == KvSideCodecKind::kNvfp4G16Fp8 && v.rotate_hadamard;
  const bool is_k4v4_cptc = k.kind == KvSideCodecKind::kCptc4L10Bms16Fp16 && k.rotate_rht &&
                            v.kind == KvSideCodecKind::kCptc4L10Bms16Fp16 && v.rotate_rht;
  const bool is_k4v2_cptc = k.kind == KvSideCodecKind::kCptc4L10Bms16Fp16 && k.rotate_rht &&
                            v.kind == KvSideCodecKind::kCptc2L10Bms16Fp16 && v.rotate_rht;
  const bool is_k2v2_cptc = k.kind == KvSideCodecKind::kCptc2L10Bms16Fp16 && k.rotate_rht &&
                            v.kind == KvSideCodecKind::kCptc2L10Bms16Fp16 && v.rotate_rht;
  const bool is_cptc = is_k4v4_cptc || is_k4v2_cptc || is_k2v2_cptc;
  if (is_k8v4 || is_nvfp4 || is_cptc) {
    if (q.pair.window.has_value()) {
      if (!is_cptc) {
        return Unsupported("recent-token windows are only implemented for CPTC presets on CUDA DynamicSparseAttention",
                           kDynamicSparseSummary);
      }
      const auto& w = *q.pair.window;
      const auto copy_codec = ClassifyKvSideCodec(w.copy_format, kDataTypeBFloat16);
      if (w.sink_tokens != 128 || w.ring_tokens != 256 || w.read_distance != 224 || !w.k || !w.v ||
          w.copy_format.encoding != KvEncoding::kNative || w.copy_format.element != KvLogicalType::kBFloat16 ||
          copy_codec.kind != KvSideCodecKind::kBf16 || copy_codec.rotate_hadamard || copy_codec.rotate_rht) {
        return Unsupported("CPTC presets support only the 128,256,224,kv,bf16 recent-token window",
                           kDynamicSparseSummary);
      }
    }
    if (q.head_dim > 0 && q.head_dim != 32 && q.head_dim != 64 && q.head_dim != 128 && q.head_dim != 256) {
      return Unsupported("DynamicSparseAttention dynamic KV formats require head_dim in {32, 64, 128, 256}, got " +
                             std::to_string(q.head_dim),
                         kDynamicSparseSummary);
    }
    return Supported(KvFormatQuality::kExperimental,
                     "format uses optimized tensor-core kernels for head_dim=256 and FP32 reference otherwise",
                     kDynamicSparseSummary);
  }
  if (q.pair.window.has_value()) {
    return Unsupported("recent-token windows are only implemented for CPTC presets on CUDA DynamicSparseAttention",
                       kDynamicSparseSummary);
  }

  auto side_ok = [&](const KvSideCodecInfo& c) {
    if (c.rotate_hadamard || c.rotate_rht) return false;
    if (c.kind == KvSideCodecKind::kInt8StaticFp32) return c.static_per_channel;
    const int32_t st = KvSideCodecStorageType(c.kind);
    return st == q.activation_type || st == kDataTypeFloat16;
  };
  if (!side_ok(k) || !side_ok(v) || KvSideCodecStorageType(k.kind) != KvSideCodecStorageType(v.kind)) {
    return Unsupported("K/V format pair (" + KvFormatToString(q.pair.k) + " / " + KvFormatToString(q.pair.v) +
                           ") is not implemented by CUDA DynamicSparseAttention",
                       kDynamicSparseSummary);
  }
  return Supported(KvFormatQuality::kProduction, "", kDynamicSparseSummary);
}

}  // namespace

KvFormatCapsResult CheckKvFormatCapabilities(const KvFormatCapsQuery& query) {
  // Partitioning gives the node to the first registered EP that has a matching kernel, so the EPs are checked in
  // registration order. WebGPU implements these operators for native caches: it takes a node whose rewritten types
  // match its kernel, and would then fail on (or silently ignore) a format it does not implement. A rewrite that
  // changes the cache types away from WebGPU's constraints falls through to the next EP.
  const bool has_cuda = HasEp(query.target_eps, "CUDAExecutionProvider");
  for (const auto& ep : query.target_eps) {
    if (ep == "CUDAExecutionProvider") break;
    if (ep != "WebGpuExecutionProvider" || !WebGpuKernelMatches(query)) continue;
    // WebGPU's kernels also require the caches to store the activation type, so a rewrite to another native type
    // (e.g. FP16 caches for FP32 DynamicSparseAttention) would match its registration but fail at execution.
    const bool webgpu_cache_mismatch = query.pair.k.StorageDataType(query.activation_type) != query.activation_type ||
                                       query.pair.v.StorageDataType(query.activation_type) != query.activation_type;
    if (!webgpu_cache_mismatch && IsNativeKvSide(query.pair.k) && IsNativeKvSide(query.pair.v)) {
      return Supported(KvFormatQuality::kProduction, "", kWebGpuSummary);
    }
    return Unsupported("WebGpuExecutionProvider would be assigned '" + std::string(query.op_type) +
                           "' and implements only native KV caches that store the activation type" +
                           (has_cuda ? std::string(". Register the CUDA EP first to use runtime KV formats") : ""),
                       has_cuda ? "CUDAExecutionProvider registered ahead of other EPs that implement the operator"
                                : kWebGpuSummary);
  }
  if (!has_cuda) {
    return Unsupported("no target execution provider implements this KV cache format for '" +
                           std::string(query.op_type) +
                           "' (runtime KV formats need the CUDA EP; WebGPU supports native caches of the activation "
                           "type only)",
                       "CUDAExecutionProvider");
  }
  if (query.op_type == "PagedAttention") return CheckCudaPagedAttention(query);
  if (query.op_type == "SparsePagedAttention") return CheckCudaSparsePagedAttention(query);
  if (query.op_type == "DynamicSparseAttention") return CheckCudaDynamicSparseAttention(query);
  return Unsupported("unsupported operator for KV cache format rewriting: '" + std::string(query.op_type) + "'",
                     "PagedAttention, SparsePagedAttention, DynamicSparseAttention");
}

}  // namespace kv_cache
}  // namespace onnxruntime
