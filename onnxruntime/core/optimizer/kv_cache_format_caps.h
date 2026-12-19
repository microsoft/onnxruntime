// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
//
// Core-owned capability query for runtime KV cache formats. Keyed by
// (op_type, ep_type, activation_type, KvCacheFormatPair) plus geometry predicates.
// Lives in onnxruntime_optimizer so it does not cross the separately built CUDA provider boundary.

#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "core/framework/kv_cache_format.h"

namespace onnxruntime {
class KernelRegistry;

namespace kv_cache {

struct KvFormatBuildFeatures {
  bool cuda_fp8_kv = true;
  bool cuda_int4_kv = true;
  bool runtime_kv_formats = true;  // false for a CUDA plugin EP built before runtime KV formats / host tiering
};

struct KvFormatCapsQuery {
  std::string_view op_type;  // "PagedAttention", "SparsePagedAttention", "DynamicSparseAttention"
  std::vector<std::string> registered_eps;
  int32_t activation_type = kDataTypeUndefined;  // TensorProto_DataType of query (e.g. FP16/BF16)
  int64_t head_dim = 0;                          // logical head_size (> 0 if known)
  KvCacheFormatPair pair;
  KvFormatBuildFeatures features;         // in-tree CUDA EP (this core binary's build flags)
  KvFormatBuildFeatures plugin_features;  // CUDA plugin EP, from its kernel registry (all true when unknown)
  bool tiered = false;                    // node is host-tiered (session.kv_cache.streamed_inputs)
};

// Quality tier of a supported combination.
//   kProduction:   served by the tuned backends (Flash / XQA / cuDNN / decode kernels, or the op's only kernel).
//   kExperimental: served by the reference KvFormat / tiered kernels. Numerically validated, intended for
//                  accuracy evaluation; not performance-tuned (no tensor cores, prefill is O(T x L)).
enum class KvFormatQuality : uint8_t { kProduction = 0,
                                       kExperimental = 1 };

inline const char* KvFormatQualityName(KvFormatQuality q) noexcept {
  return q == KvFormatQuality::kProduction ? "production" : "experimental";
}

struct KvFormatCapsResult {
  bool supported = false;
  KvFormatQuality quality = KvFormatQuality::kProduction;
  std::string reason;
  std::string supported_summary;
};

// Evaluates whether at least one registered EP supports (op_type, activation_type, head_dim, pair).
KvFormatCapsResult CheckKvFormatCapabilities(const KvFormatCapsQuery& query);

// Build-time default feature flags for this ORT binary.
KvFormatBuildFeatures DefaultKvFormatBuildFeatures() noexcept;

// Feature flags of a separately built EP (e.g. the CUDA plugin EP), read from the cache types its PagedAttention
// kernels register. Returns all true when the registry has no PagedAttention kernel to inspect.
KvFormatBuildFeatures KvFormatBuildFeaturesFromKernelRegistry(const KernelRegistry& registry);

}  // namespace kv_cache
}  // namespace onnxruntime
