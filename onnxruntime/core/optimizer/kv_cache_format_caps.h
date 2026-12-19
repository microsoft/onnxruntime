// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
//
// Which KV cache formats the operator kernels implement, keyed by (op_type, target EPs, activation_type,
// KvCacheFormatPair) plus geometry predicates. The KV cache format rewrite (kv_cache_layout_transformer.h) checks a
// request against it. The rewrite targets a build with every optional KV cache kernel (FP8 and packed 4-bit caches); a
// build without them rejects such formats when it creates the session.

#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "core/framework/kv_cache_format.h"

namespace onnxruntime {
namespace kv_cache {

struct KvFormatCapsQuery {
  std::string_view op_type;                      // "PagedAttention", "SparsePagedAttention", "DynamicSparseAttention"
  std::vector<std::string> target_eps;           // the execution providers the model runs on, in registration order
  int32_t activation_type = kDataTypeUndefined;  // TensorProto_DataType of query (e.g. FP16/BF16)
  int64_t head_dim = 0;                          // logical head_size (> 0 if known)
  KvCacheFormatPair pair;
};

// Quality tier of a supported combination.
//   kProduction:   served by the tuned backends (Flash / XQA / cuDNN / decode kernels, or the op's only kernel).
//   kExperimental: served by the reference KvFormat kernels. Numerically validated, intended for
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

// Evaluates whether the target EP that would be assigned the node supports (op_type, activation_type, head_dim, pair).
KvFormatCapsResult CheckKvFormatCapabilities(const KvFormatCapsQuery& query);

}  // namespace kv_cache
}  // namespace onnxruntime
