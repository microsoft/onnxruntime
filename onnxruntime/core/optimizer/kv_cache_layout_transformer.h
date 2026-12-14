// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
//
// Pre-partition graph contract transformer for runtime KV cache format switching (P0) and
// host-tiered streaming I/O wiring (P1). Applied explicitly in InferenceSession::TransformGraph
// (regardless of graph_optimization_level), following GqaValueLayoutTransformer.

#pragma once

#include <string>
#include <string_view>

#include "core/framework/config_options.h"
#include "core/session/onnxruntime_session_options_config_keys.h"

#if !defined(ORT_MINIMAL_BUILD)
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "core/framework/kv_cache_format.h"
#include "core/optimizer/graph_transformer.h"
#include "core/optimizer/kv_cache_format_caps.h"
#endif

namespace onnxruntime {

// Returns true when any session.kv_cache.* graph-rewriting option is present.
inline bool HasKvCacheLayoutConfig(const ConfigOptions& config_options) {
  const std::string_view keys[] = {
      kOrtSessionOptionsKvCachePreset,
      kOrtSessionOptionsKvCacheFormatK,
      kOrtSessionOptionsKvCacheFormatV,
      kOrtSessionOptionsKvCacheGranularityK,
      kOrtSessionOptionsKvCacheGranularityV,
      kOrtSessionOptionsKvCacheWindow,
      kOrtSessionOptionsKvCacheStreamedInputs,
  };
  const std::string_view prefix = kOrtSessionOptionsKvCacheLayerFormatPrefix;
  for (const auto& [key, val] : config_options.GetConfigOptionsMap()) {
    if (val.empty()) continue;
    const std::string_view name{key};
    if (name.size() > prefix.size() && name.starts_with(prefix)) {
      return true;
    }
    for (const auto option : keys) {
      if (name == option) return true;
    }
  }
  return false;
}

#if !defined(ORT_MINIMAL_BUILD)
struct KvCacheLayoutConfig {
  kv_cache::KvCacheFormatPair global_pair;
  std::unordered_map<std::string, kv_cache::KvCacheFormatPair> layer_overrides;  // keyed by key-cache input name
  std::unordered_set<std::string> streamed_inputs;                               // key-cache input names for P1 tiering
  bool strict = true;
  bool has_any_setting = false;
};

// Parses session.kv_cache.* options into KvCacheLayoutConfig.
Status ParseKvCacheLayoutConfig(const ConfigOptions& config_options, KvCacheLayoutConfig& out);

class KvCacheLayoutTransformer final : public GraphTransformer {
 public:
  // `build_features` describes the in-tree CUDA EP (this core binary); `plugin_features` describes a registered CUDA
  // plugin EP (see KvFormatBuildFeaturesFromKernelRegistry).
  KvCacheLayoutTransformer(KvCacheLayoutConfig config,
                           std::vector<std::string> registered_eps,
                           kv_cache::KvFormatBuildFeatures build_features = kv_cache::DefaultKvFormatBuildFeatures(),
                           kv_cache::KvFormatBuildFeatures plugin_features = {})
      : GraphTransformer("KvCacheLayoutTransformer"),
        config_(std::move(config)),
        registered_eps_(std::move(registered_eps)),
        build_features_(build_features),
        plugin_features_(plugin_features) {}

 private:
  Status ApplyImpl(Graph& graph, bool& modified, int graph_level, const logging::Logger& logger) const override;

  KvCacheLayoutConfig config_;
  std::vector<std::string> registered_eps_;
  kv_cache::KvFormatBuildFeatures build_features_;
  kv_cache::KvFormatBuildFeatures plugin_features_;
};

#endif  // !defined(ORT_MINIMAL_BUILD)

}  // namespace onnxruntime
