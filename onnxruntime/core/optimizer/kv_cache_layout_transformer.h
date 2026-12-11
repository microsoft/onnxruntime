// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
//
// Pre-partition graph contract transformer for runtime KV cache format switching (P0) and
// host-tiered streaming I/O wiring (P1). Applied explicitly in InferenceSession::TransformGraph
// (regardless of graph_optimization_level), following GqaValueLayoutTransformer.

#pragma once

#include <functional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "core/framework/config_options.h"
#include "core/framework/kv_cache_format.h"
#include "core/optimizer/graph_transformer.h"
#include "core/optimizer/kv_cache_format_caps.h"
#include "core/session/onnxruntime_session_options_config_keys.h"

namespace onnxruntime {

struct KvCacheLayoutConfig {
  kv_cache::KvCacheFormatPair global_pair;
  std::unordered_map<std::string, kv_cache::KvCacheFormatPair> layer_overrides;  // keyed by key-cache input name
  std::unordered_set<std::string> streamed_inputs;                               // key-cache input names for P1 tiering
  std::string scales_file;
  bool strict = true;
  bool has_any_setting = false;
};

// Returns true when any session.kv_cache.* graph-rewriting option is present. Header-only so that sessions in
// minimal builds, which load only ORT format models, can reject these options.
inline bool HasKvCacheLayoutConfig(const ConfigOptions& config_options) {
  static const char* const kKeys[] = {
      kOrtSessionOptionsKvCachePreset,
      kOrtSessionOptionsKvCacheFormatK,
      kOrtSessionOptionsKvCacheFormatV,
      kOrtSessionOptionsKvCacheGranularityK,
      kOrtSessionOptionsKvCacheGranularityV,
      kOrtSessionOptionsKvCacheStreamedInputs,
  };
  for (const char* key : kKeys) {
    std::string val;
    if (config_options.TryGetConfigEntry(key, val) && !val.empty()) {
      return true;
    }
  }
  const std::string_view prefix = kOrtSessionOptionsKvCacheLayerFormatPrefix;
  for (const auto& [key, val] : config_options.GetConfigOptionsMap()) {
    if (!val.empty() && key.size() > prefix.size() && key.compare(0, prefix.size(), prefix) == 0) {
      return true;
    }
  }
  return false;
}

// Parses session.kv_cache.* options into KvCacheLayoutConfig.
Status ParseKvCacheLayoutConfig(const ConfigOptions& config_options, KvCacheLayoutConfig& out);

class KvCacheLayoutTransformer final : public GraphTransformer {
 public:
  using CapsCheckerFn = std::function<kv_cache::KvFormatCapsResult(const kv_cache::KvFormatCapsQuery&)>;

  KvCacheLayoutTransformer(KvCacheLayoutConfig config,
                           std::vector<std::string> registered_eps,
                           kv_cache::KvFormatBuildFeatures build_features = kv_cache::DefaultKvFormatBuildFeatures(),
                           CapsCheckerFn caps_checker = nullptr)
      : GraphTransformer("KvCacheLayoutTransformer"),
        config_(std::move(config)),
        registered_eps_(std::move(registered_eps)),
        build_features_(build_features),
        caps_checker_(std::move(caps_checker)) {}

 private:
  Status ApplyImpl(Graph& graph, bool& modified, int graph_level, const logging::Logger& logger) const override;

  KvCacheLayoutConfig config_;
  std::vector<std::string> registered_eps_;
  kv_cache::KvFormatBuildFeatures build_features_;
  CapsCheckerFn caps_checker_;
};

}  // namespace onnxruntime
