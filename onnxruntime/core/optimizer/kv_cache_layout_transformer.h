// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
//
// Writes KV cache formats into a model: the k_cache_format / v_cache_format attributes of PagedAttention,
// SparsePagedAttention, and DynamicSparseAttention nodes, the storage types of their cache inputs and outputs, and the
// side-plane inputs and outputs the formats use. It runs ahead of time on a model that is then saved as a graph-only
// variant (onnxruntime/python/tools/kv_cache_format_variant.py); sessions never rewrite KV cache formats.

#pragma once

#if !defined(ORT_MINIMAL_BUILD)

#include <map>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "core/common/path_string.h"
#include "core/framework/kv_cache_format.h"
#include "core/graph/onnx_protobuf.h"
#include "core/optimizer/graph_transformer.h"

namespace onnxruntime {

struct KvCacheLayoutConfig {
  kv_cache::KvCacheFormatPair global_pair;
  std::unordered_map<std::string, kv_cache::KvCacheFormatPair> layer_overrides;  // keyed by key-cache input name
  bool strict = true;
  bool has_any_setting = false;
};

// Parses the global K/V pair `global_spec` (a preset name, one side applied to both K and V, or "k=<side>|v=<side>";
// empty for none) and the pairs of individual layers, keyed by the name of the layer's key-cache graph input. With
// `strict`, a format that cannot be applied to a node fails; otherwise the node is left unchanged with a warning.
Status ParseKvCacheLayoutConfig(std::string_view global_spec, const std::map<std::string, std::string>& layer_specs,
                                bool strict, KvCacheLayoutConfig& out);

class KvCacheLayoutTransformer final : public GraphTransformer {
 public:
  // `target_eps`: the execution providers the model runs on, in registration order.
  KvCacheLayoutTransformer(KvCacheLayoutConfig config, std::vector<std::string> target_eps)
      : GraphTransformer("KvCacheLayoutTransformer"),
        config_(std::move(config)),
        target_eps_(std::move(target_eps)) {}

 private:
  Status ApplyImpl(Graph& graph, bool& modified, int graph_level, const logging::Logger& logger) const override;

  KvCacheLayoutConfig config_;
  std::vector<std::string> target_eps_;
};

// Applies `config` to `model_proto` for a model that runs on `target_eps` (in registration order), built with every
// optional KV cache kernel; a build without them rejects the formats when it creates the session. Initializers that
// reference external data files are neither read nor copied, so the result can be saved as a graph-only variant next
// to the original weights. `model_path` is the source model's path, empty when unknown: resolving the graph reads any
// small external initializer it needs (such as a constant Gather index) relative to it. Sets `modified` to whether the
// graph changed.
Status ApplyKvCacheLayoutToModel(ONNX_NAMESPACE::ModelProto& model_proto, const KvCacheLayoutConfig& config,
                                 std::vector<std::string> target_eps, bool& modified, const logging::Logger& logger,
                                 const PathString& model_path = PathString());

}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD)
