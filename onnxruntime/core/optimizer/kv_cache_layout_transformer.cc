// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "core/optimizer/kv_cache_layout_transformer.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "core/common/logging/logging.h"
#include "core/graph/graph_utils.h"
#include "core/graph/onnx_protobuf.h"
#include "core/session/onnxruntime_session_options_config_keys.h"
#include "nlohmann/json.hpp"

namespace onnxruntime {

namespace {

using namespace kv_cache;

struct KvRewriteDescriptor {
  const char* op_type = nullptr;
  int k_idx = 3;
  int v_idx = 4;
  int block_table_idx = -1;
  int k_scale_idx = -1;
  int v_scale_idx = -1;
  int k_out_idx = 1;
  int v_out_idx = 2;
  int k_side_out_idx = -1;
  int v_side_out_idx = -1;
  int k_host_idx = -1;
  int v_host_idx = -1;
  int k_side_host_idx = -1;
  int v_side_host_idx = -1;
  int host_version_idx = -1;
  bool has_quant_attrs = false;
  bool has_cache_dtype_attrs = false;
  bool flat_per_channel_scales = false;
};

const KvRewriteDescriptor* FindDescriptor(std::string_view op_type) {
  static constexpr KvRewriteDescriptor kDescriptors[] = {
      {"PagedAttention",
       /*k_idx=*/3, /*v_idx=*/4, /*block_table_idx=*/7,
       /*k_scale_idx=*/14, /*v_scale_idx=*/15,
       /*k_out_idx=*/1, /*v_out_idx=*/2,
       /*k_side_out_idx=*/3, /*v_side_out_idx=*/4,
       /*k_host_idx=*/24, /*v_host_idx=*/25,
       /*k_side_host_idx=*/26, /*v_side_host_idx=*/27,
       /*host_version_idx=*/-1,
       /*has_quant_attrs=*/true, /*has_cache_dtype_attrs=*/true, /*flat_per_channel_scales=*/false},
      {"SparsePagedAttention",
       /*k_idx=*/3, /*v_idx=*/4, /*block_table_idx=*/7,
       /*k_scale_idx=*/19, /*v_scale_idx=*/20,
       /*k_out_idx=*/1, /*v_out_idx=*/2,
       /*k_side_out_idx=*/3, /*v_side_out_idx=*/4,
       /*k_host_idx=*/22, /*v_host_idx=*/23,
       /*k_side_host_idx=*/24, /*v_side_host_idx=*/25,
       /*host_version_idx=*/26,
       /*has_quant_attrs=*/true, /*has_cache_dtype_attrs=*/true, /*flat_per_channel_scales=*/false},
      {"DynamicSparseAttention",
       /*k_idx=*/3, /*v_idx=*/4, /*block_table_idx=*/-1,
       /*k_scale_idx=*/18, /*v_scale_idx=*/19,
       /*k_out_idx=*/1, /*v_out_idx=*/2,
       /*k_side_out_idx=*/4, /*v_side_out_idx=*/5,
       /*k_host_idx=*/-1, /*v_host_idx=*/-1,
       /*k_side_host_idx=*/-1, /*v_side_host_idx=*/-1,
       /*host_version_idx=*/-1,
       /*has_quant_attrs=*/false, /*has_cache_dtype_attrs=*/true, /*flat_per_channel_scales=*/true},
  };
  for (const auto& d : kDescriptors) {
    if (op_type == d.op_type) return &d;
  }
  return nullptr;
}

bool HasInput(const Node& node, int index) {
  return index >= 0 && static_cast<size_t>(index) < node.InputDefs().size() &&
         node.InputDefs()[index] != nullptr && node.InputDefs()[index]->Exists();
}

bool HasOutput(const Node& node, int index) {
  return index >= 0 && static_cast<size_t>(index) < node.OutputDefs().size() &&
         node.OutputDefs()[index] != nullptr && node.OutputDefs()[index]->Exists();
}

std::string GetStringAttr(const Node& node, const std::string& attr_name, const std::string& default_value = "") {
  const auto* attr = graph_utils::GetNodeAttribute(node, attr_name);
  return (attr != nullptr && attr->has_s()) ? attr->s() : default_value;
}

int64_t GetIntAttr(const Node& node, const std::string& attr_name, int64_t default_value = 0) {
  const auto* attr = graph_utils::GetNodeAttribute(node, attr_name);
  return (attr != nullptr && attr->has_i()) ? attr->i() : default_value;
}

bool IsNonInitializerGraphInput(const Graph& graph, const NodeArg* arg) {
  if (arg == nullptr || !arg->Exists()) return false;
  const ONNX_NAMESPACE::TensorProto* init = nullptr;
  if (graph.GetInitializedTensor(arg->Name(), init)) return false;
  for (const auto* input : graph.GetInputs()) {
    if (input != nullptr && input->Name() == arg->Name()) return true;
  }
  return false;
}

int32_t GetElementType(const NodeArg* arg) {
  if (arg == nullptr || arg->TypeAsProto() == nullptr || !arg->TypeAsProto()->has_tensor_type()) {
    return kDataTypeUndefined;
  }
  return arg->TypeAsProto()->tensor_type().elem_type();
}

const char* LogicalTypeToOpCacheDtypeAttr(KvLogicalType t) {
  switch (t) {
    case KvLogicalType::kFloat16:
      return "float16";
    case KvLogicalType::kBFloat16:
      return "bfloat16";
    case KvLogicalType::kInt8:
      return "int8";
    case KvLogicalType::kFloat8E4M3FN:
      return "float8e4m3fn";
    case KvLogicalType::kInt4:
      return "int4";
    case KvLogicalType::kFloat4E2M1:
      return "float4e2m1";
    default:
      return "";
  }
}

const char* GranularityToOpQuantAttr(KvQuantGranularity g) {
  switch (g) {
    case KvQuantGranularity::kNone:
      return "NONE";
    case KvQuantGranularity::kPerTensor:
      return "PER_TENSOR";
    case KvQuantGranularity::kPerChannel:
      return "PER_CHANNEL";
    case KvQuantGranularity::kPerTokenHead:
      return "PER_TOKEN_HEAD";
    case KvQuantGranularity::kPerGroup:
      return "PER_GROUP";
  }
  return "NONE";
}

// Derive logical head_size / kv_heads from attributes and query/key shapes — NEVER from the
// current cache last dimension, so rewriting an already-packed int4/fp4 graph is idempotent.
struct DerivedGeometry {
  int64_t kv_heads = 0;
  int64_t head_size = 0;
  int64_t v_head_size = 0;
};

DerivedGeometry DeriveNodeGeometry(const Node& node) {
  DerivedGeometry g;
  const int64_t num_heads = GetIntAttr(node, "num_heads", 0);
  g.kv_heads = GetIntAttr(node, "kv_num_heads", 0);
  const int64_t v_hs_attr = GetIntAttr(node, "v_head_size", 0);

  if (HasInput(node, 1)) {
    const auto* k_shape = node.InputDefs()[1]->Shape();
    if (k_shape != nullptr && k_shape->dim_size() >= 2 && g.kv_heads > 0) {
      const auto& last = k_shape->dim(k_shape->dim_size() - 1);
      if (last.has_dim_value() && last.dim_value() > 0 && (last.dim_value() % g.kv_heads) == 0) {
        const bool packed_kv = node.OpType() == "PagedAttention" && HasInput(node, 17) && !HasInput(node, 2);
        g.head_size = last.dim_value() / (g.kv_heads * (packed_kv ? 2 : 1));
      }
    }
  }
  if (g.head_size == 0 && HasInput(node, 0)) {
    const auto* q_shape = node.InputDefs()[0]->Shape();
    if (q_shape != nullptr && q_shape->dim_size() >= 2 && num_heads > 0) {
      const auto& last = q_shape->dim(q_shape->dim_size() - 1);
      if (last.has_dim_value() && last.dim_value() > 0) {
        if (HasInput(node, 1) || HasInput(node, 2)) {
          if (last.dim_value() % num_heads == 0) {
            g.head_size = last.dim_value() / num_heads;
          }
        } else if (g.kv_heads > 0) {
          const int64_t total_heads = num_heads + 2 * g.kv_heads;
          if (last.dim_value() % total_heads == 0) {
            g.head_size = last.dim_value() / total_heads;
          }
        }
      }
    }
  }
  if (g.head_size == 0 && node.OpType() == "DynamicSparseAttention" &&
      GetStringAttr(node, "k_cache_format").empty() && HasInput(node, 3)) {
    const auto* pk_shape = node.InputDefs()[3]->Shape();
    if (pk_shape != nullptr && pk_shape->dim_size() == 4) {
      const auto& last = pk_shape->dim(3);
      if (last.has_dim_value() && last.dim_value() > 0) {
        g.head_size = last.dim_value();
      }
    }
  }
  g.v_head_size = v_hs_attr > 0 ? v_hs_attr : g.head_size;
  return g;
}

// Count targeted attention ops in any nested subgraphs recursively.
size_t CountTargetedNodesInSubgraphs(const Graph& graph) {
  size_t count = 0;
  for (const auto& node : graph.Nodes()) {
    for (const auto& subgraph : node.GetSubgraphs()) {
      for (const auto& sub_node : subgraph->Nodes()) {
        if (sub_node.Domain() == kMSDomain && FindDescriptor(sub_node.OpType()) != nullptr) {
          ++count;
        }
      }
      count += CountTargetedNodesInSubgraphs(*subgraph);
    }
  }
  return count;
}

// Minimal safetensors loader for static FP32 scale tensors (optional scales_file).
struct LoadedScalesFile {
  std::unordered_map<std::string, std::vector<float>> tensors;

  static Status Load(const std::string& path, LoadedScalesFile& out) {
    if (path.empty()) return Status::OK();
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    ORT_RETURN_IF_NOT(file.is_open(), "Failed to open KV scales safetensors file: '", path, "'");
    const std::streamoff file_size = file.tellg();
    file.seekg(0, std::ios::beg);

    uint64_t header_len = 0;
    file.read(reinterpret_cast<char*>(&header_len), sizeof(header_len));
    ORT_RETURN_IF_NOT(file.good() && header_len > 0 && header_len < (64ULL << 20) &&
                          sizeof(header_len) + header_len <= static_cast<uint64_t>(file_size),
                      "Invalid safetensors header length in '", path, "'");

    std::string header_str(static_cast<size_t>(header_len), '\0');
    file.read(header_str.data(), static_cast<std::streamsize>(header_len));
    ORT_RETURN_IF_NOT(file.good(), "Failed to read safetensors header in '", path, "'");

    nlohmann::json header = nlohmann::json::parse(header_str, nullptr, /*allow_exceptions=*/false);
    ORT_RETURN_IF(header.is_discarded() || !header.is_object(),
                  "Failed to parse safetensors JSON header in '", path, "'");

    const uint64_t data_base = sizeof(uint64_t) + header_len;
    for (auto it = header.begin(); it != header.end(); ++it) {
      if (it.key() == "__metadata__") continue;
      if (!it.value().is_object()) continue;
      const std::string dtype = it.value().value("dtype", "");
      if (dtype != "F32") continue;
      const auto offsets = it.value().value("data_offsets", std::vector<uint64_t>{});
      if (offsets.size() != 2 || offsets[1] < offsets[0] || ((offsets[1] - offsets[0]) % sizeof(float)) != 0 ||
          offsets[1] > static_cast<uint64_t>(file_size) - data_base) {
        continue;
      }
      const size_t byte_len = static_cast<size_t>(offsets[1] - offsets[0]);
      std::vector<float> values(byte_len / sizeof(float));
      file.seekg(static_cast<std::streamoff>(data_base + offsets[0]), std::ios::beg);
      file.read(reinterpret_cast<char*>(values.data()), static_cast<std::streamsize>(byte_len));
      ORT_RETURN_IF_NOT(file.good(), "Failed to read scale tensor '", it.key(), "' from '", path, "'");
      out.tensors.emplace(it.key(), std::move(values));
    }
    return Status::OK();
  }

  const std::vector<float>* FindScale(const std::string& cache_input_name, bool is_key) const {
    auto it = tensors.find(cache_input_name + "_scale");
    if (it != tensors.end()) return &it->second;
    // Also match "layers.<L>.k_scale" / "layers.<L>.v_scale" from "past_key_values.<L>.key|value".
    constexpr std::string_view kPrefix = "past_key_values.";
    if (cache_input_name.rfind(kPrefix, 0) == 0) {
      const size_t dot = cache_input_name.find('.', kPrefix.size());
      if (dot != std::string::npos) {
        const std::string layer = cache_input_name.substr(kPrefix.size(), dot - kPrefix.size());
        const std::string key = "layers." + layer + (is_key ? ".k_scale" : ".v_scale");
        it = tensors.find(key);
        if (it != tensors.end()) return &it->second;
      }
    }
    return nullptr;
  }
};

Status RetypeNodeArg(NodeArg& arg, int32_t new_elem_type, int64_t new_last_dim, const logging::Logger& logger) {
  ONNX_NAMESPACE::TypeProto new_type;
  if (arg.TypeAsProto() != nullptr) {
    new_type = *arg.TypeAsProto();
  }
  auto* tt = new_type.mutable_tensor_type();
  tt->set_elem_type(new_elem_type);
  if (new_last_dim > 0 && tt->has_shape() && tt->shape().dim_size() > 0) {
    auto* last_dim = tt->mutable_shape()->mutable_dim(tt->shape().dim_size() - 1);
    last_dim->Clear();
    last_dim->set_dim_value(new_last_dim);
    arg.SetShape(tt->shape());
  }
  ORT_RETURN_IF_ERROR(arg.UpdateTypeAndShape(new_type, /*strict=*/false, /*override_types=*/true, logger));
  return Status::OK();
}

void EnsureNodeInputSize(Graph& graph, Node& node, size_t required_size) {
  auto& inputs = node.MutableInputDefs();
  auto& counts = node.MutableInputArgsCount();
  if (inputs.size() >= required_size) return;
  NodeArg& empty_arg = graph.GetOrCreateNodeArg("", nullptr);
  while (inputs.size() < required_size) {
    const size_t idx = inputs.size();
    inputs.push_back(&empty_arg);
    if (idx < counts.size()) {
      counts[idx] = 1;
    } else {
      counts.push_back(1);
    }
  }
}

void EnsureNodeOutputSize(Graph& graph, Node& node, size_t required_size) {
  auto& outputs = node.MutableOutputDefs();
  if (outputs.size() >= required_size) return;
  NodeArg& empty_arg = graph.GetOrCreateNodeArg("", nullptr);
  while (outputs.size() < required_size) {
    outputs.push_back(&empty_arg);
  }
}

ONNX_NAMESPACE::TypeProto MakeTensorTypeProto(int32_t elem_type, const ONNX_NAMESPACE::TensorShapeProto& shape) {
  ONNX_NAMESPACE::TypeProto tp;
  auto* tt = tp.mutable_tensor_type();
  tt->set_elem_type(elem_type);
  *tt->mutable_shape() = shape;
  return tp;
}

void AddOrUpdateFloatInitializer(Graph& graph, const std::string& name,
                                 const std::vector<int64_t>& dims,
                                 const std::vector<float>& values) {
  const ONNX_NAMESPACE::TensorProto* existing = nullptr;
  if (graph.GetInitializedTensor(name, existing)) {
    return;
  }
  ONNX_NAMESPACE::TensorProto proto;
  proto.set_name(name);
  proto.set_data_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT);
  for (int64_t d : dims) {
    proto.add_dims(d);
  }
  proto.mutable_raw_data()->assign(reinterpret_cast<const char*>(values.data()), values.size() * sizeof(float));
  graph.AddInitializedTensor(proto);
}

bool SideMatchesConverted(const Node& node, const NodeArg* cache_arg, const NodeArg* scale_arg,
                          const KvFormat& fmt, int32_t io_type, int64_t head_dim, bool is_key) {
  const std::string existing_fmt = GetStringAttr(node, is_key ? "k_cache_format" : "v_cache_format");
  const std::string target_fmt = KvFormatToString(fmt);
  if (existing_fmt.empty()) return false;
  if (existing_fmt != target_fmt) return false;
  const auto layout = fmt.Layout(head_dim, io_type);
  if (GetElementType(cache_arg) != layout.data_type) return false;
  if (head_dim > 0 && cache_arg != nullptr && cache_arg->Shape() != nullptr &&
      cache_arg->Shape()->dim_size() == 4) {
    const auto& last = cache_arg->Shape()->dim(3);
    if (last.has_dim_value() && last.dim_value() != layout.data_extent) return false;
  }
  if (layout.HasSidePlane() && (scale_arg == nullptr || !scale_arg->Exists())) {
    return false;
  }
  return true;
}

}  // namespace

bool HasKvCacheLayoutConfig(const ConfigOptions& config_options) {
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

Status ParseKvCacheLayoutConfig(const ConfigOptions& config_options, KvCacheLayoutConfig& out) {
  out = KvCacheLayoutConfig{};
  std::string err;

  std::string preset;
  if (config_options.TryGetConfigEntry(kOrtSessionOptionsKvCachePreset, preset) && !preset.empty()) {
    ORT_RETURN_IF_NOT(ParseKvFormatPair(preset, out.global_pair, err),
                      "Invalid '", kOrtSessionOptionsKvCachePreset, "': '", preset, "': ", err);
    out.has_any_setting = true;
  }

  std::string fmt_k, fmt_v, gran_k, gran_v;
  const bool has_k = config_options.TryGetConfigEntry(kOrtSessionOptionsKvCacheFormatK, fmt_k) && !fmt_k.empty();
  const bool has_v = config_options.TryGetConfigEntry(kOrtSessionOptionsKvCacheFormatV, fmt_v) && !fmt_v.empty();
  config_options.TryGetConfigEntry(kOrtSessionOptionsKvCacheGranularityK, gran_k);
  config_options.TryGetConfigEntry(kOrtSessionOptionsKvCacheGranularityV, gran_v);
  if (has_k) {
    ORT_RETURN_IF_NOT(ParseKvFormat(fmt_k, out.global_pair.k, err, gran_k),
                      "Invalid '", kOrtSessionOptionsKvCacheFormatK, "': ", err);
    out.has_any_setting = true;
  } else if (!gran_k.empty()) {
    ORT_RETURN_IF_NOT(ApplyKvGranularityOverride(out.global_pair.k, gran_k, err),
                      "Invalid '", kOrtSessionOptionsKvCacheGranularityK, "': ", err);
    out.has_any_setting = true;
  }
  if (has_v) {
    ORT_RETURN_IF_NOT(ParseKvFormat(fmt_v, out.global_pair.v, err, gran_v),
                      "Invalid '", kOrtSessionOptionsKvCacheFormatV, "': ", err);
    out.has_any_setting = true;
  } else if (!gran_v.empty()) {
    ORT_RETURN_IF_NOT(ApplyKvGranularityOverride(out.global_pair.v, gran_v, err),
                      "Invalid '", kOrtSessionOptionsKvCacheGranularityV, "': ", err);
    out.has_any_setting = true;
  }

  const std::string_view layer_prefix = kOrtSessionOptionsKvCacheLayerFormatPrefix;
  for (const auto& [key, spec] : config_options.GetConfigOptionsMap()) {
    if (spec.empty() || key.size() <= layer_prefix.size() || key.compare(0, layer_prefix.size(), layer_prefix) != 0) {
      continue;
    }
    const std::string key_name = key.substr(layer_prefix.size());
    KvCacheFormatPair pair;
    ORT_RETURN_IF_NOT(ParseKvFormatPair(spec, pair, err),
                      "Invalid layer format for '", key_name, "' ('", key, "'): ", err);
    out.layer_overrides[key_name] = std::move(pair);
    out.has_any_setting = true;
  }

  std::string streamed;
  if (config_options.TryGetConfigEntry(kOrtSessionOptionsKvCacheStreamedInputs, streamed) && !streamed.empty()) {
    out.has_any_setting = true;
    for (const auto raw_name : kv_cache::detail::SplitSv(streamed, ',')) {
      const auto name = kv_cache::detail::TrimSv(raw_name);
      if (!name.empty()) {
        out.streamed_inputs.insert(std::string(name));
      }
    }
  }

  config_options.TryGetConfigEntry(kOrtSessionOptionsKvCacheScalesFile, out.scales_file);

  std::string strict_str;
  if (config_options.TryGetConfigEntry(kOrtSessionOptionsKvCacheStrict, strict_str) && !strict_str.empty()) {
    ORT_RETURN_IF(strict_str != "0" && strict_str != "1",
                  "Invalid '", kOrtSessionOptionsKvCacheStrict, "': expected '0' or '1', got '", strict_str, "'");
    out.strict = (strict_str == "1");
  }

  return Status::OK();
}

Status KvCacheLayoutTransformer::ApplyImpl(Graph& graph, bool& modified, int graph_level,
                                           const logging::Logger& logger) const {
  if (graph_level > 0 || !config_.has_any_setting) {
    return Status::OK();
  }

  const size_t sub_count = CountTargetedNodesInSubgraphs(graph);
  if (sub_count > 0) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL,
                           "session.kv_cache.* options cannot rewrite ", sub_count,
                           " attention node(s) inside a subgraph; KV cache boundaries must reside in the main graph.");
  }

  LoadedScalesFile scales;
  ORT_RETURN_IF_ERROR(LoadedScalesFile::Load(config_.scales_file, scales));

  std::vector<const NodeArg*> new_graph_inputs(graph.GetInputs().begin(), graph.GetInputs().end());
  std::vector<const NodeArg*> new_graph_outputs(graph.GetOutputs().begin(), graph.GetOutputs().end());
  std::unordered_set<std::string> known_inputs;
  std::unordered_set<std::string> known_outputs;
  for (const auto* arg : new_graph_inputs) {
    if (arg != nullptr) known_inputs.insert(arg->Name());
  }
  for (const auto* arg : new_graph_outputs) {
    if (arg != nullptr) known_outputs.insert(arg->Name());
  }

  auto add_graph_input = [&](NodeArg& arg) {
    if (known_inputs.insert(arg.Name()).second) {
      new_graph_inputs.push_back(&arg);
    }
  };
  auto add_graph_output = [&](NodeArg& arg) {
    if (known_outputs.insert(arg.Name()).second) {
      new_graph_outputs.push_back(&arg);
    }
  };

  NodeArg* shared_block_table_tiered = nullptr;
  NodeArg* shared_host_block_version = nullptr;
  std::unordered_set<std::string> matched_streamed;

  for (auto& node : graph.Nodes()) {
    if (node.Domain() != kMSDomain) continue;
    const KvRewriteDescriptor* desc = FindDescriptor(node.OpType());
    if (desc == nullptr) continue;

    if (!HasInput(node, desc->k_idx)) continue;
    NodeArg* kin = node.MutableInputDefs()[desc->k_idx];
    NodeArg* vin = HasInput(node, desc->v_idx) ? node.MutableInputDefs()[desc->v_idx] : nullptr;

    if (!IsNonInitializerGraphInput(graph, kin)) {
      LOGS(logger, WARNING) << "KvCacheLayoutTransformer: skipping node '" << node.Name()
                            << "' because key cache input '" << kin->Name() << "' is not a graph input.";
      continue;
    }

    const bool is_latent = GetStringAttr(node, "kv_cache_layout", "SEPARATE") == "LATENT";
    if (!is_latent && vin != nullptr && !IsNonInitializerGraphInput(graph, vin)) {
      LOGS(logger, WARNING) << "KvCacheLayoutTransformer: skipping node '" << node.Name()
                            << "' because value cache input '" << vin->Name() << "' is not a graph input.";
      continue;
    }

    // Resolve format pair for this layer.
    KvCacheFormatPair pair = config_.global_pair;
    if (auto it = config_.layer_overrides.find(kin->Name()); it != config_.layer_overrides.end()) {
      pair = it->second;
    }

    const int32_t io_type = HasInput(node, 0) ? GetElementType(node.InputDefs()[0]) : GetElementType(kin);
    const DerivedGeometry geom = DeriveNodeGeometry(node);
    const bool wants_format = !pair.IsAuto();
    const bool wants_stream = config_.streamed_inputs.count(kin->Name()) > 0;
    if (!wants_format && !wants_stream) {
      continue;
    }

    if (wants_format) {
      const NodeArg* k_scale_cur = HasInput(node, desc->k_scale_idx) ? node.InputDefs()[desc->k_scale_idx] : nullptr;
      const NodeArg* v_scale_cur = HasInput(node, desc->v_scale_idx) ? node.InputDefs()[desc->v_scale_idx] : nullptr;

      // Check idempotence vs conflicting conversion.
      const std::string cur_k_fmt = GetStringAttr(node, "k_cache_format");
      const std::string cur_v_fmt = GetStringAttr(node, "v_cache_format");
      const bool k_already = pair.k.IsAuto() ||
                             SideMatchesConverted(node, kin, k_scale_cur, pair.k, io_type, geom.head_size, true);
      const bool v_already = is_latent || vin == nullptr || pair.v.IsAuto() ||
                             SideMatchesConverted(node, vin, v_scale_cur, pair.v, io_type, geom.v_head_size, false);

      if (!(k_already && v_already)) {
        if (!cur_k_fmt.empty() && !pair.k.IsAuto() && cur_k_fmt != KvFormatToString(pair.k)) {
          return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL, "Node '", node.Name(),
                                 "' already has k_cache_format='", cur_k_fmt,
                                 "', conflicting with requested '", KvFormatToString(pair.k), "'.");
        }
        if (!cur_v_fmt.empty() && !pair.v.IsAuto() && cur_v_fmt != KvFormatToString(pair.v)) {
          return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL, "Node '", node.Name(),
                                 "' already has v_cache_format='", cur_v_fmt,
                                 "', conflicting with requested '", KvFormatToString(pair.v), "'.");
        }

        // Check EP capabilities for the full K/V pair.
        KvFormatCapsQuery caps_q;
        caps_q.op_type = node.OpType();
        caps_q.registered_eps = registered_eps_;
        caps_q.activation_type = io_type;
        caps_q.head_dim = geom.head_size;
        caps_q.pair = pair;
        caps_q.features = build_features_;
        caps_q.tiered = wants_stream && desc->k_host_idx >= 0;
        const KvFormatCapsResult caps =
            caps_checker_ ? caps_checker_(caps_q) : CheckKvFormatCapabilities(caps_q);
        if (!caps.supported) {
          if (config_.strict) {
            return ORT_MAKE_STATUS(ONNXRUNTIME, NOT_IMPLEMENTED,
                                   "KvCacheLayoutTransformer: unsupported KV format for node '", node.Name(),
                                   "' (", node.OpType(), "): ", caps.reason, ". ", caps.supported_summary);
          }
          LOGS(logger, WARNING) << "KvCacheLayoutTransformer (strict=0): leaving node '" << node.Name()
                                << "' unchanged: " << caps.reason;
          continue;
        }
        if (caps.quality == KvFormatQuality::kExperimental) {
          LOGS(logger, WARNING) << "KvCacheLayoutTransformer: node '" << node.Name() << "' (" << node.OpType()
                                << ") uses an EXPERIMENTAL KV configuration (" << KvFormatPairToString(pair)
                                << "): " << caps.reason
                                << ". Suitable for accuracy evaluation; performance is not tuned.";
        }

        auto rewrite_side = [&](bool is_key, const KvFormat& fmt, NodeArg* cache_in, int out_idx,
                                int scale_in_idx, int side_out_idx, int64_t side_head_dim) -> Status {
          if (cache_in == nullptr || fmt.IsAuto()) return Status::OK();
          const auto layout = fmt.Layout(side_head_dim, io_type);
          ORT_RETURN_IF_ERROR(RetypeNodeArg(*cache_in, layout.data_type, layout.data_extent, logger));
          if (HasOutput(node, out_idx)) {
            ORT_RETURN_IF_ERROR(
                RetypeNodeArg(*node.MutableOutputDefs()[out_idx], layout.data_type, layout.data_extent, logger));
          }

          node.AddAttribute(is_key ? "k_cache_format" : "v_cache_format", KvFormatToString(fmt));
          if (desc->has_cache_dtype_attrs) {
            const char* logical_str = LogicalTypeToOpCacheDtypeAttr(fmt.element);
            if (logical_str[0] != '\0') {
              node.AddAttribute(is_key ? "k_cache_dtype" : "v_cache_dtype", std::string(logical_str));
            }
          }
          if (desc->has_quant_attrs) {
            node.AddAttribute(is_key ? "k_quant_type" : "v_quant_type",
                              std::string(GranularityToOpQuantAttr(fmt.scale.granularity)));
            if (fmt.scale.granularity == KvQuantGranularity::kPerGroup) {
              node.AddAttribute(is_key ? "k_quant_group_size" : "v_quant_group_size",
                                static_cast<int64_t>(fmt.scale.group_size));
            }
          }

          if (layout.HasSidePlane() && scale_in_idx >= 0) {
            // Dynamic per-row / per-group / side-record plane: [num_blocks, block_size, kv_heads, side_extent].
            ONNX_NAMESPACE::TensorShapeProto side_shape;
            if (cache_in->Shape() != nullptr && cache_in->Shape()->dim_size() == 4) {
              *side_shape.add_dim() = cache_in->Shape()->dim(0);
              *side_shape.add_dim() = cache_in->Shape()->dim(1);
              *side_shape.add_dim() = cache_in->Shape()->dim(2);
            } else {
              side_shape.add_dim()->set_dim_param("num_blocks");
              side_shape.add_dim()->set_dim_param("block_size");
              if (geom.kv_heads > 0) {
                side_shape.add_dim()->set_dim_value(geom.kv_heads);
              } else {
                side_shape.add_dim()->set_dim_param("kv_num_heads");
              }
            }
            side_shape.add_dim()->set_dim_value(layout.side_extent);
            const auto side_tp = MakeTensorTypeProto(layout.side_type, side_shape);
            const std::string side_in_name = cache_in->Name() + "_side";
            NodeArg& side_in = graph.GetOrCreateNodeArg(side_in_name, &side_tp);
            EnsureNodeInputSize(graph, node, static_cast<size_t>(scale_in_idx) + 1);
            node.MutableInputDefs()[scale_in_idx] = &side_in;
            add_graph_input(side_in);

            if (side_out_idx >= 0 && HasOutput(node, out_idx)) {
              const std::string side_out_name = node.OutputDefs()[out_idx]->Name() + "_side";
              NodeArg& side_out = graph.GetOrCreateNodeArg(side_out_name, &side_tp);
              EnsureNodeOutputSize(graph, node, static_cast<size_t>(side_out_idx) + 1);
              node.MutableOutputDefs()[side_out_idx] = &side_out;
              add_graph_output(side_out);
            }
          } else if (fmt.NeedsStaticScale() && scale_in_idx >= 0) {
            // Static PER_TENSOR or PER_CHANNEL initializer.
            std::vector<int64_t> scale_dims;
            std::vector<float> scale_vals;
            const auto* loaded = scales.FindScale(cache_in->Name(), is_key);
            if (fmt.scale.granularity == KvQuantGranularity::kPerTensor) {
              scale_dims = {1};
              if (loaded != nullptr && loaded->size() == 1) {
                scale_vals = *loaded;
              } else if (fmt.element == KvLogicalType::kFloat8E4M3FN) {
                LOGS(logger, WARNING) << "KvCacheLayoutTransformer: no static scale for '" << cache_in->Name()
                                      << "'; defaulting FP8 PER_TENSOR scale to 1.0.";
                scale_vals = {1.0f};
              } else {
                return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                                       "PER_TENSOR scale required for '", cache_in->Name(),
                                       "' via session.kv_cache.scales_file.");
              }
            } else {
              // PER_CHANNEL
              ORT_RETURN_IF(loaded == nullptr,
                            "PER_CHANNEL quantization for '", cache_in->Name(),
                            "' requires scales in session.kv_cache.scales_file.");
              int64_t effective_head_dim = side_head_dim;
              if (!desc->flat_per_channel_scales) {
                ORT_RETURN_IF(geom.kv_heads <= 0,
                              "PER_CHANNEL quantization for '", cache_in->Name(),
                              "' requires a known kv_num_heads.");
                if (effective_head_dim <= 0) {
                  ORT_RETURN_IF(loaded->empty() || (static_cast<int64_t>(loaded->size()) % geom.kv_heads) != 0,
                                "PER_CHANNEL quantization for '", cache_in->Name(),
                                "' requires a known head_size or a scale count divisible by kv_num_heads.");
                  effective_head_dim = static_cast<int64_t>(loaded->size()) / geom.kv_heads;
                }
              }
              const int64_t expected = geom.kv_heads * effective_head_dim;
              ORT_RETURN_IF(expected > 0 && static_cast<int64_t>(loaded->size()) != expected,
                            "PER_CHANNEL scale count mismatch for '", cache_in->Name(),
                            "': expected ", expected, ", got ", loaded->size());
              if (desc->flat_per_channel_scales) {
                scale_dims = {static_cast<int64_t>(loaded->size())};
              } else {
                scale_dims = {geom.kv_heads, 1, effective_head_dim};
              }
              scale_vals = *loaded;
            }
            const std::string init_name = cache_in->Name() + "_scale";
            AddOrUpdateFloatInitializer(graph, init_name, scale_dims, scale_vals);
            ONNX_NAMESPACE::TensorShapeProto sp;
            for (int64_t d : scale_dims) sp.add_dim()->set_dim_value(d);
            const auto tp = MakeTensorTypeProto(kDataTypeFloat, sp);
            NodeArg& init_arg = graph.GetOrCreateNodeArg(init_name, &tp);
            EnsureNodeInputSize(graph, node, static_cast<size_t>(scale_in_idx) + 1);
            node.MutableInputDefs()[scale_in_idx] = &init_arg;
            if (side_out_idx >= 0 && HasOutput(node, side_out_idx)) {
              node.MutableOutputDefs()[side_out_idx] = &graph.GetOrCreateNodeArg("", nullptr);
            }
          } else {
            // Native format uses neither a dynamic side plane nor a static scale initializer.
            // Clear any stale scale input or side output left over from a pre-quantized model.
            if (scale_in_idx >= 0 && HasInput(node, scale_in_idx)) {
              node.MutableInputDefs()[scale_in_idx] = &graph.GetOrCreateNodeArg("", nullptr);
            }
            if (side_out_idx >= 0 && HasOutput(node, side_out_idx)) {
              node.MutableOutputDefs()[side_out_idx] = &graph.GetOrCreateNodeArg("", nullptr);
            }
          }
          modified = true;
          return Status::OK();
        };

        ORT_RETURN_IF_ERROR(rewrite_side(/*is_key=*/true, pair.k, kin, desc->k_out_idx,
                                         desc->k_scale_idx, desc->k_side_out_idx, geom.head_size));
        if (!is_latent && vin != nullptr) {
          ORT_RETURN_IF_ERROR(rewrite_side(/*is_key=*/false, pair.v, vin, desc->v_out_idx,
                                           desc->v_scale_idx, desc->v_side_out_idx, geom.v_head_size));
        }
      }
    }

    // P1 tiered host I/O wiring for streamed PagedAttention / SparsePagedAttention nodes.
    if (wants_stream) {
      matched_streamed.insert(kin->Name());
    }
    if (wants_stream && desc->k_host_idx < 0) {
      LOGS(logger, WARNING) << "KvCacheLayoutTransformer: '" << kin->Name() << "' is listed in "
                            << kOrtSessionOptionsKvCacheStreamedInputs << " but " << node.OpType()
                            << " has no tiered inputs; host placement is detected from the binding instead.";
    }
    if (wants_stream && desc->k_host_idx >= 0 && !wants_format) {
      KvFormatCapsQuery caps_q;
      caps_q.op_type = node.OpType();
      caps_q.registered_eps = registered_eps_;
      caps_q.activation_type = io_type;
      caps_q.head_dim = geom.head_size;
      caps_q.features = build_features_;
      caps_q.tiered = true;
      const KvFormatCapsResult caps =
          caps_checker_ ? caps_checker_(caps_q) : CheckKvFormatCapabilities(caps_q);
      if (!caps.supported) {
        if (config_.strict) {
          return ORT_MAKE_STATUS(ONNXRUNTIME, NOT_IMPLEMENTED,
                                 "KvCacheLayoutTransformer: host-tiered streaming is not supported for node '",
                                 node.Name(), "' (", node.OpType(), "): ", caps.reason);
        }
        LOGS(logger, WARNING) << "KvCacheLayoutTransformer (strict=0): not streaming node '" << node.Name()
                              << "': " << caps.reason;
        continue;
      }
      LOGS(logger, WARNING) << "KvCacheLayoutTransformer: node '" << node.Name() << "' (" << node.OpType()
                            << ") is host-tiered, which is EXPERIMENTAL: " << caps.reason << ".";
    }
    if (wants_stream && desc->k_host_idx >= 0) {
      const bool already_tiered = HasInput(node, desc->k_host_idx);
      if (!already_tiered) {
        // Side planes created earlier in this pass are not yet in graph.GetInputs(); use the pass-local set.
        auto is_dynamic_graph_input = [&](const NodeArg* arg) {
          const ONNX_NAMESPACE::TensorProto* init = nullptr;
          return arg != nullptr && arg->Exists() && known_inputs.count(arg->Name()) > 0 &&
                 !graph.GetInitializedTensor(arg->Name(), init);
        };
        auto make_host_cache_arg = [&](const NodeArg* dev_arg, const std::string& suffix) -> NodeArg& {
          ONNX_NAMESPACE::TensorShapeProto host_shape;
          if (dev_arg->Shape() != nullptr && dev_arg->Shape()->dim_size() >= 1) {
            host_shape = *dev_arg->Shape();
            host_shape.mutable_dim(0)->Clear();
            host_shape.mutable_dim(0)->set_dim_param("num_host_blocks");
          }
          const auto tp = MakeTensorTypeProto(GetElementType(dev_arg), host_shape);
          NodeArg& host_arg = graph.GetOrCreateNodeArg(dev_arg->Name() + suffix, &tp);
          add_graph_input(host_arg);
          return host_arg;
        };

        EnsureNodeInputSize(graph, node, static_cast<size_t>(desc->v_side_host_idx) + 1);
        node.MutableInputDefs()[desc->k_host_idx] = &make_host_cache_arg(kin, "_host");
        if (!is_latent && vin != nullptr && desc->v_host_idx >= 0) {
          node.MutableInputDefs()[desc->v_host_idx] = &make_host_cache_arg(vin, "_host");
        }
        // If side planes are graph inputs (dynamic side planes), wire matching host side planes.
        if (HasInput(node, desc->k_scale_idx) && is_dynamic_graph_input(node.InputDefs()[desc->k_scale_idx])) {
          node.MutableInputDefs()[desc->k_side_host_idx] =
              &make_host_cache_arg(node.InputDefs()[desc->k_scale_idx], "_host");
        }
        if (HasInput(node, desc->v_scale_idx) && is_dynamic_graph_input(node.InputDefs()[desc->v_scale_idx])) {
          node.MutableInputDefs()[desc->v_side_host_idx] =
              &make_host_cache_arg(node.InputDefs()[desc->v_scale_idx], "_host");
        }

        // Replace block_table with shared block_table_tiered.
        if (desc->block_table_idx >= 0 && HasInput(node, desc->block_table_idx)) {
          if (shared_block_table_tiered == nullptr) {
            const NodeArg* orig_bt = node.InputDefs()[desc->block_table_idx];
            ONNX_NAMESPACE::TensorShapeProto bt_shape;
            if (orig_bt->Shape() != nullptr) bt_shape = *orig_bt->Shape();
            const auto tp = MakeTensorTypeProto(ONNX_NAMESPACE::TensorProto_DataType_INT32, bt_shape);
            shared_block_table_tiered = &graph.GetOrCreateNodeArg("block_table_tiered", &tp);
            add_graph_input(*shared_block_table_tiered);
          }
          node.MutableInputDefs()[desc->block_table_idx] = shared_block_table_tiered;
        }

        // Shared host_block_version for SparsePagedAttention.
        if (desc->host_version_idx >= 0) {
          if (shared_host_block_version == nullptr) {
            ONNX_NAMESPACE::TensorShapeProto v_shape;
            v_shape.add_dim()->set_dim_param("num_host_blocks_plus_1");
            const auto tp = MakeTensorTypeProto(ONNX_NAMESPACE::TensorProto_DataType_INT32, v_shape);
            shared_host_block_version = &graph.GetOrCreateNodeArg("host_block_version", &tp);
            add_graph_input(*shared_host_block_version);
          }
          EnsureNodeInputSize(graph, node, static_cast<size_t>(desc->host_version_idx) + 1);
          node.MutableInputDefs()[desc->host_version_idx] = shared_host_block_version;
        }

        modified = true;
      }
    }
  }

  for (const auto& name : config_.streamed_inputs) {
    if (matched_streamed.count(name) == 0) {
      LOGS(logger, WARNING) << "KvCacheLayoutTransformer: '" << name << "' in "
                            << kOrtSessionOptionsKvCacheStreamedInputs
                            << " does not match the key-cache input of any rewritable attention node; ignored.";
    }
  }

  if (modified) {
    graph.SetInputs(new_graph_inputs);
    graph.SetOutputs(new_graph_outputs);
    graph.SetGraphResolveNeeded();
    ORT_RETURN_IF_ERROR(graph.Resolve());
  }

  return Status::OK();
}

}  // namespace onnxruntime
