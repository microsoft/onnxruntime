// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "core/optimizer/kv_cache_layout_transformer.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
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
  bool has_quant_attrs = false;
  bool has_cache_dtype_attrs = false;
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
       /*has_quant_attrs=*/true, /*has_cache_dtype_attrs=*/true},
      {"SparsePagedAttention",
       /*k_idx=*/3, /*v_idx=*/4, /*block_table_idx=*/7,
       /*k_scale_idx=*/19, /*v_scale_idx=*/20,
       /*k_out_idx=*/1, /*v_out_idx=*/2,
       /*k_side_out_idx=*/-1, /*v_side_out_idx=*/-1,  // no SparsePagedAttention format writes side planes
       /*k_host_idx=*/22, /*v_host_idx=*/23,
       /*k_side_host_idx=*/-1, /*v_side_host_idx=*/-1,
       /*has_quant_attrs=*/true, /*has_cache_dtype_attrs=*/true},
      {"DynamicSparseAttention",
       /*k_idx=*/3, /*v_idx=*/4, /*block_table_idx=*/-1,
       /*k_scale_idx=*/18, /*v_scale_idx=*/19,
       /*k_out_idx=*/1, /*v_out_idx=*/2,
       /*k_side_out_idx=*/4, /*v_side_out_idx=*/5,
       /*k_host_idx=*/-1, /*v_host_idx=*/-1,
       /*k_side_host_idx=*/-1, /*v_side_host_idx=*/-1,
       /*has_quant_attrs=*/false, /*has_cache_dtype_attrs=*/true},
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

KvCacheFormatPair RequestedPair(const KvCacheLayoutConfig& config, const std::string& key_cache_name) {
  const auto it = config.layer_overrides.find(key_cache_name);
  return it == config.layer_overrides.end() ? config.global_pair : it->second;
}

size_t CountTargetedNodesInSubgraphs(const Graph& graph, const KvCacheLayoutConfig& config) {
  size_t count = 0;
  for (const auto& node : graph.Nodes()) {
    for (const auto& subgraph : node.GetSubgraphs()) {
      for (const auto& sub_node : subgraph->Nodes()) {
        if (sub_node.Domain() != kMSDomain) continue;
        const auto* desc = FindDescriptor(sub_node.OpType());
        if (desc != nullptr && HasInput(sub_node, desc->k_idx)) {
          const auto& name = sub_node.InputDefs()[desc->k_idx]->Name();
          if (!RequestedPair(config, name).IsAuto() || config.streamed_inputs.count(name) != 0) {
            ++count;
          }
        }
      }
      count += CountTargetedNodesInSubgraphs(*subgraph, config);
    }
  }
  return count;
}

// Returns true if `node` already has a calibrated in-graph FP32 static scale initializer at `scale_in_idx`
// compatible with `fmt` and the target cache element type.
bool HasCompatibleInGraphStaticScale(const Graph& graph, const Node& node, int scale_in_idx,
                                     const KvFormat& fmt, int32_t orig_cache_dtype, int32_t target_cache_dtype,
                                     const DerivedGeometry& geom, int64_t side_head_dim) {
  if (orig_cache_dtype != target_cache_dtype || !HasInput(node, scale_in_idx)) {
    return false;
  }
  const ONNX_NAMESPACE::TensorProto* init = nullptr;
  if (!graph.GetInitializedTensor(node.InputDefs()[scale_in_idx]->Name(), init) || init == nullptr) {
    return false;
  }
  if (init->data_type() != ONNX_NAMESPACE::TensorProto_DataType_FLOAT) {
    return false;
  }
  const bool per_tensor = fmt.scale.granularity == KvQuantGranularity::kPerTensor;
  // DynamicSparseAttention reads per-channel scales as a flat [kv_num_heads * head_size] tensor.
  const bool flat_per_channel = node.OpType() == "DynamicSparseAttention";
  if (!per_tensor && side_head_dim > 0 &&
      (flat_per_channel ? init->dims_size() != 1
                        : (init->dims_size() == 0 || init->dims(init->dims_size() - 1) != side_head_dim))) {
    return false;
  }
  int64_t remaining = per_tensor ? 1 : geom.kv_heads * side_head_dim;
  const bool validate_count = remaining > 0;
  for (int i = 0; i < init->dims_size(); ++i) {
    const auto dim = init->dims(i);
    if (dim <= 0 || (validate_count && remaining % dim != 0)) return false;
    if (validate_count) remaining /= dim;
  }
  return !validate_count || remaining == 1;
}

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

void AddFloatInitializer(Graph& graph, const std::string& name,
                         const std::vector<int64_t>& dims,
                         const std::vector<float>& values) {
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

// Sets an existing or new NodeArg to exactly `tp`: args reused from an earlier rewrite of this graph (same names) can
// carry a stale element type or shape. Returns true when the type or shape changed.
bool SetNodeArgType(NodeArg& arg, const ONNX_NAMESPACE::TypeProto& tp, const logging::Logger& logger, Status& status) {
  if (arg.TypeAsProto() != nullptr && arg.TypeAsProto()->SerializeAsString() == tp.SerializeAsString()) {
    return false;
  }
  if (tp.tensor_type().has_shape()) {
    arg.SetShape(tp.tensor_type().shape());
  } else {
    arg.ClearShape();
  }
  status = arg.UpdateTypeAndShape(tp, /*strict=*/false, /*override_types=*/true, logger);
  return true;
}

// The format a side currently stores: its k/v_cache_format attribute, or else the cache element type (with the
// k/v_cache_dtype and k/v_quant_type attributes) of a pre-quantized model. Auto when it matches the activations.
KvFormat ExistingSideFormat(const Node& node, const KvRewriteDescriptor& desc, const NodeArg* cache_arg,
                            int32_t io_type, bool is_key) {
  KvFormat f;
  const std::string spec = GetStringAttr(node, is_key ? "k_cache_format" : "v_cache_format");
  if (!spec.empty()) {
    std::string err;
    if (!ParseKvFormat(spec, f, err)) f = KvFormat{};
    return f;
  }
  const int32_t cache_type = GetElementType(cache_arg);
  if (cache_type == kDataTypeUndefined || cache_type == io_type) return f;
  switch (cache_type) {
    case kDataTypeFloat16:
      f.element = KvLogicalType::kFloat16;
      return f;
    case kDataTypeBFloat16:
      f.element = KvLogicalType::kBFloat16;
      return f;
    case kDataTypeInt8:
      f.element = KvLogicalType::kInt8;
      f.bits_per_value = 8;
      break;
    case kDataTypeFloat8E4M3FN:
      f.element = KvLogicalType::kFloat8E4M3FN;
      f.bits_per_value = 8;
      break;
    case kDataTypeUint8: {
      const std::string dtype =
          desc.has_cache_dtype_attrs ? GetStringAttr(node, is_key ? "k_cache_dtype" : "v_cache_dtype") : "";
      f.element = kv_cache::detail::ToLowerCopy(dtype) == "float4e2m1" ? KvLogicalType::kFloat4E2M1 : KvLogicalType::kInt4;
      f.bits_per_value = 4;
      break;
    }
    default:
      return f;
  }
  f.encoding = KvEncoding::kScalarLinear;
  f.scale.type = kDataTypeFloat;
  // DynamicSparseAttention has no quant attributes; its quantized caches use static PER_CHANNEL scales.
  const std::string quant = desc.has_quant_attrs
                                ? kv_cache::detail::ToLowerCopy(GetStringAttr(node, is_key ? "k_quant_type" : "v_quant_type"))
                                : "per_channel";
  if (quant == "per_channel") {
    f.scale.granularity = KvQuantGranularity::kPerChannel;
  } else if (quant == "per_token_head") {
    f.scale.granularity = KvQuantGranularity::kPerTokenHead;
  } else {
    f.scale.granularity = KvQuantGranularity::kPerTensor;
  }
  return f;
}

// Checks the node's other inputs and attributes against the kernel path the rewrite selects, so a rewrite never
// produces a node that only fails at execution. `runtime_path` is true when the format runs on the experimental
// KvFormat kernels. Returns an empty string when compatible.
std::string CheckKernelRequirements(const Node& node, const DerivedGeometry& geom, const KvCacheFormatPair& pair,
                                    int32_t io_type, bool tiered, bool runtime_path) {
  const std::string& op = node.OpType();
  if (op == "PagedAttention" && HasInput(node, 17) && !tiered && !runtime_path) {
    // The standard CUDA relative-position kernel stores matching BF16/FP16 caches or per-channel INT8 caches.
    auto rel_side_supported = [](const KvFormat& f) {
      if (f.rotation != KvRotation::kNone) return false;
      if (f.IsNative()) return f.scale.granularity == KvQuantGranularity::kNone;
      return f.element == KvLogicalType::kInt8 && f.scale.granularity == KvQuantGranularity::kPerChannel;
    };
    if (!rel_side_supported(pair.k) || !rel_side_supported(pair.v) ||
        pair.k.StorageDataType(io_type) != pair.v.StorageDataType(io_type)) {
      return "relative-position attention requires matching BF16/FP16 or per-channel INT8 K/V caches";
    }
  }
  if (op == "PagedAttention" && (tiered || runtime_path)) {
    const std::string path = tiered ? "host-tiered caches" : "runtime KV formats";
    if (HasInput(node, 17)) {
      if (tiered) {
        return "relative-position attention (rel_query) is not implemented with host-tiered caches";
      }
      if (io_type != kDataTypeBFloat16 || GetIntAttr(node, "num_heads") != 24 || geom.kv_heads != 8 ||
          geom.head_size != 128) {
        return "relative-position attention with runtime KV formats requires BF16 activations, num_heads=24, "
               "kv_num_heads=8, and head_size=128";
      }
      const auto* softcap = graph_utils::GetNodeAttribute(node, "softcap");
      if (GetIntAttr(node, "do_rotary") != 0 || GetIntAttr(node, "is_causal", 1) == 0 ||
          (softcap != nullptr && softcap->f() != 0.0f) || HasInput(node, 10) || HasInput(node, 12) ||
          HasInput(node, 13)) {
        return "relative-position attention with runtime KV formats does not support rotary, softcap, non-causal "
               "attention, slot_mapping, or external Q/K normalization";
      }
    }
    if (HasInput(node, 23)) {
      return "speculative tree verification (tree_parent_ids) is not implemented with " + path;
    }
    if (pair.k.encoding == KvEncoding::kCptc || pair.v.encoding == KvEncoding::kCptc) {
      if (HasInput(node, 10)) {
        return "SealKV CPTC on PagedAttention does not support slot_mapping (block_table + past_seqlens required)";
      }
      if (HasInput(node, 3)) {
        const NodeArg* kc = node.InputDefs()[3];
        if (kc != nullptr && kc->Shape() != nullptr && kc->Shape()->dim_size() == 4 &&
            kc->Shape()->dim(1).has_dim_value()) {
          const int64_t blk = kc->Shape()->dim(1).dim_value();
          if (blk < 16 || (blk % 16) != 0) {
            return "SealKV CPTC on PagedAttention requires block_size to be a positive multiple of 16";
          }
        }
      }
    }
    if (GetStringAttr(node, "kv_cache_layout", "SEPARATE") == "LATENT") {
      return "kv_cache_layout=LATENT is not implemented with " + path;
    }
    const int64_t v_head_size = GetIntAttr(node, "v_head_size", 0);
    if (v_head_size > 0 && geom.head_size > 0 && v_head_size != geom.head_size) {
      return "v_head_size != head_size is not implemented with " + path;
    }
  }
  if (op == "DynamicSparseAttention") {
    if ((pair.k.encoding == KvEncoding::kCptc || pair.v.encoding == KvEncoding::kCptc) &&
        (!HasOutput(node, 1) || !HasOutput(node, 2))) {
      return "SealKV CPTC on DynamicSparseAttention requires both present-cache outputs for in-place K/V bindings";
    }
    auto is_dynamic = [](const KvFormat& f) {
      return f.scale.granularity == KvQuantGranularity::kPerTokenHead ||
             f.scale.granularity == KvQuantGranularity::kPerGroup;
    };
    if ((is_dynamic(pair.k) || is_dynamic(pair.v)) &&
        (GetStringAttr(node, "attention_mode", "selected_only") != "selected_only" ||
         GetStringAttr(node, "selected_kv_source", "main") != "main")) {
      return "dynamic KV formats (k8v4, nvfp4_g16, k4v4_cptc, k4v2_cptc, k2v2_cptc) support only "
             "attention_mode='selected_only' with selected_kv_source='main'";
    }
  }
  return {};
}

}  // namespace

Status ParseKvCacheLayoutConfig(const ConfigOptions& config_options, KvCacheLayoutConfig& out) {
  out = KvCacheLayoutConfig{};
  std::string err;

  std::string preset;
  if (config_options.TryGetConfigEntry(kOrtSessionOptionsKvCachePreset, preset) && !preset.empty()) {
    ORT_RETURN_IF_NOT(ParseKvFormatPair(preset, out.global_pair, err),
                      "Invalid '", kOrtSessionOptionsKvCachePreset, "': '", preset, "': ", err);
    out.has_any_setting = true;
  }
  const bool inherited_cptc_window = out.global_pair.window && preset.find('|') == std::string::npos &&
                                     out.global_pair.k.encoding == KvEncoding::kCptc &&
                                     out.global_pair.v.encoding == KvEncoding::kCptc;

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

  if (inherited_cptc_window && has_k && has_v &&
      out.global_pair.k.encoding != KvEncoding::kCptc && out.global_pair.v.encoding != KvEncoding::kCptc) {
    out.global_pair.window.reset();
  }

  std::string window_str;
  if (config_options.TryGetConfigEntry(kOrtSessionOptionsKvCacheWindow, window_str) && !window_str.empty()) {
    KvRecentWindow w;
    ORT_RETURN_IF_NOT(ParseKvWindow(window_str, w, err),
                      "Invalid '", kOrtSessionOptionsKvCacheWindow, "': ", err);
    out.global_pair.window = std::move(w);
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

  const size_t sub_count = CountTargetedNodesInSubgraphs(graph, config_);
  if (sub_count > 0) {
    if (config_.strict) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL,
                             "session.kv_cache.* options cannot rewrite ", sub_count,
                             " attention node(s) inside a subgraph; KV cache boundaries must reside in the main graph.");
    }
    LOGS(logger, WARNING) << "KvCacheLayoutTransformer (strict=0): leaving " << sub_count
                          << " attention node(s) inside subgraphs unchanged.";
  }

  const auto& original_graph_inputs = graph.GetInputsIncludingInitializers();
  std::vector<const NodeArg*> new_graph_inputs(original_graph_inputs.begin(), original_graph_inputs.end());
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

  // Tiered block tables are created per original block table, so layers that read different tables keep doing so.
  std::unordered_map<std::string, NodeArg*> tiered_block_tables;
  std::unordered_set<std::string> matched_streamed;
  // Args this pass disconnected from a node; removed from the graph inputs/outputs/initializers if nothing else uses
  // them afterwards.
  std::unordered_set<std::string> detached;
  auto detach_input = [&](Node& node, int idx) {
    if (!HasInput(node, idx)) return;
    detached.insert(node.InputDefs()[idx]->Name());
    node.MutableInputDefs()[idx] = &graph.GetOrCreateNodeArg("", nullptr);
    modified = true;
  };
  auto detach_output = [&](Node& node, int idx) {
    if (!HasOutput(node, idx)) return;
    detached.insert(node.OutputDefs()[idx]->Name());
    node.MutableOutputDefs()[idx] = &graph.GetOrCreateNodeArg("", nullptr);
    modified = true;
  };
  Status arg_status = Status::OK();
  auto ensure_arg = [&](const std::string& name, const ONNX_NAMESPACE::TypeProto& tp, bool* changed) -> NodeArg& {
    NodeArg& arg = graph.GetOrCreateNodeArg(name, &tp);
    Status st = Status::OK();
    if (SetNodeArgType(arg, tp, logger, st) && changed != nullptr) *changed = true;
    if (!st.IsOK() && arg_status.IsOK()) arg_status = st;
    return arg;
  };
  auto set_input = [&](Node& node, int idx, NodeArg& arg) {
    EnsureNodeInputSize(graph, node, static_cast<size_t>(idx) + 1);
    NodeArg*& slot = node.MutableInputDefs()[idx];
    if (slot != &arg) {
      if (slot != nullptr && slot->Exists()) detached.insert(slot->Name());
      slot = &arg;
      modified = true;
    }
  };
  auto set_output = [&](Node& node, int idx, NodeArg& arg) {
    EnsureNodeOutputSize(graph, node, static_cast<size_t>(idx) + 1);
    NodeArg*& slot = node.MutableOutputDefs()[idx];
    if (slot != &arg) {
      if (slot != nullptr && slot->Exists()) detached.insert(slot->Name());
      slot = &arg;
      modified = true;
    }
  };
  // Derived inputs/outputs (side planes "<cache>_side", host tiers "<cache>_host") are keyed by the value they derive
  // from, so consumers of a shared cache share one derived value.
  std::unordered_map<std::string, NodeArg*> side_args;
  auto name_in_use = [&](const std::string& name) {
    const ONNX_NAMESPACE::TensorProto* init = nullptr;
    if (known_inputs.count(name) > 0 || known_outputs.count(name) > 0 || graph.GetInitializedTensor(name, init)) {
      return true;
    }
    auto uses = [&name](const auto& defs) {
      for (const NodeArg* d : defs) {
        if (d != nullptr && d->Exists() && d->Name() == name) return true;
      }
      return false;
    };
    for (const auto& n : graph.Nodes()) {
      if (uses(n.InputDefs()) || uses(n.OutputDefs()) || uses(n.ImplicitInputDefs())) return true;
    }
    return false;
  };
  auto derived_arg = [&](const Node& node, int idx, bool is_output, const std::string& key, std::string name,
                         const ONNX_NAMESPACE::TypeProto& tp, bool* changed) -> NodeArg& {
    if (auto it = side_args.find(key); it != side_args.end()) {
      return ensure_arg(it->second->Name(), tp, changed);
    }
    const auto& defs = is_output ? node.OutputDefs() : node.InputDefs();
    const NodeArg* wired = idx >= 0 && static_cast<size_t>(idx) < defs.size() ? defs[idx] : nullptr;
    const bool reusable = wired != nullptr && wired->Exists() && wired->Name() == name &&
                          (is_output || (IsNonInitializerGraphInput(graph, wired) && wired->TypeAsProto() != nullptr &&
                                         wired->TypeAsProto()->SerializeAsString() == tp.SerializeAsString()));
    if (!reusable && name_in_use(name)) {
      name = graph.GenerateNodeArgName(name);
    }
    NodeArg& arg = ensure_arg(name, tp, changed);
    side_args.emplace(key, &arg);
    return arg;
  };
  auto side_arg = [&](const Node& node, int idx, bool is_output, const std::string& cache_name,
                      const ONNX_NAMESPACE::TypeProto& tp) -> NodeArg& {
    return derived_arg(node, idx, is_output, (is_output ? "out:" : "in:") + cache_name, cache_name + "_side", tp,
                       nullptr);
  };

  // A cache input shared by several rewritable nodes is retyped for every consumer, so all of them must request the
  // same format for it; otherwise a later rewrite would leave an earlier node's attributes and outputs inconsistent.
  std::unordered_set<const NodeArg*> conflicting_caches;
  {
    struct CacheRequest {
      KvFormat format;
      std::string node_name;
    };
    std::unordered_map<const NodeArg*, CacheRequest> requests;
    for (const auto& node : graph.Nodes()) {
      if (node.Domain() != kMSDomain) continue;
      const KvRewriteDescriptor* desc = FindDescriptor(node.OpType());
      if (desc == nullptr || !HasInput(node, desc->k_idx)) continue;
      const NodeArg* kin = node.InputDefs()[desc->k_idx];
      const auto pair = RequestedPair(config_, kin->Name());
      const bool is_latent = GetStringAttr(node, "kv_cache_layout", "SEPARATE") == "LATENT";
      std::vector<std::pair<const NodeArg*, KvFormat>> sides = {{kin, pair.k}};
      if (!is_latent && HasInput(node, desc->v_idx)) sides.emplace_back(node.InputDefs()[desc->v_idx], pair.v);
      for (const auto& [arg, fmt] : sides) {
        auto [it, inserted] = requests.emplace(arg, CacheRequest{fmt, node.Name()});
        if (inserted || it->second.format == fmt) continue;
        if (config_.strict) {
          return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT, "KvCacheLayoutTransformer: cache input '",
                                 arg->Name(), "' is shared by nodes '", it->second.node_name, "' and '", node.Name(),
                                 "', which request different formats (", KvFormatToString(it->second.format),
                                 " vs ", KvFormatToString(fmt), ").");
        }
        conflicting_caches.insert(arg);
      }
    }
  }

  struct HostCacheRequest {
    KvFormat format;
    KvRowLayout layout;
    int64_t kv_heads;
    bool side_plane;
  };
  std::unordered_map<const NodeArg*, std::vector<HostCacheRequest>> host_requests;
  std::unordered_map<const NodeArg*, size_t> originally_consumed;
  std::unordered_set<const NodeArg*> non_cache_uses;
  const auto same_encoding = [](const KvFormat& a, const KvFormat& b) {
    return a == b || (a.IsNative() && b.IsNative() && a.rotation == KvRotation::kNone &&
                      b.rotation == KvRotation::kNone && a.scale == b.scale);
  };
  for (const auto& node : graph.Nodes()) {
    const auto* desc = node.Domain() == kMSDomain ? FindDescriptor(node.OpType()) : nullptr;
    const auto& inputs = node.InputDefs();
    for (size_t i = 0; i < inputs.size(); ++i) {
      if (inputs[i] == nullptr || !inputs[i]->Exists()) continue;
      ++originally_consumed[inputs[i]];
      if (desc == nullptr || (static_cast<int>(i) != desc->k_idx && static_cast<int>(i) != desc->v_idx)) {
        non_cache_uses.insert(inputs[i]);
      }
    }
    for (const auto* input : node.ImplicitInputDefs()) {
      ++originally_consumed[input];
      non_cache_uses.insert(input);
    }
    if (desc == nullptr || !HasInput(node, desc->k_idx) || !HasInput(node, desc->k_host_idx)) continue;
    const auto pair = RequestedPair(config_, inputs[desc->k_idx]->Name());
    const auto geom = DeriveNodeGeometry(node);
    const int32_t io_type = HasInput(node, 0) ? GetElementType(inputs[0]) : GetElementType(inputs[desc->k_idx]);
    const auto collect_host = [&](bool is_key, int cache_idx, int host_idx, int side_host_idx,
                                  const KvFormat& requested, int64_t head_dim) {
      if (!HasInput(node, cache_idx)) return;
      const auto fmt = requested.IsAuto() ? ExistingSideFormat(node, *desc, inputs[cache_idx], io_type, is_key)
                                          : requested;
      const auto layout = fmt.Layout(head_dim, io_type);
      if (HasInput(node, host_idx)) host_requests[inputs[host_idx]].push_back({fmt, layout, geom.kv_heads, false});
      if (HasInput(node, side_host_idx)) {
        host_requests[inputs[side_host_idx]].push_back({fmt, layout, geom.kv_heads, true});
      }
    };
    collect_host(true, desc->k_idx, desc->k_host_idx, desc->k_side_host_idx, pair.k, geom.head_size);
    if (GetStringAttr(node, "kv_cache_layout", "SEPARATE") != "LATENT") {
      collect_host(false, desc->v_idx, desc->v_host_idx, desc->v_side_host_idx, pair.v, geom.v_head_size);
    }
  }

  // Each attention node is first planned without changing the graph (dry_run), so a cache shared by several nodes is
  // only retyped when every consumer that needs a change can take it; the approved nodes are then rewritten.
  enum class NodeOutcome { kUnchanged,
                           kSkipped,
                           kRewrite };
  struct NodePlan {
    Node* node;
    bool rewrite_k = false;
    bool rewrite_v = false;
    bool preserve_k_scale = false;
    bool preserve_v_scale = false;

    bool RetypesCache() const { return rewrite_k || rewrite_v; }
  };
  auto process_node = [&](NodePlan& plan, bool dry_run, NodeOutcome& outcome) -> Status {
    Node& node = *plan.node;
    outcome = NodeOutcome::kUnchanged;
    auto skip = [&outcome]() {
      outcome = NodeOutcome::kSkipped;
      return Status::OK();
    };
    if (node.Domain() != kMSDomain) return Status::OK();
    const KvRewriteDescriptor* desc = FindDescriptor(node.OpType());
    if (desc == nullptr) return Status::OK();

    if (!HasInput(node, desc->k_idx)) return Status::OK();
    NodeArg* kin = node.MutableInputDefs()[desc->k_idx];
    NodeArg* vin = HasInput(node, desc->v_idx) ? node.MutableInputDefs()[desc->v_idx] : nullptr;

    if (conflicting_caches.count(kin) > 0 || (vin != nullptr && conflicting_caches.count(vin) > 0)) {
      LOGS(logger, WARNING) << "KvCacheLayoutTransformer (strict=0): leaving node '" << node.Name()
                            << "' unchanged because a cache input it shares requests conflicting formats.";
      return skip();
    }

    if (!IsNonInitializerGraphInput(graph, kin)) {
      LOGS(logger, WARNING) << "KvCacheLayoutTransformer: skipping node '" << node.Name()
                            << "' because key cache input '" << kin->Name() << "' is not a graph input.";
      return skip();
    }

    const bool is_latent = GetStringAttr(node, "kv_cache_layout", "SEPARATE") == "LATENT";
    if (!is_latent && vin != nullptr && !IsNonInitializerGraphInput(graph, vin)) {
      LOGS(logger, WARNING) << "KvCacheLayoutTransformer: skipping node '" << node.Name()
                            << "' because value cache input '" << vin->Name() << "' is not a graph input.";
      return skip();
    }

    // Resolve format pair for this layer.
    const auto pair = RequestedPair(config_, kin->Name());

    const int32_t io_type = HasInput(node, 0) ? GetElementType(node.InputDefs()[0]) : GetElementType(kin);
    const DerivedGeometry geom = DeriveNodeGeometry(node);
    const bool wants_format = !pair.IsAuto();
    const bool wants_stream = config_.streamed_inputs.count(kin->Name()) > 0;
    if (!wants_format && !wants_stream) {
      return Status::OK();
    }
    if (wants_stream) {
      matched_streamed.insert(kin->Name());
      if (desc->k_host_idx < 0 && dry_run) {
        LOGS(logger, WARNING) << "KvCacheLayoutTransformer: '" << kin->Name() << "' is listed in "
                              << kOrtSessionOptionsKvCacheStreamedInputs << " but " << node.OpType()
                              << " has no tiered inputs; host placement is detected from the binding instead.";
      }
    }
    const bool already_tiered = desc->k_host_idx >= 0 && HasInput(node, desc->k_host_idx);
    const bool tier_requested = wants_stream && desc->k_host_idx >= 0;
    const bool tiered = tier_requested || already_tiered;

    if (dry_run && wants_format) {
      const NodeArg* k_scale_cur = HasInput(node, desc->k_scale_idx) ? node.InputDefs()[desc->k_scale_idx] : nullptr;
      const NodeArg* v_scale_cur = HasInput(node, desc->v_scale_idx) ? node.InputDefs()[desc->v_scale_idx] : nullptr;
      const bool k_already = pair.k.IsAuto() ||
                             SideMatchesConverted(node, kin, k_scale_cur, pair.k, io_type, geom.head_size, true);
      const bool v_already = is_latent || vin == nullptr || pair.v.IsAuto() ||
                             SideMatchesConverted(node, vin, v_scale_cur, pair.v, io_type, geom.v_head_size, false);
      plan.rewrite_k = !k_already;
      plan.rewrite_v = !v_already;
    }
    const bool format_rewrite = plan.RetypesCache();
    const bool needs_window_check = wants_format && pair.window.has_value();
    if (!format_rewrite && !needs_window_check && !(tier_requested && !already_tiered)) {
      return Status::OK();
    }

    // Validate everything (EP capabilities and the node's other inputs) before changing anything on the node.
    if (dry_run) {
      KvFormatCapsQuery caps_q;
      caps_q.op_type = node.OpType();
      caps_q.registered_eps = registered_eps_;
      caps_q.activation_type = io_type;
      caps_q.head_dim = geom.head_size;
      caps_q.pair = wants_format ? pair : KvCacheFormatPair{};
      // An auto side keeps its cache unchanged (and a streaming-only request changes neither side), so check the
      // format the side actually stores, including legacy quantized caches without *_cache_format attributes.
      if (caps_q.pair.k.IsAuto()) caps_q.pair.k = ExistingSideFormat(node, *desc, kin, io_type, /*is_key=*/true);
      if (caps_q.pair.v.IsAuto() && !is_latent && vin != nullptr) {
        caps_q.pair.v = ExistingSideFormat(node, *desc, vin, io_type, /*is_key=*/false);
      }
      caps_q.features = build_features_;
      caps_q.plugin_features = plugin_features_;
      caps_q.tiered = tiered;
      const KvFormatCapsResult caps = CheckKvFormatCapabilities(caps_q);
      std::string reason = caps.supported ? std::string() : caps.reason;
      if (reason.empty()) {
        reason = CheckKernelRequirements(node, geom, caps_q.pair, io_type, tiered,
                                         caps.quality == KvFormatQuality::kExperimental);
      }
      if (reason.empty() && tiered && desc->k_side_host_idx < 0 &&
          (caps_q.pair.k.NeedsSidePlane() || caps_q.pair.v.NeedsSidePlane())) {
        reason = "host-tier side planes are not supported by this operator";
      }
      if (!reason.empty()) {
        if (config_.strict) {
          return ORT_MAKE_STATUS(ONNXRUNTIME, NOT_IMPLEMENTED,
                                 "KvCacheLayoutTransformer: unsupported KV cache configuration for node '",
                                 node.Name(), "' (", node.OpType(), "): ", reason, ". ", caps.supported_summary);
        }
        LOGS(logger, WARNING) << "KvCacheLayoutTransformer (strict=0): leaving node '" << node.Name()
                              << "' unchanged: " << reason;
        return skip();
      }
    }
    if (!format_rewrite && !(tier_requested && !already_tiered)) {
      return Status::OK();
    }

    if (dry_run && format_rewrite) {
      // Pre-validate static scale requirements on both sides before mutating any graph types or attributes.
      auto validate_side = [&](bool is_key, const KvFormat& fmt, const NodeArg* cache_in, int out_idx,
                               int scale_in_idx, int side_out_idx, int64_t side_head_dim,
                               bool& preserve_existing) -> Status {
        preserve_existing = false;
        const auto layout = fmt.Layout(side_head_dim, io_type);
        const auto existing = ExistingSideFormat(node, *desc, cache_in, io_type, is_key);
        const bool changes_encoding = !same_encoding(existing, fmt);
        const auto retypes = [&](const NodeArg& arg) {
          const auto* shape = arg.Shape();
          return GetElementType(&arg) != layout.data_type ||
                 (layout.data_extent > 0 && shape != nullptr && shape->dim_size() > 0 &&
                  (!shape->dim(shape->dim_size() - 1).has_dim_value() ||
                   shape->dim(shape->dim_size() - 1).dim_value() != layout.data_extent));
        };
        ORT_RETURN_IF(((changes_encoding || retypes(*cache_in)) && non_cache_uses.count(cache_in) != 0) ||
                          (HasOutput(node, out_idx) && originally_consumed.count(node.OutputDefs()[out_idx]) != 0 &&
                           (changes_encoding || retypes(*node.OutputDefs()[out_idx]))),
                      "KvCacheLayoutTransformer: cannot retype cache '", cache_in->Name(),
                      "' used by another graph operation.");
        ORT_RETURN_IF(HasOutput(node, side_out_idx) && originally_consumed.count(node.OutputDefs()[side_out_idx]) != 0,
                      "KvCacheLayoutTransformer: cannot replace live side-plane output '",
                      node.OutputDefs()[side_out_idx]->Name(), "'.");
        if (already_tiered && (changes_encoding || retypes(*cache_in))) {
          const auto validate_host = [&](int idx, bool side_plane) -> Status {
            if (!HasInput(node, idx)) return Status::OK();
            const auto* arg = node.InputDefs()[idx];
            ORT_RETURN_IF_NOT(IsNonInitializerGraphInput(graph, arg),
                              "KvCacheLayoutTransformer: cannot retype internal host cache '", arg->Name(), "'.");
            const auto& requests = host_requests.at(arg);
            ORT_RETURN_IF(originally_consumed.at(arg) != requests.size() ||
                              std::any_of(requests.begin(), requests.end(), [&](const HostCacheRequest& request) {
                                return request.side_plane != side_plane || request.kv_heads != geom.kv_heads ||
                                       !same_encoding(request.format, fmt) || request.layout != layout;
                              }),
                          "KvCacheLayoutTransformer: cannot rewrite host cache input '", arg->Name(), "' shared by incompatible consumers.");
            return Status::OK();
          };
          ORT_RETURN_IF_ERROR(validate_host(is_key ? desc->k_host_idx : desc->v_host_idx, false));
          if (layout.HasSidePlane()) {
            ORT_RETURN_IF_ERROR(validate_host(is_key ? desc->k_side_host_idx : desc->v_side_host_idx, true));
          }
        }
        if (!fmt.NeedsStaticScale() || scale_in_idx < 0) {
          return Status::OK();
        }
        const int32_t orig_cache_dtype = GetElementType(cache_in);
        if (existing.scale.granularity == fmt.scale.granularity &&
            HasCompatibleInGraphStaticScale(graph, node, scale_in_idx, fmt, orig_cache_dtype, layout.data_type,
                                            geom, side_head_dim)) {
          preserve_existing = true;
          return Status::OK();
        }
        // A runtime scale cannot be recalibrated for a new cache type or granularity.
        if (orig_cache_dtype == layout.data_type && HasInput(node, scale_in_idx)) {
          const NodeArg* scale_arg = node.InputDefs()[scale_in_idx];
          const ONNX_NAMESPACE::TensorProto* init = nullptr;
          if (GetElementType(scale_arg) == kDataTypeFloat && !graph.GetInitializedTensor(scale_arg->Name(), init)) {
            ORT_RETURN_IF(existing.scale.granularity != fmt.scale.granularity,
                          "KvCacheLayoutTransformer: runtime scale '", scale_arg->Name(),
                          "' cannot be reused with a different granularity.");
            const auto* shape = scale_arg->Shape();
            if (shape != nullptr) {
              const bool per_channel = fmt.scale.granularity == KvQuantGranularity::kPerChannel;
              if (per_channel && side_head_dim > 0) {
                const bool flat_per_channel = node.OpType() == "DynamicSparseAttention";
                ORT_RETURN_IF(flat_per_channel
                                  ? shape->dim_size() != 1
                                  : (shape->dim_size() == 0 ||
                                     (shape->dim(shape->dim_size() - 1).has_dim_value() &&
                                      shape->dim(shape->dim_size() - 1).dim_value() != side_head_dim)),
                              "KvCacheLayoutTransformer: incompatible runtime scale shape for '", scale_arg->Name(), "'.");
              }
              const int64_t expected = fmt.scale.granularity == KvQuantGranularity::kPerTensor
                                           ? 1
                                           : geom.kv_heads * side_head_dim;
              if (expected > 0) {
                int64_t remaining = expected;
                bool fully_known = true;
                for (const auto& dim : shape->dim()) {
                  if (!dim.has_dim_value()) {
                    fully_known = false;
                    continue;
                  }
                  const auto size = dim.dim_value();
                  ORT_RETURN_IF(size <= 0 || remaining % size != 0,
                                "KvCacheLayoutTransformer: incompatible runtime scale shape for '", scale_arg->Name(), "'.");
                  remaining /= size;
                }
                ORT_RETURN_IF(fully_known && remaining != 1,
                              "KvCacheLayoutTransformer: incompatible runtime scale shape for '", scale_arg->Name(), "'.");
              }
            }
            preserve_existing = true;
            return Status::OK();
          }
        }
        if (fmt.scale.granularity == KvQuantGranularity::kPerTensor &&
            fmt.element == KvLogicalType::kFloat8E4M3FN) {
          return Status::OK();
        }
        return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                               "KvCacheLayoutTransformer: cannot transform '", cache_in->Name(), "' to static ",
                               GranularityToOpQuantAttr(fmt.scale.granularity), " (", KvFormatToString(fmt),
                               ") without calibrated in-graph FP32 scales matching the target cache data type.");
      };

      Status scale_status = Status::OK();
      if (plan.rewrite_k) {
        scale_status = validate_side(true, pair.k, kin, desc->k_out_idx, desc->k_scale_idx, desc->k_side_out_idx,
                                     geom.head_size, plan.preserve_k_scale);
      }
      if (scale_status.IsOK() && plan.rewrite_v) {
        scale_status = validate_side(false, pair.v, vin, desc->v_out_idx, desc->v_scale_idx, desc->v_side_out_idx,
                                     geom.v_head_size, plan.preserve_v_scale);
      }
      if (!scale_status.IsOK()) {
        if (config_.strict) {
          return scale_status;
        }
        LOGS(logger, WARNING) << "KvCacheLayoutTransformer (strict=0): leaving node '" << node.Name()
                              << "' unchanged: " << scale_status.ErrorMessage();
        return skip();
      }
    }
    outcome = NodeOutcome::kRewrite;
    if (dry_run) return Status::OK();

    if (format_rewrite) {
      auto rewrite_side = [&](bool is_key, const KvFormat& fmt, NodeArg* cache_in, int out_idx,
                              int scale_in_idx, int side_out_idx, int64_t side_head_dim,
                              bool preserve_existing_scale) -> Status {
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
          } else {
            node.ClearAttribute(is_key ? "k_cache_dtype" : "v_cache_dtype");
          }
        }
        if (desc->has_quant_attrs) {
          node.AddAttribute(is_key ? "k_quant_type" : "v_quant_type",
                            std::string(GranularityToOpQuantAttr(fmt.scale.granularity)));
          if (fmt.scale.granularity == KvQuantGranularity::kPerGroup) {
            node.AddAttribute(is_key ? "k_quant_group_size" : "v_quant_group_size",
                              static_cast<int64_t>(fmt.scale.group_size));
          } else {
            node.ClearAttribute(is_key ? "k_quant_group_size" : "v_quant_group_size");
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
          NodeArg& side_in = side_arg(node, scale_in_idx, /*is_output=*/false, cache_in->Name(), side_tp);
          set_input(node, scale_in_idx, side_in);
          add_graph_input(side_in);

          if (side_out_idx >= 0 && HasOutput(node, out_idx)) {
            NodeArg& side_out =
                side_arg(node, side_out_idx, /*is_output=*/true, node.OutputDefs()[out_idx]->Name(), side_tp);
            set_output(node, side_out_idx, side_out);
            add_graph_output(side_out);
          }
        } else if (fmt.NeedsStaticScale() && scale_in_idx >= 0) {
          if (!preserve_existing_scale) {
            // Default FP8 PER_TENSOR scale to 1.0 when no calibrated in-graph scale is present.
            LOGS(logger, WARNING) << "KvCacheLayoutTransformer: no static scale for '" << cache_in->Name()
                                  << "'; defaulting FP8 PER_TENSOR scale to 1.0.";
            const std::string init_name = graph.GenerateNodeArgName(cache_in->Name() + "_scale");
            const std::vector<int64_t> scale_dims = {1};
            const std::vector<float> scale_vals = {1.0f};
            AddFloatInitializer(graph, init_name, scale_dims, scale_vals);
            ONNX_NAMESPACE::TensorShapeProto sp;
            sp.add_dim()->set_dim_value(1);
            const auto tp = MakeTensorTypeProto(kDataTypeFloat, sp);
            set_input(node, scale_in_idx, ensure_arg(init_name, tp, nullptr));
          }
          detach_output(node, side_out_idx);
        } else {
          // Native format uses neither a dynamic side plane nor a static scale initializer.
          // Clear any stale scale input or side output left over from a pre-quantized model or an earlier rewrite.
          detach_input(node, scale_in_idx);
          detach_output(node, side_out_idx);
        }
        modified = true;
        return Status::OK();
      };

      if (plan.rewrite_k) {
        ORT_RETURN_IF_ERROR(rewrite_side(/*is_key=*/true, pair.k, kin, desc->k_out_idx,
                                         desc->k_scale_idx, desc->k_side_out_idx, geom.head_size, plan.preserve_k_scale));
      }
      if (plan.rewrite_v) {
        ORT_RETURN_IF_ERROR(rewrite_side(/*is_key=*/false, pair.v, vin, desc->v_out_idx,
                                         desc->v_scale_idx, desc->v_side_out_idx, geom.v_head_size, plan.preserve_v_scale));
      }
      ORT_RETURN_IF_ERROR(arg_status);
    }

    if (!tiered) return Status::OK();

    // Host-tier inputs mirror the (possibly just rewritten) device tensors except for the block count. They are
    // re-synchronized on every rewrite so an earlier rewrite of this graph cannot leave stale host types behind.
    bool host_changed = false;
    auto wire_host = [&](int host_idx, const NodeArg* dev_arg) {
      if (HasInput(node, host_idx) && !IsNonInitializerGraphInput(graph, node.InputDefs()[host_idx])) {
        return;  // Any change to an internal host cache would already have been rejected during planning.
      }
      ONNX_NAMESPACE::TensorShapeProto host_shape;
      if (dev_arg->Shape() != nullptr && dev_arg->Shape()->dim_size() >= 1) {
        host_shape = *dev_arg->Shape();
        host_shape.mutable_dim(0)->Clear();
        host_shape.mutable_dim(0)->set_dim_param("num_host_blocks");
      }
      const auto tp = MakeTensorTypeProto(GetElementType(dev_arg), host_shape);
      // Different nodes can use distinct host pools with the same device cache.
      NodeArg& host_arg = HasInput(node, host_idx)
                              ? ensure_arg(node.InputDefs()[host_idx]->Name(), tp, &host_changed)
                              : derived_arg(node, host_idx, /*is_output=*/false, "host:" + dev_arg->Name(),
                                            dev_arg->Name() + "_host", tp, &host_changed);
      add_graph_input(host_arg);
      set_input(node, host_idx, host_arg);
    };
    EnsureNodeInputSize(graph, node, static_cast<size_t>(std::max(desc->v_host_idx, desc->v_side_host_idx)) + 1);
    wire_host(desc->k_host_idx, kin);
    if (!is_latent && vin != nullptr && desc->v_host_idx >= 0) {
      wire_host(desc->v_host_idx, vin);
    }
    // Only dynamic side planes need a corresponding host binding, including planes with internal producers.
    auto has_dynamic_side_plane = [&](int scale_idx, const NodeArg* cache_arg, bool is_key) {
      const auto& requested = is_key ? pair.k : pair.v;
      return HasInput(node, scale_idx) && (requested.IsAuto()
                                               ? ExistingSideFormat(node, *desc, cache_arg, io_type, is_key)
                                               : requested)
                                              .NeedsSidePlane();
    };
    for (const bool is_key : {true, false}) {
      const int scale_idx = is_key ? desc->k_scale_idx : desc->v_scale_idx;
      const int side_host_idx = is_key ? desc->k_side_host_idx : desc->v_side_host_idx;
      if (has_dynamic_side_plane(scale_idx, is_key ? kin : vin, is_key)) {
        ORT_RETURN_IF(side_host_idx < 0, "KvCacheLayoutTransformer: ", node.OpType(),
                      " has no host-tier input for dynamic side planes.");
        wire_host(side_host_idx, node.InputDefs()[scale_idx]);
      } else {
        detach_input(node, side_host_idx);
      }
    }
    ORT_RETURN_IF_ERROR(arg_status);
    if (host_changed) modified = true;

    if (!already_tiered) {
      // Replace block_table with a tiered block table. Nodes that shared one block table share its tiered
      // replacement; nodes with distinct block tables get distinct tiered inputs.
      if (desc->block_table_idx >= 0 && HasInput(node, desc->block_table_idx)) {
        const NodeArg* orig_bt = node.InputDefs()[desc->block_table_idx];
        NodeArg*& tiered_bt = tiered_block_tables[orig_bt->Name()];
        if (tiered_bt == nullptr) {
          ONNX_NAMESPACE::TensorShapeProto bt_shape;
          if (orig_bt->Shape() != nullptr) bt_shape = *orig_bt->Shape();
          const auto tp = MakeTensorTypeProto(ONNX_NAMESPACE::TensorProto_DataType_INT32, bt_shape);
          std::string tiered_name = orig_bt->Name() + "_tiered";
          if (name_in_use(tiered_name)) tiered_name = graph.GenerateNodeArgName(tiered_name);
          tiered_bt = &graph.GetOrCreateNodeArg(tiered_name, &tp);
          add_graph_input(*tiered_bt);
        }
        node.MutableInputDefs()[desc->block_table_idx] = tiered_bt;
        if (std::find(new_graph_outputs.begin(), new_graph_outputs.end(), orig_bt) == new_graph_outputs.end()) {
          detached.insert(orig_bt->Name());
        }
      }
      modified = true;
    }
    return Status::OK();
  };

  std::vector<NodePlan> planned;
  std::unordered_set<const NodeArg*> blocked_caches;  // caches of nodes left unchanged although they requested a change
  auto node_caches = [&](const Node& node) {
    std::vector<const NodeArg*> caches;
    const KvRewriteDescriptor* desc = FindDescriptor(node.OpType());
    if (desc == nullptr) return caches;
    if (HasInput(node, desc->k_idx)) caches.push_back(node.InputDefs()[desc->k_idx]);
    if (GetStringAttr(node, "kv_cache_layout", "SEPARATE") != "LATENT" && HasInput(node, desc->v_idx)) {
      caches.push_back(node.InputDefs()[desc->v_idx]);
    }
    for (int idx : {desc->k_host_idx, desc->v_host_idx, desc->k_side_host_idx, desc->v_side_host_idx}) {
      if (HasInput(node, idx)) caches.push_back(node.InputDefs()[idx]);
    }
    return caches;
  };
  for (auto& node : graph.Nodes()) {
    NodeOutcome outcome = NodeOutcome::kUnchanged;
    NodePlan plan{&node};
    ORT_RETURN_IF_ERROR(process_node(plan, /*dry_run=*/true, outcome));
    if (outcome == NodeOutcome::kRewrite) {
      planned.push_back(plan);
    } else if (outcome == NodeOutcome::kSkipped) {
      for (const NodeArg* c : node_caches(node)) blocked_caches.insert(c);
    }
  }
  // Retyping a cache input changes it for every consumer, so a format rewrite is dropped when another consumer of
  // one of its caches is left unchanged; that in turn blocks the dropped node's other caches.
  for (bool changed = true; changed;) {
    changed = false;
    for (auto it = planned.begin(); it != planned.end();) {
      const auto caches = node_caches(*it->node);
      const bool blocked = it->RetypesCache() && std::any_of(caches.begin(), caches.end(), [&](const NodeArg* c) {
                             return blocked_caches.count(c) > 0;
                           });
      if (!blocked) {
        ++it;
        continue;
      }
      if (config_.strict) {
        return ORT_MAKE_STATUS(ONNXRUNTIME, NOT_IMPLEMENTED, "KvCacheLayoutTransformer: node '", it->node->Name(),
                               "' shares a KV cache input with a node that cannot be rewritten.");
      }
      LOGS(logger, WARNING) << "KvCacheLayoutTransformer (strict=0): leaving node '" << it->node->Name()
                            << "' unchanged because it shares a KV cache input with a node left unchanged.";
      blocked_caches.insert(caches.begin(), caches.end());
      it = planned.erase(it);
      changed = true;
    }
  }
  for (auto& plan : planned) {
    NodeOutcome outcome = NodeOutcome::kUnchanged;
    ORT_RETURN_IF_ERROR(process_node(plan, /*dry_run=*/false, outcome));
  }

  for (const auto& name : config_.streamed_inputs) {
    if (matched_streamed.count(name) == 0) {
      LOGS(logger, WARNING) << "KvCacheLayoutTransformer: '" << name << "' in "
                            << kOrtSessionOptionsKvCacheStreamedInputs
                            << " does not match the key-cache input of any rewritable attention node; ignored.";
    }
  }

  if (modified) {
    // Drop graph inputs, outputs, and initializers that only fed or came from slots this pass cleared (e.g. the side
    // planes of a quantized format rewritten back to a native one).
    if (!detached.empty()) {
      std::unordered_set<std::string> consumed;
      std::unordered_set<std::string> produced;
      for (const auto& n : graph.Nodes()) {
        for (const auto* arg : n.InputDefs()) {
          if (arg != nullptr && arg->Exists()) consumed.insert(arg->Name());
        }
        for (const auto* arg : n.ImplicitInputDefs()) {
          if (arg != nullptr && arg->Exists()) consumed.insert(arg->Name());
        }
        for (const auto* arg : n.OutputDefs()) {
          if (arg != nullptr && arg->Exists()) produced.insert(arg->Name());
        }
      }
      const auto is_passthrough_output = [&](const NodeArg* arg) {
        return arg != nullptr && (known_inputs.count(arg->Name()) > 0 || graph.IsInitializedTensor(arg->Name()));
      };
      for (const auto* arg : new_graph_outputs) {
        if (is_passthrough_output(arg)) consumed.insert(arg->Name());
      }
      auto unused_input = [&](const NodeArg* arg) {
        return arg != nullptr && detached.count(arg->Name()) > 0 && consumed.count(arg->Name()) == 0;
      };
      auto unused_output = [&](const NodeArg* arg) {
        return arg != nullptr && detached.count(arg->Name()) > 0 && produced.count(arg->Name()) == 0 &&
               !is_passthrough_output(arg);
      };
      new_graph_inputs.erase(std::remove_if(new_graph_inputs.begin(), new_graph_inputs.end(), unused_input),
                             new_graph_inputs.end());
      new_graph_outputs.erase(std::remove_if(new_graph_outputs.begin(), new_graph_outputs.end(), unused_output),
                              new_graph_outputs.end());
      for (const auto& name : detached) {
        if (consumed.count(name) == 0 && graph.IsInitializedTensor(name)) {
          graph.RemoveInitializedTensor(name);
        }
      }
    }
    graph.SetInputs(new_graph_inputs);
    graph.SetOutputs(new_graph_outputs);
    graph.SetGraphResolveNeeded();
    ORT_RETURN_IF_ERROR(graph.Resolve());
  }

  return Status::OK();
}

}  // namespace onnxruntime
