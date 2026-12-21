// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "core/optimizer/kv_cache_layout_transformer.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <map>
#include <sstream>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "core/common/logging/logging.h"
#include "core/graph/graph_utils.h"
#include "core/graph/model.h"
#include "core/graph/onnx_protobuf.h"
#include "core/optimizer/kv_cache_format_caps.h"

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
       /*has_quant_attrs=*/true, /*has_cache_dtype_attrs=*/true},
      {"SparsePagedAttention",
       /*k_idx=*/3, /*v_idx=*/4, /*block_table_idx=*/7,
       /*k_scale_idx=*/19, /*v_scale_idx=*/20,
       /*k_out_idx=*/1, /*v_out_idx=*/2,
       /*k_side_out_idx=*/-1, /*v_side_out_idx=*/-1,  // no SparsePagedAttention format writes side planes
       /*has_quant_attrs=*/true, /*has_cache_dtype_attrs=*/true},
      {"DynamicSparseAttention",
       /*k_idx=*/3, /*v_idx=*/4, /*block_table_idx=*/-1,
       /*k_scale_idx=*/18, /*v_scale_idx=*/19,
       /*k_out_idx=*/1, /*v_out_idx=*/2,
       /*k_side_out_idx=*/4, /*v_side_out_idx=*/5,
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

// Logical head_size / kv_heads of a node (DeriveNodeGeometry, below). A cache's last dimension counts only when its
// stored format keeps one element per value, so rewriting an already-packed int4/fp4 graph is idempotent.
struct DerivedGeometry {
  int64_t kv_heads = 0;
  int64_t head_size = 0;
  int64_t v_head_size = 0;
};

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
          if (!RequestedPair(config, sub_node.InputDefs()[desc->k_idx]->Name()).IsAuto()) {
            ++count;
          }
        }
      }
      count += CountTargetedNodesInSubgraphs(*subgraph, config);
    }
  }
  return count;
}

// Adds the key-cache input names of every attention node the transformer handles, in `graph` and its subgraphs.
void CollectKeyCacheInputs(const Graph& graph, std::unordered_set<std::string>& names) {
  for (const auto& node : graph.Nodes()) {
    if (node.Domain() == kMSDomain) {
      const auto* desc = FindDescriptor(node.OpType());
      if (desc != nullptr && HasInput(node, desc->k_idx)) names.insert(node.InputDefs()[desc->k_idx]->Name());
    }
    for (const auto& subgraph : node.GetSubgraphs()) CollectKeyCacheInputs(*subgraph, names);
  }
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

// A null shape leaves the type's shape unset (unknown rank); an empty TensorShapeProto would declare a scalar.
ONNX_NAMESPACE::TypeProto MakeTensorTypeProto(int32_t elem_type, const ONNX_NAMESPACE::TensorShapeProto* shape) {
  ONNX_NAMESPACE::TypeProto tp;
  auto* tt = tp.mutable_tensor_type();
  tt->set_elem_type(elem_type);
  if (shape != nullptr) {
    *tt->mutable_shape() = *shape;
  }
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

// Whether two side formats store a cache the same way. Unrotated native formats with equal scales differ only in their
// storage type, which an auto element takes from the activations.
bool SameStoredFormat(const KvFormat& a, int32_t a_io_type, const KvFormat& b, int32_t b_io_type) {
  if (a.IsNative() && b.IsNative() && a.rotation == KvRotation::kNone && b.rotation == KvRotation::kNone &&
      a.scale == b.scale) {
    return a.StorageDataType(a_io_type) == b.StorageDataType(b_io_type);
  }
  return a == b;
}

// Whether a format stores one element per value, so a cache row is as wide as the head. 128 is a width every format
// implements; packed (4-bit) and CPTC rows are narrower.
bool StoresOneElementPerValue(const KvFormat& f, int32_t io_type) {
  constexpr int64_t kProbeWidth = 128;
  return f.Layout(kProbeWidth, io_type).data_extent == kProbeWidth;
}

// The head width a 4D cache input stores, when its format keeps one element per value: the cache's last dimension
// (head_size for paged [num_blocks, block_size, kv_heads, head_size] and contiguous [batch, kv_heads, capacity,
// head_size] caches). 0 when unknown or packed.
int64_t UnpackedCacheWidth(const Node& node, const KvRewriteDescriptor& desc, const NodeArg* cache, int32_t io_type,
                           bool is_key) {
  if (cache == nullptr || cache->Shape() == nullptr || cache->Shape()->dim_size() != 4) return 0;
  const auto& last = cache->Shape()->dim(3);
  if (!last.has_dim_value() || last.dim_value() <= 0) return 0;
  const std::string spec = GetStringAttr(node, is_key ? "k_cache_format" : "v_cache_format");
  std::string err;
  KvFormat stored;
  if (!spec.empty() && !ParseKvFormat(spec, stored, err)) return 0;
  if (spec.empty()) stored = ExistingSideFormat(node, desc, cache, io_type, is_key);
  return StoresOneElementPerValue(stored, io_type) ? last.dim_value() : 0;
}

// Derives the logical head_size / kv_heads from attributes and the query/key shapes, or else from an unpacked cache.
DerivedGeometry DeriveNodeGeometry(const Node& node, const KvRewriteDescriptor& desc, int32_t io_type) {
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
  if (g.head_size == 0 && HasInput(node, desc.k_idx)) {
    g.head_size = UnpackedCacheWidth(node, desc, node.InputDefs()[desc.k_idx], io_type, /*is_key=*/true);
  }
  g.v_head_size = v_hs_attr > 0 ? v_hs_attr : g.head_size;
  if (g.v_head_size == 0 && HasInput(node, desc.v_idx) &&
      GetStringAttr(node, "kv_cache_layout", "SEPARATE") != "LATENT") {
    g.v_head_size = UnpackedCacheWidth(node, desc, node.InputDefs()[desc.v_idx], io_type, /*is_key=*/false);
  }
  return g;
}

// Checks the node's other inputs and attributes against the kernel path the rewrite selects, so a rewrite never
// produces a node that only fails at execution. `runtime_path` is true when the format runs on the experimental
// KvFormat kernels. Returns an empty string when compatible.
std::string CheckKernelRequirements(const Node& node, const DerivedGeometry& geom, const KvCacheFormatPair& pair,
                                    int32_t io_type, bool runtime_path) {
  const std::string& op = node.OpType();
  if (op == "PagedAttention" && HasInput(node, 17) && !runtime_path) {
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
  if (op == "PagedAttention" && runtime_path) {
    if (HasInput(node, 17)) {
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
      return "speculative tree verification (tree_parent_ids) is not implemented with runtime KV formats";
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
      return "kv_cache_layout=LATENT is not implemented with runtime KV formats";
    }
    const int64_t v_head_size = GetIntAttr(node, "v_head_size", 0);
    if (v_head_size > 0 && geom.head_size > 0 && v_head_size != geom.head_size) {
      return "v_head_size != head_size is not implemented with runtime KV formats";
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
    // The CUDA kernel takes query/key/value of its activation type T (the output type) or FP16; FP16 inputs for other
    // activations need a dynamic format or FP16/INT8 caches.
    const int32_t t = node.OutputDefs().empty() ? kDataTypeUndefined : GetElementType(node.OutputDefs()[0]);
    const int32_t act = t != kDataTypeUndefined ? t : io_type;
    const int32_t ks = pair.k.StorageDataType(io_type);
    const bool fp16_inputs_ok =
        is_dynamic(pair.k) || is_dynamic(pair.v) || ks == kDataTypeFloat16 || ks == kDataTypeInt8;
    for (int idx = 0; idx < 3; ++idx) {
      if (!HasInput(node, idx)) continue;
      const int32_t in_type = GetElementType(node.InputDefs()[idx]);
      if (in_type != kDataTypeUndefined && in_type != act && !(in_type == kDataTypeFloat16 && fp16_inputs_ok)) {
        return std::string("DynamicSparseAttention ") + (idx == 0 ? "query" : idx == 1 ? "key"
                                                                                       : "value") +
               " must have the activation type, or FP16 with FP16, INT8 or dynamic-format caches";
      }
    }
  }
  return {};
}

}  // namespace

Status ParseKvCacheLayoutConfig(std::string_view global_spec, const std::map<std::string, std::string>& layer_specs,
                                bool strict, KvCacheLayoutConfig& out) {
  out = KvCacheLayoutConfig{};
  out.strict = strict;
  std::string err;
  if (!global_spec.empty()) {
    ORT_RETURN_IF_NOT(ParseKvFormatPair(global_spec, out.global_pair, err),
                      "Invalid KV cache format '", global_spec, "': ", err);
    out.has_any_setting = true;
  }
  for (const auto& [key_name, spec] : layer_specs) {
    ORT_RETURN_IF(key_name.empty(), "A layer's KV cache format needs the name of its key-cache input.");
    KvCacheFormatPair pair;
    ORT_RETURN_IF_NOT(ParseKvFormatPair(spec, pair, err),
                      "Invalid KV cache format '", spec, "' for layer '", key_name, "': ", err);
    out.layer_overrides[key_name] = std::move(pair);
    out.has_any_setting = true;
  }
  return Status::OK();
}

Status KvCacheLayoutTransformer::ApplyImpl(Graph& graph, bool& modified, int graph_level,
                                           const logging::Logger& logger) const {
  if (graph_level > 0 || !config_.has_any_setting) {
    return Status::OK();
  }

  // A layer format that names no key cache here is either a typo or a layer of another graph of the same model: the
  // graphs of a partitioned model (e.g. the stages of a decoder pipeline) take one set of layer formats. The rewrite
  // cannot tell the two apart, so it warns instead of failing.
  if (!config_.layer_overrides.empty()) {
    std::unordered_set<std::string> key_caches;
    CollectKeyCacheInputs(graph, key_caches);
    for (const auto& override_entry : config_.layer_overrides) {
      const std::string& name = override_entry.first;
      if (key_caches.count(name) == 0) {
        LOGS(logger, WARNING) << "KvCacheLayoutTransformer: the layer format for '" << name
                              << "' names no key-cache input of a PagedAttention, SparsePagedAttention, or "
                                 "DynamicSparseAttention node in this model.";
      }
    }
  }

  const size_t sub_count = CountTargetedNodesInSubgraphs(graph, config_);
  if (sub_count > 0) {
    if (config_.strict) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL, "KvCacheLayoutTransformer: cannot apply KV cache formats to ",
                             sub_count,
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
  // Derived inputs/outputs (side planes "<cache>_side") are keyed by the value they derive from, so consumers of a
  // shared cache share one derived value.
  std::unordered_map<std::string, NodeArg*> side_args;
  // Existing planes kept with their own (narrower) type, which a later consumer must not retype.
  std::unordered_set<const NodeArg*> kept_planes;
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
      if (kept_planes.count(it->second) > 0) {
        if (node.OpType() != "PagedAttention" && arg_status.IsOK()) {
          arg_status = ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT, "KvCacheLayoutTransformer: node '", node.Name(),
                                       "' shares the rank-3 scale plane '", it->second->Name(),
                                       "' of a PagedAttention node but needs a rank-4 plane.");
        }
        return *it->second;
      }
      return ensure_arg(it->second->Name(), tp, changed);
    }
    const auto& defs = is_output ? node.OutputDefs() : node.InputDefs();
    const NodeArg* wired = idx >= 0 && static_cast<size_t>(idx) < defs.size() ? defs[idx] : nullptr;
    // PagedAttention also takes a one-value-per-row plane as rank 3 [num_blocks, block_size, kv_heads]. Such a plane,
    // which other nodes sharing the cache may read, is kept as is rather than replaced by a rank-4 copy.
    const auto compatible_rank3_plane = [&tp](const NodeArg& arg) {
      const auto* shape = arg.Shape();
      const auto& want = tp.tensor_type().shape();
      if (GetElementType(&arg) != tp.tensor_type().elem_type() || shape == nullptr || shape->dim_size() != 3 ||
          want.dim_size() != 4 || !want.dim(3).has_dim_value() || want.dim(3).dim_value() != 1) {
        return false;
      }
      for (int d = 0; d < 3; ++d) {
        if (shape->dim(d).has_dim_value() && want.dim(d).has_dim_value() &&
            shape->dim(d).dim_value() != want.dim(d).dim_value()) {
          return false;
        }
      }
      return true;
    };
    if (!is_output && node.OpType() == "PagedAttention" && wired != nullptr && wired->Exists() &&
        IsNonInitializerGraphInput(graph, wired) && compatible_rank3_plane(*wired)) {
      NodeArg* kept = graph.GetNodeArg(wired->Name());
      kept_planes.insert(kept);
      side_args.emplace(key, kept);
      return *kept;
    }
    // An input the node already reads as this cache's plane is kept whatever its name: another node sharing the cache
    // may read it too (e.g. the runtime scales of a pre-quantized per-token cache).
    const auto same_plane = [&tp](const NodeArg& arg) {
      const auto* shape = arg.Shape();
      const auto& want = tp.tensor_type().shape();
      return GetElementType(&arg) == tp.tensor_type().elem_type() && shape != nullptr &&
             shape->dim_size() == want.dim_size() && want.dim_size() > 0 &&
             shape->dim(shape->dim_size() - 1).has_dim_value() &&
             shape->dim(shape->dim_size() - 1).dim_value() == want.dim(want.dim_size() - 1).dim_value();
    };
    if (!is_output && wired != nullptr && wired->Exists() && IsNonInitializerGraphInput(graph, wired) &&
        same_plane(*wired)) {
      name = wired->Name();
    }
    const bool reusable = wired != nullptr && wired->Exists() && wired->Name() == name &&
                          (is_output || (IsNonInitializerGraphInput(graph, wired) && same_plane(*wired)));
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

  // A cache input shared by several rewritable nodes is retyped for every consumer, so all of them must leave it in the
  // same format; otherwise a later rewrite would leave an earlier node's attributes and outputs inconsistent. An auto
  // side keeps the format the cache already stores.
  std::unordered_set<const NodeArg*> conflicting_caches;
  {
    struct CacheRequest {
      KvFormat format;
      int32_t io_type;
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
      const int32_t io_type = HasInput(node, 0) ? GetElementType(node.InputDefs()[0]) : GetElementType(kin);
      std::vector<std::tuple<const NodeArg*, KvFormat, bool>> sides = {{kin, pair.k, true}};
      if (!is_latent && HasInput(node, desc->v_idx)) sides.emplace_back(node.InputDefs()[desc->v_idx], pair.v, false);
      for (const auto& [arg, requested, is_key] : sides) {
        const KvFormat fmt = requested.IsAuto() ? ExistingSideFormat(node, *desc, arg, io_type, is_key) : requested;
        auto [it, inserted] = requests.emplace(arg, CacheRequest{fmt, io_type, node.Name()});
        if (inserted || SameStoredFormat(it->second.format, it->second.io_type, fmt, io_type)) continue;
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
  }

  // Each attention node is first planned without changing the graph (dry_run), so a cache shared by several nodes is
  // only retyped when every consumer that needs a change can take it; the approved nodes are then rewritten.
  enum class NodeOutcome { kUnchanged,
                           kSkipped,
                           kRewrite };
  struct NodePlan {
    Node* node = nullptr;
    bool rewrite_k = false;
    bool rewrite_v = false;
    bool preserve_k_scale = false;
    bool preserve_v_scale = false;
    // Derived before any node changes: a rewrite of a shared cache must not change another node's geometry.
    int32_t io_type = kDataTypeUndefined;
    DerivedGeometry geom{};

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

    // A node that cannot take a requested format fails the rewrite under strict, so a variant is never only partly
    // converted; without strict it is left unchanged.
    auto cannot_convert = [&](const std::string& reason) -> Status {
      if (config_.strict) {
        return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT, "KvCacheLayoutTransformer: cannot apply the KV cache ",
                               "format to node '", node.Name(), "': ", reason, ".");
      }
      LOGS(logger, WARNING) << "KvCacheLayoutTransformer (strict=0): leaving node '" << node.Name()
                            << "' unchanged: " << reason << ".";
      return skip();
    };

    if (!HasInput(node, desc->k_idx)) {
      if (config_.global_pair.IsAuto() || !HasOutput(node, desc->k_out_idx)) return Status::OK();
      return cannot_convert("it returns a key cache but takes none, so the cache it returns cannot store the format");
    }
    NodeArg* kin = node.MutableInputDefs()[desc->k_idx];
    NodeArg* vin = HasInput(node, desc->v_idx) ? node.MutableInputDefs()[desc->v_idx] : nullptr;

    // Resolve format pair for this layer.
    const auto pair = RequestedPair(config_, kin->Name());
    if (pair.IsAuto()) {
      return Status::OK();
    }

    if (conflicting_caches.count(kin) > 0 || (vin != nullptr && conflicting_caches.count(vin) > 0)) {
      LOGS(logger, WARNING) << "KvCacheLayoutTransformer (strict=0): leaving node '" << node.Name()
                            << "' unchanged because a cache input it shares requests conflicting formats.";
      return skip();
    }

    if (!pair.k.IsAuto() && !IsNonInitializerGraphInput(graph, kin)) {
      return cannot_convert("its key cache '" + kin->Name() + "' is not a graph input");
    }

    const bool is_latent = GetStringAttr(node, "kv_cache_layout", "SEPARATE") == "LATENT";
    if (!is_latent && !pair.v.IsAuto() && vin != nullptr && !IsNonInitializerGraphInput(graph, vin)) {
      return cannot_convert("its value cache '" + vin->Name() + "' is not a graph input");
    }

    if (dry_run) {
      plan.io_type = HasInput(node, 0) ? GetElementType(node.InputDefs()[0]) : GetElementType(kin);
      plan.geom = DeriveNodeGeometry(node, *desc, plan.io_type);
    }
    const int32_t io_type = plan.io_type;
    const DerivedGeometry& geom = plan.geom;

    if (dry_run) {
      const NodeArg* k_scale_cur = HasInput(node, desc->k_scale_idx) ? node.InputDefs()[desc->k_scale_idx] : nullptr;
      const NodeArg* v_scale_cur = HasInput(node, desc->v_scale_idx) ? node.InputDefs()[desc->v_scale_idx] : nullptr;
      const bool k_already = pair.k.IsAuto() ||
                             SideMatchesConverted(node, kin, k_scale_cur, pair.k, io_type, geom.head_size, true);
      const bool v_already = is_latent || vin == nullptr || pair.v.IsAuto() ||
                             SideMatchesConverted(node, vin, v_scale_cur, pair.v, io_type, geom.v_head_size, false);
      plan.rewrite_k = !k_already;
      plan.rewrite_v = !v_already;
    }
    // A recent-token window is checked against the kernel even when the cache types already match the request.
    if (!plan.RetypesCache() && !pair.window.has_value()) {
      return Status::OK();
    }

    // Validate everything (EP capabilities and the node's other inputs) before changing anything on the node.
    if (dry_run) {
      KvFormatCapsQuery caps_q;
      caps_q.op_type = node.OpType();
      caps_q.target_eps = target_eps_;
      caps_q.activation_type = io_type;
      caps_q.head_dim = geom.head_size;
      caps_q.pair = pair;
      // An auto side keeps its cache unchanged, so check the format the side actually stores, including legacy
      // quantized caches without *_cache_format attributes.
      if (caps_q.pair.k.IsAuto()) caps_q.pair.k = ExistingSideFormat(node, *desc, kin, io_type, /*is_key=*/true);
      if (caps_q.pair.v.IsAuto() && !is_latent && vin != nullptr) {
        caps_q.pair.v = ExistingSideFormat(node, *desc, vin, io_type, /*is_key=*/false);
      }
      const KvFormatCapsResult caps = CheckKvFormatCapabilities(caps_q);
      std::string reason = caps.supported ? std::string() : caps.reason;
      if (reason.empty()) {
        reason = CheckKernelRequirements(node, geom, caps_q.pair, io_type,
                                         caps.quality == KvFormatQuality::kExperimental);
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
    if (!plan.RetypesCache()) {
      return Status::OK();
    }

    if (dry_run) {
      // Pre-validate static scale requirements on both sides before mutating any graph types or attributes.
      auto validate_side = [&](bool is_key, const KvFormat& fmt, const NodeArg* cache_in, int out_idx,
                               int scale_in_idx, int side_out_idx, int64_t side_head_dim,
                               bool& preserve_existing) -> Status {
        preserve_existing = false;
        const auto layout = fmt.Layout(side_head_dim, io_type);
        const auto existing = ExistingSideFormat(node, *desc, cache_in, io_type, is_key);
        if (side_head_dim <= 0 &&
            (!StoresOneElementPerValue(fmt, io_type) || !StoresOneElementPerValue(existing, io_type))) {
          return ORT_MAKE_STATUS(ONNXRUNTIME, NOT_IMPLEMENTED, "KvCacheLayoutTransformer: the head width of '",
                                 cache_in->Name(), "', which a packed format needs to size the cache, could not be ",
                                 "derived from the node's attributes, query/key shapes, or an unpacked cache shape.");
        }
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
        // Dynamic per-row / per-group / side-record plane with the cache's leading dims: paged caches are
        // [num_blocks, block_size, kv_heads, side_extent] and contiguous (DynamicSparseAttention) caches are
        // [batch, kv_heads, capacity, side_extent].
        ONNX_NAMESPACE::TensorShapeProto side_shape;
        auto add_kv_heads_dim = [&]() {
          if (geom.kv_heads > 0) {
            side_shape.add_dim()->set_dim_value(geom.kv_heads);
          } else {
            side_shape.add_dim()->set_dim_param("kv_num_heads");
          }
        };
        if (cache_in->Shape() != nullptr && cache_in->Shape()->dim_size() == 4) {
          *side_shape.add_dim() = cache_in->Shape()->dim(0);
          *side_shape.add_dim() = cache_in->Shape()->dim(1);
          *side_shape.add_dim() = cache_in->Shape()->dim(2);
        } else if (desc->block_table_idx < 0) {
          side_shape.add_dim()->set_dim_param("batch_size");
          add_kv_heads_dim();
          side_shape.add_dim()->set_dim_param("cache_capacity");
        } else {
          side_shape.add_dim()->set_dim_param("num_blocks");
          side_shape.add_dim()->set_dim_param("block_size");
          add_kv_heads_dim();
        }
        side_shape.add_dim()->set_dim_value(layout.side_extent);
        const auto side_tp = MakeTensorTypeProto(layout.side_type, &side_shape);
        NodeArg& side_in = side_arg(node, scale_in_idx, /*is_output=*/false, cache_in->Name(), side_tp);
        set_input(node, scale_in_idx, side_in);
        add_graph_input(side_in);

        if (side_out_idx >= 0 && HasOutput(node, out_idx)) {
          // The output mirrors the input plane, which may be a kept rank-3 plane.
          const ONNX_NAMESPACE::TypeProto side_out_tp =
              side_in.TypeAsProto() != nullptr ? *side_in.TypeAsProto() : side_tp;
          NodeArg& side_out =
              side_arg(node, side_out_idx, /*is_output=*/true, node.OutputDefs()[out_idx]->Name(), side_out_tp);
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
          const auto tp = MakeTensorTypeProto(kDataTypeFloat, &sp);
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
    return caches;
  };
  for (auto& node : graph.Nodes()) {
    NodeOutcome outcome = NodeOutcome::kUnchanged;
    NodePlan plan;
    plan.node = &node;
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

Status ApplyKvCacheLayoutToModel(ONNX_NAMESPACE::ModelProto& model_proto, const KvCacheLayoutConfig& config,
                                 std::vector<std::string> target_eps, bool& modified, const logging::Logger& logger,
                                 const PathString& model_path) {
  modified = false;
  std::shared_ptr<Model> model;
  ORT_RETURN_IF_ERROR(Model::Load(model_proto, model_path, model, nullptr, logger));
  const KvCacheLayoutTransformer transformer(config, std::move(target_eps));
  ORT_RETURN_IF_ERROR(transformer.Apply(model->MainGraph(), modified, logger));
  if (modified) {
    model_proto = model->ToProto();
  }
  return Status::OK();
}

}  // namespace onnxruntime
