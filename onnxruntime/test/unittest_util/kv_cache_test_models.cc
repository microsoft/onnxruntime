// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "test/unittest_util/kv_cache_test_models.h"

#if !defined(ORT_MINIMAL_BUILD) && !defined(DISABLE_CONTRIB_OPS)

#include <unordered_map>

#include "core/common/common.h"
#include "core/common/logging/logging.h"
#include "core/framework/kv_cache_format.h"
#include "core/graph/constants.h"

namespace onnxruntime {
namespace test {

namespace {

using namespace kv_cache;

// The KV cache format slots of the contrib op schemas (bert_defs.cc). All three ops take the caches at inputs 3 and 4
// and return them at outputs 1 and 2.
struct KvFormatSlots {
  const char* op_type;
  int k_scale_idx;
  int v_scale_idx;
  int k_side_out_idx;  // -1: the op has no side-plane outputs
  int v_side_out_idx;
  bool has_quant_attrs;
};

const KvFormatSlots* FindKvFormatSlots(std::string_view op_type) {
  static constexpr KvFormatSlots kSlots[] = {
      {"PagedAttention", 14, 15, 3, 4, true},
      {"SparsePagedAttention", 19, 20, -1, -1, true},
      {"DynamicSparseAttention", 18, 19, 4, 5, false},
  };
  for (const auto& slots : kSlots) {
    if (op_type == slots.op_type) return &slots;
  }
  return nullptr;
}

const char* CacheDtypeAttr(KvLogicalType t) {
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

const char* QuantTypeAttr(KvQuantGranularity g) {
  switch (g) {
    case KvQuantGranularity::kPerTensor:
      return "PER_TENSOR";
    case KvQuantGranularity::kPerChannel:
      return "PER_CHANNEL";
    case KvQuantGranularity::kPerTokenHead:
      return "PER_TOKEN_HEAD";
    case KvQuantGranularity::kPerGroup:
      return "PER_GROUP";
    default:
      return "NONE";
  }
}

Status Retype(NodeArg& arg, int32_t elem_type, int64_t last_dim) {
  ONNX_NAMESPACE::TypeProto tp = *arg.TypeAsProto();
  auto* tt = tp.mutable_tensor_type();
  tt->set_elem_type(elem_type);
  tt->mutable_shape()->mutable_dim(tt->shape().dim_size() - 1)->set_dim_value(last_dim);
  arg.SetShape(tt->shape());
  return arg.UpdateTypeAndShape(tp, /*strict=*/false, /*override_types=*/true,
                                logging::LoggingManager::DefaultLogger());
}

}  // namespace

ONNX_NAMESPACE::TypeProto MakeKvTestType(int32_t elem_type, const std::vector<int64_t>& dims,
                                         const std::vector<std::string>& dim_params) {
  ONNX_NAMESPACE::TypeProto tp;
  auto* tt = tp.mutable_tensor_type();
  tt->set_elem_type(elem_type);
  auto* sp = tt->mutable_shape();
  for (size_t i = 0; i < dims.size(); ++i) {
    auto* d = sp->add_dim();
    if (dims[i] >= 0) {
      d->set_dim_value(dims[i]);
    } else if (i < dim_params.size() && !dim_params[i].empty()) {
      d->set_dim_param(dim_params[i]);
    }
  }
  return tp;
}

std::unique_ptr<Model> BuildPagedAttentionTestModel(int32_t act_type, int64_t num_heads, int64_t kv_heads,
                                                    int64_t head_dim, int64_t block_size, bool sparse_paged,
                                                    bool with_metadata) {
  std::unordered_map<std::string, int> domain_to_version = {{kOnnxDomain, 19}, {kMSDomain, 1}};
  auto model = std::make_unique<Model>("kv_layout_test", false, ModelMetaData(), PathString(),
                                       IOnnxRuntimeOpSchemaRegistryList(), domain_to_version,
                                       std::vector<ONNX_NAMESPACE::FunctionProto>(),
                                       logging::LoggingManager::DefaultLogger());
  Graph& g = model->MainGraph();

  auto q_tp = MakeKvTestType(act_type, {-1, num_heads * head_dim}, {"num_tokens", ""});
  auto kv_tp = MakeKvTestType(act_type, {-1, kv_heads * head_dim}, {"num_tokens", ""});
  auto cache_tp = MakeKvTestType(act_type, {-1, block_size, kv_heads, head_dim}, {"num_blocks", "", "", ""});
  auto i32_1d = MakeKvTestType(ONNX_NAMESPACE::TensorProto_DataType_INT32, {-1}, {"batch_plus_1"});
  auto i32_b = MakeKvTestType(ONNX_NAMESPACE::TensorProto_DataType_INT32, {-1}, {"batch"});
  auto bt_tp = MakeKvTestType(ONNX_NAMESPACE::TensorProto_DataType_INT32, {-1, -1}, {"batch", "max_blocks"});

  auto& q = g.GetOrCreateNodeArg("q", &q_tp);
  auto& k = g.GetOrCreateNodeArg("k", &kv_tp);
  auto& v = g.GetOrCreateNodeArg("v", &kv_tp);
  auto& kc = g.GetOrCreateNodeArg("past_key_values.0.key", &cache_tp);
  auto& vc = g.GetOrCreateNodeArg("past_key_values.0.value", &cache_tp);
  auto& cu_q = g.GetOrCreateNodeArg("cumulative_seqlens_q", &i32_1d);
  auto& past = g.GetOrCreateNodeArg("past_seqlens", &i32_b);
  auto& bt = g.GetOrCreateNodeArg("block_table", &bt_tp);

  auto& out = g.GetOrCreateNodeArg("out", &q_tp);
  auto& kc_out = g.GetOrCreateNodeArg("present.0.key", &cache_tp);
  auto& vc_out = g.GetOrCreateNodeArg("present.0.value", &cache_tp);

  std::vector<NodeArg*> inputs = {&q, &k, &v, &kc, &vc, &cu_q, &past, &bt};
  std::vector<const NodeArg*> g_inputs = {&q, &k, &v, &kc, &vc, &cu_q, &past, &bt};
  if (sparse_paged) {
    auto& empty = g.GetOrCreateNodeArg("", nullptr);
    auto sel_tp = MakeKvTestType(ONNX_NAMESPACE::TensorProto_DataType_INT32, {-1, 64}, {"num_tokens", ""});
    auto cnt_tp = MakeKvTestType(ONNX_NAMESPACE::TensorProto_DataType_INT32, {-1}, {"num_tokens"});
    auto& sel = g.GetOrCreateNodeArg("selected_indices", &sel_tp);
    auto& cnt = g.GetOrCreateNodeArg("selected_counts", &cnt_tp);
    inputs.push_back(&empty);  // slot_mapping
    inputs.push_back(&sel);
    inputs.push_back(&cnt);
    g_inputs.push_back(&sel);
    g_inputs.push_back(&cnt);
  } else if (with_metadata) {
    // attention_metadata (input 16, CPU): [max_query_len_bound, max_kv_len_bound, max_kv_len_lower_bound or -2].
    auto& empty = g.GetOrCreateNodeArg("", nullptr);
    auto md_tp = MakeKvTestType(ONNX_NAMESPACE::TensorProto_DataType_INT32, {3});
    auto& md = g.GetOrCreateNodeArg("attention_metadata", &md_tp);
    while (inputs.size() < 16) inputs.push_back(&empty);
    inputs.push_back(&md);
    g_inputs.push_back(&md);
  }

  Node& node = g.AddNode("attn_0", sparse_paged ? "SparsePagedAttention" : "PagedAttention", "",
                         inputs, {&out, &kc_out, &vc_out}, nullptr, kMSDomain);
  node.AddAttribute("num_heads", num_heads);
  node.AddAttribute("kv_num_heads", kv_heads);

  g.SetInputs(g_inputs);
  g.SetOutputs({&out, &kc_out, &vc_out});
  ORT_ENFORCE(g.Resolve().IsOK());
  return model;
}

void AttachNodeInput(Graph& g, std::string_view op_type, size_t idx, const std::string& name,
                     const ONNX_NAMESPACE::TypeProto& tp) {
  Node* node = nullptr;
  for (auto& n : g.Nodes()) {
    if (n.OpType() == op_type) node = &n;
  }
  ORT_ENFORCE(node != nullptr);
  auto& arg = g.GetOrCreateNodeArg(name, &tp);
  auto& empty = g.GetOrCreateNodeArg("", nullptr);
  auto& inputs = node->MutableInputDefs();
  auto& counts = node->MutableInputArgsCount();
  while (inputs.size() <= idx) {
    inputs.push_back(&empty);
    counts.push_back(1);
  }
  inputs[idx] = &arg;
  std::vector<const NodeArg*> graph_inputs(g.GetInputs().begin(), g.GetInputs().end());
  graph_inputs.push_back(&arg);
  g.SetInputs(graph_inputs);
  g.SetGraphResolveNeeded();
  ORT_ENFORCE(g.Resolve().IsOK());
}

std::unique_ptr<Model> BuildDynamicSparseAttentionTestModel(int64_t heads, int64_t kv_heads, int64_t head_dim,
                                                            int64_t capacity, int64_t max_selected,
                                                            bool present_outputs, bool head_sink,
                                                            const std::string& attention_mode) {
  std::unordered_map<std::string, int> domain_to_version = {{kOnnxDomain, 19}, {kMSDomain, 1}};
  auto model = std::make_unique<Model>("dsa_kv_layout_test", false, ModelMetaData(), PathString(),
                                       IOnnxRuntimeOpSchemaRegistryList(), domain_to_version,
                                       std::vector<ONNX_NAMESPACE::FunctionProto>(),
                                       logging::LoggingManager::DefaultLogger());
  Graph& g = model->MainGraph();
  const int32_t bf16 = ONNX_NAMESPACE::TensorProto_DataType_BFLOAT16;
  const int32_t i32 = ONNX_NAMESPACE::TensorProto_DataType_INT32;
  auto q_tp = MakeKvTestType(bf16, {1, -1, heads * head_dim}, {"", "seq", ""});
  auto kv_tp = MakeKvTestType(bf16, {1, -1, kv_heads * head_dim}, {"", "seq", ""});
  auto cache_tp = MakeKvTestType(bf16, {1, kv_heads, capacity, head_dim});
  auto sel_tp = MakeKvTestType(i32, {-1, max_selected}, {"rows", ""});
  auto cnt_tp = MakeKvTestType(i32, {-1}, {"rows"});
  auto one_tp = MakeKvTestType(i32, {1});
  auto sink_tp = MakeKvTestType(bf16, {heads});

  auto& q = g.GetOrCreateNodeArg("q", &q_tp);
  auto& k = g.GetOrCreateNodeArg("k", &kv_tp);
  auto& v = g.GetOrCreateNodeArg("v", &kv_tp);
  auto& kc = g.GetOrCreateNodeArg("past_key_values.0.key", &cache_tp);
  auto& vc = g.GetOrCreateNodeArg("past_key_values.0.value", &cache_tp);
  auto& sel = g.GetOrCreateNodeArg("selected_indices", &sel_tp);
  auto& cnt = g.GetOrCreateNodeArg("selected_counts", &cnt_tp);
  auto& seqlens = g.GetOrCreateNodeArg("seqlens_k", &one_tp);
  auto& total = g.GetOrCreateNodeArg("total_sequence_length", &one_tp);
  auto& empty = g.GetOrCreateNodeArg("", nullptr);
  auto& out = g.GetOrCreateNodeArg("out", &q_tp);
  auto& kc_out = g.GetOrCreateNodeArg("present.0.key", &cache_tp);
  auto& vc_out = g.GetOrCreateNodeArg("present.0.value", &cache_tp);

  std::vector<NodeArg*> inputs = {&q, &k, &v, &kc, &vc, &empty, &empty, &sel, &cnt, &seqlens, &total};
  std::vector<const NodeArg*> graph_inputs = {&q, &k, &v, &kc, &vc, &sel, &cnt, &seqlens, &total};
  if (head_sink) {
    auto& sink = g.GetOrCreateNodeArg("head_sink", &sink_tp);
    while (inputs.size() < 16) inputs.push_back(&empty);
    inputs.push_back(&sink);
    graph_inputs.push_back(&sink);
  }
  std::vector<NodeArg*> outputs = {&out};
  if (present_outputs) {
    outputs.push_back(&kc_out);
    outputs.push_back(&vc_out);
  }
  Node& node = g.AddNode("dsa_0", "DynamicSparseAttention", "", inputs, outputs, nullptr, kMSDomain);
  node.AddAttribute("num_heads", heads);
  node.AddAttribute("kv_num_heads", kv_heads);
  if (!attention_mode.empty()) {
    node.AddAttribute("attention_mode", attention_mode);
    node.AddAttribute("local_window_size", int64_t{4});
  }
  g.SetInputs(graph_inputs);
  g.SetOutputs(std::vector<const NodeArg*>(outputs.begin(), outputs.end()));
  ORT_ENFORCE(g.Resolve().IsOK());
  return model;
}

Status SetKvCacheFormat(Graph& graph, std::string_view pair_spec) {
  KvCacheFormatPair pair;
  std::string err;
  ORT_RETURN_IF_NOT(ParseKvFormatPair(pair_spec, pair, err), err);
  std::vector<const NodeArg*> graph_inputs(graph.GetInputs().begin(), graph.GetInputs().end());
  std::vector<const NodeArg*> graph_outputs(graph.GetOutputs().begin(), graph.GetOutputs().end());
  NodeArg& empty = graph.GetOrCreateNodeArg("", nullptr);
  for (Node& node : graph.Nodes()) {
    const KvFormatSlots* slots = node.Domain() == kMSDomain ? FindKvFormatSlots(node.OpType()) : nullptr;
    if (slots == nullptr) continue;
    const int32_t io_type = node.InputDefs()[0]->TypeAsProto()->tensor_type().elem_type();
    for (const bool is_key : {true, false}) {
      const KvFormat& fmt = is_key ? pair.k : pair.v;
      if (fmt.IsAuto()) continue;
      const std::string side = is_key ? "k" : "v";
      NodeArg& cache = *node.MutableInputDefs()[is_key ? 3 : 4];
      const auto* shape = cache.Shape();
      ORT_RETURN_IF(shape == nullptr || shape->dim_size() != 4 || !shape->dim(3).has_dim_value(),
                    "cache '", cache.Name(), "' needs a 4D shape with a known head width");
      const auto layout = fmt.Layout(shape->dim(3).dim_value(), io_type);
      // The side plane has the cache's leading dims: [num_blocks, block_size, kv_heads] or [batch, kv_heads, capacity].
      ONNX_NAMESPACE::TypeProto side_tp;
      side_tp.mutable_tensor_type()->set_elem_type(layout.side_type);
      auto* side_shape = side_tp.mutable_tensor_type()->mutable_shape();
      for (int d = 0; d < 3; ++d) *side_shape->add_dim() = shape->dim(d);
      side_shape->add_dim()->set_dim_value(layout.side_extent);

      const size_t out_idx = is_key ? 1 : 2;
      NodeArg* present = out_idx < node.OutputDefs().size() && node.OutputDefs()[out_idx]->Exists()
                             ? node.MutableOutputDefs()[out_idx]
                             : nullptr;
      ORT_RETURN_IF_ERROR(Retype(cache, layout.data_type, layout.data_extent));
      if (present != nullptr) ORT_RETURN_IF_ERROR(Retype(*present, layout.data_type, layout.data_extent));

      node.AddAttribute(side + "_cache_format", KvFormatToString(fmt));
      if (const std::string dtype = CacheDtypeAttr(fmt.element); !dtype.empty()) {
        node.AddAttribute(side + "_cache_dtype", dtype);
      } else {
        node.ClearAttribute(side + "_cache_dtype");
      }
      if (slots->has_quant_attrs) {
        node.AddAttribute(side + "_quant_type", std::string(QuantTypeAttr(fmt.scale.granularity)));
        if (fmt.scale.granularity == KvQuantGranularity::kPerGroup) {
          node.AddAttribute(side + "_quant_group_size", static_cast<int64_t>(fmt.scale.group_size));
        }
      }

      const size_t scale_idx = static_cast<size_t>(is_key ? slots->k_scale_idx : slots->v_scale_idx);
      const int side_out_idx = is_key ? slots->k_side_out_idx : slots->v_side_out_idx;
      auto& inputs = node.MutableInputDefs();
      auto& counts = node.MutableInputArgsCount();
      while (inputs.size() <= scale_idx) {
        inputs.push_back(&empty);
        counts.push_back(1);
      }
      if (layout.HasSidePlane()) {
        NodeArg& side_in = graph.GetOrCreateNodeArg(cache.Name() + "_side", &side_tp);
        inputs[scale_idx] = &side_in;
        graph_inputs.push_back(&side_in);
        if (present != nullptr && side_out_idx >= 0) {
          NodeArg& side_out = graph.GetOrCreateNodeArg(present->Name() + "_side", &side_tp);
          auto& outputs = node.MutableOutputDefs();
          while (outputs.size() <= static_cast<size_t>(side_out_idx)) outputs.push_back(&empty);
          outputs[side_out_idx] = &side_out;
          graph_outputs.push_back(&side_out);
        }
      } else if (fmt.NeedsStaticScale()) {
        ORT_RETURN_IF_NOT(fmt.scale.granularity == KvQuantGranularity::kPerTensor &&
                              fmt.element == KvLogicalType::kFloat8E4M3FN,
                          "format '", KvFormatToString(fmt), "' needs calibrated scales");
        ONNX_NAMESPACE::TensorProto scale;
        scale.set_name(cache.Name() + "_scale");
        scale.set_data_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT);
        scale.add_dims(1);
        scale.add_float_data(1.0f);
        graph.AddInitializedTensor(scale);
        const auto scale_tp = MakeKvTestType(ONNX_NAMESPACE::TensorProto_DataType_FLOAT, {1});
        inputs[scale_idx] = &graph.GetOrCreateNodeArg(scale.name(), &scale_tp);
      }
    }
  }
  graph.SetInputs(graph_inputs);
  graph.SetOutputs(graph_outputs);
  graph.SetGraphResolveNeeded();
  return graph.Resolve();
}

Status AddKvCacheHostTier(Graph& graph) {
  // Host-tier slots of the contrib op schemas (bert_defs.cc): {device input, host input}.
  struct HostSlot {
    int device_idx;
    int host_idx;
  };
  const std::vector<HostSlot> paged_slots = {{3, 24}, {4, 25}, {14, 26}, {15, 27}};
  const std::vector<HostSlot> sparse_paged_slots = {{3, 22}, {4, 23}};
  std::vector<const NodeArg*> graph_inputs(graph.GetInputs().begin(), graph.GetInputs().end());
  NodeArg& empty = graph.GetOrCreateNodeArg("", nullptr);
  for (Node& node : graph.Nodes()) {
    if (node.Domain() != kMSDomain) continue;
    const std::vector<HostSlot>* slots = nullptr;
    if (node.OpType() == "PagedAttention") {
      slots = &paged_slots;
    } else if (node.OpType() == "SparsePagedAttention") {
      slots = &sparse_paged_slots;
    } else {
      continue;
    }
    for (const HostSlot& slot : *slots) {
      auto& inputs = node.MutableInputDefs();
      const size_t device_idx = static_cast<size_t>(slot.device_idx);
      if (device_idx >= inputs.size() || !inputs[device_idx]->Exists()) continue;
      const NodeArg& device_arg = *inputs[device_idx];
      // A static scale (an initializer) is shared by both tiers, so only graph-input side planes get a host tier.
      if (graph.IsInitializedTensor(device_arg.Name())) continue;
      ONNX_NAMESPACE::TypeProto host_tp = *device_arg.TypeAsProto();
      auto* host_shape = host_tp.mutable_tensor_type()->mutable_shape();
      ORT_RETURN_IF(host_shape->dim_size() < 1, "input '", device_arg.Name(), "' needs a shape");
      host_shape->mutable_dim(0)->Clear();
      host_shape->mutable_dim(0)->set_dim_param("num_host_blocks");
      NodeArg& host_arg = graph.GetOrCreateNodeArg(device_arg.Name() + "_host", &host_tp);
      auto& counts = node.MutableInputArgsCount();
      while (inputs.size() <= static_cast<size_t>(slot.host_idx)) {
        inputs.push_back(&empty);
        counts.push_back(1);
      }
      inputs[slot.host_idx] = &host_arg;
      graph_inputs.push_back(&host_arg);
    }
  }
  graph.SetInputs(graph_inputs);
  graph.SetGraphResolveNeeded();
  return graph.Resolve();
}

}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD) && !defined(DISABLE_CONTRIB_OPS)
