// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <initializer_list>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <vector>

#if defined(USE_CUDA)
#include <cuda_runtime.h>
#include <thread>
#include "core/providers/cuda/cuda_provider_options.h"
#include "core/session/IOBinding.h"
#include "test/util/include/default_providers.h"
#include "test/util/include/inference_session_wrapper.h"
#endif

#include "core/framework/kernel_registry.h"
#include "core/framework/kernel_type_str_resolver.h"
#include "core/framework/kv_cache_format.h"
#include "core/graph/model.h"
#include "core/session/inference_session.h"
#include "core/optimizer/kv_cache_format_caps.h"
#include "core/optimizer/kv_cache_layout_transformer.h"
#include "core/session/onnxruntime_session_options_config_keys.h"
#include "test/util/include/asserts.h"
#include "test/util/include/test_environment.h"
#include "gtest/gtest.h"

namespace onnxruntime {
namespace test {

namespace {

using namespace kv_cache;

// Graph-building helpers and transformer tests need the contrib op schemas; the pure format / capability tests do not.
#if !defined(DISABLE_CONTRIB_OPS)
ONNX_NAMESPACE::TypeProto MakeTp(int32_t elem_type, const std::vector<int64_t>& dims,
                                 const std::vector<std::string>& dim_params = {}) {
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
                                                    int64_t head_dim, int64_t block_size = 16,
                                                    bool sparse_paged = false, bool with_metadata = false) {
  std::unordered_map<std::string, int> domain_to_version = {{kOnnxDomain, 19}, {kMSDomain, 1}};
  auto model = std::make_unique<Model>("kv_layout_test", false, ModelMetaData(), PathString(),
                                       IOnnxRuntimeOpSchemaRegistryList(), domain_to_version,
                                       std::vector<ONNX_NAMESPACE::FunctionProto>(),
                                       logging::LoggingManager::DefaultLogger());
  Graph& g = model->MainGraph();

  auto q_tp = MakeTp(act_type, {-1, num_heads * head_dim}, {"num_tokens", ""});
  auto kv_tp = MakeTp(act_type, {-1, kv_heads * head_dim}, {"num_tokens", ""});
  auto cache_tp = MakeTp(act_type, {-1, block_size, kv_heads, head_dim}, {"num_blocks", "", "", ""});
  auto i32_1d = MakeTp(ONNX_NAMESPACE::TensorProto_DataType_INT32, {-1}, {"batch_plus_1"});
  auto i32_b = MakeTp(ONNX_NAMESPACE::TensorProto_DataType_INT32, {-1}, {"batch"});
  auto bt_tp = MakeTp(ONNX_NAMESPACE::TensorProto_DataType_INT32, {-1, -1}, {"batch", "max_blocks"});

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
    auto sel_tp = MakeTp(ONNX_NAMESPACE::TensorProto_DataType_INT32, {-1, 64}, {"num_tokens", ""});
    auto cnt_tp = MakeTp(ONNX_NAMESPACE::TensorProto_DataType_INT32, {-1}, {"num_tokens"});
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
    auto md_tp = MakeTp(ONNX_NAMESPACE::TensorProto_DataType_INT32, {3});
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

// Attaches a new graph input to input slot `idx` of the first `op_type` node.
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

// One DynamicSparseAttention layer with a [batch_size, kv_heads, capacity, head_dim] BNSH cache.
std::unique_ptr<Model> BuildDynamicSparseAttentionTestModel(int64_t heads = 16, int64_t kv_heads = 2,
                                                            int64_t head_dim = 256, int64_t capacity = 64,
                                                            int64_t max_selected = 8, bool present_outputs = true,
                                                            bool head_sink = false,
                                                            const std::string& attention_mode = "",
                                                            int64_t batch_size = 1,
                                                            int32_t act_type = ONNX_NAMESPACE::TensorProto_DataType_BFLOAT16) {
  std::unordered_map<std::string, int> domain_to_version = {{kOnnxDomain, 19}, {kMSDomain, 1}};
  auto model = std::make_unique<Model>("dsa_kv_layout_test", false, ModelMetaData(), PathString(),
                                       IOnnxRuntimeOpSchemaRegistryList(), domain_to_version,
                                       std::vector<ONNX_NAMESPACE::FunctionProto>(),
                                       logging::LoggingManager::DefaultLogger());
  Graph& g = model->MainGraph();
  const int32_t i32 = ONNX_NAMESPACE::TensorProto_DataType_INT32;
  auto q_tp = MakeTp(act_type, {batch_size, -1, heads * head_dim}, {"", "seq", ""});
  auto kv_tp = MakeTp(act_type, {batch_size, -1, kv_heads * head_dim}, {"", "seq", ""});
  auto cache_tp = MakeTp(act_type, {batch_size, kv_heads, capacity, head_dim});
  auto sel_tp = MakeTp(i32, {-1, max_selected}, {"rows", ""});
  auto cnt_tp = MakeTp(i32, {-1}, {"rows"});
  auto one_tp = MakeTp(i32, {1});
  auto sink_tp = MakeTp(act_type, {heads});

  auto& q = g.GetOrCreateNodeArg("q", &q_tp);
  auto& k = g.GetOrCreateNodeArg("k", &kv_tp);
  auto& v = g.GetOrCreateNodeArg("v", &kv_tp);
  auto& kc = g.GetOrCreateNodeArg("past_key_values.0.key", &cache_tp);
  auto& vc = g.GetOrCreateNodeArg("past_key_values.0.value", &cache_tp);
  auto& sel = g.GetOrCreateNodeArg("selected_indices", &sel_tp);
  auto& cnt = g.GetOrCreateNodeArg("selected_counts", &cnt_tp);
  const auto lengths_tp = MakeTp(i32, {batch_size});
  auto& seqlens = g.GetOrCreateNodeArg("seqlens_k", &lengths_tp);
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

// `layers` PagedAttention layers; each layer reads block_table_<layer> unless the block table is shared.
std::unique_ptr<Model> BuildMultiLayerPagedAttentionModel(int layers, bool shared_block_table) {
  constexpr int64_t kHeads = 8, kKvHeads = 2, kHeadDim = 128, kBlockSize = 16;
  std::unordered_map<std::string, int> domain_to_version = {{kOnnxDomain, 19}, {kMSDomain, 1}};
  auto model = std::make_unique<Model>("kv_layout_multi_layer_test", false, ModelMetaData(), PathString(),
                                       IOnnxRuntimeOpSchemaRegistryList(), domain_to_version,
                                       std::vector<ONNX_NAMESPACE::FunctionProto>(),
                                       logging::LoggingManager::DefaultLogger());
  Graph& g = model->MainGraph();
  const int32_t bf16 = ONNX_NAMESPACE::TensorProto_DataType_BFLOAT16;
  const int32_t i32 = ONNX_NAMESPACE::TensorProto_DataType_INT32;
  auto q_tp = MakeTp(bf16, {-1, kHeads * kHeadDim}, {"num_tokens", ""});
  auto kv_tp = MakeTp(bf16, {-1, kKvHeads * kHeadDim}, {"num_tokens", ""});
  auto cache_tp = MakeTp(bf16, {-1, kBlockSize, kKvHeads, kHeadDim}, {"num_blocks", "", "", ""});
  auto cu_tp = MakeTp(i32, {-1}, {"batch_plus_1"});
  auto past_tp = MakeTp(i32, {-1}, {"batch"});
  auto bt_tp = MakeTp(i32, {-1, -1}, {"batch", "max_blocks"});

  auto& q = g.GetOrCreateNodeArg("q", &q_tp);
  auto& k = g.GetOrCreateNodeArg("k", &kv_tp);
  auto& v = g.GetOrCreateNodeArg("v", &kv_tp);
  auto& cu_q = g.GetOrCreateNodeArg("cumulative_seqlens_q", &cu_tp);
  auto& past = g.GetOrCreateNodeArg("past_seqlens", &past_tp);
  std::vector<const NodeArg*> graph_inputs = {&q, &k, &v, &cu_q, &past};
  std::vector<const NodeArg*> graph_outputs;
  for (int layer = 0; layer < layers; ++layer) {
    const std::string l = std::to_string(layer);
    auto& kc = g.GetOrCreateNodeArg("past_key_values." + l + ".key", &cache_tp);
    auto& vc = g.GetOrCreateNodeArg("past_key_values." + l + ".value", &cache_tp);
    auto& bt = g.GetOrCreateNodeArg(shared_block_table ? "block_table" : "block_table_" + l, &bt_tp);
    auto& out = g.GetOrCreateNodeArg("out." + l, &q_tp);
    auto& kc_out = g.GetOrCreateNodeArg("present." + l + ".key", &cache_tp);
    auto& vc_out = g.GetOrCreateNodeArg("present." + l + ".value", &cache_tp);
    Node& node = g.AddNode("attn_" + l, "PagedAttention", "", {&q, &k, &v, &kc, &vc, &cu_q, &past, &bt},
                           {&out, &kc_out, &vc_out}, nullptr, kMSDomain);
    node.AddAttribute("num_heads", kHeads);
    node.AddAttribute("kv_num_heads", kKvHeads);
    graph_inputs.push_back(&kc);
    graph_inputs.push_back(&vc);
    if (!shared_block_table || layer == 0) graph_inputs.push_back(&bt);
    graph_outputs.insert(graph_outputs.end(), {&out, &kc_out, &vc_out});
  }
  g.SetInputs(graph_inputs);
  g.SetOutputs(graph_outputs);
  ORT_ENFORCE(g.Resolve().IsOK());
  return model;
}

Status ApplyKvLayout(Graph& g, const std::vector<std::pair<const char*, std::string>>& entries, bool& modified,
                     std::vector<std::string> eps = {"CUDAExecutionProvider"},
                     KvFormatBuildFeatures plugin_features = {}) {
  ConfigOptions opts;
  for (const auto& [key, value] : entries) {
    ORT_RETURN_IF_ERROR(opts.AddConfigEntry(key, value.c_str()));
  }
  KvCacheLayoutConfig cfg;
  ORT_RETURN_IF_ERROR(ParseKvCacheLayoutConfig(opts, cfg));
  KvCacheLayoutTransformer xf(cfg, std::move(eps), KvFormatBuildFeatures{true, true}, plugin_features);
  modified = false;
  return xf.Apply(g, modified, logging::LoggingManager::DefaultLogger());
}
#endif  // !defined(DISABLE_CONTRIB_OPS)

}  // namespace

TEST(KvCacheFormatTest, PresetsRoundTripAndExactLayoutD256) {
  struct Expected {
    const char* name;
    int32_t k_dtype;
    int64_t k_extent;
    int32_t k_side_dtype;
    int64_t k_side_extent;
    int32_t v_dtype;
    int64_t v_extent;
    int32_t v_side_dtype;
    int64_t v_side_extent;
    size_t total_bytes;
  };
  const Expected cases[] = {
      {"bf16k_fp16v", kDataTypeBFloat16, 256, kDataTypeUndefined, 0,
       kDataTypeFloat16, 256, kDataTypeUndefined, 0, 1024},
      {"int8_g64", kDataTypeInt8, 256, kDataTypeFloat16, 4,
       kDataTypeInt8, 256, kDataTypeFloat16, 4, 528},
      {"fp8_token_head", kDataTypeFloat8E4M3FN, 256, kDataTypeFloat16, 1,
       kDataTypeFloat8E4M3FN, 256, kDataTypeFloat16, 1, 516},
      {"nvfp4_g16", kDataTypeUint8, 128, kDataTypeUint8, 16,
       kDataTypeUint8, 128, kDataTypeUint8, 16, 288},
      {"k8v4", kDataTypeFloat8E4M3FN, 256, kDataTypeFloat16, 1,
       kDataTypeUint8, 128, kDataTypeUint8, 16, 402},
  };

  for (const auto& c : cases) {
    SCOPED_TRACE(c.name);
    KvCacheFormatPair pair;
    ASSERT_TRUE(ResolveKvPreset(c.name, pair));
    const std::string serialized = KvFormatPairToString(pair);
    KvCacheFormatPair parsed;
    std::string err;
    ASSERT_TRUE(ParseKvFormatPair(serialized, parsed, err)) << err << " spec=" << serialized;
    EXPECT_EQ(parsed, pair);

    const auto kl = parsed.k.Layout(256, kDataTypeBFloat16);
    const auto vl = parsed.v.Layout(256, kDataTypeBFloat16);
    EXPECT_EQ(kl.data_type, c.k_dtype);
    EXPECT_EQ(kl.data_extent, c.k_extent);
    EXPECT_EQ(kl.side_type, c.k_side_dtype);
    EXPECT_EQ(kl.side_extent, c.k_side_extent);
    EXPECT_EQ(vl.data_type, c.v_dtype);
    EXPECT_EQ(vl.data_extent, c.v_extent);
    EXPECT_EQ(vl.side_type, c.v_side_dtype);
    EXPECT_EQ(vl.side_extent, c.v_side_extent);
    EXPECT_EQ(kl.PhysicalBytes() + vl.PhysicalBytes(), c.total_bytes);
  }
}

TEST(KvCacheFormatTest, ExplicitBitsMustMatchElementWidth) {
  for (const char* spec : {"linear;elem=int8;bits=4;scale=token_head",
                           "linear;bits=8;elem=int4;scale=token_head",
                           "native;elem=bf16;bits=4"}) {
    KvFormat format;
    std::string err;
    EXPECT_FALSE(ParseKvFormat(spec, format, err)) << spec;
    EXPECT_NE(err.find("bits must match"), std::string::npos) << err;
  }
  KvFormat format;
  std::string err;
  EXPECT_TRUE(ParseKvFormat("linear;bits=8;elem=int8;scale=token_head", format, err)) << err;
}

TEST(KvCacheFormatCapsTest, FiveInitialPresetsSupported) {
  const std::vector<std::string> cuda_eps = {"CUDAExecutionProvider"};
  const KvFormatBuildFeatures feats{/*cuda_fp8_kv=*/true, /*cuda_int4_kv=*/true};

  for (const char* preset : {"bf16k_fp16v", "int8_g64", "fp8_token_head", "nvfp4_g16", "k8v4"}) {
    SCOPED_TRACE(preset);
    KvFormatCapsQuery q;
    q.op_type = "PagedAttention";
    q.registered_eps = cuda_eps;
    q.activation_type = kDataTypeBFloat16;
    q.head_dim = 256;
    q.features = feats;
    ASSERT_TRUE(ResolveKvPreset(preset, q.pair));
    const auto res = CheckKvFormatCapabilities(q);
    EXPECT_TRUE(res.supported) << res.reason;
  }
}

#if !defined(DISABLE_CONTRIB_OPS)
TEST(KvCacheLayoutTransformerTest, RewritesK8V4AsymmetricAndIsIdempotent) {
  auto model = BuildPagedAttentionTestModel(ONNX_NAMESPACE::TensorProto_DataType_BFLOAT16, 8, 2, 256);
  ConfigOptions opts;
  ASSERT_STATUS_OK(opts.AddConfigEntry(kOrtSessionOptionsKvCachePreset, "k8v4"));
  ASSERT_TRUE(HasKvCacheLayoutConfig(opts));

  KvCacheLayoutConfig cfg;
  ASSERT_STATUS_OK(ParseKvCacheLayoutConfig(opts, cfg));
  KvCacheLayoutTransformer xf(cfg, {"CUDAExecutionProvider"}, KvFormatBuildFeatures{true, true});

  bool modified = false;
  ASSERT_STATUS_OK(xf.Apply(model->MainGraph(), modified, logging::LoggingManager::DefaultLogger()));
  ASSERT_TRUE(modified);

  const Graph& g = model->MainGraph();
  const Node* pa = nullptr;
  for (const auto& n : g.Nodes()) {
    if (n.OpType() == "PagedAttention") pa = &n;
  }
  ASSERT_NE(pa, nullptr);

  // K is FP8 E4M3 [num_blocks, 16, 2, 256] + FP16 side [.., 1]
  const NodeArg* kin = pa->InputDefs()[3];
  const NodeArg* vin = pa->InputDefs()[4];
  const NodeArg* kside = pa->InputDefs()[14];
  const NodeArg* vside = pa->InputDefs()[15];
  ASSERT_NE(kin, nullptr);
  ASSERT_NE(vin, nullptr);
  ASSERT_NE(kside, nullptr);
  ASSERT_NE(vside, nullptr);
  EXPECT_EQ(kin->TypeAsProto()->tensor_type().elem_type(), ONNX_NAMESPACE::TensorProto_DataType_FLOAT8E4M3FN);
  EXPECT_EQ(kin->Shape()->dim(3).dim_value(), 256);
  EXPECT_EQ(vin->TypeAsProto()->tensor_type().elem_type(), ONNX_NAMESPACE::TensorProto_DataType_UINT8);
  EXPECT_EQ(vin->Shape()->dim(3).dim_value(), 128);
  EXPECT_EQ(kside->TypeAsProto()->tensor_type().elem_type(), ONNX_NAMESPACE::TensorProto_DataType_FLOAT16);
  EXPECT_EQ(kside->Shape()->dim(3).dim_value(), 1);
  EXPECT_EQ(vside->TypeAsProto()->tensor_type().elem_type(), ONNX_NAMESPACE::TensorProto_DataType_UINT8);
  EXPECT_EQ(vside->Shape()->dim(3).dim_value(), 16);

  // Idempotence: applying a second time must not modify or repack V to dim 64!
  bool modified2 = false;
  ASSERT_STATUS_OK(xf.Apply(model->MainGraph(), modified2, logging::LoggingManager::DefaultLogger()));
  EXPECT_FALSE(modified2);
  EXPECT_EQ(vin->Shape()->dim(3).dim_value(), 128);
}

// DynamicSparseAttention writes the new tokens' per-token scales into its side planes, so the transformer must expose
// them as present_key_side / present_value_side outputs (4 / 5) for callers to carry forward or alias in place.
TEST(KvCacheLayoutTransformerTest, WiresDynamicSparseAttentionSideOutputs) {
  auto model = BuildDynamicSparseAttentionTestModel();
  Graph& g = model->MainGraph();

  ConfigOptions opts;
  ASSERT_STATUS_OK(opts.AddConfigEntry(kOrtSessionOptionsKvCachePreset, "k8v4"));
  KvCacheLayoutConfig cfg;
  ASSERT_STATUS_OK(ParseKvCacheLayoutConfig(opts, cfg));
  KvCacheLayoutTransformer xf(cfg, {"CUDAExecutionProvider"}, KvFormatBuildFeatures{true, true});
  bool modified = false;
  ASSERT_STATUS_OK(xf.Apply(g, modified, logging::LoggingManager::DefaultLogger()));
  ASSERT_TRUE(modified);
  ASSERT_STATUS_OK(g.Resolve());

  const Node* dsa = nullptr;
  for (const auto& n : g.Nodes()) {
    if (n.OpType() == "DynamicSparseAttention") dsa = &n;
  }
  ASSERT_NE(dsa, nullptr);
  ASSERT_GE(dsa->InputDefs().size(), 20u);
  ASSERT_GE(dsa->OutputDefs().size(), 6u);
  EXPECT_EQ(dsa->InputDefs()[18]->Name(), "past_key_values.0.key_side");
  EXPECT_EQ(dsa->InputDefs()[19]->Name(), "past_key_values.0.value_side");
  EXPECT_FALSE(dsa->OutputDefs()[3]->Exists());
  EXPECT_EQ(dsa->OutputDefs()[4]->Name(), "present.0.key_side");
  EXPECT_EQ(dsa->OutputDefs()[5]->Name(), "present.0.value_side");
  for (int i : {4, 5}) {
    const NodeArg* side_in = dsa->InputDefs()[14 + i];
    const NodeArg* side_out = dsa->OutputDefs()[i];
    EXPECT_EQ(side_out->TypeAsProto()->tensor_type().elem_type(), side_in->TypeAsProto()->tensor_type().elem_type());
    ASSERT_NE(side_out->Shape(), nullptr);
    EXPECT_EQ(side_out->Shape()->dim(3).dim_value(), side_in->Shape()->dim(3).dim_value());
  }

  bool has_k_side_output = false;
  bool has_v_side_output = false;
  for (const auto* o : g.GetOutputs()) {
    has_k_side_output |= o->Name() == "present.0.key_side";
    has_v_side_output |= o->Name() == "present.0.value_side";
  }
  EXPECT_TRUE(has_k_side_output);
  EXPECT_TRUE(has_v_side_output);
}

TEST(KvCacheLayoutTransformerTest, PackedWithoutPastShapeInfersPhysicalPresentWidth) {
  auto model = BuildDynamicSparseAttentionTestModel();
  auto& graph = model->MainGraph();
  bool modified = false;
  ASSERT_STATUS_OK(ApplyKvLayout(graph, {{kOrtSessionOptionsKvCachePreset, "k8v4"}}, modified));
  ASSERT_TRUE(modified);
  for (const char* name : {"past_key_values.0.key", "past_key_values.0.value", "present.0.key", "present.0.value"}) {
    graph.GetNodeArg(name)->ClearShape();
  }
  graph.SetGraphResolveNeeded();
  ASSERT_STATUS_OK(graph.Resolve());
  const auto* key = graph.GetNodeArg("present.0.key")->Shape();
  const auto* value = graph.GetNodeArg("present.0.value")->Shape();
  ASSERT_NE(key, nullptr);
  ASSERT_NE(value, nullptr);
  EXPECT_EQ(key->dim(3).dim_value(), 256);
  EXPECT_EQ(value->dim(3).dim_value(), 128);
}

TEST(KvCacheLayoutTransformerTest, LegacyConstraintRejectsTieredAndAsymmetricPagedAttention) {
  for (const bool tiered : {false, true}) {
    SCOPED_TRACE(tiered);
    auto model = BuildPagedAttentionTestModel(kDataTypeBFloat16, 8, 2, 128);
    auto& graph = model->MainGraph();
    ASSERT_EQ(graph.NumberOfNodes(), 1);
    const auto* node = &*graph.Nodes().begin();
    ASSERT_NE(node->Op(), nullptr);
    KernelTypeStrResolver resolver;
    ASSERT_STATUS_OK(resolver.RegisterOpSchema(*node->Op()));
    gsl::span<const ArgTypeAndIndex> args;
    ASSERT_STATUS_OK(resolver.ResolveKernelTypeStr(*node, "T_CACHE", args));

    bool modified = false;
    const auto option = tiered ? kOrtSessionOptionsKvCacheStreamedInputs : kOrtSessionOptionsKvCachePreset;
    const auto value = tiered ? "past_key_values.0.key" : "bf16k_fp16v";
    ASSERT_STATUS_OK(ApplyKvLayout(graph, {{option, value}}, modified));
    ASSERT_TRUE(modified);
    EXPECT_FALSE(resolver.ResolveKernelTypeStr(*node, "T_CACHE", args).IsOK());
    EXPECT_STATUS_OK(resolver.ResolveKernelTypeStr(*node, "T_CACHE_K", args));
    EXPECT_STATUS_OK(resolver.ResolveKernelTypeStr(*node, "T_CACHE_V", args));
  }
}

TEST(KvCacheLayoutTransformerTest, PagedSideOutputRequiresScaleInput) {
  for (const bool key : {false, true}) {
    auto model = BuildPagedAttentionTestModel(kDataTypeBFloat16, 8, 2, 128);
    auto& graph = model->MainGraph();
    auto& attention = *graph.Nodes().begin();
    auto& empty = graph.GetOrCreateNodeArg("", nullptr);
    const auto type = MakeTp(kDataTypeFloat16, {1, 16, 2, 1});
    auto& side_output = graph.GetOrCreateNodeArg("unmatched_side", &type);
    auto& node_outputs = attention.MutableOutputDefs();
    const size_t index = key ? 3 : 4;
    node_outputs.resize(index + 1, &empty);
    node_outputs[index] = &side_output;
    std::vector<const NodeArg*> outputs(graph.GetOutputs().begin(), graph.GetOutputs().end());
    outputs.push_back(&side_output);
    graph.SetOutputs(outputs);
    graph.SetGraphResolveNeeded();
    const auto status = graph.Resolve();
    ASSERT_FALSE(status.IsOK());
    EXPECT_NE(status.ErrorMessage().find(key ? "k_scale is required" : "v_scale is required"), std::string::npos);
  }
}

TEST(KvCacheLayoutTransformerTest, WiresTieredHostInputsForPagedAndSparsePaged) {
  for (bool sparse : {false, true}) {
    SCOPED_TRACE(sparse ? "SparsePagedAttention" : "PagedAttention");
    auto model = BuildPagedAttentionTestModel(ONNX_NAMESPACE::TensorProto_DataType_BFLOAT16, 8, 2, 128, 16, sparse);
    ConfigOptions opts;
    ASSERT_STATUS_OK(opts.AddConfigEntry(kOrtSessionOptionsKvCacheStreamedInputs, "past_key_values.0.key"));
    KvCacheLayoutConfig cfg;
    ASSERT_STATUS_OK(ParseKvCacheLayoutConfig(opts, cfg));
    KvCacheLayoutTransformer xf(cfg, {"CUDAExecutionProvider"}, KvFormatBuildFeatures{true, true});

    bool modified = false;
    ASSERT_STATUS_OK(xf.Apply(model->MainGraph(), modified, logging::LoggingManager::DefaultLogger()));
    ASSERT_TRUE(modified);

    const Graph& g = model->MainGraph();
    const Node* attn = nullptr;
    for (const auto& n : g.Nodes()) {
      if (n.OpType() == (sparse ? "SparsePagedAttention" : "PagedAttention")) attn = &n;
    }
    ASSERT_NE(attn, nullptr);
    EXPECT_EQ(attn->InputDefs()[7]->Name(), "block_table_tiered");
    const size_t k_host_idx = sparse ? 22 : 24;
    const size_t v_host_idx = sparse ? 23 : 25;
    ASSERT_GT(attn->InputDefs().size(), v_host_idx);
    EXPECT_EQ(attn->InputDefs()[k_host_idx]->Name(), "past_key_values.0.key_host");
    EXPECT_EQ(attn->InputDefs()[v_host_idx]->Name(), "past_key_values.0.value_host");
    for (const NodeArg* input : g.GetInputs()) {
      EXPECT_NE(input->Name(), "block_table");
      EXPECT_NE(input->Name(), "host_block_version");
    }
  }
}
#endif  // !defined(DISABLE_CONTRIB_OPS)

namespace {

KvFormatCapsResult QueryCaps(std::string_view op, std::string_view spec, bool tiered = false,
                             int32_t act = kDataTypeBFloat16, int64_t head_dim = 128) {
  KvFormatCapsQuery q;
  q.op_type = op;
  q.registered_eps = {"CUDAExecutionProvider"};
  q.activation_type = act;
  q.head_dim = head_dim;
  q.features = KvFormatBuildFeatures{true, true};
  q.tiered = tiered;
  std::string err;
  ORT_ENFORCE(ParseKvFormatPair(spec, q.pair, err), err);
  return CheckKvFormatCapabilities(q);
}

#if !defined(DISABLE_CONTRIB_OPS)
const Node* FindOp(const Graph& g, std::string_view op) {
  for (const auto& n : g.Nodes()) {
    if (n.OpType() == op) return &n;
  }
  return nullptr;
}
#endif  // !defined(DISABLE_CONTRIB_OPS)

}  // namespace

TEST(KvCacheFormatCapsTest, QualityTiersPerOperator) {
  // PagedAttention: static-scale and native formats stay on the tuned backends.
  for (const char* spec : {"auto", "bf16", "fp8", "k=linear;elem=int8;scale=channel;st=f32|v=linear;elem=int8;scale=tensor;st=f32",
                           "k=linear;elem=int4;scale=channel;st=f32|v=linear;elem=int4;scale=channel;st=f32"}) {
    SCOPED_TRACE(spec);
    const auto r = QueryCaps("PagedAttention", spec);
    ASSERT_TRUE(r.supported) << r.reason;
    EXPECT_EQ(r.quality, KvFormatQuality::kProduction);
  }
  // Experimental: reference kernels.
  for (const char* spec : {"bf16k_fp16v", "int8_g64", "fp8_token_head", "nvfp4_g16", "k8v4", "int8", "int4"}) {
    SCOPED_TRACE(spec);
    const auto r = QueryCaps("PagedAttention", spec);
    ASSERT_TRUE(r.supported) << r.reason;
    EXPECT_EQ(r.quality, KvFormatQuality::kExperimental);
  }
  // Streaming makes even native caches experimental; bf16 activations + fp16 cache are experimental too.
  EXPECT_EQ(QueryCaps("PagedAttention", "auto", /*tiered=*/true).quality, KvFormatQuality::kExperimental);
  EXPECT_EQ(QueryCaps("PagedAttention", "fp16").quality, KvFormatQuality::kExperimental);
  EXPECT_EQ(QueryCaps("PagedAttention", "fp16", false, kDataTypeFloat16).quality, KvFormatQuality::kProduction);

  // Not implemented.
  for (const char* spec : {"fp8e5m2",
                           "linear;elem=int8;scale=token_head;st=f16",       // int8 token-head scales must be fp32
                           "linear;elem=fp8e4m3;scale=token_head;st=f32",    // fp8 token-head scales must be fp16
                           "linear;elem=int8;scale=g32;st=f16",              // only g64
                           "linear;elem=int8;scale=tensor;st=f32;rot=hd",    // rotation needs dynamic scales
                           "k=linear;elem=int8;scale=g64;st=f16|v=fp16"}) {  // no int8 K / fp16 V kernel
    SCOPED_TRACE(spec);
    EXPECT_FALSE(QueryCaps("PagedAttention", spec).supported);
  }
  // bf16 K / fp16 V is registered only for bf16 activations; the experimental kernels need power-of-2 head_dim.
  EXPECT_FALSE(QueryCaps("PagedAttention", "bf16k_fp16v", false, kDataTypeFloat16).supported);
  EXPECT_FALSE(QueryCaps("PagedAttention", "int8", false, kDataTypeBFloat16, 96).supported);
  EXPECT_TRUE(QueryCaps("PagedAttention", "fp8", false, kDataTypeBFloat16, 96).supported);

  // SparsePagedAttention: native and static int8 only; per-(token, head) scales (shorthand "int8") are not implemented.
  EXPECT_EQ(QueryCaps("SparsePagedAttention", "auto").quality, KvFormatQuality::kProduction);
  EXPECT_TRUE(QueryCaps("SparsePagedAttention", "linear;elem=int8;scale=channel;st=f32").supported);
  EXPECT_EQ(QueryCaps("SparsePagedAttention", "auto", /*tiered=*/true).quality, KvFormatQuality::kExperimental);
  for (const char* spec : {"int8", "fp8", "int4", "int8_g64", "fp8_token_head", "nvfp4_g16", "k8v4", "fp16"}) {
    SCOPED_TRACE(spec);
    EXPECT_FALSE(QueryCaps("SparsePagedAttention", spec).supported);
  }

  // DynamicSparseAttention: native (activation or fp16) and per-channel int8 are production; the rotated
  // k8v4 / nvfp4_g16 / k4v4_cptc / k4v2_cptc / k2v2_cptc presets run on the experimental dynamic-KV kernels;
  // other quantized formats are rejected.
  EXPECT_TRUE(QueryCaps("DynamicSparseAttention", "fp16").supported);
  EXPECT_TRUE(QueryCaps("DynamicSparseAttention", "linear;elem=int8;scale=channel;st=f32").supported);
  for (const char* spec : {"k8v4", "nvfp4_g16", "k4v4_cptc", "k4v2_cptc", "k2v2_cptc"}) {
    SCOPED_TRACE(spec);
    const auto r = QueryCaps("DynamicSparseAttention", spec);
    ASSERT_TRUE(r.supported) << r.reason;
    EXPECT_EQ(r.quality, KvFormatQuality::kExperimental);
    EXPECT_FALSE(QueryCaps("DynamicSparseAttention", spec, false, kDataTypeFloat16, 96).supported);
  }
  for (const char* spec : {"k4v4_cptc", "k4v2_cptc", "k2v2_cptc"}) {
    SCOPED_TRACE(spec);
    const auto r = QueryCaps("PagedAttention", spec);
    ASSERT_TRUE(r.supported) << r.reason;
    EXPECT_EQ(r.quality, KvFormatQuality::kExperimental);
    EXPECT_FALSE(QueryCaps("PagedAttention", spec, false, kDataTypeBFloat16, 96).supported);
    EXPECT_FALSE(QueryCaps("SparsePagedAttention", spec).supported);
  }
  for (const char* spec : {"int8", "linear;elem=int8;scale=tensor;st=f32", "fp8", "int8_g64"}) {
    SCOPED_TRACE(spec);
    EXPECT_FALSE(QueryCaps("DynamicSparseAttention", spec).supported);
  }

  // Non-CUDA EPs implement native caches only.
  KvFormatCapsQuery q;
  q.op_type = "PagedAttention";
  q.registered_eps = {"WebGpuExecutionProvider"};
  q.activation_type = kDataTypeFloat16;
  ASSERT_TRUE(ResolveKvPreset("int8_g64", q.pair));
  EXPECT_FALSE(CheckKvFormatCapabilities(q).supported);
}

// The core's build flags describe only the in-tree CUDA EP; a separately built CUDA plugin is gated by the cache
// types its own kernels register.
TEST(KvCacheFormatCapsTest, CoreBuildFeaturesDoNotGateCudaPluginEp) {
  KvFormatCapsQuery q;
  q.op_type = "PagedAttention";
  q.activation_type = kDataTypeBFloat16;
  q.head_dim = 128;
  q.features = KvFormatBuildFeatures{/*cuda_fp8_kv=*/false, /*cuda_int4_kv=*/false};
  for (const char* preset : {"fp8_token_head", "nvfp4_g16", "k8v4"}) {
    SCOPED_TRACE(preset);
    ASSERT_TRUE(ResolveKvPreset(preset, q.pair));
    q.registered_eps = {"CUDAExecutionProvider"};
    EXPECT_FALSE(CheckKvFormatCapabilities(q).supported);
    q.registered_eps = {"CudaPluginExecutionProvider"};
    q.plugin_features = KvFormatBuildFeatures{/*cuda_fp8_kv=*/true, /*cuda_int4_kv=*/true};
    const auto res = CheckKvFormatCapabilities(q);
    EXPECT_TRUE(res.supported) << res.reason;
    q.plugin_features = KvFormatBuildFeatures{/*cuda_fp8_kv=*/false, /*cuda_int4_kv=*/false};
    EXPECT_FALSE(CheckKvFormatCapabilities(q).supported);
  }
}

TEST(KvCacheFormatCapsTest, PluginFeaturesFromKernelRegistry) {
  auto make_registry = [](std::vector<MLDataType> cache_types, bool legacy = false, bool cptc = false) {
    auto registry = std::make_unique<KernelRegistry>();
    KernelDefBuilder builder;
    builder.SetName("PagedAttention").SetDomain(kMSDomain).SinceVersion(1).Provider(kCudaExecutionProvider);
    if (legacy) {
      builder.TypeConstraint("T_CACHE", cache_types);
    } else {
      builder.TypeConstraint("T_CACHE_K", cache_types).TypeConstraint("T_CACHE_V", cache_types);
    }
    if (cptc) {
      builder.InputMemoryType(OrtMemTypeCPUInput, kPagedCptcCacheGenerationInput);
    }
    KernelCreateInfo info(builder.Build(),
                          [](FuncManager&, const OpKernelInfo&, std::unique_ptr<OpKernel>&) { return Status::OK(); });
    ORT_THROW_IF_ERROR(registry->Register(std::move(info)));
    return registry;
  };
  const auto fp16_only = KvFormatBuildFeaturesFromKernelRegistry(
      *make_registry({DataTypeImpl::GetTensorType<MLFloat16>(), DataTypeImpl::GetTensorType<int8_t>()}));
  EXPECT_TRUE(fp16_only.runtime_kv_formats);
  EXPECT_FALSE(fp16_only.cuda_fp8_kv);
  EXPECT_FALSE(fp16_only.cuda_int4_kv);
  const auto int4 = KvFormatBuildFeaturesFromKernelRegistry(*make_registry({DataTypeImpl::GetTensorType<uint8_t>()}));
  EXPECT_FALSE(int4.cuda_fp8_kv);
  EXPECT_TRUE(int4.cuda_int4_kv);
  const auto cptc = KvFormatBuildFeaturesFromKernelRegistry(
      *make_registry({DataTypeImpl::GetTensorType<uint8_t>()}, /*legacy=*/false, /*cptc=*/true));
  // No PagedAttention kernel to inspect: leave validation to the plugin's kernels.
  const auto unknown = KvFormatBuildFeaturesFromKernelRegistry(KernelRegistry());
  EXPECT_TRUE(unknown.runtime_kv_formats);
  EXPECT_TRUE(unknown.cuda_fp8_kv);
  EXPECT_TRUE(unknown.cuda_int4_kv);

  // A plugin built before the K/V split registers the symmetric T_CACHE constraint; its kernels ignore the format
  // attributes and host-tier inputs, so no rewrite may target it, not even a native-format host-tiering one.
  const auto legacy = KvFormatBuildFeaturesFromKernelRegistry(
      *make_registry({DataTypeImpl::GetTensorType<MLFloat16>(), DataTypeImpl::GetTensorType<uint8_t>()}, true));
  EXPECT_FALSE(legacy.runtime_kv_formats);
  KvFormatCapsQuery q;
  q.op_type = "PagedAttention";
  q.activation_type = kDataTypeFloat16;
  q.head_dim = 128;
  q.registered_eps = {"CudaPluginExecutionProvider"};
  q.plugin_features = legacy;
  q.tiered = true;
  const auto res = CheckKvFormatCapabilities(q);
  EXPECT_FALSE(res.supported);
  EXPECT_NE(res.reason.find("predates"), std::string::npos) << res.reason;

  ASSERT_TRUE(ResolveKvPreset("k4v2_cptc", q.pair));
  q.tiered = false;
  for (const char* op : {"PagedAttention", "DynamicSparseAttention"}) {
    SCOPED_TRACE(op);
    q.op_type = op;
    for (auto features : {int4, unknown}) {
      q.plugin_features = features;
      const auto unsupported = CheckKvFormatCapabilities(q);
      EXPECT_FALSE(unsupported.supported);
      EXPECT_NE(unsupported.reason.find("does not advertise SealKV CPTC"), std::string::npos);
    }
    q.plugin_features = cptc;
    const auto supported = CheckKvFormatCapabilities(q);
    EXPECT_TRUE(supported.supported) << supported.reason;
  }
}

TEST(KvCacheFormatTest, ShorthandWordsMeanTheSameEverywhere) {
  // "int8" is never the int8_g64 preset: preset key, per-side key, and pair parser agree.
  KvCacheFormatPair as_pair;
  std::string err;
  ASSERT_TRUE(ParseKvFormatPair("int8", as_pair, err)) << err;
  KvFormat as_side;
  ASSERT_TRUE(ParseKvFormat("int8", as_side, err)) << err;
  EXPECT_EQ(as_pair.k, as_side);
  EXPECT_EQ(as_pair.v, as_side);
  EXPECT_EQ(as_side.scale.granularity, KvQuantGranularity::kPerTokenHead);
  KvCacheFormatPair unused;
  EXPECT_FALSE(ResolveKvPreset("int8", unused));
  EXPECT_FALSE(ResolveKvPreset("fp8", unused));
  EXPECT_FALSE(ResolveKvPreset("nvfp4", unused));

  // A granularity override selects the scale dtype of the implemented codec.
  KvFormat f;
  ASSERT_TRUE(ParseKvFormat("fp8", f, err, "per_token_head")) << err;
  EXPECT_EQ(ClassifyKvSideCodec(f, kDataTypeBFloat16).kind, KvSideCodecKind::kFp8PerTokenHeadFp16);
  ASSERT_TRUE(ParseKvFormat("int8", f, err, "per_group:64")) << err;
  EXPECT_EQ(ClassifyKvSideCodec(f, kDataTypeBFloat16).kind, KvSideCodecKind::kInt8G64Fp16);

  // The same holds when the shorthand comes from the preset key and only a granularity key is set.
  for (const auto& [preset, granularity, kind] :
       {std::tuple{"fp8", "per_token_head", KvSideCodecKind::kFp8PerTokenHeadFp16},
        std::tuple{"int8", "per_group:64", KvSideCodecKind::kInt8G64Fp16},
        std::tuple{"int8_g64", "per_token_head", KvSideCodecKind::kInt8PerTokenHeadFp32}}) {
    SCOPED_TRACE(std::string(preset) + " + " + granularity);
    ConfigOptions opts;
    ASSERT_STATUS_OK(opts.AddConfigEntry(kOrtSessionOptionsKvCachePreset, preset));
    ASSERT_STATUS_OK(opts.AddConfigEntry(kOrtSessionOptionsKvCacheGranularityK, granularity));
    KvCacheLayoutConfig cfg;
    ASSERT_STATUS_OK(ParseKvCacheLayoutConfig(opts, cfg));
    EXPECT_EQ(ClassifyKvSideCodec(cfg.global_pair.k, kDataTypeBFloat16).kind, kind);
  }
}

TEST(KvCacheFormatTest, PresetAliases) {
  const char* aliases[][2] = {
      {"fp8k_nvfp4v", "k8v4"},
      {"sealkv_k4v4", "k4v4_cptc"},
      {"sealkv_k4v2", "k4v2_cptc"},
      {"sealkv_k2v2", "k2v2_cptc"}};
  for (const auto& names : aliases) {
    SCOPED_TRACE(names[0]);
    KvCacheFormatPair alias, canonical;
    ASSERT_TRUE(ResolveKvPreset(names[0], alias));
    ASSERT_TRUE(ResolveKvPreset(names[1], canonical));
    EXPECT_EQ(alias, canonical);
  }
  // Verify k2v2_cptc symmetric 2-bit canonical round-trip and block-structured side-plane layout at head_dim=256.
  {
    KvCacheFormatPair cptc22;
    ASSERT_TRUE(ResolveKvPreset("k2v2_cptc", cptc22));
    ASSERT_TRUE(cptc22.window.has_value());
    const std::string pair_s = KvFormatPairToString(cptc22);
    KvCacheFormatPair parsed_pair;
    std::string err;
    ASSERT_TRUE(ParseKvFormatPair(pair_s, parsed_pair, err)) << err;
    EXPECT_EQ(parsed_pair, cptc22);
    const auto k_lay = cptc22.k.Layout(256, kDataTypeBFloat16);
    const auto v_lay = cptc22.v.Layout(256, kDataTypeBFloat16);
    EXPECT_EQ(k_lay.data_type, kDataTypeUint8);
    EXPECT_EQ(k_lay.data_extent, 64);
    EXPECT_EQ(k_lay.side_type, kDataTypeUint8);
    EXPECT_EQ(k_lay.side_extent, 12);
    EXPECT_EQ(k_lay.PhysicalBytes(), 76U);
    EXPECT_EQ(v_lay.data_type, kDataTypeUint8);
    EXPECT_EQ(v_lay.data_extent, 64);
    EXPECT_EQ(v_lay.side_type, kDataTypeUint8);
    EXPECT_EQ(v_lay.side_extent, 12);
    EXPECT_EQ(v_lay.PhysicalBytes(), 76U);
  }
  // Verify k4v2_cptc asymmetric canonical round-trip and block-structured side-plane layout at head_dim=256.
  {
    KvCacheFormatPair cptc2;
    ASSERT_TRUE(ResolveKvPreset("k4v2_cptc", cptc2));
    ASSERT_TRUE(cptc2.window.has_value());
    const std::string pair_s = KvFormatPairToString(cptc2);
    KvCacheFormatPair parsed_pair;
    std::string err;
    ASSERT_TRUE(ParseKvFormatPair(pair_s, parsed_pair, err)) << err;
    EXPECT_EQ(parsed_pair, cptc2);
    const auto k_lay = cptc2.k.Layout(256, kDataTypeBFloat16);
    const auto v_lay = cptc2.v.Layout(256, kDataTypeBFloat16);
    EXPECT_EQ(k_lay.data_extent, 128);
    EXPECT_EQ(k_lay.side_extent, 12);
    EXPECT_EQ(v_lay.data_type, kDataTypeUint8);
    EXPECT_EQ(v_lay.data_extent, 64);
    EXPECT_EQ(v_lay.side_type, kDataTypeUint8);
    EXPECT_EQ(v_lay.side_extent, 12);
    EXPECT_EQ(v_lay.PhysicalBytes(), 76U);
  }
  // Verify k4v4_cptc canonical round-trip and block-structured side-plane layout at head_dim=256.
  {
    KvCacheFormatPair cptc;
    ASSERT_TRUE(ResolveKvPreset("k4v4_cptc", cptc));
    ASSERT_TRUE(cptc.window.has_value());
    EXPECT_EQ(cptc.window->sink_tokens, 128);
    EXPECT_EQ(cptc.window->ring_tokens, 256);
    EXPECT_EQ(cptc.window->read_distance, 224);
    const std::string pair_s = KvFormatPairToString(cptc);
    KvCacheFormatPair parsed_pair;
    std::string err;
    ASSERT_TRUE(ParseKvFormatPair(pair_s, parsed_pair, err)) << err;
    EXPECT_EQ(parsed_pair, cptc);
    const auto lay256 = cptc.k.Layout(256, kDataTypeBFloat16);
    EXPECT_EQ(lay256.data_type, kDataTypeUint8);
    EXPECT_EQ(lay256.data_extent, 128);
    EXPECT_EQ(lay256.side_type, kDataTypeUint8);
    EXPECT_EQ(lay256.side_extent, 12);
    EXPECT_EQ(lay256.PhysicalBytes(), 140u);
  }
  for (const char* removed : {"bf16_bf16", "fp8keynvfp4value", "q4keyvq2value", "vq2", "k4v2",
                              "q4k_vq2v", "bf16p", "bf16packed", "fp8_row", "fp8e4m3row256",
                              "int8group64", "nvfp4group16", "fp8_token", "int8_token",
                              "int4_token"}) {
    SCOPED_TRACE(removed);
    KvCacheFormatPair unused;
    EXPECT_FALSE(ResolveKvPreset(removed, unused));
  }
}

TEST(KvCacheFormatTest, CptcGranularityOverrideKeepsPresetCodecs) {
  for (const char* preset : {"k4v4_cptc", "k4v2_cptc", "k2v2_cptc"}) {
    SCOPED_TRACE(preset);
    ConfigOptions opts;
    ASSERT_STATUS_OK(opts.AddConfigEntry(kOrtSessionOptionsKvCachePreset, preset));
    ASSERT_STATUS_OK(opts.AddConfigEntry(kOrtSessionOptionsKvCacheGranularityK, "per_token_head"));
    ASSERT_STATUS_OK(opts.AddConfigEntry(kOrtSessionOptionsKvCacheGranularityV, "per_token_head"));
    KvCacheLayoutConfig cfg;
    ASSERT_STATUS_OK(ParseKvCacheLayoutConfig(opts, cfg));
    KvCacheFormatPair expected;
    ASSERT_TRUE(ResolveKvPreset(preset, expected));
    EXPECT_EQ(cfg.global_pair.k, expected.k);
    EXPECT_EQ(cfg.global_pair.v, expected.v);
  }
}

TEST(KvCacheFormatTest, ReplacingCptcFormatsClearsOnlyAnInheritedWindow) {
  constexpr const char* kWindow = "128,256,224,kv,bf16";
  for (const char* preset : {"k4v2_cptc", "k=fp16|v=fp16|window=128,256,224,kv,bf16"}) {
    SCOPED_TRACE(preset);
    ConfigOptions opts;
    ASSERT_STATUS_OK(opts.AddConfigEntry(kOrtSessionOptionsKvCachePreset, preset));
    ASSERT_STATUS_OK(opts.AddConfigEntry(kOrtSessionOptionsKvCacheFormatK, "fp16"));
    ASSERT_STATUS_OK(opts.AddConfigEntry(kOrtSessionOptionsKvCacheFormatV, "fp16"));
    KvCacheLayoutConfig cfg;
    ASSERT_STATUS_OK(ParseKvCacheLayoutConfig(opts, cfg));
    EXPECT_EQ(cfg.global_pair.window.has_value(), std::string_view(preset).starts_with("k="));
    ASSERT_STATUS_OK(opts.AddConfigEntry(kOrtSessionOptionsKvCacheWindow, kWindow));
    ASSERT_STATUS_OK(ParseKvCacheLayoutConfig(opts, cfg));
    EXPECT_TRUE(cfg.global_pair.window.has_value());
  }
}

TEST(KvCacheFormatTest, RemovedEncodingsAndWindowsAreRejected) {
  std::string err;
  for (const char* spec : {"scalar_cb;cb=q4_lloyd_max_gauss16_v1", "vector;cb=vq2_d8_p512_sgn7_v1",
                           "codec;elem=bf16;bits=12;side=8",
                           "linear;elem=int8;scale=g64;st=f16;rule=absmax_div_qmax_fp16rne",
                           "linear;elem=fp8e4m3;scale=row;st=f16"}) {
    SCOPED_TRACE(spec);
    KvFormat f;
    EXPECT_FALSE(ParseKvFormat(spec, f, err));
  }
  KvFormat f;
  EXPECT_FALSE(ParseKvFormat("int8", f, err, "per_token"));  // renamed to per_token_head
  // A valid recent-token window parses, but capabilities reject it on non-CPTC formats and PagedAttention.
  KvCacheFormatPair pair;
  ASSERT_TRUE(ParseKvFormatPair("k=fp16|v=fp16|window=64,1024,768,kv,int8", pair, err)) << err;
  ASSERT_TRUE(pair.window.has_value());
  KvFormatCapsQuery q;
  q.op_type = "PagedAttention";
  q.registered_eps = {"CUDAExecutionProvider"};
  q.activation_type = kDataTypeBFloat16;
  q.head_dim = 256;
  q.pair = pair;
  q.features = KvFormatBuildFeatures{true, true};
  EXPECT_FALSE(CheckKvFormatCapabilities(q).supported);
  q.op_type = "DynamicSparseAttention";
  EXPECT_FALSE(CheckKvFormatCapabilities(q).supported);
}

TEST(KvCacheFormatTest, ParseKvWindowValidation) {
  KvRecentWindow w;
  std::string err;

  // Empty spec and malformed fields must fail and populate err.
  EXPECT_FALSE(ParseKvWindow("", w, err));
  EXPECT_FALSE(err.empty());
  err.clear();
  EXPECT_FALSE(ParseKvWindow("128,256,224,kv,", w, err));
  EXPECT_FALSE(err.empty());
  err.clear();
  EXPECT_FALSE(ParseKvWindow("128,256,512,kv,bf16", w, err));  // read_distance > ring_tokens
  EXPECT_FALSE(err.empty());
  err.clear();
  EXPECT_FALSE(ParseKvWindow("128,256,224,junk,bf16", w, err));  // invalid sides token
  EXPECT_FALSE(err.empty());

  // Valid k / v / kv / vk specs round-trip cleanly.
  for (const char* side : {"k", "v", "kv", "vk"}) {
    SCOPED_TRACE(side);
    const std::string spec = std::string("128,256,224,") + side + ",bf16";
    ASSERT_TRUE(ParseKvWindow(spec, w, err)) << err;
    KvRecentWindow w2;
    ASSERT_TRUE(ParseKvWindow(KvWindowToString(w), w2, err)) << err;
    EXPECT_EQ(w2, w);
  }

  // Capabilities reject a rotated/scaled copy_format even when sink/ring/read match SealKV defaults.
  KvCacheFormatPair pair;
  ASSERT_TRUE(ResolveKvPreset("k4v4_cptc", pair));
  ASSERT_TRUE(ParseKvWindow("128,256,224,kv,native;elem=bf16;rot=hd", *pair.window, err)) << err;
  KvFormatCapsQuery q;
  q.op_type = "DynamicSparseAttention";
  q.registered_eps = {"CUDAExecutionProvider"};
  q.activation_type = kDataTypeBFloat16;
  q.head_dim = 256;
  q.pair = pair;
  q.features = KvFormatBuildFeatures{true, true};
  EXPECT_FALSE(CheckKvFormatCapabilities(q).supported);
  q.op_type = "PagedAttention";
  EXPECT_FALSE(CheckKvFormatCapabilities(q).supported);
}

#if !defined(DISABLE_CONTRIB_OPS)
TEST(KvCacheLayoutTransformerTest, WindowOnlyOptionIsValidated) {
  auto model = BuildDynamicSparseAttentionTestModel(16, 2, 256, 64, 8);
  bool modified = false;
  const auto st = ApplyKvLayout(
      model->MainGraph(),
      {{kOrtSessionOptionsKvCacheWindow, "128,256,224,kv,bf16"}, {kOrtSessionOptionsKvCacheStrict, "1"}},
      modified);
  ASSERT_FALSE(st.IsOK());
  EXPECT_EQ(st.Code(), common::NOT_IMPLEMENTED) << st.ErrorMessage();
  EXPECT_FALSE(modified);
}

TEST(KvCacheLayoutTransformerTest, RewritesDynamicSparseAttentionForSealKvCptc) {
  for (const auto& [preset, expected_k_extent, expected_v_extent] :
       std::vector<std::tuple<const char*, int64_t, int64_t>>{
           {"k4v4_cptc", 128, 128}, {"k4v2_cptc", 128, 64}, {"k2v2_cptc", 64, 64}}) {
    SCOPED_TRACE(preset);
    auto model = BuildDynamicSparseAttentionTestModel(16, 2, 256, 64, 8);
    Graph& g = model->MainGraph();
    bool modified = false;
    ASSERT_STATUS_OK(ApplyKvLayout(g, {{kOrtSessionOptionsKvCachePreset, preset}}, modified));
    ASSERT_TRUE(modified);

    const Node* dsa = FindOp(g, "DynamicSparseAttention");
    ASSERT_NE(dsa, nullptr);
    ASSERT_GE(dsa->InputDefs().size(), 20U);
    ASSERT_GE(dsa->OutputDefs().size(), 6U);
    const NodeArg* pk = dsa->InputDefs()[3];
    const NodeArg* pv = dsa->InputDefs()[4];
    const NodeArg* ks = dsa->InputDefs()[18];
    const NodeArg* vs = dsa->InputDefs()[19];
    ASSERT_TRUE(pk->Exists() && pv->Exists() && ks->Exists() && vs->Exists());
    EXPECT_EQ(pk->TypeAsProto()->tensor_type().elem_type(), ONNX_NAMESPACE::TensorProto_DataType_UINT8);
    EXPECT_EQ(pv->TypeAsProto()->tensor_type().elem_type(), ONNX_NAMESPACE::TensorProto_DataType_UINT8);
    EXPECT_EQ(ks->TypeAsProto()->tensor_type().elem_type(), ONNX_NAMESPACE::TensorProto_DataType_UINT8);
    EXPECT_EQ(vs->TypeAsProto()->tensor_type().elem_type(), ONNX_NAMESPACE::TensorProto_DataType_UINT8);
    EXPECT_EQ(pk->Shape()->dim(3).dim_value(), expected_k_extent);
    EXPECT_EQ(pv->Shape()->dim(3).dim_value(), expected_v_extent);
    EXPECT_EQ(ks->Shape()->dim(3).dim_value(), 12);
    EXPECT_EQ(vs->Shape()->dim(3).dim_value(), 12);
    EXPECT_TRUE(dsa->OutputDefs()[4]->Exists());
    EXPECT_TRUE(dsa->OutputDefs()[5]->Exists());
  }
}

TEST(KvCacheLayoutTransformerTest, SealKvDsaRequiresPresentCacheOutputs) {
  for (const char* strict : {"0", "1"}) {
    SCOPED_TRACE(strict);
    auto model = BuildDynamicSparseAttentionTestModel(16, 2, 256, 64, 8, /*present_outputs=*/false);
    bool modified = false;
    const auto status = ApplyKvLayout(
        model->MainGraph(),
        {{kOrtSessionOptionsKvCachePreset, "k4v4_cptc"}, {kOrtSessionOptionsKvCacheStrict, strict}},
        modified);
    if (strict[0] == '1') {
      EXPECT_EQ(status.Code(), common::NOT_IMPLEMENTED) << status.ErrorMessage();
      EXPECT_NE(status.ErrorMessage().find("requires both present-cache outputs"), std::string::npos);
    } else {
      ASSERT_STATUS_OK(status);
    }
    EXPECT_FALSE(modified);
    const Node* dsa = FindOp(model->MainGraph(), "DynamicSparseAttention");
    ASSERT_NE(dsa, nullptr);
    EXPECT_EQ(dsa->InputDefs()[3]->TypeAsProto()->tensor_type().elem_type(), kDataTypeBFloat16);
  }
}

TEST(KvCacheLayoutTransformerTest, SealKvDoesNotRewriteForPreCptcCudaPlugin) {
  for (const char* strict : {"0", "1"}) {
    SCOPED_TRACE(strict);
    auto model = BuildPagedAttentionTestModel(ONNX_NAMESPACE::TensorProto_DataType_BFLOAT16, 8, 2, 256, 16);
    bool modified = false;
    const auto status = ApplyKvLayout(
        model->MainGraph(),
        {{kOrtSessionOptionsKvCachePreset, "k4v2_cptc"}, {kOrtSessionOptionsKvCacheStrict, strict}},
        modified, {"CudaPluginExecutionProvider"},
        KvFormatBuildFeatures{/*cuda_fp8_kv=*/false, /*cuda_int4_kv=*/true});
    if (strict[0] == '1') {
      EXPECT_EQ(status.Code(), common::NOT_IMPLEMENTED) << status.ErrorMessage();
      EXPECT_NE(status.ErrorMessage().find("does not advertise SealKV CPTC"), std::string::npos);
    } else {
      ASSERT_STATUS_OK(status);
    }
    EXPECT_FALSE(modified);
    const Node* paged = FindOp(model->MainGraph(), "PagedAttention");
    ASSERT_NE(paged, nullptr);
    EXPECT_EQ(paged->InputDefs()[3]->TypeAsProto()->tensor_type().elem_type(), kDataTypeBFloat16);
  }
}

TEST(KvCacheLayoutTransformerTest, RewritesPagedAttentionForSealKvCptcAndValidatesConstraints) {
  for (const auto& [preset, expected_k_extent, expected_v_extent] :
       std::vector<std::tuple<const char*, int64_t, int64_t>>{
           {"k4v4_cptc", 128, 128}, {"k4v2_cptc", 128, 64}, {"k2v2_cptc", 64, 64}}) {
    SCOPED_TRACE(preset);
    auto model = BuildPagedAttentionTestModel(ONNX_NAMESPACE::TensorProto_DataType_BFLOAT16, 8, 2, 256, 16);
    Graph& g = model->MainGraph();
    bool modified = false;
    ASSERT_STATUS_OK(ApplyKvLayout(g, {{kOrtSessionOptionsKvCachePreset, preset}}, modified));
    ASSERT_TRUE(modified);

    const Node* pa = FindOp(g, "PagedAttention");
    ASSERT_NE(pa, nullptr);
    ASSERT_GE(pa->InputDefs().size(), 16U);
    ASSERT_GE(pa->OutputDefs().size(), 5U);
    const NodeArg* pk = pa->InputDefs()[3];
    const NodeArg* pv = pa->InputDefs()[4];
    const NodeArg* ks = pa->InputDefs()[14];
    const NodeArg* vs = pa->InputDefs()[15];
    ASSERT_TRUE(pk->Exists() && pv->Exists() && ks->Exists() && vs->Exists());
    EXPECT_EQ(pk->TypeAsProto()->tensor_type().elem_type(), ONNX_NAMESPACE::TensorProto_DataType_UINT8);
    EXPECT_EQ(pv->TypeAsProto()->tensor_type().elem_type(), ONNX_NAMESPACE::TensorProto_DataType_UINT8);
    EXPECT_EQ(ks->TypeAsProto()->tensor_type().elem_type(), ONNX_NAMESPACE::TensorProto_DataType_UINT8);
    EXPECT_EQ(vs->TypeAsProto()->tensor_type().elem_type(), ONNX_NAMESPACE::TensorProto_DataType_UINT8);
    EXPECT_EQ(pk->Shape()->dim(3).dim_value(), expected_k_extent);
    EXPECT_EQ(pv->Shape()->dim(3).dim_value(), expected_v_extent);
    EXPECT_EQ(ks->Shape()->dim(3).dim_value(), 12);
    EXPECT_EQ(vs->Shape()->dim(3).dim_value(), 12);
    EXPECT_TRUE(pa->OutputDefs()[3]->Exists());
    EXPECT_TRUE(pa->OutputDefs()[4]->Exists());
  }

  // Reject non-multiple-of-16 block_size and slot_mapping for PagedAttention CPTC.
  {
    auto model = BuildPagedAttentionTestModel(ONNX_NAMESPACE::TensorProto_DataType_BFLOAT16, 8, 2, 128, /*block_size=*/8);
    bool modified = false;
    const auto st = ApplyKvLayout(model->MainGraph(), {{kOrtSessionOptionsKvCachePreset, "k4v4_cptc"}}, modified);
    ASSERT_FALSE(st.IsOK());
    EXPECT_EQ(st.Code(), common::NOT_IMPLEMENTED) << st.ErrorMessage();
    EXPECT_FALSE(modified);
  }
  {
    auto model = BuildPagedAttentionTestModel(ONNX_NAMESPACE::TensorProto_DataType_BFLOAT16, 8, 2, 128, 16);
    AttachNodeInput(model->MainGraph(), "PagedAttention", 10, "slot_mapping",
                    MakeTp(ONNX_NAMESPACE::TensorProto_DataType_INT32, {-1}, {"num_tokens"}));
    bool modified = false;
    const auto st = ApplyKvLayout(model->MainGraph(), {{kOrtSessionOptionsKvCachePreset, "k2v2_cptc"}}, modified);
    ASSERT_FALSE(st.IsOK());
    EXPECT_EQ(st.Code(), common::NOT_IMPLEMENTED) << st.ErrorMessage();
    EXPECT_FALSE(modified);
  }
}

TEST(KvCacheLayoutTransformerTest, UnsupportedFormatFailsWithNotImplemented) {
  auto model = BuildPagedAttentionTestModel(ONNX_NAMESPACE::TensorProto_DataType_BFLOAT16, 8, 2, 256);
  ConfigOptions opts;
  ASSERT_STATUS_OK(opts.AddConfigEntry(kOrtSessionOptionsKvCachePreset, "fp8e5m2"));
  KvCacheLayoutConfig cfg;
  ASSERT_STATUS_OK(ParseKvCacheLayoutConfig(opts, cfg));
  KvCacheLayoutTransformer xf(cfg, {"CUDAExecutionProvider"}, KvFormatBuildFeatures{true, true});
  bool modified = false;
  const auto st = xf.Apply(model->MainGraph(), modified, logging::LoggingManager::DefaultLogger());
  ASSERT_FALSE(st.IsOK());
  EXPECT_EQ(st.Code(), common::NOT_IMPLEMENTED) << st.ErrorMessage();
}

TEST(KvCacheLayoutTransformerTest, PerLayerKeyAcceptsCanonicalSpecsWithSemicolons) {
  auto model = BuildPagedAttentionTestModel(ONNX_NAMESPACE::TensorProto_DataType_BFLOAT16, 8, 2, 128);
  ConfigOptions opts;
  ASSERT_STATUS_OK(opts.AddConfigEntry(
      (std::string(kOrtSessionOptionsKvCacheLayerFormatPrefix) + "past_key_values.0.key").c_str(),
      "k=linear;elem=int8;scale=g64;st=f16;rot=hd|v=linear;elem=int8;scale=g64;st=f16"));
  ASSERT_TRUE(HasKvCacheLayoutConfig(opts));
  KvCacheLayoutConfig cfg;
  ASSERT_STATUS_OK(ParseKvCacheLayoutConfig(opts, cfg));
  ASSERT_EQ(cfg.layer_overrides.count("past_key_values.0.key"), 1U);
  KvCacheLayoutTransformer xf(cfg, {"CUDAExecutionProvider"}, KvFormatBuildFeatures{true, true});
  bool modified = false;
  ASSERT_STATUS_OK(xf.Apply(model->MainGraph(), modified, logging::LoggingManager::DefaultLogger()));
  ASSERT_TRUE(modified);
  const Node* pa = FindOp(model->MainGraph(), "PagedAttention");
  ASSERT_NE(pa, nullptr);
  EXPECT_EQ(pa->InputDefs()[3]->TypeAsProto()->tensor_type().elem_type(), ONNX_NAMESPACE::TensorProto_DataType_INT8);
  EXPECT_EQ(pa->InputDefs()[14]->Name(), "past_key_values.0.key_side");
  EXPECT_EQ(pa->InputDefs()[14]->Shape()->dim(3).dim_value(), 2);  // 128 / 64 fp16 group scales
}

TEST(KvCacheLayoutTransformerTest, FormatPlusStreamingWiresHostSidePlanes) {
  auto model = BuildPagedAttentionTestModel(ONNX_NAMESPACE::TensorProto_DataType_BFLOAT16, 8, 2, 256);
  ConfigOptions opts;
  ASSERT_STATUS_OK(opts.AddConfigEntry(kOrtSessionOptionsKvCachePreset, "k8v4"));
  ASSERT_STATUS_OK(opts.AddConfigEntry(kOrtSessionOptionsKvCacheStreamedInputs, "past_key_values.0.key"));
  KvCacheLayoutConfig cfg;
  ASSERT_STATUS_OK(ParseKvCacheLayoutConfig(opts, cfg));
  KvCacheLayoutTransformer xf(cfg, {"CUDAExecutionProvider"}, KvFormatBuildFeatures{true, true});
  bool modified = false;
  ASSERT_STATUS_OK(xf.Apply(model->MainGraph(), modified, logging::LoggingManager::DefaultLogger()));
  const Node* pa = FindOp(model->MainGraph(), "PagedAttention");
  ASSERT_NE(pa, nullptr);
  ASSERT_GT(pa->InputDefs().size(), 27U);
  EXPECT_FALSE(pa->InputDefs()[23]->Exists());  // tree_parent_ids stays unset
  EXPECT_EQ(pa->InputDefs()[24]->Name(), "past_key_values.0.key_host");
  EXPECT_EQ(pa->InputDefs()[25]->Name(), "past_key_values.0.value_host");
  ASSERT_TRUE(pa->InputDefs()[26]->Exists());
  ASSERT_TRUE(pa->InputDefs()[27]->Exists());
  EXPECT_EQ(pa->InputDefs()[26]->Name(), "past_key_values.0.key_side_host");
  EXPECT_EQ(pa->InputDefs()[27]->Name(), "past_key_values.0.value_side_host");
  EXPECT_EQ(pa->InputDefs()[27]->TypeAsProto()->tensor_type().elem_type(), ONNX_NAMESPACE::TensorProto_DataType_UINT8);
  bool found = false;
  for (const auto* in : model->MainGraph().GetInputs()) {
    found = found || in->Name() == "past_key_values.0.value_side_host";
  }
  EXPECT_TRUE(found);
}

TEST(KvCacheLayoutTransformerTest, RewritingQuantizedToNativeClearsStaleScales) {
  auto model = BuildPagedAttentionTestModel(ONNX_NAMESPACE::TensorProto_DataType_BFLOAT16, 8, 2, 128);
  Graph& g = model->MainGraph();

  // First rewrite to k8v4 (attaches dynamic scale inputs 14/15 and side outputs 3/4).
  {
    ConfigOptions opts;
    ASSERT_STATUS_OK(opts.AddConfigEntry(kOrtSessionOptionsKvCachePreset, "k8v4"));
    KvCacheLayoutConfig cfg;
    ASSERT_STATUS_OK(ParseKvCacheLayoutConfig(opts, cfg));
    KvCacheLayoutTransformer xf(cfg, {"CUDAExecutionProvider"}, KvFormatBuildFeatures{true, true});
    bool modified = false;
    ASSERT_STATUS_OK(xf.Apply(g, modified, logging::LoggingManager::DefaultLogger()));
    ASSERT_TRUE(modified);
  }
  const Node* pa = FindOp(g, "PagedAttention");
  ASSERT_NE(pa, nullptr);
  ASSERT_GT(pa->InputDefs().size(), 15U);
  ASSERT_TRUE(pa->InputDefs()[14]->Exists());
  ASSERT_TRUE(pa->InputDefs()[15]->Exists());
  ASSERT_GT(pa->OutputDefs().size(), 4U);
  ASSERT_TRUE(pa->OutputDefs()[3]->Exists());
  ASSERT_TRUE(pa->OutputDefs()[4]->Exists());

  // Rewriting back to native fp16 must clear stale scale inputs and side outputs.
  {
    ConfigOptions opts;
    ASSERT_STATUS_OK(opts.AddConfigEntry(kOrtSessionOptionsKvCachePreset, "fp16"));
    KvCacheLayoutConfig cfg;
    ASSERT_STATUS_OK(ParseKvCacheLayoutConfig(opts, cfg));
    KvCacheLayoutTransformer xf(cfg, {"CUDAExecutionProvider"}, KvFormatBuildFeatures{true, true});
    bool modified = false;
    ASSERT_STATUS_OK(xf.Apply(g, modified, logging::LoggingManager::DefaultLogger()));
    ASSERT_TRUE(modified);
  }
  pa = FindOp(g, "PagedAttention");
  ASSERT_NE(pa, nullptr);
  EXPECT_FALSE(pa->InputDefs()[14]->Exists());
  EXPECT_FALSE(pa->InputDefs()[15]->Exists());
  EXPECT_FALSE(pa->OutputDefs()[3]->Exists());
  EXPECT_FALSE(pa->OutputDefs()[4]->Exists());
  EXPECT_EQ(pa->InputDefs()[3]->TypeAsProto()->tensor_type().elem_type(),
            ONNX_NAMESPACE::TensorProto_DataType_FLOAT16);
  EXPECT_EQ(pa->InputDefs()[4]->TypeAsProto()->tensor_type().elem_type(),
            ONNX_NAMESPACE::TensorProto_DataType_FLOAT16);
  EXPECT_EQ(pa->InputDefs()[3]->Shape()->dim(3).dim_value(), 128);
  EXPECT_EQ(pa->InputDefs()[4]->Shape()->dim(3).dim_value(), 128);  // unpacked again from NVFP4's 64
  // Cleared; Resolve() may add back the schema default (0 = unused).
  const auto group_size_it = pa->GetAttributes().find("v_quant_group_size");
  EXPECT_TRUE(group_size_it == pa->GetAttributes().end() || group_size_it->second.i() == 0);
  // The side planes are no longer graph inputs or outputs.
  for (const auto* in : g.GetInputs()) {
    EXPECT_EQ(in->Name().find("_side"), std::string::npos) << in->Name();
  }
  for (const auto* out : g.GetOutputs()) {
    EXPECT_EQ(out->Name().find("_side"), std::string::npos) << out->Name();
  }

  // And quantized again: the side planes come back with the new format's types.
  bool modified = false;
  ASSERT_STATUS_OK(ApplyKvLayout(g, {{kOrtSessionOptionsKvCachePreset, "int8_g64"}}, modified));
  ASSERT_TRUE(modified);
  pa = FindOp(g, "PagedAttention");
  EXPECT_EQ(pa->InputDefs()[14]->Name(), "past_key_values.0.key_side");
  EXPECT_EQ(pa->InputDefs()[15]->TypeAsProto()->tensor_type().elem_type(),
            ONNX_NAMESPACE::TensorProto_DataType_FLOAT16);
  EXPECT_EQ(pa->InputDefs()[15]->Shape()->dim(3).dim_value(), 2);
  EXPECT_EQ(pa->OutputDefs()[4]->Name(), "present.0.value_side");
}

TEST(KvCacheLayoutTransformerTest, Int8PerChannelGraphTransformsToOtherFormatsAndRejectsUncalibrated) {
  auto build_int8_per_channel_model = [](bool use_side_name = false) {
    auto model = BuildPagedAttentionTestModel(ONNX_NAMESPACE::TensorProto_DataType_BFLOAT16, 8, 2, 128);
    Graph& g = model->MainGraph();
    Node* pa = nullptr;
    for (auto& n : g.Nodes()) {
      if (n.OpType() == "PagedAttention") {
        pa = &n;
        break;
      }
    }
    ORT_ENFORCE(pa != nullptr);

    auto retype_int8 = [&](NodeArg& arg) {
      ONNX_NAMESPACE::TypeProto tp = *arg.TypeAsProto();
      tp.mutable_tensor_type()->set_elem_type(ONNX_NAMESPACE::TensorProto_DataType_INT8);
      ORT_ENFORCE(arg.UpdateTypeAndShape(tp, false, true, logging::LoggingManager::DefaultLogger()).IsOK());
    };
    retype_int8(*pa->MutableInputDefs()[3]);
    retype_int8(*pa->MutableInputDefs()[4]);
    retype_int8(*pa->MutableOutputDefs()[1]);
    retype_int8(*pa->MutableOutputDefs()[2]);

    auto add_scale_init = [&](const std::string& name, float val) -> NodeArg& {
      ONNX_NAMESPACE::TensorProto init;
      init.set_name(name);
      init.set_data_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT);
      init.add_dims(2);
      init.add_dims(1);
      init.add_dims(128);
      std::vector<float> vals(256, val);
      init.mutable_raw_data()->assign(reinterpret_cast<const char*>(vals.data()), vals.size() * sizeof(float));
      g.AddInitializedTensor(init);
      ONNX_NAMESPACE::TypeProto tp;
      auto* tt = tp.mutable_tensor_type();
      tt->set_elem_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT);
      tt->mutable_shape()->add_dim()->set_dim_value(2);
      tt->mutable_shape()->add_dim()->set_dim_value(1);
      tt->mutable_shape()->add_dim()->set_dim_value(128);
      return g.GetOrCreateNodeArg(name, &tp);
    };

    NodeArg& empty_arg = g.GetOrCreateNodeArg("", nullptr);
    while (pa->MutableInputDefs().size() < 16) {
      pa->MutableInputDefs().push_back(&empty_arg);
      pa->MutableInputArgsCount().push_back(1);
    }
    pa->MutableInputDefs()[14] = &add_scale_init(use_side_name ? "past_key_values.0.key_side" : "calib_k_scale_0", 0.25f);
    pa->MutableInputDefs()[15] = &add_scale_init("calib_v_scale_0", 0.5f);
    pa->AddAttribute("k_quant_type", std::string("PER_CHANNEL"));
    pa->AddAttribute("v_quant_type", std::string("PER_CHANNEL"));
    ORT_ENFORCE(g.Resolve().IsOK());
    return model;
  };

  // 1. Calibrated INT8 per-channel graph -> FP16 clears scale inputs and drops unused scale initializers.
  {
    auto model = build_int8_per_channel_model();
    Graph& g = model->MainGraph();
    bool modified = false;
    ASSERT_STATUS_OK(ApplyKvLayout(g, {{kOrtSessionOptionsKvCachePreset, "fp16"}}, modified));
    ASSERT_TRUE(modified);
    const Node* pa = FindOp(g, "PagedAttention");
    ASSERT_NE(pa, nullptr);
    EXPECT_EQ(pa->InputDefs()[3]->TypeAsProto()->tensor_type().elem_type(),
              ONNX_NAMESPACE::TensorProto_DataType_FLOAT16);
    EXPECT_EQ(pa->InputDefs()[4]->TypeAsProto()->tensor_type().elem_type(),
              ONNX_NAMESPACE::TensorProto_DataType_FLOAT16);
    EXPECT_FALSE(pa->InputDefs()[14]->Exists());
    EXPECT_FALSE(pa->InputDefs()[15]->Exists());
    EXPECT_FALSE(g.IsInitializedTensor("calib_k_scale_0"));
    EXPECT_FALSE(g.IsInitializedTensor("calib_v_scale_0"));
  }

  // 2. Calibrated INT8 per-channel graph -> k8v4 attaches dynamic side planes and drops unused static scales.
  {
    auto model = build_int8_per_channel_model(/*use_side_name=*/true);
    Graph& g = model->MainGraph();
    bool modified = false;
    ASSERT_STATUS_OK(ApplyKvLayout(g, {{kOrtSessionOptionsKvCachePreset, "k8v4"}}, modified));
    ASSERT_TRUE(modified);
    const Node* pa = FindOp(g, "PagedAttention");
    ASSERT_NE(pa, nullptr);
    EXPECT_EQ(pa->InputDefs()[3]->TypeAsProto()->tensor_type().elem_type(),
              ONNX_NAMESPACE::TensorProto_DataType_FLOAT8E4M3FN);
    EXPECT_EQ(pa->InputDefs()[4]->TypeAsProto()->tensor_type().elem_type(),
              ONNX_NAMESPACE::TensorProto_DataType_UINT8);
    EXPECT_NE(pa->InputDefs()[14]->Name(), "past_key_values.0.key_side");
    EXPECT_FALSE(g.IsInitializedTensor(pa->InputDefs()[14]->Name()));
    EXPECT_EQ(pa->InputDefs()[15]->Name(), "past_key_values.0.value_side");
    EXPECT_FALSE(g.IsInitializedTensor("past_key_values.0.key_side"));
    EXPECT_FALSE(g.IsInitializedTensor("calib_v_scale_0"));
  }

  // 3. Explicit int8 per-channel on calibrated INT8 graph preserves in-graph calibrated scale initializers.
  {
    auto model = build_int8_per_channel_model();
    Graph& g = model->MainGraph();
    bool modified = false;
    ASSERT_STATUS_OK(ApplyKvLayout(g, {{kOrtSessionOptionsKvCacheFormatK, "int8"}, {kOrtSessionOptionsKvCacheFormatV, "int8"}, {kOrtSessionOptionsKvCacheGranularityK, "per_channel"}, {kOrtSessionOptionsKvCacheGranularityV, "per_channel"}},
                                   modified));
    ASSERT_TRUE(modified);
    const Node* pa = FindOp(g, "PagedAttention");
    ASSERT_NE(pa, nullptr);
    EXPECT_EQ(pa->InputDefs()[14]->Name(), "calib_k_scale_0");
    EXPECT_EQ(pa->InputDefs()[15]->Name(), "calib_v_scale_0");
    EXPECT_TRUE(g.IsInitializedTensor("calib_k_scale_0"));
    EXPECT_TRUE(g.IsInitializedTensor("calib_v_scale_0"));
  }

  // 4. Calibrated INT8 graph cannot be rewritten to FP8 per-channel (scales are for INT8, not FP8).
  {
    auto model = build_int8_per_channel_model();
    Graph& g = model->MainGraph();
    bool modified = false;
    const Status st = ApplyKvLayout(g, {{kOrtSessionOptionsKvCacheFormatK, "fp8_e4m3"}, {kOrtSessionOptionsKvCacheFormatV, "fp8_e4m3"}, {kOrtSessionOptionsKvCacheGranularityK, "per_channel"}, {kOrtSessionOptionsKvCacheGranularityV, "per_channel"}},
                                    modified);
    EXPECT_EQ(st.Code(), common::INVALID_ARGUMENT) << st.ErrorMessage();
    EXPECT_FALSE(modified);
  }

  // 5. Missing calibration leaves both cache inputs unchanged in either strict mode.
  for (bool strict : {true, false}) {
    auto model = BuildPagedAttentionTestModel(ONNX_NAMESPACE::TensorProto_DataType_BFLOAT16, 8, 2, 128);
    Graph& g = model->MainGraph();
    bool modified = false;
    const Status st = ApplyKvLayout(g, {{kOrtSessionOptionsKvCacheStrict, strict ? "1" : "0"}, {kOrtSessionOptionsKvCacheFormatK, "int8"}, {kOrtSessionOptionsKvCacheFormatV, "int8"}, {kOrtSessionOptionsKvCacheGranularityK, "per_channel"}, {kOrtSessionOptionsKvCacheGranularityV, "per_channel"}},
                                    modified);
    if (strict) {
      EXPECT_EQ(st.Code(), common::INVALID_ARGUMENT) << st.ErrorMessage();
      EXPECT_NE(st.ErrorMessage().find("without calibrated in-graph FP32 scales"), std::string::npos);
    } else {
      ASSERT_STATUS_OK(st);
    }
    EXPECT_FALSE(modified);
    const Node* pa = FindOp(g, "PagedAttention");
    ASSERT_NE(pa, nullptr);
    EXPECT_EQ(pa->InputDefs()[3]->TypeAsProto()->tensor_type().elem_type(),
              ONNX_NAMESPACE::TensorProto_DataType_BFLOAT16);
    EXPECT_EQ(pa->InputDefs()[4]->TypeAsProto()->tensor_type().elem_type(),
              ONNX_NAMESPACE::TensorProto_DataType_BFLOAT16);
  }

  // 6. Uncalibrated graph still allows FP8 per-tensor with default scale 1.0.
  {
    auto model = BuildPagedAttentionTestModel(ONNX_NAMESPACE::TensorProto_DataType_BFLOAT16, 8, 2, 128);
    Graph& g = model->MainGraph();
    bool modified = false;
    ASSERT_STATUS_OK(ApplyKvLayout(g, {{kOrtSessionOptionsKvCachePreset, "fp8_tensor"}}, modified));
    ASSERT_TRUE(modified);
    const Node* pa = FindOp(g, "PagedAttention");
    ASSERT_NE(pa, nullptr);
    EXPECT_EQ(pa->InputDefs()[3]->TypeAsProto()->tensor_type().elem_type(),
              ONNX_NAMESPACE::TensorProto_DataType_FLOAT8E4M3FN);
    EXPECT_TRUE(pa->InputDefs()[14]->Exists());
    EXPECT_TRUE(g.IsInitializedTensor(pa->InputDefs()[14]->Name()));
  }

  // 7. Rewriting only V checks the K format the cache keeps (INT8 per-channel), not the activation type: INT8 K with
  //    FP16 V has no kernel, so strict mode fails and strict=0 leaves the node unchanged.
  for (const bool strict : {true, false}) {
    SCOPED_TRACE(strict ? "strict" : "strict=0");
    auto model = build_int8_per_channel_model();
    Graph& g = model->MainGraph();
    bool modified = false;
    const Status st = ApplyKvLayout(
        g, {{kOrtSessionOptionsKvCacheStrict, strict ? "1" : "0"}, {kOrtSessionOptionsKvCacheFormatV, "fp16"}},
        modified);
    if (strict) {
      EXPECT_EQ(st.Code(), common::NOT_IMPLEMENTED) << st.ErrorMessage();
    } else {
      ASSERT_STATUS_OK(st);
    }
    EXPECT_FALSE(modified);
    const Node* pa = FindOp(g, "PagedAttention");
    ASSERT_NE(pa, nullptr);
    EXPECT_EQ(pa->InputDefs()[4]->TypeAsProto()->tensor_type().elem_type(), ONNX_NAMESPACE::TensorProto_DataType_INT8);
  }
}

// DynamicSparseAttention reads PER_CHANNEL scales as a flat [kv_num_heads * head_size] tensor, so a runtime scale
// with the same element count but a [kv_num_heads, head_size] shape is rejected instead of preserved.
TEST(KvCacheLayoutTransformerTest, DynamicSparseAttentionRequiresFlatPerChannelRuntimeScale) {
  for (const bool flat : {true, false}) {
    SCOPED_TRACE(flat ? "[kv_heads * head_size]" : "[kv_heads, head_size]");
    auto model = BuildDynamicSparseAttentionTestModel(/*heads=*/4, /*kv_heads=*/2, /*head_dim=*/128);
    Graph& g = model->MainGraph();
    Node* dsa = nullptr;
    for (auto& n : g.Nodes()) {
      if (n.OpType() == "DynamicSparseAttention") dsa = &n;
    }
    ASSERT_NE(dsa, nullptr);
    for (NodeArg* arg : {dsa->MutableInputDefs()[3], dsa->MutableInputDefs()[4], dsa->MutableOutputDefs()[1],
                         dsa->MutableOutputDefs()[2]}) {
      ONNX_NAMESPACE::TypeProto tp = *arg->TypeAsProto();
      tp.mutable_tensor_type()->set_elem_type(ONNX_NAMESPACE::TensorProto_DataType_INT8);
      ASSERT_STATUS_OK(arg->UpdateTypeAndShape(tp, false, true, logging::LoggingManager::DefaultLogger()));
    }
    const auto scale_tp = flat ? MakeTp(ONNX_NAMESPACE::TensorProto_DataType_FLOAT, {256})
                               : MakeTp(ONNX_NAMESPACE::TensorProto_DataType_FLOAT, {2, 128});
    auto& k_scale = g.GetOrCreateNodeArg("k_scale", &scale_tp);
    auto& v_scale = g.GetOrCreateNodeArg("v_scale", &scale_tp);
    auto& empty = g.GetOrCreateNodeArg("", nullptr);
    while (dsa->MutableInputDefs().size() < 20) {
      dsa->MutableInputDefs().push_back(&empty);
      dsa->MutableInputArgsCount().push_back(1);
    }
    dsa->MutableInputDefs()[18] = &k_scale;
    dsa->MutableInputDefs()[19] = &v_scale;
    std::vector<const NodeArg*> graph_inputs(g.GetInputs().begin(), g.GetInputs().end());
    graph_inputs.push_back(&k_scale);
    graph_inputs.push_back(&v_scale);
    g.SetInputs(graph_inputs);
    g.SetGraphResolveNeeded();
    ASSERT_STATUS_OK(g.Resolve());

    bool modified = false;
    const Status st = ApplyKvLayout(g, {{kOrtSessionOptionsKvCacheStrict, "1"}, {kOrtSessionOptionsKvCacheFormatK, "int8"}, {kOrtSessionOptionsKvCacheFormatV, "int8"}, {kOrtSessionOptionsKvCacheGranularityK, "per_channel"}, {kOrtSessionOptionsKvCacheGranularityV, "per_channel"}},
                                    modified);
    if (flat) {
      ASSERT_STATUS_OK(st);
      const Node* node = FindOp(g, "DynamicSparseAttention");
      ASSERT_NE(node, nullptr);
      EXPECT_EQ(node->InputDefs()[18]->Name(), "k_scale");
      EXPECT_EQ(node->InputDefs()[19]->Name(), "v_scale");
    } else {
      EXPECT_FALSE(st.IsOK());
      EXPECT_NE(st.ErrorMessage().find("incompatible runtime scale shape"), std::string::npos) << st.ErrorMessage();
    }
  }
}

// Static PER_TENSOR scales supplied as graph inputs are not dynamic side planes, so streaming must not give them host
// side planes.
TEST(KvCacheLayoutTransformerTest, StreamingStaticGraphInputScalesAddsNoHostSidePlanes) {
  auto model = BuildPagedAttentionTestModel(ONNX_NAMESPACE::TensorProto_DataType_BFLOAT16, 8, 2, 128);
  Graph& g = model->MainGraph();
  AttachNodeInput(g, "PagedAttention", 14, "k_scale", MakeTp(ONNX_NAMESPACE::TensorProto_DataType_FLOAT, {1}));
  AttachNodeInput(g, "PagedAttention", 15, "v_scale", MakeTp(ONNX_NAMESPACE::TensorProto_DataType_FLOAT, {1}));
  Node* node = nullptr;
  for (auto& n : g.Nodes()) {
    if (n.OpType() == "PagedAttention") node = &n;
  }
  ASSERT_NE(node, nullptr);
  for (NodeArg* arg : {node->MutableInputDefs()[3], node->MutableInputDefs()[4], node->MutableOutputDefs()[1],
                       node->MutableOutputDefs()[2]}) {
    ONNX_NAMESPACE::TypeProto tp = *arg->TypeAsProto();
    tp.mutable_tensor_type()->set_elem_type(ONNX_NAMESPACE::TensorProto_DataType_INT8);
    ASSERT_STATUS_OK(arg->UpdateTypeAndShape(tp, false, true, logging::LoggingManager::DefaultLogger()));
  }
  node->AddAttribute("k_quant_type", std::string("PER_TENSOR"));
  node->AddAttribute("v_quant_type", std::string("PER_TENSOR"));
  g.SetGraphResolveNeeded();
  ASSERT_STATUS_OK(g.Resolve());

  bool modified = false;
  ASSERT_STATUS_OK(ApplyKvLayout(g, {{kOrtSessionOptionsKvCacheStreamedInputs, "past_key_values.0.key"}}, modified));
  ASSERT_TRUE(modified);
  const Node* pa = FindOp(g, "PagedAttention");
  ASSERT_NE(pa, nullptr);
  ASSERT_GT(pa->InputDefs().size(), 27U);
  EXPECT_EQ(pa->InputDefs()[24]->Name(), "past_key_values.0.key_host");
  EXPECT_EQ(pa->InputDefs()[25]->Name(), "past_key_values.0.value_host");
  EXPECT_FALSE(pa->InputDefs()[26]->Exists());
  EXPECT_FALSE(pa->InputDefs()[27]->Exists());
}

// Selecting fp8_tensor for a legacy FP8 PER_TENSOR node keeps its runtime-fed scales instead of substituting 1.0.
TEST(KvCacheLayoutTransformerTest, Fp8TensorPreservesGraphInputScales) {
  auto model = BuildPagedAttentionTestModel(ONNX_NAMESPACE::TensorProto_DataType_BFLOAT16, 8, 2, 128);
  Graph& g = model->MainGraph();
  AttachNodeInput(g, "PagedAttention", 14, "k_scale", MakeTp(ONNX_NAMESPACE::TensorProto_DataType_FLOAT, {1}));
  AttachNodeInput(g, "PagedAttention", 15, "v_scale", MakeTp(ONNX_NAMESPACE::TensorProto_DataType_FLOAT, {1}));
  Node* node = nullptr;
  for (auto& n : g.Nodes()) {
    if (n.OpType() == "PagedAttention") node = &n;
  }
  ASSERT_NE(node, nullptr);
  for (NodeArg* arg : {node->MutableInputDefs()[3], node->MutableInputDefs()[4], node->MutableOutputDefs()[1],
                       node->MutableOutputDefs()[2]}) {
    ONNX_NAMESPACE::TypeProto tp = *arg->TypeAsProto();
    tp.mutable_tensor_type()->set_elem_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT8E4M3FN);
    ASSERT_STATUS_OK(arg->UpdateTypeAndShape(tp, false, true, logging::LoggingManager::DefaultLogger()));
  }
  node->AddAttribute("k_quant_type", std::string("PER_TENSOR"));
  node->AddAttribute("v_quant_type", std::string("PER_TENSOR"));
  g.SetGraphResolveNeeded();
  ASSERT_STATUS_OK(g.Resolve());

  bool modified = false;
  ASSERT_STATUS_OK(ApplyKvLayout(g, {{kOrtSessionOptionsKvCachePreset, "fp8_tensor"}}, modified));
  const Node* pa = FindOp(g, "PagedAttention");
  ASSERT_NE(pa, nullptr);
  EXPECT_EQ(pa->InputDefs()[14]->Name(), "k_scale");
  EXPECT_EQ(pa->InputDefs()[15]->Name(), "v_scale");
  EXPECT_FALSE(g.IsInitializedTensor(pa->InputDefs()[14]->Name()));
  EXPECT_EQ(pa->InputDefs()[3]->TypeAsProto()->tensor_type().elem_type(),
            ONNX_NAMESPACE::TensorProto_DataType_FLOAT8E4M3FN);
}

TEST(KvCacheLayoutTransformerTest, NativeRewritePreservesPassthroughScaleOutputs) {
  auto model = BuildPagedAttentionTestModel(ONNX_NAMESPACE::TensorProto_DataType_BFLOAT16, 8, 2, 128);
  Graph& graph = model->MainGraph();
  bool modified = false;
  ASSERT_STATUS_OK(ApplyKvLayout(graph, {{kOrtSessionOptionsKvCachePreset, "fp8_tensor"}}, modified));
  const Node* attention = FindOp(graph, "PagedAttention");
  ASSERT_NE(attention, nullptr);
  const auto* key_scale = attention->InputDefs()[14];
  const auto* value_scale = attention->InputDefs()[15];
  ASSERT_TRUE(graph.IsInitializedTensor(key_scale->Name()));
  ASSERT_TRUE(graph.IsInitializedTensor(value_scale->Name()));

  graph.RemoveInitializedTensor(key_scale->Name());
  auto inputs = graph.GetInputsIncludingInitializers();
  inputs.push_back(key_scale);
  graph.SetInputs(inputs);
  auto outputs = graph.GetOutputs();
  outputs.insert(outputs.end(), {key_scale, value_scale});
  graph.SetOutputs(outputs);
  graph.SetGraphResolveNeeded();
  ASSERT_STATUS_OK(graph.Resolve());

  ASSERT_STATUS_OK(ApplyKvLayout(graph, {{kOrtSessionOptionsKvCachePreset, "fp16"}}, modified));
  ASSERT_TRUE(modified);
  EXPECT_FALSE(attention->InputDefs()[14]->Exists());
  EXPECT_FALSE(attention->InputDefs()[15]->Exists());
  EXPECT_EQ(graph.GetOutputs(), outputs);
  EXPECT_NE(std::find(graph.GetInputs().begin(), graph.GetInputs().end(), key_scale), graph.GetInputs().end());
  EXPECT_TRUE(graph.IsInitializedTensor(value_scale->Name()));
}

// A value that merely shares the "<cache>_side" name is never reused (and retyped) as the side plane.
TEST(KvCacheLayoutTransformerTest, SidePlaneNameDoesNotReuseUnrelatedValue) {
  auto model = BuildPagedAttentionTestModel(ONNX_NAMESPACE::TensorProto_DataType_BFLOAT16, 8, 2, 128);
  Graph& g = model->MainGraph();
  // An unrelated graph output happens to use the name the K side plane would get.
  NodeArg* q = g.GetNodeArg("q");
  ASSERT_NE(q, nullptr);
  NodeArg& unrelated = g.GetOrCreateNodeArg("past_key_values.0.key_side", q->TypeAsProto());
  g.AddNode("unrelated", "Identity", "", {q}, {&unrelated});
  std::vector<const NodeArg*> outputs(g.GetOutputs().begin(), g.GetOutputs().end());
  outputs.push_back(&unrelated);
  g.SetOutputs(outputs);
  g.SetGraphResolveNeeded();
  ASSERT_STATUS_OK(g.Resolve());

  std::string k_side_name;
  for (int pass = 0; pass < 2; ++pass) {
    SCOPED_TRACE(pass == 0 ? "first pass" : "second pass");
    bool modified = false;
    ASSERT_STATUS_OK(ApplyKvLayout(g, {{kOrtSessionOptionsKvCachePreset, "k8v4"}}, modified));
    const Node* pa = FindOp(g, "PagedAttention");
    ASSERT_NE(pa, nullptr);
    const Node* identity = FindOp(g, "Identity");
    ASSERT_NE(identity, nullptr);
    EXPECT_EQ(identity->OutputDefs()[0]->Name(), "past_key_values.0.key_side");
    EXPECT_EQ(identity->OutputDefs()[0]->TypeAsProto()->tensor_type().elem_type(),
              ONNX_NAMESPACE::TensorProto_DataType_BFLOAT16);
    ASSERT_TRUE(pa->InputDefs()[14]->Exists());
    EXPECT_NE(pa->InputDefs()[14]->Name(), "past_key_values.0.key_side");
    if (pass == 0) {
      k_side_name = pa->InputDefs()[14]->Name();
    } else {
      EXPECT_EQ(pa->InputDefs()[14]->Name(), k_side_name);  // a re-run reuses the plane it wired
    }
    EXPECT_EQ(pa->InputDefs()[15]->Name(), "past_key_values.0.value_side");
  }
}

TEST(KvCacheLayoutTransformerTest, PreservesCacheUsedOutsideAttention) {
  for (const auto& [input, index, initial, target] :
       {std::tuple{true, 3, "", "k8v4"},
        std::tuple{false, 3, "k8v4", "fp16"},
        std::tuple{false, 1, "int8_token_head", "int8_g64"}}) {
    SCOPED_TRACE(target);
    auto model = BuildPagedAttentionTestModel(ONNX_NAMESPACE::TensorProto_DataType_BFLOAT16, 8, 2, 128);
    auto& graph = model->MainGraph();
    bool modified = false;
    if (*initial != '\0') {
      ASSERT_STATUS_OK(ApplyKvLayout(graph, {{kOrtSessionOptionsKvCachePreset, initial}}, modified));
      ASSERT_TRUE(modified);
    }
    const auto* attention = FindOp(graph, "PagedAttention");
    ASSERT_NE(attention, nullptr);
    auto* used = graph.GetNodeArg((input ? attention->InputDefs()[index] : attention->OutputDefs()[index])->Name());
    auto& copied = graph.GetOrCreateNodeArg("retained_cache_copy", used->TypeAsProto());
    graph.AddNode("copy_cache", "Identity", "", {used}, {&copied});
    std::vector<const NodeArg*> outputs(graph.GetOutputs().begin(), graph.GetOutputs().end());
    outputs.push_back(&copied);
    graph.SetOutputs(outputs);
    ASSERT_STATUS_OK(graph.Resolve());
    const auto type_before = used->TypeAsProto()->SerializeAsString();

    for (const bool strict : {true, false}) {
      modified = false;
      const auto status = ApplyKvLayout(
          graph, {{kOrtSessionOptionsKvCachePreset, target}, {kOrtSessionOptionsKvCacheStrict, strict ? "1" : "0"}},
          modified);
      EXPECT_EQ(status.IsOK(), !strict) << status.ErrorMessage();
      EXPECT_FALSE(modified);
      EXPECT_EQ(used->TypeAsProto()->SerializeAsString(), type_before);
    }
  }
}

TEST(KvCacheLayoutTransformerTest, SharedHostCacheRewriteNeedsCompatibleConsumers) {
  const std::string first_layer = std::string(kOrtSessionOptionsKvCacheLayerFormatPrefix) + "past_key_values.0.key";
  for (const bool side_plane : {false, true}) {
    SCOPED_TRACE(side_plane);
    auto model = BuildMultiLayerPagedAttentionModel(2, /*shared_block_table=*/true);
    auto& graph = model->MainGraph();
    bool modified = false;
    ASSERT_STATUS_OK(ApplyKvLayout(
        graph, {{kOrtSessionOptionsKvCacheStreamedInputs, "past_key_values.0.key,past_key_values.1.key"}, {kOrtSessionOptionsKvCachePreset, side_plane ? "int8_token_head" : "auto"}},
        modified));
    ASSERT_TRUE(modified);
    auto* shared_host = graph.GetNodeArg(side_plane ? "past_key_values.0.key_side_host" : "past_key_values.0.key_host");
    ASSERT_NE(shared_host, nullptr);
    for (auto& node : graph.Nodes()) {
      if (node.Name() == "attn_1") node.MutableInputDefs()[side_plane ? 26 : 24] = shared_host;
    }
    graph.SetGraphResolveNeeded();
    ASSERT_STATUS_OK(graph.Resolve());
    const auto type_before = shared_host->TypeAsProto()->SerializeAsString();
    for (const bool strict : {true, false}) {
      modified = false;
      const auto status = ApplyKvLayout(
          graph, {{first_layer.c_str(), "int8_g64"}, {kOrtSessionOptionsKvCacheStrict, strict ? "1" : "0"}},
          modified);
      EXPECT_EQ(status.IsOK(), !strict) << status.ErrorMessage();
      if (strict) EXPECT_NE(status.ErrorMessage().find(shared_host->Name()), std::string::npos);
      EXPECT_FALSE(modified);
      EXPECT_EQ(shared_host->TypeAsProto()->SerializeAsString(), type_before);
    }
    ASSERT_STATUS_OK(ApplyKvLayout(graph, {{kOrtSessionOptionsKvCachePreset, "int8_g64"}}, modified));
    EXPECT_TRUE(modified);
    EXPECT_EQ(shared_host->TypeAsProto()->tensor_type().elem_type(), side_plane ? kDataTypeFloat16 : kDataTypeInt8);
  }
}

TEST(KvCacheLayoutTransformerTest, SharedDeviceCachePreservesDistinctHostBindings) {
  auto model = BuildMultiLayerPagedAttentionModel(2, /*shared_block_table=*/false);
  auto& graph = model->MainGraph();
  bool modified = false;
  ASSERT_STATUS_OK(ApplyKvLayout(graph,
                                 {{kOrtSessionOptionsKvCacheStreamedInputs,
                                   "past_key_values.0.key,past_key_values.1.key"},
                                  {kOrtSessionOptionsKvCachePreset, "int8_token_head"}},
                                 modified));
  Node* second = nullptr;
  for (auto& node : graph.Nodes()) {
    if (node.Name() == "attn_1") second = &node;
  }
  ASSERT_NE(second, nullptr);
  second->MutableInputDefs()[3] = graph.GetNodeArg("past_key_values.0.key");
  second->MutableInputDefs()[14] = graph.GetNodeArg("past_key_values.0.key_side");
  const auto* host = second->InputDefs()[24];
  const auto* host_side = second->InputDefs()[26];
  graph.SetGraphResolveNeeded();
  ASSERT_STATUS_OK(graph.Resolve());

  ASSERT_STATUS_OK(ApplyKvLayout(graph, {{kOrtSessionOptionsKvCachePreset, "int8_g64"}}, modified));
  ASSERT_TRUE(modified);
  EXPECT_EQ(second->InputDefs()[24], host);
  EXPECT_EQ(second->InputDefs()[26], host_side);
  EXPECT_EQ(host_side->TypeAsProto()->tensor_type().elem_type(), kDataTypeFloat16);
}

TEST(KvCacheLayoutTransformerTest, SharedStaticCacheRewriteUsesOriginalScaleDecisions) {
  for (const char* strict : {"0", "1"}) {
    SCOPED_TRACE(strict);
    auto model = BuildMultiLayerPagedAttentionModel(2, /*shared_block_table=*/true);
    Graph& g = model->MainGraph();
    const auto scale_tp = MakeTp(kDataTypeFloat, {2, 1, 128});
    auto& scale = g.GetOrCreateNodeArg("original_channel_scale", &scale_tp);
    auto& empty = g.GetOrCreateNodeArg("", nullptr);
    auto inputs = g.GetInputs();
    inputs.push_back(&scale);
    g.SetInputs(inputs);
    for (auto& node : g.Nodes()) {
      node.MutableInputDefs()[3] = g.GetNodeArg("past_key_values.0.key");
      node.MutableInputDefs()[4] = g.GetNodeArg("past_key_values.0.value");
      for (NodeArg* arg : {node.MutableInputDefs()[3], node.MutableInputDefs()[4], node.MutableOutputDefs()[1],
                           node.MutableOutputDefs()[2]}) {
        auto tp = *arg->TypeAsProto();
        tp.mutable_tensor_type()->set_elem_type(kDataTypeInt8);
        ASSERT_STATUS_OK(arg->UpdateTypeAndShape(tp, false, true, logging::LoggingManager::DefaultLogger()));
      }
      while (node.MutableInputDefs().size() < 16) {
        node.MutableInputDefs().push_back(&empty);
        node.MutableInputArgsCount().push_back(1);
      }
      node.MutableInputDefs()[14] = &scale;
      node.MutableInputDefs()[15] = &scale;
      node.AddAttribute("k_quant_type", std::string("PER_CHANNEL"));
      node.AddAttribute("v_quant_type", std::string("PER_CHANNEL"));
    }
    g.SetGraphResolveNeeded();
    ASSERT_STATUS_OK(g.Resolve());

    bool modified = false;
    ASSERT_STATUS_OK(ApplyKvLayout(
        g, {{kOrtSessionOptionsKvCacheStrict, strict}, {kOrtSessionOptionsKvCachePreset, "fp8_tensor"}}, modified));
    ASSERT_TRUE(modified);
    for (const auto& node : g.Nodes()) {
      EXPECT_EQ(node.InputDefs()[3]->TypeAsProto()->tensor_type().elem_type(), kDataTypeFloat8E4M3FN);
      EXPECT_EQ(node.GetAttributes().at("k_quant_type").s(), "PER_TENSOR");
      EXPECT_EQ(node.GetAttributes().at("v_quant_type").s(), "PER_TENSOR");
      EXPECT_TRUE(g.IsInitializedTensor(node.InputDefs()[14]->Name()));
      EXPECT_TRUE(g.IsInitializedTensor(node.InputDefs()[15]->Name()));
    }
  }
}

// Retyping a cache input changes it for every consumer, so a rewrite is dropped when another consumer of the same cache
// is left unchanged (here: tree_parent_ids rules out the runtime-format kernel for attn_1).
TEST(KvCacheLayoutTransformerTest, SharedCacheRewriteNeedsEveryConsumer) {
  for (const bool strict : {true, false}) {
    SCOPED_TRACE(strict ? "strict" : "strict=0");
    auto model = BuildMultiLayerPagedAttentionModel(2, /*shared_block_table=*/true);
    Graph& g = model->MainGraph();
    NodeArg* shared_v = g.GetNodeArg("past_key_values.0.value");
    auto tree_tp = MakeTp(ONNX_NAMESPACE::TensorProto_DataType_INT32, {-1}, {"num_tokens"});
    NodeArg& tree = g.GetOrCreateNodeArg("tree_parent_ids", &tree_tp);
    NodeArg& empty = g.GetOrCreateNodeArg("", nullptr);
    for (auto& n : g.Nodes()) {
      if (n.Name() != "attn_1") continue;
      n.MutableInputDefs()[4] = shared_v;
      while (n.MutableInputDefs().size() < 24) {
        n.MutableInputDefs().push_back(&empty);
        n.MutableInputArgsCount().push_back(1);
      }
      n.MutableInputDefs()[23] = &tree;
    }
    std::vector<const NodeArg*> inputs;
    for (const auto* in : g.GetInputs()) {
      if (in->Name() != "past_key_values.1.value") inputs.push_back(in);
    }
    inputs.push_back(&tree);
    g.SetInputs(inputs);
    g.SetGraphResolveNeeded();
    ASSERT_STATUS_OK(g.Resolve());

    bool modified = false;
    const auto st = ApplyKvLayout(g, {{kOrtSessionOptionsKvCacheStrict, strict ? "1" : "0"}, {kOrtSessionOptionsKvCachePreset, "k8v4"}},
                                  modified);
    if (strict) {
      ASSERT_FALSE(st.IsOK());
      EXPECT_EQ(st.Code(), common::NOT_IMPLEMENTED) << st.ErrorMessage();
    } else {
      ASSERT_STATUS_OK(st);
      EXPECT_FALSE(modified);
    }
    for (const char* name : {"past_key_values.0.key", "past_key_values.0.value", "past_key_values.1.key"}) {
      SCOPED_TRACE(name);
      EXPECT_EQ(g.GetNodeArg(name)->TypeAsProto()->tensor_type().elem_type(),
                ONNX_NAMESPACE::TensorProto_DataType_BFLOAT16);
    }
  }
}

// Host-tier inputs and tiered block tables never capture an unrelated value that already uses the default name.
TEST(KvCacheLayoutTransformerTest, TieringNamesDoNotReuseUnrelatedValues) {
  auto model = BuildPagedAttentionTestModel(ONNX_NAMESPACE::TensorProto_DataType_BFLOAT16, 8, 2, 128);
  Graph& g = model->MainGraph();
  NodeArg* q = g.GetNodeArg("q");
  ASSERT_NE(q, nullptr);
  std::vector<const NodeArg*> outputs(g.GetOutputs().begin(), g.GetOutputs().end());
  for (const char* name : {"past_key_values.0.key_host", "block_table_tiered"}) {
    NodeArg& unrelated = g.GetOrCreateNodeArg(name, q->TypeAsProto());
    g.AddNode(std::string("unrelated_") + name, "Identity", "", {q}, {&unrelated});
    outputs.push_back(&unrelated);
  }
  g.SetOutputs(outputs);
  g.SetGraphResolveNeeded();
  ASSERT_STATUS_OK(g.Resolve());

  std::string k_host_name;
  std::string bt_name;
  for (int pass = 0; pass < 2; ++pass) {
    SCOPED_TRACE(pass == 0 ? "first pass" : "second pass");
    bool modified = false;
    ASSERT_STATUS_OK(ApplyKvLayout(g, {{kOrtSessionOptionsKvCacheStreamedInputs, "past_key_values.0.key"}}, modified));
    EXPECT_EQ(modified, pass == 0);
    const Node* pa = FindOp(g, "PagedAttention");
    ASSERT_NE(pa, nullptr);
    ASSERT_GT(pa->InputDefs().size(), 25U);
    ASSERT_TRUE(pa->InputDefs()[24]->Exists());
    EXPECT_NE(pa->InputDefs()[24]->Name(), "past_key_values.0.key_host");
    EXPECT_EQ(pa->InputDefs()[25]->Name(), "past_key_values.0.value_host");
    EXPECT_NE(pa->InputDefs()[7]->Name(), "block_table_tiered");
    EXPECT_NE(pa->InputDefs()[7]->Name(), "block_table");
    if (pass == 0) {
      k_host_name = pa->InputDefs()[24]->Name();
      bt_name = pa->InputDefs()[7]->Name();
    } else {
      EXPECT_EQ(pa->InputDefs()[24]->Name(), k_host_name);
      EXPECT_EQ(pa->InputDefs()[7]->Name(), bt_name);
    }
    for (const char* name : {"past_key_values.0.key_host", "block_table_tiered"}) {
      SCOPED_TRACE(name);
      EXPECT_EQ(g.GetNodeArg(name)->TypeAsProto()->tensor_type().elem_type(),
                ONNX_NAMESPACE::TensorProto_DataType_BFLOAT16);
    }
  }
}

// Every requirement of the kernel path the rewrite selects is checked before the node is changed: strict mode fails,
// strict=0 leaves the whole node untouched.
TEST(KvCacheLayoutTransformerTest, RejectsNodeInputsTheSelectedKernelCannotRun) {
  struct Case {
    const char* name;
    const char* preset;
    bool stream;
    size_t input_idx;
    const char* input_name;
    int32_t input_type;
    std::vector<int64_t> dims;
  };
  const int32_t bf16 = ONNX_NAMESPACE::TensorProto_DataType_BFLOAT16;
  const int32_t i32 = ONNX_NAMESPACE::TensorProto_DataType_INT32;
  const Case cases[] = {
      {"rel_query with host tiering", "", true, 17, "rel_query", bf16, {-1, 8 * 16}},
      {"rel_query with fp8_tensor", "fp8_tensor", false, 17, "rel_query", bf16, {-1, 8 * 16}},
      {"tree_parent_ids with k8v4", "k8v4", false, 23, "tree_parent_ids", i32, {-1}},
      {"tree_parent_ids with host tiering", "", true, 23, "tree_parent_ids", i32, {-1}},
  };
  for (const auto& c : cases) {
    for (const bool strict : {true, false}) {
      SCOPED_TRACE(std::string(c.name) + (strict ? " strict" : " strict=0"));
      auto model = BuildPagedAttentionTestModel(bf16, 8, 2, 128);
      Graph& g = model->MainGraph();
      AttachNodeInput(g, "PagedAttention", c.input_idx, c.input_name, MakeTp(c.input_type, c.dims, {"num_tokens"}));
      std::vector<std::pair<const char*, std::string>> entries = {{kOrtSessionOptionsKvCacheStrict, strict ? "1" : "0"}};
      if (c.preset[0] != '\0') entries.emplace_back(kOrtSessionOptionsKvCachePreset, c.preset);
      if (c.stream) entries.emplace_back(kOrtSessionOptionsKvCacheStreamedInputs, "past_key_values.0.key");
      bool modified = false;
      const auto st = ApplyKvLayout(g, entries, modified);
      const Node* pa = FindOp(g, "PagedAttention");
      ASSERT_NE(pa, nullptr);
      if (strict) {
        ASSERT_FALSE(st.IsOK());
        EXPECT_EQ(st.Code(), common::NOT_IMPLEMENTED) << st.ErrorMessage();
      } else {
        ASSERT_STATUS_OK(st);
        EXPECT_FALSE(modified);
      }
      EXPECT_EQ(pa->InputDefs()[3]->TypeAsProto()->tensor_type().elem_type(), bf16);
      const auto fmt_it = pa->GetAttributes().find("k_cache_format");
      EXPECT_TRUE(fmt_it == pa->GetAttributes().end() || fmt_it->second.s().empty());
      EXPECT_EQ(pa->InputDefs()[7]->Name(), "block_table");
      EXPECT_LE(pa->InputDefs().size(), 24U);  // no host-tier inputs
    }
  }

  // DynamicSparseAttention's dynamic KV kernels implement only selected_only attention over the main cache.
  auto model = BuildDynamicSparseAttentionTestModel(16, 2, 256, 64, 8, true, false, "local_plus_selected");
  bool modified = false;
  const auto st = ApplyKvLayout(model->MainGraph(), {{kOrtSessionOptionsKvCachePreset, "k8v4"}}, modified);
  ASSERT_FALSE(st.IsOK());
  EXPECT_EQ(st.Code(), common::NOT_IMPLEMENTED) << st.ErrorMessage();
  EXPECT_NE(st.ErrorMessage().find("selected_only"), std::string::npos) << st.ErrorMessage();
  ASSERT_STATUS_OK(ApplyKvLayout(model->MainGraph(), {{kOrtSessionOptionsKvCachePreset, "k8v4"}, {kOrtSessionOptionsKvCacheStrict, "0"}},
                                 modified));
  EXPECT_FALSE(modified);
}

// Grouped scales and packed 4-bit data are sized by the logical head width, so it must be known.
TEST(KvCacheLayoutTransformerTest, HeadWidthDependentFormatsRequireKnownHeadWidth) {
  for (const char* preset : {"int8_g64", "nvfp4_g16", "k8v4", "int4"}) {
    SCOPED_TRACE(preset);
    auto model = BuildPagedAttentionTestModel(ONNX_NAMESPACE::TensorProto_DataType_BFLOAT16, 8, 2, /*head_dim=*/-1);
    bool modified = false;
    const auto st = ApplyKvLayout(model->MainGraph(), {{kOrtSessionOptionsKvCachePreset, preset}}, modified);
    ASSERT_FALSE(st.IsOK());
    EXPECT_EQ(st.Code(), common::NOT_IMPLEMENTED) << st.ErrorMessage();
    EXPECT_NE(st.ErrorMessage().find("head width"), std::string::npos) << st.ErrorMessage();
  }
  // A per-tensor static scale does not depend on the head width.
  auto model = BuildPagedAttentionTestModel(ONNX_NAMESPACE::TensorProto_DataType_BFLOAT16, 8, 2, /*head_dim=*/-1);
  bool modified = false;
  ASSERT_STATUS_OK(ApplyKvLayout(model->MainGraph(), {{kOrtSessionOptionsKvCachePreset, "fp8"}}, modified));
  EXPECT_TRUE(modified);
}

TEST(KvCacheLayoutTransformerTest, TieringKeepsDistinctBlockTablesDistinct) {
  for (const bool shared : {false, true}) {
    SCOPED_TRACE(shared ? "shared block table" : "distinct block tables");
    auto model = BuildMultiLayerPagedAttentionModel(2, shared);
    Graph& g = model->MainGraph();
    bool modified = false;
    ASSERT_STATUS_OK(ApplyKvLayout(
        g, {{kOrtSessionOptionsKvCacheStreamedInputs, "past_key_values.0.key,past_key_values.1.key"}}, modified));
    ASSERT_TRUE(modified);
    const Node* layer0 = nullptr;
    const Node* layer1 = nullptr;
    for (const auto& n : g.Nodes()) {
      (n.Name() == "attn_0" ? layer0 : layer1) = &n;
    }
    ASSERT_NE(layer0, nullptr);
    ASSERT_NE(layer1, nullptr);
    const NodeArg* bt0 = layer0->InputDefs()[7];
    const NodeArg* bt1 = layer1->InputDefs()[7];
    if (shared) {
      EXPECT_EQ(bt0, bt1);
      EXPECT_EQ(bt0->Name(), "block_table_tiered");
    } else {
      EXPECT_NE(bt0, bt1);
      EXPECT_EQ(bt0->Name(), "block_table_0_tiered");
      EXPECT_EQ(bt1->Name(), "block_table_1_tiered");
    }
    size_t tiered_inputs = 0;
    for (const auto* in : g.GetInputs()) {
      tiered_inputs += in->Name().find("_tiered") != std::string::npos ? 1 : 0;
    }
    EXPECT_EQ(tiered_inputs, shared ? 1U : 2U);
  }
}

// Retyping a cache input changes it for every consumer, so layers sharing a cache must agree on its format.
TEST(KvCacheLayoutTransformerTest, SharedCacheRejectsConflictingFormats) {
  auto build_shared_value_model = []() {
    auto model = BuildMultiLayerPagedAttentionModel(2, /*shared_block_table=*/true);
    Graph& g = model->MainGraph();
    NodeArg* shared_v = g.GetNodeArg("past_key_values.0.value");
    for (auto& n : g.Nodes()) {
      if (n.Name() == "attn_1") n.MutableInputDefs()[4] = shared_v;
    }
    std::vector<const NodeArg*> inputs;
    for (const auto* in : g.GetInputs()) {
      if (in->Name() != "past_key_values.1.value") inputs.push_back(in);
    }
    g.SetInputs(inputs);
    ORT_ENFORCE(g.Resolve().IsOK());
    return model;
  };
  const std::string layer1_key = std::string(kOrtSessionOptionsKvCacheLayerFormatPrefix) + "past_key_values.1.key";

  {
    auto model = build_shared_value_model();
    bool modified = false;
    const auto st = ApplyKvLayout(model->MainGraph(),
                                  {{kOrtSessionOptionsKvCachePreset, "int8_g64"}, {layer1_key.c_str(), "fp8"}},
                                  modified);
    ASSERT_FALSE(st.IsOK());
    EXPECT_NE(st.ErrorMessage().find("past_key_values.0.value"), std::string::npos) << st.ErrorMessage();
    EXPECT_FALSE(modified);
  }
  {
    auto model = build_shared_value_model();
    bool modified = false;
    ASSERT_STATUS_OK(ApplyKvLayout(model->MainGraph(),
                                   {{kOrtSessionOptionsKvCacheStrict, "0"},
                                    {kOrtSessionOptionsKvCachePreset, "int8_g64"},
                                    {layer1_key.c_str(), "fp8"}},
                                   modified));
    EXPECT_FALSE(modified);
    EXPECT_EQ(model->MainGraph().GetNodeArg("past_key_values.0.value")->TypeAsProto()->tensor_type().elem_type(),
              ONNX_NAMESPACE::TensorProto_DataType_BFLOAT16);
  }
  {
    // Layers that agree on the shared cache's format are rewritten together.
    auto model = build_shared_value_model();
    bool modified = false;
    ASSERT_STATUS_OK(ApplyKvLayout(model->MainGraph(), {{kOrtSessionOptionsKvCachePreset, "int8_g64"}}, modified));
    EXPECT_TRUE(modified);
    EXPECT_EQ(model->MainGraph().GetNodeArg("past_key_values.0.value")->TypeAsProto()->tensor_type().elem_type(),
              ONNX_NAMESPACE::TensorProto_DataType_INT8);
  }
}

// Partitioning assigns the node to the first registered EP with a matching kernel; WebGPU ahead of CUDA would take
// a native node and then reject its host-tier inputs.
TEST(KvCacheFormatCapsTest, EpRegistrationOrderDecidesAssignment) {
  auto query = [](std::vector<std::string> eps, std::string_view spec, bool tiered,
                  int32_t activation_type = kDataTypeFloat16, std::string_view op_type = "PagedAttention") {
    KvFormatCapsQuery q;
    q.op_type = op_type;
    q.registered_eps = std::move(eps);
    q.activation_type = activation_type;
    q.head_dim = 128;
    q.features = KvFormatBuildFeatures{true, true};
    q.tiered = tiered;
    std::string err;
    ORT_ENFORCE(ParseKvFormatPair(spec, q.pair, err), err);
    return CheckKvFormatCapabilities(q);
  };
  const std::vector<std::string> webgpu_first = {"WebGpuExecutionProvider", "CUDAExecutionProvider"};
  const std::vector<std::string> cuda_first = {"CUDAExecutionProvider", "WebGpuExecutionProvider"};
  EXPECT_FALSE(query(webgpu_first, "auto", /*tiered=*/true).supported);
  EXPECT_TRUE(query(webgpu_first, "fp16", false).supported);
  EXPECT_TRUE(query(cuda_first, "auto", /*tiered=*/true).supported);
  EXPECT_TRUE(query(cuda_first, "int8_g64", false).supported);
  // WebGPU registers PagedAttention for FP16 caches only, so quantized caches or BF16 activations move the node to
  // CUDA even when WebGPU is registered first.
  for (const char* spec : {"int8_g64", "k8v4", "int8"}) {
    SCOPED_TRACE(spec);
    const auto r = query(webgpu_first, spec, false);
    EXPECT_TRUE(r.supported) << r.reason;
  }
  EXPECT_TRUE(query(webgpu_first, "auto", /*tiered=*/true, kDataTypeBFloat16).supported);
  // WebGPU DynamicSparseAttention accepts FP32/FP16 caches, so a tiered native FP16 node would still go to WebGPU.
  EXPECT_FALSE(query(webgpu_first, "auto", /*tiered=*/true, kDataTypeFloat16, "DynamicSparseAttention").supported);
  EXPECT_TRUE(query(webgpu_first, "k8v4", false, kDataTypeFloat16, "DynamicSparseAttention").supported);
  // WebGPU registers FP32 DynamicSparseAttention but needs the caches to store the activation type, so FP16 caches
  // for FP32 activations would be assigned to WebGPU and fail there.
  {
    const auto r = query(webgpu_first, "fp16", false, kDataTypeFloat, "DynamicSparseAttention");
    EXPECT_FALSE(r.supported);
    EXPECT_NE(r.reason.find("WebGpuExecutionProvider"), std::string::npos) << r.reason;
  }

  // Streaming-only requests check the caches' existing storage: legacy INT8 caches (no *_cache_format attributes)
  // rule out WebGPU, so the node goes to CUDA.
  {
    auto model = BuildPagedAttentionTestModel(ONNX_NAMESPACE::TensorProto_DataType_FLOAT16, 8, 2, 128, 16,
                                              /*sparse_paged=*/true);
    Graph& g = model->MainGraph();
    for (auto& n : g.Nodes()) {
      if (n.OpType() != "SparsePagedAttention") continue;
      for (NodeArg* arg : {n.MutableInputDefs()[3], n.MutableInputDefs()[4], n.MutableOutputDefs()[1],
                           n.MutableOutputDefs()[2]}) {
        ONNX_NAMESPACE::TypeProto tp = *arg->TypeAsProto();
        tp.mutable_tensor_type()->set_elem_type(ONNX_NAMESPACE::TensorProto_DataType_INT8);
        ASSERT_STATUS_OK(arg->UpdateTypeAndShape(tp, false, true, logging::LoggingManager::DefaultLogger()));
      }
    }
    ASSERT_STATUS_OK(g.Resolve());
    bool modified = false;
    const auto st = ApplyKvLayout(g, {{kOrtSessionOptionsKvCacheStreamedInputs, "past_key_values.0.key"}}, modified,
                                  webgpu_first);
    EXPECT_EQ(st.ErrorMessage().find("WebGpuExecutionProvider"), std::string::npos) << st.ErrorMessage();
  }
  for (const auto& eps : {webgpu_first, cuda_first}) {
    const bool cuda_wins = eps.front() == "CUDAExecutionProvider";
    SCOPED_TRACE(eps.front());
    auto model = BuildPagedAttentionTestModel(ONNX_NAMESPACE::TensorProto_DataType_FLOAT16, 8, 2, 128);
    bool modified = false;
    const auto st = ApplyKvLayout(model->MainGraph(),
                                  {{kOrtSessionOptionsKvCacheStreamedInputs, "past_key_values.0.key"}}, modified, eps);
    if (cuda_wins) {
      ASSERT_STATUS_OK(st);
      EXPECT_TRUE(modified);
    } else {
      ASSERT_FALSE(st.IsOK());
      EXPECT_EQ(st.Code(), common::NOT_IMPLEMENTED) << st.ErrorMessage();
      EXPECT_NE(st.ErrorMessage().find("WebGpuExecutionProvider"), std::string::npos) << st.ErrorMessage();
    }
  }
}

// ORT format models skip the graph rewrite, so the options that request one are rejected instead of being ignored.
TEST(KvCacheLayoutTransformerTest, OrtFormatModelRejectsKvCacheRewriteOptions) {
  std::unordered_map<std::string, int> domain_to_version = {{kOnnxDomain, 19}};
  Model model("kv_layout_ort_format_test", false, ModelMetaData(), PathString(), IOnnxRuntimeOpSchemaRegistryList(),
              domain_to_version, std::vector<ONNX_NAMESPACE::FunctionProto>(),
              logging::LoggingManager::DefaultLogger());
  Graph& g = model.MainGraph();
  auto tp = MakeTp(ONNX_NAMESPACE::TensorProto_DataType_FLOAT, {2});
  auto& x = g.GetOrCreateNodeArg("x", &tp);
  auto& y = g.GetOrCreateNodeArg("y", &tp);
  g.AddNode("identity", "Identity", "", {&x}, {&y});
  ASSERT_STATUS_OK(g.Resolve());
  std::string model_bytes;
  ASSERT_TRUE(model.ToProto().SerializeToString(&model_bytes));

  const PathString ort_path = ORT_TSTR("kv_cache_layout_ort_format_test.ort");
  {
    SessionOptions so;
    so.optimized_model_filepath = ort_path;
    ASSERT_STATUS_OK(so.config_options.AddConfigEntry(kOrtSessionOptionsConfigSaveModelFormat, "ORT"));
    InferenceSession sess{so, GetEnvironment()};
    ASSERT_STATUS_OK(sess.Load(model_bytes.data(), static_cast<int>(model_bytes.size())));
    ASSERT_STATUS_OK(sess.Initialize());
  }
  {
    // Default settings keep loading ORT format models.
    SessionOptions so;
    InferenceSession sess{so, GetEnvironment()};
    ASSERT_STATUS_OK(sess.Load(ort_path));
    ASSERT_STATUS_OK(sess.Initialize());
  }
  for (const auto& [key, value] : {std::pair<const char*, const char*>{kOrtSessionOptionsKvCachePreset, "k8v4"},
                                   {kOrtSessionOptionsKvCacheStreamedInputs, "past_key_values.0.key"}}) {
    SCOPED_TRACE(key);
    SessionOptions so;
    ASSERT_STATUS_OK(so.config_options.AddConfigEntry(key, value));
    InferenceSession sess{so, GetEnvironment()};
    ASSERT_STATUS_OK(sess.Load(ort_path));
    const auto st = sess.Initialize();
    ASSERT_FALSE(st.IsOK());
    EXPECT_NE(st.ErrorMessage().find("ORT format"), std::string::npos) << st.ErrorMessage();
  }
  std::filesystem::remove(ort_path);
}

// The CUDA plugin EP reports kCudaExecutionProvider as its type. The session must still identify it as the plugin so
// the caps check does not reject FP8 / packed 4-bit formats based on this core binary's in-tree CUDA build flags.
TEST(KvCacheLayoutTransformerTest, SessionIdentifiesCudaPluginEpByOrtEp) {
  class FakeCudaPluginEp final : public IExecutionProvider {
   public:
    FakeCudaPluginEp() : IExecutionProvider{kCudaExecutionProvider} {}
    std::vector<std::unique_ptr<ComputeCapability>> GetCapability(const GraphViewer&, const IKernelLookup&,
                                                                  const GraphOptimizerRegistry&,
                                                                  IResourceAccountant*) const override {
      return {};
    }
    const OrtEp* GetOrtEp() const override { return reinterpret_cast<const OrtEp*>(this); }
  };

  auto model = BuildPagedAttentionTestModel(ONNX_NAMESPACE::TensorProto_DataType_BFLOAT16, 8, 2, 256);
  std::string model_bytes;
  ASSERT_TRUE(model->ToProto().SerializeToString(&model_bytes));
  SessionOptions so;
  ASSERT_STATUS_OK(so.config_options.AddConfigEntry(kOrtSessionOptionsKvCachePreset, "k8v4"));
  InferenceSession sess{so, GetEnvironment()};
  ASSERT_STATUS_OK(sess.RegisterExecutionProvider(std::make_unique<FakeCudaPluginEp>()));
  ASSERT_STATUS_OK(sess.Load(model_bytes.data(), static_cast<int>(model_bytes.size())));
  // The fake EP claims no nodes, so initialization may still fail later; it must not fail the caps check.
  const auto st = sess.Initialize();
  EXPECT_EQ(st.ErrorMessage().find("not enabled in this build"), std::string::npos) << st.ErrorMessage();
  EXPECT_EQ(st.ErrorMessage().find("unsupported KV cache configuration"), std::string::npos) << st.ErrorMessage();
}

#if defined(USE_CUDA)

namespace {

// FP8 and packed 4-bit KV caches are optional CUDA build features (onnxruntime_USE_FP8_KV_CACHE /
// onnxruntime_USE_INT4_KV_CACHE); end-to-end cases for formats this build lacks are skipped.
bool CudaBuildSupportsKvFormat(const char* spec, int64_t head_dim) {
  KvFormatCapsQuery q;
  q.op_type = "PagedAttention";
  q.registered_eps = {"CUDAExecutionProvider"};
  q.activation_type = kDataTypeBFloat16;
  q.head_dim = head_dim;
  q.features = DefaultKvFormatBuildFeatures();
  std::string err;
  ORT_ENFORCE(ParseKvFormatPair(spec, q.pair, err), err);
  return CheckKvFormatCapabilities(q).supported;
}

std::vector<float> CpuCausalSdpaRef(const std::vector<float>& q, const std::vector<float>& k,
                                    const std::vector<float>& v, int seq_len, int num_heads,
                                    int kv_heads, int head_dim) {
  const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
  const int group = num_heads / kv_heads;
  std::vector<float> out(static_cast<size_t>(seq_len) * num_heads * head_dim, 0.0f);
  for (int t = 0; t < seq_len; ++t) {
    for (int h = 0; h < num_heads; ++h) {
      const int kvh = h / group;
      std::vector<float> logits(t + 1);
      float m = -1e30f;
      for (int s = 0; s <= t; ++s) {
        float dot = 0.0f;
        for (int d = 0; d < head_dim; ++d) {
          dot += q[(t * num_heads + h) * head_dim + d] * k[(s * kv_heads + kvh) * head_dim + d];
        }
        logits[s] = dot * scale;
        m = std::max(m, logits[s]);
      }
      float sum = 0.0f;
      for (int s = 0; s <= t; ++s) {
        logits[s] = std::exp(logits[s] - m);
        sum += logits[s];
      }
      for (int d = 0; d < head_dim; ++d) {
        float acc = 0.0f;
        for (int s = 0; s <= t; ++s) {
          acc += (logits[s] / sum) * v[(s * kv_heads + kvh) * head_dim + d];
        }
        out[(t * num_heads + h) * head_dim + d] = acc;
      }
    }
  }
  return out;
}

// NaN-aware running max of |actual - expected| (std::max would drop a NaN).
float MaxAbsErr(float running, float actual, float expected) {
  const float err = std::fabs(actual - expected);
  return std::isnan(err) ? std::numeric_limits<float>::infinity() : std::max(running, err);
}

OrtValue MakeCpuOrtValue(const std::vector<int64_t>& shape, MLDataType dt, void* host_ptr) {
  OrtMemoryInfo mem_info(CPU, OrtDeviceAllocator);
  OrtValue ov;
  Tensor::InitOrtValue(dt, TensorShape(shape), host_ptr, mem_info, ov);
  return ov;
}

template <typename T>
void* UploadToDevice(const std::vector<T>& v) {
  void* d = nullptr;
  ORT_ENFORCE(cudaMalloc(&d, std::max<size_t>(v.size(), 1) * sizeof(T)) == cudaSuccess);
  if (!v.empty()) ORT_ENFORCE(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice) == cudaSuccess);
  // A pageable cudaMemcpy may return before its DMA lands, and the EP's non-blocking stream does not wait for it.
  ORT_ENFORCE(cudaDeviceSynchronize() == cudaSuccess);
  return d;
}

template <typename T>
std::vector<T> DownloadFromDevice(const void* d, size_t count) {
  std::vector<T> v(count);
  ORT_ENFORCE(cudaMemcpy(v.data(), d, count * sizeof(T), cudaMemcpyDeviceToHost) == cudaSuccess);
  return v;
}

std::vector<BFloat16> ToBf16(const std::vector<float>& src, size_t offset, size_t count) {
  std::vector<BFloat16> out(count);
  for (size_t i = 0; i < count; ++i) out[i] = BFloat16(src[offset + i]);
  return out;
}

OrtValue MakeGpuOrtValue(const std::vector<int64_t>& shape, MLDataType dt, void* dev_ptr) {
  OrtMemoryInfo mem_info(CUDA, OrtDeviceAllocator,
                         OrtDevice(OrtDevice::GPU, OrtDevice::MemType::DEFAULT, OrtDevice::VendorIds::NVIDIA, 0));
  OrtValue ov;
  Tensor::InitOrtValue(dt, TensorShape(shape), dev_ptr, mem_info, ov);
  return ov;
}

}  // namespace

TEST(PagedAttentionKvFormatCudaTest, FivePresetsNoReExportMatchReference) {
  auto cuda_ep = DefaultCudaExecutionProvider();
  if (cuda_ep == nullptr) {
    GTEST_SKIP() << "CUDA EP unavailable";
  }

  constexpr int64_t kNumHeads = 4;
  constexpr int64_t kKvHeads = 2;
  constexpr int64_t kHeadDim = 256;
  constexpr int64_t kBlockSize = 16;
  constexpr int64_t kNumBlocks = 4;
  constexpr int kSeqLen = 20;  // spans 2 blocks (prefill 19 + decode 1)

  auto base_model = BuildPagedAttentionTestModel(ONNX_NAMESPACE::TensorProto_DataType_BFLOAT16,
                                                 kNumHeads, kKvHeads, kHeadDim, kBlockSize);
  std::string model_bytes;
  ASSERT_TRUE(base_model->ToProto().SerializeToString(&model_bytes));

  std::mt19937 rng(42);
  std::normal_distribution<float> dist(0.0f, 0.5f);
  std::vector<float> q_f32(kSeqLen * kNumHeads * kHeadDim);
  std::vector<float> k_f32(kSeqLen * kKvHeads * kHeadDim);
  std::vector<float> v_f32(kSeqLen * kKvHeads * kHeadDim);
  for (auto& x : q_f32) x = BFloat16(dist(rng)).ToFloat();
  for (auto& x : k_f32) x = BFloat16(dist(rng)).ToFloat();
  for (auto& x : v_f32) x = BFloat16(dist(rng)).ToFloat();

  const auto ref = CpuCausalSdpaRef(q_f32, k_f32, v_f32, kSeqLen, static_cast<int>(kNumHeads),
                                    static_cast<int>(kKvHeads), static_cast<int>(kHeadDim));

  struct PresetCase {
    const char* name;
    float max_abs_tol;
  };
  const PresetCase cases[] = {
      {"bf16k_fp16v", 0.02f},
      {"int8_g64", 0.04f},
      {"fp8_token_head", 0.06f},
      {"nvfp4_g16", 0.18f},
      {"k8v4", 0.16f},
      // Shorthand / non-preset combinations that must agree between caps and kernels.
      {"int8", 0.04f},                                               // per-(token, head) fp32 (experimental path)
      {"int4", 0.25f},                                               // per-(token, head) fp32 (experimental path)
      {"fp8", 0.06f},                                                // PER_TENSOR fp32 scale 1.0 (production path)
      {"k=linear;elem=int8;scale=g64;st=f16;rot=hd|v=int8", 0.04f},  // asymmetric granularity, same storage
  };

  auto ml_dt = [](int32_t dt) -> MLDataType {
    switch (dt) {
      case kDataTypeBFloat16:
        return DataTypeImpl::GetType<BFloat16>();
      case kDataTypeFloat16:
        return DataTypeImpl::GetType<MLFloat16>();
      case kDataTypeInt8:
        return DataTypeImpl::GetType<int8_t>();
      case kDataTypeUint8:
        return DataTypeImpl::GetType<uint8_t>();
#if !defined(DISABLE_FLOAT8_TYPES)
      case kDataTypeFloat8E4M3FN:
        return DataTypeImpl::GetType<Float8E4M3FN>();
#endif
      default:
        return DataTypeImpl::GetType<float>();
    }
  };

  for (const auto& c : cases) {
    SCOPED_TRACE(c.name);
    if (!CudaBuildSupportsKvFormat(c.name, kHeadDim)) {
      GTEST_LOG_(INFO) << "Skipping KV format '" << c.name << "': not enabled in this CUDA build.";
      continue;
    }
    SessionOptions so;
    ASSERT_STATUS_OK(so.config_options.AddConfigEntry(kOrtSessionOptionsKvCachePreset, c.name));
    InferenceSessionWrapper sess{so, GetEnvironment()};
    ASSERT_STATUS_OK(sess.RegisterExecutionProvider(DefaultCudaExecutionProvider()));
    ASSERT_STATUS_OK(sess.Load(model_bytes.data(), static_cast<int>(model_bytes.size())));
    ASSERT_STATUS_OK(sess.Initialize());

    KvCacheFormatPair pair;
    std::string perr;
    ASSERT_TRUE(ParseKvFormatPair(c.name, pair, perr)) << perr;
    const auto kl = pair.k.Layout(kHeadDim, kDataTypeBFloat16);
    const auto vl = pair.v.Layout(kHeadDim, kDataTypeBFloat16);

    const size_t k_bytes = static_cast<size_t>(kNumBlocks * kBlockSize * kKvHeads * kl.data_extent) *
                           KvTensorDataTypeSize(kl.data_type);
    const size_t v_bytes = static_cast<size_t>(kNumBlocks * kBlockSize * kKvHeads * vl.data_extent) *
                           KvTensorDataTypeSize(vl.data_type);
    const size_t ks_bytes = kl.HasSidePlane()
                                ? static_cast<size_t>(kNumBlocks * kBlockSize * kKvHeads * kl.side_extent) *
                                      KvTensorDataTypeSize(kl.side_type)
                                : 0;
    const size_t vs_bytes = vl.HasSidePlane()
                                ? static_cast<size_t>(kNumBlocks * kBlockSize * kKvHeads * vl.side_extent) *
                                      KvTensorDataTypeSize(vl.side_type)
                                : 0;

    void *k_dev = nullptr, *v_dev = nullptr, *ks_dev = nullptr, *vs_dev = nullptr;
    ASSERT_EQ(cudaMalloc(&k_dev, k_bytes), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&v_dev, v_bytes), cudaSuccess);
    ASSERT_EQ(cudaMemset(k_dev, 0, k_bytes), cudaSuccess);
    ASSERT_EQ(cudaMemset(v_dev, 0, v_bytes), cudaSuccess);
    if (ks_bytes > 0) {
      ASSERT_EQ(cudaMalloc(&ks_dev, ks_bytes), cudaSuccess);
      ASSERT_EQ(cudaMemset(ks_dev, 0, ks_bytes), cudaSuccess);
    }
    if (vs_bytes > 0) {
      ASSERT_EQ(cudaMalloc(&vs_dev, vs_bytes), cudaSuccess);
      ASSERT_EQ(cudaMemset(vs_dev, 0, vs_bytes), cudaSuccess);
    }

    auto run_step = [&](int start_tok, int num_tok, std::vector<float>& step_out) {
      std::vector<BFloat16> q_bf(static_cast<size_t>(num_tok) * kNumHeads * kHeadDim);
      std::vector<BFloat16> k_bf(static_cast<size_t>(num_tok) * kKvHeads * kHeadDim);
      std::vector<BFloat16> v_bf(static_cast<size_t>(num_tok) * kKvHeads * kHeadDim);
      for (size_t i = 0; i < q_bf.size(); ++i) q_bf[i] = BFloat16(q_f32[static_cast<size_t>(start_tok) * kNumHeads * kHeadDim + i]);
      for (size_t i = 0; i < k_bf.size(); ++i) k_bf[i] = BFloat16(k_f32[static_cast<size_t>(start_tok) * kKvHeads * kHeadDim + i]);
      for (size_t i = 0; i < v_bf.size(); ++i) v_bf[i] = BFloat16(v_f32[static_cast<size_t>(start_tok) * kKvHeads * kHeadDim + i]);

      std::vector<int32_t> cu_q_h = {0, num_tok};
      std::vector<int32_t> past_h = {start_tok};
      std::vector<int32_t> bt_h = {0, 1, 2, 3};

      void *q_d = nullptr, *k_d = nullptr, *v_d = nullptr, *cu_d = nullptr, *past_d = nullptr, *bt_d = nullptr, *out_d = nullptr;
      ASSERT_EQ(cudaMalloc(&q_d, q_bf.size() * 2), cudaSuccess);
      ASSERT_EQ(cudaMalloc(&k_d, k_bf.size() * 2), cudaSuccess);
      ASSERT_EQ(cudaMalloc(&v_d, v_bf.size() * 2), cudaSuccess);
      ASSERT_EQ(cudaMalloc(&cu_d, 8), cudaSuccess);
      ASSERT_EQ(cudaMalloc(&past_d, 4), cudaSuccess);
      ASSERT_EQ(cudaMalloc(&bt_d, 16), cudaSuccess);
      ASSERT_EQ(cudaMalloc(&out_d, q_bf.size() * 2), cudaSuccess);
      ASSERT_EQ(cudaMemcpy(q_d, q_bf.data(), q_bf.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
      ASSERT_EQ(cudaMemcpy(k_d, k_bf.data(), k_bf.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
      ASSERT_EQ(cudaMemcpy(v_d, v_bf.data(), v_bf.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
      ASSERT_EQ(cudaMemcpy(cu_d, cu_q_h.data(), 8, cudaMemcpyHostToDevice), cudaSuccess);
      ASSERT_EQ(cudaMemcpy(past_d, past_h.data(), 4, cudaMemcpyHostToDevice), cudaSuccess);
      ASSERT_EQ(cudaMemcpy(bt_d, bt_h.data(), 16, cudaMemcpyHostToDevice), cudaSuccess);

      std::unique_ptr<IOBinding> io;
      ASSERT_STATUS_OK(sess.NewIOBinding(&io));
      ASSERT_STATUS_OK(io->BindInput("q", MakeGpuOrtValue({num_tok, kNumHeads * kHeadDim}, DataTypeImpl::GetType<BFloat16>(), q_d)));
      ASSERT_STATUS_OK(io->BindInput("k", MakeGpuOrtValue({num_tok, kKvHeads * kHeadDim}, DataTypeImpl::GetType<BFloat16>(), k_d)));
      ASSERT_STATUS_OK(io->BindInput("v", MakeGpuOrtValue({num_tok, kKvHeads * kHeadDim}, DataTypeImpl::GetType<BFloat16>(), v_d)));
      auto kc_ov = MakeGpuOrtValue({kNumBlocks, kBlockSize, kKvHeads, kl.data_extent}, ml_dt(kl.data_type), k_dev);
      auto vc_ov = MakeGpuOrtValue({kNumBlocks, kBlockSize, kKvHeads, vl.data_extent}, ml_dt(vl.data_type), v_dev);
      ASSERT_STATUS_OK(io->BindInput("past_key_values.0.key", kc_ov));
      ASSERT_STATUS_OK(io->BindInput("past_key_values.0.value", vc_ov));
      ASSERT_STATUS_OK(io->BindInput("cumulative_seqlens_q", MakeGpuOrtValue({2}, DataTypeImpl::GetType<int32_t>(), cu_d)));
      ASSERT_STATUS_OK(io->BindInput("past_seqlens", MakeGpuOrtValue({1}, DataTypeImpl::GetType<int32_t>(), past_d)));
      ASSERT_STATUS_OK(io->BindInput("block_table", MakeGpuOrtValue({1, kNumBlocks}, DataTypeImpl::GetType<int32_t>(), bt_d)));
      ASSERT_STATUS_OK(io->BindOutput("out", MakeGpuOrtValue({num_tok, kNumHeads * kHeadDim}, DataTypeImpl::GetType<BFloat16>(), out_d)));
      ASSERT_STATUS_OK(io->BindOutput("present.0.key", kc_ov));
      ASSERT_STATUS_OK(io->BindOutput("present.0.value", vc_ov));
      if (ks_dev != nullptr) {
        auto ks_ov = MakeGpuOrtValue({kNumBlocks, kBlockSize, kKvHeads, kl.side_extent}, ml_dt(kl.side_type), ks_dev);
        ASSERT_STATUS_OK(io->BindInput("past_key_values.0.key_side", ks_ov));
        ASSERT_STATUS_OK(io->BindOutput("present.0.key_side", ks_ov));
      }
      if (vs_dev != nullptr) {
        auto vs_ov = MakeGpuOrtValue({kNumBlocks, kBlockSize, kKvHeads, vl.side_extent}, ml_dt(vl.side_type), vs_dev);
        ASSERT_STATUS_OK(io->BindInput("past_key_values.0.value_side", vs_ov));
        ASSERT_STATUS_OK(io->BindOutput("present.0.value_side", vs_ov));
      }

      ASSERT_STATUS_OK(sess.Run(*io));
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

      std::vector<BFloat16> out_bf(q_bf.size());
      ASSERT_EQ(cudaMemcpy(out_bf.data(), out_d, out_bf.size() * 2, cudaMemcpyDeviceToHost), cudaSuccess);
      step_out.resize(out_bf.size());
      for (size_t i = 0; i < out_bf.size(); ++i) step_out[i] = out_bf[i].ToFloat();

      cudaFree(q_d);
      cudaFree(k_d);
      cudaFree(v_d);
      cudaFree(cu_d);
      cudaFree(past_d);
      cudaFree(bt_d);
      cudaFree(out_d);
    };

    std::vector<float> prefill_out, decode_out;
    run_step(0, 19, prefill_out);
    run_step(19, 1, decode_out);

    float max_err = 0.0f;
    for (size_t i = 0; i < decode_out.size(); ++i) {
      const float expected = ref[static_cast<size_t>(19) * kNumHeads * kHeadDim + i];
      max_err = MaxAbsErr(max_err, decode_out[i], expected);
    }
    EXPECT_LE(max_err, c.max_abs_tol) << "Preset " << c.name << " max_abs_err=" << max_err;

    cudaFree(k_dev);
    cudaFree(v_dev);
    if (ks_dev) cudaFree(ks_dev);
    if (vs_dev) cudaFree(vs_dev);
  }
}

TEST(PagedAttentionKvFormatCudaTest, TieredDenseStreamingStagedAndZeroCopyMatchAllDevice) {
  auto cuda_ep = DefaultCudaExecutionProvider();
  if (cuda_ep == nullptr) {
    GTEST_SKIP() << "CUDA EP unavailable";
  }

  constexpr int64_t kNumHeads = 4;
  constexpr int64_t kKvHeads = 2;
  constexpr int64_t kHeadDim = 256;
  constexpr int64_t kBlockSize = 16;
  constexpr int64_t kDevBlocks = 2;
  constexpr int64_t kHostBlocks = 2;
  constexpr int kSeqLen = 33;  // 2 host blocks (tokens 0..31) + 1 token in device block 0

  auto base_model = BuildPagedAttentionTestModel(ONNX_NAMESPACE::TensorProto_DataType_BFLOAT16,
                                                 kNumHeads, kKvHeads, kHeadDim, kBlockSize);
  std::string model_bytes;
  ASSERT_TRUE(base_model->ToProto().SerializeToString(&model_bytes));

  std::mt19937 rng(7);
  std::normal_distribution<float> dist(0.0f, 0.5f);
  std::vector<float> q_f32(kSeqLen * kNumHeads * kHeadDim);
  std::vector<float> k_f32(kSeqLen * kKvHeads * kHeadDim);
  std::vector<float> v_f32(kSeqLen * kKvHeads * kHeadDim);
  for (auto& x : q_f32) x = BFloat16(dist(rng)).ToFloat();
  for (auto& x : k_f32) x = BFloat16(dist(rng)).ToFloat();
  for (auto& x : v_f32) x = BFloat16(dist(rng)).ToFloat();

  const auto ref = CpuCausalSdpaRef(q_f32, k_f32, v_f32, kSeqLen, static_cast<int>(kNumHeads),
                                    static_cast<int>(kKvHeads), static_cast<int>(kHeadDim));

  for (const char* dense_mode : {"staged", "zero_copy"}) {
    SCOPED_TRACE(dense_mode);
    SessionOptions so;
    ASSERT_STATUS_OK(so.config_options.AddConfigEntry(kOrtSessionOptionsKvCachePreset, "bf16k_fp16v"));
    ASSERT_STATUS_OK(so.config_options.AddConfigEntry(kOrtSessionOptionsKvCacheStreamedInputs, "past_key_values.0.key"));
    ASSERT_STATUS_OK(so.config_options.AddConfigEntry(kOrtSessionOptionsKvCacheDenseMode, dense_mode));
    InferenceSessionWrapper sess{so, GetEnvironment()};
    ASSERT_STATUS_OK(sess.RegisterExecutionProvider(DefaultCudaExecutionProvider()));
    ASSERT_STATUS_OK(sess.Load(model_bytes.data(), static_cast<int>(model_bytes.size())));
    ASSERT_STATUS_OK(sess.Initialize());

    const size_t blk_elems = static_cast<size_t>(kBlockSize * kKvHeads * kHeadDim);
    const size_t dev_bytes = kDevBlocks * blk_elems * 2;
    const size_t host_bytes = kHostBlocks * blk_elems * 2;

    void *k_dev = nullptr, *v_dev = nullptr;
    void *k_host_h = nullptr, *k_host_d = nullptr, *v_host_h = nullptr, *v_host_d = nullptr;
    ASSERT_EQ(cudaMalloc(&k_dev, dev_bytes), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&v_dev, dev_bytes), cudaSuccess);
    ASSERT_EQ(cudaMemset(k_dev, 0, dev_bytes), cudaSuccess);
    ASSERT_EQ(cudaMemset(v_dev, 0, dev_bytes), cudaSuccess);
    ASSERT_EQ(cudaHostAlloc(&k_host_h, host_bytes, cudaHostAllocMapped | cudaHostAllocPortable), cudaSuccess);
    ASSERT_EQ(cudaHostAlloc(&v_host_h, host_bytes, cudaHostAllocMapped | cudaHostAllocPortable), cudaSuccess);
    ASSERT_EQ(cudaHostGetDevicePointer(&k_host_d, k_host_h, 0), cudaSuccess);
    ASSERT_EQ(cudaHostGetDevicePointer(&v_host_d, v_host_h, 0), cudaSuccess);

    auto* kh_bf = static_cast<BFloat16*>(k_host_h);
    auto* vh_fp = static_cast<MLFloat16*>(v_host_h);
    for (int t = 0; t < 32; ++t) {
      for (int h = 0; h < kKvHeads; ++h) {
        for (int d = 0; d < kHeadDim; ++d) {
          const size_t idx = (static_cast<size_t>(t) * kKvHeads + h) * kHeadDim + d;
          kh_bf[idx] = BFloat16(k_f32[idx]);
          vh_fp[idx] = MLFloat16(v_f32[idx]);
        }
      }
    }

    std::vector<BFloat16> q_bf(kNumHeads * kHeadDim), k_bf(kKvHeads * kHeadDim), v_bf(kKvHeads * kHeadDim);
    for (size_t i = 0; i < q_bf.size(); ++i) q_bf[i] = BFloat16(q_f32[32 * kNumHeads * kHeadDim + i]);
    for (size_t i = 0; i < k_bf.size(); ++i) k_bf[i] = BFloat16(k_f32[32 * kKvHeads * kHeadDim + i]);
    for (size_t i = 0; i < v_bf.size(); ++i) v_bf[i] = BFloat16(v_f32[32 * kKvHeads * kHeadDim + i]);
    std::vector<int32_t> cu_q_h = {0, 1};
    std::vector<int32_t> past_h = {32};
    std::vector<int32_t> bt_h = {static_cast<int32_t>(kDevBlocks + 0), static_cast<int32_t>(kDevBlocks + 1), 0, -1};

    void *q_d = nullptr, *k_d = nullptr, *v_d = nullptr, *cu_d = nullptr, *past_d = nullptr, *bt_d = nullptr, *out_d = nullptr;
    ASSERT_EQ(cudaMalloc(&q_d, q_bf.size() * 2), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&k_d, k_bf.size() * 2), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&v_d, v_bf.size() * 2), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&cu_d, 8), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&past_d, 4), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&bt_d, 16), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&out_d, q_bf.size() * 2), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(q_d, q_bf.data(), q_bf.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(k_d, k_bf.data(), k_bf.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(v_d, v_bf.data(), v_bf.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(cu_d, cu_q_h.data(), 8, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(past_d, past_h.data(), 4, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(bt_d, bt_h.data(), 16, cudaMemcpyHostToDevice), cudaSuccess);

    std::unique_ptr<IOBinding> io;
    ASSERT_STATUS_OK(sess.NewIOBinding(&io));
    ASSERT_STATUS_OK(io->BindInput("q", MakeGpuOrtValue({1, kNumHeads * kHeadDim}, DataTypeImpl::GetType<BFloat16>(), q_d)));
    ASSERT_STATUS_OK(io->BindInput("k", MakeGpuOrtValue({1, kKvHeads * kHeadDim}, DataTypeImpl::GetType<BFloat16>(), k_d)));
    ASSERT_STATUS_OK(io->BindInput("v", MakeGpuOrtValue({1, kKvHeads * kHeadDim}, DataTypeImpl::GetType<BFloat16>(), v_d)));
    auto kc_ov = MakeGpuOrtValue({kDevBlocks, kBlockSize, kKvHeads, kHeadDim}, DataTypeImpl::GetType<BFloat16>(), k_dev);
    auto vc_ov = MakeGpuOrtValue({kDevBlocks, kBlockSize, kKvHeads, kHeadDim}, DataTypeImpl::GetType<MLFloat16>(), v_dev);
    ASSERT_STATUS_OK(io->BindInput("past_key_values.0.key", kc_ov));
    ASSERT_STATUS_OK(io->BindInput("past_key_values.0.value", vc_ov));
    ASSERT_STATUS_OK(io->BindInput("past_key_values.0.key_host", MakeGpuOrtValue({kHostBlocks, kBlockSize, kKvHeads, kHeadDim}, DataTypeImpl::GetType<BFloat16>(), k_host_d)));
    ASSERT_STATUS_OK(io->BindInput("past_key_values.0.value_host", MakeGpuOrtValue({kHostBlocks, kBlockSize, kKvHeads, kHeadDim}, DataTypeImpl::GetType<MLFloat16>(), v_host_d)));
    ASSERT_STATUS_OK(io->BindInput("cumulative_seqlens_q", MakeGpuOrtValue({2}, DataTypeImpl::GetType<int32_t>(), cu_d)));
    ASSERT_STATUS_OK(io->BindInput("past_seqlens", MakeGpuOrtValue({1}, DataTypeImpl::GetType<int32_t>(), past_d)));
    ASSERT_STATUS_OK(io->BindInput("block_table_tiered", MakeGpuOrtValue({1, 4}, DataTypeImpl::GetType<int32_t>(), bt_d)));
    ASSERT_STATUS_OK(io->BindOutput("out", MakeGpuOrtValue({1, kNumHeads * kHeadDim}, DataTypeImpl::GetType<BFloat16>(), out_d)));
    ASSERT_STATUS_OK(io->BindOutput("present.0.key", kc_ov));
    ASSERT_STATUS_OK(io->BindOutput("present.0.value", vc_ov));

    ASSERT_STATUS_OK(sess.Run(*io));
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    std::vector<BFloat16> out_bf(q_bf.size());
    ASSERT_EQ(cudaMemcpy(out_bf.data(), out_d, out_bf.size() * 2, cudaMemcpyDeviceToHost), cudaSuccess);
    float max_err = 0.0f;
    for (size_t i = 0; i < out_bf.size(); ++i) {
      max_err = MaxAbsErr(max_err, out_bf[i].ToFloat(), ref[32 * kNumHeads * kHeadDim + i]);
    }
    EXPECT_LE(max_err, 0.02f) << "Tiered dense_mode=" << dense_mode << " max_abs_err=" << max_err;

    cudaFree(q_d);
    cudaFree(k_d);
    cudaFree(v_d);
    cudaFree(cu_d);
    cudaFree(past_d);
    cudaFree(bt_d);
    cudaFree(out_d);
    cudaFree(k_dev);
    cudaFree(v_dev);
    cudaFreeHost(k_host_h);
    cudaFreeHost(v_host_h);
  }
}

// Quantized formats with side planes + host tiering (the side planes must be tiered too). The staged result must not
// depend on the stage budget: pages beyond it are read from the host directly, and sequences that share a prefix
// share its stage slots, so a stage sized to the distinct pages suffices.
TEST(PagedAttentionKvFormatCudaTest, TieredQuantizedStreamingStageBudgetAndSharedPrefix) {
  if (DefaultCudaExecutionProvider() == nullptr) {
    GTEST_SKIP() << "CUDA EP unavailable";
  }
  constexpr int64_t kNumHeads = 4;
  constexpr int64_t kKvHeads = 2;
  constexpr int64_t kHeadDim = 256;
  constexpr int64_t kBlockSize = 16;
  constexpr int64_t kHostBlocks = 2;
  constexpr int kSeqLen = 33;  // tokens 0..31 in two host blocks, token 32 appended to device block 0

  auto base_model = BuildPagedAttentionTestModel(ONNX_NAMESPACE::TensorProto_DataType_BFLOAT16,
                                                 kNumHeads, kKvHeads, kHeadDim, kBlockSize);
  std::string model_bytes;
  ASSERT_TRUE(base_model->ToProto().SerializeToString(&model_bytes));

  std::mt19937 rng(11);
  std::normal_distribution<float> dist(0.0f, 0.5f);
  std::vector<float> q_f32(kSeqLen * kNumHeads * kHeadDim), k_f32(kSeqLen * kKvHeads * kHeadDim),
      v_f32(kSeqLen * kKvHeads * kHeadDim);
  for (auto& x : q_f32) x = BFloat16(dist(rng)).ToFloat();
  for (auto& x : k_f32) x = BFloat16(dist(rng)).ToFloat();
  for (auto& x : v_f32) x = BFloat16(dist(rng)).ToFloat();
  const auto ref = CpuCausalSdpaRef(q_f32, k_f32, v_f32, kSeqLen, static_cast<int>(kNumHeads),
                                    static_cast<int>(kKvHeads), static_cast<int>(kHeadDim));

  auto ml_dt = [](int32_t dt) -> MLDataType {
    switch (dt) {
      case kDataTypeInt8:
        return DataTypeImpl::GetType<int8_t>();
      case kDataTypeUint8:
        return DataTypeImpl::GetType<uint8_t>();
#if !defined(DISABLE_FLOAT8_TYPES)
      case kDataTypeFloat8E4M3FN:
        return DataTypeImpl::GetType<Float8E4M3FN>();
#endif
      case kDataTypeFloat16:
        return DataTypeImpl::GetType<MLFloat16>();
      default:
        return DataTypeImpl::GetType<BFloat16>();
    }
  };
  auto upload = [](const std::vector<float>& src, size_t offset, size_t count) {
    std::vector<BFloat16> tmp(count);
    for (size_t i = 0; i < count; ++i) tmp[i] = BFloat16(src[offset + i]);
    void* d = nullptr;
    ORT_ENFORCE(cudaMalloc(&d, count * 2) == cudaSuccess);
    ORT_ENFORCE(cudaMemcpy(d, tmp.data(), count * 2, cudaMemcpyHostToDevice) == cudaSuccess);
    return d;
  };
  auto upload_i32 = [](const std::vector<int32_t>& v) {
    void* d = nullptr;
    ORT_ENFORCE(cudaMalloc(&d, v.size() * 4) == cudaSuccess);
    ORT_ENFORCE(cudaMemcpy(d, v.data(), v.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess);
    return d;
  };

  for (const char* preset : {"int8_g64", "k8v4", "k4v2_cptc"}) {
    SCOPED_TRACE(preset);
    if (!CudaBuildSupportsKvFormat(preset, kHeadDim)) {
      GTEST_LOG_(INFO) << "Skipping KV format '" << preset << "': not enabled in this CUDA build.";
      continue;
    }
    KvCacheFormatPair pair;
    ASSERT_TRUE(ResolveKvPreset(preset, pair));
    // Per-tensor layout: K data, V data, K side, V side.
    const KvRowLayout rows[4] = {pair.k.Layout(kHeadDim), pair.v.Layout(kHeadDim), pair.k.Layout(kHeadDim),
                                 pair.v.Layout(kHeadDim)};
    auto extent = [&](int t) { return t < 2 ? rows[t].data_extent : rows[t].side_extent; };
    auto dtype = [&](int t) { return t < 2 ? rows[t].data_type : rows[t].side_type; };
    auto block_bytes = [&](int t) {
      return static_cast<size_t>(kBlockSize * kKvHeads * extent(t)) * KvTensorDataTypeSize(dtype(t));
    };
    const char* in_names[4] = {"past_key_values.0.key", "past_key_values.0.value", "past_key_values.0.key_side",
                               "past_key_values.0.value_side"};
    const char* out_names[4] = {"present.0.key", "present.0.value", "present.0.key_side", "present.0.value_side"};

    // 1) Encode the 32-token prefix with a device-only session, then move blocks 0/1 to mapped host memory.
    void* host_h[4] = {};
    void* host_d[4] = {};
    {
      SessionOptions so;
      ASSERT_STATUS_OK(so.config_options.AddConfigEntry(kOrtSessionOptionsKvCachePreset, preset));
      InferenceSessionWrapper sess{so, GetEnvironment()};
      ASSERT_STATUS_OK(sess.RegisterExecutionProvider(DefaultCudaExecutionProvider()));
      ASSERT_STATUS_OK(sess.Load(model_bytes.data(), static_cast<int>(model_bytes.size())));
      ASSERT_STATUS_OK(sess.Initialize());
      constexpr int64_t kBlocks = 4;
      void* dev[4] = {};
      std::unique_ptr<IOBinding> io;
      ASSERT_STATUS_OK(sess.NewIOBinding(&io));
      for (int t = 0; t < 4; ++t) {
        ASSERT_EQ(cudaMalloc(&dev[t], kBlocks * block_bytes(t)), cudaSuccess);
        ASSERT_EQ(cudaMemset(dev[t], 0, kBlocks * block_bytes(t)), cudaSuccess);
        auto ov = MakeGpuOrtValue({kBlocks, kBlockSize, kKvHeads, extent(t)}, ml_dt(dtype(t)), dev[t]);
        ASSERT_STATUS_OK(io->BindInput(in_names[t], ov));
        ASSERT_STATUS_OK(io->BindOutput(out_names[t], ov));
      }
      void* q_d = upload(q_f32, 0, 32 * kNumHeads * kHeadDim);
      void* k_d = upload(k_f32, 0, 32 * kKvHeads * kHeadDim);
      void* v_d = upload(v_f32, 0, 32 * kKvHeads * kHeadDim);
      void* cu_d = upload_i32({0, 32});
      void* past_d = upload_i32({0});
      void* bt_d = upload_i32({0, 1, 2, 3});
      void* out_d = nullptr;
      ASSERT_EQ(cudaMalloc(&out_d, 32 * kNumHeads * kHeadDim * 2), cudaSuccess);
      ASSERT_STATUS_OK(io->BindInput("q", MakeGpuOrtValue({32, kNumHeads * kHeadDim}, ml_dt(0), q_d)));
      ASSERT_STATUS_OK(io->BindInput("k", MakeGpuOrtValue({32, kKvHeads * kHeadDim}, ml_dt(0), k_d)));
      ASSERT_STATUS_OK(io->BindInput("v", MakeGpuOrtValue({32, kKvHeads * kHeadDim}, ml_dt(0), v_d)));
      ASSERT_STATUS_OK(io->BindInput("cumulative_seqlens_q", MakeGpuOrtValue({2}, DataTypeImpl::GetType<int32_t>(), cu_d)));
      ASSERT_STATUS_OK(io->BindInput("past_seqlens", MakeGpuOrtValue({1}, DataTypeImpl::GetType<int32_t>(), past_d)));
      ASSERT_STATUS_OK(io->BindInput("block_table", MakeGpuOrtValue({1, 4}, DataTypeImpl::GetType<int32_t>(), bt_d)));
      ASSERT_STATUS_OK(io->BindOutput("out", MakeGpuOrtValue({32, kNumHeads * kHeadDim}, ml_dt(0), out_d)));
      ASSERT_STATUS_OK(sess.Run(*io));
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      for (int t = 0; t < 4; ++t) {
        const size_t bytes = kHostBlocks * block_bytes(t);
        ASSERT_EQ(cudaHostAlloc(&host_h[t], bytes, cudaHostAllocMapped | cudaHostAllocPortable), cudaSuccess);
        ASSERT_EQ(cudaHostGetDevicePointer(&host_d[t], host_h[t], 0), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(host_h[t], dev[t], bytes, cudaMemcpyDeviceToHost), cudaSuccess);
        cudaFree(dev[t]);
      }
      for (void* p : {q_d, k_d, v_d, cu_d, past_d, bt_d, out_d}) cudaFree(p);
    }

    // 2) Compare CPTC host-tier reads with the same sealed pages on device. "partial_stage" stages one host page and reads
    // the other from the host; "shared_prefix" decodes two sequences that share both host pages with a stage that
    // holds exactly the two distinct pages.
    const size_t one_block = block_bytes(0) + block_bytes(1) + block_bytes(2) + block_bytes(3);
    const bool cptc = pair.k.encoding == KvEncoding::kCptc;
    std::vector<BFloat16> device_out;
    for (const char* mode : {"device", "staged", "zero_copy", "partial_stage", "shared_prefix"}) {
      SCOPED_TRACE(mode);
      const std::string_view m = mode;
      const bool tiered = m != "device";
      if (!tiered && !cptc) continue;
      const int batch_rows = m == "shared_prefix" ? 2 : 1;
      SessionOptions so;
      ASSERT_STATUS_OK(so.config_options.AddConfigEntry(kOrtSessionOptionsKvCachePreset, preset));
      ASSERT_STATUS_OK(so.config_options.AddConfigEntry(kOrtSessionOptionsKvCacheStrict, "1"));
      if (tiered) {
        ASSERT_STATUS_OK(so.config_options.AddConfigEntry(kOrtSessionOptionsKvCacheStreamedInputs, "past_key_values.0.key"));
        ASSERT_STATUS_OK(so.config_options.AddConfigEntry(kOrtSessionOptionsKvCacheDenseMode,
                                                          m == "zero_copy" ? "zero_copy" : "staged"));
      }
      if (m == "partial_stage" || m == "shared_prefix") {
        const size_t stage_bytes = (m == "partial_stage" ? 1 : 2) * one_block;
        ASSERT_STATUS_OK(so.config_options.AddConfigEntry(kOrtSessionOptionsKvCacheStageBytes,
                                                          std::to_string(stage_bytes).c_str()));
      }
      InferenceSessionWrapper sess{so, GetEnvironment()};
      ASSERT_STATUS_OK(sess.RegisterExecutionProvider(DefaultCudaExecutionProvider()));
      ASSERT_STATUS_OK(sess.Load(model_bytes.data(), static_cast<int>(model_bytes.size())));
      ASSERT_STATUS_OK(sess.Initialize());

      const int64_t dev_blocks = tiered ? 2 : 2 + kHostBlocks;
      void* dev[4] = {};
      std::unique_ptr<IOBinding> io;
      ASSERT_STATUS_OK(sess.NewIOBinding(&io));
      for (int t = 0; t < 4; ++t) {
        ASSERT_EQ(cudaMalloc(&dev[t], dev_blocks * block_bytes(t)), cudaSuccess);
        ASSERT_EQ(cudaMemset(dev[t], 0, dev_blocks * block_bytes(t)), cudaSuccess);
        auto ov = MakeGpuOrtValue({dev_blocks, kBlockSize, kKvHeads, extent(t)}, ml_dt(dtype(t)), dev[t]);
        ASSERT_STATUS_OK(io->BindInput(in_names[t], ov));
        ASSERT_STATUS_OK(io->BindOutput(out_names[t], ov));
        if (tiered) {
          ASSERT_STATUS_OK(io->BindInput(std::string(in_names[t]) + "_host",
                                         MakeGpuOrtValue({kHostBlocks, kBlockSize, kKvHeads, extent(t)},
                                                         ml_dt(dtype(t)), host_d[t])));
        } else {
          ASSERT_EQ(cudaMemcpy(dev[t], host_h[t], kHostBlocks * block_bytes(t), cudaMemcpyHostToDevice), cudaSuccess);
        }
      }
      // Every row appends the same token 32 into its own device block after the shared host prefix.
      std::vector<float> q_rows, k_rows, v_rows;
      std::vector<int32_t> cu = {0}, past, bt;
      for (int r = 0; r < batch_rows; ++r) {
        q_rows.insert(q_rows.end(), q_f32.begin() + 32 * kNumHeads * kHeadDim, q_f32.begin() + 33 * kNumHeads * kHeadDim);
        k_rows.insert(k_rows.end(), k_f32.begin() + 32 * kKvHeads * kHeadDim, k_f32.begin() + 33 * kKvHeads * kHeadDim);
        v_rows.insert(v_rows.end(), v_f32.begin() + 32 * kKvHeads * kHeadDim, v_f32.begin() + 33 * kKvHeads * kHeadDim);
        cu.push_back(r + 1);
        past.push_back(32);
        if (tiered) {
          bt.insert(bt.end(), {static_cast<int32_t>(dev_blocks), static_cast<int32_t>(dev_blocks + 1), r, -1});
        } else {
          bt.insert(bt.end(), {0, 1, static_cast<int32_t>(kHostBlocks) + r, -1});
        }
      }
      void* q_d = upload(q_rows, 0, q_rows.size());
      void* k_d = upload(k_rows, 0, k_rows.size());
      void* v_d = upload(v_rows, 0, v_rows.size());
      void* cu_d = upload_i32(cu);
      void* past_d = upload_i32(past);
      void* bt_d = upload_i32(bt);
      void* out_d = nullptr;
      ASSERT_EQ(cudaMalloc(&out_d, batch_rows * kNumHeads * kHeadDim * 2), cudaSuccess);
      ASSERT_STATUS_OK(io->BindInput("q", MakeGpuOrtValue({batch_rows, kNumHeads * kHeadDim}, ml_dt(0), q_d)));
      ASSERT_STATUS_OK(io->BindInput("k", MakeGpuOrtValue({batch_rows, kKvHeads * kHeadDim}, ml_dt(0), k_d)));
      ASSERT_STATUS_OK(io->BindInput("v", MakeGpuOrtValue({batch_rows, kKvHeads * kHeadDim}, ml_dt(0), v_d)));
      ASSERT_STATUS_OK(io->BindInput("cumulative_seqlens_q", MakeGpuOrtValue({batch_rows + 1}, DataTypeImpl::GetType<int32_t>(), cu_d)));
      ASSERT_STATUS_OK(io->BindInput("past_seqlens", MakeGpuOrtValue({batch_rows}, DataTypeImpl::GetType<int32_t>(), past_d)));
      ASSERT_STATUS_OK(io->BindInput(tiered ? "block_table_tiered" : "block_table",
                                     MakeGpuOrtValue({batch_rows, 4}, DataTypeImpl::GetType<int32_t>(), bt_d)));
      ASSERT_STATUS_OK(io->BindOutput("out", MakeGpuOrtValue({batch_rows, kNumHeads * kHeadDim}, ml_dt(0), out_d)));

      // Run twice: a second step must not report an error left behind by the first.
      for (int step = 0; step < 2; ++step) {
        ASSERT_STATUS_OK(sess.Run(*io));
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        std::vector<BFloat16> out_bf(batch_rows * kNumHeads * kHeadDim);
        ASSERT_EQ(cudaMemcpy(out_bf.data(), out_d, out_bf.size() * 2, cudaMemcpyDeviceToHost), cudaSuccess);
        if (!tiered) device_out = out_bf;
        float max_err = 0.0f;
        for (size_t i = 0; i < out_bf.size(); ++i) {
          const float expected = ref[32 * kNumHeads * kHeadDim + i % (kNumHeads * kHeadDim)];
          max_err = MaxAbsErr(max_err, out_bf[i].ToFloat(), expected);
          if (cptc && tiered) {
            EXPECT_EQ(out_bf[i].val, device_out[i % device_out.size()].val) << i;
          }
        }
        EXPECT_LE(max_err, std::string_view(preset) == "int8_g64" ? 0.04f : 0.16f) << "max_abs_err=" << max_err;
      }
      for (void* p : {q_d, k_d, v_d, cu_d, past_d, bt_d, out_d}) cudaFree(p);
      for (void* p : dev) cudaFree(p);
    }
    for (void* p : host_h) cudaFreeHost(p);
  }
}

// attention_metadata[2] == -2 (append-only) on the runtime-format path appends the new tokens and returns zeros,
// with both device-only and host-tiered caches; the next step then attends over the appended tokens.
TEST(PagedAttentionKvFormatCudaTest, AppendOnlyMetadataAppendsAndReturnsZeros) {
  if (DefaultCudaExecutionProvider() == nullptr) {
    GTEST_SKIP() << "CUDA EP unavailable";
  }
  constexpr int64_t kNumHeads = 4, kKvHeads = 2, kHeadDim = 256, kBlockSize = 16;
  constexpr int kSeqLen = 34;
  const int64_t q_width = kNumHeads * kHeadDim;
  const int64_t kv_width = kKvHeads * kHeadDim;
  auto base_model = BuildPagedAttentionTestModel(ONNX_NAMESPACE::TensorProto_DataType_BFLOAT16, kNumHeads, kKvHeads,
                                                 kHeadDim, kBlockSize, /*sparse_paged=*/false, /*with_metadata=*/true);
  std::string model_bytes;
  ASSERT_TRUE(base_model->ToProto().SerializeToString(&model_bytes));

  std::mt19937 rng(5);
  std::normal_distribution<float> dist(0.0f, 0.5f);
  std::vector<float> q_f32(kSeqLen * q_width), k_f32(kSeqLen * kv_width), v_f32(kSeqLen * kv_width);
  for (auto* vec : {&q_f32, &k_f32, &v_f32}) {
    for (auto& x : *vec) x = BFloat16(dist(rng)).ToFloat();
  }
  const auto ref = CpuCausalSdpaRef(q_f32, k_f32, v_f32, kSeqLen, static_cast<int>(kNumHeads),
                                    static_cast<int>(kKvHeads), static_cast<int>(kHeadDim));
  const size_t blk_elems = static_cast<size_t>(kBlockSize * kv_width);

  for (const bool host_tier : {false, true}) {
    SCOPED_TRACE(host_tier ? "host-tiered" : "device");
    SessionOptions so;
    ASSERT_STATUS_OK(so.config_options.AddConfigEntry(kOrtSessionOptionsKvCachePreset, "bf16k_fp16v"));
    if (host_tier) {
      ASSERT_STATUS_OK(so.config_options.AddConfigEntry(kOrtSessionOptionsKvCacheStreamedInputs,
                                                        "past_key_values.0.key"));
    }
    InferenceSessionWrapper sess{so, GetEnvironment()};
    ASSERT_STATUS_OK(sess.RegisterExecutionProvider(DefaultCudaExecutionProvider()));
    ASSERT_STATUS_OK(sess.Load(model_bytes.data(), static_cast<int>(model_bytes.size())));
    ASSERT_STATUS_OK(sess.Initialize());

    // Device-only: 4 device blocks, append-only prefill of tokens 0..19, then decode token 20.
    // Host-tiered: tokens 0..31 in 2 host blocks, append-only token 32 into device block 0, then decode token 33.
    const int64_t dev_blocks = host_tier ? 2 : 4;
    const int64_t host_blocks = 2;
    const int prefix = host_tier ? 32 : 0;
    const int append_len = host_tier ? 1 : 20;
    const int decode_pos = prefix + append_len;
    const std::vector<int32_t> bt = host_tier ? std::vector<int32_t>{2, 3, 0, -1} : std::vector<int32_t>{0, 1, 2, 3};

    void* k_dev = UploadToDevice(std::vector<BFloat16>(dev_blocks * blk_elems, BFloat16(0.0f)));
    void* v_dev = UploadToDevice(std::vector<MLFloat16>(dev_blocks * blk_elems, MLFloat16(0.0f)));
    void *k_host_h = nullptr, *v_host_h = nullptr, *k_host_d = nullptr, *v_host_d = nullptr;
    if (host_tier) {
      ASSERT_EQ(cudaHostAlloc(&k_host_h, host_blocks * blk_elems * 2, cudaHostAllocMapped | cudaHostAllocPortable),
                cudaSuccess);
      ASSERT_EQ(cudaHostAlloc(&v_host_h, host_blocks * blk_elems * 2, cudaHostAllocMapped | cudaHostAllocPortable),
                cudaSuccess);
      ASSERT_EQ(cudaHostGetDevicePointer(&k_host_d, k_host_h, 0), cudaSuccess);
      ASSERT_EQ(cudaHostGetDevicePointer(&v_host_d, v_host_h, 0), cudaSuccess);
      for (size_t i = 0; i < static_cast<size_t>(prefix) * kv_width; ++i) {
        static_cast<BFloat16*>(k_host_h)[i] = BFloat16(k_f32[i]);
        static_cast<MLFloat16*>(v_host_h)[i] = MLFloat16(v_f32[i]);
      }
    }

    auto run_step = [&](int start, int count, bool append_only, std::vector<float>& out) {
      void* q_d = UploadToDevice(ToBf16(q_f32, start * q_width, count * q_width));
      void* k_d = UploadToDevice(ToBf16(k_f32, start * kv_width, count * kv_width));
      void* v_d = UploadToDevice(ToBf16(v_f32, start * kv_width, count * kv_width));
      void* cu_d = UploadToDevice(std::vector<int32_t>{0, count});
      void* past_d = UploadToDevice(std::vector<int32_t>{start});
      void* bt_d = UploadToDevice(bt);
      void* out_d = UploadToDevice(std::vector<BFloat16>(count * q_width, BFloat16(1.0f)));
      std::vector<int32_t> metadata = {count, start + count, append_only ? -2 : 0};
      std::unique_ptr<IOBinding> io;
      ASSERT_STATUS_OK(sess.NewIOBinding(&io));
      ASSERT_STATUS_OK(io->BindInput("q", MakeGpuOrtValue({count, q_width}, DataTypeImpl::GetType<BFloat16>(), q_d)));
      ASSERT_STATUS_OK(io->BindInput("k", MakeGpuOrtValue({count, kv_width}, DataTypeImpl::GetType<BFloat16>(), k_d)));
      ASSERT_STATUS_OK(io->BindInput("v", MakeGpuOrtValue({count, kv_width}, DataTypeImpl::GetType<BFloat16>(), v_d)));
      auto kc = MakeGpuOrtValue({dev_blocks, kBlockSize, kKvHeads, kHeadDim}, DataTypeImpl::GetType<BFloat16>(), k_dev);
      auto vc = MakeGpuOrtValue({dev_blocks, kBlockSize, kKvHeads, kHeadDim}, DataTypeImpl::GetType<MLFloat16>(), v_dev);
      ASSERT_STATUS_OK(io->BindInput("past_key_values.0.key", kc));
      ASSERT_STATUS_OK(io->BindInput("past_key_values.0.value", vc));
      ASSERT_STATUS_OK(io->BindOutput("present.0.key", kc));
      ASSERT_STATUS_OK(io->BindOutput("present.0.value", vc));
      if (host_tier) {
        ASSERT_STATUS_OK(io->BindInput("past_key_values.0.key_host",
                                       MakeGpuOrtValue({host_blocks, kBlockSize, kKvHeads, kHeadDim},
                                                       DataTypeImpl::GetType<BFloat16>(), k_host_d)));
        ASSERT_STATUS_OK(io->BindInput("past_key_values.0.value_host",
                                       MakeGpuOrtValue({host_blocks, kBlockSize, kKvHeads, kHeadDim},
                                                       DataTypeImpl::GetType<MLFloat16>(), v_host_d)));
      }
      ASSERT_STATUS_OK(io->BindInput("cumulative_seqlens_q", MakeGpuOrtValue({2}, DataTypeImpl::GetType<int32_t>(), cu_d)));
      ASSERT_STATUS_OK(io->BindInput("past_seqlens", MakeGpuOrtValue({1}, DataTypeImpl::GetType<int32_t>(), past_d)));
      ASSERT_STATUS_OK(io->BindInput(host_tier ? "block_table_tiered" : "block_table",
                                     MakeGpuOrtValue({1, 4}, DataTypeImpl::GetType<int32_t>(), bt_d)));
      ASSERT_STATUS_OK(io->BindInput("attention_metadata",
                                     MakeCpuOrtValue({3}, DataTypeImpl::GetType<int32_t>(), metadata.data())));
      ASSERT_STATUS_OK(io->BindOutput("out", MakeGpuOrtValue({count, q_width}, DataTypeImpl::GetType<BFloat16>(), out_d)));
      ASSERT_STATUS_OK(sess.Run(*io));
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      const auto out_bf = DownloadFromDevice<BFloat16>(out_d, static_cast<size_t>(count * q_width));
      out.resize(out_bf.size());
      for (size_t i = 0; i < out_bf.size(); ++i) out[i] = out_bf[i].ToFloat();
      for (void* p : {q_d, k_d, v_d, cu_d, past_d, bt_d, out_d}) cudaFree(p);
    };

    std::vector<float> append_out, decode_out;
    run_step(prefix, append_len, /*append_only=*/true, append_out);
    for (float x : append_out) ASSERT_EQ(x, 0.0f);
    run_step(decode_pos, 1, /*append_only=*/false, decode_out);
    float max_err = 0.0f;
    for (size_t i = 0; i < decode_out.size(); ++i) {
      max_err = MaxAbsErr(max_err, decode_out[i], ref[static_cast<size_t>(decode_pos) * q_width + i]);
    }
    EXPECT_LE(max_err, 0.02f) << "max_abs_err=" << max_err;

    cudaFree(k_dev);
    cudaFree(v_dev);
    if (k_host_h != nullptr) cudaFreeHost(k_host_h);
    if (v_host_h != nullptr) cudaFreeHost(v_host_h);
  }
}

// An all-linear (-2) tree_parent_ids input is plain causal attention on the runtime-format path, as on the standard
// path; real tree rows are rejected. (The graph rewrite itself refuses tree inputs, so the node is built by hand.)
TEST(PagedAttentionKvFormatCudaTest, AllLinearTreeParentIdsRunOnRuntimeFormatPath) {
  if (DefaultCudaExecutionProvider() == nullptr) {
    GTEST_SKIP() << "CUDA EP unavailable";
  }
  constexpr int64_t kNumHeads = 4, kKvHeads = 2, kHeadDim = 256, kBlockSize = 16, kNumBlocks = 2;
  constexpr int kSeqLen = 20;
  const int64_t q_width = kNumHeads * kHeadDim;
  const int64_t kv_width = kKvHeads * kHeadDim;
  auto model = BuildPagedAttentionTestModel(ONNX_NAMESPACE::TensorProto_DataType_BFLOAT16, kNumHeads, kKvHeads,
                                            kHeadDim, kBlockSize);
  bool modified = false;
  ASSERT_STATUS_OK(ApplyKvLayout(model->MainGraph(), {{kOrtSessionOptionsKvCachePreset, "bf16k_fp16v"}}, modified));
  ASSERT_TRUE(modified);
  AttachNodeInput(model->MainGraph(), "PagedAttention", 23, "tree_parent_ids",
                  MakeTp(ONNX_NAMESPACE::TensorProto_DataType_INT32, {-1}, {"num_tokens"}));
  std::string model_bytes;
  ASSERT_TRUE(model->ToProto().SerializeToString(&model_bytes));

  std::mt19937 rng(17);
  std::normal_distribution<float> dist(0.0f, 0.5f);
  std::vector<float> q_f32(kSeqLen * q_width), k_f32(kSeqLen * kv_width), v_f32(kSeqLen * kv_width);
  for (auto* vec : {&q_f32, &k_f32, &v_f32}) {
    for (auto& x : *vec) x = BFloat16(dist(rng)).ToFloat();
  }
  const auto ref = CpuCausalSdpaRef(q_f32, k_f32, v_f32, kSeqLen, static_cast<int>(kNumHeads),
                                    static_cast<int>(kKvHeads), static_cast<int>(kHeadDim));

  SessionOptions so;
  InferenceSessionWrapper sess{so, GetEnvironment()};
  ASSERT_STATUS_OK(sess.RegisterExecutionProvider(DefaultCudaExecutionProvider()));
  ASSERT_STATUS_OK(sess.Load(model_bytes.data(), static_cast<int>(model_bytes.size())));
  ASSERT_STATUS_OK(sess.Initialize());

  for (const bool linear : {true, false}) {
    SCOPED_TRACE(linear ? "all-linear" : "tree rows");
    const size_t cache_elems = static_cast<size_t>(kNumBlocks * kBlockSize * kv_width);
    void* k_dev = UploadToDevice(std::vector<BFloat16>(cache_elems, BFloat16(0.0f)));
    void* v_dev = UploadToDevice(std::vector<MLFloat16>(cache_elems, MLFloat16(0.0f)));
    void* q_d = UploadToDevice(ToBf16(q_f32, 0, q_f32.size()));
    void* k_d = UploadToDevice(ToBf16(k_f32, 0, k_f32.size()));
    void* v_d = UploadToDevice(ToBf16(v_f32, 0, v_f32.size()));
    void* cu_d = UploadToDevice(std::vector<int32_t>{0, kSeqLen});
    void* past_d = UploadToDevice(std::vector<int32_t>{0});
    void* bt_d = UploadToDevice(std::vector<int32_t>{0, 1});
    std::vector<int32_t> parents(kSeqLen, -2);
    if (!linear) {
      parents[0] = -1;
      for (int t = 1; t < kSeqLen; ++t) parents[t] = t - 1;
    }
    void* tree_d = UploadToDevice(parents);
    void* out_d = UploadToDevice(std::vector<BFloat16>(kSeqLen * q_width, BFloat16(0.0f)));
    std::unique_ptr<IOBinding> io;
    ASSERT_STATUS_OK(sess.NewIOBinding(&io));
    auto bf16 = DataTypeImpl::GetType<BFloat16>();
    auto i32 = DataTypeImpl::GetType<int32_t>();
    ASSERT_STATUS_OK(io->BindInput("q", MakeGpuOrtValue({kSeqLen, q_width}, bf16, q_d)));
    ASSERT_STATUS_OK(io->BindInput("k", MakeGpuOrtValue({kSeqLen, kv_width}, bf16, k_d)));
    ASSERT_STATUS_OK(io->BindInput("v", MakeGpuOrtValue({kSeqLen, kv_width}, bf16, v_d)));
    auto kc = MakeGpuOrtValue({kNumBlocks, kBlockSize, kKvHeads, kHeadDim}, bf16, k_dev);
    auto vc = MakeGpuOrtValue({kNumBlocks, kBlockSize, kKvHeads, kHeadDim}, DataTypeImpl::GetType<MLFloat16>(), v_dev);
    ASSERT_STATUS_OK(io->BindInput("past_key_values.0.key", kc));
    ASSERT_STATUS_OK(io->BindInput("past_key_values.0.value", vc));
    ASSERT_STATUS_OK(io->BindOutput("present.0.key", kc));
    ASSERT_STATUS_OK(io->BindOutput("present.0.value", vc));
    ASSERT_STATUS_OK(io->BindInput("cumulative_seqlens_q", MakeGpuOrtValue({2}, i32, cu_d)));
    ASSERT_STATUS_OK(io->BindInput("past_seqlens", MakeGpuOrtValue({1}, i32, past_d)));
    ASSERT_STATUS_OK(io->BindInput("block_table", MakeGpuOrtValue({1, kNumBlocks}, i32, bt_d)));
    ASSERT_STATUS_OK(io->BindInput("tree_parent_ids", MakeGpuOrtValue({kSeqLen}, i32, tree_d)));
    ASSERT_STATUS_OK(io->BindOutput("out", MakeGpuOrtValue({kSeqLen, q_width}, bf16, out_d)));
    const auto st = sess.Run(*io);
    if (linear) {
      ASSERT_STATUS_OK(st);
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      const auto out_bf = DownloadFromDevice<BFloat16>(out_d, static_cast<size_t>(kSeqLen * q_width));
      float max_err = 0.0f;
      for (size_t i = 0; i < out_bf.size(); ++i) max_err = MaxAbsErr(max_err, out_bf[i].ToFloat(), ref[i]);
      EXPECT_LE(max_err, 0.02f) << "max_abs_err=" << max_err;
    } else {
      ASSERT_FALSE(st.IsOK());
      EXPECT_NE(st.ErrorMessage().find("tree_parent_ids"), std::string::npos) << st.ErrorMessage();
    }
    for (void* p : {k_dev, v_dev, q_d, k_d, v_d, cu_d, past_d, bt_d, tree_d, out_d}) cudaFree(p);
  }
}

// Concurrent Run() calls on one session (each on its own stream) with different host-tier prefixes: the dense
// staging buffer belongs to the call, so neither run can read the other's staged pages.
TEST(PagedAttentionKvFormatCudaTest, TieredStagingIsPerRunUnderConcurrentRuns) {
  if (DefaultCudaExecutionProvider() == nullptr) {
    GTEST_SKIP() << "CUDA EP unavailable";
  }
  constexpr int64_t kNumHeads = 4, kKvHeads = 2, kHeadDim = 256, kBlockSize = 16, kDevBlocks = 2, kHostBlocks = 2;
  constexpr int kSeqLen = 33;
  constexpr int kThreads = 2;
  constexpr int kIterations = 16;
  const int64_t q_width = kNumHeads * kHeadDim;
  const int64_t kv_width = kKvHeads * kHeadDim;
  const size_t blk_elems = static_cast<size_t>(kBlockSize * kv_width);

  auto base_model = BuildPagedAttentionTestModel(ONNX_NAMESPACE::TensorProto_DataType_BFLOAT16, kNumHeads, kKvHeads,
                                                 kHeadDim, kBlockSize);
  std::string model_bytes;
  ASSERT_TRUE(base_model->ToProto().SerializeToString(&model_bytes));
  SessionOptions so;
  ASSERT_STATUS_OK(so.config_options.AddConfigEntry(kOrtSessionOptionsKvCachePreset, "bf16k_fp16v"));
  ASSERT_STATUS_OK(so.config_options.AddConfigEntry(kOrtSessionOptionsKvCacheStreamedInputs, "past_key_values.0.key"));
  ASSERT_STATUS_OK(so.config_options.AddConfigEntry(kOrtSessionOptionsKvCacheDenseMode, "staged"));
  InferenceSessionWrapper sess{so, GetEnvironment()};
  ASSERT_STATUS_OK(sess.RegisterExecutionProvider(DefaultCudaExecutionProvider()));
  ASSERT_STATUS_OK(sess.Load(model_bytes.data(), static_cast<int>(model_bytes.size())));
  ASSERT_STATUS_OK(sess.Initialize());

  struct Worker {
    std::vector<float> ref;
    std::unique_ptr<IOBinding> io;
    std::vector<void*> device_buffers;
    void* k_host_h = nullptr;
    void* v_host_h = nullptr;
    void* out_d = nullptr;
    float max_err = 0.0f;
    Status status;
  };
  Worker workers[kThreads];
  for (int w = 0; w < kThreads; ++w) {
    Worker& wk = workers[w];
    std::mt19937 rng(100 + w);
    std::normal_distribution<float> dist(0.0f, 0.5f);
    std::vector<float> q_f32(kSeqLen * q_width), k_f32(kSeqLen * kv_width), v_f32(kSeqLen * kv_width);
    for (auto* vec : {&q_f32, &k_f32, &v_f32}) {
      for (auto& x : *vec) x = BFloat16(dist(rng)).ToFloat();
    }
    wk.ref = CpuCausalSdpaRef(q_f32, k_f32, v_f32, kSeqLen, static_cast<int>(kNumHeads), static_cast<int>(kKvHeads),
                              static_cast<int>(kHeadDim));
    void *k_host_d = nullptr, *v_host_d = nullptr;
    ASSERT_EQ(cudaHostAlloc(&wk.k_host_h, kHostBlocks * blk_elems * 2, cudaHostAllocMapped | cudaHostAllocPortable),
              cudaSuccess);
    ASSERT_EQ(cudaHostAlloc(&wk.v_host_h, kHostBlocks * blk_elems * 2, cudaHostAllocMapped | cudaHostAllocPortable),
              cudaSuccess);
    ASSERT_EQ(cudaHostGetDevicePointer(&k_host_d, wk.k_host_h, 0), cudaSuccess);
    ASSERT_EQ(cudaHostGetDevicePointer(&v_host_d, wk.v_host_h, 0), cudaSuccess);
    for (size_t i = 0; i < 32 * static_cast<size_t>(kv_width); ++i) {
      static_cast<BFloat16*>(wk.k_host_h)[i] = BFloat16(k_f32[i]);
      static_cast<MLFloat16*>(wk.v_host_h)[i] = MLFloat16(v_f32[i]);
    }
    void* k_dev = UploadToDevice(std::vector<BFloat16>(kDevBlocks * blk_elems, BFloat16(0.0f)));
    void* v_dev = UploadToDevice(std::vector<MLFloat16>(kDevBlocks * blk_elems, MLFloat16(0.0f)));
    void* q_d = UploadToDevice(ToBf16(q_f32, 32 * q_width, q_width));
    void* k_d = UploadToDevice(ToBf16(k_f32, 32 * kv_width, kv_width));
    void* v_d = UploadToDevice(ToBf16(v_f32, 32 * kv_width, kv_width));
    void* cu_d = UploadToDevice(std::vector<int32_t>{0, 1});
    void* past_d = UploadToDevice(std::vector<int32_t>{32});
    void* bt_d = UploadToDevice(std::vector<int32_t>{static_cast<int32_t>(kDevBlocks), static_cast<int32_t>(kDevBlocks + 1), 0, -1});
    wk.out_d = UploadToDevice(std::vector<BFloat16>(q_width, BFloat16(0.0f)));
    wk.device_buffers = {k_dev, v_dev, q_d, k_d, v_d, cu_d, past_d, bt_d, wk.out_d};

    ASSERT_STATUS_OK(sess.NewIOBinding(&wk.io));
    IOBinding& io = *wk.io;
    ASSERT_STATUS_OK(io.BindInput("q", MakeGpuOrtValue({1, q_width}, DataTypeImpl::GetType<BFloat16>(), q_d)));
    ASSERT_STATUS_OK(io.BindInput("k", MakeGpuOrtValue({1, kv_width}, DataTypeImpl::GetType<BFloat16>(), k_d)));
    ASSERT_STATUS_OK(io.BindInput("v", MakeGpuOrtValue({1, kv_width}, DataTypeImpl::GetType<BFloat16>(), v_d)));
    auto kc = MakeGpuOrtValue({kDevBlocks, kBlockSize, kKvHeads, kHeadDim}, DataTypeImpl::GetType<BFloat16>(), k_dev);
    auto vc = MakeGpuOrtValue({kDevBlocks, kBlockSize, kKvHeads, kHeadDim}, DataTypeImpl::GetType<MLFloat16>(), v_dev);
    ASSERT_STATUS_OK(io.BindInput("past_key_values.0.key", kc));
    ASSERT_STATUS_OK(io.BindInput("past_key_values.0.value", vc));
    ASSERT_STATUS_OK(io.BindOutput("present.0.key", kc));
    ASSERT_STATUS_OK(io.BindOutput("present.0.value", vc));
    ASSERT_STATUS_OK(io.BindInput("past_key_values.0.key_host",
                                  MakeGpuOrtValue({kHostBlocks, kBlockSize, kKvHeads, kHeadDim},
                                                  DataTypeImpl::GetType<BFloat16>(), k_host_d)));
    ASSERT_STATUS_OK(io.BindInput("past_key_values.0.value_host",
                                  MakeGpuOrtValue({kHostBlocks, kBlockSize, kKvHeads, kHeadDim},
                                                  DataTypeImpl::GetType<MLFloat16>(), v_host_d)));
    ASSERT_STATUS_OK(io.BindInput("cumulative_seqlens_q", MakeGpuOrtValue({2}, DataTypeImpl::GetType<int32_t>(), cu_d)));
    ASSERT_STATUS_OK(io.BindInput("past_seqlens", MakeGpuOrtValue({1}, DataTypeImpl::GetType<int32_t>(), past_d)));
    ASSERT_STATUS_OK(io.BindInput("block_table_tiered", MakeGpuOrtValue({1, 4}, DataTypeImpl::GetType<int32_t>(), bt_d)));
    ASSERT_STATUS_OK(io.BindOutput("out", MakeGpuOrtValue({1, q_width}, DataTypeImpl::GetType<BFloat16>(), wk.out_d)));
  }

  std::vector<std::thread> threads;
  for (int w = 0; w < kThreads; ++w) {
    threads.emplace_back([&, w]() {
      Worker& wk = workers[w];
      for (int it = 0; it < kIterations && wk.status.IsOK(); ++it) {
        wk.status = sess.Run(*wk.io);
        if (!wk.status.IsOK()) break;
        if (cudaDeviceSynchronize() != cudaSuccess) {
          wk.status = ORT_MAKE_STATUS(ONNXRUNTIME, FAIL, "cudaDeviceSynchronize failed");
          break;
        }
        const auto out_bf = DownloadFromDevice<BFloat16>(wk.out_d, static_cast<size_t>(q_width));
        for (size_t i = 0; i < out_bf.size(); ++i) {
          wk.max_err = MaxAbsErr(wk.max_err, out_bf[i].ToFloat(), wk.ref[32 * static_cast<size_t>(q_width) + i]);
        }
      }
    });
  }
  for (auto& t : threads) t.join();
  for (int w = 0; w < kThreads; ++w) {
    SCOPED_TRACE(w);
    ASSERT_STATUS_OK(workers[w].status);
    EXPECT_LE(workers[w].max_err, 0.02f) << "max_abs_err=" << workers[w].max_err;
    for (void* p : workers[w].device_buffers) cudaFree(p);
    cudaFreeHost(workers[w].k_host_h);
    cudaFreeHost(workers[w].v_host_h);
  }
}

#if defined(USE_INT4_KV_CACHE)
namespace {

// Final state of a dynamic-KV DynamicSparseAttention run (B=1, H=2, Hkv=1, D=256, capacity 16).
struct DsaDynamicKvRun {
  std::vector<BFloat16> output;  // concatenated attention outputs in step order
  std::vector<uint8_t> key_side_after;
  std::vector<uint8_t> value_side_after;
  std::vector<uint8_t> past_key_after;
};

// One call: `seq` new tokens appended after `past` cached tokens.
struct DsaDynamicKvStep {
  int past = 0;
  int seq = 0;
  std::vector<float> q, k, v;
};

// Runs the steps in order in one session over the same caches and side planes, starting from zero payloads and
// recognizable side planes. Only k8v4 and nvfp4_g16 are supported.
Status RunDsaDynamicKv(const std::string& preset, bool present_outputs, bool head_sink,
                       const std::vector<DsaDynamicKvStep>& steps, DsaDynamicKvRun& run,
                       int64_t capacity = 16, int64_t max_selected = 4) {
  constexpr int64_t kHeads = 2, kKvHeads = 1, kHeadDim = 256;
  const int64_t kCapacity = capacity, kMaxSelected = max_selected;
  const bool k8v4 = preset == "k8v4";
  ORT_RETURN_IF_NOT(k8v4 || preset == "nvfp4_g16", "unsupported preset ", preset);
  auto model = BuildDynamicSparseAttentionTestModel(kHeads, kKvHeads, kHeadDim, kCapacity, kMaxSelected,
                                                    present_outputs, head_sink);
  std::string model_bytes;
  ORT_RETURN_IF_NOT(model->ToProto().SerializeToString(&model_bytes), "serialize failed");
  SessionOptions so;
  ORT_RETURN_IF_ERROR(so.config_options.AddConfigEntry(kOrtSessionOptionsKvCachePreset, preset.c_str()));
  InferenceSessionWrapper sess{so, GetEnvironment()};
  ORT_RETURN_IF_ERROR(sess.RegisterExecutionProvider(DefaultCudaExecutionProvider()));
  ORT_RETURN_IF_ERROR(sess.Load(model_bytes.data(), static_cast<int>(model_bytes.size())));
  ORT_RETURN_IF_ERROR(sess.Initialize());

  // k8v4: FP8 key + FP16 per-token-head key scale. nvfp4_g16: packed FP4 key + one FP8 scale per 16 values. The value
  // side is packed FP4 + FP8 G16 scales in both.
  const size_t slots = kKvHeads * kCapacity;
  const int64_t key_width = k8v4 ? kHeadDim : kHeadDim / 2;
  const int64_t key_side_width = k8v4 ? 1 : kHeadDim / 16;
  const size_t key_side_bytes = slots * key_side_width * (k8v4 ? sizeof(MLFloat16) : 1);
  const size_t value_side_bytes = slots * (kHeadDim / 16);
  void* pk_d = UploadToDevice(std::vector<uint8_t>(slots * key_width, 0));
  void* pv_d = UploadToDevice(std::vector<uint8_t>(slots * kHeadDim / 2, 0));
  // Recognizable past scales (1.0): the caller's planes must keep them unless they are aliased with present outputs.
  void* ks_d = k8v4 ? UploadToDevice(std::vector<MLFloat16>(slots, MLFloat16(1.0f)))
                    : UploadToDevice(std::vector<uint8_t>(key_side_bytes, 0x38));
  void* vs_d = UploadToDevice(std::vector<uint8_t>(value_side_bytes, 0x38));
  void* sink_d = UploadToDevice(std::vector<BFloat16>(kHeads, BFloat16(-1e30f)));
  auto bf16 = DataTypeImpl::GetType<BFloat16>();
  auto i32 = DataTypeImpl::GetType<int32_t>();
  auto u8 = DataTypeImpl::GetType<uint8_t>();
#if !defined(DISABLE_FLOAT8_TYPES)
  auto key_type = k8v4 ? DataTypeImpl::GetType<Float8E4M3FN>() : u8;
#else
  ORT_RETURN_IF(k8v4, "k8v4 needs FLOAT8 types");
  auto key_type = u8;
#endif
  auto pk = MakeGpuOrtValue({1, kKvHeads, kCapacity, key_width}, key_type, pk_d);
  auto pv = MakeGpuOrtValue({1, kKvHeads, kCapacity, kHeadDim / 2}, u8, pv_d);
  auto ks = MakeGpuOrtValue({1, kKvHeads, kCapacity, key_side_width}, k8v4 ? DataTypeImpl::GetType<MLFloat16>() : u8,
                            ks_d);
  auto vs = MakeGpuOrtValue({1, kKvHeads, kCapacity, kHeadDim / 16}, u8, vs_d);

  Status status;
  for (const auto& step : steps) {
    const int seq = step.seq;
    const int total_len = step.past + seq;
    void* q_d = UploadToDevice(ToBf16(step.q, 0, step.q.size()));
    void* k_d = UploadToDevice(ToBf16(step.k, 0, step.k.size()));
    void* v_d = UploadToDevice(ToBf16(step.v, 0, step.v.size()));
    std::vector<int32_t> selected;
    std::vector<int32_t> counts;
    for (int s = 0; s < seq; ++s) {
      for (int j = 0; j < kMaxSelected; ++j) selected.push_back(j < total_len ? j : -1);
      counts.push_back(static_cast<int32_t>(kMaxSelected));
    }
    void* sel_d = UploadToDevice(selected);
    void* cnt_d = UploadToDevice(counts);
    void* seqlens_d = UploadToDevice(std::vector<int32_t>{total_len - 1});
    std::vector<int32_t> total = {total_len};
    void* out_d = UploadToDevice(std::vector<BFloat16>(static_cast<size_t>(seq) * kHeads * kHeadDim, BFloat16(0.0f)));
    status = [&]() -> Status {
      std::unique_ptr<IOBinding> io;
      ORT_RETURN_IF_ERROR(sess.NewIOBinding(&io));
      ORT_RETURN_IF_ERROR(io->BindInput("q", MakeGpuOrtValue({1, seq, kHeads * kHeadDim}, bf16, q_d)));
      ORT_RETURN_IF_ERROR(io->BindInput("k", MakeGpuOrtValue({1, seq, kKvHeads * kHeadDim}, bf16, k_d)));
      ORT_RETURN_IF_ERROR(io->BindInput("v", MakeGpuOrtValue({1, seq, kKvHeads * kHeadDim}, bf16, v_d)));
      ORT_RETURN_IF_ERROR(io->BindInput("past_key_values.0.key", pk));
      ORT_RETURN_IF_ERROR(io->BindInput("past_key_values.0.value", pv));
      ORT_RETURN_IF_ERROR(io->BindInput("past_key_values.0.key_side", ks));
      ORT_RETURN_IF_ERROR(io->BindInput("past_key_values.0.value_side", vs));
      ORT_RETURN_IF_ERROR(io->BindInput("selected_indices", MakeGpuOrtValue({seq, kMaxSelected}, i32, sel_d)));
      ORT_RETURN_IF_ERROR(io->BindInput("selected_counts", MakeGpuOrtValue({seq}, i32, cnt_d)));
      ORT_RETURN_IF_ERROR(io->BindInput("seqlens_k", MakeGpuOrtValue({1}, i32, seqlens_d)));
      ORT_RETURN_IF_ERROR(io->BindInput("total_sequence_length", MakeCpuOrtValue({1}, i32, total.data())));
      if (head_sink) ORT_RETURN_IF_ERROR(io->BindInput("head_sink", MakeGpuOrtValue({kHeads}, bf16, sink_d)));
      if (present_outputs) {
        ORT_RETURN_IF_ERROR(io->BindOutput("present.0.key", pk));
        ORT_RETURN_IF_ERROR(io->BindOutput("present.0.value", pv));
        ORT_RETURN_IF_ERROR(io->BindOutput("present.0.key_side", ks));
        ORT_RETURN_IF_ERROR(io->BindOutput("present.0.value_side", vs));
      }
      ORT_RETURN_IF_ERROR(io->BindOutput("out", MakeGpuOrtValue({1, seq, kHeads * kHeadDim}, bf16, out_d)));
      ORT_RETURN_IF_ERROR(sess.Run(*io));
      ORT_RETURN_IF_NOT(cudaDeviceSynchronize() == cudaSuccess, "cudaDeviceSynchronize failed");
      const auto chunk = DownloadFromDevice<BFloat16>(out_d, static_cast<size_t>(seq) * kHeads * kHeadDim);
      run.output.insert(run.output.end(), chunk.begin(), chunk.end());
      return Status::OK();
    }();
    for (void* p : {q_d, k_d, v_d, sel_d, cnt_d, seqlens_d, out_d}) cudaFree(p);
    if (!status.IsOK()) break;
  }
  if (status.IsOK()) {
    run.key_side_after = DownloadFromDevice<uint8_t>(ks_d, key_side_bytes);
    run.value_side_after = DownloadFromDevice<uint8_t>(vs_d, value_side_bytes);
    run.past_key_after = DownloadFromDevice<uint8_t>(pk_d, slots * key_width);
  }
  for (void* p : {pk_d, pv_d, ks_d, vs_d, sink_d}) cudaFree(p);
  return status;
}

std::vector<float> RandomBf16Values(size_t count, float stddev, uint32_t seed) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> dist(0.0f, stddev);
  std::vector<float> out(count);
  for (auto& x : out) x = BFloat16(dist(rng)).ToFloat();
  return out;
}

DsaDynamicKvStep RandomDsaStep(int past, int seq, float q_stddev, uint32_t seed) {
  return DsaDynamicKvStep{past, seq, RandomBf16Values(static_cast<size_t>(seq) * 2 * 256, q_stddev, seed),
                          RandomBf16Values(static_cast<size_t>(seq) * 256, 0.5f, seed + 1),
                          RandomBf16Values(static_cast<size_t>(seq) * 256, 0.5f, seed + 2)};
}

}  // namespace

#if !defined(DISABLE_FLOAT8_TYPES) && defined(USE_FP8_KV_CACHE)
// Without present outputs, the new tokens' payload and scales both go to scratch: the caller's past planes, which no
// output aliases, must keep their contents.
TEST(DynamicSparseAttentionKvFormatCudaTest, K8v4OmittedPresentOutputsLeaveCallerScalesIntact) {
  if (DefaultCudaExecutionProvider() == nullptr) {
    GTEST_SKIP() << "CUDA EP unavailable";
  }
  const std::vector<DsaDynamicKvStep> steps = {RandomDsaStep(/*past=*/0, /*seq=*/2, 0.5f, 1)};
  DsaDynamicKvRun omitted;
  ASSERT_STATUS_OK(RunDsaDynamicKv("k8v4", /*present_outputs=*/false, /*head_sink=*/false, steps, omitted));
  const auto fp16_one = MLFloat16(1.0f).val;
  for (size_t i = 0; i + 1 < omitted.key_side_after.size(); i += 2) {
    ASSERT_EQ(static_cast<uint16_t>(omitted.key_side_after[i] | (omitted.key_side_after[i + 1] << 8)), fp16_one);
  }
  for (uint8_t s : omitted.value_side_after) ASSERT_EQ(s, 0x38);
  for (uint8_t b : omitted.past_key_after) ASSERT_EQ(b, 0);

  // With the present outputs aliased in place, both the payload and the scales of the new tokens are updated, and
  // the attention output matches the scratch run.
  DsaDynamicKvRun aliased;
  ASSERT_STATUS_OK(RunDsaDynamicKv("k8v4", /*present_outputs=*/true, /*head_sink=*/false, steps, aliased));
  EXPECT_NE(static_cast<uint16_t>(aliased.key_side_after[0] | (aliased.key_side_after[1] << 8)), fp16_one);
  ASSERT_EQ(aliased.output.size(), omitted.output.size());
  for (size_t i = 0; i < aliased.output.size(); ++i) {
    ASSERT_EQ(aliased.output[i].val, omitted.output[i].val) << i;
  }
}

// BF16 queries can be finite but beyond FP16 range after the Hadamard rotation. The tensor-core path (no head_sink)
// must match the FP32 reference path (taken when head_sink is present; a -1e30 sink adds nothing).
TEST(DynamicSparseAttentionKvFormatCudaTest, K8v4WideRangeBf16QueryMatchesReferencePath) {
  if (DefaultCudaExecutionProvider() == nullptr) {
    GTEST_SKIP() << "CUDA EP unavailable";
  }
  for (bool requires_shrinking_scale : {false, true}) {
    SCOPED_TRACE(requires_shrinking_scale);
    auto step = RandomDsaStep(/*past=*/0, /*seq=*/4, 1.0e5f, 11);
    if (requires_shrinking_scale) {
      // Two active Hadamard lanes keep the per-lane reference products finite, but their unscaled
      // tensor-core sum overflows when restored to the original query magnitude.
      for (size_t i = 0; i < step.q.size(); ++i) {
        step.q[i] = i % 2 == 0 ? 0x1p116f : 0.0f;
      }
      for (size_t i = 0; i < step.k.size(); ++i) {
        step.k[i] = i % 2 == 0 ? 0.0625f : 0.0f;
      }
    }
    DsaDynamicKvRun tensor_core, reference;
    ASSERT_STATUS_OK(RunDsaDynamicKv("k8v4", true, /*head_sink=*/false, {step}, tensor_core));
    ASSERT_STATUS_OK(RunDsaDynamicKv("k8v4", true, /*head_sink=*/true, {step}, reference));
    float max_err = 0.0f;
    ASSERT_EQ(reference.output.size(), tensor_core.output.size());
    for (size_t i = 0; i < reference.output.size(); ++i) {
      ASSERT_TRUE(std::isfinite(reference.output[i].ToFloat())) << i;
      ASSERT_TRUE(std::isfinite(tensor_core.output[i].ToFloat())) << i;
      max_err = MaxAbsErr(max_err, tensor_core.output[i].ToFloat(), reference.output[i].ToFloat());
    }
    EXPECT_LE(max_err, 0.05f) << "max_abs_err=" << max_err;
  }
}

// A small BF16 query must not flush to zero in FP16: one channel at 2^-22 rotates to +-2^-26 per lane, below the FP16
// subnormal range, yet opposing keys at +-2^28 give reference logits of +-4 that the tensor-core path must reproduce.
TEST(DynamicSparseAttentionKvFormatCudaTest, K8v4SmallBf16QueryMatchesReferencePath) {
  if (DefaultCudaExecutionProvider() == nullptr) {
    GTEST_SKIP() << "CUDA EP unavailable";
  }
  constexpr int kSeq = 4, kHeadDim = 256;
  auto step = RandomDsaStep(/*past=*/0, kSeq, 1.0f, 13);
  std::fill(step.q.begin(), step.q.end(), 0.0f);
  std::fill(step.k.begin(), step.k.end(), 0.0f);
  for (size_t h = 0; h < step.q.size() / kHeadDim; ++h) step.q[h * kHeadDim] = 0x1p-22f;
  for (int s = 0; s < kSeq; ++s) step.k[static_cast<size_t>(s) * kHeadDim] = s % 2 == 0 ? 0x1p28f : -0x1p28f;
  DsaDynamicKvRun tensor_core, reference;
  ASSERT_STATUS_OK(RunDsaDynamicKv("k8v4", true, /*head_sink=*/false, {step}, tensor_core));
  ASSERT_STATUS_OK(RunDsaDynamicKv("k8v4", true, /*head_sink=*/true, {step}, reference));
  float max_err = 0.0f;
  ASSERT_EQ(reference.output.size(), tensor_core.output.size());
  for (size_t i = 0; i < reference.output.size(); ++i) {
    max_err = MaxAbsErr(max_err, tensor_core.output[i].ToFloat(), reference.output[i].ToFloat());
  }
  EXPECT_LE(max_err, 0.05f) << "max_abs_err=" << max_err;
}
#endif  // !defined(DISABLE_FLOAT8_TYPES) && defined(USE_FP8_KV_CACHE)

// nvfp4_g16 packs the rotated key into FP4 with FP8 G16 scales (unlike k8v4's FP8 key and FP16 scale). A prefill
// writes those planes, and the next decode call must read them back: the tensor-core decode path must match the FP32
// reference path over the caches and side planes the prefill returned.
TEST(DynamicSparseAttentionKvFormatCudaTest, Nvfp4G16PrefillThenDecodeMatchesReferencePath) {
  if (DefaultCudaExecutionProvider() == nullptr) {
    GTEST_SKIP() << "CUDA EP unavailable";
  }
  constexpr int kPrefillTokens = 12;
  const std::vector<DsaDynamicKvStep> steps = {RandomDsaStep(/*past=*/0, kPrefillTokens, 0.5f, 21),
                                               RandomDsaStep(kPrefillTokens, /*seq=*/1, 0.5f, 31)};
  DsaDynamicKvRun tensor_core, reference;
  ASSERT_STATUS_OK(RunDsaDynamicKv("nvfp4_g16", true, /*head_sink=*/false, steps, tensor_core));
  ASSERT_STATUS_OK(RunDsaDynamicKv("nvfp4_g16", true, /*head_sink=*/true, steps, reference));
  // The appended tokens replaced the recognizable 1.0 scales and the zero key payload.
  constexpr size_t kSideWidth = 256 / 16;
  for (size_t t = 0; t < kPrefillTokens + 1; ++t) {
    SCOPED_TRACE(t);
    bool key_side_written = false;
    bool value_side_written = false;
    for (size_t i = 0; i < kSideWidth; ++i) {
      key_side_written = key_side_written || tensor_core.key_side_after[t * kSideWidth + i] != 0x38;
      value_side_written = value_side_written || tensor_core.value_side_after[t * kSideWidth + i] != 0x38;
    }
    EXPECT_TRUE(key_side_written);
    EXPECT_TRUE(value_side_written);
  }
  EXPECT_EQ(tensor_core.key_side_after, reference.key_side_after);
  EXPECT_EQ(tensor_core.past_key_after, reference.past_key_after);
  ASSERT_EQ(tensor_core.output.size(), size_t{(kPrefillTokens + 1) * 2 * 256});
  ASSERT_EQ(tensor_core.output.size(), reference.output.size());
  size_t offset = 0;
  for (const auto& step : steps) {
    SCOPED_TRACE(step.past);
    float max_err = 0.0f;
    float max_abs = 0.0f;
    const size_t end = offset + static_cast<size_t>(step.seq) * 2 * 256;
    for (; offset < end; ++offset) {
      ASSERT_TRUE(std::isfinite(reference.output[offset].ToFloat())) << offset;
      max_abs = std::max(max_abs, std::abs(reference.output[offset].ToFloat()));
      max_err = MaxAbsErr(max_err, tensor_core.output[offset].ToFloat(), reference.output[offset].ToFloat());
    }
    EXPECT_GT(max_abs, 0.01f);
    EXPECT_LE(max_err, 0.05f) << "max_abs_err=" << max_err;
  }
}

// A decode row that selects more than one 32-candidate tile is split across CTAs. The split partials and their merge,
// followed by the inverse V rotation, must match the FP32 reference path.
TEST(DynamicSparseAttentionKvFormatCudaTest, Nvfp4G16MultiSplitDecodeMatchesReferencePath) {
  if (DefaultCudaExecutionProvider() == nullptr) {
    GTEST_SKIP() << "CUDA EP unavailable";
  }
  constexpr int kPrefillTokens = 96;
  constexpr int64_t kCapacity = 128;
  constexpr int64_t kMaxSelected = 96;  // three 32-candidate tiles
  const std::vector<DsaDynamicKvStep> steps = {RandomDsaStep(/*past=*/0, kPrefillTokens, 0.5f, 41),
                                               RandomDsaStep(kPrefillTokens, /*seq=*/1, 0.5f, 51)};
  DsaDynamicKvRun tensor_core, reference;
  ASSERT_STATUS_OK(RunDsaDynamicKv("nvfp4_g16", true, /*head_sink=*/false, steps, tensor_core, kCapacity,
                                   kMaxSelected));
  ASSERT_STATUS_OK(RunDsaDynamicKv("nvfp4_g16", true, /*head_sink=*/true, steps, reference, kCapacity,
                                   kMaxSelected));
  ASSERT_EQ(tensor_core.output.size(), size_t{(kPrefillTokens + 1) * 2 * 256});
  ASSERT_EQ(tensor_core.output.size(), reference.output.size());
  float max_err = 0.0f;
  float max_abs = 0.0f;
  for (size_t i = static_cast<size_t>(kPrefillTokens) * 2 * 256; i < reference.output.size(); ++i) {
    ASSERT_TRUE(std::isfinite(reference.output[i].ToFloat())) << i;
    max_abs = std::max(max_abs, std::abs(reference.output[i].ToFloat()));
    max_err = MaxAbsErr(max_err, tensor_core.output[i].ToFloat(), reference.output[i].ToFloat());
  }
  EXPECT_GT(max_abs, 0.01f);
  EXPECT_LE(max_err, 0.05f) << "max_abs_err=" << max_err;
}
#endif  // defined(USE_INT4_KV_CACHE)

#if defined(USE_INT4_KV_CACHE)
TEST(DynamicSparseAttentionKvFormatCudaTest, SealKvCptcK4v4K4v2AndK2v2PrefillDecodeParity) {
  if (DefaultCudaExecutionProvider() == nullptr) {
    GTEST_SKIP() << "CUDA EP unavailable";
  }
  constexpr int64_t kHeads = 16, kKvHeads = 2, kHeadDim = 256, kCapacity = 512, kMaxSelected = 464;
  constexpr int kPreSeq = 448;  // seals blocks [128, 224) during prefill
  constexpr int kDecSeq = 8;    // 2nd decode step seals [224, 240) from ring
  constexpr int kFirstChunk = 375;

  const auto q_pre = RandomBf16Values(kPreSeq * kHeads * kHeadDim, 0.5f, 101);
  const auto k_pre = RandomBf16Values(kPreSeq * kKvHeads * kHeadDim, 0.7f, 102);
  const auto v_pre = RandomBf16Values(kPreSeq * kKvHeads * kHeadDim, 0.7f, 103);
  const auto q_dec = RandomBf16Values(kDecSeq * kHeads * kHeadDim, 0.5f, 104);
  const auto k_dec = RandomBf16Values(kDecSeq * kKvHeads * kHeadDim, 0.7f, 105);
  const auto v_dec = RandomBf16Values(kDecSeq * kKvHeads * kHeadDim, 0.7f, 106);
  auto append_twice = [](std::vector<float> prefix, const std::vector<float>& chunk) {
    prefix.insert(prefix.end(), chunk.begin(), chunk.end());
    prefix.insert(prefix.end(), chunk.begin(), chunk.end());
    return prefix;
  };
  const auto cpu_ref = CpuCausalSdpaRef(append_twice(q_pre, q_dec), append_twice(k_pre, k_dec),
                                        append_twice(v_pre, v_dec), kPreSeq + 2 * kDecSeq, kHeads, kKvHeads, kHeadDim);

  auto run_cptc = [&](const char* preset, int64_t k_bytes_row, int64_t v_bytes_row, bool force_ref,
                      std::vector<BFloat16>& pre_out, std::vector<BFloat16>& dec_out,
                      std::vector<BFloat16>& second_chunk) -> Status {
    auto model = BuildDynamicSparseAttentionTestModel(kHeads, kKvHeads, kHeadDim, kCapacity, kMaxSelected,
                                                      /*present_outputs=*/true, /*head_sink=*/force_ref);
    std::string model_bytes;
    ORT_RETURN_IF_NOT(model->ToProto().SerializeToString(&model_bytes), "serialize failed");
    SessionOptions so;
    ORT_RETURN_IF_ERROR(so.config_options.AddConfigEntry(kOrtSessionOptionsKvCachePreset, preset));
    ORT_RETURN_IF_ERROR(so.config_options.AddConfigEntry(kOrtSessionOptionsKvCacheStrict, "1"));
    InferenceSessionWrapper sess{so, GetEnvironment()};
    ORT_RETURN_IF_ERROR(sess.RegisterExecutionProvider(DefaultCudaExecutionProvider()));
    ORT_RETURN_IF_ERROR(sess.Load(model_bytes.data(), static_cast<int>(model_bytes.size())));
    ORT_RETURN_IF_ERROR(sess.Initialize());

    const size_t slots = static_cast<size_t>(kKvHeads * kCapacity);
    void* pk_d = UploadToDevice(std::vector<uint8_t>(slots * static_cast<size_t>(k_bytes_row), 0));
    void* pv_d = UploadToDevice(std::vector<uint8_t>(slots * static_cast<size_t>(v_bytes_row), 0));
    void* ks_d = UploadToDevice(std::vector<uint8_t>(slots * 12, 0));
    void* vs_d = UploadToDevice(std::vector<uint8_t>(slots * 12, 0));
    void* sink_d = UploadToDevice(std::vector<BFloat16>(kHeads, BFloat16(-1e30f)));
    auto release_cache = gsl::finally([&]() {
      for (void* p : {pk_d, pv_d, ks_d, vs_d, sink_d}) cudaFree(p);
    });

    auto bf16 = DataTypeImpl::GetType<BFloat16>();
    auto u8 = DataTypeImpl::GetType<uint8_t>();
    auto i32 = DataTypeImpl::GetType<int32_t>();
    auto pk = MakeGpuOrtValue({1, kKvHeads, kCapacity, k_bytes_row}, u8, pk_d);
    auto pv = MakeGpuOrtValue({1, kKvHeads, kCapacity, v_bytes_row}, u8, pv_d);
    auto ks = MakeGpuOrtValue({1, kKvHeads, kCapacity, 12}, u8, ks_d);
    auto vs = MakeGpuOrtValue({1, kKvHeads, kCapacity, 12}, u8, vs_d);

    auto run_step = [&](int seq, int total_len, const std::vector<float>& q, const std::vector<float>& k,
                        const std::vector<float>& v, std::vector<BFloat16>& out_vec) -> Status {
      const size_t q_count = static_cast<size_t>(seq) * kHeads * kHeadDim;
      const size_t kv_count = static_cast<size_t>(seq) * kKvHeads * kHeadDim;
      void* q_d = UploadToDevice(ToBf16(q, 0, q_count));
      void* k_d = UploadToDevice(ToBf16(k, 0, kv_count));
      void* v_d = UploadToDevice(ToBf16(v, 0, kv_count));
      std::vector<int32_t> selected(static_cast<size_t>(seq) * kMaxSelected, -1);
      std::vector<int32_t> counts(static_cast<size_t>(seq), 0);
      for (int s = 0; s < seq; ++s) {
        const int qpos = total_len - seq + s;
        const int c = std::min<int>(qpos + 1, static_cast<int>(kMaxSelected));
        counts[static_cast<size_t>(s)] = c;
        for (int j = 0; j < c; ++j) selected[static_cast<size_t>(s) * kMaxSelected + j] = j;
      }
      void* sel_d = UploadToDevice(selected);
      void* cnt_d = UploadToDevice(counts);
      void* seqlens_d = UploadToDevice(std::vector<int32_t>{total_len - 1});
      std::vector<int32_t> total = {total_len};
      void* out_d = UploadToDevice(std::vector<BFloat16>(static_cast<size_t>(seq) * kHeads * kHeadDim, BFloat16(0.0f)));
      auto release = gsl::finally([&]() {
        for (void* p : {q_d, k_d, v_d, sel_d, cnt_d, seqlens_d, out_d}) cudaFree(p);
      });

      std::unique_ptr<IOBinding> io;
      ORT_RETURN_IF_ERROR(sess.NewIOBinding(&io));
      ORT_RETURN_IF_ERROR(io->BindInput("q", MakeGpuOrtValue({1, seq, kHeads * kHeadDim}, bf16, q_d)));
      ORT_RETURN_IF_ERROR(io->BindInput("k", MakeGpuOrtValue({1, seq, kKvHeads * kHeadDim}, bf16, k_d)));
      ORT_RETURN_IF_ERROR(io->BindInput("v", MakeGpuOrtValue({1, seq, kKvHeads * kHeadDim}, bf16, v_d)));
      ORT_RETURN_IF_ERROR(io->BindInput("past_key_values.0.key", pk));
      ORT_RETURN_IF_ERROR(io->BindInput("past_key_values.0.value", pv));
      ORT_RETURN_IF_ERROR(io->BindInput("past_key_values.0.key_side", ks));
      ORT_RETURN_IF_ERROR(io->BindInput("past_key_values.0.value_side", vs));
      ORT_RETURN_IF_ERROR(io->BindInput("selected_indices", MakeGpuOrtValue({seq, kMaxSelected}, i32, sel_d)));
      ORT_RETURN_IF_ERROR(io->BindInput("selected_counts", MakeGpuOrtValue({seq}, i32, cnt_d)));
      ORT_RETURN_IF_ERROR(io->BindInput("seqlens_k", MakeGpuOrtValue({1}, i32, seqlens_d)));
      ORT_RETURN_IF_ERROR(io->BindInput("total_sequence_length", MakeCpuOrtValue({1}, i32, total.data())));
      if (force_ref) ORT_RETURN_IF_ERROR(io->BindInput("head_sink", MakeGpuOrtValue({kHeads}, bf16, sink_d)));
      ORT_RETURN_IF_ERROR(io->BindOutput("present.0.key", pk));
      ORT_RETURN_IF_ERROR(io->BindOutput("present.0.value", pv));
      ORT_RETURN_IF_ERROR(io->BindOutput("present.0.key_side", ks));
      ORT_RETURN_IF_ERROR(io->BindOutput("present.0.value_side", vs));
      ORT_RETURN_IF_ERROR(io->BindOutput("out", MakeGpuOrtValue({1, seq, kHeads * kHeadDim}, bf16, out_d)));
      ORT_RETURN_IF_ERROR(sess.Run(*io));
      ORT_RETURN_IF_NOT(cudaDeviceSynchronize() == cudaSuccess, "cudaDeviceSynchronize failed");
      out_vec = DownloadFromDevice<BFloat16>(out_d, static_cast<size_t>(seq) * kHeads * kHeadDim);
      return Status::OK();
    };

    // Prefill -> two decode steps crossing block seal boundary -> reset (write_pos=0) -> repeat prefill.
    std::vector<BFloat16> pre_first;
    ORT_RETURN_IF_ERROR(run_step(kPreSeq, kPreSeq, q_pre, k_pre, v_pre, pre_first));
    ORT_RETURN_IF_ERROR(run_step(kDecSeq, kPreSeq + kDecSeq, q_dec, k_dec, v_dec, dec_out));
    ORT_RETURN_IF_ERROR(run_step(kDecSeq, kPreSeq + 2 * kDecSeq, q_dec, k_dec, v_dec, dec_out));
    std::vector<BFloat16> rejected;
    const size_t cache_bytes[4] = {slots * static_cast<size_t>(k_bytes_row), slots * static_cast<size_t>(v_bytes_row),
                                   slots * 12, slots * 12};
    void* const cache_ptrs[4] = {pk_d, pv_d, ks_d, vs_d};
    std::vector<uint8_t> cache_before[4];
    for (int i = 0; i < 4; ++i) cache_before[i] = DownloadFromDevice<uint8_t>(cache_ptrs[i], cache_bytes[i]);
    // A rollback into sealed rows is rejected on the device: the output is NaN and the cache is left unchanged.
    ORT_RETURN_IF_ERROR(run_step(kDecSeq, 208, q_dec, k_dec, v_dec, rejected));
    for (BFloat16 value : rejected) {
      ORT_RETURN_IF_NOT(std::isnan(value.ToFloat()), "SealKV CPTC must poison the output of a rejected rollback");
    }
    for (int i = 0; i < 4; ++i) {
      ORT_RETURN_IF_NOT(DownloadFromDevice<uint8_t>(cache_ptrs[i], cache_bytes[i]) == cache_before[i],
                        "SealKV CPTC rejected rollback modified the cache");
    }
    // The window and cursor are intact, so replaying the last accepted decode step reproduces its output.
    std::vector<BFloat16> replayed;
    ORT_RETURN_IF_ERROR(run_step(kDecSeq, kPreSeq + 2 * kDecSeq, q_dec, k_dec, v_dec, replayed));
    for (size_t i = 0; i < dec_out.size(); ++i) {
      ORT_RETURN_IF_NOT(dec_out[i].val == replayed[i].val, "SealKV CPTC rejected rollback changed the window");
    }
    // Re-running from write_pos=0 must cleanly reset sealed_end and reproduce identical prefill output.
    ORT_RETURN_IF_ERROR(run_step(kPreSeq, kPreSeq, q_pre, k_pre, v_pre, pre_out));
    for (size_t i = 0; i < pre_first.size(); ++i) {
      ORT_RETURN_IF_NOT(pre_first[i].val == pre_out[i].val, "SealKV CPTC reset at write_pos=0 did not reproduce prefill");
    }
    constexpr int kUnchanged = 129;
    auto changed = v_pre;
    std::fill(changed.begin() + kUnchanged * kKvHeads * kHeadDim, changed.end(), 1.0e6f);
    std::vector<BFloat16> changed_out;
    ORT_RETURN_IF_ERROR(run_step(kPreSeq, kPreSeq, q_pre, k_pre, changed, changed_out));
    for (size_t i = 0; i < static_cast<size_t>(kUnchanged * kHeads * kHeadDim); ++i) {
      ORT_RETURN_IF_NOT(pre_first[i].val == changed_out[i].val, "SealKV CPTC prefill attended to future tokens");
    }
    ORT_RETURN_IF_ERROR(run_step(kDecSeq, kPreSeq + kDecSeq, q_dec, k_dec, v_dec, changed_out));
    for (BFloat16 value : changed_out) {
      ORT_RETURN_IF_NOT(std::isfinite(value.ToFloat()), "SealKV CPTC decoded a nonfinite value from a finite cache input");
    }

    // An unaligned second prefill must seal from both old ring rows and new rows as it wraps the ring.
    constexpr int kRemaining = kPreSeq - kFirstChunk;
    const auto tail = [](const std::vector<float>& x, int start, int64_t hidden) {
      return std::vector<float>(x.begin() + start * hidden, x.end());
    };
    std::vector<BFloat16> chunked_out;
    ORT_RETURN_IF_ERROR(run_step(kFirstChunk, kFirstChunk, q_pre, k_pre, v_pre, chunked_out));
    ORT_RETURN_IF_ERROR(run_step(kRemaining, kPreSeq, tail(q_pre, kFirstChunk, kHeads * kHeadDim),
                                 tail(k_pre, kFirstChunk, kKvHeads * kHeadDim),
                                 tail(v_pre, kFirstChunk, kKvHeads * kHeadDim), second_chunk));
    ORT_RETURN_IF_ERROR(run_step(kDecSeq, kPreSeq + kDecSeq, q_dec, k_dec, v_dec, chunked_out));
    ORT_RETURN_IF_ERROR(run_step(kDecSeq, kPreSeq + 2 * kDecSeq, q_dec, k_dec, v_dec, chunked_out));
    for (size_t i = 0; i < dec_out.size(); ++i) {
      ORT_RETURN_IF_NOT(dec_out[i].val == chunked_out[i].val, "SealKV CPTC decode depends on the prefill split");
    }
    return Status::OK();
  };

  auto rel_l2 = [](const std::vector<BFloat16>& a, const std::vector<BFloat16>& b) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
      const double af = a[i].ToFloat(), bf = b[i].ToFloat();
      EXPECT_TRUE(std::isfinite(af) && std::isfinite(bf));
      num += (af - bf) * (af - bf);
      den += bf * bf;
    }
    return std::sqrt(num / std::max(den, 1e-30));
  };

  auto cpu_error = [&](const std::vector<BFloat16>& out, size_t offset) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < out.size(); ++i) {
      const double want = cpu_ref[offset + i], got = out[i].ToFloat();
      num += (got - want) * (got - want);
      den += want * want;
    }
    return std::sqrt(num / std::max(den, 1e-30));
  };
  for (const auto& [preset, k_row, v_row] :
       std::vector<std::tuple<const char*, int64_t, int64_t>>{
           {"k4v4_cptc", 128, 128}, {"k4v2_cptc", 128, 64}, {"k2v2_cptc", 64, 64}}) {
    SCOPED_TRACE(preset);
    std::vector<BFloat16> tc_pre, tc_dec, tc_chunk, ref_pre, ref_dec, ref_chunk;
    ASSERT_STATUS_OK(run_cptc(preset, k_row, v_row, /*force_ref=*/false, tc_pre, tc_dec, tc_chunk));
    ASSERT_STATUS_OK(run_cptc(preset, k_row, v_row, /*force_ref=*/true, ref_pre, ref_dec, ref_chunk));
    EXPECT_LT(rel_l2(tc_pre, ref_pre), 0.003);
    EXPECT_LT(rel_l2(tc_dec, ref_dec), 0.003);
    EXPECT_LT(rel_l2(tc_chunk, ref_chunk), 0.003);
    EXPECT_LT(cpu_error(tc_pre, 0), 0.01);
    EXPECT_LT(cpu_error(tc_chunk, kFirstChunk * kHeads * kHeadDim), v_row == 64 ? 0.15 : 0.06);
    // Both paths agree on packed-cache decoding above. The dense oracle also measures 2-bit V's
    // reconstruction error (0.121/0.127 on the Gaussian fixture in both CUDA CI variants).
    EXPECT_LT(cpu_error(tc_dec, (kPreSeq + kDecSeq) * kHeads * kHeadDim), v_row == 64 ? 0.15 : 0.06);
  }
}

namespace {

struct DsaCptcSparseBatchStep {
  static constexpr int kBatch = 2, kHeads = 2, kKvHeads = 1, kCapacity = 512, kMaxSelected = 5;
  std::vector<int32_t> lengths, selected, counts;
  std::vector<float> q, k, v, expected;
};

DsaCptcSparseBatchStep MakeDsaCptcSparseBatchStep(int d, int seq, std::array<int32_t, 2> past) {
  using Step = DsaCptcSparseBatchStep;
  const int rows = Step::kBatch * seq;
  DsaCptcSparseBatchStep step;
  step.lengths = {past[0] + seq - 1, past[1] + seq - 1};
  step.selected.assign(rows * Step::kMaxSelected, -1);
  step.counts.resize(rows);
  step.q.resize(rows * Step::kHeads * d);
  step.k.resize(rows * d);
  step.v.resize(rows * d);
  step.expected.resize(step.q.size());
  for (int b = 0; b < Step::kBatch; ++b) {
    const auto key = [b](int pos) { return 0.5f * (1 + (pos / 16 + b) % 4); };
    const auto value = [b](int pos, int dim) {
      return (b == 0 ? 0.25f : -0.25f) * (1 + (pos / 16) % 5) + 0.125f * (dim & 1);
    };
    for (int s = 0; s < seq; ++s) {
      const int row = b * seq + s;
      const int pos = past[b] + s;
      const float replacement = seq == 1 ? 0.75f : 0.0f;
      step.k[row * d] = key(pos);
      for (int dim = 0; dim < d; ++dim) step.v[row * d + dim] = value(pos, dim) + replacement;

      // These picks read the sink, a sealed sub-block, the ring, and the newly appended token on decode.
      int32_t* picks = step.selected.data() + row * Step::kMaxSelected;
      int count = 0;
      for (int pick : {7 + 5 * b, 145 + 23 * b, 210, 249 + 135 * b}) {
        if (pick < pos) picks[count++] = pick;
      }
      picks[count++] = pos;
      step.counts[row] = count;
      for (int h = 0; h < Step::kHeads; ++h) {
        const int offset = (row * Step::kHeads + h) * d;
        const float q = 1.0f + b + 0.5f * h;
        step.q[offset] = q;
        float weight_sum = 0.0f;
        for (int i = 0; i < count; ++i) {
          const float w = std::exp(q * key(picks[i]) / std::sqrt(static_cast<float>(d)));
          weight_sum += w;
          for (int dim = 0; dim < d; ++dim) {
            step.expected[offset + dim] += w * (value(picks[i], dim) + (picks[i] == pos ? replacement : 0.0f));
          }
        }
        for (int dim = 0; dim < d; ++dim) step.expected[offset + dim] /= weight_sum;
      }
    }
  }
  return step;
}

template <typename T>
void CheckDsaCptcSparseBatch(int d, int32_t act_type, const char* preset) {
  using Step = DsaCptcSparseBatchStep;
  auto model = BuildDynamicSparseAttentionTestModel(Step::kHeads, Step::kKvHeads, d, Step::kCapacity,
                                                    Step::kMaxSelected, true, false, "", Step::kBatch, act_type);
  std::string bytes;
  ASSERT_TRUE(model->ToProto().SerializeToString(&bytes));
  SessionOptions so;
  ASSERT_STATUS_OK(so.config_options.AddConfigEntry(kOrtSessionOptionsKvCachePreset, preset));
  ASSERT_STATUS_OK(so.config_options.AddConfigEntry(kOrtSessionOptionsKvCacheStrict, "1"));
  InferenceSessionWrapper sess{so, GetEnvironment()};
  ASSERT_STATUS_OK(sess.RegisterExecutionProvider(DefaultCudaExecutionProvider()));
  ASSERT_STATUS_OK(sess.Load(bytes.data(), static_cast<int>(bytes.size())));
  ASSERT_STATUS_OK(sess.Initialize());

  KvCacheFormatPair pair;
  ASSERT_TRUE(ResolveKvPreset(preset, pair));
  const auto kl = pair.k.Layout(d, act_type), vl = pair.v.Layout(d, act_type);
  const auto cache_buffer = [&](int64_t extent) {
    return UploadToDevice(std::vector<uint8_t>(Step::kBatch * Step::kKvHeads * Step::kCapacity * extent, 0));
  };
  void* pk_d = cache_buffer(kl.data_extent);
  void* pv_d = cache_buffer(vl.data_extent);
  void* ks_d = cache_buffer(kl.side_extent);
  void* vs_d = cache_buffer(vl.side_extent);
  const auto free_cache = gsl::finally([&]() {
    for (void* p : {pk_d, pv_d, ks_d, vs_d}) cudaFree(p);
  });
  const auto cache_value = [](void* data, int64_t extent) {
    return MakeGpuOrtValue({Step::kBatch, Step::kKvHeads, Step::kCapacity, extent},
                           DataTypeImpl::GetType<uint8_t>(), data);
  };
  auto pk = cache_value(pk_d, kl.data_extent), pv = cache_value(pv_d, vl.data_extent);
  auto ks = cache_value(ks_d, kl.side_extent), vs = cache_value(vs_d, vl.side_extent);
  const auto act = DataTypeImpl::GetType<T>();
  const auto i32 = DataTypeImpl::GetType<int32_t>();
  const auto run = [&](int seq, std::array<int32_t, 2> past) -> Status {
    const auto step = MakeDsaCptcSparseBatchStep(d, seq, past);
    const auto upload = [](const std::vector<float>& src) {
      return UploadToDevice(std::vector<T>(src.begin(), src.end()));
    };
    void* q_d = upload(step.q);
    void* k_d = upload(step.k);
    void* v_d = upload(step.v);
    void* out_d = UploadToDevice(std::vector<T>(step.q.size(), T(0.0f)));
    void* lens_d = UploadToDevice(step.lengths);
    void* picks_d = UploadToDevice(step.selected);
    void* counts_d = UploadToDevice(step.counts);
    const auto release = gsl::finally([&]() {
      for (void* p : {q_d, k_d, v_d, out_d, lens_d, picks_d, counts_d}) cudaFree(p);
    });
    int32_t total = std::max(past[0], past[1]) + seq;
    std::unique_ptr<IOBinding> io;
    ORT_RETURN_IF_ERROR(sess.NewIOBinding(&io));
    ORT_RETURN_IF_ERROR(io->BindInput("q", MakeGpuOrtValue({Step::kBatch, seq, Step::kHeads * d}, act, q_d)));
    ORT_RETURN_IF_ERROR(io->BindInput("k", MakeGpuOrtValue({Step::kBatch, seq, Step::kKvHeads * d}, act, k_d)));
    ORT_RETURN_IF_ERROR(io->BindInput("v", MakeGpuOrtValue({Step::kBatch, seq, Step::kKvHeads * d}, act, v_d)));
    ORT_RETURN_IF_ERROR(io->BindInput("past_key_values.0.key", pk));
    ORT_RETURN_IF_ERROR(io->BindInput("past_key_values.0.value", pv));
    ORT_RETURN_IF_ERROR(io->BindInput("past_key_values.0.key_side", ks));
    ORT_RETURN_IF_ERROR(io->BindInput("past_key_values.0.value_side", vs));
    ORT_RETURN_IF_ERROR(io->BindInput("seqlens_k", MakeGpuOrtValue({Step::kBatch}, i32, lens_d)));
    ORT_RETURN_IF_ERROR(io->BindInput("total_sequence_length", MakeCpuOrtValue({1}, i32, &total)));
    ORT_RETURN_IF_ERROR(io->BindInput("selected_indices",
                                      MakeGpuOrtValue({Step::kBatch * seq, Step::kMaxSelected}, i32, picks_d)));
    ORT_RETURN_IF_ERROR(io->BindInput("selected_counts", MakeGpuOrtValue({Step::kBatch * seq}, i32, counts_d)));
    ORT_RETURN_IF_ERROR(io->BindOutput("out", MakeGpuOrtValue({Step::kBatch, seq, Step::kHeads * d}, act, out_d)));
    ORT_RETURN_IF_ERROR(io->BindOutput("present.0.key", pk));
    ORT_RETURN_IF_ERROR(io->BindOutput("present.0.value", pv));
    ORT_RETURN_IF_ERROR(io->BindOutput("present.0.key_side", ks));
    ORT_RETURN_IF_ERROR(io->BindOutput("present.0.value_side", vs));
    ORT_RETURN_IF_ERROR(sess.Run(*io));
    ORT_RETURN_IF_NOT(cudaDeviceSynchronize() == cudaSuccess, "cudaDeviceSynchronize failed");
    const auto actual = DownloadFromDevice<T>(out_d, step.expected.size());
    for (size_t i = 0; i < actual.size(); ++i) {
      float value;
      if constexpr (std::is_same_v<T, float>) {
        value = actual[i];
      } else {
        value = actual[i].ToFloat();
      }
      const float tolerance = seq > 1 ? 0.01f : pair.v.bits_per_value == 2 ? 0.04f
                                                                           : 0.015f;
      EXPECT_NEAR(value, step.expected[i], tolerance) << "seq=" << seq << " output index=" << i;
    }
    return Status::OK();
  };
  ASSERT_STATUS_OK(run(447, {0, 0}));
  // Only the first row seals a new block. The second rolls back within its retained ring.
  ASSERT_STATUS_OK(run(1, {447, 431}));
}

}  // namespace

class DsaCptcSparseBatchTest : public testing::TestWithParam<std::tuple<int, int32_t, const char*>> {};

TEST_P(DsaCptcSparseBatchTest, MatchesSparseReference) {
  if (DefaultCudaExecutionProvider() == nullptr) {
    GTEST_SKIP() << "CUDA EP unavailable";
  }
  const auto [d, type, preset] = GetParam();
  if (type == kDataTypeFloat16) {
    CheckDsaCptcSparseBatch<MLFloat16>(d, type, preset);
  } else if (type == kDataTypeFloat) {
    CheckDsaCptcSparseBatch<float>(d, type, preset);
  } else {
    CheckDsaCptcSparseBatch<BFloat16>(d, type, preset);
  }
}

INSTANTIATE_TEST_SUITE_P(SmallerHeads, DsaCptcSparseBatchTest,
                         testing::Values(std::make_tuple(32, kDataTypeFloat16, "k4v4_cptc"),
                                         std::make_tuple(64, kDataTypeFloat, "k4v2_cptc"),
                                         std::make_tuple(128, kDataTypeBFloat16, "k2v2_cptc")));

class PagedAttentionCptcTest : public testing::TestWithParam<std::tuple<int64_t, int64_t>> {};

TEST_P(PagedAttentionCptcTest, PresetsMatchReference) {
  if (DefaultCudaExecutionProvider() == nullptr) {
    GTEST_SKIP() << "CUDA EP unavailable";
  }
  constexpr int64_t kNumHeads = 8, kKvHeads = 2;
  const auto [kHeadDim, kBlockSize] = GetParam();
  constexpr int64_t kNumBlocks = 40;
  constexpr int kPreSeq = 410;  // exercises sink [0,128), sealed BMS [128,176+), and ring window
  constexpr int kDecSteps = 18;
  constexpr int kTotalSeq = kPreSeq + kDecSteps;

  auto base_model = BuildPagedAttentionTestModel(ONNX_NAMESPACE::TensorProto_DataType_BFLOAT16,
                                                 kNumHeads, kKvHeads, kHeadDim, kBlockSize);
  std::string packed_only_model_bytes;
  if (kHeadDim == 128) {
    ASSERT_TRUE(base_model->ToProto().SerializeToString(&packed_only_model_bytes));
  }
  AttachNodeInput(base_model->MainGraph(), "PagedAttention", kPagedCptcCacheGenerationInput, "cptc_cache_generation",
                  MakeTp(ONNX_NAMESPACE::TensorProto_DataType_INT64, {}));
  std::string model_bytes;
  ASSERT_TRUE(base_model->ToProto().SerializeToString(&model_bytes));

  const auto q_f32 = RandomBf16Values(static_cast<size_t>(kTotalSeq) * kNumHeads * kHeadDim, 0.5f, 301);
  const auto k_f32 = RandomBf16Values(static_cast<size_t>(kTotalSeq) * kKvHeads * kHeadDim, 0.7f, 302);
  const auto v_f32 = RandomBf16Values(static_cast<size_t>(kTotalSeq) * kKvHeads * kHeadDim, 0.7f, 303);
  const auto ref = CpuCausalSdpaRef(q_f32, k_f32, v_f32, kTotalSeq, static_cast<int>(kNumHeads),
                                    static_cast<int>(kKvHeads), static_cast<int>(kHeadDim));

  auto bf16 = DataTypeImpl::GetType<BFloat16>();
  auto u8 = DataTypeImpl::GetType<uint8_t>();
  auto i32 = DataTypeImpl::GetType<int32_t>();

  for (const char* preset : {"k4v4_cptc", "k4v2_cptc", "k2v2_cptc"}) {
    SCOPED_TRACE(preset);
    SessionOptions so;
    ASSERT_STATUS_OK(so.config_options.AddConfigEntry(kOrtSessionOptionsKvCachePreset, preset));
    ASSERT_STATUS_OK(so.config_options.AddConfigEntry(kOrtSessionOptionsKvCacheStrict, "1"));
    InferenceSessionWrapper sess{so, GetEnvironment()};
    ASSERT_STATUS_OK(sess.RegisterExecutionProvider(DefaultCudaExecutionProvider()));
    ASSERT_STATUS_OK(sess.Load(model_bytes.data(), static_cast<int>(model_bytes.size())));
    ASSERT_STATUS_OK(sess.Initialize());

    KvCacheFormatPair pair;
    ASSERT_TRUE(ResolveKvPreset(preset, pair));
    const auto kl = pair.k.Layout(kHeadDim, kDataTypeBFloat16);
    const auto vl = pair.v.Layout(kHeadDim, kDataTypeBFloat16);

    const size_t slots = static_cast<size_t>(kNumBlocks * kBlockSize * kKvHeads);
    void* pk_d = UploadToDevice(std::vector<uint8_t>(slots * static_cast<size_t>(kl.data_extent), 0));
    void* pv_d = UploadToDevice(std::vector<uint8_t>(slots * static_cast<size_t>(vl.data_extent), 0));
    void* ks_d = UploadToDevice(std::vector<uint8_t>(slots * static_cast<size_t>(kl.side_extent), 0));
    void* vs_d = UploadToDevice(std::vector<uint8_t>(slots * static_cast<size_t>(vl.side_extent), 0));
    std::vector<int32_t> bt(kNumBlocks);
    for (int64_t j = 0; j < kNumBlocks; ++j) bt[static_cast<size_t>(j)] = static_cast<int32_t>(kNumBlocks - 1 - j);
    void* bt_d = UploadToDevice(bt);

    auto pk = MakeGpuOrtValue({kNumBlocks, kBlockSize, kKvHeads, kl.data_extent}, u8, pk_d);
    auto pv = MakeGpuOrtValue({kNumBlocks, kBlockSize, kKvHeads, vl.data_extent}, u8, pv_d);
    auto ks = MakeGpuOrtValue({kNumBlocks, kBlockSize, kKvHeads, kl.side_extent}, u8, ks_d);
    auto vs = MakeGpuOrtValue({kNumBlocks, kBlockSize, kKvHeads, vl.side_extent}, u8, vs_d);
    auto btv = MakeGpuOrtValue({1, kNumBlocks}, i32, bt_d);
    int64_t generation = 0;

    struct Step {
      int32_t start;
      int32_t length;
      const std::vector<float>& values;
    };
    auto run_batch = [&](std::initializer_list<Step> rows, const OrtValue& table,
                         std::vector<BFloat16>& out_vec, InferenceSessionWrapper& runner) -> Status {
      std::vector<BFloat16> q, k, v;
      std::vector<int32_t> cu{0}, past;
      for (const auto& [start, length, values] : rows) {
        const auto append = [start, length](std::vector<BFloat16>& dst, const std::vector<float>& src, size_t width) {
          auto converted = ToBf16(src, start * width, length * width);
          dst.insert(dst.end(), converted.begin(), converted.end());
        };
        append(q, q_f32, kNumHeads * kHeadDim);
        append(k, k_f32, kKvHeads * kHeadDim);
        append(v, values, kKvHeads * kHeadDim);
        cu.push_back(cu.back() + length);
        past.push_back(start);
      }
      const int64_t tokens = cu.back();
      const int64_t batch = static_cast<int64_t>(rows.size());
      void* q_d = UploadToDevice(q);
      void* k_d = UploadToDevice(k);
      void* v_d = UploadToDevice(v);
      void* cu_d = UploadToDevice(cu);
      void* past_d = UploadToDevice(past);
      void* out_d = UploadToDevice(std::vector<BFloat16>(
          static_cast<size_t>(tokens) * kNumHeads * kHeadDim, BFloat16(0.0f)));
      auto release = gsl::finally([&]() {
        for (void* p : {q_d, k_d, v_d, cu_d, past_d, out_d}) cudaFree(p);
      });

      std::unique_ptr<IOBinding> io;
      ORT_RETURN_IF_ERROR(runner.NewIOBinding(&io));
      ORT_RETURN_IF_ERROR(io->BindInput("q", MakeGpuOrtValue({tokens, kNumHeads * kHeadDim}, bf16, q_d)));
      ORT_RETURN_IF_ERROR(io->BindInput("k", MakeGpuOrtValue({tokens, kKvHeads * kHeadDim}, bf16, k_d)));
      ORT_RETURN_IF_ERROR(io->BindInput("v", MakeGpuOrtValue({tokens, kKvHeads * kHeadDim}, bf16, v_d)));
      ORT_RETURN_IF_ERROR(io->BindInput("past_key_values.0.key", pk));
      ORT_RETURN_IF_ERROR(io->BindInput("past_key_values.0.value", pv));
      ORT_RETURN_IF_ERROR(io->BindInput("past_key_values.0.key_side", ks));
      ORT_RETURN_IF_ERROR(io->BindInput("past_key_values.0.value_side", vs));
      ORT_RETURN_IF_ERROR(io->BindInput("cumulative_seqlens_q", MakeGpuOrtValue({batch + 1}, i32, cu_d)));
      ORT_RETURN_IF_ERROR(io->BindInput("past_seqlens", MakeGpuOrtValue({batch}, i32, past_d)));
      ORT_RETURN_IF_ERROR(io->BindInput("block_table", table));
      if (&runner == &sess) {
        ORT_RETURN_IF_ERROR(io->BindInput("cptc_cache_generation",
                                          MakeCpuOrtValue({}, DataTypeImpl::GetType<int64_t>(), &generation)));
      }
      ORT_RETURN_IF_ERROR(io->BindOutput("out", MakeGpuOrtValue({tokens, kNumHeads * kHeadDim}, bf16, out_d)));
      ORT_RETURN_IF_ERROR(io->BindOutput("present.0.key", pk));
      ORT_RETURN_IF_ERROR(io->BindOutput("present.0.value", pv));
      ORT_RETURN_IF_ERROR(io->BindOutput("present.0.key_side", ks));
      ORT_RETURN_IF_ERROR(io->BindOutput("present.0.value_side", vs));
      ORT_RETURN_IF_NOT(cudaDeviceSynchronize() == cudaSuccess, "cudaDeviceSynchronize failed");
      ORT_RETURN_IF_ERROR(runner.Run(*io));
      ORT_RETURN_IF_NOT(cudaDeviceSynchronize() == cudaSuccess, "cudaDeviceSynchronize failed");
      out_vec = DownloadFromDevice<BFloat16>(out_d, q.size());
      return Status::OK();
    };
    auto run_step = [&](int32_t start_tok, int32_t seq_len, const std::vector<float>& values,
                        std::vector<BFloat16>& out_vec, InferenceSessionWrapper* session = nullptr) {
      return run_batch({{start_tok, seq_len, values}}, btv, out_vec, session ? *session : sess);
    };

    auto relative_error = [&](const std::vector<BFloat16>& out, size_t offset) {
      double num = 0.0, den = 0.0;
      for (size_t i = 0; i < out.size(); ++i) {
        const double a = out[i].ToFloat(), b = ref[offset + i];
        EXPECT_TRUE(std::isfinite(a));
        num += (a - b) * (a - b);
        den += b * b;
      }
      return std::sqrt(num / std::max(den, 1e-30));
    };

    std::vector<BFloat16> prefill, out;
    ASSERT_STATUS_OK(run_step(0, kPreSeq, v_f32, prefill));
    EXPECT_LT(relative_error(prefill, 0), 0.01);
    for (int s = 0; s < kDecSteps; ++s) {
      ASSERT_STATUS_OK(run_step(kPreSeq + s, 1, v_f32, out));
    }
    const size_t last_off = static_cast<size_t>(kTotalSeq - 1) * kNumHeads * kHeadDim;
    // Decode mixes packed and windowed rows. Budget for 2-bit values even when keys are 4-bit.
    const double decode_error_limit = pair.k.bits_per_value == 2 ? 0.135 : pair.v.bits_per_value == 2 ? 0.125
                                                                                                      : 0.08;
    EXPECT_LT(relative_error(out, last_off), decode_error_limit);

    if (kHeadDim == 128) {
      void* other_k = UploadToDevice(std::vector<uint8_t>(slots * kl.data_extent, 0));
      void* other_v = UploadToDevice(std::vector<uint8_t>(slots * vl.data_extent, 0));
      void* other_ks = UploadToDevice(std::vector<uint8_t>(slots * kl.side_extent, 0));
      void* other_vs = UploadToDevice(std::vector<uint8_t>(slots * vl.side_extent, 0));
      auto release_pool = gsl::finally([&]() {
        for (void* p : {other_k, other_v, other_ks, other_vs}) cudaFree(p);
      });
      auto other_pk = MakeGpuOrtValue({kNumBlocks, kBlockSize, kKvHeads, kl.data_extent}, u8, other_k);
      auto other_pv = MakeGpuOrtValue({kNumBlocks, kBlockSize, kKvHeads, vl.data_extent}, u8, other_v);
      auto other_key_side = MakeGpuOrtValue({kNumBlocks, kBlockSize, kKvHeads, kl.side_extent}, u8, other_ks);
      auto other_value_side = MakeGpuOrtValue({kNumBlocks, kBlockSize, kKvHeads, vl.side_extent}, u8, other_vs);
      auto swap_pool = [&]() {
        std::swap(pk, other_pk);
        std::swap(pv, other_pv);
        std::swap(ks, other_key_side);
        std::swap(vs, other_value_side);
      };
      swap_pool();
      ASSERT_STATUS_OK(run_step(0, kPreSeq, std::vector<float>(v_f32.size(), 32.0f), out));
      swap_pool();
      ASSERT_STATUS_OK(run_step(kTotalSeq - 1, 1, v_f32, out));
      // Rebinding A invalidates the window. Compare to the same packed prefix without a generation input,
      // not to dense attention (which also charges the test for the expected loss of the BF16 window).
      InferenceSessionWrapper packed_only{so, GetEnvironment()};
      ASSERT_STATUS_OK(packed_only.RegisterExecutionProvider(DefaultCudaExecutionProvider()));
      ASSERT_STATUS_OK(packed_only.Load(packed_only_model_bytes.data(), static_cast<int>(packed_only_model_bytes.size())));
      ASSERT_STATUS_OK(packed_only.Initialize());
      std::vector<BFloat16> packed_out;
      ASSERT_STATUS_OK(run_step(kTotalSeq - 1, 1, v_f32, packed_out, &packed_only));
      ASSERT_EQ(out.size(), packed_out.size());
      for (size_t i = 0; i < out.size(); ++i) {
        EXPECT_TRUE(std::isfinite(out[i].ToFloat())) << i;
        EXPECT_EQ(out[i].val, packed_out[i].val) << i;
      }

      // Reusing the same addresses, page IDs and positions cannot reuse the previous request's BF16 rows.
      const std::array<void*, 4> buffers{pk_d, pv_d, ks_d, vs_d};
      const std::array<size_t, 4> sizes{slots * kl.data_extent, slots * vl.data_extent,
                                        slots * kl.side_extent, slots * vl.side_extent};
      std::array<std::vector<uint8_t>, 4> original;
      for (size_t i = 0; i < buffers.size(); ++i) {
        original[i] = DownloadFromDevice<uint8_t>(buffers[i], sizes[i]);
      }
      ASSERT_STATUS_OK(run_step(0, kPreSeq, std::vector<float>(v_f32.size(), 32.0f), out));
      for (size_t i = 0; i < buffers.size(); ++i) {
        ASSERT_EQ(cudaMemcpy(buffers[i], original[i].data(), sizes[i], cudaMemcpyHostToDevice), cudaSuccess);
      }
      ASSERT_STATUS_OK(run_step(kTotalSeq - 1, 1, v_f32, out));
      ASSERT_EQ(out.size(), packed_out.size());
      for (size_t i = 0; i < out.size(); ++i) EXPECT_EQ(out[i].val, packed_out[i].val) << i;

      ASSERT_STATUS_OK(run_step(0, kPreSeq, v_f32, out));
      ASSERT_STATUS_OK(run_step(kPreSeq, 1, v_f32, out));
      for (size_t i = 0; i < buffers.size(); ++i) {
        original[i] = DownloadFromDevice<uint8_t>(buffers[i], sizes[i]);
      }
      ASSERT_STATUS_OK(run_step(kPreSeq, 1, v_f32, packed_out, &packed_only));
      ASSERT_EQ(out.size(), packed_out.size());
      ASSERT_FALSE(std::equal(out.begin(), out.end(), packed_out.begin(),
                              [](BFloat16 a, BFloat16 b) { return a.val == b.val; }));
      // Restoring byte-identical data must invalidate BF16 rows once ownership changes.
      for (size_t i = 0; i < buffers.size(); ++i) {
        ASSERT_EQ(cudaMemcpy(buffers[i], original[i].data(), sizes[i], cudaMemcpyHostToDevice), cudaSuccess);
      }
      ++generation;
      ASSERT_STATUS_OK(run_step(kPreSeq, 1, v_f32, out));
      for (size_t i = 0; i < out.size(); ++i) EXPECT_EQ(out[i].val, packed_out[i].val) << i;

      // Roll back into a sealed sink sub-block and leave it partial. The retaining session owns the BF16
      // prefix, but an ordinary continuation must also work in a session that only has the packed cache.
      ASSERT_STATUS_OK(run_step(0, kPreSeq, v_f32, out));
      ASSERT_STATUS_OK(run_step(1, 1, v_f32, out));
      for (BFloat16 value : out) ASSERT_TRUE(std::isfinite(value.ToFloat()));
      ASSERT_STATUS_OK(run_step(2, 1, v_f32, packed_out, &packed_only));
      for (BFloat16 value : packed_out) ASSERT_TRUE(std::isfinite(value.ToFloat()));

      // Reject a batch when its second row lost its BF16 prefix, without trimming the first row's mask.
      void* batch_table_d = UploadToDevice(bt);
      auto release_table = gsl::finally([&]() { cudaFree(batch_table_d); });
      auto batch_table = MakeGpuOrtValue({2, kNumBlocks / 2}, i32, batch_table_d);
      ASSERT_STATUS_OK(run_batch({{0, 16, v_f32}, {0, 16, v_f32}}, batch_table, out, sess));
      const size_t second_side_offset = static_cast<size_t>(bt[kNumBlocks / 2]) * kBlockSize *
                                        kKvHeads * vl.side_extent;
      auto* second_residual_scale = static_cast<uint8_t*>(vs_d) + second_side_offset;
      const uint8_t changed_scale = DownloadFromDevice<uint8_t>(second_residual_scale, 1)[0] ^ 1;
      ASSERT_EQ(cudaMemcpy(second_residual_scale, &changed_scale, 1, cudaMemcpyHostToDevice), cudaSuccess);
      ASSERT_STATUS_OK(run_batch({{5, 1, v_f32}, {5, 1, v_f32}}, batch_table, out, sess));
      ASSERT_EQ(out.size(), static_cast<size_t>(2 * kNumHeads * kHeadDim));
      for (BFloat16 value : out) ASSERT_TRUE(std::isnan(value.ToFloat()));
      ASSERT_STATUS_OK(run_step(8, 1, v_f32, out));
      EXPECT_LT(relative_error(out, 8 * kNumHeads * kHeadDim), 0.01);

      // Physical pages 7 and 11 hash to the same entry in the 64-slot ring. The new page at
      // position 144 must not evict the BF16 rows needed to reseal the prefix at position 128.
      auto collision_bt = bt;
      std::iter_swap(collision_bt.begin() + 8, std::find(collision_bt.begin(), collision_bt.end(), 7));
      std::iter_swap(collision_bt.begin() + 9, std::find(collision_bt.begin(), collision_bt.end(), 11));
      void* collision_table_d = UploadToDevice(collision_bt);
      auto release_collision_table = gsl::finally([&]() { cudaFree(collision_table_d); });
      auto collision_table = MakeGpuOrtValue({1, kNumBlocks}, i32, collision_table_d);
      const std::vector<float> ones(v_f32.size(), 1.0f);
      ++generation;
      ASSERT_STATUS_OK(run_batch({{0, 144, ones}}, collision_table, out, sess));
      ASSERT_STATUS_OK(run_batch({{133, 12, ones}}, collision_table, out, sess));
      ASSERT_EQ(out.size(), static_cast<size_t>(12 * kNumHeads * kHeadDim));
      for (BFloat16 value : out) ASSERT_NEAR(value.ToFloat(), 1.0f, 0.05f);
    }

    if (kHeadDim == 32) {
      // Row 0 reuses the first row's live page IDs. An empty middle row shares a cumulative boundary
      // with row 2, which finishes a sub-block during decode even though row 0 appends more tokens.
      constexpr int kOtherPrefill = 415;
      constexpr int64_t kRowPages = kNumBlocks / 2;
      std::vector<int32_t> batched_table(3 * kRowPages, -1);
      std::copy_n(bt.begin(), kRowPages, batched_table.begin());
      std::copy(bt.begin() + kRowPages, bt.end(), batched_table.begin() + 2 * kRowPages);
      void* batch_table_d = UploadToDevice(batched_table);
      auto release_table = gsl::finally([&]() { cudaFree(batch_table_d); });
      auto table = MakeGpuOrtValue({3, kRowPages}, i32, batch_table_d);
      const std::vector<float> negative(v_f32.size(), -2.0f), positive(v_f32.size(), 1.0f);
      auto check_rows = [](const std::vector<BFloat16>& output, size_t split) {
        for (size_t i = 0; i < output.size(); ++i) {
          ASSERT_NEAR(output[i].ToFloat(), i < split ? -2.0f : 1.0f, 0.05f) << i;
        }
      };
      ASSERT_STATUS_OK(run_batch({{0, kPreSeq, negative}, {0, 0, positive}, {0, kOtherPrefill, positive}},
                                 table, out, sess));
      ASSERT_EQ(out.size(), static_cast<size_t>((kPreSeq + kOtherPrefill) * kNumHeads * kHeadDim));
      check_rows(out, kPreSeq * kNumHeads * kHeadDim);
      ASSERT_STATUS_OK(run_batch({{kPreSeq, 3, negative}, {0, 0, positive}, {kOtherPrefill, 1, positive}},
                                 table, out, sess));
      ASSERT_EQ(out.size(), static_cast<size_t>(4 * kNumHeads * kHeadDim));
      check_rows(out, 3 * kNumHeads * kHeadDim);

      // Rewind and rewrite the previous request's ring pages; position 128 becomes an interior page of the new chunk.
      ASSERT_STATUS_OK(run_step(0, 144, positive, out));
      ASSERT_STATUS_OK(run_step(0, kPreSeq, negative, out));
      ASSERT_STATUS_OK(run_step(kPreSeq, 1, negative, out));
      for (BFloat16 value : out) ASSERT_NEAR(value.ToFloat(), -2.0f, 0.05f);

      // The first partial write must clear both bytes of the split mean scale, including the byte in the
      // still-unwritten second row. An infinite scale there would poison a later packed-cache read.
      const size_t page_start = static_cast<size_t>(bt[0]) * kBlockSize * kKvHeads;
      auto* split_mean_high = static_cast<uint8_t*>(vs_d) + (page_start + kKvHeads) * vl.side_extent + 3;
      ASSERT_EQ(cudaMemset(split_mean_high, 0x7C, 1), cudaSuccess);
      ASSERT_STATUS_OK(run_step(0, 1, v_f32, out));
      EXPECT_EQ(DownloadFromDevice<uint8_t>(split_mean_high, 1)[0], 0);
      ++generation;
      ASSERT_STATUS_OK(run_step(1, 1, v_f32, out));
      for (BFloat16 value : out) ASSERT_TRUE(std::isfinite(value.ToFloat()));
    }

    constexpr int kUnchanged = 129;  // Prefix ends one token into a sub-block that will seal.
    auto changed = v_f32;
    std::fill(changed.begin() + kUnchanged * kKvHeads * kHeadDim, changed.end(), 1.0e6f);
    // This is a new prompt reusing the same physical pages.
    ++generation;
    ASSERT_STATUS_OK(run_step(0, kPreSeq, changed, out));
    for (size_t i = 0; i < static_cast<size_t>(kUnchanged * kNumHeads * kHeadDim); ++i) {
      ASSERT_EQ(prefill[i].val, out[i].val) << i;
    }
    ASSERT_STATUS_OK(run_step(kPreSeq, 1, changed, out));
    for (BFloat16 value : out) ASSERT_TRUE(std::isfinite(value.ToFloat()));
    for (void* p : {pk_d, pv_d, ks_d, vs_d, bt_d}) cudaFree(p);
  }
}

INSTANTIATE_TEST_SUITE_P(HeadAndPageSizes, PagedAttentionCptcTest,
                         testing::Values(std::make_tuple(32, 32), std::make_tuple(64, 32),
                                         std::make_tuple(128, 16), std::make_tuple(256, 64)));

// The relative-position epilogue finishes the output early, so CPTC must append the chunk before it.
TEST(KvCacheLayoutTransformerCudaTest, PagedSealKvCptcRelativePrefillThenDecode) {
  if (DefaultCudaExecutionProvider() == nullptr) {
    GTEST_SKIP() << "CUDA EP unavailable";
  }
  int sm_major = 0;
  ASSERT_EQ(cudaDeviceGetAttribute(&sm_major, cudaDevAttrComputeCapabilityMajor, 0), cudaSuccess);
  if (sm_major < 8) {
    GTEST_SKIP() << "Relative PagedAttention BF16 requires SM80+";
  }
  constexpr int64_t kNumHeads = 24, kKvHeads = 8, kHeadDim = 128, kBlockSize = 32, kNumBlocks = 12;
  constexpr int64_t kDRel = 16, kRelExtent = 1024;
  constexpr int kPreSeq = 200, kDecSteps = 2, kTotalSeq = kPreSeq + kDecSteps;
  const auto bf16_type = ONNX_NAMESPACE::TensorProto_DataType_BFLOAT16;
  auto model = BuildPagedAttentionTestModel(bf16_type, kNumHeads, kKvHeads, kHeadDim, kBlockSize);
  Graph& g = model->MainGraph();
  AttachNodeInput(g, "PagedAttention", 17, "rel_query", MakeTp(bf16_type, {-1, kNumHeads * kDRel}, {"num_tokens", ""}));
  AttachNodeInput(g, "PagedAttention", 18, "rel_pos_table",
                  MakeTp(ONNX_NAMESPACE::TensorProto_DataType_FLOAT, {kDRel, kRelExtent}));
  AttachNodeInput(g, "PagedAttention", kPagedCptcCacheGenerationInput, "cptc_cache_generation",
                  MakeTp(ONNX_NAMESPACE::TensorProto_DataType_INT64, {}));
  std::string model_bytes;
  ASSERT_TRUE(model->ToProto().SerializeToString(&model_bytes));

  const char* preset = "k4v4_cptc";
  SessionOptions so;
  ASSERT_STATUS_OK(so.config_options.AddConfigEntry(kOrtSessionOptionsKvCachePreset, preset));
  ASSERT_STATUS_OK(so.config_options.AddConfigEntry(kOrtSessionOptionsKvCacheStrict, "1"));
  InferenceSessionWrapper sess{so, GetEnvironment()};
  ASSERT_STATUS_OK(sess.RegisterExecutionProvider(DefaultCudaExecutionProvider()));
  ASSERT_STATUS_OK(sess.Load(model_bytes.data(), static_cast<int>(model_bytes.size())));
  ASSERT_STATUS_OK(sess.Initialize());

  // A zero position table makes the relative bias vanish, so the result is causal attention.
  const auto q_f32 = RandomBf16Values(static_cast<size_t>(kTotalSeq) * kNumHeads * kHeadDim, 0.5f, 311);
  const auto k_f32 = RandomBf16Values(static_cast<size_t>(kTotalSeq) * kKvHeads * kHeadDim, 0.7f, 312);
  const auto v_f32 = RandomBf16Values(static_cast<size_t>(kTotalSeq) * kKvHeads * kHeadDim, 0.7f, 313);
  const auto rq_f32 = RandomBf16Values(static_cast<size_t>(kTotalSeq) * kNumHeads * kDRel, 0.5f, 314);
  const auto ref = CpuCausalSdpaRef(q_f32, k_f32, v_f32, kTotalSeq, static_cast<int>(kNumHeads),
                                    static_cast<int>(kKvHeads), static_cast<int>(kHeadDim));

  KvCacheFormatPair pair;
  ASSERT_TRUE(ResolveKvPreset(preset, pair));
  const auto kl = pair.k.Layout(kHeadDim, kDataTypeBFloat16);
  const auto vl = pair.v.Layout(kHeadDim, kDataTypeBFloat16);
  const size_t slots = static_cast<size_t>(kNumBlocks * kBlockSize * kKvHeads);
  std::vector<int32_t> bt(kNumBlocks);
  for (int64_t j = 0; j < kNumBlocks; ++j) bt[static_cast<size_t>(j)] = static_cast<int32_t>(kNumBlocks - 1 - j);
  void* pk_d = UploadToDevice(std::vector<uint8_t>(slots * static_cast<size_t>(kl.data_extent), 0));
  void* pv_d = UploadToDevice(std::vector<uint8_t>(slots * static_cast<size_t>(vl.data_extent), 0));
  void* ks_d = UploadToDevice(std::vector<uint8_t>(slots * static_cast<size_t>(kl.side_extent), 0));
  void* vs_d = UploadToDevice(std::vector<uint8_t>(slots * static_cast<size_t>(vl.side_extent), 0));
  void* bt_d = UploadToDevice(bt);
  void* table_d = UploadToDevice(std::vector<float>(static_cast<size_t>(kDRel * kRelExtent), 0.0f));
  const auto free_buffers = gsl::finally([&]() {
    for (void* p : {pk_d, pv_d, ks_d, vs_d, bt_d, table_d}) cudaFree(p);
  });
  const auto u8 = DataTypeImpl::GetType<uint8_t>();
  const auto i32 = DataTypeImpl::GetType<int32_t>();
  const auto bf16 = DataTypeImpl::GetType<BFloat16>();
  auto pk = MakeGpuOrtValue({kNumBlocks, kBlockSize, kKvHeads, kl.data_extent}, u8, pk_d);
  auto pv = MakeGpuOrtValue({kNumBlocks, kBlockSize, kKvHeads, vl.data_extent}, u8, pv_d);
  auto ks = MakeGpuOrtValue({kNumBlocks, kBlockSize, kKvHeads, kl.side_extent}, u8, ks_d);
  auto vs = MakeGpuOrtValue({kNumBlocks, kBlockSize, kKvHeads, vl.side_extent}, u8, vs_d);
  auto btv = MakeGpuOrtValue({1, kNumBlocks}, i32, bt_d);
  auto table = MakeGpuOrtValue({kDRel, kRelExtent}, DataTypeImpl::GetType<float>(), table_d);
  int64_t generation = 0;

  auto run_step = [&](int32_t start, int32_t length, std::vector<BFloat16>& out_vec) -> Status {
    void* q_d = UploadToDevice(ToBf16(q_f32, start * kNumHeads * kHeadDim, length * kNumHeads * kHeadDim));
    void* k_d = UploadToDevice(ToBf16(k_f32, start * kKvHeads * kHeadDim, length * kKvHeads * kHeadDim));
    void* v_d = UploadToDevice(ToBf16(v_f32, start * kKvHeads * kHeadDim, length * kKvHeads * kHeadDim));
    void* rq_d = UploadToDevice(ToBf16(rq_f32, start * kNumHeads * kDRel, length * kNumHeads * kDRel));
    void* cu_d = UploadToDevice(std::vector<int32_t>{0, length});
    void* past_d = UploadToDevice(std::vector<int32_t>{start});
    void* out_d = UploadToDevice(std::vector<BFloat16>(static_cast<size_t>(length) * kNumHeads * kHeadDim));
    const auto release = gsl::finally([&]() {
      for (void* p : {q_d, k_d, v_d, rq_d, cu_d, past_d, out_d}) cudaFree(p);
    });
    std::unique_ptr<IOBinding> io;
    ORT_RETURN_IF_ERROR(sess.NewIOBinding(&io));
    ORT_RETURN_IF_ERROR(io->BindInput("q", MakeGpuOrtValue({length, kNumHeads * kHeadDim}, bf16, q_d)));
    ORT_RETURN_IF_ERROR(io->BindInput("k", MakeGpuOrtValue({length, kKvHeads * kHeadDim}, bf16, k_d)));
    ORT_RETURN_IF_ERROR(io->BindInput("v", MakeGpuOrtValue({length, kKvHeads * kHeadDim}, bf16, v_d)));
    ORT_RETURN_IF_ERROR(io->BindInput("rel_query", MakeGpuOrtValue({length, kNumHeads * kDRel}, bf16, rq_d)));
    ORT_RETURN_IF_ERROR(io->BindInput("rel_pos_table", table));
    ORT_RETURN_IF_ERROR(io->BindInput("past_key_values.0.key", pk));
    ORT_RETURN_IF_ERROR(io->BindInput("past_key_values.0.value", pv));
    ORT_RETURN_IF_ERROR(io->BindInput("past_key_values.0.key_side", ks));
    ORT_RETURN_IF_ERROR(io->BindInput("past_key_values.0.value_side", vs));
    ORT_RETURN_IF_ERROR(io->BindInput("cumulative_seqlens_q", MakeGpuOrtValue({2}, i32, cu_d)));
    ORT_RETURN_IF_ERROR(io->BindInput("past_seqlens", MakeGpuOrtValue({1}, i32, past_d)));
    ORT_RETURN_IF_ERROR(io->BindInput("block_table", btv));
    ORT_RETURN_IF_ERROR(io->BindInput("cptc_cache_generation",
                                      MakeCpuOrtValue({}, DataTypeImpl::GetType<int64_t>(), &generation)));
    ORT_RETURN_IF_ERROR(io->BindOutput("out", MakeGpuOrtValue({length, kNumHeads * kHeadDim}, bf16, out_d)));
    ORT_RETURN_IF_ERROR(io->BindOutput("present.0.key", pk));
    ORT_RETURN_IF_ERROR(io->BindOutput("present.0.value", pv));
    ORT_RETURN_IF_ERROR(io->BindOutput("present.0.key_side", ks));
    ORT_RETURN_IF_ERROR(io->BindOutput("present.0.value_side", vs));
    ORT_RETURN_IF_ERROR(sess.Run(*io));
    ORT_RETURN_IF_NOT(cudaDeviceSynchronize() == cudaSuccess, "cudaDeviceSynchronize failed");
    out_vec = DownloadFromDevice<BFloat16>(out_d, static_cast<size_t>(length) * kNumHeads * kHeadDim);
    return Status::OK();
  };
  auto relative_error = [&](const std::vector<BFloat16>& out, size_t offset) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < out.size(); ++i) {
      const double a = out[i].ToFloat(), b = ref[offset + i];
      EXPECT_TRUE(std::isfinite(a)) << i;
      num += (a - b) * (a - b);
      den += b * b;
    }
    return std::sqrt(num / std::max(den, 1e-30));
  };

  std::vector<BFloat16> out;
  ASSERT_STATUS_OK(run_step(0, kPreSeq, out));
  EXPECT_LT(relative_error(out, 0), 0.01);
  for (int s = 0; s < kDecSteps; ++s) {
    ASSERT_STATUS_OK(run_step(kPreSeq + s, 1, out));
    EXPECT_LT(relative_error(out, static_cast<size_t>(kPreSeq + s) * kNumHeads * kHeadDim), 0.08) << "step " << s;
  }
}

TEST(KvCacheLayoutTransformerCudaTest, PagedSealKvCptcFp16RotationAndConstantResidual) {
  if (DefaultCudaExecutionProvider() == nullptr) {
    GTEST_SKIP() << "CUDA EP unavailable";
  }
  constexpr int64_t kHeadDim = 256, kPageSize = 16, kPages = 2;
  auto model = BuildPagedAttentionTestModel(ONNX_NAMESPACE::TensorProto_DataType_FLOAT16, 1, 1, kHeadDim, kPageSize);
  std::string model_bytes;
  ASSERT_TRUE(model->ToProto().SerializeToString(&model_bytes));

  const auto fp16 = DataTypeImpl::GetType<MLFloat16>();
  const auto u8 = DataTypeImpl::GetType<uint8_t>();
  const auto i32 = DataTypeImpl::GetType<int32_t>();
  for (const char* preset : {"k4v4_cptc", "k2v2_cptc"}) {
    SCOPED_TRACE(preset);
    SessionOptions so;
    ASSERT_STATUS_OK(so.config_options.AddConfigEntry(kOrtSessionOptionsKvCachePreset, preset));
    ASSERT_STATUS_OK(so.config_options.AddConfigEntry(kOrtSessionOptionsKvCacheStrict, "1"));
    ASSERT_STATUS_OK(so.config_options.AddConfigEntry(kOrtSessionOptionsKvCacheCptcWindowBytes, "0"));
    OrtCUDAProviderOptionsV2 provider_options{};
    provider_options.do_copy_in_default_stream = true;
    provider_options.enable_cuda_graph = true;
    auto cuda_ep = CudaExecutionProviderWithOptions(&provider_options);
    ASSERT_NE(cuda_ep, nullptr);
    const auto* ep = cuda_ep.get();
    InferenceSessionWrapper sess{so, GetEnvironment()};
    ASSERT_STATUS_OK(sess.RegisterExecutionProvider(std::move(cuda_ep)));
    ASSERT_STATUS_OK(sess.Load(model_bytes.data(), static_cast<int>(model_bytes.size())));
    ASSERT_STATUS_OK(sess.Initialize());

    KvCacheFormatPair pair;
    ASSERT_TRUE(ResolveKvPreset(preset, pair));
    const auto layout = pair.v.Layout(kHeadDim, kDataTypeFloat16);
    const auto packed = std::vector<uint8_t>(kPages * kPageSize * layout.data_extent);
    const auto side = std::vector<uint8_t>(kPages * kPageSize * layout.side_extent);
    void* pk_d = UploadToDevice(packed);
    void* pv_d = UploadToDevice(packed);
    void* ks_d = UploadToDevice(side);
    void* vs_d = UploadToDevice(side);
    void* bt_d = UploadToDevice(std::vector<int32_t>{0, 1});
    auto release_cache = gsl::finally([&]() {
      for (void* p : {pk_d, pv_d, ks_d, vs_d, bt_d}) cudaFree(p);
    });
    const auto pk = MakeGpuOrtValue({kPages, kPageSize, 1, layout.data_extent}, u8, pk_d);
    const auto pv = MakeGpuOrtValue({kPages, kPageSize, 1, layout.data_extent}, u8, pv_d);
    const auto ks = MakeGpuOrtValue({kPages, kPageSize, 1, layout.side_extent}, u8, ks_d);
    const auto vs = MakeGpuOrtValue({kPages, kPageSize, 1, layout.side_extent}, u8, vs_d);

    auto run_step = [&](int32_t past, const std::vector<MLFloat16>& values, std::vector<MLFloat16>& out,
                        const int32_t* replay_past = nullptr) -> Status {
      const auto count = static_cast<int32_t>(values.size() / kHeadDim);
      void* zeros_d = UploadToDevice(std::vector<MLFloat16>(values.size(), MLFloat16(0.0f)));
      void* v_d = UploadToDevice(values);
      void* out_d = UploadToDevice(std::vector<MLFloat16>(values.size(), MLFloat16(0.0f)));
      void* cu_d = UploadToDevice(std::vector<int32_t>{0, count});
      void* past_d = UploadToDevice(std::vector<int32_t>{past});
      auto release = gsl::finally([&]() {
        for (void* p : {zeros_d, v_d, out_d, cu_d, past_d}) cudaFree(p);
      });

      std::unique_ptr<IOBinding> io;
      ORT_RETURN_IF_ERROR(sess.NewIOBinding(&io));
      ORT_RETURN_IF_ERROR(io->BindInput("q", MakeGpuOrtValue({count, kHeadDim}, fp16, zeros_d)));
      ORT_RETURN_IF_ERROR(io->BindInput("k", MakeGpuOrtValue({count, kHeadDim}, fp16, zeros_d)));
      ORT_RETURN_IF_ERROR(io->BindInput("v", MakeGpuOrtValue({count, kHeadDim}, fp16, v_d)));
      ORT_RETURN_IF_ERROR(io->BindInput("past_key_values.0.key", pk));
      ORT_RETURN_IF_ERROR(io->BindInput("past_key_values.0.value", pv));
      ORT_RETURN_IF_ERROR(io->BindInput("past_key_values.0.key_side", ks));
      ORT_RETURN_IF_ERROR(io->BindInput("past_key_values.0.value_side", vs));
      ORT_RETURN_IF_ERROR(io->BindInput("cumulative_seqlens_q", MakeGpuOrtValue({2}, i32, cu_d)));
      ORT_RETURN_IF_ERROR(io->BindInput("past_seqlens", MakeGpuOrtValue({1}, i32, past_d)));
      ORT_RETURN_IF_ERROR(io->BindInput("block_table", MakeGpuOrtValue({1, kPages}, i32, bt_d)));
      ORT_RETURN_IF_ERROR(io->BindOutput("out", MakeGpuOrtValue({count, kHeadDim}, fp16, out_d)));
      ORT_RETURN_IF_ERROR(io->BindOutput("present.0.key", pk));
      ORT_RETURN_IF_ERROR(io->BindOutput("present.0.value", pv));
      ORT_RETURN_IF_ERROR(io->BindOutput("present.0.key_side", ks));
      ORT_RETURN_IF_ERROR(io->BindOutput("present.0.value_side", vs));
      RunOptions run_options;
      ORT_RETURN_IF_ERROR(run_options.config_options.AddConfigEntry("gpu_graph_id", replay_past ? "1" : "-1"));
      if (replay_past) {
        for (int i = 0; i < 4; ++i) {
          ORT_RETURN_IF_ERROR(sess.Run(run_options, *io));
        }
        ORT_RETURN_IF_NOT(ep->IsGraphCaptured(1), "SealKV budget-zero CUDA graph was not captured");
        ORT_RETURN_IF_NOT(cudaMemcpy(past_d, replay_past, sizeof(*replay_past), cudaMemcpyHostToDevice) == cudaSuccess,
                          "Failed to update device past length before replay");
        ORT_RETURN_IF_NOT(cudaDeviceSynchronize() == cudaSuccess, "cudaDeviceSynchronize failed");
      }
      ORT_RETURN_IF_ERROR(sess.Run(run_options, *io));
      ORT_RETURN_IF_NOT(cudaDeviceSynchronize() == cudaSuccess, "cudaDeviceSynchronize failed");
      out = DownloadFromDevice<MLFloat16>(out_d, values.size());
      return Status::OK();
    };

    // A row aligned to the seed-0 signs concentrates into one rotated channel (8192 * 16).
    constexpr uint32_t kSigns[] = {0x9B452DCCu, 0xF6895C94u, 0x7C254F61u, 0x256D31DCu,
                                   0x88255FD3u, 0x92BD70E1u, 0xD8E42DE1u, 0xAE1B855Cu};
    std::vector<MLFloat16> wide(kHeadDim), out;
    for (int d = 0; d < kHeadDim; ++d) {
      wide[d] = MLFloat16((kSigns[d / 32] & (1u << (d % 32))) != 0 ? -8192.0f : 8192.0f);
    }
    ASSERT_STATUS_OK(run_step(0, wide, out));
    for (int d = 0; d < kHeadDim; ++d) EXPECT_EQ(out[d].ToFloat(), wide[d].ToFloat()) << d;

    // A spike in input channel zero rotates to a constant row. The previous prefix must remain
    // visible through the packed fallback after crossing the page boundary with the BF16 window disabled.
    std::vector<MLFloat16> prefix(15 * kHeadDim, MLFloat16(0.0f));
    for (int token = 0; token < 15; ++token) prefix[token * kHeadDim] = MLFloat16(16.0f);
    ASSERT_STATUS_OK(run_step(0, prefix, out));
    const std::vector<MLFloat16> zero(kHeadDim, MLFloat16(0.0f));
    ASSERT_STATUS_OK(run_step(15, zero, out));
    ASSERT_STATUS_OK(run_step(16, zero, out));
    EXPECT_NEAR(out.front().ToFloat(), 240.0f / 17, 4.0f);
    for (auto v : out) EXPECT_TRUE(std::isfinite(v.ToFloat()));
    const auto eager = out;

    // Completing a block from one prefill chunk seals it, even with no BF16 window.
    // The first row must not be reconstructed from a mean that includes discarded suffix rows.
    std::vector<MLFloat16> full(kPageSize * kHeadDim, MLFloat16(0.0f));
    for (int token = 1; token < kPageSize; ++token) full[token * kHeadDim] = MLFloat16(32.0f);
    ASSERT_STATUS_OK(run_step(0, full, out));
    const auto sealed_key = DownloadFromDevice<uint8_t>(pk_d, packed.size());
    const auto sealed_value = DownloadFromDevice<uint8_t>(pv_d, packed.size());
    const auto sealed_key_side = DownloadFromDevice<uint8_t>(ks_d, side.size());
    const auto sealed_value_side = DownloadFromDevice<uint8_t>(vs_d, side.size());
    ASSERT_STATUS_OK(run_step(1, zero, out));
    for (auto v : out) EXPECT_TRUE(std::isnan(v.ToFloat()));
    EXPECT_EQ(DownloadFromDevice<uint8_t>(pk_d, packed.size()), sealed_key);
    EXPECT_EQ(DownloadFromDevice<uint8_t>(pv_d, packed.size()), sealed_value);
    EXPECT_EQ(DownloadFromDevice<uint8_t>(ks_d, side.size()), sealed_key_side);
    EXPECT_EQ(DownloadFromDevice<uint8_t>(vs_d, side.size()), sealed_value_side);

    // An aligned continuation remains valid, including after a rejected invocation.
    ASSERT_STATUS_OK(run_step(16, zero, out));
    for (auto v : out) EXPECT_TRUE(std::isfinite(v.ToFloat()));

    ASSERT_STATUS_OK(run_step(0, prefix, out));
    const int32_t replay_past = 16;
    ASSERT_STATUS_OK(run_step(15, zero, out, &replay_past));
    ASSERT_EQ(out.size(), eager.size());
    for (size_t i = 0; i < eager.size(); ++i) EXPECT_EQ(out[i].val, eager[i].val) << i;
  }
}
#endif  // defined(USE_INT4_KV_CACHE)

#endif  // defined(USE_CUDA)

#endif  // !defined(DISABLE_CONTRIB_OPS)

}  // namespace test
}  // namespace onnxruntime
