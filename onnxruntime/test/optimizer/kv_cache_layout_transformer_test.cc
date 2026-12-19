// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

#if defined(USE_CUDA)
#include <cuda_runtime.h>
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

// One DynamicSparseAttention layer (H=2 x D=256 by default) with a [1, kv_heads, capacity, D] BNSH cache.
std::unique_ptr<Model> BuildDynamicSparseAttentionTestModel(int64_t heads = 16, int64_t kv_heads = 2,
                                                            int64_t head_dim = 256, int64_t capacity = 64,
                                                            int64_t max_selected = 8, bool present_outputs = true,
                                                            bool head_sink = false,
                                                            const std::string& attention_mode = "") {
  std::unordered_map<std::string, int> domain_to_version = {{kOnnxDomain, 19}, {kMSDomain, 1}};
  auto model = std::make_unique<Model>("dsa_kv_layout_test", false, ModelMetaData(), PathString(),
                                       IOnnxRuntimeOpSchemaRegistryList(), domain_to_version,
                                       std::vector<ONNX_NAMESPACE::FunctionProto>(),
                                       logging::LoggingManager::DefaultLogger());
  Graph& g = model->MainGraph();
  const int32_t bf16 = ONNX_NAMESPACE::TensorProto_DataType_BFLOAT16;
  const int32_t i32 = ONNX_NAMESPACE::TensorProto_DataType_INT32;
  auto q_tp = MakeTp(bf16, {1, -1, heads * head_dim}, {"", "seq", ""});
  auto kv_tp = MakeTp(bf16, {1, -1, kv_heads * head_dim}, {"", "seq", ""});
  auto cache_tp = MakeTp(bf16, {1, kv_heads, capacity, head_dim});
  auto sel_tp = MakeTp(i32, {-1, max_selected}, {"rows", ""});
  auto cnt_tp = MakeTp(i32, {-1}, {"rows"});
  auto one_tp = MakeTp(i32, {1});
  auto sink_tp = MakeTp(bf16, {heads});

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
                     std::vector<std::string> eps = {"CUDAExecutionProvider"}) {
  ConfigOptions opts;
  for (const auto& [key, value] : entries) {
    ORT_RETURN_IF_ERROR(opts.AddConfigEntry(key, value.c_str()));
  }
  KvCacheLayoutConfig cfg;
  ORT_RETURN_IF_ERROR(ParseKvCacheLayoutConfig(opts, cfg));
  KvCacheLayoutTransformer xf(cfg, std::move(eps), KvFormatBuildFeatures{true, true});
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
      {"k=bf16|v=fp16", kDataTypeBFloat16, 256, kDataTypeUndefined, 0,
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
    std::string err;
    ASSERT_TRUE(ParseKvFormatPair(c.name, pair, err)) << err;
    const std::string serialized = KvFormatPairToString(pair);
    KvCacheFormatPair parsed;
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

  for (const char* preset : {"k=bf16|v=fp16", "int8_g64", "fp8_token_head", "nvfp4_g16", "k8v4"}) {
    SCOPED_TRACE(preset);
    KvFormatCapsQuery q;
    q.op_type = "PagedAttention";
    q.registered_eps = cuda_eps;
    q.activation_type = kDataTypeBFloat16;
    q.head_dim = 256;
    q.features = feats;
    std::string err;
    ASSERT_TRUE(ParseKvFormatPair(preset, q.pair, err)) << err;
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

// Without cache shape annotations, DynamicSparseAttention side planes follow its contiguous
// [batch, kv_heads, capacity, side] layout rather than the paged [blocks, block_size, kv_heads, side] layout.
TEST(KvCacheLayoutTransformerTest, UnannotatedDynamicSparseAttentionCacheUsesContiguousSideShape) {
  auto model = BuildDynamicSparseAttentionTestModel(/*heads=*/16, /*kv_heads=*/2, /*head_dim=*/256);
  Graph& graph = model->MainGraph();
  for (const char* name : {"past_key_values.0.key", "past_key_values.0.value", "present.0.key", "present.0.value"}) {
    graph.GetNodeArg(name)->ClearShape();
  }
  bool modified = false;
  ASSERT_STATUS_OK(ApplyKvLayout(graph, {{kOrtSessionOptionsKvCachePreset, "nvfp4_g16"}}, modified));
  ASSERT_TRUE(modified);
  for (const char* name : {"past_key_values.0.key_side", "past_key_values.0.value_side"}) {
    SCOPED_TRACE(name);
    const NodeArg* side = graph.GetNodeArg(name);
    ASSERT_NE(side, nullptr);
    ASSERT_NE(side->Shape(), nullptr);
    ASSERT_EQ(side->Shape()->dim_size(), 4);
    EXPECT_EQ(side->Shape()->dim(0).dim_param(), "batch_size");
    EXPECT_EQ(side->Shape()->dim(1).dim_value(), 2);
    EXPECT_EQ(side->Shape()->dim(2).dim_param(), "cache_capacity");
    EXPECT_EQ(side->Shape()->dim(3).dim_value(), 256 / 16);
  }
}

TEST(KvCacheLayoutTransformerTest, LegacyConstraintRejectsAsymmetricPagedAttention) {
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
  ASSERT_STATUS_OK(ApplyKvLayout(graph, {{kOrtSessionOptionsKvCachePreset, "k=bf16|v=fp16"}}, modified));
  ASSERT_TRUE(modified);
  EXPECT_FALSE(resolver.ResolveKernelTypeStr(*node, "T_CACHE", args).IsOK());
  EXPECT_STATUS_OK(resolver.ResolveKernelTypeStr(*node, "T_CACHE_K", args));
  EXPECT_STATUS_OK(resolver.ResolveKernelTypeStr(*node, "T_CACHE_V", args));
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

#endif  // !defined(DISABLE_CONTRIB_OPS)

namespace {

KvFormatCapsResult QueryCaps(std::string_view op, std::string_view spec, int32_t act = kDataTypeBFloat16,
                             int64_t head_dim = 128) {
  KvFormatCapsQuery q;
  q.op_type = op;
  q.registered_eps = {"CUDAExecutionProvider"};
  q.activation_type = act;
  q.head_dim = head_dim;
  q.features = KvFormatBuildFeatures{true, true};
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
  for (const char* spec : {"k=bf16|v=fp16", "int8_g64", "fp8_token_head", "nvfp4_g16", "k8v4", "int8", "int4"}) {
    SCOPED_TRACE(spec);
    const auto r = QueryCaps("PagedAttention", spec);
    ASSERT_TRUE(r.supported) << r.reason;
    EXPECT_EQ(r.quality, KvFormatQuality::kExperimental);
  }
  // bf16 activations + fp16 cache are experimental (fp16 activations stay on the tuned backends).
  EXPECT_EQ(QueryCaps("PagedAttention", "fp16").quality, KvFormatQuality::kExperimental);
  EXPECT_EQ(QueryCaps("PagedAttention", "fp16", kDataTypeFloat16).quality, KvFormatQuality::kProduction);

  // Not implemented.
  for (const char* spec : {"linear;elem=int8;scale=token_head;st=f16",       // int8 token-head scales must be fp32
                           "linear;elem=fp8e4m3;scale=token_head;st=f32",    // fp8 token-head scales must be fp16
                           "linear;elem=int8;scale=g32;st=f16",              // only g64
                           "linear;elem=int8;scale=tensor;st=f32;rot=hd",    // rotation needs dynamic scales
                           "k=linear;elem=int8;scale=g64;st=f16|v=fp16"}) {  // no int8 K / fp16 V kernel
    SCOPED_TRACE(spec);
    EXPECT_FALSE(QueryCaps("PagedAttention", spec).supported);
  }
  // bf16 K / fp16 V is registered only for bf16 activations; the experimental kernels need power-of-2 head_dim.
  EXPECT_FALSE(QueryCaps("PagedAttention", "k=bf16|v=fp16", kDataTypeFloat16).supported);
  EXPECT_FALSE(QueryCaps("PagedAttention", "int8", kDataTypeBFloat16, 96).supported);
  EXPECT_TRUE(QueryCaps("PagedAttention", "fp8", kDataTypeBFloat16, 96).supported);

  // SparsePagedAttention: native and static int8 only; per-(token, head) scales (shorthand "int8") are not implemented.
  EXPECT_EQ(QueryCaps("SparsePagedAttention", "auto").quality, KvFormatQuality::kProduction);
  EXPECT_TRUE(QueryCaps("SparsePagedAttention", "linear;elem=int8;scale=channel;st=f32").supported);
  for (const char* spec : {"int8", "fp8", "int4", "int8_g64", "fp8_token_head", "nvfp4_g16", "k8v4", "fp16"}) {
    SCOPED_TRACE(spec);
    EXPECT_FALSE(QueryCaps("SparsePagedAttention", spec).supported);
  }

  // DynamicSparseAttention: native (activation or fp16) and per-channel int8 are production; the rotated
  // k8v4 / nvfp4_g16 presets run on the experimental dynamic-KV kernels; other quantized formats are rejected.
  EXPECT_TRUE(QueryCaps("DynamicSparseAttention", "fp16").supported);
  EXPECT_TRUE(QueryCaps("DynamicSparseAttention", "linear;elem=int8;scale=channel;st=f32").supported);
  for (const char* spec : {"k8v4", "nvfp4_g16"}) {
    SCOPED_TRACE(spec);
    const auto r = QueryCaps("DynamicSparseAttention", spec);
    ASSERT_TRUE(r.supported) << r.reason;
    EXPECT_EQ(r.quality, KvFormatQuality::kExperimental);
    EXPECT_FALSE(QueryCaps("DynamicSparseAttention", spec, kDataTypeFloat16, 96).supported);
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
  auto make_registry = [](std::vector<MLDataType> cache_types, bool legacy = false) {
    auto registry = std::make_unique<KernelRegistry>();
    KernelDefBuilder builder;
    builder.SetName("PagedAttention").SetDomain(kMSDomain).SinceVersion(1).Provider(kCudaExecutionProvider);
    if (legacy) {
      builder.TypeConstraint("T_CACHE", cache_types);
    } else {
      builder.TypeConstraint("T_CACHE_K", cache_types).TypeConstraint("T_CACHE_V", cache_types);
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
  // No PagedAttention kernel to inspect: leave validation to the plugin's kernels.
  const auto unknown = KvFormatBuildFeaturesFromKernelRegistry(KernelRegistry());
  EXPECT_TRUE(unknown.runtime_kv_formats);
  EXPECT_TRUE(unknown.cuda_fp8_kv);
  EXPECT_TRUE(unknown.cuda_int4_kv);

  // A plugin built before the K/V split registers the symmetric T_CACHE constraint; its kernels ignore the format
  // attributes, so no rewrite may target it, not even a native-format one the in-tree CUDA EP supports.
  const auto legacy = KvFormatBuildFeaturesFromKernelRegistry(
      *make_registry({DataTypeImpl::GetTensorType<MLFloat16>(), DataTypeImpl::GetTensorType<uint8_t>()}, true));
  EXPECT_FALSE(legacy.runtime_kv_formats);
  KvFormatCapsQuery q;
  q.op_type = "PagedAttention";
  q.activation_type = kDataTypeBFloat16;
  q.head_dim = 128;
  std::string err;
  ASSERT_TRUE(ParseKvFormatPair("fp16", q.pair, err)) << err;
  q.registered_eps = {"CUDAExecutionProvider"};
  EXPECT_TRUE(CheckKvFormatCapabilities(q).supported);
  q.registered_eps = {"CudaPluginExecutionProvider"};
  q.plugin_features = legacy;
  const auto res = CheckKvFormatCapabilities(q);
  EXPECT_FALSE(res.supported);
  EXPECT_NE(res.reason.find("predates"), std::string::npos) << res.reason;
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

  // A canonical spec that omits st= selects the scale dtype of the implemented codec.
  KvFormat f;
  ASSERT_TRUE(ParseKvFormat("linear;elem=fp8;scale=token_head", f, err)) << err;
  EXPECT_EQ(ClassifyKvSideCodec(f, kDataTypeBFloat16).kind, KvSideCodecKind::kFp8PerTokenHeadFp16);
  ASSERT_TRUE(ParseKvFormat("linear;elem=int8;scale=g64", f, err)) << err;
  EXPECT_EQ(ClassifyKvSideCodec(f, kDataTypeBFloat16).kind, KvSideCodecKind::kInt8G64Fp16);

  // The same spec selects the same codec as one side of a preset pair.
  for (const auto& [preset, kind] :
       {std::tuple{"k=linear;elem=fp8;scale=token_head|v=fp8", KvSideCodecKind::kFp8PerTokenHeadFp16},
        std::tuple{"k=linear;elem=int8;scale=g64|v=int8", KvSideCodecKind::kInt8G64Fp16},
        std::tuple{"k=linear;elem=int8;scale=token_head|v=int8", KvSideCodecKind::kInt8PerTokenHeadFp32}}) {
    SCOPED_TRACE(preset);
    ConfigOptions opts;
    ASSERT_STATUS_OK(opts.AddConfigEntry(kOrtSessionOptionsKvCachePreset, preset));
    KvCacheLayoutConfig cfg;
    ASSERT_STATUS_OK(ParseKvCacheLayoutConfig(opts, cfg));
    EXPECT_EQ(ClassifyKvSideCodec(cfg.global_pair.k, kDataTypeBFloat16).kind, kind);
  }
}

TEST(KvCacheFormatTest, GlobalScaleFlagRequiresExplicitBoolean) {
  std::string err;
  for (const auto& [value, expected] : {std::pair{"1", true}, std::pair{"true", true}, std::pair{"TRUE", true},
                                        std::pair{"0", false}, std::pair{"false", false}}) {
    SCOPED_TRACE(value);
    KvFormat f;
    ASSERT_TRUE(ParseKvFormat(std::string("linear;elem=nvfp4;scale=g16;st=fp8e4m3;gs=") + value, f, err)) << err;
    EXPECT_EQ(f.scale.global_scale, expected);
  }
  for (const char* value : {"2", "treu", "", "yes"}) {
    SCOPED_TRACE(value);
    KvFormat f;
    EXPECT_FALSE(ParseKvFormat(std::string("linear;elem=nvfp4;scale=g16;st=fp8e4m3;gs=") + value, f, err));
  }
}

TEST(KvCacheFormatTest, PresetAliases) {
  const char* aliases[][2] = {{"fp8k_nvfp4v", "k8v4"}};
  for (const auto& names : aliases) {
    SCOPED_TRACE(names[0]);
    KvCacheFormatPair alias, canonical;
    ASSERT_TRUE(ResolveKvPreset(names[0], alias));
    ASSERT_TRUE(ResolveKvPreset(names[1], canonical));
    EXPECT_EQ(alias, canonical);
  }
  for (const char* removed : {"bf16_bf16", "fp8keynvfp4value", "q4keyvq2value", "vq2", "k4v2",
                              "q4k_vq2v", "bf16p", "bf16packed", "fp8_row", "fp8e4m3row256",
                              "int8group64", "nvfp4group16", "fp8_token", "int8_token",
                              "int4_token", "bf16k_fp16v", "int8_token_head", "int4_token_head"}) {
    SCOPED_TRACE(removed);
    KvCacheFormatPair unused;
    EXPECT_FALSE(ResolveKvPreset(removed, unused));
  }
}

TEST(KvCacheFormatTest, RemovedEncodingsAndWindowsAreRejected) {
  std::string err;
  for (const char* spec : {"scalar_cb;cb=q4_lloyd_max_gauss16_v1", "vector;cb=vq2_d8_p512_sgn7_v1",
                           "codec;elem=bf16;bits=12;side=8",
                           "linear;elem=int8;scale=g64;st=f16;rule=absmax_div_qmax_fp16rne",
                           "linear;elem=fp8e4m3;scale=row;st=f16",
                           // Grammar v1 accepts only what a kernel implements.
                           "fp8e5m2", "linear;elem=fp8e5m2;scale=tensor;st=f32",
                           "linear;elem=int8;scale=g64;st=f16;rot=hb64", "linear;elem=int8;scale=g64;st=f16;rot=mat",
                           "linear;elem=int8;scale=token_head;rot=rh42", "native;elem=int8", "native;elem=fp8e4m3",
                           "native;elem=fp16;gs=true", "linear;elem=int8;gs=1"}) {
    SCOPED_TRACE(spec);
    KvFormat f;
    EXPECT_FALSE(ParseKvFormat(spec, f, err));
  }
  KvFormat f;
  EXPECT_FALSE(ParseKvFormat("linear;elem=int8;scale=per_token", f, err));  // renamed to per_token_head
  KvCacheFormatPair pair;
  EXPECT_FALSE(ParseKvFormatPair("k=fp16|v=fp16|window=64,1024,768,kv,int8", pair, err));
}

// A pair names each side exactly once and nonempty, so a typo fails instead of leaving a side on auto.
TEST(KvCacheFormatTest, PairNamesEachSideExactlyOnce) {
  std::string err;
  KvCacheFormatPair pair;
  for (const char* spec : {"k=fp16|k=bf16", "k=fp16|v=fp16|v=bf16", "k=fp16|", "|", "k=fp16||v=bf16", "k=|v=fp16",
                           "k=fp16", "fp16/", "/fp16"}) {
    SCOPED_TRACE(spec);
    EXPECT_FALSE(ParseKvFormatPair(spec, pair, err));
  }
  ASSERT_TRUE(ParseKvFormatPair(" v=bf16 | k=auto ", pair, err)) << err;
  EXPECT_TRUE(pair.k.IsAuto());
  EXPECT_EQ(pair.v.element, KvLogicalType::kBFloat16);
  ASSERT_TRUE(ParseKvFormatPair("fp16/bf16", pair, err)) << err;
  EXPECT_EQ(pair.k.element, KvLogicalType::kFloat16);
  EXPECT_EQ(pair.v.element, KvLogicalType::kBFloat16);
}

// Unknown or removed session.kv_cache.* keys fail instead of being silently ignored.
TEST(KvCacheFormatTest, UnknownKvCacheSessionOptionIsRejected) {
  for (const char* key : {"session.kv_cache.format_k", "session.kv_cache.granularity_v", "session.kv_cache.log",
                          "session.kv_cache.stage_bytes", "session.kv_cache.streamed_inputs",
                          "session.kv_cache.presett"}) {
    SCOPED_TRACE(key);
    ConfigOptions opts;
    ASSERT_STATUS_OK(opts.AddConfigEntry(key, "1"));
    EXPECT_TRUE(HasKvCacheLayoutConfig(opts));
    KvCacheLayoutConfig cfg;
    const Status st = ParseKvCacheLayoutConfig(opts, cfg);
    ASSERT_FALSE(st.IsOK());
    EXPECT_NE(st.ErrorMessage().find("Unknown KV cache session option"), std::string::npos) << st.ErrorMessage();
  }
  ConfigOptions strict_only;
  ASSERT_STATUS_OK(strict_only.AddConfigEntry(kOrtSessionOptionsKvCacheStrict, "0"));
  EXPECT_FALSE(HasKvCacheLayoutConfig(strict_only));

  // An unknown key fails even with an empty value; an empty known key stays unset.
  ConfigOptions empty_unknown;
  ASSERT_STATUS_OK(empty_unknown.AddConfigEntry("session.kv_cache.streamed_inputs", ""));
  ASSERT_STATUS_OK(empty_unknown.AddConfigEntry(kOrtSessionOptionsKvCachePreset, "k8v4"));
  EXPECT_TRUE(HasKvCacheLayoutConfig(empty_unknown));
  KvCacheLayoutConfig cfg;
  EXPECT_FALSE(ParseKvCacheLayoutConfig(empty_unknown, cfg).IsOK());
  ConfigOptions empty_known;
  ASSERT_STATUS_OK(empty_known.AddConfigEntry(kOrtSessionOptionsKvCachePreset, ""));
  EXPECT_FALSE(HasKvCacheLayoutConfig(empty_known));
  ConfigOptions only_empty_unknown;
  ASSERT_STATUS_OK(only_empty_unknown.AddConfigEntry("session.kv_cache.log", ""));
  EXPECT_TRUE(HasKvCacheLayoutConfig(only_empty_unknown));
}

#if !defined(DISABLE_CONTRIB_OPS)
TEST(KvCacheLayoutTransformerTest, UnsupportedFormatFailsWithNotImplemented) {
  auto model = BuildPagedAttentionTestModel(ONNX_NAMESPACE::TensorProto_DataType_BFLOAT16, 8, 2, 256);
  ConfigOptions opts;
  // int8 with group-32 scales parses but has no kernel.
  ASSERT_STATUS_OK(opts.AddConfigEntry(kOrtSessionOptionsKvCachePreset, "linear;elem=int8;scale=g32;st=f16"));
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

// The sessions of a partitioned model share session options, so an override for a cache that another session owns is
// ignored (with a warning) even in strict mode.
TEST(KvCacheLayoutTransformerTest, LayerOverrideForAnotherSessionsCacheIsIgnored) {
  auto model = BuildPagedAttentionTestModel(ONNX_NAMESPACE::TensorProto_DataType_BFLOAT16, 8, 2, 128);
  const std::string other_layer = std::string(kOrtSessionOptionsKvCacheLayerFormatPrefix) + "past_key_values.7.key";
  bool modified = false;
  ASSERT_STATUS_OK(ApplyKvLayout(model->MainGraph(),
                                 {{kOrtSessionOptionsKvCachePreset, "int8_g64"},
                                  {kOrtSessionOptionsKvCacheStrict, "1"},
                                  {other_layer.c_str(), "fp16"}},
                                 modified));
  EXPECT_TRUE(modified);
  const Node* pa = FindOp(model->MainGraph(), "PagedAttention");
  ASSERT_NE(pa, nullptr);
  EXPECT_EQ(pa->InputDefs()[3]->TypeAsProto()->tensor_type().elem_type(), ONNX_NAMESPACE::TensorProto_DataType_INT8);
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
    ASSERT_STATUS_OK(ApplyKvLayout(g, {{kOrtSessionOptionsKvCachePreset, "linear;elem=int8;scale=channel"}},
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
    const Status st = ApplyKvLayout(g, {{kOrtSessionOptionsKvCachePreset, "linear;elem=fp8_e4m3;scale=channel"}},
                                    modified);
    EXPECT_EQ(st.Code(), common::INVALID_ARGUMENT) << st.ErrorMessage();
    EXPECT_FALSE(modified);
  }

  // 5. Missing calibration leaves both cache inputs unchanged in either strict mode.
  for (bool strict : {true, false}) {
    auto model = BuildPagedAttentionTestModel(ONNX_NAMESPACE::TensorProto_DataType_BFLOAT16, 8, 2, 128);
    Graph& g = model->MainGraph();
    bool modified = false;
    const Status st = ApplyKvLayout(g, {{kOrtSessionOptionsKvCacheStrict, strict ? "1" : "0"}, {kOrtSessionOptionsKvCachePreset, "linear;elem=int8;scale=channel"}},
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
        g, {{kOrtSessionOptionsKvCacheStrict, strict ? "1" : "0"}, {kOrtSessionOptionsKvCachePreset, "k=auto|v=fp16"}},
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
    const Status st = ApplyKvLayout(g, {{kOrtSessionOptionsKvCacheStrict, "1"}, {kOrtSessionOptionsKvCachePreset, "linear;elem=int8;scale=channel"}},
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
        std::tuple{false, 1, "int8", "int8_g64"}}) {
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

// Every requirement of the kernel path the rewrite selects is checked before the node is changed: strict mode fails,
// strict=0 leaves the whole node untouched.
TEST(KvCacheLayoutTransformerTest, RejectsNodeInputsTheSelectedKernelCannotRun) {
  struct Case {
    const char* name;
    const char* preset;
    size_t input_idx;
    const char* input_name;
    int32_t input_type;
    std::vector<int64_t> dims;
  };
  const int32_t bf16 = ONNX_NAMESPACE::TensorProto_DataType_BFLOAT16;
  const int32_t i32 = ONNX_NAMESPACE::TensorProto_DataType_INT32;
  const Case cases[] = {
      {"rel_query with fp8_tensor", "fp8_tensor", 17, "rel_query", bf16, {-1, 8 * 16}},
      {"tree_parent_ids with k8v4", "k8v4", 23, "tree_parent_ids", i32, {-1}},
  };
  for (const auto& c : cases) {
    for (const bool strict : {true, false}) {
      SCOPED_TRACE(std::string(c.name) + (strict ? " strict" : " strict=0"));
      auto model = BuildPagedAttentionTestModel(bf16, 8, 2, 128);
      Graph& g = model->MainGraph();
      AttachNodeInput(g, "PagedAttention", c.input_idx, c.input_name, MakeTp(c.input_type, c.dims, {"num_tokens"}));
      const std::vector<std::pair<const char*, std::string>> entries = {
          {kOrtSessionOptionsKvCacheStrict, strict ? "1" : "0"}, {kOrtSessionOptionsKvCachePreset, c.preset}};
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
  {
    // An auto side keeps the cache's format, so it agrees with an explicit request for that format: layer 1 asks for
    // bf16 on the shared BF16 value cache, which layer 0 leaves on auto.
    auto model = build_shared_value_model();
    bool modified = false;
    ASSERT_STATUS_OK(ApplyKvLayout(model->MainGraph(), {{layer1_key.c_str(), "bf16"}}, modified));
    EXPECT_EQ(model->MainGraph().GetNodeArg("past_key_values.0.value")->TypeAsProto()->tensor_type().elem_type(),
              ONNX_NAMESPACE::TensorProto_DataType_BFLOAT16);
  }
}

// Partitioning assigns the node to the first registered EP with a matching kernel; WebGPU ahead of CUDA would take
// a node whose rewritten types still match its kernel and then ignore a format it does not implement.
TEST(KvCacheFormatCapsTest, EpRegistrationOrderDecidesAssignment) {
  auto query = [](std::vector<std::string> eps, std::string_view spec, int32_t activation_type = kDataTypeFloat16,
                  std::string_view op_type = "PagedAttention") {
    KvFormatCapsQuery q;
    q.op_type = op_type;
    q.registered_eps = std::move(eps);
    q.activation_type = activation_type;
    q.head_dim = 128;
    q.features = KvFormatBuildFeatures{true, true};
    std::string err;
    ORT_ENFORCE(ParseKvFormatPair(spec, q.pair, err), err);
    return CheckKvFormatCapabilities(q);
  };
  const std::vector<std::string> webgpu_first = {"WebGpuExecutionProvider", "CUDAExecutionProvider"};
  const std::vector<std::string> cuda_first = {"CUDAExecutionProvider", "WebGpuExecutionProvider"};
  EXPECT_TRUE(query(webgpu_first, "fp16").supported);
  EXPECT_TRUE(query(cuda_first, "int8_g64").supported);
  // WebGPU registers PagedAttention for FP16 caches only, so quantized caches or BF16 activations move the node to
  // CUDA even when WebGPU is registered first.
  for (const char* spec : {"int8_g64", "k8v4", "int8"}) {
    SCOPED_TRACE(spec);
    const auto r = query(webgpu_first, spec);
    EXPECT_TRUE(r.supported) << r.reason;
  }
  EXPECT_TRUE(query(webgpu_first, "bf16", kDataTypeBFloat16).supported);
  EXPECT_TRUE(query(webgpu_first, "k8v4", kDataTypeFloat16, "DynamicSparseAttention").supported);
  // WebGPU registers FP32 DynamicSparseAttention but needs the caches to store the activation type, so FP16 caches
  // for FP32 activations would be assigned to WebGPU and fail there.
  {
    const auto r = query(webgpu_first, "fp16", kDataTypeFloat, "DynamicSparseAttention");
    EXPECT_FALSE(r.supported);
    EXPECT_NE(r.reason.find("WebGpuExecutionProvider"), std::string::npos) << r.reason;
  }

  // End to end: a rewrite that moves the cache types off WebGPU's constraints is assigned to CUDA in either order.
  for (const auto& eps : {webgpu_first, cuda_first}) {
    SCOPED_TRACE(eps.front());
    auto model = BuildPagedAttentionTestModel(ONNX_NAMESPACE::TensorProto_DataType_FLOAT16, 8, 2, 128);
    bool modified = false;
    ASSERT_STATUS_OK(ApplyKvLayout(model->MainGraph(), {{kOrtSessionOptionsKvCachePreset, "int8_g64"}}, modified, eps));
    EXPECT_TRUE(modified);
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
  const std::string layer_key = std::string(kOrtSessionOptionsKvCacheLayerFormatPrefix) + "past_key_values.0.key";
  for (const auto& [key, value] : {std::pair<std::string, const char*>{kOrtSessionOptionsKvCachePreset, "k8v4"},
                                   {layer_key, "k8v4"}}) {
    SCOPED_TRACE(key);
    SessionOptions so;
    ASSERT_STATUS_OK(so.config_options.AddConfigEntry(key.c_str(), value));
    InferenceSession sess{so, GetEnvironment()};
    ASSERT_STATUS_OK(sess.Load(ort_path));
    const auto st = sess.Initialize();
    ASSERT_FALSE(st.IsOK());
    EXPECT_NE(st.ErrorMessage().find("ORT format"), std::string::npos) << st.ErrorMessage();
  }
  std::filesystem::remove(ort_path);
}

// strict alone requests no rewrite of an ONNX model, but a malformed value still fails session creation.
TEST(KvCacheLayoutTransformerTest, SessionValidatesStrictWithoutAFormat) {
  std::unordered_map<std::string, int> domain_to_version = {{kOnnxDomain, 19}};
  Model model("kv_layout_strict_only_test", false, ModelMetaData(), PathString(), IOnnxRuntimeOpSchemaRegistryList(),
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
  for (const std::string_view strict : {"0", "maybe"}) {
    SCOPED_TRACE(strict);
    SessionOptions so;
    ASSERT_STATUS_OK(so.config_options.AddConfigEntry(kOrtSessionOptionsKvCacheStrict, std::string(strict).c_str()));
    InferenceSession sess{so, GetEnvironment()};
    ASSERT_STATUS_OK(sess.Load(model_bytes.data(), static_cast<int>(model_bytes.size())));
    const Status st = sess.Initialize();
    if (strict == "0") {
      ASSERT_STATUS_OK(st);
    } else {
      ASSERT_FALSE(st.IsOK());
      EXPECT_NE(st.ErrorMessage().find(kOrtSessionOptionsKvCacheStrict), std::string::npos) << st.ErrorMessage();
    }
  }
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
      {"k=bf16|v=fp16", 0.02f},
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

// attention_metadata[2] == -2 (append-only) on the runtime-format path appends the new tokens and returns zeros;
// the next step then attends over the appended tokens.
TEST(PagedAttentionKvFormatCudaTest, AppendOnlyMetadataAppendsAndReturnsZeros) {
  if (DefaultCudaExecutionProvider() == nullptr) {
    GTEST_SKIP() << "CUDA EP unavailable";
  }
  constexpr int64_t kNumHeads = 4, kKvHeads = 2, kHeadDim = 256, kBlockSize = 16;
  constexpr int kSeqLen = 21;  // append-only prefill of tokens 0..19, then decode token 20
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

  SessionOptions so;
  ASSERT_STATUS_OK(so.config_options.AddConfigEntry(kOrtSessionOptionsKvCachePreset, "k=bf16|v=fp16"));
  InferenceSessionWrapper sess{so, GetEnvironment()};
  ASSERT_STATUS_OK(sess.RegisterExecutionProvider(DefaultCudaExecutionProvider()));
  ASSERT_STATUS_OK(sess.Load(model_bytes.data(), static_cast<int>(model_bytes.size())));
  ASSERT_STATUS_OK(sess.Initialize());

  constexpr int64_t kDevBlocks = 4;
  constexpr int kAppendLen = 20;
  constexpr int kDecodePos = kAppendLen;
  const std::vector<int32_t> bt = {0, 1, 2, 3};

  void* k_dev = UploadToDevice(std::vector<BFloat16>(kDevBlocks * blk_elems, BFloat16(0.0f)));
  void* v_dev = UploadToDevice(std::vector<MLFloat16>(kDevBlocks * blk_elems, MLFloat16(0.0f)));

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
    auto kc = MakeGpuOrtValue({kDevBlocks, kBlockSize, kKvHeads, kHeadDim}, DataTypeImpl::GetType<BFloat16>(), k_dev);
    auto vc = MakeGpuOrtValue({kDevBlocks, kBlockSize, kKvHeads, kHeadDim}, DataTypeImpl::GetType<MLFloat16>(), v_dev);
    ASSERT_STATUS_OK(io->BindInput("past_key_values.0.key", kc));
    ASSERT_STATUS_OK(io->BindInput("past_key_values.0.value", vc));
    ASSERT_STATUS_OK(io->BindOutput("present.0.key", kc));
    ASSERT_STATUS_OK(io->BindOutput("present.0.value", vc));
    ASSERT_STATUS_OK(io->BindInput("cumulative_seqlens_q", MakeGpuOrtValue({2}, DataTypeImpl::GetType<int32_t>(), cu_d)));
    ASSERT_STATUS_OK(io->BindInput("past_seqlens", MakeGpuOrtValue({1}, DataTypeImpl::GetType<int32_t>(), past_d)));
    ASSERT_STATUS_OK(io->BindInput("block_table", MakeGpuOrtValue({1, 4}, DataTypeImpl::GetType<int32_t>(), bt_d)));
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
  run_step(0, kAppendLen, /*append_only=*/true, append_out);
  for (float x : append_out) ASSERT_EQ(x, 0.0f);
  run_step(kDecodePos, 1, /*append_only=*/false, decode_out);
  float max_err = 0.0f;
  for (size_t i = 0; i < decode_out.size(); ++i) {
    max_err = MaxAbsErr(max_err, decode_out[i], ref[static_cast<size_t>(kDecodePos) * q_width + i]);
  }
  EXPECT_LE(max_err, 0.02f) << "max_abs_err=" << max_err;

  cudaFree(k_dev);
  cudaFree(v_dev);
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
  ASSERT_STATUS_OK(ApplyKvLayout(model->MainGraph(), {{kOrtSessionOptionsKvCachePreset, "k=bf16|v=fp16"}}, modified));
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

// A static INT8 cache has no per-row scales to update, so the CUDA kernel rejects present_key_side /
// present_value_side outputs instead of copying the calibration vectors into them.
TEST(DynamicSparseAttentionKvFormatCudaTest, StaticInt8CacheRejectsSideOutputs) {
  if (DefaultCudaExecutionProvider() == nullptr) {
    GTEST_SKIP() << "CUDA EP unavailable";
  }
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
  const auto scale_tp = MakeTp(ONNX_NAMESPACE::TensorProto_DataType_FLOAT, {256});
  auto& k_scale = g.GetOrCreateNodeArg("k_scale", &scale_tp);
  auto& v_scale = g.GetOrCreateNodeArg("v_scale", &scale_tp);
  auto& k_side_out = g.GetOrCreateNodeArg("present.0.key_side", &scale_tp);
  auto& v_side_out = g.GetOrCreateNodeArg("present.0.value_side", &scale_tp);
  auto& empty = g.GetOrCreateNodeArg("", nullptr);
  while (dsa->MutableInputDefs().size() < 20) {
    dsa->MutableInputDefs().push_back(&empty);
    dsa->MutableInputArgsCount().push_back(1);
  }
  dsa->MutableInputDefs()[18] = &k_scale;
  dsa->MutableInputDefs()[19] = &v_scale;
  while (dsa->MutableOutputDefs().size() < 6) dsa->MutableOutputDefs().push_back(&empty);
  dsa->MutableOutputDefs()[4] = &k_side_out;
  dsa->MutableOutputDefs()[5] = &v_side_out;
  std::vector<const NodeArg*> graph_inputs(g.GetInputs().begin(), g.GetInputs().end());
  graph_inputs.push_back(&k_scale);
  graph_inputs.push_back(&v_scale);
  g.SetInputs(graph_inputs);
  std::vector<const NodeArg*> graph_outputs(g.GetOutputs().begin(), g.GetOutputs().end());
  graph_outputs.push_back(&k_side_out);
  graph_outputs.push_back(&v_side_out);
  g.SetOutputs(graph_outputs);
  g.SetGraphResolveNeeded();
  ASSERT_STATUS_OK(g.Resolve());
  std::string model_bytes;
  ASSERT_TRUE(model->ToProto().SerializeToString(&model_bytes));

  SessionOptions so;
  InferenceSessionWrapper sess{so, GetEnvironment()};
  ASSERT_STATUS_OK(sess.RegisterExecutionProvider(DefaultCudaExecutionProvider()));
  ASSERT_STATUS_OK(sess.Load(model_bytes.data(), static_cast<int>(model_bytes.size())));
  const Status st = sess.Initialize();
  ASSERT_FALSE(st.IsOK());
  EXPECT_NE(st.ErrorMessage().find("present_key_side / present_value_side are produced only by the dynamic KV"),
            std::string::npos)
      << st.ErrorMessage();
}

// Without its scale output, a dynamic side plane is updated in place, so it cannot be a constant initializer that
// every run would share.
TEST(PagedAttentionKvFormatCudaTest, ConstantDynamicSidePlaneNeedsItsOutput) {
  if (DefaultCudaExecutionProvider() == nullptr) {
    GTEST_SKIP() << "CUDA EP unavailable";
  }
  for (const bool keep_output : {false, true}) {
    SCOPED_TRACE(keep_output);
    auto model = BuildPagedAttentionTestModel(ONNX_NAMESPACE::TensorProto_DataType_BFLOAT16, 4, 2, 128);
    Graph& g = model->MainGraph();
    bool modified = false;
    ASSERT_STATUS_OK(ApplyKvLayout(g, {{kOrtSessionOptionsKvCachePreset, "int8"}}, modified));
    ASSERT_TRUE(modified);
    Node* pa = nullptr;
    for (auto& n : g.Nodes()) {
      if (n.OpType() == "PagedAttention") pa = &n;
    }
    ASSERT_NE(pa, nullptr);
    const NodeArg* side = pa->InputDefs()[14];
    ASSERT_EQ(side->Name(), "past_key_values.0.key_side");

    // Replace the key side-plane graph input with a constant initializer of the same type.
    ONNX_NAMESPACE::TypeProto constant_tp = *side->TypeAsProto();
    ONNX_NAMESPACE::TensorProto constant;
    constant.set_name("constant_key_side");
    constant.set_data_type(constant_tp.tensor_type().elem_type());
    size_t count = 1;
    for (auto& dim : *constant_tp.mutable_tensor_type()->mutable_shape()->mutable_dim()) {
      if (!dim.has_dim_value()) dim.set_dim_value(4);
      constant.add_dims(dim.dim_value());
      count *= static_cast<size_t>(dim.dim_value());
    }
    constant.set_raw_data(std::string(count * KvTensorDataTypeSize(constant.data_type()), '\0'));
    g.AddInitializedTensor(constant);
    pa->MutableInputDefs()[14] = &g.GetOrCreateNodeArg("constant_key_side", &constant_tp);
    std::vector<const NodeArg*> inputs;
    for (const NodeArg* input : g.GetInputs()) {
      if (input->Name() != "past_key_values.0.key_side") inputs.push_back(input);
    }
    g.SetInputs(inputs);
    if (!keep_output) {
      pa->MutableOutputDefs()[3] = &g.GetOrCreateNodeArg("", nullptr);
      std::vector<const NodeArg*> outputs;
      for (const NodeArg* output : g.GetOutputs()) {
        if (output->Name() != "present.0.key_side") outputs.push_back(output);
      }
      g.SetOutputs(outputs);
    }
    g.SetGraphResolveNeeded();
    ASSERT_STATUS_OK(g.Resolve());
    std::string model_bytes;
    ASSERT_TRUE(model->ToProto().SerializeToString(&model_bytes));

    SessionOptions so;
    InferenceSessionWrapper sess{so, GetEnvironment()};
    ASSERT_STATUS_OK(sess.RegisterExecutionProvider(DefaultCudaExecutionProvider()));
    ASSERT_STATUS_OK(sess.Load(model_bytes.data(), static_cast<int>(model_bytes.size())));
    const Status st = sess.Initialize();
    if (keep_output) {
      ASSERT_STATUS_OK(st);
    } else {
      ASSERT_FALSE(st.IsOK());
      EXPECT_NE(st.ErrorMessage().find("k_scale is a dynamic scale side plane"), std::string::npos)
          << st.ErrorMessage();
    }
  }
}

// An explicitly empty DSA hot-cache setting is malformed, so it must not fall back to ORT_DSA_KV_HOT_CACHE_TOKENS.
TEST(DynamicSparseAttentionKvFormatCudaTest, EmptyHotCacheTokensSettingFails) {
  if (DefaultCudaExecutionProvider() == nullptr) {
    GTEST_SKIP() << "CUDA EP unavailable";
  }
  auto model = BuildDynamicSparseAttentionTestModel(/*heads=*/4, /*kv_heads=*/2, /*head_dim=*/128);
  std::string model_bytes;
  ASSERT_TRUE(model->ToProto().SerializeToString(&model_bytes));
  SessionOptions so;
  ASSERT_STATUS_OK(so.config_options.AddConfigEntry("ep.cuda.dsa_kv_hot_cache_tokens", ""));
  InferenceSessionWrapper sess{so, GetEnvironment()};
  ASSERT_STATUS_OK(sess.RegisterExecutionProvider(DefaultCudaExecutionProvider()));
  ASSERT_STATUS_OK(sess.Load(model_bytes.data(), static_cast<int>(model_bytes.size())));
  const Status st = sess.Initialize();
  ASSERT_FALSE(st.IsOK());
  EXPECT_NE(st.ErrorMessage().find("ep.cuda.dsa_kv_hot_cache_tokens must not be empty"), std::string::npos)
      << st.ErrorMessage();
}

// A row whose largest value is the smallest normal BF16 (2^-126) gets a finite FP32 scale whose reciprocal overflows.
// Its zero channels must still encode to zero rather than to the largest code.
TEST(PagedAttentionKvFormatCudaTest, TinyRowsEncodeZeroChannelsAsZero) {
  if (DefaultCudaExecutionProvider() == nullptr) {
    GTEST_SKIP() << "CUDA EP unavailable";
  }
  constexpr int64_t kNumHeads = 4, kKvHeads = 2, kHeadDim = 128, kBlockSize = 16;
  const int64_t q_width = kNumHeads * kHeadDim;
  const int64_t kv_width = kKvHeads * kHeadDim;
  auto model = BuildPagedAttentionTestModel(ONNX_NAMESPACE::TensorProto_DataType_BFLOAT16, kNumHeads, kKvHeads,
                                            kHeadDim, kBlockSize);
  std::string model_bytes;
  ASSERT_TRUE(model->ToProto().SerializeToString(&model_bytes));
  std::vector<float> row(static_cast<size_t>(kv_width), 0.0f);
  for (int64_t h = 0; h < kKvHeads; ++h) row[static_cast<size_t>(h * kHeadDim)] = 0x1p-126f;

  for (const char* preset : {"int8", "int4"}) {
    SCOPED_TRACE(preset);
    if (!CudaBuildSupportsKvFormat(preset, kHeadDim)) {
      continue;
    }
    SessionOptions so;
    ASSERT_STATUS_OK(so.config_options.AddConfigEntry(kOrtSessionOptionsKvCachePreset, preset));
    InferenceSessionWrapper sess{so, GetEnvironment()};
    ASSERT_STATUS_OK(sess.RegisterExecutionProvider(DefaultCudaExecutionProvider()));
    ASSERT_STATUS_OK(sess.Load(model_bytes.data(), static_cast<int>(model_bytes.size())));
    ASSERT_STATUS_OK(sess.Initialize());

    KvCacheFormatPair pair;
    std::string err;
    ASSERT_TRUE(ParseKvFormatPair(preset, pair, err)) << err;
    const auto layout = pair.k.Layout(kHeadDim, kDataTypeBFloat16);
    const bool int4 = std::string_view(preset) == "int4";
    auto cache_type = int4 ? DataTypeImpl::GetType<uint8_t>() : DataTypeImpl::GetType<int8_t>();
    const size_t slots = static_cast<size_t>(kBlockSize * kKvHeads);
    const size_t cache_bytes = slots * static_cast<size_t>(layout.data_extent);
    void* kc_d = UploadToDevice(std::vector<uint8_t>(cache_bytes, 0xAB));
    void* vc_d = UploadToDevice(std::vector<uint8_t>(cache_bytes, 0xAB));
    void* ks_d = UploadToDevice(std::vector<float>(slots * static_cast<size_t>(layout.side_extent), 0.0f));
    void* vs_d = UploadToDevice(std::vector<float>(slots * static_cast<size_t>(layout.side_extent), 0.0f));
    void* q_d = UploadToDevice(std::vector<BFloat16>(static_cast<size_t>(q_width), BFloat16(0.0f)));
    void* k_d = UploadToDevice(ToBf16(row, 0, row.size()));
    void* v_d = UploadToDevice(ToBf16(row, 0, row.size()));
    void* cu_d = UploadToDevice(std::vector<int32_t>{0, 1});
    void* past_d = UploadToDevice(std::vector<int32_t>{0});
    void* bt_d = UploadToDevice(std::vector<int32_t>{0});
    void* out_d = UploadToDevice(std::vector<BFloat16>(static_cast<size_t>(q_width), BFloat16(0.0f)));
    auto bf16 = DataTypeImpl::GetType<BFloat16>();
    auto i32 = DataTypeImpl::GetType<int32_t>();
    auto f32 = DataTypeImpl::GetType<float>();
    std::unique_ptr<IOBinding> io;
    ASSERT_STATUS_OK(sess.NewIOBinding(&io));
    ASSERT_STATUS_OK(io->BindInput("q", MakeGpuOrtValue({1, q_width}, bf16, q_d)));
    ASSERT_STATUS_OK(io->BindInput("k", MakeGpuOrtValue({1, kv_width}, bf16, k_d)));
    ASSERT_STATUS_OK(io->BindInput("v", MakeGpuOrtValue({1, kv_width}, bf16, v_d)));
    auto kc = MakeGpuOrtValue({1, kBlockSize, kKvHeads, layout.data_extent}, cache_type, kc_d);
    auto vc = MakeGpuOrtValue({1, kBlockSize, kKvHeads, layout.data_extent}, cache_type, vc_d);
    auto ks = MakeGpuOrtValue({1, kBlockSize, kKvHeads, layout.side_extent}, f32, ks_d);
    auto vs = MakeGpuOrtValue({1, kBlockSize, kKvHeads, layout.side_extent}, f32, vs_d);
    ASSERT_STATUS_OK(io->BindInput("past_key_values.0.key", kc));
    ASSERT_STATUS_OK(io->BindInput("past_key_values.0.value", vc));
    ASSERT_STATUS_OK(io->BindInput("past_key_values.0.key_side", ks));
    ASSERT_STATUS_OK(io->BindInput("past_key_values.0.value_side", vs));
    ASSERT_STATUS_OK(io->BindOutput("present.0.key", kc));
    ASSERT_STATUS_OK(io->BindOutput("present.0.value", vc));
    ASSERT_STATUS_OK(io->BindOutput("present.0.key_side", ks));
    ASSERT_STATUS_OK(io->BindOutput("present.0.value_side", vs));
    ASSERT_STATUS_OK(io->BindInput("cumulative_seqlens_q", MakeGpuOrtValue({2}, i32, cu_d)));
    ASSERT_STATUS_OK(io->BindInput("past_seqlens", MakeGpuOrtValue({1}, i32, past_d)));
    ASSERT_STATUS_OK(io->BindInput("block_table", MakeGpuOrtValue({1, 1}, i32, bt_d)));
    ASSERT_STATUS_OK(io->BindOutput("out", MakeGpuOrtValue({1, q_width}, bf16, out_d)));
    ASSERT_STATUS_OK(sess.Run(*io));
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    // Token 0 of both heads: channel 0 takes the largest code, every other channel encodes zero. INT4 packs two
    // channels per byte with a bias of 8.
    const uint8_t first = int4 ? 0x8F : 0x7F;
    const uint8_t zero = int4 ? 0x88 : 0x00;
    for (void* cache : {kc_d, vc_d}) {
      const auto bytes = DownloadFromDevice<uint8_t>(cache, static_cast<size_t>(kKvHeads * layout.data_extent));
      for (int64_t h = 0; h < kKvHeads; ++h) {
        for (int64_t b = 0; b < layout.data_extent; ++b) {
          ASSERT_EQ(bytes[static_cast<size_t>(h * layout.data_extent + b)], b == 0 ? first : zero)
              << "head " << h << " byte " << b;
        }
      }
    }
    for (void* p : {kc_d, vc_d, ks_d, vs_d, q_d, k_d, v_d, cu_d, past_d, bt_d, out_d}) cudaFree(p);
  }
}

#if defined(USE_INT4_KV_CACHE)
// An explicit static INT4 format names the logical type of its packed uint8 caches, so a node may omit
// k_cache_dtype / v_cache_dtype and still run exactly as with them.
TEST(PagedAttentionKvFormatCudaTest, StaticInt4FormatImpliesCacheDtype) {
  if (DefaultCudaExecutionProvider() == nullptr) {
    GTEST_SKIP() << "CUDA EP unavailable";
  }
  constexpr int64_t kNumHeads = 4, kKvHeads = 2, kHeadDim = 128, kBlockSize = 16, kNumBlocks = 2;
  constexpr int kSeqLen = 20;  // prefill 19 tokens, then decode 1
  const int64_t q_width = kNumHeads * kHeadDim;
  const int64_t kv_width = kKvHeads * kHeadDim;
  auto build = [&](bool with_dtype, std::string& model_bytes) {
    auto model = BuildPagedAttentionTestModel(ONNX_NAMESPACE::TensorProto_DataType_BFLOAT16, kNumHeads, kKvHeads,
                                              kHeadDim, kBlockSize);
    Graph& g = model->MainGraph();
    const auto scale_tp = MakeTp(ONNX_NAMESPACE::TensorProto_DataType_FLOAT, {kKvHeads, 1, kHeadDim});
    AttachNodeInput(g, "PagedAttention", 14, "k_scale", scale_tp);
    AttachNodeInput(g, "PagedAttention", 15, "v_scale", scale_tp);
    Node* node = nullptr;
    for (auto& n : g.Nodes()) {
      if (n.OpType() == "PagedAttention") node = &n;
    }
    ASSERT_NE(node, nullptr);
    for (NodeArg* arg : {node->MutableInputDefs()[3], node->MutableInputDefs()[4], node->MutableOutputDefs()[1],
                         node->MutableOutputDefs()[2]}) {
      ONNX_NAMESPACE::TypeProto tp = *arg->TypeAsProto();
      tp.mutable_tensor_type()->set_elem_type(ONNX_NAMESPACE::TensorProto_DataType_UINT8);
      tp.mutable_tensor_type()->mutable_shape()->mutable_dim(3)->set_dim_value(kHeadDim / 2);
      arg->SetShape(tp.tensor_type().shape());
      ASSERT_STATUS_OK(arg->UpdateTypeAndShape(tp, false, true, logging::LoggingManager::DefaultLogger()));
    }
    for (const char* side : {"k", "v"}) {
      node->AddAttribute(std::string(side) + "_cache_format", std::string("linear;elem=int4;scale=channel;st=f32"));
      node->AddAttribute(std::string(side) + "_quant_type", std::string("PER_CHANNEL"));
      if (with_dtype) node->AddAttribute(std::string(side) + "_cache_dtype", std::string("int4"));
    }
    g.SetGraphResolveNeeded();
    ASSERT_STATUS_OK(g.Resolve());
    ASSERT_TRUE(model->ToProto().SerializeToString(&model_bytes));
  };

  std::mt19937 rng(7);
  std::normal_distribution<float> dist(0.0f, 0.5f);
  std::vector<float> q_f32(kSeqLen * q_width), k_f32(kSeqLen * kv_width), v_f32(kSeqLen * kv_width);
  for (auto* vec : {&q_f32, &k_f32, &v_f32}) {
    for (auto& x : *vec) x = BFloat16(dist(rng)).ToFloat();
  }
  const auto ref = CpuCausalSdpaRef(q_f32, k_f32, v_f32, kSeqLen, static_cast<int>(kNumHeads),
                                    static_cast<int>(kKvHeads), static_cast<int>(kHeadDim));
  const std::vector<float> scales(static_cast<size_t>(kv_width), 0.25f);

  // Runs prefill then decode and returns the decode output and the final caches.
  auto run = [&](bool with_dtype, std::vector<float>& decode_out, std::vector<uint8_t>& caches) {
    std::string model_bytes;
    build(with_dtype, model_bytes);
    ASSERT_FALSE(model_bytes.empty());
    SessionOptions so;
    InferenceSessionWrapper sess{so, GetEnvironment()};
    ASSERT_STATUS_OK(sess.RegisterExecutionProvider(DefaultCudaExecutionProvider()));
    ASSERT_STATUS_OK(sess.Load(model_bytes.data(), static_cast<int>(model_bytes.size())));
    ASSERT_STATUS_OK(sess.Initialize());
    const size_t cache_bytes = static_cast<size_t>(kNumBlocks * kBlockSize * kv_width / 2);
    void* k_dev = UploadToDevice(std::vector<uint8_t>(cache_bytes, 0));
    void* v_dev = UploadToDevice(std::vector<uint8_t>(cache_bytes, 0));
    void* ks_d = UploadToDevice(scales);
    void* vs_d = UploadToDevice(scales);
    auto bf16 = DataTypeImpl::GetType<BFloat16>();
    auto i32 = DataTypeImpl::GetType<int32_t>();
    auto f32 = DataTypeImpl::GetType<float>();
    for (const auto& [start, count] : {std::pair<int, int>{0, kSeqLen - 1}, {kSeqLen - 1, 1}}) {
      void* q_d = UploadToDevice(ToBf16(q_f32, start * q_width, count * q_width));
      void* k_d = UploadToDevice(ToBf16(k_f32, start * kv_width, count * kv_width));
      void* v_d = UploadToDevice(ToBf16(v_f32, start * kv_width, count * kv_width));
      void* cu_d = UploadToDevice(std::vector<int32_t>{0, count});
      void* past_d = UploadToDevice(std::vector<int32_t>{start});
      void* bt_d = UploadToDevice(std::vector<int32_t>{0, 1});
      void* out_d = UploadToDevice(std::vector<BFloat16>(count * q_width, BFloat16(0.0f)));
      std::unique_ptr<IOBinding> io;
      ASSERT_STATUS_OK(sess.NewIOBinding(&io));
      ASSERT_STATUS_OK(io->BindInput("q", MakeGpuOrtValue({count, q_width}, bf16, q_d)));
      ASSERT_STATUS_OK(io->BindInput("k", MakeGpuOrtValue({count, kv_width}, bf16, k_d)));
      ASSERT_STATUS_OK(io->BindInput("v", MakeGpuOrtValue({count, kv_width}, bf16, v_d)));
      auto kc = MakeGpuOrtValue({kNumBlocks, kBlockSize, kKvHeads, kHeadDim / 2}, DataTypeImpl::GetType<uint8_t>(),
                                k_dev);
      auto vc = MakeGpuOrtValue({kNumBlocks, kBlockSize, kKvHeads, kHeadDim / 2}, DataTypeImpl::GetType<uint8_t>(),
                                v_dev);
      ASSERT_STATUS_OK(io->BindInput("past_key_values.0.key", kc));
      ASSERT_STATUS_OK(io->BindInput("past_key_values.0.value", vc));
      ASSERT_STATUS_OK(io->BindOutput("present.0.key", kc));
      ASSERT_STATUS_OK(io->BindOutput("present.0.value", vc));
      ASSERT_STATUS_OK(io->BindInput("k_scale", MakeGpuOrtValue({kKvHeads, 1, kHeadDim}, f32, ks_d)));
      ASSERT_STATUS_OK(io->BindInput("v_scale", MakeGpuOrtValue({kKvHeads, 1, kHeadDim}, f32, vs_d)));
      ASSERT_STATUS_OK(io->BindInput("cumulative_seqlens_q", MakeGpuOrtValue({2}, i32, cu_d)));
      ASSERT_STATUS_OK(io->BindInput("past_seqlens", MakeGpuOrtValue({1}, i32, past_d)));
      ASSERT_STATUS_OK(io->BindInput("block_table", MakeGpuOrtValue({1, kNumBlocks}, i32, bt_d)));
      ASSERT_STATUS_OK(io->BindOutput("out", MakeGpuOrtValue({count, q_width}, bf16, out_d)));
      ASSERT_STATUS_OK(sess.Run(*io));
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      const auto out_bf = DownloadFromDevice<BFloat16>(out_d, static_cast<size_t>(count * q_width));
      decode_out.resize(out_bf.size());
      for (size_t i = 0; i < out_bf.size(); ++i) decode_out[i] = out_bf[i].ToFloat();
      for (void* p : {q_d, k_d, v_d, cu_d, past_d, bt_d, out_d}) cudaFree(p);
    }
    caches = DownloadFromDevice<uint8_t>(k_dev, cache_bytes);
    const auto v_cache = DownloadFromDevice<uint8_t>(v_dev, cache_bytes);
    caches.insert(caches.end(), v_cache.begin(), v_cache.end());
    for (void* p : {k_dev, v_dev, ks_d, vs_d}) cudaFree(p);
  };

  std::vector<float> explicit_out, inferred_out;
  std::vector<uint8_t> explicit_caches, inferred_caches;
  ASSERT_NO_FATAL_FAILURE(run(/*with_dtype=*/true, explicit_out, explicit_caches));
  ASSERT_NO_FATAL_FAILURE(run(/*with_dtype=*/false, inferred_out, inferred_caches));
  EXPECT_EQ(inferred_caches, explicit_caches);
  ASSERT_EQ(inferred_out, explicit_out);
  float max_err = 0.0f;
  for (size_t i = 0; i < inferred_out.size(); ++i) {
    max_err = MaxAbsErr(max_err, inferred_out[i], ref[static_cast<size_t>(kSeqLen - 1) * q_width + i]);
  }
  EXPECT_LE(max_err, 0.25f) << "max_abs_err=" << max_err;
}
#endif  // defined(USE_INT4_KV_CACHE)

#if defined(USE_INT4_KV_CACHE)
namespace {

// Final state of a dynamic-KV DynamicSparseAttention run (B=1, H=2, Hkv=1, D=256, capacity 16).
struct DsaDynamicKvRun {
  std::vector<BFloat16> output;  // concatenated attention outputs in step order
  std::vector<uint8_t> key_side_after;
  std::vector<uint8_t> value_side_after;
  std::vector<uint8_t> past_key_after;
  bool past_inputs_unchanged = true;  // with separate present outputs: no step wrote its past inputs
};

// One call: `seq` new tokens appended after `past` cached tokens.
struct DsaDynamicKvStep {
  int past = 0;
  int seq = 0;
  std::vector<float> q, k, v;
};

// Runs the steps in order in one session, starting from zero payloads and recognizable side planes. Present outputs
// are aliased with the past inputs, or with `separate_present` bound to a second set of caches and side planes that
// the next step reads as its past. With `head_sink`, every head's sink logit is `sink_value`. Only k8v4 and nvfp4_g16
// are supported.
Status RunDsaDynamicKv(const std::string& preset, bool present_outputs, bool head_sink,
                       const std::vector<DsaDynamicKvStep>& steps, DsaDynamicKvRun& run,
                       int64_t capacity = 16, int64_t max_selected = 4, bool separate_present = false,
                       float sink_value = -1e30f) {
  constexpr int64_t kHeads = 2, kKvHeads = 1, kHeadDim = 256;
  const int64_t kCapacity = capacity, kMaxSelected = max_selected;
  const bool k8v4 = preset == "k8v4";
  ORT_RETURN_IF_NOT(k8v4 || preset == "nvfp4_g16", "unsupported preset ", preset);
  ORT_RETURN_IF(separate_present && !present_outputs, "separate present outputs need present outputs");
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
  const std::array<size_t, 4> plane_bytes = {slots * key_width, slots * kHeadDim / 2, key_side_bytes,
                                             value_side_bytes};
  // Key, value, key side, value side. Recognizable past scales (1.0): the caller's planes must keep them unless they
  // are aliased with present outputs.
  auto make_planes = [&]() {
    return std::array<void*, 4>{UploadToDevice(std::vector<uint8_t>(plane_bytes[0], 0)),
                                UploadToDevice(std::vector<uint8_t>(plane_bytes[1], 0)),
                                k8v4 ? UploadToDevice(std::vector<MLFloat16>(slots, MLFloat16(1.0f)))
                                     : UploadToDevice(std::vector<uint8_t>(key_side_bytes, 0x38)),
                                UploadToDevice(std::vector<uint8_t>(value_side_bytes, 0x38))};
  };
  std::array<void*, 4> past_planes = make_planes();
  std::array<void*, 4> present_planes = separate_present ? make_planes() : past_planes;
  void* sink_d = UploadToDevice(std::vector<BFloat16>(kHeads, BFloat16(sink_value)));
  auto bf16 = DataTypeImpl::GetType<BFloat16>();
  auto i32 = DataTypeImpl::GetType<int32_t>();
  auto u8 = DataTypeImpl::GetType<uint8_t>();
#if !defined(DISABLE_FLOAT8_TYPES)
  auto key_type = k8v4 ? DataTypeImpl::GetType<Float8E4M3FN>() : u8;
#else
  ORT_RETURN_IF(k8v4, "k8v4 needs FLOAT8 types");
  auto key_type = u8;
#endif
  auto plane_values = [&](const std::array<void*, 4>& planes) {
    return std::array<OrtValue, 4>{
        MakeGpuOrtValue({1, kKvHeads, kCapacity, key_width}, key_type, planes[0]),
        MakeGpuOrtValue({1, kKvHeads, kCapacity, kHeadDim / 2}, u8, planes[1]),
        MakeGpuOrtValue({1, kKvHeads, kCapacity, key_side_width}, k8v4 ? DataTypeImpl::GetType<MLFloat16>() : u8,
                        planes[2]),
        MakeGpuOrtValue({1, kKvHeads, kCapacity, kHeadDim / 16}, u8, planes[3])};
  };
  auto download_planes = [&](const std::array<void*, 4>& planes) {
    std::array<std::vector<uint8_t>, 4> bytes;
    for (size_t i = 0; i < planes.size(); ++i) bytes[i] = DownloadFromDevice<uint8_t>(planes[i], plane_bytes[i]);
    return bytes;
  };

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
      const auto past_values = plane_values(past_planes);
      const auto present_values = plane_values(present_planes);
      std::unique_ptr<IOBinding> io;
      ORT_RETURN_IF_ERROR(sess.NewIOBinding(&io));
      ORT_RETURN_IF_ERROR(io->BindInput("q", MakeGpuOrtValue({1, seq, kHeads * kHeadDim}, bf16, q_d)));
      ORT_RETURN_IF_ERROR(io->BindInput("k", MakeGpuOrtValue({1, seq, kKvHeads * kHeadDim}, bf16, k_d)));
      ORT_RETURN_IF_ERROR(io->BindInput("v", MakeGpuOrtValue({1, seq, kKvHeads * kHeadDim}, bf16, v_d)));
      ORT_RETURN_IF_ERROR(io->BindInput("past_key_values.0.key", past_values[0]));
      ORT_RETURN_IF_ERROR(io->BindInput("past_key_values.0.value", past_values[1]));
      ORT_RETURN_IF_ERROR(io->BindInput("past_key_values.0.key_side", past_values[2]));
      ORT_RETURN_IF_ERROR(io->BindInput("past_key_values.0.value_side", past_values[3]));
      ORT_RETURN_IF_ERROR(io->BindInput("selected_indices", MakeGpuOrtValue({seq, kMaxSelected}, i32, sel_d)));
      ORT_RETURN_IF_ERROR(io->BindInput("selected_counts", MakeGpuOrtValue({seq}, i32, cnt_d)));
      ORT_RETURN_IF_ERROR(io->BindInput("seqlens_k", MakeGpuOrtValue({1}, i32, seqlens_d)));
      ORT_RETURN_IF_ERROR(io->BindInput("total_sequence_length", MakeCpuOrtValue({1}, i32, total.data())));
      if (head_sink) ORT_RETURN_IF_ERROR(io->BindInput("head_sink", MakeGpuOrtValue({kHeads}, bf16, sink_d)));
      if (present_outputs) {
        ORT_RETURN_IF_ERROR(io->BindOutput("present.0.key", present_values[0]));
        ORT_RETURN_IF_ERROR(io->BindOutput("present.0.value", present_values[1]));
        ORT_RETURN_IF_ERROR(io->BindOutput("present.0.key_side", present_values[2]));
        ORT_RETURN_IF_ERROR(io->BindOutput("present.0.value_side", present_values[3]));
      }
      ORT_RETURN_IF_ERROR(io->BindOutput("out", MakeGpuOrtValue({1, seq, kHeads * kHeadDim}, bf16, out_d)));
      const auto past_before = separate_present ? download_planes(past_planes) : std::array<std::vector<uint8_t>, 4>{};
      ORT_RETURN_IF_ERROR(sess.Run(*io));
      ORT_RETURN_IF_NOT(cudaDeviceSynchronize() == cudaSuccess, "cudaDeviceSynchronize failed");
      const auto chunk = DownloadFromDevice<BFloat16>(out_d, static_cast<size_t>(seq) * kHeads * kHeadDim);
      run.output.insert(run.output.end(), chunk.begin(), chunk.end());
      if (separate_present) {
        run.past_inputs_unchanged = run.past_inputs_unchanged && download_planes(past_planes) == past_before;
        std::swap(past_planes, present_planes);
      }
      return Status::OK();
    }();
    for (void* p : {q_d, k_d, v_d, sel_d, cnt_d, seqlens_d, out_d}) cudaFree(p);
    if (!status.IsOK()) break;
  }
  if (status.IsOK()) {
    // The latest present planes (after the swap, `past_planes` with separate outputs).
    const auto latest = download_planes(past_planes);
    run.past_key_after = latest[0];
    run.key_side_after = latest[2];
    run.value_side_after = latest[3];
  }
  for (void* p : past_planes) cudaFree(p);
  if (separate_present) {
    for (void* p : present_planes) cudaFree(p);
  }
  cudaFree(sink_d);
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

// Present caches and side planes bound to buffers separate from the past inputs: each call copies the past payload
// and scales forward, appends the new tokens there, and leaves the past inputs untouched. A decode that reads the
// returned buffers must match the same steps run in place.
TEST(DynamicSparseAttentionKvFormatCudaTest, SeparatePresentBuffersCarryPastForward) {
  if (DefaultCudaExecutionProvider() == nullptr) {
    GTEST_SKIP() << "CUDA EP unavailable";
  }
  constexpr int kPrefillTokens = 12;
  const std::vector<DsaDynamicKvStep> steps = {RandomDsaStep(/*past=*/0, kPrefillTokens, 0.5f, 61),
                                               RandomDsaStep(kPrefillTokens, /*seq=*/1, 0.5f, 71)};
  std::vector<std::string> presets = {"nvfp4_g16"};
#if !defined(DISABLE_FLOAT8_TYPES) && defined(USE_FP8_KV_CACHE)
  presets.push_back("k8v4");
#endif
  for (const auto& preset : presets) {
    SCOPED_TRACE(preset);
    DsaDynamicKvRun aliased_run, separate_run;
    ASSERT_STATUS_OK(RunDsaDynamicKv(preset, /*present_outputs=*/true, /*head_sink=*/false, steps, aliased_run));
    ASSERT_STATUS_OK(RunDsaDynamicKv(preset, /*present_outputs=*/true, /*head_sink=*/false, steps, separate_run,
                                     /*capacity=*/16, /*max_selected=*/4, /*separate_present=*/true));
    EXPECT_TRUE(separate_run.past_inputs_unchanged);
    EXPECT_EQ(separate_run.past_key_after, aliased_run.past_key_after);
    EXPECT_EQ(separate_run.key_side_after, aliased_run.key_side_after);
    EXPECT_EQ(separate_run.value_side_after, aliased_run.value_side_after);
    ASSERT_EQ(separate_run.output.size(), size_t{(kPrefillTokens + 1) * 2 * 256});
    ASSERT_EQ(separate_run.output.size(), aliased_run.output.size());
    for (size_t i = 0; i < separate_run.output.size(); ++i) {
      ASSERT_EQ(separate_run.output[i].val, aliased_run.output[i].val) << i;
    }
  }
}

// The attention sink takes part in the softmax for the dynamic KV formats: a sink logit far above the scores absorbs
// nearly all of the probability mass, so the output is close to zero. (The tensor-core kernel has no sink, so a node
// with one runs on the reference kernel.)
TEST(DynamicSparseAttentionKvFormatCudaTest, HeadSinkTakesPartInTheSoftmax) {
  if (DefaultCudaExecutionProvider() == nullptr) {
    GTEST_SKIP() << "CUDA EP unavailable";
  }
  const std::vector<DsaDynamicKvStep> steps = {RandomDsaStep(/*past=*/0, /*seq=*/4, 0.5f, 81)};
  std::vector<std::string> presets = {"nvfp4_g16"};
#if !defined(DISABLE_FLOAT8_TYPES) && defined(USE_FP8_KV_CACHE)
  presets.push_back("k8v4");
#endif
  auto max_abs = [](const std::vector<BFloat16>& values) {
    float m = 0.0f;
    for (const auto& x : values) m = std::max(m, std::abs(x.ToFloat()));
    return m;
  };
  for (const auto& preset : presets) {
    SCOPED_TRACE(preset);
    DsaDynamicKvRun no_sink, large_sink;
    ASSERT_STATUS_OK(RunDsaDynamicKv(preset, /*present_outputs=*/true, /*head_sink=*/false, steps, no_sink));
    ASSERT_STATUS_OK(RunDsaDynamicKv(preset, /*present_outputs=*/true, /*head_sink=*/true, steps, large_sink,
                                     /*capacity=*/16, /*max_selected=*/4, /*separate_present=*/false,
                                     /*sink_value=*/30.0f));
    EXPECT_GT(max_abs(no_sink.output), 0.01f);
    EXPECT_LT(max_abs(large_sink.output), 1e-4f);
  }
}
#endif  // defined(USE_INT4_KV_CACHE)

#endif  // defined(USE_CUDA)

#endif  // !defined(DISABLE_CONTRIB_OPS)

}  // namespace test
}  // namespace onnxruntime
