// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <algorithm>
#include <iterator>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "core/framework/kv_cache_format.h"
#include "core/graph/model.h"
#include "core/optimizer/kv_cache_format_caps.h"
#include "core/optimizer/kv_cache_layout_transformer.h"
#include "test/unittest_util/kv_cache_test_models.h"
#include "test/util/include/asserts.h"
#include "gtest/gtest.h"

namespace onnxruntime {
namespace test {

namespace {

using namespace kv_cache;

#if !defined(DISABLE_CONTRIB_OPS)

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
  auto q_tp = MakeKvTestType(bf16, {-1, kHeads * kHeadDim}, {"num_tokens", ""});
  auto kv_tp = MakeKvTestType(bf16, {-1, kKvHeads * kHeadDim}, {"num_tokens", ""});
  auto cache_tp = MakeKvTestType(bf16, {-1, kBlockSize, kKvHeads, kHeadDim}, {"num_blocks", "", "", ""});
  auto cu_tp = MakeKvTestType(i32, {-1}, {"batch_plus_1"});
  auto past_tp = MakeKvTestType(i32, {-1}, {"batch"});
  auto bt_tp = MakeKvTestType(i32, {-1, -1}, {"batch", "max_blocks"});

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

// The formats to write: a global pair (empty for none), pairs for individual layers keyed by the name of their
// key-cache input, and whether a format that cannot be applied fails.
struct KvLayoutRequest {
  std::string kv_format;
  std::map<std::string, std::string> layer_formats = {};
  bool strict = true;
};

Status ApplyKvLayout(Graph& g, const KvLayoutRequest& request, bool& modified,
                     std::vector<std::string> eps = {"CUDAExecutionProvider"}) {
  KvCacheLayoutConfig cfg;
  ORT_RETURN_IF_ERROR(ParseKvCacheLayoutConfig(request.kv_format, request.layer_formats, request.strict, cfg));
  KvCacheLayoutTransformer xf(std::move(cfg), std::move(eps));
  modified = false;
  return xf.Apply(g, modified, logging::LoggingManager::DefaultLogger());
}

// Makes the last dimension of `name` symbolic, as in a model exported with dynamic hidden sizes.
void MakeLastDimSymbolic(Graph& g, const std::string& name) {
  NodeArg* arg = g.GetNodeArg(name);
  ORT_ENFORCE(arg != nullptr && arg->Shape() != nullptr, name);
  ONNX_NAMESPACE::TensorShapeProto shape = *arg->Shape();
  shape.mutable_dim(shape.dim_size() - 1)->set_dim_param(name + "_width");
  arg->SetShape(shape);
}

// Adds an If node (both branches) or a Loop node (its body) running a PagedAttention layer on the outer-scope caches
// "<cache>.key" / "<cache>.value" of a BuildMultiLayerPagedAttentionModel(.., shared_block_table=true) model; the
// caches become graph inputs if they are not ones already.
void AddSubgraphAttention(Graph& g, const std::string& control_op, const std::string& cache) {
  const auto q_tp = MakeKvTestType(ONNX_NAMESPACE::TensorProto_DataType_BFLOAT16, {-1, 8 * 128}, {"num_tokens", ""});
  const auto cache_tp = MakeKvTestType(ONNX_NAMESPACE::TensorProto_DataType_BFLOAT16, {-1, 16, 2, 128},
                                       {"num_blocks", "", "", ""});
  const auto cond_tp = MakeKvTestType(ONNX_NAMESPACE::TensorProto_DataType_BOOL, {});
  const bool loop = control_op == "Loop";
  auto body = [&](const std::string& prefix) {
    ONNX_NAMESPACE::GraphProto graph;
    graph.set_name(prefix);
    if (loop) {
      auto* iter = graph.add_input();
      iter->set_name(prefix + "_iter");
      *iter->mutable_type() = MakeKvTestType(ONNX_NAMESPACE::TensorProto_DataType_INT64, {});
      auto* cond_in = graph.add_input();
      cond_in->set_name(prefix + "_cond_in");
      *cond_in->mutable_type() = cond_tp;
      auto* identity = graph.add_node();
      identity->set_op_type("Identity");
      identity->add_input(prefix + "_cond_in");
      identity->add_output(prefix + "_cond_out");
      auto* cond_out = graph.add_output();
      cond_out->set_name(prefix + "_cond_out");
      *cond_out->mutable_type() = cond_tp;
    }
    auto* attention = graph.add_node();
    attention->set_name(prefix + "_attn");
    attention->set_op_type("PagedAttention");
    attention->set_domain(kMSDomain);
    for (const std::string& in : {std::string("q"), std::string("k"), std::string("v"), cache + ".key",
                                  cache + ".value", std::string("cumulative_seqlens_q"), std::string("past_seqlens"),
                                  std::string("block_table")}) {
      attention->add_input(in);
    }
    for (const char* out : {"_out", "_present_key", "_present_value"}) attention->add_output(prefix + out);
    auto add_int_attr = [attention](const char* attr_name, int64_t value) {
      auto* attr = attention->add_attribute();
      attr->set_name(attr_name);
      attr->set_type(ONNX_NAMESPACE::AttributeProto_AttributeType_INT);
      attr->set_i(value);
    };
    add_int_attr("num_heads", 8);
    add_int_attr("kv_num_heads", 2);
    auto* out = graph.add_output();
    out->set_name(prefix + "_out");
    *out->mutable_type() = q_tp;
    return graph;
  };

  std::vector<const NodeArg*> inputs(g.GetInputs().begin(), g.GetInputs().end());
  for (const std::string& name : {cache + ".key", cache + ".value"}) {
    if (g.GetNodeArg(name) == nullptr) inputs.push_back(&g.GetOrCreateNodeArg(name, &cache_tp));
  }
  NodeArg& cond = g.GetOrCreateNodeArg("cond", &cond_tp);
  inputs.push_back(&cond);
  g.SetInputs(inputs);
  NodeArg& result = g.GetOrCreateNodeArg(control_op + "_result", nullptr);
  if (loop) {
    NodeArg& empty = g.GetOrCreateNodeArg("", nullptr);
    Node& node = g.AddNode("loop", "Loop", "", {&empty, &cond}, {&result});
    node.AddAttribute("body", body("body"));
  } else {
    Node& node = g.AddNode("if", "If", "", {&cond}, {&result});
    node.AddAttribute("then_branch", body("then"));
    node.AddAttribute("else_branch", body("else"));
  }
  std::vector<const NodeArg*> outputs(g.GetOutputs().begin(), g.GetOutputs().end());
  outputs.push_back(&result);
  g.SetOutputs(outputs);
  g.SetGraphResolveNeeded();
  const Status status = g.Resolve();
  ORT_ENFORCE(status.IsOK(), status.ErrorMessage());
}

// The key-cache element types of the PagedAttention nodes in the subgraphs of `g`'s If or Loop node.
std::vector<int32_t> SubgraphKeyCacheTypes(const Graph& g) {
  std::vector<int32_t> types;
  for (const auto& node : g.Nodes()) {
    for (const auto& subgraph : node.GetSubgraphs()) {
      for (const auto& sub_node : subgraph->Nodes()) {
        if (sub_node.OpType() != "PagedAttention") continue;
        types.push_back(sub_node.InputDefs()[3]->TypeAsProto()->tensor_type().elem_type());
        const auto fmt = sub_node.GetAttributes().find("k_cache_format");
        EXPECT_TRUE(fmt == sub_node.GetAttributes().end() || fmt->second.s().empty()) << sub_node.Name();
      }
    }
  }
  return types;
}
#endif  // !defined(DISABLE_CONTRIB_OPS)

}  // namespace

TEST(KvCacheFormatCapsTest, FiveInitialPresetsSupported) {
  for (const char* preset : {"k=bf16|v=fp16", "int8_g64", "fp8_token_head", "nvfp4_g16", "k8v4"}) {
    SCOPED_TRACE(preset);
    KvFormatCapsQuery q;
    q.op_type = "PagedAttention";
    q.target_eps = {"CUDAExecutionProvider"};
    q.activation_type = kDataTypeBFloat16;
    q.head_dim = 256;
    std::string err;
    ASSERT_TRUE(ParseKvFormatPair(preset, q.pair, err)) << err;
    const auto res = CheckKvFormatCapabilities(q);
    EXPECT_TRUE(res.supported) << res.reason;
  }
}

#if !defined(DISABLE_CONTRIB_OPS)
TEST(KvCacheLayoutTransformerTest, RewritesK8V4AsymmetricAndIsIdempotent) {
  auto model = BuildPagedAttentionTestModel(ONNX_NAMESPACE::TensorProto_DataType_BFLOAT16, 8, 2, 256);
  KvCacheLayoutConfig cfg;
  ASSERT_STATUS_OK(ParseKvCacheLayoutConfig("k8v4", {}, /*strict=*/true, cfg));
  EXPECT_TRUE(cfg.has_any_setting);
  KvCacheLayoutTransformer xf(cfg, {"CUDAExecutionProvider"});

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

  bool modified = false;
  ASSERT_STATUS_OK(ApplyKvLayout(g, {"k8v4"}, modified));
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

// Without cache shape annotations, DynamicSparseAttention side planes follow its contiguous
// [batch, kv_heads, capacity, side] layout rather than the paged [blocks, block_size, kv_heads, side] layout.
TEST(KvCacheLayoutTransformerTest, UnannotatedDynamicSparseAttentionCacheUsesContiguousSideShape) {
  auto model = BuildDynamicSparseAttentionTestModel(/*heads=*/16, /*kv_heads=*/2, /*head_dim=*/256);
  Graph& graph = model->MainGraph();
  for (const char* name : {"past_key_values.0.key", "past_key_values.0.value", "present.0.key", "present.0.value"}) {
    graph.GetNodeArg(name)->ClearShape();
  }
  bool modified = false;
  ASSERT_STATUS_OK(ApplyKvLayout(graph, {"nvfp4_g16"}, modified));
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

#endif  // !defined(DISABLE_CONTRIB_OPS)

namespace {

KvFormatCapsResult QueryCaps(std::string_view op, std::string_view spec, int32_t act = kDataTypeBFloat16,
                             int64_t head_dim = 128) {
  KvFormatCapsQuery q;
  q.op_type = op;
  q.target_eps = {"CUDAExecutionProvider"};
  q.activation_type = act;
  q.head_dim = head_dim;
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
  // k8v4 / nvfp4_g16 / k4v4_cptc / k4v2_cptc / k2v2_cptc presets run on the experimental dynamic-KV kernels;
  // other quantized formats are rejected.
  EXPECT_TRUE(QueryCaps("DynamicSparseAttention", "fp16").supported);
  EXPECT_TRUE(QueryCaps("DynamicSparseAttention", "linear;elem=int8;scale=channel;st=f32").supported);
  for (const char* spec : {"k8v4", "nvfp4_g16", "k4v4_cptc", "k4v2_cptc", "k2v2_cptc"}) {
    SCOPED_TRACE(spec);
    const auto r = QueryCaps("DynamicSparseAttention", spec);
    ASSERT_TRUE(r.supported) << r.reason;
    EXPECT_EQ(r.quality, KvFormatQuality::kExperimental);
    EXPECT_FALSE(QueryCaps("DynamicSparseAttention", spec, kDataTypeFloat16, 96).supported);
  }
  for (const char* spec : {"k4v4_cptc", "k4v2_cptc", "k2v2_cptc"}) {
    SCOPED_TRACE(spec);
    const auto r = QueryCaps("PagedAttention", spec);
    ASSERT_TRUE(r.supported) << r.reason;
    EXPECT_EQ(r.quality, KvFormatQuality::kExperimental);
    EXPECT_FALSE(QueryCaps("PagedAttention", spec, kDataTypeBFloat16, 96).supported);
    EXPECT_FALSE(QueryCaps("SparsePagedAttention", spec).supported);
  }
  for (const char* spec : {"int8", "linear;elem=int8;scale=tensor;st=f32", "fp8", "int8_g64"}) {
    SCOPED_TRACE(spec);
    EXPECT_FALSE(QueryCaps("DynamicSparseAttention", spec).supported);
  }

  // Non-CUDA EPs implement native caches only: WebGPU takes FP16 caches for FP16 activations.
  KvFormatCapsQuery q;
  q.op_type = "PagedAttention";
  q.target_eps = {"WebGpuExecutionProvider"};
  q.activation_type = kDataTypeFloat16;
  ASSERT_TRUE(ResolveKvPreset("int8_g64", q.pair));
  EXPECT_FALSE(CheckKvFormatCapabilities(q).supported);
  ASSERT_TRUE(ResolveKvPreset("fp16", q.pair));
  EXPECT_TRUE(CheckKvFormatCapabilities(q).supported);
  q.activation_type = kDataTypeBFloat16;
  EXPECT_FALSE(CheckKvFormatCapabilities(q).supported);
}

// A recent-token window parses, but only the SealKV CPTC kernels implement one, with a native copy format.
TEST(KvCacheFormatCapsTest, WindowsNeedCptcAndANativeCopyFormat) {
  std::string err;
  KvFormatCapsQuery q;
  q.target_eps = {"CUDAExecutionProvider"};
  q.activation_type = kDataTypeBFloat16;
  q.head_dim = 256;
  ASSERT_TRUE(ParseKvFormatPair("k=fp16|v=fp16|window=64,1024,768,kv,int8", q.pair, err)) << err;
  for (const char* op : {"PagedAttention", "DynamicSparseAttention"}) {
    SCOPED_TRACE(op);
    q.op_type = op;
    EXPECT_FALSE(CheckKvFormatCapabilities(q).supported);
  }
  // A rotated copy format is rejected even when sink, ring, and read distance match the SealKV defaults.
  ASSERT_TRUE(ResolveKvPreset("k4v4_cptc", q.pair));
  ASSERT_TRUE(ParseKvWindow("128,256,224,kv,native;elem=bf16;rot=hd", *q.pair.window, err)) << err;
  for (const char* op : {"PagedAttention", "DynamicSparseAttention"}) {
    SCOPED_TRACE(op);
    q.op_type = op;
    EXPECT_FALSE(CheckKvFormatCapabilities(q).supported);
  }
}

#if !defined(DISABLE_CONTRIB_OPS)
// A recent-token window is part of the pair spec; on a non-CPTC cache it is validated and rejected.
TEST(KvCacheLayoutTransformerTest, WindowOnlyPairIsValidated) {
  auto model = BuildDynamicSparseAttentionTestModel(16, 2, 256, 64, 8);
  bool modified = false;
  const auto st = ApplyKvLayout(model->MainGraph(), {"k=auto|v=auto|window=128,256,224,kv,bf16"}, modified);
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
    ASSERT_STATUS_OK(ApplyKvLayout(g, {preset}, modified));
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
  for (const bool strict : {false, true}) {
    SCOPED_TRACE(strict);
    auto model = BuildDynamicSparseAttentionTestModel(16, 2, 256, 64, 8, /*present_outputs=*/false);
    bool modified = false;
    const auto status = ApplyKvLayout(model->MainGraph(), {"k4v4_cptc", {}, strict}, modified);
    if (strict) {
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

TEST(KvCacheLayoutTransformerTest, RewritesPagedAttentionForSealKvCptcAndValidatesConstraints) {
  for (const auto& [preset, expected_k_extent, expected_v_extent] :
       std::vector<std::tuple<const char*, int64_t, int64_t>>{
           {"k4v4_cptc", 128, 128}, {"k4v2_cptc", 128, 64}, {"k2v2_cptc", 64, 64}}) {
    SCOPED_TRACE(preset);
    auto model = BuildPagedAttentionTestModel(ONNX_NAMESPACE::TensorProto_DataType_BFLOAT16, 8, 2, 256, 16);
    Graph& g = model->MainGraph();
    bool modified = false;
    ASSERT_STATUS_OK(ApplyKvLayout(g, {preset}, modified));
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
    const auto st = ApplyKvLayout(model->MainGraph(), {"k4v4_cptc"}, modified);
    ASSERT_FALSE(st.IsOK());
    EXPECT_EQ(st.Code(), common::NOT_IMPLEMENTED) << st.ErrorMessage();
    EXPECT_FALSE(modified);
  }
  {
    auto model = BuildPagedAttentionTestModel(ONNX_NAMESPACE::TensorProto_DataType_BFLOAT16, 8, 2, 128, 16);
    AttachNodeInput(model->MainGraph(), "PagedAttention", 10, "slot_mapping",
                    MakeKvTestType(ONNX_NAMESPACE::TensorProto_DataType_INT32, {-1}, {"num_tokens"}));
    bool modified = false;
    const auto st = ApplyKvLayout(model->MainGraph(), {"k2v2_cptc"}, modified);
    ASSERT_FALSE(st.IsOK());
    EXPECT_EQ(st.Code(), common::NOT_IMPLEMENTED) << st.ErrorMessage();
    EXPECT_FALSE(modified);
  }
}

TEST(KvCacheLayoutTransformerTest, UnsupportedFormatFailsWithNotImplemented) {
  auto model = BuildPagedAttentionTestModel(ONNX_NAMESPACE::TensorProto_DataType_BFLOAT16, 8, 2, 256);
  bool modified = false;
  // int8 with group-32 scales parses but has no kernel.
  const auto st = ApplyKvLayout(model->MainGraph(), {"linear;elem=int8;scale=g32;st=f16"}, modified);
  ASSERT_FALSE(st.IsOK());
  EXPECT_EQ(st.Code(), common::NOT_IMPLEMENTED) << st.ErrorMessage();
}

TEST(KvCacheLayoutTransformerTest, PerLayerKeyAcceptsCanonicalSpecsWithSemicolons) {
  auto model = BuildPagedAttentionTestModel(ONNX_NAMESPACE::TensorProto_DataType_BFLOAT16, 8, 2, 128);
  KvCacheLayoutConfig cfg;
  ASSERT_STATUS_OK(ParseKvCacheLayoutConfig(
      "", {{"past_key_values.0.key", "k=linear;elem=int8;scale=g64;st=f16;rot=hd|v=linear;elem=int8;scale=g64;st=f16"}},
      /*strict=*/true, cfg));
  EXPECT_TRUE(cfg.has_any_setting);
  ASSERT_EQ(cfg.layer_overrides.count("past_key_values.0.key"), 1U);
  KvCacheLayoutTransformer xf(cfg, {"CUDAExecutionProvider"});
  bool modified = false;
  ASSERT_STATUS_OK(xf.Apply(model->MainGraph(), modified, logging::LoggingManager::DefaultLogger()));
  ASSERT_TRUE(modified);
  const Node* pa = FindOp(model->MainGraph(), "PagedAttention");
  ASSERT_NE(pa, nullptr);
  EXPECT_EQ(pa->InputDefs()[3]->TypeAsProto()->tensor_type().elem_type(), ONNX_NAMESPACE::TensorProto_DataType_INT8);
  EXPECT_EQ(pa->InputDefs()[14]->Name(), "past_key_values.0.key_side");
  EXPECT_EQ(pa->InputDefs()[14]->Shape()->dim(3).dim_value(), 2);  // 128 / 64 fp16 group scales
}

TEST(KvCacheLayoutTransformerTest, InvalidFormatsAreRejected) {
  KvCacheLayoutConfig cfg;
  EXPECT_FALSE(ParseKvCacheLayoutConfig("not_a_format", {}, /*strict=*/true, cfg).IsOK());
  EXPECT_FALSE(ParseKvCacheLayoutConfig("", {{"past_key_values.0.key", "k=fp16|k=bf16"}}, /*strict=*/true, cfg).IsOK());
  EXPECT_FALSE(ParseKvCacheLayoutConfig("", {{"", "fp16"}}, /*strict=*/true, cfg).IsOK());
  ASSERT_STATUS_OK(ParseKvCacheLayoutConfig("", {}, /*strict=*/true, cfg));
  EXPECT_FALSE(cfg.has_any_setting);
}

// Several graphs of one model (e.g. the stages of a decoder pipeline) take the same per-layer formats, so a format for a
// cache that another graph owns is ignored (with a warning) even in strict mode.
TEST(KvCacheLayoutTransformerTest, LayerOverrideForAnotherGraphsCacheIsIgnored) {
  auto model = BuildPagedAttentionTestModel(ONNX_NAMESPACE::TensorProto_DataType_BFLOAT16, 8, 2, 128);
  bool modified = false;
  ASSERT_STATUS_OK(
      ApplyKvLayout(model->MainGraph(), {"int8_g64", {{"past_key_values.7.key", "fp16"}}, /*strict=*/true}, modified));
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
    bool modified = false;
    ASSERT_STATUS_OK(ApplyKvLayout(g, {"k8v4"}, modified));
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
    bool modified = false;
    ASSERT_STATUS_OK(ApplyKvLayout(g, {"fp16"}, modified));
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
  ASSERT_STATUS_OK(ApplyKvLayout(g, {"int8_g64"}, modified));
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
    ASSERT_STATUS_OK(ApplyKvLayout(g, {"fp16"}, modified));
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
    ASSERT_STATUS_OK(ApplyKvLayout(g, {"k8v4"}, modified));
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
    ASSERT_STATUS_OK(ApplyKvLayout(g, {"linear;elem=int8;scale=channel"},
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
    const Status st = ApplyKvLayout(g, {"linear;elem=fp8_e4m3;scale=channel"},
                                    modified);
    EXPECT_EQ(st.Code(), common::INVALID_ARGUMENT) << st.ErrorMessage();
    EXPECT_FALSE(modified);
  }

  // 5. Missing calibration leaves both cache inputs unchanged in either strict mode.
  for (bool strict : {true, false}) {
    auto model = BuildPagedAttentionTestModel(ONNX_NAMESPACE::TensorProto_DataType_BFLOAT16, 8, 2, 128);
    Graph& g = model->MainGraph();
    bool modified = false;
    const Status st = ApplyKvLayout(g, {"linear;elem=int8;scale=channel", {}, strict},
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
    ASSERT_STATUS_OK(ApplyKvLayout(g, {"fp8_tensor"}, modified));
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
        g, {"k=auto|v=fp16", {}, strict},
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
    const auto scale_tp = flat ? MakeKvTestType(ONNX_NAMESPACE::TensorProto_DataType_FLOAT, {256})
                               : MakeKvTestType(ONNX_NAMESPACE::TensorProto_DataType_FLOAT, {2, 128});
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
    const Status st = ApplyKvLayout(g, {"linear;elem=int8;scale=channel", {}, true},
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
  AttachNodeInput(g, "PagedAttention", 14, "k_scale", MakeKvTestType(ONNX_NAMESPACE::TensorProto_DataType_FLOAT, {1}));
  AttachNodeInput(g, "PagedAttention", 15, "v_scale", MakeKvTestType(ONNX_NAMESPACE::TensorProto_DataType_FLOAT, {1}));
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
  ASSERT_STATUS_OK(ApplyKvLayout(g, {"fp8_tensor"}, modified));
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
  ASSERT_STATUS_OK(ApplyKvLayout(graph, {"fp8_tensor"}, modified));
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

  ASSERT_STATUS_OK(ApplyKvLayout(graph, {"fp16"}, modified));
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
    ASSERT_STATUS_OK(ApplyKvLayout(g, {"k8v4"}, modified));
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
      ASSERT_STATUS_OK(ApplyKvLayout(graph, {initial}, modified));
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
          graph, {target, {}, strict},
          modified);
      EXPECT_EQ(status.IsOK(), !strict) << status.ErrorMessage();
      EXPECT_FALSE(modified);
      EXPECT_EQ(used->TypeAsProto()->SerializeAsString(), type_before);
    }
  }
}

TEST(KvCacheLayoutTransformerTest, SharedStaticCacheRewriteUsesOriginalScaleDecisions) {
  for (const bool strict : {false, true}) {
    SCOPED_TRACE(strict);
    auto model = BuildMultiLayerPagedAttentionModel(2, /*shared_block_table=*/true);
    Graph& g = model->MainGraph();
    const auto scale_tp = MakeKvTestType(kDataTypeFloat, {2, 1, 128});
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
    ASSERT_STATUS_OK(ApplyKvLayout(g, {"fp8_tensor", {}, strict}, modified));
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
    auto tree_tp = MakeKvTestType(ONNX_NAMESPACE::TensorProto_DataType_INT32, {-1}, {"num_tokens"});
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
    const auto st = ApplyKvLayout(g, {"k8v4", {}, strict},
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
      AttachNodeInput(g, "PagedAttention", c.input_idx, c.input_name, MakeKvTestType(c.input_type, c.dims, {"num_tokens"}));
      bool modified = false;
      const auto st = ApplyKvLayout(g, {c.preset, {}, strict}, modified);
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
  const auto st = ApplyKvLayout(model->MainGraph(), {"k8v4"}, modified);
  ASSERT_FALSE(st.IsOK());
  EXPECT_EQ(st.Code(), common::NOT_IMPLEMENTED) << st.ErrorMessage();
  EXPECT_NE(st.ErrorMessage().find("selected_only"), std::string::npos) << st.ErrorMessage();
  ASSERT_STATUS_OK(ApplyKvLayout(model->MainGraph(), {"k8v4", {}, /*strict=*/false}, modified));
  EXPECT_FALSE(modified);
}

// With BF16 output, the CUDA kernel accepts the FP16 value input with FP16 caches but not BF16 caches.
TEST(KvCacheLayoutTransformerTest, DynamicSparseAttentionInputTypesMustSuitTheNewCaches) {
  for (const bool strict : {true, false}) {
    SCOPED_TRACE(strict ? "strict" : "strict=0");
    auto model = BuildDynamicSparseAttentionTestModel();
    Graph& g = model->MainGraph();
    ASSERT_STATUS_OK(SetKvCacheFormat(g, "fp16"));
    Node* dsa = g.GetMutableProducerNode("out");
    ASSERT_NE(dsa, nullptr);
    dsa->AddAttribute("output_bf16", int64_t{1});
    NodeArg* value = g.GetNodeArg("v");
    auto tp = *value->TypeAsProto();
    tp.mutable_tensor_type()->set_elem_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT16);
    ASSERT_STATUS_OK(value->UpdateTypeAndShape(tp, false, true, logging::LoggingManager::DefaultLogger()));
    g.SetGraphResolveNeeded();
    ASSERT_STATUS_OK(g.Resolve());

    bool modified = false;
    const auto st = ApplyKvLayout(g, {"bf16", {}, strict}, modified);
    if (strict) {
      ASSERT_FALSE(st.IsOK());
      EXPECT_EQ(st.Code(), common::NOT_IMPLEMENTED) << st.ErrorMessage();
      EXPECT_NE(st.ErrorMessage().find("DynamicSparseAttention value"), std::string::npos) << st.ErrorMessage();
    } else {
      ASSERT_STATUS_OK(st);
    }
    EXPECT_FALSE(modified);
    EXPECT_EQ(g.GetNodeArg("past_key_values.0.value")->TypeAsProto()->tensor_type().elem_type(),
              ONNX_NAMESPACE::TensorProto_DataType_FLOAT16);
  }
}

// Grouped scales and packed 4-bit data are sized by the logical head width, so it must be known.
TEST(KvCacheLayoutTransformerTest, HeadWidthDependentFormatsRequireKnownHeadWidth) {
  // The experimental kernels also implement only some head widths, so formats that run on them need a known width.
  for (const char* preset : {"int8_g64", "nvfp4_g16", "k8v4", "int4", "int8", "k=bf16|v=fp16"}) {
    SCOPED_TRACE(preset);
    auto model = BuildPagedAttentionTestModel(ONNX_NAMESPACE::TensorProto_DataType_BFLOAT16, 8, 2, /*head_dim=*/-1);
    bool modified = false;
    const auto st = ApplyKvLayout(model->MainGraph(), {preset}, modified);
    ASSERT_FALSE(st.IsOK());
    EXPECT_EQ(st.Code(), common::NOT_IMPLEMENTED) << st.ErrorMessage();
    EXPECT_NE(st.ErrorMessage().find("head width"), std::string::npos) << st.ErrorMessage();
  }
  // A per-tensor static scale does not depend on the head width.
  auto model = BuildPagedAttentionTestModel(ONNX_NAMESPACE::TensorProto_DataType_BFLOAT16, 8, 2, /*head_dim=*/-1);
  bool modified = false;
  ASSERT_STATUS_OK(ApplyKvLayout(model->MainGraph(), {"fp8"}, modified));
  EXPECT_TRUE(modified);
}

// With symbolic query/key widths, the last dimension of a cache that stores one element per value is the head width.
TEST(KvCacheLayoutTransformerTest, HeadWidthComesFromAnUnpackedCache) {
  for (const bool dsa : {false, true}) {
    SCOPED_TRACE(dsa ? "DynamicSparseAttention" : "PagedAttention");
    auto model = dsa ? BuildDynamicSparseAttentionTestModel(/*heads=*/16, /*kv_heads=*/2, /*head_dim=*/256)
                     : BuildPagedAttentionTestModel(ONNX_NAMESPACE::TensorProto_DataType_BFLOAT16, 8, 2, 256);
    Graph& g = model->MainGraph();
    for (const char* name : {"q", "k", "v"}) MakeLastDimSymbolic(g, name);
    g.SetGraphResolveNeeded();
    ASSERT_STATUS_OK(g.Resolve());
    bool modified = false;
    ASSERT_STATUS_OK(ApplyKvLayout(g, {"k8v4"}, modified));
    ASSERT_TRUE(modified);
    EXPECT_EQ(g.GetNodeArg("past_key_values.0.key")->Shape()->dim(3).dim_value(), 256);
    EXPECT_EQ(g.GetNodeArg("past_key_values.0.value")->Shape()->dim(3).dim_value(), 128);
    EXPECT_EQ(g.GetNodeArg("past_key_values.0.value_side")->Shape()->dim(3).dim_value(), 256 / 16);
  }
}

// A packed cache does not tell its head width, so with symbolic query/key widths it cannot be given another width.
TEST(KvCacheLayoutTransformerTest, UnknownHeadWidthDoesNotRepackACache) {
  auto model = BuildPagedAttentionTestModel(ONNX_NAMESPACE::TensorProto_DataType_BFLOAT16, 8, 2, 128);
  Graph& g = model->MainGraph();
  ASSERT_STATUS_OK(SetKvCacheFormat(g, "nvfp4_g16"));
  for (const char* name : {"q", "k", "v"}) MakeLastDimSymbolic(g, name);
  g.SetGraphResolveNeeded();
  ASSERT_STATUS_OK(g.Resolve());
  for (const bool strict : {true, false}) {
    SCOPED_TRACE(strict ? "strict" : "strict=0");
    bool modified = false;
    const auto st = ApplyKvLayout(g, {"bf16", {}, strict}, modified);
    if (strict) {
      ASSERT_FALSE(st.IsOK());
      EXPECT_EQ(st.Code(), common::NOT_IMPLEMENTED) << st.ErrorMessage();
      EXPECT_NE(st.ErrorMessage().find("head width"), std::string::npos) << st.ErrorMessage();
    } else {
      ASSERT_STATUS_OK(st);
    }
    EXPECT_FALSE(modified);
    EXPECT_EQ(g.GetNodeArg("past_key_values.0.key")->Shape()->dim(3).dim_value(), 64);
  }
}

// A node whose cache is not a graph input fails a strict rewrite instead of leaving the model partly converted.
TEST(KvCacheLayoutTransformerTest, StrictRewriteRequiresCacheGraphInputs) {
  for (const bool strict : {true, false}) {
    SCOPED_TRACE(strict ? "strict" : "strict=0");
    auto model = BuildPagedAttentionTestModel(ONNX_NAMESPACE::TensorProto_DataType_BFLOAT16, 8, 2, 128);
    Graph& g = model->MainGraph();
    NodeArg* cache = g.GetNodeArg("past_key_values.0.key");
    NodeArg& source = g.GetOrCreateNodeArg("key_cache_source", cache->TypeAsProto());
    g.AddNode("copy_key_cache", "Identity", "", {&source}, {cache});
    std::vector<const NodeArg*> inputs;
    for (const auto* in : g.GetInputs()) inputs.push_back(in == cache ? &source : in);
    g.SetInputs(inputs);
    g.SetGraphResolveNeeded();
    ASSERT_STATUS_OK(g.Resolve());

    bool modified = false;
    const auto st = ApplyKvLayout(g, {"k8v4", {}, strict}, modified);
    if (strict) {
      ASSERT_FALSE(st.IsOK());
      EXPECT_NE(st.ErrorMessage().find("not a graph input"), std::string::npos) << st.ErrorMessage();
    } else {
      ASSERT_STATUS_OK(st);
    }
    EXPECT_FALSE(modified);
    EXPECT_EQ(cache->TypeAsProto()->tensor_type().elem_type(), ONNX_NAMESPACE::TensorProto_DataType_BFLOAT16);
  }
}

// Nodes sharing a cache are planned on the model as it was, so a later node does not take the width an earlier node's
// rewrite packed the shared cache to as its head width.
TEST(KvCacheLayoutTransformerTest, SharedCacheRewriteKeepsEachNodesGeometry) {
  auto model = BuildDynamicSparseAttentionTestModel(/*heads=*/16, /*kv_heads=*/2, /*head_dim=*/256);
  Graph& g = model->MainGraph();
  for (const char* name : {"q", "k", "v"}) MakeLastDimSymbolic(g, name);
  g.SetGraphResolveNeeded();
  ASSERT_STATUS_OK(g.Resolve());
  Node& first = *g.GetNode(FindOp(g, "DynamicSparseAttention")->Index());
  std::vector<NodeArg*> outputs;
  std::vector<const NodeArg*> graph_outputs(g.GetOutputs().begin(), g.GetOutputs().end());
  for (const auto* out : first.OutputDefs()) {
    NodeArg& copy = g.GetOrCreateNodeArg(out->Name() + ".second", out->TypeAsProto());
    outputs.push_back(&copy);
    graph_outputs.push_back(&copy);
  }
  Node& second = g.AddNode("dsa_1", "DynamicSparseAttention", "", first.MutableInputDefs(), outputs, nullptr,
                           kMSDomain);
  second.AddAttribute("num_heads", int64_t{16});
  second.AddAttribute("kv_num_heads", int64_t{2});
  g.SetOutputs(graph_outputs);
  g.SetGraphResolveNeeded();
  ASSERT_STATUS_OK(g.Resolve());

  bool modified = false;
  ASSERT_STATUS_OK(ApplyKvLayout(g, {"nvfp4_g16"}, modified));
  ASSERT_TRUE(modified);
  for (const auto& node : g.Nodes()) {
    SCOPED_TRACE(node.Name());
    ASSERT_GE(node.OutputDefs().size(), 6u);
    for (const size_t i : {1, 2}) EXPECT_EQ(node.OutputDefs()[i]->Shape()->dim(3).dim_value(), 128);
    for (const size_t i : {4, 5}) EXPECT_EQ(node.OutputDefs()[i]->Shape()->dim(3).dim_value(), 256 / 16);
  }
}

// A rewrite keeps the scale plane a node already reads, whatever its name, so nodes sharing a cache keep reading one
// plane (here the runtime per-token scales of a pre-quantized INT8 model).
TEST(KvCacheLayoutTransformerTest, RewriteKeepsTheScalePlaneTheNodeReads) {
  auto model = BuildPagedAttentionTestModel(ONNX_NAMESPACE::TensorProto_DataType_BFLOAT16, 8, 2, 128);
  Graph& g = model->MainGraph();
  for (const char* name : {"past_key_values.0.key", "past_key_values.0.value", "present.0.key", "present.0.value"}) {
    NodeArg* arg = g.GetNodeArg(name);
    ONNX_NAMESPACE::TypeProto tp = *arg->TypeAsProto();
    tp.mutable_tensor_type()->set_elem_type(ONNX_NAMESPACE::TensorProto_DataType_INT8);
    ASSERT_STATUS_OK(arg->UpdateTypeAndShape(tp, /*strict=*/false, /*override_types=*/true,
                                             logging::LoggingManager::DefaultLogger()));
  }
  Node& attention = *g.GetNode(FindOp(g, "PagedAttention")->Index());
  attention.AddAttribute("k_quant_type", std::string("PER_TOKEN_HEAD"));
  attention.AddAttribute("v_quant_type", std::string("PER_TOKEN_HEAD"));
  const auto scale_tp =
      MakeKvTestType(ONNX_NAMESPACE::TensorProto_DataType_FLOAT, {-1, 16, 2, 1}, {"num_blocks", "", "", ""});
  AttachNodeInput(g, "PagedAttention", 14, "key_scales", scale_tp);
  AttachNodeInput(g, "PagedAttention", 15, "value_scales", scale_tp);

  bool modified = false;
  ASSERT_STATUS_OK(ApplyKvLayout(g, {"int8"}, modified));
  ASSERT_TRUE(modified);
  const Node* pa = FindOp(g, "PagedAttention");
  EXPECT_EQ(pa->InputDefs()[14]->Name(), "key_scales");
  EXPECT_EQ(pa->InputDefs()[15]->Name(), "value_scales");
  for (const auto* input : g.GetInputs()) {
    EXPECT_EQ(input->Name().find("_side"), std::string::npos) << input->Name();
  }
}

// PagedAttention also reads a one-value-per-row plane as rank 3 [num_blocks, block_size, kv_heads]. Nodes sharing a
// cache and such a plane keep reading it, rather than one node switching to a new rank-4 copy that the shared cache's
// other readers do not update.
TEST(KvCacheLayoutTransformerTest, SharedCacheKeepsARankThreeScalePlane) {
  auto model = BuildMultiLayerPagedAttentionModel(2, /*shared_block_table=*/true);
  Graph& g = model->MainGraph();
  const auto scale_tp = MakeKvTestType(kDataTypeFloat, {-1, 16, 2}, {"num_blocks", "", ""});
  auto& key_scales = g.GetOrCreateNodeArg("key_scales", &scale_tp);
  auto& value_scales = g.GetOrCreateNodeArg("value_scales", &scale_tp);
  auto& empty = g.GetOrCreateNodeArg("", nullptr);
  std::vector<const NodeArg*> inputs;
  for (const auto* in : g.GetInputs()) {
    if (in->Name().rfind("past_key_values.1.", 0) != 0) inputs.push_back(in);
  }
  inputs.push_back(&key_scales);
  inputs.push_back(&value_scales);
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
    node.MutableInputDefs()[14] = &key_scales;
    node.MutableInputDefs()[15] = &value_scales;
    node.AddAttribute("k_quant_type", std::string("PER_TOKEN_HEAD"));
    node.AddAttribute("v_quant_type", std::string("PER_TOKEN_HEAD"));
  }
  g.SetGraphResolveNeeded();
  ASSERT_STATUS_OK(g.Resolve());

  bool modified = false;
  ASSERT_STATUS_OK(ApplyKvLayout(g, {"int8"}, modified));
  ASSERT_TRUE(modified);
  for (const auto& node : g.Nodes()) {
    SCOPED_TRACE(node.Name());
    EXPECT_EQ(node.InputDefs()[14]->Name(), "key_scales");
    EXPECT_EQ(node.InputDefs()[15]->Name(), "value_scales");
    EXPECT_EQ(node.InputDefs()[14]->Shape()->dim_size(), 3);
    for (const size_t i : {3, 4}) {
      if (node.OutputDefs().size() > i && node.OutputDefs()[i]->Exists()) {
        EXPECT_EQ(node.OutputDefs()[i]->Shape()->dim_size(), 3);
      }
    }
  }
  for (const auto* input : g.GetInputs()) {
    EXPECT_EQ(input->Name().find("_side"), std::string::npos) << input->Name();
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
  const std::map<std::string, std::string> layer1_fp8 = {{"past_key_values.1.key", "fp8"}};

  {
    auto model = build_shared_value_model();
    bool modified = false;
    const auto st = ApplyKvLayout(model->MainGraph(), {"int8_g64", layer1_fp8}, modified);
    ASSERT_FALSE(st.IsOK());
    EXPECT_NE(st.ErrorMessage().find("past_key_values.0.value"), std::string::npos) << st.ErrorMessage();
    EXPECT_FALSE(modified);
  }
  {
    auto model = build_shared_value_model();
    bool modified = false;
    ASSERT_STATUS_OK(ApplyKvLayout(model->MainGraph(), {"int8_g64", layer1_fp8, /*strict=*/false}, modified));
    EXPECT_FALSE(modified);
    EXPECT_EQ(model->MainGraph().GetNodeArg("past_key_values.0.value")->TypeAsProto()->tensor_type().elem_type(),
              ONNX_NAMESPACE::TensorProto_DataType_BFLOAT16);
  }
  {
    // Layers that agree on the shared cache's format are rewritten together.
    auto model = build_shared_value_model();
    bool modified = false;
    ASSERT_STATUS_OK(ApplyKvLayout(model->MainGraph(), {"int8_g64"}, modified));
    EXPECT_TRUE(modified);
    EXPECT_EQ(model->MainGraph().GetNodeArg("past_key_values.0.value")->TypeAsProto()->tensor_type().elem_type(),
              ONNX_NAMESPACE::TensorProto_DataType_INT8);
  }
  {
    // An auto side keeps the cache's format, so it agrees with an explicit request for that format: layer 1 asks for
    // bf16 on the shared BF16 value cache, which layer 0 leaves on auto.
    auto model = build_shared_value_model();
    bool modified = false;
    ASSERT_STATUS_OK(ApplyKvLayout(model->MainGraph(), {"", {{"past_key_values.1.key", "bf16"}}}, modified));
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
    q.target_eps = std::move(eps);
    q.activation_type = activation_type;
    q.head_dim = 128;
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
    ASSERT_STATUS_OK(ApplyKvLayout(model->MainGraph(), {"int8_g64"}, modified, eps));
    EXPECT_TRUE(modified);
  }
}

// Without the CUDA EP, a rewrite to a native format that stores the activation type targets WebGPU; quantized formats
// and other native types still need CUDA.
TEST(KvCacheLayoutTransformerTest, WebGpuTakesNativeCachesOfTheActivationType) {
  const std::vector<std::string> webgpu = {"WebGpuExecutionProvider"};
  auto model = BuildPagedAttentionTestModel(ONNX_NAMESPACE::TensorProto_DataType_FLOAT16, 8, 2, 128);
  Graph& g = model->MainGraph();
  ASSERT_STATUS_OK(SetKvCacheFormat(g, "int8"));
  for (const char* spec : {"int8_g64", "bf16"}) {
    SCOPED_TRACE(spec);
    bool modified = false;
    const auto st = ApplyKvLayout(g, {spec}, modified, webgpu);
    ASSERT_FALSE(st.IsOK());
    EXPECT_EQ(st.Code(), common::NOT_IMPLEMENTED) << st.ErrorMessage();
    EXPECT_FALSE(modified);
  }
  bool modified = false;
  ASSERT_STATUS_OK(ApplyKvLayout(g, {"fp16"}, modified, webgpu));
  EXPECT_TRUE(modified);
  for (const char* name : {"past_key_values.0.key", "past_key_values.0.value"}) {
    SCOPED_TRACE(name);
    EXPECT_EQ(g.GetNodeArg(name)->TypeAsProto()->tensor_type().elem_type(),
              ONNX_NAMESPACE::TensorProto_DataType_FLOAT16);
  }
}

// A graph-only package variant: the rewrite never reads or copies initializers stored in external data files (the file
// here does not exist), and the rewritten model keeps their references.
TEST(KvCacheLayoutTransformerTest, ModelRewriteKeepsExternalInitializerReferences) {
  auto model = BuildPagedAttentionTestModel(ONNX_NAMESPACE::TensorProto_DataType_BFLOAT16, 8, 2, 128);
  Graph& g = model->MainGraph();
  ONNX_NAMESPACE::TensorProto weight;
  weight.set_name("external_weight");
  weight.set_data_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT);
  weight.add_dims(1024);
  weight.set_data_location(ONNX_NAMESPACE::TensorProto_DataLocation_EXTERNAL);
  for (const auto& [key, value] : {std::pair<const char*, const char*>{"location", "missing_weights.bin"},
                                   {"offset", "0"},
                                   {"length", "4096"}}) {
    auto* entry = weight.add_external_data();
    entry->set_key(key);
    entry->set_value(value);
  }
  g.AddInitializedTensor(weight);
  const auto weight_type = MakeKvTestType(ONNX_NAMESPACE::TensorProto_DataType_FLOAT, {1024});
  auto& weight_in = g.GetOrCreateNodeArg("external_weight", &weight_type);
  auto& weight_out = g.GetOrCreateNodeArg("external_weight_out", &weight_type);
  g.AddNode("weight_identity", "Identity", "", {&weight_in}, {&weight_out});
  std::vector<const NodeArg*> outputs(g.GetOutputs().begin(), g.GetOutputs().end());
  outputs.push_back(&weight_out);
  g.SetOutputs(outputs);
  ASSERT_STATUS_OK(g.Resolve());

  ONNX_NAMESPACE::ModelProto proto = model->ToProto();
  KvCacheLayoutConfig cfg;
  ASSERT_STATUS_OK(ParseKvCacheLayoutConfig("k8v4", {}, /*strict=*/true, cfg));
  bool modified = false;
  ASSERT_STATUS_OK(ApplyKvCacheLayoutToModel(proto, cfg, {"CUDAExecutionProvider"}, modified,
                                             logging::LoggingManager::DefaultLogger()));
  EXPECT_TRUE(modified);

  const ONNX_NAMESPACE::TensorProto* kept = nullptr;
  for (const auto& initializer : proto.graph().initializer()) {
    if (initializer.name() == "external_weight") kept = &initializer;
  }
  ASSERT_NE(kept, nullptr);
  EXPECT_EQ(kept->data_location(), ONNX_NAMESPACE::TensorProto_DataLocation_EXTERNAL);
  EXPECT_FALSE(kept->has_raw_data());
  ASSERT_EQ(kept->external_data_size(), 3);
  EXPECT_EQ(kept->external_data(0).value(), "missing_weights.bin");
  std::string k_format;
  for (const auto& node : proto.graph().node()) {
    if (node.op_type() != "PagedAttention") continue;
    for (const auto& attr : node.attribute()) {
      if (attr.name() == "k_cache_format") k_format = attr.s();
    }
  }
  KvCacheFormatPair k8v4;
  ASSERT_TRUE(ResolveKvPreset("k8v4", k8v4));
  EXPECT_EQ(k_format, KvFormatToString(k8v4.k));
}

// A variant has the graph contract that exporters write and the kernel tests run (kv_cache_format_op_test.cc builds
// its models with SetKvCacheFormat): the same format attributes, cache types, side planes, and scale initializers.
TEST(KvCacheLayoutTransformerTest, VariantMatchesModelsThatCarryTheFormat) {
  // Graph inputs, outputs, and initializers, and the attention node's present inputs and outputs (by slot) and
  // attributes. An empty name is an absent optional argument, however many of them pad the list.
  auto contract = [](const ONNX_NAMESPACE::ModelProto& proto) {
    std::vector<std::string> items;
    for (const auto* values : {&proto.graph().input(), &proto.graph().output()}) {
      for (const auto& value : *values) items.push_back("io " + value.name() + " " + value.type().SerializeAsString());
    }
    for (const auto& initializer : proto.graph().initializer()) items.push_back("init " + initializer.name());
    for (const auto& node : proto.graph().node()) {
      for (int i = 0; i < node.input_size(); ++i) {
        if (!node.input(i).empty()) items.push_back("in " + std::to_string(i) + " " + node.input(i));
      }
      for (int i = 0; i < node.output_size(); ++i) {
        if (!node.output(i).empty()) items.push_back("out " + std::to_string(i) + " " + node.output(i));
      }
      for (const auto& attr : node.attribute()) items.push_back("attr " + attr.SerializeAsString());
    }
    std::sort(items.begin(), items.end());
    return items;
  };
  using ModelBuilder = std::unique_ptr<Model> (*)();
  const std::pair<ModelBuilder, std::vector<const char*>> cases[] = {
      {[]() { return BuildPagedAttentionTestModel(ONNX_NAMESPACE::TensorProto_DataType_BFLOAT16, 8, 2, 256); },
       {"k=bf16|v=fp16", "int8_g64", "fp8_token_head", "int8", "int4", "nvfp4_g16", "k8v4", "fp8", "k4v4_cptc",
        "k4v2_cptc", "k2v2_cptc"}},
      {[]() { return BuildDynamicSparseAttentionTestModel(); },
       {"k8v4", "nvfp4_g16", "fp16", "k4v4_cptc", "k4v2_cptc", "k2v2_cptc"}},
  };
  for (const auto& [build, specs] : cases) {
    for (const char* spec : specs) {
      auto expected = build();
      SCOPED_TRACE(expected->MainGraph().Nodes().begin()->OpType() + " " + spec);
      ASSERT_STATUS_OK(SetKvCacheFormat(expected->MainGraph(), spec));

      ONNX_NAMESPACE::ModelProto variant = build()->ToProto();
      KvCacheLayoutConfig cfg;
      ASSERT_STATUS_OK(ParseKvCacheLayoutConfig(spec, {}, /*strict=*/true, cfg));
      bool modified = false;
      ASSERT_STATUS_OK(ApplyKvCacheLayoutToModel(variant, cfg, {"CUDAExecutionProvider"}, modified,
                                                 logging::LoggingManager::DefaultLogger()));
      ASSERT_TRUE(modified);
      const auto actual = contract(variant);
      const auto wanted = contract(expected->ToProto());
      std::vector<std::string> only_variant;
      std::vector<std::string> only_expected;
      std::set_difference(actual.begin(), actual.end(), wanted.begin(), wanted.end(),
                          std::back_inserter(only_variant));
      std::set_difference(wanted.begin(), wanted.end(), actual.begin(), actual.end(),
                          std::back_inserter(only_expected));
      EXPECT_TRUE(only_variant.empty() && only_expected.empty())
          << "only in the variant: " << ::testing::PrintToString(only_variant)
          << "\nonly in the expected model: " << ::testing::PrintToString(only_expected);
    }
  }
}

// KV cache boundaries must be in the main graph: a targeted attention node in an If or Loop subgraph fails a strict
// rewrite before anything changes, and strict=0 leaves the subgraph, and the main-graph caches it captures, unchanged
// while it rewrites the other layers.
TEST(KvCacheLayoutTransformerTest, AttentionInSubgraphsIsLeftUnchanged) {
  for (const char* control_op : {"If", "Loop"}) {
    for (const bool strict : {true, false}) {
      SCOPED_TRACE(std::string(control_op) + (strict ? " strict" : " strict=0"));
      auto model = BuildMultiLayerPagedAttentionModel(2, /*shared_block_table=*/true);
      Graph& g = model->MainGraph();
      AddSubgraphAttention(g, control_op, "past_key_values.1");
      bool modified = false;
      const auto st = ApplyKvLayout(g, {"k8v4", {}, strict}, modified);
      if (strict) {
        ASSERT_FALSE(st.IsOK());
        EXPECT_NE(st.ErrorMessage().find("inside a subgraph"), std::string::npos) << st.ErrorMessage();
        EXPECT_FALSE(modified);
      } else {
        ASSERT_STATUS_OK(st);
        EXPECT_TRUE(modified);
      }
      EXPECT_EQ(g.GetNodeArg("past_key_values.0.key")->TypeAsProto()->tensor_type().elem_type() ==
                    ONNX_NAMESPACE::TensorProto_DataType_BFLOAT16,
                strict);
      for (const char* name : {"past_key_values.1.key", "past_key_values.1.value"}) {
        SCOPED_TRACE(name);
        EXPECT_EQ(g.GetNodeArg(name)->TypeAsProto()->tensor_type().elem_type(),
                  ONNX_NAMESPACE::TensorProto_DataType_BFLOAT16);
      }
      for (const int32_t type : SubgraphKeyCacheTypes(g)) {
        EXPECT_EQ(type, ONNX_NAMESPACE::TensorProto_DataType_BFLOAT16);
      }
    }
  }
}

// A layer format that names only a cache read inside a subgraph is not applied either.
TEST(KvCacheLayoutTransformerTest, LayerFormatForASubgraphCacheIsNotApplied) {
  for (const char* control_op : {"If", "Loop"}) {
    for (const bool strict : {true, false}) {
      SCOPED_TRACE(std::string(control_op) + (strict ? " strict" : " strict=0"));
      auto model = BuildMultiLayerPagedAttentionModel(2, /*shared_block_table=*/true);
      Graph& g = model->MainGraph();
      AddSubgraphAttention(g, control_op, "subgraph_cache");
      bool modified = false;
      const auto st = ApplyKvLayout(g, {"", {{"subgraph_cache.key", "k8v4"}}, strict}, modified);
      if (strict) {
        ASSERT_FALSE(st.IsOK());
        EXPECT_NE(st.ErrorMessage().find("inside a subgraph"), std::string::npos) << st.ErrorMessage();
      } else {
        ASSERT_STATUS_OK(st);
      }
      EXPECT_FALSE(modified);
      for (const char* name : {"subgraph_cache.key", "past_key_values.0.key", "past_key_values.1.key"}) {
        SCOPED_TRACE(name);
        EXPECT_EQ(g.GetNodeArg(name)->TypeAsProto()->tensor_type().elem_type(),
                  ONNX_NAMESPACE::TensorProto_DataType_BFLOAT16);
      }
      const auto types = SubgraphKeyCacheTypes(g);
      EXPECT_EQ(types.size(), std::string_view(control_op) == "If" ? 2u : 1u);
      for (const int32_t type : types) EXPECT_EQ(type, ONNX_NAMESPACE::TensorProto_DataType_BFLOAT16);
    }
  }
}
#endif  // !defined(DISABLE_CONTRIB_OPS)

}  // namespace test
}  // namespace onnxruntime
