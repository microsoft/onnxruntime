// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <random>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

#if defined(USE_CUDA)
#include <cuda_runtime.h>
#include "core/session/IOBinding.h"
#include "core/session/inference_session.h"
#include "test/util/include/default_providers.h"
#include "test/util/include/inference_session_wrapper.h"
#include "test/util/include/test_environment.h"
#endif

#include "core/framework/kv_cache_format.h"
#include "core/graph/model.h"
#include "core/optimizer/kv_cache_format_caps.h"
#include "core/optimizer/kv_cache_layout_transformer.h"
#include "core/session/onnxruntime_session_options_config_keys.h"
#include "test/util/include/asserts.h"
#include "gtest/gtest.h"

namespace onnxruntime {
namespace test {

namespace {

using namespace kv_cache;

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
                                                    bool sparse_paged = false) {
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
  constexpr int64_t kHeads = 16, kKvHeads = 2, kHeadDim = 256, kCapacity = 64;
  std::unordered_map<std::string, int> domain_to_version = {{kOnnxDomain, 19}, {kMSDomain, 1}};
  Model model("dsa_kv_layout_test", false, ModelMetaData(), PathString(), IOnnxRuntimeOpSchemaRegistryList(),
              domain_to_version, std::vector<ONNX_NAMESPACE::FunctionProto>(),
              logging::LoggingManager::DefaultLogger());
  Graph& g = model.MainGraph();
  const int32_t bf16 = ONNX_NAMESPACE::TensorProto_DataType_BFLOAT16;
  const int32_t i32 = ONNX_NAMESPACE::TensorProto_DataType_INT32;
  auto q_tp = MakeTp(bf16, {1, -1, kHeads * kHeadDim}, {"", "seq", ""});
  auto kv_tp = MakeTp(bf16, {1, -1, kKvHeads * kHeadDim}, {"", "seq", ""});
  auto cache_tp = MakeTp(bf16, {1, kKvHeads, kCapacity, kHeadDim});
  auto sel_tp = MakeTp(i32, {-1, 8}, {"rows", ""});
  auto cnt_tp = MakeTp(i32, {-1}, {"rows"});
  auto one_tp = MakeTp(i32, {1});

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

  Node& node = g.AddNode("dsa_0", "DynamicSparseAttention", "",
                         {&q, &k, &v, &kc, &vc, &empty, &empty, &sel, &cnt, &seqlens, &total},
                         {&out, &kc_out, &vc_out}, nullptr, kMSDomain);
  node.AddAttribute("num_heads", kHeads);
  node.AddAttribute("kv_num_heads", kKvHeads);
  g.SetInputs({&q, &k, &v, &kc, &vc, &sel, &cnt, &seqlens, &total});
  g.SetOutputs({&out, &kc_out, &vc_out});
  ASSERT_STATUS_OK(g.Resolve());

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
    if (sparse) {
      ASSERT_GT(attn->InputDefs().size(), 26U);
      EXPECT_EQ(attn->InputDefs()[26]->Name(), "host_block_version");
    }
  }
}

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

const Node* FindOp(const Graph& g, std::string_view op) {
  for (const auto& n : g.Nodes()) {
    if (n.OpType() == op) return &n;
  }
  return nullptr;
}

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
  // k8v4 / nvfp4_g16 presets run on the experimental dynamic-KV kernels; other quantized formats are rejected.
  EXPECT_TRUE(QueryCaps("DynamicSparseAttention", "fp16").supported);
  EXPECT_TRUE(QueryCaps("DynamicSparseAttention", "linear;elem=int8;scale=channel;st=f32").supported);
  for (const char* spec : {"k8v4", "nvfp4_g16"}) {
    SCOPED_TRACE(spec);
    const auto r = QueryCaps("DynamicSparseAttention", spec);
    ASSERT_TRUE(r.supported) << r.reason;
    EXPECT_EQ(r.quality, KvFormatQuality::kExperimental);
    EXPECT_FALSE(QueryCaps("DynamicSparseAttention", spec, false, kDataTypeFloat16, 96).supported);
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
                              "int4_token"}) {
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
                           "linear;elem=fp8e4m3;scale=row;st=f16"}) {
    SCOPED_TRACE(spec);
    KvFormat f;
    EXPECT_FALSE(ParseKvFormat(spec, f, err));
  }
  KvFormat f;
  EXPECT_FALSE(ParseKvFormat("int8", f, err, "per_token"));  // renamed to per_token_head
  KvCacheFormatPair pair;
  EXPECT_FALSE(ParseKvFormatPair("k=fp16|v=fp16|window=64,1024,768,kv,int8", pair, err));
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
}

#if defined(USE_CUDA)

namespace {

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
      case kDataTypeFloat8E4M3FN:
        return DataTypeImpl::GetType<Float8E4M3FN>();
      default:
        return DataTypeImpl::GetType<float>();
    }
  };

  for (const auto& c : cases) {
    SCOPED_TRACE(c.name);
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
      max_err = std::max(max_err, std::fabs(decode_out[i] - expected));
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
      max_err = std::max(max_err, std::fabs(out_bf[i].ToFloat() - ref[32 * kNumHeads * kHeadDim + i]));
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

// Quantized formats with side planes + host tiering (the side planes must be tiered too), and the
// stage-overflow contract: the step's output is NaN and the next Run reports the error.
TEST(PagedAttentionKvFormatCudaTest, TieredQuantizedStreamingAndStageOverflow) {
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
      case kDataTypeFloat8E4M3FN:
        return DataTypeImpl::GetType<Float8E4M3FN>();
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

  for (const char* preset : {"int8_g64", "k8v4"}) {
    SCOPED_TRACE(preset);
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

    // 2) Decode token 32 with the prefix on the host tier.
    for (const char* mode : {"staged", "zero_copy", "overflow"}) {
      SCOPED_TRACE(mode);
      const bool overflow = std::string_view(mode) == "overflow";
      SessionOptions so;
      ASSERT_STATUS_OK(so.config_options.AddConfigEntry(kOrtSessionOptionsKvCachePreset, preset));
      ASSERT_STATUS_OK(so.config_options.AddConfigEntry(kOrtSessionOptionsKvCacheStreamedInputs, "past_key_values.0.key"));
      ASSERT_STATUS_OK(so.config_options.AddConfigEntry(kOrtSessionOptionsKvCacheDenseMode,
                                                        overflow ? "staged" : mode));
      if (overflow) {
        const size_t one_block = block_bytes(0) + block_bytes(1) + block_bytes(2) + block_bytes(3);
        ASSERT_STATUS_OK(so.config_options.AddConfigEntry(kOrtSessionOptionsKvCacheStageBytes,
                                                          std::to_string(one_block).c_str()));
      }
      InferenceSessionWrapper sess{so, GetEnvironment()};
      ASSERT_STATUS_OK(sess.RegisterExecutionProvider(DefaultCudaExecutionProvider()));
      ASSERT_STATUS_OK(sess.Load(model_bytes.data(), static_cast<int>(model_bytes.size())));
      ASSERT_STATUS_OK(sess.Initialize());

      constexpr int64_t kDevBlocks = 2;
      void* dev[4] = {};
      std::unique_ptr<IOBinding> io;
      ASSERT_STATUS_OK(sess.NewIOBinding(&io));
      for (int t = 0; t < 4; ++t) {
        ASSERT_EQ(cudaMalloc(&dev[t], kDevBlocks * block_bytes(t)), cudaSuccess);
        ASSERT_EQ(cudaMemset(dev[t], 0, kDevBlocks * block_bytes(t)), cudaSuccess);
        auto ov = MakeGpuOrtValue({kDevBlocks, kBlockSize, kKvHeads, extent(t)}, ml_dt(dtype(t)), dev[t]);
        ASSERT_STATUS_OK(io->BindInput(in_names[t], ov));
        ASSERT_STATUS_OK(io->BindOutput(out_names[t], ov));
        ASSERT_STATUS_OK(io->BindInput(std::string(in_names[t]) + "_host",
                                       MakeGpuOrtValue({kHostBlocks, kBlockSize, kKvHeads, extent(t)},
                                                       ml_dt(dtype(t)), host_d[t])));
      }
      void* q_d = upload(q_f32, 32 * kNumHeads * kHeadDim, kNumHeads * kHeadDim);
      void* k_d = upload(k_f32, 32 * kKvHeads * kHeadDim, kKvHeads * kHeadDim);
      void* v_d = upload(v_f32, 32 * kKvHeads * kHeadDim, kKvHeads * kHeadDim);
      void* cu_d = upload_i32({0, 1});
      void* past_d = upload_i32({32});
      void* bt_d = upload_i32({static_cast<int32_t>(kDevBlocks), static_cast<int32_t>(kDevBlocks + 1), 0, -1});
      void* out_d = nullptr;
      ASSERT_EQ(cudaMalloc(&out_d, kNumHeads * kHeadDim * 2), cudaSuccess);
      ASSERT_STATUS_OK(io->BindInput("q", MakeGpuOrtValue({1, kNumHeads * kHeadDim}, ml_dt(0), q_d)));
      ASSERT_STATUS_OK(io->BindInput("k", MakeGpuOrtValue({1, kKvHeads * kHeadDim}, ml_dt(0), k_d)));
      ASSERT_STATUS_OK(io->BindInput("v", MakeGpuOrtValue({1, kKvHeads * kHeadDim}, ml_dt(0), v_d)));
      ASSERT_STATUS_OK(io->BindInput("cumulative_seqlens_q", MakeGpuOrtValue({2}, DataTypeImpl::GetType<int32_t>(), cu_d)));
      ASSERT_STATUS_OK(io->BindInput("past_seqlens", MakeGpuOrtValue({1}, DataTypeImpl::GetType<int32_t>(), past_d)));
      ASSERT_STATUS_OK(io->BindInput("block_table_tiered", MakeGpuOrtValue({1, 4}, DataTypeImpl::GetType<int32_t>(), bt_d)));
      ASSERT_STATUS_OK(io->BindOutput("out", MakeGpuOrtValue({1, kNumHeads * kHeadDim}, ml_dt(0), out_d)));

      ASSERT_STATUS_OK(sess.Run(*io));
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      std::vector<BFloat16> out_bf(kNumHeads * kHeadDim);
      ASSERT_EQ(cudaMemcpy(out_bf.data(), out_d, out_bf.size() * 2, cudaMemcpyDeviceToHost), cudaSuccess);
      if (overflow) {
        for (const auto& x : out_bf) ASSERT_TRUE(std::isnan(x.ToFloat()));
        const auto st = sess.Run(*io);
        EXPECT_FALSE(st.IsOK());
        EXPECT_NE(st.ErrorMessage().find("staging buffer overflowed"), std::string::npos) << st.ErrorMessage();
      } else {
        float max_err = 0.0f;
        for (size_t i = 0; i < out_bf.size(); ++i) {
          max_err = std::max(max_err, std::fabs(out_bf[i].ToFloat() - ref[32 * kNumHeads * kHeadDim + i]));
        }
        EXPECT_LE(max_err, std::string_view(preset) == "k8v4" ? 0.16f : 0.04f) << "max_abs_err=" << max_err;
      }
      for (void* p : {q_d, k_d, v_d, cu_d, past_d, bt_d, out_d}) cudaFree(p);
      for (void* p : dev) cudaFree(p);
    }
    for (void* p : host_h) cudaFreeHost(p);
  }
}

#endif  // defined(USE_CUDA)

}  // namespace test
}  // namespace onnxruntime
