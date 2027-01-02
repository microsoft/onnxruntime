// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <optional>
#include <random>
#include <sstream>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>

#include "core/common/logging/logging.h"
#include "core/graph/model.h"
#include "core/providers/cuda/cuda_provider_options.h"
#include "core/session/IOBinding.h"
#include "core/session/inference_session.h"
#include "core/session/onnxruntime_session_options_config_keys.h"
#include "gtest/gtest.h"
#include "test/common/cuda_op_test_utils.h"
#include "test/common/tensor_op_test_utils.h"
#include "contrib_ops/cuda/bert/gated_delta_net_plan.h"
#include "test/contrib_ops/gated_delta_net_test_inputs.h"
#include "test/providers/provider_test_utils.h"
#include "test/unittest_util/framework_test_utils.h"
#include "test/unittest_util/test_dynamic_plugin_ep.h"
#include "test/util/include/default_providers.h"
#include "test/util/include/scoped_env_vars.h"
#include "test/util/include/test_environment.h"

#ifdef USE_CUDA
#include <cuda_runtime_api.h>
#endif

#ifdef USE_WEBGPU
#include "contrib_ops/webgpu/bert/gated_delta_net.h"
#include "core/providers/webgpu/webgpu_provider_options.h"
#include "test/providers/webgpu/flash_attention_test_utils.h"
#endif

namespace onnxruntime {
namespace test {

#if defined(USE_WEBGPU)
TEST(GatedDeltaNetTest, WebGpuSubgroupCapabilityFallback) {
  using contrib::webgpu::detail::SupportsAppleGdnSubgroups;
  EXPECT_TRUE(SupportsAppleGdnSubgroups("apple", wgpu::BackendType::Metal, 32, 32));
  for (std::string_view vendor : {"intel", "amd", "nvidia", "qualcomm"}) {
    EXPECT_FALSE(SupportsAppleGdnSubgroups(vendor, wgpu::BackendType::Metal, 32, 32));
  }
  EXPECT_FALSE(SupportsAppleGdnSubgroups("apple", wgpu::BackendType::WebGPU, 32, 32));
  EXPECT_FALSE(SupportsAppleGdnSubgroups("apple", wgpu::BackendType::Metal, 16, 32));
}
#endif

namespace {

using gated_delta_net::Geometry;
using gated_delta_net::Inputs;
using gated_delta_net::MakeInputs;

struct Options {
  std::string update_rule = "gated_delta";
  std::string gate_activation = "none";
  std::string beta_activation = "none";
  int qk_l2_norm = 0;
  int state_update_capacity = 0;
  int chunk_size = 0;
  float scale = 0.0f;
  float gate_lower_bound = -5.0f;
  bool gates_in_input_type = false;
};

void VerifyPackedQkvShapeInference(const std::vector<int64_t>& packed_qkv_shape,
                                   const std::vector<int64_t>& expected_output_shape,
                                   const std::string& expected_error = "",
                                   const std::vector<int64_t>& initial_state_shape = {2, 48, 128, 128},
                                   bool ragged = false) {
  std::unordered_map<std::string, int> domain_to_version = {{kMSDomain, 1}};
  Model model("gated_delta_net_packed_qkv", false, ModelMetaData(), PathString(),
              IOnnxRuntimeOpSchemaRegistryList(), domain_to_version, {},
              DefaultLoggingManager().DefaultLogger());
  auto& graph = model.MainGraph();

  ONNX_NAMESPACE::TypeProto packed_qkv_type;
  packed_qkv_type.mutable_tensor_type()->set_elem_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT16);
  for (int64_t dim : packed_qkv_shape) {
    auto* dimension = packed_qkv_type.mutable_tensor_type()->mutable_shape()->add_dim();
    if (dim >= 0) dimension->set_dim_value(dim);
  }
  ONNX_NAMESPACE::TypeProto state_type;
  state_type.mutable_tensor_type()->set_elem_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT);
  for (int64_t dim : initial_state_shape) {
    auto* dimension = state_type.mutable_tensor_type()->mutable_shape()->add_dim();
    if (dim >= 0) dimension->set_dim_value(dim);
  }
  ONNX_NAMESPACE::TypeProto cu_seqlens_type;
  cu_seqlens_type.mutable_tensor_type()->set_elem_type(ONNX_NAMESPACE::TensorProto_DataType_INT32);
  cu_seqlens_type.mutable_tensor_type()->mutable_shape()->add_dim()->set_dim_value(3);

  auto& packed_qkv = graph.GetOrCreateNodeArg("packed_qkv", &packed_qkv_type);
  auto& initial_state = graph.GetOrCreateNodeArg("initial_state", &state_type);
  auto& cu_seqlens = graph.GetOrCreateNodeArg("cu_seqlens", &cu_seqlens_type);
  auto& empty = graph.GetOrCreateNodeArg("", nullptr);
  auto& output = graph.GetOrCreateNodeArg("output", nullptr);
  auto& final_state = graph.GetOrCreateNodeArg("final_state", nullptr);
  graph.AddNode("gdn", "GatedDeltaNet", "packed QKV shape inference",
                {&packed_qkv, &empty, &empty, ragged ? &cu_seqlens : &empty, &empty, &empty, &initial_state},
                {&output, &final_state}, nullptr, kMSDomain);
  graph.SetOutputs({&output, &final_state});

  if (!expected_error.empty()) {
    ASSERT_STATUS_NOT_OK_AND_HAS_SUBSTR(graph.Resolve(), expected_error);
    return;
  }
  ASSERT_STATUS_OK(graph.Resolve());
  ASSERT_EQ(output.Shape()->dim_size(), static_cast<int>(expected_output_shape.size()));
  for (int i = 0; i < output.Shape()->dim_size(); ++i) {
    const int64_t expected_dimension = expected_output_shape[static_cast<size_t>(i)];
    ASSERT_EQ(output.Shape()->dim(i).has_dim_value(), expected_dimension >= 0);
    if (expected_dimension >= 0) {
      EXPECT_EQ(output.Shape()->dim(i).dim_value(), expected_dimension);
    }
  }
  ASSERT_EQ(final_state.Shape()->dim_size(), state_type.tensor_type().shape().dim_size());
  for (int i = 0; i < final_state.Shape()->dim_size(); ++i) {
    const auto& expected_dimension = state_type.tensor_type().shape().dim(i);
    ASSERT_EQ(final_state.Shape()->dim(i).has_dim_value(), expected_dimension.has_dim_value());
    if (expected_dimension.has_dim_value()) {
      EXPECT_EQ(final_state.Shape()->dim(i).dim_value(), expected_dimension.dim_value());
    }
  }
}

TEST(GatedDeltaNetShapeInferenceTest, PackedQkv) {
  VerifyPackedQkvShapeInference({6, 10240}, {6, 48, 128});
  VerifyPackedQkvShapeInference({2, 5, 10240}, {2, 5, 48, 128});
}

TEST(GatedDeltaNetShapeInferenceTest, PackedQkvRejectsNonDivisibleUniformBatch) {
  VerifyPackedQkvShapeInference({5, 10240}, {}, "must be divisible by batch");
}

TEST(GatedDeltaNetShapeInferenceTest, PackedQkvSymbolicAndRaggedShapes) {
  VerifyPackedQkvShapeInference({6, -1}, {6, 48, 128});
  VerifyPackedQkvShapeInference({-1, 10240}, {-1, 48, 128});
  VerifyPackedQkvShapeInference({6, 10240}, {6, -1, 128}, "", {2, -1, 128, 128});
  VerifyPackedQkvShapeInference({5, 10240}, {5, 48, 128}, "", {2, 48, 128, 128}, true);
}

TEST(GatedDeltaNetShapeInferenceTest, PackedQkvRejectsInvalidDimensions) {
  VerifyPackedQkvShapeInference({6, 10241}, {}, "packed QKV last dimension");
  VerifyPackedQkvShapeInference({6, 6144}, {}, "packed QKV last dimension");
  VerifyPackedQkvShapeInference({6, 7936}, {}, "must be a positive multiple");
  VerifyPackedQkvShapeInference({6, 10240}, {}, "head counts and head sizes must be positive", {2, 48, 128, 0});
  VerifyPackedQkvShapeInference({6, 10240}, {}, "dimensions overflow int64",
                                {2, std::numeric_limits<int64_t>::max(), 128, 128});
}

TEST(GatedDeltaNetShapeInferenceTest, ShortOptionalInputList) {
  std::unordered_map<std::string, int> domain_to_version = {{kMSDomain, 1}};
  Model model("gated_delta_net_short_inputs", false, ModelMetaData(), PathString(),
              IOnnxRuntimeOpSchemaRegistryList(), domain_to_version, {},
              DefaultLoggingManager().DefaultLogger());
  auto& graph = model.MainGraph();
  ONNX_NAMESPACE::TypeProto query_type;
  query_type.mutable_tensor_type()->set_elem_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT16);
  query_type.mutable_tensor_type()->mutable_shape()->add_dim()->set_dim_value(5);
  query_type.mutable_tensor_type()->mutable_shape()->add_dim()->set_dim_value(10240);
  auto& query = graph.GetOrCreateNodeArg("query", &query_type);
  auto& output = graph.GetOrCreateNodeArg("output", nullptr);
  graph.AddNode("gdn", "GatedDeltaNet", "short packed QKV inputs",
                {&query}, {&output}, nullptr, kMSDomain);
  graph.SetOutputs({&output});

  ASSERT_STATUS_NOT_OK_AND_HAS_SUBSTR(graph.Resolve(), "initial_state is required for packed QKV");
}

TEST(GatedDeltaNetShapeInferenceTest, UnknownQueryShapeRequiresPairedKeyValue) {
  for (bool key_only : {true, false}) {
    std::unordered_map<std::string, int> domain_to_version = {{kMSDomain, 1}};
    Model model("gated_delta_net_unpaired_inputs", false, ModelMetaData(), PathString(),
                IOnnxRuntimeOpSchemaRegistryList(), domain_to_version, {},
                DefaultLoggingManager().DefaultLogger());
    auto& graph = model.MainGraph();
    ONNX_NAMESPACE::TypeProto input_type;
    input_type.mutable_tensor_type()->set_elem_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT16);
    auto& query = graph.GetOrCreateNodeArg("query", &input_type);
    auto& supplied = graph.GetOrCreateNodeArg("supplied", &input_type);
    auto& empty = graph.GetOrCreateNodeArg("", nullptr);
    auto& output = graph.GetOrCreateNodeArg("output", nullptr);
    graph.AddNode("gdn", "GatedDeltaNet", "unpaired key or value",
                  key_only ? std::vector<NodeArg*>{&query, &supplied}
                           : std::vector<NodeArg*>{&query, &empty, &supplied},
                  {&output}, nullptr, kMSDomain);
    graph.SetOutputs({&output});

    ASSERT_STATUS_NOT_OK_AND_HAS_SUBSTR(graph.Resolve(), "key and value must both be present");
  }
}

TEST(GatedDeltaNetShapeInferenceTest, StateUpdateWithUnknownRankDecay) {
  for (int64_t capacity : {int64_t{0}, int64_t{4}}) {
    std::unordered_map<std::string, int> domain_to_version = {{kMSDomain, 1}};
    Model model("gated_delta_net_unknown_decay_rank", false, ModelMetaData(), PathString(),
                IOnnxRuntimeOpSchemaRegistryList(), domain_to_version, {},
                DefaultLoggingManager().DefaultLogger());
    auto& graph = model.MainGraph();

    auto make_type = [](int elem_type, std::initializer_list<int64_t> dims) {
      ONNX_NAMESPACE::TypeProto t;
      t.mutable_tensor_type()->set_elem_type(elem_type);
      for (int64_t d : dims) {
        t.mutable_tensor_type()->mutable_shape()->add_dim()->set_dim_value(d);
      }
      return t;
    };
    auto q_type = make_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT16, {2, 5, 4, 32});
    auto v_type = make_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT16, {2, 5, 4, 32});
    ONNX_NAMESPACE::TypeProto decay_unshaped_type;
    decay_unshaped_type.mutable_tensor_type()->set_elem_type(
        ONNX_NAMESPACE::TensorProto_DataType_FLOAT);
    auto beta_type = make_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT, {2, 5, 4});

    auto& query = graph.GetOrCreateNodeArg("query", &q_type);
    auto& key = graph.GetOrCreateNodeArg("key", &q_type);
    auto& value = graph.GetOrCreateNodeArg("value", &v_type);
    auto& empty = graph.GetOrCreateNodeArg("", nullptr);
    auto& decay = graph.GetOrCreateNodeArg("decay", &decay_unshaped_type);
    auto& beta = graph.GetOrCreateNodeArg("beta", &beta_type);
    auto& output = graph.GetOrCreateNodeArg("output", nullptr);
    auto& final_state = graph.GetOrCreateNodeArg("final_state", nullptr);
    auto& state_update = graph.GetOrCreateNodeArg("state_update", nullptr);
    auto& node = graph.AddNode("gdn", "GatedDeltaNet", "unknown rank decay",
                               {&query, &key, &value, &empty, &decay, &beta},
                               {&output, &final_state, &state_update}, nullptr, kMSDomain);
    node.AddAttribute("state_update_capacity", capacity);
    graph.SetOutputs({&output, &state_update});
    ASSERT_STATUS_OK(graph.Resolve());
    ASSERT_NE(state_update.Shape(), nullptr);
    ASSERT_EQ(state_update.Shape()->dim_size(), 2);
    EXPECT_EQ(state_update.Shape()->dim(0).dim_value(), 2);
    if (capacity == 0) {
      ASSERT_TRUE(state_update.Shape()->dim(1).has_dim_value());
      EXPECT_EQ(state_update.Shape()->dim(1).dim_value(), 0);
    } else {
      EXPECT_FALSE(state_update.Shape()->dim(1).has_dim_value());
    }
  }
}

float SoftPlus(float x) { return x > 20.0f ? x : std::log1p(std::exp(x)); }
float Sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }

// float64 sequential reference. State is V-major [B, Hv, V, K] on the boundary and
// [K][V] internally, matching the operator contract.
void Reference(const Geometry& g, const Options& o, const Inputs& in, std::vector<float>* out,
               std::vector<float>* final_state, std::vector<float>* state_update = nullptr) {
  const bool gated = o.update_rule == "gated" || o.update_rule == "gated_delta";
  const bool delta = o.update_rule == "delta" || o.update_rule == "gated_delta";
  const float scale = o.scale != 0.0f ? o.scale : 1.0f / std::sqrt(static_cast<float>(g.dk));
  const int out_heads = std::max(g.hq, g.hv);

  out->assign(static_cast<size_t>(g.total_tokens) * out_heads * g.dv, 0.0f);
  final_state->assign(static_cast<size_t>(g.batch) * g.hv * g.dv * g.dk, 0.0f);
  const int64_t decay_elements = static_cast<int64_t>(o.state_update_capacity) * g.hv;
  const int64_t key_elements = static_cast<int64_t>(o.state_update_capacity) * g.hq * g.dk;
  const int64_t row_width = decay_elements + key_elements +
                            static_cast<int64_t>(o.state_update_capacity) * g.hv * g.dv;
  if (state_update != nullptr) {
    state_update->assign(static_cast<size_t>(g.batch) * row_width, 0.0f);
  }

  std::vector<int32_t> cu = in.cu_seqlens;
  if (cu.empty()) {
    cu.resize(g.batch + 1);
    for (int b = 0; b <= g.batch; ++b) cu[b] = b * (g.total_tokens / g.batch);
  }

  for (int b = 0; b < g.batch; ++b) {
    for (int hv = 0; hv < g.hv; ++hv) {
      const int hq = hv * g.hq / g.hv;
      std::vector<double> S(static_cast<size_t>(g.dk) * g.dv, 0.0);
      if (!in.state0.empty()) {
        for (int r = 0; r < g.dk; ++r) {
          for (int c = 0; c < g.dv; ++c) {
            const size_t si = ((static_cast<size_t>(b) * g.hv + hv) * g.dv + c) * g.dk + r;
            S[static_cast<size_t>(r) * g.dv + c] = in.state0[si];
          }
        }
      }
      for (int t = cu[b]; t < cu[b + 1]; ++t) {
        const int local_token = t - cu[b];
        std::vector<double> qv(g.dk), kv(g.dk);
        for (int i = 0; i < g.dk; ++i) {
          const float q = in.q[(static_cast<size_t>(t) * g.hq + hq) * g.dk + i];
          const float k = in.k[(static_cast<size_t>(t) * g.hq + hq) * g.dk + i];
          qv[i] = q;
          kv[i] = k;
        }
        if (o.qk_l2_norm) {
          double nq = 0.0, nk = 0.0;
          for (int i = 0; i < g.dk; ++i) {
            nq += qv[i] * qv[i];
            nk += kv[i] * kv[i];
          }
          const double l2_eps =
              (o.gate_activation == "sigmoid" || o.gate_activation == "kda") ? 1e-6 : 1e-12;
          nq = 1.0 / std::sqrt(nq + l2_eps);
          nk = 1.0 / std::sqrt(nk + l2_eps);
          for (int i = 0; i < g.dk; ++i) {
            qv[i] *= nq;
            kv[i] *= nk;
          }
        }

        const size_t gi = static_cast<size_t>(t) * g.hv + hv;
        double decay = 1.0;
        if (gated) {
          float raw = in.decay[gi];
          if ((o.gate_activation == "softplus" || o.gate_activation == "qwen")) {
            raw = -std::exp(in.a_log[hv]) * SoftPlus(raw + in.dt_bias[hv]);
          } else if (o.gate_activation == "sigmoid" || o.gate_activation == "kda") {
            raw = o.gate_lower_bound * Sigmoid(std::exp(in.a_log[hv]) * (raw + in.dt_bias[hv]));
          }
          decay = std::exp(static_cast<double>(raw));
        }
        double beta = 1.0;
        if (delta && !in.beta.empty()) {
          float raw = in.beta[gi];
          if (o.beta_activation == "sigmoid") {
            raw = Sigmoid(raw);
          }
          beta = raw;
        }

        for (auto& s : S) s *= decay;

        std::vector<double> delta_v(g.dv);
        for (int c = 0; c < g.dv; ++c) {
          double acc = 0.0;
          if (delta) {
            for (int r = 0; r < g.dk; ++r) acc += S[static_cast<size_t>(r) * g.dv + c] * kv[r];
          }
          const double vv = in.v[(static_cast<size_t>(t) * g.hv + hv) * g.dv + c];
          delta_v[c] = beta * (vv - acc);
        }
        const int capture_count = in.capture_count.empty()
                                      ? 0
                                      : std::clamp(in.capture_count[b], 0,
                                                   std::min(o.state_update_capacity, cu[b + 1] - cu[b]));
        if (state_update != nullptr && local_token < capture_count) {
          const int64_t row_base = static_cast<int64_t>(b) * row_width;
          (*state_update)[row_base + static_cast<int64_t>(local_token) * g.hv + hv] =
              static_cast<float>(decay);
          const int first_value_head_for_query = hq * g.hv / g.hq;
          if (hv == first_value_head_for_query) {
            for (int r = 0; r < g.dk; ++r) {
              (*state_update)[row_base + decay_elements +
                              (static_cast<int64_t>(local_token) * g.hq + hq) * g.dk + r] =
                  static_cast<float>(kv[r]);
            }
          }
          for (int c = 0; c < g.dv; ++c) {
            (*state_update)[row_base + decay_elements + key_elements +
                            (static_cast<int64_t>(local_token) * g.hv + hv) * g.dv + c] =
                static_cast<float>(delta_v[c]);
          }
        }
        for (int r = 0; r < g.dk; ++r) {
          for (int c = 0; c < g.dv; ++c) {
            S[static_cast<size_t>(r) * g.dv + c] += kv[r] * delta_v[c];
          }
        }
        for (int c = 0; c < g.dv; ++c) {
          double acc = 0.0;
          for (int r = 0; r < g.dk; ++r) acc += S[static_cast<size_t>(r) * g.dv + c] * qv[r];
          (*out)[(static_cast<size_t>(t) * out_heads + hv) * g.dv + c] =
              static_cast<float>(scale * acc);
        }
      }
      for (int r = 0; r < g.dk; ++r) {
        for (int c = 0; c < g.dv; ++c) {
          const size_t si = ((static_cast<size_t>(b) * g.hv + hv) * g.dv + c) * g.dk + r;
          (*final_state)[si] = static_cast<float>(S[static_cast<size_t>(r) * g.dv + c]);
        }
      }
    }
  }
}

void AddCommonAttrs(OpTester& t, const Options& o) {
  t.AddAttribute("update_rule", o.update_rule);
  t.AddAttribute("gate_activation", o.gate_activation);
  t.AddAttribute("beta_activation", o.beta_activation);
  t.AddAttribute("qk_l2_norm", static_cast<int64_t>(o.qk_l2_norm));
  if (o.state_update_capacity > 0) {
    t.AddAttribute("state_update_capacity", static_cast<int64_t>(o.state_update_capacity));
  }
  if (o.chunk_size > 0) t.AddAttribute("chunk_size", static_cast<int64_t>(o.chunk_size));
  if (o.scale != 0.0f) t.AddAttribute("scale", o.scale);
  if (o.gate_lower_bound != -5.0f) t.AddAttribute("gate_lower_bound", o.gate_lower_bound);
}

template <typename T>
std::vector<T> ToTensorType(const std::vector<float>& data) {
  if constexpr (std::is_same_v<T, MLFloat16>) {
    return ToFloat16(data);
  } else if constexpr (std::is_same_v<T, BFloat16>) {
    return ToBFloat16(data);
  } else {
    return data;
  }
}

// Snaps floats to the grid of the operator's input type, so the reference sees the exact values
// the kernel reads. Without it the tolerance has to absorb input rounding and stops measuring the
// kernel: bfloat16 needs 4e-2 against unrounded inputs where 6e-3 suffices against rounded ones.
template <typename T>
std::vector<float> RoundToTensorType(const std::vector<float>& data) {
  if constexpr (std::is_same_v<T, float>) {
    return data;
  } else {
    const std::vector<T> narrowed = ToTensorType<T>(data);
    std::vector<float> rounded(data.size());
    for (size_t i = 0; i < data.size(); ++i) rounded[i] = narrowed[i].ToFloat();
    return rounded;
  }
}

// Runs the operator and compares against the float64 reference.
// With rank4 the leading token axis is spelled [batch, sequence] instead of [total_tokens];
// the buffers are byte-identical, only the declared shapes differ.
#if defined(USE_WEBGPU) && !defined(ORT_USE_EP_API_ADAPTERS)
bool SupportsSingleSubgroupTrace(const IExecutionProvider& ep) {
  const auto& context = GetWebGpuTestContext(ep);
  const auto& adapter = context.AdapterInfo();
  return contrib::webgpu::detail::SupportsAppleGdnSubgroups(
             adapter.vendor, adapter.backendType, adapter.subgroupMinSize, adapter.subgroupMaxSize) &&
         context.DeviceHasFeature(wgpu::FeatureName::Subgroups);
}

void CheckSingleSubgroupTrace(const FlashAttentionProgramTrace& trace, bool expected) {
  if (expected) {
    trace.Check({"GatedDeltaNetSingleSubgroup"}, "GatedDeltaNetCopy");
  } else {
    trace.Check({}, "GatedDeltaNetSingleSubgroup");
  }
}
#endif

template <typename T>
void RunTypedCase(const Geometry& g, const Options& o, const Inputs& in_raw, float out_tol,
                  float state_tol, bool rank4 = false, std::vector<OrtValue>* fetches = nullptr,
                  bool use_webgpu = false, bool omit_final_state = false,
                  [[maybe_unused]] const ConfigOptions* webgpu_config = nullptr,
                  [[maybe_unused]] uint64_t test_max_storage_buffer_binding_size = 0,
                  bool packed_qkv = false,
                  [[maybe_unused]] std::optional<bool> expect_chunkwise_on_apple = std::nullopt,
                  [[maybe_unused]] std::optional<bool> expect_single_subgroup = std::nullopt) {
  Inputs in = in_raw;
  in.q = RoundToTensorType<T>(in_raw.q);
  in.k = RoundToTensorType<T>(in_raw.k);
  in.v = RoundToTensorType<T>(in_raw.v);
  if (o.gates_in_input_type) {
    in.decay = RoundToTensorType<T>(in_raw.decay);
    in.beta = RoundToTensorType<T>(in_raw.beta);
  }

  std::vector<float> ref_out, ref_state, ref_state_update;
  Reference(g, o, in, &ref_out, &ref_state, use_webgpu ? &ref_state_update : nullptr);

  std::unique_ptr<IExecutionProvider> webgpu_ep;
  if (use_webgpu) {
#ifdef USE_WEBGPU
    if (test_max_storage_buffer_binding_size != 0) {
      WebGpuExecutionProviderTestOptions test_options{};
      test_options.max_storage_buffer_binding_size = test_max_storage_buffer_binding_size;
      webgpu_ep = webgpu_config != nullptr
                      ? WebGpuExecutionProviderWithTestOptions(*webgpu_config, test_options)
                      : WebGpuExecutionProviderWithTestOptions(test_options);
    } else {
      webgpu_ep = webgpu_config != nullptr ? WebGpuExecutionProviderWithOptions(*webgpu_config)
                                           : DefaultWebGpuExecutionProvider();
    }
#else
    webgpu_ep = DefaultWebGpuExecutionProvider();
#endif
    if (webgpu_ep == nullptr) {
      GTEST_SKIP() << "WebGPU execution provider is not available";
    }
  }

  OpTester test("GatedDeltaNet", 1, onnxruntime::kMSDomain);
  AddCommonAttrs(test, o);

  const int out_heads = std::max(g.hq, g.hv);
  // Leading token axes shared by q/k/v, decay, beta and the output.
  std::vector<int64_t> lead{g.total_tokens};
  if (rank4) lead = {g.batch, g.total_tokens / g.batch};
  auto shaped = [&lead](std::initializer_list<int64_t> tail) {
    std::vector<int64_t> s(lead);
    s.insert(s.end(), tail);
    return s;
  };

  if (packed_qkv) {
    const size_t query_size = static_cast<size_t>(g.hq) * g.dk;
    const size_t key_size = query_size;
    const size_t value_size = static_cast<size_t>(g.hv) * g.dv;
    std::vector<float> packed;
    packed.reserve(static_cast<size_t>(g.total_tokens) * (query_size + key_size + value_size));
    for (int token = 0; token < g.total_tokens; ++token) {
      packed.insert(packed.end(), in.q.begin() + token * query_size, in.q.begin() + (token + 1) * query_size);
      packed.insert(packed.end(), in.k.begin() + token * key_size, in.k.begin() + (token + 1) * key_size);
      packed.insert(packed.end(), in.v.begin() + token * value_size, in.v.begin() + (token + 1) * value_size);
    }
    test.AddInput<T>("query", shaped({static_cast<int64_t>(query_size + key_size + value_size)}),
                     ToTensorType<T>(packed));
    test.AddOptionalInputEdge<T>();
    test.AddOptionalInputEdge<T>();
  } else {
    test.AddInput<T>("query", shaped({g.hq, g.dk}), ToTensorType<T>(in.q));
    test.AddInput<T>("key", shaped({g.hq, g.dk}), ToTensorType<T>(in.k));
    test.AddInput<T>("value", shaped({g.hv, g.dv}), ToTensorType<T>(in.v));
  }
  if (in.cu_seqlens.empty()) {
    test.AddOptionalInputEdge<int32_t>();
  } else {
    test.AddInput<int32_t>("cu_seqlens", {static_cast<int64_t>(in.cu_seqlens.size())},
                           in.cu_seqlens);
  }
  const bool needs_decay =
      o.update_rule == "gated" || o.update_rule == "gated_delta";
  const bool needs_beta =
      o.update_rule == "delta" || o.update_rule == "gated_delta";
  if (needs_decay) {
    if (o.gates_in_input_type) {
      test.AddInput<T>("decay", shaped({g.hv}), ToTensorType<T>(in.decay));
    } else {
      test.AddInput<float>("decay", shaped({g.hv}), in.decay);
    }
  } else {
    test.AddOptionalInputEdge<float>();
  }
  if (needs_beta) {
    if (o.gates_in_input_type) {
      test.AddInput<T>("beta", shaped({g.hv}), ToTensorType<T>(in.beta));
    } else {
      test.AddInput<float>("beta", shaped({g.hv}), in.beta);
    }
  } else {
    test.AddOptionalInputEdge<float>();
  }
  if (in.state0.empty()) {
    test.AddOptionalInputEdge<float>();
  } else {
    test.AddInput<float>("initial_state", {g.batch, g.hv, g.dv, g.dk}, in.state0);
  }
  if ((o.gate_activation == "softplus" || o.gate_activation == "qwen" ||
       o.gate_activation == "sigmoid" || o.gate_activation == "kda")) {
    test.AddInput<float>("a_log", {g.hv}, in.a_log);
    test.AddInput<float>("dt_bias", {g.hv}, in.dt_bias);
  } else {
    test.AddOptionalInputEdge<float>();
    test.AddOptionalInputEdge<float>();
  }
  if (o.state_update_capacity > 0) {
    test.AddInput<int32_t>("capture_count", {g.batch}, in.capture_count);
  } else if (!in.state_update_active.empty()) {
    test.AddOptionalInputEdge<int32_t>();
  }
  if (!in.state_update_active.empty()) {
    test.AddInput<int32_t>("state_update_active", {1}, in.state_update_active);
  }

  test.AddOutput<T>("output", shaped({out_heads, g.dv}), ToTensorType<T>(ref_out),
                    false, out_tol, out_tol);
  if (omit_final_state) {
    test.AddOptionalOutputEdge<float>();
  } else {
    test.AddOutput<float>("final_state", {g.batch, g.hv, g.dv, g.dk}, ref_state, false, state_tol,
                          state_tol);
  }
  const bool state_update_enabled = in.state_update_active.empty() || in.state_update_active[0] != 0;
  if (o.state_update_capacity > 0) {
    const int64_t width = static_cast<int64_t>(o.state_update_capacity) *
                          (g.hv + g.hq * g.dk + g.hv * g.dv);
    test.AddOutput<float>("state_update", {g.batch, width},
                          use_webgpu && state_update_enabled
                              ? ref_state_update
                              : std::vector<float>(static_cast<size_t>(g.batch) * width, 0.0f),
                          false, use_webgpu ? state_tol : 1e9f, use_webgpu ? state_tol : 1e9f);
  } else {
    test.AddOutput<float>("state_update", {g.batch, 0}, {});
  }

  if (use_webgpu && o.state_update_capacity > 0 && state_update_enabled) {
    test.SetCustomOutputVerifier([&](const std::vector<OrtValue>& actual_outputs, const std::string&) {
      ASSERT_EQ(actual_outputs.size(), 3u);
      const Tensor& actual_output = actual_outputs[0].Get<Tensor>();
      const Tensor& actual_final_state = actual_outputs[1].Get<Tensor>();
      const Tensor& actual_state_update = actual_outputs[2].Get<Tensor>();
      const int64_t decay_elements = static_cast<int64_t>(o.state_update_capacity) * g.hv;
      const int64_t key_elements = static_cast<int64_t>(o.state_update_capacity) * g.hq * g.dk;
      const int64_t width = decay_elements + key_elements +
                            static_cast<int64_t>(o.state_update_capacity) * g.hv * g.dv;
      ASSERT_EQ(actual_output.Shape(), TensorShape(shaped({out_heads, g.dv})));
      ASSERT_EQ(actual_final_state.Shape(), TensorShape({g.batch, g.hv, g.dv, g.dk}));
      ASSERT_EQ(actual_state_update.Shape(), TensorShape({g.batch, width}));

      const T* actual_output_data = actual_output.Data<T>();
      const std::vector<T> expected_output = ToTensorType<T>(ref_out);
      for (size_t i = 0; i < expected_output.size(); ++i) {
        if constexpr (std::is_same_v<T, float>) {
          EXPECT_NEAR(actual_output_data[i], expected_output[i], out_tol);
        } else {
          EXPECT_NEAR(actual_output_data[i].ToFloat(), expected_output[i].ToFloat(), out_tol);
        }
      }
      const float* actual_final_state_data = actual_final_state.Data<float>();
      for (size_t i = 0; i < ref_state.size(); ++i) {
        EXPECT_NEAR(actual_final_state_data[i], ref_state[i], state_tol);
      }

      const float* actual_data = actual_state_update.Data<float>();
      for (int b = 0; b < g.batch; ++b) {
        const int sequence_length = in.cu_seqlens.empty()
                                        ? g.total_tokens / g.batch
                                        : in.cu_seqlens[b + 1] - in.cu_seqlens[b];
        const int count = std::clamp(in.capture_count[b], 0,
                                     std::min(o.state_update_capacity, sequence_length));
        auto check_range = [&](int64_t offset, int64_t elements) {
          for (int64_t i = 0; i < elements; ++i) {
            const int64_t index = static_cast<int64_t>(b) * width + offset + i;
            EXPECT_NEAR(actual_data[index], ref_state_update[index], state_tol);
          }
        };
        check_range(0, static_cast<int64_t>(count) * g.hv);
        check_range(decay_elements, static_cast<int64_t>(count) * g.hq * g.dk);
        check_range(decay_elements + key_elements, static_cast<int64_t>(count) * g.hv * g.dv);
      }
    });
  }

  std::vector<std::unique_ptr<IExecutionProvider>> eps;
  if (use_webgpu) {
    eps.push_back(std::move(webgpu_ep));
  } else {
    eps.push_back(DefaultCudaExecutionProvider());
  }
#if defined(USE_WEBGPU) && !defined(ORT_USE_EP_API_ADAPTERS)
  if (use_webgpu && expect_single_subgroup.has_value()) {
    const bool expected = *expect_single_subgroup && SupportsSingleSubgroupTrace(*eps.front());
    const FlashAttentionProgramTrace trace{*eps.front()};
    test.Run(OpTester::ExpectResult::kExpectSuccess, "", {}, trace.Options(), &eps);
    CheckSingleSubgroupTrace(trace, expected);
    if (fetches != nullptr) *fetches = test.GetFetches();
    return;
  }
  if (use_webgpu && expect_chunkwise_on_apple.has_value()) {
    // Both routes match the reference, so the profile has to show which one ran.
    const bool is_apple = GetWebGpuTestContext(*eps.front()).AdapterInfo().vendor == std::string_view{"apple"};
    const FlashAttentionProgramTrace trace{*eps.front()};
    test.Run(OpTester::ExpectResult::kExpectSuccess, "", {}, trace.Options(), &eps);
    if (is_apple && *expect_chunkwise_on_apple) {
      trace.Check({"GatedDeltaNetChunkScan"});
    } else {
      trace.Check({}, "GatedDeltaNetChunkScan");
    }
    if (fetches != nullptr) *fetches = test.GetFetches();
    return;
  }
#endif
  test.Run(OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &eps);
  if (fetches != nullptr) *fetches = test.GetFetches();
}

void RunCase(const Geometry& g, const Options& o, const Inputs& in, float out_tol,
             float state_tol, bool rank4 = false, std::vector<OrtValue>* fetches = nullptr,
             bool use_webgpu = false) {
  RunTypedCase<MLFloat16>(g, o, in, out_tol, state_tol, rank4, fetches, use_webgpu);
}

template <typename T>
void TestInputTypeGates() {
  if (!HasCudaEnvironment(800)) {
    GTEST_SKIP() << "CUDA is required for input-type gates";
  }
  for (const int tokens : {1, 2, 9, 65}) {
    const Geometry geometry{tokens, 1, 2, 4, 128, 128};
    Inputs inputs = MakeInputs(geometry, 917 + tokens);
    inputs.decay = RoundToTensorType<T>(inputs.decay);
    inputs.beta = RoundToTensorType<T>(inputs.beta);
    for (const std::string rule : {"gated_delta", "gated", "delta"}) {
      Options options;
      options.update_rule = rule;
      options.gate_activation = rule == "delta" ? "none" : "softplus";
      options.beta_activation = "sigmoid";
      std::vector<OrtValue> reference, narrowed;
      RunTypedCase<T>(geometry, options, inputs, 6e-3f, 2e-3f, true, &reference);
      options.gates_in_input_type = true;
      RunTypedCase<T>(geometry, options, inputs, 6e-3f, 2e-3f, true, &narrowed);
      ASSERT_EQ(reference.size(), narrowed.size());
      for (size_t i = 0; i < reference.size(); ++i) {
        const Tensor& expected = reference[i].Get<Tensor>();
        const Tensor& actual = narrowed[i].Get<Tensor>();
        ASSERT_EQ(expected.Shape(), actual.Shape());
        ASSERT_EQ(expected.SizeInBytes(), actual.SizeInBytes());
        if (expected.SizeInBytes() != 0) {
          EXPECT_EQ(std::memcmp(expected.DataRaw(), actual.DataRaw(), expected.SizeInBytes()), 0)
              << "tokens=" << tokens << " rule=" << rule << " output=" << i;
        }
      }
    }
  }
}

TEST(GatedDeltaNetTest, InputTypeGatesFloat16ExactParity) {
  TestInputTypeGates<MLFloat16>();
}

TEST(GatedDeltaNetTest, InputTypeGatesBFloat16ExactParity) {
  TestInputTypeGates<BFloat16>();
}

TEST(GatedDeltaNetTest, RejectsGateTypeDifferentFromQuery) {
  if (!HasCudaEnvironment(800)) {
    GTEST_SKIP() << "CUDA is required for input-type gates";
  }
  OpTester test("GatedDeltaNet", 1, kMSDomain);
  test.AddInput<MLFloat16>("query", {1, 1, 64}, std::vector<MLFloat16>(64));
  test.AddInput<MLFloat16>("key", {1, 1, 64}, std::vector<MLFloat16>(64));
  test.AddInput<MLFloat16>("value", {1, 1, 64}, std::vector<MLFloat16>(64));
  test.AddOptionalInputEdge<int32_t>();
  test.AddInput<BFloat16>("decay", {1, 1}, {BFloat16(-0.1f)});
  test.AddInput<BFloat16>("beta", {1, 1}, {BFloat16(0.5f)});
  test.AddOutput<MLFloat16>("output", {1, 1, 64}, std::vector<MLFloat16>(64));
  std::vector<std::unique_ptr<IExecutionProvider>> providers;
  providers.push_back(DefaultCudaExecutionProvider());
  test.Run(OpTester::ExpectResult::kExpectFailure,
           "decay and beta must be float or match the query element type", {}, nullptr, &providers);
}

constexpr int kDim = 128;  // the chunked engine is specialised for head_size 128

bool NeedSkipGatedDeltaNetTest() {
  return !HasCudaEnvironment(800);
}

bool NeedSkipGatedDeltaNetSplitTest() {
  if (NeedSkipGatedDeltaNetTest()) return true;

#ifdef USE_CUDA
  int device = 0;
  int max_shared_memory = 0;
  if (cudaGetDevice(&device) != cudaSuccess ||
      cudaDeviceGetAttribute(&max_shared_memory, cudaDevAttrMaxSharedMemoryPerBlockOptin, device) != cudaSuccess) {
    return true;
  }

  namespace gdn = onnxruntime::contrib::cuda::gated_delta_net;
  gdn::Descriptor desc{};
  desc.total_tokens = 64;
  desc.batch = 1;
  desc.num_heads_q = 1;
  desc.num_heads_k = 1;
  desc.num_heads_v = 2;
  desc.head_size_qk = kDim;
  desc.head_size_v = kDim;
  desc.io_type = gdn::IoType::kFloat16;
  desc.preferred_engine = gdn::Engine::kChunkedSplit;
  desc.sm_major = GetCudaArchitecture() / 100;
  // SelectPlan treats SM 12.0 and 12.1 differently, so the prediction must see the minor version as well.
  desc.sm_minor = (GetCudaArchitecture() % 100) / 10;
  return gdn::SelectPlan(desc, static_cast<size_t>(max_shared_memory)).engine !=
         gdn::Engine::kChunkedSplit;
#else
  return true;
#endif
}

bool NeedSkipGatedDeltaNetWebGpuTest() {
  return DefaultWebGpuExecutionProvider() == nullptr;
}

}  // namespace

TEST(GatedDeltaNetWebGpuTest, Rank4AllRulesAndInverseGqa) {
  if (NeedSkipGatedDeltaNetWebGpuTest()) {
    GTEST_SKIP() << "WebGPU execution provider is not available";
  }
  Geometry g{6, 2, 2, 6, 8, 5};  // Hv/Hq == 3
  for (const char* rule : {"linear", "gated", "delta", "gated_delta"}) {
    SCOPED_TRACE(rule);
    Options options;
    options.update_rule = rule;
    options.gate_activation = "softplus";
    options.beta_activation = "sigmoid";
    options.qk_l2_norm = 1;
    RunCase(g, options, MakeInputs(g, 201), 3e-3f, 3e-4f, /*rank4=*/true,
            /*fetches=*/nullptr, /*use_webgpu=*/true);
  }
}

TEST(GatedDeltaNetWebGpuTest, Rank3UniformFloat32) {
  if (NeedSkipGatedDeltaNetWebGpuTest()) {
    GTEST_SKIP() << "WebGPU execution provider is not available";
  }
  Geometry g{8, 2, 1, 3, 7, 4};
  RunTypedCase<float>(g, Options{}, MakeInputs(g, 211), 3e-4f, 3e-4f,
                      /*rank4=*/false, /*fetches=*/nullptr, /*use_webgpu=*/true);
}

TEST(GatedDeltaNetWebGpuTest, RecurrentVectorizedValueIoAndSharedGate) {
  if (NeedSkipGatedDeltaNetWebGpuTest()) {
    GTEST_SKIP() << "WebGPU execution provider is not available";
  }
  Geometry g{7, 2, 1, 2, 8, 8};
  Inputs inputs = MakeInputs(g, 212, /*with_state=*/false);
  inputs.cu_seqlens = {0, 3, 7};
  Options options;
  options.update_rule = "gated";
  options.gate_activation = "softplus";
  RunTypedCase<MLFloat16>(g, options, inputs, 3e-3f, 3e-4f,
                          /*rank4=*/false, /*fetches=*/nullptr, /*use_webgpu=*/true,
                          /*omit_final_state=*/true);
}

TEST(GatedDeltaNetWebGpuTest, ParallelPrefillLinearUniformRank3AndRank4) {
  if (NeedSkipGatedDeltaNetWebGpuTest()) {
    GTEST_SKIP() << "WebGPU execution provider is not available";
  }
  Geometry g{128, 2, 2, 6, 8, 5};
  const Inputs inputs = MakeInputs(g, 213);
  Options options;
  options.update_rule = "linear";
  RunTypedCase<float>(g, options, inputs, 4e-4f, 4e-4f,
                      /*rank4=*/false, /*fetches=*/nullptr, /*use_webgpu=*/true);
  RunTypedCase<float>(g, options, inputs, 4e-4f, 4e-4f,
                      /*rank4=*/true, /*fetches=*/nullptr, /*use_webgpu=*/true);
  RunTypedCase<float>(g, options, inputs, 4e-4f, 4e-4f,
                      /*rank4=*/true, /*fetches=*/nullptr, /*use_webgpu=*/true,
                      /*omit_final_state=*/true);
}

TEST(GatedDeltaNetWebGpuTest, PackedQkvPrefillAndDecode) {
  if (NeedSkipGatedDeltaNetWebGpuTest()) {
    GTEST_SKIP() << "WebGPU execution provider is not available";
  }

  Geometry prefill{128, 2, 2, 6, 8, 5};
  Options prefill_options;
  prefill_options.update_rule = "linear";
  RunTypedCase<float>(prefill, prefill_options, MakeInputs(prefill, 215), 4e-4f, 4e-4f,
                      /*rank4=*/true, /*fetches=*/nullptr, /*use_webgpu=*/true,
                      /*omit_final_state=*/false, /*webgpu_config=*/nullptr,
                      /*test_max_storage_buffer_binding_size=*/0, /*packed_qkv=*/true);

  Geometry decode{2, 2, 2, 6, 8, 5};
  RunTypedCase<float>(decode, Options{}, MakeInputs(decode, 216), 4e-4f, 4e-4f,
                      /*rank4=*/true, /*fetches=*/nullptr, /*use_webgpu=*/true,
                      /*omit_final_state=*/false, /*webgpu_config=*/nullptr,
                      /*test_max_storage_buffer_binding_size=*/0, /*packed_qkv=*/true);
}

#ifdef USE_WEBGPU
TEST(GatedDeltaNetWebGpuTest, PackedQkvAndParamsWithSegmentedBacking) {
  if (NeedSkipGatedDeltaNetWebGpuTest()) {
    GTEST_SKIP() << "WebGPU execution provider is not available";
  }

  constexpr uint64_t max_binding_size = 256;
  constexpr uint32_t max_storage_buffers = 8;
  Geometry g{9, 2, 1, 1, 8, 4};
  Inputs inputs = MakeInputs(g, 228);
  inputs.cu_seqlens = {0, 4, 9};
  Options options;
  options.update_rule = "gated_delta";
  options.gate_activation = "softplus";

  const auto binding_count = [](uint64_t bytes) {
    return (bytes + max_binding_size - 1) / max_binding_size;
  };
  const uint64_t query_bytes = static_cast<uint64_t>(g.total_tokens) * g.hq * g.dk * sizeof(float);
  const uint64_t key_bytes = query_bytes;
  const uint64_t value_bytes = static_cast<uint64_t>(g.total_tokens) * g.hv * g.dv * sizeof(float);
  const uint64_t qkv_binding_count =
      binding_count(query_bytes) + binding_count(key_bytes) + binding_count(value_bytes);
  const uint64_t packed_qkv_binding_count = binding_count(query_bytes + key_bytes + value_bytes);
  constexpr uint64_t dynamic_param_binding_count = 4;
  const uint64_t packed_param_binding_count =
      binding_count(static_cast<uint64_t>(g.total_tokens) * g.hv * 2 * sizeof(float));
  constexpr uint64_t other_binding_count = 4;  // cu_seqlens, state, output, and final state.
  ASSERT_GT(qkv_binding_count + dynamic_param_binding_count + other_binding_count, max_storage_buffers);
  ASSERT_GT(qkv_binding_count + packed_param_binding_count + other_binding_count, max_storage_buffers);
  ASSERT_LE(packed_qkv_binding_count + packed_param_binding_count + other_binding_count, max_storage_buffers);
  ASSERT_GT(query_bytes + key_bytes + value_bytes, max_binding_size);
  const uint64_t key_view_offset = query_bytes / sizeof(float);
  const uint64_t value_view_offset = (query_bytes + key_bytes) / sizeof(float);
  ASSERT_GT(key_view_offset, 0u);
  ASSERT_GT(value_view_offset, key_view_offset);

  ConfigOptions config_options;
  ASSERT_STATUS_OK(config_options.AddConfigEntry(webgpu::options::kMaxStorageBuffersPerShaderStage, "8"));
  RunTypedCase<float>(g, options, inputs, 5e-4f, 5e-4f,
                      /*rank4=*/false, /*fetches=*/nullptr, /*use_webgpu=*/true,
                      /*omit_final_state=*/false, &config_options, max_binding_size);
  options.gates_in_input_type = true;
  RunTypedCase<MLFloat16>(g, options, inputs, 5e-3f, 2e-3f,
                          /*rank4=*/false, /*fetches=*/nullptr, /*use_webgpu=*/true,
                          /*omit_final_state=*/false, &config_options, max_binding_size);
  options.gate_activation = "sigmoid";
  options.gate_lower_bound = -2.25f;
  RunTypedCase<MLFloat16>(g, options, inputs, 5e-3f, 2e-3f,
                          /*rank4=*/false, /*fetches=*/nullptr, /*use_webgpu=*/true,
                          /*omit_final_state=*/false, &config_options, max_binding_size);
}

TEST(GatedDeltaNetWebGpuTest, KdaPackedParamsWithinEightStorageBuffers) {
  if (NeedSkipGatedDeltaNetWebGpuTest()) {
    GTEST_SKIP() << "WebGPU execution provider is not available";
  }

  Geometry g{7, 2, 1, 2, 8, 4};
  std::mt19937 rng(311);
  std::uniform_real_distribution<float> u(-1.0f, 1.0f);
  std::vector<float> q(static_cast<size_t>(g.total_tokens) * g.hq * g.dk);
  std::vector<float> k(static_cast<size_t>(g.total_tokens) * g.hq * g.dk);
  std::vector<float> v(static_cast<size_t>(g.total_tokens) * g.hv * g.dv);
  std::vector<float> decay(static_cast<size_t>(g.total_tokens) * g.hv * g.dk);
  std::vector<float> beta(static_cast<size_t>(g.total_tokens) * g.hv);
  std::vector<float> state0(static_cast<size_t>(g.batch) * g.hv * g.dv * g.dk);
  std::vector<float> a_log(g.hv);
  std::vector<float> dt_bias(static_cast<size_t>(g.hv) * g.dk);
  for (auto& x : q) x = 0.5f * u(rng);
  for (auto& x : k) x = 0.5f * u(rng);
  for (auto& x : v) x = 0.5f * u(rng);
  for (auto& x : decay) x = 0.5f * u(rng) - 1.5f;
  for (auto& x : beta) x = 0.5f * u(rng);
  for (auto& x : state0) x = 0.05f * u(rng);
  for (auto& x : a_log) x = 0.1f * u(rng);
  for (auto& x : dt_bias) x = 0.1f * u(rng);

  q = RoundToTensorType<MLFloat16>(q);
  k = RoundToTensorType<MLFloat16>(k);
  v = RoundToTensorType<MLFloat16>(v);
  decay = RoundToTensorType<MLFloat16>(decay);
  beta = RoundToTensorType<MLFloat16>(beta);

  const std::vector<int32_t> cu_seqlens = {0, 3, 7};
  constexpr float kGateLowerBound = -2.25f;
  const float scale = 1.0f / std::sqrt(static_cast<float>(g.dk));
  std::vector<float> ref_out(static_cast<size_t>(g.total_tokens) * g.hv * g.dv, 0.0f);
  std::vector<float> ref_state(static_cast<size_t>(g.batch) * g.hv * g.dv * g.dk, 0.0f);
  for (int b = 0; b < g.batch; ++b) {
    for (int hv = 0; hv < g.hv; ++hv) {
      const int hq = hv * g.hq / g.hv;
      std::vector<double> S(static_cast<size_t>(g.dk) * g.dv, 0.0);
      for (int r = 0; r < g.dk; ++r) {
        for (int c = 0; c < g.dv; ++c) {
          S[static_cast<size_t>(r) * g.dv + c] =
              state0[((static_cast<size_t>(b) * g.hv + hv) * g.dv + c) * g.dk + r];
        }
      }
      for (int t = cu_seqlens[b]; t < cu_seqlens[b + 1]; ++t) {
        std::vector<double> qv(g.dk), kv(g.dk);
        double nq = 0.0, nk = 0.0;
        for (int i = 0; i < g.dk; ++i) {
          qv[i] = q[(static_cast<size_t>(t) * g.hq + hq) * g.dk + i];
          kv[i] = k[(static_cast<size_t>(t) * g.hq + hq) * g.dk + i];
          nq += qv[i] * qv[i];
          nk += kv[i] * kv[i];
        }
        nq = 1.0 / std::sqrt(nq + 1e-6);
        nk = 1.0 / std::sqrt(nk + 1e-6);
        for (int i = 0; i < g.dk; ++i) {
          qv[i] *= nq;
          kv[i] *= nk;
          const float raw = decay[(static_cast<size_t>(t) * g.hv + hv) * g.dk + i];
          const float bias = dt_bias[static_cast<size_t>(hv) * g.dk + i];
          const double g_val =
              static_cast<double>(kGateLowerBound) * Sigmoid(std::exp(a_log[hv]) * (raw + bias));
          const double exp_g = std::exp(g_val);
          for (int c = 0; c < g.dv; ++c) S[static_cast<size_t>(i) * g.dv + c] *= exp_g;
        }
        const double b_val = Sigmoid(beta[static_cast<size_t>(t) * g.hv + hv]);
        for (int c = 0; c < g.dv; ++c) {
          double acc = 0.0;
          for (int r = 0; r < g.dk; ++r) acc += S[static_cast<size_t>(r) * g.dv + c] * kv[r];
          const double vv = v[(static_cast<size_t>(t) * g.hv + hv) * g.dv + c];
          const double delta_v = b_val * (vv - acc);
          double o_acc = 0.0;
          for (int r = 0; r < g.dk; ++r) {
            S[static_cast<size_t>(r) * g.dv + c] += kv[r] * delta_v;
            o_acc += S[static_cast<size_t>(r) * g.dv + c] * qv[r];
          }
          ref_out[(static_cast<size_t>(t) * g.hv + hv) * g.dv + c] =
              static_cast<float>(scale * o_acc);
        }
      }
      for (int r = 0; r < g.dk; ++r) {
        for (int c = 0; c < g.dv; ++c) {
          ref_state[((static_cast<size_t>(b) * g.hv + hv) * g.dv + c) * g.dk + r] =
              static_cast<float>(S[static_cast<size_t>(r) * g.dv + c]);
        }
      }
    }
  }

  for (bool packed_qkv : {false, true}) {
    for (bool fp16_gates : {false, true}) {
      SCOPED_TRACE(MakeString("packed_qkv=", packed_qkv, " fp16_gates=", fp16_gates));
      ConfigOptions config_options;
      ASSERT_STATUS_OK(
          config_options.AddConfigEntry(webgpu::options::kMaxStorageBuffersPerShaderStage, "8"));
      auto webgpu_ep = WebGpuExecutionProviderWithOptions(config_options);
      ASSERT_NE(webgpu_ep, nullptr);

      OpTester test("GatedDeltaNet", 1, onnxruntime::kMSDomain);
      test.AddAttribute("update_rule", std::string("gated_delta"));
      test.AddAttribute("gate_activation", std::string("sigmoid"));
      test.AddAttribute("beta_activation", std::string("sigmoid"));
      test.AddAttribute("qk_l2_norm", static_cast<int64_t>(1));
      test.AddAttribute("gate_lower_bound", kGateLowerBound);
      if (packed_qkv) {
        const size_t q_sz = static_cast<size_t>(g.hq) * g.dk;
        const size_t v_sz = static_cast<size_t>(g.hv) * g.dv;
        std::vector<float> packed;
        for (int t = 0; t < g.total_tokens; ++t) {
          packed.insert(packed.end(), q.begin() + t * q_sz, q.begin() + (t + 1) * q_sz);
          packed.insert(packed.end(), k.begin() + t * q_sz, k.begin() + (t + 1) * q_sz);
          packed.insert(packed.end(), v.begin() + t * v_sz, v.begin() + (t + 1) * v_sz);
        }
        test.AddInput<MLFloat16>("query", {g.total_tokens, static_cast<int64_t>(2 * q_sz + v_sz)},
                                 ToFloat16(packed));
        test.AddOptionalInputEdge<MLFloat16>();
        test.AddOptionalInputEdge<MLFloat16>();
      } else {
        test.AddInput<MLFloat16>("query", {g.total_tokens, g.hq, g.dk}, ToFloat16(q));
        test.AddInput<MLFloat16>("key", {g.total_tokens, g.hq, g.dk}, ToFloat16(k));
        test.AddInput<MLFloat16>("value", {g.total_tokens, g.hv, g.dv}, ToFloat16(v));
      }
      test.AddInput<int32_t>("cu_seqlens", {static_cast<int64_t>(cu_seqlens.size())}, cu_seqlens);
      if (fp16_gates) {
        test.AddInput<MLFloat16>("decay", {g.total_tokens, g.hv, g.dk}, ToFloat16(decay));
        test.AddInput<MLFloat16>("beta", {g.total_tokens, g.hv}, ToFloat16(beta));
      } else {
        test.AddInput<float>("decay", {g.total_tokens, g.hv, g.dk}, decay);
        test.AddInput<float>("beta", {g.total_tokens, g.hv}, beta);
      }
      test.AddInput<float>("initial_state", {g.batch, g.hv, g.dv, g.dk}, state0);
      test.AddInput<float>("a_log", {g.hv}, a_log);
      test.AddInput<float>("dt_bias", {g.hv, g.dk}, dt_bias);
      test.AddOutput<MLFloat16>("output", {g.total_tokens, g.hv, g.dv}, ToFloat16(ref_out), false,
                                5e-3f, 2e-3f);
      test.AddOutput<float>("final_state", {g.batch, g.hv, g.dv, g.dk}, ref_state, false, 2e-3f,
                            2e-3f);

      std::vector<std::unique_ptr<IExecutionProvider>> eps;
      eps.push_back(std::move(webgpu_ep));
      test.Run(OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &eps);
    }
  }
}

TEST(GatedDeltaNetWebGpuTest, SegmentedQueryAndKeyUseHelperIndexing) {
  if (NeedSkipGatedDeltaNetWebGpuTest()) {
    GTEST_SKIP() << "WebGPU execution provider is not available";
  }

  constexpr uint64_t max_binding_size = 256;
  // The small test-only binding limit forces Q and K into two storage-buffer
  // segments while keeping the test's memory footprint negligible.
  Geometry g{17, 1, 1, 1, 4, 1};
  Inputs inputs = MakeInputs(g, 227, /*with_state=*/false);
  inputs.cu_seqlens = {0, g.total_tokens};
  Options options;
  options.update_rule = "linear";
  RunTypedCase<float>(g, options, inputs, 5e-4f, 5e-4f,
                      /*rank4=*/false, /*fetches=*/nullptr, /*use_webgpu=*/true,
                      /*omit_final_state=*/true, /*config_options=*/nullptr, max_binding_size);
}
#endif

TEST(GatedDeltaNetWebGpuTest, LongUniformNonLinearRulesUseRecurrentFallback) {
  if (NeedSkipGatedDeltaNetWebGpuTest()) {
    GTEST_SKIP() << "WebGPU execution provider is not available";
  }
  Geometry g{128, 2, 2, 6, 8, 5};
  const Inputs inputs = MakeInputs(g, 217);
  for (const char* rule : {"gated", "delta", "gated_delta"}) {
    SCOPED_TRACE(rule);
    Options options;
    options.update_rule = rule;
    RunTypedCase<float>(g, options, inputs, 4e-4f, 4e-4f,
                        /*rank4=*/true, /*fetches=*/nullptr, /*use_webgpu=*/true);
  }
}

#ifdef USE_WEBGPU
TEST(GatedDeltaNetWebGpuPlanTest, RaggedChunkCapacityIsLinear) {
  using onnxruntime::contrib::webgpu::GatedDeltaNetChunkCapacity;

  EXPECT_EQ(GatedDeltaNetChunkCapacity(130, 3, 16, true), 11u);
  EXPECT_EQ(GatedDeltaNetChunkCapacity(130, 2, 16, false), 10u);
  for (uint64_t batch : {1u, 8u, 64u, 256u}) {
    const uint64_t capacity = GatedDeltaNetChunkCapacity(65 * batch, batch, 16, true);
    EXPECT_GE(capacity, 5 * batch);
    EXPECT_LE(capacity, 6 * batch);
    constexpr uint64_t chunk_elements = 16 * (3 * 128 + 128) + 16 * 16 + 1;
    const uint64_t workspace_bytes = (capacity * chunk_elements + 2 * 65 * batch * 128 +
                                      2 * 65 * batch) *
                                     sizeof(float);
    EXPECT_LE(workspace_bytes, 64ull << 20);
  }
}

TEST(GatedDeltaNetWebGpuPlanTest, ParallelPrefillWorkspaceIsBounded) {
  using onnxruntime::contrib::webgpu::SelectGatedDeltaNetParallelPrefillPlan;

  const auto short_plan = SelectGatedDeltaNetParallelPrefillPlan(1ull << 20, 4);
  const auto long_plan = SelectGatedDeltaNetParallelPrefillPlan(1ull << 20, 4096);
  ASSERT_TRUE(short_plan.has_value());
  ASSERT_TRUE(long_plan.has_value());
  EXPECT_LE(short_plan->workspace_bytes, 64ull << 20);
  EXPECT_LE(long_plan->workspace_bytes, 64ull << 20);
  EXPECT_LT(long_plan->chunks_per_pass, 4096u);
  EXPECT_LT(long_plan->workspace_bytes, 16 * short_plan->workspace_bytes);
  EXPECT_FALSE(SelectGatedDeltaNetParallelPrefillPlan(32ull << 20, 2).has_value());
  EXPECT_FALSE(SelectGatedDeltaNetParallelPrefillPlan(1ull << 20, 2, 8ull << 20).has_value());
}
#endif

TEST(GatedDeltaNetWebGpuTest, RaggedWithoutInitialState) {
  if (NeedSkipGatedDeltaNetWebGpuTest()) {
    GTEST_SKIP() << "WebGPU execution provider is not available";
  }
  Geometry g{7, 3, 1, 3, 8, 4};
  Inputs inputs = MakeInputs(g, 223, /*with_state=*/false);
  inputs.cu_seqlens = {0, 1, 5, 7};
  Options options;
  options.gate_activation = "softplus";
  options.beta_activation = "sigmoid";
  options.qk_l2_norm = 1;
  options.scale = 0.37f;
  RunTypedCase<float>(g, options, inputs, 3e-4f, 3e-4f,
                      /*rank4=*/false, /*fetches=*/nullptr, /*use_webgpu=*/true);
}

TEST(GatedDeltaNetWebGpuTest, RaggedQwenWithInitialStateAndNonDivisibleDv) {
  if (NeedSkipGatedDeltaNetWebGpuTest()) {
    GTEST_SKIP() << "WebGPU execution provider is not available";
  }
  Geometry g{7, 3, 1, 3, 8, 5};
  Inputs inputs = MakeInputs(g, 225);
  inputs.cu_seqlens = {0, 1, 5, 7};
  Options options;
  options.gate_activation = "softplus";
  options.beta_activation = "sigmoid";
  options.qk_l2_norm = 1;
  RunTypedCase<float>(g, options, inputs, 3e-4f, 3e-4f,
                      /*rank4=*/false, /*fetches=*/nullptr, /*use_webgpu=*/true);
}

TEST(GatedDeltaNetWebGpuTest, ChunkwiseQwenPrefillPartialChunk) {
  if (NeedSkipGatedDeltaNetWebGpuTest()) {
    GTEST_SKIP() << "WebGPU execution provider is not available";
  }
  Options options;
  options.chunk_size = 16;
  options.gate_activation = "softplus";
  options.beta_activation = "sigmoid";
  options.qk_l2_norm = 1;
  for (const Geometry geometry : {Geometry{65, 1, 2, 4, 128, 128}, Geometry{65, 1, 16, 48, 128, 128}}) {
    SCOPED_TRACE(geometry.hv);
    Inputs inputs = MakeInputs(geometry, 231);
    inputs.cu_seqlens = {0, 65};
    RunTypedCase<MLFloat16>(geometry, options, inputs, 3e-3f, 5e-4f,
                            /*rank4=*/false, /*fetches=*/nullptr, /*use_webgpu=*/true);
  }
}

// chunk_size 1 stays recurrent, and any larger value, given or omitted, takes the chunkwise route on supported Apple
// GPUs. Every value matches the reference.
TEST(GatedDeltaNetWebGpuTest, ChunkwiseQwenPrefillDefaultChunkSize) {
  if (NeedSkipGatedDeltaNetWebGpuTest()) {
    GTEST_SKIP() << "WebGPU execution provider is not available";
  }
  const Geometry geometry{65, 1, 16, 48, 128, 128};
  Options options;
  options.gate_activation = "softplus";
  options.beta_activation = "sigmoid";
  options.qk_l2_norm = 1;
  for (int chunk_size : {64, 0, 32, 1}) {  // 0 omits the attribute
    SCOPED_TRACE(chunk_size == 0 ? "chunk_size omitted" : "chunk_size " + std::to_string(chunk_size));
    options.chunk_size = chunk_size;
    Inputs inputs = MakeInputs(geometry, 236);
    inputs.cu_seqlens = {0, 65};
    RunTypedCase<MLFloat16>(geometry, options, inputs, 3e-3f, 5e-4f,
                            /*rank4=*/false, /*fetches=*/nullptr, /*use_webgpu=*/true,
                            /*omit_final_state=*/false, /*webgpu_config=*/nullptr,
                            /*test_max_storage_buffer_binding_size=*/0, /*packed_qkv=*/false,
                            /*expect_chunkwise_on_apple=*/chunk_size != 1);
  }
}

// The chunkwise route needs an average of at least 32 tokens per sequence in the batch, so a single sequence of 31
// tokens stays recurrent and one of 32 takes it.
TEST(GatedDeltaNetWebGpuTest, ChunkwiseQwenPrefillTokenBoundary) {
  if (NeedSkipGatedDeltaNetWebGpuTest()) {
    GTEST_SKIP() << "WebGPU execution provider is not available";
  }
  Options options;
  options.gate_activation = "softplus";
  options.beta_activation = "sigmoid";
  options.qk_l2_norm = 1;
  for (int tokens : {31, 32}) {
    SCOPED_TRACE(tokens);
    const Geometry geometry{tokens, 1, 2, 4, 128, 128};
    Inputs inputs = MakeInputs(geometry, 237);
    inputs.cu_seqlens = {0, tokens};
    RunTypedCase<float>(geometry, options, inputs, 5e-4f, 5e-4f,
                        /*rank4=*/false, /*fetches=*/nullptr, /*use_webgpu=*/true,
                        /*omit_final_state=*/false, /*webgpu_config=*/nullptr,
                        /*test_max_storage_buffer_binding_size=*/0, /*packed_qkv=*/false,
                        /*expect_chunkwise_on_apple=*/tokens >= 32);
  }
}

// chunk_size must be positive and fit in int32, as on CPU and CUDA.
TEST(GatedDeltaNetWebGpuTest, RejectsInvalidChunkSize) {
  if (NeedSkipGatedDeltaNetWebGpuTest()) {
    GTEST_SKIP() << "WebGPU execution provider is not available";
  }
  const Geometry g{2, 1, 1, 1, 4, 4};
  const int packed_size = 2 * g.hq * g.dk + g.hv * g.dv;
  for (int64_t chunk_size : {int64_t{0}, int64_t{-1}, int64_t{std::numeric_limits<int32_t>::max()} + 1}) {
    SCOPED_TRACE(chunk_size);
    OpTester test("GatedDeltaNet", 1, onnxruntime::kMSDomain);
    Options o;
    o.update_rule = "linear";
    AddCommonAttrs(test, o);
    test.AddAttribute("chunk_size", chunk_size);
    test.AddInput<float>("query", {g.total_tokens, packed_size},
                         std::vector<float>(static_cast<size_t>(g.total_tokens) * packed_size, 0.0f));
    test.AddOptionalInputEdge<float>();
    test.AddOptionalInputEdge<float>();
    test.AddOptionalInputEdge<int32_t>();
    test.AddOptionalInputEdge<float>();
    test.AddOptionalInputEdge<float>();
    test.AddInput<float>("initial_state", {g.batch, g.hv, g.dv, g.dk},
                         std::vector<float>(static_cast<size_t>(g.batch) * g.hv * g.dv * g.dk, 0.0f));
    test.AddOutput<float>("output", {g.total_tokens, g.hv, g.dv},
                          std::vector<float>(static_cast<size_t>(g.total_tokens) * g.hv * g.dv, 0.0f));
    std::vector<std::unique_ptr<IExecutionProvider>> eps;
    eps.push_back(DefaultWebGpuExecutionProvider());
    test.Run(OpTester::ExpectResult::kExpectFailure, "chunk_size must be positive", {}, nullptr, &eps);
  }
}

TEST(GatedDeltaNetWebGpuTest, ChunkwiseQwenPrefillSaturatedGates) {
  if (NeedSkipGatedDeltaNetWebGpuTest()) {
    GTEST_SKIP() << "WebGPU execution provider is not available";
  }
  Geometry geometry{32, 1, 1, 2, 16, 7};
  Options options;
  options.chunk_size = 16;
  options.gate_activation = "softplus";
  options.beta_activation = "sigmoid";
  options.qk_l2_norm = 1;
  for (bool isolated_resets : {false, true}) {
    SCOPED_TRACE(isolated_resets);
    Inputs inputs = MakeInputs(geometry, 235);
    if (isolated_resets) {
      inputs.a_log[0] = 1.0f;
      for (int token : {0, 7, 16, 22}) {
        inputs.decay[static_cast<size_t>(token) * geometry.hv] = std::numeric_limits<float>::max();
      }
    } else {
      inputs.a_log[0] = 90.0f;
      for (int token = 0; token < geometry.total_tokens; ++token) {
        inputs.decay[static_cast<size_t>(token) * geometry.hv] = 1.0f;
      }
    }
    RunTypedCase<float>(geometry, options, inputs, 5e-4f, 5e-4f,
                        /*rank4=*/false, /*fetches=*/nullptr, /*use_webgpu=*/true);
  }
}

TEST(GatedDeltaNetWebGpuTest, ChunkwiseQwenPrefillRaggedAndEmptySequence) {
  if (NeedSkipGatedDeltaNetWebGpuTest()) {
    GTEST_SKIP() << "WebGPU execution provider is not available";
  }
  Geometry geometry{130, 3, 1, 3, 16, 7};
  Options options;
  options.chunk_size = 16;
  options.gate_activation = "softplus";
  options.beta_activation = "sigmoid";
  options.qk_l2_norm = 1;
  options.scale = 0.37f;
  for (const std::vector<int32_t>& boundaries : {std::vector<int32_t>{0, 0, 33, 130},
                                                 std::vector<int32_t>{0, 33, 33, 130},
                                                 std::vector<int32_t>{0, 33, 130, 130},
                                                 std::vector<int32_t>{0, 1, 2, 130},
                                                 std::vector<int32_t>{0, 16, 48, 130}}) {
    SCOPED_TRACE(testing::PrintToString(boundaries));
    for (bool with_state : {false, true}) {
      SCOPED_TRACE(with_state);
      Inputs inputs = MakeInputs(geometry, 232, with_state);
      inputs.cu_seqlens = boundaries;
      RunTypedCase<float>(geometry, options, inputs, 5e-4f, 5e-4f,
                          /*rank4=*/false, /*fetches=*/nullptr, /*use_webgpu=*/true);
    }
  }
}

TEST(GatedDeltaNetWebGpuTest, ChunkwiseQwenPrefillLargeRaggedBatch) {
  if (NeedSkipGatedDeltaNetWebGpuTest()) {
    GTEST_SKIP() << "WebGPU execution provider is not available";
  }
  Geometry geometry{2080, 64, 1, 1, 128, 128};
  Options options;
  options.chunk_size = 16;
  options.gate_activation = "softplus";
  options.beta_activation = "sigmoid";
  options.qk_l2_norm = 1;
  Inputs inputs = MakeInputs(geometry, 234);
  inputs.cu_seqlens.assign(geometry.batch + 1, 0);
  inputs.cu_seqlens.back() = geometry.total_tokens;
  RunTypedCase<float>(geometry, options, inputs, 5e-4f, 5e-4f,
                      /*rank4=*/false, /*fetches=*/nullptr, /*use_webgpu=*/true);
}

TEST(GatedDeltaNetWebGpuTest, ChunkwiseQwenPrefillPackedAndUniform) {
  if (NeedSkipGatedDeltaNetWebGpuTest()) {
    GTEST_SKIP() << "WebGPU execution provider is not available";
  }
  Geometry geometry{130, 2, 2, 4, 32, 32};
  Options options;
  options.chunk_size = 16;
  options.gate_activation = "softplus";
  options.beta_activation = "sigmoid";
  options.qk_l2_norm = 1;
  const Inputs inputs = MakeInputs(geometry, 233);
  RunTypedCase<MLFloat16>(geometry, options, inputs, 3e-3f, 5e-4f,
                          /*rank4=*/true, /*fetches=*/nullptr, /*use_webgpu=*/true,
                          /*omit_final_state=*/false, /*webgpu_config=*/nullptr,
                          /*test_max_storage_buffer_binding_size=*/0, /*packed_qkv=*/true);
  options.gates_in_input_type = true;
  RunTypedCase<MLFloat16>(geometry, options, inputs, 5e-3f, 2e-3f,
                          /*rank4=*/true, /*fetches=*/nullptr, /*use_webgpu=*/true,
                          /*omit_final_state=*/false, /*webgpu_config=*/nullptr,
                          /*test_max_storage_buffer_binding_size=*/0, /*packed_qkv=*/true);
  options.gates_in_input_type = false;
  RunTypedCase<float>(geometry, options, inputs, 5e-4f, 5e-4f,
                      /*rank4=*/false, /*fetches=*/nullptr, /*use_webgpu=*/true,
                      /*omit_final_state=*/true);
}

// The chunkwise scan works on groups of 64 value rows and splits each row over two threads if dk is a multiple of 8.
// A dk that is not a multiple of 4 stays recurrent.
TEST(GatedDeltaNetWebGpuTest, ChunkwiseQwenPrefillRowGroups) {
  if (NeedSkipGatedDeltaNetWebGpuTest()) {
    GTEST_SKIP() << "WebGPU execution provider is not available";
  }
  Options options;
  options.chunk_size = 16;
  options.gate_activation = "softplus";
  options.beta_activation = "sigmoid";
  options.qk_l2_norm = 1;
  for (int dk : {10, 12, 16}) {
    for (int dv : {64, 70}) {
      SCOPED_TRACE("dk " + std::to_string(dk) + " dv " + std::to_string(dv));
      const Geometry geometry{66, 2, 1, 2, dk, dv};
      RunTypedCase<float>(geometry, options, MakeInputs(geometry, 236), 5e-4f, 5e-4f,
                          /*rank4=*/false, /*fetches=*/nullptr, /*use_webgpu=*/true,
                          /*omit_final_state=*/false, /*webgpu_config=*/nullptr,
                          /*test_max_storage_buffer_binding_size=*/0, /*packed_qkv=*/false,
                          /*expect_chunkwise_on_apple=*/dk % 4 == 0);
    }
  }
  // A partly filled second row group with partial chunks and an empty sequence.
  const Geometry ragged{130, 3, 1, 2, 16, 70};
  Inputs inputs = MakeInputs(ragged, 237);
  inputs.cu_seqlens = {0, 33, 33, 130};
  RunTypedCase<float>(ragged, options, inputs, 5e-4f, 5e-4f,
                      /*rank4=*/false, /*fetches=*/nullptr, /*use_webgpu=*/true,
                      /*omit_final_state=*/false, /*webgpu_config=*/nullptr,
                      /*test_max_storage_buffer_binding_size=*/0, /*packed_qkv=*/false,
                      /*expect_chunkwise_on_apple=*/true);
}

TEST(GatedDeltaNetWebGpuTest, CompactStateUpdates) {
  if (NeedSkipGatedDeltaNetWebGpuTest()) {
    GTEST_SKIP() << "WebGPU execution provider is not available";
  }
  Geometry g{12, 3, 1, 2, 4, 5};
  Inputs inputs = MakeInputs(g, 227);
  inputs.cu_seqlens = {0, 1, 5, 12};
  inputs.capture_count = {-1, 2, 8};
  Options options;
  options.gate_activation = "softplus";
  options.beta_activation = "sigmoid";
  options.qk_l2_norm = 1;
  options.state_update_capacity = 7;
  RunTypedCase<float>(g, options, inputs, 4e-4f, 4e-4f,
                      /*rank4=*/false, /*fetches=*/nullptr, /*use_webgpu=*/true);
}

TEST(GatedDeltaNetWebGpuTest, CompactStateUpdatesFp16QwenGeometry) {
  if (NeedSkipGatedDeltaNetWebGpuTest()) {
    GTEST_SKIP() << "WebGPU execution provider is not available";
  }
  Geometry g{12, 3, 2, 6, 128, 128};
  Inputs inputs = MakeInputs(g, 229);
  inputs.cu_seqlens = {0, 1, 5, 12};
  inputs.capture_count = {-1, 2, 8};
  Options options;
  options.gate_activation = "softplus";
  options.beta_activation = "sigmoid";
  options.qk_l2_norm = 1;
  options.state_update_capacity = 7;
  RunCase(g, options, inputs, 3e-2f, 3e-2f,
          /*rank4=*/false, /*fetches=*/nullptr, /*use_webgpu=*/true);
}

TEST(GatedDeltaNetWebGpuTest, SubgroupReductionsRaggedCapturedState) {
  if (NeedSkipGatedDeltaNetWebGpuTest()) {
    GTEST_SKIP() << "WebGPU execution provider is not available";
  }
  ConfigOptions config;
  ASSERT_STATUS_OK(config.AddConfigEntry("ep.webgpuexecutionprovider.validationMode", "full"));
  for (int dk : {32, 64, 128}) {
    SCOPED_TRACE(MakeString("dk=", dk));
    Geometry geometry{257, 3, 2, 6, dk, 7};
    Inputs inputs = MakeInputs(geometry, 1523 + dk);
    inputs.cu_seqlens = {0, 8, 8, 257};
    inputs.capture_count = {8, -1, 7};
    Options options;
    options.gate_activation = "softplus";
    options.beta_activation = "sigmoid";
    options.qk_l2_norm = 1;
    options.state_update_capacity = 8;
    RunTypedCase<float>(geometry, options, inputs, 4e-4f, 4e-4f,
                        false, nullptr, true, false, &config);
    RunTypedCase<MLFloat16>(geometry, options, inputs, 2e-3f, 4e-4f,
                            false, nullptr, true, false, &config);
  }
}

TEST(GatedDeltaNetWebGpuTest, SubgroupRecurrentEmptyRowsAndPackedCaptures) {
  if (NeedSkipGatedDeltaNetWebGpuTest()) {
    GTEST_SKIP() << "WebGPU execution provider is not available";
  }
  ConfigOptions config;
  ASSERT_STATUS_OK(config.AddConfigEntry("ep.webgpuexecutionprovider.validationMode", "full"));
  const Geometry geometry{9, 3, 2, 6, 128, 128};
  Options options;
  options.gate_activation = "softplus";
  options.beta_activation = "sigmoid";
  options.qk_l2_norm = 1;
  options.state_update_capacity = 7;
  for (bool with_state : {false, true}) {
    Inputs inputs = MakeInputs(geometry, 1559, with_state);
    inputs.cu_seqlens = {0, 0, 1, 9};
    inputs.capture_count = {8, -1, 99};
    for (bool packed : {false, true}) {
      if (packed && !with_state) {
        continue;
      }
      for (bool input_type_gates : {false, true}) {
        if (input_type_gates && (!with_state || packed)) {
          continue;
        }
        options.gates_in_input_type = input_type_gates;
        SCOPED_TRACE(MakeString("with_state=", with_state, " packed=", packed,
                                " input_type_gates=", input_type_gates));
        RunTypedCase<MLFloat16>(geometry, options, inputs, 3e-3f, 1e-3f,
                                false, nullptr, true, false, &config, 0, packed);
      }
    }
  }
}

TEST(GatedDeltaNetWebGpuTest, SubgroupRecurrentDecode) {
  if (NeedSkipGatedDeltaNetWebGpuTest()) {
    GTEST_SKIP() << "WebGPU execution provider is not available";
  }
  Options options;
  options.gate_activation = "softplus";
  options.beta_activation = "sigmoid";
  options.qk_l2_norm = 1;
  for (int tokens : {1, 8, 16, 31, 32}) {
    SCOPED_TRACE(tokens);
    const Geometry geometry{tokens, 1, 2, 6, 128, 128};
    RunTypedCase<MLFloat16>(geometry, options, MakeInputs(geometry, 1609 + tokens), 3e-3f, 1e-3f,
                            true, nullptr, true, false, nullptr, 0, false, std::nullopt, tokens < 32);
  }
}

#ifdef USE_WEBGPU
TEST(GatedDeltaNetWebGpuTest, CapturedStateReplayMatchesIndependentPrefixes) {
  auto replay_ep = DefaultWebGpuExecutionProvider();
  if (replay_ep == nullptr) {
    GTEST_SKIP() << "WebGPU execution provider is not available";
  }
  Geometry geometry{5, 1, 2, 6, 16, 5};
  Inputs inputs = MakeInputs(geometry, 233);
  for (auto& value : inputs.state0) {
    value *= 8.0f;
  }
  inputs.capture_count = {geometry.total_tokens};
  Options options;
  options.gate_activation = "softplus";
  options.beta_activation = "sigmoid";
  options.qk_l2_norm = 1;
  // Capture capacity intentionally exceeds both the full run length and every partial prefix.
  options.state_update_capacity = 7;
  std::vector<OrtValue> producer_fetches;
  ASSERT_NO_FATAL_FAILURE(RunTypedCase<float>(geometry, options, inputs, 4e-4f, 4e-4f,
                                              /*rank4=*/false, &producer_fetches, /*use_webgpu=*/true));
  ASSERT_EQ(producer_fetches.size(), 3u);
  const auto& captured = producer_fetches[2].Get<Tensor>();
  const int64_t capacity = options.state_update_capacity;
  const int64_t decay_elements = capacity * geometry.hv;
  const int64_t key_elements = capacity * geometry.hq * geometry.dk;
  const int64_t capsule_elements = decay_elements + key_elements + capacity * geometry.hv * geometry.dv;
  ASSERT_EQ(captured.Shape(), TensorShape({1, capsule_elements}));
  const int64_t state_elements = static_cast<int64_t>(inputs.state0.size());
  constexpr int64_t kDestinationOffset = 5;
  std::vector<float> destination(static_cast<size_t>(state_elements + 11), -931.25f);
  std::array<int64_t, 11> descriptor{0, kDestinationOffset, 0, decay_elements, decay_elements + key_elements,
                                     geometry.hv, geometry.dv, geometry.dk, geometry.hq, capacity, 1};

  Model model("gated_delta_net_captured_replay", false, ModelMetaData(), PathString(),
              IOnnxRuntimeOpSchemaRegistryList(), {{kMSDomain, 1}}, {},
              DefaultLoggingManager().DefaultLogger());
  auto& graph = model.MainGraph();
  auto tensor_arg = [&](const char* name, int element_type, int64_t extent) -> NodeArg& {
    ONNX_NAMESPACE::TypeProto type;
    auto* tensor_type = type.mutable_tensor_type();
    tensor_type->set_elem_type(element_type);
    tensor_type->mutable_shape()->add_dim()->set_dim_value(extent);
    return graph.GetOrCreateNodeArg(name, &type);
  };
  auto& source_arg = tensor_arg("source", ONNX_NAMESPACE::TensorProto_DataType_FLOAT, state_elements);
  auto& capsule_arg = tensor_arg("capsule", ONNX_NAMESPACE::TensorProto_DataType_FLOAT, capsule_elements);
  auto& destination_arg = tensor_arg("destination", ONNX_NAMESPACE::TensorProto_DataType_FLOAT,
                                     static_cast<int64_t>(destination.size()));
  auto& metadata_arg = tensor_arg("metadata", ONNX_NAMESPACE::TensorProto_DataType_INT64, 11);
  auto& output_arg = graph.GetOrCreateNodeArg("output", nullptr);
  auto& node = graph.AddNode("replay", "GatedDeltaNetStateReplay", "",
                             {&source_arg, &capsule_arg, &destination_arg, &metadata_arg},
                             {&output_arg}, nullptr, kMSDomain);
  node.SetExecutionProviderType(kWebGpuExecutionProvider);
  graph.SetOutputs({&output_arg});
  ASSERT_STATUS_OK(graph.Resolve());
  std::stringstream stream;
  ASSERT_TRUE(model.ToProto().SerializeToOstream(&stream));
  auto* ep = replay_ep.get();
  const auto allocators = ep->CreatePreferredAllocators();
  ASSERT_FALSE(allocators.empty());
  const auto memory_info = allocators[0]->Info();
  SessionOptions session_options;
  session_options.graph_optimization_level = TransformerLevel::Default;
  InferenceSession session(session_options, GetEnvironment());
  ASSERT_STATUS_OK(session.RegisterExecutionProvider(std::move(replay_ep)));
  ASSERT_STATUS_OK(session.Load(stream));
  ASSERT_STATUS_OK(session.Initialize());
  const auto allocator = session.GetAllocator(memory_info);
  ASSERT_NE(allocator, nullptr);
  CPUAllocator cpu_allocator;
  auto upload = [&](const Tensor& cpu, OrtValue& gpu) -> Status {
    Tensor::InitOrtValue(DataTypeImpl::GetType<float>(), TensorShape{cpu.Shape().Size()}, allocator, gpu);
    return ep->GetDataTransfer()->CopyTensor(cpu, *gpu.GetMutable<Tensor>());
  };
  Tensor incoming(DataTypeImpl::GetType<float>(), TensorShape{state_elements},
                  inputs.state0.data(), cpu_allocator.Info());
  Tensor cpu_destination(DataTypeImpl::GetType<float>(), TensorShape{static_cast<int64_t>(destination.size())},
                         destination.data(), cpu_allocator.Info());
  OrtValue source_value, capsule_value, destination_value, metadata_value;
  ASSERT_STATUS_OK(upload(incoming, source_value));
  ASSERT_STATUS_OK(upload(captured, capsule_value));
  ASSERT_STATUS_OK(upload(cpu_destination, destination_value));
  Tensor::InitOrtValue(DataTypeImpl::GetType<int64_t>(), TensorShape{11}, descriptor.data(),
                       cpu_allocator.Info(), metadata_value);
  std::unique_ptr<IOBinding> binding;
  ASSERT_STATUS_OK(session.NewIOBinding(&binding));
  ASSERT_STATUS_OK(binding->BindInput("source", source_value));
  ASSERT_STATUS_OK(binding->BindInput("capsule", capsule_value));
  ASSERT_STATUS_OK(binding->BindInput("destination", destination_value));
  ASSERT_STATUS_OK(binding->BindInput("metadata", metadata_value));
  ASSERT_STATUS_OK(binding->BindOutput("output", destination_value));

  for (int kept = 1; kept <= geometry.total_tokens; ++kept) {
    SCOPED_TRACE(kept);
    Geometry prefix_geometry = geometry;
    prefix_geometry.total_tokens = kept;
    Inputs prefix_inputs = inputs;
    prefix_inputs.q.resize(static_cast<size_t>(kept * geometry.hq * geometry.dk));
    prefix_inputs.k.resize(static_cast<size_t>(kept * geometry.hq * geometry.dk));
    prefix_inputs.v.resize(static_cast<size_t>(kept * geometry.hv * geometry.dv));
    prefix_inputs.decay.resize(static_cast<size_t>(kept * geometry.hv));
    prefix_inputs.beta.resize(static_cast<size_t>(kept * geometry.hv));
    prefix_inputs.capture_count.clear();
    Options prefix_options = options;
    prefix_options.state_update_capacity = 0;
    std::vector<OrtValue> prefix_fetches;
    ASSERT_NO_FATAL_FAILURE(RunTypedCase<float>(prefix_geometry, prefix_options, prefix_inputs, 4e-4f, 4e-4f,
                                                /*rank4=*/false, &prefix_fetches, /*use_webgpu=*/true));
    ASSERT_EQ(prefix_fetches.size(), 3u);
    const auto expected = prefix_fetches[1].Get<Tensor>().DataAsSpan<float>();
    ASSERT_EQ(expected.size(), static_cast<size_t>(state_elements));

    descriptor[10] = kept;
    ASSERT_STATUS_OK(session.Run(RunOptions{}, *binding));
    std::vector<float> actual(destination.size());
    Tensor cpu_actual(DataTypeImpl::GetType<float>(), cpu_destination.Shape(), actual.data(), cpu_allocator.Info());
    ASSERT_STATUS_OK(ep->GetDataTransfer()->CopyTensor(destination_value.Get<Tensor>(), cpu_actual));
    for (size_t index = 0; index < expected.size(); ++index) {
      const float value = actual[static_cast<size_t>(kDestinationOffset) + index];
      ASSERT_TRUE(std::isfinite(value)) << index;
      ASSERT_LE(std::abs(value - expected[index]), 1e-5f + 2e-5f * std::abs(expected[index]))
          << "state element " << index;
    }
    for (size_t index = 0; index < actual.size(); ++index) {
      if (index < kDestinationOffset || index >= static_cast<size_t>(kDestinationOffset + state_elements)) {
        EXPECT_EQ(actual[index], destination[index]) << "neighboring destination element " << index;
      }
    }
  }
}
#endif  // USE_WEBGPU

TEST(GatedDeltaNetWebGpuTest, InactiveCompactStateUpdatesAreZero) {
  if (NeedSkipGatedDeltaNetWebGpuTest()) {
    GTEST_SKIP() << "WebGPU execution provider is not available";
  }
  Geometry g{4, 1, 1, 2, 4, 3};
  Inputs inputs = MakeInputs(g, 228);
  inputs.capture_count = {4};
  inputs.state_update_active = {0};
  Options options;
  options.state_update_capacity = 7;
  RunTypedCase<float>(g, options, inputs, 1e-4f, 1e-4f,
                      /*rank4=*/false, /*fetches=*/nullptr, /*use_webgpu=*/true);
}

TEST(GatedDeltaNetWebGpuTest, IgnoresStateUpdateActiveWithoutCapture) {
  if (NeedSkipGatedDeltaNetWebGpuTest()) {
    GTEST_SKIP() << "WebGPU execution provider is not available";
  }
  Geometry g{2, 1, 1, 1, 4, 3};
  Inputs inputs = MakeInputs(g, 228);
  inputs.state_update_active = {0};
  RunTypedCase<float>(g, Options{}, inputs, 1e-4f, 1e-4f,
                      /*rank4=*/false, /*fetches=*/nullptr, /*use_webgpu=*/true);
}

TEST(GatedDeltaNetWebGpuTest, FinalStateIsOptional) {
  if (NeedSkipGatedDeltaNetWebGpuTest()) {
    GTEST_SKIP() << "WebGPU execution provider is not available";
  }
  Geometry g{2, 1, 1, 1, 4, 3};
  RunTypedCase<float>(g, Options{}, MakeInputs(g, 229), 1e-4f, 1e-4f,
                      /*rank4=*/false, /*fetches=*/nullptr, /*use_webgpu=*/true,
                      /*omit_final_state=*/true);
}

// ---------------------------------------------------------------------------
// Chunked engine (prefill): T well above the 32-token plan threshold.
// ---------------------------------------------------------------------------
TEST(GatedDeltaNetTest, Chunked_GatedDelta_InverseGqa) {
  if (NeedSkipGatedDeltaNetTest()) return;
  Geometry g{128, 1, 2, 6, kDim, kDim};  // Hv/Hq == 3, the Qwen3.8 ratio
  RunCase(g, Options{}, MakeInputs(g, 11), 3e-2f, 3e-2f);
}

TEST(GatedDeltaNetTest, Chunked_PartialChunkAndBoundaries) {
  if (NeedSkipGatedDeltaNetTest()) return;
  for (int total : {63, 64, 65, 130}) {
    Geometry g{total, 1, 1, 2, kDim, kDim};
    RunCase(g, Options{}, MakeInputs(g, static_cast<uint32_t>(total)), 3e-2f, 3e-2f);
  }
}

TEST(GatedDeltaNetTest, Chunked_AllUpdateRules) {
  if (NeedSkipGatedDeltaNetTest()) return;
  for (const char* rule : {"linear", "gated", "delta", "gated_delta"}) {
    SCOPED_TRACE(rule);
    Geometry g{128, 1, 1, 2, kDim, kDim};
    Options o;
    o.update_rule = rule;
    RunCase(g, o, MakeInputs(g, 5), 3e-2f, 3e-2f);
  }
}

TEST(GatedDeltaNetTest, Chunked_FusedActivations) {
  if (NeedSkipGatedDeltaNetTest()) return;
  Geometry g{128, 1, 1, 2, kDim, kDim};
  Options o;
  o.gate_activation = "softplus";
  o.beta_activation = "sigmoid";
  o.qk_l2_norm = 1;
  RunCase(g, o, MakeInputs(g, 7), 3e-2f, 3e-2f);
}

// "qwen" is a legacy alias of "softplus" with identical behavior; the reference applies the fused
// softplus decay for either spelling, and the two spellings must also match each other bit-for-bit.
TEST(GatedDeltaNetTest, QwenGateActivationIsAliasOfSoftplus) {
  if (NeedSkipGatedDeltaNetTest()) return;
  for (int tokens : {1, 128}) {
    Geometry g{tokens, 1, 1, 2, kDim, kDim};
    Inputs inputs = MakeInputs(g, 8);
    Options o;
    o.beta_activation = "sigmoid";
    o.qk_l2_norm = 1;
    std::vector<OrtValue> softplus_fetches, qwen_fetches;
    o.gate_activation = "softplus";
    RunCase(g, o, inputs, 3e-2f, 3e-2f, false, &softplus_fetches);
    o.gate_activation = "qwen";
    RunCase(g, o, inputs, 3e-2f, 3e-2f, false, &qwen_fetches);
    ASSERT_EQ(softplus_fetches.size(), qwen_fetches.size());
    for (size_t i = 0; i < softplus_fetches.size(); ++i) {
      const Tensor& expected = softplus_fetches[i].Get<Tensor>();
      const Tensor& actual = qwen_fetches[i].Get<Tensor>();
      ASSERT_EQ(expected.Shape(), actual.Shape());
      ASSERT_EQ(0, memcmp(expected.DataRaw(), actual.DataRaw(), expected.SizeInBytes()))
          << "output " << i << " tokens=" << tokens;
    }
  }
}

TEST(GatedDeltaNetWebGpuTest, QwenGateActivationAlias) {
  if (NeedSkipGatedDeltaNetWebGpuTest()) {
    GTEST_SKIP() << "WebGPU execution provider is not available";
  }
  Geometry g{7, 3, 1, 3, 8, 5};
  Inputs inputs = MakeInputs(g, 226);
  inputs.cu_seqlens = {0, 1, 5, 7};
  Options options;
  options.gate_activation = "qwen";
  options.beta_activation = "sigmoid";
  options.qk_l2_norm = 1;
  RunTypedCase<float>(g, options, inputs, 3e-4f, 3e-4f,
                      /*rank4=*/false, /*fetches=*/nullptr, /*use_webgpu=*/true);
}

TEST(GatedDeltaNetTest, Chunked_NoInitialState) {
  if (NeedSkipGatedDeltaNetTest()) return;
  Geometry g{128, 1, 1, 2, kDim, kDim};
  Inputs in = MakeInputs(g, 13, /*with_state=*/false);
  in.cu_seqlens = {0, 128};  // batch cannot be inferred from a missing state
  RunCase(g, Options{}, in, 3e-2f, 3e-2f);
}

TEST(GatedDeltaNetTest, Chunked_RaggedUnequalLengths) {
  if (NeedSkipGatedDeltaNetTest()) return;
  Geometry g{200, 3, 1, 2, kDim, kDim};
  Inputs in = MakeInputs(g, 17);
  in.cu_seqlens = {0, 40, 150, 200};
  RunCase(g, Options{}, in, 3e-2f, 3e-2f);
}

TEST(GatedDeltaNetTest, Chunked_UniformBatch) {
  if (NeedSkipGatedDeltaNetTest()) return;
  Geometry g{256, 2, 1, 2, kDim, kDim};  // no cu_seqlens: batch comes from initial_state
  RunCase(g, Options{}, MakeInputs(g, 19), 3e-2f, 3e-2f);
}

TEST(GatedDeltaNetTest, Chunked_PackedQkv) {
  if (NeedSkipGatedDeltaNetTest()) return;
  Geometry g{64, 1, 16, 48, kDim, kDim};
  RunTypedCase<MLFloat16>(g, Options{}, MakeInputs(g, 21), 3e-2f, 3e-2f,
                          /*rank4=*/true, /*fetches=*/nullptr, /*use_webgpu=*/false,
                          /*omit_final_state=*/false, /*webgpu_config=*/nullptr,
                          /*test_max_storage_buffer_binding_size=*/0, /*packed_qkv=*/true);
}

// The rank-4 [batch, sequence, heads, head_size] spelling must match the packed one exactly.
TEST(GatedDeltaNetTest, Rank4BatchSequenceMatchesPacked) {
  if (NeedSkipGatedDeltaNetTest()) return;
  Geometry prefill{256, 2, 2, 6, kDim, kDim};
  RunCase(prefill, Options{}, MakeInputs(prefill, 23), 3e-2f, 3e-2f, /*rank4=*/true);
  Geometry decode{3, 3, 1, 2, kDim, kDim};  // one token per request
  RunCase(decode, Options{}, MakeInputs(decode, 29), 3e-2f, 3e-2f, /*rank4=*/true);
}

// chunk_size=32 pins the narrow shared-memory configuration (96 KB) that consumer
// Blackwell needs, since SM120 allows only 99 KB per block against SM90's 227 KB.
TEST(GatedDeltaNetTest, Chunked_NarrowChunkForSmallSharedMemory) {
  if (NeedSkipGatedDeltaNetTest()) return;
  for (int total : {128, 65, 200}) {
    Geometry g{total, 1, 2, 6, kDim, kDim};
    Options o;
    o.chunk_size = 32;
    RunCase(g, o, MakeInputs(g, static_cast<uint32_t>(total) + 1), 3e-2f, 3e-2f);
  }
}

TEST(GatedDeltaNetTest, ChunkedSplit_DuplicateRowsMatchReference) {
  if (NeedSkipGatedDeltaNetSplitTest()) return;
  ScopedEnvironmentVariables scoped_env_vars{
      EnvVarMap{{"ORT_GDN_PLAN", "chunked_split"}}};

  for (int total : {64, 65, 128, 130}) {
    SCOPED_TRACE(total);
    Geometry g{total, 1, 2, 6, kDim, kDim};
    Inputs in = MakeInputs(g, static_cast<uint32_t>(total) + 101);

    auto duplicate_token = [](auto& values, int token_width, int dst, int src) {
      std::copy_n(values.begin() + static_cast<ptrdiff_t>(src) * token_width,
                  token_width,
                  values.begin() + static_cast<ptrdiff_t>(dst) * token_width);
    };
    for (int dst = 1; dst < total; dst += 2) {
      duplicate_token(in.q, g.hq * g.dk, dst, dst - 1);
      duplicate_token(in.k, g.hq * g.dk, dst, dst - 1);
      duplicate_token(in.v, g.hv * g.dv, dst, dst - 1);
      duplicate_token(in.decay, g.hv, dst, dst - 1);
      duplicate_token(in.beta, g.hv, dst, dst - 1);
    }

    RunCase(g, Options{}, in, 3e-2f, 3e-2f);
  }
}

TEST(GatedDeltaNetTest, ChunkedSplit_AllUpdateRulesMatchReference) {
  if (NeedSkipGatedDeltaNetSplitTest()) return;
  ScopedEnvironmentVariables scoped_env_vars{
      EnvVarMap{{"ORT_GDN_PLAN", "chunked_split"}}};

  Geometry g{256, 2, 1, 2, kDim, kDim};
  for (const char* rule : {"linear", "gated", "delta", "gated_delta"}) {
    SCOPED_TRACE(rule);
    Options options;
    options.update_rule = rule;
    RunCase(g, options, MakeInputs(g, 131), 3e-2f, 3e-2f);
  }
}

// The 190-token middle row is longer than the average (70) rounded up to whole chunks, so the split engine
// must size its chunk walk by the longest ragged row rather than the average.
TEST(GatedDeltaNetTest, ChunkedSplit_RaggedRowLongerThanAverage) {
  if (NeedSkipGatedDeltaNetSplitTest()) return;
  ScopedEnvironmentVariables scoped_env_vars{
      EnvVarMap{{"ORT_GDN_PLAN", "chunked_split"}}};

  Geometry g{210, 3, 1, 2, kDim, kDim};
  Inputs in = MakeInputs(g, 137);
  in.cu_seqlens = {0, 10, 200, 210};
  RunCase(g, Options{}, in, 3e-2f, 3e-2f);
}

// Uneven rows whose longest row spans several workspace passes: the walk must be sized from the
// longest row, not the average, in both the planner and the launcher.
TEST(GatedDeltaNetTest, ChunkedSplit_RaggedUnevenRowsMultiPass) {
  if (NeedSkipGatedDeltaNetSplitTest()) return;
  ScopedEnvironmentVariables scoped_env_vars{
      EnvVarMap{{"ORT_GDN_PLAN", "chunked_split"}}};

  // batch * hv <= 48 lets the split engine fit devices with ~99 KB of shared memory per block (SM 8.9, SM 12.0).
  Geometry g{1200, 3, 4, 16, kDim, kDim};
  const std::vector<int32_t> cu_seqlens = {0, 16, 1116, 1200};
#ifdef USE_CUDA
  {
    namespace gdn = onnxruntime::contrib::cuda::gated_delta_net;
    int device = 0;
    int max_shared_memory = 0;
    ASSERT_EQ(cudaGetDevice(&device), cudaSuccess);
    ASSERT_EQ(cudaDeviceGetAttribute(&max_shared_memory, cudaDevAttrMaxSharedMemoryPerBlockOptin, device),
              cudaSuccess);
    gdn::Descriptor d{};
    d.total_tokens = g.total_tokens;
    d.batch = g.batch;
    d.num_heads_q = g.hq;
    d.num_heads_k = g.hq;
    d.num_heads_v = g.hv;
    d.head_size_qk = g.dk;
    d.head_size_v = g.dv;
    d.io_type = gdn::IoType::kFloat16;
    d.ragged = true;
    d.preferred_engine = gdn::Engine::kChunkedSplit;
    d.sm_major = GetCudaArchitecture() / 100;
    d.sm_minor = (GetCudaArchitecture() % 100) / 10;
    const gdn::Plan plan = gdn::SelectPlan(d, static_cast<size_t>(max_shared_memory));
    ASSERT_EQ(plan.engine, gdn::Engine::kChunkedSplit);
    const int longest_row_chunks = (cu_seqlens[2] - cu_seqlens[1] + plan.chunk_size - 1) / plan.chunk_size;
    ASSERT_LT(plan.chunks_per_pass, longest_row_chunks) << "the longest row must span multiple passes";
  }
#endif
  Inputs in = MakeInputs(g, 139);
  in.cu_seqlens = cu_seqlens;
  RunCase(g, Options{}, in, 3e-2f, 3e-2f);
}

TEST(GatedDeltaNetTest, ChunkedSplit_FusedActivationsMatchReference) {
  if (NeedSkipGatedDeltaNetSplitTest()) return;
  ScopedEnvironmentVariables scoped_env_vars{
      EnvVarMap{{"ORT_GDN_PLAN", "chunked_split"}}};

  Geometry g{128, 1, 2, 6, kDim, kDim};
  Options options;
  options.gate_activation = "softplus";
  options.beta_activation = "sigmoid";
  options.qk_l2_norm = 1;
  RunCase(g, options, MakeInputs(g, 137), 3e-2f, 3e-2f);
}

// BFloat16 I/O with the chunked_split engine and BF16 precision "bf16" on head size 128 is the configuration that
// dispatches to the Reg16 split prefill (16-token chunks, 4-stage scan ring) on SM80+. Covers GQA ratios 1-4, partial
// last chunks, zero and nonzero initial state, enough chunks to wrap the ring (and its mbarrier parity) more than
// once, and uniform and ragged batches.
TEST(GatedDeltaNetTest, ChunkedSplit_BFloat16PrecisionBf16MatchesReference) {
  if (NeedSkipGatedDeltaNetSplitTest()) return;
  ScopedEnvironmentVariables scoped_env_vars{EnvVarMap{
      {"ORT_GDN_PLAN", "chunked_split"}, {"ORT_GDN_BF16_PRECISION", "bf16"}, {"ORT_GDN_REG16_PREFILL", "1"}}};

  for (int ratio : {1, 2, 3, 4}) {
    for (int total : {33, 64, 149}) {
      for (bool with_state : {false, true}) {
        SCOPED_TRACE("ratio=" + std::to_string(ratio) + " total=" + std::to_string(total) +
                     " with_state=" + std::to_string(with_state));
        Geometry g{total, 1, 1, ratio, kDim, kDim};
        Inputs in = MakeInputs(g, static_cast<uint32_t>(1000 + 10 * ratio + total), with_state);
        if (!with_state) in.cu_seqlens = {0, total};  // batch cannot be inferred from a missing state
        RunTypedCase<BFloat16>(g, Options{}, in, 3e-2f, 3e-2f);
      }
    }
  }

  {
    SCOPED_TRACE("uniform batch");
    Geometry g{298, 2, 2, 8, kDim, kDim};
    RunTypedCase<BFloat16>(g, Options{}, MakeInputs(g, 1201), 3e-2f, 3e-2f);
  }
  {
    SCOPED_TRACE("ragged batch");
    Geometry g{200, 3, 1, 3, kDim, kDim};
    Inputs in = MakeInputs(g, 1202);
    in.cu_seqlens = {0, 17, 150, 200};
    RunTypedCase<BFloat16>(g, Options{}, in, 3e-2f, 3e-2f);
  }
}

// Reg16 must decay a large state before the Q S and K S products: undecayed, 128 * 1e37 overflows FP32 even though
// every decayed output is finite.
TEST(GatedDeltaNetTest, ChunkedSplit_BFloat16Reg16DecaysLargeStateBeforeProducts) {
  if (NeedSkipGatedDeltaNetSplitTest()) return;
  ScopedEnvironmentVariables scoped_env_vars{EnvVarMap{
      {"ORT_GDN_PLAN", "chunked_split"}, {"ORT_GDN_BF16_PRECISION", "bf16"}, {"ORT_GDN_REG16_PREFILL", "1"}}};

  constexpr float kDecay = -10.0f;
  constexpr float kState = 1e37f;
  Geometry g{64, 1, 1, 1, kDim, kDim};
  Inputs in;
  in.q.assign(static_cast<size_t>(g.total_tokens) * g.hq * g.dk, 1.0f);
  in.k.assign(static_cast<size_t>(g.total_tokens) * g.hq * g.dk, 0.0f);
  in.v.assign(static_cast<size_t>(g.total_tokens) * g.hv * g.dv, 0.0f);
  in.decay.assign(static_cast<size_t>(g.total_tokens) * g.hv, kDecay);
  in.beta.assign(static_cast<size_t>(g.total_tokens) * g.hv, 0.0f);
  in.state0.assign(static_cast<size_t>(g.batch) * g.hv * g.dv * g.dk, kState);

  std::vector<OrtValue> fetches;
  RunTypedCase<BFloat16>(g, Options{}, in, 3e-2f, 3e-2f, false, &fetches);
  ASSERT_EQ(fetches.size(), 3u);
  const BFloat16* out = fetches[0].Get<Tensor>().Data<BFloat16>();
  const double scale = 1.0 / std::sqrt(static_cast<double>(g.dk));
  for (int t = 0; t < g.total_tokens; ++t) {
    const double expected = scale * g.dk * static_cast<double>(kState) * std::exp(static_cast<double>(kDecay) * (t + 1));
    for (int c = 0; c < g.dv; ++c) {
      const float actual = out[static_cast<size_t>(t) * g.dv + c].ToFloat();
      ASSERT_TRUE(std::isfinite(actual)) << "token " << t << " column " << c;
      ASSERT_NEAR(actual, expected, 3e-2 * expected + 1e-4) << "token " << t << " column " << c;
    }
  }
}

// A small state decayed by exp(G_0) must not round to zero in BF16 before the Q S product: 2e-6 * exp(-80) is below
// the BF16 range, yet a large query brings the output back to ~0.12.
TEST(GatedDeltaNetTest, ChunkedSplit_BFloat16Reg16KeepsSmallDecayedState) {
  if (NeedSkipGatedDeltaNetSplitTest()) return;
  ScopedEnvironmentVariables scoped_env_vars{EnvVarMap{
      {"ORT_GDN_PLAN", "chunked_split"}, {"ORT_GDN_BF16_PRECISION", "bf16"}, {"ORT_GDN_REG16_PREFILL", "1"}}};

  Geometry g{64, 1, 1, 1, kDim, kDim};
  Inputs in;
  in.q.assign(static_cast<size_t>(g.total_tokens) * g.hq * g.dk, 3e38f);
  in.k.assign(static_cast<size_t>(g.total_tokens) * g.hq * g.dk, 0.0f);
  in.v.assign(static_cast<size_t>(g.total_tokens) * g.hv * g.dv, 0.0f);
  in.decay.assign(static_cast<size_t>(g.total_tokens) * g.hv, -80.0f);
  in.beta.assign(static_cast<size_t>(g.total_tokens) * g.hv, 0.0f);
  in.state0.assign(static_cast<size_t>(g.batch) * g.hv * g.dv * g.dk, 2e-6f);

  std::vector<OrtValue> fetches;
  RunTypedCase<BFloat16>(g, Options{}, in, 3e-2f, 3e-2f, false, &fetches);
  ASSERT_EQ(fetches.size(), 3u);
  const BFloat16* out = fetches[0].Get<Tensor>().Data<BFloat16>();
  for (int c = 0; c < g.dv; ++c) {
    ASSERT_NEAR(out[c].ToFloat(), 0.1225f, 4e-3f) << "column " << c;
  }
}

TEST(GatedDeltaNetTest, ChunkedSplit_BFloat16Reg16PreservesMixedMagnitudeState) {
  if (NeedSkipGatedDeltaNetSplitTest()) return;
  ScopedEnvironmentVariables scoped_env_vars{EnvVarMap{
      {"ORT_GDN_PLAN", "chunked_split"}, {"ORT_GDN_BF16_PRECISION", "bf16"}, {"ORT_GDN_REG16_PREFILL", "1"}}};

  Geometry g{64, 1, 1, 1, kDim, kDim};
  Inputs in;
  in.q.assign(g.total_tokens * g.dk, 0.0f);
  for (int t = 0; t < g.total_tokens; ++t) {
    in.q[t * g.dk + 1] = 1.0f;
  }
  in.k.assign(g.total_tokens * g.dk, 0.0f);
  in.v.assign(g.total_tokens * g.dv, 0.0f);
  in.decay.assign(g.total_tokens, 0.0f);
  in.beta.assign(g.total_tokens, 0.0f);
  in.state0.assign(g.dv * g.dk, 0.0f);
  in.state0[0] = 0x1p126f;
  in.state0[1] = 1.0f;

  std::vector<OrtValue> fetches;
  RunTypedCase<BFloat16>(g, Options{}, in, 3e-2f, 3e-2f, false, &fetches);
  ASSERT_EQ(fetches.size(), 3u);
  const BFloat16* out = fetches[0].Get<Tensor>().Data<BFloat16>();
  const float expected = 1.0f / std::sqrt(static_cast<float>(g.dk));
  for (int t = 0; t < g.total_tokens; ++t) {
    EXPECT_NEAR(out[t * g.dv].ToFloat(), expected, 1e-3f) << "token " << t;
  }
}

TEST(GatedDeltaNetTest, ChunkedSplit_BFloat16Reg16KeepsWideResidualUntilSolve) {
  if (NeedSkipGatedDeltaNetSplitTest()) return;
  ScopedEnvironmentVariables scoped_env_vars{EnvVarMap{
      {"ORT_GDN_PLAN", "chunked_split"}, {"ORT_GDN_BF16_PRECISION", "bf16"}, {"ORT_GDN_REG16_PREFILL", "1"}}};

  Geometry g{64, 1, 1, 1, kDim, kDim};
  for (const bool overflow_prediction : {true, false}) {
    SCOPED_TRACE(overflow_prediction);
    Inputs in;
    in.q.assign(g.total_tokens * g.dk, 0.0f);
    in.k.assign(g.total_tokens * g.dk, overflow_prediction ? 1.0f : 0.0f);
    in.v.assign(g.total_tokens * g.dv, 0.0f);
    in.decay.assign(g.total_tokens, 0.0f);
    in.beta.assign(g.total_tokens, 0.0f);
    in.state0.assign(g.dv * g.dk, 0x1p126f);
    if (!overflow_prediction) {
      in.k[0] = 2.0f;
      in.v[0] = -0x1p127f;
      in.beta[0] = 0x1p-8f;
    }
    std::vector<OrtValue> fetches;
    RunTypedCase<BFloat16>(g, Options{}, in, 3e-2f, 3e-2f, false, &fetches);
    ASSERT_EQ(fetches.size(), 3u);
    EXPECT_EQ(fetches[0].Get<Tensor>().Data<BFloat16>()[0].ToFloat(), 0.0f);
    EXPECT_NEAR(fetches[1].Get<Tensor>().Data<float>()[0] / 0x1p126f,
                overflow_prediction ? 1.0f : 0.96875f, 1e-4f);
  }
}

TEST(GatedDeltaNetTest, ChunkedSplit_BFloat16Reg16RestoresTinyHistoryAfterPrefix) {
  if (NeedSkipGatedDeltaNetSplitTest()) return;
  ScopedEnvironmentVariables scoped_env_vars{EnvVarMap{
      {"ORT_GDN_PLAN", "chunked_split"}, {"ORT_GDN_BF16_PRECISION", "bf16"}, {"ORT_GDN_REG16_PREFILL", "1"}}};

  Geometry g{64, 1, 1, 1, kDim, kDim};
  Inputs in;
  in.q.assign(g.total_tokens * g.dk, 0.0f);
  in.q[g.dk] = 0x1p-90f;
  in.k.assign(g.total_tokens * g.dk, 0.0f);
  in.v.assign(g.total_tokens * g.dv, 0.0f);
  in.decay.assign(g.total_tokens, 0.0f);
  in.decay[1] = -80.0f;
  in.beta.assign(g.total_tokens, 0.0f);
  in.state0.assign(g.dv * g.dk, 0.0f);
  in.state0[0] = 0x1p126f;
  std::vector<OrtValue> fetches;
  RunTypedCase<BFloat16>(g, Options{}, in, 3e-2f, 3e-2f, false, &fetches);
  ASSERT_EQ(fetches.size(), 3u);
  const double expected = 0x1p36 * std::exp(-80.0) / std::sqrt(static_cast<double>(g.dk));
  EXPECT_NEAR(fetches[0].Get<Tensor>().Data<BFloat16>()[g.dv].ToFloat() / expected, 1.0, 0.01);
}

TEST(GatedDeltaNetTest, ChunkedSplit_BFloat16Reg16RestoresOverflowedHistoryAfterPrefix) {
  if (NeedSkipGatedDeltaNetSplitTest()) return;
  ScopedEnvironmentVariables scoped_env_vars{EnvVarMap{
      {"ORT_GDN_PLAN", "chunked_split"}, {"ORT_GDN_BF16_PRECISION", "bf16"}, {"ORT_GDN_REG16_PREFILL", "1"}}};

  Geometry g{64, 1, 1, 1, kDim, kDim};
  Inputs in;
  in.q.assign(g.total_tokens * g.dk, 0.0f);
  in.q[g.dk] = 0x1p33f;
  in.k.assign(g.total_tokens * g.dk, 0.0f);
  for (int t = 0; t < g.total_tokens; ++t) {
    in.k[t * g.dk + 1] = 1.0f;
  }
  in.v.assign(g.total_tokens * g.dv, 0.0f);
  in.decay.assign(g.total_tokens, 0.0f);
  in.decay[0] = -80.0f;
  in.decay[1] = 80.0f;
  in.beta.assign(g.total_tokens, 0.0f);
  in.state0.assign(g.dv * g.dk, 0.0f);
  in.state0[0] = 0x1p33f;

  std::vector<OrtValue> fetches;
  RunTypedCase<BFloat16>(g, Options{}, in, 3e-2f, 3e-2f, false, &fetches);
  ASSERT_EQ(fetches.size(), 3u);
  const double expected = 0x1p66 / std::sqrt(static_cast<double>(g.dk));
  EXPECT_NEAR(fetches[0].Get<Tensor>().Data<BFloat16>()[g.dv].ToFloat() / expected, 1.0, 0.01);
}

TEST(GatedDeltaNetTest, ChunkedSplit_BFloat16Reg16FastDecayMatchesReference) {
  if (NeedSkipGatedDeltaNetSplitTest()) return;
  ScopedEnvironmentVariables scoped_env_vars{EnvVarMap{
      {"ORT_GDN_PLAN", "chunked_split"}, {"ORT_GDN_BF16_PRECISION", "bf16"}, {"ORT_GDN_REG16_PREFILL", "1"}}};

  Geometry g{149, 1, 1, 3, kDim, kDim};
  RunTypedCase<BFloat16>(g, Options{}, gated_delta_net::FastDecayInputs(g), 3e-2f, 3e-2f);
}

constexpr Geometry kReg16UnderflowGeometry{64, 1, 1, 1, kDim, kDim};

// The first value of a token of the output, against its expected value before the scale 1 / sqrt(128).
void CheckReg16Underflow(const Inputs& in, int token, double expected) {
  if (NeedSkipGatedDeltaNetSplitTest()) return;
  ScopedEnvironmentVariables scoped_env_vars{EnvVarMap{
      {"ORT_GDN_PLAN", "chunked_split"}, {"ORT_GDN_BF16_PRECISION", "bf16"}, {"ORT_GDN_REG16_PREFILL", "1"}}};

  std::vector<OrtValue> fetches;
  RunTypedCase<BFloat16>(kReg16UnderflowGeometry, Options{}, in, 3e-2f, 3e-2f, false, &fetches);
  ASSERT_EQ(fetches.size(), 3u);
  expected /= std::sqrt(static_cast<double>(kDim));
  EXPECT_NEAR(fetches[0].Get<Tensor>().Data<BFloat16>()[token * kDim].ToFloat() / expected, 1.0, 0.01);
}

TEST(GatedDeltaNetTest, ChunkedSplit_BFloat16Reg16RestoresUnderflowedHistoryOfModerateState) {
  CheckReg16Underflow(gated_delta_net::UnderflowedHistoryInputs(kReg16UnderflowGeometry), 1, std::exp(-82.0));
}

TEST(GatedDeltaNetTest, ChunkedSplit_BFloat16Reg16RestoresUnderflowedPrediction) {
  CheckReg16Underflow(gated_delta_net::UnderflowedPredictionInputs(kReg16UnderflowGeometry), 2, -std::exp(-82.0));
}

TEST(GatedDeltaNetTest, ChunkedSplit_BFloat16Reg16RestoresUnderflowedPredictionBehindCancelledValues) {
  CheckReg16Underflow(gated_delta_net::CancelledValuesInputs(kReg16UnderflowGeometry), 3, 0x1p119 * std::exp(-82.0));
}

// A large state with no decay on token 0 and a strong decay afterwards: scaling the state by the first-token decay
// alone leaves it at 1e37, so the later rows' undecayed products overflow unless the BF16 copy is range-normalized.
TEST(GatedDeltaNetTest, ChunkedSplit_BFloat16Reg16VaryingDecayLargeState) {
  if (NeedSkipGatedDeltaNetSplitTest()) return;
  ScopedEnvironmentVariables scoped_env_vars{EnvVarMap{
      {"ORT_GDN_PLAN", "chunked_split"}, {"ORT_GDN_BF16_PRECISION", "bf16"}, {"ORT_GDN_REG16_PREFILL", "1"}}};

  Geometry g{64, 1, 1, 1, kDim, kDim};
  Inputs in;
  in.q.assign(static_cast<size_t>(g.total_tokens) * g.hq * g.dk, 1.0f);
  std::fill(in.q.begin(), in.q.begin() + g.dk, 0.0f);
  in.k.assign(static_cast<size_t>(g.total_tokens) * g.hq * g.dk, 0.0f);
  in.v.assign(static_cast<size_t>(g.total_tokens) * g.hv * g.dv, 0.0f);
  in.decay.assign(static_cast<size_t>(g.total_tokens) * g.hv, -10.0f);
  in.decay[0] = 0.0f;
  in.beta.assign(static_cast<size_t>(g.total_tokens) * g.hv, 0.0f);
  in.state0.assign(static_cast<size_t>(g.batch) * g.hv * g.dv * g.dk, 1e37f);

  std::vector<OrtValue> fetches;
  RunTypedCase<BFloat16>(g, Options{}, in, 3e-2f, 3e-2f, false, &fetches);
  ASSERT_EQ(fetches.size(), 3u);
  const BFloat16* out = fetches[0].Get<Tensor>().Data<BFloat16>();
  const double scale = 1.0 / std::sqrt(static_cast<double>(g.dk));
  for (int t = 1; t < g.total_tokens; ++t) {
    const double expected = scale * g.dk * 1e37 * std::exp(-10.0 * t);
    for (int c = 0; c < g.dv; ++c) {
      const float actual = out[static_cast<size_t>(t) * g.dv + c].ToFloat();
      ASSERT_TRUE(std::isfinite(actual)) << "token " << t << " column " << c;
      ASSERT_NEAR(actual, expected, 3e-2 * expected + 1e-4) << "token " << t << " column " << c;
    }
  }
}

// ---------------------------------------------------------------------------
// Recurrent engine (decode / MTP verify): T below the plan threshold.
// ---------------------------------------------------------------------------
TEST(GatedDeltaNetTest, Recurrent_SingleToken) {
  if (NeedSkipGatedDeltaNetTest()) return;
  Geometry g{1, 1, 1, 2, kDim, kDim};
  RunCase(g, Options{}, MakeInputs(g, 23), 2e-2f, 2e-2f);
}

TEST(GatedDeltaNetTest, Recurrent_PackedQkvDecode) {
  if (NeedSkipGatedDeltaNetTest()) return;
  Geometry g{2, 2, 16, 48, kDim, kDim};
  RunTypedCase<MLFloat16>(g, Options{}, MakeInputs(g, 27), 2e-2f, 2e-2f,
                          /*rank4=*/true, /*fetches=*/nullptr, /*use_webgpu=*/false,
                          /*omit_final_state=*/false, /*webgpu_config=*/nullptr,
                          /*test_max_storage_buffer_binding_size=*/0, /*packed_qkv=*/true);
}

template <typename T>
void TestDirectPackedQkvParity() {
  if (NeedSkipGatedDeltaNetTest()) return;
  for (int width : {64, 128, 256}) {
    for (int tokens : {1, 2, 9, 65}) {
      const Geometry geometry{tokens * 2, 2, 2, 4, width, 128};
      Inputs inputs = MakeInputs(geometry, width + tokens);
      for (bool input_type_gates : {false, true}) {
        Options options;
        options.qk_l2_norm = 1;
        options.gate_activation = "softplus";
        options.beta_activation = "sigmoid";
        options.gates_in_input_type = input_type_gates;
        std::vector<OrtValue> reference, packed;
        RunTypedCase<T>(geometry, options, inputs, 2e-2f, 2e-2f, true, &reference);
        RunTypedCase<T>(geometry, options, inputs, 2e-2f, 2e-2f, true, &packed,
                        false, false, nullptr, 0, true);
        ASSERT_EQ(reference.size(), packed.size());
        for (size_t index = 0; index < reference.size(); ++index) {
          const auto& expected = reference[index].Get<Tensor>();
          const auto& actual = packed[index].Get<Tensor>();
          ASSERT_EQ(expected.Shape(), actual.Shape());
          ASSERT_EQ(expected.SizeInBytes(), actual.SizeInBytes());
          EXPECT_EQ(std::memcmp(expected.DataRaw(), actual.DataRaw(), expected.SizeInBytes()), 0)
              << "tokens=" << tokens << " width=" << width << " input_type_gates=" << input_type_gates;
        }
      }
    }
  }
}

TEST(GatedDeltaNetTest, DirectPackedQkvFloat16ExactParity) {
  TestDirectPackedQkvParity<MLFloat16>();
}

TEST(GatedDeltaNetTest, DirectPackedQkvBFloat16ExactParity) {
  TestDirectPackedQkvParity<BFloat16>();
}

// The staged decode kernel that serves packed QKV in the Qwen3.8 geometry sums the rows of a state column in another
// order than the warp kernel, so it matches the unpacked path within rounding.
template <typename T>
void TestDirectPackedQkvChunkedRaggedCaptureParity() {
  if (NeedSkipGatedDeltaNetTest()) return;
  // Ragged cu_seqlens spanning short (< chunk_size), 1-token, long capturing, and a long uncaptured request
  // (>= 128 total tokens) so SelectPlan selects kChunked and exercises both packed chunked execution and the
  // capturing recurrent tail.
  const std::vector<int32_t> cu_seqlens = {0, 3, 21, 22, 91, 231};
  const std::vector<int32_t> capture_count = {2, 4, 1, 3, 0};
  const Geometry geometry{cu_seqlens.back(), static_cast<int>(cu_seqlens.size()) - 1, 2, 4, 128, 128};
  Inputs inputs = MakeInputs(geometry, 313);
  inputs.cu_seqlens = cu_seqlens;
  inputs.capture_count = capture_count;
  for (bool input_type_gates : {false, true}) {
    Options options;
    options.chunk_size = 16;
    options.state_update_capacity = 4;
    options.qk_l2_norm = 1;
    options.gate_activation = "softplus";
    options.beta_activation = "sigmoid";
    options.gates_in_input_type = input_type_gates;
    std::vector<OrtValue> reference, packed;
    RunTypedCase<T>(geometry, options, inputs, 2e-2f, 2e-2f, false, &reference);
    RunTypedCase<T>(geometry, options, inputs, 2e-2f, 2e-2f, false, &packed,
                    false, false, nullptr, 0, true);
    ASSERT_EQ(reference.size(), 3u);
    ASSERT_EQ(reference.size(), packed.size());
    const int64_t decay_elems = static_cast<int64_t>(options.state_update_capacity) * geometry.hv;
    const int64_t key_elems = static_cast<int64_t>(options.state_update_capacity) * geometry.hq * geometry.dk;
    const int64_t su_width =
        decay_elems + key_elems + static_cast<int64_t>(options.state_update_capacity) * geometry.hv * geometry.dv;
    for (size_t index = 0; index < reference.size(); ++index) {
      const auto& expected = reference[index].Get<Tensor>();
      const auto& actual = packed[index].Get<Tensor>();
      ASSERT_EQ(expected.Shape(), actual.Shape());
      ASSERT_EQ(expected.SizeInBytes(), actual.SizeInBytes());
      if (index == 2 && options.state_update_capacity > 0) {
        const float* e = expected.Data<float>();
        const float* a = actual.Data<float>();
        for (int b = 0; b < geometry.batch; ++b) {
          const int seq_len = cu_seqlens[static_cast<size_t>(b) + 1] - cu_seqlens[static_cast<size_t>(b)];
          const int cnt = std::clamp(capture_count[static_cast<size_t>(b)], 0,
                                     std::min(options.state_update_capacity, seq_len));
          if (cnt <= 0) continue;
          const int64_t row_base = static_cast<int64_t>(b) * su_width;
          EXPECT_EQ(std::memcmp(e + row_base, a + row_base,
                                static_cast<size_t>(cnt) * geometry.hv * sizeof(float)),
                    0)
              << "decay prefix mismatch batch=" << b << " input_type_gates=" << input_type_gates;
          EXPECT_EQ(std::memcmp(e + row_base + decay_elems, a + row_base + decay_elems,
                                static_cast<size_t>(cnt) * geometry.hq * geometry.dk * sizeof(float)),
                    0)
              << "key prefix mismatch batch=" << b << " input_type_gates=" << input_type_gates;
          EXPECT_EQ(std::memcmp(e + row_base + decay_elems + key_elems, a + row_base + decay_elems + key_elems,
                                static_cast<size_t>(cnt) * geometry.hv * geometry.dv * sizeof(float)),
                    0)
              << "delta prefix mismatch batch=" << b << " input_type_gates=" << input_type_gates;
        }
      } else {
        EXPECT_EQ(std::memcmp(expected.DataRaw(), actual.DataRaw(), expected.SizeInBytes()), 0)
            << "output_index=" << index << " input_type_gates=" << input_type_gates;
      }
    }
  }
}

TEST(GatedDeltaNetTest, DirectPackedQkvChunkedRaggedCaptureFloat16Parity) {
  TestDirectPackedQkvChunkedRaggedCaptureParity<MLFloat16>();
}

TEST(GatedDeltaNetTest, DirectPackedQkvChunkedRaggedCaptureBFloat16Parity) {
  TestDirectPackedQkvChunkedRaggedCaptureParity<BFloat16>();
}

template <typename T>
void TestQwenS2PackedParity() {
  if (NeedSkipGatedDeltaNetTest()) return;
  constexpr float kOutputTolerance = std::is_same_v<T, BFloat16> ? 2e-2f : 4e-3f;
  constexpr float kStateTolerance = 1e-5f;
  for (int hv : {32, 48}) {
    for (int batch : {1, 2, 4}) {
      for (int tokens : {1, 2, 8}) {
        for (bool with_capture : {false, true}) {
          Geometry geometry{batch * tokens, batch, 16, hv, 128, 128};
          Options options;
          options.qk_l2_norm = 1;
          options.gate_activation = "softplus";
          options.beta_activation = "sigmoid";
          options.gates_in_input_type = true;
          Inputs inputs = MakeInputs(geometry, 151 + hv * 7 + batch * 31 + tokens + (with_capture ? 7 : 0));
          if (with_capture) {
            options.state_update_capacity = tokens;
            inputs.capture_count.resize(static_cast<size_t>(batch));
            for (int b = 0; b < batch; ++b) {
              // Mix zero, partial, and full capture counts across batch slots.
              inputs.capture_count[static_cast<size_t>(b)] = (b == 0) ? 0 : std::min(tokens, b + 1);
            }
          }
          std::vector<OrtValue> reference, packed;
          RunTypedCase<T>(geometry, options, inputs, 2e-2f, 2e-2f, true, &reference);
          RunTypedCase<T>(geometry, options, inputs, 2e-2f, 2e-2f, true, &packed,
                          false, false, nullptr, 0, true);
          ASSERT_EQ(reference.size(), packed.size());
          const int64_t decay_elems = static_cast<int64_t>(options.state_update_capacity) * geometry.hv;
          const int64_t key_elems = static_cast<int64_t>(options.state_update_capacity) * geometry.hq * geometry.dk;
          const int64_t su_width =
              decay_elems + key_elems + static_cast<int64_t>(options.state_update_capacity) * geometry.hv * geometry.dv;
          for (size_t index = 0; index < reference.size(); ++index) {
            const auto& expected = reference[index].Get<Tensor>();
            const auto& actual = packed[index].Get<Tensor>();
            ASSERT_EQ(expected.Shape(), actual.Shape());
            const int64_t count = expected.Shape().Size();
            if (index == 2 && options.state_update_capacity > 0) {
              const float* e = expected.Data<float>();
              const float* a = actual.Data<float>();
              for (int b = 0; b < batch; ++b) {
                const int cnt = std::clamp(inputs.capture_count[static_cast<size_t>(b)], 0,
                                           std::min(options.state_update_capacity, tokens));
                auto check_range = [&](int64_t offset, int64_t elements) {
                  for (int64_t i = 0; i < elements; ++i) {
                    const int64_t idx = static_cast<int64_t>(b) * su_width + offset + i;
                    ASSERT_NEAR(a[idx], e[idx], kStateTolerance * (1.0f + std::abs(e[idx])))
                        << "hv=" << hv << " batch=" << batch << " tokens=" << tokens << " capture=" << with_capture
                        << " slot=" << b << " element " << idx;
                  }
                };
                check_range(0, static_cast<int64_t>(cnt) * geometry.hv);
                check_range(decay_elems, static_cast<int64_t>(cnt) * geometry.hq * geometry.dk);
                check_range(decay_elems + key_elems, static_cast<int64_t>(cnt) * geometry.hv * geometry.dv);
              }
            } else if (expected.IsDataType<float>()) {
              const float* e = expected.Data<float>();
              const float* a = actual.Data<float>();
              for (int64_t i = 0; i < count; ++i) {
                ASSERT_NEAR(a[i], e[i], kStateTolerance * (1.0f + std::abs(e[i])))
                    << "hv=" << hv << " batch=" << batch << " tokens=" << tokens << " capture=" << with_capture
                    << " output=" << index << " element " << i;
              }
            } else {
              const T* e = expected.Data<T>();
              const T* a = actual.Data<T>();
              for (int64_t i = 0; i < count; ++i) {
                ASSERT_NEAR(a[i].ToFloat(), e[i].ToFloat(), kOutputTolerance * (1.0f + std::abs(e[i].ToFloat())))
                    << "hv=" << hv << " batch=" << batch << " tokens=" << tokens << " capture=" << with_capture
                    << " output=" << index << " element " << i;
              }
            }
          }
        }
      }
    }
  }
}

TEST(GatedDeltaNetTest, QwenS2PackedFloat16MatchesUnpacked) {
  TestQwenS2PackedParity<MLFloat16>();
}

TEST(GatedDeltaNetTest, QwenS2PackedBFloat16MatchesUnpacked) {
  TestQwenS2PackedParity<BFloat16>();
}

TEST(GatedDeltaNetTest, Recurrent_VerifyBatch) {
  if (NeedSkipGatedDeltaNetTest()) return;
  Geometry g{4, 1, 1, 2, kDim, kDim};
  RunCase(g, Options{}, MakeInputs(g, 29), 2e-2f, 2e-2f);
}

TEST(GatedDeltaNetTest, Recurrent_Float32) {
  if (NeedSkipGatedDeltaNetTest()) return;
  Geometry g{4, 1, 1, 2, 64, 32};
  RunTypedCase<float>(g, Options{}, MakeInputs(g, 149), 1e-4f, 1e-4f);
}

TEST(GatedDeltaNetTest, BFloat16UsesRecurrentFallback) {
  if (NeedSkipGatedDeltaNetTest()) return;
  Geometry g{64, 1, 1, 2, kDim, kDim};
  const Inputs in = MakeInputs(g, 151);
  RunTypedCase<BFloat16>(g, Options{}, in, 6e-3f, 2e-3f);
  {
    ScopedEnvironmentVariables scoped_env_vars{
        EnvVarMap{{"ORT_GDN_PLAN", "recurrent"}}};
    RunTypedCase<BFloat16>(g, Options{}, in, 6e-3f, 2e-3f);
  }
  if (!NeedSkipGatedDeltaNetSplitTest()) {
    ScopedEnvironmentVariables scoped_env_vars{
        EnvVarMap{{"ORT_GDN_PLAN", "chunked_split"}}};
    RunTypedCase<BFloat16>(g, Options{}, in, 6e-3f, 2e-3f);
  }
}

TEST(GatedDeltaNetTest, BFloat16ValuesOutsideFp16Range) {
  if (NeedSkipGatedDeltaNetTest()) return;
  Geometry g{64, 1, 1, 2, kDim, kDim};

  // Values above FP16 max finite (65504): 2^20 * 0.5 = 524288.0f would overflow to Inf if
  // narrowed through FP16.
  {
    Inputs in = MakeInputs(g, 159);
    const float large_scale = std::ldexp(1.0f, 20);
    for (float& x : in.v) x *= large_scale;
    for (float& x : in.state0) x *= large_scale;
    Options o;
    o.scale = std::ldexp(1.0f, -20) / std::sqrt(static_cast<float>(kDim));
    std::vector<OrtValue> fetches;
    RunTypedCase<BFloat16>(g, o, in, 6e-3f, 2e-3f * large_scale, false, &fetches);
    ASSERT_EQ(fetches.size(), 3u);
    const float* final_state = fetches[1].Get<Tensor>().Data<float>();
    float max_abs_state = 0.0f;
    for (int64_t i = 0; i < fetches[1].Get<Tensor>().Shape().Size(); ++i) {
      ASSERT_TRUE(std::isfinite(final_state[i]));
      max_abs_state = std::max(max_abs_state, std::abs(final_state[i]));
    }
    EXPECT_GT(max_abs_state, 65504.0f);
  }

  // Values below FP16 min subnormal (2^-24): 2^-30 would flush to 0 if narrowed through FP16.
  {
    Inputs in = MakeInputs(g, 163);
    const float small_scale = std::ldexp(1.0f, -30);
    for (float& x : in.v) x *= small_scale;
    for (float& x : in.state0) x *= small_scale;
    Options o;
    o.scale = std::ldexp(1.0f, 30) / std::sqrt(static_cast<float>(kDim));
    std::vector<OrtValue> fetches;
    RunTypedCase<BFloat16>(g, o, in, 6e-3f, 2e-3f * small_scale, false, &fetches);
    ASSERT_EQ(fetches.size(), 3u);
    const BFloat16* out = fetches[0].Get<Tensor>().Data<BFloat16>();
    float max_abs_out = 0.0f;
    for (int64_t i = 0; i < fetches[0].Get<Tensor>().Shape().Size(); ++i) {
      max_abs_out = std::max(max_abs_out, std::abs(out[i].ToFloat()));
    }
    EXPECT_GT(max_abs_out, 1e-2f);
  }
}

TEST(GatedDeltaNetTest, BFloat16OutputAvoidsFp16DoubleRounding) {
  if (NeedSkipGatedDeltaNetTest()) return;
  Geometry g{64, 1, 1, 2, kDim, kDim};
  Inputs in;
  in.q.assign(static_cast<size_t>(g.total_tokens) * g.hq * g.dk, 0.0f);
  in.k.assign(static_cast<size_t>(g.total_tokens) * g.hq * g.dk, 0.0f);
  in.v.assign(static_cast<size_t>(g.total_tokens) * g.hv * g.dv, 0.0f);
  in.decay.assign(static_cast<size_t>(g.total_tokens) * g.hv, 0.0f);
  in.beta.assign(static_cast<size_t>(g.total_tokens) * g.hv, 0.0f);
  in.state0.assign(static_cast<size_t>(g.batch) * g.hv * g.dv * g.dk, 0.0f);
  for (int t = 0; t < g.total_tokens; ++t) {
    in.q[static_cast<size_t>(t) * g.dk] = 1.0f;
  }
  for (int hv = 0; hv < g.hv; ++hv) {
    for (int c = 0; c < g.dv; ++c) {
      in.state0[(static_cast<size_t>(hv) * g.dv + c) * g.dk] = 1.0f;
    }
  }

  // 1 + 23 * 2^-11 = 1.01123046875 rounds directly to BFloat16 1.0078125 (0x3f81),
  // whereas rounding to FP16 first (1.01171875) and then to BFloat16 double-rounds to
  // 1.015625 (0x3f82).
  Options o;
  o.update_rule = "linear";
  o.scale = 1.01123046875f;
  std::vector<OrtValue> fetches;
  RunTypedCase<BFloat16>(g, o, in, 0.0f, 0.0f, false, &fetches);
  ASSERT_EQ(fetches.size(), 3u);
  const BFloat16 expected(1.0078125f);
  const BFloat16* out = fetches[0].Get<Tensor>().Data<BFloat16>();
  for (int64_t i = 0; i < fetches[0].Get<Tensor>().Shape().Size(); ++i) {
    ASSERT_EQ(out[i].val, expected.val) << "output element " << i;
  }
}

TEST(GatedDeltaNetTest, BFloat16PreservesFp32StateCancellation) {
  if (NeedSkipGatedDeltaNetTest()) return;
  Geometry g{64, 1, 1, 2, kDim, kDim};
  Inputs in;
  in.q.assign(static_cast<size_t>(g.total_tokens) * g.hq * g.dk, 0.0f);
  in.k.assign(static_cast<size_t>(g.total_tokens) * g.hq * g.dk, 0.0f);
  in.v.assign(static_cast<size_t>(g.total_tokens) * g.hv * g.dv, 0.0f);
  in.decay.assign(static_cast<size_t>(g.total_tokens) * g.hv, 0.0f);
  in.beta.assign(static_cast<size_t>(g.total_tokens) * g.hv, 0.0f);
  in.state0.assign(static_cast<size_t>(g.batch) * g.hv * g.dv * g.dk, 0.0f);
  for (int t = 0; t < g.total_tokens; ++t) {
    in.q[static_cast<size_t>(t) * g.dk + 0] = 1.0f;
    in.q[static_cast<size_t>(t) * g.dk + 1] = -1.0f;
  }
  for (int hv = 0; hv < g.hv; ++hv) {
    for (int c = 0; c < g.dv; ++c) {
      in.state0[(static_cast<size_t>(hv) * g.dv + c) * g.dk + 0] = 256.0f;
      in.state0[(static_cast<size_t>(hv) * g.dv + c) * g.dk + 1] = 257.0f;
    }
  }

  Options o;
  o.update_rule = "linear";
  o.qk_l2_norm = 0;
  o.scale = 1.0f;
  const BFloat16 expected(-1.0f);

  for (const char* plan_env : {"", "chunked_split"}) {
    if (std::string(plan_env) == "chunked_split" && NeedSkipGatedDeltaNetSplitTest()) continue;
    SCOPED_TRACE(plan_env);
    ScopedEnvironmentVariables scoped_env_vars{
        EnvVarMap{{"ORT_GDN_PLAN", plan_env}}};
    std::vector<OrtValue> fetches;
    RunTypedCase<BFloat16>(g, o, in, 0.0f, 0.0f, false, &fetches);
    ASSERT_EQ(fetches.size(), 3u);
    const BFloat16* out = fetches[0].Get<Tensor>().Data<BFloat16>();
    for (int64_t i = 0; i < fetches[0].Get<Tensor>().Shape().Size(); ++i) {
      ASSERT_EQ(out[i].val, expected.val) << "output element " << i;
    }
  }
}

TEST(GatedDeltaNetTest, BFloat16PreservesTinyFp32StateCancellation) {
  if (NeedSkipGatedDeltaNetTest()) return;
  Geometry g{64, 1, 1, 2, kDim, kDim};
  const float big = std::ldexp(1.0f, 125);
  const float tiny = std::ldexp(1.0f, -125);
  const float tiny_plus = tiny * (1.0f + std::ldexp(1.0f, -10));

  Options o;
  o.update_rule = "linear";
  o.qk_l2_norm = 0;
  o.scale = 1.0f;

  // Test both uniform tiny pairs (-64 * 2^-10 = -0.0625) and a mixed-magnitude column where
  // the first pair is q=(0,0), state=(1,0) and the remaining 63 pairs are tiny (-63 * 2^-10 =
  // -0.0615234375).
  for (bool mixed_column : {false, true}) {
    SCOPED_TRACE(mixed_column ? "mixed_column" : "uniform_tiny");
    Inputs in;
    in.q.assign(static_cast<size_t>(g.total_tokens) * g.hq * g.dk, 0.0f);
    in.k.assign(static_cast<size_t>(g.total_tokens) * g.hq * g.dk, 0.0f);
    in.v.assign(static_cast<size_t>(g.total_tokens) * g.hv * g.dv, 0.0f);
    in.decay.assign(static_cast<size_t>(g.total_tokens) * g.hv, 0.0f);
    in.beta.assign(static_cast<size_t>(g.total_tokens) * g.hv, 0.0f);
    in.state0.assign(static_cast<size_t>(g.batch) * g.hv * g.dv * g.dk, 0.0f);

    for (int t = 0; t < g.total_tokens; ++t) {
      for (int d = 0; d < g.dk; d += 2) {
        in.q[static_cast<size_t>(t) * g.dk + d] = big;
        in.q[static_cast<size_t>(t) * g.dk + d + 1] = -big;
      }
      if (mixed_column) {
        in.q[static_cast<size_t>(t) * g.dk + 0] = 0.0f;
        in.q[static_cast<size_t>(t) * g.dk + 1] = 0.0f;
      }
    }
    for (int hv = 0; hv < g.hv; ++hv) {
      for (int c = 0; c < g.dv; ++c) {
        for (int d = 0; d < g.dk; d += 2) {
          in.state0[(static_cast<size_t>(hv) * g.dv + c) * g.dk + d] = tiny;
          in.state0[(static_cast<size_t>(hv) * g.dv + c) * g.dk + d + 1] = tiny_plus;
        }
        if (mixed_column) {
          in.state0[(static_cast<size_t>(hv) * g.dv + c) * g.dk + 0] = 1.0f;
          in.state0[(static_cast<size_t>(hv) * g.dv + c) * g.dk + 1] = 0.0f;
        }
      }
    }

    const BFloat16 expected(mixed_column ? -0.0615234375f : -0.0625f);
    for (const char* plan_env : {"", "chunked_split"}) {
      if (std::string(plan_env) == "chunked_split" && NeedSkipGatedDeltaNetSplitTest()) continue;
      SCOPED_TRACE(plan_env);
      ScopedEnvironmentVariables scoped_env_vars{
          EnvVarMap{{"ORT_GDN_PLAN", plan_env}}};
      std::vector<OrtValue> fetches;
      RunTypedCase<BFloat16>(g, o, in, 0.0f, 0.0f, false, &fetches);
      ASSERT_EQ(fetches.size(), 3u);
      const BFloat16* out = fetches[0].Get<Tensor>().Data<BFloat16>();
      for (int64_t i = 0; i < fetches[0].Get<Tensor>().Shape().Size(); ++i) {
        ASSERT_EQ(out[i].val, expected.val) << "output element " << i;
      }
    }
  }
}

TEST(GatedDeltaNetTest, BFloat16NearFltMaxStateDoesNotOverflow) {
  if (NeedSkipGatedDeltaNetTest()) return;
  Geometry g{64, 1, 1, 2, kDim, kDim};
  Inputs in;
  in.q.assign(static_cast<size_t>(g.total_tokens) * g.hq * g.dk, 0.0f);
  in.k.assign(static_cast<size_t>(g.total_tokens) * g.hq * g.dk, 0.0f);
  in.v.assign(static_cast<size_t>(g.total_tokens) * g.hv * g.dv, 0.0f);
  in.decay.assign(static_cast<size_t>(g.total_tokens) * g.hv, 0.0f);
  in.beta.assign(static_cast<size_t>(g.total_tokens) * g.hv, 0.0f);
  in.state0.assign(static_cast<size_t>(g.batch) * g.hv * g.dv * g.dk, 0.0f);

  const float q0 = std::ldexp(1.0f, -120);
  const float max_f = std::numeric_limits<float>::max();
  for (int t = 0; t < g.total_tokens; ++t) {
    in.q[static_cast<size_t>(t) * g.dk + 0] = q0;
  }
  for (int hv = 0; hv < g.hv; ++hv) {
    for (int c = 0; c < g.dv; ++c) {
      in.state0[(static_cast<size_t>(hv) * g.dv + c) * g.dk + 0] = max_f;
    }
  }

  Options o;
  o.update_rule = "linear";
  o.qk_l2_norm = 0;
  o.scale = 1.0f;
  const BFloat16 expected(256.0f);

  for (const char* plan_env : {"", "chunked_split"}) {
    if (std::string(plan_env) == "chunked_split" && NeedSkipGatedDeltaNetSplitTest()) continue;
    SCOPED_TRACE(plan_env);
    ScopedEnvironmentVariables scoped_env_vars{
        EnvVarMap{{"ORT_GDN_PLAN", plan_env}}};
    std::vector<OrtValue> fetches;
    RunTypedCase<BFloat16>(g, o, in, 0.0f, 0.0f, false, &fetches);
    ASSERT_EQ(fetches.size(), 3u);
    const BFloat16* out = fetches[0].Get<Tensor>().Data<BFloat16>();
    for (int64_t i = 0; i < fetches[0].Get<Tensor>().Shape().Size(); ++i) {
      ASSERT_EQ(out[i].val, expected.val) << "output element " << i;
    }
    const float* final_state = fetches[1].Get<Tensor>().Data<float>();
    for (int64_t i = 0; i < fetches[1].Get<Tensor>().Shape().Size(); ++i) {
      ASSERT_TRUE(std::isfinite(final_state[i])) << "state element " << i;
    }
  }
}

TEST(GatedDeltaNetTest, BFloat16PreservesDeltaUpdateCancellation) {
  if (NeedSkipGatedDeltaNetTest()) return;
  Geometry g{64, 1, 1, 2, kDim, kDim};
  Inputs in;
  in.q.assign(static_cast<size_t>(g.total_tokens) * g.hq * g.dk, 0.0f);
  in.k.assign(static_cast<size_t>(g.total_tokens) * g.hq * g.dk, 0.0f);
  in.v.assign(static_cast<size_t>(g.total_tokens) * g.hv * g.dv, 0.0f);
  in.decay.assign(static_cast<size_t>(g.total_tokens) * g.hv, 0.0f);
  in.beta.assign(static_cast<size_t>(g.total_tokens) * g.hv, 1.0f);
  in.state0.assign(static_cast<size_t>(g.batch) * g.hv * g.dv * g.dk, 0.0f);

  for (int t = 0; t < g.total_tokens; ++t) {
    in.q[static_cast<size_t>(t) * g.dk + 0] = 1.0f;
    in.k[static_cast<size_t>(t) * g.dk + 0] = 1.0f;
    const float v_val = (t % 2 == 0) ? 1024.0f : 1.0f;
    for (int i = 0; i < g.hv * g.dv; ++i) {
      in.v[static_cast<size_t>(t) * g.hv * g.dv + i] = v_val;
    }
  }

  Options o;
  o.update_rule = "delta";
  o.qk_l2_norm = 0;
  o.scale = 1.0f;
  const BFloat16 expected_even(1024.0f);
  const BFloat16 expected_odd(1.0f);

  for (const char* plan_env : {"", "chunked_split"}) {
    if (std::string(plan_env) == "chunked_split" && NeedSkipGatedDeltaNetSplitTest()) continue;
    SCOPED_TRACE(plan_env);
    ScopedEnvironmentVariables scoped_env_vars{
        EnvVarMap{{"ORT_GDN_PLAN", plan_env}}};
    std::vector<OrtValue> fetches;
    RunTypedCase<BFloat16>(g, o, in, 0.0f, 0.0f, false, &fetches);
    ASSERT_EQ(fetches.size(), 3u);
    const BFloat16* out = fetches[0].Get<Tensor>().Data<BFloat16>();
    for (int t = 0; t < g.total_tokens; ++t) {
      const BFloat16 expected = (t % 2 == 0) ? expected_even : expected_odd;
      for (int i = 0; i < g.hv * g.dv; ++i) {
        ASSERT_EQ(out[static_cast<size_t>(t) * g.hv * g.dv + i].val, expected.val)
            << "token " << t << " element " << i;
      }
    }
    const float* final_state = fetches[1].Get<Tensor>().Data<float>();
    for (int hv = 0; hv < g.hv; ++hv) {
      for (int c = 0; c < g.dv; ++c) {
        ASSERT_EQ(final_state[(static_cast<size_t>(hv) * g.dv + c) * g.dk + 0], 1.0f);
      }
    }
  }
}

TEST(GatedDeltaNetTest, BFloat16PrecisionModesAndSessionOption) {
  if (NeedSkipGatedDeltaNetTest()) return;
  Geometry g{64, 1, 1, 2, kDim, kDim};
  const Inputs in = MakeInputs(g, 173);
  for (const char* mode : {"fp32", "fp16", "bf16"}) {
    SCOPED_TRACE(mode);
    ScopedEnvironmentVariables scoped_env_vars{
        EnvVarMap{{"ORT_GDN_BF16_PRECISION", mode}}};
    RunTypedCase<BFloat16>(g, Options{}, in, 6e-3f, 2e-3f);
  }

  // Session option overrides the environment variable, and invalid values are rejected.
  Inputs in_rounded = in;
  in_rounded.q = RoundToTensorType<BFloat16>(in.q);
  in_rounded.k = RoundToTensorType<BFloat16>(in.k);
  in_rounded.v = RoundToTensorType<BFloat16>(in.v);
  std::vector<float> ref_out, ref_state;
  Reference(g, Options{}, in_rounded, &ref_out, &ref_state);

  auto populate_tester = [&](OpTester& test) {
    AddCommonAttrs(test, Options{});
    test.AddInput<BFloat16>("query", {g.total_tokens, g.hq, g.dk}, ToTensorType<BFloat16>(in_rounded.q));
    test.AddInput<BFloat16>("key", {g.total_tokens, g.hq, g.dk}, ToTensorType<BFloat16>(in_rounded.k));
    test.AddInput<BFloat16>("value", {g.total_tokens, g.hv, g.dv}, ToTensorType<BFloat16>(in_rounded.v));
    test.AddOptionalInputEdge<int32_t>();
    test.AddInput<float>("decay", {g.total_tokens, g.hv}, in_rounded.decay);
    test.AddInput<float>("beta", {g.total_tokens, g.hv}, in_rounded.beta);
    test.AddInput<float>("initial_state", {g.batch, g.hv, g.dv, g.dk}, in_rounded.state0);
    test.AddOptionalInputEdge<float>();
    test.AddOptionalInputEdge<float>();
    test.AddOutput<BFloat16>("output", {g.total_tokens, g.hv, g.dv}, ToTensorType<BFloat16>(ref_out),
                             false, 6e-3f, 6e-3f);
    test.AddOutput<float>("final_state", {g.batch, g.hv, g.dv, g.dk}, ref_state, false, 2e-3f, 2e-3f);
    test.AddOutput<float>("state_update", {g.batch, 0}, {});
  };

  for (const char* mode : {"fp32", "fp16", "bf16"}) {
    SCOPED_TRACE(mode);
    ScopedEnvironmentVariables scoped_env_vars{
        EnvVarMap{{"ORT_GDN_BF16_PRECISION", "invalid_env_overridden_by_session"}}};
    SessionOptions session_options;
    ASSERT_STATUS_OK(session_options.config_options.AddConfigEntry(
        contrib::cuda::gated_delta_net::kGatedDeltaNetBf16PrecisionConfig, mode));
    OpTester test("GatedDeltaNet", 1, onnxruntime::kMSDomain);
    populate_tester(test);
    std::vector<std::unique_ptr<IExecutionProvider>> eps;
    eps.push_back(DefaultCudaExecutionProvider());
    test.Run(session_options, OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &eps);
  }

  for (const char* invalid_mode : {"invalid_mode", "high", "fast", "half", "1", "0", ""}) {
    SCOPED_TRACE(invalid_mode);
    SessionOptions bad_options;
    ASSERT_STATUS_OK(bad_options.config_options.AddConfigEntry(
        contrib::cuda::gated_delta_net::kGatedDeltaNetBf16PrecisionConfig, invalid_mode));
    OpTester test("GatedDeltaNet", 1, onnxruntime::kMSDomain);
    populate_tester(test);
    std::vector<std::unique_ptr<IExecutionProvider>> eps;
    eps.push_back(DefaultCudaExecutionProvider());
    test.Run(bad_options, OpTester::ExpectResult::kExpectFailure,
             "ep.cuda.gated_delta_net_bf16_precision must be one of: fp32, fp16, bf16", {}, nullptr,
             &eps);
  }
}

TEST(GatedDeltaNetTest, BFloat16Fp16ModeGuardsAndSplitEngineSelection) {
  if (NeedSkipGatedDeltaNetTest()) return;
  Geometry g{64, 1, 1, 2, kDim, kDim};

  for (const char* plan_env : {"", "chunked_split"}) {
    if (std::string(plan_env) == "chunked_split" && NeedSkipGatedDeltaNetSplitTest()) continue;
    SCOPED_TRACE(plan_env);

    // 1. Verify that both chunked and chunked_split actually execute the 10-mantissa-bit FP16
    // tile path when fp16 mode is selected: S = (1 + 2^-10 + 2^-12, 1, 0, ...) with q = (1, -1, 0, ...)
    // rounds S[0] to 1 in bf16 (7 mantissa bits -> 0), to 1 + 2^-10 in fp16 (10 mantissa bits ->
    // 2^-10), and preserves 1 + 2^-10 + 2^-12 in fp32 (24 significand bits -> 2^-10 + 2^-12).
    {
      Inputs in;
      in.q.assign(static_cast<size_t>(g.total_tokens) * g.hq * g.dk, 0.0f);
      in.k.assign(static_cast<size_t>(g.total_tokens) * g.hq * g.dk, 0.0f);
      in.v.assign(static_cast<size_t>(g.total_tokens) * g.hv * g.dv, 0.0f);
      in.decay.assign(static_cast<size_t>(g.total_tokens) * g.hv, 0.0f);
      in.beta.assign(static_cast<size_t>(g.total_tokens) * g.hv, 0.0f);
      in.state0.assign(static_cast<size_t>(g.batch) * g.hv * g.dv * g.dk, 0.0f);
      for (int t = 0; t < g.total_tokens; ++t) {
        in.q[static_cast<size_t>(t) * g.dk + 0] = 1.0f;
        in.q[static_cast<size_t>(t) * g.dk + 1] = -1.0f;
      }
      const float s0_val = 1.0f + std::ldexp(1.0f, -10) + std::ldexp(1.0f, -12);
      for (int hv = 0; hv < g.hv; ++hv) {
        for (int c = 0; c < g.dv; ++c) {
          in.state0[(static_cast<size_t>(hv) * g.dv + c) * g.dk + 0] = s0_val;
          in.state0[(static_cast<size_t>(hv) * g.dv + c) * g.dk + 1] = 1.0f;
        }
      }
      Options o;
      o.update_rule = "linear";
      o.qk_l2_norm = 0;
      o.scale = 1.0f;

      const std::pair<const char*, BFloat16> mode_expectations[] = {
          {"bf16", BFloat16(0.0f)},
          {"fp16", BFloat16(std::ldexp(1.0f, -10))},
          {"fp32", BFloat16(std::ldexp(1.0f, -10) + std::ldexp(1.0f, -12))},
      };
      for (const auto& [mode, expected] : mode_expectations) {
        SCOPED_TRACE(mode);
        ScopedEnvironmentVariables scoped_env_vars{
            EnvVarMap{{"ORT_GDN_PLAN", plan_env}, {"ORT_GDN_BF16_PRECISION", mode}}};
        std::vector<OrtValue> fetches;
        RunTypedCase<BFloat16>(g, o, in, 1e-2f, 1e-2f, false, &fetches);
        ASSERT_EQ(fetches.size(), 3u);
        const BFloat16* out = fetches[0].Get<Tensor>().Data<BFloat16>();
        for (int64_t i = 0; i < fetches[0].Get<Tensor>().Shape().Size(); ++i) {
          ASSERT_EQ(out[i].val, expected.val) << "mode=" << mode << " element " << i;
        }
      }
    }

    // 2. Intermediate product q @ k^T = 256 * 256 = 65536 (> FP16 max 65504) in fp16 mode must
    // fall back to the 3-slice BF16 path instead of overflowing to Inf.
    {
      ScopedEnvironmentVariables scoped_env_vars{
          EnvVarMap{{"ORT_GDN_PLAN", plan_env}, {"ORT_GDN_BF16_PRECISION", "fp16"}}};
      Inputs in;
      in.q.assign(static_cast<size_t>(g.total_tokens) * g.hq * g.dk, 0.0f);
      in.k.assign(static_cast<size_t>(g.total_tokens) * g.hq * g.dk, 0.0f);
      in.v.assign(static_cast<size_t>(g.total_tokens) * g.hv * g.dv, 1.0f);
      in.decay.assign(static_cast<size_t>(g.total_tokens) * g.hv, 0.0f);
      in.beta.assign(static_cast<size_t>(g.total_tokens) * g.hv, 1.0f);
      in.state0.assign(static_cast<size_t>(g.batch) * g.hv * g.dv * g.dk, 0.0f);
      for (int t = 0; t < g.total_tokens; ++t) {
        in.q[static_cast<size_t>(t) * g.dk + 0] = 256.0f;
        in.k[static_cast<size_t>(t) * g.dk + 0] = 256.0f;
      }
      Options o;
      o.update_rule = "linear";
      o.qk_l2_norm = 0;
      o.scale = 1.0f;
      std::vector<OrtValue> fetches;
      RunTypedCase<BFloat16>(g, o, in, 0.0f, 0.0f, false, &fetches);
      ASSERT_EQ(fetches.size(), 3u);
      const BFloat16* out = fetches[0].Get<Tensor>().Data<BFloat16>();
      ASSERT_EQ(out[0].val, BFloat16(65536.0f).val);
    }

    // 3. Intermediate update beta * v = 16 * 8192 = 131072 (> FP16 max 65504) in fp16 mode must
    // fall back to the 3-slice BF16 path instead of producing NaN/Inf.
    {
      ScopedEnvironmentVariables scoped_env_vars{
          EnvVarMap{{"ORT_GDN_PLAN", plan_env}, {"ORT_GDN_BF16_PRECISION", "fp16"}}};
      Inputs in;
      in.q.assign(static_cast<size_t>(g.total_tokens) * g.hq * g.dk, 0.0f);
      in.k.assign(static_cast<size_t>(g.total_tokens) * g.hq * g.dk, 0.0f);
      in.v.assign(static_cast<size_t>(g.total_tokens) * g.hv * g.dv, 8192.0f);
      in.decay.assign(static_cast<size_t>(g.total_tokens) * g.hv, 0.0f);
      in.beta.assign(static_cast<size_t>(g.total_tokens) * g.hv, 16.0f);
      in.state0.assign(static_cast<size_t>(g.batch) * g.hv * g.dv * g.dk, 0.0f);
      for (int t = 0; t < g.total_tokens; ++t) {
        in.q[static_cast<size_t>(t) * g.dk + 0] = 1.0f;
      }
      in.k[0] = 1.0f;
      Options o;
      o.update_rule = "delta";
      o.qk_l2_norm = 0;
      o.scale = 1.0f;
      std::vector<OrtValue> fetches;
      RunTypedCase<BFloat16>(g, o, in, 0.0f, 0.0f, false, &fetches);
      ASSERT_EQ(fetches.size(), 3u);
      const BFloat16* out = fetches[0].Get<Tensor>().Data<BFloat16>();
      for (int64_t i = 0; i < fetches[0].Get<Tensor>().Shape().Size(); ++i) {
        ASSERT_TRUE(std::isfinite(out[i].ToFloat())) << "output element " << i;
      }
      const float* final_state = fetches[1].Get<Tensor>().Data<float>();
      for (int64_t i = 0; i < fetches[1].Get<Tensor>().Shape().Size(); ++i) {
        ASSERT_TRUE(std::isfinite(final_state[i])) << "state element " << i;
      }
    }

    // 4. Tiny state 2^-30 (< FP16 min subnormal 2^-24) in fp16 mode must fall back to the
    // 3-slice BF16 path instead of rounding to zero.
    {
      ScopedEnvironmentVariables scoped_env_vars{
          EnvVarMap{{"ORT_GDN_PLAN", plan_env}, {"ORT_GDN_BF16_PRECISION", "fp16"}}};
      Inputs in;
      in.q.assign(static_cast<size_t>(g.total_tokens) * g.hq * g.dk, 0.0f);
      in.k.assign(static_cast<size_t>(g.total_tokens) * g.hq * g.dk, 0.0f);
      in.v.assign(static_cast<size_t>(g.total_tokens) * g.hv * g.dv, 0.0f);
      in.decay.assign(static_cast<size_t>(g.total_tokens) * g.hv, 0.0f);
      in.beta.assign(static_cast<size_t>(g.total_tokens) * g.hv, 0.0f);
      in.state0.assign(static_cast<size_t>(g.batch) * g.hv * g.dv * g.dk, 0.0f);
      const float tiny_s = std::ldexp(1.0f, -30);
      for (int t = 0; t < g.total_tokens; ++t) {
        in.q[static_cast<size_t>(t) * g.dk + 0] = 1.0f;
      }
      for (int hv = 0; hv < g.hv; ++hv) {
        for (int c = 0; c < g.dv; ++c) {
          in.state0[(static_cast<size_t>(hv) * g.dv + c) * g.dk + 0] = tiny_s;
        }
      }
      Options o;
      o.update_rule = "linear";
      o.qk_l2_norm = 0;
      o.scale = 1.0f;
      const BFloat16 expected(tiny_s);
      std::vector<OrtValue> fetches;
      RunTypedCase<BFloat16>(g, o, in, 0.0f, 0.0f, false, &fetches);
      ASSERT_EQ(fetches.size(), 3u);
      const BFloat16* out = fetches[0].Get<Tensor>().Data<BFloat16>();
      for (int64_t i = 0; i < fetches[0].Get<Tensor>().Shape().Size(); ++i) {
        ASSERT_EQ(out[i].val, expected.val) << "output element " << i;
      }

      // Also verify when the same column mixes an O(1) entry at row 0 (ignored by q = (0, ..., 1 at d=8))
      // and a tiny 2^-30 entry at row 8 (shared by the same thread tid=0).
      for (int t = 0; t < g.total_tokens; ++t) {
        in.q[static_cast<size_t>(t) * g.dk + 0] = 0.0f;
        in.q[static_cast<size_t>(t) * g.dk + 8] = 1.0f;
      }
      for (int hv = 0; hv < g.hv; ++hv) {
        for (int c = 0; c < g.dv; ++c) {
          in.state0[(static_cast<size_t>(hv) * g.dv + c) * g.dk + 0] = 1.0f;
          in.state0[(static_cast<size_t>(hv) * g.dv + c) * g.dk + 8] = tiny_s;
        }
      }
      fetches.clear();
      RunTypedCase<BFloat16>(g, o, in, 0.0f, 0.0f, false, &fetches);
      ASSERT_EQ(fetches.size(), 3u);
      out = fetches[0].Get<Tensor>().Data<BFloat16>();
      for (int64_t i = 0; i < fetches[0].Get<Tensor>().Shape().Size(); ++i) {
        ASSERT_EQ(out[i].val, expected.val) << "mixed-row output element " << i;
      }

      // Also verify a dense mixed-magnitude state with no zeros (s_flags == 2): every state
      // entry is 1 except row 16, which is set to 2^-30 or 2^-120 and selected by q = e_16.
      std::fill(in.q.begin(), in.q.end(), 0.0f);
      for (int t = 0; t < g.total_tokens; ++t) {
        in.q[static_cast<size_t>(t) * g.dk + 16] = 1.0f;
      }
      for (float dense_tiny : {std::ldexp(1.0f, -30), std::ldexp(1.0f, -120)}) {
        std::fill(in.state0.begin(), in.state0.end(), 1.0f);
        for (int hv = 0; hv < g.hv; ++hv) {
          for (int c = 0; c < g.dv; ++c) {
            in.state0[(static_cast<size_t>(hv) * g.dv + c) * g.dk + 16] = dense_tiny;
          }
        }
        const BFloat16 expected_dense(dense_tiny);
        fetches.clear();
        RunTypedCase<BFloat16>(g, o, in, 0.0f, 0.0f, false, &fetches);
        ASSERT_EQ(fetches.size(), 3u);
        out = fetches[0].Get<Tensor>().Data<BFloat16>();
        for (int64_t i = 0; i < fetches[0].Get<Tensor>().Shape().Size(); ++i) {
          ASSERT_EQ(out[i].val, expected_dense.val)
              << "dense mixed-magnitude output element " << i << " tiny=" << dense_tiny;
        }
      }
    }

    // 5. Normalized query (2^-30, 1, 0, ...) with oversized state (2^30, 0, ...) in fp16 mode:
    // K1 passes its guards, so when K2 rejects the oversized state it must recompute BF16
    // preparation data rather than widening an already-underflowed FP16 Qg tile.
    {
      Inputs in;
      in.q.assign(static_cast<size_t>(g.total_tokens) * g.hq * g.dk, 0.0f);
      in.k.assign(static_cast<size_t>(g.total_tokens) * g.hq * g.dk, 0.0f);
      in.v.assign(static_cast<size_t>(g.total_tokens) * g.hv * g.dv, 0.0f);
      in.decay.assign(static_cast<size_t>(g.total_tokens) * g.hv, 0.0f);
      in.beta.assign(static_cast<size_t>(g.total_tokens) * g.hv, 0.0f);
      in.state0.assign(static_cast<size_t>(g.batch) * g.hv * g.dv * g.dk, 0.0f);
      const float tiny_q = std::ldexp(1.0f, -30);
      const float huge_s = std::ldexp(1.0f, 30);
      for (int t = 0; t < g.total_tokens; ++t) {
        in.q[static_cast<size_t>(t) * g.dk + 0] = tiny_q;
        in.q[static_cast<size_t>(t) * g.dk + 1] = 1.0f;
      }
      for (int hv = 0; hv < g.hv; ++hv) {
        for (int c = 0; c < g.dv; ++c) {
          in.state0[(static_cast<size_t>(hv) * g.dv + c) * g.dk + 0] = huge_s;
        }
      }
      Options o;
      o.update_rule = "linear";
      o.qk_l2_norm = 1;
      o.scale = 1.0f;
      const BFloat16 expected(1.0f);
      std::vector<OrtValue> fp32_fetches, fp16_fetches;
      for (const char* mode : {"fp32", "fp16"}) {
        ScopedEnvironmentVariables scoped_env_vars{
            EnvVarMap{{"ORT_GDN_PLAN", plan_env}, {"ORT_GDN_BF16_PRECISION", mode}}};
        auto& fetches = std::string(mode) == "fp32" ? fp32_fetches : fp16_fetches;
        RunTypedCase<BFloat16>(g, o, in, 0.0f, 0.0f, false, &fetches);
        ASSERT_EQ(fetches.size(), 3u);
      }
      const BFloat16* out = fp16_fetches[0].Get<Tensor>().Data<BFloat16>();
      const BFloat16* fp32_out = fp32_fetches[0].Get<Tensor>().Data<BFloat16>();
      for (int64_t i = 0; i < fp16_fetches[0].Get<Tensor>().Shape().Size(); ++i) {
        ASSERT_EQ(out[i].val, expected.val) << "normalized-query fallback output element " << i;
        ASSERT_EQ(out[i].val, fp32_out[i].val) << "normalized-query fallback output element " << i;
      }
    }

    // 6. Decay g = -20 (Qg = exp(-20) < 2^-24) with oversized state (exp(20), 0, ...) in fp16
    // mode: K2 fallback must recompute BF16 preparation data so exp(-20) is not lost to FP16
    // underflow before multiplying by the state. Use 32 tokens so this remains a single chunk
    // even on SM120's 32-token fused chunked plan.
    for (const char* update_rule : {"gated", "gated_delta"}) {
      SCOPED_TRACE(update_rule);
      const Geometry g_single_chunk{32, 1, 1, 2, kDim, kDim};
      Inputs in;
      in.q.assign(static_cast<size_t>(g_single_chunk.total_tokens) * g_single_chunk.hq *
                      g_single_chunk.dk,
                  0.0f);
      in.k.assign(static_cast<size_t>(g_single_chunk.total_tokens) * g_single_chunk.hq *
                      g_single_chunk.dk,
                  0.0f);
      in.v.assign(static_cast<size_t>(g_single_chunk.total_tokens) * g_single_chunk.hv *
                      g_single_chunk.dv,
                  0.0f);
      in.decay.assign(static_cast<size_t>(g_single_chunk.total_tokens) * g_single_chunk.hv, 0.0f);
      in.beta.assign(static_cast<size_t>(g_single_chunk.total_tokens) * g_single_chunk.hv, 1.0f);
      in.state0.assign(static_cast<size_t>(g_single_chunk.batch) * g_single_chunk.hv *
                           g_single_chunk.dv * g_single_chunk.dk,
                       0.0f);
      for (int t = 0; t < g_single_chunk.total_tokens; ++t) {
        in.q[static_cast<size_t>(t) * g_single_chunk.dk + 0] = 1.0f;
        if (std::string(update_rule) == "gated_delta") {
          in.k[static_cast<size_t>(t) * g_single_chunk.dk + 0] = 0.0625f;
        }
      }
      if (std::string(update_rule) == "gated_delta") {
        std::fill(in.v.begin(), in.v.end(), 1.0f);
      }
      for (int hv = 0; hv < g_single_chunk.hv; ++hv) {
        in.decay[hv] = -20.0f;
        for (int c = 0; c < g_single_chunk.dv; ++c) {
          in.state0[(static_cast<size_t>(hv) * g_single_chunk.dv + c) * g_single_chunk.dk + 0] =
              std::exp(20.0f);
        }
      }
      Options o;
      o.update_rule = update_rule;
      o.qk_l2_norm = 0;
      o.scale = 1.0f;
      const BFloat16 expected_gated(
          BFloat16(std::exp(-20.0f)).ToFloat() * std::exp(20.0f));
      std::vector<OrtValue> fp32_fetches, fp16_fetches;
      for (const char* mode : {"fp32", "fp16"}) {
        ScopedEnvironmentVariables scoped_env_vars{
            EnvVarMap{{"ORT_GDN_PLAN", plan_env}, {"ORT_GDN_BF16_PRECISION", mode}}};
        auto& fetches = std::string(mode) == "fp32" ? fp32_fetches : fp16_fetches;
        RunTypedCase<BFloat16>(g_single_chunk, o, in, 1e-2f, 1e-2f, false, &fetches);
        ASSERT_EQ(fetches.size(), 3u);
      }
      const BFloat16* out = fp16_fetches[0].Get<Tensor>().Data<BFloat16>();
      const BFloat16* fp32_out = fp32_fetches[0].Get<Tensor>().Data<BFloat16>();
      for (int64_t i = 0; i < fp16_fetches[0].Get<Tensor>().Shape().Size(); ++i) {
        if (std::string(update_rule) == "gated") {
          ASSERT_EQ(out[i].val, expected_gated.val) << "decay fallback output element " << i;
        } else {
          ASSERT_GT(std::abs(out[i].ToFloat()), 0.5f) << "decay fallback output element " << i;
        }
        ASSERT_EQ(out[i].val, fp32_out[i].val) << "decay fallback output element " << i;
      }
      const float* state = fp16_fetches[1].Get<Tensor>().Data<float>();
      const float* fp32_state = fp32_fetches[1].Get<Tensor>().Data<float>();
      for (int64_t i = 0; i < fp16_fetches[1].Get<Tensor>().Shape().Size(); ++i) {
        ASSERT_EQ(state[i], fp32_state[i]) << "decay fallback state element " << i;
      }
    }

    // 7. Multi-chunk gated_delta with bounded nonzero Q/K/V/state0 that stays on the FP16
    // fast path across all chunks (validating the P U output term and Kd^T U state update).
    for (int qk_l2_norm : {0, 1}) {
      SCOPED_TRACE(MakeString("qk_l2_norm=", qk_l2_norm));
      const Geometry g_multi{130, 1, 1, 2, kDim, kDim};
      std::mt19937 rng(20261024u + static_cast<uint32_t>(qk_l2_norm));
      std::uniform_real_distribution<float> unit(0.25f, 1.0f);
      auto signed_bounded = [&](float scale) {
        const float mag = scale * unit(rng);
        return (rng() & 1u) != 0u ? mag : -mag;
      };
      Inputs in;
      in.q.resize(static_cast<size_t>(g_multi.total_tokens) * g_multi.hq * g_multi.dk);
      in.k.resize(static_cast<size_t>(g_multi.total_tokens) * g_multi.hq * g_multi.dk);
      in.v.resize(static_cast<size_t>(g_multi.total_tokens) * g_multi.hv * g_multi.dv);
      in.decay.resize(static_cast<size_t>(g_multi.total_tokens) * g_multi.hv);
      in.beta.resize(static_cast<size_t>(g_multi.total_tokens) * g_multi.hv);
      in.state0.resize(static_cast<size_t>(g_multi.batch) * g_multi.hv * g_multi.dv * g_multi.dk);
      for (float& x : in.q) x = signed_bounded(0.25f);
      // Keep |k_i| in [0.02, 0.08] <= 1/sqrt(128) (~0.088388) so unnormalized retrieval also
      // stays on the FP16 path without triggering fallback.
      for (float& x : in.k) x = signed_bounded(0.08f);
      for (float& x : in.v) x = signed_bounded(0.25f);
      for (float& x : in.decay) x = -0.005f * unit(rng);
      for (float& x : in.beta) x = 0.1f + 0.1f * unit(rng);
      // Keep state0 positive in [1.0, 1.5] with moderate decay/beta so every state entry stays
      // well inside [2^-14, 256] across all chunk boundaries and every chunk uses the FP16 path.
      for (float& x : in.state0) x = 1.0f + 0.5f * unit(rng);

      Options o;
      o.update_rule = "gated_delta";
      o.qk_l2_norm = qk_l2_norm;

      std::vector<OrtValue> fp32_fetches, fp16_fetches;
      for (const char* mode : {"fp32", "fp16"}) {
        ScopedEnvironmentVariables scoped_env_vars{
            EnvVarMap{{"ORT_GDN_PLAN", plan_env}, {"ORT_GDN_BF16_PRECISION", mode}}};
        auto& fetches = std::string(mode) == "fp32" ? fp32_fetches : fp16_fetches;
        RunTypedCase<BFloat16>(g_multi, o, in, 5e-3f, 2e-3f, false, &fetches);
        ASSERT_EQ(fetches.size(), 3u);
      }
      const float* fp16_state = fp16_fetches[1].Get<Tensor>().Data<float>();
      const float* fp32_state = fp32_fetches[1].Get<Tensor>().Data<float>();
      bool any_state_diff = false;
      for (int64_t i = 0; i < fp16_fetches[1].Get<Tensor>().Shape().Size(); ++i) {
        ASSERT_GE(std::abs(fp16_state[i]), std::ldexp(1.0f, -14)) << "state element " << i;
        ASSERT_LE(std::abs(fp16_state[i]), 256.0f) << "state element " << i;
        if (fp16_state[i] != fp32_state[i]) {
          any_state_diff = true;
        }
      }
      ASSERT_TRUE(any_state_diff) << "expected multi-chunk fp16 fast path, not fp32 fallback";
    }
  }
}

TEST(GatedDeltaNetTest, BFloat16Fp16ModeRetrievalInverseGuards) {
  if (NeedSkipGatedDeltaNetTest()) return;
  const Geometry g{64, 1, 1, 2, kDim, kDim};

  for (const char* plan_env : {"", "chunked_split"}) {
    if (std::string(plan_env) == "chunked_split" && NeedSkipGatedDeltaNetSplitTest()) continue;
    for (const char* update_rule : {"delta", "gated_delta"}) {
      for (int scenario = 0; scenario < 3; ++scenario) {
        SCOPED_TRACE(MakeString("plan=", plan_env, " rule=", update_rule, " scenario=", scenario));
        const bool negative_beta = scenario != 0;
        const bool normalize = scenario == 2;
        const int active_tokens = negative_beta ? (normalize ? 20 : 48) : 4;
        const float key = negative_beta && !normalize ? 0.0625f : 1.0f;
        Inputs in;
        in.q.assign(static_cast<size_t>(g.total_tokens) * g.hq * g.dk, 0.0f);
        in.k.assign(static_cast<size_t>(g.total_tokens) * g.hq * g.dk, 0.0f);
        in.v.assign(static_cast<size_t>(g.total_tokens) * g.hv * g.dv, 1.0f);
        in.decay.assign(static_cast<size_t>(g.total_tokens) * g.hv, 0.0f);
        in.beta.assign(static_cast<size_t>(g.total_tokens) * g.hv, negative_beta ? -1.0f : 1.0f);
        in.state0.assign(static_cast<size_t>(g.batch) * g.hv * g.dv * g.dk, 0.0f);
        for (int t = 0; t < g.total_tokens; ++t) {
          in.q[static_cast<size_t>(t) * g.dk] = 1.0f;
          if (t < active_tokens) {
            for (int d = 0; d < (normalize ? 1 : g.dk); ++d) {
              in.k[static_cast<size_t>(t) * g.dk + d] = key;
            }
          }
        }
        Options o;
        o.update_rule = update_rule;
        o.qk_l2_norm = normalize ? 1 : 0;
        o.scale = 1.0f;

        // Four unnormalized all-one keys overflow the inverse despite |k_i| <= 1.
        // Negative beta makes even norm-bounded keys amplify the inverse exponentially.
        std::vector<OrtValue> fp32_fetches, fp16_fetches;
        for (const char* mode : {"fp32", "fp16"}) {
          ScopedEnvironmentVariables scoped_env_vars{
              EnvVarMap{{"ORT_GDN_PLAN", plan_env}, {"ORT_GDN_BF16_PRECISION", mode}}};
          auto& fetches = std::string(mode) == "fp32" ? fp32_fetches : fp16_fetches;
          RunTypedCase<BFloat16>(g, o, in, 2e-2f, 2e-2f, false, &fetches);
          ASSERT_EQ(fetches.size(), 3u);
        }
        const Tensor& output = fp16_fetches[0].Get<Tensor>();
        const Tensor& state = fp16_fetches[1].Get<Tensor>();
        for (int64_t i = 0; i < output.Shape().Size(); ++i) {
          const BFloat16 actual = output.Data<BFloat16>()[i];
          ASSERT_TRUE(std::isfinite(actual.ToFloat())) << "output element " << i;
          EXPECT_EQ(actual.val, fp32_fetches[0].Get<Tensor>().Data<BFloat16>()[i].val)
              << "output element " << i;
        }
        for (int64_t i = 0; i < state.Shape().Size(); ++i) {
          const float actual = state.Data<float>()[i];
          ASSERT_TRUE(std::isfinite(actual)) << "state element " << i;
          EXPECT_EQ(actual, fp32_fetches[1].Get<Tensor>().Data<float>()[i]) << "state element " << i;
        }
      }
    }
  }
}

TEST(GatedDeltaNetTest, BFloat16SplitPreservesMultiChunkDecay) {
  if (NeedSkipGatedDeltaNetSplitTest()) return;
  ScopedEnvironmentVariables scoped_env_vars{
      EnvVarMap{{"ORT_GDN_PLAN", "chunked_split"}}};

  constexpr int total_tokens = 65536;
  constexpr float raw_decay = -1e-5f;
  const float expected_state = std::exp(raw_decay * static_cast<float>(total_tokens));

  OpTester test("GatedDeltaNet", 1, onnxruntime::kMSDomain);
  Options o;
  o.update_rule = "gated";
  o.qk_l2_norm = 0;
  o.scale = 1.0f;
  AddCommonAttrs(test, o);

  const std::vector<BFloat16> zero_qkv(static_cast<size_t>(total_tokens) * kDim, BFloat16(0.0f));
  const std::vector<float> decay(total_tokens, raw_decay);
  const std::vector<float> state0(static_cast<size_t>(kDim) * kDim, 1.0f);
  const std::vector<float> ref_state(static_cast<size_t>(kDim) * kDim, expected_state);

  test.AddInput<BFloat16>("query", {total_tokens, 1, kDim}, zero_qkv);
  test.AddInput<BFloat16>("key", {total_tokens, 1, kDim}, zero_qkv);
  test.AddInput<BFloat16>("value", {total_tokens, 1, kDim}, zero_qkv);
  test.AddOptionalInputEdge<int32_t>();
  test.AddInput<float>("decay", {total_tokens, 1}, decay);
  test.AddOptionalInputEdge<float>();
  test.AddInput<float>("initial_state", {1, 1, kDim, kDim}, state0);
  test.AddOptionalInputEdge<float>();
  test.AddOptionalInputEdge<float>();
  test.AddOutput<BFloat16>("output", {total_tokens, 1, kDim}, zero_qkv, /*sort_output=*/false, 0.0f, 0.0f);
  test.AddOutput<float>("final_state", {1, 1, kDim, kDim}, ref_state, /*sort_output=*/false, 1e-3f, 1e-3f);
  test.AddOutput<float>("state_update", {1, 0}, {});

  std::vector<std::unique_ptr<IExecutionProvider>> eps;
  eps.push_back(DefaultCudaExecutionProvider());
  test.Run(OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &eps);
}

// A nonzero state far below the fp16 guard range makes the fp16-mode split engine redo the chunk
// with the exact BF16 fallback after K1 has accepted it. That path re-reads decay and beta from
// the original inputs, so it must honour gates stored in the input type.
TEST(GatedDeltaNetTest, BFloat16Fp16SplitStateFallbackReadsInputTypeGates) {
  if (NeedSkipGatedDeltaNetSplitTest()) return;
  ScopedEnvironmentVariables scoped_env_vars{
      EnvVarMap{{"ORT_GDN_PLAN", "chunked_split"}, {"ORT_GDN_BF16_PRECISION", "fp16"}}};

  Geometry g{64, 1, 1, 2, kDim, kDim};
  Inputs in = MakeInputs(g, 173);
  in.decay = RoundToTensorType<BFloat16>(in.decay);
  in.beta = RoundToTensorType<BFloat16>(in.beta);
  for (float& x : in.state0) x *= 1.0e-8f;

  for (const std::string rule : {"gated_delta", "gated", "delta"}) {
    SCOPED_TRACE(rule);
    Options o;
    o.update_rule = rule;
    o.gate_activation = rule == "delta" ? "none" : "softplus";
    o.beta_activation = "sigmoid";
    // Normalized keys keep K1 on the fp16 path, so only the K2 state guard rejects the chunk.
    o.qk_l2_norm = 1;
    std::vector<OrtValue> float_gates, input_type_gates;
    RunTypedCase<BFloat16>(g, o, in, 6e-3f, 2e-3f, false, &float_gates);
    o.gates_in_input_type = true;
    RunTypedCase<BFloat16>(g, o, in, 6e-3f, 2e-3f, false, &input_type_gates);
    ASSERT_EQ(float_gates.size(), input_type_gates.size());
    for (size_t i = 0; i < float_gates.size(); ++i) {
      const Tensor& expected = float_gates[i].Get<Tensor>();
      const Tensor& actual = input_type_gates[i].Get<Tensor>();
      ASSERT_EQ(expected.Shape(), actual.Shape());
      ASSERT_EQ(expected.SizeInBytes(), actual.SizeInBytes());
      if (expected.SizeInBytes() != 0) {
        EXPECT_EQ(std::memcmp(expected.DataRaw(), actual.DataRaw(), expected.SizeInBytes()), 0)
            << "output=" << i;
      }
    }
  }
}

// One token per request drives the warp-specialised decode kernel, a separate instantiation
// from the chunk loop the case above exercises.
TEST(GatedDeltaNetTest, BFloat16SingleTokenDecode) {
  if (NeedSkipGatedDeltaNetTest()) return;
  Geometry g{3, 3, 1, 2, kDim, kDim};
  RunTypedCase<BFloat16>(g, Options{}, MakeInputs(g, 153), 6e-3f, 2e-3f);
}

TEST(GatedDeltaNetTest, BFloat16RaggedUnequalLengths) {
  if (NeedSkipGatedDeltaNetTest()) return;
  Geometry g{200, 3, 1, 2, kDim, kDim};
  Inputs in = MakeInputs(g, 157);
  in.cu_seqlens = {0, 40, 150, 200};
  RunTypedCase<BFloat16>(g, Options{}, in, 6e-3f, 2e-3f);
}

TEST(GatedDeltaNetTest, Recurrent_SmallHeadSizes) {
  if (NeedSkipGatedDeltaNetTest()) return;
  Geometry g{4, 1, 1, 2, 64, 32};  // shapes the chunked engine rejects
  RunCase(g, Options{}, MakeInputs(g, 31), 2e-2f, 2e-2f);
}

TEST(GatedDeltaNetTest, Recurrent_SingleValueChannelWithQkNormalization) {
  if (NeedSkipGatedDeltaNetTest()) return;
  Geometry g{4, 1, 1, 1, 64, 1};
  Options options;
  options.qk_l2_norm = 1;
  RunCase(g, options, MakeInputs(g, 37), 2e-2f, 2e-2f);
}

TEST(GatedDeltaNetTest, Recurrent_GenericSingleValueChannelWithQkNormalization) {
  if (NeedSkipGatedDeltaNetTest()) return;
  Geometry g{4, 1, 1, 1, 96, 1};
  Options options;
  options.qk_l2_norm = 1;
  RunCase(g, options, MakeInputs(g, 139), 2e-2f, 2e-2f);
}

TEST(GatedDeltaNetTest, Ragged_MixedPrefillKeepsDecodeArithmeticStable) {
  if (NeedSkipGatedDeltaNetTest()) return;
  Geometry mixed_geometry{65, 2, 1, 2, kDim, kDim};
  Inputs mixed_inputs = MakeInputs(mixed_geometry, 60);
  mixed_inputs.cu_seqlens = {0, 64, 65};

  std::vector<OrtValue> mixed_fetches;
  RunCase(mixed_geometry, Options{}, mixed_inputs, 3e-2f, 3e-2f, false, &mixed_fetches);

  Geometry decode_geometry{1, 1, 1, 2, kDim, kDim};
  Inputs decode_inputs;
  const size_t qk_row = static_cast<size_t>(decode_geometry.hq) * kDim;
  const size_t v_row = static_cast<size_t>(decode_geometry.hv) * kDim;
  const size_t state_row = static_cast<size_t>(decode_geometry.hv) * kDim * kDim;
  decode_inputs.q.assign(mixed_inputs.q.end() - qk_row, mixed_inputs.q.end());
  decode_inputs.k.assign(mixed_inputs.k.end() - qk_row, mixed_inputs.k.end());
  decode_inputs.v.assign(mixed_inputs.v.end() - v_row, mixed_inputs.v.end());
  decode_inputs.decay.assign(mixed_inputs.decay.end() - decode_geometry.hv,
                             mixed_inputs.decay.end());
  decode_inputs.beta.assign(mixed_inputs.beta.end() - decode_geometry.hv,
                            mixed_inputs.beta.end());
  decode_inputs.state0.assign(mixed_inputs.state0.end() - state_row, mixed_inputs.state0.end());
  decode_inputs.a_log = mixed_inputs.a_log;
  decode_inputs.dt_bias = mixed_inputs.dt_bias;

  std::vector<OrtValue> decode_fetches;
  RunCase(decode_geometry, Options{}, decode_inputs, 2e-2f, 2e-2f, false, &decode_fetches);

  ASSERT_EQ(mixed_fetches.size(), 3u);
  ASSERT_EQ(decode_fetches.size(), 3u);
  const auto* mixed_output = mixed_fetches[0].Get<Tensor>().Data<MLFloat16>() +
                             static_cast<size_t>(64) * decode_geometry.hv * kDim;
  const auto* decode_output = decode_fetches[0].Get<Tensor>().Data<MLFloat16>();
  for (size_t i = 0; i < v_row; ++i) {
    ASSERT_EQ(mixed_output[i].val, decode_output[i].val) << "output element " << i;
  }
  const auto* mixed_state = mixed_fetches[1].Get<Tensor>().Data<float>() + state_row;
  const auto* decode_state = decode_fetches[1].Get<Tensor>().Data<float>();
  for (size_t i = 0; i < state_row; ++i) {
    ASSERT_EQ(mixed_state[i], decode_state[i]) << "state element " << i;
  }
}

// A mixed ragged call captures zero, partial, and full-capacity prefixes. Replaying the packed
// factors from the incoming state must exactly match an independent recurrent run for every
// prefix of the full-capacity row.
TEST(GatedDeltaNetTest, Ragged_CompactReplayMatchesSequentialPrefixes) {
  if (NeedSkipGatedDeltaNetTest()) return;
  constexpr int kPrefillTokens = 128;
  constexpr int kCapacity = 8;
  constexpr int kPartial = 4;
  Geometry g{kPrefillTokens + 5 + kCapacity, 4, 1, 2, kDim, kDim};
  Options options;
  options.gate_activation = "softplus";
  options.beta_activation = "sigmoid";
  options.qk_l2_norm = 1;
  options.state_update_capacity = kCapacity;

  Inputs in = MakeInputs(g, 79);
  in.cu_seqlens = {0, 0, kPrefillTokens, kPrefillTokens + 5, g.total_tokens};
  in.capture_count = {0, 0, kPartial, kCapacity};

  std::vector<OrtValue> fetches;
  RunCase(g, options, in, 3e-2f, 3e-2f, false, &fetches);
  ASSERT_EQ(fetches.size(), 3u);

  ScopedEnvironmentVariables scoped_env_vars{
      EnvVarMap{{"ORT_GDN_PLAN", "recurrent"}}};
  std::vector<OrtValue> recurrent_fetches;
  RunCase(g, options, in, 3e-2f, 3e-2f, false, &recurrent_fetches);
  ASSERT_EQ(recurrent_fetches.size(), 3u);

  const Tensor& output_tensor = fetches[0].Get<Tensor>();
  const Tensor& recurrent_output_tensor = recurrent_fetches[0].Get<Tensor>();
  ASSERT_EQ(output_tensor.Shape(), recurrent_output_tensor.Shape());
  const MLFloat16* output_data = output_tensor.Data<MLFloat16>();
  const MLFloat16* recurrent_output_data = recurrent_output_tensor.Data<MLFloat16>();
  for (int64_t i = 0; i < output_tensor.Shape().Size(); ++i) {
    ASSERT_NEAR(output_data[i].ToFloat(), recurrent_output_data[i].ToFloat(), 3e-2f)
        << "output element " << i;
  }

  const Tensor& final_state_tensor = fetches[1].Get<Tensor>();
  const Tensor& recurrent_final_state_tensor = recurrent_fetches[1].Get<Tensor>();
  ASSERT_EQ(final_state_tensor.Shape(), recurrent_final_state_tensor.Shape());
  const float* final_state_data = final_state_tensor.Data<float>();
  const float* recurrent_final_state_data = recurrent_final_state_tensor.Data<float>();
  for (int64_t i = 0; i < final_state_tensor.Shape().Size(); ++i) {
    ASSERT_NEAR(final_state_data[i], recurrent_final_state_data[i], 3e-2f)
        << "final_state element " << i;
  }

  const Tensor& state_update_tensor = fetches[2].Get<Tensor>();
  const Tensor& recurrent_state_update_tensor = recurrent_fetches[2].Get<Tensor>();
  const int64_t decay_elements = static_cast<int64_t>(kCapacity) * g.hv;
  const int64_t key_elements = static_cast<int64_t>(kCapacity) * g.hq * g.dk;
  const int64_t delta_elements = static_cast<int64_t>(kCapacity) * g.hv * g.dv;
  const int64_t row_width = decay_elements + key_elements + delta_elements;
  EXPECT_EQ(state_update_tensor.Shape(), TensorShape({g.batch, row_width}));
  EXPECT_EQ(state_update_tensor.DataType(), DataTypeImpl::GetType<float>());

  const size_t state_head_size = static_cast<size_t>(g.dv) * g.dk;
  const size_t state_row_size = static_cast<size_t>(g.hv) * state_head_size;
  Options prefix_options = options;
  prefix_options.state_update_capacity = 0;
  for (int verify_batch : {2, 3}) {
    const int capture_count = in.capture_count[verify_batch];
    const float* row = state_update_tensor.Data<float>() + verify_batch * row_width;
    const float* recurrent_row =
        recurrent_state_update_tensor.Data<float>() + verify_batch * row_width;
    for (int t = 0; t < capture_count; ++t) {
      for (int i = 0; i < g.hv; ++i) {
        EXPECT_NEAR(row[static_cast<int64_t>(t) * g.hv + i],
                    recurrent_row[static_cast<int64_t>(t) * g.hv + i], 1e-5f);
      }
      for (int i = 0; i < g.hq * g.dk; ++i) {
        EXPECT_NEAR(row[decay_elements + static_cast<int64_t>(t) * g.hq * g.dk + i],
                    recurrent_row[decay_elements + static_cast<int64_t>(t) * g.hq * g.dk + i],
                    1e-5f);
      }
      for (int i = 0; i < g.hv * g.dv; ++i) {
        EXPECT_NEAR(row[decay_elements + key_elements +
                        static_cast<int64_t>(t) * g.hv * g.dv + i],
                    recurrent_row[decay_elements + key_elements +
                                  static_cast<int64_t>(t) * g.hv * g.dv + i],
                    1e-5f);
      }
    }

    std::vector<float> replay(in.state0.begin() + verify_batch * state_row_size,
                              in.state0.begin() + (verify_batch + 1) * state_row_size);
    const int verify_start = in.cu_seqlens[verify_batch];
    auto copy_tokens = [verify_start](const std::vector<float>& source, int token_width, int count) {
      const auto first = source.begin() + static_cast<ptrdiff_t>(verify_start) * token_width;
      return std::vector<float>(first, first + static_cast<ptrdiff_t>(count) * token_width);
    };

    for (int t = 0; t < capture_count; ++t) {
      for (int hv = 0; hv < g.hv; ++hv) {
        const int hk = hv * g.hq / g.hv;
        const size_t decay_head = static_cast<size_t>(t) * g.hv + hv;
        const size_t key_head = static_cast<size_t>(t) * g.hq + hk;
        const size_t delta_head = static_cast<size_t>(t) * g.hv + hv;
        float* state = replay.data() + static_cast<size_t>(hv) * state_head_size;
        for (int c = 0; c < g.dv; ++c) {
          for (int r = 0; r < g.dk; ++r) {
            const size_t i = static_cast<size_t>(c) * g.dk + r;
            state[i] = std::fma(
                row[decay_elements + key_head * g.dk + r],
                row[decay_elements + key_elements + delta_head * g.dv + c],
                state[i] * row[decay_head]);
          }
        }
      }

      Geometry prefix_geometry{t + 1, 1, g.hq, g.hv, g.dk, g.dv};
      Inputs prefix_inputs;
      prefix_inputs.q = copy_tokens(in.q, g.hq * g.dk, t + 1);
      prefix_inputs.k = copy_tokens(in.k, g.hq * g.dk, t + 1);
      prefix_inputs.v = copy_tokens(in.v, g.hv * g.dv, t + 1);
      prefix_inputs.decay = copy_tokens(in.decay, g.hv, t + 1);
      prefix_inputs.beta = copy_tokens(in.beta, g.hv, t + 1);
      prefix_inputs.state0.assign(in.state0.begin() + verify_batch * state_row_size,
                                  in.state0.begin() + (verify_batch + 1) * state_row_size);
      prefix_inputs.a_log = in.a_log;
      prefix_inputs.dt_bias = in.dt_bias;

      std::vector<OrtValue> prefix_fetches;
      RunCase(prefix_geometry, prefix_options, prefix_inputs, 2e-2f, 2e-2f, false,
              &prefix_fetches);
      ASSERT_EQ(prefix_fetches.size(), 3u);
      const float* expected = prefix_fetches[1].Get<Tensor>().Data<float>();
      for (size_t i = 0; i < state_row_size; ++i) {
        ASSERT_EQ(replay[i], expected[i])
            << "batch " << verify_batch << " captured prefix " << t + 1
            << " state element " << i;
      }
    }
  }
}

// initial_state and final_state may be the same allocation. Feeding a run's state output
// back in as the next run's input must reproduce one long run.
TEST(GatedDeltaNetTest, TwoCallContinuationMatchesSingleRun) {
  if (NeedSkipGatedDeltaNetTest()) return;
  constexpr int kFirst = 64, kSecond = 64;
  Geometry g_all{kFirst + kSecond, 1, 1, 2, kDim, kDim};
  Inputs in = MakeInputs(g_all, 41);

  std::vector<float> out_all, state_all;
  Reference(g_all, Options{}, in, &out_all, &state_all);

  Geometry g1{kFirst, 1, 1, 2, kDim, kDim};
  Inputs in1 = in;
  in1.q.resize(static_cast<size_t>(kFirst) * g1.hq * g1.dk);
  in1.k.resize(static_cast<size_t>(kFirst) * g1.hq * g1.dk);
  in1.v.resize(static_cast<size_t>(kFirst) * g1.hv * g1.dv);
  in1.decay.resize(static_cast<size_t>(kFirst) * g1.hv);
  in1.beta.resize(static_cast<size_t>(kFirst) * g1.hv);
  std::vector<float> out1, state1;
  Reference(g1, Options{}, in1, &out1, &state1);

  Geometry g2{kSecond, 1, 1, 2, kDim, kDim};
  Inputs in2;
  in2.q.assign(in.q.begin() + static_cast<size_t>(kFirst) * g1.hq * g1.dk, in.q.end());
  in2.k.assign(in.k.begin() + static_cast<size_t>(kFirst) * g1.hq * g1.dk, in.k.end());
  in2.v.assign(in.v.begin() + static_cast<size_t>(kFirst) * g1.hv * g1.dv, in.v.end());
  in2.decay.assign(in.decay.begin() + static_cast<size_t>(kFirst) * g1.hv, in.decay.end());
  in2.beta.assign(in.beta.begin() + static_cast<size_t>(kFirst) * g1.hv, in.beta.end());
  in2.state0 = state1;  // the first call's output state
  std::vector<float> out2, state2;
  Reference(g2, Options{}, in2, &out2, &state2);

  for (size_t i = 0; i < state_all.size(); ++i) {
    ASSERT_NEAR(state_all[i], state2[i], 1e-4f) << "state element " << i;
  }

  // And the operator agrees with the continuation on the device.
  RunCase(g2, Options{}, in2, 3e-2f, 3e-2f);
}

// A nonzero element offset binds the query/key/value (input) or output tensors that many elements past the start of
// a larger device buffer: a valid view whose address is not 16-byte aligned.
template <typename T = MLFloat16>
void RunAliasedStateIoBindingCase(int total_tokens, std::unique_ptr<IExecutionProvider> ep,
                                  const char* execution_provider_type, const Options& options = Options{},
                                  size_t input_element_offset = 0, size_t output_element_offset = 0,
                                  [[maybe_unused]] bool expect_single_subgroup = false,
                                  const SessionOptions& session_options = SessionOptions{}) {
  ASSERT_NE(ep, nullptr);

  constexpr int kIoElemType = std::is_same_v<T, BFloat16> ? ONNX_NAMESPACE::TensorProto_DataType_BFLOAT16
                                                          : ONNX_NAMESPACE::TensorProto_DataType_FLOAT16;
  Geometry geometry{total_tokens, 1, 1, 2, kDim, kDim};
  Inputs inputs = MakeInputs(geometry, static_cast<uint32_t>(total_tokens) + 163);
  inputs.q = RoundToTensorType<T>(inputs.q);
  inputs.k = RoundToTensorType<T>(inputs.k);
  inputs.v = RoundToTensorType<T>(inputs.v);
  std::vector<float> first_output, first_state;
  Reference(geometry, options, inputs, &first_output, &first_state);
  Inputs second_inputs = inputs;
  second_inputs.state0 = first_state;
  std::vector<float> expected_output, expected_state;
  Reference(geometry, options, second_inputs, &expected_output, &expected_state);

  std::unordered_map<std::string, int> domain_to_version = {{kMSDomain, 1}};
  std::vector<ONNX_NAMESPACE::FunctionProto> functions;
  auto model = std::make_unique<Model>(
      "gated_delta_net_alias", true, ModelMetaData(), PathString(),
      IOnnxRuntimeOpSchemaRegistryList(), domain_to_version, functions,
      DefaultLoggingManager().DefaultLogger(), ModelOptions(true, true));
  auto& graph = model->MainGraph();
  std::vector<ONNX_NAMESPACE::TypeProto> types;
  types.reserve(10);
  auto tensor_type = [&](int elem_type, std::initializer_list<int64_t> dims) {
    types.emplace_back();
    auto* type = &types.back();
    type->mutable_tensor_type()->set_elem_type(elem_type);
    for (int64_t dim : dims) {
      type->mutable_tensor_type()->mutable_shape()->add_dim()->set_dim_value(dim);
    }
    return type;
  };
  auto& query_arg = graph.GetOrCreateNodeArg(
      "query", tensor_type(kIoElemType, {total_tokens, geometry.hq, geometry.dk}));
  auto& key_arg = graph.GetOrCreateNodeArg(
      "key", tensor_type(kIoElemType, {total_tokens, geometry.hq, geometry.dk}));
  auto& value_arg = graph.GetOrCreateNodeArg(
      "value", tensor_type(kIoElemType, {total_tokens, geometry.hv, geometry.dv}));
  auto& empty = graph.GetOrCreateNodeArg("", nullptr);
  auto& decay_arg = graph.GetOrCreateNodeArg(
      "decay", tensor_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT,
                           {total_tokens, geometry.hv}));
  auto& beta_arg = graph.GetOrCreateNodeArg(
      "beta", tensor_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT,
                          {total_tokens, geometry.hv}));
  auto& state_arg = graph.GetOrCreateNodeArg(
      "initial_state", tensor_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT,
                                   {1, geometry.hv, geometry.dv, geometry.dk}));
  auto& output_arg = graph.GetOrCreateNodeArg(
      "output", tensor_type(kIoElemType, {total_tokens, geometry.hv, geometry.dv}));
  auto& final_state_arg = graph.GetOrCreateNodeArg(
      "final_state", tensor_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT,
                                 {1, geometry.hv, geometry.dv, geometry.dk}));
  const bool needs_decay = options.update_rule == "gated" || options.update_rule == "gated_delta";
  const bool needs_beta = options.update_rule == "delta" || options.update_rule == "gated_delta";
  std::vector<NodeArg*> node_inputs = {
      &query_arg, &key_arg, &value_arg, &empty, needs_decay ? &decay_arg : &empty,
      needs_beta ? &beta_arg : &empty, &state_arg};
  const bool qwen_gate = options.gate_activation == "softplus";
  if (qwen_gate) {
    for (const char* name : {"a_log", "dt_bias"}) {
      node_inputs.push_back(&graph.GetOrCreateNodeArg(
          name, tensor_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT, {geometry.hv})));
    }
  }
  std::vector<NodeArg*> node_outputs = {&output_arg, &final_state_arg};
  auto& node = graph.AddNode("gdn", "GatedDeltaNet", "aliased recurrent state",
                             node_inputs, node_outputs, nullptr, kMSDomain);
  node.AddAttribute("update_rule", options.update_rule);
  node.AddAttribute("gate_activation", options.gate_activation);
  node.AddAttribute("beta_activation", options.beta_activation);
  node.AddAttribute("qk_l2_norm", static_cast<int64_t>(options.qk_l2_norm));
  if (options.chunk_size > 0) {
    node.AddAttribute("chunk_size", static_cast<int64_t>(options.chunk_size));
  }
  node.SetExecutionProviderType(execution_provider_type);
  ASSERT_STATUS_OK(graph.Resolve());

  std::string serialized;
  ASSERT_TRUE(model->ToProto().SerializeToString(&serialized));
  std::stringstream model_stream(serialized);
  InferenceSession session(session_options, GetEnvironment());
  IExecutionProvider* ep_ptr = ep.get();
  ASSERT_STATUS_OK(session.RegisterExecutionProvider(std::move(ep)));
  auto allocators = ep_ptr->CreatePreferredAllocators();
  const OrtMemoryInfo* gpu_info = nullptr;
  for (const auto& allocator : allocators) {
    if (allocator->Info().device.Type() == OrtDevice::GPU &&
        allocator->Info().mem_type == OrtMemTypeDefault) {
      gpu_info = &allocator->Info();
    }
  }
  ASSERT_NE(gpu_info, nullptr);
  const OrtMemoryInfo copied_gpu_info = *gpu_info;
  ASSERT_STATUS_OK(session.Load(model_stream));
  ASSERT_STATUS_OK(session.Initialize());
  auto gpu_allocator = session.GetAllocator(copied_gpu_info);
  auto cpu_allocator = TestCPUExecutionProvider()->CreatePreferredAllocators()[0];

  // Backing buffers of the offset views below; they must outlive the bound values.
  std::vector<OrtValue> backing_buffers;
  auto make_gpu = [&](const auto& data, MLDataType data_type, const TensorShape& shape,
                      size_t element_offset = 0) {
    using Element = typename std::decay_t<decltype(data)>::value_type;
    Tensor cpu(data_type, shape, const_cast<Element*>(data.data()), cpu_allocator->Info());
    OrtValue result;
    if (element_offset == 0) {
      Tensor gpu(data_type, shape, gpu_allocator);
      ORT_THROW_IF_ERROR(ep_ptr->GetDataTransfer()->CopyTensor(cpu, gpu));
      Tensor::InitOrtValue(std::move(gpu), result);
      return result;
    }
    Tensor backing(data_type, TensorShape({static_cast<int64_t>(data.size() + element_offset)}), gpu_allocator);
    Tensor view(data_type, shape,
                static_cast<char*>(backing.MutableDataRaw()) + element_offset * data_type->Size(),
                copied_gpu_info);
    ORT_THROW_IF_ERROR(ep_ptr->GetDataTransfer()->CopyTensor(cpu, view));
    backing_buffers.emplace_back();
    Tensor::InitOrtValue(std::move(backing), backing_buffers.back());
    Tensor::InitOrtValue(std::move(view), result);
    return result;
  };

  // Explicit OrtValue (not auto): the generic lambda's result is type-dependent inside this template.
  OrtValue query_value = make_gpu(ToTensorType<T>(inputs.q), DataTypeImpl::GetType<T>(),
                                  TensorShape({total_tokens, geometry.hq, geometry.dk}), input_element_offset);
  OrtValue key_value = make_gpu(ToTensorType<T>(inputs.k), DataTypeImpl::GetType<T>(),
                                TensorShape({total_tokens, geometry.hq, geometry.dk}), input_element_offset);
  OrtValue value_value = make_gpu(ToTensorType<T>(inputs.v), DataTypeImpl::GetType<T>(),
                                  TensorShape({total_tokens, geometry.hv, geometry.dv}), input_element_offset);
  OrtValue decay_value = make_gpu(inputs.decay, DataTypeImpl::GetType<float>(),
                                  TensorShape({total_tokens, geometry.hv}));
  OrtValue beta_value = make_gpu(inputs.beta, DataTypeImpl::GetType<float>(),
                                 TensorShape({total_tokens, geometry.hv}));
  OrtValue state_value = make_gpu(inputs.state0, DataTypeImpl::GetType<float>(),
                                  TensorShape({1, geometry.hv, geometry.dv, geometry.dk}));
  OrtValue output_value = make_gpu(
      std::vector<T>(static_cast<size_t>(total_tokens) * geometry.hv * geometry.dv),
      DataTypeImpl::GetType<T>(),
      TensorShape({total_tokens, geometry.hv, geometry.dv}), output_element_offset);

  const auto is_16_byte_aligned = [](const OrtValue& value) {
    return reinterpret_cast<uintptr_t>(value.Get<Tensor>().DataRaw()) % 16 == 0;
  };
  ASSERT_EQ(is_16_byte_aligned(query_value) && is_16_byte_aligned(key_value) && is_16_byte_aligned(value_value),
            input_element_offset * sizeof(T) % 16 == 0);
  ASSERT_EQ(is_16_byte_aligned(output_value), output_element_offset * sizeof(T) % 16 == 0);

  std::unique_ptr<IOBinding> binding;
  ASSERT_STATUS_OK(session.NewIOBinding(&binding));
  ASSERT_STATUS_OK(binding->BindInput("query", query_value));
  ASSERT_STATUS_OK(binding->BindInput("key", key_value));
  ASSERT_STATUS_OK(binding->BindInput("value", value_value));
  if (needs_decay) {
    ASSERT_STATUS_OK(binding->BindInput("decay", decay_value));
  }
  if (needs_beta) {
    ASSERT_STATUS_OK(binding->BindInput("beta", beta_value));
  }
  if (qwen_gate) {
    const auto fp32 = DataTypeImpl::GetType<float>();
    ASSERT_STATUS_OK(binding->BindInput("a_log", make_gpu(inputs.a_log, fp32, TensorShape({geometry.hv}))));
    ASSERT_STATUS_OK(binding->BindInput("dt_bias", make_gpu(inputs.dt_bias, fp32, TensorShape({geometry.hv}))));
  }
  ASSERT_STATUS_OK(binding->BindInput("initial_state", state_value));
  ASSERT_STATUS_OK(binding->BindOutput("output", output_value));
  ASSERT_STATUS_OK(binding->BindOutput("final_state", state_value));
  RunOptions run_options;
  ASSERT_STATUS_OK(session.Run(run_options, *binding));
#if defined(USE_WEBGPU) && !defined(ORT_USE_EP_API_ADAPTERS)
  if (expect_single_subgroup) {
    const FlashAttentionProgramTrace trace{*ep_ptr};
    ASSERT_STATUS_OK(session.Run(trace.Options() ? *trace.Options() : run_options, *binding));
    CheckSingleSubgroupTrace(trace, SupportsSingleSubgroupTrace(*ep_ptr));
  } else
#endif
  {
    ASSERT_STATUS_OK(session.Run(run_options, *binding));
  }
  ASSERT_EQ(binding->GetOutputs().size(), 2u);
  EXPECT_EQ(binding->GetOutputs()[1].Get<Tensor>().Data<float>(),
            state_value.Get<Tensor>().Data<float>());

  std::vector<float> actual_state(expected_state.size());
  Tensor cpu_state(DataTypeImpl::GetType<float>(),
                   TensorShape({1, geometry.hv, geometry.dv, geometry.dk}),
                   actual_state.data(), cpu_allocator->Info());
  ASSERT_STATUS_OK(ep_ptr->GetDataTransfer()->CopyTensor(state_value.Get<Tensor>(), cpu_state));
  for (size_t i = 0; i < actual_state.size(); ++i) {
    EXPECT_NEAR(actual_state[i], expected_state[i], 4e-2f) << "state element " << i;
  }

  std::vector<T> actual_output(expected_output.size());
  Tensor cpu_output(DataTypeImpl::GetType<T>(),
                    TensorShape({total_tokens, geometry.hv, geometry.dv}),
                    actual_output.data(), cpu_allocator->Info());
  ASSERT_STATUS_OK(ep_ptr->GetDataTransfer()->CopyTensor(output_value.Get<Tensor>(), cpu_output));
  for (size_t i = 0; i < actual_output.size(); ++i) {
    EXPECT_NEAR(actual_output[i].ToFloat(), expected_output[i], 4e-2f) << "output element " << i;
  }
}

TEST(GatedDeltaNetTest, AliasedStateIoBindingRecurrentAndChunked) {
  if (NeedSkipGatedDeltaNetTest()) return;
  RunAliasedStateIoBindingCase(/*total_tokens=*/4, DefaultCudaExecutionProvider(), kCudaExecutionProvider);
  RunAliasedStateIoBindingCase(/*total_tokens=*/64, DefaultCudaExecutionProvider(), kCudaExecutionProvider);
}

// A valid tensor may begin at any element boundary, for example a slice of a larger buffer bound through IOBinding.
// The chunked engine's 16-byte vector loads and stores must then fall back to scalar accesses instead of faulting
// or reading shifted data. 80 tokens leave a partial final chunk for both chunk sizes.
//
// ORT_GDN_PLAN=chunked pins the fused chunked engine, so automatic plan selection cannot route around the vector
// paths; the operator fails the run if that engine cannot serve the problem. chunk_size 64 takes the widest chunk the
// device can hold, and 32 pins the narrow one.
TEST(GatedDeltaNetTest, ChunkedMisalignedFloat16IoBuffers) {
  if (NeedSkipGatedDeltaNetTest()) return;
  ScopedEnvironmentVariables scoped_env_vars{EnvVarMap{{"ORT_GDN_PLAN", "chunked"}}};
  const size_t offsets[] = {0, 1, 4};
  for (int chunk_size : {64, 32}) {
    Options options;
    options.chunk_size = chunk_size;
    for (size_t input_offset : offsets) {
      for (size_t output_offset : offsets) {
        if (input_offset == 0 && output_offset == 0) continue;
        SCOPED_TRACE("chunk_size " + std::to_string(chunk_size) + ", input offset " + std::to_string(input_offset) +
                     ", output offset " + std::to_string(output_offset));
        RunAliasedStateIoBindingCase<MLFloat16>(/*total_tokens=*/80, DefaultCudaExecutionProvider(),
                                                kCudaExecutionProvider, options, input_offset, output_offset);
      }
    }
  }
}

// Covers the vectorized fp32 and bf16 modes and the fp16 mode. In fp16 mode the input loads are always scalar (they
// range-check the values) while the output stores can still be vectorized, so each side needs its own alignment
// check: the input-only and output-only offsets isolate them.
TEST(GatedDeltaNetTest, ChunkedMisalignedBFloat16IoBuffers) {
  if (NeedSkipGatedDeltaNetTest()) return;
  const std::pair<size_t, size_t> offsets[] = {{1, 0}, {0, 1}, {1, 1}};
  for (const char* mode : {"fp32", "fp16", "bf16"}) {
    ScopedEnvironmentVariables scoped_env_vars{
        EnvVarMap{{"ORT_GDN_PLAN", "chunked"}, {"ORT_GDN_BF16_PRECISION", mode}}};
    for (int chunk_size : {64, 32}) {
      Options options;
      options.chunk_size = chunk_size;
      for (const auto& [input_offset, output_offset] : offsets) {
        SCOPED_TRACE(std::string("mode ") + mode + ", chunk_size " + std::to_string(chunk_size) +
                     ", input offset " + std::to_string(input_offset) +
                     ", output offset " + std::to_string(output_offset));
        RunAliasedStateIoBindingCase<BFloat16>(/*total_tokens=*/80, DefaultCudaExecutionProvider(),
                                               kCudaExecutionProvider, options, input_offset, output_offset);
      }
    }
  }
}

// On Hopper automatic selection takes the split engine only when the register-resident BF16 kernels are opted in
// (via ep.cuda.gated_delta_net_reg16_prefill or ORT_GDN_REG16_PREFILL) and can be launched. By default Hopper stays
// on the fused engine, and any opted-in call that cannot launch Reg16 (e.g. misaligned tensors) also stays on the
// fused engine instead of running the slower generic split kernels. Every route gives matching results, so the log
// has to show which one ran.
TEST(GatedDeltaNetTest, LongBFloat16PrefillFallsBackWithoutReg16Kernels) {
#ifdef HAS_SM80_OR_LATER
  const bool build_has_chunked_engines = true;
#else
  const bool build_has_chunked_engines = false;
#endif
  if (!build_has_chunked_engines || NeedSkipGatedDeltaNetTest()) {
    GTEST_SKIP() << "The chunked engines need an SM 8.0 device and SM 8.0 code in the build";
  }
  if (dynamic_plugin_ep_infra::GetEpName().has_value()) {
    GTEST_SKIP() << "A plugin EP keeps the log severity from its registration, so the engine is not in the log";
  }
  // Discrete Blackwell and Ada split with the generic kernels, too, and other devices do not split this call at all.
  const int arch = GetCudaArchitecture();
  const bool always_splits = arch == 1200 || arch == 890;
  const bool is_hopper = arch / 100 == 9;
  const std::string reg16_route = always_splits || is_hopper
                                      ? "chunked_split engine with the register-resident kernels"
                                      : "chunked engine";
  const std::string fallback_route = always_splits ? "chunked_split engine" : "chunked engine";
  const std::string default_route = is_hopper ? fallback_route : reg16_route;

  struct Case {
    const char* name;
    const char* env_reg16;
    const char* session_reg16;
    size_t input_element_offset;
    size_t output_element_offset;
    const std::string& route;
  };
  const Case cases[] = {
      {"default", nullptr, nullptr, 0, 0, default_route},
      {"env on", "1", nullptr, 0, 0, reg16_route},
      {"env off", "0", nullptr, 0, 0, fallback_route},
      {"session on overrides env off", "0", "1", 0, 0, reg16_route},
      {"session off overrides env on", "1", "0", 0, 0, fallback_route},
      {"values aligned to 16 bytes, outputs to 4", "1", nullptr, 8, 2, reg16_route},
      {"values aligned to 2 bytes", "1", nullptr, 1, 0, fallback_route},
      {"outputs aligned to 2 bytes", "1", nullptr, 0, 1, fallback_route},
  };
  for (const Case& c : cases) {
    SCOPED_TRACE(c.name);
    ScopedEnvironmentVariables scoped_env_vars{EnvVarMap{
        {"ORT_GDN_PLAN", ""},
        {"ORT_GDN_BF16_PRECISION", "bf16"},
        {"ORT_GDN_REG16_PREFILL",
         c.env_reg16 != nullptr ? optional<std::string>(c.env_reg16) : optional<std::string>()}}};
    SessionOptions session_options;
    if (c.session_reg16 != nullptr) {
      ASSERT_STATUS_OK(session_options.config_options.AddConfigEntry(
          kOrtSessionOptionsCudaGatedDeltaNetReg16Prefill, c.session_reg16));
    }
    const auto severity = logging::LoggingManager::DefaultLogger().GetSeverity();
    logging::LoggingManager::SetDefaultLoggerSeverity(logging::Severity::kVERBOSE);
    testing::internal::CaptureStderr();
    RunAliasedStateIoBindingCase<BFloat16>(/*total_tokens=*/1024, DefaultCudaExecutionProvider(),
                                           kCudaExecutionProvider, Options{}, c.input_element_offset,
                                           c.output_element_offset, false, session_options);
    const std::string log = testing::internal::GetCapturedStderr();
    logging::LoggingManager::SetDefaultLoggerSeverity(severity);

    std::vector<std::string> routes;
    const std::string receipt = "GatedDeltaNet: using the ";
    for (size_t pos = log.find(receipt); pos != std::string::npos; pos = log.find(receipt, pos)) {
      pos += receipt.size();
      routes.push_back(log.substr(pos, log.find_first_of("\r\n", pos) - pos));
    }
    EXPECT_EQ(routes, std::vector<std::string>(2, c.route));  // the case runs the session twice
  }

  // Invalid session or environment values must fail session initialization.
  const std::string rejected_message =
      "ep.cuda.gated_delta_net_reg16_prefill (ORT_GDN_REG16_PREFILL) must be exactly \"0\" or \"1\"";
  for (const auto& [env_val, session_val] :
       std::vector<std::pair<const char*, const char*>>{{nullptr, ""}, {nullptr, "2"}, {"2", nullptr}}) {
    ScopedEnvironmentVariables scoped_env_vars{EnvVarMap{
        {"ORT_GDN_REG16_PREFILL",
         env_val != nullptr ? optional<std::string>(env_val) : optional<std::string>()}}};
    SessionOptions session_options;
    if (session_val != nullptr) {
      ASSERT_STATUS_OK(session_options.config_options.AddConfigEntry(
          kOrtSessionOptionsCudaGatedDeltaNetReg16Prefill, session_val));
    }
    OpTester test("GatedDeltaNet", 1, onnxruntime::kMSDomain);
    Geometry g{4, 1, 1, 1, kDim, kDim};
    Inputs in = MakeInputs(g, 42);
    test.AddInput<BFloat16>("query", {g.total_tokens, g.hq, g.dk}, ToTensorType<BFloat16>(in.q));
    test.AddInput<BFloat16>("key", {g.total_tokens, g.hq, g.dk}, ToTensorType<BFloat16>(in.k));
    test.AddInput<BFloat16>("value", {g.total_tokens, g.hv, g.dv}, ToTensorType<BFloat16>(in.v));
    test.AddOptionalInputEdge<int32_t>();
    test.AddInput<float>("decay", {g.total_tokens, g.hv}, in.decay);
    test.AddInput<float>("beta", {g.total_tokens, g.hv}, in.beta);
    test.AddInput<float>("initial_state", {g.batch, g.hv, g.dv, g.dk}, in.state0);
    test.AddOutput<BFloat16>("output", {g.total_tokens, g.hv, g.dv},
                             std::vector<BFloat16>(static_cast<size_t>(g.total_tokens) * g.hv * g.dv));
    test.AddOutput<float>("final_state", {g.batch, g.hv, g.dv, g.dk},
                          std::vector<float>(static_cast<size_t>(g.batch) * g.hv * g.dv * g.dk));
    std::vector<std::unique_ptr<IExecutionProvider>> eps;
    eps.push_back(DefaultCudaExecutionProvider());
    test.Run(session_options, OpTester::ExpectResult::kExpectFailure, rejected_message, {}, nullptr, &eps);
  }
}

TEST(GatedDeltaNetWebGpuTest, AliasedStateIoBinding) {
  WebGpuExecutionProviderTestOptions test_options{};
  test_options.max_storage_buffer_binding_size = 64 * 1024;
  auto webgpu_ep = WebGpuExecutionProviderWithTestOptions(test_options);
  if (webgpu_ep == nullptr) {
    GTEST_SKIP() << "WebGPU execution provider is not available";
  }
  Options options;
  options.update_rule = "linear";
  RunAliasedStateIoBindingCase(/*total_tokens=*/1, std::move(webgpu_ep), kWebGpuExecutionProvider, options);
}

TEST(GatedDeltaNetWebGpuTest, SubgroupRecurrentAliasedStateDecode) {
  if (NeedSkipGatedDeltaNetWebGpuTest()) {
    GTEST_SKIP() << "WebGPU execution provider is not available";
  }
  Options options;
  options.gate_activation = "softplus";
  options.beta_activation = "sigmoid";
  options.qk_l2_norm = 1;
  for (int tokens : {1, 8}) {
    SCOPED_TRACE(tokens);
    RunAliasedStateIoBindingCase(tokens, DefaultWebGpuExecutionProvider(), kWebGpuExecutionProvider,
                                 options, 0, 0, true);
  }
}

// Device-supplied offsets must not be able to steer an out-of-bounds access.
TEST(GatedDeltaNetTest, MalformedCuSeqlensIsClamped) {
  if (NeedSkipGatedDeltaNetTest()) return;
  Geometry g{64, 2, 1, 2, kDim, kDim};
  Inputs in = MakeInputs(g, 43);

  for (const std::vector<int32_t>& bad :
       {std::vector<int32_t>{0, -8, 64},       // negative
        std::vector<int32_t>{0, 48, 16},       // decreasing
        std::vector<int32_t>{0, 32, 4096}}) {  // end beyond total_tokens
    OpTester test("GatedDeltaNet", 1, onnxruntime::kMSDomain, /*verify_output=*/false);
    Options o;
    AddCommonAttrs(test, o);
    test.AddInput<MLFloat16>("query", {g.total_tokens, g.hq, g.dk}, ToFloat16(in.q));
    test.AddInput<MLFloat16>("key", {g.total_tokens, g.hq, g.dk}, ToFloat16(in.k));
    test.AddInput<MLFloat16>("value", {g.total_tokens, g.hv, g.dv}, ToFloat16(in.v));
    test.AddInput<int32_t>("cu_seqlens", {3}, bad);
    test.AddInput<float>("decay", {g.total_tokens, g.hv}, in.decay);
    test.AddInput<float>("beta", {g.total_tokens, g.hv}, in.beta);
    test.AddInput<float>("initial_state", {g.batch, g.hv, g.dv, g.dk}, in.state0);
    // Values are unspecified for malformed offsets; the contract is only that the run is
    // memory safe and does not fault.
    test.AddOutput<MLFloat16>("output", {g.total_tokens, g.hv, g.dv},
                              ToFloat16(std::vector<float>(
                                  static_cast<size_t>(g.total_tokens) * g.hv * g.dv, 0.0f)),
                              false, 1e9f, 1e9f);
    test.AddOutput<float>("final_state", {g.batch, g.hv, g.dv, g.dk},
                          std::vector<float>(in.state0.size(), 0.0f), false, 1e9f, 1e9f);
    std::vector<std::unique_ptr<IExecutionProvider>> eps;
    eps.push_back(DefaultCudaExecutionProvider());
    test.Run(OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &eps);
  }
}

TEST(GatedDeltaNetTest, RejectsNonDivisiblePackedQkvUniformBatch) {
  if (NeedSkipGatedDeltaNetTest()) return;
  Geometry g{5, 2, 1, 2, kDim, kDim};
  Inputs in = MakeInputs(g, 46);
  OpTester test("GatedDeltaNet", 1, onnxruntime::kMSDomain);
  Options o;
  o.update_rule = "linear";
  AddCommonAttrs(test, o);
  const int packed_size = 2 * g.hq * g.dk + g.hv * g.dv;
  test.AddInput<MLFloat16>("query", {g.total_tokens, packed_size},
                           ToFloat16(std::vector<float>(static_cast<size_t>(g.total_tokens) * packed_size, 0.0f)));
  test.AddOptionalInputEdge<MLFloat16>();
  test.AddOptionalInputEdge<MLFloat16>();
  test.AddOptionalInputEdge<int32_t>();
  test.AddOptionalInputEdge<float>();
  test.AddOptionalInputEdge<float>();
  test.AddInput<float>("initial_state", {g.batch, g.hv, g.dv, g.dk}, in.state0);
  test.AddOutput<MLFloat16>("output", {g.total_tokens, g.hv, g.dv},
                            ToFloat16(std::vector<float>(static_cast<size_t>(g.total_tokens) * g.hv * g.dv, 0.0f)));
  std::vector<std::unique_ptr<IExecutionProvider>> eps;
  eps.push_back(DefaultCudaExecutionProvider());
  test.Run(OpTester::ExpectResult::kExpectFailure, "must be divisible by batch", {}, nullptr, &eps);
}

TEST(GatedDeltaNetTest, RejectsMismatchedHeadCounts) {
  if (NeedSkipGatedDeltaNetTest()) return;
  Geometry g{4, 1, 2, 5, 64, 64};  // hv=5 is not a multiple of hq=2
  Inputs in = MakeInputs(g, 47);
  OpTester test("GatedDeltaNet", 1, onnxruntime::kMSDomain);
  Options o;
  AddCommonAttrs(test, o);
  test.AddInput<MLFloat16>("query", {g.total_tokens, g.hq, g.dk}, ToFloat16(in.q));
  test.AddInput<MLFloat16>("key", {g.total_tokens, g.hq, g.dk}, ToFloat16(in.k));
  test.AddInput<MLFloat16>("value", {g.total_tokens, g.hv, g.dv}, ToFloat16(in.v));
  test.AddOptionalInputEdge<int32_t>();
  test.AddInput<float>("decay", {g.total_tokens, g.hv}, in.decay);
  test.AddInput<float>("beta", {g.total_tokens, g.hv}, in.beta);
  test.AddInput<float>("initial_state", {g.batch, g.hv, g.dv, g.dk}, in.state0);
  test.AddOutput<MLFloat16>("output", {g.total_tokens, g.hv, g.dv},
                            ToFloat16(std::vector<float>(
                                static_cast<size_t>(g.total_tokens) * g.hv * g.dv, 0.0f)));
  std::vector<std::unique_ptr<IExecutionProvider>> eps;
  eps.push_back(DefaultCudaExecutionProvider());
  test.Run(OpTester::ExpectResult::kExpectFailure, "must be a positive multiple", {}, nullptr,
           &eps);
}

TEST(GatedDeltaNetTest, RejectsMissingRequiredGateInput) {
  if (NeedSkipGatedDeltaNetTest()) return;
  Geometry g{4, 1, 1, 1, 64, 64};
  Inputs in = MakeInputs(g, 51);
  OpTester test("GatedDeltaNet", 1, onnxruntime::kMSDomain);
  Options o;
  AddCommonAttrs(test, o);
  test.AddInput<MLFloat16>("query", {g.total_tokens, g.hq, g.dk}, ToFloat16(in.q));
  test.AddInput<MLFloat16>("key", {g.total_tokens, g.hq, g.dk}, ToFloat16(in.k));
  test.AddInput<MLFloat16>("value", {g.total_tokens, g.hv, g.dv}, ToFloat16(in.v));
  test.AddOptionalInputEdge<int32_t>();
  test.AddInput<float>("decay", {g.total_tokens, g.hv}, in.decay);
  test.AddOptionalInputEdge<float>();
  test.AddInput<float>("initial_state", {g.batch, g.hv, g.dv, g.dk}, in.state0);
  test.AddOutput<MLFloat16>(
      "output", {g.total_tokens, g.hv, g.dv},
      ToFloat16(std::vector<float>(
          static_cast<size_t>(g.total_tokens) * g.hv * g.dv, 0.0f)));
  std::vector<std::unique_ptr<IExecutionProvider>> eps;
  eps.push_back(DefaultCudaExecutionProvider());
  test.Run(OpTester::ExpectResult::kExpectFailure,
           "beta input presence must match update_rule", {}, nullptr, &eps);
}

TEST(GatedDeltaNetTest, RejectsPerKeyDtBias) {
  if (NeedSkipGatedDeltaNetTest()) return;
  Geometry g{4, 1, 1, 1, 64, 64};
  Inputs in = MakeInputs(g, 53);
  OpTester test("GatedDeltaNet", 1, onnxruntime::kMSDomain);
  Options o;
  o.gate_activation = "softplus";
  AddCommonAttrs(test, o);
  test.AddInput<MLFloat16>("query", {g.total_tokens, g.hq, g.dk}, ToFloat16(in.q));
  test.AddInput<MLFloat16>("key", {g.total_tokens, g.hq, g.dk}, ToFloat16(in.k));
  test.AddInput<MLFloat16>("value", {g.total_tokens, g.hv, g.dv}, ToFloat16(in.v));
  test.AddOptionalInputEdge<int32_t>();
  test.AddInput<float>("decay", {g.total_tokens, g.hv}, in.decay);
  test.AddInput<float>("beta", {g.total_tokens, g.hv}, in.beta);
  test.AddInput<float>("initial_state", {g.batch, g.hv, g.dv, g.dk}, in.state0);
  test.AddInput<float>("a_log", {g.hv}, in.a_log);
  test.AddInput<float>("dt_bias", {g.hv, g.dk},
                       std::vector<float>(static_cast<size_t>(g.hv) * g.dk, 0.0f));
  test.AddOutput<MLFloat16>(
      "output", {g.total_tokens, g.hv, g.dv},
      ToFloat16(std::vector<float>(
          static_cast<size_t>(g.total_tokens) * g.hv * g.dv, 0.0f)));
  std::vector<std::unique_ptr<IExecutionProvider>> eps;
  eps.push_back(DefaultCudaExecutionProvider());
  test.Run(OpTester::ExpectResult::kExpectFailure, "dt_bias must be [num_heads_v]",
           {}, nullptr, &eps);
}

// This test exercises shape inference which uses fail_shape_inference (throws InferenceError).
// In no-exception builds, fail_shape_inference calls abort(), so this test must be skipped.
#ifndef ORT_NO_EXCEPTIONS
TEST(GatedDeltaNetTest, RejectsStateUpdateWidthOverflow) {
  struct Case {
    std::array<int64_t, 3> query_dims;
    std::array<int64_t, 3> value_dims;
    int64_t state_update_capacity;
  };

  const int64_t max_dimension = std::numeric_limits<int64_t>::max();
  const int64_t large_head_size = 4000000000LL;
  const std::vector<Case> cases = {
      // num_heads_k * head_size_qk.
      {{1, large_head_size, large_head_size}, {1, 1, 1}, 1},
      // num_heads_v * head_size_v.
      {{1, 1, 1}, {1, large_head_size, large_head_size}, 1},
      // num_heads_v + (num_heads_k * head_size_qk).
      {{1, 1, max_dimension}, {1, 1, 1}, 1},
      // value_width + (num_heads_v + key_width).
      {{1, 1, 1}, {1, 1, max_dimension}, 1},
      // state_update_capacity * per_token_width.
      {{1, 1, 1}, {1, 1, max_dimension / 8}, 8},
  };

  for (size_t case_index = 0; case_index < cases.size(); ++case_index) {
    SCOPED_TRACE(case_index);
    const auto& test_case = cases[case_index];
    std::unordered_map<std::string, int> domain_to_version = {{kMSDomain, 1}};
    std::vector<ONNX_NAMESPACE::FunctionProto> functions;
    auto model = std::make_unique<Model>(
        "gated_delta_net_overflow", true, ModelMetaData(), PathString(),
        IOnnxRuntimeOpSchemaRegistryList(), domain_to_version, functions,
        DefaultLoggingManager().DefaultLogger(), ModelOptions(true, true));
    auto& graph = model->MainGraph();

    std::vector<ONNX_NAMESPACE::TypeProto> types;
    types.reserve(6);
    auto tensor_type = [&](int elem_type, const auto& dims) {
      types.emplace_back();
      auto* type = &types.back();
      type->mutable_tensor_type()->set_elem_type(elem_type);
      for (int64_t dim : dims) {
        type->mutable_tensor_type()->mutable_shape()->add_dim()->set_dim_value(dim);
      }
      return type;
    };

    auto& query_arg = graph.GetOrCreateNodeArg(
        "query", tensor_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT, test_case.query_dims));
    auto& key_arg = graph.GetOrCreateNodeArg(
        "key", tensor_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT, std::array<int64_t, 3>{1, 1, 1}));
    auto& value_arg = graph.GetOrCreateNodeArg(
        "value", tensor_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT, test_case.value_dims));
    auto& output_arg = graph.GetOrCreateNodeArg(
        "output", tensor_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT, std::array<int64_t, 0>{}));
    auto& final_state_arg = graph.GetOrCreateNodeArg(
        "final_state", tensor_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT, std::array<int64_t, 0>{}));
    auto& state_update_arg = graph.GetOrCreateNodeArg(
        "state_update", tensor_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT, std::array<int64_t, 0>{}));

    auto& node = graph.AddNode("node", "GatedDeltaNet", "", {&query_arg, &key_arg, &value_arg},
                               {&output_arg, &final_state_arg, &state_update_arg}, nullptr, kMSDomain);
    node.AddAttribute("state_update_capacity", test_case.state_update_capacity);

    ASSERT_STATUS_NOT_OK_AND_HAS_SUBSTR(graph.Resolve(), "overflows int64");
  }
}
#endif  // !ORT_NO_EXCEPTIONS

TEST(GatedDeltaNetTest, RequiresCaptureCountExactlyWhenCapacityIsPositive) {
  if (NeedSkipGatedDeltaNetTest()) return;
  Geometry g{4, 1, 1, 2, 64, 32};
  Inputs in = MakeInputs(g, 57);

  auto add_base = [&](OpTester& test, int capacity) {
    Options o;
    o.state_update_capacity = capacity;
    AddCommonAttrs(test, o);
    test.AddInput<MLFloat16>("query", {g.total_tokens, g.hq, g.dk}, ToFloat16(in.q));
    test.AddInput<MLFloat16>("key", {g.total_tokens, g.hq, g.dk}, ToFloat16(in.k));
    test.AddInput<MLFloat16>("value", {g.total_tokens, g.hv, g.dv}, ToFloat16(in.v));
    test.AddOptionalInputEdge<int32_t>();
    test.AddInput<float>("decay", {g.total_tokens, g.hv}, in.decay);
    test.AddInput<float>("beta", {g.total_tokens, g.hv}, in.beta);
    test.AddInput<float>("initial_state", {g.batch, g.hv, g.dv, g.dk}, in.state0);
  };
  auto add_output = [&](OpTester& test) {
    test.AddOutput<MLFloat16>(
        "output", {g.total_tokens, g.hv, g.dv},
        ToFloat16(std::vector<float>(static_cast<size_t>(g.total_tokens) * g.hv * g.dv, 0.0f)));
  };

  {
    OpTester test("GatedDeltaNet", 1, onnxruntime::kMSDomain);
    add_base(test, /*capacity=*/4);
    add_output(test);
    std::vector<std::unique_ptr<IExecutionProvider>> eps;
    eps.push_back(DefaultCudaExecutionProvider());
    test.Run(OpTester::ExpectResult::kExpectFailure,
             "capture_count must be present exactly when state_update_capacity is positive",
             {}, nullptr, &eps);
  }

  {
    OpTester test("GatedDeltaNet", 1, onnxruntime::kMSDomain);
    add_base(test, /*capacity=*/0);
    test.AddOptionalInputEdge<float>();
    test.AddOptionalInputEdge<float>();
    test.AddInput<int32_t>("capture_count", {g.batch}, {1});
    add_output(test);
    std::vector<std::unique_ptr<IExecutionProvider>> eps;
    eps.push_back(DefaultCudaExecutionProvider());
    test.Run(OpTester::ExpectResult::kExpectFailure,
             "capture_count must be present exactly when state_update_capacity is positive",
             {}, nullptr, &eps);
  }
}

// A uniform call longer than state_update_capacity + 1 must still capture the requested prefix.
TEST(GatedDeltaNetTest, UniformCompactCaptureLongerThanCapacity) {
  if (NeedSkipGatedDeltaNetTest()) return;
  constexpr int kCapacity = 4;
  Options options;
  options.gate_activation = "softplus";
  options.beta_activation = "sigmoid";
  options.qk_l2_norm = 1;
  options.state_update_capacity = kCapacity;

  for (int tokens : {8, 64}) {
    SCOPED_TRACE(tokens);
    Geometry g{tokens, 1, 1, 2, kDim, kDim};
    Inputs in = MakeInputs(g, 83 + tokens);
    in.capture_count = {kCapacity};

    std::vector<OrtValue> fetches;
    RunCase(g, options, in, 3e-2f, 3e-2f, false, &fetches);
    ASSERT_EQ(fetches.size(), 3u);

    std::vector<OrtValue> recurrent_fetches;
    {
      ScopedEnvironmentVariables scoped_env_vars{EnvVarMap{{"ORT_GDN_PLAN", "recurrent"}}};
      RunCase(g, options, in, 3e-2f, 3e-2f, false, &recurrent_fetches);
    }
    ASSERT_EQ(recurrent_fetches.size(), 3u);

    const Tensor& state_update = fetches[2].Get<Tensor>();
    const Tensor& recurrent_state_update = recurrent_fetches[2].Get<Tensor>();
    ASSERT_EQ(state_update.Shape(), recurrent_state_update.Shape());
    const float* actual = state_update.Data<float>();
    const float* expected = recurrent_state_update.Data<float>();
    const int64_t decay_elements = static_cast<int64_t>(kCapacity) * g.hv;
    const int64_t key_elements = static_cast<int64_t>(kCapacity) * g.hq * g.dk;
    const int64_t delta_elements = static_cast<int64_t>(kCapacity) * g.hv * g.dv;
    for (int64_t i = 0; i < decay_elements; ++i) {
      EXPECT_GT(actual[i], 0.0f) << "decay element " << i;
    }
    for (int64_t i = 0; i < decay_elements + key_elements + delta_elements; ++i) {
      EXPECT_NEAR(actual[i], expected[i], 3e-2f) << "state_update element " << i;
    }
  }
}

TEST(GatedDeltaNetTest, InactiveStateUpdateIgnoresCountsAndClearsOutput) {
  if (NeedSkipGatedDeltaNetTest()) return;
  Geometry g{4, 1, 1, 2, 64, 32};
  Options options;
  options.state_update_capacity = 4;

  for (int capture_count : {0, 2}) {
    SCOPED_TRACE(capture_count);
    Inputs inputs = MakeInputs(g, 151 + capture_count);
    inputs.capture_count = {capture_count};
    inputs.state_update_active = {0};
    std::vector<OrtValue> fetches;
    RunCase(g, options, inputs, 2e-2f, 2e-2f, false, &fetches);
    ASSERT_EQ(fetches.size(), 3u);
    const Tensor& state_update = fetches[2].Get<Tensor>();
    const float* data = state_update.Data<float>();
    for (int64_t i = 0; i < state_update.Shape().Size(); ++i) {
      EXPECT_EQ(data[i], 0.0f) << "state_update element " << i;
    }
  }
}

TEST(GatedDeltaNetTest, StateUpdateCapacityIsBounded) {
  if (NeedSkipGatedDeltaNetTest()) return;
  Geometry g{1, 1, 1, 1, 64, 32};
  Inputs in = MakeInputs(g, 81);
  // Tree verification (input 13 = tree_parent_ids) caps state_update_capacity at 32.
  OpTester test("GatedDeltaNet", 1, onnxruntime::kMSDomain);
  Options options;
  options.state_update_capacity = 33;
  AddCommonAttrs(test, options);
  test.AddInput<MLFloat16>("query", {g.total_tokens, g.hq, g.dk}, ToFloat16(in.q));
  test.AddInput<MLFloat16>("key", {g.total_tokens, g.hq, g.dk}, ToFloat16(in.k));
  test.AddInput<MLFloat16>("value", {g.total_tokens, g.hv, g.dv}, ToFloat16(in.v));
  test.AddOptionalInputEdge<int32_t>();
  test.AddInput<float>("decay", {g.total_tokens, g.hv}, in.decay);
  test.AddInput<float>("beta", {g.total_tokens, g.hv}, in.beta);
  test.AddInput<float>("initial_state", {g.batch, g.hv, g.dv, g.dk}, in.state0);
  test.AddOptionalInputEdge<float>();
  test.AddOptionalInputEdge<float>();
  test.AddInput<int32_t>("capture_count", {g.batch}, {1});
  test.AddOptionalInputEdge<int32_t>();  // 10: state_update_active
  test.AddOptionalInputEdge<float>();    // 11: pending_state_update
  test.AddOptionalInputEdge<int32_t>();  // 12: pending_count
  test.AddInput<int32_t>("tree_parent_ids", {g.total_tokens}, std::vector<int32_t>(static_cast<size_t>(g.total_tokens), -1));
  test.AddOutput<MLFloat16>("output", {g.total_tokens, g.hv, g.dv},
                            std::vector<MLFloat16>(static_cast<size_t>(g.total_tokens) * g.hv * g.dv));
  test.AddOutput<float>("final_state", {g.batch, g.hv, g.dv, g.dk},
                        std::vector<float>(in.state0.size()));
  const int64_t width = 33 * (g.hv + g.hq * g.dk + g.hv * g.dv);
  test.AddOutput<float>("state_update", {g.batch, width},
                        std::vector<float>(static_cast<size_t>(g.batch) * width));
  test.Run(OpTester::ExpectResult::kExpectFailure,
           "state_update_capacity must be in [0, 32]");
}

// The plan decision is pure host code, so the consumer-Blackwell shared-memory budget can
// be checked without an SM120 device. CUTLASS records sm120_smem_capacity_bytes = 101376
// against SM90/SM100's 232448.
TEST(GatedDeltaNetPlanTest, PicksNarrowChunkOnConsumerBlackwellSharedMemory) {
  namespace gdn = onnxruntime::contrib::cuda::gated_delta_net;
  gdn::Descriptor d{};
  d.total_tokens = 1024;
  d.batch = 1;
  d.num_heads_q = 16;
  d.num_heads_k = 16;
  d.num_heads_v = 48;
  d.head_size_qk = 128;
  d.head_size_v = 128;
  d.chunk_size = 64;
  d.io_type = gdn::IoType::kFloat16;
  d.sm_major = 12;
  // Pin the fused engine so this stays a test of chunk sizing. The automatic rule would
  // otherwise route this shape to the split engine; that choice is covered below.
  d.preferred_engine = gdn::Engine::kChunked;

  const gdn::Plan blackwell = gdn::SelectPlan(d, 101376);
  EXPECT_TRUE(blackwell.supported);
  EXPECT_EQ(blackwell.engine, gdn::Engine::kChunked) << "must not fall back to the scalar engine";
  EXPECT_EQ(blackwell.chunk_size, 32);
  EXPECT_LE(blackwell.smem_bytes, 101376u);

  const gdn::Plan large_smem = gdn::SelectPlan(d, 232448);
  EXPECT_EQ(large_smem.engine, gdn::Engine::kChunked);
  EXPECT_EQ(large_smem.chunk_size, 64) << "the wider chunk is faster where it fits";

  // A device too small for either chunk must degrade to the sequential engine, not fail.
  const gdn::Plan tiny = gdn::SelectPlan(d, 48 * 1024);
  EXPECT_TRUE(tiny.supported);
  EXPECT_EQ(tiny.engine, gdn::Engine::kRecurrent);
}

TEST(GatedDeltaNetPlanTest, BFloat16UsesRecurrentEngine) {
  namespace gdn = onnxruntime::contrib::cuda::gated_delta_net;
  gdn::Descriptor d{};
  d.total_tokens = 64;
  d.batch = 1;
  d.num_heads_q = 1;
  d.num_heads_k = 1;
  d.num_heads_v = 2;
  d.head_size_qk = 128;
  d.head_size_v = 128;
  d.io_type = gdn::IoType::kBFloat16;
  d.sm_major = 8;

  const auto plan = gdn::SelectPlan(d, 160 * 1024);
  EXPECT_TRUE(plan.supported);
  EXPECT_EQ(plan.engine, gdn::Engine::kChunked);

  d.sm_major = 7;
  const auto pre_ampere_plan = gdn::SelectPlan(d, 160 * 1024);
  EXPECT_TRUE(pre_ampere_plan.supported);
  EXPECT_EQ(pre_ampere_plan.engine, gdn::Engine::kRecurrent);

  d.sm_major = 8;
  d.io_type = gdn::IoType::kFloat;
  const auto float_plan = gdn::SelectPlan(d, 160 * 1024);
  EXPECT_TRUE(float_plan.supported);
  EXPECT_EQ(float_plan.engine, gdn::Engine::kRecurrent);
}

TEST(GatedDeltaNetPlanTest, RecurrentSharedMemoryIncludesBothNormalizationScalars) {
  namespace gdn = onnxruntime::contrib::cuda::gated_delta_net;
  EXPECT_EQ(gdn::RecurrentSmemBytes(96, 1), sizeof(float) * (96 + 2 * 96 + 2 + 96));
}

TEST(GatedDeltaNetPlanTest, AutomaticSelectionKeepsTheFusedEngine) {
  namespace gdn = onnxruntime::contrib::cuda::gated_delta_net;
  gdn::Descriptor base{};
  base.num_heads_q = 16;
  base.num_heads_k = 16;
  base.num_heads_v = 48;
  base.head_size_qk = 128;
  base.head_size_v = 128;
  base.chunk_size = 64;
  base.io_type = gdn::IoType::kFloat16;
  base.sm_major = 9;

  auto engine_for = [&base](int batch, int64_t tokens_per_seq) {
    gdn::Descriptor d = base;
    d.batch = batch;
    d.total_tokens = tokens_per_seq * batch;
    return gdn::SelectPlan(d, 232448).engine;
  };

  EXPECT_EQ(engine_for(1, 1024), gdn::Engine::kChunked);
  EXPECT_EQ(engine_for(2, 1024), gdn::Engine::kChunked);
  EXPECT_EQ(engine_for(3, 1024), gdn::Engine::kChunked);
  EXPECT_EQ(engine_for(4, 1024), gdn::Engine::kChunked);
  EXPECT_EQ(engine_for(8, 1024), gdn::Engine::kChunked);

  EXPECT_EQ(engine_for(1, 64), gdn::Engine::kChunked);
  EXPECT_EQ(engine_for(1, 128), gdn::Engine::kChunked);

  gdn::Descriptor wide = base;
  wide.batch = 4;
  wide.total_tokens = 4096;
  EXPECT_EQ(gdn::SelectPlan(wide, 232448).engine, gdn::Engine::kChunked);

  // Explicit requests retain both engines for diagnostics and benchmarking.
  gdn::Descriptor forced = base;
  forced.batch = 8;
  forced.total_tokens = 8 * 1024;
  forced.preferred_engine = gdn::Engine::kChunkedSplit;
  EXPECT_EQ(gdn::SelectPlan(forced, 232448).engine, gdn::Engine::kChunkedSplit);
  forced.batch = 1;
  forced.total_tokens = 1024;
  forced.preferred_engine = gdn::Engine::kChunked;
  EXPECT_EQ(gdn::SelectPlan(forced, 232448).engine, gdn::Engine::kChunked);
}

// On Hopper only the BF16 Reg16 split kernels beat the fused engine at every head count, so automatic selection must
// pick the split exactly where they serve the call and can be launched.
TEST(GatedDeltaNetPlanTest, HopperAutoSelectsTheSplitEngineOnlyForReg16Kernels) {
  namespace gdn = onnxruntime::contrib::cuda::gated_delta_net;
  gdn::Descriptor base{};
  base.total_tokens = 1024;
  base.batch = 1;
  base.num_heads_q = 16;
  base.num_heads_k = 16;
  base.num_heads_v = 64;
  base.head_size_qk = 128;
  base.head_size_v = 128;
  base.io_type = gdn::IoType::kBFloat16;
  base.bf16_precision = gdn::Bf16Precision::kBf16;
  base.reg16_split_available = true;
  base.sm_major = 9;

  auto engine_with = [&base](auto&& change) {
    gdn::Descriptor d = base;
    change(d);
    return gdn::SelectPlan(d, 232448).engine;
  };

  EXPECT_EQ(engine_with([](gdn::Descriptor&) {}), gdn::Engine::kChunkedSplit);
  EXPECT_EQ(engine_with([](gdn::Descriptor& d) { d.batch = 2; d.num_heads_v = 32; d.total_tokens = 2048; }),
            gdn::Engine::kChunkedSplit);

  // Short rows, more than 64 (batch x value-head) scans, and an explicit request keep the fused engine.
  EXPECT_EQ(engine_with([](gdn::Descriptor& d) { d.total_tokens = 1023; }), gdn::Engine::kChunked);
  EXPECT_EQ(engine_with([](gdn::Descriptor& d) { d.batch = 2; d.total_tokens = 2048; }), gdn::Engine::kChunked);
  EXPECT_EQ(engine_with([](gdn::Descriptor& d) { d.preferred_engine = gdn::Engine::kChunked; }),
            gdn::Engine::kChunked);

  // Everything the Reg16 kernels do not implement would run on the slower generic split.
  EXPECT_EQ(engine_with([](gdn::Descriptor& d) { d.bf16_precision = gdn::Bf16Precision::kFp32; }),
            gdn::Engine::kChunked);
  EXPECT_EQ(engine_with([](gdn::Descriptor& d) { d.bf16_precision = gdn::Bf16Precision::kFp16; }),
            gdn::Engine::kChunked);
  EXPECT_EQ(engine_with([](gdn::Descriptor& d) { d.io_type = gdn::IoType::kFloat16; }), gdn::Engine::kChunked);
  EXPECT_EQ(engine_with([](gdn::Descriptor& d) { d.update_rule = gdn::UpdateRule::kDelta; }), gdn::Engine::kChunked);
  EXPECT_EQ(engine_with([](gdn::Descriptor& d) { d.num_heads_q = d.num_heads_k = 8; }), gdn::Engine::kChunked);

  // So would a call that they implement but cannot be launched for.
  EXPECT_EQ(engine_with([](gdn::Descriptor& d) { d.reg16_split_available = false; }), gdn::Engine::kChunked);

  // Data-center Ampere keeps the fused engine for the same call.
  EXPECT_EQ(engine_with([](gdn::Descriptor& d) { d.sm_major = 8; }), gdn::Engine::kChunked);
}

// The launcher runs the kernels that the plan names, so the plan must name the Reg16 kernels exactly when they implement
// the call, can be launched and get enough workspace.
TEST(GatedDeltaNetPlanTest, SplitPlanNamesItsKernels) {
  namespace gdn = onnxruntime::contrib::cuda::gated_delta_net;
  gdn::Descriptor base{};
  base.total_tokens = 1024;
  base.batch = 1;
  base.num_heads_q = 16;
  base.num_heads_k = 16;
  base.num_heads_v = 32;
  base.head_size_qk = 128;
  base.head_size_v = 128;
  base.io_type = gdn::IoType::kBFloat16;
  base.bf16_precision = gdn::Bf16Precision::kBf16;
  base.reg16_split_available = true;

  // Discrete Blackwell and Ada split with either set of kernels.
  for (const auto& [major, minor] : {std::pair{12, 0}, std::pair{8, 9}}) {
    SCOPED_TRACE("SM " + std::to_string(major) + "." + std::to_string(minor));
    gdn::Descriptor d = base;
    d.sm_major = major;
    d.sm_minor = minor;
    const gdn::Plan reg16 = gdn::SelectPlan(d, 101376);
    EXPECT_EQ(reg16.engine, gdn::Engine::kChunkedSplit);
    EXPECT_TRUE(reg16.reg16_split);
    d.reg16_split_available = false;
    const gdn::Plan generic = gdn::SelectPlan(d, 101376);
    EXPECT_EQ(generic.engine, gdn::Engine::kChunkedSplit);
    EXPECT_FALSE(generic.reg16_split);
    EXPECT_EQ(generic.workspace_bytes, reg16.workspace_bytes);
  }

  // An explicit request splits on Hopper as well.
  gdn::Descriptor forced = base;
  forced.sm_major = 9;
  forced.preferred_engine = gdn::Engine::kChunkedSplit;
  EXPECT_TRUE(gdn::SelectPlan(forced, 232448).reg16_split);
  forced.bf16_precision = gdn::Bf16Precision::kFp32;
  EXPECT_FALSE(gdn::SelectPlan(forced, 232448).reg16_split);
  forced.bf16_precision = gdn::Bf16Precision::kBf16;
  forced.reg16_split_available = false;
  EXPECT_EQ(gdn::SelectPlan(forced, 232448).engine, gdn::Engine::kChunkedSplit);
  EXPECT_FALSE(gdn::SelectPlan(forced, 232448).reg16_split);

  // Automatic selection on Hopper never ends at the generic split kernels.
  for (int batch : {1, 2, 4}) {
    for (int num_heads_k : {1, 8, 16}) {
      for (int ratio : {1, 2, 3, 4}) {
        for (int64_t tokens_per_row : {1024, 1040, 4096, 65535}) {
          gdn::Descriptor d = base;
          d.sm_major = 9;
          d.batch = batch;
          d.num_heads_q = d.num_heads_k = num_heads_k;
          d.num_heads_v = num_heads_k * ratio;
          d.total_tokens = tokens_per_row * batch;
          const gdn::Plan plan = gdn::SelectPlan(d, 232448);
          EXPECT_EQ(plan.engine == gdn::Engine::kChunkedSplit, batch * d.num_heads_v <= 64);
          EXPECT_EQ(plan.reg16_split, plan.engine == gdn::Engine::kChunkedSplit)
              << "batch " << batch << ", heads " << num_heads_k << " and " << d.num_heads_v << ", tokens per row "
              << tokens_per_row;
        }
      }
    }
  }

  // One 32-token chunk per row brings less workspace than the Reg16 kernels need.
  gdn::Descriptor tiny = base;
  tiny.sm_major = 12;
  tiny.preferred_engine = gdn::Engine::kChunkedSplit;
  tiny.total_tokens = 32;
  EXPECT_FALSE(gdn::SelectPlan(tiny, 101376).reg16_split);
  tiny.total_tokens = 33;
  EXPECT_TRUE(gdn::SelectPlan(tiny, 101376).reg16_split);
}

// The split engine's whole point is that its scan can be narrow: the state-independent work
// has been hoisted into the prepare launch, so every one of the scan's GEMMs scales with the
// v-block. Two CTAs of it must therefore fit an SM, and the workspace must stay bounded no
// matter how long the sequence is.
TEST(GatedDeltaNetPlanTest, SplitEngineIsTwoCtasPerSmAndBoundedWorkspace) {
  namespace gdn = onnxruntime::contrib::cuda::gated_delta_net;
  gdn::Descriptor d{};
  d.total_tokens = 1024;
  d.batch = 1;
  d.num_heads_q = 16;
  d.num_heads_k = 16;
  d.num_heads_v = 48;
  d.head_size_qk = 128;
  d.head_size_v = 128;
  d.chunk_size = 64;
  d.io_type = gdn::IoType::kFloat16;
  d.sm_major = 9;
  d.preferred_engine = gdn::Engine::kChunkedSplit;

  const gdn::Plan hopper = gdn::SelectPlan(d, 232448);
  EXPECT_TRUE(hopper.supported);
  EXPECT_EQ(hopper.engine, gdn::Engine::kChunkedSplit);
  EXPECT_EQ(hopper.v_block, 32);
  EXPECT_LE(2 * hopper.smem_bytes, 232448u);
  EXPECT_LE(hopper.smem_bytes_prepare, 232448u);
  EXPECT_GT(hopper.workspace_bytes, 0u);

  // Sixteen times the tokens must not mean sixteen times the workspace.
  const size_t short_ws = hopper.workspace_bytes;
  d.total_tokens = 16384;
  const gdn::Plan lng = gdn::SelectPlan(d, 232448);
  EXPECT_EQ(lng.engine, gdn::Engine::kChunkedSplit);
  EXPECT_LE(lng.workspace_bytes, 64u << 20);
  EXPECT_LT(lng.workspace_bytes, 16 * short_ws);

  // On discrete consumer Blackwell (SM120, 99 KB opt-in smem), BT=32 fits both K1 and narrow K2.
  d.total_tokens = 1024;
  d.sm_major = 12;
  d.sm_minor = 0;
  const gdn::Plan blackwell = gdn::SelectPlan(d, 101376);
  EXPECT_TRUE(blackwell.supported);
  EXPECT_EQ(blackwell.engine, gdn::Engine::kChunkedSplit);
  EXPECT_EQ(blackwell.chunk_size, 32);
  EXPECT_EQ(blackwell.v_block, 32);
  EXPECT_LE(blackwell.smem_bytes, 101376u);
  EXPECT_LE(blackwell.smem_bytes_prepare, 101376u);

  // Under kAuto, discrete SM120 auto-selects kChunkedSplit (BT=32, v_block=32), while integrated
  // SM121 stays on the fused SMEM kChunked engine (BT=32, v_block=64) to avoid LPDDR5X workspace spill.
  gdn::Descriptor d_auto = d;
  d_auto.preferred_engine = gdn::Engine::kAuto;
  const gdn::Plan sm120_auto = gdn::SelectPlan(d_auto, 101376);
  EXPECT_EQ(sm120_auto.engine, gdn::Engine::kChunkedSplit);
  EXPECT_EQ(sm120_auto.chunk_size, 32);
  EXPECT_EQ(sm120_auto.v_block, 32);
  d_auto.sm_minor = 1;
  const gdn::Plan sm121_auto = gdn::SelectPlan(d_auto, 101376);
  EXPECT_EQ(sm121_auto.engine, gdn::Engine::kChunked);
  EXPECT_EQ(sm121_auto.chunk_size, 32);
  EXPECT_EQ(sm121_auto.v_block, 64);

  // Ada (SM 8.9, the same 99 KB opt-in limit) auto-selects the split engine from 1024 tokens per row; shorter rows
  // and Ampere (SM 8.6) stay on the fused SMEM kChunked engine.
  d_auto.sm_major = 8;
  d_auto.sm_minor = 9;
  const gdn::Plan sm89_auto = gdn::SelectPlan(d_auto, 101376);
  EXPECT_EQ(sm89_auto.engine, gdn::Engine::kChunkedSplit);
  EXPECT_EQ(sm89_auto.chunk_size, 32);
  EXPECT_EQ(sm89_auto.v_block, 32);
  EXPECT_LE(sm89_auto.smem_bytes, 101376u);
  EXPECT_LE(sm89_auto.smem_bytes_prepare, 101376u);
  d_auto.total_tokens = 1023;
  const gdn::Plan sm89_short = gdn::SelectPlan(d_auto, 101376);
  EXPECT_EQ(sm89_short.engine, gdn::Engine::kChunked);
  EXPECT_EQ(sm89_short.chunk_size, 32);
  d_auto.total_tokens = 1024;
  d_auto.sm_minor = 6;
  const gdn::Plan sm86_auto = gdn::SelectPlan(d_auto, 101376);
  EXPECT_EQ(sm86_auto.engine, gdn::Engine::kChunked);
  EXPECT_EQ(sm86_auto.chunk_size, 32);
  EXPECT_EQ(sm86_auto.v_block, 64);

  // An explicit request splits on every device where the narrow block fits, also with more heads than automatic
  // selection splits.
  for (const auto& [major, minor] : {std::pair{8, 6}, std::pair{8, 9}, std::pair{12, 0}, std::pair{12, 1}}) {
    SCOPED_TRACE("SM " + std::to_string(major) + "." + std::to_string(minor));
    gdn::Descriptor d_wide = d;
    d_wide.sm_major = major;
    d_wide.sm_minor = minor;
    d_wide.num_heads_v = 64;
    const gdn::Plan forced = gdn::SelectPlan(d_wide, 101376);
    EXPECT_EQ(forced.engine, gdn::Engine::kChunkedSplit);
    EXPECT_EQ(forced.chunk_size, 32);
    EXPECT_EQ(forced.v_block, 32);
    EXPECT_LE(forced.smem_bytes, 101376u);
    EXPECT_LE(forced.smem_bytes_prepare, 101376u);
    d_wide.preferred_engine = gdn::Engine::kAuto;
    EXPECT_EQ(gdn::SelectPlan(d_wide, 101376).engine, gdn::Engine::kChunked);
  }

  // Where neither split chunk fits, the request degrades rather than failing.
  const gdn::Plan tiny = gdn::SelectPlan(d, 48 * 1024);
  EXPECT_TRUE(tiny.supported);
  EXPECT_EQ(tiny.engine, gdn::Engine::kRecurrent);
}

TEST(GatedDeltaNetPlanTest, CompactCaptureUsesDeviceCountRecurrentTail) {
  namespace gdn = onnxruntime::contrib::cuda::gated_delta_net;
  gdn::Descriptor d{};
  d.total_tokens = 1024;
  d.batch = 2;
  d.num_heads_q = 1;
  d.num_heads_k = 1;
  d.num_heads_v = 2;
  d.head_size_qk = 128;
  d.head_size_v = 128;
  d.chunk_size = 64;
  d.state_update_capacity = 4;
  d.state_update_active = true;
  d.io_type = gdn::IoType::kFloat16;
  d.ragged = true;
  d.sm_major = 9;

  const gdn::Plan plan = gdn::SelectPlan(d, 232448);
  EXPECT_EQ(plan.engine, gdn::Engine::kChunked);
  EXPECT_TRUE(plan.state_update_tail_pass);

  d.state_update_active = false;
  d.num_heads_q = 16;
  d.num_heads_k = 16;
  d.num_heads_v = 48;
  d.batch = 1;
  const gdn::Plan inactive = gdn::SelectPlan(d, 232448);
  EXPECT_EQ(inactive.engine, gdn::Engine::kChunked);
  EXPECT_FALSE(inactive.state_update_tail_pass);
  EXPECT_TRUE(inactive.short_row_tail_pass);
}

TEST(GatedDeltaNetPlanTest, KdaSelectsBt16SplitEngine) {
  namespace gdn = onnxruntime::contrib::cuda::gated_delta_net;
  EXPECT_EQ(gdn::KdaSplitPrepareSmemBytes(16, 128, 128), 19520u);
  gdn::Descriptor d{};
  d.total_tokens = 128;
  d.batch = 1;
  d.num_heads_q = 16;
  d.num_heads_k = 16;
  d.num_heads_v = 16;
  d.head_size_qk = 128;
  d.head_size_v = 128;
  d.decay_per_key_dim = true;
  d.dt_bias_per_key_dim = true;
  d.gate_activation = gdn::GateActivation::kSigmoidDecay;
  d.beta_activation = gdn::BetaActivation::kSigmoid;
  d.qk_l2_norm = true;
  d.io_type = gdn::IoType::kBFloat16;
  d.sm_major = 9;

  const gdn::Plan plan = gdn::SelectPlan(d, 232448);
  EXPECT_TRUE(plan.supported);
  EXPECT_EQ(plan.engine, gdn::Engine::kChunkedSplit);
  EXPECT_EQ(plan.chunk_size, 16);
  EXPECT_EQ(plan.smem_bytes_prepare, 19520u);
  EXPECT_GT(plan.workspace_bytes, 0u);
}

namespace {

void KdaReference(const Geometry& g, const std::vector<float>& q_in, const std::vector<float>& k_in,
                  const std::vector<float>& v_in, const std::vector<float>& decay_in,
                  const std::vector<float>& beta_in, const std::vector<float>& state0_in,
                  const std::vector<float>& a_log_in, const std::vector<float>& dt_bias_in,
                  const std::vector<int32_t>& cu_in, float gate_lower_bound,
                  std::vector<float>* out, std::vector<float>* final_state,
                  int state_update_capacity = 0, const std::vector<int32_t>& capture_count = {},
                  std::vector<float>* state_update = nullptr) {
  const float scale = 1.0f / std::sqrt(static_cast<float>(g.dk));
  out->assign(static_cast<size_t>(g.total_tokens) * g.hv * g.dv, 0.0f);
  final_state->assign(static_cast<size_t>(g.batch) * g.hv * g.dv * g.dk, 0.0f);
  const int64_t decay_elements = static_cast<int64_t>(state_update_capacity) * g.hv * g.dk;
  const int64_t key_elements = static_cast<int64_t>(state_update_capacity) * g.hq * g.dk;
  const int64_t row_width =
      decay_elements + key_elements + static_cast<int64_t>(state_update_capacity) * g.hv * g.dv;
  if (state_update != nullptr) {
    state_update->assign(static_cast<size_t>(g.batch) * row_width, 0.0f);
  }

  std::vector<int32_t> cu = cu_in;
  if (cu.empty()) {
    cu.resize(g.batch + 1);
    for (int b = 0; b <= g.batch; ++b) cu[b] = b * (g.total_tokens / g.batch);
  }

  for (int b = 0; b < g.batch; ++b) {
    const int seq_len = cu[b + 1] - cu[b];
    const int captured = capture_count.empty()
                             ? 0
                             : std::clamp(capture_count[b], 0,
                                          std::min(state_update_capacity, seq_len));
    for (int hv = 0; hv < g.hv; ++hv) {
      const int hq = hv * g.hq / g.hv;
      std::vector<double> S(static_cast<size_t>(g.dk) * g.dv, 0.0);
      if (!state0_in.empty()) {
        for (int r = 0; r < g.dk; ++r) {
          for (int c = 0; c < g.dv; ++c) {
            const size_t si = ((static_cast<size_t>(b) * g.hv + hv) * g.dv + c) * g.dk + r;
            S[static_cast<size_t>(r) * g.dv + c] = state0_in[si];
          }
        }
      }
      for (int t = cu[b]; t < cu[b + 1]; ++t) {
        const int local_t = t - cu[b];
        std::vector<double> qv(g.dk), kv(g.dk), exp_g_vec(g.dk);
        double nq = 0.0, nk = 0.0;
        for (int i = 0; i < g.dk; ++i) {
          qv[i] = q_in[(static_cast<size_t>(t) * g.hq + hq) * g.dk + i];
          kv[i] = k_in[(static_cast<size_t>(t) * g.hq + hq) * g.dk + i];
          nq += qv[i] * qv[i];
          nk += kv[i] * kv[i];
        }
        nq = 1.0 / std::sqrt(nq + 1e-6);
        nk = 1.0 / std::sqrt(nk + 1e-6);
        for (int i = 0; i < g.dk; ++i) {
          qv[i] *= nq;
          kv[i] *= nk;
          const float raw = decay_in[(static_cast<size_t>(t) * g.hv + hv) * g.dk + i];
          const float bias = dt_bias_in[static_cast<size_t>(hv) * g.dk + i];
          const float a_scale = std::exp(a_log_in[hv]);
          const double g_val = static_cast<double>(gate_lower_bound) * Sigmoid(a_scale * (raw + bias));
          const double exp_g = std::exp(g_val);
          exp_g_vec[i] = exp_g;
          for (int c = 0; c < g.dv; ++c) {
            S[static_cast<size_t>(i) * g.dv + c] *= exp_g;
          }
        }
        const double beta = Sigmoid(beta_in[static_cast<size_t>(t) * g.hv + hv]);
        std::vector<double> delta_vec(g.dv);
        for (int c = 0; c < g.dv; ++c) {
          double acc = 0.0;
          for (int r = 0; r < g.dk; ++r) acc += S[static_cast<size_t>(r) * g.dv + c] * kv[r];
          const double vv = v_in[(static_cast<size_t>(t) * g.hv + hv) * g.dv + c];
          const double delta_v = beta * (vv - acc);
          delta_vec[c] = delta_v;
          double o_acc = 0.0;
          for (int r = 0; r < g.dk; ++r) {
            S[static_cast<size_t>(r) * g.dv + c] += kv[r] * delta_v;
            o_acc += S[static_cast<size_t>(r) * g.dv + c] * qv[r];
          }
          (*out)[(static_cast<size_t>(t) * g.hv + hv) * g.dv + c] = static_cast<float>(scale * o_acc);
        }
        if (state_update != nullptr && local_t < captured) {
          const int64_t row_base = static_cast<int64_t>(b) * row_width;
          for (int r = 0; r < g.dk; ++r) {
            (*state_update)[row_base + (static_cast<int64_t>(local_t) * g.hv + hv) * g.dk + r] =
                static_cast<float>(exp_g_vec[r]);
          }
          if (hv == hq * g.hv / g.hq) {
            for (int r = 0; r < g.dk; ++r) {
              (*state_update)[row_base + decay_elements +
                              (static_cast<int64_t>(local_t) * g.hq + hq) * g.dk + r] =
                  static_cast<float>(kv[r]);
            }
          }
          for (int c = 0; c < g.dv; ++c) {
            (*state_update)[row_base + decay_elements + key_elements +
                            (static_cast<int64_t>(local_t) * g.hv + hv) * g.dv + c] =
                static_cast<float>(delta_vec[c]);
          }
        }
      }
      for (int r = 0; r < g.dk; ++r) {
        for (int c = 0; c < g.dv; ++c) {
          const size_t si = ((static_cast<size_t>(b) * g.hv + hv) * g.dv + c) * g.dk + r;
          (*final_state)[si] = static_cast<float>(S[static_cast<size_t>(r) * g.dv + c]);
        }
      }
    }
  }
}

template <typename T>
void RunKdaTest(const Geometry& g, const std::vector<int32_t>& cu_seqlens, bool use_cpu,
                bool packed_qkv, float out_tol, float state_tol, int state_update_capacity = 0,
                const std::vector<int32_t>& capture_count = {}, bool use_webgpu = false) {
  std::mt19937 rng(42 + g.total_tokens);
  std::uniform_real_distribution<float> u(-1.0f, 1.0f);
  std::vector<float> q(static_cast<size_t>(g.total_tokens) * g.hq * g.dk);
  std::vector<float> k(static_cast<size_t>(g.total_tokens) * g.hq * g.dk);
  std::vector<float> v(static_cast<size_t>(g.total_tokens) * g.hv * g.dv);
  std::vector<float> decay(static_cast<size_t>(g.total_tokens) * g.hv * g.dk);
  std::vector<float> beta(static_cast<size_t>(g.total_tokens) * g.hv);
  std::vector<float> state0(static_cast<size_t>(g.batch) * g.hv * g.dv * g.dk);
  std::vector<float> a_log(g.hv);
  std::vector<float> dt_bias(static_cast<size_t>(g.hv) * g.dk);
  for (auto& x : q) x = 0.5f * u(rng);
  for (auto& x : k) x = 0.5f * u(rng);
  for (auto& x : v) x = 0.5f * u(rng);
  for (auto& x : decay) x = 0.5f * u(rng) - 1.5f;
  for (auto& x : beta) x = 0.5f * u(rng);
  for (auto& x : state0) x = 0.5f * u(rng);
  for (auto& x : a_log) x = 0.1f * u(rng);
  for (auto& x : dt_bias) x = 0.1f * u(rng);

  q = RoundToTensorType<T>(q);
  k = RoundToTensorType<T>(k);
  v = RoundToTensorType<T>(v);
  decay = RoundToTensorType<T>(decay);
  beta = RoundToTensorType<T>(beta);

  std::vector<float> ref_out, ref_state, ref_state_update;
  KdaReference(g, q, k, v, decay, beta, state0, a_log, dt_bias, cu_seqlens, -5.0f, &ref_out,
               &ref_state, state_update_capacity, capture_count,
               state_update_capacity > 0 ? &ref_state_update : nullptr);

  OpTester test("GatedDeltaNet", 1, onnxruntime::kMSDomain);
  test.AddAttribute("update_rule", std::string("gated_delta"));
  test.AddAttribute("gate_activation", std::string("sigmoid"));
  test.AddAttribute("beta_activation", std::string("sigmoid"));
  test.AddAttribute("qk_l2_norm", static_cast<int64_t>(1));
  test.AddAttribute("gate_lower_bound", -5.0f);
  if (state_update_capacity > 0) {
    test.AddAttribute("state_update_capacity", static_cast<int64_t>(state_update_capacity));
  }

  if (packed_qkv) {
    const size_t q_sz = static_cast<size_t>(g.hq) * g.dk;
    const size_t k_sz = q_sz;
    const size_t v_sz = static_cast<size_t>(g.hv) * g.dv;
    std::vector<float> packed;
    packed.reserve(static_cast<size_t>(g.total_tokens) * (q_sz + k_sz + v_sz));
    for (int t = 0; t < g.total_tokens; ++t) {
      packed.insert(packed.end(), q.begin() + t * q_sz, q.begin() + (t + 1) * q_sz);
      packed.insert(packed.end(), k.begin() + t * k_sz, k.begin() + (t + 1) * k_sz);
      packed.insert(packed.end(), v.begin() + t * v_sz, v.begin() + (t + 1) * v_sz);
    }
    test.AddInput<T>("query", {g.total_tokens, static_cast<int64_t>(q_sz + k_sz + v_sz)},
                     ToTensorType<T>(packed));
    test.AddOptionalInputEdge<T>();
    test.AddOptionalInputEdge<T>();
  } else {
    test.AddInput<T>("query", {g.total_tokens, g.hq, g.dk}, ToTensorType<T>(q));
    test.AddInput<T>("key", {g.total_tokens, g.hq, g.dk}, ToTensorType<T>(k));
    test.AddInput<T>("value", {g.total_tokens, g.hv, g.dv}, ToTensorType<T>(v));
  }
  if (cu_seqlens.empty()) {
    test.AddOptionalInputEdge<int32_t>();
  } else {
    test.AddInput<int32_t>("cu_seqlens", {static_cast<int64_t>(cu_seqlens.size())}, cu_seqlens);
  }
  test.AddInput<T>("decay", {g.total_tokens, g.hv, g.dk}, ToTensorType<T>(decay));
  test.AddInput<T>("beta", {g.total_tokens, g.hv}, ToTensorType<T>(beta));
  test.AddInput<float>("initial_state", {g.batch, g.hv, g.dv, g.dk}, state0);
  test.AddInput<float>("a_log", {g.hv}, a_log);
  test.AddInput<float>("dt_bias", {g.hv, g.dk}, dt_bias);
  if (state_update_capacity > 0) {
    test.AddInput<int32_t>("capture_count", {g.batch}, capture_count);
  }
  test.AddOutput<T>("output", {g.total_tokens, g.hv, g.dv}, ToTensorType<T>(ref_out), false,
                    out_tol, out_tol);
  test.AddOutput<float>("final_state", {g.batch, g.hv, g.dv, g.dk}, ref_state, false, state_tol,
                        state_tol);
  if (state_update_capacity > 0) {
    const int64_t width =
        static_cast<int64_t>(state_update_capacity) * (g.hv * g.dk + g.hq * g.dk + g.hv * g.dv);
    test.AddOutput<float>("state_update", {g.batch, width}, ref_state_update, false, state_tol,
                          state_tol);
  }

  std::vector<std::unique_ptr<IExecutionProvider>> eps;
  if (use_webgpu) {
    auto ep = DefaultWebGpuExecutionProvider();
    if (!ep) {
      GTEST_SKIP() << "WebGPU execution provider is not available";
      return;
    }
    eps.push_back(std::move(ep));
  } else if (use_cpu) {
    eps.push_back(DefaultCpuExecutionProvider());
  } else {
    eps.push_back(DefaultCudaExecutionProvider());
  }
  test.Run(OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &eps);
}

// A 32-token, single-head float16 KDA prefill whose FP32 initial state holds 1e5, beyond the float16 maximum of 65504.
// The gate is off and beta is zero, so the state never changes and column 0 of every output token reads 1e5 * 0.125.
// The expected outputs are those exact values.
void AddKdaFp16ExtremeStateCase(OpTester& test) {
  Geometry g{32, 1, 1, 1, kDim, kDim};
  std::vector<float> q(static_cast<size_t>(g.total_tokens) * g.dk, 0.0f);
  std::vector<float> k(static_cast<size_t>(g.total_tokens) * g.dk, 0.0f);
  std::vector<float> v(static_cast<size_t>(g.total_tokens) * g.dv, 0.0f);
  std::vector<float> decay(static_cast<size_t>(g.total_tokens) * g.dk, 0.0f);
  std::vector<float> beta(static_cast<size_t>(g.total_tokens), 0.0f);
  std::vector<float> state0(static_cast<size_t>(g.dv) * g.dk, 0.0f);
  for (int t = 0; t < g.total_tokens; ++t) {
    q[static_cast<size_t>(t) * g.dk] = 0.125f;
  }
  state0[0] = 100000.0f;

  std::vector<float> ref_out(static_cast<size_t>(g.total_tokens) * g.dv, 0.0f);
  for (int t = 0; t < g.total_tokens; ++t) {
    ref_out[static_cast<size_t>(t) * g.dv] = 100000.0f * 0.125f;
  }

  test.AddAttribute("update_rule", std::string("gated_delta"));
  test.AddAttribute("gate_activation", std::string("none"));
  test.AddAttribute("beta_activation", std::string("none"));
  test.AddAttribute("qk_l2_norm", static_cast<int64_t>(0));
  test.AddAttribute("scale", 1.0f);
  test.AddInput<MLFloat16>("query", {g.total_tokens, 1, g.dk}, ToFloat16(q));
  test.AddInput<MLFloat16>("key", {g.total_tokens, 1, g.dk}, ToFloat16(k));
  test.AddInput<MLFloat16>("value", {g.total_tokens, 1, g.dv}, ToFloat16(v));
  test.AddOptionalInputEdge<int32_t>();
  test.AddInput<MLFloat16>("decay", {g.total_tokens, 1, g.dk}, ToFloat16(decay));
  test.AddInput<MLFloat16>("beta", {g.total_tokens, 1}, ToFloat16(beta));
  test.AddInput<float>("initial_state", {1, 1, g.dv, g.dk}, state0);
  test.AddOutput<MLFloat16>("output", {g.total_tokens, 1, g.dv}, ToFloat16(ref_out), false, 0.0f, 0.0f);
  test.AddOutput<float>("final_state", {1, 1, g.dv, g.dk}, state0, false, 0.0f, 0.0f);
}

}  // namespace

TEST(GatedDeltaNetTest, KdaCpuRecurrentAndVarlen) {
  Geometry g{19, 2, 4, 4, 32, 32};
  RunKdaTest<float>(g, {0, 7, 19}, /*use_cpu=*/true, /*packed_qkv=*/false, 1e-4f, 1e-4f, 4, {3, 2});
  RunKdaTest<MLFloat16>(g, {0, 7, 19}, /*use_cpu=*/true, /*packed_qkv=*/true, 5e-3f, 1e-2f, 3,
                        {2, 0});
  RunKdaTest<BFloat16>(g, {0, 7, 19}, /*use_cpu=*/true, /*packed_qkv=*/true, 1.5e-2f, 2e-2f, 3,
                       {2, 1});
}

TEST(GatedDeltaNetTest, KdaCudaDecodeAndSplitChunkedPrefill) {
  if (NeedSkipGatedDeltaNetTest()) return;
  for (int total_tokens : {1, 5, 16, 33, 64, 130}) {
    SCOPED_TRACE(total_tokens);
    Geometry g{total_tokens, 1, 4, 4, kDim, kDim};
    RunKdaTest<MLFloat16>(g, {}, /*use_cpu=*/false, /*packed_qkv=*/true, 5e-3f, 1e-2f);
    RunKdaTest<BFloat16>(g, {}, /*use_cpu=*/false, /*packed_qkv=*/true, 1.5e-2f, 2e-2f);
  }
  Geometry ragged{130, 3, 4, 4, kDim, kDim};
  RunKdaTest<MLFloat16>(ragged, {0, 5, 49, 130}, /*use_cpu=*/false, /*packed_qkv=*/true, 5e-3f,
                        1e-2f, 4, {3, 0, 2});
  RunKdaTest<BFloat16>(ragged, {0, 5, 49, 130}, /*use_cpu=*/false, /*packed_qkv=*/true, 1.5e-2f,
                       2e-2f, 4, {3, 0, 2});
}

TEST(GatedDeltaNetWebGpuTest, KdaRecurrentVarlenAndCompactCapture) {
  if (NeedSkipGatedDeltaNetWebGpuTest()) {
    GTEST_SKIP() << "WebGPU execution provider is not available";
  }
  Geometry g{13, 2, 2, 4, 16, 8};
  RunKdaTest<float>(g, {0, 5, 13}, /*use_cpu=*/false, /*packed_qkv=*/false, 5e-4f, 5e-4f, 4,
                    {3, 2}, /*use_webgpu=*/true);
  RunKdaTest<MLFloat16>(g, {0, 5, 13}, /*use_cpu=*/false, /*packed_qkv=*/true, 5e-3f, 5e-3f, 4,
                        {3, 2}, /*use_webgpu=*/true);
}

TEST(GatedDeltaNetWebGpuTest, KdaSubgroupReductionsShortUpdate) {
  if (NeedSkipGatedDeltaNetWebGpuTest()) {
    GTEST_SKIP() << "WebGPU execution provider is not available";
  }
  Geometry g{9, 2, 1, 2, 128, 128};
  RunKdaTest<float>(g, {0, 3, 9}, /*use_cpu=*/false, /*packed_qkv=*/false, 5e-4f, 5e-4f, 4,
                    {3, 2}, /*use_webgpu=*/true);
  RunKdaTest<MLFloat16>(g, {0, 3, 9}, /*use_cpu=*/false, /*packed_qkv=*/true, 5e-3f, 5e-3f, 4,
                        {3, 2}, /*use_webgpu=*/true);
}

TEST(GatedDeltaNetTest, CpuScalarUpdateRulesAndValidation) {
  Geometry g{9, 2, 2, 4, 16, 8};
  Inputs in = MakeInputs(g, 331);
  in.cu_seqlens = {0, 4, 9};
  for (const char* rule : {"linear", "gated", "delta", "gated_delta"}) {
    for (const char* gate_act : {"none", "softplus", "sigmoid"}) {
      if ((std::string(rule) == "linear" || std::string(rule) == "delta") &&
          std::string(gate_act) != "none") {
        continue;
      }
      SCOPED_TRACE(MakeString("rule=", rule, " gate=", gate_act));
      Options o;
      o.update_rule = rule;
      o.gate_activation = gate_act;
      o.beta_activation = "sigmoid";
      o.qk_l2_norm = 1;
      o.state_update_capacity = 3;
      Inputs case_in = in;
      case_in.capture_count = {2, 1};
      std::vector<float> ref_out, ref_state, ref_state_update;
      Reference(g, o, case_in, &ref_out, &ref_state, &ref_state_update);

      OpTester test("GatedDeltaNet", 1, onnxruntime::kMSDomain);
      AddCommonAttrs(test, o);
      test.AddInput<float>("query", {g.total_tokens, g.hq, g.dk}, case_in.q);
      test.AddInput<float>("key", {g.total_tokens, g.hq, g.dk}, case_in.k);
      test.AddInput<float>("value", {g.total_tokens, g.hv, g.dv}, case_in.v);
      test.AddInput<int32_t>("cu_seqlens", {3}, case_in.cu_seqlens);
      if (std::string(rule) == "gated" || std::string(rule) == "gated_delta") {
        test.AddInput<float>("decay", {g.total_tokens, g.hv}, case_in.decay);
      } else {
        test.AddOptionalInputEdge<float>();
      }
      if (std::string(rule) == "delta" || std::string(rule) == "gated_delta") {
        test.AddInput<float>("beta", {g.total_tokens, g.hv}, case_in.beta);
      } else {
        test.AddOptionalInputEdge<float>();
      }
      test.AddInput<float>("initial_state", {g.batch, g.hv, g.dv, g.dk}, case_in.state0);
      if (std::string(gate_act) != "none") {
        test.AddInput<float>("a_log", {g.hv}, case_in.a_log);
        test.AddInput<float>("dt_bias", {g.hv}, case_in.dt_bias);
      } else {
        test.AddOptionalInputEdge<float>();
        test.AddOptionalInputEdge<float>();
      }
      test.AddInput<int32_t>("capture_count", {g.batch}, case_in.capture_count);
      test.AddOutput<float>("output", {g.total_tokens, g.hv, g.dv}, ref_out, false, 1e-4f, 1e-4f);
      test.AddOutput<float>("final_state", {g.batch, g.hv, g.dv, g.dk}, ref_state, false, 1e-4f,
                            1e-4f);
      const int64_t width = 3 * (g.hv + g.hq * g.dk + g.hv * g.dv);
      test.AddOutput<float>("state_update", {g.batch, width}, ref_state_update, false, 1e-4f,
                            1e-4f);
      std::vector<std::unique_ptr<IExecutionProvider>> eps;
      eps.push_back(DefaultCpuExecutionProvider());
      test.Run(OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &eps);
    }
  }

  // Non-negative gate_lower_bound must be rejected.
  {
    OpTester test("GatedDeltaNet", 1, onnxruntime::kMSDomain);
    test.AddAttribute("update_rule", std::string("linear"));
    test.AddAttribute("gate_lower_bound", 0.0f);
    test.AddInput<float>("query", {2, 1, 4}, std::vector<float>(8, 0.1f));
    test.AddInput<float>("key", {2, 1, 4}, std::vector<float>(8, 0.1f));
    test.AddInput<float>("value", {2, 1, 4}, std::vector<float>(8, 0.1f));
    test.AddOptionalInputEdge<int32_t>();
    test.AddOptionalInputEdge<float>();
    test.AddOptionalInputEdge<float>();
    test.AddInput<float>("initial_state", {1, 1, 4, 4}, std::vector<float>(16, 0.0f));
    test.AddOutput<float>("output", {2, 1, 4}, std::vector<float>(8, 0.0f));
    std::vector<std::unique_ptr<IExecutionProvider>> eps;
    eps.push_back(DefaultCpuExecutionProvider());
    test.Run(OpTester::ExpectResult::kExpectFailure, "gate_lower_bound must be finite and negative",
             {}, nullptr, &eps);
  }

  // Malformed cu_seqlens must be rejected on CPU before launching parallel workers.
  {
    OpTester test("GatedDeltaNet", 1, onnxruntime::kMSDomain);
    test.AddAttribute("update_rule", std::string("linear"));
    test.AddInput<float>("query", {3, 1, 4}, std::vector<float>(12, 0.1f));
    test.AddInput<float>("key", {3, 1, 4}, std::vector<float>(12, 0.1f));
    test.AddInput<float>("value", {3, 1, 4}, std::vector<float>(12, 0.1f));
    test.AddInput<int32_t>("cu_seqlens", {4}, {0, 2, 1, 3});
    test.AddOutput<float>("output", {3, 1, 4}, std::vector<float>(12, 0.0f));
    std::vector<std::unique_ptr<IExecutionProvider>> eps;
    eps.push_back(DefaultCpuExecutionProvider());
    test.Run(OpTester::ExpectResult::kExpectFailure, "cu_seqlens must be non-decreasing", {},
             nullptr, &eps);
  }

  // Scalar runtime initial_state with rank-3 Q/K/V and no cu_seqlens must be rejected cleanly.
  {
    OpTester test("GatedDeltaNet", 1, onnxruntime::kMSDomain);
    test.AddShapeToTensorData(false);
    test.AddAttribute("update_rule", std::string("linear"));
    test.AddInput<float>("query", {2, 1, 4}, std::vector<float>(8, 0.1f));
    test.AddInput<float>("key", {2, 1, 4}, std::vector<float>(8, 0.1f));
    test.AddInput<float>("value", {2, 1, 4}, std::vector<float>(8, 0.1f));
    test.AddOptionalInputEdge<int32_t>();
    test.AddOptionalInputEdge<float>();
    test.AddOptionalInputEdge<float>();
    test.AddInput<float>("initial_state", {}, {1.0f});
    test.AddOutput<float>("output", {2, 1, 4}, std::vector<float>(8, 0.0f));
    std::vector<std::unique_ptr<IExecutionProvider>> eps;
    eps.push_back(DefaultCpuExecutionProvider());
    test.Run(OpTester::ExpectResult::kExpectFailure, "initial_state must be rank 4", {}, nullptr,
             &eps);
  }
}

TEST(GatedDeltaNetTest, KdaCudaMultiPassCarryAndExtremeFp16State) {
  if (NeedSkipGatedDeltaNetTest()) return;
  // 1. Force multiple workspace passes in KDA split prefill:
  // At batch=2, hv=128, dk=128, dv=128, BT=16, one chunk across all batch*heads uses
  // 2 * 128 * KdaSplitTileBytes(16, 128, 128) = 256 * 21520 ~= 5.25 MiB.
  // 13 chunks per sequence (416 total tokens) require 68.30 MiB > 64 MiB workspace cap,
  // forcing multiple passes (chunks_per_pass = 9 < 13) through the carry buffer.
  {
    namespace gdn = onnxruntime::contrib::cuda::gated_delta_net;
    gdn::Descriptor d{};
    d.total_tokens = 416;
    d.batch = 2;
    d.num_heads_q = 4;
    d.num_heads_k = 4;
    d.num_heads_v = 128;
    d.head_size_qk = 128;
    d.head_size_v = 128;
    d.decay_per_key_dim = true;
    d.dt_bias_per_key_dim = true;
    d.gate_activation = gdn::GateActivation::kSigmoidDecay;
    d.beta_activation = gdn::BetaActivation::kSigmoid;
    d.qk_l2_norm = true;
    d.io_type = gdn::IoType::kFloat16;
    d.sm_major = 8;
    const gdn::Plan plan = gdn::SelectPlan(d, 160 * 1024);
    ASSERT_TRUE(plan.supported);
    ASSERT_EQ(plan.engine, gdn::Engine::kChunkedSplit);
    ASSERT_LT(plan.chunks_per_pass, 13) << "must walk in multiple passes";

    Geometry g{416, 2, 4, 128, kDim, kDim};
    RunKdaTest<MLFloat16>(g, {}, /*use_cpu=*/false, /*packed_qkv=*/false, 8e-3f, 1.5e-2f);
  }

  // 2. FP16 KDA split engine with FP32 initial state outside FP16 range (100000.0f > 65504.0f)
  // must preserve the FP32 state range without overflowing to Inf or NaN.
  {
    OpTester test("GatedDeltaNet", 1, onnxruntime::kMSDomain);
    AddKdaFp16ExtremeStateCase(test);
    std::vector<std::unique_ptr<IExecutionProvider>> eps;
    eps.push_back(DefaultCudaExecutionProvider());
    test.Run(OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &eps);
  }
}

TEST(GatedDeltaNetTest, KdaCudaFp16StateGuardSessionOptionAndEnv) {
  if (NeedSkipGatedDeltaNetTest()) return;

  enum class Outcome { kExact,
                       kOverflow,
                       kRejected };
  const std::string rejected_message =
      "ep.cuda.gated_delta_net_fp16_state_guard (ORT_GDN_FP16_STATE_GUARD) must be exactly \"0\" or \"1\"";

  // A null env or session value leaves that source unset.
  auto run = [&](const char* env, const char* session, Outcome outcome) {
    ScopedEnvironmentVariables scoped_env_vars{EnvVarMap{
        {"ORT_GDN_FP16_STATE_GUARD", env != nullptr ? optional<std::string>(env) : optional<std::string>()}}};
    SessionOptions session_options;
    if (session != nullptr) {
      ASSERT_STATUS_OK(session_options.config_options.AddConfigEntry(
          kOrtSessionOptionsCudaGatedDeltaNetFp16StateGuard, session));
    }

    OpTester test("GatedDeltaNet", 1, onnxruntime::kMSDomain);
    AddKdaFp16ExtremeStateCase(test);
    std::vector<std::unique_ptr<IExecutionProvider>> eps;
    eps.push_back(DefaultCudaExecutionProvider());
    if (outcome == Outcome::kRejected) {
      test.Run(session_options, OpTester::ExpectResult::kExpectFailure, rejected_message, {}, nullptr, &eps);
      return;
    }
    if (outcome == Outcome::kOverflow) {
      // The unguarded scan rounds the 1e5 state element to inf, so the output and the final state are not finite.
      test.SetCustomOutputVerifier([](const std::vector<OrtValue>& fetches, const std::string&) {
        ASSERT_EQ(fetches.size(), 2u);
        const Tensor& output = fetches[0].Get<Tensor>();
        const Tensor& final_state = fetches[1].Get<Tensor>();
        const auto output_data = output.DataAsSpan<MLFloat16>();
        const auto state_data = final_state.DataAsSpan<float>();
        EXPECT_TRUE(std::any_of(output_data.begin(), output_data.end(),
                                [](MLFloat16 x) { return !std::isfinite(x.ToFloat()); }));
        EXPECT_TRUE(std::any_of(state_data.begin(), state_data.end(),
                                [](float x) { return !std::isfinite(x); }));
      });
    }
    test.Run(session_options, OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &eps);
  };

  // The guard is on by default, and by an explicit value from either source.
  run(nullptr, nullptr, Outcome::kExact);
  run(nullptr, "1", Outcome::kExact);
  run("1", nullptr, Outcome::kExact);

  // Off, the float16 state is not range checked.
  run(nullptr, "0", Outcome::kOverflow);
  run("0", nullptr, Outcome::kOverflow);

  // The session option wins over the environment, even over an invalid value.
  run("0", "1", Outcome::kExact);
  run("1", "0", Outcome::kOverflow);
  run("invalid", "1", Outcome::kExact);
  run("invalid", "0", Outcome::kOverflow);

  // Only exactly "0" and "1" are accepted.
  for (const char* invalid : {"2", "-1", "00", "01", "true", "yes", " 1", "1 "}) {
    SCOPED_TRACE(invalid);
    run(nullptr, invalid, Outcome::kRejected);
    run(invalid, nullptr, Outcome::kRejected);
  }
  run(nullptr, "", Outcome::kRejected);
}

TEST(GatedDeltaNetTest, KdaCudaFp16StateGuardOffMatchesReference) {
  if (NeedSkipGatedDeltaNetTest()) return;
  // Without a state element beyond the float16 range the unguarded scan meets the tolerances of the guarded one. The
  // switch is for float16 only, so bfloat16 is unaffected by it.
  ScopedEnvironmentVariables scoped_env_vars{EnvVarMap{{"ORT_GDN_FP16_STATE_GUARD", "0"}}};
  for (int total_tokens : {33, 130}) {
    SCOPED_TRACE(total_tokens);
    Geometry g{total_tokens, 1, 4, 4, kDim, kDim};
    RunKdaTest<MLFloat16>(g, {}, /*use_cpu=*/false, /*packed_qkv=*/true, 5e-3f, 1e-2f);
    RunKdaTest<BFloat16>(g, {}, /*use_cpu=*/false, /*packed_qkv=*/true, 1.5e-2f, 2e-2f);
  }
  Geometry ragged{130, 3, 4, 4, kDim, kDim};
  RunKdaTest<MLFloat16>(ragged, {0, 5, 49, 130}, /*use_cpu=*/false, /*packed_qkv=*/true, 5e-3f, 1e-2f, 4,
                        {3, 0, 2});
}

TEST(GatedDeltaNetTest, ScalarSigmoidGateLowerBoundSplitAndBf16Fallback) {
  if (NeedSkipGatedDeltaNetSplitTest()) return;
  Geometry g{64, 1, 1, 2, kDim, kDim};
  Inputs in = MakeInputs(g, 271);
  Options o;
  o.update_rule = "gated_delta";
  o.gate_activation = "sigmoid";
  o.beta_activation = "sigmoid";
  o.qk_l2_norm = 1;
  o.gate_lower_bound = -1.75f;

  {
    ScopedEnvironmentVariables scoped_env_vars{EnvVarMap{{"ORT_GDN_PLAN", "chunked_split"}}};
    RunTypedCase<MLFloat16>(g, o, in, 2e-2f, 2e-2f);
    RunTypedCase<BFloat16>(g, o, in, 2e-2f, 2e-2f);
  }

  // Force the fp16-mode K2 state guard to re-run the chunk with RunScanStepExactBf16Fallback,
  // which recomputes EffectiveDecay from the input tensors and must honor gate_lower_bound.
  Inputs tiny_state_in = in;
  for (float& x : tiny_state_in.state0) x *= 1.0e-8f;
  ScopedEnvironmentVariables scoped_env_vars{
      EnvVarMap{{"ORT_GDN_PLAN", "chunked_split"}, {"ORT_GDN_BF16_PRECISION", "fp16"}}};
  RunTypedCase<BFloat16>(g, o, tiny_state_in, 2e-2f, 2e-2f);
}

template <typename T>
void RunKdaSaturatedGatesCase(bool isolated_resets) {
  Geometry g{36, 1, 2, 2, kDim, kDim};
  std::mt19937 rng(isolated_resets ? 509 : 503);
  std::uniform_real_distribution<float> u(-1.0f, 1.0f);
  std::vector<float> q(static_cast<size_t>(g.total_tokens) * g.hq * g.dk);
  std::vector<float> k(static_cast<size_t>(g.total_tokens) * g.hq * g.dk);
  std::vector<float> v(static_cast<size_t>(g.total_tokens) * g.hv * g.dv);
  std::vector<float> decay(static_cast<size_t>(g.total_tokens) * g.hv * g.dk, -0.2f);
  std::vector<float> beta(static_cast<size_t>(g.total_tokens) * g.hv);
  std::vector<float> state0(static_cast<size_t>(g.batch) * g.hv * g.dv * g.dk);
  for (auto& x : q) x = 0.5f * u(rng);
  for (auto& x : k) x = 0.5f * u(rng);
  for (auto& x : v) x = 0.5f * u(rng);
  for (auto& x : beta) x = 0.5f * u(rng);
  for (auto& x : state0) x = 0.1f * u(rng);

  q = RoundToTensorType<T>(q);
  k = RoundToTensorType<T>(k);
  v = RoundToTensorType<T>(v);

  if (isolated_resets) {
    for (int t : {0, 1, 7, 16, 17, 31}) {
      for (int i = 0; i < g.hv * g.dk; ++i) {
        decay[static_cast<size_t>(t) * g.hv * g.dk + i] = -std::numeric_limits<float>::max();
      }
    }
  } else {
    std::fill(decay.begin(), decay.end(), -std::numeric_limits<float>::max());
  }

  const float scale = 1.0f / std::sqrt(static_cast<float>(g.dk));
  std::vector<float> ref_out(static_cast<size_t>(g.total_tokens) * g.hv * g.dv, 0.0f);
  std::vector<float> ref_state(static_cast<size_t>(g.batch) * g.hv * g.dv * g.dk, 0.0f);
  for (int hv = 0; hv < g.hv; ++hv) {
    const int hq = hv * g.hq / g.hv;
    std::vector<double> S(static_cast<size_t>(g.dk) * g.dv, 0.0);
    for (int r = 0; r < g.dk; ++r) {
      for (int c = 0; c < g.dv; ++c) {
        S[static_cast<size_t>(r) * g.dv + c] = state0[(static_cast<size_t>(hv) * g.dv + c) * g.dk + r];
      }
    }
    for (int t = 0; t < g.total_tokens; ++t) {
      std::vector<double> qv(g.dk), kv(g.dk);
      double nq = 0.0, nk = 0.0;
      for (int i = 0; i < g.dk; ++i) {
        qv[i] = q[(static_cast<size_t>(t) * g.hq + hq) * g.dk + i];
        kv[i] = k[(static_cast<size_t>(t) * g.hq + hq) * g.dk + i];
        nq += qv[i] * qv[i];
        nk += kv[i] * kv[i];
      }
      nq = 1.0 / std::sqrt(nq + 1e-12);
      nk = 1.0 / std::sqrt(nk + 1e-12);
      for (int i = 0; i < g.dk; ++i) {
        qv[i] *= nq;
        kv[i] *= nk;
        const double exp_g = std::exp(static_cast<double>(
            decay[(static_cast<size_t>(t) * g.hv + hv) * g.dk + i]));
        for (int c = 0; c < g.dv; ++c) S[static_cast<size_t>(i) * g.dv + c] *= exp_g;
      }
      const double b_val = Sigmoid(beta[static_cast<size_t>(t) * g.hv + hv]);
      for (int c = 0; c < g.dv; ++c) {
        double acc = 0.0;
        for (int r = 0; r < g.dk; ++r) acc += S[static_cast<size_t>(r) * g.dv + c] * kv[r];
        const double vv = v[(static_cast<size_t>(t) * g.hv + hv) * g.dv + c];
        const double delta_v = b_val * (vv - acc);
        double o_acc = 0.0;
        for (int r = 0; r < g.dk; ++r) {
          S[static_cast<size_t>(r) * g.dv + c] += kv[r] * delta_v;
          o_acc += S[static_cast<size_t>(r) * g.dv + c] * qv[r];
        }
        ref_out[(static_cast<size_t>(t) * g.hv + hv) * g.dv + c] =
            static_cast<float>(scale * o_acc);
      }
    }
    for (int r = 0; r < g.dk; ++r) {
      for (int c = 0; c < g.dv; ++c) {
        ref_state[(static_cast<size_t>(hv) * g.dv + c) * g.dk + r] =
            static_cast<float>(S[static_cast<size_t>(r) * g.dv + c]);
      }
    }
  }

  OpTester test("GatedDeltaNet", 1, onnxruntime::kMSDomain);
  test.AddAttribute("update_rule", std::string("gated_delta"));
  test.AddAttribute("gate_activation", std::string("none"));
  test.AddAttribute("beta_activation", std::string("sigmoid"));
  test.AddAttribute("qk_l2_norm", static_cast<int64_t>(1));
  test.AddInput<T>("query", {g.total_tokens, g.hq, g.dk}, ToTensorType<T>(q));
  test.AddInput<T>("key", {g.total_tokens, g.hq, g.dk}, ToTensorType<T>(k));
  test.AddInput<T>("value", {g.total_tokens, g.hv, g.dv}, ToTensorType<T>(v));
  test.AddOptionalInputEdge<int32_t>();
  test.AddInput<float>("decay", {g.total_tokens, g.hv, g.dk}, decay);
  test.AddInput<float>("beta", {g.total_tokens, g.hv}, beta);
  test.AddInput<float>("initial_state", {g.batch, g.hv, g.dv, g.dk}, state0);
  test.AddOutput<T>("output", {g.total_tokens, g.hv, g.dv}, ToTensorType<T>(ref_out), false, 3e-2f,
                    3e-2f);
  test.AddOutput<float>("final_state", {g.batch, g.hv, g.dv, g.dk}, ref_state, false, 3e-2f,
                        3e-2f);

  std::vector<std::unique_ptr<IExecutionProvider>> eps;
  eps.push_back(DefaultCudaExecutionProvider());
  test.Run(OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &eps);
}

TEST(GatedDeltaNetTest, KdaSplitFiniteSaturatingGates) {
  if (NeedSkipGatedDeltaNetTest()) return;
  for (bool isolated_resets : {false, true}) {
    SCOPED_TRACE(isolated_resets);
    RunKdaSaturatedGatesCase<MLFloat16>(isolated_resets);
    RunKdaSaturatedGatesCase<BFloat16>(isolated_resets);
  }
}

template <typename T>
void RunKdaSingleFiniteResetCase(int reset_token, bool native_state) {
  Geometry g{reset_token == 0 ? 32 : 33, 1, 1, 1, kDim, kDim};
  const size_t qkv_size = static_cast<size_t>(g.total_tokens) * g.dk;
  std::vector<float> q(qkv_size, 0.0f), k(qkv_size, 0.0f), v(qkv_size, 0.0f);
  std::vector<float> decay(qkv_size, -0.2f);
  std::vector<float> beta(static_cast<size_t>(g.total_tokens), 0.5f);
  std::vector<float> state0(static_cast<size_t>(g.dv) * g.dk, 0.0f);
  for (int t = 0; t < g.total_tokens; ++t) {
    q[static_cast<size_t>(t) * g.dk] = 1.0f;
    k[static_cast<size_t>(t) * g.dk] = 1.0f;
    v[static_cast<size_t>(t) * g.dv] = 1.0f;
  }
  // Exactly one finite reset: the later FP32 prefixes stay finite and equal, unlike repeated-reset overflow cases.
  std::fill_n(decay.begin() + static_cast<size_t>(reset_token) * g.dk, g.dk,
              -std::numeric_limits<float>::max());
  std::vector<float> ref_out(qkv_size, 0.0f), ref_state(state0.size(), 0.0f);
  double state = 0.0;
  for (int t = 0; t < g.total_tokens; ++t) {
    state = 0.5 + 0.5 * std::exp(static_cast<double>(decay[static_cast<size_t>(t) * g.dk])) * state;
    ref_out[static_cast<size_t>(t) * g.dv] = static_cast<float>(state);
  }
  ref_state[0] = static_cast<float>(state);
  ASSERT_NEAR(ref_out[static_cast<size_t>(reset_token + 15) * g.dv], 0.846547f, 1e-6f);

  OpTester test("GatedDeltaNet", 1, onnxruntime::kMSDomain);
  test.AddAttribute("update_rule", std::string("gated_delta"));
  test.AddAttribute("gate_activation", std::string("none"));
  test.AddAttribute("beta_activation", std::string("none"));
  test.AddAttribute("qk_l2_norm", static_cast<int64_t>(0));
  test.AddAttribute("scale", 1.0f);
  test.AddInput<T>("query", {g.total_tokens, 1, g.dk}, ToTensorType<T>(q));
  test.AddInput<T>("key", {g.total_tokens, 1, g.dk}, ToTensorType<T>(k));
  test.AddInput<T>("value", {g.total_tokens, 1, g.dv}, ToTensorType<T>(v));
  test.AddOptionalInputEdge<int32_t>();
  test.AddInput<float>("decay", {g.total_tokens, 1, g.dk}, decay);
  test.AddInput<float>("beta", {g.total_tokens, 1}, beta);
  test.AddInput<float>("initial_state", {1, 1, g.dv, g.dk}, state0);
  const float tolerance = std::is_same_v<T, MLFloat16> ? 2e-3f : 1e-2f;
  test.AddOutput<T>("output", {g.total_tokens, 1, g.dv}, ToTensorType<T>(ref_out), false, tolerance, tolerance);
  test.AddOutput<float>("final_state", {1, 1, g.dv, g.dk}, ref_state, false, tolerance, tolerance);
  SessionOptions session_options;
  ASSERT_STATUS_OK(session_options.config_options.AddConfigEntry(
      kOrtSessionOptionsCudaGatedDeltaNetFp16StateGuard, native_state ? "0" : "1"));
  ASSERT_STATUS_OK(session_options.config_options.AddConfigEntry(
      kOrtSessionOptionsCudaGatedDeltaNetBf16Precision, native_state ? "bf16" : "fp32"));
  std::vector<std::unique_ptr<IExecutionProvider>> eps;
  eps.push_back(DefaultCudaExecutionProvider());
  test.Run(session_options, OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &eps);
}

TEST(GatedDeltaNetTest, KdaSplitSingleFiniteResetPreservesRelativeDecay) {
  if (NeedSkipGatedDeltaNetTest()) return;
  ScopedEnvironmentVariables scoped_env_vars{EnvVarMap{{"ORT_GDN_PLAN", "chunked_split"}}};
  for (int reset_token : {0, 16}) {
    for (bool native_state : {false, true}) {
      SCOPED_TRACE(MakeString("reset_token=", reset_token, ", native_state=", native_state));
      RunKdaSingleFiniteResetCase<MLFloat16>(reset_token, native_state);
      RunKdaSingleFiniteResetCase<BFloat16>(reset_token, native_state);
    }
  }
}

TEST(GatedDeltaNetTest, PendingStateUpdateRejectsFinalStateOverlap) {
  auto run_case = [&](bool use_cuda, bool overlap_final_state) {
    std::unique_ptr<IExecutionProvider> ep =
        use_cuda ? DefaultCudaExecutionProvider() : DefaultCpuExecutionProvider();
    if (!ep) return;
    if (use_cuda && !HasCudaEnvironment(0)) return;
    IExecutionProvider* ep_ptr = ep.get();

    constexpr int64_t kTokens = 2;
    constexpr int64_t kBatch = 1;
    constexpr int64_t kHq = 1;
    constexpr int64_t kHv = 1;
    constexpr int64_t kDk = 4;
    constexpr int64_t kDv = 4;
    constexpr int64_t kCap = 2;
    const int64_t state_elems = kBatch * kHv * kDv * kDk;
    const int64_t update_elems = kBatch * kCap * (kHv + kHq * kDk + kHv * kDv);

    std::unordered_map<std::string, int> domain_to_version = {{kMSDomain, 1}};
    std::vector<ONNX_NAMESPACE::FunctionProto> functions;
    auto model = std::make_unique<Model>(
        "gdn_pending_overlap", true, ModelMetaData(), PathString(),
        IOnnxRuntimeOpSchemaRegistryList(), domain_to_version, functions,
        DefaultLoggingManager().DefaultLogger(), ModelOptions(true, true));
    auto& graph = model->MainGraph();
    std::vector<ONNX_NAMESPACE::TypeProto> types;
    types.reserve(16);
    auto make_type = [&](int elem_type, std::initializer_list<int64_t> dims) {
      types.emplace_back();
      auto* t = &types.back();
      t->mutable_tensor_type()->set_elem_type(elem_type);
      for (int64_t d : dims) t->mutable_tensor_type()->mutable_shape()->add_dim()->set_dim_value(d);
      return t;
    };
    auto& q_arg = graph.GetOrCreateNodeArg("q", make_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT, {kTokens, kHq, kDk}));
    auto& k_arg = graph.GetOrCreateNodeArg("k", make_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT, {kTokens, kHq, kDk}));
    auto& v_arg = graph.GetOrCreateNodeArg("v", make_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT, {kTokens, kHv, kDv}));
    auto& empty = graph.GetOrCreateNodeArg("", nullptr);
    auto& d_arg = graph.GetOrCreateNodeArg("d", make_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT, {kTokens, kHv}));
    auto& b_arg = graph.GetOrCreateNodeArg("b", make_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT, {kTokens, kHv}));
    auto& s0_arg = graph.GetOrCreateNodeArg("s0", make_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT, {kBatch, kHv, kDv, kDk}));
    auto& cap_arg = graph.GetOrCreateNodeArg("cap", make_type(ONNX_NAMESPACE::TensorProto_DataType_INT32, {kBatch}));
    auto& pend_arg = graph.GetOrCreateNodeArg("pending", make_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT, {kBatch, update_elems}));
    auto& pcnt_arg = graph.GetOrCreateNodeArg("pending_count", make_type(ONNX_NAMESPACE::TensorProto_DataType_INT32, {kBatch}));
    auto& out_arg = graph.GetOrCreateNodeArg("out", make_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT, {kTokens, kHv, kDv}));
    auto& fs_arg = graph.GetOrCreateNodeArg("final_state", make_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT, {kBatch, kHv, kDv, kDk}));
    auto& su_arg = graph.GetOrCreateNodeArg("state_update", make_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT, {kBatch, update_elems}));
    auto& node = graph.AddNode(
        "gdn", "GatedDeltaNet", "overlap test",
        {&q_arg, &k_arg, &v_arg, &empty, &d_arg, &b_arg, &s0_arg, &empty, &empty, &cap_arg, &empty, &pend_arg, &pcnt_arg},
        {&out_arg, &fs_arg, &su_arg}, nullptr, kMSDomain);
    node.AddAttribute("state_update_capacity", kCap);
    node.SetExecutionProviderType(ep->Type());
    ASSERT_STATUS_OK(graph.Resolve());

    std::string serialized;
    ASSERT_TRUE(model->ToProto().SerializeToString(&serialized));
    std::stringstream stream(serialized);
    SessionOptions options;
    InferenceSession session(options, GetEnvironment());
    if (use_cuda) ASSERT_STATUS_OK(session.RegisterExecutionProvider(std::move(ep)));
    ASSERT_STATUS_OK(session.Load(stream));
    ASSERT_STATUS_OK(session.Initialize());

    auto cpu_alloc = TestCPUExecutionProvider()->CreatePreferredAllocators()[0];
    OrtMemoryInfo mem_info = cpu_alloc->Info();
    if (use_cuda) {
      for (const auto& candidate : ep_ptr->CreatePreferredAllocators()) {
        if (candidate->Info().device.Type() == OrtDevice::GPU && candidate->Info().mem_type == OrtMemTypeDefault) {
          mem_info = candidate->Info();
        }
      }
    }
    auto alloc = use_cuda ? session.GetAllocator(mem_info) : cpu_alloc;
    ASSERT_NE(alloc, nullptr);

    const int64_t backing_elems = std::max(state_elems, update_elems) + 4;
    void* backing = alloc->Alloc(static_cast<size_t>(backing_elems) * sizeof(float));
    ASSERT_NE(backing, nullptr);
    auto wrap = [&](void* ptr, MLDataType dt, const TensorShape& shape) {
      OrtValue val;
      Tensor::InitOrtValue(dt, shape, ptr, mem_info, val);
      return val;
    };
    Tensor q_t(DataTypeImpl::GetType<float>(), {kTokens, kHq, kDk}, alloc);
    Tensor k_t(DataTypeImpl::GetType<float>(), {kTokens, kHq, kDk}, alloc);
    Tensor v_t(DataTypeImpl::GetType<float>(), {kTokens, kHv, kDv}, alloc);
    Tensor d_t(DataTypeImpl::GetType<float>(), {kTokens, kHv}, alloc);
    Tensor b_t(DataTypeImpl::GetType<float>(), {kTokens, kHv}, alloc);
    Tensor s0_t(DataTypeImpl::GetType<float>(), {kBatch, kHv, kDv, kDk}, alloc);
    Tensor cap_t(DataTypeImpl::GetType<int32_t>(), {kBatch}, alloc);
    Tensor pcnt_t(DataTypeImpl::GetType<int32_t>(), {kBatch}, alloc);
    Tensor out_t(DataTypeImpl::GetType<float>(), {kTokens, kHv, kDv}, alloc);
    Tensor other_t(DataTypeImpl::GetType<float>(),
                   overlap_final_state ? TensorShape{kBatch, update_elems} : TensorShape{kBatch, kHv, kDv, kDk},
                   alloc);
    auto to_ort = [](Tensor& t) {
      OrtValue v;
      Tensor::InitOrtValue(t.DataType(), t.Shape(), t.MutableDataRaw(), t.Location(), v);
      return v;
    };
    float* backing_f = static_cast<float*>(backing);
    OrtValue pend_v = wrap(backing_f, DataTypeImpl::GetType<float>(), {kBatch, update_elems});
    OrtValue fs_v = overlap_final_state
                        ? wrap(backing_f + 1, DataTypeImpl::GetType<float>(), {kBatch, kHv, kDv, kDk})
                        : to_ort(other_t);
    OrtValue su_v = overlap_final_state
                        ? to_ort(other_t)
                        : wrap(backing_f + 1, DataTypeImpl::GetType<float>(), {kBatch, update_elems});

    std::unique_ptr<IOBinding> io;
    ASSERT_STATUS_OK(session.NewIOBinding(&io));
    ASSERT_STATUS_OK(io->BindInput("q", to_ort(q_t)));
    ASSERT_STATUS_OK(io->BindInput("k", to_ort(k_t)));
    ASSERT_STATUS_OK(io->BindInput("v", to_ort(v_t)));
    ASSERT_STATUS_OK(io->BindInput("d", to_ort(d_t)));
    ASSERT_STATUS_OK(io->BindInput("b", to_ort(b_t)));
    ASSERT_STATUS_OK(io->BindInput("s0", to_ort(s0_t)));
    ASSERT_STATUS_OK(io->BindInput("cap", to_ort(cap_t)));
    ASSERT_STATUS_OK(io->BindInput("pending", pend_v));
    ASSERT_STATUS_OK(io->BindInput("pending_count", to_ort(pcnt_t)));
    ASSERT_STATUS_OK(io->BindOutput("out", to_ort(out_t)));
    ASSERT_STATUS_OK(io->BindOutput("final_state", fs_v));
    ASSERT_STATUS_OK(io->BindOutput("state_update", su_v));

    RunOptions run_options;
    const Status st = session.Run(run_options, *io);
    alloc->Free(backing);
    ASSERT_FALSE(st.IsOK()) << "Expected overlap error for use_cuda=" << use_cuda
                            << " overlap_final_state=" << overlap_final_state;
    EXPECT_NE(st.ErrorMessage().find(overlap_final_state
                                         ? "pending_state_update must not share memory with final_state"
                                         : "pending_state_update must not share memory with state_update"),
              std::string::npos)
        << st.ErrorMessage();
  };

  for (bool use_cuda : {false, true}) {
    for (bool overlap_final_state : {false, true}) {
      run_case(use_cuda, overlap_final_state);
    }
  }
}

template <typename T>
void RunKdaLargeStateWithDecayCase(int total_tokens, float initial_state = 1e8f, int query_start = 7) {
  Geometry g{total_tokens, 1, 1, 1, kDim, kDim};
  const size_t qkv_size = static_cast<size_t>(g.total_tokens) * g.dk;
  std::vector<float> q(qkv_size, 0.0f), k(qkv_size, 0.0f), v(qkv_size, 0.0f);
  std::vector<float> decay(qkv_size, -2.5f), beta(static_cast<size_t>(g.total_tokens), 0.0f);
  std::vector<float> state0(static_cast<size_t>(g.dv) * g.dk, 0.0f);
  state0[0] = initial_state;
  for (int t = 0; t < g.total_tokens; ++t) {
    if (t >= query_start) q[static_cast<size_t>(t) * g.dk] = 1.0f;
    k[static_cast<size_t>(t) * g.dk] = 1.0f;
  }
  std::vector<float> ref_out(qkv_size, 0.0f), ref_state(state0.size(), 0.0f);
  double state = state0[0];
  for (int t = 0; t < g.total_tokens; ++t) {
    state *= std::exp(-2.5);
    if (t >= query_start) ref_out[static_cast<size_t>(t) * g.dv] = static_cast<float>(state);
  }
  ref_state[0] = static_cast<float>(state);
  ASSERT_NEAR(ref_out[static_cast<size_t>(query_start) * g.dv],
              initial_state * std::exp(-2.5 * (query_start + 1)), 1e-6);

  OpTester test("GatedDeltaNet", 1, onnxruntime::kMSDomain);
  test.AddAttribute("update_rule", std::string("gated_delta"));
  test.AddAttribute("gate_activation", std::string("none"));
  test.AddAttribute("beta_activation", std::string("none"));
  test.AddAttribute("qk_l2_norm", static_cast<int64_t>(0));
  test.AddAttribute("scale", 1.0f);
  test.AddInput<T>("query", {g.total_tokens, 1, g.dk}, ToTensorType<T>(q));
  test.AddInput<T>("key", {g.total_tokens, 1, g.dk}, ToTensorType<T>(k));
  test.AddInput<T>("value", {g.total_tokens, 1, g.dv}, ToTensorType<T>(v));
  test.AddOptionalInputEdge<int32_t>();
  if (total_tokens == 32) {
    test.AddInput<float>("decay", {g.total_tokens, 1, g.dk}, decay);
    test.AddInput<float>("beta", {g.total_tokens, 1}, beta);
  } else {
    test.AddInput<T>("decay", {g.total_tokens, 1, g.dk}, ToTensorType<T>(decay));
    test.AddInput<T>("beta", {g.total_tokens, 1}, ToTensorType<T>(beta));
  }
  test.AddInput<float>("initial_state", {1, 1, g.dv, g.dk}, state0);
  // No absolute floor: it would hide zeros in the small multi-chunk outputs and final state.
  test.AddOutput<T>("output", {g.total_tokens, 1, g.dv}, ToTensorType<T>(ref_out), false, 0.0f, 1e-2f);
  test.AddOutput<float>("final_state", {1, 1, g.dv, g.dk}, ref_state, false, 0.0f, 2e-3f);
  SessionOptions session_options;
  ASSERT_STATUS_OK(session_options.config_options.AddConfigEntry(
      kOrtSessionOptionsCudaGatedDeltaNetFp16StateGuard, "1"));
  ASSERT_STATUS_OK(session_options.config_options.AddConfigEntry(
      kOrtSessionOptionsCudaGatedDeltaNetBf16Precision, "fp32"));
  std::vector<std::unique_ptr<IExecutionProvider>> eps;
  eps.push_back(DefaultCudaExecutionProvider());
  test.Run(session_options, OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &eps);
}

TEST(GatedDeltaNetTest, KdaSplitLargeFp32StateWithNonzeroDecay) {
  if (NeedSkipGatedDeltaNetTest()) return;
  ScopedEnvironmentVariables scoped_env_vars{EnvVarMap{{"ORT_GDN_PLAN", "chunked_split"}}};
  for (int total_tokens : {32, 33}) {
    SCOPED_TRACE(total_tokens);
    RunKdaLargeStateWithDecayCase<MLFloat16>(total_tokens);
    RunKdaLargeStateWithDecayCase<BFloat16>(total_tokens);
  }
}

TEST(GatedDeltaNetTest, KdaSplitFp16StateGuardPreservesUnderflowedQueryFactors) {
  if (NeedSkipGatedDeltaNetTest()) return;
  ScopedEnvironmentVariables scoped_env_vars{EnvVarMap{{"ORT_GDN_PLAN", "chunked_split"}}};
  for (int total_tokens : {32, 33}) {
    // All seeds fit in FP16. For 60000, token 6 is ~0.001506599 despite Qg rounding to zero;
    // the 0.5 seed instead bounds the lost contribution below half an FP16 subnormal quantum.
    for (float initial_state : {60000.0f, 600.0f, 0.5f}) {
      SCOPED_TRACE(MakeString("total_tokens=", total_tokens, ", initial_state=", initial_state));
      RunKdaLargeStateWithDecayCase<MLFloat16>(total_tokens, initial_state, 6);
      RunKdaLargeStateWithDecayCase<BFloat16>(total_tokens, initial_state, 6);
    }
  }
}

TEST(GatedDeltaNetTest, MoEGroupRouterCpuAndCuda) {
  constexpr int64_t kRows = 7;
  constexpr int64_t kExperts = 128;
  constexpr int64_t kNGroup = 8;
  constexpr int64_t kTopkGroup = 4;
  constexpr int64_t kTopK = 8;
  constexpr float kSentinel = -10000.0f;

  std::mt19937 rng(42);
  std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
  std::vector<float> logits(kRows * kExperts);
  std::vector<float> bias(kExperts);
  for (auto& x : logits) x = dist(rng);
  for (auto& x : bias) x = 0.25f * dist(rng);
  logits = RoundToTensorType<BFloat16>(logits);

  std::vector<float> expected(kRows * kExperts, kSentinel);
  const int64_t epg = kExperts / kNGroup;
  for (int64_t r = 0; r < kRows; ++r) {
    std::vector<float> s(kExperts), b(kExperts);
    for (int64_t e = 0; e < kExperts; ++e) {
      s[e] = 1.0f / (1.0f + std::exp(-logits[r * kExperts + e]));
      b[e] = s[e] + bias[e];
    }
    std::vector<std::pair<float, int64_t>> gs(kNGroup);
    for (int64_t g = 0; g < kNGroup; ++g) {
      std::vector<float> vals(b.begin() + g * epg, b.begin() + (g + 1) * epg);
      std::partial_sort(vals.begin(), vals.begin() + 2, vals.end(), std::greater<float>());
      gs[g] = {vals[0] + vals[1], g};
    }
    std::partial_sort(gs.begin(), gs.begin() + kTopkGroup, gs.end(),
                      [](const auto& x, const auto& y) {
                        return x.first != y.first ? x.first > y.first : x.second < y.second;
                      });
    std::vector<std::pair<float, int64_t>> cands;
    for (int64_t gi = 0; gi < kTopkGroup; ++gi) {
      const int64_t g = gs[gi].second;
      for (int64_t i = 0; i < epg; ++i) {
        cands.emplace_back(b[g * epg + i], g * epg + i);
      }
    }
    std::partial_sort(cands.begin(), cands.begin() + kTopK, cands.end(),
                      [](const auto& x, const auto& y) {
                        return x.first != y.first ? x.first > y.first : x.second < y.second;
                      });
    for (int64_t k = 0; k < kTopK; ++k) {
      const int64_t e = cands[k].second;
      expected[r * kExperts + e] = std::log(std::max(s[e], 1e-20f));
    }
  }

  for (bool use_cpu : {true, false}) {
    if (!use_cpu && NeedSkipGatedDeltaNetTest()) continue;
    OpTester test("MoEGroupRouter", 1, onnxruntime::kMSDomain);
    test.AddAttribute("top_k", kTopK);
    test.AddAttribute("n_group", kNGroup);
    test.AddAttribute("topk_group", kTopkGroup);
    test.AddAttribute("group_topk", static_cast<int64_t>(2));
    test.AddAttribute("router_sentinel", kSentinel);
    test.AddInput<BFloat16>("logits", {kRows, kExperts}, ToTensorType<BFloat16>(logits));
    test.AddInput<float>("expert_bias", {kExperts}, bias);
    test.AddOutput<BFloat16>("router_probs", {kRows, kExperts}, ToTensorType<BFloat16>(expected),
                             false, 2e-2f, 2e-2f);
    std::vector<std::unique_ptr<IExecutionProvider>> eps;
    eps.push_back(use_cpu ? DefaultCpuExecutionProvider() : DefaultCudaExecutionProvider());
    test.Run(OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &eps);
  }
}

}  // namespace test
}  // namespace onnxruntime
