// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <sstream>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#if defined(USE_CUDA) || defined(USE_WEBGPU)
#include "test/common/tensor_op_test_utils.h"
#include "test/providers/provider_test_utils.h"
#include "test/util/include/scoped_env_vars.h"
#include "test/util/include/default_providers.h"
#include "core/graph/model.h"
#include "core/session/IOBinding.h"
#include "core/session/inference_session.h"
#include "test/unittest_util/framework_test_utils.h"
#include "test/util/include/test_environment.h"
#endif

#ifdef USE_CUDA
#include "core/framework/to_tensor_proto_element_type.h"
#include "core/providers/cuda/cuda_provider_options.h"
#include "core/session/onnxruntime_session_options_config_keys.h"
#include "test/common/cuda_op_test_utils.h"
// Uses std::system, which is unavailable on iOS, so only CUDA builds (Windows/Linux) include it.
#include "test/contrib_ops/fresh_process_test_util.h"
#endif

#ifdef USE_WEBGPU
#include "core/providers/webgpu/webgpu_provider_options.h"
#endif

namespace onnxruntime {
namespace test {

#if defined(USE_CUDA) || defined(USE_WEBGPU)
namespace {

struct DynamicSparseAttentionCase {
  int64_t batch_size = 1;
  int64_t sequence_length = 1;
  int64_t num_heads = 1;
  int64_t kv_num_heads = 1;
  int64_t head_size = 8;
  int64_t cache_sequence_length = 1;
  int64_t auxiliary_sequence_length = 0;
  int64_t max_selected = 1;
  int64_t rotary_cache_length = 0;
  int64_t rotary_half_dim = 0;

  std::string attention_mode = "selected_only";
  std::string selected_kv_source = "main";
  float scale = 1.0f;
  float qk_norm_epsilon = 1e-6f;
  int64_t local_window_size = -1;
  int64_t auxiliary_kv_shared = 0;
  int64_t do_rotary = 0;
  int64_t rotary_interleaved = 0;
  int64_t rotary_offset = 0;
  int64_t smooth_softmax = 0;
  bool packed_qkv = false;
  bool has_past = true;
  bool has_scale = true;

  std::vector<float> query;
  std::vector<float> key;
  std::vector<float> value;
  std::vector<float> past_key;
  std::vector<float> past_value;
  std::vector<float> auxiliary_key;
  std::vector<float> auxiliary_value;
  std::vector<int32_t> selected_indices;
  std::vector<int64_t> selected_indices_shape;
  std::vector<int32_t> selected_counts;
  std::vector<int64_t> selected_counts_shape;
  std::vector<int32_t> seqlens_k;
  int32_t total_sequence_length = 1;
  std::vector<float> cos_cache;
  std::vector<float> sin_cache;
  std::vector<int64_t> position_ids;
  std::vector<float> q_norm_weight;
  std::vector<float> k_norm_weight;
  std::vector<float> head_sink;
  std::vector<float> key_scale;
  std::vector<float> value_scale;
  std::vector<float> output_gate;
  bool rotary_fp32 = false;
  bool norm_fp32 = false;
  std::optional<int32_t> committed_length;
  std::optional<int32_t> expected_validation_status;
  std::string k_cache_format;

  std::vector<float> expected_output;
  std::vector<float> expected_present_key;
  std::vector<float> expected_present_value;

  // |actual - expected| <= absolute + relative * |expected| for the output; a negative relative tolerance keeps the
  // default of the output type.
  float output_abs_tolerance = 0.005f;
  float output_rel_tolerance = -1.0f;
};

template <typename T>
std::vector<T> ToTensorData(const std::vector<float>& values) {
  if constexpr (std::is_same_v<T, float>) {
    return values;
  } else {
    std::vector<T> converted;
    converted.reserve(values.size());
    for (float value : values) {
      converted.emplace_back(static_cast<T>(value));
    }
    return converted;
  }
}

template <typename T = MLFloat16, typename CacheT = T, typename QueryT = T, typename ValueT = T>
void RunDynamicSparseAttentionCase(
    const DynamicSparseAttentionCase& c,
    std::unique_ptr<IExecutionProvider> execution_provider,
    OpTester::ExpectResult expected_result = OpTester::ExpectResult::kExpectSuccess,
    const std::string& expected_error = "",
    const std::vector<std::pair<const char*, const char*>>& session_configs = {}) {
  ASSERT_NE(execution_provider, nullptr);

  const int64_t hidden_size = c.num_heads * c.head_size;
  const int64_t kv_hidden_size = c.kv_num_heads * c.head_size;
  const int64_t query_count = c.batch_size * c.sequence_length;
  const int64_t query_input_size =
      c.packed_qkv ? hidden_size + 2 * kv_hidden_size : hidden_size;

  ASSERT_EQ(c.query.size(), static_cast<size_t>(query_count * query_input_size));
  if (!c.packed_qkv) {
    ASSERT_EQ(c.key.size(), static_cast<size_t>(query_count * kv_hidden_size));
    ASSERT_EQ(c.value.size(), static_cast<size_t>(query_count * kv_hidden_size));
  }
  const size_t cache_elements =
      static_cast<size_t>(c.batch_size * c.kv_num_heads * c.cache_sequence_length * c.head_size);
  if (c.has_past) {
    ASSERT_EQ(c.past_key.size(), cache_elements);
    ASSERT_EQ(c.past_value.size(), cache_elements);
  }

  OpTester tester("DynamicSparseAttention", 1, onnxruntime::kMSDomain);
  tester.AddAttribute<int64_t>("num_heads", c.num_heads);
  tester.AddAttribute<int64_t>("kv_num_heads", c.kv_num_heads);
  if (c.has_scale) {
    tester.AddAttribute<float>("scale", c.scale);
  }
  tester.AddAttribute<int64_t>("is_causal", 1);
  tester.AddAttribute<int64_t>("local_window_size", c.local_window_size);
  tester.AddAttribute<std::string>("attention_mode", c.attention_mode);
  tester.AddAttribute<std::string>("selected_kv_source", c.selected_kv_source);
  tester.AddAttribute<int64_t>("do_rotary", c.do_rotary);
  tester.AddAttribute<int64_t>("rotary_interleaved", c.rotary_interleaved);
  tester.AddAttribute<int64_t>("rotary_offset", c.rotary_offset);
  tester.AddAttribute<float>("qk_norm_epsilon", c.qk_norm_epsilon);
  tester.AddAttribute<int64_t>("smooth_softmax", c.smooth_softmax);
  tester.AddAttribute<int64_t>("auxiliary_kv_shared", c.auxiliary_kv_shared);
  if (!c.k_cache_format.empty()) {
    tester.AddAttribute<std::string>("k_cache_format", c.k_cache_format);
  }
  if constexpr (std::is_same_v<T, BFloat16> && !std::is_same_v<ValueT, BFloat16>) {
    tester.AddAttribute<int64_t>("output_bf16", 1);
  }

  tester.AddInput<QueryT>("query", {c.batch_size, c.sequence_length, query_input_size},
                          ToTensorData<QueryT>(c.query));
  if (c.packed_qkv) {
    tester.AddOptionalInputEdge<QueryT>();
    tester.AddOptionalInputEdge<ValueT>();
  } else {
    tester.AddInput<QueryT>("key", {c.batch_size, c.sequence_length, kv_hidden_size},
                            ToTensorData<QueryT>(c.key));
    tester.AddInput<ValueT>("value", {c.batch_size, c.sequence_length, kv_hidden_size},
                            ToTensorData<ValueT>(c.value));
  }
  if (c.has_past) {
    tester.AddInput<CacheT>("past_key",
                            {c.batch_size, c.kv_num_heads, c.cache_sequence_length, c.head_size},
                            ToTensorData<CacheT>(c.past_key));
    tester.AddInput<CacheT>("past_value",
                            {c.batch_size, c.kv_num_heads, c.cache_sequence_length, c.head_size},
                            ToTensorData<CacheT>(c.past_value));
  } else {
    tester.AddOptionalInputEdge<T>();
    tester.AddOptionalInputEdge<T>();
  }

  if (c.auxiliary_sequence_length > 0) {
    tester.AddInput<T>("auxiliary_key",
                       {c.batch_size, c.kv_num_heads, c.auxiliary_sequence_length, c.head_size},
                       ToTensorData<T>(c.auxiliary_key));
  } else {
    tester.AddOptionalInputEdge<T>();
  }

  if (!c.auxiliary_value.empty()) {
    tester.AddInput<T>("auxiliary_value",
                       {c.batch_size, c.kv_num_heads, c.auxiliary_sequence_length, c.head_size},
                       ToTensorData<T>(c.auxiliary_value));
  } else {
    tester.AddOptionalInputEdge<T>();
  }

  const std::vector<int64_t> selected_indices_shape =
      c.selected_indices_shape.empty()
          ? std::vector<int64_t>{query_count, c.max_selected}
          : c.selected_indices_shape;
  const std::vector<int64_t> selected_counts_shape =
      c.selected_counts_shape.empty()
          ? std::vector<int64_t>{query_count}
          : c.selected_counts_shape;
  tester.AddInput<int32_t>("selected_indices", selected_indices_shape, c.selected_indices);
  tester.AddInput<int32_t>("selected_counts", selected_counts_shape, c.selected_counts);
  tester.AddInput<int32_t>("seqlens_k", {c.batch_size}, c.seqlens_k);
  tester.AddInput<int32_t>("total_sequence_length", {}, {c.total_sequence_length});

  if (c.cos_cache.empty()) {
    tester.AddOptionalInputEdge<T>();
    tester.AddOptionalInputEdge<T>();
  } else if (c.rotary_fp32) {
    tester.AddInput<float>("cos_cache", {c.rotary_cache_length, c.rotary_half_dim}, c.cos_cache);
    tester.AddInput<float>("sin_cache", {c.rotary_cache_length, c.rotary_half_dim}, c.sin_cache);
  } else {
    tester.AddInput<T>("cos_cache", {c.rotary_cache_length, c.rotary_half_dim},
                       ToTensorData<T>(c.cos_cache));
    tester.AddInput<T>("sin_cache", {c.rotary_cache_length, c.rotary_half_dim},
                       ToTensorData<T>(c.sin_cache));
  }
  if (c.position_ids.empty()) {
    tester.AddOptionalInputEdge<int64_t>();
  } else {
    tester.AddInput<int64_t>("position_ids", {c.batch_size, c.sequence_length}, c.position_ids);
  }
  if (c.q_norm_weight.empty()) {
    tester.AddOptionalInputEdge<T>();
    tester.AddOptionalInputEdge<T>();
  } else if (c.norm_fp32) {
    tester.AddInput<float>("q_norm_weight", {c.head_size}, c.q_norm_weight);
    tester.AddInput<float>("k_norm_weight", {c.head_size}, c.k_norm_weight);
  } else {
    tester.AddInput<T>("q_norm_weight", {c.head_size}, ToTensorData<T>(c.q_norm_weight));
    tester.AddInput<T>("k_norm_weight", {c.head_size}, ToTensorData<T>(c.k_norm_weight));
  }
  if (c.head_sink.empty()) {
    tester.AddOptionalInputEdge<T>();
  } else {
    tester.AddInput<T>("head_sink", {c.num_heads}, ToTensorData<T>(c.head_sink));
  }
  if (c.committed_length.has_value()) {
    tester.AddInput<int32_t>("committed_length", {1}, {*c.committed_length});
  } else {
    tester.AddOptionalInputEdge<int32_t>();
  }
  if (!c.key_scale.empty() || !c.value_scale.empty() || !c.output_gate.empty()) {
    if (c.key_scale.empty())
      tester.AddOptionalInputEdge<float>();
    else
      tester.AddInput<float>("key_scale", {int64_t(c.key_scale.size())}, c.key_scale);
    if (c.value_scale.empty())
      tester.AddOptionalInputEdge<float>();
    else
      tester.AddInput<float>("value_scale", {int64_t(c.value_scale.size())}, c.value_scale);
  }
  if (!c.output_gate.empty()) {
    tester.AddInput<T>("output_gate", {c.batch_size, c.sequence_length, hidden_size},
                       ToTensorData<T>(c.output_gate));
  }

  tester.AddOutput<T>("output", {c.batch_size, c.sequence_length, hidden_size},
                      ToTensorData<T>(c.expected_output));
  tester.AddOutput<CacheT>("present_key",
                           {c.batch_size, c.kv_num_heads, c.cache_sequence_length, c.head_size},
                           ToTensorData<CacheT>(c.expected_present_key));
  tester.AddOutput<CacheT>("present_value",
                           {c.batch_size, c.kv_num_heads, c.cache_sequence_length, c.head_size},
                           ToTensorData<CacheT>(c.expected_present_value));
  if (c.expected_validation_status.has_value()) {
    tester.AddOutput<int32_t>("validation_status", {1}, {*c.expected_validation_status});
  }
  tester.SetOutputTolerance(c.output_abs_tolerance, c.output_rel_tolerance);

  std::vector<std::unique_ptr<IExecutionProvider>> execution_providers;
  execution_providers.push_back(std::move(execution_provider));
  // The options of the default OpTester::Run overload plus the requested session configuration entries.
  SessionOptions session_options;
  session_options.use_per_session_threads = false;
  session_options.session_log_verbosity_level = 1;
  session_options.graph_optimization_level = TransformerLevel::Default;
  for (const auto& [key, value] : session_configs) {
    ASSERT_STATUS_OK(session_options.config_options.AddConfigEntry(key, value));
  }
  tester.Run(session_options, expected_result, expected_error, {}, nullptr, &execution_providers);
}

DynamicSparseAttentionCase MakeSingleTokenSelectedOnlyCase() {
  DynamicSparseAttentionCase c;
  c.query.assign(8, 1.0f);
  c.key.assign(8, 3.0f);
  c.value.assign(8, 9.0f);
  c.past_key.assign(8, 0.0f);
  c.past_value.assign(8, 0.0f);
  c.selected_indices = {-1, -1};
  c.selected_counts = {0};
  c.max_selected = 2;
  c.seqlens_k = {0};
  c.expected_output.assign(8, 0.0f);
  c.expected_present_key = c.key;
  c.expected_present_value = c.value;
  return c;
}

DynamicSparseAttentionCase MakeSingleTokenSelectedValueCase(float value = 9.0f) {
  auto c = MakeSingleTokenSelectedOnlyCase();
  c.query.assign(8, 0.0f);
  c.key.assign(8, 0.0f);
  c.value.assign(8, value);
  c.selected_indices = {0, -1};
  c.selected_counts = {1};
  c.expected_output.assign(8, value);
  c.expected_present_key = c.key;
  c.expected_present_value = c.value;
  return c;
}

#ifdef USE_CUDA
DynamicSparseAttentionCase MakeInt8CacheCase() {
  DynamicSparseAttentionCase c;
  c.sequence_length = 2;
  c.num_heads = 4;
  c.kv_num_heads = 2;
  c.cache_sequence_length = 4;
  c.max_selected = 3;
  c.query.assign(64, 0.0f);
  c.key.resize(32);
  c.value.resize(32);
  c.key_scale.resize(16);
  c.value_scale.resize(16);
  c.past_key.resize(64);
  c.past_value.resize(64);
  for (size_t i = 0; i < 64; ++i) {
    c.past_key[i] = float(int(i % 13) - 6);
    c.past_value[i] = float(int(i % 17) - 8);
  }
  for (size_t i = 0; i < 16; ++i) {
    c.key_scale[i] = i < 8 ? 0.5f : 0.25f;
    c.value_scale[i] = i < 8 ? 0.25f : 0.5f;
  }
  for (size_t i = 0; i < 32; ++i) {
    c.key[i] = i % 3 == 0 ? -300.0f : 0.25f * float(i);
    c.value[i] = i % 3 == 0 ? 300.0f : 0.125f * float(i);
  }
  c.key[0] = -1e20f;
  c.value[0] = 1e20f;
  c.selected_indices = {0, 2, -1, 1, 2, 3};
  c.selected_counts = {2, 3};
  c.seqlens_k = {3};
  c.total_sequence_length = 4;
  c.expected_present_key = c.past_key;
  c.expected_present_value = c.past_value;
  for (int s = 0; s < 2; ++s) {
    for (int h = 0; h < 2; ++h) {
      for (int d = 0; d < 8; ++d) {
        const int channel = h * 8 + d;
        const int src = s * 16 + channel;
        const int dst = (h * 4 + 2 + s) * 8 + d;
        c.expected_present_key[dst] = std::clamp(std::nearbyint(c.key[src] / c.key_scale[channel]), -128.0f, 127.0f);
        c.expected_present_value[dst] = std::clamp(std::nearbyint(c.value[src] / c.value_scale[channel]), -128.0f, 127.0f);
      }
    }
  }
  c.expected_output.assign(64, 0.0f);
  for (int s = 0; s < 2; ++s) {
    for (int h = 0; h < 4; ++h) {
      const int kv = h / 2;
      for (int d = 0; d < 8; ++d) {
        float sum = 0.0f;
        for (int i = 0; i < c.selected_counts[s]; ++i) {
          const int pos = c.selected_indices[s * 3 + i];
          sum += c.expected_present_value[(kv * 4 + pos) * 8 + d] * c.value_scale[kv * 8 + d];
        }
        c.expected_output[(s * 4 + h) * 8 + d] = sum / c.selected_counts[s];
      }
    }
  }
  return c;
}

TEST(DynamicSparseAttentionTest, Int8CachePerChannelGqaAppendAndAttention_CUDA) {
  auto cuda_ep = DefaultCudaExecutionProvider();
  if (!cuda_ep) GTEST_SKIP();
  RunDynamicSparseAttentionCase<float, int8_t>(MakeInt8CacheCase(), std::move(cuda_ep));
}

TEST(DynamicSparseAttentionTest, Int8CacheBFloat16_CUDA) {
  auto cuda_ep = DefaultCudaExecutionProvider();
  if (!cuda_ep) GTEST_SKIP();
  RunDynamicSparseAttentionCase<BFloat16, int8_t>(MakeInt8CacheCase(), std::move(cuda_ep));
}

TEST(DynamicSparseAttentionTest, Int8CacheSplitAttention_CUDA) {
  auto cuda_ep = DefaultCudaExecutionProvider();
  if (!cuda_ep) GTEST_SKIP();
  auto c = MakeInt8CacheCase();
  c.cache_sequence_length = 1024;
  c.total_sequence_length = 1024;
  c.seqlens_k = {1023};
  c.max_selected = 512;
  c.selected_counts = {512, 512};
  c.selected_indices.resize(1024);
  std::iota(c.selected_indices.begin(), c.selected_indices.end(), 0);
  c.past_key.assign(2 * 1024 * 8, 0.0f);
  c.past_value.assign(2 * 1024 * 8, 3.0f);
  auto key = c.past_key;
  auto value = c.past_value;
  for (int h = 0; h < 2; ++h) {
    for (int s = 0; s < 2; ++s) {
      for (int d = 0; d < 8; ++d) {
        key[(h * 1024 + 1022 + s) * 8 + d] = c.expected_present_key[(h * 4 + 2 + s) * 8 + d];
        value[(h * 1024 + 1022 + s) * 8 + d] = c.expected_present_value[(h * 4 + 2 + s) * 8 + d];
      }
    }
  }
  c.expected_present_key = key;
  c.expected_present_value = value;
  for (int s = 0; s < 2; ++s) {
    for (int h = 0; h < 4; ++h) {
      for (int d = 0; d < 8; ++d) {
        float sum = 0.0f;
        for (int i = 0; i < 512; ++i) {
          sum += value[((h / 2) * 1024 + s * 512 + i) * 8 + d] * c.value_scale[(h / 2) * 8 + d];
        }
        c.expected_output[(s * 4 + h) * 8 + d] = sum / 512.0f;
      }
    }
  }
  RunDynamicSparseAttentionCase<BFloat16, int8_t>(c, std::move(cuda_ep));
}

TEST(DynamicSparseAttentionTest, Int8CacheRejectsMissingOrMalformedScales_CUDA) {
  for (int variant = 0; variant < 3; ++variant) {
    auto cuda_ep = DefaultCudaExecutionProvider();
    if (!cuda_ep) GTEST_SKIP();
    auto c = MakeInt8CacheCase();
    if (variant == 0) {
      c.key_scale.clear();
      c.value_scale.clear();
    } else if (variant == 1) {
      c.value_scale.clear();
    } else {
      c.key_scale.resize(8);
    }
    const char* error = variant == 0   ? "INT8 caches require per-channel"
                        : variant == 1 ? "must be provided together"
                                       : "INT8 cache scales must have shape";
    RunDynamicSparseAttentionCase<float, int8_t>(c, std::move(cuda_ep),
                                                 OpTester::ExpectResult::kExpectFailure, error);
  }
}

DynamicSparseAttentionCase MakeGroupedCacheCase(int sequence_length, bool auxiliary,
                                                bool floating_cache = false, int batch_size = 2,
                                                int num_heads = 20, int kv_num_heads = 2,
                                                bool varied_channels = false, int selected_count = 509,
                                                int cache_sequence_length = 520) {
  DynamicSparseAttentionCase c;
  c.batch_size = batch_size;
  c.sequence_length = sequence_length;
  c.num_heads = num_heads;
  c.kv_num_heads = kv_num_heads;
  c.head_size = 256;
  c.cache_sequence_length = cache_sequence_length;
  c.max_selected = 512;
  c.attention_mode = auxiliary ? "local_plus_selected" : "selected_only";
  c.local_window_size = auxiliary ? 16 : -1;
  c.smooth_softmax = 1;
  c.scale = 0.0625f;
  c.head_sink.assign(c.num_heads, 0.25f);
  c.seqlens_k.resize(batch_size);
  for (int b = 0; b < batch_size; ++b) c.seqlens_k[b] = cache_sequence_length - 1 - b % 2;
  c.total_sequence_length = cache_sequence_length;
  const int channels = static_cast<int>(c.kv_num_heads * c.head_size);
  const int rows = static_cast<int>(c.batch_size * c.sequence_length);
  c.query.resize(rows * c.num_heads * c.head_size);
  c.key.resize(rows * channels);
  c.value.resize(rows * channels);
  c.key_scale.resize(channels);
  c.value_scale.resize(channels);
  for (int d = 0; d < channels; ++d) {
    c.key_scale[d] = floating_cache ? 1.0f : (varied_channels ? (d % 8 + 1) * 0.03125f : (d % 2 ? 0.125f : 0.0625f));
    c.value_scale[d] = floating_cache ? 1.0f : (varied_channels ? (8 - d % 8) * 0.0625f : (d % 2 ? 0.25f : 0.125f));
  }
  for (size_t i = 0; i < c.query.size(); ++i) {
    c.query[i] = float(int(i % 7) - 3) * (varied_channels ? 0.00390625f : 0.125f);
  }
  for (size_t i = 0; i < c.key.size(); ++i) {
    c.key[i] = float(int(i % 11) - 5) * c.key_scale[i % channels];
    c.value[i] = float(int(i % 13) - 6) * c.value_scale[i % channels];
  }
  c.past_key.resize(c.batch_size * c.cache_sequence_length * channels);
  c.past_value.resize(c.past_key.size());
  constexpr int8_t kSignedBytes[] = {-128, -127, -65, -1, 0, 1, 64, 127};
  for (size_t i = 0; i < c.past_key.size(); ++i) {
    c.past_key[i] = varied_channels ? float(kSignedBytes[i % 8]) : float(int(i % 17) - 8);
    c.past_value[i] = varied_channels ? float(kSignedBytes[7 - i % 8]) : float(int(i % 19) - 9);
  }
  c.expected_present_key = c.past_key;
  c.expected_present_value = c.past_value;
  for (int row = 0; row < rows; ++row) {
    const int b = row / sequence_length;
    const int pos = c.seqlens_k[b] + 1 - sequence_length + row % sequence_length;
    for (int d = 0; d < channels; ++d) {
      const int64_t dst =
          ((b * c.kv_num_heads + d / c.head_size) * c.cache_sequence_length + pos) * c.head_size +
          d % c.head_size;
      c.expected_present_key[dst] = c.key[row * channels + d] / c.key_scale[d];
      c.expected_present_value[dst] = c.value[row * channels + d] / c.value_scale[d];
    }
  }
  if (auxiliary) {
    c.selected_kv_source = "auxiliary";
    c.auxiliary_sequence_length = 512;
    c.auxiliary_key.resize(c.batch_size * c.auxiliary_sequence_length * channels);
    c.auxiliary_value.resize(c.auxiliary_key.size());
    for (size_t i = 0; i < c.auxiliary_key.size(); ++i) {
      c.auxiliary_key[i] = float(int(i % 17) - 8) * 0.125f;
      c.auxiliary_value[i] = float(int(i % 19) - 9) * 0.25f;
    }
  }
  c.selected_counts.resize(rows);
  c.selected_indices.assign(rows * c.max_selected, -1);
  c.expected_output.assign(c.query.size(), 0.0f);
  for (int row = 0; row < rows; ++row) {
    const int b = row / sequence_length;
    const int pos = c.seqlens_k[b] + 1 - sequence_length + row % sequence_length;
    c.selected_counts[row] = row == 0 ? 0 : selected_count;
    std::iota(c.selected_indices.begin() + row * c.max_selected,
              c.selected_indices.begin() + row * c.max_selected + c.selected_counts[row], 0);
    for (int h = 0; h < c.num_heads; ++h) {
      const int64_t kv = h / (c.num_heads / c.kv_num_heads);
      const int64_t out = (row * c.num_heads + h) * c.head_size;
      std::vector<float> numerator(c.head_size, 0.0f);
      double denominator = std::exp(double(c.head_sink[h]));
      const int local_count = auxiliary ? static_cast<int>(c.local_window_size) : 0;
      const int local_start = pos - local_count + 1;
      for (int i = 0; i < local_count + c.selected_counts[row]; ++i) {
        const bool selected = i >= local_count;
        const int index = selected ? i - local_count : local_start + i;
        if (selected && !auxiliary && index >= local_start) continue;
        const bool from_auxiliary = selected && auxiliary;
        const int64_t length = from_auxiliary ? c.auxiliary_sequence_length : c.cache_sequence_length;
        const int64_t offset = ((b * c.kv_num_heads + kv) * length + index) * c.head_size;
        double dot = 0.0;
        for (int d = 0; d < c.head_size; ++d) {
          const float key = from_auxiliary ? c.auxiliary_key[offset + d]
                                           : c.expected_present_key[offset + d] * c.key_scale[kv * c.head_size + d];
          dot += c.query[out + d] * key;
        }
        const double weight = std::exp(dot * c.scale);
        denominator += weight;
        for (int d = 0; d < c.head_size; ++d) {
          const float value = from_auxiliary ? c.auxiliary_value[offset + d]
                                             : c.expected_present_value[offset + d] * c.value_scale[kv * c.head_size + d];
          numerator[d] += static_cast<float>(weight * value);
        }
      }
      for (int d = 0; d < c.head_size; ++d) {
        c.expected_output[out + d] = static_cast<float>(numerator[d] / denominator);
      }
    }
  }
  if (floating_cache) {
    c.key_scale.clear();
    c.value_scale.clear();
  }
  return c;
}

TEST(DynamicSparseAttentionTest, FloatingCacheGroupedReferenceParity_CUDA) {
  for (int sequence_length : {1, 3, 9}) {
    for (bool auxiliary : {false, true}) {
      for (bool bf16 : {false, true}) {
        auto cuda_ep = DefaultCudaExecutionProvider();
        if (!cuda_ep) GTEST_SKIP() << "CUDA EP not available.";
        SCOPED_TRACE("sequence_length=" + std::to_string(sequence_length) +
                     ", auxiliary=" + std::to_string(auxiliary) + ", bf16=" + std::to_string(bf16));
        auto c = MakeGroupedCacheCase(sequence_length, auxiliary, true);
        // Ten heads per KV head exercise partial groups of both six (prefill) and eight (decode).
        if (bf16) {
          RunDynamicSparseAttentionCase<BFloat16>(c, std::move(cuda_ep));
          RunDynamicSparseAttentionCase<BFloat16, MLFloat16>(c, DefaultCudaExecutionProvider());
          RunDynamicSparseAttentionCase<BFloat16, MLFloat16, MLFloat16>(c, DefaultCudaExecutionProvider());
        } else {
          RunDynamicSparseAttentionCase<MLFloat16>(c, std::move(cuda_ep));
        }
      }
    }
  }
}

TEST(DynamicSparseAttentionTest, GroupedDecodeRatio12ReferenceParity_CUDA) {
  for (int sequence_length : {1, 3}) {
    for (bool auxiliary : {false, true}) {
      SCOPED_TRACE("sequence_length=" + std::to_string(sequence_length) +
                   ", auxiliary=" + std::to_string(auxiliary));
      const auto floating_case = MakeGroupedCacheCase(sequence_length, auxiliary, true, 2, 24, 2);
      auto cuda_ep = DefaultCudaExecutionProvider();
      if (!cuda_ep) GTEST_SKIP() << "CUDA EP not available.";
      RunDynamicSparseAttentionCase<MLFloat16>(floating_case, std::move(cuda_ep));
      cuda_ep = DefaultCudaExecutionProvider();
      RunDynamicSparseAttentionCase<BFloat16>(floating_case, std::move(cuda_ep));
      RunDynamicSparseAttentionCase<BFloat16, MLFloat16>(floating_case, DefaultCudaExecutionProvider());
      RunDynamicSparseAttentionCase<BFloat16, MLFloat16, MLFloat16>(floating_case, DefaultCudaExecutionProvider());

      const auto int8_case = MakeGroupedCacheCase(sequence_length, auxiliary, false, 2, 24, 2, true);
      cuda_ep = DefaultCudaExecutionProvider();
      RunDynamicSparseAttentionCase<MLFloat16, int8_t>(int8_case, std::move(cuda_ep));
      cuda_ep = DefaultCudaExecutionProvider();
      RunDynamicSparseAttentionCase<BFloat16, int8_t>(int8_case, std::move(cuda_ep));
      if (!auxiliary) {
        RunDynamicSparseAttentionCase<BFloat16, int8_t, MLFloat16>(int8_case, DefaultCudaExecutionProvider());
        RunDynamicSparseAttentionCase<BFloat16, int8_t, MLFloat16, MLFloat16>(
            int8_case, DefaultCudaExecutionProvider());
      }
    }
  }
}

TEST(DynamicSparseAttentionTest, Fp16CachePreservesBFloat16AuxiliaryRange_CUDA) {
  if (!DefaultCudaExecutionProvider() || !CudaHasBF16Support()) {
    GTEST_SKIP() << "CUDA device does not support BFloat16.";
  }

  for (int sequence_length : {1, 9}) {
    for (int max_selected : {1, 512}) {
      for (bool shared_kv : {false, true}) {
        SCOPED_TRACE("sequence_length=" + std::to_string(sequence_length) +
                     ", max_selected=" + std::to_string(max_selected) +
                     ", shared_kv=" + std::to_string(shared_kv));
        auto c = MakeGroupedCacheCase(sequence_length, true, true, 1, 12, 1);
        c.max_selected = max_selected;
        c.local_window_size = 1;
        c.smooth_softmax = 0;
        c.head_sink.clear();
        c.auxiliary_kv_shared = shared_kv;
        std::fill(c.query.begin(), c.query.end(), 0.0f);
        std::fill(c.key.begin(), c.key.end(), 0.0f);
        std::fill(c.value.begin(), c.value.end(), 0.0f);
        std::fill(c.past_key.begin(), c.past_key.end(), 0.0f);
        std::fill(c.past_value.begin(), c.past_value.end(), 0.0f);
        std::fill(c.auxiliary_key.begin(), c.auxiliary_key.end(), 131072.0f);
        if (shared_kv) {
          c.auxiliary_value.clear();
        } else {
          std::fill(c.auxiliary_value.begin(), c.auxiliary_value.end(), 131072.0f);
        }
        c.selected_indices.assign(sequence_length * max_selected, -1);
        c.selected_counts.assign(sequence_length, 1);
        for (int row = 0; row < sequence_length; ++row) {
          c.selected_indices[row * max_selected] = 0;
        }
        // Zero logits give equal weight to one zero main value and one finite BF16 auxiliary value.
        c.expected_output.assign(c.query.size(), 65536.0f);
        c.expected_present_key = c.past_key;
        c.expected_present_value = c.past_value;
        c.output_abs_tolerance = 0.0f;
        c.output_rel_tolerance = 0.0f;
        RunDynamicSparseAttentionCase<BFloat16, MLFloat16>(c, DefaultCudaExecutionProvider());
        RunDynamicSparseAttentionCase<BFloat16, MLFloat16, MLFloat16>(c, DefaultCudaExecutionProvider());
      }
    }
  }
}

// Selected-only attention without a softmax sink, the configuration the tensor-core kernels serve. The inputs are first
// rounded the way the operator receives them (the query and a floating-point cache as BFloat16; the codes of an INT8
// cache are exact, its scales stay float), then the scores, the max-subtracted weights, the numerator and the
// denominator are evaluated in double precision, so that neither a large common logit nor a tiny weight overflows or
// underflows the reference. With invalid_entries every fifth selected index is replaced by one that must be skipped
// (negative, in the future of the query row, or outside the cache).
void ComputeSelectedOnlyPrefillExpectedOutput(DynamicSparseAttentionCase& c, bool int8_cache) {
  const auto bf16 = [](float value) { return static_cast<double>(static_cast<float>(BFloat16(value))); };
  std::vector<double> scores;
  std::vector<int64_t> offsets;
  std::vector<double> numerator(c.head_size);
  for (int row = 0; row < c.batch_size * c.sequence_length; ++row) {
    const int64_t b = row / c.sequence_length;
    const int64_t position = c.seqlens_k[b] + 1 - c.sequence_length + row % c.sequence_length;
    for (int h = 0; h < c.num_heads; ++h) {
      const int64_t kv = h / (c.num_heads / c.kv_num_heads);
      const int64_t out = (row * c.num_heads + h) * c.head_size;
      scores.clear();
      offsets.clear();
      for (int i = 0; i < c.selected_counts[row]; ++i) {
        const int index = c.selected_indices[row * c.max_selected + i];
        if (index < 0 || index > position || index >= c.cache_sequence_length) continue;
        const int64_t offset = ((b * c.kv_num_heads + kv) * c.cache_sequence_length + index) * c.head_size;
        double dot = 0.0;
        for (int d = 0; d < c.head_size; ++d) {
          const double key = int8_cache ? static_cast<double>(c.expected_present_key[offset + d]) *
                                              static_cast<double>(c.key_scale[kv * c.head_size + d])
                                        : bf16(c.expected_present_key[offset + d]);
          dot += bf16(c.query[out + d]) * key;
        }
        scores.push_back(dot * static_cast<double>(c.scale));
        offsets.push_back(offset);
      }
      const double max_score = scores.empty() ? 0.0 : *std::max_element(scores.begin(), scores.end());
      double denominator = 0.0;
      std::fill(numerator.begin(), numerator.end(), 0.0);
      for (size_t i = 0; i < scores.size(); ++i) {
        const double weight = std::exp(scores[i] - max_score);
        denominator += weight;
        for (int d = 0; d < c.head_size; ++d) {
          const double value = int8_cache ? static_cast<double>(c.expected_present_value[offsets[i] + d]) *
                                                static_cast<double>(c.value_scale[kv * c.head_size + d])
                                          : bf16(c.expected_present_value[offsets[i] + d]);
          numerator[d] += weight * value;
        }
      }
      for (int d = 0; d < c.head_size; ++d) {
        c.expected_output[out + d] = denominator == 0.0 ? 0.0f : static_cast<float>(numerator[d] / denominator);
      }
    }
  }
}

DynamicSparseAttentionCase MakeSelectedOnlyPrefillCase(bool int8_cache, int num_heads = 20, int selected_count = 509,
                                                       bool invalid_entries = false, int sequence_length = 9,
                                                       int cache_sequence_length = 520, int batch_size = 2,
                                                       int kv_num_heads = 2) {
  auto c = MakeGroupedCacheCase(sequence_length, false, !int8_cache, batch_size, num_heads, kv_num_heads, int8_cache,
                                selected_count, cache_sequence_length);
  c.head_sink.clear();
  c.smooth_softmax = 0;
  if (int8_cache) {
    // Distinct rows make wrong QK scores and online-softmax weights observable in the output; the larger scale
    // spreads the softmax weights enough for score errors to show. The value scales shrink by 2^-4 (exact) so that
    // the BF16 rounding of the dequantized operands in the BF16-dequantizing kernel, about half of the output
    // tolerance at this magnitude, keeps a margin.
    c.scale = 0.5f;
    for (float& value_scale : c.value_scale) value_scale *= 0.0625f;
    for (float& value : c.value) value *= 0.0625f;
    std::mt19937 gen(17);
    for (int b = 0; b < c.batch_size; ++b) {
      const int64_t past_length = c.seqlens_k[b] + 1 - c.sequence_length;
      for (int kv = 0; kv < c.kv_num_heads; ++kv) {
        for (int pos = 0; pos < past_length; ++pos) {
          for (int d = 0; d < c.head_size; ++d) {
            const int64_t offset = ((b * c.kv_num_heads + kv) * c.cache_sequence_length + pos) * c.head_size + d;
            c.past_key[offset] = c.expected_present_key[offset] = static_cast<float>(int(gen() % 256) - 128);
            c.past_value[offset] = c.expected_present_value[offset] = static_cast<float>(int(gen() % 256) - 128);
          }
        }
      }
    }
  }
  if (invalid_entries) {
    for (int row = 0; row < c.batch_size * c.sequence_length; ++row) {
      const int64_t b = row / c.sequence_length;
      const int64_t position = c.seqlens_k[b] + 1 - c.sequence_length + row % c.sequence_length;
      const int32_t invalid_values[] = {-1, static_cast<int32_t>(position) + 1,
                                        static_cast<int32_t>(c.cache_sequence_length) + 5, -7, 1 << 30};
      for (int i = 3; i < c.selected_counts[row]; i += 5) {
        c.selected_indices[row * c.max_selected + i] = invalid_values[(i / 5) % 5];
      }
    }
  }
  ComputeSelectedOnlyPrefillExpectedOutput(c, int8_cache);
  return c;
}

TEST(DynamicSparseAttentionTest, Int8CachePrefillBFloat16_CUDA) {
  if (!DefaultCudaExecutionProvider()) GTEST_SKIP() << "CUDA EP not available.";
  if (!CudaHasBF16Support()) GTEST_SKIP() << "CUDA device does not support BFloat16.";
  const auto c = MakeSelectedOnlyPrefillCase(true);
  for (const char* prefill_env : {"1", "0"}) {
    SCOPED_TRACE(prefill_env);
    ScopedEnvironmentVariables scoped_env_vars{
        EnvVarMap{{"ORT_DSA_PREFILL_KERNEL", prefill_env}}};
    RunDynamicSparseAttentionCase<BFloat16, int8_t>(c, DefaultCudaExecutionProvider());
  }
}

// The tensor-core INT8 prefill kernel (ORT_DSA_PREFILL_INT8_TC=1) and the BF16-dequantizing one (=0) over query-head
// group sizes 1, 6, 12 and 16 (padded to the 16-row MMA tile), candidate counts around the 64-candidate tile and
// invalid selected indices.
TEST(DynamicSparseAttentionTest, Int8CachePrefillTensorCoreKernel_CUDA) {
  if (!DefaultCudaExecutionProvider()) GTEST_SKIP() << "CUDA EP not available.";
  if (!CudaHasBF16Support()) GTEST_SKIP() << "CUDA device does not support BFloat16.";
  for (int num_heads : {2, 12, 24, 32}) {
    for (int selected_count : {1, 64, 65, 509}) {
      for (bool invalid_entries : {false, true}) {
        SCOPED_TRACE("num_heads=" + std::to_string(num_heads) + ", selected_count=" + std::to_string(selected_count) +
                     ", invalid_entries=" + std::to_string(invalid_entries));
        const auto c = MakeSelectedOnlyPrefillCase(true, num_heads, selected_count, invalid_entries);
        for (const char* int8_tc_env : {"1", "0"}) {
          SCOPED_TRACE(std::string("ORT_DSA_PREFILL_INT8_TC=") + int8_tc_env);
          ScopedEnvironmentVariables scoped_env_vars{
              EnvVarMap{{"ORT_DSA_PREFILL_KERNEL", "1"}, {"ORT_DSA_PREFILL_INT8_TC", int8_tc_env}}};
          RunDynamicSparseAttentionCase<BFloat16, int8_t>(c, DefaultCudaExecutionProvider());
          if (num_heads == 12 && !invalid_entries) {
            RunDynamicSparseAttentionCase<BFloat16, int8_t, MLFloat16, MLFloat16>(
                c, DefaultCudaExecutionProvider());
          }
        }
        if (::testing::Test::HasFailure()) return;
      }
    }
  }
}

// The 8-query union path of the tensor-core INT8 prefill kernel (8 query heads per KV head, BF16, at least 16 rows).
// 17 rows leave a partial last tile. Tiles whose union is empty, overlaps across queries or is disjoint are served by
// the union kernel; a duplicate index within a query and a union above 2048 four-token blocks fall back to the
// one-query kernel. Every case is checked against the reference.
TEST(DynamicSparseAttentionTest, Int8PrefillUnionTiles_CUDA) {
  if (!DefaultCudaExecutionProvider()) GTEST_SKIP() << "CUDA EP not available.";
  if (!CudaHasBF16Support()) GTEST_SKIP() << "CUDA device does not support BFloat16.";
  ScopedEnvironmentVariables scoped_env_vars{
      EnvVarMap{{"ORT_DSA_PREFILL_KERNEL", "1"},
                {"ORT_DSA_PREFILL_INT8_TC", "1"},
                {"ORT_DYNAMIC_SPARSE_ATTENTION_STRICT_VALIDATION", std::nullopt}}};
  constexpr int kNumHeads = 16;
  constexpr int kSequenceLength = 17;
  const auto set_selection = [](DynamicSparseAttentionCase& c, int row, const std::vector<int32_t>& indices) {
    std::fill(c.selected_indices.begin() + row * c.max_selected,
              c.selected_indices.begin() + (row + 1) * c.max_selected, -1);
    std::copy(indices.begin(), indices.end(), c.selected_indices.begin() + row * c.max_selected);
    c.selected_counts[row] = static_cast<int32_t>(indices.size());
  };
  {
    SCOPED_TRACE("overlapping selections, partial tile");
    const auto c = MakeSelectedOnlyPrefillCase(true, kNumHeads, 300, false, kSequenceLength);
    RunDynamicSparseAttentionCase<BFloat16, int8_t>(c, DefaultCudaExecutionProvider());
  }
  {
    SCOPED_TRACE("empty tile, empty rows and disjoint selections");
    auto c = MakeSelectedOnlyPrefillCase(true, kNumHeads, 64, false, kSequenceLength);
    for (int b = 0; b < c.batch_size; ++b) {
      for (int s = 0; s < kSequenceLength; ++s) {
        std::vector<int32_t> indices;
        if (s < 8 && s != 5) {
          // Disjoint, unaligned windows: each query covers its own four-token blocks.
          for (int i = 0; i < 37; ++i) indices.push_back(s * 61 + i);
        } else if (s == 16) {
          indices = {0, 3, 4, 200, 499};
        }
        // Rows 8..15 form an empty tile.
        set_selection(c, b * kSequenceLength + s, indices);
      }
    }
    ComputeSelectedOnlyPrefillExpectedOutput(c, true);
    RunDynamicSparseAttentionCase<BFloat16, int8_t>(c, DefaultCudaExecutionProvider());
  }
  {
    SCOPED_TRACE("duplicate index within a query");
    auto c = MakeSelectedOnlyPrefillCase(true, kNumHeads, 64, false, kSequenceLength);
    for (int b = 0; b < c.batch_size; ++b) {
      const int row = b * kSequenceLength + 3;
      c.selected_indices[row * c.max_selected + 7] = c.selected_indices[row * c.max_selected + 6];
      const int last_row = b * kSequenceLength + 16;
      c.selected_indices[last_row * c.max_selected + 1] = c.selected_indices[last_row * c.max_selected];
    }
    ComputeSelectedOnlyPrefillExpectedOutput(c, true);
    RunDynamicSparseAttentionCase<BFloat16, int8_t>(c, DefaultCudaExecutionProvider());
  }
  for (int union_blocks : {2048, 2049}) {
    SCOPED_TRACE("union_blocks=" + std::to_string(union_blocks));
    constexpr int kCacheLength = 8240;
    constexpr int kBlocksPerQuery = 256;
    auto c = MakeSelectedOnlyPrefillCase(true, kNumHeads, 1, false, kSequenceLength, kCacheLength);
    c.max_selected = kBlocksPerQuery + 1;
    c.selected_indices.assign(static_cast<size_t>(c.batch_size) * kSequenceLength * c.max_selected, -1);
    for (int b = 0; b < c.batch_size; ++b) {
      for (int s = 0; s < kSequenceLength; ++s) {
        const int q = s % 8;
        std::vector<int32_t> indices;
        for (int j = 0; j < kBlocksPerQuery; ++j) indices.push_back((q * kBlocksPerQuery + j) * 4 + (q & 3));
        if (union_blocks > 2048 && q == 0) indices.push_back(2048 * 4);
        set_selection(c, b * kSequenceLength + s, indices);
      }
    }
    ComputeSelectedOnlyPrefillExpectedOutput(c, true);
    RunDynamicSparseAttentionCase<BFloat16, int8_t>(c, DefaultCudaExecutionProvider());
  }
  {
    // One launch mixes tile outcomes: tile 0 (rows 0..7) unions 2049 blocks and overflows the union cap, tile 1
    // (rows 8..15) stays small and overlapping and is served by the union kernel, and the partial tile 2 (row 16)
    // has a duplicate index. Both fallback tiles go to the one-query kernel in the same launch as the union tile.
    SCOPED_TRACE("union cap overflow, union and duplicate tiles in one launch");
    constexpr int kCacheLength = 8240;
    constexpr int kBlocksPerQuery = 256;
    auto c = MakeSelectedOnlyPrefillCase(true, kNumHeads, 1, false, kSequenceLength, kCacheLength);
    c.max_selected = kBlocksPerQuery + 1;
    c.selected_indices.assign(static_cast<size_t>(c.batch_size) * kSequenceLength * c.max_selected, -1);
    for (int b = 0; b < c.batch_size; ++b) {
      for (int s = 0; s < kSequenceLength; ++s) {
        std::vector<int32_t> indices;
        if (s < 8) {
          for (int j = 0; j < kBlocksPerQuery; ++j) indices.push_back((s * kBlocksPerQuery + j) * 4 + (s & 3));
          if (s == 0) indices.push_back(2048 * 4);
        } else if (s < 16) {
          for (int j = 0; j < 24; ++j) indices.push_back((s - 8) * 40 + j * 7);
        } else {
          indices = {5, 9, 9, 1000, 4097};
        }
        set_selection(c, b * kSequenceLength + s, indices);
      }
    }
    ComputeSelectedOnlyPrefillExpectedOutput(c, true);
    RunDynamicSparseAttentionCase<BFloat16, int8_t>(c, DefaultCudaExecutionProvider());
  }
  {
    // At depth 32769, the second tile ends at 32768 and stays on the union path. Only the partial third tile
    // exceeds the cutoff. One KV head and one batch keep the deep-cache fixture small.
    SCOPED_TRACE("32K cutoff with union and fallback tiles in one launch");
    auto c = MakeSelectedOnlyPrefillCase(true, 8, 1, false, kSequenceLength, 32769, 1, 1);
    for (int s = 0; s < kSequenceLength; ++s) {
      set_selection(c, s, {5 + s, 1024 + s, 32769 - kSequenceLength + s});
    }
    ComputeSelectedOnlyPrefillExpectedOutput(c, true);
    RunDynamicSparseAttentionCase<BFloat16, int8_t>(c, DefaultCudaExecutionProvider());
  }
}

std::vector<std::pair<const char*, const char*>> PrefillKernelConfigs(const char* kernel, const char* int8_tc) {
  return {{kOrtSessionOptionsCudaDsaPrefillKernel, kernel}, {kOrtSessionOptionsCudaDsaPrefillInt8Tc, int8_tc}};
}

std::vector<std::pair<const char*, const char*>> DecodeKernelConfigs(const char* int8_tc,
                                                                     const char* tiles_per_split = "0") {
  return {{kOrtSessionOptionsCudaDsaDecodeInt8Tc, int8_tc},
          {kOrtSessionOptionsCudaDsaDecodeInt8TcTilesPerSplit, tiles_per_split}};
}

// A CTA of the tensor-core INT8 kernel whose Q * key_scale does not fit fp16 evaluates its scores in fp32. The query
// below cancels exactly: selected index 0 scores 131072 * 1 + 65536 * -2 = 0 like index 1 (all-zero key), so the output
// is the mean of the two values. Clamping Q * key_scale to the fp16 range would score index 0 at -65504 instead.
TEST(DynamicSparseAttentionTest, Int8PrefillCancellingLargeQuery_CUDA) {
  if (!DefaultCudaExecutionProvider()) GTEST_SKIP() << "CUDA EP not available.";
  if (!CudaHasBF16Support()) GTEST_SKIP() << "CUDA device does not support BFloat16.";
  auto c = MakeSelectedOnlyPrefillCase(true, 2, 2);
  std::fill(c.query.begin(), c.query.end(), 0.0f);
  std::fill(c.key_scale.begin(), c.key_scale.end(), 1.0f);
  std::fill(c.value_scale.begin(), c.value_scale.end(), 1.0f);
  std::fill(c.key.begin(), c.key.end(), 0.0f);
  std::fill(c.value.begin(), c.value.end(), 0.0f);
  std::fill(c.past_key.begin(), c.past_key.end(), 0.0f);
  std::fill(c.past_value.begin(), c.past_value.end(), 0.0f);
  for (int b = 0; b < c.batch_size; ++b) {
    for (int kv = 0; kv < c.kv_num_heads; ++kv) {
      const int64_t offset = (b * c.kv_num_heads + kv) * c.cache_sequence_length * c.head_size;
      c.past_key[offset] = 1.0f;
      c.past_key[offset + 1] = -2.0f;
      std::fill_n(c.past_value.begin() + offset, c.head_size, 2.0f);
      std::fill_n(c.past_value.begin() + offset + c.head_size, c.head_size, 6.0f);
    }
  }
  c.expected_present_key = c.past_key;
  c.expected_present_value = c.past_value;
  for (size_t i = 0; i < c.query.size(); i += c.head_size) {
    c.query[i] = 131072.0f;
    c.query[i + 1] = 65536.0f;
  }
  ComputeSelectedOnlyPrefillExpectedOutput(c, true);
  for (size_t i = 0; i < c.expected_output.size(); i += c.head_size) {
    const size_t row = i / (c.num_heads * c.head_size);
    ASSERT_EQ(c.expected_output[i], row == 0 ? 0.0f : 4.0f);
  }

  RunDynamicSparseAttentionCase<BFloat16, int8_t>(c, DefaultCudaExecutionProvider(),
                                                  OpTester::ExpectResult::kExpectSuccess, "",
                                                  PrefillKernelConfigs("1", "1"));
}

// Multiplying every query by 2^28 and dividing the scale by 2^28 keeps the scores while pushing Q * key_scale of every
// CTA past fp16, so the fp32 path serves all query-head group sizes, candidate counts and invalid indices. A second
// case puts a huge query on a channel whose keys are all zero for a single head, so only some CTAs take the fp32 path.
TEST(DynamicSparseAttentionTest, Int8PrefillQueryBeyondHalfRange_CUDA) {
  if (!DefaultCudaExecutionProvider()) GTEST_SKIP() << "CUDA EP not available.";
  if (!CudaHasBF16Support()) GTEST_SKIP() << "CUDA device does not support BFloat16.";
  const auto configs = PrefillKernelConfigs("1", "1");

  for (int num_heads : {2, 12, 24, 32}) {
    for (int selected_count : {1, 65, 509}) {
      SCOPED_TRACE("num_heads=" + std::to_string(num_heads) + ", selected_count=" + std::to_string(selected_count));
      auto c = MakeSelectedOnlyPrefillCase(true, num_heads, selected_count, true);
      for (auto& q : c.query) q *= 0x1p28f;
      c.scale *= 0x1p-28f;
      ComputeSelectedOnlyPrefillExpectedOutput(c, true);
      RunDynamicSparseAttentionCase<BFloat16, int8_t>(c, DefaultCudaExecutionProvider(),
                                                      OpTester::ExpectResult::kExpectSuccess, "", configs);
      if (::testing::Test::HasFailure()) return;
    }
  }

  auto c = MakeSelectedOnlyPrefillCase(true, 24, 65, true);
  const int64_t channels = c.kv_num_heads * c.head_size;
  constexpr int64_t kZeroChannel = 7;
  // Every key of KV head 0 is zero on kZeroChannel, so a huge query there contributes exactly nothing to the scores.
  for (int b = 0; b < c.batch_size; ++b) {
    for (int64_t pos = 0; pos < c.cache_sequence_length; ++pos) {
      const int64_t offset = ((b * c.kv_num_heads) * c.cache_sequence_length + pos) * c.head_size + kZeroChannel;
      c.past_key[offset] = c.expected_present_key[offset] = 0.0f;
    }
  }
  for (int64_t row = 0; row < c.batch_size * c.sequence_length; ++row) {
    c.key[row * channels + kZeroChannel] = 0.0f;
    const int64_t b = row / c.sequence_length;
    const int64_t pos = c.seqlens_k[b] + 1 - c.sequence_length + row % c.sequence_length;
    c.expected_present_key[((b * c.kv_num_heads) * c.cache_sequence_length + pos) * c.head_size + kZeroChannel] = 0.0f;
    if (row % 2 == 1) c.query[(row * c.num_heads + 5) * c.head_size + kZeroChannel] = 1.0e7f;
  }
  ComputeSelectedOnlyPrefillExpectedOutput(c, true);
  RunDynamicSparseAttentionCase<BFloat16, int8_t>(c, DefaultCudaExecutionProvider(),
                                                  OpTester::ExpectResult::kExpectSuccess, "", configs);
}

// Two selected candidates of an otherwise empty INT8 cache, so that the scores and the output follow from a few numbers:
// every query head holds `query` on channel 0, the keys hold key_codes on channel 0 and the values hold value_codes on
// every channel. Candidate 0 is at cache position 0 and candidate 1 at second_position (negative: not selected). The
// first row of the case selects nothing and outputs zeros.
struct TwoCandidateInt8Spec {
  float query;
  float key_scale;
  float value_scale;
  float scale;
  float key_codes[2];
  float value_codes[2];
  int second_position = 1;
  // Positive: every selecting row lists this many entries, candidate 0 first, candidate 1 last and -1 in between, which
  // spreads the candidates over 64-candidate tiles (and over decode splits). Otherwise the row lists the candidates
  // ahead of the -1 padding of the default 512 entries.
  int list_length = 0;
  // Checks the output within one bfloat16 ulp rather than the default 0.005 + 1% tolerance, for outputs that are tiny
  // or whose wrong result differs from the right one by less than the default tolerance.
  bool exact = false;
  // Replaces the single-channel pattern (query, key codes and scales) before the reference is computed; receives
  // second_position.
  std::function<void(DynamicSparseAttentionCase&, int)> customize;
};

// Sets one INT8 key code of every batch item and KV head.
void SetInt8KeyCode(DynamicSparseAttentionCase& c, int position, int channel, float code) {
  for (int b = 0; b < c.batch_size; ++b) {
    for (int kv = 0; kv < c.kv_num_heads; ++kv) {
      c.past_key[((b * c.kv_num_heads + kv) * c.cache_sequence_length + position) * c.head_size + channel] = code;
    }
  }
}

DynamicSparseAttentionCase MakeTwoCandidateInt8Case(const TwoCandidateInt8Spec& spec, int num_heads,
                                                    int sequence_length) {
  auto c = MakeSelectedOnlyPrefillCase(true, num_heads, 2, false, sequence_length);
  const int rows = static_cast<int>(c.batch_size * c.sequence_length);
  const bool has_second = spec.second_position >= 0;
  if (spec.list_length > 0) c.max_selected = spec.list_length;
  c.selected_indices.assign(static_cast<size_t>(rows * c.max_selected), -1);
  for (int row = 0; row < rows; ++row) {
    c.selected_counts[row] = row == 0 ? 0 : spec.list_length > 0 ? spec.list_length
                                                                 : (has_second ? 2 : 1);
    if (row == 0) continue;
    int32_t* entries = c.selected_indices.data() + static_cast<size_t>(row * c.max_selected);
    entries[0] = 0;
    if (has_second) entries[spec.list_length > 0 ? spec.list_length - 1 : 1] = spec.second_position;
  }
  c.scale = spec.scale;
  std::fill(c.query.begin(), c.query.end(), 0.0f);
  std::fill(c.key_scale.begin(), c.key_scale.end(), spec.key_scale);
  std::fill(c.value_scale.begin(), c.value_scale.end(), spec.value_scale);
  std::fill(c.key.begin(), c.key.end(), 0.0f);
  std::fill(c.value.begin(), c.value.end(), 0.0f);
  std::fill(c.past_key.begin(), c.past_key.end(), 0.0f);
  std::fill(c.past_value.begin(), c.past_value.end(), 0.0f);
  const int positions[2] = {0, spec.second_position};
  for (int b = 0; b < c.batch_size; ++b) {
    for (int kv = 0; kv < c.kv_num_heads; ++kv) {
      const int64_t offset = (b * c.kv_num_heads + kv) * c.cache_sequence_length * c.head_size;
      for (int i = 0; i < 2; ++i) {
        if (positions[i] < 0) continue;
        c.past_key[offset + positions[i] * c.head_size] = spec.key_codes[i];
        std::fill_n(c.past_value.begin() + offset + positions[i] * c.head_size, c.head_size, spec.value_codes[i]);
      }
    }
  }
  for (size_t i = 0; i < c.query.size(); i += c.head_size) c.query[i] = spec.query;
  if (spec.customize) spec.customize(c, spec.second_position);
  c.expected_present_key = c.past_key;
  c.expected_present_value = c.past_value;
  ComputeSelectedOnlyPrefillExpectedOutput(c, true);
  if (spec.exact) {
    c.output_abs_tolerance = 0.0f;
    c.output_rel_tolerance = 0x1p-7f;
  }
  return c;
}

// What RunTwoCandidateInt8Case runs: prefill (9 rows per batch item) and decode with each of the sequence lengths.
// The tensor-core decode kernel also runs with each tiles-per-split setting (the other kernels ignore it).
struct TwoCandidateInt8Run {
  bool prefill = true;
  std::vector<int> decode_sequence_lengths = {3};
  std::vector<const char*> tiles_per_split = {"0"};
};

// Every row but the first outputs `expected` on every channel. The tensor-core INT8 kernels run both disabled
// (reference fallback) and enabled.
void RunTwoCandidateInt8Case(const TwoCandidateInt8Spec& spec, float expected, const TwoCandidateInt8Run& run = {}) {
  std::vector<std::pair<bool, int>> shapes;  // (decode, sequence length)
  if (run.prefill) shapes.emplace_back(false, 9);
  for (int sequence_length : run.decode_sequence_lengths) shapes.emplace_back(true, sequence_length);
  for (const auto& [decode, sequence_length] : shapes) {
    const auto c = MakeTwoCandidateInt8Case(spec, 12, sequence_length);
    for (size_t i = 0; i < c.expected_output.size(); i += c.head_size) {
      const size_t row = i / (c.num_heads * c.head_size);
      ASSERT_NEAR(c.expected_output[i], row == 0 ? 0.0f : expected, 1e-6 * std::fabs(expected));
    }
    for (const char* int8_tc : {"0", "1"}) {
      const std::vector<const char*> tiles_per_split_values =
          decode && std::string(int8_tc) == "1" ? run.tiles_per_split : std::vector<const char*>{"0"};
      for (const char* tiles_per_split : tiles_per_split_values) {
        SCOPED_TRACE(std::string(decode ? "decode" : "prefill") + ", sequence_length=" +
                     std::to_string(sequence_length) + ", int8_tc=" + int8_tc +
                     ", tiles_per_split=" + tiles_per_split);
        RunDynamicSparseAttentionCase<BFloat16, int8_t>(
            c, DefaultCudaExecutionProvider(), OpTester::ExpectResult::kExpectSuccess, "",
            decode ? DecodeKernelConfigs(int8_tc, tiles_per_split) : PrefillKernelConfigs("1", int8_tc));
        if (::testing::Test::HasFailure()) return;
      }
    }
  }
}

// Runs the case with its candidates in one 64-candidate tile and again with a list of 129 entries that puts the
// candidates in the first and the last of three tiles, which the tensor-core decode kernel spreads over up to three
// splits (two of them active) and the prefill kernel consumes in one CTA.
void RunTwoCandidateInt8CaseOverTiles(TwoCandidateInt8Spec spec, float expected, bool prefill = true) {
  TwoCandidateInt8Run run;
  run.prefill = prefill;
  RunTwoCandidateInt8Case(spec, expected, run);
  if (::testing::Test::HasFailure()) return;
  spec.list_length = 129;
  if (spec.second_position >= 0) spec.second_position = 128;
  run.tiles_per_split = {"0", "1", "2", "3"};
  RunTwoCandidateInt8Case(spec, expected, run);
}

TEST(DynamicSparseAttentionTest, Fp16QueryInt8CachePrefillPrecision_CUDA) {
  if (!DefaultCudaExecutionProvider() || !CudaHasBF16Support()) {
    GTEST_SKIP() << "CUDA device does not support BFloat16.";
  }

  TwoCandidateInt8Spec spec{};
  spec.query = 1025.0f;
  spec.key_scale = 1.0f;
  spec.value_scale = 1.0f;
  spec.key_codes[0] = 8.0f;
  spec.value_codes[0] = 1.0f;
  spec.customize = [](DynamicSparseAttentionCase& c, int) {
    SetInt8KeyCode(c, 0, 1, 8.0f);
    for (size_t i = 0; i < c.query.size(); i += c.head_size) c.query[i + 1] = -1024.0f;
  };
  for (const int max_selected : {2, 512}) {
    // The larger scale rejects INT8 tensor cores even when explicitly enabled.
    for (const float scale : {0.125f, 2.0f}) {
      spec.scale = scale;
      auto c = MakeTwoCandidateInt8Case(spec, 2, 9);
      c.max_selected = max_selected;
      c.selected_indices.assign(c.selected_counts.size() * max_selected, -1);
      // Native FP16 gives logits [8 * scale, 0]; rounding Q to BF16 makes them equal.
      const float expected = 1.0f / (1.0f + std::exp(-8.0f * scale));
      for (size_t row = 0; row < c.selected_counts.size(); ++row) {
        if (c.selected_counts[row] > 0) {
          c.selected_indices[row * max_selected] = 0;
          c.selected_indices[row * max_selected + 1] = 1;
        }
        std::fill_n(c.expected_output.begin() + row * c.num_heads * c.head_size,
                    c.num_heads * c.head_size, row == 0 ? 0.0f : expected);
      }
      c.output_abs_tolerance = 0.0f;
      c.output_rel_tolerance = 0x1p-7f;
      for (const char* prefill : {"0", "1"}) {
        for (const char* int8_tc : {"0", "1"}) {
          SCOPED_TRACE("max_selected=" + std::to_string(max_selected) + ", scale=" + std::to_string(scale) +
                       ", prefill=" + prefill + ", int8_tc=" + int8_tc);
          RunDynamicSparseAttentionCase<BFloat16, int8_t, MLFloat16, MLFloat16>(
              c, DefaultCudaExecutionProvider(), OpTester::ExpectResult::kExpectSuccess, "",
              PrefillKernelConfigs(prefill, int8_tc));
          if (::testing::Test::HasFailure()) return;
        }
      }
    }
  }
}

// The tensor-core INT8 kernels round Q * key_scale to fp16, which flushes products below 2^-25 to zero; a softmax scale
// above 1 would amplify that error, so those calls use the BF16-dequantizing prefill and CUDA-core decode kernels.
// Every product here is 2^-30 (zero in fp16) and the scale of 2^30 turns it into scores of +-1, so the output is
// 1 / (1 + e^2) rather than the 0.5 an fp16 flush gives.
TEST(DynamicSparseAttentionTest, Int8TensorCoreLargeSoftmaxScale_CUDA) {
  if (!DefaultCudaExecutionProvider()) GTEST_SKIP() << "CUDA EP not available.";
  if (!CudaHasBF16Support()) GTEST_SKIP() << "CUDA device does not support BFloat16.";
  TwoCandidateInt8Spec spec{};
  spec.query = 1.0f;
  spec.key_scale = 0x1p-30f;
  spec.value_scale = 1.0f;
  spec.scale = 0x1p30f;
  spec.key_codes[0] = 1.0f;
  spec.key_codes[1] = -1.0f;
  spec.value_codes[1] = 1.0f;
  RunTwoCandidateInt8Case(spec, static_cast<float>(1.0 / (1.0 + std::exp(2.0))));
}

// The tensor-core INT8 kernels pass the softmax probabilities to the PV mma as fp16 holding 2^15 * p (the factor leaves
// in the epilogue), so a candidate keeps its contribution down to p = e^-20 (kInt8TcTailDepth) where plain fp16 flushes
// p below 2^-25. A CTA with a value scale above 2^16 (kInt8TcMaxValueScale) and a valid candidate more than
// kInt8TcTailDepth nats below its running maximum evaluates the row/split in fp32 (AttendRowFp32) instead, so that
// probabilities that leave the fp16 range, amplified by an arbitrarily large finite value scale, are preserved as well:
//   1. query = 288 -> score -18, p = e^-18 ~= 2^-25.97 (flushes in unscaled fp16, kept by 2^15 * p on the TC path with
//      value_scale = 2^16 and value code 100);
//   2. query = 320 -> score -20, p = e^-20 ~= 2^-28.85, value_scale = 2^28: the depth equals kInt8TcTailDepth, so the
//      tensor-core path still serves it;
//   3. query = 480 -> score -30, p = e^-30 ~= 2^-43.28 (flushes even 2^15 * p in fp16), value_scale = 2^60, output
//      2^60 * e^-30 / (1 + e^-30) ~= 107886.05 via the AttendRowFp32 fallback.
TEST(DynamicSparseAttentionTest, Int8TensorCoreTinyProbabilityLargeValueScale_CUDA) {
  if (!DefaultCudaExecutionProvider()) GTEST_SKIP() << "CUDA EP not available.";
  if (!CudaHasBF16Support()) GTEST_SKIP() << "CUDA device does not support BFloat16.";
  {
    SCOPED_TRACE("tc_prob_scale_2p16");
    TwoCandidateInt8Spec spec{};
    spec.query = 288.0f;
    spec.key_scale = 1.0f;
    spec.value_scale = 0x1p16f;
    spec.scale = 0.0625f;
    spec.key_codes[1] = -1.0f;
    spec.value_codes[1] = 100.0f;
    const double tail = std::exp(-18.0);
    RunTwoCandidateInt8Case(spec, static_cast<float>(100.0 * 0x1p16 * tail / (1.0 + tail)));
    if (::testing::Test::HasFailure()) return;
  }
  {
    SCOPED_TRACE("fp32_fallback_2p28");
    TwoCandidateInt8Spec spec{};
    spec.query = 320.0f;
    spec.key_scale = 1.0f;
    spec.value_scale = 0x1p28f;
    spec.scale = 0.0625f;
    spec.key_codes[1] = -1.0f;
    spec.value_codes[1] = 1.0f;
    const double tail = std::exp(-20.0);
    RunTwoCandidateInt8Case(spec, static_cast<float>(0x1p28 * tail / (1.0 + tail)));
    if (::testing::Test::HasFailure()) return;
  }
  {
    SCOPED_TRACE("fp32_fallback_2p60");
    TwoCandidateInt8Spec spec{};
    spec.query = 480.0f;
    spec.key_scale = 1.0f;
    spec.value_scale = 0x1p60f;
    spec.scale = 0.0625f;
    spec.key_codes[1] = -1.0f;
    spec.value_codes[1] = 1.0f;
    const double tail = std::exp(-30.0);
    RunTwoCandidateInt8Case(spec, static_cast<float>(0x1p60 * tail / (1.0 + tail)));
  }
}

// Candidate 0 (first tile) scores 0 with value code 1 and candidate 1 (last tile, or the same tile in the first layout)
// scores 88 with value code 0, so the running maximum rises by 88 nats after the first tile. ex2.approx.ftz flushes the
// accumulator rescale e^-88 (below 2^-126) to zero, which a value scale of 2^120 would turn from
// 2^120 * e^-88 / (1 + e^-88) ~= 8.0e-3 into 0; a CTA with a large value scale evaluates the row/split in fp32 instead.
TEST(DynamicSparseAttentionTest, Int8TensorCoreIncreasingMaximumLargeValueScale_CUDA) {
  if (!DefaultCudaExecutionProvider()) GTEST_SKIP() << "CUDA EP not available.";
  if (!CudaHasBF16Support()) GTEST_SKIP() << "CUDA device does not support BFloat16.";
  TwoCandidateInt8Spec spec{};
  spec.query = 1408.0f;
  spec.key_scale = 1.0f;
  spec.value_scale = 0x1p120f;
  spec.scale = 0.0625f;
  spec.key_codes[1] = 1.0f;
  spec.value_codes[0] = 1.0f;
  spec.exact = true;
  const double tail = std::exp(-88.0);
  RunTwoCandidateInt8CaseOverTiles(spec, static_cast<float>(0x1p120 * tail / (1.0 + tail)));
}

// The cases below fix the outputs of the tensor-core INT8 kernels on numerical corners with exact arithmetic: the output
// follows from a few numbers, is checked to one bfloat16 ulp, and is also produced with the candidates in the first and
// the last of three 64-candidate tiles, which the decode kernel spreads over up to three splits (two of them active).

// Q * key_scale is exact in fp32 here (32768 and -32512 * 129 / 128 = -32766 for a channel pair), and the all-ones key
// of candidate 0 makes the 128 pairs add up to 256, a logit gap of 16 at scale 1/16 against the all-zero key of
// candidate 1. -32766 is not an fp16 number though: rounding it to fp16 gives -32768, cancels every pair and turns the
// gap into 0 (output 0.5 instead of 1 - 1.1e-7).
TEST(DynamicSparseAttentionTest, Int8TensorCoreQueryFoldingRoundingError_CUDA) {
  if (!DefaultCudaExecutionProvider()) GTEST_SKIP() << "CUDA EP not available.";
  if (!CudaHasBF16Support()) GTEST_SKIP() << "CUDA device does not support BFloat16.";
  TwoCandidateInt8Spec spec{};
  spec.key_scale = 1.0f;
  spec.value_scale = 1.0f;
  spec.scale = 0.0625f;
  spec.value_codes[0] = 1.0f;
  spec.exact = true;
  spec.customize = [](DynamicSparseAttentionCase& c, int) {
    for (size_t i = 0; i < c.query.size(); ++i) c.query[i] = i % 2 == 0 ? 32768.0f : -32512.0f;
    for (size_t i = 0; i < c.key_scale.size(); ++i) c.key_scale[i] = i % 2 == 0 ? 1.0f : 1.0078125f;
    for (int d = 0; d < c.head_size; ++d) SetInt8KeyCode(c, 0, d, 1.0f);
  };
  RunTwoCandidateInt8CaseOverTiles(spec, 1.0f);
}

// Logits of +-2^-13 and values of +-4064 (value code +-127, value scale 32) give 4064 * tanh(2^-13) = 127 / 256. The two
// probabilities, 0.5 +- 2^-14, both round to 0.5 in one fp16 tile (the spacing is 2^-11 above 0.5 and 2^-12 below), so
// the difference of the two values would cancel to 0; the tensor-core decode kernel passes P as a high and a low fp16
// part to keep it. The prefill kernels round each probability to a single 16-bit tile for the PV mma, as the kernels
// before them did, so only decode is covered.
TEST(DynamicSparseAttentionTest, Int8TensorCoreDecodeSignedValueCancellation_CUDA) {
  if (!DefaultCudaExecutionProvider()) GTEST_SKIP() << "CUDA EP not available.";
  if (!CudaHasBF16Support()) GTEST_SKIP() << "CUDA device does not support BFloat16.";
  TwoCandidateInt8Spec spec{};
  spec.query = 0x1p-9f;
  spec.key_scale = 1.0f;
  spec.value_scale = 32.0f;
  spec.scale = 0.0625f;
  spec.key_codes[0] = 1.0f;
  spec.key_codes[1] = -1.0f;
  spec.value_codes[0] = 127.0f;
  spec.value_codes[1] = -127.0f;
  spec.exact = true;
  RunTwoCandidateInt8CaseOverTiles(spec, 127.0f / 256.0f, /*prefill=*/false);
}

// Both candidates score 8290560 * scale (query 65280, close to the fp16 maximum, times key code 127 on channel 0), and
// candidate 1 adds 0.5 * scale from a second channel. Softmax weights computed in the log2 domain lose that gap to the
// float spacing of the common logit (0.0625 near 7.5e5 in log2 units, against a gap of 0.045 at scale 1/16) and give
// 0.5 instead of 1 / (1 + exp(-0.5 * scale)); the natural-log domain keeps it, since every logit here is an exact
// float.
TEST(DynamicSparseAttentionTest, Int8TensorCoreLargeCommonLogit_CUDA) {
  if (!DefaultCudaExecutionProvider()) GTEST_SKIP() << "CUDA EP not available.";
  if (!CudaHasBF16Support()) GTEST_SKIP() << "CUDA device does not support BFloat16.";
  for (float scale : {1.0f, 0.0625f}) {
    SCOPED_TRACE("scale=" + std::to_string(scale));
    TwoCandidateInt8Spec spec{};
    spec.query = 65280.0f;
    spec.key_scale = 1.0f;
    spec.value_scale = 1.0f;
    spec.scale = scale;
    spec.key_codes[0] = 127.0f;
    spec.key_codes[1] = 127.0f;
    spec.value_codes[1] = 1.0f;
    spec.exact = true;
    spec.customize = [](DynamicSparseAttentionCase& c, int second_position) {
      for (size_t i = 1; i < c.query.size(); i += c.head_size) c.query[i] = 0.5f;
      SetInt8KeyCode(c, second_position, 1, 1.0f);
    };
    RunTwoCandidateInt8CaseOverTiles(spec, static_cast<float>(1.0 / (1.0 + std::exp(-0.5 * scale))));
    if (::testing::Test::HasFailure()) return;
  }
}

// A single candidate with value code 127 and value scale 2^-135 outputs 127 * 2^-135 = 2.9e-39, a subnormal in float
// that rounds to the bfloat16 subnormal 2^-128; a kernel that folds the value scale into an fp16 operand or multiplies
// it in after an fp16 conversion flushes it to 0. The second layout lists the candidate first among 129 entries, which
// leaves two splits empty with three tiles per row.
TEST(DynamicSparseAttentionTest, Int8TensorCoreTinyValueScale_CUDA) {
  if (!DefaultCudaExecutionProvider()) GTEST_SKIP() << "CUDA EP not available.";
  if (!CudaHasBF16Support()) GTEST_SKIP() << "CUDA device does not support BFloat16.";
  TwoCandidateInt8Spec spec{};
  spec.key_scale = 1.0f;
  spec.value_scale = 0x1p-135f;
  spec.scale = 0.0625f;
  spec.value_codes[0] = 127.0f;
  spec.second_position = -1;
  spec.exact = true;
  RunTwoCandidateInt8CaseOverTiles(spec, 127.0f * 0x1p-135f);
}

// The tensor-core decode kernel runs at most 32 splits per row (and no more than the workspace holds, 16 for the eight
// rows of a batch item here) however many 64-candidate tiles the list has, so a tiles-per-split setting is a target:
// 8192 entries are 128 tiles, and a setting of 1 requests 128 splits but gets 32 splits of four tiles. Whatever the
// split count, every candidate must reach the merge: the logits are all equal and the values are 2 and 6, so a split
// that is dropped or counted twice gives 2, 6 or something else instead of 4. The lists are 2048 entries (32 tiles,
// exactly the cap for 1 tile per split), 2112 (33 tiles, one over) and 8192, with the second candidate in the last tile.
TEST(DynamicSparseAttentionTest, Int8TensorCoreDecodeTilesPerSplitCaps_CUDA) {
  if (!DefaultCudaExecutionProvider()) GTEST_SKIP() << "CUDA EP not available.";
  if (!CudaHasBF16Support()) GTEST_SKIP() << "CUDA device does not support BFloat16.";
  for (int list_length : {2048, 2112, 8192}) {
    SCOPED_TRACE("list_length=" + std::to_string(list_length));
    TwoCandidateInt8Spec spec{};
    spec.key_scale = 1.0f;
    spec.value_scale = 1.0f;
    spec.scale = 0.0625f;
    spec.value_codes[0] = 2.0f;
    spec.value_codes[1] = 6.0f;
    spec.second_position = 300;
    spec.list_length = list_length;
    TwoCandidateInt8Run run;
    run.prefill = false;
    run.decode_sequence_lengths = {1, 8};
    run.tiles_per_split = {"0", "1", "2", "3", "64"};
    RunTwoCandidateInt8Case(spec, 4.0f, run);
    if (::testing::Test::HasFailure()) return;
  }
}

// Runs a case built for a prefill of 9 rows per batch item (decode == false) or a decode of 3 with the tensor-core
// kernels; the decode kernel gets the automatic, 1 and 3 tiles per split. The BF16-dequantizing prefill kernel is left
// out: it rounds the dequantized keys and values to bfloat16, which the reference of these cases does not allow for.
void RunInt8TensorCoreCase(const DynamicSparseAttentionCase& c, bool decode) {
  const std::vector<const char*> tiles_per_split_values =
      decode ? std::vector<const char*>{"0", "1", "3"} : std::vector<const char*>{"0"};
  for (const char* tiles_per_split : tiles_per_split_values) {
    SCOPED_TRACE(std::string(decode ? "decode" : "prefill") + ", tiles_per_split=" + tiles_per_split);
    RunDynamicSparseAttentionCase<BFloat16, int8_t>(
        c, DefaultCudaExecutionProvider(), OpTester::ExpectResult::kExpectSuccess, "",
        decode ? DecodeKernelConfigs("1", tiles_per_split) : PrefillKernelConfigs("1", "1"));
    if (::testing::Test::HasFailure()) return;
  }
}

// Random rows with value scales between 2^14 and 2^17 (outputs up to 10^7), so that the tail-depth guard of the
// tensor-core kernels sees value scales above 2^16 on random data. Queries scaled by 1, 16 and 32 spread the scores of a
// head over about 0.7, 11 and 22 nats: the first two stay on the tensor-core path, and some CTAs of the third find a
// candidate more than 20 nats below the maximum and take the fp32 fallback. The tolerance is the 0.005 of the unscaled
// fixture scaled with the values.
TEST(DynamicSparseAttentionTest, Int8TensorCoreLargeValueScaleRandom_CUDA) {
  if (!DefaultCudaExecutionProvider()) GTEST_SKIP() << "CUDA EP not available.";
  if (!CudaHasBF16Support()) GTEST_SKIP() << "CUDA device does not support BFloat16.";
  for (float query_multiplier : {1.0f, 16.0f, 32.0f}) {
    for (int sequence_length : {9, 3}) {
      SCOPED_TRACE("query_multiplier=" + std::to_string(query_multiplier) +
                   ", sequence_length=" + std::to_string(sequence_length));
      auto c = MakeSelectedOnlyPrefillCase(true, 24, 509, true, sequence_length);
      for (float& value_scale : c.value_scale) value_scale *= 0x1p22f;
      for (float& value : c.value) value *= 0x1p22f;
      for (float& query : c.query) query *= query_multiplier;
      ComputeSelectedOnlyPrefillExpectedOutput(c, true);
      c.output_abs_tolerance = 0.005f * 0x1p22f;
      RunInt8TensorCoreCase(c, sequence_length == 3);
      if (::testing::Test::HasFailure()) return;
    }
  }
}

// Random INT8 rows whose folded query products Q * key_scale are not fp16 numbers: key scales are random in
// [0.01, 0.03] and queries are drawn from N(0, 0.25^2) (rounded to bfloat16 as the kernels receive them). The other random
// fixtures fold to exact fp16 products, so they never exercise the rounding of the folded query. A query multiplier
// of 1 keeps the accumulated rounding error of a head far below the error budget of the fp16 scores, and 16 pushes it over,
// into the fp32 scores.
TEST(DynamicSparseAttentionTest, Int8TensorCoreRandomQueryFolding_CUDA) {
  if (!DefaultCudaExecutionProvider()) GTEST_SKIP() << "CUDA EP not available.";
  if (!CudaHasBF16Support()) GTEST_SKIP() << "CUDA device does not support BFloat16.";
  std::mt19937 gen(29);
  std::uniform_real_distribution<float> key_scale_distribution(0.01f, 0.03f);
  std::normal_distribution<float> query_distribution(0.0f, 0.25f);
  for (float query_multiplier : {1.0f, 16.0f}) {
    for (int num_heads : {12, 24}) {
      for (int selected_count : {65, 509}) {
        for (int sequence_length : {9, 3}) {
          SCOPED_TRACE("query_multiplier=" + std::to_string(query_multiplier) +
                       ", num_heads=" + std::to_string(num_heads) +
                       ", selected_count=" + std::to_string(selected_count) +
                       ", sequence_length=" + std::to_string(sequence_length));
          auto c = MakeSelectedOnlyPrefillCase(true, num_heads, selected_count, true, sequence_length);
          const size_t channels = static_cast<size_t>(c.kv_num_heads * c.head_size);
          for (float& key_scale : c.key_scale) key_scale = key_scale_distribution(gen);
          // The new tokens are the codes of the fixture times the new scales; expected_present_key keeps the codes.
          for (size_t i = 0; i < c.key.size(); ++i) {
            c.key[i] = static_cast<float>(static_cast<int>(i % 11) - 5) * c.key_scale[i % channels];
          }
          for (float& query : c.query) query = query_multiplier * query_distribution(gen);
          ComputeSelectedOnlyPrefillExpectedOutput(c, true);
          RunInt8TensorCoreCase(c, sequence_length == 3);
          if (::testing::Test::HasFailure()) return;
        }
      }
    }
  }
}

// Explicit ep.cuda.* entries take precedence over the environment, which is consulted only when no entry is set; an
// invalid value from either source fails kernel construction (with an exception, so those cases are skipped in builds
// without exceptions). The switches accept exactly the strings "0" and "1".
TEST(DynamicSparseAttentionTest, PrefillSessionOptions_CUDA) {
  if (!DefaultCudaExecutionProvider()) GTEST_SKIP() << "CUDA EP not available.";
  if (!CudaHasBF16Support()) GTEST_SKIP() << "CUDA device does not support BFloat16.";
  const auto c = MakeSelectedOnlyPrefillCase(true, 12, 65, true);
  const auto expect_success = OpTester::ExpectResult::kExpectSuccess;
#ifndef ORT_NO_EXCEPTIONS
  const auto expect_failure = OpTester::ExpectResult::kExpectFailure;
#endif

  {
    ScopedEnvironmentVariables env{
        EnvVarMap{{"ORT_DSA_PREFILL_KERNEL", "invalid"}, {"ORT_DSA_PREFILL_INT8_TC", "invalid"}}};
    for (const char* kernel : {"0", "1"}) {
      for (const char* int8_tc : {"0", "1"}) {
        SCOPED_TRACE(std::string("kernel=") + kernel + ", int8_tc=" + int8_tc);
        RunDynamicSparseAttentionCase<BFloat16, int8_t>(c, DefaultCudaExecutionProvider(), expect_success, "",
                                                        PrefillKernelConfigs(kernel, int8_tc));
      }
    }
#ifndef ORT_NO_EXCEPTIONS
    RunDynamicSparseAttentionCase<BFloat16, int8_t>(c, DefaultCudaExecutionProvider(), expect_failure,
                                                    "ORT_DSA_PREFILL_INT8_TC",
                                                    {{kOrtSessionOptionsCudaDsaPrefillKernel, "1"}});
    RunDynamicSparseAttentionCase<BFloat16, int8_t>(c, DefaultCudaExecutionProvider(), expect_failure,
                                                    "ORT_DSA_PREFILL_KERNEL",
                                                    {{kOrtSessionOptionsCudaDsaPrefillInt8Tc, "1"}});
#endif
  }
  for (const char* int8_tc : {"0", "1"}) {
    ScopedEnvironmentVariables env{EnvVarMap{{"ORT_DSA_PREFILL_KERNEL", "1"}, {"ORT_DSA_PREFILL_INT8_TC", int8_tc}}};
    RunDynamicSparseAttentionCase<BFloat16, int8_t>(c, DefaultCudaExecutionProvider(), expect_success);
  }
#ifndef ORT_NO_EXCEPTIONS
  // Only the strings "0" and "1" are switch values, not other spellings of the same numbers.
  for (const char* key : {kOrtSessionOptionsCudaDsaPrefillKernel, kOrtSessionOptionsCudaDsaPrefillInt8Tc}) {
    for (const char* invalid : {"2", "-1", "", "1x", "true", "00", "01", "-0", "000001", "+1", " 1", "1 "}) {
      SCOPED_TRACE(std::string(key) + "='" + invalid + "'");
      RunDynamicSparseAttentionCase<BFloat16, int8_t>(c, DefaultCudaExecutionProvider(), expect_failure, key,
                                                      {{key, invalid}});
    }
  }
  for (const char* invalid : {"01", "-0", "+1"}) {
    SCOPED_TRACE(std::string("environment value='") + invalid + "'");
    ScopedEnvironmentVariables env{EnvVarMap{{"ORT_DSA_PREFILL_INT8_TC", invalid}}};
    RunDynamicSparseAttentionCase<BFloat16, int8_t>(c, DefaultCudaExecutionProvider(), expect_failure,
                                                    "ORT_DSA_PREFILL_INT8_TC");
  }
#endif
}

// The split-K tensor-core INT8 decode kernel (ep.cuda.dsa_decode_int8_tc=1) and the CUDA-core grouped decode kernel
// (=0) over 1-8 query rows per batch item (row 0 of the case has no selected candidate), query-head group sizes 4, 6,
// 12 and 16 (padded to the 16-row MMA tile), candidate counts around the 64-candidate tile, invalid selected indices
// and 1, 3 or the automatic number of 64-candidate tiles per split (a split without tiles publishes an empty partial).
TEST(DynamicSparseAttentionTest, Int8CacheDecodeTensorCoreKernel_CUDA) {
  if (!DefaultCudaExecutionProvider()) GTEST_SKIP() << "CUDA EP not available.";
  if (!CudaHasBF16Support()) GTEST_SKIP() << "CUDA device does not support BFloat16.";
  struct Config {
    const char* decode_tc;
    const char* tiles_per_split;
  };
  const Config configs[] = {{"1", "0"}, {"1", "1"}, {"1", "3"}, {"0", "0"}};
  for (int sequence_length : {1, 3, 8}) {
    for (int num_heads : {8, 12, 24, 32}) {
      for (int selected_count : {1, 65, 509}) {
        for (bool invalid_entries : {false, true}) {
          SCOPED_TRACE("sequence_length=" + std::to_string(sequence_length) +
                       ", num_heads=" + std::to_string(num_heads) +
                       ", selected_count=" + std::to_string(selected_count) +
                       ", invalid_entries=" + std::to_string(invalid_entries));
          const auto c = MakeSelectedOnlyPrefillCase(true, num_heads, selected_count, invalid_entries, sequence_length);
          for (const auto& config : configs) {
            SCOPED_TRACE(std::string("dsa_decode_int8_tc=") + config.decode_tc +
                         ", dsa_decode_int8_tc_tiles_per_split=" + config.tiles_per_split);
            RunDynamicSparseAttentionCase<BFloat16, int8_t>(c, DefaultCudaExecutionProvider(),
                                                            OpTester::ExpectResult::kExpectSuccess, "",
                                                            DecodeKernelConfigs(config.decode_tc,
                                                                                config.tiles_per_split));
          }
          if (::testing::Test::HasFailure()) return;
        }
      }
    }
  }
}

TEST(DynamicSparseAttentionTest, Fp16CacheDecodeAndPrefillTensorCoreKernel_CUDA) {
  if (!DefaultCudaExecutionProvider()) GTEST_SKIP() << "CUDA EP not available.";
  if (!CudaHasBF16Support()) GTEST_SKIP() << "CUDA device does not support BFloat16.";
  struct Config {
    const char* decode_tc;
    const char* tiles_per_split;
  };
  const Config configs[] = {{"1", "0"}, {"1", "1"}, {"1", "3"}, {"0", "0"}};
  for (int sequence_length : {1, 8, 9}) {
    for (int num_heads : {8, 24, 32}) {
      for (int selected_count : {1, 33, 65, 509}) {
        for (bool invalid_entries : {false, true}) {
          SCOPED_TRACE("sequence_length=" + std::to_string(sequence_length) +
                       ", num_heads=" + std::to_string(num_heads) +
                       ", selected_count=" + std::to_string(selected_count) +
                       ", invalid_entries=" + std::to_string(invalid_entries));
          const auto c = MakeSelectedOnlyPrefillCase(false, num_heads, selected_count, invalid_entries, sequence_length);
          if (sequence_length <= 8) {
            for (const auto& config : configs) {
              SCOPED_TRACE(std::string("dsa_decode_int8_tc=") + config.decode_tc +
                           ", dsa_decode_int8_tc_tiles_per_split=" + config.tiles_per_split);
              RunDynamicSparseAttentionCase<BFloat16, MLFloat16>(
                  c, DefaultCudaExecutionProvider(), OpTester::ExpectResult::kExpectSuccess, "",
                  DecodeKernelConfigs(config.decode_tc, config.tiles_per_split));
            }
          } else {
            for (const char* prefill_kernel : {"1", "0"}) {
              SCOPED_TRACE(std::string("dsa_prefill_kernel=") + prefill_kernel);
              RunDynamicSparseAttentionCase<BFloat16, MLFloat16>(
                  c, DefaultCudaExecutionProvider(), OpTester::ExpectResult::kExpectSuccess, "",
                  {{kOrtSessionOptionsCudaDsaPrefillKernel, prefill_kernel}});
            }
          }
          if (::testing::Test::HasFailure()) return;
        }
      }
    }
  }
}

// The online softmax of the FP16-cache tensor-core kernels keeps each lane's partial denominator, but its output
// accumulator holds every candidate of the tile. Zero logits and unit values with a valid candidate only at every 32nd
// slot leave most lanes without a valid candidate in a tile, which must not reset the accumulator: the output is 1.
TEST(DynamicSparseAttentionTest, Fp16CacheTensorCoreSparseValidCandidates_CUDA) {
  if (!DefaultCudaExecutionProvider()) GTEST_SKIP() << "CUDA EP not available.";
  if (!CudaHasBF16Support()) GTEST_SKIP() << "CUDA device does not support BFloat16.";
  constexpr int kSelectedCount = 200;
  for (int sequence_length : {1, 8, 9}) {
    for (int num_heads : {8, 24}) {
      SCOPED_TRACE("sequence_length=" + std::to_string(sequence_length) + ", num_heads=" + std::to_string(num_heads));
      auto c = MakeSelectedOnlyPrefillCase(false, num_heads, kSelectedCount, false, sequence_length);
      std::fill(c.query.begin(), c.query.end(), 0.0f);
      std::fill(c.value.begin(), c.value.end(), 1.0f);
      std::fill(c.past_value.begin(), c.past_value.end(), 1.0f);
      std::fill(c.expected_present_value.begin(), c.expected_present_value.end(), 1.0f);
      for (int row = 0; row < c.batch_size * c.sequence_length; ++row) {
        for (int i = 0; i < kSelectedCount; ++i) {
          if (i % 32 != 0) c.selected_indices[row * c.max_selected + i] = -1;
        }
      }
      ComputeSelectedOnlyPrefillExpectedOutput(c, false);
      if (sequence_length <= 8) {
        // One split covers every tile of the row.
        RunDynamicSparseAttentionCase<BFloat16, MLFloat16>(
            c, DefaultCudaExecutionProvider(), OpTester::ExpectResult::kExpectSuccess, "",
            DecodeKernelConfigs("1", "16"));
      } else {
        RunDynamicSparseAttentionCase<BFloat16, MLFloat16>(
            c, DefaultCudaExecutionProvider(), OpTester::ExpectResult::kExpectSuccess, "",
            {{kOrtSessionOptionsCudaDsaPrefillKernel, "1"}});
      }
      if (::testing::Test::HasFailure()) return;
    }
  }
}

// A decode CTA whose Q * key_scale does not fit fp16 evaluates its range of candidates in fp32 and publishes an fp32
// partial for the merge kernel. Multiplying every query by 2^28 and dividing the scale by 2^28 keeps the scores while
// pushing every CTA past fp16, for any number of splits; a second case puts a huge query on a channel whose keys are
// all zero for a single head of every other row, so that only some CTAs take the fp32 path.
TEST(DynamicSparseAttentionTest, Int8DecodeQueryBeyondHalfRange_CUDA) {
  if (!DefaultCudaExecutionProvider()) GTEST_SKIP() << "CUDA EP not available.";
  if (!CudaHasBF16Support()) GTEST_SKIP() << "CUDA device does not support BFloat16.";
  for (const char* tiles_per_split : {"0", "1", "3"}) {
    const auto configs = DecodeKernelConfigs("1", tiles_per_split);
    for (int sequence_length : {1, 3}) {
      for (int num_heads : {8, 12, 32}) {
        for (int selected_count : {1, 65, 509}) {
          SCOPED_TRACE("tiles_per_split=" + std::string(tiles_per_split) +
                       ", sequence_length=" + std::to_string(sequence_length) +
                       ", num_heads=" + std::to_string(num_heads) +
                       ", selected_count=" + std::to_string(selected_count));
          auto c = MakeSelectedOnlyPrefillCase(true, num_heads, selected_count, true, sequence_length);
          for (auto& q : c.query) q *= 0x1p28f;
          c.scale *= 0x1p-28f;
          ComputeSelectedOnlyPrefillExpectedOutput(c, true);
          RunDynamicSparseAttentionCase<BFloat16, int8_t>(c, DefaultCudaExecutionProvider(),
                                                          OpTester::ExpectResult::kExpectSuccess, "", configs);
          if (::testing::Test::HasFailure()) return;
        }
      }
    }

    auto c = MakeSelectedOnlyPrefillCase(true, 24, 509, true, 3);
    const int64_t channels = c.kv_num_heads * c.head_size;
    constexpr int64_t kZeroChannel = 7;
    for (int b = 0; b < c.batch_size; ++b) {
      for (int64_t pos = 0; pos < c.cache_sequence_length; ++pos) {
        const int64_t offset = ((b * c.kv_num_heads) * c.cache_sequence_length + pos) * c.head_size + kZeroChannel;
        c.past_key[offset] = c.expected_present_key[offset] = 0.0f;
      }
    }
    for (int64_t row = 0; row < c.batch_size * c.sequence_length; ++row) {
      c.key[row * channels + kZeroChannel] = 0.0f;
      const int64_t b = row / c.sequence_length;
      const int64_t pos = c.seqlens_k[b] + 1 - c.sequence_length + row % c.sequence_length;
      c.expected_present_key[((b * c.kv_num_heads) * c.cache_sequence_length + pos) * c.head_size + kZeroChannel] =
          0.0f;
      if (row % 2 == 1) c.query[(row * c.num_heads + 5) * c.head_size + kZeroChannel] = 1.0e7f;
    }
    ComputeSelectedOnlyPrefillExpectedOutput(c, true);
    RunDynamicSparseAttentionCase<BFloat16, int8_t>(c, DefaultCudaExecutionProvider(),
                                                    OpTester::ExpectResult::kExpectSuccess, "", configs);
    if (::testing::Test::HasFailure()) return;
  }
}

// Explicit ep.cuda.* entries take precedence over the environment, which is consulted only when no entry is set; an
// invalid value from either source fails kernel construction (with an exception, so those cases are skipped in builds
// without exceptions).
TEST(DynamicSparseAttentionTest, DecodeSessionOptions_CUDA) {
  if (!DefaultCudaExecutionProvider()) GTEST_SKIP() << "CUDA EP not available.";
  if (!CudaHasBF16Support()) GTEST_SKIP() << "CUDA device does not support BFloat16.";
  const auto c = MakeSelectedOnlyPrefillCase(true, 12, 65, true, 3);
  const auto expect_success = OpTester::ExpectResult::kExpectSuccess;
#ifndef ORT_NO_EXCEPTIONS
  const auto expect_failure = OpTester::ExpectResult::kExpectFailure;
#endif

  {
    ScopedEnvironmentVariables env{
        EnvVarMap{{"ORT_DSA_DECODE_INT8_TC", "invalid"}, {"ORT_DSA_DECODE_INT8_TC_TILES_PER_SPLIT", "invalid"}}};
    for (const char* int8_tc : {"0", "1"}) {
      for (const char* tiles_per_split : {"0", "2"}) {
        SCOPED_TRACE(std::string("int8_tc=") + int8_tc + ", tiles_per_split=" + tiles_per_split);
        RunDynamicSparseAttentionCase<BFloat16, int8_t>(c, DefaultCudaExecutionProvider(), expect_success, "",
                                                        DecodeKernelConfigs(int8_tc, tiles_per_split));
      }
    }
#ifndef ORT_NO_EXCEPTIONS
    RunDynamicSparseAttentionCase<BFloat16, int8_t>(c, DefaultCudaExecutionProvider(), expect_failure,
                                                    "(ORT_DSA_DECODE_INT8_TC_TILES_PER_SPLIT)",
                                                    {{kOrtSessionOptionsCudaDsaDecodeInt8Tc, "1"}});
    RunDynamicSparseAttentionCase<BFloat16, int8_t>(c, DefaultCudaExecutionProvider(), expect_failure,
                                                    "(ORT_DSA_DECODE_INT8_TC)",
                                                    {{kOrtSessionOptionsCudaDsaDecodeInt8TcTilesPerSplit, "0"}});
#endif
  }
  for (const char* int8_tc : {"0", "1"}) {
    ScopedEnvironmentVariables env{
        EnvVarMap{{"ORT_DSA_DECODE_INT8_TC", int8_tc}, {"ORT_DSA_DECODE_INT8_TC_TILES_PER_SPLIT", "2"}}};
    RunDynamicSparseAttentionCase<BFloat16, int8_t>(c, DefaultCudaExecutionProvider(), expect_success);
  }
#ifndef ORT_NO_EXCEPTIONS
  // Only the strings "0" and "1" are switch values, not other spellings of the same numbers.
  for (const char* invalid : {"2", "-1", "", "1x", "true", "00", "01", "-0", "000001", "+1", " 1", "1 "}) {
    SCOPED_TRACE(std::string("value='") + invalid + "'");
    RunDynamicSparseAttentionCase<BFloat16, int8_t>(c, DefaultCudaExecutionProvider(), expect_failure,
                                                    kOrtSessionOptionsCudaDsaDecodeInt8Tc,
                                                    {{kOrtSessionOptionsCudaDsaDecodeInt8Tc, invalid}});
  }
  for (const char* invalid : {"01", "-0", "+1"}) {
    SCOPED_TRACE(std::string("environment value='") + invalid + "'");
    ScopedEnvironmentVariables env{EnvVarMap{{"ORT_DSA_DECODE_INT8_TC", invalid}}};
    RunDynamicSparseAttentionCase<BFloat16, int8_t>(c, DefaultCudaExecutionProvider(), expect_failure,
                                                    "ORT_DSA_DECODE_INT8_TC");
  }
  // The tiles-per-split threshold is an integer, not a switch.
  for (const char* invalid : {"-1", "", "1x", "many"}) {
    SCOPED_TRACE(std::string("value='") + invalid + "'");
    RunDynamicSparseAttentionCase<BFloat16, int8_t>(c, DefaultCudaExecutionProvider(), expect_failure,
                                                    kOrtSessionOptionsCudaDsaDecodeInt8TcTilesPerSplit,
                                                    {{kOrtSessionOptionsCudaDsaDecodeInt8TcTilesPerSplit, invalid}});
  }
#endif
}

TEST(DynamicSparseAttentionTest, FloatingCacheGroupedSingleSplitWorkspace_CUDA) {
  for (bool bf16 : {false, true}) {
    auto cuda_ep = DefaultCudaExecutionProvider();
    if (!cuda_ep) GTEST_SKIP() << "CUDA EP not available.";
    auto c = MakeGroupedCacheCase(1, false, true, 128, 4, 1);
    if (bf16) {
      RunDynamicSparseAttentionCase<BFloat16>(c, std::move(cuda_ep));
    } else {
      RunDynamicSparseAttentionCase<MLFloat16>(c, std::move(cuda_ep));
    }
  }
}

TEST(DynamicSparseAttentionTest, Int8CacheGroupedDecode_CUDA) {
  for (int sequence_length : {1, 2, 3, 4}) {
    for (bool auxiliary : {false, true}) {
      SCOPED_TRACE("sequence_length=" + std::to_string(sequence_length) +
                   ", auxiliary=" + std::to_string(auxiliary));
      auto cuda_ep = DefaultCudaExecutionProvider();
      if (!cuda_ep) GTEST_SKIP();
      RunDynamicSparseAttentionCase<BFloat16, int8_t>(
          MakeGroupedCacheCase(sequence_length, auxiliary), std::move(cuda_ep));
    }
  }
}

TEST(DynamicSparseAttentionTest, Int8CacheGroupedDecodeFloat16_CUDA) {
  auto cuda_ep = DefaultCudaExecutionProvider();
  if (!cuda_ep) GTEST_SKIP();
  RunDynamicSparseAttentionCase<MLFloat16, int8_t>(
      MakeGroupedCacheCase(2, false), std::move(cuda_ep));
}

TEST(DynamicSparseAttentionTest, Int8CacheGroupedDecodeVectorStagingChannels_CUDA) {
  for (int sequence_length : {1, 2, 3, 4}) {
    for (bool auxiliary : {false, true}) {
      SCOPED_TRACE("sequence_length=" + std::to_string(sequence_length) +
                   ", auxiliary=" + std::to_string(auxiliary));
      const auto c = MakeGroupedCacheCase(sequence_length, auxiliary, false, 2, 20, 2, true);
      auto cuda_ep = DefaultCudaExecutionProvider();
      if (!cuda_ep) GTEST_SKIP();
      RunDynamicSparseAttentionCase<BFloat16, int8_t>(c, std::move(cuda_ep));
      cuda_ep = DefaultCudaExecutionProvider();
      RunDynamicSparseAttentionCase<MLFloat16, int8_t>(c, std::move(cuda_ep));
    }
  }
}

TEST(DynamicSparseAttentionTest, GroupedMergeActiveSplitBoundaries_CUDA) {
  for (int count : {1, 31, 32, 33, 255, 256, 257, 511}) {
    for (bool auxiliary : {false, true}) {
      SCOPED_TRACE("selected_count=" + std::to_string(count) +
                   ", auxiliary=" + std::to_string(auxiliary));
      auto cuda_ep = DefaultCudaExecutionProvider();
      if (!cuda_ep) GTEST_SKIP();
      RunDynamicSparseAttentionCase<BFloat16, int8_t>(
          MakeGroupedCacheCase(2, auxiliary, false, 2, 20, 2, true, count), std::move(cuda_ep));
    }
  }
}

// ORT_DSA_INT8_VECTOR_STAGING and ORT_DSA_SHARED_SCALE_MERGE are cached in function-local statics, so
// the non-default INT8 grouped-decode staging and the per-channel merge are checked in fresh processes.
TEST(DynamicSparseAttentionTest, Int8CacheGroupedDecodeAlternateSwitchesInFreshProcess_CUDA) {
  if (!DefaultCudaExecutionProvider()) GTEST_SKIP() << "CUDA EP not available.";

  const std::string filter =
      "DynamicSparseAttentionTest.Int8CacheGroupedDecode_CUDA:"
      "DynamicSparseAttentionTest.Int8CacheGroupedDecodeFloat16_CUDA:"
      "DynamicSparseAttentionTest.Int8CacheGroupedDecodeVectorStagingChannels_CUDA:"
      "DynamicSparseAttentionTest.GroupedMergeActiveSplitBoundaries_CUDA:"
      "DynamicSparseAttentionTest.GroupedDecodeRatio12ReferenceParity_CUDA";

  struct Mode {
    const char* vector_staging;
    const char* shared_scale_merge;
  };
  const Mode modes[] = {{"0", "1"}, {"1", "0"}, {"0", "0"}};
  for (const Mode& mode : modes) {
    SCOPED_TRACE(std::string("INT8_VECTOR_STAGING=") + mode.vector_staging +
                 " SHARED_SCALE_MERGE=" + mode.shared_scale_merge);
    ScopedEnvironmentVariables scoped_env_vars{EnvVarMap{
        {"ORT_DSA_INT8_VECTOR_STAGING", mode.vector_staging},
        {"ORT_DSA_SHARED_SCALE_MERGE", mode.shared_scale_merge},
    }};
    ASSERT_EQ(RunGTestFilterInFreshProcess(filter), 0);
  }
}

TEST(DynamicSparseAttentionTest, Int8CacheRejectsNonpositiveOrNonfiniteScales_CUDA) {
  ScopedEnvironmentVariables scoped_env_vars{
      EnvVarMap{{"ORT_DYNAMIC_SPARSE_ATTENTION_STRICT_VALIDATION", "1"}}};
  for (float invalid : {0.0f, -1.0f, std::numeric_limits<float>::infinity(),
                        std::numeric_limits<float>::quiet_NaN()}) {
    auto cuda_ep = DefaultCudaExecutionProvider();
    if (!cuda_ep) GTEST_SKIP();
    auto c = MakeInt8CacheCase();
    c.value_scale[15] = invalid;
    RunDynamicSparseAttentionCase<float, int8_t>(
        c, std::move(cuda_ep), OpTester::ExpectResult::kExpectFailure,
        "INT8 cache scales must be positive and finite");
  }
}

Status ResolveDynamicSparseAttentionGraph(size_t output_count, int64_t query_width = 8,
                                          int64_t num_heads = 1, int64_t kv_num_heads = 1,
                                          bool packed_qkv = false, const char* query_width_symbol = nullptr,
                                          bool* output_width_is_unknown = nullptr,
                                          bool unshaped_past = false,
                                          bool initialize_total_length = false,
                                          bool* present_capacity_is_unknown = nullptr) {
  Model model("dynamic_sparse_attention_shape_inference", true, ModelMetaData(), PathString(),
              IOnnxRuntimeOpSchemaRegistryList(), {{kOnnxDomain, 17}, {kMSDomain, 1}},
              {}, DefaultLoggingManager().DefaultLogger(), ModelOptions(true, true));
  auto& graph = model.MainGraph();

  std::vector<ONNX_NAMESPACE::TypeProto> tensor_types;
  tensor_types.reserve(10);
  auto add_tensor_type = [&](int elem_type, std::initializer_list<int64_t> dims) {
    tensor_types.emplace_back();
    auto* type = &tensor_types.back();
    type->mutable_tensor_type()->set_elem_type(elem_type);
    auto* shape = type->mutable_tensor_type()->mutable_shape();
    for (const int64_t dim : dims) {
      shape->add_dim()->set_dim_value(dim);
    }
    return type;
  };

  auto& empty = graph.GetOrCreateNodeArg("", nullptr);
  auto* query_type = add_tensor_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT16, {1, 1, query_width});
  if (query_width_symbol != nullptr) {
    auto* width_dim = query_type->mutable_tensor_type()->mutable_shape()->mutable_dim(2);
    width_dim->clear_dim_value();
    width_dim->set_dim_param(query_width_symbol);
  }
  auto* past_type = unshaped_past
                        ? add_tensor_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT16, {})
                        : add_tensor_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT16, {1, 1, 2, 8});
  if (unshaped_past) {
    past_type->mutable_tensor_type()->clear_shape();
  }
  std::vector<NodeArg*> inputs{
      &graph.GetOrCreateNodeArg("query", query_type),
      packed_qkv
          ? &empty
          : &graph.GetOrCreateNodeArg(
                "key", add_tensor_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT16, {1, 1, 8})),
      packed_qkv
          ? &empty
          : &graph.GetOrCreateNodeArg(
                "value", add_tensor_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT16, {1, 1, 8})),
      &graph.GetOrCreateNodeArg("past_key", past_type),
      &graph.GetOrCreateNodeArg("past_value", past_type),
      &empty,
      &empty,
      &graph.GetOrCreateNodeArg("selected_indices",
                                add_tensor_type(ONNX_NAMESPACE::TensorProto_DataType_INT32, {1, 1})),
      &graph.GetOrCreateNodeArg("selected_counts",
                                add_tensor_type(ONNX_NAMESPACE::TensorProto_DataType_INT32, {1})),
      &graph.GetOrCreateNodeArg("seqlens_k",
                                add_tensor_type(ONNX_NAMESPACE::TensorProto_DataType_INT32, {1})),
      &graph.GetOrCreateNodeArg("total_sequence_length",
                                add_tensor_type(ONNX_NAMESPACE::TensorProto_DataType_INT32, {}))};

  std::vector<NodeArg*> outputs;
  outputs.reserve(output_count);
  outputs.push_back(&graph.GetOrCreateNodeArg("output", nullptr));
  if (output_count > 1) {
    outputs.push_back(&graph.GetOrCreateNodeArg("present_key", nullptr));
  }
  if (output_count > 2) {
    outputs.push_back(&graph.GetOrCreateNodeArg("present_value", nullptr));
  }

  auto& node = graph.AddNode("dynamic_sparse_attention", "DynamicSparseAttention", "",
                             inputs, outputs, nullptr, kMSDomain);
  node.AddAttribute("num_heads", num_heads);
  node.AddAttribute("kv_num_heads", kv_num_heads);
  if (initialize_total_length) {
    ONNX_NAMESPACE::TensorProto total_length;
    total_length.set_name("total_sequence_length");
    total_length.set_data_type(ONNX_NAMESPACE::TensorProto_DataType_INT32);
    total_length.add_int32_data(2);
    graph.AddInitializedTensor(total_length);
  }
  auto status = graph.Resolve();
  if (status.IsOK() && output_width_is_unknown != nullptr) {
    const auto& width_dim = outputs[0]->Shape()->dim(2);
    *output_width_is_unknown = !width_dim.has_dim_value() && !width_dim.has_dim_param();
  }
  if (status.IsOK() && present_capacity_is_unknown != nullptr) {
    const auto& capacity_dim = outputs[1]->Shape()->dim(2);
    *present_capacity_is_unknown = !capacity_dim.has_dim_value() && !capacity_dim.has_dim_param();
  }
  return status;
}
#endif

}  // namespace
#endif  // defined(USE_CUDA) || defined(USE_WEBGPU)

#ifdef USE_CUDA

TEST(DynamicSparseAttentionTest, ShapeInferenceSupportsOptionalCacheOutputs_CUDA) {
  ASSERT_STATUS_OK(ResolveDynamicSparseAttentionGraph(1));
  ASSERT_STATUS_OK(ResolveDynamicSparseAttentionGraph(2));
}

TEST(DynamicSparseAttentionTest, ShapeInferenceDoesNotCopyPackedSymbolicWidth_CUDA) {
  bool output_width_is_unknown = false;
  ASSERT_STATUS_OK(ResolveDynamicSparseAttentionGraph(1, 8, 4, 2, true, "packed_width",
                                                      &output_width_is_unknown));
  EXPECT_TRUE(output_width_is_unknown);
}

TEST(DynamicSparseAttentionTest, ShapeInferenceLeavesUnshapedPastCapacityUnknown_CUDA) {
  bool present_capacity_is_unknown = false;
  ASSERT_STATUS_OK(ResolveDynamicSparseAttentionGraph(3, 8, 1, 1, false, nullptr, nullptr,
                                                      true, true, &present_capacity_is_unknown));
  EXPECT_TRUE(present_capacity_is_unknown);
}

#ifndef ORT_NO_EXCEPTIONS
TEST(DynamicSparseAttentionTest, ShapeInferenceRejectsNonDivisibleSeparateQueryWidth_CUDA) {
  const auto status = ResolveDynamicSparseAttentionGraph(3, 9, 2);
  ASSERT_FALSE(status.IsOK());
  EXPECT_NE(status.ErrorMessage().find("Query hidden size must be divisible"), std::string::npos);
}

TEST(DynamicSparseAttentionTest, ShapeInferenceRejectsHeadCountsOutsideKernelBounds_CUDA) {
  const auto num_heads_status =
      ResolveDynamicSparseAttentionGraph(3, 8, std::numeric_limits<int64_t>::max(), 1);
  ASSERT_FALSE(num_heads_status.IsOK());
  EXPECT_NE(num_heads_status.ErrorMessage().find("num_heads must be a positive int"), std::string::npos);

  const auto kv_num_heads_status =
      ResolveDynamicSparseAttentionGraph(3, 8, 2, std::numeric_limits<int64_t>::max());
  ASSERT_FALSE(kv_num_heads_status.IsOK());
  EXPECT_NE(kv_num_heads_status.ErrorMessage().find("kv_num_heads must be positive"), std::string::npos);
}
#endif

TEST(DynamicSparseAttentionTest, SelectedOnlyMainVariableCountsGqaAndCacheAppend_CUDA) {
  auto cuda_ep = DefaultCudaExecutionProvider();
  if (!cuda_ep) {
    GTEST_SKIP() << "CUDA EP not available.";
  }

  DynamicSparseAttentionCase c;
  c.sequence_length = 2;
  c.num_heads = 2;
  c.cache_sequence_length = 3;
  c.max_selected = 3;
  c.total_sequence_length = 3;

  c.query.assign(2 * 2 * 8, 0.0f);
  c.key.assign(2 * 8, 0.0f);
  c.value.insert(c.value.end(), 8, 3.0f);
  c.value.insert(c.value.end(), 8, 5.0f);
  c.past_key.assign(3 * 8, 0.0f);
  c.past_value.assign(3 * 8, 0.0f);
  std::fill_n(c.past_value.begin(), 8, 1.0f);
  c.selected_indices = {0, -1, -1,
                        0, 2, -1};
  c.selected_counts = {1, 2};
  c.seqlens_k = {2};

  c.expected_output.insert(c.expected_output.end(), 2 * 8, 1.0f);
  c.expected_output.insert(c.expected_output.end(), 2 * 8, 3.0f);
  c.expected_present_key.assign(3 * 8, 0.0f);
  c.expected_present_value.insert(c.expected_present_value.end(), 8, 1.0f);
  c.expected_present_value.insert(c.expected_present_value.end(), 8, 3.0f);
  c.expected_present_value.insert(c.expected_present_value.end(), 8, 5.0f);

  RunDynamicSparseAttentionCase(c, std::move(cuda_ep));
}

TEST(DynamicSparseAttentionTest, ValidationStatusReportsCommittedCursor_CUDA) {
  auto cuda_ep = DefaultCudaExecutionProvider();
  if (!cuda_ep) {
    GTEST_SKIP() << "CUDA EP not available.";
  }

  auto c = MakeSingleTokenSelectedOnlyCase();
  c.cache_sequence_length = 2;
  c.total_sequence_length = 2;
  c.past_key.assign(16, 0.0f);
  c.past_value.assign(16, 0.0f);
  c.key.assign(8, 0.0f);
  c.value.assign(8, 0.0f);
  c.expected_present_key.assign(16, 0.0f);
  c.expected_present_value.assign(16, 0.0f);
  c.committed_length = 0;
  c.expected_validation_status = 0;
  RunDynamicSparseAttentionCase(c, std::move(cuda_ep));

  cuda_ep = DefaultCudaExecutionProvider();
  ASSERT_NE(cuda_ep, nullptr);
  c.committed_length = 1;
  c.expected_validation_status = 9;
  RunDynamicSparseAttentionCase(c, std::move(cuda_ep));
}

TEST(DynamicSparseAttentionTest, LocalPlusSelectedAuxiliaryJointSoftmaxSinkSharedKv_CUDA) {
  auto cuda_ep = DefaultCudaExecutionProvider();
  if (!cuda_ep) {
    GTEST_SKIP() << "CUDA EP not available.";
  }

  DynamicSparseAttentionCase c;
  c.attention_mode = "local_plus_selected";
  c.selected_kv_source = "auxiliary";
  c.local_window_size = 1;
  c.auxiliary_kv_shared = 1;
  c.auxiliary_sequence_length = 2;

  c.query.assign(8, 0.0f);
  c.key.assign(8, 0.0f);
  c.value.assign(8, 2.0f);
  c.past_key.assign(8, 0.0f);
  c.past_value.assign(8, 0.0f);
  c.auxiliary_key.insert(c.auxiliary_key.end(), 8, 4.0f);
  c.auxiliary_key.insert(c.auxiliary_key.end(), 8, 8.0f);
  c.selected_indices = {1};
  c.selected_counts = {1};
  c.seqlens_k = {0};
  c.head_sink = {0.0f};

  // Q is zero, so the local, selected auxiliary, and sink logits are all zero.
  // They share one denominator: (2 + 8 + 0) / 3.
  c.expected_output.assign(8, 10.0f / 3.0f);
  c.expected_present_key = c.key;
  c.expected_present_value = c.value;

  RunDynamicSparseAttentionCase(c, std::move(cuda_ep));
}

TEST(DynamicSparseAttentionTest, LocalPlusSelectedDistinctAuxiliaryValue_CUDA) {
  auto cuda_ep = DefaultCudaExecutionProvider();
  if (!cuda_ep) {
    GTEST_SKIP() << "CUDA EP not available.";
  }

  DynamicSparseAttentionCase c;
  c.attention_mode = "local_plus_selected";
  c.selected_kv_source = "auxiliary";
  c.local_window_size = 1;
  c.auxiliary_sequence_length = 1;
  c.query.assign(8, 0.0f);
  c.key.assign(8, 0.0f);
  c.value.assign(8, 2.0f);
  c.past_key.assign(8, 0.0f);
  c.past_value.assign(8, 0.0f);
  c.auxiliary_key.assign(8, 0.0f);
  c.auxiliary_value.assign(8, 7.0f);
  c.selected_indices = {0};
  c.selected_counts = {1};
  c.seqlens_k = {0};
  c.expected_output.assign(8, 4.5f);
  c.expected_present_key = c.key;
  c.expected_present_value = c.value;

  RunDynamicSparseAttentionCase(c, std::move(cuda_ep));
}

TEST(DynamicSparseAttentionTest, SelectedOnlyNoPastPrefill_CUDA) {
  auto cuda_ep = DefaultCudaExecutionProvider();
  if (!cuda_ep) {
    GTEST_SKIP() << "CUDA EP not available.";
  }

  auto c = MakeSingleTokenSelectedValueCase(6.0f);
  c.has_past = false;
  c.past_key.clear();
  c.past_value.clear();
  RunDynamicSparseAttentionCase(c, std::move(cuda_ep));

  RunDynamicSparseAttentionCase<BFloat16>(c, DefaultCudaExecutionProvider());

  // FP16 Q/K infer FP16 present caches even when the attention output is BF16.
  c.output_abs_tolerance = 0.0f;
  c.output_rel_tolerance = 0.0f;
  c.key.assign(8, 1.0009765625f);
  c.expected_present_key = c.key;
  RunDynamicSparseAttentionCase<BFloat16, MLFloat16, MLFloat16>(c, DefaultCudaExecutionProvider());

  c.value.assign(8, 6.00390625f);
  c.expected_present_value = c.value;
  c.expected_output = c.value;
  RunDynamicSparseAttentionCase<BFloat16, MLFloat16, MLFloat16, MLFloat16>(c, DefaultCudaExecutionProvider());

  c.packed_qkv = true;
  c.query.insert(c.query.end(), c.key.begin(), c.key.end());
  c.query.insert(c.query.end(), c.value.begin(), c.value.end());
  RunDynamicSparseAttentionCase<BFloat16, MLFloat16, MLFloat16, MLFloat16>(c, DefaultCudaExecutionProvider());
}

TEST(DynamicSparseAttentionTest, SelectedOnlyEmptySetProducesZeroAndAppendsCache_CUDA) {
  auto cuda_ep = DefaultCudaExecutionProvider();
  if (!cuda_ep) {
    GTEST_SKIP() << "CUDA EP not available.";
  }

  RunDynamicSparseAttentionCase(MakeSingleTokenSelectedOnlyCase(), std::move(cuda_ep));
}

TEST(DynamicSparseAttentionTest, PackedQkvSelectedOnlyGqa_CUDA) {
  auto cuda_ep = DefaultCudaExecutionProvider();
  if (!cuda_ep) {
    GTEST_SKIP() << "CUDA EP not available.";
  }

  DynamicSparseAttentionCase c;
  c.packed_qkv = true;
  c.num_heads = 2;
  c.query.assign(2 * 8, 0.0f);             // Q
  c.query.insert(c.query.end(), 8, 0.0f);  // K
  c.query.insert(c.query.end(), 8, 6.0f);  // V
  c.past_key.assign(8, 0.0f);
  c.past_value.assign(8, 0.0f);
  c.selected_indices = {0};
  c.selected_counts = {1};
  c.seqlens_k = {0};
  c.expected_output.assign(2 * 8, 6.0f);
  c.expected_present_key.assign(8, 0.0f);
  c.expected_present_value.assign(8, 6.0f);

  RunDynamicSparseAttentionCase(c, std::move(cuda_ep));
}

TEST(DynamicSparseAttentionTest, SelectedOnlyFloat32_CUDA) {
  auto cuda_ep = DefaultCudaExecutionProvider();
  if (!cuda_ep) {
    GTEST_SKIP() << "CUDA EP not available.";
  }

  RunDynamicSparseAttentionCase<float>(
      MakeSingleTokenSelectedValueCase(), std::move(cuda_ep));
}

TEST(DynamicSparseAttentionTest, FiniteLowestLogitRemainsValid_CUDA) {
  for (const int64_t candidate_capacity : {int64_t{1}, int64_t{257}}) {
    auto cuda_ep = DefaultCudaExecutionProvider();
    if (!cuda_ep) {
      GTEST_SKIP() << "CUDA EP not available.";
    }

    DynamicSparseAttentionCase c;
    c.cache_sequence_length = 1;
    c.max_selected = candidate_capacity;
    c.total_sequence_length = 1;
    c.query.assign(8, 0.0f);
    c.query[0] = 1.0f;
    c.key.assign(8, 0.0f);
    c.key[0] = -std::numeric_limits<float>::max();
    c.value.assign(8, 3.0f);
    c.past_key.assign(8, 0.0f);
    c.past_value.assign(8, 0.0f);
    c.selected_indices.assign(candidate_capacity, -1);
    c.selected_indices.back() = 0;
    c.selected_counts = {static_cast<int32_t>(candidate_capacity)};
    c.seqlens_k = {0};
    c.expected_output.assign(8, 3.0f);
    c.expected_present_key = c.key;
    c.expected_present_value = c.value;

    SCOPED_TRACE(candidate_capacity == 1 ? "fused" : "split");
    RunDynamicSparseAttentionCase<float>(c, std::move(cuda_ep));
  }
}

TEST(DynamicSparseAttentionTest, ZeroWeightCandidatePreservesNonFiniteValue_CUDA) {
  for (const int64_t candidate_capacity : {int64_t{2}, int64_t{257}}) {
    auto cuda_ep = DefaultCudaExecutionProvider();
    if (!cuda_ep) {
      GTEST_SKIP() << "CUDA EP not available.";
    }

    DynamicSparseAttentionCase c;
    c.cache_sequence_length = 2;
    c.max_selected = candidate_capacity;
    c.total_sequence_length = 2;
    c.query.assign(8, 0.0f);
    c.query[0] = 1.0f;
    c.key.assign(8, 0.0f);
    c.key[0] = -200.0f;
    c.value.assign(8, std::numeric_limits<float>::infinity());
    c.past_key.assign(16, 0.0f);
    c.past_value.assign(16, 0.0f);
    std::fill_n(c.past_value.begin(), 8, 1.0f);
    c.selected_indices.assign(candidate_capacity, -1);
    c.selected_indices[0] = 0;
    c.selected_indices[1] = 1;
    c.selected_counts = {static_cast<int32_t>(candidate_capacity)};
    c.seqlens_k = {1};
    // Preserve the reference FP32 arithmetic: exp(-200) underflows, so the valid candidate contributes 0 * Inf.
    c.expected_output.assign(8, std::numeric_limits<float>::quiet_NaN());
    c.expected_present_key = c.past_key;
    c.expected_present_key[8] = -200.0f;
    c.expected_present_value = c.past_value;
    std::fill(c.expected_present_value.begin() + 8, c.expected_present_value.end(),
              std::numeric_limits<float>::infinity());

    SCOPED_TRACE(candidate_capacity == 2 ? "fused" : "split");
    RunDynamicSparseAttentionCase<float>(c, std::move(cuda_ep));
  }
}

TEST(DynamicSparseAttentionTest, SelectedOnlyLargeDecodeSet_CUDA) {
  auto cuda_ep = DefaultCudaExecutionProvider();
  if (!cuda_ep) {
    GTEST_SKIP() << "CUDA EP not available.";
  }

  constexpr int64_t cache_sequence_length = 257;
  constexpr int64_t head_size = 64;
  DynamicSparseAttentionCase c;
  c.head_size = head_size;
  c.cache_sequence_length = cache_sequence_length;
  c.max_selected = cache_sequence_length;
  c.total_sequence_length = cache_sequence_length;
  c.query.assign(head_size, 0.0f);
  c.key.assign(head_size, 0.0f);
  c.value.assign(head_size, static_cast<float>(cache_sequence_length));
  c.past_key.assign(cache_sequence_length * head_size, 0.0f);
  c.past_value.resize(cache_sequence_length * head_size);
  c.selected_indices.resize(cache_sequence_length);
  for (int32_t index = 0; index < cache_sequence_length; ++index) {
    c.selected_indices[index] = index;
    std::fill_n(c.past_value.begin() + static_cast<int64_t>(index) * head_size,
                head_size, static_cast<float>(index + 1));
  }
  c.selected_counts = {static_cast<int32_t>(cache_sequence_length)};
  c.seqlens_k = {static_cast<int32_t>(cache_sequence_length - 1)};
  c.expected_output.assign(head_size, 129.0f);
  c.expected_present_key = c.past_key;
  c.expected_present_value = c.past_value;

  RunDynamicSparseAttentionCase<float>(c, std::move(cuda_ep));
}

TEST(DynamicSparseAttentionTest, LocalPlusSelectedLargeDecodeSet_CUDA) {
  auto cuda_ep = DefaultCudaExecutionProvider();
  if (!cuda_ep) {
    GTEST_SKIP() << "CUDA EP not available.";
  }

  constexpr int64_t candidate_count = 513;
  constexpr int64_t head_size = 64;
  DynamicSparseAttentionCase c;
  c.batch_size = 2;
  c.attention_mode = "local_plus_selected";
  c.selected_kv_source = "auxiliary";
  c.local_window_size = candidate_count;
  c.head_size = head_size;
  c.cache_sequence_length = candidate_count;
  c.auxiliary_sequence_length = candidate_count;
  c.max_selected = candidate_count;
  c.total_sequence_length = candidate_count;
  c.query.assign(2 * head_size, 0.0f);
  c.key.assign(2 * head_size, 0.0f);
  c.value.assign(head_size, 2.0f);
  c.value.insert(c.value.end(), head_size, 3.0f);
  c.past_key.assign(2 * candidate_count * head_size, 0.0f);
  c.past_value.assign(candidate_count * head_size, 2.0f);
  c.past_value.insert(c.past_value.end(), candidate_count * head_size, 3.0f);
  c.auxiliary_key.assign(2 * candidate_count * head_size, 0.0f);
  c.auxiliary_value.assign(candidate_count * head_size, 6.0f);
  c.auxiliary_value.insert(c.auxiliary_value.end(), candidate_count * head_size, 9.0f);
  c.selected_indices.resize(2 * candidate_count);
  std::iota(c.selected_indices.begin(), c.selected_indices.begin() + candidate_count, 0);
  std::iota(c.selected_indices.begin() + candidate_count, c.selected_indices.end(), 0);
  c.selected_counts = {static_cast<int32_t>(candidate_count),
                       static_cast<int32_t>(candidate_count)};
  c.seqlens_k = {static_cast<int32_t>(candidate_count - 1),
                 static_cast<int32_t>(candidate_count - 1)};
  c.expected_output.assign(head_size, 4.0f);
  c.expected_output.insert(c.expected_output.end(), head_size, 6.0f);
  c.expected_present_key = c.past_key;
  c.expected_present_value = c.past_value;

  RunDynamicSparseAttentionCase(c, std::move(cuda_ep));
}

TEST(DynamicSparseAttentionTest, MultiBatchGqaMainAndAuxiliaryReads_CUDA) {
  auto cuda_ep = DefaultCudaExecutionProvider();
  if (!cuda_ep) {
    GTEST_SKIP() << "CUDA EP not available.";
  }

  constexpr int64_t head_size = 8;
  constexpr int64_t cache_capacity = 3;
  DynamicSparseAttentionCase c;
  c.batch_size = 2;
  c.num_heads = 4;
  c.kv_num_heads = 2;
  c.attention_mode = "local_plus_selected";
  c.selected_kv_source = "auxiliary";
  c.local_window_size = 1;
  c.head_size = head_size;
  c.cache_sequence_length = cache_capacity;
  c.auxiliary_sequence_length = cache_capacity;
  c.max_selected = 1;
  c.total_sequence_length = cache_capacity;
  c.query.assign(c.batch_size * c.num_heads * head_size, 0.0f);
  c.key.resize(c.batch_size * c.kv_num_heads * head_size);
  c.value.resize(c.batch_size * c.kv_num_heads * head_size);
  for (int64_t batch = 0; batch < c.batch_size; ++batch) {
    for (int64_t kv_head = 0; kv_head < c.kv_num_heads; ++kv_head) {
      const int64_t offset = (batch * c.kv_num_heads + kv_head) * head_size;
      std::fill_n(c.key.begin() + offset, head_size, static_cast<float>(100 + 10 * batch + kv_head));
      std::fill_n(c.value.begin() + offset, head_size, static_cast<float>(10 + 20 * batch + 10 * kv_head));
    }
  }

  const size_t cache_elements = c.batch_size * c.kv_num_heads * cache_capacity * head_size;
  c.past_key.resize(cache_elements);
  c.past_value.resize(cache_elements);
  std::iota(c.past_key.begin(), c.past_key.end(), 1.0f);
  std::iota(c.past_value.begin(), c.past_value.end(), 1001.0f);
  c.auxiliary_key.assign(cache_elements, 0.0f);
  c.auxiliary_value.resize(cache_elements);
  for (int64_t batch = 0; batch < c.batch_size; ++batch) {
    for (int64_t kv_head = 0; kv_head < c.kv_num_heads; ++kv_head) {
      for (int64_t position = 0; position < cache_capacity; ++position) {
        const int64_t offset =
            ((batch * c.kv_num_heads + kv_head) * cache_capacity + position) * head_size;
        const float value = static_cast<float>(2 + 4 * batch + 2 * kv_head + position);
        std::fill_n(c.auxiliary_value.begin() + offset, head_size, value);
      }
    }
  }
  c.selected_indices = {0, 1};
  c.selected_counts = {1, 1};
  c.seqlens_k = {1, 2};

  c.expected_output.reserve(c.batch_size * c.num_heads * head_size);
  for (int64_t batch = 0; batch < c.batch_size; ++batch) {
    for (int64_t query_head = 0; query_head < c.num_heads; ++query_head) {
      const int64_t kv_head = query_head / (c.num_heads / c.kv_num_heads);
      const float main_value = static_cast<float>(10 + 20 * batch + 10 * kv_head);
      const float auxiliary_value = static_cast<float>(2 + 4 * batch + 2 * kv_head + batch);
      c.expected_output.insert(c.expected_output.end(), head_size, (main_value + auxiliary_value) / 2.0f);
    }
  }
  c.expected_present_key = c.past_key;
  c.expected_present_value = c.past_value;
  for (int64_t batch = 0; batch < c.batch_size; ++batch) {
    for (int64_t kv_head = 0; kv_head < c.kv_num_heads; ++kv_head) {
      const int64_t input_offset = (batch * c.kv_num_heads + kv_head) * head_size;
      const int64_t cache_offset =
          ((batch * c.kv_num_heads + kv_head) * cache_capacity + c.seqlens_k[batch]) * head_size;
      std::copy_n(c.key.begin() + input_offset, head_size, c.expected_present_key.begin() + cache_offset);
      std::copy_n(c.value.begin() + input_offset, head_size, c.expected_present_value.begin() + cache_offset);
    }
  }

  RunDynamicSparseAttentionCase<float>(c, std::move(cuda_ep));
}

TEST(DynamicSparseAttentionTest, SplitSoftmaxRescalesDistinctMaxima_CUDA) {
  auto cuda_ep = DefaultCudaExecutionProvider();
  if (!cuda_ep) {
    GTEST_SKIP() << "CUDA EP not available.";
  }

  constexpr int64_t candidate_count = 257;
  constexpr int64_t head_size = 64;
  DynamicSparseAttentionCase c;
  c.head_size = head_size;
  c.cache_sequence_length = candidate_count;
  c.max_selected = candidate_count;
  c.total_sequence_length = candidate_count;
  c.query.assign(head_size, 0.0f);
  c.query[0] = 1.0f;
  c.key.assign(head_size, 0.0f);
  c.key[0] = std::log(256.0f);
  c.value.assign(head_size, 10.0f);
  c.past_key.assign(candidate_count * head_size, 0.0f);
  c.past_value.assign(candidate_count * head_size, 0.0f);
  c.selected_indices.resize(candidate_count);
  std::iota(c.selected_indices.begin(), c.selected_indices.end(), 0);
  c.selected_counts = {static_cast<int32_t>(candidate_count)};
  c.seqlens_k = {static_cast<int32_t>(candidate_count - 1)};
  c.head_sink = {std::log(256.0f)};
  c.expected_output.assign(head_size, 10.0f / 3.0f);
  c.expected_present_key = c.past_key;
  c.expected_present_key[(candidate_count - 1) * head_size] = c.key[0];
  c.expected_present_value = c.past_value;
  std::fill_n(c.expected_present_value.begin() + (candidate_count - 1) * head_size,
              head_size, 10.0f);

  RunDynamicSparseAttentionCase<float>(c, std::move(cuda_ep));
}

TEST(DynamicSparseAttentionTest, SplitPathModelShapeFloat16_CUDA) {
  auto cuda_ep = DefaultCudaExecutionProvider();
  if (!cuda_ep) {
    GTEST_SKIP() << "CUDA EP not available.";
  }

  constexpr int64_t candidate_count = 2048;
  constexpr int64_t head_size = 256;
  DynamicSparseAttentionCase c;
  c.num_heads = 2;
  c.head_size = head_size;
  c.cache_sequence_length = candidate_count;
  c.max_selected = candidate_count;
  c.total_sequence_length = candidate_count;
  c.query.assign(c.num_heads * head_size, 0.0f);
  c.key.assign(head_size, 0.0f);
  c.value.assign(head_size, 3.0f);
  c.past_key.assign(candidate_count * head_size, 0.0f);
  c.past_value.assign(candidate_count * head_size, 3.0f);
  c.selected_indices.resize(candidate_count);
  std::iota(c.selected_indices.begin(), c.selected_indices.end(), 0);
  c.selected_counts = {static_cast<int32_t>(candidate_count)};
  c.seqlens_k = {static_cast<int32_t>(candidate_count - 1)};
  c.expected_output.assign(c.num_heads * head_size, 3.0f);
  c.expected_present_key = c.past_key;
  c.expected_present_value = c.past_value;

  RunDynamicSparseAttentionCase(c, std::move(cuda_ep));
}

TEST(DynamicSparseAttentionTest, SplitPathStreamsMultipleTiles_CUDA) {
  auto cuda_ep = DefaultCudaExecutionProvider();
  if (!cuda_ep) {
    GTEST_SKIP() << "CUDA EP not available.";
  }

  constexpr int64_t candidate_count = 2049;
  DynamicSparseAttentionCase c;
  c.sequence_length = 2;
  c.num_heads = 64;
  c.cache_sequence_length = candidate_count;
  c.max_selected = candidate_count;
  c.total_sequence_length = candidate_count;
  c.query.assign(c.sequence_length * c.num_heads * c.head_size, 0.0f);
  for (int64_t row = 0; row < c.sequence_length; ++row) {
    for (int64_t head = 0; head < c.num_heads; ++head) {
      c.query[(row * c.num_heads + head) * c.head_size] = 1.0f;
    }
  }
  c.key.assign(c.sequence_length * c.head_size, 0.0f);
  c.key[c.head_size] = std::log(2048.0f);
  c.value.assign(c.head_size, 1.0f);
  c.value.insert(c.value.end(), c.head_size, 3.0f);
  c.past_key.assign(candidate_count * c.head_size, 0.0f);
  c.past_value.assign(candidate_count * c.head_size, 1.0f);
  c.selected_indices.resize(2 * candidate_count);
  std::iota(c.selected_indices.begin(), c.selected_indices.begin() + candidate_count - 1, 0);
  c.selected_indices[candidate_count - 1] = -1;
  std::iota(c.selected_indices.begin() + candidate_count, c.selected_indices.end(), 0);
  c.selected_counts = {static_cast<int32_t>(candidate_count - 1),
                       static_cast<int32_t>(candidate_count)};
  c.seqlens_k = {static_cast<int32_t>(candidate_count - 1)};
  c.expected_output.assign(c.num_heads * c.head_size, 1.0f);
  c.expected_output.insert(c.expected_output.end(), c.num_heads * c.head_size, 2.0f);
  c.expected_present_key = c.past_key;
  c.expected_present_key[(candidate_count - 1) * c.head_size] = c.key[c.head_size];
  c.expected_present_value = c.past_value;
  std::fill_n(c.expected_present_value.begin() + (candidate_count - 1) * c.head_size,
              c.head_size, 3.0f);

  RunDynamicSparseAttentionCase<float>(c, std::move(cuda_ep));
}

TEST(DynamicSparseAttentionTest, SplitPathPrefillStreamsWithoutWorkspace_CUDA) {
  auto cuda_ep = DefaultCudaExecutionProvider();
  if (!cuda_ep) {
    GTEST_SKIP() << "CUDA EP not available.";
  }

  constexpr int64_t candidate_count = 513;
  DynamicSparseAttentionCase c;
  c.sequence_length = 32;
  c.num_heads = 64;
  c.cache_sequence_length = candidate_count;
  c.max_selected = candidate_count;
  c.total_sequence_length = candidate_count;
  c.query.assign(c.sequence_length * c.num_heads * c.head_size, 0.0f);
  for (int64_t row = 0; row < c.sequence_length; ++row) {
    for (int64_t head = 0; head < c.num_heads; ++head) {
      c.query[(row * c.num_heads + head) * c.head_size] = 1.0f;
    }
  }
  c.key.assign(c.sequence_length * c.head_size, 0.0f);
  c.key[(c.sequence_length - 1) * c.head_size] = std::log(512.0f);
  c.value.assign(c.sequence_length * c.head_size, 1.0f);
  std::fill_n(c.value.end() - c.head_size, c.head_size, 3.0f);
  c.past_key.assign(candidate_count * c.head_size, 0.0f);
  c.past_value.assign(candidate_count * c.head_size, 1.0f);
  c.selected_indices.reserve(c.sequence_length * candidate_count);
  c.selected_counts.reserve(c.sequence_length);
  for (int32_t row = 0; row < c.sequence_length; ++row) {
    const int32_t count =
        static_cast<int32_t>(candidate_count - c.sequence_length + row + 1);
    for (int32_t index = 0; index < count; ++index) {
      c.selected_indices.push_back(index);
    }
    c.selected_indices.insert(
        c.selected_indices.end(), candidate_count - count, -1);
    c.selected_counts.push_back(count);
  }
  c.seqlens_k = {static_cast<int32_t>(candidate_count - 1)};
  c.head_sink.assign(c.num_heads, std::log(512.0f));
  c.expected_output.reserve(c.sequence_length * c.num_heads * c.head_size);
  for (int64_t row = 0; row < c.sequence_length; ++row) {
    const float count = static_cast<float>(candidate_count - c.sequence_length + row + 1);
    const float expected = row == c.sequence_length - 1
                               ? 4.0f / 3.0f
                               : count / (count + 512.0f);
    c.expected_output.insert(
        c.expected_output.end(), c.num_heads * c.head_size, expected);
  }
  c.expected_present_key = c.past_key;
  c.expected_present_key[(candidate_count - 1) * c.head_size] =
      c.key[(c.sequence_length - 1) * c.head_size];
  c.expected_present_value = c.past_value;
  std::fill_n(c.expected_present_value.end() - c.head_size, c.head_size, 3.0f);

  RunDynamicSparseAttentionCase<float>(c, std::move(cuda_ep));
}

TEST(DynamicSparseAttentionTest, SelectedOnlyBFloat16_CUDA) {
  auto cuda_ep = DefaultCudaExecutionProvider();
  if (!cuda_ep) {
    GTEST_SKIP() << "CUDA EP not available.";
  }
  if (!CudaHasBF16Support()) {
    GTEST_SKIP() << "CUDA device does not support BFloat16.";
  }

  RunDynamicSparseAttentionCase<BFloat16>(
      MakeSingleTokenSelectedValueCase(), std::move(cuda_ep));
}

TEST(DynamicSparseAttentionTest, SelectedOnlyFp16CacheBFloat16_CUDA) {
  auto cuda_ep = DefaultCudaExecutionProvider();
  if (!cuda_ep) {
    GTEST_SKIP() << "CUDA EP not available.";
  }
  if (!CudaHasBF16Support()) {
    GTEST_SKIP() << "CUDA device does not support BFloat16.";
  }

  // Test BFloat16 query/key/value, MLFloat16 query/key, and MLFloat16 query/key/value with MLFloat16 KV cache.
  RunDynamicSparseAttentionCase<BFloat16, MLFloat16>(
      MakeSingleTokenSelectedValueCase(), std::move(cuda_ep));
  RunDynamicSparseAttentionCase<BFloat16, MLFloat16, MLFloat16>(
      MakeSingleTokenSelectedValueCase(), DefaultCudaExecutionProvider());
  RunDynamicSparseAttentionCase<BFloat16, MLFloat16, MLFloat16, MLFloat16>(
      MakeSingleTokenSelectedValueCase(), DefaultCudaExecutionProvider());
}

TEST(DynamicSparseAttentionTest, SelectedOnlyPrefillBFloat16_CUDA) {
  auto cuda_ep_check = DefaultCudaExecutionProvider();
  if (!cuda_ep_check) {
    GTEST_SKIP() << "CUDA EP not available.";
  }
  if (!CudaHasBF16Support()) {
    GTEST_SKIP() << "CUDA device does not support BFloat16.";
  }

  constexpr int64_t sequence_length = 80;
  constexpr int64_t num_heads = 6;
  constexpr int64_t kv_num_heads = 2;
  constexpr int64_t group_size = num_heads / kv_num_heads;
  constexpr int64_t head_size = 256;
  constexpr int64_t max_selected = 72;

  DynamicSparseAttentionCase c;
  c.sequence_length = sequence_length;
  c.num_heads = num_heads;
  c.kv_num_heads = kv_num_heads;
  c.head_size = head_size;
  c.cache_sequence_length = sequence_length;
  c.max_selected = max_selected;
  c.total_sequence_length = sequence_length;
  c.scale = 0.0625f;
  c.query.resize(sequence_length * num_heads * head_size);
  c.key.resize(sequence_length * kv_num_heads * head_size);
  c.value.resize(sequence_length * kv_num_heads * head_size);
  c.past_key.assign(sequence_length * kv_num_heads * head_size, 0.0f);
  c.past_value.assign(sequence_length * kv_num_heads * head_size, 0.0f);
  c.selected_indices.assign(sequence_length * max_selected, -1);
  c.selected_counts.resize(sequence_length);
  c.seqlens_k = {static_cast<int32_t>(sequence_length - 1)};
  c.expected_output.assign(sequence_length * num_heads * head_size, 0.0f);

  auto round_bf16 = [](float x) -> float {
    return BFloat16(x).ToFloat();
  };

  for (int64_t s = 0; s < sequence_length; ++s) {
    for (int64_t h = 0; h < num_heads; ++h) {
      for (int64_t d = 0; d < head_size; ++d) {
        const float q_val = 0.125f * static_cast<float>(((s * 13 + h * 7 + d * 3) % 9) - 4);
        c.query[(s * num_heads + h) * head_size + d] = round_bf16(q_val);
      }
    }
    for (int64_t kh = 0; kh < kv_num_heads; ++kh) {
      for (int64_t d = 0; d < head_size; ++d) {
        if (s == 0) {
          // Unselected cache entry 0 holds NaN to verify padded candidates zero-fill instead of clamping to index 0.
          c.key[(s * kv_num_heads + kh) * head_size + d] = std::numeric_limits<float>::quiet_NaN();
          c.value[(s * kv_num_heads + kh) * head_size + d] = std::numeric_limits<float>::quiet_NaN();
        } else {
          const float k_val = 0.125f * static_cast<float>(((s * 11 + kh * 5 + d * 5) % 9) - 4);
          const float v_val = 0.125f * static_cast<float>(((s * 17 + kh * 19 + d * 7) % 13) - 6);
          c.key[(s * kv_num_heads + kh) * head_size + d] = round_bf16(k_val);
          c.value[(s * kv_num_heads + kh) * head_size + d] = round_bf16(v_val);
        }
      }
    }

    if (s == 0) {
      c.selected_counts[s] = 0;
      continue;
    }

    const int32_t count = static_cast<int32_t>(std::min<int64_t>(s, 70));
    c.selected_counts[s] = count;
    for (int32_t j = 0; j < count; ++j) {
      c.selected_indices[s * max_selected + j] = static_cast<int32_t>(s - count + 1 + j);
    }

    for (int64_t h = 0; h < num_heads; ++h) {
      const int64_t kh = h / group_size;
      const float* q_row = c.query.data() + (s * num_heads + h) * head_size;
      std::vector<float> logits(count);
      float max_logit = -std::numeric_limits<float>::infinity();
      for (int32_t j = 0; j < count; ++j) {
        const int32_t tok = c.selected_indices[s * max_selected + j];
        const float* k_row = c.key.data() + (static_cast<int64_t>(tok) * kv_num_heads + kh) * head_size;
        float dot = 0.0f;
        for (int64_t d = 0; d < head_size; ++d) {
          dot += q_row[d] * k_row[d];
        }
        logits[j] = dot * c.scale;
        max_logit = std::max(max_logit, logits[j]);
      }
      float sum_prob = 0.0f;
      std::vector<float> probs(count);
      for (int32_t j = 0; j < count; ++j) {
        const float p = round_bf16(std::exp(logits[j] - max_logit));
        probs[j] = p;
        sum_prob += p;
      }
      float* out_row = c.expected_output.data() + (s * num_heads + h) * head_size;
      for (int64_t d = 0; d < head_size; ++d) {
        float acc = 0.0f;
        for (int32_t j = 0; j < count; ++j) {
          const int32_t tok = c.selected_indices[s * max_selected + j];
          const float v_val = c.value[(static_cast<int64_t>(tok) * kv_num_heads + kh) * head_size + d];
          acc += probs[j] * v_val;
        }
        out_row[d] = sum_prob > 0.0f ? round_bf16(acc / sum_prob) : 0.0f;
      }
    }
  }
  c.expected_present_key.resize(c.key.size());
  c.expected_present_value.resize(c.value.size());
  for (int64_t kh = 0; kh < kv_num_heads; ++kh) {
    for (int64_t s = 0; s < sequence_length; ++s) {
      std::copy_n(c.key.begin() + (s * kv_num_heads + kh) * head_size, head_size,
                  c.expected_present_key.begin() + (kh * sequence_length + s) * head_size);
      std::copy_n(c.value.begin() + (s * kv_num_heads + kh) * head_size, head_size,
                  c.expected_present_value.begin() + (kh * sequence_length + s) * head_size);
    }
  }

  for (const char* prefill_env : {"1", "0"}) {
    SCOPED_TRACE(prefill_env);
    ScopedEnvironmentVariables scoped_env_vars{
        EnvVarMap{{"ORT_DSA_PREFILL_KERNEL", prefill_env}}};
    RunDynamicSparseAttentionCase<BFloat16>(c, DefaultCudaExecutionProvider());
    RunDynamicSparseAttentionCase<BFloat16, MLFloat16>(c, DefaultCudaExecutionProvider());
    RunDynamicSparseAttentionCase<BFloat16, MLFloat16, MLFloat16>(c, DefaultCudaExecutionProvider());
  }
}

TEST(DynamicSparseAttentionTest, QkRmsNormPartialInterleavedRotary_CUDA) {
  auto cuda_ep = DefaultCudaExecutionProvider();
  if (!cuda_ep) {
    GTEST_SKIP() << "CUDA EP not available.";
  }

  DynamicSparseAttentionCase c;
  c.head_size = 16;
  c.cache_sequence_length = 2;
  c.max_selected = 2;
  c.total_sequence_length = 2;
  c.scale = 0.1f;
  c.do_rotary = 1;
  c.rotary_interleaved = 1;
  c.rotary_offset = 8;
  c.rotary_cache_length = 2;
  c.rotary_half_dim = 4;

  c.query.assign(16, 0.0f);
  c.key.assign(16, 0.0f);
  std::fill_n(c.query.begin(), 8, 1.0f);
  std::fill_n(c.key.begin(), 8, 1.0f);
  for (int i = 8; i < 16; i += 2) {
    c.query[i] = 1.0f;
    c.key[i] = 1.0f;
  }
  c.value.assign(16, 3.0f);

  c.past_key.assign(2 * 16, 0.0f);
  for (int i = 8; i < 16; i += 2) {
    c.past_key[i] = 2.0f;
  }
  c.past_value.assign(2 * 16, 0.0f);
  std::fill_n(c.past_value.begin(), 16, 1.0f);

  c.selected_indices = {0, 1};
  c.selected_counts = {2};
  c.seqlens_k = {1};
  c.position_ids = {1};
  c.q_norm_weight.assign(16, 1.0f);
  c.k_norm_weight.assign(16, 1.0f);
  c.cos_cache = {1.0f, 1.0f, 1.0f, 1.0f,
                 0.0f, 0.0f, 0.0f, 0.0f};
  c.sin_cache = {0.0f, 0.0f, 0.0f, 0.0f,
                 1.0f, 1.0f, 1.0f, 1.0f};

  const float inverse_rms = 1.0f / std::sqrt(0.75f + c.qk_norm_epsilon);
  const float current_logit = c.scale * 12.0f * inverse_rms * inverse_rms;
  const float current_weight = std::exp(current_logit);
  const float expected_value = (1.0f + 3.0f * current_weight) / (1.0f + current_weight);
  c.expected_output.assign(16, expected_value);

  c.expected_present_key = c.past_key;
  for (int i = 0; i < 8; ++i) {
    c.expected_present_key[16 + i] = inverse_rms;
  }
  for (int i = 8; i < 16; i += 2) {
    c.expected_present_key[16 + i] = 0.0f;
    c.expected_present_key[16 + i + 1] = inverse_rms;
  }
  c.expected_present_value = c.past_value;
  std::fill(c.expected_present_value.begin() + 16,
            c.expected_present_value.end(), 3.0f);

  RunDynamicSparseAttentionCase(c, std::move(cuda_ep));
}

TEST(DynamicSparseAttentionTest, Fp16CacheQkRmsNormRotaryReferenceParity_CUDA) {
  if (!DefaultCudaExecutionProvider() || !CudaHasBF16Support()) {
    GTEST_SKIP() << "CUDA device does not support BFloat16.";
  }

  for (bool fp16_query : {false, true}) {
    for (bool interleaved : {false, true}) {
      for (bool explicit_positions : {false, true}) {
        SCOPED_TRACE("fp16_query=" + std::to_string(fp16_query) +
                     ", interleaved=" + std::to_string(interleaved) +
                     ", explicit_positions=" + std::to_string(explicit_positions));
        DynamicSparseAttentionCase c;
        c.sequence_length = 2;
        c.num_heads = 2;
        c.head_size = 16;
        c.cache_sequence_length = 3;
        c.max_selected = 3;
        c.total_sequence_length = 3;
        c.scale = 0.3f;
        c.qk_norm_epsilon = 1e-4f;
        c.do_rotary = 1;
        c.rotary_interleaved = interleaved;
        c.rotary_offset = 8;
        c.rotary_cache_length = 4;
        c.rotary_half_dim = 4;
        c.query.resize(64);
        c.key.resize(32);
        c.value.resize(32);
        c.past_key.resize(48);
        c.past_value.resize(48);
        c.q_norm_weight.resize(c.head_size);
        c.k_norm_weight.resize(c.head_size);
        for (size_t i = 0; i < c.query.size(); ++i) {
          c.query[i] = static_cast<float>(static_cast<int>(i % 17) - 8) * 0.10317f;
        }
        for (size_t i = 0; i < c.key.size(); ++i) {
          c.key[i] = static_cast<float>(static_cast<int>(i % 11) - 5) * 0.15729f;
          c.value[i] = static_cast<float>(static_cast<int>(i % 13) - 6) * 0.125f;
        }
        for (size_t i = 0; i < c.past_key.size(); ++i) {
          c.past_key[i] = static_cast<float>(static_cast<int>(i % 7) - 3) * 0.25f;
          c.past_value[i] = static_cast<float>(static_cast<int>(i % 9) - 4) * 0.125f;
        }
        for (int d = 0; d < c.head_size; ++d) {
          c.q_norm_weight[d] = static_cast<float>(d % 5 + 1) * 0.21875f;
          c.k_norm_weight[d] = static_cast<float>(d % 7 + 1) * 0.15625f;
        }
        for (int p = 0; p < c.rotary_cache_length; ++p) {
          for (int d = 0; d < c.rotary_half_dim; ++d) {
            const float angle = 0.13f * static_cast<float>((p + 1) * (d + 1));
            c.cos_cache.push_back(BFloat16(std::cos(angle)).ToFloat());
            c.sin_cache.push_back(BFloat16(std::sin(angle)).ToFloat());
          }
        }
        c.selected_indices = {0, 1, -1, 0, 1, 2};
        c.selected_counts = {2, 3};
        c.seqlens_k = {2};
        if (explicit_positions) {
          c.position_ids = {2, 0};
        }

        // Normalize and rotate rounded inputs in FP32, then round directly to FP16.
        const auto prepare_head = [&](const std::vector<float>& input, int offset,
                                      const std::vector<float>& norm_weight, int position) {
          std::vector<float> normalized(c.head_size);
          float sum_squares = 0.0f;
          for (int d = 0; d < c.head_size; ++d) {
            normalized[d] = fp16_query ? MLFloat16(input[offset + d]).ToFloat()
                                       : BFloat16(input[offset + d]).ToFloat();
            sum_squares += normalized[d] * normalized[d];
          }
          const float inverse_rms = 1.0f / std::sqrt(sum_squares / c.head_size + c.qk_norm_epsilon);
          for (int d = 0; d < c.head_size; ++d) {
            normalized[d] *= inverse_rms * norm_weight[d];
          }
          auto rotated = normalized;
          for (int d = 0; d < c.rotary_half_dim; ++d) {
            const int first = static_cast<int>(c.rotary_offset) + (interleaved ? 2 * d : d);
            const int second = interleaved ? first + 1 : first + static_cast<int>(c.rotary_half_dim);
            const int cache_index = position * static_cast<int>(c.rotary_half_dim) + d;
            rotated[first] = normalized[first] * c.cos_cache[cache_index] -
                             normalized[second] * c.sin_cache[cache_index];
            rotated[second] = normalized[second] * c.cos_cache[cache_index] +
                              normalized[first] * c.sin_cache[cache_index];
          }
          for (float& value : rotated) {
            value = MLFloat16(value).ToFloat();
          }
          return rotated;
        };
        c.expected_present_key = c.past_key;
        c.expected_present_value = c.past_value;
        std::vector<float> prepared_query(c.query.size());
        for (int row = 0; row < c.sequence_length; ++row) {
          const int position = explicit_positions ? static_cast<int>(c.position_ids[row]) : row + 1;
          const auto key = prepare_head(c.key, row * 16, c.k_norm_weight, position);
          std::copy(key.begin(), key.end(), c.expected_present_key.begin() + (row + 1) * 16);
          std::copy_n(c.value.begin() + row * 16, 16, c.expected_present_value.begin() + (row + 1) * 16);
          for (int h = 0; h < c.num_heads; ++h) {
            const int offset = (row * 2 + h) * 16;
            const auto query = prepare_head(c.query, offset, c.q_norm_weight, position);
            std::copy(query.begin(), query.end(), prepared_query.begin() + offset);
          }
        }
        c.expected_output.resize(c.query.size());
        for (int row = 0; row < c.sequence_length; ++row) {
          for (int h = 0; h < c.num_heads; ++h) {
            const int offset = (row * 2 + h) * 16;
            std::vector<double> weights(c.selected_counts[row]);
            double denominator = 0.0;
            for (int i = 0; i < c.selected_counts[row]; ++i) {
              double dot = 0.0;
              for (int d = 0; d < c.head_size; ++d) {
                dot += static_cast<double>(prepared_query[offset + d]) *
                       c.expected_present_key[i * 16 + d];
              }
              weights[i] = std::exp(dot * c.scale);
              denominator += weights[i];
            }
            for (int d = 0; d < c.head_size; ++d) {
              double numerator = 0.0;
              for (int i = 0; i < c.selected_counts[row]; ++i) {
                numerator += weights[i] * c.expected_present_value[i * 16 + d];
              }
              c.expected_output[offset + d] = static_cast<float>(numerator / denominator);
            }
          }
        }
        c.output_abs_tolerance = 0.0005f;
        c.output_rel_tolerance = 0.0f;
        if (fp16_query) {
          RunDynamicSparseAttentionCase<BFloat16, MLFloat16, MLFloat16>(c, DefaultCudaExecutionProvider());
          RunDynamicSparseAttentionCase<BFloat16, MLFloat16, MLFloat16, MLFloat16>(
              c, DefaultCudaExecutionProvider());
        } else {
          RunDynamicSparseAttentionCase<BFloat16, MLFloat16>(c, DefaultCudaExecutionProvider());
        }
      }
    }
  }
}

TEST(DynamicSparseAttentionTest, Fp16Int8CacheRotaryKeyPrecision_CUDA) {
  if (!DefaultCudaExecutionProvider() || !CudaHasBF16Support()) {
    GTEST_SKIP() << "CUDA device does not support BFloat16.";
  }

  for (const bool packed : {false, true}) {
    for (const bool normalize : {false, true}) {
      for (const bool interleaved : {false, true}) {
        // Compare disabled, identity, and partial nonidentity RoPE, including unrotated channels.
        for (const int rotary_mode : {0, 1, 2}) {
          SCOPED_TRACE("packed=" + std::to_string(packed) + ", normalize=" + std::to_string(normalize) +
                       ", interleaved=" + std::to_string(interleaved) +
                       ", rotary_mode=" + std::to_string(rotary_mode));
          DynamicSparseAttentionCase c;
          c.head_size = 16;
          c.query.assign(16, 0.0f);
          c.key.resize(16);
          for (int d = 0; d < 16; ++d) c.key[d] = 0.25f * static_cast<float>(d % 3 - 1);
          c.key[0] = c.key[8] = 1.498046875f;
          c.key[9] = c.key[12] = 0.0f;
          c.value.assign(16, 1.498046875f);
          c.past_key.assign(16, 0.0f);
          c.past_value.assign(16, 0.0f);
          c.key_scale.assign(16, 1.0f);
          c.value_scale.assign(16, 1.0f);
          c.selected_indices = {0};
          c.selected_counts = {1};
          c.seqlens_k = {0};
          auto normalized = c.key;
          if (normalize) {
            c.q_norm_weight.assign(16, 1.0f);
            c.k_norm_weight.resize(16);
            float sum_squares = 0.0f;
            for (const float value : c.key) sum_squares += value * value;
            const float inverse_rms = 1.0f / std::sqrt(sum_squares / 16.0f + c.qk_norm_epsilon);
            for (int d = 0; d < 16; ++d) {
              c.k_norm_weight[d] = 0.5f + 0.125f * static_cast<float>(d % 5);
              normalized[d] *= inverse_rms * c.k_norm_weight[d];
            }
          }
          auto rotated = normalized;
          if (rotary_mode > 0) {
            c.do_rotary = 1;
            c.rotary_interleaved = interleaved;
            c.rotary_offset = 8;
            c.rotary_cache_length = 1;
            c.rotary_half_dim = 4;
            c.cos_cache.assign(4, rotary_mode == 1 ? 1.0f : 0.5f);
            c.sin_cache.assign(4, rotary_mode == 1 ? 0.0f : 0.5f);
            if (rotary_mode == 2) std::fill(c.key_scale.begin() + 8, c.key_scale.end(), 0.5f);
            for (int d = 0; d < 4; ++d) {
              const int first = 8 + (interleaved ? 2 * d : d);
              const int second = interleaved ? first + 1 : first + 4;
              rotated[first] = normalized[first] * c.cos_cache[d] - normalized[second] * c.sin_cache[d];
              rotated[second] = normalized[second] * c.cos_cache[d] + normalized[first] * c.sin_cache[d];
            }
          }
          c.expected_present_key.resize(16);
          for (int d = 0; d < 16; ++d) {
            c.expected_present_key[d] = std::nearbyint(rotated[d] / c.key_scale[d]);
          }
          c.expected_present_value.assign(16, 1.0f);
          c.expected_output.assign(16, 1.0f);
          c.output_abs_tolerance = 0.0f;
          c.output_rel_tolerance = 0.0f;
          if (packed) {
            c.packed_qkv = true;
            c.query.insert(c.query.end(), c.key.begin(), c.key.end());
            c.query.insert(c.query.end(), c.value.begin(), c.value.end());
          }
          RunDynamicSparseAttentionCase<BFloat16, int8_t, MLFloat16, MLFloat16>(
              c, DefaultCudaExecutionProvider());
          if (::testing::Test::HasFailure()) return;
        }
      }
    }
  }
}

// With BF16 keys, channels 0 and 8 normalize to 0.75 * rsqrt(0.25 + 1e-6) = 1.499997, whose INT8 code is 1; rounding
// that to BF16 (1.5) before quantization would give 2. RoPE, identity or not, must not reintroduce that rounding.
TEST(DynamicSparseAttentionTest, Bf16Int8CacheNormRotaryKeyPrecision_CUDA) {
  if (!DefaultCudaExecutionProvider() || !CudaHasBF16Support()) {
    GTEST_SKIP() << "CUDA device does not support BFloat16.";
  }

  for (const bool packed : {false, true}) {
    for (const bool interleaved : {false, true}) {
      // Disabled, identity, and partial nonidentity RoPE.
      for (const int rotary_mode : {0, 1, 2}) {
        SCOPED_TRACE("packed=" + std::to_string(packed) + ", interleaved=" + std::to_string(interleaved) +
                     ", rotary_mode=" + std::to_string(rotary_mode));
        DynamicSparseAttentionCase c;
        c.head_size = 16;
        c.query.assign(16, 0.0f);
        // Two 0.75, eleven +-0.5, two 0.25 and a zero: the mean square is 0.25.
        c.key = {0.75f, 0.5f, 0.5f, 0.25f, 0.5f, 0.5f, -0.5f, 0.0f, 0.75f, 0.5f, -0.5f, 0.5f, 0.25f, 0.5f, 0.5f, -0.5f};
        c.value.assign(16, 1.0f);
        c.past_key.assign(16, 0.0f);
        c.past_value.assign(16, 0.0f);
        c.key_scale.assign(16, 1.0f);
        c.value_scale.assign(16, 1.0f);
        c.selected_indices = {0};
        c.selected_counts = {1};
        c.seqlens_k = {0};
        c.q_norm_weight.assign(16, 1.0f);
        c.k_norm_weight.assign(16, 1.0f);
        float sum_squares = 0.0f;
        for (const float value : c.key) sum_squares += value * value;
        const float inverse_rms = 1.0f / std::sqrt(sum_squares / 16.0f + c.qk_norm_epsilon);
        std::vector<float> normalized(16);
        for (int d = 0; d < 16; ++d) normalized[d] = c.key[d] * inverse_rms;
        ASSERT_EQ(std::nearbyint(normalized[0]), 1.0f);
        ASSERT_EQ(std::nearbyint(BFloat16(normalized[0]).ToFloat()), 2.0f);
        auto rotated = normalized;
        if (rotary_mode > 0) {
          c.do_rotary = 1;
          c.rotary_interleaved = interleaved;
          c.rotary_offset = 8;
          c.rotary_cache_length = 1;
          c.rotary_half_dim = 4;
          c.cos_cache.assign(4, rotary_mode == 1 ? 1.0f : 0.5f);
          c.sin_cache.assign(4, rotary_mode == 1 ? 0.0f : 0.5f);
          for (int d = 0; d < 4; ++d) {
            const int first = 8 + (interleaved ? 2 * d : d);
            const int second = interleaved ? first + 1 : first + 4;
            rotated[first] = normalized[first] * c.cos_cache[d] - normalized[second] * c.sin_cache[d];
            rotated[second] = normalized[second] * c.cos_cache[d] + normalized[first] * c.sin_cache[d];
          }
        }
        c.expected_present_key.resize(16);
        for (int d = 0; d < 16; ++d) {
          c.expected_present_key[d] = std::nearbyint(rotated[d] / c.key_scale[d]);
        }
        c.expected_present_value.assign(16, 1.0f);
        c.expected_output.assign(16, 1.0f);
        c.output_abs_tolerance = 0.0f;
        c.output_rel_tolerance = 0.0f;
        if (packed) {
          c.packed_qkv = true;
          c.query.insert(c.query.end(), c.key.begin(), c.key.end());
          c.query.insert(c.query.end(), c.value.begin(), c.value.end());
        }
        RunDynamicSparseAttentionCase<BFloat16, int8_t>(c, DefaultCudaExecutionProvider());
        if (::testing::Test::HasFailure()) return;
      }
    }
  }
}

// Channel 8 of the query and of the key normalizes to x = (1 - 2^-14) / rms and channel 12 to y = 1 / rms (rms about
// 1.0005); both round to the same FP16 or BF16 value. The half-angle RoPE (cos = sin = 0.5) turns channel 8 into
// 0.5 * (x - y), about -2^-15, which rounding x and y first would make 0. Candidate 0 scores 32768 times channel 8 of the
// query, so that rounding would move the output from sigmoid(-1) to 0.5; channel 8 of the appended FP16/BF16 key would
// become 0.
template <typename T, typename CacheT = T>
void RunQkNormRotaryRoundsOnceCase() {
  SCOPED_TRACE(std::string("T=") + (std::is_same_v<T, BFloat16> ? "BFloat16" : "MLFloat16") +
               (std::is_same_v<CacheT, int8_t> ? ", INT8 cache" : ""));
  constexpr bool kInt8Cache = std::is_same_v<CacheT, int8_t>;
  const auto round = [](float x) { return T(x).ToFloat(); };
  DynamicSparseAttentionCase c;
  c.head_size = 16;
  c.cache_sequence_length = 3;
  c.total_sequence_length = 3;
  c.max_selected = 2;
  c.do_rotary = 1;
  c.rotary_offset = 8;
  c.rotary_cache_length = 3;
  c.rotary_half_dim = 4;
  c.cos_cache.assign(12, 0.5f);
  c.sin_cache.assign(12, 0.5f);
  c.query.assign(16, 1.0f);
  c.query[8] = 1.0078125f;
  c.key = c.query;
  c.value.assign(16, 0.0f);
  c.q_norm_weight.assign(16, 1.0f);
  c.q_norm_weight[8] = 0.9921875f;
  c.k_norm_weight = c.q_norm_weight;
  // Candidate 0 (key 32768 on channel 8, value 1) and candidate 1 (zero key and value); the new token is at position 2.
  c.past_key.assign(48, 0.0f);
  c.past_value.assign(48, 0.0f);
  c.past_key[8] = kInt8Cache ? 64.0f : 32768.0f;
  std::fill_n(c.past_value.begin(), 16, 1.0f);
  if (kInt8Cache) {
    c.key_scale.assign(16, 512.0f);
    c.value_scale.assign(16, 1.0f);
  }
  c.selected_indices = {0, 1};
  c.selected_counts = {2};
  c.seqlens_k = {2};

  float sum_squares = 0.0f;
  for (const float value : c.query) sum_squares += value * value;
  const float inverse_rms = 1.0f / std::sqrt(sum_squares / 16.0f + c.qk_norm_epsilon);
  std::vector<float> normalized(16);
  for (int d = 0; d < 16; ++d) normalized[d] = c.query[d] * (inverse_rms * c.q_norm_weight[d]);
  auto rotated = normalized;
  for (int d = 0; d < 4; ++d) {
    rotated[8 + d] = 0.5f * normalized[8 + d] - 0.5f * normalized[12 + d];
    rotated[12 + d] = 0.5f * normalized[12 + d] + 0.5f * normalized[8 + d];
  }
  ASSERT_EQ(round(normalized[8]), round(normalized[12]));
  ASSERT_LT(round(rotated[8]), 0.0f);

  const float logit = c.scale * round(rotated[8]) * 32768.0f;
  c.expected_output.assign(16, 1.0f / (1.0f + std::exp(-logit)));
  c.expected_present_key = c.past_key;
  for (int d = 0; d < 16; ++d) {
    c.expected_present_key[32 + d] = kInt8Cache ? std::nearbyint(rotated[d] / c.key_scale[d]) : round(rotated[d]);
  }
  c.expected_present_value = c.past_value;
  // Relative tolerance: tight enough to tell -2^-15 from 0 in the key and sigmoid(-1) from 0.5 in the output.
  c.output_abs_tolerance = 0.0f;
  c.output_rel_tolerance = 0x1p-6f;
  RunDynamicSparseAttentionCase<T, CacheT>(c, DefaultCudaExecutionProvider());
}

TEST(DynamicSparseAttentionTest, QkNormRotaryRoundsOnce_CUDA) {
  if (!DefaultCudaExecutionProvider()) GTEST_SKIP() << "CUDA EP not available.";
  RunQkNormRotaryRoundsOnceCase<MLFloat16>();
  RunQkNormRotaryRoundsOnceCase<MLFloat16, int8_t>();
  if (CudaHasBF16Support()) {
    RunQkNormRotaryRoundsOnceCase<BFloat16>();
    RunQkNormRotaryRoundsOnceCase<BFloat16, int8_t>();
  }
}

TEST(DynamicSparseAttentionTest, PartialHalfSplitRotary_CUDA) {
  auto cuda_ep = DefaultCudaExecutionProvider();
  if (!cuda_ep) {
    GTEST_SKIP() << "CUDA EP not available.";
  }

  auto c = MakeSingleTokenSelectedValueCase(5.0f);
  c.head_size = 16;
  c.has_past = false;
  c.query.assign(16, 0.0f);
  c.key = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
           1.0f, 2.0f, 3.0f, 4.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  c.value.assign(16, 5.0f);
  c.past_key.clear();
  c.past_value.clear();
  c.do_rotary = 1;
  c.rotary_offset = 8;
  c.rotary_cache_length = 1;
  c.rotary_half_dim = 2;
  c.position_ids = {0};
  c.cos_cache = {0.0f, 0.0f};
  c.sin_cache = {1.0f, 1.0f};
  c.expected_output.assign(16, 5.0f);
  c.expected_present_key = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
                            -3.0f, -4.0f, 1.0f, 2.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  c.expected_present_value = c.value;

  RunDynamicSparseAttentionCase(c, std::move(cuda_ep));
}

TEST(DynamicSparseAttentionTest, SelectedOnlyExplicitSinkSharesSoftmax_CUDA) {
  auto cuda_ep = DefaultCudaExecutionProvider();
  if (!cuda_ep) {
    GTEST_SKIP() << "CUDA EP not available.";
  }

  auto c = MakeSingleTokenSelectedValueCase(4.0f);
  c.head_sink = {0.0f};
  // The selected value and zero-valued sink have equal logits.
  c.expected_output.assign(8, 2.0f);
  RunDynamicSparseAttentionCase(c, std::move(cuda_ep));
}

TEST(DynamicSparseAttentionTest, SelectedOnlySmoothSoftmaxAddsImplicitSink_CUDA) {
  auto cuda_ep = DefaultCudaExecutionProvider();
  if (!cuda_ep) {
    GTEST_SKIP() << "CUDA EP not available.";
  }

  auto c = MakeSingleTokenSelectedValueCase(4.0f);
  c.smooth_softmax = 1;
  c.expected_output.assign(8, 2.0f);
  RunDynamicSparseAttentionCase(c, std::move(cuda_ep));
}

TEST(DynamicSparseAttentionTest, ExplicitZeroScaleProducesUniformLogits_CUDA) {
  auto cuda_ep = DefaultCudaExecutionProvider();
  if (!cuda_ep) {
    GTEST_SKIP() << "CUDA EP not available.";
  }

  DynamicSparseAttentionCase c;
  c.cache_sequence_length = 2;
  c.total_sequence_length = 2;
  c.max_selected = 2;
  c.scale = 0.0f;
  c.query.assign(8, 1.0f);
  c.key.assign(8, 1.0f);
  c.value.assign(8, 6.0f);
  c.past_key.assign(16, 0.0f);
  c.past_value.assign(16, 0.0f);
  std::fill_n(c.past_value.begin(), 8, 2.0f);
  c.selected_indices = {0, 1};
  c.selected_counts = {2};
  c.seqlens_k = {1};
  c.expected_output.assign(8, 4.0f);
  c.expected_present_key.assign(16, 0.0f);
  std::fill(c.expected_present_key.begin() + 8, c.expected_present_key.end(), 1.0f);
  c.expected_present_value = c.past_value;
  std::fill(c.expected_present_value.begin() + 8, c.expected_present_value.end(), 6.0f);

  RunDynamicSparseAttentionCase(c, std::move(cuda_ep));
}

TEST(DynamicSparseAttentionTest, OmittedScaleUsesHeadSizeDefault_CUDA) {
  auto cuda_ep = DefaultCudaExecutionProvider();
  if (!cuda_ep) {
    GTEST_SKIP() << "CUDA EP not available.";
  }

  DynamicSparseAttentionCase c;
  c.cache_sequence_length = 2;
  c.total_sequence_length = 2;
  c.max_selected = 2;
  c.has_scale = false;
  c.query.assign(8, 1.0f);
  c.key.assign(8, 1.0f);
  c.value.assign(8, 6.0f);
  c.past_key.assign(16, 0.0f);
  c.past_value.assign(16, 0.0f);
  std::fill_n(c.past_value.begin(), 8, 2.0f);
  c.selected_indices = {0, 1};
  c.selected_counts = {2};
  c.seqlens_k = {1};
  const float current_weight = std::exp(std::sqrt(8.0f));
  c.expected_output.assign(8, (2.0f + 6.0f * current_weight) / (1.0f + current_weight));
  c.expected_present_key.assign(16, 0.0f);
  std::fill(c.expected_present_key.begin() + 8, c.expected_present_key.end(), 1.0f);
  c.expected_present_value = c.past_value;
  std::fill(c.expected_present_value.begin() + 8, c.expected_present_value.end(), 6.0f);

  RunDynamicSparseAttentionCase(c, std::move(cuda_ep));
}

TEST(DynamicSparseAttentionTest, PrefillAndTokenDecodeFixedCapacityCache_CUDA) {
  auto cuda_ep_probe = DefaultCudaExecutionProvider();
  if (!cuda_ep_probe) {
    GTEST_SKIP() << "CUDA EP not available.";
  }
  cuda_ep_probe.reset();

  {
    SCOPED_TRACE("prefill");
    DynamicSparseAttentionCase c;
    c.sequence_length = 2;
    c.cache_sequence_length = 2;
    c.max_selected = 2;
    c.total_sequence_length = 2;
    c.query.assign(2 * 8, 0.0f);
    c.key.assign(2 * 8, 0.0f);
    c.value.insert(c.value.end(), 8, 2.0f);
    c.value.insert(c.value.end(), 8, 4.0f);
    c.past_key.assign(2 * 8, 0.0f);
    c.past_value.assign(2 * 8, 0.0f);
    c.selected_indices = {0, -1,
                          1, -1};
    c.selected_counts = {1, 1};
    c.seqlens_k = {1};
    c.expected_output = c.value;
    c.expected_present_key = c.key;
    c.expected_present_value = c.value;
    RunDynamicSparseAttentionCase(c, DefaultCudaExecutionProvider());
  }

  {
    SCOPED_TRACE("token decode");
    DynamicSparseAttentionCase c;
    c.cache_sequence_length = 3;
    c.max_selected = 2;
    c.total_sequence_length = 3;
    c.query.assign(8, 0.0f);
    c.key.assign(8, 0.0f);
    c.value.assign(8, 6.0f);
    c.past_key.assign(3 * 8, 0.0f);
    c.past_value.assign(3 * 8, 0.0f);
    std::fill_n(c.past_value.begin(), 8, 2.0f);
    std::fill_n(c.past_value.begin() + 8, 8, 4.0f);
    c.selected_indices = {0, 2};
    c.selected_counts = {2};
    c.seqlens_k = {2};
    c.expected_output.assign(8, 4.0f);
    c.expected_present_key.assign(3 * 8, 0.0f);
    c.expected_present_value = c.past_value;
    std::fill(c.expected_present_value.begin() + 2 * 8,
              c.expected_present_value.end(), 6.0f);
    RunDynamicSparseAttentionCase(c, DefaultCudaExecutionProvider());
  }
}

#endif  // USE_CUDA

#if defined(USE_CUDA) || defined(USE_WEBGPU)
namespace {

void RunTokenDecodeWithAliasedCache(std::unique_ptr<IExecutionProvider> ep, bool enable_cuda_graph = false) {
  ASSERT_NE(ep, nullptr);

  constexpr int64_t batch_size = 1;
  constexpr int64_t sequence_length = 1;
  constexpr int64_t num_heads = 1;
  constexpr int64_t kv_num_heads = 1;
  constexpr int64_t head_size = 8;
  constexpr int64_t cache_capacity = 2;

  Model model("dynamic_sparse_attention_cache_alias", true, ModelMetaData(), PathString(),
              IOnnxRuntimeOpSchemaRegistryList(), {{kOnnxDomain, 17}, {kMSDomain, 1}},
              {}, DefaultLoggingManager().DefaultLogger(), ModelOptions(true, true));
  auto& graph = model.MainGraph();
  ONNX_NAMESPACE::TypeProto fp16_type;
  fp16_type.mutable_tensor_type()->set_elem_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT16);
  ONNX_NAMESPACE::TypeProto int32_type;
  int32_type.mutable_tensor_type()->set_elem_type(ONNX_NAMESPACE::TensorProto_DataType_INT32);
  auto& empty = graph.GetOrCreateNodeArg("", nullptr);

  std::vector<NodeArg*> inputs{
      &graph.GetOrCreateNodeArg("query", &fp16_type),
      &graph.GetOrCreateNodeArg("key", &fp16_type),
      &graph.GetOrCreateNodeArg("value", &fp16_type),
      &graph.GetOrCreateNodeArg("past_key", &fp16_type),
      &graph.GetOrCreateNodeArg("past_value", &fp16_type),
      &empty,
      &empty,
      &graph.GetOrCreateNodeArg("selected_indices", &int32_type),
      &graph.GetOrCreateNodeArg("selected_counts", &int32_type),
      &graph.GetOrCreateNodeArg("seqlens_k", &int32_type),
      &graph.GetOrCreateNodeArg("total_sequence_length", &int32_type),
      &empty,
      &empty,
      &empty,
      &empty,
      &empty,
      &empty};
  std::vector<NodeArg*> outputs{
      &graph.GetOrCreateNodeArg("output", &fp16_type),
      &graph.GetOrCreateNodeArg("present_key", &fp16_type),
      &graph.GetOrCreateNodeArg("present_value", &fp16_type)};
  auto& node = graph.AddNode("dynamic_sparse_attention", "DynamicSparseAttention", "",
                             inputs, outputs, nullptr, kMSDomain);
  node.AddAttribute("num_heads", num_heads);
  node.AddAttribute("kv_num_heads", kv_num_heads);
  node.AddAttribute("scale", 1.0f);
  node.AddAttribute("attention_mode", std::string{"selected_only"});
  node.AddAttribute("selected_kv_source", std::string{"main"});
  ASSERT_STATUS_OK(graph.Resolve());

  std::string model_data;
  ASSERT_TRUE(model.ToProto().SerializeToString(&model_data));
  SessionOptions options;
  InferenceSession session(options, GetEnvironment());
  IExecutionProvider* ep_ptr = ep.get();
  ASSERT_STATUS_OK(session.RegisterExecutionProvider(std::move(ep)));
  std::istringstream model_stream(model_data);
  ASSERT_STATUS_OK(session.Load(model_stream));
  ASSERT_STATUS_OK(session.Initialize());

  auto gpu_allocators = ep_ptr->CreatePreferredAllocators();
  auto gpu_allocator = std::find_if(gpu_allocators.begin(), gpu_allocators.end(), [](const auto& allocator) {
    return allocator->Info().device.Type() == OrtDevice::GPU &&
           allocator->Info().alloc_type != OrtAllocatorType::OrtReadOnlyAllocator &&
           allocator->Info().mem_type == OrtMemTypeDefault;
  });
  ASSERT_NE(gpu_allocator, gpu_allocators.end());
  auto allocator = session.GetAllocator((*gpu_allocator)->Info());
  ASSERT_NE(allocator, nullptr);
  auto cpu_allocator = TestCPUExecutionProvider()->CreatePreferredAllocators()[0];

  auto make_gpu_value = [&](const auto& values, const TensorShape& shape) {
    using Element = typename std::decay_t<decltype(values)>::value_type;
    Tensor cpu_tensor(DataTypeImpl::GetType<Element>(), shape,
                      const_cast<Element*>(values.data()), cpu_allocator->Info());
    Tensor gpu_tensor(DataTypeImpl::GetType<Element>(), shape, allocator);
    ORT_THROW_IF_ERROR(ep_ptr->GetDataTransfer()->CopyTensor(cpu_tensor, gpu_tensor));
    OrtValue result;
    Tensor::InitOrtValue(std::move(gpu_tensor), result);
    return result;
  };

  const TensorShape qkv_shape{batch_size, sequence_length, head_size};
  const TensorShape cache_shape{batch_size, kv_num_heads, cache_capacity, head_size};
  auto query_value = make_gpu_value(std::vector<MLFloat16>(head_size, MLFloat16{0.0f}), qkv_shape);
  auto key_value = make_gpu_value(std::vector<MLFloat16>(head_size, MLFloat16{2.0f}), qkv_shape);
  auto value_value = make_gpu_value(std::vector<MLFloat16>(head_size, MLFloat16{5.0f}), qkv_shape);
  auto past_key_value =
      make_gpu_value(std::vector<MLFloat16>(cache_capacity * head_size, MLFloat16{0.0f}), cache_shape);
  std::vector<MLFloat16> past_value_data(cache_capacity * head_size, MLFloat16{0.0f});
  std::fill_n(past_value_data.begin(), head_size, MLFloat16{1.0f});
  auto past_value_value = make_gpu_value(past_value_data, cache_shape);
  auto selected_indices_value = make_gpu_value(std::vector<int32_t>{1}, TensorShape{1, 1});
  auto selected_counts_value = make_gpu_value(std::vector<int32_t>{1}, TensorShape{1});
  auto seqlens_value = make_gpu_value(std::vector<int32_t>{1}, TensorShape{1});

  std::vector<int32_t> total_length_data{2};
  OrtValue total_length_value;
  Tensor::InitOrtValue(DataTypeImpl::GetType<int32_t>(), TensorShape{},
                       total_length_data.data(), cpu_allocator->Info(), total_length_value);
  Tensor output_tensor(DataTypeImpl::GetType<MLFloat16>(), qkv_shape, allocator);
  OrtValue output_value;
  Tensor::InitOrtValue(std::move(output_tensor), output_value);

  std::unique_ptr<IOBinding> binding;
  ASSERT_STATUS_OK(session.NewIOBinding(&binding));
  ASSERT_STATUS_OK(binding->BindInput("query", query_value));
  ASSERT_STATUS_OK(binding->BindInput("key", key_value));
  ASSERT_STATUS_OK(binding->BindInput("value", value_value));
  ASSERT_STATUS_OK(binding->BindInput("past_key", past_key_value));
  ASSERT_STATUS_OK(binding->BindInput("past_value", past_value_value));
  ASSERT_STATUS_OK(binding->BindInput("selected_indices", selected_indices_value));
  ASSERT_STATUS_OK(binding->BindInput("selected_counts", selected_counts_value));
  ASSERT_STATUS_OK(binding->BindInput("seqlens_k", seqlens_value));
  ASSERT_STATUS_OK(binding->BindInput("total_sequence_length", total_length_value));
  ASSERT_STATUS_OK(binding->BindOutput("output", output_value));
  ASSERT_STATUS_OK(binding->BindOutput("present_key", past_key_value));
  ASSERT_STATUS_OK(binding->BindOutput("present_value", past_value_value));
  ASSERT_STATUS_OK(binding->SynchronizeInputs());
  RunOptions run_options;
  if (enable_cuda_graph) {
    ASSERT_STATUS_OK(run_options.config_options.AddConfigEntry("gpu_graph_id", "1"));
  }
  const int run_count = enable_cuda_graph ? 4 : 1;
  for (int i = 0; i < run_count; ++i) {
    if (enable_cuda_graph && i == run_count - 1) {
      std::vector<MLFloat16> replay_value_data(head_size, MLFloat16{7.0f});
      Tensor replay_value_tensor(DataTypeImpl::GetType<MLFloat16>(), qkv_shape,
                                 replay_value_data.data(), cpu_allocator->Info());
      ASSERT_STATUS_OK(ep_ptr->GetDataTransfer()->CopyTensor(
          replay_value_tensor, *value_value.GetMutable<Tensor>()));
    }
    ASSERT_STATUS_OK(session.Run(run_options, *binding));
  }
  if (enable_cuda_graph) {
    EXPECT_TRUE(ep_ptr->IsGraphCaptured(1));
  }
  ASSERT_STATUS_OK(binding->SynchronizeOutputs());

  const auto& results = binding->GetOutputs();
  ASSERT_EQ(results.size(), 3u);
  EXPECT_EQ(results[1].Get<Tensor>().Data<MLFloat16>(),
            past_key_value.Get<Tensor>().Data<MLFloat16>());
  EXPECT_EQ(results[2].Get<Tensor>().Data<MLFloat16>(),
            past_value_value.Get<Tensor>().Data<MLFloat16>());

  Tensor cpu_output(DataTypeImpl::GetType<MLFloat16>(), qkv_shape, cpu_allocator);
  ASSERT_STATUS_OK(ep_ptr->GetDataTransfer()->CopyTensor(results[0].Get<Tensor>(), cpu_output));
  const float expected_value = enable_cuda_graph ? 7.0f : 5.0f;
  for (MLFloat16 value : cpu_output.DataAsSpan<MLFloat16>()) {
    EXPECT_FLOAT_EQ(value.ToFloat(), expected_value);
  }
  Tensor cpu_present_key(DataTypeImpl::GetType<MLFloat16>(), cache_shape, cpu_allocator);
  ASSERT_STATUS_OK(ep_ptr->GetDataTransfer()->CopyTensor(results[1].Get<Tensor>(), cpu_present_key));
  Tensor cpu_present_value(DataTypeImpl::GetType<MLFloat16>(), cache_shape, cpu_allocator);
  ASSERT_STATUS_OK(ep_ptr->GetDataTransfer()->CopyTensor(results[2].Get<Tensor>(), cpu_present_value));
  for (int64_t i = 0; i < head_size; ++i) {
    EXPECT_FLOAT_EQ(cpu_present_key.Data<MLFloat16>()[i].ToFloat(), 0.0f);
    EXPECT_FLOAT_EQ(cpu_present_key.Data<MLFloat16>()[head_size + i].ToFloat(), 2.0f);
    EXPECT_FLOAT_EQ(cpu_present_value.Data<MLFloat16>()[i].ToFloat(), 1.0f);
    EXPECT_FLOAT_EQ(cpu_present_value.Data<MLFloat16>()[head_size + i].ToFloat(), expected_value);
  }
}

}  // namespace
#endif  // defined(USE_CUDA) || defined(USE_WEBGPU)

#ifdef USE_CUDA

TEST(DynamicSparseAttentionTest, TokenDecodeWithAliasedCache_CUDA) {
  auto cuda_ep = DefaultCudaExecutionProvider();
  if (!cuda_ep) {
    GTEST_SKIP() << "CUDA EP not available.";
  }

  RunTokenDecodeWithAliasedCache(std::move(cuda_ep));
}

TEST(DynamicSparseAttentionTest, TokenDecodeCudaGraphCaptureAndReplay_CUDA) {
  if (DefaultCudaExecutionProvider() == nullptr) {
    GTEST_SKIP() << "CUDA EP not available.";
  }

  ScopedEnvironmentVariables scoped_env_vars{
      EnvVarMap{{"ORT_DYNAMIC_SPARSE_ATTENTION_STRICT_VALIDATION", std::nullopt}}};
  OrtCUDAProviderOptionsV2 provider_options{};
  provider_options.do_copy_in_default_stream = true;
  provider_options.enable_cuda_graph = true;
  RunTokenDecodeWithAliasedCache(CudaExecutionProviderWithOptions(&provider_options), true);
}

TEST(DynamicSparseAttentionTest, RejectsAuxiliaryInputsInMainMode_CUDA) {
  auto cuda_ep = DefaultCudaExecutionProvider();
  if (!cuda_ep) {
    GTEST_SKIP() << "CUDA EP not available.";
  }

  auto c = MakeSingleTokenSelectedOnlyCase();
  c.auxiliary_sequence_length = 1;
  c.auxiliary_key.assign(8, 1.0f);
  c.auxiliary_value.assign(8, 2.0f);
  RunDynamicSparseAttentionCase(
      c, std::move(cuda_ep), OpTester::ExpectResult::kExpectFailure,
      "auxiliary KV inputs are not allowed when selected_kv_source is main");
}

TEST(DynamicSparseAttentionTest, RejectsMissingAuxiliaryInputInAuxiliaryMode_CUDA) {
  auto cuda_ep = DefaultCudaExecutionProvider();
  if (!cuda_ep) {
    GTEST_SKIP() << "CUDA EP not available.";
  }

  auto c = MakeSingleTokenSelectedOnlyCase();
  c.attention_mode = "local_plus_selected";
  c.selected_kv_source = "auxiliary";
  c.local_window_size = 1;
  RunDynamicSparseAttentionCase(
      c, std::move(cuda_ep), OpTester::ExpectResult::kExpectFailure,
      "auxiliary KV inputs are required when selected_kv_source is auxiliary");
}

TEST(DynamicSparseAttentionTest, NormalPathSkipsDeviceMetadataValidation_CUDA) {
  auto cuda_ep = DefaultCudaExecutionProvider();
  if (!cuda_ep) {
    GTEST_SKIP() << "CUDA EP not available.";
  }

  ScopedEnvironmentVariables scoped_env_vars{
      EnvVarMap{{"ORT_DYNAMIC_SPARSE_ATTENTION_STRICT_VALIDATION", std::nullopt}}};

  auto c = MakeSingleTokenSelectedOnlyCase();
  c.selected_counts = {3};
  RunDynamicSparseAttentionCase(c, std::move(cuda_ep));
}

TEST(DynamicSparseAttentionTest, RejectsInvalidSelectionMetadata_CUDA) {
  auto cuda_ep_probe = DefaultCudaExecutionProvider();
  if (!cuda_ep_probe) {
    GTEST_SKIP() << "CUDA EP not available.";
  }
  cuda_ep_probe.reset();

  ScopedEnvironmentVariables scoped_env_vars{
      EnvVarMap{{"ORT_DYNAMIC_SPARSE_ATTENTION_STRICT_VALIDATION", "1"}}};

  {
    SCOPED_TRACE("selected_counts shape");
    auto c = MakeSingleTokenSelectedOnlyCase();
    c.selected_counts = {0, 0};
    c.selected_counts_shape = {2};
    RunDynamicSparseAttentionCase(c, DefaultCudaExecutionProvider(), OpTester::ExpectResult::kExpectFailure);
  }
  {
    SCOPED_TRACE("selected count exceeds row capacity");
    auto c = MakeSingleTokenSelectedOnlyCase();
    c.selected_counts = {3};
    RunDynamicSparseAttentionCase(c, DefaultCudaExecutionProvider(), OpTester::ExpectResult::kExpectFailure);
  }
  {
    SCOPED_TRACE("non-padding entry after selected count");
    auto c = MakeSingleTokenSelectedOnlyCase();
    c.selected_indices = {0, -1};
    RunDynamicSparseAttentionCase(c, DefaultCudaExecutionProvider(), OpTester::ExpectResult::kExpectFailure);
  }
  {
    SCOPED_TRACE("duplicate selected entry");
    auto c = MakeSingleTokenSelectedOnlyCase();
    c.selected_indices = {0, 0};
    c.selected_counts = {2};
    RunDynamicSparseAttentionCase(c, DefaultCudaExecutionProvider(), OpTester::ExpectResult::kExpectFailure);
  }
  {
    SCOPED_TRACE("duplicate selected entry in large set");
    constexpr int64_t selected_count = 4096;
    auto c = MakeSingleTokenSelectedOnlyCase();
    c.cache_sequence_length = selected_count;
    c.max_selected = selected_count;
    c.total_sequence_length = selected_count;
    c.past_key.assign(selected_count * c.head_size, 0.0f);
    c.past_value.assign(selected_count * c.head_size, 0.0f);
    c.selected_indices.resize(selected_count);
    std::iota(c.selected_indices.begin(), c.selected_indices.end(), 0);
    c.selected_indices.back() = c.selected_indices[c.selected_indices.size() - 2];
    c.selected_counts = {static_cast<int32_t>(selected_count)};
    c.seqlens_k = {static_cast<int32_t>(selected_count - 1)};
    c.expected_present_key = c.past_key;
    c.expected_present_value = c.past_value;
    RunDynamicSparseAttentionCase(
        c, DefaultCudaExecutionProvider(), OpTester::ExpectResult::kExpectFailure,
        "contains a duplicate active index");
  }
  {
    SCOPED_TRACE("selected entry outside main sequence");
    auto c = MakeSingleTokenSelectedOnlyCase();
    c.selected_indices = {1, -1};
    c.selected_counts = {1};
    RunDynamicSparseAttentionCase(c, DefaultCudaExecutionProvider(), OpTester::ExpectResult::kExpectFailure);
  }
  {
    SCOPED_TRACE("selected entry is non-causal");
    DynamicSparseAttentionCase c;
    c.sequence_length = 2;
    c.cache_sequence_length = 2;
    c.max_selected = 1;
    c.total_sequence_length = 2;
    c.query.assign(2 * 8, 0.0f);
    c.key.assign(2 * 8, 0.0f);
    c.value.assign(2 * 8, 1.0f);
    c.past_key.assign(2 * 8, 0.0f);
    c.past_value.assign(2 * 8, 0.0f);
    c.selected_indices = {1, 1};
    c.selected_counts = {1, 1};
    c.seqlens_k = {1};
    c.expected_output.assign(2 * 8, 0.0f);
    c.expected_present_key.assign(2 * 8, 0.0f);
    c.expected_present_value.assign(2 * 8, 1.0f);
    RunDynamicSparseAttentionCase(c, DefaultCudaExecutionProvider(), OpTester::ExpectResult::kExpectFailure,
                                  "must not refer to a future key");
  }
  {
    SCOPED_TRACE("per-batch length exceeds declared total length");
    auto c = MakeSingleTokenSelectedOnlyCase();
    c.cache_sequence_length = 3;
    c.total_sequence_length = 2;
    c.past_key.assign(3 * 8, 0.0f);
    c.past_value.assign(3 * 8, 0.0f);
    c.seqlens_k = {2};
    c.expected_present_key.assign(3 * 8, 0.0f);
    c.expected_present_value.assign(3 * 8, 0.0f);
    RunDynamicSparseAttentionCase(c, DefaultCudaExecutionProvider(), OpTester::ExpectResult::kExpectFailure,
                                  "incompatible with the current sequence");
  }
  {
    SCOPED_TRACE("committed cursor disagrees with seqlens_k and no validation_status output");
    auto c = MakeSingleTokenSelectedOnlyCase();
    c.cache_sequence_length = 2;
    c.total_sequence_length = 2;
    c.past_key.assign(16, 0.0f);
    c.past_value.assign(16, 0.0f);
    c.expected_present_key.assign(16, 0.0f);
    c.expected_present_value.assign(16, 0.0f);
    c.committed_length = 1;
    RunDynamicSparseAttentionCase(c, DefaultCudaExecutionProvider(), OpTester::ExpectResult::kExpectFailure,
                                  "committed_length is inconsistent");
  }
}

#ifndef ORT_NO_EXCEPTIONS
TEST(DynamicSparseAttentionTest, RejectsUnknownModeAndSource_CUDA) {
  auto cuda_ep_probe = DefaultCudaExecutionProvider();
  if (!cuda_ep_probe) {
    GTEST_SKIP() << "CUDA EP not available.";
  }
  cuda_ep_probe.reset();

  {
    SCOPED_TRACE("attention_mode");
    auto c = MakeSingleTokenSelectedOnlyCase();
    c.attention_mode = "dense";
    RunDynamicSparseAttentionCase(c, DefaultCudaExecutionProvider(), OpTester::ExpectResult::kExpectFailure);
  }
  {
    SCOPED_TRACE("selected_kv_source");
    auto c = MakeSingleTokenSelectedOnlyCase();
    c.selected_kv_source = "paged";
    RunDynamicSparseAttentionCase(c, DefaultCudaExecutionProvider(), OpTester::ExpectResult::kExpectFailure);
  }
}
#endif

// Tensors bound through IOBinding can start at any element offset inside a larger allocation, so the kernels
// must not assume more than element alignment from caller-provided buffers. The tests below place each such
// buffer at a misaligned address and expect the aligned-buffer results instead of cudaErrorMisalignedAddress.
namespace {

// Byte offsets of the caller-provided device buffers from a 256-byte aligned allocation.
struct BufferOffsets {
  size_t key_cache = 0;
  size_t value_cache = 0;
  size_t auxiliary_key = 0;
  size_t auxiliary_value = 0;
  size_t key_scale = 0;
  size_t value_scale = 0;
  size_t output = 0;
};

struct OffsetBufferCase {
  const char* name;
  BufferOffsets offsets;
};

OffsetBufferCase MisalignedBuffer(const char* name, size_t BufferOffsets::* buffer, size_t bytes) {
  OffsetBufferCase offset_case{name, {}};
  offset_case.offsets.*buffer = bytes;
  return offset_case;
}

// Offsets are the smallest that keep each buffer naturally aligned for its element type.
std::vector<OffsetBufferCase> MakeOffsetBufferCases(bool int8_cache, bool auxiliary) {
  const size_t cache_bytes = int8_cache ? 1 : 2;
  const size_t scale_bytes = 4;
  const size_t half_bytes = 2;
  std::vector<OffsetBufferCase> cases{
      {"aligned", {}},
      MisalignedBuffer("key_cache", &BufferOffsets::key_cache, cache_bytes),
      MisalignedBuffer("value_cache", &BufferOffsets::value_cache, cache_bytes),
      MisalignedBuffer("output", &BufferOffsets::output, half_bytes)};
  BufferOffsets all;
  all.key_cache = all.value_cache = cache_bytes;
  all.output = half_bytes;
  if (int8_cache) {
    cases.push_back(MisalignedBuffer("key_scale", &BufferOffsets::key_scale, scale_bytes));
    cases.push_back(MisalignedBuffer("value_scale", &BufferOffsets::value_scale, scale_bytes));
    all.key_scale = all.value_scale = scale_bytes;
    // 8-byte cache and 4-byte output alignment still serve the BF16-dequantizing prefill kernel, but not the 16-byte
    // cache copies and 8-byte output stores of the tensor-core INT8 prefill kernel.
    cases.push_back(MisalignedBuffer("key_cache_8_byte", &BufferOffsets::key_cache, 8));
    cases.push_back(MisalignedBuffer("value_cache_8_byte", &BufferOffsets::value_cache, 8));
    cases.push_back(MisalignedBuffer("output_4_byte", &BufferOffsets::output, 4));
  }
  if (auxiliary) {
    cases.push_back(MisalignedBuffer("auxiliary_key", &BufferOffsets::auxiliary_key, half_bytes));
    cases.push_back(MisalignedBuffer("auxiliary_value", &BufferOffsets::auxiliary_value, half_bytes));
    all.auxiliary_key = all.auxiliary_value = half_bytes;
  }
  cases.push_back({"all", all});
  return cases;
}

// Allocates device tensors whose data pointers sit a chosen number of bytes into their allocations.
class OffsetDeviceBuffers {
 public:
  OffsetDeviceBuffers(IExecutionProvider& ep, AllocatorPtr device_allocator, AllocatorPtr host_allocator)
      : ep_(ep), device_allocator_(std::move(device_allocator)), host_allocator_(std::move(host_allocator)) {}

  template <typename Element>
  OrtValue Empty(const TensorShape& shape, size_t byte_offset) {
    const size_t bytes = static_cast<size_t>(shape.Size()) * sizeof(Element);
    allocations_.push_back(IAllocator::MakeUniquePtr<uint8_t>(device_allocator_, bytes + byte_offset));
    uint8_t* base = allocations_.back().get();
    ORT_ENFORCE(reinterpret_cast<uintptr_t>(base) % 256 == 0, "Device allocation is not 256-byte aligned.");
    OrtValue value;
    Tensor::InitOrtValue(DataTypeImpl::GetType<Element>(), shape, base + byte_offset,
                         device_allocator_->Info(), value);
    return value;
  }

  template <typename Element>
  OrtValue FromHost(const std::vector<Element>& values, const TensorShape& shape, size_t byte_offset = 0) {
    OrtValue value = Empty<Element>(shape, byte_offset);
    Tensor host_tensor(DataTypeImpl::GetType<Element>(), shape, const_cast<Element*>(values.data()),
                       host_allocator_->Info());
    ORT_THROW_IF_ERROR(ep_.GetDataTransfer()->CopyTensor(host_tensor, *value.GetMutable<Tensor>()));
    return value;
  }

  template <typename Element>
  std::vector<Element> ToHost(const OrtValue& device_value) {
    const Tensor& device_tensor = device_value.Get<Tensor>();
    Tensor host_tensor(DataTypeImpl::GetType<Element>(), device_tensor.Shape(), host_allocator_);
    ORT_THROW_IF_ERROR(ep_.GetDataTransfer()->CopyTensor(device_tensor, host_tensor));
    const auto values = host_tensor.DataAsSpan<Element>();
    return std::vector<Element>(values.begin(), values.end());
  }

 private:
  IExecutionProvider& ep_;
  AllocatorPtr device_allocator_;
  AllocatorPtr host_allocator_;
  std::vector<IAllocatorUniquePtr<uint8_t>> allocations_;
};

template <typename Element>
float ElementToFloat(Element value) {
  if constexpr (std::is_arithmetic_v<Element>) {
    return static_cast<float>(value);
  } else {
    return value.ToFloat();
  }
}

template <typename Element>
void ExpectMatchesExpected(const std::vector<Element>& actual, const std::vector<float>& expected,
                           const char* name) {
  ASSERT_EQ(actual.size(), expected.size()) << name;
  // Like OpTester, compare against the expected values rounded to the tensor type.
  const std::vector<Element> rounded = ToTensorData<Element>(expected);
  for (size_t i = 0; i < actual.size(); ++i) {
    const float expected_value = ElementToFloat(rounded[i]);
    ASSERT_NEAR(ElementToFloat(actual[i]), expected_value, 0.005f + 0.01f * std::abs(expected_value))
        << name << " at " << i;
  }
}

// Runs the case through IOBinding with the cache buffers bound in place (present aliases past).
template <typename T, typename CacheT = T>
void RunCaseWithOffsetBuffers(const DynamicSparseAttentionCase& c, const BufferOffsets& offsets) {
  auto ep = DefaultCudaExecutionProvider();
  ASSERT_NE(ep, nullptr);

  const bool has_auxiliary = c.auxiliary_sequence_length > 0;
  const bool has_scales = !c.key_scale.empty();
  const int64_t query_count = c.batch_size * c.sequence_length;
  const TensorShape query_shape{c.batch_size, c.sequence_length, c.num_heads * c.head_size};
  const TensorShape kv_shape{c.batch_size, c.sequence_length, c.kv_num_heads * c.head_size};
  const TensorShape cache_shape{c.batch_size, c.kv_num_heads, c.cache_sequence_length, c.head_size};
  const TensorShape auxiliary_shape{c.batch_size, c.kv_num_heads, c.auxiliary_sequence_length, c.head_size};

  Model model("dynamic_sparse_attention_offset_buffers", true, ModelMetaData(), PathString(),
              IOnnxRuntimeOpSchemaRegistryList(), {{kOnnxDomain, 17}, {kMSDomain, 1}},
              {}, DefaultLoggingManager().DefaultLogger(), ModelOptions(true, true));
  auto& graph = model.MainGraph();
  const auto make_type = [](ONNX_NAMESPACE::TensorProto_DataType element_type) {
    ONNX_NAMESPACE::TypeProto type;
    type.mutable_tensor_type()->set_elem_type(element_type);
    return type;
  };
  const auto t_type = make_type(utils::ToTensorProtoElementType<T>());
  const auto cache_type = make_type(utils::ToTensorProtoElementType<CacheT>());
  const auto int32_type = make_type(ONNX_NAMESPACE::TensorProto_DataType_INT32);
  const auto float_type = make_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT);
  auto& empty = graph.GetOrCreateNodeArg("", nullptr);
  const auto arg = [&graph](const char* name, const ONNX_NAMESPACE::TypeProto& type) {
    return &graph.GetOrCreateNodeArg(name, &type);
  };

  std::vector<NodeArg*> inputs{
      arg("query", t_type),
      arg("key", t_type),
      arg("value", t_type),
      arg("past_key", cache_type),
      arg("past_value", cache_type),
      has_auxiliary ? arg("auxiliary_key", t_type) : &empty,
      has_auxiliary ? arg("auxiliary_value", t_type) : &empty,
      arg("selected_indices", int32_type),
      arg("selected_counts", int32_type),
      arg("seqlens_k", int32_type),
      arg("total_sequence_length", int32_type),
      &empty,  // cos_cache
      &empty,  // sin_cache
      &empty,  // position_ids
      &empty,  // q_norm_weight
      &empty,  // k_norm_weight
      c.head_sink.empty() ? &empty : arg("head_sink", t_type)};
  if (has_scales) {
    inputs.push_back(&empty);  // committed_length
    inputs.push_back(arg("key_scale", float_type));
    inputs.push_back(arg("value_scale", float_type));
  }
  std::vector<NodeArg*> outputs{
      arg("output", t_type), arg("present_key", cache_type), arg("present_value", cache_type)};
  auto& node = graph.AddNode("dynamic_sparse_attention", "DynamicSparseAttention", "",
                             inputs, outputs, nullptr, kMSDomain);
  node.AddAttribute("num_heads", c.num_heads);
  node.AddAttribute("kv_num_heads", c.kv_num_heads);
  node.AddAttribute("scale", c.scale);
  node.AddAttribute("local_window_size", c.local_window_size);
  node.AddAttribute("attention_mode", c.attention_mode);
  node.AddAttribute("selected_kv_source", c.selected_kv_source);
  node.AddAttribute("smooth_softmax", c.smooth_softmax);
  ASSERT_STATUS_OK(graph.Resolve());

  std::string model_data;
  ASSERT_TRUE(model.ToProto().SerializeToString(&model_data));
  SessionOptions session_options;
  InferenceSession session(session_options, GetEnvironment());
  IExecutionProvider* ep_ptr = ep.get();
  ASSERT_STATUS_OK(session.RegisterExecutionProvider(std::move(ep)));
  std::istringstream model_stream(model_data);
  ASSERT_STATUS_OK(session.Load(model_stream));
  ASSERT_STATUS_OK(session.Initialize());

  auto device_allocators = ep_ptr->CreatePreferredAllocators();
  auto device_allocator = std::find_if(device_allocators.begin(), device_allocators.end(), [](const auto& allocator) {
    return allocator->Info().device.Type() == OrtDevice::GPU &&
           allocator->Info().alloc_type != OrtAllocatorType::OrtReadOnlyAllocator &&
           allocator->Info().mem_type == OrtMemTypeDefault;
  });
  ASSERT_NE(device_allocator, device_allocators.end());
  auto allocator = session.GetAllocator((*device_allocator)->Info());
  ASSERT_NE(allocator, nullptr);
  auto cpu_allocator = TestCPUExecutionProvider()->CreatePreferredAllocators()[0];

  // Declared after the session so the device allocations are released before it is destroyed.
  OffsetDeviceBuffers buffers(*ep_ptr, allocator, cpu_allocator);
  std::unique_ptr<IOBinding> binding;
  ASSERT_STATUS_OK(session.NewIOBinding(&binding));
  const auto bind_input = [&](const char* name, const OrtValue& value) {
    ORT_THROW_IF_ERROR(binding->BindInput(name, value));
  };
  bind_input("query", buffers.FromHost(ToTensorData<T>(c.query), query_shape));
  bind_input("key", buffers.FromHost(ToTensorData<T>(c.key), kv_shape));
  bind_input("value", buffers.FromHost(ToTensorData<T>(c.value), kv_shape));
  OrtValue key_cache = buffers.FromHost(ToTensorData<CacheT>(c.past_key), cache_shape, offsets.key_cache);
  OrtValue value_cache = buffers.FromHost(ToTensorData<CacheT>(c.past_value), cache_shape, offsets.value_cache);
  bind_input("past_key", key_cache);
  bind_input("past_value", value_cache);
  if (has_auxiliary) {
    ASSERT_EQ(c.auxiliary_value.size(), c.auxiliary_key.size());
    bind_input("auxiliary_key",
               buffers.FromHost(ToTensorData<T>(c.auxiliary_key), auxiliary_shape, offsets.auxiliary_key));
    bind_input("auxiliary_value",
               buffers.FromHost(ToTensorData<T>(c.auxiliary_value), auxiliary_shape, offsets.auxiliary_value));
  }
  bind_input("selected_indices",
             buffers.FromHost(c.selected_indices, TensorShape{query_count, c.max_selected}));
  bind_input("selected_counts", buffers.FromHost(c.selected_counts, TensorShape{query_count}));
  bind_input("seqlens_k", buffers.FromHost(c.seqlens_k, TensorShape{c.batch_size}));
  std::vector<int32_t> total_length_data{c.total_sequence_length};
  OrtValue total_length_value;
  Tensor::InitOrtValue(DataTypeImpl::GetType<int32_t>(), TensorShape{}, total_length_data.data(),
                       cpu_allocator->Info(), total_length_value);
  bind_input("total_sequence_length", total_length_value);
  if (!c.head_sink.empty()) {
    bind_input("head_sink", buffers.FromHost(ToTensorData<T>(c.head_sink), TensorShape{c.num_heads}));
  }
  if (has_scales) {
    const TensorShape scale_shape{static_cast<int64_t>(c.key_scale.size())};
    bind_input("key_scale", buffers.FromHost(c.key_scale, scale_shape, offsets.key_scale));
    bind_input("value_scale", buffers.FromHost(c.value_scale, scale_shape, offsets.value_scale));
  }
  ASSERT_STATUS_OK(binding->BindOutput("output", buffers.Empty<T>(query_shape, offsets.output)));
  ASSERT_STATUS_OK(binding->BindOutput("present_key", key_cache));
  ASSERT_STATUS_OK(binding->BindOutput("present_value", value_cache));

  ASSERT_STATUS_OK(binding->SynchronizeInputs());
  RunOptions run_options;
  ASSERT_STATUS_OK(session.Run(run_options, *binding));
  ASSERT_STATUS_OK(binding->SynchronizeOutputs());

  const auto& results = binding->GetOutputs();
  ASSERT_EQ(results.size(), 3u);
  ExpectMatchesExpected(buffers.ToHost<T>(results[0]), c.expected_output, "output");
  ExpectMatchesExpected(buffers.ToHost<CacheT>(results[1]), c.expected_present_key, "present_key");
  ExpectMatchesExpected(buffers.ToHost<CacheT>(results[2]), c.expected_present_value, "present_value");
}

template <typename T, typename CacheT = T>
void ExpectMisalignedBuffersMatch(const DynamicSparseAttentionCase& c, bool int8_cache) {
  for (const auto& offset_case : MakeOffsetBufferCases(int8_cache, c.auxiliary_sequence_length > 0)) {
    SCOPED_TRACE(offset_case.name);
    RunCaseWithOffsetBuffers<T, CacheT>(c, offset_case.offsets);
    // A misaligned access poisons the CUDA context, so later cases would only add noise.
    if (::testing::Test::HasFailure()) return;
  }
}

}  // namespace

TEST(DynamicSparseAttentionTest, Int8CacheGroupedDecodeMisalignedBuffers_CUDA) {
  if (!DefaultCudaExecutionProvider()) GTEST_SKIP() << "CUDA EP not available.";
  for (bool bf16 : {true, false}) {
    if (bf16 && !CudaHasBF16Support()) continue;
    for (bool auxiliary : {false, true}) {
      SCOPED_TRACE("bf16=" + std::to_string(bf16) + ", auxiliary=" + std::to_string(auxiliary));
      // Twelve query heads share one KV head: the grouped decode kernel with INT8 vector staging.
      const auto c = MakeGroupedCacheCase(2, auxiliary, false, 1, 12, 1, true);
      if (bf16) {
        ExpectMisalignedBuffersMatch<BFloat16, int8_t>(c, true);
      } else {
        ExpectMisalignedBuffersMatch<MLFloat16, int8_t>(c, true);
      }
      if (::testing::Test::HasFailure()) return;
    }
  }
}

TEST(DynamicSparseAttentionTest, Int8CachePrefillMisalignedBuffers_CUDA) {
  if (!DefaultCudaExecutionProvider()) GTEST_SKIP() << "CUDA EP not available.";
  if (!CudaHasBF16Support()) GTEST_SKIP() << "CUDA device does not support BFloat16.";
  // 16-byte cache / 8-byte output aligned buffers use the tensor-core INT8 prefill kernel, 8-byte / 4-byte aligned ones
  // the BF16-dequantizing kernel and misaligned ones must fall back to the generic kernels.
  ExpectMisalignedBuffersMatch<BFloat16, int8_t>(MakeSelectedOnlyPrefillCase(true), true);
}

TEST(DynamicSparseAttentionTest, Int8CacheDecodeMisalignedBuffers_CUDA) {
  if (!DefaultCudaExecutionProvider()) GTEST_SKIP() << "CUDA EP not available.";
  if (!CudaHasBF16Support()) GTEST_SKIP() << "CUDA device does not support BFloat16.";
  // 16-byte aligned buffers use the split-K tensor-core INT8 decode kernel; misaligned ones must fall back to the
  // CUDA-core grouped decode kernel.
  ExpectMisalignedBuffersMatch<BFloat16, int8_t>(MakeSelectedOnlyPrefillCase(true, 24, 509, false, 3), true);
}

TEST(DynamicSparseAttentionTest, FloatingCacheGroupedDecodeMisalignedBuffers_CUDA) {
  if (!DefaultCudaExecutionProvider()) GTEST_SKIP() << "CUDA EP not available.";
  for (bool bf16 : {true, false}) {
    if (bf16 && !CudaHasBF16Support()) continue;
    for (bool auxiliary : {false, true}) {
      SCOPED_TRACE("bf16=" + std::to_string(bf16) + ", auxiliary=" + std::to_string(auxiliary));
      const auto c = MakeGroupedCacheCase(2, auxiliary, true, 1, 12, 1);
      if (bf16) {
        ExpectMisalignedBuffersMatch<BFloat16>(c, false);
      } else {
        ExpectMisalignedBuffersMatch<MLFloat16>(c, false);
      }
      if (::testing::Test::HasFailure()) return;
    }
  }
}

TEST(DynamicSparseAttentionTest, FloatingCachePrefillMisalignedBuffers_CUDA) {
  if (!DefaultCudaExecutionProvider()) GTEST_SKIP() << "CUDA EP not available.";
  if (CudaHasBF16Support()) {
    SCOPED_TRACE("bf16 selected-only without sink");
    // Aligned buffers use the tensor-core prefill kernel; misaligned ones fall back to grouped prefill.
    ExpectMisalignedBuffersMatch<BFloat16>(MakeSelectedOnlyPrefillCase(false), false);
    if (::testing::Test::HasFailure()) return;
  }
  for (bool bf16 : {true, false}) {
    if (bf16 && !CudaHasBF16Support()) continue;
    for (bool auxiliary : {false, true}) {
      SCOPED_TRACE("grouped prefill: bf16=" + std::to_string(bf16) + ", auxiliary=" + std::to_string(auxiliary));
      const auto c = MakeGroupedCacheCase(9, auxiliary, true, 2, 20, 2);
      if (bf16) {
        ExpectMisalignedBuffersMatch<BFloat16>(c, false);
      } else {
        ExpectMisalignedBuffersMatch<MLFloat16>(c, false);
      }
      if (::testing::Test::HasFailure()) return;
    }
  }
}

TEST(DynamicSparseAttentionTest, Fp32QkNormRotaryAndOutputGate_CUDA) {
  auto cuda_ep = DefaultCudaExecutionProvider();
  if (!cuda_ep) GTEST_SKIP() << "CUDA EP not available.";
  if (!CudaHasBF16Support()) GTEST_SKIP() << "CUDA device does not support BFloat16.";

  auto run_case = [](int64_t seq_len, bool int8_cache) {
    constexpr int64_t kBatch = 1;
    constexpr int64_t kHeads = 16;
    constexpr int64_t kKvHeads = 2;
    constexpr int64_t kHeadDim = 256;
    constexpr int64_t kRotaryDim = 64;
    constexpr int64_t kPastLen = 32;
    const int64_t total_len = kPastLen + seq_len;
    const int64_t max_sel = std::min<int64_t>(total_len, 48);

    std::mt19937 rng(static_cast<unsigned>(seq_len * 131 + (int8_cache ? 17 : 3)));
    std::uniform_real_distribution<float> dist(-0.8f, 0.8f);
    std::uniform_real_distribution<float> scale_dist(0.01f, 0.04f);

    DynamicSparseAttentionCase c;
    c.batch_size = kBatch;
    c.sequence_length = seq_len;
    c.num_heads = kHeads;
    c.kv_num_heads = kKvHeads;
    c.head_size = kHeadDim;
    c.cache_sequence_length = total_len;
    c.max_selected = max_sel;
    c.total_sequence_length = static_cast<int32_t>(total_len);
    c.scale = 0.0625f;
    c.do_rotary = 1;
    c.rotary_cache_length = total_len + 4;
    c.rotary_half_dim = kRotaryDim / 2;
    c.rotary_fp32 = true;
    c.norm_fp32 = true;
    c.seqlens_k = {static_cast<int32_t>(total_len - 1)};
    c.output_abs_tolerance = 0.03f;
    c.output_rel_tolerance = 0.03f;

    c.query.resize(static_cast<size_t>(seq_len * kHeads * kHeadDim));
    c.key.resize(static_cast<size_t>(seq_len * kKvHeads * kHeadDim));
    c.value.resize(static_cast<size_t>(seq_len * kKvHeads * kHeadDim));
    c.output_gate.resize(c.query.size());
    for (float& x : c.query) x = BFloat16(dist(rng)).ToFloat();
    for (float& x : c.key) x = BFloat16(dist(rng)).ToFloat();
    for (float& x : c.value) x = BFloat16(dist(rng)).ToFloat();
    for (float& x : c.output_gate) x = BFloat16(dist(rng) * 2.0f).ToFloat();

    c.q_norm_weight.resize(kHeadDim);
    c.k_norm_weight.resize(kHeadDim);
    for (int64_t d = 0; d < kHeadDim; ++d) {
      c.q_norm_weight[static_cast<size_t>(d)] = 0.75f + 0.5f * static_cast<float>(d) / static_cast<float>(kHeadDim);
      c.k_norm_weight[static_cast<size_t>(d)] = 1.25f - 0.5f * static_cast<float>(d) / static_cast<float>(kHeadDim);
    }

    c.cos_cache.resize(static_cast<size_t>(c.rotary_cache_length * c.rotary_half_dim));
    c.sin_cache.resize(c.cos_cache.size());
    for (int64_t p = 0; p < c.rotary_cache_length; ++p) {
      for (int64_t d = 0; d < c.rotary_half_dim; ++d) {
        const double angle = static_cast<double>(p) * std::pow(10000.0, -2.0 * static_cast<double>(d) / kRotaryDim);
        c.cos_cache[static_cast<size_t>(p * c.rotary_half_dim + d)] = static_cast<float>(std::cos(angle));
        c.sin_cache[static_cast<size_t>(p * c.rotary_half_dim + d)] = static_cast<float>(std::sin(angle));
      }
    }
    c.position_ids.resize(static_cast<size_t>(seq_len));
    for (int64_t s = 0; s < seq_len; ++s) c.position_ids[static_cast<size_t>(s)] = kPastLen + s;

    c.past_key.resize(static_cast<size_t>(kKvHeads * total_len * kHeadDim), 0.0f);
    c.past_value.resize(c.past_key.size(), 0.0f);
    if (int8_cache) {
      c.key_scale.resize(static_cast<size_t>(kKvHeads * kHeadDim));
      c.value_scale.resize(static_cast<size_t>(kKvHeads * kHeadDim));
      for (size_t i = 0; i < c.key_scale.size(); ++i) {
        c.key_scale[i] = scale_dist(rng);
        c.value_scale[i] = scale_dist(rng);
      }
      for (int64_t kh = 0; kh < kKvHeads; ++kh) {
        for (int64_t p = 0; p < kPastLen; ++p) {
          for (int64_t d = 0; d < kHeadDim; ++d) {
            const size_t off = static_cast<size_t>((kh * total_len + p) * kHeadDim + d);
            c.past_key[off] = static_cast<float>(static_cast<int>(rng() % 121) - 60);
            c.past_value[off] = static_cast<float>(static_cast<int>(rng() % 121) - 60);
          }
        }
      }
    } else {
      for (int64_t kh = 0; kh < kKvHeads; ++kh) {
        for (int64_t p = 0; p < kPastLen; ++p) {
          for (int64_t d = 0; d < kHeadDim; ++d) {
            const size_t off = static_cast<size_t>((kh * total_len + p) * kHeadDim + d);
            c.past_key[off] = MLFloat16(dist(rng)).ToFloat();
            c.past_value[off] = MLFloat16(dist(rng)).ToFloat();
          }
        }
      }
    }

    c.selected_indices.assign(static_cast<size_t>(seq_len * max_sel), -1);
    c.selected_counts.resize(static_cast<size_t>(seq_len));
    for (int64_t s = 0; s < seq_len; ++s) {
      const int32_t cnt = static_cast<int32_t>(std::min<int64_t>(max_sel, kPastLen + s + 1));
      c.selected_counts[static_cast<size_t>(s)] = cnt;
      for (int32_t j = 0; j < cnt; ++j) {
        c.selected_indices[static_cast<size_t>(s * max_sel + j)] = static_cast<int32_t>(kPastLen + s) - cnt + 1 + j;
      }
    }

    auto norm_and_rotary = [&](const float* src, const std::vector<float>& nw, int64_t pos) {
      std::vector<float> out(kHeadDim);
      float sq = 0.0f;
      for (int64_t d = 0; d < kHeadDim; ++d) sq += src[d] * src[d];
      const float inv = 1.0f / std::sqrt(sq / static_cast<float>(kHeadDim) + c.qk_norm_epsilon);
      for (int64_t d = 0; d < kHeadDim; ++d) out[d] = src[d] * inv * nw[static_cast<size_t>(d)];
      std::vector<float> rot = out;
      const int64_t half = kRotaryDim / 2;
      for (int64_t d = 0; d < half; ++d) {
        const float co = c.cos_cache[static_cast<size_t>(pos * half + d)];
        const float si = c.sin_cache[static_cast<size_t>(pos * half + d)];
        rot[static_cast<size_t>(d)] = out[static_cast<size_t>(d)] * co - out[static_cast<size_t>(d + half)] * si;
        rot[static_cast<size_t>(d + half)] = out[static_cast<size_t>(d + half)] * co + out[static_cast<size_t>(d)] * si;
      }
      return rot;
    };

    c.expected_present_key = c.past_key;
    c.expected_present_value = c.past_value;
    for (int64_t s = 0; s < seq_len; ++s) {
      for (int64_t kh = 0; kh < kKvHeads; ++kh) {
        const auto rk = norm_and_rotary(&c.key[static_cast<size_t>((s * kKvHeads + kh) * kHeadDim)],
                                        c.k_norm_weight, c.position_ids[static_cast<size_t>(s)]);
        for (int64_t d = 0; d < kHeadDim; ++d) {
          const size_t dst = static_cast<size_t>((kh * total_len + kPastLen + s) * kHeadDim + d);
          const float v = c.value[static_cast<size_t>((s * kKvHeads + kh) * kHeadDim + d)];
          if (int8_cache) {
            const size_t ch = static_cast<size_t>(kh * kHeadDim + d);
            c.expected_present_key[dst] =
                std::nearbyint(std::clamp(rk[static_cast<size_t>(d)] / c.key_scale[ch], -128.0f, 127.0f));
            c.expected_present_value[dst] =
                std::nearbyint(std::clamp(v / c.value_scale[ch], -128.0f, 127.0f));
          } else {
            c.expected_present_key[dst] = MLFloat16(rk[static_cast<size_t>(d)]).ToFloat();
            c.expected_present_value[dst] = MLFloat16(v).ToFloat();
          }
        }
      }
    }

    c.expected_output.assign(c.query.size(), 0.0f);
    const int64_t group = kHeads / kKvHeads;
    for (int64_t s = 0; s < seq_len; ++s) {
      const int32_t cnt = c.selected_counts[static_cast<size_t>(s)];
      for (int64_t h = 0; h < kHeads; ++h) {
        const int64_t kh = h / group;
        const auto rq = norm_and_rotary(&c.query[static_cast<size_t>((s * kHeads + h) * kHeadDim)],
                                        c.q_norm_weight, c.position_ids[static_cast<size_t>(s)]);
        std::vector<float> logits(static_cast<size_t>(cnt), -FLT_MAX);
        float max_l = -FLT_MAX;
        for (int32_t j = 0; j < cnt; ++j) {
          const int32_t pos = c.selected_indices[static_cast<size_t>(s * max_sel + j)];
          float dot = 0.0f;
          for (int64_t d = 0; d < kHeadDim; ++d) {
            const size_t koff = static_cast<size_t>((kh * total_len + pos) * kHeadDim + d);
            const float kv = int8_cache ? c.expected_present_key[koff] * c.key_scale[static_cast<size_t>(kh * kHeadDim + d)]
                                        : c.expected_present_key[koff];
            dot += rq[static_cast<size_t>(d)] * kv;
          }
          logits[static_cast<size_t>(j)] = dot * c.scale;
          max_l = std::max(max_l, logits[static_cast<size_t>(j)]);
        }
        float sum = 0.0f;
        for (float& l : logits) {
          l = std::exp(l - max_l);
          sum += l;
        }
        for (int64_t d = 0; d < kHeadDim; ++d) {
          float acc = 0.0f;
          for (int32_t j = 0; j < cnt; ++j) {
            const int32_t pos = c.selected_indices[static_cast<size_t>(s * max_sel + j)];
            const size_t voff = static_cast<size_t>((kh * total_len + pos) * kHeadDim + d);
            const float vv = int8_cache ? c.expected_present_value[voff] * c.value_scale[static_cast<size_t>(kh * kHeadDim + d)]
                                        : c.expected_present_value[voff];
            acc += (logits[static_cast<size_t>(j)] / sum) * vv;
          }
          const size_t ooff = static_cast<size_t>((s * kHeads + h) * kHeadDim + d);
          const float g = 1.0f / (1.0f + std::exp(-c.output_gate[ooff]));
          c.expected_output[ooff] = BFloat16(acc * g).ToFloat();
        }
      }
    }

    if (int8_cache) {
      RunDynamicSparseAttentionCase<BFloat16, int8_t>(c, DefaultCudaExecutionProvider());
    } else {
      RunDynamicSparseAttentionCase<BFloat16, MLFloat16>(c, DefaultCudaExecutionProvider());
    }
  };

  for (int64_t seq_len : {int64_t{8}, int64_t{16}}) {
    SCOPED_TRACE("seq_len=" + std::to_string(seq_len) + " int8_cache=true");
    run_case(seq_len, true);
    SCOPED_TRACE("seq_len=" + std::to_string(seq_len) + " int8_cache=false");
    run_case(seq_len, false);
  }
}

#endif  // USE_CUDA

#ifdef USE_WEBGPU

TEST(DynamicSparseAttentionTest, RejectsMixedFloatingPointTypes_WebGPU) {
  auto webgpu_ep = DefaultWebGpuExecutionProvider();
  if (!webgpu_ep) {
    GTEST_SKIP() << "WebGPU EP not available.";
  }
  const auto c = MakeSingleTokenSelectedValueCase();
  RunDynamicSparseAttentionCase<float, MLFloat16, MLFloat16>(
      c, std::move(webgpu_ep), OpTester::ExpectResult::kExpectFailure,
      "WebGPU floating-point input types must match the query");
  RunDynamicSparseAttentionCase<MLFloat16, float, float>(
      c, DefaultWebGpuExecutionProvider(), OpTester::ExpectResult::kExpectFailure,
      "WebGPU floating-point input types must match the query");
}

TEST(DynamicSparseAttentionTest, RejectsCudaValidationOptions_WebGPU) {
  for (bool committed : {false, true}) {
    auto webgpu_ep = DefaultWebGpuExecutionProvider();
    if (!webgpu_ep) GTEST_SKIP() << "WebGPU EP not available.";
    auto c = MakeSingleTokenSelectedOnlyCase();
    if (committed) {
      c.committed_length = 0;
    } else {
      c.expected_validation_status = 0;
    }
    RunDynamicSparseAttentionCase<float>(
        c, std::move(webgpu_ep), OpTester::ExpectResult::kExpectFailure,
        committed ? "committed_length is only supported by CUDA" : "validation_status is only supported by CUDA");
  }
}

// An explicit native k_cache_format must describe the bound cache tensors; WebGPU does not convert them.
TEST(DynamicSparseAttentionTest, RejectsNativeCacheFormatOfAnotherType_WebGPU) {
  auto webgpu_ep = DefaultWebGpuExecutionProvider();
  if (!webgpu_ep) GTEST_SKIP() << "WebGPU EP not available.";
  auto c = MakeSingleTokenSelectedOnlyCase();
  c.k_cache_format = "fp16";
  RunDynamicSparseAttentionCase<float>(c, std::move(webgpu_ep), OpTester::ExpectResult::kExpectFailure,
                                       "k_cache_format / v_cache_format do not match the cache element types");
}

TEST(DynamicSparseAttentionTest, TokenDecodeWithAliasedCache_WebGPU) {
  auto webgpu_ep = DefaultWebGpuExecutionProvider();
  if (!webgpu_ep) {
    GTEST_SKIP() << "WebGPU EP not available.";
  }

  RunTokenDecodeWithAliasedCache(std::move(webgpu_ep));
}

TEST(DynamicSparseAttentionTest, SelectedOnlyGqaCacheAppend_Float16_WebGPU) {
  auto webgpu_ep = DefaultWebGpuExecutionProvider();
  if (!webgpu_ep) {
    GTEST_SKIP() << "WebGPU EP not available.";
  }

  DynamicSparseAttentionCase c;
  c.sequence_length = 2;
  c.num_heads = 2;
  c.cache_sequence_length = 3;
  c.max_selected = 3;
  c.total_sequence_length = 3;
  c.query.assign(2 * 2 * 8, 0.0f);
  c.key.assign(2 * 8, 0.0f);
  c.value.insert(c.value.end(), 8, 3.0f);
  c.value.insert(c.value.end(), 8, 5.0f);
  c.past_key.assign(3 * 8, 0.0f);
  c.past_value.assign(3 * 8, 0.0f);
  std::fill_n(c.past_value.begin(), 8, 1.0f);
  c.selected_indices = {0, -1, -1,
                        0, 2, -1};
  c.selected_counts = {1, 2};
  c.seqlens_k = {2};
  c.expected_output.insert(c.expected_output.end(), 2 * 8, 1.0f);
  c.expected_output.insert(c.expected_output.end(), 2 * 8, 3.0f);
  c.expected_present_key.assign(3 * 8, 0.0f);
  c.expected_present_value.insert(c.expected_present_value.end(), 8, 1.0f);
  c.expected_present_value.insert(c.expected_present_value.end(), 8, 3.0f);
  c.expected_present_value.insert(c.expected_present_value.end(), 8, 5.0f);

  RunDynamicSparseAttentionCase(c, std::move(webgpu_ep));
}

TEST(DynamicSparseAttentionTest, SelectedOnly_Float32_WebGPU) {
  auto webgpu_ep = DefaultWebGpuExecutionProvider();
  if (!webgpu_ep) {
    GTEST_SKIP() << "WebGPU EP not available.";
  }

  RunDynamicSparseAttentionCase<float>(MakeSingleTokenSelectedValueCase(), std::move(webgpu_ep));
}

TEST(DynamicSparseAttentionTest, SelectedOnlySmoothSoftmax_WebGPU) {
  auto webgpu_ep = DefaultWebGpuExecutionProvider();
  if (!webgpu_ep) {
    GTEST_SKIP() << "WebGPU EP not available.";
  }

  auto c = MakeSingleTokenSelectedValueCase(4.0f);
  c.smooth_softmax = 1;
  c.expected_output.assign(8, 2.0f);
  RunDynamicSparseAttentionCase(c, std::move(webgpu_ep));
}

TEST(DynamicSparseAttentionTest, ZeroWidthSelectionProducesZero_WebGPU) {
  auto webgpu_ep = DefaultWebGpuExecutionProvider();
  if (!webgpu_ep) {
    GTEST_SKIP() << "WebGPU EP not available.";
  }

  auto c = MakeSingleTokenSelectedOnlyCase();
  c.max_selected = 0;
  c.selected_indices.clear();
  c.selected_counts = {0};
  RunDynamicSparseAttentionCase(c, std::move(webgpu_ep));
}

TEST(DynamicSparseAttentionTest, LocalPlusSelectedAuxiliaryJointSoftmaxSharedKv_WebGPU) {
  auto webgpu_ep = DefaultWebGpuExecutionProvider();
  if (!webgpu_ep) {
    GTEST_SKIP() << "WebGPU EP not available.";
  }

  DynamicSparseAttentionCase c;
  c.attention_mode = "local_plus_selected";
  c.selected_kv_source = "auxiliary";
  c.local_window_size = 1;
  c.auxiliary_kv_shared = 1;
  c.auxiliary_sequence_length = 2;
  c.query.assign(8, 0.0f);
  c.key.assign(8, 0.0f);
  c.value.assign(8, 2.0f);
  c.past_key.assign(8, 0.0f);
  c.past_value.assign(8, 0.0f);
  c.auxiliary_key.insert(c.auxiliary_key.end(), 8, 4.0f);
  c.auxiliary_key.insert(c.auxiliary_key.end(), 8, 8.0f);
  c.selected_indices = {1};
  c.selected_counts = {1};
  c.seqlens_k = {0};
  c.head_sink = {0.0f};
  c.expected_output.assign(8, 10.0f / 3.0f);
  c.expected_present_key = c.key;
  c.expected_present_value = c.value;

  RunDynamicSparseAttentionCase(c, std::move(webgpu_ep));
}

TEST(DynamicSparseAttentionTest, PacksSelectionInputsAtStorageBufferLimit_WebGPU) {
  ConfigOptions config_options;
  ASSERT_STATUS_OK(
      config_options.AddConfigEntry(webgpu::options::kMaxStorageBuffersPerShaderStage, "8"));
  auto webgpu_ep = WebGpuExecutionProviderWithOptions(config_options);
  if (!webgpu_ep) {
    GTEST_SKIP() << "WebGPU EP not available.";
  }

  DynamicSparseAttentionCase c;
  c.attention_mode = "local_plus_selected";
  c.selected_kv_source = "auxiliary";
  c.local_window_size = 1;
  c.auxiliary_kv_shared = 1;
  c.auxiliary_sequence_length = 2;
  c.query.assign(8, 0.0f);
  c.key.assign(8, 0.0f);
  c.value.assign(8, 2.0f);
  c.past_key.assign(8, 0.0f);
  c.past_value.assign(8, 0.0f);
  c.auxiliary_key.assign(16, 4.0f);
  // Reading the count at offset zero would select no auxiliary rows.
  c.selected_indices = {0};
  c.selected_counts = {1};
  c.seqlens_k = {0};
  c.head_sink = {0.0f};
  // Equal logits for local V=2, auxiliary V=4 and the zero-valued sink.
  c.expected_output.assign(8, 2.0f);
  c.expected_present_key = c.key;
  c.expected_present_value = c.value;

  RunDynamicSparseAttentionCase(c, std::move(webgpu_ep));

  // A distinct value adds a tenth binding, requiring all three metadata tensors to share storage.
  c.auxiliary_kv_shared = 0;
  c.auxiliary_value.assign(16, 7.0f);
  c.selected_indices = {1};  // Keep the index distinct from seqlens_k.
  c.expected_output.assign(8, 3.0f);
  RunDynamicSparseAttentionCase(c, WebGpuExecutionProviderWithOptions(config_options));
}

TEST(DynamicSparseAttentionTest, PaddingZeroAndOutOfRangeSelectionsAreGuarded_WebGPU) {
  auto webgpu_ep = DefaultWebGpuExecutionProvider();
  if (!webgpu_ep) {
    GTEST_SKIP() << "WebGPU EP not available.";
  }

  DynamicSparseAttentionCase c;
  c.sequence_length = 3;
  c.cache_sequence_length = 3;
  c.max_selected = 2;
  c.total_sequence_length = 3;
  c.query.assign(3 * 8, 0.0f);
  c.key.assign(3 * 8, 0.0f);
  c.value.insert(c.value.end(), 8, 2.0f);
  c.value.insert(c.value.end(), 8, 4.0f);
  c.value.insert(c.value.end(), 8, 6.0f);
  c.past_key.assign(3 * 8, 0.0f);
  c.past_value.assign(3 * 8, 0.0f);
  c.selected_indices = {0, -1,
                        -1, -1,
                        99, -1};
  c.selected_counts = {1, 0, 1};
  c.seqlens_k = {2};
  c.expected_output.insert(c.expected_output.end(), 8, 2.0f);
  c.expected_output.insert(c.expected_output.end(), 2 * 8, 0.0f);
  c.expected_present_key = c.key;
  c.expected_present_value = c.value;

  RunDynamicSparseAttentionCase<float>(c, std::move(webgpu_ep));
}

TEST(DynamicSparseAttentionTest, PackedQkvSelectedOnly_WebGPU) {
  auto webgpu_ep = DefaultWebGpuExecutionProvider();
  if (!webgpu_ep) {
    GTEST_SKIP() << "WebGPU EP not available.";
  }

  DynamicSparseAttentionCase c;
  c.packed_qkv = true;
  c.num_heads = 2;
  c.query.assign(2 * 8, 0.0f);
  c.query.insert(c.query.end(), 8, 0.0f);
  c.query.insert(c.query.end(), 8, 6.0f);
  c.past_key.assign(8, 0.0f);
  c.past_value.assign(8, 0.0f);
  c.selected_indices = {0};
  c.selected_counts = {1};
  c.seqlens_k = {0};
  c.expected_output.assign(2 * 8, 6.0f);
  c.expected_present_key.assign(8, 0.0f);
  c.expected_present_value.assign(8, 6.0f);

  RunDynamicSparseAttentionCase(c, std::move(webgpu_ep));
}

TEST(DynamicSparseAttentionTest, QkRmsNormPartialInterleavedRotary_WebGPU) {
  auto webgpu_ep = DefaultWebGpuExecutionProvider();
  if (!webgpu_ep) {
    GTEST_SKIP() << "WebGPU EP not available.";
  }

  DynamicSparseAttentionCase c;
  c.head_size = 16;
  c.cache_sequence_length = 2;
  c.max_selected = 2;
  c.total_sequence_length = 2;
  c.scale = 0.1f;
  c.do_rotary = 1;
  c.rotary_interleaved = 1;
  c.rotary_offset = 8;
  c.rotary_cache_length = 2;
  c.rotary_half_dim = 4;
  c.query.assign(16, 0.0f);
  c.key.assign(16, 0.0f);
  std::fill_n(c.query.begin(), 8, 1.0f);
  std::fill_n(c.key.begin(), 8, 1.0f);
  for (int i = 8; i < 16; i += 2) {
    c.query[i] = 1.0f;
    c.key[i] = 1.0f;
  }
  c.value.assign(16, 3.0f);
  c.past_key.assign(2 * 16, 0.0f);
  for (int i = 8; i < 16; i += 2) {
    c.past_key[i] = 2.0f;
  }
  c.past_value.assign(2 * 16, 0.0f);
  std::fill_n(c.past_value.begin(), 16, 1.0f);
  c.selected_indices = {0, 1};
  c.selected_counts = {2};
  c.seqlens_k = {1};
  c.q_norm_weight.assign(16, 1.0f);
  c.k_norm_weight.assign(16, 1.0f);
  c.cos_cache = {1.0f, 1.0f, 1.0f, 1.0f,
                 0.0f, 0.0f, 0.0f, 0.0f};
  c.sin_cache = {0.0f, 0.0f, 0.0f, 0.0f,
                 1.0f, 1.0f, 1.0f, 1.0f};
  const float inverse_rms = 1.0f / std::sqrt(0.75f + c.qk_norm_epsilon);
  const float current_logit = c.scale * 12.0f * inverse_rms * inverse_rms;
  const float current_weight = std::exp(current_logit);
  c.expected_output.assign(16, (1.0f + 3.0f * current_weight) / (1.0f + current_weight));
  c.expected_present_key = c.past_key;
  for (int i = 0; i < 8; ++i) {
    c.expected_present_key[16 + i] = inverse_rms;
  }
  for (int i = 8; i < 16; i += 2) {
    c.expected_present_key[16 + i] = 0.0f;
    c.expected_present_key[16 + i + 1] = inverse_rms;
  }
  c.expected_present_value = c.past_value;
  std::fill(c.expected_present_value.begin() + 16, c.expected_present_value.end(), 3.0f);

  RunDynamicSparseAttentionCase<float>(c, std::move(webgpu_ep));

  // Explicit positions add a ninth binding to the K/V append stage.
  c.position_ids = {1};
  ConfigOptions options;
  ASSERT_STATUS_OK(options.AddConfigEntry(webgpu::options::kMaxStorageBuffersPerShaderStage, "8"));
  RunDynamicSparseAttentionCase<float>(c, WebGpuExecutionProviderWithOptions(options));
}

TEST(DynamicSparseAttentionTest, ExplicitPositionIdsApplyToQueryAndNewKey_WebGPU) {
  auto webgpu_ep = DefaultWebGpuExecutionProvider();
  if (!webgpu_ep) {
    GTEST_SKIP() << "WebGPU EP not available.";
  }

  DynamicSparseAttentionCase c;
  c.cache_sequence_length = 2;
  c.max_selected = 2;
  c.total_sequence_length = 2;
  c.do_rotary = 1;
  c.rotary_cache_length = 2;
  c.rotary_half_dim = 4;
  c.query.assign(8, 0.0f);
  c.query[0] = 1.0f;
  c.key.assign(8, 0.0f);
  c.key[0] = 1.0f;
  c.value.assign(8, 6.0f);
  c.past_key.assign(2 * 8, 0.0f);
  c.past_key[4] = 1.0f;
  c.past_value.assign(2 * 8, 0.0f);
  std::fill_n(c.past_value.begin(), 8, 2.0f);
  c.selected_indices = {0, 1};
  c.selected_counts = {2};
  c.seqlens_k = {1};
  c.cos_cache = {1.0f, 1.0f, 1.0f, 1.0f,
                 0.0f, 0.0f, 0.0f, 0.0f};
  c.sin_cache = {0.0f, 0.0f, 0.0f, 0.0f,
                 1.0f, 1.0f, 1.0f, 1.0f};
  c.position_ids = {0};
  const float current_weight = std::exp(1.0f);
  c.expected_output.assign(8, (2.0f + 6.0f * current_weight) / (1.0f + current_weight));
  c.expected_present_key = c.past_key;
  c.expected_present_key[8] = 1.0f;
  c.expected_present_value = c.past_value;
  std::fill(c.expected_present_value.begin() + 8, c.expected_present_value.end(), 6.0f);

  RunDynamicSparseAttentionCase<float>(c, std::move(webgpu_ep));
}

TEST(DynamicSparseAttentionTest, PositionIdsWithNonzeroHighWordAreIgnored_WebGPU) {
  auto webgpu_ep = DefaultWebGpuExecutionProvider();
  if (!webgpu_ep) {
    GTEST_SKIP() << "WebGPU EP not available.";
  }

  DynamicSparseAttentionCase c;
  c.cache_sequence_length = 2;
  c.max_selected = 2;
  c.total_sequence_length = 2;
  c.do_rotary = 1;
  c.rotary_cache_length = 2;
  c.rotary_half_dim = 4;
  c.query.assign(8, 0.0f);
  c.query[0] = 1.0f;
  c.key.assign(8, 0.0f);
  c.key[0] = 1.0f;
  c.value.assign(8, 6.0f);
  c.past_key.assign(2 * 8, 0.0f);
  c.past_key[4] = 1.0f;
  c.past_value.assign(2 * 8, 0.0f);
  std::fill_n(c.past_value.begin(), 8, 2.0f);
  c.selected_indices = {0, 1};
  c.selected_counts = {2};
  c.seqlens_k = {1};
  c.cos_cache = {1.0f, 1.0f, 1.0f, 1.0f,
                 0.0f, 0.0f, 0.0f, 0.0f};
  c.sin_cache = {0.0f, 0.0f, 0.0f, 0.0f,
                 1.0f, 1.0f, 1.0f, 1.0f};
  c.position_ids = {(int64_t{1} << 32) + 1};
  const float current_weight = std::exp(1.0f);
  c.expected_output.assign(8, (2.0f + 6.0f * current_weight) / (1.0f + current_weight));
  c.expected_present_key = c.past_key;
  c.expected_present_key[8] = 1.0f;
  c.expected_present_value = c.past_value;
  std::fill(c.expected_present_value.begin() + 8, c.expected_present_value.end(), 6.0f);

  RunDynamicSparseAttentionCase<float>(c, std::move(webgpu_ep));
}

#endif  // USE_WEBGPU

}  // namespace test
}  // namespace onnxruntime
