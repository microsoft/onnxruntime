// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "default_providers.h"
#include "test/common/tensor_op_test_utils.h"
#include "test/providers/provider_test_utils.h"
#include "test/util/include/asserts.h"

#ifdef USE_WEBGPU
#include "core/providers/webgpu/webgpu_provider_options.h"
#include "core/session/onnxruntime_session_options_config_keys.h"
#endif

namespace onnxruntime {
namespace test {

namespace {

constexpr int kHeadSize = 8;
constexpr int kBlockSize = 16;
constexpr int kCacheElementCount = kBlockSize * kHeadSize;
constexpr int kCacheElems = kCacheElementCount;

std::vector<MLFloat16> HalfVector(float value, int count = kHeadSize) {
  return std::vector<MLFloat16>(count, MLFloat16(value));
}

void AddAttributes(OpTester& tester) {
  tester.AddAttribute<int64_t>("num_heads", 1);
  tester.AddAttribute<int64_t>("kv_num_heads", 1);
}

void AddSingleTokenPrefix(OpTester& tester,
                          const std::vector<MLFloat16>& query,
                          const std::vector<MLFloat16>& key,
                          const std::vector<MLFloat16>& value,
                          const std::vector<int32_t>& selected_indices,
                          int32_t selected_count,
                          int32_t past_seqlen = 0,
                          int32_t block_id = 0,
                          int32_t slot = 0,
                          const std::vector<MLFloat16>& key_cache = HalfVector(0.0f, kCacheElementCount),
                          const std::vector<MLFloat16>& value_cache = HalfVector(0.0f, kCacheElementCount)) {
  AddAttributes(tester);
  tester.AddInput<MLFloat16>("query", {1, kHeadSize}, query);
  tester.AddInput<MLFloat16>("key", {1, kHeadSize}, key);
  tester.AddInput<MLFloat16>("value", {1, kHeadSize}, value);
  tester.AddInput<MLFloat16>("key_cache", {1, kBlockSize, 1, kHeadSize}, key_cache);
  tester.AddInput<MLFloat16>("value_cache", {1, kBlockSize, 1, kHeadSize}, value_cache);
  tester.AddInput<int32_t>("cumulative_sequence_length", {2}, {0, 1});
  tester.AddInput<int32_t>("past_seqlens", {1}, {past_seqlen});
  tester.AddInput<int32_t>("block_table", {1, 1}, {block_id});
  tester.AddInput<int32_t>("slot_mapping", {1}, {slot});
  tester.AddInput<int32_t>("selected_indices", {1, static_cast<int64_t>(selected_indices.size())},
                           selected_indices);
  tester.AddInput<int32_t>("selected_counts", {1}, {selected_count});
}

std::vector<MLFloat16> AddQuantizedInputs(OpTester& tester,
                                          const std::string& k_quant_type,
                                          const std::string& v_quant_type,
                                          const std::vector<float>& k_scales,
                                          const std::vector<float>& v_scales) {
  AddAttributes(tester);
  tester.AddAttribute<std::string>("k_quant_type", k_quant_type);
  tester.AddAttribute<std::string>("v_quant_type", v_quant_type);
  tester.AddAttribute<float>("scale", 1.0f);
  auto query = HalfVector(0.0f, 2 * kHeadSize);
  query[kHeadSize + 1] = MLFloat16(1.0f);
  auto key = HalfVector(0.0f, 2 * kHeadSize);
  key[kHeadSize + 1] = MLFloat16(1.5f);
  auto value = HalfVector(0.0f, 2 * kHeadSize);
  std::vector<MLFloat16> current_value;
  current_value.reserve(kHeadSize);
  for (int i = 0; i < kHeadSize; ++i) {
    const float scale = v_quant_type == "PER_CHANNEL" ? v_scales[i] : v_scales[0];
    current_value.emplace_back(scale * static_cast<float>(i + 1));
  }
  std::copy(current_value.begin(), current_value.end(), value.begin() + kHeadSize);
  tester.AddInput<MLFloat16>("query", {2, kHeadSize}, query);
  tester.AddInput<MLFloat16>("key", {2, kHeadSize}, key);
  tester.AddInput<MLFloat16>("value", {2, kHeadSize}, value);
  tester.AddInput<int8_t>("key_cache", {1, kBlockSize, 1, kHeadSize},
                          std::vector<int8_t>(kCacheElementCount, 0));
  tester.AddInput<int8_t>("value_cache", {1, kBlockSize, 1, kHeadSize},
                          std::vector<int8_t>(kCacheElementCount, 0));
  tester.AddInput<int32_t>("cumulative_sequence_length", {2}, {0, 2});
  tester.AddInput<int32_t>("past_seqlens", {1}, {0});
  tester.AddInput<int32_t>("block_table", {1, 1}, {0});
  tester.AddInput<int32_t>("slot_mapping", {2}, {0, 1});
  tester.AddInput<int32_t>("selected_indices", {2, 2}, {0, -1, 0, 1});
  tester.AddInput<int32_t>("selected_counts", {2}, {1, 2});
  tester.AddOptionalInputEdge<MLFloat16>();  // auxiliary_key
  tester.AddOptionalInputEdge<MLFloat16>();  // auxiliary_value
  tester.AddOptionalInputEdge<int32_t>();    // auxiliary_lengths
  tester.AddOptionalInputEdge<MLFloat16>();  // cos_cache
  tester.AddOptionalInputEdge<MLFloat16>();  // sin_cache
  tester.AddOptionalInputEdge<MLFloat16>();  // head_sink
  tester.AddOptionalInputEdge<MLFloat16>();  // q_norm_weight
  tester.AddOptionalInputEdge<MLFloat16>();  // k_norm_weight
  tester.AddInput<float>("k_scale", {static_cast<int64_t>(k_scales.size())}, k_scales);
  tester.AddInput<float>("v_scale", {static_cast<int64_t>(v_scales.size())}, v_scales);

  const float current_weight = std::exp(1.5f) / (1.0f + std::exp(1.5f));
  auto expected = HalfVector(0.0f);
  for (const MLFloat16 element : current_value) {
    expected.emplace_back(element.ToFloat() * current_weight);
  }
  return expected;
}

void RunCuda(OpTester& tester) {
  auto cuda_ep = DefaultCudaExecutionProvider();
  ASSERT_NE(cuda_ep, nullptr);
  std::vector<std::unique_ptr<IExecutionProvider>> execution_providers;
  execution_providers.push_back(std::move(cuda_ep));
  tester.Run(OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &execution_providers);
}

void AddCommonInputs(OpTester& tester, float current_value,
                     const std::vector<int32_t>& selected_indices = {0, -1},
                     int32_t selected_count = 1) {
  tester.AddAttribute<int64_t>("num_heads", 1);
  tester.AddAttribute<int64_t>("kv_num_heads", 1);
  tester.AddInput<MLFloat16>("query", {1, kHeadSize},
                             std::vector<MLFloat16>(kHeadSize, MLFloat16(0.0f)));
  tester.AddInput<MLFloat16>("key", {1, kHeadSize},
                             std::vector<MLFloat16>(kHeadSize, MLFloat16(0.0f)));
  tester.AddInput<MLFloat16>("value", {1, kHeadSize},
                             std::vector<MLFloat16>(kHeadSize, MLFloat16(current_value)));
  tester.AddInput<MLFloat16>("key_cache", {1, kBlockSize, 1, kHeadSize},
                             std::vector<MLFloat16>(kBlockSize * kHeadSize, MLFloat16(0.0f)));
  tester.AddInput<MLFloat16>("value_cache", {1, kBlockSize, 1, kHeadSize},
                             std::vector<MLFloat16>(kBlockSize * kHeadSize, MLFloat16(0.0f)));
  tester.AddInput<int32_t>("cumulative_sequence_length", {2}, {0, 1});
  tester.AddInput<int32_t>("past_seqlens", {1}, {0});
  tester.AddInput<int32_t>("block_table", {1, 1}, {0});
  tester.AddInput<int32_t>("slot_mapping", {1}, {0});
  tester.AddInput<int32_t>("selected_indices", {1, static_cast<int64_t>(selected_indices.size())},
                           selected_indices);
  tester.AddInput<int32_t>("selected_counts", {1}, {selected_count});
}

void RunWebGpu(OpTester& tester,
               OpTester::ExpectResult expect_result = OpTester::ExpectResult::kExpectSuccess,
               const std::string& expected_failure_string = "") {
  auto webgpu_ep = DefaultWebGpuExecutionProvider();
  ASSERT_NE(webgpu_ep, nullptr);
  std::vector<std::unique_ptr<IExecutionProvider>> execution_providers;
  execution_providers.push_back(std::move(webgpu_ep));
  tester.Run(expect_result, expected_failure_string, {}, nullptr, &execution_providers);
}

void AddCacheProbeInputs(OpTester& tester,
                         float current_value,
                         float cached_value_at_slot0,
                         int32_t slot_mapping_value) {
  std::vector<MLFloat16> value_cache_data(kCacheElems, MLFloat16(0.0f));
  for (int i = 0; i < kHeadSize; ++i) {
    value_cache_data[i] = MLFloat16(cached_value_at_slot0);
  }

  tester.AddAttribute<int64_t>("num_heads", 1);
  tester.AddAttribute<int64_t>("kv_num_heads", 1);
  tester.AddInput<MLFloat16>("query", {1, kHeadSize},
                             std::vector<MLFloat16>(kHeadSize, MLFloat16(0.0f)));
  tester.AddInput<MLFloat16>("key", {1, kHeadSize},
                             std::vector<MLFloat16>(kHeadSize, MLFloat16(0.0f)));
  tester.AddInput<MLFloat16>("value", {1, kHeadSize},
                             std::vector<MLFloat16>(kHeadSize, MLFloat16(current_value)));
  tester.AddInput<MLFloat16>("key_cache", {1, kBlockSize, 1, kHeadSize},
                             std::vector<MLFloat16>(kCacheElems, MLFloat16(0.0f)));
  tester.AddInput<MLFloat16>("value_cache", {1, kBlockSize, 1, kHeadSize}, value_cache_data);
  tester.AddInput<int32_t>("cumulative_sequence_length", {2}, {0, 1});
  tester.AddInput<int32_t>("past_seqlens", {1}, {0});
  tester.AddInput<int32_t>("block_table", {1, 1}, {0});
  tester.AddInput<int32_t>("slot_mapping", {1}, {slot_mapping_value});
  tester.AddInput<int32_t>("selected_indices", {1, 2}, {0, -1});
  tester.AddInput<int32_t>("selected_counts", {1}, {1});
}

void SetCacheRow(std::vector<MLFloat16>& cache, int slot, int head_size,
                 const std::vector<float>& row) {
  for (int i = 0; i < head_size; ++i) {
    cache[slot * head_size + i] =
        MLFloat16(i < static_cast<int>(row.size()) ? row[i] : 0.0f);
  }
}

void SetConstantCacheRow(std::vector<MLFloat16>& cache, int slot, int head_size, float value) {
  for (int i = 0; i < head_size; ++i) {
    cache[slot * head_size + i] = MLFloat16(value);
  }
}

float JointSoftmax(const std::vector<float>& logits, const std::vector<float>& values) {
  const float max_logit = *std::max_element(logits.begin(), logits.end());
  double numerator = 0.0;
  double denominator = 0.0;
  for (size_t i = 0; i < logits.size(); ++i) {
    const double weight = std::exp(static_cast<double>(logits[i] - max_logit));
    numerator += weight * values[i];
    denominator += weight;
  }
  return static_cast<float>(numerator / denominator);
}

}  // namespace

TEST(SparsePagedAttention, Cuda_SelectedMainWritesAndReadsPagedCache) {
  if (DefaultCudaExecutionProvider() == nullptr) {
    GTEST_SKIP() << "CUDA EP not available.";
  }

  OpTester tester("SparsePagedAttention", 1, kMSDomain);
  AddSingleTokenPrefix(tester, HalfVector(0.0f), HalfVector(0.0f), HalfVector(2.0f), {0, -1}, 1);
  tester.AddOutput<MLFloat16>("output", {1, kHeadSize}, HalfVector(2.0f));
  RunCuda(tester);
}

TEST(SparsePagedAttention, Cuda_CurrentPrefillReadsContiguousKeyValue) {
  if (DefaultCudaExecutionProvider() == nullptr) {
    GTEST_SKIP() << "CUDA EP not available.";
  }

  OpTester tester("SparsePagedAttention", 1, kMSDomain);
  AddAttributes(tester);
  tester.AddInput<MLFloat16>("query", {2, kHeadSize}, HalfVector(0.0f, 2 * kHeadSize));
  tester.AddInput<MLFloat16>("key", {2, kHeadSize}, HalfVector(0.0f, 2 * kHeadSize));
  auto values = HalfVector(2.0f);
  const auto second_value = HalfVector(4.0f);
  values.insert(values.end(), second_value.begin(), second_value.end());
  tester.AddInput<MLFloat16>("value", {2, kHeadSize}, values);
  auto cached_values = HalfVector(0.0f, kCacheElementCount);
  std::fill_n(cached_values.begin(), kHeadSize, MLFloat16(9.0f));
  std::fill_n(cached_values.begin() + kHeadSize, kHeadSize, MLFloat16(8.0f));
  tester.AddInput<MLFloat16>("key_cache", {1, kBlockSize, 1, kHeadSize},
                             HalfVector(0.0f, kCacheElementCount));
  tester.AddInput<MLFloat16>("value_cache", {1, kBlockSize, 1, kHeadSize}, cached_values);
  tester.AddInput<int32_t>("cumulative_sequence_length", {2}, {0, 2});
  tester.AddInput<int32_t>("past_seqlens", {1}, {0});
  tester.AddInput<int32_t>("block_table", {1, 1}, {0});
  tester.AddInput<int32_t>("slot_mapping", {2}, {2, 3});
  tester.AddInput<int32_t>("selected_indices", {2, 2}, {0, -1, 0, 1});
  tester.AddInput<int32_t>("selected_counts", {2}, {1, 2});
  auto expected = HalfVector(2.0f);
  const auto second_expected = HalfVector(3.0f);
  expected.insert(expected.end(), second_expected.begin(), second_expected.end());
  tester.AddOutput<MLFloat16>("output", {2, kHeadSize}, expected);
  RunCuda(tester);
}

TEST(SparsePagedAttention, Cuda_SuppressedCurrentWriteReadsMappedCache) {
  if (DefaultCudaExecutionProvider() == nullptr) {
    GTEST_SKIP() << "CUDA EP not available.";
  }

  OpTester tester("SparsePagedAttention", 1, kMSDomain);
  AddSingleTokenPrefix(tester, HalfVector(0.0f), HalfVector(0.0f), HalfVector(1.0f),
                       {0}, 1, 0, 0, -1, HalfVector(0.0f, kCacheElementCount),
                       HalfVector(7.0f, kCacheElementCount));
  tester.AddOutput<MLFloat16>("output", {1, kHeadSize}, HalfVector(7.0f));
  RunCuda(tester);
}

TEST(SparsePagedAttention, Cuda_ExplicitWriteDoesNotUnmaskUnmappedToken) {
  if (DefaultCudaExecutionProvider() == nullptr) {
    GTEST_SKIP() << "CUDA EP not available.";
  }

  OpTester tester("SparsePagedAttention", 1, kMSDomain);
  AddSingleTokenPrefix(tester, HalfVector(0.0f), HalfVector(0.0f), HalfVector(2.0f),
                       {0}, 1, /*past_seqlen=*/0, /*block_id=*/-1, /*slot=*/0);
  tester.AddOutput<MLFloat16>("output", {1, kHeadSize}, HalfVector(0.0f));
  RunCuda(tester);
}

TEST(SparsePagedAttention, Cuda_Int8CurrentTokenUsesQuantizedCacheValue) {
  if (DefaultCudaExecutionProvider() == nullptr) {
    GTEST_SKIP() << "CUDA EP not available.";
  }

  auto query = HalfVector(0.0f);
  query[0] = MLFloat16(1.0f);
  auto key = HalfVector(0.0f);
  key[0] = MLFloat16(0.6f);

  OpTester tester("SparsePagedAttention", 1, kMSDomain);
  AddAttributes(tester);
  tester.AddAttribute<std::string>("k_quant_type", "PER_TENSOR");
  tester.AddAttribute<std::string>("v_quant_type", "PER_TENSOR");
  tester.AddInput<MLFloat16>("query", {1, kHeadSize}, query);
  tester.AddInput<MLFloat16>("key", {1, kHeadSize}, key);
  tester.AddInput<MLFloat16>("value", {1, kHeadSize}, HalfVector(0.6f));
  tester.AddInput<int8_t>("key_cache", {1, kBlockSize, 1, kHeadSize},
                          std::vector<int8_t>(kCacheElementCount, 0));
  tester.AddInput<int8_t>("value_cache", {1, kBlockSize, 1, kHeadSize},
                          std::vector<int8_t>(kCacheElementCount, 0));
  tester.AddInput<int32_t>("cumulative_sequence_length", {2}, {0, 1});
  tester.AddInput<int32_t>("past_seqlens", {1}, {0});
  tester.AddInput<int32_t>("block_table", {1, 1}, {0});
  tester.AddInput<int32_t>("slot_mapping", {1}, {0});
  tester.AddInput<int32_t>("selected_indices", {1, 1}, {0});
  tester.AddInput<int32_t>("selected_counts", {1}, {1});
  tester.AddOptionalInputEdge<MLFloat16>();  // auxiliary_key
  tester.AddOptionalInputEdge<MLFloat16>();  // auxiliary_value
  tester.AddOptionalInputEdge<int32_t>();    // auxiliary_lengths
  tester.AddOptionalInputEdge<MLFloat16>();  // cos_cache
  tester.AddOptionalInputEdge<MLFloat16>();  // sin_cache
  tester.AddOptionalInputEdge<MLFloat16>();  // head_sink
  tester.AddOptionalInputEdge<MLFloat16>();  // q_norm_weight
  tester.AddOptionalInputEdge<MLFloat16>();  // k_norm_weight
  tester.AddInput<float>("k_scale", {1}, {1.0f});
  tester.AddInput<float>("v_scale", {1}, {1.0f});
  tester.AddOutput<MLFloat16>("output", {1, kHeadSize}, HalfVector(1.0f));
  RunCuda(tester);
}

TEST(SparsePagedAttention, Cuda_LocalAndSharedAuxiliaryUseJointSoftmax) {
  if (DefaultCudaExecutionProvider() == nullptr) {
    GTEST_SKIP() << "CUDA EP not available.";
  }

  std::vector<MLFloat16> query = HalfVector(0.0f);
  query[0] = MLFloat16(1.0f);
  std::vector<MLFloat16> auxiliary_key = HalfVector(0.0f);
  auxiliary_key[0] = MLFloat16(std::log(3.0f));

  OpTester tester("SparsePagedAttention", 1, kMSDomain);
  AddSingleTokenPrefix(tester, query, HalfVector(0.0f), HalfVector(1.0f), {0}, 1);
  tester.AddAttribute<float>("scale", 1.0f);
  tester.AddAttribute<std::string>("attention_mode", "local_plus_selected");
  tester.AddAttribute<std::string>("selected_kv_source", "auxiliary");
  tester.AddAttribute<int64_t>("auxiliary_kv_shared", 1);
  tester.AddAttribute<int64_t>("local_window_size", 1);
  tester.AddInput<MLFloat16>("auxiliary_key", {1, 1, 1, kHeadSize}, auxiliary_key);
  tester.AddOptionalInputEdge<MLFloat16>();  // auxiliary_value
  tester.AddInput<int32_t>("auxiliary_lengths", {1}, {1});
  auto expected = HalfVector(0.25f);
  expected[0] = MLFloat16((1.0f + 3.0f * std::log(3.0f)) / 4.0f);
  tester.AddOutput<MLFloat16>("output", {1, kHeadSize}, expected, false, 0.002f, 0.002f);
  RunCuda(tester);
}

TEST(SparsePagedAttention, Cuda_NonSharedAuxiliaryUsesSeparateValue) {
  if (DefaultCudaExecutionProvider() == nullptr) {
    GTEST_SKIP() << "CUDA EP not available.";
  }

  std::vector<MLFloat16> query = HalfVector(0.0f);
  query[0] = MLFloat16(1.0f);
  std::vector<MLFloat16> auxiliary_key = HalfVector(0.0f);
  auxiliary_key[0] = MLFloat16(std::log(3.0f));

  OpTester tester("SparsePagedAttention", 1, kMSDomain);
  AddSingleTokenPrefix(tester, query, HalfVector(0.0f), HalfVector(1.0f), {0}, 1);
  tester.AddAttribute<float>("scale", 1.0f);
  tester.AddAttribute<std::string>("attention_mode", "local_plus_selected");
  tester.AddAttribute<std::string>("selected_kv_source", "auxiliary");
  tester.AddAttribute<int64_t>("local_window_size", 1);
  tester.AddInput<MLFloat16>("auxiliary_key", {1, 1, 1, kHeadSize}, auxiliary_key);
  tester.AddInput<MLFloat16>("auxiliary_value", {1, 1, 1, kHeadSize}, HalfVector(5.0f));
  tester.AddInput<int32_t>("auxiliary_lengths", {1}, {1});
  tester.AddOutput<MLFloat16>("output", {1, kHeadSize}, HalfVector(4.0f), false, 0.002f, 0.002f);
  RunCuda(tester);
}

TEST(SparsePagedAttention, Cuda_HeadSinkContributesOnlyToSoftmaxDenominator) {
  if (DefaultCudaExecutionProvider() == nullptr) {
    GTEST_SKIP() << "CUDA EP not available.";
  }

  OpTester tester("SparsePagedAttention", 1, kMSDomain);
  AddSingleTokenPrefix(tester, HalfVector(0.0f), HalfVector(0.0f), HalfVector(2.0f), {0}, 1);
  tester.AddOptionalInputEdge<MLFloat16>();  // auxiliary_key
  tester.AddOptionalInputEdge<MLFloat16>();  // auxiliary_value
  tester.AddOptionalInputEdge<int32_t>();    // auxiliary_lengths
  tester.AddOptionalInputEdge<MLFloat16>();  // cos_cache
  tester.AddOptionalInputEdge<MLFloat16>();  // sin_cache
  tester.AddInput<MLFloat16>("head_sink", {1}, {MLFloat16(std::log(3.0f))});
  tester.AddOutput<MLFloat16>("output", {1, kHeadSize}, HalfVector(0.5f), false, 0.002f, 0.002f);
  RunCuda(tester);
}

TEST(SparsePagedAttention, Cuda_RejectsNumHeadsAboveIntMax) {
  if (DefaultCudaExecutionProvider() == nullptr) {
    GTEST_SKIP() << "CUDA EP not available.";
  }

  OpTester tester("SparsePagedAttention", 1, kMSDomain);
  tester.AddAttribute<int64_t>("num_heads", static_cast<int64_t>(std::numeric_limits<int>::max()) + 1);
  tester.AddAttribute<int64_t>("kv_num_heads", 1);
  tester.AddInput<MLFloat16>("query", {1, kHeadSize}, HalfVector(0.0f));
  tester.AddInput<MLFloat16>("key", {1, kHeadSize}, HalfVector(0.0f));
  tester.AddInput<MLFloat16>("value", {1, kHeadSize}, HalfVector(1.0f));
  tester.AddInput<MLFloat16>("key_cache", {1, kBlockSize, 1, kHeadSize},
                             HalfVector(0.0f, kCacheElementCount));
  tester.AddInput<MLFloat16>("value_cache", {1, kBlockSize, 1, kHeadSize},
                             HalfVector(0.0f, kCacheElementCount));
  tester.AddInput<int32_t>("cumulative_sequence_length", {2}, {0, 1});
  tester.AddInput<int32_t>("past_seqlens", {1}, {0});
  tester.AddInput<int32_t>("block_table", {1, 1}, {0});
  tester.AddInput<int32_t>("slot_mapping", {1}, {0});
  tester.AddInput<int32_t>("selected_indices", {1, 1}, {0});
  tester.AddInput<int32_t>("selected_counts", {1}, {1});
  tester.AddOutput<MLFloat16>("output", {1, kHeadSize}, HalfVector(0.0f));

  auto cuda_ep = DefaultCudaExecutionProvider();
  ASSERT_NE(cuda_ep, nullptr);
  std::vector<std::unique_ptr<IExecutionProvider>> execution_providers;
  execution_providers.push_back(std::move(cuda_ep));
  tester.Run(OpTester::ExpectResult::kExpectFailure, "num_heads must not exceed INT_MAX",
             {}, nullptr, &execution_providers);
}

TEST(SparsePagedAttention, Cuda_RejectsInvalidIntegerAttributes) {
  if (DefaultCudaExecutionProvider() == nullptr) {
    GTEST_SKIP() << "CUDA EP not available.";
  }

  for (const char* attribute : {"is_causal", "do_rotary", "rotary_interleaved", "auxiliary_kv_shared"}) {
    OpTester tester("SparsePagedAttention", 1, kMSDomain);
    AddSingleTokenPrefix(tester, HalfVector(0.0f), HalfVector(0.0f), HalfVector(0.0f), {0}, 1);
    tester.AddAttribute<int64_t>(attribute, 2);
    tester.AddOutput<MLFloat16>("output", {1, kHeadSize}, HalfVector(0.0f));

    auto cuda_ep = DefaultCudaExecutionProvider();
    ASSERT_NE(cuda_ep, nullptr);
    std::vector<std::unique_ptr<IExecutionProvider>> execution_providers;
    execution_providers.push_back(std::move(cuda_ep));
    tester.Run(OpTester::ExpectResult::kExpectFailure, std::string(attribute) + " must be 0 or 1",
               {}, nullptr, &execution_providers);
  }

  for (const auto& test_case :
       std::vector<std::tuple<const char*, int64_t, const char*>>{
           {"local_window_size", -2, "local_window_size must be in the range [-1, INT_MAX]"},
           {"local_window_size", static_cast<int64_t>(std::numeric_limits<int>::max()) + 1,
            "local_window_size must be in the range [-1, INT_MAX]"},
           {"rotary_offset", static_cast<int64_t>(std::numeric_limits<int>::max()) + 1,
            "rotary_offset must be in the range [0, INT_MAX]"}}) {
    OpTester tester("SparsePagedAttention", 1, kMSDomain);
    AddSingleTokenPrefix(tester, HalfVector(0.0f), HalfVector(0.0f), HalfVector(0.0f), {0}, 1);
    tester.AddAttribute<int64_t>(std::get<0>(test_case), std::get<1>(test_case));
    tester.AddOutput<MLFloat16>("output", {1, kHeadSize}, HalfVector(0.0f));

    auto cuda_ep = DefaultCudaExecutionProvider();
    ASSERT_NE(cuda_ep, nullptr);
    std::vector<std::unique_ptr<IExecutionProvider>> execution_providers;
    execution_providers.push_back(std::move(cuda_ep));
    tester.Run(OpTester::ExpectResult::kExpectFailure, std::get<2>(test_case),
               {}, nullptr, &execution_providers);
  }
}

TEST(SparsePagedAttention, Cuda_RejectsNonDivisibleQueryWidth) {
  if (DefaultCudaExecutionProvider() == nullptr) {
    GTEST_SKIP() << "CUDA EP not available.";
  }

  OpTester tester("SparsePagedAttention", 1, kMSDomain);
  tester.AddAttribute<int64_t>("num_heads", 2);
  tester.AddAttribute<int64_t>("kv_num_heads", 1);
  tester.AddInput<MLFloat16>("query", {1, 2 * kHeadSize + 1}, HalfVector(0.0f, 2 * kHeadSize + 1));
  tester.AddInput<MLFloat16>("key", {1, kHeadSize}, HalfVector(0.0f));
  tester.AddInput<MLFloat16>("value", {1, kHeadSize}, HalfVector(0.0f));
  tester.AddInput<MLFloat16>("key_cache", {1, kBlockSize, 1, kHeadSize},
                             HalfVector(0.0f, kCacheElementCount));
  tester.AddInput<MLFloat16>("value_cache", {1, kBlockSize, 1, kHeadSize},
                             HalfVector(0.0f, kCacheElementCount));
  tester.AddInput<int32_t>("cumulative_sequence_length", {2}, {0, 1});
  tester.AddInput<int32_t>("past_seqlens", {1}, {0});
  tester.AddInput<int32_t>("block_table", {1, 1}, {0});
  tester.AddInput<int32_t>("slot_mapping", {1}, {0});
  tester.AddInput<int32_t>("selected_indices", {1, 1}, {0});
  tester.AddInput<int32_t>("selected_counts", {1}, {1});
  tester.AddOutput<MLFloat16>("output", {1, 2 * kHeadSize + 1}, HalfVector(0.0f, 2 * kHeadSize + 1));

  auto cuda_ep = DefaultCudaExecutionProvider();
  ASSERT_NE(cuda_ep, nullptr);
  std::vector<std::unique_ptr<IExecutionProvider>> execution_providers;
  execution_providers.push_back(std::move(cuda_ep));
  tester.Run(OpTester::ExpectResult::kExpectFailure,
             "Input 'query' hidden size must be a multiple of num_heads",
             {}, nullptr, &execution_providers);
}

TEST(SparsePagedAttention, Cuda_RejectsNonDivisiblePackedQkvWidth) {
  if (DefaultCudaExecutionProvider() == nullptr) {
    GTEST_SKIP() << "CUDA EP not available.";
  }

  OpTester tester("SparsePagedAttention", 1, kMSDomain);
  AddAttributes(tester);
  tester.AddInput<MLFloat16>("query", {1, 3 * kHeadSize + 1}, HalfVector(0.0f, 3 * kHeadSize + 1));
  tester.AddOptionalInputEdge<MLFloat16>();  // key
  tester.AddOptionalInputEdge<MLFloat16>();  // value
  tester.AddInput<MLFloat16>("key_cache", {1, kBlockSize, 1, kHeadSize},
                             HalfVector(0.0f, kCacheElementCount));
  tester.AddInput<MLFloat16>("value_cache", {1, kBlockSize, 1, kHeadSize},
                             HalfVector(0.0f, kCacheElementCount));
  tester.AddInput<int32_t>("cumulative_sequence_length", {2}, {0, 1});
  tester.AddInput<int32_t>("past_seqlens", {1}, {0});
  tester.AddInput<int32_t>("block_table", {1, 1}, {0});
  tester.AddInput<int32_t>("slot_mapping", {1}, {0});
  tester.AddInput<int32_t>("selected_indices", {1, 1}, {0});
  tester.AddInput<int32_t>("selected_counts", {1}, {1});
  tester.AddOutput<MLFloat16>("output", {1, kHeadSize}, HalfVector(0.0f));

  auto cuda_ep = DefaultCudaExecutionProvider();
  ASSERT_NE(cuda_ep, nullptr);
  std::vector<std::unique_ptr<IExecutionProvider>> execution_providers;
  execution_providers.push_back(std::move(cuda_ep));
  tester.Run(OpTester::ExpectResult::kExpectFailure,
             "Hidden size must be divisible by (num_heads + 2 * kv_num_heads)",
             {}, nullptr, &execution_providers);
}

TEST(SparsePagedAttention, Cuda_RejectsZeroHeadSize) {
  if (DefaultCudaExecutionProvider() == nullptr) {
    GTEST_SKIP() << "CUDA EP not available.";
  }

  OpTester tester("SparsePagedAttention", 1, kMSDomain);
  AddAttributes(tester);
  tester.AddInput<MLFloat16>("query", {1, 0}, {});
  tester.AddInput<MLFloat16>("key", {1, 0}, {});
  tester.AddInput<MLFloat16>("value", {1, 0}, {});
  tester.AddInput<MLFloat16>("key_cache", {1, kBlockSize, 1, 0}, {});
  tester.AddInput<MLFloat16>("value_cache", {1, kBlockSize, 1, 0}, {});
  tester.AddInput<int32_t>("cumulative_sequence_length", {2}, {0, 1});
  tester.AddInput<int32_t>("past_seqlens", {1}, {0});
  tester.AddInput<int32_t>("block_table", {1, 1}, {0});
  tester.AddInput<int32_t>("slot_mapping", {1}, {0});
  tester.AddInput<int32_t>("selected_indices", {1, 1}, {0});
  tester.AddInput<int32_t>("selected_counts", {1}, {1});
  tester.AddOutput<MLFloat16>("output", {1, 0}, {});

  auto cuda_ep = DefaultCudaExecutionProvider();
  ASSERT_NE(cuda_ep, nullptr);
  std::vector<std::unique_ptr<IExecutionProvider>> execution_providers;
  execution_providers.push_back(std::move(cuda_ep));
  tester.Run(OpTester::ExpectResult::kExpectFailure, "head_size must be positive",
             {}, nullptr, &execution_providers);
}

TEST(SparsePagedAttention, Cuda_InvalidSelectedMainIndicesAreIgnored) {
  if (DefaultCudaExecutionProvider() == nullptr) {
    GTEST_SKIP() << "CUDA EP not available.";
  }

  for (const auto& test_case : std::vector<std::pair<int32_t, int32_t>>{{-1, 0}, {kBlockSize, 0}}) {
    OpTester tester("SparsePagedAttention", 1, kMSDomain);
    AddSingleTokenPrefix(tester, HalfVector(0.0f), HalfVector(0.0f), HalfVector(7.0f),
                         {test_case.first}, 1, 0, test_case.second);
    tester.AddOutput<MLFloat16>("output", {1, kHeadSize}, HalfVector(0.0f));
    RunCuda(tester);
  }
}

TEST(SparsePagedAttention, Cuda_PrefillTokenCountExceedsGridYLimit) {
  if (DefaultCudaExecutionProvider() == nullptr) {
    GTEST_SKIP() << "CUDA EP not available.";
  }

  constexpr int kTokenCount = 65536;
  constexpr int kNumBlocks = kTokenCount / kBlockSize;
  std::vector<int32_t> block_table(kNumBlocks);
  std::iota(block_table.begin(), block_table.end(), 0);

  OpTester tester("SparsePagedAttention", 1, kMSDomain);
  AddAttributes(tester);
  tester.AddInput<MLFloat16>("query", {kTokenCount, kHeadSize}, HalfVector(0.0f, kTokenCount * kHeadSize));
  tester.AddInput<MLFloat16>("key", {kTokenCount, kHeadSize}, HalfVector(0.0f, kTokenCount * kHeadSize));
  tester.AddInput<MLFloat16>("value", {kTokenCount, kHeadSize}, HalfVector(0.0f, kTokenCount * kHeadSize));
  tester.AddInput<MLFloat16>("key_cache", {kNumBlocks, kBlockSize, 1, kHeadSize},
                             HalfVector(0.0f, kTokenCount * kHeadSize));
  tester.AddInput<MLFloat16>("value_cache", {kNumBlocks, kBlockSize, 1, kHeadSize},
                             HalfVector(0.0f, kTokenCount * kHeadSize));
  tester.AddInput<int32_t>("cumulative_sequence_length", {2}, {0, kTokenCount});
  tester.AddInput<int32_t>("past_seqlens", {1}, {0});
  tester.AddInput<int32_t>("block_table", {1, kNumBlocks}, block_table);
  tester.AddInput<int32_t>("slot_mapping", {kTokenCount}, std::vector<int32_t>(kTokenCount, -1));
  tester.AddInput<int32_t>("selected_indices", {kTokenCount, 1}, std::vector<int32_t>(kTokenCount, -1));
  tester.AddInput<int32_t>("selected_counts", {kTokenCount}, std::vector<int32_t>(kTokenCount, 0));
  tester.AddOutput<MLFloat16>("output", {kTokenCount, kHeadSize},
                              HalfVector(0.0f, kTokenCount * kHeadSize));
  RunCuda(tester);
}

TEST(SparsePagedAttention, Cuda_NonCausalSelectedMainIndexIsIgnored) {
  if (DefaultCudaExecutionProvider() == nullptr) {
    GTEST_SKIP() << "CUDA EP not available.";
  }

  OpTester tester("SparsePagedAttention", 1, kMSDomain);
  AddAttributes(tester);
  tester.AddInput<MLFloat16>("query", {2, kHeadSize}, HalfVector(0.0f, 2 * kHeadSize));
  tester.AddInput<MLFloat16>("key", {2, kHeadSize}, HalfVector(0.0f, 2 * kHeadSize));
  auto values = HalfVector(1.0f);
  const auto future_values = HalfVector(9.0f);
  values.insert(values.end(), future_values.begin(), future_values.end());
  tester.AddInput<MLFloat16>("value", {2, kHeadSize}, values);
  tester.AddInput<MLFloat16>("key_cache", {1, kBlockSize, 1, kHeadSize},
                             HalfVector(0.0f, kCacheElementCount));
  tester.AddInput<MLFloat16>("value_cache", {1, kBlockSize, 1, kHeadSize},
                             HalfVector(0.0f, kCacheElementCount));
  tester.AddInput<int32_t>("cumulative_sequence_length", {2}, {0, 2});
  tester.AddInput<int32_t>("past_seqlens", {1}, {0});
  tester.AddInput<int32_t>("block_table", {1, 1}, {0});
  tester.AddInput<int32_t>("slot_mapping", {2}, {0, 1});
  tester.AddInput<int32_t>("selected_indices", {2, 2}, {1, 0, 1, -1});
  tester.AddInput<int32_t>("selected_counts", {2}, {2, 1});
  auto expected = HalfVector(1.0f);
  expected.insert(expected.end(), future_values.begin(), future_values.end());
  tester.AddOutput<MLFloat16>("output", {2, kHeadSize}, expected);
  RunCuda(tester);
}

TEST(SparsePagedAttention, Cuda_LocalWindowAndSelectedMainUseSetUnion) {
  if (DefaultCudaExecutionProvider() == nullptr) {
    GTEST_SKIP() << "CUDA EP not available.";
  }

  auto cached_values = HalfVector(0.0f, kCacheElementCount);
  std::fill_n(cached_values.begin(), kHeadSize, MLFloat16(3.0f));
  OpTester tester("SparsePagedAttention", 1, kMSDomain);
  AddSingleTokenPrefix(tester, HalfVector(0.0f), HalfVector(0.0f), HalfVector(1.0f),
                       {1, 0}, 2, 1, 0, 1, HalfVector(0.0f, kCacheElementCount), cached_values);
  tester.AddAttribute<std::string>("attention_mode", "local_plus_selected");
  tester.AddAttribute<int64_t>("local_window_size", 1);
  tester.AddOutput<MLFloat16>("output", {1, kHeadSize}, HalfVector(2.0f));
  RunCuda(tester);
}

TEST(SparsePagedAttention, Cuda_MergesMultipleSelectedMainSplits) {
  if (DefaultCudaExecutionProvider() == nullptr) {
    GTEST_SKIP() << "CUDA EP not available.";
  }

  constexpr int kPastLength = 128;
  constexpr int kSelectedCount = kPastLength + 1;
  constexpr int kNumBlocks = (kSelectedCount + kBlockSize - 1) / kBlockSize;
  std::vector<int32_t> selected_indices(kSelectedCount);
  std::iota(selected_indices.begin(), selected_indices.end(), 0);
  std::vector<int32_t> block_table(kNumBlocks);
  std::iota(block_table.begin(), block_table.end(), 0);

  OpTester tester("SparsePagedAttention", 1, kMSDomain);
  AddAttributes(tester);
  tester.AddInput<MLFloat16>("query", {1, kHeadSize}, HalfVector(0.0f));
  tester.AddInput<MLFloat16>("key", {1, kHeadSize}, HalfVector(0.0f));
  tester.AddInput<MLFloat16>("value", {1, kHeadSize}, HalfVector(3.0f));
  tester.AddInput<MLFloat16>("key_cache", {kNumBlocks, kBlockSize, 1, kHeadSize},
                             HalfVector(0.0f, kNumBlocks * kCacheElementCount));
  tester.AddInput<MLFloat16>("value_cache", {kNumBlocks, kBlockSize, 1, kHeadSize},
                             HalfVector(1.0f, kNumBlocks * kCacheElementCount));
  tester.AddInput<int32_t>("cumulative_sequence_length", {2}, {0, 1});
  tester.AddInput<int32_t>("past_seqlens", {1}, {kPastLength});
  tester.AddInput<int32_t>("block_table", {1, kNumBlocks}, block_table);
  tester.AddInput<int32_t>("slot_mapping", {1}, {kPastLength});
  tester.AddInput<int32_t>("selected_indices", {1, kSelectedCount}, selected_indices);
  tester.AddInput<int32_t>("selected_counts", {1}, {kSelectedCount});
  const float expected_value = static_cast<float>(kPastLength + 3) / kSelectedCount;
  tester.AddOutput<MLFloat16>("output", {1, kHeadSize}, HalfVector(expected_value),
                              false, 0.002f, 0.002f);
  RunCuda(tester);
}

class SparsePagedAttentionInt8Test : public ::testing::TestWithParam<std::pair<std::string, std::string>> {};

TEST_P(SparsePagedAttentionInt8Test, Cuda_QuantizedMainCache) {
  if (DefaultCudaExecutionProvider() == nullptr) {
    GTEST_SKIP() << "CUDA EP not available.";
  }

  const auto& [k_quant_type, v_quant_type] = GetParam();
  std::vector<float> k_scales(k_quant_type == "PER_CHANNEL" ? kHeadSize : 1, 0.5f);
  std::vector<float> v_scales(v_quant_type == "PER_CHANNEL" ? kHeadSize : 1, 0.5f);
  if (k_quant_type == "PER_CHANNEL") {
    for (int i = 0; i < kHeadSize; ++i) {
      k_scales[i] = 0.25f * static_cast<float>(i + 1);
    }
  }
  if (v_quant_type == "PER_CHANNEL") {
    for (int i = 0; i < kHeadSize; ++i) {
      v_scales[i] = 0.25f * static_cast<float>(i + 1);
    }
  }
  OpTester tester("SparsePagedAttention", 1, kMSDomain);
  const auto expected = AddQuantizedInputs(tester, k_quant_type, v_quant_type, k_scales, v_scales);
  tester.AddOutput<MLFloat16>("output", {2, kHeadSize}, expected, false, 0.002f, 0.002f);
  RunCuda(tester);
}

INSTANTIATE_TEST_SUITE_P(
    QuantizationGranularity, SparsePagedAttentionInt8Test,
    ::testing::Values(std::make_pair("PER_TENSOR", "PER_TENSOR"),
                      std::make_pair("PER_CHANNEL", "PER_CHANNEL"),
                      std::make_pair("PER_CHANNEL", "PER_TENSOR")));

// 16 query heads per KV head with head_size 256 take the tensor-core MQA kernel on SM80+. The query (64) times the
// cached key (1024) exceeds the FP16 range, so this also checks that the INT8 key scale is not folded into the
// 16-bit query operand.
namespace {
void RunHead256MqaTest(bool int8_cache) {
  constexpr int kMqaHeads = 16;
  constexpr int kMqaHeadSize = 256;
  constexpr int kMqaCacheElems = kBlockSize * kMqaHeadSize;
  constexpr float kKeyScale = 1024.0f;
  OpTester tester("SparsePagedAttention", 1, kMSDomain);
  tester.AddAttribute<int64_t>("num_heads", kMqaHeads);
  tester.AddAttribute<int64_t>("kv_num_heads", 1);
  tester.AddAttribute<float>("scale", 1.0f / 65536.0f);
  if (int8_cache) {
    tester.AddAttribute<std::string>("k_quant_type", "PER_TENSOR");
    tester.AddAttribute<std::string>("v_quant_type", "PER_TENSOR");
  }
  std::vector<MLFloat16> query(kMqaHeads * kMqaHeadSize, MLFloat16(0.0f));
  for (int h = 0; h < kMqaHeads; ++h) {
    query[h * kMqaHeadSize] = MLFloat16(64.0f);
  }
  tester.AddInput<MLFloat16>("query", {1, kMqaHeads * kMqaHeadSize}, query);
  tester.AddInput<MLFloat16>("key", {1, kMqaHeadSize}, HalfVector(0.0f, kMqaHeadSize));
  tester.AddInput<MLFloat16>("value", {1, kMqaHeadSize}, HalfVector(4.0f, kMqaHeadSize));
  // Position 0 holds key 1024 * e0 and value 2; the current token (position 1) is written to slot 1.
  if (int8_cache) {
    std::vector<int8_t> key_cache(kMqaCacheElems, 0);
    key_cache[0] = 1;
    std::vector<int8_t> value_cache(kMqaCacheElems, 0);
    std::fill_n(value_cache.begin(), kMqaHeadSize, static_cast<int8_t>(2));
    tester.AddInput<int8_t>("key_cache", {1, kBlockSize, 1, kMqaHeadSize}, key_cache);
    tester.AddInput<int8_t>("value_cache", {1, kBlockSize, 1, kMqaHeadSize}, value_cache);
  } else {
    auto key_cache = HalfVector(0.0f, kMqaCacheElems);
    key_cache[0] = MLFloat16(kKeyScale);
    auto value_cache = HalfVector(0.0f, kMqaCacheElems);
    std::fill_n(value_cache.begin(), kMqaHeadSize, MLFloat16(2.0f));
    tester.AddInput<MLFloat16>("key_cache", {1, kBlockSize, 1, kMqaHeadSize}, key_cache);
    tester.AddInput<MLFloat16>("value_cache", {1, kBlockSize, 1, kMqaHeadSize}, value_cache);
  }
  tester.AddInput<int32_t>("cumulative_sequence_length", {2}, {0, 1});
  tester.AddInput<int32_t>("past_seqlens", {1}, {1});
  tester.AddInput<int32_t>("block_table", {1, 1}, {0});
  tester.AddInput<int32_t>("slot_mapping", {1}, {1});
  tester.AddInput<int32_t>("selected_indices", {1, 2}, {0, 1});
  tester.AddInput<int32_t>("selected_counts", {1}, {2});
  if (int8_cache) {
    tester.AddOptionalInputEdge<MLFloat16>();  // auxiliary_key
    tester.AddOptionalInputEdge<MLFloat16>();  // auxiliary_value
    tester.AddOptionalInputEdge<int32_t>();    // auxiliary_lengths
    tester.AddOptionalInputEdge<MLFloat16>();  // cos_cache
    tester.AddOptionalInputEdge<MLFloat16>();  // sin_cache
    tester.AddOptionalInputEdge<MLFloat16>();  // head_sink
    tester.AddOptionalInputEdge<MLFloat16>();  // q_norm_weight
    tester.AddOptionalInputEdge<MLFloat16>();  // k_norm_weight
    tester.AddInput<float>("k_scale", {1}, {kKeyScale});
    tester.AddInput<float>("v_scale", {1}, {1.0f});
  }
  // Logits are 64 * 1024 / 65536 = 1 for position 0 and 0 for the current token (zero key).
  const float e = std::exp(1.0f);
  const float expected_value = (2.0f * e + 4.0f) / (e + 1.0f);
  tester.AddOutput<MLFloat16>("output", {1, kMqaHeads * kMqaHeadSize},
                              HalfVector(expected_value, kMqaHeads * kMqaHeadSize), false, 0.005f, 0.005f);
  RunCuda(tester);
}
}  // namespace

TEST(SparsePagedAttention, Cuda_Head256MqaFp16Cache) {
  if (DefaultCudaExecutionProvider() == nullptr) {
    GTEST_SKIP() << "CUDA EP not available.";
  }
  RunHead256MqaTest(false);
}

TEST(SparsePagedAttention, Cuda_Head256MqaInt8CacheLargeKeyScale) {
  if (DefaultCudaExecutionProvider() == nullptr) {
    GTEST_SKIP() << "CUDA EP not available.";
  }
  RunHead256MqaTest(true);
}

TEST(SparsePagedAttention, WebGpu_SelectedMainWritesAndReadsPagedCache) {
  if (DefaultWebGpuExecutionProvider() == nullptr) {
    GTEST_SKIP() << "WebGPU EP not available.";
  }

  OpTester tester("SparsePagedAttention", 1, kMSDomain);
  AddCommonInputs(tester, 2.0f);
  tester.AddOutput<MLFloat16>("output", {1, kHeadSize},
                              std::vector<MLFloat16>(kHeadSize, MLFloat16(2.0f)));
  tester.SetOutputTolerance(0.01f);
  RunWebGpu(tester);
}

#ifdef USE_WEBGPU
TEST(SparsePagedAttention, WebGpu_SelectedMainAtStorageBufferLimit) {
  ConfigOptions options;
  ASSERT_STATUS_OK(options.AddConfigEntry(webgpu::options::kMaxStorageBuffersPerShaderStage, "8"));
  auto ep = WebGpuExecutionProviderWithOptions(options);
  if (!ep) {
    GTEST_SKIP() << "WebGPU EP not available.";
  }

  OpTester tester("SparsePagedAttention", 1, kMSDomain);
  // A missing packed slot_mapping offset reads block_table[0] and selects the stale value in slot 0.
  AddCacheProbeInputs(tester, /*current_value*/ 7.0f, /*cached_value_at_slot0*/ 5.0f,
                      /*slot_mapping_value*/ 1);
  tester.AddOutput<MLFloat16>("output", {1, kHeadSize}, HalfVector(7.0f));
  std::vector<std::unique_ptr<IExecutionProvider>> providers;
  providers.push_back(std::move(ep));
  tester.Run(OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &providers);
}
#endif

#if defined(USE_WEBGPU) && !defined(ORT_USE_EP_API_ADAPTERS)
TEST(SparsePagedAttention, WebGpu_SelectedAuxiliaryAtStorageBufferLimit) {
  ConfigOptions options;
  ASSERT_STATUS_OK(options.AddConfigEntry(webgpu::options::kMaxStorageBuffersPerShaderStage, "8"));
  auto ep = WebGpuExecutionProviderWithTestOptions(options, {.max_storage_buffer_binding_size = 256});
  ASSERT_NE(ep, nullptr);

  // Each 272-byte cache needs two bindings. Packing the indices and count reduces nine bindings to eight.
  constexpr int length = 17;
  OpTester tester("SparsePagedAttention", 1, kMSDomain);
  AddCommonInputs(tester, 0.0f, {0, length - 1}, 2);
  tester.AddAttribute<std::string>("selected_kv_source", "auxiliary");
  tester.AddInput<MLFloat16>("auxiliary_key", {1, length, 1, kHeadSize}, HalfVector(0.0f, length * kHeadSize));
  auto values = HalfVector(0.0f, length * kHeadSize);
  SetConstantCacheRow(values, 0, kHeadSize, 3.0f);
  SetConstantCacheRow(values, length - 1, kHeadSize, 7.0f);
  tester.AddInput<MLFloat16>("auxiliary_value", {1, length, 1, kHeadSize}, values);
  tester.AddInput<int32_t>("auxiliary_lengths", {1}, {length});
  tester.AddOutput<MLFloat16>("output", {1, kHeadSize}, HalfVector(5.0f));
  std::vector<std::unique_ptr<IExecutionProvider>> providers;
  providers.push_back(std::move(ep));
  SessionOptions session_options;
  ASSERT_STATUS_OK(session_options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
  tester.Run(session_options, OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &providers);
}
#endif

TEST(SparsePagedAttention, WebGpu_SelectedAuxiliaryWritesDirectOutput) {
  if (DefaultWebGpuExecutionProvider() == nullptr) {
    GTEST_SKIP() << "WebGPU EP not available.";
  }

  OpTester tester("SparsePagedAttention", 1, kMSDomain);
  AddCommonInputs(tester, 0.0f, {0, 1}, 2);
  tester.AddAttribute<std::string>("selected_kv_source", "auxiliary");
  tester.AddInput<MLFloat16>("auxiliary_key", {1, 2, 1, kHeadSize}, HalfVector(0.0f, 2 * kHeadSize));
  auto auxiliary_value = HalfVector(3.0f);
  const auto second_value = HalfVector(7.0f);
  auxiliary_value.insert(auxiliary_value.end(), second_value.begin(), second_value.end());
  tester.AddInput<MLFloat16>("auxiliary_value", {1, 2, 1, kHeadSize}, auxiliary_value);
  tester.AddInput<int32_t>("auxiliary_lengths", {1}, {2});
  tester.AddOutput<MLFloat16>("output", {1, kHeadSize}, HalfVector(5.0f));
  tester.SetOutputTolerance(0.01f);
  RunWebGpu(tester);
}

TEST(SparsePagedAttention, WebGpu_CurrentPrefillReadsSlotMappedKeyValue) {
  if (DefaultWebGpuExecutionProvider() == nullptr) {
    GTEST_SKIP() << "WebGPU EP not available.";
  }

  OpTester tester("SparsePagedAttention", 1, kMSDomain);
  AddAttributes(tester);
  tester.AddInput<MLFloat16>("query", {2, kHeadSize}, HalfVector(0.0f, 2 * kHeadSize));
  tester.AddInput<MLFloat16>("key", {2, kHeadSize}, HalfVector(0.0f, 2 * kHeadSize));
  auto values = HalfVector(2.0f);
  const auto second_value = HalfVector(4.0f);
  values.insert(values.end(), second_value.begin(), second_value.end());
  tester.AddInput<MLFloat16>("value", {2, kHeadSize}, values);
  auto cached_values = HalfVector(0.0f, kCacheElementCount);
  std::fill_n(cached_values.begin(), kHeadSize, MLFloat16(9.0f));
  std::fill_n(cached_values.begin() + kHeadSize, kHeadSize, MLFloat16(8.0f));
  tester.AddInput<MLFloat16>("key_cache", {1, kBlockSize, 1, kHeadSize},
                             HalfVector(0.0f, kCacheElementCount));
  tester.AddInput<MLFloat16>("value_cache", {1, kBlockSize, 1, kHeadSize}, cached_values);
  tester.AddInput<int32_t>("cumulative_sequence_length", {2}, {0, 2});
  tester.AddInput<int32_t>("past_seqlens", {1}, {0});
  tester.AddInput<int32_t>("block_table", {1, 1}, {0});
  tester.AddInput<int32_t>("slot_mapping", {2}, {2, 3});
  tester.AddInput<int32_t>("selected_indices", {2, 2}, {0, -1, 0, 1});
  tester.AddInput<int32_t>("selected_counts", {2}, {1, 2});
  auto expected = HalfVector(2.0f);
  const auto second_expected = HalfVector(3.0f);
  expected.insert(expected.end(), second_expected.begin(), second_expected.end());
  tester.AddOutput<MLFloat16>("output", {2, kHeadSize}, expected);
  tester.SetOutputTolerance(0.01f);
  RunWebGpu(tester);
}

TEST(SparsePagedAttention, WebGpu_BlockTableScatterRejectsOutOfRangeLogicalBlock) {
  if (DefaultWebGpuExecutionProvider() == nullptr) {
    GTEST_SKIP() << "WebGPU EP not available.";
  }

  constexpr int kNumBlocks = 2;
  std::vector<MLFloat16> value_cache(kNumBlocks * kCacheElems, MLFloat16(0.0f));
  SetConstantCacheRow(value_cache, 0, kHeadSize, 5.0f);

  OpTester tester("SparsePagedAttention", 1, kMSDomain);
  AddAttributes(tester);
  tester.AddInput<MLFloat16>("query", {1, kHeadSize}, HalfVector(0.0f));
  tester.AddInput<MLFloat16>("key", {1, kHeadSize}, HalfVector(0.0f));
  tester.AddInput<MLFloat16>("value", {1, kHeadSize}, HalfVector(7.0f));
  tester.AddInput<MLFloat16>("key_cache", {kNumBlocks, kBlockSize, 1, kHeadSize},
                             HalfVector(0.0f, kNumBlocks * kCacheElems));
  tester.AddInput<MLFloat16>("value_cache", {kNumBlocks, kBlockSize, 1, kHeadSize}, value_cache);
  tester.AddInput<int32_t>("cumulative_sequence_length", {3}, {0, 1, 1});
  tester.AddInput<int32_t>("past_seqlens", {2}, {kBlockSize, 0});
  tester.AddInput<int32_t>("block_table", {2, 1}, {0, 1});
  tester.AddOptionalInputEdge<int32_t>();  // derive the cache slot from block_table
  tester.AddInput<int32_t>("selected_indices", {1, 1}, {0});
  tester.AddInput<int32_t>("selected_counts", {1}, {1});
  tester.AddOutput<MLFloat16>("output", {1, kHeadSize}, HalfVector(5.0f));
  tester.AddOutput<MLFloat16>("key_cache_out", {kNumBlocks, kBlockSize, 1, kHeadSize},
                              HalfVector(0.0f, kNumBlocks * kCacheElems));
  tester.AddOutput<MLFloat16>("value_cache_out", {kNumBlocks, kBlockSize, 1, kHeadSize},
                              value_cache);
  tester.SetOutputTolerance(0.01f);
  RunWebGpu(tester);
}

TEST(SparsePagedAttention, WebGpu_RejectsOversizedHeadCounts) {
  if (DefaultWebGpuExecutionProvider() == nullptr) {
    GTEST_SKIP() << "WebGPU EP not available.";
  }

  for (const auto& test_case :
       std::vector<std::tuple<const char*, int64_t, const char*>>{
           {"num_heads", static_cast<int64_t>(std::numeric_limits<int>::max()) + 1,
            "num_heads must not exceed INT_MAX"},
           {"num_heads", int64_t{1} << 32, "num_heads must not exceed INT_MAX"},
           {"kv_num_heads", static_cast<int64_t>(std::numeric_limits<int>::max()) + 1,
            "kv_num_heads must not exceed INT_MAX"}}) {
    OpTester tester("SparsePagedAttention", 1, kMSDomain);
    AddSingleTokenPrefix(tester, HalfVector(0.0f), HalfVector(0.0f), HalfVector(0.0f), {0}, 1);
    tester.AddAttribute<int64_t>(std::get<0>(test_case), std::get<1>(test_case));
    tester.AddOutput<MLFloat16>("output", {1, kHeadSize}, HalfVector(0.0f));
    RunWebGpu(tester, OpTester::ExpectResult::kExpectFailure, std::get<2>(test_case));
  }
}

TEST(SparsePagedAttention, WebGpu_RejectsInvalidIntegerAttributes) {
  if (DefaultWebGpuExecutionProvider() == nullptr) {
    GTEST_SKIP() << "WebGPU EP not available.";
  }

  for (const char* attribute : {"is_causal", "do_rotary", "rotary_interleaved", "auxiliary_kv_shared"}) {
    OpTester tester("SparsePagedAttention", 1, kMSDomain);
    AddSingleTokenPrefix(tester, HalfVector(0.0f), HalfVector(0.0f), HalfVector(0.0f), {0}, 1);
    tester.AddAttribute<int64_t>(attribute, 2);
    tester.AddOutput<MLFloat16>("output", {1, kHeadSize}, HalfVector(0.0f));
    RunWebGpu(tester, OpTester::ExpectResult::kExpectFailure,
              std::string(attribute) + " must be 0 or 1");
  }

  for (const auto& test_case :
       std::vector<std::tuple<const char*, int64_t, const char*>>{
           {"local_window_size", -2, "local_window_size must be in the range [-1, INT_MAX]"},
           {"local_window_size", static_cast<int64_t>(std::numeric_limits<int>::max()) + 1,
            "local_window_size must be in the range [-1, INT_MAX]"},
           {"rotary_offset", -1, "rotary_offset must be in the range [0, INT_MAX]"},
           {"rotary_offset", static_cast<int64_t>(std::numeric_limits<int>::max()) + 1,
            "rotary_offset must be in the range [0, INT_MAX]"}}) {
    OpTester tester("SparsePagedAttention", 1, kMSDomain);
    AddSingleTokenPrefix(tester, HalfVector(0.0f), HalfVector(0.0f), HalfVector(0.0f), {0}, 1);
    tester.AddAttribute<int64_t>(std::get<0>(test_case), std::get<1>(test_case));
    tester.AddOutput<MLFloat16>("output", {1, kHeadSize}, HalfVector(0.0f));
    RunWebGpu(tester, OpTester::ExpectResult::kExpectFailure, std::get<2>(test_case));
  }
}

TEST(SparsePagedAttention, WebGpu_PackedQkvRotaryAndBlockTableScatter) {
  if (DefaultWebGpuExecutionProvider() == nullptr) {
    GTEST_SKIP() << "WebGPU EP not available.";
  }

  constexpr int kNumBlocks = 2;
  constexpr int kRotaryHeadSize = 16;
  constexpr int kRotaryCacheElems = kBlockSize * kRotaryHeadSize;
  constexpr int kPackedSize = 3 * kRotaryHeadSize;
  std::vector<MLFloat16> packed_qkv(kPackedSize, MLFloat16(0.0f));
  std::fill_n(packed_qkv.begin() + 2 * kRotaryHeadSize, kRotaryHeadSize, MLFloat16(4.0f));
  std::vector<MLFloat16> expected_value_cache(kNumBlocks * kRotaryCacheElems, MLFloat16(0.0f));
  SetConstantCacheRow(expected_value_cache, kBlockSize, kRotaryHeadSize, 4.0f);

  OpTester tester("SparsePagedAttention", 1, kMSDomain);
  AddAttributes(tester);
  tester.AddAttribute<int64_t>("do_rotary", 1);
  tester.AddInput<MLFloat16>("query", {1, kPackedSize}, packed_qkv);
  tester.AddOptionalInputEdge<MLFloat16>();  // key is packed with query
  tester.AddOptionalInputEdge<MLFloat16>();  // value is packed with query
  tester.AddInput<MLFloat16>("key_cache", {kNumBlocks, kBlockSize, 1, kRotaryHeadSize},
                             HalfVector(0.0f, kNumBlocks * kRotaryCacheElems));
  tester.AddInput<MLFloat16>("value_cache", {kNumBlocks, kBlockSize, 1, kRotaryHeadSize},
                             HalfVector(0.0f, kNumBlocks * kRotaryCacheElems));
  tester.AddInput<int32_t>("cumulative_sequence_length", {2}, {0, 1});
  tester.AddInput<int32_t>("past_seqlens", {1}, {0});
  tester.AddInput<int32_t>("block_table", {1, 1}, {1});
  tester.AddOptionalInputEdge<int32_t>();  // derive the cache slot from block_table
  tester.AddInput<int32_t>("selected_indices", {1, 1}, {0});
  tester.AddInput<int32_t>("selected_counts", {1}, {1});
  tester.AddOptionalInputEdge<MLFloat16>();  // auxiliary_key
  tester.AddOptionalInputEdge<MLFloat16>();  // auxiliary_value
  tester.AddOptionalInputEdge<int32_t>();    // auxiliary_lengths
  tester.AddInput<MLFloat16>("cos_cache", {1, kRotaryHeadSize / 2},
                             HalfVector(1.0f, kRotaryHeadSize / 2));
  tester.AddInput<MLFloat16>("sin_cache", {1, kRotaryHeadSize / 2},
                             HalfVector(0.0f, kRotaryHeadSize / 2));
  tester.AddOutput<MLFloat16>("output", {1, kRotaryHeadSize},
                              HalfVector(4.0f, kRotaryHeadSize));
  tester.AddOutput<MLFloat16>("key_cache_out", {kNumBlocks, kBlockSize, 1, kRotaryHeadSize},
                              HalfVector(0.0f, kNumBlocks * kRotaryCacheElems));
  tester.AddOutput<MLFloat16>("value_cache_out", {kNumBlocks, kBlockSize, 1, kRotaryHeadSize},
                              expected_value_cache);
  tester.SetOutputTolerance(0.01f);
  RunWebGpu(tester);
}

TEST(SparsePagedAttention, WebGpu_SinkSoftcapAndNonCausalSelection) {
  if (DefaultWebGpuExecutionProvider() == nullptr) {
    GTEST_SKIP() << "WebGPU EP not available.";
  }

  std::vector<MLFloat16> query(2 * kHeadSize, MLFloat16(0.0f));
  query[0] = MLFloat16(1.0f);
  query[kHeadSize] = MLFloat16(1.0f);
  std::vector<MLFloat16> key(2 * kHeadSize, MLFloat16(0.0f));
  key[kHeadSize] = MLFloat16(2.0f);
  std::vector<MLFloat16> value;
  value.insert(value.end(), kHeadSize, MLFloat16(1.0f));
  value.insert(value.end(), kHeadSize, MLFloat16(3.0f));

  const float capped_future_logit = std::tanh(2.0f);
  const float denominator = 1.0f + std::exp(capped_future_logit) + std::exp(0.5f);
  const float expected_value = (1.0f + 3.0f * std::exp(capped_future_logit)) / denominator;

  OpTester tester("SparsePagedAttention", 1, kMSDomain);
  AddAttributes(tester);
  tester.AddAttribute<float>("scale", 1.0f);
  tester.AddAttribute<float>("softcap", 1.0f);
  tester.AddAttribute<int64_t>("is_causal", 0);
  tester.AddInput<MLFloat16>("query", {2, kHeadSize}, query);
  tester.AddInput<MLFloat16>("key", {2, kHeadSize}, key);
  tester.AddInput<MLFloat16>("value", {2, kHeadSize}, value);
  tester.AddInput<MLFloat16>("key_cache", {1, kBlockSize, 1, kHeadSize},
                             HalfVector(0.0f, kCacheElems));
  tester.AddInput<MLFloat16>("value_cache", {1, kBlockSize, 1, kHeadSize},
                             HalfVector(0.0f, kCacheElems));
  tester.AddInput<int32_t>("cumulative_sequence_length", {2}, {0, 2});
  tester.AddInput<int32_t>("past_seqlens", {1}, {0});
  tester.AddInput<int32_t>("block_table", {1, 1}, {0});
  tester.AddInput<int32_t>("slot_mapping", {2}, {0, 1});
  tester.AddInput<int32_t>("selected_indices", {2, 2}, {0, 1, 0, 1});
  tester.AddInput<int32_t>("selected_counts", {2}, {2, 2});
  tester.AddOptionalInputEdge<MLFloat16>();  // auxiliary_key
  tester.AddOptionalInputEdge<MLFloat16>();  // auxiliary_value
  tester.AddOptionalInputEdge<int32_t>();    // auxiliary_lengths
  tester.AddOptionalInputEdge<MLFloat16>();  // cos_cache
  tester.AddOptionalInputEdge<MLFloat16>();  // sin_cache
  tester.AddInput<MLFloat16>("head_sink", {1}, {MLFloat16(0.5f)});
  tester.AddOutput<MLFloat16>("output", {2, kHeadSize},
                              HalfVector(expected_value, 2 * kHeadSize));
  tester.SetOutputTolerance(0.01f);
  RunWebGpu(tester);
}

// local_plus_selected + selected_kv_source='auxiliary' with a shared auxiliary
// K/V tensor. The local window contributes the main-cache value (1.0) and the
// selection contributes the auxiliary value (3.0). Because both partial states
// are merged into a single softmax, the result is their mean (2.0). Two
// independent softmaxes averaged afterwards would give the same number only by
// coincidence here, so the CUDA reference test uses the same configuration and
// both kernels must agree.
TEST(SparsePagedAttention, WebGpu_LocalAndSharedAuxiliaryUseJointSoftmax) {
  if (DefaultWebGpuExecutionProvider() == nullptr) {
    GTEST_SKIP() << "WebGPU EP not available.";
  }

  OpTester tester("SparsePagedAttention", 1, kMSDomain);
  AddCommonInputs(tester, 1.0f);
  tester.AddAttribute<std::string>("attention_mode", "local_plus_selected");
  tester.AddAttribute<std::string>("selected_kv_source", "auxiliary");
  tester.AddAttribute<int64_t>("auxiliary_kv_shared", 1);
  tester.AddAttribute<int64_t>("local_window_size", 1);
  tester.AddInput<MLFloat16>("auxiliary_key", {1, 1, 1, kHeadSize},
                             std::vector<MLFloat16>(kHeadSize, MLFloat16(3.0f)));
  tester.AddOptionalInputEdge<MLFloat16>();
  tester.AddInput<int32_t>("auxiliary_lengths", {1}, {1});
  tester.AddOutput<MLFloat16>("output", {1, kHeadSize},
                              std::vector<MLFloat16>(kHeadSize, MLFloat16(2.0f)));
  tester.SetOutputTolerance(0.01f);
  RunWebGpu(tester);
}

// A non-negative slot_mapping entry stores the current K/V and the cache
// outputs must observe that store.
TEST(SparsePagedAttention, WebGpu_SlotMappingWritesCacheOutputs) {
  if (DefaultWebGpuExecutionProvider() == nullptr) {
    GTEST_SKIP() << "WebGPU EP not available.";
  }

  std::vector<MLFloat16> expected_value_cache(kCacheElems, MLFloat16(0.0f));
  for (int i = 0; i < kHeadSize; ++i) {
    expected_value_cache[i] = MLFloat16(7.0f);
  }

  OpTester tester("SparsePagedAttention", 1, kMSDomain);
  AddCacheProbeInputs(tester, /*current_value*/ 7.0f, /*cached_value_at_slot0*/ 5.0f,
                      /*slot_mapping_value*/ 0);
  tester.AddOutput<MLFloat16>("output", {1, kHeadSize},
                              std::vector<MLFloat16>(kHeadSize, MLFloat16(7.0f)));
  tester.AddOutput<MLFloat16>("key_cache_out", {1, kBlockSize, 1, kHeadSize},
                              std::vector<MLFloat16>(kCacheElems, MLFloat16(0.0f)));
  tester.AddOutput<MLFloat16>("value_cache_out", {1, kBlockSize, 1, kHeadSize},
                              expected_value_cache);
  tester.SetOutputTolerance(0.01f);
  RunWebGpu(tester);
}

// slot_mapping == -1 suppresses the store. The previously cached value must
// survive in value_cache_out and must be what the selection reads back, proving
// the suppression happens before the write rather than after it.
TEST(SparsePagedAttention, WebGpu_NegativeSlotMappingSuppressesCacheWrite) {
  if (DefaultWebGpuExecutionProvider() == nullptr) {
    GTEST_SKIP() << "WebGPU EP not available.";
  }

  std::vector<MLFloat16> expected_value_cache(kCacheElems, MLFloat16(0.0f));
  for (int i = 0; i < kHeadSize; ++i) {
    expected_value_cache[i] = MLFloat16(5.0f);
  }

  OpTester tester("SparsePagedAttention", 1, kMSDomain);
  AddCacheProbeInputs(tester, /*current_value*/ 7.0f, /*cached_value_at_slot0*/ 5.0f,
                      /*slot_mapping_value*/ -1);
  tester.AddOutput<MLFloat16>("output", {1, kHeadSize},
                              std::vector<MLFloat16>(kHeadSize, MLFloat16(5.0f)));
  tester.AddOutput<MLFloat16>("key_cache_out", {1, kBlockSize, 1, kHeadSize},
                              std::vector<MLFloat16>(kCacheElems, MLFloat16(0.0f)));
  tester.AddOutput<MLFloat16>("value_cache_out", {1, kBlockSize, 1, kHeadSize},
                              expected_value_cache);
  tester.SetOutputTolerance(0.01f);
  RunWebGpu(tester);
}

// Validation: selected_indices must be 2-D (token_count, max_selected_entries).
// A rank-1 tensor is type-correct, so only the kernel can reject it, and it must
// do so explicitly instead of reinterpreting the buffer.
TEST(SparsePagedAttention, WebGpu_RejectsMalformedSelectedIndices) {
  if (DefaultWebGpuExecutionProvider() == nullptr) {
    GTEST_SKIP() << "WebGPU EP not available.";
  }

  OpTester tester("SparsePagedAttention", 1, kMSDomain);
  tester.AddAttribute<int64_t>("num_heads", 1);
  tester.AddAttribute<int64_t>("kv_num_heads", 1);
  tester.AddInput<MLFloat16>("query", {1, kHeadSize},
                             std::vector<MLFloat16>(kHeadSize, MLFloat16(0.0f)));
  tester.AddInput<MLFloat16>("key", {1, kHeadSize},
                             std::vector<MLFloat16>(kHeadSize, MLFloat16(0.0f)));
  tester.AddInput<MLFloat16>("value", {1, kHeadSize},
                             std::vector<MLFloat16>(kHeadSize, MLFloat16(1.0f)));
  tester.AddInput<MLFloat16>("key_cache", {1, kBlockSize, 1, kHeadSize},
                             std::vector<MLFloat16>(kCacheElems, MLFloat16(0.0f)));
  tester.AddInput<MLFloat16>("value_cache", {1, kBlockSize, 1, kHeadSize},
                             std::vector<MLFloat16>(kCacheElems, MLFloat16(0.0f)));
  tester.AddInput<int32_t>("cumulative_sequence_length", {2}, {0, 1});
  tester.AddInput<int32_t>("past_seqlens", {1}, {0});
  tester.AddInput<int32_t>("block_table", {1, 1}, {0});
  tester.AddInput<int32_t>("slot_mapping", {1}, {0});
  tester.AddInput<int32_t>("selected_indices", {2}, {0, -1});
  tester.AddInput<int32_t>("selected_counts", {1}, {1});
  tester.AddOutput<MLFloat16>("output", {1, kHeadSize},
                              std::vector<MLFloat16>(kHeadSize, MLFloat16(0.0f)));
  RunWebGpu(tester, OpTester::ExpectResult::kExpectFailure,
            "selected_indices must have shape");
}

// Validation: auxiliary inputs are meaningless when the selection addresses the
// main cache, and are rejected rather than silently ignored.
TEST(SparsePagedAttention, WebGpu_RejectsAuxiliaryInputsWithMainSelection) {
  if (DefaultWebGpuExecutionProvider() == nullptr) {
    GTEST_SKIP() << "WebGPU EP not available.";
  }

  OpTester tester("SparsePagedAttention", 1, kMSDomain);
  AddCommonInputs(tester, 1.0f);
  tester.AddAttribute<std::string>("selected_kv_source", "main");
  tester.AddInput<MLFloat16>("auxiliary_key", {1, 1, 1, kHeadSize},
                             std::vector<MLFloat16>(kHeadSize, MLFloat16(3.0f)));
  tester.AddOptionalInputEdge<MLFloat16>();
  tester.AddInput<int32_t>("auxiliary_lengths", {1}, {1});
  tester.AddOutput<MLFloat16>("output", {1, kHeadSize},
                              std::vector<MLFloat16>(kHeadSize, MLFloat16(0.0f)));
  RunWebGpu(tester, OpTester::ExpectResult::kExpectFailure,
            "Auxiliary inputs must be absent");
}

// The distinguishing property of this op is that the main-cache candidates and
// the auxiliary candidates share *one* softmax. This test makes that observable:
// the logits are non-zero and non-uniform, the two sources contribute a
// different number of candidates (3 local vs. 2 auxiliary), and the source with
// the larger logits carries the smaller values. Averaging two independent
// softmaxes would land far away from the joint result, and the test asserts that
// the two references really do differ so it cannot silently stop discriminating.
TEST(SparsePagedAttention, WebGpu_JointSoftmaxDiffersFromIndependentAveraging) {
  if (DefaultWebGpuExecutionProvider() == nullptr) {
    GTEST_SKIP() << "WebGPU EP not available.";
  }

  // scale=1 and a one-hot query turn every logit into the key's first element,
  // so the expected distribution is exact rather than a floating-point artifact
  // of 1/sqrt(head_size).
  std::vector<MLFloat16> query(kHeadSize, MLFloat16(0.0f));
  query[0] = MLFloat16(1.0f);

  std::vector<MLFloat16> key_cache(kCacheElems, MLFloat16(0.0f));
  SetCacheRow(key_cache, 0, kHeadSize, {2.0f});
  SetCacheRow(key_cache, 1, kHeadSize, {1.0f});
  SetCacheRow(key_cache, 2, kHeadSize, {0.0f});

  std::vector<MLFloat16> value_cache(kCacheElems, MLFloat16(0.0f));
  SetConstantCacheRow(value_cache, 0, kHeadSize, 1.0f);
  SetConstantCacheRow(value_cache, 1, kHeadSize, 2.0f);
  SetConstantCacheRow(value_cache, 2, kHeadSize, 3.0f);

  constexpr int kAuxCapacity = 4;
  std::vector<MLFloat16> auxiliary_key(kAuxCapacity * kHeadSize, MLFloat16(0.0f));
  SetCacheRow(auxiliary_key, 0, kHeadSize, {-1.0f});
  SetCacheRow(auxiliary_key, 1, kHeadSize, {-2.0f});
  std::vector<MLFloat16> auxiliary_value(kAuxCapacity * kHeadSize, MLFloat16(0.0f));
  SetConstantCacheRow(auxiliary_value, 0, kHeadSize, 4.0f);
  SetConstantCacheRow(auxiliary_value, 1, kHeadSize, 5.0f);

  const std::vector<float> main_logits{2.0f, 1.0f, 0.0f};
  const std::vector<float> main_values{1.0f, 2.0f, 3.0f};
  const std::vector<float> aux_logits{-1.0f, -2.0f};
  const std::vector<float> aux_values{4.0f, 5.0f};
  std::vector<float> all_logits(main_logits);
  all_logits.insert(all_logits.end(), aux_logits.begin(), aux_logits.end());
  std::vector<float> all_values(main_values);
  all_values.insert(all_values.end(), aux_values.begin(), aux_values.end());

  const float expected = JointSoftmax(all_logits, all_values);
  const float independent_average =
      0.5f * (JointSoftmax(main_logits, main_values) + JointSoftmax(aux_logits, aux_values));
  ASSERT_GT(std::abs(expected - independent_average), 0.5f)
      << "the configuration no longer separates a joint softmax from independent averaging";

  OpTester tester("SparsePagedAttention", 1, kMSDomain);
  tester.AddAttribute<int64_t>("num_heads", 1);
  tester.AddAttribute<int64_t>("kv_num_heads", 1);
  tester.AddAttribute<float>("scale", 1.0f);
  tester.AddAttribute<std::string>("attention_mode", "local_plus_selected");
  tester.AddAttribute<std::string>("selected_kv_source", "auxiliary");
  tester.AddAttribute<int64_t>("local_window_size", 3);
  tester.AddInput<MLFloat16>("query", {1, kHeadSize}, query);
  tester.AddInput<MLFloat16>("key", {1, kHeadSize},
                             std::vector<MLFloat16>(kHeadSize, MLFloat16(0.0f)));
  tester.AddInput<MLFloat16>("value", {1, kHeadSize},
                             std::vector<MLFloat16>(kHeadSize, MLFloat16(0.0f)));
  tester.AddInput<MLFloat16>("key_cache", {1, kBlockSize, 1, kHeadSize}, key_cache);
  tester.AddInput<MLFloat16>("value_cache", {1, kBlockSize, 1, kHeadSize}, value_cache);
  tester.AddInput<int32_t>("cumulative_sequence_length", {2}, {0, 1});
  // The token sits at position 2, so the causal local window of 3 covers the
  // pre-populated cache slots 0..2.
  tester.AddInput<int32_t>("past_seqlens", {1}, {2});
  tester.AddInput<int32_t>("block_table", {1, 1}, {0});
  // -1 keeps the current K/V out of the cache so the attended rows are exactly
  // the ones written above.
  tester.AddInput<int32_t>("slot_mapping", {1}, {-1});
  tester.AddInput<int32_t>("selected_indices", {1, 3}, {0, 1, -1});
  tester.AddInput<int32_t>("selected_counts", {1}, {2});
  tester.AddInput<MLFloat16>("auxiliary_key", {1, kAuxCapacity, 1, kHeadSize}, auxiliary_key);
  tester.AddInput<MLFloat16>("auxiliary_value", {1, kAuxCapacity, 1, kHeadSize}, auxiliary_value);
  tester.AddInput<int32_t>("auxiliary_lengths", {1}, {2});
  tester.AddOutput<MLFloat16>("output", {1, kHeadSize},
                              std::vector<MLFloat16>(kHeadSize, MLFloat16(expected)));
  tester.SetOutputTolerance(0.01f);
  RunWebGpu(tester);
}

// Two requests packed into one call, two query heads sharing one KV head, and a
// per-token selection. The two heads read the same cache rows through different
// query vectors, so a broken GQA head mapping or a broken request lookup shows
// up as a wrong value rather than as a shape error.
TEST(SparsePagedAttention, WebGpu_GroupedQueryMultiRequestSelection) {
  if (DefaultWebGpuExecutionProvider() == nullptr) {
    GTEST_SKIP() << "WebGPU EP not available.";
  }

  constexpr int kGqaHeadSize = 8;
  constexpr int kNumHeads = 2;
  constexpr int kNumBlocks = 2;
  constexpr int kGqaCacheElems = kNumBlocks * kBlockSize * kGqaHeadSize;

  // head 0 reads key element 0, head 1 reads key element 1.
  const std::vector<MLFloat16> query{
      MLFloat16(1.0f), MLFloat16(0.0f), MLFloat16(0.0f), MLFloat16(0.0f),
      MLFloat16(0.0f), MLFloat16(0.0f), MLFloat16(0.0f), MLFloat16(0.0f),  // token 0, head 0
      MLFloat16(0.0f), MLFloat16(1.0f), MLFloat16(0.0f), MLFloat16(0.0f),
      MLFloat16(0.0f), MLFloat16(0.0f), MLFloat16(0.0f), MLFloat16(0.0f),  // token 0, head 1
      MLFloat16(1.0f), MLFloat16(0.0f), MLFloat16(0.0f), MLFloat16(0.0f),
      MLFloat16(0.0f), MLFloat16(0.0f), MLFloat16(0.0f), MLFloat16(0.0f),  // token 1, head 0
      MLFloat16(0.0f), MLFloat16(1.0f), MLFloat16(0.0f), MLFloat16(0.0f),
      MLFloat16(0.0f), MLFloat16(0.0f), MLFloat16(0.0f), MLFloat16(0.0f),  // token 1, head 1
      MLFloat16(1.0f), MLFloat16(0.0f), MLFloat16(0.0f), MLFloat16(0.0f),
      MLFloat16(0.0f), MLFloat16(0.0f), MLFloat16(0.0f), MLFloat16(0.0f),  // token 2, head 0
      MLFloat16(0.0f), MLFloat16(1.0f), MLFloat16(0.0f), MLFloat16(0.0f),
      MLFloat16(0.0f), MLFloat16(0.0f), MLFloat16(0.0f), MLFloat16(0.0f)};  // token 2, head 1

  // The current K/V of all three tokens is stored through slot_mapping and then
  // read back through the selection, so the scatter is part of what is verified.
  const std::vector<MLFloat16> key{
      MLFloat16(1.0f), MLFloat16(0.5f), MLFloat16(0.0f), MLFloat16(0.0f),
      MLFloat16(0.0f), MLFloat16(0.0f), MLFloat16(0.0f), MLFloat16(0.0f),
      MLFloat16(0.0f), MLFloat16(1.0f), MLFloat16(0.0f), MLFloat16(0.0f),
      MLFloat16(0.0f), MLFloat16(0.0f), MLFloat16(0.0f), MLFloat16(0.0f),
      MLFloat16(0.5f), MLFloat16(0.0f), MLFloat16(0.0f), MLFloat16(0.0f),
      MLFloat16(0.0f), MLFloat16(0.0f), MLFloat16(0.0f), MLFloat16(0.0f)};
  const std::vector<MLFloat16> value{
      MLFloat16(1.0f), MLFloat16(1.0f), MLFloat16(1.0f), MLFloat16(1.0f),
      MLFloat16(1.0f), MLFloat16(1.0f), MLFloat16(1.0f), MLFloat16(1.0f),
      MLFloat16(2.0f), MLFloat16(2.0f), MLFloat16(2.0f), MLFloat16(2.0f),
      MLFloat16(2.0f), MLFloat16(2.0f), MLFloat16(2.0f), MLFloat16(2.0f),
      MLFloat16(3.0f), MLFloat16(3.0f), MLFloat16(3.0f), MLFloat16(3.0f),
      MLFloat16(3.0f), MLFloat16(3.0f), MLFloat16(3.0f), MLFloat16(3.0f)};

  // Request 1 owns block 1; its position 0 is pre-populated, its position 3 is
  // the token stored below at flat slot 1 * kBlockSize + 3.
  std::vector<MLFloat16> key_cache(kGqaCacheElems, MLFloat16(0.0f));
  SetCacheRow(key_cache, kBlockSize, kGqaHeadSize, {2.0f, 1.0f});
  std::vector<MLFloat16> value_cache(kGqaCacheElems, MLFloat16(0.0f));
  SetConstantCacheRow(value_cache, kBlockSize, kGqaHeadSize, 4.0f);

  const float token0_head0 = JointSoftmax({1.0f}, {1.0f});
  const float token0_head1 = JointSoftmax({0.5f}, {1.0f});
  const float token1_head0 = JointSoftmax({1.0f, 0.0f}, {1.0f, 2.0f});
  const float token1_head1 = JointSoftmax({0.5f, 1.0f}, {1.0f, 2.0f});
  const float token2_head0 = JointSoftmax({2.0f, 0.5f}, {4.0f, 3.0f});
  const float token2_head1 = JointSoftmax({1.0f, 0.0f}, {4.0f, 3.0f});
  ASSERT_NE(token1_head0, token1_head1);
  ASSERT_NE(token2_head0, token2_head1);

  std::vector<MLFloat16> expected;
  for (float head_value : {token0_head0, token0_head1, token1_head0, token1_head1, token2_head0,
                           token2_head1}) {
    expected.insert(expected.end(), kGqaHeadSize, MLFloat16(head_value));
  }

  OpTester tester("SparsePagedAttention", 1, kMSDomain);
  tester.AddAttribute<int64_t>("num_heads", kNumHeads);
  tester.AddAttribute<int64_t>("kv_num_heads", 1);
  tester.AddAttribute<float>("scale", 1.0f);
  tester.AddInput<MLFloat16>("query", {3, kNumHeads * kGqaHeadSize}, query);
  tester.AddInput<MLFloat16>("key", {3, kGqaHeadSize}, key);
  tester.AddInput<MLFloat16>("value", {3, kGqaHeadSize}, value);
  tester.AddInput<MLFloat16>("key_cache", {kNumBlocks, kBlockSize, 1, kGqaHeadSize}, key_cache);
  tester.AddInput<MLFloat16>("value_cache", {kNumBlocks, kBlockSize, 1, kGqaHeadSize}, value_cache);
  // Request 0 owns tokens 0..1 at positions 0..1; request 1 owns token 2 at
  // position 3 (three cached positions precede it).
  tester.AddInput<int32_t>("cumulative_sequence_length", {3}, {0, 2, 3});
  tester.AddInput<int32_t>("past_seqlens", {2}, {0, 3});
  tester.AddInput<int32_t>("block_table", {2, 1}, {0, 1});
  tester.AddInput<int32_t>("slot_mapping", {3}, {0, 1, kBlockSize + 3});
  tester.AddInput<int32_t>("selected_indices", {3, 2}, {0, -1, 0, 1, 0, 3});
  tester.AddInput<int32_t>("selected_counts", {3}, {1, 2, 2});
  tester.AddOutput<MLFloat16>("output", {3, kNumHeads * kGqaHeadSize}, expected);
  tester.SetOutputTolerance(0.01f);
  RunWebGpu(tester);
}

// past_seqlens is caller-owned device data that the op never reads on the host.
// An extreme value must not overflow the i32 metadata arithmetic or turn into an
// unbounded local-window walk: the sanitized lengths are clamped to the
// positions the block table can address, here the 16 slots of the single block.
// With a zero query every logit is 0, so the result is the plain mean of those
// 16 cached value rows. Without the clamp this configuration asks the shader for
// ~2^31 candidates.
TEST(SparsePagedAttention, WebGpu_ExtremePastSeqlenClampsToCacheCapacity) {
  if (DefaultWebGpuExecutionProvider() == nullptr) {
    GTEST_SKIP() << "WebGPU EP not available.";
  }

  std::vector<MLFloat16> value_cache(kCacheElems, MLFloat16(0.0f));
  SetConstantCacheRow(value_cache, 0, kHeadSize, 8.0f);
  const float expected = 8.0f / static_cast<float>(kBlockSize);

  OpTester tester("SparsePagedAttention", 1, kMSDomain);
  tester.AddAttribute<int64_t>("num_heads", 1);
  tester.AddAttribute<int64_t>("kv_num_heads", 1);
  tester.AddAttribute<std::string>("attention_mode", "local_plus_selected");
  // An unbounded local window, so the candidate count is decided purely by the
  // sanitized lengths.
  tester.AddAttribute<int64_t>("local_window_size", -1);
  tester.AddInput<MLFloat16>("query", {1, kHeadSize},
                             std::vector<MLFloat16>(kHeadSize, MLFloat16(0.0f)));
  tester.AddInput<MLFloat16>("key", {1, kHeadSize},
                             std::vector<MLFloat16>(kHeadSize, MLFloat16(0.0f)));
  tester.AddInput<MLFloat16>("value", {1, kHeadSize},
                             std::vector<MLFloat16>(kHeadSize, MLFloat16(0.0f)));
  tester.AddInput<MLFloat16>("key_cache", {1, kBlockSize, 1, kHeadSize},
                             std::vector<MLFloat16>(kCacheElems, MLFloat16(0.0f)));
  tester.AddInput<MLFloat16>("value_cache", {1, kBlockSize, 1, kHeadSize}, value_cache);
  tester.AddInput<int32_t>("cumulative_sequence_length", {2}, {0, 1});
  tester.AddInput<int32_t>("past_seqlens", {1},
                           std::vector<int32_t>{std::numeric_limits<int32_t>::max()});
  tester.AddInput<int32_t>("block_table", {1, 1}, {0});
  tester.AddInput<int32_t>("slot_mapping", {1}, {-1});
  // Position 0 is already inside the local window, so the de-duplication rule
  // must keep it from being weighted twice.
  tester.AddInput<int32_t>("selected_indices", {1, 2}, {0, -1});
  tester.AddInput<int32_t>("selected_counts", {1}, {1});
  tester.AddOutput<MLFloat16>("output", {1, kHeadSize},
                              std::vector<MLFloat16>(kHeadSize, MLFloat16(expected)));
  tester.SetOutputTolerance(0.01f);
  RunWebGpu(tester);
}

// The same guarantee for cumulative_sequence_length: a length far beyond the
// packed token count must not overflow main_length. Sanitization clamps the
// cumulative range to the token count, so the single token keeps position 0 and
// attends the one selected cache row.
TEST(SparsePagedAttention, WebGpu_ExtremeCumulativeSequenceLengthIsSanitized) {
  if (DefaultWebGpuExecutionProvider() == nullptr) {
    GTEST_SKIP() << "WebGPU EP not available.";
  }

  std::vector<MLFloat16> value_cache(kCacheElems, MLFloat16(0.0f));
  SetConstantCacheRow(value_cache, 0, kHeadSize, 6.0f);

  OpTester tester("SparsePagedAttention", 1, kMSDomain);
  tester.AddAttribute<int64_t>("num_heads", 1);
  tester.AddAttribute<int64_t>("kv_num_heads", 1);
  tester.AddInput<MLFloat16>("query", {1, kHeadSize},
                             std::vector<MLFloat16>(kHeadSize, MLFloat16(0.0f)));
  tester.AddInput<MLFloat16>("key", {1, kHeadSize},
                             std::vector<MLFloat16>(kHeadSize, MLFloat16(0.0f)));
  tester.AddInput<MLFloat16>("value", {1, kHeadSize},
                             std::vector<MLFloat16>(kHeadSize, MLFloat16(0.0f)));
  tester.AddInput<MLFloat16>("key_cache", {1, kBlockSize, 1, kHeadSize},
                             std::vector<MLFloat16>(kCacheElems, MLFloat16(0.0f)));
  tester.AddInput<MLFloat16>("value_cache", {1, kBlockSize, 1, kHeadSize}, value_cache);
  tester.AddInput<int32_t>(
      "cumulative_sequence_length", {2},
      std::vector<int32_t>{0, std::numeric_limits<int32_t>::max()});
  tester.AddInput<int32_t>("past_seqlens", {1},
                           std::vector<int32_t>{std::numeric_limits<int32_t>::max()});
  tester.AddInput<int32_t>("block_table", {1, 1}, {0});
  tester.AddInput<int32_t>("slot_mapping", {1}, {-1});
  tester.AddInput<int32_t>("selected_indices", {1, 2}, {0, -1});
  tester.AddInput<int32_t>("selected_counts", {1}, {1});
  tester.AddOutput<MLFloat16>("output", {1, kHeadSize},
                              std::vector<MLFloat16>(kHeadSize, MLFloat16(6.0f)));
  tester.SetOutputTolerance(0.01f);
  RunWebGpu(tester);
}

}  // namespace test
}  // namespace onnxruntime
