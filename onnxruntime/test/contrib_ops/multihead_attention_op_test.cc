// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <algorithm>
#include <cmath>
#include <limits>

#include "core/framework/session_options.h"
#include "core/platform/env_var_utils.h"
#include "gtest/gtest.h"
#include "test/common/tensor_op_test_utils.h"
#include "test/common/cuda_op_test_utils.h"
#include "test/providers/provider_test_utils.h"
#include "test/util/include/default_providers.h"
#include "test/util/include/scoped_env_vars.h"
#include "test/contrib_ops/attention_op_test_helper.h"

namespace onnxruntime {
namespace test {

#if USE_MEMORY_EFFICIENT_ATTENTION
static void TestMeaDifferentHeadSizeBuckets(int qk_head_size, int v_head_size) {
  // The kernel accumulates the output over tiles of 128 keys. Each tile has its own logit and value, so that dropping,
  // repeating or not rescaling the partial result of the first tile changes the output.
  constexpr int kTileKeys = 128;
  constexpr int kSeq = 2 * kTileKeys;
  SCOPED_TRACE(::testing::Message() << "QK=" << qk_head_size << " V=" << v_head_size);
  std::vector<float> q(kSeq * qk_head_size, 0.0f);
  std::vector<float> k(kSeq * qk_head_size, 0.0f);
  std::vector<float> v(kSeq * v_head_size, 0.0f);
  for (int s = 0; s < kSeq; ++s) {
    const float tile = static_cast<float>(s / kTileKeys);
    for (int h = v_head_size; h < qk_head_size; ++h) {
      q[s * qk_head_size + h] = 1.0f;
      k[s * qk_head_size + h] = tile;
    }
    for (int h = 0; h < v_head_size; ++h) {
      v[s * v_head_size + h] = 1.0f + 2.0f * tile;
    }
  }

  OpTester test("MultiHeadAttention", 1, onnxruntime::kMSDomain);
  test.AddAttribute<int64_t>("num_heads", 1);
  test.AddAttribute<float>("scale", 1.0f / (qk_head_size - v_head_size));
  test.AddInput<MLFloat16>("query", {1, kSeq, qk_head_size}, ToFloat16(q));
  test.AddInput<MLFloat16>("key", {1, kSeq, qk_head_size}, ToFloat16(k));
  test.AddInput<MLFloat16>("value", {1, kSeq, v_head_size}, ToFloat16(v));
  // Half of the keys have logit 0 and value 1, the other half logit 1 and value 3.
  const float e = std::exp(1.0f);
  std::vector<float> expected(kSeq * v_head_size, (1.0f + 3.0f * e) / (1.0f + e));
  test.AddOutput<MLFloat16>("output", {1, kSeq, v_head_size}, ToFloat16(expected), false, 0, 0.02f);

  std::vector<std::unique_ptr<IExecutionProvider>> execution_providers;
  execution_providers.push_back(DefaultCudaExecutionProvider());
  testing::internal::CaptureStdout();
  test.Run(OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &execution_providers);
  const std::string debug_output = testing::internal::GetCapturedStdout();
  std::cout << debug_output;  // Includes the failure messages of Run.
  EXPECT_NE(debug_output.find("SdpaKernel=EFFICIENT_ATTENTION"), std::string::npos);
}
#endif

TEST(MultiHeadAttentionTest, MemoryEfficientDifferentHeadSizeBuckets) {
#if !USE_MEMORY_EFFICIENT_ATTENTION
  GTEST_SKIP() << "Memory Efficient Attention not compiled";
#else
  if (!HasCudaEnvironment(800)) {
    GTEST_SKIP() << "Requires CUDA SM 8.0 or newer";
  }
  ScopedEnvironmentVariables scoped_env_vars{
      EnvVarMap{{onnxruntime::contrib::attention::kDisableFlashAttention, "1"},
                {onnxruntime::contrib::attention::kDisableTrtFlashAttention, "1"},
                {onnxruntime::contrib::attention::kDisableFusedSelfAttention, "1"},
                {onnxruntime::contrib::attention::kDisableFusedCrossAttention, "1"},
                {onnxruntime::contrib::attention::kDisableMemoryEfficientAttention, "0"},
                {onnxruntime::contrib::attention::kEnableCudnnFlashAttention, "0"},
                {onnxruntime::contrib::attention::kEnableAttentionKernelDebugInfo, "1"}}};
  TestMeaDifferentHeadSizeBuckets(128, 64);
  TestMeaDifferentHeadSizeBuckets(192, 128);
#endif
}

static void RunMultiHeadAttentionTest(
    const std::vector<float>& query_data,               // query:                 [batch_size, sequence_length, hidden_size]
    const std::vector<float>& key_data,                 // key:                   [batch_size, kv_sequence_length, hidden_size]
    const std::vector<float>& value_data,               // value:                 [batch_size, kv_sequence_length, v_hidden_size]
    const std::vector<float>& kv_data,                  // packed_kv:             [batch_size, kv_sequence_length, num_heads, 2, head_size]
    const std::vector<float>& qkv_data,                 // packed_qkv:            [batch_size, sequence_length, num_heads, 3, head_size]
    const std::vector<float>& bias_data,                // bias:                  [hidden_size + hidden_size + v_hidden_size] or empty
    const std::vector<float>& attention_bias_data,      // attention_bias:        [1, num_heads, sequence_length, total_sequence_length]
    const std::vector<float>& past_key_data,            // past_key:              [batch_size, num_heads, kv_sequence_length, head_size]
    const std::vector<float>& past_value_data,          // past_value:            [batch_size, num_heads, kv_sequence_length, head_size]
    const std::vector<int32_t>& past_seq_len_data,      // past_sequence_length:  [1] or empty
    const std::vector<int32_t>& cache_indir_data,       // cache_indirection:     [batch_size, num_beams, max_sequence_length] or empty
    const std::vector<float>& present_key_data,         // present_key:           [batch_size, num_heads, total_sequence_length, head_size]
    const std::vector<float>& present_value_data,       // present_value:         [batch_size, num_heads, total_sequence_length, head_size]
    const std::vector<int32_t>& key_padding_mask_data,  // key_padding_mask:      see below
    AttentionMaskType mask_type,                        //                        1 for [batch_size], 2 for [batch_size, kv_sequence_length]
    const std::vector<float>& output_data,              // output:                [batch_size, sequence_length, v_hidden_size]
    const std::vector<float>& output_qk_data,           // output_qk:             [batch_size, num_heads, sequence_length, total_sequence_length] or empty
    int num_heads,
    int batch_size,
    int sequence_length,
    int kv_sequence_length,
    int hidden_size,
    int v_hidden_size,
    int num_beams,
    int max_sequence_length,
    bool is_static_kv = true,
    bool buffer_share = false,
    bool use_float16 = false,
    bool is_unidirectional = false,
    bool disable_cpu = false,  // some cases not supported in cpu right now.
    bool disable_cuda = false,
    bool disable_webgpu = false,
    bool disable_dml = false) {
  kv_sequence_length = (kv_sequence_length == 0 ? sequence_length : kv_sequence_length);
  int past_sequence_length = (past_seq_len_data.size() == 0) ? 0 : past_seq_len_data[0];

  int min_cuda_architecture = use_float16 ? 750 : 0;
  bool enable_cuda = HasCudaEnvironment(min_cuda_architecture) && !disable_cuda;
  bool enable_cpu = (nullptr != DefaultCpuExecutionProvider().get()) && !use_float16 && !disable_cpu;
  bool enable_dml = (nullptr != DefaultDmlExecutionProvider().get()) && !disable_dml;
  bool enable_webgpu = (nullptr != DefaultWebGpuExecutionProvider().get()) && !disable_webgpu;

  if (enable_cpu || enable_cuda || enable_dml || enable_webgpu) {
    OpTester tester("MultiHeadAttention", 1, onnxruntime::kMSDomain);
    tester.AddAttribute<int64_t>("num_heads", static_cast<int64_t>(num_heads));
    tester.AddAttribute<int64_t>("unidirectional", static_cast<int64_t>(is_unidirectional ? 1 : 0));
    tester.AddAttribute<float>("mask_filter_value", static_cast<float>(-10000.0f));

    std::vector<int64_t> query_dims = {batch_size, sequence_length, hidden_size};
    std::vector<int64_t> key_dims = {batch_size, is_static_kv ? kv_sequence_length : sequence_length, hidden_size};
    std::vector<int64_t> value_dims = {batch_size, is_static_kv ? kv_sequence_length : sequence_length, v_hidden_size};
    std::vector<int64_t> bias_dims = {hidden_size + hidden_size + v_hidden_size};

    // TODO(wy): Introduce past sequence length to avoid using kv_sequence_length.
    std::vector<int64_t> attention_bias_dims =
        {1, num_heads, sequence_length, past_key_data.size() ? sequence_length + kv_sequence_length : sequence_length};
    std::vector<int64_t> past_key_dims = {batch_size, num_heads, buffer_share ? max_sequence_length : kv_sequence_length, hidden_size / num_heads};
    std::vector<int64_t> past_value_dims = past_key_dims;
    std::vector<int64_t> past_seq_len_dims = {1};
    std::vector<int64_t> cache_indir_dims = {batch_size, num_beams, max_sequence_length};

    std::vector<int64_t> output_dims = {batch_size, sequence_length, v_hidden_size};
    std::vector<int64_t> present_key_dims =
        {batch_size, num_heads, buffer_share ? max_sequence_length : (is_static_kv ? kv_sequence_length : sequence_length + kv_sequence_length), hidden_size / num_heads};
    std::vector<int64_t> present_value_dims = present_key_dims;
    std::vector<int64_t> output_qk_dims = {batch_size, num_heads, sequence_length, is_static_kv ? kv_sequence_length : past_sequence_length + kv_sequence_length};

    std::vector<float> query = (qkv_data.size() > 0 ? qkv_data : query_data);
    std::vector<float> key;
    std::vector<float> value;
    if (qkv_data.size() == 0) {
      if (kv_data.size() > 0) {
        ORT_ENFORCE(hidden_size == v_hidden_size);
        key = kv_data;
        key_dims = {batch_size, kv_sequence_length, num_heads, 2, hidden_size / num_heads};
      } else {
        key = key_data;
        value = value_data;
      }
    } else {
      ORT_ENFORCE(sequence_length == kv_sequence_length && hidden_size == v_hidden_size);
      query_dims = {batch_size, sequence_length, num_heads, 3, hidden_size / num_heads};
    }

    std::vector<int64_t> mask_dims_1 = {batch_size};
    std::vector<int64_t> mask_dims_2 = {batch_size, kv_sequence_length};
    std::vector<int64_t> mask_dims_3 = {3 * batch_size + 2};
    std::vector<int64_t>& key_padding_mask_dims = (mask_type == AttentionMaskType::MASK_1D_KEY_SEQ_LEN)
                                                      ? mask_dims_1
                                                      : (mask_type == AttentionMaskType::MASK_2D_KEY_PADDING ? mask_dims_2 : mask_dims_3);

    if (use_float16) {
      tester.AddInput<MLFloat16>("query", query_dims, ToFloat16(query));

      if (key.size()) {
        tester.AddInput<MLFloat16>("key", key_dims, ToFloat16(key));
      } else if (past_key_data.size() && is_static_kv == true) {
        tester.AddInput<MLFloat16>("key", past_key_dims, ToFloat16(past_key_data));
      } else {
        tester.AddOptionalInputEdge<MLFloat16>();
      }

      if (value.size()) {
        tester.AddInput<MLFloat16>("value", value_dims, ToFloat16(value));
      } else if (past_value_data.size() && is_static_kv == true) {
        tester.AddInput<MLFloat16>("value", past_value_dims, ToFloat16(past_value_data));
      } else {
        tester.AddOptionalInputEdge<MLFloat16>();
      }

      if (bias_data.size()) {
        tester.AddInput<MLFloat16>("bias", bias_dims, ToFloat16(bias_data));
      } else {
        tester.AddOptionalInputEdge<MLFloat16>();
      }

      if (key_padding_mask_data.size()) {
        tester.AddInput<int32_t>("key_padding_mask", key_padding_mask_dims, key_padding_mask_data);
      } else {
        tester.AddOptionalInputEdge<int32_t>();
      }

      if (attention_bias_data.size()) {
        tester.AddInput<MLFloat16>("attention_bias", attention_bias_dims, ToFloat16(attention_bias_data));
      } else {
        tester.AddOptionalInputEdge<MLFloat16>();
      }

      if (past_key_data.size() && is_static_kv == false) {
        tester.AddInput<MLFloat16>("past_key", past_key_dims, ToFloat16(past_key_data));
      } else {
        tester.AddOptionalInputEdge<MLFloat16>();
      }

      if (past_value_data.size() && is_static_kv == false) {
        tester.AddInput<MLFloat16>("past_value", past_value_dims, ToFloat16(past_value_data));
      } else {
        tester.AddOptionalInputEdge<MLFloat16>();
      }

      if (past_seq_len_data.size()) {
        tester.AddInput<int32_t>("past_sequence_length", past_seq_len_dims, past_seq_len_data);
      } else {
        tester.AddOptionalInputEdge<int32_t>();
      }

      if (cache_indir_data.size()) {
        tester.AddInput<int32_t>("cache_indirection", cache_indir_dims, cache_indir_data);
      } else {
        tester.AddOptionalInputEdge<int32_t>();
      }

      constexpr float rel_error = 0.0f;
      constexpr float abs_error = 0.05f;
      tester.AddOutput<MLFloat16>("output", output_dims, ToFloat16(output_data), /*sort*/ false, rel_error, abs_error);

      if (present_key_data.size()) {
        tester.AddOutput<MLFloat16>("present_key", present_key_dims, ToFloat16(present_key_data), /*sort*/ false, rel_error, abs_error);
      } else {
        tester.AddOptionalOutputEdge<MLFloat16>();
      }

      if (present_value_data.size()) {
        tester.AddOutput<MLFloat16>("present_value", present_value_dims, ToFloat16(present_value_data), /*sort*/ false, rel_error, abs_error);
      } else {
        tester.AddOptionalOutputEdge<MLFloat16>();
      }

      if (output_qk_data.size()) {
        tester.AddOutput<MLFloat16>("output_qk", output_qk_dims, ToFloat16(output_qk_data), /*sort*/ false, rel_error, abs_error);
      } else {
        tester.AddOptionalOutputEdge<MLFloat16>();
      }
    } else {
      tester.AddInput<float>("query", query_dims, query);

      if (key.size()) {
        tester.AddInput<float>("key", key_dims, key);
      } else if (past_key_data.size() && is_static_kv == true) {
        tester.AddInput<float>("key", past_key_dims, past_key_data);
      } else {
        tester.AddOptionalInputEdge<float>();
      }

      if (value.size()) {
        tester.AddInput<float>("value", value_dims, value);
      } else if (past_value_data.size() && is_static_kv == true) {
        tester.AddInput<float>("value", past_value_dims, past_value_data);
      } else {
        tester.AddOptionalInputEdge<float>();
      }

      if (bias_data.size()) {
        tester.AddInput<float>("bias", bias_dims, bias_data);
      } else {
        tester.AddOptionalInputEdge<float>();
      }

      if (key_padding_mask_data.size()) {
        tester.AddInput<int32_t>("key_padding_mask", key_padding_mask_dims, key_padding_mask_data);
      } else {
        tester.AddOptionalInputEdge<int32_t>();
      }

      if (attention_bias_data.size()) {
        tester.AddInput<float>("attention_bias", attention_bias_dims, attention_bias_data);
      } else {
        tester.AddOptionalInputEdge<float>();
      }

      if (past_key_data.size() && is_static_kv == false) {
        tester.AddInput<float>("past_key", past_key_dims, past_key_data);
      } else {
        tester.AddOptionalInputEdge<float>();
      }

      if (past_value_data.size() && is_static_kv == false) {
        tester.AddInput<float>("past_value", past_value_dims, past_value_data);
      } else {
        tester.AddOptionalInputEdge<float>();
      }

      if (past_seq_len_data.size()) {
        tester.AddInput<int32_t>("past_sequence_length", past_seq_len_dims, past_seq_len_data);
      } else {
        tester.AddOptionalInputEdge<int32_t>();
      }

      if (cache_indir_data.size()) {
        tester.AddInput<int32_t>("cache_indirection", cache_indir_dims, cache_indir_data);
      } else {
        tester.AddOptionalInputEdge<int32_t>();
      }

      constexpr float rel_error = 0.0f;
      constexpr float abs_error = 0.02f;
      tester.AddOutput<float>("output", output_dims, output_data, /*sort*/ false, rel_error, abs_error);

      if (present_key_data.size()) {
        tester.AddOutput<float>("present_key", present_key_dims, present_key_data, /*sort*/ false, rel_error, abs_error);
      } else {
        tester.AddOptionalOutputEdge<float>();
      }

      if (present_value_data.size()) {
        tester.AddOutput<float>("present_value", present_value_dims, present_value_data, /*sort*/ false, rel_error, abs_error);
      } else {
        tester.AddOptionalOutputEdge<float>();
      }

      if (output_qk_data.size()) {
        tester.AddOutput<float>("output_qk", output_qk_dims, output_qk_data, /*sort*/ false, rel_error, abs_error);
      } else {
        tester.AddOptionalOutputEdge<float>();
      }
    }

    if (enable_cuda) {
      std::vector<std::unique_ptr<IExecutionProvider>> execution_providers;
      execution_providers.push_back(DefaultCudaExecutionProvider());
      tester.Run(OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &execution_providers);
    }

    if (enable_cpu) {
      std::vector<std::unique_ptr<IExecutionProvider>> execution_providers;
      execution_providers.push_back(DefaultCpuExecutionProvider());
      tester.Run(OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &execution_providers);
    }

    if (enable_dml) {
      std::vector<std::unique_ptr<IExecutionProvider>> execution_providers;
      execution_providers.push_back(DefaultDmlExecutionProvider());
      tester.Run(OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &execution_providers);
    }

    if (enable_webgpu) {
      std::vector<std::unique_ptr<IExecutionProvider>> execution_providers;
      execution_providers.push_back(DefaultWebGpuExecutionProvider());
      tester.Run(OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &execution_providers);
    }
  }
}

static void RunMultiHeadAttentionKernel(
    const std::vector<float>& query_data,               // query:                 [batch_size, sequence_length, hidden_size]
    const std::vector<float>& key_data,                 // key:                   [batch_size, kv_sequence_length, hidden_size]
    const std::vector<float>& value_data,               // value:                 [batch_size, kv_sequence_length, v_hidden_size]
    const std::vector<float>& kv_data,                  // packed_kv:             [batch_size, kv_sequence_length, num_heads, 2, head_size]
    const std::vector<float>& qkv_data,                 // packed_qkv:            [batch_size, sequence_length, num_heads, 3, head_size]
    const std::vector<float>& bias_data,                // bias:                  [hidden_size + hidden_size + v_hidden_size]
    const std::vector<float>& attention_bias_data,      // attention_bias:        [1, num_heads, sequence_length, total_sequence_length]
    const std::vector<float>& past_key_data,            // past_key:              [batch_size, num_heads, kv_sequence_length, head_size]
    const std::vector<float>& past_value_data,          // past_value:            [batch_size, num_heads, kv_sequence_length, head_size]
    const std::vector<int32_t>& past_seq_len_data,      // past_sequence_length:  [1]
    const std::vector<int32_t>& cache_indir_data,       // cache_indirection:     [batch_size, num_beams, max_sequence_length]
    const std::vector<float>& present_key_data,         // present_key:           [batch_size, num_heads, total_sequence_length, head_size]
    const std::vector<float>& present_value_data,       // present_value:         [batch_size, num_heads, total_sequence_length, head_size]
    const std::vector<int32_t>& key_padding_mask_data,  // key_padding_mask:      see below
    AttentionMaskType mask_type,                        //                        1 for [batch_size], 2 for [batch_size, kv_sequence_length]
    const std::vector<float>& output_data,              // output:                [batch_size, sequence_length, v_hidden_size]
    const std::vector<float>& output_qk_data,           // output_qk:             [batch_size, num_heads, sequence_length, total_sequence_length]
    AttentionKernelType kernel_type,
    int num_heads,
    int batch_size,
    int sequence_length,
    int kv_sequence_length,
    int hidden_size,
    int v_hidden_size,
    int num_beams,
    int max_sequence_length,
    bool is_static_kv = true,
    bool buffer_share = false,
    bool use_float16 = true,
    bool is_unidirectional = false,
    bool disable_cpu = false,  // some cases not supported in cpu right now.
    bool disable_cuda = false,
    bool disable_webgpu = false,
    bool disable_dml = false) {
  if (kernel_type == AttentionKernelType::AttentionKernel_Default) {
    ScopedEnvironmentVariables scoped_env_vars{
        EnvVarMap{
            {onnxruntime::contrib::attention::kDisableFlashAttention, "0"},
            {onnxruntime::contrib::attention::kDisableTrtFlashAttention, "0"},
            {onnxruntime::contrib::attention::kDisableFusedSelfAttention, "0"},
            {onnxruntime::contrib::attention::kDisableFusedCrossAttention, "0"},
            {onnxruntime::contrib::attention::kDisableMemoryEfficientAttention, "0"}}};
    RunMultiHeadAttentionTest(
        query_data, key_data, value_data, kv_data, qkv_data, bias_data, attention_bias_data,
        past_key_data, past_value_data, past_seq_len_data, cache_indir_data,
        present_key_data, present_value_data, key_padding_mask_data, mask_type,
        output_data, output_qk_data, num_heads, batch_size, sequence_length, kv_sequence_length,
        hidden_size, v_hidden_size, num_beams, max_sequence_length, is_static_kv, buffer_share, use_float16,
        is_unidirectional, disable_cpu, disable_cuda, disable_webgpu, disable_dml);
    return;
  }

  if (kernel_type == AttentionKernelType::AttentionKernel_Unfused) {
    ScopedEnvironmentVariables scoped_env_vars{
        EnvVarMap{
            {onnxruntime::contrib::attention::kDisableFlashAttention, "1"},
            {onnxruntime::contrib::attention::kDisableTrtFlashAttention, "1"},
            {onnxruntime::contrib::attention::kDisableFusedSelfAttention, "1"},
            {onnxruntime::contrib::attention::kDisableFusedCrossAttention, "1"},
            {onnxruntime::contrib::attention::kDisableMemoryEfficientAttention, "1"}}};
    RunMultiHeadAttentionTest(
        query_data, key_data, value_data, kv_data, qkv_data, bias_data, attention_bias_data,
        past_key_data, past_value_data, past_seq_len_data, cache_indir_data,
        present_key_data, present_value_data, key_padding_mask_data, mask_type,
        output_data, output_qk_data, num_heads, batch_size, sequence_length, kv_sequence_length,
        hidden_size, v_hidden_size, num_beams, max_sequence_length, is_static_kv, buffer_share, use_float16,
        is_unidirectional, disable_cpu, disable_cuda, disable_webgpu, disable_dml);
    return;
  }

  if (kernel_type == AttentionKernelType::AttentionKernel_TrtFusedCrossAttention) {
    ScopedEnvironmentVariables scoped_env_vars{
        EnvVarMap{
            {onnxruntime::contrib::attention::kDisableFlashAttention, "1"},
            {onnxruntime::contrib::attention::kDisableTrtFlashAttention, "1"},
            {onnxruntime::contrib::attention::kDisableFusedSelfAttention, "1"},
            {onnxruntime::contrib::attention::kDisableFusedCrossAttention, "0"},
            {onnxruntime::contrib::attention::kDisableMemoryEfficientAttention, "1"}}};
    RunMultiHeadAttentionTest(
        query_data, key_data, value_data, kv_data, qkv_data, bias_data, attention_bias_data,
        past_key_data, past_value_data, past_seq_len_data, cache_indir_data,
        present_key_data, present_value_data, key_padding_mask_data, mask_type,
        output_data, output_qk_data, num_heads, batch_size, sequence_length, kv_sequence_length,
        hidden_size, v_hidden_size, num_beams, max_sequence_length, is_static_kv, buffer_share, use_float16,
        is_unidirectional, disable_cpu, disable_cuda, disable_webgpu, disable_dml);
    return;
  }

#if USE_MEMORY_EFFICIENT_ATTENTION
  if (kernel_type == AttentionKernelType::AttentionKernel_CutlassMemoryEfficientAttention) {
    ScopedEnvironmentVariables scoped_env_vars{
        EnvVarMap{
            {onnxruntime::contrib::attention::kDisableFlashAttention, "1"},
            {onnxruntime::contrib::attention::kDisableTrtFlashAttention, "1"},
            {onnxruntime::contrib::attention::kDisableFusedSelfAttention, "1"},
            {onnxruntime::contrib::attention::kDisableFusedCrossAttention, "1"},
            {onnxruntime::contrib::attention::kDisableMemoryEfficientAttention, "0"}}};
    RunMultiHeadAttentionTest(
        query_data, key_data, value_data, kv_data, qkv_data, bias_data, attention_bias_data,
        past_key_data, past_value_data, past_seq_len_data, cache_indir_data,
        present_key_data, present_value_data, key_padding_mask_data, mask_type,
        output_data, output_qk_data, num_heads, batch_size, sequence_length, kv_sequence_length,
        hidden_size, v_hidden_size, num_beams, max_sequence_length, is_static_kv, buffer_share, use_float16,
        is_unidirectional, disable_cpu, disable_cuda, disable_webgpu, disable_dml);
    return;
  }
#endif

  if (kernel_type == AttentionKernelType::AttentionKernel_TrtFusedAttention) {
    ScopedEnvironmentVariables scoped_env_vars{
        EnvVarMap{
            {onnxruntime::contrib::attention::kDisableFlashAttention, "1"},
            {onnxruntime::contrib::attention::kEnableCudnnFlashAttention, "0"},
            {onnxruntime::contrib::attention::kDisableTrtFlashAttention, "0"},
            {onnxruntime::contrib::attention::kDisableFusedSelfAttention, "0"},
            {onnxruntime::contrib::attention::kDisableFusedCrossAttention, "1"},
            {onnxruntime::contrib::attention::kDisableMemoryEfficientAttention, "1"}}};
    RunMultiHeadAttentionTest(
        query_data, key_data, value_data, kv_data, qkv_data, bias_data, attention_bias_data,
        past_key_data, past_value_data, past_seq_len_data, cache_indir_data,
        present_key_data, present_value_data, key_padding_mask_data, mask_type,
        output_data, output_qk_data, num_heads, batch_size, sequence_length, kv_sequence_length,
        hidden_size, v_hidden_size, num_beams, max_sequence_length, is_static_kv, buffer_share, use_float16,
        is_unidirectional, disable_cpu, disable_cuda, disable_webgpu, disable_dml);
  }

  if (kernel_type == AttentionKernelType::AttentionKernel_CudnnFlashAttention) {
    ScopedEnvironmentVariables scoped_env_vars{
        EnvVarMap{
            {onnxruntime::contrib::attention::kDisableFlashAttention, "1"},
            {onnxruntime::contrib::attention::kEnableCudnnFlashAttention, "1"},
            {onnxruntime::contrib::attention::kDisableTrtFlashAttention, "1"},
            {onnxruntime::contrib::attention::kDisableFusedSelfAttention, "1"},
            {onnxruntime::contrib::attention::kDisableFusedCrossAttention, "1"},
            {onnxruntime::contrib::attention::kDisableMemoryEfficientAttention, "1"}}};
    RunMultiHeadAttentionTest(
        query_data, key_data, value_data, kv_data, qkv_data, bias_data, attention_bias_data,
        past_key_data, past_value_data, past_seq_len_data, cache_indir_data,
        present_key_data, present_value_data, key_padding_mask_data, mask_type,
        output_data, output_qk_data, num_heads, batch_size, sequence_length, kv_sequence_length,
        hidden_size, v_hidden_size, num_beams, max_sequence_length, is_static_kv, buffer_share, use_float16,
        is_unidirectional, disable_cpu, disable_cuda, disable_webgpu, disable_dml);
  }
}

enum RunMultiHeadAttentionTestToggles : uint32_t {
  DISABLE_NONE = 0,
  DISABLE_CPU = 1 << 0,
  DISABLE_CUDA = 1 << 1,
  DISABLE_WEBGPU = 1 << 2,
  DISABLE_DML = 1 << 4,
};
inline RunMultiHeadAttentionTestToggles operator|(RunMultiHeadAttentionTestToggles a, RunMultiHeadAttentionTestToggles b) {
  return static_cast<RunMultiHeadAttentionTestToggles>(static_cast<uint32_t>(a) | static_cast<uint32_t>(b));
}
inline RunMultiHeadAttentionTestToggles operator&(RunMultiHeadAttentionTestToggles a, RunMultiHeadAttentionTestToggles b) {
  return static_cast<RunMultiHeadAttentionTestToggles>(static_cast<uint32_t>(a) & static_cast<uint32_t>(b));
}

static void RunMultiHeadAttentionTests(AttentionTestData& data,
                                       RunMultiHeadAttentionTestToggles toggles = DISABLE_NONE) {
  bool disable_cpu = toggles & DISABLE_CPU;
  bool disable_cuda = toggles & DISABLE_CUDA;
  bool disable_webgpu = toggles & DISABLE_WEBGPU;
  bool disable_dml = toggles & DISABLE_DML;

  if (data.fp32_output_data.size() > 0) {
    constexpr bool use_float16 = false;

    AttentionKernelType kernel_type = AttentionKernelType::AttentionKernel_Unfused;
    if (!SkipAttentionKernel(data, kernel_type)) {
      RunMultiHeadAttentionKernel(
          data.query_data, data.key_data, data.value_data, data.kv_data, data.qkv_data, data.bias_data,
          data.attention_bias_data, data.past_key_data, data.past_value_data, data.past_seq_len_data, data.cache_indir_data,
          data.present_key_data, data.present_value_data, data.key_padding_mask_data, data.mask_type, data.fp32_output_data,
          data.fp32_output_qk_data, kernel_type, data.num_heads, data.batch_size, data.sequence_length, data.kv_sequence_length, data.hidden_size,
          data.v_hidden_size, data.num_beams, data.max_sequence_length, data.is_static_kv, data.buffer_share, use_float16,
          false, disable_cpu, disable_cuda, disable_webgpu, disable_dml);
    }

#if USE_MEMORY_EFFICIENT_ATTENTION
    if (data.sequence_length >= contrib::attention::kDefaultMinSeqLenForEfficientAttentionFp32 ||
        data.kv_sequence_length >= contrib::attention::kDefaultMinSeqLenForEfficientAttentionFp32) {
      kernel_type = AttentionKernelType::AttentionKernel_CutlassMemoryEfficientAttention;
      if (!SkipAttentionKernel(data, kernel_type)) {
        RunMultiHeadAttentionKernel(
            data.query_data, data.key_data, data.value_data, data.kv_data, data.qkv_data, data.bias_data,
            data.attention_bias_data, data.past_key_data, data.past_value_data, data.past_seq_len_data, data.cache_indir_data,
            data.present_key_data, data.present_value_data, data.key_padding_mask_data, data.mask_type, data.fp32_output_data,
            data.fp32_output_qk_data, kernel_type, data.num_heads, data.batch_size, data.sequence_length, data.kv_sequence_length, data.hidden_size,
            data.v_hidden_size, data.num_beams, data.max_sequence_length, data.is_static_kv, data.buffer_share, use_float16,
            false, disable_cpu, disable_cuda, disable_webgpu, disable_dml);
      }
    }
#endif

    kernel_type = AttentionKernelType::AttentionKernel_Default;
    RunMultiHeadAttentionKernel(
        data.query_data, data.key_data, data.value_data, data.kv_data, data.qkv_data, data.bias_data,
        data.attention_bias_data, data.past_key_data, data.past_value_data, data.past_seq_len_data, data.cache_indir_data,
        data.present_key_data, data.present_value_data, data.key_padding_mask_data, data.mask_type, data.fp32_output_data,
        data.fp32_output_qk_data, kernel_type, data.num_heads, data.batch_size, data.sequence_length, data.kv_sequence_length, data.hidden_size,
        data.v_hidden_size, data.num_beams, data.max_sequence_length, data.is_static_kv, data.buffer_share, use_float16,
        false, disable_cpu, disable_cuda, disable_webgpu, disable_dml);
  }

  if (data.fp16_output_data.size() > 0) {
    constexpr bool use_float16 = true;
    AttentionKernelType kernel_type = AttentionKernelType::AttentionKernel_TrtFusedCrossAttention;
    if (!SkipAttentionKernel(data, kernel_type)) {
      RunMultiHeadAttentionKernel(
          data.query_data, data.key_data, data.value_data, data.kv_data, data.qkv_data, data.bias_data,
          data.attention_bias_data, data.past_key_data, data.past_value_data, data.past_seq_len_data, data.cache_indir_data,
          data.present_key_data, data.present_value_data, data.key_padding_mask_data, data.mask_type, data.fp16_output_data,
          data.fp16_output_qk_data, kernel_type, data.num_heads, data.batch_size, data.sequence_length, data.kv_sequence_length, data.hidden_size,
          data.v_hidden_size, data.num_beams, data.max_sequence_length, data.is_static_kv, data.buffer_share, use_float16,
          false, disable_cpu, disable_cuda, disable_webgpu, disable_dml);
    }

    kernel_type = AttentionKernelType::AttentionKernel_TrtFusedAttention;
    if (!SkipAttentionKernel(data, kernel_type)) {
      RunMultiHeadAttentionKernel(
          data.query_data, data.key_data, data.value_data, data.kv_data, data.qkv_data, data.bias_data,
          data.attention_bias_data, data.past_key_data, data.past_value_data, data.past_seq_len_data, data.cache_indir_data,
          data.present_key_data, data.present_value_data, data.key_padding_mask_data, data.mask_type, data.fp16_output_data,
          data.fp16_output_qk_data, kernel_type, data.num_heads, data.batch_size, data.sequence_length, data.kv_sequence_length, data.hidden_size,
          data.v_hidden_size, data.num_beams, data.max_sequence_length, data.is_static_kv, data.buffer_share, use_float16,
          false, disable_cpu, disable_cuda, disable_webgpu, disable_dml);
    }

#if USE_MEMORY_EFFICIENT_ATTENTION
    kernel_type = AttentionKernelType::AttentionKernel_CutlassMemoryEfficientAttention;
    if (!SkipAttentionKernel(data, kernel_type)) {
      RunMultiHeadAttentionKernel(
          data.query_data, data.key_data, data.value_data, data.kv_data, data.qkv_data, data.bias_data,
          data.attention_bias_data, data.past_key_data, data.past_value_data, data.past_seq_len_data, data.cache_indir_data,
          data.present_key_data, data.present_value_data, data.key_padding_mask_data, data.mask_type, data.fp16_output_data,
          data.fp16_output_qk_data, kernel_type, data.num_heads, data.batch_size, data.sequence_length, data.kv_sequence_length, data.hidden_size,
          data.v_hidden_size, data.num_beams, data.max_sequence_length, data.is_static_kv, data.buffer_share, use_float16,
          false, disable_cpu, disable_cuda, disable_webgpu, disable_dml);
    }
#endif

    kernel_type = AttentionKernelType::AttentionKernel_CudnnFlashAttention;
    if (!SkipAttentionKernel(data, kernel_type)) {
      RunMultiHeadAttentionKernel(
          data.query_data, data.key_data, data.value_data, data.kv_data, data.qkv_data, data.bias_data,
          data.attention_bias_data, data.past_key_data, data.past_value_data, data.past_seq_len_data, data.cache_indir_data,
          data.present_key_data, data.present_value_data, data.key_padding_mask_data, data.mask_type, data.fp16_output_data,
          data.fp16_output_qk_data, kernel_type, data.num_heads, data.batch_size, data.sequence_length, data.kv_sequence_length, data.hidden_size,
          data.v_hidden_size, data.num_beams, data.max_sequence_length, data.is_static_kv, data.buffer_share, use_float16,
          false, disable_cpu, disable_cuda, disable_webgpu, disable_dml);
    }

    kernel_type = AttentionKernelType::AttentionKernel_Default;
    RunMultiHeadAttentionKernel(
        data.query_data, data.key_data, data.value_data, data.kv_data, data.qkv_data, data.bias_data,
        data.attention_bias_data, data.past_key_data, data.past_value_data, data.past_seq_len_data, data.cache_indir_data,
        data.present_key_data, data.present_value_data, data.key_padding_mask_data, data.mask_type, data.fp16_output_data,
        data.fp16_output_qk_data, kernel_type, data.num_heads, data.batch_size, data.sequence_length, data.kv_sequence_length, data.hidden_size,
        data.v_hidden_size, data.num_beams, data.max_sequence_length, data.is_static_kv, data.buffer_share, use_float16,
        false, disable_cpu, disable_cuda, disable_webgpu, disable_dml);
  }
}

TEST(MultiHeadAttentionTest, CacheIndirectionBeamIndexOutOfRange) {
  OpTester tester("MultiHeadAttention", 1, onnxruntime::kMSDomain);
  tester.AddAttribute<int64_t>("num_heads", 1);

  tester.AddInput<float>("query", {2, 1, 4}, std::vector<float>(8, 0.1f));
  tester.AddInput<float>("key", {2, 1, 4}, std::vector<float>(8, 0.2f));
  tester.AddInput<float>("value", {2, 1, 4}, std::vector<float>(8, 0.3f));
  tester.AddOptionalInputEdge<float>();
  tester.AddOptionalInputEdge<int32_t>();
  tester.AddOptionalInputEdge<float>();
  tester.AddInput<float>("past_key", {2, 1, 4, 4}, std::vector<float>(32, 0.4f));
  tester.AddInput<float>("past_value", {2, 1, 4, 4}, std::vector<float>(32, 0.5f));
  tester.AddInput<int32_t>("past_sequence_length", {1}, {2});
  tester.AddInput<int32_t>("cache_indirection", {1, 2, 4}, {0, 2, 0, 0, 0, 0, 0, 0});

  tester.AddOutput<float>("output", {2, 1, 4}, std::vector<float>(8, 0.0f));
  tester.AddOutput<float>("present_key", {2, 1, 4, 4}, std::vector<float>(32, 0.0f));
  tester.AddOutput<float>("present_value", {2, 1, 4, 4}, std::vector<float>(32, 0.0f));
  tester.AddOptionalOutputEdge<float>();

  std::vector<std::unique_ptr<IExecutionProvider>> execution_providers;
  execution_providers.push_back(DefaultCpuExecutionProvider());
  tester.Run(OpTester::ExpectResult::kExpectFailure, "cache_indirection beam index out of range",
             {}, nullptr, &execution_providers);
}

#if USE_MEMORY_EFFICIENT_ATTENTION
static void RunCudaMask1DKeySeqLenStartSanitizationTest(const std::vector<int32_t>& mask_data,
                                                        int64_t batch_size = 1) {
  if (!HasCudaEnvironment(0)) {
    GTEST_SKIP() << "CUDA execution provider not available";
  }

  constexpr int64_t sequence_length = 256;
  constexpr int64_t hidden_size = 32;

  ScopedEnvironmentVariables scoped_env_vars{
      EnvVarMap{
          {onnxruntime::contrib::attention::kDisableFlashAttention, "1"},
          {onnxruntime::contrib::attention::kEnableCudnnFlashAttention, "0"},
          {onnxruntime::contrib::attention::kDisableTrtFlashAttention, "1"},
          {onnxruntime::contrib::attention::kDisableFusedSelfAttention, "1"},
          {onnxruntime::contrib::attention::kDisableFusedCrossAttention, "1"},
          {onnxruntime::contrib::attention::kDisableMemoryEfficientAttention, "0"}}};

  OpTester tester("MultiHeadAttention", 1, onnxruntime::kMSDomain);
  tester.AddAttribute<int64_t>("num_heads", 1);

  tester.AddInput<float>("query", {batch_size, sequence_length, hidden_size},
                         std::vector<float>(static_cast<size_t>(batch_size * sequence_length * hidden_size), 0.1f));
  tester.AddInput<float>("key", {batch_size, sequence_length, hidden_size},
                         std::vector<float>(static_cast<size_t>(batch_size * sequence_length * hidden_size), 0.2f));
  std::vector<float> value_data(static_cast<size_t>(batch_size * sequence_length * hidden_size));
  for (int64_t batch = 0; batch < batch_size; ++batch) {
    const float value = 0.3f + static_cast<float>(batch) * 0.4f;
    const size_t batch_elements = static_cast<size_t>(sequence_length * hidden_size);
    std::fill_n(value_data.begin() + batch * batch_elements, batch_elements, value);
  }
  tester.AddInput<float>("value", {batch_size, sequence_length, hidden_size},
                         value_data);
  tester.AddOptionalInputEdge<float>();
  tester.AddInput<int32_t>("key_padding_mask", {3 * batch_size + 2}, mask_data);
  tester.AddOptionalInputEdge<float>();
  tester.AddOptionalInputEdge<float>();
  tester.AddOptionalInputEdge<float>();
  tester.AddOptionalInputEdge<int32_t>();
  tester.AddOptionalInputEdge<int32_t>();

  // Every row within a batch is identical, while batches differ. Correctly bounded
  // attention therefore reproduces the input value rows and exposes cross-batch reads.
  tester.AddOutput<float>("output", {batch_size, sequence_length, hidden_size},
                          value_data);
  tester.AddOptionalOutputEdge<float>();
  tester.AddOptionalOutputEdge<float>();
  tester.AddOptionalOutputEdge<float>();

  std::vector<std::unique_ptr<IExecutionProvider>> execution_providers;
  execution_providers.push_back(DefaultCudaExecutionProvider());
  tester.Run(OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &execution_providers);
}

TEST(MultiHeadAttentionTest, CudaMask1DKeySeqLenStartSanitizesOversizedOffsets) {
  RunCudaMask1DKeySeqLenStartSanitizationTest({256, 0, 0x40000000, 0, 0x40000000});
}

TEST(MultiHeadAttentionTest, CudaMask1DKeySeqLenStartSanitizesRequiredBoundaries) {
  RunCudaMask1DKeySeqLenStartSanitizationTest({256, 1, 255, 1, 255});
}

TEST(MultiHeadAttentionTest, CudaMask1DKeySeqLenStartBoundsKeyLengthPerBatch) {
  RunCudaMask1DKeySeqLenStartSanitizationTest(
      {512, 256, 0, 256, 512, 0, 256, 512}, 2);
}

TEST(MultiHeadAttentionTest, CudaMask1DKeySeqLenStartSanitizesNegativeAndDescendingOffsets) {
  RunCudaMask1DKeySeqLenStartSanitizationTest(
      {256, 256, 256, -1, 512, 256, 128, 512}, 2);
}

#endif

static void RunPresentValueUsesValueHeadSizeTest(std::unique_ptr<IExecutionProvider> execution_provider) {
  constexpr int64_t batch_size = 1;
  constexpr int64_t sequence_length = 2;
  constexpr int64_t num_heads = 2;
  constexpr int64_t qk_head_size = 1;
  constexpr int64_t v_head_size = 3;

  OpTester tester("MultiHeadAttention", 1, onnxruntime::kMSDomain);
  tester.AddAttribute<int64_t>("num_heads", num_heads);

  // A zero query gives uniform attention, so each output row is the per-head mean of the value rows.
  tester.AddInput<float>("query", {batch_size, sequence_length, num_heads * qk_head_size},
                         std::vector<float>(sequence_length * num_heads * qk_head_size, 0.0f));
  tester.AddInput<float>("key", {batch_size, sequence_length, num_heads * qk_head_size},
                         {1.0f, 10.0f, 2.0f, 20.0f});
  tester.AddInput<float>("value", {batch_size, sequence_length, num_heads * v_head_size},
                         {1.0f, 2.0f, 3.0f, 10.0f, 20.0f, 30.0f,
                          3.0f, 4.0f, 5.0f, 30.0f, 40.0f, 50.0f});

  tester.AddOutput<float>("output", {batch_size, sequence_length, num_heads * v_head_size},
                          {2.0f, 3.0f, 4.0f, 20.0f, 30.0f, 40.0f,
                           2.0f, 3.0f, 4.0f, 20.0f, 30.0f, 40.0f});
  tester.AddOutput<float>("present_key", {batch_size, num_heads, sequence_length, qk_head_size},
                          {1.0f, 2.0f, 10.0f, 20.0f});
  tester.AddOutput<float>("present_value", {batch_size, num_heads, sequence_length, v_head_size},
                          {1.0f, 2.0f, 3.0f, 3.0f, 4.0f, 5.0f,
                           10.0f, 20.0f, 30.0f, 30.0f, 40.0f, 50.0f});

  std::vector<std::unique_ptr<IExecutionProvider>> execution_providers;
  execution_providers.push_back(std::move(execution_provider));
  tester.Run(OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &execution_providers);
}

TEST(MultiHeadAttentionTest, PresentValueUsesValueHeadSizeWithoutPast) {
  RunPresentValueUsesValueHeadSizeTest(DefaultCpuExecutionProvider());
  if (auto cuda_ep = DefaultCudaExecutionProvider()) {
    RunPresentValueUsesValueHeadSizeTest(std::move(cuda_ep));
  }
}

TEST(MultiHeadAttentionTest, CudaPastRejectsDistinctValueHeadSize) {
  auto cuda_ep = DefaultCudaExecutionProvider();
  if (cuda_ep == nullptr) {
    GTEST_SKIP() << "CUDA execution provider is not available.";
  }

  OpTester tester("MultiHeadAttention", 1, onnxruntime::kMSDomain);
  tester.AddAttribute<int64_t>("num_heads", 1);

  tester.AddInput<float>("query", {1, 1, 4}, std::vector<float>(4, 0.0f));
  tester.AddInput<float>("key", {1, 1, 4}, std::vector<float>(4, 1.0f));
  tester.AddInput<float>("value", {1, 1, 2}, std::vector<float>(2, 1.0f));
  tester.AddOptionalInputEdge<float>();
  tester.AddOptionalInputEdge<int32_t>();
  tester.AddOptionalInputEdge<float>();
  tester.AddInput<float>("past_key", {1, 1, 4, 4}, std::vector<float>(16, 1.0f));
  tester.AddInput<float>("past_value", {1, 1, 4, 4}, std::vector<float>(16, 1.0f));

  tester.AddOutput<float>("output", {1, 1, 2}, std::vector<float>(2, 0.0f));
  tester.AddOutput<float>("present_key", {1, 1, 5, 4}, std::vector<float>(20, 0.0f));
  tester.AddOutput<float>("present_value", {1, 1, 5, 4}, std::vector<float>(20, 0.0f));

  std::vector<std::unique_ptr<IExecutionProvider>> execution_providers;
  execution_providers.push_back(std::move(cuda_ep));
  tester.Run(OpTester::ExpectResult::kExpectFailure, "Input 'value' head size (2) should be same as head_size (4)",
             {}, nullptr, &execution_providers);
}

TEST(MultiHeadAttentionTest, CacheIndirectionBatchBeamNotDivisibleByNumBeams) {
  // num_beams = 2 does not evenly divide batch_beam_size = 3.
  // cache_indirection dim 0 is a valid-looking 1 (= 3 / 2 with truncating division),
  // but the shape is inconsistent with batch_beam_size and must be rejected up front.
  OpTester tester("MultiHeadAttention", 1, onnxruntime::kMSDomain);
  tester.AddAttribute<int64_t>("num_heads", 1);

  tester.AddInput<float>("query", {3, 1, 4}, std::vector<float>(12, 0.1f));
  tester.AddInput<float>("key", {3, 1, 4}, std::vector<float>(12, 0.2f));
  tester.AddInput<float>("value", {3, 1, 4}, std::vector<float>(12, 0.3f));
  tester.AddOptionalInputEdge<float>();
  tester.AddOptionalInputEdge<int32_t>();
  tester.AddOptionalInputEdge<float>();
  tester.AddInput<float>("past_key", {3, 1, 4, 4}, std::vector<float>(48, 0.4f));
  tester.AddInput<float>("past_value", {3, 1, 4, 4}, std::vector<float>(48, 0.5f));
  tester.AddInput<int32_t>("past_sequence_length", {1}, {2});
  tester.AddInput<int32_t>("cache_indirection", {1, 2, 4}, std::vector<int32_t>(8, 0));

  tester.AddOutput<float>("output", {3, 1, 4}, std::vector<float>(12, 0.0f));
  tester.AddOutput<float>("present_key", {3, 1, 4, 4}, std::vector<float>(48, 0.0f));
  tester.AddOutput<float>("present_value", {3, 1, 4, 4}, std::vector<float>(48, 0.0f));
  tester.AddOptionalOutputEdge<float>();

  std::vector<std::unique_ptr<IExecutionProvider>> execution_providers;
  execution_providers.push_back(DefaultCpuExecutionProvider());
  tester.Run(OpTester::ExpectResult::kExpectFailure, "must equal batch_beam_size",
             {}, nullptr, &execution_providers);
}

TEST(MultiHeadAttentionTest, CpuSharedCacheInitializerOnlyUsesPastSequenceLength) {
  struct TestCase {
    int32_t past_sequence_length;
    int64_t max_sequence_length;
    std::vector<float> past_key;
    std::vector<float> past_value;
    std::vector<float> present_key;
    std::vector<float> present_value;
    std::vector<float> output;
  };

  const std::vector<TestCase> test_cases{
      {0, 2, {-1.0f, -1.0f}, {-1.0f, -1.0f}, {2.0f, 3.0f}, {20.0f, 30.0f}, {25.0f, 25.0f}},
      {1, 3, {10.0f, -1.0f, -1.0f}, {100.0f, -1.0f, -1.0f}, {10.0f, 2.0f, 3.0f}, {100.0f, 20.0f, 30.0f}, {50.0f, 50.0f}},
  };

  for (const auto& test_case : test_cases) {
    SCOPED_TRACE(test_case.past_sequence_length);
    OpTester tester("MultiHeadAttention", 1, onnxruntime::kMSDomain);
    tester.AddAttribute<int64_t>("num_heads", 1);

    tester.AddInput<float>("query", {1, 2, 1}, {0.0f, 0.0f}, true);
    tester.AddInput<float>("key", {1, 2, 1}, {2.0f, 3.0f}, true);
    tester.AddInput<float>("value", {1, 2, 1}, {20.0f, 30.0f}, true);
    tester.AddOptionalInputEdge<float>();
    tester.AddOptionalInputEdge<int32_t>();
    tester.AddOptionalInputEdge<float>();
    tester.AddInput<float>("past_key", {1, 1, test_case.max_sequence_length, 1}, test_case.past_key, true);
    tester.AddInput<float>("past_value", {1, 1, test_case.max_sequence_length, 1}, test_case.past_value, true);
    tester.AddInput<int32_t>("past_sequence_length", {1}, {test_case.past_sequence_length}, true);

    tester.AddOutput<float>("output", {1, 2, 1}, test_case.output);
    tester.AddOutput<float>("present_key", {1, 1, test_case.max_sequence_length, 1}, test_case.present_key);
    tester.AddOutput<float>("present_value", {1, 1, test_case.max_sequence_length, 1}, test_case.present_value);

    std::vector<std::unique_ptr<IExecutionProvider>> execution_providers;
    execution_providers.push_back(DefaultCpuExecutionProvider());
    tester.Run(OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &execution_providers);
  }
}

TEST(MultiHeadAttentionTest, CpuSharedCacheCopiesEachHeadFromCorrectInputStride) {
  constexpr int batch_size = 1;
  constexpr int sequence_length = 2;
  constexpr int num_heads = 2;
  constexpr int head_size = 1;
  constexpr int hidden_size = num_heads * head_size;
  constexpr int past_sequence_length = 1;
  constexpr int max_sequence_length = 3;

  OpTester tester("MultiHeadAttention", 1, onnxruntime::kMSDomain);
  tester.AddAttribute<int64_t>("num_heads", num_heads);

  tester.AddInput<float>("query", {batch_size, sequence_length, hidden_size},
                         std::vector<float>(batch_size * sequence_length * hidden_size, 0.0f), true);
  tester.AddInput<float>("key", {batch_size, sequence_length, hidden_size},
                         {2.0f, 20.0f, 3.0f, 30.0f}, true);
  tester.AddInput<float>("value", {batch_size, sequence_length, hidden_size},
                         {20.0f, 200.0f, 30.0f, 300.0f}, true);
  tester.AddOptionalInputEdge<float>();
  tester.AddOptionalInputEdge<int32_t>();
  tester.AddOptionalInputEdge<float>();
  tester.AddInput<float>("past_key", {batch_size, num_heads, max_sequence_length, head_size},
                         {10.0f, -1.0f, -1.0f, 100.0f, -1.0f, -1.0f}, true);
  tester.AddInput<float>("past_value", {batch_size, num_heads, max_sequence_length, head_size},
                         {100.0f, -1.0f, -1.0f, 1000.0f, -1.0f, -1.0f}, true);
  tester.AddInput<int32_t>("past_sequence_length", {1}, {past_sequence_length}, true);

  tester.AddOutput<float>("output", {batch_size, sequence_length, hidden_size},
                          {50.0f, 500.0f, 50.0f, 500.0f});
  tester.AddOutput<float>("present_key", {batch_size, num_heads, max_sequence_length, head_size},
                          {10.0f, 2.0f, 3.0f, 100.0f, 20.0f, 30.0f});
  tester.AddOutput<float>("present_value", {batch_size, num_heads, max_sequence_length, head_size},
                          {100.0f, 20.0f, 30.0f, 1000.0f, 200.0f, 300.0f});

  std::vector<std::unique_ptr<IExecutionProvider>> execution_providers;
  execution_providers.push_back(DefaultCpuExecutionProvider());
  tester.Run(OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &execution_providers);
}

TEST(MultiHeadAttentionTest, SharedCacheRejectsDistinctValueHeadSize) {
  OpTester tester("MultiHeadAttention", 1, onnxruntime::kMSDomain);
  tester.AddAttribute<int64_t>("num_heads", 1);

  tester.AddInput<float>("query", {1, 2, 2}, std::vector<float>(4, 0.0f), true);
  tester.AddInput<float>("key", {1, 2, 2}, {2.0f, 3.0f, 4.0f, 5.0f}, true);
  tester.AddInput<float>("value", {1, 2, 1}, {20.0f, 30.0f}, true);
  tester.AddOptionalInputEdge<float>();
  tester.AddOptionalInputEdge<int32_t>();
  tester.AddOptionalInputEdge<float>();
  tester.AddInput<float>("past_key", {1, 1, 3, 2}, {10.0f, 11.0f, -1.0f, -1.0f, -1.0f, -1.0f}, true);
  tester.AddInput<float>("past_value", {1, 1, 3, 1}, {100.0f, -1.0f, -1.0f}, true);
  tester.AddInput<int32_t>("past_sequence_length", {1}, {1}, true);

  tester.AddOutput<float>("output", {1, 2, 1}, {0.0f, 0.0f});
  tester.AddOutput<float>("present_key", {1, 1, 3, 2}, std::vector<float>(6));
  tester.AddOutput<float>("present_value", {1, 1, 3, 1}, std::vector<float>(3));

  std::vector<std::unique_ptr<IExecutionProvider>> execution_providers;
  execution_providers.push_back(DefaultCpuExecutionProvider());
  tester.Run(OpTester::ExpectResult::kExpectFailure,
             "Input 'past_value' dimension 3 should be same as head_size",
             {}, nullptr, &execution_providers);
}

TEST(MultiHeadAttentionTest, PastStateRejectsValueHeadSizeMismatch) {
  struct TestCase {
    int64_t qk_hidden_size;
    int64_t v_hidden_size;
    bool share_buffer;
  };
  // past_value is shaped with the Q/K head size, which does not match the value head size used for present_value.
  const std::vector<TestCase> cases{{2, 1, true}, {2, 1, false}, {1, 2, false}};

  for (const auto& test_case : cases) {
    SCOPED_TRACE(::testing::Message() << "qk=" << test_case.qk_hidden_size << " v=" << test_case.v_hidden_size
                                      << " share_buffer=" << test_case.share_buffer);
    const int64_t qk = test_case.qk_hidden_size;
    const int64_t v = test_case.v_hidden_size;
    constexpr int64_t past_length = 3;

    OpTester tester("MultiHeadAttention", 1, onnxruntime::kMSDomain);
    tester.AddAttribute<int64_t>("num_heads", 1);

    tester.AddInput<float>("query", {1, 2, qk}, std::vector<float>(static_cast<size_t>(2 * qk), 0.0f), true);
    tester.AddInput<float>("key", {1, 2, qk}, std::vector<float>(static_cast<size_t>(2 * qk), 1.0f), true);
    tester.AddInput<float>("value", {1, 2, v}, std::vector<float>(static_cast<size_t>(2 * v), 1.0f), true);
    tester.AddOptionalInputEdge<float>();
    tester.AddOptionalInputEdge<int32_t>();
    tester.AddOptionalInputEdge<float>();
    tester.AddInput<float>("past_key", {1, 1, past_length, qk},
                           std::vector<float>(static_cast<size_t>(past_length * qk), 1.0f), true);
    tester.AddInput<float>("past_value", {1, 1, past_length, qk},
                           std::vector<float>(static_cast<size_t>(past_length * qk), 1.0f), true);
    const int64_t present_length = test_case.share_buffer ? past_length : past_length + 2;
    if (test_case.share_buffer) {
      tester.AddInput<int32_t>("past_sequence_length", {1}, {0}, true);
    }

    tester.AddOutput<float>("output", {1, 2, v}, std::vector<float>(static_cast<size_t>(2 * v), 0.0f));
    tester.AddOutput<float>("present_key", {1, 1, present_length, qk},
                            std::vector<float>(static_cast<size_t>(present_length * qk)));
    // Shape inference derives present_value from past_value, so declare it with the past head size. The kernel
    // rejects the node before outputs are compared.
    tester.AddOutput<float>("present_value", {1, 1, present_length, qk},
                            std::vector<float>(static_cast<size_t>(present_length * qk)));

    std::vector<std::unique_ptr<IExecutionProvider>> execution_providers;
    execution_providers.push_back(DefaultCpuExecutionProvider());
    tester.Run(OpTester::ExpectResult::kExpectFailure,
               "should be num_heads * head_size",
               {}, nullptr, &execution_providers);
  }
}

TEST(MultiHeadAttentionTest, SharedCacheRequiresPresentOutputs) {
  OpTester tester("MultiHeadAttention", 1, onnxruntime::kMSDomain);
  tester.AddAttribute<int64_t>("num_heads", 1);

  tester.AddInput<float>("query", {1, 2, 1}, {0.0f, 0.0f});
  tester.AddInput<float>("key", {1, 2, 1}, {2.0f, 3.0f});
  tester.AddInput<float>("value", {1, 2, 1}, {20.0f, 30.0f});
  tester.AddOptionalInputEdge<float>();
  tester.AddOptionalInputEdge<int32_t>();
  tester.AddOptionalInputEdge<float>();
  tester.AddInput<float>("past_key", {1, 1, 3, 1}, {10.0f, -1.0f, -1.0f});
  tester.AddInput<float>("past_value", {1, 1, 3, 1}, {100.0f, -1.0f, -1.0f});
  tester.AddInput<int32_t>("past_sequence_length", {1}, {1});

  tester.AddOutput<float>("output", {1, 2, 1}, {0.0f, 0.0f});
  tester.AddOptionalOutputEdge<float>();
  tester.AddOptionalOutputEdge<float>();

  std::vector<std::unique_ptr<IExecutionProvider>> execution_providers;
  execution_providers.push_back(DefaultCpuExecutionProvider());
  tester.Run(OpTester::ExpectResult::kExpectFailure,
             "Shared past/present buffer requires both present_key and present_value outputs.",
             {}, nullptr, &execution_providers);
}

TEST(MultiHeadAttentionTest, SharedCacheRejectsSequenceBeyondCapacity) {
  OpTester tester("MultiHeadAttention", 1, onnxruntime::kMSDomain);
  tester.AddAttribute<int64_t>("num_heads", 1);

  tester.AddInput<float>("query", {1, 2, 1}, {0.0f, 0.0f});
  tester.AddInput<float>("key", {1, 2, 1}, {2.0f, 3.0f});
  tester.AddInput<float>("value", {1, 2, 1}, {20.0f, 30.0f});
  tester.AddOptionalInputEdge<float>();
  tester.AddOptionalInputEdge<int32_t>();
  tester.AddOptionalInputEdge<float>();
  tester.AddInput<float>("past_key", {1, 1, 3, 1}, {10.0f, 11.0f, -1.0f});
  tester.AddInput<float>("past_value", {1, 1, 3, 1}, {100.0f, 110.0f, -1.0f});
  tester.AddInput<int32_t>("past_sequence_length", {1}, {2});

  tester.AddOutput<float>("output", {1, 2, 1}, {0.0f, 0.0f});
  tester.AddOutput<float>("present_key", {1, 1, 3, 1}, std::vector<float>(3));
  tester.AddOutput<float>("present_value", {1, 1, 3, 1}, std::vector<float>(3));

  std::vector<std::unique_ptr<IExecutionProvider>> execution_providers;
  execution_providers.push_back(DefaultCpuExecutionProvider());
  tester.Run(OpTester::ExpectResult::kExpectFailure, "must not exceed max_sequence_length",
             {}, nullptr, &execution_providers);
}

TEST(MultiHeadAttentionTest, OutputQKWithPaddingMaskAndAttentionBias) {
  OpTester tester("MultiHeadAttention", 1, onnxruntime::kMSDomain);
  tester.AddAttribute<int64_t>("num_heads", 1);
  tester.AddAttribute<float>("mask_filter_value", -10000.0f);

  tester.AddInput<float>("query", {1, 2, 1}, {1.0f, 2.0f});
  tester.AddInput<float>("key", {1, 2, 1}, {3.0f, 4.0f});
  tester.AddInput<float>("value", {1, 2, 1}, {1.0f, 2.0f});
  tester.AddOptionalInputEdge<float>();
  tester.AddInput<int32_t>("key_padding_mask", {1, 2}, {1, 0});
  tester.AddInput<float>("attention_bias", {1, 1, 2, 2}, {0.5f, 0.25f, -0.5f, 0.75f});

  tester.AddOutput<float>("output", {1, 2, 1}, {1.0f, 1.0f});
  tester.AddOptionalOutputEdge<float>();
  tester.AddOptionalOutputEdge<float>();
  tester.AddOutput<float>("output_qk", {1, 1, 2, 2}, {3.5f, -9995.75f, 5.5f, -9991.25f});

  std::vector<std::unique_ptr<IExecutionProvider>> execution_providers;
  execution_providers.push_back(DefaultCpuExecutionProvider());
  tester.Run(OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &execution_providers);
}

static void RunCpuAttentionBiasWithQkvTranspose(int batch_size, int num_heads, int head_size, int v_head_size,
                                                int kv_sequence_length) {
  constexpr float scale = 0.3f;
  RandomValueGenerator generator{0};

  for (int sequence_length : {1, 2, 3}) {
    for (int bias_batch_size : {1, batch_size}) {
      for (int bias_num_heads : {1, num_heads}) {
        SCOPED_TRACE(MakeString(sequence_length, ",", bias_batch_size, ",", bias_num_heads));
        const std::vector<int64_t> query_dims{batch_size, sequence_length, num_heads * head_size};
        const std::vector<int64_t> key_dims{batch_size, kv_sequence_length, num_heads * head_size};
        const std::vector<int64_t> value_dims{batch_size, kv_sequence_length, num_heads * v_head_size};
        const std::vector<int64_t> bias_dims{bias_batch_size, bias_num_heads, sequence_length, kv_sequence_length};
        const auto query = generator.Uniform<float>(query_dims, -0.5f, 0.5f);
        const auto key = generator.Uniform<float>(key_dims, -0.5f, 0.5f);
        const auto value = generator.Uniform<float>(value_dims, -0.5f, 0.5f);
        const auto attention_bias = generator.Uniform<float>(bias_dims, -0.5f, 0.5f);
        std::vector<float> expected_output(batch_size * sequence_length * num_heads * v_head_size);

        for (int b = 0; b < batch_size; ++b) {
          for (int h = 0; h < num_heads; ++h) {
            for (int s = 0; s < sequence_length; ++s) {
              std::vector<double> weights(kv_sequence_length);
              double sum = 0.0;
              for (int t = 0; t < kv_sequence_length; ++t) {
                double score = 0.0;
                for (int d = 0; d < head_size; ++d) {
                  score += static_cast<double>(query[((b * sequence_length + s) * num_heads + h) * head_size + d]) *
                           key[((b * kv_sequence_length + t) * num_heads + h) * head_size + d];
                }
                const int bias_b = bias_batch_size == 1 ? 0 : b;
                const int bias_h = bias_num_heads == 1 ? 0 : h;
                const int bias_offset = ((bias_b * bias_num_heads + bias_h) * sequence_length + s) *
                                            kv_sequence_length +
                                        t;
                weights[t] = std::exp(score * scale + attention_bias[bias_offset]);
                sum += weights[t];
              }
              for (int d = 0; d < v_head_size; ++d) {
                double result = 0.0;
                for (int t = 0; t < kv_sequence_length; ++t) {
                  result += weights[t] / sum * value[((b * kv_sequence_length + t) * num_heads + h) * v_head_size + d];
                }
                expected_output[((b * sequence_length + s) * num_heads + h) * v_head_size + d] =
                    static_cast<float>(result);
              }
            }
          }
        }

        OpTester tester("MultiHeadAttention", 1, onnxruntime::kMSDomain);
        tester.AddAttribute<int64_t>("num_heads", num_heads);
        tester.AddAttribute<float>("scale", scale);
        tester.AddInput<float>("query", query_dims, query);
        tester.AddInput<float>("key", key_dims, key);
        tester.AddInput<float>("value", value_dims, value);
        tester.AddOptionalInputEdge<float>();
        tester.AddOptionalInputEdge<int32_t>();
        tester.AddInput<float>("attention_bias", bias_dims, attention_bias);
        tester.AddOutput<float>("output", {batch_size, sequence_length, num_heads * v_head_size}, expected_output);
        tester.SetOutputTolerance(1e-5f, 1e-5f);

        std::vector<std::unique_ptr<IExecutionProvider>> execution_providers;
        execution_providers.push_back(DefaultCpuExecutionProvider());
        SessionOptions session_options;
        session_options.intra_op_param.thread_pool_size = 4;
        tester.Run(session_options, OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &execution_providers);
      }
    }
  }
}

TEST(MultiHeadAttentionTest, CpuAttentionBiasWithThreadedQkvTranspose) {
  RunCpuAttentionBiasWithQkvTranspose(2, 3, 32, 5, 129);
}

TEST(MultiHeadAttentionTest, CpuAttentionBiasWithTinyMlasQkvTranspose) {
  RunCpuAttentionBiasWithQkvTranspose(32, 8, 1, 1, 2);
}

TEST(MultiHeadAttentionTest, CpuAttentionBiasWithLargeMlasQkvTranspose) {
  RunCpuAttentionBiasWithQkvTranspose(2, 8, 1, 1, 4096);
}

TEST(MultiHeadAttentionTest, CpuAttentionBiasWithMlasQkvTransposeThreshold) {
  for (int kv_sequence_length : {511, 512}) {
    RunCpuAttentionBiasWithQkvTranspose(2, 8, 1, 1, kv_sequence_length);
  }
}

TEST(MultiHeadAttentionTest, EmptyBatch) {
  OpTester tester("MultiHeadAttention", 1, onnxruntime::kMSDomain);
  tester.AddAttribute<int64_t>("num_heads", 1);

  tester.AddInput<float>("query", {0, 2, 1}, {});
  tester.AddInput<float>("key", {0, 2, 1}, {});
  tester.AddInput<float>("value", {0, 2, 1}, {});
  tester.AddOutput<float>("output", {0, 2, 1}, {});

  std::vector<std::unique_ptr<IExecutionProvider>> execution_providers;
  execution_providers.push_back(DefaultCpuExecutionProvider());
  tester.Run(OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &execution_providers);
}

TEST(MultiHeadAttentionTest, EmptyQuerySequence) {
  OpTester tester("MultiHeadAttention", 1, onnxruntime::kMSDomain);
  tester.AddAttribute<int64_t>("num_heads", 1);

  tester.AddInput<float>("query", {1, 0, 1}, {});
  tester.AddInput<float>("key", {1, 2, 1}, {3.0f, 4.0f});
  tester.AddInput<float>("value", {1, 2, 1}, {1.0f, 2.0f});
  tester.AddOutput<float>("output", {1, 0, 1}, {});

  std::vector<std::unique_ptr<IExecutionProvider>> execution_providers;
  execution_providers.push_back(DefaultCpuExecutionProvider());
  tester.Run(OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &execution_providers);
}

TEST(MultiHeadAttentionTest, EmptyKeyValueSequence) {
  OpTester tester("MultiHeadAttention", 1, onnxruntime::kMSDomain);
  tester.AddAttribute<int64_t>("num_heads", 1);

  tester.AddInput<float>("query", {1, 2, 1}, {1.0f, 2.0f});
  tester.AddInput<float>("key", {1, 0, 1}, {});
  tester.AddInput<float>("value", {1, 0, 1}, {});
  tester.AddOutput<float>("output", {1, 2, 1}, {0.0f, 0.0f});

  std::vector<std::unique_ptr<IExecutionProvider>> execution_providers;
  execution_providers.push_back(DefaultCpuExecutionProvider());
  tester.Run(OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &execution_providers);
}

TEST(MultiHeadAttentionTest, CacheIndirectionBeamWidthOneInvalidIndex) {
  OpTester tester("MultiHeadAttention", 1, onnxruntime::kMSDomain);
  tester.AddAttribute<int64_t>("num_heads", 1);

  tester.AddInput<float>("query", {2, 1, 4}, std::vector<float>(8, 0.1f));
  tester.AddInput<float>("key", {2, 1, 4}, std::vector<float>(8, 0.2f));
  tester.AddInput<float>("value", {2, 1, 4}, std::vector<float>(8, 0.3f));
  tester.AddOptionalInputEdge<float>();
  tester.AddOptionalInputEdge<int32_t>();
  tester.AddOptionalInputEdge<float>();
  tester.AddInput<float>("past_key", {2, 1, 4, 4}, std::vector<float>(32, 0.4f));
  tester.AddInput<float>("past_value", {2, 1, 4, 4}, std::vector<float>(32, 0.5f));
  tester.AddInput<int32_t>("past_sequence_length", {1}, {2});
  tester.AddInput<int32_t>("cache_indirection", {2, 1, 4}, {0, 1, 0, 0, 0, 0, 0, 0});

  tester.AddOutput<float>("output", {2, 1, 4}, std::vector<float>(8, 0.0f));
  tester.AddOutput<float>("present_key", {2, 1, 4, 4}, std::vector<float>(32, 0.0f));
  tester.AddOutput<float>("present_value", {2, 1, 4, 4}, std::vector<float>(32, 0.0f));
  tester.AddOptionalOutputEdge<float>();

  std::vector<std::unique_ptr<IExecutionProvider>> execution_providers;
  execution_providers.push_back(DefaultCpuExecutionProvider());
  tester.Run(OpTester::ExpectResult::kExpectFailure, "cache_indirection beam index out of range",
             {}, nullptr, &execution_providers);
}

// Test fused cross attention kernel
// It requires head_size > 32 and head_size <= 64 for T4 GPU; hidden_size == v_hidden_size.
TEST(MultiHeadAttentionTest, CrossAttention_Batch2_HeadSize40) {
  AttentionTestData data;
  GetCrossAttentionData_HeadSize40(data);
  RunMultiHeadAttentionTests(data);

  GetCrossAttentionData_HeadSize40_NoBias(data);
  RunMultiHeadAttentionTests(data);
}

TEST(MultiHeadAttentionTest, CrossAttention_Batch2_HeadSize32_RightSidePadding_Mask1D) {
  AttentionTestData data;
  GetCrossAttentionData_Batch2_HeadSize32_RightSidePadding(data, true);
  RunMultiHeadAttentionTests(data, DISABLE_CPU | DISABLE_WEBGPU);

  GetCrossAttentionData_Batch2_HeadSize32_RightSidePadding_NoBias(data, true);
  RunMultiHeadAttentionTests(data, DISABLE_CPU | DISABLE_WEBGPU);
}

TEST(MultiHeadAttentionTest, CrossAttention_Batch2_HeadSize32_RightSidePadding_Mask2D) {
  AttentionTestData data;
  GetCrossAttentionData_Batch2_HeadSize32_RightSidePadding(data, false);
  RunMultiHeadAttentionTests(data, DISABLE_CPU | DISABLE_WEBGPU);

  GetCrossAttentionData_Batch2_HeadSize32_RightSidePadding_NoBias(data, false);
  RunMultiHeadAttentionTests(data, DISABLE_CPU | DISABLE_WEBGPU);
}

TEST(MultiHeadAttentionTest, CrossAttention_Batch1_HeadSize32_LeftSidePadding_Mask2D) {
  AttentionTestData data;
  GetCrossAttentionData_Batch1_HeadSize32_LeftSidePadding(data);
  RunMultiHeadAttentionTests(data, DISABLE_CPU | DISABLE_WEBGPU);

  GetCrossAttentionData_Batch1_HeadSize32_LeftSidePadding_NoBias(data);
  RunMultiHeadAttentionTests(data, DISABLE_CPU | DISABLE_WEBGPU);
}

TEST(MultiHeadAttentionTest, CrossAttention_Batch2_HeadSize32_NoBias_NoMask_PackedKV) {
  AttentionTestData data;
  GetCrossAttentionData_Batch2_HeadSize32_NoBias_NoMask_PackedKV(data);
  RunMultiHeadAttentionTests(data, DISABLE_WEBGPU);
}

TEST(MultiHeadAttentionTest, SelfAttention_Batch2_HeadSize32_NoBias_NoMask_PackedQKV) {
  AttentionTestData data;
  GetSelfAttentionData_Batch2_HeadSize32_NoBias_NoMask_PackedQKV(data);
  RunMultiHeadAttentionTests(data, DISABLE_WEBGPU);
}

// This tests qk_head_size != v_head_size
TEST(MultiHeadAttentionTest, CrossAttention_Batch2_HeadSize16_8) {
  AttentionTestData data;
  GetCrossAttentionData_HeadSize16_8(data);
  RunMultiHeadAttentionTests(data);

  GetCrossAttentionData_HeadSize16_8_NoBias(data);
  RunMultiHeadAttentionTests(data);
}

TEST(MultiHeadAttentionTest, CrossAttention_Batch1_HeadSize16) {
  AttentionTestData data;
  GetCrossAttentionData_HeadSize16(data);
  RunMultiHeadAttentionTests(data);

  GetCrossAttentionData_HeadSize16_NoBias(data);
  RunMultiHeadAttentionTests(data);
}

TEST(MultiHeadAttentionTest, CrossAttention_Batch1_HeadSize8) {
  AttentionTestData data;
  GetCrossAttentionData_HeadSize8_NoBias(data);
  RunMultiHeadAttentionTests(data, DISABLE_CUDA);
}

// TODO (pavignol): Fix this regression
// Bug #50220930
#ifndef USE_DML
TEST(MultiHeadAttentionTest, CrossAttentionWithPast) {
  AttentionTestData data;
  GetCrossAttentionDataWithPast(data);
  RunMultiHeadAttentionTests(data, DISABLE_WEBGPU);
}
#endif

TEST(MultiHeadAttentionTest, SelfAttention_WithPast_WithAttnBias_ForT5) {
  AttentionTestData data;
  GetSelfAttentionData_WithPast_WithAttnBias_ForT5(data);
  RunMultiHeadAttentionTests(data, DISABLE_CPU);
}

TEST(MultiHeadAttentionTest, AttentionCutlassRelPosBias) {
  AttentionTestData data;
  GetAttentionDataCutlassAttnBias(data);
  RunMultiHeadAttentionTests(data, DISABLE_WEBGPU);
}

TEST(MultiHeadAttentionTest, CrossAttention_DiffSequenceLengths) {
  // Whisper decoder cross attention without mask and different sequence lengths for Q and K/V
  AttentionTestData data;
  GetCrossAttentionData_DiffSequenceLengths(data);
  RunMultiHeadAttentionTests(data, DISABLE_WEBGPU);

  GetCrossAttentionData_DiffSequenceLengths_HeadSize8(data);
  RunMultiHeadAttentionTests(data, DISABLE_CUDA | DISABLE_WEBGPU);

  GetCrossAttentionData_DiffSequenceLengths_HeadSize8_NoBias(data);
  RunMultiHeadAttentionTests(data, DISABLE_CUDA | DISABLE_WEBGPU);
}

TEST(MultiHeadAttentionTest, SelfAttention_WithPastAndPresent_NoMask_NoRelPosBias) {
  // Whisper decoder self attention with past_kv and present_kv
  AttentionTestData data;
  GetSelfAttentionData_WithPastAndPresent_NoMask_NoAttnBias(data);
  RunMultiHeadAttentionTests(data);

  GetSelfAttentionData_WithPastAndPresent_HeadSize8_NoMask_NoAttnBias(data);
  RunMultiHeadAttentionTests(data, DISABLE_CUDA);

  GetSelfAttentionData_WithPastAndPresent_HeadSize8_NoMask_NoAttnBias_NoBias(data);
  RunMultiHeadAttentionTests(data, DISABLE_CUDA);
}

// This test is disabled since it is not used in Whisper anymore.
TEST(MultiHeadAttentionTest, DISABLED_CrossAttention_WithPastPassedInDirectly_NoMask) {
  // Whisper decoder cross attention with past_kv in place of current KV and no present_kv
  AttentionTestData data;
  GetCrossAttentionData_WithPastPassedInDirectly_NoMask(data);
  RunMultiHeadAttentionTests(data);
}

TEST(MultiHeadAttentionTest, SelfAttention_PastPresentBufferShare_UsingDMMHAInsideMHA) {
  // Whisper decoder self attention with past_kv, present_kv, buffer sharing enabled, mask, and bias
  // Used in decoder-with-past's self-attention layers
  // For CUDA, K caches are transposed and reshaped from 4D to 5D for DecoderMaskedMultiHeadAttention
  // See onnxruntime/core/graph/contrib_ops/bert_defs.cc for more details
  AttentionTestData data;
  GetSelfAttention_PastPresentBufferShare_UsingDMMHAInsideMHA(data);
  RunMultiHeadAttentionTests(data, DISABLE_CPU | DISABLE_WEBGPU | DISABLE_DML);
}

TEST(MultiHeadAttentionTest, SelfAttention_PastPresentBufferShare_ConcatKVInPlace) {
  AttentionTestData data;
  data.hidden_size = 4;
  data.v_hidden_size = 4;
  data.num_heads = 1;
  data.batch_size = 1;
  data.sequence_length = 1;
  data.kv_sequence_length = 1;
  data.mask_type = AttentionMaskType::MASK_NONE;
  data.query_data = {1.0f, 0.0f, 0.0f, 0.0f};
  data.key_data = {0.0f, 1.0f, 0.0f, 0.0f};
  data.value_data = {5.0f, 6.0f, 7.0f, 8.0f};
  data.past_key_data = {1.0f, 0.0f, 0.0f, 0.0f,
                        0.0f, 0.0f, 0.0f, 0.0f,
                        0.0f, 0.0f, 0.0f, 0.0f};
  data.past_value_data = {1.0f, 2.0f, 3.0f, 4.0f,
                          0.0f, 0.0f, 0.0f, 0.0f,
                          0.0f, 0.0f, 0.0f, 0.0f};
  data.past_seq_len_data = {1};
  data.max_sequence_length = 3;
  data.present_key_data = {1.0f, 0.0f, 0.0f, 0.0f,
                           0.0f, 1.0f, 0.0f, 0.0f,
                           0.0f, 0.0f, 0.0f, 0.0f};
  data.present_value_data = {1.0f, 2.0f, 3.0f, 4.0f,
                             5.0f, 6.0f, 7.0f, 8.0f,
                             0.0f, 0.0f, 0.0f, 0.0f};
  data.fp32_output_data = {2.5101626f, 3.5101626f, 4.5101624f, 5.5101624f};
  data.is_static_kv = false;
  data.buffer_share = true;
  RunMultiHeadAttentionTests(data, DISABLE_CPU | DISABLE_WEBGPU | DISABLE_DML);
}

TEST(MultiHeadAttentionTest, CrossAttention_DiffSequenceLengths_UsingDMMHAInsideMHA) {
  // Whisper decoder cross attention with past_kv used directly as K and V, no mask, and bias
  // Used in decoder-with-past's cross-attention layers
  AttentionTestData data;
  GetCrossAttention_DiffSequenceLengths_UsingDMMHAInsideMHA(data);
  RunMultiHeadAttentionTests(data, DISABLE_CPU | DISABLE_WEBGPU | DISABLE_DML);
}

#if defined(USE_WEBGPU)
namespace {
std::vector<float> ComputeReferenceAttentionBnshKv(int64_t batch, int64_t num_heads, int64_t q_seq, int64_t kv_seq,
                                                   int64_t head_size, const std::vector<float>& q_bsnh,
                                                   const std::vector<float>& k_bnsh, const std::vector<float>& v_bnsh,
                                                   const std::vector<float>* q_bias,
                                                   const std::vector<float>* attn_bias,
                                                   int64_t bias_dim0, int64_t bias_dim1) {
  const double scale = 1.0 / std::sqrt(static_cast<double>(head_size));
  const int64_t hidden = num_heads * head_size;
  std::vector<float> out(static_cast<size_t>(batch * q_seq * hidden), 0.0f);
  std::vector<double> scores(static_cast<size_t>(kv_seq));
  for (int64_t b = 0; b < batch; ++b) {
    for (int64_t h = 0; h < num_heads; ++h) {
      const int64_t bb = (bias_dim0 == 1) ? 0 : b;
      const int64_t bh = (bias_dim1 == 1) ? 0 : h;
      for (int64_t sq = 0; sq < q_seq; ++sq) {
        double max_score = -std::numeric_limits<double>::infinity();
        const int64_t q_base = (b * q_seq + sq) * hidden + h * head_size;
        for (int64_t sk = 0; sk < kv_seq; ++sk) {
          const int64_t k_base = ((b * num_heads + h) * kv_seq + sk) * head_size;
          double dot = 0.0;
          for (int64_t d = 0; d < head_size; ++d) {
            double qv = static_cast<double>(q_bsnh[static_cast<size_t>(q_base + d)]);
            if (q_bias != nullptr) {
              qv += static_cast<double>((*q_bias)[static_cast<size_t>(h * head_size + d)]);
            }
            dot += qv * static_cast<double>(k_bnsh[static_cast<size_t>(k_base + d)]);
          }
          double s = dot * scale;
          if (attn_bias != nullptr) {
            const int64_t ab_idx = ((bb * bias_dim1 + bh) * q_seq + sq) * kv_seq + sk;
            s += static_cast<double>((*attn_bias)[static_cast<size_t>(ab_idx)]);
          }
          scores[static_cast<size_t>(sk)] = s;
          max_score = std::max(max_score, s);
        }
        double denom = 0.0;
        for (int64_t sk = 0; sk < kv_seq; ++sk) {
          scores[static_cast<size_t>(sk)] = std::exp(scores[static_cast<size_t>(sk)] - max_score);
          denom += scores[static_cast<size_t>(sk)];
        }
        for (int64_t d = 0; d < head_size; ++d) {
          double acc = 0.0;
          for (int64_t sk = 0; sk < kv_seq; ++sk) {
            const int64_t v_base = ((b * num_heads + h) * kv_seq + sk) * head_size;
            acc += (scores[static_cast<size_t>(sk)] / denom) *
                   static_cast<double>(v_bnsh[static_cast<size_t>(v_base + d)]);
          }
          out[static_cast<size_t>(q_base + d)] = static_cast<float>(acc);
        }
      }
    }
  }
  return out;
}
}  // namespace

TEST(MultiHeadAttentionTest, WebGpuFlashAttention_LongContextFp16_TileAccumulation) {
  auto provider = DefaultWebGpuExecutionProvider();
  if (!provider) {
    GTEST_SKIP() << "WebGPU execution provider is not available.";
  }

  // Long-context FP16 regression with dense 4D BNSH K/V (also exercises zero-copy BNSH K/V aliasing):
  // Q=K=0, V=1 across 8192 keys must yield ~1.0 (tile-local accumulation from zero gives ~0.997,
  // whereas seeding acc with the running output rounds away per-key contributions to ~0.506).
  constexpr int64_t kBatch = 1;
  constexpr int64_t kNumHeads = 1;
  constexpr int64_t kQSeq = 64;
  constexpr int64_t kKvSeq = 8192;
  constexpr int64_t kHeadSize = 64;

  std::vector<MLFloat16> q(static_cast<size_t>(kBatch * kQSeq * kNumHeads * kHeadSize), MLFloat16(0.0f));
  std::vector<MLFloat16> k(static_cast<size_t>(kBatch * kNumHeads * kKvSeq * kHeadSize), MLFloat16(0.0f));
  std::vector<MLFloat16> v(static_cast<size_t>(kBatch * kNumHeads * kKvSeq * kHeadSize), MLFloat16(1.0f));
  std::vector<MLFloat16> expected(static_cast<size_t>(kBatch * kQSeq * kNumHeads * kHeadSize), MLFloat16(1.0f));

  OpTester tester("MultiHeadAttention", 1, onnxruntime::kMSDomain);
  tester.AddAttribute<int64_t>("num_heads", kNumHeads);
  tester.AddInput<MLFloat16>("query", {kBatch, kQSeq, kNumHeads * kHeadSize}, q);
  tester.AddInput<MLFloat16>("key", {kBatch, kNumHeads, kKvSeq, kHeadSize}, k);
  tester.AddInput<MLFloat16>("value", {kBatch, kNumHeads, kKvSeq, kHeadSize}, v);
  tester.AddOutput<MLFloat16>("output", {kBatch, kQSeq, kNumHeads * kHeadSize}, expected);
  tester.SetOutputAbsErr("output", 1e-2f);
  tester.ConfigEp(std::move(provider)).RunWithConfig();
}

TEST(MultiHeadAttentionTest, WebGpuFlashAttention_Fp32DeferredNorm_BiasAndTileBoundary) {
  // Exercises FP32 deferred-normalization path (defer_shm_norm on NVIDIA) with attention_bias across
  // the WG=64 (seq_len=64) vs WG=128 (seq_len=65, partial tail tile) boundary.
  constexpr int64_t kBatch = 2;
  constexpr int64_t kNumHeads = 4;
  constexpr int64_t kHeadSize = 64;
  constexpr int64_t kKvSeq = 73;

  for (const int64_t q_seq : {int64_t{64}, int64_t{65}}) {
    auto provider = DefaultWebGpuExecutionProvider();
    if (!provider) {
      GTEST_SKIP() << "WebGPU execution provider is not available.";
    }
    const int64_t hidden = kNumHeads * kHeadSize;
    std::vector<float> q(static_cast<size_t>(kBatch * q_seq * hidden));
    std::vector<float> k(static_cast<size_t>(kBatch * kNumHeads * kKvSeq * kHeadSize));
    std::vector<float> v(static_cast<size_t>(kBatch * kNumHeads * kKvSeq * kHeadSize));
    std::vector<float> attn_bias(static_cast<size_t>(1 * kNumHeads * q_seq * kKvSeq));

    for (size_t i = 0; i < q.size(); ++i) q[i] = std::sin(static_cast<float>(i) * 0.031f) * 0.7f;
    for (size_t i = 0; i < k.size(); ++i) k[i] = std::cos(static_cast<float>(i) * 0.023f) * 0.7f;
    for (size_t i = 0; i < v.size(); ++i) v[i] = std::sin(static_cast<float>(i) * 0.017f + 0.5f);
    for (size_t i = 0; i < attn_bias.size(); ++i) {
      attn_bias[i] = (i % 19 == 0) ? -1000.0f : std::cos(static_cast<float>(i) * 0.07f) * 1.5f;
    }

    const auto expected = ComputeReferenceAttentionBnshKv(kBatch, kNumHeads, q_seq, kKvSeq, kHeadSize,
                                                          q, k, v, nullptr, &attn_bias, 1, kNumHeads);

    OpTester tester("MultiHeadAttention", 1, onnxruntime::kMSDomain);
    tester.AddAttribute<int64_t>("num_heads", kNumHeads);
    tester.AddInput<float>("query", {kBatch, q_seq, hidden}, q);
    tester.AddInput<float>("key", {kBatch, kNumHeads, kKvSeq, kHeadSize}, k);
    tester.AddInput<float>("value", {kBatch, kNumHeads, kKvSeq, kHeadSize}, v);
    tester.AddOptionalInputEdge<float>();    // bias
    tester.AddOptionalInputEdge<int32_t>();  // key_padding_mask
    tester.AddInput<float>("attention_bias", {1, kNumHeads, q_seq, kKvSeq}, attn_bias);
    tester.AddOutput<float>("output", {kBatch, q_seq, hidden}, expected);
    tester.SetOutputAbsErr("output", 1e-4f);
    tester.SetOutputRelErr("output", 1e-4f);
    tester.ConfigEp(std::move(provider)).RunWithConfig();
  }
}

TEST(MultiHeadAttentionTest, WebGpuFlashAttention_AliasBnshKv_FormatsAndPresentOutputs) {
  // Exercises alias_bnsh_kv on both Q_K_V_BSNH_BNSH_BNSH (no QKV bias) and Q_K_V_BNSH (with Q bias
  // transposing Q to BNSH while K/V remain BNSH), both without present outputs (zero-copy alias)
  // and with present_key/present_value outputs (must copy K/V into present outputs).
  constexpr int64_t kBatch = 2;
  constexpr int64_t kNumHeads = 4;
  constexpr int64_t kQSeq = 65;
  constexpr int64_t kKvSeq = 80;
  constexpr int64_t kHeadSize = 64;
  constexpr int64_t kHidden = kNumHeads * kHeadSize;

  std::vector<float> q(static_cast<size_t>(kBatch * kQSeq * kHidden));
  std::vector<float> k(static_cast<size_t>(kBatch * kNumHeads * kKvSeq * kHeadSize));
  std::vector<float> v(static_cast<size_t>(kBatch * kNumHeads * kKvSeq * kHeadSize));
  std::vector<float> bias(static_cast<size_t>(3 * kHidden), 0.0f);
  for (size_t i = 0; i < q.size(); ++i) q[i] = std::sin(static_cast<float>(i) * 0.029f) * 0.6f;
  for (size_t i = 0; i < k.size(); ++i) k[i] = std::cos(static_cast<float>(i) * 0.019f) * 0.6f;
  for (size_t i = 0; i < v.size(); ++i) v[i] = std::sin(static_cast<float>(i) * 0.013f - 0.3f);
  for (int64_t i = 0; i < kHidden; ++i) bias[static_cast<size_t>(i)] = std::sin(static_cast<float>(i) * 0.11f) * 0.25f;

  for (const bool with_q_bias : {false, true}) {
    const auto expected = ComputeReferenceAttentionBnshKv(
        kBatch, kNumHeads, kQSeq, kKvSeq, kHeadSize, q, k, v, with_q_bias ? &bias : nullptr, nullptr, 1, 1);
    for (const bool with_present_outputs : {false, true}) {
      auto provider = DefaultWebGpuExecutionProvider();
      if (!provider) {
        GTEST_SKIP() << "WebGPU execution provider is not available.";
      }
      OpTester tester("MultiHeadAttention", 1, onnxruntime::kMSDomain);
      tester.AddAttribute<int64_t>("num_heads", kNumHeads);
      tester.AddInput<float>("query", {kBatch, kQSeq, kHidden}, q);
      tester.AddInput<float>("key", {kBatch, kNumHeads, kKvSeq, kHeadSize}, k);
      tester.AddInput<float>("value", {kBatch, kNumHeads, kKvSeq, kHeadSize}, v);
      if (with_q_bias) {
        tester.AddInput<float>("bias", {3 * kHidden}, bias);
      }
      tester.AddOutput<float>("output", {kBatch, kQSeq, kHidden}, expected);
      if (with_present_outputs) {
        tester.AddOutput<float>("present_key", {kBatch, kNumHeads, kKvSeq, kHeadSize}, k);
        tester.AddOutput<float>("present_value", {kBatch, kNumHeads, kKvSeq, kHeadSize}, v);
      }
      tester.SetOutputAbsErr("output", 1e-4f);
      tester.SetOutputRelErr("output", 1e-4f);
      tester.ConfigEp(std::move(provider)).RunWithConfig();
    }
  }
}
#endif

}  // namespace test
}  // namespace onnxruntime
