// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
//
// Operator-level correctness tests for PagedAttention. Each test compares the
// provider output and updated caches against a CPU scaled-dot-product-attention
// reference, and runs against each provider available in the build.

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <sstream>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <vector>

#include "gtest/gtest.h"

#include "contrib_ops/cpu/bert/attention_common.h"
#include "core/graph/model.h"
#include "core/graph/node_attr_utils.h"
#include "core/providers/cuda/cuda_provider_options.h"
#include "core/session/IOBinding.h"
#include "core/session/inference_session.h"
#include "core/session/onnxruntime_session_options_config_keys.h"
#include "default_providers.h"
#include "test/common/cuda_op_test_utils.h"
#include "test/common/tensor_op_test_utils.h"
#include "test/providers/provider_test_utils.h"
#include "test/unittest_util/framework_test_utils.h"
#include "test/util/include/scoped_env_vars.h"
#include "test/util/include/test_environment.h"

#if defined(USE_CUDA) && !defined(USE_CUDA_MINIMAL)
#include "contrib_ops/cuda/bert/paged_gqa_decode.h"
#endif

#if defined(USE_WEBGPU) && !defined(ORT_USE_EP_API_ADAPTERS)
#include "core/providers/webgpu/math/subgroup_matrix_config.h"
#include "core/providers/webgpu/webgpu_context.h"
#include "core/providers/webgpu/webgpu_provider_options.h"
#endif
#ifdef USE_WEBGPU
#include "test/providers/webgpu/flash_attention_test_utils.h"
#endif

namespace onnxruntime {
namespace test {

namespace {

// Index into a (num_blocks, block_size, kv_num_heads, head_size) tensor.
int CacheIndex(int block_id, int slot_in_block, int kv_head, int dim,
               int block_size, int kv_num_heads, int head_size) {
  return ((block_id * block_size + slot_in_block) * kv_num_heads + kv_head) * head_size + dim;
}

}  // namespace

namespace {

enum class EndToEndInputs { Default,
                            PageAndHeadValues,
                            LargeScores,
                            LowestFp16Scores };

struct EndToEndCase {
  int batch_size = 1;
  int token_count = 1;
  int num_heads = 1;
  int kv_num_heads = 1;
  int head_size = 8;
  int block_size = 256;
  int num_blocks = 2;
  int max_num_blocks_per_seq = 1;
  float scale = 0.0f;  // 0 means kernel default = 1/sqrt(head_size)
  bool is_causal = true;
  int local_window_size = -1;
  EndToEndInputs inputs = EndToEndInputs::Default;
  std::vector<int32_t> cumulative_seqlens_q;
  std::vector<int32_t> past_seqlens;
  std::vector<int32_t> block_table;
};

struct IoBindingCase {
  int batch_size = 1;
  int token_count = 0;  // 0 means one token per batch entry
  int num_heads = 1;
  int kv_num_heads = 1;
  int head_size = 8;
  int block_size = 256;
  int num_blocks = 2;
  int max_num_blocks_per_seq = 1;
  int past_seqlen = 4;
  int local_window_size = -1;
  float scale = 0.0f;  // 0 means kernel default = 1/sqrt(head_size)
  bool is_causal = true;
  bool split_sensitive_values = false;
  bool int8_cache = false;
  bool fp8_cache = false;
  bool bf16_query = false;
  bool per_channel_scales = false;
  bool enable_cuda_graph = false;
  bool irregular_layout = false;
  bool discriminating_attention = false;
  // Scores that rise with the position of the key: later tiles and splits keep raising the softmax maximum.
  bool rising_scores = false;
  bool poison_first_value_cache_page = false;
  bool identity_rotary = false;
  // The replays may leave rows behind the last sequence. Their output is not checked.
  bool trailing_rows = false;
  std::vector<int32_t> past_seqlens;
  std::vector<std::vector<int32_t>> replay_past_seqlens;
  std::vector<int32_t> cumulative_seqlens_q;
  std::vector<std::vector<int32_t>> replay_cumulative_seqlens_q;
  std::vector<int32_t> block_table;
  std::vector<int32_t> attention_metadata;
  // tree_parent_ids of each run; runs past the end reuse the last entry. Empty omits the input.
  std::vector<std::vector<int32_t>> replay_tree_parent_ids;
  std::string skip_input_sanitizer;
  std::string expected_error;
  bool allow_malformed_sequence_metadata = false;
  bool skip_reference_check = false;
  bool verify_malformed_cache_unchanged = false;
  bool verify_malformed_output_finite = false;
  bool verify_malformed_output_zero = false;
  std::vector<MLFloat16>* captured_output = nullptr;
  std::vector<BFloat16>* captured_bf16_output = nullptr;
  std::vector<MLFloat16>* captured_key_cache = nullptr;
  std::vector<MLFloat16>* captured_value_cache = nullptr;
};

// Masked positions get zero probability. Uses fp32 throughout to establish a
// reference the fp16 kernel is compared against with a loose tolerance.
void MaskedSoftmax(std::vector<float>& scores, int valid_key_end, int valid_key_start = 0) {
  const int len = static_cast<int>(scores.size());
  float max_val = -std::numeric_limits<float>::infinity();
  for (int i = valid_key_start; i < valid_key_end && i < len; ++i) {
    max_val = std::max(max_val, scores[i]);
  }
  float sum = 0.0f;
  for (int i = 0; i < len; ++i) {
    if (i < valid_key_start || i >= valid_key_end) {
      scores[i] = 0.0f;
    } else {
      scores[i] = std::exp(scores[i] - max_val);
      sum += scores[i];
    }
  }
  const float inv_sum = 1.0f / sum;
  for (int i = 0; i < len; ++i) {
    scores[i] *= inv_sum;
  }
}

void RunEndToEndCase(const EndToEndCase& c, std::unique_ptr<IExecutionProvider> execution_provider,
                     const RunOptions* run_options = nullptr) {
  ASSERT_EQ(c.cumulative_seqlens_q.size(), static_cast<size_t>(c.batch_size + 1));
  ASSERT_EQ(c.past_seqlens.size(), static_cast<size_t>(c.batch_size));
  ASSERT_EQ(c.block_table.size(), static_cast<size_t>(c.batch_size * c.max_num_blocks_per_seq));
  ASSERT_EQ(c.cumulative_seqlens_q.back(), c.token_count);
  ASSERT_EQ(c.num_heads % c.kv_num_heads, 0);

  const int hidden_size = c.num_heads * c.head_size;
  const int kv_hidden_size = c.kv_num_heads * c.head_size;
  const int cache_elems = c.num_blocks * c.block_size * c.kv_num_heads * c.head_size;
  const int gqa_factor = c.num_heads / c.kv_num_heads;

  // ----- Inputs: tight values so fp16 SDPA stays within tolerance.
  std::vector<float> query_f(c.token_count * hidden_size);
  std::vector<float> key_f(c.token_count * kv_hidden_size);
  std::vector<float> value_f(c.token_count * kv_hidden_size);
  for (size_t i = 0; i < query_f.size(); ++i) {
    // Small range so QK products stay ~O(head_size * 0.01) → well within fp16.
    query_f[i] = 0.02f * static_cast<float>((static_cast<int>(i) % 7) - 3);
  }
  for (size_t i = 0; i < key_f.size(); ++i) {
    key_f[i] = 0.03f * static_cast<float>((static_cast<int>(i) % 5) - 2);
    value_f[i] = 0.02f * static_cast<float>((static_cast<int>(i) % 11) - 5);
  }
  std::vector<float> key_cache_f(cache_elems);
  std::vector<float> value_cache_f(cache_elems);
  for (int i = 0; i < cache_elems; ++i) {
    key_cache_f[i] = 0.01f * static_cast<float>((i % 9) - 4);
    value_cache_f[i] = 0.02f * static_cast<float>((i % 13) - 6);
  }
  if (c.inputs == EndToEndInputs::PageAndHeadValues) {
    // Keep the output away from zero and make physical pages and KV heads distinguishable.
    for (int i = 0; i < cache_elems; ++i) {
      const int block = i / (c.block_size * kv_hidden_size);
      const int kv_head = i / c.head_size % c.kv_num_heads;
      value_cache_f[i] += 0.25f * static_cast<float>(block + 1) + 2.0f * static_cast<float>(kv_head);
    }
    for (size_t i = 0; i < value_f.size(); ++i) {
      const auto kv_head = i / c.head_size % c.kv_num_heads;
      value_f[i] += 1.75f + 2.0f * static_cast<float>(kv_head);
    }
  } else if (c.inputs == EndToEndInputs::LargeScores) {
    std::fill(query_f.begin(), query_f.end(), 128.0f);
    std::fill(key_f.begin(), key_f.end(), 128.0f);
    std::fill(value_f.begin(), value_f.end(), 1.0f);
  } else if (c.inputs == EndToEndInputs::LowestFp16Scores) {
    std::fill(query_f.begin(), query_f.end(), 0.0f);
    for (size_t i = 0; i < query_f.size(); i += c.head_size) {
      query_f[i] = -65504.0f;
    }
    for (size_t i = 0; i < key_f.size(); ++i) {
      key_f[i] = i % c.head_size == 0 ? 1.0f : 0.0f;
    }
    for (size_t i = 0; i < key_cache_f.size(); ++i) {
      key_cache_f[i] = i % c.head_size == 0 ? 1.0f : 0.0f;
    }
    std::fill(value_f.begin(), value_f.end(), 8.0f);
    std::fill(value_cache_f.begin(), value_cache_f.end(), 1.0f);
  }

  const float scale = c.scale != 0.0f ? c.scale : 1.0f / std::sqrt(static_cast<float>(c.head_size));

  // ----- CPU reference.
  // 1) Apply scatter to a copy of the initial cache. This gives us the K/V
  //    that the PagedAttention kernel will see for each batch.
  std::vector<float> expected_key_cache_f = key_cache_f;
  std::vector<float> expected_value_cache_f = value_cache_f;
  for (int t = 0; t < c.token_count; ++t) {
    int seq_idx = 0;
    for (int b = 0; b < c.batch_size; ++b) {
      if (t < c.cumulative_seqlens_q[b + 1]) {
        seq_idx = b;
        break;
      }
    }
    const int local_tok = t - c.cumulative_seqlens_q[seq_idx];
    const int abs_slot = c.past_seqlens[seq_idx] + local_tok;
    const int block_off = abs_slot / c.block_size;
    const int slot_in_bk = abs_slot % c.block_size;
    const int block_id = c.block_table[seq_idx * c.max_num_blocks_per_seq + block_off];
    for (int h = 0; h < c.kv_num_heads; ++h) {
      for (int d = 0; d < c.head_size; ++d) {
        const int src = t * kv_hidden_size + h * c.head_size + d;
        const int dst = CacheIndex(block_id, slot_in_bk, h, d, c.block_size, c.kv_num_heads, c.head_size);
        expected_key_cache_f[dst] = key_f[src];
        expected_value_cache_f[dst] = value_f[src];
      }
    }
  }

  // 2) For each token, run SDPA against the visible part of the (past + new) K/V window.
  std::vector<float> expected_output_f(c.token_count * hidden_size, 0.0f);
  for (int b = 0; b < c.batch_size; ++b) {
    const int cum_lo = c.cumulative_seqlens_q[b];
    const int cum_hi = c.cumulative_seqlens_q[b + 1];
    const int q_len = cum_hi - cum_lo;
    const int past = c.past_seqlens[b];
    const int total_kv_len = past + q_len;

    // Build K/V for this batch: shape (kv_num_heads, total_kv_len, head_size).
    // Each slot reads from the (post-scatter) paged cache.
    std::vector<float> k_window(c.kv_num_heads * total_kv_len * c.head_size);
    std::vector<float> v_window(c.kv_num_heads * total_kv_len * c.head_size);
    for (int s = 0; s < total_kv_len; ++s) {
      const int abs_slot = s;
      const int block_off = abs_slot / c.block_size;
      const int slot_in_bk = abs_slot % c.block_size;
      const int block_id = c.block_table[b * c.max_num_blocks_per_seq + block_off];
      for (int h = 0; h < c.kv_num_heads; ++h) {
        for (int d = 0; d < c.head_size; ++d) {
          const int src = CacheIndex(block_id, slot_in_bk, h, d, c.block_size, c.kv_num_heads, c.head_size);
          const int dst = (h * total_kv_len + s) * c.head_size + d;
          k_window[dst] = expected_key_cache_f[src];
          v_window[dst] = expected_value_cache_f[src];
        }
      }
    }

    // For each new query token, causal attention stops at that query position.
    // Non-causal block attention sees the full live request, including later
    // query tokens from the same submitted block.
    for (int local_tok = 0; local_tok < q_len; ++local_tok) {
      const int t = cum_lo + local_tok;
      const int q_pos = past + local_tok;  // Absolute position in the KV window.
      const int valid_key_end = c.is_causal ? q_pos + 1 : total_kv_len;
      const int valid_key_start = c.local_window_size > 0 ? std::max(0, q_pos + 1 - c.local_window_size) : 0;
      for (int n_q = 0; n_q < c.num_heads; ++n_q) {
        const int h_kv = n_q / gqa_factor;

        // scores[s] = scale * dot(q, k[s])
        std::vector<float> scores(total_kv_len, 0.0f);
        for (int s = 0; s < total_kv_len; ++s) {
          float dot = 0.0f;
          for (int d = 0; d < c.head_size; ++d) {
            const float q = query_f[t * hidden_size + n_q * c.head_size + d];
            const float k = k_window[(h_kv * total_kv_len + s) * c.head_size + d];
            dot += q * k;
          }
          scores[s] = dot * scale;
        }
        MaskedSoftmax(scores, valid_key_end, valid_key_start);

        // out[t, n_q * head_size + d] = sum_s scores[s] * v[s, d]
        for (int d = 0; d < c.head_size; ++d) {
          float acc = 0.0f;
          for (int s = valid_key_start; s < valid_key_end; ++s) {
            const float v = v_window[(h_kv * total_kv_len + s) * c.head_size + d];
            acc += scores[s] * v;
          }
          expected_output_f[t * hidden_size + n_q * c.head_size + d] = acc;
        }
      }
    }
  }

  OpTester test("PagedAttention", 1, kMSDomain);
  test.AddAttribute<int64_t>("num_heads", c.num_heads);
  test.AddAttribute<int64_t>("kv_num_heads", c.kv_num_heads);
  test.AddAttribute<float>("scale", c.scale);
  test.AddAttribute<int64_t>("is_causal", c.is_causal ? 1 : 0);
  test.AddAttribute<int64_t>("local_window_size", c.local_window_size);
  test.AddAttribute<int64_t>("do_rotary", 0);

  test.AddInput<MLFloat16>("query", {c.token_count, hidden_size}, FloatsToMLFloat16s(query_f));
  test.AddInput<MLFloat16>("key", {c.token_count, kv_hidden_size}, FloatsToMLFloat16s(key_f));
  test.AddInput<MLFloat16>("value", {c.token_count, kv_hidden_size}, FloatsToMLFloat16s(value_f));
  test.AddInput<MLFloat16>("key_cache",
                           {c.num_blocks, c.block_size, c.kv_num_heads, c.head_size},
                           FloatsToMLFloat16s(key_cache_f));
  test.AddInput<MLFloat16>("value_cache",
                           {c.num_blocks, c.block_size, c.kv_num_heads, c.head_size},
                           FloatsToMLFloat16s(value_cache_f));
  test.AddInput<int32_t>("cumulative_sequence_length", {c.batch_size + 1}, c.cumulative_seqlens_q);
  test.AddInput<int32_t>("past_seqlens", {c.batch_size}, c.past_seqlens);
  test.AddInput<int32_t>("block_table", {c.batch_size, c.max_num_blocks_per_seq}, c.block_table);
  test.AddOptionalInputEdge<MLFloat16>();  // cos_cache
  test.AddOptionalInputEdge<MLFloat16>();  // sin_cache

  test.AddOutput<MLFloat16>("output", {c.token_count, hidden_size}, FloatsToMLFloat16s(expected_output_f));
  test.AddOutput<MLFloat16>("key_cache_out",
                            {c.num_blocks, c.block_size, c.kv_num_heads, c.head_size},
                            FloatsToMLFloat16s(expected_key_cache_f));
  test.AddOutput<MLFloat16>("value_cache_out",
                            {c.num_blocks, c.block_size, c.kv_num_heads, c.head_size},
                            FloatsToMLFloat16s(expected_value_cache_f));

  // fp16 softmax + dot-product accumulation over a short KV window.
  // Reference is fp32; kernel is fp16. 2e-2 is a comfortable envelope for
  // these value ranges and short sequences.
  test.SetOutputAbsErr("output", 2e-2f);
  test.SetOutputAbsErr("key_cache_out", 1e-3f);
  test.SetOutputAbsErr("value_cache_out", 1e-3f);

  test.ConfigEp(std::move(execution_provider)).Config(run_options).RunWithConfig();
}

// Mirrors tree_verify::ValidateTreeParentIdsHost for one sequence. An eager run rejects such a sequence; CUDA graph
// replay instead writes NaN to its output rows and leaves its KV cache unchanged.
bool IsMalformedTreeRow(const std::vector<int32_t>& tree_parent_ids, int start, int seq_len) {
  if (seq_len <= 0) {
    return false;
  }
  const bool linear = tree_parent_ids[start] == -2;
  if (!linear && seq_len > 32) {
    return true;
  }
  for (int t = 0; t < seq_len; ++t) {
    const int32_t parent = tree_parent_ids[start + t];
    if (linear ? parent != -2 : (parent < -1 || parent >= t)) {
      return true;
    }
  }
  return false;
}

void RunIoBindingCase(std::unique_ptr<IExecutionProvider> execution_provider,
                      const char* provider_type,
                      bool alias_cache_outputs,
                      bool omit_cache_outputs = false,
                      const IoBindingCase& c = IoBindingCase{},
                      const RunOptions* test_run_options = nullptr) {
  const int batch_size = c.batch_size;
  const int token_count = c.token_count > 0 ? c.token_count : batch_size;
  const int num_heads = c.num_heads;
  const int kv_num_heads = c.kv_num_heads;
  const int head_size = c.head_size;
  const int block_size = c.block_size;
  const int num_blocks = c.num_blocks;
  const int max_num_blocks_per_seq = c.max_num_blocks_per_seq;
  const int past_seqlen = c.past_seqlen;
  const int hidden_size = num_heads * head_size;
  const int kv_hidden_size = kv_num_heads * head_size;
  const int cache_elems = num_blocks * block_size * kv_num_heads * head_size;
  constexpr float cache_scale = 0.01f;
  const bool quantized_cache = c.int8_cache || c.fp8_cache;
  const int scale_elements = kv_num_heads * head_size;
  std::vector<float> k_scale_data(c.per_channel_scales ? scale_elements : 1, cache_scale);
  std::vector<float> v_scale_data(c.per_channel_scales ? scale_elements : 1, cache_scale);
  if (c.per_channel_scales) {
    for (int i = 0; i < scale_elements; ++i) {
      k_scale_data[i] = cache_scale * (1 + i % 2);
      v_scale_data[i] = cache_scale * (2 - i % 2);
    }
  }

  ASSERT_FALSE(c.int8_cache && c.fp8_cache);
  ASSERT_FALSE(c.per_channel_scales && !quantized_cache);
#if defined(DISABLE_FLOAT8_TYPES)
  ASSERT_FALSE(c.fp8_cache);
#endif
  ASSERT_FALSE(c.replay_past_seqlens.empty() && c.enable_cuda_graph);
  ASSERT_TRUE(c.past_seqlens.empty() ||
              c.past_seqlens.size() == static_cast<size_t>(batch_size));
  ASSERT_TRUE(c.past_seqlens.empty() || c.replay_past_seqlens.empty());
  if (!c.allow_malformed_sequence_metadata) {
    for (int32_t initial_length : c.past_seqlens) {
      ASSERT_GE(initial_length, 0);
      ASSERT_GT(max_num_blocks_per_seq, initial_length / block_size);
    }
    for (const auto& replay_lengths : c.replay_past_seqlens) {
      ASSERT_EQ(replay_lengths.size(), static_cast<size_t>(batch_size));
      for (int32_t replay_length : replay_lengths) {
        ASSERT_GE(replay_length, 0);
        ASSERT_GT(max_num_blocks_per_seq, replay_length / block_size);
      }
    }
  }
  ASSERT_TRUE(!c.replay_past_seqlens.empty() || !c.past_seqlens.empty() ||
              max_num_blocks_per_seq > past_seqlen / block_size);
  if (!c.allow_malformed_sequence_metadata) {
    ASSERT_LE(batch_size * max_num_blocks_per_seq, num_blocks);
  }
  ASSERT_EQ(num_heads % kv_num_heads, 0);
  ASSERT_TRUE(c.block_table.empty() ||
              c.block_table.size() == static_cast<size_t>(batch_size * max_num_blocks_per_seq));
  ASSERT_TRUE(c.cumulative_seqlens_q.empty() ||
              c.cumulative_seqlens_q.size() == static_cast<size_t>(batch_size + 1));
  ASSERT_TRUE(c.replay_cumulative_seqlens_q.empty() ||
              c.replay_cumulative_seqlens_q.size() == c.replay_past_seqlens.size());
  if (!c.allow_malformed_sequence_metadata) {
    ASSERT_TRUE(c.cumulative_seqlens_q.empty() ||
                (c.cumulative_seqlens_q.front() == 0 && c.cumulative_seqlens_q.back() == token_count));
    for (const auto& replay_cum_q : c.replay_cumulative_seqlens_q) {
      ASSERT_EQ(replay_cum_q.size(), static_cast<size_t>(batch_size + 1));
      ASSERT_EQ(replay_cum_q.front(), 0);
      ASSERT_TRUE(c.trailing_rows ? replay_cum_q.back() <= token_count : replay_cum_q.back() == token_count);
    }
    for (int32_t block_id : c.block_table) {
      ASSERT_GE(block_id, -1);
      ASSERT_LT(block_id, num_blocks);
    }
  }

  std::unordered_map<std::string, int> domain_to_version = {{onnxruntime::kMSDomain, 1}};
  std::vector<ONNX_NAMESPACE::FunctionProto> model_specific_functions;
  auto model = std::make_unique<Model>("paged_attention_cuda_alias_test", true, ModelMetaData(), PathString(),
                                       IOnnxRuntimeOpSchemaRegistryList(), domain_to_version,
                                       model_specific_functions, DefaultLoggingManager().DefaultLogger(),
                                       ModelOptions(true, true));
  auto& graph = model->MainGraph();

  std::vector<ONNX_NAMESPACE::TypeProto> tensor_types;
  tensor_types.reserve(13);
  auto add_tensor_type = [&](int elem_type, std::initializer_list<int64_t> dims) -> ONNX_NAMESPACE::TypeProto* {
    tensor_types.emplace_back();
    auto* type = &tensor_types.back();
    type->mutable_tensor_type()->set_elem_type(elem_type);
    auto* shape = type->mutable_tensor_type()->mutable_shape();
    for (const int64_t dim : dims) {
      shape->add_dim()->set_dim_value(dim);
    }
    return type;
  };

  const int query_elem_type = c.bf16_query ? ONNX_NAMESPACE::TensorProto_DataType_BFLOAT16
                                           : ONNX_NAMESPACE::TensorProto_DataType_FLOAT16;
  auto& query_arg = graph.GetOrCreateNodeArg("query", add_tensor_type(query_elem_type,
                                                                      {token_count, hidden_size}));
  auto& key_arg = graph.GetOrCreateNodeArg("key", add_tensor_type(query_elem_type,
                                                                  {token_count, kv_hidden_size}));
  auto& value_arg = graph.GetOrCreateNodeArg("value", add_tensor_type(query_elem_type,
                                                                      {token_count, kv_hidden_size}));
  const int cache_elem_type = c.int8_cache
                                  ? ONNX_NAMESPACE::TensorProto_DataType_INT8
                              : c.fp8_cache
                                  ? ONNX_NAMESPACE::TensorProto_DataType_FLOAT8E4M3FN
                                  : query_elem_type;
  auto& key_cache_arg = graph.GetOrCreateNodeArg(
      "key_cache", add_tensor_type(cache_elem_type,
                                   {num_blocks, block_size, kv_num_heads, head_size}));
  auto& value_cache_arg = graph.GetOrCreateNodeArg(
      "value_cache", add_tensor_type(cache_elem_type,
                                     {num_blocks, block_size, kv_num_heads, head_size}));
  auto& cumulative_sequence_length_arg = graph.GetOrCreateNodeArg(
      "cumulative_sequence_length", add_tensor_type(ONNX_NAMESPACE::TensorProto_DataType_INT32, {batch_size + 1}));
  auto& past_seqlens_arg = graph.GetOrCreateNodeArg(
      "past_seqlens", add_tensor_type(ONNX_NAMESPACE::TensorProto_DataType_INT32, {batch_size}));
  auto& block_table_arg = graph.GetOrCreateNodeArg(
      "block_table",
      add_tensor_type(ONNX_NAMESPACE::TensorProto_DataType_INT32, {batch_size, max_num_blocks_per_seq}));
  auto& empty_optional_arg = graph.GetOrCreateNodeArg("", nullptr);
  NodeArg* cos_cache_arg = &empty_optional_arg;
  NodeArg* sin_cache_arg = &empty_optional_arg;
  const TensorShape rotary_shape({max_num_blocks_per_seq * block_size, head_size / 2});
  if (c.identity_rotary) {
    const auto rotary_type = add_tensor_type(
        query_elem_type, {max_num_blocks_per_seq * block_size, head_size / 2});
    cos_cache_arg = &graph.GetOrCreateNodeArg("cos_cache", rotary_type);
    sin_cache_arg = &graph.GetOrCreateNodeArg("sin_cache", rotary_type);
  }
  NodeArg* attention_metadata_arg = &empty_optional_arg;
  if (!c.attention_metadata.empty()) {
    attention_metadata_arg = &graph.GetOrCreateNodeArg(
        "attention_metadata",
        add_tensor_type(ONNX_NAMESPACE::TensorProto_DataType_INT32,
                        {static_cast<int64_t>(c.attention_metadata.size())}));
  }
  NodeArg* k_scale_arg = &empty_optional_arg;
  NodeArg* v_scale_arg = &empty_optional_arg;
  if (quantized_cache) {
    if (c.per_channel_scales) {
      k_scale_arg = &graph.GetOrCreateNodeArg(
          "k_scale", add_tensor_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT,
                                     {kv_num_heads, 1, head_size}));
      v_scale_arg = &graph.GetOrCreateNodeArg(
          "v_scale", add_tensor_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT,
                                     {kv_num_heads, 1, head_size}));
    } else {
      k_scale_arg = &graph.GetOrCreateNodeArg(
          "k_scale", add_tensor_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT, {1}));
      v_scale_arg = &graph.GetOrCreateNodeArg(
          "v_scale", add_tensor_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT, {1}));
    }
  }
  std::vector<NodeArg*> input_defs = {&query_arg, &key_arg, &value_arg, &key_cache_arg, &value_cache_arg,
                                      &cumulative_sequence_length_arg, &past_seqlens_arg, &block_table_arg,
                                      cos_cache_arg,
                                      sin_cache_arg,
                                      /*slot_mapping=*/&empty_optional_arg,
                                      /*head_sink=*/&empty_optional_arg,
                                      /*q_norm_weight=*/&empty_optional_arg,
                                      /*k_norm_weight=*/&empty_optional_arg,
                                      k_scale_arg,
                                      v_scale_arg,
                                      attention_metadata_arg};
  const bool has_tree = !c.replay_tree_parent_ids.empty();
  if (has_tree) {
    // Inputs 17 - 22 are the relative-position attention inputs.
    input_defs.insert(input_defs.end(), 6, &empty_optional_arg);
    input_defs.push_back(&graph.GetOrCreateNodeArg(
        "tree_parent_ids", add_tensor_type(ONNX_NAMESPACE::TensorProto_DataType_INT32, {token_count})));
  }

  auto& output_arg = graph.GetOrCreateNodeArg(
      "output", add_tensor_type(query_elem_type, {token_count, hidden_size}));
  auto& key_cache_out_arg = graph.GetOrCreateNodeArg(
      "key_cache_out", add_tensor_type(cache_elem_type,
                                       {num_blocks, block_size, kv_num_heads, head_size}));
  auto& value_cache_out_arg = graph.GetOrCreateNodeArg(
      "value_cache_out", add_tensor_type(cache_elem_type,
                                         {num_blocks, block_size, kv_num_heads, head_size}));
  std::vector<NodeArg*> output_defs = {&output_arg};
  if (!omit_cache_outputs) {
    output_defs.push_back(&key_cache_out_arg);
    output_defs.push_back(&value_cache_out_arg);
  }

  NodeAttributes attrs = {
      {"num_heads", utils::MakeAttribute("num_heads", int64_t{num_heads})},
      {"kv_num_heads", utils::MakeAttribute("kv_num_heads", int64_t{kv_num_heads})},
      {"scale", utils::MakeAttribute("scale", c.scale)},
      {"do_rotary", utils::MakeAttribute("do_rotary", static_cast<int64_t>(c.identity_rotary))},
      {"is_causal", utils::MakeAttribute("is_causal", static_cast<int64_t>(c.is_causal))},
  };
  if (c.local_window_size > 0) {
    attrs.emplace("local_window_size",
                  utils::MakeAttribute("local_window_size", int64_t{c.local_window_size}));
  }
  if (quantized_cache) {
    const std::string quant_type = c.per_channel_scales ? "PER_CHANNEL" : "PER_TENSOR";
    attrs.emplace("k_quant_type", utils::MakeAttribute("k_quant_type", quant_type));
    attrs.emplace("v_quant_type", utils::MakeAttribute("v_quant_type", quant_type));
  }
  auto& node = graph.AddNode("paged_attention", "PagedAttention", "IOBinding cache test",
                             input_defs, output_defs, &attrs, onnxruntime::kMSDomain);
  node.SetExecutionProviderType(provider_type);
  ASSERT_STATUS_OK(graph.Resolve());

  std::string model_string;
  ASSERT_TRUE(model->ToProto().SerializeToString(&model_string));
  std::stringstream model_stream(model_string);

  SessionOptions session_options;
  session_options.session_logid = "PagedAttentionIoBindingTest";
  if (!c.skip_input_sanitizer.empty()) {
    ASSERT_STATUS_OK(session_options.config_options.AddConfigEntry(
        kOrtSessionOptionsPagedAttentionSkipInputSanitizer, c.skip_input_sanitizer.c_str()));
  }
  InferenceSession session(session_options, GetEnvironment());
  ASSERT_NE(execution_provider, nullptr);
  IExecutionProvider* execution_provider_ptr = execution_provider.get();
  ASSERT_STATUS_OK(session.RegisterExecutionProvider(std::move(execution_provider)));
  auto device_allocators = execution_provider_ptr->CreatePreferredAllocators();
  ASSERT_FALSE(device_allocators.empty());
  const OrtMemoryInfo* selected_device_memory_info = nullptr;
  for (const auto& allocator : device_allocators) {
    const auto& mem_info = allocator->Info();
    if (mem_info.device.Type() == OrtDevice::GPU && mem_info.mem_type == OrtMemTypeDefault) {
      selected_device_memory_info = &mem_info;
    }
  }
  ASSERT_NE(selected_device_memory_info, nullptr);
  const OrtMemoryInfo device_memory_info = *selected_device_memory_info;
  ASSERT_STATUS_OK(session.Load(model_stream));
  const Status init_status = session.Initialize();
  if (!c.expected_error.empty() && !init_status.IsOK()) {
    EXPECT_NE(init_status.ErrorMessage().find(c.expected_error), std::string::npos)
        << init_status.ErrorMessage();
    return;
  }
  ASSERT_STATUS_OK(init_status);
  auto device_alloc = session.GetAllocator(device_memory_info);
  ASSERT_NE(device_alloc, nullptr);

  auto cpu_alloc = TestCPUExecutionProvider()->CreatePreferredAllocators()[0];
  OrtValue attention_metadata_value;
  if (!c.attention_metadata.empty()) {
    Tensor cpu_tensor(DataTypeImpl::GetType<int32_t>(),
                      TensorShape({static_cast<int64_t>(c.attention_metadata.size())}),
                      const_cast<int32_t*>(c.attention_metadata.data()), cpu_alloc->Info());
    Tensor::InitOrtValue(std::move(cpu_tensor), attention_metadata_value);
  }

  auto make_gpu = [&](const auto& data, const TensorShape& shape) {
    using T = typename std::decay_t<decltype(data)>::value_type;
    Tensor cpu_tensor(DataTypeImpl::GetType<T>(), shape, const_cast<T*>(data.data()), cpu_alloc->Info());
    Tensor gpu_tensor(DataTypeImpl::GetType<T>(), shape, device_alloc);
    ORT_THROW_IF_ERROR(execution_provider_ptr->GetDataTransfer()->CopyTensor(cpu_tensor, gpu_tensor));
    OrtValue value;
    Tensor::InitOrtValue(std::move(gpu_tensor), value);
    return value;
  };

  std::vector<int32_t> block_table_data = c.block_table;
  if (block_table_data.empty()) {
    block_table_data.resize(batch_size * max_num_blocks_per_seq);
    std::iota(block_table_data.begin(), block_table_data.end(), 0);
  }

  std::vector<MLFloat16> query_data(token_count * hidden_size, MLFloat16(0.02f));
  std::vector<MLFloat16> key_data(token_count * kv_hidden_size, MLFloat16(0.03f));
  std::vector<MLFloat16> value_data(token_count * kv_hidden_size);
  std::vector<int32_t> cumulative_sequence_length_data = c.cumulative_seqlens_q;
  if (cumulative_sequence_length_data.empty() && !c.replay_cumulative_seqlens_q.empty()) {
    cumulative_sequence_length_data = c.replay_cumulative_seqlens_q.front();
  }
  if (cumulative_sequence_length_data.empty()) {
    cumulative_sequence_length_data.resize(batch_size + 1);
    std::iota(cumulative_sequence_length_data.begin(), cumulative_sequence_length_data.end(), 0);
  }
  const std::vector<int32_t> initial_past_seqlens =
      c.past_seqlens.empty() ? std::vector<int32_t>(batch_size, past_seqlen)
                             : c.past_seqlens;
  for (int token = 0; token < token_count; ++token) {
    const auto upper = std::upper_bound(cumulative_sequence_length_data.begin(),
                                        cumulative_sequence_length_data.end(), token);
    const int batch = std::min(static_cast<int>(upper - cumulative_sequence_length_data.begin()), batch_size) - 1;
    const MLFloat16 value(0.04f + 0.02f * batch);
    std::fill_n(value_data.begin() + token * kv_hidden_size, kv_hidden_size, value);
  }
  std::vector<MLFloat16> key_cache_data(cache_elems, MLFloat16(0.01f));
  std::vector<MLFloat16> value_cache_data(cache_elems, MLFloat16(0.02f));
  if (c.rising_scores) {
    const auto walsh_sign = [](int pattern, int dim) {
      return std::popcount(static_cast<unsigned>(pattern & (dim % 8))) % 2 == 0 ? 1.0f : -1.0f;
    };
    const int capacity = max_num_blocks_per_seq * block_size;
    // Multiples of two cache-scale steps, exact at both INT8 channel scales.
    const auto key_at = [&](int position, int dim) {
      const int level = 5 + 55 * position / capacity;
      return MLFloat16(2.0f * cache_scale * static_cast<float>(level) * walsh_sign(position % 8, dim));
    };
    const auto value_at = [&](int position, int dim) {
      return MLFloat16(2.0f * cache_scale *
                       static_cast<float>(1 + position % 8 + (position / block_size) % 8 + dim % 2));
    };
    for (int b = 0; b < batch_size; ++b) {
      for (int token = cumulative_sequence_length_data[b]; token < cumulative_sequence_length_data[b + 1]; ++token) {
        const int position = initial_past_seqlens[b] + token - cumulative_sequence_length_data[b];
        for (int i = 0; i < hidden_size; ++i) {
          query_data[token * hidden_size + i] = MLFloat16(0.5f * walsh_sign(i / head_size % 8, i % head_size));
        }
        for (int i = 0; i < kv_hidden_size; ++i) {
          key_data[token * kv_hidden_size + i] = key_at(position, i % head_size);
          value_data[token * kv_hidden_size + i] = value_at(position, i % head_size);
        }
      }
      for (int position = 0; position < capacity; ++position) {
        const int block_id = block_table_data[b * max_num_blocks_per_seq + position / block_size];
        const int slot = CacheIndex(block_id, position % block_size, 0, 0, block_size, kv_num_heads, head_size);
        for (int i = 0; i < kv_hidden_size; ++i) {
          key_cache_data[slot + i] = key_at(position, i % head_size);
          value_cache_data[slot + i] = value_at(position, i % head_size);
        }
      }
    }
  } else if (c.irregular_layout) {
    const auto walsh_sign = [](int pattern, int dim) {
      return std::popcount(static_cast<unsigned>(pattern & (dim % 8))) % 2 == 0 ? 1.0f : -1.0f;
    };
    const float key_step = quantized_cache ? cache_scale : 0.003f;
    const float value_step = quantized_cache ? cache_scale : 0.004f;
    const float cache_key_step = quantized_cache ? cache_scale : 0.001f;
    const float cache_value_step = quantized_cache ? cache_scale : 0.003f;
    for (int token = 0; token < token_count; ++token) {
      const auto upper = std::upper_bound(cumulative_sequence_length_data.begin(),
                                          cumulative_sequence_length_data.end(), token);
      const int b = std::min(static_cast<int>(upper - cumulative_sequence_length_data.begin()), batch_size) - 1;
      const int local_token = token - cumulative_sequence_length_data[b];
      const int position = initial_past_seqlens[b] + local_token;
      for (int q_head = 0; q_head < num_heads; ++q_head) {
        for (int dim = 0; dim < head_size; ++dim) {
          const int index = (token * num_heads + q_head) * head_size + dim;
          query_data[index] = c.discriminating_attention
                                  ? MLFloat16(0.5f * walsh_sign(q_head % 8, dim))
                                  : MLFloat16(
                                        0.00390625f *
                                        static_cast<float>((b * 5 + q_head * 3 + dim) % 11 - 5));
        }
      }
      for (int kv_head = 0; kv_head < kv_num_heads; ++kv_head) {
        for (int dim = 0; dim < head_size; ++dim) {
          const int index = (token * kv_num_heads + kv_head) * head_size + dim;
          key_data[index] = c.discriminating_attention
                                ? MLFloat16(0.48f * walsh_sign(position % 8, dim))
                                : MLFloat16(
                                      key_step *
                                      static_cast<float>((b * 7 + kv_head * 5 + dim) % 13 - 6));
          value_data[index] = c.discriminating_attention
                                  ? MLFloat16(0.08f + 0.04f * static_cast<float>(position % 8) +
                                              0.04f * static_cast<float>(dim % 2))
                                  : MLFloat16(
                                        value_step *
                                        static_cast<float>((b * 3 + kv_head * 7 + dim) % 17 - 8));
        }
      }
    }
    for (int block_id = 0; block_id < num_blocks; ++block_id) {
      // Two cache-scale steps survive both 0.01 and 0.02 INT8 scales and keep these fixtures in range.
      const float block_component =
          c.int8_cache ? 2.0f * cache_scale * static_cast<float>(block_id) : 0.0f;
      const float centered_block_component =
          c.int8_cache ? 2.0f * cache_scale * static_cast<float>(block_id - num_blocks / 2) : 0.0f;
      for (int slot = 0; slot < block_size; ++slot) {
        for (int kv_head = 0; kv_head < kv_num_heads; ++kv_head) {
          for (int dim = 0; dim < head_size; ++dim) {
            const int index = CacheIndex(block_id, slot, kv_head, dim,
                                         block_size, kv_num_heads, head_size);
            if (c.discriminating_attention && slot == past_seqlen) {
              key_cache_data[index] = MLFloat16(centered_block_component);
              value_cache_data[index] = MLFloat16(0.04f + block_component);
            } else {
              key_cache_data[index] = c.discriminating_attention
                                          ? MLFloat16(0.48f * walsh_sign(slot % 8, dim) +
                                                      centered_block_component)
                                          : MLFloat16(
                                                cache_key_step *
                                                static_cast<float>(
                                                    (block_id * 3 + slot + kv_head * 5 + dim) % 13 - 6));
              value_cache_data[index] =
                  c.discriminating_attention
                      ? MLFloat16(0.08f + 0.04f * static_cast<float>(slot % 8) +
                                  0.04f * static_cast<float>(dim % 2) + block_component)
                      : MLFloat16(
                            cache_value_step *
                            static_cast<float>((block_id * 5 + slot * 3 + kv_head * 7 + dim) % 17 - 8));
            }
          }
        }
      }
    }
  } else if (c.split_sensitive_values) {
    const int sequence_capacity = max_num_blocks_per_seq * block_size;
    for (int b = 0; b < batch_size; ++b) {
      const float low_value = -0.1f + 0.2f * b;
      const float high_value = 0.1f + 0.2f * b;
      for (int slot = 0; slot < sequence_capacity; ++slot) {
        const MLFloat16 value(slot < past_seqlen / 2 ? low_value : high_value);
        const int block_id = block_table_data[b * max_num_blocks_per_seq + slot / block_size];
        const int slot_offset = CacheIndex(block_id, slot % block_size, 0, 0,
                                           block_size, kv_num_heads, head_size);
        std::fill_n(value_cache_data.begin() + slot_offset, kv_num_heads * head_size, value);
      }
    }
  }
  if (c.poison_first_value_cache_page) {
    std::fill_n(value_cache_data.begin(), block_size * kv_hidden_size,
                MLFloat16(std::numeric_limits<float>::quiet_NaN()));
  }
  std::vector<BFloat16> query_data_bf16;
  std::vector<BFloat16> key_data_bf16;
  std::vector<BFloat16> value_data_bf16;
  if (c.bf16_query) {
    query_data_bf16.reserve(query_data.size());
    key_data_bf16.reserve(key_data.size());
    value_data_bf16.reserve(value_data.size());
    for (const auto value : query_data) query_data_bf16.emplace_back(value.ToFloat());
    for (const auto value : key_data) key_data_bf16.emplace_back(value.ToFloat());
    for (const auto value : value_data) value_data_bf16.emplace_back(value.ToFloat());
  }
  auto query_value = c.bf16_query
                         ? make_gpu(query_data_bf16, TensorShape({token_count, hidden_size}))
                         : make_gpu(query_data, TensorShape({token_count, hidden_size}));
  auto key_value = c.bf16_query
                       ? make_gpu(key_data_bf16, TensorShape({token_count, kv_hidden_size}))
                       : make_gpu(key_data, TensorShape({token_count, kv_hidden_size}));
  auto value_value = c.bf16_query
                         ? make_gpu(value_data_bf16, TensorShape({token_count, kv_hidden_size}))
                         : make_gpu(value_data, TensorShape({token_count, kv_hidden_size}));
  std::vector<int8_t> key_cache_int8;
  std::vector<int8_t> value_cache_int8;
#if !defined(DISABLE_FLOAT8_TYPES)
  std::vector<Float8E4M3FN> key_cache_fp8;
  std::vector<Float8E4M3FN> value_cache_fp8;
#endif
  std::vector<BFloat16> key_cache_bf16;
  std::vector<BFloat16> value_cache_bf16;
  const bool native_bf16_cache = c.bf16_query && !quantized_cache;
  OrtValue key_cache_value;
  OrtValue value_cache_value;
  if (c.int8_cache) {
    key_cache_int8.reserve(key_cache_data.size());
    value_cache_int8.reserve(value_cache_data.size());
    for (size_t i = 0; i < key_cache_data.size(); ++i) {
      const size_t scale_index = c.per_channel_scales ? i % scale_elements : 0;
      key_cache_int8.push_back(
          static_cast<int8_t>(std::round(key_cache_data[i].ToFloat() / k_scale_data[scale_index])));
    }
    for (size_t i = 0; i < value_cache_data.size(); ++i) {
      const size_t scale_index = c.per_channel_scales ? i % scale_elements : 0;
      value_cache_int8.push_back(
          static_cast<int8_t>(std::round(value_cache_data[i].ToFloat() / v_scale_data[scale_index])));
    }
    key_cache_value = make_gpu(key_cache_int8, TensorShape({num_blocks, block_size, kv_num_heads, head_size}));
    value_cache_value = make_gpu(value_cache_int8, TensorShape({num_blocks, block_size, kv_num_heads, head_size}));
#if !defined(DISABLE_FLOAT8_TYPES)
  } else if (c.fp8_cache) {
    key_cache_fp8.reserve(key_cache_data.size());
    value_cache_fp8.reserve(value_cache_data.size());
    for (size_t i = 0; i < key_cache_data.size(); ++i) {
      const size_t scale_index = c.per_channel_scales ? i % scale_elements : 0;
      key_cache_fp8.emplace_back(key_cache_data[i].ToFloat() / k_scale_data[scale_index]);
    }
    for (size_t i = 0; i < value_cache_data.size(); ++i) {
      const size_t scale_index = c.per_channel_scales ? i % scale_elements : 0;
      value_cache_fp8.emplace_back(value_cache_data[i].ToFloat() / v_scale_data[scale_index]);
    }
    key_cache_value = make_gpu(key_cache_fp8, TensorShape({num_blocks, block_size, kv_num_heads, head_size}));
    value_cache_value = make_gpu(value_cache_fp8, TensorShape({num_blocks, block_size, kv_num_heads, head_size}));
#endif
  } else if (native_bf16_cache) {
    key_cache_bf16.reserve(key_cache_data.size());
    value_cache_bf16.reserve(value_cache_data.size());
    for (const auto value : key_cache_data) key_cache_bf16.emplace_back(value.ToFloat());
    for (const auto value : value_cache_data) value_cache_bf16.emplace_back(value.ToFloat());
    key_cache_value = make_gpu(key_cache_bf16, TensorShape({num_blocks, block_size, kv_num_heads, head_size}));
    value_cache_value = make_gpu(value_cache_bf16, TensorShape({num_blocks, block_size, kv_num_heads, head_size}));
  } else {
    key_cache_value = make_gpu(key_cache_data, TensorShape({num_blocks, block_size, kv_num_heads, head_size}));
    value_cache_value = make_gpu(value_cache_data, TensorShape({num_blocks, block_size, kv_num_heads, head_size}));
  }
  auto cumulative_sequence_length_value =
      make_gpu(cumulative_sequence_length_data, TensorShape({batch_size + 1}));
  std::vector<int32_t> past_seqlens_data =
      c.replay_past_seqlens.empty() ? initial_past_seqlens
                                    : c.replay_past_seqlens.front();
  auto past_seqlens_value = make_gpu(past_seqlens_data, TensorShape({batch_size}));
  auto block_table_value =
      make_gpu(block_table_data, TensorShape({batch_size, max_num_blocks_per_seq}));
  auto output_value = c.bf16_query
                          ? make_gpu(std::vector<BFloat16>(token_count * hidden_size),
                                     TensorShape({token_count, hidden_size}))
                          : make_gpu(std::vector<MLFloat16>(token_count * hidden_size),
                                     TensorShape({token_count, hidden_size}));
  OrtValue key_cache_out_value;
  OrtValue value_cache_out_value;
  if (c.int8_cache) {
    key_cache_out_value = make_gpu(key_cache_int8, TensorShape({num_blocks, block_size, kv_num_heads, head_size}));
    value_cache_out_value = make_gpu(value_cache_int8, TensorShape({num_blocks, block_size, kv_num_heads, head_size}));
#if !defined(DISABLE_FLOAT8_TYPES)
  } else if (c.fp8_cache) {
    key_cache_out_value = make_gpu(key_cache_fp8, TensorShape({num_blocks, block_size, kv_num_heads, head_size}));
    value_cache_out_value = make_gpu(value_cache_fp8, TensorShape({num_blocks, block_size, kv_num_heads, head_size}));
#endif
  } else if (native_bf16_cache) {
    key_cache_out_value = make_gpu(key_cache_bf16, TensorShape({num_blocks, block_size, kv_num_heads, head_size}));
    value_cache_out_value = make_gpu(value_cache_bf16, TensorShape({num_blocks, block_size, kv_num_heads, head_size}));
  } else {
    key_cache_out_value = make_gpu(key_cache_data, TensorShape({num_blocks, block_size, kv_num_heads, head_size}));
    value_cache_out_value = make_gpu(value_cache_data, TensorShape({num_blocks, block_size, kv_num_heads, head_size}));
  }
  OrtValue k_scale_value;
  OrtValue v_scale_value;
  if (quantized_cache) {
    const TensorShape scale_shape = c.per_channel_scales
                                        ? TensorShape({kv_num_heads, 1, head_size})
                                        : TensorShape({1});
    k_scale_value = make_gpu(k_scale_data, scale_shape);
    v_scale_value = make_gpu(v_scale_data, scale_shape);
  }

  std::unique_ptr<IOBinding> io_binding;
  ASSERT_STATUS_OK(session.NewIOBinding(&io_binding));
  ASSERT_STATUS_OK(io_binding->BindInput("query", query_value));
  ASSERT_STATUS_OK(io_binding->BindInput("key", key_value));
  ASSERT_STATUS_OK(io_binding->BindInput("value", value_value));
  ASSERT_STATUS_OK(io_binding->BindInput("key_cache", key_cache_value));
  ASSERT_STATUS_OK(io_binding->BindInput("value_cache", value_cache_value));
  ASSERT_STATUS_OK(io_binding->BindInput("cumulative_sequence_length", cumulative_sequence_length_value));
  ASSERT_STATUS_OK(io_binding->BindInput("past_seqlens", past_seqlens_value));
  ASSERT_STATUS_OK(io_binding->BindInput("block_table", block_table_value));
  if (c.identity_rotary) {
    ASSERT_TRUE(c.bf16_query);
    const auto size = static_cast<size_t>(rotary_shape.Size());
    ASSERT_STATUS_OK(io_binding->BindInput(
        "cos_cache", make_gpu(std::vector<BFloat16>(size, BFloat16(1.0f)), rotary_shape)));
    ASSERT_STATUS_OK(io_binding->BindInput(
        "sin_cache", make_gpu(std::vector<BFloat16>(size, BFloat16(0.0f)), rotary_shape)));
  }
  if (quantized_cache) {
    ASSERT_STATUS_OK(io_binding->BindInput("k_scale", k_scale_value));
    ASSERT_STATUS_OK(io_binding->BindInput("v_scale", v_scale_value));
  }
  if (!c.attention_metadata.empty()) {
    ASSERT_STATUS_OK(io_binding->BindInput("attention_metadata", attention_metadata_value));
  }
  std::vector<int32_t> tree_parent_ids_data;
  OrtValue tree_parent_ids_value;
  if (has_tree) {
    tree_parent_ids_data = c.replay_tree_parent_ids.front();
    ASSERT_EQ(tree_parent_ids_data.size(), static_cast<size_t>(token_count));
    tree_parent_ids_value = make_gpu(tree_parent_ids_data, TensorShape({token_count}));
    ASSERT_STATUS_OK(io_binding->BindInput("tree_parent_ids", tree_parent_ids_value));
  }
  ASSERT_STATUS_OK(io_binding->BindOutput("output", output_value));
  if (!omit_cache_outputs) {
    ASSERT_STATUS_OK(io_binding->BindOutput("key_cache_out", alias_cache_outputs ? key_cache_value : key_cache_out_value));
    ASSERT_STATUS_OK(io_binding->BindOutput("value_cache_out", alias_cache_outputs ? value_cache_value : value_cache_out_value));
  }

  const float scale = c.scale != 0.0f ? c.scale : 1.0f / std::sqrt(static_cast<float>(head_size));
  const size_t run_count = c.replay_past_seqlens.empty() ? 1 : c.replay_past_seqlens.size();
  RunOptions run_options = test_run_options ? *test_run_options : RunOptions{};
  if (c.enable_cuda_graph) {
    ASSERT_STATUS_OK(run_options.config_options.AddConfigEntry("gpu_graph_id", "1"));
  }
  for (size_t run_index = 0; run_index < run_count; ++run_index) {
    if (!c.replay_past_seqlens.empty()) {
      past_seqlens_data = c.replay_past_seqlens[run_index];
      Tensor cpu_past_seqlens(DataTypeImpl::GetType<int32_t>(), TensorShape({batch_size}),
                              past_seqlens_data.data(), cpu_alloc->Info());
      ORT_THROW_IF_ERROR(
          execution_provider_ptr->GetDataTransfer()->CopyTensor(cpu_past_seqlens,
                                                                *past_seqlens_value.GetMutable<Tensor>()));
      if (!c.replay_cumulative_seqlens_q.empty()) {
        cumulative_sequence_length_data = c.replay_cumulative_seqlens_q[run_index];
      }
      Tensor cpu_cumulative(DataTypeImpl::GetType<int32_t>(), TensorShape({batch_size + 1}),
                            cumulative_sequence_length_data.data(), cpu_alloc->Info());
      ORT_THROW_IF_ERROR(execution_provider_ptr->GetDataTransfer()->CopyTensor(
          cpu_cumulative, *cumulative_sequence_length_value.GetMutable<Tensor>()));
    }
    if (has_tree) {
      // Rewrite the bound buffer in place so that a replayed CUDA graph reads this run's tree.
      tree_parent_ids_data = c.replay_tree_parent_ids[std::min(run_index, c.replay_tree_parent_ids.size() - 1)];
      ASSERT_EQ(tree_parent_ids_data.size(), static_cast<size_t>(token_count));
      Tensor cpu_tree_parent_ids(DataTypeImpl::GetType<int32_t>(), TensorShape({token_count}),
                                 tree_parent_ids_data.data(), cpu_alloc->Info());
      ORT_THROW_IF_ERROR(execution_provider_ptr->GetDataTransfer()->CopyTensor(
          cpu_tree_parent_ids, *tree_parent_ids_value.GetMutable<Tensor>()));
    }
    // Only a replayed CUDA graph runs a malformed tree; an eager run fails with expected_error below.
    std::vector<char> malformed_tree_row(batch_size, 0);
    bool any_malformed_tree_row = false;
    if (has_tree) {
      for (int b = 0; b < batch_size; ++b) {
        malformed_tree_row[b] = IsMalformedTreeRow(
            tree_parent_ids_data, cumulative_sequence_length_data[b],
            cumulative_sequence_length_data[b + 1] - cumulative_sequence_length_data[b]);
        any_malformed_tree_row = any_malformed_tree_row || malformed_tree_row[b] != 0;
      }
    }

    // A BF16 or quantized cache has no FP16 reference copy, so a malformed run's cache is compared byte for byte with
    // a snapshot taken before the run, outside the slots that the run's valid sequences store.
    const auto copy_cache_bytes = [&](const OrtValue& value) {
      const Tensor& device_cache = value.Get<Tensor>();
      Tensor cpu_cache(device_cache.DataType(), device_cache.Shape(), cpu_alloc);
      ORT_THROW_IF_ERROR(execution_provider_ptr->GetDataTransfer()->CopyTensor(device_cache, cpu_cache));
      const auto* bytes = static_cast<const uint8_t*>(cpu_cache.DataRaw());
      return std::vector<uint8_t>(bytes, bytes + cpu_cache.SizeInBytes());
    };
    const bool snapshot_cache =
        any_malformed_tree_row && (c.bf16_query || quantized_cache || !c.expected_error.empty());
    std::vector<uint8_t> key_cache_before;
    std::vector<uint8_t> value_cache_before;
    if (snapshot_cache) {
      key_cache_before = copy_cache_bytes(key_cache_value);
      value_cache_before = copy_cache_bytes(value_cache_value);
    }

    const Status run_status = session.Run(run_options, *io_binding);
    if (!c.expected_error.empty()) {
      EXPECT_FALSE(run_status.IsOK());
      EXPECT_NE(run_status.ErrorMessage().find(c.expected_error), std::string::npos)
          << run_status.ErrorMessage();
      if (snapshot_cache) {
        EXPECT_TRUE(copy_cache_bytes(key_cache_value) == key_cache_before);
        EXPECT_TRUE(copy_cache_bytes(value_cache_value) == value_cache_before);
      }
      return;
    }
    ASSERT_STATUS_OK(run_status);
    if (c.skip_reference_check) {
      if (c.verify_malformed_cache_unchanged && run_index + 1 == run_count) {
        ASSERT_FALSE(c.bf16_query);
        ASSERT_FALSE(quantized_cache);

        Tensor cpu_key_cache(
            DataTypeImpl::GetType<MLFloat16>(),
            TensorShape({num_blocks, block_size, kv_num_heads, head_size}), cpu_alloc);
        Tensor cpu_value_cache(
            DataTypeImpl::GetType<MLFloat16>(),
            TensorShape({num_blocks, block_size, kv_num_heads, head_size}), cpu_alloc);
        ORT_THROW_IF_ERROR(
            execution_provider_ptr->GetDataTransfer()->CopyTensor(
                key_cache_value.Get<Tensor>(), cpu_key_cache));
        ORT_THROW_IF_ERROR(
            execution_provider_ptr->GetDataTransfer()->CopyTensor(
                value_cache_value.Get<Tensor>(), cpu_value_cache));
        const auto actual_key_cache = cpu_key_cache.DataAsSpan<MLFloat16>();
        const auto actual_value_cache = cpu_value_cache.DataAsSpan<MLFloat16>();
        ASSERT_EQ(actual_key_cache.size(), key_cache_data.size());
        ASSERT_EQ(actual_value_cache.size(), value_cache_data.size());
        for (size_t i = 0; i < key_cache_data.size(); ++i) {
          EXPECT_EQ(actual_key_cache[i].ToFloat(), key_cache_data[i].ToFloat());
          EXPECT_EQ(actual_value_cache[i].ToFloat(), value_cache_data[i].ToFloat());
        }
      }
      if (c.verify_malformed_output_finite && run_index + 1 == run_count) {
        Tensor cpu_output(
            DataTypeImpl::GetType<MLFloat16>(),
            TensorShape({token_count, hidden_size}), cpu_alloc);
        ORT_THROW_IF_ERROR(
            execution_provider_ptr->GetDataTransfer()->CopyTensor(
                output_value.Get<Tensor>(), cpu_output));
        const auto output_span = cpu_output.DataAsSpan<MLFloat16>();
        if (c.captured_output != nullptr) {
          c.captured_output->assign(output_span.begin(), output_span.end());
        }
        for (const MLFloat16 value : output_span) {
          EXPECT_TRUE(std::isfinite(value.ToFloat()));
          if (c.verify_malformed_output_zero) {
            EXPECT_EQ(value.ToFloat(), 0.0f);
          }
        }
      }
      continue;
    }

    Tensor cpu_output(c.bf16_query ? DataTypeImpl::GetType<BFloat16>() : DataTypeImpl::GetType<MLFloat16>(),
                      TensorShape({token_count, hidden_size}), cpu_alloc);
    ORT_THROW_IF_ERROR(execution_provider_ptr->GetDataTransfer()->CopyTensor(output_value.Get<Tensor>(), cpu_output));
    if (c.captured_output != nullptr && !c.bf16_query && run_index + 1 == run_count) {
      const auto output_span = cpu_output.DataAsSpan<MLFloat16>();
      c.captured_output->assign(output_span.begin(), output_span.end());
    }
    if (c.captured_bf16_output != nullptr && c.bf16_query && run_index + 1 == run_count) {
      const auto output_span = cpu_output.DataAsSpan<BFloat16>();
      c.captured_bf16_output->assign(output_span.begin(), output_span.end());
    }
    for (int b = 0; b < batch_size; ++b) {
      if (malformed_tree_row[b]) {
        continue;
      }
      for (int token = cumulative_sequence_length_data[b];
           token < cumulative_sequence_length_data[b + 1]; ++token) {
        const int local_token = token - cumulative_sequence_length_data[b];
        const int new_slot = past_seqlens_data[b] + local_token;
        const int new_block_id =
            block_table_data[b * max_num_blocks_per_seq + new_slot / block_size];
        for (int kv_head = 0; kv_head < kv_num_heads; ++kv_head) {
          for (int dim = 0; dim < head_size; ++dim) {
            const int cache_index = CacheIndex(new_block_id, new_slot % block_size, kv_head, dim,
                                               block_size, kv_num_heads, head_size);
            const int input_index = (token * kv_num_heads + kv_head) * head_size + dim;
            if (native_bf16_cache) {
              key_cache_bf16[cache_index] = key_data_bf16[input_index];
              value_cache_bf16[cache_index] = value_data_bf16[input_index];
            } else {
              key_cache_data[cache_index] = key_data[input_index];
              value_cache_data[cache_index] = value_data[input_index];
            }
          }
        }
      }
    }

    if (snapshot_cache) {
      std::vector<char> stored_slot(static_cast<size_t>(num_blocks) * block_size, 0);
      for (int b = 0; b < batch_size; ++b) {
        if (malformed_tree_row[b]) {
          continue;
        }
        for (int position = past_seqlens_data[b];
             position < past_seqlens_data[b] + cumulative_sequence_length_data[b + 1] -
                            cumulative_sequence_length_data[b];
             ++position) {
          const int block_id = block_table_data[b * max_num_blocks_per_seq + position / block_size];
          if (block_id >= 0) {
            stored_slot[static_cast<size_t>(block_id) * block_size + position % block_size] = 1;
          }
        }
      }
      const auto expect_unchanged_outside_stored_slots = [&](const std::vector<uint8_t>& before,
                                                             const std::vector<uint8_t>& after) {
        ASSERT_EQ(after.size(), before.size());
        const size_t slot_bytes = before.size() / stored_slot.size();
        size_t changed_slots = 0;
        for (size_t slot = 0; slot < stored_slot.size(); ++slot) {
          if (!stored_slot[slot] &&
              std::memcmp(before.data() + slot * slot_bytes, after.data() + slot * slot_bytes, slot_bytes) != 0) {
            ++changed_slots;
          }
        }
        EXPECT_EQ(changed_slots, 0u) << "run=" << run_index;
      };
      expect_unchanged_outside_stored_slots(key_cache_before, copy_cache_bytes(key_cache_value));
      expect_unchanged_outside_stored_slots(value_cache_before, copy_cache_bytes(value_cache_value));
    } else if (any_malformed_tree_row) {
      // A malformed tree must not store its K/V, so the device cache still equals the reference cache.
      const TensorShape cache_shape({num_blocks, block_size, kv_num_heads, head_size});
      Tensor cpu_key_cache(DataTypeImpl::GetType<MLFloat16>(), cache_shape, cpu_alloc);
      Tensor cpu_value_cache(DataTypeImpl::GetType<MLFloat16>(), cache_shape, cpu_alloc);
      ORT_THROW_IF_ERROR(execution_provider_ptr->GetDataTransfer()->CopyTensor(
          key_cache_value.Get<Tensor>(), cpu_key_cache));
      ORT_THROW_IF_ERROR(execution_provider_ptr->GetDataTransfer()->CopyTensor(
          value_cache_value.Get<Tensor>(), cpu_value_cache));
      const auto actual_key_cache = cpu_key_cache.DataAsSpan<MLFloat16>();
      const auto actual_value_cache = cpu_value_cache.DataAsSpan<MLFloat16>();
      ASSERT_EQ(actual_key_cache.size(), key_cache_data.size());
      ASSERT_EQ(actual_value_cache.size(), value_cache_data.size());
      size_t changed_elements = 0;
      for (size_t i = 0; i < key_cache_data.size(); ++i) {
        if (actual_key_cache[i].val != key_cache_data[i].val) ++changed_elements;
        if (actual_value_cache[i].val != value_cache_data[i].val) ++changed_elements;
      }
      EXPECT_EQ(changed_elements, 0u) << "run=" << run_index;
    }

    for (int b = 0; b < batch_size; ++b) {
      const int gqa_factor = num_heads / kv_num_heads;
      const int seq_start = cumulative_sequence_length_data[b];
      const int seq_len = cumulative_sequence_length_data[b + 1] - seq_start;
      if (malformed_tree_row[b]) {
        const int64_t first = static_cast<int64_t>(seq_start) * hidden_size;
        const int64_t last = static_cast<int64_t>(seq_start + seq_len) * hidden_size;
        for (int64_t i = first; i < last; ++i) {
          const float actual_output = c.bf16_query ? cpu_output.Data<BFloat16>()[i].ToFloat()
                                                   : cpu_output.Data<MLFloat16>()[i].ToFloat();
          EXPECT_TRUE(std::isnan(actual_output)) << "run=" << run_index << ", batch=" << b << ", element=" << i;
        }
        continue;
      }
      const bool is_tree_row = has_tree && seq_len > 0 && tree_parent_ids_data[seq_start] != -2;
      for (int token = cumulative_sequence_length_data[b];
           token < cumulative_sequence_length_data[b + 1]; ++token) {
        const int local_token = token - cumulative_sequence_length_data[b];
        const int new_slot = past_seqlens_data[b] + local_token;
        // A tree token sees its ancestors among the new tokens. As in the kernels, a parent outside
        // [0, cur) ends the walk, which makes it a root, and the walk stops after 32 steps. Its logical
        // position, which ends its sliding window, is past + depth, so the window keeps the token and its
        // nearest local_window_size - 1 ancestors.
        std::vector<char> tree_visible;
        int logical_slot = new_slot;
        if (is_tree_row) {
          tree_visible.assign(seq_len, 0);
          int cur = local_token;
          int depth = -1;
          for (int step = 0; step < 32 && cur >= 0 && cur < seq_len; ++step) {
            if (c.local_window_size <= 0 || step < c.local_window_size) {
              tree_visible[cur] = 1;
            }
            ++depth;
            const int parent = tree_parent_ids_data[seq_start + cur];
            cur = (parent >= 0 && parent < cur) ? parent : -1;
          }
          logical_slot = past_seqlens_data[b] + depth;
        }
        const auto is_visible = [&](int slot) {
          return tree_visible.empty() || slot < past_seqlens_data[b] || tree_visible[slot - past_seqlens_data[b]];
        };
        const int last_visible_slot =
            c.is_causal ? new_slot
                        : past_seqlens_data[b] +
                              cumulative_sequence_length_data[b + 1] -
                              cumulative_sequence_length_data[b] - 1;
        const int first_visible_slot =
            c.local_window_size > 0 ? std::max(0, logical_slot + 1 - c.local_window_size) : 0;
        for (int q_head = 0; q_head < num_heads; ++q_head) {
          const int kv_head = q_head / gqa_factor;
          std::vector<float> scores(last_visible_slot + 1);
          float max_score = -std::numeric_limits<float>::infinity();
          for (int slot = first_visible_slot; slot <= last_visible_slot; ++slot) {
            const int block_id =
                block_table_data[b * max_num_blocks_per_seq + slot / block_size];
            if (block_id < 0 || !is_visible(slot)) {
              scores[slot] = -std::numeric_limits<float>::infinity();
              continue;
            }
            float dot = 0.0f;
            for (int dim = 0; dim < head_size; ++dim) {
              const int query_index = (token * num_heads + q_head) * head_size + dim;
              const int cache_index = CacheIndex(block_id, slot % block_size, kv_head, dim,
                                                 block_size, kv_num_heads, head_size);
              const float query_element = c.bf16_query ? query_data_bf16[query_index].ToFloat()
                                                       : query_data[query_index].ToFloat();
              const float key_element = native_bf16_cache ? key_cache_bf16[cache_index].ToFloat()
                                                          : key_cache_data[cache_index].ToFloat();
              dot += query_element * key_element;
            }
            scores[slot] = dot * scale;
            max_score = std::max(max_score, scores[slot]);
          }
          float denominator = 0.0f;
          for (int slot = first_visible_slot; slot <= last_visible_slot; ++slot) {
            scores[slot] = std::exp(scores[slot] - max_score);
            denominator += scores[slot];
          }
          for (int dim = 0; dim < head_size; ++dim) {
            float numerator = 0.0f;
            for (int slot = first_visible_slot; slot <= last_visible_slot; ++slot) {
              const int block_id =
                  block_table_data[b * max_num_blocks_per_seq + slot / block_size];
              if (block_id < 0 || !is_visible(slot)) {
                continue;
              }
              const int cache_index = CacheIndex(block_id, slot % block_size, kv_head, dim,
                                                 block_size, kv_num_heads, head_size);
              const float value_element = native_bf16_cache ? value_cache_bf16[cache_index].ToFloat()
                                                            : value_cache_data[cache_index].ToFloat();
              numerator += scores[slot] * value_element;
            }
            const int output_index = (token * num_heads + q_head) * head_size + dim;
            const float actual_output = c.bf16_query
                                            ? cpu_output.Data<BFloat16>()[output_index].ToFloat()
                                            : cpu_output.Data<MLFloat16>()[output_index].ToFloat();
            const float expected_output = numerator / denominator;
            if (c.discriminating_attention) {
              EXPECT_GT(std::abs(expected_output), 2e-2f)
                  << "The XQA fixture must reject an all-zero attention output.";
            }
            const float output_tol = c.bf16_query ? 4e-3f : 2e-3f;
            EXPECT_NEAR(actual_output, expected_output, output_tol)
                << "run=" << run_index << ", batch=" << b << ", token=" << token
                << ", q_head=" << q_head << ", dim=" << dim;
          }
        }
      }
    }
  }
  if (c.enable_cuda_graph) {
    EXPECT_TRUE(execution_provider_ptr->IsGraphCaptured(1));
  }

  if (c.skip_reference_check) {
    return;
  }

  const auto& outputs = io_binding->GetOutputs();
  MLDataType cache_data_type = c.int8_cache   ? DataTypeImpl::GetType<int8_t>()
                               : c.bf16_query ? DataTypeImpl::GetType<BFloat16>()
                                              : DataTypeImpl::GetType<MLFloat16>();
#if !defined(DISABLE_FLOAT8_TYPES)
  if (c.fp8_cache) {
    cache_data_type = DataTypeImpl::GetType<Float8E4M3FN>();
  }
#endif
  auto read_cache_value = [&](const Tensor& tensor, size_t offset, const std::vector<float>& scale_data) {
    if (c.int8_cache) {
      const size_t scale_index = c.per_channel_scales ? offset % scale_elements : 0;
      return tensor.Data<int8_t>()[offset] * scale_data[scale_index];
    }
#if !defined(DISABLE_FLOAT8_TYPES)
    if (c.fp8_cache) {
      const size_t scale_index = c.per_channel_scales ? offset % scale_elements : 0;
      return tensor.Data<Float8E4M3FN>()[offset].ToFloat() * scale_data[scale_index];
    }
#endif
    return c.bf16_query ? tensor.Data<BFloat16>()[offset].ToFloat()
                        : tensor.Data<MLFloat16>()[offset].ToFloat();
  };
  if (omit_cache_outputs) {
    Tensor cpu_key_cache(cache_data_type,
                         TensorShape({num_blocks, block_size, kv_num_heads, head_size}), cpu_alloc);
    Tensor cpu_value_cache(cache_data_type,
                           TensorShape({num_blocks, block_size, kv_num_heads, head_size}), cpu_alloc);
    ORT_THROW_IF_ERROR(execution_provider_ptr->GetDataTransfer()->CopyTensor(key_cache_value.Get<Tensor>(), cpu_key_cache));
    ORT_THROW_IF_ERROR(execution_provider_ptr->GetDataTransfer()->CopyTensor(value_cache_value.Get<Tensor>(), cpu_value_cache));
    for (int b = 0; b < batch_size; ++b) {
      const int block_id =
          block_table_data[b * max_num_blocks_per_seq + past_seqlen / block_size];
      const size_t cache_update_offset =
          static_cast<size_t>(CacheIndex(block_id, past_seqlen % block_size, 0, 0,
                                         block_size, kv_num_heads, head_size));
      EXPECT_NEAR(read_cache_value(cpu_key_cache, cache_update_offset, k_scale_data), 0.03f, 1e-3f);
      EXPECT_NEAR(read_cache_value(cpu_value_cache, cache_update_offset, v_scale_data),
                  0.04f + 0.02f * b, 1e-3f);
    }
    ASSERT_EQ(outputs.size(), 1u);
    return;
  }

  ASSERT_EQ(outputs.size(), 3u);
  if (alias_cache_outputs) {
    EXPECT_EQ(outputs[1].Get<Tensor>().DataRaw(), key_cache_value.Get<Tensor>().DataRaw());
    EXPECT_EQ(outputs[2].Get<Tensor>().DataRaw(), value_cache_value.Get<Tensor>().DataRaw());
  } else {
    EXPECT_NE(outputs[1].Get<Tensor>().DataRaw(), key_cache_value.Get<Tensor>().DataRaw());
    EXPECT_NE(outputs[2].Get<Tensor>().DataRaw(), value_cache_value.Get<Tensor>().DataRaw());
  }

  // Verify K/V scatter actually landed at slot `past_seqlen` in both caches.
  // The input caches are initialized to 0.01 / 0.02; the new K/V are 0.03 / 0.04.
  // Without this, a scatter regression on either path (alias or non-alias)
  // would still leave `output[0]` non-zero and pointer identity intact, so
  // the smoke-only version of this test could not distinguish "scatter ran"
  // from "scatter silently didn't run". Downloading from the bound output
  // tensors covers both the aliased path (output backed by the input cache
  // buffer) and the non-aliased path (output backed by a separate buffer).
  Tensor cpu_key_cache_out(cache_data_type,
                           TensorShape({num_blocks, block_size, kv_num_heads, head_size}), cpu_alloc);
  Tensor cpu_value_cache_out(cache_data_type,
                             TensorShape({num_blocks, block_size, kv_num_heads, head_size}), cpu_alloc);
  ORT_THROW_IF_ERROR(execution_provider_ptr->GetDataTransfer()->CopyTensor(outputs[1].Get<Tensor>(), cpu_key_cache_out));
  ORT_THROW_IF_ERROR(execution_provider_ptr->GetDataTransfer()->CopyTensor(outputs[2].Get<Tensor>(), cpu_value_cache_out));
  if (!quantized_cache && !c.bf16_query) {
    if (c.captured_key_cache != nullptr) {
      const auto key_cache_span = cpu_key_cache_out.DataAsSpan<MLFloat16>();
      c.captured_key_cache->assign(key_cache_span.begin(), key_cache_span.end());
    }
    if (c.captured_value_cache != nullptr) {
      const auto value_cache_span = cpu_value_cache_out.DataAsSpan<MLFloat16>();
      c.captured_value_cache->assign(value_cache_span.begin(), value_cache_span.end());
    }
  }
  for (int b = 0; b < batch_size; ++b) {
    for (int token = cumulative_sequence_length_data[b];
         token < cumulative_sequence_length_data[b + 1]; ++token) {
      const int local_token = token - cumulative_sequence_length_data[b];
      const int slot = past_seqlens_data[b] + local_token;
      const int block_id = block_table_data[b * max_num_blocks_per_seq + slot / block_size];
      for (int kv_head = 0; kv_head < kv_num_heads; ++kv_head) {
        for (int dim = 0; dim < head_size; ++dim) {
          const size_t cache_update_offset = static_cast<size_t>(
              CacheIndex(block_id, slot % block_size, kv_head, dim, block_size, kv_num_heads, head_size));
          const size_t input_offset =
              static_cast<size_t>((token * kv_num_heads + kv_head) * head_size + dim);
          EXPECT_NEAR(read_cache_value(cpu_key_cache_out, cache_update_offset, k_scale_data),
                      key_data[input_offset].ToFloat(), 1e-3f)
              << "batch=" << b << ", token=" << token << ", kv_head=" << kv_head << ", dim=" << dim;
          EXPECT_NEAR(read_cache_value(cpu_value_cache_out, cache_update_offset, v_scale_data),
                      value_data[input_offset].ToFloat(), 1e-3f)
              << "batch=" << b << ", token=" << token << ", kv_head=" << kv_head << ", dim=" << dim;
        }
      }
    }
  }
}

void RunEndToEndCaseOnAvailableProviders(const EndToEndCase& c) {
  bool ran = false;

  // CUDA PagedAttention requires key_cache/value_cache outputs to alias the
  // corresponding input buffers. OpTester allocates distinct output buffers,
  // so this harness cannot satisfy the CUDA aliasing contract.
  // Keep the tests shared here and run them on WebGPU, where non-aliased
  // output buffers are explicitly supported by the kernel fallback path.

  if (auto webgpu_ep = DefaultWebGpuExecutionProvider()) {
    RunEndToEndCase(c, std::move(webgpu_ep));
    ran = true;
  }

  if (!ran) {
    GTEST_SKIP() << "No PagedAttention execution provider is available.";
  }
}

}  // namespace

TEST(PagedAttention, Cuda_AliasedCache_IOBinding) {
  if (DefaultCudaExecutionProvider() == nullptr) {
    GTEST_SKIP() << "CUDA EP not available.";
  }
  RunIoBindingCase(DefaultCudaExecutionProvider(), kCudaExecutionProvider, true);
}

TEST(PagedAttention, Cuda_AttentionMetadataShape2CompatibilityAndDispatchBounds) {
  ScopedEnvironmentVariables scoped_env_vars{
      EnvVarMap{
          {onnxruntime::contrib::attention::kDisableFlashAttention, "1"},
          {onnxruntime::contrib::attention::kDisableMemoryEfficientAttention, "1"},
          {onnxruntime::contrib::attention::kDisableDecoderAttention, "0"},
          {onnxruntime::contrib::attention::kEnableCudnnFlashAttention, "0"},
          {onnxruntime::contrib::attention::kEnableAttentionKernelDebugInfo, "1"}}};

  if (DefaultCudaExecutionProvider() == nullptr) {
    GTEST_SKIP() << "CUDA EP not available.";
  }

  IoBindingCase c;
  c.attention_metadata = {1, 256};

  testing::internal::CaptureStdout();
  RunIoBindingCase(DefaultCudaExecutionProvider(), kCudaExecutionProvider, true, false, c);
  const std::string debug_output = testing::internal::GetCapturedStdout();

  EXPECT_NE(debug_output.find("Operator=PagedAttention"), std::string::npos) << debug_output;
  EXPECT_NE(debug_output.find("SdpaKernel=DECODER_ATTENTION"), std::string::npos) << debug_output;
  EXPECT_NE(debug_output.find("NumSplits=2"), std::string::npos) << debug_output;
  EXPECT_NE(debug_output.find("GqaGroupSize=1"), std::string::npos) << debug_output;
  EXPECT_NE(debug_output.find("EffectiveKvLengthBound=256"), std::string::npos) << debug_output;
}

struct XqaHeadSize256TypeCase {
  bool bf16_query;
  bool fp8_cache;
  const char* name;
};

std::vector<XqaHeadSize256TypeCase> XqaHeadSize256TypeCases() {
  std::vector<XqaHeadSize256TypeCase> cases{
      {false, false, "FP16_INT8"},
      {true, false, "BF16_INT8"},
  };
#if defined(USE_FP8_KV_CACHE) && !defined(DISABLE_FLOAT8_TYPES)
  cases.push_back({false, true, "FP16_FP8"});
  cases.push_back({true, true, "BF16_FP8"});
#endif
  return cases;
}

class PagedAttentionXqaHeadSize256Test
    : public ::testing::TestWithParam<XqaHeadSize256TypeCase> {};

TEST_P(PagedAttentionXqaHeadSize256Test, Group6DispatchAndParity) {
  ScopedEnvironmentVariables scoped_env_vars{
      EnvVarMap{
          {onnxruntime::contrib::attention::kDisableFlashAttention, "1"},
          {onnxruntime::contrib::attention::kDisableMemoryEfficientAttention, "1"},
          {onnxruntime::contrib::attention::kDisableDecoderAttention, "0"},
          {onnxruntime::contrib::attention::kEnableAttentionKernelDebugInfo, "1"},
          {"ORT_ENABLE_XQA", "1"}}};

  if (DefaultCudaExecutionProvider() == nullptr) {
    GTEST_SKIP() << "CUDA EP not available.";
  }
  const auto& type_case = GetParam();
  const int cuda_architecture = GetCudaArchitecture();
  if (cuda_architecture < 800) {
    GTEST_SKIP() << "XQA requires compute capability 8.0 or later.";
  }
  if (type_case.fp8_cache && cuda_architecture < 890) {
    GTEST_SKIP() << "FP8 XQA requires compute capability 8.9 or later.";
  }

  auto make_case = [&](int group_size) {
    IoBindingCase c;
    c.num_heads = group_size;
    c.kv_num_heads = 1;
    c.head_size = 256;
    c.num_blocks = 2;
    c.max_num_blocks_per_seq = 1;
    c.past_seqlen = 122;
    c.int8_cache = !type_case.fp8_cache;
    c.fp8_cache = type_case.fp8_cache;
    c.bf16_query = type_case.bf16_query;
    c.irregular_layout = true;
    c.discriminating_attention = true;
    c.attention_metadata = {1, 128, 128};
    return c;
  };

  // Group 4 uses the same H256 dtype family and shared-memory geometry as group 6. If it cannot
  // dispatch XQA, this build/device lacks a runnable specialization and the fallback is expected.
  testing::internal::CaptureStdout();
  RunIoBindingCase(DefaultCudaExecutionProvider(), kCudaExecutionProvider, true, false, make_case(4));
  const std::string baseline_debug_output = testing::internal::GetCapturedStdout();
  if (baseline_debug_output.find("SdpaKernel=XQA") == std::string::npos) {
    GTEST_SKIP() << "Paged XQA H256 " << type_case.name
                 << " is not runnable in this build/device configuration.\n"
                 << baseline_debug_output;
  }

  testing::internal::CaptureStdout();
  RunIoBindingCase(DefaultCudaExecutionProvider(), kCudaExecutionProvider, true, false, make_case(6));
  const std::string debug_output = testing::internal::GetCapturedStdout();
  EXPECT_NE(debug_output.find("SdpaKernel=XQA"), std::string::npos) << debug_output;
  EXPECT_NE(debug_output.find("GqaGroupSize=6"), std::string::npos) << debug_output;
}

INSTANTIATE_TEST_SUITE_P(
    QueryAndCacheTypes,
    PagedAttentionXqaHeadSize256Test,
    ::testing::ValuesIn(XqaHeadSize256TypeCases()),
    [](const ::testing::TestParamInfo<XqaHeadSize256TypeCase>& info) {
      return info.param.name;
    });

bool IsNativeFp16HeadSize256Group6XqaRunnable() {
  IoBindingCase c;
  c.num_heads = 6;
  c.kv_num_heads = 1;
  c.head_size = 256;
  c.num_blocks = 2;
  c.max_num_blocks_per_seq = 1;
  c.past_seqlen = 122;
  c.attention_metadata = {1, 128, 128};

  testing::internal::CaptureStdout();
  RunIoBindingCase(DefaultCudaExecutionProvider(), kCudaExecutionProvider, true, false, c);
  const std::string debug_output = testing::internal::GetCapturedStdout();
  return debug_output.find("SdpaKernel=XQA") != std::string::npos;
}

// The speculative specialization asks for more shared memory than the single-token XQA kernel, so
// it can legitimately fall back on a device where plain XQA runs. Only the dtype flags pick the
// specialization, so a minimal two-token probe answers for every case built on that dtype.
bool IsSpecDecGroup6XqaRunnable(bool bf16_query, bool int8_cache, bool fp8_cache,
                                int head_size = 256, int group_size = 6) {
  IoBindingCase c;
  c.token_count = 2;
  c.cumulative_seqlens_q = {0, 2};
  c.num_heads = group_size;
  c.kv_num_heads = 1;
  c.head_size = head_size;
  c.block_size = head_size == 128 ? 128 : 256;
  c.past_seqlen = 122;
  c.bf16_query = bf16_query;
  c.int8_cache = int8_cache;
  c.fp8_cache = fp8_cache;
  c.attention_metadata = {2, 124, 124};

  testing::internal::CaptureStdout();
  RunIoBindingCase(DefaultCudaExecutionProvider(), kCudaExecutionProvider, true, false, c);
  const std::string debug_output = testing::internal::GetCapturedStdout();
  return debug_output.find("SdpaKernel=XQA") != std::string::npos;
}

TEST(PagedAttention, Cuda_NativeXqaRequiresOptIn) {
  ScopedEnvironmentVariables scoped_env_vars{
      EnvVarMap{
          {onnxruntime::contrib::attention::kDisableFlashAttention, "0"},
          {onnxruntime::contrib::attention::kDisableMemoryEfficientAttention, "0"},
          {onnxruntime::contrib::attention::kDisableDecoderAttention, "0"},
          {onnxruntime::contrib::attention::kEnableAttentionKernelDebugInfo, "1"},
          {"ORT_ENABLE_XQA", "1"},
          {"ORT_ENABLE_XQA_NATIVE_KV", "0"}}};

  if (DefaultCudaExecutionProvider() == nullptr) {
    GTEST_SKIP() << "CUDA EP not available.";
  }

  IoBindingCase c;
  c.num_heads = 6;
  c.kv_num_heads = 1;
  c.head_size = 256;
  c.num_blocks = 2;
  c.max_num_blocks_per_seq = 1;
  c.past_seqlen = 122;
  c.attention_metadata = {1, 128, 128};

  testing::internal::CaptureStdout();
  RunIoBindingCase(DefaultCudaExecutionProvider(), kCudaExecutionProvider, true, false, c);
  const std::string debug_output = testing::internal::GetCapturedStdout();
  EXPECT_EQ(debug_output.find("SdpaKernel=XQA"), std::string::npos) << debug_output;
}

TEST(PagedAttention, Cuda_XqaNativeFp16CacheHeadSize256Group6) {
  ScopedEnvironmentVariables scoped_env_vars{
      EnvVarMap{
          {onnxruntime::contrib::attention::kDisableFlashAttention, "0"},
          {onnxruntime::contrib::attention::kDisableMemoryEfficientAttention, "0"},
          {onnxruntime::contrib::attention::kDisableDecoderAttention, "0"},
          {onnxruntime::contrib::attention::kEnableAttentionKernelDebugInfo, "1"},
          {"ORT_ENABLE_XQA", "1"},
          {"ORT_ENABLE_XQA_NATIVE_KV", "1"}}};

  if (DefaultCudaExecutionProvider() == nullptr) {
    GTEST_SKIP() << "CUDA EP not available.";
  }
  if (GetCudaArchitecture() < 800) {
    GTEST_SKIP() << "XQA requires compute capability 8.0 or later.";
  }
  if (!IsNativeFp16HeadSize256Group6XqaRunnable()) {
    GTEST_SKIP() << "Native FP16 paged XQA H256/group6 is not runnable in this build/device configuration.";
  }

  OrtCUDAProviderOptionsV2 provider_options{};
  provider_options.do_copy_in_default_stream = true;
  provider_options.use_tf32 = false;
  provider_options.enable_cuda_graph = true;

  IoBindingCase c;
  c.batch_size = 2;
  c.num_heads = 6;
  c.kv_num_heads = 1;
  c.head_size = 256;
  c.num_blocks = 32;
  c.max_num_blocks_per_seq = 8;
  c.past_seqlen = 2047;
  c.enable_cuda_graph = true;
  c.irregular_layout = true;
  c.discriminating_attention = true;
  c.replay_past_seqlens = {{1024, 1536}, {1536, 2047}, {2047, 1024}};
  c.block_table = {7, 2, 11, 4, 15, 0, 9, 6,
                   23, 18, 27, 20, 31, 16, 25, 22};
  c.attention_metadata = {1, 2048, 1025};

  testing::internal::CaptureStdout();
  RunIoBindingCase(CudaExecutionProviderWithOptions(&provider_options),
                   kCudaExecutionProvider, true, false, c);
  const std::string debug_output = testing::internal::GetCapturedStdout();

  const std::string xqa_backend = "SdpaKernel=XQA";
  const size_t first_xqa = debug_output.find(xqa_backend);
  const size_t second_xqa =
      first_xqa == std::string::npos ? std::string::npos : debug_output.find(xqa_backend, first_xqa + 1);
  EXPECT_NE(first_xqa, std::string::npos) << debug_output;
  EXPECT_NE(second_xqa, std::string::npos) << debug_output;
  EXPECT_NE(debug_output.find("GqaGroupSize=6"), std::string::npos) << debug_output;
}

TEST(PagedAttention, Cuda_XqaNativeFp16CacheSplitReduction) {
  ScopedEnvironmentVariables scoped_env_vars{
      EnvVarMap{
          {onnxruntime::contrib::attention::kDisableFlashAttention, "0"},
          {onnxruntime::contrib::attention::kDisableMemoryEfficientAttention, "0"},
          {onnxruntime::contrib::attention::kDisableDecoderAttention, "0"},
          {onnxruntime::contrib::attention::kEnableAttentionKernelDebugInfo, "1"},
          {"ORT_ENABLE_XQA", "1"},
          {"ORT_ENABLE_XQA_NATIVE_KV", "1"}}};

  if (DefaultCudaExecutionProvider() == nullptr) {
    GTEST_SKIP() << "CUDA EP not available.";
  }
  if (GetCudaArchitecture() < 800) {
    GTEST_SKIP() << "XQA requires compute capability 8.0 or later.";
  }
  if (!IsNativeFp16HeadSize256Group6XqaRunnable()) {
    GTEST_SKIP() << "Native FP16 paged XQA H256/group6 is not runnable in this build/device configuration.";
  }

  IoBindingCase c;
  c.num_heads = 6;
  c.kv_num_heads = 1;
  c.head_size = 256;
  c.num_blocks = 16;
  c.max_num_blocks_per_seq = 8;
  c.past_seqlen = 2047;
  c.split_sensitive_values = true;
  c.attention_metadata = {1, 2048, 2048};

  testing::internal::CaptureStdout();
  RunIoBindingCase(DefaultCudaExecutionProvider(), kCudaExecutionProvider, true, false, c);
  const std::string debug_output = testing::internal::GetCapturedStdout();
  EXPECT_NE(debug_output.find("SdpaKernel=XQA"), std::string::npos) << debug_output;
}

TEST(PagedAttention, Cuda_XqaNativeFp16CacheFallsBackWithoutMetadata) {
  ScopedEnvironmentVariables scoped_env_vars{
      EnvVarMap{
          {onnxruntime::contrib::attention::kDisableFlashAttention, "0"},
          {onnxruntime::contrib::attention::kDisableMemoryEfficientAttention, "0"},
          {onnxruntime::contrib::attention::kDisableDecoderAttention, "0"},
          {onnxruntime::contrib::attention::kEnableAttentionKernelDebugInfo, "1"},
          {"ORT_ENABLE_XQA_NATIVE_KV", "1"}}};

  if (DefaultCudaExecutionProvider() == nullptr) {
    GTEST_SKIP() << "CUDA EP not available.";
  }
  IoBindingCase c;
  c.num_heads = 6;
  c.kv_num_heads = 1;
  c.head_size = 256;
  c.num_blocks = 16;
  c.max_num_blocks_per_seq = 8;
  c.past_seqlen = 2047;

  testing::internal::CaptureStdout();
  RunIoBindingCase(DefaultCudaExecutionProvider(), kCudaExecutionProvider, true, false, c);
  const std::string debug_output = testing::internal::GetCapturedStdout();
  EXPECT_EQ(debug_output.find("SdpaKernel=XQA"), std::string::npos) << debug_output;
  EXPECT_TRUE(debug_output.find("SdpaKernel=FLASH_ATTENTION") != std::string::npos ||
              debug_output.find("SdpaKernel=DECODER_ATTENTION") != std::string::npos)
      << debug_output;
}

TEST(PagedAttention, Cuda_XqaNativeFp16CacheMultiTokenBoundFallsBack) {
  ScopedEnvironmentVariables scoped_env_vars{
      EnvVarMap{
          {onnxruntime::contrib::attention::kDisableFlashAttention, "0"},
          {onnxruntime::contrib::attention::kDisableMemoryEfficientAttention, "0"},
          {onnxruntime::contrib::attention::kDisableDecoderAttention, "0"},
          {onnxruntime::contrib::attention::kEnableAttentionKernelDebugInfo, "1"},
          {"ORT_ENABLE_XQA_NATIVE_KV", "1"}}};

  if (DefaultCudaExecutionProvider() == nullptr) {
    GTEST_SKIP() << "CUDA EP not available.";
  }
  IoBindingCase c;
  c.batch_size = 2;
  c.token_count = 9;
  c.cumulative_seqlens_q = {0, 9, 9};
  c.num_heads = 6;
  c.kv_num_heads = 1;
  c.head_size = 256;
  c.num_blocks = 32;
  c.max_num_blocks_per_seq = 8;
  c.past_seqlen = 2039;
  c.attention_metadata = {9, 2048, 2048};

  testing::internal::CaptureStdout();
  RunIoBindingCase(DefaultCudaExecutionProvider(), kCudaExecutionProvider, true, false, c);
  const std::string debug_output = testing::internal::GetCapturedStdout();
  EXPECT_EQ(debug_output.find("SdpaKernel=XQA"), std::string::npos) << debug_output;
  EXPECT_TRUE(debug_output.find("SdpaKernel=FLASH_ATTENTION") != std::string::npos ||
              debug_output.find("SdpaKernel=EFFICIENT_ATTENTION") != std::string::npos ||
              debug_output.find("SdpaKernel=DECODER_ATTENTION") != std::string::npos)
      << debug_output;
}

TEST(PagedAttention, Cuda_XqaSpecDecNativeFp16CacheHeadSize256Group6) {
  ScopedEnvironmentVariables scoped_env_vars{
      EnvVarMap{
          {onnxruntime::contrib::attention::kDisableFlashAttention, "0"},
          {onnxruntime::contrib::attention::kDisableMemoryEfficientAttention, "0"},
          {onnxruntime::contrib::attention::kDisableDecoderAttention, "0"},
          {onnxruntime::contrib::attention::kEnableAttentionKernelDebugInfo, "1"},
          {"ORT_ENABLE_XQA", "1"},
          {"ORT_ENABLE_XQA_NATIVE_KV", "1"}}};

  if (DefaultCudaExecutionProvider() == nullptr) {
    GTEST_SKIP() << "CUDA EP not available.";
  }
  if (GetCudaArchitecture() < 800) {
    GTEST_SKIP() << "Speculative XQA requires compute capability 8.0 or later.";
  }

  IoBindingCase c;
  c.batch_size = 8;
  c.token_count = 7;
  c.cumulative_seqlens_q = {0, 0, 0, 0, 0, 0, 0, 0, 7};
  c.num_heads = 6;
  c.kv_num_heads = 1;
  c.head_size = 256;
  c.num_blocks = 8;
  c.past_seqlen = 249;
  c.irregular_layout = true;
  c.discriminating_attention = true;
  c.attention_metadata = {7, 256, 256};

  const bool xqa_runnable = IsSpecDecGroup6XqaRunnable(false, false, false);

  testing::internal::CaptureStdout();
  RunIoBindingCase(DefaultCudaExecutionProvider(), kCudaExecutionProvider, true, false, c);
  const std::string debug_output = testing::internal::GetCapturedStdout();
  if (!xqa_runnable) {
    GTEST_SKIP() << "Speculative paged XQA H256/group6 (native FP16) is not runnable in this "
                    "build/device configuration; output parity was still checked.";
  }
  EXPECT_NE(debug_output.find("SdpaKernel=XQA"), std::string::npos) << debug_output;
  EXPECT_NE(debug_output.find("GqaGroupSize=6"), std::string::npos) << debug_output;
}

TEST(PagedAttention, Cuda_XqaSpecDecNativeBf16CacheHeadSize256Group6) {
  ScopedEnvironmentVariables scoped_env_vars{
      EnvVarMap{
          {onnxruntime::contrib::attention::kDisableFlashAttention, "0"},
          {onnxruntime::contrib::attention::kDisableMemoryEfficientAttention, "0"},
          {onnxruntime::contrib::attention::kDisableDecoderAttention, "0"},
          {onnxruntime::contrib::attention::kEnableAttentionKernelDebugInfo, "1"},
          {"ORT_ENABLE_XQA", "1"},
          {"ORT_ENABLE_XQA_NATIVE_KV", "1"}}};

  if (DefaultCudaExecutionProvider() == nullptr) {
    GTEST_SKIP() << "CUDA EP not available.";
  }
  if (GetCudaArchitecture() < 800) {
    GTEST_SKIP() << "Speculative XQA requires compute capability 8.0 or later.";
  }

  OrtCUDAProviderOptionsV2 provider_options{};
  provider_options.do_copy_in_default_stream = true;
  provider_options.use_tf32 = false;
  provider_options.enable_cuda_graph = true;

  IoBindingCase c;
  c.token_count = 7;
  c.cumulative_seqlens_q = {0, 7};
  c.num_heads = 6;
  c.kv_num_heads = 1;
  c.head_size = 256;
  c.past_seqlen = 249;
  c.bf16_query = true;
  c.enable_cuda_graph = true;
  c.irregular_layout = true;
  c.discriminating_attention = true;
  c.replay_past_seqlens = {{122}, {249}, {122}};
  c.attention_metadata = {7, 256, 256};

  const bool xqa_runnable = IsSpecDecGroup6XqaRunnable(true, false, false);

  testing::internal::CaptureStdout();
  RunIoBindingCase(CudaExecutionProviderWithOptions(&provider_options),
                   kCudaExecutionProvider, true, false, c);
  const std::string debug_output = testing::internal::GetCapturedStdout();
  if (!xqa_runnable) {
    // XQA promotion is speculative for a native cache, so a failed probe has to restore paged
    // Flash rather than leave a BF16 step on the portable scalar paged-decode fallback.
    EXPECT_NE(debug_output.find("SdpaKernel=FLASH_ATTENTION"), std::string::npos) << debug_output;
    GTEST_SKIP() << "Speculative paged XQA H256/group6 (native BF16) is not runnable in this "
                    "build/device configuration; output parity and the Flash fallback were still checked.";
  }
  EXPECT_NE(debug_output.find("SdpaKernel=XQA"), std::string::npos) << debug_output;
  EXPECT_NE(debug_output.find("GqaGroupSize=6"), std::string::npos) << debug_output;
}

TEST(PagedAttention, Cuda_XqaSpecDecInt8CacheHeadSize256Group6) {
  ScopedEnvironmentVariables scoped_env_vars{
      EnvVarMap{
          {onnxruntime::contrib::attention::kDisableFlashAttention, "0"},
          {onnxruntime::contrib::attention::kDisableMemoryEfficientAttention, "0"},
          {onnxruntime::contrib::attention::kDisableDecoderAttention, "0"},
          {onnxruntime::contrib::attention::kEnableAttentionKernelDebugInfo, "1"},
          {"ORT_ENABLE_XQA", "1"}}};

  if (DefaultCudaExecutionProvider() == nullptr) {
    GTEST_SKIP() << "CUDA EP not available.";
  }
  if (GetCudaArchitecture() < 800) {
    GTEST_SKIP() << "Speculative XQA requires compute capability 8.0 or later.";
  }

  IoBindingCase c;
  c.batch_size = 8;
  c.token_count = 7;
  c.cumulative_seqlens_q = {0, 0, 0, 0, 0, 0, 0, 0, 7};
  c.num_heads = 6;
  c.kv_num_heads = 1;
  c.head_size = 256;
  c.num_blocks = 8;
  c.past_seqlen = 249;
  c.int8_cache = true;
  c.per_channel_scales = true;
  c.irregular_layout = true;
  c.discriminating_attention = true;
  c.attention_metadata = {7, 256, 256};

  const bool xqa_runnable = IsSpecDecGroup6XqaRunnable(false, true, false);

  testing::internal::CaptureStdout();
  RunIoBindingCase(DefaultCudaExecutionProvider(), kCudaExecutionProvider, true, false, c);
  const std::string debug_output = testing::internal::GetCapturedStdout();
  if (!xqa_runnable) {
    GTEST_SKIP() << "Speculative paged XQA H256/group6 (INT8 cache) is not runnable in this "
                    "build/device configuration; output parity was still checked.";
  }
  EXPECT_NE(debug_output.find("SdpaKernel=XQA"), std::string::npos) << debug_output;
  EXPECT_NE(debug_output.find("GqaGroupSize=6"), std::string::npos) << debug_output;
}

TEST(PagedAttention, Cuda_XqaSpecDecInt8CacheHeadSize256Group6NonCausal) {
  ScopedEnvironmentVariables scoped_env_vars{
      EnvVarMap{
          {onnxruntime::contrib::attention::kDisableFlashAttention, "0"},
          {onnxruntime::contrib::attention::kDisableMemoryEfficientAttention, "0"},
          {onnxruntime::contrib::attention::kDisableDecoderAttention, "0"},
          {onnxruntime::contrib::attention::kEnableAttentionKernelDebugInfo, "1"},
          {"ORT_ENABLE_XQA", "1"}}};

  if (DefaultCudaExecutionProvider() == nullptr) {
    GTEST_SKIP() << "CUDA EP not available.";
  }
  if (GetCudaArchitecture() < 800) {
    GTEST_SKIP() << "Speculative XQA requires compute capability 8.0 or later.";
  }

  IoBindingCase c;
  c.token_count = 7;
  c.cumulative_seqlens_q = {0, 7};
  c.num_heads = 6;
  c.kv_num_heads = 1;
  c.head_size = 256;
  c.past_seqlen = 249;
  c.local_window_size = 64;
  c.is_causal = false;
  c.int8_cache = true;
  c.irregular_layout = true;
  c.discriminating_attention = true;
  c.attention_metadata = {7, 256, 256};

  const bool xqa_runnable = IsSpecDecGroup6XqaRunnable(false, true, false);

  testing::internal::CaptureStdout();
  RunIoBindingCase(DefaultCudaExecutionProvider(), kCudaExecutionProvider, true, false, c);
  const std::string debug_output = testing::internal::GetCapturedStdout();
  if (!xqa_runnable) {
    GTEST_SKIP() << "Speculative paged XQA H256/group6 (INT8 cache) is not runnable in this "
                    "build/device configuration; fallback output parity was still checked.";
  }
  EXPECT_NE(debug_output.find("SdpaKernel=XQA"), std::string::npos) << debug_output;
  EXPECT_NE(debug_output.find("GqaGroupSize=6"), std::string::npos) << debug_output;
}

class PagedAttentionXqaSpecDecH128Int8Test
    : public ::testing::TestWithParam<int> {};

TEST_P(PagedAttentionXqaSpecDecH128Int8Test, FragmentedUnevenCausalLocalWindow) {
  ScopedEnvironmentVariables scoped_env_vars{
      EnvVarMap{
          {onnxruntime::contrib::attention::kDisableFlashAttention, "0"},
          {onnxruntime::contrib::attention::kDisableMemoryEfficientAttention, "0"},
          {onnxruntime::contrib::attention::kDisableDecoderAttention, "0"},
          {onnxruntime::contrib::attention::kEnableAttentionKernelDebugInfo, "1"},
          {"ORT_ENABLE_XQA", "1"}}};

  if (DefaultCudaExecutionProvider() == nullptr) {
    GTEST_SKIP() << "CUDA EP not available.";
  }
  if (GetCudaArchitecture() < 800) {
    GTEST_SKIP() << "Speculative XQA requires compute capability 8.0 or later.";
  }

  const int query_width = GetParam();
  IoBindingCase c;
  c.batch_size = 3;
  c.token_count = query_width + 1;
  c.cumulative_seqlens_q = {0, 0, query_width, query_width + 1};
  c.num_heads = 6;
  c.kv_num_heads = 1;
  c.head_size = 128;
  c.block_size = 128;
  c.num_blocks = 16;
  c.max_num_blocks_per_seq = 4;
  c.past_seqlens = {125, 257, 381};
  c.local_window_size = 64;
  c.int8_cache = true;
  c.irregular_layout = true;
  c.discriminating_attention = true;
  c.block_table = {7, 2, 11, 4,
                   15, 0, 9, 6,
                   3, 14, 1, 10};
  c.attention_metadata = {query_width, 382, 382};

  const bool xqa_runnable = IsSpecDecGroup6XqaRunnable(false, true, false, 128);

  testing::internal::CaptureStdout();
  RunIoBindingCase(DefaultCudaExecutionProvider(), kCudaExecutionProvider, true, false, c);
  const std::string debug_output = testing::internal::GetCapturedStdout();
  if (!xqa_runnable) {
    GTEST_SKIP() << "Speculative paged XQA H128/group6 (INT8 cache) is not runnable in this "
                    "build/device configuration; fallback output parity was still checked.";
  }
  EXPECT_NE(debug_output.find("SdpaKernel=XQA"), std::string::npos) << debug_output;
  EXPECT_NE(debug_output.find("GqaGroupSize=6"), std::string::npos) << debug_output;
}

INSTANTIATE_TEST_SUITE_P(
    QueryWidths2Through8,
    PagedAttentionXqaSpecDecH128Int8Test,
    ::testing::Values(2, 3, 4, 5, 6, 7, 8));

class PagedAttentionXqaSpecDecH256Bf16Int8Group16Test
    : public ::testing::TestWithParam<int> {};

TEST_P(PagedAttentionXqaSpecDecH256Bf16Int8Group16Test, FragmentedUnevenCausalLocalWindow) {
  ScopedEnvironmentVariables scoped_env_vars{
      EnvVarMap{
          {onnxruntime::contrib::attention::kDisableFlashAttention, "0"},
          {onnxruntime::contrib::attention::kDisableMemoryEfficientAttention, "0"},
          {onnxruntime::contrib::attention::kDisableDecoderAttention, "0"},
          {onnxruntime::contrib::attention::kEnableAttentionKernelDebugInfo, "1"},
          {"ORT_ENABLE_XQA", "1"}}};

  if (DefaultCudaExecutionProvider() == nullptr) {
    GTEST_SKIP() << "CUDA EP not available.";
  }
  if (GetCudaArchitecture() < 800) {
    GTEST_SKIP() << "Speculative XQA requires compute capability 8.0 or later.";
  }

  const int query_width = GetParam();
  IoBindingCase c;
  c.batch_size = 3;
  c.token_count = query_width + 1;
  c.cumulative_seqlens_q = {0, 0, query_width, query_width + 1};
  c.num_heads = 16;
  c.kv_num_heads = 1;
  c.head_size = 256;
  c.block_size = 128;
  c.num_blocks = 16;
  c.max_num_blocks_per_seq = 4;
  c.past_seqlens = {125, 257, 381};
  c.local_window_size = 64;
  c.bf16_query = true;
  c.int8_cache = true;
  c.per_channel_scales = true;
  c.irregular_layout = true;
  c.discriminating_attention = true;
  c.block_table = {7, 2, 11, 4,
                   15, 0, 9, 6,
                   3, 14, 1, 10};
  c.attention_metadata = {query_width, 382, 382};

  const bool xqa_runnable = IsSpecDecGroup6XqaRunnable(true, true, false, 256, 16);

  testing::internal::CaptureStdout();
  RunIoBindingCase(DefaultCudaExecutionProvider(), kCudaExecutionProvider, true, false, c);
  const std::string debug_output = testing::internal::GetCapturedStdout();
  if (!xqa_runnable) {
    GTEST_SKIP() << "Speculative paged XQA H256/group16 (BF16 query, INT8 cache) is not runnable "
                    "in this build/device configuration; fallback output parity was still checked.";
  }
  EXPECT_NE(debug_output.find("SdpaKernel=XQA"), std::string::npos) << debug_output;
  EXPECT_NE(debug_output.find("GqaGroupSize=16"), std::string::npos) << debug_output;
}

INSTANTIATE_TEST_SUITE_P(
    QueryWidths2Through8,
    PagedAttentionXqaSpecDecH256Bf16Int8Group16Test,
    ::testing::Values(2, 3, 4, 5, 6, 7, 8));

// The H128 BF16-query / INT8-cache specialization also covers group size 16 (32 query / 2 KV heads, as in Muse
// Glimmer), with per-channel K/V scales folded into the query and output.
class PagedAttentionXqaSpecDecH128Bf16Int8Group16Test
    : public ::testing::TestWithParam<int> {};

TEST_P(PagedAttentionXqaSpecDecH128Bf16Int8Group16Test, FragmentedUnevenCausalLocalWindow) {
  ScopedEnvironmentVariables scoped_env_vars{
      EnvVarMap{
          {onnxruntime::contrib::attention::kDisableFlashAttention, "0"},
          {onnxruntime::contrib::attention::kDisableMemoryEfficientAttention, "0"},
          {onnxruntime::contrib::attention::kDisableDecoderAttention, "0"},
          {onnxruntime::contrib::attention::kEnableAttentionKernelDebugInfo, "1"},
          {"ORT_ENABLE_XQA", "1"},
          // The split-KV GQA kernel would otherwise take this shape (see PagedAttentionGqaDecodeH128Bf16Int8Test).
          {"ORT_PAGED_GQA_DECODE", "0"}}};

  if (DefaultCudaExecutionProvider() == nullptr) {
    GTEST_SKIP() << "CUDA EP not available.";
  }
  if (GetCudaArchitecture() < 800) {
    GTEST_SKIP() << "Speculative XQA requires compute capability 8.0 or later.";
  }

  const int query_width = GetParam();
  IoBindingCase c;
  c.batch_size = 3;
  c.token_count = query_width + 1;
  c.cumulative_seqlens_q = {0, 0, query_width, query_width + 1};
  c.num_heads = 32;
  c.kv_num_heads = 2;
  c.head_size = 128;
  c.block_size = 128;
  c.num_blocks = 16;
  c.max_num_blocks_per_seq = 4;
  c.past_seqlens = {125, 257, 381};
  c.local_window_size = 64;
  c.bf16_query = true;
  c.int8_cache = true;
  c.per_channel_scales = true;
  c.irregular_layout = true;
  c.discriminating_attention = true;
  c.block_table = {7, 2, 11, 4,
                   15, 0, 9, 6,
                   3, 14, 1, 10};
  c.attention_metadata = {query_width, 382, 382};

  const bool xqa_runnable = IsSpecDecGroup6XqaRunnable(true, true, false, 128, 16);

  testing::internal::CaptureStdout();
  RunIoBindingCase(DefaultCudaExecutionProvider(), kCudaExecutionProvider, true, false, c);
  const std::string debug_output = testing::internal::GetCapturedStdout();
  if (!xqa_runnable) {
    GTEST_SKIP() << "Speculative paged XQA H128/group16 (BF16 query, INT8 cache) is not runnable "
                    "in this build/device configuration; fallback output parity was still checked.";
  }
  EXPECT_NE(debug_output.find("SdpaKernel=XQA"), std::string::npos) << debug_output;
  EXPECT_NE(debug_output.find("GqaGroupSize=16"), std::string::npos) << debug_output;
}

INSTANTIATE_TEST_SUITE_P(
    QueryWidths2Through16,
    PagedAttentionXqaSpecDecH128Bf16Int8Group16Test,
    ::testing::Values(2, 3, 4, 5, 6, 7, 8, 9, 12, 15, 16));

// Runs `c` on the split-KV GQA backend and checks which of its kernels served the step. The SM 9.0 wgmma kernel takes
// global multi-token steps of group 16 from a KV capacity of `wgmma_min_kv`; -1 disables it.
static void RunGqaDecodeCase(const IoBindingCase& c, const char* wgmma_min_kv, bool expect_wgmma) {
  ScopedEnvironmentVariables scoped_env_vars{
      EnvVarMap{
          {onnxruntime::contrib::attention::kDisableFlashAttention, "0"},
          {onnxruntime::contrib::attention::kDisableMemoryEfficientAttention, "0"},
          {onnxruntime::contrib::attention::kDisableDecoderAttention, "0"},
          {onnxruntime::contrib::attention::kEnableAttentionKernelDebugInfo, "1"},
          {"ORT_ENABLE_XQA", "1"},
          {"ORT_PAGED_GQA_DECODE", "1"},
          {"ORT_PAGED_GQA_WGMMA_MIN_KV", wgmma_min_kv}}};

  if (DefaultCudaExecutionProvider() == nullptr) {
    GTEST_SKIP() << "CUDA EP not available.";
  }
  if (GetCudaArchitecture() < 800) {
    GTEST_SKIP() << "The GQA decode kernel requires compute capability 8.0 or later.";
  }
  if (expect_wgmma && GetCudaArchitecture() != 900) {
    GTEST_SKIP() << "The wgmma kernel runs on compute capability 9.0.";
  }

  testing::internal::CaptureStdout();
  RunIoBindingCase(DefaultCudaExecutionProvider(), kCudaExecutionProvider, true, false, c);
  const std::string debug_output = testing::internal::GetCapturedStdout();
  EXPECT_NE(debug_output.find("SdpaKernel=GQA_TC_DECODE"), std::string::npos) << debug_output;
  if (expect_wgmma && debug_output.find("GqaMma=mma.sync-only") != std::string::npos) {
    GTEST_SKIP() << "Built without the wgmma kernel; the output of the mma.sync kernel was still checked.";
  }
  EXPECT_EQ(debug_output.find("GqaMma=wgmma") != std::string::npos, expect_wgmma) << debug_output;
}

// The split-KV tensor-core GQA kernel (paged_gqa_decode.cu) serves BF16-query / INT8-cache decode and causal
// speculative verification with a 16-row query group per KV head (group 8 or 16, head size 128, PER_CHANNEL scales).
// Parameters: (query width of the multi-token request, query heads, local window). Width 1 is plain decode (one
// token per request); the first request of every case contributes no token.
class PagedAttentionGqaDecodeH128Bf16Int8Test
    : public ::testing::TestWithParam<std::tuple<int, int, int, bool>> {};

TEST_P(PagedAttentionGqaDecodeH128Bf16Int8Test, FragmentedUnevenCausal) {
  const auto [query_width, num_heads, local_window, wgmma] = GetParam();
  IoBindingCase c;
  c.batch_size = 3;
  if (query_width == 1) {
    c.token_count = 3;
    c.cumulative_seqlens_q = {0, 1, 2, 3};
  } else {
    c.token_count = query_width + 1;
    c.cumulative_seqlens_q = {0, 0, query_width, query_width + 1};
  }
  c.num_heads = num_heads;
  c.kv_num_heads = 2;
  c.head_size = 128;
  c.block_size = 128;
  c.num_blocks = 16;
  c.max_num_blocks_per_seq = 4;
  c.past_seqlens = {125, 257, 381};
  c.local_window_size = local_window;
  c.bf16_query = true;
  c.int8_cache = true;
  c.per_channel_scales = true;
  c.irregular_layout = true;
  c.discriminating_attention = true;
  c.block_table = {7, 2, 11, 4,
                   15, 0, 9, 6,
                   3, 14, 1, 10};
  c.attention_metadata = {query_width, 382, 382};

  RunGqaDecodeCase(c, wgmma ? "0" : "-1", wgmma);
}

INSTANTIATE_TEST_SUITE_P(
    QueryWidths1Through16,
    PagedAttentionGqaDecodeH128Bf16Int8Test,
    ::testing::Combine(::testing::Values(1, 2, 3, 8, 9, 15, 16), ::testing::Values(16, 32),
                       ::testing::Values(-1, 64), ::testing::Values(false)));

INSTANTIATE_TEST_SUITE_P(
    Sm90WgmmaQueryWidths,
    PagedAttentionGqaDecodeH128Bf16Int8Test,
    ::testing::Combine(::testing::Values(2, 3, 8, 9, 15, 16), ::testing::Values(32), ::testing::Values(-1),
                       ::testing::Values(true)));

// Tree speculative verification on the split-KV GQA kernel: each token of the tree request attends to the cache, its
// ancestors and itself, and a sliding window ends at its logical position past + depth. The single-token request is
// linear (-2). Parameters: (tree width, query heads, local window, skip_input_sanitizer, SM 9.0 wgmma kernel).
class PagedAttentionGqaDecodeTreeH128Bf16Int8Test
    : public ::testing::TestWithParam<std::tuple<int, int, int, bool, bool>> {};

// An irregular tree in topological order: the root's first child chain, siblings at several depths, and late branches
// off shallow nodes, so slot order and depth order differ.
static std::vector<int32_t> IrregularTreeParents(int width) {
  static constexpr int32_t kParents[16] = {-1, 0, 1, 0, 2, 3, 1, 4, 4, 6, 0, 7, 9, 2, 11, 12};
  return std::vector<int32_t>(kParents, kParents + width);
}

TEST_P(PagedAttentionGqaDecodeTreeH128Bf16Int8Test, FragmentedUnevenCausal) {
  const auto [tree_width, num_heads, local_window, skip_sanitizer, wgmma] = GetParam();
  IoBindingCase c;
  c.batch_size = 3;
  c.token_count = tree_width + 1;
  c.cumulative_seqlens_q = {0, 0, tree_width, tree_width + 1};
  c.num_heads = num_heads;
  c.kv_num_heads = 2;
  c.head_size = 128;
  c.block_size = 128;
  c.num_blocks = 16;
  c.max_num_blocks_per_seq = 4;
  c.past_seqlens = {125, 257, 381};
  c.local_window_size = local_window;
  c.bf16_query = true;
  c.int8_cache = true;
  c.per_channel_scales = true;
  c.irregular_layout = true;
  c.discriminating_attention = true;
  c.block_table = {7, 2, 11, 4,
                   15, 0, 9, 6,
                   3, 14, 1, 10};
  c.attention_metadata = {tree_width, 382, 382};
  std::vector<int32_t> parents = IrregularTreeParents(tree_width);
  parents.push_back(-2);
  c.replay_tree_parent_ids = {parents};
  if (skip_sanitizer) {
    c.skip_input_sanitizer = "1";
  }

  RunGqaDecodeCase(c, wgmma ? "0" : "-1", wgmma);
}

INSTANTIATE_TEST_SUITE_P(
    TreeWidths2Through16,
    PagedAttentionGqaDecodeTreeH128Bf16Int8Test,
    ::testing::Combine(::testing::Values(2, 5, 8, 9, 16), ::testing::Values(16, 32), ::testing::Values(-1, 64),
                       ::testing::Bool(), ::testing::Values(false)));

INSTANTIATE_TEST_SUITE_P(
    Sm90WgmmaTreeWidths,
    PagedAttentionGqaDecodeTreeH128Bf16Int8Test,
    ::testing::Combine(::testing::Values(2, 5, 8, 9, 16), ::testing::Values(32), ::testing::Values(-1),
                       ::testing::Bool(), ::testing::Values(true)));

// Windows shorter than the tree is deep: ancestors outside the window can still be stored inside its slot range.
INSTANTIATE_TEST_SUITE_P(
    WindowShorterThanTreeDepth,
    PagedAttentionGqaDecodeTreeH128Bf16Int8Test,
    ::testing::Combine(::testing::Values(16), ::testing::Values(16, 32), ::testing::Values(2, 3),
                       ::testing::Values(false), ::testing::Values(false)));

// Both kernels of the backend on linear and tree steps. Parameters: (tree, SM 9.0 wgmma kernel).
class PagedAttentionGqaDecodeKernelsTest : public ::testing::TestWithParam<std::tuple<bool, bool>> {
 protected:
  static IoBindingCase MakeCase(int tokens, bool tree) {
    IoBindingCase c;
    c.token_count = tokens;
    c.cumulative_seqlens_q = {0, tokens};
    c.num_heads = 16;
    c.kv_num_heads = 1;
    c.head_size = 128;
    c.block_size = 128;
    c.bf16_query = true;
    c.int8_cache = true;
    c.per_channel_scales = true;
    if (tree) {
      c.replay_tree_parent_ids = {IrregularTreeParents(tokens)};
    }
    return c;
  }
};

// With a negative scale, a masked score must not turn into the largest one.
TEST_P(PagedAttentionGqaDecodeKernelsTest, NegativeScaleKeepsMaskedKeysMasked) {
  const auto [tree, wgmma] = GetParam();
  IoBindingCase c = MakeCase(9, tree);
  c.scale = -1.0f / std::sqrt(128.0f);
  c.num_blocks = 4;
  c.max_num_blocks_per_seq = 4;
  c.past_seqlens = {257};
  c.irregular_layout = true;
  c.discriminating_attention = true;
  c.block_table = {2, 0, 3, 1};
  c.attention_metadata = {9, 266, 266};
  RunGqaDecodeCase(c, wgmma ? "0" : "-1", wgmma);
}

// 130 tiles of 128 keys: on an H200 the wgmma kernel takes 44 splits of about three tiles, so a split carries its softmax
// across tiles and the merge, which loads 16 splits at once, rescales what it has across rounds.
TEST_P(PagedAttentionGqaDecodeKernelsTest, LongCacheWithRisingScores) {
  constexpr int kBlocks = 130;
  const auto [tree, wgmma] = GetParam();
  IoBindingCase c = MakeCase(9, tree);
  c.num_blocks = kBlocks;
  c.max_num_blocks_per_seq = kBlocks;
  c.past_seqlens = {129 * 128 - 5};  // the step crosses a tile
  c.rising_scores = true;
  for (int i = 0; i < kBlocks; ++i) c.block_table.push_back(i * 37 % kBlocks);
  c.attention_metadata = {9, 129 * 128 + 4, 129 * 128 + 4};
  RunGqaDecodeCase(c, wgmma ? "0" : "-1", wgmma);
}

INSTANTIATE_TEST_SUITE_P(LinearAndTree, PagedAttentionGqaDecodeKernelsTest,
                         ::testing::Combine(::testing::Bool(), ::testing::Bool()));

// One token per request gives the wgmma kernel no keys to share, whatever the batch size.
TEST(PagedAttention, GqaDecodeOfSeveralRequestsKeepsMmaSyncKernel) {
  IoBindingCase c;
  c.batch_size = 3;
  c.token_count = 3;
  c.cumulative_seqlens_q = {0, 1, 2, 3};
  c.num_heads = 32;
  c.kv_num_heads = 2;
  c.head_size = 128;
  c.block_size = 128;
  c.num_blocks = 16;
  c.max_num_blocks_per_seq = 4;
  c.past_seqlens = {125, 257, 381};
  c.bf16_query = true;
  c.int8_cache = true;
  c.per_channel_scales = true;
  c.irregular_layout = true;
  c.discriminating_attention = true;
  c.block_table = {7, 2, 11, 4,
                   15, 0, 9, 6,
                   3, 14, 1, 10};
  c.attention_metadata = {1, 382, 382};
  RunGqaDecodeCase(c, /*wgmma_min_kv=*/"0", /*expect_wgmma=*/false);
}

#if defined(USE_CUDA) && !defined(USE_CUDA_MINIMAL)
TEST(PagedAttention, GqaDecodePlanBoundsPartialScratchForLargeCapacity) {
  const auto plan = onnxruntime::contrib::cuda::PlanPagedGqaDecode(
      16, 16, 1, 128, 1 << 20, 0, false, 90, 132, 0);
  const size_t scratch_bytes =
      onnxruntime::contrib::cuda::PagedGqaDecodePartialOutBytes(16, 1, plan.num_splits) +
      onnxruntime::contrib::cuda::PagedGqaDecodePartialMlBytes(16, 1, plan.num_splits);
  EXPECT_LE(scratch_bytes, onnxruntime::contrib::cuda::kPagedGqaDecodePartialScratchBudgetBytes);
}
#endif

// A graph captured on one tree step replays every later step with a new tree, a chain, or a malformed tree (NaN rows,
// no K/V stored) on the GQA kernel: the backend is chosen from the shapes, not from the parent values.
TEST(PagedAttention, CudaGraphReplayFollowsTreeParentIdsOnGqaDecodeKernel) {
  ScopedEnvironmentVariables scoped_env_vars{
      EnvVarMap{
          {onnxruntime::contrib::attention::kDisableFlashAttention, "0"},
          {onnxruntime::contrib::attention::kDisableMemoryEfficientAttention, "0"},
          {onnxruntime::contrib::attention::kDisableDecoderAttention, "0"},
          {onnxruntime::contrib::attention::kEnableAttentionKernelDebugInfo, "1"},
          {"ORT_ENABLE_XQA", "1"},
          {"ORT_PAGED_GQA_DECODE", "1"}}};

  if (DefaultCudaExecutionProvider() == nullptr) {
    GTEST_SKIP() << "CUDA EP not available.";
  }
  if (GetCudaArchitecture() < 800) {
    GTEST_SKIP() << "The GQA decode kernel requires compute capability 8.0 or later.";
  }

  OrtCUDAProviderOptionsV2 provider_options{};
  provider_options.enable_cuda_graph = true;

  IoBindingCase c;
  c.batch_size = 2;
  c.token_count = 12;
  c.cumulative_seqlens_q = {0, 11, 12};
  c.num_heads = 32;
  c.kv_num_heads = 2;
  c.head_size = 128;
  c.block_size = 128;
  c.num_blocks = 8;
  c.max_num_blocks_per_seq = 3;
  c.local_window_size = 64;
  c.bf16_query = true;
  c.int8_cache = true;
  c.per_channel_scales = true;
  c.irregular_layout = true;
  c.discriminating_attention = true;
  c.block_table = {5, 1, 7,
                   2, 6, 0};
  c.enable_cuda_graph = true;
  // The malformed run appends at a different offset, so any K/V it stored would change the cache.
  c.replay_past_seqlens = {{200, 300}, {200, 300}, {200, 300}, {204, 300}, {200, 300}};
  c.attention_metadata = {11, 301, 301};
  c.replay_tree_parent_ids = {
      {-1, 0, 0, 2, 3, 4, 1, 6, 7, 2, 9, -2},
      {-1, 0, 1, 2, 0, 4, 5, 1, 7, 8, 4, -2},
      {-1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, -2},
      // Self, forward, mid-sequence -2 and out-of-range parents, which an eager run rejects.
      {-1, 1, 2, 3, 3, -2, 1, 40, 7, -7, 9, -2},
      {-1, 0, 0, 2, 3, 4, 1, 6, 7, 2, 9, -2},
  };

  testing::internal::CaptureStdout();
  RunIoBindingCase(CudaExecutionProviderWithOptions(&provider_options), kCudaExecutionProvider, true, false, c);
  const std::string debug_output = testing::internal::GetCapturedStdout();
  EXPECT_NE(debug_output.find("SdpaKernel=GQA_TC_DECODE"), std::string::npos) << debug_output;
}

// One token per request runs on the linear backends whatever its parent is, because neither a root (-1) nor a linear
// token (-2) has ancestors in the step. Every other parent is malformed: an eager run rejects it before K/V are stored,
// and a replayed CUDA graph returns NaN rows and stores no K/V for its request. The parameter is the backend; the
// native-cache one depends on the cuDNN version, so any is accepted for "".
class PagedAttentionSingleTokenTreeTest : public ::testing::TestWithParam<std::string> {
 protected:
  void RunCase(IoBindingCase c, const std::vector<std::vector<int32_t>>& tree_parent_ids) {
    ScopedEnvironmentVariables scoped_env_vars{
        EnvVarMap{
            {onnxruntime::contrib::attention::kDisableFlashAttention, "0"},
            {onnxruntime::contrib::attention::kDisableMemoryEfficientAttention, "0"},
            {onnxruntime::contrib::attention::kDisableDecoderAttention, "0"},
            {onnxruntime::contrib::attention::kEnableAttentionKernelDebugInfo, "1"},
            {"ORT_ENABLE_XQA", "1"},
            {"ORT_PAGED_GQA_DECODE", "1"}}};
    c.batch_size = 2;
    c.cumulative_seqlens_q = {0, 1, 2};
    c.num_heads = GetParam() == "GQA_TC_DECODE" ? 32 : 8;
    c.kv_num_heads = 2;
    c.head_size = 128;
    c.block_size = 128;
    c.num_blocks = 8;
    c.max_num_blocks_per_seq = 3;
    c.bf16_query = GetParam() == "GQA_TC_DECODE";
    c.int8_cache = !GetParam().empty();
    c.per_channel_scales = GetParam() == "GQA_TC_DECODE";
    c.irregular_layout = true;
    c.discriminating_attention = true;
    c.block_table = {5, 1, 7,
                     2, 6, 0};
    c.attention_metadata = {1, 264, 258};
    c.replay_tree_parent_ids = tree_parent_ids;

    OrtCUDAProviderOptionsV2 provider_options{};
    provider_options.enable_cuda_graph = c.enable_cuda_graph;
    testing::internal::CaptureStdout();
    RunIoBindingCase(CudaExecutionProviderWithOptions(&provider_options), kCudaExecutionProvider, true, false, c);
    const std::string debug_output = testing::internal::GetCapturedStdout();
    if (c.expected_error.empty()) {
      EXPECT_NE(debug_output.find("SdpaKernel=" + GetParam()), std::string::npos) << debug_output;
    }
  }

  void SetUp() override {
    if (DefaultCudaExecutionProvider() == nullptr) {
      GTEST_SKIP() << "CUDA EP not available.";
    }
    if (GetCudaArchitecture() < 800) {
      GTEST_SKIP() << "XQA and the GQA decode kernel require compute capability 8.0 or later.";
    }
  }
};

TEST_P(PagedAttentionSingleTokenTreeTest, EagerRunRejectsMalformedParent) {
  IoBindingCase c;
  c.past_seqlens = {125, 257};
  RunCase(c, {{-1, -2}});
  c.expected_error = "topological order";
  for (const std::vector<int32_t>& parents : std::vector<std::vector<int32_t>>{{0, -1}, {-2, 0}, {-1, -3}}) {
    SCOPED_TRACE(MakeString("parents ", parents[0], ", ", parents[1]));
    RunCase(c, {parents});
  }
}

TEST_P(PagedAttentionSingleTokenTreeTest, CudaGraphReplayValidatesParent) {
  IoBindingCase c;
  c.enable_cuda_graph = true;
  // The malformed requests append at a different offset, so any K/V they stored would change the cache.
  c.replay_past_seqlens = {{125, 257}, {125, 257}, {129, 257}, {125, 257}, {125, 262}, {125, 257}};
  RunCase(c, {{-1, -2}, {-2, -1}, {0, -1}, {-1, -1}, {-2, 7}, {-1, -2}});
}

INSTANTIATE_TEST_SUITE_P(
    Backends,
    PagedAttentionSingleTokenTreeTest,
    ::testing::Values("GQA_TC_DECODE", "XQA", ""));

// A short step of one sequence over a BF16 cache whose window or capacity is at most 8K keys
// (paged_block_attention.cu).
static void RunBlockAttentionCase(IoBindingCase c, const char* expected_splits = nullptr) {
#if defined(USE_FLASH_ATTENTION)
  ScopedEnvironmentVariables scoped_env_vars{
      EnvVarMap{
          {onnxruntime::contrib::attention::kDisableFlashAttention, "0"},
          {onnxruntime::contrib::attention::kEnableAttentionKernelDebugInfo, "1"},
          {"ORT_PAGED_BLOCK_ATTENTION", "1"}}};

  if (DefaultCudaExecutionProvider() == nullptr) {
    GTEST_SKIP() << "CUDA EP not available.";
  }
  if (GetCudaArchitecture() < 800) {
    GTEST_SKIP() << "The block attention requires compute capability 8.0 or later.";
  }

  OrtCUDAProviderOptionsV2 provider_options{};
  provider_options.enable_cuda_graph = true;
  c.token_count = 16;
  c.kv_num_heads = 2;
  c.head_size = 128;
  c.block_size = 128;
  c.max_num_blocks_per_seq = c.num_blocks;
  c.bf16_query = true;
  c.enable_cuda_graph = true;
  const int capacity = c.num_blocks * c.block_size;
  if (c.attention_metadata.empty()) {
    c.attention_metadata = {c.token_count, capacity, capacity};
  }

  testing::internal::CaptureStdout();
  RunIoBindingCase(CudaExecutionProviderWithOptions(&provider_options), kCudaExecutionProvider, true, false, c);
  const std::string debug_output = testing::internal::GetCapturedStdout();
  EXPECT_NE(debug_output.find("SdpaKernel=BLOCK_ATTENTION"), std::string::npos) << debug_output;
  if (expected_splits != nullptr) {
    EXPECT_NE(debug_output.find(expected_splits), std::string::npos) << debug_output;
  }
#else
  ORT_UNUSED_PARAMETER(c);
  ORT_UNUSED_PARAMETER(expected_splits);
  GTEST_SKIP() << "Flash Attention is not enabled in this build.";
#endif
}

// The replays of one captured step move the edges of the window and the new rows across tiles and leave rows behind the
// sequence, as a block drafter does when few drafts were accepted. Parameters: (query heads, local window).
class PagedAttentionBlockTest : public ::testing::TestWithParam<std::tuple<int, int>> {};

TEST_P(PagedAttentionBlockTest, CudaGraphReplays) {
  IoBindingCase c;
  std::tie(c.num_heads, c.local_window_size) = GetParam();
  c.num_blocks = 12;
  c.irregular_layout = true;
  c.discriminating_attention = true;
  c.trailing_rows = true;
  c.skip_input_sanitizer = "1";
  c.block_table = {7, 2, 11, 4, 9, 0, 5, 10, 1, 8, 3, 6};
  c.replay_past_seqlens = {{1000}, {0}, {3}, {1016}, {1023}, {125}, {1400}};
  c.replay_cumulative_seqlens_q = {{0, 16}, {0, 9}, {0, 16}, {0, 11}, {0, 16}, {0, 1}, {0, 12}};
  RunBlockAttentionCase(std::move(c));
}

INSTANTIATE_TEST_SUITE_P(GroupsAndWindows, PagedAttentionBlockTest,
                         ::testing::Combine(::testing::Values(8, 16, 32, 64), ::testing::Values(-1, 2, 64, 1024)));

// 30 tiles whose scores keep rising: the merge loads 20 tiles at once and rescales what it has.
TEST(PagedAttention, BlockAttentionMergesManyTiles) {
  IoBindingCase c;
  c.num_heads = 16;
  c.num_blocks = 30;
  c.rising_scores = true;
  c.cumulative_seqlens_q = {0, 16};
  for (int i = 0; i < c.num_blocks; ++i) c.block_table.push_back(i * 7 % c.num_blocks);
  c.replay_past_seqlens = {{3819}, {3819}};
  RunBlockAttentionCase(std::move(c));
}

TEST(PagedAttention, BlockAttentionGraphReplayWithRotaryAndNoSlotMapping) {
  IoBindingCase c;
  c.num_heads = 8;
  c.num_blocks = 8;
  c.identity_rotary = true;
  c.discriminating_attention = true;
  c.trailing_rows = true;
  c.skip_input_sanitizer = "1";
  c.attention_metadata = {16, 640, 0};
  c.replay_past_seqlens = {{126}, {250}, {512}};
  c.replay_cumulative_seqlens_q = {{0, 16}, {0, 7}, {0, 15}};
  RunBlockAttentionCase(std::move(c), "NumSplits=5");
}

TEST(PagedAttention, BlockAttentionMasksNonfiniteValuesWithinTile) {
  IoBindingCase c;
  c.num_heads = 8;
  c.num_blocks = 4;
  c.local_window_size = 1;
  c.poison_first_value_cache_page = true;
  c.discriminating_attention = true;
  c.block_table = {0, 1, 2, 3};
  c.cumulative_seqlens_q = {0, 16};
  c.replay_past_seqlens = {{111}, {121}};
  RunBlockAttentionCase(std::move(c));
}

// Parity against FlashAttention (ORT_PAGED_BLOCK_ATTENTION=0 vs 1) across varying token counts (up to the 64-token
// cap), non-multiple-of-128 KV lengths, small GQA groups (1, 2, 8, 16), block_size=256 (two 128-key tiles per page),
// and both global and sliding-window attention.
TEST(PagedAttention, BlockAttentionParityWithFlashAndEnvOverride) {
#if defined(USE_FLASH_ATTENTION)
  if (DefaultCudaExecutionProvider() == nullptr) {
    GTEST_SKIP() << "CUDA EP not available.";
  }
  if (GetCudaArchitecture() < 800) {
    GTEST_SKIP() << "The block attention requires compute capability 8.0 or later.";
  }

  struct ParityCase {
    int token_count;
    int num_heads;
    int kv_num_heads;
    int block_size;
    int num_blocks;
    int past_seqlen;
    int local_window_size;
    std::vector<int32_t> block_table;
  };
  const std::vector<ParityCase> cases = {
      {5, 2, 2, 128, 4, 133, -1, {2, 0, 3, 1}},
      {12, 4, 2, 256, 3, 300, 200, {2, 0, 1}},
      {33, 16, 2, 128, 6, 505, 256, {4, 1, 5, 0, 3, 2}},
      {64, 32, 2, 128, 6, 600, -1, {5, 2, 0, 4, 1, 3}},
  };

  for (const auto& pc : cases) {
    SCOPED_TRACE(MakeString("tokens=", pc.token_count, ", heads=", pc.num_heads, "/", pc.kv_num_heads,
                            ", block_size=", pc.block_size, ", past=", pc.past_seqlen,
                            ", window=", pc.local_window_size));
    const auto run_with_override = [&](const char* override_val, const char* expected_kernel,
                                       std::vector<BFloat16>& captured) {
      ScopedEnvironmentVariables scoped_env_vars{
          EnvVarMap{
              {onnxruntime::contrib::attention::kDisableFlashAttention, "0"},
              {onnxruntime::contrib::attention::kEnableAttentionKernelDebugInfo, "1"},
              {"ORT_PAGED_BLOCK_ATTENTION", override_val}}};
      IoBindingCase c;
      c.batch_size = 1;
      c.token_count = pc.token_count;
      c.num_heads = pc.num_heads;
      c.kv_num_heads = pc.kv_num_heads;
      c.head_size = 128;
      c.block_size = pc.block_size;
      c.num_blocks = pc.num_blocks;
      c.max_num_blocks_per_seq = pc.num_blocks;
      c.local_window_size = pc.local_window_size;
      c.bf16_query = true;
      c.irregular_layout = true;
      c.discriminating_attention = true;
      c.block_table = pc.block_table;
      c.past_seqlens = {pc.past_seqlen};
      c.cumulative_seqlens_q = {0, pc.token_count};
      const int capacity = pc.num_blocks * pc.block_size;
      c.attention_metadata = {pc.token_count, capacity, capacity};
      c.captured_bf16_output = &captured;

      testing::internal::CaptureStdout();
      RunIoBindingCase(DefaultCudaExecutionProvider(), kCudaExecutionProvider, true, false, c);
      const std::string debug_output = testing::internal::GetCapturedStdout();
      EXPECT_NE(debug_output.find(expected_kernel), std::string::npos) << debug_output;
    };

    std::vector<BFloat16> block_out;
    std::vector<BFloat16> flash_out;
    run_with_override("1", "SdpaKernel=BLOCK_ATTENTION", block_out);
    run_with_override("0", "SdpaKernel=FLASH_ATTENTION", flash_out);
    ASSERT_EQ(block_out.size(), flash_out.size());
    ASSERT_FALSE(block_out.empty());
    for (size_t i = 0; i < block_out.size(); ++i) {
      EXPECT_NEAR(block_out[i].ToFloat(), flash_out[i].ToFloat(), 8e-3f) << "index=" << i;
    }
  }
#else
  GTEST_SKIP() << "Flash Attention is not enabled in this build.";
#endif
}

// Boundary cases: local_window_size=1 crossing a 128-key tile boundary, and unmapped (-1) pages outside the active
// sliding window.
TEST(PagedAttention, BlockAttentionSlidingWindowBoundariesAndUnmappedPages) {
  {
    SCOPED_TRACE("local_window_size=1 across 128-key boundary");
    IoBindingCase c;
    c.num_heads = 8;
    c.num_blocks = 4;
    c.local_window_size = 1;
    c.irregular_layout = true;
    c.discriminating_attention = true;
    c.block_table = {3, 0, 2, 1};
    c.cumulative_seqlens_q = {0, 16};
    c.replay_past_seqlens = {{127}, {128}, {0}};
    RunBlockAttentionCase(std::move(c));
    if (IsSkipped()) {
      return;
    }
  }
  {
    SCOPED_TRACE("unmapped (-1) pages before sliding window");
    IoBindingCase c;
    c.num_heads = 16;
    c.num_blocks = 6;
    c.local_window_size = 128;
    c.irregular_layout = true;
    c.discriminating_attention = true;
    c.block_table = {-1, -1, 3, 1, 2, 0};
    c.cumulative_seqlens_q = {0, 16};
    c.replay_past_seqlens = {{380}, {505}};
    RunBlockAttentionCase(std::move(c));
  }
}

// Ineligible configurations (non-causal, group size not dividing 32, or token_count > 64) fall back cleanly to
// FlashAttention even when ORT_PAGED_BLOCK_ATTENTION=1.
TEST(PagedAttention, BlockAttentionFallbackCases) {
#if defined(USE_FLASH_ATTENTION)
  ScopedEnvironmentVariables scoped_env_vars{
      EnvVarMap{
          {onnxruntime::contrib::attention::kDisableFlashAttention, "0"},
          {onnxruntime::contrib::attention::kEnableAttentionKernelDebugInfo, "1"},
          {"ORT_PAGED_BLOCK_ATTENTION", "1"}}};

  if (DefaultCudaExecutionProvider() == nullptr) {
    GTEST_SKIP() << "CUDA EP not available.";
  }
  if (GetCudaArchitecture() < 800) {
    GTEST_SKIP() << "The block attention requires compute capability 8.0 or later.";
  }

  const auto expect_flash_fallback = [](IoBindingCase c) {
    c.batch_size = 1;
    c.kv_num_heads = 2;
    c.head_size = 128;
    c.block_size = 128;
    c.num_blocks = 4;
    c.max_num_blocks_per_seq = 4;
    c.bf16_query = true;
    c.irregular_layout = true;
    c.discriminating_attention = true;
    c.block_table = {2, 0, 3, 1};
    c.past_seqlens = {133};
    c.cumulative_seqlens_q = {0, c.token_count};
    const int capacity = c.num_blocks * c.block_size;
    c.attention_metadata = {c.token_count, capacity, capacity};

    testing::internal::CaptureStdout();
    RunIoBindingCase(DefaultCudaExecutionProvider(), kCudaExecutionProvider, true, false, c);
    const std::string debug_output = testing::internal::GetCapturedStdout();
    EXPECT_NE(debug_output.find("SdpaKernel=FLASH_ATTENTION"), std::string::npos) << debug_output;
    EXPECT_EQ(debug_output.find("SdpaKernel=BLOCK_ATTENTION"), std::string::npos) << debug_output;
  };

  {
    SCOPED_TRACE("non-causal");
    IoBindingCase c;
    c.token_count = 16;
    c.num_heads = 16;
    c.is_causal = false;
    expect_flash_fallback(std::move(c));
  }
  {
    SCOPED_TRACE("group size 6 does not divide 32");
    IoBindingCase c;
    c.token_count = 16;
    c.num_heads = 12;
    expect_flash_fallback(std::move(c));
  }
  {
    SCOPED_TRACE("token_count 65 exceeds 64");
    IoBindingCase c;
    c.token_count = 65;
    c.num_heads = 16;
    expect_flash_fallback(std::move(c));
  }
#else
  GTEST_SKIP() << "Flash Attention is not enabled in this build.";
#endif
}

TEST(PagedAttention, Cuda_XqaSpecDecBf16Int8CacheHeadSize256Group6) {
  ScopedEnvironmentVariables scoped_env_vars{
      EnvVarMap{
          {onnxruntime::contrib::attention::kDisableFlashAttention, "0"},
          {onnxruntime::contrib::attention::kDisableMemoryEfficientAttention, "0"},
          {onnxruntime::contrib::attention::kDisableDecoderAttention, "0"},
          {onnxruntime::contrib::attention::kEnableAttentionKernelDebugInfo, "1"},
          {"ORT_ENABLE_XQA", "1"}}};

  if (DefaultCudaExecutionProvider() == nullptr) {
    GTEST_SKIP() << "CUDA EP not available.";
  }
  if (GetCudaArchitecture() < 800) {
    GTEST_SKIP() << "Speculative XQA requires compute capability 8.0 or later.";
  }

  IoBindingCase c;
  c.batch_size = 4;
  c.token_count = 7;
  c.cumulative_seqlens_q = {0, 0, 0, 0, 7};
  c.num_heads = 6;
  c.kv_num_heads = 1;
  c.head_size = 256;
  c.num_blocks = 4;
  c.past_seqlen = 249;
  c.bf16_query = true;
  c.int8_cache = true;
  c.per_channel_scales = true;
  c.irregular_layout = true;
  c.discriminating_attention = true;
  c.attention_metadata = {7, 256, 256};

  const bool xqa_runnable = IsSpecDecGroup6XqaRunnable(true, true, false, 256, 6);

  testing::internal::CaptureStdout();
  RunIoBindingCase(DefaultCudaExecutionProvider(), kCudaExecutionProvider, true, false, c);
  const std::string debug_output = testing::internal::GetCapturedStdout();
  if (!xqa_runnable) {
    GTEST_SKIP() << "Speculative paged XQA H256/group6 (BF16 query, INT8 cache) is not runnable "
                    "in this build/device configuration; output parity was still checked.";
  }
  EXPECT_NE(debug_output.find("SdpaKernel=XQA"), std::string::npos) << debug_output;
  EXPECT_NE(debug_output.find("GqaGroupSize=6"), std::string::npos) << debug_output;
}

TEST(PagedAttention, Cuda_XqaSpecDecBf16Int8CacheHeadSize256Group16CudaGraphReplay) {
  ScopedEnvironmentVariables scoped_env_vars{
      EnvVarMap{
          {onnxruntime::contrib::attention::kDisableFlashAttention, "0"},
          {onnxruntime::contrib::attention::kDisableMemoryEfficientAttention, "0"},
          {onnxruntime::contrib::attention::kDisableDecoderAttention, "0"},
          {onnxruntime::contrib::attention::kEnableAttentionKernelDebugInfo, "1"},
          {"ORT_ENABLE_XQA", "1"}}};

  if (DefaultCudaExecutionProvider() == nullptr) {
    GTEST_SKIP() << "CUDA EP not available.";
  }
  if (GetCudaArchitecture() < 800) {
    GTEST_SKIP() << "Speculative XQA requires compute capability 8.0 or later.";
  }
  if (!IsSpecDecGroup6XqaRunnable(true, true, false, 256, 16)) {
    GTEST_SKIP() << "Speculative paged XQA H256/group16 (BF16 query, INT8 cache) is not runnable "
                    "in this build/device configuration.";
  }

  OrtCUDAProviderOptionsV2 provider_options{};
  provider_options.do_copy_in_default_stream = true;
  provider_options.use_tf32 = false;
  provider_options.enable_cuda_graph = true;

  IoBindingCase c;
  c.batch_size = 2;
  c.token_count = 7;
  c.cumulative_seqlens_q = {0, 4, 7};
  c.num_heads = 16;
  c.kv_num_heads = 1;
  c.head_size = 256;
  c.block_size = 128;
  c.num_blocks = 10;
  c.max_num_blocks_per_seq = 4;
  c.bf16_query = true;
  c.int8_cache = true;
  c.per_channel_scales = true;
  c.enable_cuda_graph = true;
  c.irregular_layout = true;
  c.discriminating_attention = true;
  c.replay_past_seqlens = {{125, 251}, {252, 377}, {126, 250}};
  c.block_table = {7, 2, 9, 4,
                   5, 0, 8, 1};
  c.attention_metadata = {4, 380, 253};

  testing::internal::CaptureStdout();
  RunIoBindingCase(CudaExecutionProviderWithOptions(&provider_options),
                   kCudaExecutionProvider, true, false, c);
  const std::string debug_output = testing::internal::GetCapturedStdout();
  const std::string xqa_backend = "SdpaKernel=XQA";
  const size_t first_xqa = debug_output.find(xqa_backend);
  const size_t second_xqa =
      first_xqa == std::string::npos ? std::string::npos : debug_output.find(xqa_backend, first_xqa + 1);
  EXPECT_NE(first_xqa, std::string::npos) << debug_output;
  EXPECT_NE(second_xqa, std::string::npos) << debug_output;
  EXPECT_NE(debug_output.find("GqaGroupSize=16"), std::string::npos) << debug_output;
}

TEST(PagedAttention, Cuda_XqaSpecDecInt8CacheHeadSize128Group6CudaGraphReplay) {
  ScopedEnvironmentVariables scoped_env_vars{
      EnvVarMap{
          {onnxruntime::contrib::attention::kDisableFlashAttention, "0"},
          {onnxruntime::contrib::attention::kDisableMemoryEfficientAttention, "0"},
          {onnxruntime::contrib::attention::kDisableDecoderAttention, "0"},
          {onnxruntime::contrib::attention::kEnableAttentionKernelDebugInfo, "1"},
          {"ORT_ENABLE_XQA", "1"}}};

  if (DefaultCudaExecutionProvider() == nullptr) {
    GTEST_SKIP() << "CUDA EP not available.";
  }
  if (GetCudaArchitecture() < 800) {
    GTEST_SKIP() << "Speculative XQA requires compute capability 8.0 or later.";
  }
  if (!IsSpecDecGroup6XqaRunnable(false, true, false, 128)) {
    GTEST_SKIP() << "Speculative paged XQA H128/group6 (INT8 cache) is not runnable in this "
                    "build/device configuration.";
  }

  OrtCUDAProviderOptionsV2 provider_options{};
  provider_options.do_copy_in_default_stream = true;
  provider_options.use_tf32 = false;
  provider_options.enable_cuda_graph = true;

  IoBindingCase c;
  c.batch_size = 2;
  c.token_count = 7;
  c.cumulative_seqlens_q = {0, 4, 7};
  c.num_heads = 6;
  c.kv_num_heads = 1;
  c.head_size = 128;
  c.block_size = 128;
  c.num_blocks = 10;
  c.max_num_blocks_per_seq = 4;
  c.int8_cache = true;
  c.per_channel_scales = true;
  c.enable_cuda_graph = true;
  c.irregular_layout = true;
  c.discriminating_attention = true;
  c.replay_past_seqlens = {{125, 251}, {252, 377}, {126, 250}};
  c.block_table = {7, 2, 9, 4,
                   5, 0, 8, 1};
  c.attention_metadata = {4, 380, 253};

  testing::internal::CaptureStdout();
  RunIoBindingCase(CudaExecutionProviderWithOptions(&provider_options),
                   kCudaExecutionProvider, true, false, c);
  const std::string debug_output = testing::internal::GetCapturedStdout();
  const std::string xqa_backend = "SdpaKernel=XQA";
  const size_t first_xqa = debug_output.find(xqa_backend);
  const size_t second_xqa =
      first_xqa == std::string::npos ? std::string::npos : debug_output.find(xqa_backend, first_xqa + 1);
  EXPECT_NE(first_xqa, std::string::npos) << debug_output;
  EXPECT_NE(second_xqa, std::string::npos) << debug_output;
  EXPECT_NE(debug_output.find("GqaGroupSize=6"), std::string::npos) << debug_output;
}

TEST(PagedAttention, Cuda_XqaSpecDecInt8CacheHeadSize128UnsupportedWidthFallsBack) {
  ScopedEnvironmentVariables scoped_env_vars{
      EnvVarMap{
          {onnxruntime::contrib::attention::kDisableFlashAttention, "0"},
          {onnxruntime::contrib::attention::kDisableMemoryEfficientAttention, "0"},
          {onnxruntime::contrib::attention::kDisableDecoderAttention, "0"},
          {onnxruntime::contrib::attention::kEnableAttentionKernelDebugInfo, "1"},
          {"ORT_ENABLE_XQA", "1"}}};

  if (DefaultCudaExecutionProvider() == nullptr) {
    GTEST_SKIP() << "CUDA EP not available.";
  }

  IoBindingCase c;
  c.token_count = 9;
  c.cumulative_seqlens_q = {0, 9};
  c.num_heads = 6;
  c.kv_num_heads = 1;
  c.head_size = 128;
  c.block_size = 128;
  c.num_blocks = 4;
  c.max_num_blocks_per_seq = 2;
  c.past_seqlen = 125;
  c.int8_cache = true;
  c.irregular_layout = true;
  c.discriminating_attention = true;
  c.block_table = {3, 1};
  c.attention_metadata = {9, 134, 134};

  testing::internal::CaptureStdout();
  RunIoBindingCase(DefaultCudaExecutionProvider(), kCudaExecutionProvider, true, false, c);
  const std::string debug_output = testing::internal::GetCapturedStdout();
  EXPECT_EQ(debug_output.find("SdpaKernel=XQA"), std::string::npos) << debug_output;
  EXPECT_TRUE(debug_output.find("SdpaKernel=FLASH_ATTENTION") != std::string::npos ||
              debug_output.find("SdpaKernel=EFFICIENT_ATTENTION") != std::string::npos ||
              debug_output.find("SdpaKernel=DECODER_ATTENTION") != std::string::npos)
      << debug_output;
}

TEST(PagedAttention, Cuda_XqaSpecDecInt8CacheHeadSize128NonCausalFallsBack) {
  ScopedEnvironmentVariables scoped_env_vars{
      EnvVarMap{
          {onnxruntime::contrib::attention::kDisableFlashAttention, "0"},
          {onnxruntime::contrib::attention::kDisableMemoryEfficientAttention, "0"},
          {onnxruntime::contrib::attention::kDisableDecoderAttention, "0"},
          {onnxruntime::contrib::attention::kEnableAttentionKernelDebugInfo, "1"},
          {"ORT_ENABLE_XQA", "1"}}};

  if (DefaultCudaExecutionProvider() == nullptr) {
    GTEST_SKIP() << "CUDA EP not available.";
  }

  IoBindingCase c;
  c.token_count = 4;
  c.cumulative_seqlens_q = {0, 4};
  c.num_heads = 6;
  c.kv_num_heads = 1;
  c.head_size = 128;
  c.block_size = 128;
  c.num_blocks = 4;
  c.max_num_blocks_per_seq = 2;
  c.past_seqlen = 125;
  c.local_window_size = 64;
  c.is_causal = false;
  c.int8_cache = true;
  c.irregular_layout = true;
  c.discriminating_attention = true;
  c.block_table = {3, 1};
  c.attention_metadata = {4, 129, 129};

  testing::internal::CaptureStdout();
  RunIoBindingCase(DefaultCudaExecutionProvider(), kCudaExecutionProvider, true, false, c);
  const std::string debug_output = testing::internal::GetCapturedStdout();
  EXPECT_EQ(debug_output.find("SdpaKernel=XQA"), std::string::npos) << debug_output;
  EXPECT_TRUE(debug_output.find("SdpaKernel=FLASH_ATTENTION") != std::string::npos ||
              debug_output.find("SdpaKernel=EFFICIENT_ATTENTION") != std::string::npos ||
              debug_output.find("SdpaKernel=DECODER_ATTENTION") != std::string::npos)
      << debug_output;
}

#if defined(USE_FP8_KV_CACHE) && !defined(DISABLE_FLOAT8_TYPES)
TEST(PagedAttention, Cuda_XqaSpecDecFp8CacheHeadSize256Group6) {
  ScopedEnvironmentVariables scoped_env_vars{
      EnvVarMap{
          {onnxruntime::contrib::attention::kDisableFlashAttention, "0"},
          {onnxruntime::contrib::attention::kDisableMemoryEfficientAttention, "0"},
          {onnxruntime::contrib::attention::kDisableDecoderAttention, "0"},
          {onnxruntime::contrib::attention::kEnableAttentionKernelDebugInfo, "1"},
          {"ORT_ENABLE_XQA", "1"}}};

  if (DefaultCudaExecutionProvider() == nullptr) {
    GTEST_SKIP() << "CUDA EP not available.";
  }
  if (GetCudaArchitecture() < 890) {
    GTEST_SKIP() << "FP8 speculative XQA requires compute capability 8.9 or later.";
  }

  IoBindingCase c;
  c.token_count = 7;
  c.cumulative_seqlens_q = {0, 7};
  c.num_heads = 6;
  c.kv_num_heads = 1;
  c.head_size = 256;
  c.past_seqlen = 122;
  c.fp8_cache = true;
  c.irregular_layout = true;
  c.discriminating_attention = true;
  c.attention_metadata = {7, 129, 129};

  const bool xqa_runnable = IsSpecDecGroup6XqaRunnable(false, false, true);

  testing::internal::CaptureStdout();
  RunIoBindingCase(DefaultCudaExecutionProvider(), kCudaExecutionProvider, true, false, c);
  const std::string debug_output = testing::internal::GetCapturedStdout();
  if (!xqa_runnable) {
    GTEST_SKIP() << "Speculative paged XQA H256/group6 (FP8 cache) is not runnable in this "
                    "build/device configuration; output parity was still checked.";
  }
  EXPECT_NE(debug_output.find("SdpaKernel=XQA"), std::string::npos) << debug_output;
  EXPECT_NE(debug_output.find("GqaGroupSize=6"), std::string::npos) << debug_output;
}
#endif

TEST(PagedAttention, Cuda_AttentionMetadataValidation) {
  if (DefaultCudaExecutionProvider() == nullptr) {
    GTEST_SKIP() << "CUDA EP not available.";
  }

  struct InvalidMetadataCase {
    std::vector<int32_t> metadata;
    const char* expected_error;
  };
  const std::vector<InvalidMetadataCase> cases = {
      {{1, 256, -1}, "entries must be non-negative"},
      {{1, 128, 129}, "must not exceed max_kv_len_bound"},
      {{1, 0, 257}, "must not exceed max_kv_len_bound"},
      {{1, 256, 128, 64}, "must have shape (2) or (3)"},
  };

  for (const auto& test_case : cases) {
    IoBindingCase c;
    c.attention_metadata = test_case.metadata;
    c.expected_error = test_case.expected_error;
    RunIoBindingCase(DefaultCudaExecutionProvider(), kCudaExecutionProvider, true, false, c);
  }
}

TEST(PagedAttention, Cuda_FlashSplitKvLongContext) {
#if defined(USE_FLASH_ATTENTION)
  ScopedEnvironmentVariables scoped_env_vars{
      EnvVarMap{
          {onnxruntime::contrib::attention::kDisableFlashAttention, "0"},
          {onnxruntime::contrib::attention::kDisableMemoryEfficientAttention, "1"},
          {onnxruntime::contrib::attention::kDisableDecoderAttention, "1"},
          {onnxruntime::contrib::attention::kEnableCudnnFlashAttention, "0"},
          {onnxruntime::contrib::attention::kEnableAttentionKernelDebugInfo, "1"}}};

  if (DefaultCudaExecutionProvider() == nullptr) {
    GTEST_SKIP() << "CUDA EP not available.";
  }
  if (GetCudaArchitecture() < 800) {
    GTEST_SKIP() << "Flash Attention requires compute capability 8.0 or later.";
  }

  IoBindingCase c;
  c.batch_size = 2;
  c.num_heads = 4;
  c.kv_num_heads = 2;
  c.head_size = 128;
  c.num_blocks = 32;
  c.max_num_blocks_per_seq = 16;
  c.irregular_layout = true;
  c.replay_past_seqlens = {{767, 2047}};
  c.block_table.resize(c.batch_size * c.max_num_blocks_per_seq);
  for (int i = 0; i < static_cast<int>(c.block_table.size()); ++i) {
    c.block_table[i] = (i * 13 + 7) % c.num_blocks;
  }
  c.attention_metadata = {1, 4096, 2048};

  testing::internal::CaptureStdout();
  RunIoBindingCase(DefaultCudaExecutionProvider(), kCudaExecutionProvider, true, false, c);
  const std::string debug_output = testing::internal::GetCapturedStdout();

  EXPECT_NE(debug_output.find("SdpaKernel=FLASH_ATTENTION"), std::string::npos) << debug_output;
  EXPECT_NE(debug_output.find("EffectiveKvLengthBound=4096"), std::string::npos) << debug_output;
  const std::string split_prefix = "NumSplits=";
  const size_t split_pos = debug_output.find(split_prefix);
  ASSERT_NE(split_pos, std::string::npos) << debug_output;
  EXPECT_GT(std::stoi(debug_output.substr(split_pos + split_prefix.size())), 1) << debug_output;
#else
  GTEST_SKIP() << "Flash Attention is not enabled in this build.";
#endif
}

TEST(PagedAttention, Cuda_FlashUnmappedPageIgnoresPoisonedValueCache) {
#if defined(USE_FLASH_ATTENTION)
  ScopedEnvironmentVariables scoped_env_vars{
      EnvVarMap{
          {onnxruntime::contrib::attention::kDisableFlashAttention, "0"},
          {onnxruntime::contrib::attention::kDisableMemoryEfficientAttention, "1"},
          {onnxruntime::contrib::attention::kDisableDecoderAttention, "1"},
          {onnxruntime::contrib::attention::kEnableCudnnFlashAttention, "0"},
          {onnxruntime::contrib::attention::kEnableAttentionKernelDebugInfo, "1"}}};

  if (DefaultCudaExecutionProvider() == nullptr) {
    GTEST_SKIP() << "CUDA EP not available.";
  }
  if (GetCudaArchitecture() < 800) {
    GTEST_SKIP() << "Flash Attention requires compute capability 8.0 or later.";
  }

  IoBindingCase c;
  c.num_heads = 2;
  c.kv_num_heads = 1;
  c.head_size = 128;
  c.num_blocks = 2;
  c.max_num_blocks_per_seq = 2;
  c.past_seqlens = {257};
  c.block_table = {-1, 1};
  c.attention_metadata = {1, 512, 258};
  c.poison_first_value_cache_page = true;
  c.skip_reference_check = true;
  c.verify_malformed_output_finite = true;

  testing::internal::CaptureStdout();
  RunIoBindingCase(DefaultCudaExecutionProvider(), kCudaExecutionProvider, true, false, c);
  const std::string debug_output = testing::internal::GetCapturedStdout();

  EXPECT_NE(debug_output.find("SdpaKernel=FLASH_ATTENTION"), std::string::npos) << debug_output;
#else
  GTEST_SKIP() << "Flash Attention is not enabled in this build.";
#endif
}

TEST(PagedAttention, Cuda_FlashSplitKvCudaGraphReplay) {
#if defined(USE_FLASH_ATTENTION)
  ScopedEnvironmentVariables scoped_env_vars{
      EnvVarMap{
          {onnxruntime::contrib::attention::kDisableFlashAttention, "0"},
          {onnxruntime::contrib::attention::kDisableMemoryEfficientAttention, "1"},
          {onnxruntime::contrib::attention::kDisableDecoderAttention, "1"},
          {onnxruntime::contrib::attention::kEnableCudnnFlashAttention, "0"},
          {onnxruntime::contrib::attention::kEnableAttentionKernelDebugInfo, "1"}}};

  if (DefaultCudaExecutionProvider() == nullptr) {
    GTEST_SKIP() << "CUDA EP not available.";
  }
  if (GetCudaArchitecture() < 800) {
    GTEST_SKIP() << "Flash Attention requires compute capability 8.0 or later.";
  }

  OrtCUDAProviderOptionsV2 provider_options{};
  provider_options.do_copy_in_default_stream = true;
  provider_options.use_tf32 = false;
  provider_options.enable_cuda_graph = true;

  IoBindingCase c;
  c.batch_size = 2;
  c.num_heads = 2;
  c.kv_num_heads = 1;
  c.head_size = 128;
  c.num_blocks = 256;
  c.max_num_blocks_per_seq = 128;
  c.irregular_layout = true;
  c.enable_cuda_graph = true;
  c.replay_past_seqlens = {
      {512, 512},
      {513, 1024},
      {1024, 4096},
      {2048, 8192},
  };
  c.attention_metadata = {1, 32768, 513};

  testing::internal::CaptureStdout();
  RunIoBindingCase(CudaExecutionProviderWithOptions(&provider_options),
                   kCudaExecutionProvider, true, false, c);
  const std::string debug_output = testing::internal::GetCapturedStdout();

  EXPECT_NE(debug_output.find("SdpaKernel=FLASH_ATTENTION"), std::string::npos) << debug_output;
  const std::string split_prefix = "NumSplits=";
  const size_t split_pos = debug_output.find(split_prefix);
  ASSERT_NE(split_pos, std::string::npos) << debug_output;
  EXPECT_GT(std::stoi(debug_output.substr(split_pos + split_prefix.size())), 1) << debug_output;
#else
  GTEST_SKIP() << "Flash Attention is not enabled in this build.";
#endif
}

TEST(PagedAttention, CudaGraphWithoutAttentionMetadata) {
  if (DefaultCudaExecutionProvider() == nullptr) {
    GTEST_SKIP() << "CUDA EP not available.";
  }

  OrtCUDAProviderOptionsV2 provider_options{};
  provider_options.enable_cuda_graph = true;

  IoBindingCase c;
  c.enable_cuda_graph = true;
  c.replay_past_seqlens = {{4}, {5}, {6}, {7}};
  RunIoBindingCase(CudaExecutionProviderWithOptions(&provider_options),
                   kCudaExecutionProvider, true, false, c);
}

// A decoder step captured once is replayed with a new draft tree on every step, so replays must follow the
// tree_parent_ids of each run. Replays skip the host-side validation of eager runs, so the kernels validate each
// sequence on device: a malformed tree yields NaN output rows and stores no K/V, and the next valid replay is exact.
TEST(PagedAttention, CudaGraphReplayFollowsTreeParentIdsOfEachRun) {
  if (DefaultCudaExecutionProvider() == nullptr) {
    GTEST_SKIP() << "CUDA EP not available.";
  }

  OrtCUDAProviderOptionsV2 provider_options{};
  provider_options.enable_cuda_graph = true;

  // Group size 4 selects the portable decode kernel.
  IoBindingCase c;
  c.token_count = 12;
  c.num_heads = 16;
  c.kv_num_heads = 4;
  c.head_size = 128;
  c.past_seqlen = 40;
  c.cumulative_seqlens_q = {0, 12};
  c.irregular_layout = true;
  c.discriminating_attention = true;
  c.enable_cuda_graph = true;
  // The malformed run appends at a different offset, so any K/V it stored would change the cache.
  c.replay_past_seqlens = {{40}, {40}, {40}, {44}, {40}};
  c.attention_metadata = {12, 56, 40};
  c.replay_tree_parent_ids = {
      {-1, 0, 0, 2, 3, 4, 1, 6, 7, 2, 9, 10},
      {-1, 0, 1, 2, 0, 4, 5, 1, 7, 8, 4, 10},
      {-1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10},
      // Self, forward, mid-sequence -2 and out-of-range parents, which an eager run rejects.
      {-1, 1, 2, 3, 3, -2, 1, 40, 7, -7, 9, 10},
      {-1, 0, 0, 2, 3, 4, 1, 6, 7, 2, 9, 10},
  };
  RunIoBindingCase(CudaExecutionProviderWithOptions(&provider_options),
                   kCudaExecutionProvider, true, false, c);
}

TEST(PagedAttention, CudaMalformedSequenceMetadataIsSanitizedWithoutReadback) {
  if (DefaultCudaExecutionProvider() == nullptr) {
    GTEST_SKIP() << "CUDA EP not available.";
  }

  IoBindingCase c;
  c.cumulative_seqlens_q = {0, 1};
  c.past_seqlens = {-4};
  c.block_table = {-2};
  c.allow_malformed_sequence_metadata = true;
  c.skip_reference_check = true;
  c.verify_malformed_cache_unchanged = true;
  c.verify_malformed_output_finite = true;
  RunIoBindingCase(DefaultCudaExecutionProvider(), kCudaExecutionProvider, true, false, c);
}

TEST(PagedAttention, CudaMalformedSequenceMetadataIsSanitizedWithMetadata) {
  if (DefaultCudaExecutionProvider() == nullptr) {
    GTEST_SKIP() << "CUDA EP not available.";
  }

  IoBindingCase c;
  c.cumulative_seqlens_q = {0, 1};
  c.past_seqlens = {-4};
  c.block_table = {-2};
  c.attention_metadata = {1, 1};
  c.allow_malformed_sequence_metadata = true;
  c.skip_reference_check = true;
  c.verify_malformed_cache_unchanged = true;
  c.verify_malformed_output_finite = true;
  RunIoBindingCase(DefaultCudaExecutionProvider(), kCudaExecutionProvider, true, false, c);
}

TEST(PagedAttention, CudaOversizedQueryIsSuppressedWithoutReadback) {
#if defined(USE_FLASH_ATTENTION)
  if (DefaultCudaExecutionProvider() == nullptr) {
    GTEST_SKIP() << "CUDA EP not available.";
  }
  if (GetCudaArchitecture() < 800) {
    GTEST_SKIP() << "Native FlashAttention requires compute capability 8.0 or later.";
  }

  IoBindingCase c;
  c.token_count = 257;
  c.head_size = 128;
  c.block_size = 256;
  c.num_blocks = 1;
  c.max_num_blocks_per_seq = 1;
  c.cumulative_seqlens_q = {0, 257};
  c.past_seqlens = {0};
  c.block_table = {0};
  c.allow_malformed_sequence_metadata = true;
  c.skip_reference_check = true;
  c.verify_malformed_cache_unchanged = true;
  c.verify_malformed_output_finite = true;
  c.verify_malformed_output_zero = true;
  RunIoBindingCase(DefaultCudaExecutionProvider(), kCudaExecutionProvider, true, false, c);
#else
  GTEST_SKIP() << "FlashAttention is not enabled in this build.";
#endif
}

TEST(PagedAttention, CudaGraphOversizedQueryIsSuppressed) {
#if defined(USE_FLASH_ATTENTION)
  if (DefaultCudaExecutionProvider() == nullptr) {
    GTEST_SKIP() << "CUDA EP not available.";
  }
  if (GetCudaArchitecture() < 800) {
    GTEST_SKIP() << "Native FlashAttention requires compute capability 8.0 or later.";
  }

  OrtCUDAProviderOptionsV2 provider_options{};
  provider_options.enable_cuda_graph = true;

  IoBindingCase c;
  c.token_count = 257;
  c.head_size = 128;
  c.block_size = 256;
  c.num_blocks = 1;
  c.max_num_blocks_per_seq = 1;
  c.cumulative_seqlens_q = {0, 257};
  c.replay_past_seqlens = {{0}, {0}, {0}, {0}};
  c.block_table = {0};
  c.attention_metadata = {257, 256};
  c.enable_cuda_graph = true;
  c.allow_malformed_sequence_metadata = true;
  c.skip_reference_check = true;
  c.verify_malformed_cache_unchanged = true;
  c.verify_malformed_output_finite = true;
  c.verify_malformed_output_zero = true;
  RunIoBindingCase(
      CudaExecutionProviderWithOptions(&provider_options),
      kCudaExecutionProvider, true, false, c);
#else
  GTEST_SKIP() << "FlashAttention is not enabled in this build.";
#endif
}

TEST(PagedAttention, CudaRejectsZeroPhysicalCacheBlocks) {
  if (DefaultCudaExecutionProvider() == nullptr) {
    GTEST_SKIP() << "CUDA EP not available.";
  }

  IoBindingCase c;
  c.num_blocks = 0;
  c.max_num_blocks_per_seq = 1;
  c.block_table = {-1};
  c.allow_malformed_sequence_metadata = true;
  c.expected_error = "requires at least one physical cache block";
  RunIoBindingCase(DefaultCudaExecutionProvider(), kCudaExecutionProvider, true, false, c);
}

TEST(PagedAttention, CudaGraphFlashMalformedPageIsMasked) {
#if defined(USE_FLASH_ATTENTION)
#if defined(ORT_UNIT_TEST_ENABLE_DYNAMIC_PLUGIN_EP_USAGE) || defined(ORT_QUICK_BUILD) || defined(EXCLUDE_SM_80)
  GTEST_SKIP() << "This build does not expose the native FlashAttention geometry used by this test.";
#endif
  if (!HasCudaEnvironment(800)) {
    GTEST_SKIP() << "FlashAttention requires a CUDA device with compute capability 8.0 or newer.";
  }

  ScopedEnvironmentVariables scoped_env_vars{
      EnvVarMap{
          {onnxruntime::contrib::attention::kDisableFlashAttention, "0"},
          {onnxruntime::contrib::attention::kDisableMemoryEfficientAttention, "1"},
          {onnxruntime::contrib::attention::kDisableDecoderAttention, "1"},
          {onnxruntime::contrib::attention::kEnableAttentionKernelDebugInfo, "1"},
          {"ORT_ENABLE_XQA", "0"},
          {"ORT_ENABLE_CUDNN_FLASH_ATTENTION", "0"}}};

  OrtCUDAProviderOptionsV2 provider_options{};
  provider_options.enable_cuda_graph = true;

  IoBindingCase malformed;
  malformed.batch_size = 1;
  malformed.token_count = 1;
  malformed.num_heads = 2;
  malformed.kv_num_heads = 1;
  malformed.head_size = 64;
  malformed.block_size = 256;
  malformed.num_blocks = 4;
  malformed.max_num_blocks_per_seq = 4;
  malformed.cumulative_seqlens_q = {0, 1};
  malformed.replay_past_seqlens = {{768}, {768}, {768}, {768}};
  malformed.block_table = {0, malformed.num_blocks, malformed.num_blocks, malformed.num_blocks};
  malformed.attention_metadata = {1, 769};
  malformed.allow_malformed_sequence_metadata = true;
  malformed.skip_reference_check = true;
  malformed.verify_malformed_cache_unchanged = true;
  malformed.verify_malformed_output_finite = true;
  malformed.enable_cuda_graph = true;
  RunIoBindingCase(
      CudaExecutionProviderWithOptions(&provider_options),
      kCudaExecutionProvider, true, false, malformed);
#else
  GTEST_SKIP() << "FlashAttention is not enabled in this build.";
#endif
}

TEST(PagedAttention, Cuda_FlashSplitKvInt8Cache) {
#if defined(USE_FLASH_ATTENTION)
  ScopedEnvironmentVariables scoped_env_vars{
      EnvVarMap{
          {onnxruntime::contrib::attention::kDisableFlashAttention, "0"},
          {onnxruntime::contrib::attention::kDisableMemoryEfficientAttention, "1"},
          {onnxruntime::contrib::attention::kDisableDecoderAttention, "1"},
          {onnxruntime::contrib::attention::kEnableAttentionKernelDebugInfo, "1"}}};

  if (DefaultCudaExecutionProvider() == nullptr) {
    GTEST_SKIP() << "CUDA EP not available.";
  }
  if (GetCudaArchitecture() < 800) {
    GTEST_SKIP() << "Flash Attention requires compute capability 8.0 or later.";
  }

  IoBindingCase c;
  c.batch_size = 2;
  c.num_heads = 2;
  c.kv_num_heads = 1;
  c.head_size = 128;
  c.num_blocks = 32;
  c.max_num_blocks_per_seq = 16;
  c.past_seqlen = 2047;
  c.split_sensitive_values = true;
  c.int8_cache = true;
  c.attention_metadata = {1, 2048, 2048};

  testing::internal::CaptureStdout();
  RunIoBindingCase(DefaultCudaExecutionProvider(), kCudaExecutionProvider, true, false, c);
  const std::string debug_output = testing::internal::GetCapturedStdout();

  EXPECT_NE(debug_output.find("SdpaKernel=FLASH_ATTENTION"), std::string::npos) << debug_output;
  const std::string split_prefix = "NumSplits=";
  const size_t split_pos = debug_output.find(split_prefix);
  ASSERT_NE(split_pos, std::string::npos) << debug_output;
  EXPECT_GT(std::stoi(debug_output.substr(split_pos + split_prefix.size())), 1) << debug_output;
#else
  GTEST_SKIP() << "Flash Attention is not enabled in this build.";
#endif
}

TEST(PagedAttention, Cuda_FlashSplitKvSkipsShortReplayRange) {
#if defined(USE_FLASH_ATTENTION)
  ScopedEnvironmentVariables scoped_env_vars{
      EnvVarMap{
          {onnxruntime::contrib::attention::kDisableFlashAttention, "0"},
          {onnxruntime::contrib::attention::kDisableMemoryEfficientAttention, "1"},
          {onnxruntime::contrib::attention::kDisableDecoderAttention, "1"},
          {onnxruntime::contrib::attention::kEnableCudnnFlashAttention, "0"},
          {onnxruntime::contrib::attention::kEnableAttentionKernelDebugInfo, "1"}}};

  if (DefaultCudaExecutionProvider() == nullptr) {
    GTEST_SKIP() << "CUDA EP not available.";
  }
  if (GetCudaArchitecture() < 800) {
    GTEST_SKIP() << "Flash Attention requires compute capability 8.0 or later.";
  }

  IoBindingCase c;
  c.num_heads = 2;
  c.kv_num_heads = 1;
  c.head_size = 128;
  c.num_blocks = 16;
  c.max_num_blocks_per_seq = 16;
  c.past_seqlen = 127;
  c.attention_metadata = {1, 2048, 128};

  testing::internal::CaptureStdout();
  RunIoBindingCase(DefaultCudaExecutionProvider(), kCudaExecutionProvider, true, false, c);
  const std::string debug_output = testing::internal::GetCapturedStdout();

  EXPECT_NE(debug_output.find("SdpaKernel=FLASH_ATTENTION"), std::string::npos) << debug_output;
  EXPECT_NE(debug_output.find("EffectiveKvLengthBound=2048"), std::string::npos) << debug_output;
  EXPECT_NE(debug_output.find("NumSplits=1"), std::string::npos) << debug_output;
#else
  GTEST_SKIP() << "Flash Attention is not enabled in this build.";
#endif
}

TEST(PagedAttention, Cuda_FlashMultiTokenLongContextDoesNotUseVarlenSplitKv) {
#if defined(USE_FLASH_ATTENTION)
  ScopedEnvironmentVariables scoped_env_vars{
      EnvVarMap{
          {onnxruntime::contrib::attention::kDisableFlashAttention, "0"},
          {onnxruntime::contrib::attention::kDisableMemoryEfficientAttention, "1"},
          {onnxruntime::contrib::attention::kDisableDecoderAttention, "1"},
          {onnxruntime::contrib::attention::kEnableCudnnFlashAttention, "0"},
          {"ORT_ENABLE_XQA", "0"},
          {onnxruntime::contrib::attention::kEnableAttentionKernelDebugInfo, "1"}}};

  if (DefaultCudaExecutionProvider() == nullptr) {
    GTEST_SKIP() << "CUDA EP not available.";
  }
  if (GetCudaArchitecture() < 800) {
    GTEST_SKIP() << "Flash Attention requires compute capability 8.0 or later.";
  }

  IoBindingCase c;
  c.batch_size = 2;
  c.token_count = 8;
  c.num_heads = 2;
  c.kv_num_heads = 1;
  c.head_size = 128;
  c.num_blocks = 16;
  c.max_num_blocks_per_seq = 8;
  c.past_seqlen = 1020;
  c.cumulative_seqlens_q = {0, 4, 8};
  c.attention_metadata = {4, 1024, 1024};

  testing::internal::CaptureStdout();
  RunIoBindingCase(DefaultCudaExecutionProvider(), kCudaExecutionProvider, true, false, c);
  const std::string debug_output = testing::internal::GetCapturedStdout();

  EXPECT_NE(debug_output.find("SdpaKernel=FLASH_ATTENTION"), std::string::npos) << debug_output;
  EXPECT_NE(debug_output.find("NumSplits=1"), std::string::npos) << debug_output;
#else
  GTEST_SKIP() << "Flash Attention is not enabled in this build.";
#endif
}

namespace {

void ExpectSkipSanitizerParity(const IoBindingCase& base_case,
                               const std::string& skip_session_value = "1") {
  std::vector<MLFloat16> default_output;
  std::vector<MLFloat16> default_key_cache;
  std::vector<MLFloat16> default_value_cache;
  IoBindingCase default_case = base_case;
  default_case.skip_input_sanitizer = "0";
  default_case.captured_output = &default_output;
  default_case.captured_key_cache = &default_key_cache;
  default_case.captured_value_cache = &default_value_cache;

  std::vector<MLFloat16> skip_output;
  std::vector<MLFloat16> skip_key_cache;
  std::vector<MLFloat16> skip_value_cache;
  IoBindingCase skip_case = base_case;
  skip_case.skip_input_sanitizer = skip_session_value;
  skip_case.captured_output = &skip_output;
  skip_case.captured_key_cache = &skip_key_cache;
  skip_case.captured_value_cache = &skip_value_cache;

  auto make_ep = [&]() {
    if (base_case.enable_cuda_graph) {
      OrtCUDAProviderOptionsV2 provider_options{};
      provider_options.enable_cuda_graph = true;
      return CudaExecutionProviderWithOptions(&provider_options);
    }
    return DefaultCudaExecutionProvider();
  };

  RunIoBindingCase(make_ep(), kCudaExecutionProvider, true, false, default_case);
  RunIoBindingCase(make_ep(), kCudaExecutionProvider, true, false, skip_case);

  ASSERT_EQ(skip_output.size(), default_output.size());
  ASSERT_EQ(skip_key_cache.size(), default_key_cache.size());
  ASSERT_EQ(skip_value_cache.size(), default_value_cache.size());
  for (size_t i = 0; i < default_output.size(); ++i) {
    EXPECT_EQ(skip_output[i].ToFloat(), default_output[i].ToFloat()) << "output index=" << i;
  }
  for (size_t i = 0; i < default_key_cache.size(); ++i) {
    EXPECT_EQ(skip_key_cache[i].ToFloat(), default_key_cache[i].ToFloat()) << "key_cache index=" << i;
    EXPECT_EQ(skip_value_cache[i].ToFloat(), default_value_cache[i].ToFloat()) << "value_cache index=" << i;
  }
}

}  // namespace

TEST(PagedAttention, Cuda_SkipInputSanitizerRaggedSmallBatchParity) {
  if (DefaultCudaExecutionProvider() == nullptr) {
    GTEST_SKIP() << "CUDA EP not available.";
  }

  IoBindingCase c;
  c.batch_size = 4;
  c.token_count = 6;
  c.num_heads = 2;
  c.kv_num_heads = 1;
  c.head_size = 64;
  c.block_size = 16;
  c.num_blocks = 8;
  c.max_num_blocks_per_seq = 2;
  c.cumulative_seqlens_q = {0, 2, 2, 5, 6};
  c.past_seqlens = {3, 7, 18, 5};
  c.block_table = {3, 7, 1, 5, 0, 4, 2, 6};
  c.irregular_layout = true;

  ExpectSkipSanitizerParity(c);
  c.attention_metadata = {3, 24};
  ExpectSkipSanitizerParity(c);
}

TEST(PagedAttention, Cuda_SkipInputSanitizerRaggedLargeBatchParity) {
  if (DefaultCudaExecutionProvider() == nullptr) {
    GTEST_SKIP() << "CUDA EP not available.";
  }

  constexpr int kBatchSize = 260;
  IoBindingCase c;
  c.batch_size = kBatchSize;
  c.num_heads = 2;
  c.kv_num_heads = 1;
  c.head_size = 8;
  c.block_size = 16;
  c.num_blocks = kBatchSize;
  c.max_num_blocks_per_seq = 1;
  c.irregular_layout = true;
  c.cumulative_seqlens_q.resize(kBatchSize + 1, 0);
  c.past_seqlens.resize(kBatchSize);
  c.block_table.resize(kBatchSize);
  constexpr int kQueryLengths[] = {0, 1, 2, 1};
  for (int b = 0; b < kBatchSize; ++b) {
    const int q_len = kQueryLengths[b % 4];
    c.cumulative_seqlens_q[b + 1] = c.cumulative_seqlens_q[b] + q_len;
    c.past_seqlens[b] = (b * 3) % 12;
    c.block_table[b] = (b * 7 + 3) % kBatchSize;
  }
  c.token_count = c.cumulative_seqlens_q.back();
  c.attention_metadata = {2, 16};

  ExpectSkipSanitizerParity(c);
}

TEST(PagedAttention, Cuda_SkipInputSanitizerCudaGraphReplayChangingLengths) {
  if (DefaultCudaExecutionProvider() == nullptr) {
    GTEST_SKIP() << "CUDA EP not available.";
  }

  IoBindingCase c;
  c.batch_size = 3;
  c.token_count = 4;
  c.num_heads = 2;
  c.kv_num_heads = 1;
  c.head_size = 8;
  c.block_size = 16;
  c.num_blocks = 6;
  c.max_num_blocks_per_seq = 2;
  c.block_table = {2, 5, 0, 3, 1, 4};
  c.replay_past_seqlens = {{1, 3, 2}, {2, 4, 2}, {4, 4, 3}, {5, 6, 4}};
  c.replay_cumulative_seqlens_q = {{0, 1, 1, 4}, {0, 2, 3, 4}, {0, 0, 2, 4}, {0, 1, 2, 4}};
  c.attention_metadata = {3, 16};
  c.enable_cuda_graph = true;

  ExpectSkipSanitizerParity(c);
}

TEST(PagedAttention, Cuda_SkipInputSanitizerEnvFallbackAndSessionOverride) {
  if (DefaultCudaExecutionProvider() == nullptr) {
    GTEST_SKIP() << "CUDA EP not available.";
  }

  ScopedEnvironmentVariables scoped_env_vars{
      EnvVarMap{
          {"ORT_PAGED_ATTENTION_SKIP_SANITIZER", "1"},
          {onnxruntime::contrib::attention::kDisableFlashAttention, "1"},
          {onnxruntime::contrib::attention::kDisableMemoryEfficientAttention, "1"},
          {onnxruntime::contrib::attention::kDisableDecoderAttention, "0"},
          {"ORT_ENABLE_XQA", "0"},
          {"ORT_ENABLE_CUDNN_FLASH_ATTENTION", "0"}}};

  // 1. Valid ragged input with unset session option uses the env var fallback and matches explicit "0".
  IoBindingCase valid_ragged;
  valid_ragged.batch_size = 3;
  valid_ragged.token_count = 3;
  valid_ragged.num_heads = 2;
  valid_ragged.kv_num_heads = 1;
  valid_ragged.head_size = 8;
  valid_ragged.block_size = 16;
  valid_ragged.num_blocks = 3;
  valid_ragged.max_num_blocks_per_seq = 1;
  valid_ragged.cumulative_seqlens_q = {0, 2, 2, 3};
  valid_ragged.past_seqlens = {2, 5, 4};
  valid_ragged.block_table = {2, 0, 1};
  valid_ragged.irregular_layout = true;
  ExpectSkipSanitizerParity(valid_ragged, /*skip_session_value=*/"");

  // 2. When past_seqlens[0] == block_size (256) with query_length == 1 and max_num_blocks_per_seq == 1:
  //    - DerivedSlotResolver bounds-checks block_idx_in_seq (1 >= 1) and skips the cache write safely.
  //    - PagedDecodeSplitKV bounds-checks block_index < max_num_blocks_per_seq, attending safely over
  //      slots 0..255 in block 0 and masking slot 256.
  //    - With sanitizer bypassed via ORT_PAGED_ATTENTION_SKIP_SANITIZER=1 (unset session option),
  //      sequence_validity is null so the output is NOT zero-masked (~0.02f).
  //    - With explicit session option "0" overriding the env var, SanitizeSequenceLengths marks the
  //      sequence invalid and MaskInvalidSequenceOutputs zeroes the output.
  IoBindingCase boundary;
  boundary.batch_size = 1;
  boundary.token_count = 1;
  boundary.num_heads = 1;
  boundary.kv_num_heads = 1;
  boundary.head_size = 8;
  boundary.block_size = 256;
  boundary.num_blocks = 1;
  boundary.max_num_blocks_per_seq = 1;
  boundary.cumulative_seqlens_q = {0, 1};
  boundary.past_seqlens = {256};
  boundary.block_table = {0};
  boundary.attention_metadata = {1, 256};
  boundary.allow_malformed_sequence_metadata = true;
  boundary.skip_reference_check = true;
  boundary.verify_malformed_cache_unchanged = true;
  boundary.verify_malformed_output_finite = true;

  std::vector<MLFloat16> env_fallback_output;
  IoBindingCase env_fallback_case = boundary;
  env_fallback_case.skip_input_sanitizer = "";
  env_fallback_case.captured_output = &env_fallback_output;
  RunIoBindingCase(DefaultCudaExecutionProvider(), kCudaExecutionProvider, true, false, env_fallback_case);
  ASSERT_FALSE(env_fallback_output.empty());
  for (const MLFloat16 v : env_fallback_output) {
    EXPECT_NEAR(v.ToFloat(), 0.02f, 1e-3f);
  }

  IoBindingCase session_override_zero = boundary;
  session_override_zero.skip_input_sanitizer = "0";
  session_override_zero.verify_malformed_output_zero = true;
  RunIoBindingCase(DefaultCudaExecutionProvider(), kCudaExecutionProvider, true, false, session_override_zero);
}

TEST(PagedAttention, Cuda_SkipInputSanitizerRejectsInvalidSessionConfigValue) {
  if (DefaultCudaExecutionProvider() == nullptr) {
    GTEST_SKIP() << "CUDA EP not available.";
  }

  for (const char* invalid_value : {"2", "true", "-1"}) {
    IoBindingCase c;
    c.skip_input_sanitizer = invalid_value;
    c.expected_error = "Invalid value for session.paged_attention.skip_input_sanitizer";
    RunIoBindingCase(DefaultCudaExecutionProvider(), kCudaExecutionProvider, true, false, c);
  }
}

// -----------------------------------------------------------------------------
// cuDNN paged SDPA dispatch tests. The tier follows GroupQueryAttention's cuDNN
// enablement: explicit opt-in via `ORT_ENABLE_CUDNN_FLASH_ATTENTION=1` (also
// settable through the `sdpa_kernel` bit) and auto-on for sm>=90. The kernel is
// decode-only and requires cuDNN >= 9.5. Tests that expect the cuDNN backend to
// actually run skip when the debug output does not show
// SdpaKernel=CUDNN_FLASH_ATTENTION (older cuDNN, unsupported device, etc.);
// tests that verify the fallback path always assert the negative.
// -----------------------------------------------------------------------------
namespace {

// Common decode-shape case used by the cuDNN paged dispatch tests. head_size=96 exercises
// default-scale cache-key canonicalization and keeps us clear of the XQA H256/group=6 case that
// would beat cuDNN paged. The metadata reports max_query_len_bound == 1 and a max_kv_len_bound
// comfortably above past_seqlen + 1.
IoBindingCase MakeCudnnPagedDecodeCase() {
  IoBindingCase c;
  c.num_heads = 8;
  c.kv_num_heads = 1;
  c.head_size = 96;
  c.num_blocks = 4;
  c.max_num_blocks_per_seq = 2;
  c.past_seqlen = 256;
  c.attention_metadata = {1, 512};
  return c;
}

}  // namespace

TEST(PagedAttention, Cuda_CudnnPagedDispatchWhenEnabled) {
  ScopedEnvironmentVariables scoped_env_vars{
      EnvVarMap{
          {onnxruntime::contrib::attention::kEnableCudnnFlashAttention, "1"},
          {onnxruntime::contrib::attention::kEnableAttentionKernelDebugInfo, "1"}}};

  if (DefaultCudaExecutionProvider() == nullptr) {
    GTEST_SKIP() << "CUDA EP not available.";
  }
  if (GetCudaArchitecture() < 800) {
    GTEST_SKIP() << "cuDNN paged SDPA requires compute capability 8.0 or later.";
  }

  const IoBindingCase c = MakeCudnnPagedDecodeCase();

  testing::internal::CaptureStdout();
  RunIoBindingCase(DefaultCudaExecutionProvider(), kCudaExecutionProvider, true, false, c);
  const std::string debug_output = testing::internal::GetCapturedStdout();

  if (debug_output.find("SdpaKernel=CUDNN_FLASH_ATTENTION") == std::string::npos) {
    GTEST_SKIP() << "cuDNN paged SDPA is not runnable in this build/device configuration.\n"
                 << debug_output;
  }
  EXPECT_NE(debug_output.find("EffectiveKvLengthBound=512"), std::string::npos) << debug_output;
  EXPECT_NE(debug_output.find("GqaGroupSize=8"), std::string::npos) << debug_output;
  EXPECT_NE(debug_output.find("CudnnPagedGraphCacheHit=1"), std::string::npos) << debug_output;
}

TEST(PagedAttention, Cuda_CudnnPagedRunsWhenPreferredXqaIsRejected) {
  ScopedEnvironmentVariables common_env_vars{
      EnvVarMap{
          {onnxruntime::contrib::attention::kEnableCudnnFlashAttention, "1"},
          {onnxruntime::contrib::attention::kEnableAttentionKernelDebugInfo, "1"}}};

  if (DefaultCudaExecutionProvider() == nullptr) {
    GTEST_SKIP() << "CUDA EP not available.";
  }
  if (GetCudaArchitecture() < 900) {
    GTEST_SKIP() << "cuDNN paged SDPA requires compute capability 9.0 or later.";
  }

  IoBindingCase c = MakeCudnnPagedDecodeCase();
  c.num_heads = 6;
  c.head_size = 256;

  {
    ScopedEnvironmentVariables disable_xqa{
        EnvVarMap{{"ORT_ENABLE_XQA_NATIVE_KV", "0"}}};
    testing::internal::CaptureStdout();
    RunIoBindingCase(DefaultCudaExecutionProvider(), kCudaExecutionProvider, true, false, c);
    const std::string probe_output = testing::internal::GetCapturedStdout();
    if (probe_output.find("SdpaKernel=CUDNN_FLASH_ATTENTION") == std::string::npos) {
      GTEST_SKIP() << "cuDNN paged SDPA is not runnable for the target XQA shape.\n"
                   << probe_output;
    }
  }

  ScopedEnvironmentVariables reject_xqa{
      EnvVarMap{
          {"ORT_ENABLE_XQA_NATIVE_KV", "1"},
          {"ORT_TEST_ONLY_PAGED_ATTENTION_XQA_SHARED_MEMORY_LIMIT", "0"}}};
  testing::internal::CaptureStdout();
  RunIoBindingCase(DefaultCudaExecutionProvider(), kCudaExecutionProvider, true, false, c);
  const std::string debug_output = testing::internal::GetCapturedStdout();

  EXPECT_NE(debug_output.find("SdpaKernel=CUDNN_FLASH_ATTENTION"), std::string::npos) << debug_output;
  EXPECT_EQ(debug_output.find("SdpaKernel=XQA"), std::string::npos) << debug_output;
  EXPECT_EQ(debug_output.find("SdpaKernel=FLASH_ATTENTION"), std::string::npos) << debug_output;
}

// Regression: cuDNN paged SDPA must survive CUDA graph capture/replay. The `try_build_paged_graph`
// probe is cache-first, and the ORT CUDA EP's two warm-up Runs
// (min_num_runs_before_cuda_graph_capture_ = 2) populate the thread_local plan cache before
// capture begins. During capture and replay, the probe hits the cache and returns true without
// touching cuDNN -- the fused-attention kernel is what the graph captures. A regression that
// (a) invalidates the cache between warm-up and capture, (b) fails to fold `isCapturing` inside
// `try_build_paged_graph`, or (c) attempts a non-capturable cuDNN plan build during capture would
// either crash the capture or silently fall back to FlashAttention on replays. RunIoBindingCase's
// per-Run softmax(QK^T)V reference (2e-3 tolerance, checked per batch x token x head x dim)
// covers numerical corruption of the captured graph.
TEST(PagedAttention, Cuda_CudnnPagedCudaGraphReplay) {
  ScopedEnvironmentVariables scoped_env_vars{
      EnvVarMap{
          {onnxruntime::contrib::attention::kEnableCudnnFlashAttention, "1"},
          {onnxruntime::contrib::attention::kEnableAttentionKernelDebugInfo, "1"}}};

  if (DefaultCudaExecutionProvider() == nullptr) {
    GTEST_SKIP() << "CUDA EP not available.";
  }
  if (GetCudaArchitecture() < 900) {
    GTEST_SKIP() << "cuDNN paged SDPA is only auto-enabled on compute capability 9.0 or later.";
  }

  OrtCUDAProviderOptionsV2 provider_options{};
  provider_options.do_copy_in_default_stream = true;
  provider_options.use_tf32 = false;
  provider_options.enable_cuda_graph = true;

  IoBindingCase c = MakeCudnnPagedDecodeCase();
  c.enable_cuda_graph = true;
  c.irregular_layout = true;
  c.past_seqlen = 511;
  c.block_table = {-1, 3};
  // Five Runs: Runs 1-2 are warm-ups (populate the thread_local plan cache), Run 3 begins capture,
  // Runs 4-5 replay. All Runs share the same PagedGraphParams key (batch / heads / head_size /
  // blocks / block_size / max_num_blocks_per_seq / scale / dtype / handle), so every call to
  // try_build_paged_graph -- warm-up, capturing, replaying -- hits the cached plan. past_seqlen
  // varies across Runs but is not part of the cache key.
  c.replay_past_seqlens = {
      {511},
      {510},
      {509},
      {508},
      {507},
  };

  testing::internal::CaptureStdout();
  RunIoBindingCase(CudaExecutionProviderWithOptions(&provider_options),
                   kCudaExecutionProvider, true, false, c);
  const std::string debug_output = testing::internal::GetCapturedStdout();

  EXPECT_NE(debug_output.find("SdpaKernel=CUDNN_FLASH_ATTENTION"), std::string::npos) << debug_output;
}

TEST(PagedAttention, Cuda_CudnnPagedRespectsGlobalCudnnDisable) {
  // ORT_ENABLE_CUDNN_FLASH_ATTENTION=0 is the shared kill switch for every cuDNN
  // attention path in the CUDA EP: it clears the sdpa_kernel bit AND sets
  // disable_auto_cudnn_flash_attention_, so the sm>=90 auto-on path is also
  // suppressed. The cuDNN paged tier must be inert under this setting on every
  // supported device.
  ScopedEnvironmentVariables scoped_env_vars{
      EnvVarMap{
          {onnxruntime::contrib::attention::kEnableCudnnFlashAttention, "0"},
          {onnxruntime::contrib::attention::kEnableAttentionKernelDebugInfo, "1"}}};

  if (DefaultCudaExecutionProvider() == nullptr) {
    GTEST_SKIP() << "CUDA EP not available.";
  }
  if (GetCudaArchitecture() < 800) {
    GTEST_SKIP() << "PagedAttention CUDA dispatch requires compute capability 8.0 or later.";
  }

  const IoBindingCase c = MakeCudnnPagedDecodeCase();

  testing::internal::CaptureStdout();
  RunIoBindingCase(DefaultCudaExecutionProvider(), kCudaExecutionProvider, true, false, c);
  const std::string debug_output = testing::internal::GetCapturedStdout();

  EXPECT_EQ(debug_output.find("SdpaKernel=CUDNN_FLASH_ATTENTION"), std::string::npos) << debug_output;
}

TEST(PagedAttention, Cuda_CudnnPagedFallsBackWithoutMetadata) {
  // With no attention_metadata the has_metadata_bounds gate is false and cuDNN
  // paged must not fire (it would otherwise require a D->H readback to prove
  // max_query_len == 1 for decode).
  ScopedEnvironmentVariables scoped_env_vars{
      EnvVarMap{
          {onnxruntime::contrib::attention::kEnableCudnnFlashAttention, "1"},
          {onnxruntime::contrib::attention::kEnableAttentionKernelDebugInfo, "1"}}};

  if (DefaultCudaExecutionProvider() == nullptr) {
    GTEST_SKIP() << "CUDA EP not available.";
  }
  if (GetCudaArchitecture() < 800) {
    GTEST_SKIP() << "PagedAttention CUDA dispatch requires compute capability 8.0 or later.";
  }

  IoBindingCase c = MakeCudnnPagedDecodeCase();
  c.attention_metadata.clear();

  testing::internal::CaptureStdout();
  RunIoBindingCase(DefaultCudaExecutionProvider(), kCudaExecutionProvider, true, false, c);
  const std::string debug_output = testing::internal::GetCapturedStdout();

  EXPECT_EQ(debug_output.find("SdpaKernel=CUDNN_FLASH_ATTENTION"), std::string::npos) << debug_output;
}

TEST(PagedAttention, Cuda_CudnnPagedFallsBackForMultiTokenBound) {
  // With batch_size=2 the harness runs one token per sequence, so token_count=2 and metadata's
  // max_query_len_bound=2 clamps to 2 -- not a decode step. cuDNN paged is decode-only and
  // must decline; the cascade then picks XQA / FlashAttention / decoder.
  ScopedEnvironmentVariables scoped_env_vars{
      EnvVarMap{
          {onnxruntime::contrib::attention::kEnableCudnnFlashAttention, "1"},
          {onnxruntime::contrib::attention::kEnableAttentionKernelDebugInfo, "1"}}};

  if (DefaultCudaExecutionProvider() == nullptr) {
    GTEST_SKIP() << "CUDA EP not available.";
  }
  if (GetCudaArchitecture() < 800) {
    GTEST_SKIP() << "PagedAttention CUDA dispatch requires compute capability 8.0 or later.";
  }

  IoBindingCase c = MakeCudnnPagedDecodeCase();
  c.batch_size = 2;
  c.attention_metadata = {2, 512};
  c.block_table.resize(c.batch_size * c.max_num_blocks_per_seq);
  for (int i = 0; i < static_cast<int>(c.block_table.size()); ++i) {
    c.block_table[i] = i % c.num_blocks;
  }

  testing::internal::CaptureStdout();
  RunIoBindingCase(DefaultCudaExecutionProvider(), kCudaExecutionProvider, true, false, c);
  const std::string debug_output = testing::internal::GetCapturedStdout();

  EXPECT_EQ(debug_output.find("SdpaKernel=CUDNN_FLASH_ATTENTION"), std::string::npos) << debug_output;
}

TEST(PagedAttention, Cuda_CudnnPagedFallsBackForQuantizedCache) {
  // int8 KV cache is not supported by the cuDNN paged tier; the eligibility
  // gate rejects it and the cascade continues to XQA / FlashAttention / decoder.
  ScopedEnvironmentVariables scoped_env_vars{
      EnvVarMap{
          {onnxruntime::contrib::attention::kEnableCudnnFlashAttention, "1"},
          {onnxruntime::contrib::attention::kEnableAttentionKernelDebugInfo, "1"}}};

  if (DefaultCudaExecutionProvider() == nullptr) {
    GTEST_SKIP() << "CUDA EP not available.";
  }
  if (GetCudaArchitecture() < 800) {
    GTEST_SKIP() << "PagedAttention CUDA dispatch requires compute capability 8.0 or later.";
  }

  IoBindingCase c = MakeCudnnPagedDecodeCase();
  c.int8_cache = true;

  testing::internal::CaptureStdout();
  RunIoBindingCase(DefaultCudaExecutionProvider(), kCudaExecutionProvider, true, false, c);
  const std::string debug_output = testing::internal::GetCapturedStdout();

  EXPECT_EQ(debug_output.find("SdpaKernel=CUDNN_FLASH_ATTENTION"), std::string::npos) << debug_output;
}

// Regression: cuDNN 9.12's paged SDPA planner requires
// `max_seq_len_kv == max_num_blocks_per_seq * block_size`. The decode benchmark
// (contrib B:1/nH:16/nKV:16/H:128/past:512) allocates one extra page over the
// past bound (`(past+1+block_size-1)/block_size + 1 = 4` blocks), so the
// unaligned metadata bound (past+1 = 513) exercises the case where
// `max_num_blocks_per_seq * block_size > max_kv_len_bound`. Without the
// alignment fix in `run_paged`, cuDNN silently fails `graph->build()`.
TEST(PagedAttention, Cuda_CudnnPagedBuildsWhenPageTableOverAllocated) {
  ScopedEnvironmentVariables scoped_env_vars{
      EnvVarMap{
          {onnxruntime::contrib::attention::kEnableCudnnFlashAttention, "1"},
          {onnxruntime::contrib::attention::kEnableAttentionKernelDebugInfo, "1"}}};

  if (DefaultCudaExecutionProvider() == nullptr) {
    GTEST_SKIP() << "CUDA EP not available.";
  }
  if (GetCudaArchitecture() < 900) {
    GTEST_SKIP() << "cuDNN paged SDPA is only auto-enabled on compute capability 9.0 or later.";
  }

  // Shape-independent capability probe: does cuDNN paged fire on the aligned baseline shape? If we
  // decide "cuDNN paged is available in this build/device" from the same run that also tests the
  // alignment invariant, a regression in that invariant makes run_paged return false and the test
  // silently skips instead of failing. Use a known-good shape here so the only reason the
  // over-allocated case below can miss the cuDNN marker is the alignment invariant itself.
  {
    const IoBindingCase probe = MakeCudnnPagedDecodeCase();
    testing::internal::CaptureStdout();
    RunIoBindingCase(DefaultCudaExecutionProvider(), kCudaExecutionProvider, true, false, probe);
    const std::string probe_output = testing::internal::GetCapturedStdout();
    if (probe_output.find("SdpaKernel=CUDNN_FLASH_ATTENTION") == std::string::npos) {
      GTEST_SKIP() << "cuDNN paged SDPA is not runnable in this build/device configuration.\n"
                   << probe_output;
    }
  }

  // Regression case: over-allocate the page table so `max_num_blocks_per_seq * block_size` exceeds
  // the reported `max_kv_len_bound`. cuDNN 9.12's planner rejects any smaller value than the page
  // capacity for max_seq_len_kv, so a working `run_paged` must round the metadata bound up before
  // building. If that round-up is ever removed, this case fails the ASSERT_NE on the cuDNN marker
  // below rather than silently falling back to FlashAttention/MEA.
  IoBindingCase c = MakeCudnnPagedDecodeCase();
  c.num_heads = 16;
  c.kv_num_heads = 16;
  c.head_size = 128;
  c.past_seqlen = 512;
  c.max_num_blocks_per_seq = 4;  // Reserves 4 * 256 = 1024 slots.
  c.num_blocks = 5;
  c.attention_metadata = {1, 513};  // Bound is past+1 -- not a page multiple.

  testing::internal::CaptureStdout();
  RunIoBindingCase(DefaultCudaExecutionProvider(), kCudaExecutionProvider, true, false, c);
  const std::string debug_output = testing::internal::GetCapturedStdout();

  // The capability probe above already confirmed cuDNN paged is runnable on this build/device, so a
  // missing marker here can only mean the alignment round-up in `run_paged` regressed. Hard-assert
  // rather than skip.
  ASSERT_NE(debug_output.find("SdpaKernel=CUDNN_FLASH_ATTENTION"), std::string::npos)
      << "Alignment regression: cuDNN paged fired on the aligned baseline case but not on the "
         "over-allocated page-table case. `run_paged` is no longer rounding max_seq_len_kv up to "
         "`max_num_blocks_per_seq * block_size` before feeding cuDNN. Debug output:\n"
      << debug_output;
  // EffectiveKvLengthBound pins the *un*aligned metadata bound (past+1 = 513) that the CUDA EP
  // reports; the fact that the graph compiled at all is the observable proof that `run_paged`
  // coarsened it to `max_num_blocks_per_seq * block_size = 1024` before build. GqaGroupSize=1
  // catches the MHA-vs-GQA plumbing.
  EXPECT_NE(debug_output.find("EffectiveKvLengthBound=513"), std::string::npos) << debug_output;
  EXPECT_NE(debug_output.find("GqaGroupSize=1"), std::string::npos) << debug_output;
}

// Regression: cuDNN paged SDPA must serve batch>1 with unequal past_seqlens per sequence and a
// GQA layout (num_heads > kv_num_heads with num_heads % kv_num_heads == 0). This exercises the
// per-batch KV padding-mask input (LaunchGetSeqlensKV) with non-uniform values -- a bug there
// would either mask valid keys or read past the cache without a shape-level failure.
TEST(PagedAttention, Cuda_CudnnPagedBatchGqaUnequalPastSeqlens) {
  ScopedEnvironmentVariables scoped_env_vars{
      EnvVarMap{
          {onnxruntime::contrib::attention::kEnableCudnnFlashAttention, "1"},
          {onnxruntime::contrib::attention::kEnableAttentionKernelDebugInfo, "1"}}};

  if (DefaultCudaExecutionProvider() == nullptr) {
    GTEST_SKIP() << "CUDA EP not available.";
  }
  if (GetCudaArchitecture() < 900) {
    GTEST_SKIP() << "cuDNN paged SDPA is only auto-enabled on compute capability 9.0 or later.";
  }

  IoBindingCase c = MakeCudnnPagedDecodeCase();
  c.batch_size = 2;
  c.num_heads = 8;
  c.kv_num_heads = 1;
  c.head_size = 128;
  c.past_seqlen = 512;           // Harness upper bound; per-sequence lengths come from replay_past_seqlens.
  c.max_num_blocks_per_seq = 4;  // 4 * 256 = 1024 slots per sequence, covers unequal past_seqlens.
  c.num_blocks = 8;
  c.attention_metadata = {1, 1024};  // aligned: max_num_blocks_per_seq * block_size.
  c.replay_past_seqlens = {{200, 500}};
  c.block_table.resize(c.batch_size * c.max_num_blocks_per_seq);
  for (int i = 0; i < static_cast<int>(c.block_table.size()); ++i) {
    c.block_table[i] = i % c.num_blocks;
  }

  testing::internal::CaptureStdout();
  RunIoBindingCase(DefaultCudaExecutionProvider(), kCudaExecutionProvider, true, false, c);
  const std::string debug_output = testing::internal::GetCapturedStdout();
  if (debug_output.find("SdpaKernel=CUDNN_FLASH_ATTENTION") == std::string::npos) {
    GTEST_SKIP() << "cuDNN paged SDPA is not runnable in this build/device configuration.\n"
                 << debug_output;
  }
  EXPECT_NE(debug_output.find("EffectiveKvLengthBound=1024"), std::string::npos) << debug_output;
  EXPECT_NE(debug_output.find("GqaGroupSize=8"), std::string::npos) << debug_output;
}

// bf16 decode coverage. is_bf16 flips the graph's dtype tensors from fp16 to bf16 and hashes to a
// different cache entry; the fp16 tests do not touch that code path.
TEST(PagedAttention, Cuda_CudnnPagedBf16Decode) {
  ScopedEnvironmentVariables scoped_env_vars{
      EnvVarMap{
          {onnxruntime::contrib::attention::kEnableCudnnFlashAttention, "1"},
          {onnxruntime::contrib::attention::kEnableAttentionKernelDebugInfo, "1"}}};

  if (DefaultCudaExecutionProvider() == nullptr) {
    GTEST_SKIP() << "CUDA EP not available.";
  }
  if (GetCudaArchitecture() < 900) {
    GTEST_SKIP() << "cuDNN paged SDPA is only auto-enabled on compute capability 9.0 or later.";
  }

  IoBindingCase c = MakeCudnnPagedDecodeCase();
  c.bf16_query = true;

  testing::internal::CaptureStdout();
  RunIoBindingCase(DefaultCudaExecutionProvider(), kCudaExecutionProvider, true, false, c);
  const std::string debug_output = testing::internal::GetCapturedStdout();
  if (debug_output.find("SdpaKernel=CUDNN_FLASH_ATTENTION") == std::string::npos) {
    GTEST_SKIP() << "cuDNN paged SDPA is not runnable in this build/device configuration.\n"
                 << debug_output;
  }
  EXPECT_NE(debug_output.find("EffectiveKvLengthBound=512"), std::string::npos) << debug_output;
  EXPECT_NE(debug_output.find("GqaGroupSize=8"), std::string::npos) << debug_output;
}

TEST(PagedAttention, WebGpu_AliasedCache_IOBinding) {
  if (DefaultWebGpuExecutionProvider() == nullptr) {
    GTEST_SKIP() << "WebGPU EP not available.";
  }
  RunIoBindingCase(DefaultWebGpuExecutionProvider(), kWebGpuExecutionProvider, true);
}

TEST(PagedAttention, WebGpu_NonAliasedCache_IOBinding) {
  if (DefaultWebGpuExecutionProvider() == nullptr) {
    GTEST_SKIP() << "WebGPU EP not available.";
  }
  RunIoBindingCase(DefaultWebGpuExecutionProvider(), kWebGpuExecutionProvider, false);
}

TEST(PagedAttention, WebGpu_OmittedCacheOutputs_IOBinding) {
  if (DefaultWebGpuExecutionProvider() == nullptr) {
    GTEST_SKIP() << "WebGPU EP not available.";
  }
  RunIoBindingCase(DefaultWebGpuExecutionProvider(), kWebGpuExecutionProvider, false, true);
}

TEST(PagedAttention, WebGpu_RejectsShortRotaryCache) {
  auto webgpu_ep = DefaultWebGpuExecutionProvider();
  if (webgpu_ep == nullptr) {
    GTEST_SKIP() << "WebGPU EP not available.";
  }

  constexpr int token_count = 1;
  constexpr int num_heads = 1;
  constexpr int kv_num_heads = 1;
  constexpr int head_size = 16;
  constexpr int hidden_size = num_heads * head_size;
  constexpr int block_size = 256;
  constexpr int past_seqlen = 4;
  constexpr int rotary_cache_length = 4;
  constexpr int cache_elems = block_size * kv_num_heads * head_size;

  OpTester test("PagedAttention", 1, kMSDomain);
  test.AddAttribute<int64_t>("num_heads", num_heads);
  test.AddAttribute<int64_t>("kv_num_heads", kv_num_heads);
  test.AddAttribute<int64_t>("do_rotary", 1);
  test.AddInput<MLFloat16>("query", {token_count, hidden_size}, std::vector<MLFloat16>(hidden_size, MLFloat16(0.02f)));
  test.AddInput<MLFloat16>("key", {token_count, hidden_size}, std::vector<MLFloat16>(hidden_size, MLFloat16(0.03f)));
  test.AddInput<MLFloat16>("value", {token_count, hidden_size}, std::vector<MLFloat16>(hidden_size, MLFloat16(0.04f)));
  test.AddInput<MLFloat16>("key_cache", {1, block_size, kv_num_heads, head_size},
                           std::vector<MLFloat16>(cache_elems, MLFloat16(0.01f)));
  test.AddInput<MLFloat16>("value_cache", {1, block_size, kv_num_heads, head_size},
                           std::vector<MLFloat16>(cache_elems, MLFloat16(0.02f)));
  test.AddInput<int32_t>("cumulative_sequence_length", {2}, {0, token_count});
  test.AddInput<int32_t>("past_seqlens", {1}, {past_seqlen});
  test.AddInput<int32_t>("block_table", {1, 1}, {0});
  test.AddInput<MLFloat16>("cos_cache", {rotary_cache_length, head_size / 2},
                           std::vector<MLFloat16>(rotary_cache_length * head_size / 2, MLFloat16(1.0f)));
  test.AddInput<MLFloat16>("sin_cache", {rotary_cache_length, head_size / 2},
                           std::vector<MLFloat16>(rotary_cache_length * head_size / 2, MLFloat16(0.0f)));
  test.AddOutput<MLFloat16>("output", {token_count, hidden_size}, std::vector<MLFloat16>(hidden_size));
  test.AddOutput<MLFloat16>("key_cache_out", {1, block_size, kv_num_heads, head_size},
                            std::vector<MLFloat16>(cache_elems));
  test.AddOutput<MLFloat16>("value_cache_out", {1, block_size, kv_num_heads, head_size},
                            std::vector<MLFloat16>(cache_elems));

  std::vector<std::unique_ptr<IExecutionProvider>> execution_providers;
  execution_providers.push_back(std::move(webgpu_ep));
  test.Run(OpTester::ExpectResult::kExpectFailure, "cos_cache dimension 0", {}, nullptr, &execution_providers);
}

// Decode tier: single batch, single new Q token, non-zero past. The FA
// tier selector uses `sequence_length_ < 32` → split-reduce path.
TEST(PagedAttention, EndToEnd_Decode_SingleBatch_WithPast) {
  EndToEndCase c{};
  c.batch_size = 1;
  c.token_count = 1;
  c.cumulative_seqlens_q = {0, 1};
  c.past_seqlens = {4};  // total_kv_len = 5
  c.block_table = {0};
  RunEndToEndCaseOnAvailableProviders(c);
}

// Prefill tier: single batch, multiple new Q tokens, zero past. Exercises
// causal masking across new tokens.
TEST(PagedAttention, EndToEnd_Prefill_SingleBatch_NoPast) {
  EndToEndCase c{};
  c.batch_size = 1;
  c.token_count = 4;
  c.cumulative_seqlens_q = {0, 4};
  c.past_seqlens = {0};
  c.block_table = {0};
  RunEndToEndCaseOnAvailableProviders(c);
}

TEST(PagedAttention, EndToEnd_Prefill_PagedFlashAttention) {
  EndToEndCase c{};
  c.batch_size = 1;
  c.token_count = 32;
  c.cumulative_seqlens_q = {0, 32};
  c.past_seqlens = {0};
  c.block_table = {0};
  RunEndToEndCaseOnAvailableProviders(c);
}

// Multi-batch decode with differing past lengths — exercises variable-length
// packing across batches.
TEST(PagedAttention, EndToEnd_Decode_MultiBatch_VariablePast) {
  EndToEndCase c{};
  c.batch_size = 2;
  c.token_count = 2;  // one new Q per batch
  c.num_blocks = 3;
  c.cumulative_seqlens_q = {0, 1, 2};
  c.past_seqlens = {3, 6};  // total_kv_len = 4 and 7 respectively
  c.block_table = {0, 2};   // seq 0 → block 0, seq 1 → block 2
  RunEndToEndCaseOnAvailableProviders(c);
}

// GQA (num_heads > kv_num_heads): broadcasts each KV head across gqa_factor
// query heads. Verifies the head-index mapping matches FA's convention.
TEST(PagedAttention, EndToEnd_Decode_GQA) {
  EndToEndCase c{};
  c.batch_size = 1;
  c.token_count = 1;
  c.num_heads = 2;
  c.kv_num_heads = 1;  // GQA broadcast factor = 2
  c.cumulative_seqlens_q = {0, 1};
  c.past_seqlens = {3};
  c.block_table = {0};
  RunEndToEndCaseOnAvailableProviders(c);
}

// Empty-token fast path: the output is empty and cache outputs must still
// preserve the input cache contents in OpTester's non-aliased allocation path.
TEST(PagedAttention, EndToEnd_EmptyTokens_CopyCaches) {
  EndToEndCase c{};
  c.batch_size = 1;
  c.token_count = 0;
  c.cumulative_seqlens_q = {0, 0};
  c.past_seqlens = {0};
  c.block_table = {0};
  RunEndToEndCaseOnAvailableProviders(c);
}

// Mixed variable-length prefill (seq 0: 3 tokens, seq 1: 2 tokens) with
// non-zero past on both — the most realistic paged-attention scenario.
TEST(PagedAttention, EndToEnd_MixedPrefillDecode_MultiBatch_VariablePast) {
  EndToEndCase c{};
  c.batch_size = 2;
  c.token_count = 5;
  c.num_heads = 2;
  c.kv_num_heads = 1;  // GQA
  c.num_blocks = 3;
  c.cumulative_seqlens_q = {0, 3, 5};
  c.past_seqlens = {2, 4};
  c.block_table = {0, 2};
  RunEndToEndCaseOnAvailableProviders(c);
}

// Varlen prefill above the fused-paged-prefill gate: max_seqlen_q >= 32 and
// B * max_seqlen_q != token_count. Exercises the WebGPU fused shader's
// q_varlen=1 code path (raw-packed Q read via cumulative_seqlens_q). Uses
// head_size = 128 to match the shared-memory tile the shader is sized for.
TEST(PagedAttention, EndToEnd_Prefill_MultiBatch_Varlen_Fused) {
  EndToEndCase c{};
  c.batch_size = 2;
  c.token_count = 48;  // seq 0: 32 tokens, seq 1: 16 tokens
  c.num_heads = 2;
  c.kv_num_heads = 2;  // MHA (n_reps = 1)
  c.head_size = 128;
  c.num_blocks = 3;
  c.cumulative_seqlens_q = {0, 32, 48};
  c.past_seqlens = {0, 0};
  c.block_table = {0, 2};
  RunEndToEndCaseOnAvailableProviders(c);
}

// The same at larger head sizes, where several lanes share each packed Q row. 144 does not divide by 32.
TEST(PagedAttention, EndToEnd_Prefill_MultiBatch_Varlen_SharedRows) {
  for (const int head_size : {144, 256}) {
    SCOPED_TRACE(head_size);
    EndToEndCase c{};
    c.batch_size = 2;
    c.token_count = 130;  // seq 0: 80 tokens, seq 1: 50 tokens
    c.num_heads = 4;
    c.kv_num_heads = 2;
    c.head_size = head_size;
    c.num_blocks = 3;
    c.cumulative_seqlens_q = {0, 80, 130};
    c.past_seqlens = {0, 0};
    c.block_table = {0, 2};
    RunEndToEndCaseOnAvailableProviders(c);
  }
}

// Fused paged prefill across a block boundary. block_size == max_k_step (32
// for fp16 head_size <= 128) is the tightest configuration
// CanApplyFlashAttentionPagedPrefill accepts. token_count = 64 spans two paged
// blocks, and block_table = {3, 1} makes the two logical pages map to
// non-adjacent physical blocks — any indexing bug that assumes physical
// adjacency of consecutive logical pages will fail here (see the alignment
// invariant note at the top of flash_attention_paged_prefill.wgsl.template).
TEST(PagedAttention, EndToEnd_Prefill_FusedPrefill_BlockBoundaryCrossing) {
  EndToEndCase c{};
  c.batch_size = 1;
  c.token_count = 64;  // >= 32 for fused prefill; spans 2 blocks of 32
  c.num_heads = 2;
  c.kv_num_heads = 2;  // MHA
  c.head_size = 128;
  c.block_size = 32;
  c.num_blocks = 5;
  c.max_num_blocks_per_seq = 2;
  c.cumulative_seqlens_q = {0, 64};
  c.past_seqlens = {0};
  c.block_table = {3, 1};  // logical page 0 -> phys 3, page 1 -> phys 1
  RunEndToEndCaseOnAvailableProviders(c);
}

// Direct paged decode with a KV history that crosses a block boundary. Uses
// block_size = 32 and past = 40 so total KV = 41 spans two paged blocks;
// block_table = {4, 1} makes the two logical pages non-contiguous, catching
// any indexing bug in the per-slot block_table lookup inside
// flash_attention_paged_decode_qkv.wgsl.template.
TEST(PagedAttention, EndToEnd_Decode_BlockBoundaryCrossing) {
  EndToEndCase c{};
  c.batch_size = 1;
  c.token_count = 1;  // decode: one new Q token
  c.num_heads = 1;
  c.kv_num_heads = 1;
  c.head_size = 8;
  c.block_size = 32;
  c.num_blocks = 5;
  c.max_num_blocks_per_seq = 2;
  c.cumulative_seqlens_q = {0, 1};
  c.past_seqlens = {40};   // total KV = 41 slots, spans 2 blocks of 32
  c.block_table = {4, 1};  // logical page 0 -> phys 4, page 1 -> phys 1
  RunEndToEndCaseOnAvailableProviders(c);
}

// Force the CanApplyFlashAttentionPagedPrefill *reject* branch. With fp16 head_size
// 128, max_k_step is 32, so block_size 16 fails the block_size >= max_k_step
// guard. PagedAttention must then take the gather-then-flash cascade (the
// merged #31611 code path). Verifies output parity against the reference in
// the fallback path, locking down the reject-boundary so a future refactor
// of CanApplyFlashAttentionPagedPrefill can't silently change it.
TEST(PagedAttention, EndToEnd_Prefill_ForcedFallback_BlockSizeBelowMaxKStep) {
  EndToEndCase c{};
  c.batch_size = 1;
  c.token_count = 64;  // prefill (>= 32)
  c.num_heads = 2;
  c.kv_num_heads = 2;  // MHA
  c.head_size = 128;
  c.block_size = 16;  // < max_k_step (=32 for fp16 head_size<=128) => rejected
  c.num_blocks = 8;
  c.max_num_blocks_per_seq = 4;  // 64 tokens / 16 slots per block
  c.cumulative_seqlens_q = {0, 64};
  c.past_seqlens = {0};
  c.block_table = {3, 1, 5, 2};  // non-contiguous physical pages
  RunEndToEndCaseOnAvailableProviders(c);
}

// Fused paged prefill under GQA + nonzero past, with non-contiguous physical
// pages. Combines conditions the existing fused-prefill tests cover
// separately: fused path (max_seqlen_q >= 32), num_heads > kv_num_heads,
// past_seqlens != 0, and a block_table whose physical page order does not
// match the logical order. Locks the fused shader's kv_head_idx =
// head_idx / uniforms.n_reps mapping and the causal-mask past-offset
// derivation on the same shape.
TEST(PagedAttention, EndToEnd_Prefill_FusedPrefill_GQA_WithPast) {
  EndToEndCase c{};
  c.batch_size = 1;
  c.token_count = 32;  // prefill: max_seqlen_q >= 32 fires fused shader
  c.num_heads = 4;
  c.kv_num_heads = 2;  // GQA (n_reps = 2)
  c.head_size = 128;
  c.block_size = 32;  // == max_k_step for fp16 head_size <= 128 (min alignment)
  c.num_blocks = 6;
  c.max_num_blocks_per_seq = 3;  // covers total KV = 64 tokens across 2 blocks
  c.cumulative_seqlens_q = {0, 32};
  c.past_seqlens = {32};      // nonzero past
  c.block_table = {5, 2, 0};  // non-contiguous physical pages
  RunEndToEndCaseOnAvailableProviders(c);
}

#ifdef USE_WEBGPU
TEST(PagedAttention, WebGpu_Prefill_SplitKv_UnequalPast) {
  for (const auto& [head_size, query_length] : {std::pair{256, 32}, std::pair{256, 33}, std::pair{128, 33}}) {
    SCOPED_TRACE(head_size);
    SCOPED_TRACE(query_length);
    auto ep = DefaultWebGpuExecutionProvider();
    if (!ep || !IsNvidiaWebGpuProvider(*ep)) {
      GTEST_SKIP() << "Paged prefill split-K requires an NVIDIA WebGPU adapter.";
    }
    EndToEndCase c{};
    c.batch_size = 2;
    c.token_count = 2 * query_length;
    c.num_heads = 6;
    c.kv_num_heads = 1;
    c.head_size = head_size;
    c.block_size = 256;
    c.num_blocks = 19;
    c.max_num_blocks_per_seq = 17;
    c.cumulative_seqlens_q = {0, query_length, 2 * query_length};
    c.is_causal = query_length == 33;
    // The causal query tile straddles the KV split at 4096. Real scores
    // match the FP16 mask sentinel, so masked future values expose leakage.
    c.past_seqlens = {c.is_causal ? 4080 : 4096, 0};
    c.inputs = c.is_causal ? EndToEndInputs::LowestFp16Scores : EndToEndInputs::PageAndHeadValues;
    c.scale = c.is_causal ? 1.0f : 0.0f;
    c.block_table.assign(34, 0);
    // Reverse the long sequence's pages; the short sequence uses its own page.
    std::iota(c.block_table.rbegin() + 17, c.block_table.rend(), 0);
    c.block_table[17] = 18;
    const FlashAttentionProgramTrace trace{*ep, query_length == 33};
    RunEndToEndCase(c, std::move(ep), trace.Options());
    trace.Check({"FlashAttentionPagedPrefill", "FlashAttentionPagedDecodeVxReduce"});
  }
}

TEST(PagedAttention, WebGpu_Prefill_LargeChunk_Gqa_PageAndQueryTails) {
  for (const int head_size : {128, 256}) {
    SCOPED_TRACE(head_size);
    auto ep = DefaultWebGpuExecutionProvider();
    if (!ep) {
      GTEST_SKIP() << "WebGPU is not available";
    }
    EndToEndCase c{};
    c.token_count = 257;
    c.num_heads = 4;
    c.kv_num_heads = 2;
    c.head_size = head_size;
    c.block_size = 256;
    c.num_blocks = 5;
    c.max_num_blocks_per_seq = 3;
    c.cumulative_seqlens_q = {0, 257};
    c.past_seqlens = {510};
    c.block_table = {4, 1, 3};
    c.is_causal = head_size == 128;
    c.inputs = EndToEndInputs::PageAndHeadValues;
    RunEndToEndCase(c, std::move(ep));
  }
}

TEST(PagedAttention, WebGpu_Prefill_LocalWindow_LargeScores) {
  auto ep = DefaultWebGpuExecutionProvider();
  if (!ep) {
    GTEST_SKIP() << "WebGPU is not available";
  }
  EndToEndCase c{};
  c.token_count = 32;  // Windowed prefill gathers KV for dense attention below the matrix threshold.
  c.head_size = 256;
  c.local_window_size = 1;
  c.inputs = EndToEndInputs::LargeScores;
  c.cumulative_seqlens_q = {0, 32};
  c.past_seqlens = {0};
  c.block_table = {1};
  RunEndToEndCase(c, std::move(ep));
}

void TestWebGpuPagedMatrixTileSmallPages(int local_window_size) {
  for (const int block_size : {64, 128}) {
    SCOPED_TRACE(block_size);
    auto ep = DefaultWebGpuExecutionProvider();
    if (!ep) {
      GTEST_SKIP() << "WebGPU is not available";
    }
    EndToEndCase c{};
    c.token_count = 257;
    c.num_heads = 4;
    c.kv_num_heads = 2;
    c.head_size = 256;
    c.block_size = block_size;
    c.cumulative_seqlens_q = {0, 257};
    c.past_seqlens = {126};
    c.is_causal = block_size == 64;
    c.local_window_size = local_window_size;
    c.inputs = EndToEndInputs::PageAndHeadValues;
    // The 128-key matrix tile must respect noncontiguous 64-key pages.
    // The final page has one unused key and the final query tile has one row.
    if (block_size == 64) {
      c.num_blocks = 8;
      c.max_num_blocks_per_seq = 6;
      c.block_table = {7, 1, 6, 0, 4, 2};
    } else {
      c.num_blocks = 5;
      c.max_num_blocks_per_seq = 3;
      c.block_table = {4, 1, 3};
    }
    const bool expect_matrix = SupportsMixedPrecisionPrefill(*ep);
    const FlashAttentionProgramTrace trace{*ep, block_size == 64 && local_window_size > 0};
    RunEndToEndCase(c, std::move(ep), trace.Options());
    if (expect_matrix) {
      trace.Check({"FlashAttentionPagedPrefillSubgroupMatrix"});
    } else {
      trace.Check({"PagedAttentionGatherKV", "FlashAttention"}, "FlashAttentionPagedPrefillSubgroupMatrix");
    }
  }
}

TEST(PagedAttention, WebGpu_Prefill_MatrixTile_SmallPages) {
  TestWebGpuPagedMatrixTileSmallPages(-1);
}

TEST(PagedAttention, WebGpu_Prefill_MatrixTile_LocalWindow) {
  TestWebGpuPagedMatrixTileSmallPages(65);
}

TEST(PagedAttention, WebGpu_Prefill_AlignedChunk_Gqa_WithPast) {
  auto ep = DefaultWebGpuExecutionProvider();
  if (!ep) {
    GTEST_SKIP() << "WebGPU is not available";
  }
  IoBindingCase c{};
  c.token_count = 256;
  c.num_heads = 4;
  c.kv_num_heads = 2;
  c.head_size = 256;
  c.num_blocks = 4;
  c.max_num_blocks_per_seq = 2;
  c.past_seqlen = 256;
  c.block_table = {3, 1};
  c.attention_metadata = {256, 512, 512};
  const bool expect_matrix = SupportsMixedPrecisionPrefill(*ep);
  const FlashAttentionProgramTrace trace{*ep};
  RunIoBindingCase(std::move(ep), kWebGpuExecutionProvider, true, false, c, trace.Options());
  if (expect_matrix) {
    trace.Check({"FlashAttentionPagedPrefillSubgroupMatrix"});
  } else {
    trace.Check({"FlashAttentionPagedPrefill"}, "FlashAttentionPagedPrefillSubgroupMatrix");
  }
}
#endif

namespace {

// Whether the adapter can run FlashAttentionPagedDecodeMatrix.
bool SupportsPagedDecodeMatrix() {
#if defined(USE_WEBGPU) && !defined(ORT_USE_EP_API_ADAPTERS)
  auto ep = DefaultWebGpuExecutionProvider();
  const auto& gpu = webgpu::WebGpuContextFactory::GetContext(ep->GetDeviceId());
  const auto& adapter = gpu.AdapterInfo();
  const auto& configs = gpu.SubgroupMatrixConfigs();
  return gpu.DeviceHasFeature(wgpu::FeatureName::Subgroups) &&
         gpu.DeviceHasFeature(wgpu::FeatureName::ChromiumExperimentalSubgroupMatrix) &&
         gpu.Instance().HasWGSLLanguageFeature(wgpu::WGSLLanguageFeatureName::SubgroupId) &&
         webgpu::detail::SelectSubgroupMatrixConfigFromAdapterConfigs(
             {configs.configs, configs.configCount}, adapter.subgroupMinSize, adapter.subgroupMaxSize,
             gpu.DeviceHasFeature(wgpu::FeatureName::SubgroupSizeControl),
             {{wgpu::SubgroupMatrixComponentType::F16, wgpu::SubgroupMatrixComponentType::F32, 8, 8, 8, 32, false}})
             .has_value();
#else
  return false;
#endif
}

// Paged decode calls with up to 16 new tokens. On GPUs with 8x8x8 subgroup matrices these take
// FlashAttentionPagedDecodeMatrix.
struct DecodeCase {
  int num_heads = 24;
  int kv_num_heads = 4;
  int head_size = 256;
  int block_size = 256;
  int past = 0;
  int tokens = 1;
  int local_window_size = -1;
  bool is_causal = true;
  bool large_qk = false;   // Q.K terms that overflow f16 when summed but cancel in f32
  int logical_blocks = 0;  // 0: just enough for this call
  // A nonzero value replaces maxStorageBufferBindingSize for this call, which then also checks which kernel ran.
  uint64_t max_binding_size = 0;
  bool eight_bindings = false;  // with max_binding_size, also limits the call to 8 storage bindings
};

// Deterministic value in [-1, 1).
float HashUnit(int a, int b, int c, int stream) {
  uint32_t h = 0x9E3779B9u * static_cast<uint32_t>(stream + 1);
  for (const int i : {a, b, c}) {
    h ^= static_cast<uint32_t>(i) + 0x7F4A7C15u + (h << 6) + (h >> 2);
    h *= 0x85EBCA6Bu;
    h ^= h >> 13;
  }
  h *= 0xC2B2AE35u;
  h ^= h >> 16;
  return static_cast<float>(h >> 8) * (2.0f / 16777216.0f) - 1.0f;
}

int DecodeCapacity(const DecodeCase& c) {
  const int blocks = c.logical_blocks > 0 ? c.logical_blocks : (c.past + c.tokens + c.block_size - 1) / c.block_size;
  return blocks * c.block_size;
}

// Strong keys next to each row's first and last key and at split and page edges, so a key taken or dropped
// there moves the output well past the tolerance.
std::vector<bool> DecodeProbes(const DecodeCase& c) {
  const int capacity = DecodeCapacity(c);
  std::vector<bool> probe(capacity, false);
  const auto mark = [&](int center) {
    for (int p = std::max(0, center - 2); p <= std::min(capacity - 1, center + 2); ++p) {
      probe[p] = true;
    }
  };
  for (int t = 0; t < c.tokens; ++t) {
    mark(c.past + t);
    if (c.local_window_size > 0) {
      mark(c.past + t + 1 - c.local_window_size);
    }
  }
  for (int p = 64; p < capacity; p += 64) {
    probe[p - 1] = true;
    probe[p] = true;
  }
  return probe;
}

// Runs one call on the WebGPU EP and checks it against an f64 reference. Unused cache slots hold keys that
// would win the softmax, so a key read past a row's range fails the check.
void RunDecodeCase(const DecodeCase& c, const std::vector<bool>& probe, std::vector<MLFloat16>* out = nullptr) {
  SCOPED_TRACE(MakeString("heads=", c.num_heads, "/", c.kv_num_heads, " head_size=", c.head_size, " block=",
                          c.block_size, " past=", c.past, " tokens=", c.tokens, " window=", c.local_window_size,
                          " causal=", c.is_causal));
  const int n_reps = c.num_heads / c.kv_num_heads;
  const int hs = c.head_size;
  const int hidden = c.num_heads * hs;
  const int kv_hidden = c.kv_num_heads * hs;
  const int total = c.past + c.tokens;
  const int logical_blocks = DecodeCapacity(c) / c.block_size;
  // Logical block i lives in physical block num_blocks - 1 - i. Physical block 0 is never used.
  const int num_blocks = logical_blocks + 1;
  std::vector<int32_t> block_table(logical_blocks);
  for (int i = 0; i < logical_blocks; ++i) {
    block_table[i] = num_blocks - 1 - i;
  }
  const auto slot = [&](int pos, int kv, int d) {
    return CacheIndex(block_table[pos / c.block_size], pos % c.block_size, kv, d, c.block_size, c.kv_num_heads, hs);
  };

  // Probe keys score about 5 and the rest about 0. Poison keys score about 100.
  const float beta = 5.0f / std::sqrt(static_cast<float>(hs));
  const auto to_half = [](float v) { return MLFloat16(v).ToFloat(); };
  const auto dir = [](int kv, int d) { return HashUnit(kv, d, 0, 1) >= 0.0f ? 1.0f : -1.0f; };
  const auto key_at = [&](int pos, int kv, int d) {
    if (c.large_qk && d < 32) {
      return d < 16 ? 128.0f : -128.0f;
    }
    const float noise = HashUnit(pos, kv, d, 3);
    return to_half(probe[pos] ? beta * dir(kv, d) + 0.05f * noise : beta * noise);
  };
  const auto value_at = [&](int pos, int kv, int d) { return to_half(HashUnit(pos, kv, d, 4)); };

  std::vector<float> key_cache(static_cast<size_t>(num_blocks) * c.block_size * kv_hidden);
  std::vector<float> value_cache(key_cache.size(), 50.0f);
  for (size_t i = 0; i < key_cache.size(); ++i) {
    key_cache[i] = 20.0f * beta * dir(static_cast<int>(i / hs % c.kv_num_heads), static_cast<int>(i % hs));
  }
  std::vector<float> query(static_cast<size_t>(c.tokens) * hidden);
  std::vector<float> key(static_cast<size_t>(c.tokens) * kv_hidden);
  std::vector<float> value(key.size());
  for (int t = 0; t < c.tokens; ++t) {
    for (int h = 0; h < c.num_heads; ++h) {
      for (int d = 0; d < hs; ++d) {
        query[(t * c.num_heads + h) * hs + d] =
            c.large_qk && d < 32 ? 128.0f : to_half(dir(h / n_reps, d) + HashUnit(c.past + t, h, d, 2));
      }
    }
    for (int kv = 0; kv < c.kv_num_heads; ++kv) {
      for (int d = 0; d < hs; ++d) {
        key[(t * c.kv_num_heads + kv) * hs + d] = key_at(c.past + t, kv, d);
        value[(t * c.kv_num_heads + kv) * hs + d] = value_at(c.past + t, kv, d);
      }
    }
  }
  for (int pos = 0; pos < c.past; ++pos) {
    for (int kv = 0; kv < c.kv_num_heads; ++kv) {
      for (int d = 0; d < hs; ++d) {
        key_cache[slot(pos, kv, d)] = key_at(pos, kv, d);
        value_cache[slot(pos, kv, d)] = value_at(pos, kv, d);
      }
    }
  }

  const double scale = 1.0 / std::sqrt(static_cast<double>(hs));
  std::vector<float> expected(query.size());
  for (int t = 0; t < c.tokens; ++t) {
    const int last = c.is_causal ? c.past + t : total - 1;
    const int first = c.local_window_size > 0 ? std::max(0, c.past + t + 1 - c.local_window_size) : 0;
    for (int h = 0; h < c.num_heads; ++h) {
      const int kv = h / n_reps;
      std::vector<double> p(last + 1 - first);
      double max_score = -std::numeric_limits<double>::infinity();
      for (int pos = first; pos <= last; ++pos) {
        double dot = 0.0;
        for (int d = 0; d < hs; ++d) {
          dot += static_cast<double>(query[(t * c.num_heads + h) * hs + d]) * key_at(pos, kv, d);
        }
        p[pos - first] = dot * scale;
        max_score = std::max(max_score, p[pos - first]);
      }
      double sum = 0.0;
      for (auto& v : p) {
        v = std::exp(v - max_score);
        sum += v;
      }
      for (int d = 0; d < hs; ++d) {
        double acc = 0.0;
        for (int pos = first; pos <= last; ++pos) {
          acc += p[pos - first] * value_at(pos, kv, d);
        }
        expected[(t * c.num_heads + h) * hs + d] = static_cast<float>(acc / sum);
      }
    }
  }

  OpTester test("PagedAttention", 1, kMSDomain);
  test.AddAttribute<int64_t>("num_heads", c.num_heads);
  test.AddAttribute<int64_t>("kv_num_heads", c.kv_num_heads);
  test.AddAttribute<int64_t>("is_causal", c.is_causal ? 1 : 0);
  if (c.local_window_size > 0) {
    test.AddAttribute<int64_t>("local_window_size", c.local_window_size);
  }
  test.AddInput<MLFloat16>("query", {c.tokens, hidden}, FloatsToMLFloat16s(query));
  test.AddInput<MLFloat16>("key", {c.tokens, kv_hidden}, FloatsToMLFloat16s(key));
  test.AddInput<MLFloat16>("value", {c.tokens, kv_hidden}, FloatsToMLFloat16s(value));
  const std::vector<int64_t> cache_shape = {num_blocks, c.block_size, c.kv_num_heads, hs};
  test.AddInput<MLFloat16>("key_cache", cache_shape, FloatsToMLFloat16s(key_cache));
  test.AddInput<MLFloat16>("value_cache", cache_shape, FloatsToMLFloat16s(value_cache));
  test.AddInput<int32_t>("cumulative_sequence_length", {2}, {0, c.tokens});
  test.AddInput<int32_t>("past_seqlens", {1}, {c.past});
  test.AddInput<int32_t>("block_table", {1, logical_blocks}, block_table);
  test.AddOutput<MLFloat16>("output", {c.tokens, hidden}, FloatsToMLFloat16s(expected));
  test.SetCustomOutputVerifier([&](const std::vector<OrtValue>& fetches, const std::string& /*provider*/) {
    const auto values = fetches[0].Get<Tensor>().DataAsSpan<MLFloat16>();
    if (out != nullptr) {
      out->assign(values.begin(), values.end());
    }
    float max_error = 0.0f;
    for (size_t i = 0; i < expected.size(); ++i) {
      const float actual = values[i].ToFloat();
      ASSERT_TRUE(std::isfinite(actual)) << "element " << i;
      max_error = std::max(max_error, std::abs(actual - expected[i]));
    }
    EXPECT_LE(max_error, 3e-3f);
  });
  SessionOptions session_options;
  ASSERT_STATUS_OK(session_options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
  if (c.max_binding_size == 0) {
    test.Config(session_options).ConfigEp(DefaultWebGpuExecutionProvider()).RunWithConfig();
    return;
  }
#if defined(USE_WEBGPU) && !defined(ORT_USE_EP_API_ADAPTERS)
  WebGpuExecutionProviderTestOptions test_options{};
  test_options.max_storage_buffer_binding_size = c.max_binding_size;
  ConfigOptions config_options;
  if (c.eight_bindings) {
    ASSERT_STATUS_OK(config_options.AddConfigEntry(webgpu::options::kMaxStorageBuffersPerShaderStage, "8"));
  }
  auto ep = WebGpuExecutionProviderWithTestOptions(config_options, test_options);
  const auto limits = GetWebGpuTestContext(*ep).DeviceLimits();
  ASSERT_EQ(limits.maxStorageBufferBindingSize, c.max_binding_size);
  const FlashAttentionProgramTrace trace{*ep};
  test.Config(session_options).Config(trace.Options()).ConfigEp(std::move(ep)).RunWithConfig();
  // The split scratch needs a ninth binding.
  if (limits.maxStorageBuffersPerShaderStage >= 9) {
    trace.Check({"FlashAttentionPagedDecodeMatrix"});
  } else {
    trace.Check({}, "FlashAttentionPagedDecodeMatrix");
  }
#endif
}

}  // namespace

// Target model shape: 24 query heads, 4 KV heads, head size 256, causal.
TEST(PagedAttention, WebGpu_Decode_TargetShape) {
  if (DefaultWebGpuExecutionProvider() == nullptr) {
    GTEST_SKIP() << "WebGPU EP not available.";
  }
  struct Call {
    int tokens, past, block_size;
    bool causal;
    bool large_qk = false;
  };
  const Call calls[] = {
      {1, 20, 256, true},         // inside one split
      {1, 255, 256, true},        // last key fills the first split and page
      {1, 256, 256, true},        // last key starts a new split and page
      {2, 63, 256, true},         // rows on both sides of a key tile
      {5, 254, 256, true},        // rows on both sides of a split and page
      {5, 1000, 256, true},       // several splits
      {8, 254, 256, true},        // most tokens, rows on both sides of a split and page
      {8, 1000, 256, true},       // most tokens, several splits
      {9, 254, 256, true},        // too many tokens, falls back
      {5, 254, 256, false},       // non-causal
      {3, 1022, 64, true},        // four pages per split
      {5, 254, 256, true, true},  // Q.K overflows f16
  };
  for (const auto& call : calls) {
    DecodeCase c;
    c.tokens = call.tokens;
    c.past = call.past;
    c.block_size = call.block_size;
    c.is_causal = call.causal;
    c.large_qk = call.large_qk;
    RunDecodeCase(c, DecodeProbes(c));
  }
}

// Draft model shape: 32 query heads, 8 KV heads, head size 128, local window.
TEST(PagedAttention, WebGpu_Decode_DraftShape) {
  if (DefaultWebGpuExecutionProvider() == nullptr) {
    GTEST_SKIP() << "WebGPU EP not available.";
  }
  struct Call {
    int tokens, past, window;
    bool causal = false;
  };
  const Call calls[] = {
      {10, 300, 2048},   // window longer than the past
      {10, 2108, 2048},  // window starts cross a key tile
      {8, 2043, 2048},   // window start clamps at 0 for the first rows
      {2, 2303, 2048},   // window starts at a split and page edge
      {1, 4000, 2048},
      {10, 1054, 100},        // short window, starts cross a key tile
      {16, 2100, 2048},       // most tokens with a window
      {17, 2100, 2048},       // too many tokens, falls back
      {10, 1084, 126, true},  // causal, both ends of the window cross a key tile
  };
  for (const auto& call : calls) {
    DecodeCase c;
    c.num_heads = 32;
    c.kv_num_heads = 8;
    c.head_size = 128;
    c.tokens = call.tokens;
    c.past = call.past;
    c.local_window_size = call.window;
    c.is_causal = call.causal;
    RunDecodeCase(c, DecodeProbes(c));
  }
}

// A long window makes the split-K scratch larger than the K/V cache. With the binding limit between the two, only
// the scratch is split over two bindings, and both must be read and written. With 8 bindings the call falls back.
TEST(PagedAttention, WebGpu_Decode_SplitScratch) {
  if (DefaultWebGpuExecutionProvider() == nullptr) {
    GTEST_SKIP() << "WebGPU EP not available.";
  }
  if (!SupportsPagedDecodeMatrix()) {
    GTEST_SKIP() << "Only FlashAttentionPagedDecodeMatrix uses this scratch.";
  }
  DecodeCase c;
  c.head_size = 128;
  c.tokens = 16;
  c.past = 2100;
  c.local_window_size = 2048;
  c.is_causal = false;
  // The caches take 2.5 MiB (10 blocks of 256 KiB) and the scratch 3.2 MiB (24 heads x 16 tokens x 34 splits x 256 B).
  c.max_binding_size = 3u * 1024u * 1024u;
  RunDecodeCase(c, DecodeProbes(c));
  c.eight_bindings = true;
  RunDecodeCase(c, DecodeProbes(c));
}

// With attention_metadata, a replayed call can have no active token. Its output must be zeros and not NaN.
TEST(PagedAttention, WebGpu_Decode_ZeroActiveTokens) {
  if (DefaultWebGpuExecutionProvider() == nullptr) {
    GTEST_SKIP() << "WebGPU EP not available.";
  }
  const DecodeCase c;
  constexpr int tokens = 4;
  const int hidden = c.num_heads * c.head_size;
  const int kv_hidden = c.kv_num_heads * c.head_size;
  const std::vector<int64_t> cache_shape = {2, c.block_size, c.kv_num_heads, c.head_size};
  const std::vector<float> kv(tokens * kv_hidden, 0.5f);
  const std::vector<float> cache(2 * c.block_size * kv_hidden, 0.25f);

  OpTester test("PagedAttention", 1, kMSDomain);
  test.AddAttribute<int64_t>("num_heads", c.num_heads);
  test.AddAttribute<int64_t>("kv_num_heads", c.kv_num_heads);
  test.AddInput<MLFloat16>("query", {tokens, hidden}, FloatsToMLFloat16s(std::vector<float>(tokens * hidden, 0.5f)));
  test.AddInput<MLFloat16>("key", {tokens, kv_hidden}, FloatsToMLFloat16s(kv));
  test.AddInput<MLFloat16>("value", {tokens, kv_hidden}, FloatsToMLFloat16s(kv));
  test.AddInput<MLFloat16>("key_cache", cache_shape, FloatsToMLFloat16s(cache));
  test.AddInput<MLFloat16>("value_cache", cache_shape, FloatsToMLFloat16s(cache));
  test.AddInput<int32_t>("cumulative_sequence_length", {2}, {0, 0});
  test.AddInput<int32_t>("past_seqlens", {1}, {0});
  test.AddInput<int32_t>("block_table", {1, 1}, {0});
  for (int i = 8; i < 16; ++i) {
    test.AddOptionalInputEdge<MLFloat16>();
  }
  test.AddInput<int32_t>("attention_metadata", {2}, {tokens, c.block_size}, /*is_initializer=*/true);
  test.AddOutput<MLFloat16>("output", {tokens, hidden}, std::vector<MLFloat16>(tokens * hidden));
  SessionOptions session_options;
  ASSERT_STATUS_OK(session_options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
  test.Config(session_options).ConfigEp(DefaultWebGpuExecutionProvider()).RunWithConfig();
}

// Without a window, row t of a multi-token call (speculative verify) must equal a 1-token call at past + t
// (plain decode) bit for bit.
TEST(PagedAttention, WebGpu_Decode_RowsMatchSingleTokenCalls) {
  if (DefaultWebGpuExecutionProvider() == nullptr) {
    GTEST_SKIP() << "WebGPU EP not available.";
  }
  if (!SupportsPagedDecodeMatrix()) {
    GTEST_SKIP() << "Only FlashAttentionPagedDecodeMatrix keeps rows identical across row counts.";
  }
  DecodeCase multi;
  multi.tokens = 8;
  multi.past = 253;
  multi.logical_blocks = 2;
  const auto probe = DecodeProbes(multi);
  std::vector<MLFloat16> multi_out;
  RunDecodeCase(multi, probe, &multi_out);
  const size_t row = static_cast<size_t>(multi.num_heads) * multi.head_size;
  ASSERT_EQ(multi_out.size(), row * multi.tokens);
  for (int t = 0; t < multi.tokens; ++t) {
    DecodeCase single = multi;
    single.tokens = 1;
    single.past = multi.past + t;
    std::vector<MLFloat16> single_out;
    RunDecodeCase(single, probe, &single_out);
    ASSERT_EQ(single_out.size(), row);
    for (size_t i = 0; i < row; ++i) {
      ASSERT_EQ(multi_out[t * row + i].val, single_out[i].val) << "row " << t << ", element " << i;
    }
  }
}

TEST(PagedAttention, WebGpu_NonCausal_DirectPagedDecode) {
  EndToEndCase c{};
  c.token_count = 4;
  c.is_causal = false;
  c.cumulative_seqlens_q = {0, 4};
  c.past_seqlens = {4};
  c.block_table = {0};
  RunEndToEndCaseOnAvailableProviders(c);
}

TEST(PagedAttention, WebGpu_NonCausal_FusedPagedPrefill) {
  EndToEndCase c{};
  c.token_count = 32;
  c.num_heads = 2;
  c.kv_num_heads = 2;
  c.head_size = 128;
  c.is_causal = false;
  c.cumulative_seqlens_q = {0, 32};
  c.past_seqlens = {0};
  c.block_table = {0};
  RunEndToEndCaseOnAvailableProviders(c);
}

TEST(PagedAttention, WebGpu_NonCausal_ForcedFallback) {
  EndToEndCase c{};
  c.token_count = 64;
  c.num_heads = 2;
  c.kv_num_heads = 2;
  c.head_size = 128;
  c.block_size = 16;
  c.num_blocks = 8;
  c.max_num_blocks_per_seq = 4;
  c.is_causal = false;
  c.cumulative_seqlens_q = {0, 64};
  c.past_seqlens = {0};
  c.block_table = {3, 1, 5, 2};
  RunEndToEndCaseOnAvailableProviders(c);
}

TEST(PagedAttention, WebGpu_NonCausal_RaggedSequences) {
  EndToEndCase c{};
  c.batch_size = 2;
  c.token_count = 4;
  c.num_heads = 2;
  c.kv_num_heads = 1;
  c.num_blocks = 3;
  c.is_causal = false;
  c.cumulative_seqlens_q = {0, 3, 4};
  c.past_seqlens = {2, 4};
  c.block_table = {0, 2};
  RunEndToEndCaseOnAvailableProviders(c);
}

namespace {

// RMS error limit of paged prefill. GPUs that cannot share Q rows sum the output in f16 at head sizes above 64.
double PrefillRmsErrorLimit([[maybe_unused]] const IExecutionProvider& ep, int head_size) {
  bool shares_rows = false;
#if defined(USE_WEBGPU) && !defined(ORT_USE_EP_API_ADAPTERS)
  const auto& gpu = GetWebGpuTestContext(ep);
  const auto& adapter = gpu.AdapterInfo();
  const bool has_16_wide_subgroups = gpu.DeviceHasFeature(wgpu::FeatureName::Subgroups) &&
                                     gpu.DeviceHasFeature(wgpu::FeatureName::SubgroupSizeControl) &&
                                     adapter.subgroupMinSize <= 16 && 16 <= adapter.subgroupMaxSize;
  // NVIDIA takes split-K here, which uses 64 lanes.
  const uint32_t lanes = adapter.vendor == std::string_view{"nvidia"} ? 64u : 128u;
  const uint32_t storage = contrib::webgpu::FlashAttentionPagedPrefillProgram::SharedRowStorage(true, head_size, lanes);
  shares_rows = gpu.DeviceLimits().maxComputeWorkgroupStorageSize >= storage &&
                (adapter.vendor != std::string_view{"intel"} || has_16_wide_subgroups);
#endif
  return shares_rows || head_size <= 64 ? 0.005 : 0.05;
}

// 64 new tokens after 32,256 past tokens, checked against an f64 reference built from the same fp16 inputs.
void RunLongContextPrefillAccuracyCase(int head_size, float query_std) {
  auto webgpu_ep = DefaultWebGpuExecutionProvider();
  if (!webgpu_ep) {
    GTEST_SKIP() << "WebGPU execution provider is not available.";
  }

  const double error_limit = PrefillRmsErrorLimit(*webgpu_ep, head_size);
  constexpr int kPast = 32256;
  constexpr int kTokens = 64;
  constexpr int kBlockSize = 256;
  constexpr int kTotal = kPast + kTokens;
  constexpr int kNumBlocks = (kTotal + kBlockSize - 1) / kBlockSize;
  const int cache_elems = kNumBlocks * kBlockSize * head_size;

  // Fixed LCG, so the inputs are the same on every platform.
  uint32_t state = 12345u;
  auto uniform = [&state](float std_dev) {
    state = state * 1664525u + 1013904223u;
    const float u = static_cast<float>(state >> 8) / static_cast<float>(1u << 24);
    return (2.0f * u - 1.0f) * std_dev * std::sqrt(3.0f);
  };
  auto round_fp16 = [](std::vector<float>& v) {
    for (float& x : v) x = MLFloat16(x).ToFloat();
  };

  std::vector<float> query(kTokens * head_size), key(kTokens * head_size), value(kTokens * head_size);
  std::vector<float> key_cache(cache_elems, 0.0f), value_cache(cache_elems, 0.0f);
  for (float& x : query) x = uniform(query_std);
  for (int i = 0; i < kPast * head_size; ++i) {
    key_cache[i] = uniform(1.0f);
    value_cache[i] = uniform(1.0f);
  }
  for (int i = 0; i < kTokens * head_size; ++i) {
    key[i] = uniform(1.0f);
    value[i] = uniform(1.0f);
  }
  round_fp16(query);
  round_fp16(key);
  round_fp16(value);
  round_fp16(key_cache);
  round_fp16(value_cache);

  std::vector<int32_t> block_table(kNumBlocks);
  std::iota(block_table.begin(), block_table.end(), 0);
  std::vector<float> all_k(key_cache.begin(), key_cache.begin() + kPast * head_size);
  std::vector<float> all_v(value_cache.begin(), value_cache.begin() + kPast * head_size);
  all_k.insert(all_k.end(), key.begin(), key.end());
  all_v.insert(all_v.end(), value.begin(), value.end());

  const double scale = 1.0 / std::sqrt(static_cast<double>(head_size));
  std::vector<float> expected(kTokens * head_size);
  std::vector<double> scores(kTotal);
  for (int t = 0; t < kTokens; ++t) {
    const int visible = kPast + t + 1;
    double max_score = -std::numeric_limits<double>::infinity();
    for (int s = 0; s < visible; ++s) {
      double dot = 0.0;
      for (int d = 0; d < head_size; ++d) {
        dot += static_cast<double>(query[t * head_size + d]) * all_k[s * head_size + d];
      }
      scores[s] = dot * scale;
      max_score = std::max(max_score, scores[s]);
    }
    double sum = 0.0;
    for (int s = 0; s < visible; ++s) {
      scores[s] = std::exp(scores[s] - max_score);
      sum += scores[s];
    }
    for (int d = 0; d < head_size; ++d) {
      double acc = 0.0;
      for (int s = 0; s < visible; ++s) acc += scores[s] * all_v[s * head_size + d];
      expected[t * head_size + d] = static_cast<float>(acc / sum);
    }
  }

  OpTester test("PagedAttention", 1, kMSDomain);
  test.AddAttribute<int64_t>("num_heads", 1);
  test.AddAttribute<int64_t>("kv_num_heads", 1);
  test.AddAttribute<float>("scale", 0.0f);
  test.AddAttribute<int64_t>("is_causal", 1);
  test.AddAttribute<int64_t>("do_rotary", 0);
  test.AddInput<MLFloat16>("query", {kTokens, head_size}, FloatsToMLFloat16s(query));
  test.AddInput<MLFloat16>("key", {kTokens, head_size}, FloatsToMLFloat16s(key));
  test.AddInput<MLFloat16>("value", {kTokens, head_size}, FloatsToMLFloat16s(value));
  test.AddInput<MLFloat16>("key_cache", {kNumBlocks, kBlockSize, 1, head_size}, FloatsToMLFloat16s(key_cache));
  test.AddInput<MLFloat16>("value_cache", {kNumBlocks, kBlockSize, 1, head_size}, FloatsToMLFloat16s(value_cache));
  test.AddInput<int32_t>("cumulative_sequence_length", {2}, {0, kTokens});
  test.AddInput<int32_t>("past_seqlens", {1}, {kPast});
  test.AddInput<int32_t>("block_table", {1, kNumBlocks}, block_table);
  test.AddOptionalInputEdge<MLFloat16>();  // cos_cache
  test.AddOptionalInputEdge<MLFloat16>();  // sin_cache
  test.AddOutput<MLFloat16>("output", {kTokens, head_size}, FloatsToMLFloat16s(expected));

  // RMS error relative to the RMS of the reference. The max error is dominated by outputs near zero.
  test.SetCustomOutputVerifier([&](const std::vector<OrtValue>& fetches, const std::string& /*provider*/) {
    const auto* out = fetches[0].Get<Tensor>().Data<MLFloat16>();
    double err2 = 0.0, ref2 = 0.0;
    for (size_t i = 0; i < expected.size(); ++i) {
      const double got = out[i].ToFloat();
      ASSERT_TRUE(std::isfinite(got)) << "non-finite output at " << i;
      err2 += (got - expected[i]) * (got - expected[i]);
      ref2 += static_cast<double>(expected[i]) * expected[i];
    }
    const double rms_error = std::sqrt(err2 / ref2);
    EXPECT_LT(rms_error, error_limit) << "head size " << head_size << ", query std " << query_std << ": RMS error "
                                      << 100.0 * rms_error << "%";
  });
  test.ConfigEp(std::move(webgpu_ep)).RunWithConfig();
}

}  // namespace

// The error must not grow with the context length, for attention concentrated on a few keys and spread over many.
TEST(PagedAttention, WebGpu_Prefill_LongContextAccuracy) {
  for (int head_size : {64, 128, 256}) {
    RunLongContextPrefillAccuracyCase(head_size, 4.0f);
    RunLongContextPrefillAccuracyCase(head_size, 0.5f);
  }
}

namespace {

struct RelPagedAttentionTestCase {
  int token_count = 64;
  int past_seqlen = 37;
  int block_size = 32;
  int local_window_size = -1;
  bool int8_cache = false;
  bool has_head_sink = true;
  bool sink_per_token = false;
  bool has_output_gate = false;
  // Q/K/R/V preprocessing, disabled by default.
  float qk_clip = 0.0f;
  float rel_clip = 0.0f;
  bool has_clip_scales = false;
  bool v_rms_norm = false;
  float v_rms_norm_epsilon = 1e-6f;
  float log_scale_alpha = 0.0f;
  float log_scale_floor = 0.0f;
  // position_ids[i] = past_seqlen + i + position_offset, so log temperature and KV positions can differ.
  int64_t position_offset = 0;
  // Compare the K/V written for the new tokens against the preprocessed reference.
  bool verify_cache = false;
};

float RoundToBf16(float x) { return BFloat16(x).ToFloat(); }

// x * min(1, threshold / (||x||_2 + 1e-6)) as computed by the relative-position kernels; 0 disables clipping.
float RelClipFactor(const float* x, int n, float threshold) {
  if (threshold <= 0.0f) return 1.0f;
  double sum_sq = 0.0;
  for (int i = 0; i < n; ++i) sum_sq += static_cast<double>(x[i]) * static_cast<double>(x[i]);
  return std::min(1.0f, threshold / (static_cast<float>(std::sqrt(sum_sq)) + 1e-6f));
}

void RunRelPagedAttentionReferenceCase(const RelPagedAttentionTestCase& tc) {
  auto cuda_ep = DefaultCudaExecutionProvider();
  if (cuda_ep == nullptr) {
    GTEST_SKIP() << "CUDA execution provider is not available.";
  }
  if (!HasCudaEnvironment(800)) {
    GTEST_SKIP() << "Relative PagedAttention BF16 requires SM80+.";
  }

  constexpr int kNumHeads = 24;
  constexpr int kKvHeads = 8;
  constexpr int kHeadDim = 128;
  constexpr int kDRel = 16;
  constexpr int kRelExtent = 1024;
  constexpr int kQDim = kNumHeads * kHeadDim;
  constexpr int kKvDim = kKvHeads * kHeadDim;
  constexpr int kRelDim = kNumHeads * kDRel;

  const int total_kv = tc.past_seqlen + tc.token_count;
  const int needed_blocks = (total_kv + tc.block_size - 1) / tc.block_size;
  const int max_blocks_per_seq = needed_blocks + 1;
  const int num_blocks = max_blocks_per_seq + 3;

  // Fragmented physical page permutation (never identity order).
  std::vector<int32_t> block_table(max_blocks_per_seq, 0);
  for (int i = 0; i < max_blocks_per_seq; ++i) {
    block_table[i] = ((num_blocks - 1 - i) * 7 + 3) % num_blocks;
  }
  // Ensure uniqueness across active logical pages.
  {
    std::vector<int32_t> pool(num_blocks);
    std::iota(pool.begin(), pool.end(), 0);
    for (int i = 0; i < num_blocks; ++i) {
      std::swap(pool[i], pool[(i * 5 + 3) % num_blocks]);
    }
    for (int i = 0; i < max_blocks_per_seq; ++i) {
      block_table[i] = pool[i];
    }
  }

  std::unordered_map<std::string, int> domain_to_version{{kOnnxDomain, 14}, {kMSDomain, 1}};
  auto model = std::make_shared<Model>("rel_paged_attention_test", false, ModelMetaData(), PathString(),
                                       IOnnxRuntimeOpSchemaRegistryList(), domain_to_version,
                                       std::vector<ONNX_NAMESPACE::FunctionProto>{},
                                       DefaultLoggingManager().DefaultLogger());
  Graph& graph = model->MainGraph();

  std::vector<ONNX_NAMESPACE::TypeProto> types;
  types.reserve(24);
  auto add_type = [&](ONNX_NAMESPACE::TensorProto_DataType dt, std::initializer_list<int64_t> dims) {
    types.emplace_back();
    auto* tt = types.back().mutable_tensor_type();
    tt->set_elem_type(dt);
    auto* sp = tt->mutable_shape();
    for (int64_t d : dims) sp->add_dim()->set_dim_value(d);
    return &types.back();
  };

  const auto bf16_dt = ONNX_NAMESPACE::TensorProto_DataType_BFLOAT16;
  const auto cache_dt =
      tc.int8_cache ? ONNX_NAMESPACE::TensorProto_DataType_INT8 : ONNX_NAMESPACE::TensorProto_DataType_BFLOAT16;
  const auto i32_dt = ONNX_NAMESPACE::TensorProto_DataType_INT32;
  const auto f32_dt = ONNX_NAMESPACE::TensorProto_DataType_FLOAT;

  auto& empty_arg = graph.GetOrCreateNodeArg("", nullptr);
  auto& q_arg = graph.GetOrCreateNodeArg("query", add_type(bf16_dt, {tc.token_count, kQDim}));
  auto& k_arg = graph.GetOrCreateNodeArg("key", add_type(bf16_dt, {tc.token_count, kKvDim}));
  auto& v_arg = graph.GetOrCreateNodeArg("value", add_type(bf16_dt, {tc.token_count, kKvDim}));
  auto& kc_arg =
      graph.GetOrCreateNodeArg("key_cache", add_type(cache_dt, {num_blocks, tc.block_size, kKvHeads, kHeadDim}));
  auto& vc_arg =
      graph.GetOrCreateNodeArg("value_cache", add_type(cache_dt, {num_blocks, tc.block_size, kKvHeads, kHeadDim}));
  auto& cu_arg = graph.GetOrCreateNodeArg("cumulative_sequence_length", add_type(i32_dt, {2}));
  auto& past_arg = graph.GetOrCreateNodeArg("past_seqlens", add_type(i32_dt, {1}));
  auto& bt_arg = graph.GetOrCreateNodeArg("block_table", add_type(i32_dt, {1, max_blocks_per_seq}));

  NodeArg* sink_arg = &empty_arg;
  if (tc.has_head_sink) {
    sink_arg = tc.sink_per_token
                   ? &graph.GetOrCreateNodeArg("head_sink", add_type(bf16_dt, {tc.token_count, kNumHeads}))
                   : &graph.GetOrCreateNodeArg("head_sink", add_type(bf16_dt, {kNumHeads}));
  }
  NodeArg* ks_arg = &empty_arg;
  NodeArg* vs_arg = &empty_arg;
  if (tc.int8_cache) {
    ks_arg = &graph.GetOrCreateNodeArg("k_scale", add_type(f32_dt, {kKvHeads, 1, kHeadDim}));
    vs_arg = &graph.GetOrCreateNodeArg("v_scale", add_type(f32_dt, {kKvHeads, 1, kHeadDim}));
  }
  auto& rq_arg = graph.GetOrCreateNodeArg("rel_query", add_type(bf16_dt, {tc.token_count, kRelDim}));
  auto& rpt_arg = graph.GetOrCreateNodeArg("rel_pos_table", add_type(f32_dt, {kDRel, kRelExtent}));
  NodeArg* gate_arg = &empty_arg;
  if (tc.has_output_gate) {
    gate_arg = &graph.GetOrCreateNodeArg("output_gate", add_type(bf16_dt, {tc.token_count, kQDim}));
  }
  NodeArg* qcs_arg = &empty_arg;
  NodeArg* rcs_arg = &empty_arg;
  if (tc.has_clip_scales) {
    qcs_arg = &graph.GetOrCreateNodeArg("q_clip_scale", add_type(f32_dt, {kNumHeads, kHeadDim}));
    rcs_arg = &graph.GetOrCreateNodeArg("r_clip_scale", add_type(f32_dt, {kNumHeads, kDRel}));
  }
  const bool use_log_scale = tc.log_scale_alpha > 0.0f;
  NodeArg* pos_arg = &empty_arg;
  if (use_log_scale) {
    pos_arg = &graph.GetOrCreateNodeArg("position_ids",
                                        add_type(ONNX_NAMESPACE::TensorProto_DataType_INT64, {tc.token_count}));
  }

  std::vector<NodeArg*> inputs = {
      &q_arg,
      &k_arg,
      &v_arg,
      &kc_arg,
      &vc_arg,
      &cu_arg,
      &past_arg,
      &bt_arg,
      /*cos_cache=*/&empty_arg,
      /*sin_cache=*/&empty_arg,
      /*slot_mapping=*/&empty_arg,
      sink_arg,
      /*q_norm_weight=*/&empty_arg,
      /*k_norm_weight=*/&empty_arg,
      ks_arg,
      vs_arg,
      /*attention_metadata=*/&empty_arg,
      &rq_arg,
      &rpt_arg,
      gate_arg,
      qcs_arg,
      rcs_arg,
      pos_arg,
  };

  auto& out_arg = graph.GetOrCreateNodeArg("output", add_type(bf16_dt, {tc.token_count, kQDim}));
  auto& kco_arg =
      graph.GetOrCreateNodeArg("key_cache_out", add_type(cache_dt, {num_blocks, tc.block_size, kKvHeads, kHeadDim}));
  auto& vco_arg =
      graph.GetOrCreateNodeArg("value_cache_out", add_type(cache_dt, {num_blocks, tc.block_size, kKvHeads, kHeadDim}));
  std::vector<NodeArg*> outputs = {&out_arg, &kco_arg, &vco_arg};

  const float scale = 1.0f / std::sqrt(static_cast<float>(kHeadDim));
  NodeAttributes attrs = {
      {"num_heads", utils::MakeAttribute("num_heads", int64_t{kNumHeads})},
      {"kv_num_heads", utils::MakeAttribute("kv_num_heads", int64_t{kKvHeads})},
      {"scale", utils::MakeAttribute("scale", scale)},
      {"do_rotary", utils::MakeAttribute("do_rotary", int64_t{0})},
      {"is_causal", utils::MakeAttribute("is_causal", int64_t{1})},
  };
  if (tc.local_window_size > 0) {
    attrs.emplace("local_window_size", utils::MakeAttribute("local_window_size", int64_t{tc.local_window_size}));
  }
  if (tc.int8_cache) {
    attrs.emplace("k_quant_type", utils::MakeAttribute("k_quant_type", std::string("PER_CHANNEL")));
    attrs.emplace("v_quant_type", utils::MakeAttribute("v_quant_type", std::string("PER_CHANNEL")));
  }
  attrs.emplace("qk_clip", utils::MakeAttribute("qk_clip", tc.qk_clip));
  attrs.emplace("rel_clip", utils::MakeAttribute("rel_clip", tc.rel_clip));
  attrs.emplace("v_rms_norm", utils::MakeAttribute("v_rms_norm", int64_t{tc.v_rms_norm ? 1 : 0}));
  attrs.emplace("v_rms_norm_epsilon", utils::MakeAttribute("v_rms_norm_epsilon", tc.v_rms_norm_epsilon));
  attrs.emplace("log_scale_alpha", utils::MakeAttribute("log_scale_alpha", tc.log_scale_alpha));
  attrs.emplace("log_scale_floor", utils::MakeAttribute("log_scale_floor", tc.log_scale_floor));
  auto& node = graph.AddNode("rel_pa", "PagedAttention", "", inputs, outputs, &attrs, kMSDomain);
  node.SetExecutionProviderType(kCudaExecutionProvider);
  ASSERT_STATUS_OK(graph.Resolve());

  std::string serialized;
  ASSERT_TRUE(model->ToProto().SerializeToString(&serialized));
  std::stringstream model_stream(serialized);

  SessionOptions so;
  InferenceSession session(so, GetEnvironment());
  IExecutionProvider* ep_ptr = cuda_ep.get();
  ASSERT_STATUS_OK(session.RegisterExecutionProvider(std::move(cuda_ep)));
  const auto preferred_allocators = ep_ptr->CreatePreferredAllocators();
  const OrtMemoryInfo* gpu_mem_ptr = nullptr;
  for (const auto& alloc : preferred_allocators) {
    if (alloc->Info().device.Type() == OrtDevice::GPU && alloc->Info().mem_type == OrtMemTypeDefault) {
      gpu_mem_ptr = &alloc->Info();
      break;
    }
  }
  ASSERT_NE(gpu_mem_ptr, nullptr);
  const OrtMemoryInfo gpu_mem = *gpu_mem_ptr;
  ASSERT_STATUS_OK(session.Load(model_stream));
  ASSERT_STATUS_OK(session.Initialize());
  auto device_alloc = session.GetAllocator(gpu_mem);
  auto cpu_alloc = TestCPUExecutionProvider()->CreatePreferredAllocators()[0];

  auto make_gpu = [&](const auto& vec, const TensorShape& shape) {
    using Elem = typename std::decay_t<decltype(vec)>::value_type;
    Tensor cpu_t(DataTypeImpl::GetType<Elem>(), shape, const_cast<Elem*>(vec.data()), cpu_alloc->Info());
    Tensor gpu_t(DataTypeImpl::GetType<Elem>(), shape, device_alloc);
    ORT_THROW_IF_ERROR(ep_ptr->GetDataTransfer()->CopyTensor(cpu_t, gpu_t));
    OrtValue val;
    Tensor::InitOrtValue(std::move(gpu_t), val);
    return val;
  };

  auto det_val = [](uint64_t idx, uint64_t salt, float amp) -> float {
    uint64_t x = (idx + 1ULL) * 0x9E3779B97F4A7C15ULL ^ (salt * 0xBF58476D1CE4E5B9ULL);
    x ^= (x >> 30);
    x *= 0xBF58476D1CE4E5B9ULL;
    const int centered = static_cast<int>((x >> 33) % 127ULL) - 63;
    return (static_cast<float>(centered) / 63.0f) * amp;
  };

  std::vector<BFloat16> q_host(static_cast<size_t>(tc.token_count) * kQDim);
  std::vector<BFloat16> k_host(static_cast<size_t>(tc.token_count) * kKvDim);
  std::vector<BFloat16> v_host(static_cast<size_t>(tc.token_count) * kKvDim);
  std::vector<BFloat16> rq_host(static_cast<size_t>(tc.token_count) * kRelDim);
  std::vector<float> rb_host(static_cast<size_t>(kDRel) * kRelExtent);
  for (size_t i = 0; i < q_host.size(); ++i) q_host[i] = BFloat16(det_val(i, 1, 0.35f));
  for (size_t i = 0; i < k_host.size(); ++i) k_host[i] = BFloat16(det_val(i, 2, 0.35f));
  for (size_t i = 0; i < v_host.size(); ++i) v_host[i] = BFloat16(det_val(i, 3, 0.5f));
  for (size_t i = 0; i < rq_host.size(); ++i) rq_host[i] = BFloat16(det_val(i, 4, 0.25f));
  for (size_t i = 0; i < rb_host.size(); ++i) rb_host[i] = det_val(i, 5, 0.3f);

  std::vector<float> k_scale(kKvDim, 0.008f), v_scale(kKvDim, 0.009f);
  for (int i = 0; i < kKvDim; ++i) {
    k_scale[i] = 0.005f + 0.0001f * static_cast<float>(i % 31);
    v_scale[i] = 0.006f + 0.0001f * static_cast<float>((i * 3) % 29);
    if (tc.v_rms_norm) {
      v_scale[i] *= 2.5f;  // Normalized V has unit RMS; keep it within the int8 range.
    }
  }

  std::vector<float> q_clip_scale_host, r_clip_scale_host;
  if (tc.has_clip_scales) {
    q_clip_scale_host.resize(static_cast<size_t>(kQDim));
    r_clip_scale_host.resize(static_cast<size_t>(kRelDim));
    for (size_t i = 0; i < q_clip_scale_host.size(); ++i) q_clip_scale_host[i] = 1.0f + det_val(i, 10, 0.5f);
    for (size_t i = 0; i < r_clip_scale_host.size(); ++i) r_clip_scale_host[i] = 1.0f + det_val(i, 11, 0.5f);
  }
  std::vector<int64_t> position_ids_host;
  if (use_log_scale) {
    position_ids_host.resize(static_cast<size_t>(tc.token_count));
    for (int i = 0; i < tc.token_count; ++i) {
      position_ids_host[i] = static_cast<int64_t>(tc.past_seqlen) + i + tc.position_offset;
    }
  }

  const size_t cache_elems = static_cast<size_t>(num_blocks) * tc.block_size * kKvDim;
  std::vector<BFloat16> kc_bf16(cache_elems, BFloat16(0.f)), vc_bf16(cache_elems, BFloat16(0.f));
  std::vector<int8_t> kc_i8(cache_elems, 0), vc_i8(cache_elems, 0);

  // Poison unused physical blocks so stray page reads fail immediately, then populate past positions.
  if (!tc.int8_cache) {
    std::fill(kc_bf16.begin(), kc_bf16.end(), BFloat16(std::numeric_limits<float>::quiet_NaN()));
    std::fill(vc_bf16.begin(), vc_bf16.end(), BFloat16(std::numeric_limits<float>::quiet_NaN()));
  }
  for (int pos = 0; pos < tc.past_seqlen; ++pos) {
    const int blk = block_table[pos / tc.block_size];
    const int slot = pos % tc.block_size;
    for (int hk = 0; hk < kKvHeads; ++hk) {
      for (int d = 0; d < kHeadDim; ++d) {
        const size_t c_idx = static_cast<size_t>(CacheIndex(blk, slot, hk, d, tc.block_size, kKvHeads, kHeadDim));
        const float kf = BFloat16(det_val(static_cast<uint64_t>(pos * kKvDim + hk * kHeadDim + d), 6, 0.35f)).ToFloat();
        const float vf = BFloat16(det_val(static_cast<uint64_t>(pos * kKvDim + hk * kHeadDim + d), 7, 0.5f)).ToFloat();
        if (tc.int8_cache) {
          kc_i8[c_idx] = static_cast<int8_t>(std::clamp<int>(
              static_cast<int>(std::nearbyint(kf / k_scale[hk * kHeadDim + d])), -128, 127));
          vc_i8[c_idx] = static_cast<int8_t>(std::clamp<int>(
              static_cast<int>(std::nearbyint(vf / v_scale[hk * kHeadDim + d])), -128, 127));
        } else {
          kc_bf16[c_idx] = BFloat16(kf);
          vc_bf16[c_idx] = BFloat16(vf);
        }
      }
    }
  }
  // Zero remaining slots in allocated pages so partial-page padded reads see finite zeros as in initialized pools.
  for (int pg = 0; pg < max_blocks_per_seq; ++pg) {
    const int blk = block_table[pg];
    for (int slot = 0; slot < tc.block_size; ++slot) {
      const int logical_pos = pg * tc.block_size + slot;
      if (logical_pos < tc.past_seqlen) continue;
      for (int hk = 0; hk < kKvHeads; ++hk) {
        for (int d = 0; d < kHeadDim; ++d) {
          const size_t c_idx = static_cast<size_t>(CacheIndex(blk, slot, hk, d, tc.block_size, kKvHeads, kHeadDim));
          if (!tc.int8_cache) {
            kc_bf16[c_idx] = BFloat16(0.f);
            vc_bf16[c_idx] = BFloat16(0.f);
          }
        }
      }
    }
  }

  std::vector<BFloat16> sink_host;
  if (tc.has_head_sink) {
    const size_t sink_n = tc.sink_per_token ? static_cast<size_t>(tc.token_count) * kNumHeads : kNumHeads;
    sink_host.resize(sink_n);
    for (size_t i = 0; i < sink_n; ++i) sink_host[i] = BFloat16(det_val(i, 8, 1.25f));
  }
  std::vector<BFloat16> gate_host;
  if (tc.has_output_gate) {
    gate_host.resize(static_cast<size_t>(tc.token_count) * kQDim);
    for (size_t i = 0; i < gate_host.size(); ++i) gate_host[i] = BFloat16(det_val(i, 9, 1.5f));
  }

  std::vector<int32_t> cu_seqlens = {0, tc.token_count};
  std::vector<int32_t> past_seqlens = {tc.past_seqlen};

  auto q_val = make_gpu(q_host, {tc.token_count, kQDim});
  auto k_val = make_gpu(k_host, {tc.token_count, kKvDim});
  auto v_val = make_gpu(v_host, {tc.token_count, kKvDim});
  OrtValue kc_val = tc.int8_cache ? make_gpu(kc_i8, {num_blocks, tc.block_size, kKvHeads, kHeadDim})
                                  : make_gpu(kc_bf16, {num_blocks, tc.block_size, kKvHeads, kHeadDim});
  OrtValue vc_val = tc.int8_cache ? make_gpu(vc_i8, {num_blocks, tc.block_size, kKvHeads, kHeadDim})
                                  : make_gpu(vc_bf16, {num_blocks, tc.block_size, kKvHeads, kHeadDim});
  auto cu_val = make_gpu(cu_seqlens, {2});
  auto past_val = make_gpu(past_seqlens, {1});
  auto bt_val = make_gpu(block_table, {1, max_blocks_per_seq});
  auto rq_val = make_gpu(rq_host, {tc.token_count, kRelDim});
  auto rpt_val = make_gpu(rb_host, {kDRel, kRelExtent});
  auto out_val = make_gpu(std::vector<BFloat16>(static_cast<size_t>(tc.token_count) * kQDim), {tc.token_count, kQDim});

  std::unique_ptr<IOBinding> binding;
  ASSERT_STATUS_OK(session.NewIOBinding(&binding));
  ASSERT_STATUS_OK(binding->BindInput("query", q_val));
  ASSERT_STATUS_OK(binding->BindInput("key", k_val));
  ASSERT_STATUS_OK(binding->BindInput("value", v_val));
  ASSERT_STATUS_OK(binding->BindInput("key_cache", kc_val));
  ASSERT_STATUS_OK(binding->BindInput("value_cache", vc_val));
  ASSERT_STATUS_OK(binding->BindInput("cumulative_sequence_length", cu_val));
  ASSERT_STATUS_OK(binding->BindInput("past_seqlens", past_val));
  ASSERT_STATUS_OK(binding->BindInput("block_table", bt_val));
  ASSERT_STATUS_OK(binding->BindInput("rel_query", rq_val));
  ASSERT_STATUS_OK(binding->BindInput("rel_pos_table", rpt_val));

  OrtValue sink_val, ks_val, vs_val, gate_val, qcs_val, rcs_val, pos_val;
  if (tc.has_head_sink) {
    sink_val = tc.sink_per_token ? make_gpu(sink_host, {tc.token_count, kNumHeads})
                                 : make_gpu(sink_host, {kNumHeads});
    ASSERT_STATUS_OK(binding->BindInput("head_sink", sink_val));
  }
  if (tc.int8_cache) {
    ks_val = make_gpu(k_scale, {kKvHeads, 1, kHeadDim});
    vs_val = make_gpu(v_scale, {kKvHeads, 1, kHeadDim});
    ASSERT_STATUS_OK(binding->BindInput("k_scale", ks_val));
    ASSERT_STATUS_OK(binding->BindInput("v_scale", vs_val));
  }
  if (tc.has_output_gate) {
    gate_val = make_gpu(gate_host, {tc.token_count, kQDim});
    ASSERT_STATUS_OK(binding->BindInput("output_gate", gate_val));
  }
  if (tc.has_clip_scales) {
    qcs_val = make_gpu(q_clip_scale_host, {kNumHeads, kHeadDim});
    rcs_val = make_gpu(r_clip_scale_host, {kNumHeads, kDRel});
    ASSERT_STATUS_OK(binding->BindInput("q_clip_scale", qcs_val));
    ASSERT_STATUS_OK(binding->BindInput("r_clip_scale", rcs_val));
  }
  if (use_log_scale) {
    pos_val = make_gpu(position_ids_host, {tc.token_count});
    ASSERT_STATUS_OK(binding->BindInput("position_ids", pos_val));
  }

  ASSERT_STATUS_OK(binding->BindOutput("output", out_val));
  ASSERT_STATUS_OK(binding->BindOutput("key_cache_out", kc_val));
  ASSERT_STATUS_OK(binding->BindOutput("value_cache_out", vc_val));

  ASSERT_STATUS_OK(session.Run(RunOptions{}, *binding));

  std::vector<BFloat16> actual_out(static_cast<size_t>(tc.token_count) * kQDim);
  {
    Tensor cpu_out(DataTypeImpl::GetType<BFloat16>(), {tc.token_count, kQDim}, actual_out.data(), cpu_alloc->Info());
    ORT_THROW_IF_ERROR(ep_ptr->GetDataTransfer()->CopyTensor(out_val.Get<Tensor>(), cpu_out));
  }

  // Simulate the new-token KV cache append on CPU in the documented order: K is L2-clipped with qk_clip and V is
  // RMS-normalized with v_rms_norm_epsilon before the cache write (then quantized for an INT8 cache).
  for (int qi = 0; qi < tc.token_count; ++qi) {
    const int kv_pos = tc.past_seqlen + qi;
    const int blk = block_table[kv_pos / tc.block_size];
    const int slot = kv_pos % tc.block_size;
    for (int hk = 0; hk < kKvHeads; ++hk) {
      float k_row[kHeadDim];
      float v_row[kHeadDim];
      double v_sum_sq = 0.0;
      for (int d = 0; d < kHeadDim; ++d) {
        k_row[d] = k_host[static_cast<size_t>(qi) * kKvDim + hk * kHeadDim + d].ToFloat();
        v_row[d] = v_host[static_cast<size_t>(qi) * kKvDim + hk * kHeadDim + d].ToFloat();
        v_sum_sq += static_cast<double>(v_row[d]) * static_cast<double>(v_row[d]);
      }
      const float k_fac = RelClipFactor(k_row, kHeadDim, tc.qk_clip);
      const float v_rstd =
          tc.v_rms_norm ? 1.0f / std::sqrt(static_cast<float>(v_sum_sq / kHeadDim) + tc.v_rms_norm_epsilon) : 1.0f;
      for (int d = 0; d < kHeadDim; ++d) {
        const size_t c_idx = static_cast<size_t>(CacheIndex(blk, slot, hk, d, tc.block_size, kKvHeads, kHeadDim));
        const float kf = RoundToBf16(k_row[d] * k_fac);
        const float vf = RoundToBf16(v_row[d] * v_rstd);
        if (tc.int8_cache) {
          kc_i8[c_idx] = static_cast<int8_t>(std::clamp<int>(
              static_cast<int>(std::nearbyint(kf / k_scale[hk * kHeadDim + d])), -128, 127));
          vc_i8[c_idx] = static_cast<int8_t>(std::clamp<int>(
              static_cast<int>(std::nearbyint(vf / v_scale[hk * kHeadDim + d])), -128, 127));
        } else {
          kc_bf16[c_idx] = BFloat16(kf);
          vc_bf16[c_idx] = BFloat16(vf);
        }
      }
    }
  }

  double max_abs_diff = 0.0;
  for (int qi = 0; qi < tc.token_count; ++qi) {
    const int q_pos = tc.past_seqlen + qi;
    float tau = 1.0f;
    if (use_log_scale) {
      const float pos_f = static_cast<float>(position_ids_host[qi]) + 1.0f;
      tau = 1.0f + tc.log_scale_alpha * std::log(std::max(1.0f, pos_f / tc.log_scale_floor));
    }
    for (int h = 0; h < kNumHeads; ++h) {
      const int hk = h / 3;
      const BFloat16* q_ptr = q_host.data() + (static_cast<size_t>(qi) * kNumHeads + h) * kHeadDim;
      const BFloat16* rq_ptr = rq_host.data() + (static_cast<size_t>(qi) * kNumHeads + h) * kDRel;

      // Q and rel_query: learned per-channel scale, L2 clip, then the log temperature.
      float q_prep[kHeadDim];
      for (int d = 0; d < kHeadDim; ++d) {
        q_prep[d] = q_ptr[d].ToFloat() * (tc.has_clip_scales ? q_clip_scale_host[h * kHeadDim + d] : 1.0f);
      }
      const float q_fac = RelClipFactor(q_prep, kHeadDim, tc.qk_clip);
      for (int d = 0; d < kHeadDim; ++d) {
        q_prep[d] = RoundToBf16(q_prep[d] * q_fac);
        if (use_log_scale) q_prep[d] = RoundToBf16(q_prep[d] * tau);
      }
      float r_prep[kDRel];
      for (int r = 0; r < kDRel; ++r) {
        r_prep[r] = rq_ptr[r].ToFloat() * (tc.has_clip_scales ? r_clip_scale_host[h * kDRel + r] : 1.0f);
      }
      const float r_fac = RelClipFactor(r_prep, kDRel, tc.rel_clip);
      for (int r = 0; r < kDRel; ++r) {
        r_prep[r] = RoundToBf16(r_prep[r] * r_fac);
        if (use_log_scale) r_prep[r] = RoundToBf16(r_prep[r] * tau);
      }

      std::vector<float> logits;
      std::vector<int> vis_positions;
      logits.reserve(q_pos + 1);
      vis_positions.reserve(q_pos + 1);

      float m = -std::numeric_limits<float>::infinity();
      for (int k_pos = 0; k_pos <= q_pos; ++k_pos) {
        const int dist = q_pos - k_pos;
        if (tc.local_window_size > 0 && dist >= tc.local_window_size) continue;
        const int blk = block_table[k_pos / tc.block_size];
        const int slot = k_pos % tc.block_size;
        double qk = 0.0;
        for (int d = 0; d < kHeadDim; ++d) {
          const size_t c_idx = static_cast<size_t>(CacheIndex(blk, slot, hk, d, tc.block_size, kKvHeads, kHeadDim));
          const float kv_f = tc.int8_cache
                                 ? BFloat16(static_cast<float>(kc_i8[c_idx]) * k_scale[hk * kHeadDim + d]).ToFloat()
                                 : kc_bf16[c_idx].ToFloat();
          qk += static_cast<double>(q_prep[d]) * static_cast<double>(kv_f);
        }
        double rb = 0.0;
        if (dist < kRelExtent) {
          for (int r = 0; r < kDRel; ++r) {
            rb += static_cast<double>(r_prep[r]) *
                  static_cast<double>(rb_host[static_cast<size_t>(r) * kRelExtent + dist]);
          }
        }
        const float s = static_cast<float>(qk * static_cast<double>(scale) + rb);
        m = std::max(m, s);
        logits.push_back(s);
        vis_positions.push_back(k_pos);
      }

      double l_sum = 0.0;
      std::vector<double> o_acc(kHeadDim, 0.0);
      for (size_t idx = 0; idx < logits.size(); ++idx) {
        const double w = std::exp(static_cast<double>(logits[idx] - m));
        l_sum += w;
        const int k_pos = vis_positions[idx];
        const int blk = block_table[k_pos / tc.block_size];
        const int slot = k_pos % tc.block_size;
        for (int d = 0; d < kHeadDim; ++d) {
          const size_t c_idx = static_cast<size_t>(CacheIndex(blk, slot, hk, d, tc.block_size, kKvHeads, kHeadDim));
          const float vv_f = tc.int8_cache
                                 ? BFloat16(static_cast<float>(vc_i8[c_idx]) * v_scale[hk * kHeadDim + d]).ToFloat()
                                 : vc_bf16[c_idx].ToFloat();
          o_acc[d] += w * static_cast<double>(vv_f);
        }
      }

      const double lse = (l_sum > 0.0) ? (static_cast<double>(m) + std::log(l_sum)) : -INFINITY;
      double sink_sig = (l_sum > 0.0) ? 1.0 : 0.0;
      if (tc.has_head_sink && l_sum > 0.0) {
        const size_t s_idx = tc.sink_per_token ? (static_cast<size_t>(qi) * kNumHeads + h) : static_cast<size_t>(h);
        const double sv = static_cast<double>(sink_host[s_idx].ToFloat());
        sink_sig = 1.0 / (1.0 + std::exp(-(lse - sv)));
      }

      for (int d = 0; d < kHeadDim; ++d) {
        const size_t out_idx = (static_cast<size_t>(qi) * kNumHeads + h) * kHeadDim + d;
        double g_sig = 1.0;
        if (tc.has_output_gate) {
          g_sig = 1.0 / (1.0 + std::exp(-static_cast<double>(gate_host[out_idx].ToFloat())));
        }
        const float ref_f = BFloat16(static_cast<float>((l_sum > 0.0 ? (o_acc[d] / l_sum) : 0.0) * sink_sig * g_sig)).ToFloat();
        const float got_f = actual_out[out_idx].ToFloat();
        ASSERT_TRUE(std::isfinite(got_f)) << "tok=" << qi << " head=" << h << " d=" << d;
        const double diff = std::abs(static_cast<double>(got_f) - static_cast<double>(ref_f));
        max_abs_diff = std::max(max_abs_diff, diff);
        ASSERT_NEAR(got_f, ref_f, 2.5e-2f) << "tok=" << qi << " head=" << h << " d=" << d;
      }
    }
  }
  EXPECT_LT(max_abs_diff, 2.5e-2);

  if (tc.verify_cache) {
    // The cache must hold the preprocessed K/V for the new tokens, not just yield a matching output.
    const TensorShape cache_shape({num_blocks, tc.block_size, kKvHeads, kHeadDim});
    std::vector<BFloat16> kc_got_bf16, vc_got_bf16;
    std::vector<int8_t> kc_got_i8, vc_got_i8;
    auto read_cache = [&](const OrtValue& val, auto& host) {
      using Elem = typename std::decay_t<decltype(host)>::value_type;
      host.resize(cache_elems);
      Tensor cpu_t(DataTypeImpl::GetType<Elem>(), cache_shape, host.data(), cpu_alloc->Info());
      ORT_THROW_IF_ERROR(ep_ptr->GetDataTransfer()->CopyTensor(val.Get<Tensor>(), cpu_t));
    };
    if (tc.int8_cache) {
      read_cache(kc_val, kc_got_i8);
      read_cache(vc_val, vc_got_i8);
    } else {
      read_cache(kc_val, kc_got_bf16);
      read_cache(vc_val, vc_got_bf16);
    }
    for (int qi = 0; qi < tc.token_count; ++qi) {
      const int kv_pos = tc.past_seqlen + qi;
      const int blk = block_table[kv_pos / tc.block_size];
      const int slot = kv_pos % tc.block_size;
      for (int hk = 0; hk < kKvHeads; ++hk) {
        for (int d = 0; d < kHeadDim; ++d) {
          const size_t c_idx = static_cast<size_t>(CacheIndex(blk, slot, hk, d, tc.block_size, kKvHeads, kHeadDim));
          if (tc.int8_cache) {
            // Allow one quantization step for rounding differences in the clip and RMS factors.
            ASSERT_LE(std::abs(static_cast<int>(kc_got_i8[c_idx]) - static_cast<int>(kc_i8[c_idx])), 1)
                << "K tok=" << qi << " kv_head=" << hk << " d=" << d;
            ASSERT_LE(std::abs(static_cast<int>(vc_got_i8[c_idx]) - static_cast<int>(vc_i8[c_idx])), 1)
                << "V tok=" << qi << " kv_head=" << hk << " d=" << d;
          } else {
            // Allow about two BF16 ulps for rounding differences in the clip and RMS factors.
            const float k_exp = kc_bf16[c_idx].ToFloat();
            const float v_exp = vc_bf16[c_idx].ToFloat();
            ASSERT_NEAR(kc_got_bf16[c_idx].ToFloat(), k_exp, std::abs(k_exp) / 64.0f + 1e-6f)
                << "K tok=" << qi << " kv_head=" << hk << " d=" << d;
            ASSERT_NEAR(vc_got_bf16[c_idx].ToFloat(), v_exp, std::abs(v_exp) / 64.0f + 1e-6f)
                << "V tok=" << qi << " kv_head=" << hk << " d=" << d;
          }
        }
      }
    }
  }
}

// Builds a relative-position PagedAttention node with the shapes of Inkling-2-Mini, then applies `customize`
// so a test can make one attribute or input invalid, and expects the CUDA session to fail with `expected_error`.
struct RelValidationCase {
  int64_t num_heads = 24;
  int64_t kv_num_heads = 8;
  int64_t head_size = 128;
  int64_t d_rel = 16;
  std::vector<int64_t> rel_pos_table_shape = {16, 1024};
  std::vector<int64_t> q_clip_scale_shape;  // Empty means the input is omitted.
  std::vector<int64_t> r_clip_scale_shape;  // Empty means the input is omitted.
  float qk_clip = 0.0f;
  float rel_clip = 0.0f;
  float v_rms_norm_epsilon = 1e-6f;
  float log_scale_alpha = 0.0f;
  float log_scale_floor = 0.0f;
  bool output_gate_packed = false;
};

void RunRelPagedAttentionExpectFailure(const RelValidationCase& c, const std::string& expected_error) {
  auto cuda_ep = DefaultCudaExecutionProvider();
  if (cuda_ep == nullptr) {
    GTEST_SKIP() << "CUDA execution provider is not available.";
  }
  if (!HasCudaEnvironment(800)) {
    GTEST_SKIP() << "Relative PagedAttention BF16 requires SM80+.";
  }

  constexpr int64_t kTokens = 1;
  constexpr int64_t kBlockSize = 16;
  const int64_t q_dim = c.num_heads * c.head_size;
  const int64_t kv_dim = c.kv_num_heads * c.head_size;
  const auto bf16_zeros = [](int64_t n) { return std::vector<BFloat16>(static_cast<size_t>(n), BFloat16(0.0f)); };
  const auto f32_ones = [](const std::vector<int64_t>& shape) {
    return std::vector<float>(static_cast<size_t>(TensorShape(shape).Size()), 1.0f);
  };

  OpTester test("PagedAttention", 1, kMSDomain);
  test.AddAttribute<int64_t>("num_heads", c.num_heads);
  test.AddAttribute<int64_t>("kv_num_heads", c.kv_num_heads);
  test.AddAttribute<float>("qk_clip", c.qk_clip);
  test.AddAttribute<float>("rel_clip", c.rel_clip);
  test.AddAttribute<int64_t>("v_rms_norm", 1);
  test.AddAttribute<float>("v_rms_norm_epsilon", c.v_rms_norm_epsilon);
  test.AddAttribute<float>("log_scale_alpha", c.log_scale_alpha);
  test.AddAttribute<float>("log_scale_floor", c.log_scale_floor);
  if (c.output_gate_packed) {
    test.AddAttribute<int64_t>("output_gate_packed", 1);
  }
  test.AddInput<BFloat16>("query", {kTokens, q_dim}, bf16_zeros(kTokens * q_dim));
  test.AddInput<BFloat16>("key", {kTokens, kv_dim}, bf16_zeros(kTokens * kv_dim));
  test.AddInput<BFloat16>("value", {kTokens, kv_dim}, bf16_zeros(kTokens * kv_dim));
  test.AddInput<BFloat16>("key_cache", {1, kBlockSize, c.kv_num_heads, c.head_size}, bf16_zeros(kBlockSize * kv_dim));
  test.AddInput<BFloat16>("value_cache", {1, kBlockSize, c.kv_num_heads, c.head_size},
                          bf16_zeros(kBlockSize * kv_dim));
  test.AddInput<int32_t>("cumulative_sequence_length", {2}, {0, static_cast<int32_t>(kTokens)});
  test.AddInput<int32_t>("past_seqlens", {1}, {0});
  test.AddInput<int32_t>("block_table", {1, 1}, {0});
  test.AddOptionalInputEdge<BFloat16>();  // cos_cache
  test.AddOptionalInputEdge<BFloat16>();  // sin_cache
  test.AddOptionalInputEdge<int32_t>();   // slot_mapping
  test.AddOptionalInputEdge<BFloat16>();  // head_sink
  test.AddOptionalInputEdge<BFloat16>();  // q_norm_weight
  test.AddOptionalInputEdge<BFloat16>();  // k_norm_weight
  test.AddOptionalInputEdge<float>();     // k_scale
  test.AddOptionalInputEdge<float>();     // v_scale
  test.AddOptionalInputEdge<int32_t>();   // attention_metadata
  test.AddInput<BFloat16>("rel_query", {kTokens, c.num_heads * c.d_rel}, bf16_zeros(kTokens * c.num_heads * c.d_rel));
  test.AddInput<float>("rel_pos_table", c.rel_pos_table_shape, f32_ones(c.rel_pos_table_shape));
  if (!c.q_clip_scale_shape.empty() || !c.r_clip_scale_shape.empty()) {
    test.AddOptionalInputEdge<BFloat16>();  // output_gate
    if (c.q_clip_scale_shape.empty()) {
      test.AddOptionalInputEdge<float>();
    } else {
      test.AddInput<float>("q_clip_scale", c.q_clip_scale_shape, f32_ones(c.q_clip_scale_shape));
    }
    if (!c.r_clip_scale_shape.empty()) {
      test.AddInput<float>("r_clip_scale", c.r_clip_scale_shape, f32_ones(c.r_clip_scale_shape));
    }
  }
  test.AddOutput<BFloat16>("output", {kTokens, q_dim}, bf16_zeros(kTokens * q_dim));

  std::vector<std::unique_ptr<IExecutionProvider>> execution_providers;
  execution_providers.push_back(std::move(cuda_ep));
  test.Run(OpTester::ExpectResult::kExpectFailure, expected_error, {}, nullptr, &execution_providers);
}

}  // namespace

TEST(PagedAttention, CudaRelAttention_PreprocessingMatchesReferenceAndCacheState) {
  for (bool int8_cache : {false, true}) {
    // Decode, speculative verification, and prefill kernels all consume the same preprocessed Q/R and K/V.
    for (int q_len : {1, 8, 65}) {
      SCOPED_TRACE(testing::Message() << "int8=" << int8_cache << " q_len=" << q_len);
      RelPagedAttentionTestCase tc{};
      tc.token_count = q_len;
      tc.past_seqlen = 37;
      tc.block_size = 32;
      tc.int8_cache = int8_cache;
      tc.has_head_sink = true;
      tc.has_output_gate = true;
      tc.qk_clip = 2.0f;  // Below the typical Q/K head norm, so clipping is active.
      tc.rel_clip = 0.5f;
      tc.has_clip_scales = true;
      tc.v_rms_norm = true;
      // Far from the default qk_norm_epsilon (1e-6), so V RMSNorm must use v_rms_norm_epsilon to match.
      tc.v_rms_norm_epsilon = 0.05f;
      tc.log_scale_alpha = 0.5f;
      tc.log_scale_floor = 64.0f;
      // Positions differ from KV positions: the temperature reads position_ids, relative distances do not.
      tc.position_offset = 1000;
      tc.verify_cache = true;
      RunRelPagedAttentionReferenceCase(tc);
    }
  }
}

TEST(PagedAttention, CudaRelAttention_RejectsInvalidScalarAttributes) {
  {
    RelValidationCase c{};
    c.qk_clip = -1.0f;
    RunRelPagedAttentionExpectFailure(c, "'qk_clip' must be finite and non-negative");
  }
  {
    RelValidationCase c{};
    c.rel_clip = std::numeric_limits<float>::quiet_NaN();
    RunRelPagedAttentionExpectFailure(c, "'rel_clip' must be finite and non-negative");
  }
  {
    RelValidationCase c{};
    c.v_rms_norm_epsilon = 0.0f;
    RunRelPagedAttentionExpectFailure(c, "'v_rms_norm_epsilon' must be finite and positive");
  }
  {
    RelValidationCase c{};
    c.log_scale_alpha = -0.1f;
    RunRelPagedAttentionExpectFailure(c, "'log_scale_alpha' must be finite and non-negative");
  }
  {
    RelValidationCase c{};
    c.log_scale_alpha = 0.1f;
    c.log_scale_floor = 0.0f;
    RunRelPagedAttentionExpectFailure(c, "'log_scale_floor' must be finite and non-negative, and positive");
  }
  {
    // The packed gate lives in a packed QKV row, which relative-position attention does not accept.
    RelValidationCase c{};
    c.output_gate_packed = true;
    RunRelPagedAttentionExpectFailure(c, "'output_gate_packed' requires a packed QKV 'query'");
  }
}

TEST(PagedAttention, CudaRelAttention_ValidatesShapesAndReportsUnsupportedDims) {
  {
    // Same element count as (num_heads, head_size), but not the documented shape.
    RelValidationCase c{};
    c.q_clip_scale_shape = {24 * 128};
    RunRelPagedAttentionExpectFailure(c, "'q_clip_scale' must have shape (num_heads, head_size)");
  }
  {
    RelValidationCase c{};
    c.r_clip_scale_shape = {16, 24};
    RunRelPagedAttentionExpectFailure(c, "'r_clip_scale' must have shape (num_heads, d_rel)");
  }
  {
    // d_rel comes from rel_query, so the table rows must agree with it.
    RelValidationCase c{};
    c.rel_pos_table_shape = {8, 1024};
    RunRelPagedAttentionExpectFailure(c, "'rel_pos_table' must have shape (d_rel, rel_extent) with d_rel = 16");
  }
  {
    // Well-formed inputs outside the specialized CUDA kernel's dimensions.
    RelValidationCase c{};
    c.d_rel = 8;
    c.rel_pos_table_shape = {8, 1024};
    RunRelPagedAttentionExpectFailure(c, "supports only num_heads=24, kv_num_heads=8, head_size=128, d_rel=16");
  }
  {
    RelValidationCase c{};
    c.rel_pos_table_shape = {16, 512};
    RunRelPagedAttentionExpectFailure(c, "d_rel=16 and rel_extent=512");
  }
  {
    RelValidationCase c{};
    c.num_heads = 16;
    c.kv_num_heads = 4;
    c.head_size = 64;
    RunRelPagedAttentionExpectFailure(c, "got num_heads=16, kv_num_heads=4, head_size=64");
  }
}

TEST(PagedAttention, CudaRelAttention_QueryDispatchBoundaries_Bf16AndInt8_CpAsyncAndFallback) {
  for (bool int8_cache : {false, true}) {
    // 16 vs 17 covers RelVerifyTcSplitKvKernel -> RelPrefillTcKernel<32>;
    // 63 vs 64 vs 65 covers RelPrefillTcKernel<32> -> RelPrefillTcKernel<64> and partial M tiles.
    for (int q_len : {16, 17, 63, 64, 65}) {
      SCOPED_TRACE(testing::Message() << "int8=" << int8_cache << " q_len=" << q_len << " block_size=32");
      RelPagedAttentionTestCase tc{};
      tc.token_count = q_len;
      tc.past_seqlen = 37;  // partial KV tile
      tc.block_size = 32;   // aligned 32-token page => selects cp.async staging for INT8 kBlockM=64
      tc.int8_cache = int8_cache;
      tc.has_head_sink = true;
      tc.has_output_gate = (q_len == 64);
      RunRelPagedAttentionReferenceCase(tc);
    }

    // Non-multiple-of-32 page sizes (16 and 48) exercise the non-cp.async fallback path in kBlockM=64.
    for (int fallback_block_size : {16, 48}) {
      SCOPED_TRACE(testing::Message() << "int8=" << int8_cache << " fallback_block_size=" << fallback_block_size);
      RelPagedAttentionTestCase tc{};
      tc.token_count = 65;
      tc.past_seqlen = 35;
      tc.block_size = fallback_block_size;
      tc.int8_cache = int8_cache;
      tc.has_head_sink = true;
      tc.sink_per_token = true;
      RunRelPagedAttentionReferenceCase(tc);
    }
  }
}

TEST(PagedAttention, CudaRelAttention_Beyond1024PastSplitKvAndLocalWindow) {
  for (bool int8_cache : {false, true}) {
    // Past > 1024 with q_len=1 and q_len=16 exercises split-KV verification + RelDecodeCombineKernel + dist >= 1024.
    for (int q_len : {1, 16, 65}) {
      SCOPED_TRACE(testing::Message() << "int8=" << int8_cache << " long_past q_len=" << q_len);
      RelPagedAttentionTestCase tc{};
      tc.token_count = q_len;
      tc.past_seqlen = 1061;  // > 1024 rel_extent and non-32-aligned partial KV tile
      tc.block_size = 32;
      tc.int8_cache = int8_cache;
      tc.has_head_sink = true;
      RunRelPagedAttentionReferenceCase(tc);
    }

    // Local sliding window across fragmented pages and kBlockM=64.
    {
      SCOPED_TRACE(testing::Message() << "int8=" << int8_cache << " local_window");
      RelPagedAttentionTestCase tc{};
      tc.token_count = 65;
      tc.past_seqlen = 99;
      tc.block_size = 32;
      tc.local_window_size = 45;
      tc.int8_cache = int8_cache;
      tc.has_head_sink = true;
      RunRelPagedAttentionReferenceCase(tc);
    }
  }
}

}  // namespace test
}  // namespace onnxruntime
