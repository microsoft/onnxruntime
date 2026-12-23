// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "gtest/gtest.h"

#include <algorithm>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#include "contrib_ops/cpu/sparse/sparse_attention_helper.h"
#include "core/graph/model.h"
#include "core/graph/node_attr_utils.h"
#include "core/graph/onnx_protobuf.h"
#include "core/session/inference_session.h"
#include "core/session/IOBinding.h"
#include "test/providers/provider_test_utils.h"
#include "test/unittest_util/framework_test_utils.h"
#include "test/util/include/default_providers.h"
#include "test/util/include/test_environment.h"

namespace onnxruntime {
namespace test {

namespace {

void RunSparseAttentionInvalidKeyLengthsTest(const std::vector<int32_t>& total_key_lengths_data,
                                             const std::vector<int64_t>& total_key_lengths_dims,
                                             const std::string& expected_error,
                                             int32_t total_sequence_length = 4) {
  OpTester test("SparseAttention", 1, onnxruntime::kMSDomain);
  test.AddAttribute<int64_t>("num_heads", 2);
  test.AddAttribute<int64_t>("kv_num_heads", 2);
  test.AddAttribute<int64_t>("sparse_block_size", 16);
  test.AddAttribute<float>("scale", 1.0f);
  test.AddAttribute<int64_t>("do_rotary", 0);
  test.AddAttribute<int64_t>("rotary_interleaved", 0);

  test.AddInput<float>("query", {1, 1, 16}, std::vector<float>(16, 0.0f));
  test.AddInput<float>("key", {1, 1, 16}, std::vector<float>(16, 0.0f));
  test.AddInput<float>("value", {1, 1, 16}, std::vector<float>(16, 0.0f));
  test.AddInput<float>("past_key", {1, 2, 4, 8}, std::vector<float>(64, 0.0f));
  test.AddInput<float>("past_value", {1, 2, 4, 8}, std::vector<float>(64, 0.0f));
  test.AddInput<int32_t>("block_row_indices", {1, 5}, {0, 1, 2, 3, 4});
  test.AddInput<int32_t>("block_col_indices", {1, 4}, {0, 1, 2, 3});
  test.AddInput<int32_t>("total_sequence_length", {1}, {total_sequence_length});
  test.AddInput<int32_t>("key_total_sequence_lengths", total_key_lengths_dims, total_key_lengths_data);
  test.AddOptionalInputEdge<float>();
  test.AddOptionalInputEdge<float>();

  test.AddOutput<float>("output", {1, 1, 16}, std::vector<float>(16, 0.0f));
  test.AddOutput<float>("present_key", {1, 2, 4, 8}, std::vector<float>(64, 0.0f));
  test.AddOutput<float>("present_value", {1, 2, 4, 8}, std::vector<float>(64, 0.0f));

  std::vector<std::unique_ptr<IExecutionProvider>> execution_providers;
  execution_providers.push_back(DefaultCpuExecutionProvider());
  test.Run(OpTester::ExpectResult::kExpectFailure, expected_error, {}, nullptr, &execution_providers);
}

void RunSparseAttentionInputTest(const std::vector<int32_t>& total_key_lengths_data,
                                 int64_t batch_size,
                                 int64_t sequence_length,
                                 int32_t total_sequence_length,
                                 bool do_rotary = false,
                                 int64_t block_size = 16,
                                 int64_t num_heads = 2) {
  constexpr int64_t kv_num_heads = 2;
  std::unordered_map<std::string, int> domain_to_version = {{onnxruntime::kOnnxDomain, 13},
                                                            {onnxruntime::kMSDomain, 1}};
  std::vector<ONNX_NAMESPACE::FunctionProto> model_specific_functions;
  auto model = std::make_unique<Model>("sparse_attention_shared_buffer_test", true, ModelMetaData(), PathString(),
                                       IOnnxRuntimeOpSchemaRegistryList(), domain_to_version,
                                       model_specific_functions, DefaultLoggingManager().DefaultLogger(),
                                       ModelOptions(true, true));
  onnxruntime::Graph& graph = model->MainGraph();

  ONNX_NAMESPACE::TypeProto tensor_float;
  tensor_float.mutable_tensor_type()->set_elem_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT);
  ONNX_NAMESPACE::TypeProto tensor_int32;
  tensor_int32.mutable_tensor_type()->set_elem_type(ONNX_NAMESPACE::TensorProto_DataType_INT32);

  auto& query_arg = graph.GetOrCreateNodeArg("query", &tensor_float);
  auto& key_arg = graph.GetOrCreateNodeArg("key", &tensor_float);
  auto& value_arg = graph.GetOrCreateNodeArg("value", &tensor_float);
  auto& past_key_arg = graph.GetOrCreateNodeArg("past_key", &tensor_float);
  auto& past_value_arg = graph.GetOrCreateNodeArg("past_value", &tensor_float);
  auto& block_row_indices_arg = graph.GetOrCreateNodeArg("block_row_indices", &tensor_int32);
  auto& block_col_indices_arg = graph.GetOrCreateNodeArg("block_col_indices", &tensor_int32);
  auto& total_sequence_length_arg = graph.GetOrCreateNodeArg("total_sequence_length", &tensor_int32);
  auto& key_total_sequence_lengths_arg = graph.GetOrCreateNodeArg("key_total_sequence_lengths", &tensor_int32);
  auto& cos_cache_arg = graph.GetOrCreateNodeArg("cos_cache", &tensor_float);
  auto& sin_cache_arg = graph.GetOrCreateNodeArg("sin_cache", &tensor_float);
  std::vector<onnxruntime::NodeArg*> input_defs = {&query_arg,
                                                   &key_arg,
                                                   &value_arg,
                                                   &past_key_arg,
                                                   &past_value_arg,
                                                   &block_row_indices_arg,
                                                   &block_col_indices_arg,
                                                   &total_sequence_length_arg,
                                                   &key_total_sequence_lengths_arg,
                                                   &cos_cache_arg,
                                                   &sin_cache_arg};

  auto& output_arg = graph.GetOrCreateNodeArg("output", &tensor_float);
  auto& present_key_arg = graph.GetOrCreateNodeArg("present_key", &tensor_float);
  auto& present_value_arg = graph.GetOrCreateNodeArg("present_value", &tensor_float);
  std::vector<onnxruntime::NodeArg*> output_defs = {&output_arg, &present_key_arg, &present_value_arg};

  NodeAttributes attrs{
      {"num_heads", utils::MakeAttribute("num_heads", num_heads)},
      {"kv_num_heads", utils::MakeAttribute("kv_num_heads", kv_num_heads)},
      {"sparse_block_size", utils::MakeAttribute("sparse_block_size", block_size)},
      {"scale", utils::MakeAttribute("scale", 1.0f)},
      {"do_rotary", utils::MakeAttribute("do_rotary", int64_t{do_rotary ? 1 : 0})},
      {"rotary_interleaved", utils::MakeAttribute("rotary_interleaved", int64_t{0})},
  };

  auto& node = graph.AddNode("node1", "SparseAttention", "SparseAttention shared-buffer test",
                             input_defs, output_defs, &attrs, onnxruntime::kMSDomain);
  node.SetExecutionProviderType(kCpuExecutionProvider);
  ASSERT_STATUS_OK(graph.Resolve());

  std::string model_string;
  model->ToProto().SerializeToString(&model_string);
  std::stringstream model_stream(model_string);

  SessionOptions session_options;
  session_options.session_logid = "SparseAttentionSharedBufferTest";
  InferenceSession session(session_options, GetEnvironment());
  ASSERT_STATUS_OK(session.Load(model_stream));
  ASSERT_STATUS_OK(session.Initialize());

  const int64_t head_size = do_rotary ? 16 : 8;
  const int64_t q_hidden_size = num_heads * head_size;
  const int64_t kv_hidden_size = kv_num_heads * head_size;
  const int64_t max_cache_sequence_length = total_sequence_length;
  const bool is_prompt = sequence_length == total_sequence_length;

  const std::vector<int64_t> query_dims = {batch_size, sequence_length, q_hidden_size};
  const std::vector<int64_t> kv_dims = {batch_size, sequence_length, kv_hidden_size};
  const std::vector<int64_t> cache_dims = {batch_size, kv_num_heads, max_cache_sequence_length, head_size};
  const std::vector<int64_t> block_row_dims = {1, 6};
  const std::vector<int64_t> block_col_dims = {1, 15};
  const std::vector<int64_t> scalar_dims = {1};
  const std::vector<int64_t> total_key_lengths_dims = {batch_size};
  const std::vector<int64_t> rotary_cache_dims = {total_sequence_length, head_size / 2};

  auto cpu_alloc = TestCPUExecutionProvider()->CreatePreferredAllocators()[0];

  std::vector<float> query_data(static_cast<size_t>(batch_size * sequence_length * q_hidden_size), 0.0f);
  std::vector<float> key_data(static_cast<size_t>(batch_size * sequence_length * kv_hidden_size), 0.0f);
  std::vector<float> value_data(key_data.size(), 0.0f);
  std::vector<float> past_key_data(static_cast<size_t>(batch_size * kv_num_heads * max_cache_sequence_length * head_size), 0.0f);
  std::vector<float> past_value_data(static_cast<size_t>(batch_size * kv_num_heads * max_cache_sequence_length * head_size), 0.0f);
  std::vector<float> output_data(query_data.size(), 0.0f);
  std::vector<float> cos_cache_data(static_cast<size_t>(total_sequence_length * head_size / 2), 1.0f);
  std::vector<float> sin_cache_data(cos_cache_data.size(), 0.0f);

  if (do_rotary) {
    std::fill(query_data.begin(), query_data.end(), 1.0f);
    for (int32_t s = 0; s < total_sequence_length; ++s) {
      std::fill_n(cos_cache_data.begin() + s * (head_size / 2), head_size / 2, static_cast<float>(s + 1));
    }
  }

  for (int64_t b = 0; b < batch_size; ++b) {
    const int64_t past_length = is_prompt ? 0 : total_key_lengths_data[b] - sequence_length;
    for (int64_t h = 0; h < kv_num_heads; ++h) {
      const float value = static_cast<float>(1 + b * kv_num_heads + h);
      for (int64_t s = 0; s < sequence_length; ++s) {
        const auto offset = (b * sequence_length + s) * kv_hidden_size + h * head_size;
        std::fill_n(key_data.begin() + offset, head_size, do_rotary ? 1.0f : -value);
        std::fill_n(value_data.begin() + offset, head_size, value);
      }
      const auto cache_head_offset = (b * kv_num_heads + h) * max_cache_sequence_length * head_size;
      std::fill_n(past_value_data.begin() + cache_head_offset, past_length * head_size, value);
    }
  }

  OrtValue query_value;
  CreateMLValue<float>(cpu_alloc, query_dims, query_data, &query_value);
  OrtValue key_value;
  CreateMLValue<float>(cpu_alloc, kv_dims, key_data, &key_value);
  OrtValue value_value;
  CreateMLValue<float>(cpu_alloc, kv_dims, value_data, &value_value);
  OrtValue past_key_value;
  CreateMLValue<float>(cache_dims, past_key_data.data(), cpu_alloc->Info(), &past_key_value);
  OrtValue past_value_value;
  CreateMLValue<float>(cache_dims, past_value_data.data(), cpu_alloc->Info(), &past_value_value);
  OrtValue block_row_indices_value;
  CreateMLValue<int32_t>(cpu_alloc, block_row_dims, std::vector<int32_t>{0, 1, 3, 6, 10, 15}, &block_row_indices_value);
  OrtValue block_col_indices_value;
  CreateMLValue<int32_t>(cpu_alloc, block_col_dims, std::vector<int32_t>{0, 0, 1, 0, 1, 2, 0, 1, 2, 3, 0, 1, 2, 3, 4}, &block_col_indices_value);
  OrtValue total_sequence_length_value;
  CreateMLValue<int32_t>(cpu_alloc, scalar_dims, std::vector<int32_t>{total_sequence_length}, &total_sequence_length_value);
  OrtValue total_key_lengths_value;
  CreateMLValue<int32_t>(cpu_alloc, total_key_lengths_dims, total_key_lengths_data, &total_key_lengths_value);
  OrtValue cos_cache_value;
  CreateMLValue<float>(cpu_alloc, rotary_cache_dims, cos_cache_data, &cos_cache_value);
  OrtValue sin_cache_value;
  CreateMLValue<float>(cpu_alloc, rotary_cache_dims, sin_cache_data, &sin_cache_value);
  OrtValue output_value;
  CreateMLValue<float>(query_dims, output_data.data(), cpu_alloc->Info(), &output_value);

  std::unique_ptr<IOBinding> io_binding;
  ASSERT_STATUS_OK(session.NewIOBinding(&io_binding));
  ASSERT_STATUS_OK(io_binding->BindInput("query", query_value));
  ASSERT_STATUS_OK(io_binding->BindInput("key", key_value));
  ASSERT_STATUS_OK(io_binding->BindInput("value", value_value));
  ASSERT_STATUS_OK(io_binding->BindInput("past_key", past_key_value));
  ASSERT_STATUS_OK(io_binding->BindInput("past_value", past_value_value));
  ASSERT_STATUS_OK(io_binding->BindInput("block_row_indices", block_row_indices_value));
  ASSERT_STATUS_OK(io_binding->BindInput("block_col_indices", block_col_indices_value));
  ASSERT_STATUS_OK(io_binding->BindInput("total_sequence_length", total_sequence_length_value));
  ASSERT_STATUS_OK(io_binding->BindInput("key_total_sequence_lengths", total_key_lengths_value));
  ASSERT_STATUS_OK(io_binding->BindInput("cos_cache", cos_cache_value));
  ASSERT_STATUS_OK(io_binding->BindInput("sin_cache", sin_cache_value));
  ASSERT_STATUS_OK(io_binding->BindOutput("output", output_value));
  ASSERT_STATUS_OK(io_binding->BindOutput("present_key", past_key_value));
  ASSERT_STATUS_OK(io_binding->BindOutput("present_value", past_value_value));

  RunOptions run_options;
  ASSERT_STATUS_OK(session.Run(run_options, *io_binding));

  const auto& outputs = io_binding->GetOutputs();
  ASSERT_EQ(outputs.size(), 3u);
  EXPECT_EQ(outputs[1].Get<Tensor>().Data<float>(), past_key_data.data());
  EXPECT_EQ(outputs[2].Get<Tensor>().Data<float>(), past_value_data.data());

  const float* result = outputs[0].Get<Tensor>().Data<float>();
  const int64_t heads_per_group = num_heads / kv_num_heads;
  for (int64_t b = 0; b < batch_size; ++b) {
    for (int64_t s = 0; s < sequence_length; ++s) {
      // Outputs for padded query positions are not specified.
      if (is_prompt && s >= total_key_lengths_data[b]) continue;
      for (int64_t h = 0; h < num_heads; ++h) {
        for (int64_t d = 0; d < head_size; ++d) {
          EXPECT_NEAR(result[(b * sequence_length + s) * q_hidden_size + h * head_size + d],
                      static_cast<float>(1 + b * kv_num_heads + h / heads_per_group), 1e-5f);
        }
      }
    }

    const int64_t past_length = is_prompt ? 0 : total_key_lengths_data[b] - sequence_length;
    for (int64_t h = 0; h < kv_num_heads; ++h) {
      const float value = static_cast<float>(1 + b * kv_num_heads + h);
      for (int64_t s = 0; s < max_cache_sequence_length; ++s) {
        const bool valid_token = s < total_key_lengths_data[b];
        if (is_prompt && !valid_token) continue;
        const bool appended = s >= past_length && valid_token;
        const float expected_key = appended ? (do_rotary ? static_cast<float>(s + 1) : -value) : 0.0f;
        const float expected_value = valid_token ? value : 0.0f;
        for (int64_t d = 0; d < head_size; ++d) {
          const auto offset = static_cast<size_t>(
              ((b * kv_num_heads + h) * max_cache_sequence_length + s) * head_size + d);
          EXPECT_FLOAT_EQ(past_key_data[offset], expected_key);
          EXPECT_FLOAT_EQ(past_value_data[offset], expected_value);
        }
      }
    }
  }
}

template <typename T>
void RunSparseAttentionValidationTest(int64_t num_heads,
                                      int64_t kv_num_heads,
                                      int64_t block_size,
                                      int64_t query_width,
                                      int64_t kv_width,
                                      const std::string& expected_error,
                                      bool use_cuda = false,
                                      bool do_rotary = false,
                                      const std::vector<int64_t>& rotary_cache_dims = {4, 64}) {
  // Select an EP explicitly before constructing OpTester so a CUDA skip does not destroy an unexecuted tester.
  std::vector<std::unique_ptr<IExecutionProvider>> execution_providers;
  if (use_cuda) {
    auto cuda_ep = DefaultCudaExecutionProvider();
    if (!cuda_ep) GTEST_SKIP() << "CUDA EP is unavailable";
    execution_providers.push_back(std::move(cuda_ep));
  } else {
    execution_providers.push_back(DefaultCpuExecutionProvider());
  }

  OpTester test("SparseAttention", 1, onnxruntime::kMSDomain);
  test.AddAttribute<int64_t>("num_heads", num_heads);
  test.AddAttribute<int64_t>("kv_num_heads", kv_num_heads);
  test.AddAttribute<int64_t>("sparse_block_size", block_size);
  test.AddAttribute<int64_t>("do_rotary", do_rotary ? 1 : 0);
  test.AddInput<T>("query", {1, 1, query_width}, std::vector<T>(query_width, T(0.0f)));
  test.AddInput<T>("key", {1, 1, kv_width}, std::vector<T>(kv_width, T(0.0f)));
  test.AddInput<T>("value", {1, 1, kv_width}, std::vector<T>(kv_width, T(0.0f)));
  // Keep the tensor sizes fixed so invalid attributes do not affect test allocations.
  test.AddInput<T>("past_key", {1, 1, 4, 128}, std::vector<T>(512, T(0.0f)));
  test.AddInput<T>("past_value", {1, 1, 4, 128}, std::vector<T>(512, T(0.0f)));
  test.AddInput<int32_t>("block_row_indices", {1, 5}, {0, 0, 1, 1, 1});
  test.AddInput<int32_t>("block_col_indices", {1, 1}, {0});
  test.AddInput<int32_t>("total_sequence_length", {1}, {4});
  test.AddInput<int32_t>("key_total_sequence_lengths", {1}, {4});
  if (do_rotary) {
    const size_t count = static_cast<size_t>(TensorShape(rotary_cache_dims).Size());
    test.AddInput<T>("cos_cache", rotary_cache_dims, std::vector<T>(count, T(1.0f)));
    test.AddInput<T>("sin_cache", rotary_cache_dims, std::vector<T>(count, T(0.0f)));
  } else {
    test.AddOptionalInputEdge<T>();
    test.AddOptionalInputEdge<T>();
  }
  test.AddOutput<T>("output", {1, 1, query_width}, std::vector<T>(query_width, T(0.0f)));
  test.AddOutput<T>("present_key", {1, 1, 4, 128}, std::vector<T>(512, T(0.0f)));
  test.AddOutput<T>("present_value", {1, 1, 4, 128}, std::vector<T>(512, T(0.0f)));

  test.Run(OpTester::ExpectResult::kExpectFailure, expected_error, {}, nullptr, &execution_providers);
}

void RunSparseAttentionStatusTest(int64_t num_heads,
                                  int64_t kv_num_heads,
                                  int64_t sequence_length,
                                  int32_t total_sequence_length,
                                  int64_t query_width,
                                  int64_t kv_width,
                                  const std::string& expected_error,
                                  bool do_rotary = false,
                                  const std::vector<int64_t>& rotary_cache_dims = {4, 64},
                                  bool share_buffer = true) {
  std::unordered_map<std::string, int> domain_to_version = {{onnxruntime::kOnnxDomain, 13},
                                                            {onnxruntime::kMSDomain, 1}};
  std::vector<ONNX_NAMESPACE::FunctionProto> model_specific_functions;
  auto model = std::make_unique<Model>("sparse_attention_status_test", true, ModelMetaData(), PathString(),
                                       IOnnxRuntimeOpSchemaRegistryList(), domain_to_version,
                                       model_specific_functions, DefaultLoggingManager().DefaultLogger(),
                                       ModelOptions(true, true));
  onnxruntime::Graph& graph = model->MainGraph();

  ONNX_NAMESPACE::TypeProto tensor_float;
  tensor_float.mutable_tensor_type()->set_elem_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT);
  ONNX_NAMESPACE::TypeProto tensor_int32;
  tensor_int32.mutable_tensor_type()->set_elem_type(ONNX_NAMESPACE::TensorProto_DataType_INT32);

  auto& query_arg = graph.GetOrCreateNodeArg("query", &tensor_float);
  auto& key_arg = graph.GetOrCreateNodeArg("key", &tensor_float);
  auto& value_arg = graph.GetOrCreateNodeArg("value", &tensor_float);
  auto& past_key_arg = graph.GetOrCreateNodeArg("past_key", &tensor_float);
  auto& past_value_arg = graph.GetOrCreateNodeArg("past_value", &tensor_float);
  auto& block_row_indices_arg = graph.GetOrCreateNodeArg("block_row_indices", &tensor_int32);
  auto& block_col_indices_arg = graph.GetOrCreateNodeArg("block_col_indices", &tensor_int32);
  auto& total_sequence_length_arg = graph.GetOrCreateNodeArg("total_sequence_length", &tensor_int32);
  auto& key_total_sequence_lengths_arg = graph.GetOrCreateNodeArg("key_total_sequence_lengths", &tensor_int32);
  std::vector<onnxruntime::NodeArg*> input_defs = {&query_arg,
                                                   &key_arg,
                                                   &value_arg,
                                                   &past_key_arg,
                                                   &past_value_arg,
                                                   &block_row_indices_arg,
                                                   &block_col_indices_arg,
                                                   &total_sequence_length_arg,
                                                   &key_total_sequence_lengths_arg};
  if (do_rotary) {
    input_defs.push_back(&graph.GetOrCreateNodeArg("cos_cache", &tensor_float));
    input_defs.push_back(&graph.GetOrCreateNodeArg("sin_cache", &tensor_float));
  }

  auto& output_arg = graph.GetOrCreateNodeArg("output", &tensor_float);
  auto& present_key_arg = graph.GetOrCreateNodeArg("present_key", &tensor_float);
  auto& present_value_arg = graph.GetOrCreateNodeArg("present_value", &tensor_float);
  std::vector<onnxruntime::NodeArg*> output_defs = {&output_arg, &present_key_arg, &present_value_arg};

  NodeAttributes attrs{
      {"num_heads", utils::MakeAttribute("num_heads", num_heads)},
      {"kv_num_heads", utils::MakeAttribute("kv_num_heads", kv_num_heads)},
      {"sparse_block_size", utils::MakeAttribute("sparse_block_size", int64_t{16})},
      {"scale", utils::MakeAttribute("scale", 1.0f)},
      {"do_rotary", utils::MakeAttribute("do_rotary", int64_t{do_rotary ? 1 : 0})},
      {"rotary_interleaved", utils::MakeAttribute("rotary_interleaved", int64_t{0})},
  };

  auto& node = graph.AddNode("node1", "SparseAttention", "SparseAttention status test",
                             input_defs, output_defs, &attrs, onnxruntime::kMSDomain);
  node.SetExecutionProviderType(kCpuExecutionProvider);
  ASSERT_STATUS_OK(graph.Resolve());

  std::string model_string;
  model->ToProto().SerializeToString(&model_string);
  std::stringstream model_stream(model_string);

  SessionOptions session_options;
  session_options.session_logid = "SparseAttentionStatusTest";
  InferenceSession session(session_options, GetEnvironment());
  ASSERT_STATUS_OK(session.Load(model_stream));
  ASSERT_STATUS_OK(session.Initialize());

  auto cpu_alloc = TestCPUExecutionProvider()->CreatePreferredAllocators()[0];
  const int64_t head_size = query_width % num_heads == 0 ? query_width / num_heads : 128;
  const std::vector<int64_t> cache_dims = {1, kv_num_heads, 4, head_size};
  const size_t cache_size = static_cast<size_t>(TensorShape(cache_dims).Size());
  std::vector<float> past_key_data(cache_size, 0.0f);
  std::vector<float> past_value_data(cache_size, 0.0f);
  std::vector<float> present_key_data(cache_size, 0.0f);
  std::vector<float> present_value_data(cache_size, 0.0f);
  std::vector<float> output_data(static_cast<size_t>(sequence_length * query_width), 0.0f);

  OrtValue query_value;
  CreateMLValue<float>(cpu_alloc, {1, sequence_length, query_width},
                       std::vector<float>(static_cast<size_t>(sequence_length * query_width), 0.0f), &query_value);
  OrtValue key_value;
  CreateMLValue<float>(cpu_alloc, {1, sequence_length, kv_width},
                       std::vector<float>(static_cast<size_t>(sequence_length * kv_width), 0.0f), &key_value);
  OrtValue value_value;
  CreateMLValue<float>(cpu_alloc, {1, sequence_length, kv_width},
                       std::vector<float>(static_cast<size_t>(sequence_length * kv_width), 0.0f), &value_value);
  OrtValue past_key_value;
  CreateMLValue<float>(cache_dims, past_key_data.data(), cpu_alloc->Info(), &past_key_value);
  OrtValue past_value_value;
  CreateMLValue<float>(cache_dims, past_value_data.data(), cpu_alloc->Info(), &past_value_value);
  OrtValue present_key_value;
  CreateMLValue<float>(cache_dims, present_key_data.data(), cpu_alloc->Info(), &present_key_value);
  OrtValue present_value_value;
  CreateMLValue<float>(cache_dims, present_value_data.data(), cpu_alloc->Info(), &present_value_value);
  OrtValue block_row_indices_value;
  CreateMLValue<int32_t>(cpu_alloc, {1, 5}, std::vector<int32_t>{0, 0, 1, 1, 1}, &block_row_indices_value);
  OrtValue block_col_indices_value;
  CreateMLValue<int32_t>(cpu_alloc, {1, 1}, std::vector<int32_t>{0}, &block_col_indices_value);
  OrtValue total_sequence_length_value;
  CreateMLValue<int32_t>(cpu_alloc, {1}, std::vector<int32_t>{total_sequence_length}, &total_sequence_length_value);
  OrtValue total_key_lengths_value;
  CreateMLValue<int32_t>(cpu_alloc, {1}, std::vector<int32_t>{total_sequence_length}, &total_key_lengths_value);
  const std::vector<int64_t> output_dims = {1, sequence_length, query_width};
  OrtValue output_value;
  CreateMLValue<float>(output_dims, output_data.data(), cpu_alloc->Info(), &output_value);

  std::unique_ptr<IOBinding> io_binding;
  ASSERT_STATUS_OK(session.NewIOBinding(&io_binding));
  ASSERT_STATUS_OK(io_binding->BindInput("query", query_value));
  ASSERT_STATUS_OK(io_binding->BindInput("key", key_value));
  ASSERT_STATUS_OK(io_binding->BindInput("value", value_value));
  ASSERT_STATUS_OK(io_binding->BindInput("past_key", past_key_value));
  ASSERT_STATUS_OK(io_binding->BindInput("past_value", past_value_value));
  ASSERT_STATUS_OK(io_binding->BindInput("block_row_indices", block_row_indices_value));
  ASSERT_STATUS_OK(io_binding->BindInput("block_col_indices", block_col_indices_value));
  ASSERT_STATUS_OK(io_binding->BindInput("total_sequence_length", total_sequence_length_value));
  ASSERT_STATUS_OK(io_binding->BindInput("key_total_sequence_lengths", total_key_lengths_value));
  if (do_rotary) {
    const size_t count = static_cast<size_t>(TensorShape(rotary_cache_dims).Size());
    OrtValue cos_cache_value;
    CreateMLValue<float>(cpu_alloc, rotary_cache_dims, std::vector<float>(count, 1.0f), &cos_cache_value);
    OrtValue sin_cache_value;
    CreateMLValue<float>(cpu_alloc, rotary_cache_dims, std::vector<float>(count, 0.0f), &sin_cache_value);
    ASSERT_STATUS_OK(io_binding->BindInput("cos_cache", cos_cache_value));
    ASSERT_STATUS_OK(io_binding->BindInput("sin_cache", sin_cache_value));
  }
  ASSERT_STATUS_OK(io_binding->BindOutput("output", output_value));
  ASSERT_STATUS_OK(io_binding->BindOutput("present_key", share_buffer ? past_key_value : present_key_value));
  ASSERT_STATUS_OK(io_binding->BindOutput("present_value", share_buffer ? past_value_value : present_value_value));

  RunOptions run_options;
  const Status status = session.Run(run_options, *io_binding);
  EXPECT_EQ(status.Code(), common::StatusCode::INVALID_ARGUMENT) << status.ToString();
  EXPECT_NE(status.ErrorMessage().find(expected_error), std::string::npos) << status.ErrorMessage();
}

Status CheckSparseAttentionInputsWithLargeShapes(int num_heads, int kv_num_heads,
                                                 const std::vector<int64_t>& block_row_indices_dims,
                                                 const std::vector<int64_t>& block_col_indices_dims,
                                                 contrib::SparseAttentionParameters& params) {
  const OrtMemoryInfo cpu_memory_info(CPU, OrtDeviceAllocator);
  float dummy_float = 0.0f;
  int32_t dummy_int32 = 1;

  Tensor query(DataTypeImpl::GetType<float>(), TensorShape{1, 1, num_heads * 8}, &dummy_float, cpu_memory_info);
  Tensor key(DataTypeImpl::GetType<float>(), TensorShape{1, 1, kv_num_heads * 8}, &dummy_float, cpu_memory_info);
  Tensor value(DataTypeImpl::GetType<float>(), TensorShape{1, 1, kv_num_heads * 8}, &dummy_float, cpu_memory_info);
  Tensor past_key(DataTypeImpl::GetType<float>(), TensorShape{1, kv_num_heads, 1, 8}, &dummy_float, cpu_memory_info);
  Tensor past_value(DataTypeImpl::GetType<float>(), TensorShape{1, kv_num_heads, 1, 8}, &dummy_float,
                    cpu_memory_info);
  Tensor block_row_indices(DataTypeImpl::GetType<int32_t>(), TensorShape(block_row_indices_dims), &dummy_int32,
                           cpu_memory_info);
  Tensor block_col_indices(DataTypeImpl::GetType<int32_t>(), TensorShape(block_col_indices_dims), &dummy_int32,
                           cpu_memory_info);
  Tensor total_key_lengths(DataTypeImpl::GetType<int32_t>(), TensorShape{1}, &dummy_int32, cpu_memory_info);
  Tensor total_seq_len(DataTypeImpl::GetType<int32_t>(), TensorShape{1}, &dummy_int32, cpu_memory_info);

  params.num_heads = num_heads;
  params.kv_num_heads = kv_num_heads;
  params.sparse_block_size = 16;
  return contrib::sparse_attention_helper::CheckInputs(
      &params, &query, &key, &value, &past_key, &past_value, nullptr, nullptr, &block_row_indices, &block_col_indices,
      &total_key_lengths, &total_seq_len);
}

}  // namespace

TEST(SparseAttentionTest, RejectsOutOfRangeKeyTotalSequenceLengths) {
  RunSparseAttentionInvalidKeyLengthsTest({-5}, {1}, "key_total_sequence_lengths value -5 at batch index 0 is out of range [1, 4]");
}

TEST(SparseAttentionTest, RejectsKeyTotalSequenceLengthsShapeMismatch) {
  RunSparseAttentionInvalidKeyLengthsTest({4, 4}, {2}, "key_total_sequence_lengths must have shape (batch_size)");
}

TEST(SparseAttentionTest, RejectsPromptKeyTotalSequenceLengthsShorterThanSequenceLength) {
  RunSparseAttentionInvalidKeyLengthsTest({0}, {1},
                                          "key_total_sequence_lengths value 0 at batch index 0 is out of range [1, 1]",
                                          1);
}

TEST(SparseAttentionTest, AcceptsPromptKeyTotalSequenceLengthsForPaddedBatch) {
  RunSparseAttentionInputTest({5, 2}, 2, 5, 5);
}

TEST(SparseAttentionTest, ComputesAttentionForDifferentKeyLengths) {
  for (int64_t block_size : {16, 32, 64, 128}) {
    RunSparseAttentionInputTest({4, 2}, 2, 1, 4, false, block_size);
  }
}

TEST(SparseAttentionTest, ComputesGroupedHeadAttentionAndUpdatesKVCache) {
  RunSparseAttentionInputTest({16, 15}, 2, 1, 16, false, 16, /*num_heads=*/4);
}

TEST(SparseAttentionTest, ComputesRotaryForSingleTokenPromptBatch) {
  RunSparseAttentionInputTest({1, 1}, 2, 1, 1, true);
}

TEST(SparseAttentionTest, ComputesRotaryForMultipleNewTokens) {
  RunSparseAttentionInputTest({4, 3}, 2, 2, 4, true);
}

TEST(SparseAttentionTest, RejectsInconsistentHiddenSizes) {
  RunSparseAttentionValidationTest<float>(2, 1, 16, 257, 128,
                                          "query hidden size must be divisible by num_heads");
  for (int64_t width : {4, 127, 129}) {
    RunSparseAttentionValidationTest<float>(1, 1, 16, 128, width,
                                            "key hidden size must equal kv_num_heads * head_size");
  }
}

TEST(SparseAttentionTest, RejectsInvalidRotaryCacheShape) {
  const std::vector<std::vector<int64_t>> cache_shapes = {{}, {4}, {4, 64, 1}, {4, 0}};
  for (const auto& dims : cache_shapes) {
    RunSparseAttentionValidationTest<float>(
        1, 1, 16, 128, 128,
        dims.size() == 2 ? "cos_cache dimension 1 must be positive" : "cos_cache and sin_cache must have 2 dimensions",
        false, true, dims);
  }
}

TEST(SparseAttentionTest, CheckInputsReturnsInvalidArgumentForInvalidAttributes) {
  auto expect_invalid_argument = [](int num_heads, int kv_num_heads, int sparse_block_size,
                                    const std::string& expected_error) {
    contrib::SparseAttentionParameters params = {};
    params.num_heads = num_heads;
    params.kv_num_heads = kv_num_heads;
    params.sparse_block_size = sparse_block_size;
    const Status status = contrib::sparse_attention_helper::ValidateAttributes(params);
    EXPECT_EQ(status.Code(), common::StatusCode::INVALID_ARGUMENT) << status.ToString();
    EXPECT_NE(status.ErrorMessage().find(expected_error), std::string::npos) << status.ErrorMessage();
  };

  expect_invalid_argument(0, 1, 16, "num_heads must be positive and divisible by positive kv_num_heads");
  expect_invalid_argument(2, 0, 16, "num_heads must be positive and divisible by positive kv_num_heads");
  expect_invalid_argument(3, 2, 16, "num_heads must be positive and divisible by positive kv_num_heads");
  expect_invalid_argument(std::numeric_limits<int>::max(), 1, 16,
                          "num_heads + 2 * kv_num_heads must fit in int32");
  expect_invalid_argument(2, 1, 4, "sparse_block_size must be 16, 32, 64, or 128");
  expect_invalid_argument(2, 1, 1073741825, "sparse_block_size must be 16, 32, 64, or 128");
}

TEST(SparseAttentionTest, ReturnsInvalidArgumentStatusForInvalidRuntimeInputs) {
  RunSparseAttentionStatusTest(2, 1, 1, 4, 257, 128,
                               "query hidden size must be divisible by num_heads");
  RunSparseAttentionStatusTest(1, 1, 1, 4, 128, 129,
                               "key hidden size must equal kv_num_heads * head_size");
  RunSparseAttentionStatusTest(1, 1, 1, 4, 128, 128,
                               "cos_cache and sin_cache must have 2 dimensions",
                               /*do_rotary=*/true, /*rotary_cache_dims=*/{4});
  RunSparseAttentionStatusTest(1, 1, 2, 1, 128, 128,
                               "total_sequence_length must be no less than sequence_length");
  RunSparseAttentionStatusTest(1, 1, 1, 4, 128, 128,
                               "past_key/past_value and present_key/present_value must share the same buffer",
                               /*do_rotary=*/false, /*rotary_cache_dims=*/{4, 64}, /*share_buffer=*/false);
}

TEST(SparseAttentionTest, RejectsMaxSequenceLengthProductExceedingInt32) {
  constexpr int64_t max_blocks = std::numeric_limits<int32_t>::max() / 16 + 1;
  contrib::SparseAttentionParameters params = {};
  const Status status = CheckSparseAttentionInputsWithLargeShapes(
      1, 1, {1, max_blocks + 1}, {1, 1}, params);

  EXPECT_EQ(status.Code(), common::StatusCode::INVALID_ARGUMENT) << status.ToString();
  EXPECT_NE(status.ErrorMessage().find("max_blocks * sparse_block_size must fit in int32"), std::string::npos)
      << status.ErrorMessage();
}

TEST(SparseAttentionTest, RejectsBlockRowIndicesSizeExceedingInt32) {
  constexpr int64_t max_blocks = std::numeric_limits<int32_t>::max() / 16;
  contrib::SparseAttentionParameters params = {};
  const Status status = CheckSparseAttentionInputsWithLargeShapes(
      16, 8, {16, max_blocks + 1}, {16, 1}, params);

  EXPECT_EQ(status.Code(), common::StatusCode::INVALID_ARGUMENT) << status.ToString();
  EXPECT_NE(status.ErrorMessage().find("CSR tensor sizes must fit in int32"), std::string::npos)
      << status.ErrorMessage();
}

TEST(SparseAttentionTest, RejectsBlockColIndicesSizeExceedingInt32) {
  constexpr int64_t max_blocks = 50000;
  constexpr int64_t block_col_count = 134217728;
  contrib::SparseAttentionParameters params = {};
  const Status status = CheckSparseAttentionInputsWithLargeShapes(
      16, 8, {16, max_blocks + 1}, {16, block_col_count}, params);

  EXPECT_EQ(status.Code(), common::StatusCode::INVALID_ARGUMENT) << status.ToString();
  EXPECT_NE(status.ErrorMessage().find("CSR tensor sizes must fit in int32"), std::string::npos)
      << status.ErrorMessage();
}

TEST(SparseAttentionTest, AcceptsLargestBlockSequenceLengthWithinInt32) {
  constexpr int64_t max_blocks = std::numeric_limits<int32_t>::max() / 16;
  contrib::SparseAttentionParameters params = {};
  const Status status = CheckSparseAttentionInputsWithLargeShapes(
      1, 1, {1, max_blocks + 1}, {1, 1}, params);

  ASSERT_STATUS_OK(status);
  EXPECT_EQ(params.max_sequence_length, max_blocks * 16);
}

TEST(SparseAttentionTest, RejectsZeroDimBlockRowIndices) {
  OpTester test("SparseAttention", 1, onnxruntime::kMSDomain);
  test.AddAttribute<int64_t>("num_heads", 4);
  test.AddAttribute<int64_t>("kv_num_heads", 4);
  test.AddAttribute<int64_t>("sparse_block_size", 16);
  test.AddAttribute<float>("scale", 1.0f);
  test.AddAttribute<int64_t>("do_rotary", 0);
  test.AddAttribute<int64_t>("rotary_interleaved", 0);

  test.AddInput<float>("query", {1, 1, 32}, std::vector<float>(32, 0.0f));
  test.AddInput<float>("key", {1, 1, 32}, std::vector<float>(32, 0.0f));
  test.AddInput<float>("value", {1, 1, 32}, std::vector<float>(32, 0.0f));
  test.AddInput<float>("past_key", {1, 4, 4, 8}, std::vector<float>(128, 0.0f));
  test.AddInput<float>("past_value", {1, 4, 4, 8}, std::vector<float>(128, 0.0f));
  test.AddInput<int32_t>("block_row_indices", {0, 2}, {});
  test.AddInput<int32_t>("block_col_indices", {0, 1}, {});
  test.AddInput<int32_t>("total_sequence_length", {1}, {4});
  test.AddInput<int32_t>("key_total_sequence_lengths", {1}, {4});
  test.AddOptionalInputEdge<float>();
  test.AddOptionalInputEdge<float>();

  test.AddOutput<float>("output", {1, 1, 32}, std::vector<float>(32, 0.0f));
  test.AddOutput<float>("present_key", {1, 4, 4, 8}, std::vector<float>(128, 0.0f));
  test.AddOutput<float>("present_value", {1, 4, 4, 8}, std::vector<float>(128, 0.0f));

  std::vector<std::unique_ptr<IExecutionProvider>> execution_providers;
  execution_providers.push_back(DefaultCpuExecutionProvider());
  test.Run(OpTester::ExpectResult::kExpectFailure,
           "block_row_indices must have shape (num_layout, max_blocks + 1) where num_heads is divisible by num_layout.",
           {}, nullptr, &execution_providers);
}

#ifndef ORT_NO_EXCEPTIONS
// Invalid attributes are rejected in kernel construction, which aborts without exceptions.
TEST(SparseAttentionTest, RejectsInvalidBlockSize) {
  for (int64_t block_size : {int64_t{0}, int64_t{-16}, int64_t{8}, int64_t{1073741825}, int64_t{4294967312}}) {
    RunSparseAttentionValidationTest<float>(1, 1, block_size, 128, 128,
                                            "sparse_block_size must be 16, 32, 64, or 128");
  }
}

TEST(SparseAttentionTest, RejectsIncompatibleHeadCounts) {
  RunSparseAttentionValidationTest<float>(3, 2, 16, 384, 256,
                                          "num_heads must be divisible by kv_num_heads");
  RunSparseAttentionValidationTest<float>(1, 2, 16, 128, 256,
                                          "num_heads must be divisible by kv_num_heads");
  RunSparseAttentionValidationTest<float>(int64_t{1} << 32, 1, 16, 128, 128, "num_heads must fit in int32");
  RunSparseAttentionValidationTest<float>(1, int64_t{1} << 32, 16, 128, 128,
                                          "num_heads must be divisible by kv_num_heads");
  RunSparseAttentionValidationTest<float>(std::numeric_limits<int>::max(), 1, 16, 128, 128,
                                          "num_heads + 2 * kv_num_heads must fit in int32");
}

// Shape inference uses fail_shape_inference, which aborts without exceptions.
TEST(SparseAttentionTest, RejectsEmptyTotalSequenceLengthInitializer) {
  OpTester test("SparseAttention", 1, onnxruntime::kMSDomain);
  test.AddAttribute<int64_t>("num_heads", 2);
  test.AddAttribute<int64_t>("kv_num_heads", 2);
  test.AddAttribute<int64_t>("sparse_block_size", 16);
  test.AddAttribute<float>("scale", 1.0f);
  test.AddAttribute<int64_t>("do_rotary", 0);
  test.AddAttribute<int64_t>("rotary_interleaved", 0);

  test.AddInput<float>("query", {1, 1, 16}, std::vector<float>(16, 0.0f));
  test.AddInput<float>("key", {1, 1, 16}, std::vector<float>(16, 0.0f));
  test.AddInput<float>("value", {1, 1, 16}, std::vector<float>(16, 0.0f));
  test.AddInput<float>("past_key", {1, 2, 4, 8}, std::vector<float>(64, 0.0f));
  test.AddInput<float>("past_value", {1, 2, 4, 8}, std::vector<float>(64, 0.0f));
  test.AddInput<int32_t>("block_row_indices", {1, 5}, {0, 1, 2, 3, 4});
  test.AddInput<int32_t>("block_col_indices", {1, 1}, std::vector<int32_t>{0}, /*is_initializer=*/true);
  // Empty total_sequence_length initializer at input 7 must be rejected by shape inference.
  test.AddInput<int32_t>("total_sequence_length", {0}, std::vector<int32_t>{}, /*is_initializer=*/true);
  test.AddInput<int32_t>("key_total_sequence_lengths", {1}, {4});
  test.AddOptionalInputEdge<float>();
  test.AddOptionalInputEdge<float>();

  test.AddOutput<float>("output", {1, 1, 16}, std::vector<float>(16, 0.0f));
  test.AddOutput<float>("present_key", {1, 2, 4, 8}, std::vector<float>(64, 0.0f));
  test.AddOutput<float>("present_value", {1, 2, 4, 8}, std::vector<float>(64, 0.0f));

  std::vector<std::unique_ptr<IExecutionProvider>> execution_providers;
  execution_providers.push_back(DefaultCpuExecutionProvider());
  test.Run(OpTester::ExpectResult::kExpectFailure,
           "total_sequence_length input must contain a single element", {}, nullptr, &execution_providers);
}
#endif  // !ORT_NO_EXCEPTIONS

// Helper for CSR value-validation tests.
// Uses: num_heads=2, kv_num_heads=2, sparse_block_size=16, head_size=8.
// block_row_indices shape: (1, max_blocks+1), block_col_indices shape: (1, col_count).
// max_sequence_length = max_blocks * 16 must be >= total_sequence_length.
// These tests validate that element values in block_row_indices and block_col_indices are checked.
// Note: these tests expect failure via a returned Status (ORT_MAKE_STATUS), so they are safe in
// both exceptions-enabled and no-exceptions builds.
static void RunSparseAttentionCSRValidationTest(
    const std::vector<int32_t>& block_row_indices_data,
    const std::vector<int64_t>& block_row_indices_dims,
    const std::vector<int32_t>& block_col_indices_data,
    const std::vector<int64_t>& block_col_indices_dims,
    const std::string& expected_error) {
  OpTester test("SparseAttention", 1, onnxruntime::kMSDomain);
  test.AddAttribute<int64_t>("num_heads", 2);
  test.AddAttribute<int64_t>("kv_num_heads", 2);
  test.AddAttribute<int64_t>("sparse_block_size", 16);
  test.AddAttribute<float>("scale", 1.0f);
  test.AddAttribute<int64_t>("do_rotary", 0);
  test.AddAttribute<int64_t>("rotary_interleaved", 0);

  // head_size=8, num_heads=2 => hidden_size=16
  // sequence_length=1, batch_size=1
  test.AddInput<float>("query", {1, 1, 16}, std::vector<float>(16, 0.0f));
  test.AddInput<float>("key", {1, 1, 16}, std::vector<float>(16, 0.0f));
  test.AddInput<float>("value", {1, 1, 16}, std::vector<float>(16, 0.0f));
  // past_key/value: (batch_size=1, kv_num_heads=2, max_cache_seq_len=32, head_size=8)
  test.AddInput<float>("past_key", {1, 2, 32, 8}, std::vector<float>(512, 0.0f));
  test.AddInput<float>("past_value", {1, 2, 32, 8}, std::vector<float>(512, 0.0f));
  test.AddInput<int32_t>("block_row_indices", block_row_indices_dims, block_row_indices_data);
  test.AddInput<int32_t>("block_col_indices", block_col_indices_dims, block_col_indices_data);
  test.AddInput<int32_t>("total_sequence_length", {1}, {2});
  test.AddInput<int32_t>("key_total_sequence_lengths", {1}, {2});
  test.AddOptionalInputEdge<float>();
  test.AddOptionalInputEdge<float>();

  test.AddOutput<float>("output", {1, 1, 16}, std::vector<float>(16, 0.0f));
  test.AddOutput<float>("present_key", {1, 2, 32, 8}, std::vector<float>(512, 0.0f));
  test.AddOutput<float>("present_value", {1, 2, 32, 8}, std::vector<float>(512, 0.0f));

  std::vector<std::unique_ptr<IExecutionProvider>> execution_providers;
  execution_providers.push_back(DefaultCpuExecutionProvider());
  test.Run(OpTester::ExpectResult::kExpectFailure, expected_error, {}, nullptr, &execution_providers);
}

TEST(SparseAttentionTest, ValidatesLargeBlockLayout) {
  // The maximum number of blocks squared exceeds int32, but the actual CSR tensors remain small.
  constexpr int64_t max_blocks = 65536;
  std::vector<int32_t> row_indices(max_blocks + 1, 1);
  RunSparseAttentionCSRValidationTest(row_indices, {1, max_blocks + 1}, {0}, {1, 1},
                                      "block_row_indices[0][0] must be 0");
}

// block_row_indices[0][0] must be 0.
TEST(SparseAttentionTest, RejectsBlockRowIndicesFirstElementNonZero) {
  // shape (1, 3) => max_blocks=2, max_sequence_length=32
  RunSparseAttentionCSRValidationTest(
      {1, 1, 2}, {1, 3},  // row indices: first element is 1, not 0
      {0, 1}, {1, 2},     // col indices: valid
      "block_row_indices[0][0] must be 0");
}

// block_row_indices must be monotonically non-decreasing.
TEST(SparseAttentionTest, RejectsBlockRowIndicesNonMonotonic) {
  // shape (1, 3) => max_blocks=2
  RunSparseAttentionCSRValidationTest(
      {0, 2, 1}, {1, 3},  // row indices: 2 > 1 at row 1 (non-monotonic)
      {0, 1}, {1, 2},     // col indices: valid
      "block_row_indices values are not monotonically non-decreasing");
}

// block_row_indices values must not exceed block_col_indices column count.
TEST(SparseAttentionTest, RejectsBlockRowIndicesExceedsColCount) {
  // shape (1, 3) => max_blocks=2, col_count=2
  RunSparseAttentionCSRValidationTest(
      {0, 1, 3}, {1, 3},  // row indices: last element 3 > col_count=2
      {0, 1}, {1, 2},     // col indices shape (1, 2)
      "block_row_indices values are not monotonically non-decreasing");
}

// block_col_indices values must be in [0, max_blocks).
TEST(SparseAttentionTest, RejectsBlockColIndicesOutOfRange) {
  // shape (1, 3) => max_blocks=2
  RunSparseAttentionCSRValidationTest(
      {0, 1, 2}, {1, 3},  // row indices: valid
      {0, 2}, {1, 2},     // col indices: value 2 >= max_blocks=2
      "block_col_indices[0][1]=2 is out of valid range [0, 2)");
}

// block_col_indices negative values must be rejected.
TEST(SparseAttentionTest, RejectsBlockColIndicesNegative) {
  // shape (1, 3) => max_blocks=2
  RunSparseAttentionCSRValidationTest(
      {0, 1, 2}, {1, 3},  // row indices: valid
      {0, -1}, {1, 2},    // col indices: negative value
      "block_col_indices[0][1]=-1 is out of valid range [0, 2)");
}

// block_row_indices with negative values.
TEST(SparseAttentionTest, RejectsBlockRowIndicesNegative) {
  RunSparseAttentionCSRValidationTest(
      {0, -1, 2}, {1, 3},  // row indices: negative value at index 1
      {0, 1}, {1, 2},      // col indices: valid
      "block_row_indices values are not monotonically non-decreasing");
}

// block_col_indices with large OOB value (the original vulnerability scenario).
TEST(SparseAttentionTest, RejectsBlockColIndicesLargeValue) {
  // shape (1, 3) => max_blocks=2
  RunSparseAttentionCSRValidationTest(
      {0, 2, 2}, {1, 3},     // row indices: valid CSR format
      {0, 1048576}, {1, 2},  // col indices: 0x100000 far out of range
      "block_col_indices[0][1]=1048576 is out of valid range [0, 2)");
}

// Multi-layout: invalid col index in second layout only.
TEST(SparseAttentionTest, RejectsBlockColIndicesInvalidInSecondLayout) {
  // shape (2, 3) => num_layout=2, max_blocks=2
  // num_heads=2, so num_heads % num_layout == 0
  RunSparseAttentionCSRValidationTest(
      {0, 1, 2, 0, 1, 2}, {2, 3},  // row indices: valid for both layouts
      {0, 1, 0, 5}, {2, 2},        // col indices: layout 0 valid, layout 1 has 5 >= max_blocks=2
      "block_col_indices[1][1]=5 is out of valid range [0, 2)");
}

// Multi-layout: invalid row pointer in second layout only.
TEST(SparseAttentionTest, RejectsBlockRowIndicesInvalidInSecondLayout) {
  // shape (2, 3) => num_layout=2, max_blocks=2
  RunSparseAttentionCSRValidationTest(
      {0, 1, 2, 1, 1, 2}, {2, 3},  // row indices: layout 0 valid, layout 1 starts with 1 != 0
      {0, 1, 0, 1}, {2, 2},        // col indices: valid
      "block_row_indices[1][0] must be 0");
}

// Col index invalid within NNZ range but padding would be fine.
// row pointers say nnz=1, col[0] is invalid, col[1] is padding (not checked).
TEST(SparseAttentionTest, RejectsBlockColIndicesInvalidWithinNNZ) {
  // shape (1, 3) => max_blocks=2, row indices: {0, 1, 1} means row 0 has 1 entry, row 1 has 0
  // nnz = r[max_blocks] = r[2] = 1, so only col[0] is validated
  RunSparseAttentionCSRValidationTest(
      {0, 1, 1}, {1, 3},  // row indices: valid, nnz=1
      {99, 0}, {1, 2},    // col[0]=99 is out of range, col[1]=0 is padding (not checked)
      "block_col_indices[0][0]=99 is out of valid range [0, 2)");
}

#if defined(USE_CUDA)
TEST(SparseAttentionTest, CudaRejectsInconsistentHiddenSizes) {
  // Use CUDA's supported block/head sizes. Validation must precede device kernels and cache writes.
  for (bool do_rotary : {false, true}) {
    for (int64_t width : {4, 127, 129}) {
      RunSparseAttentionValidationTest<MLFloat16>(1, 1, 64, 128, width,
                                                  "key hidden size must equal kv_num_heads * head_size",
                                                  true, do_rotary);
    }
  }
  RunSparseAttentionValidationTest<MLFloat16>(2, 1, 64, 257, 128,
                                              "query hidden size must be divisible by num_heads", true);
}

// CUDA-specific CSR validation tests.
// CUDA SparseAttention requires head_size=128, sparse_block_size=64, and MLFloat16 inputs.
// These tests verify that the device-side ValidateCSRIndicesOnDevice kernel correctly
// rejects invalid CSR indices. Error messages are less detailed than CPU (no per-element info)
// because the CUDA kernel reports via a single error code.
// Note: OpTester does not share past/present buffers (no IOBinding), but that is fine here
// because the CSR validation runs before the shared-buffer check in ComputeInternal.
// These tests expect failure from validation, not from compute.
static void RunSparseAttentionCudaCSRValidationTest(
    const std::vector<int32_t>& block_row_indices_data,
    const std::vector<int64_t>& block_row_indices_dims,
    const std::vector<int32_t>& block_col_indices_data,
    const std::vector<int64_t>& block_col_indices_dims,
    const std::string& expected_error) {
  OpTester test("SparseAttention", 1, onnxruntime::kMSDomain);
  test.AddAttribute<int64_t>("num_heads", 1);
  test.AddAttribute<int64_t>("kv_num_heads", 1);
  test.AddAttribute<int64_t>("sparse_block_size", 64);
  test.AddAttribute<float>("scale", 1.0f);
  test.AddAttribute<int64_t>("do_rotary", 0);
  test.AddAttribute<int64_t>("rotary_interleaved", 0);

  // head_size=128, num_heads=1 => hidden_size=128
  // sequence_length=1, batch_size=1
  const int64_t hidden_size = 128;
  const int64_t max_cache_seq_len = 128;
  test.AddInput<MLFloat16>("query", {1, 1, hidden_size},
                           std::vector<MLFloat16>(hidden_size, MLFloat16(0.0f)));
  test.AddInput<MLFloat16>("key", {1, 1, hidden_size},
                           std::vector<MLFloat16>(hidden_size, MLFloat16(0.0f)));
  test.AddInput<MLFloat16>("value", {1, 1, hidden_size},
                           std::vector<MLFloat16>(hidden_size, MLFloat16(0.0f)));
  test.AddInput<MLFloat16>("past_key", {1, 1, max_cache_seq_len, hidden_size},
                           std::vector<MLFloat16>(max_cache_seq_len * hidden_size, MLFloat16(0.0f)));
  test.AddInput<MLFloat16>("past_value", {1, 1, max_cache_seq_len, hidden_size},
                           std::vector<MLFloat16>(max_cache_seq_len * hidden_size, MLFloat16(0.0f)));
  test.AddInput<int32_t>("block_row_indices", block_row_indices_dims, block_row_indices_data);
  test.AddInput<int32_t>("block_col_indices", block_col_indices_dims, block_col_indices_data);
  test.AddInput<int32_t>("total_sequence_length", {1}, {2});
  test.AddInput<int32_t>("key_total_sequence_lengths", {1}, {2});
  test.AddOptionalInputEdge<MLFloat16>();
  test.AddOptionalInputEdge<MLFloat16>();

  test.AddOutput<MLFloat16>("output", {1, 1, hidden_size},
                            std::vector<MLFloat16>(hidden_size, MLFloat16(0.0f)));
  test.AddOutput<MLFloat16>("present_key", {1, 1, max_cache_seq_len, hidden_size},
                            std::vector<MLFloat16>(max_cache_seq_len * hidden_size, MLFloat16(0.0f)));
  test.AddOutput<MLFloat16>("present_value", {1, 1, max_cache_seq_len, hidden_size},
                            std::vector<MLFloat16>(max_cache_seq_len * hidden_size, MLFloat16(0.0f)));

  // Run only on CUDA EP. CPU EP does not register MLFloat16 for SparseAttention with these params.
  std::vector<std::unique_ptr<IExecutionProvider>> execution_providers;
  execution_providers.push_back(DefaultCudaExecutionProvider());
  test.Run(OpTester::ExpectResult::kExpectFailure, expected_error, {}, nullptr, &execution_providers);
}

// CUDA: block_row_indices first element must be 0.
TEST(SparseAttentionTest, CudaRejectsBlockRowIndicesFirstElementNonZero) {
  // shape (1, 3) => max_blocks=2
  RunSparseAttentionCudaCSRValidationTest(
      {1, 1, 2}, {1, 3},
      {0, 1}, {1, 2},
      "block_row_indices first element must be 0 for all layouts");
}

// CUDA: block_row_indices must be monotonically non-decreasing.
TEST(SparseAttentionTest, CudaRejectsBlockRowIndicesNonMonotonic) {
  RunSparseAttentionCudaCSRValidationTest(
      {0, 2, 1}, {1, 3},
      {0, 1}, {1, 2},
      "block_row_indices values are not monotonically non-decreasing");
}

// CUDA: block_col_indices values must be in range.
TEST(SparseAttentionTest, CudaRejectsBlockColIndicesOutOfRange) {
  RunSparseAttentionCudaCSRValidationTest(
      {0, 1, 2}, {1, 3},
      {0, 99}, {1, 2},
      "block_col_indices value is out of valid range");
}

// CUDA: block_col_indices with large OOB value.
TEST(SparseAttentionTest, CudaRejectsBlockColIndicesLargeValue) {
  RunSparseAttentionCudaCSRValidationTest(
      {0, 2, 2}, {1, 3},
      {0, 1048576}, {1, 2},
      "block_col_indices value is out of valid range");
}

// CUDA: key_total_sequence_lengths out of range.
TEST(SparseAttentionTest, CudaRejectsKeyLengthOutOfRange) {
  OpTester test("SparseAttention", 1, onnxruntime::kMSDomain);
  test.AddAttribute<int64_t>("num_heads", 1);
  test.AddAttribute<int64_t>("kv_num_heads", 1);
  test.AddAttribute<int64_t>("sparse_block_size", 64);
  test.AddAttribute<float>("scale", 1.0f);
  test.AddAttribute<int64_t>("do_rotary", 0);
  test.AddAttribute<int64_t>("rotary_interleaved", 0);

  const int64_t hidden_size = 128;
  const int64_t max_cache_seq_len = 128;
  test.AddInput<MLFloat16>("query", {1, 1, hidden_size},
                           std::vector<MLFloat16>(hidden_size, MLFloat16(0.0f)));
  test.AddInput<MLFloat16>("key", {1, 1, hidden_size},
                           std::vector<MLFloat16>(hidden_size, MLFloat16(0.0f)));
  test.AddInput<MLFloat16>("value", {1, 1, hidden_size},
                           std::vector<MLFloat16>(hidden_size, MLFloat16(0.0f)));
  test.AddInput<MLFloat16>("past_key", {1, 1, max_cache_seq_len, hidden_size},
                           std::vector<MLFloat16>(max_cache_seq_len * hidden_size, MLFloat16(0.0f)));
  test.AddInput<MLFloat16>("past_value", {1, 1, max_cache_seq_len, hidden_size},
                           std::vector<MLFloat16>(max_cache_seq_len * hidden_size, MLFloat16(0.0f)));
  // Valid CSR: shape (1, 3) => max_blocks=2
  test.AddInput<int32_t>("block_row_indices", {1, 3}, {0, 1, 2});
  test.AddInput<int32_t>("block_col_indices", {1, 2}, {0, 1});
  test.AddInput<int32_t>("total_sequence_length", {1}, {4});
  // Invalid key length: -5 is out of range [1, 4]
  test.AddInput<int32_t>("key_total_sequence_lengths", {1}, {-5});
  test.AddOptionalInputEdge<MLFloat16>();
  test.AddOptionalInputEdge<MLFloat16>();

  test.AddOutput<MLFloat16>("output", {1, 1, hidden_size},
                            std::vector<MLFloat16>(hidden_size, MLFloat16(0.0f)));
  test.AddOutput<MLFloat16>("present_key", {1, 1, max_cache_seq_len, hidden_size},
                            std::vector<MLFloat16>(max_cache_seq_len * hidden_size, MLFloat16(0.0f)));
  test.AddOutput<MLFloat16>("present_value", {1, 1, max_cache_seq_len, hidden_size},
                            std::vector<MLFloat16>(max_cache_seq_len * hidden_size, MLFloat16(0.0f)));

  std::vector<std::unique_ptr<IExecutionProvider>> execution_providers;
  execution_providers.push_back(DefaultCudaExecutionProvider());
  test.Run(OpTester::ExpectResult::kExpectFailure,
           "key_total_sequence_lengths value is out of valid range",
           {}, nullptr, &execution_providers);
}
#endif  // USE_CUDA

}  // namespace test
}  // namespace onnxruntime
