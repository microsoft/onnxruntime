// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <algorithm>
#include <array>
#include <fstream>
#include <limits>
#include <memory>
#include <string>
#include <vector>
#include "gtest/gtest.h"
#include <gsl/gsl>
#include "core/graph/onnx_protobuf.h"
#include "core/providers/cpu/generator/random.h"
#include "core/providers/cpu/math/softmax_shared.h"
#include "contrib_ops/cpu/transformers/generation_shared.h"
#include "contrib_ops/cpu/transformers/sampling_cpu_helper.h"
#include "core/session/onnxruntime_cxx_api.h"
#include "test/common/cuda_op_test_utils.h"
#include "test/util/include/asserts.h"

#ifdef USE_CUDA
#include "core/providers/cuda/cuda_provider_options.h"
#endif

extern std::unique_ptr<Ort::Env> ort_env;

namespace onnxruntime {
namespace test {

// Multinomial returns vocab_size for a batch entry without finite scores. That is not a valid token, so it must not
// be marked in the presence mask, where it would land in the next batch entry or past the end of the buffer.
TEST(SamplingTest, PresenceMaskIgnoresInvalidSampledToken_CPU) {
  constexpr int batch_size = 3;
  constexpr int vocab_size = 4;
  constexpr size_t total_count = static_cast<size_t>(batch_size) * vocab_size;
  constexpr float neg_inf = -std::numeric_limits<float>::infinity();

  contrib::transformers::IGenerationParameters parameters{};
  parameters.batch_size = batch_size;
  parameters.vocab_size = vocab_size;
  parameters.top_p = 0.5f;
  parameters.filter_value = neg_inf;
  parameters.min_tokens_to_keep = 1;

  // Only the second batch entry has a finite score.
  std::vector<float> scores(total_count, neg_inf);
  scores[vocab_size + 2] = 1.0f;
  std::vector<float> sorted_scores(total_count);
  std::vector<float> cumulative_probs(total_count);
  std::vector<int32_t> next_tokens(batch_size);
  // The extra element detects a write past the end of the mask.
  std::vector<int32_t> mask_buffer(total_count + 1, 0);

  contrib::transformers::ISamplingState<float> sampling_state;
  sampling_state.sorted_scores = sorted_scores;
  sampling_state.cumulative_probs = cumulative_probs;
  sampling_state.presence_mask = gsl::make_span(mask_buffer).first(total_count);
  contrib::transformers::IGreedySearchState<float> greedy_state;
  greedy_state.next_tokens = next_tokens;

  AllocatorPtr allocator = CPUAllocator::DefaultInstance();
  gsl::span<float> scores_span(scores);
  ASSERT_STATUS_OK(contrib::SamplingCpuHelper::Sample<float>(allocator, /*thread_pool=*/nullptr, scores_span,
                                                             &sampling_state, &greedy_state, &parameters,
                                                             /*dumper=*/nullptr));

  EXPECT_EQ(next_tokens, (std::vector<int32_t>{vocab_size, 2, vocab_size}));
  std::vector<int32_t> expected_mask(total_count + 1, 0);
  expected_mask[vocab_size + 2] = 1;
  EXPECT_EQ(mask_buffer, expected_mask);
}

// Leaves only as many unpenalized tokens per batch entry as there are steps. Each step must then pick a token that
// was not generated before, which requires the penalty to reach every score and the mask to track sampled tokens.
TEST(SamplingTest, Gpt2SamplingPresencePenalty_CPU) {
  constexpr int64_t batch_size = 3;
  constexpr int64_t sequence_length = 12;
  constexpr int64_t vocab_size = 1000;
  constexpr size_t num_steps = 6;

  ONNX_NAMESPACE::ModelProto model;
  {
    std::ifstream model_file("testdata/transformers/tiny_gpt2_sampling.onnx", std::ios::binary);
    ASSERT_TRUE(model.ParseFromIstream(&model_file));
  }

  auto* graph = model.mutable_graph();
  auto* mask_input = graph->add_input();
  mask_input->set_name("presence_mask");
  auto* mask_type = mask_input->mutable_type()->mutable_tensor_type();
  mask_type->set_elem_type(ONNX_NAMESPACE::TensorProto_DataType_INT32);
  mask_type->mutable_shape()->add_dim()->set_dim_param("batch_size");
  mask_type->mutable_shape()->add_dim()->set_dim_value(vocab_size);

  auto sampling_node = std::find_if(graph->mutable_node()->begin(), graph->mutable_node()->end(),
                                    [](const auto& node) { return node.op_type() == "Sampling"; });
  ASSERT_NE(sampling_node, graph->mutable_node()->end());
  while (sampling_node->input_size() < 8) {
    sampling_node->add_input("");
  }
  sampling_node->set_input(7, "presence_mask");

  auto penalty = std::find_if(sampling_node->mutable_attribute()->begin(), sampling_node->mutable_attribute()->end(),
                              [](const auto& attr) { return attr.name() == "presence_penalty"; });
  ASSERT_NE(penalty, sampling_node->mutable_attribute()->end());
  penalty->set_f(1e6f);

  std::string model_data;
  ASSERT_TRUE(model.SerializeToString(&model_data));

  std::vector<int32_t> input_ids{
      0, 0, 0, 0, 0, 52, 195, 731, 321, 301, 734, 620,
      41, 554, 74, 622, 206, 222, 75, 223, 221, 198, 224, 572,
      0, 0, 0, 52, 328, 219, 328, 206, 288, 227, 896, 328};
  std::vector<int32_t> max_length{static_cast<int32_t>(sequence_length + num_steps)};
  std::vector<int32_t> min_length{1};
  std::vector<float> repetition_penalty{1.0f};

  const std::vector<std::vector<int32_t>> allowed_tokens{
      {10, 110, 210, 310, 410, 510},
      {21, 121, 221, 321, 421, 521},
      {32, 132, 232, 332, 432, 532}};
  std::vector<int32_t> presence_mask(static_cast<size_t>(batch_size * vocab_size), 1);
  for (size_t i = 0; i < allowed_tokens.size(); ++i) {
    for (int32_t token : allowed_tokens[i]) {
      presence_mask[i * vocab_size + token] = 0;
    }
  }
  const std::vector<int32_t> original_presence_mask = presence_mask;

  const std::array<int64_t, 2> input_ids_shape{batch_size, sequence_length};
  const std::array<int64_t, 2> presence_mask_shape{batch_size, vocab_size};
  const std::array<int64_t, 1> parameter_shape{1};

  Ort::MemoryInfo info("Cpu", OrtDeviceAllocator, 0, OrtMemTypeDefault);
  std::vector<Ort::Value> ort_inputs;
  ort_inputs.push_back(Ort::Value::CreateTensor(info, input_ids.data(), input_ids.size(),
                                                input_ids_shape.data(), input_ids_shape.size()));
  ort_inputs.push_back(Ort::Value::CreateTensor(info, max_length.data(), max_length.size(),
                                                parameter_shape.data(), parameter_shape.size()));
  ort_inputs.push_back(Ort::Value::CreateTensor(info, min_length.data(), min_length.size(),
                                                parameter_shape.data(), parameter_shape.size()));
  ort_inputs.push_back(Ort::Value::CreateTensor(info, repetition_penalty.data(), repetition_penalty.size(),
                                                parameter_shape.data(), parameter_shape.size()));
  ort_inputs.push_back(Ort::Value::CreateTensor(info, presence_mask.data(), presence_mask.size(),
                                                presence_mask_shape.data(), presence_mask_shape.size()));
  const char* input_names[] = {"input_ids", "max_length", "min_length", "repetition_penalty", "presence_mask"};
  const char* const output_names[] = {"sequences"};

  Ort::SessionOptions session_options;
  Ort::Session session(*ort_env, model_data.data(), model_data.size(), session_options);

  // Run twice to check that no mask state leaks between runs.
  for (int run = 0; run < 2; ++run) {
    auto ort_outputs = session.Run(Ort::RunOptions{}, input_names, ort_inputs.data(), ort_inputs.size(),
                                   output_names, 1);
    ASSERT_EQ(ort_outputs.size(), 1U);
    const std::vector<int64_t> expected_shape{batch_size, max_length[0]};
    ASSERT_EQ(ort_outputs[0].GetTensorTypeAndShapeInfo().GetShape(), expected_shape);

    const int32_t* sequences = ort_outputs[0].GetTensorData<int32_t>();
    for (size_t i = 0; i < allowed_tokens.size(); ++i) {
      const int32_t* generated_begin = sequences + i * max_length[0] + sequence_length;
      std::vector<int32_t> generated(generated_begin, generated_begin + num_steps);
      std::sort(generated.begin(), generated.end());
      EXPECT_EQ(generated, allowed_tokens[i]) << "run " << run << ", batch entry " << i;
    }
    EXPECT_EQ(presence_mask, original_presence_mask) << "The presence_mask input must not be modified";
  }
}

#if defined(__linux__) && !defined(__ANDROID__)
#if defined(USE_CUDA)
TEST(SamplingTest, Gpt2Sampling_GPU) {
  std::vector<int32_t> input_ids{
      0, 0, 0, 0, 0, 52, 195, 731, 321, 301, 734, 620,
      41, 554, 74, 622, 206, 222, 75, 223, 221, 198, 224, 572,
      0, 0, 0, 52, 328, 219, 328, 206, 288, 227, 896, 328};

  std::vector<int32_t> max_length{15};
  std::vector<int32_t> min_length{1};
  std::vector<float> repetition_penalty{1.0f};

  std::vector<int32_t> expected_output{
      0, 0, 0, 0, 0, 52, 195, 731, 321, 301, 734, 620, 125, 543, 668,
      41, 554, 74, 622, 206, 222, 75, 223, 221, 198, 224, 572, 776, 213, 697,
      0, 0, 0, 52, 328, 219, 328, 206, 288, 227, 896, 328, 450};

  const int64_t batch_size = 3;
  const int64_t sequence_length = 12;

  std::vector<int64_t> input_ids_shape{batch_size, sequence_length};
  std::vector<int64_t> parameter_shape{1};
  std::vector<int64_t> expected_output_shape{input_ids_shape[0], max_length[0]};

  Ort::MemoryInfo info("Cpu", OrtDeviceAllocator, 0, OrtMemTypeDefault);
  auto input_ids_tensor = Ort::Value::CreateTensor(
      info, input_ids.data(), input_ids.size(), input_ids_shape.data(), input_ids_shape.size());

  auto max_length_tensor = Ort::Value::CreateTensor(
      info, max_length.data(), max_length.size(), parameter_shape.data(), parameter_shape.size());

  auto min_length_tensor = Ort::Value::CreateTensor(
      info, min_length.data(), min_length.size(), parameter_shape.data(), parameter_shape.size());

  auto repetition_penalty_tensor = Ort::Value::CreateTensor(
      info, repetition_penalty.data(), repetition_penalty.size(), parameter_shape.data(), parameter_shape.size());

  std::vector<Ort::Value> ort_inputs;
  ort_inputs.push_back(std::move(input_ids_tensor));
  ort_inputs.push_back(std::move(max_length_tensor));
  ort_inputs.push_back(std::move(min_length_tensor));
  ort_inputs.push_back(std::move(repetition_penalty_tensor));
  const char* input_names[] = {"input_ids", "max_length", "min_length", "repetition_penalty"};
  const char* const output_names[] = {"sequences"};

  Ort::SessionOptions session_options;
#ifdef USE_CUDA
  constexpr int min_cuda_architecture = 530;
  if (!HasCudaEnvironment(min_cuda_architecture)) {
    LOGS_DEFAULT(WARNING) << "Hardware NOT support current architecture";
    return;
  }

  OrtCUDAProviderOptionsV2 cuda_options;
  cuda_options.use_tf32 = false;
  session_options.AppendExecutionProvider_CUDA_V2(cuda_options);
#endif

  Ort::Session session(*ort_env, ORT_TSTR("testdata/transformers/tiny_gpt2_sampling.onnx"), session_options);

  auto ort_outputs = session.Run(Ort::RunOptions{}, input_names, ort_inputs.data(), ort_inputs.size(),
                                 output_names, 1);

  ASSERT_EQ(ort_outputs.size(), 1U);
  const auto& sequences = ort_outputs[0];
  ASSERT_TRUE(sequences.IsTensor());

  auto result_ts = sequences.GetTensorTypeAndShapeInfo();
  ASSERT_EQ(ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32, result_ts.GetElementType());

  ASSERT_EQ(expected_output_shape, result_ts.GetShape());
  const auto* result_vals = sequences.GetTensorData<int32_t>();
  auto result_span = gsl::make_span(result_vals, expected_output.size());

  ASSERT_TRUE(std::equal(expected_output.cbegin(), expected_output.cend(), result_span.begin(), result_span.end()));
}
#endif

TEST(SamplingTest, Gpt2Sampling_CPU) {
  std::vector<int32_t> input_ids{
      0, 0, 0, 0, 0, 52, 195, 731, 321, 301, 734, 620,
      41, 554, 74, 622, 206, 222, 75, 223, 221, 198, 224, 572,
      0, 0, 0, 52, 328, 219, 328, 206, 288, 227, 896, 328};

  std::vector<int32_t> max_length{15};
  std::vector<int32_t> min_length{1};
  std::vector<float> repetition_penalty{1.0f};

  std::vector<int32_t> expected_output{
      0, 0, 0, 0, 0, 52, 195, 731, 321, 301, 734, 620, 125, 669, 28,
      41, 554, 74, 622, 206, 222, 75, 223, 221, 198, 224, 572, 475, 944, 527,
      0, 0, 0, 52, 328, 219, 328, 206, 288, 227, 896, 328, 210};

  const int64_t batch_size = 3;
  const int64_t sequence_length = 12;
  std::vector<int64_t> input_ids_shape{batch_size, sequence_length};

  std::vector<int64_t> parameter_shape{1};

  std::vector<int64_t> expected_output_shape{input_ids_shape[0], max_length[0]};

  Ort::MemoryInfo info("Cpu", OrtDeviceAllocator, 0, OrtMemTypeDefault);
  auto input_ids_tensor = Ort::Value::CreateTensor(
      info, input_ids.data(), input_ids.size(), input_ids_shape.data(), input_ids_shape.size());

  auto max_length_tensor = Ort::Value::CreateTensor(
      info, max_length.data(), max_length.size(), parameter_shape.data(), parameter_shape.size());

  auto min_length_tensor = Ort::Value::CreateTensor(
      info, min_length.data(), min_length.size(), parameter_shape.data(), parameter_shape.size());

  auto repetition_penalty_tensor = Ort::Value::CreateTensor(
      info, repetition_penalty.data(), repetition_penalty.size(), parameter_shape.data(), parameter_shape.size());

  std::vector<Ort::Value> ort_inputs;
  ort_inputs.push_back(std::move(input_ids_tensor));
  ort_inputs.push_back(std::move(max_length_tensor));
  ort_inputs.push_back(std::move(min_length_tensor));
  ort_inputs.push_back(std::move(repetition_penalty_tensor));
  const char* input_names[] = {"input_ids", "max_length", "min_length", "repetition_penalty"};
  const char* const output_names[] = {"sequences"};

  Ort::SessionOptions session_options;
  Ort::Session session(*ort_env, ORT_TSTR("testdata/transformers/tiny_gpt2_sampling.onnx"), session_options);

  auto ort_outputs = session.Run(Ort::RunOptions{}, input_names, ort_inputs.data(), ort_inputs.size(),
                                 output_names, 1);

  ASSERT_EQ(ort_outputs.size(), 1U);
  const auto& sequences = ort_outputs[0];
  ASSERT_TRUE(sequences.IsTensor());

  auto result_ts = sequences.GetTensorTypeAndShapeInfo();
  ASSERT_EQ(ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32, result_ts.GetElementType());

  ASSERT_EQ(expected_output_shape, result_ts.GetShape());
  const auto* result_vals = sequences.GetTensorData<int32_t>();
  auto result_span = gsl::make_span(result_vals, expected_output.size());

  ASSERT_TRUE(std::equal(expected_output.cbegin(), expected_output.cend(), result_span.begin(), result_span.end()));
}

// Regression test for the out-of-bounds access caused by an out-of-range `min_tokens_to_keep` graph attribute.
// The model is identical to tiny_gpt2_sampling.onnx except that min_tokens_to_keep is set to 1,000,000, which is
// far larger than vocab_size. On the CPU path this makes the unsigned loop bound `vocab_size - min_tokens_to_keep`
// in cumulate_and_filter() underflow and walk off the cumulative_probs heap buffer; the CUDA path uses the same
// attribute in its filter logits kernel. The fix rejects the model at Run() time, so we expect a clean failure
// (exception mentioning min_tokens_to_keep) instead of memory corruption or a crash.
static void RunInvalidMinTokensToKeepModelExpectFailure(Ort::SessionOptions& session_options) {
  std::vector<int32_t> input_ids{
      0, 0, 0, 0, 0, 52, 195, 731, 321, 301, 734, 620,
      41, 554, 74, 622, 206, 222, 75, 223, 221, 198, 224, 572,
      0, 0, 0, 52, 328, 219, 328, 206, 288, 227, 896, 328};

  std::vector<int32_t> max_length{15};
  std::vector<int32_t> min_length{1};
  std::vector<float> repetition_penalty{1.0f};

  const int64_t batch_size = 3;
  const int64_t sequence_length = 12;
  std::vector<int64_t> input_ids_shape{batch_size, sequence_length};
  std::vector<int64_t> parameter_shape{1};

  Ort::MemoryInfo info("Cpu", OrtDeviceAllocator, 0, OrtMemTypeDefault);
  auto input_ids_tensor = Ort::Value::CreateTensor(
      info, input_ids.data(), input_ids.size(), input_ids_shape.data(), input_ids_shape.size());
  auto max_length_tensor = Ort::Value::CreateTensor(
      info, max_length.data(), max_length.size(), parameter_shape.data(), parameter_shape.size());
  auto min_length_tensor = Ort::Value::CreateTensor(
      info, min_length.data(), min_length.size(), parameter_shape.data(), parameter_shape.size());
  auto repetition_penalty_tensor = Ort::Value::CreateTensor(
      info, repetition_penalty.data(), repetition_penalty.size(), parameter_shape.data(), parameter_shape.size());

  std::vector<Ort::Value> ort_inputs;
  ort_inputs.push_back(std::move(input_ids_tensor));
  ort_inputs.push_back(std::move(max_length_tensor));
  ort_inputs.push_back(std::move(min_length_tensor));
  ort_inputs.push_back(std::move(repetition_penalty_tensor));
  const char* input_names[] = {"input_ids", "max_length", "min_length", "repetition_penalty"};
  const char* const output_names[] = {"sequences"};

  Ort::Session session(*ort_env, ORT_TSTR("testdata/transformers/tiny_gpt2_sampling_invalid_min_tokens.onnx"),
                       session_options);

  try {
    session.Run(Ort::RunOptions{}, input_names, ort_inputs.data(), ort_inputs.size(), output_names, 1);
    FAIL() << "Run() unexpectedly succeeded with an out-of-range min_tokens_to_keep";
  } catch (const Ort::Exception& ex) {
    EXPECT_NE(std::string(ex.what()).find("min_tokens_to_keep"), std::string::npos) << ex.what();
  }
}

TEST(SamplingTest, InvalidMinTokensToKeep_CPU) {
  Ort::SessionOptions session_options;
  RunInvalidMinTokensToKeepModelExpectFailure(session_options);
}

#if defined(USE_CUDA)
TEST(SamplingTest, InvalidMinTokensToKeep_GPU) {
  constexpr int min_cuda_architecture = 530;
  if (!HasCudaEnvironment(min_cuda_architecture)) {
    LOGS_DEFAULT(WARNING) << "Hardware NOT support current architecture";
    return;
  }

  Ort::SessionOptions session_options;
  OrtCUDAProviderOptionsV2 cuda_options;
  cuda_options.use_tf32 = false;
  session_options.AppendExecutionProvider_CUDA_V2(cuda_options);
  RunInvalidMinTokensToKeepModelExpectFailure(session_options);
}
#endif
#endif
}  // namespace test
}  // namespace onnxruntime
