// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <memory>
#include <vector>
#include "gtest/gtest.h"
#include <gsl/gsl>
#include "core/session/onnxruntime_cxx_api.h"
#include "test/common/cuda_op_test_utils.h"

#ifdef USE_CUDA
#include <fstream>
#include <string>
#include "core/graph/onnx_protobuf.h"
#include "core/providers/cuda/cuda_provider_options.h"
#endif

extern std::unique_ptr<Ort::Env> ort_env;

namespace onnxruntime {
namespace test {

TEST(GreedySearchTest, GptGreedySearchFp16_VocabPadded) {
  std::vector<int64_t> input_ids_shape{2, 4};
  std::vector<int32_t> input_ids{
      0, 0, 0, 52, 0, 0, 195, 731};

  std::vector<int64_t> parameter_shape{1};
  std::vector<int32_t> max_length{10};
  std::vector<int32_t> min_length{1};
  std::vector<float> repetition_penalty{1.0f};

  std::vector<int64_t> expected_output_shape{input_ids_shape[0], max_length[0]};

  std::vector<int32_t> expected_output{
      0, 0, 0, 52, 204, 204, 204, 204, 204, 204,
      0, 0, 195, 731, 731, 114, 114, 114, 114, 114};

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

#ifdef USE_CUDA
  constexpr int min_cuda_architecture = 530;
  bool is_cuda = HasCudaEnvironment(min_cuda_architecture);
#else
  bool is_cuda = false;
#endif

  if (is_cuda) {
    Ort::SessionOptions session_options;
#ifdef USE_CUDA
    if (is_cuda) {
      OrtCUDAProviderOptionsV2 cuda_options;
      cuda_options.use_tf32 = false;
      session_options.AppendExecutionProvider_CUDA_V2(cuda_options);
    }
#endif

    // The following model was obtained by padding the vocabulary size in testdata/transformers/tiny_gpt2_beamsearch_fp16.onnx
    // (by making beam_size == 1) from 1000 to 1600 (just for illustrative and testing purposes) to see if the greedy search
    // implementation can handle such a scenario.
    // Check beam_search_test.cc to see how tiny_gpt2_beamsearch_fp16.onnx was generated.
    Ort::Session session(*ort_env, ORT_TSTR("testdata/transformers/tiny_gpt2_greedysearch_fp16_padded_vocab.onnx"), session_options);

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
}

TEST(GreedySearchTest, GptGreedySearchFp32) {
  std::vector<int64_t> input_ids_shape{2, 4};
  std::vector<int32_t> input_ids{
      0, 0, 0, 52, 0, 0, 195, 731};

  std::vector<int64_t> parameter_shape{1};
  std::vector<int32_t> max_length{10};
  std::vector<int32_t> min_length{1};
  std::vector<float> repetition_penalty{1.0f};

  std::vector<int64_t> expected_output_shape{input_ids_shape[0], max_length[0]};

  std::vector<int32_t> expected_output{
      0, 0, 0, 52, 204, 204, 204, 204, 204, 204,
      0, 0, 195, 731, 731, 114, 114, 114, 114, 114};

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

#ifdef USE_CUDA
  constexpr int min_cuda_architecture = 530;
  bool is_cuda = HasCudaEnvironment(min_cuda_architecture);
#else
  bool is_cuda = false;
#endif

  if (is_cuda) {
    Ort::SessionOptions session_options;
#ifdef USE_CUDA
    if (is_cuda) {
      OrtCUDAProviderOptionsV2 cuda_options;
      cuda_options.use_tf32 = false;
      session_options.AppendExecutionProvider_CUDA_V2(cuda_options);
    }
#endif

    Ort::Session session(*ort_env, ORT_TSTR("testdata/transformers/tiny_gpt2_greedysearch_with_init_decoder.onnx"), session_options);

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
}

#ifdef USE_CUDA
static void TestNoRepeatBigram(const char* model_path, const char* op_type,
                               std::vector<int32_t> input_ids, int64_t batch_size,
                               int64_t input_length, int32_t max_length) {
  constexpr int min_cuda_architecture = 530;
  if (!HasCudaEnvironment(min_cuda_architecture)) {
    GTEST_SKIP() << "CUDA device is unavailable";
  }

  std::ifstream model_stream(model_path, std::ios::binary);
  ASSERT_TRUE(model_stream.is_open());
  ONNX_NAMESPACE::ModelProto model;
  ASSERT_TRUE(model.ParseFromIstream(&model_stream));
  int matching_nodes = 0;
  for (auto& node : *model.mutable_graph()->mutable_node()) {
    if (node.op_type() != op_type) {
      continue;
    }
    ++matching_nodes;
    ONNX_NAMESPACE::AttributeProto* ngram = nullptr;
    for (auto& attr : *node.mutable_attribute()) {
      if (attr.name() == "no_repeat_ngram_size") {
        ngram = &attr;
        break;
      }
    }
    if (!ngram) {
      ngram = node.add_attribute();
      ngram->set_name("no_repeat_ngram_size");
    }
    ngram->set_type(ONNX_NAMESPACE::AttributeProto_AttributeType_INT);
    ngram->set_i(2);
  }
  ASSERT_EQ(matching_nodes, 1);
  std::string model_data;
  ASSERT_TRUE(model.SerializeToString(&model_data));

  Ort::SessionOptions session_options;
  OrtCUDAProviderOptionsV2 cuda_options;
  cuda_options.use_tf32 = false;
  session_options.AppendExecutionProvider_CUDA_V2(cuda_options);
  Ort::Session session(*ort_env, model_data.data(), model_data.size(), session_options);

  std::vector<int64_t> input_shape{batch_size, input_length};
  std::vector<int64_t> parameter_shape{1};
  int32_t min_length = 1;
  Ort::MemoryInfo info("Cpu", OrtDeviceAllocator, 0, OrtMemTypeDefault);
  const char* input_names[] = {"input_ids", "max_length", "min_length", "repetition_penalty"};
  const char* output_names[] = {"sequences"};
  for (float penalty : {1.0f, 1.2f}) {
    SCOPED_TRACE(penalty);
    std::vector<Ort::Value> inputs;
    inputs.push_back(Ort::Value::CreateTensor(info, input_ids.data(), input_ids.size(),
                                              input_shape.data(), input_shape.size()));
    inputs.push_back(Ort::Value::CreateTensor(info, &max_length, 1, parameter_shape.data(), parameter_shape.size()));
    inputs.push_back(Ort::Value::CreateTensor(info, &min_length, 1, parameter_shape.data(), parameter_shape.size()));
    inputs.push_back(Ort::Value::CreateTensor(info, &penalty, 1, parameter_shape.data(), parameter_shape.size()));
    auto outputs = session.Run(Ort::RunOptions{}, input_names, inputs.data(), inputs.size(), output_names, 1);
    ASSERT_EQ(outputs.size(), 1U);
    ASSERT_EQ(outputs[0].GetTensorTypeAndShapeInfo().GetShape(),
              (std::vector<int64_t>{batch_size, max_length}));
    const auto* sequences = outputs[0].GetTensorData<int32_t>();
    for (int64_t batch = 0; batch < batch_size; ++batch) {
      const auto* sequence = sequences + batch * max_length;
      for (int64_t pos = input_length; pos < max_length; ++pos) {
        for (int64_t previous = 1; previous < pos; ++previous) {
          EXPECT_FALSE(sequence[previous - 1] == sequence[pos - 1] && sequence[previous] == sequence[pos])
              << "batch " << batch << ", position " << pos;
        }
      }
    }
    if (std::string(op_type) == "GreedySearch" && penalty == 1.0f) {
      EXPECT_EQ(sequences[input_length], 204);
      EXPECT_EQ(sequences[input_length + 1], 204);
      EXPECT_NE(sequences[input_length + 2], 204);
    }
  }
}

TEST(GreedySearchTest, NoRepeatBigram_CUDA) {
  TestNoRepeatBigram("testdata/transformers/tiny_gpt2_greedysearch_with_init_decoder.onnx",
                     "GreedySearch", {0, 0, 0, 52, 0, 0, 195, 731}, 2, 4, 7);
}

#if defined(__linux__) && !defined(__ANDROID__)
TEST(SamplingTest, NoRepeatBigram_CUDA) {
  TestNoRepeatBigram("testdata/transformers/tiny_gpt2_sampling.onnx",
                     "Sampling",
                     {0, 0, 0, 0, 0, 52, 195, 731, 321, 301, 734, 620,
                      41, 554, 74, 622, 206, 222, 75, 223, 221, 198, 224, 572,
                      0, 0, 0, 52, 328, 219, 328, 206, 288, 227, 896, 328},
                     3, 12, 13);
}
#endif
#endif

}  // namespace test
}  // namespace onnxruntime
