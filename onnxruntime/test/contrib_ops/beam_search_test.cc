// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <limits>
#include <memory>
#include <vector>
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include <gsl/gsl>
#include "core/graph/model.h"
#include "core/session/onnxruntime_cxx_api.h"
#include "test/common/cuda_op_test_utils.h"
#include "test/util/include/current_test_name.h"
#include "test/unittest_util/model_tester.h"
#include "test/util/include/scoped_env_vars.h"
#include "contrib_ops/cpu/transformers/generation_device_helper.h"
#include "contrib_ops/cpu/transformers/generation_shared.h"
#include "contrib_ops/cpu/transformers/beam_search_parameters.h"
#include "contrib_ops/cpu/transformers/beam_search_scorer.h"
#include "contrib_ops/cpu/transformers/logits_processor.h"
#include "contrib_ops/cpu/transformers/subgraph_gpt.h"
#include "contrib_ops/cpu/transformers/subgraph_whisper_encoder.h"

#ifdef USE_CUDA
#include <cuda_runtime.h>
#include "contrib_ops/cuda/transformers/generation_cuda_impl.h"
#include "core/providers/cuda/cuda_provider_options.h"
#endif

extern std::unique_ptr<Ort::Env> ort_env;

namespace onnxruntime {
namespace test {

namespace {

class TestSequences : public contrib::transformers::ISequences {
 public:
  explicit TestSequences(std::vector<int32_t> sequence)
      : sequence_{std::move(sequence)} {}

  gsl::span<const int32_t> GetSequence(int /*beam_index*/) const override {
    return sequence_;
  }
  gsl::span<const int32_t> GetCurrentDeviceSequences() const override { return {}; }
  gsl::span<int32_t> GetNextDeviceSequences() override { return {}; }
  int GetSequenceLength() const override { return static_cast<int>(sequence_.size()); }
  int GetMaxLength() const override { return static_cast<int>(sequence_.size()); }

 private:
  std::vector<int32_t> sequence_;
};

contrib::transformers::TimestampLogitsProcessor<float> MakeTimestampProcessor(int eos_token_id) {
  return {eos_token_id,
          /*start_of_transcript_token_id=*/1,
          /*translate_token_id=*/2,
          /*transcribe_token_id=*/3,
          /*start_of_lm_token_id=*/4,
          /*no_timestamps_token_id=*/0,
          /*beginning_timestamp_token_id=*/5,
          /*max_initial_timestamp_index=*/2};
}

}  // namespace

TEST(WhisperEncoderSubgraphTest, ReportsInvalidSecondInputName) {
  NodeArg encoder_input("encoder_input_ids", nullptr);
  NodeArg invalid_decoder_input("wrong_name", nullptr);

  const auto status = contrib::transformers::ValidateWhisperEncoderInputNames(encoder_input, invalid_decoder_input);

  ASSERT_FALSE(status.IsOK());
  EXPECT_THAT(status.ErrorMessage(), testing::HasSubstr("got: wrong_name"));
}

TEST(BeamSearchParametersTest, SetSubgraphParametersRejectsOversizedVocabSize) {
  contrib::transformers::BeamSearchParameters parameters;
  parameters.vocab_size = 150;

  EXPECT_THROW(parameters.SetSubgraphParameters(128, 1, 1, 1), OnnxRuntimeException);
}

TEST(BeamSearchParametersTest, SetSubgraphParametersAllowsPaddedVocabSize) {
  contrib::transformers::BeamSearchParameters parameters;
  parameters.vocab_size = 64;

  parameters.SetSubgraphParameters(128, 2, 4, 6);

  EXPECT_EQ(parameters.vocab_size, 64);
  EXPECT_EQ(parameters.num_heads, 2);
}

TEST(BeamSearchParametersTest, SetSubgraphParametersUsesSubgraphSizeWhenAttributeIsDefault) {
  contrib::transformers::BeamSearchParameters parameters;
  parameters.vocab_size = -1;

  parameters.SetSubgraphParameters(128, 2, 4, 6);

  EXPECT_EQ(parameters.vocab_size, 128);
  EXPECT_EQ(parameters.num_heads, 2);
}

TEST(BeamSearchParametersTest, RejectsNegativeWhisperBeginningTimestampTokenId) {
  contrib::transformers::BeamSearchParameters parameters;
  parameters.vocab_size = 128;
  parameters.model_type = contrib::transformers::IGenerationParameters::kModelTypeWhisper;
  parameters.logits_processor = contrib::transformers::IGenerationParameters::kLogitsProcessorTypeWhisper;
  parameters.beginning_timestamp_token_id = -1;
  parameters.eos_token_id = 127;

  EXPECT_THROW(parameters.ValidateWhisperTimestampTokenId(), OnnxRuntimeException);
}

TEST(BeamSearchParametersTest, RejectsZeroWhisperBeginningTimestampTokenId) {
  contrib::transformers::BeamSearchParameters parameters;
  parameters.vocab_size = 128;
  parameters.model_type = contrib::transformers::IGenerationParameters::kModelTypeWhisper;
  parameters.logits_processor = contrib::transformers::IGenerationParameters::kLogitsProcessorTypeWhisper;
  parameters.beginning_timestamp_token_id = 0;
  parameters.eos_token_id = 127;

  EXPECT_THROW(parameters.ValidateWhisperTimestampTokenId(), OnnxRuntimeException);
}

TEST(BeamSearchParametersTest, RejectsWhisperBeginningTimestampTokenIdEqualToVocabSize) {
  contrib::transformers::BeamSearchParameters parameters;
  parameters.vocab_size = 128;
  parameters.model_type = contrib::transformers::IGenerationParameters::kModelTypeWhisper;
  parameters.logits_processor = contrib::transformers::IGenerationParameters::kLogitsProcessorTypeWhisper;
  parameters.beginning_timestamp_token_id = 128;
  parameters.eos_token_id = 127;

  EXPECT_THROW(parameters.ValidateWhisperTimestampTokenId(), OnnxRuntimeException);
}

TEST(BeamSearchParametersTest, AcceptsValidWhisperBeginningTimestampTokenId) {
  contrib::transformers::BeamSearchParameters parameters;
  parameters.vocab_size = 128;
  parameters.model_type = contrib::transformers::IGenerationParameters::kModelTypeWhisper;
  parameters.logits_processor = contrib::transformers::IGenerationParameters::kLogitsProcessorTypeWhisper;
  parameters.beginning_timestamp_token_id = 1;
  parameters.eos_token_id = 127;

  EXPECT_NO_THROW(parameters.ValidateWhisperTimestampTokenId());
}

TEST(BeamSearchParametersTest, ValidatesWhisperEosTokenIdAgainstVocabSize) {
  contrib::transformers::BeamSearchParameters parameters;
  parameters.vocab_size = 8;
  parameters.model_type = contrib::transformers::IGenerationParameters::kModelTypeWhisper;
  parameters.logits_processor = contrib::transformers::IGenerationParameters::kLogitsProcessorTypeWhisper;
  parameters.beginning_timestamp_token_id = 5;

  parameters.eos_token_id = 7;
  EXPECT_NO_THROW(parameters.ValidateWhisperTimestampTokenId());
  for (int invalid_eos : {8, 9, std::numeric_limits<int>::max()}) {
    parameters.eos_token_id = invalid_eos;
    EXPECT_THROW(parameters.ValidateWhisperTimestampTokenId(), OnnxRuntimeException);
  }
}

TEST(TimestampLogitsProcessorTest, RejectsInvalidBoundsBeforeMutatingScores) {
  constexpr int vocab_size = 8;
  TestSequences valid_sequence({5, 2, 5});
  for (int invalid_eos : {vocab_size, vocab_size + 1, std::numeric_limits<int>::max()}) {
    std::vector<float> scores(vocab_size, 1.0f);
    auto scores_span = gsl::make_span(scores);
    contrib::transformers::NextTokenScores<float> next_token_scores{scores_span, 1, vocab_size};
    auto processor = MakeTimestampProcessor(invalid_eos);

    EXPECT_THROW(processor.Process(&valid_sequence, next_token_scores), OnnxRuntimeException);
    EXPECT_EQ(scores, std::vector<float>(vocab_size, 1.0f));
  }

  for (int invalid_timestamp : {vocab_size, vocab_size + 1, std::numeric_limits<int>::max()}) {
    std::vector<float> scores(vocab_size, 1.0f);
    auto scores_span = gsl::make_span(scores);
    contrib::transformers::NextTokenScores<float> next_token_scores{scores_span, 1, vocab_size};
    auto processor = MakeTimestampProcessor(vocab_size - 1);
    TestSequences sequence({5, 2, invalid_timestamp});

    EXPECT_THROW(processor.Process(&sequence, next_token_scores), OnnxRuntimeException);
    EXPECT_EQ(scores, std::vector<float>(vocab_size, 1.0f));
  }
}

TEST(TimestampLogitsProcessorTest, AcceptsVocabularyBoundaryTokens) {
  constexpr int vocab_size = 8;
  std::vector<float> scores(vocab_size, 1.0f);
  auto scores_span = gsl::make_span(scores);
  contrib::transformers::NextTokenScores<float> next_token_scores{scores_span, 1, vocab_size};
  auto processor = MakeTimestampProcessor(vocab_size - 1);
  TestSequences sequence({5, 2, vocab_size - 1});

  EXPECT_NO_THROW(processor.Process(&sequence, next_token_scores));
}

TEST(BeamSearchParametersTest, ValidatesWhisperCrossQKPairCountWithoutRequiringUniquePairs) {
  contrib::transformers::BeamSearchParameters parameters;
  parameters.num_layers = 1;
  parameters.num_heads = 1;

  EXPECT_NO_THROW(parameters.ValidateWhisperCrossQKPairCount(0));
  EXPECT_NO_THROW(parameters.ValidateWhisperCrossQKPairCount(2));
  EXPECT_THROW(parameters.ValidateWhisperCrossQKPairCount(-1), OnnxRuntimeException);
  EXPECT_THROW(parameters.ValidateWhisperCrossQKPairCount(65536), OnnxRuntimeException);
}

TEST(BeamSearchTest, ExpandBufferSupportsRankGreaterThanFour) {
  AllocatorPtr allocator = CPUAllocator::DefaultInstance();
  OrtValue input;
  Tensor::InitOrtValue(DataTypeImpl::GetType<float>(), TensorShape({1, 2, 3, 4, 5}), allocator, input);

  OrtValue expanded;
  ASSERT_STATUS_OK(contrib::GenerationCpuDeviceHelper::ExpandBuffer<float>(
      nullptr, input, 2, allocator, expanded, true, 0));

  EXPECT_EQ(expanded.Get<Tensor>().Shape(), TensorShape({2, 2, 3, 4, 5}));
}

TEST(BeamSearchTest, ExpandBufferRejectsSequenceLengthExceedingMaximum) {
  AllocatorPtr allocator = CPUAllocator::DefaultInstance();
  OrtValue input;
  Tensor::InitOrtValue(DataTypeImpl::GetType<float>(), TensorShape({1, 1, 5, 1}), allocator, input);

  OrtValue expanded;
  const Status status = contrib::GenerationCpuDeviceHelper::ExpandBuffer<float>(
      nullptr, input, 2, allocator, expanded, false, 4);

  ASSERT_FALSE(status.IsOK());
  EXPECT_THAT(status.ErrorMessage(), testing::HasSubstr("Input sequence length (5) exceeds max sequence length (4)"));
}

namespace {

class TestSubgraph final : public contrib::transformers::Subgraph {
 public:
  TestSubgraph(const Node& node, const GraphViewer& subgraph)
      : Subgraph(node, "decoder", subgraph) {}

  using Subgraph::GetParameters;

  Status Validate(const std::vector<const NodeArg*>&,
                  const std::vector<const NodeArg*>&) override {
    return Status::OK();
  }
};

void LoadGptBeamSearchGraph(std::shared_ptr<Model>& model,
                            const Node*& beam_search_node,
                            const Graph*& decoder_graph) {
  ASSERT_STATUS_OK(Model::Load(ORT_TSTR("testdata/transformers/tiny_gpt2_beamsearch.onnx"),
                               model, nullptr, DefaultLoggingManager().DefaultLogger()));

  beam_search_node = nullptr;
  for (const Node& node : model->MainGraph().Nodes()) {
    if (node.OpType() == "BeamSearch") {
      beam_search_node = &node;
      break;
    }
  }

  ASSERT_NE(beam_search_node, nullptr);
  decoder_graph = beam_search_node->GetGraphAttribute("decoder");
  ASSERT_NE(decoder_graph, nullptr);
}

}  // namespace

TEST(BeamSearchScorerTest, EarlyStopCheckUsesOwnBatchScores) {
  // Regression test: with early_stopping=false, the "can this batch still
  // improve" check must look at the batch entry's own next_scores window
  // (batch * 2 * num_beams), not at a window starting at batch * num_beams,
  // which contains the previous batch entry's scores.
  contrib::transformers::IGenerationParameters parameters{};
  parameters.eos_token_id = 99;
  parameters.pad_token_id = 0;
  parameters.early_stopping = false;
  parameters.max_length = 10;
  parameters.num_beams = 2;
  parameters.num_return_sequences = 2;
  parameters.length_penalty = 1.0f;
  parameters.batch_size = 2;
  parameters.sequence_length = 1;

  AllocatorPtr allocator = CPUAllocator::DefaultInstance();
  contrib::transformers::BeamSearchScorer scorer(parameters, allocator);
  TestSequences sequences({1});

  // First step: batch 1 finishes two hypotheses with scores -2 and -2.5.
  // Batch 0 has much better scores (-1.5...) but finishes nothing.
  std::vector<float> scores = {-1.5f, -1.6f, -1.7f, -1.8f, -2.0f, -2.5f, -3.0f, -3.5f};
  std::vector<int32_t> tokens = {5, 6, 7, 8, 99, 99, 5, 6};
  std::vector<int32_t> indices = {0, 1, 0, 1, 0, 1, 0, 1};
  gsl::span<const float> scores_span = scores;
  gsl::span<const int32_t> tokens_span = tokens;
  gsl::span<const int32_t> indices_span = indices;
  scorer.Process(sequences, scores_span, tokens_span, indices_span);
  EXPECT_FALSE(scorer.beam_hyps_[1].done_);

  // Second step: batch 1's best next score is -12, far below its worst
  // finished hypothesis (-2.5), so it cannot improve and must be done.
  // Reading batch 0's scores instead would wrongly keep it alive.
  scores = {-1.5f, -1.6f, -1.7f, -1.8f, -12.0f, -12.5f, -13.0f, -13.5f};
  scorer.Process(sequences, scores_span, tokens_span, indices_span);
  EXPECT_TRUE(scorer.beam_hyps_[1].done_);
  EXPECT_FALSE(scorer.beam_hyps_[0].done_);
}

#ifdef USE_CUDA
TEST(BeamSearchScorerCudaTest, EarlyStopCheckUsesOwnBatchScores) {
  // CUDA counterpart of BeamSearchScorerTest.EarlyStopCheckUsesOwnBatchScores:
  // exercises LaunchBeamSearchScorer_Process directly so reverting only the
  // CUDA window fix fails this test.
  if (!HasCudaEnvironment(530)) {
    GTEST_SKIP() << "CUDA environment unavailable";
  }
  namespace cuda = contrib::cuda;
  constexpr int batch_size = 2;
  constexpr int num_beams = 2;
  constexpr int top_k = 2 * num_beams;
  constexpr int max_length = 10;

  auto device_alloc = [](size_t bytes) {
    void* ptr = nullptr;
    EXPECT_EQ(cudaMalloc(&ptr, bytes), cudaSuccess);
    return std::unique_ptr<void, decltype(&cudaFree)>(ptr, &cudaFree);
  };
  auto to_device = [&](const void* src, size_t bytes) {
    auto dst = device_alloc(bytes);
    EXPECT_EQ(cudaMemcpy(dst.get(), src, bytes, cudaMemcpyHostToDevice), cudaSuccess);
    return dst;
  };

  cuda::BeamScorerState* state_cpu_raw = nullptr;
  ASSERT_EQ(cudaMallocHost(&state_cpu_raw, sizeof(cuda::BeamScorerState)), cudaSuccess);
  std::unique_ptr<cuda::BeamScorerState, decltype(&cudaFreeHost)> state_cpu(state_cpu_raw, &cudaFreeHost);
  *state_cpu = cuda::BeamScorerState{batch_size, num_beams, max_length, num_beams, 0, 99, false, batch_size, 0};
  auto state_gpu = to_device(state_cpu.get(), sizeof(cuda::BeamScorerState));

  auto beams = device_alloc(batch_size * num_beams * sizeof(cuda::HypothesisScore));
  auto beam_hyps = device_alloc(batch_size * sizeof(cuda::BeamHypotheses));
  cuda::LaunchInitializeBeamHypotheses(
      gsl::make_span(static_cast<cuda::BeamHypotheses*>(beam_hyps.get()), batch_size), 1.0f,
      gsl::make_span(static_cast<cuda::HypothesisScore*>(beams.get()), batch_size * num_beams), num_beams, nullptr);

  std::vector<int32_t> sequences(batch_size * num_beams * max_length, 1);
  auto sequences_gpu = to_device(sequences.data(), sequences.size() * sizeof(int32_t));
  auto hypothesis_buffer = device_alloc(batch_size * num_beams * max_length * sizeof(int32_t));
  auto next_beam_scores = device_alloc(batch_size * num_beams * sizeof(float));
  auto next_beam_tokens = device_alloc(batch_size * num_beams * sizeof(int32_t));
  auto next_beam_indices = device_alloc(batch_size * num_beams * sizeof(int32_t));

  const std::vector<int32_t> tokens = {5, 6, 7, 8, 99, 99, 5, 6};
  const std::vector<int32_t> indices = {0, 1, 0, 1, 0, 1, 0, 1};
  auto tokens_gpu = to_device(tokens.data(), tokens.size() * sizeof(int32_t));
  auto indices_gpu = to_device(indices.data(), indices.size() * sizeof(int32_t));

  auto process = [&](const std::vector<float>& scores) {
    auto scores_gpu = to_device(scores.data(), scores.size() * sizeof(float));
    cuda::LaunchBeamSearchScorer_Process(
        *state_cpu, *static_cast<cuda::BeamScorerState*>(state_gpu.get()),
        gsl::make_span(static_cast<const int32_t*>(sequences_gpu.get()), sequences.size()), 1,
        gsl::make_span(static_cast<cuda::BeamHypotheses*>(beam_hyps.get()), batch_size),
        gsl::make_span(static_cast<float*>(next_beam_scores.get()), batch_size * num_beams),
        gsl::make_span(static_cast<int32_t*>(next_beam_tokens.get()), batch_size * num_beams),
        gsl::make_span(static_cast<int32_t*>(next_beam_indices.get()), batch_size * num_beams),
        gsl::make_span(static_cast<int32_t*>(hypothesis_buffer.get()), batch_size * num_beams * max_length),
        gsl::make_span(static_cast<const float*>(scores_gpu.get()), batch_size * top_k),
        gsl::make_span(static_cast<const int32_t*>(tokens_gpu.get()), batch_size * top_k),
        gsl::make_span(static_cast<const int32_t*>(indices_gpu.get()), batch_size * top_k), nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    std::vector<cuda::BeamHypotheses> host_hyps(batch_size);
    ASSERT_EQ(cudaMemcpy(host_hyps.data(), beam_hyps.get(), batch_size * sizeof(cuda::BeamHypotheses),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    return host_hyps;
  };

  // Batch 1 finishes two hypotheses (-2, -2.5); batch 0 scores much better.
  auto hyps = process({-1.5f, -1.6f, -1.7f, -1.8f, -2.0f, -2.5f, -3.0f, -3.5f});
  EXPECT_FALSE(hyps[1].done_);

  // Batch 1's own best next score is -12: it cannot improve and must be done.
  // Reading batch 0's scores instead would wrongly keep it alive.
  hyps = process({-1.5f, -1.6f, -1.7f, -1.8f, -12.0f, -12.5f, -13.0f, -13.5f});
  EXPECT_TRUE(hyps[1].done_);
  EXPECT_FALSE(hyps[0].done_);
}
#endif  // USE_CUDA

TEST(BeamSearchTest, GptSubgraphRejectsMissingLogitsShape) {
  std::shared_ptr<Model> model;
  const Node* beam_search_node = nullptr;
  const Graph* decoder_graph = nullptr;
  ASSERT_NO_FATAL_FAILURE(LoadGptBeamSearchGraph(model, beam_search_node, decoder_graph));

  GraphViewer decoder_viewer(*decoder_graph);
  contrib::transformers::GptSubgraph gpt_subgraph(*beam_search_node, "decoder", decoder_viewer);
  auto outputs = decoder_viewer.GetOutputs();

  auto* logits_type = const_cast<ONNX_NAMESPACE::TypeProto*>(outputs[0]->TypeAsProto());
  ASSERT_NE(logits_type, nullptr);
  logits_type->mutable_tensor_type()->clear_shape();

  const Status status = gpt_subgraph.Validate(decoder_viewer.GetInputs(), outputs);
  EXPECT_FALSE(status.IsOK());
  EXPECT_THAT(status.ErrorMessage(), testing::HasSubstr("logits output shape cannot be nullptr"));
}

TEST(BeamSearchTest, SubgraphParametersRejectMissingPastShape) {
  std::shared_ptr<Model> model;
  const Node* beam_search_node = nullptr;
  const Graph* decoder_graph = nullptr;
  ASSERT_NO_FATAL_FAILURE(LoadGptBeamSearchGraph(model, beam_search_node, decoder_graph));

  GraphViewer decoder_viewer(*decoder_graph);
  TestSubgraph subgraph(*beam_search_node, decoder_viewer);
  const Status status = subgraph.GetParameters(nullptr, decoder_viewer.GetOutputs()[0]->Shape(), true);
  EXPECT_FALSE(status.IsOK());
  EXPECT_THAT(status.ErrorMessage(), testing::HasSubstr("past state shape cannot be nullptr"));
}

void RunGptBeamSearchFp32() {
  std::vector<int64_t> input_ids_shape{3, 12};
  std::vector<int32_t> input_ids{
      0, 0, 0, 0, 0, 52, 195, 731, 321, 301, 734, 620,
      41, 554, 74, 622, 206, 222, 75, 223, 221, 198, 224, 572,
      0, 0, 0, 52, 328, 219, 328, 206, 288, 227, 896, 328};

  std::vector<int64_t> parameter_shape{1};
  std::vector<int32_t> max_length{20};
  std::vector<int32_t> min_length{1};
  std::vector<int32_t> num_beams{4};
  std::vector<int32_t> num_return_sequences{1};
  std::vector<float> length_penalty{1.0f};
  std::vector<float> repetition_penalty{1.0f};

  std::vector<int64_t> expected_output_shape{input_ids_shape[0], num_return_sequences[0], max_length[0]};
  std::vector<int32_t> expected_output{
      0, 0, 0, 0, 0, 52, 195, 731, 321, 301, 734, 620, 131, 131, 131, 181, 638, 638, 638, 638,
      41, 554, 74, 622, 206, 222, 75, 223, 221, 198, 224, 572, 292, 292, 292, 292, 292, 292, 292, 292,
      0, 0, 0, 52, 328, 219, 328, 206, 288, 227, 896, 328, 328, 669, 669, 669, 669, 669, 669, 669};

  Ort::MemoryInfo info("Cpu", OrtDeviceAllocator, 0, OrtMemTypeDefault);
  auto input_ids_tensor = Ort::Value::CreateTensor(
      info, input_ids.data(), input_ids.size(), input_ids_shape.data(), input_ids_shape.size());

  auto max_length_tensor = Ort::Value::CreateTensor(
      info, max_length.data(), max_length.size(), parameter_shape.data(), parameter_shape.size());

  auto min_length_tensor = Ort::Value::CreateTensor(
      info, min_length.data(), min_length.size(), parameter_shape.data(), parameter_shape.size());

  auto num_beams_tensor = Ort::Value::CreateTensor(
      info, num_beams.data(), num_beams.size(), parameter_shape.data(), parameter_shape.size());

  auto num_return_sequences_tensor = Ort::Value::CreateTensor(
      info, num_return_sequences.data(), num_return_sequences.size(), parameter_shape.data(), parameter_shape.size());

  auto length_penalty_tensor = Ort::Value::CreateTensor(
      info, length_penalty.data(), length_penalty.size(), parameter_shape.data(), parameter_shape.size());

  auto repetition_penalty_tensor = Ort::Value::CreateTensor(
      info, repetition_penalty.data(), repetition_penalty.size(), parameter_shape.data(), parameter_shape.size());

  std::vector<Ort::Value> ort_inputs;
  ort_inputs.push_back(std::move(input_ids_tensor));
  ort_inputs.push_back(std::move(max_length_tensor));
  ort_inputs.push_back(std::move(min_length_tensor));
  ort_inputs.push_back(std::move(num_beams_tensor));
  ort_inputs.push_back(std::move(num_return_sequences_tensor));
  ort_inputs.push_back(std::move(length_penalty_tensor));
  ort_inputs.push_back(std::move(repetition_penalty_tensor));
  const char* input_names[] = {"input_ids", "max_length", "min_length", "num_beams", "num_return_sequences",
                               "length_penalty", "repetition_penalty"};
  const char* const output_names[] = {"sequences"};

  Ort::SessionOptions session_options;
#ifdef USE_CUDA
  OrtCUDAProviderOptionsV2 cuda_options;
  cuda_options.use_tf32 = false;
  session_options.AppendExecutionProvider_CUDA_V2(cuda_options);
#endif

  // The ONNX model is generated like the following:
  // python convert_generation.py --model_type gpt2 -m hf-internal-testing/tiny-random-gpt2
  //        --output tiny_gpt2_beamsearch_fp16.onnx --use_gpu --max_length 20
  // (with separate_gpt2_decoder_for_init_run set to False as it is now set to True by default)
  Ort::Session session(*ort_env, ORT_TSTR("testdata/transformers/tiny_gpt2_beamsearch.onnx"), session_options);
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

TEST(BeamSearchTest, GptBeamSearchFp32) {
  RunGptBeamSearchFp32();
}

TEST(BeamSearchTest, GptBeamSearchFp32_DisableFastTopK) {
  ScopedEnvironmentVariables scoped_env_vars{
      EnvVarMap{{onnxruntime::contrib::transformers::kBeamSearchUseFastTopK, "0"}}};
  RunGptBeamSearchFp32();
}

TEST(BeamSearchTest, GptBeamSearchFp16) {
  std::vector<int64_t> input_ids_shape{3, 12};
  std::vector<int32_t> input_ids{
      0, 0, 0, 0, 0, 52, 195, 731, 321, 301, 734, 620,
      41, 554, 74, 622, 206, 222, 75, 223, 221, 198, 224, 572,
      0, 0, 0, 52, 328, 219, 328, 206, 288, 227, 896, 328};

  std::vector<int64_t> parameter_shape{1};
  std::vector<int32_t> max_length{20};
  std::vector<int32_t> min_length{1};
  std::vector<int32_t> num_beams{4};
  std::vector<int32_t> num_return_sequences{1};
  std::vector<float> length_penalty{1.0f};
  std::vector<float> repetition_penalty{1.0f};

  std::vector<int64_t> expected_output_shape{input_ids_shape[0], num_return_sequences[0], max_length[0]};

  std::vector<int32_t> expected_output{
      0, 0, 0, 0, 0, 52, 195, 731, 321, 301, 734, 620, 131, 131, 131, 181, 638, 638, 638, 638,
      41, 554, 74, 622, 206, 222, 75, 223, 221, 198, 224, 572, 292, 292, 292, 292, 292, 292, 292, 292,
      0, 0, 0, 52, 328, 219, 328, 206, 288, 227, 896, 328, 328, 669, 669, 669, 669, 669, 669, 669};

  Ort::MemoryInfo info("Cpu", OrtDeviceAllocator, 0, OrtMemTypeDefault);
  auto input_ids_tensor = Ort::Value::CreateTensor(
      info, input_ids.data(), input_ids.size(), input_ids_shape.data(), input_ids_shape.size());

  auto max_length_tensor = Ort::Value::CreateTensor(
      info, max_length.data(), max_length.size(), parameter_shape.data(), parameter_shape.size());

  auto min_length_tensor = Ort::Value::CreateTensor(
      info, min_length.data(), min_length.size(), parameter_shape.data(), parameter_shape.size());

  auto num_beams_tensor = Ort::Value::CreateTensor(
      info, num_beams.data(), num_beams.size(), parameter_shape.data(), parameter_shape.size());

  auto num_return_sequences_tensor = Ort::Value::CreateTensor(
      info, num_return_sequences.data(), num_return_sequences.size(), parameter_shape.data(), parameter_shape.size());

  auto length_penalty_tensor = Ort::Value::CreateTensor(
      info, length_penalty.data(), length_penalty.size(), parameter_shape.data(), parameter_shape.size());

  auto repetition_penalty_tensor = Ort::Value::CreateTensor(
      info, repetition_penalty.data(), repetition_penalty.size(), parameter_shape.data(), parameter_shape.size());

  std::vector<Ort::Value> ort_inputs;
  ort_inputs.push_back(std::move(input_ids_tensor));
  ort_inputs.push_back(std::move(max_length_tensor));
  ort_inputs.push_back(std::move(min_length_tensor));
  ort_inputs.push_back(std::move(num_beams_tensor));
  ort_inputs.push_back(std::move(num_return_sequences_tensor));
  ort_inputs.push_back(std::move(length_penalty_tensor));
  ort_inputs.push_back(std::move(repetition_penalty_tensor));
  const char* input_names[] = {"input_ids", "max_length", "min_length", "num_beams", "num_return_sequences",
                               "length_penalty", "repetition_penalty"};
  const char* const output_names[] = {"sequences"};

  constexpr int min_cuda_architecture = 530;
  bool enable_cuda = HasCudaEnvironment(min_cuda_architecture);
  if (enable_cuda) {
    Ort::SessionOptions session_options;
#ifdef USE_CUDA
    OrtCUDAProviderOptionsV2 cuda_options;
    cuda_options.use_tf32 = false;
    session_options.AppendExecutionProvider_CUDA_V2(cuda_options);
#endif

    // The ONNX model is generated like the following:
    // python convert_generation.py --model_type gpt2 -m hf-internal-testing/tiny-random-gpt2
    //        --output tiny_gpt2_beamsearch_fp16.onnx  -p fp16 --use_gpu --max_length 20
    // (with separate_gpt2_decoder_for_init_run set to False as it is now set to True by default)
    Ort::Session session(*ort_env, ORT_TSTR("testdata/transformers/tiny_gpt2_beamsearch_fp16.onnx"), session_options);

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

TEST(BeamSearchTest, GptBeamSearchFp16_ScoresOutputTypeAndShape) {
  std::vector<int64_t> input_ids_shape{3, 12};
  std::vector<int32_t> input_ids{
      0, 0, 0, 0, 0, 52, 195, 731, 321, 301, 734, 620,
      41, 554, 74, 622, 206, 222, 75, 223, 221, 198, 224, 572,
      0, 0, 0, 52, 328, 219, 328, 206, 288, 227, 896, 328};

  std::vector<int64_t> parameter_shape{1};
  std::vector<int32_t> max_length{20};
  std::vector<int32_t> min_length{1};
  std::vector<int32_t> num_beams{4};
  std::vector<int32_t> num_return_sequences{1};
  std::vector<float> length_penalty{1.0f};
  std::vector<float> repetition_penalty{1.0f};

  Ort::MemoryInfo info("Cpu", OrtDeviceAllocator, 0, OrtMemTypeDefault);
  auto input_ids_tensor = Ort::Value::CreateTensor(
      info, input_ids.data(), input_ids.size(), input_ids_shape.data(), input_ids_shape.size());

  auto max_length_tensor = Ort::Value::CreateTensor(
      info, max_length.data(), max_length.size(), parameter_shape.data(), parameter_shape.size());

  auto min_length_tensor = Ort::Value::CreateTensor(
      info, min_length.data(), min_length.size(), parameter_shape.data(), parameter_shape.size());

  auto num_beams_tensor = Ort::Value::CreateTensor(
      info, num_beams.data(), num_beams.size(), parameter_shape.data(), parameter_shape.size());

  auto num_return_sequences_tensor = Ort::Value::CreateTensor(
      info, num_return_sequences.data(), num_return_sequences.size(), parameter_shape.data(), parameter_shape.size());

  auto length_penalty_tensor = Ort::Value::CreateTensor(
      info, length_penalty.data(), length_penalty.size(), parameter_shape.data(), parameter_shape.size());

  auto repetition_penalty_tensor = Ort::Value::CreateTensor(
      info, repetition_penalty.data(), repetition_penalty.size(), parameter_shape.data(), parameter_shape.size());

  std::vector<Ort::Value> ort_inputs;
  ort_inputs.push_back(std::move(input_ids_tensor));
  ort_inputs.push_back(std::move(max_length_tensor));
  ort_inputs.push_back(std::move(min_length_tensor));
  ort_inputs.push_back(std::move(num_beams_tensor));
  ort_inputs.push_back(std::move(num_return_sequences_tensor));
  ort_inputs.push_back(std::move(length_penalty_tensor));
  ort_inputs.push_back(std::move(repetition_penalty_tensor));
  const char* input_names[] = {"input_ids", "max_length", "min_length", "num_beams", "num_return_sequences",
                               "length_penalty", "repetition_penalty"};

  constexpr int min_cuda_architecture = 530;
  bool enable_cuda = HasCudaEnvironment(min_cuda_architecture);
  if (enable_cuda) {
    Ort::SessionOptions session_options;
#ifdef USE_CUDA
    OrtCUDAProviderOptionsV2 cuda_options;
    cuda_options.use_tf32 = false;
    session_options.AppendExecutionProvider_CUDA_V2(cuda_options);
#endif

    Ort::Session session(*ort_env, ORT_TSTR("testdata/transformers/tiny_gpt2_beamsearch_fp16.onnx"), session_options);

    Ort::AllocatorWithDefaultOptions allocator;
    const size_t output_count = session.GetOutputCount();
    std::string scores_output_name;
    for (size_t i = 0; i < output_count; ++i) {
      auto output_name_alloc = session.GetOutputNameAllocated(i, allocator);
      if (output_name_alloc.get() != nullptr && std::string(output_name_alloc.get()) == "scores") {
        scores_output_name = output_name_alloc.get();
        break;
      }
    }

    if (scores_output_name.empty()) {
      GTEST_SKIP() << "Skipping because tiny_gpt2_beamsearch_fp16.onnx does not expose optional 'scores' output in this test environment.";
    }

    const char* output_names[] = {scores_output_name.c_str()};

    auto ort_outputs = session.Run(Ort::RunOptions{}, input_names, ort_inputs.data(), ort_inputs.size(),
                                   output_names, 1);

    ASSERT_EQ(ort_outputs.size(), 1U);
    const auto& scores = ort_outputs[0];
    ASSERT_TRUE(scores.IsTensor());

    auto scores_ts = scores.GetTensorTypeAndShapeInfo();
    ASSERT_EQ(ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16, scores_ts.GetElementType());

    const auto scores_shape = scores_ts.GetShape();
    ASSERT_EQ(scores_shape.size(), static_cast<size_t>(4));
    ASSERT_EQ(scores_shape[0], static_cast<int64_t>(max_length[0]) - input_ids_shape[1]);
    ASSERT_EQ(scores_shape[1], input_ids_shape[0]);
    ASSERT_EQ(scores_shape[2], num_beams[0]);
    ASSERT_GT(scores_shape[3], 0);
  }
}

TEST(BeamSearchTest, GptBeamSearchWithInitDecoderFp16) {
  std::vector<int64_t> input_ids_shape{3, 12};
  std::vector<int32_t> input_ids{
      0, 0, 0, 0, 0, 52, 195, 731, 321, 301, 734, 620,
      41, 554, 74, 622, 206, 222, 75, 223, 221, 198, 224, 572,
      0, 0, 0, 52, 328, 219, 328, 206, 288, 227, 896, 328};

  std::vector<int64_t> parameter_shape{1};
  std::vector<int32_t> max_length{20};
  std::vector<int32_t> min_length{1};
  std::vector<int32_t> num_beams{4};
  std::vector<int32_t> num_return_sequences{1};
  std::vector<float> length_penalty{1.0f};
  std::vector<float> repetition_penalty{1.0f};

  std::vector<int64_t> expected_output_shape{input_ids_shape[0], num_return_sequences[0], max_length[0]};

  std::vector<int32_t> expected_output{
      0, 0, 0, 0, 0, 52, 195, 731, 321, 301, 734, 620, 131, 131, 131, 181, 638, 638, 638, 638,
      41, 554, 74, 622, 206, 222, 75, 223, 221, 198, 224, 572, 292, 292, 292, 292, 292, 292, 292, 292,
      0, 0, 0, 52, 328, 219, 328, 206, 288, 227, 896, 328, 328, 669, 669, 669, 669, 669, 669, 669};

  Ort::MemoryInfo info("Cpu", OrtDeviceAllocator, 0, OrtMemTypeDefault);
  auto input_ids_tensor = Ort::Value::CreateTensor(
      info, input_ids.data(), input_ids.size(), input_ids_shape.data(), input_ids_shape.size());

  auto max_length_tensor = Ort::Value::CreateTensor(
      info, max_length.data(), max_length.size(), parameter_shape.data(), parameter_shape.size());

  auto min_length_tensor = Ort::Value::CreateTensor(
      info, min_length.data(), min_length.size(), parameter_shape.data(), parameter_shape.size());

  auto num_beams_tensor = Ort::Value::CreateTensor(
      info, num_beams.data(), num_beams.size(), parameter_shape.data(), parameter_shape.size());

  auto num_return_sequences_tensor = Ort::Value::CreateTensor(
      info, num_return_sequences.data(), num_return_sequences.size(), parameter_shape.data(), parameter_shape.size());

  auto length_penalty_tensor = Ort::Value::CreateTensor(
      info, length_penalty.data(), length_penalty.size(), parameter_shape.data(), parameter_shape.size());

  auto repetition_penalty_tensor = Ort::Value::CreateTensor(
      info, repetition_penalty.data(), repetition_penalty.size(), parameter_shape.data(), parameter_shape.size());

  std::vector<Ort::Value> ort_inputs;
  ort_inputs.push_back(std::move(input_ids_tensor));
  ort_inputs.push_back(std::move(max_length_tensor));
  ort_inputs.push_back(std::move(min_length_tensor));
  ort_inputs.push_back(std::move(num_beams_tensor));
  ort_inputs.push_back(std::move(num_return_sequences_tensor));
  ort_inputs.push_back(std::move(length_penalty_tensor));
  ort_inputs.push_back(std::move(repetition_penalty_tensor));
  const char* input_names[] = {"input_ids", "max_length", "min_length", "num_beams", "num_return_sequences",
                               "length_penalty", "repetition_penalty"};
  const char* const output_names[] = {"sequences"};

  constexpr int min_cuda_architecture = 530;
  bool enable_cuda = HasCudaEnvironment(min_cuda_architecture);
  if (enable_cuda) {
    Ort::SessionOptions session_options;
#ifdef USE_CUDA
    OrtCUDAProviderOptionsV2 cuda_options;
    cuda_options.use_tf32 = false;
    session_options.AppendExecutionProvider_CUDA_V2(cuda_options);
#endif

    // The ONNX model is generated like the following:
    // python convert_generation.py --model_type gpt2 -m hf-internal-testing/tiny-random-gpt2
    //        --output tiny_gpt2_beamsearch_with_init_decoder_fp16.onnx  -p fp16 --use_gpu --max_length 20
    // (with separate_gpt2_decoder_for_init_run set to True as is the default option)
    Ort::Session session(*ort_env, ORT_TSTR("testdata/transformers/tiny_gpt2_beamsearch_with_init_decoder_fp16.onnx"), session_options);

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
TEST(BeamSearchTest, GptBeamSearchFp16_VocabPadded) {
  std::vector<int64_t> input_ids_shape{3, 12};
  std::vector<int32_t> input_ids{
      0, 0, 0, 0, 0, 52, 195, 731, 321, 301, 734, 620,
      41, 554, 74, 622, 206, 222, 75, 223, 221, 198, 224, 572,
      0, 0, 0, 52, 328, 219, 328, 206, 288, 227, 896, 328};

  std::vector<int64_t> parameter_shape{1};
  std::vector<int32_t> max_length{20};
  std::vector<int32_t> min_length{1};
  std::vector<int32_t> num_beams{4};
  std::vector<int32_t> num_return_sequences{1};
  std::vector<float> length_penalty{1.0f};
  std::vector<float> repetition_penalty{1.0f};

  std::vector<int64_t> expected_output_shape{input_ids_shape[0], num_return_sequences[0], max_length[0]};

  std::vector<int32_t> expected_output{
      0, 0, 0, 0, 0, 52, 195, 731, 321, 301, 734, 620, 131, 131, 131, 181, 638, 638, 638, 638,
      41, 554, 74, 622, 206, 222, 75, 223, 221, 198, 224, 572, 292, 292, 292, 292, 292, 292, 292, 292,
      0, 0, 0, 52, 328, 219, 328, 206, 288, 227, 896, 328, 328, 669, 669, 669, 669, 669, 669, 669};

  Ort::MemoryInfo info("Cpu", OrtDeviceAllocator, 0, OrtMemTypeDefault);
  auto input_ids_tensor = Ort::Value::CreateTensor(
      info, input_ids.data(), input_ids.size(), input_ids_shape.data(), input_ids_shape.size());

  auto max_length_tensor = Ort::Value::CreateTensor(
      info, max_length.data(), max_length.size(), parameter_shape.data(), parameter_shape.size());

  auto min_length_tensor = Ort::Value::CreateTensor(
      info, min_length.data(), min_length.size(), parameter_shape.data(), parameter_shape.size());

  auto num_beams_tensor = Ort::Value::CreateTensor(
      info, num_beams.data(), num_beams.size(), parameter_shape.data(), parameter_shape.size());

  auto num_return_sequences_tensor = Ort::Value::CreateTensor(
      info, num_return_sequences.data(), num_return_sequences.size(), parameter_shape.data(), parameter_shape.size());

  auto length_penalty_tensor = Ort::Value::CreateTensor(
      info, length_penalty.data(), length_penalty.size(), parameter_shape.data(), parameter_shape.size());

  auto repetition_penalty_tensor = Ort::Value::CreateTensor(
      info, repetition_penalty.data(), repetition_penalty.size(), parameter_shape.data(), parameter_shape.size());

  std::vector<Ort::Value> ort_inputs;
  ort_inputs.push_back(std::move(input_ids_tensor));
  ort_inputs.push_back(std::move(max_length_tensor));
  ort_inputs.push_back(std::move(min_length_tensor));
  ort_inputs.push_back(std::move(num_beams_tensor));
  ort_inputs.push_back(std::move(num_return_sequences_tensor));
  ort_inputs.push_back(std::move(length_penalty_tensor));
  ort_inputs.push_back(std::move(repetition_penalty_tensor));
  const char* input_names[] = {"input_ids", "max_length", "min_length", "num_beams", "num_return_sequences",
                               "length_penalty", "repetition_penalty"};
  const char* const output_names[] = {"sequences"};

  constexpr int min_cuda_architecture = 530;
  bool enable_cuda = HasCudaEnvironment(min_cuda_architecture);
  if (enable_cuda) {
    Ort::SessionOptions session_options;
#ifdef USE_CUDA
    OrtCUDAProviderOptionsV2 cuda_options;
    cuda_options.use_tf32 = false;
    session_options.AppendExecutionProvider_CUDA_V2(cuda_options);
#endif

    // The following model was obtained by padding the vocabulary size in testdata/transformers/tiny_gpt2_beamsearch_fp16.onnx
    // from 1000 to 1600 (just for illustrative and testing purposes) to see if the beam search implementation can handle
    // such a scenario
    Ort::Session session(*ort_env, ORT_TSTR("testdata/transformers/tiny_gpt2_beamsearch_fp16_padded_vocab.onnx"), session_options);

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

TEST(BeamSearchTest, DummyT5) {
  // dummy_t5.onnx model generated using following command:
  // python onnxruntime/test/testdata/dummy_t5_generator.py --output-path dummy_t5.onnx
  ModelTester tester(CurrentTestName(), ORT_TSTR("testdata/dummy_t5.onnx"));
  tester.ConfigEp(DefaultCpuExecutionProvider());
  tester.AddInput("encoder_input_ids", {1, 5}, {14, 6, 13, 9, 7});
  tester.AddOutput("sequences", {1, 3, 10}, {2, 16, 6, 14, 1, 15, 6, 14, 1, 15, 2, 3, 4, 15, 6, 14, 1, 15, 6, 14, 2, 16, 6, 14, 1, 15, 6, 14, 1, 14});
#ifdef USE_CUDA
  tester.ConfigEp(DefaultCudaExecutionProvider());
#endif
  tester.RunWithConfig();
}

TEST(BeamSearchTest, DummyT5WithOuterScopeInitializers) {
  // dummy_t5_with_outer_scope_initializers.onnx model generated using following command:
  // python onnxruntime/test/testdata/dummy_t5_generator.py --output-path dummy_t5_with_outer_scope_initializers.onnx --move-initializers
  ModelTester tester(CurrentTestName(), ORT_TSTR("testdata/dummy_t5_with_outer_scope_initializers.onnx"));
  tester.ConfigEp(DefaultCpuExecutionProvider());
  tester.AddInput("encoder_input_ids", {1, 5}, {14, 6, 13, 9, 7});
  tester.AddOutput("sequences", {1, 3, 10}, {2, 16, 6, 14, 1, 15, 6, 14, 1, 15, 2, 3, 4, 15, 6, 14, 1, 15, 6, 14, 2, 16, 6, 14, 1, 15, 6, 14, 1, 14});
#ifdef USE_CUDA
  tester.ConfigEp(DefaultCudaExecutionProvider());
#endif
  tester.RunWithConfig();
}

TEST(BeamSearchTest, DummyT5WithSequenceInputIds) {
  // dummy_t5_with_sequence_input_ids.onnx model generated using following command:
  // python onnxruntime/test/testdata/dummy_t5_generator.py --output-path dummy_t5_with_sequence_input_ids.onnx --sequence-as-input
  ModelTester tester(CurrentTestName(), ORT_TSTR("testdata/dummy_t5_with_sequence_input_ids.onnx"));
  tester.ConfigEp(DefaultCpuExecutionProvider());
  tester.AddInput("encoder_input_ids", {1, 5}, {16, 17, 1, 0, 8});
  tester.AddOutput("sequences", {1, 3, 10}, {2, 19, 18, 3, 8, 8, 8, 8, 8, 8, 2, 19, 18, 3, 10, 19, 18, 3, 8, 8, 2, 19, 18, 15, 13, 13, 13, 13, 13, 13});
#ifdef USE_CUDA
  tester.ConfigEp(DefaultCudaExecutionProvider());
#endif
  tester.RunWithConfig();
}

TEST(BeamSearchTest, DummyWhisperWithSequenceInputIds) {
  // dummy_whisper_with_sequence_input_ids.onnx model generated using following command:
  // python onnxruntime/test/testdata/dummy_whisper_model_generator.py
  //     --output-path dummy_whisper_with_sequence_input_ids.onnx --sequence-as-input
  // The decoder subgraph leaves input_ids second dim symbolic, so the decoder feeds are built from the
  // running sequence (use_sequence_as_input_ids_ == true), exercising the multi-token initial feed path.
  ModelTester tester(CurrentTestName(), ORT_TSTR("testdata/dummy_whisper_with_sequence_input_ids.onnx"));
  tester.ConfigEp(DefaultCpuExecutionProvider());
  tester.AddInput("input_features", {1, 8, 5},
                  {-0.3f, -0.2f, -0.1f, 0.0f, 0.1f, 0.2f, 0.3f, -0.3f, -0.2f, -0.1f,
                   0.0f, 0.1f, 0.2f, 0.3f, -0.3f, -0.2f, -0.1f, 0.0f, 0.1f, 0.2f,
                   0.3f, -0.3f, -0.2f, -0.1f, 0.0f, 0.1f, 0.2f, 0.3f, -0.3f, -0.2f,
                   -0.1f, 0.0f, 0.1f, 0.2f, 0.3f, -0.3f, -0.2f, -0.1f, 0.0f, 0.1f});
  tester.AddInput("decoder_input_ids", {1, 2}, {2, 5});
  tester.AddOutput("sequences", {1, 1, 10}, {2, 5, 1, 1, 1, 1, 1, 1, 1, 1});
  tester.AddOutput<float>("scores", {1, 1}, {-0.05625312775373459f}, false /* sort_output */, 1e-4f /* rel_error */,
                          1e-4f /* abs_error */);
#ifdef USE_CUDA
  tester.ConfigEp(DefaultCudaExecutionProvider());
#endif
  tester.RunWithConfig();
}

TEST(BeamSearchTest, DummyT5PointerGenerator) {
  // dummy_t5_pointer_generator.onnx model generated using following command:
  // python onnxruntime/test/testdata/dummy_t5_generator.py --output-path dummy_t5_pointer_generator.onnx --decoder-needs-input-ids
  ModelTester tester(CurrentTestName(), ORT_TSTR("testdata/dummy_t5_pointer_generator.onnx"));
  tester.ConfigEp(DefaultCpuExecutionProvider());
  tester.AddInput("encoder_input_ids", {1, 5}, {14, 6, 13, 9, 7});
  tester.AddOutput("sequences", {1, 3, 10}, {2, 3, 6, 7, 3, 6, 7, 18, 3, 6, 2, 3, 6, 7, 18, 3, 6, 7, 18, 3, 2, 3, 6, 7, 3, 6, 7, 3, 6, 7});
#ifdef USE_CUDA
  tester.ConfigEp(DefaultCudaExecutionProvider());
#endif
  tester.RunWithConfig();
}

}  // namespace test
}  // namespace onnxruntime
