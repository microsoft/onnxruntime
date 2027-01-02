// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "gtest/gtest.h"

#include <memory>
#include <type_traits>
#include <vector>

#include "contrib_ops/cuda/transformers/generation_device_helper.h"
#include "contrib_ops/cuda/transformers/generation_cuda_impl.h"
#include "core/providers/cuda/shared_inc/cuda_call.h"
#include "test/util/include/asserts.h"

namespace onnxruntime {
namespace contrib {
namespace cuda {
namespace test {
namespace {

struct CudaDeviceMemoryDeleter {
  template <typename T>
  void operator()(T* ptr) const {
    cudaFree(ptr);
  }
};

template <typename T>
std::unique_ptr<T, CudaDeviceMemoryDeleter> AllocateDeviceMemory(size_t count) {
  T* ptr = nullptr;
  CUDA_CALL_THROW(cudaMalloc(&ptr, count * sizeof(T)));
  return std::unique_ptr<T, CudaDeviceMemoryDeleter>(ptr);
}

TEST(GenerationCudaImplTest, EmptyCrossQKPairsSkipLaunches) {
  CUDA_CALL_THROW(cudaGetLastError());

  IAllocatorUniquePtr<float*> qk_layer_pointers;
  EXPECT_STATUS_OK(::onnxruntime::contrib::GenerationCudaDeviceHelper::UpdateDecoderCrossQK(
      0, nullptr, nullptr, qk_layer_pointers, 0, 0, nullptr, nullptr, 0, nullptr));

  EXPECT_STATUS_OK(::onnxruntime::contrib::GenerationCudaDeviceHelper::FinalizeDecoderCrossQK(
      nullptr, 0, 0, 0, 0, 0, 0, nullptr, 0, nullptr, nullptr, 0, nullptr, {}));

  LaunchCopyCrossQKSingleDecodeStep(nullptr, nullptr, nullptr, 0, 1, 1, 1, 0, nullptr, 1, 1);
  CUDA_CALL_THROW(cudaGetLastError());

  LaunchFinalizeCrossQK(nullptr, 2, 1, 1, 1, 1, 0, nullptr, 1, nullptr, nullptr, 1, nullptr, {});
  CUDA_CALL_THROW(cudaGetLastError());
}

TEST(GenerationCudaImplTest, ExpandBufferRejectsSequenceLengthExceedingMaximum) {
  AllocatorPtr allocator = CPUAllocator::DefaultInstance();
  OrtValue input;
  Tensor::InitOrtValue(DataTypeImpl::GetType<float>(), TensorShape({1, 1, 5, 1}), allocator, input);

  OrtValue expanded;
  const Status status = GenerationCudaDeviceHelper::ExpandBuffer<float>(
      nullptr, input, 2, allocator, expanded, false, 4);

  ASSERT_FALSE(status.IsOK());
  EXPECT_NE(status.ErrorMessage().find("Input sequence length (5) exceeds max sequence length (4)"),
            std::string::npos);
}

TEST(GenerationCudaImplTest, CrossQKPairsAllowDuplicatesAndZeroInvalidIndices) {
  constexpr int frames = 3;
  constexpr int pair_count = 6;
  const std::vector<float> source{1.0f, 2.0f, 3.0f};
  const std::vector<int> pairs{0, 0, 0, 0, -1, 0, 1, 0, 0, -1, 0, 1};
  const std::vector<float> initial_target(pair_count * frames, -1.0f);
  std::vector<float> expected = source;
  expected.insert(expected.end(), source.begin(), source.end());
  expected.resize(initial_target.size(), 0.0f);

  auto device_source = AllocateDeviceMemory<float>(source.size());
  auto device_layer_pointers = AllocateDeviceMemory<float*>(1);
  auto device_pairs = AllocateDeviceMemory<int>(pairs.size());
  auto device_target = AllocateDeviceMemory<float>(initial_target.size());

  float* source_ptr = device_source.get();
  CUDA_CALL_THROW(cudaMemcpy(device_source.get(), source.data(), source.size() * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CALL_THROW(cudaMemcpy(device_layer_pointers.get(), &source_ptr, sizeof(source_ptr), cudaMemcpyHostToDevice));
  CUDA_CALL_THROW(cudaMemcpy(device_pairs.get(), pairs.data(), pairs.size() * sizeof(int), cudaMemcpyHostToDevice));
  CUDA_CALL_THROW(cudaMemcpy(device_target.get(), initial_target.data(), initial_target.size() * sizeof(float), cudaMemcpyHostToDevice));

  LaunchCopyCrossQKSingleDecodeStep(nullptr,
                                    device_target.get(),
                                    device_layer_pointers.get(),
                                    0,
                                    1,
                                    1,
                                    1,
                                    pair_count,
                                    device_pairs.get(),
                                    frames,
                                    1);
  CUDA_CALL_THROW(cudaGetLastError());
  CUDA_CALL_THROW(cudaDeviceSynchronize());

  std::vector<float> actual(expected.size());
  CUDA_CALL_THROW(cudaMemcpy(actual.data(), device_target.get(), actual.size() * sizeof(float), cudaMemcpyDeviceToHost));
  EXPECT_EQ(actual, expected);
}

// With early_stopping == false, the check whether a batch can still improve has to read that batch's own scores.
TEST(GenerationCudaImplTest, BeamSearchScorerEarlyStopCheckUsesOwnBatchScores) {
  constexpr int batch_size = 2;
  constexpr int num_beams = 2;
  constexpr int max_length = 10;
  constexpr int pad_token_id = 0;
  constexpr int eos_token_id = 99;

  const auto to_device = [](const auto& values) {
    using T = typename std::decay_t<decltype(values)>::value_type;
    auto device = AllocateDeviceMemory<T>(values.size());
    CUDA_CALL_THROW(cudaMemcpy(device.get(), values.data(), values.size() * sizeof(T), cudaMemcpyHostToDevice));
    return device;
  };

  // The kernels also access the CPU copy of the state, so it has to be in pinned memory.
  BeamScorerState* state_cpu_ptr = nullptr;
  CUDA_CALL_THROW(cudaMallocHost(&state_cpu_ptr, sizeof(BeamScorerState)));
  std::unique_ptr<BeamScorerState, decltype(&cudaFreeHost)> state_cpu(state_cpu_ptr, &cudaFreeHost);
  *state_cpu = BeamScorerState{batch_size, num_beams, max_length, /*num_return_sequences*/ num_beams, pad_token_id,
                               eos_token_id, /*early_stopping*/ false, /*not_done_count*/ batch_size, 0};
  auto state = to_device(std::vector<BeamScorerState>{*state_cpu});

  auto beams = AllocateDeviceMemory<HypothesisScore>(batch_size * num_beams);
  auto beam_hyps = AllocateDeviceMemory<BeamHypotheses>(batch_size);
  LaunchInitializeBeamHypotheses({beam_hyps.get(), batch_size}, /*length_penalty*/ 1.0f,
                                 {beams.get(), batch_size * num_beams}, num_beams, nullptr);

  const std::vector<int32_t> sequences(batch_size * num_beams * max_length, 1);
  // Batch 1 finishes a hypothesis with each of its two best candidates.
  const std::vector<int32_t> tokens{5, 6, 7, 8, eos_token_id, eos_token_id, 5, 6};
  const std::vector<int32_t> indices{0, 1, 0, 1, 0, 1, 0, 1};
  auto device_sequences = to_device(sequences);
  auto device_tokens = to_device(tokens);
  auto device_indices = to_device(indices);
  auto next_beam_scores = AllocateDeviceMemory<float>(batch_size * num_beams);
  auto next_beam_tokens = AllocateDeviceMemory<int32_t>(batch_size * num_beams);
  auto next_beam_indices = AllocateDeviceMemory<int32_t>(batch_size * num_beams);
  auto hypothesis_buffer = AllocateDeviceMemory<int32_t>(sequences.size());

  // Returns the done_ flag of each batch.
  const auto process = [&](const std::vector<float>& scores) {
    auto device_scores = to_device(scores);
    LaunchBeamSearchScorer_Process(*state_cpu, *state, {device_sequences.get(), sequences.size()},
                                   /*sequence_length*/ 1, {beam_hyps.get(), batch_size},
                                   {next_beam_scores.get(), batch_size * num_beams},
                                   {next_beam_tokens.get(), batch_size * num_beams},
                                   {next_beam_indices.get(), batch_size * num_beams},
                                   {hypothesis_buffer.get(), sequences.size()}, {device_scores.get(), scores.size()},
                                   {device_tokens.get(), tokens.size()}, {device_indices.get(), indices.size()},
                                   nullptr);
    CUDA_CALL_THROW(cudaDeviceSynchronize());
    std::vector<BeamHypotheses> host_hyps(batch_size);
    CUDA_CALL_THROW(cudaMemcpy(host_hyps.data(), beam_hyps.get(), batch_size * sizeof(BeamHypotheses),
                               cudaMemcpyDeviceToHost));
    return std::vector<bool>{host_hyps[0].done_, host_hyps[1].done_};
  };

  // Batch 1 can still beat its worst hypothesis (-2.5) with -2.
  EXPECT_EQ(process({-1.5f, -1.6f, -1.7f, -1.8f, -2.0f, -2.5f, -3.0f, -3.5f}), (std::vector<bool>{false, false}));
  // Its best score is now -12, so it is done. The scores of batch 0 (-1.7) would keep it alive.
  EXPECT_EQ(process({-1.5f, -1.6f, -1.7f, -1.8f, -12.0f, -12.5f, -13.0f, -13.5f}), (std::vector<bool>{false, true}));
}

}  // namespace
}  // namespace test
}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
