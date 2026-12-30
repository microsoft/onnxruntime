// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <cuda_runtime_api.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "contrib_ops/cuda/sparse/packed_sparse_attention_indexer_impl.h"
#include "gtest/gtest.h"
#include "test/contrib_ops/packed_sparse_attention_indexer_test_data.h"

namespace onnxruntime {
namespace contrib {
namespace cuda {
namespace {

using test::MakeQsaBlockScores;
using test::MakeQsaSmallKeys;
using test::QsaHighScores;
using test::QsaSmallKeys;

constexpr int kTokens = 65;
constexpr int kPastBlocks = 20001;
constexpr int kStateCapacity = 20480;
constexpr int kHeadSize = 128;
constexpr int kNumHeads = 4;
constexpr int kCompressRatio = 4;
constexpr int kBlockTopK = 128;

void CheckCuda(cudaError_t status) { ORT_ENFORCE(status == cudaSuccess, cudaGetErrorString(status)); }

template <typename T>
std::unique_ptr<T, decltype(&cudaFree)> Upload(const std::vector<T>& values) {
  T* data = nullptr;
  CheckCuda(cudaMalloc(reinterpret_cast<void**>(&data), values.size() * sizeof(T)));
  std::unique_ptr<T, decltype(&cudaFree)> buffer(data, cudaFree);
  CheckCuda(cudaMemcpy(data, values.data(), values.size() * sizeof(T), cudaMemcpyHostToDevice));
  return buffer;
}

// A prompt chunk of one request with FP32 queries and keys, and the scorer that the operator uses for it.
PackedSparseAttentionIndexerParams MakeParams(int tokens, int state_capacity, int block_topk, float scale) {
  PackedSparseAttentionIndexerParams params;
  params.batch_size = 1;
  params.total_tokens = tokens;
  params.num_heads = kNumHeads;
  params.head_size = kHeadSize;
  params.query_row_stride = kNumHeads * kHeadSize;
  params.key_row_stride = kHeadSize;
  params.rotary_width = kHeadSize / 2;
  params.max_rotary_length = 1;
  params.compress_ratio = kCompressRatio;
  params.state_capacity = state_capacity;
  params.buffer_capacity = 2 * kCompressRatio - 1;
  params.capacity = block_topk * kCompressRatio + kCompressRatio - 1;
  params.output_capacity = params.capacity;
  params.scale = scale;
  params.block_topk = block_topk;
  params.prompt_scorer = GetQsaPromptScorer<float, float>(params);
  return params;
}

struct Selection {
  std::vector<int32_t> indices;
  std::vector<int32_t> counts;
  // The flags of the first rows in the scratch: 0 if the two-pass selection served the row, 1 if it left the row to the
  // exact kernels, -1 if it did not run.
  std::vector<int32_t> exact_rows;
  bool within_scratch;  // nothing was written behind the scratch
};

// Runs a prompt chunk in which all queries are 1 and all new keys are key_norm_weight.
Selection Select(const PackedSparseAttentionIndexerParams& params, const std::vector<float>& past_keys,
                 float key_norm_weight = 1.0f) {
  std::vector<float> keys(static_cast<size_t>(params.state_capacity) * kHeadSize, 0.0f);
  std::copy(past_keys.begin(), past_keys.end(), keys.begin());
  const int past_blocks = static_cast<int>(past_keys.size() / kHeadSize);
  const size_t tokens = static_cast<size_t>(params.total_tokens);
  Selection result;
  result.indices.resize(tokens * params.output_capacity);
  result.counts.resize(tokens);
  result.exact_rows.resize(kTokens);
  const auto ones = Upload(std::vector<float>(tokens * kNumHeads * kHeadSize, 1.0f));
  const auto zeros = Upload(std::vector<float>(kHeadSize, 0.0f));
  const auto key_weights = Upload(std::vector<float>(kHeadSize, key_norm_weight));
  const auto cumulative_lengths = Upload<int32_t>({0, params.total_tokens});
  const auto past_length = Upload<int32_t>({past_blocks * kCompressRatio});
  const auto key_state = Upload(keys);
  const auto buffer = Upload(std::vector<float>(static_cast<size_t>(params.buffer_capacity) * kHeadSize, 1.0f));
  const auto state_lengths = Upload<int32_t>({past_blocks, 0});
  const auto indices = Upload(result.indices);
  const auto counts = Upload(result.counts);
  const auto overflow_flag = Upload(std::vector<int32_t>(1));
  // The first scores of a row that does not fit in the scratch are within the next state_capacity elements.
  const size_t scratch_size = GetQsaPackedWorkspaceFloatCount(params);
  std::vector<int32_t> guard(static_cast<size_t>(params.state_capacity));
  const auto workspace = Upload(std::vector<float>(scratch_size + guard.size()));
  CheckCuda(cudaMemset(workspace.get(), 0xff, (scratch_size + guard.size()) * sizeof(float)));

  ORT_THROW_IF_ERROR((LaunchQsaPackedSparseAttentionIndexer<float, float>(
      nullptr, params, ones.get(), ones.get(), ones.get(), key_weights.get(), ones.get(), zeros.get(),
      cumulative_lengths.get(), past_length.get(), nullptr, key_state.get(), buffer.get(), state_lengths.get(), nullptr,
      false, indices.get(), counts.get(), key_state.get(), buffer.get(), state_lengths.get(), nullptr, workspace.get(),
      overflow_flag.get())));
  const auto download = [](std::vector<int32_t>& values, const void* source) {
    CheckCuda(cudaMemcpy(values.data(), source, values.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
  };
  download(result.indices, indices.get());
  download(result.counts, counts.get());
  download(result.exact_rows, workspace.get() + GetQsaExactRowsOffset(params));
  download(guard, workspace.get() + scratch_size);
  result.within_scratch = std::all_of(guard.begin(), guard.end(), [](int32_t value) { return value == -1; });
  return result;
}

std::vector<int32_t> GetExactRows(const std::vector<float>& past_keys, float scale, float key_norm_weight = 1.0f) {
  return Select(MakeParams(kTokens, kStateCapacity, kBlockTopK, scale), past_keys, key_norm_weight).exact_rows;
}

// The keys of every past block are its score.
std::vector<float> MakeConstantKeys(const std::vector<float>& block_scores) {
  std::vector<float> keys;
  keys.reserve(block_scores.size() * kHeadSize);
  for (float score : block_scores) keys.insert(keys.end(), kHeadSize, score);
  return keys;
}

bool HasTwoPassSelection() {
#ifdef HAS_SM80_OR_LATER
  int device = 0;
  int major = 0;
  CheckCuda(cudaGetDevice(&device));
  CheckCuda(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
  return major >= 8;
#else
  return false;
#endif
}

// The selection is the same either way, but the exact kernels are much slower.
TEST(PackedSparseAttentionIndexerKernelTest, TwoPassSelectionServesRows) {
  if (!HasTwoPassSelection()) GTEST_SKIP() << "This build or device has no two-pass selection.";
  const float scale = 1.0f / std::sqrt(static_cast<float>(kHeadSize));
  for (QsaHighScores high_scores :
       {QsaHighScores::kLongRuns, QsaHighScores::kNotSampled, QsaHighScores::kFewSampledRuns}) {
    SCOPED_TRACE("high_scores=" + std::to_string(static_cast<int>(high_scores)));
    EXPECT_EQ(GetExactRows(MakeConstantKeys(MakeQsaBlockScores(high_scores, kPastBlocks)), scale),
              std::vector<int32_t>(kTokens, 0));
  }
  // The bound depends on the largest key, so the new ones must be small as well.
  for (QsaSmallKeys small_keys : {QsaSmallKeys::kRounded, QsaSmallKeys::kSubnormal}) {
    SCOPED_TRACE("small_keys=" + std::to_string(static_cast<int>(small_keys)));
    EXPECT_EQ(GetExactRows(MakeQsaSmallKeys(small_keys, 6001), scale, std::ldexp(1.0f, -25)),
              std::vector<int32_t>(kTokens, 0));
  }
}

TEST(PackedSparseAttentionIndexerKernelTest, TwoPassSelectionLeavesRowsBeyondFloat16) {
  if (!HasTwoPassSelection()) GTEST_SKIP() << "This build or device has no two-pass selection.";
  std::vector<float> scores = MakeQsaBlockScores(QsaHighScores::kLongRuns, kPastBlocks);
  EXPECT_EQ(GetExactRows(MakeConstantKeys(scores), 1000.0f), std::vector<int32_t>(kTokens, 1));
  scores[5] = 1.0e5f;
  EXPECT_EQ(GetExactRows(MakeConstantKeys(scores), 1.0e-3f), std::vector<int32_t>(kTokens, 1));
}

// Without an image for the tensor cores, or for inputs that a scorer does not take, the chunk needs an FP32 scorer.
TEST(PackedSparseAttentionIndexerKernelTest, SelectsPromptScorer) {
  PackedSparseAttentionIndexerParams params = MakeParams(1200, 65536, kBlockTopK, 1.0f);
  const QsaPromptScorerSwitches defaults;
  QsaPromptScorerSwitches bf16;
  bf16.bf16 = true;
  QsaPromptScorerSwitches fp32;
  fp32.two_pass = false;
  fp32.warp_heads = false;
  const auto select = [&](bool bf16_inputs, bool tensor_core_images, const QsaPromptScorerSwitches& switches) {
    return SelectQsaPromptScorer(params, bf16_inputs, tensor_core_images, switches);
  };
  EXPECT_EQ(select(false, true, defaults), QsaPromptScorer::kTwoPass);
  EXPECT_EQ(select(true, true, defaults), QsaPromptScorer::kTwoPass);
  EXPECT_EQ(select(false, false, defaults), QsaPromptScorer::kFp32WarpHeads);
  EXPECT_EQ(select(true, true, bf16), QsaPromptScorer::kBf16);
  EXPECT_EQ(select(false, true, bf16), QsaPromptScorer::kTwoPass);
  EXPECT_EQ(select(true, false, bf16), QsaPromptScorer::kFp32WarpHeads);
  EXPECT_EQ(select(true, true, fp32), QsaPromptScorer::kFp32);

  params.block_topk = 32;  // too few for the two-pass selection
  EXPECT_EQ(select(true, true, defaults), QsaPromptScorer::kFp32WarpHeads);
  EXPECT_EQ(select(true, true, bf16), QsaPromptScorer::kBf16);
  params.batch_size = 2;
  EXPECT_EQ(select(true, true, bf16), QsaPromptScorer::kFp32WarpHeads);
}

// The size of the scratch, the groups of rows and the launch must agree on the scorer. The tensor-core scorers handle
// 1200 rows of this state in two groups, and the FP32 scorers all at once.
TEST(PackedSparseAttentionIndexerKernelTest, PromptScorersStayWithinTheirScratch) {
  // Every scorer computes these scores exactly, and many of them tie.
  std::vector<float> scores(300);
  for (int block = 0; block < 300; ++block) {
    scores[block] = static_cast<float>(block * 37 % 23 - 11) / 8.0f + 1.0f / 16.0f;
  }
  const std::vector<float> keys = MakeConstantKeys(scores);
  for (int block_topk : {32, kBlockTopK}) {
    PackedSparseAttentionIndexerParams params = MakeParams(1200, 65536, block_topk, 1.0f);
    params.prompt_scorer = QsaPromptScorer::kFp32;
    const Selection expected = Select(params, keys);
    EXPECT_TRUE(expected.within_scratch);
    std::vector<QsaPromptScorer> scorers{QsaPromptScorer::kFp32WarpHeads};
    if (HasTwoPassSelection()) {
      scorers.push_back(QsaPromptScorer::kBf16);
      if (block_topk > 32) scorers.push_back(QsaPromptScorer::kTwoPass);
    }
    for (QsaPromptScorer scorer : scorers) {
      SCOPED_TRACE("block_topk=" + std::to_string(block_topk) + " scorer=" + std::to_string(static_cast<int>(scorer)));
      params.prompt_scorer = scorer;
      const Selection actual = Select(params, keys);
      EXPECT_TRUE(actual.within_scratch);
      EXPECT_EQ(actual.counts, expected.counts);
      EXPECT_EQ(actual.indices, expected.indices);
    }
  }
}

}  // namespace
}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
