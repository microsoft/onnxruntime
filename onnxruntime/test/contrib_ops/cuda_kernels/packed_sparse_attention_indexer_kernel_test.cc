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
using test::QsaHighScores;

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

// Selects 128 blocks for every row of a prompt chunk in which all queries are 1 and the keys of a past block are its
// score. Returns the rows' flags in the workspace: 0 if the two-pass selection served the row, 1 if it left the row to the
// exact kernels, -1 if it did not run.
std::vector<int32_t> GetExactRows(const std::vector<float>& block_scores, float scale) {
  PackedSparseAttentionIndexerParams params;
  params.batch_size = 1;
  params.total_tokens = kTokens;
  params.num_heads = kNumHeads;
  params.head_size = kHeadSize;
  params.query_row_stride = kNumHeads * kHeadSize;
  params.key_row_stride = kHeadSize;
  params.rotary_width = kHeadSize / 2;
  params.max_rotary_length = 1;
  params.compress_ratio = kCompressRatio;
  params.state_capacity = kStateCapacity;
  params.buffer_capacity = 2 * kCompressRatio - 1;
  params.capacity = kBlockTopK * kCompressRatio + kCompressRatio - 1;
  params.output_capacity = params.capacity;
  params.scale = scale;
  params.block_topk = kBlockTopK;

  std::vector<float> keys(static_cast<size_t>(kStateCapacity) * kHeadSize, 0.0f);
  for (size_t block = 0; block < block_scores.size(); ++block) {
    std::fill_n(keys.begin() + block * kHeadSize, kHeadSize, block_scores[block]);
  }
  const int past_blocks = static_cast<int>(block_scores.size());
  const auto ones = Upload(std::vector<float>(static_cast<size_t>(kTokens) * kNumHeads * kHeadSize, 1.0f));
  const auto zeros = Upload(std::vector<float>(kHeadSize, 0.0f));
  const auto cumulative_lengths = Upload<int32_t>({0, kTokens});
  const auto past_length = Upload<int32_t>({past_blocks * kCompressRatio});
  const auto key_state = Upload(keys);
  const auto buffer = Upload(std::vector<float>(static_cast<size_t>(params.buffer_capacity) * kHeadSize, 1.0f));
  const auto state_lengths = Upload<int32_t>({past_blocks, 0});
  const auto indices = Upload(std::vector<int32_t>(static_cast<size_t>(kTokens) * params.output_capacity));
  const auto counts = Upload(std::vector<int32_t>(kTokens));
  const auto overflow_flag = Upload(std::vector<int32_t>(1));
  const size_t workspace_size = GetQsaPackedWorkspaceFloatCount(params);
  const auto workspace = Upload(std::vector<float>(workspace_size));
  CheckCuda(cudaMemset(workspace.get(), 0xff, workspace_size * sizeof(float)));

  ORT_THROW_IF_ERROR((LaunchQsaPackedSparseAttentionIndexer<float, float>(
      nullptr, params, ones.get(), ones.get(), ones.get(), ones.get(), ones.get(), zeros.get(), cumulative_lengths.get(),
      past_length.get(), nullptr, key_state.get(), buffer.get(), state_lengths.get(), nullptr, false, indices.get(),
      counts.get(), key_state.get(), buffer.get(), state_lengths.get(), nullptr, workspace.get(), overflow_flag.get())));
  std::vector<int32_t> exact_rows(kTokens);
  CheckCuda(cudaMemcpy(exact_rows.data(), workspace.get() + GetQsaExactRowsOffset(params), kTokens * sizeof(int32_t),
                       cudaMemcpyDeviceToHost));
  return exact_rows;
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
    EXPECT_EQ(GetExactRows(MakeQsaBlockScores(high_scores, kPastBlocks), scale), std::vector<int32_t>(kTokens, 0));
  }
}

TEST(PackedSparseAttentionIndexerKernelTest, TwoPassSelectionLeavesRowsBeyondFloat16) {
  if (!HasTwoPassSelection()) GTEST_SKIP() << "This build or device has no two-pass selection.";
  std::vector<float> scores = MakeQsaBlockScores(QsaHighScores::kLongRuns, kPastBlocks);
  EXPECT_EQ(GetExactRows(scores, 1000.0f), std::vector<int32_t>(kTokens, 1));
  scores[5] = 1.0e5f;
  EXPECT_EQ(GetExactRows(scores, 1.0e-3f), std::vector<int32_t>(kTokens, 1));
}

}  // namespace
}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
