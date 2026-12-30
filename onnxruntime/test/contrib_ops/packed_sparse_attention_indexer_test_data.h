// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <algorithm>
#include <vector>

namespace onnxruntime {
namespace test {

// Where the high scores of a row are for the two-pass prompt selection of PackedSparseAttentionIndexer, which estimates
// the selection threshold from 512 evenly spread runs of 4 scores.
enum class QsaHighScores {
  kLongRuns,       // neighboring blocks have similar scores
  kNotSampled,     // the estimate is too low
  kFewSampledRuns  // the estimate is too high
};

// A score for every past block. Each value occurs once or twice. The rows see up to 17 more blocks.
inline std::vector<float> MakeQsaBlockScores(QsaHighScores high_scores, int past_blocks) {
  std::vector<bool> high(past_blocks, high_scores == QsaHighScores::kNotSampled);
  if (high_scores == QsaHighScores::kLongRuns) {
    for (int block = 0; block < past_blocks; ++block) high[block] = block % 625 >= 100 && block % 625 < 400;
  } else {
    const int runs = high_scores == QsaHighScores::kNotSampled ? 512 : 15;
    for (int run = 0; run < runs; ++run) {
      // The additional blocks move the runs.
      const int first = std::max(run * (past_blocks - 4) / 511 - 2, 0);
      const int last = std::min(run * (past_blocks + 17 - 4) / 511 + 4, past_blocks);
      for (int block = first; block < last; ++block) high[block] = high_scores == QsaHighScores::kFewSampledRuns;
    }
  }
  std::vector<float> scores(past_blocks);
  for (int block = 0; block < past_blocks; ++block) {
    scores[block] = static_cast<float>(block * 7919 % 16384) / 32768.0f + (high[block] ? 0.5f : 0.0f);
  }
  return scores;
}

}  // namespace test
}  // namespace onnxruntime
