// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <algorithm>
#include <cmath>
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

// Keys of about the smallest FP16 values.
enum class QsaSmallKeys {
  kRounded,   // FP16 rounds every value, with the largest error that it can have
  kSubnormal  // FP16 has every value: subnormals in the best blocks, normal values and zeros in the next ones
};

// 128 values for every past block, all exact in BF16. For queries of 1, their sum is proportional to the score of the block.
// Of 6001 blocks, 100 are the best ones and 1201 tie 1% below the last of them, so 128 selected blocks end among the tied
// ones. The others score far less.
inline std::vector<float> MakeQsaSmallKeys(QsaSmallKeys kind, int past_blocks) {
  constexpr int kHeadSize = 128;
  const bool rounded = kind == QsaSmallKeys::kRounded;
  std::vector<float> keys;
  keys.reserve(static_cast<size_t>(past_blocks) * kHeadSize);
  for (int block = 0; block < past_blocks; ++block) {
    const int larger_values = 65 + block / 60 % 64;  // of the best blocks: more of them make a better block
    for (int d = 0; d < kHeadSize; ++d) {
      // Multiples of 2^-24. FP16 rounds 2.5 and 0.5 down to 2 and 0, but 1.5 up to 2.
      float multiple = rounded ? 0.5f : 256.0f;
      if (block % 60 == 7) {
        const bool larger = d < larger_values;
        multiple = rounded ? (larger ? 2.5f : 0.5f) : (larger ? 1020.0f : 1016.0f);
      } else if (block % 5 == 0) {
        multiple = rounded ? 1.5f : (d < 63 ? 2048.0f : 0.0f);
      }
      keys.push_back(std::ldexp(multiple, -24));
    }
  }
  return keys;
}

}  // namespace test
}  // namespace onnxruntime
