// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <vector>

#include "gtest/gtest.h"
#include <gsl/gsl>
#include "contrib_ops/cpu/transformers/logits_processor.h"

namespace onnxruntime {
namespace contrib {
namespace transformers {
namespace test {

TEST(PresencePenaltyLogitsProcessorTest, PenalizesOnlyMaskedTokens) {
  constexpr int batch_size = 2;
  constexpr int vocab_size = 4;
  const std::vector<int32_t> presence_mask{0, 1, 0, 1,
                                           1, 0, 1, 0};
  std::vector<float> scores{1.0f, 2.0f, 3.0f, 4.0f,
                            5.0f, 6.0f, 7.0f, 8.0f};
  gsl::span<float> scores_span(scores);

  GreedySearchParameters parameters{};
  parameters.model_type = IGenerationParameters::kModelTypeGpt;
  parameters.repetition_penalty = 1.0f;  // no penalty, so that processor is skipped
  parameters.temperature = 0.0f;         // <= 0 skips the temperature processor
  parameters.batch_size = batch_size;
  parameters.vocab_size = vocab_size;
  parameters.presence_mask = presence_mask;
  parameters.presence_penalty = 0.5f;

  LogitsProcessorList processor_list;
  processor_list.Init(parameters);
  processor_list.Process(/*sequences=*/nullptr, scores_span, /*step=*/1);

  const std::vector<float> expected{1.0f, 1.5f, 3.0f, 3.5f,
                                    4.5f, 6.0f, 6.5f, 8.0f};
  EXPECT_EQ(scores, expected);
}

}  // namespace test
}  // namespace transformers
}  // namespace contrib
}  // namespace onnxruntime
