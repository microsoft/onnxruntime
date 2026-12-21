// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#if defined(USE_CUDA) && !defined(USE_CUDA_MINIMAL)

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <memory>
#include <random>
#include <type_traits>
#include <unordered_map>
#include <vector>

#include <cuda_runtime.h>

#include "contrib_ops/cpu/moe/qmoe_shared_layout.h"
#include "contrib_ops/cpu/quantization/gguf_quant_tables.h"
#include "contrib_ops/cuda/moe/moe_packed_routing.h"
#include "core/graph/model.h"
#include "core/graph/node_attr_utils.h"
#include "core/session/inference_session.h"
#include "gtest/gtest.h"
#include "test/common/cuda_op_test_utils.h"
#include "test/providers/provider_test_utils.h"
#include "test/unittest_util/framework_test_utils.h"
#include "test/util/include/scoped_env_vars.h"
#include "test/util/include/test_environment.h"

namespace onnxruntime::test {
namespace {

template <typename T>
struct FullRoutingInputs {
  std::vector<T> scores;
  std::vector<T> weights;
};

template <typename T>
FullRoutingInputs<T> MakeFullRoutingInputs(int rows, int experts, int k,
                                           const std::vector<int32_t>& indices,
                                           const std::vector<float>& weights) {
  FullRoutingInputs<T> result{
      std::vector<T>(rows * experts, T(-1.f)),
      std::vector<T>(rows * experts, T(std::numeric_limits<float>::quiet_NaN()))};
  for (int row = 0; row < rows; ++row) {
    for (int rank = 0; rank < k; ++rank) {
      const size_t index = static_cast<size_t>(row * experts + indices[row * k + rank]);
      result.scores.at(index) = T(static_cast<float>(k - rank));
      result.weights.at(index) = T(weights[row * k + rank]);
    }
  }
  return result;
}

void RunMoeCuda(OpTester& test, float abs_tol = 0.f, float rel_tol = 0.f) {
  std::vector<std::unique_ptr<IExecutionProvider>> providers;
  providers.push_back(DefaultCudaExecutionProvider());
  test.SetOutputTolerance(abs_tol, rel_tol);
  test.Run(SessionOptions{}, OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &providers);
  ASSERT_FALSE(test.GetFetches().empty()) << "The CUDA test must actually execute";
}

TEST(MoEPackedRoutingTest, PeerColdTailUsesChunkCountsWithExpertIdTieBreak) {
  std::array<int, 16> route_counts{};
  route_counts[2] = 2;
  route_counts[3] = 2;
  route_counts[4] = 4;
  route_counts[5] = 4;
  route_counts[7] = 1;
  route_counts[9] = 100;
  std::vector<int> cold_experts{9, 7, 5, 4, 3, 2};

  onnxruntime::contrib::cuda::SortMoEPackedPeerColdTail(cold_experts, 0, route_counts.data());

  EXPECT_EQ(cold_experts, (std::vector<int>{9, 4, 5, 2, 3, 7}));
}

template <typename T = BFloat16, typename TR = T>
void TestFullScoreReluSquared(int rows, int topk, int malformed = 0,
                              int hidden_size = 1024,
                              const char* activation_type = "relu2", bool normalize = false,
                              int selection_case = 0, int experts = 32, int inter_size = 256,
                              int grid_offset = -1) {
  const int gate_row_bytes = (hidden_size / 256) * 66;
  std::vector<uint8_t> gate(experts * inter_size * gate_row_bytes);
  const int down_row_bytes = (inter_size / 256) * 66;
  std::vector<uint8_t> down(experts * hidden_size * down_row_bytes);
  std::vector<T> input(rows * hidden_size), expected(rows * hidden_size);
  std::vector<int32_t> indices(rows * topk);
  std::vector<float> weights(rows * topk);
  std::vector<float> sum8(experts);
  for (int expert = 0; expert < experts; ++expert) {
    const MLFloat16 d(expert & 1 ? .023f : .019f);
    const int code = grid_offset < 0 ? 1 : expert * 8 + grid_offset;
    const uint64_t grid = contrib::gguf_quant::iq2xxs_grid[code];
    for (int j = 0; j < 8; ++j) {
      sum8[expert] += T(d.ToFloat() * .125f * static_cast<float>((grid >> (8 * j)) & 255u)).ToFloat();
    }
    for (int stage = 0; stage < 2; ++stage) {
      const int n = stage == 0 ? inter_size : hidden_size;
      const int blocks = stage == 0 ? hidden_size / 256 : inter_size / 256;
      auto& bank = stage == 0 ? gate : down;
      for (int col = 0; col < n; ++col) {
        for (int block = 0; block < blocks; ++block) {
          auto* bytes = bank.data() + ((expert * n + col) * blocks + block) * 66;
          bytes[0] = static_cast<uint8_t>(d.val);
          bytes[1] = static_cast<uint8_t>(d.val >> 8);
          for (int record = 0; record < 8; ++record) {
            for (int group = 0; group < 4; ++group) bytes[2 + record * 8 + group] = static_cast<uint8_t>(code);
            if (stage == 0 && grid_offset < 0 && expert % 5 == 4) {
              for (int byte = 0; byte < 4; ++byte) {
                bytes[2 + record * 8 + 4 + byte] = static_cast<uint8_t>(0x0fffffffu >> (8 * byte));
              }
            }
          }
        }
      }
    }
  }
  const auto raw_mixing = [malformed, selection_case](int rank) {
    if (selection_case == 8) return 1.f;
    if (selection_case == 6 || selection_case == 7) return .5f;
    if (malformed == 5) return 0.f;
    if (malformed == 6) return T::FromBits(std::is_same_v<T, BFloat16> ? 0x7f7f : 0x7bff).ToFloat();
    if (malformed == 7) return rank == 0 ? .5f : -.5f;
    if (malformed == 8) return T(std::is_same_v<T, BFloat16> ? 1e-25f : 1e-4f).ToFloat();
    return static_cast<float>(TR(rank == 0 ? .3116f : .5098f));
  };
  float routing_sum = 0.f;
  for (int rank = 0; rank < topk; ++rank) routing_sum += raw_mixing(rank);
  for (int row = 0; row < rows; ++row) {
    const float factor = static_cast<float>(1 + (row & 1));
    for (int col = 0; col < hidden_size; ++col) input[row * hidden_size + col] = T(factor / 32.f);
    float mixed = 0.f;
    for (int rank = 0; rank < topk; ++rank) {
      const int expert = selection_case == 2                                                 ? std::array<int, 4>{1, 2, 0, 3}[rank]
                         : selection_case == 3 || selection_case == 7 || selection_case == 8 ? 31
                         : selection_case == 6                                               ? 16
                         : selection_case                                                    ? rank
                         : row & 1                                                           ? (experts - 1 - rank)
                                                                                             : rank;
      indices[row * topk + rank] = expert;
      const float raw_weight = raw_mixing(rank);
      weights[row * topk + rank] = raw_weight;
      const float inverse_sum = routing_sum == 0.f ? 0.f : 1.f / routing_sum;
      const float weight = normalize ? raw_weight * inverse_sum : raw_weight;
      const float fc1 = grid_offset < 0 && expert % 5 == 4
                            ? 0.f
                            : T(static_cast<float>(hidden_size / 256) * factor * sum8[expert]).ToFloat();
      const float activation = T(fc1 * fc1).ToFloat();
      const float fc2 = T(static_cast<float>(inter_size / 8) * activation * sum8[expert]).ToFloat();
      mixed = std::fma(weight, fc2, mixed);
    }
    for (int col = 0; col < hidden_size; ++col) expected[row * hidden_size + col] = T(mixed);
  }
  if (malformed >= 1 && malformed <= 4) {
    weights[0] = malformed == 1   ? std::numeric_limits<float>::infinity()
                 : malformed == 3 ? -std::numeric_limits<float>::infinity()
                                  : std::numeric_limits<float>::quiet_NaN();
    if (malformed == 4) {
      for (int row = 0; row < rows; ++row) weights[row * topk] = std::numeric_limits<float>::quiet_NaN();
    }
    for (int row = 0; row < (malformed == 4 ? rows : 1); ++row) {
      for (int col = 0; col < hidden_size; ++col) {
        expected[row * hidden_size + col] = T(std::numeric_limits<float>::quiet_NaN());
      }
    }
  }
  auto routing = MakeFullRoutingInputs<TR>(rows, experts, topk, indices, weights);
  if (selection_case) {
    std::fill(routing.scores.begin(), routing.scores.end(),
              TR(selection_case == 2 || selection_case == 5 ? std::numeric_limits<float>::quiet_NaN() : 0.f));
    for (int row = 0; row < rows; ++row) {
      if (selection_case == 2) {
        routing.scores[row * experts] = TR(-std::numeric_limits<float>::infinity());
        routing.scores[row * experts + 1] = TR(std::numeric_limits<float>::infinity());
        routing.scores[row * experts + 2] = TR(.5f);
      } else if (selection_case == 3 || selection_case == 6 || selection_case == 7 || selection_case == 8) {
        routing.scores[row * experts + 16] = TR(1.f);
        routing.scores[row * experts + 31] = selection_case == 3
                                                 ? TR(T::FromBits(T(1.f).val + 1).ToFloat())
                                                 : TR(std::nextafter(1.f, 2.f));
        if (selection_case == 6 || selection_case == 7) {
          std::fill_n(routing.weights.begin() + row * experts, experts, TR(.5f));
        }
      } else if (selection_case == 4) {
        routing.scores[row * experts] = TR(-0.f);
      }
    }
  }
  OpTester test("MoEPacked", 1, kMSDomain);
  test.AddAttribute("k", static_cast<int64_t>(topk));
  test.AddAttribute("normalize_routing_weights", static_cast<int64_t>(normalize));
  test.AddAttribute("activation_type", std::string(activation_type));
  test.AddAttribute("gate_type", int64_t{16});
  test.AddAttribute("down_type", int64_t{16});
  test.AddInput<T>("input", {1, rows, hidden_size}, input);
  test.AddInput<TR>("router_probs", {rows, experts}, routing.scores);
  test.AddInput<uint8_t>("gate", {experts, inter_size, gate_row_bytes}, gate, true);
  test.AddOptionalInputEdge<uint8_t>();
  test.AddInput<uint8_t>("down", {experts, hidden_size, down_row_bytes}, down, true);
  if (selection_case != 8) test.AddInput<TR>("router_weights", {rows, experts}, routing.weights);
  test.AddOutput<T>("output", {1, rows, hidden_size}, expected);
  if (malformed || selection_case == 6) {
    // TensorCheck<BFloat16> checks expected NaNs, not actual NaNs.
    test.SetCustomOutputVerifier([&](const std::vector<OrtValue>& fetches, const std::string&) {
      ASSERT_EQ(fetches.size(), 1u);
      const auto actual = fetches[0].Get<Tensor>().DataAsSpan<T>();
      ASSERT_EQ(actual.size(), expected.size());
      for (size_t i = 0; i < expected.size(); ++i) {
        SCOPED_TRACE(testing::Message() << "token " << i / hidden_size << " col " << i % hidden_size);
        const float actual_value = actual[i].ToFloat();
        const float expected_value = expected[i].ToFloat();
        if (std::isnan(expected_value)) {
          EXPECT_TRUE(std::isnan(actual_value));
        } else {
          EXPECT_TRUE(std::isfinite(actual_value));
          EXPECT_EQ(actual_value, expected_value);
        }
        if (selection_case == 6 && i == 0) {
          const float fc1 = T(static_cast<float>(hidden_size / 256) * sum8[31]).ToFloat();
          const float activation = T(fc1 * fc1).ToFloat();
          const float fc2 = T(static_cast<float>(inter_size / 8) * activation * sum8[31]).ToFloat();
          const float old_value = T(.5f * fc2).ToFloat();
          const float new_value = actual[0].ToFloat();
          std::cout << "FP32_BASELINE_COUNTEREXAMPLE dtype=" << (std::is_same_v<T, BFloat16> ? "bf16" : "fp16")
                    << " raw_scores=[1,nextafter(1,2)] old_expert=31 typed_expert=16"
                    << " baseline_output=" << old_value << " typed_output=" << new_value
                    << " relative_error=" << std::abs(new_value - old_value) / std::abs(old_value) << "\n";
          EXPECT_NE(old_value, new_value);
        }
      }
    });
  }
  RunMoeCuda(test);
}

TEST(MoEPackedRoutingTest, RoundedScoresDemonstrateFp32BaselineCompatibilityBoundary) {
  if (!HasCudaEnvironment(800)) GTEST_SKIP() << "Requires CUDA SM80+";
  TestFullScoreReluSquared(1, 1, 0, 256, "relu2", false, 6);
  TestFullScoreReluSquared<MLFloat16>(1, 1, 0, 256, "relu2", false, 6);
}

TEST(MoEPackedRoutingTest, IndependentFp32RoutingPreservesNearTieSelection) {
  if (!HasCudaEnvironment(800)) GTEST_SKIP() << "Requires CUDA SM80+";
  for (int rows : {1, 9}) {
    TestFullScoreReluSquared<BFloat16, float>(rows, 1, 0, 256, "relu2", false, 7);
    TestFullScoreReluSquared<MLFloat16, float>(rows, 1, 0, 256, "relu2", false, 7);
  }
}

TEST(MoEPackedRoutingTest, IndependentFp32MixingPreservesGatherAndNormalization) {
  if (!HasCudaEnvironment(800)) GTEST_SKIP() << "Requires CUDA SM80+";
  for (bool normalize : {false, true}) {
    TestFullScoreReluSquared<BFloat16, float>(9, 2, 0, 256, "relu2", normalize);
    TestFullScoreReluSquared<MLFloat16, float>(9, 2, 0, 256, "relu2", normalize);
  }
}

TEST(MoEPackedRoutingTest, IndependentFp32LegacyLogitsPreserveNearTieSelection) {
  if (!HasCudaEnvironment(800)) GTEST_SKIP() << "Requires CUDA SM80+";
  for (int experts : {32, 512}) {
    TestFullScoreReluSquared<BFloat16, float>(9, 1, 0, 256, "relu2", true, 8, experts);
    TestFullScoreReluSquared<MLFloat16, float>(9, 1, 0, 256, "relu2", true, 8, experts);
  }
}

TEST(MoEPackedRoutingTest, ReluSquaredSelectsInternallyFromTypedRouting) {
  if (!HasCudaEnvironment(800)) GTEST_SKIP() << "Requires CUDA SM80+";
  for (int rows : {1, 8, 9, 17}) {
    for (int topk : {2, 32}) {
      SCOPED_TRACE(testing::Message() << "rows=" << rows << " k=" << topk);
      TestFullScoreReluSquared(rows, topk);
    }
  }
}

TEST(MoEPackedRoutingTest, NonfiniteSelectedMixingPoisonsOnlyItsToken) {
  if (!HasCudaEnvironment(800)) GTEST_SKIP() << "Requires CUDA SM80+";
  for (int malformed : {1, 2, 3, 4}) {
    SCOPED_TRACE(testing::Message() << "malformed=" << malformed);
    TestFullScoreReluSquared(2, 2, malformed);
  }
}

TEST(MoEPackedRoutingTest, FullScoresMatchQMoENormalization) {
  if (!HasCudaEnvironment(800)) GTEST_SKIP() << "Requires CUDA SM80+";
  for (bool normalize : {false, true}) {
    TestFullScoreReluSquared(3, 9, 0, 256, "relu2", normalize);
    TestFullScoreReluSquared<MLFloat16>(3, 9, 0, 256, "relu2", normalize);
  }
  for (int weight_case : {5, 6, 7, 8}) {
    TestFullScoreReluSquared(2, 2, weight_case, 256, "relu2", true);
  }
}

TEST(MoEPackedRoutingTest, FullScoresPreserveExactOrderingAndExceptionalValues) {
  if (!HasCudaEnvironment(800)) GTEST_SKIP() << "Requires CUDA SM80+";
  for (int selection_case : {1, 2, 3, 4, 5}) {
    const int k = selection_case == 2 ? 4 : selection_case == 3 ? 1
                                                                : 2;
    TestFullScoreReluSquared(2, k, 0, 256, "relu2", false, selection_case);
  }
}

TEST(MoEPackedRoutingTest, FullScoresHandleEmptyRowsMaximumExpertsAndChunkBoundaries) {
  if (!HasCudaEnvironment(800)) GTEST_SKIP() << "Requires CUDA SM80+";
  TestFullScoreReluSquared(0, 32, 0, 256);
  TestFullScoreReluSquared(2, 32, 0, 256, "relu2", true, 0, 512);
  for (int rows : {2047, 2048, 2049}) {
    TestFullScoreReluSquared(rows, 2, 0, 256, "relu2", true);
  }
}

TEST(MoEPackedRoutingTest, Iq2ProductionWidthsPreserveOperandRoundingAndReduction) {
  if (!HasCudaEnvironment(800)) GTEST_SKIP() << "Requires CUDA SM80+";
  for (int inter_size : {512, 1536, 2048, 2304, 2560}) {
    for (int rows : {1, 8, 9}) {
      SCOPED_TRACE(testing::Message() << "inter_size=" << inter_size << " rows=" << rows);
      TestFullScoreReluSquared(rows, 9, 0, 1024, "relu2", false, 0, 32, inter_size);
    }
  }
}

TEST(MoEPackedRoutingTest, Iq2EightRowFc1TilesPreserveWidthAndRoutingBoundaries) {
  if (!HasCudaEnvironment(800)) GTEST_SKIP() << "Requires CUDA SM80+";
  for (int hidden_size : {1024, 4096}) {
    for (int rows : {7, 8, 9}) {
      for (int topk : {9, 17}) {
        SCOPED_TRACE(testing::Message() << "hidden_size=" << hidden_size << " rows=" << rows << " k=" << topk);
        TestFullScoreReluSquared(rows, topk, 0, hidden_size, "relu2", false, 0, 32, 1536);
      }
    }
  }
}

TEST(MoEPackedRoutingTest, ReluSquaredFullScoresPreserveFp16Experts) {
  if (!HasCudaEnvironment(800)) GTEST_SKIP() << "Requires CUDA SM80+";
  for (int rows : {1, 9}) {
    for (int topk : {2, 32}) TestFullScoreReluSquared<MLFloat16>(rows, topk);
  }
}

TEST(MoEPackedRoutingTest, ReluSquaredAliasRemainsSupported) {
  if (!HasCudaEnvironment(800)) GTEST_SKIP() << "Requires CUDA SM80+";
  TestFullScoreReluSquared(1, 2, 0, 1024, "relu_squared");
}

TEST(MoEPackedRoutingTest, Iq2CodebookSweepPreservesFp32ScaleReconstruction) {
  if (!HasCudaEnvironment(800)) GTEST_SKIP() << "Requires CUDA SM80+";
  for (int grid_offset = 0; grid_offset < 8; ++grid_offset) {
    SCOPED_TRACE(testing::Message() << "grid_offset=" << grid_offset);
    TestFullScoreReluSquared(2, 32, 0, 1024, "relu2", false, 0, 32, 256, grid_offset);
  }
}

void TestSwigluRouting(int rows, int topk = 1, bool full_scores = false, bool defaults = false) {
  constexpr int size = 32;
  const int experts = std::max(2, topk);
  const BFloat16 hidden(.125f * (.25f / (1.f + std::exp(-.25f))));
  const BFloat16 expert_output(16.f * hidden.ToFloat());
  float mixed = 0.f;
  std::vector<float> weights(rows * topk);
  std::vector<int32_t> indices(rows * topk);
  if (full_scores) {
    for (int row = 0; row < rows; ++row) {
      mixed = 0.f;
      for (int rank = 0; rank < topk; ++rank) {
        indices[row * topk + rank] = experts - 1 - rank;
        weights[row * topk + rank] = BFloat16(rank == 0 ? .3301f : .501f).ToFloat();
        mixed = std::fma(weights[row * topk + rank], expert_output.ToFloat(), mixed);
      }
    }
  }
  const BFloat16 output = full_scores ? BFloat16(mixed) : expert_output;
  const auto routing = MakeFullRoutingInputs<BFloat16>(rows, experts, topk, indices, weights);
  const auto bank = [experts](float value) {
    std::vector<uint8_t> bytes(experts * size * size * 2);
    const BFloat16 element(value);
    for (size_t index = 0; index < bytes.size(); index += 2) {
      bytes[index] = static_cast<uint8_t>(element.val);
      bytes[index + 1] = static_cast<uint8_t>(element.val >> 8);
    }
    return bytes;
  };
  OpTester test("MoEPacked", 1, kMSDomain);
  if (!defaults) test.AddAttribute("k", static_cast<int64_t>(topk));
  test.AddAttribute("gate_type", int64_t{30});
  test.AddAttribute("up_type", int64_t{30});
  test.AddAttribute("down_type", int64_t{30});
  test.AddInput<BFloat16>("input", {rows, size}, std::vector<BFloat16>(rows * size, BFloat16(.03125f)));
  if (full_scores) {
    test.AddAttribute("normalize_routing_weights", int64_t{0});
    test.AddInput<BFloat16>("router_probs", {rows, experts}, routing.scores);
  } else {
    if (!defaults) test.AddAttribute("normalize_routing_weights", int64_t{1});
    test.AddInput<BFloat16>("router_probs", {rows, experts}, std::vector<BFloat16>(rows * experts, BFloat16(0.f)));
  }
  test.AddInput<uint8_t>("gate", {experts, size, size * 2}, bank(.25f), true);
  test.AddInput<uint8_t>("up", {experts, size, size * 2}, bank(.125f), true);
  test.AddInput<uint8_t>("down", {experts, size, size * 2}, bank(.5f), true);
  if (full_scores) {
    test.AddInput<BFloat16>("router_weights", {rows, experts}, routing.weights);
  }
  test.AddOutput<BFloat16>("output", {rows, size}, std::vector<BFloat16>(rows * size, output));
  RunMoeCuda(test);
}

TEST(MoEPackedRoutingTest, ExplicitlyNormalizedLegacySwigluRemainsUnchanged) {
  if (!HasCudaEnvironment(800)) GTEST_SKIP() << "Requires CUDA SM80+";
  for (int rows : {4, 48, 129}) TestSwigluRouting(rows);
}

TEST(MoEPackedRoutingTest, FullScoresExplicitlySkipRenormalizingMixingValues) {
  if (!HasCudaEnvironment(800)) GTEST_SKIP() << "Requires CUDA SM80+";
  TestSwigluRouting(3, 1, true, true);
}

TEST(MoEPackedRoutingTest, LegacyDefaultStillRenormalizesSoftmaxProbabilities) {
  if (!HasCudaEnvironment(800)) GTEST_SKIP() << "Requires CUDA SM80+";
  TestSwigluRouting(1, 1, false, true);
}

TEST(MoEPackedRoutingTest, SwigluAcceptsFullScoresAndMixingValues) {
  if (!HasCudaEnvironment(800)) GTEST_SKIP() << "Requires CUDA SM80+";
  for (int topk : {2, 32}) TestSwigluRouting(5, topk, true);
}

TEST(MoEPackedRoutingTest, ReluIq2PreservesContiguousKCancellation) {
  if (!HasCudaEnvironment(800)) GTEST_SKIP() << "Requires CUDA SM80+";
  constexpr int hidden = 1024;
  constexpr int intermediate = 256;
  std::vector<uint8_t> gate(intermediate * 264, 0), down(hidden * 66, 0);
  for (size_t block = 0; block < gate.size() / 66; ++block) gate[block * 66 + 1] = 0x3c;
  for (size_t block = 0; block < down.size() / 66; ++block) down[block * 66 + 1] = 0x3c;
  for (int rows : {1, 8, 17, 129}) {
    SCOPED_TRACE(testing::Message() << "rows=" << rows);
    std::vector<BFloat16> input(rows * hidden, BFloat16(0.f));
    for (int row = 0; row < rows; ++row) {
      input[row * hidden] = BFloat16(0x1p25f);
      input[row * hidden + 64] = BFloat16(-0x1p25f);
      input[row * hidden + 128] = BFloat16(1.f);
      input[row * hidden + 160] = BFloat16(1.f);
    }
    // Separate small terms from large MMA partials on both Ampere and Hopper.
    // FC1 retains both unit terms, then BF16 ReLU-square and FC2 produce 1024.
    OpTester test("MoEPacked", 1, kMSDomain);
    test.AddAttribute("k", int64_t{1});
    test.AddAttribute("activation_type", std::string("relu_squared"));
    test.AddAttribute("gate_type", int64_t{16});
    test.AddAttribute("down_type", int64_t{16});
    test.AddAttribute("normalize_routing_weights", int64_t{0});
    test.AddInput<BFloat16>("input", {rows, hidden}, input);
    test.AddInput<BFloat16>("router_probs", {rows, 1}, std::vector<BFloat16>(rows, BFloat16(0.f)));
    test.AddInput<uint8_t>("gate", {1, intermediate, 264}, gate, true);
    test.AddOptionalInputEdge<uint8_t>();
    test.AddInput<uint8_t>("down", {1, hidden, 66}, down, true);
    test.AddInput<BFloat16>("router_weights", {rows, 1}, std::vector<BFloat16>(rows, BFloat16(1.f)));
    test.AddOutput<BFloat16>("output", {rows, hidden},
                             std::vector<BFloat16>(rows * hidden, BFloat16(1024.f)));
    RunMoeCuda(test);
  }
}

void TestRandomIq2Relu2(int rows, int hidden, int intermediate, int topk) {
  const int experts = topk;
  const int gate_row_bytes = hidden / 256 * 66;
  const int down_row_bytes = intermediate / 256 * 66;
  std::mt19937 random(33963);
  std::vector<uint8_t> gate(experts * intermediate * gate_row_bytes);
  std::vector<uint8_t> down(experts * hidden * down_row_bytes);
  const auto fill_bank = [&](std::vector<uint8_t>& bank) {
    for (auto& byte : bank) byte = static_cast<uint8_t>(random());
    for (size_t block = 0; block < bank.size(); block += 66) {
      const MLFloat16 scale(static_cast<float>(256 + random() % 1024) / 262144.f);
      bank[block] = static_cast<uint8_t>(scale.val);
      bank[block + 1] = static_cast<uint8_t>(scale.val >> 8);
    }
  };
  fill_bank(gate);
  fill_bank(down);
  std::vector<BFloat16> input(rows * hidden), expected(rows * hidden);
  for (auto& value : input) value = BFloat16(static_cast<float>(static_cast<int>(random() % 129) - 64) / 64.f);
  std::vector<int32_t> indices(rows * topk);
  std::vector<float> weights(rows * topk);
  std::vector<float> gate_values(experts * intermediate * hidden);
  std::vector<float> down_values(experts * hidden * intermediate);
  // Use the CPU decoder, not a reconstruction of the CUDA fragment mapping.
  for (int row = 0; row < experts * intermediate; ++row) {
    ASSERT_TRUE(contrib::gguf_quant::DequantizeGgufRowCpu(
        gate.data() + row * gate_row_bytes, 16, hidden, gate_values.data() + row * hidden));
  }
  for (int row = 0; row < experts * hidden; ++row) {
    ASSERT_TRUE(contrib::gguf_quant::DequantizeGgufRowCpu(
        down.data() + row * down_row_bytes, 16, intermediate, down_values.data() + row * intermediate));
  }
  for (auto& value : gate_values) value = BFloat16(value).ToFloat();
  for (auto& value : down_values) value = BFloat16(value).ToFloat();
  std::vector<float> activation(intermediate), mixed(hidden);
  for (int row = 0; row < rows; ++row) {
    std::fill(mixed.begin(), mixed.end(), 0.f);
    for (int rank = 0; rank < topk; ++rank) {
      const int expert = (row & 1) ? experts - 1 - rank : rank;
      const float weight = BFloat16(static_cast<float>(17 + random() % 97) / 113.f).ToFloat();
      indices[row * topk + rank] = expert;
      weights[row * topk + rank] = weight;
      for (int channel = 0; channel < intermediate; ++channel) {
        const auto* w = gate_values.data() + (expert * intermediate + channel) * hidden;
        double sum = 0;
        for (int k = 0; k < hidden; ++k) sum += static_cast<double>(input[row * hidden + k].ToFloat()) * w[k];
        const float fc1 = BFloat16(static_cast<float>(sum)).ToFloat();
        const float positive = std::max(fc1, 0.f);
        activation[channel] = BFloat16(positive * positive).ToFloat();
      }
      for (int channel = 0; channel < hidden; ++channel) {
        const auto* w = down_values.data() + (expert * hidden + channel) * intermediate;
        double sum = 0;
        for (int k = 0; k < intermediate; ++k) sum += static_cast<double>(activation[k]) * w[k];
        const float fc2 = BFloat16(static_cast<float>(sum)).ToFloat();
        mixed[channel] = std::fma(weight, fc2, mixed[channel]);
      }
    }
    for (int channel = 0; channel < hidden; ++channel) expected[row * hidden + channel] = BFloat16(mixed[channel]);
  }
  OpTester test("MoEPacked", 1, kMSDomain);
  test.AddAttribute("k", static_cast<int64_t>(topk));
  test.AddAttribute("activation_type", std::string("relu2"));
  test.AddAttribute("normalize_routing_weights", int64_t{0});
  test.AddAttribute("gate_type", int64_t{16});
  test.AddAttribute("down_type", int64_t{16});
  test.AddInput<BFloat16>("input", {rows, hidden}, input);
  const auto routing = MakeFullRoutingInputs<BFloat16>(rows, experts, topk, indices, weights);
  test.AddInput<BFloat16>("router_probs", {rows, experts}, routing.scores);
  test.AddInput<uint8_t>("gate", {experts, intermediate, gate_row_bytes}, gate, true);
  test.AddOptionalInputEdge<uint8_t>();
  test.AddInput<uint8_t>("down", {experts, hidden, down_row_bytes}, down, true);
  test.AddInput<BFloat16>("router_weights", {rows, experts}, routing.weights);
  test.AddOutput<BFloat16>("output", {rows, hidden}, expected);
  test.SetCustomOutputVerifier([&](const std::vector<OrtValue>& fetches, const std::string&) {
    ASSERT_EQ(fetches.size(), 1u);
    const auto actual = fetches[0].Get<Tensor>().DataAsSpan<BFloat16>();
    ASSERT_EQ(actual.size(), expected.size());
    const auto ordered_bits = [](BFloat16 value) {
      return (value.val & 0x8000) ? 0x8000 - (value.val & 0x7fff) : 0x8000 + value.val;
    };
    size_t mismatches = 0;
    for (size_t i = 0; i < actual.size(); ++i) {
      ASSERT_TRUE(std::isfinite(actual[i].ToFloat())) << "element " << i;
      const int ulps = std::abs(ordered_bits(actual[i]) - ordered_bits(expected[i]));
      ASSERT_LE(ulps, 2) << "element " << i;
      mismatches += ulps != 0;
    }
    // FP32 MMA reduction may flip isolated BF16 rounding boundaries, not whole channels.
    EXPECT_LE(mismatches, std::max<size_t>(1, actual.size() / 1000));
  });
  RunMoeCuda(test);
}

TEST(MoEPackedRoutingTest, RandomIq2Relu2MatchesIndependentCpuReference) {
  if (!HasCudaEnvironment(800)) GTEST_SKIP() << "Requires CUDA SM80+";
  for (int hidden : {256, 1024}) {
    const int intermediate = hidden == 256 ? 512 : 256;
    for (int rows : {1, 9, 65}) {
      SCOPED_TRACE(testing::Message() << "rows=" << rows << " hidden=" << hidden << " inter=" << intermediate);
      TestRandomIq2Relu2(rows, hidden, intermediate, 2);
    }
  }
  TestRandomIq2Relu2(5, 256, 512, 32);
}

TEST(MoEPackedRoutingTest, RejectsInvalidRoutingContracts) {
  if (!HasCudaEnvironment(800)) GTEST_SKIP() << "Requires CUDA SM80+";
  enum class Invalid {
    MissingScores,
    ScoresType,
    MixingType,
    WeightShape,
    ProbsShape,
    ReluUpWeights,
    ReluGateFormat,
    ReluDownFormat,
    SoftmaxK,
    ExcessiveK,
    SwigluMissingUpType,
    IntegratedRoutingFunction,
    RemovedRouterScale,
    LegacyCompactInputs,
    NonfiniteRoutedScalingFactor,
    NegativeRoutingEpsilon,
    NonfiniteRoutingEpsilon,
    LegacyRoutedScalingFactor,
    LegacyRoutingEpsilon,
  };
  const std::pair<Invalid, const char*> cases[] = {
      {Invalid::MissingScores, ""},
      {Invalid::ScoresType, "bound to different types"},
      {Invalid::MixingType, "bound to different types"},
      {Invalid::WeightShape, "router_weights must be [num_rows, num_experts]"},
      {Invalid::ProbsShape, "router_probs must be [num_rows, num_experts]"},
      {Invalid::ReluUpWeights, "relu2 requires omitted up weights"},
      {Invalid::ReluGateFormat, "relu2 currently requires IQ2_XXS or CPTC gate and down weights"},
      {Invalid::ReluDownFormat, "relu2 currently requires IQ2_XXS or CPTC gate and down weights"},
      {Invalid::SoftmaxK, "softmax routing requires k <= 16"},
      {Invalid::ExcessiveK, "requires k in 1..32"},
      {Invalid::SwigluMissingUpType, "swiglu requires up_type"},
      {Invalid::IntegratedRoutingFunction, "Unrecognized attribute: routing_function"},
      {Invalid::RemovedRouterScale, "Unrecognized attribute: router_scale"},
      {Invalid::LegacyCompactInputs, "tensor(int32)"},
      {Invalid::NonfiniteRoutedScalingFactor, "routed_scaling_factor must be finite"},
      {Invalid::NegativeRoutingEpsilon, "routing_epsilon must be finite and >= 0"},
      {Invalid::NonfiniteRoutingEpsilon, "routing_epsilon must be finite and >= 0"},
      {Invalid::LegacyRoutedScalingFactor, "routed_scaling_factor and routing_epsilon require router_weights"},
      {Invalid::LegacyRoutingEpsilon, "routed_scaling_factor and routing_epsilon require router_weights"},
  };
  for (const auto& [invalid, message] : cases) {
    SCOPED_TRACE(testing::Message() << "invalid=" << static_cast<int>(invalid));
    constexpr int experts = 32;
    constexpr int size = 256;
    bool scores = true, mixing = true, up = false;
    int topk = 2;
    int weights_width = experts, probs_width = experts;
    int gate_type = 16, down_type = 16;
    std::string activation = "relu2";
    switch (invalid) {
      case Invalid::MissingScores:
        scores = false;
        break;
      case Invalid::WeightShape:
        weights_width = 1;
        break;
      case Invalid::ProbsShape:
        probs_width = experts - 1;
        break;
      case Invalid::ReluUpWeights:
        up = true;
        break;
      case Invalid::ReluGateFormat:
        gate_type = 30;
        break;
      case Invalid::ReluDownFormat:
        down_type = 30;
        break;
      case Invalid::SoftmaxK:
        mixing = false;
        topk = 17;
        break;
      case Invalid::ExcessiveK:
        topk = 33;
        break;
      case Invalid::SwigluMissingUpType:
        activation = "swiglu";
        up = true;
        break;
      case Invalid::LegacyRoutedScalingFactor:
      case Invalid::LegacyRoutingEpsilon:
        mixing = false;
        break;
      case Invalid::IntegratedRoutingFunction:
      case Invalid::ScoresType:
      case Invalid::MixingType:
      case Invalid::RemovedRouterScale:
      case Invalid::LegacyCompactInputs:
      case Invalid::NonfiniteRoutedScalingFactor:
      case Invalid::NegativeRoutingEpsilon:
      case Invalid::NonfiniteRoutingEpsilon:
        break;
    }
    OpTester test("MoEPacked", 1, kMSDomain);
    test.AddAttribute("k", static_cast<int64_t>(topk));
    test.AddAttribute("activation_type", activation);
    test.AddAttribute("normalize_routing_weights", int64_t{1});
    if (invalid == Invalid::IntegratedRoutingFunction) {
      test.AddAttribute("routing_function", std::string("sigmoid"));
    }
    if (invalid == Invalid::RemovedRouterScale) test.AddAttribute("router_scale", 2.5f);
    if (invalid == Invalid::NonfiniteRoutedScalingFactor) {
      test.AddAttribute("routed_scaling_factor", std::numeric_limits<float>::infinity());
    }
    if (invalid == Invalid::NegativeRoutingEpsilon) {
      test.AddAttribute("routing_epsilon", -1e-6f);
    }
    if (invalid == Invalid::NonfiniteRoutingEpsilon) {
      test.AddAttribute("routing_epsilon", std::numeric_limits<float>::quiet_NaN());
    }
    if (invalid == Invalid::LegacyRoutedScalingFactor) test.AddAttribute("routed_scaling_factor", 2.5f);
    if (invalid == Invalid::LegacyRoutingEpsilon) test.AddAttribute("routing_epsilon", 0.25f);
    test.AddAttribute("gate_type", static_cast<int64_t>(gate_type));
    test.AddAttribute("down_type", static_cast<int64_t>(down_type));
    if (up && invalid != Invalid::SwigluMissingUpType) test.AddAttribute("up_type", int64_t{16});
    test.AddInput<BFloat16>("input", {1, size}, std::vector<BFloat16>(size));
    if (!scores) {
      test.AddOptionalInputEdge<float>();
    } else if (invalid == Invalid::ScoresType) {
      test.AddInput<float>("probs", {1, probs_width}, std::vector<float>(probs_width));
    } else {
      test.AddInput<BFloat16>("probs", {1, probs_width}, std::vector<BFloat16>(probs_width));
    }
    const std::vector<uint8_t> bank(experts * size * 66);
    test.AddInput<uint8_t>("gate", {experts, size, 66}, bank, true);
    if (up) {
      test.AddInput<uint8_t>("up", {experts, size, 66}, bank, true);
    } else {
      test.AddOptionalInputEdge<uint8_t>();
    }
    test.AddInput<uint8_t>("down", {experts, size, 66}, bank, true);
    if (invalid == Invalid::LegacyCompactInputs) {
      test.AddInput<int32_t>("indices", {1, topk}, std::vector<int32_t>(topk));
      test.AddInput<float>("weights", {1, topk}, std::vector<float>(topk, 1.f));
    } else if (mixing) {
      if (invalid == Invalid::MixingType) {
        test.AddInput<float>("weights", {1, weights_width}, std::vector<float>(weights_width, 1.f));
      } else {
        test.AddInput<BFloat16>("weights", {1, weights_width}, std::vector<BFloat16>(weights_width, BFloat16(1.f)));
      }
    }
    test.AddOutput<BFloat16>("output", {1, size}, std::vector<BFloat16>(size));
    std::vector<std::unique_ptr<IExecutionProvider>> providers;
    providers.push_back(DefaultCudaExecutionProvider());
    test.Run(SessionOptions{}, OpTester::ExpectResult::kExpectFailure, message, {}, nullptr, &providers);
  }
}

float DecodeNonuniformMoeIq2Operand(const uint8_t* row, int index) {
  const auto* block = row + (index / 256) * 66;
  const auto* record = block + 2 + ((index % 256) / 32) * 8;
  const float d = MLFloat16::FromBits(
                      static_cast<uint16_t>(block[0] | (static_cast<uint16_t>(block[1]) << 8)))
                      .ToFloat();
  uint32_t signs_scale = 0;
  for (int byte = 0; byte < 4; ++byte) signs_scale |= static_cast<uint32_t>(record[4 + byte]) << (8 * byte);
  const int group = (index % 32) / 8, position = index % 8;
  const uint32_t seven = (signs_scale >> (7 * group)) & 127u;
  int sign = position == 7 ? 0 : (seven >> position) & 1u;
  if (position == 7) {
    for (int bit = 0; bit < 7; ++bit) sign ^= (seven >> bit) & 1u;
  }
  const uint64_t grid = contrib::gguf_quant::iq2xxs_grid[record[group]];
  const float magnitude = static_cast<float>((grid >> (8 * position)) & 255u);
  return BFloat16(d * (.5f + static_cast<float>(signs_scale >> 28)) * .25f *
                  magnitude * (sign ? -1.f : 1.f))
      .ToFloat();
}

std::vector<uint8_t> MakeNonuniformMoeIq2Bank(int outputs, int k, int active_channel, uint32_t seed) {
  constexpr int experts = 2;
  const int blocks = k / 256;
  std::mt19937 rng(seed);
  std::vector<uint8_t> bank(experts * outputs * blocks * 66);
  for (int expert = 0; expert < experts; ++expert) {
    for (int col = 0; col < outputs; ++col) {
      for (int block = 0; block < blocks; ++block) {
        auto* bytes = bank.data() + ((expert * outputs + col) * blocks + block) * 66;
        // Codes, seven-bit sign fields and four-bit scales vary independently
        // for every output/record/block/expert, including sign parity at lane 7.
        for (int byte = 2; byte < 66; ++byte) bytes[byte] = static_cast<uint8_t>(rng());
        const float d = std::ldexp(rng() & 1u ? -1.f : 1.f, -static_cast<int>(3 + rng() % 3));
        const MLFloat16 scale(active_channel < 0 || col == active_channel ? d : 0.f);
        bytes[0] = static_cast<uint8_t>(scale.val);
        bytes[1] = static_cast<uint8_t>(scale.val >> 8);
      }
    }
  }
  return bank;
}

TEST(MoEPackedRoutingTest, Iq2NonuniformSingleProductOracleAndEightNineRowEquivalence) {
  if (!HasCudaEnvironment(800)) GTEST_SKIP() << "Requires CUDA SM80+";
  constexpr int experts = 2, hidden = 1024, intermediate = 512;
  constexpr int gate_row_bytes = (hidden / 256) * 66, down_row_bytes = (intermediate / 256) * 66;
  // Cover every pair in both grid halves, all eight records, and both blocks.
  for (int channel : {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
                      16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31,
                      32, 65, 98, 131, 164, 197, 230, 255, 256, 511}) {
    SCOPED_TRACE(testing::Message() << "channel=" << channel);
    const auto gate = MakeNonuniformMoeIq2Bank(intermediate, hidden, channel, 34002 + channel);
    const auto down = MakeNonuniformMoeIq2Bank(hidden, intermediate, -1, 134002 + channel);
    std::vector<BFloat16> decode_output;
    for (int rows : {8, 9}) {
      std::vector<BFloat16> input(rows * hidden, BFloat16(0.f)), expected(rows * hidden);
      std::vector<int32_t> indices(rows * experts);
      std::vector<float> weights(rows * experts);
      for (int row = 0; row < rows; ++row) {
        const int position = (channel * 37 + row * 53) % hidden;
        const float x = static_cast<float>(row % 3 + 1);
        input[row * hidden + position] = BFloat16(x);
        float activation[experts];
        for (int expert = 0; expert < experts; ++expert) {
          indices[row * experts + expert] = expert;
          weights[row * experts + expert] = expert ? .5f : .25f;
          const auto* gate_row = gate.data() + (expert * intermediate + channel) * gate_row_bytes;
          const float fc1 = BFloat16(x * DecodeNonuniformMoeIq2Operand(gate_row, position)).ToFloat();
          const float relu = std::max(fc1, 0.f);
          activation[expert] = BFloat16(relu * relu).ToFloat();
        }
        for (int col = 0; col < hidden; ++col) {
          float mixed = 0.f;
          for (int expert = 0; expert < experts; ++expert) {
            const auto* down_row = down.data() + (expert * hidden + col) * down_row_bytes;
            // Only one FC1 channel survives. Both projections therefore have
            // one exact product, independently of the MMA accumulation order.
            const float fc2 =
                BFloat16(activation[expert] * DecodeNonuniformMoeIq2Operand(down_row, channel)).ToFloat();
            mixed = std::fma(weights[row * experts + expert], fc2, mixed);
          }
          expected[row * hidden + col] = BFloat16(mixed);
        }
      }
      ASSERT_TRUE(std::any_of(expected.begin(), expected.end(), [](BFloat16 value) { return value.ToFloat() != 0.f; }));
      OpTester test("MoEPacked", 1, kMSDomain);
      test.AddAttribute("k", int64_t{experts});
      test.AddAttribute("normalize_routing_weights", int64_t{0});
      test.AddAttribute("activation_type", std::string("relu_squared"));
      test.AddAttribute("gate_type", int64_t{16});
      test.AddAttribute("down_type", int64_t{16});
      test.AddInput<BFloat16>("input", {rows, hidden}, input);
      const auto routing = MakeFullRoutingInputs<BFloat16>(rows, experts, experts, indices, weights);
      test.AddInput<BFloat16>("router_probs", {rows, experts}, routing.scores);
      test.AddInput<uint8_t>("gate", {experts, intermediate, gate_row_bytes}, gate, true);
      test.AddOptionalInputEdge<uint8_t>();
      test.AddInput<uint8_t>("down", {experts, hidden, down_row_bytes}, down, true);
      test.AddInput<BFloat16>("router_weights", {rows, experts}, routing.weights);
      test.AddOutput<BFloat16>("output", {rows, hidden}, expected);
      RunMoeCuda(test);
      ASSERT_EQ(test.GetFetches().size(), 1u);
      const auto* output = test.GetFetches()[0].Get<Tensor>().Data<BFloat16>();
      if (rows == 8) {
        decode_output.assign(output, output + rows * hidden);
      } else {
        for (size_t index = 0; index < decode_output.size(); ++index) {
          ASSERT_EQ(output[index].val, decode_output[index].val) << "index=" << index;
        }
      }
    }
  }
}

TEST(MoEPackedRoutingTest, Iq3XxsNonFiniteScalePreservesSignedInfinity) {
  if (!HasCudaEnvironment(800)) GTEST_SKIP() << "Requires CUDA SM80+";
  using namespace contrib::gguf_quant;
  constexpr int hidden = 256;
  constexpr int intermediate = 64;
  const int gate_rb = static_cast<int>(GgmlRowBytes(kGgmlTypeIQ3_XXS, hidden));
  const int down_rb = static_cast<int>(GgmlRowBytes(kGgmlTypeF16, intermediate));

  // Verify both +inf (gate=+inf, up=+finite -> SiLU(+inf)*up = +inf) and -inf (gate=+finite, up=-inf -> SiLU(gate)*(-inf) = -inf)
  // across decode (rows=1, Fc1Pipe on SM90+) and prefill (rows=129, Fc1SwiGLUBf16Tc). Without the non-finite guard in
  // PipeIq3GridBf16, fma(inf, 2^23 + b, -inf * 2^23) produces NaN instead of signed infinity.
  for (bool positive_inf : {true, false}) {
    std::vector<uint8_t> gate(static_cast<size_t>(intermediate) * gate_rb, 0);
    std::vector<uint8_t> up(static_cast<size_t>(intermediate) * gate_rb, 0);
    const uint16_t one_bits = 0x3C00u;
    const uint16_t inf_bits = positive_inf ? 0x7C00u : 0xFC00u;
    if (positive_inf) {
      gate[0] = static_cast<uint8_t>(inf_bits & 0xFFu);
      gate[1] = static_cast<uint8_t>(inf_bits >> 8);
      up[0] = static_cast<uint8_t>(one_bits & 0xFFu);
      up[1] = static_cast<uint8_t>(one_bits >> 8);
    } else {
      gate[0] = static_cast<uint8_t>(one_bits & 0xFFu);
      gate[1] = static_cast<uint8_t>(one_bits >> 8);
      up[0] = static_cast<uint8_t>(inf_bits & 0xFFu);
      up[1] = static_cast<uint8_t>(inf_bits >> 8);
    }

    std::vector<uint8_t> down(static_cast<size_t>(hidden) * down_rb, 0);
    const MLFloat16 one_f16(1.0f);
    for (int col = 0; col < hidden; ++col) {
      auto* row = down.data() + static_cast<size_t>(col) * down_rb;
      row[0] = static_cast<uint8_t>(one_f16.val & 0xFFu);
      row[1] = static_cast<uint8_t>(one_f16.val >> 8);
    }

    for (int rows : {1, 129}) {
      SCOPED_TRACE(testing::Message() << "positive_inf=" << positive_inf << " rows=" << rows);
      // Fill all 256 elements with 1.0f so every element of the +/-inf IQ3_XXS block contributes
      // 1.0 * (+/-inf) = +/-inf rather than IEEE 0.0 * inf = NaN.
      std::vector<BFloat16> input(static_cast<size_t>(rows) * hidden, BFloat16(1.f));
      const BFloat16 expected_val = BFloat16::FromBits(positive_inf ? 0x7F80u : 0xFF80u);
      OpTester test("MoEPacked", 1, kMSDomain);
      test.AddAttribute("k", int64_t{1});
      test.AddAttribute("activation_type", std::string("swiglu"));
      test.AddAttribute("gate_type", static_cast<int64_t>(kGgmlTypeIQ3_XXS));
      test.AddAttribute("up_type", static_cast<int64_t>(kGgmlTypeIQ3_XXS));
      test.AddAttribute("down_type", static_cast<int64_t>(kGgmlTypeF16));
      test.AddAttribute("normalize_routing_weights", int64_t{0});
      test.AddInput<BFloat16>("input", {rows, hidden}, input);
      test.AddInput<BFloat16>("router_probs", {rows, 1}, std::vector<BFloat16>(rows, BFloat16(0.f)));
      test.AddInput<uint8_t>("gate", {1, intermediate, gate_rb}, gate, true);
      test.AddInput<uint8_t>("up", {1, intermediate, gate_rb}, up, true);
      test.AddInput<uint8_t>("down", {1, hidden, down_rb}, down, true);
      test.AddInput<BFloat16>("router_weights", {rows, 1}, std::vector<BFloat16>(rows, BFloat16(1.f)));
      test.AddOutput<BFloat16>("output", {rows, hidden},
                               std::vector<BFloat16>(static_cast<size_t>(rows) * hidden, expected_val));
      RunMoeCuda(test);
    }
  }
}

TEST(MoEPackedRoutingTest, Q20Fc2PipePreserves32ElementWarpKCancellation) {
  if (!HasCudaEnvironment(800)) GTEST_SKIP() << "Requires CUDA SM80+";
  using namespace contrib::gguf_quant;
  constexpr int hidden = 64;
  constexpr int intermediate = 512;
  const int gate_rb = static_cast<int>(GgmlRowBytes(kGgmlTypeF16, hidden));
  const int down_rb = static_cast<int>(GgmlRowBytes(kGgmlTypeQ2_0, intermediate));

  // Produce fc1[0] = 2^24, fc1[32] = 1, fc1[256] = -2^24 (all other channels 0) via SwiGLU:
  // SiLU(4096) == 4096 in BF16, so up = {4096, 1/4096, -4096} gives exact {2^24, 1, -2^24}.
  std::vector<uint8_t> gate(static_cast<size_t>(intermediate) * gate_rb, 0);
  std::vector<uint8_t> up(static_cast<size_t>(intermediate) * gate_rb, 0);
  auto set_f16 = [&](std::vector<uint8_t>& buf, int ch, float val) {
    const MLFloat16 h(val);
    auto* ptr = buf.data() + static_cast<size_t>(ch) * gate_rb;
    ptr[0] = static_cast<uint8_t>(h.val & 0xFFu);
    ptr[1] = static_cast<uint8_t>(h.val >> 8);
  };
  set_f16(gate, 0, 4096.f);
  set_f16(up, 0, 4096.f);
  set_f16(gate, 32, 4096.f);
  set_f16(up, 32, 1.f / 4096.f);
  set_f16(gate, 256, 4096.f);
  set_f16(up, 256, -4096.f);

  // Q2_0 down weights: every 64-element block has d = 1.0 and all 2-bit codes = 2 (weight = (2 - 1) * 1.0 = +1).
  std::vector<uint8_t> down(static_cast<size_t>(hidden) * down_rb, 0);
  const MLFloat16 one_f16(1.0f);
  for (int col = 0; col < hidden; ++col) {
    for (int blk = 0; blk < intermediate / 64; ++blk) {
      auto* ptr = down.data() + static_cast<size_t>(col) * down_rb + static_cast<size_t>(blk) * 18;
      ptr[0] = static_cast<uint8_t>(one_f16.val & 0xFFu);
      ptr[1] = static_cast<uint8_t>(one_f16.val >> 8);
      for (int b = 0; b < 16; ++b) ptr[2 + b] = 0xAAu;  // four 2-bit codes of value 2 per byte
    }
  }

  std::vector<BFloat16> input(hidden, BFloat16(0.f));
  input[0] = BFloat16(1.f);

  // With the 32-element subblock warp partition (warp w sums sb32 = w, w + 4, ...), warp 0 cancels
  // fc1[0] (+2^24) and fc1[256] (-2^24) while warp 1 preserves fc1[32] (+1), yielding 1.0.
  OpTester test("MoEPacked", 1, kMSDomain);
  test.AddAttribute("k", int64_t{1});
  test.AddAttribute("activation_type", std::string("swiglu"));
  test.AddAttribute("gate_type", static_cast<int64_t>(kGgmlTypeF16));
  test.AddAttribute("up_type", static_cast<int64_t>(kGgmlTypeF16));
  test.AddAttribute("down_type", static_cast<int64_t>(kGgmlTypeQ2_0));
  test.AddAttribute("normalize_routing_weights", int64_t{0});
  test.AddInput<BFloat16>("input", {1, hidden}, input);
  test.AddInput<BFloat16>("router_probs", {1, 1}, std::vector<BFloat16>{BFloat16(0.f)});
  test.AddInput<uint8_t>("gate", {1, intermediate, gate_rb}, gate, true);
  test.AddInput<uint8_t>("up", {1, intermediate, gate_rb}, up, true);
  test.AddInput<uint8_t>("down", {1, hidden, down_rb}, down, true);
  test.AddInput<BFloat16>("router_weights", {1, 1}, std::vector<BFloat16>{BFloat16(1.f)});
  test.AddOutput<BFloat16>("output", {1, hidden}, std::vector<BFloat16>(hidden, BFloat16(1.f)));
  RunMoeCuda(test);
}

TEST(MoEPackedRoutingTest, QuantizedPrefill32And64RouteTilesParity) {
  if (!HasCudaEnvironment(800)) GTEST_SKIP() << "Requires CUDA SM80+";
  using namespace contrib::gguf_quant;
  // hidden=256 (aligned for IQ2_S/IQ3_XXS/IQ4_XS), intermediate=192 (multiple of 64 for IQ4_NL and partial 128-ch tile).
  constexpr int experts = 3;
  constexpr int topk = 2;
  constexpr int hidden = 256;
  constexpr int intermediate = 192;
  constexpr int unique_rows = 8;

  for (int gate_type : {kGgmlTypeIQ2_S, kGgmlTypeIQ3_XXS, kGgmlTypeIQ4_XS}) {
    const int gate_rb = static_cast<int>(GgmlRowBytes(gate_type, hidden));
    const int down_rb = static_cast<int>(GgmlRowBytes(kGgmlTypeIQ4_NL, intermediate));
    std::mt19937 rng(91000u + static_cast<unsigned>(gate_type));

    auto fill_bank = [&](std::vector<uint8_t>& bank, int type, int row_bytes, int total_rows) {
      bank.resize(static_cast<size_t>(total_rows) * row_bytes);
      for (auto& byte : bank) byte = static_cast<uint8_t>(rng());
      const int blk_bytes = (type == kGgmlTypeIQ2_S)
                                ? 82
                                : ((type == kGgmlTypeIQ3_XXS) ? 98 : ((type == kGgmlTypeIQ4_XS) ? 136 : 18));
      for (size_t off = 0; off < bank.size(); off += blk_bytes) {
        const float denom = (type == kGgmlTypeIQ4_NL) ? 65536.f : 262144.f;
        const MLFloat16 scale(static_cast<float>(128 + rng() % 256) / denom);
        bank[off] = static_cast<uint8_t>(scale.val & 0xFFu);
        bank[off + 1] = static_cast<uint8_t>(scale.val >> 8);
      }
    };

    std::vector<uint8_t> gate, up, down;
    fill_bank(gate, gate_type, gate_rb, experts * intermediate);
    fill_bank(up, gate_type, gate_rb, experts * intermediate);
    fill_bank(down, kGgmlTypeIQ4_NL, down_rb, experts * hidden);

    std::vector<float> gate_f(static_cast<size_t>(experts) * intermediate * hidden);
    std::vector<float> up_f(static_cast<size_t>(experts) * intermediate * hidden);
    std::vector<float> down_f(static_cast<size_t>(experts) * hidden * intermediate);
    for (int r = 0; r < experts * intermediate; ++r) {
      ASSERT_TRUE(DequantizeGgufRowCpu(gate.data() + static_cast<size_t>(r) * gate_rb, gate_type, hidden,
                                       gate_f.data() + static_cast<size_t>(r) * hidden));
      ASSERT_TRUE(DequantizeGgufRowCpu(up.data() + static_cast<size_t>(r) * gate_rb, gate_type, hidden,
                                       up_f.data() + static_cast<size_t>(r) * hidden));
    }
    for (int r = 0; r < experts * hidden; ++r) {
      ASSERT_TRUE(DequantizeGgufRowCpu(down.data() + static_cast<size_t>(r) * down_rb, kGgmlTypeIQ4_NL, intermediate,
                                       down_f.data() + static_cast<size_t>(r) * intermediate));
    }
    for (auto& v : gate_f) v = BFloat16(v).ToFloat();
    for (auto& v : up_f) v = BFloat16(v).ToFloat();
    for (auto& v : down_f) v = BFloat16(v).ToFloat();

    // Precompute reference outputs for `unique_rows` input/route templates, then tile across 32-route (>128)
    // and 64-route (>=4096) prefill batch sizes with non-tile-multiple per-expert route counts.
    std::vector<BFloat16> tmpl_input(static_cast<size_t>(unique_rows) * hidden);
    for (auto& v : tmpl_input) {
      v = BFloat16(static_cast<float>(static_cast<int>(rng() % 65) - 32) / 32.f);
    }
    std::vector<int32_t> tmpl_indices(static_cast<size_t>(unique_rows) * topk);
    std::vector<float> tmpl_weights(static_cast<size_t>(unique_rows) * topk);
    std::vector<BFloat16> tmpl_expected(static_cast<size_t>(unique_rows) * hidden);
    std::vector<float> fc1_buf(intermediate), mixed(hidden);
    for (int r = 0; r < unique_rows; ++r) {
      // Skew routing toward expert 0 so expert 0 gets >64 routes while experts 1/2 get partial tiles.
      const int e0 = (r % 4 == 3) ? 1 : 0;
      const int e1 = (e0 == 0) ? ((r & 1) ? 1 : 2) : 2;
      const float w0 = BFloat16(0.625f).ToFloat();
      const float w1 = BFloat16(0.375f).ToFloat();
      tmpl_indices[r * topk + 0] = e0;
      tmpl_indices[r * topk + 1] = e1;
      tmpl_weights[r * topk + 0] = w0;
      tmpl_weights[r * topk + 1] = w1;
      std::fill(mixed.begin(), mixed.end(), 0.f);
      for (int rank = 0; rank < topk; ++rank) {
        const int exp = tmpl_indices[r * topk + rank];
        const float w = tmpl_weights[r * topk + rank];
        for (int ch = 0; ch < intermediate; ++ch) {
          const auto* gw = gate_f.data() + (static_cast<size_t>(exp) * intermediate + ch) * hidden;
          const auto* uw = up_f.data() + (static_cast<size_t>(exp) * intermediate + ch) * hidden;
          double sg = 0.0, su = 0.0;
          for (int k = 0; k < hidden; ++k) {
            const double x = static_cast<double>(tmpl_input[static_cast<size_t>(r) * hidden + k].ToFloat());
            sg += x * gw[k];
            su += x * uw[k];
          }
          const float g_val = BFloat16(static_cast<float>(sg)).ToFloat();
          const float u_val = BFloat16(static_cast<float>(su)).ToFloat();
          const float silu = g_val / (1.0f + std::exp(-g_val));
          fc1_buf[ch] = BFloat16(u_val * silu).ToFloat();
        }
        for (int ch = 0; ch < hidden; ++ch) {
          const auto* dw = down_f.data() + (static_cast<size_t>(exp) * hidden + ch) * intermediate;
          double sum = 0.0;
          for (int k = 0; k < intermediate; ++k) sum += static_cast<double>(fc1_buf[k]) * dw[k];
          const float fc2 = BFloat16(static_cast<float>(sum)).ToFloat();
          mixed[ch] = std::fma(w, fc2, mixed[ch]);
        }
      }
      for (int ch = 0; ch < hidden; ++ch) {
        tmpl_expected[static_cast<size_t>(r) * hidden + ch] = BFloat16(mixed[ch]);
      }
    }

    // rows=69 -> 138 total routes (> 128, 32-route tile); rows=2053 -> 4106 total routes (>= 4096, 64-route tile).
    for (int rows : {69, 2053}) {
      SCOPED_TRACE(testing::Message() << "gate_type=" << gate_type << " rows=" << rows);
      std::vector<BFloat16> input(static_cast<size_t>(rows) * hidden);
      std::vector<BFloat16> expected(static_cast<size_t>(rows) * hidden);
      std::vector<int32_t> indices(static_cast<size_t>(rows) * topk);
      std::vector<float> weights(static_cast<size_t>(rows) * topk);
      for (int r = 0; r < rows; ++r) {
        const int t = r % unique_rows;
        std::copy_n(tmpl_input.data() + static_cast<size_t>(t) * hidden, hidden,
                    input.data() + static_cast<size_t>(r) * hidden);
        std::copy_n(tmpl_expected.data() + static_cast<size_t>(t) * hidden, hidden,
                    expected.data() + static_cast<size_t>(r) * hidden);
        std::copy_n(tmpl_indices.data() + static_cast<size_t>(t) * topk, topk,
                    indices.data() + static_cast<size_t>(r) * topk);
        std::copy_n(tmpl_weights.data() + static_cast<size_t>(t) * topk, topk,
                    weights.data() + static_cast<size_t>(r) * topk);
      }
      OpTester test("MoEPacked", 1, kMSDomain);
      test.AddAttribute("k", static_cast<int64_t>(topk));
      test.AddAttribute("activation_type", std::string("swiglu"));
      test.AddAttribute("normalize_routing_weights", int64_t{0});
      test.AddAttribute("gate_type", static_cast<int64_t>(gate_type));
      test.AddAttribute("up_type", static_cast<int64_t>(gate_type));
      test.AddAttribute("down_type", static_cast<int64_t>(kGgmlTypeIQ4_NL));
      test.AddInput<BFloat16>("input", {rows, hidden}, input);
      const auto routing = MakeFullRoutingInputs<BFloat16>(rows, experts, topk, indices, weights);
      test.AddInput<BFloat16>("router_probs", {rows, experts}, routing.scores);
      test.AddInput<uint8_t>("gate", {experts, intermediate, gate_rb}, gate, true);
      test.AddInput<uint8_t>("up", {experts, intermediate, gate_rb}, up, true);
      test.AddInput<uint8_t>("down", {experts, hidden, down_rb}, down, true);
      test.AddInput<BFloat16>("router_weights", {rows, experts}, routing.weights);
      test.AddOutput<BFloat16>("output", {rows, hidden}, expected);
      RunMoeCuda(test, 2e-2f, 2e-2f);
    }
  }
}

// Exercises the enlarged 512-expert fused softmax+top-k+tile builder (kFusedMaxRoutes = 512) and the 384-route
// all-GPU pipe cutoff with BF16 IQ3_XXS gate/up and IQ4_NL down weights, skewed routing, and partial expert tiles.
TEST(MoEPackedRoutingTest, Fused512ExpertAnd384RoutePipeParity) {
  if (!HasCudaEnvironment(800)) GTEST_SKIP() << "Requires CUDA SM80+";
  using namespace contrib::gguf_quant;
  constexpr int experts = 512;
  constexpr int topk = 10;
  constexpr int hidden = 256;
  constexpr int intermediate = 192;  // multiple of 64 for IQ4_NL pipe
  const int gate_rb = static_cast<int>(GgmlRowBytes(kGgmlTypeIQ3_XXS, hidden));
  const int down_rb = static_cast<int>(GgmlRowBytes(kGgmlTypeIQ4_NL, intermediate));
  std::mt19937 rng(920512u);

  // Only populate a small subset of active experts with distinct weights; inactive experts stay zeroed so
  // any misrouting into an unselected expert is immediately caught.
  constexpr int kActiveExperts = 16;
  const int active_ids[kActiveExperts] = {0, 1, 2, 7, 15, 31, 63, 127, 128, 255, 256, 300, 384, 450, 500, 511};
  std::vector<uint8_t> gate(static_cast<size_t>(experts) * intermediate * gate_rb, 0);
  std::vector<uint8_t> up(static_cast<size_t>(experts) * intermediate * gate_rb, 0);
  std::vector<uint8_t> down(static_cast<size_t>(experts) * hidden * down_rb, 0);
  auto fill_expert = [&](std::vector<uint8_t>& bank, int exp, int rows_per_exp, int row_bytes, int blk_bytes,
                         float denom) {
    uint8_t* ptr = bank.data() + static_cast<size_t>(exp) * rows_per_exp * row_bytes;
    const size_t nbytes = static_cast<size_t>(rows_per_exp) * row_bytes;
    for (size_t i = 0; i < nbytes; ++i) ptr[i] = static_cast<uint8_t>(rng());
    for (size_t off = 0; off < nbytes; off += blk_bytes) {
      const MLFloat16 scale(static_cast<float>(128 + rng() % 256) / denom);
      ptr[off] = static_cast<uint8_t>(scale.val & 0xFFu);
      ptr[off + 1] = static_cast<uint8_t>(scale.val >> 8);
    }
  };
  std::unordered_map<int, std::vector<float>> gate_f, up_f, down_f;
  for (int e : active_ids) {
    fill_expert(gate, e, intermediate, gate_rb, 98, 262144.f);
    fill_expert(up, e, intermediate, gate_rb, 98, 262144.f);
    fill_expert(down, e, hidden, down_rb, 18, 65536.f);
    auto& gf = gate_f[e];
    auto& uf = up_f[e];
    auto& df = down_f[e];
    gf.resize(static_cast<size_t>(intermediate) * hidden);
    uf.resize(static_cast<size_t>(intermediate) * hidden);
    df.resize(static_cast<size_t>(hidden) * intermediate);
    for (int r = 0; r < intermediate; ++r) {
      ASSERT_TRUE(DequantizeGgufRowCpu(gate.data() + (static_cast<size_t>(e) * intermediate + r) * gate_rb,
                                       kGgmlTypeIQ3_XXS, hidden, gf.data() + static_cast<size_t>(r) * hidden));
      ASSERT_TRUE(DequantizeGgufRowCpu(up.data() + (static_cast<size_t>(e) * intermediate + r) * gate_rb,
                                       kGgmlTypeIQ3_XXS, hidden, uf.data() + static_cast<size_t>(r) * hidden));
    }
    for (int r = 0; r < hidden; ++r) {
      ASSERT_TRUE(DequantizeGgufRowCpu(down.data() + (static_cast<size_t>(e) * hidden + r) * down_rb,
                                       kGgmlTypeIQ4_NL, intermediate, df.data() + static_cast<size_t>(r) * intermediate));
    }
    for (auto& v : gf) v = BFloat16(v).ToFloat();
    for (auto& v : uf) v = BFloat16(v).ToFloat();
    for (auto& v : df) v = BFloat16(v).ToFloat();
  }

  // rows=32 -> 320 routes (within 384-route pipe + 512-route fused top-k),
  // rows=39 -> 390 routes (just above 384-route pipe cutoff -> prefill tile path).
  for (int rows : {32, 39}) {
    SCOPED_TRACE(testing::Message() << "rows=" << rows << " total_routes=" << (rows * topk));
    std::vector<BFloat16> input(static_cast<size_t>(rows) * hidden);
    for (auto& v : input) {
      v = BFloat16(static_cast<float>(static_cast<int>(rng() % 65) - 32) / 32.f);
    }
    std::vector<BFloat16> router_logits(static_cast<size_t>(rows) * experts, BFloat16(-12.f));
    std::vector<BFloat16> expected(static_cast<size_t>(rows) * hidden);
    std::vector<float> fc1_buf(intermediate), mixed(hidden);
    for (int r = 0; r < rows; ++r) {
      // Skew half the rows heavily onto active_ids[0..9] (building >8-route full+partial tiles) and rotate others.
      int chosen[topk];
      float logits[topk];
      for (int slot = 0; slot < topk; ++slot) {
        const int idx = (r < rows / 2) ? slot : ((r + slot) % kActiveExperts);
        chosen[slot] = active_ids[idx];
        logits[slot] = BFloat16(6.0f - 0.25f * static_cast<float>(slot)).ToFloat();
        router_logits[static_cast<size_t>(r) * experts + chosen[slot]] = BFloat16(logits[slot]);
      }
      // Match SoftmaxTopK512 renormalization over the 512 logits (inactive logits at -12 contribute ~0).
      float max_l = logits[0];
      double sum_all = static_cast<double>(experts - topk) * std::exp(static_cast<double>(-12.f - max_l));
      for (int slot = 0; slot < topk; ++slot) sum_all += std::exp(static_cast<double>(logits[slot] - max_l));
      double topk_sum = 0.0;
      float w_norm[topk];
      for (int slot = 0; slot < topk; ++slot) {
        w_norm[slot] = static_cast<float>(std::exp(static_cast<double>(logits[slot] - max_l)) / sum_all);
        topk_sum += w_norm[slot];
      }
      for (int slot = 0; slot < topk; ++slot) w_norm[slot] = static_cast<float>(w_norm[slot] / topk_sum);

      std::fill(mixed.begin(), mixed.end(), 0.f);
      for (int slot = 0; slot < topk; ++slot) {
        const int exp = chosen[slot];
        const auto& gf = gate_f.at(exp);
        const auto& uf = up_f.at(exp);
        const auto& df = down_f.at(exp);
        for (int ch = 0; ch < intermediate; ++ch) {
          double sg = 0.0, su = 0.0;
          for (int k = 0; k < hidden; ++k) {
            const double x = static_cast<double>(input[static_cast<size_t>(r) * hidden + k].ToFloat());
            sg += x * gf[static_cast<size_t>(ch) * hidden + k];
            su += x * uf[static_cast<size_t>(ch) * hidden + k];
          }
          const float g_val = BFloat16(static_cast<float>(sg)).ToFloat();
          const float u_val = BFloat16(static_cast<float>(su)).ToFloat();
          const float silu = g_val / (1.0f + std::exp(-g_val));
          fc1_buf[ch] = BFloat16(u_val * silu).ToFloat();
        }
        for (int ch = 0; ch < hidden; ++ch) {
          double sum = 0.0;
          for (int k = 0; k < intermediate; ++k) {
            sum += static_cast<double>(fc1_buf[k]) * df[static_cast<size_t>(ch) * intermediate + k];
          }
          const float fc2 = BFloat16(static_cast<float>(sum)).ToFloat();
          mixed[ch] = std::fma(w_norm[slot], fc2, mixed[ch]);
        }
      }
      for (int ch = 0; ch < hidden; ++ch) {
        expected[static_cast<size_t>(r) * hidden + ch] = BFloat16(mixed[ch]);
      }
    }

    OpTester test("MoEPacked", 1, kMSDomain);
    test.AddAttribute("k", static_cast<int64_t>(topk));
    test.AddAttribute("activation_type", std::string("swiglu"));
    test.AddAttribute("normalize_routing_weights", int64_t{1});
    test.AddAttribute("gate_type", static_cast<int64_t>(kGgmlTypeIQ3_XXS));
    test.AddAttribute("up_type", static_cast<int64_t>(kGgmlTypeIQ3_XXS));
    test.AddAttribute("down_type", static_cast<int64_t>(kGgmlTypeIQ4_NL));
    test.AddInput<BFloat16>("input", {rows, hidden}, input);
    test.AddInput<BFloat16>("router_probs", {rows, experts}, router_logits);
    test.AddInput<uint8_t>("gate", {experts, intermediate, gate_rb}, gate, true);
    test.AddInput<uint8_t>("up", {experts, intermediate, gate_rb}, up, true);
    test.AddInput<uint8_t>("down", {experts, hidden, down_rb}, down, true);
    test.AddOutput<BFloat16>("output", {rows, hidden}, expected);
    RunMoeCuda(test, 3e-2f, 3e-2f);
  }
}

void VerifyBf16SwigluParity(const BFloat16* actual, const std::vector<BFloat16>& expected) {
  const auto ordered_bits = [](BFloat16 value) {
    return (value.val & 0x8000) ? 0x8000 - (value.val & 0x7fff) : 0x8000 + value.val;
  };
  size_t mismatches = 0;
  for (size_t i = 0; i < expected.size(); ++i) {
    const float got = actual[i].ToFloat();
    const float exp = expected[i].ToFloat();
    ASSERT_TRUE(std::isfinite(got)) << "element " << i;
    const int ulps = std::abs(ordered_bits(actual[i]) - ordered_bits(expected[i]));
    const float abs_diff = std::abs(got - exp);
    ASSERT_TRUE(ulps <= 3 || abs_diff <= 2e-3f) << "element " << i << " actual=" << got << " expected=" << exp
                                                << " ulps=" << ulps;
    mismatches += (ulps != 0);
  }
  EXPECT_LE(mismatches, std::max<size_t>(4, expected.size() / 100));
}

void RunIqSwigluPrefillCase(int ggml_type, int block_bytes, int rows, int experts, int topk,
                            bool partial_offload, bool unaligned_weights,
                            std::vector<BFloat16>& out_actual) {
  out_actual.clear();
  constexpr int hidden = 768;  // > 512 => multiple K chunks (512 + 256)
  constexpr int intermediate = 256;
  const int gate_row_bytes = (hidden / 256) * block_bytes;
  const int down_row_bytes = (intermediate / 256) * block_bytes;

  std::mt19937 rng(91000u + static_cast<uint32_t>(ggml_type * 97 + rows * 7));
  auto fill_bank = [&](int out_rows, int row_bytes) {
    const float scale_denom = (ggml_type == 23) ? 16777216.f : 1048576.f;
    std::vector<uint8_t> bank(static_cast<size_t>(experts) * out_rows * row_bytes);
    for (auto& b : bank) b = static_cast<uint8_t>(rng());
    for (size_t blk = 0; blk < bank.size(); blk += static_cast<size_t>(block_bytes)) {
      const MLFloat16 scale(static_cast<float>(128 + (rng() % 512)) / scale_denom);
      bank[blk + 0] = static_cast<uint8_t>(scale.val);
      bank[blk + 1] = static_cast<uint8_t>(scale.val >> 8);
    }
    return bank;
  };
  const auto gate = fill_bank(intermediate, gate_row_bytes);
  const auto up = fill_bank(intermediate, gate_row_bytes);
  const auto down = fill_bank(hidden, down_row_bytes);

  std::vector<BFloat16> input(static_cast<size_t>(rows) * hidden);
  for (auto& v : input) {
    v = BFloat16(static_cast<float>(static_cast<int>(rng() % 129) - 64) / 64.f);
  }

  std::vector<float> gate_f(static_cast<size_t>(experts) * intermediate * hidden);
  std::vector<float> up_f(static_cast<size_t>(experts) * intermediate * hidden);
  std::vector<float> down_f(static_cast<size_t>(experts) * hidden * intermediate);
  for (int r = 0; r < experts * intermediate; ++r) {
    ASSERT_TRUE(contrib::gguf_quant::DequantizeGgufRowCpu(
        gate.data() + static_cast<size_t>(r) * gate_row_bytes, ggml_type, hidden, gate_f.data() + static_cast<size_t>(r) * hidden));
    ASSERT_TRUE(contrib::gguf_quant::DequantizeGgufRowCpu(
        up.data() + static_cast<size_t>(r) * gate_row_bytes, ggml_type, hidden, up_f.data() + static_cast<size_t>(r) * hidden));
  }
  for (int r = 0; r < experts * hidden; ++r) {
    ASSERT_TRUE(contrib::gguf_quant::DequantizeGgufRowCpu(
        down.data() + static_cast<size_t>(r) * down_row_bytes, ggml_type, intermediate,
        down_f.data() + static_cast<size_t>(r) * intermediate));
  }
  for (auto& v : gate_f) v = BFloat16(v).ToFloat();
  for (auto& v : up_f) v = BFloat16(v).ToFloat();
  for (auto& v : down_f) v = BFloat16(v).ToFloat();

  const float s0 = BFloat16(2.0f).ToFloat();
  const float s1 = BFloat16(1.0f).ToFloat();
  const float p1 = std::exp(s1 - s0);
  const float soft_w0 = 1.0f / (1.0f + p1);
  const float soft_w1 = p1 / (1.0f + p1);

  std::vector<int32_t> indices(static_cast<size_t>(rows) * topk);
  std::vector<float> weights(static_cast<size_t>(rows) * topk);
  std::vector<BFloat16> softmax_logits;
  if (partial_offload) {
    softmax_logits.assign(static_cast<size_t>(rows) * experts, BFloat16(-64.0f));
  }
  for (int row = 0; row < rows; ++row) {
    for (int rank = 0; rank < topk; ++rank) {
      const int expert = (row + rank) % experts;
      indices[row * topk + rank] = expert;
      if (partial_offload) {
        softmax_logits[static_cast<size_t>(row) * experts + expert] = BFloat16(rank == 0 ? 2.0f : 1.0f);
        weights[row * topk + rank] = (rank == 0) ? soft_w0 : soft_w1;
      } else {
        weights[row * topk + rank] = BFloat16(rank == 0 ? 0.625f : 0.375f).ToFloat();
      }
    }
  }

  // Compute expert outputs once per unique (row_pattern, expert), or directly per (row, rank).
  std::vector<BFloat16> expected(static_cast<size_t>(rows) * hidden);
  std::vector<float> act(intermediate), mixed(hidden);
  for (int row = 0; row < rows; ++row) {
    std::fill(mixed.begin(), mixed.end(), 0.f);
    for (int rank = 0; rank < topk; ++rank) {
      const int expert = indices[row * topk + rank];
      const float rw = weights[row * topk + rank];
      for (int ch = 0; ch < intermediate; ++ch) {
        const float* gw = gate_f.data() + static_cast<size_t>(expert * intermediate + ch) * hidden;
        const float* uw = up_f.data() + static_cast<size_t>(expert * intermediate + ch) * hidden;
        double gsum = 0.0, usum = 0.0;
        for (int k = 0; k < hidden; ++k) {
          const double xv = static_cast<double>(input[static_cast<size_t>(row) * hidden + k].ToFloat());
          gsum += xv * gw[k];
          usum += xv * uw[k];
        }
        const float gv = BFloat16(static_cast<float>(gsum)).ToFloat();
        const float uv = BFloat16(static_cast<float>(usum)).ToFloat();
        const float silu = gv / (1.0f + std::exp(-gv));
        act[ch] = BFloat16(silu * uv).ToFloat();
      }
      for (int col = 0; col < hidden; ++col) {
        const float* dw = down_f.data() + static_cast<size_t>(expert * hidden + col) * intermediate;
        double dsum = 0.0;
        for (int k = 0; k < intermediate; ++k) {
          dsum += static_cast<double>(act[k]) * dw[k];
        }
        const float fc2 = BFloat16(static_cast<float>(dsum)).ToFloat();
        mixed[col] = std::fma(rw, fc2, mixed[col]);
      }
    }
    for (int col = 0; col < hidden; ++col) {
      expected[static_cast<size_t>(row) * hidden + col] = BFloat16(mixed[col]);
    }
  }

  const auto routing = MakeFullRoutingInputs<BFloat16>(rows, experts, topk, indices, weights);

  if (!unaligned_weights) {
    OpTester test("MoEPacked", 1, kMSDomain);
    test.AddAttribute("k", static_cast<int64_t>(topk));
    test.AddAttribute("activation_type", std::string("swiglu"));
    test.AddAttribute("normalize_routing_weights", int64_t{partial_offload ? 1 : 0});
    test.AddAttribute("gate_type", static_cast<int64_t>(ggml_type));
    test.AddAttribute("up_type", static_cast<int64_t>(ggml_type));
    test.AddAttribute("down_type", static_cast<int64_t>(ggml_type));
    test.AddInput<BFloat16>("input", {rows, hidden}, input);
    test.AddInput<BFloat16>("router_probs", {rows, experts}, partial_offload ? softmax_logits : routing.scores);
    test.AddInput<uint8_t>("gate", {experts, intermediate, gate_row_bytes}, gate, true);
    test.AddInput<uint8_t>("up", {experts, intermediate, gate_row_bytes}, up, true);
    test.AddInput<uint8_t>("down", {experts, hidden, down_row_bytes}, down, true);
    if (!partial_offload) {
      test.AddInput<BFloat16>("router_weights", {rows, experts}, routing.weights);
    }
    test.AddOutput<BFloat16>("output", {rows, hidden}, expected);
    test.SetCustomOutputVerifier([&](const std::vector<OrtValue>& fetches, const std::string&) {
      ASSERT_EQ(fetches.size(), 1u);
      const auto actual = fetches[0].Get<Tensor>().DataAsSpan<BFloat16>();
      ASSERT_EQ(actual.size(), expected.size());
      VerifyBf16SwigluParity(actual.data(), expected);
    });

    SessionOptions so;
    if (partial_offload) {
      const uint64_t slot_bytes =
          static_cast<uint64_t>(2 * intermediate * gate_row_bytes + hidden * down_row_bytes);
      const uint64_t budget_for_half_experts = 4096ULL + static_cast<uint64_t>(experts / 2) * slot_bytes;
      ASSERT_TRUE(so.config_options.AddConfigEntry("session.moe.offload.mode", "required").IsOK());
      ASSERT_TRUE(so.config_options.AddConfigEntry("session.moe.offload.placement", "static").IsOK());
      ASSERT_TRUE(so.config_options
                      .AddConfigEntry("session.moe.offload.device_expert_bytes",
                                      std::to_string(budget_for_half_experts).c_str())
                      .IsOK());
    }
    std::vector<std::unique_ptr<IExecutionProvider>> providers;
    providers.push_back(DefaultCudaExecutionProvider());
    test.Run(so, OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &providers);
    ASSERT_FALSE(test.GetFetches().empty());
    const auto actual = test.GetFetches()[0].Get<Tensor>().DataAsSpan<BFloat16>();
    out_actual.assign(actual.begin(), actual.end());
    return;
  }

  // Unaligned (+1 byte offset) device weight buffers to exercise the fallback decoder path.
  std::unordered_map<std::string, int> domain_to_version{{kOnnxDomain, 14}, {kMSDomain, 1}};
  Model model("moe_packed_unaligned_test", false, ModelMetaData(), PathString(), IOnnxRuntimeOpSchemaRegistryList(),
              domain_to_version, {}, DefaultLoggingManager().DefaultLogger());
  Graph& graph = model.MainGraph();

  ONNX_NAMESPACE::TypeProto bf16_t, u8_t;
  bf16_t.mutable_tensor_type()->set_elem_type(ONNX_NAMESPACE::TensorProto_DataType_BFLOAT16);
  u8_t.mutable_tensor_type()->set_elem_type(ONNX_NAMESPACE::TensorProto_DataType_UINT8);

  std::vector<NodeArg*> in_args = {
      &graph.GetOrCreateNodeArg("input", &bf16_t),
      &graph.GetOrCreateNodeArg("router_probs", &bf16_t),
      &graph.GetOrCreateNodeArg("gate", &u8_t),
      &graph.GetOrCreateNodeArg("up", &u8_t),
      &graph.GetOrCreateNodeArg("down", &u8_t),
      &graph.GetOrCreateNodeArg("router_weights", &bf16_t),
  };
  std::vector<NodeArg*> out_args = {&graph.GetOrCreateNodeArg("output", &bf16_t)};
  NodeAttributes attrs = {
      {"k", utils::MakeAttribute("k", static_cast<int64_t>(topk))},
      {"activation_type", utils::MakeAttribute("activation_type", std::string("swiglu"))},
      {"normalize_routing_weights", utils::MakeAttribute("normalize_routing_weights", int64_t{0})},
      {"gate_type", utils::MakeAttribute("gate_type", static_cast<int64_t>(ggml_type))},
      {"up_type", utils::MakeAttribute("up_type", static_cast<int64_t>(ggml_type))},
      {"down_type", utils::MakeAttribute("down_type", static_cast<int64_t>(ggml_type))},
  };
  graph.AddNode("moe", "MoEPacked", "", in_args, out_args, &attrs, kMSDomain);
  ASSERT_TRUE(graph.Resolve().IsOK());

  std::string serialized;
  model.ToProto().SerializeToString(&serialized);
  SessionOptions so;
  InferenceSession session(so, GetEnvironment());
  auto cuda_ep = DefaultCudaExecutionProvider();
  ASSERT_NE(cuda_ep, nullptr);
  IExecutionProvider* ep_ptr = cuda_ep.get();
  ASSERT_TRUE(session.RegisterExecutionProvider(std::move(cuda_ep)).IsOK());
  const auto preferred_allocators = ep_ptr->CreatePreferredAllocators();
  const OrtMemoryInfo* gpu_mem_ptr = nullptr;
  for (const auto& alloc : preferred_allocators) {
    if (alloc->Info().device.Type() == OrtDevice::GPU && alloc->Info().mem_type == OrtMemTypeDefault) {
      gpu_mem_ptr = &alloc->Info();
      break;
    }
  }
  ASSERT_NE(gpu_mem_ptr, nullptr);
  const OrtMemoryInfo cuda_mem = *gpu_mem_ptr;
  ASSERT_TRUE(session.Load(serialized.data(), static_cast<int>(serialized.size())).IsOK());
  ASSERT_TRUE(session.Initialize().IsOK());

  struct CudaBuffer {
    uint8_t* ptr = nullptr;
    ~CudaBuffer() {
      if (ptr) cudaFree(ptr);
    }
  };
  auto make_unaligned_u8 = [&](const std::vector<uint8_t>& host_vec, const TensorShape& shape, CudaBuffer& buf) {
    ORT_ENFORCE(cudaMalloc(reinterpret_cast<void**>(&buf.ptr), host_vec.size() + 16) == cudaSuccess);
    ORT_ENFORCE(cudaMemcpy(buf.ptr + 1, host_vec.data(), host_vec.size(), cudaMemcpyHostToDevice) == cudaSuccess);
    OrtValue val;
    Tensor::InitOrtValue(DataTypeImpl::GetType<uint8_t>(), shape, buf.ptr + 1, cuda_mem, val);
    return val;
  };
  auto make_cpu_bf16 = [&](std::vector<BFloat16>& vec, const TensorShape& shape) {
    auto cpu_alloc = TestCPUExecutionProvider()->CreatePreferredAllocators()[0];
    OrtValue val;
    Tensor::InitOrtValue(DataTypeImpl::GetType<BFloat16>(), shape, vec.data(), cpu_alloc->Info(), val);
    return val;
  };

  CudaBuffer gate_buf, up_buf, down_buf;
  auto probs_copy = routing.scores;
  auto weights_copy = routing.weights;
  NameMLValMap feeds{
      {"input", make_cpu_bf16(input, {rows, hidden})},
      {"router_probs", make_cpu_bf16(probs_copy, {rows, experts})},
      {"gate", make_unaligned_u8(gate, {experts, intermediate, gate_row_bytes}, gate_buf)},
      {"up", make_unaligned_u8(up, {experts, intermediate, gate_row_bytes}, up_buf)},
      {"down", make_unaligned_u8(down, {experts, hidden, down_row_bytes}, down_buf)},
      {"router_weights", make_cpu_bf16(weights_copy, {rows, experts})},
  };
  const std::vector<std::string> output_names = {"output"};
  std::vector<OrtValue> fetches;
  ASSERT_TRUE(session.Run(RunOptions{}, feeds, output_names, &fetches).IsOK());
  ASSERT_EQ(fetches.size(), 1u);
  const auto actual = fetches[0].Get<Tensor>().DataAsSpan<BFloat16>();
  ASSERT_EQ(actual.size(), expected.size());
  VerifyBf16SwigluParity(actual.data(), expected);
  out_actual.assign(actual.begin(), actual.end());
}

TEST(MoEPackedRoutingTest, AlignedAndUnalignedIqPrefillDecodersMatchCpuReference) {
  if (!HasCudaEnvironment(800)) GTEST_SKIP() << "Requires CUDA SM80+";
  struct IqCase {
    int ggml_type;
    int block_bytes;
    const char* name;
  };
  const IqCase formats[] = {
      {18, 98, "IQ3_XXS"},
      {23, 136, "IQ4_XS"},
      {22, 82, "IQ2_S"},
  };
  for (const auto& fmt : formats) {
    SCOPED_TRACE(fmt.name);
    // All-GPU prefill (>128 routes: 73 * 2 = 146 routes => 73 routes/expert = full 64-route tile + partial 9-route tile),
    // exercising both aligned fast-path decoder and +1-byte unaligned fallback across multiple K chunks (hidden = 768).
    std::vector<BFloat16> aligned_out, unaligned_out, offload_out;
    RunIqSwigluPrefillCase(fmt.ggml_type, fmt.block_bytes, /*rows=*/73, /*experts=*/2,
                           /*topk=*/2, /*partial_offload=*/false, /*unaligned_weights=*/false, aligned_out);
    RunIqSwigluPrefillCase(fmt.ggml_type, fmt.block_bytes, /*rows=*/73, /*experts=*/2,
                           /*topk=*/2, /*partial_offload=*/false, /*unaligned_weights=*/true, unaligned_out);
    ASSERT_EQ(aligned_out.size(), unaligned_out.size());
    ASSERT_FALSE(aligned_out.empty());
    for (size_t i = 0; i < aligned_out.size(); ++i) {
      ASSERT_EQ(aligned_out[i].val, unaligned_out[i].val) << "aligned vs unaligned mismatch at " << i;
    }

    // Partially resident LaunchMoEPackedGroupTilesCuda (>=2048 routes: 1040 * 2 = 2080 routes across 8 experts =>
    // 260 = 4 * 64 + 4 routes/expert, 4 resident + 4 cold streaming experts).
    RunIqSwigluPrefillCase(fmt.ggml_type, fmt.block_bytes, /*rows=*/1040, /*experts=*/8,
                           /*topk=*/2, /*partial_offload=*/true, /*unaligned_weights=*/false, offload_out);
    ASSERT_FALSE(offload_out.empty());
  }
}

TEST(MoEPackedRoutingTest, AsyncWavePrefillDemandFilteredStagingAndExactHitCounters) {
  if (!HasCudaEnvironment(800)) GTEST_SKIP() << "Requires CUDA SM80+";
  constexpr int kRows = 1040;
  constexpr int kExperts = 8;
  constexpr int kTopK = 2;
  constexpr int kHidden = 256;
  constexpr int kInter = 256;
  constexpr int kGgmlType = 23;  // IQ4_XS
  constexpr int kBlockBytes = 136;

  std::mt19937 rng(77123u);
  auto fill_bank = [&](int out_rows) {
    std::vector<uint8_t> bank(static_cast<size_t>(kExperts) * out_rows * kBlockBytes);
    for (auto& b : bank) b = static_cast<uint8_t>(rng());
    for (size_t blk = 0; blk < bank.size(); blk += kBlockBytes) {
      const MLFloat16 scale(static_cast<float>(128 + (rng() % 512)) / 16777216.f);
      bank[blk + 0] = static_cast<uint8_t>(scale.val);
      bank[blk + 1] = static_cast<uint8_t>(scale.val >> 8);
    }
    return bank;
  };
  const auto gate = fill_bank(kInter);
  const auto up = fill_bank(kInter);
  const auto down = fill_bank(kHidden);

  std::vector<BFloat16> input(static_cast<size_t>(kRows) * kHidden);
  for (auto& v : input) v = BFloat16(static_cast<float>(static_cast<int>(rng() % 129) - 64) / 64.f);

  std::vector<float> gate_f(static_cast<size_t>(kExperts) * kInter * kHidden);
  std::vector<float> up_f(static_cast<size_t>(kExperts) * kInter * kHidden);
  std::vector<float> down_f(static_cast<size_t>(kExperts) * kHidden * kInter);
  for (int r = 0; r < kExperts * kInter; ++r) {
    ASSERT_TRUE(contrib::gguf_quant::DequantizeGgufRowCpu(
        gate.data() + static_cast<size_t>(r) * kBlockBytes, kGgmlType, kHidden, gate_f.data() + static_cast<size_t>(r) * kHidden));
    ASSERT_TRUE(contrib::gguf_quant::DequantizeGgufRowCpu(
        up.data() + static_cast<size_t>(r) * kBlockBytes, kGgmlType, kHidden, up_f.data() + static_cast<size_t>(r) * kHidden));
  }
  for (int r = 0; r < kExperts * kHidden; ++r) {
    ASSERT_TRUE(contrib::gguf_quant::DequantizeGgufRowCpu(
        down.data() + static_cast<size_t>(r) * kBlockBytes, kGgmlType, kInter, down_f.data() + static_cast<size_t>(r) * kInter));
  }
  for (auto& v : gate_f) v = BFloat16(v).ToFloat();
  for (auto& v : up_f) v = BFloat16(v).ToFloat();
  for (auto& v : down_f) v = BFloat16(v).ToFloat();

  const float s0 = BFloat16(2.0f).ToFloat();
  const float s1 = BFloat16(1.0f).ToFloat();
  const float p1 = std::exp(s1 - s0);
  const float w0 = 1.0f / (1.0f + p1);
  const float w1 = p1 / (1.0f + p1);

  ScopedEnvironmentVariables scoped_env{EnvVarMap{{"ORT_QMOE_SHARED_RESIDENT_LOG", "1"}}};

  // Admit exactly 4 of 8 experts (experts 0..3 resident; experts 4..7 cold).
  for (bool route_cold_only : {false, true}) {
    SCOPED_TRACE(route_cold_only ? "cold_only" : "resident_only");
    std::vector<BFloat16> logits(static_cast<size_t>(kRows) * kExperts, BFloat16(-64.0f));
    std::vector<BFloat16> expected(static_cast<size_t>(kRows) * kHidden);
    std::vector<float> act(kInter), mixed(kHidden);

    for (int row = 0; row < kRows; ++row) {
      std::fill(mixed.begin(), mixed.end(), 0.f);
      for (int rank = 0; rank < kTopK; ++rank) {
        const int expert = route_cold_only ? (4 + rank) : rank;
        logits[static_cast<size_t>(row) * kExperts + expert] = BFloat16(rank == 0 ? 2.0f : 1.0f);
        const float rw = (rank == 0) ? w0 : w1;
        for (int ch = 0; ch < kInter; ++ch) {
          const float* gw = gate_f.data() + static_cast<size_t>(expert * kInter + ch) * kHidden;
          const float* uw = up_f.data() + static_cast<size_t>(expert * kInter + ch) * kHidden;
          double gsum = 0.0, usum = 0.0;
          for (int k = 0; k < kHidden; ++k) {
            const double xv = static_cast<double>(input[static_cast<size_t>(row) * kHidden + k].ToFloat());
            gsum += xv * gw[k];
            usum += xv * uw[k];
          }
          const float gv = BFloat16(static_cast<float>(gsum)).ToFloat();
          const float uv = BFloat16(static_cast<float>(usum)).ToFloat();
          act[ch] = BFloat16((gv / (1.0f + std::exp(-gv))) * uv).ToFloat();
        }
        for (int col = 0; col < kHidden; ++col) {
          const float* dw = down_f.data() + static_cast<size_t>(expert * kHidden + col) * kInter;
          double dsum = 0.0;
          for (int k = 0; k < kInter; ++k) dsum += static_cast<double>(act[k]) * dw[k];
          mixed[col] = std::fma(rw, BFloat16(static_cast<float>(dsum)).ToFloat(), mixed[col]);
        }
      }
      for (int col = 0; col < kHidden; ++col) {
        expected[static_cast<size_t>(row) * kHidden + col] = BFloat16(mixed[col]);
      }
    }

    testing::internal::CaptureStderr();
    {
      OpTester test("MoEPacked", 1, kMSDomain);
      test.AddAttribute("k", int64_t{kTopK});
      test.AddAttribute("activation_type", std::string("swiglu"));
      test.AddAttribute("normalize_routing_weights", int64_t{1});
      test.AddAttribute("gate_type", int64_t{kGgmlType});
      test.AddAttribute("up_type", int64_t{kGgmlType});
      test.AddAttribute("down_type", int64_t{kGgmlType});
      test.AddInput<BFloat16>("input", {kRows, kHidden}, input);
      test.AddInput<BFloat16>("router_probs", {kRows, kExperts}, logits);
      test.AddInput<uint8_t>("gate", {kExperts, kInter, kBlockBytes}, gate, true);
      test.AddInput<uint8_t>("up", {kExperts, kInter, kBlockBytes}, up, true);
      test.AddInput<uint8_t>("down", {kExperts, kHidden, kBlockBytes}, down, true);
      test.AddOutput<BFloat16>("output", {kRows, kHidden}, expected);
      test.SetCustomOutputVerifier([&](const std::vector<OrtValue>& fetches, const std::string&) {
        ASSERT_EQ(fetches.size(), 1u);
        const auto actual = fetches[0].Get<Tensor>().DataAsSpan<BFloat16>();
        ASSERT_EQ(actual.size(), expected.size());
        VerifyBf16SwigluParity(actual.data(), expected);
      });

      SessionOptions so;
      const uint64_t slot_bytes = static_cast<uint64_t>(3 * kInter * kBlockBytes);
      const uint64_t budget_for_four_experts = 4096ULL + 4ULL * slot_bytes;
      ASSERT_TRUE(so.config_options.AddConfigEntry("session.moe.offload.mode", "required").IsOK());
      ASSERT_TRUE(so.config_options.AddConfigEntry("session.moe.offload.placement", "static").IsOK());
      ASSERT_TRUE(so.config_options
                      .AddConfigEntry("session.moe.offload.device_expert_bytes",
                                      std::to_string(budget_for_four_experts).c_str())
                      .IsOK());
      std::vector<std::unique_ptr<IExecutionProvider>> providers;
      providers.push_back(DefaultCudaExecutionProvider());
      test.Run(so, OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &providers);
      ASSERT_FALSE(test.GetFetches().empty());
    }
    const std::string log = testing::internal::GetCapturedStderr();
    if (!route_cold_only) {
      // [21.2] & [21.3]: 2080 routes all hitting resident experts must stage 0 cold experts, 0 waves, and record 100% hits.
      EXPECT_NE(log.find("resident_phase layer=0 phase=0 hit_routes=2080 routes=2080"), std::string::npos) << log;
      EXPECT_NE(log.find("QMoEOffload stream layer=0 tiles=1 experts=0 routes=0 cpu_routes=0 waves=0"), std::string::npos)
          << log;
    } else {
      // [21.2] & [21.3]: 2080 routes hitting only 2 of 4 cold experts must stage only 2 cold experts (not all 4)
      // and record 0 resident hits (not a 50% uniform estimate) + 2080 stream routes.
      EXPECT_NE(log.find("resident_phase layer=0 phase=0 hit_routes=0 routes=2080"), std::string::npos) << log;
      EXPECT_NE(log.find("QMoEOffload stream layer=0 tiles=1 experts=2 routes=2080 cpu_routes=0 waves=1"), std::string::npos)
          << log;
    }
  }
}

TEST(MoEPackedRoutingTest, TwoGpuPeerScalesAndRepeatRequestParity) {
  int device_count = 0;
  if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count < 2) {
    GTEST_SKIP() << "Requires at least 2 visible CUDA devices.";
  }
  cudaDeviceProp prop0{}, prop1{};
  if (cudaGetDeviceProperties(&prop0, 0) != cudaSuccess || cudaGetDeviceProperties(&prop1, 1) != cudaSuccess ||
      prop0.major < 8 || prop1.major < 8) {
    GTEST_SKIP() << "Requires SM80+ on both primary (device 0) and peer (device 1) CUDA devices.";
  }

  constexpr int kExperts = 16;
  constexpr int kHidden = 256;
  constexpr int kInter = 256;
  constexpr int kBlockBytes = 136;
  constexpr int kGgmlType = 23;  // IQ4_XS
  const uint64_t slot_bytes = static_cast<uint64_t>(3 * kInter * kBlockBytes);
  struct StderrCapture {
    std::string& output;
    bool active{true};
    explicit StderrCapture(std::string& captured) : output(captured) {
      testing::internal::CaptureStderr();
    }
    void Finish() {
      if (!active) return;
      output = testing::internal::GetCapturedStderr();
      active = false;
    }
    ~StderrCapture() { Finish(); }
  };

  for (const bool scale_gate : {true, false}) {
    SCOPED_TRACE(scale_gate ? "gate_only_scale" : "down_only_scale");
    ScopedEnvironmentVariables scoped_env{EnvVarMap{{"ORT_QMOE_SHARED_RESIDENT_LOG", "1"}}};
    std::string log;
    StderrCapture capture(log);
    std::mt19937 rng(scale_gate ? 98123u : 98124u);
    auto fill_bank = [&](int out_rows) {
      std::vector<uint8_t> bank(static_cast<size_t>(kExperts) * out_rows * kBlockBytes);
      for (auto& b : bank) b = static_cast<uint8_t>(rng());
      for (size_t block = 0; block < bank.size(); block += kBlockBytes) {
        const MLFloat16 scale(static_cast<float>(128 + (rng() % 512)) / 16777216.f);
        bank[block] = static_cast<uint8_t>(scale.val);
        bank[block + 1] = static_cast<uint8_t>(scale.val >> 8);
      }
      return bank;
    };
    const auto gate = fill_bank(kInter);
    const auto up = fill_bank(kInter);
    const auto down = fill_bank(kHidden);

    std::vector<float> scales(kExperts);
    for (int e = 0; e < kExperts; ++e) {
      scales[static_cast<size_t>(e)] = 0.5f + 0.125f * ((e * 7) % kExperts);
    }

    std::unordered_map<std::string, int> domain_to_version{{kOnnxDomain, 14}, {kMSDomain, 1}};
    Model model("moe_packed_peer_scale_test", false, ModelMetaData(), PathString(),
                IOnnxRuntimeOpSchemaRegistryList(), domain_to_version, {}, DefaultLoggingManager().DefaultLogger());
    Graph& graph = model.MainGraph();
    ONNX_NAMESPACE::TypeProto bf16_t, u8_t, f32_t;
    bf16_t.mutable_tensor_type()->set_elem_type(ONNX_NAMESPACE::TensorProto_DataType_BFLOAT16);
    u8_t.mutable_tensor_type()->set_elem_type(ONNX_NAMESPACE::TensorProto_DataType_UINT8);
    f32_t.mutable_tensor_type()->set_elem_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT);
    std::vector<NodeArg*> inputs = {
        &graph.GetOrCreateNodeArg("input", &bf16_t),
        &graph.GetOrCreateNodeArg("router_probs", &bf16_t),
        &graph.GetOrCreateNodeArg("gate", &u8_t),
        &graph.GetOrCreateNodeArg("up", &u8_t),
        &graph.GetOrCreateNodeArg("down", &u8_t),
        &graph.GetOrCreateNodeArg("", nullptr),
    };
    if (scale_gate) {
      inputs.push_back(&graph.GetOrCreateNodeArg("gate_up_scales", &f32_t));
    } else {
      inputs.push_back(&graph.GetOrCreateNodeArg("", nullptr));
      inputs.push_back(&graph.GetOrCreateNodeArg("down_scales", &f32_t));
    }
    std::vector<NodeArg*> outputs = {&graph.GetOrCreateNodeArg("output", &bf16_t)};
    NodeAttributes attrs = {
        {"k", utils::MakeAttribute("k", int64_t{1})},
        {"activation_type", utils::MakeAttribute("activation_type", std::string("swiglu"))},
        {"normalize_routing_weights", utils::MakeAttribute("normalize_routing_weights", int64_t{1})},
        {"gate_type", utils::MakeAttribute("gate_type", static_cast<int64_t>(kGgmlType))},
        {"up_type", utils::MakeAttribute("up_type", static_cast<int64_t>(kGgmlType))},
        {"down_type", utils::MakeAttribute("down_type", static_cast<int64_t>(kGgmlType))},
    };
    graph.AddNode("moe", "MoEPacked", "", inputs, outputs, &attrs, kMSDomain);

    auto add_initializer = [&](const char* name, ONNX_NAMESPACE::TensorProto_DataType type,
                               std::initializer_list<int64_t> dims, const void* data, size_t bytes) {
      ONNX_NAMESPACE::TensorProto tensor;
      tensor.set_name(name);
      tensor.set_data_type(type);
      for (int64_t dim : dims) tensor.add_dims(dim);
      tensor.set_raw_data(data, bytes);
      graph.AddInitializedTensor(tensor);
    };
    add_initializer("gate", ONNX_NAMESPACE::TensorProto_DataType_UINT8,
                    {kExperts, kInter, kBlockBytes}, gate.data(), gate.size());
    add_initializer("up", ONNX_NAMESPACE::TensorProto_DataType_UINT8,
                    {kExperts, kInter, kBlockBytes}, up.data(), up.size());
    add_initializer("down", ONNX_NAMESPACE::TensorProto_DataType_UINT8,
                    {kExperts, kHidden, kBlockBytes}, down.data(), down.size());
    add_initializer(scale_gate ? "gate_up_scales" : "down_scales",
                    ONNX_NAMESPACE::TensorProto_DataType_FLOAT, {kExperts}, scales.data(),
                    scales.size() * sizeof(float));
    ASSERT_TRUE(graph.Resolve().IsOK());

    std::string serialized;
    ASSERT_TRUE(model.ToProto().SerializeToString(&serialized));
    auto make_session = [&](bool with_peer) {
      SessionOptions options;
      ORT_ENFORCE(options.config_options.AddConfigEntry("session.moe.offload.mode", "required").IsOK());
      ORT_ENFORCE(options.config_options.AddConfigEntry("session.moe.offload.cpu_execution", "enabled").IsOK());
      ORT_ENFORCE(options.config_options.AddConfigEntry(
                                            "session.moe.offload.placement", with_peer ? "static" : "adaptive")
                      .IsOK());
      const auto primary_budget = std::to_string(4096ULL + 4ULL * slot_bytes);
      ORT_ENFORCE(options.config_options.AddConfigEntry(
                                            "session.moe.offload.device_expert_bytes", primary_budget.c_str())
                      .IsOK());
      if (with_peer) {
        const auto peer_budget = std::to_string(4096ULL + 2ULL * slot_bytes);
        ORT_ENFORCE(options.config_options.AddConfigEntry("session.moe.offload.peer_device_ids", "1").IsOK());
        ORT_ENFORCE(options.config_options.AddConfigEntry(
                                              "session.moe.offload.peer_device_expert_bytes", peer_budget.c_str())
                        .IsOK());
        ORT_ENFORCE(options.config_options.AddConfigEntry("session.moe.offload.peer_reserve_device_bytes", "0").IsOK());
      }
      auto session = std::make_unique<InferenceSession>(options, GetEnvironment());
      auto cuda_ep = DefaultCudaExecutionProvider();
      ORT_ENFORCE(cuda_ep != nullptr);
      ORT_ENFORCE(session->RegisterExecutionProvider(std::move(cuda_ep)).IsOK());
      ORT_ENFORCE(session->Load(serialized.data(), static_cast<int>(serialized.size())).IsOK());
      ORT_ENFORCE(session->Initialize().IsOK());
      return session;
    };
    auto peer_session = make_session(true);
    auto control_session = make_session(false);

    auto run = [&](InferenceSession& session, int rows, int route_offset) {
      std::vector<BFloat16> activation(static_cast<size_t>(rows) * kHidden);
      std::vector<BFloat16> probs(static_cast<size_t>(rows) * kExperts, BFloat16(-10.0f));
      for (int r = 0; r < rows; ++r) {
        for (int col = 0; col < kHidden; ++col) {
          activation[static_cast<size_t>(r) * kHidden + col] =
              BFloat16(static_cast<float>((r * 7 + col * 3) % 31 - 15) / 16.0f);
        }
        const int expert = (r + route_offset) % kExperts;
        probs[static_cast<size_t>(r) * kExperts + expert] = BFloat16(2.0f);
      }
      auto cpu_alloc = TestCPUExecutionProvider()->CreatePreferredAllocators()[0];
      auto cpu_tensor = [&](auto& data, const TensorShape& shape) {
        using ValueType = typename std::decay_t<decltype(data)>::value_type;
        OrtValue value;
        Tensor::InitOrtValue(DataTypeImpl::GetType<ValueType>(), shape, data.data(), cpu_alloc->Info(), value);
        return value;
      };
      NameMLValMap feeds{
          {"input", cpu_tensor(activation, {rows, kHidden})},
          {"router_probs", cpu_tensor(probs, {rows, kExperts})},
      };
      const std::vector<std::string> output_names{"output"};
      std::vector<OrtValue> fetches;
      ORT_ENFORCE(session.Run(RunOptions{}, feeds, output_names, &fetches).IsOK());
      ORT_ENFORCE(fetches.size() == 1u);
      const auto result = fetches[0].Get<Tensor>().DataAsSpan<BFloat16>();
      return std::vector<BFloat16>(result.begin(), result.end());
    };

    const auto before_prefill = run(*peer_session, 1, 0);
    const auto control_before_prefill = run(*control_session, 1, 0);
    const auto peer_prefill = run(*peer_session, 128, 5);
    const auto control_prefill = run(*control_session, 128, 5);
    ASSERT_EQ(peer_prefill.size(), control_prefill.size());
    VerifyBf16SwigluParity(peer_prefill.data(), control_prefill);
    for (int expert = 0; expert < kExperts; ++expert) {
      const auto peer_out = run(*peer_session, 1, expert);
      const auto control_out = run(*control_session, 1, expert);
      ASSERT_EQ(peer_out.size(), control_out.size());
      VerifyBf16SwigluParity(peer_out.data(), control_out);
      if (expert == 0) {
        ASSERT_EQ(peer_out.size(), before_prefill.size());
        ASSERT_EQ(control_out.size(), control_before_prefill.size());
        for (size_t i = 0; i < peer_out.size(); ++i) {
          EXPECT_EQ(peer_out[i].val, before_prefill[i].val) << "repeat-request element " << i;
          EXPECT_EQ(control_out[i].val, control_before_prefill[i].val)
              << "adaptive-control repeat-request element " << i;
        }
      }
    }
    peer_session.reset();
    control_session.reset();
    capture.Finish();
    const auto peer_line_start = log.find("QMoEOffload peer layer=0 devices=1 slots=");
    ASSERT_NE(peer_line_start, std::string::npos) << log;
    const auto peer_line_end = log.find('\n', peer_line_start);
    const std::string peer_line = log.substr(peer_line_start, peer_line_end - peer_line_start);
    EXPECT_EQ(peer_line.find("prefill_routes=0"), std::string::npos) << peer_line;
    EXPECT_EQ(peer_line.find("decode_launches=0"), std::string::npos) << peer_line;
  }
}

}  // namespace
}  // namespace onnxruntime::test
#endif
