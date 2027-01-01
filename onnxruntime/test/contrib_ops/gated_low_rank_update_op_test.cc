// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <cmath>
#include <memory>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "test/common/cuda_op_test_utils.h"
#include "test/providers/provider_test_utils.h"
#include "test/util/include/default_providers.h"

namespace onnxruntime {
namespace test {

namespace {

float RoundToBf16(float x) { return BFloat16(x).ToFloat(); }

std::vector<float> RandomValues(std::mt19937& rng, size_t n, float scale, bool round_to_bf16) {
  std::normal_distribution<float> dist(0.0f, scale);
  std::vector<float> values(n);
  for (auto& v : values) {
    v = round_to_bf16 ? RoundToBf16(dist(rng)) : dist(rng);
  }
  return values;
}

std::vector<BFloat16> ToBf16(const std::vector<float>& values) {
  std::vector<BFloat16> result;
  result.reserve(values.size());
  for (float v : values) result.emplace_back(v);
  return result;
}

struct GatedLowRankUpdateCase {
  // Shape of cur and msg; the last dimension is D.
  std::vector<int64_t> shape{3, 128};
  int64_t rank = 16;
  bool has_norm = true;
  bool constant_weights = false;
  float epsilon = 1e-6f;
  float output_norm_epsilon = 1e-6f;
};

// Reference for the documented semantics, with the BF16 rounding of the gate input, the rank-sized gate and the
// mixed activation done by the kernels.
std::vector<float> ComputeGatedLowRankUpdateReference(const GatedLowRankUpdateCase& c, const std::vector<float>& cur,
                                                      const std::vector<float>& msg, const std::vector<float>& w_down,
                                                      const std::vector<float>& w_gain_forget,
                                                      const std::vector<float>& norm_weight) {
  const int64_t d = c.shape.back();
  const int64_t num_tokens = TensorShape(c.shape).Size() / d;
  const int64_t rank = c.rank;
  std::vector<float> out(cur.size());
  for (int64_t t = 0; t < num_tokens; ++t) {
    const float* cur_row = cur.data() + t * d;
    const float* msg_row = msg.data() + t * d;
    const auto rstd = [&](const float* row) {
      double sum_sq = 0.0;
      for (int64_t k = 0; k < d; ++k) sum_sq += static_cast<double>(row[k]) * row[k];
      return 1.0 / std::sqrt(sum_sq / static_cast<double>(d) + c.epsilon);
    };
    const double cur_rstd = rstd(cur_row);
    const double msg_rstd = rstd(msg_row);
    std::vector<float> gate_in(static_cast<size_t>(2 * d));
    for (int64_t k = 0; k < d; ++k) {
      gate_in[k] = RoundToBf16(static_cast<float>(cur_row[k] * cur_rstd));
      gate_in[d + k] = RoundToBf16(static_cast<float>(msg_row[k] * msg_rstd));
    }
    std::vector<float> gate(static_cast<size_t>(rank));
    for (int64_t r = 0; r < rank; ++r) {
      double acc = 0.0;
      for (int64_t k = 0; k < 2 * d; ++k) acc += static_cast<double>(gate_in[k]) * w_down[k * rank + r];
      gate[r] = RoundToBf16(static_cast<float>(acc));
    }
    std::vector<float> mixed(static_cast<size_t>(d));
    double sum_sq = 0.0;
    for (int64_t k = 0; k < d; ++k) {
      double gain = 0.0;
      double forget = 0.0;
      for (int64_t r = 0; r < rank; ++r) {
        gain += static_cast<double>(gate[r]) * w_gain_forget[r * 2 * d + k];
        forget += static_cast<double>(gate[r]) * w_gain_forget[r * 2 * d + d + k];
      }
      mixed[k] = RoundToBf16(static_cast<float>((1.0 - std::tanh(forget)) * cur_row[k] + std::tanh(gain) * msg_row[k]));
      sum_sq += static_cast<double>(mixed[k]) * mixed[k];
    }
    const double out_rstd = 1.0 / std::sqrt(sum_sq / static_cast<double>(d) + c.output_norm_epsilon);
    for (int64_t k = 0; k < d; ++k) {
      out[t * d + k] = c.has_norm ? static_cast<float>(mixed[k] * out_rstd * norm_weight[k]) : mixed[k];
    }
  }
  return out;
}

void RunGatedLowRankUpdateCase(const GatedLowRankUpdateCase& c, uint32_t seed) {
  if (!HasCudaEnvironment(800)) {
    GTEST_SKIP() << "GatedLowRankUpdate BF16 requires CUDA with SM80+.";
  }

  std::mt19937 rng(seed);
  const int64_t d = c.shape.back();
  const size_t act_size = static_cast<size_t>(TensorShape(c.shape).Size());
  const std::vector<float> cur = RandomValues(rng, act_size, 0.5f, true);
  const std::vector<float> msg = RandomValues(rng, act_size, 0.5f, true);
  // Scaled so that the gate pre-activations are O(1) and both tanh gates are far from zero.
  const std::vector<float> w_down = RandomValues(rng, static_cast<size_t>(2 * d * c.rank),
                                                 2.0f / std::sqrt(static_cast<float>(2 * d)), true);
  const std::vector<float> w_gain_forget = RandomValues(rng, static_cast<size_t>(c.rank * 2 * d),
                                                        0.5f / std::sqrt(static_cast<float>(c.rank)), true);
  std::vector<float> norm_weight;
  if (c.has_norm) {
    norm_weight = RandomValues(rng, static_cast<size_t>(d), 0.25f, false);
    for (auto& w : norm_weight) w += 1.0f;
  }
  const std::vector<float> expected = ComputeGatedLowRankUpdateReference(c, cur, msg, w_down, w_gain_forget,
                                                                         norm_weight);

  OpTester test("GatedLowRankUpdate", 1, kMSDomain);
  test.AddAttribute<float>("epsilon", c.epsilon);
  test.AddAttribute<float>("output_norm_epsilon", c.output_norm_epsilon);
  test.AddInput<BFloat16>("cur", c.shape, ToBf16(cur));
  test.AddInput<BFloat16>("msg", c.shape, ToBf16(msg));
  test.AddInput<BFloat16>("w_down", {2 * d, c.rank}, ToBf16(w_down), c.constant_weights);
  test.AddInput<BFloat16>("w_gain_forget", {c.rank, 2 * d}, ToBf16(w_gain_forget), c.constant_weights);
  if (c.has_norm) {
    test.AddInput<float>("output_norm_weight", {d}, norm_weight, c.constant_weights);
  }
  test.AddOutput<BFloat16>("out", c.shape, ToBf16(expected));
  test.SetOutputTolerance(0.02f, 0.02f);

  std::vector<std::unique_ptr<IExecutionProvider>> execution_providers;
  execution_providers.push_back(DefaultCudaExecutionProvider());
  test.Run(OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &execution_providers);
}

void RunGatedLowRankUpdateExpectFailure(const GatedLowRankUpdateCase& c, const std::vector<int64_t>& w_down_shape,
                                        const std::vector<int64_t>& norm_shape, const std::string& expected_error) {
  if (!HasCudaEnvironment(800)) {
    GTEST_SKIP() << "GatedLowRankUpdate BF16 requires CUDA with SM80+.";
  }

  const int64_t d = c.shape.back();
  const auto bf16_zeros = [](const std::vector<int64_t>& shape) {
    return std::vector<BFloat16>(static_cast<size_t>(TensorShape(shape).Size()), BFloat16(0.0f));
  };
  OpTester test("GatedLowRankUpdate", 1, kMSDomain);
  test.AddAttribute<float>("epsilon", c.epsilon);
  test.AddAttribute<float>("output_norm_epsilon", c.output_norm_epsilon);
  test.AddInput<BFloat16>("cur", c.shape, bf16_zeros(c.shape));
  test.AddInput<BFloat16>("msg", c.shape, bf16_zeros(c.shape));
  test.AddInput<BFloat16>("w_down", w_down_shape, bf16_zeros(w_down_shape));
  test.AddInput<BFloat16>("w_gain_forget", {c.rank, 2 * d}, bf16_zeros({c.rank, 2 * d}));
  test.AddInput<float>("output_norm_weight", norm_shape,
                       std::vector<float>(static_cast<size_t>(TensorShape(norm_shape).Size()), 1.0f));
  test.AddOutput<BFloat16>("out", c.shape, bf16_zeros(c.shape));

  std::vector<std::unique_ptr<IExecutionProvider>> execution_providers;
  execution_providers.push_back(DefaultCudaExecutionProvider());
  test.Run(OpTester::ExpectResult::kExpectFailure, expected_error, {}, nullptr, &execution_providers);
}

}  // namespace

TEST(GatedLowRankUpdateTest, MatchesReference) {
  uint32_t seed = 5000;
  // D=2304 with rank=64 selects the fused decode kernels (1 token, or up to 8 tokens) and the tensor-core prefill
  // kernel; other sizes use cuBLAS and the generic kernels.
  for (const auto& [d, rank] : {std::pair<int64_t, int64_t>{128, 16}, std::pair<int64_t, int64_t>{2304, 64}}) {
    for (int64_t num_tokens : {int64_t{1}, int64_t{3}, int64_t{20}}) {
      for (bool has_norm : {true, false}) {
        for (bool constant_weights : {false, true}) {
          SCOPED_TRACE(testing::Message() << "D=" << d << " rank=" << rank << " tokens=" << num_tokens
                                          << " has_norm=" << has_norm << " constant_weights=" << constant_weights);
          GatedLowRankUpdateCase c{};
          c.shape = {num_tokens, d};
          c.rank = rank;
          c.has_norm = has_norm;
          c.constant_weights = constant_weights;
          RunGatedLowRankUpdateCase(c, seed++);
        }
      }
    }
  }
}

TEST(GatedLowRankUpdateTest, ArbitraryLeadingDimensions) {
  for (const auto& shape : {std::vector<int64_t>{2304}, std::vector<int64_t>{2, 2, 2304},
                            std::vector<int64_t>{2, 3, 96}}) {
    GatedLowRankUpdateCase c{};
    c.shape = shape;
    c.rank = shape.back() == 2304 ? 64 : 8;
    RunGatedLowRankUpdateCase(c, 6000);
  }
}

TEST(GatedLowRankUpdateTest, GateAndOutputEpsilonsAreIndependent) {
  // Epsilons comparable to mean(x^2) make the result depend strongly on which epsilon each RMSNorm uses.
  uint32_t seed = 7000;
  for (const auto& [d, rank] : {std::pair<int64_t, int64_t>{128, 16}, std::pair<int64_t, int64_t>{2304, 64}}) {
    for (int64_t num_tokens : {int64_t{1}, int64_t{3}, int64_t{20}}) {
      SCOPED_TRACE(testing::Message() << "D=" << d << " tokens=" << num_tokens);
      GatedLowRankUpdateCase c{};
      c.shape = {num_tokens, d};
      c.rank = rank;
      c.epsilon = 0.5f;
      c.output_norm_epsilon = 2.0f;
      RunGatedLowRankUpdateCase(c, seed++);
      std::swap(c.epsilon, c.output_norm_epsilon);
      RunGatedLowRankUpdateCase(c, seed++);
    }
  }
}

TEST(GatedLowRankUpdateTest, RejectsInvalidArguments) {
  constexpr int64_t kD = 64;
  constexpr int64_t kRank = 8;
  GatedLowRankUpdateCase base{};
  base.shape = {2, kD};
  base.rank = kRank;
  {
    GatedLowRankUpdateCase c = base;
    c.epsilon = 0.0f;
    RunGatedLowRankUpdateExpectFailure(c, {2 * kD, kRank}, {kD},
                                       "GatedLowRankUpdate requires a finite positive 'epsilon'");
  }
  {
    GatedLowRankUpdateCase c = base;
    c.output_norm_epsilon = -1.0f;
    RunGatedLowRankUpdateExpectFailure(c, {2 * kD, kRank}, {kD},
                                       "GatedLowRankUpdate requires a finite positive 'output_norm_epsilon'");
  }
  RunGatedLowRankUpdateExpectFailure(base, {kD, kRank}, {kD}, "GatedLowRankUpdate w_down must be [2*D, rank]");
  RunGatedLowRankUpdateExpectFailure(base, {2 * kD, kRank + 1}, {kD},
                                     "GatedLowRankUpdate w_gain_forget must be [rank, 2*D]");
  RunGatedLowRankUpdateExpectFailure(base, {2 * kD, kRank}, {1, kD},
                                     "GatedLowRankUpdate output_norm_weight must be [D]");
}

}  // namespace test
}  // namespace onnxruntime
