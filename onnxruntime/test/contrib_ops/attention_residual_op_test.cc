// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <algorithm>
#include <cmath>
#include <limits>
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

struct AttentionResidualCase {
  int64_t num_tokens = 3;
  int64_t hidden_size = 128;
  int num_sources = 3;
  int64_t num_queries = 2;
  int num_outputs = 2;
  bool static_weights = false;
  // Shape of output_norm_weight: empty omits the input; otherwise (D), (1, D) or (Q, D).
  std::vector<int64_t> norm_shape;
  float epsilon = 1e-6f;
  float output_norm_epsilon = 1e-6f;
  float scale = 0.0f;
  bool normalize_values = true;
};

// Reference for the documented semantics, with the BF16 rounding of the mixed activation done by the kernel.
std::vector<std::vector<float>> ComputeAttentionResidualReference(const AttentionResidualCase& c,
                                                                  const std::vector<float>& query,
                                                                  const std::vector<float>& norm_weight,
                                                                  const std::vector<std::vector<float>>& sources) {
  const int64_t d = c.hidden_size;
  const bool has_norm = !c.norm_shape.empty();
  const bool norm_broadcast = c.norm_shape.size() == 1 || (c.norm_shape.size() == 2 && c.norm_shape[0] == 1);
  std::vector<std::vector<float>> outputs(c.num_outputs, std::vector<float>(static_cast<size_t>(c.num_tokens * d)));
  for (int i = 0; i < c.num_outputs; ++i) {
    for (int64_t t = 0; t < c.num_tokens; ++t) {
      // Per-source factor that multiplies the raw source values.
      std::vector<double> coeff(c.num_sources);
      if (c.static_weights) {
        for (int n = 0; n < c.num_sources; ++n) coeff[n] = query[i * c.num_sources + n];
      } else {
        std::vector<double> logits(c.num_sources);
        std::vector<double> rstd(c.num_sources);
        const double scale = c.scale != 0.0f ? c.scale : 1.0 / std::sqrt(static_cast<double>(d));
        double max_logit = -std::numeric_limits<double>::infinity();
        for (int n = 0; n < c.num_sources; ++n) {
          double sum_sq = 0.0;
          double dot = 0.0;
          for (int64_t k = 0; k < d; ++k) {
            const double x = sources[n][t * d + k];
            sum_sq += x * x;
            dot += x * query[i * d + k];
          }
          rstd[n] = 1.0 / std::sqrt(sum_sq / static_cast<double>(d) + c.epsilon);
          logits[n] = dot * rstd[n] * scale;
          max_logit = std::max(max_logit, logits[n]);
        }
        double sum_p = 0.0;
        for (int n = 0; n < c.num_sources; ++n) {
          coeff[n] = std::exp(logits[n] - max_logit);
          sum_p += coeff[n];
        }
        for (int n = 0; n < c.num_sources; ++n) {
          coeff[n] = coeff[n] / sum_p * (c.normalize_values ? rstd[n] : 1.0);
        }
      }

      std::vector<float> mixed(static_cast<size_t>(d));
      double sum_sq = 0.0;
      for (int64_t k = 0; k < d; ++k) {
        double acc = 0.0;
        for (int n = 0; n < c.num_sources; ++n) acc += coeff[n] * sources[n][t * d + k];
        mixed[k] = RoundToBf16(static_cast<float>(acc));
        sum_sq += static_cast<double>(mixed[k]) * mixed[k];
      }
      const double out_rstd = 1.0 / std::sqrt(sum_sq / static_cast<double>(d) + c.output_norm_epsilon);
      const float* w = has_norm ? norm_weight.data() + (norm_broadcast ? 0 : i * d) : nullptr;
      for (int64_t k = 0; k < d; ++k) {
        outputs[i][t * d + k] = has_norm ? static_cast<float>(mixed[k] * out_rstd * w[k]) : mixed[k];
      }
    }
  }
  return outputs;
}

void RunAttentionResidualCase(const AttentionResidualCase& c, uint32_t seed) {
  if (!HasCudaEnvironment(800)) {
    GTEST_SKIP() << "AttentionResidual BF16 requires CUDA with SM80+.";
  }

  std::mt19937 rng(seed);
  const int64_t q_cols = c.static_weights ? c.num_sources : c.hidden_size;
  const std::vector<float> query = RandomValues(rng, static_cast<size_t>(c.num_queries * q_cols), 1.0f, false);
  std::vector<float> norm_weight;
  if (!c.norm_shape.empty()) {
    norm_weight = RandomValues(rng, static_cast<size_t>(TensorShape(c.norm_shape).Size()), 0.25f, false);
    for (auto& w : norm_weight) w += 1.0f;
  }
  std::vector<std::vector<float>> sources;
  for (int n = 0; n < c.num_sources; ++n) {
    sources.push_back(RandomValues(rng, static_cast<size_t>(c.num_tokens * c.hidden_size), 0.5f, true));
  }
  const auto expected = ComputeAttentionResidualReference(c, query, norm_weight, sources);

  OpTester test("AttentionResidual", 1, kMSDomain);
  test.AddAttribute<float>("epsilon", c.epsilon);
  test.AddAttribute<float>("output_norm_epsilon", c.output_norm_epsilon);
  test.AddAttribute<float>("scale", c.scale);
  test.AddAttribute<int64_t>("normalize_values", c.normalize_values ? 1 : 0);
  test.AddAttribute<int64_t>("static_weights", c.static_weights ? 1 : 0);
  test.AddInput<float>("query", {c.num_queries, q_cols}, query);
  if (c.norm_shape.empty()) {
    test.AddOptionalInputEdge<float>();
  } else {
    test.AddInput<float>("output_norm_weight", c.norm_shape, norm_weight);
  }
  for (int n = 0; n < c.num_sources; ++n) {
    const std::string name = "source" + std::to_string(n);
    test.AddInput<BFloat16>(name.c_str(), {c.num_tokens, c.hidden_size}, ToBf16(sources[n]));
  }
  for (int i = 0; i < c.num_outputs; ++i) {
    const std::string name = "output" + std::to_string(i);
    test.AddOutput<BFloat16>(name.c_str(), {c.num_tokens, c.hidden_size}, ToBf16(expected[i]));
  }
  test.SetOutputTolerance(0.02f, 0.02f);

  std::vector<std::unique_ptr<IExecutionProvider>> execution_providers;
  execution_providers.push_back(DefaultCudaExecutionProvider());
  test.Run(OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &execution_providers);
}

void RunAttentionResidualExpectFailure(const AttentionResidualCase& c, int64_t query_cols,
                                       const std::string& expected_error) {
  if (!HasCudaEnvironment(800)) {
    GTEST_SKIP() << "AttentionResidual BF16 requires CUDA with SM80+.";
  }

  OpTester test("AttentionResidual", 1, kMSDomain);
  test.AddAttribute<float>("epsilon", c.epsilon);
  test.AddAttribute<float>("output_norm_epsilon", c.output_norm_epsilon);
  test.AddAttribute<float>("scale", c.scale);
  test.AddAttribute<int64_t>("static_weights", c.static_weights ? 1 : 0);
  test.AddInput<float>("query", {c.num_queries, query_cols},
                       std::vector<float>(static_cast<size_t>(c.num_queries * query_cols), 0.5f));
  if (c.norm_shape.empty()) {
    test.AddOptionalInputEdge<float>();
  } else {
    test.AddInput<float>("output_norm_weight", c.norm_shape,
                         std::vector<float>(static_cast<size_t>(TensorShape(c.norm_shape).Size()), 1.0f));
  }
  const std::vector<BFloat16> zeros(static_cast<size_t>(c.num_tokens * c.hidden_size), BFloat16(0.0f));
  for (int n = 0; n < c.num_sources; ++n) {
    const std::string name = "source" + std::to_string(n);
    test.AddInput<BFloat16>(name.c_str(), {c.num_tokens, c.hidden_size}, zeros);
  }
  for (int i = 0; i < c.num_outputs; ++i) {
    const std::string name = "output" + std::to_string(i);
    test.AddOutput<BFloat16>(name.c_str(), {c.num_tokens, c.hidden_size}, zeros);
  }

  std::vector<std::unique_ptr<IExecutionProvider>> execution_providers;
  execution_providers.push_back(DefaultCudaExecutionProvider());
  test.Run(OpTester::ExpectResult::kExpectFailure, expected_error, {}, nullptr, &execution_providers);
}

}  // namespace

TEST(AttentionResidualTest, MatchesReference) {
  uint32_t seed = 1000;
  // 2304 selects the vectorized kernel; 128 selects the generic one.
  for (int64_t hidden_size : {int64_t{128}, int64_t{2304}}) {
    for (bool static_weights : {false, true}) {
      for (int norm_mode = 0; norm_mode < 4; ++norm_mode) {
        SCOPED_TRACE(testing::Message() << "hidden_size=" << hidden_size << " static_weights=" << static_weights
                                        << " norm_mode=" << norm_mode);
        AttentionResidualCase c{};
        c.hidden_size = hidden_size;
        c.static_weights = static_weights;
        if (norm_mode == 1) c.norm_shape = {hidden_size};
        if (norm_mode == 2) c.norm_shape = {1, hidden_size};
        if (norm_mode == 3) c.norm_shape = {c.num_queries, hidden_size};
        RunAttentionResidualCase(c, seed++);
      }
    }
  }
}

TEST(AttentionResidualTest, FewerOutputsThanQueries) {
  // Query rows without an output are unused.
  for (int64_t hidden_size : {int64_t{128}, int64_t{2304}}) {
    AttentionResidualCase c{};
    c.hidden_size = hidden_size;
    c.num_queries = 3;
    c.num_outputs = 1;
    c.norm_shape = {c.num_queries, hidden_size};
    RunAttentionResidualCase(c, 2000);
  }
}

TEST(AttentionResidualTest, ManySourcesAndOutputs) {
  // Beyond the register-resident D == 2304 kernel, which handles at most 5 sources.
  for (bool static_weights : {false, true}) {
    AttentionResidualCase c{};
    c.hidden_size = 2304;
    c.num_tokens = 2;
    c.num_sources = 9;
    c.num_queries = 6;
    c.num_outputs = 6;
    c.static_weights = static_weights;
    c.norm_shape = {c.num_queries, c.hidden_size};
    RunAttentionResidualCase(c, 3000);
  }
}

TEST(AttentionResidualTest, SourceAndOutputEpsilonsAreIndependent) {
  // Epsilons comparable to mean(x^2) make the result depend strongly on which epsilon each RMSNorm uses.
  uint32_t seed = 4000;
  for (int64_t hidden_size : {int64_t{128}, int64_t{2304}}) {
    AttentionResidualCase c{};
    c.hidden_size = hidden_size;
    c.norm_shape = {hidden_size};
    c.epsilon = 0.5f;
    c.output_norm_epsilon = 2.0f;
    RunAttentionResidualCase(c, seed++);
    std::swap(c.epsilon, c.output_norm_epsilon);
    RunAttentionResidualCase(c, seed++);
  }
}

TEST(AttentionResidualTest, RawValuesAndCustomScale) {
  uint32_t seed = 4500;
  for (int64_t hidden_size : {int64_t{128}, int64_t{2304}}) {
    for (bool normalize_values : {false, true}) {
      for (float scale : {1.0f, 0.03f}) {
        SCOPED_TRACE(testing::Message() << "hidden_size=" << hidden_size << " normalize_values=" << normalize_values
                                        << " scale=" << scale);
        AttentionResidualCase c{};
        c.hidden_size = hidden_size;
        c.normalize_values = normalize_values;
        c.scale = scale;
        RunAttentionResidualCase(c, seed++);
        c.norm_shape = {c.num_queries, hidden_size};
        RunAttentionResidualCase(c, seed++);
      }
    }
  }
}

TEST(AttentionResidualTest, RejectsInvalidArguments) {
  {
    AttentionResidualCase c{};
    c.epsilon = 0.0f;
    RunAttentionResidualExpectFailure(c, c.hidden_size, "AttentionResidual requires a finite positive 'epsilon'");
  }
  {
    AttentionResidualCase c{};
    c.output_norm_epsilon = -1.0f;
    RunAttentionResidualExpectFailure(c, c.hidden_size,
                                      "AttentionResidual requires a finite positive 'output_norm_epsilon'");
  }
  {
    AttentionResidualCase c{};
    c.scale = std::numeric_limits<float>::infinity();
    RunAttentionResidualExpectFailure(c, c.hidden_size, "AttentionResidual requires a finite 'scale'");
  }
  {
    AttentionResidualCase c{};
    c.num_queries = 1;
    c.num_outputs = 2;
    RunAttentionResidualExpectFailure(c, c.hidden_size, "AttentionResidual has 2 outputs but query has only 1 rows");
  }
  {
    AttentionResidualCase c{};
    RunAttentionResidualExpectFailure(c, c.hidden_size + 1, "AttentionResidual requires query [Q, hidden_size]");
  }
  {
    AttentionResidualCase c{};
    c.static_weights = true;
    RunAttentionResidualExpectFailure(c, c.num_sources + 1,
                                      "AttentionResidual static_weights requires query [Q, num_srcs]");
  }
  {
    AttentionResidualCase c{};
    c.norm_shape = {c.num_queries + 1, c.hidden_size};
    RunAttentionResidualExpectFailure(c, c.hidden_size,
                                      "AttentionResidual output_norm_weight must have shape (D), (1, D) or (Q, D)");
  }
  {
    AttentionResidualCase c{};
    c.num_tokens = 1;
    c.hidden_size = 8;
    c.num_queries = 17;
    c.num_outputs = 17;
    RunAttentionResidualExpectFailure(c, c.hidden_size, "AttentionResidual on CUDA supports up to 64 sources and 16");
  }
  {
    AttentionResidualCase c{};
    c.num_tokens = 1;
    c.hidden_size = 8;
    c.num_sources = 65;
    c.static_weights = true;
    RunAttentionResidualExpectFailure(c, c.num_sources, "AttentionResidual on CUDA supports up to 64 sources and 16");
  }
}

}  // namespace test
}  // namespace onnxruntime
