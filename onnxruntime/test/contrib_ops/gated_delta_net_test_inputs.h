// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

namespace onnxruntime {
namespace test {
namespace gated_delta_net {

struct Geometry {
  int total_tokens;
  int batch;
  int hq;  // == hk
  int hv;
  int dk;
  int dv;
};

struct Inputs {
  std::vector<float> q, k, v, decay, beta, state0, a_log, dt_bias;
  std::vector<int32_t> cu_seqlens;  // empty means uniform packing
  std::vector<int32_t> capture_count;
  std::vector<int32_t> state_update_active;
};

inline Inputs MakeInputs(const Geometry& g, uint32_t seed, bool with_state = true) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> u(-1.0f, 1.0f);
  Inputs in;
  in.q.resize(static_cast<size_t>(g.total_tokens) * g.hq * g.dk);
  in.k.resize(static_cast<size_t>(g.total_tokens) * g.hq * g.dk);
  in.v.resize(static_cast<size_t>(g.total_tokens) * g.hv * g.dv);
  in.decay.resize(static_cast<size_t>(g.total_tokens) * g.hv);
  in.beta.resize(static_cast<size_t>(g.total_tokens) * g.hv);
  in.a_log.resize(g.hv);
  in.dt_bias.resize(g.hv);
  for (auto& x : in.q) x = u(rng) * 0.5f;
  for (auto& x : in.k) x = u(rng) * 0.5f;
  // The delta family needs L2-normalized keys: without them (I + M) is arbitrarily
  // ill-conditioned and the recurrence diverges. Real callers either normalize upstream or
  // set qk_l2_norm=1.
  for (int t = 0; t < g.total_tokens; ++t) {
    for (int h = 0; h < g.hq; ++h) {
      float* kp = in.k.data() + (static_cast<size_t>(t) * g.hq + h) * g.dk;
      float n = 0.0f;
      for (int i = 0; i < g.dk; ++i) n += kp[i] * kp[i];
      n = 1.0f / std::sqrt(n + 1e-12f);
      for (int i = 0; i < g.dk; ++i) kp[i] *= n;
    }
  }
  for (auto& x : in.v) x = u(rng) * 0.5f;
  // Decay must be <= 0 in log space so the recurrence contracts.
  for (auto& x : in.decay) x = -0.05f * (u(rng) + 1.2f);
  for (auto& x : in.beta) x = 0.5f + 0.25f * u(rng);
  for (auto& x : in.a_log) x = 0.1f * u(rng);
  for (auto& x : in.dt_bias) x = 0.1f * u(rng);
  if (with_state) {
    in.state0.resize(static_cast<size_t>(g.batch) * g.hv * g.dv * g.dk);
    for (auto& x : in.state0) x = 0.05f * u(rng);
  }
  return in;
}

// Inputs whose products with the prefix exp(G_i - G_0) underflow in the register-resident prompt scan
// (gated_delta_net_reg16_impl.cuh). gated_delta_net_op_test.cc checks the results of the operator, and
// cuda_kernels/gated_delta_net_reg16_kernel_test.cu whether the scan computes them in FP32 or FP64.

// Fast-decaying heads of real prompts lose 5 to 20 nats per token, so exp(G_i - G_0) underflows within a chunk while the
// values keep their ordinary size. With large values and states, the scaling that is undone afterwards is above 1, so the
// underflow would matter next to small ones.
inline Inputs FastDecayInputs(const Geometry& g) {
  Inputs in = MakeInputs(g, 1301);
  for (size_t i = 0; i < in.decay.size(); ++i) {
    in.decay[i] = -5.0f - static_cast<float>(i % 16);
  }
  for (std::vector<float>* values : {&in.v, &in.state0}) {
    for (float& value : *values) value *= 1024.0f;
  }
  return in;
}

// One head with a state of zero whose tokens change nothing.
inline Inputs IdleInputs(const Geometry& g) {
  Inputs in;
  in.q.assign(static_cast<size_t>(g.total_tokens) * g.dk, 0.0f);
  in.k.assign(static_cast<size_t>(g.total_tokens) * g.dk, 0.0f);
  in.v.assign(static_cast<size_t>(g.total_tokens) * g.dv, 0.0f);
  in.decay.assign(g.total_tokens, 0.0f);
  in.beta.assign(g.total_tokens, 0.0f);
  in.state0.assign(static_cast<size_t>(g.dv) * g.dk, 0.0f);
  return in;
}

// S[0][0] = 2^20 and a decay of exp(-82) at token 1.
inline Inputs StrongDecayInputs(const Geometry& g) {
  Inputs in = IdleInputs(g);
  in.decay[1] = -82.0f;
  in.state0[0] = 0x1p20f;
  return in;
}

// The product that underflows is the whole output of token 1: exp(-82) * (2^-20 * 2^-10) is about 1.6 FP32 subnormal
// steps, so restoring its scale afterwards would be off by 20%.
inline Inputs UnderflowedHistoryInputs(const Geometry& g) {
  Inputs in = StrongDecayInputs(g);
  in.q[g.dk] = 0x1p-20f;
  return in;
}

// The same for the prediction K S of token 1, whose value is zero: its residual is only the product that underflows. The
// query of token 2 reads the delta but not the initial state, so that no other product underflows.
inline Inputs UnderflowedPredictionInputs(const Geometry& g) {
  Inputs in = StrongDecayInputs(g);
  in.q[2 * g.dk + 1] = 1.0f;
  in.k[g.dk] = 0x1p-20f;
  in.k[g.dk + 1] = 1.0f;
  in.beta[1] = 1.0f;
  return in;
}

// The value of token 1 is 2^28 times larger than its prediction exp(-82) * 2^20, which underflows. Token 2 predicts half
// of the delta of token 1, and its value cancels the half of the value in it: its delta is half of the prediction of
// token 1. The query of token 3 reads this delta alone.
inline Inputs CancelledValuesInputs(const Geometry& g) {
  Inputs in = StrongDecayInputs(g);
  in.k[g.dk] = 1.0f;
  in.k[g.dk + 1] = 1.0f;
  in.k[2 * g.dk + 1] = 0.5f;
  in.k[2 * g.dk + 2] = 1.0f;
  in.v[g.dv] = 0x1p-70f;
  in.v[2 * g.dv] = 0x1p-71f;
  in.beta[1] = 1.0f;
  in.beta[2] = 1.0f;
  in.q[3 * g.dk + 2] = 0x1p100f;
  return in;
}

}  // namespace gated_delta_net
}  // namespace test
}  // namespace onnxruntime
