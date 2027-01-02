// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <sstream>
#include <type_traits>
#include <unordered_map>
#include <vector>
#include <utility>
#include "gtest/gtest.h"
#include "core/common/logging/logging.h"
#include "core/framework/kernel_registry.h"
#include "core/graph/model.h"
#include "core/graph/node_attr_utils.h"
#include "core/graph/onnx_protobuf.h"
#include "core/session/IOBinding.h"
#include "core/session/inference_session.h"
#include "core/session/onnxruntime_cxx_api.h"
#include "test/common/tensor_op_test_utils.h"
#include "test/common/cuda_op_test_utils.h"
#include "test/providers/provider_test_utils.h"
#include "test/unittest_util/framework_test_utils.h"
#include "test/util/include/default_providers.h"
#include "test/util/include/test_environment.h"
#ifdef USE_CUDA
#include <cuda_runtime_api.h>
#include "contrib_ops/cuda/bert/causal_conv_with_state_impl.h"
#endif
#ifdef USE_WEBGPU
#include "core/providers/webgpu/webgpu_context.h"
#endif
namespace onnxruntime {
namespace test {

namespace {
enum class TensorType {
  kFloat,
  kFloat16
};

// Reference implementation for CausalConvWithState
// Performs depthwise causal 1D convolution with optional state, bias, and activation.
//
// Input: (B, D, L) channels-first
// Weight: (D, 1, K) depthwise
// Bias: (D,) optional
// past_state: (B, D, (K-1)*dilation) optional carry state
//
// Output: (B, D, L) convolution output (with optional activation)
// present_state: (B, D, (K-1)*dilation) updated carry state
void CausalConvWithStateReference(
    const std::vector<float>& input,
    const std::vector<float>& weight,
    const std::vector<float>* bias,
    const std::vector<float>* conv_state,
    std::vector<float>& output,
    std::vector<float>& present_state,
    int batch_size,
    int channels,
    int input_length,
    int kernel_size,
    const std::string& activation,
    int dilation = 1) {
  int state_length = (kernel_size - 1) * dilation;
  int total_virtual_length = state_length + input_length;

  output.resize(batch_size * channels * input_length);
  present_state.resize(batch_size * channels * state_length);

  for (int b = 0; b < batch_size; ++b) {
    for (int d = 0; d < channels; ++d) {
      int bd = b * channels + d;

      // Build virtual input: [conv_state, input]
      std::vector<float> virtual_input(total_virtual_length, 0.0f);
      if (conv_state != nullptr) {
        for (int s = 0; s < state_length; ++s) {
          virtual_input[s] = (*conv_state)[bd * state_length + s];
        }
      }
      for (int l = 0; l < input_length; ++l) {
        virtual_input[state_length + l] = input[bd * input_length + l];
      }

      // Compute depthwise convolution
      for (int pos = 0; pos < input_length; ++pos) {
        float acc = 0.0f;
        for (int j = 0; j < kernel_size; ++j) {
          float val = virtual_input[pos + j * dilation];
          float w = weight[d * kernel_size + j];
          acc += val * w;
        }
        // Add bias
        if (bias != nullptr) {
          acc += (*bias)[d];
        }
        // Apply activation
        if (activation == "silu" || activation == "swish") {
          acc = acc / (1.0f + std::exp(-acc));
        }
        output[bd * input_length + pos] = acc;
      }

      // Compute present_state: last state_length values from virtual input
      for (int s = 0; s < state_length; ++s) {
        present_state[bd * state_length + s] =
            virtual_input[input_length + s];
      }
    }
  }
}

bool EpHasCausalConvWithState(const IExecutionProvider& ep) {
  auto kernel_registry = ep.GetKernelRegistry();
  if (!kernel_registry) {
    return true;
  }
  const KernelCreateInfo* info = nullptr;
  KernelRegistry::TypeConstraintMap type_constraints;
  auto status = kernel_registry->TryFindKernel(
      ep.Type(), "CausalConvWithState", kMSDomain, 1,
      type_constraints, DefaultLoggingManager().DefaultLogger(), &info);
  return status.IsOK();
}

// Returns every locally available EP that registers the CausalConvWithState kernel, so a single
// test case covers CUDA, WebGPU and CPU in whichever build it runs in rather than picking one.
// OpTester silently skips a case whose type is unsupported by the EP (e.g. fp16 on CPU), so the
// same list is used for both element types.
std::vector<std::unique_ptr<IExecutionProvider>> GetEpsWithCausalConvWithState() {
  std::vector<std::unique_ptr<IExecutionProvider>> eps;

  auto add = [&eps](std::unique_ptr<IExecutionProvider> ep) {
    if (ep && EpHasCausalConvWithState(*ep)) {
      eps.push_back(std::move(ep));
    }
  };

#ifdef USE_CUDA
  if (HasCudaEnvironment(0)) {
    add(DefaultCudaExecutionProvider());
  }
#endif
  add(DefaultWebGpuExecutionProvider());
  add(DefaultCpuExecutionProvider());

  return eps;
}

// Rewrites channels-first (batch_size, channels, length) data into the channels-last
// (batch_size, length, channels) layout that channels_last = 1 consumes.
std::vector<float> ToChannelsLast(const std::vector<float>& data, int batch_size, int channels,
                                  int length) {
  std::vector<float> out(data.size());
  for (int b = 0; b < batch_size; ++b) {
    for (int c = 0; c < channels; ++c) {
      for (int l = 0; l < length; ++l) {
        out[(static_cast<size_t>(b) * length + l) * channels + c] =
            data[(static_cast<size_t>(b) * channels + c) * length + l];
      }
    }
  }
  return out;
}

}  // anonymous namespace

static void RunCausalConvWithStateTest(
    const std::vector<float>& input_data,
    const std::vector<float>& weight_data,
    const std::vector<float>* bias_data,
    const std::vector<float>* conv_state_data,
    const std::vector<float>& expected_output,
    const std::vector<float>& expected_state,
    int batch_size,
    int channels,
    int input_length,
    int kernel_size,
    const std::string& activation,
    TensorType tensor_type,
    int dilation = 1,
    bool channels_last = false,
    const std::vector<int64_t>* channel_dims = nullptr) {
  auto eps = GetEpsWithCausalConvWithState();
  if (eps.empty()) {
    GTEST_SKIP() << "CausalConvWithState kernel not registered";
    return;
  }

  const int state_length = (kernel_size - 1) * dilation;

  // The trailing channel axes are only meaningful for channels_last; a caller that keeps
  // hyper-connections and hidden size separate passes them here instead of reshaping.
  std::vector<int64_t> trailing_channel_dims =
      channel_dims != nullptr ? *channel_dims : std::vector<int64_t>{channels};

  std::vector<int64_t> input_shape;
  std::vector<int64_t> state_shape;
  if (channels_last) {
    input_shape = {batch_size, input_length};
    state_shape = {batch_size, state_length};
    input_shape.insert(input_shape.end(), trailing_channel_dims.begin(), trailing_channel_dims.end());
    state_shape.insert(state_shape.end(), trailing_channel_dims.begin(), trailing_channel_dims.end());
  } else {
    input_shape = {batch_size, channels, input_length};
    state_shape = {batch_size, channels, state_length};
  }
  const std::vector<int64_t> weight_shape = {channels, 1, kernel_size};
  const std::vector<int64_t> bias_shape = {channels};
  const std::vector<int64_t> output_shape = input_shape;

  // The reference always produces channels-first data; convert once so both layouts are checked
  // against the same numbers.
  const std::vector<float> input_values =
      channels_last ? ToChannelsLast(input_data, batch_size, channels, input_length) : input_data;
  const std::vector<float> output_values =
      channels_last ? ToChannelsLast(expected_output, batch_size, channels, input_length) : expected_output;
  const std::vector<float> state_values =
      channels_last ? ToChannelsLast(expected_state, batch_size, channels, state_length) : expected_state;
  std::vector<float> conv_state_values;
  if (conv_state_data != nullptr) {
    conv_state_values = channels_last
                            ? ToChannelsLast(*conv_state_data, batch_size, channels, state_length)
                            : *conv_state_data;
  }

  for (auto& ep : eps) {
    OpTester test("CausalConvWithState", 1, onnxruntime::kMSDomain);
    test.AddAttribute<std::string>("activation", activation);
    if (dilation != 1) {
      test.AddAttribute<int64_t>("dilation", static_cast<int64_t>(dilation));
    }
    if (channels_last) {
      test.AddAttribute<int64_t>("channels_last", static_cast<int64_t>(1));
    }

    if (tensor_type == TensorType::kFloat) {
      test.AddInput<float>("input", input_shape, input_values);
      test.AddInput<float>("weight", weight_shape, weight_data);

      if (bias_data != nullptr) {
        test.AddInput<float>("bias", bias_shape, *bias_data);
      } else {
        test.AddOptionalInputEdge<float>();
      }

      if (conv_state_data != nullptr) {
        test.AddInput<float>("past_state", state_shape, conv_state_values);
      } else {
        test.AddOptionalInputEdge<float>();
      }

      test.AddOutput<float>("output", output_shape, output_values);
      test.AddOutput<float>("present_state", state_shape, state_values);
    } else {
      test.AddInput<MLFloat16>("input", input_shape, ToFloat16(input_values));
      test.AddInput<MLFloat16>("weight", weight_shape, ToFloat16(weight_data));

      if (bias_data != nullptr) {
        test.AddInput<MLFloat16>("bias", bias_shape, ToFloat16(*bias_data));
      } else {
        test.AddOptionalInputEdge<MLFloat16>();
      }

      if (conv_state_data != nullptr) {
        test.AddInput<MLFloat16>("past_state", state_shape, ToFloat16(conv_state_values));
      } else {
        test.AddOptionalInputEdge<MLFloat16>();
      }

      test.AddOutput<MLFloat16>("output", output_shape, ToFloat16(output_values));
      test.AddOutput<MLFloat16>("present_state", state_shape, ToFloat16(state_values));
    }

    test.SetOutputAbsErr("output", 0.01f);
    test.SetOutputAbsErr("present_state", 0.01f);

    std::vector<std::unique_ptr<IExecutionProvider>> execution_providers;
    execution_providers.push_back(std::move(ep));
    test.Run(OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &execution_providers);
  }
}

static void RunCausalConvWithStateTests(
    const std::vector<float>& input_data,
    const std::vector<float>& weight_data,
    const std::vector<float>* bias_data,
    const std::vector<float>* conv_state_data,
    int batch_size,
    int channels,
    int input_length,
    int kernel_size,
    const std::string& activation = "silu",
    int dilation = 1,
    bool channels_last = false,
    const std::vector<int64_t>* channel_dims = nullptr) {
  // Compute expected output using reference implementation
  std::vector<float> expected_output;
  std::vector<float> expected_state;
  CausalConvWithStateReference(
      input_data, weight_data, bias_data, conv_state_data,
      expected_output, expected_state,
      batch_size, channels, input_length, kernel_size, activation, dilation);

  // FP32 test
  RunCausalConvWithStateTest(
      input_data, weight_data, bias_data, conv_state_data,
      expected_output, expected_state,
      batch_size, channels, input_length, kernel_size, activation,
      TensorType::kFloat, dilation, channels_last, channel_dims);

  // FP16 test
  RunCausalConvWithStateTest(
      input_data, weight_data, bias_data, conv_state_data,
      expected_output, expected_state,
      batch_size, channels, input_length, kernel_size, activation,
      TensorType::kFloat16, dilation, channels_last, channel_dims);
}

// =============================================================================
// Basic tests - simple cases
// =============================================================================

template <typename T>
void TestPackedChannelHistory(int length, bool state_last, bool use_past, bool use_bias, bool silu, int dilation,
                              int capacity = 0, int channels = 7) {
  constexpr int batch = 2, offset = 3, kernel = 4;
  const int width = channels + 6;
  const int history = (kernel - 1) * dilation + 1;
  auto cuda = DefaultCudaExecutionProvider();
  if (!cuda) GTEST_SKIP() << "CUDA is required for extended convolution";
  const auto round = [](float value) { return static_cast<float>(T(value)); };
  std::vector<T> input(batch * length * width), weight(channels * kernel), bias(channels);
  std::vector<T> past(batch * channels * history), output(batch * length * channels);
  std::vector<T> present(past.size());
  for (size_t i = 0; i < input.size(); ++i) input[i] = T(float(int(i % 17) - 8) / 16);
  for (size_t i = 0; i < weight.size(); ++i) weight[i] = T(float(int(i % 11) - 5) / 32);
  for (size_t i = 0; i < bias.size(); ++i) bias[i] = T(float(i) / 64);
  for (size_t i = 0; i < past.size(); ++i) past[i] = T(float(int(i % 13) - 6) / 8);
  const auto state_index = [&](int b, int t, int c) {
    return state_last ? (b * history + t) * channels + c : (b * channels + c) * history + t;
  };
  for (int b = 0; b < batch; ++b) {
    for (int c = 0; c < channels; ++c) {
      const auto value = [&](int t) {
        return t >= 0 ? static_cast<float>(input[(b * length + t) * width + offset + c])
                      : (use_past ? static_cast<float>(past[state_index(b, history + t, c)]) : 0.0f);
      };
      for (int t = 0; t < length; ++t) {
        float sum = use_bias ? static_cast<float>(bias[c]) : 0.0f;
        for (int j = 0; j < kernel; ++j) sum += value(t - (kernel - 1) * dilation + j * dilation) * static_cast<float>(weight[c * kernel + j]);
        if (silu) sum /= 1.0f + std::exp(-sum);
        output[(b * length + t) * channels + c] = T(round(sum));
      }
      for (int t = 0; t < history; ++t) {
        present[state_index(b, t, c)] = T(value(length - history + t));
      }
    }
  }
  // Captured rows are the raw projected input; rows beyond min(length, capacity) are defined as zero.
  std::vector<T> state_update(static_cast<size_t>(batch) * capacity * channels, T(0.0f));
  for (int b = 0; b < batch; ++b) {
    for (int t = 0; t < std::min(length, capacity); ++t) {
      for (int c = 0; c < channels; ++c) {
        state_update[(static_cast<size_t>(b) * capacity + t) * channels + c] = input[(b * length + t) * width + offset + c];
      }
    }
  }
  OpTester test("CausalConvWithState", 1, kMSDomain);
  test.AddAttribute<int64_t>("channels_last", 1);
  if (capacity > 0) test.AddAttribute<int64_t>("state_update_capacity", capacity);
  test.AddAttribute<int64_t>("input_channels", channels);
  test.AddAttribute<int64_t>("input_channel_offset", offset);
  test.AddAttribute<int64_t>("state_length", history);
  test.AddAttribute<int64_t>("state_channels_last", state_last ? 1 : 0);
  test.AddAttribute<int64_t>("dilation", dilation);
  test.AddAttribute<std::string>("activation", silu ? "silu" : "none");
  test.AddInput<T>("input", {batch, length, width}, input);
  test.AddInput<T>("weight", {channels, 1, kernel}, weight);
  if (use_bias)
    test.AddInput<T>("bias", {channels}, bias);
  else
    test.AddOptionalInputEdge<T>();
  const std::vector<int64_t> state_shape = state_last ? std::vector<int64_t>{batch, history, channels}
                                                      : std::vector<int64_t>{batch, channels, history};
  if (use_past)
    test.AddInput<T>("past", state_shape, past);
  else
    test.AddOptionalInputEdge<T>();
  test.AddOutput<T>("output", {batch, length, channels}, output);
  test.AddOutput<T>("present", state_shape, present);
  if (capacity > 0) test.AddOutput<T>("state_update", {batch, capacity, channels}, state_update);
  test.SetOutputTolerance(std::is_same_v<T, BFloat16> ? 0.01f : 0.001f, 0.001f);
  std::vector<std::unique_ptr<IExecutionProvider>> providers;
  providers.push_back(std::move(cuda));
  test.Run(OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &providers);
}

TEST(CausalConvWithStateTest, PackedChannelsExtendedHistory) {
  for (int length : {1, 2, 8, 9}) {
    for (bool state_last : {false, true}) {
      for (bool past : {false, true}) {
        for (int dilation : {1, 2}) {
          TestPackedChannelHistory<float>(length, state_last, past, true, true, dilation);
          TestPackedChannelHistory<MLFloat16>(length, state_last, past, false, true, dilation);
          TestPackedChannelHistory<BFloat16>(length, state_last, past, true, false, dilation);
          TestPackedChannelHistory<BFloat16>(length, state_last, past, false, true, dilation);
        }
      }
    }
  }
}

// Lengths 16, 17 and 24 select CausalConvProjectionTiledK4Kernel (kernel 4, dilation 1, history 4):
// two full eight-position tiles, a partial trailing tile, and three full tiles. 130 channels spans a full and a
// partial 128-channel block. Positive capacities cover the captured rows in the tiled path and in
// the per-position short-K4 path (lengths 1..8), including capacity above the sequence length.
TEST(CausalConvWithStateTest, PackedChannelsTiledK4AndCapture) {
  for (int length : {16, 17, 24}) {
    for (bool state_last : {false, true}) {
      for (bool past : {false, true}) {
        for (int channels : {7, 130}) {
          TestPackedChannelHistory<float>(length, state_last, past, true, true, 1, 0, channels);
          TestPackedChannelHistory<MLFloat16>(length, state_last, past, false, true, 1, 7, channels);
          TestPackedChannelHistory<BFloat16>(length, state_last, past, true, false, 1, 8, channels);
        }
      }
    }
  }
  for (int length : {1, 3, 8}) {
    for (bool state_last : {false, true}) {
      for (bool past : {false, true}) {
        TestPackedChannelHistory<float>(length, state_last, past, true, true, 1, 2);
        TestPackedChannelHistory<MLFloat16>(length, state_last, past, false, true, 1, 8, 130);
        TestPackedChannelHistory<BFloat16>(length, state_last, past, true, false, 1, 7);
      }
    }
  }
}

// Capacity above the sequence length leaves rows the kernels never write; they are defined as zero.
TEST(CausalConvWithStateTest, PackedChannelsStateUpdateCapacityExceedsLength) {
  auto cuda = DefaultCudaExecutionProvider();
  if (!cuda) GTEST_SKIP() << "CUDA is required for extended convolution";
  OpTester test("CausalConvWithState", 1, kMSDomain);
  test.AddAttribute<int64_t>("channels_last", 1);
  test.AddAttribute<int64_t>("input_channels", 2);
  test.AddAttribute<int64_t>("state_length", 1);
  test.AddAttribute<int64_t>("state_channels_last", 0);
  test.AddAttribute<int64_t>("state_update_capacity", 8);
  test.AddAttribute<std::string>("activation", "none");
  test.AddInput<float>("input", {1, 1, 2}, {3.f, 5.f});
  test.AddInput<float>("weight", {2, 1, 2}, {1.f, 1.f, 1.f, 1.f});
  test.AddOptionalInputEdge<float>();
  test.AddOptionalInputEdge<float>();
  test.AddOutput<float>("output", {1, 1, 2}, {3.f, 5.f});
  test.AddOutput<float>("present", {1, 2, 1}, {3.f, 5.f});
  std::vector<float> expected_update(16, 0.f);
  expected_update[0] = 3.f;
  expected_update[1] = 5.f;
  test.AddOutput<float>("state_update", {1, 8, 2}, expected_update, false, 1e-4f, 1e-4f);
  std::vector<std::unique_ptr<IExecutionProvider>> providers;
  providers.push_back(std::move(cuda));
  test.Run(OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &providers);
}

TEST(CausalConvWithStateTest, PackedChannelsStateUpdateCapacity) {
  auto cuda = DefaultCudaExecutionProvider();
  if (!cuda) GTEST_SKIP() << "CUDA is required for extended convolution";
  OpTester test("CausalConvWithState", 1, kMSDomain);
  test.AddAttribute<int64_t>("channels_last", 1);
  test.AddAttribute<int64_t>("input_channels", 2);
  test.AddAttribute<int64_t>("input_channel_offset", 1);
  test.AddAttribute<int64_t>("state_length", 3);
  test.AddAttribute<int64_t>("state_channels_last", 0);
  test.AddAttribute<int64_t>("state_update_capacity", 2);
  test.AddAttribute<std::string>("activation", "none");
  test.AddInput<float>("input", {1, 3, 4},
                       {10.f, 1.f, 2.f, 99.f,
                        20.f, 3.f, 4.f, 99.f,
                        30.f, 7.f, 8.f, 99.f});
  test.AddInput<float>("weight", {2, 1, 2}, {1.f, 1.f, 1.f, 1.f});
  test.AddOptionalInputEdge<float>();
  test.AddInput<float>("past", {1, 2, 3}, {0.f, 0.f, 5.f, 0.f, 0.f, 6.f});
  test.AddOutput<float>("output", {1, 3, 2}, {6.f, 8.f, 4.f, 6.f, 10.f, 12.f});
  test.AddOutput<float>("present", {1, 2, 3}, {1.f, 3.f, 7.f, 2.f, 4.f, 8.f});
  test.AddOutput<float>("state_update", {1, 2, 2}, {1.f, 2.f, 3.f, 4.f}, false, 1e-4f, 1e-4f);
  std::vector<std::unique_ptr<IExecutionProvider>> providers;
  providers.push_back(std::move(cuda));
  test.Run(OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &providers);
}

TEST(CausalConvWithStateTest, PackedChannelsInvalidConfigurations) {
  const std::vector<std::string> errors{
      "invalid extended attributes", "channel slice exceeds input width", "state_length is too short",
      "extended attributes require", "past_state must match", "bias must match"};
  for (size_t i = 0; i < errors.size(); ++i) {
    SCOPED_TRACE(errors[i]);
    auto cuda = DefaultCudaExecutionProvider();
    if (!cuda) GTEST_SKIP() << "CUDA is required for extended convolution";
    OpTester test("CausalConvWithState", 1, kMSDomain);
    test.AddAttribute<int64_t>("channels_last", i == 3 ? 0 : 1);
    test.AddAttribute<int64_t>("input_channels", i == 1 ? 14 : 7);
    test.AddAttribute<int64_t>("input_channel_offset", 3);
    test.AddAttribute<int64_t>("state_length", i == 2 ? 2 : 4);
    test.AddAttribute<int64_t>("state_channels_last", i == 0 ? 2 : 0);
    test.AddInput<float>("input", {2, 2, 13}, std::vector<float>(52));
    test.AddInput<float>("weight", {7, 1, 4}, std::vector<float>(28));
    test.AddInput<float>("bias", {i == 5 ? 6 : 7}, std::vector<float>(i == 5 ? 6 : 7));
    test.AddInput<float>("past", {2, 7, i == 4 ? 5 : 4}, std::vector<float>(i == 4 ? 70 : 56));
    test.AddOutput<float>("output", {2, 2, 7}, std::vector<float>(28));
    test.AddOutput<float>("present", {2, 7, 4}, std::vector<float>(56));
    std::vector<std::unique_ptr<IExecutionProvider>> providers;
    providers.push_back(std::move(cuda));
    test.Run(OpTester::ExpectResult::kExpectFailure, errors[i], {}, nullptr, &providers);
  }
}

// The per-position projection kernels launch one grid.z slice per token, and CUDA caps grid.z at 65535.
TEST(CausalConvWithStateTest, PackedChannelsRejectsLengthBeyondGridLimit) {
  auto cuda = DefaultCudaExecutionProvider();
  if (!cuda) GTEST_SKIP() << "CUDA is required for extended convolution";
  constexpr int64_t length = 65536;
  OpTester test("CausalConvWithState", 1, kMSDomain);
  test.AddAttribute<int64_t>("channels_last", 1);
  test.AddAttribute<int64_t>("input_channels", 1);
  test.AddInput<float>("input", {1, length, 1}, std::vector<float>(length));
  test.AddInput<float>("weight", {1, 1, 2}, {1.0f, 1.0f});
  test.AddOutput<float>("output", {1, length, 1}, std::vector<float>(length));
  test.AddOutput<float>("present", {1, 1, 1}, {0.0f});
  std::vector<std::unique_ptr<IExecutionProvider>> providers;
  providers.push_back(std::move(cuda));
  test.Run(OpTester::ExpectResult::kExpectFailure, "0 < length <= 65535", {}, nullptr, &providers);
}

TEST(CausalConvWithStateTest, PackedChannelsRejectsUnsupportedCpu) {
  // Each extended attribute is rejected on its own; the CPU kernel implements only the base op.
  const std::vector<std::pair<std::string, int64_t>> extended_attributes{
      {"input_channels", 2}, {"state_update_capacity", 1}};
  for (const auto& [name, value] : extended_attributes) {
    SCOPED_TRACE(name);
    OpTester test("CausalConvWithState", 1, kMSDomain);
    test.AddAttribute<int64_t>("channels_last", 1);
    test.AddAttribute<int64_t>(name, value);
    test.AddInput<float>("input", {1, 1, 2}, {1.0f, 2.0f});
    test.AddInput<float>("weight", {2, 1, 2}, {1.0f, 1.0f, 1.0f, 1.0f});
    test.AddOutput<float>("output", {1, 1, 2}, {1.0f, 2.0f});
    test.AddOutput<float>("present", {1, 1, 2}, {1.0f, 2.0f});
    std::vector<std::unique_ptr<IExecutionProvider>> providers;
    providers.push_back(DefaultCpuExecutionProvider());
    test.Run(OpTester::ExpectResult::kExpectFailure, "does not support extended channel/state options",
             {}, nullptr, &providers);
  }
}

TEST(CausalConvWithStateTest, CpuRejectsStateLengthAboveIntMax) {
  // (4 - 1) * 1431655766 exceeds INT_MAX and would wrap to 2 if narrowed to int.
  OpTester test("CausalConvWithState", 1, kMSDomain);
  test.AddShapeToTensorData(false);
  test.AddAttribute<int64_t>("dilation", 1431655766);
  test.AddInput<float>("input", {1, 1, 1}, {1.0f});
  test.AddInput<float>("weight", {1, 1, 4}, {1.0f, 1.0f, 1.0f, 1.0f});
  test.AddOutput<float>("output", {1, 1, 1}, {0.0f});
  test.AddOutput<float>("present", {1, 1, 2}, {0.0f, 0.0f});
  std::vector<std::unique_ptr<IExecutionProvider>> providers;
  providers.push_back(DefaultCpuExecutionProvider());
  test.Run(OpTester::ExpectResult::kExpectFailure, "state length must be <= INT_MAX", {}, nullptr, &providers);
}

TEST(CausalConvWithStateTest, StaticShapesRejectStateLengthAboveIntMax) {
  // Same overflow as above, but with static shapes. Shape inference leaves the state length unset,
  // so the kernel returns an error status instead of aborting in builds without exceptions.
  OpTester test("CausalConvWithState", 1, kMSDomain);
  test.AddAttribute<int64_t>("dilation", 1431655766);
  test.AddInput<float>("input", {1, 1, 1}, {1.0f});
  test.AddInput<float>("weight", {1, 1, 4}, {1.0f, 1.0f, 1.0f, 1.0f});
  test.AddOutput<float>("output", {1, 1, 1}, {0.0f});
  test.AddOutput<float>("present", {1, 1, 2}, {0.0f, 0.0f});
  std::vector<std::unique_ptr<IExecutionProvider>> providers;
  providers.push_back(DefaultCpuExecutionProvider());
  test.Run(OpTester::ExpectResult::kExpectFailure, "state length must be <= INT_MAX", {}, nullptr, &providers);
}

TEST(CausalConvWithStateTest, CpuRejectsBatchSizeAboveIntMax) {
  // A batch of 2^32 + 1 would wrap to 1 if narrowed to int; L = 0 keeps the input empty.
  constexpr int64_t batch_size = (int64_t{1} << 32) + 1;
  OpTester test("CausalConvWithState", 1, kMSDomain);
  test.AddShapeToTensorData(false);
  test.AddInput<float>("input", {batch_size, 1, 0}, {});
  test.AddInput<float>("weight", {1, 1, 2}, {1.0f, 1.0f});
  test.AddOutput<float>("output", {batch_size, 1, 0}, {});
  test.AddOutput<float>("present", {1, 1, 1}, {0.0f});
  std::vector<std::unique_ptr<IExecutionProvider>> providers;
  providers.push_back(DefaultCpuExecutionProvider());
  test.Run(OpTester::ExpectResult::kExpectFailure, "batch size and channels must be <= INT_MAX", {}, nullptr,
           &providers);
}

TEST(CausalConvWithStateTest, EmptyTrailingStateUpdateOutputIsOmitted) {
  OpTester test("CausalConvWithState", 1, kMSDomain);
  test.AddAttribute<std::string>("activation", "none");
  test.AddInput<float>("input", {1, 1, 2}, {1.0f, 2.0f});
  test.AddInput<float>("weight", {1, 1, 2}, {1.0f, 1.0f});
  test.AddOptionalInputEdge<float>();
  test.AddOptionalInputEdge<float>();
  test.AddOutput<float>("output", {1, 1, 2}, {1.0f, 3.0f});
  test.AddOutput<float>("present", {1, 1, 1}, {2.0f});
  test.AddOptionalOutputEdge<float>();
  test.Run();
}

TEST(CausalConvWithStateTest, BasicNoStateNoBias) {
  // B=1, D=2, L=4, K=3, activation=none
  int batch_size = 1, channels = 2, input_length = 4, kernel_size = 3;

  // Input: (1, 2, 4)
  std::vector<float> input_data = {
      1.0f, 2.0f, 3.0f, 4.0f,   // channel 0
      0.5f, 1.5f, 2.5f, 3.5f};  // channel 1

  // Weight: (2, 1, 3)
  std::vector<float> weight_data = {
      0.1f, 0.2f, 0.3f,   // channel 0 kernel
      0.4f, 0.5f, 0.6f};  // channel 1 kernel

  RunCausalConvWithStateTests(
      input_data, weight_data, nullptr, nullptr,
      batch_size, channels, input_length, kernel_size, "none");
}

TEST(CausalConvWithStateTest, BasicWithBias) {
  // B=1, D=2, L=4, K=3, activation=none
  int batch_size = 1, channels = 2, input_length = 4, kernel_size = 3;

  std::vector<float> input_data = {
      1.0f, 2.0f, 3.0f, 4.0f,
      0.5f, 1.5f, 2.5f, 3.5f};
  std::vector<float> weight_data = {
      0.1f, 0.2f, 0.3f,
      0.4f, 0.5f, 0.6f};
  std::vector<float> bias_data = {0.1f, -0.2f};

  RunCausalConvWithStateTests(
      input_data, weight_data, &bias_data, nullptr,
      batch_size, channels, input_length, kernel_size, "none");
}

TEST(CausalConvWithStateTest, BasicWithState) {
  // B=1, D=2, L=3, K=3, activation=none
  int batch_size = 1, channels = 2, input_length = 3, kernel_size = 3;

  std::vector<float> input_data = {
      1.0f, 2.0f, 3.0f,
      0.5f, 1.5f, 2.5f};
  std::vector<float> weight_data = {
      0.1f, 0.2f, 0.3f,
      0.4f, 0.5f, 0.6f};
  // State: (1, 2, 2) - kernel_size - 1 = 2
  std::vector<float> conv_state_data = {
      -1.0f, 0.5f,   // channel 0 state
      0.3f, -0.7f};  // channel 1 state

  RunCausalConvWithStateTests(
      input_data, weight_data, nullptr, &conv_state_data,
      batch_size, channels, input_length, kernel_size, "none");
}

TEST(CausalConvWithStateTest, WithStateAndBias) {
  // B=1, D=2, L=3, K=3, activation=none
  int batch_size = 1, channels = 2, input_length = 3, kernel_size = 3;

  std::vector<float> input_data = {
      1.0f, 2.0f, 3.0f,
      0.5f, 1.5f, 2.5f};
  std::vector<float> weight_data = {
      0.1f, 0.2f, 0.3f,
      0.4f, 0.5f, 0.6f};
  std::vector<float> bias_data = {0.1f, -0.2f};
  std::vector<float> conv_state_data = {
      -1.0f, 0.5f,
      0.3f, -0.7f};

  RunCausalConvWithStateTests(
      input_data, weight_data, &bias_data, &conv_state_data,
      batch_size, channels, input_length, kernel_size, "none");
}

// =============================================================================
// SiLU activation tests
// =============================================================================

TEST(CausalConvWithStateTest, SiluActivationNoState) {
  int batch_size = 1, channels = 2, input_length = 4, kernel_size = 3;

  std::vector<float> input_data = {
      1.0f, 2.0f, 3.0f, 4.0f,
      0.5f, 1.5f, 2.5f, 3.5f};
  std::vector<float> weight_data = {
      0.1f, 0.2f, 0.3f,
      0.4f, 0.5f, 0.6f};

  RunCausalConvWithStateTests(
      input_data, weight_data, nullptr, nullptr,
      batch_size, channels, input_length, kernel_size, "silu");
}

TEST(CausalConvWithStateTest, SiluActivationWithState) {
  int batch_size = 1, channels = 2, input_length = 3, kernel_size = 3;

  std::vector<float> input_data = {
      1.0f, 2.0f, 3.0f,
      0.5f, 1.5f, 2.5f};
  std::vector<float> weight_data = {
      0.1f, 0.2f, 0.3f,
      0.4f, 0.5f, 0.6f};
  std::vector<float> conv_state_data = {
      -1.0f, 0.5f,
      0.3f, -0.7f};

  RunCausalConvWithStateTests(
      input_data, weight_data, nullptr, &conv_state_data,
      batch_size, channels, input_length, kernel_size, "silu");
}

TEST(CausalConvWithStateTest, SiluActivationWithBiasAndState) {
  int batch_size = 1, channels = 2, input_length = 4, kernel_size = 3;

  std::vector<float> input_data = {
      1.0f, 2.0f, 3.0f, 4.0f,
      0.5f, 1.5f, 2.5f, 3.5f};
  std::vector<float> weight_data = {
      0.1f, 0.2f, 0.3f,
      0.4f, 0.5f, 0.6f};
  std::vector<float> bias_data = {0.1f, -0.2f};
  std::vector<float> conv_state_data = {
      -1.0f, 0.5f,
      0.3f, -0.7f};

  RunCausalConvWithStateTests(
      input_data, weight_data, &bias_data, &conv_state_data,
      batch_size, channels, input_length, kernel_size, "silu");
}

// =============================================================================
// Kernel size variations
// =============================================================================

TEST(CausalConvWithStateTest, KernelSize2) {
  int batch_size = 1, channels = 2, input_length = 4, kernel_size = 2;

  std::vector<float> input_data = {
      1.0f, 2.0f, 3.0f, 4.0f,
      0.5f, 1.5f, 2.5f, 3.5f};
  std::vector<float> weight_data = {
      0.3f, 0.7f,
      0.4f, 0.6f};
  // State: (1, 2, 1) - kernel_size - 1 = 1
  std::vector<float> conv_state_data = {0.5f, -0.3f};

  RunCausalConvWithStateTests(
      input_data, weight_data, nullptr, &conv_state_data,
      batch_size, channels, input_length, kernel_size, "silu");
}

TEST(CausalConvWithStateTest, KernelSize4) {
  int batch_size = 1, channels = 1, input_length = 5, kernel_size = 4;

  std::vector<float> input_data = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f};
  std::vector<float> weight_data = {0.1f, 0.2f, 0.3f, 0.4f};
  // State: (1, 1, 3)
  std::vector<float> conv_state_data = {-1.0f, 0.0f, 0.5f};

  RunCausalConvWithStateTests(
      input_data, weight_data, nullptr, &conv_state_data,
      batch_size, channels, input_length, kernel_size, "none");
}

// =============================================================================
// Batch size > 1
// =============================================================================

TEST(CausalConvWithStateTest, MultiBatch) {
  int batch_size = 2, channels = 2, input_length = 3, kernel_size = 3;

  // Input: (2, 2, 3)
  std::vector<float> input_data = {
      // Batch 0
      1.0f, 2.0f, 3.0f,  // ch 0
      0.5f, 1.5f, 2.5f,  // ch 1
      // Batch 1
      -1.0f, 0.0f, 1.0f,  // ch 0
      0.2f, 0.4f, 0.6f};  // ch 1

  std::vector<float> weight_data = {
      0.1f, 0.2f, 0.3f,
      0.4f, 0.5f, 0.6f};

  std::vector<float> bias_data = {0.1f, -0.1f};

  // State: (2, 2, 2)
  std::vector<float> conv_state_data = {
      // Batch 0
      -0.5f, 0.5f,  // ch 0
      0.3f, -0.3f,  // ch 1
      // Batch 1
      0.1f, -0.1f,  // ch 0
      0.7f, 0.8f};  // ch 1

  RunCausalConvWithStateTests(
      input_data, weight_data, &bias_data, &conv_state_data,
      batch_size, channels, input_length, kernel_size, "silu");
}

// =============================================================================
// Single token decode (L=1) - the primary use case for incremental decoding
// =============================================================================

TEST(CausalConvWithStateTest, SingleTokenDecode) {
  int batch_size = 1, channels = 4, input_length = 1, kernel_size = 4;

  // Input: (1, 4, 1)
  std::vector<float> input_data = {0.5f, -0.3f, 1.2f, 0.8f};

  // Weight: (4, 1, 4)
  std::vector<float> weight_data = {
      0.1f, 0.2f, 0.3f, 0.4f,
      0.5f, 0.6f, 0.7f, 0.8f,
      -0.1f, -0.2f, 0.1f, 0.2f,
      0.3f, 0.3f, 0.3f, 0.3f};

  std::vector<float> bias_data = {0.0f, 0.1f, -0.1f, 0.0f};

  // State: (1, 4, 3) - carrying the last 3 values per channel
  std::vector<float> conv_state_data = {
      1.0f, 2.0f, 3.0f,     // ch 0
      -1.0f, 0.0f, 1.0f,    // ch 1
      0.5f, 0.5f, 0.5f,     // ch 2
      -0.2f, 0.4f, -0.6f};  // ch 3

  RunCausalConvWithStateTests(
      input_data, weight_data, &bias_data, &conv_state_data,
      batch_size, channels, input_length, kernel_size, "silu");
}

TEST(CausalConvWithStateTest, SingleTokenDecodeMultiBatch) {
  int batch_size = 2, channels = 2, input_length = 1, kernel_size = 3;

  // Input: (2, 2, 1)
  std::vector<float> input_data = {
      0.5f,   // B0, ch 0
      -0.3f,  // B0, ch 1
      1.2f,   // B1, ch 0
      0.8f};  // B1, ch 1

  std::vector<float> weight_data = {
      0.1f, 0.2f, 0.3f,
      0.4f, 0.5f, 0.6f};

  // State: (2, 2, 2)
  std::vector<float> conv_state_data = {
      1.0f, 2.0f,    // B0, ch 0
      -1.0f, 0.0f,   // B0, ch 1
      0.5f, 0.5f,    // B1, ch 0
      -0.2f, 0.4f};  // B1, ch 1

  RunCausalConvWithStateTests(
      input_data, weight_data, nullptr, &conv_state_data,
      batch_size, channels, input_length, kernel_size, "silu");
}

// =============================================================================
// State continuity test: verify that present_state from one call can be used
// as conv_state for the next call (simulating autoregressive decode)
// =============================================================================

TEST(CausalConvWithStateTest, StateContinuity) {
  // Process a sequence of single tokens and verify state propagation
  int batch_size = 1, channels = 1, kernel_size = 3;
  int input_length = 1;

  std::vector<float> weight_data = {0.2f, 0.3f, 0.5f};
  std::vector<float> bias_data = {0.1f};

  // Initial state: zeros
  std::vector<float> conv_state = {0.0f, 0.0f};

  // First token
  std::vector<float> input1 = {1.0f};
  std::vector<float> expected_output1;
  std::vector<float> expected_state1;
  CausalConvWithStateReference(input1, weight_data, &bias_data, &conv_state,
                               expected_output1, expected_state1,
                               batch_size, channels, input_length, kernel_size, "none");

  RunCausalConvWithStateTest(input1, weight_data, &bias_data, &conv_state,
                             expected_output1, expected_state1,
                             batch_size, channels, input_length, kernel_size, "none",
                             TensorType::kFloat);

  // Second token, using present_state from first as conv_state
  std::vector<float> input2 = {2.0f};
  std::vector<float> expected_output2;
  std::vector<float> expected_state2;
  CausalConvWithStateReference(input2, weight_data, &bias_data, &expected_state1,
                               expected_output2, expected_state2,
                               batch_size, channels, input_length, kernel_size, "none");

  RunCausalConvWithStateTest(input2, weight_data, &bias_data, &expected_state1,
                             expected_output2, expected_state2,
                             batch_size, channels, input_length, kernel_size, "none",
                             TensorType::kFloat);

  // Third token
  std::vector<float> input3 = {3.0f};
  std::vector<float> expected_output3;
  std::vector<float> expected_state3;
  CausalConvWithStateReference(input3, weight_data, &bias_data, &expected_state2,
                               expected_output3, expected_state3,
                               batch_size, channels, input_length, kernel_size, "none");

  RunCausalConvWithStateTest(input3, weight_data, &bias_data, &expected_state2,
                             expected_output3, expected_state3,
                             batch_size, channels, input_length, kernel_size, "none",
                             TensorType::kFloat);

  // The present_state after processing [1, 2, 3] should be [2, 3]
  EXPECT_NEAR(expected_state3[0], 2.0f, 1e-5f);
  EXPECT_NEAR(expected_state3[1], 3.0f, 1e-5f);
}

// =============================================================================
// Equivalence test: sequence processing should match token-by-token with state
// =============================================================================

TEST(CausalConvWithStateTest, SequenceVsTokenByToken) {
  int batch_size = 1, channels = 2, kernel_size = 3;

  std::vector<float> weight_data = {
      0.1f, 0.2f, 0.3f,
      0.4f, 0.5f, 0.6f};
  std::vector<float> bias_data = {0.05f, -0.05f};

  // Initial state: zeros
  std::vector<float> conv_state = {0.0f, 0.0f, 0.0f, 0.0f};  // (1, 2, 2)

  // Full sequence: length 4
  std::vector<float> full_input = {
      1.0f, 2.0f, 3.0f, 4.0f,   // ch 0
      0.5f, 1.5f, 2.5f, 3.5f};  // ch 1

  // Process full sequence at once
  std::vector<float> full_output;
  std::vector<float> full_final_state;
  CausalConvWithStateReference(full_input, weight_data, &bias_data, &conv_state,
                               full_output, full_final_state,
                               batch_size, channels, 4, kernel_size, "none");

  // Process token by token
  std::vector<float> current_state = conv_state;
  std::vector<float> token_outputs;

  for (int t = 0; t < 4; ++t) {
    // Extract single token: (1, 2, 1)
    std::vector<float> token_input = {
        full_input[0 * 4 + t],   // ch 0
        full_input[1 * 4 + t]};  // ch 1

    std::vector<float> token_output;
    std::vector<float> next_state;
    CausalConvWithStateReference(token_input, weight_data, &bias_data, &current_state,
                                 token_output, next_state,
                                 batch_size, channels, 1, kernel_size, "none");

    // Collect outputs
    for (int d = 0; d < channels; ++d) {
      token_outputs.push_back(token_output[d]);
    }
    current_state = next_state;
  }

  // Rearrange token_outputs from (T, D) to (D, T) layout for comparison
  std::vector<float> token_outputs_dlt(channels * 4);
  for (int t = 0; t < 4; ++t) {
    for (int d = 0; d < channels; ++d) {
      token_outputs_dlt[d * 4 + t] = token_outputs[t * channels + d];
    }
  }

  // Compare outputs
  for (int i = 0; i < channels * 4; ++i) {
    EXPECT_NEAR(full_output[i], token_outputs_dlt[i], 1e-5f)
        << "Mismatch at index " << i;
  }

  // Compare final states
  for (int i = 0; i < channels * 2; ++i) {
    EXPECT_NEAR(full_final_state[i], current_state[i], 1e-5f)
        << "State mismatch at index " << i;
  }
}

// =============================================================================
// Larger dimension test with realistic sizes
// =============================================================================

TEST(CausalConvWithStateTest, LargerDimensions) {
  int batch_size = 2, channels = 8, input_length = 16, kernel_size = 4;

  // Generate test data with a simple pattern
  std::vector<float> input_data(batch_size * channels * input_length);
  for (int i = 0; i < static_cast<int>(input_data.size()); ++i) {
    input_data[i] = std::sin(static_cast<float>(i) * 0.1f);
  }

  std::vector<float> weight_data(channels * kernel_size);
  for (int i = 0; i < static_cast<int>(weight_data.size()); ++i) {
    weight_data[i] = std::cos(static_cast<float>(i) * 0.2f) * 0.5f;
  }

  std::vector<float> bias_data(channels);
  for (int i = 0; i < channels; ++i) {
    bias_data[i] = 0.01f * static_cast<float>(i);
  }

  int state_length = kernel_size - 1;
  std::vector<float> conv_state_data(batch_size * channels * state_length);
  for (int i = 0; i < static_cast<int>(conv_state_data.size()); ++i) {
    conv_state_data[i] = std::sin(static_cast<float>(i) * 0.3f) * 0.5f;
  }

  RunCausalConvWithStateTests(
      input_data, weight_data, &bias_data, &conv_state_data,
      batch_size, channels, input_length, kernel_size, "silu");
}

// =============================================================================
// Dilation tests
//
// dilation spaces the kernel taps along the causal axis: output position t reads input positions
// t - (K - 1 - j) * dilation for tap j, so the carry state grows to (K - 1) * dilation.
// =============================================================================

TEST(CausalConvWithStateTest, DilatedNoState) {
  // B=1, D=2, L=6, K=3, dilation=2 -> receptive field spans 4 positions back
  int batch_size = 1, channels = 2, input_length = 6, kernel_size = 3, dilation = 2;

  std::vector<float> input_data = {
      1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f,
      0.5f, 1.5f, 2.5f, 3.5f, 4.5f, 5.5f};
  std::vector<float> weight_data = {
      0.1f, 0.2f, 0.3f,
      0.4f, 0.5f, 0.6f};

  RunCausalConvWithStateTests(
      input_data, weight_data, nullptr, nullptr,
      batch_size, channels, input_length, kernel_size, "none", dilation);
}

TEST(CausalConvWithStateTest, DilatedWithStateAndBias) {
  // K=3, dilation=2 -> state length is (3 - 1) * 2 = 4
  int batch_size = 2, channels = 2, input_length = 5, kernel_size = 3, dilation = 2;

  std::vector<float> input_data(batch_size * channels * input_length);
  for (int i = 0; i < static_cast<int>(input_data.size()); ++i) {
    input_data[i] = std::sin(static_cast<float>(i) * 0.4f);
  }
  std::vector<float> weight_data = {
      0.1f, 0.2f, 0.3f,
      0.4f, 0.5f, 0.6f};
  std::vector<float> bias_data = {0.05f, -0.05f};

  const int state_length = (kernel_size - 1) * dilation;
  std::vector<float> conv_state_data(batch_size * channels * state_length);
  for (int i = 0; i < static_cast<int>(conv_state_data.size()); ++i) {
    conv_state_data[i] = std::cos(static_cast<float>(i) * 0.25f) * 0.5f;
  }

  RunCausalConvWithStateTests(
      input_data, weight_data, &bias_data, &conv_state_data,
      batch_size, channels, input_length, kernel_size, "silu", dilation);
}

TEST(CausalConvWithStateTest, DilatedSingleTokenDecode) {
  // L=1 exercises the decode path; dilation != 1 must fall back off the fixed-K specializations.
  int batch_size = 1, channels = 2, input_length = 1, kernel_size = 3, dilation = 3;

  std::vector<float> input_data = {1.0f, -2.0f};
  std::vector<float> weight_data = {
      0.1f, 0.2f, 0.3f,
      0.4f, 0.5f, 0.6f};
  // state length is (3 - 1) * 3 = 6
  std::vector<float> conv_state_data = {
      0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f,
      -0.1f, -0.2f, -0.3f, -0.4f, -0.5f, -0.6f};

  RunCausalConvWithStateTests(
      input_data, weight_data, nullptr, &conv_state_data,
      batch_size, channels, input_length, kernel_size, "none", dilation);
}

TEST(CausalConvWithStateTest, DilatedLargerDimensions) {
  int batch_size = 2, channels = 8, input_length = 16, kernel_size = 4, dilation = 2;

  std::vector<float> input_data(batch_size * channels * input_length);
  for (int i = 0; i < static_cast<int>(input_data.size()); ++i) {
    input_data[i] = std::sin(static_cast<float>(i) * 0.1f);
  }
  std::vector<float> weight_data(channels * kernel_size);
  for (int i = 0; i < static_cast<int>(weight_data.size()); ++i) {
    weight_data[i] = std::cos(static_cast<float>(i) * 0.2f) * 0.5f;
  }
  std::vector<float> bias_data(channels);
  for (int i = 0; i < channels; ++i) {
    bias_data[i] = 0.01f * static_cast<float>(i);
  }

  const int state_length = (kernel_size - 1) * dilation;
  std::vector<float> conv_state_data(batch_size * channels * state_length);
  for (int i = 0; i < static_cast<int>(conv_state_data.size()); ++i) {
    conv_state_data[i] = std::sin(static_cast<float>(i) * 0.3f) * 0.5f;
  }

  RunCausalConvWithStateTests(
      input_data, weight_data, &bias_data, &conv_state_data,
      batch_size, channels, input_length, kernel_size, "silu", dilation);
}

// dilation=1 must stay byte-for-byte the undilated behavior so pre-existing models are unaffected.
TEST(CausalConvWithStateTest, DilationOneMatchesDefault) {
  int batch_size = 1, channels = 2, input_length = 4, kernel_size = 3;

  std::vector<float> input_data = {
      1.0f, 2.0f, 3.0f, 4.0f,
      0.5f, 1.5f, 2.5f, 3.5f};
  std::vector<float> weight_data = {
      0.1f, 0.2f, 0.3f,
      0.4f, 0.5f, 0.6f};
  std::vector<float> conv_state_data = {-1.0f, 0.5f, 0.3f, -0.7f};

  std::vector<float> expected_output;
  std::vector<float> expected_state;
  CausalConvWithStateReference(input_data, weight_data, nullptr, &conv_state_data,
                               expected_output, expected_state,
                               batch_size, channels, input_length, kernel_size, "none");

  // Explicit dilation=1 against the reference computed without any dilation.
  RunCausalConvWithStateTest(
      input_data, weight_data, nullptr, &conv_state_data,
      expected_output, expected_state,
      batch_size, channels, input_length, kernel_size, "none",
      TensorType::kFloat, /*dilation=*/1);
}

// A dilated prefill must produce the same result as feeding the same tokens one at a time.
TEST(CausalConvWithStateTest, DilatedSequenceVsTokenByToken) {
  int batch_size = 1, channels = 2, kernel_size = 3, dilation = 2;
  const int seq_len = 5;
  const int state_length = (kernel_size - 1) * dilation;

  std::vector<float> weight_data = {
      0.1f, 0.2f, 0.3f,
      0.4f, 0.5f, 0.6f};
  std::vector<float> bias_data = {0.05f, -0.05f};
  std::vector<float> conv_state(batch_size * channels * state_length, 0.0f);

  std::vector<float> full_input = {
      1.0f, 2.0f, 3.0f, 4.0f, 5.0f,
      0.5f, 1.5f, 2.5f, 3.5f, 4.5f};

  std::vector<float> full_output;
  std::vector<float> full_final_state;
  CausalConvWithStateReference(full_input, weight_data, &bias_data, &conv_state,
                               full_output, full_final_state,
                               batch_size, channels, seq_len, kernel_size, "none", dilation);

  std::vector<float> current_state = conv_state;
  std::vector<float> token_outputs;
  for (int t = 0; t < seq_len; ++t) {
    std::vector<float> token_input = {full_input[0 * seq_len + t], full_input[1 * seq_len + t]};
    std::vector<float> token_output;
    std::vector<float> next_state;
    CausalConvWithStateReference(token_input, weight_data, &bias_data, &current_state,
                                 token_output, next_state,
                                 batch_size, channels, 1, kernel_size, "none", dilation);
    for (int d = 0; d < channels; ++d) {
      token_outputs.push_back(token_output[d]);
    }
    current_state = next_state;
  }

  for (int t = 0; t < seq_len; ++t) {
    for (int d = 0; d < channels; ++d) {
      EXPECT_NEAR(full_output[d * seq_len + t], token_outputs[t * channels + d], 1e-5f)
          << "Mismatch at token " << t << " channel " << d;
    }
  }
  for (int i = 0; i < channels * state_length; ++i) {
    EXPECT_NEAR(full_final_state[i], current_state[i], 1e-5f) << "State mismatch at index " << i;
  }

  // The reference chain above is what the kernels are checked against, so verify the kernel too.
  RunCausalConvWithStateTests(full_input, weight_data, &bias_data, &conv_state,
                              batch_size, channels, seq_len, kernel_size, "none", dilation);
}

// =============================================================================
// channels_last tests
//
// channels_last = 1 consumes the (batch_size, sequence_length, ...channels) layout that a
// short-convolution block naturally produces, so the graph does not need a Transpose before and
// after the op. The tests below feed the same numbers through both layouts and compare against
// the same channels-first reference.
// =============================================================================

TEST(CausalConvWithStateTest, ChannelsLastNoState) {
  int batch_size = 2, channels = 3, input_length = 4, kernel_size = 3;

  std::vector<float> input_data(static_cast<size_t>(batch_size) * channels * input_length);
  for (size_t i = 0; i < input_data.size(); ++i) {
    input_data[i] = 0.5f * std::sin(static_cast<float>(i) * 0.37f);
  }
  std::vector<float> weight_data(static_cast<size_t>(channels) * kernel_size);
  for (size_t i = 0; i < weight_data.size(); ++i) {
    weight_data[i] = 0.25f * std::cos(static_cast<float>(i) * 0.21f);
  }

  RunCausalConvWithStateTests(input_data, weight_data, nullptr, nullptr,
                              batch_size, channels, input_length, kernel_size, "none", 1,
                              /*channels_last=*/true);
}

TEST(CausalConvWithStateTest, ChannelsLastWithStateAndBias) {
  int batch_size = 2, channels = 3, input_length = 5, kernel_size = 3;
  int state_length = kernel_size - 1;

  std::vector<float> input_data(static_cast<size_t>(batch_size) * channels * input_length);
  for (size_t i = 0; i < input_data.size(); ++i) {
    input_data[i] = 0.5f * std::sin(static_cast<float>(i) * 0.29f);
  }
  std::vector<float> weight_data(static_cast<size_t>(channels) * kernel_size);
  for (size_t i = 0; i < weight_data.size(); ++i) {
    weight_data[i] = 0.25f * std::cos(static_cast<float>(i) * 0.21f);
  }
  std::vector<float> bias_data(channels);
  for (int c = 0; c < channels; ++c) bias_data[c] = 0.01f * static_cast<float>(c) - 0.02f;
  std::vector<float> conv_state(static_cast<size_t>(batch_size) * channels * state_length);
  for (size_t i = 0; i < conv_state.size(); ++i) {
    conv_state[i] = 0.1f * std::cos(static_cast<float>(i) * 0.3f);
  }

  RunCausalConvWithStateTests(input_data, weight_data, &bias_data, &conv_state,
                              batch_size, channels, input_length, kernel_size, "silu", 1,
                              /*channels_last=*/true);
}

// sequence_length == 1 is the decode step. In this layout a token's channels are contiguous, so
// the decode path reads one dense row per sequence.
TEST(CausalConvWithStateTest, ChannelsLastSingleTokenDecode) {
  int batch_size = 2, channels = 4, input_length = 1, kernel_size = 4;
  int state_length = kernel_size - 1;

  std::vector<float> input_data(static_cast<size_t>(batch_size) * channels);
  for (size_t i = 0; i < input_data.size(); ++i) input_data[i] = 0.3f * static_cast<float>(i) - 0.5f;
  std::vector<float> weight_data(static_cast<size_t>(channels) * kernel_size);
  for (size_t i = 0; i < weight_data.size(); ++i) {
    weight_data[i] = 0.2f * std::cos(static_cast<float>(i) * 0.4f);
  }
  std::vector<float> conv_state(static_cast<size_t>(batch_size) * channels * state_length);
  for (size_t i = 0; i < conv_state.size(); ++i) conv_state[i] = 0.05f * static_cast<float>(i) - 0.1f;

  RunCausalConvWithStateTests(input_data, weight_data, nullptr, &conv_state,
                              batch_size, channels, input_length, kernel_size, "silu", 1,
                              /*channels_last=*/true);
}

TEST(CausalConvWithStateTest, ChannelsLastDilated) {
  int batch_size = 1, channels = 3, input_length = 6, kernel_size = 3, dilation = 2;
  int state_length = (kernel_size - 1) * dilation;

  std::vector<float> input_data(static_cast<size_t>(batch_size) * channels * input_length);
  for (size_t i = 0; i < input_data.size(); ++i) {
    input_data[i] = 0.4f * std::sin(static_cast<float>(i) * 0.51f);
  }
  std::vector<float> weight_data(static_cast<size_t>(channels) * kernel_size);
  for (size_t i = 0; i < weight_data.size(); ++i) {
    weight_data[i] = 0.3f * std::cos(static_cast<float>(i) * 0.17f);
  }
  std::vector<float> conv_state(static_cast<size_t>(batch_size) * channels * state_length);
  for (size_t i = 0; i < conv_state.size(); ++i) conv_state[i] = 0.07f * static_cast<float>(i) - 0.2f;

  RunCausalConvWithStateTests(input_data, weight_data, nullptr, &conv_state,
                              batch_size, channels, input_length, kernel_size, "silu", dilation,
                              /*channels_last=*/true);
}

// A short-convolution block that keeps hyper-connections and hidden size as separate axes feeds
// (batch, sequence, hc_mult, hidden) directly: every trailing axis is a channel axis, so the
// caller needs no Reshape either.
TEST(CausalConvWithStateTest, ChannelsLastMultipleChannelAxes) {
  int batch_size = 2, hc_mult = 2, hidden = 3, input_length = 4, kernel_size = 3;
  int channels = hc_mult * hidden;
  int state_length = kernel_size - 1;

  std::vector<float> input_data(static_cast<size_t>(batch_size) * channels * input_length);
  for (size_t i = 0; i < input_data.size(); ++i) {
    input_data[i] = 0.35f * std::sin(static_cast<float>(i) * 0.23f);
  }
  std::vector<float> weight_data(static_cast<size_t>(channels) * kernel_size);
  for (size_t i = 0; i < weight_data.size(); ++i) {
    weight_data[i] = 0.25f * std::cos(static_cast<float>(i) * 0.31f);
  }
  std::vector<float> bias_data(channels);
  for (int c = 0; c < channels; ++c) bias_data[c] = 0.02f * static_cast<float>(c) - 0.05f;
  std::vector<float> conv_state(static_cast<size_t>(batch_size) * channels * state_length);
  for (size_t i = 0; i < conv_state.size(); ++i) conv_state[i] = 0.04f * static_cast<float>(i) - 0.15f;

  const std::vector<int64_t> channel_dims = {hc_mult, hidden};
  RunCausalConvWithStateTests(input_data, weight_data, &bias_data, &conv_state,
                              batch_size, channels, input_length, kernel_size, "silu", 1,
                              /*channels_last=*/true, &channel_dims);
}

// channels_last only defines a 1-D causal axis, so it must be rejected for ndim != 1 rather than
// silently reinterpreting the trailing axes.
TEST(CausalConvWithStateTest, ChannelsLastRejectsNdimAboveOne) {
  OpTester test("CausalConvWithState", 1, onnxruntime::kMSDomain);
  test.AddAttribute<std::string>("activation", "none");
  test.AddAttribute<int64_t>("channels_last", 1);
  test.AddAttribute<int64_t>("ndim", 2);
  test.AddInput<float>("input", {1, 2, 1}, {1.0f, 2.0f});
  test.AddInput<float>("weight", {1, 1, 2}, {0.5f, 0.25f});
  test.AddOptionalInputEdge<float>();
  test.AddOptionalInputEdge<float>();
  test.AddOutput<float>("output", {1, 2, 1}, {0.5f, 1.25f});
  test.AddOutput<float>("present_state", {1, 1, 1}, {2.0f});
  test.Run(OpTester::ExpectResult::kExpectFailure, "");
}

TEST(CausalConvWithStateTest, ChannelsLastOutOfRangeIsRejected) {
  OpTester test("CausalConvWithState", 1, onnxruntime::kMSDomain);
  test.AddAttribute<std::string>("activation", "none");
  test.AddAttribute<int64_t>("channels_last", 2);
  test.AddInput<float>("input", {1, 2, 1}, {1.0f, 2.0f});
  test.AddInput<float>("weight", {1, 1, 2}, {0.5f, 0.25f});
  test.AddOptionalInputEdge<float>();
  test.AddOptionalInputEdge<float>();
  test.AddOutput<float>("output", {1, 2, 1}, {0.5f, 1.25f});
  test.AddOutput<float>("present_state", {1, 1, 1}, {2.0f});
  test.Run(OpTester::ExpectResult::kExpectFailure, "channels_last must be 0 or 1");
}

TEST(CausalConvWithStateTest, DilationBelowOneIsRejected) {
  OpTester test("CausalConvWithState", 1, onnxruntime::kMSDomain);
  test.AddAttribute<std::string>("activation", "none");
  test.AddAttribute<int64_t>("dilation", 0);
  test.AddInput<float>("input", {1, 1, 2}, {1.0f, 2.0f});
  test.AddInput<float>("weight", {1, 1, 2}, {0.5f, 0.25f});
  test.AddOptionalInputEdge<float>();
  test.AddOptionalInputEdge<float>();
  test.AddOutput<float>("output", {1, 1, 2}, {0.5f, 1.25f});
  test.AddOutput<float>("present_state", {1, 1, 1}, {2.0f});
  test.Run(OpTester::ExpectResult::kExpectFailure, "dilation must be >= 1");
}

TEST(CausalConvWithStateTest, DilationAboveIntMaxIsRejected) {
  OpTester test("CausalConvWithState", 1, onnxruntime::kMSDomain);
  test.AddShapeToTensorData(false);
  test.AddAttribute<std::string>("activation", "none");
  test.AddAttribute<int64_t>("dilation", static_cast<int64_t>(std::numeric_limits<int>::max()) + 1);
  test.AddInput<float>("input", {1, 1, 2}, {1.0f, 2.0f});
  test.AddInput<float>("weight", {1, 1, 2}, {0.5f, 0.25f});
  test.AddOptionalInputEdge<float>();
  test.AddOptionalInputEdge<float>();
  test.AddOutput<float>("output", {1, 1, 2}, {0.5f, 1.25f});
  test.AddOutput<float>("present_state", {1, 1, 1}, {2.0f});
  test.Run(OpTester::ExpectResult::kExpectFailure, "dilation must be <= INT_MAX");
}

// The state tensors grow linearly with state_window, so the schema caps it at 32.
TEST(CausalConvWithStateTest, StateWindowAboveMaxIsRejected) {
  OpTester test("CausalConvWithState", 1, onnxruntime::kMSDomain);
  test.AddAttribute<std::string>("activation", "none");
  test.AddAttribute<int64_t>("state_window", 33);
  test.AddInput<float>("input", {1, 1, 2}, {1.0f, 2.0f});
  test.AddInput<float>("weight", {1, 1, 2}, {0.5f, 0.25f});
  test.AddOptionalInputEdge<float>();
  test.AddOptionalInputEdge<float>();
  test.AddOutput<float>("output", {1, 1, 2}, {0.5f, 1.25f});
  test.AddOutput<float>("present_state", {33, 1, 1, 1}, std::vector<float>(33, 0.0f));
  test.Run(OpTester::ExpectResult::kExpectFailure, "state_window must be in [0, 32]");
}

// These tests exercise shape inference which uses fail_shape_inference (throws InferenceError).
// In no-exception builds, fail_shape_inference calls abort(), so these tests must be skipped.
#ifndef ORT_NO_EXCEPTIONS
// ndim outside [1, 3] range is rejected.
TEST(CausalConvWithStateTest, NdimOutOfRangeIsRejected) {
  OpTester test("CausalConvWithState", 1, onnxruntime::kMSDomain);
  test.AddAttribute<std::string>("activation", "none");
  test.AddAttribute<int64_t>("ndim", 4);
  test.AddInput<float>("input", {1, 1, 2}, {1.0f, 2.0f});
  test.AddInput<float>("weight", {1, 1, 2}, {0.5f, 0.25f});
  test.AddOptionalInputEdge<float>();  // bias
  test.AddOptionalInputEdge<float>();  // past_state
  test.AddOutput<float>("output", {1, 1, 2}, {0.0f, 0.0f});
  test.AddOutput<float>("present_state", {1, 1, 1}, {0.0f});
  test.Run(OpTester::ExpectResult::kExpectFailure, "ndim must be 1, 2, or 3");
}

// With ndim=2 the channels-first input must have rank ndim + 2 == 4
TEST(CausalConvWithStateTest, InputRankMismatchIsRejected) {
  OpTester test("CausalConvWithState", 1, onnxruntime::kMSDomain);
  test.AddAttribute<std::string>("activation", "none");
  test.AddAttribute<int64_t>("ndim", 2);
  test.AddInput<float>("input", {1, 1, 2}, {1.0f, 2.0f});
  test.AddInput<float>("weight", {1, 1, 2, 2}, {0.5f, 0.25f, 0.5f, 0.25f});
  test.AddOptionalInputEdge<float>();  // bias
  test.AddOptionalInputEdge<float>();  // past_state
  test.AddOutput<float>("output", {1, 1, 2}, {0.0f, 0.0f});
  test.AddOutput<float>("present_state", {1, 1, 1}, {0.0f});
  test.Run(OpTester::ExpectResult::kExpectFailure, "input must have rank ndim + 2");
}

// The weight is always channels-first with rank ndim + 2.
TEST(CausalConvWithStateTest, WeightRankMismatchIsRejected) {
  OpTester test("CausalConvWithState", 1, onnxruntime::kMSDomain);
  test.AddAttribute<std::string>("activation", "none");
  test.AddAttribute<int64_t>("ndim", 1);
  test.AddInput<float>("input", {1, 1, 2}, {1.0f, 2.0f});
  test.AddInput<float>("weight", {1, 1}, {0.5f});
  test.AddOptionalInputEdge<float>();  // bias
  test.AddOptionalInputEdge<float>();  // past_state
  test.AddOutput<float>("output", {1, 1, 2}, {0.0f, 0.0f});
  test.AddOutput<float>("present_state", {1, 1, 1}, {0.0f});
  test.Run(OpTester::ExpectResult::kExpectFailure, "weight must have rank ndim + 2");
}

// channels_last requires ndim == 1 and lays the input out as (batch, length, ...channels).
TEST(CausalConvWithStateTest, ChannelsLastInputRankBelowThreeIsRejected) {
  OpTester test("CausalConvWithState", 1, onnxruntime::kMSDomain);
  test.AddAttribute<std::string>("activation", "none");
  test.AddAttribute<int64_t>("ndim", 1);
  test.AddAttribute<int64_t>("channels_last", 1);
  test.AddInput<float>("input", {1, 2}, {1.0f, 2.0f});
  test.AddInput<float>("weight", {1, 1, 2}, {0.5f, 0.25f});
  test.AddOptionalInputEdge<float>();  // bias
  test.AddOptionalInputEdge<float>();  // past_state
  test.AddOutput<float>("output", {1, 2}, {0.0f, 0.0f});
  test.AddOutput<float>("present_state", {1, 1, 1}, {0.0f});
  test.Run(OpTester::ExpectResult::kExpectFailure, "channels_last input must have rank >= 3");
}
#endif  // !ORT_NO_EXCEPTIONS

#ifdef USE_CUDA
TEST(CausalConvWithStateTest, StateWindowRejectsEmptySequence) {
  auto ep = DefaultCudaExecutionProvider();
  if (!ep) {
    GTEST_SKIP() << "CUDA execution provider not available";
    return;
  }

  OpTester test("CausalConvWithState", 1, onnxruntime::kMSDomain);
  test.AddAttribute<std::string>("activation", "none");
  test.AddAttribute<int64_t>("state_window", 1);
  test.AddInput<float>("input", {1, 3, 0}, {});
  test.AddInput<float>("weight", {3, 1, 2}, std::vector<float>(6, 1.0f));
  test.AddOptionalInputEdge<float>();
  test.AddOptionalInputEdge<float>();
  test.AddOutput<float>("output", {1, 3, 0}, {});
  test.AddOutput<float>("present_state", {1, 1, 3, 1}, std::vector<float>(3, 0.0f));

  std::vector<std::unique_ptr<IExecutionProvider>> execution_providers;
  execution_providers.push_back(std::move(ep));
  test.Run(OpTester::ExpectResult::kExpectFailure, "input length must be positive", {}, nullptr,
           &execution_providers);
}

// The state_window attribute is only implemented by the CUDA kernel. past_state / present_state
// then hold the last W per-position carry states, right-aligned; slot W-1 is the state after the
// last position (what the unwindowed op produces) and is the slot past_state is read from.
//
// The CUDA kernel has four families (fixed-K decode, generic-K decode, batched prefill,
// single-channel prefill) and each computes the slot offsets itself, so every family gets its own
// shape below. When `window` > `input_length` the slots below W - L hold no position from this
// call and are zero-filled, with or without a past_state.
static void RunCausalConvStateWindowTest(int batch_size, int channels, int input_length,
                                         int kernel_size, int window, bool with_past_state,
                                         int dilation = 1, bool channels_last = false) {
  auto ep = DefaultCudaExecutionProvider();
  if (!ep) {
    GTEST_SKIP() << "CUDA execution provider not available";
    return;
  }

  const int state_length = (kernel_size - 1) * dilation;
  const std::string activation = "silu";

  std::vector<float> input_data(static_cast<size_t>(batch_size) * channels * input_length);
  for (int i = 0; i < static_cast<int>(input_data.size()); ++i) {
    input_data[i] = 0.5f * std::sin(static_cast<float>(i) * 0.37f);
  }
  std::vector<float> weight_data(static_cast<size_t>(channels) * kernel_size);
  for (int i = 0; i < static_cast<int>(weight_data.size()); ++i) {
    weight_data[i] = 0.25f * std::cos(static_cast<float>(i) * 0.21f);
  }
  std::vector<float> bias_data(channels);
  for (int i = 0; i < channels; ++i) {
    bias_data[i] = 0.01f * static_cast<float>(i);
  }
  std::vector<float> conv_state_data(static_cast<size_t>(batch_size) * channels * state_length);
  for (int i = 0; i < static_cast<int>(conv_state_data.size()); ++i) {
    conv_state_data[i] = with_past_state ? 0.5f * std::sin(static_cast<float>(i) * 0.3f) : 0.0f;
  }
  const std::vector<float>* past = with_past_state ? &conv_state_data : nullptr;

  // Keep only the first `prefix` positions of a (B, C, L) tensor.
  auto slice_prefix = [&](const std::vector<float>& src, int prefix) {
    std::vector<float> dst(static_cast<size_t>(batch_size) * channels * prefix);
    for (int bc = 0; bc < batch_size * channels; ++bc) {
      for (int l = 0; l < prefix; ++l) {
        dst[static_cast<size_t>(bc) * prefix + l] = src[static_cast<size_t>(bc) * input_length + l];
      }
    }
    return dst;
  };

  std::vector<float> expected_output, expected_state;
  CausalConvWithStateReference(
      input_data, weight_data, &bias_data, past,
      expected_output, expected_state,
      batch_size, channels, input_length, kernel_size, activation, dilation);

  // Slot j holds the state after the first (input_length - window + j + 1) positions; slots for
  // non-positive prefixes are never computed by the kernel and stay zero. The window axis leads
  // the batch axis, so a slot is exactly one contiguous (B, C, K-1) reference block.
  const size_t slot_elems = static_cast<size_t>(channels) * state_length;
  const size_t batch_slot_elems = static_cast<size_t>(batch_size) * slot_elems;
  std::vector<float> expected_state_window(static_cast<size_t>(window) * batch_slot_elems, 0.0f);
  for (int j = 0; j < window; ++j) {
    const int prefix = input_length - window + j + 1;
    if (prefix <= 0) continue;
    std::vector<float> prefix_state;
    if (prefix == input_length) {
      prefix_state = expected_state;
    } else {
      std::vector<float> prefix_output;
      CausalConvWithStateReference(
          slice_prefix(input_data, prefix), weight_data, &bias_data, past,
          prefix_output, prefix_state,
          batch_size, channels, prefix, kernel_size, activation, dilation);
    }
    std::copy_n(prefix_state.begin(), batch_slot_elems,
                expected_state_window.begin() + static_cast<size_t>(j) * batch_slot_elems);
  }

  // Every (B, C, length) block above is channels-first; channels_last only permutes the memory
  // layout of the activation and state tensors, so convert them here and leave the math alone.
  auto to_layout = [&](const std::vector<float>& data, int length) {
    return channels_last ? ToChannelsLast(data, batch_size, channels, length) : data;
  };
  // The window axis leads the batch axis, so a windowed state tensor is `window` independent
  // (B, C, state_length) blocks that each convert on their own.
  auto to_layout_windowed = [&](const std::vector<float>& data) {
    if (!channels_last) return data;
    std::vector<float> out(data.size());
    for (int j = 0; j < window; ++j) {
      std::vector<float> slot(data.begin() + static_cast<size_t>(j) * batch_slot_elems,
                              data.begin() + static_cast<size_t>(j + 1) * batch_slot_elems);
      std::vector<float> converted = ToChannelsLast(slot, batch_size, channels, state_length);
      std::copy(converted.begin(), converted.end(),
                out.begin() + static_cast<size_t>(j) * batch_slot_elems);
    }
    return out;
  };
  const std::vector<int64_t> act_dims =
      channels_last ? std::vector<int64_t>{batch_size, input_length, channels}
                    : std::vector<int64_t>{batch_size, channels, input_length};
  const std::vector<int64_t> state_dims =
      channels_last ? std::vector<int64_t>{window, batch_size, state_length, channels}
                    : std::vector<int64_t>{window, batch_size, channels, state_length};

  OpTester test("CausalConvWithState", 1, onnxruntime::kMSDomain);
  test.AddAttribute<std::string>("activation", activation);
  test.AddAttribute<int64_t>("state_window", static_cast<int64_t>(window));
  if (dilation != 1) {
    test.AddAttribute<int64_t>("dilation", static_cast<int64_t>(dilation));
  }
  if (channels_last) {
    test.AddAttribute<int64_t>("channels_last", static_cast<int64_t>(1));
  }

  test.AddInput<float>("input", act_dims, to_layout(input_data, input_length));
  test.AddInput<float>("weight", {channels, 1, kernel_size}, weight_data);
  test.AddInput<float>("bias", {channels}, bias_data);
  if (with_past_state) {
    // past_state is windowed too, and only slot W-1 is read. Poison the earlier slots to prove it.
    std::vector<float> past_state_window(static_cast<size_t>(window) * batch_slot_elems, -1e4f);
    std::copy_n(conv_state_data.begin(), batch_slot_elems,
                past_state_window.begin() + static_cast<size_t>(window - 1) * batch_slot_elems);
    test.AddInput<float>("past_state", state_dims, to_layout_windowed(past_state_window));
  } else {
    test.AddOptionalInputEdge<float>();
  }

  test.AddOutput<float>("output", act_dims, to_layout(expected_output, input_length));
  test.AddOutput<float>("present_state", state_dims, to_layout_windowed(expected_state_window));
  test.SetOutputAbsErr("output", 0.01f);
  test.SetOutputAbsErr("present_state", 0.01f);

  std::vector<std::unique_ptr<IExecutionProvider>> execution_providers;
  execution_providers.push_back(std::move(ep));
  test.Run(OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &execution_providers);
}

// channels < 4 forces the single-channel prefill kernel.
TEST(CausalConvWithStateTest, StateWindow) {
  RunCausalConvStateWindowTest(/*batch_size=*/1, /*channels=*/3, /*input_length=*/5,
                               /*kernel_size=*/4, /*window=*/3, /*with_past_state=*/true);
}

// 2 <= L <= 128 with channels >= 4 selects the batched prefill kernel; B = 2 exercises the batch
// stride of the window axis.
TEST(CausalConvWithStateTest, StateWindow_BatchedPrefill) {
  RunCausalConvStateWindowTest(/*batch_size=*/2, /*channels=*/8, /*input_length=*/6,
                               /*kernel_size=*/4, /*window=*/3, /*with_past_state=*/true);
}

// L > 128 falls back to the single-channel prefill kernel even for wide inputs.
TEST(CausalConvWithStateTest, StateWindow_LongPrefill) {
  RunCausalConvStateWindowTest(/*batch_size=*/2, /*channels=*/8, /*input_length=*/140,
                               /*kernel_size=*/4, /*window=*/5, /*with_past_state=*/true);
}

// L == 1 with kernel_size in [2, 5] selects the compile-time specialized decode kernel. The window
// is wider than the sequence here, which is the shape genai actually runs during MTP decode.
TEST(CausalConvWithStateTest, StateWindow_DecodeFixedK) {
  RunCausalConvStateWindowTest(/*batch_size=*/2, /*channels=*/8, /*input_length=*/1,
                               /*kernel_size=*/4, /*window=*/3, /*with_past_state=*/false);
}

// kernel_size > 5 falls back to the generic decode kernel.
TEST(CausalConvWithStateTest, StateWindow_DecodeGenericK) {
  RunCausalConvStateWindowTest(/*batch_size=*/2, /*channels=*/8, /*input_length=*/1,
                               /*kernel_size=*/7, /*window=*/3, /*with_past_state=*/false);
}

// state_window composes with dilation: state_length becomes (K-1)*dilation, so every slot is
// wider and the prefill kernel's per-slot stride changes with it.
TEST(CausalConvWithStateTest, StateWindow_Dilated) {
  RunCausalConvStateWindowTest(/*batch_size=*/2, /*channels=*/8, /*input_length=*/6,
                               /*kernel_size=*/3, /*window=*/3, /*with_past_state=*/true,
                               /*dilation=*/2);
}

// L > 128 with dilation routes to the single-channel prefill kernel instead of the batched one.
TEST(CausalConvWithStateTest, StateWindow_DilatedLongPrefill) {
  RunCausalConvStateWindowTest(/*batch_size=*/1, /*channels=*/8, /*input_length=*/140,
                               /*kernel_size=*/3, /*window=*/4, /*with_past_state=*/true,
                               /*dilation=*/3);
}

// dilation > 1 disables the fixed-K decode specialization, so this exercises the generic decode
// kernel's windowed state writes.
TEST(CausalConvWithStateTest, StateWindow_DilatedDecode) {
  RunCausalConvStateWindowTest(/*batch_size=*/2, /*channels=*/8, /*input_length=*/1,
                               /*kernel_size=*/3, /*window=*/3, /*with_past_state=*/true,
                               /*dilation=*/2);
}

// state_window composes with channels_last, which selects the channels-last prefill kernel and
// changes the position stride of both the activation and the windowed state tensors.
TEST(CausalConvWithStateTest, StateWindow_ChannelsLast) {
  RunCausalConvStateWindowTest(/*batch_size=*/2, /*channels=*/8, /*input_length=*/6,
                               /*kernel_size=*/4, /*window=*/3, /*with_past_state=*/true,
                               /*dilation=*/1, /*channels_last=*/true);
}

// channels_last decode: the strided state layout also disables the fixed-K decode specialization.
TEST(CausalConvWithStateTest, StateWindow_ChannelsLastDecode) {
  RunCausalConvStateWindowTest(/*batch_size=*/2, /*channels=*/8, /*input_length=*/1,
                               /*kernel_size=*/4, /*window=*/3, /*with_past_state=*/true,
                               /*dilation=*/1, /*channels_last=*/true);
}

// Both layout attributes at once, on the long-prefill shape.
TEST(CausalConvWithStateTest, StateWindow_ChannelsLastDilated) {
  RunCausalConvStateWindowTest(/*batch_size=*/2, /*channels=*/8, /*input_length=*/140,
                               /*kernel_size=*/3, /*window=*/4, /*with_past_state=*/true,
                               /*dilation=*/2, /*channels_last=*/true);
}

// W > L with a past_state: the kernel writes only slot W-1, so the leading W-1 slots must come
// back zeroed rather than as uninitialized device memory.
TEST(CausalConvWithStateTest, StateWindow_DecodeFixedKWithPastState) {
  RunCausalConvStateWindowTest(/*batch_size=*/2, /*channels=*/8, /*input_length=*/1,
                               /*kernel_size=*/4, /*window=*/3, /*with_past_state=*/true);
}

TEST(CausalConvWithStateTest, StateWindow_DecodeGenericKWithPastState) {
  RunCausalConvStateWindowTest(/*batch_size=*/2, /*channels=*/8, /*input_length=*/1,
                               /*kernel_size=*/7, /*window=*/3, /*with_past_state=*/true);
}

// BFloat16 is CUDA-only for this op (CPU/WebGPU only register float/float16).
TEST(CausalConvWithStateTest, BFloat16_Cuda) {
  auto ep = DefaultCudaExecutionProvider();
  if (!ep) {
    GTEST_SKIP() << "CUDA execution provider not available";
    return;
  }
  if (!CudaHasBF16Support()) {
    GTEST_SKIP() << "CUDA device does not support BFloat16.";
    return;
  }

  const int batch_size = 2;
  const int channels = 4;
  const int input_length = 6;
  const int kernel_size = 3;
  const int state_length = kernel_size - 1;
  const std::string activation = "silu";

  std::vector<float> input_data(static_cast<size_t>(batch_size) * channels * input_length);
  for (size_t i = 0; i < input_data.size(); ++i) {
    input_data[i] = 0.3f * std::sin(static_cast<float>(i) * 0.41f);
  }
  std::vector<float> weight_data(static_cast<size_t>(channels) * kernel_size);
  for (size_t i = 0; i < weight_data.size(); ++i) {
    weight_data[i] = 0.2f * std::cos(static_cast<float>(i) * 0.17f);
  }
  std::vector<float> bias_data(channels);
  for (int i = 0; i < channels; ++i) {
    bias_data[i] = 0.01f * static_cast<float>(i);
  }
  std::vector<float> conv_state_data(static_cast<size_t>(batch_size) * channels * state_length);
  for (size_t i = 0; i < conv_state_data.size(); ++i) {
    conv_state_data[i] = 0.25f * std::sin(static_cast<float>(i) * 0.29f);
  }

  std::vector<float> expected_output, expected_state;
  CausalConvWithStateReference(
      input_data, weight_data, &bias_data, &conv_state_data,
      expected_output, expected_state,
      batch_size, channels, input_length, kernel_size, activation);

  std::vector<int64_t> input_shape = {batch_size, channels, input_length};
  std::vector<int64_t> weight_shape = {channels, 1, kernel_size};
  std::vector<int64_t> bias_shape = {channels};
  std::vector<int64_t> state_shape = {batch_size, channels, state_length};
  std::vector<int64_t> output_shape = {batch_size, channels, input_length};

  OpTester test("CausalConvWithState", 1, onnxruntime::kMSDomain);
  test.AddAttribute<std::string>("activation", activation);
  test.AddInput<BFloat16>("input", input_shape, ToBFloat16(input_data));
  test.AddInput<BFloat16>("weight", weight_shape, ToBFloat16(weight_data));
  test.AddInput<BFloat16>("bias", bias_shape, ToBFloat16(bias_data));
  test.AddInput<BFloat16>("past_state", state_shape, ToBFloat16(conv_state_data));
  test.AddOutput<BFloat16>("output", output_shape, ToBFloat16(expected_output), false, 0.02f, 0.0f);
  test.AddOutput<BFloat16>("present_state", state_shape, ToBFloat16(expected_state), false, 0.02f, 0.0f);

  std::vector<std::unique_ptr<IExecutionProvider>> execution_providers;
  execution_providers.push_back(std::move(ep));
  test.Run(OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &execution_providers);
}
template <typename T>
static void RunResourceSafePrefillCase(int batch, int channels, int length, int dilation,
                                       int window, bool channels_last, bool with_bias, bool with_past) {
  const int kernel = 3;
  const int pad = (kernel - 1) * dilation;
  std::vector<float> input(static_cast<size_t>(batch) * channels * length);
  std::vector<float> weight(static_cast<size_t>(channels) * kernel);
  std::vector<float> bias(channels, 0.0625f);
  std::vector<float> past(static_cast<size_t>(batch) * channels * pad);
  for (size_t i = 0; i < input.size(); ++i) input[i] = static_cast<float>(static_cast<int>(i % 7) - 3) / 8;
  constexpr float taps[]{0.25f, -0.5f, 0.125f};
  for (size_t i = 0; i < weight.size(); ++i) weight[i] = taps[i % 3];
  for (size_t i = 0; i < past.size(); ++i) past[i] = static_cast<float>(i % 5 + 1) / 8;
  std::vector<float> output, unused_state;
  // Dyadic inputs/products/sums are exactly representable in all three element types.
  CausalConvWithStateReference(input, weight, with_bias ? &bias : nullptr, with_past ? &past : nullptr,
                               output, unused_state, batch, channels, length, kernel, "none", dilation);
  const size_t slot_size = past.size();
  std::vector<float> state(static_cast<size_t>(window) * slot_size, 0);
  for (int slot = 0; slot < window; ++slot) {
    const int prefix = length - window + slot + 1;
    if (prefix <= 0) continue;
    for (int b = 0; b < batch; ++b) {
      for (int c = 0; c < channels; ++c) {
        const auto bc = static_cast<size_t>(b) * channels + c;
        for (int p = 0; p < pad; ++p) {
          const int virtual_position = prefix + p;
          state[static_cast<size_t>(slot) * slot_size + bc * pad + p] =
              virtual_position < pad ? (with_past ? past[bc * pad + virtual_position] : 0)
                                     : input[bc * length + virtual_position - pad];
        }
      }
    }
  }
  auto convert = [](const std::vector<float>& values) {
    std::vector<T> result;
    result.reserve(values.size());
    for (float value : values) result.push_back(static_cast<T>(value));
    return result;
  };
  auto layout = [&](const std::vector<float>& values, int positions) {
    return convert(channels_last ? ToChannelsLast(values, batch, channels, positions) : values);
  };
  auto window_layout = [&](const std::vector<float>& values) {
    std::vector<T> result;
    result.reserve(values.size());
    for (int slot = 0; slot < window; ++slot) {
      const auto begin = values.begin() + static_cast<size_t>(slot) * slot_size;
      const auto converted = layout(std::vector<float>(begin, begin + slot_size), pad);
      result.insert(result.end(), converted.begin(), converted.end());
    }
    return result;
  };
  const std::vector<int64_t> input_shape = channels_last ? std::vector<int64_t>{batch, length, channels}
                                                         : std::vector<int64_t>{batch, channels, length};
  const std::vector<int64_t> state_shape = channels_last ? std::vector<int64_t>{window, batch, pad, channels}
                                                         : std::vector<int64_t>{window, batch, channels, pad};
  OpTester test("CausalConvWithState", 1, kMSDomain);
  test.AddAttribute<std::string>("activation", "none");
  test.AddAttribute<int64_t>("channels_last", channels_last);
  test.AddAttribute<int64_t>("dilation", dilation);
  test.AddAttribute<int64_t>("state_window", window);
  test.AddInput<T>("input", input_shape, layout(input, length));
  test.AddInput<T>("weight", {channels, 1, kernel}, convert(weight));
  if (with_bias)
    test.AddInput<T>("bias", {channels}, convert(bias));
  else
    test.AddOptionalInputEdge<T>();
  if (with_past) {
    // Poison all but the last slot to catch incorrect past-window selection.
    std::vector<float> windowed_past(static_cast<size_t>(window) * slot_size, -16);
    std::copy(past.begin(), past.end(), windowed_past.end() - slot_size);
    test.AddInput<T>("past_state", state_shape, window_layout(windowed_past));
  } else {
    test.AddOptionalInputEdge<T>();
  }
  test.AddOutput<T>("output", input_shape, layout(output, length));
  test.AddOutput<T>("present_state", state_shape, window_layout(state));
  test.SetOutputAbsErr("output", 0);
  test.SetOutputRelErr("output", 0);
  test.SetOutputAbsErr("present_state", 0);
  test.SetOutputRelErr("present_state", 0);
  std::vector<std::unique_ptr<IExecutionProvider>> eps;
  eps.push_back(DefaultCudaExecutionProvider());
  test.Run(OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &eps);
}

template <typename T>
static void RunResourceSafePrefillMatrix() {
  int device = 0, shared_bytes = 0, optin_bytes = 0;
  ASSERT_EQ(cudaGetDevice(&device), cudaSuccess);
  ASSERT_EQ(cudaDeviceGetAttribute(&shared_bytes, cudaDevAttrMaxSharedMemoryPerBlock, device), cudaSuccess);
  // C=3 selects the single-channel shared candidate: (2*dilation + L + K)*sizeof(float).
  // Exercise the last fitting length and the first over-budget length on this device.
  const int fitting_length = shared_bytes / static_cast<int>(sizeof(float)) - 9;
  ASSERT_GT(fitting_length, 128);
  RunResourceSafePrefillCase<T>(2, 3, fitting_length, 3, 3, false, true, true);
  RunResourceSafePrefillCase<T>(2, 3, fitting_length + 1, 3, 3, false, true, true);
  ASSERT_EQ(cudaDeviceGetAttribute(&optin_bytes, cudaDevAttrMaxSharedMemoryPerBlockOptin, device), cudaSuccess);
  const int optin_length = std::max(shared_bytes, optin_bytes) / static_cast<int>(sizeof(float)) - 9;
  RunResourceSafePrefillCase<T>(2, 3, optin_length, 3, 3, false, true, true);
  RunResourceSafePrefillCase<T>(2, 3, optin_length + 1, 3, 3, false, true, true);
  for (bool channels_last : {false, true}) {
    for (int length : {65535, 65536}) {
      RunResourceSafePrefillCase<T>(2, 3, length, 3, 3, channels_last, length == 65536, !channels_last);
    }
  }
  // Small L but large dilated history exercises the batched candidate's resource limit.
  // W>L also checks zero-initialized leading slots on that fallback.
  RunResourceSafePrefillCase<T>(2, 4, 2, 10000, 4, false, false, true);
  // Cross the CUDA grid.z limit without a large tensor.
  RunResourceSafePrefillCase<T>(65536, 1, 2, 1, 3, true, true, false);
}

TEST(CausalConvWithStateTest, ResourceSafePrefillFloatCuda) {
  if (!HasCudaEnvironment(0)) GTEST_SKIP() << "CUDA is required.";
  RunResourceSafePrefillMatrix<float>();
}

TEST(CausalConvWithStateTest, ResourceSafePrefillFloat16Cuda) {
  if (!HasCudaEnvironment(0)) GTEST_SKIP() << "CUDA is required.";
  RunResourceSafePrefillMatrix<MLFloat16>();
}

TEST(CausalConvWithStateTest, ResourceSafePrefillBFloat16Cuda) {
  if (!CudaHasBF16Support()) GTEST_SKIP() << "CUDA BF16 requires SM80 or newer.";
  RunResourceSafePrefillMatrix<BFloat16>();
}

TEST(CausalConvWithStateTest, NativeIndexAndByteBoundariesWithoutAllocations) {
  using contrib::cuda::CausalConvDecodeFitsNativeIndex;
  using contrib::cuda::ValidateCausalConvNativeParameters;
  const int64_t limit = std::numeric_limits<int>::max();
  EXPECT_TRUE(CausalConvDecodeFitsNativeIndex(1, static_cast<int>(limit)));
  EXPECT_TRUE(CausalConvDecodeFitsNativeIndex(65536, 32767));
  EXPECT_FALSE(CausalConvDecodeFitsNativeIndex(65536, 32768));
  EXPECT_TRUE(ValidateCausalConvNativeParameters(0, 3, limit, 1, limit, 1, 4).IsOK());
  EXPECT_TRUE(ValidateCausalConvNativeParameters(1, 1, 1, 2, limit, 1, 2).IsOK());
  for (auto dims : {std::array<int64_t, 6>{limit + 1, 1, 1, 1, 1, 1},
                    {0, limit + 1, 1, 1, 1, 1},
                    {0, 1, limit + 1, 1, 1, 1},
                    {0, 1, 1, limit + 1, 1, 1},
                    {0, 1, 1, 0, 1, 1},
                    {0, 0, 1, 1, 1, 1},
                    {0, 1, 0, 1, 1, 1},
                    {0, 1, 1, 3, limit, 1},
                    {limit, limit, 2, 1, 1, 1},
                    {0, limit, limit, 1, 1, 1},
                    {0, limit, 1, 2, limit, limit}}) {
    EXPECT_FALSE(ValidateCausalConvNativeParameters(dims[0], dims[1], dims[2], dims[3], dims[4], dims[5], 4)
                     .IsOK());
  }
}

TEST(CausalConvWithStateTest, ChannelGridBoundaryAndGenericDecodeCuda) {
  if (!HasCudaEnvironment(0)) GTEST_SKIP() << "CUDA is required.";
  for (int channels : {65535, 65536}) {
    RunResourceSafePrefillCase<float>(1, channels, 129, 1, 1, false, true, true);
  }
  for (int channels : {4 * 65535, 4 * 65535 + 1}) {
    RunResourceSafePrefillCase<float>(1, channels, 2, 1, 1, false, true, true);
  }
  RunResourceSafePrefillCase<float>(2, 35, 1, 3, 1, false, true, true);
}

TEST(CausalConvWithStateTest, EmptyBatchCudaPreservesLayoutsAndWindows) {
  if (!HasCudaEnvironment(0)) GTEST_SKIP() << "CUDA is required.";
  for (bool channels_last : {false, true}) {
    for (int window : {0, 3}) {
      for (int length : {1, 2, 17}) {
        const std::vector<int64_t> input_shape = channels_last ? std::vector<int64_t>{0, length, 1, 2}
                                                               : std::vector<int64_t>{0, 2, length};
        std::vector<int64_t> state_shape = channels_last ? std::vector<int64_t>{0, 4, 1, 2}
                                                         : std::vector<int64_t>{0, 2, 4};
        if (window) state_shape.insert(state_shape.begin(), window);
        OpTester test("CausalConvWithState", 1, kMSDomain);
        test.AddAttribute<int64_t>("channels_last", channels_last);
        test.AddAttribute<int64_t>("dilation", 2);
        test.AddAttribute<int64_t>("state_window", window);
        test.AddInput<float>("input", input_shape, {});
        test.AddInput<float>("weight", {2, 1, 3}, std::vector<float>(6, 0.25f));
        test.AddInput<float>("bias", {2}, {0.25f, -0.25f});
        test.AddInput<float>("past_state", state_shape, {});
        test.AddOutput<float>("output", input_shape, {});
        test.AddOutput<float>("present_state", state_shape, {});
        std::vector<std::unique_ptr<IExecutionProvider>> eps;
        eps.push_back(DefaultCudaExecutionProvider());
        test.Run(OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &eps);
      }
    }
  }
}

TEST(CausalConvWithStateTest, EmptyBatchCudaStillValidatesInputs) {
  if (!HasCudaEnvironment(0)) GTEST_SKIP() << "CUDA is required.";
  for (int invalid = 0; invalid < 4; ++invalid) {
    OpTester test("CausalConvWithState", 1, kMSDomain);
    test.AddAttribute<int64_t>("state_window", 3);
    const int length = invalid == 3 ? 0 : 2;
    const int weight_channels = invalid == 0 ? 3 : 2;
    const int bias_channels = invalid == 1 ? 3 : 2;
    test.AddInput<float>("input", {0, 2, length}, {});
    test.AddInput<float>("weight", {weight_channels, 1, 3}, std::vector<float>(weight_channels * 3, 0.25f));
    test.AddInput<float>("bias", {bias_channels}, std::vector<float>(bias_channels, 0.25f));
    test.AddInput<float>("past_state", {3, 0, 2, invalid == 2 ? 3 : 2}, {});
    test.AddOutput<float>("output", {0, 2, length}, {});
    test.AddOutput<float>("present_state", {3, 0, 2, 2}, {});
    std::vector<std::unique_ptr<IExecutionProvider>> eps;
    eps.push_back(DefaultCudaExecutionProvider());
    const char* error = invalid == 0 ? "weight" : invalid == 1 ? "bias"
                                              : invalid == 2   ? "past_state"
                                                               : "positive";
    test.Run(OpTester::ExpectResult::kExpectFailure, error, {}, nullptr, &eps);
  }
}
#endif  // USE_CUDA

// =============================================================================
// VarlenCausalConvWithState: packed/ragged token-major batches (CUDA only)
// =============================================================================

TEST(ContribOpVarlenCausalConvWithStateTest, SchemaResolution) {
  const auto* schema = ONNX_NAMESPACE::OpSchemaRegistry::Schema("VarlenCausalConvWithState", 1, kMSDomain);
  ASSERT_NE(schema, nullptr);
  EXPECT_EQ(schema->inputs().size(), 14u);
  EXPECT_EQ(schema->outputs().size(), 3u);
  EXPECT_GT(schema->attributes().count("activation"), 0u);
  EXPECT_EQ(schema->attributes().count("ndim"), 0u);
  EXPECT_EQ(schema->attributes().count("state_window"), 0u);
  EXPECT_GT(schema->attributes().count("state_update_capacity"), 0u);
  EXPECT_GT(schema->attributes().count("group_size"), 0u);
  EXPECT_GT(schema->attributes().count("delta_offset"), 0u);

  const auto bfloat16_type = ONNX_NAMESPACE::Utils::DataTypeUtils::ToType("tensor(bfloat16)");
  EXPECT_EQ(schema->inputs()[0].GetTypes().count(bfloat16_type), 1u);
  EXPECT_EQ(schema->inputs()[4].GetTypes().count(bfloat16_type), 1u);
  EXPECT_EQ(schema->inputs()[6].GetTypes().count(bfloat16_type), 1u);
  EXPECT_EQ(schema->inputs()[7].GetTypes().count(bfloat16_type), 1u);
  EXPECT_EQ(schema->inputs()[8].GetTypes().count(bfloat16_type), 1u);
  EXPECT_EQ(schema->inputs()[9].GetTypes().count(bfloat16_type), 1u);
  EXPECT_EQ(schema->inputs()[10].GetTypes().count(bfloat16_type), 1u);
  EXPECT_EQ(schema->outputs()[1].GetTypes().count(bfloat16_type), 1u);
  EXPECT_EQ(schema->outputs()[2].GetTypes().count(bfloat16_type), 1u);
}

namespace {
Status ResolveDynamicVarlenShape(const std::vector<int64_t>& delta_dims = {3, 4, 2},
                                 const std::vector<int64_t>& mask_dims = {3, 1},
                                 int64_t group_size = 2, int64_t delta_offset = 2,
                                 int64_t kernel_size = 2) {
  std::vector<ONNX_NAMESPACE::FunctionProto> functions;
  Model model("dynamic_varlen_shape", true, ModelMetaData(), PathString(),
              IOnnxRuntimeOpSchemaRegistryList(), {{kMSDomain, 1}}, functions,
              DefaultLoggingManager().DefaultLogger(), ModelOptions(true, true));
  auto& graph = model.MainGraph();
  auto make_arg = [&](const std::string& name, int elem_type, const std::vector<int64_t>& dims) -> NodeArg& {
    ONNX_NAMESPACE::TypeProto type;
    auto* tensor = type.mutable_tensor_type();
    tensor->set_elem_type(elem_type);
    for (int64_t dim : dims) tensor->mutable_shape()->add_dim()->set_dim_value(dim);
    return graph.GetOrCreateNodeArg(name, &type);
  };
  auto& empty = graph.GetOrCreateNodeArg("", nullptr);
  auto& input = make_arg("input", ONNX_NAMESPACE::TensorProto_DataType_BFLOAT16, {3, 4});
  auto& weight = make_arg("weight", ONNX_NAMESPACE::TensorProto_DataType_BFLOAT16, {4, 1, kernel_size});
  auto& offsets = make_arg("offsets", ONNX_NAMESPACE::TensorProto_DataType_INT32, {3});
  auto& state = make_arg("state", ONNX_NAMESPACE::TensorProto_DataType_BFLOAT16, {2, 4, 1});
  auto& delta = delta_dims.empty() ? empty : make_arg("delta", ONNX_NAMESPACE::TensorProto_DataType_BFLOAT16, delta_dims);
  auto& mask = mask_dims.empty() ? empty : make_arg("mask", ONNX_NAMESPACE::TensorProto_DataType_BFLOAT16, mask_dims);
  auto& output = graph.GetOrCreateNodeArg("output", nullptr);
  auto& final_state = graph.GetOrCreateNodeArg("final_state", nullptr);
  auto& node = graph.AddNode("dynamic", "VarlenCausalConvWithState", "",
                             {&input, &weight, &offsets, &empty, &state, &empty, &delta, &mask},
                             {&output, &final_state}, nullptr, kMSDomain);
  node.AddAttribute("group_size", group_size);
  node.AddAttribute("delta_offset", delta_offset);
  const Status status = graph.Resolve();
  if (status.IsOK()) {
    EXPECT_EQ(output.Shape()->dim_size(), 2);
    EXPECT_EQ(output.Shape()->dim(0).dim_value(), 3);
    EXPECT_EQ(final_state.Shape()->dim_size(), 3);
    EXPECT_EQ(final_state.Shape()->dim(0).dim_value(), 2);
    EXPECT_EQ(final_state.Shape()->dim(2).dim_value(), 1);
  }
  return status;
}
}  // namespace

TEST(ContribOpVarlenCausalConvWithStateTest, DynamicShapeInference) {
  EXPECT_TRUE(ResolveDynamicVarlenShape().IsOK());
  EXPECT_TRUE(ResolveDynamicVarlenShape({3, 4, 2}, {}).IsOK());
}

TEST(ContribOpVarlenCausalConvWithStateTest, DynamicShapeInferenceRejectsInvalidInputs) {
  EXPECT_FALSE(ResolveDynamicVarlenShape({3, 3, 2}, {}).IsOK());
  EXPECT_FALSE(ResolveDynamicVarlenShape({3, 4, 2}, {}, 2, 2, 1).IsOK());
  EXPECT_FALSE(ResolveDynamicVarlenShape({}, {3, 1}).IsOK());
  EXPECT_FALSE(ResolveDynamicVarlenShape({3, 4, 2}, {3, 1}, 0).IsOK());
  EXPECT_FALSE(ResolveDynamicVarlenShape({3, 4, 2}, {3, 1}, 3).IsOK());
  EXPECT_FALSE(ResolveDynamicVarlenShape({3, 4, 2}, {3, 1}, 2, 3).IsOK());
  EXPECT_FALSE(ResolveDynamicVarlenShape({3, 4, 3}).IsOK());
  EXPECT_FALSE(ResolveDynamicVarlenShape({2, 4, 2}).IsOK());
  EXPECT_FALSE(ResolveDynamicVarlenShape({3, 4, 2}, {3, 2}).IsOK());
  EXPECT_FALSE(ResolveDynamicVarlenShape({3, 4, 2}, {3, 1}, 2, 2, 3).IsOK());
}

TEST(ContribOpVarlenCausalConvWithStateTest, DynamicInputsAreRejectedByCpu) {
  const std::vector<std::pair<int64_t, int64_t>> cases{{1, 0}, {2, 0}, {1, 2}};
  for (const auto& [group_size, delta_offset] : cases) {
    SCOPED_TRACE(MakeString("group_size=", group_size, ", delta_offset=", delta_offset));
    const int64_t groups = 2 / group_size;
    std::vector<float> delta(static_cast<size_t>(4 * groups), 0.0f);
    std::fill_n(delta.begin() + delta_offset * groups, groups, 1.0f);
    OpTester test("VarlenCausalConvWithState", 1, kMSDomain);
    test.AddAttribute<int64_t>("group_size", group_size);
    test.AddAttribute<int64_t>("delta_offset", delta_offset);
    test.AddInput<float>("input", {1, 2}, {1.0f, 1.0f});
    test.AddInput<float>("weight", {2, 1, 2}, {0.0f, 0.0f, 0.0f, 0.0f});
    test.AddInput<int32_t>("cumulative_sequence_length", {2}, {0, 1});
    test.AddOptionalInputEdge<float>();
    test.AddInput<float>("initial_state", {1, 2, 1}, {0.0f, 0.0f});
    test.AddOptionalInputEdge<int32_t>();
    test.AddInput<float>("kernel_delta", {1, 4, groups}, delta);
    test.AddInput<float>("previous_mask", {1, 1}, {0.0f});
    test.AddOutput<float>("output", {1, 2}, {1.0f, 1.0f});
    test.AddOutput<float>("final_state", {1, 2, 1}, {1.0f, 1.0f});
    std::vector<std::unique_ptr<IExecutionProvider>> providers;
    providers.push_back(DefaultCpuExecutionProvider());
    test.Run(OpTester::ExpectResult::kExpectFailure, "does not support dynamic grouped convolution",
             {}, nullptr, &providers);
  }
}

#ifdef USE_CUDA
namespace {
template <typename ElementT>
void RunDynamicVarlenCase(const std::vector<int>& sequence_lengths, int channels, int group_size,
                          int delta_offset = 0, int capacity = 0, bool special_values = false) {
  if (!HasCudaEnvironment(0)) {
    GTEST_SKIP() << "CUDA device not available for dynamic Varlen tests";
  }
  const int batch_size = static_cast<int>(sequence_lengths.size());
  std::vector<int32_t> offsets(batch_size + 1, 0);
  for (int batch = 0; batch < batch_size; ++batch) offsets[batch + 1] = offsets[batch] + sequence_lengths[batch];
  const int total_tokens = offsets.back();
  const int groups = channels / group_size;
  auto as_float = [](ElementT value) {
    if constexpr (std::is_same_v<ElementT, float>)
      return value;
    else
      return value.ToFloat();
  };
  std::vector<ElementT> input(static_cast<size_t>(total_tokens) * channels);
  std::vector<ElementT> weight(static_cast<size_t>(channels) * 2);
  std::vector<ElementT> delta(static_cast<size_t>(total_tokens) * 4 * groups);
  std::vector<ElementT> mask(total_tokens);
  std::vector<ElementT> state(static_cast<size_t>(batch_size) * channels);
  for (size_t index = 0; index < input.size(); ++index) input[index] = ElementT(std::sin(index * 0.37f));
  for (size_t index = 0; index < weight.size(); ++index) weight[index] = ElementT(std::cos(index * 0.23f));
  for (size_t index = 0; index < delta.size(); ++index) delta[index] = ElementT(0.4f * std::sin(index * 0.11f));
  for (size_t index = 0; index < state.size(); ++index) state[index] = ElementT(2.0f + std::cos(index * 0.31f));
  std::vector<int32_t> capture_count(batch_size);
  for (int batch = 0; batch < batch_size; ++batch) {
    capture_count[batch] = batch % 3 == 0 ? -1 : (batch % 3 == 1 ? capacity + 5 : 1);
    for (int position = 0; position < sequence_lengths[batch]; ++position) {
      mask[offsets[batch] + position] = ElementT(position == 0 && batch % 2 == 0 ? 0.0f : (position % 3 == 0 ? -0.5f : 1.0f));
    }
  }
  if (special_values) {
    std::fill(delta.begin(), delta.end(), ElementT(0.0f));
    const float large = std::is_same_v<ElementT, MLFloat16> ? 1.0e4f : 1.0e20f;
    for (int token = 0; token < total_tokens; ++token) {
      input[static_cast<size_t>(token) * channels] = ElementT(0.0f);
      input[static_cast<size_t>(token) * channels + 1] = ElementT(std::numeric_limits<float>::infinity());
      input[static_cast<size_t>(token) * channels + 2] = ElementT(std::numeric_limits<float>::quiet_NaN());
      input[static_cast<size_t>(token) * channels + 3] = ElementT(large);
      mask[token] = ElementT(0.0f);
    }
    weight[0] = weight[1] = ElementT(-1.0f);
    weight[6] = weight[7] = ElementT(large);
    for (int batch = 0; batch < batch_size; ++batch) {
      state[static_cast<size_t>(batch) * channels] = ElementT(1.0f);
      state[static_cast<size_t>(batch) * channels + 3] = ElementT(large);
    }
  }
  std::vector<ElementT> expected_output(input.size());
  std::vector<ElementT> expected_final(state.size());
  std::vector<ElementT> expected_updates(static_cast<size_t>(batch_size) * capacity * channels, ElementT(0.0f));
  for (int batch = 0; batch < batch_size; ++batch) {
    for (int channel = 0; channel < channels; ++channel) {
      ElementT previous = state[static_cast<size_t>(batch) * channels + channel];
      for (int position = 0; position < sequence_lengths[batch]; ++position) {
        const int token = offsets[batch] + position;
        const size_t input_index = static_cast<size_t>(token) * channels + channel;
        const size_t delta_index = (static_cast<size_t>(token) * 4 + delta_offset) * groups + channel / group_size;
        volatile float current_sum = as_float(weight[channel * 2 + 1]) + as_float(delta[delta_index]);
        volatile float previous_sum = as_float(weight[channel * 2]) + as_float(delta[delta_index + groups]);
        const ElementT current_coefficient(current_sum);
        const ElementT previous_coefficient(previous_sum);
        volatile float current_product = as_float(input[input_index]) * as_float(current_coefficient);
        volatile float previous_product = as_float(previous) * as_float(previous_coefficient);
        const ElementT current_term(current_product);
        const ElementT previous_term(previous_product);
        volatile float masked_product = as_float(previous_term) * as_float(mask[token]);
        const ElementT masked_term(masked_product);
        volatile float result = as_float(current_term) + as_float(masked_term);
        expected_output[input_index] = ElementT(result);
        if (position < std::max(0, std::min({capture_count[batch], capacity, sequence_lengths[batch]}))) {
          expected_updates[(static_cast<size_t>(batch) * capacity + position) * channels + channel] = input[input_index];
        }
        previous = input[input_index];
      }
      expected_final[static_cast<size_t>(batch) * channels + channel] = previous;
    }
  }
  OpTester tester("VarlenCausalConvWithState", 1, kMSDomain);
  tester.AddAttribute<int64_t>("group_size", group_size);
  tester.AddAttribute<int64_t>("delta_offset", delta_offset);
  tester.AddAttribute<int64_t>("state_update_capacity", capacity);
  tester.AddInput<ElementT>("input", {total_tokens, channels}, input);
  tester.AddInput<ElementT>("weight", {channels, 1, 2}, weight);
  tester.AddInput<int32_t>("cumulative_sequence_length", {batch_size + 1}, offsets);
  tester.AddOptionalInputEdge<ElementT>();
  tester.AddInput<ElementT>("initial_state", {batch_size, channels, 1}, state);
  if (capacity > 0)
    tester.AddInput<int32_t>("capture_count", {batch_size}, capture_count);
  else
    tester.AddOptionalInputEdge<int32_t>();
  tester.AddInput<ElementT>("kernel_delta", {total_tokens, 4, groups}, delta);
  tester.AddInput<ElementT>("previous_mask", {total_tokens, 1}, mask);
  tester.AddOutput<ElementT>("output", {total_tokens, channels}, expected_output);
  tester.AddOutput<ElementT>("final_state", {batch_size, channels, 1}, expected_final);
  if (capacity > 0) tester.AddOutput<ElementT>("state_update", {batch_size, capacity, channels}, expected_updates);
  tester.SetCustomOutputVerifier([=](const std::vector<OrtValue>& fetches, const std::string& provider) {
    EXPECT_EQ(provider, kCudaExecutionProvider);
    ASSERT_EQ(fetches.size(), capacity > 0 ? 3u : 2u);
    auto compare = [&](size_t output_index, const std::vector<ElementT>& expected) {
      const ElementT* actual = fetches[output_index].Get<Tensor>().Data<ElementT>();
      for (size_t index = 0; index < expected.size(); ++index) {
        if (std::isnan(as_float(expected[index])))
          EXPECT_TRUE(std::isnan(as_float(actual[index])));
        else
          EXPECT_EQ(std::memcmp(actual + index, expected.data() + index, sizeof(ElementT)), 0)
              << "output " << output_index << " element " << index;
      }
    };
    compare(0, expected_output);
    compare(1, expected_final);
    if (capacity > 0) compare(2, expected_updates);
  });
  std::vector<std::unique_ptr<IExecutionProvider>> providers;
  providers.push_back(DefaultCudaExecutionProvider());
  tester.Run(OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &providers);
}
}  // namespace

TEST(ContribOpVarlenCausalConvWithStateTest, DynamicFloatRagged) {
  RunDynamicVarlenCase<float>({3, 1, 8}, 10, 2, 0);
  RunDynamicVarlenCase<float>({3, 1, 8}, 10, 2, 2);
}

TEST(ContribOpVarlenCausalConvWithStateTest, DynamicFloat16Ragged) {
  RunDynamicVarlenCase<MLFloat16>({1, 2, 8}, 258, 2, 0);
  RunDynamicVarlenCase<MLFloat16>({1, 2, 8}, 258, 2, 2);
}

TEST(ContribOpVarlenCausalConvWithStateTest, DynamicBFloat16RC14) {
  RunDynamicVarlenCase<BFloat16>({8, 8, 8}, 3584, 16, 0);
  RunDynamicVarlenCase<BFloat16>({8, 8, 8}, 3584, 16, 2);
}

TEST(ContribOpVarlenCausalConvWithStateTest, DynamicAllOnesDecode) {
  RunDynamicVarlenCase<float>({1, 1, 1}, 10, 2);
  RunDynamicVarlenCase<MLFloat16>({1, 1, 1}, 10, 2);
  RunDynamicVarlenCase<BFloat16>({1, 1, 1}, 10, 2);
}

TEST(ContribOpVarlenCausalConvWithStateTest, DynamicLongPrefillRoundedParity) {
  for (int delta_offset : {0, 2}) {
    RunDynamicVarlenCase<float>({257, 1, 33}, 258, 2, delta_offset, 8);
    RunDynamicVarlenCase<MLFloat16>({257, 1, 33}, 258, 2, delta_offset, 8);
    RunDynamicVarlenCase<BFloat16>({257, 1, 33}, 258, 2, delta_offset, 8);
  }
  RunDynamicVarlenCase<BFloat16>({257, 1, 33}, 16, 4, 0, 8, true);
  // Empty rows keep their state on the long-sequence path too.
  RunDynamicVarlenCase<BFloat16>({0, 257, 0, 33}, 258, 2, 0, 8);
}

TEST(ContribOpVarlenCausalConvWithStateTest, DynamicCapture) {
  RunDynamicVarlenCase<float>({3, 1, 2, 8}, 16, 4, 2, 8);
  RunDynamicVarlenCase<MLFloat16>({3, 1, 2, 8}, 16, 4, 2, 8);
  RunDynamicVarlenCase<BFloat16>({3, 1, 2, 8}, 16, 4, 2, 8);
}

TEST(ContribOpVarlenCausalConvWithStateTest, DynamicSignedZeroAndNonfinite) {
  RunDynamicVarlenCase<float>({2, 1, 3}, 16, 4, 0, 0, true);
  RunDynamicVarlenCase<MLFloat16>({2, 1, 3}, 16, 4, 0, 0, true);
  RunDynamicVarlenCase<BFloat16>({2, 1, 3}, 16, 4, 0, 0, true);
}
#endif

namespace {

// Returns a locally available EP with the VarlenCausalConvWithState kernel registered, or nullptr.
// CUDA is preferred when present, then WebGPU, then CPU.
std::unique_ptr<IExecutionProvider> TryGetEpWithVarlenCausalConvWithState() {
  auto has_kernel = [](const IExecutionProvider& ep) {
    auto kernel_registry = ep.GetKernelRegistry();
    if (!kernel_registry) {
      return false;
    }
    const KernelCreateInfo* info = nullptr;
    KernelRegistry::TypeConstraintMap type_constraints;
    auto status = kernel_registry->TryFindKernel(
        ep.Type(), "VarlenCausalConvWithState", kMSDomain, 1,
        type_constraints, DefaultLoggingManager().DefaultLogger(), &info);
    return status.IsOK();
  };

#ifdef USE_CUDA
  if (auto ep = DefaultCudaExecutionProvider(); ep && has_kernel(*ep)) {
    return ep;
  }
#endif
#ifdef USE_WEBGPU
  if (auto ep = DefaultWebGpuExecutionProvider(); ep && has_kernel(*ep)) {
    return ep;
  }
#endif
  if (auto ep = DefaultCpuExecutionProvider(); ep && has_kernel(*ep)) {
    return ep;
  }
  return nullptr;
}

std::unique_ptr<IExecutionProvider> GetWebGpuEpWithTestStorageBufferBindingSize(
    [[maybe_unused]] uint64_t max_size) {
#ifdef USE_WEBGPU
  WebGpuExecutionProviderTestOptions test_options{};
  test_options.max_storage_buffer_binding_size = max_size;
  return WebGpuExecutionProviderWithTestOptions(test_options);
#else
  return nullptr;
#endif
}

// Transpose a single request's (channels, length) reference block to the token-major
// (length, channels) layout the packed op expects.
std::vector<float> TransposeDL_to_LD(const std::vector<float>& data, int D, int L) {
  std::vector<float> out(static_cast<size_t>(D) * L);
  for (int d = 0; d < D; d++) {
    for (int l = 0; l < L; l++) {
      out[static_cast<size_t>(l) * D + d] = data[static_cast<size_t>(d) * L + l];
    }
  }
  return out;
}

// Keep only the first `prefix` positions of a single request's (D, L) reference block.
std::vector<float> SliceCausalConvPrefix(const std::vector<float>& src, int D, int L, int prefix) {
  std::vector<float> dst(static_cast<size_t>(D) * prefix);
  for (int d = 0; d < D; d++) {
    for (int l = 0; l < prefix; l++) {
      dst[static_cast<size_t>(d) * prefix + l] = src[static_cast<size_t>(d) * L + l];
    }
  }
  return dst;
}

// A packed/ragged test case. Every request's input/initial_state is generated and run through the
// existing dense reference independently, with batch_size=1, and only then are the per-request
// packed rows and state blocks concatenated into one token-major batch. No request's reference
// computation ever sees another request's data, so packing cannot hide a cross-request leak that
// the op itself might introduce.
struct VarlenCausalConvCase {
  std::vector<int> seq_lens;
  int channels = 4;
  int kernel_size = 3;
  int dilation = 1;
  std::string activation = "silu";
  bool with_bias = true;
  bool with_initial_state = false;
  int state_update_capacity = 0;
  bool request_state_update = false;
  std::vector<int32_t> capture_count;
  bool verify_compact_replay = false;
  bool use_fp16 = false;
  bool use_bf16 = false;
  bool force_cpu = false;
  uint64_t max_storage_buffer_binding_size = 0;
  // When true, every request is filled with one large constant value of alternating sign instead
  // of a smooth per-request waveform, so any accidental cross-request boundary read produces an
  // unmistakably large mismatch instead of a subtle one.
  bool adversarial_constants = false;
};

void RunVarlenCausalConvCase(const VarlenCausalConvCase& c) {
  auto ep = c.force_cpu
                ? DefaultCpuExecutionProvider()
                : (c.max_storage_buffer_binding_size == 0
                       ? TryGetEpWithVarlenCausalConvWithState()
                       : GetWebGpuEpWithTestStorageBufferBindingSize(c.max_storage_buffer_binding_size));
  if (!ep) {
    GTEST_SKIP() << "VarlenCausalConvWithState kernel not registered";
    return;
  }
  // WGSL has no bfloat16 type, so the WebGPU kernel is float/float16 only.
  if (c.use_bf16 && ep->Type() == kWebGpuExecutionProvider) {
    GTEST_SKIP() << "WebGPU EP does not support bfloat16";
    return;
  }

  const int B = static_cast<int>(c.seq_lens.size());
  const int D = c.channels;
  const int K = c.kernel_size;
  const int pad = (K - 1) * c.dilation;
  const int C = c.state_update_capacity;
  const size_t slot_elems = static_cast<size_t>(D) * pad;

  ORT_ENFORCE(C == 0 || c.capture_count.size() == static_cast<size_t>(B));

  std::vector<int32_t> cu_seqlens(static_cast<size_t>(B) + 1, 0);
  for (int i = 0; i < B; i++) {
    cu_seqlens[i + 1] = cu_seqlens[i] + c.seq_lens[i];
  }
  const int total_tokens = cu_seqlens[B];

  // Run the FP32 reference on the actual input precision, including cancellation-prone weights.
  const auto round_input = [&c](float value) {
    if (c.use_fp16) {
      return MLFloat16(value).ToFloat();
    }
    if (c.use_bf16) {
      return BFloat16(value).ToFloat();
    }
    return value;
  };
  std::vector<float> weight(static_cast<size_t>(D) * K);
  for (size_t idx = 0; idx < weight.size(); idx++) {
    weight[idx] = round_input(0.25f * std::cos(static_cast<float>(idx) * 0.21f));
  }
  std::vector<float> bias(D, 0.0f);
  if (c.with_bias) {
    for (int d = 0; d < D; d++) bias[d] = round_input(0.01f * static_cast<float>(d) - 0.02f);
  }
  const std::vector<float>* bias_ptr = c.with_bias ? &bias : nullptr;

  std::vector<float> packed_input, packed_output;
  std::vector<float> packed_initial_state(static_cast<size_t>(B) * slot_elems, 0.0f);
  std::vector<float> packed_final_state(static_cast<size_t>(B) * slot_elems, 0.0f);
  std::vector<float> packed_state_updates(static_cast<size_t>(B) * C * D, 0.0f);
  std::vector<float> sequential_states(static_cast<size_t>(B) * C * slot_elems, 0.0f);
  std::vector<int> clamped_capture_count(B, 0);

  int seed = 0;
  for (int i = 0; i < B; i++) {
    const int L = c.seq_lens[i];
    std::vector<float> input(static_cast<size_t>(D) * L);
    if (c.adversarial_constants) {
      const float value = round_input((i % 2 == 0) ? 1000.0f : -1000.0f);
      std::fill(input.begin(), input.end(), value);
    } else {
      for (size_t idx = 0; idx < input.size(); idx++) {
        input[idx] = round_input(0.5f * std::sin(static_cast<float>(idx + seed) * 0.37f));
      }
    }
    seed += 53;

    std::vector<float> initial_state(slot_elems, 0.0f);
    if (c.with_initial_state) {
      for (size_t idx = 0; idx < initial_state.size(); idx++) {
        initial_state[idx] = round_input(0.1f * std::cos(static_cast<float>(idx + i * 11) * 0.3f));
      }
    }
    const std::vector<float>* past = &initial_state;

    std::vector<float> output_i, final_state_i;
    CausalConvWithStateReference(input, weight, bias_ptr, past, output_i, final_state_i,
                                 1, D, L, K, c.activation, c.dilation);

    std::vector<float> input_td = TransposeDL_to_LD(input, D, L);
    std::vector<float> output_td = TransposeDL_to_LD(output_i, D, L);
    packed_input.insert(packed_input.end(), input_td.begin(), input_td.end());
    packed_output.insert(packed_output.end(), output_td.begin(), output_td.end());

    if (C > 0) {
      clamped_capture_count[i] = std::max(0, std::min({static_cast<int>(c.capture_count[i]), C, L}));
      for (int t = 0; t < clamped_capture_count[i]; ++t) {
        std::copy_n(input_td.begin() + static_cast<size_t>(t) * D, D,
                    packed_state_updates.begin() + (static_cast<size_t>(i) * C + t) * D);
        if (c.verify_compact_replay) {
          std::vector<float> prefix_output, prefix_state;
          const std::vector<float> input_prefix = SliceCausalConvPrefix(input, D, L, t + 1);
          CausalConvWithStateReference(input_prefix, weight, bias_ptr, past, prefix_output, prefix_state,
                                       1, D, t + 1, K, c.activation, c.dilation);
          std::copy(prefix_state.begin(), prefix_state.end(),
                    sequential_states.begin() +
                        (static_cast<size_t>(i) * C + t) * slot_elems);
        }
      }
    }

    std::copy(initial_state.begin(), initial_state.end(),
              packed_initial_state.begin() + static_cast<size_t>(i) * slot_elems);
    std::copy(final_state_i.begin(), final_state_i.end(),
              packed_final_state.begin() + static_cast<size_t>(i) * slot_elems);
  }

  OpTester tester("VarlenCausalConvWithState", 1, onnxruntime::kMSDomain);
  tester.AddAttribute<std::string>("activation", c.activation);
  if (c.dilation != 1) {
    tester.AddAttribute<int64_t>("dilation", static_cast<int64_t>(c.dilation));
  }
  if (C > 0) {
    tester.AddAttribute<int64_t>("state_update_capacity", static_cast<int64_t>(C));
  }

  const std::vector<int64_t> cu_seqlens_dims = {B + 1};
  const std::vector<int64_t> input_dims = {total_tokens, D};
  const std::vector<int64_t> weight_dims = {D, 1, K};
  const std::vector<int64_t> bias_dims = {D};
  const std::vector<int64_t> state_dims = {B, D, pad};
  const std::vector<int64_t> state_update_dims = {B, C, D};

  // OpTester::AddOutput takes (sort_output, rel_error, abs_error); a single shared tolerance
  // plays both roles here since ragged packing/unpacking is exact and float error is small.
  const float tol = c.use_fp16 ? 0.02f : 0.01f;

  if (!c.use_fp16 && !c.use_bf16) {
    tester.AddInput<float>("input", input_dims, packed_input);
    tester.AddInput<float>("weight", weight_dims, weight);
    tester.AddInput<int32_t>("cumulative_sequence_length", cu_seqlens_dims, cu_seqlens);
    if (c.with_bias) {
      tester.AddInput<float>("bias", bias_dims, bias);
    } else {
      tester.AddOptionalInputEdge<float>();
    }
    tester.AddInput<float>("initial_state", state_dims, packed_initial_state);
    if (C > 0) {
      tester.AddInput<int32_t>("capture_count", {B}, c.capture_count);
    }
    tester.AddOutput<float>("output", input_dims, packed_output, false, tol, tol);
    tester.AddOutput<float>("final_state", state_dims, packed_final_state, false, tol, tol);
    if (C > 0 || c.request_state_update) {
      tester.AddOutput<float>("state_update", state_update_dims, packed_state_updates, false, tol, tol);
    } else {
      tester.AddOptionalOutputEdge<float>();
    }
  } else if (c.use_fp16) {
    tester.AddInput<MLFloat16>("input", input_dims, ToFloat16(packed_input));
    tester.AddInput<MLFloat16>("weight", weight_dims, ToFloat16(weight));
    tester.AddInput<int32_t>("cumulative_sequence_length", cu_seqlens_dims, cu_seqlens);
    if (c.with_bias) {
      tester.AddInput<MLFloat16>("bias", bias_dims, ToFloat16(bias));
    } else {
      tester.AddOptionalInputEdge<MLFloat16>();
    }
    tester.AddInput<MLFloat16>("initial_state", state_dims, ToFloat16(packed_initial_state));
    if (C > 0) {
      tester.AddInput<int32_t>("capture_count", {B}, c.capture_count);
    }
    tester.AddOutput<MLFloat16>("output", input_dims, ToFloat16(packed_output), false, tol, tol);
    tester.AddOutput<MLFloat16>("final_state", state_dims, ToFloat16(packed_final_state), false, tol, tol);
    if (C > 0 || c.request_state_update) {
      tester.AddOutput<MLFloat16>("state_update", state_update_dims,
                                  ToFloat16(packed_state_updates), false, tol, tol);
    } else {
      tester.AddOptionalOutputEdge<MLFloat16>();
    }
  } else {
    tester.AddInput<BFloat16>("input", input_dims, ToBFloat16(packed_input));
    tester.AddInput<BFloat16>("weight", weight_dims, ToBFloat16(weight));
    tester.AddInput<int32_t>("cumulative_sequence_length", cu_seqlens_dims, cu_seqlens);
    if (c.with_bias) {
      tester.AddInput<BFloat16>("bias", bias_dims, ToBFloat16(bias));
    } else {
      tester.AddOptionalInputEdge<BFloat16>();
    }
    tester.AddInput<BFloat16>("initial_state", state_dims, ToBFloat16(packed_initial_state));
    if (C > 0) {
      tester.AddInput<int32_t>("capture_count", {B}, c.capture_count);
    }
    tester.AddOutput<BFloat16>("output", input_dims, ToBFloat16(packed_output), false, 0.02f, 0.02f);
    tester.AddOutput<BFloat16>("final_state", state_dims, ToBFloat16(packed_final_state), false, 0.02f, 0.02f);
    if (C > 0 || c.request_state_update) {
      tester.AddOutput<BFloat16>("state_update", state_update_dims,
                                 ToBFloat16(packed_state_updates), false, 0.02f, 0.02f);
    } else {
      tester.AddOptionalOutputEdge<BFloat16>();
    }
  }

  if (c.verify_compact_replay) {
    ORT_ENFORCE(!c.use_fp16 && !c.use_bf16 && C > 0);
    tester.SetCustomOutputVerifier(
        [=](const std::vector<OrtValue>& fetches, const std::string&) {
          ASSERT_EQ(fetches.size(), 3u);
          const Tensor& output_tensor = fetches[0].Get<Tensor>();
          const Tensor& final_state_tensor = fetches[1].Get<Tensor>();
          const Tensor& state_update_tensor = fetches[2].Get<Tensor>();
          EXPECT_EQ(state_update_tensor.Shape(), TensorShape({B, C, D}));

          auto expect_near = [tol](const float* actual, const std::vector<float>& expected,
                                   const char* name) {
            for (size_t i = 0; i < expected.size(); ++i) {
              ASSERT_NEAR(actual[i], expected[i], tol) << name << " element " << i;
            }
          };
          expect_near(output_tensor.Data<float>(), packed_output, "output");
          expect_near(final_state_tensor.Data<float>(), packed_final_state, "final_state");
          expect_near(state_update_tensor.Data<float>(), packed_state_updates, "state_update");

          const float* updates = state_update_tensor.Data<float>();
          for (int b = 0; b < B; ++b) {
            for (int t = clamped_capture_count[b]; t < C; ++t) {
              for (int d = 0; d < D; ++d) {
                EXPECT_EQ(updates[(static_cast<size_t>(b) * C + t) * D + d], 0.0f)
                    << "inactive slot b=" << b << " t=" << t << " channel=" << d;
              }
            }

            std::vector<float> replay(
                packed_initial_state.begin() + static_cast<size_t>(b) * slot_elems,
                packed_initial_state.begin() + static_cast<size_t>(b + 1) * slot_elems);
            for (int t = 0; t < clamped_capture_count[b]; ++t) {
              for (int d = 0; d < D; ++d) {
                float* channel_state = replay.data() + static_cast<size_t>(d) * pad;
                for (int k = 0; k + 1 < pad; ++k) {
                  channel_state[k] = channel_state[k + 1];
                }
                if (pad > 0) {
                  channel_state[pad - 1] = updates[(static_cast<size_t>(b) * C + t) * D + d];
                }
              }

              const float* expected = sequential_states.data() +
                                      (static_cast<size_t>(b) * C + t) * slot_elems;
              for (size_t i = 0; i < slot_elems; ++i) {
                ASSERT_EQ(replay[i], expected[i])
                    << "captured prefix " << t + 1 << " batch " << b << " state element " << i;
              }
            }
          }
        });
  }

  std::vector<std::unique_ptr<IExecutionProvider>> execution_providers;
  execution_providers.push_back(std::move(ep));
  tester.Run(OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &execution_providers);
}

}  // namespace

TEST(ContribOpVarlenCausalConvWithStateTest, UnequalLengths) {
  VarlenCausalConvCase c;
  c.seq_lens = {3, 1, 2};
  RunVarlenCausalConvCase(c);
}

// Every request contributes exactly one token, selecting the all-ones decode fast path. The
// path must still read and validate each exact [b, b + 1] interval.
TEST(ContribOpVarlenCausalConvWithStateTest, AllOnesDecode) {
  VarlenCausalConvCase c;
  c.seq_lens = {1, 1, 1, 1};
  c.with_initial_state = true;
  RunVarlenCausalConvCase(c);
}

TEST(ContribOpVarlenCausalConvWithStateTest, SingleRequestPrefill) {
  VarlenCausalConvCase c;
  c.seq_lens = {6};
  RunVarlenCausalConvCase(c);
}

TEST(ContribOpVarlenCausalConvWithStateTest, BatchedShortSequences) {
  for (const auto& shape : {std::pair{128, 8}, std::pair{512, 2}}) {
    for (int type = 0; type < 3; ++type) {
      VarlenCausalConvCase c;
      c.seq_lens.assign(static_cast<size_t>(shape.first), shape.second);
      c.channels = 130;
      c.kernel_size = 4;
      c.with_initial_state = true;
      c.use_fp16 = type == 1;
      c.use_bf16 = type == 2;
      RunVarlenCausalConvCase(c);
    }
  }
}

TEST(ContribOpVarlenCausalConvWithStateTest, PackedTokenTilesRespectRequestBoundaries) {
  for (const auto& kernel : {std::pair{4, 1}, std::pair{3, 2}, std::pair{1, 1}, std::pair{5, 3}}) {
    for (int type = 0; type < 3; ++type) {
      VarlenCausalConvCase c;
      c.seq_lens = {1, 2, 33, 34, 49, 81};
      c.channels = 130;
      c.kernel_size = kernel.first;
      c.dilation = kernel.second;
      c.activation = "none";
      c.with_bias = false;
      c.with_initial_state = true;
      c.adversarial_constants = true;
      c.use_fp16 = type == 1;
      c.use_bf16 = type == 2;
      RunVarlenCausalConvCase(c);
    }
  }
}

TEST(ContribOpVarlenCausalConvWithStateTest, PackedTokenTilesWithCompactCapture) {
  for (const auto& kernel : {std::pair{4, 1}, std::pair{5, 3}}) {
    VarlenCausalConvCase c;
    c.seq_lens = {1, 2, 33, 34, 49, 81};
    c.channels = 130;
    c.kernel_size = kernel.first;
    c.dilation = kernel.second;
    c.with_initial_state = true;
    c.state_update_capacity = 8;
    c.capture_count = {0, 1, 4, 40, -1, 6};
    c.request_state_update = true;
    c.verify_compact_replay = true;
    RunVarlenCausalConvCase(c);
  }
}

TEST(ContribOpVarlenCausalConvWithStateTest, WithInitialState) {
  VarlenCausalConvCase c;
  c.seq_lens = {3, 1, 2};
  c.with_initial_state = true;
  RunVarlenCausalConvCase(c);
}

TEST(ContribOpVarlenCausalConvWithStateTest, NoActivation) {
  VarlenCausalConvCase c;
  c.seq_lens = {3, 1, 2};
  c.activation = "none";
  RunVarlenCausalConvCase(c);
}

// dilation widens the carry state to (kernel_size - 1) * dilation while keeping the packed
// token-major layout, so the ragged path must stride its taps rather than read adjacent tokens.
TEST(ContribOpVarlenCausalConvWithStateTest, DilatedRagged) {
  VarlenCausalConvCase c;
  c.seq_lens = {5, 1, 3};
  c.kernel_size = 3;
  c.dilation = 2;
  c.with_initial_state = true;
  RunVarlenCausalConvCase(c);
}

// One token per request selects the decode fast path, which must apply the same tap stride.
TEST(ContribOpVarlenCausalConvWithStateTest, DilatedDecode) {
  VarlenCausalConvCase c;
  c.seq_lens = {1, 1, 1};
  c.kernel_size = 4;
  c.dilation = 3;
  c.with_initial_state = true;
  c.state_update_capacity = 1;
  c.capture_count = {1, 1, 1};
  RunVarlenCausalConvCase(c);
}

// Multi-token requests with a positive state_update_capacity: the ragged (non-decode) path must
// capture the compact state update while striding its taps. DilatedRagged leaves the capacity at
// zero and DilatedDecode only reaches the decode kernel, so this is the only case that runs the
// general kernel's capture with dilation > 1. The capture counts deliberately straddle both the
// capacity and the per-request sequence length so the clamping is exercised too.
TEST(ContribOpVarlenCausalConvWithStateTest, DilatedRaggedWithStateUpdate) {
  VarlenCausalConvCase c;
  c.seq_lens = {5, 1, 3};
  c.kernel_size = 3;
  c.dilation = 2;
  c.with_initial_state = true;
  c.state_update_capacity = 4;
  c.capture_count = {5, 0, 2};
  RunVarlenCausalConvCase(c);
}

TEST(ContribOpVarlenCausalConvWithStateTest, DilatedFp16) {
  VarlenCausalConvCase c;
  c.seq_lens = {4, 2};
  c.kernel_size = 3;
  c.dilation = 2;
  c.with_initial_state = true;
  c.use_fp16 = true;
  RunVarlenCausalConvCase(c);
}

TEST(ContribOpVarlenCausalConvWithStateTest, SwishActivation) {
  VarlenCausalConvCase c;
  c.seq_lens = {2, 3};
  c.activation = "swish";
  RunVarlenCausalConvCase(c);
}

TEST(ContribOpVarlenCausalConvWithStateTest, NoBias) {
  VarlenCausalConvCase c;
  c.seq_lens = {3, 1, 2};
  c.with_bias = false;
  RunVarlenCausalConvCase(c);
}

TEST(ContribOpVarlenCausalConvWithStateTest, KernelSize2) {
  VarlenCausalConvCase c;
  c.seq_lens = {3, 1, 2};
  c.kernel_size = 2;
  RunVarlenCausalConvCase(c);
}

TEST(ContribOpVarlenCausalConvWithStateTest, KernelSize1) {
  VarlenCausalConvCase c;
  c.seq_lens = {3, 1, 2};
  c.kernel_size = 1;
  RunVarlenCausalConvCase(c);
}

TEST(ContribOpVarlenCausalConvWithStateTest, KernelSize5) {
  VarlenCausalConvCase c;
  c.seq_lens = {4, 3, 5};
  c.kernel_size = 5;
  RunVarlenCausalConvCase(c);
}

TEST(ContribOpVarlenCausalConvWithStateTest, ManyChannels) {
  VarlenCausalConvCase c;
  c.seq_lens = {5, 2, 4};
  // Exceeds the general kernel's 256-channel tile so the final partial tile,
  // block-to-request mapping, and contiguous channel accesses are exercised.
  c.channels = 513;
  RunVarlenCausalConvCase(c);
}

TEST(ContribOpVarlenCausalConvWithStateTest, SharedStateShrinksToPartialWarpAlignedTiles) {
  VarlenCausalConvCase c;
  c.seq_lens = {2, 1};
  // For float, K=50 supports at most 250 channels by shared-memory budget.
  // C=225 is rounded down to a 224-thread tile, leaving one partial tile.
  c.channels = 225;
  c.kernel_size = 50;
  c.with_initial_state = true;
  RunVarlenCausalConvCase(c);
}

TEST(ContribOpVarlenCausalConvWithStateTest, SharedStateShrinksBelowOneWarp) {
  VarlenCausalConvCase c;
  c.seq_lens = {2, 1};
  // For float, K=386 permits only 31 channels in the 48-KiB budget.
  c.channels = 33;
  c.kernel_size = 386;
  c.with_initial_state = true;
  RunVarlenCausalConvCase(c);
}

TEST(ContribOpVarlenCausalConvWithStateTest, CompactCaptureMatchesSequentialPrefixes) {
  VarlenCausalConvCase c;
  c.seq_lens = {10, 5, 1, 8};
  c.channels = 5;
  c.kernel_size = 4;
  c.with_initial_state = true;
  c.state_update_capacity = 8;
  c.capture_count = {-1, 0, 3, 9};
  c.verify_compact_replay = true;
  RunVarlenCausalConvCase(c);
}

TEST(ContribOpVarlenCausalConvWithStateTest, AllOnesDecodeCompactCapture) {
  VarlenCausalConvCase c;
  c.seq_lens = {1, 1, 1, 1};
  c.with_initial_state = true;
  c.state_update_capacity = 2;
  c.capture_count = {-1, 0, 1, 2};
  c.verify_compact_replay = true;
  RunVarlenCausalConvCase(c);
}

TEST(ContribOpVarlenCausalConvWithStateTest, CompactOutputOmittedWhenCapacityIsZero) {
  VarlenCausalConvCase c;
  c.seq_lens = {2, 1, 2};
  RunVarlenCausalConvCase(c);
}

TEST(ContribOpVarlenCausalConvWithStateTest, CompactOutputAllocatedWhenCapacityIsZero) {
  VarlenCausalConvCase c;
  c.seq_lens = {2, 1, 2};
  c.request_state_update = true;
  RunVarlenCausalConvCase(c);
}

TEST(ContribOpVarlenCausalConvWithStateTest, Float16) {
  VarlenCausalConvCase c;
  c.seq_lens = {1, 1, 1, 1};
  c.use_fp16 = true;
  RunVarlenCausalConvCase(c);
}

TEST(ContribOpVarlenCausalConvWithStateTest, Float16WithInitialState) {
  VarlenCausalConvCase c;
  c.seq_lens = {2, 4};
  c.with_initial_state = true;
  c.use_fp16 = true;
  RunVarlenCausalConvCase(c);
}

TEST(ContribOpVarlenCausalConvWithStateTest, BFloat16) {
  VarlenCausalConvCase c;
  c.seq_lens = {2, 3};
  c.with_initial_state = true;
  c.use_bf16 = true;
  RunVarlenCausalConvCase(c);
}

// Two adjacent requests filled with wildly different constant values, kernel_size >= 3 so at
// least two taps land before each request's own first token, and no past_state so those taps must
// resolve to zero. If the kernel ever read a negative local position from whatever packed input
// happens to sit immediately before a request's own range -- instead of branching to past_state
// or zero -- the leaked neighbor value here is 2000 away from correct and impossible to miss.
TEST(ContribOpVarlenCausalConvWithStateTest, AdjacentDistinctRequestsNoState) {
  VarlenCausalConvCase c;
  c.seq_lens = {4, 4, 4};
  c.kernel_size = 3;
  c.with_bias = false;
  c.with_initial_state = false;
  c.adversarial_constants = true;
  RunVarlenCausalConvCase(c);
}

// The compact update path must also preserve request boundaries.
TEST(ContribOpVarlenCausalConvWithStateTest, AdjacentDistinctRequestsWithCompactCapture) {
  VarlenCausalConvCase c;
  c.seq_lens = {4, 4, 4};
  c.kernel_size = 3;
  c.with_bias = false;
  c.with_initial_state = false;
  c.adversarial_constants = true;
  c.state_update_capacity = 3;
  c.capture_count = {3, 2, 1};
  c.verify_compact_replay = true;
  RunVarlenCausalConvCase(c);
}

// final_state from one packed call feeds initial_state for the next, with the same request
// lengths each call (the shape a continuous-batching decode step actually reuses), and two
// requests carried simultaneously so a slot mix-up between them would be caught. Mirrors the
// dense StateContinuity test's technique of chaining through the reference's own carried state.
TEST(ContribOpVarlenCausalConvWithStateTest, MultiCallStateCarry) {
  const int D = 2, K = 3, pad = K - 1;
  const std::vector<int> seq_lens = {2, 3};
  const int B = static_cast<int>(seq_lens.size());
  std::vector<int32_t> cu_seqlens(static_cast<size_t>(B) + 1, 0);
  for (int i = 0; i < B; i++) cu_seqlens[i + 1] = cu_seqlens[i] + seq_lens[i];
  const int total_tokens = cu_seqlens[B];

  const std::vector<float> weight = {0.2f, 0.3f, 0.5f, 0.1f, 0.4f, 0.5f};  // (D=2, K=3)
  const std::vector<float> bias = {0.05f, -0.05f};
  const size_t slot_elems = static_cast<size_t>(D) * pad;

  std::vector<float> state0(slot_elems, 0.0f), state1(slot_elems, 0.0f);
  std::vector<float>* states[2] = {&state0, &state1};

  for (int call = 0; call < 2; call++) {
    auto ep = TryGetEpWithVarlenCausalConvWithState();
    if (!ep) {
      GTEST_SKIP() << "VarlenCausalConvWithState kernel not registered";
      return;
    }

    std::vector<float> packed_input, packed_output;
    std::vector<float> packed_past_state(static_cast<size_t>(B) * slot_elems);
    std::vector<float> packed_present_state(static_cast<size_t>(B) * slot_elems);
    for (int i = 0; i < B; i++) {
      const int L = seq_lens[i];
      std::vector<float> input(static_cast<size_t>(D) * L);
      for (size_t idx = 0; idx < input.size(); idx++) {
        input[idx] = 0.2f * static_cast<float>(call + 1) +
                     0.1f * std::sin(static_cast<float>(idx + i * 5) * 0.4f);
      }
      const std::vector<float>* past_ptr = (call == 0) ? nullptr : states[i];
      std::vector<float> output_i, next_state_i;
      CausalConvWithStateReference(input, weight, &bias, past_ptr, output_i, next_state_i,
                                   1, D, L, K, "none");

      std::vector<float> input_td = TransposeDL_to_LD(input, D, L);
      std::vector<float> output_td = TransposeDL_to_LD(output_i, D, L);
      packed_input.insert(packed_input.end(), input_td.begin(), input_td.end());
      packed_output.insert(packed_output.end(), output_td.begin(), output_td.end());
      if (call > 0) {
        std::copy(states[i]->begin(), states[i]->end(),
                  packed_past_state.begin() + static_cast<size_t>(i) * slot_elems);
      }
      std::copy(next_state_i.begin(), next_state_i.end(),
                packed_present_state.begin() + static_cast<size_t>(i) * slot_elems);
      *states[i] = next_state_i;
    }

    const std::vector<int64_t> input_dims = {total_tokens, D};
    const std::vector<int64_t> weight_dims = {D, 1, K};
    const std::vector<int64_t> bias_dims = {D};
    const std::vector<int64_t> state_dims = {B, D, pad};

    OpTester tester("VarlenCausalConvWithState", 1, onnxruntime::kMSDomain);
    tester.AddAttribute<std::string>("activation", std::string("none"));
    tester.AddInput<float>("input", input_dims, packed_input);
    tester.AddInput<float>("weight", weight_dims, weight);
    tester.AddInput<int32_t>("cumulative_sequence_length", {B + 1}, cu_seqlens);
    tester.AddInput<float>("bias", bias_dims, bias);
    tester.AddInput<float>("initial_state", state_dims, packed_past_state);
    tester.AddOutput<float>("output", input_dims, packed_output, false, 0.01f, 0.01f);
    tester.AddOutput<float>("final_state", state_dims, packed_present_state, false, 0.01f, 0.01f);
    tester.AddOptionalOutputEdge<float>();

    std::vector<std::unique_ptr<IExecutionProvider>> execution_providers;
    execution_providers.push_back(std::move(ep));
    tester.Run(OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &execution_providers);
  }
}

static void RunAliasedStateTwoCallContinuationIOBinding(
    int total_tokens,
    int kernel_size,
    const std::vector<float>& expected_output,
    const std::vector<float>& expected_state,
    uint64_t max_storage_buffer_binding_size = 0,
    bool force_cpu = false,
    bool dynamic = false) {
  auto ep = force_cpu
                ? DefaultCpuExecutionProvider()
                : (max_storage_buffer_binding_size == 0
                       ? TryGetEpWithVarlenCausalConvWithState()
                       : GetWebGpuEpWithTestStorageBufferBindingSize(max_storage_buffer_binding_size));
  if (!ep) {
    GTEST_SKIP() << "VarlenCausalConvWithState execution provider not available";
    return;
  }
  const int pad = kernel_size - 1;
  const int channels = dynamic ? 258 : 1;

  std::unordered_map<std::string, int> domain_to_version = {{kMSDomain, 1}};
  std::vector<ONNX_NAMESPACE::FunctionProto> functions;
  auto model = std::make_unique<Model>(
      "varlen_causal_conv_alias", true, ModelMetaData(), PathString(),
      IOnnxRuntimeOpSchemaRegistryList(), domain_to_version, functions,
      DefaultLoggingManager().DefaultLogger(), ModelOptions(true, true));
  auto& graph = model->MainGraph();
  std::vector<ONNX_NAMESPACE::TypeProto> types;
  types.reserve(dynamic ? 9 : 7);
  auto tensor_type = [&](int elem_type, std::initializer_list<int64_t> dims) {
    types.emplace_back();
    auto* type = &types.back();
    type->mutable_tensor_type()->set_elem_type(elem_type);
    for (int64_t dim : dims) {
      type->mutable_tensor_type()->mutable_shape()->add_dim()->set_dim_value(dim);
    }
    return type;
  };
  auto& input_arg = graph.GetOrCreateNodeArg(
      "input", tensor_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT, {total_tokens, channels}));
  auto& weight_arg = graph.GetOrCreateNodeArg(
      "weight", tensor_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT, {channels, 1, kernel_size}));
  auto& offsets_arg = graph.GetOrCreateNodeArg(
      "cumulative_sequence_length",
      tensor_type(ONNX_NAMESPACE::TensorProto_DataType_INT32, {2}));
  auto& empty = graph.GetOrCreateNodeArg("", nullptr);
  auto& state_arg = graph.GetOrCreateNodeArg(
      "initial_state", tensor_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT, {1, channels, pad}));
  auto& output_arg = graph.GetOrCreateNodeArg(
      "output", tensor_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT, {total_tokens, channels}));
  auto& final_arg = graph.GetOrCreateNodeArg(
      "final_state", tensor_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT, {1, channels, pad}));
  std::vector<NodeArg*> inputs = {&input_arg, &weight_arg, &offsets_arg, &empty, &state_arg};
  if (dynamic) {
    auto& delta_arg = graph.GetOrCreateNodeArg(
        "kernel_delta", tensor_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT, {total_tokens, 2, channels}));
    auto& mask_arg = graph.GetOrCreateNodeArg(
        "previous_mask", tensor_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT, {total_tokens, 1}));
    inputs.insert(inputs.end(), {&empty, &delta_arg, &mask_arg});
  }
  std::vector<NodeArg*> outputs = {&output_arg, &final_arg};
  auto& node = graph.AddNode("varlen", "VarlenCausalConvWithState", "alias continuation",
                             inputs, outputs, nullptr, kMSDomain);
  node.SetExecutionProviderType(ep->Type());
  ASSERT_STATUS_OK(graph.Resolve());

  std::string serialized;
  ASSERT_TRUE(model->ToProto().SerializeToString(&serialized));
  std::stringstream stream(serialized);
  SessionOptions options;
  InferenceSession session(options, GetEnvironment());
  IExecutionProvider* ep_ptr = ep.get();
  const bool is_cpu_ep = ep_ptr->Type() == kCpuExecutionProvider;
  if (!is_cpu_ep) {
    ASSERT_STATUS_OK(session.RegisterExecutionProvider(std::move(ep)));
  }
  auto cpu_alloc = TestCPUExecutionProvider()->CreatePreferredAllocators()[0];
  OrtMemoryInfo copied_device_info = cpu_alloc->Info();
  if (!is_cpu_ep) {
    auto allocators = ep_ptr->CreatePreferredAllocators();
    const OrtMemoryInfo* device_info = nullptr;
    for (const auto& allocator : allocators) {
      if (allocator->Info().device.Type() == OrtDevice::GPU &&
          allocator->Info().mem_type == OrtMemTypeDefault) {
        device_info = &allocator->Info();
      }
    }
    ASSERT_NE(device_info, nullptr);
    copied_device_info = *device_info;
  }
  ASSERT_STATUS_OK(session.Load(stream));
  ASSERT_STATUS_OK(session.Initialize());
  auto device_alloc = is_cpu_ep ? cpu_alloc : session.GetAllocator(copied_device_info);
  ASSERT_NE(device_alloc, nullptr);

  auto make_device = [&](const auto& data, MLDataType data_type, const TensorShape& shape) {
    using Elem = typename std::decay_t<decltype(data)>::value_type;
    if (is_cpu_ep) {
      Tensor dst(data_type, shape, device_alloc);
      if (!data.empty()) {
        std::memcpy(dst.MutableDataRaw(), data.data(), data.size() * sizeof(Elem));
      }
      OrtValue result;
      Tensor::InitOrtValue(std::move(dst), result);
      return result;
    }
    Tensor cpu(data_type, shape, const_cast<Elem*>(data.data()), cpu_alloc->Info());
    Tensor gpu(data_type, shape, device_alloc);
    ORT_THROW_IF_ERROR(ep_ptr->GetDataTransfer()->CopyTensor(cpu, gpu));
    OrtValue result;
    Tensor::InitOrtValue(std::move(gpu), result);
    return result;
  };
  std::vector<float> input(static_cast<size_t>(total_tokens) * channels);
  for (int token = 0; token < total_tokens; ++token) {
    std::fill_n(input.begin() + static_cast<size_t>(token) * channels, channels, static_cast<float>(token + 1));
  }
  auto input_value = make_device(input, DataTypeImpl::GetType<float>(),
                                 TensorShape({total_tokens, channels}));
  auto weight_value = make_device(std::vector<float>(static_cast<size_t>(channels) * kernel_size, 1.0f),
                                  DataTypeImpl::GetType<float>(), TensorShape({channels, 1, kernel_size}));
  auto offsets_value = make_device(std::vector<int32_t>{0, total_tokens}, DataTypeImpl::GetType<int32_t>(),
                                   TensorShape({2}));
  auto state_value = make_device(std::vector<float>(static_cast<size_t>(channels) * pad),
                                 DataTypeImpl::GetType<float>(), TensorShape({1, channels, pad}));
  auto output_value = make_device(std::vector<float>(static_cast<size_t>(total_tokens) * channels),
                                  DataTypeImpl::GetType<float>(), TensorShape({total_tokens, channels}));

  std::unique_ptr<IOBinding> binding;
  ASSERT_STATUS_OK(session.NewIOBinding(&binding));
  ASSERT_STATUS_OK(binding->BindInput("input", input_value));
  ASSERT_STATUS_OK(binding->BindInput("weight", weight_value));
  ASSERT_STATUS_OK(binding->BindInput("cumulative_sequence_length", offsets_value));
  ASSERT_STATUS_OK(binding->BindInput("initial_state", state_value));
  if (dynamic) {
    auto delta_value = make_device(std::vector<float>(static_cast<size_t>(total_tokens) * 2 * channels, 0.0f),
                                   DataTypeImpl::GetType<float>(), TensorShape({total_tokens, 2, channels}));
    auto mask_value = make_device(std::vector<float>(static_cast<size_t>(total_tokens), 1.0f),
                                  DataTypeImpl::GetType<float>(), TensorShape({total_tokens, 1}));
    ASSERT_STATUS_OK(binding->BindInput("kernel_delta", delta_value));
    ASSERT_STATUS_OK(binding->BindInput("previous_mask", mask_value));
  }
  ASSERT_STATUS_OK(binding->BindOutput("output", output_value));
  ASSERT_STATUS_OK(binding->BindOutput("final_state", state_value));
  RunOptions run_options;
  ASSERT_STATUS_OK(session.Run(run_options, *binding));
  ASSERT_STATUS_OK(session.Run(run_options, *binding));
  ASSERT_EQ(binding->GetOutputs().size(), 2u);
  EXPECT_EQ(binding->GetOutputs()[1].Get<Tensor>().Data<float>(),
            state_value.Get<Tensor>().Data<float>());

  std::vector<float> actual_state(static_cast<size_t>(channels) * pad);
  if (is_cpu_ep) {
    if (pad > 0) {
      std::memcpy(actual_state.data(), state_value.Get<Tensor>().Data<float>(),
                  actual_state.size() * sizeof(float));
    }
  } else {
    Tensor cpu_result(DataTypeImpl::GetType<float>(), TensorShape({1, channels, pad}),
                      actual_state.data(), cpu_alloc->Info());
    ASSERT_STATUS_OK(ep_ptr->GetDataTransfer()->CopyTensor(state_value.Get<Tensor>(), cpu_result));
  }
  for (int channel = 0; channel < channels; ++channel) {
    for (int position = 0; position < pad; ++position) {
      EXPECT_EQ(actual_state[static_cast<size_t>(channel) * pad + position], expected_state[position]);
    }
  }

  std::vector<float> actual_output(static_cast<size_t>(total_tokens) * channels);
  if (is_cpu_ep) {
    std::memcpy(actual_output.data(), output_value.Get<Tensor>().Data<float>(),
                actual_output.size() * sizeof(float));
  } else {
    Tensor cpu_output(DataTypeImpl::GetType<float>(), TensorShape({total_tokens, channels}),
                      actual_output.data(), cpu_alloc->Info());
    ASSERT_STATUS_OK(ep_ptr->GetDataTransfer()->CopyTensor(output_value.Get<Tensor>(), cpu_output));
  }
  for (int token = 0; token < total_tokens; ++token) {
    for (int channel = 0; channel < channels; ++channel) {
      EXPECT_EQ(actual_output[static_cast<size_t>(token) * channels + channel], expected_output[token]);
    }
  }
}

#ifdef USE_CUDA
TEST(ContribOpVarlenCausalConvWithStateTest, DynamicAliasedGeneralTwoCallContinuation) {
  if (!HasCudaEnvironment(0)) GTEST_SKIP() << "CUDA device not available";
  RunAliasedStateTwoCallContinuationIOBinding(3, 2, {4.0f, 3.0f, 5.0f}, {3.0f}, 0, false, true);
}

TEST(ContribOpVarlenCausalConvWithStateTest, DynamicAliasedDecodeTwoCallContinuation) {
  if (!HasCudaEnvironment(0)) GTEST_SKIP() << "CUDA device not available";
  RunAliasedStateTwoCallContinuationIOBinding(1, 2, {2.0f}, {1.0f}, 0, false, true);
}

TEST(ContribOpVarlenCausalConvWithStateTest, DynamicAliasedLongPrefillTwoCallContinuation) {
  if (!HasCudaEnvironment(0)) GTEST_SKIP() << "CUDA device not available";
  for (int length : {33, 257}) {
    std::vector<float> expected(static_cast<size_t>(length));
    expected[0] = static_cast<float>(length + 1);
    for (int token = 1; token < length; ++token) {
      expected[token] = static_cast<float>(2 * token + 1);
    }
    RunAliasedStateTwoCallContinuationIOBinding(
        length, 2, expected, {static_cast<float>(length)}, 0, false, true);
  }
}
#endif

TEST(ContribOpVarlenCausalConvWithStateTest, PendingStateUpdateRejectsFinalStateOverlap) {
  auto run_case = [&](bool use_cuda, bool overlap_final_state) {
    std::unique_ptr<IExecutionProvider> ep =
        use_cuda ? DefaultCudaExecutionProvider() : DefaultCpuExecutionProvider();
    if (!ep) return;
    if (use_cuda && !HasCudaEnvironment(0)) return;
    IExecutionProvider* ep_ptr = ep.get();

    constexpr int64_t kBatch = 1;
    constexpr int64_t kTokens = 2;
    constexpr int64_t kChannels = 4;
    constexpr int64_t kKernel = 4;
    constexpr int64_t kPad = kKernel - 1;
    constexpr int64_t kCap = 2;
    const int64_t state_elems = kBatch * kChannels * kPad;
    const int64_t update_elems = kBatch * kCap * kChannels;

    std::unordered_map<std::string, int> domain_to_version = {{kMSDomain, 1}};
    std::vector<ONNX_NAMESPACE::FunctionProto> functions;
    auto model = std::make_unique<Model>(
        "varlen_conv_pending_overlap", true, ModelMetaData(), PathString(),
        IOnnxRuntimeOpSchemaRegistryList(), domain_to_version, functions,
        DefaultLoggingManager().DefaultLogger(), ModelOptions(true, true));
    auto& graph = model->MainGraph();
    std::vector<ONNX_NAMESPACE::TypeProto> types;
    types.reserve(12);
    auto make_type = [&](int elem_type, std::initializer_list<int64_t> dims) {
      types.emplace_back();
      auto* t = &types.back();
      t->mutable_tensor_type()->set_elem_type(elem_type);
      for (int64_t d : dims) t->mutable_tensor_type()->mutable_shape()->add_dim()->set_dim_value(d);
      return t;
    };
    auto& x_arg = graph.GetOrCreateNodeArg("x", make_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT, {kTokens, kChannels}));
    auto& w_arg = graph.GetOrCreateNodeArg("w", make_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT, {kChannels, 1, kKernel}));
    auto& cu_arg = graph.GetOrCreateNodeArg("cu", make_type(ONNX_NAMESPACE::TensorProto_DataType_INT32, {kBatch + 1}));
    auto& empty = graph.GetOrCreateNodeArg("", nullptr);
    auto& s0_arg = graph.GetOrCreateNodeArg("s0", make_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT, {kBatch, kChannels, kPad}));
    auto& cap_arg = graph.GetOrCreateNodeArg("cap", make_type(ONNX_NAMESPACE::TensorProto_DataType_INT32, {kBatch}));
    auto& pend_arg = graph.GetOrCreateNodeArg("pending", make_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT, {kBatch, kCap, kChannels}));
    auto& pcnt_arg = graph.GetOrCreateNodeArg("pending_count", make_type(ONNX_NAMESPACE::TensorProto_DataType_INT32, {kBatch}));
    auto& y_arg = graph.GetOrCreateNodeArg("y", make_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT, {kTokens, kChannels}));
    auto& fs_arg = graph.GetOrCreateNodeArg("final_state", make_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT, {kBatch, kChannels, kPad}));
    auto& su_arg = graph.GetOrCreateNodeArg("state_update", make_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT, {kBatch, kCap, kChannels}));
    auto& node = graph.AddNode(
        "conv", "VarlenCausalConvWithState", "overlap test",
        {&x_arg, &w_arg, &cu_arg, &empty, &s0_arg, &cap_arg, &empty, &empty, &empty, &empty, &empty, &pend_arg, &pcnt_arg},
        {&y_arg, &fs_arg, &su_arg}, nullptr, kMSDomain);
    node.AddAttribute("state_update_capacity", kCap);
    node.SetExecutionProviderType(ep->Type());
    ASSERT_STATUS_OK(graph.Resolve());

    std::string serialized;
    ASSERT_TRUE(model->ToProto().SerializeToString(&serialized));
    std::stringstream stream(serialized);
    SessionOptions options;
    InferenceSession session(options, GetEnvironment());
    if (use_cuda) ASSERT_STATUS_OK(session.RegisterExecutionProvider(std::move(ep)));
    ASSERT_STATUS_OK(session.Load(stream));
    ASSERT_STATUS_OK(session.Initialize());

    auto cpu_alloc = TestCPUExecutionProvider()->CreatePreferredAllocators()[0];
    OrtMemoryInfo mem_info = cpu_alloc->Info();
    if (use_cuda) {
      for (const auto& candidate : ep_ptr->CreatePreferredAllocators()) {
        if (candidate->Info().device.Type() == OrtDevice::GPU && candidate->Info().mem_type == OrtMemTypeDefault) {
          mem_info = candidate->Info();
        }
      }
    }
    auto alloc = use_cuda ? session.GetAllocator(mem_info) : cpu_alloc;
    ASSERT_NE(alloc, nullptr);

    const int64_t backing_elems = std::max(state_elems, update_elems) + 4;
    void* backing = alloc->Alloc(static_cast<size_t>(backing_elems) * sizeof(float));
    ASSERT_NE(backing, nullptr);
    auto wrap = [&](void* ptr, MLDataType dt, const TensorShape& shape) {
      OrtValue val;
      Tensor::InitOrtValue(dt, shape, ptr, mem_info, val);
      return val;
    };
    auto to_ort = [](Tensor& t) {
      OrtValue v;
      Tensor::InitOrtValue(t.DataType(), t.Shape(), t.MutableDataRaw(), t.Location(), v);
      return v;
    };
    Tensor x_t(DataTypeImpl::GetType<float>(), {kTokens, kChannels}, alloc);
    Tensor w_t(DataTypeImpl::GetType<float>(), {kChannels, 1, kKernel}, alloc);
    Tensor cu_t(DataTypeImpl::GetType<int32_t>(), {kBatch + 1}, cpu_alloc);
    cu_t.MutableData<int32_t>()[0] = 0;
    cu_t.MutableData<int32_t>()[1] = static_cast<int32_t>(kTokens);
    Tensor cu_dev(DataTypeImpl::GetType<int32_t>(), {kBatch + 1}, alloc);
    if (use_cuda) {
#ifdef USE_CUDA
      ASSERT_EQ(cudaMemcpy(cu_dev.MutableDataRaw(), cu_t.DataRaw(), (kBatch + 1) * sizeof(int32_t), cudaMemcpyHostToDevice), cudaSuccess);
#endif
    }
    Tensor s0_t(DataTypeImpl::GetType<float>(), {kBatch, kChannels, kPad}, alloc);
    Tensor cap_t(DataTypeImpl::GetType<int32_t>(), {kBatch}, alloc);
    Tensor pcnt_t(DataTypeImpl::GetType<int32_t>(), {kBatch}, alloc);
    Tensor y_t(DataTypeImpl::GetType<float>(), {kTokens, kChannels}, alloc);
    Tensor other_t(DataTypeImpl::GetType<float>(),
                   overlap_final_state ? TensorShape{kBatch, kCap, kChannels} : TensorShape{kBatch, kChannels, kPad},
                   alloc);
    float* backing_f = static_cast<float*>(backing);
    OrtValue pend_v = wrap(backing_f, DataTypeImpl::GetType<float>(), {kBatch, kCap, kChannels});
    OrtValue fs_v = overlap_final_state
                        ? wrap(backing_f + 1, DataTypeImpl::GetType<float>(), {kBatch, kChannels, kPad})
                        : to_ort(other_t);
    OrtValue su_v = overlap_final_state
                        ? to_ort(other_t)
                        : wrap(backing_f + 1, DataTypeImpl::GetType<float>(), {kBatch, kCap, kChannels});

    std::unique_ptr<IOBinding> io;
    ASSERT_STATUS_OK(session.NewIOBinding(&io));
    ASSERT_STATUS_OK(io->BindInput("x", to_ort(x_t)));
    ASSERT_STATUS_OK(io->BindInput("w", to_ort(w_t)));
    ASSERT_STATUS_OK(io->BindInput("cu", use_cuda ? to_ort(cu_dev) : to_ort(cu_t)));
    ASSERT_STATUS_OK(io->BindInput("s0", to_ort(s0_t)));
    ASSERT_STATUS_OK(io->BindInput("cap", to_ort(cap_t)));
    ASSERT_STATUS_OK(io->BindInput("pending", pend_v));
    ASSERT_STATUS_OK(io->BindInput("pending_count", to_ort(pcnt_t)));
    ASSERT_STATUS_OK(io->BindOutput("y", to_ort(y_t)));
    ASSERT_STATUS_OK(io->BindOutput("final_state", fs_v));
    ASSERT_STATUS_OK(io->BindOutput("state_update", su_v));

    RunOptions run_options;
    const Status st = session.Run(run_options, *io);
    alloc->Free(backing);
    ASSERT_FALSE(st.IsOK()) << "Expected overlap error for use_cuda=" << use_cuda
                            << " overlap_final_state=" << overlap_final_state;
    EXPECT_NE(st.ErrorMessage().find(overlap_final_state
                                         ? "pending_state_update must not share memory with final_state"
                                         : "pending_state_update must not share memory with state_update"),
              std::string::npos)
        << st.ErrorMessage();
  };

  for (bool use_cuda : {false, true}) {
    for (bool overlap_final_state : {false, true}) {
      run_case(use_cuda, overlap_final_state);
    }
  }
}

TEST(ContribOpVarlenCausalConvWithStateTest, AliasedGeneralKernelTwoCallContinuation) {
  RunAliasedStateTwoCallContinuationIOBinding(
      3, 3, {6.0f, 6.0f, 6.0f}, {2.0f, 3.0f});
}

TEST(ContribOpVarlenCausalConvWithStateTest, AliasedPackedPrefillTwoCallContinuation) {
  for (int length : {20, 33, 65}) {
    std::vector<float> expected(static_cast<size_t>(length));
    expected[0] = static_cast<float>(3 * length - 2);
    expected[1] = static_cast<float>(2 * length + 2);
    expected[2] = static_cast<float>(length + 6);
    for (int t = 3; t < length; ++t) {
      expected[static_cast<size_t>(t)] = static_cast<float>(4 * t - 2);
    }
    RunAliasedStateTwoCallContinuationIOBinding(
        length, 4, expected,
        {static_cast<float>(length - 2), static_cast<float>(length - 1), static_cast<float>(length)});
  }
}

TEST(ContribOpVarlenCausalConvWithStateTest, AliasedDecodeKernelSize1TwoCallContinuation) {
  RunAliasedStateTwoCallContinuationIOBinding(1, 1, {1.0f}, {});
}

TEST(ContribOpVarlenCausalConvWithStateTest, AliasedDecodeKernelSize2TwoCallContinuation) {
  RunAliasedStateTwoCallContinuationIOBinding(1, 2, {2.0f}, {1.0f});
}

TEST(ContribOpVarlenCausalConvWithStateTest, AliasedDecodeKernelSize3TwoCallContinuation) {
  RunAliasedStateTwoCallContinuationIOBinding(1, 3, {2.0f}, {1.0f, 1.0f});
}

TEST(ContribOpVarlenCausalConvWithStateTest, WebGpuSegmentedBuffers) {
#if defined(USE_WEBGPU) && !defined(ORT_USE_EP_API_ADAPTERS)
  constexpr uint64_t limit = webgpu::WebGpuContext::kMinConfigurableStorageBufferBindingSize;

  VarlenCausalConvCase output_case;
  output_case.seq_lens = {1, 1};
  output_case.channels = 33;
  output_case.kernel_size = 1;
  output_case.with_bias = false;
  output_case.max_storage_buffer_binding_size = limit;
  RunVarlenCausalConvCase(output_case);

  VarlenCausalConvCase state_update_case;
  state_update_case.seq_lens = {1, 1};
  state_update_case.channels = 5;
  state_update_case.kernel_size = 1;
  state_update_case.with_bias = false;
  state_update_case.state_update_capacity = 8;
  state_update_case.capture_count = {1, 1};
  state_update_case.max_storage_buffer_binding_size = limit;
  RunVarlenCausalConvCase(state_update_case);

  std::vector<float> expected_aliased_state(65, 0.0f);
  expected_aliased_state[63] = 1.0f;
  expected_aliased_state[64] = 1.0f;
  RunAliasedStateTwoCallContinuationIOBinding(
      1, 66, {2.0f}, expected_aliased_state, limit);
#else
  GTEST_SKIP() << "Internal WebGPU test provider is not available";
#endif
}

static void RunMalformedCuSeqlens(const std::vector<int32_t>& cu_seqlens, int total_tokens,
                                  std::unique_ptr<IExecutionProvider> ep) {
  ASSERT_NE(ep, nullptr);
  const int batch_size = static_cast<int>(cu_seqlens.size()) - 1;
  OpTester tester("VarlenCausalConvWithState", 1, kMSDomain);
  tester.AddInput<float>("input", {total_tokens, 1}, std::vector<float>(total_tokens, 1.0f));
  tester.AddInput<float>("weight", {1, 1, 2}, {1.0f, 1.0f});
  tester.AddInput<int32_t>("cumulative_sequence_length", {batch_size + 1}, cu_seqlens);
  tester.AddOptionalInputEdge<float>();
  tester.AddInput<float>("initial_state", {batch_size, 1, 1},
                         std::vector<float>(batch_size, 7.0f));
  tester.AddOutput<float>("output", {total_tokens, 1}, std::vector<float>(total_tokens));
  tester.AddOutput<float>("final_state", {batch_size, 1, 1},
                          std::vector<float>(batch_size));
  tester.AddOptionalOutputEdge<float>();
  tester.SetCustomOutputVerifier([](const std::vector<OrtValue>&, const std::string&) {});
  std::vector<std::unique_ptr<IExecutionProvider>> execution_providers;
  execution_providers.push_back(std::move(ep));
  tester.Run(OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &execution_providers);
}

TEST(ContribOpVarlenCausalConvWithStateTest, MalformedOffsetsAreContained) {
  if (!DefaultCudaExecutionProvider()) {
    GTEST_SKIP() << "CUDA execution provider not available";
  }
  RunMalformedCuSeqlens({0, -1, 3}, 3, DefaultCudaExecutionProvider());
  RunMalformedCuSeqlens({0, 2, 1, 3}, 3, DefaultCudaExecutionProvider());
  RunMalformedCuSeqlens({0, 1, 4}, 3, DefaultCudaExecutionProvider());
  RunMalformedCuSeqlens({1, 2, 3}, 3, DefaultCudaExecutionProvider());
  RunMalformedCuSeqlens({0, 1, 2}, 3, DefaultCudaExecutionProvider());
  RunMalformedCuSeqlens({0, 2, 1, 4}, 4, DefaultCudaExecutionProvider());
}

#ifdef USE_WEBGPU
TEST(ContribOpVarlenCausalConvWithStateTest, MalformedOffsetsAreContainedWebGpu) {
  if (!DefaultWebGpuExecutionProvider()) {
    GTEST_SKIP() << "WebGPU execution provider not available";
  }
  RunMalformedCuSeqlens({0, -1, 3}, 3, DefaultWebGpuExecutionProvider());
  RunMalformedCuSeqlens({0, 2, 1, 3}, 3, DefaultWebGpuExecutionProvider());
  RunMalformedCuSeqlens({0, 1, 4}, 3, DefaultWebGpuExecutionProvider());
  RunMalformedCuSeqlens({1, 2, 3}, 3, DefaultWebGpuExecutionProvider());
  RunMalformedCuSeqlens({0, 1, 2}, 3, DefaultWebGpuExecutionProvider());
  RunMalformedCuSeqlens({0, 2, 1, 4}, 4, DefaultWebGpuExecutionProvider());
}
#endif

// Host-verifiable shape errors: these check rank/shape relationships computed purely from tensor
// shape metadata. Device offset contents (including the final cumulative_sequence_length entry)
// are never inspected on the host and so are not exercised here.
static void RunVarlenCausalConvShapeFailure(
    const std::vector<int64_t>& input_dims,
    const std::vector<int64_t>& weight_dims,
    const std::vector<int64_t>& cu_seqlens_dims,
    const std::vector<int32_t>& cu_seqlens_data,
    const std::vector<int64_t>& output_dims,
    const std::vector<int64_t>& state_dims,
    const std::string& expected_error,
    const std::vector<int64_t>& initial_state_dims = {}) {
  auto ep = DefaultCudaExecutionProvider();
  if (!ep) {
    GTEST_SKIP() << "CUDA execution provider not available";
    return;
  }

  auto element_count = [](const std::vector<int64_t>& dims) {
    size_t count = 1;
    for (int64_t dim : dims) count *= static_cast<size_t>(dim);
    return count;
  };

  OpTester tester("VarlenCausalConvWithState", 1, onnxruntime::kMSDomain);
  tester.AddAttribute<std::string>("activation", std::string("none"));
  tester.AddInput<float>("input", input_dims, std::vector<float>(element_count(input_dims), 0.1f));
  tester.AddInput<float>("weight", weight_dims, std::vector<float>(element_count(weight_dims), 0.1f));
  tester.AddInput<int32_t>("cumulative_sequence_length", cu_seqlens_dims, cu_seqlens_data);
  tester.AddOptionalInputEdge<float>();  // bias
  const auto& actual_state_dims = initial_state_dims.empty() ? state_dims : initial_state_dims;
  tester.AddInput<float>("initial_state", actual_state_dims,
                         std::vector<float>(element_count(actual_state_dims), 0.0f));
  tester.AddOutput<float>("output", output_dims, std::vector<float>(element_count(output_dims), 0.0f));
  tester.AddOutput<float>("final_state", state_dims, std::vector<float>(element_count(state_dims), 0.0f));
  tester.AddOptionalOutputEdge<float>();

  std::vector<std::unique_ptr<IExecutionProvider>> execution_providers;
  execution_providers.push_back(std::move(ep));
  tester.Run(OpTester::ExpectResult::kExpectFailure, expected_error, {}, nullptr, &execution_providers);
}

TEST(ContribOpVarlenCausalConvWithStateTest, CudaRejectsInputRank) {
  RunVarlenCausalConvShapeFailure({1, 3, 4}, {4, 1, 2}, {2}, {0, 3}, {1, 3, 4}, {1, 4, 1},
                                  "input must have rank 2");
}

TEST(ContribOpVarlenCausalConvWithStateTest, CudaRejectsWeightRank) {
  RunVarlenCausalConvShapeFailure({3, 4}, {4, 2}, {2}, {0, 3}, {3, 4}, {1, 4, 1},
                                  "weight must have rank 3");
}

TEST(ContribOpVarlenCausalConvWithStateTest, CudaRejectsCuSeqlensRank2) {
  RunVarlenCausalConvShapeFailure({3, 4}, {4, 1, 2}, {1, 2}, {0, 3}, {3, 4}, {1, 4, 1},
                                  "cumulative_sequence_length must have rank 1");
}

TEST(ContribOpVarlenCausalConvWithStateTest, CudaRejectsCuSeqlensWithoutElements) {
  RunVarlenCausalConvShapeFailure({3, 4}, {4, 1, 2}, {0}, {}, {3, 4}, {1, 4, 1},
                                  "at least 1 element");
}

TEST(ContribOpVarlenCausalConvWithStateTest, CudaRejectsTokensWithoutSequences) {
  RunVarlenCausalConvShapeFailure({3, 4}, {4, 1, 2}, {1}, {0}, {3, 4}, {1, 4, 1},
                                  "an empty batch must have no tokens");
}

// A speculative drafter step without query blocks runs its convolutions on an empty batch: no sequences and no tokens
// give empty outputs.
TEST(ContribOpVarlenCausalConvWithStateTest, CudaEmptyBatchHasEmptyOutputs) {
  auto ep = DefaultCudaExecutionProvider();
  if (!ep) {
    GTEST_SKIP() << "CUDA execution provider not available";
  }
  OpTester tester("VarlenCausalConvWithState", 1, onnxruntime::kMSDomain);
  tester.AddAttribute<std::string>("activation", std::string("none"));
  tester.AddInput<float>("input", {0, 4}, {});
  tester.AddInput<float>("weight", {4, 1, 2}, std::vector<float>(8, 0.1f));
  tester.AddInput<int32_t>("cumulative_sequence_length", {1}, {0});
  tester.AddOptionalInputEdge<float>();  // bias
  tester.AddInput<float>("initial_state", {0, 4, 1}, {});
  tester.AddOutput<float>("output", {0, 4}, {});
  tester.AddOutput<float>("final_state", {0, 4, 1}, {});
  tester.AddOptionalOutputEdge<float>();
  std::vector<std::unique_ptr<IExecutionProvider>> execution_providers;
  execution_providers.push_back(std::move(ep));
  tester.Run(OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &execution_providers);
}

TEST(ContribOpVarlenCausalConvWithStateTest, CudaRejectsWeightChannelMismatch) {
  RunVarlenCausalConvShapeFailure({3, 4}, {5, 1, 2}, {2}, {0, 3}, {3, 4}, {1, 4, 1},
                                  "must match input channels");
}

TEST(ContribOpVarlenCausalConvWithStateTest, CudaRejectsWeightMidDimNotOne) {
  RunVarlenCausalConvShapeFailure({3, 4}, {4, 2, 2}, {2}, {0, 3}, {3, 4}, {1, 4, 1},
                                  "must be 1 for depthwise convolution");
}

TEST(ContribOpVarlenCausalConvWithStateTest, CudaRejectsInitialStateShape) {
  RunVarlenCausalConvShapeFailure({3, 4}, {4, 1, 2}, {2}, {0, 3}, {3, 4}, {1, 4, 1},
                                  "initial_state must have shape", {2, 4, 1});
}

TEST(ContribOpVarlenCausalConvWithStateTest, InitialStateIsRequired) {
  auto ep = DefaultCudaExecutionProvider();
  if (!ep) {
    GTEST_SKIP() << "CUDA execution provider not available";
  }
  OpTester tester("VarlenCausalConvWithState", 1, onnxruntime::kMSDomain);
  tester.AddInput<float>("input", {1, 1}, {1.0f});
  tester.AddInput<float>("weight", {1, 1, 2}, {1.0f, 1.0f});
  tester.AddInput<int32_t>("cumulative_sequence_length", {2}, {0, 1});
  tester.AddOptionalInputEdge<float>();
  tester.AddOutput<float>("output", {1, 1}, {1.0f});
  tester.AddOutput<float>("final_state", {1, 1, 1}, {1.0f});
  tester.AddOptionalOutputEdge<float>();
  std::vector<std::unique_ptr<IExecutionProvider>> execution_providers;
  execution_providers.push_back(std::move(ep));
  tester.Run(OpTester::ExpectResult::kExpectFailure, "", {}, nullptr, &execution_providers);
}

TEST(ContribOpVarlenCausalConvWithStateTest, RequiresCaptureCountExactlyWhenCapacityIsPositive) {
  auto run_case = [](int64_t capacity, bool add_capture_count) {
    auto ep = DefaultCudaExecutionProvider();
    if (!ep) {
      GTEST_SKIP() << "CUDA execution provider not available";
    }
    OpTester tester("VarlenCausalConvWithState", 1, onnxruntime::kMSDomain);
    tester.AddAttribute<int64_t>("state_update_capacity", capacity);
    tester.AddInput<float>("input", {3, 2}, std::vector<float>(6, 1.0f));
    tester.AddInput<float>("weight", {2, 1, 2}, std::vector<float>(4, 1.0f));
    tester.AddInput<int32_t>("cumulative_sequence_length", {3}, {0, 1, 3});
    tester.AddOptionalInputEdge<float>();
    tester.AddInput<float>("initial_state", {2, 2, 1}, std::vector<float>(4, 0.0f));
    if (add_capture_count) {
      tester.AddInput<int32_t>("capture_count", {2}, {1, 1});
    }
    tester.AddOutput<float>("output", {3, 2}, std::vector<float>(6, 0.0f));
    tester.AddOutput<float>("final_state", {2, 2, 1}, std::vector<float>(4, 0.0f));
    tester.AddOptionalOutputEdge<float>();
    std::vector<std::unique_ptr<IExecutionProvider>> execution_providers;
    execution_providers.push_back(std::move(ep));
    tester.Run(OpTester::ExpectResult::kExpectFailure,
               "capture_count must be present exactly when state_update_capacity is positive",
               {}, nullptr, &execution_providers);
  };

  run_case(/*capacity=*/2, /*add_capture_count=*/false);
  run_case(/*capacity=*/0, /*add_capture_count=*/true);
}

TEST(ContribOpVarlenCausalConvWithStateTest, RejectsMalformedCaptureCountShape) {
  auto ep = DefaultCudaExecutionProvider();
  if (!ep) {
    GTEST_SKIP() << "CUDA execution provider not available";
  }
  OpTester tester("VarlenCausalConvWithState", 1, onnxruntime::kMSDomain);
  tester.AddAttribute<int64_t>("state_update_capacity", 2);
  tester.AddInput<float>("input", {3, 2}, std::vector<float>(6, 1.0f));
  tester.AddInput<float>("weight", {2, 1, 2}, std::vector<float>(4, 1.0f));
  tester.AddInput<int32_t>("cumulative_sequence_length", {3}, {0, 1, 3});
  tester.AddOptionalInputEdge<float>();
  tester.AddInput<float>("initial_state", {2, 2, 1}, std::vector<float>(4, 0.0f));
  tester.AddInput<int32_t>("capture_count", {1}, {1});
  tester.AddOutput<float>("output", {3, 2}, std::vector<float>(6, 0.0f));
  tester.AddOutput<float>("final_state", {2, 2, 1}, std::vector<float>(4, 0.0f));
  tester.AddOutput<float>("state_update", {2, 2, 2}, std::vector<float>(8, 0.0f));
  std::vector<std::unique_ptr<IExecutionProvider>> execution_providers;
  execution_providers.push_back(std::move(ep));
  tester.Run(OpTester::ExpectResult::kExpectFailure, "capture_count must have shape",
             {}, nullptr, &execution_providers);
}

TEST(ContribOpVarlenCausalConvWithStateTest, StateUpdateCapacityIsBounded) {
  OpTester tester("VarlenCausalConvWithState", 1, onnxruntime::kMSDomain);
  tester.AddAttribute<int64_t>("state_update_capacity", 33);
  tester.AddInput<float>("input", {1, 1}, {1.0f});
  tester.AddInput<float>("weight", {1, 1, 2}, {1.0f, 1.0f});
  tester.AddInput<int32_t>("cumulative_sequence_length", {2}, {0, 1});
  tester.AddOptionalInputEdge<float>();
  tester.AddInput<float>("initial_state", {1, 1, 1}, {0.0f});
  tester.AddInput<int32_t>("capture_count", {1}, {1});
  tester.AddOutput<float>("output", {1, 1}, {1.0f});
  tester.AddOutput<float>("final_state", {1, 1, 1}, {1.0f});
  tester.AddOutput<float>("state_update", {1, 33, 1}, std::vector<float>(33, 0.0f));
  tester.Run(OpTester::ExpectResult::kExpectFailure, "state_update_capacity must be in [0, 32]");
}

TEST(ContribOpVarlenCausalConvWithStateTest, CpuFloatFp16Bf16RaggedDilationAndCompactCapture) {
  {
    VarlenCausalConvCase c;
    c.seq_lens = {5, 1, 0, 3};
    c.channels = 5;
    c.kernel_size = 3;
    c.dilation = 2;
    c.with_initial_state = true;
    c.state_update_capacity = 4;
    c.capture_count = {-1, 0, 3, 9};
    c.verify_compact_replay = true;
    c.force_cpu = true;
    RunVarlenCausalConvCase(c);
  }
  for (bool use_bf16 : {false, true}) {
    SCOPED_TRACE(use_bf16 ? "bf16" : "fp16");
    VarlenCausalConvCase c;
    c.seq_lens = {5, 1, 3};
    c.channels = 5;
    c.kernel_size = 3;
    c.dilation = 2;
    c.with_initial_state = true;
    c.state_update_capacity = 4;
    c.capture_count = {5, 0, 2};
    c.use_fp16 = !use_bf16;
    c.use_bf16 = use_bf16;
    c.force_cpu = true;
    RunVarlenCausalConvCase(c);
  }
}

TEST(ContribOpVarlenCausalConvWithStateTest, CpuAliasedStateTwoCallContinuation) {
  RunAliasedStateTwoCallContinuationIOBinding(
      3, 3, {6.0f, 6.0f, 6.0f}, {2.0f, 3.0f}, 0, /*force_cpu=*/true);
  RunAliasedStateTwoCallContinuationIOBinding(
      1, 3, {2.0f}, {1.0f, 1.0f}, 0, /*force_cpu=*/true);
  RunAliasedStateTwoCallContinuationIOBinding(
      1, 1, {1.0f}, {}, 0, /*force_cpu=*/true);
}

TEST(ContribOpVarlenCausalConvWithStateTest, CpuRejectsMalformedOffsets) {
  auto run_bad_offsets = [](const std::vector<int32_t>& cu_seqlens, int total_tokens) {
    const int batch_size = static_cast<int>(cu_seqlens.size()) - 1;
    OpTester tester("VarlenCausalConvWithState", 1, kMSDomain);
    tester.AddInput<float>("input", {total_tokens, 1}, std::vector<float>(total_tokens, 1.0f));
    tester.AddInput<float>("weight", {1, 1, 2}, {1.0f, 1.0f});
    tester.AddInput<int32_t>("cumulative_sequence_length", {batch_size + 1}, cu_seqlens);
    tester.AddOptionalInputEdge<float>();
    tester.AddInput<float>("initial_state", {batch_size, 1, 1},
                           std::vector<float>(batch_size, 7.0f));
    tester.AddOutput<float>("output", {total_tokens, 1}, std::vector<float>(total_tokens));
    tester.AddOutput<float>("final_state", {batch_size, 1, 1},
                            std::vector<float>(batch_size));
    tester.AddOptionalOutputEdge<float>();
    std::vector<std::unique_ptr<IExecutionProvider>> execution_providers;
    execution_providers.push_back(DefaultCpuExecutionProvider());
    tester.Run(OpTester::ExpectResult::kExpectFailure, "", {}, nullptr, &execution_providers);
  };
  run_bad_offsets({0, -1, 3}, 3);
  run_bad_offsets({0, 2, 1, 3}, 3);
  run_bad_offsets({0, 1, 4}, 3);
  run_bad_offsets({1, 2, 3}, 3);
  run_bad_offsets({0, 1, 2}, 3);
  run_bad_offsets({0, 2, 1, 4}, 4);
}

#ifdef USE_WEBGPU
TEST(ContribOpVarlenCausalConvWithStateTest, WebGpuRejectsPadAboveIntMax) {
  auto ep = DefaultWebGpuExecutionProvider();
  if (!ep) {
    GTEST_SKIP() << "WebGPU execution provider not available";
  }

  OpTester tester("VarlenCausalConvWithState", 1, onnxruntime::kMSDomain);
  tester.AddShapeToTensorData(false);
  tester.AddAttribute<int64_t>("dilation", std::numeric_limits<int>::max());
  tester.AddInput<float>("input", {1, 1}, {1.0f});
  tester.AddInput<float>("weight", {1, 1, 3}, {1.0f, 1.0f, 1.0f});
  tester.AddInput<int32_t>("cumulative_sequence_length", {2}, {0, 1});
  tester.AddOptionalInputEdge<float>();
  tester.AddInput<float>("initial_state", {1, 1, 1}, {0.0f});
  tester.AddOutput<float>("output", {1, 1}, {0.0f});
  tester.AddOutput<float>("final_state", {1, 1, 1}, {0.0f});
  tester.AddOptionalOutputEdge<float>();

  std::vector<std::unique_ptr<IExecutionProvider>> execution_providers;
  execution_providers.push_back(std::move(ep));
  tester.Run(OpTester::ExpectResult::kExpectFailure, "pad is too large for WebGPU",
             {}, nullptr, &execution_providers);
}
#endif

}  // namespace test
}  // namespace onnxruntime
