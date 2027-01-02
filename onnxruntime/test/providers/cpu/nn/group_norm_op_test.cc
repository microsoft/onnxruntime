// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "gtest/gtest.h"
#include "core/session/onnxruntime_session_options_config_keys.h"
#include "test/providers/provider_test_utils.h"
#include "test/common/tensor_op_test_utils.h"
#include "test/util/include/default_providers.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <type_traits>
#include <vector>

namespace onnxruntime {
namespace test {

namespace {

template <typename T>
T GnFromDouble(double v) {
  if constexpr (std::is_same_v<T, MLFloat16> || std::is_same_v<T, BFloat16>) {
    return T(static_cast<float>(v));
  } else {
    return static_cast<T>(v);
  }
}

template <typename T>
double GnToDouble(const T& v) {
  if constexpr (std::is_same_v<T, MLFloat16> || std::is_same_v<T, BFloat16>) {
    return static_cast<double>(v.ToFloat());
  } else {
    return static_cast<double>(v);
  }
}

// Deterministic, roughly zero-mean values in [-1, 1) scaled by 'amplitude' and shifted by 'offset'.
std::vector<double> GnMakeValues(size_t count, double amplitude, double offset, uint32_t seed) {
  std::vector<double> values(count);
  uint32_t state = seed * 2654435761u + 12345u;
  for (size_t i = 0; i < count; ++i) {
    state = state * 1664525u + 1013904223u;
    values[i] = offset + amplitude * ((static_cast<double>(state >> 8) / 8388608.0) - 1.0);
  }
  return values;
}

// Reference computed in double from the (already rounded to T) inputs:
//   y = scale * (x - mean) / sqrt(var + epsilon) + bias, with mean/var over (C / num_groups) * D1 * ... per (n, group).
std::vector<double> ReferenceGroupNorm(const std::vector<double>& x, const std::vector<int64_t>& dims,
                                       const std::vector<double>& scale, const std::vector<double>& bias,
                                       int64_t num_groups, double epsilon) {
  const int64_t n = dims[0];
  const int64_t c = dims[1];
  int64_t spatial = 1;
  for (size_t i = 2; i < dims.size(); ++i) spatial *= dims[i];
  const int64_t cpg = c / num_groups;
  const int64_t group_size = cpg * spatial;

  std::vector<double> y(x.size());
  for (int64_t b = 0; b < n; ++b) {
    for (int64_t g = 0; g < num_groups; ++g) {
      const int64_t offset = (b * c + g * cpg) * spatial;
      double mean = 0.0;
      for (int64_t i = 0; i < group_size; ++i) mean += x[offset + i];
      mean /= static_cast<double>(group_size);
      double var = 0.0;
      for (int64_t i = 0; i < group_size; ++i) var += (x[offset + i] - mean) * (x[offset + i] - mean);
      var /= static_cast<double>(group_size);
      const double inv_std = 1.0 / std::sqrt(var + epsilon);
      for (int64_t i = 0; i < group_size; ++i) {
        const int64_t channel = g * cpg + i / spatial;
        y[offset + i] = scale[channel] * ((x[offset + i] - mean) * inv_std) + bias[channel];
      }
    }
  }
  return y;
}

// The native kernels are registered for the CPU and CUDA execution providers; run on those only so that the
// result does not depend on which other providers are built in.
void RunOnCpuAndCuda(OpTester& test, OpTester::ExpectResult expect_result = OpTester::ExpectResult::kExpectSuccess,
                     const std::string& expected_failure_string = "", bool allow_cpu_fallback = false) {
  test.Config(expect_result, expected_failure_string).ConfigEp(DefaultCpuExecutionProvider()).RunWithConfig();
  if (auto cuda_ep = DefaultCudaExecutionProvider()) {
    SessionOptions options;
    if (!allow_cpu_fallback) {
      ASSERT_STATUS_OK(options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
    }
    test.Config(options).ConfigEp(std::move(cuda_ep)).RunWithConfig();
  }
}

template <typename T>
struct GroupNormTolerance {
  static constexpr float value = 2e-5f;
};
template <>
struct GroupNormTolerance<MLFloat16> {
  static constexpr float value = 1e-2f;
};
template <>
struct GroupNormTolerance<BFloat16> {
  static constexpr float value = 1e-1f;
};

struct GroupNormCase {
  std::vector<int64_t> dims;
  int64_t num_groups;
  float epsilon = 1e-5f;
  double amplitude = 1.0;
  double offset = 0.0;
  int64_t stash_type = 1;   // 1, 10, 11 or 16; the default (1) is not written as an attribute
  float tolerance = -1.0f;  // < 0: use the default for T
  double ramp = 0.0;        // added linearly over X, so that the mean differs between parts of a group
};

template <typename T>
void RunGroupNormCase(const GroupNormCase& c) {
  SCOPED_TRACE(testing::Message() << "num_groups=" << c.num_groups << " epsilon=" << c.epsilon
                                  << " offset=" << c.offset << " stash_type=" << c.stash_type);
  const int64_t channels = c.dims[1];
  int64_t total = 1;
  for (auto d : c.dims) total *= d;

  // Round the inputs to T first so the reference sees exactly what the kernel sees.
  std::vector<T> x(static_cast<size_t>(total));
  std::vector<T> scale(static_cast<size_t>(channels));
  std::vector<T> bias(static_cast<size_t>(channels));
  std::vector<double> x_ref(x.size()), scale_ref(scale.size()), bias_ref(bias.size());
  auto x_values = GnMakeValues(x.size(), c.amplitude, c.offset, 1);
  for (size_t i = 0; i < x_values.size(); ++i) {
    x_values[i] += c.ramp * static_cast<double>(i) / static_cast<double>(x_values.size());
  }
  const auto scale_values = GnMakeValues(scale.size(), 0.75, 1.25, 2);
  const auto bias_values = GnMakeValues(bias.size(), 1.0, 0.0, 3);
  for (size_t i = 0; i < x.size(); ++i) {
    x[i] = GnFromDouble<T>(x_values[i]);
    x_ref[i] = GnToDouble(x[i]);
  }
  for (size_t i = 0; i < scale.size(); ++i) {
    scale[i] = GnFromDouble<T>(scale_values[i]);
    bias[i] = GnFromDouble<T>(bias_values[i]);
    scale_ref[i] = GnToDouble(scale[i]);
    bias_ref[i] = GnToDouble(bias[i]);
  }

  const auto y_ref = ReferenceGroupNorm(x_ref, c.dims, scale_ref, bias_ref, c.num_groups, static_cast<double>(c.epsilon));
  std::vector<T> y(y_ref.size());
  for (size_t i = 0; i < y.size(); ++i) y[i] = GnFromDouble<T>(y_ref[i]);

  OpTester test("GroupNormalization", 21);
  test.AddAttribute<float>("epsilon", c.epsilon);
  test.AddAttribute<int64_t>("num_groups", c.num_groups);
  if (c.stash_type != 1) {
    test.AddAttribute<int64_t>("stash_type", c.stash_type);
  }
  test.AddInput<T>("X", c.dims, x);
  test.AddInput<T>("scale", {channels}, scale);
  test.AddInput<T>("bias", {channels}, bias);
  test.AddOutput<T>("Y", c.dims, y);
  const float tolerance = c.tolerance >= 0.0f ? c.tolerance : GroupNormTolerance<T>::value;
  test.SetOutputAbsErr("Y", tolerance);
  test.SetOutputRelErr("Y", tolerance);
  RunOnCpuAndCuda(test);
}

}  // namespace

template <typename T>
class GroupNormalizationTypedOpTest : public ::testing::Test {};
using GroupNormalizationTypedOpTestTypes = ::testing::Types<float, double, MLFloat16, BFloat16>;
TYPED_TEST_SUITE(GroupNormalizationTypedOpTest, GroupNormalizationTypedOpTestTypes);

// Rank 2, 3, 4 and 5 inputs; one group (LayerNormalization-like), several groups and one channel per group
// (InstanceNormalization-like).
TYPED_TEST(GroupNormalizationTypedOpTest, Ranks_And_NumGroups) {
  RunGroupNormCase<TypeParam>({{2, 6}, 2});
  RunGroupNormCase<TypeParam>({{2, 6, 5}, 1});
  RunGroupNormCase<TypeParam>({{2, 6, 5}, 3});
  RunGroupNormCase<TypeParam>({{2, 6, 5}, 6});
  RunGroupNormCase<TypeParam>({{3, 8, 4, 5}, 1});
  RunGroupNormCase<TypeParam>({{3, 8, 4, 5}, 4});
  RunGroupNormCase<TypeParam>({{3, 8, 4, 5}, 8});
  RunGroupNormCase<TypeParam>({{2, 4, 3, 2, 5}, 2});
  RunGroupNormCase<TypeParam>({{1, 4, 1, 1}, 2});
  RunGroupNormCase<TypeParam>({{1, 1, 7}, 1});
}

// Negative values, a large common offset (the variance is tiny relative to the mean squared, which breaks
// E[x^2] - E[x]^2) and large magnitudes.
TYPED_TEST(GroupNormalizationTypedOpTest, NegativeAndLargeValues) {
  // The default stash_type=1 keeps the mean in float, so float and double inputs with a mean of +-1000 carry an
  // absolute error of about 1e-4 in the output; the 16-bit types use their usual tolerance.
  const float tolerance = std::is_floating_point_v<TypeParam> ? 1e-3f : -1.0f;
  RunGroupNormCase<TypeParam>({{2, 4, 6, 6}, 2, 1e-5f, 5.0, -3.0});
  RunGroupNormCase<TypeParam>({{2, 4, 6, 6}, 2, 1e-5f, 1.0, 1000.0, 1, tolerance});
  RunGroupNormCase<TypeParam>({{2, 4, 6, 6}, 2, 1e-5f, 1.0, -1000.0, 1, tolerance});
  RunGroupNormCase<TypeParam>({{2, 4, 6, 6}, 4, 1e-5f, 20000.0, 0.0, 1, tolerance});
}

TYPED_TEST(GroupNormalizationTypedOpTest, Epsilon) {
  RunGroupNormCase<TypeParam>({{2, 6, 4}, 3, 0.3f});
  RunGroupNormCase<TypeParam>({{2, 6, 4}, 3, 1e-2f, 0.01});
  RunGroupNormCase<TypeParam>({{2, 6, 4}, 3, 0.0f});
}

// A group that is larger than one thread block, and not a multiple of the block or vector size.
TYPED_TEST(GroupNormalizationTypedOpTest, LargeGroups) {
  RunGroupNormCase<TypeParam>({{1, 4, 70001}, 2});
  RunGroupNormCase<TypeParam>({{2, 2, 33, 129}, 1});
}

// All but the first shape are groups that the CUDA kernel splits across several thread blocks. The odd sizes give group
// starts that are not aligned for vector loads, partial last blocks, and channel boundaries inside a vector.
TYPED_TEST(GroupNormalizationTypedOpTest, GroupsSplitAcrossBlocks) {
  for (double ramp : {0.0, 20.0}) {
    SCOPED_TRACE(ramp);
    RunGroupNormCase<TypeParam>({{2, 3002, 3}, 2, 1e-5f, 1.0, 0.0, 1, -1.0f, ramp});
    RunGroupNormCase<TypeParam>({{1, 4, 128, 256}, 2, 1e-5f, 1.0, 0.0, 1, -1.0f, ramp});
    RunGroupNormCase<TypeParam>({{1, 3, 70001}, 3, 1e-5f, 1.0, 0.0, 1, -1.0f, ramp});
    RunGroupNormCase<TypeParam>({{2, 50002, 3}, 2, 1e-5f, 1.0, 0.0, 1, -1.0f, ramp});
  }
}

// With a constant input the variance is zero: the output is bias for every epsilon > 0.
TYPED_TEST(GroupNormalizationTypedOpTest, ConstantInput) {
  const std::vector<int64_t> dims{2, 4, 3};
  const std::vector<TypeParam> x(24, GnFromDouble<TypeParam>(2.0));
  OpTester test("GroupNormalization", 21);
  test.AddAttribute<float>("epsilon", 1e-5f);
  test.AddAttribute<int64_t>("num_groups", 2);
  test.AddInput<TypeParam>("X", dims, x);
  test.AddInput<TypeParam>("scale", {4}, {GnFromDouble<TypeParam>(1.0), GnFromDouble<TypeParam>(2.0), GnFromDouble<TypeParam>(3.0), GnFromDouble<TypeParam>(4.0)});
  test.AddInput<TypeParam>("bias", {4}, {GnFromDouble<TypeParam>(0.5), GnFromDouble<TypeParam>(-1.0), GnFromDouble<TypeParam>(0.0), GnFromDouble<TypeParam>(2.0)});
  std::vector<TypeParam> y;
  for (int b = 0; b < 2; ++b) {
    for (double bias : {0.5, -1.0, 0.0, 2.0}) {
      for (int i = 0; i < 3; ++i) y.push_back(GnFromDouble<TypeParam>(bias));
    }
  }
  test.AddOutput<TypeParam>("Y", dims, y);
  test.SetOutputAbsErr("Y", 0.0f);
  test.SetOutputRelErr("Y", 0.0f);
  RunOnCpuAndCuda(test);
}

// stash_type=11 (DOUBLE) computes in double: tight tolerance for double.
TEST(GroupNormalizationNativeOpTest, DoubleStash) {
  RunGroupNormCase<double>({{2, 6, 5, 3}, 3, 1e-5f, 1.0, 100.0, 11, 1e-10f});
  RunGroupNormCase<float>({{2, 6, 5, 3}, 3, 1e-5f, 1.0, 100.0, 11, 1e-4f});
  RunGroupNormCase<MLFloat16>({{2, 6, 5, 3}, 3, 1e-5f, 1.0, 10.0, 11});
}

// stash_type is a minimum precision: a double input is computed in double even with the default stash_type=1.
TEST(GroupNormalizationNativeOpTest, DoubleInputIsComputedInDouble) {
  RunGroupNormCase<double>({{2, 6, 5, 3}, 3, 1e-5f, 1.0, 100.0, 1, 1e-10f});
  RunGroupNormCase<double>({{2, 6, 5, 3}, 3, 1e-5f, 1.0, 1000.0, 10, 1e-10f});
}

TEST(GroupNormalizationNativeOpTest, EmptyBatch) {
  OpTester test("GroupNormalization", 21);
  test.AddAttribute<int64_t>("num_groups", 2);
  test.AddInput<float>("X", {0, 4, 3}, std::vector<float>());
  test.AddInput<float>("scale", {4}, {1.f, 1.f, 1.f, 1.f});
  test.AddInput<float>("bias", {4}, {0.f, 0.f, 0.f, 0.f});
  test.AddOutput<float>("Y", {0, 4, 3}, std::vector<float>());
  RunOnCpuAndCuda(test);
}

TEST(GroupNormalizationNativeOpTest, LargeConstantGroup) {
  const std::vector<int64_t> dims{1, 8, 256, 256};
  const size_t count = 8 * 256 * 256;
  OpTester test("GroupNormalization", 21);
  test.AddAttribute<float>("epsilon", 1e-5f);
  test.AddAttribute<int64_t>("num_groups", 1);
  test.AddInput<float>("X", dims, std::vector<float>(count, 1000.1f));
  test.AddInput<float>("scale", {8}, std::vector<float>(8, 1.f));
  test.AddInput<float>("bias", {8}, std::vector<float>(8, 0.f));
  test.AddOutput<float>("Y", dims, std::vector<float>(count, 0.f));
  test.SetOutputTolerance(1e-5f, 1e-5f);
  RunOnCpuAndCuda(test);
}

namespace {
template <typename T>
void RunLeadingOutlierGroup(float abs_error, float rel_error) {
  const std::vector<int64_t> dims{1, 8, 256, 256};
  const size_t count = 8 * 256 * 256;
  constexpr float epsilon = 1e-5f;
  std::vector<T> x(count, GnFromDouble<T>(1.0));
  x[0] = GnFromDouble<T>(65504.0);
  std::vector<double> x_ref(count);
  for (size_t i = 0; i < count; ++i) x_ref[i] = GnToDouble(x[i]);
  const auto y_ref = ReferenceGroupNorm(x_ref, dims, std::vector<double>(8, 1.0),
                                        std::vector<double>(8, 0.0), 1, static_cast<double>(epsilon));
  std::vector<T> y(count);
  for (size_t i = 0; i < count; ++i) y[i] = GnFromDouble<T>(y_ref[i]);

  OpTester test("GroupNormalization", 21);
  test.AddAttribute<float>("epsilon", epsilon);
  test.AddAttribute<int64_t>("num_groups", 1);
  test.AddInput<T>("X", dims, x);
  test.AddInput<T>("scale", {8}, std::vector<T>(8, GnFromDouble<T>(1.0)));
  test.AddInput<T>("bias", {8}, std::vector<T>(8, GnFromDouble<T>(0.0)));
  test.AddOutput<T>("Y", dims, y);
  test.SetOutputAbsErr("Y", abs_error);
  test.SetOutputRelErr("Y", rel_error);
  RunOnCpuAndCuda(test);
}
}  // namespace

TEST(GroupNormalizationNativeOpTest, LeadingOutlierGroup) {
  RunLeadingOutlierGroup<float>(1e-5f, 1e-4f);
  RunLeadingOutlierGroup<MLFloat16>(1e-3f, 1e-4f);
}

// The first values are far from the mean of the group. The CUDA kernel uses them as the first estimate of the mean.
TEST(GroupNormalizationNativeOpTest, LeadingValuesFarFromMean) {
  for (int64_t group_size : {600, 20000, 100003}) {
    for (double shift : {30.0, 3000.0}) {
      SCOPED_TRACE(testing::Message() << "group_size=" << group_size << " shift=" << shift);
      const std::vector<int64_t> dims{2, 1, group_size};
      const auto values = GnMakeValues(static_cast<size_t>(2 * group_size), 1.0, 0.0, 1);
      std::vector<float> x(values.size());
      for (size_t i = 0; i < x.size(); ++i) {
        x[i] = static_cast<float>(values[i] + (i % static_cast<size_t>(group_size) < 512 ? shift : 0.0));
      }
      const auto y_ref = ReferenceGroupNorm(std::vector<double>(x.begin(), x.end()), dims, {1.0}, {0.0}, 1, 1e-5);
      std::vector<float> y(y_ref.size());
      std::transform(y_ref.begin(), y_ref.end(), y.begin(), [](double v) { return static_cast<float>(v); });

      OpTester test("GroupNormalization", 21);
      test.AddAttribute<float>("epsilon", 1e-5f);
      test.AddAttribute<int64_t>("num_groups", 1);
      test.AddInput<float>("X", dims, x);
      test.AddInput<float>("scale", {1}, {1.f});
      test.AddInput<float>("bias", {1}, {0.f});
      test.AddOutput<float>("Y", dims, y);
      test.SetOutputTolerance(1e-5f, 1e-5f);
      RunOnCpuAndCuda(test);
    }
  }
}

// Small hand-checked example: X = [1, 2, 3, 4] in one group of two channels with two elements each.
// mean = 2.5, var = 1.25, (x - mean) / sqrt(var + 1e-5) = [-1.341635, -0.447212, 0.447212, 1.341635].
// scale = [2, 1] and bias = [0, 10] are applied per channel.
TEST(GroupNormalizationNativeOpTest, HandChecked) {
  OpTester test("GroupNormalization", 21);
  test.AddAttribute<int64_t>("num_groups", 1);
  test.AddInput<float>("X", {1, 2, 2}, {1.f, 2.f, 3.f, 4.f});
  test.AddInput<float>("scale", {2}, {2.f, 1.f});
  test.AddInput<float>("bias", {2}, {0.f, 10.f});
  test.AddOutput<float>("Y", {1, 2, 2}, {-2.683271f, -0.894424f, 10.447212f, 11.341635f});
  test.SetOutputTolerance(1e-4f);
  RunOnCpuAndCuda(test);
}

TEST(GroupNormalizationNativeOpTest, Opset18FunctionBody) {
  const std::vector<int64_t> dims{2, 4, 2, 3};
  constexpr int64_t num_groups = 2;
  constexpr float epsilon = 1e-4f;
  const std::vector<float> x{
      -3.f, 1.f, 0.f, 2.f, -1.f, 4.f, 3.f, -2.f, 5.f, 2.f, -4.f, 1.f,
      6.f, 2.f, 5.f, 9.f, 7.f, 3.f, 10.f, 4.f, 8.f, 5.f, 6.f, 7.f,
      1.f, 3.f, 2.f, 5.f, 0.f, 4.f, 2.f, 8.f, 6.f, 7.f, 3.f, 9.f,
      -5.f, -2.f, -7.f, -3.f, -6.f, -4.f, -1.f, -8.f, -4.f, -9.f, -5.f, -2.f};
  const std::vector<float> scale{1.5f, -0.75f};
  const std::vector<float> bias{-0.5f, 2.f};

  // Expand the per-group affine parameters for the per-channel reference.
  const auto y_ref = ReferenceGroupNorm(std::vector<double>(x.begin(), x.end()), dims,
                                        {scale[0], scale[0], scale[1], scale[1]},
                                        {bias[0], bias[0], bias[1], bias[1]}, num_groups, epsilon);
  std::vector<float> y(y_ref.size());
  for (size_t i = 0; i < y.size(); ++i) y[i] = GnFromDouble<float>(y_ref[i]);

  OpTester test("GroupNormalization", 18);
  test.AddAttribute<int64_t>("num_groups", num_groups);
  test.AddAttribute<float>("epsilon", epsilon);
  test.AddInput<float>("X", dims, x);
  test.AddInput<float>("scale", {num_groups}, scale);
  test.AddInput<float>("bias", {num_groups}, bias);
  test.AddOutput<float>("Y", dims, y);
  // The expanded function may place shape-related nodes on CPU in the CUDA session.
  RunOnCpuAndCuda(test, OpTester::ExpectResult::kExpectSuccess, "", /*allow_cpu_fallback=*/true);
}

TEST(GroupNormalizationNativeOpTest, NaNAndInfPropagateWithinGroup) {
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float inf = std::numeric_limits<float>::infinity();
  const std::vector<int64_t> dims{1, 4, 3};
  for (int bad_group = 0; bad_group < 2; ++bad_group) {
    SCOPED_TRACE(bad_group);
    std::vector<float> x{1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 1.f, 2.f, 3.f, 4.f, 5.f, 6.f};
    x[bad_group * 6 + 1] = bad_group == 0 ? nan : inf;
    std::vector<float> y(12, nan);
    // The finite group is [1, 2, 3, 4, 5, 6]: mean = 3.5, variance = 35/12.
    for (int i = 0; i < 6; ++i) {
      y[(1 - bad_group) * 6 + i] = static_cast<float>((i + 1.0 - 3.5) / std::sqrt(35.0 / 12.0 + 1.0));
    }

    OpTester test("GroupNormalization", 21);
    test.AddAttribute<float>("epsilon", 1.f);
    test.AddAttribute<int64_t>("num_groups", 2);
    test.AddInput<float>("X", dims, x);
    test.AddInput<float>("scale", {4}, {1.f, 1.f, 1.f, 1.f});
    test.AddInput<float>("bias", {4}, {0.f, 0.f, 0.f, 0.f});
    test.AddOutput<float>("Y", dims, y);
    test.SetOutputTolerance(1e-4f);
    RunOnCpuAndCuda(test);
  }
}

// Same as above for a group that the CUDA kernel splits across several thread blocks.
TEST(GroupNormalizationNativeOpTest, NaNPropagatesWithinLargeGroup) {
  constexpr size_t group_size = 100003;
  std::vector<float> x(2 * group_size, 3.f);
  x[2 * group_size - 1] = std::numeric_limits<float>::quiet_NaN();
  std::vector<float> y(2 * group_size, 0.f);
  std::fill(y.begin() + group_size, y.end(), std::numeric_limits<float>::quiet_NaN());

  OpTester test("GroupNormalization", 21);
  test.AddAttribute<int64_t>("num_groups", 2);
  test.AddInput<float>("X", {1, 2, static_cast<int64_t>(group_size)}, x);
  test.AddInput<float>("scale", {2}, {1.f, 1.f});
  test.AddInput<float>("bias", {2}, {0.f, 0.f});
  test.AddOutput<float>("Y", {1, 2, static_cast<int64_t>(group_size)}, y);
  RunOnCpuAndCuda(test);
}

TEST(GroupNormalizationNativeOpTest, ChannelsNotDivisibleByNumGroups) {
  OpTester test("GroupNormalization", 21);
  test.AddAttribute<int64_t>("num_groups", 4);
  test.AddInput<float>("X", {1, 6, 2}, std::vector<float>(12, 1.f));
  test.AddInput<float>("scale", {6}, std::vector<float>(6, 1.f));
  test.AddInput<float>("bias", {6}, std::vector<float>(6, 0.f));
  test.AddOutput<float>("Y", {1, 6, 2}, std::vector<float>(12, 0.f));
  RunOnCpuAndCuda(test, OpTester::ExpectResult::kExpectFailure, "divisible");
}

TEST(GroupNormalizationNativeOpTest, ScaleOrBiasWrongShape) {
  {
    OpTester test("GroupNormalization", 21);
    test.AddAttribute<int64_t>("num_groups", 2);
    test.AddInput<float>("X", {1, 4, 2}, std::vector<float>(8, 1.f));
    test.AddInput<float>("scale", {2}, std::vector<float>(2, 1.f));  // num_groups instead of C
    test.AddInput<float>("bias", {4}, std::vector<float>(4, 0.f));
    test.AddOutput<float>("Y", {1, 4, 2}, std::vector<float>(8, 0.f));
    RunOnCpuAndCuda(test, OpTester::ExpectResult::kExpectFailure);
  }
  {
    OpTester test("GroupNormalization", 21);
    test.AddAttribute<int64_t>("num_groups", 2);
    test.AddInput<float>("X", {1, 4, 2}, std::vector<float>(8, 1.f));
    test.AddInput<float>("scale", {4}, std::vector<float>(4, 1.f));
    test.AddInput<float>("bias", {2}, std::vector<float>(2, 0.f));
    test.AddOutput<float>("Y", {1, 4, 2}, std::vector<float>(8, 0.f));
    RunOnCpuAndCuda(test, OpTester::ExpectResult::kExpectFailure);
  }
}

// stash_type FLOAT16 (10) and BFLOAT16 (16) are accepted and computed in float.
TEST(GroupNormalizationNativeOpTest, StashTypeFloat16AndBFloat16) {
  for (int64_t stash_type : {10, 16}) {
    RunGroupNormCase<float>({{2, 6, 5}, 3, 1e-5f, 1.0, 0.0, stash_type});
    RunGroupNormCase<MLFloat16>({{2, 6, 5}, 3, 1e-5f, 1.0, 0.0, stash_type});
    RunGroupNormCase<BFloat16>({{2, 6, 5}, 3, 1e-5f, 1.0, 0.0, stash_type});
  }
}

// Values of stash_type that the ONNX function body does not support are rejected.
TEST(GroupNormalizationNativeOpTest, InvalidStashType) {
  OpTester test("GroupNormalization", 21);
  test.AddAttribute<int64_t>("num_groups", 1);
  test.AddAttribute<int64_t>("stash_type", 2);
  test.AddInput<float>("X", {1, 2, 2}, {1.f, 2.f, 3.f, 4.f});
  test.AddInput<float>("scale", {2}, {1.f, 1.f});
  test.AddInput<float>("bias", {2}, {0.f, 0.f});
  test.AddOutput<float>("Y", {1, 2, 2}, {0.f, 0.f, 0.f, 0.f});
  RunOnCpuAndCuda(test, OpTester::ExpectResult::kExpectFailure, "stash_type must be");
}

#ifdef USE_COREML
using namespace std;

template <typename T>
class GroupNormalizationOpTest : public ::testing::Test {
};
using GroupNormalizationOpTestTypes = ::testing::Types<float, MLFloat16>;
TYPED_TEST_SUITE(GroupNormalizationOpTest, GroupNormalizationOpTestTypes);

// GroupSize = channel_dims to simulate InstanceNorm
// Disable TensorRT on some of the tests because its parser doesn't support weight as input
TYPED_TEST(GroupNormalizationOpTest, Equivalent_InstanceNorm_G_C) {
  OpTester test("GroupNormalization", 18);
  test.AddAttribute("epsilon", 0.3F);
  test.AddAttribute("num_groups", int64_t(3));

  vector<float> input = {3.1513367F, 9.283596F, 1.4546119F, 5.4617004F,
                         8.519701F, 1.2382338F, 1.7930176F, 5.1099434F,
                         7.9195533F, 7.638727F, 8.065445F, 3.8082376F,

                         2.3667817F, 2.8248506F, 3.7754705F, 5.861325F,
                         5.058735F, 3.2787242F, 3.6843839F, 9.755121F,
                         2.7902672F, 7.3974323F, 8.283609F, 8.488337F};
  vector<int64_t> input_dims = {2, 3, 4};
  test.AddInput<TypeParam>("X", input_dims, GetTypedArray<TypeParam>(input));

  vector<float> scale = {1.F, 1.F, 1.F};
  vector<int64_t> scale_dims = {3};
  test.AddInput<TypeParam>("scale", scale_dims, GetTypedArray<TypeParam>(scale), true);

  vector<float> B = {0.F, 0.F, 0.F};
  vector<int64_t> B_dims = {3};
  test.AddInput<TypeParam>("bias", B_dims, GetTypedArray<TypeParam>(B), true);

  // expected output is calculated using torch.nn.GroupNorm(3, 3, eps=0.3)
  vector<float> expected_output = {-0.56495477f, 1.48930046f, -1.13334329f, 0.20899761f,
                                   1.46688162f, -0.98600774f, -0.79911913f, 0.31824524f,
                                   0.57370438f, 0.42193634f, 0.6525492f, -1.64818992f,

                                   -0.92380346f, -0.60808484f, 0.04711878f, 1.48476953f,
                                   -0.14644464f, -0.82262872f, -0.66852817f, 1.63760153f,
                                   -1.65898662f, 0.27618144f, 0.64840618f, 0.734399f};

  test.AddOutput<TypeParam>("Y", input_dims, GetTypedArray<TypeParam>(expected_output));

  std::vector<std::unique_ptr<IExecutionProvider>> execution_providers;
  execution_providers.push_back(DefaultCoreMLExecutionProvider(true));
  // coreml EP requires weight and bias to be initializers
  test.Run(OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &execution_providers);
}

// GroupSize = 1 to simulate LayerNorm, (LayerNorm)
// expected output is calculated using torch.nn.GroupNorm(1, 3, eps=1e-5f)
TYPED_TEST(GroupNormalizationOpTest, Equivalent_LayerNorm_G_1) {
  auto run_test = [](bool is_initializer) {
    OpTester test("GroupNormalization", 18);
    test.AddAttribute<float>("epsilon", 1e-5f);
    test.AddAttribute("num_groups", int64_t(1));

    std::vector<int64_t> dims{1, 2, 3};
    test.AddInput<TypeParam>("x", dims, GetTypedArray<TypeParam>({1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}));
    test.AddInput<TypeParam>("scale", {2}, GetTypedArray<TypeParam>({1.0f, 1.0f}), is_initializer);
    test.AddInput<TypeParam>("bias", {2}, GetTypedArray<TypeParam>({2.0f, 1.0f}), is_initializer);
    test.AddOutput<TypeParam>("output", dims, GetTypedArray<TypeParam>({0.5361f, 1.1216f, 1.7072f, 1.2928f, 1.8783f, 2.4638f}));

    std::vector<std::unique_ptr<IExecutionProvider>> execution_providers;
    execution_providers.push_back(DefaultCoreMLExecutionProvider(true));
    // coreml EP requires weight and bias to be initializers
    test.Run(OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &execution_providers);
  };

  run_test(true);
}

// expected output is calculated using torch.nn.GroupNorm(2, 6, eps=0.3)
TYPED_TEST(GroupNormalizationOpTest, GroupSize_N) {
  OpTester test("GroupNormalization", 18);
  test.AddAttribute("epsilon", 0.3F);
  test.AddAttribute("num_groups", int64_t(2));

  vector<float> input = {-1.1258f, -1.1524f, -0.2506f, -0.4339f,
                         0.8487f, 0.6920f, -0.3160f, -2.1152f,
                         0.3223f, -1.2633f, 0.3500f, 0.3081f,
                         0.1198f, 1.2377f, 1.1168f, -0.2473f,
                         -1.3527f, -1.6959f, 0.5667f, 0.7935f,
                         0.5988f, -1.5551f, -0.3414f, 1.8530f,

                         0.7502f, -0.5855f, -0.1734f, 0.1835f,
                         1.3894f, 1.5863f, 0.9463f, -0.8437f,
                         -0.6136f, 0.0316f, -0.4927f, 0.2484f,
                         0.4397f, 0.1124f, 0.6408f, 0.4412f,
                         -0.1023f, 0.7924f, -0.2897f, 0.0525f,
                         0.5229f, 2.3022f, -1.4689f, -1.5867f};
  vector<int64_t> input_dims = {2, 6, 4};
  test.AddInput<TypeParam>("X", input_dims, GetTypedArray<TypeParam>(input));

  vector<float> scale = {1.F, 1.F, 1.F, 1.F, 1.F, 1.F};
  vector<int64_t> scale_dims = {6};
  test.AddInput<TypeParam>("scale", scale_dims, GetTypedArray<TypeParam>(scale), true);

  vector<float> B = {.0F, .0F, .0F, .0F, .0F, .0F};
  vector<int64_t> B_dims = {6};
  test.AddInput<TypeParam>("bias", B_dims, GetTypedArray<TypeParam>(B), true);

  vector<float> expected_output = {
      -0.7590f, -0.7848f, 0.0914f, -0.0867f,
      1.1595f, 1.0073f, 0.0278f, -1.7203f,
      0.6480f, -0.8926f, 0.6749f, 0.6343f,
      0.0232f, 0.9274f, 0.8296f, -0.2738f,
      -1.1679f, -1.4456f, 0.3846f, 0.5681f,
      0.4107f, -1.3317f, -0.3499f, 1.4252f,

      0.5772f, -0.8298f, -0.3957f, -0.0198f,
      1.2505f, 1.4580f, 0.7838f, -1.1017f,
      -0.8594f, -0.1798f, -0.7320f, 0.0486f,
      0.2541f, -0.0377f, 0.4334f, 0.2554f,
      -0.2291f, 0.5686f, -0.3962f, -0.0911f,
      0.3282f, 1.9145f, -1.4475f, -1.5525f};
  test.AddOutput<TypeParam>("Y", input_dims, GetTypedArray<TypeParam>(expected_output));

  std::vector<std::unique_ptr<IExecutionProvider>> execution_providers;
  execution_providers.push_back(DefaultCoreMLExecutionProvider(true));
  // coreml EP requires weight and bias to be initializers
  if constexpr (std::is_same<TypeParam, float>::value) {
    test.SetOutputTolerance(1e-4f);
  } else {
    test.SetOutputTolerance(0.005f);
  }
  test.Run(OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &execution_providers);
}

#endif  // USE_COREML

}  // namespace test
}  // namespace onnxruntime
