// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "gtest/gtest.h"
#include "core/providers/webgpu/tensor/resize_impl.h"
#include "core/session/onnxruntime_session_options_config_keys.h"
#include "test/providers/provider_test_utils.h"
#include "test/util/include/default_providers.h"

namespace onnxruntime {
namespace test {
namespace {

template <typename T>
std::vector<T> Convert(const std::vector<float>& values) {
  std::vector<T> result;
  result.reserve(values.size());
  for (float v : values) result.push_back(T(v));
  return result;
}

// WebNN conformance "resample2d(upsample) float32 4D tensor options.axes=[1, 2] options.mode='linear'":
// a channels-last [1, 2, 3, 1] input resized to [1, 4, 6, 1] (scales [1, 2, 2, 1]), half_pixel.
template <typename T>
void TestLinearResizeChannelsLast(float abs_error) {
  auto webgpu_ep = DefaultWebGpuExecutionProvider();
  if (!webgpu_ep) {
    GTEST_SKIP() << "WebGPU execution provider is not available.";
  }
  SessionOptions options;
  ASSERT_STATUS_OK(options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));

  const std::vector<float> input{59.92947006225586f, 41.98918914794922f, 66.39534759521484f,
                                 90.7006607055664f, 86.95105743408203f, 79.10005187988281f};
  const std::vector<float> expected{
      59.92947006225586f, 55.444400787353516f, 46.47425842285156f,
      48.090728759765625f, 60.29380798339844f, 66.39534759521484f,
      67.62226867675781f, 64.02411651611328f, 56.82780838012695f,
      57.31512451171875f, 65.48605346679688f, 69.57152557373047f,
      83.00786590576172f, 81.18354797363281f, 77.534912109375f,
      75.76390838623047f, 75.87055206298828f, 75.92387390136719f,
      90.7006607055664f, 89.76325988769531f, 87.88845825195312f,
      84.9883041381836f, 81.06280517578125f, 79.10005187988281f};

  OpTester test("Resize", 19);
  test.AddAttribute<std::string>("mode", "linear");
  test.AddInput<T>("X", {1, 2, 3, 1}, Convert<T>(input));
  test.AddInput<float>("roi", {0}, {});
  test.AddInput<float>("", {0}, {});  // omitted scales: the output size comes from sizes
  test.AddInput<int64_t>("sizes", {4}, {1, 4, 6, 1}, true);
  test.AddOutput<T>("Y", {1, 4, 6, 1}, Convert<T>(expected));
  test.SetOutputAbsErr("Y", abs_error);
  test.Config(options).ConfigEp(std::move(webgpu_ep)).RunWithConfig();
}

// Bilinear resize of a channels-last [n, h, w, c] tensor with half_pixel coordinates, in double precision.
std::vector<float> ReferenceLinearResizeChannelsLast(const std::vector<float>& x, const std::vector<int64_t>& x_dims,
                                                     const std::vector<int64_t>& y_dims) {
  const int64_t in_h = x_dims[1], in_w = x_dims[2], c = x_dims[3];
  const int64_t out_h = y_dims[1], out_w = y_dims[2];
  // Maps an output coordinate to its two source taps and the weight of the second tap.
  const auto taps = [](int64_t out, int64_t in_len, int64_t out_len) {
    const double scale = static_cast<double>(out_len) / static_cast<double>(in_len);
    const double coord =
        std::clamp((static_cast<double>(out) + 0.5) / scale - 0.5, 0.0, static_cast<double>(in_len - 1));
    const auto i0 = static_cast<int64_t>(coord);
    return std::make_tuple(i0, std::min(i0 + 1, in_len - 1), coord - static_cast<double>(i0));
  };

  std::vector<float> y;
  y.reserve(static_cast<size_t>(y_dims[0] * out_h * out_w * c));
  for (int64_t b = 0; b < y_dims[0]; ++b) {
    const auto at = [&](int64_t h, int64_t w, int64_t ch) {
      return static_cast<double>(x[static_cast<size_t>(((b * in_h + h) * in_w + w) * c + ch)]);
    };
    for (int64_t oh = 0; oh < out_h; ++oh) {
      const auto [h0, h1, wh] = taps(oh, in_h, out_h);
      for (int64_t ow = 0; ow < out_w; ++ow) {
        const auto [w0, w1, ww] = taps(ow, in_w, out_w);
        for (int64_t ch = 0; ch < c; ++ch) {
          const double top = (1.0 - ww) * at(h0, w0, ch) + ww * at(h0, w1, ch);
          const double bottom = (1.0 - ww) * at(h1, w0, ch) + ww * at(h1, w1, ch);
          y.push_back(static_cast<float>((1.0 - wh) * top + wh * bottom));
        }
      }
    }
  }
  return y;
}

// Resizes dims 1 and 2 of a channels-last input and checks it against the double-precision reference.
template <typename T>
void TestLinearResizeChannelsLastVsReference(const std::vector<int64_t>& x_dims, const std::vector<int64_t>& y_dims) {
  auto webgpu_ep = DefaultWebGpuExecutionProvider();
  if (!webgpu_ep) {
    GTEST_SKIP() << "WebGPU execution provider is not available.";
  }
  SessionOptions options;
  ASSERT_STATUS_OK(options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));

  std::vector<float> x(static_cast<size_t>(x_dims[0] * x_dims[1] * x_dims[2] * x_dims[3]));
  for (size_t i = 0; i < x.size(); ++i) {
    // Multiples of 0.25 in [-2.75, 2.75] are exact in float16, so both types share one reference.
    x[i] = static_cast<float>(static_cast<int64_t>((i * 7) % 23) - 11) * 0.25f;
  }
  const std::vector<float> y = ReferenceLinearResizeChannelsLast(x, x_dims, y_dims);

  OpTester test("Resize", 19);
  test.AddAttribute<std::string>("mode", "linear");
  test.AddInput<T>("X", x_dims, Convert<T>(x));
  test.AddInput<float>("roi", {0}, {});
  test.AddInput<float>("", {0}, {});  // omitted scales: the output size comes from sizes
  test.AddInput<int64_t>("sizes", {4}, y_dims, true);
  test.AddOutput<T>("Y", y_dims, Convert<T>(y));
  test.SetOutputAbsErr("Y", std::is_same_v<T, MLFloat16> ? 1e-2f : 1e-4f);
  test.Config(options).ConfigEp(std::move(webgpu_ep)).RunWithConfig();
}

template <typename T>
std::vector<T> ReferenceNearestResize(const std::vector<T>& x, const std::vector<int64_t>& x_dims,
                                      const std::vector<float>& scales, const std::string& coordinate_mode,
                                      const std::string& nearest_mode, std::vector<int64_t>& y_dims,
                                      const std::vector<float>& roi = {}, bool extrapolation_enabled = false,
                                      float extrapolation_value = 0.0f) {
  y_dims = {1, 1, 1, 1};
  for (size_t i = 0; i < 4; ++i) {
    y_dims[i] = static_cast<int64_t>(std::floor(static_cast<double>(x_dims[i]) * scales[i]));
  }
  const auto sample_axis = [&](int64_t out, int64_t in_len, int64_t out_len, float scale,
                               int axis, bool& extrapolated) {
    if (scale == 1.0f) {
      return std::clamp<int64_t>(out, 0, in_len - 1);
    }
    double coord = 0.0;
    if (coordinate_mode == "asymmetric") {
      coord = static_cast<double>(out) / scale;
    } else if (coordinate_mode == "half_pixel") {
      coord = (static_cast<double>(out) + 0.5) / scale - 0.5;
    } else if (coordinate_mode == "tf_crop_and_resize") {
      const double start = roi[static_cast<size_t>(axis)];
      const double end = roi[static_cast<size_t>(axis + 4)];
      coord = out_len > 1
                  ? start * static_cast<double>(in_len - 1) +
                        static_cast<double>(out) * (end - start) * static_cast<double>(in_len - 1) /
                            static_cast<double>(out_len - 1)
                  : 0.5 * (start + end) * static_cast<double>(in_len - 1);
      if (extrapolation_enabled && (coord < 0.0 || coord > static_cast<double>(in_len - 1))) {
        extrapolated = true;
        return int64_t{0};
      }
    } else {  // align_corners
      coord = out_len == 1 ? 0.0
                           : static_cast<double>(out) * static_cast<double>(in_len - 1) /
                                 static_cast<double>(out_len - 1);
    }
    const double floor_coord = std::floor(coord);
    int64_t result = 0;
    if (nearest_mode == "floor") {
      result = static_cast<int64_t>(floor_coord);
    } else if (nearest_mode == "ceil") {
      result = static_cast<int64_t>(std::ceil(coord));
    } else {
      const bool tie = std::abs((coord - floor_coord) - 0.5) <= 1e-6;
      if (tie) {
        result = static_cast<int64_t>(floor_coord) + (nearest_mode == "round_prefer_ceil" ? 1 : 0);
      } else {
        result = static_cast<int64_t>(std::llround(coord));
      }
    }
    return std::clamp<int64_t>(result, 0, in_len - 1);
  };

  std::vector<T> y(static_cast<size_t>(y_dims[0] * y_dims[1] * y_dims[2] * y_dims[3]));
  for (int64_t n = 0; n < y_dims[0]; ++n) {
    for (int64_t c = 0; c < y_dims[1]; ++c) {
      for (int64_t oh = 0; oh < y_dims[2]; ++oh) {
        for (int64_t ow = 0; ow < y_dims[3]; ++ow) {
          bool extrapolated = false;
          const int64_t in_n = sample_axis(n, x_dims[0], y_dims[0], scales[0], 0, extrapolated);
          const int64_t in_c = sample_axis(c, x_dims[1], y_dims[1], scales[1], 1, extrapolated);
          const int64_t ih = sample_axis(oh, x_dims[2], y_dims[2], scales[2], 2, extrapolated);
          const int64_t iw = sample_axis(ow, x_dims[3], y_dims[3], scales[3], 3, extrapolated);
          const size_t y_index = static_cast<size_t>(((n * y_dims[1] + c) * y_dims[2] + oh) * y_dims[3] + ow);
          if (extrapolated) {
            y[y_index] = static_cast<T>(extrapolation_value);
          } else {
            const size_t x_index = static_cast<size_t>(((in_n * x_dims[1] + in_c) * x_dims[2] + ih) * x_dims[3] + iw);
            y[y_index] = x[x_index];
          }
        }
      }
    }
  }
  return y;
}

template <typename T>
void TestNearestResizeVsReference(const std::vector<int64_t>& x_dims, const std::vector<float>& scales,
                                  const std::string& coordinate_mode, const std::string& nearest_mode,
                                  const std::vector<float>& roi = {},
                                  bool extrapolation_enabled = false, float extrapolation_value = 0.0f) {
  auto webgpu_ep = DefaultWebGpuExecutionProvider();
  if (!webgpu_ep) {
    GTEST_SKIP() << "WebGPU execution provider is not available.";
  }
  SessionOptions options;
  ASSERT_STATUS_OK(options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
  std::vector<T> x(static_cast<size_t>(x_dims[0] * x_dims[1] * x_dims[2] * x_dims[3]));
  for (size_t i = 0; i < x.size(); ++i) {
    x[i] = static_cast<T>(static_cast<float>(static_cast<int>(i % 23) - 11));
  }
  std::vector<int64_t> y_dims;
  const std::vector<T> y = ReferenceNearestResize<T>(x, x_dims, scales, coordinate_mode, nearest_mode, y_dims,
                                                     roi, extrapolation_enabled, extrapolation_value);
  OpTester test("Resize", 19);
  test.AddAttribute<std::string>("mode", "nearest");
  test.AddAttribute<std::string>("coordinate_transformation_mode", coordinate_mode);
  test.AddAttribute<std::string>("nearest_mode", nearest_mode);
  if (extrapolation_enabled) {
    test.AddAttribute("extrapolation_value", extrapolation_value);
  }
  test.AddInput<T>("X", x_dims, x);
  if (roi.empty()) {
    test.AddInput<float>("roi", {0}, {});
  } else {
    test.AddInput<float>("roi", {8}, roi, true);
  }
  test.AddInput<float>("scales", {4}, scales, true);
  test.AddOutput<T>("Y", y_dims, y);
  test.SetOutputAbsErr("Y", std::is_integral_v<T> ? 0.0f : 1e-4f);
  test.Config(options).ConfigEp(std::move(webgpu_ep)).RunWithConfig();
}

void TestNearestResizeFloat() {
  // NCHW scalar path (last axis width is resized).
  const std::vector<int64_t> nchw_dims{1, 2, 3, 4};
  const std::vector<float> nchw_scales{1.f, 1.f, 2.f, 2.f};
  for (const std::string mode : {"round_prefer_floor", "round_prefer_ceil", "floor", "ceil"}) {
    SCOPED_TRACE(mode);
    TestNearestResizeVsReference<float>(nchw_dims, nchw_scales, "asymmetric", mode);
  }
  for (const std::string mode : {"round_prefer_floor", "round_prefer_ceil"}) {
    SCOPED_TRACE(mode);
    TestNearestResizeVsReference<float>({1, 2, 4, 4}, {1.f, 1.f, 1.5f, 1.5f}, "half_pixel", mode);
  }
  TestNearestResizeVsReference<float>(nchw_dims, nchw_scales, "align_corners", "round_prefer_floor");

  // NHWC raw 4-D tensors: last axis is channels and stays unscaled, exercising vec2/vec4 packing.
  for (const int64_t channels : {int64_t{2}, int64_t{4}, int64_t{3}}) {
    SCOPED_TRACE(channels);
    for (const std::string mode : {"round_prefer_floor", "round_prefer_ceil", "floor", "ceil"}) {
      SCOPED_TRACE(mode);
      TestNearestResizeVsReference<float>({1, 4, 5, channels}, {1.f, 2.f, 3.f, 1.f}, "asymmetric", mode);
    }
  }
  TestNearestResizeVsReference<float>({1, 4, 5, 4}, {1.f, 2.f, 4.f, 1.f}, "asymmetric", "floor");
  TestNearestResizeVsReference<float>({1, 4, 5, 4}, {1.f, 1.5f, 2.f, 1.f}, "asymmetric", "floor");
  TestNearestResizeVsReference<float>({1, 4, 5, 4}, {1.f, 0.5f, 2.f, 1.f}, "asymmetric", "floor");
  TestNearestResizeVsReference<float>({1, 4, 5, 4}, {1.f, 1.5f, 1.5f, 1.f}, "half_pixel", "round_prefer_ceil");
  TestNearestResizeVsReference<float>({1, 4, 5, 2}, {1.f, 2.f, 2.f, 1.f}, "align_corners", "round_prefer_floor");

  // Channel dimension scaled on NCHW: the last (width) axis stays unscaled.
  TestNearestResizeVsReference<float>({1, 2, 3, 8}, {1.f, 2.f, 1.f, 1.f}, "asymmetric", "round_prefer_floor");
  // Packed last-axis vec4 with extrapolation in tf_crop_and_resize (NCHW and NHWC).
  TestNearestResizeVsReference<float>({1, 2, 3, 4}, {1.f, 1.f, 2.f, 1.f}, "tf_crop_and_resize", "floor",
                                      {0.f, 0.f, 0.f, 0.f, 1.f, 1.f, 2.f, 1.f}, true, 3.5f);
  TestNearestResizeVsReference<float>({1, 3, 4, 2}, {1.f, 2.f, 2.f, 1.f}, "tf_crop_and_resize", "floor",
                                      {0.f, 0.f, 0.f, 0.f, 1.f, 2.f, 2.f, 1.f}, true, 3.5f);
}

void TestNearestResizeFloat16() {
  // NCHW cases, including the channel dimension scaled with an unscaled last axis.
  TestNearestResizeVsReference<MLFloat16>({1, 2, 4, 4}, {1.f, 1.f, 1.5f, 1.5f}, "half_pixel",
                                          "round_prefer_ceil");
  TestNearestResizeVsReference<MLFloat16>({1, 2, 3, 8}, {1.f, 2.f, 1.f, 1.f}, "asymmetric",
                                          "round_prefer_ceil");

  // NHWC packed paths for vec2, vec4 and scalar (odd channel count).
  for (const int64_t channels : {int64_t{2}, int64_t{4}, int64_t{3}}) {
    SCOPED_TRACE(channels);
    TestNearestResizeVsReference<MLFloat16>({1, 4, 5, channels}, {1.f, 2.f, 3.f, 1.f}, "asymmetric",
                                            "round_prefer_floor");
  }
  TestNearestResizeVsReference<MLFloat16>({1, 4, 5, 4}, {1.f, 2.f, 4.f, 1.f}, "asymmetric", "floor");
  TestNearestResizeVsReference<MLFloat16>({1, 4, 4, 4}, {1.f, 1.5f, 1.5f, 1.f}, "half_pixel",
                                          "round_prefer_ceil");

  // FP16 vec2 tf_crop_and_resize with an out-of-range ROI on both spatial axes: sampled and extrapolated outputs.
  TestNearestResizeVsReference<MLFloat16>({1, 3, 4, 2}, {1.f, 2.f, 2.f, 1.f}, "tf_crop_and_resize", "floor",
                                          {0.f, 0.f, 0.f, 0.f, 1.f, 2.f, 2.f, 1.f}, true, 3.5f);
}

void TestNearestResizeInt32() {
  // Packed vec4, vec2 and scalar (odd channel count) NHWC inputs.
  TestNearestResizeVsReference<int32_t>({1, 4, 5, 4}, {1.f, 2.f, 3.f, 1.f}, "asymmetric", "round_prefer_floor");
  TestNearestResizeVsReference<int32_t>({1, 4, 5, 4}, {1.f, 2.f, 4.f, 1.f}, "asymmetric", "floor");
  TestNearestResizeVsReference<int32_t>({1, 4, 5, 2}, {1.f, 1.5f, 1.5f, 1.f}, "half_pixel", "round_prefer_ceil");
  TestNearestResizeVsReference<int32_t>({1, 4, 5, 3}, {1.f, 2.f, 3.f, 1.f}, "asymmetric", "ceil");
  // Packed vec2 tf_crop_and_resize with extrapolation.
  TestNearestResizeVsReference<int32_t>({1, 3, 4, 2}, {1.f, 2.f, 2.f, 1.f}, "tf_crop_and_resize", "floor",
                                        {0.f, 0.f, 0.f, 0.f, 1.f, 2.f, 2.f, 1.f}, true, 7.0f);
}

// Channel counts the kernel packs into vec4 (4, 8) and vec2 (2), and an odd count that stays scalar (3).
// Each runs an upsample with a batch of 2 and a downsample, both with non-integer scales.
template <typename T>
void TestLinearResizeChannelsLastPacking() {
  for (int64_t c : {4, 8, 2, 3}) {
    SCOPED_TRACE(c);
    TestLinearResizeChannelsLastVsReference<T>({2, 3, 5, c}, {2, 5, 8, c});
    TestLinearResizeChannelsLastVsReference<T>({1, 6, 7, c}, {1, 4, 3, c});
  }
}

}  // namespace

TEST(ResizeOpTest, WebGpu_LinearChannelsLast_Float) {
  TestLinearResizeChannelsLast<float>(1e-4f);
}

TEST(ResizeOpTest, WebGpu_LinearChannelsLast_Float16) {
  TestLinearResizeChannelsLast<MLFloat16>(0.1f);
}

TEST(ResizeOpTest, WebGpu_LinearChannelsLastMultiChannel_Float) {
  TestLinearResizeChannelsLastPacking<float>();
}

TEST(ResizeOpTest, WebGpu_LinearChannelsLastMultiChannel_Float16) {
  TestLinearResizeChannelsLastPacking<MLFloat16>();
}

TEST(ResizeOpTest, WebGpu_NearestModesAndLayouts_Float) {
  TestNearestResizeFloat();
}

TEST(ResizeOpTest, WebGpu_NearestModesAndLayouts_Float16) {
  TestNearestResizeFloat16();
}

TEST(ResizeOpTest, WebGpu_NearestModesAndLayouts_Int32) {
  TestNearestResizeInt32();
}

TEST(ResizeOpTest, WebGpu_Nearest5D_PowerOfTwoShift) {
  auto webgpu_ep = DefaultWebGpuExecutionProvider();
  if (!webgpu_ep) {
    GTEST_SKIP() << "WebGPU execution provider is not available.";
  }
  SessionOptions options;
  ASSERT_STATUS_OK(options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));

  const std::vector<int64_t> x_dims{1, 2, 3, 4, 4};
  const std::vector<int64_t> y_dims{1, 4, 3, 8, 16};
  const std::vector<int> shifts{0, 1, 0, 1, 2};
  const auto product = [](const std::vector<int64_t>& dims) {
    size_t size = 1;
    for (int64_t dim : dims) size *= static_cast<size_t>(dim);
    return size;
  };
  std::vector<float> x(product(x_dims));
  for (size_t i = 0; i < x.size(); ++i) {
    x[i] = static_cast<float>(static_cast<int>(i % 23) - 11);
  }
  std::vector<float> y(product(y_dims));
  for (size_t i = 0; i < y.size(); ++i) {
    int64_t rem = static_cast<int64_t>(i);
    int64_t in_coords[5];
    for (int axis = 4; axis >= 0; --axis) {
      in_coords[axis] = (rem % y_dims[axis]) >> shifts[axis];
      rem /= y_dims[axis];
    }
    int64_t in_index = 0;
    for (int axis = 0; axis < 5; ++axis) {
      in_index = in_index * x_dims[axis] + in_coords[axis];
    }
    y[i] = x[static_cast<size_t>(in_index)];
  }
  OpTester test("Resize", 19);
  test.AddAttribute<std::string>("mode", "nearest");
  test.AddAttribute<std::string>("coordinate_transformation_mode", "asymmetric");
  test.AddAttribute<std::string>("nearest_mode", "floor");
  test.AddInput<float>("X", x_dims, x);
  test.AddInput<float>("roi", {0}, {});
  test.AddInput<float>("scales", {5}, {1.f, 2.f, 1.f, 2.f, 4.f}, true);
  test.AddOutput<float>("Y", y_dims, y);
  test.SetOutputAbsErr("Y", 1e-4f);
  test.Config(options).ConfigEp(std::move(webgpu_ep)).RunWithConfig();
}

TEST(ResizeOpTest, WebGpu_NearestPowerOfTwoShiftRequiresMatchingDimensions) {
  uint32_t shift = 0;
  EXPECT_TRUE(webgpu::CalcPowerOfTwoShift(1.0f, 7, 7, shift));
  EXPECT_EQ(shift, 0u);
  EXPECT_TRUE(webgpu::CalcPowerOfTwoShift(2.0f, 8388610, 16777220, shift));
  EXPECT_EQ(shift, 1u);
  EXPECT_FALSE(webgpu::CalcPowerOfTwoShift(3.0f, 7, 21, shift));
  EXPECT_FALSE(webgpu::CalcPowerOfTwoShift(0.5f, 8, 4, shift));
  // sizes 16777221/8388610 round to float scale 2.0f even though the dimensions do not match.
  EXPECT_FALSE(webgpu::CalcPowerOfTwoShift(2.0f, 8388610, 16777221, shift));
}

}  // namespace test
}  // namespace onnxruntime
