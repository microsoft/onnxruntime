//
// SPDX-FileCopyrightText: Copyright 2025-2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
//
// SPDX-License-Identifier: MIT
//

#if defined(USE_KLEIDIAI) && !defined(_MSC_VER)

#include "test_util.h"
#include "core/mlas/lib/kleidiai/mlasi_kleidiai.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <vector>

namespace {

void ConvertNchwToNhwc(const float* src,
                       float* dst,
                       size_t batches,
                       size_t channels,
                       size_t height,
                       size_t width) {
  const size_t src_stride_n = channels * height * width;
  const size_t src_stride_c = height * width;
  const size_t src_stride_h = width;
  const size_t dst_stride_n = height * width * channels;
  const size_t dst_stride_h = width * channels;
  const size_t dst_stride_w = channels;

  for (size_t n = 0; n < batches; ++n) {
    for (size_t h = 0; h < height; ++h) {
      for (size_t w = 0; w < width; ++w) {
        for (size_t c = 0; c < channels; ++c) {
          const size_t src_index = n * src_stride_n + c * src_stride_c + h * src_stride_h + w;
          const size_t dst_index = n * dst_stride_n + h * dst_stride_h + w * dst_stride_w + c;
          dst[dst_index] = src[src_index];
        }
      }
    }
  }
}

void DepthwiseReferenceNchw(const float* input,
                            const float* weights,
                            const float* bias,
                            size_t batches,
                            size_t channels,
                            size_t in_height,
                            size_t in_width,
                            size_t filter_height,
                            size_t filter_width,
                            size_t pad_top,
                            size_t pad_left,
                            size_t pad_bottom,
                            size_t pad_right,
                            float clamp_min,
                            float clamp_max,
                            float* output) {
  const size_t out_height = in_height + pad_top + pad_bottom + 1 - filter_height;
  const size_t out_width = in_width + pad_left + pad_right + 1 - filter_width;

  for (size_t b = 0; b < batches; ++b) {
    for (size_t c = 0; c < channels; ++c) {
      for (size_t oh = 0; oh < out_height; ++oh) {
        for (size_t ow = 0; ow < out_width; ++ow) {
          float acc = bias != nullptr ? bias[c] : 0.0f;
          for (size_t kh = 0; kh < filter_height; ++kh) {
            const int in_y = static_cast<int>(oh) + static_cast<int>(kh) - static_cast<int>(pad_top);
            if (in_y < 0 || in_y >= static_cast<int>(in_height)) {
              continue;
            }
            for (size_t kw = 0; kw < filter_width; ++kw) {
              const int in_x = static_cast<int>(ow) + static_cast<int>(kw) - static_cast<int>(pad_left);
              if (in_x < 0 || in_x >= static_cast<int>(in_width)) {
                continue;
              }
              const size_t input_idx =
                  (((b * channels) + c) * in_height + static_cast<size_t>(in_y)) * in_width +
                  static_cast<size_t>(in_x);
              const size_t weight_idx = (c * filter_height + kh) * filter_width + kw;
              acc += input[input_idx] * weights[weight_idx];
            }
          }
          const size_t output_idx = (((b * channels) + c) * out_height + oh) * out_width + ow;
          output[output_idx] = std::clamp(acc, clamp_min, clamp_max);
        }
      }
    }
  }
}

void RunDepthwiseConvCase(size_t channels, size_t in_height, size_t in_width, size_t padding, bool channels_last) {
  if (!MLAS_CPUIDINFO::GetCPUIDInfo().HasArm_SME2()) {
    GTEST_SKIP() << "DepthwiseConvKleidiAI requires ARM64 SME2. Skipping test.";
  }

  constexpr size_t batches = 1;
  constexpr size_t filter_height = 3;
  constexpr size_t filter_width = 3;

  const size_t pad_top = padding;
  const size_t pad_left = padding;
  const size_t pad_bottom = padding;
  const size_t pad_right = padding;

  const size_t input_size = batches * channels * in_height * in_width;
  const size_t weights_size = channels * filter_height * filter_width;
  const size_t out_height = in_height + pad_top + pad_bottom + 1 - filter_height;
  const size_t out_width = in_width + pad_left + pad_right + 1 - filter_width;
  const size_t output_size = batches * channels * out_height * out_width;

  std::vector<float> input(input_size);
  std::vector<float> weights(weights_size);
  std::vector<float> bias(channels);
  std::vector<float> input_nhwc(input_size);
  std::vector<float> expected(output_size);
  std::vector<float> expected_nhwc(output_size);
  std::vector<float> output(output_size, std::numeric_limits<float>::quiet_NaN());

  std::mt19937 rng(static_cast<uint32_t>(channels * 131 + in_height * 17 + padding));
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

  auto fill_buffer = [&](std::vector<float>& buffer) {
    for (float& v : buffer) {
      v = dist(rng);
    }
  };

  fill_buffer(input);
  fill_buffer(weights);
  fill_buffer(bias);

  const float clamp_min = -std::numeric_limits<float>::max();
  const float clamp_max = std::numeric_limits<float>::max();

  DepthwiseReferenceNchw(input.data(),
                         weights.data(),
                         bias.data(),
                         batches,
                         channels,
                         in_height,
                         in_width,
                         filter_height,
                         filter_width,
                         pad_top,
                         pad_left,
                         pad_bottom,
                         pad_right,
                         clamp_min,
                         clamp_max,
                         expected.data());

  ConvertNchwToNhwc(input.data(), input_nhwc.data(), batches, channels, in_height, in_width);
  ConvertNchwToNhwc(expected.data(), expected_nhwc.data(), batches, channels, out_height, out_width);

  const float* input_data = channels_last ? input_nhwc.data() : input.data();
  const float* expected_data = channels_last ? expected_nhwc.data() : expected.data();

  const bool status = ArmKleidiAI::DepthwiseConvKleidiAI(batches,
                                                         in_height,
                                                         in_width,
                                                         channels,
                                                         filter_height,
                                                         filter_width,
                                                         pad_top,
                                                         pad_left,
                                                         pad_bottom,
                                                         pad_right,
                                                         channels_last,
                                                         input_data,
                                                         weights.data(),
                                                         bias.data(),
                                                         nullptr,
                                                         output.data(),
                                                         clamp_min,
                                                         clamp_max,
                                                         nullptr);
  ASSERT_TRUE(status);

  for (size_t i = 0; i < output_size; ++i) {
    EXPECT_NEAR(expected_data[i], output[i], 1e-4f) << "Mismatch at element " << i;
  }
}

void RunMlasConvChannelsLastCase(size_t channels,
                                 size_t in_height,
                                 size_t in_width,
                                 size_t padding,
                                 bool use_prepacked_weights = false,
                                 MLAS_THREADPOOL* thread_pool = nullptr) {
  if (!MLAS_CPUIDINFO::GetCPUIDInfo().HasArm_SME2()) {
    GTEST_SKIP() << "DepthwiseConvKleidiAI requires ARM64 SME2. Skipping test.";
  }

  constexpr size_t batches = 1;
  constexpr size_t filter_height = 3;
  constexpr size_t filter_width = 3;
  constexpr size_t filter_count = 1;

  const size_t out_height = in_height + padding + padding + 1 - filter_height;
  const size_t out_width = in_width + padding + padding + 1 - filter_width;
  const size_t input_size = batches * channels * in_height * in_width;
  const size_t output_size = batches * channels * out_height * out_width;

  std::vector<float> input(input_size);
  std::vector<float> input_nhwc(input_size);
  std::vector<float> weights(channels * filter_height * filter_width);
  std::vector<float> bias(channels);
  std::vector<float> expected(output_size);
  std::vector<float> expected_nhwc(output_size);
  std::vector<float> output(output_size, std::numeric_limits<float>::quiet_NaN());

  std::mt19937 rng(static_cast<uint32_t>(channels * 197 + in_width * 23 + padding));
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  for (float& v : input) {
    v = dist(rng);
  }
  for (float& v : weights) {
    v = dist(rng);
  }
  for (float& v : bias) {
    v = dist(rng);
  }

  DepthwiseReferenceNchw(input.data(),
                         weights.data(),
                         bias.data(),
                         batches,
                         channels,
                         in_height,
                         in_width,
                         filter_height,
                         filter_width,
                         padding,
                         padding,
                         padding,
                         padding,
                         -std::numeric_limits<float>::max(),
                         std::numeric_limits<float>::max(),
                         expected.data());
  ConvertNchwToNhwc(input.data(), input_nhwc.data(), batches, channels, in_height, in_width);
  ConvertNchwToNhwc(expected.data(), expected_nhwc.data(), batches, channels, out_height, out_width);

  const int64_t input_shape[] = {static_cast<int64_t>(in_height), static_cast<int64_t>(in_width)};
  const int64_t kernel_shape[] = {static_cast<int64_t>(filter_height), static_cast<int64_t>(filter_width)};
  const int64_t dilation_shape[] = {1, 1};
  const int64_t pads[] = {static_cast<int64_t>(padding), static_cast<int64_t>(padding),
                          static_cast<int64_t>(padding), static_cast<int64_t>(padding)};
  const int64_t strides[] = {1, 1};
  const int64_t output_shape[] = {static_cast<int64_t>(out_height), static_cast<int64_t>(out_width)};
  MLAS_ACTIVATION activation;
  activation.ActivationKind = MlasIdentityActivation;

  MLAS_CONV_PARAMETERS parameters{};
  size_t working_buffer_size = 0;
  MlasConvPrepare(&parameters,
                  2,
                  batches,
                  channels,
                  1,
                  input_shape,
                  kernel_shape,
                  dilation_shape,
                  pads,
                  strides,
                  output_shape,
                  filter_count,
                  &activation,
                  &working_buffer_size,
                  true,
                  0.0f,
                  thread_pool);
  std::vector<float> working_buffer(working_buffer_size);
  std::vector<std::byte> packed_weights;
  if (use_prepacked_weights) {
    const size_t packed_size =
        ArmKleidiAI::MlasDepthwiseConvPackWeightsAndBiasSize(channels, filter_height, filter_width);
    ASSERT_NE(packed_size, 0U);
    packed_weights.resize(packed_size);
    ArmKleidiAI::MlasDepthwiseConvPackWeightsAndBias(
        channels, filter_height, filter_width, weights.data(), bias.data(), packed_weights.data());
    parameters.FilterIsPacked = true;
    parameters.PackedFilter = packed_weights.data();

    std::fill(weights.begin(), weights.end(), std::numeric_limits<float>::quiet_NaN());
    std::fill(bias.begin(), bias.end(), std::numeric_limits<float>::quiet_NaN());
  }

  MlasConv(&parameters,
           input_nhwc.data(),
           weights.data(),
           bias.data(),
           working_buffer.data(),
           output.data(),
           thread_pool);

  for (size_t i = 0; i < output_size; ++i) {
    EXPECT_NEAR(expected_nhwc[i], output[i], 1e-4f) << "Mismatch at element " << i;
  }
}

enum class NonFiniteSource {
  InfiniteBias,
  Overflow,
  InputNaN,
  WeightNaN,
  InvalidArithmetic,
};

void RunMlasConvNonFiniteCase(NonFiniteSource source) {
  if (!MLAS_CPUIDINFO::GetCPUIDInfo().HasArm_SME2()) {
    GTEST_SKIP() << "DepthwiseConvKleidiAI requires ARM64 SME2. Skipping test.";
  }

  constexpr size_t batches = 1;
  constexpr size_t channels = 8;
  constexpr size_t in_height = 8;
  constexpr size_t in_width = 8;
  constexpr size_t filter_height = 3;
  constexpr size_t filter_width = 3;
  constexpr size_t padding = 1;
  constexpr size_t filter_count = 1;
  constexpr size_t out_height = in_height;
  constexpr size_t out_width = in_width;

  std::vector<float> input(batches * in_height * in_width * channels, 0.0f);
  std::vector<float> weights(channels * filter_height * filter_width, 0.0f);
  std::vector<float> bias(channels, 0.0f);
  std::vector<float> output(batches * out_height * out_width * channels, 0.0f);

  const float quiet_nan = std::numeric_limits<float>::quiet_NaN();
  if (source == NonFiniteSource::InputNaN) {
    std::fill(input.begin(), input.end(), quiet_nan);
  } else if (source == NonFiniteSource::WeightNaN) {
    std::fill(input.begin(), input.end(), 1.0f);
  } else if (source == NonFiniteSource::Overflow) {
    std::fill(input.begin(), input.end(), std::numeric_limits<float>::max());
  }

  for (size_t channel = 0; channel < channels; ++channel) {
    const size_t weights_offset = channel * filter_height * filter_width;
    const bool negative = channel % 2 != 0;
    if (source == NonFiniteSource::InfiniteBias) {
      bias[channel] = negative ? -std::numeric_limits<float>::infinity()
                               : std::numeric_limits<float>::infinity();
    } else if (source == NonFiniteSource::Overflow) {
      const float weight = negative ? -2.0f : 2.0f;
      std::fill_n(weights.data() + weights_offset,
                  filter_height * filter_width,
                  weight);
    } else if (source == NonFiniteSource::InputNaN) {
      weights[weights_offset + 4] = 1.0f;
    } else if (source == NonFiniteSource::WeightNaN) {
      weights[weights_offset + 4] = quiet_nan;
    } else if (source == NonFiniteSource::InvalidArithmetic) {
      weights[weights_offset + 4] = std::numeric_limits<float>::infinity();
    }
  }

  const int64_t input_shape[] = {static_cast<int64_t>(in_height), static_cast<int64_t>(in_width)};
  const int64_t kernel_shape[] = {static_cast<int64_t>(filter_height), static_cast<int64_t>(filter_width)};
  const int64_t dilation_shape[] = {1, 1};
  const int64_t pads[] = {padding, padding, padding, padding};
  const int64_t strides[] = {1, 1};
  const int64_t output_shape[] = {static_cast<int64_t>(out_height), static_cast<int64_t>(out_width)};
  MLAS_ACTIVATION activation{};
  activation.ActivationKind = MlasIdentityActivation;

  MLAS_CONV_PARAMETERS parameters{};
  size_t working_buffer_size = 0;
  MlasConvPrepare(&parameters,
                  2,
                  batches,
                  channels,
                  1,
                  input_shape,
                  kernel_shape,
                  dilation_shape,
                  pads,
                  strides,
                  output_shape,
                  filter_count,
                  &activation,
                  &working_buffer_size,
                  true,
                  0.0f,
                  nullptr);
  ASSERT_TRUE(ArmKleidiAI::DepthwiseConvKleidiAISupported(&parameters));

  std::vector<float> working_buffer(working_buffer_size);
  const float* bias_data = source == NonFiniteSource::InfiniteBias ? bias.data() : nullptr;
  ASSERT_TRUE(ArmKleidiAI::MlasConv(&parameters,
                                    input.data(),
                                    weights.data(),
                                    bias_data,
                                    working_buffer.data(),
                                    output.data(),
                                    nullptr));

  const bool expect_nan = source == NonFiniteSource::InputNaN ||
                          source == NonFiniteSource::WeightNaN ||
                          source == NonFiniteSource::InvalidArithmetic;
  for (size_t index = 0; index < output.size(); ++index) {
    if (expect_nan) {
      EXPECT_TRUE(std::isnan(output[index])) << "Expected NaN at element " << index;
      continue;
    }

    const size_t channel = index % channels;
    const bool expect_negative = channel % 2 != 0;
    EXPECT_TRUE(std::isinf(output[index])) << "Expected infinity at element " << index;
    EXPECT_EQ(std::signbit(output[index]), expect_negative) << "Wrong infinity sign at element " << index;
  }
}

}  // namespace

TEST(MlasKleidiDepthwiseTest, ZeroPaddingNchw) {
  RunDepthwiseConvCase(/*channels=*/32, /*in_height=*/8, /*in_width=*/8, /*padding=*/0, /*channels_last=*/false);
}

TEST(MlasKleidiDepthwiseTest, UnitPaddingNchw) {
  RunDepthwiseConvCase(/*channels=*/32, /*in_height=*/8, /*in_width=*/8, /*padding=*/1, /*channels_last=*/false);
}

TEST(MlasKleidiDepthwiseTest, ZeroPaddingNhwc) {
  RunDepthwiseConvCase(/*channels=*/32, /*in_height=*/8, /*in_width=*/8, /*padding=*/0, /*channels_last=*/true);
}

TEST(MlasKleidiDepthwiseTest, UnitPaddingNhwc) {
  RunDepthwiseConvCase(/*channels=*/32, /*in_height=*/8, /*in_width=*/8, /*padding=*/1, /*channels_last=*/true);
}

TEST(MlasKleidiDepthwiseTest, LargeChannelCountNhwc) {
  RunDepthwiseConvCase(/*channels=*/128, /*in_height=*/8, /*in_width=*/8, /*padding=*/1, /*channels_last=*/true);
}

TEST(MlasKleidiDepthwiseTest, ChannelTailNhwc) {
  RunDepthwiseConvCase(/*channels=*/129, /*in_height=*/8, /*in_width=*/8, /*padding=*/1, /*channels_last=*/true);
}

TEST(MlasKleidiDepthwiseTest, ThreadedRowTilesWithTailNhwc) {
  if (GetMlasThreadPool() == nullptr) {
    GTEST_SKIP() << "MLAS thread pool unavailable.";
  }
  RunMlasConvChannelsLastCase(/*channels=*/129, /*in_height=*/17, /*in_width=*/17, /*padding=*/1,
                              /*use_prepacked_weights=*/true, GetMlasThreadPool());
}

TEST(MlasKleidiDepthwiseTest, MlasConvChannelsLast) {
  RunMlasConvChannelsLastCase(/*channels=*/32, /*in_height=*/8, /*in_width=*/8, /*padding=*/1);
}

TEST(MlasKleidiDepthwiseTest, MlasConvChannelsLastPrepackedWeights) {
  RunMlasConvChannelsLastCase(
      /*channels=*/32, /*in_height=*/8, /*in_width=*/8, /*padding=*/1, /*use_prepacked_weights=*/true);
}

TEST(MlasKleidiDepthwiseTest, MlasConvReluNegativePreActivation) {
  if (!MLAS_CPUIDINFO::GetCPUIDInfo().HasArm_SME2()) {
    GTEST_SKIP() << "DepthwiseConvKleidiAI requires ARM64 SME2. Skipping test.";
  }

  constexpr size_t channels = 3;
  constexpr size_t height = 8;
  constexpr size_t width = 8;
  constexpr size_t spatial_size = height * width;
  std::vector<float> input(channels * spatial_size);
  std::vector<float> expected(input.size());
  std::vector<float> weights(channels * 3 * 3, 0.0f);
  const float bias[] = {-0.5f, 0.0f, 0.5f};
  for (size_t c = 0; c < channels; ++c) {
    weights[c * 9 + 4] = 1.0f;
    for (size_t i = 0; i < spatial_size; ++i) {
      const float value = static_cast<float>(i % 3) - 1.0f;
      input[c * spatial_size + i] = value;
      // Center-only filters give negative, zero, and positive pre-activations after bias.
      expected[c * spatial_size + i] = std::max(0.0f, value + bias[c]);
    }
  }

  const int64_t shape[] = {height, width};
  const int64_t kernel_shape[] = {3, 3};
  const int64_t unit_shape[] = {1, 1};
  const int64_t padding[] = {1, 1, 1, 1};
  MLAS_ACTIVATION activation{};
  activation.ActivationKind = MlasReluActivation;

  for (bool channels_last : {false, true}) {
    SCOPED_TRACE(channels_last ? "NHWC" : "NCHW");
    std::vector<float> layout_input = input;
    std::vector<float> layout_expected = expected;
    if (channels_last) {
      ConvertNchwToNhwc(input.data(), layout_input.data(), 1, channels, height, width);
      ConvertNchwToNhwc(expected.data(), layout_expected.data(), 1, channels, height, width);
    }

    for (bool use_prepacked_weights : {false, true}) {
      SCOPED_TRACE(use_prepacked_weights ? "prepacked weights" : "unpacked weights");
      MLAS_CONV_PARAMETERS parameters{};
      size_t working_buffer_size = 0;
      MlasConvPrepare(&parameters, 2, 1, channels, 1, shape, kernel_shape,
                      unit_shape, padding, unit_shape, shape, 1, &activation,
                      &working_buffer_size, channels_last, 0.0f, nullptr);
      ASSERT_EQ(ArmKleidiAI::SelectConvRoute(&parameters).route, ArmKleidiAI::ConvRoute::Depthwise);

      std::vector<std::byte> packed_weights;
      if (use_prepacked_weights) {
        const size_t packed_size = ArmKleidiAI::MlasDepthwiseConvPackWeightsAndBiasSize(channels, 3, 3);
        ASSERT_NE(packed_size, 0U);
        packed_weights.resize(packed_size);
        ArmKleidiAI::MlasDepthwiseConvPackWeightsAndBias(
            channels, 3, 3, weights.data(), bias, packed_weights.data());
        parameters.FilterIsPacked = true;
        parameters.PackedFilter = packed_weights.data();
      }

      std::vector<float> working_buffer(working_buffer_size);
      std::vector<float> output(input.size(), std::numeric_limits<float>::quiet_NaN());
      // Calling the backend directly prevents a generic fallback from hiding missing activation.
      ASSERT_TRUE(ArmKleidiAI::MlasConv(&parameters, layout_input.data(), weights.data(), bias,
                                        working_buffer.data(), output.data(), nullptr));
      for (size_t i = 0; i < output.size(); ++i) {
        EXPECT_FLOAT_EQ(layout_expected[i], output[i]) << "Mismatch at element " << i;
      }
    }
  }
}

TEST(MlasKleidiDepthwiseTest, MlasConvPreservesInfiniteBias) {
  RunMlasConvNonFiniteCase(NonFiniteSource::InfiniteBias);
}

TEST(MlasKleidiDepthwiseTest, MlasConvPreservesOverflowInfinity) {
  RunMlasConvNonFiniteCase(NonFiniteSource::Overflow);
}

TEST(MlasKleidiDepthwiseTest, MlasConvPreservesBiaslessQuietNaNInput) {
  RunMlasConvNonFiniteCase(NonFiniteSource::InputNaN);
}

TEST(MlasKleidiDepthwiseTest, MlasConvPreservesBiaslessQuietNaNWeight) {
  RunMlasConvNonFiniteCase(NonFiniteSource::WeightNaN);
}

TEST(MlasKleidiDepthwiseTest, MlasConvPreservesBiaslessInvalidArithmeticNaN) {
  RunMlasConvNonFiniteCase(NonFiniteSource::InvalidArithmetic);
}

TEST(MlasKleidiDepthwiseTest, RejectsOutputSmallerThanKernelTile) {
  if (!MLAS_CPUIDINFO::GetCPUIDInfo().HasArm_SME2()) {
    GTEST_SKIP() << "DepthwiseConvKleidiAI requires ARM64 SME2. Skipping test.";
  }

  MLAS_CONV_PARAMETERS parameters{};
  parameters.Dimensions = 2;
  parameters.BatchCount = 1;
  parameters.GroupCount = 32;
  parameters.InputChannels = 1;
  parameters.FilterCount = 1;
  parameters.InputShape[0] = 5;
  parameters.InputShape[1] = 5;
  parameters.KernelShape[0] = 3;
  parameters.KernelShape[1] = 3;
  parameters.DilationShape[0] = 1;
  parameters.DilationShape[1] = 1;
  parameters.StrideShape[0] = 1;
  parameters.StrideShape[1] = 1;

  EXPECT_FALSE(ArmKleidiAI::DepthwiseConvKleidiAISupported(&parameters));
}

TEST(MlasKleidiDepthwiseTest, BatchCountTwoFallsBackToGenericMlas) {
  if (!MLAS_CPUIDINFO::GetCPUIDInfo().HasArm_SME2()) {
    GTEST_SKIP() << "DepthwiseConvKleidiAI requires ARM64 SME2. Skipping test.";
  }

  constexpr size_t batches = 2;
  constexpr size_t channels = 8;
  constexpr size_t in_height = 8;
  constexpr size_t in_width = 8;
  constexpr size_t filter_height = 3;
  constexpr size_t filter_width = 3;
  constexpr size_t padding = 1;
  constexpr size_t out_height = in_height;
  constexpr size_t out_width = in_width;

  std::vector<float> input(batches * channels * in_height * in_width);
  std::vector<float> weights(channels * filter_height * filter_width);
  std::vector<float> bias(channels);
  std::vector<float> expected(batches * channels * out_height * out_width);
  std::vector<float> output(expected.size(), std::numeric_limits<float>::quiet_NaN());
  std::mt19937 rng(42);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  std::generate(input.begin(), input.end(), [&] { return dist(rng); });
  std::generate(weights.begin(), weights.end(), [&] { return dist(rng); });
  std::generate(bias.begin(), bias.end(), [&] { return dist(rng); });

  DepthwiseReferenceNchw(input.data(), weights.data(), bias.data(), batches, channels,
                         in_height, in_width, filter_height, filter_width,
                         padding, padding, padding, padding,
                         -std::numeric_limits<float>::max(), std::numeric_limits<float>::max(), expected.data());

  const int64_t input_shape[] = {in_height, in_width};
  const int64_t kernel_shape[] = {filter_height, filter_width};
  const int64_t dilation_shape[] = {1, 1};
  const int64_t pads[] = {padding, padding, padding, padding};
  const int64_t strides[] = {1, 1};
  const int64_t output_shape[] = {out_height, out_width};
  MLAS_ACTIVATION activation{};
  activation.ActivationKind = MlasIdentityActivation;
  MLAS_CONV_PARAMETERS parameters{};
  size_t working_buffer_size = 0;
  MlasConvPrepare(&parameters, 2, batches, channels, 1, input_shape, kernel_shape,
                  dilation_shape, pads, strides, output_shape, 1, &activation,
                  &working_buffer_size, false, 0.0f, nullptr);
  EXPECT_FALSE(ArmKleidiAI::DepthwiseConvKleidiAISupported(&parameters));

  std::vector<float> working_buffer(working_buffer_size);
  MlasConv(&parameters, input.data(), weights.data(), bias.data(), working_buffer.data(), output.data(), nullptr);
  for (size_t i = 0; i < output.size(); ++i) {
    EXPECT_NEAR(expected[i], output[i], 1e-4f) << "Mismatch at element " << i;
  }
}

TEST(MlasKleidiDepthwiseTest, SelectorDisabledDeclinesPrepare) {
  const int64_t shape[] = {8, 8};
  const int64_t kernel_shape[] = {3, 3};
  const int64_t unit_shape[] = {1, 1};
  const int64_t padding[] = {1, 1, 1, 1};
  MLAS_ACTIVATION activation{};
  activation.ActivationKind = MlasIdentityActivation;
  MLAS_BACKEND_KERNEL_SELECTOR_CONFIG selector_config{};
  selector_config.use_kleidiai = false;
  MLAS_CONV_PARAMETERS parameters{};
  parameters.BackendKernelSelectorConfig = &selector_config;
  size_t working_buffer_size = 0;

  EXPECT_FALSE(ArmKleidiAI::MlasConvPrepare(
      &parameters, 2, 1, 32, 1, shape, kernel_shape, unit_shape, padding, unit_shape,
      shape, 1, &activation, &working_buffer_size, true, 0.0f, nullptr));
}

TEST(MlasKleidiDepthwiseTest, RejectsNon3x3Filters) {
  if (!MLAS_CPUIDINFO::GetCPUIDInfo().HasArm_SME2()) {
    GTEST_SKIP() << "DepthwiseConvKleidiAI requires ARM64 SME2. Skipping test.";
  }

  constexpr size_t batches = 1;
  constexpr size_t in_height = 8;
  constexpr size_t in_width = 8;
  constexpr size_t channels = 32;

  std::vector<float> input(batches * in_height * in_width * channels);
  std::vector<float> weights(channels * 3 * 3);
  std::vector<float> bias(channels);
  std::vector<float> output(batches * in_height * in_width * channels);

  EXPECT_FALSE(ArmKleidiAI::DepthwiseConvKleidiAI(
      batches, in_height, in_width, channels, /*filter_height=*/2, /*filter_width=*/3,
      /*pad_top=*/0, /*pad_left=*/0, /*pad_bottom=*/0, /*pad_right=*/0, /*channels_last=*/true,
      input.data(), weights.data(), bias.data(), nullptr, output.data(),
      -std::numeric_limits<float>::max(), std::numeric_limits<float>::max(), nullptr));
  EXPECT_FALSE(ArmKleidiAI::DepthwiseConvKleidiAI(
      batches, in_height, in_width, channels, /*filter_height=*/3, /*filter_width=*/2,
      /*pad_top=*/0, /*pad_left=*/0, /*pad_bottom=*/0, /*pad_right=*/0, /*channels_last=*/true,
      input.data(), weights.data(), bias.data(), nullptr, output.data(),
      -std::numeric_limits<float>::max(), std::numeric_limits<float>::max(), nullptr));
}

#endif  // defined(USE_KLEIDIAI) && !defined(_MSC_VER)
