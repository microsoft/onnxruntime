// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "gtest/gtest.h"
#include "core/common/inlined_containers.h"
#include "core/session/onnxruntime_session_options_config_keys.h"
#include "test/providers/provider_test_utils.h"
#include "test/util/include/default_providers.h"

namespace onnxruntime {
namespace test {

#ifdef USE_WEBGPU
TEST(PadOpTest, Pad_Wrap_WebGpu_LowerPadExceedsInt32Fails) {
  if (DefaultWebGpuExecutionProvider().get() == nullptr) {
    GTEST_SKIP() << "WebGPU execution provider is not available";
  }

  OpTester test("Pad", 19);
  test.AddAttribute("mode", "wrap");
  test.AddInput<float>("data", {4}, {1.0f, 2.0f, 3.0f, 4.0f});
  test.AddInput<int64_t>("pads", {2}, {2147483648LL, -2147483647LL}, true);
  test.AddOutput<float>("output", {5}, {0.0f, 0.0f, 0.0f, 0.0f, 0.0f});

  std::vector<std::unique_ptr<IExecutionProvider>> eps;
  eps.push_back(DefaultWebGpuExecutionProvider());
  test.Run(OpTester::ExpectResult::kExpectFailure,
           "WebGPU Pad only supports lower pads in the int32 range", {}, nullptr, &eps);
}

TEST(PadOpTest, Pad_Wrap_WebGpu_PadGreaterThanInputDimension) {
  if (DefaultWebGpuExecutionProvider().get() == nullptr) {
    GTEST_SKIP() << "WebGPU execution provider is not available";
  }

  OpTester test("Pad", 19);
  test.AddAttribute("mode", "wrap");
  test.AddInput<float>("data", {3}, {1.0f, 2.0f, 3.0f});
  test.AddInput<int64_t>("pads", {2}, {5, 0}, true);
  test.AddOutput<float>("output", {8}, {2.0f, 3.0f, 1.0f, 2.0f, 3.0f, 1.0f, 2.0f, 3.0f});

  std::vector<std::unique_ptr<IExecutionProvider>> eps;
  eps.push_back(DefaultWebGpuExecutionProvider());
  test.Run(OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &eps);
}

namespace {

// Runs Pad on a WebGPU-only session with CPU-EP fallback disabled, so that a missing WebGPU kernel
// fails the test instead of silently running on the CPU EP. The WebGPU EP stores uint8, int8 and
// bool four elements per u32 word, so most cases below use rows that start in the middle of a word
// and output sizes that are not a multiple of 4. `value` is omitted from the node when not set, and
// `axes` is added when not empty.
template <typename T>
void RunWebGpuOnlyPadTest(int opset,
                          const std::vector<int64_t>& input_dims,
                          const InlinedVector<T>& input,
                          const std::vector<int64_t>& pads,
                          std::optional<T> value,
                          const std::vector<int64_t>& output_dims,
                          const InlinedVector<T>& output,
                          const std::string& mode = "constant",
                          const std::vector<int64_t>& axes = {},
                          uint64_t max_storage_buffer_binding_size = 0) {
  SCOPED_TRACE(MakeString("opset: ", opset, ", mode: ", mode));
  std::unique_ptr<IExecutionProvider> provider;
  if (max_storage_buffer_binding_size == 0) {
    provider = DefaultWebGpuExecutionProvider();
  } else {
    WebGpuExecutionProviderTestOptions test_options{};
    test_options.max_storage_buffer_binding_size = max_storage_buffer_binding_size;
    provider = WebGpuExecutionProviderWithTestOptions(test_options);
  }
  if (provider == nullptr) {
    GTEST_SKIP() << "WebGPU EP is not available";
  }

  OpTester test("Pad", opset);
  if (mode != "constant") {
    test.AddAttribute("mode", mode);
  }
  test.AddInput<T>("data", input_dims, input.data(), input.size());
  test.AddInput<int64_t>("pads", {static_cast<int64_t>(pads.size())}, pads, true);
  if (value.has_value()) {
    test.AddInput<T>("value", {}, {*value}, true);
  } else if (!axes.empty()) {
    test.AddOptionalInputEdge<T>();
  }
  if (!axes.empty()) {
    test.AddInput<int64_t>("axes", {static_cast<int64_t>(axes.size())}, axes, true);
  }
  test.AddOutput<T>("output", output_dims, output.data(), output.size());

  SessionOptions so;
  ASSERT_STATUS_OK(so.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
  test.Config(so)
      .ConfigEp(std::move(provider))
      .RunWithConfig();
}

// Pads a {rows, cols} tensor with a constant on a WebGPU EP whose maxStorageBufferBindingSize is
// 1 KiB. With the shapes below, the input is bound as 3 buffer segments and the output as 4, and
// both are accessed through the generated segment accessors.
template <typename T>
void RunSegmentedPadTest(int64_t rows, int64_t cols, const std::vector<int64_t>& pads, T value) {
  InlinedVector<T> input(static_cast<size_t>(rows * cols));
  for (size_t i = 0; i < input.size(); ++i) {
    if constexpr (std::is_same_v<T, bool>) {
      input[i] = i % 3 == 0;
    } else {
      input[i] = static_cast<T>(static_cast<uint8_t>(i * 7));
    }
  }
  const int64_t out_rows = rows + pads[0] + pads[2];
  const int64_t out_cols = cols + pads[1] + pads[3];
  InlinedVector<T> output;
  for (int64_t r = 0; r < out_rows; ++r) {
    for (int64_t c = 0; c < out_cols; ++c) {
      const int64_t in_r = r - pads[0];
      const int64_t in_c = c - pads[1];
      const bool inside = in_r >= 0 && in_r < rows && in_c >= 0 && in_c < cols;
      output.push_back(inside ? input[static_cast<size_t>(in_r * cols + in_c)] : value);
    }
  }
  RunWebGpuOnlyPadTest<T>(21, {rows, cols}, input, pads, value, {out_rows, out_cols}, output, "constant", {},
                          /*max_storage_buffer_binding_size=*/1024);
}

template <typename T>
void RunSegmentedPadTests(T value) {
  {
    SCOPED_TRACE("per-element path");
    // Innermost pads of 1 and 2 are not multiples of 4.
    RunSegmentedPadTest<T>(30, 101, {1, 1, 1, 2}, value);
  }
  {
    SCOPED_TRACE("whole-word path");
    // An innermost axis of 100 with pads of 4 and 0.
    RunSegmentedPadTest<T>(30, 100, {1, 4, 1, 0}, value);
  }
  {
    SCOPED_TRACE("zero-sized input dimension");
    // Only the output is bound, and every element takes the constant value.
    RunSegmentedPadTest<T>(0, 100, {32, 4, 0, 0}, value);
  }
}

}  // namespace

// One opset per WebGPU kernel registration from opset 11.
TEST(PadOpTest, Pad_Constant_2D_Uint8_WebGpu) {
  for (int opset : {11, 13, 18, 19, 21, 23, 24, 25}) {
    RunWebGpuOnlyPadTest<uint8_t>(opset,
                                  {2, 3},
                                  {1, 2, 3,
                                   250, 251, 252},
                                  {0, 1, 0, 1},
                                  uint8_t{7},
                                  {2, 5},
                                  {7, 1, 2, 3, 7,
                                   7, 250, 251, 252, 7});
  }
}

TEST(PadOpTest, Pad_Constant_1D_Uint8_WebGpu) {
  RunWebGpuOnlyPadTest<uint8_t>(21,
                                {5},
                                {1, 2, 3, 4, 5},
                                {2, 2},
                                uint8_t{0},
                                {9},
                                {0, 0, 1, 2, 3, 4, 5, 0, 0});
}

// Negative pads crop the input. The constant value and data are negative to check that int8 bytes
// keep their sign.
TEST(PadOpTest, Pad_Constant_3D_NegativePads_Int8_WebGpu) {
  RunWebGpuOnlyPadTest<int8_t>(21,
                               {2, 2, 3},
                               {-128, -1, 0,
                                1, 2, 3,

                                4, 5, 6,
                                7, 8, 127},
                               {1, 0, -1, 0, 1, 1},
                               int8_t{-5},
                               {3, 3, 3},
                               {-5, -5, -5,
                                -5, -5, -5,
                                -5, -5, -5,

                                -1, 0, -5,
                                2, 3, -5,
                                -5, -5, -5,

                                5, 6, -5,
                                8, 127, -5,
                                -5, -5, -5});
}

// Rank 5 puts the pads and the input strides into array<vec4<...>> uniforms.
TEST(PadOpTest, Pad_Constant_5D_Uint8_WebGpu) {
  RunWebGpuOnlyPadTest<uint8_t>(21,
                                {1, 1, 1, 2, 3},
                                {1, 2, 3,
                                 4, 5, 6},
                                {1, 0, 0, 1, 0, 0, 0, 0, 0, 2},
                                uint8_t{9},
                                {2, 1, 1, 3, 5},
                                {9, 9, 9, 9, 9,
                                 9, 9, 9, 9, 9,
                                 9, 9, 9, 9, 9,

                                 9, 9, 9, 9, 9,
                                 1, 2, 3, 9, 9,
                                 4, 5, 6, 9, 9});
}

// 309 output elements need more than one workgroup of packed words.
TEST(PadOpTest, Pad_Constant_MultipleWorkgroups_Uint8_WebGpu) {
  constexpr int64_t rows = 3;
  constexpr int64_t cols = 100;
  InlinedVector<uint8_t> input(rows * cols);
  for (size_t i = 0; i < input.size(); ++i) {
    input[i] = static_cast<uint8_t>(i * 7);
  }
  InlinedVector<uint8_t> output;
  for (int64_t r = 0; r < rows; ++r) {
    output.push_back(255);
    output.insert(output.end(), input.begin() + r * cols, input.begin() + (r + 1) * cols);
    output.push_back(255);
    output.push_back(255);
  }
  RunWebGpuOnlyPadTest<uint8_t>(21, {rows, cols}, input, {0, 1, 0, 2}, uint8_t{255}, {rows, cols + 3}, output);
}

// An input with a zero-sized dimension produces an output filled with the constant value.
TEST(PadOpTest, Pad_Constant_DimWithZeroInput_Uint8_WebGpu) {
  RunWebGpuOnlyPadTest<uint8_t>(21,
                                {0, 3},
                                {},
                                {1, 0, 1, 0},
                                uint8_t{200},
                                {2, 3},
                                {200, 200, 200,
                                 200, 200, 200});
}

TEST(PadOpTest, Pad_Constant_DimWithZeroInput_Int8_WebGpu) {
  RunWebGpuOnlyPadTest<int8_t>(21,
                               {0, 3},
                               {},
                               {1, 0, 1, 0},
                               int8_t{-3},
                               {2, 3},
                               {-3, -3, -3,
                                -3, -3, -3});
}

// Without constant_value, the padded elements are 0.
TEST(PadOpTest, Pad_Constant_OmittedValue_Int8_WebGpu) {
  for (int opset : {11, 21, 24, 25}) {
    RunWebGpuOnlyPadTest<int8_t>(opset,
                                 {2, 3},
                                 {-1, -2, -3,
                                  4, 5, 6},
                                 {0, 1, 0, 1},
                                 std::nullopt,
                                 {2, 5},
                                 {0, -1, -2, -3, 0,
                                  0, 4, 5, 6, 0});
  }
}

// The axes input (opset 18+) maps the pads to axes 2 and 1, in that order.
TEST(PadOpTest, Pad_Constant_Axes_Uint8_WebGpu) {
  for (int opset : {18, 19, 21, 23, 24, 25}) {
    RunWebGpuOnlyPadTest<uint8_t>(opset,
                                  {2, 3, 2},
                                  {1, 2,
                                   3, 4,
                                   5, 6,

                                   7, 8,
                                   9, 10,
                                   11, 12},
                                  {1, 0, 0, 1},
                                  uint8_t{99},
                                  {2, 4, 3},
                                  {99, 1, 2,
                                   99, 3, 4,
                                   99, 5, 6,
                                   99, 99, 99,

                                   99, 7, 8,
                                   99, 9, 10,
                                   99, 11, 12,
                                   99, 99, 99},
                                  "constant",
                                  {2, -2});
  }
}

TEST(PadOpTest, Pad_Edge_2D_Uint8_WebGpu) {
  RunWebGpuOnlyPadTest<uint8_t>(21,
                                {2, 3},
                                {1, 2, 3,
                                 4, 5, 6},
                                {1, 2, 0, 1},
                                uint8_t{0},
                                {3, 6},
                                {1, 1, 1, 2, 3, 3,
                                 1, 1, 1, 2, 3, 3,
                                 4, 4, 4, 5, 6, 6},
                                "edge");
}

TEST(PadOpTest, Pad_Reflect_2D_Uint8_WebGpu) {
  RunWebGpuOnlyPadTest<uint8_t>(21,
                                {2, 3},
                                {10, 20, 30,
                                 40, 50, 60},
                                {0, 2, 1, 1},
                                uint8_t{0},
                                {3, 6},
                                {30, 20, 10, 20, 30, 20,
                                 60, 50, 40, 50, 60, 50,
                                 30, 20, 10, 20, 30, 20},
                                "reflect");
}

TEST(PadOpTest, Pad_Wrap_2D_Int8_WebGpu) {
  RunWebGpuOnlyPadTest<int8_t>(21,
                               {2, 3},
                               {-1, -2, -3,
                                4, 5, 6},
                               {1, 1, 0, 1},
                               int8_t{0},
                               {3, 5},
                               {6, 4, 5, 6, 4,
                                -3, -1, -2, -3, -1,
                                6, 4, 5, 6, 4},
                               "wrap");
}

// bool is allowed from opset 13; one opset per WebGPU kernel registration from there.
TEST(PadOpTest, Pad_Constant_2D_Bool_WebGpu) {
  for (int opset : {13, 18, 19, 21, 23, 24, 25}) {
    RunWebGpuOnlyPadTest<bool>(opset,
                               {2, 3},
                               {true, false, true,
                                false, true, false},
                               {0, 1, 0, 1},
                               true,
                               {2, 5},
                               {true, true, false, true, true,
                                true, false, true, false, true});
  }
}

TEST(PadOpTest, Pad_Edge_2D_Bool_WebGpu) {
  RunWebGpuOnlyPadTest<bool>(21,
                             {2, 3},
                             {true, false, false,
                              false, true, true},
                             {1, 2, 0, 1},
                             false,
                             {3, 6},
                             {true, true, true, false, false, false,
                              true, true, true, false, false, false,
                              false, false, false, true, true, true},
                             "edge");
}

// When the innermost axis and its pads are multiples of 4, the shader copies whole words. This
// covers NHWC spatial padding.
TEST(PadOpTest, Pad_Constant_WordAligned_Uint8_WebGpu) {
  RunWebGpuOnlyPadTest<uint8_t>(21,
                                {1, 2, 2, 4},
                                {1, 2, 3, 4,
                                 5, 6, 7, 8,

                                 9, 10, 11, 12,
                                 13, 14, 15, 16},
                                {0, 1, 0, 0, 0, 0, 1, 0},
                                uint8_t{0},
                                {1, 3, 3, 4},
                                {0, 0, 0, 0,
                                 0, 0, 0, 0,
                                 0, 0, 0, 0,

                                 1, 2, 3, 4,
                                 5, 6, 7, 8,
                                 0, 0, 0, 0,

                                 9, 10, 11, 12,
                                 13, 14, 15, 16,
                                 0, 0, 0, 0});
}

// Pads and crops of 4 on the innermost axis keep whole words.
TEST(PadOpTest, Pad_Constant_WordAligned_InnermostPads_Int8_WebGpu) {
  RunWebGpuOnlyPadTest<int8_t>(21,
                               {2, 8},
                               {-1, -2, -3, -4, -5, -6, -7, -8,
                                1, 2, 3, 4, 5, 6, 7, 8},
                               {0, 4, 0, -4},
                               int8_t{-100},
                               {2, 8},
                               {-100, -100, -100, -100, -1, -2, -3, -4,
                                -100, -100, -100, -100, 1, 2, 3, 4});
}

// Edge, reflect and wrap copy whole words when the innermost axis is not padded.
TEST(PadOpTest, Pad_Edge_WordAligned_Bool_WebGpu) {
  RunWebGpuOnlyPadTest<bool>(21,
                             {3, 4},
                             {true, false, false, true,
                              false, true, false, false,
                              true, true, false, true},
                             {1, 0, 2, 0},
                             false,
                             {6, 4},
                             {true, false, false, true,
                              true, false, false, true,
                              false, true, false, false,
                              true, true, false, true,
                              true, true, false, true,
                              true, true, false, true},
                             "edge");
}

TEST(PadOpTest, Pad_Constant_SegmentedBuffers_Uint8_WebGpu) {
  RunSegmentedPadTests<uint8_t>(uint8_t{200});
}

TEST(PadOpTest, Pad_Constant_SegmentedBuffers_Int8_WebGpu) {
  RunSegmentedPadTests<int8_t>(int8_t{-3});
}

TEST(PadOpTest, Pad_Constant_SegmentedBuffers_Bool_WebGpu) {
  RunSegmentedPadTests<bool>(true);
}

TEST(PadOpTest, Pad_Opset24_Uint8_WebGpu) {
  RunWebGpuOnlyPadTest<uint8_t>(24,
                                {2, 3},
                                {0, 1, 127,
                                 128, 200, 255},
                                {2, 0, 0, 1},
                                uint8_t{7},
                                {4, 4},
                                {7, 7, 7, 7,
                                 7, 7, 7, 7,
                                 0, 1, 127, 7,
                                 128, 200, 255, 7});
}

TEST(PadOpTest, Pad_Opset25_Int8Edge_WebGpu) {
  RunWebGpuOnlyPadTest<int8_t>(25,
                               {2, 3},
                               {-128, -1, 0,
                                1, 2, 127},
                               {2, 0, 0, 1},
                               std::nullopt,
                               {4, 4},
                               {-128, -1, 0, 0,
                                -128, -1, 0, 0,
                                -128, -1, 0, 0,
                                1, 2, 127, 127},
                               "edge");
}

TEST(PadOpTest, Pad_Opset25_Float32_WebGpu) {
  RunWebGpuOnlyPadTest<float>(25, {3}, {1.0f, 2.0f, 3.0f}, {2, 1}, 7.5f, {6},
                              {7.5f, 7.5f, 1.0f, 2.0f, 3.0f, 7.5f});
}

TEST(PadOpTest, Pad_Opset25_Bool_WebGpu) {
  RunWebGpuOnlyPadTest<bool>(25,
                             {2, 2},
                             {true, false,
                              true, true},
                             {1, 0, 0, 1},
                             false,
                             {3, 3},
                             {false, false, false,
                              true, false, false,
                              true, true, false});
}

// The input and output shapes are both odd-sized (15 and 25 elements), and the lower pad on
// the innermost axis is negative, so the first input column is cropped.
TEST(PadOpTest, Pad_Opset24_Int8NegativePadsOddShape_WebGpu) {
  RunWebGpuOnlyPadTest<int8_t>(24,
                               {3, 5},
                               {-128, -1, 0, 1, 127,
                                -100, -50, 25, 75, 100,
                                10, 20, 30, 40, 50},
                               {1, -1, 1, 1},
                               int8_t{-128},
                               {5, 5},
                               {-128, -128, -128, -128, -128,
                                -1, 0, 1, 127, -128,
                                -50, 25, 75, 100, -128,
                                20, 30, 40, 50, -128,
                                -128, -128, -128, -128, -128});
}

// A 1-D odd-length input cropped by a negative lower pad and padded to an odd-length output.
TEST(PadOpTest, Pad_Opset25_Uint8NegativePadsOddShape_WebGpu) {
  RunWebGpuOnlyPadTest<uint8_t>(25,
                                {7},
                                {0, 1, 127, 128, 200, 250, 255},
                                {-2, 4},
                                uint8_t{7},
                                {9},
                                {127, 128, 200, 250, 255, 7, 7, 7, 7});
}

// Bool packing with a negative lower pad and an odd-sized output.
TEST(PadOpTest, Pad_Opset24_BoolNegativePadsOddShape_WebGpu) {
  RunWebGpuOnlyPadTest<bool>(24,
                             {3, 3},
                             {true, false, false,
                              false, true, true,
                              true, true, false},
                             {0, -1, 0, 1},
                             true,
                             {3, 3},
                             {false, false, true,
                              true, true, true,
                              true, false, true});
}

// Edge mode with a negative lower pad on both axes and an odd-sized output.
TEST(PadOpTest, Pad_Opset25_Uint8EdgeNegativePadsOddShape_WebGpu) {
  RunWebGpuOnlyPadTest<uint8_t>(25,
                                {3, 5},
                                {1, 2, 3, 4, 5,
                                 6, 7, 8, 9, 10,
                                 11, 12, 13, 14, 15},
                                {-1, 1, 1, 1},
                                std::nullopt,
                                {3, 7},
                                {6, 6, 7, 8, 9, 10, 10,
                                 11, 11, 12, 13, 14, 15, 15,
                                 11, 11, 12, 13, 14, 15, 15},
                                "edge");
}
#endif

}  // namespace test
}  // namespace onnxruntime
