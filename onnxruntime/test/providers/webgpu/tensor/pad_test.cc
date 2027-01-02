// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <cstdint>
#include <limits>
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

  // Case 1: pads={2147483648, -2147483647} crops all elements of {4}, so ONNX non-constant
  // zero-effective-extent validation rejects it before shader-only int32 bounds checks.
  {
    OpTester test("Pad", 19);
    test.AddAttribute("mode", "wrap");
    test.AddInput<float>("data", {4}, {1.0f, 2.0f, 3.0f, 4.0f});
    test.AddInput<int64_t>("pads", {2}, {2147483648LL, -2147483647LL}, true);
    test.AddOutput<float>("output", {5}, {0.0f, 0.0f, 0.0f, 0.0f, 0.0f});

    SessionOptions so;
    ASSERT_STATUS_OK(so.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
    test.Config(so)
        .Config(OpTester::ExpectResult::kExpectFailure, "with zero effective input extent")
        .ConfigEp(DefaultWebGpuExecutionProvider())
        .RunWithConfig();
  }

  // Case 2: non-empty effective extent with pre-pad > INT32_MAX (and output_size <= UINT32_MAX)
  // reaches the WebGPU shader-only int32 lower_pad check.
  {
    OpTester test("Pad", 19);
    test.AddAttribute("mode", "wrap");
    test.AddInput<float>("data", {4}, {1.0f, 2.0f, 3.0f, 4.0f});
    test.AddInput<int64_t>("pads", {2}, {2147483648LL, 0}, true);
    test.AddOutput<float>("output", {4}, {0.0f, 0.0f, 0.0f, 0.0f});

    SessionOptions so;
    ASSERT_STATUS_OK(so.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
    ASSERT_STATUS_OK(so.config_options.AddConfigEntry(kOrtSessionOptionsConfigStrictShapeTypeInference, "0"));
    test.Config(so)
        .Config(OpTester::ExpectResult::kExpectFailure,
                "WebGPU Pad only supports lower pads in the int32 range")
        .ConfigEp(DefaultWebGpuExecutionProvider())
        .RunWithConfig();
  }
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
                          uint64_t max_storage_buffer_binding_size = 0,
                          OpTester::ExpectResult expect = OpTester::ExpectResult::kExpectSuccess,
                          const std::string& expected_err_str = "") {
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
  if (expect != OpTester::ExpectResult::kExpectSuccess) {
    ASSERT_STATUS_OK(so.config_options.AddConfigEntry(kOrtSessionOptionsConfigStrictShapeTypeInference, "0"));
  }
  test.Config(so)
      .Config(expect, expected_err_str)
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

TEST(PadOpTest, Pad_PackedSpecializations_WebGpu) {
  // Keep the same context alive across sessions and revisit each pipeline with new values.
  auto keep_alive = DefaultWebGpuExecutionProvider();
  if (!keep_alive) {
    GTEST_SKIP() << "WebGPU EP is not available";
  }

  for (uint8_t fill : {uint8_t{7}, uint8_t{255}}) {
    SCOPED_TRACE(static_cast<int>(fill));
    RunWebGpuOnlyPadTest<uint8_t>(21, {4}, {1, 2, 3, 4}, {4, 0}, fill, {8},
                                  {fill, fill, fill, fill, 1, 2, 3, 4});
    RunWebGpuOnlyPadTest<uint8_t>(21, {4}, {1, 2, 3, 4}, {1, 0}, fill, {5},
                                  {fill, 1, 2, 3, 4});
    RunWebGpuOnlyPadTest<uint8_t>(21, {0}, {}, {1, 4}, fill, {5},
                                  {fill, fill, fill, fill, fill});
    RunWebGpuOnlyPadTest<uint8_t>(21, {4}, {1, 2, 3, fill}, {-3, 4}, std::nullopt, {5},
                                  {fill, fill, fill, fill, fill}, "reflect");
  }
}

TEST(PadOpTest, Pad_Wrap_6D_Int8_WebGpu) {
  // Rank six places both shape and stride in arrays of vec4 uniforms.
  RunWebGpuOnlyPadTest<int8_t>(21,
                               {1, 1, 1, 1, 2, 3},
                               {1, 2, -3, 4, -5, 6},
                               {0, 0, 0, 0, 1, -1, 0, 0, 0, 0, 0, 1},
                               std::nullopt,
                               {1, 1, 1, 1, 3, 3},
                               {-5, 6, -5, 2, -3, 2, -5, 6, -5},
                               "wrap");
}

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

// Opsets 24 and 25 share the same WebGPU Pad implementation. Exercise a non-packed float tensor
// across both registrations in one test instead of adding a separate test per opset.
TEST(PadOpTest, Pad_Constant_Float_Opset24And25_WebGpu) {
  for (int opset : {24, 25}) {
    // A negative lower pad on the only axis crops the first element before constant padding.
    RunWebGpuOnlyPadTest<float>(opset,
                                {4},
                                {1.0f, 2.0f, 3.0f, 4.0f},
                                {-1, 2},
                                7.5f,
                                {5},
                                {2.0f, 3.0f, 4.0f, 7.5f, 7.5f});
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

// Mixed-sign pads crop first and then pad within the post-crop effective extent.
TEST(PadOpTest, Pad_Wrap_MixedSignPads_WebGpu) {
  // Post-crop slice of [1, 2, 3, 4] with pads=[5, -2] is [1, 2].
  RunWebGpuOnlyPadTest<uint8_t>(21,
                                {4},
                                {1, 2, 3, 4},
                                {5, -2},
                                std::nullopt,
                                {7},
                                {2, 1, 2, 1, 2, 1, 2},
                                "wrap");
  // Post-crop slice of [1, 2, 3, 4] with pads=[-3, 3] is [4].
  RunWebGpuOnlyPadTest<int8_t>(21,
                               {4},
                               {-1, -2, -3, -4},
                               {-3, 3},
                               std::nullopt,
                               {4},
                               {-4, -4, -4, -4},
                               "wrap");
  // Template path with non-zero input_offset and effective_extent > 1:
  // post-crop slice of [1, 2, 3, 4] with pads=[-1, 4] is [2, 3, 4].
  RunWebGpuOnlyPadTest<float>(21,
                              {4},
                              {1.0f, 2.0f, 3.0f, 4.0f},
                              {-1, 4},
                              std::nullopt,
                              {7},
                              {2.0f, 3.0f, 4.0f, 2.0f, 3.0f, 4.0f, 2.0f},
                              "wrap");
  // Word-aligned path: innermost axis (4) is unpadded, outer axis is cropped and wrapped.
  RunWebGpuOnlyPadTest<uint8_t>(21,
                                {4, 4},
                                {1, 2, 3, 4,
                                 5, 6, 7, 8,
                                 9, 10, 11, 12,
                                 13, 14, 15, 16},
                                {-1, 0, 2, 0},
                                std::nullopt,
                                {5, 4},
                                {5, 6, 7, 8,
                                 9, 10, 11, 12,
                                 13, 14, 15, 16,
                                 5, 6, 7, 8,
                                 9, 10, 11, 12},
                                "wrap");
  // Rank 5 exercises array<vec4<i32>> indexing for effective_extents and input_offsets
  // on both packed-byte and template paths.
  RunWebGpuOnlyPadTest<uint8_t>(21,
                                {1, 1, 1, 1, 4},
                                {1, 2, 3, 4},
                                {0, 0, 0, 0, 3, 0, 0, 0, 0, -2},
                                std::nullopt,
                                {1, 1, 1, 1, 5},
                                {2, 1, 2, 1, 2},
                                "wrap");
  RunWebGpuOnlyPadTest<float>(21,
                              {1, 1, 1, 1, 4},
                              {1.0f, 2.0f, 3.0f, 4.0f},
                              {0, 0, 0, 0, -1, 0, 0, 0, 0, 3},
                              std::nullopt,
                              {1, 1, 1, 1, 6},
                              {2.0f, 3.0f, 4.0f, 2.0f, 3.0f, 4.0f},
                              "wrap");
}

TEST(PadOpTest, Pad_Edge_MixedSignPads_WebGpu) {
  // Packed-byte and template paths with mixed-sign pads.
  RunWebGpuOnlyPadTest<uint8_t>(21,
                                {4},
                                {1, 2, 3, 4},
                                {2, -2},
                                std::nullopt,
                                {4},
                                {1, 1, 1, 2},
                                "edge");
  RunWebGpuOnlyPadTest<float>(21,
                              {4},
                              {1.0f, 2.0f, 3.0f, 4.0f},
                              {-3, 3},
                              std::nullopt,
                              {4},
                              {4.0f, 4.0f, 4.0f, 4.0f},
                              "edge");
}

TEST(PadOpTest, Pad_Reflect_MixedSignPads_WebGpu) {
  // Post-crop slice of [10, 20, 30, 40, 50] with pads=[-1, 2] is [20, 30, 40, 50] (extent=4).
  // Reflecting post-pad=2 gives [20, 30, 40, 50, 40, 30].
  RunWebGpuOnlyPadTest<uint8_t>(21,
                                {5},
                                {10, 20, 30, 40, 50},
                                {-1, 2},
                                std::nullopt,
                                {6},
                                {20, 30, 40, 50, 40, 30},
                                "reflect");
  // Post-crop slice of [1, 2, 3, 4, 5] with pads=[2, -1] is [1, 2, 3, 4] (extent=4).
  // Reflecting pre-pad=2 gives [3, 2, 1, 2, 3, 4].
  RunWebGpuOnlyPadTest<float>(21,
                              {5},
                              {1.0f, 2.0f, 3.0f, 4.0f, 5.0f},
                              {2, -1},
                              std::nullopt,
                              {6},
                              {3.0f, 2.0f, 1.0f, 2.0f, 3.0f, 4.0f},
                              "reflect");
  // Periodic reflection over the cropped interval:
  // [1, 2, 3] with pads=[5, 7] (matches the browser fixture & ONNX reference).
  RunWebGpuOnlyPadTest<float>(21,
                              {3},
                              {1.0f, 2.0f, 3.0f},
                              {5, 7},
                              std::nullopt,
                              {15},
                              {2.0f, 1.0f, 2.0f, 3.0f, 2.0f, 1.0f, 2.0f, 3.0f, 2.0f, 1.0f, 2.0f, 3.0f, 2.0f, 1.0f, 2.0f},
                              "reflect");
  // Packed-byte periodic reflection with pre-pad > effective_extent - 1:
  // [1, 2, 3] with pads=[3, 0] reflects periodically to [2, 3, 2, 1, 2, 3].
  RunWebGpuOnlyPadTest<uint8_t>(21,
                                {3},
                                {1, 2, 3},
                                {3, 0},
                                std::nullopt,
                                {6},
                                {2, 3, 2, 1, 2, 3},
                                "reflect");
  // Cropped periodic reflection: [1, 2, 3, 4] with pads=[-2, 4] crops to [3, 4] (extent=2),
  // then periodically reflects post-pad=4 -> [3, 4, 3, 4, 3, 4].
  RunWebGpuOnlyPadTest<uint8_t>(21,
                                {4},
                                {1, 2, 3, 4},
                                {-2, 4},
                                std::nullopt,
                                {6},
                                {3, 4, 3, 4, 3, 4},
                                "reflect");
  // Effective extent == 1 repeats its sole value without dividing by zero (both paths).
  RunWebGpuOnlyPadTest<uint8_t>(21,
                                {1},
                                {7},
                                {1, 2},
                                std::nullopt,
                                {4},
                                {7, 7, 7, 7},
                                "reflect");
  RunWebGpuOnlyPadTest<float>(21,
                              {4},
                              {1.0f, 2.0f, 3.0f, 4.0f},
                              {-3, 3},
                              std::nullopt,
                              {4},
                              {4.0f, 4.0f, 4.0f, 4.0f},
                              "reflect");
  // Word-aligned path: innermost axis (4) is unpadded, outer axis is cropped and reflected.
  RunWebGpuOnlyPadTest<uint8_t>(21,
                                {4, 4},
                                {1, 2, 3, 4,
                                 5, 6, 7, 8,
                                 9, 10, 11, 12,
                                 13, 14, 15, 16},
                                {-1, 0, 2, 0},
                                std::nullopt,
                                {5, 4},
                                {5, 6, 7, 8,
                                 9, 10, 11, 12,
                                 13, 14, 15, 16,
                                 9, 10, 11, 12,
                                 5, 6, 7, 8},
                                "reflect");
}

TEST(PadOpTest, Pad_Constant_ZeroEffectiveExtent_WebGpu) {
  // Cropping all elements leaves zero effective extent; constant mode fills output with constant_value.
  RunWebGpuOnlyPadTest<uint8_t>(21,
                                {4},
                                {1, 2, 3, 4},
                                {-4, 3},
                                uint8_t{42},
                                {3},
                                {42, 42, 42},
                                "constant");
  RunWebGpuOnlyPadTest<float>(21,
                              {4},
                              {1.0f, 2.0f, 3.0f, 4.0f},
                              {-4, 3},
                              7.0f,
                              {3},
                              {7.0f, 7.0f, 7.0f},
                              "constant");
}

TEST(PadOpTest, Pad_NonConstant_InvalidExtents_WebGpu) {
  // Zero effective extent with non-empty output must fail for edge, reflect, and wrap
  // (both packed-byte and template paths).
  RunWebGpuOnlyPadTest<uint8_t>(21,
                                {4},
                                {1, 2, 3, 4},
                                {-4, 3},
                                std::nullopt,
                                {3},
                                {0, 0, 0},
                                "edge",
                                {},
                                0,
                                OpTester::ExpectResult::kExpectFailure,
                                "with zero effective input extent");
  RunWebGpuOnlyPadTest<uint8_t>(21,
                                {4},
                                {1, 2, 3, 4},
                                {-4, 3},
                                std::nullopt,
                                {3},
                                {0, 0, 0},
                                "reflect",
                                {},
                                0,
                                OpTester::ExpectResult::kExpectFailure,
                                "with zero effective input extent");
  RunWebGpuOnlyPadTest<uint8_t>(21,
                                {4},
                                {1, 2, 3, 4},
                                {-4, 3},
                                std::nullopt,
                                {3},
                                {0, 0, 0},
                                "wrap",
                                {},
                                0,
                                OpTester::ExpectResult::kExpectFailure,
                                "with zero effective input extent");
  RunWebGpuOnlyPadTest<float>(21,
                              {4},
                              {1.0f, 2.0f, 3.0f, 4.0f},
                              {-4, 3},
                              std::nullopt,
                              {3},
                              {0.0f, 0.0f, 0.0f},
                              "wrap",
                              {},
                              0,
                              OpTester::ExpectResult::kExpectFailure,
                              "with zero effective input extent");
  // Wrap on a zero-sized input dimension that gets padded must fail.
  RunWebGpuOnlyPadTest<float>(21,
                              {0},
                              {},
                              {1, 1},
                              std::nullopt,
                              {2},
                              {0.0f, 0.0f},
                              "wrap",
                              {},
                              0,
                              OpTester::ExpectResult::kExpectFailure,
                              "Cannot use 'wrap' mode to pad dimension with a value of 0");
}

// Empty inputs with a non-zero axis exceeding INT32_MAX or large out-of-int32 pads must still
// return an empty output tensor without failing shader-only int32 bounds checks. Use runtime pads
// (non-initializer) so constant folding cannot bypass Pad::ComputeInternal.
TEST(PadOpTest, Pad_EmptyInput_LargeDim_WebGpu) {
  if (DefaultWebGpuExecutionProvider() == nullptr) {
    GTEST_SKIP() << "WebGPU EP is not available";
  }

  for (const char* mode : {"edge", "reflect", "wrap"}) {
    SCOPED_TRACE(MakeString("mode: ", mode));

    // Large non-zero dim (> INT32_MAX) with zero pads.
    {
      OpTester test("Pad", 21);
      test.AddAttribute("mode", mode);
      test.AddInput<float>("data", {0, 2147483648LL}, {});
      test.AddInput<int64_t>("pads", {4}, {0, 0, 0, 0}, /*is_initializer=*/false);
      test.AddOutput<float>("output", {0, 2147483648LL}, {});

      SessionOptions so;
      ASSERT_STATUS_OK(so.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
      test.Config(so)
          .ConfigEp(DefaultWebGpuExecutionProvider())
          .RunWithConfig();
    }

    // Standard empty non-constant pass-through ({0, 4} with zero pads -> {0, 4}).
    {
      OpTester test("Pad", 21);
      test.AddAttribute("mode", mode);
      test.AddInput<float>("data", {0, 4}, {});
      test.AddInput<int64_t>("pads", {4}, {0, 0, 0, 0}, /*is_initializer=*/false);
      test.AddOutput<float>("output", {0, 4}, {});

      SessionOptions so;
      ASSERT_STATUS_OK(so.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
      test.Config(so)
          .ConfigEp(DefaultWebGpuExecutionProvider())
          .RunWithConfig();
    }

    // Crop-only empty output ({4} with runtime pads={-4, 0} -> {0}) removes all elements without
    // reading source data and must succeed for edge, reflect, and wrap.
    {
      OpTester test("Pad", 21);
      test.AddAttribute("mode", mode);
      test.AddInput<float>("data", {4}, {1.0f, 2.0f, 3.0f, 4.0f});
      test.AddInput<int64_t>("pads", {2}, {-4, 0}, /*is_initializer=*/false);
      test.AddOutput<float>("output", {0}, {});

      SessionOptions so;
      ASSERT_STATUS_OK(so.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
      test.Config(so)
          .ConfigEp(DefaultWebGpuExecutionProvider())
          .RunWithConfig();
    }
  }

  // Constant pad with zero effective extent and out-of-int32 lower_pad never reads lower_pads
  // in the shader and must fill with constant_value rather than failing int32 uniform checks.
  {
    OpTester test("Pad", 21);
    test.AddAttribute("mode", "constant");
    test.AddInput<float>("data", {4}, {1.0f, 2.0f, 3.0f, 4.0f});
    test.AddInput<int64_t>("pads", {2}, {-3000000000LL, 3000000000LL}, /*is_initializer=*/false);
    test.AddInput<float>("value", {}, {9.0f}, true);
    test.AddOutput<float>("output", {4}, {9.0f, 9.0f, 9.0f, 9.0f});

    SessionOptions so;
    ASSERT_STATUS_OK(so.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
    test.Config(so)
        .ConfigEp(DefaultWebGpuExecutionProvider())
        .RunWithConfig();
  }

  // Empty output with out-of-int32 pads returns empty without enforcing shader uniform bounds.
  {
    OpTester test("Pad", 21);
    test.AddAttribute("mode", "constant");
    test.AddInput<float>("data", {0, 4}, {});
    test.AddInput<int64_t>("pads", {4}, {0, -3000000000LL, 0, 3000000000LL}, /*is_initializer=*/false);
    test.AddOutput<float>("output", {0, 4}, {});

    SessionOptions so;
    ASSERT_STATUS_OK(so.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
    test.Config(so)
        .ConfigEp(DefaultWebGpuExecutionProvider())
        .RunWithConfig();
  }
}

// Host validation: rank-0 scalar rejection, negative output dim rejection, and shader int32 bounds.
TEST(PadOpTest, Pad_HostValidation_WebGpu) {
  if (DefaultWebGpuExecutionProvider() == nullptr) {
    GTEST_SKIP() << "WebGPU EP is not available";
  }

  // Rank-0 scalar input.
  {
    OpTester test("Pad", 21);
    test.AddInput<float>("data", {}, {1.0f});
    test.AddInput<int64_t>("pads", {0}, {}, /*is_initializer=*/false);
    test.AddOutput<float>("output", {}, {1.0f});

    SessionOptions so;
    ASSERT_STATUS_OK(so.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
    ASSERT_STATUS_OK(so.config_options.AddConfigEntry(kOrtSessionOptionsConfigStrictShapeTypeInference, "0"));
    test.Config(so)
        .Config(OpTester::ExpectResult::kExpectFailure, "Input tensor has no dimensions")
        .ConfigEp(DefaultWebGpuExecutionProvider())
        .RunWithConfig();
  }

  // Negative output dimension.
  {
    OpTester test("Pad", 21);
    test.AddInput<float>("data", {4}, {1.0f, 2.0f, 3.0f, 4.0f});
    test.AddInput<int64_t>("pads", {2}, {-3, -2}, /*is_initializer=*/false);
    test.AddOutput<float>("output", {1}, {0.0f});

    SessionOptions so;
    ASSERT_STATUS_OK(so.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
    ASSERT_STATUS_OK(so.config_options.AddConfigEntry(kOrtSessionOptionsConfigStrictShapeTypeInference, "0"));
    test.Config(so)
        .Config(OpTester::ExpectResult::kExpectFailure, "Pad output dimension cannot be negative")
        .ConfigEp(DefaultWebGpuExecutionProvider())
        .RunWithConfig();
  }

  // Reflect pre_pad > INT32_MAX fails the WebGPU shader-only int32 lower_pad check cleanly.
  {
    OpTester test("Pad", 21);
    test.AddAttribute("mode", "reflect");
    test.AddInput<float>("data", {4}, {1.0f, 2.0f, 3.0f, 4.0f});
    test.AddInput<int64_t>("pads", {2}, {3000000000LL, 0}, /*is_initializer=*/false);
    test.AddOutput<float>("output", {4}, {0.0f, 0.0f, 0.0f, 0.0f});

    SessionOptions so;
    ASSERT_STATUS_OK(so.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
    ASSERT_STATUS_OK(so.config_options.AddConfigEntry(kOrtSessionOptionsConfigStrictShapeTypeInference, "0"));
    test.Config(so)
        .Config(OpTester::ExpectResult::kExpectFailure, "WebGPU Pad only supports lower pads in the int32 range")
        .ConfigEp(DefaultWebGpuExecutionProvider())
        .RunWithConfig();
  }

  // Output dimension int64 overflow fails cleanly with Status rather than throwing SafeInt.
  {
    OpTester test("Pad", 21);
    test.AddInput<float>("data", {4}, {1.0f, 2.0f, 3.0f, 4.0f});
    test.AddInput<int64_t>("pads", {2}, {std::numeric_limits<int64_t>::max(), 1}, /*is_initializer=*/false);
    test.AddOutput<float>("output", {4}, {0.0f, 0.0f, 0.0f, 0.0f});

    SessionOptions so;
    ASSERT_STATUS_OK(so.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
    ASSERT_STATUS_OK(so.config_options.AddConfigEntry(kOrtSessionOptionsConfigStrictShapeTypeInference, "0"));
    test.Config(so)
        .Config(OpTester::ExpectResult::kExpectFailure, "Pad output dimension overflows int64")
        .ConfigEp(DefaultWebGpuExecutionProvider())
        .RunWithConfig();
  }

  // Cancelling INT64_MAX / -INT64_MAX pads in constant mode avoids intermediate overflow and fills constant.
  {
    OpTester test("Pad", 21);
    test.AddInput<float>("data", {4}, {1.0f, 2.0f, 3.0f, 4.0f});
    test.AddInput<int64_t>("pads", {2},
                           {std::numeric_limits<int64_t>::max(), -std::numeric_limits<int64_t>::max()},
                           /*is_initializer=*/false);
    test.AddInput<float>("value", {}, {5.0f}, true);
    test.AddOutput<float>("output", {4}, {5.0f, 5.0f, 5.0f, 5.0f});

    SessionOptions so;
    ASSERT_STATUS_OK(so.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
    test.Config(so)
        .ConfigEp(DefaultWebGpuExecutionProvider())
        .RunWithConfig();
  }
}
#endif

}  // namespace test
}  // namespace onnxruntime
