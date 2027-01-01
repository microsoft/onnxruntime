// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "gtest/gtest.h"
#include "test/providers/provider_test_utils.h"
#include "test/util/include/default_providers.h"

#ifdef USE_WEBGPU
#include "core/session/onnxruntime_session_options_config_keys.h"
#include "core/providers/webgpu/webgpu_provider_options.h"
#endif

namespace onnxruntime {
namespace test {

#ifdef USE_WEBGPU
TEST(ConcatOpTest, Concat1D_int32_4inputs) {
  OpTester test("Concat");
  test.AddAttribute("axis", int64_t{0});

  test.AddInput<int32_t>("input1", {1}, {1});
  test.AddInput<int32_t>("input2", {2}, {2, 3});
  test.AddInput<int32_t>("input3", {4}, {4, 5, 6, 7});
  test.AddInput<int32_t>("input4", {2}, {8, 9});
  test.AddOutput<int32_t>("concat_result", {9}, {1, 2, 3, 4, 5, 6, 7, 8, 9});
  test.Run();
}

TEST(ConcatOpTest, Concat1D_exceed_maxStorageBuffersPerShaderStage) {
  // maxStorageBuffersPerShaderStage==8
  OpTester test("Concat");
  test.AddAttribute("axis", int64_t{0});

  test.AddInput<int32_t>("input1", {1}, {1});
  test.AddInput<int32_t>("input2", {1}, {2});
  test.AddInput<int32_t>("input3", {1}, {3});
  test.AddInput<int32_t>("input4", {1}, {4});
  test.AddInput<int32_t>("input5", {1}, {5});
  test.AddInput<int32_t>("input6", {1}, {6});
  test.AddInput<int32_t>("input7", {1}, {7});
  test.AddInput<int32_t>("input8", {1}, {8});
  test.AddInput<int32_t>("input9", {1}, {9});
  test.AddOutput<int32_t>("concat_result", {9}, {1, 2, 3, 4, 5, 6, 7, 8, 9});
  test.Run();
}

TEST(ConcatOpTest, Concat2D_exceed_maxStorageBuffersPerShaderStage_axis0) {
  // maxStorageBuffersPerShaderStage==8
  OpTester test("Concat");
  test.AddAttribute("axis", int64_t{0});

  test.AddInput<int32_t>("input1", {1, 2}, {1, 2});
  test.AddInput<int32_t>("input2", {1, 2}, {3, 4});
  test.AddInput<int32_t>("input3", {1, 2}, {5, 6});
  test.AddInput<int32_t>("input4", {1, 2}, {7, 8});
  test.AddInput<int32_t>("input5", {1, 2}, {9, 10});
  test.AddInput<int32_t>("input6", {1, 2}, {11, 12});
  test.AddInput<int32_t>("input7", {1, 2}, {13, 14});
  test.AddInput<int32_t>("input8", {1, 2}, {15, 16});
  test.AddInput<int32_t>("input9", {1, 2}, {17, 18});
  test.AddOutput<int32_t>("concat_result", {9, 2}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18});
  test.Run();
}

TEST(ConcatOpTest, Concat2D_exceed_maxStorageBuffersPerShaderStage_axis1) {
  // maxStorageBuffersPerShaderStage==8
  OpTester test("Concat");
  test.AddAttribute("axis", int64_t{1});

  test.AddInput<int32_t>("input1", {1, 2}, {1, 2});
  test.AddInput<int32_t>("input2", {1, 2}, {3, 4});
  test.AddInput<int32_t>("input3", {1, 2}, {5, 6});
  test.AddInput<int32_t>("input4", {1, 2}, {7, 8});
  test.AddInput<int32_t>("input5", {1, 2}, {9, 10});
  test.AddInput<int32_t>("input6", {1, 2}, {11, 12});
  test.AddInput<int32_t>("input7", {1, 2}, {13, 14});
  test.AddInput<int32_t>("input8", {1, 2}, {15, 16});
  test.AddInput<int32_t>("input9", {1, 2}, {17, 18});
  test.AddOutput<int32_t>("concat_result", {1, 18}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18});
  test.Run();
}

TEST(ConcatOpTest, Concat3D_exceed_maxStorageBuffersPerShaderStage) {
  // maxStorageBuffersPerShaderStage==8
  OpTester test("Concat");
  test.AddAttribute("axis", int64_t{1});

  test.AddInput<int32_t>("input1", {2, 1, 1}, {1, 2});
  test.AddInput<int32_t>("input2", {2, 1, 1}, {3, 4});
  test.AddInput<int32_t>("input3", {2, 1, 1}, {5, 6});
  test.AddInput<int32_t>("input4", {2, 1, 1}, {7, 8});
  test.AddInput<int32_t>("input5", {2, 1, 1}, {9, 10});
  test.AddInput<int32_t>("input6", {2, 1, 1}, {11, 12});
  test.AddInput<int32_t>("input7", {2, 1, 1}, {13, 14});
  test.AddInput<int32_t>("input8", {2, 1, 1}, {15, 16});
  test.AddInput<int32_t>("input9", {2, 1, 1}, {17, 18});
  test.AddOutput<int32_t>("concat_result", {2, 9, 1}, {// batch 0
                                                       1, 3, 5, 7, 9, 11, 13, 15, 17,
                                                       // batch 1
                                                       2, 4, 6, 8, 10, 12, 14, 16, 18});
  test.Run();
}

TEST(ConcatOpTest, Concat3D_exceed_maxStorageBuffersPerShaderStage_mixed_sizes) {
  // maxStorageBuffersPerShaderStage==8
  OpTester test("Concat");
  test.AddAttribute("axis", int64_t{1});

  test.AddInput<int32_t>("input1", {2, 1, 1}, {1, 2});
  test.AddInput<int32_t>("input2", {2, 3, 1}, {3, 4, 5, 6, 7, 8});
  test.AddInput<int32_t>("input3", {2, 2, 1}, {9, 10, 11, 12});
  test.AddInput<int32_t>("input4", {2, 1, 1}, {13, 14});
  test.AddOutput<int32_t>("concat_result", {2, 7, 1}, {// batch 0
                                                       1, 3, 4, 5, 9, 10, 13,
                                                       // batch 1
                                                       2, 6, 7, 8, 11, 12, 14});
  test.Run();
}

TEST(ConcatOpTest, Concat_int64_webgpu) {
  // int64 support on the WebGPU EP is gated behind the enableInt64 provider option.
  ConfigOptions provider_options{};
  ASSERT_STATUS_OK(provider_options.AddConfigEntry(webgpu::options::kEnableInt64, "1"));
  auto provider = WebGpuExecutionProviderWithOptions(provider_options);
  if (provider == nullptr) {
    GTEST_SKIP() << "WebGPU EP is not available";
  }

  OpTester test("Concat");
  test.AddAttribute("axis", int64_t{0});
  // Include values outside the int32 range (2^32, 2^33+1, a large negative, INT64_MAX) to prove
  // the full 64-bit value is preserved via a raw vec2<u32> storage copy rather than truncated to i32.
  test.AddInput<int64_t>("input1", {1, 2}, {1, 4294967296});                                        // 1, 2^32
  test.AddInput<int64_t>("input2", {2, 2}, {8589934593, -4294967297, 100, 9223372036854775807LL});  // 2^33+1, -(2^32+1), 100, INT64_MAX
  test.AddOutput<int64_t>("concat_result", {3, 2}, {1, 4294967296, 8589934593, -4294967297, 100, 9223372036854775807LL});

  // Disable CPU-EP fallback so the Concat node must run on the WebGPU kernel.
  SessionOptions so;
  ASSERT_STATUS_OK(so.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
  test.Config(so)
      .ConfigEp(std::move(provider))
      .RunWithConfig();
}

TEST(ConcatOpTest, Concat_inner_axis_int64_webgpu) {
  ConfigOptions provider_options{};
  ASSERT_STATUS_OK(provider_options.AddConfigEntry(webgpu::options::kEnableInt64, "1"));
  auto provider = WebGpuExecutionProviderWithOptions(provider_options);
  if (provider == nullptr) {
    GTEST_SKIP() << "WebGPU EP is not available";
  }

  OpTester test("Concat");
  test.AddAttribute("axis", int64_t{1});
  test.AddInput<int64_t>("input1", {2, 1}, {1, 4294967296});
  test.AddInput<int64_t>("input2", {2, 2}, {8589934593, -4294967297, 100, 9223372036854775807LL});
  test.AddOutput<int64_t>("concat_result", {2, 3},
                          {1, 8589934593, -4294967297, 4294967296, 100, 9223372036854775807LL});

  SessionOptions so;
  ASSERT_STATUS_OK(so.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
  test.Config(so)
      .ConfigEp(std::move(provider))
      .RunWithConfig();
}

static void RunBatchedConcat(const std::vector<int64_t>& widths, std::unique_ptr<IExecutionProvider> provider) {
  ASSERT_NE(provider, nullptr);
  OpTester test("Concat");
  test.AddAttribute("axis", int64_t{2});
  constexpr int32_t kRows = 6;
  std::vector<std::vector<int32_t>> inputs;
  inputs.reserve(widths.size());
  int64_t total_width = 0;
  for (int64_t i = 0; i < static_cast<int64_t>(widths.size()); ++i) {
    std::vector<int32_t> data;
    data.reserve(kRows * widths[i]);
    for (int32_t row = 0; row < kRows; ++row) {
      for (int32_t c = 0; c < widths[i]; ++c) {
        data.push_back(static_cast<int32_t>(i) * 1000 + row * 100 + c);
      }
    }
    const std::string name = "input" + std::to_string(i + 1);
    test.AddInput<int32_t>(name.c_str(), {2, 3, widths[i]}, data);
    inputs.push_back(std::move(data));
    total_width += widths[i];
  }
  std::vector<int32_t> output;
  output.reserve(kRows * total_width);
  for (int32_t row = 0; row < kRows; ++row) {
    for (size_t i = 0; i < widths.size(); ++i) {
      const auto begin = inputs[i].begin() + row * widths[i];
      output.insert(output.end(), begin, begin + widths[i]);
    }
  }
  test.AddOutput<int32_t>("concat_result", {2, 3, total_width}, output);
  SessionOptions so;
  ASSERT_STATUS_OK(so.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
  test.Config(so)
      .ConfigEp(std::move(provider))
      .RunWithConfig();
}

TEST(ConcatOpTest, Concat3D_inner_axis_exceed_maxStorageBuffersPerShaderStage_batched_rows) {
  // Force two dispatches with a nonzero group_start in the second one.
  ConfigOptions config_options;
  ASSERT_STATUS_OK(config_options.AddConfigEntry(webgpu::options::kMaxStorageBuffersPerShaderStage, "8"));
  auto provider = WebGpuExecutionProviderWithOptions(config_options);
  if (!provider) {
    GTEST_SKIP() << "WebGPU EP is not available";
  }
  RunBatchedConcat({4, 8, 4, 8, 4, 8, 4, 8, 4}, std::move(provider));
}

TEST(ConcatOpTest, SegmentedInputsAndOutput) {
  ConfigOptions options;
  ASSERT_STATUS_OK(options.AddConfigEntry(webgpu::options::kMaxStorageBuffersPerShaderStage, "8"));
  WebGpuExecutionProviderTestOptions limits{};
  limits.max_storage_buffer_binding_size = 256;
  // Keep the same context and program cache alive across sessions.
  auto context_owner = WebGpuExecutionProviderWithTestOptions(options, limits);
  if (!context_owner) {
    GTEST_SKIP() << "Artificial storage limits require the native test factory.";
  }
  // Four output segments and two segments for the first input give groups of 3, 4 and 1.
  // Only the run boundaries change. An aligned total alone cannot justify vec4.
  for (int64_t width : {4, 3, 4, 5}) {
    SCOPED_TRACE(width);
    RunBatchedConcat({12, width, 0, 8 - width, 4, 4, 4, 4, 4}, WebGpuExecutionProviderWithTestOptions(options, limits));
  }
}

TEST(ConcatOpTest, Concat3D_axis1_vec4_outer_blocks) {
  // inner_size is 2 (not a multiple of 4), but each run (2 * 2 or 4 * 2) is divisible by 4, so
  // vec4 applies to a non-innermost axis; batch 2 exercises interleaving across outer blocks.
  OpTester test("Concat");
  test.AddAttribute("axis", int64_t{1});
  std::vector<int32_t> input1{1, 2, 3, 4, 5, 6, 7, 8};
  std::vector<int32_t> input2{101, 102, 103, 104, 105, 106, 107, 108,
                              109, 110, 111, 112, 113, 114, 115, 116};
  std::vector<int32_t> output{1, 2, 3, 4, 101, 102, 103, 104, 105, 106, 107, 108,
                              5, 6, 7, 8, 109, 110, 111, 112, 113, 114, 115, 116};
  test.AddInput<int32_t>("input1", {2, 2, 2}, input1);
  test.AddInput<int32_t>("input2", {2, 4, 2}, input2);
  test.AddOutput<int32_t>("concat_result", {2, 6, 2}, output);
  test.Run();
}

TEST(ConcatOpTest, Concat4D_inner_axis_mixed_channels) {
  OpTester test("Concat");
  test.AddAttribute("axis", int64_t{3});
  std::vector<float> input1;
  std::vector<float> input2;
  std::vector<float> input3;
  std::vector<float> output;
  for (int i = 0; i < 4; ++i) {
    input1.insert(input1.end(), {1.f, 2.f, 3.f, 4.f});
    input2.insert(input2.end(), {5.f, 6.f, 7.f, 8.f, 9.f, 10.f, 11.f, 12.f});
    input3.insert(input3.end(), {13.f, 14.f, 15.f, 16.f});
    output.insert(output.end(), {1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f, 8.f, 9.f, 10.f, 11.f, 12.f,
                                 13.f, 14.f, 15.f, 16.f});
  }
  test.AddInput<float>("input1", {1, 2, 2, 4}, input1);
  test.AddInput<float>("input2", {1, 2, 2, 8}, input2);
  test.AddInput<float>("input3", {1, 2, 2, 4}, input3);
  test.AddOutput<float>("concat_result", {1, 2, 2, 16}, output);
  test.Run();
}
#endif  // USE_WEBGPU

}  // namespace test
}  // namespace onnxruntime
