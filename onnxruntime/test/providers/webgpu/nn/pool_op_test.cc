// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "gtest/gtest.h"
#include "core/providers/webgpu/nn/global_average_pool.h"
#include "core/providers/webgpu/webgpu_provider_factory_creator.h"
#include "core/session/onnxruntime_session_options_config_keys.h"
#include "test/providers/provider_test_utils.h"
#include "test/unittest_util/conversion.h"
#include "test/util/include/default_providers.h"

#if !defined(__wasm__) && !defined(ORT_USE_EP_API_ADAPTERS) && !defined(USE_EXTERNAL_DAWN)
#include "core/framework/ort_value_name_idx_map.h"
#include "core/graph/model.h"
#include "core/providers/webgpu/allocator.h"
#include "core/providers/webgpu/compute_context.h"
#include "test/test_environment.h"
#endif

namespace onnxruntime {
namespace test {

static void RunWebGpuEmptyPoolTest(const char* op_type, int opset,
                                   const std::vector<int64_t>& input_shape,
                                   const std::vector<int64_t>& kernel_shape,
                                   const std::vector<int64_t>& output_shape,
                                   bool count_include_pad = false) {
  for (bool is_nhwc : {false, true}) {
    SCOPED_TRACE(is_nhwc ? "NHWC" : "NCHW");
    auto webgpu_ep = DefaultWebGpuExecutionProvider(is_nhwc);
    if (webgpu_ep == nullptr) {
      GTEST_SKIP() << "WebGPU EP is not available in this build.";
    }

    OpTester test(op_type, opset);
    if (!kernel_shape.empty()) {
      test.AddAttribute("kernel_shape", kernel_shape);
    }
    if (count_include_pad) {
      test.AddAttribute("count_include_pad", int64_t{1});
    }
    test.AddInput<float>("X", input_shape, std::vector<float>(TensorShape(input_shape).Size(), 1.0f));
    test.AddOutput<float>("Y", output_shape, {});

    SessionOptions options;
    ASSERT_STATUS_OK(options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
    test.Config(options).ConfigEp(std::move(webgpu_ep)).RunWithConfig();
  }
}

TEST(PoolTest, AveragePool_EmptyOutput_WebGpu) {
  // Cover both serial and parallel-reduction dispatch selection, including issue #32841.
  RunWebGpuEmptyPoolTest("AveragePool", 19, {1, 6, 1, 3}, {2, 2}, {1, 6, 0, 2});
  RunWebGpuEmptyPoolTest("AveragePool", 17, {1, 6, 64, 64}, {65, 65}, {1, 6, 0, 0}, true);
}

TEST(PoolTest, MaxPool_EmptyOutput_WebGpu) {
  RunWebGpuEmptyPoolTest("MaxPool", 12, {1, 6, 1, 3}, {2, 2}, {1, 6, 0, 2});
  RunWebGpuEmptyPoolTest("MaxPool", 12, {1, 6, 64, 64}, {65, 65}, {1, 6, 0, 0});
}

TEST(PoolTest, EmptyBatch_WebGpu) {
  RunWebGpuEmptyPoolTest("AveragePool", 19, {0, 4, 3, 3}, {2, 2}, {0, 4, 2, 2});
  RunWebGpuEmptyPoolTest("MaxPool", 12, {0, 4, 3, 3}, {2, 2}, {0, 4, 2, 2});
  RunWebGpuEmptyPoolTest("GlobalAveragePool", 13, {0, 4, 3, 3}, {}, {0, 4, 1, 1});
  RunWebGpuEmptyPoolTest("GlobalMaxPool", 13, {0, 4, 3, 3}, {}, {0, 4, 1, 1});
}

TEST(PoolTest, AveragePool_19_ceil_count_include_pad_1d_WebGpu) {
  auto webgpu_ep = DefaultWebGpuExecutionProvider();
  if (webgpu_ep == nullptr) {
    GTEST_SKIP() << "WebGPU EP is not available in this build.";
  }

  OpTester test("AveragePool", 19);

  test.AddAttribute("auto_pad", "");
  test.AddAttribute("strides", std::vector<int64_t>{3});
  test.AddAttribute("pads", std::vector<int64_t>{3, 3});
  test.AddAttribute("kernel_shape", std::vector<int64_t>{7});
  test.AddAttribute("ceil_mode", (int64_t)1);
  test.AddAttribute("count_include_pad", (int64_t)1);

  std::vector<float> x_vals = {2.0903f, 4.6493f, 1.6320f, -3.2051f, 4.6975f, 4.7296f, 3.3653f, -1.5815f, -2.3832f, 0.9628f, -1.5899f, -2.6820f, 5.7529f, 7.7346f, -0.8910f, -2.0151f, 0.1313f, -0.5374f};
  std::vector<int64_t> x_dims = {1, 2, 9};
  std::vector<int64_t> expected_dims = {1, 2, 4};
  std::vector<float> expected_vals = {0.73807144f, 2.5655572f, 0.8032287f, -0.09990001f, 0.34911433f, 1.0389f, 1.4536142f, -0.40353334f};

  test.AddInput<float>("X", x_dims, x_vals);
  test.AddOutput<float>("Y", expected_dims, expected_vals);

  std::vector<std::unique_ptr<IExecutionProvider>> execution_providers;
  execution_providers.push_back(std::move(webgpu_ep));
  test.Run(OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &execution_providers);
}

// AveragePool registered on WebGPU for opsets 11-18, 19-21 and 22 (a single kernel). The opset-19
// test above exercises the 19-21 registration (and pins the count_include_pad divisor fix); the two
// tests below exercise the other two registration ranges so none is left unverified. All three use
// the same shared kernel, so these use a trivially hand-verifiable case (kernel 2, stride 2, no pad)
// and just confirm the registration for that opset resolves and runs on WebGPU.
// Window means of {1,2,3,4}: (1+2)/2=1.5, (3+4)/2=3.5.
TEST(PoolTest, AveragePool_11_1d_WebGpu) {
  auto webgpu_ep = DefaultWebGpuExecutionProvider();
  if (webgpu_ep == nullptr) {
    GTEST_SKIP() << "WebGPU EP is not available in this build.";
  }

  OpTester test("AveragePool", 11);  // exercises the 11-18 registration
  test.AddAttribute("kernel_shape", std::vector<int64_t>{2});
  test.AddAttribute("strides", std::vector<int64_t>{2});
  test.AddInput<float>("X", {1, 1, 4}, {1.0f, 2.0f, 3.0f, 4.0f});
  test.AddOutput<float>("Y", {1, 1, 2}, {1.5f, 3.5f});

  std::vector<std::unique_ptr<IExecutionProvider>> execution_providers;
  execution_providers.push_back(std::move(webgpu_ep));
  test.Run(OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &execution_providers);
}

TEST(PoolTest, AveragePool_22_1d_WebGpu) {
  auto webgpu_ep = DefaultWebGpuExecutionProvider();
  if (webgpu_ep == nullptr) {
    GTEST_SKIP() << "WebGPU EP is not available in this build.";
  }

  OpTester test("AveragePool", 22);  // exercises the opset-22 registration
  test.AddAttribute("kernel_shape", std::vector<int64_t>{2});
  test.AddAttribute("strides", std::vector<int64_t>{2});
  test.AddInput<float>("X", {1, 1, 4}, {1.0f, 2.0f, 3.0f, 4.0f});
  test.AddOutput<float>("Y", {1, 1, 2}, {1.5f, 3.5f});

  std::vector<std::unique_ptr<IExecutionProvider>> execution_providers;
  execution_providers.push_back(std::move(webgpu_ep));
  test.Run(OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &execution_providers);
}

// The WebGPU EP runs a pool as a workgroup-cooperative reduction when the serial path would not
// fill the device and the kernel window is large. Global pooling only reaches that path with a
// single output element per channel, which leaves two things unexercised: an output index taken
// from workgroup_idx, and a divisor that has to be reduced across the workgroup.
static void RunWebGpuLargeKernelPoolTest(const char* op_type, int opset, bool is_max_pool) {
  auto webgpu_ep = DefaultWebGpuExecutionProvider();
  if (webgpu_ep == nullptr) {
    GTEST_SKIP() << "WebGPU EP is not available in this build.";
  }

  // A 12x12 window with pad 2 over a 24x24 input: kernel_size 144, output_size 578.
  constexpr int64_t kChannels = 2, kSpatial = 24, kKernel = 12, kPad = 2;
  constexpr int64_t kOutSpatial = kSpatial + 2 * kPad - kKernel + 1;

  std::vector<float> x_vals(kChannels * kSpatial * kSpatial);
  for (size_t i = 0; i < x_vals.size(); ++i) {
    x_vals[i] = static_cast<float>(i) * 0.01f;
  }

  std::vector<float> expected_vals(kChannels * kOutSpatial * kOutSpatial);
  for (int64_t c = 0; c < kChannels; ++c) {
    for (int64_t oh = 0; oh < kOutSpatial; ++oh) {
      for (int64_t ow = 0; ow < kOutSpatial; ++ow) {
        float acc = is_max_pool ? std::numeric_limits<float>::lowest() : 0.0f;
        int64_t count = 0;
        for (int64_t kh = 0; kh < kKernel; ++kh) {
          for (int64_t kw = 0; kw < kKernel; ++kw) {
            const int64_t ih = oh + kh - kPad;
            const int64_t iw = ow + kw - kPad;
            if (ih < 0 || ih >= kSpatial || iw < 0 || iw >= kSpatial) {
              continue;
            }
            const float v = x_vals[static_cast<size_t>((c * kSpatial + ih) * kSpatial + iw)];
            acc = is_max_pool ? (v > acc ? v : acc) : acc + v;
            ++count;
          }
        }
        expected_vals[static_cast<size_t>((c * kOutSpatial + oh) * kOutSpatial + ow)] =
            is_max_pool ? acc : acc / static_cast<float>(count);
      }
    }
  }

  OpTester test(op_type, opset);
  test.AddAttribute("kernel_shape", std::vector<int64_t>{kKernel, kKernel});
  test.AddAttribute("pads", std::vector<int64_t>{kPad, kPad, kPad, kPad});
  test.AddInput<float>("X", {1, kChannels, kSpatial, kSpatial}, x_vals);
  test.AddOutput<float>("Y", {1, kChannels, kOutSpatial, kOutSpatial}, expected_vals,
                        /*sort_output=*/false, /*rel_error=*/1e-3f, /*abs_error=*/1e-2f);

  std::vector<std::unique_ptr<IExecutionProvider>> execution_providers;
  execution_providers.push_back(std::move(webgpu_ep));
  test.Run(OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &execution_providers);
}

TEST(PoolTest, AveragePool_LargeKernelMultiElementOutput_WebGpu) {
  RunWebGpuLargeKernelPoolTest("AveragePool", 11, /*is_max_pool=*/false);
}

TEST(PoolTest, MaxPool_LargeKernelMultiElementOutput_WebGpu) {
  RunWebGpuLargeKernelPoolTest("MaxPool", 12, /*is_max_pool=*/true);
}

namespace {

struct LpPool2dTestCase {
  const char* op_type = "LpPool";
  int opset = 18;
  int64_t p = 2;
  std::vector<int64_t> x_dims;  // NCHW
  std::vector<int64_t> kernel_shape;
  std::vector<int64_t> strides{1, 1};
  std::vector<int64_t> pads{0, 0, 0, 0};
  std::vector<int64_t> dilations{1, 1};
  float value_scale = 0.25f;
};

// y = (sum |x|^p)^(1/p) over each window, with padding contributing 0.
std::vector<float> ReferenceLpPool2d(const LpPool2dTestCase& tc, const std::vector<float>& x,
                                     const std::vector<int64_t>& kernel_shape, std::vector<int64_t>& y_dims) {
  const int64_t n = tc.x_dims[0], c = tc.x_dims[1], h = tc.x_dims[2], w = tc.x_dims[3];
  const int64_t out_h =
      (h + tc.pads[0] + tc.pads[2] - ((kernel_shape[0] - 1) * tc.dilations[0] + 1)) / tc.strides[0] + 1;
  const int64_t out_w =
      (w + tc.pads[1] + tc.pads[3] - ((kernel_shape[1] - 1) * tc.dilations[1] + 1)) / tc.strides[1] + 1;
  y_dims = {n, c, out_h, out_w};

  std::vector<float> y;
  y.reserve(static_cast<size_t>(n * c * out_h * out_w));
  for (int64_t nc = 0; nc < n * c; ++nc) {
    for (int64_t oh = 0; oh < out_h; ++oh) {
      for (int64_t ow = 0; ow < out_w; ++ow) {
        double acc = 0.0;
        for (int64_t kh = 0; kh < kernel_shape[0]; ++kh) {
          for (int64_t kw = 0; kw < kernel_shape[1]; ++kw) {
            const int64_t ih = oh * tc.strides[0] + kh * tc.dilations[0] - tc.pads[0];
            const int64_t iw = ow * tc.strides[1] + kw * tc.dilations[1] - tc.pads[1];
            if (ih < 0 || ih >= h || iw < 0 || iw >= w) {
              continue;
            }
            acc += std::pow(std::abs(static_cast<double>(x[static_cast<size_t>((nc * h + ih) * w + iw)])),
                            static_cast<double>(tc.p));
          }
        }
        y.push_back(static_cast<float>(std::pow(acc, 1.0 / static_cast<double>(tc.p))));
      }
    }
  }
  return y;
}

// The model is NCHW; with is_nhwc the layout transformer moves LpPool into the internal NHWC domain.
template <typename T>
void RunWebGpuLpPool2dTest(const LpPool2dTestCase& tc, bool is_nhwc) {
  auto webgpu_ep = DefaultWebGpuExecutionProvider(is_nhwc);
  if (webgpu_ep == nullptr) {
    GTEST_SKIP() << "WebGPU EP is not available in this build.";
  }

  constexpr bool is_fp16 = std::is_same_v<T, MLFloat16>;
  const bool is_global = std::string_view(tc.op_type) == "GlobalLpPool";
  const std::vector<int64_t> kernel_shape = is_global ? std::vector<int64_t>{tc.x_dims[2], tc.x_dims[3]}
                                                      : tc.kernel_shape;

  std::vector<float> x(static_cast<size_t>(tc.x_dims[0] * tc.x_dims[1] * tc.x_dims[2] * tc.x_dims[3]));
  for (size_t i = 0; i < x.size(); ++i) {
    // Mixed signs and some zeros so |x| matters and an all-zero window is possible with padding.
    x[i] = static_cast<float>(static_cast<int64_t>((i * 7) % 23) - 11) * tc.value_scale;
    if constexpr (is_fp16) {
      x[i] = MLFloat16(x[i]).ToFloat();
    }
  }
  std::vector<int64_t> y_dims;
  const std::vector<float> y = ReferenceLpPool2d(tc, x, kernel_shape, y_dims);

  OpTester test(tc.op_type, tc.opset);
  test.AddAttribute("p", tc.p);
  if (!is_global) {
    test.AddAttribute("kernel_shape", tc.kernel_shape);
    test.AddAttribute("strides", tc.strides);
    test.AddAttribute("pads", tc.pads);
    if (tc.opset >= 18) {
      test.AddAttribute("dilations", tc.dilations);
    }
  }
  if constexpr (is_fp16) {
    test.AddInput<MLFloat16>("X", tc.x_dims, FloatsToMLFloat16s(x));
    test.AddOutput<MLFloat16>("Y", y_dims, FloatsToMLFloat16s(y), /*sort_output=*/false,
                              /*rel_error=*/4e-3f, /*abs_error=*/1e-2f);
  } else {
    test.AddInput<float>("X", tc.x_dims, x);
    test.AddOutput<float>("Y", y_dims, y, /*sort_output=*/false, /*rel_error=*/1e-4f, /*abs_error=*/1e-4f);
  }

  // Disable CPU fallback so a missing WebGPU kernel fails instead of silently running on CPU.
  SessionOptions options;
  ASSERT_STATUS_OK(options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
  test.Config(options).ConfigEp(std::move(webgpu_ep)).RunWithConfig();
}

// Runs a case on both layouts and both float types. Four channels lets the NHWC path vectorize.
void RunWebGpuLpPool2dAllVariants(const LpPool2dTestCase& tc) {
  for (bool is_nhwc : {false, true}) {
    SCOPED_TRACE(is_nhwc ? "NHWC" : "NCHW");
    RunWebGpuLpPool2dTest<float>(tc, is_nhwc);
    RunWebGpuLpPool2dTest<MLFloat16>(tc, is_nhwc);
  }
}

}  // namespace

TEST(PoolTest, LpPool_P2_WebGpu) {
  LpPool2dTestCase tc;
  tc.x_dims = {1, 4, 5, 6};
  tc.kernel_shape = {3, 3};
  RunWebGpuLpPool2dAllVariants(tc);
}

TEST(PoolTest, LpPool_P1_StridesPads_WebGpu) {
  LpPool2dTestCase tc;
  tc.p = 1;
  tc.x_dims = {2, 4, 5, 5};
  tc.kernel_shape = {2, 3};
  tc.strides = {2, 1};
  tc.pads = {1, 0, 1, 2};
  RunWebGpuLpPool2dAllVariants(tc);
}

TEST(PoolTest, LpPool_P3_Dilations_WebGpu) {
  LpPool2dTestCase tc;
  tc.p = 3;
  tc.x_dims = {1, 4, 7, 7};
  tc.kernel_shape = {2, 2};
  tc.strides = {2, 2};
  tc.dilations = {2, 2};
  RunWebGpuLpPool2dAllVariants(tc);
}

TEST(PoolTest, LpPool_Opset11_WebGpu) {
  LpPool2dTestCase tc;
  tc.opset = 11;  // exercises the 11-17 registrations
  tc.x_dims = {1, 4, 4, 4};
  tc.kernel_shape = {2, 2};
  tc.pads = {1, 1, 1, 1};
  RunWebGpuLpPool2dAllVariants(tc);
}

TEST(PoolTest, LpPool_Opset22_WebGpu) {
  LpPool2dTestCase tc;
  tc.opset = 22;
  tc.x_dims = {1, 4, 4, 4};
  tc.kernel_shape = {2, 2};
  RunWebGpuLpPool2dAllVariants(tc);
}

TEST(PoolTest, GlobalLpPool_WebGpu) {
  LpPool2dTestCase tc;
  tc.op_type = "GlobalLpPool";
  tc.p = 3;
  tc.x_dims = {1, 4, 3, 5};
  // Opset 7 resolves to GlobalLpPool-2 (the WebGPU EP needs a model opset of at least 7); 22 to GlobalLpPool-22.
  for (int opset : {7, 22}) {
    SCOPED_TRACE(opset);
    tc.opset = opset;
    RunWebGpuLpPool2dAllVariants(tc);
  }
}

// A 12x12 window takes the workgroup-cooperative reduction path.
TEST(PoolTest, LpPool_LargeKernel_WebGpu) {
  LpPool2dTestCase tc;
  tc.x_dims = {1, 2, 24, 24};
  tc.kernel_shape = {12, 12};
  tc.pads = {2, 2, 2, 2};
  RunWebGpuLpPool2dAllVariants(tc);
}

// sum(x^2) over the window exceeds the float16 range although the result does not, so the
// accumulation must not happen in float16.
TEST(PoolTest, LpPool_Float16NoOverflow_WebGpu) {
  LpPool2dTestCase tc;
  tc.x_dims = {1, 4, 4, 4};
  tc.kernel_shape = {3, 3};
  tc.value_scale = 16.0f;  // |x| up to 176, so a window's sum of squares reaches ~1e5.
  for (bool is_nhwc : {false, true}) {
    SCOPED_TRACE(is_nhwc ? "NHWC" : "NCHW");
    RunWebGpuLpPool2dTest<MLFloat16>(tc, is_nhwc);
  }
}

// A zero batch gives an empty output, which the kernel must not dispatch: a zero-size dispatch is invalid.
TEST(PoolTest, LpPool_ZeroBatch_WebGpu) {
  LpPool2dTestCase tc;
  tc.x_dims = {0, 4, 5, 6};
  tc.kernel_shape = {3, 3};
  RunWebGpuLpPool2dTest<float>(tc, /*is_nhwc=*/false);
  RunWebGpuLpPool2dTest<MLFloat16>(tc, /*is_nhwc=*/false);
}

TEST(PoolTest, GlobalLpPool_ZeroBatch_WebGpu) {
  LpPool2dTestCase tc;
  tc.op_type = "GlobalLpPool";
  tc.x_dims = {0, 4, 5, 6};
  RunWebGpuLpPool2dTest<float>(tc, /*is_nhwc=*/false);
  RunWebGpuLpPool2dTest<MLFloat16>(tc, /*is_nhwc=*/false);
}

template <typename T>
static void RunGlobalAveragePoolReductionTest(const std::vector<int64_t>& shape, bool large_values = false,
                                              uint32_t dispatch_limit = 0) {
  ConfigOptions provider_options;
  ASSERT_STATUS_OK(provider_options.AddConfigEntry("ep.webgpuexecutionprovider.validationMode", "full"));
  ASSERT_STATUS_OK(provider_options.AddConfigEntry("ep.webgpuexecutionprovider.preferredLayout", "NHWC"));
  WebGpuExecutionProviderTestOptions test_options;
  test_options.max_compute_workgroups_per_dimension = dispatch_limit;
  auto ep = WebGpuExecutionProviderWithTestOptions(provider_options, test_options);
  if (!ep) {
    GTEST_SKIP() << "WebGPU EP is not available";
  }
#if !defined(__wasm__) && !defined(ORT_USE_EP_API_ADAPTERS) && !defined(USE_EXTERNAL_DAWN)
  if constexpr (std::is_same_v<T, MLFloat16>) {
    auto& webgpu_ep = static_cast<WebGpuExecutionProvider&>(*ep);
    auto& context = webgpu::WebGpuContextFactory::GetContext(webgpu_ep.GetDeviceId());
    if (!context.DeviceHasFeature(wgpu::FeatureName::ShaderF16)) {
      GTEST_SKIP() << "WebGPU adapter does not support shader-f16";
    }
  }
#endif
  const auto spatial = TensorShape(shape).Size() / (shape[0] * shape[1]);
  std::vector<T> input;
  input.reserve(TensorShape(shape).Size());
  for (int64_t i = 0; i < TensorShape(shape).Size(); ++i) {
    input.emplace_back(large_values ? 60000.0f : static_cast<float>(i % 31 - 15) * 0.125f);
  }
  std::vector<T> expected;
  expected.reserve(shape[0] * shape[1]);
  for (int64_t nc = 0; nc < shape[0] * shape[1]; ++nc) {
    double sum = 0;
    for (int64_t s = 0; s < spatial; ++s) {
      if constexpr (std::is_same_v<T, float>) {
        sum += input[nc * spatial + s];
      } else {
        sum += input[nc * spatial + s].ToFloat();
      }
    }
    expected.emplace_back(static_cast<float>(sum / spatial));
  }
  auto output_shape = shape;
  std::fill(output_shape.begin() + 2, output_shape.end(), 1);
  OpTester test("GlobalAveragePool", 13);
  test.AddInput<T>("X", shape, input);
  test.AddOutput<T>("Y", output_shape, expected, false, 1e-3f, 2e-6f);
  SessionOptions options;
  ASSERT_STATUS_OK(options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
  test.Config(options).ConfigEp(std::move(ep)).RunWithConfig();
}

template <typename T>
static void RunGlobalAveragePoolReductionTests() {
  // Scalar, vec2 and vec4 channels; one-pass and tiled reductions; batch and spatial tails.
  for (const auto& shape : std::vector<std::vector<int64_t>>{
           {1, 3, 9, 16}, {1, 96, 9, 16}, {1, 16, 36, 64}, {1, 16, 72, 128}, {2, 6, 47, 45}, {1, 4, 1, 1}, {2, 8, 257}, {1, 4, 3, 9, 11}, {1, 1024, 2048}}) {
    SCOPED_TRACE(TensorShape(shape).ToString());
    RunGlobalAveragePoolReductionTest<T>(shape);
  }
}

TEST(PoolTest, GlobalAveragePool_NhwcReduction_WebGpu) {
  RunGlobalAveragePoolReductionTests<float>();
}

TEST(PoolTest, GlobalAveragePool_NhwcReduction_Float16_WebGpu) {
  RunGlobalAveragePoolReductionTests<MLFloat16>();
}

TEST(PoolTest, GlobalAveragePool_NhwcReduction_Float16NoOverflow_WebGpu) {
  // The average fits in FP16 although the sum does not.
  RunGlobalAveragePoolReductionTest<MLFloat16>({1, 16, 36, 64}, true);
}

template <typename T>
static void RunGlobalAveragePoolNormalizedDispatchTest() {
  struct Case {
    std::vector<int64_t> shape;
    uint32_t limit;
  };
  // Seven one-pass workgroups become 3x3; 146 partial workgroups become 6x6x6.
  const Case cases[] = {{{1, 7, 128}, 5}, {{1, 73, 2048}, 12}};
  for (const auto& [shape, limit] : cases) {
    SCOPED_TRACE(TensorShape(shape).ToString());
    RunGlobalAveragePoolReductionTest<T>(shape, false, limit);
  }
}

TEST(PoolTest, GlobalAveragePool_NhwcReduction_NormalizedDispatch_WebGpu) {
  RunGlobalAveragePoolNormalizedDispatchTest<float>();
}

TEST(PoolTest, GlobalAveragePool_NhwcReduction_NormalizedDispatch_Float16_WebGpu) {
  RunGlobalAveragePoolNormalizedDispatchTest<MLFloat16>();
}

#if !defined(__wasm__) && !defined(ORT_USE_EP_API_ADAPTERS) && !defined(USE_EXTERNAL_DAWN)
namespace {
class GlobalAveragePoolTestKernel final : public OpKernel {
 public:
  explicit GlobalAveragePoolTestKernel(const OpKernelInfo& info) : OpKernel(info) {}
  Status Compute(OpKernelContext*) const override { return Status::OK(); }
};

class GlobalAveragePoolTestContext final : public OpKernelContext {
 public:
  GlobalAveragePoolTestContext() : OpKernelContext(nullptr, DefaultLoggingManager().DefaultLogger(), nullptr) {}
};
}  // namespace

TEST(PoolTest, GlobalAveragePool_NhwcReduction_PreservesOutputPadding_WebGpu) {
  ConfigOptions options;
  ASSERT_STATUS_OK(options.AddConfigEntry("ep.webgpuexecutionprovider.validationMode", "full"));
  WebGpuExecutionProviderTestOptions test_options;
  test_options.max_compute_workgroups_per_dimension = 5;
  auto ep = WebGpuExecutionProviderWithTestOptions(options, test_options);
  if (!ep) {
    GTEST_SKIP() << "WebGPU EP is not available";
  }
  auto& webgpu_ep = static_cast<WebGpuExecutionProvider&>(*ep);
  webgpu_ep.SetLogger(&DefaultLoggingManager().DefaultLogger());
  auto& context = webgpu::WebGpuContextFactory::GetContext(webgpu_ep.GetDeviceId());
  ASSERT_EQ(context.DeviceLimits().maxComputeWorkgroupsPerDimension, 5u);
  RecordProperty("gpu_vendor_id", static_cast<int>(context.AdapterInfo().vendorID));
  auto& recording = webgpu_ep.Recording();
  Model model("global_average_pool_padding", false, DefaultLoggingManager().DefaultLogger());
  auto& node = model.MainGraph().AddNode("unused", "Identity", "", {}, {});
  auto kernel_def = KernelDefBuilder().SetName("Identity").Provider(kWebGpuExecutionProvider).SinceVersion(1).Build();
  const std::unordered_map<int, OrtValue> initializers;
  const OrtValueNameIdxMap values;
  const DataTransferManager transfers;
  const AllocatorMap allocators;
  OpKernelInfo info(node, *kernel_def, *ep, initializers, values, transfers, allocators, options);
  GlobalAveragePoolTestKernel kernel(info);
  GlobalAveragePoolTestContext kernel_context;
  webgpu::ComputeContext compute_context(context, webgpu_ep, kernel, kernel_context);

  constexpr uint32_t channels = 7;
  constexpr uint32_t spatial = 128;
  constexpr uint32_t padded_channels = 3 * 3;
  constexpr float sentinel = -12345.0f;
  // Extra backing storage makes stray accesses observable without relying on driver OOB behavior.
  std::vector<float> input_data(2 * channels * spatial, 1.0f);
  std::vector<float> output_data(padded_channels, sentinel);
  auto create_buffer = [&](std::vector<float>& data) {
    const size_t size = data.size() * sizeof(float);
    auto buffer = wgpu::Buffer::Acquire(webgpu_ep.BufferManager().Create(
        recording, size, wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopySrc | wgpu::BufferUsage::CopyDst));
    webgpu_ep.BufferManager().Upload(recording, data.data(), buffer.Get(), size);
    return buffer;
  };
  auto input_buffer = create_buffer(input_data);
  auto output_buffer = create_buffer(output_data);
  const OrtMemoryInfo memory_info(WEBGPU_BUFFER, OrtDeviceAllocator, webgpu::WebGpuDevice(webgpu_ep.GetDeviceId()),
                                  OrtMemTypeDefault);
  Tensor input(DataTypeImpl::GetType<float>(), TensorShape{1, spatial, channels}, input_buffer.Get(), memory_info);
  Tensor output(DataTypeImpl::GetType<float>(), TensorShape{1, 1, channels}, output_buffer.Get(), memory_info);
  ASSERT_STATUS_OK(webgpu::ComputeGlobalAveragePoolNhwc(compute_context, input, output));
  ASSERT_STATUS_OK(webgpu_ep.BufferManager().Download(recording, output_buffer.Get(), output_data.data(),
                                                      output_data.size() * sizeof(float)));
  EXPECT_TRUE(std::all_of(output_data.begin(), output_data.begin() + channels, [](float v) { return v == 1.0f; }));
  EXPECT_TRUE(std::all_of(output_data.begin() + channels, output_data.end(), [](float v) { return v == sentinel; }));
}
#endif

TEST(PoolTest, GlobalAveragePool_NhwcReduction_PartitionLimits_WebGpu) {
  using webgpu::detail::GetGlobalAveragePoolPartitions;
  constexpr auto unlimited = std::numeric_limits<uint64_t>::max();
  EXPECT_EQ(GetGlobalAveragePoolPartitions(2047, 6, 2, unlimited, unlimited), 1u);
  EXPECT_EQ(GetGlobalAveragePoolPartitions(2048, 6, 2, unlimited, unlimited), 8u);
  EXPECT_EQ(GetGlobalAveragePoolPartitions(2049, 6, 2, unlimited, unlimited), 9u);
  // Eight partitions of six FP32 outputs need 192 bytes, including for FP16 inputs.
  EXPECT_EQ(GetGlobalAveragePoolPartitions(8193, 6, 2, 192, unlimited), 8u);
  EXPECT_EQ(GetGlobalAveragePoolPartitions(8193, 6, 2, 191, unlimited), 7u);
  EXPECT_EQ(GetGlobalAveragePoolPartitions(8193, 6, 2, unlimited, 192), 8u);
  EXPECT_EQ(GetGlobalAveragePoolPartitions(8193, 6, 2, unlimited, 191), 7u);
  EXPECT_EQ(GetGlobalAveragePoolPartitions(8193, 6, 2, 47, unlimited), 1u);
  EXPECT_EQ(GetGlobalAveragePoolPartitions(8193, 6, 2, unlimited, 47), 1u);
  // Preserve the fine partitioning of small Selfie Segmentation dispatches.
  EXPECT_EQ(GetGlobalAveragePoolPartitions(2304, 16, 4, unlimited, unlimited), 9u);
  EXPECT_EQ(GetGlobalAveragePoolPartitions(9216, 16, 4, unlimited, unlimited), 36u);
  // Occupancy counts packed workgroups; buffer limits count all scalar elements.
  EXPECT_EQ(GetGlobalAveragePoolPartitions(65536, 32, 4, unlimited, unlimited), 32u);
  EXPECT_EQ(GetGlobalAveragePoolPartitions(65536, 512, 4, unlimited, unlimited), 2u);
  EXPECT_EQ(GetGlobalAveragePoolPartitions(65536, 1024, 4, unlimited, unlimited), 1u);
  EXPECT_EQ(GetGlobalAveragePoolPartitions(65536, 2048, 4, unlimited, unlimited), 1u);
  EXPECT_EQ(GetGlobalAveragePoolPartitions(std::numeric_limits<uint32_t>::max(), 1, 1, unlimited, unlimited), 256u);
  EXPECT_EQ(GetGlobalAveragePoolPartitions(2048, unlimited, 1, unlimited, unlimited), 1u);
}

}  // namespace test
}  // namespace onnxruntime
