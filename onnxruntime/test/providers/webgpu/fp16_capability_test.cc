// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "gtest/gtest.h"
#include "gtest/gtest-spi.h"

#include "core/session/onnxruntime_session_options_config_keys.h"
#include "default_providers.h"
#include "test/providers/provider_test_utils.h"

#if defined(USE_WEBGPU) && !defined(__wasm__) && !defined(ORT_USE_EP_API_ADAPTERS) && !defined(USE_EXTERNAL_DAWN)
#include "core/providers/webgpu/webgpu_context.h"
#include "core/providers/webgpu/webgpu_provider_options.h"
#include "test/providers/webgpu/graph_capture_test_utils.h"

namespace onnxruntime {
namespace test {
namespace {

class WebGpuFp16CapabilityTest : public testing::Test {
 protected:
  void SetUp() override {
    auto bootstrap = DefaultWebGpuExecutionProvider();
    if (!bootstrap) {
      GTEST_SKIP() << "WebGPU execution provider is not available.";
    }
    instance_ = webgpu::WebGpuContextFactory::GetContext(bootstrap->GetDeviceId()).Instance();
    bootstrap.reset();

    wgpu::RequestAdapterOptions adapter_options;
    adapter_options.backendType = static_cast<wgpu::BackendType>(webgpu::WebGpuContextConfig{}.backend_type);
    wgpu::Adapter adapter;
    std::string error;
    auto adapter_request = instance_.RequestAdapter(
        &adapter_options, wgpu::CallbackMode::WaitAnyOnly,
        [&](wgpu::RequestAdapterStatus status, wgpu::Adapter result, wgpu::StringView message) noexcept {
          if (status == wgpu::RequestAdapterStatus::Success) adapter = std::move(result);
          error = std::string(message);
        });
    ASSERT_EQ(instance_.WaitAny(adapter_request, UINT64_MAX), wgpu::WaitStatus::Success);
    ASSERT_NE(adapter, nullptr) << error;

    // Request ORT's required native synchronization feature, leaving ShaderF16 disabled.
    const wgpu::FeatureName required_feature = wgpu::FeatureName::ImplicitDeviceSynchronization;
    wgpu::DeviceDescriptor device_desc;
    device_desc.requiredFeatureCount = 1;
    device_desc.requiredFeatures = &required_feature;
    auto device_request = adapter.RequestDevice(
        &device_desc, wgpu::CallbackMode::WaitAnyOnly,
        [&](wgpu::RequestDeviceStatus status, wgpu::Device result, wgpu::StringView message) noexcept {
          if (status == wgpu::RequestDeviceStatus::Success) device_ = std::move(result);
          error = std::string(message);
        });
    ASSERT_EQ(instance_.WaitAny(device_request, UINT64_MAX), wgpu::WaitStatus::Success);
    ASSERT_NE(device_, nullptr) << error;
    ASSERT_FALSE(device_.HasFeature(wgpu::FeatureName::ShaderF16));

    ASSERT_STATUS_OK(options_.AddConfigEntry(webgpu::options::kDeviceId, "1"));
    ASSERT_STATUS_OK(options_.AddConfigEntry(webgpu::options::kWebGpuInstance,
                                             std::to_string(reinterpret_cast<uintptr_t>(instance_.Get())).c_str()));
    ASSERT_STATUS_OK(options_.AddConfigEntry(webgpu::options::kWebGpuDevice,
                                             std::to_string(reinterpret_cast<uintptr_t>(device_.Get())).c_str()));
    ep_ = CreateEp();
    ASSERT_NE(ep_, nullptr);
    ASSERT_FALSE(webgpu::WebGpuContextFactory::GetContext(ep_->GetDeviceId())
                     .DeviceHasFeature(wgpu::FeatureName::ShaderF16));
  }

  static void AddReluData(OpTester& test) {
    test.AddInput<MLFloat16>("X", {2}, {MLFloat16(-1.0f), MLFloat16(2.0f)});
    test.AddOutput<MLFloat16>("Y", {2}, {MLFloat16(0.0f), MLFloat16(2.0f)});
  }

  std::unique_ptr<IExecutionProvider> CreateEp(bool enable_graph_capture = false) const {
    ConfigOptions opts = options_;
    if (enable_graph_capture) {
      ORT_THROW_IF_ERROR(opts.AddConfigEntry(webgpu::options::kEnableGraphCapture,
                                             webgpu::options::kEnableGraphCapture_ON));
    }
    return WebGpuExecutionProviderWithOptions(opts);
  }

  void ExpectSkip(OpTester& test) {
    testing::TestPartResultArray results;
    {
      testing::ScopedFakeTestPartResultReporter reporter(
          testing::ScopedFakeTestPartResultReporter::INTERCEPT_ONLY_CURRENT_THREAD, &results);
      test.ConfigEp(CreateEp()).RunWithConfig();
    }
    ASSERT_EQ(results.size(), 1);
    EXPECT_TRUE(results.GetTestPartResult(0).skipped()) << results.GetTestPartResult(0).message();
  }

 private:
  ConfigOptions options_;
  wgpu::Instance instance_;
  wgpu::Device device_;
  // Retains WebGPU context 1 across CreateEp() calls and releases it before device_/instance_
  // during fixture teardown (reverse member destruction order).
  std::unique_ptr<IExecutionProvider> ep_;
};

class WebGpuFp16ModelBuilder final : public OpTester {
 public:
  using OpTester::OpTester;
  ORT_DISALLOW_COPY_ASSIGNMENT_AND_MOVE(WebGpuFp16ModelBuilder);

  void MarkExecuted() { SetTestFunctionCalled(); }
};

// Runs a real InferenceSession (bypassing BaseTester's ShaderF16-to-skip handling) and checks
// the output type, shape, values and CPU allocation. Capable-device runs disable CPU fallback.
void RunFp16PadAndVerify(int opset,
                         std::unique_ptr<IExecutionProvider> ep,
                         bool expect_webgpu) {
  WebGpuFp16ModelBuilder test("Pad", opset);
  test.MarkExecuted();
  test.AddInput<MLFloat16>("X", {2}, {MLFloat16(1.0f), MLFloat16(2.0f)});
  test.AddInput<int64_t>("pads", {2}, {1, 1}, true);
  test.AddOutput<MLFloat16>("Y", {4},
                            {MLFloat16(0.0f), MLFloat16(1.0f), MLFloat16(2.0f), MLFloat16(0.0f)});

  auto& model = test.BuildModel();
  const auto resolve_status = model.MainGraph().Resolve();
  ASSERT_TRUE(resolve_status.IsOK()) << resolve_status.ErrorMessage();
  const std::string serialized = model.ToProto().SerializeAsString();

  SessionOptions options;
  options.graph_optimization_level = TransformerLevel::Default;
  if (expect_webgpu) {
    const auto config_status =
        options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1");
    ASSERT_TRUE(config_status.IsOK()) << config_status.ErrorMessage();
  }

  InferenceSession session(options, GetEnvironment());
  const auto register_status = session.RegisterExecutionProvider(std::move(ep));
  ASSERT_TRUE(register_status.IsOK()) << register_status.ErrorMessage();
  const auto load_status = session.Load(serialized.data(), static_cast<int>(serialized.size()));
  ASSERT_TRUE(load_status.IsOK()) << load_status.ErrorMessage();
  const auto init_status = session.Initialize();
  // Do not use ASSERT_STATUS_OK here: the FP16 test helper converts a ShaderF16
  // error into a skip, which would hide a regression in this fallback test.
  ASSERT_TRUE(init_status.IsOK()) << init_status.ErrorMessage();

  OrtValue input;
  Tensor::InitOrtValue(DataTypeImpl::GetType<MLFloat16>(), TensorShape{2},
                       std::make_shared<CPUAllocator>(), input);
  auto* input_values = input.GetMutable<Tensor>()->MutableData<MLFloat16>();
  input_values[0] = MLFloat16(1.0f);
  input_values[1] = MLFloat16(2.0f);

  std::vector<OrtValue> outputs;
  const auto run_status = session.Run(RunOptions{}, std::vector<std::string>{"X"},
                                      std::vector<OrtValue>{input}, std::vector<std::string>{"Y"}, &outputs);
  ASSERT_TRUE(run_status.IsOK()) << run_status.ErrorMessage();
  ASSERT_EQ(outputs.size(), 1u);
  const auto& output = outputs[0].Get<Tensor>();
  EXPECT_EQ(output.DataType(), DataTypeImpl::GetType<MLFloat16>());
  ASSERT_EQ(output.Shape().NumDimensions(), 1);
  EXPECT_EQ(output.Shape()[0], 4);
  constexpr float expected[] = {0.0f, 1.0f, 2.0f, 0.0f};
  const auto* actual = output.Data<MLFloat16>();
  for (size_t i = 0; i < std::size(expected); ++i) {
    EXPECT_FLOAT_EQ(actual[i].ToFloat(), expected[i]) << "element " << i;
  }
  if (!expect_webgpu) {
    EXPECT_EQ(output.Location().device.Type(), OrtDevice::CPU);
  }
}

TEST_F(WebGpuFp16CapabilityTest, PadFallsBackToCpuForFp16Opset24And25WithoutShaderF16) {
  for (int opset : {24, 25}) {
    SCOPED_TRACE(::testing::Message() << "opset=" << opset);
    RunFp16PadAndVerify(opset, CreateEp(), /*expect_webgpu=*/false);
  }
}

TEST(WebGpuFp16PadCapabilityTest, UsesWebGpuForFp16PadWhenShaderF16Supported) {
  auto bootstrap = DefaultWebGpuExecutionProvider();
  if (!bootstrap) {
    GTEST_SKIP() << "WebGPU execution provider is not available.";
  }
  const int device_id = bootstrap->GetDeviceId();
  const bool has_shader_f16 = webgpu::WebGpuContextFactory::GetContext(device_id)
                                  .DeviceHasFeature(wgpu::FeatureName::ShaderF16);
  bootstrap.reset();
  if (!has_shader_f16) {
    GTEST_SKIP() << "WebGPU adapter does not support ShaderF16.";
  }
  for (int opset : {24, 25}) {
    SCOPED_TRACE(::testing::Message() << "opset=" << opset);
    RunFp16PadAndVerify(opset, DefaultWebGpuExecutionProvider(), /*expect_webgpu=*/true);
  }
}

TEST_F(WebGpuFp16CapabilityTest, SkipsUnsupportedExecution) {
  OpTester test("Relu", 14);
  AddReluData(test);
  ExpectSkip(test);
}

TEST_F(WebGpuFp16CapabilityTest, SkipsUnsupportedPrepacking) {
  OpTester test("Conv", 11);
  test.AddInput<MLFloat16>("X", {1, 1, 3, 3}, std::vector<MLFloat16>(9, MLFloat16(1.0f)));
  test.AddInput<MLFloat16>("W", {1, 1, 2, 2}, std::vector<MLFloat16>(4, MLFloat16(1.0f)), true);
  test.AddOutput<MLFloat16>("Y", {1, 1, 2, 2}, std::vector<MLFloat16>(4, MLFloat16(4.0f)));
  ExpectSkip(test);
}

TEST_F(WebGpuFp16CapabilityTest, SkipsUnsupportedGraphCaptureExecution) {
  WebGpuGraphCaptureTester test("Relu", 14);
  AddReluData(test);
  SessionOptions session_options;
  ASSERT_STATUS_OK(session_options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
  const std::vector<MLFloat16> expected{MLFloat16(0.0f), MLFloat16(2.0f)};
  testing::TestPartResultArray results;
  {
    testing::ScopedFakeTestPartResultReporter reporter(
        testing::ScopedFakeTestPartResultReporter::INTERCEPT_ONLY_CURRENT_THREAD, &results);
    test.RunWithBoundCapture<MLFloat16>(CreateEp(/*enable_graph_capture=*/true), session_options, TensorShape{2},
                                        expected);
  }
  ASSERT_EQ(results.size(), 1);
  EXPECT_TRUE(results.GetTestPartResult(0).skipped()) << results.GetTestPartResult(0).message();
}

#if GTEST_HAS_EXCEPTIONS && !defined(ORT_NO_EXCEPTIONS)
TEST_F(WebGpuFp16CapabilityTest, UnwindsCallerAssertionsAfterSkip) {
  // Verify both BaseTester::RunWithConfig and ASSERT_STATUS_OK emit the shared ShaderF16 skip
  // result and that WebGpuFp16SkipUnwindListener throws AssertionException to unwind nested
  // caller frames, while keeping this regression test itself PASS (not SKIPPED) on every GPU.
  auto check_unwinds = [](auto&& fn) {
    testing::TestPartResultArray results;
    {
      testing::ScopedFakeTestPartResultReporter reporter(
          testing::ScopedFakeTestPartResultReporter::INTERCEPT_ONLY_CURRENT_THREAD, &results);
      fn();
    }
    ASSERT_EQ(results.size(), 1);
    const auto& part = results.GetTestPartResult(0);
    EXPECT_TRUE(part.skipped()) << part.message();
    WebGpuFp16SkipUnwindListener listener;
    EXPECT_THROW(listener.OnTestPartResult(part), testing::AssertionException);
  };

  check_unwinds([&]() {
    OpTester test("Relu", 14);
    AddReluData(test);
    test.ConfigEp(CreateEp()).RunWithConfig();
  });

  check_unwinds([&]() {
    auto nested = []() {
      ASSERT_STATUS_OK(ORT_MAKE_STATUS(ONNXRUNTIME, FAIL,
                                       "Program Relu requires f16 but the device does not support it."));
    };
    nested();
  });
}

TEST_F(WebGpuFp16CapabilityTest, ExpectStatusOkDoesNotThrowOnFp16Error) {
  // EXPECT_STATUS_OK must stay non-fatal and non-throwing (safe inside destructors / gsl::finally).
  testing::TestPartResultArray results;
  bool continued = false;
  {
    testing::ScopedFakeTestPartResultReporter reporter(
        testing::ScopedFakeTestPartResultReporter::INTERCEPT_ONLY_CURRENT_THREAD, &results);
    EXPECT_NO_THROW({
      EXPECT_STATUS_OK(ORT_MAKE_STATUS(ONNXRUNTIME, FAIL,
                                       "Program Relu requires f16 but the device does not support it."));
      continued = true;
    });
  }
  EXPECT_TRUE(continued);
  ASSERT_EQ(results.size(), 1);
  EXPECT_TRUE(results.GetTestPartResult(0).nonfatally_failed());
  EXPECT_NO_THROW(WebGpuFp16SkipUnwindListener{}.OnTestPartResult(results.GetTestPartResult(0)));
}
#endif

TEST_F(WebGpuFp16CapabilityTest, SkipsExpectedFailureWithDifferentExpectedError) {
  OpTester test("Relu", 14);
  AddReluData(test);
  testing::TestPartResultArray results;
  {
    testing::ScopedFakeTestPartResultReporter reporter(
        testing::ScopedFakeTestPartResultReporter::INTERCEPT_ONLY_CURRENT_THREAD, &results);
    test.Config(OpTester::ExpectResult::kExpectFailure, "some unrelated validation error")
        .ConfigEp(CreateEp())
        .RunWithConfig();
  }
  ASSERT_EQ(results.size(), 1);
  EXPECT_TRUE(results.GetTestPartResult(0).skipped()) << results.GetTestPartResult(0).message();
}

TEST_F(WebGpuFp16CapabilityTest, PreservesExpectedFailure) {
  OpTester test("Relu", 14);
  AddReluData(test);
  testing::TestPartResultArray results;
  {
    testing::ScopedFakeTestPartResultReporter reporter(
        testing::ScopedFakeTestPartResultReporter::INTERCEPT_ONLY_CURRENT_THREAD, &results);
    test.Config(OpTester::ExpectResult::kExpectFailure, "requires f16 but the device does not support it.")
        .ConfigEp(CreateEp())
        .RunWithConfig();
  }
  ASSERT_EQ(results.size(), 0) << results.GetTestPartResult(0).message();
}

TEST_F(WebGpuFp16CapabilityTest, PreservesOtherProviderCoverageWhenWebGpuSkips) {
  // Deterministically inject the fixture's no-ShaderF16 WebGPU EP into BaseTester's independent
  // multi-EP loop (which runs CPU before WebGPU) and verify:
  // 1) CPU executes, WebGPU hits the ShaderF16 capability skip cleanly without failing or
  //    skipping the overall test, and GetFetches() preserves CPU's valid outputs instead of
  //    being cleared by the skipped WebGPU attempt.
  // 2) A combined WebGPU (no-ShaderF16) + CPU session skips cleanly rather than failing when
  //    WebGPU claims the FP16 node and hits the ShaderF16 capability error.
  {
    bool cpu_ran = false;
    bool webgpu_factory_called = false;
    OpTester test("Cast", 13);
    test.AddAttribute("to", static_cast<int64_t>(ONNX_NAMESPACE::TensorProto_DataType_FLOAT));
    test.AddInput<MLFloat16>("input", {2}, {MLFloat16(-1.0f), MLFloat16(2.0f)});
    test.AddOutput<float>("output", {2}, {-1.0f, 2.0f});
    test.SetCustomOutputVerifier([&](const std::vector<OrtValue>& fetches, const std::string& provider) {
      EXPECT_NE(provider, kWebGpuExecutionProvider);
      cpu_ran |= provider == kCpuExecutionProvider;
      ASSERT_EQ(fetches.size(), 1u);
      const auto& output = fetches[0].Get<Tensor>();
      ASSERT_EQ(output.Shape().Size(), 2);
      EXPECT_EQ(output.Data<float>()[0], -1.0f);
      EXPECT_EQ(output.Data<float>()[1], 2.0f);
    });
    test.ConfigWebGpuEpFactoryForTest([&]() {
      webgpu_factory_called = true;
      return CreateEp();
    });

    testing::TestPartResultArray results;
    {
      testing::ScopedFakeTestPartResultReporter reporter(
          testing::ScopedFakeTestPartResultReporter::INTERCEPT_ONLY_CURRENT_THREAD, &results);
      test.RunWithConfig();
    }
    ASSERT_EQ(results.size(), 0) << results.GetTestPartResult(0).message();
    EXPECT_TRUE(cpu_ran);
    EXPECT_TRUE(webgpu_factory_called);
    const auto fetches = test.GetFetches();
    ASSERT_EQ(fetches.size(), 1u);
    const auto& output = fetches[0].Get<Tensor>();
    ASSERT_EQ(output.Shape().Size(), 2);
    EXPECT_EQ(output.Data<float>()[0], -1.0f);
    EXPECT_EQ(output.Data<float>()[1], 2.0f);
  }

  // Combined WebGPU (no-ShaderF16) + CPU session skips cleanly rather than failing when WebGPU
  // claims the FP16 node and hits the ShaderF16 capability error.
  {
    OpTester test("Cast", 13);
    test.AddAttribute("to", static_cast<int64_t>(ONNX_NAMESPACE::TensorProto_DataType_FLOAT));
    test.AddInput<MLFloat16>("input", {2}, {MLFloat16(-1.0f), MLFloat16(2.0f)});
    test.AddOutput<float>("output", {2}, {-1.0f, 2.0f});
    std::vector<std::unique_ptr<IExecutionProvider>> eps;
    eps.push_back(CreateEp());
    eps.push_back(DefaultCpuExecutionProvider());
    testing::TestPartResultArray results;
    {
      testing::ScopedFakeTestPartResultReporter reporter(
          testing::ScopedFakeTestPartResultReporter::INTERCEPT_ONLY_CURRENT_THREAD, &results);
      test.ConfigEps(std::move(eps)).RunWithConfig();
    }
    ASSERT_EQ(results.size(), 1);
    EXPECT_TRUE(results.GetTestPartResult(0).skipped()) << results.GetTestPartResult(0).message();
  }
}

TEST_F(WebGpuFp16CapabilityTest, PreservesOtherFailures) {
  OpTester test("Conv", 11);
  test.AddAttribute("group", int64_t{2});
  test.AddInput<float>("X", {1, 2, 1, 1, 1}, {1.0f, 1.0f});
  test.AddInput<float>("W", {2, 1, 1, 1, 1}, {1.0f, 1.0f});
  test.AddOutput<float>("Y", {1, 2, 1, 1, 1}, {1.0f, 1.0f});
  testing::TestPartResultArray results;
  {
    testing::ScopedFakeTestPartResultReporter reporter(
        testing::ScopedFakeTestPartResultReporter::INTERCEPT_ONLY_CURRENT_THREAD, &results);
    test.ConfigEp(CreateEp()).RunWithConfig();
  }
  ASSERT_EQ(results.size(), 1);
  EXPECT_TRUE(results.GetTestPartResult(0).fatally_failed());
}

}  // namespace
}  // namespace test
}  // namespace onnxruntime
#endif  // defined(USE_WEBGPU) && !defined(__wasm__) && !defined(ORT_USE_EP_API_ADAPTERS) && !defined(USE_EXTERNAL_DAWN)
