// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <algorithm>
#include <array>
#include <filesystem>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include <gtest/gtest.h>

#include "core/session/onnxruntime_cxx_api.h"
#include "core/session/onnxruntime_session_options_config_keys.h"

#include "core/graph/constants.h"
#include "test/util/include/api_asserts.h"
#include "test/util/include/file_util.h"

extern std::unique_ptr<Ort::Env> ort_env;

namespace onnxruntime {
namespace test {

// Requires path-based registration, so static-plugin builds, which link the EP into ORT, are excluded.
#if defined(USE_WEBGPU) && defined(ORT_USE_EP_API_ADAPTERS) && !defined(ORT_WEBGPU_STATIC_PLUGIN)

namespace {

constexpr const char* kFirstRegistrationName = "webgpu_ep_library_first";
constexpr const char* kSecondRegistrationName = "webgpu_ep_library_second";

std::vector<const OrtEpDevice*> GetWebGpuEpDevices() {
  std::vector<const OrtEpDevice*> webgpu_devices;
  for (const auto& ep_device : ort_env->GetEpDevices()) {
    if (std::string_view{ep_device.EpName()} == kWebGpuExecutionProvider) {
      webgpu_devices.push_back(ep_device);
    }
  }
  return webgpu_devices;
}

// Runs mul_1.onnx (Y = X * [1, 2, 3, 4, 5, 6]) with X = [1, 2, 3, 4, 5, 6].
void RunMul1(Ort::Session& session) {
  std::array<int64_t, 2> shape{3, 2};
  std::array<float, 6> input{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
  Ort::MemoryInfo cpu_mem_info = Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeCPU);
  Ort::Value x = Ort::Value::CreateTensor<float>(cpu_mem_info, input.data(), input.size(), shape.data(), shape.size());

  const char* input_names[] = {"X"};
  const char* output_names[] = {"Y"};
  std::vector<Ort::Value> outputs = session.Run(Ort::RunOptions{}, input_names, &x, 1, output_names, 1);
  ASSERT_EQ(outputs.size(), 1u);

  const float* y = outputs[0].GetTensorData<float>();
  for (size_t i = 0; i < input.size(); ++i) {
    EXPECT_FLOAT_EQ(y[i], input[i] * input[i]) << "Mismatch at index " << i;
  }
}

}  // namespace

// An application and a library it uses may each register the same WebGPU plugin EP library path under different
// registration names. The registrations share the loaded module's global state, so unregistering one must not tear
// down state that sessions created through the other registration still use.
TEST(PluginEpLifetime, WebGpuLibraryRegisteredTwice) {
  const OrtApi& c_api = Ort::GetApi();
  const std::filesystem::path ep_lib_path = GetSharedLibraryFileName(ORT_TSTR("onnxruntime_providers_webgpu"));

  struct Registrations {
    const OrtApi& c_api;
    bool first = false;
    bool second = false;
    ~Registrations() {
      if (second) {
        Ort::Status ignored{c_api.UnregisterExecutionProviderLibrary(*ort_env, kSecondRegistrationName)};
      }
      if (first) {
        Ort::Status ignored{c_api.UnregisterExecutionProviderLibrary(*ort_env, kFirstRegistrationName)};
      }
    }
  } registrations{c_api};

  ASSERT_ORTSTATUS_OK(c_api.RegisterExecutionProviderLibrary(*ort_env, kFirstRegistrationName, ep_lib_path.c_str()));
  registrations.first = true;
  const std::vector<const OrtEpDevice*> first_devices = GetWebGpuEpDevices();
  ASSERT_FALSE(first_devices.empty()) << "Expected the WebGPU plugin EP to provide an OrtEpDevice.";

  ASSERT_ORTSTATUS_OK(c_api.RegisterExecutionProviderLibrary(*ort_env, kSecondRegistrationName, ep_lib_path.c_str()));
  registrations.second = true;
  const std::vector<const OrtEpDevice*> all_devices = GetWebGpuEpDevices();
  auto second_device_it = std::find_if(all_devices.begin(), all_devices.end(), [&](const OrtEpDevice* device) {
    return std::find(first_devices.begin(), first_devices.end(), device) == first_devices.end();
  });
  ASSERT_NE(second_device_it, all_devices.end()) << "Expected an OrtEpDevice from the second registration.";
  Ort::ConstEpDevice second_device{*second_device_it};

  {
    Ort::SessionOptions session_options;
    // Without CPU fallback, session creation fails unless the WebGPU EP takes the whole model.
    session_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1");
    session_options.AppendExecutionProvider_V2(*ort_env, {second_device}, std::unordered_map<std::string, std::string>{});
    Ort::Session session(*ort_env, ORT_TSTR("testdata/mul_1.onnx"), session_options);
    ASSERT_NO_FATAL_FAILURE(RunMul1(session));

    // Unregister the first registration while a session from the second registration is still alive.
    ASSERT_ORTSTATUS_OK(c_api.UnregisterExecutionProviderLibrary(*ort_env, kFirstRegistrationName));
    registrations.first = false;

    ASSERT_NO_FATAL_FAILURE(RunMul1(session));

    // The env-level shared allocator, created from the first registration, must be recreated from the second.
    Ort::ConstMemoryInfo device_memory_info = second_device.GetMemoryInfo(OrtDeviceMemoryType_DEFAULT);
    ASSERT_NE(device_memory_info, nullptr);
    auto shared_allocator = ort_env->GetSharedAllocator(device_memory_info);
    ASSERT_NE(shared_allocator, nullptr);
    std::array<int64_t, 2> shape{3, 2};
    Ort::Value device_tensor = Ort::Value::CreateTensor<float>(shared_allocator, shape.data(), shape.size());
    ASSERT_TRUE(device_tensor.IsTensor());
  }

  {
    // A new session through the remaining registration must also work.
    Ort::SessionOptions session_options;
    session_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1");
    session_options.AppendExecutionProvider_V2(*ort_env, {second_device}, std::unordered_map<std::string, std::string>{});
    Ort::Session session(*ort_env, ORT_TSTR("testdata/mul_1.onnx"), session_options);
    ASSERT_NO_FATAL_FAILURE(RunMul1(session));
  }

  ASSERT_ORTSTATUS_OK(c_api.UnregisterExecutionProviderLibrary(*ort_env, kSecondRegistrationName));
  registrations.second = false;
}

#endif  // defined(USE_WEBGPU) && defined(ORT_USE_EP_API_ADAPTERS) && !defined(ORT_WEBGPU_STATIC_PLUGIN)

}  // namespace test
}  // namespace onnxruntime
