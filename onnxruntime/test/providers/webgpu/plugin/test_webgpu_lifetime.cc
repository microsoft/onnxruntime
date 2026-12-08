// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include <gsl/gsl>
#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include "core/graph/constants.h"
#include "core/session/onnxruntime_cxx_api.h"
#include "core/session/onnxruntime_session_options_config_keys.h"
#include "test/providers/webgpu/plugin/webgpu_plugin_test_utils.h"
#include "test/unittest_util/test_dynamic_plugin_ep.h"
#include "test/util/include/file_util.h"

extern std::unique_ptr<Ort::Env> ort_env;

namespace onnxruntime {
namespace test {

// A statically linked WebGPU plugin EP has no library that can be registered a second time.
#if defined(ORT_UNIT_TEST_HAS_WEBGPU_PLUGIN_EP) && !defined(ORT_UNIT_TEST_HAS_WEBGPU_STATIC_PLUGIN_EP)

namespace {

constexpr std::array<int64_t, 2> kShape{3, 2};
constexpr size_t kElements = 6;

std::vector<const OrtEpDevice*> GetWebGpuEpDevices() {
  std::vector<const OrtEpDevice*> devices;
  for (const auto& device : ort_env->GetEpDevices()) {
    if (std::string_view{device.EpName()} == kWebGpuExecutionProvider) {
      devices.push_back(device);
    }
  }
  return devices;
}

Ort::Session CreateSession(const OrtEpDevice* device) {
  Ort::SessionOptions session_options;
  session_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1");
  session_options.AppendExecutionProvider_V2(*ort_env, {Ort::ConstEpDevice{device}},
                                             std::unordered_map<std::string, std::string>{});
  return Ort::Session{*ort_env, ORT_TSTR("testdata/mul_1.onnx"), session_options};
}

// Runs the session and returns whether the output is correct.
bool RunAndCheck(Ort::Session& session, float value) {
  const auto cpu_memory_info = Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeCPU);
  std::array<float, kElements> input_data{};
  input_data.fill(value);
  auto input = Ort::Value::CreateTensor<float>(cpu_memory_info, input_data.data(), input_data.size(), kShape.data(),
                                               kShape.size());
  const std::array<const char*, 1> input_names{"X"};
  const std::array<const char*, 1> output_names{"Y"};
  auto outputs = session.Run(Ort::RunOptions{nullptr}, input_names.data(), &input, 1, output_names.data(),
                             output_names.size());
  if (outputs.size() != 1) {
    return false;
  }

  const float* output = outputs.front().GetTensorData<float>();
  for (size_t index = 0; index < kElements; ++index) {
    if (output[index] != value * static_cast<float>(index + 1)) {
      return false;
    }
  }

  return true;
}

}  // namespace

// Each registration of the WebGPU EP library gets its own factory, but all of them share process-wide state such as the
// default logger and the WebGPU contexts. Releasing one registration must not tear that state down while another
// registration, and sessions created from it, still use it.
TEST(PluginEpWebGpuLifetime, ReleasingAnotherRegistrationKeepsSessionsUsable) {
  ScopedWebGpuPluginRegistration registration(*ort_env, "webgpu_ep_lifetime_primary");
  const auto primary_devices = GetWebGpuEpDevices();
  ASSERT_FALSE(primary_devices.empty());
  auto session = CreateSession(primary_devices.front());
  ASSERT_TRUE(RunAndCheck(session, 1.0f));

  const auto library_path = GetSharedLibraryFileName(ORT_TSTR("onnxruntime_providers_webgpu"));
  constexpr const char* kSecondRegistrationName = "webgpu_ep_lifetime_secondary";
  Ort::Status registered{Ort::GetApi().RegisterExecutionProviderLibrary(*ort_env, kSecondRegistrationName,
                                                                        library_path.c_str())};
  ASSERT_TRUE(registered.IsOK()) << registered.GetErrorMessage();
  bool second_registration_released = false;
  auto unregister = gsl::finally([&]() {
    if (!second_registration_released) {
      Ort::Status status{Ort::GetApi().UnregisterExecutionProviderLibrary(*ort_env, kSecondRegistrationName)};
      EXPECT_TRUE(status.IsOK()) << status.GetErrorMessage();
    }
  });

  const OrtEpDevice* second_device = nullptr;
  for (const OrtEpDevice* device : GetWebGpuEpDevices()) {
    if (std::find(primary_devices.begin(), primary_devices.end(), device) == primary_devices.end()) {
      second_device = device;
      break;
    }
  }
  ASSERT_NE(second_device, nullptr);
  {
    auto second_session = CreateSession(second_device);
    ASSERT_TRUE(RunAndCheck(second_session, 2.0f));
  }

  Ort::Status duplicate{Ort::GetApi().RegisterExecutionProviderLibrary(*ort_env, kSecondRegistrationName,
                                                                       library_path.c_str())};
  ASSERT_FALSE(duplicate.IsOK());
  EXPECT_NE(duplicate.GetErrorMessage().find("already registered"), std::string::npos) << duplicate.GetErrorMessage();

  // Releasing a registration whose sessions are still alive permanently pins the library, so that is tested in a
  // separate process by SessionOutlivesEveryRegistration.
  Ort::Status unregistered{Ort::GetApi().UnregisterExecutionProviderLibrary(*ort_env, kSecondRegistrationName)};
  ASSERT_TRUE(unregistered.IsOK()) << unregistered.GetErrorMessage();
  second_registration_released = true;

  EXPECT_TRUE(RunAndCheck(session, 3.0f));

  auto new_session = CreateSession(primary_devices.front());
  EXPECT_TRUE(RunAndCheck(new_session, 4.0f));
}

// The C API requires a host to release the sessions that use an EP library before it unregisters the library, but hosts
// don't always do that, e.g. when a static destructor destroys the environment. Releasing a registration while a session
// created from it is alive must keep the library loaded, so that the session can still be used and released, and must
// log an error. Once no registration is left, the library must discard its messages, and it must work when it is
// registered again. This runs in a fresh process, because the library can't be unpinned, and the test infrastructure's
// registration is the only other registration of the library there.
TEST(PluginEpWebGpuLifetime, SessionOutlivesEveryRegistration) {
#if !GTEST_HAS_DEATH_TEST
  GTEST_SKIP() << "Requires death test support to run in a fresh process.";
#else
  if (dynamic_plugin_ep_infra::GetEpName() != kWebGpuExecutionProvider) {
    GTEST_SKIP() << "Requires the test infrastructure to register the WebGPU EP library.";
  }

  constexpr const char* kOutlivedRegistrationName = "webgpu_ep_lifetime_outlived";
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  ASSERT_EXIT(
      {
        const auto exit_if = [](bool failed, int exit_code, const char* message) {
          if (failed) {
            std::fputs(message, stderr);
            std::fflush(stderr);
            std::_Exit(exit_code);
          }
        };

        const auto devices = GetWebGpuEpDevices();
        exit_if(devices.empty(), 10, "No WebGPU EP device.\n");
        std::optional<Ort::Session> session{CreateSession(devices.front())};
        exit_if(!RunAndCheck(*session, 1.0f), 11, "Incorrect output before unregistering.\n");

        // Released while the test infrastructure's registration is active, so the error must still be logged.
        const auto library_path = GetSharedLibraryFileName(ORT_TSTR("onnxruntime_providers_webgpu"));
        ort_env->RegisterExecutionProviderLibrary(kOutlivedRegistrationName, library_path.c_str());
        const OrtEpDevice* outlived_device = nullptr;
        for (const OrtEpDevice* device : GetWebGpuEpDevices()) {
          if (std::find(devices.begin(), devices.end(), device) == devices.end()) {
            outlived_device = device;
            break;
          }
        }
        exit_if(outlived_device == nullptr, 12, "No WebGPU EP device for the second registration.\n");
        std::optional<Ort::Session> outliving_session{CreateSession(outlived_device)};
        exit_if(!RunAndCheck(*outliving_session, 2.0f), 13, "Incorrect output of the second registration.\n");
        ort_env->UnregisterExecutionProviderLibrary(kOutlivedRegistrationName);
        exit_if(!RunAndCheck(*outliving_session, 3.0f), 14, "Incorrect output after unregistering it.\n");

        // Unregisters the test infrastructure's registration of the library.
        dynamic_plugin_ep_infra::Shutdown();
        exit_if(!GetWebGpuEpDevices().empty(), 15, "The WebGPU EP library is still registered.\n");
        exit_if(!RunAndCheck(*session, 4.0f), 16, "Incorrect output after unregistering every registration.\n");
        session.reset();
        outliving_session.reset();

        constexpr const char* kRegistrationName = "webgpu_ep_lifetime_reregistered";
        ort_env->RegisterExecutionProviderLibrary(kRegistrationName, library_path.c_str());
        const auto new_devices = GetWebGpuEpDevices();
        exit_if(new_devices.empty(), 17, "No WebGPU EP device after registering again.\n");
        {
          auto new_session = CreateSession(new_devices.front());
          exit_if(!RunAndCheck(new_session, 5.0f), 18, "Incorrect output after registering again.\n");
        }
        ort_env->UnregisterExecutionProviderLibrary(kRegistrationName);

        std::fputs("Session outlived every registration.\n", stderr);
        std::fflush(stderr);
        std::_Exit(0);
      },
      ::testing::ExitedWithCode(0),
      ::testing::AllOf(
          ::testing::HasSubstr(std::string{"registration '"} + kOutlivedRegistrationName + "' was released while "),
          ::testing::HasSubstr("WebGPU EP messages are discarded from now on"),
          ::testing::HasSubstr("Session outlived every registration.")));
#endif
}

#endif  // defined(ORT_UNIT_TEST_HAS_WEBGPU_PLUGIN_EP) && !defined(ORT_UNIT_TEST_HAS_WEBGPU_STATIC_PLUGIN_EP)

}  // namespace test
}  // namespace onnxruntime
