// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// AutoEP selection tests for the CoreML EP factory. They use shared onnxruntime_autoep_test infrastructure,
// including ort_env and RunBasicTest.

#if defined(USE_COREML)

#include <array>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include <gmock/gmock.h>
#include <gsl/gsl>
#include <gtest/gtest.h>

#include "core/common/inlined_containers.h"
#include "core/graph/constants.h"
#include "core/session/onnxruntime_cxx_api.h"

#if defined(__APPLE__)
#include "core/common/logging/logging.h"
#include "core/common/pci_vendor_ids.h"
#include "core/framework/execution_provider.h"
#include "core/framework/ortdevice.h"
#include "core/providers/coreml/coreml_provider_factory.h"
#include "core/providers/coreml/model/host_utils.h"
#include "core/session/abi_devices.h"
#include "core/session/abi_session_options_impl.h"
#include "core/session/plugin_ep/ep_factory_coreml.h"
#include "core/session/plugin_ep/ep_factory_internal.h"
#endif

#include "test_allocator.h"
#include "test/autoep/test_autoep_utils.h"
#include "test/shared_lib/utils.h"
#include "test/util/include/api_asserts.h"
#include "test/util/include/asserts.h"

extern std::unique_ptr<Ort::Env> ort_env;

namespace onnxruntime {
namespace test {

#if defined(__APPLE__)
namespace {
// The CoreML EP factory creates OrtEpDevice instances only for claimable NPU and GPU hardware. The tests use
// GetHardwareDevices and the runtime Core ML version to determine which devices the factory should advertise,
// rather than relying on GetEpDevices itself. A device-dependent test skips only if the required hardware is
// unavailable or excluded by the Core ML version check. Otherwise, the test fails if the factory is not registered
// or does not return the expected OrtEpDevice. The tests also verify that no devices are advertised below Core ML 5
// and that no NPU is advertised below Core ML 6.
struct CoreMLDevices {
  const OrtEpDevice* npu = nullptr;
  const OrtEpDevice* gpu = nullptr;
};

// Hardware device types reported by device discovery, independent of EP support.
struct HardwareDeviceTypes {
  bool has_npu = false;
  bool has_gpu = false;
};

HardwareDeviceTypes GetHardwareDeviceTypes() {
  HardwareDeviceTypes found;
  const OrtApi* c_api = &Ort::GetApi();
  size_t num_devices = 0;

  Ort::ThrowOnError(c_api->GetNumHardwareDevices(*ort_env, &num_devices));
  if (num_devices == 0) {
    return found;
  }

  InlinedVector<const OrtHardwareDevice*> devices(num_devices);
  Ort::ThrowOnError(c_api->GetHardwareDevices(*ort_env, devices.data(), num_devices));

  for (const OrtHardwareDevice* device : devices) {
    const OrtHardwareDeviceType type = c_api->HardwareDevice_Type(device);
    found.has_npu |= type == OrtHardwareDeviceType_NPU;
    found.has_gpu |= type == OrtHardwareDeviceType_GPU;
  }

  return found;
}

CoreMLDevices GetCoreMLEpDevices() {
  CoreMLDevices found;
  size_t num_npu = 0;
  size_t num_gpu = 0;
  const OrtApi* c_api = &Ort::GetApi();
  const OrtEpDevice* const* ep_devices = nullptr;
  size_t num_devices = 0;

  Ort::ThrowOnError(c_api->GetEpDevices(*ort_env, &ep_devices, &num_devices));

  for (size_t i = 0; i < num_devices; ++i) {
    const OrtEpDevice* ep_device = ep_devices[i];
    if (strcmp(c_api->EpDevice_EpName(ep_device), kCoreMLExecutionProvider) != 0) {
      continue;
    }

    const OrtHardwareDeviceType type = c_api->HardwareDevice_Type(c_api->EpDevice_Device(ep_device));
    if (type == OrtHardwareDeviceType_NPU) {
      ++num_npu;
      if (found.npu == nullptr) {
        found.npu = ep_device;
      }
    } else if (type == OrtHardwareDeviceType_GPU) {
      ++num_gpu;
      if (found.gpu == nullptr) {
        found.gpu = ep_device;
      }
    } else {
      ADD_FAILURE() << "CoreML EP advertised an OrtEpDevice with unexpected hardware device type " << type;
    }
  }

  // The factory may advertise at most one NPU and one GPU. This helper retains only the first OrtEpDevice of each
  // type, so the separate counters ensure that any additional OrtEpDevice of the same type is detected.
  EXPECT_LE(num_npu, 1u) << "CoreML EP advertised more than one NPU OrtEpDevice.";
  EXPECT_LE(num_gpu, 1u) << "CoreML EP advertised more than one GPU OrtEpDevice.";

  return found;
}

// Returns whether this machine has an NPU that the CoreML EP factory may advertise at the runtime Core ML version.
bool CoreMLCanClaimNpu(const HardwareDeviceTypes& hardware) {
  return hardware.has_npu && coreml::util::CoreMLVersion() >= MINIMUM_COREML_VERSION_FOR_NEURAL_ENGINE_SELECTION;
}

// Returns whether this machine has a GPU that the CoreML EP factory may advertise at the runtime Core ML version.
bool CoreMLCanClaimGpu(const HardwareDeviceTypes& hardware) {
  return hardware.has_gpu && coreml::util::CoreMLVersion() >= MINIMUM_COREML_VERSION;
}

// Verifies that a session for mul_1.onnx assigns its input to the CoreML EP.
void AssertMul1InputAssignedToCoreML(Ort::Session& session) {
  const OrtApi* c_api = &Ort::GetApi();
  const OrtEpDevice* input_ep_device = nullptr;
  ASSERT_ORTSTATUS_OK(c_api->SessionGetEpDeviceForInputs(session, &input_ep_device, 1));
  ASSERT_NE(input_ep_device, nullptr);
  ASSERT_STREQ(c_api->EpDevice_EpName(input_ep_device), kCoreMLExecutionProvider);
}

// Verifies the input assignment and runs the inference. Used by the tests that create the session themselves.
void AssertMul1SessionRunsOnCoreML(Ort::Session& session) {
  ASSERT_NO_FATAL_FAILURE(AssertMul1InputAssignedToCoreML(session));

  std::vector<Input<float>> inputs(1);
  auto& input = inputs.back();
  input.name = "X";
  input.dims = {3, 2};
  input.values = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};

  auto allocator = std::make_unique<MockedOrtAllocator>();
  RunSession<float>(allocator.get(), session, inputs, "Y",
                    {3, 2}, {1.0f, 4.0f, 9.0f, 16.0f, 25.0f, 36.0f}, nullptr);
}
}  // namespace

TEST(AutoEpSelection, CoreMLEP) {
  const HardwareDeviceTypes hardware = GetHardwareDeviceTypes();
  const bool can_claim_npu = CoreMLCanClaimNpu(hardware);
  const bool can_claim_gpu = CoreMLCanClaimGpu(hardware);
  const CoreMLDevices coreml_devices = GetCoreMLEpDevices();

  // Verify that the factory does not advertise devices rejected by its version requirements.
  if (hardware.has_npu && !can_claim_npu) {
    EXPECT_EQ(coreml_devices.npu, nullptr) << "CoreML EP must not advertise the NPU below Core ML 6.";
  }
  if (hardware.has_gpu && !can_claim_gpu) {
    EXPECT_EQ(coreml_devices.gpu, nullptr) << "CoreML EP must not advertise devices below Core ML 5.";
  }

  // Skip when the factory cannot advertise any discovered accelerator. For example, on iOS versions earlier
  // than 16, discovery may report an NPU that cannot be advertised because NPU selection requires Core ML 6,
  // while GPU discovery does not currently support iOS.
  if (!can_claim_npu && !can_claim_gpu) {
    GTEST_SKIP() << "No hardware device that the CoreML EP factory can advertise on this machine.";
  }

  if (can_claim_npu) {
    ASSERT_NE(coreml_devices.npu, nullptr) << "CoreML EP did not claim the NPU hardware device.";
  }
  if (can_claim_gpu) {
    ASSERT_NE(coreml_devices.gpu, nullptr) << "CoreML EP did not claim the GPU hardware device.";
  }

  // Verify the CoreML factory's vendor name and vendor ID, along with the hardware vendor ID. The factory reports
  // "Microsoft", like the other internal factories: the factory vendor identifies who provides the EP
  // implementation, not the hardware vendor.
  // Apple device discovery assigns pci_vendor_ids::kApple to every NPU and GPU it reports. The
  // CoreML factory intentionally accepts any discovered GPU regardless of vendor, so this hardware vendor ID
  // assertion must be updated if discovery later reports a non-Apple GPU (see the multi-GPU TODO in
  // core/platform/apple/device_discovery.cc).
  const OrtApi* c_api = &Ort::GetApi();
  size_t num_ep_devices = 0;
  const OrtEpDevice* const* all_ep_devices = nullptr;
  ASSERT_ORTSTATUS_OK(c_api->GetEpDevices(*ort_env, &all_ep_devices, &num_ep_devices));

  for (size_t i = 0; i < num_ep_devices; ++i) {
    const OrtEpDevice* ep_device = all_ep_devices[i];
    if (strcmp(c_api->EpDevice_EpName(ep_device), kCoreMLExecutionProvider) != 0) {
      continue;
    }

    EXPECT_STREQ(c_api->EpDevice_EpVendor(ep_device), "Microsoft");
    EXPECT_EQ(c_api->HardwareDevice_VendorId(c_api->EpDevice_Device(ep_device)), pci_vendor_ids::kApple);
    EXPECT_EQ(ep_device->ep_factory->GetVendorId(ep_device->ep_factory), OrtDevice::VendorIds::MICROSOFT);
  }

  // Both the "test.ep_to_select" auto-selection path and the AppendExecutionProvider_V2 path select CoreML as
  // the only non-CPU EP. Disabling CPU fallback makes session creation fail unless CoreML takes the entire graph.
  // CoreMLEPPreferNpu and CoreMLEPPreferGpu check the input assignment for policy-based selection.
  RunBasicTest(kCoreMLExecutionProvider, std::nullopt, Ort::KeyValuePairs{}, /*select_devices*/ nullptr,
               /*test_auto_select*/ true, /*disable_cpu_ep_fallback*/ true);
}

// Tests explicit device selection through AppendExecutionProvider_V2. Each test case selects one or more CoreML
// devices, optionally provides MLComputeUnits in ep_options, and verifies that the session assigns the graph to
// CoreML and runs successfully. Test cases are skipped individually only when a required device is unavailable.
// Test cases with MLComputeUnits verify that the caller may narrow accelerator use within the selected devices:
// for an NPU-and-GPU selection, CPUAndGPU enables only the GPU accelerator and CPUAndNeuralEngine enables only
// the NPU. CPUOnly disables all selected accelerators while the graph remains assigned to CoreML.
TEST(AutoEpSelection, CoreMLEPExplicitDeviceSelection) {
  enum class Selection { kNpuAndGpu,
                         kGpuOnly,
                         kNpuOnly,
                         kEveryAdvertisedDevice };

  struct TestCase {
    const char* description;
    Selection selection;
    const char* compute_units;  // nullptr: MLComputeUnits omitted
  };

  const TestCase test_cases[] = {
      {"NPU and GPU, MLComputeUnits omitted", Selection::kNpuAndGpu, nullptr},
      {"NPU and GPU, CPUAndGPU", Selection::kNpuAndGpu, "CPUAndGPU"},
      {"NPU and GPU, CPUAndNeuralEngine", Selection::kNpuAndGpu, "CPUAndNeuralEngine"},
      {"GPU only, MLComputeUnits omitted", Selection::kGpuOnly, nullptr},
      {"NPU only, MLComputeUnits omitted", Selection::kNpuOnly, nullptr},
      {"every advertised device, CPUOnly", Selection::kEveryAdvertisedDevice, "CPUOnly"},
  };

  const HardwareDeviceTypes hardware = GetHardwareDeviceTypes();
  const bool can_claim_npu = CoreMLCanClaimNpu(hardware);
  const bool can_claim_gpu = CoreMLCanClaimGpu(hardware);
  if (!can_claim_npu && !can_claim_gpu) {
    GTEST_SKIP() << "No hardware device that the CoreML EP factory can advertise on this machine.";
  }

  const CoreMLDevices coreml_devices = GetCoreMLEpDevices();
  if (can_claim_npu) {
    ASSERT_NE(coreml_devices.npu, nullptr) << "CoreML EP did not claim the NPU hardware device.";
  }
  if (can_claim_gpu) {
    ASSERT_NE(coreml_devices.gpu, nullptr) << "CoreML EP did not claim the GPU hardware device.";
  }

  for (const TestCase& test_case : test_cases) {
    SCOPED_TRACE(test_case.description);

    const bool wants_npu = test_case.selection == Selection::kNpuAndGpu ||
                           test_case.selection == Selection::kNpuOnly ||
                           (test_case.selection == Selection::kEveryAdvertisedDevice && can_claim_npu);
    const bool wants_gpu = test_case.selection == Selection::kNpuAndGpu ||
                           test_case.selection == Selection::kGpuOnly ||
                           (test_case.selection == Selection::kEveryAdvertisedDevice && can_claim_gpu);
    if ((wants_npu && !can_claim_npu) || (wants_gpu && !can_claim_gpu)) {
      continue;
    }

    std::vector<const OrtEpDevice*> devices;
    if (wants_npu) {
      devices.push_back(coreml_devices.npu);
    }
    if (wants_gpu) {
      devices.push_back(coreml_devices.gpu);
    }

    Ort::KeyValuePairs ep_options;
    if (test_case.compute_units != nullptr) {
      ep_options.Add(kCoremlProviderOption_MLComputeUnits, test_case.compute_units);
    }

    // Run only the AppendExecutionProvider_V2 path because it passes the test case's full device selection to the
    // factory. The "test.ep_to_select" path would pass only the first CoreML device. Disable ORT CPU fallback so
    // CoreML must execute the entire graph.
    RunBasicTest(
        kCoreMLExecutionProvider, std::nullopt, ep_options,
        [&devices](std::vector<const OrtEpDevice*>& selected) { selected = devices; },
        /*test_auto_select*/ false, /*disable_cpu_ep_fallback*/ true);
  }
}

// PREFER_NPU must select the CoreML EP for the Apple Neural Engine instead of falling back to the ORT CPU EP.
// MAX_EFFICIENCY and MIN_OVERALL_POWER use the same selector as PREFER_NPU, so the test verifies the same result
// for both aliases.
TEST(AutoEpSelection, CoreMLEPPreferNpu) {
  if (!CoreMLCanClaimNpu(GetHardwareDeviceTypes())) {
    GTEST_SKIP() << "No NPU hardware device, or this Core ML version cannot advertise it.";
  }
  ASSERT_NE(GetCoreMLEpDevices().npu, nullptr) << "CoreML EP did not claim the NPU hardware device.";

  for (const OrtExecutionProviderDevicePolicy policy : {OrtExecutionProviderDevicePolicy_PREFER_NPU,
                                                        OrtExecutionProviderDevicePolicy_MAX_EFFICIENCY,
                                                        OrtExecutionProviderDevicePolicy_MIN_OVERALL_POWER}) {
    SCOPED_TRACE(testing::Message() << "policy " << policy);
    Ort::SessionOptions session_options;
    session_options.SetEpSelectionPolicy(policy);
    Ort::Session session(*ort_env, ORT_TSTR("testdata/mul_1.onnx"), session_options);

    ASSERT_NO_FATAL_FAILURE(AssertMul1SessionRunsOnCoreML(session));
  }
}

// PREFER_GPU must select the CoreML EP. When the internal WebGPU EP is also registered, both EPs advertise an
// OrtEpDevice for the same Apple GPU, and the test verifies that CoreML is selected over WebGPU.
// Without the internal WebGPU EP, the test simply verifies that PREFER_GPU selects CoreML.
// MAX_PERFORMANCE uses the same selector and is covered by the same assertions.
TEST(AutoEpSelection, CoreMLEPPreferGpu) {
  if (!CoreMLCanClaimGpu(GetHardwareDeviceTypes())) {
    GTEST_SKIP() << "No GPU hardware device that the CoreML EP factory can advertise on this machine.";
  }

  const CoreMLDevices coreml_devices = GetCoreMLEpDevices();
  ASSERT_NE(coreml_devices.gpu, nullptr) << "CoreML EP did not claim the GPU hardware device.";

#if defined(USE_WEBGPU) && !defined(ORT_USE_EP_API_ADAPTERS)
  // Verify that WebGPU also advertises an OrtEpDevice for the same GPU. Otherwise, selecting CoreML would not show
  // that it is preferred over WebGPU for the same hardware device.
  bool matching_webgpu_device_present = false;
  {
    const OrtApi* c_api = &Ort::GetApi();
    const OrtHardwareDevice* coreml_gpu_hw = c_api->EpDevice_Device(coreml_devices.gpu);
    const OrtEpDevice* const* ep_devices = nullptr;
    size_t num_devices = 0;

    ASSERT_ORTSTATUS_OK(c_api->GetEpDevices(*ort_env, &ep_devices, &num_devices));
    for (size_t i = 0; i < num_devices; ++i) {
      if (strcmp(c_api->EpDevice_EpName(ep_devices[i]), kWebGpuExecutionProvider) == 0 &&
          c_api->EpDevice_Device(ep_devices[i]) == coreml_gpu_hw) {
        matching_webgpu_device_present = true;
        break;
      }
    }
  }

  ASSERT_TRUE(matching_webgpu_device_present)
      << "Expected WebGPU to also advertise an OrtEpDevice for the CoreML GPU's hardware device in this build.";
#endif

  for (const OrtExecutionProviderDevicePolicy policy : {OrtExecutionProviderDevicePolicy_PREFER_GPU,
                                                        OrtExecutionProviderDevicePolicy_MAX_PERFORMANCE}) {
    SCOPED_TRACE(testing::Message() << "policy " << policy);
    Ort::SessionOptions session_options;
    session_options.SetEpSelectionPolicy(policy);
    Ort::Session session(*ort_env, ORT_TSTR("testdata/mul_1.onnx"), session_options);

    ASSERT_NO_FATAL_FAILURE(AssertMul1SessionRunsOnCoreML(session));
  }
}

// MLComputeUnits must not enable an accelerator outside the selected devices. The policy path uses PREFER_NPU to
// select only the NPU, then tests CPUAndGPU and ALL. The AppendExecutionProvider_V2 path selects only the GPU, then
// tests CPUAndNeuralEngine and ALL. Each value must be rejected because it enables an unselected accelerator.
TEST(AutoEpSelection, CoreMLEPConflictingComputeUnitsRejected) {
  const HardwareDeviceTypes hardware = GetHardwareDeviceTypes();
  const bool can_claim_npu = CoreMLCanClaimNpu(hardware);
  const bool can_claim_gpu = CoreMLCanClaimGpu(hardware);
  if (!can_claim_npu && !can_claim_gpu) {
    GTEST_SKIP() << "No hardware device that the CoreML EP factory can advertise on this machine.";
  }

  const CoreMLDevices coreml_devices = GetCoreMLEpDevices();

  const auto expect_rejected = [](Ort::SessionOptions& session_options, const char* explanation,
                                  bool check_error_code) {
    try {
      Ort::Session session(*ort_env, ORT_TSTR("testdata/mul_1.onnx"), session_options);
      FAIL() << "Expected session creation to fail: " << explanation;
    } catch (const Ort::Exception& ex) {
      if (check_error_code) {
        EXPECT_EQ(ex.GetOrtErrorCode(), ORT_INVALID_ARGUMENT);
      }
      EXPECT_THAT(ex.what(), ::testing::HasSubstr("was not selected"));
    }
  };

  if (can_claim_npu) {
    ASSERT_NE(coreml_devices.npu, nullptr) << "CoreML EP did not claim the NPU hardware device.";

    for (const char* compute_units : {"CPUAndGPU", "ALL"}) {
      SCOPED_TRACE(compute_units);
      Ort::SessionOptions session_options;
      session_options.SetEpSelectionPolicy(OrtExecutionProviderDevicePolicy_PREFER_NPU);
      const std::string option_key =
          OrtSessionOptions::GetProviderOptionPrefix(kCoreMLExecutionProvider) + kCoremlProviderOption_MLComputeUnits;
      session_options.AddConfigEntry(option_key.c_str(), compute_units);
      expect_rejected(session_options, "the value enables the GPU, which PREFER_NPU did not select.",
                      /*check_error_code*/ true);
    }
  }

  if (can_claim_gpu) {
    ASSERT_NE(coreml_devices.gpu, nullptr) << "CoreML EP did not claim the GPU hardware device.";

    for (const char* compute_units : {"CPUAndNeuralEngine", "ALL"}) {
      SCOPED_TRACE(compute_units);
      Ort::KeyValuePairs ep_options;
      ep_options.Add(kCoremlProviderOption_MLComputeUnits, compute_units);
      std::vector<Ort::ConstEpDevice> ep_devices{Ort::ConstEpDevice{coreml_devices.gpu}};
      Ort::SessionOptions session_options;
      session_options.AppendExecutionProvider_V2(*ort_env, ep_devices, ep_options);
      // The V2 registration path currently reports the factory's ORT_INVALID_ARGUMENT as ORT_FAIL, so only the
      // diagnostic message is verified here. The policy path above verifies ORT_INVALID_ARGUMENT.
      expect_rejected(session_options, "the value enables the NPU, but only the GPU was selected.",
                      /*check_error_code*/ false);
    }
  }
}

// The factory must reject selecting the same device type twice. AppendExecutionProvider_V2 validation
// checks only that all selected devices use the same EP and factory, so the duplicate reaches the factory-specific
// validation.
TEST(AutoEpSelection, CoreMLEPDuplicateDeviceSelectionRejected) {
  const HardwareDeviceTypes hardware = GetHardwareDeviceTypes();
  if (!CoreMLCanClaimNpu(hardware) && !CoreMLCanClaimGpu(hardware)) {
    GTEST_SKIP() << "No hardware device that the CoreML EP factory can advertise on this machine.";
  }

  const CoreMLDevices coreml_devices = GetCoreMLEpDevices();
  ASSERT_TRUE(coreml_devices.npu != nullptr || coreml_devices.gpu != nullptr)
      << "CoreML EP did not advertise any supported NPU or GPU device.";

  // The factory checks for duplicate NPU and GPU selections separately, so test each available device type.
  for (const OrtEpDevice* device : {coreml_devices.npu, coreml_devices.gpu}) {
    if (device == nullptr) {
      continue;
    }
    SCOPED_TRACE(testing::Message() << "device type "
                                    << Ort::GetApi().HardwareDevice_Type(Ort::GetApi().EpDevice_Device(device)));

    std::vector<Ort::ConstEpDevice> ep_devices{Ort::ConstEpDevice{device}, Ort::ConstEpDevice{device}};
    Ort::SessionOptions session_options;
    session_options.AppendExecutionProvider_V2(*ort_env, ep_devices, Ort::KeyValuePairs{});

    try {
      Ort::Session session(*ort_env, ORT_TSTR("testdata/mul_1.onnx"), session_options);
      FAIL() << "Expected session creation to fail: the same CoreML device was selected twice.";
    } catch (const Ort::Exception& ex) {
      // The V2 registration path currently reports the factory's ORT_INVALID_ARGUMENT as ORT_FAIL, so this test
      // verifies only the diagnostic message.
      EXPECT_THAT(ex.what(), ::testing::HasSubstr("At most one device of each type can be selected"));
    }
  }
}

// Verifies that an unknown MLComputeUnits value is not rejected by the factory but reaches CoreMLOptions, which
// rejects it during provider creation, so session creation fails with the CoreMLOptions diagnostic.
TEST(AutoEpSelection, CoreMLEPUnknownComputeUnitsRejectedByProvider) {
  const CoreMLDevices coreml_devices = GetCoreMLEpDevices();
  const OrtEpDevice* device = coreml_devices.npu != nullptr ? coreml_devices.npu : coreml_devices.gpu;
  if (device == nullptr) {
    GTEST_SKIP() << "No CoreML OrtEpDevice on this machine.";
  }

  Ort::KeyValuePairs ep_options;
  ep_options.Add(kCoremlProviderOption_MLComputeUnits, "NotAComputeUnitsValue");
  std::vector<Ort::ConstEpDevice> ep_devices{Ort::ConstEpDevice{device}};

  Ort::SessionOptions session_options;
  session_options.AppendExecutionProvider_V2(*ort_env, ep_devices, ep_options);

  try {
    Ort::Session session(*ort_env, ORT_TSTR("testdata/mul_1.onnx"), session_options);
    FAIL() << "Expected session creation to fail: MLComputeUnits=NotAComputeUnitsValue is not a valid value.";
  } catch (const Ort::Exception& ex) {
    EXPECT_THAT(ex.what(), ::testing::HasSubstr("Invalid value for option"));
    EXPECT_THAT(ex.what(), ::testing::HasSubstr("NotAComputeUnitsValue"));
  }
}

// The tests below call CoreMLEpFactory through its EpFactoryInternal wrapper using synthetic hardware devices.
// Device advertising depends only on the device type and runtime Core ML version, so the tests require no physical
// accelerator and can run on Intel Macs that meet the version requirement. Any published OrtEpDevice instances are
// released through the EP API.
namespace {

// Creates a synthetic hardware device of the given type. The device's vendor does not affect whether the factory
// advertises the device. The Apple values below match those reported by device discovery.
OrtHardwareDevice MakeSyntheticHardwareDevice(OrtHardwareDeviceType type) {
  OrtHardwareDevice device{};
  device.type = type;
  device.vendor_id = pci_vendor_ids::kApple;
  device.vendor = "Apple";
  return device;
}

// Creates the CoreML EP for the given devices through CoreMLEpFactory::CreateIExecutionProvider and writes
// its reported MLComputeUnits value to compute_units. If requested_compute_units is non-null, it is passed through
// the session options so the factory validates it against the selection instead of deriving a default.
void GetMLComputeUnitsForSelection(gsl::span<const OrtHardwareDevice* const> devices,
                                   const char* requested_compute_units, std::string& compute_units) {
  EpFactoryInternal factory{std::make_unique<CoreMLEpFactory>()};

  InlinedVector<OrtEpDevice, 3> ep_devices;
  InlinedVector<const OrtEpDevice*, 3> selected_ep_devices;
  // Reserve capacity in ep_devices to keep the pointers in selected_ep_devices
  // valid as devices are added.
  ep_devices.reserve(devices.size());
  selected_ep_devices.reserve(devices.size());
  for (const OrtHardwareDevice* device : devices) {
    ep_devices.emplace_back().device = device;
    selected_ep_devices.push_back(&ep_devices.back());
  }

  OrtSessionOptions session_options{};
  if (requested_compute_units != nullptr) {
    const std::string key = OrtSessionOptions::GetProviderOptionPrefix(kCoreMLExecutionProvider) +
                            kCoremlProviderOption_MLComputeUnits;
    ASSERT_STATUS_OK(session_options.value.config_options.AddConfigEntry(key.c_str(), requested_compute_units));
  }

  std::unique_ptr<IExecutionProvider> ep;
  ASSERT_ORTSTATUS_OK(factory.CreateIExecutionProvider(selected_ep_devices, &session_options,
                                                       logging::LoggingManager::DefaultLogger().ToExternal(), &ep));
  ASSERT_NE(ep, nullptr);

  compute_units = ep->GetProviderOptions().at(kCoremlProviderOption_MLComputeUnits);
}

// Number of calls to the injected GetVersion callback.
int g_injected_version_calls = 0;

}  // namespace

// Verifies that GetSupportedDevices preserves input order, advertises at most one NPU and one GPU, ignores
// duplicate devices of either type, and excludes CPU devices.
// It publishes no more than max_ep_devices devices and leaves the remaining output entries unchanged.
// Every successful call writes the output count, including zero when no devices are advertised.
TEST(AutoEpSelection, CoreMLEPGetSupportedDevicesEnumeration) {
  if (coreml::util::CoreMLVersion() < MINIMUM_COREML_VERSION_FOR_NEURAL_ENGINE_SELECTION) {
    GTEST_SKIP() << "This test requires Core ML 6 or later because it expects the factory to advertise an NPU.";
  }

  EpFactoryInternal factory{std::make_unique<CoreMLEpFactory>()};
  OrtEpFactory* c_factory = &factory;
  ASSERT_NE(c_factory->GetSupportedDevices, nullptr);

  const OrtHardwareDevice gpu = MakeSyntheticHardwareDevice(OrtHardwareDeviceType_GPU);
  const OrtHardwareDevice npu = MakeSyntheticHardwareDevice(OrtHardwareDeviceType_NPU);
  const OrtHardwareDevice second_gpu = MakeSyntheticHardwareDevice(OrtHardwareDeviceType_GPU);
  const OrtHardwareDevice second_npu = MakeSyntheticHardwareDevice(OrtHardwareDeviceType_NPU);
  const OrtHardwareDevice cpu = MakeSyntheticHardwareDevice(OrtHardwareDeviceType_CPU);

  constexpr size_t kOutputCapacity = 5;
  OrtEpDevice untouched_marker{};

  // Calls GetSupportedDevices on the given hardware devices with max_ep_devices as the output capacity. Returns the
  // hardware device behind each published OrtEpDevice in publication order and releases the instances. Output
  // entries beyond the published count must keep their marker value.
  const auto published_hardware = [&](gsl::span<const OrtHardwareDevice* const> hardware, size_t max_ep_devices) {
    std::array<OrtEpDevice*, kOutputCapacity> ep_devices{};
    ep_devices.fill(&untouched_marker);
    size_t num_ep_devices = 42;  // a successful call must overwrite this
    Ort::Status status{c_factory->GetSupportedDevices(c_factory, hardware.data(), hardware.size(),
                                                      ep_devices.data(), max_ep_devices, &num_ep_devices)};

    InlinedVector<const OrtHardwareDevice*, 2> result;
    EXPECT_TRUE(status.IsOK()) << status.GetErrorMessage();
    EXPECT_LE(num_ep_devices, max_ep_devices);
    if (!status.IsOK() || num_ep_devices > max_ep_devices) {
      return result;
    }

    for (size_t i = 0; i < ep_devices.size(); ++i) {
      if (i >= num_ep_devices) {
        EXPECT_EQ(ep_devices[i], &untouched_marker) << "Entry " << i << " lies beyond the published count.";
        continue;
      }

      EXPECT_NE(ep_devices[i], &untouched_marker) << "Published entry " << i << " was not written.";
      EXPECT_NE(ep_devices[i], nullptr) << "Published entry " << i << " is null.";
      if (ep_devices[i] == nullptr || ep_devices[i] == &untouched_marker) {
        continue;
      }

      result.push_back(Ort::GetApi().EpDevice_Device(ep_devices[i]));
      Ort::GetEpApi().ReleaseEpDevice(ep_devices[i]);
    }

    return result;
  };

  // Only the first GPU and NPU are advertised, in that order.
  const std::array<const OrtHardwareDevice*, 5> gpu_first{&gpu, &npu, &second_gpu, &second_npu, &cpu};
  EXPECT_THAT(published_hardware(gpu_first, kOutputCapacity), ::testing::ElementsAre(&gpu, &npu));

  // Skip the leading CPU device and preserve the NPU-before-GPU order.
  const std::array<const OrtHardwareDevice*, 3> cpu_first{&cpu, &npu, &gpu};
  EXPECT_THAT(published_hardware(cpu_first, kOutputCapacity), ::testing::ElementsAre(&npu, &gpu));

  // The output capacity limits the total number of published devices. A capacity of 1 keeps only the first
  // supported device. A capacity of 0 produces no devices.
  EXPECT_THAT(published_hardware(gpu_first, 1), ::testing::ElementsAre(&gpu));
  EXPECT_THAT(published_hardware(gpu_first, 0), ::testing::IsEmpty());

  // When the input contains only a CPU device, no devices are published and the output count is set to zero.
  const std::array<const OrtHardwareDevice*, 1> cpu_only{&cpu};
  EXPECT_THAT(published_hardware(cpu_only, kOutputCapacity), ::testing::IsEmpty());
}

// If the second OrtEpDevice creation fails, GetSupportedDevices must return an error, release the first device,
// and leave the output array and count unchanged, following ORT's C API convention for failed calls.
// The test replaces the GetVersion callback on EpFactoryInternal with one that returns a valid version on the
// first call and an invalid version on the second. CreateEpDevice validates each version, causing the second
// creation to fail.
TEST(AutoEpSelection, CoreMLEPGetSupportedDevicesRollsBackOnCreateFailure) {
  if (coreml::util::CoreMLVersion() < MINIMUM_COREML_VERSION_FOR_NEURAL_ENGINE_SELECTION) {
    GTEST_SKIP() << "This test requires Core ML 6 or later so the factory can advertise both an NPU and a GPU.";
  }

  EpFactoryInternal factory{std::make_unique<CoreMLEpFactory>()};
  OrtEpFactory* c_factory = &factory;
  g_injected_version_calls = 0;
  c_factory->GetVersion = [](const OrtEpFactory*) noexcept -> const char* {
    // A valid version for the first device and an invalid one for the second, so the second CreateEpDevice fails.
    return ++g_injected_version_calls == 1 ? "1.0.0" : "not a version";
  };

  const OrtHardwareDevice npu = MakeSyntheticHardwareDevice(OrtHardwareDeviceType_NPU);
  const OrtHardwareDevice gpu = MakeSyntheticHardwareDevice(OrtHardwareDeviceType_GPU);
  const std::array<const OrtHardwareDevice*, 2> hardware{&npu, &gpu};

  OrtEpDevice untouched_marker{};
  std::array<OrtEpDevice*, 2> ep_devices{&untouched_marker, &untouched_marker};
  size_t num_ep_devices = 42;
  Ort::Status status{c_factory->GetSupportedDevices(c_factory, hardware.data(), hardware.size(), ep_devices.data(),
                                                    ep_devices.size(), &num_ep_devices)};

  ASSERT_FALSE(status.IsOK())
      << "GetSupportedDevices succeeded although the second CreateEpDevice was made to fail.";
  EXPECT_EQ(g_injected_version_calls, 2)
      << "GetVersion must be called for both device creation attempts.";
  EXPECT_THAT(ep_devices, ::testing::Each(&untouched_marker));
  EXPECT_EQ(num_ep_devices, size_t{42});
}

// Verifies that CreateIExecutionProvider derives MLComputeUnits from the selected devices and preserves a
// caller-provided value compatible with the selection. Synthetic devices let these cases run without physical
// accelerators.
TEST(AutoEpSelection, CoreMLEPDerivedMLComputeUnits) {
  const OrtHardwareDevice npu = MakeSyntheticHardwareDevice(OrtHardwareDeviceType_NPU);
  const OrtHardwareDevice gpu = MakeSyntheticHardwareDevice(OrtHardwareDeviceType_GPU);
  const std::array<const OrtHardwareDevice*, 1> npu_only{&npu};
  const std::array<const OrtHardwareDevice*, 1> gpu_only{&gpu};
  const std::array<const OrtHardwareDevice*, 2> npu_and_gpu{&npu, &gpu};
  std::string compute_units;

  ASSERT_NO_FATAL_FAILURE(GetMLComputeUnitsForSelection(npu_only, nullptr, compute_units));
  EXPECT_EQ(compute_units, kCoremlProviderOption_MLComputeUnits_CPUAndNeuralEngine);

  ASSERT_NO_FATAL_FAILURE(GetMLComputeUnitsForSelection(gpu_only, nullptr, compute_units));
  EXPECT_EQ(compute_units, kCoremlProviderOption_MLComputeUnits_CPUAndGPU);

  ASSERT_NO_FATAL_FAILURE(GetMLComputeUnitsForSelection(npu_and_gpu, nullptr, compute_units));
  EXPECT_EQ(compute_units, kCoremlProviderOption_MLComputeUnits_ALL);

  // The caller can disable some or all selected accelerators. The factory keeps the provided MLComputeUnits value.
  ASSERT_NO_FATAL_FAILURE(
      GetMLComputeUnitsForSelection(gpu_only, kCoremlProviderOption_MLComputeUnits_CPUOnly, compute_units));
  EXPECT_EQ(compute_units, kCoremlProviderOption_MLComputeUnits_CPUOnly);

  ASSERT_NO_FATAL_FAILURE(
      GetMLComputeUnitsForSelection(npu_and_gpu, kCoremlProviderOption_MLComputeUnits_CPUAndGPU, compute_units));
  EXPECT_EQ(compute_units, kCoremlProviderOption_MLComputeUnits_CPUAndGPU);

  ASSERT_NO_FATAL_FAILURE(GetMLComputeUnitsForSelection(
      npu_and_gpu, kCoremlProviderOption_MLComputeUnits_CPUAndNeuralEngine, compute_units));
  EXPECT_EQ(compute_units, kCoremlProviderOption_MLComputeUnits_CPUAndNeuralEngine);
}

#endif  // defined(__APPLE__)

#if !defined(__APPLE__)
// CoreML can be built on non-Apple platforms to test model conversion, but it cannot execute models there.
// The factory checks only the device type and Core ML version. Because the non-Apple CoreMLVersion stub reports
// Core ML 7, the factory would accept accelerators discovered on a non-Apple system. Verify that the platform guards
// prevent the CoreML factory from being registered on non-Apple builds.
// Registration is checked with GetHardwareDeviceEpIncompatibilityDetails rather than through the published device
// list. The function looks up the factory by EP name before checking hardware compatibility, so any discovered
// device, including the CPU, is sufficient and the test does not depend on accelerator discovery.
TEST(AutoEpSelection, CoreMLEPIsNotRegisteredOnNonApplePlatforms) {
  const OrtApi* c_api = &Ort::GetApi();

  size_t num_devices = 0;
  ASSERT_ORTSTATUS_OK(c_api->GetNumHardwareDevices(*ort_env, &num_devices));
  ASSERT_GT(num_devices, 0u) << "Expected device discovery to report at least the CPU device.";

  InlinedVector<const OrtHardwareDevice*> devices(num_devices);
  ASSERT_ORTSTATUS_OK(c_api->GetHardwareDevices(*ort_env, devices.data(), num_devices));

  OrtDeviceEpIncompatibilityDetails* details = nullptr;
  Ort::Status status{c_api->GetHardwareDeviceEpIncompatibilityDetails(*ort_env, kCoreMLExecutionProvider,
                                                                      devices.front(), &details)};
  // If the CoreML factory is unexpectedly registered, the call succeeds and returns an object that must be released
  // before the test reports the failure.
  if (details != nullptr) {
    c_api->ReleaseDeviceEpIncompatibilityDetails(details);
  }

  ASSERT_FALSE(status.IsOK()) << "A factory named " << kCoreMLExecutionProvider << " is registered on a non-Apple "
                              << "platform, where CoreML cannot execute models.";
  EXPECT_EQ(status.GetErrorCode(), ORT_INVALID_ARGUMENT);
  // ORT_INVALID_ARGUMENT alone does not prove that the factory is absent. If the EP name matches a registered
  // factory, GetHardwareDeviceEpIncompatibilityDetails invokes the factory's compatibility callback,
  // which may return the same error code. Verify the diagnostic to confirm that no factory matched the CoreML EP name.
  EXPECT_THAT(status.GetErrorMessage(), ::testing::HasSubstr("No valid factory found for execution provider"));
}
#endif  // !defined(__APPLE__)

}  // namespace test
}  // namespace onnxruntime

#endif  // defined(USE_COREML)
