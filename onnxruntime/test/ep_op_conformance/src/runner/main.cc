// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// Standalone EP op conformance runner: runs generated cases on a plugin EP through the public API of an ORT runtime
// loaded at run time.

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <optional>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include <onnxruntime_cxx_api.h>

#include "common/utf8_path.h"
#include "ort_ep_op_conformance/case.h"
#include "ort_ep_op_conformance/ep_case_runner.h"
#include "ort_ep_op_conformance/profile.h"
#include "ort_ep_op_conformance/report.h"

#include "runner/arguments.h"
#include "runner/ep_library_registration.h"

#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace ort_ep_op_conformance {
namespace {

namespace fs = std::filesystem;

// The ORT API version of the headers the runner is built against. The runtime under test must support it.
constexpr uint32_t kOrtApiVersion = ORT_API_VERSION;

// Loads the ORT runtime under test by path so the runner works with any compatible ORT build.
class Runtime {
 public:
  explicit Runtime(const fs::path& path) {
#ifdef _WIN32
    module_ = LoadLibraryExW(fs::absolute(path).c_str(), nullptr,
                             LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
    auto get_api_base = module_ ? reinterpret_cast<decltype(&OrtGetApiBase)>(GetProcAddress(module_, "OrtGetApiBase"))
                                : nullptr;
#else
    module_ = dlopen(fs::absolute(path).c_str(), RTLD_NOW | RTLD_LOCAL);
    auto get_api_base = module_ ? reinterpret_cast<decltype(&OrtGetApiBase)>(dlsym(module_, "OrtGetApiBase")) : nullptr;
#endif
    if (!get_api_base) {
      throw std::runtime_error("Cannot load ORT runtime: " + PathToUtf8(path));
    }

    const auto* base = get_api_base();
    const auto* api = base->GetApi(kOrtApiVersion);
    if (!api) {
      throw std::runtime_error("ORT runtime must support API version " + std::to_string(kOrtApiVersion));
    }

    Ort::InitApi(api);
    version = base->GetVersionString();
  }

  ~Runtime() {
#ifdef _WIN32
    if (module_) {
      FreeLibrary(module_);
    }
#else
    if (module_) {
      dlclose(module_);
    }
#endif
  }

  Runtime(const Runtime&) = delete;
  Runtime& operator=(const Runtime&) = delete;

  std::string version;

 private:
#ifdef _WIN32
  HMODULE module_{};
#else
  void* module_{};
#endif
};

void ThrowIfError(const Status& status) {
  if (!status.IsOK()) {
    throw std::runtime_error(status.Message());
  }
}

template <typename T>
void ThrowIfError(const Result<T>& result) {
  if (!result.IsOK()) {
    ThrowIfError(result.GetStatus());
  }
}

class OrtCaseSession : public CaseSession {
 public:
  explicit OrtCaseSession(Ort::Session session) : session_(std::move(session)) {}

  Result<std::vector<Assignment>> Assignments() const override {
    try {
      std::vector<Assignment> assignments;
      for (const auto& subgraph : session_.GetEpGraphAssignmentInfo()) {
        const std::string ep_name = subgraph.GetEpName();
        for (const auto& node : subgraph.GetNodes()) {
          assignments.push_back({node.GetName(), ep_name, node.GetOperatorType()});
        }
      }
      return assignments;
    } catch (const std::exception& error) {
      return Status::Error(error.what());
    }
  }

  Result<std::vector<Tensor>> Run(std::span<const Tensor> inputs, std::span<const std::string> output_names) override {
    try {
      auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
      std::vector<Ort::Value> values;
      std::vector<const char*> input_names;
      for (const auto& input : inputs) {
        values.push_back(Ort::Value::CreateTensor<float>(memory, const_cast<float*>(input.values.data()),
                                                         input.values.size(), input.shape.data(), input.shape.size()));
        input_names.push_back(input.name.c_str());
      }
      std::vector<const char*> names;
      for (const auto& name : output_names) {
        names.push_back(name.c_str());
      }

      auto outputs = session_.Run(Ort::RunOptions{nullptr}, input_names.data(), values.data(), values.size(),
                                  names.data(), names.size());
      if (outputs.size() != output_names.size()) {
        return Status::Error("Session returned an unexpected number of outputs");
      }
      std::vector<Tensor> results;
      for (size_t index = 0; index < outputs.size(); ++index) {
        if (!outputs[index].IsTensor()) {
          return Status::Error("Expected dense tensor output: " + output_names[index]);
        }
        const auto info = outputs[index].GetTensorTypeAndShapeInfo();
        if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
          return Status::Error("Output dtype or shape mismatch: " + output_names[index]);
        }
        const auto* data = outputs[index].GetTensorData<float>();
        results.push_back({output_names[index], info.GetShape(), {data, data + info.GetElementCount()}});
      }
      return results;
    } catch (const std::exception& error) {
      return Status::Error(error.what());
    }
  }

 private:
  Ort::Session session_;
};

Result<SessionOrSkip> CreateOrtSession(Ort::Env& env, const Case& test_case, const SessionSettings& settings,
                                       const std::vector<Ort::ConstEpDevice>& devices,
                                       const std::unordered_map<std::string, std::string>& options) {
  try {
    Ort::SessionOptions session_options;
    if (settings.disable_graph_optimizations) {
      session_options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_DISABLE_ALL);
    }
    session_options.AddConfigEntry("session.record_ep_graph_assignment_info", "1");
    if (settings.disable_cpu_fallback) {
      session_options.AddConfigEntry("session.disable_cpu_ep_fallback", "1");
    }
    if (settings.strict_shape_type_inference) {
      session_options.AddConfigEntry("session.strict_shape_type_inference", "1");
    }
    session_options.AppendExecutionProvider_V2(env, devices, options);
    Ort::Session session(env, test_case.Model().data(), test_case.Model().size(), session_options);
    return std::make_unique<OrtCaseSession>(std::move(session));
  } catch (const std::exception& error) {
    return Status::Error(error.what());
  }
}

std::vector<Ort::ConstEpDevice> SelectEpDevices(std::vector<Ort::ConstEpDevice> ep_devices, const std::string& ep_name,
                                                const std::optional<std::vector<size_t>>& indices) {
  if (!indices) {
    return ep_devices;
  }
  std::vector<Ort::ConstEpDevice> selected;
  for (const auto index : *indices) {
    if (index >= ep_devices.size()) {
      throw std::runtime_error("EP device index " + std::to_string(index) + " is out of range: " + ep_name + " has " +
                               std::to_string(ep_devices.size()) + " EP device(s)");
    }
    selected.push_back(ep_devices[index]);
  }
  return selected;
}

Json KeyValuePairsToJson(Ort::ConstKeyValuePairs pairs) {
  Json json = Json::object();
  for (const auto& [key, value] : pairs.GetKeyValuePairs()) {
    json[key] = value;
  }
  return json;
}

Json EpDevicesToJson(const std::vector<Ort::ConstEpDevice>& ep_devices) {
  Json json = Json::array();
  for (size_t index = 0; index < ep_devices.size(); ++index) {
    const auto& ep_device = ep_devices[index];
    const auto device = ep_device.Device();
    const char* type = "unknown";
    switch (device.Type()) {
      case OrtHardwareDeviceType_CPU:
        type = "CPU";
        break;
      case OrtHardwareDeviceType_GPU:
        type = "GPU";
        break;
      case OrtHardwareDeviceType_NPU:
        type = "NPU";
        break;
    }
    json.push_back({{"index", index},
                    {"ep_name", ep_device.EpName()},
                    {"ep_vendor", ep_device.EpVendor()},
                    {"ep_metadata", KeyValuePairsToJson(ep_device.EpMetadata())},
                    {"device",
                     {{"type", type},
                      {"vendor_id", device.VendorId()},
                      {"device_id", device.DeviceId()},
                      {"vendor", device.Vendor()},
                      {"metadata", KeyValuePairsToJson(device.Metadata())}}}});
  }
  return json;
}

// Serializes JSON as indented text, replacing invalid UTF-8, which EP-supplied strings and OS error messages may
// contain, rather than throwing.
std::string DumpJson(const Json& json) { return json.dump(2, ' ', false, Json::error_handler_t::replace); }

// A plugin EP, on EP devices of a registered plugin library.
class PluginEpCaseRunner : public EpCaseRunner {
 public:
  PluginEpCaseRunner(Ort::Env& env, const Profile& profile, std::vector<Ort::ConstEpDevice> devices)
      : EpCaseRunner(profile.ep_name, profile.skips),
        env_(env),
        options_(profile.options.begin(), profile.options.end()),
        devices_(std::move(devices)) {}

 private:
  Result<SessionOrSkip> CreateSession(const Case& test_case, const SessionSettings& settings) override {
    return CreateOrtSession(env_, test_case, settings, devices_, options_);
  }

  Ort::Env& env_;
  std::unordered_map<std::string, std::string> options_;
  std::vector<Ort::ConstEpDevice> devices_;
};

// Writes the output and checks that it was written, since it is the run's result.
void WriteOutput(std::ostream& stream, std::string_view text, std::string_view description) {
  stream << text << '\n'
         << std::flush;
  if (!stream) {
    throw std::runtime_error("Cannot write " + std::string(description));
  }
}

int Main(int argc, char** argv) try {
  const auto arguments = ParseArguments(argc, argv);
  if (arguments.help) {
    std::cout << HelpText(kOrtApiVersion);
    return 0;
  }

  Runtime runtime(arguments.runtime);
  Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "ep_op_conformance");

  auto profile = LoadProfile(arguments.profile);
  ThrowIfError(profile);
  if (!profile.Value().plugin) {
    throw std::runtime_error("The runner tests plugin EPs; built-in EPs are tested by ONNX Runtime's own tests");
  }

  std::set<const OrtEpDevice*> ep_devices_before_registration;
  for (const auto& device : env.GetEpDevices()) {
    ep_devices_before_registration.insert(device);
  }

  EpLibraryRegistration plugin_registration(env, profile.Value().plugin->registration_name,
                                            fs::absolute(arguments.ep_library).c_str());

  // The EP's EP devices that the library adds, in the order that --ep-device-indices and --list-ep-devices use.
  std::vector<Ort::ConstEpDevice> ep_devices;
  for (const auto& device : env.GetEpDevices()) {
    if (!ep_devices_before_registration.contains(device) && profile.Value().ep_name == device.EpName()) {
      ep_devices.push_back(device);
    }
  }

  if (ep_devices.empty()) {
    throw std::runtime_error("No EP devices available for " + profile.Value().ep_name + " EP");
  }

  if (arguments.list_ep_devices) {
    WriteOutput(std::cout, DumpJson(EpDevicesToJson(ep_devices)), "the EP device list to stdout");
    ep_devices.clear();
    plugin_registration.Unregister();
    return 0;
  }

  bool passed = false;
  {
    // Scoped so that the runner and its EP devices are gone before the library is unregistered.
    PluginEpCaseRunner runner(env, profile.Value(),
                              SelectEpDevices(std::move(ep_devices), profile.Value().ep_name,
                                              arguments.ep_device_indices));

    auto cases = LoadCases(arguments.cases);
    ThrowIfError(cases);
    const auto report = runner.RunAll(cases.Value());

    // A run that executed no case, because every selected case was skipped, tested nothing and does not pass.
    passed = report.IsOK() && report.passed > 0;

    auto json = ToJson(report);
    json["status"] = passed ? "PASS" : "FAIL";
    json["runtime_version"] = runtime.version;
    json["profile"] = profile.Value().json;
    const auto text = DumpJson(json);

    if (arguments.report) {
      std::ofstream file(*arguments.report, std::ios::binary | std::ios::trunc);
      WriteOutput(file, text, "the report to " + PathToUtf8(*arguments.report));
    } else {
      WriteOutput(std::cout, text, "the report to stdout");
    }

    std::cerr << (passed ? "PASS" : "FAIL") << ": " << report.passed << " passed, " << report.failed << " failed, "
              << report.skipped << " skipped, " << report.unmatched_skips.size() << " unmatched skips" << std::endl;
  }

  plugin_registration.Unregister();
  return passed ? 0 : 1;
} catch (const ort_ep_op_conformance::UsageError& error) {
  std::cerr << error.what() << '\n'
            << ort_ep_op_conformance::kUsage << "\nRun with --help for details.\n";
  return 2;
} catch (const std::exception& error) {
  std::cerr << error.what() << '\n';
  return 2;
}

}  // namespace
}  // namespace ort_ep_op_conformance

#ifdef _WIN32
int wmain(int argc, wchar_t** wide_argv) {
  // Windows passes main's arguments in the active code page, which cannot represent every path. Take them as UTF-16
  // instead and convert them to UTF-8, as ParseArguments expects.
  std::vector<std::string> arguments;
  std::vector<char*> argv;
  try {
    for (int index = 0; index < argc; ++index) {
      arguments.push_back(ort_ep_op_conformance::PathToUtf8(wide_argv[index]));
    }
    for (auto& argument : arguments) {
      argv.push_back(argument.data());
    }
    argv.push_back(nullptr);
  } catch (const std::exception& error) {
    std::cerr << "Cannot read the command line: " << error.what() << '\n';
    return 2;
  }

  return ort_ep_op_conformance::Main(argc, argv.data());
}
#else
int main(int argc, char** argv) {
  return ort_ep_op_conformance::Main(argc, argv);
}
#endif
