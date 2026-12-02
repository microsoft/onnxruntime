// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// Standalone EP op conformance runner: runs generated cases on a plugin EP, or on the CPU EP as a baseline, through
// the public API of an ORT runtime loaded at run time.

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <onnxruntime_cxx_api.h>

#include "ort_ep_op_conformance/case.h"
#include "ort_ep_op_conformance/ep_case_runner.h"
#include "ort_ep_op_conformance/profile.h"
#include "ort_ep_op_conformance/report.h"
#include "ort_ep_op_conformance/utf8_path.h"

#include "arguments.h"

#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace ort_ep_op_conformance {
namespace {

namespace fs = std::filesystem;

// The ORT API version of the bundled headers, which the runner is built against. The runtime under test must support
// it.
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
  if (!status.ok()) {
    throw std::runtime_error(status.message());
  }
}

template <typename T>
void ThrowIfError(const Result<T>& result) {
  if (!result.ok()) {
    ThrowIfError(result.status());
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

// Creates a session through the public API. Without devices, ORT's default CPU EP runs the model.
Result<std::unique_ptr<CaseSession>> CreateOrtSession(Ort::Env& env, const Case& test_case,
                                                      const SessionSettings& settings,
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
    if (!devices.empty()) {
      session_options.AppendExecutionProvider_V2(env, devices, options);
    }
    Ort::Session session(env, test_case.model.data(), test_case.model.size(), session_options);
    return std::unique_ptr<CaseSession>(std::make_unique<OrtCaseSession>(std::move(session)));
  } catch (const std::exception& error) {
    return Status::Error(error.what());
  }
}

// The built-in CPU EP, as a baseline.
class CpuEpCaseRunner : public EpCaseRunner {
 public:
  CpuEpCaseRunner(Ort::Env& env, const Profile& profile) : EpCaseRunner(profile.ep_name, profile.skips), env_(env) {
    if (profile.ep_name != "CPUExecutionProvider") {
      throw std::runtime_error("Built-in target is unavailable: " + profile.ep_name +
                               "; the runner supports plugin EPs and the built-in CPU EP");
    }
    if (!profile.options.empty()) {
      throw std::runtime_error("CPU target does not accept provider options");
    }
  }

 private:
  Result<std::unique_ptr<CaseSession>> CreateSession(const Case& test_case,
                                                     const SessionSettings& settings) override {
    return CreateOrtSession(env_, test_case, settings, {}, {});
  }

  Ort::Env& env_;
};

// A plugin EP, loaded from the profile's library.
class PluginEpCaseRunner : public EpCaseRunner {
 public:
  PluginEpCaseRunner(Ort::Env& env, const Profile& profile)
      : EpCaseRunner(profile.ep_name, profile.skips),
        env_(env),
        options_(profile.options.begin(), profile.options.end()) {
    const auto& plugin = *profile.plugin;
    std::set<const OrtEpDevice*> existing_devices;
    for (const auto& device : env.GetEpDevices()) {
      existing_devices.insert(device);
    }

    env.RegisterExecutionProviderLibrary(plugin.registration_name.c_str(), fs::absolute(plugin.path).c_str());
    std::vector<Ort::ConstEpDevice> matching;
    for (const auto& device : env.GetEpDevices()) {
      if (!existing_devices.count(device) && profile.ep_name == device.EpName()) {
        matching.push_back(device);
      }
    }

    if (plugin.device_index >= matching.size()) {
      throw std::runtime_error("Requested plugin device is unavailable");
    }
    devices_.push_back(matching[plugin.device_index]);
  }

 private:
  Result<std::unique_ptr<CaseSession>> CreateSession(const Case& test_case,
                                                     const SessionSettings& settings) override {
    return CreateOrtSession(env_, test_case, settings, devices_, options_);
  }

  Ort::Env& env_;
  std::unordered_map<std::string, std::string> options_;
  std::vector<Ort::ConstEpDevice> devices_;
};

void WriteReport(const fs::path& path, const std::string& text) {
  std::ofstream stream(path, std::ios::binary | std::ios::trunc);
  stream << text;
  stream.close();
  if (!stream) {
    throw std::runtime_error("Cannot write " + PathToUtf8(path));
  }
}

int Main(int argc, char** argv) {
  const auto arguments = ParseArguments(argc, argv);
  if (arguments.help) {
    std::cout << HelpText(kOrtApiVersion);
    return 0;
  }

  Runtime runtime(arguments.runtime);
  Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "ep_op_conformance");
  auto profile = LoadProfile(arguments.profile);
  ThrowIfError(profile);
  std::unique_ptr<EpCaseRunner> runner;
  if (profile.value().plugin) {
    runner = std::make_unique<PluginEpCaseRunner>(env, profile.value());
  } else {
    runner = std::make_unique<CpuEpCaseRunner>(env, profile.value());
  }

  auto cases = LoadCases(arguments.cases);
  ThrowIfError(cases);
  const auto report = runner->RunAll(cases.value());

  // A run that executed no case, because every selected case was skipped, tested nothing and does not pass.
  const bool passed = report.ok() && report.passed > 0;
  auto json = ToJson(report);
  json["status"] = passed ? "PASS" : "FAIL";
  json["runtime_version"] = runtime.version;
  json["profile"] = profile.value().json;
  if (arguments.report) {
    WriteReport(*arguments.report, json.dump(2));
  } else {
    std::cout << json.dump(2) << std::endl;
    if (!std::cout) {
      throw std::runtime_error("Cannot write the report to stdout");
    }
  }
  std::cerr << (passed ? "PASS" : "FAIL") << ": " << report.passed << " passed, " << report.failed << " failed, "
            << report.skipped << " skipped, " << report.unmatched_skips.size() << " unmatched skips" << std::endl;
  return passed ? 0 : 1;
}

}  // namespace
}  // namespace ort_ep_op_conformance

namespace {

int Run(int argc, char** argv) {
  try {
    return ort_ep_op_conformance::Main(argc, argv);
  } catch (const ort_ep_op_conformance::UsageError& error) {
    std::cerr << error.what() << '\n'
              << ort_ep_op_conformance::kUsage << "\nRun with --help for details.\n";
    return 2;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 2;
  }
}

}  // namespace

#ifdef _WIN32
// Windows passes main's arguments in the active code page, which cannot represent every path. Take them as UTF-16
// instead and convert them to UTF-8, as ParseArguments expects.
int wmain(int argc, wchar_t** wide_argv) {
  std::vector<std::string> arguments;
  try {
    for (int index = 0; index < argc; ++index) {
      arguments.push_back(ort_ep_op_conformance::PathToUtf8(wide_argv[index]));
    }
  } catch (const std::exception& error) {
    std::cerr << "Invalid command line: " << error.what() << '\n';
    return 2;
  }
  std::vector<char*> argv;
  for (auto& argument : arguments) {
    argv.push_back(argument.data());
  }
  argv.push_back(nullptr);
  return Run(argc, argv.data());
}
#else
int main(int argc, char** argv) { return Run(argc, argv); }
#endif
