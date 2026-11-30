// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <iostream>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include <onnxruntime_cxx_api.h>

#include "case.h"
#include "protocol.h"

#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace ep_op_conformance = onnxruntime::test::ep_op_conformance;
using ep_op_conformance::Assignment;
using ep_op_conformance::Case;
using ep_op_conformance::Json;
using ep_op_conformance::PreparedCase;
using ep_op_conformance::Result;
using ep_op_conformance::Status;
using ep_op_conformance::Tensor;
namespace fs = std::filesystem;

namespace {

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
      throw std::runtime_error("Cannot load ORT runtime: " + path.string());
    }

    const auto* base = get_api_base();
    const auto* api = base->GetApi(24);
    if (!api) {
      throw std::runtime_error("ORT runtime must support API version 24");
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

class RunnerPreparedCase : public PreparedCase {
 public:
  explicit RunnerPreparedCase(Ort::Session session) : session_(std::move(session)) {}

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

  Result<std::vector<Tensor>> Run(const std::vector<Tensor>& inputs,
                                  const std::vector<std::string>& output_names) override {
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

// A plugin EP, or the built-in CPU EP as a baseline.
class RunnerTarget : public ep_op_conformance::Target {
 public:
  RunnerTarget(Ort::Env& env, const fs::path& profile_path) : env_(env) {
    auto text = ep_op_conformance::ReadFile(profile_path);
    ThrowIfError(text.ok() ? Status() : text.status());
    auto parsed = ep_op_conformance::ParseJson(text.value(), profile_path.string());
    ThrowIfError(parsed.ok() ? Status() : parsed.status());
    profile = std::move(parsed.value());
    ThrowIfError(ep_op_conformance::CheckFields(profile, {"schema_version", "kind", "ep_name", "options", "library",
                                                          "registration_name", "device_index", "skips"}));
    if (!profile.contains("schema_version") || !profile.at("schema_version").is_number_integer() ||
        profile.at("schema_version") != 1 || !profile.contains("ep_name") || !profile.at("ep_name").is_string() ||
        profile.at("ep_name").get<std::string>().empty()) {
      throw std::runtime_error("Invalid target profile");
    }
    ep_name_ = profile.at("ep_name").get<std::string>();

    if (profile.contains("options")) {
      options_ = profile.at("options").get<std::unordered_map<std::string, std::string>>();
    }
    if (profile.contains("skips")) {
      skips = profile.at("skips").get<ep_op_conformance::Skips>();
    }

    const auto kind = profile.at("kind").get<std::string>();
    if (kind == "plugin") {
      ThrowIfError(ep_op_conformance::CheckFields(profile, {"schema_version", "kind", "ep_name", "options", "skips",
                                                            "library", "registration_name", "device_index"}));
      if (profile.contains("device_index") &&
          (!profile.at("device_index").is_number_integer() || profile.at("device_index") < 0)) {
        throw std::runtime_error("Invalid plugin device index");
      }

      auto library = fs::path(profile.at("library").get<std::string>());
      if (library.is_relative()) {
        library = profile_path.parent_path() / library;
      }

      std::set<const OrtEpDevice*> existing_devices;
      for (const auto& device : env.GetEpDevices()) {
        existing_devices.insert(device);
      }

      env.RegisterExecutionProviderLibrary(profile.at("registration_name").get<std::string>().c_str(),
                                           fs::absolute(library).c_str());
      std::vector<Ort::ConstEpDevice> matching;
      for (const auto& device : env.GetEpDevices()) {
        if (!existing_devices.count(device) && ep_name_ == device.EpName()) {
          matching.push_back(device);
        }
      }

      const auto index = profile.value("device_index", size_t{0});
      if (index >= matching.size()) {
        throw std::runtime_error("Requested plugin device is unavailable");
      }
      devices_.push_back(matching[index]);
      plugin_ = true;
    } else if (kind == "builtin") {
      ThrowIfError(ep_op_conformance::CheckFields(profile, {"schema_version", "kind", "ep_name", "options", "skips"}));
      if (ep_name_ != "CPUExecutionProvider") {
        throw std::runtime_error("Built-in target is unavailable: " + ep_name_ +
                                 "; the runner supports plugin EPs and the built-in CPU EP");
      }
      if (!options_.empty()) {
        throw std::runtime_error("CPU target does not accept provider options");
      }
    } else {
      throw std::runtime_error("Unknown target kind");
    }
  }

  const std::string& EpName() const override { return ep_name_; }

  Result<std::unique_ptr<PreparedCase>> Prepare(const Case& test_case) override {
    try {
      Ort::SessionOptions options;
      if constexpr (ep_op_conformance::SessionPolicy::kDisableGraphOptimizations) {
        options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_DISABLE_ALL);
      }
      options.AddConfigEntry("session.record_ep_graph_assignment_info", "1");
      if (ep_op_conformance::SessionPolicy::DisableCpuFallback(ep_name_)) {
        options.AddConfigEntry("session.disable_cpu_ep_fallback", "1");
      }
      if (plugin_) {
        options.AppendExecutionProvider_V2(env_, devices_, options_);
      }
      Ort::Session session(env_, test_case.model.data(), test_case.model.size(), options);
      return std::unique_ptr<PreparedCase>(std::make_unique<RunnerPreparedCase>(std::move(session)));
    } catch (const std::exception& error) {
      return Status::Error(error.what());
    }
  }

  Json profile;
  ep_op_conformance::Skips skips;

 private:
  Ort::Env& env_;
  std::string ep_name_;
  std::unordered_map<std::string, std::string> options_;
  std::vector<Ort::ConstEpDevice> devices_;
  bool plugin_{};
};

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 9) {
      throw std::runtime_error("Usage: runner --runtime PATH --profile PATH --cases DIRECTORY --report PATH");
    }

    std::map<std::string, fs::path> args;
    for (int index = 1; index < argc; index += 2) {
      const std::string key(argv[index]);
      if (key != "--runtime" && key != "--profile" && key != "--cases" && key != "--report") {
        throw std::runtime_error("Unknown argument: " + key);
      }
      if (!args.emplace(key, fs::path(argv[index + 1])).second) {
        throw std::runtime_error("Duplicate argument");
      }
    }

    Runtime runtime(args.at("--runtime"));
    Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "ep_op_conformance");
    RunnerTarget target(env, args.at("--profile"));

    auto cases = ep_op_conformance::LoadCases(args.at("--cases"));
    ThrowIfError(cases.ok() ? Status() : cases.status());
    ThrowIfError(ep_op_conformance::ValidateSkips(cases.value(), target.skips));

    const auto report = ep_op_conformance::RunCases(target, cases.value(), target.skips);
    auto json = ep_op_conformance::ToJson(report);
    json["runtime_version"] = runtime.version;
    json["profile"] = target.profile;
    ThrowIfError(ep_op_conformance::WriteFile(args.at("--report"), json.dump(2)));
    std::cout << json.dump(2) << '\n';
    return report.ok() ? 0 : 1;
  } catch (const std::exception& error) {
    std::cout << error.what() << '\n';
    return 2;
  }
}
