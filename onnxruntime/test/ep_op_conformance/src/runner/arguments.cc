// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "runner/arguments.h"

#include <charconv>
#include <map>
#include <set>
#include <string_view>

#include "common/utf8_path.h"

namespace ort_ep_op_conformance {

namespace fs = std::filesystem;

namespace {

std::vector<size_t> ParseIndices(std::string_view text) {
  const auto invalid = [&text] { return UsageError("Invalid value for --ep-device-indices: " + std::string(text)); };
  std::vector<size_t> indices;
  std::set<size_t> seen;
  size_t start = 0;
  while (true) {
    const auto end = text.find(',', start);
    const auto item = text.substr(start, end == std::string_view::npos ? std::string_view::npos : end - start);
    size_t index{};
    const auto [next, error] = std::from_chars(item.data(), item.data() + item.size(), index);
    if (item.empty() || error != std::errc{} || next != item.data() + item.size() || !seen.insert(index).second) {
      throw invalid();
    }
    indices.push_back(index);
    if (end == std::string_view::npos) {
      return indices;
    }
    start = end + 1;
  }
}

}  // namespace

std::string HelpText(uint32_t ort_api_version) {
#if defined(_WIN32)
  constexpr const char* kExampleRuntime = "onnxruntime.dll";
  constexpr const char* kExampleEpLibrary = "my_ep.dll";
#elif defined(__APPLE__)
  constexpr const char* kExampleRuntime = "libonnxruntime.dylib";
  constexpr const char* kExampleEpLibrary = "libmy_ep.dylib";
#else
  constexpr const char* kExampleRuntime = "libonnxruntime.so";
  constexpr const char* kExampleEpLibrary = "libmy_ep.so";
#endif
  const auto api_version = std::to_string(ort_api_version);
  const auto example = std::string("  ep_op_conformance_test_runner --runtime ") + kExampleRuntime + " --ep-library " +
                       kExampleEpLibrary + " --profile my_ep.json ";
  return std::string(kUsage) +
         "\n"
         "\n"
         "Runs EP op conformance cases on a plugin execution provider (EP). Each case runs its model on the EP and\n"
         "compares the outputs with the expected outputs. Every node must be assigned to the EP; falling back to the\n"
         "CPU EP is not allowed. Built-in EPs are tested by ONNX Runtime's own tests, not by this runner.\n"
         "\n"
         "With --list-ep-devices, the runner instead lists the EP's EP devices, for choosing --ep-device-indices.\n"
         "\n"
         "Options:\n"
         "  --runtime PATH   ONNX Runtime shared library to test with (for example " +
         kExampleRuntime + "). It must\n                   support ORT API version " + api_version +
         " or later.\n"
         "  --ep-library PATH\n"
         "                   The plugin EP library to test (for example " +
         kExampleEpLibrary +
         ").\n"
         "  --profile PATH   Plugin EP profile (JSON) naming the EP, its provider options, and cases to skip.\n"
         "  --cases PATH     A case directory, containing case.json, or a cases directory, containing cases.json and\n"
         "                   the case directories it lists.\n"
         "  --ep-device-indices N[,N...]\n"
         "                   Indices of the EP devices (OrtEpDevice) to use, among the EP's EP devices in the order\n"
         "                   that ONNX Runtime lists them. Without it, the EP gets all of its EP devices.\n"
         "  --report PATH    Write the JSON report to PATH. Without it, the report is written to stdout.\n"
         "  --list-ep-devices\n"
         "                   Print the EP's EP devices as JSON, with the indices that --ep-device-indices uses, and\n"
         "                   exit without running cases.\n"
         "  -h, --help       Show this help and exit.\n"
         "\n"
         "Exit codes:\n"
         "  0  At least one case passed and none failed. With --list-ep-devices, the EP devices were listed.\n"
         "  1  A case failed, or no case passed, including an all-skipped run.\n"
         "  2  Invalid arguments, profile, or cases, or another setup or report-writing error. A valid report is not\n"
         "     guaranteed.\n"
         "\n"
         "Examples:\n" +
         example + "--cases cases\n" + example + "--cases cases --report report.json\n" + example +
         "--list-ep-devices\n"
         "\n"
         "Profile and case formats: docs/TEST_CONTRACTS.md in the EP op conformance kit, or\n"
         "onnxruntime/test/ep_op_conformance/docs/TEST_CONTRACTS.md in the ONNX Runtime repository.\n";
}

Arguments ParseArguments(int argc, char** argv) {
  Arguments arguments;
  for (int index = 1; index < argc; ++index) {
    const std::string_view argument(argv[index]);
    if (argument == "-h" || argument == "--help") {
      arguments.help = true;
      return arguments;
    }
  }

  std::map<std::string, std::string> values;
  for (int index = 1; index < argc; ++index) {
    const std::string option(argv[index]);
    if (option == "--list-ep-devices") {
      if (arguments.list_ep_devices) {
        throw UsageError("Duplicate argument: " + option);
      }
      arguments.list_ep_devices = true;
      continue;
    }
    if (option != "--runtime" && option != "--ep-library" && option != "--profile" && option != "--cases" &&
        option != "--ep-device-indices" && option != "--report") {
      throw UsageError("Unknown argument: " + option);
    }
    if (index + 1 >= argc) {
      throw UsageError("Missing value for " + option);
    }
    if (!values.emplace(option, argv[++index]).second) {
      throw UsageError("Duplicate argument: " + option);
    }
  }
  for (const char* required : {"--runtime", "--ep-library", "--profile"}) {
    if (!values.contains(required)) {
      throw UsageError(std::string("Missing required argument: ") + required);
    }
  }
  if (arguments.list_ep_devices) {
    for (const char* run_option : {"--cases", "--ep-device-indices", "--report"}) {
      if (values.contains(run_option)) {
        throw UsageError(std::string("--list-ep-devices cannot be used with ") + run_option);
      }
    }
  } else if (!values.contains("--cases")) {
    throw UsageError("Missing required argument: --cases");
  }
  arguments.runtime = PathFromUtf8(values.at("--runtime"));
  arguments.ep_library = PathFromUtf8(values.at("--ep-library"));
  arguments.profile = PathFromUtf8(values.at("--profile"));
  if (const auto cases = values.find("--cases"); cases != values.end()) {
    arguments.cases = PathFromUtf8(cases->second);
  }
  if (const auto indices = values.find("--ep-device-indices"); indices != values.end()) {
    arguments.ep_device_indices = ParseIndices(indices->second);
  }
  if (const auto report = values.find("--report"); report != values.end()) {
    arguments.report = PathFromUtf8(report->second);
  }
  return arguments;
}

}  // namespace ort_ep_op_conformance
