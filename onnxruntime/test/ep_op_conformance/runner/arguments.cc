// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "arguments.h"

#include <map>
#include <string_view>

#include "ort_ep_op_conformance/utf8_path.h"

namespace ort_ep_op_conformance {

namespace fs = std::filesystem;

std::string HelpText(uint32_t ort_api_version) {
  const auto api_version = std::to_string(ort_api_version);
  return std::string(kUsage) +
         "\n"
         "\n"
         "Runs EP op conformance cases on a plugin execution provider (EP). Each case runs its model on the EP and\n"
         "compares the outputs with the expected outputs. Every node must be assigned to the EP; falling back to the\n"
         "CPU EP is not allowed. Built-in EPs are tested by ONNX Runtime's own tests, not by this runner.\n"
         "\n"
         "Options:\n"
         "  --runtime PATH   ONNX Runtime shared library to test with (for example onnxruntime.dll or\n"
         "                   libonnxruntime.so). It must support ORT API version " +
         api_version +
         " or later.\n"
         "  --ep-library PATH\n"
         "                   The plugin EP library to test (for example my_ep.dll or libmy_ep.so).\n"
         "  --profile PATH   Plugin EP profile (JSON) naming the EP, how to select it, provider options, and cases\n"
         "                   to skip.\n"
         "  --cases PATH     A generated case directory, or a directory containing case directories.\n"
         "  --report PATH    Write the JSON report to PATH. Without it, the report is written to stdout.\n"
         "  -h, --help       Show this help and exit.\n"
         "\n"
         "Exit codes:\n"
         "  0  At least one case ran, and no case failed.\n"
         "  1  A case failed, or every selected case was skipped.\n"
         "  2  Invalid arguments, profile, or cases, or another setup or report-writing error. A valid report is not\n"
         "     guaranteed.\n"
         "\n"
         "Examples:\n"
         "  ep_op_conformance_test_runner --runtime onnxruntime.dll --ep-library my_ep.dll --profile my_ep.json \\\n"
         "      --cases cases\n"
         "  ep_op_conformance_test_runner --runtime onnxruntime.dll --ep-library my_ep.dll --profile my_ep.json \\\n"
         "      --cases cases --report report.json\n"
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

  std::map<std::string, fs::path> values;
  for (int index = 1; index < argc; ++index) {
    const std::string option(argv[index]);
    if (option != "--runtime" && option != "--ep-library" && option != "--profile" && option != "--cases" &&
        option != "--report") {
      throw UsageError("Unknown argument: " + option);
    }
    if (index + 1 >= argc) {
      throw UsageError("Missing value for " + option);
    }
    if (!values.emplace(option, PathFromUtf8(argv[++index])).second) {
      throw UsageError("Duplicate argument: " + option);
    }
  }
  for (const char* required : {"--runtime", "--ep-library", "--profile", "--cases"}) {
    if (!values.count(required)) {
      throw UsageError(std::string("Missing required argument: ") + required);
    }
  }
  arguments.runtime = values.at("--runtime");
  arguments.ep_library = values.at("--ep-library");
  arguments.profile = values.at("--profile");
  arguments.cases = values.at("--cases");
  if (const auto report = values.find("--report"); report != values.end()) {
    arguments.report = report->second;
  }
  return arguments;
}

}  // namespace ort_ep_op_conformance
