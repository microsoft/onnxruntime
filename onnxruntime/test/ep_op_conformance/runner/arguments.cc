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
         "Runs EP op conformance cases on one execution provider (EP): a plugin EP, or the built-in CPU EP as a\n"
         "baseline. Each case runs its model on the EP and compares the outputs with the expected outputs. Every node\n"
         "must be assigned to the EP; falling back to the CPU EP is not allowed, except when the CPU EP itself is under\n"
         "test.\n"
         "\n"
         "Options:\n"
         "  --runtime PATH   ONNX Runtime shared library to test with (for example onnxruntime.dll or\n"
         "                   libonnxruntime.so). It must support ORT API version " +
         api_version +
         " or later.\n"
         "  --profile PATH   EP profile (JSON) naming the EP, how to load it, provider options, and cases to skip.\n"
         "  --cases PATH     A generated case directory, or a directory containing case directories.\n"
         "  --report PATH    Write the JSON report to PATH. Without it, the report is written to stdout.\n"
         "  -h, --help       Show this help and exit.\n"
         "\n"
         "Exit codes:\n"
         "  0  At least one case ran, and no case failed.\n"
         "  1  A case failed, or every selected case was skipped.\n"
         "  2  Invalid arguments, profile, or cases, or another setup error. No report is written.\n"
         "\n"
         "Examples:\n"
         "  ep_op_conformance_test_runner --runtime onnxruntime.dll --profile cpu.json --cases cases\n"
         "  ep_op_conformance_test_runner --runtime onnxruntime.dll --profile my_ep.json --cases cases \\\n"
         "      --report report.json\n"
         "\n"
         "Profile and case formats: onnxruntime/test/ep_op_conformance/docs/TEST_CONTRACTS.md in the ONNX Runtime\n"
         "repository.\n";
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
    if (option != "--runtime" && option != "--profile" && option != "--cases" && option != "--report") {
      throw UsageError("Unknown argument: " + option);
    }
    if (index + 1 >= argc) {
      throw UsageError("Missing value for " + option);
    }
    if (!values.emplace(option, PathFromUtf8(argv[++index])).second) {
      throw UsageError("Duplicate argument: " + option);
    }
  }
  for (const char* required : {"--runtime", "--profile", "--cases"}) {
    if (!values.count(required)) {
      throw UsageError(std::string("Missing required argument: ") + required);
    }
  }
  arguments.runtime = values.at("--runtime");
  arguments.profile = values.at("--profile");
  arguments.cases = values.at("--cases");
  if (const auto report = values.find("--report"); report != values.end()) {
    arguments.report = report->second;
  }
  return arguments;
}

}  // namespace ort_ep_op_conformance
