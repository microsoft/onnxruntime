// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// Command-line arguments of the standalone EP op conformance runner.

#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace ort_ep_op_conformance {

inline constexpr const char* kUsage =
    "Usage: ep_op_conformance_test_runner --runtime PATH --ep-library PATH --profile PATH --cases PATH "
    "[--ep-device-indices N[,N...]] [--report PATH]\n"
    "       ep_op_conformance_test_runner --runtime PATH --ep-library PATH --profile PATH --list-ep-devices";

// An invalid command line.
class UsageError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

struct Arguments {
  bool help{};
  bool list_ep_devices{};  // List the EP's EP devices instead of running cases.
  std::filesystem::path runtime;
  std::filesystem::path ep_library;
  std::filesystem::path profile;
  std::filesystem::path cases;
  std::optional<std::vector<size_t>> ep_device_indices;  // Unset to use all of the EP's EP devices.
  std::optional<std::filesystem::path> report;
};

// The --help text. The runtime under test must support ORT API version ort_api_version or later.
std::string HelpText(uint32_t ort_api_version);

// Parses the command line, whose arguments are UTF-8. Throws UsageError if it is invalid.
Arguments ParseArguments(int argc, char** argv);

}  // namespace ort_ep_op_conformance
