// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// Public header of the EP op conformance library: EP profiles.
//
// A profile is a JSON file that names the EP to test and how to select it, along with the cases to skip on it. It
// contains nothing specific to a platform or machine: hosts supply file locations, such as a plugin EP's library. See
// onnxruntime/test/ep_op_conformance/docs/TEST_CONTRACTS.md in the ONNX Runtime repository for the format. Hosts
// decide which profiles they support; for example, the standalone runner accepts only plugin EPs, and
// onnxruntime_provider_test accepts only built-in EPs.

#pragma once

#include <cstddef>
#include <filesystem>
#include <map>
#include <optional>
#include <string>

#include "ort_ep_op_conformance/case.h"
#include "ort_ep_op_conformance/status.h"

namespace ort_ep_op_conformance {

// How to register a plugin EP library and select its device. The library's location is supplied by the host.
struct PluginEp {
  std::string registration_name;
  size_t device_index{};
};

struct Profile {
  std::string ep_name;
  std::map<std::string, std::string> options;  // EP-specific provider options.
  Skips skips;
  std::optional<PluginEp> plugin;  // Set for plugin EPs; unset for built-in EPs.
  Json json;                       // The profile as written, for reports.
};

// Validates a profile.
Result<Profile> ParseProfile(const Json& json);

// Reads and validates a profile file. Errors identify the file.
Result<Profile> LoadProfile(const std::filesystem::path& path);

}  // namespace ort_ep_op_conformance
