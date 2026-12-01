// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// Public header of the EP op conformance library: EP profiles.
//
// A profile is a JSON file that names the EP to test and how to obtain it, along with the cases to skip on it. See
// onnxruntime/test/ep_op_conformance/docs/TEST_CONTRACTS.md in the ONNX Runtime repository for the format. Hosts
// decide which profiles they support; for example, the standalone runner accepts plugin EPs and the CPU EP, and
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

// How to load a plugin EP library and select its device.
struct PluginLibrary {
  std::filesystem::path path;  // Resolved against the profile's directory when relative.
  std::string registration_name;
  size_t device_index{};
};

struct Profile {
  std::string ep_name;
  std::map<std::string, std::string> options;  // EP-specific provider options.
  Skips skips;
  std::optional<PluginLibrary> plugin;  // Set for plugin EPs; unset for built-in EPs.
  Json json;                            // The profile as written, for reports.
};

// Validates a profile. Relative plugin library paths are resolved against base_directory.
Result<Profile> ParseProfile(const Json& json, const std::filesystem::path& base_directory);

// Reads and validates a profile file. Errors identify the file.
Result<Profile> LoadProfile(const std::filesystem::path& path);

}  // namespace ort_ep_op_conformance
