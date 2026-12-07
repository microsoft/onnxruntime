// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// Public header of the EP op conformance library: EP profiles.
//
// An EP profile specifies how to test a given EP. See docs/TEST_CONTRACTS.md in the EP op conformance directory for
// the format.

#pragma once

#include <cstddef>
#include <filesystem>
#include <map>
#include <optional>
#include <string>

#include "ort_ep_op_conformance/case.h"
#include "ort_ep_op_conformance/status.h"

namespace ort_ep_op_conformance {

// Skip key to the reason the matching cases are skipped on an EP. A key is a case ID, or a group of generated cases:
// <domain>.<operator>.* or <domain>.<operator>.opset<version>.*.
using Skips = std::map<std::string, std::string>;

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
