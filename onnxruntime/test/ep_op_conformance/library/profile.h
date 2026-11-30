// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <cstddef>
#include <filesystem>
#include <map>
#include <optional>
#include <string>

#include "case.h"
#include "protocol.h"

namespace ort_ep_op_conformance {

enum class TargetKind { kBuiltin,
                        kPlugin };

struct PluginLibrary {
  std::filesystem::path path;  // Resolved against the profile's directory when relative.
  std::string registration_name;
  size_t device_index{};
};

// A target profile: which EP to test and how. Hosts decide which kinds and EPs they support.
struct Profile {
  TargetKind kind{TargetKind::kBuiltin};
  std::string ep_name;
  std::map<std::string, std::string> options;
  Skips skips;
  std::optional<PluginLibrary> plugin;  // Set for plugin profiles.
  Json json;                            // The profile as written, for reports.
};

// Validates a profile's fields. Relative plugin library paths are resolved against base_directory.
Result<Profile> ParseProfile(const Json& json, const std::filesystem::path& base_directory);

// Reads and validates a profile file.
Result<Profile> LoadProfile(const std::filesystem::path& path);

}  // namespace ort_ep_op_conformance
