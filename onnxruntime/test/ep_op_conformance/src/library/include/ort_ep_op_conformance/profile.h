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
#include <vector>

#include "ort_ep_op_conformance/case.h"
#include "ort_ep_op_conformance/status.h"

namespace ort_ep_op_conformance {

// A reason to skip cases on an EP: one case, selected by its ID, or every case of an operator, selected by the domain
// and operator parts of generated case IDs.
struct Skip {
  std::string case_id;  // Set for a case skip.
  std::string domain;   // Set, with op_type, for an operator skip.
  std::string op_type;
  std::string reason;
};
using Skips = std::vector<Skip>;

// How to register a plugin EP library and select its device. The library's location is supplied by the host.
struct PluginEp {
  std::string registration_name;
  size_t device_index{};
};

// How to test an EP: which EP, its options, and the cases to skip.
struct Profile {
  std::string ep_name;
  std::map<std::string, std::string> options;  // EP-specific provider options.
  Skips skips;
  std::optional<PluginEp> plugin;  // Set for plugin EPs; unset for built-in EPs.
  Json json;                       // The profile as written, for reports.
};

// Parses a profile from its JSON form, or returns an error if it's invalid.
Result<Profile> ParseProfile(const Json& json);

// Reads and parses a profile file. Errors name the file.
Result<Profile> LoadProfile(const std::filesystem::path& path);

}  // namespace ort_ep_op_conformance
