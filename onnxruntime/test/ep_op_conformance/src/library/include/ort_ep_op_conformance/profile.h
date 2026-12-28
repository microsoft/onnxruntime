// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// Public header of the EP op conformance library: EP profiles.
//
// An EP profile specifies how to test a given EP. See docs/TEST_CONTRACTS.md in the EP op conformance directory for
// the format.

#pragma once

#include <filesystem>
#include <map>
#include <optional>
#include <string>
#include <variant>
#include <vector>

#include "ort_ep_op_conformance/case.h"
#include "ort_ep_op_conformance/status.h"

namespace ort_ep_op_conformance {

// Selects the case whose ID is case_id.
struct CaseSelector {
  std::string case_id;
};

// Selects every case of an operator, by the domain and operator parts of case IDs.
struct OperatorSelector {
  std::string domain;
  std::string op_type;
};

// A reason to skip the cases that selector selects on an EP.
struct Skip {
  std::variant<CaseSelector, OperatorSelector> selector;
  std::string reason;
};
using Skips = std::vector<Skip>;

// How to register a plugin EP library. The library's location is supplied by the host.
struct PluginEp {
  std::string registration_name;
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
