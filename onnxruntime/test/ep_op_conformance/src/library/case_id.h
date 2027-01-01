// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// Internal to the EP op conformance library: case ID parsing.

#pragma once

#include <optional>
#include <string_view>

namespace ort_ep_op_conformance {

// The parts of a case ID, <domain>.<operator>.opset<version>.<variant>, as views into the parsed ID.
struct CaseIdParts {
  std::string_view domain;
  std::string_view op_type;
  std::string_view opset_version;  // The version's decimal digits, without the "opset" prefix.
  std::string_view variant;
};

// Parses a case ID, <domain>.<operator>.opset<version>.<variant>, as defined in docs/TEST_CONTRACTS.md. Returns nothing
// for an invalid ID.
std::optional<CaseIdParts> ParseCaseId(std::string_view id);

}  // namespace ort_ep_op_conformance
