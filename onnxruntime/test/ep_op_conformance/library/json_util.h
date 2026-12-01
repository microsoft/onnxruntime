// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// Internal to the EP op conformance library: file and JSON helpers. Errors are returned, never thrown.

#pragma once

#include <filesystem>
#include <set>
#include <string>

#include "ort_ep_op_conformance/case.h"
#include "ort_ep_op_conformance/status.h"

namespace ort_ep_op_conformance {

Result<std::string> ReadFile(const std::filesystem::path& path);
Status WriteFile(const std::filesystem::path& path, const std::string& bytes);

// Parses JSON text; description identifies the text in error messages.
Result<Json> ParseJson(const std::string& text, const std::string& description);

// Returns the named field of object, or nullptr if it is absent.
const Json* Field(const Json& object, const char* name);

// Rejects any field of object that is not in allowed.
Status CheckFields(const Json& object, const std::set<std::string>& allowed);

// Rejects object if any field in required is absent.
Status RequireFields(const Json& object, const std::set<std::string>& required);

}  // namespace ort_ep_op_conformance
