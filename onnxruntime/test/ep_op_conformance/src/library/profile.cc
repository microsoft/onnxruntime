// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "ort_ep_op_conformance/profile.h"

#include <cstdint>
#include <limits>
#include <set>
#include <utility>

#include "common/utf8_path.h"
#include "library/json_util.h"

namespace ort_ep_op_conformance {
namespace fs = std::filesystem;

namespace {

// Profile strings are passed to the C API, which would see only the part before an embedded NUL.
bool HasNul(const std::string& text) { return text.find('\0') != std::string::npos; }

Result<std::map<std::string, std::string>> StringMap(const Json& value, const std::string& description) {
  if (!value.is_object()) {
    return Status::Error(description + " must map strings to strings");
  }
  std::map<std::string, std::string> result;
  for (const auto& [key, item] : value.items()) {
    if (!item.is_string() || HasNul(key) || HasNul(item.get_ref<const std::string&>())) {
      return Status::Error(description + " must map strings without NUL characters to strings");
    }
    result.emplace(key, item.get<std::string>());
  }
  return result;
}

Result<Skips> ParseSkips(const Json& value) {
  const auto invalid = [](const std::string& detail) { return Status::Error("Invalid profile skip: " + detail); };
  if (!value.is_array()) {
    return invalid("skips must be an array of objects");
  }
  Skips skips;
  std::set<std::string> cases;
  std::set<std::pair<std::string, std::string>> operators;
  for (const auto& entry : value) {
    if (!entry.is_object()) {
      return invalid("skips must be an array of objects");
    }
    EP_OP_CONFORMANCE_RETURN_IF_ERROR(CheckFields(entry, {"case", "domain", "operator", "reason"}));
    std::map<std::string, std::string> fields;
    for (const auto& [name, field] : entry.items()) {
      if (!field.is_string() || field.get_ref<const std::string&>().empty() ||
          HasNul(field.get_ref<const std::string&>())) {
        return invalid(name + " must be a nonempty string without NUL characters");
      }
      fields.emplace(name, field.get<std::string>());
    }
    const auto text = [&fields](const char* name) {
      const auto field = fields.find(name);
      return field == fields.end() ? std::string() : field->second;
    };
    Skip skip{text("case"), text("domain"), text("operator"), text("reason")};
    if (skip.reason.empty()) {
      return invalid("each skip needs a reason");
    }
    const bool has_case = !skip.case_id.empty();
    if (has_case ? !skip.domain.empty() || !skip.op_type.empty() : skip.domain.empty() || skip.op_type.empty()) {
      return invalid("each skip selects either a case, or a domain and an operator");
    }
    if (has_case ? !cases.insert(skip.case_id).second : !operators.emplace(skip.domain, skip.op_type).second) {
      return invalid("duplicate skip for " + (has_case ? skip.case_id : skip.domain + " " + skip.op_type));
    }
    skips.push_back(std::move(skip));
  }
  return skips;
}

}  // namespace

Result<Profile> ParseProfile(const Json& json) {
  const std::set<std::string> common{"schema_version", "kind", "ep_name", "options", "skips"};
  std::set<std::string> all = common;
  all.insert({"registration_name", "device_index"});
  EP_OP_CONFORMANCE_RETURN_IF_ERROR(CheckFields(json, all));

  const auto* version = Field(json, "schema_version");
  const auto* ep_name = Field(json, "ep_name");
  if (!version || !version->is_number_integer() || *version != 1 || !ep_name || !ep_name->is_string() ||
      ep_name->get_ref<const std::string&>().empty() || HasNul(ep_name->get_ref<const std::string&>())) {
    return Status::Error("Invalid target profile");
  }

  Profile profile;
  profile.json = json;
  profile.ep_name = ep_name->get<std::string>();
  if (const auto* options = Field(json, "options")) {
    auto parsed = StringMap(*options, "Profile options");
    if (!parsed.IsOK()) {
      return parsed.GetStatus();
    }
    profile.options = std::move(parsed.Value());
  }
  if (const auto* skips = Field(json, "skips")) {
    auto parsed = ParseSkips(*skips);
    if (!parsed.IsOK()) {
      return parsed.GetStatus();
    }
    profile.skips = std::move(parsed.Value());
  }

  // The kind is explicit in the file so that a stray or missing plugin field is an error rather than a silent change
  // of kind; in Profile, the presence of plugin represents it.
  const auto* kind = Field(json, "kind");
  if (kind && *kind == "builtin") {
    EP_OP_CONFORMANCE_RETURN_IF_ERROR(CheckFields(json, common));
    return profile;
  }
  if (!kind || *kind != "plugin") {
    return Status::Error("Unknown target kind");
  }

  const auto* registration_name = Field(json, "registration_name");
  if (!registration_name || !registration_name->is_string() ||
      registration_name->get_ref<const std::string&>().empty() ||
      HasNul(registration_name->get_ref<const std::string&>())) {
    return Status::Error("Plugin profiles require a registration_name");
  }
  PluginEp plugin;
  plugin.registration_name = registration_name->get<std::string>();
  if (const auto* device_index = Field(json, "device_index")) {
    if (!device_index->is_number_integer() || device_index->get<int64_t>() < 0) {
      return Status::Error("Invalid plugin device index");
    }
    // On 32-bit platforms, an index can exceed size_t; narrowing it would select a different device.
    const auto index = device_index->get<uint64_t>();
    if constexpr (sizeof(size_t) < sizeof(uint64_t)) {
      if (index > std::numeric_limits<size_t>::max()) {
        return Status::Error("Invalid plugin device index");
      }
    }
    plugin.device_index = static_cast<size_t>(index);
  }
  profile.plugin = std::move(plugin);
  return profile;
}

Result<Profile> LoadProfile(const fs::path& path) {
  auto text = ReadFile(path);
  if (!text.IsOK()) {
    return text.GetStatus();
  }
  auto parsed = ParseJson(text.Value(), PathToUtf8(path));
  if (!parsed.IsOK()) {
    return parsed.GetStatus();
  }
  auto profile = ParseProfile(parsed.Value());
  if (!profile.IsOK()) {
    return Status::Error(PathToUtf8(path) + ": " + profile.GetStatus().Message());
  }
  return profile;
}

}  // namespace ort_ep_op_conformance
