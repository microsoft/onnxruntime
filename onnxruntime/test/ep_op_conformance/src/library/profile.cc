// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "ort_ep_op_conformance/profile.h"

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
    Skip skip;
    skip.reason = text("reason");
    if (skip.reason.empty()) {
      return invalid("each skip needs a reason");
    }
    const auto case_id = text("case");
    const auto domain = text("domain");
    const auto op_type = text("operator");
    if (!case_id.empty() && domain.empty() && op_type.empty()) {
      if (!cases.insert(case_id).second) {
        return invalid("duplicate skip for " + case_id);
      }
      // case_id may be any ID, not only a valid case ID, so that a profile used with several kit versions can skip a
      // case that only a newer kit has, even if that kit extends the case ID format. Such a skip selects no case.
      skip.selector = CaseSelector{case_id};
    } else if (case_id.empty() && !domain.empty() && !op_type.empty()) {
      if (!operators.emplace(domain, op_type).second) {
        return invalid("duplicate skip for " + domain + " " + op_type);
      }
      skip.selector = OperatorSelector{domain, op_type};
    } else {
      return invalid("each skip selects either a case, or a domain and an operator");
    }
    skips.push_back(std::move(skip));
  }
  return skips;
}

}  // namespace

Result<Profile> ParseProfile(const Json& json) {
  // The kind is explicit in the file so that a stray or missing plugin field is an error rather than a silent change
  // of kind; in Profile, the presence of plugin represents it.
  const auto* kind = Field(json, "kind");
  const bool is_plugin = kind && *kind == "plugin";
  if (!is_plugin && !(kind && *kind == "builtin")) {
    return Status::Error("Unknown EP profile kind");
  }

  // The conformance host creates built-in EPs with default options and can't apply profile options yet, so built-in
  // EP profiles can't have them.
  const std::set<std::string> builtin_fields{"schema_version", "kind", "ep_name", "skips"};
  const std::set<std::string> plugin_fields{"schema_version", "kind", "ep_name",
                                            "skips", "options", "registration_name"};
  EP_OP_CONFORMANCE_RETURN_IF_ERROR(CheckFields(json, is_plugin ? plugin_fields : builtin_fields));

  const auto* version = Field(json, "schema_version");
  const auto* ep_name = Field(json, "ep_name");
  if (!version || !version->is_number_integer() || *version != 1 || !ep_name || !ep_name->is_string() ||
      ep_name->get_ref<const std::string&>().empty() || HasNul(ep_name->get_ref<const std::string&>())) {
    return Status::Error("Invalid EP profile");
  }

  Profile profile;
  profile.json = json;
  profile.ep_name = ep_name->get<std::string>();
  if (const auto* skips = Field(json, "skips")) {
    auto parsed = ParseSkips(*skips);
    if (!parsed.IsOK()) {
      return parsed.GetStatus();
    }
    profile.skips = std::move(parsed.Value());
  }

  if (!is_plugin) {
    return profile;
  }

  const auto* registration_name = Field(json, "registration_name");
  if (!registration_name || !registration_name->is_string() ||
      registration_name->get_ref<const std::string&>().empty() ||
      HasNul(registration_name->get_ref<const std::string&>())) {
    return Status::Error("Plugin EP profiles require a registration_name");
  }
  if (const auto* options = Field(json, "options")) {
    auto parsed = StringMap(*options, "Profile options");
    if (!parsed.IsOK()) {
      return parsed.GetStatus();
    }
    profile.options = std::move(parsed.Value());
  }
  PluginEp plugin;
  plugin.registration_name = registration_name->get<std::string>();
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
