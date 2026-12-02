// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "ort_ep_op_conformance/profile.h"

#include <cstdint>
#include <set>
#include <utility>

#include "json_util.h"
#include "ort_ep_op_conformance/utf8_path.h"

namespace ort_ep_op_conformance {
namespace fs = std::filesystem;

namespace {

Result<std::map<std::string, std::string>> StringMap(const Json& value, const std::string& description) {
  if (!value.is_object()) {
    return Status::Error(description + " must map strings to strings");
  }
  std::map<std::string, std::string> result;
  for (const auto& [key, item] : value.items()) {
    if (!item.is_string()) {
      return Status::Error(description + " must map strings to strings");
    }
    result.emplace(key, item.get<std::string>());
  }
  return result;
}

}  // namespace

Result<Profile> ParseProfile(const Json& json, const fs::path& base_directory) {
  const std::set<std::string> common{"schema_version", "kind", "ep_name", "options", "skips"};
  std::set<std::string> all = common;
  all.insert({"library", "registration_name", "device_index"});
  EP_OP_CONFORMANCE_RETURN_IF_ERROR(CheckFields(json, all));

  const auto* version = Field(json, "schema_version");
  const auto* ep_name = Field(json, "ep_name");
  if (!version || !version->is_number_integer() || *version != 1 || !ep_name || !ep_name->is_string() ||
      ep_name->get_ref<const std::string&>().empty()) {
    return Status::Error("Invalid target profile");
  }

  Profile profile;
  profile.json = json;
  profile.ep_name = ep_name->get<std::string>();
  if (const auto* options = Field(json, "options")) {
    auto parsed = StringMap(*options, "Profile options");
    if (!parsed.ok()) {
      return parsed.status();
    }
    profile.options = std::move(parsed.value());
  }
  if (const auto* skips = Field(json, "skips")) {
    auto parsed = StringMap(*skips, "Profile skips");
    if (!parsed.ok()) {
      return parsed.status();
    }
    for (const auto& [id, reason] : parsed.value()) {
      if (id.empty() || reason.empty()) {
        return Status::Error("Skips must map case IDs to nonempty reasons");
      }
    }
    profile.skips = std::move(parsed.value());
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

  const auto* library = Field(json, "library");
  const auto* registration_name = Field(json, "registration_name");
  if (!library || !library->is_string() || library->get_ref<const std::string&>().empty() || !registration_name ||
      !registration_name->is_string() || registration_name->get_ref<const std::string&>().empty()) {
    return Status::Error("Plugin profiles require a library and registration_name");
  }
  PluginLibrary plugin;
  plugin.path = PathFromUtf8(library->get_ref<const std::string&>());
  if (plugin.path.is_relative()) {
    plugin.path = base_directory / plugin.path;
  }
  plugin.registration_name = registration_name->get<std::string>();
  if (const auto* device_index = Field(json, "device_index")) {
    if (!device_index->is_number_integer() || device_index->get<int64_t>() < 0) {
      return Status::Error("Invalid plugin device index");
    }
    plugin.device_index = device_index->get<size_t>();
  }
  profile.plugin = std::move(plugin);
  return profile;
}

Result<Profile> LoadProfile(const fs::path& path) {
  auto text = ReadFile(path);
  if (!text.ok()) {
    return text.status();
  }
  auto parsed = ParseJson(text.value(), PathToUtf8(path));
  if (!parsed.ok()) {
    return parsed.status();
  }
  auto profile = ParseProfile(parsed.value(), path.parent_path());
  if (!profile.ok()) {
    return Status::Error(PathToUtf8(path) + ": " + profile.status().message());
  }
  return profile;
}

}  // namespace ort_ep_op_conformance
