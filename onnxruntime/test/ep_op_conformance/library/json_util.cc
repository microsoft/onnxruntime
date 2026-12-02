// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "json_util.h"

#include <fstream>
#include <sstream>

#include "ort_ep_op_conformance/utf8_path.h"

namespace ort_ep_op_conformance {

Result<std::string> ReadFile(const std::filesystem::path& path) {
  std::ifstream stream(path, std::ios::binary);
  if (!stream) {
    return Status::Error("Cannot open " + PathToUtf8(path));
  }
  std::ostringstream contents;
  contents << stream.rdbuf();
  if (stream.bad()) {
    return Status::Error("Cannot read " + PathToUtf8(path));
  }
  return contents.str();
}

Status WriteFile(const std::filesystem::path& path, const std::string& bytes) {
  std::ofstream stream(path, std::ios::binary | std::ios::trunc);
  stream.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
  stream.close();
  if (!stream) {
    return Status::Error("Cannot write " + PathToUtf8(path));
  }
  return Status();
}

Result<Json> ParseJson(const std::string& text, const std::string& description) {
  auto json = Json::parse(text, nullptr, /*allow_exceptions*/ false);
  if (json.is_discarded()) {
    return Status::Error("Invalid JSON: " + description);
  }
  return json;
}

const Json* Field(const Json& object, const char* name) {
  const auto field = object.find(name);
  return field == object.end() ? nullptr : &*field;
}

Status CheckFields(const Json& object, const std::set<std::string>& allowed) {
  if (!object.is_object()) {
    return Status::Error("Expected JSON object");
  }
  for (const auto& [key, value] : object.items()) {
    static_cast<void>(value);
    if (!allowed.count(key)) {
      return Status::Error("Unsupported field: " + key);
    }
  }
  return Status();
}

Status RequireFields(const Json& object, const std::set<std::string>& required) {
  for (const auto& name : required) {
    if (!object.contains(name)) {
      return Status::Error("Missing field: " + name);
    }
  }
  return Status();
}

}  // namespace ort_ep_op_conformance
