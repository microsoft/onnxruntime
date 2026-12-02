// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "ort_ep_op_conformance/profile.h"

#include <gtest/gtest.h>

#include "ort_ep_op_conformance/utf8_path.h"

namespace ort_ep_op_conformance {
namespace {

Json PluginProfile() {
  return Json{{"schema_version", 1},
              {"kind", "plugin"},
              {"ep_name", "ExampleEP"},
              {"library", "plugin.dll"},
              {"registration_name", "Example"}};
}

TEST(ProfileTest, PluginProfile) {
  auto json = PluginProfile();
  json["device_index"] = 2;
  json["options"] = {{"key", "value"}};
  json["skips"] = {{"case.id", "reason"}};
  const auto profile = ParseProfile(json, "profiles");
  ASSERT_TRUE(profile.ok()) << profile.status().message();
  ASSERT_TRUE(profile.value().plugin.has_value());
  EXPECT_EQ(profile.value().ep_name, "ExampleEP");
  EXPECT_EQ(profile.value().plugin->path, std::filesystem::path("profiles") / "plugin.dll");
  EXPECT_EQ(profile.value().plugin->registration_name, "Example");
  EXPECT_EQ(profile.value().plugin->device_index, 2u);
  EXPECT_EQ(profile.value().options.at("key"), "value");
  EXPECT_EQ(profile.value().skips.at("case.id"), "reason");
}

TEST(ProfileTest, LibraryPathIsUtf8) {
  auto json = PluginProfile();
  json["library"] = "\x63\x61\x66\xC3\xA9/\xE4\xB8\xAD.dll";  // UTF-8 for "café/中.dll"
  const auto profile = ParseProfile(json, "");
  ASSERT_TRUE(profile.ok()) << profile.status().message();
  EXPECT_EQ(profile.value().plugin->path, std::filesystem::path(u8"caf\u00e9") / u8"\u4e2d.dll");
  EXPECT_EQ(PathToUtf8(profile.value().plugin->path.filename()), "\xE4\xB8\xAD.dll");
}

TEST(ProfileTest, BuiltinProfile) {
  const Json json{{"schema_version", 1}, {"kind", "builtin"}, {"ep_name", "CPUExecutionProvider"}};
  const auto profile = ParseProfile(json, "");
  ASSERT_TRUE(profile.ok()) << profile.status().message();
  EXPECT_FALSE(profile.value().plugin.has_value());

  // The kind in the file must agree with the plugin fields.
  auto with_library = json;
  with_library["library"] = "plugin.dll";
  EXPECT_FALSE(ParseProfile(with_library, "").ok());
  auto plugin_without_library = PluginProfile();
  plugin_without_library.erase("library");
  EXPECT_FALSE(ParseProfile(plugin_without_library, "").ok());
}

TEST(ProfileTest, InvalidFieldsRejected) {
  const auto rejected = [](const char* field, const Json& value) {
    auto json = PluginProfile();
    if (value.is_null()) {
      json.erase(field);
    } else {
      json[field] = value;
    }
    return !ParseProfile(json, "").ok();
  };
  EXPECT_TRUE(rejected("schema_version", 2));
  EXPECT_TRUE(rejected("ep_name", ""));
  EXPECT_TRUE(rejected("kind", "cpu"));
  EXPECT_TRUE(rejected("registration_name", nullptr));
  EXPECT_TRUE(rejected("device_index", -1));
  EXPECT_TRUE(rejected("options", Json::array()));
  EXPECT_TRUE(rejected("skips", Json{{"case.id", 1}}));
  EXPECT_TRUE(rejected("skips", Json{{"case.id", ""}}));
  EXPECT_TRUE(rejected("skips", Json{{"", "reason"}}));
  EXPECT_TRUE(rejected("unknown", 1));
}

}  // namespace
}  // namespace ort_ep_op_conformance
