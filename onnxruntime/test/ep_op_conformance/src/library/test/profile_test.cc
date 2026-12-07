// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "ort_ep_op_conformance/profile.h"

#include <gtest/gtest.h>

namespace ort_ep_op_conformance {
namespace {

Json PluginProfile() {
  return Json{{"schema_version", 1}, {"kind", "plugin"}, {"ep_name", "ExampleEP"}, {"registration_name", "Example"}};
}

TEST(ProfileTest, PluginProfile) {
  auto json = PluginProfile();
  json["device_index"] = 2;
  json["options"] = {{"key", "value"}};
  json["skips"] = {{"case.id", "reason"}, {"ai.onnx.Mul.*", "group reason"}};
  const auto profile = ParseProfile(json);
  ASSERT_TRUE(profile.ok()) << profile.status().message();
  ASSERT_TRUE(profile.value().plugin.has_value());
  EXPECT_EQ(profile.value().ep_name, "ExampleEP");
  EXPECT_EQ(profile.value().plugin->registration_name, "Example");
  EXPECT_EQ(profile.value().plugin->device_index, 2u);
  EXPECT_EQ(profile.value().options.at("key"), "value");
  EXPECT_EQ(profile.value().skips.at("case.id"), "reason");
  EXPECT_EQ(profile.value().skips.at("ai.onnx.Mul.*"), "group reason");
}

TEST(ProfileTest, BuiltinProfile) {
  const Json json{{"schema_version", 1}, {"kind", "builtin"}, {"ep_name", "CPUExecutionProvider"}};
  const auto profile = ParseProfile(json);
  ASSERT_TRUE(profile.ok()) << profile.status().message();
  EXPECT_FALSE(profile.value().plugin.has_value());

  // The kind in the file must agree with the plugin fields.
  auto with_registration = json;
  with_registration["registration_name"] = "Example";
  EXPECT_FALSE(ParseProfile(with_registration).ok());
  auto plugin_without_registration = PluginProfile();
  plugin_without_registration.erase("registration_name");
  EXPECT_FALSE(ParseProfile(plugin_without_registration).ok());
}

TEST(ProfileTest, InvalidFieldsRejected) {
  const auto rejected = [](const char* field, const Json& value) {
    auto json = PluginProfile();
    if (value.is_null()) {
      json.erase(field);
    } else {
      json[field] = value;
    }
    return !ParseProfile(json).ok();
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
  // A wildcard may only end a key, as ".*".
  EXPECT_TRUE(rejected("skips", Json{{"*", "reason"}}));
  EXPECT_TRUE(rejected("skips", Json{{".*", "reason"}}));
  EXPECT_TRUE(rejected("skips", Json{{"*.Mul.*", "reason"}}));
  EXPECT_TRUE(rejected("skips", Json{{"ai.onnx.Mul.opset1*", "reason"}}));
  // The library's location is platform-specific, so it is supplied by the host, not the profile.
  EXPECT_TRUE(rejected("library", "plugin.dll"));
  EXPECT_TRUE(rejected("unknown", 1));
}

}  // namespace
}  // namespace ort_ep_op_conformance
