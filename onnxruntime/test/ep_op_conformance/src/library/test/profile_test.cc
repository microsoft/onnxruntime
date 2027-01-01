// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "ort_ep_op_conformance/profile.h"

#include <gtest/gtest.h>

#include <variant>

namespace ort_ep_op_conformance {
namespace {

Json PluginProfile() {
  return Json{{"schema_version", 1}, {"kind", "plugin"}, {"ep_name", "ExampleEP"}, {"registration_name", "Example"}};
}

TEST(ProfileTest, PluginProfile) {
  auto json = PluginProfile();
  json["options"] = {{"key", "value"}};
  json["skips"] = Json::array({Json{{"case", "case.id"}, {"reason", "reason"}},
                               Json{{"domain", "ai.onnx"}, {"operator", "Mul"}, {"reason", "operator reason"}}});
  const auto profile = ParseProfile(json);
  ASSERT_TRUE(profile.IsOK()) << profile.GetStatus().Message();
  ASSERT_TRUE(profile.Value().plugin.has_value());
  EXPECT_EQ(profile.Value().ep_name, "ExampleEP");
  EXPECT_EQ(profile.Value().plugin->registration_name, "Example");
  EXPECT_EQ(profile.Value().options.at("key"), "value");
  const auto& skips = profile.Value().skips;
  ASSERT_EQ(skips.size(), 2u);
  const auto* case_selector = std::get_if<CaseSelector>(&skips[0].selector);
  ASSERT_NE(case_selector, nullptr);
  EXPECT_EQ(case_selector->case_id, "case.id");
  EXPECT_EQ(skips[0].reason, "reason");
  const auto* operator_selector = std::get_if<OperatorSelector>(&skips[1].selector);
  ASSERT_NE(operator_selector, nullptr);
  EXPECT_EQ(operator_selector->domain, "ai.onnx");
  EXPECT_EQ(operator_selector->op_type, "Mul");
  EXPECT_EQ(skips[1].reason, "operator reason");
}

TEST(ProfileTest, BuiltinProfile) {
  const Json json{{"schema_version", 1}, {"kind", "builtin"}, {"ep_name", "CPUExecutionProvider"}};
  const auto profile = ParseProfile(json);
  ASSERT_TRUE(profile.IsOK()) << profile.GetStatus().Message();
  EXPECT_FALSE(profile.Value().plugin.has_value());

  // The kind in the file must agree with the plugin fields.
  auto with_registration = json;
  with_registration["registration_name"] = "Example";
  EXPECT_FALSE(ParseProfile(with_registration).IsOK());
  auto with_options = json;
  with_options["options"] = Json::object();
  EXPECT_EQ(ParseProfile(with_options).GetStatus().Message(), "Unsupported field: options");
  auto plugin_without_registration = PluginProfile();
  plugin_without_registration.erase("registration_name");
  EXPECT_FALSE(ParseProfile(plugin_without_registration).IsOK());
}

TEST(ProfileTest, InvalidFieldsRejected) {
  const auto rejected = [](const char* field, const Json& value) {
    auto json = PluginProfile();
    if (value.is_null()) {
      json.erase(field);
    } else {
      json[field] = value;
    }
    return !ParseProfile(json).IsOK();
  };
  EXPECT_TRUE(rejected("schema_version", 2));
  EXPECT_TRUE(rejected("ep_name", ""));
  EXPECT_TRUE(rejected("kind", "cpu"));
  EXPECT_TRUE(rejected("registration_name", nullptr));
  EXPECT_TRUE(rejected("device_index", 0));
  EXPECT_TRUE(rejected("options", Json::array()));
  const auto skip_rejected = [&rejected](std::initializer_list<Json> entries) {
    Json skips = Json::array();
    for (const auto& entry : entries) {
      skips.push_back(entry);
    }
    return rejected("skips", skips);
  };
  EXPECT_TRUE(rejected("skips", Json{{"case.id", "reason"}}));
  EXPECT_TRUE(skip_rejected({"case.id"}));
  EXPECT_TRUE(skip_rejected({Json{{"case", "case.id"}}}));
  EXPECT_TRUE(skip_rejected({Json{{"case", "case.id"}, {"reason", ""}}}));
  EXPECT_TRUE(skip_rejected({Json{{"case", ""}, {"reason", "reason"}}}));
  EXPECT_TRUE(skip_rejected({Json{{"case", 1}, {"reason", "reason"}}}));
  // A skip selects either a case, or a domain and an operator.
  EXPECT_TRUE(skip_rejected({Json{{"case", "case.id"}, {"domain", "ai.onnx"}, {"reason", "reason"}}}));
  EXPECT_TRUE(skip_rejected({Json{{"domain", "ai.onnx"}, {"reason", "reason"}}}));
  EXPECT_TRUE(skip_rejected({Json{{"operator", "Mul"}, {"reason", "reason"}}}));
  EXPECT_TRUE(skip_rejected({Json{{"domain", "ai.onnx"}, {"operator", "Mul"}, {"opset", 7}, {"reason", "reason"}}}));
  EXPECT_TRUE(skip_rejected({Json{{"case", "case.id"}, {"reason", "a"}}, Json{{"case", "case.id"}, {"reason", "b"}}}));
  // Profile strings reach the C API, which would see only the part before a NUL.
  const std::string with_nul("a\0b", 3);
  EXPECT_TRUE(rejected("ep_name", with_nul));
  EXPECT_TRUE(rejected("registration_name", with_nul));
  EXPECT_TRUE(rejected("options", Json{{with_nul, "value"}}));
  EXPECT_TRUE(rejected("options", Json{{"key", with_nul}}));
  EXPECT_TRUE(skip_rejected({Json{{"case", with_nul}, {"reason", "reason"}}}));
  EXPECT_TRUE(skip_rejected({Json{{"domain", "ai.onnx"}, {"operator", "Mul"}, {"reason", "a"}},
                             Json{{"domain", "ai.onnx"}, {"operator", "Mul"}, {"reason", "b"}}}));
  // The library's location is platform-specific, so it is supplied by the host, not the profile.
  EXPECT_TRUE(rejected("library", "plugin.dll"));
  EXPECT_TRUE(rejected("unknown", 1));
}

}  // namespace
}  // namespace ort_ep_op_conformance
