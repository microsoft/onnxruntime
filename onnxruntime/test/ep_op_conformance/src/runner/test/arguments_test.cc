// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "runner/arguments.h"

#include <gtest/gtest.h>

#include <filesystem>
#include <string>
#include <utility>
#include <vector>

namespace ort_ep_op_conformance {
namespace {

Arguments Parse(std::vector<std::string> arguments) {
  arguments.insert(arguments.begin(), "ep_op_conformance_test_runner");
  std::vector<char*> argv;
  for (auto& argument : arguments) {
    argv.push_back(argument.data());
  }
  return ParseArguments(static_cast<int>(argv.size()), argv.data());
}

std::string UsageErrorMessage(std::vector<std::string> arguments) {
  try {
    Parse(std::move(arguments));
  } catch (const UsageError& error) {
    return error.what();
  }
  return "";
}

TEST(ArgumentsTest, ParsesOptionsInAnyOrder) {
  auto arguments = Parse({"--cases", "c", "--ep-library", "e", "--runtime", "r", "--profile", "p"});
  EXPECT_FALSE(arguments.help);
  EXPECT_EQ(arguments.runtime, "r");
  EXPECT_EQ(arguments.ep_library, "e");
  EXPECT_EQ(arguments.profile, "p");
  EXPECT_EQ(arguments.cases, "c");
  EXPECT_FALSE(arguments.report);

  arguments = Parse({"--runtime", "r", "--ep-library", "e", "--profile", "p", "--cases", "c", "--report", "out.json"});
  ASSERT_TRUE(arguments.report);
  EXPECT_EQ(*arguments.report, "out.json");
}

TEST(ArgumentsTest, ParsesEpDeviceIndices) {
  const std::vector<std::string> required{"--runtime", "r", "--ep-library", "e", "--profile", "p", "--cases", "c"};
  const auto with = [&required](const std::string& value) {
    auto arguments = required;
    arguments.insert(arguments.end(), {"--ep-device-indices", value});
    return arguments;
  };
  EXPECT_FALSE(Parse(required).ep_device_indices);
  EXPECT_EQ(Parse(with("1")).ep_device_indices, std::vector<size_t>{1});
  EXPECT_EQ(Parse(with("2,0")).ep_device_indices, (std::vector<size_t>{2, 0}));
  for (const auto* invalid : {"", ",", "1,", ",1", "a", "-1", "+1", " 1", "1 ", "1,1", "99999999999999999999999"}) {
    EXPECT_EQ(UsageErrorMessage(with(invalid)), std::string("Invalid value for --ep-device-indices: ") + invalid)
        << invalid;
  }
}

TEST(ArgumentsTest, ParsesListEpDevices) {
  const std::vector<std::string> base{"--runtime", "r", "--ep-library", "e", "--profile", "p", "--list-ep-devices"};
  const auto arguments = Parse(base);
  EXPECT_TRUE(arguments.list_ep_devices);
  EXPECT_EQ(arguments.profile, "p");
  EXPECT_FALSE(Parse({"--runtime", "r", "--ep-library", "e", "--profile", "p", "--cases", "c"}).list_ep_devices);

  const auto with = [&base](std::vector<std::string> extra) {
    auto arguments = base;
    arguments.insert(arguments.end(), extra.begin(), extra.end());
    return arguments;
  };
  EXPECT_EQ(UsageErrorMessage({"--runtime", "r", "--ep-library", "e", "--list-ep-devices"}),
            "Missing required argument: --profile");
  EXPECT_EQ(UsageErrorMessage(with({"--list-ep-devices"})), "Duplicate argument: --list-ep-devices");
  EXPECT_EQ(UsageErrorMessage(with({"--cases", "c"})), "--list-ep-devices cannot be used with --cases");
  EXPECT_EQ(UsageErrorMessage(with({"--ep-device-indices", "0"})),
            "--list-ep-devices cannot be used with --ep-device-indices");
  EXPECT_EQ(UsageErrorMessage(with({"--report", "r.json"})), "--list-ep-devices cannot be used with --report");
}

TEST(ArgumentsTest, PathsAreUtf8) {
  const auto arguments =
      Parse({"--runtime", "r", "--ep-library", "caf\xC3\xA9/\xE4\xB8\xAD.dll", "--profile", "p", "--cases", "c"});
  EXPECT_EQ(arguments.ep_library, std::filesystem::path(u8"caf\u00e9") / u8"\u4e2d.dll");
}

TEST(ArgumentsTest, HelpWinsOverOtherArguments) {
  EXPECT_TRUE(Parse({"--help"}).help);
  EXPECT_TRUE(Parse({"-h"}).help);
  EXPECT_TRUE(Parse({"--unknown", "--runtime", "--help"}).help);
}

TEST(ArgumentsTest, RejectsInvalidCommandLines) {
  EXPECT_EQ(UsageErrorMessage({}), "Missing required argument: --runtime");
  EXPECT_EQ(UsageErrorMessage({"--runtime", "r", "--profile", "p", "--cases", "c"}),
            "Missing required argument: --ep-library");
  EXPECT_EQ(UsageErrorMessage({"--runtime", "r", "--ep-library", "e", "--profile", "p"}),
            "Missing required argument: --cases");
  EXPECT_EQ(UsageErrorMessage({"--runtime", "r", "--ep-library", "e", "--profile", "p", "--cases", "c", "--verbose"}),
            "Unknown argument: --verbose");
  EXPECT_EQ(UsageErrorMessage({"--runtime", "r", "--ep-library", "e", "--profile", "p", "--cases"}),
            "Missing value for --cases");
  EXPECT_EQ(UsageErrorMessage({"--runtime", "r", "--runtime", "s", "--ep-library", "e", "--profile", "p", "--cases", "c"}),
            "Duplicate argument: --runtime");
}

TEST(ArgumentsTest, HelpTextShowsUsageAndApiVersion) {
  const auto help = HelpText(24);
  EXPECT_EQ(help.rfind(kUsage, 0), 0U);
  EXPECT_NE(help.find("ORT API version 24 or later"), std::string::npos);
}

}  // namespace
}  // namespace ort_ep_op_conformance
