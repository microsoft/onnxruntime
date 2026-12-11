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
