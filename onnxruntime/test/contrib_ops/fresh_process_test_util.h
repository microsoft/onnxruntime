// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <string>

#include "gtest/gtest.h"
#include "nlohmann/json.hpp"

#include "core/common/common.h"
#include "core/common/path_string.h"
#include "core/platform/env.h"
#include "test/util/include/scoped_env_vars.h"
#include "test/util/include/temp_dir.h"

#ifdef _WIN32
#include <windows.h>
#else
#include <limits.h>
#include <unistd.h>
#endif

namespace onnxruntime {
namespace test {

// Kernels cache some environment switches in function-local statics, so a switch can only be
// changed before the first eligible call in a process. This helper re-runs the selected gtest cases
// in a new process of the current test binary. The caller sets the environment variables (for
// example with ScopedEnvironmentVariables) before calling; the child inherits them. Succeeds if
// every case ran and passed in the child, so a case that skips itself there is a failure, too.
//
// gtest_filter is a ':'-separated list of full test names (no wildcards or negative patterns).
//
// Only Windows and Linux are supported (std::system is unavailable on iOS and /proc/self/exe is
// Linux-specific), so include this header only from tests compiled under USE_CUDA.
[[nodiscard]] inline ::testing::AssertionResult RunGTestFilterInFreshProcess(const std::string& gtest_filter) {
#ifdef _WIN32
  std::string path(MAX_PATH, '\0');
  const DWORD length = GetModuleFileNameA(nullptr, path.data(), static_cast<DWORD>(path.size()));
  ORT_ENFORCE(length != 0 && length < path.size(), "GetModuleFileNameA failed.");
  path.resize(length);
#else
  std::string path(PATH_MAX, '\0');
  const ssize_t length = readlink("/proc/self/exe", path.data(), path.size());
  ORT_ENFORCE(length > 0 && static_cast<size_t>(length) < path.size(), "readlink(/proc/self/exe) failed.");
  path.resize(static_cast<size_t>(length));
#endif
  // The child must run all of its cases even if this process is one shard of many.
  const ScopedEnvironmentVariables one_shard{EnvVarMap{{"GTEST_TOTAL_SHARDS", "1"}, {"GTEST_SHARD_INDEX", "0"}}};
  // Shards that run at the same time can share the working directory.
  const std::string directory = "fresh_process_test_" + std::to_string(Env::Default().GetSelfPid());
  const TemporaryDirectory temporary_directory{ToPathString(directory)};
  const std::string report_path = directory + "/report.json";
  const std::string command = "\"" + path + "\" --gtest_filter=" + gtest_filter +
                              " --gtest_color=no --gtest_repeat=1 --gtest_output=json:" + report_path;
  const int status = std::system(command.c_str());

  // The exit status is 0 even if no case ran, for example for an unknown name or flag. The report has the result of
  // every case: COMPLETED, SKIPPED or SUPPRESSED (disabled).
  std::map<std::string, std::string> results;
  std::ifstream report_file(report_path);
  nlohmann::json report = nlohmann::json::parse(report_file, nullptr, /*allow_exceptions*/ false);
  if (report.is_object()) {
    for (auto& suite : report["testsuites"]) {
      for (auto& test : suite["testsuite"]) {
        results[suite["name"].get<std::string>() + "." + test["name"].get<std::string>()] =
            test["result"].get<std::string>();
      }
    }
  }
  std::string missing;
  std::istringstream names(gtest_filter);
  for (std::string name; std::getline(names, name, ':');) {
    const auto result = results.find(name);
    if (result == results.end()) {
      missing += "\n  " + name + ": not run";
    } else if (result->second != "COMPLETED") {
      missing += "\n  " + name + ": " + result->second;
    }
  }
  if (status != 0) return ::testing::AssertionFailure() << "The fresh process ended with status " << status << missing;
  if (!missing.empty()) return ::testing::AssertionFailure() << "The fresh process did not run every case:" << missing;
  return ::testing::AssertionSuccess();
}

}  // namespace test
}  // namespace onnxruntime
