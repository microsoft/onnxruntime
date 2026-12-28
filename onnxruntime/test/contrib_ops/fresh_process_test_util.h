// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <cstdlib>
#include <string>

#include "gtest/gtest.h"

#include "core/common/common.h"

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
// example with ScopedEnvironmentVariables) before calling; the child inherits them. Returns the
// child exit status (0 on success).
//
// gtest_filter is a ':'-separated list of full test names (no wildcards or negative patterns). Each
// name must match a registered test, because a child whose filter selects nothing exits with 0.
//
// Only Windows and Linux are supported (std::system is unavailable on iOS and /proc/self/exe is
// Linux-specific), so include this header only from tests compiled under USE_CUDA.
inline int RunGTestFilterInFreshProcess(const std::string& gtest_filter) {
  const ::testing::UnitTest& unit_test = *::testing::UnitTest::GetInstance();
  for (size_t begin = 0; begin <= gtest_filter.size();) {
    size_t end = gtest_filter.find(':', begin);
    if (end == std::string::npos) {
      end = gtest_filter.size();
    }
    const std::string name = gtest_filter.substr(begin, end - begin);
    bool registered = false;
    for (int i = 0; !registered && i < unit_test.total_test_suite_count(); ++i) {
      const ::testing::TestSuite& suite = *unit_test.GetTestSuite(i);
      for (int j = 0; !registered && j < suite.total_test_count(); ++j) {
        const ::testing::TestInfo& info = *suite.GetTestInfo(j);
        registered = name == std::string(info.test_suite_name()) + "." + info.name();
      }
    }
    ORT_ENFORCE(registered, "The fresh-process filter names an unregistered test: '", name, "'.");
    begin = end + 1;
  }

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
  // Pass only --gtest_* flags that the pinned googletest accepts (1.17.0 lacks
  // --gtest_fail_if_no_test_selected): the child prints its usage for an unknown one and exits with 0
  // without running any test.
  const std::string command = "\"" + path + "\" --gtest_filter=" + gtest_filter + " --gtest_color=no";
  return std::system(command.c_str());
}

}  // namespace test
}  // namespace onnxruntime
