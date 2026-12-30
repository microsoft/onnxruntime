// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#ifdef USE_CUDA

#include <string>

#include "gmock/gmock.h"
#include "gtest/gtest.h"

#include "core/platform/env_var_utils.h"
#include "test/contrib_ops/fresh_process_test_util.h"
#include "test/util/include/scoped_env_vars.h"

namespace onnxruntime {
namespace test {

// RequiresEveryCaseToRun runs this case in fresh processes and makes it skip in one of them.
TEST(FreshProcessTest, Case) {
  if (ParseEnvironmentVariableWithDefault<bool>("ORT_UNIT_TEST_SKIP_FRESH_PROCESS_CASE", false)) GTEST_SKIP();
}

TEST(FreshProcessTest, RequiresEveryCaseToRun) {
  // A shard that has no case if the fresh process is sharded, too.
  const ScopedEnvironmentVariables shard{EnvVarMap{{"GTEST_TOTAL_SHARDS", "64"}, {"GTEST_SHARD_INDEX", "63"}}};
  EXPECT_TRUE(RunGTestFilterInFreshProcess("FreshProcessTest.Case"));

  const ::testing::AssertionResult unknown =
      RunGTestFilterInFreshProcess("FreshProcessTest.Case:FreshProcessTest.Unknown");
  EXPECT_FALSE(unknown);
  EXPECT_THAT(unknown.message(), ::testing::HasSubstr("FreshProcessTest.Unknown: not run"));

  const ScopedEnvironmentVariables skip{EnvVarMap{{"ORT_UNIT_TEST_SKIP_FRESH_PROCESS_CASE", "1"}}};
  const ::testing::AssertionResult skipped = RunGTestFilterInFreshProcess("FreshProcessTest.Case");
  EXPECT_FALSE(skipped);
  EXPECT_THAT(skipped.message(), ::testing::HasSubstr("FreshProcessTest.Case: SKIPPED"));
}

}  // namespace test
}  // namespace onnxruntime

#endif  // USE_CUDA
