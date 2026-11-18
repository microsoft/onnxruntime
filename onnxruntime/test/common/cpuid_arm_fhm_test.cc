// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "core/common/cpuid_arm_fhm.h"

#include <optional>
#include <vector>

#include "gtest/gtest.h"

namespace onnxruntime::test {
namespace {

constexpr uint64_t kFhm = uint64_t{1} << 48;

// One entry per processor: its ID_AA64ISAR0_EL1, or nullopt if the value can't be read.
bool Detect(const std::vector<std::optional<uint64_t>>& isar0) {
  return AllProcessorsHaveFhm(isar0.size(), [&](size_t i, uint64_t& value) {
    if (!isar0[i]) {
      return false;
    }
    value = *isar0[i];
    return true;
  });
}

}  // namespace

TEST(CpuidArmFhmTest, AllProcessorsWithFhm) {
  EXPECT_TRUE(Detect(std::vector<std::optional<uint64_t>>(8, kFhm)));
}

TEST(CpuidArmFhmTest, NoProcessors) {
  EXPECT_FALSE(Detect({}));
}

TEST(CpuidArmFhmTest, UnreadableProcessorBeforeOneWithoutFhm) {
  std::vector<std::optional<uint64_t>> isar0(8, kFhm);
  isar0[4] = std::nullopt;
  isar0[7] = 0;
  EXPECT_FALSE(Detect(isar0));
  isar0[7] = kFhm;
  EXPECT_FALSE(Detect(isar0));
}

TEST(CpuidArmFhmTest, LastOfManyProcessorsWithoutFhm) {
  for (size_t count : {64, 128}) {
    std::vector<std::optional<uint64_t>> isar0(count, kFhm);
    isar0.back() = 0;
    EXPECT_FALSE(Detect(isar0)) << count;
  }
}

}  // namespace onnxruntime::test
