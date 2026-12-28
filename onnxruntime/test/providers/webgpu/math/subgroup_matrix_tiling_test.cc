// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "gtest/gtest.h"

#include "core/providers/webgpu/math/subgroup_matrix_config.h"
#include "core/providers/webgpu/math/subgroup_matrix_tiling.h"

namespace onnxruntime {
namespace test {

namespace {

constexpr auto kF16 = wgpu::SubgroupMatrixComponentType::F16;
constexpr webgpu::SubgroupMatrixConfig kIntelConfig{kF16, kF16, 8, 16, 16, 32, false};

wgpu::Limits StagedTestLimits() {
  wgpu::Limits limits{};
  limits.maxComputeInvocationsPerWorkgroup = 1024;
  limits.maxComputeWorkgroupSizeX = 1024;
  limits.maxComputeWorkgroupStorageSize = 32768;
  return limits;
}

}  // namespace

TEST(SubgroupMatrixTilingTest, StagedTilingRejectsEmptyTile) {
  using webgpu::IsStagedTilingSupported;
  using webgpu::SubgroupMatrixTiling;

  const wgpu::Limits limits = StagedTestLimits();
  // The 64x64 tile the Intel staged selector picks, on a 4x4 subgroup grid with a 64-deep K slice.
  const SubgroupMatrixTiling tiling{64, 64, /*split_k=*/1, /*sg_grid_m=*/4, /*sg_grid_n=*/4, /*tile_k=*/64};
  ASSERT_TRUE(IsStagedTilingSupported(limits, kIntelConfig, tiling, 128, 256, 80));

  // A zero extent is divisible by the subgroup cell, so it must be rejected explicitly.
  SubgroupMatrixTiling empty_m = tiling;
  empty_m.tile_m = 0;
  EXPECT_FALSE(IsStagedTilingSupported(limits, kIntelConfig, empty_m, 128, 256, 80));

  SubgroupMatrixTiling empty_n = tiling;
  empty_n.tile_n = 0;
  EXPECT_FALSE(IsStagedTilingSupported(limits, kIntelConfig, empty_n, 128, 256, 80));
  EXPECT_FALSE(IsStagedTilingSupported(limits, kIntelConfig, empty_n, 128, 256, 80, /*trans_a=*/true,
                                       /*trans_b=*/true));
}

}  // namespace test
}  // namespace onnxruntime
