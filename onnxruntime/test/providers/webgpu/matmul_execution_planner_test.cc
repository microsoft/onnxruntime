// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <cstdint>
#include <limits>
#include <string_view>
#include <type_traits>

#include "gtest/gtest.h"

#include "core/graph/onnx_protobuf.h"
#include "core/providers/webgpu/math/matmul_algorithm.h"
#include "core/providers/webgpu/math/matmul_execution_planner.h"
#include "core/providers/webgpu/math/matmul_compute_dispatcher.h"
#include "core/providers/webgpu/vendor/intel/math/gemm_subgroup.h"
#include "core/providers/webgpu/vendor/intel/math/gemm_subgroup_utils.h"
#include "core/providers/webgpu/vendor/intel/math/matmul_execution_planner.h"
#include "core/providers/webgpu/vendor/intel/math/split_k_config.h"

namespace onnxruntime {
namespace webgpu {
namespace test {

namespace {

static_assert(!std::is_copy_constructible_v<MatMulExecutionPlanner>);
static_assert(!std::is_copy_assignable_v<MatMulExecutionPlanner>);
static_assert(!std::is_move_constructible_v<MatMulExecutionPlanner>);
static_assert(!std::is_move_assignable_v<MatMulExecutionPlanner>);
static_assert(!std::is_copy_constructible_v<SubgroupMatrixMatMulImpl>);
static_assert(!std::is_copy_assignable_v<SubgroupMatrixMatMulImpl>);
static_assert(!std::is_move_constructible_v<SubgroupMatrixMatMulImpl>);
static_assert(!std::is_move_assignable_v<SubgroupMatrixMatMulImpl>);
static_assert(!std::is_copy_constructible_v<MatMulComputeDispatcher>);
static_assert(!std::is_copy_assignable_v<MatMulComputeDispatcher>);
static_assert(!std::is_move_constructible_v<MatMulComputeDispatcher>);
static_assert(!std::is_move_assignable_v<MatMulComputeDispatcher>);

class AlwaysPackedVendorPlanner final : public MatMulExecutionPlanner {
 protected:
  std::optional<MatMulAlgorithm> SelectVendorAlgorithm(
      const MatMulAlgorithmSelectionParams& /*params*/) const override {
    return MatMulAlgorithm::Packed;
  }
};

class TunedPackedVendorPlanner final : public MatMulExecutionPlanner {
 protected:
  std::optional<MatMulAlgorithm> SelectVendorAlgorithm(
      const MatMulAlgorithmSelectionParams& /*params*/) const override {
    return MatMulAlgorithm::Naive;
  }

  std::optional<MatMulAlgorithmConfiguration> SelectVendorConfiguration(
      MatMulAlgorithm algorithm,
      const MatMulAlgorithmSelectionParams& params) const override {
    const bool is_packed_algorithm = algorithm == MatMulAlgorithm::Packed ||
                                     algorithm == MatMulAlgorithm::PackedSplitK;
    if (!is_packed_algorithm ||
        params.adapter_architecture != "test-architecture" ||
        params.a_data_type != 10 || params.b_data_type != 10) {
      return std::nullopt;
    }

    MatMulPackedConfiguration configuration{};
    configuration.workgroup_size = {16, 4, 1};
    configuration.elements_per_thread = {4, 2, 1};
    configuration.tile_inner = 64;
    configuration.split_dim_inner = 128;
    return configuration;
  }
};

class VendorSplitKThresholdPlanner final : public MatMulExecutionPlanner {
 public:
  VendorSplitKThresholdPlanner()
      : MatMulExecutionPlanner{SplitKConfig{
            /*max_batch_size=*/8,
            /*split_dim_inner=*/128,
            /*min_dim_inner_with_split_k=*/256,
            {{4096, 16.0}}}} {}

 protected:
  std::optional<MatMulAlgorithm> SelectVendorAlgorithm(
      const MatMulAlgorithmSelectionParams& params) const override {
    if (params.batch_size <= 16 && params.is_vec4 &&
        !params.deterministic_compute && !params.has_fused_activation &&
        (!params.has_bias || params.is_channels_last)) {
      return MatMulAlgorithm::PackedSplitK;
    }
    return std::nullopt;
  }
};

class IncompatibleConfigurationPlanner final : public MatMulExecutionPlanner {
 protected:
  std::optional<MatMulAlgorithmConfiguration> SelectVendorConfiguration(
      MatMulAlgorithm algorithm,
      const MatMulAlgorithmSelectionParams& /*params*/) const override {
    return algorithm == MatMulAlgorithm::Packed
               ? std::optional<MatMulAlgorithmConfiguration>{MatMulGemvConfiguration{}}
               : std::nullopt;
  }
};

class InvalidPackedConfigurationPlanner final : public MatMulExecutionPlanner {
 protected:
  std::optional<MatMulAlgorithmConfiguration> SelectVendorConfiguration(
      MatMulAlgorithm algorithm,
      const MatMulAlgorithmSelectionParams& /*params*/) const override {
    if (algorithm != MatMulAlgorithm::Packed) {
      return std::nullopt;
    }
    MatMulPackedConfiguration configuration{};
    configuration.workgroup_size[0] = 0;
    return configuration;
  }
};

class MismatchedSubgroupConfigurationPlanner final : public MatMulExecutionPlanner {
 protected:
  std::optional<MatMulAlgorithmConfiguration> SelectVendorConfiguration(
      MatMulAlgorithm algorithm,
      const MatMulAlgorithmSelectionParams& /*params*/) const override {
    return algorithm == MatMulAlgorithm::Subgroup
               ? std::optional<MatMulAlgorithmConfiguration>{MatMulSubgroupConfiguration{8}}
               : std::nullopt;
  }
};

MatMulExecutionPlan CreatePlan(
    const MatMulExecutionPlanner& planner,
    const MatMulAlgorithmSelectionParams& params,
    std::optional<MatMulAlgorithm> forced_algorithm = std::nullopt) {
  MatMulExecutionPlan plan{MatMulAlgorithm::Naive, MatMulNaiveConfiguration{}};
  const Status status = planner.CreateExecutionPlan(params, forced_algorithm, plan);
  EXPECT_TRUE(status.IsOK()) << status.ErrorMessage();
  return plan;
}

}  // namespace

TEST(MatMulAlgorithmNameTest, ReturnsEveryAlgorithmName) {
  struct TestCase {
    std::string_view name;
    MatMulAlgorithm algorithm;
  };

  constexpr TestCase test_cases[] = {
      {"subgroup_matrix", MatMulAlgorithm::SubgroupMatrix},
      {"gemv", MatMulAlgorithm::Gemv},
      {"naive", MatMulAlgorithm::Naive},
      {"subgroup", MatMulAlgorithm::Subgroup},
      {"packed", MatMulAlgorithm::Packed},
      {"packed_split_k", MatMulAlgorithm::PackedSplitK},
      {"small_kn", MatMulAlgorithm::SmallKN},
  };

  for (const auto& test_case : test_cases) {
    SCOPED_TRACE(test_case.name);
    EXPECT_EQ(MatMulAlgorithmName(test_case.algorithm), test_case.name);
  }
}

TEST(SplitKConfigTest, IntelArchitectureProfilesPreserveCurrentBoundaries) {
  const SplitKConfig discrete_config = intel::CreateSplitKConfig("xe-2lpg");
  EXPECT_EQ(discrete_config.GetSplitDimInner(), 256u);
  EXPECT_TRUE(discrete_config.UseSplitK(
      /*is_vec4=*/true, ActivationKind::None, /*batch_size=*/1,
      /*dim_a_outer=*/192, /*dim_b_outer=*/160, /*dim_inner=*/1024));

  const SplitKConfig xe3_config = intel::CreateSplitKConfig("xe-3lpg");
  EXPECT_FALSE(xe3_config.UseSplitK(
      /*is_vec4=*/true, ActivationKind::None, /*batch_size=*/1,
      /*dim_a_outer=*/192, /*dim_b_outer=*/160, /*dim_inner=*/1024));
  EXPECT_TRUE(xe3_config.UseSplitK(
      /*is_vec4=*/true, ActivationKind::None, /*batch_size=*/1,
      /*dim_a_outer=*/128, /*dim_b_outer=*/128, /*dim_inner=*/1024));

  const SplitKConfig default_config = intel::CreateSplitKConfig("gen-12lp");
  EXPECT_FALSE(default_config.UseSplitK(
      /*is_vec4=*/true, ActivationKind::None, /*batch_size=*/1,
      /*dim_a_outer=*/128, /*dim_b_outer=*/128, /*dim_inner=*/1024));

  const SplitKConfig legacy_config = intel::CreateSplitKConfig("gen-9");
  EXPECT_EQ(legacy_config.GetSplitDimInner(), 0u);
  EXPECT_FALSE(legacy_config.UseSplitK(
      /*is_vec4=*/true, ActivationKind::None, /*batch_size=*/1,
      /*dim_a_outer=*/1, /*dim_b_outer=*/1, /*dim_inner=*/1024));
}

TEST(SplitKConfigTest, FactoryRoutesOnlySupportedVendorProfiles) {
  EXPECT_EQ(CreateSplitKConfig("intel", "xe-2lpg").GetSplitDimInner(), 256u);
  EXPECT_EQ(CreateSplitKConfig("nvidia", "pascal").GetSplitDimInner(), 0u);
}

TEST(MatMulExecutionPlannerTest, ForcedAlgorithmTakesPrecedence) {
  AlwaysPackedVendorPlanner planner;
  MatMulAlgorithmSelectionParams params{};
  params.can_use_subgroup_matrix = true;

  EXPECT_EQ(planner.SelectAlgorithm(params, MatMulAlgorithm::Naive), MatMulAlgorithm::Naive);
}

TEST(MatMulExecutionPlannerTest, ReevaluatesSelectionForEachRuntimeShape) {
  MatMulExecutionPlanner planner;
  MatMulAlgorithmSelectionParams params{};
  params.m = 4;
  params.packed_m = 4;
  params.n = 7;
  params.k = 7;

  EXPECT_EQ(CreatePlan(planner, params).algorithm, MatMulAlgorithm::Naive);

  params.m = 64;
  params.packed_m = 64;
  params.n = 64;
  params.k = 64;
  EXPECT_EQ(CreatePlan(planner, params).algorithm, MatMulAlgorithm::Packed);
}

TEST(MatMulExecutionPlannerTest, VendorCanTuneForcedAlgorithmConfiguration) {
  TunedPackedVendorPlanner planner;
  MatMulAlgorithmSelectionParams params{};
  params.adapter_architecture = "test-architecture";
  params.a_data_type = 10;
  params.b_data_type = 10;
  params.k = 64;

  const MatMulExecutionPlan plan =
      CreatePlan(planner, params, MatMulAlgorithm::Packed);

  EXPECT_EQ(plan.algorithm, MatMulAlgorithm::Packed);
  const auto& configuration =
      std::get<MatMulPackedConfiguration>(plan.configuration);
  EXPECT_EQ(configuration.workgroup_size,
            (std::array<uint32_t, 3>{16, 4, 1}));
  EXPECT_EQ(configuration.elements_per_thread,
            (std::array<uint32_t, 3>{4, 2, 1}));
  EXPECT_EQ(configuration.tile_inner, 64u);
  EXPECT_EQ(configuration.split_dim_inner, 128u);
}

TEST(MatMulExecutionPlannerTest, VendorCanSetIndependentSplitKThresholds) {
  VendorSplitKThresholdPlanner planner;
  MatMulAlgorithmSelectionParams params{};
  params.m = 32;
  params.n = 64;
  params.k = 1024;
  params.batch_size = 16;
  params.packed_batch_size = 16;
  params.is_vec4 = true;
  params.is_channels_last = true;

  const MatMulExecutionPlan plan = CreatePlan(planner, params);
  EXPECT_EQ(plan.algorithm, MatMulAlgorithm::PackedSplitK);
  EXPECT_EQ(std::get<MatMulPackedConfiguration>(plan.configuration).split_dim_inner, 128u);

  params.batch_size = 17;
  params.packed_batch_size = 17;
  EXPECT_EQ(planner.SelectAlgorithm(params), MatMulAlgorithm::Packed);
}

TEST(MatMulExecutionPlannerTest, InjectedSplitKPolicyCreatesPackedSplitKPlan) {
  intel::IntelMatMulExecutionPlanner planner{intel::CreateSplitKConfig("xe-2lpg")};
  MatMulAlgorithmSelectionParams params{};
  params.m = 192;
  params.packed_m = 192;
  params.n = 160;
  params.k = 1024;
  params.is_vec4 = true;

  const MatMulExecutionPlan plan = CreatePlan(planner, params);

  EXPECT_EQ(plan.algorithm, MatMulAlgorithm::PackedSplitK);
  const auto& configuration =
      std::get<MatMulPackedConfiguration>(plan.configuration);
  EXPECT_EQ(configuration.split_dim_inner, 256u);
}

TEST(MatMulExecutionPlannerTest, CommonPackedConfigurationPreservesCurrentTuning) {
  MatMulExecutionPlanner planner;
  MatMulAlgorithmSelectionParams params{};
  params.m = 8;
  params.packed_m = 8;
  params.n = 64;
  params.k = 64;

  const MatMulExecutionPlan small_m_plan = CreatePlan(planner, params);
  const auto& small_m_configuration =
      std::get<MatMulPackedConfiguration>(small_m_plan.configuration);
  EXPECT_EQ(small_m_configuration.workgroup_size,
            (std::array<uint32_t, 3>{8, 8, 1}));
  EXPECT_EQ(small_m_configuration.elements_per_thread,
            (std::array<uint32_t, 3>{4, 1, 1}));
  EXPECT_EQ(small_m_configuration.tile_inner, 32u);

  params.m = 9;
  params.packed_m = 9;
  const MatMulExecutionPlan large_m_plan = CreatePlan(planner, params);
  const auto& large_m_configuration =
      std::get<MatMulPackedConfiguration>(large_m_plan.configuration);
  EXPECT_EQ(large_m_configuration.elements_per_thread,
            (std::array<uint32_t, 3>{4, 4, 1}));
}

TEST(MatMulAlgorithmConfigurationTest, PackedConfigurationKeepsBatchAxesUntiled) {
  MatMulPackedConfiguration configuration{};
  EXPECT_TRUE(IsMatMulPackedConfigurationValid(configuration, /*is_vec4=*/false,
                                               /*use_split_k=*/false));
  EXPECT_TRUE(IsMatMulPackedConfigurationValid(configuration, /*is_vec4=*/true,
                                               /*use_split_k=*/false));

  configuration.workgroup_size[2] = 2;
  EXPECT_FALSE(IsMatMulPackedConfigurationValid(configuration, /*is_vec4=*/false,
                                                /*use_split_k=*/false));

  configuration.workgroup_size[2] = 1;
  configuration.elements_per_thread[2] = 2;
  EXPECT_FALSE(IsMatMulPackedConfigurationValid(configuration, /*is_vec4=*/false,
                                                /*use_split_k=*/false));
}

TEST(MatMulAlgorithmConfigurationTest, PackedVec4RequiresSupportedCooperativeLoads) {
  MatMulPackedConfiguration configuration{};

  configuration.elements_per_thread[0] = 8;
  EXPECT_FALSE(IsMatMulPackedConfigurationValid(configuration, /*is_vec4=*/true,
                                                /*use_split_k=*/false));

  configuration.elements_per_thread[0] = 4;
  configuration.workgroup_size = {16, 4, 1};
  configuration.tile_inner = 16;
  EXPECT_FALSE(IsMatMulPackedConfigurationValid(configuration, /*is_vec4=*/true,
                                                /*use_split_k=*/false));

  configuration.tile_inner = 48;
  EXPECT_FALSE(IsMatMulPackedConfigurationValid(configuration, /*is_vec4=*/true,
                                                /*use_split_k=*/false));

  configuration.tile_inner = 60;
  EXPECT_FALSE(IsMatMulPackedConfigurationValid(configuration, /*is_vec4=*/true,
                                                /*use_split_k=*/false));
}

TEST(MatMulAlgorithmConfigurationTest, SubgroupConfigurationCarriesSelectedSize) {
  MatMulExecutionPlanner planner;
  MatMulAlgorithmSelectionParams params{};
  params.m = 1;
  params.n = 1;
  params.k = 1;
  params.has_subgroup_capability = true;
  params.subgroup_size = 16;

  const auto plan = CreatePlan(planner, params, MatMulAlgorithm::Subgroup);
  const auto* configuration = std::get_if<MatMulSubgroupConfiguration>(&plan.configuration);
  ASSERT_NE(configuration, nullptr);
  EXPECT_EQ(configuration->subgroup_size, 16u);
}

TEST(MatMulAlgorithmConfigurationTest, SubgroupSizeSelectionRequiresSupportedSize) {
  EXPECT_EQ(intel::SelectMatMulSubgroupSize(8, 8, false), 8u);
  EXPECT_EQ(intel::SelectMatMulSubgroupSize(16, 16, false), 16u);
  EXPECT_EQ(intel::SelectMatMulSubgroupSize(32, 32, false), 32u);
  EXPECT_FALSE(intel::SelectMatMulSubgroupSize(64, 64, false).has_value());
  EXPECT_FALSE(intel::SelectMatMulSubgroupSize(8, 32, false).has_value());
  EXPECT_EQ(intel::SelectMatMulSubgroupSize(8, 32, true), 32u);
  EXPECT_EQ(intel::SelectMatMulSubgroupSize(8, 16, true), 16u);
  EXPECT_FALSE(intel::SelectMatMulSubgroupSize(4, 4, true).has_value());
}

TEST(MatMulAlgorithmConfigurationTest, SplitKConfigurationRequiresTileAlignedSplits) {
  MatMulPackedConfiguration configuration{};
  configuration.tile_inner = 32;
  configuration.split_dim_inner = 64;
  EXPECT_TRUE(IsMatMulPackedConfigurationValid(configuration, /*is_vec4=*/true,
                                               /*use_split_k=*/true));

  configuration.split_dim_inner = 48;
  EXPECT_FALSE(IsMatMulPackedConfigurationValid(configuration, /*is_vec4=*/true,
                                                /*use_split_k=*/true));
}

TEST(MatMulAlgorithmConfigurationTest, PackedDispatchArithmeticIsOverflowSafe) {
  const auto maximum_tuning_dispatch = TryGetMatMulPackedDispatchGroupCount(
      std::numeric_limits<uint32_t>::max(),
      std::numeric_limits<uint32_t>::max(),
      std::numeric_limits<uint32_t>::max());
  ASSERT_TRUE(maximum_tuning_dispatch.has_value());
  EXPECT_EQ(*maximum_tuning_dispatch, 1u);

  EXPECT_EQ(TryGetMatMulPackedDispatchGroupCount(
                std::numeric_limits<uint64_t>::max(), 1, 1),
            std::nullopt);
}

TEST(MatMulExecutionPlannerTest, CommonFallbackPrefersSubgroupMatrix) {
  MatMulExecutionPlanner planner{intel::CreateSplitKConfig("xe-2lpg")};
  MatMulAlgorithmSelectionParams params{};
  params.m = 64;
  params.packed_m = 64;
  params.n = 64;
  params.k = 1024;
  params.can_use_subgroup_matrix = true;
  params.is_vec4 = true;

  EXPECT_EQ(planner.SelectAlgorithm(params), MatMulAlgorithm::SubgroupMatrix);
}

TEST(MatMulExecutionPlannerTest, GemvPrecedesGenericFallbacks) {
  MatMulExecutionPlanner planner{intel::CreateSplitKConfig("xe-2lpg")};
  MatMulAlgorithmSelectionParams params{};
  params.m = 1;
  params.packed_m = 1;
  params.n = 48;
  params.k = 5120;
  params.can_run_gemv = true;
  params.is_vec4 = true;

  EXPECT_EQ(planner.SelectAlgorithm(params), MatMulAlgorithm::Gemv);

  params.can_use_subgroup_matrix = true;
  EXPECT_EQ(planner.SelectAlgorithm(params), MatMulAlgorithm::SubgroupMatrix);
}

TEST(MatMulExecutionPlannerTest, GemvAutomaticSelectionUsesPerformanceThresholds) {
  MatMulExecutionPlanner planner;
  MatMulAlgorithmSelectionParams params{};
  params.m = 1;
  params.packed_m = 1;
  params.n = 128;
  params.k = 2048;
  params.can_run_gemv = true;

  EXPECT_EQ(planner.SelectAlgorithm(params), MatMulAlgorithm::Gemv);
  params.k = 2049;
  EXPECT_EQ(planner.SelectAlgorithm(params), MatMulAlgorithm::Packed);
  params.k = 128;
  params.n = 132;
  EXPECT_EQ(planner.SelectAlgorithm(params), MatMulAlgorithm::Packed);
  params.n = 4;
  EXPECT_EQ(planner.SelectAlgorithm(params), MatMulAlgorithm::Packed);
  params.packed_m = 8;
  params.m = 8;
  params.n = 32;
  params.k = 1024;
  EXPECT_EQ(planner.SelectAlgorithm(params), MatMulAlgorithm::Gemv);
  params.k = 1023;
  EXPECT_EQ(planner.SelectAlgorithm(params), MatMulAlgorithm::Packed);
  params.n = 36;
  params.k = 2047;
  EXPECT_EQ(planner.SelectAlgorithm(params), MatMulAlgorithm::Packed);
  params.k = 2048;
  EXPECT_EQ(planner.SelectAlgorithm(params), MatMulAlgorithm::Gemv);
  params.n = 12;
  EXPECT_EQ(planner.SelectAlgorithm(params), MatMulAlgorithm::Packed);
  params.n = 16;
  EXPECT_EQ(planner.SelectAlgorithm(params), MatMulAlgorithm::Gemv);
  params.n = 64;
  EXPECT_EQ(planner.SelectAlgorithm(params), MatMulAlgorithm::Gemv);
  params.n = 68;
  EXPECT_EQ(planner.SelectAlgorithm(params), MatMulAlgorithm::Packed);
  params.n = 36;
  params.k = 8193;
  EXPECT_EQ(planner.SelectAlgorithm(params), MatMulAlgorithm::Packed);
}

TEST(MatMulExecutionPlannerTest, GemvAutomaticSelectionIsIndependentOfEpilogue) {
  MatMulExecutionPlanner planner;
  MatMulAlgorithmSelectionParams params{};
  params.m = 1;
  params.packed_m = 1;
  params.n = 128;
  params.k = 8;
  params.can_run_gemv = true;
  for (bool has_bias : {false, true}) {
    for (bool has_fused_activation : {false, true}) {
      params.has_bias = has_bias;
      params.has_fused_activation = has_fused_activation;
      params.k = 8;
      params.n = 128;
      EXPECT_EQ(planner.SelectAlgorithm(params), MatMulAlgorithm::Gemv);
      params.k = 128;
      params.n = 8;
      EXPECT_EQ(planner.SelectAlgorithm(params), MatMulAlgorithm::Gemv);
      params.k = 2048;
      params.n = 16;
      EXPECT_EQ(planner.SelectAlgorithm(params), MatMulAlgorithm::Gemv);
    }
  }
  params.n = 8;
  params.k = 2049;
  EXPECT_EQ(planner.SelectAlgorithm(params), MatMulAlgorithm::Packed);
  params.k = 128;
  params.packed_m = 2;
  EXPECT_EQ(planner.SelectAlgorithm(params), MatMulAlgorithm::Packed);
}

TEST(MatMulExecutionPlannerTest, IntelSmallKNSelectionUsesMeasuredShapeRanges) {
  intel::IntelMatMulExecutionPlanner planner;
  MatMulAlgorithmSelectionParams params{};
  params.a_data_type = ONNX_NAMESPACE::TensorProto_DataType_FLOAT16;
  params.can_run_small_kn = true;
  params.packed_m = params.m = 144;
  params.k = 32;
  params.n = 128;

  params.adapter_architecture = "xe-2lpg";
  const auto plan = CreatePlan(planner, params);
  ASSERT_EQ(plan.algorithm, MatMulAlgorithm::SmallKN);
  EXPECT_TRUE(std::holds_alternative<MatMulSmallKNConfiguration>(plan.configuration));
  params.can_use_subgroup_matrix = true;
  EXPECT_EQ(planner.SelectAlgorithm(params), MatMulAlgorithm::SubgroupMatrix);
  params.can_use_subgroup_matrix = false;
  params.can_run_small_kn = false;
  EXPECT_EQ(planner.SelectAlgorithm(params), MatMulAlgorithm::Packed);
  params.can_run_small_kn = true;
  params.packed_m = params.m = 9216;
  EXPECT_EQ(planner.SelectAlgorithm(params), MatMulAlgorithm::Packed);
  params.k = params.n = 16;
  EXPECT_EQ(planner.SelectAlgorithm(params), MatMulAlgorithm::SmallKN);
  params.a_data_type = ONNX_NAMESPACE::TensorProto_DataType_FLOAT;
  EXPECT_EQ(planner.SelectAlgorithm(params), MatMulAlgorithm::Packed);
  params.a_data_type = ONNX_NAMESPACE::TensorProto_DataType_FLOAT16;
  params.adapter_architecture = "gen-12lp";
  EXPECT_EQ(planner.SelectAlgorithm(params), MatMulAlgorithm::Packed);
  params.adapter_architecture = "xe-3lpg";
  EXPECT_EQ(planner.SelectAlgorithm(params), MatMulAlgorithm::Packed);
}

TEST(MatMulExecutionPlannerTest, IntelSmallKNPreservesSplitKAndWideOutputPaths) {
  intel::IntelMatMulExecutionPlanner planner{intel::CreateSplitKConfig("xe-2lpg")};
  MatMulAlgorithmSelectionParams params{};
  params.adapter_architecture = "xe-2lpg";
  params.a_data_type = params.b_data_type = ONNX_NAMESPACE::TensorProto_DataType_FLOAT16;
  params.can_run_small_kn = true;
  params.has_subgroup_capability = true;
  params.subgroup_size = 16;
  params.is_vec4 = true;

  struct TestCase {
    int64_t m;
    int64_t k;
    int64_t n;
    MatMulAlgorithm expected;
  };
  constexpr TestCase cases[]{
      {64, 1024, 24, MatMulAlgorithm::PackedSplitK},
      {576, 128, 128, MatMulAlgorithm::SmallKN},
      {576, 132, 128, MatMulAlgorithm::Packed},
      {576, 128, 132, MatMulAlgorithm::Packed},
      {576, 256, 256, MatMulAlgorithm::Packed},
      {577, 256, 256, MatMulAlgorithm::Packed},
      {576, 32, 512, MatMulAlgorithm::Subgroup},
  };
  for (const auto& test_case : cases) {
    SCOPED_TRACE(::testing::Message() << test_case.m << 'x' << test_case.k << 'x' << test_case.n);
    params.m = params.packed_m = test_case.m;
    params.k = test_case.k;
    params.n = test_case.n;
    EXPECT_EQ(CreatePlan(planner, params).algorithm, test_case.expected);
  }
}

TEST(MatMulExecutionPlannerTest, CommonSmallKNSelectionUsesMeasuredShapeRanges) {
  MatMulExecutionPlanner planner;
  MatMulAlgorithmSelectionParams params{};
  params.a_data_type = ONNX_NAMESPACE::TensorProto_DataType_FLOAT16;
  params.can_run_small_kn = true;
  params.packed_m = params.m = 576;
  params.k = params.n = 24;

  EXPECT_EQ(planner.SelectAlgorithm(params), MatMulAlgorithm::SmallKN);
  params.a_data_type = ONNX_NAMESPACE::TensorProto_DataType_FLOAT;
  EXPECT_EQ(planner.SelectAlgorithm(params), MatMulAlgorithm::Packed);
  const auto forced_plan = CreatePlan(planner, params, MatMulAlgorithm::SmallKN);
  EXPECT_EQ(forced_plan.algorithm, MatMulAlgorithm::SmallKN);
  params.a_data_type = ONNX_NAMESPACE::TensorProto_DataType_FLOAT16;
  params.can_use_subgroup_matrix = true;
  EXPECT_EQ(planner.SelectAlgorithm(params), MatMulAlgorithm::SubgroupMatrix);
  params.can_use_subgroup_matrix = false;
  params.can_run_small_kn = false;
  EXPECT_EQ(planner.SelectAlgorithm(params), MatMulAlgorithm::Packed);
  params.can_run_small_kn = true;

  params.packed_m = params.m = 577;
  EXPECT_EQ(planner.SelectAlgorithm(params), MatMulAlgorithm::Packed);
  params.packed_m = params.m = 576;
  params.k = 12;
  EXPECT_EQ(planner.SelectAlgorithm(params), MatMulAlgorithm::Packed);
  params.k = 28;
  EXPECT_EQ(planner.SelectAlgorithm(params), MatMulAlgorithm::Packed);
  params.k = 16;
  params.n = 16;
  EXPECT_EQ(planner.SelectAlgorithm(params), MatMulAlgorithm::Packed);
  params.n = 28;
  EXPECT_EQ(planner.SelectAlgorithm(params), MatMulAlgorithm::Packed);

  params.packed_m = params.m = 64;
  params.n = 20;
  EXPECT_EQ(planner.SelectAlgorithm(params), MatMulAlgorithm::SmallKN);
  params.packed_m = params.m = 63;
  EXPECT_EQ(planner.SelectAlgorithm(params), MatMulAlgorithm::Packed);
  params.packed_m = params.m = 1;
  params.can_run_gemv = true;
  EXPECT_EQ(planner.SelectAlgorithm(params), MatMulAlgorithm::Gemv);
}

TEST(MatMulAlgorithmConfigurationTest, GemvUsesTypedEmptyConfiguration) {
  MatMulExecutionPlanner planner;
  MatMulAlgorithmSelectionParams params{};
  params.m = 1;
  params.n = 48;
  params.k = 5120;
  params.can_run_gemv = true;

  const MatMulExecutionPlan plan = CreatePlan(planner, params);
  EXPECT_EQ(plan.algorithm, MatMulAlgorithm::Gemv);
  EXPECT_TRUE(std::holds_alternative<MatMulGemvConfiguration>(plan.configuration));
}

TEST(MatMulExecutionPlannerTest, VendorPolicyPrecedesCommonHeuristics) {
  AlwaysPackedVendorPlanner planner;
  MatMulAlgorithmSelectionParams params{};
  params.n = 4;
  params.k = 4;
  params.can_use_subgroup_matrix = true;

  EXPECT_EQ(planner.SelectAlgorithm(params), MatMulAlgorithm::Packed);
}

TEST(MatMulExecutionPlannerTest, ZeroContractionDimensionPrecedesVendorPolicy) {
  AlwaysPackedVendorPlanner planner;
  MatMulAlgorithmSelectionParams params{};
  params.n = 8;
  params.k = 0;

  EXPECT_EQ(planner.SelectAlgorithm(params), MatMulAlgorithm::Naive);
}

TEST(MatMulExecutionPlannerTest, NaiveUsesStrictSmallDimensionBoundaries) {
  MatMulExecutionPlanner planner;

  MatMulAlgorithmSelectionParams small_params{};
  small_params.n = 7;
  small_params.k = 7;
  EXPECT_EQ(planner.SelectAlgorithm(small_params), MatMulAlgorithm::Naive);

  MatMulAlgorithmSelectionParams n_boundary = small_params;
  n_boundary.n = 8;
  EXPECT_EQ(planner.SelectAlgorithm(n_boundary), MatMulAlgorithm::Packed);

  MatMulAlgorithmSelectionParams k_boundary = small_params;
  k_boundary.k = 8;
  EXPECT_EQ(planner.SelectAlgorithm(k_boundary), MatMulAlgorithm::Packed);
}

TEST(MatMulExecutionPlannerTest, ZeroContractionDimensionUsesNaive) {
  MatMulExecutionPlanner planner;
  MatMulAlgorithmSelectionParams params{};
  params.n = 8;
  params.k = 0;

  EXPECT_EQ(planner.SelectAlgorithm(params), MatMulAlgorithm::Naive);
}

TEST(MatMulExecutionPlannerTest, IntelPlannerAppliesCurrentVendorRule) {
  intel::IntelMatMulExecutionPlanner planner;
  MatMulAlgorithmSelectionParams params{};
  params.m = 64;
  params.n = 512;
  params.k = 32;
  params.has_subgroup_capability = true;

  EXPECT_EQ(planner.SelectAlgorithm(params), MatMulAlgorithm::Subgroup);

  params.n = 511;
  EXPECT_EQ(planner.SelectAlgorithm(params), MatMulAlgorithm::Packed);
}

TEST(MatMulExecutionPlannerTest, IntelPlannerPreservesSubgroupMatrixPrecedence) {
  intel::IntelMatMulExecutionPlanner planner;
  MatMulAlgorithmSelectionParams params{};
  params.m = 64;
  params.n = 512;
  params.k = 32;
  params.can_use_subgroup_matrix = true;
  params.has_subgroup_capability = true;

  EXPECT_EQ(planner.SelectAlgorithm(params), MatMulAlgorithm::SubgroupMatrix);
}

TEST(MatMulExecutionPlannerTest, SplitKPrecedesPackedFallback) {
  MatMulExecutionPlanner planner{intel::CreateSplitKConfig("xe-2lpg")};
  MatMulAlgorithmSelectionParams params{};
  params.m = 64;
  params.packed_m = 64;
  params.n = 64;
  params.k = 1024;
  params.is_vec4 = true;
  EXPECT_EQ(planner.SelectAlgorithm(params), MatMulAlgorithm::PackedSplitK);

  MatMulExecutionPlanner disabled_planner;
  EXPECT_EQ(disabled_planner.SelectAlgorithm(params), MatMulAlgorithm::Packed);
}

TEST(MatMulExecutionPlanValidationTest, SplitKRejectsEachHardConstraint) {
  MatMulExecutionPlanner planner{SplitKConfig{
      /*max_batch_size=*/8,
      /*split_dim_inner=*/128,
      /*min_dim_inner_with_split_k=*/256,
      {{4096, 16.0}}}};
  MatMulAlgorithmSelectionParams params{};
  params.m = 32;
  params.packed_m = 32;
  params.n = 64;
  params.k = 256;
  params.is_vec4 = true;
  MatMulExecutionPlan plan{MatMulAlgorithm::Naive, MatMulNaiveConfiguration{}};

  EXPECT_TRUE(planner.CreateExecutionPlan(params, MatMulAlgorithm::PackedSplitK, plan).IsOK());

  params.deterministic_compute = true;
  EXPECT_FALSE(planner.CreateExecutionPlan(params, MatMulAlgorithm::PackedSplitK, plan).IsOK());
  params.deterministic_compute = false;

  params.is_vec4 = false;
  EXPECT_FALSE(planner.CreateExecutionPlan(params, MatMulAlgorithm::PackedSplitK, plan).IsOK());
  params.is_vec4 = true;

  params.has_fused_activation = true;
  EXPECT_FALSE(planner.CreateExecutionPlan(params, MatMulAlgorithm::PackedSplitK, plan).IsOK());
  params.has_fused_activation = false;

  params.has_bias = true;
  params.is_channels_last = false;
  EXPECT_FALSE(planner.CreateExecutionPlan(params, MatMulAlgorithm::PackedSplitK, plan).IsOK());
}

TEST(MatMulExecutionPlanValidationTest, ForcedFailureDoesNotFallBackOrModifyOutput) {
  MatMulExecutionPlanner planner;
  MatMulAlgorithmSelectionParams params{};
  params.m = 1;
  params.n = 48;
  params.k = 5120;
  MatMulExecutionPlan plan{MatMulAlgorithm::Naive, MatMulNaiveConfiguration{}};

  const Status status = planner.CreateExecutionPlan(params, MatMulAlgorithm::Gemv, plan);

  EXPECT_FALSE(status.IsOK());
  EXPECT_EQ(plan.algorithm, MatMulAlgorithm::Naive);
  EXPECT_TRUE(std::holds_alternative<MatMulNaiveConfiguration>(plan.configuration));
}

TEST(MatMulExecutionPlanValidationTest, ForcedSmallKNRejectsIncompatibleInputs) {
  MatMulExecutionPlanner planner;
  MatMulAlgorithmSelectionParams params{};
  params.m = params.packed_m = 64;
  params.n = 20;
  params.k = 17;
  params.a_data_type = params.b_data_type = ONNX_NAMESPACE::TensorProto_DataType_FLOAT16;
  params.can_run_small_kn = false;
  MatMulExecutionPlan plan{MatMulAlgorithm::Naive, MatMulNaiveConfiguration{}};

  const Status status = planner.CreateExecutionPlan(params, MatMulAlgorithm::SmallKN, plan);

  EXPECT_FALSE(status.IsOK());
  EXPECT_EQ(plan.algorithm, MatMulAlgorithm::Naive);
  EXPECT_TRUE(std::holds_alternative<MatMulNaiveConfiguration>(plan.configuration));
}

TEST(MatMulExecutionPlanValidationTest, GemvRequiresCompatibleInputs) {
  MatMulExecutionPlanner planner;
  MatMulAlgorithmSelectionParams params{};
  params.m = 1;
  params.n = 48;
  params.k = 5120;
  MatMulExecutionPlan plan{MatMulAlgorithm::Naive, MatMulNaiveConfiguration{}};

  EXPECT_FALSE(planner.CreateExecutionPlan(params, MatMulAlgorithm::Gemv, plan).IsOK());
  params.can_run_gemv = true;
  EXPECT_TRUE(planner.CreateExecutionPlan(params, MatMulAlgorithm::Gemv, plan).IsOK());
}

TEST(MatMulExecutionPlanValidationTest, GemvRejectsDimensionsOutsideUint32Range) {
  MatMulExecutionPlanner planner;
  MatMulAlgorithmSelectionParams params{};
  params.m = 1;
  params.n = std::numeric_limits<uint32_t>::max() - 3;
  params.k = std::numeric_limits<uint32_t>::max();
  params.can_run_gemv = true;
  MatMulExecutionPlan plan{MatMulAlgorithm::Naive, MatMulNaiveConfiguration{}};

  EXPECT_TRUE(planner.CreateExecutionPlan(params, MatMulAlgorithm::Gemv, plan).IsOK());

  plan = {MatMulAlgorithm::Naive, MatMulNaiveConfiguration{}};
  params.n = static_cast<int64_t>(std::numeric_limits<uint32_t>::max()) + 1;
  EXPECT_FALSE(planner.CreateExecutionPlan(params, MatMulAlgorithm::Gemv, plan).IsOK());
  EXPECT_EQ(plan.algorithm, MatMulAlgorithm::Naive);
  EXPECT_TRUE(std::holds_alternative<MatMulNaiveConfiguration>(plan.configuration));

  params.n = 4;
  params.k = static_cast<int64_t>(std::numeric_limits<uint32_t>::max()) + 1;
  EXPECT_FALSE(planner.CreateExecutionPlan(params, MatMulAlgorithm::Gemv, plan).IsOK());
  EXPECT_EQ(plan.algorithm, MatMulAlgorithm::Naive);
  EXPECT_TRUE(std::holds_alternative<MatMulNaiveConfiguration>(plan.configuration));
}

TEST(MatMulExecutionPlanValidationTest, NaiveRejectsDimensionsAndVectorizedOutputOutsideUint32Range) {
  MatMulExecutionPlanner planner;
  MatMulAlgorithmSelectionParams params{};
  params.m = std::numeric_limits<uint32_t>::max();
  params.n = 1;
  MatMulExecutionPlan plan{MatMulAlgorithm::Packed, MatMulPackedConfiguration{}};

  EXPECT_TRUE(planner.CreateExecutionPlan(params, MatMulAlgorithm::Naive, plan).IsOK());

  plan = {MatMulAlgorithm::Packed, MatMulPackedConfiguration{}};
  params.m = static_cast<int64_t>(std::numeric_limits<uint32_t>::max()) + 1;
  EXPECT_FALSE(planner.CreateExecutionPlan(params, MatMulAlgorithm::Naive, plan).IsOK());
  EXPECT_EQ(plan.algorithm, MatMulAlgorithm::Packed);
  EXPECT_TRUE(std::holds_alternative<MatMulPackedConfiguration>(plan.configuration));

  params.m = 1;
  params.n = static_cast<int64_t>(std::numeric_limits<uint32_t>::max()) + 1;
  EXPECT_FALSE(planner.CreateExecutionPlan(params, MatMulAlgorithm::Naive, plan).IsOK());
  EXPECT_EQ(plan.algorithm, MatMulAlgorithm::Packed);
  EXPECT_TRUE(std::holds_alternative<MatMulPackedConfiguration>(plan.configuration));

  params.n = 1;
  params.k = static_cast<int64_t>(std::numeric_limits<uint32_t>::max()) + 1;
  EXPECT_FALSE(planner.CreateExecutionPlan(params, MatMulAlgorithm::Naive, plan).IsOK());
  EXPECT_EQ(plan.algorithm, MatMulAlgorithm::Packed);
  EXPECT_TRUE(std::holds_alternative<MatMulPackedConfiguration>(plan.configuration));

  params.k = 0;
  params.m = std::numeric_limits<uint32_t>::max();
  params.batch_size = 2;
  EXPECT_FALSE(planner.CreateExecutionPlan(params, MatMulAlgorithm::Naive, plan).IsOK());
  EXPECT_EQ(plan.algorithm, MatMulAlgorithm::Packed);
  EXPECT_TRUE(std::holds_alternative<MatMulPackedConfiguration>(plan.configuration));
}

TEST(MatMulExecutionPlanValidationTest, PackedAlgorithmsRejectZeroContractionDimension) {
  MatMulExecutionPlanner planner{SplitKConfig{
      /*max_batch_size=*/8,
      /*split_dim_inner=*/128,
      /*min_dim_inner_with_split_k=*/256,
      {{4096, 16.0}}}};
  MatMulAlgorithmSelectionParams params{};
  params.m = 32;
  params.packed_m = 32;
  params.n = 64;
  params.is_vec4 = true;
  MatMulExecutionPlan plan{MatMulAlgorithm::Naive, MatMulNaiveConfiguration{}};

  EXPECT_FALSE(planner.CreateExecutionPlan(params, MatMulAlgorithm::Packed, plan).IsOK());
  EXPECT_FALSE(planner.CreateExecutionPlan(params, MatMulAlgorithm::PackedSplitK, plan).IsOK());

  params.k = 256;
  EXPECT_TRUE(planner.CreateExecutionPlan(params, MatMulAlgorithm::Packed, plan).IsOK());
  EXPECT_TRUE(planner.CreateExecutionPlan(params, MatMulAlgorithm::PackedSplitK, plan).IsOK());
}

TEST(MatMulExecutionPlanValidationTest, RejectsInvalidVendorConfigurations) {
  MatMulAlgorithmSelectionParams params{};
  params.k = 64;
  MatMulExecutionPlan plan{MatMulAlgorithm::Naive, MatMulNaiveConfiguration{}};

  IncompatibleConfigurationPlanner incompatible_planner;
  EXPECT_FALSE(incompatible_planner.CreateExecutionPlan(
                                       params, MatMulAlgorithm::Packed, plan)
                   .IsOK());

  InvalidPackedConfigurationPlanner invalid_packed_planner;
  EXPECT_FALSE(invalid_packed_planner.CreateExecutionPlan(
                                         params, MatMulAlgorithm::Packed, plan)
                   .IsOK());

  MismatchedSubgroupConfigurationPlanner mismatched_subgroup_planner;
  params.has_subgroup_capability = true;
  params.subgroup_size = 16;
  EXPECT_FALSE(mismatched_subgroup_planner.CreateExecutionPlan(
                                              params, MatMulAlgorithm::Subgroup, plan)
                   .IsOK());
}

TEST(MatMulExecutionPlanValidationTest, RejectsPackedDimensionsOutsideUint32Range) {
  MatMulExecutionPlanner planner;
  MatMulAlgorithmSelectionParams params{};
  params.packed_m = 32;
  params.n = 64;
  params.k = 64;
  MatMulExecutionPlan plan{MatMulAlgorithm::Naive, MatMulNaiveConfiguration{}};
  constexpr int64_t max_shader_dimension = std::numeric_limits<uint32_t>::max();

  params.packed_m = max_shader_dimension;
  EXPECT_TRUE(planner.CreateExecutionPlan(params, MatMulAlgorithm::Packed, plan).IsOK());
  params.packed_m = max_shader_dimension + 1;
  EXPECT_FALSE(planner.CreateExecutionPlan(params, MatMulAlgorithm::Packed, plan).IsOK());

  params.packed_m = 32;
  params.n = max_shader_dimension;
  EXPECT_TRUE(planner.CreateExecutionPlan(params, MatMulAlgorithm::Packed, plan).IsOK());
  params.n = max_shader_dimension + 1;
  EXPECT_FALSE(planner.CreateExecutionPlan(params, MatMulAlgorithm::Packed, plan).IsOK());

  params.n = 64;
  params.k = max_shader_dimension;
  EXPECT_TRUE(planner.CreateExecutionPlan(params, MatMulAlgorithm::Packed, plan).IsOK());
  params.k = max_shader_dimension + 1;
  EXPECT_FALSE(planner.CreateExecutionPlan(params, MatMulAlgorithm::Packed, plan).IsOK());
}

TEST(MatMulExecutionPlanValidationTest, RejectsPackedDispatchOverflow) {
  MatMulExecutionPlanner planner;
  MatMulAlgorithmSelectionParams params{};
  params.k = 64;
  params.packed_batch_size = static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()) + 1;
  MatMulExecutionPlan plan{MatMulAlgorithm::Naive, MatMulNaiveConfiguration{}};

  EXPECT_FALSE(planner.CreateExecutionPlan(params, MatMulAlgorithm::Packed, plan).IsOK());
}

TEST(MatMulExecutionPlanValidationTest, RejectsPackedCombinedDispatchOverflow) {
  MatMulExecutionPlanner planner;
  MatMulAlgorithmSelectionParams params{};
  params.packed_m = 2097152;
  params.n = 2097152;
  params.k = 64;
  MatMulExecutionPlan plan{MatMulAlgorithm::Naive, MatMulNaiveConfiguration{}};

  EXPECT_FALSE(planner.CreateExecutionPlan(params, MatMulAlgorithm::Packed, plan).IsOK());
  EXPECT_EQ(plan.algorithm, MatMulAlgorithm::Naive);
  EXPECT_TRUE(std::holds_alternative<MatMulNaiveConfiguration>(plan.configuration));
}

TEST(MatMulExecutionPlanValidationTest, RejectsSplitKDispatchOverflow) {
  MatMulExecutionPlanner planner{SplitKConfig{
      /*max_batch_size=*/std::numeric_limits<uint32_t>::max(),
      /*split_dim_inner=*/128,
      /*min_dim_inner_with_split_k=*/256,
      {{4096, 16.0}}}};
  MatMulAlgorithmSelectionParams params{};
  params.m = 32;
  params.packed_m = 32;
  params.n = 64;
  params.k = 256;
  params.packed_batch_size = std::numeric_limits<uint32_t>::max();
  params.is_vec4 = true;
  MatMulExecutionPlan plan{MatMulAlgorithm::Naive, MatMulNaiveConfiguration{}};

  EXPECT_FALSE(planner.CreateExecutionPlan(
                          params, MatMulAlgorithm::PackedSplitK, plan)
                   .IsOK());
}

TEST(MatMulExecutionPlanValidationTest, RejectsSplitKCombinedDispatchOverflow) {
  MatMulExecutionPlanner planner{SplitKConfig{
      /*max_batch_size=*/8,
      /*split_dim_inner=*/128,
      /*min_dim_inner_with_split_k=*/256,
      {{4096, 16.0}}}};
  MatMulAlgorithmSelectionParams params{};
  params.packed_m = 1048576;
  params.n = 2097152;
  params.k = 256;
  params.is_vec4 = true;
  MatMulExecutionPlan plan{MatMulAlgorithm::Naive, MatMulNaiveConfiguration{}};

  EXPECT_FALSE(planner.CreateExecutionPlan(
                          params, MatMulAlgorithm::PackedSplitK, plan)
                   .IsOK());
  EXPECT_EQ(plan.algorithm, MatMulAlgorithm::Naive);
  EXPECT_TRUE(std::holds_alternative<MatMulNaiveConfiguration>(plan.configuration));
}

TEST(MatMulAlgorithmPrerequisiteTest, IntelAVec4RequiresCompatibleRowsPerThread) {
  EXPECT_FALSE(intel::CanUseAVec4CooperativeLoad(intel::gpu_arch::kXe3Lpg, 32, 1));
  EXPECT_FALSE(intel::CanUseAVec4CooperativeLoad(intel::gpu_arch::kXe3Lpg, 32, 2));
  EXPECT_TRUE(intel::CanUseAVec4CooperativeLoad(intel::gpu_arch::kXe3Lpg, 32, 4));
  EXPECT_FALSE(intel::CanUseAVec4CooperativeLoad(intel::gpu_arch::kXe3Lpg, 31, 4));
  EXPECT_FALSE(intel::CanUseAVec4CooperativeLoad(intel::gpu_arch::kXeLpg, 32, 4));
}

TEST(MatMulExecutionPlanValidationTest, IntelCapabilityDoesNotIncludeAutomaticThresholds) {
  MatMulAlgorithmSelectionParams below_heuristic_threshold{};
  below_heuristic_threshold.m = 1;
  below_heuristic_threshold.n = 1;
  below_heuristic_threshold.k = 1;
  below_heuristic_threshold.has_subgroup_capability = true;
  below_heuristic_threshold.subgroup_size = 16;
  intel::IntelMatMulExecutionPlanner planner;
  MatMulExecutionPlan plan{MatMulAlgorithm::Naive, MatMulNaiveConfiguration{}};

  EXPECT_TRUE(planner.CreateExecutionPlan(
                         below_heuristic_threshold, MatMulAlgorithm::Subgroup, plan)
                  .IsOK());
  EXPECT_NE(planner.SelectAlgorithm(below_heuristic_threshold), MatMulAlgorithm::Subgroup);
}

TEST(MatMulExecutionPlanValidationTest, SubgroupRejectsZeroContractionDimension) {
  MatMulExecutionPlanner planner;
  MatMulAlgorithmSelectionParams params{};
  params.m = 1;
  params.n = 1;
  params.has_subgroup_capability = true;
  params.subgroup_size = 16;
  MatMulExecutionPlan plan{MatMulAlgorithm::Naive, MatMulNaiveConfiguration{}};

  EXPECT_FALSE(planner.CreateExecutionPlan(params, MatMulAlgorithm::Subgroup, plan).IsOK());
  params.k = 1;
  EXPECT_TRUE(planner.CreateExecutionPlan(params, MatMulAlgorithm::Subgroup, plan).IsOK());
}

TEST(MatMulExecutionPlanValidationTest, SubgroupRejectsUnsupportedConfiguredSize) {
  MatMulExecutionPlanner planner;
  MatMulAlgorithmSelectionParams params{};
  params.m = 1;
  params.n = 1;
  params.has_subgroup_capability = true;
  params.k = 1;
  MatMulExecutionPlan plan{MatMulAlgorithm::Naive, MatMulNaiveConfiguration{}};

  for (uint32_t subgroup_size : {8u, 16u, 32u}) {
    params.subgroup_size = subgroup_size;
    EXPECT_TRUE(planner.CreateExecutionPlan(params, MatMulAlgorithm::Subgroup, plan).IsOK());
  }

  params.subgroup_size = 64;
  EXPECT_FALSE(planner.CreateExecutionPlan(params, MatMulAlgorithm::Subgroup, plan).IsOK());
}

TEST(MatMulExecutionPlanValidationTest, SubgroupRejectsDimensionsOutsideUint32Range) {
  MatMulExecutionPlanner planner;
  MatMulAlgorithmSelectionParams params{};
  params.m = static_cast<int64_t>(std::numeric_limits<uint32_t>::max()) + 1;
  params.packed_m = params.m;
  params.n = 1;
  params.k = 1;
  params.has_subgroup_capability = true;
  params.subgroup_size = 16;
  MatMulExecutionPlan plan{MatMulAlgorithm::Naive, MatMulNaiveConfiguration{}};

  EXPECT_FALSE(planner.CreateExecutionPlan(params, MatMulAlgorithm::Subgroup, plan).IsOK());
  EXPECT_EQ(plan.algorithm, MatMulAlgorithm::Naive);
  EXPECT_TRUE(std::holds_alternative<MatMulNaiveConfiguration>(plan.configuration));
}

TEST(MatMulExecutionPlanValidationTest, SubgroupRejectsCombinedDispatchOverflow) {
  MatMulExecutionPlanner planner;
  MatMulAlgorithmSelectionParams params{};
  params.m = 4194304;
  params.packed_m = params.m;
  params.n = 8388608;
  params.k = 1;
  params.has_subgroup_capability = true;
  params.subgroup_size = 16;
  MatMulExecutionPlan plan{MatMulAlgorithm::Naive, MatMulNaiveConfiguration{}};

  EXPECT_FALSE(planner.CreateExecutionPlan(params, MatMulAlgorithm::Subgroup, plan).IsOK());
  EXPECT_EQ(plan.algorithm, MatMulAlgorithm::Naive);
  EXPECT_TRUE(std::holds_alternative<MatMulNaiveConfiguration>(plan.configuration));
}

TEST(MatMulExecutionPlanValidationTest, SubgroupRejectsFoldedBatchDispatchOverflow) {
  MatMulExecutionPlanner planner;
  MatMulAlgorithmSelectionParams params{};
  params.m = 2097152;
  params.packed_m = 4194304;
  params.n = 8388608;
  params.k = 1;
  params.batch_size = 2;
  params.packed_batch_size = 1;
  params.has_subgroup_capability = true;
  params.subgroup_size = 16;
  MatMulExecutionPlan plan{MatMulAlgorithm::Naive, MatMulNaiveConfiguration{}};

  EXPECT_FALSE(planner.CreateExecutionPlan(params, MatMulAlgorithm::Subgroup, plan).IsOK());
  EXPECT_EQ(plan.algorithm, MatMulAlgorithm::Naive);
  EXPECT_TRUE(std::holds_alternative<MatMulNaiveConfiguration>(plan.configuration));
}

TEST(MatMulSubgroup16Test, KernelAndSubgroupSizeSelection) {
  EXPECT_TRUE(intel::UseMatMulSubgroup16Kernel(intel::gpu_arch::kGen12Hp, 16));
  EXPECT_FALSE(intel::UseMatMulSubgroup16Kernel(intel::gpu_arch::kGen12Hp, 8));
  EXPECT_FALSE(intel::UseMatMulSubgroup16Kernel(intel::gpu_arch::kGen12Hp, 32));
  for (const std::string_view architecture : {"gen-12lp", "xe-lpg", "xe-2lpg", "xe-3lpg"}) {
    EXPECT_FALSE(intel::UseMatMulSubgroup16Kernel(architecture, 16)) << architecture;
    // Other architectures keep the default selection (largest supported size first).
    EXPECT_EQ(intel::SelectMatMulSubgroupSize(architecture, 8, 32, true), 32u) << architecture;
  }

  // gen-12hp takes size 16 whenever the device can run it, and otherwise falls back to the default selection.
  EXPECT_EQ(intel::SelectMatMulSubgroupSize(intel::gpu_arch::kGen12Hp, 8, 32, true), 16u);
  EXPECT_EQ(intel::SelectMatMulSubgroupSize(intel::gpu_arch::kGen12Hp, 16, 16, false), 16u);
  EXPECT_FALSE(intel::SelectMatMulSubgroupSize(intel::gpu_arch::kGen12Hp, 8, 32, false).has_value());
  EXPECT_EQ(intel::SelectMatMulSubgroupSize(intel::gpu_arch::kGen12Hp, 32, 32, true), 32u);
}

TEST(MatMulSubgroup16Test, RowsPerThread) {
  // A wide output launches enough workgroups at any height, so only m limits the rows.
  constexpr uint32_t kWideN = 65536;
  EXPECT_EQ(intel::MatMulSubgroup16ElementsPerThreadY(8, kWideN, 1, false, true), 1);
  EXPECT_EQ(intel::MatMulSubgroup16ElementsPerThreadY(16, kWideN, 1, false, true), 2);
  EXPECT_EQ(intel::MatMulSubgroup16ElementsPerThreadY(32, kWideN, 1, false, true), 4);
  EXPECT_EQ(intel::MatMulSubgroup16ElementsPerThreadY(4096, kWideN, 1, false, true), 8);

  // f32 accumulators with scalar A loads are capped at 4 rows.
  EXPECT_EQ(intel::MatMulSubgroup16ElementsPerThreadY(4096, kWideN, 1, /*f32_accumulator=*/true, /*a_vec4=*/false), 4);
  EXPECT_EQ(intel::MatMulSubgroup16ElementsPerThreadY(4096, kWideN, 1, /*f32_accumulator=*/true, /*a_vec4=*/true), 8);

  // 8 rows launch ceil(n / 64) * ceil(m / 64) workgroups; fewer than 320 drops the rows (to 2 for f16, 4 for f32).
  EXPECT_EQ(intel::MatMulSubgroup16ElementsPerThreadY(1024, 1280, 1, false, true), 8);  // 20 * 16 = 320
  EXPECT_EQ(intel::MatMulSubgroup16ElementsPerThreadY(960, 1280, 1, false, true), 4);   // 20 * 15 = 300
  EXPECT_EQ(intel::MatMulSubgroup16ElementsPerThreadY(64, 512, 1, /*f32_accumulator=*/false, true), 2);
  EXPECT_EQ(intel::MatMulSubgroup16ElementsPerThreadY(64, 512, 1, /*f32_accumulator=*/true, true), 4);

  // Batches add workgroups (64 x 512 launches 8 with 8 rows), and a huge batch must not overflow.
  EXPECT_EQ(intel::MatMulSubgroup16ElementsPerThreadY(64, 512, 40, false, true), 8);
  EXPECT_EQ(intel::MatMulSubgroup16ElementsPerThreadY(64, 512, 39, false, true), 4);
  EXPECT_EQ(intel::MatMulSubgroup16ElementsPerThreadY(64, 512, std::numeric_limits<uint64_t>::max(), false, true), 8);
}

TEST(IntelSubgroupAccumulatorTest, SeparateAccumulatorSelection) {
  const auto use = [](std::string_view architecture, bool sg16, bool is_float, bool is_vec4, bool a_vec4,
                      int64_t rows) {
    return intel::UseSeparateAccumulators(architecture, sg16, is_float, is_vec4, a_vec4, rows);
  };
  EXPECT_TRUE(use(intel::gpu_arch::kXe2Lpg, false, true, false, false, 8));
  // Each condition on its own switches it off.
  EXPECT_FALSE(use(intel::gpu_arch::kXe2Lpg, true, true, false, false, 8));
  EXPECT_FALSE(use(intel::gpu_arch::kXe2Lpg, false, false, false, false, 8));
  EXPECT_FALSE(use(intel::gpu_arch::kXe2Lpg, false, true, true, false, 8));
  EXPECT_FALSE(use(intel::gpu_arch::kXe2Lpg, false, true, false, true, 8));
  EXPECT_FALSE(use(intel::gpu_arch::kXe2Lpg, false, true, false, false, 4));
  for (const std::string_view architecture : {"gen-12lp", "gen-12hp", "xe-lpg", "xe-3lpg"}) {
    EXPECT_FALSE(use(architecture, false, true, false, false, 8)) << architecture;
  }
}

TEST(MatMulSubgroup16Test, SplitKReplacesTheSubgroup16KernelOnly) {
  // Small output with a long K: split-K beats the subgroup-16 kernel, but not the default subgroup kernel.
  MatMulAlgorithmSelectionParams params{};
  params.m = 64;
  params.packed_m = 64;
  params.n = 512;
  params.k = 1024;
  params.batch_size = 1;
  params.packed_batch_size = 1;
  params.is_vec4 = true;
  params.is_channels_last = true;
  params.has_subgroup_capability = true;

  const SplitKConfig gen12hp_config = intel::CreateSplitKConfig(intel::gpu_arch::kGen12Hp);
  ASSERT_TRUE(gen12hp_config.UseSplitK(true, ActivationKind::None, 1, 64, 512, 1024));
  intel::IntelMatMulExecutionPlanner gen12hp_planner{gen12hp_config};
  params.adapter_architecture = intel::gpu_arch::kGen12Hp;
  params.subgroup_size = 16;
  EXPECT_EQ(gen12hp_planner.SelectAlgorithm(params), MatMulAlgorithm::PackedSplitK);
  params.deterministic_compute = true;
  EXPECT_EQ(gen12hp_planner.SelectAlgorithm(params), MatMulAlgorithm::Subgroup);

  const SplitKConfig xe2_config = intel::CreateSplitKConfig("xe-2lpg");
  ASSERT_TRUE(xe2_config.UseSplitK(true, ActivationKind::None, 1, 64, 512, 1024));
  intel::IntelMatMulExecutionPlanner xe2_planner{xe2_config};
  params.deterministic_compute = false;
  params.adapter_architecture = "xe-2lpg";
  params.subgroup_size = 32;
  EXPECT_EQ(xe2_planner.SelectAlgorithm(params), MatMulAlgorithm::Subgroup);
}

TEST(MatMulExecutionPlanValidationTest, Subgroup16GeometryDoublesColumnDispatch) {
  // 4194304 x 6291456 launches 65536 * 49152 workgroups with the default 32-wide tile, which fits in uint32, but
  // 65536 * 98304 with the 16-wide subgroup-16 tile, which does not.
  MatMulExecutionPlanner planner;
  MatMulAlgorithmSelectionParams params{};
  params.m = 4194304;
  params.packed_m = params.m;
  params.n = 6291456;
  params.k = 1;
  params.batch_size = 1;
  params.packed_batch_size = 1;
  params.a_data_type = ONNX_NAMESPACE::TensorProto_DataType_FLOAT16;
  params.has_subgroup_capability = true;
  params.subgroup_size = 16;
  MatMulExecutionPlan plan{MatMulAlgorithm::Naive, MatMulNaiveConfiguration{}};

  params.adapter_architecture = "gen-12lp";
  EXPECT_TRUE(planner.CreateExecutionPlan(params, MatMulAlgorithm::Subgroup, plan).IsOK());

  params.adapter_architecture = intel::gpu_arch::kGen12Hp;
  EXPECT_FALSE(planner.CreateExecutionPlan(params, MatMulAlgorithm::Subgroup, plan).IsOK());
}

}  // namespace test
}  // namespace webgpu
}  // namespace onnxruntime
