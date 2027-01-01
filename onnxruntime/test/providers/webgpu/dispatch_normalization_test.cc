// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "core/framework/ort_value_name_idx_map.h"
#include "core/graph/model.h"
#include "core/providers/webgpu/allocator.h"
#include "core/providers/webgpu/buffer_manager.h"
#include "core/providers/webgpu/compute_context.h"
#include "core/providers/webgpu/math/gemm_utils.h"
#include "core/providers/webgpu/math/matmul.h"
#include "core/providers/webgpu/math/matmul_packed.h"
#include "core/providers/webgpu/math/matmul_utils.h"
#include "core/providers/webgpu/nn/conv.h"
#include "core/providers/webgpu/nn/conv2d_mm.h"
#include "core/providers/webgpu/nn/layer_norm.h"
#include "core/providers/webgpu/nn/conv2d_spatial_tiled.h"
#include "core/providers/webgpu/program_manager.h"
#include "core/providers/webgpu/shader_helper.h"
#include "core/providers/webgpu/webgpu_provider_factory_creator.h"
#include "test/test_environment.h"
#include "test/util/include/asserts.h"

#if !defined(DISABLE_CONTRIB_OPS)
#include "contrib_ops/webgpu/bert/gated_delta_net.h"
#include "contrib_ops/webgpu/bert/linear_attention.h"
#include "contrib_ops/webgpu/quantization/dp4a_matmul_nbits.h"
#include "contrib_ops/webgpu/quantization/matmul_nbits.h"
#include "contrib_ops/webgpu/quantization/subgroup_matrix_matmul_nbits.h"
#include "test/providers/webgpu/flash_attention_test_utils.h"
#endif

namespace onnxruntime {
namespace test {
namespace {

using namespace webgpu;

TEST(WebGpuDispatchNormalizationTest, Conv2dMMHandlesZeroInputChannels) {
  std::array<float, 1> data{};
  const OrtMemoryInfo memory_info;
  Tensor x(DataTypeImpl::GetType<float>(), {1, 5, 5, 0}, data.data(), memory_info);
  Tensor w(DataTypeImpl::GetType<float>(), {3, 3, 0, 4}, data.data(), memory_info);
  Tensor output(DataTypeImpl::GetType<float>(), {1, 5, 5, 4}, data.data(), memory_info);
  const Activation activation;
  EXPECT_NO_THROW(CreateConv2dMMProgram(
      activation, {&x, &w}, {1, 1, 1, 1}, {1, 1}, {1, 1}, &output,
      25, 4, 0, true, {x.Shape(), w.Shape(), output.Shape()}, /*allow_wide_tile=*/false));
}

TEST(WebGpuDispatchNormalizationTest, Conv2dMMRejectsSpatialSizeOverflow) {
  std::array<float, 1> data{};
  const OrtMemoryInfo memory_info;
  Tensor x(DataTypeImpl::GetType<float>(), {1, 1, 1, 1}, data.data(), memory_info);
  Tensor w(DataTypeImpl::GetType<float>(), {1, 1, 1, 1}, data.data(), memory_info);
  Tensor output(DataTypeImpl::GetType<float>(), {1, 1, 1, 1}, data.data(), memory_info);
  const Activation activation;
  constexpr int64_t max = std::numeric_limits<int64_t>::max();
  for (bool channels_last : {false, true}) {
    SCOPED_TRACE(channels_last);
    const TensorShape output_shape = channels_last ? TensorShape{1, max, 2, 1} : TensorShape{1, 1, max, 2};
    EXPECT_THROW(CreateConv2dMMProgram(
                     activation, {&x, &w}, {0, 0, 0, 0}, {1, 1}, {1, 1}, &output,
                     1, 1, 1, channels_last, {x.Shape(), w.Shape(), output_shape}, false),
                 OnnxRuntimeException);
  }
}

TEST(WebGpuDispatchNormalizationTest, Conv2dMMSpecializationCacheStopsAtBudget) {
  Conv2dMMShapeCache cache;
  Conv2dMMShapeCache::ShapeKey first{};
  first[0] = 1;
  Conv2dMMShapeCache::ShapeKey second{};
  second[0] = 2;
  Conv2dMMShapeCache::ShapeKey third{};
  third[0] = 3;
  EXPECT_TRUE(cache.ShouldSpecialize(first));
  EXPECT_TRUE(cache.ShouldSpecialize(first));
  EXPECT_TRUE(cache.ShouldSpecialize(second));
  EXPECT_FALSE(cache.ShouldSpecialize(third));
  EXPECT_TRUE(cache.ShouldSpecialize(first));
  EXPECT_TRUE(cache.ShouldSpecialize(second));
  EXPECT_EQ(cache.count, Conv2dMMShapeCache::kMaxShapes);
}

TEST(WebGpuDispatchNormalizationTest, Conv2dMMSpecializationCacheHintVariesOnlyWhenSpecialized) {
  const OrtMemoryInfo memory_info;
  const Activation activation;
  const TensorShape weight_shape{3, 3, 16, 64};
  std::vector<float> weight_data(3 * 3 * 16 * 64, 0.0f);
  Tensor weight(DataTypeImpl::GetType<float>(), weight_shape, weight_data.data(), memory_info);
  auto cache_hint = [&](int64_t width, bool specialize, uint32_t stride = 1, uint32_t dilation = 1) {
    const TensorShape input_shape{1, 8, width, 16};
    const TensorShape output_shape{1, 8, width, 64};
    std::vector<float> input_data(static_cast<size_t>(1 * 8 * width * 16), 0.0f);
    std::vector<float> output_data(static_cast<size_t>(1 * 8 * width * 64), 0.0f);
    Tensor input(DataTypeImpl::GetType<float>(), input_shape, input_data.data(), memory_info);
    Tensor output(DataTypeImpl::GetType<float>(), output_shape, output_data.data(), memory_info);
    const Conv2dMMProgram program = CreateConv2dMMProgram(
        activation, {&input, &weight}, {1, 1, 1, 1}, {stride, 1}, {dilation, 1}, &output,
        static_cast<uint32_t>(8 * width), 64, 144, true,
        {input_shape, weight_shape, output_shape}, false, false, specialize);
    return std::string(program.CacheHint());
  };
  EXPECT_EQ(cache_hint(8, false), cache_hint(16, false));
  EXPECT_EQ(cache_hint(8, false), cache_hint(8, false, 2, 2));
  EXPECT_NE(cache_hint(8, true), cache_hint(16, true));
  EXPECT_NE(cache_hint(8, true), cache_hint(8, true, 2, 2));
  EXPECT_EQ(cache_hint(8, true), cache_hint(8, true));
  EXPECT_NE(cache_hint(8, false), cache_hint(8, true));
}

TEST(WebGpuDispatchNormalizationTest, Conv2dSpatialTiledConfigAndDeviceLimits) {
  Conv2dSpatialTiledConfig config;
  ASSERT_TRUE(GetConv2dSpatialTiledConfig(32, config));
  EXPECT_EQ(config.output_channels_tile, 32u);
  EXPECT_EQ(config.output_vectors_tile, 8u);
  EXPECT_EQ(config.tile_width, 16u);
  EXPECT_EQ(config.tile_height, 8u);
  EXPECT_EQ(config.patch_width, 18u);
  EXPECT_EQ(config.patch_height, 10u);
  EXPECT_EQ(config.pixel_threads, 32u);
  EXPECT_EQ(config.thread_count, 256u);
  EXPECT_EQ(config.pixel_block_width, 2u);
  // Adapters that can execute subgroups smaller than 32 threads widen the pixel block;
  // Turing also uses 4-wide because it measures faster there.
  EXPECT_EQ(Conv2dSpatialTiledPixelBlockWidth(8, "gen-12lp"), 4u);
  EXPECT_EQ(Conv2dSpatialTiledPixelBlockWidth(16, "gen-12lp"), 4u);
  EXPECT_EQ(Conv2dSpatialTiledPixelBlockWidth(32, "ampere"), 2u);
  EXPECT_EQ(Conv2dSpatialTiledPixelBlockWidth(64, "ampere"), 2u);
  EXPECT_EQ(Conv2dSpatialTiledPixelBlockWidth(0, "ampere"), 2u);
  EXPECT_EQ(Conv2dSpatialTiledPixelBlockWidth(32, "turing"), 4u);
  EXPECT_EQ(Conv2dSpatialTiledPixelBlockWidth(0, "turing"), 4u);
  EXPECT_EQ(Conv2dSpatialTiledPixelBlockWidth(32, "blackwell"), 2u);
  ASSERT_TRUE(GetConv2dSpatialTiledConfig(32, config, false, 4));
  EXPECT_EQ(config.pixel_block_width, 4u);
  EXPECT_EQ(config.pixel_threads, 16u);
  EXPECT_EQ(config.thread_count, 128u);
  EXPECT_FALSE(GetConv2dSpatialTiledConfig(32, config, false, 3));
  ASSERT_TRUE(GetConv2dSpatialTiledConfig(256, config));
  EXPECT_EQ(config.output_channels_tile, 64u);
  EXPECT_EQ(config.output_vectors_tile, 16u);
  EXPECT_EQ(config.tile_width, 8u);
  EXPECT_EQ(config.tile_height, 8u);
  EXPECT_EQ(config.thread_count, 256u);
  ASSERT_TRUE(GetConv2dSpatialTiledConfig(256, config, true));
  EXPECT_EQ(config.output_channels_tile, 32u);
  EXPECT_EQ(config.output_vectors_tile, 8u);
  EXPECT_EQ(config.tile_width, 16u);
  EXPECT_EQ(config.tile_height, 8u);
  EXPECT_EQ(config.thread_count, 256u);
  EXPECT_TRUE(Conv2dSpatialTiledPrefersWeightPrefetch(1));
  EXPECT_TRUE(Conv2dSpatialTiledPrefersWeightPrefetch(64));
  EXPECT_FALSE(Conv2dSpatialTiledPrefersWeightPrefetch(0));
  EXPECT_FALSE(Conv2dSpatialTiledPrefersWeightPrefetch(65));
  {
    const auto workgroups = [](const Conv2dSpatialTiledConfig& cfg, uint32_t out_h, uint32_t out_w,
                               uint32_t cout) {
      const uint64_t dx = (out_w + cfg.tile_width - 1) / cfg.tile_width;
      const uint64_t dy = (out_h + cfg.tile_height - 1) / cfg.tile_height;
      const uint64_t oc_tiles = (cout + cfg.output_channels_tile - 1) / cfg.output_channels_tile;
      return dx * dy * oc_tiles;
    };
    // NHWC [1, 64, 8, 512]: standard 64 groups, narrow 128 -> narrow rejected.
    Conv2dSpatialTiledConfig base_config;
    ASSERT_TRUE(GetConv2dSpatialTiledConfig(512, base_config));
    Conv2dSpatialTiledConfig narrow_config;
    ASSERT_TRUE(GetConv2dSpatialTiledConfig(512, narrow_config, true));
    EXPECT_EQ(workgroups(base_config, 64, 8, 512), 64u);
    EXPECT_EQ(workgroups(narrow_config, 64, 8, 512), 128u);
    EXPECT_FALSE(Conv2dSpatialTiledPrefersNarrowOutputTile(workgroups(base_config, 64, 8, 512),
                                                           workgroups(narrow_config, 64, 8, 512)));
    // Narrow spatial width: out_w <= 8 doubles oc_tiles without halving dx.
    EXPECT_EQ(workgroups(base_config, 16, 8, 256), 8u);
    EXPECT_EQ(workgroups(narrow_config, 16, 8, 256), 16u);
    EXPECT_FALSE(Conv2dSpatialTiledPrefersNarrowOutputTile(8u, 16u));
    EXPECT_EQ(workgroups(base_config, 16, 8, 512), 16u);
    EXPECT_EQ(workgroups(narrow_config, 16, 8, 512), 32u);
    EXPECT_FALSE(Conv2dSpatialTiledPrefersNarrowOutputTile(16u, 32u));
    // A narrow tile that keeps or reduces workgroups is still selected.
    EXPECT_TRUE(Conv2dSpatialTiledPrefersNarrowOutputTile(64u, 64u));
    EXPECT_FALSE(Conv2dSpatialTiledPrefersNarrowOutputTile(65u, 32u));
  }
  ASSERT_TRUE(GetConv2dSpatialTiledConfig(96, config));
  EXPECT_EQ(config.output_channels_tile, 32u);
  ASSERT_TRUE(GetConv2dSpatialTiledConfig(16, config));
  EXPECT_EQ(config.output_channels_tile, 16u);
  EXPECT_EQ(config.output_vectors_tile, 16u);
  EXPECT_EQ(config.output_components, 1u);
  EXPECT_EQ(config.thread_count, 256u);
  ASSERT_TRUE(GetConv2dSpatialTiledConfig(2, config));
  EXPECT_EQ(config.output_channels_tile, 2u);
  EXPECT_EQ(config.output_vectors_tile, 2u);
  EXPECT_EQ(config.output_components, 1u);
  EXPECT_EQ(config.tile_width, 16u);
  EXPECT_EQ(config.pixel_threads, 32u);
  EXPECT_EQ(config.thread_count, 64u);
  EXPECT_FALSE(config.wide_tile);
  ASSERT_TRUE(GetConv2dSpatialTiledConfig(2, config, false, 4, /*wide_tile=*/true));
  EXPECT_TRUE(config.wide_tile);
  EXPECT_EQ(config.tile_width, 32u);
  EXPECT_EQ(config.pixel_threads, 32u);
  EXPECT_EQ(config.thread_count, 64u);
  EXPECT_TRUE(Conv2dSpatialTiledFitsGeometry(1, 7, 9, 4, 7, 9, 2, 1, 1, false, 4, true));
  // Only 4-wide scalar tiles with at most two output vectors use the 32-wide row.
  for (uint32_t cout = 1; cout <= 16; ++cout) {
    Conv2dSpatialTiledConfig scalar_config;
    ASSERT_TRUE(GetConv2dSpatialTiledConfig(cout, scalar_config));
    const bool expected_scalar_wide = cout <= 2;
    EXPECT_EQ(Conv2dSpatialTiledPrefersWideScalarTile(scalar_config, 4), expected_scalar_wide)
        << "cout=" << cout;
    EXPECT_FALSE(Conv2dSpatialTiledPrefersWideScalarTile(scalar_config, 2)) << "cout=" << cout;
  }
  EXPECT_FALSE(GetConv2dSpatialTiledConfig(17, config));
  EXPECT_FALSE(GetConv2dSpatialTiledConfig(24, config));
  EXPECT_FALSE(GetConv2dSpatialTiledConfig(33, config));
  EXPECT_FALSE(GetConv2dSpatialTiledConfig(48, config));
  EXPECT_TRUE(GetConv2dSpatialTiledConfig(64, config));
  EXPECT_FALSE(GetConv2dSpatialTiledConfig(0, config));

  const Conv2dSpatialTiledConfig config32 = [] {
    Conv2dSpatialTiledConfig value;
    EXPECT_TRUE(GetConv2dSpatialTiledConfig(32, value));
    return value;
  }();
  EXPECT_TRUE(Conv2dSpatialTiledFitsDeviceLimits(config32, 32, 8, 256, config32.workgroup_storage_bytes));
  EXPECT_FALSE(Conv2dSpatialTiledFitsDeviceLimits(config32, 31, 8, 256, config32.workgroup_storage_bytes));
  EXPECT_FALSE(Conv2dSpatialTiledFitsDeviceLimits(config32, 32, 7, 256, config32.workgroup_storage_bytes));
  EXPECT_FALSE(Conv2dSpatialTiledFitsDeviceLimits(config32, 32, 8, 255, config32.workgroup_storage_bytes));
  EXPECT_FALSE(Conv2dSpatialTiledFitsDeviceLimits(config32, 32, 8, 256, config32.workgroup_storage_bytes - 1));
}

TEST(WebGpuDispatchNormalizationTest, Conv2dSpatialTiledEligibilityCoversFallbacks) {
  const std::vector<uint32_t> stride1{1, 1};
  const std::vector<uint32_t> stride2{2, 2};
  const std::vector<uint32_t> dil1{1, 1};
  const std::vector<uint32_t> dil2{2, 1};
  const auto fp32 = DataTypeImpl::GetType<float>();
  const auto fp16 = DataTypeImpl::GetType<MLFloat16>();
  constexpr int64_t max = std::numeric_limits<int64_t>::max();
  EXPECT_TRUE(CanApplyConv2dSpatialTiled(true, 1, fp32, 3, 3,
                                         stride1, dil1, 4, 32));
  EXPECT_TRUE(CanApplyConv2dSpatialTiled(true, 1, fp16, 3, 3,
                                         stride1, dil1, 8, 64));
  EXPECT_FALSE(CanApplyConv2dSpatialTiled(false, 1, fp32, 3, 3,
                                          stride1, dil1, 4, 32));
  EXPECT_FALSE(CanApplyConv2dSpatialTiled(true, 2, fp32, 3, 3,
                                          stride1, dil1, 4, 32));
  EXPECT_FALSE(CanApplyConv2dSpatialTiled(true, 1, DataTypeImpl::GetType<int32_t>(), 3, 3,
                                          stride1, dil1, 4, 32));
  EXPECT_FALSE(CanApplyConv2dSpatialTiled(true, 1, fp32, 2, 3,
                                          stride1, dil1, 4, 32));
  EXPECT_FALSE(CanApplyConv2dSpatialTiled(true, 1, fp32, 3, 3,
                                          {1, 2}, dil1, 4, 32));
  EXPECT_FALSE(CanApplyConv2dSpatialTiled(true, 1, fp32, 3, 3,
                                          {3, 3}, dil1, 4, 32));
  EXPECT_FALSE(CanApplyConv2dSpatialTiled(true, 1, fp32, 3, 3,
                                          stride1, dil2, 4, 32));
  EXPECT_FALSE(CanApplyConv2dSpatialTiled(true, 1, fp32, 3, 3,
                                          stride1, dil1, 6, 32));
  EXPECT_TRUE(CanApplyConv2dSpatialTiled(true, 1, fp32, 3, 3,
                                         stride1, dil1, 4, 16));
  EXPECT_TRUE(CanApplyConv2dSpatialTiled(true, 1, fp32, 3, 3,
                                         stride1, dil1, 4, 1));
  EXPECT_TRUE(CanApplyConv2dSpatialTiled(true, 1, fp32, 3, 3,
                                         stride1, dil1, 4, 2));
  EXPECT_FALSE(CanApplyConv2dSpatialTiled(true, 1, fp32, 3, 3,
                                          stride1, dil1, 4, 17));
  EXPECT_FALSE(CanApplyConv2dSpatialTiled(true, 1, fp32, 3, 3,
                                          stride1, dil1, 4, 24));
  EXPECT_FALSE(CanApplyConv2dSpatialTiled(true, 1, fp32, 3, 3,
                                          stride1, dil1, 4, 33));
  EXPECT_TRUE(CanApplyConv2dSpatialTiled(true, 1, fp32, 3, 3,
                                         stride1, dil1, 4, 64));
  EXPECT_FALSE(CanApplyConv2dSpatialTiled(true, 1, fp32, 3, 3,
                                          stride1, dil1, 4, 0));
  EXPECT_FALSE(CanApplyConv2dSpatialTiled(true, 1, fp32, 3, 3,
                                          stride1, dil1, max, 32));
  EXPECT_FALSE(CanApplyConv2dSpatialTiled(true, 1, fp32, 3, 3,
                                          stride1, dil1, 4, max));
  EXPECT_FALSE(CanApplyConv2dSpatialTiled(true, 1, fp32, 3, 3,
                                          stride2, dil1, 4, 32));
  EXPECT_FALSE(CanApplyConv2dSpatialTiled(true, 1, fp32, 3, 3,
                                          stride2, dil1, 4, 64));
}

TEST(WebGpuDispatchNormalizationTest, Conv2dSpatialTiledRejectsGeometryOverflow) {
  constexpr int64_t max = std::numeric_limits<int64_t>::max();
  constexpr uint32_t max_pad = std::numeric_limits<uint32_t>::max();
  EXPECT_TRUE(Conv2dSpatialTiledFitsGeometry(2, 7, 9, 4, 7, 9, 32, 1, 1));
  EXPECT_FALSE(Conv2dSpatialTiledFitsGeometry(max / 2, 7, 9, 4, 7, 9, 32, 1, 1));
  EXPECT_FALSE(Conv2dSpatialTiledFitsGeometry(1, 7, 9, 4, max, 9, 32, 1, 1));
  EXPECT_FALSE(Conv2dSpatialTiledFitsGeometry(1, 7, 9, 4, 7, 9, 32, max_pad, 1));
  EXPECT_FALSE(Conv2dSpatialTiledFitsGeometry(1, 7, 9, 4, 7, 9, 32, 1, max_pad));
  // 9 * input_channels * output_elements_per_pixel must fit in u32 (vec4 and scalar paths).
  EXPECT_FALSE(Conv2dSpatialTiledFitsGeometry(1, 7, 9, 1u << 27, 7, 9, 32, 1, 1));
  EXPECT_FALSE(Conv2dSpatialTiledFitsGeometry(1, 7, 9, 1u << 28, 7, 9, 3, 1, 1));
  // Tile coordinate plus pad must fit in signed i32.
  EXPECT_FALSE(Conv2dSpatialTiledFitsGeometry(1, 7, 9, 4, 7, 9, 32, 1, 2147483640u));
}

TEST(WebGpuDispatchNormalizationTest, PreservesValidGridsAndNormalizesOversizedAxes) {
  struct Case {
    std::array<uint32_t, 3> logical;
    uint32_t limit;
    std::array<uint32_t, 3> expected;
  };
  const Case cases[] = {
      {{1, 1, 65535}, 65535, {1, 1, 65535}},
      {{1, 1, 65536}, 65535, {256, 256, 1}},
      {{1, 1, 70000}, 65535, {265, 265, 1}},
      {{1, 1, 131072}, 65535, {363, 363, 1}},
      {{7, 1, 1}, 5, {3, 3, 1}},
      {{1, 7, 1}, 5, {3, 3, 1}},
      {{1, 1, 7}, 5, {3, 3, 1}},
      {{7, 3, 2}, 5, {4, 4, 4}},
      {{65535, 65535, 1}, 65535, {65535, 65535, 1}},
  };
  for (const auto& test_case : cases) {
    auto actual = test_case.logical;
    SCOPED_TRACE(::testing::PrintToString(actual));
    ASSERT_STATUS_OK(webgpu::detail::NormalizeDispatchGroupSize(
        actual[0], actual[1], actual[2], test_case.limit));
    EXPECT_EQ(actual, test_case.expected);
  }
}

TEST(WebGpuDispatchNormalizationTest, RejectsInvalidAndUnrepresentableCounts) {
  constexpr uint32_t max = std::numeric_limits<uint32_t>::max();
  const std::array<uint32_t, 3> invalid_grids[] = {
      {0, 1, 1}, {1, 0, 1}, {1, 1, 0}, {65536, 65536, 1}, {max, max, max}, {1, 1, max}};
  for (auto actual : invalid_grids) {
    SCOPED_TRACE(::testing::PrintToString(actual));
    const auto original = actual;
    const auto status = webgpu::detail::NormalizeDispatchGroupSize(actual[0], actual[1], actual[2], 65535);
    EXPECT_FALSE(status.IsOK());
    EXPECT_EQ(actual, original);
  }
  uint32_t overflow_x = 1, overflow_y = 1, overflow_z = max;
  const auto normalized_overflow = webgpu::detail::NormalizeDispatchGroupSize(
      overflow_x, overflow_y, overflow_z, 65535);
  EXPECT_NE(normalized_overflow.ErrorMessage().find("normalized dispatch group count"), std::string::npos);
  uint32_t x = 1, y = 1, z = 1;
  EXPECT_FALSE(webgpu::detail::NormalizeDispatchGroupSize(x, y, z, 0).IsOK());
  x = 126;
  EXPECT_FALSE(webgpu::detail::NormalizeDispatchGroupSize(x, y, z, 5).IsOK());

  x = max;
  ASSERT_STATUS_OK(webgpu::detail::NormalizeDispatchGroupSize(x, y, z, max));
  EXPECT_EQ(x, max);
}

// Supplies node metadata to ComputeContextBase; Compute() is not called.
class DispatchTestKernel final : public OpKernel {
 public:
  explicit DispatchTestKernel(const OpKernelInfo& info) : OpKernel(info) {}
  Status Compute(OpKernelContext*) const override { return Status::OK(); }
};

template <typename T>
void RunAndReadProgram(WebGpuExecutionProvider& ep, const ProgramBase& program,
                       WGPUBuffer output_buffer, std::vector<T>& output_data) {
  auto& context = WebGpuContextFactory::GetContext(ep.GetDeviceId());
  ConfigOptions options;
  Model model("dispatch_padding", false, DefaultLoggingManager().DefaultLogger());
  auto& node = model.MainGraph().AddNode("unused", "Identity", "", {}, {});
  auto kernel_def = KernelDefBuilder().SetName("Identity").Provider(kWebGpuExecutionProvider).SinceVersion(1).Build();
  const std::unordered_map<int, OrtValue> initializers;
  const OrtValueNameIdxMap values;
  const DataTransferManager transfers;
  const AllocatorMap allocators;
  OpKernelInfo info(node, *kernel_def, ep, initializers, values, transfers, allocators, options);
  DispatchTestKernel kernel(info);
  ComputeContextBase compute_context(context, ep, kernel);
  ASSERT_STATUS_OK(compute_context.RunProgram(program));
  ASSERT_STATUS_OK(ep.BufferManager().Download(ep.Recording(), output_buffer, output_data.data(),
                                               output_data.size() * sizeof(T)));
}

Status RunProgramForStatus(WebGpuExecutionProvider& ep, const ProgramBase& program) {
  auto& context = WebGpuContextFactory::GetContext(ep.GetDeviceId());
  ConfigOptions options;
  Model model("dispatch_padding", false, DefaultLoggingManager().DefaultLogger());
  auto& node = model.MainGraph().AddNode("unused", "Identity", "", {}, {});
  auto kernel_def = KernelDefBuilder().SetName("Identity").Provider(kWebGpuExecutionProvider).SinceVersion(1).Build();
  const std::unordered_map<int, OrtValue> initializers;
  const OrtValueNameIdxMap values;
  const DataTransferManager transfers;
  const AllocatorMap allocators;
  OpKernelInfo info(node, *kernel_def, ep, initializers, values, transfers, allocators, options);
  DispatchTestKernel kernel(info);
  ComputeContextBase compute_context(context, ep, kernel);
  return compute_context.RunProgram(program);
}

template <typename T>
wgpu::Buffer CreateStorageBuffer(WebGpuExecutionProvider& ep, std::vector<T>& data) {
  const size_t size = data.size() * sizeof(T);
  auto buffer = wgpu::Buffer::Acquire(ep.BufferManager().Create(
      ep.Recording(), size, wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopySrc | wgpu::BufferUsage::CopyDst));
  ep.BufferManager().Upload(ep.Recording(), data.data(), buffer.Get(), size);
  return buffer;
}

class WebGpuDispatchExecutionTest : public ::testing::Test {
 protected:
  void SetUp() override {
    ConfigOptions options;
    ep_ = WebGpuProviderFactoryCreator::Create(options)->CreateProvider();
    ASSERT_NE(ep_, nullptr);
    ep_->SetLogger(&DefaultLoggingManager().DefaultLogger());
    ASSERT_TRUE(WebGpuContextFactory::GetContext(0).HasDevice());
  }

  WebGpuExecutionProvider& Ep() { return static_cast<WebGpuExecutionProvider&>(*ep_); }

 private:
  std::unique_ptr<IExecutionProvider> ep_;
};

// Exercise the common dispatch gate without an OpKernelContext. A shader input
// with a backing view must read its offset from uniforms.
class BindingBudgetProgram final : public Program<BindingBudgetProgram> {
 public:
  explicit BindingBudgetProgram(size_t views) : Program{"BindingBudgetProbe"}, views_{views} {}

  Status GenerateShaderCode(ShaderHelper& shader) const override {
    size_t views = 0;
    auto& body = shader.MainFunctionBody();
    body << "if (global_idx > 0u) { return; }\nvar sum = 0.0;\n";
    for (size_t i = 0; i < Inputs().size(); ++i) {
      const auto& input = shader.AddInput("arg" + std::to_string(i), ShaderUsage::None);
      const auto read = input.GetByOffset("0u");
      if (read.find("uniforms.") != std::string::npos) {
        ORT_RETURN_IF_NOT(Inputs()[i].allow_packing, "Opted-out input was packed");
        ++views;
      }
      if (Inputs()[i].var_type == ProgramVariableDataType::Float16) {
        // Register the matrix load's offset constraint without emitting a matrix
        // instruction, so the test only requires shader-f16 support.
        (void)input.SubgroupMatrixLoad("SgMatLeft", "row_major", "0u", "16u");
      }
      body << "sum += f32(" << read << ");\n";
    }
    ORT_RETURN_IF_NOT(views == views_, "Expected ", views_, " input views, got ", views);
    const auto& output = shader.AddOutput("result", ShaderUsage::None);
    body << output.SetByOffset("0u", "sum") << ";\n";
    return Status::OK();
  }

 private:
  size_t views_;
};

TEST_F(WebGpuDispatchExecutionTest, StorageBindingBudget) {
  const auto limit = WebGpuContextFactory::GetContext(Ep().GetDeviceId()).DeviceLimits().maxStorageBuffersPerShaderStage;
  std::vector<float> data{3.f}, result{0.f};
  auto source = CreateStorageBuffer(Ep(), data);
  auto destination = CreateStorageBuffer(Ep(), result);
  const OrtMemoryInfo info(WEBGPU_BUFFER, OrtDeviceAllocator, WebGpuDevice(0), OrtMemTypeDefault);
  Tensor input(DataTypeImpl::GetType<float>(), TensorShape{1}, source.Get(), info);
  Tensor output(DataTypeImpl::GetType<float>(), TensorShape{1}, destination.Get(), info);
  for (const auto count : {limit - 1, limit, limit + 1}) {
    SCOPED_TRACE(count);
    BindingBudgetProgram program{count < limit ? 0u : count - limit + 2u};
    for (uint32_t i = 0; i < count; ++i) {
      program.AddInput({&input, ProgramTensorMetadataDependency::Type});
    }
    program.AddOutput({&output, ProgramTensorMetadataDependency::None}).SetDispatchGroupSize(1);
    ASSERT_NO_FATAL_FAILURE(RunAndReadProgram(Ep(), program, destination.Get(), result));
    EXPECT_EQ(result.front(), 3.f * count);
    for (const auto& original : program.Inputs()) {
      EXPECT_EQ(original.tensor, &input);
      EXPECT_FALSE(original.is_buffer_view);
    }
  }
  // Preserve the first input and pack the next two, even when all share the same source.
  BindingBudgetProgram mixed{2};
  mixed.AddInput(ProgramInput::NoPack({&input, ProgramTensorMetadataDependency::Type}));
  for (uint32_t i = 1; i < limit; ++i) {
    mixed.AddInput({&input, ProgramTensorMetadataDependency::Type});
  }
  mixed.AddOutput({&output, ProgramTensorMetadataDependency::None}).SetDispatchGroupSize(1);
  ASSERT_NO_FATAL_FAILURE(RunAndReadProgram(Ep(), mixed, destination.Get(), result));
  EXPECT_EQ(result.front(), 3.f * limit);

  for (uint32_t eligible : {0u, 2u}) {
    BindingBudgetProgram program{0};
    for (uint32_t i = 0; i < limit + 1; ++i) {
      if (i < eligible) {
        program.AddInput({&input, ProgramTensorMetadataDependency::Type});
      } else {
        program.AddInput(ProgramInput::NoPack({&input, ProgramTensorMetadataDependency::Type}));
      }
    }
    program.AddOutput({&output, ProgramTensorMetadataDependency::None}).SetDispatchGroupSize(1);
    const auto status = RunProgramForStatus(Ep(), program);
    ASSERT_STATUS_NOT_OK_AND_HAS_SUBSTR(status, "after eligible input packing");
    EXPECT_EQ(status.Code(), common::StatusCode::NOT_IMPLEMENTED);
  }
}

TEST_F(WebGpuDispatchExecutionTest, StorageBindingFp16Alignment) {
  const auto& context = WebGpuContextFactory::GetContext(Ep().GetDeviceId());
  if (!context.DeviceHasFeature(wgpu::FeatureName::ShaderF16)) GTEST_SKIP() << "shader-f16 is unavailable";
  const auto limit = context.DeviceLimits().maxStorageBuffersPerShaderStage;
  // Three halves per input require a padding element before the next view.
  std::vector<MLFloat16> data{MLFloat16(3.f), MLFloat16(2.f), MLFloat16(1.f), MLFloat16(0.f)};
  std::vector<float> result{0.f};
  auto source = CreateStorageBuffer(Ep(), data);
  auto destination = CreateStorageBuffer(Ep(), result);
  const OrtMemoryInfo info(WEBGPU_BUFFER, OrtDeviceAllocator, WebGpuDevice(0), OrtMemTypeDefault);
  Tensor input(DataTypeImpl::GetType<MLFloat16>(), TensorShape{3}, source.Get(), info);
  Tensor output(DataTypeImpl::GetType<float>(), TensorShape{1}, destination.Get(), info);
  BindingBudgetProgram program{2};
  for (uint32_t i = 0; i < limit; ++i) {
    program.AddInput({&input, ProgramTensorMetadataDependency::Type});
  }
  program.AddOutput({&output}).SetDispatchGroupSize(1);
  ASSERT_NO_FATAL_FAILURE(RunAndReadProgram(Ep(), program, destination.Get(), result));
  EXPECT_EQ(result.front(), 3.f * limit);
}

TEST_F(WebGpuDispatchExecutionTest, StorageBindingExclusions) {
  const auto limit = WebGpuContextFactory::GetContext(Ep().GetDeviceId()).DeviceLimits().maxStorageBuffersPerShaderStage;
  std::vector<float> data{3.f};
  auto source = CreateStorageBuffer(Ep(), data);
  auto destination = CreateStorageBuffer(Ep(), data);
  const OrtMemoryInfo info(WEBGPU_BUFFER, OrtDeviceAllocator, WebGpuDevice(0), OrtMemTypeDefault);
  Tensor input(DataTypeImpl::GetType<float>(), TensorShape{1}, source.Get(), info);
  Tensor output(DataTypeImpl::GetType<float>(), TensorShape{1}, destination.Get(), info);
  Tensor output_alias(DataTypeImpl::GetType<float>(), TensorShape{1}, destination.Get(), info);
  // Only one ordinary input remains eligible. The planner must reject the layout
  // before any copy or shader build, including when two tensors alias one buffer.
  for (auto protected_input : {ProgramInput{&output_alias},
                               ProgramInput::BufferView(&input, ProgramTensorMetadataDependency::Type, {1}, 0)}) {
    BindingBudgetProgram program{0};
    program.AddInput(std::move(protected_input)).AddInput({&input});
    for (uint32_t i = 2; i < limit; ++i) {
      program.AddInput(ProgramInput::NoPack({&input}));
    }
    program.AddOutput({&output}).SetDispatchGroupSize(1);
    ASSERT_STATUS_NOT_OK_AND_HAS_SUBSTR(RunProgramForStatus(Ep(), program), "after eligible input packing");
  }

  auto args = CreateStorageBuffer(Ep(), data);
  Tensor indirect_args(DataTypeImpl::GetType<float>(), TensorShape{1}, args.Get(), info);
  Tensor indirect_alias(DataTypeImpl::GetType<float>(), TensorShape{1}, args.Get(), info);
  BindingBudgetProgram indirect{0};
  indirect.AddInput({&indirect_alias}).AddInput({&input});
  for (uint32_t i = 3; i < limit; ++i) {
    indirect.AddInput(ProgramInput::NoPack({&input}));
  }
  indirect.SetIndirectDispatchTensor(&indirect_args).AddOutput({&output});
  ASSERT_STATUS_NOT_OK_AND_HAS_SUBSTR(RunProgramForStatus(Ep(), indirect), "after eligible input packing");
}

TEST_F(WebGpuDispatchExecutionTest, PackedMatMulSupportsNonDefaultValidTuning) {
  constexpr uint32_t M = 4;
  constexpr uint32_t N = 64;
  constexpr uint32_t K = 32;
  std::vector<float> a_data(M * K);
  std::vector<float> b_data(K * N);
  std::vector<float> output_data(M * N, 0.0f);
  for (size_t i = 0; i < a_data.size(); ++i) {
    a_data[i] = static_cast<float>(static_cast<int>(i % 7) - 3) * 0.125f;
  }
  for (size_t i = 0; i < b_data.size(); ++i) {
    b_data[i] = static_cast<float>(static_cast<int>(i % 11) - 5) * 0.0625f;
  }

  auto a_buffer = CreateStorageBuffer(Ep(), a_data);
  auto b_buffer = CreateStorageBuffer(Ep(), b_data);
  auto output_buffer = CreateStorageBuffer(Ep(), output_data);
  const OrtMemoryInfo memory_info(
      WEBGPU_BUFFER, OrtDeviceAllocator, webgpu::WebGpuDevice(0), OrtMemTypeDefault);
  Tensor a(DataTypeImpl::GetType<float>(), TensorShape{M, K}, a_buffer.Get(), memory_info);
  Tensor b(DataTypeImpl::GetType<float>(), TensorShape{K, N}, b_buffer.Get(), memory_info);
  Tensor output(DataTypeImpl::GetType<float>(), TensorShape{M, N}, output_buffer.Get(), memory_info);

  const TensorShape outer_dims{};
  const TensorShape a_program_shape = CreateMatMulIntermediateShape(outer_dims, M, K, 4);
  const TensorShape b_program_shape = CreateMatMulIntermediateShape(outer_dims, K, N, 4);
  const TensorShape output_program_shape{1, M, N / 4};
  InlinedVector<int64_t> elements_per_thread{4, 2, 1};
  const Activation activation;
  MatMulProgram program{activation, /*bias=*/false, /*is_vec4=*/true,
                        elements_per_thread, /*is_channels_last=*/true,
                        /*split_dim_inner=*/1, /*tile_inner=*/64};
  program.AddInputs({{&a, ProgramTensorMetadataDependency::TypeAndRank, a_program_shape, 4},
                     {&b, ProgramTensorMetadataDependency::TypeAndRank, b_program_shape, 4}})
      .AddUniformVariables({{M}, {N}, {K}, {uint32_t{1}}, {uint32_t{1}}, {uint32_t{1}}, {uint32_t{1}}})
      .AddIndices(outer_dims)
      .SetDispatchGroupSize(1, 1, 1)
      .SetWorkgroupSize(16, 4, 1)
      .AddOutput(ProgramOutput(&output, ProgramTensorMetadataDependency::Rank,
                               output_program_shape, 4));
  AppendActivationUniformsData(activation, program);

  RunAndReadProgram(Ep(), program, output_buffer.Get(), output_data);
  for (uint32_t m = 0; m < M; ++m) {
    for (uint32_t n = 0; n < N; ++n) {
      float expected = 0.0f;
      for (uint32_t k = 0; k < K; ++k) {
        expected += a_data[m * K + k] * b_data[k * N + n];
      }
      EXPECT_NEAR(output_data[m * N + n], expected, 1e-5f)
          << "at output (" << m << ", " << n << ")";
    }
  }
}

TEST_F(WebGpuDispatchExecutionTest, MatMulPackedSplitKMatchesReference) {
  constexpr uint32_t M = 4;
  constexpr uint32_t N = 64;
  constexpr uint32_t K = 128;
  constexpr uint32_t split_k = 32;
  constexpr uint32_t splits = 4;
  std::vector<float> a_data(M * K);
  std::vector<float> b_data(K * N);
  std::vector<float> output_data(M * N, 0.0f);
  for (size_t i = 0; i < a_data.size(); ++i) {
    a_data[i] = static_cast<float>(static_cast<int>(i % 13) - 6) / 8.0f;
  }
  for (size_t i = 0; i < b_data.size(); ++i) {
    b_data[i] = static_cast<float>(static_cast<int>(i % 11) - 5) / 16.0f;
  }
  auto a_buffer = CreateStorageBuffer(Ep(), a_data);
  auto b_buffer = CreateStorageBuffer(Ep(), b_data);
  auto output_buffer = CreateStorageBuffer(Ep(), output_data);
  const OrtMemoryInfo memory_info(WEBGPU_BUFFER, OrtDeviceAllocator, webgpu::WebGpuDevice(0), OrtMemTypeDefault);
  Tensor a(DataTypeImpl::GetType<float>(), TensorShape{M, K}, a_buffer.Get(), memory_info);
  Tensor b(DataTypeImpl::GetType<float>(), TensorShape{K, N}, b_buffer.Get(), memory_info);
  Tensor output(DataTypeImpl::GetType<float>(), TensorShape{M, N}, output_buffer.Get(), memory_info);

  const TensorShape outer_dims{};
  const TensorShape a_program_shape = CreateMatMulIntermediateShape(outer_dims, M, K, 4);
  const TensorShape b_program_shape = CreateMatMulIntermediateShape(outer_dims, K, N, 4);
  const TensorShape output_program_shape{1, M, N / 4};
  InlinedVector<int64_t> elements_per_thread{4, 2, 1};
  const Activation activation;
  MatMulProgram program{activation, /*bias=*/false, /*is_vec4=*/true,
                        elements_per_thread, /*is_channels_last=*/true,
                        split_k, /*tile_inner=*/split_k, /*use_f32_accumulation=*/true};
  ProgramOutput atomic_output(&output, ProgramTensorMetadataDependency::TypeAndRank,
                              output_program_shape, 4);
  atomic_output.is_atomic = true;
  program.AddInputs({{&a, ProgramTensorMetadataDependency::TypeAndRank, a_program_shape, 4},
                     {&b, ProgramTensorMetadataDependency::TypeAndRank, b_program_shape, 4}})
      .AddUniformVariables({{M}, {N}, {K}, {uint32_t{2}}, {uint32_t{1}}, {splits}, {splits}})
      .AddIndices(outer_dims)
      .AddOutput(std::move(atomic_output))
      .SetDispatchGroupSize(2, 1, splits)
      .SetWorkgroupSize(8, 4, 1);
  AppendActivationUniformsData(activation, program);
  ASSERT_NO_FATAL_FAILURE(RunAndReadProgram(Ep(), program, output_buffer.Get(), output_data));

  for (uint32_t m = 0; m < M; ++m) {
    for (uint32_t n = 0; n < N; ++n) {
      float expected = 0.0f;
      for (uint32_t k = 0; k < K; ++k) {
        expected += a_data[m * K + k] * b_data[k * N + n];
      }
      EXPECT_NEAR(output_data[m * N + n], expected, 1e-4f) << "at output (" << m << ", " << n << ")";
    }
  }
}

constexpr float kOutputPaddingCanary = -12345.0f;

void CheckResultsAndPadding(gsl::span<const float> output_data, size_t output_size, float expected) {
  ASSERT_LE(output_size, output_data.size());
  EXPECT_TRUE(std::all_of(output_data.begin(), output_data.begin() + output_size,
                          [expected](float value) { return value == expected; }));
  EXPECT_TRUE(std::all_of(output_data.begin() + output_size, output_data.end(),
                          [](float value) { return value == kOutputPaddingCanary; }))
      << "Normalization-added workgroups modified output padding.";
}

#ifndef DISABLE_CONTRIB_OPS
// Exercise the real shaders with local rows permuted relative to subgroup lanes.
// Optional 16-lane virtual populations also exercise partially populated subgroups.
template <typename Inner>
class SubgroupLayoutTestProgram final : public Program<SubgroupLayoutTestProgram<Inner>> {
 public:
  template <typename... Args>
  SubgroupLayoutTestProgram(bool partial, Args&&... args)
      : Program<SubgroupLayoutTestProgram<Inner>>{"SubgroupLayoutTest"},
        partial_{partial},
        inner_{std::forward<Args>(args)...} {}

  static constexpr auto uniform_variables = Inner::uniform_variables;

  Status GenerateShaderCode(ShaderHelper& shader) const override {
    auto prefix = std::move(shader.MainFunctionBody()).str();
    shader.MainFunctionBody() = OStringStream{4096};
    inner_.SetUseSubgroupId(this->UseSubgroupId());
    ORT_RETURN_IF_ERROR(inner_.GenerateShaderCode(shader));
    auto body = std::move(shader.MainFunctionBody()).str();
    Replace(body, "local_idx", "test_local_idx");
    if (partial_) {
      Replace(body, "subgroup_count", "(2u * subgroup_count)");
      Replace(body, "subgroup_index", "(2u * subgroup_index + sg_id / 16u)");
      Replace(body, "subgroupElect()", "(subgroupExclusiveAdd(1u) % 16u == 0u)");
      Replace(body, "subgroupAdd(1u)", "16u");
    }
    shader.MainFunctionBody() = OStringStream{4096};
    shader.MainFunctionBody() << prefix
                              << (this->WorkgroupSizeX() == 32
                                      ? "let test_local_idx = (local_idx + 8u) % 32u;\n"
                                      : "let test_local_idx = (local_idx % 32u) * (workgroup_size_x / 32u) + local_idx / 32u;\n")
                              << body;
    return Status::OK();
  }

 private:
  static void Replace(std::string& text, std::string_view from, std::string_view to) {
    for (size_t pos = 0; (pos = text.find(from, pos)) != std::string::npos; pos += to.size()) {
      text.replace(pos, from.size(), to);
    }
  }

  bool partial_;
  mutable Inner inner_;
};

bool SupportsLinearAttentionSubgroupTest(const WebGpuContext& context) {
  const auto& adapter = context.AdapterInfo();
  return context.DeviceHasFeature(wgpu::FeatureName::Subgroups) &&
         ((adapter.subgroupMinSize == 32 && adapter.subgroupMaxSize == 32) ||
          (adapter.subgroupMinSize <= 32 && adapter.subgroupMaxSize >= 32 &&
           context.DeviceHasFeature(wgpu::FeatureName::SubgroupSizeControl)));
}

TEST_F(WebGpuDispatchExecutionTest, GatedDeltaNetUsesActualSubgroupLayout) {
  const auto& context = WebGpuContextFactory::GetContext(0);
  if (!SupportsLinearAttentionSubgroupTest(context)) {
    GTEST_SKIP() << "Requires 32-lane subgroups";
  }
  const bool has_subgroup_id = context.Instance().HasWGSLLanguageFeature(wgpu::WGSLLanguageFeatureName::SubgroupId);
  constexpr uint32_t tokens = 2, dim = 128;
  std::vector<float> q_data(tokens * dim), k_data(tokens * dim), v_data(tokens * dim);
  std::vector<float> initial_data(dim * dim), expected_state(dim * dim), actual_state(dim * dim);
  std::vector<float> params_data{-0.3f, 0.6f, -0.5f, 0.4f}, expected_output(tokens * dim), actual_output(tokens * dim);
  for (size_t i = 0; i < q_data.size(); ++i) {
    q_data[i] = static_cast<float>(i % 31) / 37.0f;
    k_data[i] = static_cast<float>(i % 17) / 23.0f;
    v_data[i] = static_cast<float>(i % 13) / 19.0f;
  }
  for (size_t i = 0; i < initial_data.size(); ++i) {
    initial_data[i] = static_cast<float>(i % 11) / 211.0f;
  }
  auto q_buffer = CreateStorageBuffer(Ep(), q_data);
  auto k_buffer = CreateStorageBuffer(Ep(), k_data);
  auto v_buffer = CreateStorageBuffer(Ep(), v_data);
  auto initial_buffer = CreateStorageBuffer(Ep(), initial_data);
  auto params_buffer = CreateStorageBuffer(Ep(), params_data);
  auto output_buffer = CreateStorageBuffer(Ep(), actual_output);
  auto state_buffer = CreateStorageBuffer(Ep(), actual_state);
  const OrtMemoryInfo info(WEBGPU_BUFFER, OrtDeviceAllocator, webgpu::WebGpuDevice(0), OrtMemTypeDefault);
  const auto* fp32 = DataTypeImpl::GetType<float>();
  const TensorShape qkv_shape{tokens, 1, dim}, state_shape{1, 1, dim, dim};
  Tensor q(fp32, qkv_shape, q_buffer.Get(), info);
  Tensor k(fp32, qkv_shape, k_buffer.Get(), info);
  Tensor v(fp32, qkv_shape, v_buffer.Get(), info);
  Tensor initial(fp32, state_shape, initial_buffer.Get(), info);
  Tensor params(fp32, {tokens, 1, 2}, params_buffer.Get(), info);
  Tensor output(fp32, qkv_shape, output_buffer.Get(), info);
  Tensor state(fp32, state_shape, state_buffer.Get(), info);
  for (int variant : {0, 1, 2}) {
    const bool tree = variant == 0;
    const bool single = variant == 1;
    const bool general = variant == 2;
    if (general && !has_subgroup_id) continue;
    SCOPED_TRACE(variant);
    SubgroupLayoutTestProgram<contrib::webgpu::GatedDeltaNetProgram> program(
        /*partial=*/false, contrib::webgpu::GatedDeltaNetUpdateRule::GatedDelta,
        /*has_cu_seqlens=*/false, /*has_initial_state=*/true, /*initial_state_in_final_state=*/false,
        /*output_final_state=*/true, /*qwen_gate=*/true, /*kda_gate=*/false, /*decay_per_key_dim=*/false,
        /*dt_bias_per_key_dim=*/false, /*sigmoid_beta=*/true, /*qk_l2_norm=*/true, /*use_packed_params=*/true,
        /*capture_state_updates=*/false, /*vectorized_value_io=*/true, general, single);
    program.SetWorkgroupSize(single ? 32u : dim)
        .SetUseSubgroupId(general)
        .SetDispatchGroupSize(dim / 4u)
        .CacheHint("gdn", variant)
        .AddInputs({{&q, ProgramTensorMetadataDependency::Type},
                    {&k, ProgramTensorMetadataDependency::Type},
                    {&v, ProgramTensorMetadataDependency::Type, 4},
                    {&initial, ProgramTensorMetadataDependency::None},
                    {&params, ProgramTensorMetadataDependency::None}})
        .AddOutputs({{&output, ProgramTensorMetadataDependency::Type, 4},
                     {&state, ProgramTensorMetadataDependency::None}})
        .AddUniformVariables({{tokens}, {1u}, {1u}, {1u}, {dim}, {dim}, {0u}, {1.0f}, {-5.0f}});
    if (!tree && context.DeviceHasFeature(wgpu::FeatureName::SubgroupSizeControl)) program.SetSubgroupSize(32);
    ASSERT_NO_FATAL_FAILURE(RunAndReadProgram(Ep(), program, output_buffer.Get(), actual_output));
    ASSERT_STATUS_OK(Ep().BufferManager().Download(Ep().Recording(), state_buffer.Get(),
                                                   actual_state.data(), actual_state.size() * sizeof(float)));
    if (tree) {
      expected_output = actual_output;
      expected_state = actual_state;
    } else {
      for (size_t i = 0; i < actual_output.size(); ++i) EXPECT_NEAR(actual_output[i], expected_output[i], 1e-5f);
      for (size_t i = 0; i < actual_state.size(); ++i) EXPECT_NEAR(actual_state[i], expected_state[i], 1e-5f);
    }
  }
}

TEST_F(WebGpuDispatchExecutionTest, LinearAttentionPrepareIgnoresLocalLaneMapping) {
  const auto& context = WebGpuContextFactory::GetContext(0);
  constexpr uint32_t dk = 32;
  std::vector<float> q_data(dk), k_data(dk), decay_data{0.0f}, result(2);
  float expected = 0.0f;
  for (uint32_t i = 0; i < dk; ++i) {
    q_data[i] = static_cast<float>(i + 1) / 32;
    k_data[i] = static_cast<float>(i + 1) / 64;
    expected += q_data[i] * k_data[i];
  }
  auto q_buffer = CreateStorageBuffer(Ep(), q_data);
  auto k_buffer = CreateStorageBuffer(Ep(), k_data);
  auto decay_buffer = CreateStorageBuffer(Ep(), decay_data);
  auto output_buffer = CreateStorageBuffer(Ep(), result);
  const OrtMemoryInfo info(WEBGPU_BUFFER, OrtDeviceAllocator, webgpu::WebGpuDevice(0), OrtMemTypeDefault);
  Tensor q(DataTypeImpl::GetType<float>(), {1, 1, dk}, q_buffer.Get(), info);
  Tensor k(DataTypeImpl::GetType<float>(), {1, 1, dk}, k_buffer.Get(), info);
  Tensor decay(DataTypeImpl::GetType<float>(), {1, 1, 1}, decay_buffer.Get(), info);
  Tensor output(DataTypeImpl::GetType<float>(), {1, 1, 2}, output_buffer.Get(), info);
  // Native IDs, subgroup-only setup, partial populations, and no subgroups.
  for (int variant : {0, 1, 2, 3, 4}) {
    const bool subgroups = variant != 4;
    const bool ids = variant < 2;
    const bool partial = variant == 1 || variant == 3;
    if (subgroups && !SupportsLinearAttentionSubgroupTest(context)) continue;
    if (ids && !context.Instance().HasWGSLLanguageFeature(wgpu::WGSLLanguageFeatureName::SubgroupId)) continue;
    SCOPED_TRACE(variant);
    SubgroupLayoutTestProgram<contrib::webgpu::LinearAttentionPrepareProgram> program(partial, dk, subgroups);
    program.SetUseSubgroupId(ids).SetWorkgroupSize(32).SetDispatchGroupSize(1).CacheHint("prepare", variant);
    if (subgroups && context.DeviceHasFeature(wgpu::FeatureName::SubgroupSizeControl)) program.SetSubgroupSize(32);
    program.AddInputs({{&q, ProgramTensorMetadataDependency::TypeAndRank, 4},
                       {&k, ProgramTensorMetadataDependency::TypeAndRank, 4},
                       {&decay, ProgramTensorMetadataDependency::TypeAndRank}})
        .AddOutput({&output, ProgramTensorMetadataDependency::TypeAndRank, 2})
        .AddUniformVariables({{1u}, {1u}, {1u}, {1u}, {1u}});
    ASSERT_NO_FATAL_FAILURE(RunAndReadProgram(Ep(), program, output_buffer.Get(), result));
    EXPECT_FLOAT_EQ(result[0], 1.0f);
    EXPECT_FLOAT_EQ(result[1], expected);
  }
}

TEST_F(WebGpuDispatchExecutionTest, LinearAttentionUsesActualSubgroupLayout) {
  const auto& context = WebGpuContextFactory::GetContext(0);
  constexpr uint32_t sequence = 17, dv = 4;
  struct Case {
    uint32_t dk;
    bool partial;
    bool subgroups;
    bool ids;
  };
  for (const auto& [dk, partial, subgroups, ids] : {
           Case{64, false, true, true}, Case{64, false, true, false},
           Case{64, true, true, true}, Case{64, true, true, false},
           Case{32, true, true, false}, Case{96, false, false, false}}) {
    if (subgroups && !SupportsLinearAttentionSubgroupTest(context)) continue;
    if (ids && !context.Instance().HasWGSLLanguageFeature(wgpu::WGSLLanguageFeatureName::SubgroupId)) continue;
    SCOPED_TRACE(::testing::Message() << "dk=" << dk << ", partial=" << partial << ", subgroups=" << subgroups << ", ids=" << ids);
    std::vector<float> q_data(sequence * dk), k_data(sequence * dk, 1.0f / dk);
    std::vector<float> v_data(sequence * dv), initial_data(dk * dv, 1.0f), decay_data(sequence * 2);
    std::vector<float> beta_data(sequence, 0.5f), output_data(sequence * dv), state_data(dk * dv);
    double kq = 0.0;
    for (uint32_t row = 0; row < dk; ++row) kq += (double(row + 1) / (dk * dk)) / dk;
    for (uint32_t t = 0; t < sequence; ++t) {
      for (uint32_t row = 0; row < dk; ++row) q_data[t * dk + row] = float(row + 1) / (dk * dk);
      for (uint32_t col = 0; col < dv; ++col) v_data[t * dv + col] = float(col + 1) / dv;
      decay_data[2 * t] = 1.0f;
      decay_data[2 * t + 1] = static_cast<float>(kq);
    }
    std::vector<double> expected_state(initial_data.begin(), initial_data.end());
    std::vector<float> expected_output(sequence * dv);
    for (uint32_t t = 0; t < sequence; ++t) {
      for (uint32_t col = 0; col < dv; ++col) {
        double retrieved = 0.0, out = 0.0;
        for (uint32_t row = 0; row < dk; ++row) retrieved += expected_state[row * dv + col] / dk;
        const double delta = 0.5 * (v_data[t * dv + col] - retrieved);
        for (uint32_t row = 0; row < dk; ++row) {
          expected_state[row * dv + col] += delta / dk;
          out += expected_state[row * dv + col] * q_data[t * dk + row];
        }
        expected_output[t * dv + col] = static_cast<float>(out);
      }
    }
    auto q_buffer = CreateStorageBuffer(Ep(), q_data);
    auto k_buffer = CreateStorageBuffer(Ep(), k_data);
    auto v_buffer = CreateStorageBuffer(Ep(), v_data);
    auto initial_buffer = CreateStorageBuffer(Ep(), initial_data);
    auto decay_buffer = CreateStorageBuffer(Ep(), decay_data);
    auto beta_buffer = CreateStorageBuffer(Ep(), beta_data);
    auto output_buffer = CreateStorageBuffer(Ep(), output_data);
    auto state_buffer = CreateStorageBuffer(Ep(), state_data);
    const OrtMemoryInfo info(WEBGPU_BUFFER, OrtDeviceAllocator, webgpu::WebGpuDevice(0), OrtMemTypeDefault);
    Tensor q(DataTypeImpl::GetType<float>(), {1, sequence, dk}, q_buffer.Get(), info);
    Tensor k(DataTypeImpl::GetType<float>(), {1, sequence, dk}, k_buffer.Get(), info);
    Tensor v(DataTypeImpl::GetType<float>(), {1, sequence, dv}, v_buffer.Get(), info);
    Tensor initial(DataTypeImpl::GetType<float>(), {1, 1, dk, dv}, initial_buffer.Get(), info);
    Tensor decay(DataTypeImpl::GetType<float>(), {1, sequence, 2}, decay_buffer.Get(), info);
    Tensor beta(DataTypeImpl::GetType<float>(), {1, sequence, 1}, beta_buffer.Get(), info);
    Tensor output(DataTypeImpl::GetType<float>(), {1, sequence, dv}, output_buffer.Get(), info);
    Tensor state(DataTypeImpl::GetType<float>(), {1, 1, dk, dv}, state_buffer.Get(), info);
    SubgroupLayoutTestProgram<contrib::webgpu::LinearAttentionProgram> program(
        partial, contrib::webgpu::LinearAttentionUpdateRule::GatedDelta, true, false, true, true, true,
        /*beta_broadcast=*/false, 1, 4, subgroups ? 32 : 0, true);
    program.SetUseSubgroupId(ids).SetWorkgroupSize(dk).SetDispatchGroupSize(1).CacheHint("state", dk, partial, subgroups, ids);
    if (subgroups && context.DeviceHasFeature(wgpu::FeatureName::SubgroupSizeControl)) program.SetSubgroupSize(32);
    program.AddInputs({{&q, ProgramTensorMetadataDependency::TypeAndRank},
                       {&k, ProgramTensorMetadataDependency::TypeAndRank},
                       {&v, ProgramTensorMetadataDependency::TypeAndRank, 4},
                       {&initial, ProgramTensorMetadataDependency::TypeAndRank, 4},
                       {&decay, ProgramTensorMetadataDependency::TypeAndRank, 2},
                       {&beta, ProgramTensorMetadataDependency::TypeAndRank}})
        .AddOutputs({{&output, ProgramTensorMetadataDependency::TypeAndRank, 4},
                     {&state, ProgramTensorMetadataDependency::TypeAndRank, 4}})
        .AddUniformVariables({{1u}, {1u}, {sequence}, {dk}, {1u}, {1.0f}, {1u}, {1u}, {1u}, {1u}, {1u}});
    ASSERT_NO_FATAL_FAILURE(RunAndReadProgram(Ep(), program, output_buffer.Get(), output_data));
    ASSERT_STATUS_OK(Ep().BufferManager().Download(Ep().Recording(), state_buffer.Get(), state_data.data(), state_data.size() * sizeof(float)));
    for (size_t i = 0; i < output_data.size(); ++i) EXPECT_NEAR(output_data[i], expected_output[i], 1e-5f);
    for (size_t i = 0; i < state_data.size(); ++i) EXPECT_NEAR(state_data[i], expected_state[i], 1e-5f);
  }
}

TEST_F(WebGpuDispatchExecutionTest, LinearAttentionPreservesPaddingAfterNormalization) {
  constexpr uint32_t sequence = 16;
  constexpr uint32_t dimension = 128;
  constexpr uint32_t tiles = dimension / 4;
  std::array<uint32_t, 3> physical{tiles, 1, 1};
  // A small per-axis limit exercises padding without a large model allocation.
  ASSERT_STATUS_OK(webgpu::detail::NormalizeDispatchGroupSize(physical[0], physical[1], physical[2], 31));
  ASSERT_EQ(physical[0] * physical[1] * physical[2], 36u);

  const auto& context = WebGpuContextFactory::GetContext(0);
  const int subgroup_min_size = context.DeviceHasFeature(wgpu::FeatureName::Subgroups)
                                    ? static_cast<int>(context.AdapterInfo().subgroupMinSize)
                                    : 0;
  const bool fixed_subgroup_32 = subgroup_min_size == 32 && context.AdapterInfo().subgroupMaxSize == 32;
  for (int variant : {0, 1, 2, 3, 4}) {
    const bool use_subgroups = variant == 1 || variant == 2 || variant == 4;
    const bool use_prefill_shader = variant >= 2;
    if (use_prefill_shader && use_subgroups && !SupportsLinearAttentionSubgroupTest(context)) continue;
    if (use_subgroups && subgroup_min_size == 0) continue;
    SCOPED_TRACE(variant);
    // Back an extra batch with valid storage: a missing guard must change the
    // canaries, not depend on undefined out-of-bounds GPU access being detected.
    std::vector<float> q_data(2 * sequence * dimension, 1.0f / dimension);
    std::vector<float> zero_data(q_data.size(), 0.0f);
    std::vector<float> initial_data(2 * dimension * dimension, 1.0f);
    const int decay_components = use_prefill_shader ? 2 : 1;
    std::vector<float> decay_data(2 * sequence * decay_components, 0.0f);
    if (use_prefill_shader) {
      for (size_t i = 0; i < decay_data.size(); i += 2) decay_data[i] = 1.0f;
    }
    std::vector<float> beta_data(2 * sequence, 1.0f);
    std::vector<float> output_data(q_data.size(), kOutputPaddingCanary);
    std::vector<float> state_data(initial_data.size(), kOutputPaddingCanary);
    auto q_buffer = CreateStorageBuffer(Ep(), q_data);
    auto zero_buffer = CreateStorageBuffer(Ep(), zero_data);
    auto initial_buffer = CreateStorageBuffer(Ep(), initial_data);
    auto decay_buffer = CreateStorageBuffer(Ep(), decay_data);
    auto beta_buffer = CreateStorageBuffer(Ep(), beta_data);
    auto output_buffer = CreateStorageBuffer(Ep(), output_data);
    auto state_buffer = CreateStorageBuffer(Ep(), state_data);
    const OrtMemoryInfo memory_info(WEBGPU_BUFFER, OrtDeviceAllocator, webgpu::WebGpuDevice(0), OrtMemTypeDefault);
    const TensorShape packed_shape{2, sequence, dimension};
    const TensorShape state_shape{2, 1, dimension, dimension};
    Tensor q(DataTypeImpl::GetType<float>(), packed_shape, q_buffer.Get(), memory_info);
    Tensor zero(DataTypeImpl::GetType<float>(), packed_shape, zero_buffer.Get(), memory_info);
    Tensor initial(DataTypeImpl::GetType<float>(), state_shape, initial_buffer.Get(), memory_info);
    Tensor decay(DataTypeImpl::GetType<float>(), {2, sequence, decay_components}, decay_buffer.Get(), memory_info);
    Tensor beta(DataTypeImpl::GetType<float>(), {2, sequence, 1}, beta_buffer.Get(), memory_info);
    Tensor output(DataTypeImpl::GetType<float>(), packed_shape, output_buffer.Get(), memory_info);
    Tensor state(DataTypeImpl::GetType<float>(), state_shape, state_buffer.Get(), memory_info);
    contrib::webgpu::LinearAttentionProgram program{
        contrib::webgpu::LinearAttentionUpdateRule::GatedDelta, true, false, true, true, true,
        /*beta_broadcast=*/false,
        /*tile_v=*/1, /*components=*/4, use_subgroups ? (use_prefill_shader ? 32 : subgroup_min_size) : 0,
        use_prefill_shader};
    program.SetUseSubgroupId(variant == 2 && context.Instance().HasWGSLLanguageFeature(wgpu::WGSLLanguageFeatureName::SubgroupId));
    if (use_prefill_shader && use_subgroups && !fixed_subgroup_32) {
      program.SetSubgroupSize(32);
    }
    program.AddInputs({{&q, ProgramTensorMetadataDependency::TypeAndRank},
                       {&zero, ProgramTensorMetadataDependency::TypeAndRank},
                       {&zero, ProgramTensorMetadataDependency::TypeAndRank, 4},
                       {&initial, ProgramTensorMetadataDependency::TypeAndRank, 4},
                       {&decay, ProgramTensorMetadataDependency::TypeAndRank, decay_components},
                       {&beta, ProgramTensorMetadataDependency::TypeAndRank}})
        .AddOutputs({{&output, ProgramTensorMetadataDependency::TypeAndRank, 4},
                     {&state, ProgramTensorMetadataDependency::TypeAndRank, 4}})
        .AddUniformVariables({{uint32_t{1}}, {uint32_t{1}}, {sequence}, {dimension}, {tiles}, {1.0f}, {tiles}, {uint32_t{1}}, {uint32_t{1}}, {uint32_t{1}}, {uint32_t{1}}})
        .SetWorkgroupSize(dimension)
        .SetDispatchGroupSize(physical[0], physical[1], physical[2])
        .CacheHint("padding-regression", variant, subgroup_min_size);
    ASSERT_NO_FATAL_FAILURE(RunAndReadProgram(Ep(), program, output_buffer.Get(), output_data));
    ASSERT_STATUS_OK(Ep().BufferManager().Download(Ep().Recording(), state_buffer.Get(), state_data.data(), state_data.size() * sizeof(float)));
    // k=0 and decay=0 preserve the unit state; q sums to one.
    CheckResultsAndPadding(output_data, sequence * dimension, 1.0f);
    CheckResultsAndPadding(state_data, dimension * dimension, 1.0f);
  }
}
#endif

#if !defined(DISABLE_CONTRIB_OPS)
TEST_F(WebGpuDispatchExecutionTest, MatMulNBits8x8x8HandlesNormalizedDispatch) {
  const auto& context = WebGpuContextFactory::GetContext(Ep().GetDeviceId());
  const auto& adapter = context.AdapterInfo();
  const auto& configs = context.SubgroupMatrixConfigs();
  const bool can_set_subgroup_size = context.DeviceHasFeature(wgpu::FeatureName::SubgroupSizeControl);
  constexpr auto kF32 = wgpu::SubgroupMatrixComponentType::F32;
  const auto config = webgpu::detail::SelectSubgroupMatrixConfigFromAdapterConfigs(
      {configs.configs, configs.configCount}, adapter.subgroupMinSize, adapter.subgroupMaxSize,
      can_set_subgroup_size, {{kF32, kF32, 8, 8, 8, 32, false}});
  if (!context.DeviceHasFeature(wgpu::FeatureName::ChromiumExperimentalSubgroupMatrix) || !config) {
    GTEST_SKIP() << "Requires an 8x8x8 FP32 subgroup matrix.";
  }

  // A small logical grid normalizes from (2, 3, 1) to (2, 2, 2) with two extra workgroups.
  constexpr uint32_t M = 65, N = 128, K = 32, tile_m = 32, tile_n = 64;
  const uint32_t n_tiles = N / tile_n, m_tiles = CeilDiv(M, tile_m);
  std::array<uint32_t, 3> physical{n_tiles, m_tiles, 1};
  ASSERT_STATUS_OK(webgpu::detail::NormalizeDispatchGroupSize(physical[0], physical[1], physical[2], 2));
  ASSERT_EQ(physical, (std::array<uint32_t, 3>{2, 2, 2}));

  std::vector<float> a_data(M * K, 0.5f);
  std::vector<uint8_t> b_data(N * K / 2, 0x99);
  std::vector<float> scales_data(N, 0.25f);
  std::vector<float> output_data((M + tile_m) * N, kOutputPaddingCanary);
  auto a_buffer = CreateStorageBuffer(Ep(), a_data);
  auto b_buffer = CreateStorageBuffer(Ep(), b_data);
  auto scales_buffer = CreateStorageBuffer(Ep(), scales_data);
  auto output_buffer = CreateStorageBuffer(Ep(), output_data);
  const OrtMemoryInfo memory_info(WEBGPU_BUFFER, OrtDeviceAllocator, Ep().GetDevice(), OrtMemTypeDefault);
  Tensor a(DataTypeImpl::GetType<float>(), {M, K}, a_buffer.Get(), memory_info);
  Tensor b(DataTypeImpl::GetType<uint8_t>(), {N, 1, K / 2}, b_buffer.Get(), memory_info);
  Tensor scales(DataTypeImpl::GetType<float>(), {N, 1}, scales_buffer.Get(), memory_info);
  Tensor output(DataTypeImpl::GetType<float>(), {M + tile_m, N}, output_buffer.Get(), memory_info);
  contrib::webgpu::SubgroupMatrixMatMulNBitsProgram program{
      4, *config, tile_m, tile_n, K, false, false, false, false, false, false};
  program.AddInputs({{&a, ProgramTensorMetadataDependency::TypeAndRank},
                     {&b, ProgramTensorMetadataDependency::TypeAndRank, 4},
                     {&scales, ProgramTensorMetadataDependency::TypeAndRank}})
      .AddOutput({&output, ProgramTensorMetadataDependency::TypeAndRank})
      .AddUniformVariables({{M}, {N}, {K}, {0u}, {n_tiles}, {m_tiles}, {0u}})
      .SetWorkgroupSize(128)
      .SetDispatchGroupSize(physical[0], physical[1], physical[2]);
  if (can_set_subgroup_size) {
    program.SetSubgroupSize(config->subgroupSize);
  }
  ASSERT_NO_FATAL_FAILURE(RunAndReadProgram(Ep(), program, output_buffer.Get(), output_data));
  CheckResultsAndPadding(output_data, M * N, 4.0f);
}

template <typename T>
void CheckFlashAttentionMatrixPadding(WebGpuExecutionProvider& ep, const SubgroupMatrixConfig& config,
                                      uint32_t head_size, bool paged, bool q_bnsh, uint32_t window, bool pad_query) {
  SCOPED_TRACE(::testing::Message() << config.M << "x" << config.N << "x" << config.K
                                    << ", subgroup size=" << config.subgroupSize
                                    << ", head_size=" << head_size << ", paged=" << paged
                                    << ", q_bnsh=" << q_bnsh << ", window=" << window << ", pad_query=" << pad_query);
  constexpr uint32_t heads = 7, cache_length = 256, past_length = 129;
  const bool matrix_8x8x8 = config.Is(8, 8, 8);
  const uint32_t query_rows = matrix_8x8x8 ? 32u : 2u * config.M;
  const uint32_t valid_queries = query_rows - static_cast<uint32_t>(pad_query);
  const uint32_t total_length = past_length + valid_queries;
  const uint32_t threads = 8u * config.subgroupSize;
  std::array<uint32_t, 3> physical{heads, 1, 1};
  ASSERT_STATUS_OK(webgpu::detail::NormalizeDispatchGroupSize(physical[0], physical[1], physical[2], 5));
  const uint32_t padded_heads = physical[0] * physical[1] * physical[2];
  ASSERT_GT(padded_heads, heads);
  const size_t output_size = query_rows * heads * head_size;
  const T canary(-123.0f);
  // Keep surplus heads physically in bounds so robustness cannot hide their writes.
  std::vector<T> q_data(query_rows * padded_heads * head_size, T(0.0f));
  std::vector<T> k_data(cache_length * padded_heads * head_size, T(0.0f));
  std::vector<T> v_data(k_data.size(), T(0.0f));
  const auto sign = [](uint32_t index) { return index % 2 == 0 ? 1.0f : -1.0f; };
  const auto key_value = [](uint32_t key) {
    return static_cast<float>(key % 64) / 64.0f + 0.25f * static_cast<float>(key % 2);
  };
  for (uint32_t row = 0; row < query_rows; ++row) {
    for (uint32_t head = 0; head < heads; ++head) {
      const auto q_index = q_bnsh ? head * query_rows + row : row * heads + head;
      q_data[q_index * head_size] = T(sign(row + head));
    }
  }
  // An unwindowed FP16 PV tile at this scale would overflow an FP16 accumulator.
  const float value_scale = window == 0 && head_size == 256 && config.componentType == kPrefillF16 ? 2048.0f : 1.0f;
  for (uint32_t key = 0; key < cache_length; ++key) {
    for (uint32_t head = 0; head < heads; ++head) {
      const size_t offset = (paged ? key * heads + head : head * cache_length + key) * head_size;
      k_data[offset] = T(sign(key));
      for (uint32_t d = 0; d < head_size; ++d) {
        v_data[offset + d] = T(value_scale * (key_value(key) + static_cast<float>(d) / 256.f));
      }
    }
  }
  std::vector<T> output_data(q_data.size(), canary);
  std::vector<int32_t> block_data{0}, seqlen_k_data{static_cast<int32_t>(total_length - 1)},
      seqlens_q_data{static_cast<int32_t>(valid_queries)};
  auto q_buffer = CreateStorageBuffer(ep, q_data);
  auto k_buffer = CreateStorageBuffer(ep, k_data);
  auto v_buffer = CreateStorageBuffer(ep, v_data);
  auto output_buffer = CreateStorageBuffer(ep, output_data);
  auto block_buffer = CreateStorageBuffer(ep, block_data);
  auto seqlen_k_buffer = CreateStorageBuffer(ep, seqlen_k_data);
  auto seqlens_q_buffer = CreateStorageBuffer(ep, seqlens_q_data);
  const OrtMemoryInfo memory_info(WEBGPU_BUFFER, OrtDeviceAllocator, ep.GetDevice(), OrtMemTypeDefault);
  const auto dtype = DataTypeImpl::GetType<T>();
  const TensorShape bsnh_shape{query_rows, padded_heads * head_size};
  const TensorShape q_shape = q_bnsh ? TensorShape{1, padded_heads, query_rows, head_size} : bsnh_shape;
  Tensor q(dtype, q_shape, q_buffer.Get(), memory_info);
  Tensor k(dtype, {padded_heads, cache_length, head_size}, k_buffer.Get(), memory_info);
  Tensor v(dtype, k.Shape(), v_buffer.Get(), memory_info);
  Tensor output(dtype, bsnh_shape, output_buffer.Get(), memory_info);
  Tensor blocks(DataTypeImpl::GetType<int32_t>(), {1, 1}, block_buffer.Get(), memory_info);
  Tensor seqlen_k(DataTypeImpl::GetType<int32_t>(), {1}, seqlen_k_buffer.Get(), memory_info);
  Tensor seqlens_q(DataTypeImpl::GetType<int32_t>(), {1}, seqlens_q_buffer.Get(), memory_info);
  auto run = [&](auto& program) {
    program.AddOutput({&output, ProgramTensorMetadataDependency::TypeAndRank, 4})
        .SetWorkgroupSize(threads)
        .SetDispatchGroupSize(physical[0], physical[1], physical[2])
        .CacheHint(head_size, window != 0, q_bnsh, pad_query, config.M, config.N, config.K,
                   static_cast<uint32_t>(config.componentType));
    if (WebGpuContextFactory::GetContext(ep.GetDeviceId()).DeviceHasFeature(wgpu::FeatureName::SubgroupSizeControl)) {
      program.SetSubgroupSize(config.subgroupSize);
    }
    RunAndReadProgram(ep, program, output_buffer.Get(), output_data);
  };
  if (paged) {
    contrib::webgpu::FlashAttentionPagedPrefillSubgroupMatrixProgram program{
        static_cast<int>(head_size), heads, window != 0, config, window != 0};
    program.AddInputs({{&q, ProgramTensorMetadataDependency::TypeAndRank, 1},
                       {&k, ProgramTensorMetadataDependency::TypeAndRank, 1},
                       {&v, ProgramTensorMetadataDependency::TypeAndRank, 1},
                       {&blocks, ProgramTensorMetadataDependency::Rank},
                       {&seqlen_k, ProgramTensorMetadataDependency::None},
                       {&seqlens_q, ProgramTensorMetadataDependency::None}})
        .AddUniformVariables({{query_rows}, {1u}, {1.0f}, {1u}, {cache_length}, {heads}, {window}});
    ASSERT_NO_FATAL_FAILURE(run(program));
  } else {
    contrib::webgpu::FlashAttentionPrefillSubgroupMatrixProgram program{
        static_cast<int>(head_size), heads, window != 0, q_bnsh, false, pad_query, config, window != 0};
    program.AddInputs({{&q, ProgramTensorMetadataDependency::TypeAndRank, 1},
                       {&k, ProgramTensorMetadataDependency::TypeAndRank, 1},
                       {&v, ProgramTensorMetadataDependency::TypeAndRank, 1}});
    if (pad_query) {
      program.AddInput({&seqlens_q, ProgramTensorMetadataDependency::None});
    }
    program.AddUniformVariables({{query_rows}, {1u}, {1.0f}, {1u}, {cache_length}, {total_length}, {window}});
    ASSERT_NO_FATAL_FAILURE(run(program));
  }
  for (uint32_t row = 0; row < query_rows; ++row) {
    const uint32_t query_end = past_length + row + 1;
    const uint32_t key_end = window != 0 ? std::min(query_end, total_length) : total_length;
    const uint32_t key_start = window != 0 ? query_end - window : 0u;
    for (uint32_t head = 0; head < heads; ++head) {
      float numerator = 0.0f;
      float denominator = 0.0f;
      for (uint32_t key = key_start; key < key_end; ++key) {
        const float weight = std::exp(sign(row + head) * sign(key));
        numerator += weight * key_value(key);
        denominator += weight;
      }
      for (uint32_t d = 0; d < head_size; ++d) {
        const float expected = denominator == 0.0f ? 0.0f
                                                   : value_scale * (numerator / denominator + static_cast<float>(d) / 256.f);
        const auto result = static_cast<float>(output_data[(row * heads + head) * head_size + d]);
        ASSERT_NEAR(result, expected, value_scale * 0.001f)
            << "at query row " << row << ", head " << head << ", channel " << d;
      }
    }
  }
  EXPECT_TRUE(std::all_of(output_data.begin() + output_size, output_data.end(),
                          [canary](T value) { return value == canary; }))
      << "Normalization-added workgroups modified output padding.";
}

void TestFlashAttentionMatrixPrefillPreservesPadding(const ConfigOptions& options) {
  std::unique_ptr<IExecutionProvider> provider;
  try {
    provider = WebGpuProviderFactoryCreator::Create(options)->CreateProvider();
  } catch (const OnnxRuntimeException& error) {
    GTEST_SKIP() << "WebGPU matrix backend is unavailable: " << error.what();
  }
  auto& ep = static_cast<WebGpuExecutionProvider&>(*provider);
  ep.SetLogger(&DefaultLoggingManager().DefaultLogger());
  const auto& context = WebGpuContextFactory::GetContext(ep.GetDeviceId());
  if (!context.DeviceHasFeature(wgpu::FeatureName::ChromiumExperimentalSubgroupMatrix)) {
    GTEST_SKIP() << "Subgroup matrices are unavailable.";
  }
  struct Case {
    uint32_t head_size;
    bool paged;
    bool q_bnsh;
    uint32_t window;
    bool pad_query = false;
  };
  constexpr std::array<Case, 6> cases_8x8x8{{
      {64, false, false, 17},
      {72, false, true, 0},
      {128, true, false, 1},
      {136, true, false, 17},
      {256, false, false, 0},
      {128, false, false, 1, true},
  }};
  constexpr std::array<Case, 5> cases_wide{{
      {128, false, true, 0},
      {128, true, false, 1},
      {256, false, false, 17},
      {256, true, false, 0},
      {128, false, false, 1, true},
  }};
  bool tested = false;
  for (const auto& preference : kPrefillMatrixTestConfigs) {
    const auto config = GetPrefillMatrixTestConfig(context, preference);
    if (!config) {
      continue;
    }
    const auto cases = config->Is(8, 8, 8) ? gsl::span<const Case>{cases_8x8x8} : gsl::span<const Case>{cases_wide};
    for (const auto& c : cases) {
      if (config->componentType == kPrefillF16) {
        ASSERT_NO_FATAL_FAILURE(CheckFlashAttentionMatrixPadding<MLFloat16>(
            ep, *config, c.head_size, c.paged, c.q_bnsh, c.window, c.pad_query));
      } else {
        ASSERT_NO_FATAL_FAILURE(CheckFlashAttentionMatrixPadding<float>(
            ep, *config, c.head_size, false, c.q_bnsh, c.window, c.pad_query));
      }
    }
    tested = true;
  }
  if (!tested) {
    GTEST_SKIP() << "No supported prefill matrix configuration.";
  }
}

TEST(WebGpuDispatchNormalizationTest, FlashAttentionMatrixPrefillPreservesPadding) {
  TestFlashAttentionMatrixPrefillPreservesPadding(ConfigOptions{});
}

#if defined(_WIN32) && defined(DAWN_ENABLE_VULKAN)
TEST(WebGpuDispatchNormalizationTest, FlashAttentionMatrixPrefillPreservesPaddingVulkan) {
  ConfigOptions options;
  ASSERT_STATUS_OK(options.AddConfigEntry(webgpu::options::kDawnBackendType, webgpu::options::kDawnBackendType_Vulkan));
  TestFlashAttentionMatrixPrefillPreservesPadding(options);
}
#endif

void CheckQLoRADownPadding(WebGpuExecutionProvider& ep, bool dp4a, bool subgroups) {
  auto& context = WebGpuContextFactory::GetContext(0);
  const auto& adapter = context.AdapterInfo();
  const bool fixed_subgroup_32 = adapter.subgroupMinSize == 32 && adapter.subgroupMaxSize == 32;
  if (subgroups &&
      (!context.DeviceHasFeature(wgpu::FeatureName::Subgroups) ||
       !context.Instance().HasWGSLLanguageFeature(wgpu::WGSLLanguageFeatureName::SubgroupId) ||
       (!fixed_subgroup_32 &&
        (!context.DeviceHasFeature(wgpu::FeatureName::SubgroupSizeControl) ||
         adapter.subgroupMinSize > 32 || adapter.subgroupMaxSize < 32)))) {
    GTEST_SKIP() << "QLoRA subgroup decode requires 32-lane subgroups and subgroup_id.";
  }

  constexpr uint32_t N = 24, K = 512, rank = 32, tile_n = 8;
  const uint32_t batches = dp4a ? 2 : 1;
  const uint32_t base_groups = batches * (N / tile_n);
  const uint32_t down_groups = dp4a ? batches * 8 : 4;
  const OrtMemoryInfo memory_info(WEBGPU_BUFFER, OrtDeviceAllocator, webgpu::WebGpuDevice(0), OrtMemTypeDefault);
  // Exercise both cube and square normalization with small physical buffers.
  for (uint32_t limit : {dp4a ? 3u : 2u, 5u}) {
    SCOPED_TRACE(limit);
    std::array<uint32_t, 3> physical{base_groups + down_groups, 1, 1};
    ASSERT_STATUS_OK(webgpu::detail::NormalizeDispatchGroupSize(physical[0], physical[1], physical[2], limit));
    const uint32_t physical_count = physical[0] * physical[1] * physical[2];
    ASSERT_GT(physical_count, base_groups + down_groups);
    const uint32_t padded_batches = dp4a ? CeilDiv(physical_count - base_groups, 8u) : 1;
    const uint32_t padded_ranks = dp4a ? rank : (physical_count - base_groups) * 8;
    // Oversize the backing buffers so an unguarded shader writes the canary
    // instead of accessing unallocated GPU memory, even with robustness enabled.
    std::vector<float> x_data(padded_batches * K, 0.5f);
    std::vector<uint32_t> xq_data(padded_batches * K / 4, 0x40404040u);
    std::vector<float> xs_data(padded_batches * K / 128, 1.0f / 128.0f);
    std::vector<uint8_t> w_data(N * K / 2, 0x99);
    std::vector<float> s_data(N * K / 32, 0.03125f);
    std::vector<uint8_t> aq_data(padded_ranks * K, 129);
    std::vector<float> as_data(padded_ranks * K / 32, 0.0625f);
    std::vector<float> output_data(batches * N + rank, kOutputPaddingCanary);
    std::vector<float> down_data(padded_batches * padded_ranks, kOutputPaddingCanary);
    auto x_buffer = CreateStorageBuffer(ep, x_data);
    auto xq_buffer = CreateStorageBuffer(ep, xq_data);
    auto xs_buffer = CreateStorageBuffer(ep, xs_data);
    auto w_buffer = CreateStorageBuffer(ep, w_data);
    auto s_buffer = CreateStorageBuffer(ep, s_data);
    auto aq_buffer = CreateStorageBuffer(ep, aq_data);
    auto as_buffer = CreateStorageBuffer(ep, as_data);
    auto output_buffer = CreateStorageBuffer(ep, output_data);
    auto down_buffer = CreateStorageBuffer(ep, down_data);
    Tensor x(DataTypeImpl::GetType<float>(), {batches, 1, K}, x_buffer.Get(), memory_info);
    Tensor xq(DataTypeImpl::GetType<uint32_t>(), {batches, 1, K / 4}, xq_buffer.Get(), memory_info);
    Tensor xs(DataTypeImpl::GetType<float>(), {batches, 1, 1, K / 128}, xs_buffer.Get(), memory_info);
    Tensor w(DataTypeImpl::GetType<uint8_t>(), {N, K / 32, 16}, w_buffer.Get(), memory_info);
    Tensor s(DataTypeImpl::GetType<float>(), {N, K / 32}, s_buffer.Get(), memory_info);
    Tensor aq(DataTypeImpl::GetType<uint8_t>(), {rank, K / 32, 32}, aq_buffer.Get(), memory_info);
    Tensor as(DataTypeImpl::GetType<float>(), {rank, K / 32}, as_buffer.Get(), memory_info);
    Tensor output(DataTypeImpl::GetType<float>(), {batches, 1, N}, output_buffer.Get(), memory_info);
    Tensor down(DataTypeImpl::GetType<float>(), {batches, 1, rank}, down_buffer.Get(), memory_info);
    if (dp4a) {
      contrib::webgpu::DP4AMatMulNBitsKParallelProgram program{
          32, tile_n, 4, false, false, false, false, false, false, true, false, true};
      program.AddInputs({{&xq, ProgramTensorMetadataDependency::TypeAndRank, 4},
                         {&xs, ProgramTensorMetadataDependency::TypeAndRank},
                         {&w, ProgramTensorMetadataDependency::TypeAndRank, 16},
                         {&s, ProgramTensorMetadataDependency::TypeAndRank},
                         {&aq, ProgramTensorMetadataDependency::Type, 16},
                         {&as, ProgramTensorMetadataDependency::Type}})
          .AddOutputs({{&output, ProgramTensorMetadataDependency::TypeAndRank},
                       {&down, ProgramTensorMetadataDependency::Type}})
          .AddUniformVariables({{batches}, {1u}, {N}, {K}, {K / 16}, {K / 32}, {32u}, {N / tile_n}, {0u}, {0u}, {1u}})
          .SetWorkgroupSize(128)
          .SetDispatchGroupSize(physical[0], physical[1], physical[2]);
      ASSERT_NO_FATAL_FAILURE(RunAndReadProgram(ep, program, output_buffer.Get(), output_data));
    } else {
      contrib::webgpu::MatMulNBitsProgram program{
          tile_n, 4, false, false, false, false, false, 32, false, false, false, true, subgroups};
      program.AddInputs({{&x, ProgramTensorMetadataDependency::TypeAndRank, 4},
                         {&w, ProgramTensorMetadataDependency::TypeAndRank, 16},
                         {&s, ProgramTensorMetadataDependency::TypeAndRank},
                         {&aq, ProgramTensorMetadataDependency::Type, 16},
                         {&as, ProgramTensorMetadataDependency::Type}})
          .AddOutputs({{&output, ProgramTensorMetadataDependency::TypeAndRank},
                       {&down, ProgramTensorMetadataDependency::Type}})
          .AddUniformVariables({{1u}, {N}, {K}, {K / 4}, {K / 32}, {32u}, {K / 32}, {0u}, {N / tile_n}, {1u}, {0u}, {1u}})
          .SetWorkgroupSize(128)
          .SetUseSubgroupId(subgroups)
          .SetDispatchGroupSize(physical[0], physical[1], physical[2]);
      if (subgroups && !fixed_subgroup_32) {
        program.SetSubgroupSize(32);
      }
      ASSERT_NO_FATAL_FAILURE(RunAndReadProgram(ep, program, output_buffer.Get(), output_data));
    }
    ASSERT_STATUS_OK(ep.BufferManager().Download(ep.Recording(), down_buffer.Get(), down_data.data(),
                                                 down_data.size() * sizeof(float)));
    CheckResultsAndPadding(output_data, batches * N, 8.0f);
    CheckResultsAndPadding(down_data, batches * rank, 16.0f);
  }
}

TEST_F(WebGpuDispatchExecutionTest, QLoRASharedDownPreservesPaddingAfterNormalization) {
  CheckQLoRADownPadding(Ep(), false, false);
}

TEST_F(WebGpuDispatchExecutionTest, QLoRASubgroupDownPreservesPaddingAfterNormalization) {
  CheckQLoRADownPadding(Ep(), false, true);
}

TEST_F(WebGpuDispatchExecutionTest, QLoRADP4ADownPreservesPaddingAfterNormalization) {
  CheckQLoRADownPadding(Ep(), true, false);
}
#endif  // !defined(DISABLE_CONTRIB_OPS)

class LogicalDispatchProbeProgram final : public Program<LogicalDispatchProbeProgram> {
 public:
  LogicalDispatchProbeProgram() : Program{"LogicalDispatchProbe"} {}
  ORT_DISALLOW_COPY_ASSIGNMENT_AND_MOVE(LogicalDispatchProbeProgram);

  static constexpr std::array<uint32_t, 3> kWorkgroupSize{4, 2, 2};
  static constexpr uint32_t kValuesPerWorkgroup = 6;

  WEBGPU_PROGRAM_DEFINE_UNIFORM_VARIABLES(
      {"logical_dispatch_x", ProgramUniformVariableDataType::Uint32},
      {"logical_dispatch_y", ProgramUniformVariableDataType::Uint32},
      {"logical_dispatch_z", ProgramUniformVariableDataType::Uint32});

  Status GenerateShaderCode(ShaderHelper& shader) const override {
    const auto& output = shader.AddOutput("output", ShaderUsage::UseValueTypeAlias);
    InitializeLogicalWorkgroupIDAndGlobalID(shader);
    // Padded groups must return uniformly before this barrier.
    shader.MainFunctionBody() << R"(
  workgroupBarrier();
  if (all(local_id == vec3u(workgroup_size_x - 1u, workgroup_size_y - 1u, workgroup_size_z - 1u))) {
    let offset = workgroup_idx * 6u;
)"
                              << output.SetByOffset("offset", "f32(logical_workgroup_id.x)") << "\n"
                              << output.SetByOffset("offset + 1u", "f32(logical_workgroup_id.y)") << "\n"
                              << output.SetByOffset("offset + 2u", "f32(logical_workgroup_id.z)") << "\n"
                              << output.SetByOffset("offset + 3u", "f32(logical_global_id.x)") << "\n"
                              << output.SetByOffset("offset + 4u", "f32(logical_global_id.y)") << "\n"
                              << output.SetByOffset("offset + 5u", "f32(logical_global_id.z)") << "\n"
                              << "  }\n";
    return Status::OK();
  }
};

void CheckLogicalDispatch(WebGpuExecutionProvider& ep, const std::array<uint32_t, 3>& logical,
                          uint32_t dispatch_limit, bool expect_logical_oob_writes = false) {
  SCOPED_TRACE(::testing::PrintToString(logical));
  auto physical = logical;
  ASSERT_STATUS_OK(webgpu::detail::NormalizeDispatchGroupSize(
      physical[0], physical[1], physical[2], dispatch_limit));
  const uint32_t logical_count = logical[0] * logical[1] * logical[2];
  const uint32_t physical_count = physical[0] * physical[1] * physical[2];
  ASSERT_GE(physical_count, logical_count);
  if (expect_logical_oob_writes) {
    ASSERT_GT(physical_count, logical_count);
  }
  const uint32_t allowed_dispatch_z = expect_logical_oob_writes ? physical_count : logical[2];
  constexpr auto workgroup_size = LogicalDispatchProbeProgram::kWorkgroupSize;
  constexpr uint32_t values_per_workgroup = LogicalDispatchProbeProgram::kValuesPerWorkgroup;
  const size_t output_size = static_cast<size_t>(logical_count) * values_per_workgroup;
  // Even without the guard, every physical workgroup has a valid output slot.
  std::vector<float> output_data(static_cast<size_t>(physical_count) * values_per_workgroup, kOutputPaddingCanary);
  auto output_buffer = CreateStorageBuffer(ep, output_data);
  const OrtMemoryInfo memory_info(WEBGPU_BUFFER, OrtDeviceAllocator, webgpu::WebGpuDevice(0), OrtMemTypeDefault);
  Tensor output(DataTypeImpl::GetType<float>(), {static_cast<int64_t>(output_size)}, output_buffer.Get(), memory_info);
  LogicalDispatchProbeProgram program;
  program.AddOutput({&output, ProgramTensorMetadataDependency::TypeAndRank})
      .AddUniformVariables({{logical[0]}, {logical[1]}, {allowed_dispatch_z}})
      .SetWorkgroupSize(workgroup_size[0], workgroup_size[1], workgroup_size[2])
      .SetDispatchGroupSize(physical[0], physical[1], physical[2]);
  ASSERT_NO_FATAL_FAILURE(RunAndReadProgram(ep, program, output_buffer.Get(), output_data));

  size_t offset = 0;
  for (uint32_t z = 0; z < logical[2]; ++z) {
    for (uint32_t y = 0; y < logical[1]; ++y) {
      for (uint32_t x = 0; x < logical[0]; ++x) {
        const std::array<uint32_t, 3> coordinates{x, y, z};
        for (size_t axis = 0; axis < coordinates.size(); ++axis) {
          ASSERT_EQ(output_data[offset + axis], static_cast<float>(coordinates[axis]));
          ASSERT_EQ(output_data[offset + 3 + axis],
                    static_cast<float>(coordinates[axis] * workgroup_size[axis] + workgroup_size[axis] - 1));
        }
        offset += values_per_workgroup;
      }
    }
  }
  if (expect_logical_oob_writes) {
    EXPECT_TRUE(std::any_of(output_data.begin() + output_size, output_data.end(),
                            [](float value) { return value != kOutputPaddingCanary; }))
        << "The canary must detect writes by excess workgroups.";
  } else {
    EXPECT_TRUE(std::all_of(output_data.begin() + output_size, output_data.end(),
                            [](float value) { return value == kOutputPaddingCanary; }))
        << "Normalization-added workgroups modified output padding.";
  }
}

TEST_F(WebGpuDispatchExecutionTest, LogicalCoordinatesAndPadding) {
  struct Case {
    std::array<uint32_t, 3> logical;
    uint32_t limit;
  };
  const Case cases[] = {
      {{1, 1, 1}, 5},
      {{3, 2, 2}, 5},
      {{7, 1, 1}, 5},
      {{1, 7, 1}, 5},
      {{1, 1, 7}, 5},
      {{7, 3, 2}, 5},
      {{1, 1, 65535}, 65535},
      {{1, 1, 65536}, 65535},
      {{1, 1, 70000}, 65535},
  };
  for (const auto& test_case : cases) {
    ASSERT_NO_FATAL_FAILURE(CheckLogicalDispatch(Ep(), test_case.logical, test_case.limit));
  }
}

TEST_F(WebGpuDispatchExecutionTest, CanaryDetectsExcessWorkgroups) {
  // Trigger logical OOB writes into physically valid padding to verify canary detection.
  ASSERT_NO_FATAL_FAILURE(CheckLogicalDispatch(Ep(), {1, 1, 7}, 5, true));
}

class InvalidSwizzleMatMulProgram final : public Program<InvalidSwizzleMatMulProgram> {
 public:
  InvalidSwizzleMatMulProgram(bool transpose_a, uint32_t workgroup_x, uint32_t workgroup_y,
                              uint32_t tile_inner, InlinedVector<int64_t> elements_per_thread,
                              bool swizzle_a = true)
      : Program{"InvalidSwizzleMatMul"},
        transpose_a_(transpose_a),
        workgroup_x_(workgroup_x),
        workgroup_y_(workgroup_y),
        tile_inner_(tile_inner),
        elements_per_thread_(std::move(elements_per_thread)),
        swizzle_a_(swizzle_a) {}

  Status GenerateShaderCode(ShaderHelper& shader) const override {
    shader.AddInput("a", ShaderUsage::UseUniform | ShaderUsage::UseIndicesTypeAlias |
                             ShaderUsage::UseValueTypeAlias | ShaderUsage::UseElementTypeAlias);
    shader.AddInput("b", ShaderUsage::UseUniform | ShaderUsage::UseIndicesTypeAlias |
                             ShaderUsage::UseValueTypeAlias);
    shader.AddOutput("output", ShaderUsage::UseUniform | ShaderUsage::UseIndicesTypeAlias |
                                   ShaderUsage::UseValueTypeAlias | ShaderUsage::UseElementTypeAlias);
    return MakeMatMulPackedVec4Source(
        shader, elements_per_thread_, workgroup_x_, workgroup_y_, "f32", nullptr,
        transpose_a_, false, 1.0f, true, 4, tile_inner_, false, 0, true, {}, 0, swizzle_a_);
  }

  WEBGPU_PROGRAM_DEFINE_UNIFORM_VARIABLES(
      {"dim_a_outer", ProgramUniformVariableDataType::Uint32},
      {"dim_b_outer", ProgramUniformVariableDataType::Uint32},
      {"dim_inner", ProgramUniformVariableDataType::Uint32},
      {"logical_dispatch_x", ProgramUniformVariableDataType::Uint32},
      {"logical_dispatch_y", ProgramUniformVariableDataType::Uint32},
      {"logical_dispatch_z", ProgramUniformVariableDataType::Uint32},
      {"splits_per_batch", ProgramUniformVariableDataType::Uint32});

 private:
  bool transpose_a_;
  uint32_t workgroup_x_;
  uint32_t workgroup_y_;
  uint32_t tile_inner_;
  InlinedVector<int64_t> elements_per_thread_;
  bool swizzle_a_;
};

TEST_F(WebGpuDispatchExecutionTest, MatMulPackedRejectsInvalidSwizzleConfigurations) {
  constexpr uint32_t M = 4;
  constexpr uint32_t N = 64;
  constexpr uint32_t K = 64;
  std::vector<float> a_data(M * K, 0.0f);
  std::vector<float> b_data(K * N, 0.0f);
  std::vector<float> output_data(M * N, 0.0f);
  auto a_buffer = CreateStorageBuffer(Ep(), a_data);
  auto b_buffer = CreateStorageBuffer(Ep(), b_data);
  auto output_buffer = CreateStorageBuffer(Ep(), output_data);
  const OrtMemoryInfo memory_info(WEBGPU_BUFFER, OrtDeviceAllocator, webgpu::WebGpuDevice(0), OrtMemTypeDefault);
  Tensor a(DataTypeImpl::GetType<float>(), TensorShape{M, K}, a_buffer.Get(), memory_info);
  Tensor b(DataTypeImpl::GetType<float>(), TensorShape{K, N}, b_buffer.Get(), memory_info);
  Tensor output(DataTypeImpl::GetType<float>(), TensorShape{M, N}, output_buffer.Get(), memory_info);
  const TensorShape outer_dims{};
  const TensorShape a_program_shape = CreateMatMulIntermediateShape(outer_dims, M, K, 4);
  const TensorShape b_program_shape = CreateMatMulIntermediateShape(outer_dims, K, N, 4);
  const TensorShape output_program_shape{1, M, N / 4};

  struct Case {
    bool transpose_a;
    uint32_t workgroup_x;
    uint32_t workgroup_y;
    uint32_t tile_inner;
    InlinedVector<int64_t> elements_per_thread;
  };
  const std::vector<Case> cases = {
      {true, 8, 8, 64, {4, 4, 1}},
      {false, 4, 4, 16, {4, 2, 1}},
  };
  for (const auto& c : cases) {
    SCOPED_TRACE(::testing::Message() << "transpose_a=" << c.transpose_a << " workgroup_x=" << c.workgroup_x);
    InvalidSwizzleMatMulProgram program{c.transpose_a, c.workgroup_x, c.workgroup_y,
                                        c.tile_inner, c.elements_per_thread};
    program.AddInputs({{&a, ProgramTensorMetadataDependency::TypeAndRank, a_program_shape, 4},
                       {&b, ProgramTensorMetadataDependency::TypeAndRank, b_program_shape, 4}})
        .AddOutput({&output, ProgramTensorMetadataDependency::TypeAndRank, output_program_shape, 4})
        .AddUniformVariables({{M}, {N}, {K}, {uint32_t{1}}, {uint32_t{1}}, {uint32_t{1}}, {uint32_t{1}}})
        .SetWorkgroupSize(c.workgroup_x, c.workgroup_y, 1)
        .SetDispatchGroupSize(1, 1, 1);
    const auto status = RunProgramForStatus(Ep(), program);
    EXPECT_FALSE(status.IsOK());
    EXPECT_NE(status.ErrorMessage().find("swizzle_a requires"), std::string::npos) << status.ErrorMessage();
  }
}

TEST_F(WebGpuDispatchExecutionTest, MatMulPackedRejectsInvalidConfigurations) {
  constexpr uint32_t M = 4;
  constexpr uint32_t N = 64;
  constexpr uint32_t K = 64;
  std::vector<float> a_data(M * K, 0.0f);
  std::vector<float> b_data(K * N, 0.0f);
  std::vector<float> output_data(M * N, 0.0f);
  auto a_buffer = CreateStorageBuffer(Ep(), a_data);
  auto b_buffer = CreateStorageBuffer(Ep(), b_data);
  auto output_buffer = CreateStorageBuffer(Ep(), output_data);
  const OrtMemoryInfo memory_info(WEBGPU_BUFFER, OrtDeviceAllocator, webgpu::WebGpuDevice(0), OrtMemTypeDefault);
  Tensor a(DataTypeImpl::GetType<float>(), TensorShape{M, K}, a_buffer.Get(), memory_info);
  Tensor b(DataTypeImpl::GetType<float>(), TensorShape{K, N}, b_buffer.Get(), memory_info);
  Tensor output(DataTypeImpl::GetType<float>(), TensorShape{M, N}, output_buffer.Get(), memory_info);
  const TensorShape outer_dims{};
  const TensorShape a_program_shape = CreateMatMulIntermediateShape(outer_dims, M, K, 4);
  const TensorShape b_program_shape = CreateMatMulIntermediateShape(outer_dims, K, N, 4);
  const TensorShape output_program_shape{1, M, N / 4};

  // With swizzle_a=false these configurations fail the base packed-config validation
  // (tile_inner divisibility / elements_per_thread_x), independent of the swizzle guard.
  struct Case {
    uint32_t workgroup_x;
    uint32_t workgroup_y;
    uint32_t tile_inner;
    InlinedVector<int64_t> elements_per_thread;
  };
  const std::vector<Case> cases = {
      {8, 8, 33, {4, 2, 1}},
      {8, 8, 32, {8, 2, 1}},
  };
  for (const auto& c : cases) {
    SCOPED_TRACE(::testing::Message() << "workgroup=" << c.workgroup_x << "x" << c.workgroup_y
                                      << " tile_inner=" << c.tile_inner);
    InvalidSwizzleMatMulProgram program{false, c.workgroup_x, c.workgroup_y,
                                        c.tile_inner, c.elements_per_thread, /*swizzle_a=*/false};
    program.AddInputs({{&a, ProgramTensorMetadataDependency::TypeAndRank, a_program_shape, 4},
                       {&b, ProgramTensorMetadataDependency::TypeAndRank, b_program_shape, 4}})
        .AddOutput({&output, ProgramTensorMetadataDependency::TypeAndRank, output_program_shape, 4})
        .AddUniformVariables({{M}, {N}, {K}, {uint32_t{1}}, {uint32_t{1}}, {uint32_t{1}}, {uint32_t{1}}})
        .SetWorkgroupSize(c.workgroup_x, c.workgroup_y, 1)
        .SetDispatchGroupSize(1, 1, 1);
    const auto status = RunProgramForStatus(Ep(), program);
    ASSERT_FALSE(status.IsOK());
    EXPECT_EQ(status.Code(), common::INVALID_ARGUMENT) << status.ErrorMessage();
    EXPECT_NE(status.ErrorMessage().find("Invalid matrix multiplication configuration"), std::string::npos)
        << status.ErrorMessage();
    EXPECT_EQ(status.ErrorMessage().find("swizzle_a requires"), std::string::npos) << status.ErrorMessage();
  }
}

TEST_F(WebGpuDispatchExecutionTest, Conv2dMMWideTileSwizzleMatchesReference) {
  const auto& context = WebGpuContextFactory::GetContext(Ep().GetDeviceId());
  const auto& limits = context.DeviceLimits();
  if (limits.maxComputeWorkgroupStorageSize < 32768 || limits.maxComputeWorkgroupSizeX < 16 ||
      limits.maxComputeWorkgroupSizeY < 16 || limits.maxComputeInvocationsPerWorkgroup < 256) {
    GTEST_SKIP() << "Adapter does not expose the wide-tile Conv2dMM limits.";
  }
  constexpr uint32_t N = 1, H = 7, W = 9, Cin = 4, Cout = 64;
  std::vector<float> x_data(static_cast<size_t>(N * H * W * Cin));
  std::vector<float> w_data(static_cast<size_t>(3 * 3 * Cin * Cout));
  std::vector<float> output_data(static_cast<size_t>(N * H * W * Cout), 0.0f);
  for (size_t i = 0; i < x_data.size(); ++i) {
    x_data[i] = static_cast<float>(static_cast<int>(i % 17) - 8) / 8.0f;
  }
  for (size_t i = 0; i < w_data.size(); ++i) {
    w_data[i] = static_cast<float>(static_cast<int>(i % 13) - 6) / 16.0f;
  }
  auto x_buffer = CreateStorageBuffer(Ep(), x_data);
  auto w_buffer = CreateStorageBuffer(Ep(), w_data);
  auto output_buffer = CreateStorageBuffer(Ep(), output_data);
  const OrtMemoryInfo memory_info(WEBGPU_BUFFER, OrtDeviceAllocator, webgpu::WebGpuDevice(0), OrtMemTypeDefault);
  Tensor x(DataTypeImpl::GetType<float>(), TensorShape{N, H, W, Cin}, x_buffer.Get(), memory_info);
  Tensor w(DataTypeImpl::GetType<float>(), TensorShape{3, 3, Cin, Cout}, w_buffer.Get(), memory_info);
  Tensor output(DataTypeImpl::GetType<float>(), TensorShape{N, H, W, Cout}, output_buffer.Get(), memory_info);
  const Activation activation;
  auto program = CreateConv2dMMProgram(
      activation, {&x, &w}, {1, 1, 1, 1}, {1, 1}, {1, 1}, &output,
      H * W, Cout, 3 * 3 * Cin, true, {x.Shape(), w.Shape(), output.Shape()},
      /*allow_wide_tile=*/true, /*allow_wide_workgroup_y=*/true, /*specialize=*/false);
  ASSERT_NO_FATAL_FAILURE(RunAndReadProgram(Ep(), program, output_buffer.Get(), output_data));

  for (uint32_t h = 0; h < H; ++h) {
    for (uint32_t width = 0; width < W; ++width) {
      for (uint32_t oc = 0; oc < Cout; ++oc) {
        double sum = 0.0;
        for (uint32_t ky = 0; ky < 3; ++ky) {
          const int64_t ih = static_cast<int64_t>(h) + ky - 1;
          if (ih < 0 || ih >= static_cast<int64_t>(H)) continue;
          for (uint32_t kx = 0; kx < 3; ++kx) {
            const int64_t iw = static_cast<int64_t>(width) + kx - 1;
            if (iw < 0 || iw >= static_cast<int64_t>(W)) continue;
            for (uint32_t ic = 0; ic < Cin; ++ic) {
              const size_t x_index = ((static_cast<size_t>(ih) * W + static_cast<size_t>(iw)) * Cin) + ic;
              const size_t w_index = ((static_cast<size_t>(ky) * 3 + kx) * Cin + ic) * Cout + oc;
              sum += static_cast<double>(x_data[x_index]) * w_data[w_index];
            }
          }
        }
        const size_t out_index = ((static_cast<size_t>(h) * W + width) * Cout) + oc;
        EXPECT_NEAR(output_data[out_index], static_cast<float>(sum), 1e-4f)
            << "at output (" << h << ", " << width << ", " << oc << ")";
      }
    }
  }
}

struct Conv2dSpatialCase {
  uint32_t batch;
  uint32_t in_h;
  uint32_t in_w;
  uint32_t cin;
  uint32_t cout;
  uint32_t stride;
  std::vector<uint32_t> pads;
  bool has_bias;
  ActivationKind activation = ActivationKind::None;
  float activation_alpha = 0.0f;
  float activation_beta = 0.0f;
  uint32_t dispatch_limit = 0;
  bool prefetch_weights = false;
  uint32_t pixel_block_width = 2;
  bool wide_tile = false;
};

template <typename T>
void RunConv2dSpatialTiledCase(WebGpuExecutionProvider& ep, const Conv2dSpatialCase& c) {
  using std::exp;
  using std::tanh;
  const auto to_float = [](T value) -> float {
    if constexpr (std::is_same_v<T, MLFloat16>) {
      return value.ToFloat();
    } else {
      return value;
    }
  };
  const auto to_type = [](float value) -> T { return T(value); };
  SCOPED_TRACE(::testing::Message() << "batch=" << c.batch << " in=" << c.in_h << "x" << c.in_w
                                    << " cin=" << c.cin << " cout=" << c.cout << " stride=" << c.stride
                                    << " bias=" << c.has_bias << " activation=" << static_cast<int>(c.activation));
  const uint32_t out_h = (c.in_h + c.pads[0] + c.pads[2] - 3) / c.stride + 1;
  const uint32_t out_w = (c.in_w + c.pads[1] + c.pads[3] - 3) / c.stride + 1;
  std::vector<T> input_data(static_cast<size_t>(c.batch) * c.in_h * c.in_w * c.cin);
  for (size_t i = 0; i < input_data.size(); ++i) {
    input_data[i] = to_type(static_cast<float>(static_cast<int>(i % 29) - 14) / 8.0f);
  }
  std::vector<T> weight_data(static_cast<size_t>(3 * 3) * c.cin * c.cout);
  for (size_t i = 0; i < weight_data.size(); ++i) {
    weight_data[i] = to_type(static_cast<float>(static_cast<int>(i % 17) - 8) / 16.0f);
  }
  std::vector<T> bias_data(c.cout);
  for (size_t i = 0; i < bias_data.size(); ++i) {
    bias_data[i] = to_type(static_cast<float>(static_cast<int>(i % 7) - 3) * 0.25f);
  }
  const T canary = to_type(-512.0f);
  constexpr size_t kCanaryTail = 64;
  const size_t output_elements = static_cast<size_t>(c.batch) * out_h * out_w * c.cout;
  std::vector<T> output_data(output_elements + kCanaryTail, canary);

  auto input_buffer = CreateStorageBuffer(ep, input_data);
  auto weight_buffer = CreateStorageBuffer(ep, weight_data);
  auto bias_buffer = CreateStorageBuffer(ep, bias_data);
  auto output_buffer = CreateStorageBuffer(ep, output_data);
  const OrtMemoryInfo memory_info(WEBGPU_BUFFER, OrtDeviceAllocator, webgpu::WebGpuDevice(0), OrtMemTypeDefault);
  const auto dtype = DataTypeImpl::GetType<T>();
  Tensor input(dtype, {c.batch, c.in_h, c.in_w, c.cin}, input_buffer.Get(), memory_info);
  Tensor weight(dtype, {3, 3, c.cin, c.cout}, weight_buffer.Get(), memory_info);
  Tensor bias(dtype, {c.cout}, bias_buffer.Get(), memory_info);
  Tensor output(dtype, {c.batch, out_h, out_w, c.cout}, output_buffer.Get(), memory_info);

  Conv2dSpatialTiledConfig config;
  ASSERT_TRUE(GetConv2dSpatialTiledConfig(c.cout, config, false, c.pixel_block_width, c.wide_tile));
  const uint32_t output_components = config.output_components;
  const uint32_t cout_vec = output_components == 4 ? c.cout / 4 : c.cout;
  const uint32_t dispatch_x = (out_w + config.tile_width - 1) / config.tile_width;
  const uint32_t dispatch_y = (out_h + config.tile_height - 1) / config.tile_height;
  const uint32_t oc_tiles = (c.cout + config.output_channels_tile - 1) / config.output_channels_tile;
  const uint32_t dispatch_z = c.batch * oc_tiles;
  const uint32_t logical_dispatch_x = dispatch_x;
  const uint32_t logical_dispatch_y = dispatch_y;
  const uint32_t logical_dispatch_z = dispatch_z;
  uint32_t physical_dispatch_x = dispatch_x;
  uint32_t physical_dispatch_y = dispatch_y;
  uint32_t physical_dispatch_z = dispatch_z;
  if (c.dispatch_limit != 0) {
    ASSERT_STATUS_OK(webgpu::detail::NormalizeDispatchGroupSize(
        physical_dispatch_x, physical_dispatch_y, physical_dispatch_z, c.dispatch_limit));
  }
  if (c.prefetch_weights) {
    ASSERT_LE(config.output_vectors_tile, 8u);
    ASSERT_TRUE(Conv2dSpatialTiledPrefersWeightPrefetch(
        static_cast<uint64_t>(dispatch_x) * dispatch_y * dispatch_z));
  }

  Activation activation;
  activation.activation_kind_ = c.activation;
  activation.activation_params_.values_[0] = c.activation_alpha;
  activation.activation_params_.values_[1] = c.activation_beta;
  Conv2dSpatialTiledProgram program(activation, c.has_bias, output_components, false, false, c.prefetch_weights,
                                    c.pixel_block_width, c.wide_tile);
  program.CacheHint(activation.CacheKey(), std::to_string(c.has_bias), std::to_string(c.prefetch_weights),
                    std::to_string(c.pixel_block_width), std::to_string(c.wide_tile))
      .AddInput({&input, ProgramTensorMetadataDependency::Type, ReduceShapeByComponents(input.Shape(), 4), 4})
      .AddInput({&weight, ProgramTensorMetadataDependency::Type,
                 ReduceShapeByComponents(weight.Shape(), output_components), static_cast<int>(output_components)});
  if (c.has_bias) {
    program.AddInput({&bias, ProgramTensorMetadataDependency::Type,
                      ReduceShapeByComponents(bias.Shape(), output_components), static_cast<int>(output_components)});
  }
  const std::vector<uint32_t> pads{c.pads[0], c.pads[1]};
  program.AddOutput({&output, ProgramTensorMetadataDependency::Type,
                     ReduceShapeByComponents(output.Shape(), output_components), static_cast<int>(output_components)})
      .AddUniformVariables({{c.in_h},
                            {c.in_w},
                            {out_h},
                            {out_w},
                            {pads},
                            {c.cin / 4},
                            {cout_vec},
                            {oc_tiles},
                            {logical_dispatch_x},
                            {logical_dispatch_y},
                            {logical_dispatch_z}})
      .SetWorkgroupSize(config.pixel_threads, config.output_vectors_tile, 1)
      .SetDispatchGroupSize(physical_dispatch_x, physical_dispatch_y, physical_dispatch_z);
  AppendActivationUniformsData(activation, program);
  ASSERT_NO_FATAL_FAILURE(RunAndReadProgram(ep, program, output_buffer.Get(), output_data));

  const float abs_err = std::is_same_v<T, MLFloat16> ? 0.05f : 1e-4f;
  const float rel_err = std::is_same_v<T, MLFloat16> ? 0.02f : 1e-4f;
  size_t output_index = 0;
  for (uint32_t n = 0; n < c.batch; ++n) {
    for (uint32_t oh = 0; oh < out_h; ++oh) {
      for (uint32_t ow = 0; ow < out_w; ++ow) {
        for (uint32_t oc = 0; oc < c.cout; ++oc) {
          double sum = c.has_bias ? to_float(bias_data[oc]) : 0.0;
          for (uint32_t ky = 0; ky < 3; ++ky) {
            const int64_t ih = static_cast<int64_t>(oh) * c.stride + ky - c.pads[0];
            if (ih < 0 || ih >= static_cast<int64_t>(c.in_h)) {
              continue;
            }
            for (uint32_t kx = 0; kx < 3; ++kx) {
              const int64_t iw = static_cast<int64_t>(ow) * c.stride + kx - c.pads[1];
              if (iw < 0 || iw >= static_cast<int64_t>(c.in_w)) {
                continue;
              }
              for (uint32_t ic = 0; ic < c.cin; ++ic) {
                const size_t x_index = ((static_cast<size_t>(n) * c.in_h + static_cast<size_t>(ih)) * c.in_w +
                                        static_cast<size_t>(iw)) *
                                           c.cin +
                                       ic;
                const size_t w_index = ((static_cast<size_t>(ky) * 3 + kx) * c.cin + ic) * c.cout + oc;
                sum += static_cast<double>(to_float(input_data[x_index])) *
                       static_cast<double>(to_float(weight_data[w_index]));
              }
            }
          }
          switch (c.activation) {
            case ActivationKind::None:
              break;
            case ActivationKind::Relu:
              sum = std::max(sum, 0.0);
              break;
            case ActivationKind::Sigmoid:
              sum = 1.0 / (1.0 + exp(-sum));
              break;
            case ActivationKind::Clip:
              sum = std::clamp(sum, static_cast<double>(c.activation_alpha),
                               static_cast<double>(c.activation_beta));
              break;
            case ActivationKind::HardSigmoid:
              sum = std::clamp(c.activation_alpha * sum + c.activation_beta, 0.0, 1.0);
              break;
            case ActivationKind::LeakyRelu:
              sum = sum >= 0.0 ? sum : static_cast<double>(c.activation_alpha) * sum;
              break;
            case ActivationKind::Tanh:
              sum = tanh(sum);
              break;
            case ActivationKind::QuickGelu:
              sum = sum / (1.0 + exp(-static_cast<double>(c.activation_alpha) * sum));
              break;
            case ActivationKind::HardSwish:
              sum = sum >= 3.0 ? sum : sum * std::clamp((sum + 3.0) / 6.0, 0.0, 1.0);
              break;
            case ActivationKind::Elu:
              sum = sum >= 0.0 ? sum : static_cast<double>(c.activation_alpha) * (exp(sum) - 1.0);
              break;
            case ActivationKind::Gelu:
              sum = 0.5 * sum * (1.0 + std::erf(sum * 0.70710678118654752));
              break;
            case ActivationKind::GeluTanh:
              sum = sum * (0.5 + 0.5 * tanh(sum * (0.035677408136300125 * sum * sum + 0.79788456080286535)));
              break;
            case ActivationKind::Softplus:
              sum = std::max(sum, 0.0) + std::log(1.0 + exp(-std::abs(sum)));
              break;
            case ActivationKind::ThresholdedRelu:
              sum = sum > static_cast<double>(c.activation_alpha) ? sum : 0.0;
              break;
            case ActivationKind::Erf:
              sum = std::erf(sum);
              break;
          }
          const float expected = static_cast<float>(sum);
          const float actual = to_float(output_data[output_index]);
          EXPECT_NEAR(actual, expected, abs_err + rel_err * std::abs(expected))
              << "at output index " << output_index;
          ++output_index;
        }
      }
    }
  }
  for (size_t i = output_elements; i < output_data.size(); ++i) {
    EXPECT_EQ(to_float(output_data[i]), to_float(canary)) << "output padding modified at " << i;
  }
}

TEST_F(WebGpuDispatchExecutionTest, Conv2dSpatialTiledMatchesReference) {
  const auto& context = WebGpuContextFactory::GetContext(Ep().GetDeviceId());
  const bool supports_f16 = context.DeviceHasFeature(wgpu::FeatureName::ShaderF16);
  RunConv2dSpatialTiledCase<float>(Ep(), {2, 7, 9, 4, 32, 1, {1, 1, 1, 1}, true, ActivationKind::Relu});
  RunConv2dSpatialTiledCase<float>(Ep(), {1, 5, 7, 12, 64, 1, {1, 0, 1, 0}, false});
  RunConv2dSpatialTiledCase<float>(Ep(), {1, 5, 7, 4, 96, 1, {1, 1, 1, 1}, true, ActivationKind::Sigmoid});
  RunConv2dSpatialTiledCase<float>(Ep(), {1, 9, 7, 8, 64, 1, {1, 1, 1, 1}, true, ActivationKind::Clip, -0.5f, 0.75f});
  RunConv2dSpatialTiledCase<float>(Ep(), {1, 7, 9, 4, 32, 1, {1, 1, 1, 1}, true, ActivationKind::Gelu});
  // Output 35x35 -> logical dispatch 5x5x1 normalized to 3x3x3 with two guarded extra workgroups.
  RunConv2dSpatialTiledCase<float>(Ep(), {1, 35, 35, 4, 32, 1, {1, 1, 1, 1}, false, ActivationKind::None, 0.0f, 0.0f, /*dispatch_limit=*/4});
  RunConv2dSpatialTiledCase<float>(Ep(), {1, 7, 9, 4, 1, 1, {1, 1, 1, 1}, true, ActivationKind::Relu});
  RunConv2dSpatialTiledCase<float>(Ep(), {1, 7, 9, 4, 2, 1, {1, 1, 1, 1}, true});
  RunConv2dSpatialTiledCase<float>(Ep(), {1, 5, 7, 8, 3, 1, {1, 1, 1, 1}, false, ActivationKind::Sigmoid});
  RunConv2dSpatialTiledCase<float>(Ep(), {1, 5, 7, 8, 16, 1, {1, 1, 1, 1}, true, ActivationKind::Gelu});
  // 32-channel tile with two weight-prefetch slots and Cin=16 (4 chunks).
  RunConv2dSpatialTiledCase<float>(Ep(), {1, 9, 7, 16, 96, 1, {1, 1, 1, 1}, true, ActivationKind::None, 0.0f, 0.0f, 0, true});
  // 4-wide pixel blocks (small-subgroup and Turing adapters), vec4 and scalar output paths.
  RunConv2dSpatialTiledCase<float>(Ep(), {1, 9, 7, 4, 32, 1, {1, 1, 1, 1}, true, ActivationKind::Relu, 0.0f, 0.0f, 0, false, 4});
  RunConv2dSpatialTiledCase<float>(Ep(), {1, 7, 9, 4, 2, 1, {1, 1, 1, 1}, true, ActivationKind::None, 0.0f, 0.0f, 0, false, 4});
  // Scalar Cout=1 is the 16-thread, 12-input-slot, 3-weight-slot extreme.
  RunConv2dSpatialTiledCase<float>(Ep(), {1, 7, 9, 4, 1, 1, {1, 1, 1, 1}, true, ActivationKind::Relu, 0.0f, 0.0f, 0, false, 4});
  // 4-wide blocks across input chunks (Cin=16) and the 8x8 tile (Cout=64); weight prefetch
  // stays 2-wide only.
  RunConv2dSpatialTiledCase<float>(Ep(), {1, 9, 7, 16, 96, 1, {1, 1, 1, 1}, true, ActivationKind::None, 0.0f, 0.0f, 0, false, 4});
  RunConv2dSpatialTiledCase<float>(Ep(), {1, 9, 7, 16, 32, 1, {1, 1, 1, 1}, true, ActivationKind::Relu, 0.0f, 0.0f, 0, false, 4});
  RunConv2dSpatialTiledCase<float>(Ep(), {1, 9, 7, 8, 64, 1, {1, 1, 1, 1}, true, ActivationKind::Relu, 0.0f, 0.0f, 0, false, 4});
  // Wide 32-wide scalar rows for 4-wide scalar blocks (Cout <= 2), including partial tiles.
  RunConv2dSpatialTiledCase<float>(Ep(), {1, 11, 13, 8, 2, 1, {1, 1, 1, 1}, true, ActivationKind::None, 0.0f, 0.0f, 0, false, 4, true});
  RunConv2dSpatialTiledCase<float>(Ep(), {1, 7, 9, 4, 1, 1, {1, 1, 1, 1}, true, ActivationKind::Relu, 0.0f, 0.0f, 0, false, 4, true});
  if (supports_f16) {
    RunConv2dSpatialTiledCase<MLFloat16>(Ep(), {1, 13, 15, 4, 32, 1, {1, 1, 1, 1}, true, ActivationKind::Relu});
    RunConv2dSpatialTiledCase<MLFloat16>(Ep(), {2, 9, 11, 12, 64, 1, {1, 1, 1, 1}, true, ActivationKind::Gelu});
    RunConv2dSpatialTiledCase<MLFloat16>(Ep(), {1, 7, 9, 8, 96, 1, {1, 0, 1, 0}, false, ActivationKind::Sigmoid});
    RunConv2dSpatialTiledCase<MLFloat16>(Ep(), {1, 7, 9, 4, 2, 1, {1, 1, 1, 1}, true, ActivationKind::Relu});
    RunConv2dSpatialTiledCase<MLFloat16>(Ep(), {1, 9, 7, 16, 96, 1, {1, 1, 1, 1}, true, ActivationKind::None, 0.0f, 0.0f, 0, true});
    RunConv2dSpatialTiledCase<MLFloat16>(Ep(), {1, 13, 15, 4, 32, 1, {1, 0, 1, 0}, true, ActivationKind::Relu, 0.0f, 0.0f, 0, false, 4});
    RunConv2dSpatialTiledCase<MLFloat16>(Ep(), {1, 7, 9, 4, 1, 1, {1, 1, 1, 1}, true, ActivationKind::Relu, 0.0f, 0.0f, 0, false, 4});
    RunConv2dSpatialTiledCase<MLFloat16>(Ep(), {1, 9, 7, 16, 96, 1, {1, 1, 1, 1}, true, ActivationKind::None, 0.0f, 0.0f, 0, false, 4});
    RunConv2dSpatialTiledCase<MLFloat16>(Ep(), {1, 9, 7, 8, 64, 1, {1, 1, 1, 1}, true, ActivationKind::Relu, 0.0f, 0.0f, 0, false, 4});
    RunConv2dSpatialTiledCase<MLFloat16>(Ep(), {1, 11, 13, 8, 2, 1, {1, 1, 1, 1}, true, ActivationKind::None, 0.0f, 0.0f, 0, false, 4, true});
    RunConv2dSpatialTiledCase<MLFloat16>(Ep(), {1, 7, 9, 4, 1, 1, {1, 1, 1, 1}, true, ActivationKind::Relu, 0.0f, 0.0f, 0, false, 4, true});
  }
}

TEST(WebGpuConv2dSpatialTiledSegmentedBufferTest, InputWeightAndOutputSegments) {
  WebGpuExecutionProviderTestOptions test_options{};
  test_options.max_storage_buffer_binding_size = 32768;
  ConfigOptions provider_options;
  auto provider = WebGpuProviderFactoryCreator::CreateForTesting(provider_options, test_options)->CreateProvider();
  ASSERT_NE(provider, nullptr);
  provider->SetLogger(&DefaultLoggingManager().DefaultLogger());
  auto& ep = static_cast<WebGpuExecutionProvider&>(*provider);
  const auto& context = WebGpuContextFactory::GetContext(ep.GetDeviceId());
  if (context.DeviceLimits().maxStorageBuffersPerShaderStage < 7) {
    GTEST_SKIP() << "Adapter has too few storage buffer bindings for the segmented spatial conv test.";
  }
  ASSERT_LE(context.DeviceLimits().maxStorageBufferBindingSize, 32768u);
  RunConv2dSpatialTiledCase<float>(ep, {1, 16, 19, 32, 32, 1, {1, 1, 1, 1}, true});
}

TEST_F(WebGpuDispatchExecutionTest, Conv2dMMPreservesPaddingInBothLayouts) {
  const OrtMemoryInfo memory_info(WEBGPU_BUFFER, OrtDeviceAllocator, webgpu::WebGpuDevice(0), OrtMemTypeDefault);
  constexpr uint32_t batches = 7;
  std::array<uint32_t, 3> physical{1, 1, batches};
  ASSERT_STATUS_OK(webgpu::detail::NormalizeDispatchGroupSize(physical[0], physical[1], physical[2], 5));
  const uint32_t padded_batches = physical[0] * physical[1] * physical[2];
  std::vector<float> x_data(padded_batches * 8 * 3 * 3, 1.0f);
  std::vector<float> w_data(8 * 8 * 2 * 2, 1.0f);
  auto x_buffer = CreateStorageBuffer(Ep(), x_data);
  auto w_buffer = CreateStorageBuffer(Ep(), w_data);
  const Activation activation;
  for (bool channels_last : {false, true}) {
    SCOPED_TRACE(channels_last);
    std::vector<float> output_data(padded_batches * 8 * 2 * 2, kOutputPaddingCanary);
    auto output_buffer = CreateStorageBuffer(Ep(), output_data);
    const TensorShape x_shape = channels_last ? TensorShape{batches, 3, 3, 8} : TensorShape{batches, 8, 3, 3};
    const TensorShape output_shape = channels_last ? TensorShape{batches, 2, 2, 8} : TensorShape{batches, 8, 2, 2};
    Tensor x(DataTypeImpl::GetType<float>(), x_shape, x_buffer.Get(), memory_info);
    Tensor w(DataTypeImpl::GetType<float>(), {2, 2, 8, 8}, w_buffer.Get(), memory_info);
    Tensor output(DataTypeImpl::GetType<float>(), output_shape, output_buffer.Get(), memory_info);
    auto program = CreateConv2dMMProgram(
        activation, {&x, &w}, {0, 0, 0, 0}, {1, 1}, {1, 1}, &output,
        channels_last ? 4 : 8, channels_last ? 8 : 4, 32, channels_last,
        {x_shape, w.Shape(), output_shape}, false);
    program.SetDispatchGroupSize(physical[0], physical[1], physical[2]);
    ASSERT_NO_FATAL_FAILURE(RunAndReadProgram(Ep(), program, output_buffer.Get(), output_data));
    CheckResultsAndPadding(output_data, batches * 8 * 2 * 2, 32.0f);
  }
}

TEST_F(WebGpuDispatchExecutionTest, MatMulGemvPreservesPaddingAfterNormalization) {
  constexpr uint32_t N = 28;
  constexpr uint32_t K = 2048;
  const MLFloat16 canary{-42.0f};
  const OrtMemoryInfo memory_info(WEBGPU_BUFFER, OrtDeviceAllocator, webgpu::WebGpuDevice(0), OrtMemTypeDefault);
  for (const uint32_t M : {1u, 2u}) {
    SCOPED_TRACE(M);
    std::array<uint32_t, 3> physical{M * (N / 4), 1, 1};
    ASSERT_STATUS_OK(webgpu::detail::NormalizeDispatchGroupSize(physical[0], physical[1], physical[2], 5));
    const uint32_t padded_rows = CeilDiv(physical[0] * physical[1] * physical[2], N / 4);
    ASSERT_GT(padded_rows, M);

    // Bind padded buffers so a missing row guard visibly overwrites the canary.
    std::vector<MLFloat16> a_data(padded_rows * K, MLFloat16{0.5f});
    for (uint32_t m = 0; m < M; ++m) {
      std::fill_n(a_data.begin() + m * K, K, MLFloat16{0.125f * static_cast<float>(m + 1)});
    }
    std::vector<MLFloat16> b_data(K * N, MLFloat16{0.125f});
    std::vector<MLFloat16> output_data(padded_rows * N, canary);
    auto a_buffer = CreateStorageBuffer(Ep(), a_data);
    auto b_buffer = CreateStorageBuffer(Ep(), b_data);
    auto output_buffer = CreateStorageBuffer(Ep(), output_data);
    Tensor a(DataTypeImpl::GetType<MLFloat16>(), {M, K}, a_buffer.Get(), memory_info);
    Tensor b(DataTypeImpl::GetType<MLFloat16>(), {K, N}, b_buffer.Get(), memory_info);
    Tensor output(DataTypeImpl::GetType<MLFloat16>(), {M, N}, output_buffer.Get(), memory_info);
    const Activation activation;
    MatMulGemvProgram program{activation, /*has_bias=*/false};
    program.AddInputs({{&a, ProgramTensorMetadataDependency::Type, ProgramInput::Flatten},
                       {&b, ProgramTensorMetadataDependency::Type, ProgramInput::Flatten, 4}})
        .AddOutput({&output, ProgramTensorMetadataDependency::Type, ProgramOutput::Flatten, 4})
        .AddUniformVariables({{K}, {N}, {M}})
        .SetWorkgroupSize(MatMulGemvProgram::kWorkgroupSizeX, MatMulGemvProgram::kWorkgroupSizeY)
        .SetDispatchGroupSize(physical[0], physical[1], physical[2]);
    AppendActivationUniformsData(activation, program);
    ASSERT_NO_FATAL_FAILURE(RunAndReadProgram(Ep(), program, output_buffer.Get(), output_data));
    if (testing::Test::IsSkipped()) {
      return;
    }
    for (uint32_t m = 0; m < M; ++m) {
      for (uint32_t n = 0; n < N; ++n) {
        EXPECT_EQ(output_data[m * N + n].ToFloat(), 32.0f * static_cast<float>(m + 1));
      }
    }
    for (size_t i = M * N; i < output_data.size(); ++i) {
      EXPECT_EQ(output_data[i].ToFloat(), canary.ToFloat()) << "at padding index " << i;
    }
  }
}

TEST_F(WebGpuDispatchExecutionTest, LayerNormPreservesPaddingAfterNormalization) {
  constexpr uint32_t norm_size = 128;
  constexpr uint32_t components = 4;
  constexpr float epsilon = 1e-5f;
  const OrtMemoryInfo memory_info(WEBGPU_BUFFER, OrtDeviceAllocator, webgpu::WebGpuDevice(0), OrtMemTypeDefault);
  for (bool simplified : {false, true}) {
    SCOPED_TRACE(simplified);
    // Simplified rows of 32 vectors get 8 threads, so 69 rows leave the third workgroup partly empty.
    const uint32_t workgroup_size = simplified ? LayerNormProgram::kMultiRowWorkgroupSize : uint32_t{WORKGROUP_SIZE};
    const uint32_t threads_per_row = simplified ? 8 : uint32_t{WORKGROUP_SIZE};
    const uint32_t rows_per_workgroup = workgroup_size / threads_per_row;
    const uint32_t norm_count = simplified ? 69 : 5;
    const uint32_t logical_groups = CeilDiv(norm_count, rows_per_workgroup);
    std::array<uint32_t, 3> physical{logical_groups, 1, 1};
    ASSERT_STATUS_OK(webgpu::detail::NormalizeDispatchGroupSize(physical[0], physical[1], physical[2], 2));
    const uint32_t physical_groups = physical[0] * physical[1] * physical[2];
    ASSERT_GT(physical_groups, logical_groups);
    const uint32_t padded_rows = physical_groups * rows_per_workgroup;

    // Bind padded buffers so a missing row guard visibly overwrites the canary.
    std::vector<float> x_data(padded_rows * norm_size);
    for (uint32_t r = 0; r < padded_rows; ++r) {
      for (uint32_t j = 0; j < norm_size; ++j) {
        x_data[r * norm_size + j] = 0.25f * static_cast<float>(static_cast<int>(j % 17) - 8) + 0.5f * static_cast<float>(r);
      }
    }
    std::vector<float> scale_data(norm_size, 1.0f);
    std::vector<float> y_data(padded_rows * norm_size, kOutputPaddingCanary);
    std::vector<float> mean_data(padded_rows, kOutputPaddingCanary);
    std::vector<float> inv_std_dev_data(padded_rows, kOutputPaddingCanary);
    auto x_buffer = CreateStorageBuffer(Ep(), x_data);
    auto scale_buffer = CreateStorageBuffer(Ep(), scale_data);
    auto y_buffer = CreateStorageBuffer(Ep(), y_data);
    auto mean_buffer = CreateStorageBuffer(Ep(), mean_data);
    auto inv_std_dev_buffer = CreateStorageBuffer(Ep(), inv_std_dev_data);
    Tensor x(DataTypeImpl::GetType<float>(), {norm_count, norm_size}, x_buffer.Get(), memory_info);
    Tensor scale(DataTypeImpl::GetType<float>(), {norm_size}, scale_buffer.Get(), memory_info);
    Tensor y(DataTypeImpl::GetType<float>(), {norm_count, norm_size}, y_buffer.Get(), memory_info);
    Tensor mean(DataTypeImpl::GetType<float>(), {norm_count, 1}, mean_buffer.Get(), memory_info);
    Tensor inv_std_dev(DataTypeImpl::GetType<float>(), {norm_count, 1}, inv_std_dev_buffer.Get(), memory_info);

    LayerNormProgram program{/*has_bias=*/false, simplified, /*has_mean_output=*/!simplified,
                             /*has_inv_std_dev_output=*/true, /*split_norm_dim=*/false,
                             /*fp32_normalization=*/false, threads_per_row};
    const TensorShape x_shape{norm_count * norm_size / components};
    program.CacheHint(components, simplified, threads_per_row)
        .AddInputs({{&x, ProgramTensorMetadataDependency::Type, x_shape, components},
                    {&scale, ProgramTensorMetadataDependency::Type, TensorShape{norm_size / components}, components}})
        .AddOutput({&y, ProgramTensorMetadataDependency::Type, x_shape, components})
        .AddUniformVariables({{components}, {norm_count}, {norm_size}, {norm_size / components}, {epsilon}})
        .SetWorkgroupSize(workgroup_size)
        .SetDispatchGroupSize(physical[0], physical[1], physical[2]);
    if (!simplified) {
      program.AddOutput({&mean, ProgramTensorMetadataDependency::None});
    }
    program.AddOutput({&inv_std_dev, ProgramTensorMetadataDependency::None});
    ASSERT_NO_FATAL_FAILURE(RunAndReadProgram(Ep(), program, y_buffer.Get(), y_data));
    ASSERT_STATUS_OK(Ep().BufferManager().Download(Ep().Recording(), mean_buffer.Get(), mean_data.data(),
                                                   mean_data.size() * sizeof(float)));
    ASSERT_STATUS_OK(Ep().BufferManager().Download(Ep().Recording(), inv_std_dev_buffer.Get(),
                                                   inv_std_dev_data.data(), inv_std_dev_data.size() * sizeof(float)));

    for (uint32_t r = 0; r < norm_count; ++r) {
      double sum = 0.0;
      for (uint32_t j = 0; j < norm_size; ++j) {
        sum += x_data[r * norm_size + j];
      }
      const double row_mean = simplified ? 0.0 : sum / norm_size;
      double squares = 0.0;
      for (uint32_t j = 0; j < norm_size; ++j) {
        squares += (x_data[r * norm_size + j] - row_mean) * (x_data[r * norm_size + j] - row_mean);
      }
      const double row_inv_std_dev = 1.0 / std::sqrt(squares / norm_size + epsilon);
      if (!simplified) {
        EXPECT_NEAR(mean_data[r], row_mean, 1e-5) << "at row " << r;
      }
      EXPECT_NEAR(inv_std_dev_data[r], row_inv_std_dev, 1e-5) << "at row " << r;
      for (uint32_t j = 0; j < norm_size; ++j) {
        EXPECT_NEAR(y_data[r * norm_size + j], (x_data[r * norm_size + j] - row_mean) * row_inv_std_dev, 1e-4)
            << "at row " << r << ", column " << j;
      }
    }
    EXPECT_TRUE(std::all_of(y_data.begin() + norm_count * norm_size, y_data.end(),
                            [](float value) { return value == kOutputPaddingCanary; }))
        << "Rows past norm_count modified the output padding.";
    EXPECT_TRUE(std::all_of(inv_std_dev_data.begin() + norm_count, inv_std_dev_data.end(),
                            [](float value) { return value == kOutputPaddingCanary; }));
    if (!simplified) {
      EXPECT_TRUE(std::all_of(mean_data.begin() + norm_count, mean_data.end(),
                              [](float value) { return value == kOutputPaddingCanary; }));
    }
  }
}

}  // namespace
}  // namespace test
}  // namespace onnxruntime
