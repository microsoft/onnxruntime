// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "gtest/gtest.h"

#include <algorithm>
#include <cstddef>
#include <limits>
#include <tuple>

#include "contrib_ops/cuda/bert/group_query_attention_workspace.h"
#include "contrib_ops/cuda/bert/group_query_attention_workspace_bounds.h"
#include "contrib_ops/cuda/bert/xqa/xqa_loader.h"

#if defined(USE_FLASH_ATTENTION)
namespace onnxruntime {
namespace flash {
std::tuple<size_t, size_t, size_t> get_num_splits_and_buffer_sizes(
    size_t batch_size, size_t seqlen_q, size_t seqlen_k, size_t num_heads,
    size_t head_size, size_t num_SMs);
size_t get_softmax_lse_accum_size(
    size_t num_splits, size_t batch_size, size_t num_heads, size_t seqlen_q);
size_t get_out_accum_size(
    size_t num_splits, size_t batch_size, size_t num_heads,
    size_t seqlen_q, size_t head_size_rounded);
}  // namespace flash
}  // namespace onnxruntime
#endif

namespace onnxruntime {
namespace test {

using contrib::cuda::GetGQAFlashWorkspaceRecipe;
using contrib::cuda::GetGQAXqaWorkspaceRecipe;
using contrib::cuda::GQAFlashConfig;
using contrib::cuda::GQAKvQuantizationType;
using contrib::cuda::GQAWorkspaceError;
using contrib::cuda::GQAWorkspaceProblem;
using contrib::cuda::GQAXqaConfig;
using contrib::cuda::GQAXqaHeadSinkStorage;
using contrib::cuda::GQAXqaKvType;
using contrib::cuda::ValidateGQAFlashWorkspaceRecipe;
using contrib::cuda::ValidateGQAXqaWorkspaceRecipe;
using contrib::cuda::XqaQuantType;

namespace {

GQAWorkspaceProblem XqaProblem() {
  GQAWorkspaceProblem problem;
  problem.qkv_element_size = 2;
  problem.cache_element_size = 2;
  problem.batch_size = 1;
  problem.sequence_length = 1;
  problem.num_heads = 8;
  problem.kv_num_heads = 2;
  problem.head_size = 64;
  problem.present_kv_cache_capacity = 512;
  return problem;
}

GQAXqaConfig XqaConfig() {
  GQAXqaConfig config;
  config.device_major = 8;
  config.device_minor = 0;
  config.multi_processor_count = 80;
  return config;
}

GQAWorkspaceProblem FlashProblem() {
  auto problem = XqaProblem();
  problem.batch_size = 1;
  problem.sequence_length = 1;
  problem.num_heads = 2;
  problem.kv_num_heads = 2;
  return problem;
}

}  // namespace

TEST(GroupQueryAttentionXqaWorkspaceTest, HandCalculatedMultiBlockLayoutAndExtras) {
  auto problem = XqaProblem();
  problem.do_rotary = true;
  auto config = XqaConfig();
  config.head_sink_storage = GQAXqaHeadSinkStorage::DynamicConversion;

  const auto result = GetGQAXqaWorkspaceRecipe(problem, config);
  ASSERT_TRUE(result.status.IsOK()) << result.status.message;
  const auto& recipe = result.recipe;

  // nbSeq=1*2=2, min(max(1,80/2),ceil(512/256))=2, nbSubSeq=4.
  EXPECT_EQ(recipe.sequence_count, 2U);
  EXPECT_EQ(recipe.subsequences_per_sequence, 2U);
  EXPECT_EQ(recipe.subsequence_count, 4U);
  EXPECT_EQ(recipe.m_tile_size, 8U);
  EXPECT_EQ(recipe.semaphore_bytes, 8U);
  EXPECT_EQ(recipe.semaphore_aligned_bytes, 128U);
  EXPECT_EQ(recipe.row_max_offset_bytes, 128U);
  EXPECT_EQ(recipe.row_max_bytes, 512U);
  EXPECT_EQ(recipe.row_sum_offset_bytes, 640U);
  EXPECT_EQ(recipe.row_sum_bytes, 512U);
  EXPECT_EQ(recipe.output_accumulator_offset_bytes, 1152U);
  EXPECT_EQ(recipe.output_accumulator_bytes, 4096U);
  EXPECT_EQ(recipe.internal_scratch_bytes, 5248U);

  // Runtime retains these in the XQA allocation even though the separate
  // QKV preparation Q allocation is also requested for RoPE.
  EXPECT_EQ(recipe.rotary_q_offset_bytes, 5248U);
  EXPECT_EQ(recipe.rotary_q_bytes, 1024U);
  EXPECT_EQ(recipe.rotary_k_offset_bytes, 6272U);
  EXPECT_EQ(recipe.rotary_k_bytes, 256U);
  EXPECT_EQ(recipe.dynamic_head_sink_offset_bytes, 6528U);
  EXPECT_EQ(recipe.dynamic_head_sink_bytes, 256U);
  EXPECT_EQ(recipe.total_backend_bytes, 6784U);
  EXPECT_TRUE(ValidateGQAXqaWorkspaceRecipe(recipe).IsOK());
}

TEST(GroupQueryAttentionXqaWorkspaceTest, SingleBlockAndPersistentHeadSinkHaveNoExtraSinkScratch) {
  auto problem = XqaProblem();
  problem.present_kv_cache_capacity = 128;
  auto config = XqaConfig();
  config.multi_processor_count = 2;
  config.head_sink_storage = GQAXqaHeadSinkStorage::PrepackedFp32;

  const auto result = GetGQAXqaWorkspaceRecipe(problem, config);
  ASSERT_TRUE(result.status.IsOK()) << result.status.message;
  EXPECT_EQ(result.recipe.subsequences_per_sequence, 1U);
  EXPECT_EQ(result.recipe.subsequence_count, 2U);
  EXPECT_EQ(result.recipe.dynamic_head_sink_bytes, 0U);
  EXPECT_EQ(result.recipe.rotary_q_bytes, 0U);
  EXPECT_EQ(result.recipe.rotary_k_bytes, 0U);
  // Persistent xqa_head_sink_ is intentionally outside the transient recipe.
  EXPECT_EQ(result.recipe.total_backend_bytes, result.recipe.internal_scratch_bytes);
}

// Verify split-KV scratch offsets, rotary/sink extras, and workspace bounds against runtime sizing.
TEST(GroupQueryAttentionXqaWorkspaceTest, H512LayoutAndExtrasMatchRuntime) {
  for (int group : {1, 3, 8, 33}) {
    auto problem = XqaProblem();
    problem.batch_size = 2;
    problem.num_heads = 2 * group;
    problem.head_size = 512;
    problem.do_rotary = true;
    auto config = XqaConfig();
    config.head_sink_storage = GQAXqaHeadSinkStorage::DynamicConversion;
    const auto result = GetGQAXqaWorkspaceRecipe(problem, config);
    ASSERT_TRUE(result.status.IsOK()) << result.status.message;
    const auto& recipe = result.recipe;
    const size_t row_bytes = 2 * problem.num_heads * 32 * sizeof(float);
    EXPECT_TRUE(recipe.is_h512);
    EXPECT_EQ(recipe.semaphore_bytes, 0U);
    EXPECT_EQ(recipe.row_max_offset_bytes, 0U);
    EXPECT_EQ(recipe.row_max_bytes, row_bytes);
    EXPECT_EQ(recipe.row_sum_offset_bytes, row_bytes);
    EXPECT_EQ(recipe.output_accumulator_offset_bytes, 2 * row_bytes);
    EXPECT_EQ(recipe.internal_scratch_bytes, row_bytes * 514);
    cudaDeviceProp device{};
    device.major = 8;
    device.multiProcessorCount = 80;
    EXPECT_EQ(recipe.internal_scratch_bytes, contrib::cuda::GetXQAScratchSize(
                                                 device, 2, static_cast<int>(problem.num_heads), 2, 512, 512,
                                                 XqaQuantType::kNone));
    EXPECT_EQ(recipe.total_backend_bytes, recipe.internal_scratch_bytes + recipe.rotary_q_bytes +
                                              recipe.rotary_k_bytes + recipe.dynamic_head_sink_bytes);
    contrib::cuda::GQAWorkspaceBounds bounds;
    bounds.qkv_element_size = problem.qkv_element_size;
    bounds.cache_element_size = problem.cache_element_size;
    bounds.batch_size_bound = problem.batch_size;
    bounds.sequence_length_bound = problem.sequence_length;
    bounds.num_heads = problem.num_heads;
    bounds.kv_num_heads = problem.kv_num_heads;
    bounds.head_size_bound = problem.head_size;
    bounds.present_kv_cache_capacity_bound = problem.present_kv_cache_capacity;
    bounds.do_rotary = true;
    bounds.decode_reachable = true;
    bounds.device_major = config.device_major;
    bounds.multi_processor_count = config.multi_processor_count;
    bounds.xqa_head_sink_storage = config.head_sink_storage;
    bounds.reachable_backends = contrib::cuda::GQAReachableBackend::Xqa;
    const auto aggregate = contrib::cuda::GetGQAWorkspaceAggregateForBounds(bounds);
    ASSERT_TRUE(aggregate.status.IsOK()) << aggregate.status.message;
    EXPECT_GE(aggregate.total_workspace_bytes, recipe.total_backend_bytes);
    auto invalid = recipe;
    ++invalid.row_sum_offset_bytes;
    EXPECT_FALSE(ValidateGQAXqaWorkspaceRecipe(invalid).IsOK());
    problem.cache_element_size = 1;
    problem.kv_cache_bit_width = 8;
    problem.k_quantization = problem.v_quantization = GQAKvQuantizationType::PerTensor;
    config.kv_type = GQAXqaKvType::Int8;
    EXPECT_FALSE(GetGQAXqaWorkspaceRecipe(problem, config).status.IsOK());
  }
}

TEST(GroupQueryAttentionXqaWorkspaceTest, MatchesLegacyHelperAcrossSupportedFiniteDomain) {
  const int head_sizes[] = {64, 128, 256};
  const int groups[] = {1, 2, 4, 5, 8, 16, 32};
  const int capacities[] = {1, 255, 256, 257, 4096};
  const int sm_counts[] = {1, 16, 80, 132};
  const GQAXqaKvType kv_types[] = {
      GQAXqaKvType::None,
      GQAXqaKvType::Int8,
#if defined(USE_FP8_KV_CACHE)
      GQAXqaKvType::Fp8,
#endif
  };

  for (int head_size : head_sizes) {
    for (int group : groups) {
      for (int capacity : capacities) {
        for (int sm_count : sm_counts) {
          for (GQAXqaKvType kv_type : kv_types) {
            if (kv_type != GQAXqaKvType::None && (group == 1 || group == 2 || group == 5)) {
              continue;
            }
            auto problem = XqaProblem();
            problem.num_heads = 2 * group;
            problem.head_size = head_size;
            problem.present_kv_cache_capacity = capacity;
            auto config = XqaConfig();
            config.device_major = kv_type == GQAXqaKvType::Fp8 ? 9 : 8;
            config.multi_processor_count = sm_count;
            config.kv_type = kv_type;
            config.is_bf16 = (capacity & 1) != 0;
            if (kv_type != GQAXqaKvType::None) {
              problem.cache_element_size = 1;
              problem.kv_cache_bit_width = 8;
              problem.k_quantization =
                  (capacity & 1) == 0
                      ? GQAKvQuantizationType::PerTensor
                      : GQAKvQuantizationType::PerChannel;
              problem.v_quantization =
                  head_size == 128
                      ? GQAKvQuantizationType::PerChannel
                      : GQAKvQuantizationType::PerTensor;
            }

            const auto actual = GetGQAXqaWorkspaceRecipe(problem, config);
            ASSERT_TRUE(actual.status.IsOK()) << actual.status.message;

            cudaDeviceProp device{};
            device.major = static_cast<int>(config.device_major);
            device.minor = static_cast<int>(config.device_minor);
            device.multiProcessorCount = sm_count;
            const XqaQuantType legacy_type =
                kv_type == GQAXqaKvType::None
                    ? XqaQuantType::kNone
                    : (kv_type == GQAXqaKvType::Int8
                           ? XqaQuantType::kInt8
                           : XqaQuantType::kFp8);
            const size_t expected = contrib::cuda::GetXQAScratchSize(
                device, static_cast<int>(problem.batch_size),
                static_cast<int>(problem.num_heads),
                static_cast<int>(problem.kv_num_heads), head_size, capacity,
                legacy_type, config.is_bf16);
            EXPECT_EQ(actual.recipe.internal_scratch_bytes, expected)
                << "H=" << head_size << " group=" << group
                << " C=" << capacity << " SMs=" << sm_count;
          }
        }
      }
    }
  }
}

TEST(GroupQueryAttentionXqaWorkspaceTest, RejectsUnsupportedAndOverflowingConfigurations) {
  auto problem = XqaProblem();
  auto config = XqaConfig();

  problem.head_size = 96;
  EXPECT_EQ(GetGQAXqaWorkspaceRecipe(problem, config).status.error,
            GQAWorkspaceError::Unavailable);

  problem = XqaProblem();
  problem.num_heads = 6;
  EXPECT_EQ(GetGQAXqaWorkspaceRecipe(problem, config).status.error,
            GQAWorkspaceError::Unavailable);

  problem = XqaProblem();
  problem.cache_element_size = 1;
  problem.kv_cache_bit_width = 8;
  problem.k_quantization = GQAKvQuantizationType::PerTensor;
  problem.v_quantization = GQAKvQuantizationType::PerTensor;
  config.kv_type = GQAXqaKvType::Fp8;
  EXPECT_EQ(GetGQAXqaWorkspaceRecipe(problem, config).status.error,
            GQAWorkspaceError::Unavailable);

  problem.batch_size = std::numeric_limits<int64_t>::max();
  config.kv_type = GQAXqaKvType::None;
  EXPECT_EQ(GetGQAXqaWorkspaceRecipe(problem, config).status.error,
            GQAWorkspaceError::InvalidArgument);
}

TEST(GroupQueryAttentionXqaWorkspaceTest, EnforcesCudaGridYZDimensionBoundaries) {
  auto problem = XqaProblem();
  const auto config = XqaConfig();

  problem.kv_num_heads = 65535;
  problem.num_heads = 65535;
  EXPECT_TRUE(GetGQAXqaWorkspaceRecipe(problem, config).status.IsOK());

  problem.kv_num_heads = 65536;
  problem.num_heads = 65536;
  EXPECT_EQ(GetGQAXqaWorkspaceRecipe(problem, config).status.error,
            GQAWorkspaceError::Unavailable);

  problem = XqaProblem();
  problem.batch_size = 65535;
  EXPECT_TRUE(GetGQAXqaWorkspaceRecipe(problem, config).status.IsOK());

  problem.batch_size = 65536;
  EXPECT_EQ(GetGQAXqaWorkspaceRecipe(problem, config).status.error,
            GQAWorkspaceError::Unavailable);
}

TEST(GroupQueryAttentionXqaWorkspaceTest, RejectsFactsOutsideSelectedRuntimeDomain) {
  auto problem = XqaProblem();
  auto config = XqaConfig();

  problem.is_first_prompt = true;
  EXPECT_EQ(GetGQAXqaWorkspaceRecipe(problem, config).status.error,
            GQAWorkspaceError::InvalidArgument);

  problem = XqaProblem();
  problem.cache_element_size = 1;
  problem.kv_cache_bit_width = 8;
  problem.k_quantization = GQAKvQuantizationType::PerTensor;
  problem.v_quantization = GQAKvQuantizationType::PerChannel;
  problem.use_qk_norm = true;
  config.kv_type = GQAXqaKvType::Int8;
  EXPECT_EQ(GetGQAXqaWorkspaceRecipe(problem, config).status.error,
            GQAWorkspaceError::InvalidArgument);

  problem.use_qk_norm = false;
  problem.kv_cache_bit_width = 4;
  EXPECT_EQ(GetGQAXqaWorkspaceRecipe(problem, config).status.error,
            GQAWorkspaceError::InvalidArgument);

  problem = XqaProblem();
  problem.kv_cache_bit_width = 8;
  config.kv_type = GQAXqaKvType::None;
  EXPECT_EQ(GetGQAXqaWorkspaceRecipe(problem, config).status.error,
            GQAWorkspaceError::InvalidArgument);

  problem = XqaProblem();
  problem.cache_element_size = 1;
  problem.kv_cache_bit_width = 0;
  problem.k_quantization = GQAKvQuantizationType::PerTensor;
  problem.v_quantization = GQAKvQuantizationType::PerTensor;
  config.kv_type = GQAXqaKvType::Int8;
  EXPECT_EQ(GetGQAXqaWorkspaceRecipe(problem, config).status.error,
            GQAWorkspaceError::InvalidArgument);
}

TEST(GroupQueryAttentionXqaWorkspaceTest, Fp8GateMatchesExactRuntimeArchitectures) {
  auto problem = XqaProblem();
  problem.cache_element_size = 1;
  problem.kv_cache_bit_width = 8;
  problem.k_quantization = GQAKvQuantizationType::PerTensor;
  problem.v_quantization = GQAKvQuantizationType::PerTensor;
  auto config = XqaConfig();
  config.kv_type = GQAXqaKvType::Fp8;
  config.device_minor = 9;

#if defined(USE_FP8_KV_CACHE)
  EXPECT_TRUE(GetGQAXqaWorkspaceRecipe(problem, config).status.IsOK());

  config.device_minor = 10;
  EXPECT_EQ(GetGQAXqaWorkspaceRecipe(problem, config).status.error,
            GQAWorkspaceError::Unavailable);

  config.device_major = 9;
  config.device_minor = 0;
  EXPECT_TRUE(GetGQAXqaWorkspaceRecipe(problem, config).status.IsOK());
#else
  EXPECT_EQ(GetGQAXqaWorkspaceRecipe(problem, config).status.error,
            GQAWorkspaceError::Unavailable);
#endif
}

TEST(GroupQueryAttentionXqaWorkspaceTest, ValidatorRejectsMalformedInternalScratchOrderAndTerminal) {
  const auto result = GetGQAXqaWorkspaceRecipe(XqaProblem(), XqaConfig());
  ASSERT_TRUE(result.status.IsOK()) << result.status.message;

  auto malformed = result.recipe;
  malformed.row_sum_offset_bytes = malformed.row_max_offset_bytes;
  EXPECT_EQ(ValidateGQAXqaWorkspaceRecipe(malformed).error,
            GQAWorkspaceError::InvalidArgument);

  malformed = result.recipe;
  malformed.output_accumulator_offset_bytes += 128;
  EXPECT_EQ(ValidateGQAXqaWorkspaceRecipe(malformed).error,
            GQAWorkspaceError::InvalidArgument);

  malformed = result.recipe;
  malformed.output_accumulator_offset_bytes = malformed.row_sum_offset_bytes;
  EXPECT_EQ(ValidateGQAXqaWorkspaceRecipe(malformed).error,
            GQAWorkspaceError::InvalidArgument);

  malformed = result.recipe;
  ++malformed.internal_scratch_bytes;
  ++malformed.total_backend_bytes;
  EXPECT_EQ(ValidateGQAXqaWorkspaceRecipe(malformed).error,
            GQAWorkspaceError::InvalidArgument);
}

TEST(GroupQueryAttentionFlashWorkspaceTest, HandCalculatedOneAndMultipleSplitRecipes) {
  auto problem = FlashProblem();
  problem.batch_size = 2;
  problem.sequence_length = 3;
  problem.num_heads = 8;
  problem.kv_num_heads = 8;
  GQAFlashConfig config;
  config.total_sequence_length = 128;
  config.multi_processor_count = 108;

  auto result = GetGQAFlashWorkspaceRecipe(problem, config);
  ASSERT_TRUE(result.status.IsOK()) << result.status.message;
  EXPECT_EQ(result.recipe.selected_split_count, 1U);
  EXPECT_EQ(result.recipe.runtime_num_splits, 0U);
  EXPECT_EQ(result.recipe.softmax_lse_bytes, 192U);
  EXPECT_EQ(result.recipe.softmax_lse_accumulator_bytes, 0U);
  EXPECT_EQ(result.recipe.output_accumulator_bytes, 0U);
  EXPECT_EQ(result.recipe.total_backend_bytes, 192U);

  problem = FlashProblem();
  config.total_sequence_length = 4096;
  result = GetGQAFlashWorkspaceRecipe(problem, config);
  ASSERT_TRUE(result.status.IsOK()) << result.status.message;
  EXPECT_EQ(result.recipe.selected_split_count, 16U);
  EXPECT_EQ(result.recipe.runtime_num_splits, 16U);
  EXPECT_EQ(result.recipe.softmax_lse_bytes, 8U);
  EXPECT_EQ(result.recipe.softmax_lse_accumulator_offset_bytes, 256U);
  EXPECT_EQ(result.recipe.softmax_lse_accumulator_bytes, 128U);
  EXPECT_EQ(result.recipe.output_accumulator_offset_bytes, 512U);
  EXPECT_EQ(result.recipe.output_accumulator_bytes, 8192U);
  EXPECT_EQ(result.recipe.total_backend_bytes, 8704U);
  EXPECT_TRUE(ValidateGQAFlashWorkspaceRecipe(result.recipe).IsOK());
  // Non-fast_decode grouped decode (e.g. non-packed/non-shared-buffer single-token decode) uses
  // kv_num_heads in the split heuristic whenever CanUseGQAGroupedFlashDecode is true; fast_decode
  // preserves kv_num_heads even with head_sink/local_window so long-window split occupancy stays high.
  {
    auto p = FlashProblem();
    p.sequence_length = 1;
    p.num_heads = 16;
    p.kv_num_heads = 4;
    GQAFlashConfig c;
    c.total_sequence_length = 4096;
    c.multi_processor_count = 108;
    c.fast_decode = false;

    auto expect_agreement = [&](const GQAWorkspaceProblem& prob, const GQAFlashConfig& cfg, bool expected_grouped) {
      const bool helper_grouped =
          !(prob.is_first_prompt &&
            (prob.k_quantization != GQAKvQuantizationType::None ||
             prob.v_quantization != GQAKvQuantizationType::None)) &&
          onnxruntime::contrib::cuda::CanUseGQAGroupedFlashDecode(
              prob.sequence_length, prob.num_heads, prob.kv_num_heads,
              cfg.local_window_size, prob.has_query_seqlens, cfg.has_head_sink);
      EXPECT_EQ(helper_grouped, expected_grouped);
      auto res = GetGQAFlashWorkspaceRecipe(prob, cfg);
      ASSERT_TRUE(res.status.IsOK()) << res.status.message;
      const bool expect_kv_heads = cfg.fast_decode || expected_grouped;
      EXPECT_EQ(res.recipe.split_heuristic_head_count,
                static_cast<size_t>(expect_kv_heads ? prob.kv_num_heads : prob.num_heads));
    };

    expect_agreement(p, c, true);

    c.has_head_sink = true;
    expect_agreement(p, c, false);
    c.has_head_sink = false;

    c.local_window_size = 512;
    expect_agreement(p, c, false);
    c.local_window_size = -1;

    p.has_query_seqlens = true;
    expect_agreement(p, c, false);
    p.has_query_seqlens = false;

    p.num_heads = 4;
    expect_agreement(p, c, false);
    p.num_heads = 16;

    p.kv_num_heads = 1;
    p.num_heads = 128;  // G = 128 > 64
    expect_agreement(p, c, false);
    p.num_heads = 16;
    p.kv_num_heads = 4;

    p.is_first_prompt = true;
    p.k_quantization = GQAKvQuantizationType::PerTensor;
    p.v_quantization = GQAKvQuantizationType::PerTensor;
    expect_agreement(p, c, false);
  }
}

TEST(GroupQueryAttentionFlashWorkspaceTest, FastDecodeUsesKvHeadsAndWindowForSplitButQueryHeadsForBuffers) {
  auto problem = FlashProblem();
  problem.num_heads = 8;
  problem.kv_num_heads = 2;
  GQAFlashConfig config;
  config.total_sequence_length = 4096;
  config.multi_processor_count = 108;
  config.fast_decode = true;

  auto result = GetGQAFlashWorkspaceRecipe(problem, config);
  ASSERT_TRUE(result.status.IsOK()) << result.status.message;
  EXPECT_EQ(result.recipe.split_heuristic_head_count, 2U);
  EXPECT_EQ(result.recipe.split_heuristic_kv_length, 4096U);
  EXPECT_EQ(result.recipe.selected_split_count, 16U);
  EXPECT_EQ(result.recipe.softmax_lse_accumulator_bytes, 512U);
  EXPECT_EQ(result.recipe.output_accumulator_bytes, 32768U);

  config.local_window_size = 128;
  result = GetGQAFlashWorkspaceRecipe(problem, config);
  ASSERT_TRUE(result.status.IsOK()) << result.status.message;
  EXPECT_EQ(result.recipe.split_heuristic_kv_length, 128U);
  EXPECT_EQ(result.recipe.selected_split_count, 1U);
  EXPECT_EQ(result.recipe.softmax_lse_accumulator_bytes, 0U);
  EXPECT_EQ(result.recipe.output_accumulator_bytes, 0U);
}

TEST(GroupQueryAttentionFlashWorkspaceTest, FastDecodeRejectsContradictoryAvailableFacts) {
  GQAFlashConfig config;
  config.total_sequence_length = 4096;
  config.multi_processor_count = 108;
  config.fast_decode = true;

  auto problem = FlashProblem();
  problem.is_first_prompt = true;
  EXPECT_EQ(GetGQAFlashWorkspaceRecipe(problem, config).status.error,
            GQAWorkspaceError::InvalidArgument);

  problem = FlashProblem();
  problem.is_windowed_kv_cache = true;
  EXPECT_EQ(GetGQAFlashWorkspaceRecipe(problem, config).status.error,
            GQAWorkspaceError::InvalidArgument);

  problem = FlashProblem();
  problem.k_quantization = GQAKvQuantizationType::PerTensor;
  EXPECT_EQ(GetGQAFlashWorkspaceRecipe(problem, config).status.error,
            GQAWorkspaceError::InvalidArgument);

  problem = FlashProblem();
  problem.v_quantization = GQAKvQuantizationType::PerChannel;
  EXPECT_EQ(GetGQAFlashWorkspaceRecipe(problem, config).status.error,
            GQAWorkspaceError::InvalidArgument);

  problem = FlashProblem();
  problem.use_qk_norm = true;
  EXPECT_EQ(GetGQAFlashWorkspaceRecipe(problem, config).status.error,
            GQAWorkspaceError::InvalidArgument);
}

TEST(GroupQueryAttentionFlashWorkspaceTest, RegularFlashAcceptsFastDecodeContradictionFacts) {
  GQAFlashConfig config;
  config.total_sequence_length = 128;
  config.multi_processor_count = 24;

  auto problem = FlashProblem();
  problem.is_first_prompt = true;
  problem.is_windowed_kv_cache = true;
  problem.k_quantization = GQAKvQuantizationType::PerTensor;
  problem.v_quantization = GQAKvQuantizationType::PerChannel;
  problem.use_qk_norm = true;

  const auto result = GetGQAFlashWorkspaceRecipe(problem, config);
  EXPECT_TRUE(result.status.IsOK()) << result.status.message;
}

TEST(GroupQueryAttentionFlashWorkspaceTest, RoundedHeadSizeControlsOutputAccumulator) {
  for (const auto& [head_size, expected_rounded] :
       std::initializer_list<std::pair<int64_t, size_t>>{{72, 96U}, {160, 192U}, {224, 256U}}) {
    auto problem = FlashProblem();
    problem.head_size = head_size;
    GQAFlashConfig config;
    config.total_sequence_length = 4096;
    config.multi_processor_count = 108;

    const auto result = GetGQAFlashWorkspaceRecipe(problem, config);
    ASSERT_TRUE(result.status.IsOK()) << result.status.message;
    EXPECT_EQ(result.recipe.rounded_head_size, expected_rounded) << "head_size=" << head_size;
    ASSERT_GT(result.recipe.selected_split_count, 1U);
    EXPECT_EQ(result.recipe.output_accumulator_bytes,
              4U * result.recipe.selected_split_count * 2U * expected_rounded);
  }
}

TEST(GroupQueryAttentionFlashWorkspaceTest, GroupedDecodeSplitHeuristicMatchesHeadGroupingEligibility) {
  auto problem = FlashProblem();
  problem.num_heads = 16;
  problem.kv_num_heads = 2;
  problem.sequence_length = 1;

  GQAFlashConfig config;
  config.total_sequence_length = 4096;
  config.multi_processor_count = 108;
  config.fast_decode = false;
  config.has_head_sink = false;

  // Global single-token GQA decode without head_sink uses grouped KV-head CTAs even on regular Flash.
  auto grouped = GetGQAFlashWorkspaceRecipe(problem, config);
  ASSERT_TRUE(grouped.status.IsOK()) << grouped.status.message;
  EXPECT_EQ(grouped.recipe.split_heuristic_head_count, 2U);

  // Explicit head_sink disables head grouping, so the split heuristic uses query heads.
  config.has_head_sink = true;
  auto ungrouped_sink = GetGQAFlashWorkspaceRecipe(problem, config);
  ASSERT_TRUE(ungrouped_sink.status.IsOK()) << ungrouped_sink.status.message;
  EXPECT_EQ(ungrouped_sink.recipe.split_heuristic_head_count, 16U);

  // Local window also disables head grouping.
  config.has_head_sink = false;
  config.local_window_size = 512;
  auto ungrouped_window = GetGQAFlashWorkspaceRecipe(problem, config);
  ASSERT_TRUE(ungrouped_window.status.IsOK()) << ungrouped_window.status.message;
  EXPECT_EQ(ungrouped_window.recipe.split_heuristic_head_count, 16U);
}

TEST(GroupQueryAttentionFlashWorkspaceTest, MatchesLegacySplitAndBufferHelpers) {
#if defined(USE_FLASH_ATTENTION)
  for (int batch : {1, 2}) {
    for (int query_length : {1, 64, 65}) {
      for (int kv_length : {1, 128, 129, 255, 256, 257, 4096,
                            13824, 13825, 24576, 24577}) {
        for (int heads : {1, 2, 8}) {
          for (int head_size : {64, 72, 128, 136, 256}) {
            for (int sm_count : {24, 80, 108, 132}) {
              auto problem = FlashProblem();
              problem.batch_size = batch;
              problem.sequence_length = query_length;
              problem.num_heads = heads;
              problem.kv_num_heads = heads;
              problem.head_size = head_size;
              GQAFlashConfig config;
              config.total_sequence_length = kv_length;
              config.multi_processor_count = sm_count;

              const auto actual = GetGQAFlashWorkspaceRecipe(problem, config);
              ASSERT_TRUE(actual.status.IsOK()) << actual.status.message;
              const auto [legacy_splits, legacy_lse, legacy_out] =
                  flash::get_num_splits_and_buffer_sizes(
                      batch, query_length, kv_length, heads, head_size, sm_count);
              EXPECT_EQ(actual.recipe.runtime_num_splits, legacy_splits)
                  << "B=" << batch << " Sq=" << query_length
                  << " Skv=" << kv_length << " N=" << heads
                  << " H=" << head_size << " SM=" << sm_count;
              EXPECT_EQ(actual.recipe.softmax_lse_accumulator_bytes, legacy_lse);
              EXPECT_EQ(actual.recipe.output_accumulator_bytes, legacy_out);
            }
          }
        }
      }
    }
  }
#else
  GTEST_SKIP() << "Flash Attention is not enabled in this build.";
#endif
}

TEST(GroupQueryAttentionFlashWorkspaceTest, DoubleThresholdBoundaryMatchesRuntime) {
  auto problem = FlashProblem();
  problem.num_heads = 1;
  problem.kv_num_heads = 1;
  GQAFlashConfig config;
  config.total_sequence_length = 24577;
  config.multi_processor_count = 24;

  const auto result = GetGQAFlashWorkspaceRecipe(problem, config);
  ASSERT_TRUE(result.status.IsOK()) << result.status.message;
  // The runtime's double threshold selects 20; the prior float-literal copy
  // selected 17 and under-allocated both split accumulators.
  EXPECT_EQ(result.recipe.selected_split_count, 20U);
  EXPECT_EQ(result.recipe.runtime_num_splits, 20U);

#if defined(USE_FLASH_ATTENTION)
  const auto [runtime_splits, runtime_lse, runtime_out] =
      flash::get_num_splits_and_buffer_sizes(1, 1, 24577, 1, 64, 24);
  EXPECT_EQ(runtime_splits, 20U);
  EXPECT_EQ(result.recipe.runtime_num_splits, runtime_splits);
  EXPECT_EQ(result.recipe.softmax_lse_accumulator_bytes, runtime_lse);
  EXPECT_EQ(result.recipe.output_accumulator_bytes, runtime_out);
#endif
}

TEST(GroupQueryAttentionFlashWorkspaceTest, RejectsZeroLocalWindow) {
  GQAFlashConfig config;
  config.total_sequence_length = 128;
  config.local_window_size = 0;
  config.multi_processor_count = 24;
  EXPECT_EQ(GetGQAFlashWorkspaceRecipe(FlashProblem(), config).status.error,
            GQAWorkspaceError::InvalidArgument);
}

TEST(GroupQueryAttentionFlashWorkspaceTest, OriginalMaximumKvLengthIsNotMonotonic) {
  auto problem = FlashProblem();
  GQAFlashConfig config;
  config.multi_processor_count = 108;
  config.total_sequence_length = 13824;
  const auto lower = GetGQAFlashWorkspaceRecipe(problem, config);
  ASSERT_TRUE(lower.status.IsOK()) << lower.status.message;

  config.total_sequence_length = 13825;
  const auto upper = GetGQAFlashWorkspaceRecipe(problem, config);
  ASSERT_TRUE(upper.status.IsOK()) << upper.status.message;

  EXPECT_EQ(lower.recipe.selected_split_count, 54U);
  EXPECT_EQ(upper.recipe.selected_split_count, 28U);
  EXPECT_LT(upper.recipe.total_backend_bytes, lower.recipe.total_backend_bytes);

  size_t previous_bytes = 0;
  bool found_decrease = false;
  for (int kv_length = 1; kv_length <= 14000; ++kv_length) {
    config.total_sequence_length = kv_length;
    const auto current = GetGQAFlashWorkspaceRecipe(problem, config);
    ASSERT_TRUE(current.status.IsOK()) << current.status.message;
    found_decrease =
        found_decrease || current.recipe.total_backend_bytes < previous_bytes;
    previous_bytes = current.recipe.total_backend_bytes;
  }
  EXPECT_TRUE(found_decrease);
  // A future bound aggregate must use an envelope or report unavailable; sizing
  // only the componentwise maximum KV length is not conservative.
}

}  // namespace test
}  // namespace onnxruntime
