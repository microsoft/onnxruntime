// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <cstddef>
#include <cstdint>

namespace onnxruntime {
namespace contrib {
namespace cuda {

constexpr size_t kGQAWorkspaceAlignment = 256;
constexpr size_t kGQAXqaH512Partitions = 32;

// Windowed backends consume at most the resident/staged cache extent. Non-windowed
// allocations intentionally continue to use the caller's absolute total length.
constexpr int64_t GetGQAEffectiveWorkspaceKvLength(
    int64_t total_sequence_length,
    int64_t present_kv_cache_capacity,
    bool is_windowed_kv_cache) noexcept {
  return is_windowed_kv_cache && present_kv_cache_capacity < total_sequence_length
             ? present_kv_cache_capacity
             : total_sequence_length;
}

enum class GQAWorkspaceError {
  None,
  InvalidArgument,
  Overflow,
  Unavailable,
};

struct GQAWorkspaceStatus {
  GQAWorkspaceError error = GQAWorkspaceError::None;
  const char* message = "";

  constexpr bool IsOK() const noexcept {
    return error == GQAWorkspaceError::None;
  }
};

enum class GQAKvQuantizationType {
  None,
  PerTensor,
  PerChannel,
};

// Shared by runtime dispatch and graph-free workspace recipes. These predicates cover
// only XQA's head-size and group-size geometry; they are not complete route-eligibility checks.
constexpr bool IsSupportedGQAXqaHeadSize(int64_t head_size) noexcept {
  return head_size == 64 || head_size == 128 || head_size == 256;
}

constexpr bool IsSupportedGQAXqaGroupSize(int64_t group_size, bool is_quantized) noexcept {
  if (is_quantized) {
    return group_size == 4 || group_size == 8 || group_size == 16 || group_size == 32;
  }

  return group_size == 1 || group_size == 2 || group_size == 4 || group_size == 5 ||
         group_size == 8 || group_size == 16 || group_size == 32;
}

constexpr bool IsSupportedGQAXqaGeometry(int64_t head_size, int64_t group_size, bool is_quantized) noexcept {
  return !is_quantized && head_size == 512
             ? group_size > 0
             : IsSupportedGQAXqaHeadSize(head_size) && IsSupportedGQAXqaGroupSize(group_size, is_quantized);
}

// This mode describes only the QKV preprocessing behavior selected by the runtime route.
// It does not describe or size the backend's internal attention scratch.
enum class GQAPreprocessMode {
  Xqa,
  Flash,
  MemoryEfficient,
  Unfused,
};

// Plain-scalar runtime geometry and feature facts used by preparation allocations.
// present_kv_cache_capacity is the original GroupQueryAttentionParameters::seqlen_present_kv_cache
// before windowed staging mutates the runtime parameters. It is not the window-only
// GroupQueryAttentionParameters::kv_cache_capacity field.
struct GQAWorkspaceProblem {
  // Element widths for Q/K/V inputs and KV-cache storage.
  size_t qkv_element_size = 0;
  size_t cache_element_size = 0;

  // Runtime tensor geometry.
  int64_t batch_size = 0;
  int64_t sequence_length = 0;
  int64_t num_heads = 0;
  int64_t kv_num_heads = 0;
  int64_t head_size = 0;

  // Allocated present-cache capacity before any windowed staging adjustment.
  int64_t present_kv_cache_capacity = 0;
  // Allocated past-cache capacity when exactly one past/present K/V pair aliases.
  // Zero when no separate past preservation buffer is required.
  int64_t past_kv_cache_capacity = 0;

  // Zero for unpacked storage, otherwise the packed KV-cache element width.
  int64_t kv_cache_bit_width = 0;

  // Independent K/V scale granularities. Non-None values identify quantized cache storage.
  GQAKvQuantizationType k_quantization = GQAKvQuantizationType::None;
  GQAKvQuantizationType v_quantization = GQAKvQuantizationType::None;

  // Runtime feature facts that affect preparation allocations.
  bool is_windowed_kv_cache = false;
  bool is_first_prompt = false;
  bool do_rotary = false;
  bool is_packed_qkv = false;
  bool use_qk_norm = false;
  bool has_query_seqlens = false;
  bool requires_separate_past_buffer = false;
};

struct GQAPreparationRoute {
  // QKV preprocessing behavior of the final backend route selected after all runtime
  // eligibility and device-capability fallbacks. Do not derive this route from the
  // partial geometry predicates above.
  GQAPreprocessMode preprocess_mode = GQAPreprocessMode::Unfused;

  // True for the selected Flash fast-decode route. Sequence-vector suppression
  // additionally requires a single-token query. This is the authoritative
  // selected runtime fact; complete-route composition validates that the Flash
  // backend config carries the same value.
  bool use_flash_attention_fast_decode = false;
};

// Unaligned byte counts needed before backend selection. The runtime keeps these
// as separate allocations; the preparation recipe composes them into a layout.
struct GQACachePreparationSizes {
  int64_t effective_kv_cache_capacity = 0;
  size_t cache_row_bytes = 0;
  size_t separate_past_bytes = 0;
  size_t staged_cache_bytes = 0;
  size_t compaction_cache_bytes = 0;
  size_t compaction_bytes = 0;
};

struct GQACachePreparationResult {
  GQAWorkspaceStatus status;
  GQACachePreparationSizes sizes;
};

// This recipe covers only simultaneously-live preparation/cross-cutting transients.
// Outputs, present KV tensors, prepacked xqa_head_sink_, and
// backend-internal scratch are deliberately excluded. In particular, XQA backend-internal
// and extra scratch is composed later; this recipe includes only the current
// QKV preprocess term for an already-selected XQA route. Staged
// caches remain included because they are transient operator-owned preparation storage
// despite their KV shape.
//
// All non-empty top-level regions start at a 256-byte-aligned offset. Staging and
// compaction are mutually exclusive. Compaction is one allocation whose key and
// value halves are represented by absolute subregion offsets.
struct GQAPreparationRecipe {
  // The original present-cache capacity, except windowed multi-token staging uses C + S.
  int64_t effective_kv_cache_capacity = 0;
  // Bytes per cache row after applying the KV-cache packing width.
  size_t cache_row_bytes = 0;

  // Exactly one past/present K/V pair aliases, so runtime preserves that past tensor.
  bool uses_separate_past_buffer = false;
  size_t separate_past_offset_bytes = 0;
  size_t separate_past_bytes = 0;

  // Windowed multi-token updates stage K and V in separate full-capacity regions.
  bool uses_staging = false;
  size_t staged_key_offset_bytes = 0;
  size_t staged_key_bytes = 0;
  size_t staged_value_offset_bytes = 0;
  size_t staged_value_bytes = 0;

  // Windowed single-token updates compact K and V inside one combined allocation.
  bool uses_compaction = false;
  size_t compaction_offset_bytes = 0;
  size_t compaction_bytes = 0;
  // Absolute K/V subregion offsets within the operator-owned root.
  size_t compaction_key_offset_bytes = 0;
  size_t compaction_key_bytes = 0;
  size_t compaction_value_offset_bytes = 0;
  size_t compaction_value_bytes = 0;

  // Three vectors hold past, total, and padded sequence lengths. Windowed preparation
  // adds cache-relative past/total lengths and eviction counts, for six vectors total.
  size_t sequence_length_vector_count = 0;
  size_t sequence_lengths_offset_bytes = 0;
  size_t sequence_lengths_bytes = 0;

  // Route-selected QKV materialization or conversion scratch.
  size_t qkv_preprocess_offset_bytes = 0;
  size_t qkv_preprocess_bytes = 0;

  // End of the final region; the next composed region must align this value.
  size_t total_preparation_bytes = 0;
};

struct GQAPreparationResult {
  GQAWorkspaceStatus status;
  GQAPreparationRecipe recipe;
};

enum class GQAXqaKvType {
  None,
  Int8,
  Fp8,
};

enum class GQAXqaHeadSinkStorage {
  None,
  PrepackedFp32,
  DynamicConversion,
};

struct GQAXqaConfig {
  int64_t device_major = 0;
  int64_t device_minor = 0;
  int64_t multi_processor_count = 0;
  GQAXqaKvType kv_type = GQAXqaKvType::None;
  GQAXqaHeadSinkStorage head_sink_storage = GQAXqaHeadSinkStorage::None;
  bool is_bf16 = false;
};

// XQA owns one runtime allocation. The semaphore and three internal scratch views
// reproduce GetXQAScratchSize. Optional RoPE and dynamic-head-sink views follow it
// in the same allocation. Offsets are relative to the start of that allocation.
struct GQAXqaWorkspaceRecipe {
  bool is_h512 = false;
  size_t sequence_count = 0;
  size_t subsequences_per_sequence = 0;
  size_t subsequence_count = 0;
  size_t m_tile_size = 0;

  size_t semaphore_offset_bytes = 0;
  size_t semaphore_bytes = 0;
  size_t semaphore_aligned_bytes = 0;
  size_t row_max_offset_bytes = 0;
  size_t row_max_bytes = 0;
  size_t row_sum_offset_bytes = 0;
  size_t row_sum_bytes = 0;
  size_t output_accumulator_offset_bytes = 0;
  size_t output_accumulator_bytes = 0;
  size_t internal_scratch_bytes = 0;

  size_t rotary_q_offset_bytes = 0;
  size_t rotary_q_bytes = 0;
  size_t rotary_k_offset_bytes = 0;
  size_t rotary_k_bytes = 0;
  size_t dynamic_head_sink_offset_bytes = 0;
  size_t dynamic_head_sink_bytes = 0;

  size_t total_backend_bytes = 0;
};

struct GQAXqaWorkspaceResult {
  GQAWorkspaceStatus status;
  GQAXqaWorkspaceRecipe recipe;
};

// Dispatched kHeadDim matching HEADDIM_SWITCH in flash_attention/static_switch.h.
// Shared by workspace recipes, bounds estimation, and FlashAttention accumulator sizing.
constexpr size_t GetFlashDispatchedHeadSize(size_t head_size) noexcept {
  return head_size <= 32
             ? 32
             : (head_size <= 64
                    ? 64
                    : (head_size <= 96
                           ? 96
                           : (head_size <= 128 ? 128 : (head_size <= 192 ? 192 : 256))));
}

// Single-token GQA decode with global attention and no per-head sink packs the G = num_heads / kv_num_heads
// query heads of each KV group into FlashAttention's M dimension (seqlenq_ngroups_swapped) with zero transpose.
constexpr bool CanUseGQAGroupedFlashDecode(int64_t sequence_length,
                                           int64_t num_heads,
                                           int64_t kv_num_heads,
                                           int64_t local_window_size,
                                           bool has_query_seqlens,
                                           bool has_head_sink) noexcept {
  return sequence_length == 1 &&
         kv_num_heads > 0 &&
         num_heads > kv_num_heads &&
         (num_heads % kv_num_heads) == 0 &&
         (num_heads / kv_num_heads) <= 64 &&
         local_window_size <= 0 &&
         !has_query_seqlens &&
         !has_head_sink;
}

struct GQAFlashConfig {
  // Standalone recipes consume this value as-is. Complete recipes accept the
  // absolute length and apply the windowed resident/staged-capacity bound.
  int64_t total_sequence_length = 0;
  int64_t local_window_size = -1;
  int64_t multi_processor_count = 0;
  // Standalone Flash recipes treat this as the authoritative final selected-route
  // fact for runtime conditions not represented by GQAWorkspaceProblem, such as
  // past/present aliasing and kv_sequence_length. When composed into a complete
  // route, it must equal the authoritative preparation value.
  bool fast_decode = false;
  bool has_head_sink = false;
};

// Shared grouped-decode predicate for Flash workspace planning, runtime dispatch, debug logging,
// and tests. Quantized first prompts take FlashAttentionAndQuantizeKV (mha_fwd, not mha_fwd_kvcache).
constexpr bool UsesGQAGroupedFlashDecode(const GQAWorkspaceProblem& problem,
                                         const GQAFlashConfig& config) noexcept {
  const bool is_quantized =
      problem.k_quantization != GQAKvQuantizationType::None ||
      problem.v_quantization != GQAKvQuantizationType::None;
  return !(problem.is_first_prompt && is_quantized) &&
         CanUseGQAGroupedFlashDecode(problem.sequence_length,
                                     problem.num_heads,
                                     problem.kv_num_heads,
                                     config.local_window_size,
                                     problem.has_query_seqlens,
                                     config.has_head_sink);
}

// Flash owns up to three separate runtime allocations. Their offsets describe a
// 256-byte-aligned concrete root; byte counts remain the exact allocation requests.
struct GQAFlashWorkspaceRecipe {
  // Selected-route witness used for complete-recipe cross-validation.
  bool fast_decode = false;
  size_t split_heuristic_head_count = 0;
  size_t split_heuristic_kv_length = 0;
  size_t selected_split_count = 1;
  // The Flash API encodes the no-split case as zero.
  size_t runtime_num_splits = 0;
  size_t rounded_head_size = 0;

  size_t softmax_lse_offset_bytes = 0;
  size_t softmax_lse_bytes = 0;
  size_t softmax_lse_accumulator_offset_bytes = 0;
  size_t softmax_lse_accumulator_bytes = 0;
  size_t output_accumulator_offset_bytes = 0;
  size_t output_accumulator_bytes = 0;
  size_t total_backend_bytes = 0;
};

struct GQAFlashWorkspaceResult {
  GQAWorkspaceStatus status;
  GQAFlashWorkspaceRecipe recipe;
};

// MEA owns separate K expansion, V expansion, and optional FP32 output
// accumulator allocations. effective_kv_cache_capacity is the post-staging
// capacity from GQAPreparationRecipe.
struct GQAMemoryEfficientWorkspaceRecipe {
  int64_t effective_kv_cache_capacity = 0;
  size_t expanded_key_offset_bytes = 0;
  size_t expanded_key_bytes = 0;
  size_t expanded_value_offset_bytes = 0;
  size_t expanded_value_bytes = 0;
  size_t output_accumulator_offset_bytes = 0;
  size_t output_accumulator_bytes = 0;
  size_t total_backend_bytes = 0;
};

struct GQAMemoryEfficientWorkspaceResult {
  GQAWorkspaceStatus status;
  GQAMemoryEfficientWorkspaceRecipe recipe;
};

// The unfused backend owns one combined runtime allocation. Q, Y, FP32 QK, and
// the upper-bound softmax view, and optional masked V scratch are represented explicitly.
struct GQAUnfusedWorkspaceRecipe {
  size_t q_bnsh_offset_bytes = 0;
  size_t q_bnsh_bytes = 0;
  size_t y_bnsh_offset_bytes = 0;
  size_t y_bnsh_bytes = 0;
  size_t qk_offset_bytes = 0;
  size_t qk_bytes = 0;
  size_t softmax_offset_bytes = 0;
  size_t softmax_bytes = 0;
  size_t v_scratch_offset_bytes = 0;
  size_t v_scratch_bytes = 0;
  size_t total_backend_bytes = 0;
};

struct GQAUnfusedWorkspaceResult {
  GQAWorkspaceStatus status;
  GQAUnfusedWorkspaceRecipe recipe;
};

struct GQAUnfusedConfig {
  // Complete recipes accept the absolute length and apply the windowed
  // resident/staged-capacity bound before building the standalone recipe.
  int64_t total_sequence_length = 0;
};

enum class GQABackend {
  Xqa,
  Flash,
  MemoryEfficient,
  Unfused,
  Cudnn,
};

struct GQAConcreteRoute {
  GQABackend backend = GQABackend::Unfused;
  GQAPreparationRoute preparation;
  // Only the config matching backend is populated.
  GQAXqaConfig xqa;
  GQAFlashConfig flash;
  GQAUnfusedConfig unfused;
};

// A complete recipe composes exactly one preparation recipe and one selected
// backend recipe. Backend recipe offsets remain relative to backend_offset_bytes;
// adding that checked, 256-byte-aligned base gives root-relative offsets. Routes
// are concrete and mutually exclusive: this type does not aggregate reachability.
struct GQACompleteWorkspaceRecipe {
  GQABackend backend = GQABackend::Unfused;
  GQAPreparationRecipe preparation;
  size_t backend_offset_bytes = 0;
  size_t backend_bytes = 0;
  // Only the recipe matching backend is populated; all others remain default-initialized.
  GQAXqaWorkspaceRecipe xqa;
  GQAFlashWorkspaceRecipe flash;
  GQAMemoryEfficientWorkspaceRecipe memory_efficient;
  GQAUnfusedWorkspaceRecipe unfused;
  size_t total_workspace_bytes = 0;
};

struct GQACompleteWorkspaceResult {
  GQAWorkspaceStatus status;
  GQACompleteWorkspaceRecipe recipe;
};

GQAWorkspaceStatus CheckedGQAWorkspaceAdd(size_t left, size_t right, size_t& result) noexcept;

GQAWorkspaceStatus CheckedGQAWorkspaceMultiply(size_t left, size_t right, size_t& result) noexcept;

GQAWorkspaceStatus CheckedGQAWorkspaceAlign(size_t value, size_t alignment, size_t& result) noexcept;

// These sizing helpers validate only the dimensions and storage used by their
// arithmetic. Backend eligibility and full-recipe validation stay with callers.
GQAWorkspaceStatus GetGQACacheRowBytes(
    const GQAWorkspaceProblem& problem,
    size_t& bytes) noexcept;

// Row bytes describe the actual storage being sized, which may already be packed.
GQACachePreparationResult GetGQACachePreparationSizes(
    const GQAWorkspaceProblem& problem,
    size_t cache_row_bytes) noexcept;

GQAWorkspaceStatus GetGQASequenceLengthsSize(
    const GQAWorkspaceProblem& problem,
    bool use_flash_attention_fast_decode,
    size_t& vector_count,
    size_t& bytes) noexcept;

GQAWorkspaceStatus GetGQAQkvPreprocessBytes(
    const GQAWorkspaceProblem& problem,
    const GQAPreparationRoute& route,
    int64_t effective_kv_cache_capacity,
    size_t& bytes) noexcept;

GQAPreparationResult GetGQAPreparationRecipe(
    const GQAWorkspaceProblem& problem,
    const GQAPreparationRoute& route) noexcept;

GQAWorkspaceStatus ValidateGQAPreparationRecipe(const GQAPreparationRecipe& recipe) noexcept;

GQAXqaWorkspaceResult GetGQAXqaWorkspaceRecipe(
    const GQAWorkspaceProblem& problem,
    const GQAXqaConfig& config) noexcept;

GQAFlashWorkspaceResult GetGQAFlashWorkspaceRecipe(
    const GQAWorkspaceProblem& problem,
    const GQAFlashConfig& config) noexcept;

GQAMemoryEfficientWorkspaceResult GetGQAMemoryEfficientWorkspaceRecipe(
    const GQAWorkspaceProblem& problem,
    int64_t effective_kv_cache_capacity) noexcept;

GQAUnfusedWorkspaceResult GetGQAUnfusedWorkspaceRecipe(
    const GQAWorkspaceProblem& problem,
    int64_t total_sequence_length) noexcept;

GQAWorkspaceStatus ValidateGQAXqaWorkspaceRecipe(
    const GQAXqaWorkspaceRecipe& recipe) noexcept;

GQAWorkspaceStatus ValidateGQAFlashWorkspaceRecipe(
    const GQAFlashWorkspaceRecipe& recipe) noexcept;

GQAWorkspaceStatus ValidateGQAMemoryEfficientWorkspaceRecipe(
    const GQAMemoryEfficientWorkspaceRecipe& recipe) noexcept;

GQAWorkspaceStatus ValidateGQAUnfusedWorkspaceRecipe(
    const GQAUnfusedWorkspaceRecipe& recipe) noexcept;

GQACompleteWorkspaceResult GetGQACompleteWorkspaceRecipe(
    const GQAWorkspaceProblem& problem,
    const GQAConcreteRoute& route) noexcept;

// Recipe validators check structural layout and cross-recipe consistency.
// Canonical byte counts come from the checked Get*Recipe builders above.
GQAWorkspaceStatus ValidateGQACompleteWorkspaceRecipe(
    const GQACompleteWorkspaceRecipe& recipe) noexcept;

}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
