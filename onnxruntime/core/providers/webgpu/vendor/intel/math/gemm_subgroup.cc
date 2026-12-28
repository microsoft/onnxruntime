// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "core/providers/webgpu/webgpu_utils.h"
#include "core/providers/webgpu/compute_context.h"
#include "core/providers/webgpu/math/gemm_utils.h"
#include "core/providers/webgpu/vendor/intel/math/gemm_subgroup.h"
#include "core/providers/webgpu/vendor/intel/math/matmul.h"
#include "core/providers/webgpu/wgsl_templates/wgsl_gen.h"

namespace onnxruntime {
namespace webgpu {
namespace intel {

namespace {

// K depth of a B tile held in workgroup memory.
constexpr uint32_t kTileK = 32;
// Lanes that cooperatively load one row of the A tile as vec4 values, one lane per vec4 column.
constexpr int64_t kAVec4LanesPerRow = kTileK / 4;

// The template assumes these relations between the tile and workgroup sizes.
static_assert(kTileK % 4 == 0, "K tiles are read as vec4 values along K");
static_assert(kTileK % kSubgroupLogicalWorkGroupSizeY == 0, "workgroup rows must evenly split the B tile rows");
static_assert(kSubgroupLogicalWorkGroupSizeX % 32 == 0, "the widest subgroup (32) must fit in a workgroup row");
static_assert(kTileK % 32 == 0, "a K tile must be a whole number of passes over a 32-wide subgroup");
static_assert(kAVec4LanesPerRow <= 8, "the lanes loading one row of A must fit in the narrowest (8-wide) subgroup");

}  // namespace

bool CanApplySubgroup(ComputeContext& context, int64_t M, int64_t N, int64_t K, bool transA, bool transB,
                      bool packed_can_split_k) {
  if (context.AdapterInfo().vendor != std::string_view{"intel"} ||
      !context.HasFeature(wgpu::FeatureName::Subgroups) ||
      M < 64 || N < 512 || K < 32 || transA || transB) {
    return false;
  }
  const std::optional<uint32_t> subgroup_size = SelectMatMulSubgroupSize(context);
  if (!subgroup_size.has_value() ||
      !UseMatMulSubgroup16Kernel(context.AdapterInfo().architecture, *subgroup_size)) {
    return true;
  }
  // Split-K beats the subgroup-16 kernel for small outputs with a long K, so those products are left to the packed
  // Gemm. This must agree with when ApplyGemmPacked uses Split-K, which it does only for floating point data.
  if (!packed_can_split_k) {
    return true;
  }
  const bool is_vec4 = K % 4 == 0 && N % 4 == 0;
  return context.KernelContext().GetUseDeterministicCompute() ||
         !context.GetSplitKConfig().UseSplitK(is_vec4, ActivationKind::None, /*batch_size*/ 1,
                                              static_cast<uint64_t>(M), static_cast<uint64_t>(N),
                                              static_cast<uint64_t>(K));
}

bool ShouldFoldMatMulSubgroupBatch(std::string_view architecture,
                                   int64_t m,
                                   bool can_fold_batch_into_m) {
  if (!can_fold_batch_into_m) {
    return false;
  }

  const bool is_xe_lpg_or_xe_3lpg = architecture == gpu_arch::kXeLpg ||
                                    architecture == gpu_arch::kXe3Lpg;
  const int64_t m_mod_32 = m % 32;
  return !is_xe_lpg_or_xe_3lpg || (m_mod_32 > 0 && m_mod_32 <= 24);
}

int64_t MatMulSubgroupElementsPerThreadY(std::string_view architecture, uint32_t m) {
  const bool is_xe_lpg_or_xe_3lpg = architecture == gpu_arch::kXeLpg ||
                                    architecture == gpu_arch::kXe3Lpg;
  return m <= 8 ? 1 : (m <= 16 ? 2 : (m <= 32 ? 4 : (is_xe_lpg_or_xe_3lpg ? 4 : 8)));
}

int64_t ElementsPerThreadY(ComputeContext& context, uint32_t M) {
  return MatMulSubgroupElementsPerThreadY(context.AdapterInfo().architecture, M);
}

bool UseSeparateAccumulators(std::string_view architecture, bool use_subgroup16_kernel, bool is_float, bool is_vec4,
                             bool a_vec4, int64_t elements_per_thread_y) {
  return !use_subgroup16_kernel && is_float && !is_vec4 && !a_vec4 && elements_per_thread_y == 8 &&
         architecture == gpu_arch::kXe2Lpg;
}

bool CanUseAVec4CooperativeLoad(std::string_view architecture,
                                uint32_t dim_inner,
                                int64_t elements_per_thread_y) {
  // A 32-wide subgroup has four 8-lane cooperative-load groups. Every generated
  // subgroup-size branch must distribute rows evenly across its lane groups.
  constexpr int64_t max_lane_groups = 4;
  return architecture == gpu_arch::kXe3Lpg &&
         dim_inner % 4 == 0 &&
         elements_per_thread_y > 0 &&
         elements_per_thread_y % max_lane_groups == 0;
}

Status MakeMatMulSubgroupSource(ShaderHelper& shader,
                                const InlinedVector<int64_t>& elements_per_thread,
                                const ShaderIndicesHelper* batch_dims,
                                bool is_vec4,
                                bool a_vec4,
                                bool b_is_fp16,
                                bool use_f32_accumulation,
                                bool transpose_a,
                                bool transpose_b,
                                float alpha,
                                bool need_handle_matmul,
                                bool use_separate_accumulators) {
  ORT_UNUSED_PARAMETER(transpose_a);
  ORT_UNUSED_PARAMETER(transpose_b);

  const int64_t elements_per_thread_x = elements_per_thread[0];
  const int64_t elements_per_thread_y = elements_per_thread[1];
  ORT_RETURN_IF_NOT(elements_per_thread_x == 4 && elements_per_thread_y >= 1,
                    "Unsupported elements_per_thread for the subgroup MatMul: ", elements_per_thread_x, "x",
                    elements_per_thread_y);
  ORT_RETURN_IF_NOT(!use_separate_accumulators || (!is_vec4 && !a_vec4 && elements_per_thread_y == 8),
                    "Separate accumulators require scalar A/B loads and eight rows per invocation.");

  // The vec4 cooperative-load path distributes the rows evenly across the lane groups of every supported subgroup
  // size (up to 32 / 8 groups), so it requires rows to be a positive multiple of that. This holds today because
  // CanApplySubgroup gates the kernel to M >= 64, which makes ElementsPerThreadY return 4. Fail loudly if that
  // changes instead of dividing by zero in the template.
  const auto rows_per_group = [&](int64_t subgroup_size) -> int64_t {
    if (!a_vec4) {
      return 1;
    }
    const int64_t num_groups = subgroup_size / kAVec4LanesPerRow;
    return elements_per_thread_y % num_groups == 0 ? elements_per_thread_y / num_groups : 0;
  };
  ORT_RETURN_IF_NOT(rows_per_group(8) > 0 && rows_per_group(16) > 0 && rows_per_group(32) > 0,
                    "a_vec4 cooperative load requires elements_per_thread_y (", elements_per_thread_y,
                    ") to be a positive multiple of the number of lane groups (up to 4).");

  InitializeLogicalWorkgroupIDAndGlobalID(shader);
  if (batch_dims != nullptr) {
    shader.MainFunctionBody() << "  let batchIndices = " << batch_dims->OffsetToIndices("logical_workgroup_id.z")
                              << ";\n";
  }

  // Double-buffering of the B tile in workgroup memory is only enabled for float16 B inputs.
  // The workgroup buffer holds the B tile, so its footprint scales with B's element size. For
  // float32 B, a second buffer would double the (already larger) workgroup memory footprint and
  // risk exceeding device limits, so a single buffer is used instead.
  const int64_t b_col_loads = is_vec4 ? 1 : elements_per_thread_x;
  return WGSL_TEMPLATE_APPLY(shader, "vendor/intel/math/gemm_subgroup.wgsl.template",
                             WGSL_TEMPLATE_PARAMETER(a_lanes_per_row, kAVec4LanesPerRow),
                             WGSL_TEMPLATE_PARAMETER(a_vec4, a_vec4),
                             WGSL_TEMPLATE_PARAMETER(b_buffer_count, b_is_fp16 ? 2 : 1),
                             WGSL_TEMPLATE_PARAMETER(b_col_loads, b_col_loads),
                             WGSL_TEMPLATE_PARAMETER(b_columns, kSubgroupLogicalWorkGroupSizeX * b_col_loads),
                             WGSL_TEMPLATE_PARAMETER(chunks_16, kTileK / 16),
                             WGSL_TEMPLATE_PARAMETER(chunks_32, kTileK / 32),
                             WGSL_TEMPLATE_PARAMETER(chunks_8, kTileK / 8),
                             WGSL_TEMPLATE_PARAMETER(double_buffer_b, b_is_fp16),
                             WGSL_TEMPLATE_PARAMETER(has_alpha, alpha != 1.0f),
                             WGSL_TEMPLATE_PARAMETER(has_batch_dims, batch_dims != nullptr),
                             WGSL_TEMPLATE_PARAMETER(is_vec4, is_vec4),
                             WGSL_TEMPLATE_PARAMETER(need_handle_matmul, need_handle_matmul),
                             WGSL_TEMPLATE_PARAMETER(rows_per_group_16, rows_per_group(16)),
                             WGSL_TEMPLATE_PARAMETER(rows_per_group_32, rows_per_group(32)),
                             WGSL_TEMPLATE_PARAMETER(rows_per_group_8, rows_per_group(8)),
                             WGSL_TEMPLATE_PARAMETER(rows_per_invocation, elements_per_thread_y),
                             WGSL_TEMPLATE_PARAMETER(tile_k, kTileK),
                             WGSL_TEMPLATE_PARAMETER(use_f32_accumulation, use_f32_accumulation),
                             WGSL_TEMPLATE_PARAMETER(use_separate_accumulators, use_separate_accumulators),
                             WGSL_TEMPLATE_PARAMETER(workgroup_cols, kSubgroupLogicalWorkGroupSizeX),
                             WGSL_TEMPLATE_PARAMETER(workgroup_rows, kSubgroupLogicalWorkGroupSizeY));
}

}  // namespace intel
}  // namespace webgpu
}  // namespace onnxruntime
