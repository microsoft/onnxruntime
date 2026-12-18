// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <algorithm>
#include <string>

#include "core/providers/webgpu/webgpu_utils.h"
#include "core/providers/webgpu/math/gemm_utils.h"
#include "core/providers/webgpu/vendor/intel/math/gemm_subgroup16.h"
#include "core/providers/webgpu/wgsl_templates/wgsl_gen.h"

namespace onnxruntime {
namespace webgpu {
namespace intel {

namespace {

// Each K tile is as deep as one subgroup, so every lane loads exactly one K element (or vec4) of A per row.
constexpr uint32_t kTileK = kMatMulSubgroup16Size;
constexpr uint32_t kBRowsPerInvocation = kTileK / kSubgroup16WorkGroupSizeY;

// Workgroup count below which fewer rows per invocation (and so more workgroups) win over the extra B reuse of taller
// tiles. Measured on an Arc A770 (32 Xe-cores) and not scaled by device size, so smaller gen-12hp parts (for example
// A380 with 8 Xe-cores) reach it with fewer workgroups per core and may shrink the tile earlier than needed.
constexpr uint64_t kMinWorkgroups = 320;

}  // namespace

bool UseMatMulSubgroup16Kernel(std::string_view architecture, uint32_t subgroup_size) {
  // Alchemist runs the default kernel at subgroup size 32 with heavy register spills (GitHub issue #33856). Add an
  // architecture here only after measuring that the subgroup-16 kernel beats both the default and packed kernels.
  // Capping the default kernel to 4 rows (as for xe-lpg / xe-3lpg) removes most of the spills but stays several times
  // slower than this kernel and slower than packed, so gen-12hp needs the subgroup-16 geometry (16x8 workgroup,
  // 16-deep K tile), not just fewer rows.
  return subgroup_size == kMatMulSubgroup16Size && architecture == gpu_arch::kGen12Hp;
}

int64_t MatMulSubgroup16ElementsPerThreadY(uint32_t m, uint32_t n, uint64_t batch_size,
                                           bool f32_accumulator, bool a_vec4) {
  int64_t rows = m <= 8 ? 1 : (m <= 16 ? 2 : (m <= 32 ? 4 : 8));
  // Eight rows of f32 accumulators plus scalar A values exceed the register budget and spill.
  if (f32_accumulator && !a_vec4) {
    rows = std::min<int64_t>(rows, 4);
  }
  // Taller tiles reuse each B element more, but launch fewer workgroups. Keep the most rows that still launch
  // kMinWorkgroups; f32 accumulators never drop below 4 rows and f16 below 2.
  const int64_t min_rows = std::min<int64_t>(rows, f32_accumulator ? 4 : 2);
  const uint64_t workgroups_x = CeilDiv(uint64_t{n}, uint64_t{kSubgroup16WorkGroupSizeX} * 4);
  for (; rows > min_rows; rows /= 2) {
    const uint64_t workgroups_xy =
        workgroups_x * CeilDiv(uint64_t{m}, uint64_t{kSubgroup16WorkGroupSizeY} * static_cast<uint64_t>(rows));
    // Written as a division so that a large batch cannot overflow the product.
    if (workgroups_xy >= kMinWorkgroups ||
        (workgroups_xy > 0 && batch_size >= CeilDiv(kMinWorkgroups, workgroups_xy))) {
      break;
    }
  }
  return rows;
}

Status MakeMatMulSubgroup16Source(ShaderHelper& shader,
                                  const InlinedVector<int64_t>& elements_per_thread,
                                  const ShaderIndicesHelper* batch_dims,
                                  bool is_vec4,
                                  bool a_vec4,
                                  bool use_f32_accumulation,
                                  float alpha,
                                  bool need_handle_matmul) {
  const int64_t elements_per_thread_x = elements_per_thread[0];
  const int64_t elements_per_thread_y = elements_per_thread[1];
  // vec4 A loads give each lane ceil(rows / 4) vec4 values, which needs rows <= 4 or a multiple of 4.
  ORT_RETURN_IF_NOT(elements_per_thread_x == 4 && elements_per_thread_y >= 1 &&
                        (elements_per_thread_y <= 4 || elements_per_thread_y % 4 == 0),
                    "Unsupported elements_per_thread for the subgroup MatMul: ", elements_per_thread_x, "x",
                    elements_per_thread_y);

  InitializeLogicalWorkgroupIDAndGlobalID(shader);
  if (batch_dims != nullptr) {
    shader.MainFunctionBody() << "  let batchIndices = " << batch_dims->OffsetToIndices("logical_workgroup_id.z")
                              << ";\n";
  }

  // A B tile row holds kSubgroup16WorkGroupSizeX vec4 values, or four times as many scalars.
  const int64_t b_col_loads = is_vec4 ? 1 : elements_per_thread_x;
  return WGSL_TEMPLATE_APPLY(shader, "vendor/intel/math/gemm_subgroup16.wgsl.template",
                             WGSL_TEMPLATE_PARAMETER(a_register_count,
                                                     a_vec4 ? std::max<int64_t>(1, elements_per_thread_y / 4)
                                                            : elements_per_thread_y),
                             WGSL_TEMPLATE_PARAMETER(a_vec4, a_vec4),
                             WGSL_TEMPLATE_PARAMETER(b_col_loads, b_col_loads),
                             WGSL_TEMPLATE_PARAMETER(b_columns, kSubgroup16WorkGroupSizeX * b_col_loads),
                             WGSL_TEMPLATE_PARAMETER(b_rows_per_invocation, kBRowsPerInvocation),
                             WGSL_TEMPLATE_PARAMETER(has_alpha, alpha != 1.0f),
                             WGSL_TEMPLATE_PARAMETER(has_batch_dims, batch_dims != nullptr),
                             WGSL_TEMPLATE_PARAMETER(is_vec4, is_vec4),
                             WGSL_TEMPLATE_PARAMETER(k_groups, a_vec4 ? kTileK / 4 : kTileK),
                             WGSL_TEMPLATE_PARAMETER(k_steps_per_group, a_vec4 ? 4 : 1),
                             WGSL_TEMPLATE_PARAMETER(need_handle_matmul, need_handle_matmul),
                             WGSL_TEMPLATE_PARAMETER(rows_per_invocation, elements_per_thread_y),
                             WGSL_TEMPLATE_PARAMETER(tile_k, kTileK),
                             WGSL_TEMPLATE_PARAMETER(use_f32_accumulation, use_f32_accumulation),
                             WGSL_TEMPLATE_PARAMETER(workgroup_cols, kSubgroup16WorkGroupSizeX),
                             WGSL_TEMPLATE_PARAMETER(workgroup_rows, kSubgroup16WorkGroupSizeY));
}

}  // namespace intel
}  // namespace webgpu
}  // namespace onnxruntime
