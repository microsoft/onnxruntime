// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <algorithm>
#include <cstdint>
#include <functional>
#include <optional>

#include "core/providers/webgpu/math/subgroup_matrix_config.h"
#include "core/providers/webgpu/webgpu_external_header.h"

namespace onnxruntime {
namespace webgpu {

class ComputeContext;

// Per-workgroup output tiling for one MatMul problem: the tile shape and split-K
// factor chosen by a vendor-specific policy. The subgroup-matrix shape itself is
// separate from this selection.
struct SubgroupMatrixTiling {
  uint32_t tile_m;   // output rows per workgroup
  uint32_t tile_n;   // output cols per workgroup
  uint32_t split_k;  // subgroups cooperating along K (1 = no split)

  uint32_t sg_grid_m = 1;  // subgroups splitting the tile along M
  uint32_t sg_grid_n = 1;  // subgroups splitting the tile along N
  uint32_t tile_k = 0;     // K depth staged in shared memory per step (0 loads A and B directly)
};

// Vendor-supplied callback that selects the output tiling for a given problem.
// batch is the number of z-dispatched slices (1 for a shared 2D weight), used by
// the policy to scale occupancy. Returning nullopt declines the problem, so
// MatMul falls back to another compute path. An empty selector likewise yields
// no implementation.
using SubgroupMatrixTilingSelector =
    std::function<std::optional<SubgroupMatrixTiling>(const ComputeContext& context,
                                                      uint32_t M, uint32_t N, uint32_t K, uint32_t batch)>;

// Workgroup memory, in f16 elements, that the shared-memory staged kernels (tile_k > 0) declare as
// `scratch`: the padded A and B slices during the K loop, then the output tile. Each staged row is
// padded by 8 elements (16 bytes) to spread shared-memory banks. trans_a / trans_b (Gemm only) keep
// the operand in its stored layout, A as [K, M] and B as [N, K], instead of [M, K] and [K, N].
//
// Keep this in sync with the `scratch` declaration of subgroup_matrix_matmul.wgsl.template and
// subgroup_matrix_gemm_staged_8x16x16.wgsl.template. If the host admits a tiling that needs more than the device
// limit, the pipeline fails to compile instead of the problem falling back to another path.
inline uint64_t StagedScratchElems(const SubgroupMatrixTiling& tiling, bool trans_a = false, bool trans_b = false) {
  const uint64_t elems_a = trans_a ? uint64_t{tiling.tile_k} * (tiling.tile_m + 8)
                                   : uint64_t{tiling.tile_m} * (tiling.tile_k + 8);
  const uint64_t elems_b = trans_b ? uint64_t{tiling.tile_n} * (tiling.tile_k + 8)
                                   : uint64_t{tiling.tile_k} * (tiling.tile_n + 8);
  return std::max(elems_a + elems_b, uint64_t{tiling.tile_m} * tiling.tile_n);
}

// Whether the shared-memory staged kernels (the subgroup-matrix MatMul and Gemm templates when
// tile_k > 0) can run `tiling` for an M x N x K problem on a device with `limits`. trans_a is set when A
// is stored [K, M] and trans_b when B is stored [N, K] (Gemm only; MatMul operands are [M, K] x [K, N]).
//   - Tiling: split_k is 1, tile_k is a whole number of sg_mat_k blocks, tile_m and tile_n are non-zero
//     and split evenly over the subgroup grid, and each subgroup owns between 1x1 and 2x2 subgroup matrices.
//   - Problem: K is a whole number of sg_mat_k blocks and the contiguous dimension of A (K, or M when
//     trans_a) and of B (N, or K when trans_b) is a multiple of 4, because slices are staged as vec4.
//   - Device: the workgroup size and StagedScratchElems() fit the device limits.
inline bool IsStagedTilingSupported(const wgpu::Limits& limits, const SubgroupMatrixConfig& config,
                                    const SubgroupMatrixTiling& tiling, uint32_t M, uint32_t N, uint32_t K,
                                    bool trans_a = false, bool trans_b = false) {
  const uint32_t cell_m = config.M * tiling.sg_grid_m;
  const uint32_t cell_n = config.N * tiling.sg_grid_n;
  // A zero tile_m / tile_n passes the divisibility checks but leaves the subgroups no matrices to own.
  if (config.K == 0 || cell_m == 0 || cell_n == 0 || tiling.split_k != 1 || tiling.tile_k == 0 ||
      tiling.tile_m == 0 || tiling.tile_n == 0 ||
      tiling.tile_k % config.K != 0 || tiling.tile_m % cell_m != 0 || tiling.tile_n % cell_n != 0 ||
      tiling.tile_m / cell_m > 2 || tiling.tile_n / cell_n > 2) {
    return false;
  }
  if (K % config.K != 0 || (trans_a ? M : K) % 4 != 0 || (trans_b ? K : N) % 4 != 0) {
    return false;
  }
  const uint64_t threads = uint64_t{config.subgroupSize} * tiling.sg_grid_m * tiling.sg_grid_n;
  const uint64_t scratch_bytes = sizeof(uint16_t) * StagedScratchElems(tiling, trans_a, trans_b);
  return threads <= limits.maxComputeInvocationsPerWorkgroup && threads <= limits.maxComputeWorkgroupSizeX &&
         scratch_bytes <= limits.maxComputeWorkgroupStorageSize;
}

}  // namespace webgpu
}  // namespace onnxruntime
