// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string_view>

#include "core/providers/webgpu/compute_context.h"
#include "core/providers/webgpu/math/subgroup_matrix_tiling.h"
#include "core/providers/webgpu/vendor/intel/intel_device_info.h"
#include "core/providers/webgpu/vendor/intel/math/gemm_subgroup_utils.h"
#include "core/providers/webgpu/vendor/intel/math/subgroup_matrix_tiling_selector.h"

// Pretuned tile + split-K table baked into the build; consulted before the
// heuristic in SelectTiling.
#include "core/providers/webgpu/vendor/intel/math/subgroup_matrix_matmul_tuned.inc"

namespace onnxruntime {
namespace webgpu {
namespace intel {

namespace {

// Subgroup matrix configuration used by this implementation (Intel Xe2/Xe3, F16).
constexpr uint32_t kSubgroupMatrixM = 8;
constexpr uint32_t kSubgroupMatrixN = 16;
constexpr uint32_t kSubgroupMatrixK = 16;

constexpr uint32_t kTileMCandidates[] = {8, 16, 32, 64};
constexpr uint32_t kTileNCandidates[] = {16, 32, 64};
constexpr uint32_t kSplitKCandidates[] = {1, 2, 4, 8};
// Per-tile-row a_scratch footprint, in elements, beyond the output scratch tile:
// 0 for MatMul (no im2col A-tile staging); kSubgroupMatrixK for Conv (width of
// its im2col A-tile staging buffer).
constexpr uint32_t kMatMulAScratchCols = 0;
constexpr uint32_t kConvAScratchCols = kSubgroupMatrixK;

// Workgroup-memory footprint of a tiling, in f16 elements.
uint64_t ScratchElems(const SubgroupMatrixTiling& t, uint32_t a_scratch_cols) {
  return static_cast<uint64_t>(t.split_k) * t.tile_m * (t.tile_n + a_scratch_cols);
}

bool IsTilingValid(const SubgroupMatrixTiling& t, uint32_t K, uint32_t a_scratch_cols) {
  if (t.tile_m == 0 || t.tile_n == 0 ||
      t.tile_m % kSubgroupMatrixM != 0 || t.tile_n % kSubgroupMatrixN != 0) {
    return false;
  }
  const uint32_t k_blocks = K / kSubgroupMatrixK;
  if (t.split_k == 0 || t.split_k > k_blocks) {
    return false;
  }
  return ScratchElems(t, a_scratch_cols) <= kMaxScratchElems;
}

// Falls back to a conservative default when HwSubgroups doesn't recognize arch.
uint32_t EffectiveHwSubgroups(std::string_view arch) {
  const uint32_t hw = HwSubgroups(arch);
  return hw == 0 ? 256u : hw;
}

// Fallback MatMul tiling: picks the tile whose independent output-tile grid just
// fills the resident subgroups, then adds split-K up to 2x occupancy. Not shared
// with ConvHeuristicTiling: shrinking tile_n for occupancy is free for MatMul but
// not Conv (see that function's comment).
SubgroupMatrixTiling HeuristicTiling(std::string_view arch, uint32_t M, uint32_t N, uint32_t K, uint32_t batch) {
  const uint32_t hw = EffectiveHwSubgroups(arch);
  const uint32_t k_blocks = K / kSubgroupMatrixK;
  auto tile_count = [](uint32_t dim, uint32_t tile) { return (dim + tile - 1) / tile; };

  // Skip tiles larger than the dimension. Prefer the largest-area tile that
  // already fills the hardware on its own; else the one with the most tiles.
  uint32_t tile_m = kTileMCandidates[0];
  uint32_t tile_n = kTileNCandidates[0];
  uint32_t best_tiles = 0;  // most output tiles seen so far (used only while under-filling)
  uint32_t best_area = 0;   // tile_m * tile_n of the current pick (tie-breaker: larger reuse wins)
  bool filled = false;      // true once some tile reaches num_tiles >= hw (machine is filled)
  for (uint32_t tm : kTileMCandidates) {
    if (tm > M && tm != kTileMCandidates[0]) {
      continue;
    }
    for (uint32_t tn : kTileNCandidates) {
      if (tn > N && tn != kTileNCandidates[0]) {
        continue;
      }
      const uint32_t tiles = batch * tile_count(M, tm) * tile_count(N, tn);
      const uint32_t area = tm * tn;
      if (tiles >= hw) {
        // This tile fills the machine on its own. Among all such tiles, keep the
        // largest-area one (best operand reuse); this also supersedes any
        // under-filling pick made earlier.
        if (!filled || area > best_area) {
          filled = true;
          best_area = area;
          tile_m = tm;
          tile_n = tn;
        }
      } else if (!filled && (tiles > best_tiles || (tiles == best_tiles && area > best_area))) {
        // No tile has filled the machine yet: chase occupancy by maximizing the
        // number of independent tiles, breaking ties toward larger area.
        best_tiles = tiles;
        best_area = area;
        tile_m = tm;
        tile_n = tn;
      }
    }
  }

  // Add split-K only while the independent tiles under-fill the machine; cap the
  // total at 2x hardware and keep enough K work per subgroup and scratch budget.
  const uint32_t num_tiles = batch * tile_count(M, tile_m) * tile_count(N, tile_n);
  constexpr uint32_t kMinBlocksPerSplit = 2;
  uint32_t split_k = 1;
  for (uint32_t cand : kSplitKCandidates) {
    if (k_blocks >= cand * kMinBlocksPerSplit &&
        num_tiles * cand <= 2 * hw &&
        ScratchElems({tile_m, tile_n, cand}, kMatMulAScratchCols) <= kMaxScratchElems) {
      split_k = cand;
    }
  }
  return {tile_m, tile_n, split_k};
}

// Conv's sole tiling strategy (a per-architecture tuned tree used to exist but
// didn't generalize). Unlike HeuristicTiling, never shrinks tile_n for occupancy:
// the im2col A tile is re-gathered per N tile, so gather volume (M*N*K/tile_n)
// would multiply -- tile_n is fixed at the largest candidate that fits N instead,
// tile_m at the smallest. split-K likewise has no occupancy cap (it hides gather
// latency independent of occupancy): just the largest candidate with enough work
// per split and scratch headroom.
SubgroupMatrixTiling ConvHeuristicTiling(uint32_t N, uint32_t K) {
  const uint32_t k_blocks = K / kSubgroupMatrixK;

  uint32_t tile_n = kTileNCandidates[0];
  for (uint32_t tn : kTileNCandidates) {
    if (tn <= N) {
      tile_n = tn;
    }
  }
  const uint32_t tile_m = kTileMCandidates[0];

  constexpr uint32_t kMinBlocksPerSplit = 2;
  uint32_t split_k = 1;
  for (uint32_t cand : kSplitKCandidates) {
    if (k_blocks >= cand * kMinBlocksPerSplit &&
        ScratchElems({tile_m, tile_n, cand}, kConvAScratchCols) <= kMaxScratchElems) {
      split_k = cand;
    }
  }
  return {tile_m, tile_n, split_k};
}

// Caps tile_n at the largest multiple of kSubgroupMatrixN that fits in N.
// Correctness, not performance: the Conv kernel's unchecked B load shifts a
// trailing partial N tile back to N - tile_n, which needs tile_n <= N, and N
// itself need not be a multiple of kSubgroupMatrixN. Callers must have already
// rejected N < kSubgroupMatrixN.
void CapTileNToAlignedN(SubgroupMatrixTiling& t, uint32_t N) {
  const uint32_t max_tile_n = (N / kSubgroupMatrixN) * kSubgroupMatrixN;
  if (t.tile_n > max_tile_n) {
    t.tile_n = max_tile_n;
  }
}

// Looks up a pretuned tiling (subgroup_matrix_matmul_tuned.inc): match `arch`, map
// each dimension to the smallest grid value >= it. Nullopt if not covered.
std::optional<SubgroupMatrixTiling> LookupPretunedTiling(std::string_view arch, uint32_t M, uint32_t N, uint32_t K) {
  for (const auto& table : sgmm_tuned::kArchTables) {
    if (table.arch != arch) {
      continue;
    }
    auto bucket = [&table](uint32_t d) -> int {
      int last = 0;
      for (size_t i = 0; i < table.grid_count; ++i) {
        if (table.grid[i] >= d) {
          return static_cast<int>(i);
        }
        last = static_cast<int>(i);
      }
      return last;
    };
    const int mi = bucket(M);
    const int ni = bucket(N);
    const int ki = bucket(K);
    for (size_t i = 0; i < table.entry_count; ++i) {
      const auto& e = table.entries[i];
      if (e.mi == mi && e.ni == ni && e.ki == ki) {
        return SubgroupMatrixTiling{e.tile_m, e.tile_n, e.split_k};
      }
    }
    break;  // arch matched but no entry for this problem; fall through to heuristic
  }
  return std::nullopt;
}

// batch is a pure occupancy multiplier (one output-tile grid per z slice); retires
// split-K factors whose batch-scaled occupancy would exceed ~2x hardware.
// MatMul-only: Conv's tiling ignores occupancy and batch entirely.
void CapSplitKForBatch(SubgroupMatrixTiling& t, uint32_t M, uint32_t N, uint32_t batch, uint32_t hw) {
  auto tile_count = [](uint32_t dim, uint32_t tile) { return (dim + tile - 1) / tile; };
  const uint32_t eff_tiles = batch * tile_count(M, t.tile_m) * tile_count(N, t.tile_n);
  while (t.split_k > 1 && eff_tiles * t.split_k > 2 * hw) {
    t.split_k /= 2;
  }
}

// Uses the pretuned table entry when one exists and fits, else the heuristic.
SubgroupMatrixTiling SelectTiling(std::string_view arch, uint32_t M, uint32_t N, uint32_t K, uint32_t batch) {
  if (const auto tuned = LookupPretunedTiling(arch, M, N, K); tuned && IsTilingValid(*tuned, K, kMatMulAScratchCols)) {
    SubgroupMatrixTiling tiling = *tuned;
    // The table is tuned at batch 1, so only revisit split-K when batch > 1.
    if (batch > 1) {
      CapSplitKForBatch(tiling, M, N, batch, EffectiveHwSubgroups(arch));
    }
    return tiling;
  }
  return HeuristicTiling(arch, M, N, K, batch);
}

// Conv counterpart of SelectTiling: no pretuned table, always ConvHeuristicTiling.
SubgroupMatrixTiling SelectConvTiling(uint32_t N, uint32_t K) {
  SubgroupMatrixTiling tiling = ConvHeuristicTiling(N, K);
  CapTileNToAlignedN(tiling, N);
  return tiling;
}

}  // namespace

// Staged (shared-memory) tiling: a 4x4 grid of subgroups (512 invocations) whose
// global loads of each tile_k deep A and B slice are shared through workgroup
// memory, instead of every subgroup re-reading its operands as in the direct
// tiling. Two shapes, tuned on Xe3-LPG over M 77-8192, N 320-10240, K 320-5120:
//   wide: 64x128 output tile, 2x2 subgroup matrices per subgroup, tile_k 32,
//         once there are >= 256 such tiles;
//   base: 64x64 output tile, 2x1 subgroup matrices per subgroup, tile_k 64,
//         for smaller outputs.
// The direct tiling is kept for M < 64 (not measured; the tiles would be mostly
// padding), for N < 64 or K < 64 (e.g. pointwise Conv with few channels, where
// the zero-filled part of the staged tile and slice dominates), for 64x64 grids
// that cannot fill the GPU (16 subgroups per tile and no split-K, so the direct
// tiling's split-K keeps more subgroups busy) unless K is short (<= 256, little
// to split) and there are at least 8 tiles over at least two tile columns, and
// for long K (> 2048) when the 64x64 grid under-fills the GPU (< 48 workgroups,
// where direct split-K wins). Large long-K grids stay staged: over M 256-8192 it
// ran 1.1x-2.6x faster than direct, which won only a few M 4096 shapes by <= 1.2x.
// batch (independent tile grids, MatMul only) scales the tile counts.
// nullopt leaves the problem to the direct-load table/heuristic.
std::optional<SubgroupMatrixTiling> SelectStagedTiling(std::string_view arch, uint32_t M, uint32_t N, uint32_t K,
                                                       uint32_t batch) {
  // Only tuned on Xe3-LPG so far.
  if (arch != gpu_arch::kXe3Lpg || K % kSubgroupMatrixK != 0 || M < 64 || N < 64 || K < 64) {
    return std::nullopt;
  }
  auto tile_count = [](uint32_t dim, uint32_t tile) { return uint64_t{(dim + tile - 1) / tile}; };
  const uint64_t base_tiles = uint64_t{batch} * tile_count(M, 64) * tile_count(N, 64);
  if (base_tiles * 16 < EffectiveHwSubgroups(arch) && (K > 256 || base_tiles < 8 || tile_count(N, 64) < 2)) {
    return std::nullopt;
  }
  if (K > 2048 && base_tiles < 48) {
    return std::nullopt;
  }
  if (uint64_t{batch} * tile_count(M, 64) * tile_count(N, 128) >= 256) {
    return SubgroupMatrixTiling{64, 128, /*split_k=*/1, /*sg_grid_m=*/4, /*sg_grid_n=*/4, /*tile_k=*/32};
  }
  return SubgroupMatrixTiling{64, 64, /*split_k=*/1, /*sg_grid_m=*/4, /*sg_grid_n=*/4, /*tile_k=*/64};
}

// Conv staged tiling: 128x64 output tiles on an 8x2 grid of subgroups (512
// invocations, 2x2 subgroup matrices each) sharing each 32 deep im2col A slice
// and weight slice through workgroup memory. Tuned on Xe3-LPG against 64x64,
// 64x128 and 128x128 tiles and tile_k 16 / 64. Used only when its tile grid
// fills the GPU; below that the direct tiling's split-K keeps more subgroups
// busy. K < 64 would leave most of each 32 deep slice zero-filled and is left
// to the direct tiling too, as are outputs of fewer than kMinM rows per image: a
// big N or batch can still fill the GPU, but the 128 row M tile is then mostly
// zero padding and split-K is lost. Measured on Xe3-LPG, Conv is slower with
// staged at M <= 36 and faster from M = 49 (7x7).
std::optional<SubgroupMatrixTiling> SelectConvStagedTiling(std::string_view arch, uint32_t M, uint32_t N, uint32_t K,
                                                           uint32_t batch) {
  constexpr uint32_t kTileM = 128, kTileN = 64, kGridM = 8, kGridN = 2;
  constexpr uint32_t kMinM = 48;
  if (arch != gpu_arch::kXe3Lpg || M < kMinM || K % kSubgroupMatrixK != 0 || K < 64) {
    return std::nullopt;
  }
  auto tile_count = [](uint32_t dim, uint32_t tile) { return uint64_t{(dim + tile - 1) / tile}; };
  const uint64_t subgroups = uint64_t{batch} * tile_count(M, kTileM) * tile_count(N, kTileN) * kGridM * kGridN;
  if (subgroups < EffectiveHwSubgroups(arch)) {
    return std::nullopt;
  }
  return SubgroupMatrixTiling{kTileM, kTileN, /*split_k=*/1, kGridM, kGridN, /*tile_k=*/32};
}

SubgroupMatrixTilingSelector CreateSubgroupMatrixStagedTilingSelector(
    const ComputeContextBase& context) {
  if (context.AdapterInfo().vendor != std::string_view{"intel"}) {
    return nullptr;
  }
  return [](const ComputeContext& context, uint32_t M, uint32_t N,
            uint32_t K, uint32_t batch) -> std::optional<SubgroupMatrixTiling> {
    return SelectStagedTiling(std::string_view{context.AdapterInfo().architecture}, M, N, K, batch);
  };
}

SubgroupMatrixTilingSelector CreateSubgroupMatrixTilingSelector(
    const ComputeContextBase& context) {
  if (context.AdapterInfo().vendor != std::string_view{"intel"}) {
    return nullptr;
  }
  return [](const ComputeContext& context, uint32_t M, uint32_t N,
            uint32_t K, uint32_t batch) -> std::optional<SubgroupMatrixTiling> {
    // M/N partial tiles are handled by bounds-checked stores in the kernel.
    if (K % kSubgroupMatrixK != 0) {
      return std::nullopt;
    }
    const std::string_view arch = std::string_view{context.AdapterInfo().architecture};
    return SelectTiling(arch, M, N, K, batch);
  };
}

SubgroupMatrixTilingSelector CreateSubgroupMatrixConvTilingSelector(
    const ComputeContextBase& context) {
  if (context.AdapterInfo().vendor != std::string_view{"intel"}) {
    return nullptr;
  }
  return [](const ComputeContext& /*context*/, uint32_t /*M*/, uint32_t N,
            uint32_t K, uint32_t /*batch*/) -> std::optional<SubgroupMatrixTiling> {
    // N must hold at least one subgroup-matrix N block (CapTileNToAlignedN can't
    // help below that); must agree with CanApplySubgroupMatrixConv's own check.
    if (K % kSubgroupMatrixK != 0 || N < kSubgroupMatrixN) {
      return std::nullopt;
    }
    return SelectConvTiling(N, K);
  };
}

SubgroupMatrixTilingSelector CreateSubgroupMatrixConvStagedTilingSelector(
    const ComputeContextBase& context) {
  if (context.AdapterInfo().vendor != std::string_view{"intel"}) {
    return nullptr;
  }
  return [](const ComputeContext& context, uint32_t M, uint32_t N,
            uint32_t K, uint32_t batch) -> std::optional<SubgroupMatrixTiling> {
    return SelectConvStagedTiling(std::string_view{context.AdapterInfo().architecture}, M, N, K, batch);
  };
}

}  // namespace intel
}  // namespace webgpu
}  // namespace onnxruntime
