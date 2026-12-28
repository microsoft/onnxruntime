// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <string_view>

#include "core/providers/webgpu/math/matmul.h"
#include "core/providers/webgpu/math/subgroup_matrix_tiling.h"

namespace onnxruntime {
namespace webgpu {
namespace intel {

// MatMul selector's SLM budget, in f16 elements (16384 == 32 KB). Shared with the
// Conv kernel's own split-K safety clamp.
constexpr uint32_t kMaxScratchElems = 16384;

// Tile/split-K selector for the common subgroup-matrix kernel. Empty on non-Intel
// devices or ones lacking the 8x16x16 F16 config.
SubgroupMatrixTilingSelector CreateSubgroupMatrixTilingSelector(
    const ComputeContextBase& context);

// Shared-memory staged tiling (tile_k > 0) for kernels that support it (the
// subgroup-matrix Gemm and MatMul). Returns nullopt when the problem is better served by
// the direct-load tiling of CreateSubgroupMatrixTilingSelector. Empty on
// non-Intel devices.
SubgroupMatrixTilingSelector CreateSubgroupMatrixStagedTilingSelector(
    const ComputeContextBase& context);

// The policy behind that selector, keyed on the architecture string alone so it
// can be checked without a device. Returns a tile_k > 0 tiling for an M x N x K
// problem over batch independent tile grids, or nullopt where the direct tiling
// applies. The caller still checks the tiling with IsStagedTilingSupported.
std::optional<SubgroupMatrixTiling> SelectStagedTiling(std::string_view arch, uint32_t M, uint32_t N, uint32_t K,
                                                       uint32_t batch);

// Conv counterpart: Conv scratch budget (also stages the im2col A tile) and a
// Conv-only heuristic, no pretuned table.
SubgroupMatrixTilingSelector CreateSubgroupMatrixConvTilingSelector(
    const ComputeContextBase& context);

// Conv staged (shared-memory) tiling: proposes a tile_k > 0 tiling on the
// architectures it was tuned on, nullopt elsewhere (the direct Conv tiling applies).
SubgroupMatrixTilingSelector CreateSubgroupMatrixConvStagedTilingSelector(
    const ComputeContextBase& context);

// The policy behind that selector, keyed on the architecture string alone so it
// can be checked without a device. Returns a tile_k > 0 tiling for a Conv with the
// given implicit-GEMM shape (M = out_h * out_w, N = Cout, K = kh * kw * Cin), or
// nullopt where the direct tiling applies.
std::optional<SubgroupMatrixTiling> SelectConvStagedTiling(std::string_view arch, uint32_t M, uint32_t N, uint32_t K,
                                                           uint32_t batch);

}  // namespace intel
}  // namespace webgpu
}  // namespace onnxruntime
