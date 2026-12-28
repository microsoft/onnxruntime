// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "core/providers/webgpu/math/subgroup_matrix_gemm.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <string_view>
#include <utility>

#include "core/common/narrow.h"
#include "core/providers/webgpu/compute_context.h"
#include "core/providers/webgpu/math/subgroup_matrix_config.h"
#include "core/providers/webgpu/math/subgroup_matrix_tiling.h"
#include "core/providers/webgpu/shader_helper.h"
#include "core/providers/webgpu/vendor/intel/math/subgroup_matrix_tiling_selector.h"

namespace onnxruntime {
namespace webgpu {

namespace {

// Subgroup-matrix Gemm implementation. Loads A and B directly from global memory
// (transposed operands via column-major loads), or stages them in shared memory
// when the tiling sets tile_k, and runs the cooperative subgroup-matrix kernel
// during Compute. Y = alpha * op(A) @ op(B) + beta * C.
// f16 only; anything the kernel cannot serve (odd load stride, non-f16, K not a
// multiple of the tile) falls back to the generic Gemm path. The per-problem
// output tiling is supplied by a vendor-specific selector kept internal to this
// impl (shared with the subgroup-matrix MatMul kernel).
class SubgroupMatrixGemmImpl final : public Gemm::GemmOptImpl {
 public:
  SubgroupMatrixGemmImpl(const Gemm& parent, SubgroupMatrixConfig config,
                         SubgroupMatrixTilingSelector tiling_selector,
                         SubgroupMatrixTilingSelector staged_tiling_selector)
      : Gemm::GemmOptImpl(parent),
        config_(config),
        tiling_selector_(std::move(tiling_selector)),
        staged_tiling_selector_(std::move(staged_tiling_selector)) {}

  Status Compute(ComputeContext& context, /*out*/ bool& handled) override {
    handled = false;

    const auto* a = context.Input<Tensor>(0);
    const auto* b = context.Input<Tensor>(1);
    if (a == nullptr || b == nullptr) {
      return Status::OK();
    }
    const auto& a_shape = a->Shape();
    const auto& b_shape = b->Shape();
    if (a_shape.NumDimensions() != 2 || b_shape.NumDimensions() != 2 ||
        !a->IsDataType<MLFloat16>() || !b->IsDataType<MLFloat16>()) {
      return Status::OK();
    }

    const bool trans_a = parent_.TransA();
    const bool trans_b = parent_.TransB();
    const uint32_t M = narrow<uint32_t>(trans_a ? a_shape[1] : a_shape[0]);
    const uint32_t K = narrow<uint32_t>(trans_a ? a_shape[0] : a_shape[1]);
    const uint32_t N = narrow<uint32_t>(trans_b ? b_shape[0] : b_shape[1]);
    if (M == 0 || N == 0 || K == 0) {
      return Status::OK();
    }

    // Even-stride constraint: Intel's f16 subgroupMatrixLoad reads the contiguous
    // (minor) dimension in 32-bit (2xf16) pairs, so the load row stride must be
    // even. The B row-major load (trans_b == false) strides by N; the A
    // column-major load (trans_a == true) strides by M. The other two cases
    // stride by K, which is already a multiple of the tile size. Fall back when
    // the relevant stride is odd.
    if ((!trans_b && (N % 2 != 0)) || (trans_a && (M % 2 != 0))) {
      return Status::OK();
    }

    const auto* c = context.Input<Tensor>(2);
    const float alpha = parent_.Alpha();
    const float beta = parent_.Beta();
    const bool has_c = c != nullptr && beta != 0.0f;

    // Encode C's broadcast to [M, N] as element strides (0 for a broadcast dim).
    // C is unidirectionally broadcastable to (M, N): its (optional) trailing two
    // dims must each be the matching output extent or 1; any leading dims must be 1.
    uint32_t c_stride_m = 0;
    uint32_t c_stride_n = 0;
    if (has_c) {
      if (!c->IsDataType<MLFloat16>()) {
        return Status::OK();
      }
      const auto& c_shape = c->Shape();
      const size_t c_rank = c_shape.NumDimensions();
      const int64_t rn = c_rank >= 1 ? c_shape[c_rank - 1] : 1;
      const int64_t rm = c_rank >= 2 ? c_shape[c_rank - 2] : 1;
      for (size_t i = 0; i + 2 < c_rank; ++i) {
        if (c_shape[i] != 1) {
          return Status::OK();
        }
      }
      if (!((rn == static_cast<int64_t>(N) || rn == 1) &&
            (rm == static_cast<int64_t>(M) || rm == 1))) {
        return Status::OK();
      }
      c_stride_n = (rn == static_cast<int64_t>(N)) ? 1u : 0u;
      c_stride_m = (rm == static_cast<int64_t>(M)) ? narrow<uint32_t>(rn) : 0u;
    }

    // Prefer a shared-memory staged tiling when the vendor offers one for this
    // problem and the kernel can run it here: IsStagedTilingSupported checks the
    // vec4 alignment of the operands, the subgroup-matrix K alignment and the
    // device limits. Otherwise the tile shape and split-K come from the
    // direct-load vendor selector, which also enforces the subgroup-matrix K
    // alignment (K % sg_mat_k == 0) and declines otherwise. Gemm is 2D (no
    // batch), so batch is fixed at 1; the direct kernel's shape matches
    // MatMul's, so the same selection and pretuned table apply.
    std::optional<SubgroupMatrixTiling> tiling;
    if (staged_tiling_selector_) {
      tiling = staged_tiling_selector_(context, M, N, K, /*batch=*/1);
      if (tiling && !IsStagedTilingSupported(context.DeviceLimits(), config_, *tiling, M, N, K, trans_a, trans_b)) {
        tiling.reset();
      }
    }
    if (!tiling) {
      tiling = tiling_selector_(context, M, N, K, /*batch=*/1);
      if (!tiling || tiling->tile_k != 0 || tiling->sg_grid_m != 1 || tiling->sg_grid_n != 1) {
        return Status::OK();
      }
      // The direct kernel keeps its operand loads in bounds by shifting a trailing
      // partial tile back, which is only possible when the tile fits within M and N.
      if (M < tiling->tile_m || N < tiling->tile_n) {
        return Status::OK();
      }
      // Direct-load subgroupMatrixLoad requires single-segment bindings. Declining falls back to the
      // generic kernel; for large-buffer perf, prefer the staged path (tile_k > 0) instead.
      const uint64_t max_binding_size = context.DeviceLimits().maxStorageBufferBindingSize;
      if (static_cast<uint64_t>(a->SizeInBytes()) > max_binding_size ||
          static_cast<uint64_t>(b->SizeInBytes()) > max_binding_size) {
        return Status::OK();
      }
    }

    TensorShape output_shape{{static_cast<int64_t>(M), static_cast<int64_t>(N)}};
    auto* output = context.Output(0, output_shape);
    if (output->Shape().Size() == 0) {
      handled = true;
      return Status::OK();
    }

    const auto& config = config_;
    const uint32_t tile_m = tiling->tile_m;
    const uint32_t tile_n = tiling->tile_n;
    const uint32_t split_k = tiling->split_k;
    const uint32_t sg_grid_m = tiling->sg_grid_m;
    const uint32_t sg_grid_n = tiling->sg_grid_n;
    const uint32_t tile_k = tiling->tile_k;
    const bool staged = tile_k > 0;
    ORT_ENFORCE(tile_m % (config.M * sg_grid_m) == 0 && tile_n % (config.N * sg_grid_n) == 0,
                "Tiling must be a multiple of the subgroup-matrix shape times the subgroup grid: ",
                tile_m, "x", tile_n, " vs ", config.M, "x", config.N, " on a ", sg_grid_m, "x", sg_grid_n,
                " grid");
    const uint32_t sg_mat_count_m = tile_m / (config.M * sg_grid_m);
    const uint32_t sg_mat_count_n = tile_n / (config.N * sg_grid_n);
    const uint32_t dispatch_x = (N + tile_n - 1) / tile_n;
    const uint32_t dispatch_y = (M + tile_m - 1) / tile_m;

    SubgroupMatrixGemmProgram program{has_c, trans_a, trans_b, config, sg_mat_count_m, sg_mat_count_n, split_k,
                                      sg_grid_m, sg_grid_n, tile_k};
    program.SetWorkgroupSize(config.subgroupSize * split_k * sg_grid_m * sg_grid_n);
    if (context.HasFeature(wgpu::FeatureName::SubgroupSizeControl)) {
      program.SetSubgroupSize(config.subgroupSize);
    }
    program.SetDispatchGroupSize(dispatch_x, dispatch_y, 1);
    program.CacheHint(has_c, trans_a, trans_b,
                      static_cast<uint32_t>(config.componentType),
                      static_cast<uint32_t>(config.resultComponentType),
                      config.M, config.N, config.K, config.subgroupSize,
                      sg_mat_count_m, sg_mat_count_n, split_k, sg_grid_m, sg_grid_n, tile_k)
        // Staged mode reads A and B as vec4 along their contiguous dimension.
        .AddInputs({{a, ProgramTensorMetadataDependency::TypeAndRank, staged ? 4 : 1},
                    {b, ProgramTensorMetadataDependency::TypeAndRank, staged ? 4 : 1}})
        .AddOutput({output, ProgramTensorMetadataDependency::Rank, output->Shape(), 1})
        .AddUniformVariables({{M}, {N}, {K}, {alpha}, {beta}, {c_stride_m}, {c_stride_n}});
    if (has_c) {
      program.AddInput({c, ProgramTensorMetadataDependency::None});
    }
    ORT_RETURN_IF_ERROR(context.RunProgram(program));

    handled = true;
    return Status::OK();
  }

 private:
  const SubgroupMatrixConfig config_;
  SubgroupMatrixTilingSelector tiling_selector_;
  // Optional: proposes a shared-memory staged tiling (tile_k > 0). An empty
  // selector, a nullopt result or an unsupported tiling uses tiling_selector_.
  SubgroupMatrixTilingSelector staged_tiling_selector_;
};

// A tiling with tile_k > 0 runs the shared-memory staged kernel, which has its own template
// (no split-K, a sg_grid_m x sg_grid_n subgroup grid); tile_k == 0 runs the direct-load kernel.
// input_c is only read when has_c.
Status GenerateShaderCode8x16x16(ShaderHelper& shader, const ShaderVariableHelper& input_a,
                                 const ShaderVariableHelper& input_b, const ShaderVariableHelper& input_c,
                                 const ShaderVariableHelper& output,
                                 bool has_c, bool trans_a, bool trans_b,
                                 uint32_t sg_mat_count_m, uint32_t sg_mat_count_n, uint32_t split_k,
                                 uint32_t sg_grid_m, uint32_t sg_grid_n, uint32_t tile_k) {
  if (tile_k > 0) {
    // The staged kernel reads its operands with getByOffset, so operands split across several
    // storage bindings (larger than maxStorageBufferBindingSize) are read from the right segment.
    return WGSL_TEMPLATE_APPLY(shader, "math/subgroup_matrix_gemm_staged_8x16x16.wgsl.template",
                               WGSL_TEMPLATE_PARAMETER(has_c, has_c),
                               WGSL_TEMPLATE_PARAMETER(sg_grid_m, sg_grid_m),
                               WGSL_TEMPLATE_PARAMETER(sg_grid_n, sg_grid_n),
                               WGSL_TEMPLATE_PARAMETER(sg_mat_count_m, sg_mat_count_m),
                               WGSL_TEMPLATE_PARAMETER(sg_mat_count_n, sg_mat_count_n),
                               WGSL_TEMPLATE_PARAMETER(sg_mat_k, 16),
                               WGSL_TEMPLATE_PARAMETER(sg_mat_m, 8),
                               WGSL_TEMPLATE_PARAMETER(sg_mat_n, 16),
                               WGSL_TEMPLATE_PARAMETER(tile_k, tile_k),
                               WGSL_TEMPLATE_PARAMETER(trans_a, trans_a),
                               WGSL_TEMPLATE_PARAMETER(trans_b, trans_b),
                               WGSL_TEMPLATE_VARIABLE(input_a, input_a),
                               WGSL_TEMPLATE_VARIABLE(input_b, input_b),
                               WGSL_TEMPLATE_VARIABLE(input_c, input_c),
                               WGSL_TEMPLATE_VARIABLE(output, output));
  }
  return WGSL_TEMPLATE_APPLY(shader, "math/subgroup_matrix_gemm_8x16x16.wgsl.template",
                             WGSL_TEMPLATE_PARAMETER(has_c, has_c),
                             WGSL_TEMPLATE_PARAMETER(sg_mat_count_m, sg_mat_count_m),
                             WGSL_TEMPLATE_PARAMETER(sg_mat_count_n, sg_mat_count_n),
                             WGSL_TEMPLATE_PARAMETER(sg_mat_k, 16),
                             WGSL_TEMPLATE_PARAMETER(sg_mat_m, 8),
                             WGSL_TEMPLATE_PARAMETER(sg_mat_n, 16),
                             WGSL_TEMPLATE_PARAMETER(split_k, split_k),
                             WGSL_TEMPLATE_PARAMETER(trans_a, trans_a),
                             WGSL_TEMPLATE_PARAMETER(trans_b, trans_b),
                             WGSL_TEMPLATE_VARIABLE(input_a, input_a),
                             WGSL_TEMPLATE_VARIABLE(input_b, input_b),
                             WGSL_TEMPLATE_VARIABLE(input_c, input_c),
                             WGSL_TEMPLATE_VARIABLE(output, output));
}

// Default tiling used on any vendor without a specialized policy: a fixed 32x32
// output tile with no split-K.
SubgroupMatrixTilingSelector MakeDefaultTilingSelector() {
  return [](const ComputeContext&, uint32_t /*M*/, uint32_t /*N*/,
            uint32_t /*K*/, uint32_t /*batch*/) -> std::optional<SubgroupMatrixTiling> {
    return SubgroupMatrixTiling{32, 32, 1};
  };
}

}  // namespace

Status SubgroupMatrixGemmProgram::GenerateShaderCode(ShaderHelper& shader) const {
  const auto& input_a = shader.AddInput("input_a", ShaderUsage::UseUniform);
  const auto& input_b = shader.AddInput("input_b", ShaderUsage::UseUniform);
  const ShaderVariableHelper* input_c = &input_a;
  if (has_c_) {
    input_c = &shader.AddInput("input_c", ShaderUsage::UseUniform);
  }
  const auto& output = shader.AddOutput("output", ShaderUsage::UseUniform | ShaderUsage::UseElementTypeAlias);

  if (config_.Is(8, 16, 16)) {
    return GenerateShaderCode8x16x16(shader, input_a, input_b, *input_c, output, has_c_, trans_a_, trans_b_,
                                     sg_mat_count_m_, sg_mat_count_n_, split_k_,
                                     sg_grid_m_, sg_grid_n_, tile_k_);
  }
  return Status(onnxruntime::common::ONNXRUNTIME, onnxruntime::common::NOT_IMPLEMENTED,
                "Unsupported subgroup matrix config dimensions.");
}

std::unique_ptr<Gemm::GemmOptImpl> CreateSubgroupMatrixGemmImpl(
    const Gemm& parent, const ComputeContextBase& context) {
  // Only run on devices that report the 8x16x16 F16 subgroup-matrix config this
  // kernel is implemented for and can provide its required subgroup size.
  constexpr auto kF16 = wgpu::SubgroupMatrixComponentType::F16;
  const auto config = SelectSubgroupMatrixConfig(context, {{kF16, kF16, 8, 16, 16, 32, false}});
  if (!config) {
    return nullptr;
  }
  // Intel GPUs use a tuned/heuristic tiling policy; every other vendor falls back
  // to a fixed default tiling.
  const bool is_intel = context.AdapterInfo().vendor == std::string_view{"intel"};
  SubgroupMatrixTilingSelector tiling_selector =
      is_intel ? intel::CreateSubgroupMatrixTilingSelector(context) : MakeDefaultTilingSelector();
  if (!tiling_selector) {
    return nullptr;
  }
  // Intel additionally stages large problems through shared memory.
  SubgroupMatrixTilingSelector staged_tiling_selector =
      is_intel ? intel::CreateSubgroupMatrixStagedTilingSelector(context) : nullptr;
  return std::make_unique<SubgroupMatrixGemmImpl>(parent, *config, std::move(tiling_selector),
                                                  std::move(staged_tiling_selector));
}

}  // namespace webgpu
}  // namespace onnxruntime
