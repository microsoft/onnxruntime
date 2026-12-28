// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <string_view>
#include <utility>
#include <vector>

#include "core/common/narrow.h"
#include "core/providers/webgpu/compute_context.h"
#include "core/providers/webgpu/math/subgroup_matrix_config.h"
#include "core/providers/webgpu/math/subgroup_matrix_pad_b.h"
#include "core/providers/webgpu/nn/conv.h"
#include "core/providers/webgpu/nn/subgroup_matrix_conv.h"
#include "core/providers/webgpu/shader_helper.h"
#include "core/providers/webgpu/webgpu_supported_types.h"
#include "core/providers/webgpu/vendor/intel/math/subgroup_matrix_tiling_selector.h"

namespace onnxruntime {
namespace webgpu {

namespace {

// Workgroup size is kSubgroupMatrixSubgroupSize * split_k * sg_grid_m * sg_grid_n
// (sg_grid is 1x1 in direct mode, so split_k subgroups).
constexpr uint32_t kSubgroupMatrixSubgroupSize = 32;

// Max sg_mat_c<mi>_<ni> per subgroup the direct WGSL template unrolls (mi < 8, ni < 4);
// a larger tiling would be accepted by the selector but silently mis-computed. The
// staged template unrolls at most 2x2, enforced by IsConvStagedTilingSupported.
constexpr uint32_t kMaxSgMatCountM = 8;
constexpr uint32_t kMaxSgMatCountN = 4;

// Device config for one of the F16 subgroup-matrix shapes this kernel implements,
// or nullopt if unsupported. Single source of truth for eligibility.
std::optional<SubgroupMatrixConfig> SelectSubgroupMatrixConvConfig(
    const SubgroupMatrixConvCapabilities& capabilities) {
  if (!capabilities.has_subgroup_matrix_feature) {
    return std::nullopt;
  }
  constexpr auto kF16 = wgpu::SubgroupMatrixComponentType::F16;
  const auto config = detail::SelectSubgroupMatrixConfigFromAdapterConfigs(
      capabilities.configs, capabilities.subgroup_min_size, capabilities.subgroup_max_size,
      capabilities.has_subgroup_size_control,
      {{kF16, kF16, 8, 16, 16, 32, false}, {kF16, kF16, 16, 16, 16, 32, false}});
  if (!config || !(config->Is(8, 16, 16) || config->Is(16, 16, 16))) {
    return std::nullopt;
  }
  return config;
}

std::optional<SubgroupMatrixConfig> GetSupportedConfig(const ComputeContextBase& context) {
  const auto& adapter_info = context.AdapterInfo();
  const auto& adapter_configs = context.SubgroupMatrixConfigs();
  const SubgroupMatrixConvCapabilities capabilities{
      std::string_view{adapter_info.vendor},
      adapter_info.subgroupMinSize,
      adapter_info.subgroupMaxSize,
      context.HasFeature(wgpu::FeatureName::ChromiumExperimentalSubgroupMatrix),
      context.HasFeature(wgpu::FeatureName::SubgroupSizeControl),
      {adapter_configs.configs, adapter_configs.configCount},
  };
  return SelectSubgroupMatrixConvConfig(capabilities);
}

// Generic direct-mode tiling for vendors without a tuned policy (Intel keeps its
// selector): smallest tile_m matching the subgroup matrix shape, largest tile_n that
// fits Cout, split-K bounded by scratch budget and workgroup limits.
SubgroupMatrixTilingSelector MakeGenericSubgroupMatrixConvTilingSelector(SubgroupMatrixConfig config) {
  return [config](const ComputeContext& context, uint32_t /*M*/, uint32_t N,
                  uint32_t K, uint32_t /*batch*/) -> std::optional<SubgroupMatrixTiling> {
    SubgroupMatrixTiling tiling{};
    if (!SelectGenericSubgroupMatrixConvTiling(context.DeviceLimits(), config, N, K, tiling)) {
      return std::nullopt;
    }
    return tiling;
  };
}

}  // namespace

// Kernel limits of the staged mode (8x16x16 config, 32-lane subgroups): split_k 1,
// at most 2x2 subgroup matrices per subgroup, tile_k a multiple of sg_mat_k that
// spreads its vec4 columns evenly over the workgroup, and the workgroup size and
// shared memory (the template's scratch) within the device limits.
bool IsConvStagedTilingSupported(const wgpu::Limits& limits, const SubgroupMatrixTiling& t, bool b_is_hwio) {
  constexpr uint32_t kM = 8, kN = 16, kK = 16;
  const uint32_t cell_m = kM * t.sg_grid_m;
  const uint32_t cell_n = kN * t.sg_grid_n;
  if (t.split_k != 1 || t.tile_k == 0 || t.tile_k % kK != 0 || cell_m == 0 || cell_n == 0 ||
      t.tile_m == 0 || t.tile_n == 0 || t.tile_m % cell_m != 0 || t.tile_n % cell_n != 0 ||
      t.tile_m / cell_m > 2 || t.tile_n / cell_n > 2) {
    return false;
  }
  const uint64_t threads = uint64_t{kSubgroupMatrixSubgroupSize} * t.sg_grid_m * t.sg_grid_n;
  if (threads % (t.tile_k / 4) != 0) {
    return false;
  }
  const uint64_t elems_a = uint64_t{t.tile_m} * (t.tile_k + 8);
  const uint64_t elems_b = b_is_hwio ? uint64_t{t.tile_k} * (t.tile_n + 8) : uint64_t{t.tile_n} * (t.tile_k + 8);
  const uint64_t scratch_bytes = sizeof(uint16_t) * std::max(elems_a + elems_b, uint64_t{t.tile_m} * t.tile_n);
  return threads <= limits.maxComputeInvocationsPerWorkgroup && threads <= limits.maxComputeWorkgroupSizeX &&
         scratch_bytes <= limits.maxComputeWorkgroupStorageSize;
}

namespace {

// tile_k > 0 selects the staged template, which stages A and B in workgroup memory and
// takes the subgroup grid; otherwise the direct template loads them from global memory.
Status GenerateShaderCodeSubgroupMatrix(ShaderHelper& shader, const ShaderVariableHelper& input_src,
                                        const ShaderVariableHelper& input_b,
                                        const SubgroupMatrixConfig& config,
                                        uint32_t sg_mat_count_m, uint32_t sg_mat_count_n,
                                        uint32_t split_k, uint32_t vec_size, bool b_is_hwio,
                                        uint32_t sg_grid_m, uint32_t sg_grid_n, uint32_t tile_k) {
  if (tile_k > 0) {
    ORT_ENFORCE(config.Is(8, 16, 16), "The staged template only implements the 8x16x16 config.");
    return WGSL_TEMPLATE_APPLY(shader, "nn/subgroup_matrix_conv_staged_8x16x16.wgsl.template",
                               WGSL_TEMPLATE_PARAMETER(b_is_hwio, b_is_hwio),
                               WGSL_TEMPLATE_PARAMETER(sg_grid_m, sg_grid_m),
                               WGSL_TEMPLATE_PARAMETER(sg_grid_n, sg_grid_n),
                               WGSL_TEMPLATE_PARAMETER(sg_mat_count_m, sg_mat_count_m),
                               WGSL_TEMPLATE_PARAMETER(sg_mat_count_n, sg_mat_count_n),
                               WGSL_TEMPLATE_PARAMETER(sg_mat_k, config.K),
                               WGSL_TEMPLATE_PARAMETER(sg_mat_m, config.M),
                               WGSL_TEMPLATE_PARAMETER(sg_mat_n, config.N),
                               WGSL_TEMPLATE_PARAMETER(tile_k, tile_k),
                               WGSL_TEMPLATE_VARIABLE(input_b, input_b),
                               WGSL_TEMPLATE_VARIABLE(input_src, input_src));
  }
  ORT_ENFORCE(sg_grid_m == 1 && sg_grid_n == 1, "The direct template runs one subgroup grid cell, got ",
              sg_grid_m, "x", sg_grid_n);
  return WGSL_TEMPLATE_APPLY(shader, "nn/subgroup_matrix_conv_8x16x16.wgsl.template",
                             WGSL_TEMPLATE_PARAMETER(b_is_hwio, b_is_hwio),
                             WGSL_TEMPLATE_PARAMETER(sg_mat_count_m, sg_mat_count_m),
                             WGSL_TEMPLATE_PARAMETER(sg_mat_count_n, sg_mat_count_n),
                             WGSL_TEMPLATE_PARAMETER(sg_mat_k, config.K),
                             WGSL_TEMPLATE_PARAMETER(sg_mat_m, config.M),
                             WGSL_TEMPLATE_PARAMETER(sg_mat_n, config.N),
                             WGSL_TEMPLATE_PARAMETER(split_k, split_k),
                             WGSL_TEMPLATE_PARAMETER(vec_size, vec_size),
                             WGSL_TEMPLATE_VARIABLE(input_b, input_b),
                             WGSL_TEMPLATE_VARIABLE(input_src, input_src));
}

// Computes a channels-last 2D convolution as an implicit GEMM via
// subgroupMatrixMultiplyAccumulate (8x16x16 and 16x16x16). Runs its own Conv shape
// inference, since Compute runs before auto_pad/output are resolved.
template <bool is_channels_last, bool is_fused>
class SubgroupMatrixConvImpl final : public Conv<is_channels_last, is_fused>::ConvOptImpl {
  using ConvT = Conv<is_channels_last, is_fused>;
  using Base = typename ConvT::ConvOptImpl;

 public:
  SubgroupMatrixConvImpl(const ConvT& parent, SubgroupMatrixConfig config,
                         SubgroupMatrixTilingSelector tiling_selector,
                         SubgroupMatrixTilingSelector staged_tiling_selector)
      : Base(parent),
        config_(config),
        tiling_selector_(std::move(tiling_selector)),
        staged_tiling_selector_(std::move(staged_tiling_selector)) {}

  Status Compute(ComputeContext& context, /*out*/ bool& handled) override {
    handled = false;

    const ConvT& parent = this->parent_;
    const ConvAttributes& conv_attrs = parent.ConvAttrs();
    const Activation& activation = parent.ConvActivation();

    // Accept whatever layout PrePackInternal left the weight in (OIHW, or OHWI/HWIO
    // shared with another path) and recover the logical OIHW shape from it.
    const KernelLayout kernel_layout = parent.GetKernelLayout();
    const Tensor* weight = parent.PrepackedKernel() != nullptr ? parent.PrepackedKernel() : context.Input<Tensor>(1);
    const auto* input = context.Input<Tensor>(0);
    if (input == nullptr || weight == nullptr) {
      return Status::OK();
    }
    TensorShape weight_shape = weight->Shape();
    switch (kernel_layout) {
      case KernelLayout::OIHW:
        break;
      case KernelLayout::HWIO:
        weight_shape = TensorShape(
            TensorShapeVector{weight_shape[3], weight_shape[2], weight_shape[0], weight_shape[1]});
        break;
      case KernelLayout::OHWI:
        weight_shape = TensorShape(
            TensorShapeVector{weight_shape[0], weight_shape[3], weight_shape[1], weight_shape[2]});
        break;
    }
    if (!CanApplySubgroupMatrixConv(context, is_channels_last, weight_shape,
                                    narrow<uint32_t>(conv_attrs.group), weight->DataType())) {
      return Status::OK();
    }

    // Only a rank-4 NHWC activation is served (reshaped Conv1D's 1xW kernel is
    // already rejected by CanApplySubgroupMatrixConv).
    const TensorShape& input_shape = input->Shape();  // NHWC: [batch, input_h, input_w, Cin]
    if (input_shape.NumDimensions() != 4) {
      return Status::OK();
    }
    std::vector<uint32_t> pads;
    std::vector<uint32_t> strides;
    std::vector<uint32_t> dilations;
    TensorShape output_shape;  // NHWC: [batch, out_h, out_w, Cout]
    ORT_RETURN_IF_ERROR(ComputeConvGeometry(conv_attrs, input_shape, weight_shape, is_channels_last,
                                            pads, strides, dilations, output_shape));
    if (dilations.size() < 2 || pads.size() < 2 || strides.size() < 2) {
      return Status::OK();
    }

    const uint32_t batch = narrow<uint32_t>(input_shape[0]);
    const uint32_t input_h = narrow<uint32_t>(input_shape[1]);
    const uint32_t input_w = narrow<uint32_t>(input_shape[2]);
    const uint32_t cin = narrow<uint32_t>(weight_shape[1]);
    const uint32_t kernel_h = narrow<uint32_t>(weight_shape[2]);
    const uint32_t kernel_w = narrow<uint32_t>(weight_shape[3]);
    const uint32_t output_h = narrow<uint32_t>(output_shape[1]);
    const uint32_t output_w = narrow<uint32_t>(output_shape[2]);

    const uint32_t M = output_h * output_w;                // output pixels per batch slice
    const uint32_t K = kernel_h * kernel_w * cin;          // contraction dim
    const uint32_t N = narrow<uint32_t>(weight_shape[0]);  // Cout

    // Empty batch/M/N (ONNX permits zero-length dims): let the generic Conv paths
    // handle it instead of dispatching a zero-workgroup kernel.
    if (batch == 0 || M == 0 || N == 0) {
      return Status::OK();
    }

    // Prefer a shared-memory staged tiling when the vendor offers one and the
    // operands meet its vec4 alignment: Cin for the im2col gather, and N for an
    // HWIO weight (OHWI's contiguous K is already a multiple of 16).
    const bool b_hwio_layout = kernel_layout == KernelLayout::HWIO;
    std::optional<SubgroupMatrixTiling> tiling;
    if (staged_tiling_selector_ && config_.Is(8, 16, 16) && cin % 4 == 0 &&
        (!b_hwio_layout || N % 4 == 0)) {
      tiling = staged_tiling_selector_(context, M, N, K, batch);
      if (tiling && !IsConvStagedTilingSupported(context.DeviceLimits(), *tiling, b_hwio_layout)) {
        LOGS_DEFAULT(VERBOSE) << "SubgroupMatrixConv staged tiling dropped, using the direct tiling: tile="
                              << tiling->tile_m << "x" << tiling->tile_n << " tile_k=" << tiling->tile_k
                              << " sg_grid=" << tiling->sg_grid_m << "x" << tiling->sg_grid_n
                              << " split_k=" << tiling->split_k << " exceeds the kernel or device limits"
                              << " (maxComputeInvocationsPerWorkgroup="
                              << context.DeviceLimits().maxComputeInvocationsPerWorkgroup
                              << ", maxComputeWorkgroupStorageSize="
                              << context.DeviceLimits().maxComputeWorkgroupStorageSize << ").";
        tiling.reset();
      }
    }
    if (!tiling) {
      tiling = tiling_selector_(context, M, N, K, batch);
      if (!tiling || tiling->tile_k != 0) {
        return Status::OK();
      }
      // CapTileNToAlignedN already guarantees tile_n <= N; mirrored here as the last
      // possible decline point before output allocation/weight transpose commit below.
      if (N < tiling->tile_n) {
        return Status::OK();
      }
    }
    const bool staged = tiling->tile_k > 0;

    // HWIO's row-major B has row stride N, with no alignment guarantee (unlike OHWI's
    // stride K, always a multiple of 16); an unaligned N breaks the subgroup-matrix load's
    // row-start alignment. 16x16x16 needs 16-byte (8-element) alignment for cooperative
    // matrix loads on Vulkan. A constant weight can pad N up to N_b and cache the
    // result; a non-constant one can't be cached, so decline instead.
    const uint32_t hwio_n_align = config_.Is(16, 16, 16) ? 8u : 2u;
    const bool needs_padded_b = kernel_layout == KernelLayout::HWIO && N % hwio_n_align != 0;
    if (needs_padded_b && !parent.IsWeightConstant()) {
      return Status::OK();
    }
    if (needs_padded_b && N > std::numeric_limits<uint32_t>::max() - hwio_n_align) {
      return Status::OK();
    }
    const uint32_t n_b = needs_padded_b ? ((N / hwio_n_align) + 1) * hwio_n_align : N;

    // subgroupMatrixLoad addresses the weight as a single binding; a weight past
    // maxStorageBufferBindingSize gets split by ProgramManager, which this offset
    // arithmetic doesn't know about. Checked against the bound size (K x N_b).
    const uint64_t max_weight_elems = context.DeviceLimits().maxStorageBufferBindingSize / sizeof(MLFloat16);
    if (static_cast<uint64_t>(K) * n_b > max_weight_elems) {
      LOGS_DEFAULT(VERBOSE) << "SubgroupMatrixConv declined: weight exceeds maxStorageBufferBindingSize (K=" << K
                            << " N_b=" << n_b << ", limit_elems=" << max_weight_elems << ").";
      return Status::OK();
    }

    Tensor* output = context.Output(0, output_shape);

    // B operand: OHWI or HWIO (see b_is_hwio and the WGSL template). An already
    // prepacked weight is used as-is (padded to n_b first if its N is unaligned);
    // otherwise this transposes to OHWI itself, caching the result for constant
    // weights.
    Tensor run_local_ohwi_weight;
    const Tensor* b_weight = nullptr;
    bool b_is_hwio = false;
    if (parent.PrepackedKernel() != nullptr) {
      b_weight = parent.PrepackedKernel();
      b_is_hwio = (kernel_layout == KernelLayout::HWIO);
      if (needs_padded_b) {
        ORT_RETURN_IF_ERROR(EnsurePaddedWeight(context, *b_weight, N, n_b));
        b_weight = padded_b_weight_.get();
      }
    } else if (parent.IsWeightConstant()) {
      ORT_RETURN_IF_ERROR(EnsureTransposedKernel(context, weight, weight_shape));
      b_weight = cached_ohwi_weight_.get();
    } else {
      ORT_RETURN_IF_ERROR(
          TransposeKernel(context, weight, weight_shape, &run_local_ohwi_weight, {0, 2, 3, 1}));
      b_weight = &run_local_ohwi_weight;
    }

    const auto& config = config_;
    const uint32_t tile_m = tiling->tile_m;
    const uint32_t tile_n = tiling->tile_n;
    const uint32_t sg_grid_m = tiling->sg_grid_m;
    const uint32_t sg_grid_n = tiling->sg_grid_n;
    const uint32_t tile_k = tiling->tile_k;
    ORT_ENFORCE(tile_m % (config.M * sg_grid_m) == 0 && tile_n % (config.N * sg_grid_n) == 0,
                "Tiling must be a multiple of the subgroup-matrix shape times the subgroup grid: ",
                tile_m, "x", tile_n, " vs ", config.M, "x", config.N, " on a ", sg_grid_m, "x", sg_grid_n,
                " grid");
    const uint32_t sg_mat_count_m = tile_m / (config.M * sg_grid_m);
    const uint32_t sg_mat_count_n = tile_n / (config.N * sg_grid_n);
    ORT_ENFORCE(sg_mat_count_m <= kMaxSgMatCountM && sg_mat_count_n <= kMaxSgMatCountN,
                "Tiling exceeds the subgroup-matrix counts the kernel unrolls: ",
                tile_m, "x", tile_n, " spans ", sg_mat_count_m, "x", sg_mat_count_n,
                " subgroup matrices, at most ", kMaxSgMatCountM, "x", kMaxSgMatCountN);

    const uint32_t dispatch_x = (N + tile_n - 1) / tile_n;
    const uint32_t dispatch_y = (M + tile_m - 1) / tile_m;

    // Vectorize the im2col gather along cin (contiguous in NHWC).
    const uint32_t vec_size = cin % 4 == 0 ? 4 : (cin % 2 == 0 ? 2 : 1);

    // The staged shader gathers A as vec4 and sizes its B slice for b_is_hwio. Both
    // follow from the gate above today; assert them so a later change to that gate,
    // to vec_size, or to how b_is_hwio is derived can't silently mis-bind the buffers.
    ORT_ENFORCE(!staged || vec_size == 4, "Staged mode needs a vec4 im2col gather, got vec_size=", vec_size);
    ORT_ENFORCE(!staged || b_is_hwio == b_hwio_layout,
                "Staged mode sized its shared memory for the ", b_hwio_layout ? "HWIO" : "OHWI",
                " weight layout, but the shader would read the other one.");

    const Tensor* bias = context.InputCount() > 2 ? context.Input<Tensor>(2) : nullptr;
    const bool has_bias = bias != nullptr;
    const uint32_t split_k = tiling->split_k;
    SubgroupMatrixConvProgram program{has_bias, config, sg_mat_count_m, sg_mat_count_n, split_k, vec_size,
                                      b_is_hwio, sg_grid_m, sg_grid_n, tile_k, activation};
    program.SetWorkgroupSize(kSubgroupMatrixSubgroupSize * split_k * sg_grid_m * sg_grid_n);
    if (context.HasFeature(wgpu::FeatureName::SubgroupSizeControl)) {
      program.SetSubgroupSize(kSubgroupMatrixSubgroupSize);
    }
    program.SetDispatchGroupSize(dispatch_x, dispatch_y, batch);
    program.CacheHint(has_bias, static_cast<uint32_t>(config.componentType),
                      static_cast<uint32_t>(config.resultComponentType),
                      config.M, config.N, config.K, config.subgroupSize,
                      sg_mat_count_m, sg_mat_count_n, split_k, vec_size, b_is_hwio,
                      sg_grid_m, sg_grid_n, tile_k, activation.CacheKey())
        // Staged mode reads B as vec4 along its contiguous dimension.
        .AddInputs({{input, ProgramTensorMetadataDependency::TypeAndRank, static_cast<int>(vec_size)},
                    {b_weight, ProgramTensorMetadataDependency::TypeAndRank, staged ? 4 : 1}})
        .AddOutput({output, ProgramTensorMetadataDependency::Rank, output_shape, 1})
        .AddUniformVariables({{M},
                              {N},
                              {n_b},
                              {K},
                              {dispatch_x},
                              {batch},
                              {input_h},
                              {input_w},
                              {cin},
                              {kernel_h},
                              {kernel_w},
                              {output_w},
                              {dilations},
                              {pads},
                              {strides}});
    // Activation uniforms must remain last because definitions and values are matched by index.
    AppendActivationUniformsData(activation, program);
    if (has_bias) {
      program.AddInput({bias, ProgramTensorMetadataDependency::None});
    }
    LOGS_DEFAULT(VERBOSE) << "SubgroupMatrixConv dispatching: M=" << M << " N=" << N << " N_b=" << n_b
                          << " K=" << K << " batch=" << batch << " tile_m=" << tile_m << " tile_n=" << tile_n
                          << " split_k=" << split_k << " sg_grid=" << sg_grid_m << "x" << sg_grid_n
                          << " tile_k=" << tile_k << " vec_size=" << vec_size << ".";
    ORT_RETURN_IF_ERROR(context.RunProgram(program));

    handled = true;
    return Status::OK();
  }

 private:
  // Builds the OIHW -> OHWI transpose on first use and caches it; call_once guards
  // against concurrent Compute calls on the same (shared) impl.
  Status EnsureTransposedKernel(ComputeContext& context, const Tensor* weight,
                                const TensorShape& weight_shape) const {
    std::call_once(transpose_once_, [&]() {
      auto transposed = std::make_unique<Tensor>();
      if (TransposeKernel(context, weight, weight_shape, transposed.get(), {0, 2, 3, 1}).IsOK()) {
        cached_ohwi_weight_ = std::move(transposed);
      }
    });
    return cached_ohwi_weight_ ? Status::OK()
                               : ORT_MAKE_STATUS(ONNXRUNTIME, FAIL,
                                                 "Failed to transpose the subgroup-matrix Conv weight to OHWI.");
  }

  // Pads a prepacked HWIO weight's unaligned N up to n_b on first use and caches it;
  // only reached for a constant weight (see needs_padded_b above).
  Status EnsurePaddedWeight(ComputeContext& context, const Tensor& b_weight, uint32_t N, uint32_t n_b) const {
    std::call_once(pad_once_, [&]() {
      std::unique_ptr<Tensor> padded;
      if (PadSubgroupMatrixWeightColumns(context, b_weight, b_weight.Shape(), N, n_b, padded).IsOK()) {
        padded_b_weight_ = std::move(padded);
      }
    });
    return padded_b_weight_ ? Status::OK()
                            : ORT_MAKE_STATUS(ONNXRUNTIME, FAIL,
                                              "Failed to pad the subgroup-matrix Conv weight.");
  }

  const SubgroupMatrixConfig config_;
  SubgroupMatrixTilingSelector tiling_selector_;
  // Optional: proposes a shared-memory staged tiling (tile_k > 0). An empty
  // selector, a nullopt result or an unsupported tiling uses tiling_selector_.
  SubgroupMatrixTilingSelector staged_tiling_selector_;

  // OIHW -> OHWI transposed constant weight, built once by EnsureTransposedKernel.
  mutable std::once_flag transpose_once_;
  mutable std::unique_ptr<Tensor> cached_ohwi_weight_;

  // N-padded prepacked HWIO weight, built once by EnsurePaddedWeight.
  mutable std::once_flag pad_once_;
  mutable std::unique_ptr<Tensor> padded_b_weight_;
};

}  // namespace

Status SubgroupMatrixConvProgram::GenerateShaderCode(ShaderHelper& shader) const {
  const auto& input_src = shader.AddInput("input_src", ShaderUsage::UseUniform | ShaderUsage::UseValueTypeAlias);
  const auto& input_b = shader.AddInput("input_b", ShaderUsage::UseUniform);
  const ShaderVariableHelper* bias = nullptr;
  if (has_bias_) {
    bias = &shader.AddInput("bias", ShaderUsage::UseUniform);
  }
  const auto& output = shader.AddOutput(
      "output", ShaderUsage::UseUniform | ShaderUsage::UseValueTypeAlias | ShaderUsage::UseElementTypeAlias);

  // Write-out epilogue the template calls per output element: bias add, then the
  // fused activation.
  auto& additional_implementation = shader.AdditionalImplementation();
  additional_implementation
      << GetActivationDeclaration(activation_, "output_value_t", "output_element_t")
      << "fn write_output(output_offset: u32, bias_offset: u32, value_in: output_value_t) {\n"
         "  var value = value_in;\n";
  if (has_bias_) {
    additional_implementation << "  value += output_value_t(" << bias->GetByOffset("bias_offset") << ");\n";
  }
  additional_implementation
      << "  " << GetActivationSnippet(activation_, "output_value_t", "output_element_t") << "\n"
      << "  " << output.SetByOffset("output_offset", "value") << "\n"
      << "}\n";

  const auto& config = config_;
  if (config.Is(8, 16, 16) || config.Is(16, 16, 16)) {
    return GenerateShaderCodeSubgroupMatrix(shader, input_src, input_b, config, sg_mat_count_m_, sg_mat_count_n_,
                                            split_k_, vec_size_, b_is_hwio_, sg_grid_m_, sg_grid_n_,
                                            tile_k_);
  }
  return Status(onnxruntime::common::ONNXRUNTIME, onnxruntime::common::NOT_IMPLEMENTED,
                "Unsupported subgroup matrix config dimensions.");
}

bool HasSubgroupMatrixConvSupport(const SubgroupMatrixConvCapabilities& capabilities) {
  const auto config = SelectSubgroupMatrixConvConfig(capabilities);
  if (!config) {
    return false;
  }
  LOGS_DEFAULT(VERBOSE) << "SubgroupMatrixConv eligible: vendor=\"" << capabilities.vendor
                        << "\" subgroup_size_range=[" << capabilities.subgroup_min_size << ","
                        << capabilities.subgroup_max_size << "]";
  return true;
}

bool SelectGenericSubgroupMatrixConvTiling(const wgpu::Limits& limits,
                                           const SubgroupMatrixConfig& config,
                                           uint32_t N, uint32_t K,
                                           SubgroupMatrixTiling& tiling) {
  const uint32_t kK = config.K;
  if (K == 0 || kK == 0 || K % kK != 0 || N < config.N) {
    return false;
  }
  uint32_t tile_n = 64;
  const uint32_t aligned_n = (N / config.N) * config.N;
  while (tile_n > aligned_n) {
    tile_n /= 2;
  }
  const uint32_t tile_m = config.M;
  const uint32_t kAScratchCols = kK;
  constexpr uint64_t kMaxScratchElems = 16384;
  const uint64_t scratch_budget_elems =
      std::min<uint64_t>(limits.maxComputeWorkgroupStorageSize / sizeof(MLFloat16), kMaxScratchElems);
  const uint64_t base_scratch_elems = static_cast<uint64_t>(tile_m) * (tile_n + kAScratchCols);
  constexpr uint32_t kSubgroupThreads = kSubgroupMatrixSubgroupSize;
  if (base_scratch_elems > scratch_budget_elems ||
      kSubgroupThreads > limits.maxComputeInvocationsPerWorkgroup ||
      kSubgroupThreads > limits.maxComputeWorkgroupSizeX) {
    return false;
  }
  const uint32_t k_blocks = K / kK;
  uint32_t split_k = 1;
  for (const uint32_t candidate : {2u, 4u, 8u}) {
    if (k_blocks >= candidate * 2 &&
        static_cast<uint64_t>(candidate) * base_scratch_elems <= scratch_budget_elems &&
        kSubgroupThreads * candidate <= limits.maxComputeInvocationsPerWorkgroup &&
        kSubgroupThreads * candidate <= limits.maxComputeWorkgroupSizeX) {
      split_k = candidate;
    }
  }
  tiling = SubgroupMatrixTiling{tile_m, tile_n, split_k};
  return true;
}

bool CanApplySubgroupMatrixConv(ComputeContextBase& context,
                                bool is_channels_last,
                                const TensorShape& kernel_shape,
                                uint32_t group,
                                MLDataType data_type) {
  if (data_type != DataTypeImpl::GetType<MLFloat16>()) {
    LOGS_DEFAULT(VERBOSE) << "SubgroupMatrixConv rejected: data_type is not F16.";
    return false;
  }
  if (!is_channels_last || group != 1) {
    LOGS_DEFAULT(VERBOSE) << "SubgroupMatrixConv rejected: requires channels_last && group==1, but got"
                          << " is_channels_last=" << is_channels_last
                          << " group=" << group << ".";
    return false;
  }
  if (kernel_shape.NumDimensions() != 4) {
    LOGS_DEFAULT(VERBOSE) << "SubgroupMatrixConv rejected: kernel is not 4D (rank="
                          << kernel_shape.NumDimensions() << ", shape=" << kernel_shape.ToString() << ").";
    return false;
  }

  const uint32_t channel_output = narrow<uint32_t>(kernel_shape[0]);  // Cout (GEMM N)
  const uint32_t channel_input = narrow<uint32_t>(kernel_shape[1]);   // Cin
  const uint32_t kernel_height = narrow<uint32_t>(kernel_shape[2]);
  const uint32_t kernel_width = narrow<uint32_t>(kernel_shape[3]);

  // Mirrors the im2col-matmul path: 1xW/Hx1/1x1 kernels (incl. reshaped Conv1D) are
  // handled better by the plain MatMul/naive conv paths.
  if (kernel_height == 1 || kernel_width == 1) {
    LOGS_DEFAULT(VERBOSE) << "SubgroupMatrixConv rejected: 1xW/Hx1/1x1 kernel not handled (kernel_shape[OIHW]="
                          << kernel_shape.ToString() << ", kh=" << kernel_height << " kw=" << kernel_width << ").";
    return false;
  }

  const uint32_t K = kernel_height * kernel_width * channel_input;
  const uint32_t N = channel_output;
  // K: the kernel walks it in sg_mat_k blocks with no tail handling, so it must be a
  // multiple of 16. N: B is loaded unchecked, shifting a trailing partial tile back
  // to N - tile_n, which needs one full 16-wide block to exist; must agree with the
  // N guard in CreateSubgroupMatrixConvTilingSelector.
  if (K == 0 || K % 16 != 0 || N < 16) {
    LOGS_DEFAULT(VERBOSE) << "SubgroupMatrixConv rejected: K/N constraints not met (kernel_shape[OIHW]="
                          << kernel_shape.ToString() << ", Cout(N)=" << N << " Cin=" << channel_input
                          << " kh=" << kernel_height << " kw=" << kernel_width << " K=kh*kw*Cin=" << K
                          << "). Need K%16==0 (K%16=" << (K % 16) << ") and N>=16.";
    return false;
  }

  const std::optional<SubgroupMatrixConfig> config = GetSupportedConfig(context);
  if (!config) {
    LOGS_DEFAULT(VERBOSE) << "SubgroupMatrixConv rejected: device does not report a usable 8x16x16 or"
                          << " 16x16x16 F16 subgroup-matrix config."
                          << " vendor=\"" << std::string_view{context.AdapterInfo().vendor}
                          << "\" architecture=\"" << std::string_view{context.AdapterInfo().architecture}
                          << "\" subgroup_size_control="
                          << context.HasFeature(wgpu::FeatureName::SubgroupSizeControl)
                          << " subgroup_size_range=[" << context.AdapterInfo().subgroupMinSize << ", "
                          << context.AdapterInfo().subgroupMaxSize << "].";
    return false;
  }

  LOGS_DEFAULT(VERBOSE) << "SubgroupMatrixConv initial eligibility checks passed (Compute() may still"
                        << " decline): kernel_shape[OIHW]=" << kernel_shape.ToString()
                        << " Cout(N)=" << N << " Cin=" << channel_input << " kh=" << kernel_height
                        << " kw=" << kernel_width << " K=" << K << ".";
  return true;
}

template <bool is_channels_last, bool is_fused>
std::unique_ptr<typename Conv<is_channels_last, is_fused>::ConvOptImpl> CreateSubgroupMatrixConvImpl(
    const Conv<is_channels_last, is_fused>& parent,
    const ComputeContextBase& context) {
  if constexpr (!is_channels_last) {
    ORT_UNUSED_PARAMETER(parent);
    ORT_UNUSED_PARAMETER(context);
    return nullptr;
  } else {
    const std::optional<SubgroupMatrixConfig> config = GetSupportedConfig(context);
    if (!config) {
      return nullptr;
    }
    SubgroupMatrixTilingSelector tiling_selector;
    if (config->Is(8, 16, 16)) {
      tiling_selector = intel::CreateSubgroupMatrixConvTilingSelector(context);
    }
    if (!tiling_selector) {
      // No tuned Intel policy (non-Intel vendor or future non-8x16x16 Intel config):
      // capability-gated generic heuristic.
      tiling_selector = MakeGenericSubgroupMatrixConvTilingSelector(*config);
    }
    SubgroupMatrixTilingSelector staged_tiling_selector;
    if (config->Is(8, 16, 16)) {
      staged_tiling_selector = intel::CreateSubgroupMatrixConvStagedTilingSelector(context);
    }
    return std::make_unique<SubgroupMatrixConvImpl<is_channels_last, is_fused>>(
        parent, *config, std::move(tiling_selector), std::move(staged_tiling_selector));
  }
}

// Explicit instantiation for every Conv instantiation (see conv.cc).
#define WEBGPU_INSTANTIATE_CREATE_SUBGROUP_MATRIX_CONV_IMPL(CHANNELS_LAST, FUSED)              \
  template std::unique_ptr<Conv<CHANNELS_LAST, FUSED>::ConvOptImpl>                            \
  CreateSubgroupMatrixConvImpl<CHANNELS_LAST, FUSED>(const Conv<CHANNELS_LAST, FUSED>& parent, \
                                                     const ComputeContextBase& context);

WEBGPU_INSTANTIATE_CREATE_SUBGROUP_MATRIX_CONV_IMPL(false, false)
WEBGPU_INSTANTIATE_CREATE_SUBGROUP_MATRIX_CONV_IMPL(false, true)
WEBGPU_INSTANTIATE_CREATE_SUBGROUP_MATRIX_CONV_IMPL(true, false)
WEBGPU_INSTANTIATE_CREATE_SUBGROUP_MATRIX_CONV_IMPL(true, true)

#undef WEBGPU_INSTANTIATE_CREATE_SUBGROUP_MATRIX_CONV_IMPL

}  // namespace webgpu
}  // namespace onnxruntime
