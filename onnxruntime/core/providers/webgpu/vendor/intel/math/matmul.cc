// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "core/providers/cpu/math/matmul_helper.h"
#include "core/providers/webgpu/webgpu_utils.h"
#include "core/providers/webgpu/math/matmul_utils.h"
#include "core/providers/webgpu/vendor/intel/math/gemm_subgroup.h"
#include "core/providers/webgpu/vendor/intel/math/gemm_subgroup16.h"
#include "core/providers/webgpu/math/gemm_utils.h"
#include "core/providers/webgpu/vendor/intel/math/matmul.h"

namespace onnxruntime {
namespace webgpu {
namespace intel {

namespace {

constexpr std::array<uint32_t, 3> kSupportedMatMulSubgroupSizes{32, 16, 8};

}  // namespace

Status MatMulSubgroupProgram::GenerateShaderCode(ShaderHelper& shader) const {
  const auto& a = shader.AddInput("a", ShaderUsage::UseUniform | ShaderUsage::UseIndicesTypeAlias |
                                           ShaderUsage::UseValueTypeAlias | ShaderUsage::UseElementTypeAlias);
  const auto& b = shader.AddInput("b", ShaderUsage::UseUniform | ShaderUsage::UseIndicesTypeAlias |
                                           ShaderUsage::UseValueTypeAlias | ShaderUsage::UseElementTypeAlias);
  const auto& output = shader.AddOutput("output", ShaderUsage::UseUniform | ShaderUsage::UseIndicesTypeAlias |
                                                      ShaderUsage::UseValueTypeAlias | ShaderUsage::UseElementTypeAlias);
  const auto& batch_dims = shader.AddIndices("batch_dims", ShaderUsage::UseUniform | ShaderUsage::UseIndicesTypeAlias);

  const ShaderVariableHelper* bias = nullptr;
  if (has_bias_) {
    bias = &shader.AddInput("bias", ShaderUsage::UseUniform);
  }
  std::string apply_activation = GetActivationSnippet(activation_, "output_value_t", "output_element_t");
  // Emit activation helpers before the write function uses them.
  shader.AdditionalImplementation() << GetActivationDeclaration(activation_, "output_value_t", "output_element_t");
  // declare the read and write functions
  MatMulReadFnSource(shader, a, b, &batch_dims, /*transA = */ false, /*transB = */ false);
  MatMulWriteFnSourceForMatMul(shader, output, bias, apply_activation, is_channels_last_);
  // generate the main function
  if (use_subgroup16_kernel_) {
    return MakeMatMulSubgroup16Source(shader, elements_per_thread_, &batch_dims, is_vec4_, a_vec4_,
                                      use_f32_accumulation_);
  }
  return MakeMatMulSubgroupSource(shader, elements_per_thread_, &batch_dims, is_vec4_, a_vec4_, b_is_fp16_,
                                  use_f32_accumulation_, /*transpose_a*/ false, /*transpose_b*/ false, /*alpha*/ 1.0f,
                                  /*need_handle_matmul*/ true, use_separate_accumulators_);
}

std::optional<uint32_t> SelectMatMulSubgroupSize(uint32_t adapter_min_subgroup_size,
                                                 uint32_t adapter_max_subgroup_size,
                                                 bool has_subgroup_size_control) {
  if (adapter_min_subgroup_size == adapter_max_subgroup_size) {
    for (const uint32_t size : kSupportedMatMulSubgroupSizes) {
      if (adapter_min_subgroup_size == size) {
        return size;
      }
    }
    return std::nullopt;
  }

  if (has_subgroup_size_control) {
    for (const uint32_t size : kSupportedMatMulSubgroupSizes) {
      if (adapter_min_subgroup_size <= size && size <= adapter_max_subgroup_size) {
        return size;
      }
    }
  }
  return std::nullopt;
}

std::optional<uint32_t> SelectMatMulSubgroupSize(std::string_view architecture,
                                                 uint32_t adapter_min_subgroup_size,
                                                 uint32_t adapter_max_subgroup_size,
                                                 bool has_subgroup_size_control) {
  const bool can_use_size_16 =
      (adapter_min_subgroup_size == kMatMulSubgroup16Size && adapter_max_subgroup_size == kMatMulSubgroup16Size) ||
      (has_subgroup_size_control && adapter_min_subgroup_size <= kMatMulSubgroup16Size &&
       kMatMulSubgroup16Size <= adapter_max_subgroup_size);
  if (can_use_size_16 && UseMatMulSubgroup16Kernel(architecture, kMatMulSubgroup16Size)) {
    return kMatMulSubgroup16Size;
  }
  return SelectMatMulSubgroupSize(adapter_min_subgroup_size, adapter_max_subgroup_size, has_subgroup_size_control);
}

std::optional<uint32_t> SelectMatMulSubgroupSize(const ComputeContext& context) {
  if (!context.HasFeature(wgpu::FeatureName::Subgroups)) {
    return std::nullopt;
  }

  const auto& adapter_info = context.AdapterInfo();
  return SelectMatMulSubgroupSize(
      adapter_info.architecture,
      adapter_info.subgroupMinSize,
      adapter_info.subgroupMaxSize,
      context.HasFeature(wgpu::FeatureName::SubgroupSizeControl));
}

Status ApplyMatMulSubgroup(ComputeContext& context,
                           const Activation& activation,
                           const std::vector<const Tensor*>& inputs,
                           Tensor* output,
                           bool is_channels_last,
                           uint32_t subgroup_size) {
  const auto* a = inputs[0];
  const auto* b = inputs[1];
  bool has_bias = inputs.size() > 2;
  TensorShape a_shape = a->Shape();
  TensorShape b_shape = b->Shape();

  MatMulComputeHelper helper;
  ORT_THROW_IF_ERROR(helper.Compute(a_shape, b_shape));
  int64_t batchA = a_shape.SizeToDimension(a_shape.NumDimensions() - 2);
  int64_t batchB = b_shape.SizeToDimension(b_shape.NumDimensions() - 2);
  TensorShape output_shape = helper.OutputShape();

  // When B is a matrix (batch is 1), we fold batchA into the M dimension for better
  // performance (e.g., [2,3,5] → [1,6,5]).
  // On Xe-LPG/3LPG, folding a batched matmul into a single large M loses Z-dispatch
  // parallelism. Only fold when each per-batch M leaves a large fraction of invalid
  // threads in its trailing workgroup (m_mod_32 ∈ [1, 24] = 25%–97% wasted), so the
  // fold actually claws that waste back. Otherwise the Z-dispatch path wins.
  const int64_t M = output_shape[output_shape.NumDimensions() - 2];
  const auto& arch = context.AdapterInfo().architecture;
  if (ShouldFoldMatMulSubgroupBatch(arch, M, batchA != 1 && batchB == 1)) {
    // dimensions of A: [`batchA` * M, K]
    int64_t batchAndM = a_shape.SizeToDimension(a_shape.NumDimensions() - 1);
    TensorShapeVector dims_a = {batchAndM, helper.K()};
    // dimensions of B: [K, N]
    TensorShapeVector dims_b = {helper.K(), helper.N()};

    a_shape = TensorShape(dims_a);
    b_shape = TensorShape(dims_b);
    output_shape = {batchAndM, helper.N()};
  }

  // helpful dimension variables
  TensorShape outer_dims_a = a_shape.NumDimensions() > 2
                                 ? a_shape.Slice(0, a_shape.NumDimensions() - 2)
                                 : TensorShape({});

  TensorShape outer_dims_b = b_shape.NumDimensions() > 2
                                 ? b_shape.Slice(0, b_shape.NumDimensions() - 2)
                                 : TensorShape({});

  TensorShape outer_dims = output_shape.NumDimensions() > 2
                               ? output_shape.Slice(0, output_shape.NumDimensions() - 2)
                               : TensorShape({});

  const int64_t batch_size = outer_dims.Size();

  // Get dimensions for matrix multiplication from TensorShape
  const uint32_t dim_a_outer = narrow<uint32_t>(a_shape[a_shape.NumDimensions() - 2]);  // left matrix second dimension
  const uint32_t dim_inner = narrow<uint32_t>(a_shape[a_shape.NumDimensions() - 1]);    // left matrix first dimension
  const uint32_t dim_b_outer = narrow<uint32_t>(b_shape[b_shape.NumDimensions() - 1]);  // right matrix first dimension

  // Always access A with 1-component when using subgroup.
  const bool is_vec4 = dim_b_outer % 4 == 0;
  const bool use_f32_accumulation = context.EnableMatmulFp32Accumulation() && a->IsDataType<MLFloat16>();
  const bool use_subgroup16_kernel = UseMatMulSubgroup16Kernel(arch, subgroup_size);
  // vec4 A loads and double-buffering of the B tile are only enabled on Xe-3LPG.
  const bool is_xe_3lpg = arch == gpu_arch::kXe3Lpg;
  // Double-buffering of the B tile (held in workgroup memory) is only enabled for float16 B inputs.
  const bool b_is_fp16 = !use_subgroup16_kernel && is_xe_3lpg &&
                         b->GetElementType() == ONNX_NAMESPACE::TensorProto_DataType_FLOAT16;
  bool a_vec4 = false;
  InlinedVector<int64_t> elements_per_thread;
  if (use_subgroup16_kernel) {
    a_vec4 = CanLoadMatMulSubgroup16AVec4(dim_inner);
    const bool f32_accumulator = use_f32_accumulation || !a->IsDataType<MLFloat16>();
    const int64_t elements_per_thread_y = MatMulSubgroup16ElementsPerThreadY(
        dim_a_outer, dim_b_outer, static_cast<uint64_t>(batch_size), f32_accumulator, a_vec4);
    elements_per_thread = {4, elements_per_thread_y, 1};
  } else {
    elements_per_thread = {4, ElementsPerThreadY(context, dim_a_outer), 1};
    // Fall back to scalar A loads when rows cannot be distributed evenly among
    // the cooperative vec4 lane groups (for example, forced low-M execution).
    a_vec4 = CanUseAVec4CooperativeLoad(arch, dim_inner, elements_per_thread[1]);
  }
  const uint32_t workgroup_size_x = use_subgroup16_kernel ? kSubgroup16WorkGroupSizeX : kSubgroupLogicalWorkGroupSizeX;
  const uint32_t workgroup_size_y = use_subgroup16_kernel ? kSubgroup16WorkGroupSizeY : kSubgroupLogicalWorkGroupSizeY;

  const uint32_t dispatch_x = narrow<uint32_t>((dim_b_outer + workgroup_size_x * elements_per_thread[0] - 1) /
                                               (workgroup_size_x * elements_per_thread[0]));
  const uint32_t dispatch_y = narrow<uint32_t>((dim_a_outer + workgroup_size_y * elements_per_thread[1] - 1) /
                                               (workgroup_size_y * elements_per_thread[1]));
  const uint32_t dispatch_z = narrow<uint32_t>(CeilDiv(
      batch_size, kSubgroupLogicalWorkGroupSizeZ * elements_per_thread[2]));

  const int components = is_vec4 ? 4 : 1;
  const int a_components = a_vec4 ? 4 : 1;
  const int b_components = components;
  const TensorShape a_shape_temp = CreateMatMulIntermediateShape(outer_dims_a, dim_a_outer, dim_inner, a_components);
  const TensorShape b_shape_temp = CreateMatMulIntermediateShape(outer_dims_b, dim_inner, dim_b_outer, b_components);
  const TensorShape output_shape_temp = TensorShape({batch_size, dim_a_outer, dim_b_outer / components});

  const bool use_separate_accumulators =
      UseSeparateAccumulators(arch, use_subgroup16_kernel, a->IsDataType<float>(), is_vec4, a_vec4,
                              elements_per_thread[1]);
  MatMulSubgroupProgram program{activation, has_bias, is_vec4, a_vec4, b_is_fp16, use_f32_accumulation,
                                is_channels_last, use_subgroup16_kernel, use_separate_accumulators,
                                elements_per_thread};
  if (context.HasFeature(wgpu::FeatureName::SubgroupSizeControl)) {
    program.SetSubgroupSize(subgroup_size);
  }
  program
      .CacheHint(activation.CacheKey(), absl::StrJoin(elements_per_thread, "-"),
                 a_vec4, b_is_fp16, use_f32_accumulation, is_channels_last, use_subgroup16_kernel,
                 use_separate_accumulators)
      .AddInputs({{a, ProgramTensorMetadataDependency::TypeAndRank, a_shape_temp, a_components},
                  {b, ProgramTensorMetadataDependency::TypeAndRank, b_shape_temp, b_components}})
      .AddOutputs({{output, ProgramTensorMetadataDependency::Rank, output_shape_temp, components}})
      .AddUniformVariables({{dim_a_outer}, {dim_b_outer}, {dim_inner}, {dispatch_x}, {dispatch_y}, {dispatch_z}})
      .AddIndices(outer_dims)
      .SetDispatchGroupSize(dispatch_x, dispatch_y, dispatch_z)
      .SetWorkgroupSize(workgroup_size_x * workgroup_size_y, 1, 1);
  // Activation uniforms must remain last because definitions and values are matched by index.
  AppendActivationUniformsData(activation, program);

  if (has_bias) {
    const int bias_components = is_channels_last ? components : 1;
    const auto* bias = inputs[2];
    TensorShape reduced_bias_shape = ReduceShapeByComponents(bias->Shape(), bias_components);
    program.AddInput({bias, ProgramTensorMetadataDependency::Rank, reduced_bias_shape, bias_components});
  }

  return context.RunProgram(program);
}

}  // namespace intel
}  // namespace webgpu
}  // namespace onnxruntime
