// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "core/providers/webgpu/vendor/intel/math/gemm.h"
#include "core/providers/webgpu/vendor/intel/math/gemm_subgroup.h"
#include "core/providers/webgpu/vendor/intel/math/gemm_subgroup16.h"
#include "core/providers/webgpu/vendor/intel/math/matmul.h"
#include "core/providers/webgpu/math/gemm_utils.h"

namespace onnxruntime {
namespace webgpu {
namespace intel {

Status GemmSubgroupProgram::GenerateShaderCode(ShaderHelper& shader) const {
  const ShaderVariableHelper& output = shader.AddOutput("output", ShaderUsage::UseUniform |
                                                                      ShaderUsage::UseValueTypeAlias |
                                                                      ShaderUsage::UseElementTypeAlias);

  if (need_handle_matmul_) {
    const auto& a = shader.AddInput("a", ShaderUsage::UseUniform | ShaderUsage::UseIndicesTypeAlias |
                                             ShaderUsage::UseValueTypeAlias | ShaderUsage::UseElementTypeAlias);
    const auto& b = shader.AddInput("b", ShaderUsage::UseUniform | ShaderUsage::UseIndicesTypeAlias |
                                             ShaderUsage::UseValueTypeAlias | ShaderUsage::UseElementTypeAlias);

    MatMulReadFnSource(shader, a, b, nullptr, transA_, transB_);
  }

  if (use_subgroup16_kernel_) {
    // CanApplyGemmIntel only admits untransposed A and B, which is all the subgroup-16 kernel supports.
    ORT_RETURN_IF_NOT(!transA_ && !transB_, "The subgroup-16 Gemm does not support transposed inputs.");
    ORT_RETURN_IF_ERROR(MakeMatMulSubgroup16Source(shader, elements_per_thread_, nullptr, is_vec4_, a_vec4_,
                                                   use_f32_accumulation_, alpha_, need_handle_matmul_));
  } else {
    ORT_RETURN_IF_ERROR(MakeMatMulSubgroupSource(shader, elements_per_thread_, nullptr, is_vec4_, a_vec4_,
                                                 b_is_fp16_, use_f32_accumulation_, transA_, transB_,
                                                 alpha_, need_handle_matmul_, use_separate_accumulators_));
  }
  const ShaderVariableHelper* c = nullptr;
  if (need_handle_bias_) {
    c = &shader.AddInput("c", ShaderUsage::UseUniform);
  }
  MatMulWriteFnSourceForGemm(shader, output, c, c_is_scalar_);

  return Status::OK();
}

bool CanApplyGemmIntel(ComputeContext& context, int64_t M, int64_t N, int64_t K, bool transA, bool transB,
                       bool packed_can_split_k) {
  return CanApplySubgroup(context, M, N, K, transA, transB, packed_can_split_k);
}

Status ApplyGemmIntel(const Tensor* a,
                      const Tensor* b,
                      const Tensor* c,
                      bool transA,
                      bool transB,
                      float alpha,
                      float beta,
                      ComputeContext& context) {
  const auto& a_shape = a->Shape();
  const auto& b_shape = b->Shape();

  uint32_t M = onnxruntime::narrow<uint32_t>(transA ? a_shape[1] : a_shape[0]);
  uint32_t K = onnxruntime::narrow<uint32_t>(transA ? a_shape[0] : a_shape[1]);
  uint32_t N = onnxruntime::narrow<uint32_t>(transB ? b_shape[0] : b_shape[1]);

  std::vector<int64_t> output_dims{M, N};
  auto* y = context.Output(0, output_dims);
  int64_t output_size = y->Shape().Size();

  if (output_size == 0) {
    return Status::OK();
  }

  // WebGPU doesn't support binding a zero-sized buffer, so we need to check if A or B is empty.
  bool need_handle_matmul = a_shape.Size() > 0 && b_shape.Size() > 0;
  bool need_handle_bias = c && beta;

  const bool is_vec4 = b_shape[1] % 4 == 0;
  const std::optional<uint32_t> subgroup_size = SelectMatMulSubgroupSize(context);
  const bool use_subgroup16_kernel =
      subgroup_size.has_value() && UseMatMulSubgroup16Kernel(context.AdapterInfo().architecture, *subgroup_size);
  // Double-buffering of the B tile (held in workgroup memory) is only enabled on Xe-3LPG, for float16 B inputs.
  const bool is_xe_3lpg = context.AdapterInfo().architecture == gpu_arch::kXe3Lpg;
  const bool b_is_fp16 = !use_subgroup16_kernel && is_xe_3lpg &&
                         b->GetElementType() == ONNX_NAMESPACE::TensorProto_DataType_FLOAT16;
  const bool use_f32_accumulation = context.EnableMatmulFp32Accumulation() && a->IsDataType<MLFloat16>();

  // The subgroup-16 rows depend on whether A loads as vec4, and the default kernel's vec4 loads on its rows.
  bool a_vec4 = false;
  int64_t elements_per_thread_y = 0;
  if (use_subgroup16_kernel) {
    a_vec4 = CanLoadMatMulSubgroup16AVec4(K);
    elements_per_thread_y = MatMulSubgroup16ElementsPerThreadY(
        M, N, /*batch_size*/ 1, use_f32_accumulation || !a->IsDataType<MLFloat16>(), a_vec4);
  } else {
    elements_per_thread_y = intel::ElementsPerThreadY(context, M);
    // Fall back to scalar A loads when rows cannot be distributed evenly among the cooperative vec4 lane groups.
    a_vec4 = CanUseAVec4CooperativeLoad(context.AdapterInfo().architecture, K, elements_per_thread_y);
  }

  // Components for A, B
  int a_components = a_vec4 ? 4 : 1;
  int b_components = is_vec4 ? 4 : 1;
  // Components for Y
  int output_components = (is_vec4 && N % 4 == 0) ? 4 : 1;
  // Components for C.
  int c_components = 1;

  bool c_is_scalar = false;
  if (need_handle_bias) {
    const auto& c_shape = c->Shape();
    const int64_t c_last_dim = c_shape.NumDimensions() > 0 ? c_shape[c_shape.NumDimensions() - 1] : 1;
    // `C` in GEMM might be broadcast to the output, and broadcasting requires the components to be consistent.
    // So we use vec4 for C when its last dimension is N, and the output is also a vec4.
    c_components = (c_last_dim == N && output_components == 4) ? 4 : 1;
    c_is_scalar = c_shape.Size() == 1;
  }

  // Avoid the accumulator-array codegen regression measured on Xe2-LPG for non-vec4 FP32 Gemm.
  const bool use_separate_accumulators = !use_subgroup16_kernel && !is_vec4 && !a_vec4 &&
                                         elements_per_thread_y == 8 && a->IsDataType<float>() &&
                                         context.AdapterInfo().architecture == gpu_arch::kXe2Lpg;
  InlinedVector<int64_t> elements_per_thread = InlinedVector<int64_t>({4, elements_per_thread_y, 1});
  const uint32_t workgroup_size_x = use_subgroup16_kernel ? kSubgroup16WorkGroupSizeX : kSubgroupLogicalWorkGroupSizeX;
  const uint32_t workgroup_size_y = use_subgroup16_kernel ? kSubgroup16WorkGroupSizeY : kSubgroupLogicalWorkGroupSizeY;
  const uint32_t dispatch_x = narrow<uint32_t>((N + workgroup_size_x * elements_per_thread[0] - 1) /
                                               (workgroup_size_x * elements_per_thread[0]));
  const uint32_t dispatch_y = narrow<uint32_t>((M + workgroup_size_y * elements_per_thread[1] - 1) /
                                               (workgroup_size_y * elements_per_thread[1]));

  GemmSubgroupProgram program{transA, transB, alpha, need_handle_bias, need_handle_matmul, c_is_scalar,
                              is_vec4, a_vec4, b_is_fp16, use_f32_accumulation, use_subgroup16_kernel,
                              use_separate_accumulators, elements_per_thread};
  // Only the subgroup-16 kernel needs a pinned size; the default kernel branches on the runtime sg_size and, as before,
  // leaves the choice to the driver.
  if (use_subgroup16_kernel && context.HasFeature(wgpu::FeatureName::SubgroupSizeControl)) {
    program.SetSubgroupSize(kMatMulSubgroup16Size);
  }

  if (need_handle_matmul) {
    program.AddInputs({{a, ProgramTensorMetadataDependency::TypeAndRank, a_components},
                       {b, ProgramTensorMetadataDependency::TypeAndRank, b_components}});
  }

  if (need_handle_bias) {
    program.AddInput({c, ProgramTensorMetadataDependency::TypeAndRank, c_components});
  }

  // The shader depends on whether alpha is 1, not on its value (a uniform).
  program.CacheHint(alpha != 1.0f, transA, transB, c_is_scalar, a_vec4, b_is_fp16, use_f32_accumulation,
                    use_subgroup16_kernel, use_separate_accumulators, absl::StrJoin(elements_per_thread, "-"))
      .AddOutputs({{y, ProgramTensorMetadataDependency::TypeAndRank, output_components}})
      .SetDispatchGroupSize(dispatch_x, dispatch_y, 1)
      .SetWorkgroupSize(workgroup_size_x * workgroup_size_y, 1, 1)
      .AddUniformVariables({{alpha},
                            {beta},
                            {M}, /* dim_a_outer */
                            {N}, /* dim_b_outer */
                            {K}, /* dim_inner */
                            {dispatch_x},
                            {dispatch_y},
                            {1U}});

  return context.RunProgram(program);
}

}  // namespace intel
}  // namespace webgpu
}  // namespace onnxruntime
