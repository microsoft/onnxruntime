// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "core/providers/webgpu/nn/global_average_pool.h"

#include <algorithm>
#include <limits>

#include "core/common/safeint.h"
#include "core/providers/webgpu/compute_context.h"
#include "core/providers/webgpu/shader_helper.h"
#include "core/providers/webgpu/webgpu_utils.h"

namespace onnxruntime::webgpu {
namespace {
class GlobalAveragePoolProgram final : public Program<GlobalAveragePoolProgram> {
 public:
  ORT_DISALLOW_COPY_ASSIGNMENT_AND_MOVE(GlobalAveragePoolProgram);

  explicit GlobalAveragePoolProgram(bool finalize)
      : Program{finalize ? "GlobalAveragePoolReduce" : "GlobalAveragePoolPartial"}, finalize_{finalize} {}

  Status GenerateShaderCode(ShaderHelper& shader) const override {
    const auto& input = shader.AddInput("input", ShaderUsage::None);
    const auto& output = shader.AddOutput("output", ShaderUsage::UseValueTypeAlias);
    const auto components = input.NumComponents();
    const std::string accumulator_type = components == 1 ? "f32" : MakeString("vec", components, "<f32>");
    shader.AdditionalImplementation() << "var<workgroup> sums: array<" << accumulator_type << ", 128>;\n";
    auto& body = shader.MainFunctionBody();
    body << "  if (workgroup_idx >= uniforms.workgroups) { return; }\n"
         << "  let output_idx = workgroup_idx / uniforms.partitions;\n"
         << "  let partition_idx = workgroup_idx % uniforms.partitions;\n"
         << "  let channel = output_idx % uniforms.channels;\n"
         << "  let batch = output_idx / uniforms.channels;\n"
         << "  let start = partition_idx * uniforms.partition_size;\n"
         << "  let end = start + min(uniforms.partition_size, uniforms.reduce_size - start);\n"
         << "  var value = " << accumulator_type << "(0);\n"
         << "  for (var i = start + local_idx; i < end; i += 128u) {\n"
         << "    let offset = (batch * uniforms.reduce_size + i) * uniforms.channels + channel;\n"
         << "    value += " << accumulator_type << "(" << input.GetByOffset("offset") << ");\n"
         << "  }\n"
         << "  sums[local_idx] = value;\n"
         << "  workgroupBarrier();\n"
         << "  for (var stride = 64u; stride > 0u; stride /= 2u) {\n"
         << "    if (local_idx < stride) { sums[local_idx] += sums[local_idx + stride]; }\n"
         << "    workgroupBarrier();\n"
         << "  }\n"
         << "  if (local_idx == 0u) {\n"
         << "    let offset = (batch * uniforms.partitions + partition_idx) * uniforms.channels + channel;\n";
    const std::string value = finalize_ ? "sums[0] / f32(uniforms.divisor)" : "sums[0]";
    body << "    " << output.SetByOffset("offset", "output_value_t(" + value + ")") << "\n  }\n";
    return Status::OK();
  }

  WEBGPU_PROGRAM_DEFINE_UNIFORM_VARIABLES({"channels", ProgramUniformVariableDataType::Uint32},
                                          {"reduce_size", ProgramUniformVariableDataType::Uint32},
                                          {"partition_size", ProgramUniformVariableDataType::Uint32},
                                          {"partitions", ProgramUniformVariableDataType::Uint32},
                                          {"divisor", ProgramUniformVariableDataType::Uint32},
                                          {"workgroups", ProgramUniformVariableDataType::Uint32});

 private:
  const bool finalize_;
};

}  // namespace

uint32_t detail::GetGlobalAveragePoolPartitions(uint32_t spatial, uint64_t output_elements, uint32_t components,
                                                uint64_t max_buffer_size, uint64_t max_storage_buffer_binding_size) {
  constexpr uint64_t kTargetWorkgroups = 256;
  constexpr uint32_t kFinePartitionSize = 256;
  constexpr uint32_t kMinElemsPerPart = 1024;
  constexpr uint64_t kMaxParts = 256;
  const uint64_t output_workgroups = output_elements / components;
  if (spatial < 2 * kMinElemsPerPart || output_workgroups >= kTargetWorkgroups) {
    return 1;
  }
  // Divide limits first so neither the FP32 allocation size nor the dispatch product can overflow.
  const uint64_t max_partials_size = std::min(max_buffer_size, max_storage_buffer_binding_size);
  const uint64_t max_partitions = std::min(max_partials_size / sizeof(float) / output_elements,
                                           uint64_t{std::numeric_limits<uint32_t>::max()} / output_workgroups);
  const uint64_t desired_parts = (kTargetWorkgroups + output_workgroups - 1) / output_workgroups;
  const uint64_t fine_parts = 1 + (spatial - 1) / kFinePartitionSize;
  // Keep fine partitions for small dispatches. Larger chunks amortize barriers and reduce cache pressure otherwise.
  const uint64_t max_parts_by_work = fine_parts <= desired_parts ? fine_parts : spatial / kMinElemsPerPart;
  const uint64_t partitions = std::min({desired_parts, max_parts_by_work, kMaxParts, max_partitions});
  return static_cast<uint32_t>(std::max(uint64_t{1}, partitions));
}

Status ComputeGlobalAveragePoolNhwc(ComputeContext& context, const Tensor& input, Tensor& output) {
  const auto& shape = input.Shape();
  const auto channels = narrow<uint32_t>(shape[shape.NumDimensions() - 1]);
  const auto batch = narrow<uint32_t>(shape[0]);
  const auto spatial = narrow<uint32_t>(shape.Size() / (static_cast<int64_t>(batch) * channels));
  const int components = GetMaxComponents(channels);
  const uint32_t packed_channels = channels / components;
  uint32_t output_workgroups;
  ORT_RETURN_IF(!SafeMultiply(batch, packed_channels, output_workgroups),
                "GlobalAveragePool workgroup count exceeds uint32_t range.");
  // Split large images so the few output channels do not limit device occupancy.
  const uint32_t partitions = detail::GetGlobalAveragePoolPartitions(
      spatial, uint64_t{batch} * channels, components,
      context.DeviceLimits().maxBufferSize, context.DeviceLimits().maxStorageBufferBindingSize);
  auto run = [&](const Tensor& source, Tensor& destination, uint32_t reduce_size,
                 uint32_t partition_size, uint32_t num_partitions, bool finalize) {
    uint32_t workgroups;
    ORT_RETURN_IF(!SafeMultiply(output_workgroups, num_partitions, workgroups),
                  "GlobalAveragePool workgroup count exceeds uint32_t range.");
    GlobalAveragePoolProgram program(finalize);
    program.AddInput({&source, ProgramTensorMetadataDependency::Type, components})
        .AddOutput({&destination, ProgramTensorMetadataDependency::Type, components})
        .SetWorkgroupSize(128)
        .SetDispatchGroupSize(workgroups)
        .AddUniformVariables({packed_channels, reduce_size, partition_size, num_partitions, spatial, workgroups});
    return context.RunProgram(program);
  };
  if (partitions == 1) {
    return run(input, output, spatial, spatial, 1, true);
  }
  const uint32_t partition_size = 1 + (spatial - 1) / partitions;
  auto partials = context.CreateGPUTensor(DataTypeImpl::GetType<float>(), TensorShape{batch, partitions, channels});
  ORT_RETURN_IF_ERROR(run(input, partials, spatial, partition_size, partitions, false));
  return run(partials, output, partitions, partitions, 1, true);
}

}  // namespace onnxruntime::webgpu
