// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
#include "core/providers/webgpu/tensor/concat.h"

#include "core/common/inlined_containers.h"
#include "core/providers/cpu/tensor/utils.h"
#include "core/providers/webgpu/shader_helper.h"
#include "core/providers/webgpu/shader_variable.h"
#include "core/providers/webgpu/webgpu_execution_provider.h"
#include "core/providers/webgpu/webgpu_kernel.h"
#include "core/providers/webgpu/webgpu_supported_types.h"
#include "core/providers/webgpu/webgpu_utils.h"

namespace onnxruntime {
namespace webgpu {

// Concat is a pure data-movement op: elements are copied, never interpreted in shader arithmetic,
// so enabling int64 is safe. int64 (stored as vec2<u32>) is copied losslessly via the raw
// storage-word path in the shader, preserving the full 64-bit value instead of the truncating
// i32 value type used by arithmetic kernels.
KernelCreateInfo CreateConcatVersionedKernelInfo(int start_version, int end_version, bool enable_int64) {
  std::vector<MLDataType> type_constraints = GetOpTypeConstraints(enable_int64, /*enable_bool=*/false);

  KernelCreatePtrFn kernel_create_fn = [](FuncManager&, const OpKernelInfo& info, std::unique_ptr<OpKernel>& out) -> Status {
    out = std::make_unique<Concat>(info);
    return Status::OK();
  };

  return {
      KernelDefBuilder()
          .SetName("Concat")
          .SetDomain(kOnnxDomain)
          .SinceVersion(start_version, end_version)
          .Provider(kWebGpuExecutionProvider)
          .TypeConstraint("T", std::move(type_constraints))
          .Build(),
      kernel_create_fn};
}

KernelCreateInfo CreateConcatKernelInfo(int since_version, bool enable_int64) {
  std::vector<MLDataType> type_constraints = GetOpTypeConstraints(enable_int64, /*enable_bool=*/false);

  KernelCreatePtrFn kernel_create_fn = [](FuncManager&, const OpKernelInfo& info, std::unique_ptr<OpKernel>& out) -> Status {
    out = std::make_unique<Concat>(info);
    return Status::OK();
  };

  return {
      KernelDefBuilder()
          .SetName("Concat")
          .SetDomain(kOnnxDomain)
          .SinceVersion(since_version)
          .Provider(kWebGpuExecutionProvider)
          .TypeConstraint("T", std::move(type_constraints))
          .Build(),
      kernel_create_fn};
}

Status ConcatProgram::GenerateShaderCode(ShaderHelper& shader) const {
  const size_t input_count = Inputs().size();
  InlinedVector<const ShaderVariableHelper*> inputs;
  inputs.reserve(input_count);
  for (size_t i = 0; i < input_count; ++i) {
    inputs.push_back(&shader.AddInput("input_" + std::to_string(i), ShaderUsage::UseUniform));
  }
  const auto& output = shader.AddOutput("output", ShaderUsage::UseUniform);

  // Concatenating along `axis` lays out, in every outer block, one contiguous run per input of
  // `dims_i[axis] * inner` elements. The flat offset alone selects both the input and its position
  // in the output, so iterate in output order and copy each run directly without indices arithmetic.
  // A program covers a group of consecutive inputs whose runs occupy `group_elements` starting at
  // `group_start` within every outer block.
  shader.MainFunctionBody() << shader.GuardAgainstOutOfBoundsWorkgroupSizes("uniforms.output_size")
                            << "  let outer_index = global_idx / uniforms.group_elements;\n"
                            << "  let within_group = global_idx % uniforms.group_elements;\n"
                            << "  let output_offset = outer_index * uniforms.total_segment_elements + "
                               "uniforms.group_start + within_group;\n"
                            << "  var segment_start = 0u;\n";

  for (size_t i = 0; i < input_count; ++i) {
    const std::string segment_size = GetElementAt("uniforms.segment_sizes", i, input_count);
    shader.MainFunctionBody()
        << "  {\n"
        << "    let segment_size = " << segment_size << ";\n"
        << "    if (within_group < segment_start + segment_size) {\n";
    const std::string input_offset = "outer_index * segment_size + within_group - segment_start";
    if (is_int64_) {
      shader.MainFunctionBody()
          << "      "
          << output.SetByOffset("output_offset",
                                inputs[i]->GetByOffset(input_offset, /*use_storage_type=*/true),
                                /*use_storage_type=*/true)
          << "\n";
    } else {
      shader.MainFunctionBody()
          << "      " << output.SetByOffset("output_offset", inputs[i]->GetByOffset(input_offset)) << "\n";
    }
    shader.MainFunctionBody()
        << "      return;\n"
        << "    }\n"
        << "    segment_start += segment_size;\n"
        << "  }\n";
  }

  return Status::OK();
}

Status Concat::ComputeInternal(ComputeContext& context) const {
  uint32_t input_count = context.InputCount();
  InlinedTensorsVector input_tensors;
  input_tensors.reserve(input_count);
  for (uint32_t i = 0; i < input_count; ++i) {
    input_tensors.push_back(context.Input<Tensor>(i));
  }

  Prepare prepare;
  ORT_RETURN_IF_ERROR(PrepareForComputeImpl(&context.KernelContext(), input_tensors, prepare));
  if (prepare.output_num_elements == 0) {
    return Status::OK();
  }

  const size_t axis = static_cast<size_t>(prepare.axis);
  const auto& out_shape = prepare.output_tensor->Shape();
  const int64_t inner_size = out_shape.SizeFromDimension(axis + 1);
  const uint32_t outer_count = onnxruntime::narrow<uint32_t>(out_shape.SizeToDimension(axis));
  bool is_int64 = prepare.output_tensor->DataType() == DataTypeImpl::GetType<int64_t>();

  // Concat is pure data movement, and one thread per element leaves most of the memory bandwidth
  // on the table. Handle four elements per thread whenever every input run is a multiple of four:
  // every offset the shader works with is then expressed in those four-element units. A vec4 must
  // not straddle two inputs, which is why each input's run (`dims_i[axis] * inner`) must be
  // divisible by four. int64 stays scalar - it is already stored as vec2<u32>.
  int components = 1;
  if (!is_int64) {
    bool divisible = true;
    for (const auto& input : prepare.inputs) {
      const auto& shape = input.tensor->Shape();
      if (shape.Size() != 0 && (shape[axis] * inner_size) % 4 != 0) {
        divisible = false;
        break;
      }
    }
    components = divisible ? 4 : 1;
  }

  InlinedVector<const Tensor*> inputs;
  InlinedVector<uint32_t> segment_sizes;
  inputs.reserve(input_count);
  segment_sizes.reserve(input_count);
  uint32_t total_segment_elements = 0;
  for (const auto& input : prepare.inputs) {
    const Tensor* tensor = input.tensor;
    if (tensor->Shape().Size() == 0) {
      continue;
    }
    const uint32_t segment_size = onnxruntime::narrow<uint32_t>(
        (tensor->Shape()[axis] * inner_size) / components);
    inputs.push_back(tensor);
    segment_sizes.push_back(segment_size);
    total_segment_elements += segment_size;
  }

  const uint32_t output_elements = onnxruntime::narrow<uint32_t>(out_shape.Size() / components);
  // Like Split, reserve all segments of the common tensor in every batch.
  const auto& limits = context.DeviceLimits();
  const auto binding_count = [&limits](const Tensor& tensor) {
    return GetStorageBufferSegmentCount(tensor.SizeInBytes(), limits.maxStorageBufferBindingSize);
  };
  const uint64_t output_bindings = binding_count(*prepare.output_tensor);
  uint32_t group_start = 0;
  for (size_t first = 0; first < inputs.size();) {
    uint64_t bindings = output_bindings;
    size_t count = 0;
    uint32_t group_elements = 0;
    for (; first + count < inputs.size(); ++count) {
      const auto input_bindings = binding_count(*inputs[first + count]);
      if (bindings + input_bindings > limits.maxStorageBuffersPerShaderStage) break;
      bindings += input_bindings;
      group_elements += segment_sizes[first + count];
    }
    ORT_RETURN_IF(count == 0, "Concat input and output need ", binding_count(*inputs[first]), " + ",
                  output_bindings, " storage buffer bindings, exceeding maxStorageBuffersPerShaderStage (",
                  limits.maxStorageBuffersPerShaderStage, ").");
    const uint32_t output_size = outer_count * group_elements;

    ConcatProgram program{is_int64};
    for (size_t i = 0; i < count; ++i) {
      const Tensor* input = inputs[first + i];
      program.AddInput({input, ProgramTensorMetadataDependency::Type,
                        TensorShape({onnxruntime::narrow<int64_t>(input->Shape().Size() / components)}),
                        components});
    }
    program.AddOutput({prepare.output_tensor, ProgramTensorMetadataDependency::Type,
                       TensorShape({onnxruntime::narrow<int64_t>(output_elements)}), components})
        .CacheHint(count, components)
        .SetDispatchGroupSize(CeilDiv<uint32_t>(output_size, WORKGROUP_SIZE))
        .AddUniformVariables({output_size, total_segment_elements, group_start, group_elements,
                              gsl::span<const uint32_t>(segment_sizes.data() + first, count)});
    ORT_RETURN_IF_ERROR(context.RunProgram(program));

    group_start += group_elements;
    first += count;
  }

  return Status::OK();
}

}  // namespace webgpu
}  // namespace onnxruntime
