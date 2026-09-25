// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "core/providers/webgpu/compute_context.h"

#include <algorithm>
#include <limits>

#include "core/common/inlined_containers.h"
#include "core/framework/tensor.h"
#include "core/providers/webgpu/shader_helper.h"
#include "core/providers/webgpu/webgpu_execution_provider.h"
#include "core/providers/webgpu/webgpu_utils.h"

#if defined(ORT_USE_EP_API_ADAPTERS)
#include "core/providers/webgpu/ep/runtime_compatibility.h"
#endif

namespace onnxruntime {
namespace webgpu {

namespace {

class PackInputProgram final : public Program<PackInputProgram> {
 public:
  PackInputProgram() : Program{"PackInput"} {}
  Status GenerateShaderCode(ShaderHelper& shader) const override {
    const auto& input = shader.AddInput("input", ShaderUsage::None);
    const auto& output = shader.AddOutput("output", ShaderUsage::None);
    shader.MainFunctionBody()
        << shader.GuardAgainstOutOfBoundsWorkgroupSizes("uniforms.size")
        << output.SetByOffset("global_idx + uniforms.offset", input.GetByOffset("global_idx", true), true) << ";\n";
    return Status::OK();
  }
  WEBGPU_PROGRAM_DEFINE_UNIFORM_VARIABLES({"size", ProgramUniformVariableDataType::Uint32},
                                          {"offset", ProgramUniformVariableDataType::Uint32});
};

// Use dispatch-local bindings. The operator still supplies the shader generator
// and keeps its original inputs for subsequent dispatches and error paths.
class PackedProgram final : public details::ProgramWrapper {
 public:
  explicit PackedProgram(const ProgramBase& original) : ProgramWrapper{original}, original_{original} {}
  Status GenerateShaderCode(ShaderHelper& shader) const override {
    return original_.GenerateShaderCode(shader);
  }

 private:
  const ProgramBase& original_;
};

struct PackingGroup {
  InlinedVector<size_t> indices;
  uint64_t elements = 0;
};

uint64_t StorageElements(const ProgramInput& input) {
  return CeilDiv(static_cast<uint64_t>(input.tensor->Shape().Size()),
                 static_cast<uint64_t>(NumberOfComponents(input.var_type)));
}

// Plan before dispatching any copies. Sorting by size avoids copying a large
// input when two small parameters already save enough bindings.
Status PlanPacking(const ProgramBase& program, const wgpu::Limits& limits, uint64_t bindings,
                   InlinedVector<PackingGroup>& plan) {
  const auto& inputs = program.Inputs();
  const uint64_t limit = limits.maxStorageBuffersPerShaderStage;
  const uint64_t segment_size = limits.maxStorageBufferBindingSize;
  InlinedVector<size_t> candidates;
  for (size_t i = 0; i < inputs.size(); ++i) {
    const auto& input = inputs[i];
    // The copy layout assumes a whole number of bytes per tensor element.
    if (input.can_pack && !input.is_buffer_view && input.tensor && input.tensor != program.IndirectDispatchTensor() &&
        input.var_type != ProgramVariableDataType::InvalidType && input.var_type != ProgramVariableDataType::Int4x8 &&
        input.var_type != ProgramVariableDataType::Uint4x8 && input.tensor->SizeInBytes() != 0) {
      candidates.push_back(i);
    }
  }
  std::stable_sort(candidates.begin(), candidates.end(), [&](size_t a, size_t b) {
    return inputs[a].tensor->SizeInBytes() < inputs[b].tensor->SizeInBytes();
  });

  uint64_t remaining = bindings;
  while (remaining > limit && !candidates.empty()) {
    const auto& first = inputs[candidates.front()];
    const uint64_t element_size = NumberOfComponents(first.var_type) * first.tensor->DataType()->Size();
    PackingGroup group;
    uint64_t saving = 0;
    uint64_t original = 0;
    // Keep each compatible group in size order and consume it in one pass.
    const auto end = std::stable_partition(candidates.begin(), candidates.end(), [&](size_t index) {
      const auto& input = inputs[index];
      return input.var_type == first.var_type && input.tensor->DataType() == first.tensor->DataType();
    });
    for (auto it = candidates.begin(); it != end; ++it) {
      const auto& input = inputs[*it];
      const uint64_t elements = group.elements + StorageElements(input);
      if (elements > std::numeric_limits<uint32_t>::max() || elements > limits.maxBufferSize / element_size) {
        break;
      }
      const auto src = GetStorageBufferSegmentCount(input.tensor->SizeInBytes(), segment_size);
      const auto dst = GetStorageBufferSegmentCount(elements * element_size, segment_size);
      // Each copy reads one source and writes the entire destination binding set.
      if (static_cast<uint64_t>(src) + dst > limit) break;
      group.indices.push_back(*it);
      group.elements = elements;
      original += src;
      saving = original > dst ? original - dst : 0;
      if (saving >= remaining - limit) break;
    }
    // If even the smallest input cannot be copied, neither can larger ones of this type.
    candidates.erase(candidates.begin(), group.indices.empty() ? end : candidates.begin() + group.indices.size());
    if (saving > 0) {
      remaining -= saving;
      plan.push_back(std::move(group));
    }
  }
  ORT_RETURN_IF(remaining > limit, "Program ", program.Name(), " needs ", bindings,
                " storage bindings (", remaining, " after eligible input packing), exceeding ",
                "maxStorageBuffersPerShaderStage (", limit, ").");
  return Status::OK();
}

}  // namespace

Status ComputeContextBase::RunWithPackedInputs(const ProgramBase& program, uint64_t bindings) {
  InlinedVector<PackingGroup> plan;
  ORT_RETURN_IF_ERROR(PlanPacking(program, DeviceLimits(), bindings, plan));

  PackedProgram packed_program{program};
  InlinedVector<Tensor> buffers;
  buffers.reserve(plan.size());  // Views keep pointers to these tensors through the final dispatch.
  for (const auto& group : plan) {
    const auto& first = program.Inputs()[group.indices.front()];
    const int components = NumberOfComponents(first.var_type);
    auto& packed = buffers.emplace_back(
        CreateGPUTensor(first.tensor->DataType(), TensorShape{narrow<int64_t>(group.elements * components)}));
    uint32_t offset = 0;
    for (size_t index : group.indices) {
      const auto& input = program.Inputs()[index];
      const auto size = narrow<uint32_t>(StorageElements(input));
      PackInputProgram copy;
      copy.AddInput({input.tensor, ProgramTensorMetadataDependency::Type, ProgramInput::Flatten, components})
          .AddOutput({&packed, ProgramTensorMetadataDependency::None, ProgramOutput::Flatten, components})
          .SetDispatchGroupSize((size - 1) / WORKGROUP_SIZE + 1)
          .AddUniformVariables({size, offset});
      // Compute copies participate in graph capture, including replay with new inputs.
      ORT_RETURN_IF_ERROR(RunProgram(copy));
      packed_program.inputs_[index] = ProgramInput::BufferView(
          &packed, input.dependency, input.use_override_shape ? input.override_shape : input.tensor->Shape(),
          offset, components);
      offset += size;
    }
  }
  // Recompute the actual binding layout before generating the pipeline and cache key.
  return RunProgram(packed_program);
}

ComputeContextBase::ComputeContextBase(WebGpuContext& webgpu_context,
                                       const WebGpuExecutionProvider& ep,
                                       const OpKernel& op_kernel)
    : webgpu_context_{webgpu_context},
      ep_{ep},
      op_kernel_{op_kernel} {
}

const webgpu::BufferManager& ComputeContextBase::BufferManagerAccessor::Get(const ComputeContextBase& context) {
  return context.ep_.BufferManager();
}

CommandRecordingState& ComputeContextBase::BufferManagerAccessor::GetRecording(const ComputeContextBase& context) {
  return context.ep_.Recording();
}

ComputeContext::ComputeContext(WebGpuContext& webgpu_context,
                               const WebGpuExecutionProvider& ep,
                               const OpKernel& op_kernel,
                               OpKernelContext& kernel_context)
    : ComputeContextBase(webgpu_context, ep, op_kernel) {
  kernel_context_ = &kernel_context;
}

// Native test targets also include compute_context.h but do not use the EP adapter types.
Tensor ComputeContextBase::CreateGPUTensor(MLDataType data_type, const TensorShape& shape) {
  if (!kernel_context_) {
    // Initializer prepacking runs without an execution frame.
    return {data_type, shape, ep_.PrepackAllocator()};
  }
  AllocatorPtr allocator;
  ORT_THROW_IF_ERROR(kernel_context_->GetTempSpaceAllocator(&allocator));
#if defined(ORT_USE_EP_API_ADAPTERS)
  if (ep::UseSerializedExecutionMode()) {
    return {data_type, shape, allocator};
  }
  const size_t bytes = Tensor::CalculateTensorStorageSize(data_type, shape);
  // For performance, use the kernel's stream: plain Alloc during Run immediately flushes cached-buffer
  // clears, causing frequent submissions when scratch allocations reuse cached buffers.
  // A null stream still falls back to plain Alloc's immediate-submission policy.
  auto buffer = IAllocator::MakeUniquePtr<void>(
      allocator, bytes, false, reinterpret_cast<Stream*>(kernel_context_->GetSyncStream()));
  Tensor tensor(data_type, shape, buffer.get(), allocator);
  buffer.release();
  return tensor;
#else
  return {data_type, shape, allocator};
#endif
}

}  // namespace webgpu
}  // namespace onnxruntime
