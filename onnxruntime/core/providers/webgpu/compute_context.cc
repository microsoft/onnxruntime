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

// Matrix loads require a single segment and word-aligned f16 offsets. The shader
// generator only discovers those loads after planning, so honor both constraints here.
uint64_t AlignedOffset(uint64_t elements, ProgramVariableDataType type) {
  return type == ProgramVariableDataType::Float16 ? elements + (elements % 2) : elements;
}

bool CanPack(const ProgramBase& program, const ProgramInput& input) {
  if (!input.allow_packing || input.is_buffer_view || !input.tensor || input.tensor->SizeInBytes() == 0 ||
      input.var_type == ProgramVariableDataType::InvalidType || input.var_type == ProgramVariableDataType::Int4x8 ||
      input.var_type == ProgramVariableDataType::Uint4x8) {
    return false;
  }

  // Distinct tensor objects can refer to the same WebGPU buffer.
  const auto* buffer = input.tensor->DataRaw();
  const auto* indirect = program.IndirectDispatchTensor();
  if (indirect && indirect->DataRaw() == buffer) return false;
  return std::none_of(program.Outputs().begin(), program.Outputs().end(), [buffer](const ProgramOutput& output) {
    return output.tensor && output.tensor->DataRaw() == buffer;
  });
}

// Plan before dispatching any copies. Consider small parameters first so that a
// compatible pair of small inputs wins over a large weight or cache tensor.
Status PlanPacking(const ProgramBase& program, const wgpu::Limits& limits, uint64_t bindings,
                   InlinedVector<PackingGroup>& plan) {
  const auto& inputs = program.Inputs();
  const uint64_t limit = limits.maxStorageBuffersPerShaderStage;
  const uint64_t max_bytes = std::min(limits.maxStorageBufferBindingSize, limits.maxBufferSize);
  InlinedVector<size_t> candidates;
  // A packing copy itself needs one source and one destination binding.
  for (size_t i = 0; limit >= 2 && i < inputs.size(); ++i) {
    if (CanPack(program, inputs[i]) && inputs[i].tensor->SizeInBytes() <= max_bytes) {
      candidates.push_back(i);
    }
  }
  std::stable_sort(candidates.begin(), candidates.end(), [&](size_t a, size_t b) {
    return inputs[a].tensor->SizeInBytes() < inputs[b].tensor->SizeInBytes();
  });

  uint64_t remaining = bindings;
  for (size_t index : candidates) {
    const auto& input = inputs[index];
    const uint64_t bytes = NumberOfComponents(input.var_type) * input.tensor->DataType()->Size();
    const uint64_t capacity = std::min<uint64_t>(max_bytes / bytes, std::numeric_limits<uint32_t>::max());
    const uint64_t size = StorageElements(input);
    auto group = std::find_if(plan.begin(), plan.end(), [&](const PackingGroup& candidate) {
      const auto& first = inputs[candidate.indices.front()];
      return first.var_type == input.var_type && first.tensor->DataType() == input.tensor->DataType() &&
             AlignedOffset(candidate.elements, input.var_type) + size <= capacity;
    });
    if (group == plan.end()) {
      // A new group must have room for another input at least this large.
      if (plan.size() < limit && AlignedOffset(size, input.var_type) + size <= capacity) {
        plan.push_back({{index}, size});
      }
      continue;
    }
    group->indices.push_back(index);
    group->elements = AlignedOffset(group->elements, input.var_type) + size;
    if (--remaining <= limit) break;
  }
  plan.erase(std::remove_if(plan.begin(), plan.end(), [](const PackingGroup& group) {
               return group.indices.size() < 2;
             }),
             plan.end());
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
    uint64_t offset = 0;
    for (size_t index : group.indices) {
      const auto& input = program.Inputs()[index];
      const auto size = narrow<uint32_t>(StorageElements(input));
      offset = AlignedOffset(offset, input.var_type);
      PackInputProgram copy;
      copy.AddInput({input.tensor, ProgramTensorMetadataDependency::Type, ProgramInput::Flatten, components})
          .AddOutput({&packed, ProgramTensorMetadataDependency::None, ProgramOutput::Flatten, components})
          .SetDispatchGroupSize((size - 1) / WORKGROUP_SIZE + 1)
          .AddUniformVariables({size, narrow<uint32_t>(offset)});
      // Compute copies participate in graph capture, including replay with new inputs.
      ORT_RETURN_IF_ERROR(RunProgram(copy));
      packed_program.inputs_[index] = ProgramInput::BufferView(
          &packed, input.dependency, input.use_override_shape ? input.override_shape : input.tensor->Shape(),
          narrow<uint32_t>(offset), components);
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
