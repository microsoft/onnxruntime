// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "core/providers/webgpu/compute_context.h"

#include <algorithm>
#include <limits>
#include <string>
#include <utility>

#include "core/common/inlined_containers.h"
#include "core/framework/tensor.h"
#include "core/providers/webgpu/shader_helper.h"
#include "core/providers/webgpu/shader_variable.h"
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
    const size_t count = Inputs().size();
    InlinedVector<const ShaderVariableHelper*> inputs;
    inputs.reserve(count);
    for (size_t i = 0; i < count; ++i) {
      inputs.push_back(&shader.AddInput("src" + std::to_string(i), ShaderUsage::None));
    }
    const auto& output = shader.AddOutput("packed", ShaderUsage::None);
    auto& body = shader.MainFunctionBody();
    body << shader.GuardAgainstOutOfBoundsWorkgroupSizes("uniforms.size")
         << "let dst = global_idx + " << GetElementAt("uniforms.starts", 0, count) << ";\n";
    // Check both ends so padding between aligned FP16 views never reads a source.
    for (size_t i = 0; i < count; ++i) {
      body << "{ let start = " << GetElementAt("uniforms.starts", i, count) << ";\n"
           << "  if (dst >= start && dst < " << GetElementAt("uniforms.ends", i, count) << ") {\n"
           << output.SetByOffset("dst", inputs[i]->GetByOffset("dst - start", true), true)
           << "\n    return;\n  }\n}\n";
    }
    return Status::OK();
  }
  WEBGPU_PROGRAM_DEFINE_UNIFORM_VARIABLES({"size", ProgramUniformVariableDataType::Uint32},
                                          {"starts", ProgramUniformVariableDataType::Uint32},
                                          {"ends", ProgramUniformVariableDataType::Uint32});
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

// Use spare capacity in an already segmented input when ordinary packing
// falls one binding short. Never add segments to the larger input.
bool TryPackSegmentedPair(const ProgramBase& program, const wgpu::Limits& limits,
                          const InlinedVector<size_t>& candidates, InlinedVector<PackingGroup>& plan) {
  const auto& inputs = program.Inputs();
  const uint64_t segment_size = limits.maxStorageBufferBindingSize;
  for (size_t i : candidates) {
    if (std::any_of(plan.begin(), plan.end(), [i](const PackingGroup& group) {
          return std::find(group.indices.begin(), group.indices.end(), i) != group.indices.end();
        })) {
      continue;
    }

    const auto& small_input = inputs[i];
    const uint64_t bytes = NumberOfComponents(small_input.var_type) * small_input.tensor->DataType()->Size();
    const uint64_t offset = AlignedOffset(StorageElements(small_input), small_input.var_type);
    for (size_t j = 0; j < inputs.size(); ++j) {
      const auto& large = inputs[j];
      if (large.var_type != small_input.var_type || !CanPack(program, large) ||
          large.tensor->DataType() != small_input.tensor->DataType() || large.tensor->SizeInBytes() <= segment_size) {
        continue;
      }
      const uint64_t segments = GetStorageBufferSegmentCount(large.tensor->SizeInBytes(), segment_size);
      const uint64_t elements = offset + StorageElements(large);
      // The copy binds both sources and all destination segments simultaneously.
      if (2 * segments + 1 <= limits.maxStorageBuffersPerShaderStage &&
          elements <= std::numeric_limits<uint32_t>::max() && elements <= limits.maxBufferSize / bytes &&
          GetStorageBufferSegmentCount(elements * bytes, segment_size) == segments) {
        plan.push_back({{i, j}, elements});
        return true;
      }
    }
  }
  return false;
}

uint64_t PackSingleSegmentInputs(const ProgramBase& program, const wgpu::Limits& limits, uint64_t bindings,
                                 const InlinedVector<size_t>& candidates, bool largest_first,
                                 InlinedVector<PackingGroup>& plan) {
  const auto& inputs = program.Inputs();
  const uint64_t limit = limits.maxStorageBuffersPerShaderStage;
  const uint64_t max_bytes = std::min(limits.maxStorageBufferBindingSize, limits.maxBufferSize);
  uint64_t remaining = bindings;
  for (size_t i = 0; i < candidates.size(); ++i) {
    const size_t index = candidates[largest_first ? candidates.size() - 1 - i : i];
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
      // In ascending order every remaining partner is at least this large.
      if (plan.size() < limit && (largest_first || AlignedOffset(size, input.var_type) + size <= capacity)) {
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
  return remaining;
}

// Plan before dispatching any copies. Prefer smaller inputs to minimize the bytes copied.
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

  const auto try_finish_plan = [&](uint64_t count, InlinedVector<PackingGroup>& groups) {
    return count <= limit || (count == limit + 1 && program.SupportsSegmentedInputPacking() &&
                              TryPackSegmentedPair(program, limits, candidates, groups));
  };

  const uint64_t remaining = PackSingleSegmentInputs(program, limits, bindings, candidates, false, plan);
  if (remaining > limit && !plan.empty()) {
    // Pairing small inputs with larger ones can recover several bindings.
    // Retry once, keeping the original plan on failure.
    InlinedVector<PackingGroup> retry;
    const uint64_t retry_remaining = PackSingleSegmentInputs(program, limits, bindings, candidates, true, retry);
    if (try_finish_plan(retry_remaining, retry)) {
      plan = std::move(retry);
      return Status::OK();
    }
  }
  if (!try_finish_plan(remaining, plan)) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, NOT_IMPLEMENTED, "Program ", program.Name(), " needs ", bindings,
                           " storage bindings (", remaining, " after eligible input packing), exceeding ",
                           "maxStorageBuffersPerShaderStage (", limit, ").");
  }
  return Status::OK();
}

}  // namespace

Status ComputeContext::ValidateStorageBindings(const ProgramBase& program) const {
  std::vector<uint32_t> inputs, outputs;
  const auto bindings = webgpu_context_.program_mgr_->CalculateSegmentsForInputsAndOutputs(program, inputs, outputs);
  if (bindings <= DeviceLimits().maxStorageBuffersPerShaderStage) return Status::OK();
  InlinedVector<PackingGroup> plan;
  return PlanPacking(program, DeviceLimits(), bindings, plan);
}

Status ComputeContextBase::RunWithPackedInputs(const ProgramBase& program, uint64_t bindings) {
  InlinedVector<PackingGroup> plan;
  ORT_RETURN_IF_ERROR(PlanPacking(program, DeviceLimits(), bindings, plan));

  // Ordinary groups bind one destination and one binding per source.
  // A segmented pair is already checked against the full copy budget.
  const size_t max_sources = DeviceLimits().maxStorageBuffersPerShaderStage - 1;
  PackedProgram packed_program{program};
  InlinedVector<Tensor> buffers;
  buffers.reserve(plan.size());  // Views keep pointers to these tensors through the final dispatch.
  for (const auto& group : plan) {
    const auto& first = program.Inputs()[group.indices.front()];
    const int components = NumberOfComponents(first.var_type);
    auto& packed = buffers.emplace_back(
        CreateGPUTensor(first.tensor->DataType(), TensorShape{narrow<int64_t>(group.elements * components)}));
    uint64_t offset = 0;
    for (size_t begin = 0; begin < group.indices.size();) {
      const size_t end = std::min(group.indices.size(), begin + max_sources);
      PackInputProgram copy;
      InlinedVector<uint32_t> starts, ends;
      for (size_t j = begin; j < end; ++j) {
        const size_t index = group.indices[j];
        const auto& input = program.Inputs()[index];
        offset = AlignedOffset(offset, input.var_type);
        starts.push_back(narrow<uint32_t>(offset));
        offset += StorageElements(input);
        ends.push_back(narrow<uint32_t>(offset));
        copy.AddInput({input.tensor, ProgramTensorMetadataDependency::Type, ProgramInput::Flatten, components});
        packed_program.inputs_[index] = ProgramInput::BufferView(
            &packed, input.dependency, input.use_override_shape ? input.override_shape : input.tensor->Shape(),
            starts.back(), components);
      }
      const uint32_t size = ends.back() - starts.front();
      copy.AddOutput({&packed, ProgramTensorMetadataDependency::None, ProgramOutput::Flatten, components})
          .CacheHint(starts.size())
          .SetDispatchGroupSize(CeilDiv(size, static_cast<uint32_t>(WORKGROUP_SIZE)))
          .AddUniformVariables({size, gsl::span<const uint32_t>(starts.data(), starts.size()),
                                gsl::span<const uint32_t>(ends.data(), ends.size())});
      // Compute copies participate in graph capture, including replay with new inputs.
      ORT_RETURN_IF_ERROR(RunProgram(copy));
      begin = end;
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
