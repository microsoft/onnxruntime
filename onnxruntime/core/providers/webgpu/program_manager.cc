// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <algorithm>
#include <bit>
#include <sstream>
#include <fstream>
#include <memory>
#include <locale>

#include "core/common/common.h"
#include "core/common/safeint.h"
#include "core/common/logging/logging.h"
#include "core/platform/env_var.h"

#include "core/providers/webgpu/program_manager.h"
#include "core/providers/webgpu/shader_helper.h"
#include "core/providers/webgpu/webgpu_context.h"
#include "core/providers/webgpu/webgpu_utils.h"

namespace onnxruntime {
namespace webgpu {

namespace detail {

std::function<void(std::string_view)> CreateShaderDumpFunction(std::string dump_file_path) {
  static std::mutex dump_mutex{};  // one single mutex is shared across all of the shader dump functions
  auto dump_file = std::make_shared<std::ofstream>(dump_file_path.c_str(), std::ios::app);
  return [dump_file = std::move(dump_file)](std::string_view shader_content) {
    std::lock_guard lock{dump_mutex};
    *dump_file << shader_content << "\n";
    dump_file->flush();
  };
}

Status NormalizeDispatchGroupSize(uint32_t& x, uint32_t& y, uint32_t& z, uint32_t limit_per_dimension) {
  ORT_RETURN_IF(x == 0 || y == 0 || z == 0, "Invalid dispatch group size (", x, ", ", y, ", ", z, ")");
  ORT_RETURN_IF(limit_per_dimension == 0, "Invalid WebGPU dispatch limit.");

  // ShaderHelper flattens workgroup IDs into a u32. Reject products outside that range.
  uint32_t xy{}, size{};
  ORT_RETURN_IF(!SafeMultiply(x, y, xy) || !SafeMultiply(xy, z, size),
                "The dispatch group count exceeds uint32_t range.");
  if (x > limit_per_dimension || y > limit_per_dimension || z > limit_per_dimension) {
    double dispatch_avg = std::ceil(std::sqrt(static_cast<double>(size)));
    if (dispatch_avg > limit_per_dimension) {
      dispatch_avg = std::ceil(std::cbrt(static_cast<double>(size)));
      ORT_RETURN_IF(dispatch_avg > limit_per_dimension, "The dispatch group size exceeds WebGPU maximum.");
      const uint32_t side = static_cast<uint32_t>(dispatch_avg);
      uint32_t square{}, cube{};
      ORT_RETURN_IF(!SafeMultiply(side, side, square) || !SafeMultiply(square, side, cube),
                    "The normalized dispatch group count exceeds uint32_t range.");
      x = y = z = side;
    } else {
      const uint32_t side = static_cast<uint32_t>(dispatch_avg);
      uint32_t square{};
      ORT_RETURN_IF(!SafeMultiply(side, side, square),
                    "The normalized dispatch group count exceeds uint32_t range.");
      x = y = side;
      z = 1;
    }
  }
  return Status::OK();
}

Status ShaderCacheValidator::Validate(const std::string& key, std::string_view name, std::string description) {
  std::lock_guard lock{mutex_};
  auto existing = descriptions_.find(key);
  if (existing == descriptions_.end()) {
    descriptions_.emplace(key, std::make_pair(std::string{name}, std::move(description)));
    return Status::OK();
  }
  const auto& [previous_name, previous] = existing->second;
  if (previous == description) {
    return Status::OK();
  }
  const auto difference = std::mismatch(previous.begin(), previous.end(), description.begin(), description.end());
  const auto line = 1 + std::count(previous.begin(), difference.first, '\n');
  return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL,
                         "WebGPU shader cache collision for key \"", key,
                         "\" between programs \"", previous_name, "\" and \"", name,
                         "\". First differing description line: ", line,
                         "\n--- previous shader description ---\n", previous,
                         "\n--- current shader description ---\n", description);
}

}  // namespace detail

ProgramArtifact::ProgramArtifact(std::string program_name,
                                 wgpu::ComputePipeline&& compute_pipeline,
                                 wgpu::BindGroupLayout&& bind_group_layout,
                                 std::vector<int>&& shape_uniform_ranks,
                                 std::vector<uint32_t>&& view_offset_alignments)
    : name{std::move(program_name)},
      compute_pipeline{std::move(compute_pipeline)},
      bind_group_layout{std::move(bind_group_layout)},
      shape_uniform_ranks{std::move(shape_uniform_ranks)},
      view_offset_alignments{std::move(view_offset_alignments)} {}

ProgramManager::ProgramManager(WebGpuContext& webgpu_context)
    : webgpu_context_{webgpu_context} {
  if (onnxruntime::detail::GetEnvironmentVar("ORT_WEBGPU_EP_VALIDATE_SHADER_CACHE") == "1") {
    shader_cache_validator_ = std::make_unique<detail::ShaderCacheValidator>();
  }
  if (std::string dump_file_path = onnxruntime::detail::GetEnvironmentVar("ORT_WEBGPU_EP_SHADER_DUMP_FILE");
      !dump_file_path.empty()) {
    shader_dump_fn_ = detail::CreateShaderDumpFunction(std::move(dump_file_path));
  }
}

Status ProgramManager::NormalizeDispatchGroupSize(uint32_t& x, uint32_t& y, uint32_t& z) const {
  return detail::NormalizeDispatchGroupSize(x, y, z, webgpu_context_.DeviceLimits().maxComputeWorkgroupsPerDimension);
}

uint64_t ProgramManager::CalculateSegmentsForInputsAndOutputs(const ProgramBase& program, std::vector<uint32_t>& inputs_segments, std::vector<uint32_t>& outputs_segments) const {
  inputs_segments.resize(program.Inputs().size(), 0);
  outputs_segments.resize(program.Outputs().size(), 0);

  const uint64_t maxStorageBufferBindingSize = webgpu_context_.DeviceLimits().maxStorageBufferBindingSize;

  uint64_t bindings = 0;
  // Inputs
  for (size_t i = 0; i < program.Inputs().size(); ++i) {
    if (program.InputBufferOwner(i) != i) {
      continue;
    }
    const auto& input = program.Inputs()[i];
    inputs_segments[i] =
        input.tensor ? GetStorageBufferSegmentCount(input.tensor->SizeInBytes(), maxStorageBufferBindingSize) : 1;
    bindings += inputs_segments[i];
  }
  // Outputs
  for (size_t i = 0; i < program.Outputs().size(); ++i) {
    if (program.OutputBufferOwner(i) != i) {
      continue;
    }
    const auto& output = program.Outputs()[i];
    outputs_segments[i] =
        output.tensor ? GetStorageBufferSegmentCount(output.tensor->SizeInBytes(), maxStorageBufferBindingSize) : 1;
    bindings += outputs_segments[i];
  }
  return bindings;
}

namespace {
std::vector<wgpu::BindGroupLayoutEntry> CreateBindGroupLayoutEntries(
    const ProgramBase& program, std::span<const uint32_t> inputs_segments,
    std::span<const uint32_t> outputs_segments, std::span<const int> shape_uniform_ranks) {
  size_t storage_binding_count = 0;
  for (uint32_t segments : inputs_segments) {
    storage_binding_count += segments;
  }
  for (uint32_t segments : outputs_segments) {
    storage_binding_count += segments;
  }
  const bool has_uniform_binding =
      std::any_of(shape_uniform_ranks.begin(), shape_uniform_ranks.end(), [](int rank) { return rank > 0; }) ||
      std::any_of(program.Inputs().cbegin(), program.Inputs().cend(),
                  [](const ProgramInput& input) { return input.is_buffer_view; }) ||
      std::any_of(program.Outputs().cbegin(), program.Outputs().cend(),
                  [](const ProgramOutput& output) { return output.is_buffer_view; }) ||
      std::any_of(program.UniformVariables().cbegin(), program.UniformVariables().cend(),
                  [](const ProgramUniformVariableValue& uniform) { return uniform.length > 0; });

  std::vector<wgpu::BindGroupLayoutEntry> bind_group_layout_entries;
  bind_group_layout_entries.reserve(storage_binding_count + (has_uniform_binding ? 1 : 0));
  uint32_t binding = 0;
  auto append_buffer_bindings = [&bind_group_layout_entries, &binding](std::span<const uint32_t> segments,
                                                                       wgpu::BufferBindingType type) {
    for (uint32_t segment_count : segments) {
      for (uint32_t segment = 0; segment < segment_count; ++segment) {
        wgpu::BindGroupLayoutEntry entry{};
        entry.binding = binding++;
        entry.visibility = wgpu::ShaderStage::Compute;
        entry.buffer.type = type;
        bind_group_layout_entries.push_back(entry);
      }
    }
  };
  append_buffer_bindings(inputs_segments, wgpu::BufferBindingType::ReadOnlyStorage);
  append_buffer_bindings(outputs_segments, wgpu::BufferBindingType::Storage);
  if (has_uniform_binding) {
    wgpu::BindGroupLayoutEntry entry{};
    entry.binding = binding++;
    entry.visibility = wgpu::ShaderStage::Compute;
    entry.buffer.type = wgpu::BufferBindingType::Uniform;
    bind_group_layout_entries.push_back(entry);
  }

  return bind_group_layout_entries;
}

double PipelineConstantValue(const ProgramOverridableConstantValue& constant_override) {
  double value = 0;
  switch (constant_override.type) {
    case ProgramConstantDataType::Bool:
      value = constant_override.boolean ? 1 : 0;
      break;
    case ProgramConstantDataType::Float16:
      // convert f16(MLFloat16) -> f32(float) -> f64(double)
      // because the value of a constant must be a double in WebGPU API, it is expensive to use f16 overridable constants.
      value = constant_override.f16.ToFloat();
      break;
    case ProgramConstantDataType::Float32:
      value = constant_override.f32;
      break;
    case ProgramConstantDataType::Int32:
      value = constant_override.i32;
      break;
    case ProgramConstantDataType::Uint32:
      value = constant_override.u32;
      break;
  }

  return value;
}
}  // namespace

wgpu::PipelineLayout ProgramManager::CreatePipelineLayout(const ProgramBase& program,
                                                          std::span<const uint32_t> inputs_segments,
                                                          std::span<const uint32_t> outputs_segments,
                                                          std::span<const int> shape_uniform_ranks,
                                                          wgpu::BindGroupLayout& bind_group_layout) const {
  auto bind_group_layout_entries = CreateBindGroupLayoutEntries(program, inputs_segments, outputs_segments, shape_uniform_ranks);
  const auto binding = bind_group_layout_entries.size();
  ORT_ENFORCE(binding <= webgpu_context_.DeviceLimits().maxBindingsPerBindGroup,
              "Number of bind group entries (", binding,
              ") exceeds device limit (", webgpu_context_.DeviceLimits().maxBindingsPerBindGroup, ").");

  wgpu::BindGroupLayoutDescriptor bind_group_layout_descriptor{};
  bind_group_layout_descriptor.label = program.Name().c_str();
  bind_group_layout_descriptor.entryCount = bind_group_layout_entries.size();
  bind_group_layout_descriptor.entries = bind_group_layout_entries.data();
  bind_group_layout = webgpu_context_.Device().CreateBindGroupLayout(&bind_group_layout_descriptor);

  wgpu::PipelineLayoutDescriptor pipeline_layout_descriptor{};
  pipeline_layout_descriptor.bindGroupLayoutCount = 1;
  pipeline_layout_descriptor.bindGroupLayouts = &bind_group_layout;
  return webgpu_context_.Device().CreatePipelineLayout(&pipeline_layout_descriptor);
}

Status ProgramManager::GenerateShaderSource(
    const ProgramBase& program, const ProgramMetadata& program_metadata,
    std::span<uint32_t> inputs_segments, std::span<uint32_t> outputs_segments,
    uint32_t normalized_dispatch_x, uint32_t normalized_dispatch_y, uint32_t normalized_dispatch_z,
    std::string& code, std::vector<int>& shape_uniform_ranks,
    std::vector<uint32_t>* view_offset_alignments) const {
  ShaderHelper shader_helper{program,
                             program_metadata,
                             webgpu_context_,
                             inputs_segments,
                             outputs_segments,
                             normalized_dispatch_x,
                             normalized_dispatch_y,
                             normalized_dispatch_z};
  ORT_RETURN_IF_ERROR(shader_helper.Init());

  ORT_RETURN_IF_ERROR(program.GenerateShaderCode(shader_helper));

  // Add indirect buffer as the last shader input when using indirect dispatch.
  if (program.IndirectDispatchTensor() != nullptr) {
    shader_helper.AddInput("indirect_buffer", ShaderUsage::None);
  }

  ORT_RETURN_IF_ERROR(shader_helper.ValidateShapeForInputs());
  ORT_RETURN_IF_ERROR(shader_helper.ValidateShapeForOutputs());
  ORT_RETURN_IF_ERROR(shader_helper.ValidateIndices());

  // code is a large std::string that contains the final shader code
  ORT_RETURN_IF_ERROR(shader_helper.GenerateSourceCode(code, shape_uniform_ranks, view_offset_alignments));
  return Status::OK();
}

Status ProgramManager::RecordShaderDescription(
    const ProgramBase& program, const ProgramMetadata& metadata, std::span<const uint32_t> inputs_segments,
    std::span<const uint32_t> outputs_segments, const std::string& key,
    std::string_view code, std::span<const int> shape_uniform_ranks,
    std::span<const uint32_t> view_offset_alignments) const {
  std::ostringstream description;
  description.imbue(std::locale::classic());
  description << "entry point: main\nbindings:\n";
  for (const auto& entry : CreateBindGroupLayoutEntries(program, inputs_segments, outputs_segments, shape_uniform_ranks)) {
    description << entry.binding << ':' << static_cast<uint32_t>(entry.visibility) << ':'
                << static_cast<uint32_t>(entry.buffer.type) << ':' << entry.buffer.hasDynamicOffset
                << ':' << entry.buffer.minBindingSize << '\n';
  }
  description << "pipeline overrides (exact double bits):\n";
  for (size_t i = 0; i < program.OverridableConstants().size(); ++i) {
    const auto& value = program.OverridableConstants()[i];
    if (value.has_value) {
      description << metadata.overridable_constants[i].name << ':'
                  << std::bit_cast<uint64_t>(PipelineConstantValue(value)) << '\n';
    }
  }
  // These determine host packing; the concrete shapes, offsets and payload bytes do not.
  description << "shape uniform ranks:";
  for (int rank : shape_uniform_ranks) {
    description << ' ' << rank;
  }
  description << "\ninput view offset slots:";
  for (const auto& input : program.Inputs()) {
    description << ' ' << input.is_buffer_view;
  }
  description << "\noutput view offset slots:";
  for (const auto& output : program.Outputs()) {
    description << ' ' << output.is_buffer_view;
  }
  description << "\nview offset alignments:";
  for (uint32_t alignment : view_offset_alignments) {
    description << ' ' << alignment;
  }
  description << "\nuniform payload layout (type:length):\n";
  for (const auto& uniform : program.UniformVariables()) {
    if (uniform.length > 0) {
      description << static_cast<int>(uniform.data_type) << ':' << uniform.length << '\n';
    }
  }
  description << "WGSL:\n"
              << code;
  return shader_cache_validator_->Validate(key, program.Name(), description.str());
}

Status ProgramManager::ValidateShaderCache(
    const ProgramBase& program, std::span<uint32_t> inputs_segments,
    std::span<uint32_t> outputs_segments, const std::string& key,
    uint32_t x, uint32_t y, uint32_t z) const {
  if (!shader_cache_validator_) {
    return Status::OK();
  }
  std::string code;
  std::vector<int> ranks;
  std::vector<uint32_t> alignments;
  ORT_RETURN_IF_ERROR(GenerateShaderSource(program, program.Metadata(), inputs_segments, outputs_segments,
                                           x, y, z, code, ranks, &alignments));
  return RecordShaderDescription(program, program.Metadata(), inputs_segments, outputs_segments, key, code, ranks,
                                 alignments);
}

Status ProgramManager::Build(const ProgramBase& program,
                             const ProgramMetadata& program_metadata,
                             const std::span<uint32_t> inputs_segments,
                             const std::span<uint32_t> outputs_segments,
                             const std::string& program_key,
                             uint32_t normalized_dispatch_x,
                             uint32_t normalized_dispatch_y,
                             uint32_t normalized_dispatch_z,
                             wgpu::BindGroupLayout& bind_group_layout,
                             std::vector<int>& shape_uniform_ranks,
                             wgpu::Future& future,
                             const std::shared_ptr<PipelineCallbackContext>& callback_context,
                             std::vector<uint32_t>* view_offset_alignments) const {
  auto& device = webgpu_context_.Device();
  std::string code;
  std::vector<uint32_t> local_view_offset_alignments;
  std::vector<uint32_t>* active_view_offset_alignments =
      view_offset_alignments != nullptr ? view_offset_alignments : &local_view_offset_alignments;
  ORT_RETURN_IF_ERROR(GenerateShaderSource(program, program_metadata, inputs_segments, outputs_segments,
                                           normalized_dispatch_x, normalized_dispatch_y, normalized_dispatch_z,
                                           code, shape_uniform_ranks, active_view_offset_alignments));
  if (shader_cache_validator_) {
    ORT_RETURN_IF_ERROR(RecordShaderDescription(program, program_metadata, inputs_segments, outputs_segments,
                                                program_key, code, shape_uniform_ranks,
                                                *active_view_offset_alignments));
  }
  auto pipeline_layout = CreatePipelineLayout(program, inputs_segments, outputs_segments,
                                              shape_uniform_ranks, bind_group_layout);

  // Dump shader code, if requested. It is dumped to `shader_dump_fn_` if set or VERBOSE logging otherwise.
  {
    const auto shader_content = [this, &program, &program_key, &code]() {
      // Generated WGSL source depends on these device settings as well as the program key.
      const auto configuration = MakeStringWithClassicLocale(
          "subgroups=", webgpu_context_.DeviceHasFeature(wgpu::FeatureName::Subgroups),
          ";subgroup_matrix=", webgpu_context_.DeviceHasFeature(wgpu::FeatureName::ChromiumExperimentalSubgroupMatrix),
          ";max_storage_buffer_binding_size=", webgpu_context_.DeviceLimits().maxStorageBufferBindingSize);
      const auto header = MakeString("=== WebGPU Shader code [", program.Name(),
                                     ", Configuration=\"", configuration,
                                     "\", Key=\"", program_key, "\"]");
      return MakeString("\n", header, " Start ===\n\n", code, "\n", header, " End ===\n");
    };

    if (shader_dump_fn_) {
      shader_dump_fn_(shader_content());
    } else {
      LOGS_DEFAULT(VERBOSE) << shader_content();
    }
  }

  wgpu::ShaderSourceWGSL wgsl_source{};
  wgsl_source.code = code.c_str();

  wgpu::ShaderModuleDescriptor descriptor{};
  descriptor.nextInChain = &wgsl_source;
  descriptor.label = program.Name().c_str();

  auto shader_module = device.CreateShaderModule(&descriptor);

  // TODO: a new cache hierarchy for constants.
  //
  // Explanation:
  // Currently, we use Uniforms for dynamic data. This helps to reduce the number of program artifacts.
  //
  // "dynamic data" here means the data the determined at runtime, such as the shape of the input tensor.
  //
  // However, some programs may not necessarily depend on dynamic data. For example, "Clip" may depend on the value of "min" and "max".
  // We are using uniforms for the value of "min" and "max" in the current implementation, but usually "min" and "max" are determined
  // earlier because they are either from Attributes or from the initializers of the model.
  //
  // Questions:
  // - can we use one instance of ShaderModule to create multiple ComputePipeline?
  // - is there any benefit to do so compared to the current implementation?
  //

  // process overridable constants if available
  size_t constant_count = program.OverridableConstants().size();

  // making a copy of the constant names is required because they are stored as std::string_view in the program
  // metadata. A value of std::string_view is not guaranteed to be a C-style string (null-terminated) and hence
  // cannot be used directly in the WebGPU API (which expects a const char*).
  std::vector<std::string> constant_names;
  constant_names.reserve(constant_count);
  std::vector<wgpu::ConstantEntry> constant_entries;
  constant_entries.reserve(constant_count);
  for (size_t i = 0; i < constant_count; ++i) {
    const auto& constant_override = program.OverridableConstants()[i];
    const auto& constant_def = program_metadata.overridable_constants[i];

    if (constant_override.has_value) {
      const double value = PipelineConstantValue(constant_override);

      const auto& name_string = constant_names.emplace_back(constant_def.name);
      wgpu::ConstantEntry entry{};
      entry.key = name_string.c_str();
      entry.value = value;
      constant_entries.push_back(std::move(entry));
    }
  }

  wgpu::ComputeState compute_state{};
  compute_state.module = shader_module;
  compute_state.entryPoint = "main";
  if (!constant_entries.empty()) {
    compute_state.constants = constant_entries.data();
    compute_state.constantCount = constant_entries.size();
  }

  wgpu::ComputePipelineDescriptor pipeline_descriptor{};
  pipeline_descriptor.layout = pipeline_layout;
  pipeline_descriptor.compute = compute_state;
#ifndef NDEBUG  // if debug build
  pipeline_descriptor.label = program.Name().c_str();
#endif

  auto pipeline_callback =
      [context = callback_context](wgpu::CreatePipelineAsyncStatus status, wgpu::ComputePipeline pipeline,
                                   wgpu::StringView message) noexcept {
        if (status == wgpu::CreatePipelineAsyncStatus::Success) {
          context->pipeline = std::move(pipeline);
        } else {
          context->status = ORT_MAKE_STATUS(ONNXRUNTIME, FAIL,
                                            "Failed to create a WebGPU compute pipeline: ",
                                            std::string_view{message});
        }
      };

  future = device.CreateComputePipelineAsync(
      &pipeline_descriptor,
      wgpu::CallbackMode::WaitAnyOnly,
      std::move(pipeline_callback));
  return Status::OK();
}

const ProgramArtifact* ProgramManager::Get(const std::string& key) const {
  std::lock_guard<std::mutex> lock(programs_mutex_);
  auto result = programs_.find(key);
  if (result != programs_.end()) {
    return &result->second;
  }

  return nullptr;
}

const ProgramArtifact* ProgramManager::Set(const std::string& key, ProgramArtifact&& program) {
  std::lock_guard<std::mutex> lock(programs_mutex_);
  return &(programs_.emplace(key, std::move(program)).first->second);
}

}  // namespace webgpu
}  // namespace onnxruntime
