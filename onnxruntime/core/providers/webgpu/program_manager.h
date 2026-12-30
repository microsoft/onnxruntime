// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <functional>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "core/providers/webgpu/webgpu_external_header.h"

#include "core/common/common.h"
#include "core/common/inlined_containers.h"

#include "core/providers/webgpu/program.h"

namespace onnxruntime {
class Tensor;

namespace webgpu {
class WebGpuContext;

namespace detail {
std::function<void(std::string_view)> CreateShaderDumpFunction(std::string dump_file_path);
Status NormalizeDispatchGroupSize(uint32_t& x, uint32_t& y, uint32_t& z, uint32_t limit_per_dimension);

// Diagnostic observations include pending builds and are shared by all sessions on this manager.
class ShaderCacheValidator {
 public:
  ShaderCacheValidator() = default;
  ORT_DISALLOW_COPY_ASSIGNMENT_AND_MOVE(ShaderCacheValidator);

  Status Validate(const std::string& key, std::string_view name, std::string description);

 private:
  std::mutex mutex_;
  InlinedHashMap<std::string, std::pair<std::string, std::string>> descriptions_;
};
}  // namespace detail

// Shared by the pending build and Dawn's one-shot callback. Dropping a build after a failed
// wait must not destroy the state before callback completion or cancellation.
struct PipelineCallbackContext {
  wgpu::ComputePipeline pipeline;
  Status status;
};

class ProgramArtifact {
 public:
  ProgramArtifact(std::string program_name,
                  wgpu::ComputePipeline&& compute_pipeline,
                  wgpu::BindGroupLayout&& bind_group_layout,
                  std::vector<int>&& shape_uniform_ranks,
                  std::vector<uint32_t>&& view_offset_alignments = {});

  const std::string name;
  const wgpu::ComputePipeline compute_pipeline;
  const wgpu::BindGroupLayout bind_group_layout;
  const std::vector<int> shape_uniform_ranks;
  const std::vector<uint32_t> view_offset_alignments;

  ProgramArtifact(ProgramArtifact&&) = default;
  ProgramArtifact& operator=(ProgramArtifact&&) = delete;

 private:
  ORT_DISALLOW_COPY_AND_ASSIGNMENT(ProgramArtifact);
};

class ProgramManager {
 public:
  ProgramManager(WebGpuContext& webgpu_context);

  // May pad the grid. Both the logical and normalized counts must fit a u32 workgroup index.
  Status NormalizeDispatchGroupSize(uint32_t& x, uint32_t& y, uint32_t& z) const;
  uint64_t CalculateSegmentsForInputsAndOutputs(const ProgramBase& program, std::vector<uint32_t>& inputs_segments, std::vector<uint32_t>& outputs_segments) const;

  bool IsShaderCacheValidationEnabled() const { return shader_cache_validator_ != nullptr; }
  Status ValidateShaderCache(const ProgramBase& program,
                             std::span<uint32_t> inputs_segments,
                             std::span<uint32_t> outputs_segments,
                             const std::string& key, uint32_t x, uint32_t y, uint32_t z) const;

  // Starts building a compute pipeline for `program` and returns immediately. The compiled pipeline
  // is delivered via `callback_context->pipeline` once `future` completes. The callback retains
  // its own reference to the result state, including when the caller abandons a failed wait.
  Status Build(const ProgramBase& program,
               const ProgramMetadata& metadata,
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
               std::vector<uint32_t>* view_offset_alignments = nullptr) const;
  // Pipeline cache lookup / insert. These operations are shared across sessions, so both
  // are serialized. Build() is deliberately not: callers invoke it between Get() and Set(), which
  // keeps shader compilation - by far the expensive part - outside the lock. Two sessions racing
  // on the same key therefore compile it twice; Set() keeps the first artifact and the loser is
  // discarded, so the only cost is the duplicated compile.
  //
  // The pointer stays valid after the lock is released: this map is insert-only and
  // std::unordered_map keeps element references stable across rehash.
  const ProgramArtifact* Get(const std::string& key) const;
  const ProgramArtifact* Set(const std::string& key, ProgramArtifact&& program);

 private:
  Status GenerateShaderSource(const ProgramBase& program, const ProgramMetadata& metadata,
                              std::span<uint32_t> inputs_segments,
                              std::span<uint32_t> outputs_segments,
                              uint32_t x, uint32_t y, uint32_t z,
                              std::string& code, std::vector<int>& shape_uniform_ranks,
                              std::vector<uint32_t>* view_offset_alignments = nullptr) const;
  Status RecordShaderDescription(const ProgramBase& program, const ProgramMetadata& metadata,
                                 std::span<const uint32_t> inputs_segments,
                                 std::span<const uint32_t> outputs_segments,
                                 const std::string& key, std::string_view code,
                                 std::span<const int> shape_uniform_ranks,
                                 std::span<const uint32_t> view_offset_alignments) const;

  wgpu::PipelineLayout CreatePipelineLayout(const ProgramBase& program,
                                            std::span<const uint32_t> inputs_segments,
                                            std::span<const uint32_t> outputs_segments,
                                            std::span<const int> shape_uniform_ranks,
                                            wgpu::BindGroupLayout& bind_group_layout) const;

  mutable std::mutex programs_mutex_;
  std::unordered_map<std::string, ProgramArtifact> programs_;
  WebGpuContext& webgpu_context_;

  std::function<void(std::string_view)> shader_dump_fn_;
  std::unique_ptr<detail::ShaderCacheValidator> shader_cache_validator_;
};

}  // namespace webgpu
}  // namespace onnxruntime
