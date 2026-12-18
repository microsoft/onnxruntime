// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "core/providers/webgpu/webgpu_supported_types.h"
#include "core/providers/webgpu/shader_helper.h"
#include "core/providers/webgpu/llm/rotary_embedding.h"
#include "core/providers/webgpu/shader_helper.h"
#include "core/providers/webgpu/generator/range.h"

namespace onnxruntime {
namespace webgpu {

Status RotaryEmbeddingProgram::GenerateShaderCode(ShaderHelper& shader) const {
  const auto& input = shader.AddInput("input", ShaderUsage::UseUniform);
  // The second input is either seqlens (use_seqlens_for_position_) or position_ids (legacy path).
  // Declared here so the input order matches the caller's AddInputs order:
  // [input, seqlens|position_ids, cos_cache, sin_cache].
  const auto& position_ids_or_seqlens = use_seqlens_for_position_
                                            ? shader.AddInput("seqlens", ShaderUsage::UseUniform)
                                            : shader.AddInput("position_ids", ShaderUsage::UseUniform);
  const auto& cos_cache = shader.AddInput("cos_cache", ShaderUsage::UseUniform);
  const auto& sin_cache = shader.AddInput("sin_cache", ShaderUsage::UseUniform);
  const auto& output = shader.AddOutput("output", ShaderUsage::UseUniform);
  const auto interleaved_str = interleaved_ ? "true" : "false";
  if (use_seqlens_for_position_) {
    // Seqlens path (GQA): inputs are [input, seqlens, cos_cache, sin_cache].
    // Compute per-batch past_seqlen from seqlens[batch_idx] = total_seqlen - 1.
    shader.MainFunctionBody() << "  let half_rotary_emb_dim = uniforms.cos_cache_shape[1];\n"
                                 "  let bsnh = global_idx / uniforms.global_stride % uniforms.global_shape;\n"
                                 "  let size = uniforms.global_shape[0] * uniforms.global_stride[0];\n"
                                 "  if (global_idx >= size) { return; }\n"
                                 "  if (bsnh[3] < half_rotary_emb_dim) {\n"
                                 "    let batch_idx = bsnh[0];\n"
                              << "    let seqlen_i = " << position_ids_or_seqlens.GetByOffset("batch_idx") << ";\n"
                              << "    let seqlen = u32(seqlen_i);\n"
                                 "    let total_seqlen = seqlen + 1u;\n"
                                 "    // Right-padded batches with prompt shorter than global_shape[1] would underflow u32; clamp to 0.\n"
                                 "    let past_seqlen = select(total_seqlen - uniforms.global_shape[1], 0u, total_seqlen <= uniforms.global_shape[1]);\n"
                                 "    let position_id = past_seqlen + bsnh[1];\n"
                              << "    let i = dot(bsnh, uniforms.input_output_stride) + select(0u, bsnh[3], " << interleaved_str << ");\n"
                              << "    let j = i + select(half_rotary_emb_dim, 1u, " << interleaved_str << ");\n"
                                                                                                          "    let max_position = uniforms.cos_cache_shape[0];\n"
                                                                                                          "    if (position_id >= max_position) {\n"
                              << "      " << output.SetByOffset("i", input.GetByOffset("i")) << "\n"
                              << "      " << output.SetByOffset("j", input.GetByOffset("j")) << "\n"
                                                                                                "    } else {\n"
                              << "      let re = " << input.GetByOffset("i") << " * " << cos_cache.GetByIndices("vec2<u32>(position_id, bsnh[3])") << " - " << input.GetByOffset("j") << " * " << sin_cache.GetByIndices("vec2<u32>(position_id, bsnh[3])") << ";\n"
                              << "      " << output.SetByOffset("i", "re") << "\n"
                              << "      let im = " << input.GetByOffset("i") << " * " << sin_cache.GetByIndices("vec2<u32>(position_id, bsnh[3])") << " + " << input.GetByOffset("j") << " * " << cos_cache.GetByIndices("vec2<u32>(position_id, bsnh[3])") << ";\n"
                              << "      " << output.SetByOffset("j", "im") << "\n"
                                                                              "    }\n"
                              << "  } else {\n"
                                 "    let k = dot(bsnh, uniforms.input_output_stride) + half_rotary_emb_dim;\n"
                              << "    " << output.SetByOffset("k", input.GetByOffset("k")) << "\n"
                              << "  }";
  } else {
    // Original path: inputs are [input, position_ids, cos_cache, sin_cache].
    const auto& position_ids = position_ids_or_seqlens;
    // TODO: remove output_indices.
    const auto& output_indices = shader.AddIndices("output_indices", ShaderUsage::None);
    shader.MainFunctionBody() << "  let half_rotary_emb_dim = uniforms.cos_cache_shape[1];\n"
                                 "  let bsnh = global_idx / uniforms.global_stride % uniforms.global_shape;\n"
                                 "  let size = uniforms.global_shape[0] * uniforms.global_stride[0];\n"
                                 "  if (global_idx >= size) { return; }\n"
                                 "  if (bsnh[3] < half_rotary_emb_dim) {\n"
                              << "    let position_ids_idx = " << position_ids.BroadcastedIndicesToOffset("bsnh.xy", output_indices) << ";\n"
                              << "    let raw_pos = " << position_ids.GetByOffset("position_ids_idx") << ";\n"
                              << "    let i = dot(bsnh, uniforms.input_output_stride) + select(0, bsnh[3], " << interleaved_str << ");\n"
                              << "    let j = i + select(half_rotary_emb_dim, 1, " << interleaved_str << ");\n"
                                                                                                         "    let max_position = uniforms.cos_cache_shape[0];\n"
                                                                                                         // Bounds check: raw_pos < 0 catches negative position_ids (i32 from truncated int64).
                                                                                                         // After u32 conversion + offset, check >= max_position catches too-large values.
                                                                                                         // On OOB, pass through input unchanged (same as CUDA kernel behavior).
                                                                                                         "    if (raw_pos < 0) {\n"
                              << "      " << output.SetByOffset("i", input.GetByOffset("i")) << "\n"
                              << "      " << output.SetByOffset("j", input.GetByOffset("j")) << "\n"
                                                                                                "    } else {\n"
                                                                                                "      let position_id = u32(raw_pos) + select(0, bsnh[1], position_ids_idx == 0);\n"
                                                                                                "      if (position_id >= max_position) {\n"
                              << "        " << output.SetByOffset("i", input.GetByOffset("i")) << "\n"
                              << "        " << output.SetByOffset("j", input.GetByOffset("j")) << "\n"
                                                                                                  "      } else {\n"
                              << "        let re = " << input.GetByOffset("i") << " * " << cos_cache.GetByIndices("vec2<u32>(position_id, bsnh[3])") << " - " << input.GetByOffset("j") << " * " << sin_cache.GetByIndices("vec2<u32>(position_id, bsnh[3])") << ";\n"
                              << "        " << output.SetByOffset("i", "re") << "\n"
                              << "        let im = " << input.GetByOffset("i") << " * " << sin_cache.GetByIndices("vec2<u32>(position_id, bsnh[3])") << " + " << input.GetByOffset("j") << " * " << cos_cache.GetByIndices("vec2<u32>(position_id, bsnh[3])") << ";\n"
                              << "        " << output.SetByOffset("j", "im") << "\n"
                                                                                "      }\n"
                                                                                "    }\n"
                              << "  } else { \n"
                                 "    let k = dot(bsnh, uniforms.input_output_stride) + half_rotary_emb_dim;\n"
                              << "    " << output.SetByOffset("k", input.GetByOffset("k")) << "\n"
                              << "  }";
  }

  return Status::OK();
}

ONNX_OPERATOR_KERNEL_EX(
    RotaryEmbedding,
    kOnnxDomain,
    23,
    kWebGpuExecutionProvider,
    (*KernelDefBuilder::Create())
        .TypeConstraint("T", WebGpuSupportedFloatTypes())
        .TypeConstraint("M", DataTypeImpl::GetTensorType<int64_t>()),
    RotaryEmbedding);

RotaryEmbedding::RotaryEmbedding(const OpKernelInfo& info) : WebGpuKernel(info) {
  rotary_embedding_dim_ = static_cast<int>(info.GetAttrOrDefault<int64_t>("rotary_embedding_dim", 0));
  num_heads_ = static_cast<int>(info.GetAttrOrDefault<int64_t>("num_heads", 0));
  interleaved_ = (info.GetAttrOrDefault<int64_t>("interleaved", 0) == 1);
}

Status RotaryEmbedding::ComputeInternal(ComputeContext& context) const {
  // ONNX inputs:  X(0), cos_cache(1), sin_cache(2), position_ids(3, optional)
  const auto* input = context.Input<Tensor>(0);
  const auto* cos_cache = context.Input<Tensor>(1);
  const auto* sin_cache = context.Input<Tensor>(2);
  const auto* position_ids = context.Input<Tensor>(3);  // optional

  const auto input_shape = input->Shape();
  auto* output = context.Output(0, input_shape);

  const auto batch_size = onnxruntime::narrow<uint32_t>(input_shape[0]);
  const auto batch_stride = onnxruntime::narrow<uint32_t>(input_shape.SizeFromDimension(1));
  const auto sequence_length = onnxruntime::narrow<uint32_t>(input_shape[input_shape.NumDimensions() - 2]);
  const auto hidden_size = batch_stride / sequence_length;
  const auto half_rotary_embedding_dim = onnxruntime::narrow<uint32_t>(cos_cache->Shape()[cos_cache->Shape().NumDimensions() - 1]);

  // Compute head_size: when rotary_embedding_dim is not set, head_size = rotary_dim (= 2 * half).
  // When rotary_embedding_dim is set, derive head_size from the 4D input shape or num_heads attribute.
  uint32_t head_size;
  if (rotary_embedding_dim_ == 0) {
    head_size = half_rotary_embedding_dim * 2;
  } else if (input_shape.NumDimensions() == 4) {
    // 4D input: [batch, num_heads, seq, head_size]
    head_size = onnxruntime::narrow<uint32_t>(input_shape[3]);
  } else {
    ORT_ENFORCE(num_heads_ > 0,
                "Attribute 'num_heads' must be provided when 'rotary_embedding_dim' is specified "
                "and input is not rank-4 (batch, num_heads, sequence, head).");
    head_size = hidden_size / num_heads_;
  }

  const TensorShape global_shape({batch_size,
                                  sequence_length,
                                  hidden_size / head_size,
                                  head_size - half_rotary_embedding_dim});

  const auto rank = global_shape.NumDimensions();
  std::vector<uint32_t> global_dims(rank);
  std::vector<uint32_t> global_strides(rank);
  for (size_t j = 0; j < rank; ++j) {
    global_dims[j] = onnxruntime::narrow<uint32_t>(global_shape[j]);
    global_strides[j] = onnxruntime::narrow<uint32_t>(global_shape.SizeFromDimension(j + 1));
  }

  const auto output_size = onnxruntime::narrow<const uint32_t>(global_shape.Size());
  const auto input_output_strides =
      input_shape.NumDimensions() == 3
          ? std::vector<uint32_t>({batch_stride, hidden_size, head_size, 1})
          : (input_shape.NumDimensions() == 4
                 ? std::vector<uint32_t>({batch_stride, head_size, sequence_length * head_size, 1})
                 : std::vector<uint32_t>({}));

  // The RotaryEmbeddingProgram expects inputs in order:
  //   input(0), position_ids(1), cos_cache(2), sin_cache(3)
  // The ONNX op has: X(0), cos_cache(1), sin_cache(2), position_ids(3, optional)

  if (position_ids != nullptr) {
    // position_ids provided: cos/sin cache is 2D (max_pos, D/2)
    // position_ids bounds validation is handled by shader-side defense-in-depth checks
    // (OOB position_ids → pass-through input unchanged). Host-side value scanning is not possible
    // because WebGPU program inputs must be GPU buffers (InputMemoryType(OrtMemTypeCPUInput) is
    // incompatible with AddInputs).
    // Note: ONNX RotaryEmbedding has no base-offset mode (format 0) — position_ids is always
    // a 2D tensor (batch_size, sequence_length) when provided.

    RotaryEmbeddingProgram program{interleaved_};
    program
        .CacheHint(interleaved_)
        .AddInputs({{input, ProgramTensorMetadataDependency::TypeAndRank},
                    {position_ids, ProgramTensorMetadataDependency::Rank},
                    {cos_cache, ProgramTensorMetadataDependency::Rank},
                    {sin_cache, ProgramTensorMetadataDependency::Rank}})
        .AddOutput({output, ProgramTensorMetadataDependency::None})
        .SetDispatchGroupSize((output_size + WORKGROUP_SIZE - 1) / WORKGROUP_SIZE)
        .AddUniformVariables({{1.0f},
                              {gsl::make_span(global_dims)},
                              {gsl::make_span(global_strides)},
                              {gsl::make_span(input_output_strides)}})
        .AddIndices(TensorShape{1, 1});
    return context.RunProgram(program);
  }

  // position_ids NOT provided: cos/sin cache is 3D (B, S, D/2)
  // Reshape to 2D (B*S, D/2) and generate sequential position_ids.
  const auto total_seq = batch_size * sequence_length;
  const TensorShape cache_2d_shape({static_cast<int64_t>(total_seq),
                                    static_cast<int64_t>(half_rotary_embedding_dim)});

  // Generate position_ids [0, 1, ..., B*S-1] reshaped as (B, S) on GPU using RangeProgram
  const TensorShape pos_ids_shape({static_cast<int64_t>(batch_size),
                                   static_cast<int64_t>(sequence_length)});
  Tensor pos_ids_tensor = context.CreateGPUTensor(DataTypeImpl::GetType<int64_t>(), pos_ids_shape);
  {
    RangeProgram range_program{ONNX_NAMESPACE::TensorProto_DataType_INT64};
    int32_t start_i32 = 0;
    int32_t delta_i32 = 1;
    range_program
        .AddOutput({&pos_ids_tensor, ProgramTensorMetadataDependency::Type})
        .SetDispatchGroupSize((total_seq + WORKGROUP_SIZE - 1) / WORKGROUP_SIZE)
        .AddUniformVariables({
            total_seq,
            std::bit_cast<uint32_t>(start_i32),
            std::bit_cast<uint32_t>(delta_i32),
        });
    ORT_RETURN_IF_ERROR(context.RunProgram(range_program));
  }

  RotaryEmbeddingProgram program{interleaved_};
  program
      .CacheHint(interleaved_)
      .AddInputs({{input, ProgramTensorMetadataDependency::TypeAndRank},
                  {&pos_ids_tensor, ProgramTensorMetadataDependency::Rank},
                  {cos_cache, ProgramTensorMetadataDependency::Rank, cache_2d_shape, 1},
                  {sin_cache, ProgramTensorMetadataDependency::Rank, cache_2d_shape, 1}})
      .AddOutput({output, ProgramTensorMetadataDependency::None})
      .SetDispatchGroupSize((output_size + WORKGROUP_SIZE - 1) / WORKGROUP_SIZE)
      .AddUniformVariables({{1.0f},
                            {gsl::make_span(global_dims)},
                            {gsl::make_span(global_strides)},
                            {gsl::make_span(input_output_strides)}})
      .AddIndices(TensorShape{1, 1});
  return context.RunProgram(program);
}

}  // namespace webgpu
}  // namespace onnxruntime

// The standard and contrib operators share this program in all build configurations.
namespace onnxruntime::contrib::webgpu {

Status RotaryEmbeddingProgram::GenerateShaderCode(ShaderHelper& shader) const {
  const auto& input = shader.AddInput("input", ShaderUsage::UseUniform);
  // The second input is either seqlens (use_seqlens_for_position_) or position_ids (legacy path).
  // Declared here so the input order matches the caller's AddInputs order:
  // [input, seqlens|position_ids, cos_cache, sin_cache].
  const auto& position_ids_or_seqlens = use_seqlens_for_position_
                                            ? shader.AddInput("seqlens", ShaderUsage::UseUniform)
                                            : shader.AddInput("position_ids", ShaderUsage::UseUniform);
  const auto& cos_cache = shader.AddInput("cos_cache", ShaderUsage::UseUniform);
  const auto& sin_cache = shader.AddInput("sin_cache", ShaderUsage::UseUniform);
  const auto& output = shader.AddOutput("output", ShaderUsage::UseUniform);
  const auto interleaved_str = interleaved_ ? "true" : "false";
  if (use_seqlens_for_position_) {
    // Seqlens path (GQA): inputs are [input, seqlens, cos_cache, sin_cache].
    // Compute per-batch past_seqlen from seqlens[batch_idx] = total_seqlen - 1.
    shader.MainFunctionBody() << "  let half_rotary_emb_dim = uniforms.cos_cache_shape[1];\n"
                                 "  let bsnh = global_idx / uniforms.global_stride % uniforms.global_shape;\n"
                                 "  let size = uniforms.global_shape[0] * uniforms.global_stride[0];\n"
                                 "  if (global_idx >= size) { return; }\n"
                                 "  if (bsnh[3] < half_rotary_emb_dim) {\n"
                                 "    let batch_idx = bsnh[0];\n"
                              << "    let seqlen_i = " << position_ids_or_seqlens.GetByOffset("batch_idx") << ";\n"
                              << "    let seqlen = u32(seqlen_i);\n"
                                 "    let total_seqlen = seqlen + 1u;\n"
                                 "    // Right-padded batches with prompt shorter than global_shape[1] would underflow u32; clamp to 0.\n"
                                 "    let past_seqlen = select(total_seqlen - uniforms.global_shape[1], 0u, total_seqlen <= uniforms.global_shape[1]);\n"
                                 "    let position_id = past_seqlen + bsnh[1];\n"
                              << "    let i = dot(bsnh, uniforms.input_output_stride) + select(0u, bsnh[3], " << interleaved_str << ");\n"
                              << "    let j = i + select(half_rotary_emb_dim, 1u, " << interleaved_str << ");\n"
                                                                                                          "    let max_position = uniforms.cos_cache_shape[0];\n"
                                                                                                          "    if (position_id >= max_position) {\n"
                              << "      " << output.SetByOffset("i", input.GetByOffset("i")) << "\n"
                              << "      " << output.SetByOffset("j", input.GetByOffset("j")) << "\n"
                                                                                                "    } else {\n"
                              << "      let re = " << input.GetByOffset("i") << " * " << cos_cache.GetByIndices("vec2<u32>(position_id, bsnh[3])") << " - " << input.GetByOffset("j") << " * " << sin_cache.GetByIndices("vec2<u32>(position_id, bsnh[3])") << ";\n"
                              << "      " << output.SetByOffset("i", "re") << "\n"
                              << "      let im = " << input.GetByOffset("i") << " * " << sin_cache.GetByIndices("vec2<u32>(position_id, bsnh[3])") << " + " << input.GetByOffset("j") << " * " << cos_cache.GetByIndices("vec2<u32>(position_id, bsnh[3])") << ";\n"
                              << "      " << output.SetByOffset("j", "im") << "\n"
                                                                              "    }\n"
                              << "  } else {\n"
                                 "    let k = dot(bsnh, uniforms.input_output_stride) + half_rotary_emb_dim;\n"
                              << "    " << output.SetByOffset("k", input.GetByOffset("k")) << "\n"
                              << "  }";
  } else {
    // Original path: inputs are [input, position_ids, cos_cache, sin_cache].
    const auto& position_ids = position_ids_or_seqlens;
    // TODO: remove output_indices.
    const auto& output_indices = shader.AddIndices("output_indices", ShaderUsage::None);
    shader.MainFunctionBody() << "  let half_rotary_emb_dim = uniforms.cos_cache_shape[1];\n"
                                 "  let bsnh = global_idx / uniforms.global_stride % uniforms.global_shape;\n"
                                 "  let size = uniforms.global_shape[0] * uniforms.global_stride[0];\n"
                                 "  if (global_idx >= size) { return; }\n"
                                 "  if (bsnh[3] < half_rotary_emb_dim) {\n"
                              << "    let position_ids_idx = " << position_ids.BroadcastedIndicesToOffset("bsnh.xy", output_indices) << ";\n"
                              << "    let raw_pos = " << position_ids.GetByOffset("position_ids_idx") << ";\n"
                              << "    let i = dot(bsnh, uniforms.input_output_stride) + select(0, bsnh[3], " << interleaved_str << ");\n"
                              << "    let j = i + select(half_rotary_emb_dim, 1, " << interleaved_str << ");\n"
                                                                                                         "    let max_position = uniforms.cos_cache_shape[0];\n"
                                                                                                         // Bounds check: raw_pos < 0 catches negative position_ids (i32 from truncated int64).
                                                                                                         // After u32 conversion + offset, check >= max_position catches too-large values.
                                                                                                         // On OOB, pass through input unchanged (same as CUDA kernel behavior).
                                                                                                         "    if (raw_pos < 0) {\n"
                              << "      " << output.SetByOffset("i", input.GetByOffset("i")) << "\n"
                              << "      " << output.SetByOffset("j", input.GetByOffset("j")) << "\n"
                                                                                                "    } else {\n"
                                                                                                "      let position_id = u32(raw_pos) + select(0, bsnh[1], position_ids_idx == 0);\n"
                                                                                                "      if (position_id >= max_position) {\n"
                              << "        " << output.SetByOffset("i", input.GetByOffset("i")) << "\n"
                              << "        " << output.SetByOffset("j", input.GetByOffset("j")) << "\n"
                                                                                                  "      } else {\n"
                              << "        let re = " << input.GetByOffset("i") << " * " << cos_cache.GetByIndices("vec2<u32>(position_id, bsnh[3])") << " - " << input.GetByOffset("j") << " * " << sin_cache.GetByIndices("vec2<u32>(position_id, bsnh[3])") << ";\n"
                              << "        " << output.SetByOffset("i", "re") << "\n"
                              << "        let im = " << input.GetByOffset("i") << " * " << sin_cache.GetByIndices("vec2<u32>(position_id, bsnh[3])") << " + " << input.GetByOffset("j") << " * " << cos_cache.GetByIndices("vec2<u32>(position_id, bsnh[3])") << ";\n"
                              << "        " << output.SetByOffset("j", "im") << "\n"
                                                                                "      }\n"
                                                                                "    }\n"
                              << "  } else { \n"
                                 "    let k = dot(bsnh, uniforms.input_output_stride) + half_rotary_emb_dim;\n"
                              << "    " << output.SetByOffset("k", input.GetByOffset("k")) << "\n"
                              << "  }";
  }

  return Status::OK();
}

}  // namespace onnxruntime::contrib::webgpu
